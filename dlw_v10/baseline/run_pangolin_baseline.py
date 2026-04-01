# /root/20251211/run_pangolin_baseline_v2.py
import os
import argparse
import subprocess
import textwrap
import numpy as np
import pandas as pd
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import os
import sys

# 将项目根目录 /root/20251211/dlw_v9 加入 PYTHONPATH
THIS_DIR = os.path.dirname(os.path.abspath(__file__))          # .../dlw_v9/baseline
PROJ_ROOT = os.path.dirname(THIS_DIR)                          # .../dlw_v9
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)


# 关键：与 step0_cli / GNN 流水线共用同一个“数据准备阶段”的口径
from step1_dataio import load_metadata_and_split


CONDA_BIN = "/root/miniconda3/bin/conda"


def wrap_fasta(seq: str, width: int = 60) -> str:
    return "\n".join(textwrap.wrap(seq, width))


def ensure_dirs(base: str):
    os.makedirs(base, exist_ok=True)
    for d in ["confusion_matrices_png", "confusion_matrices_npy", "predictions", "pangolin_outputs"]:
        os.makedirs(os.path.join(base, d), exist_ok=True)


def pangolin_cmd_supports(flag: str) -> bool:
    """运行 pangolin --help 并检测是否支持某个 flag（例如 --threads / --outfile）"""
    try:
        r = subprocess.run(
            [CONDA_BIN, "run", "-n", "pangolin", "pangolin", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        txt = (r.stdout or "") + "\n" + (r.stderr or "")
        return flag in txt
    except Exception:
        return False


def map_to_task_labels(pred_lineage: str, allowed_labels: set[str]) -> str | None:
    """
    将 pangolin 输出映射到“本次任务的类别集合”（allowed_labels），该集合由数据准备阶段决定。
    规则（通用、不写死类别数）：
      1) 祖先回退：不断去掉最后一个 '.xxx'，直到命中 allowed_labels
      2) 仍不命中：返回 None（记为 UNMAPPED）
    """
    if pred_lineage is None:
        return None
    s = str(pred_lineage).strip()
    if s == "" or s.lower() in {"none", "nan", "unassigned", "unknown"}:
        return None

    t = s
    while t not in allowed_labels and "." in t:
        t = t.rsplit(".", 1)[0]
    return t if t in allowed_labels else None


def compute_metrics_closed_set(y_true: np.ndarray, y_pred: np.ndarray, label_ids: list[int]) -> dict:
    """
    闭集评估：label_ids 定义了任务类别空间（与 GNN 一致）。
    注意：y_pred 允许出现 -1（UNMAPPED）。这会显著影响 accuracy/recall；
         对 precision 的影响需要结合 unmapped_rate 一起解释（论文里务必报告）。
    """
    acc = float(accuracy_score(y_true, y_pred))

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average="weighted", zero_division=0
    )

    # 在单标签多分类闭集里，micro-F1 与 accuracy 通常等价；但这里存在 -1（拒判/不可映射），
    # sklearn 的 micro 口径容易产生“忽略 -1 的 FP”问题。为避免口径争议，直接用 acc 作为 micro_f1。
    micro_f1 = acc

    return {
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "micro_f1": float(micro_f1),
        "weighted_f1": float(f_w),
        "avg_type": "macro",
    }


def save_confusion(cm: np.ndarray, label_names: list[str], out_png: str, out_npy: str, title: str):
    np.save(out_npy, cm)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm)
    plt.title(title)
    plt.xticks(range(len(label_names)), label_names, rotation=90)
    plt.yticks(range(len(label_names)), label_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v:
                plt.text(j, i, str(v), ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def append_row_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        df = pd.read_csv(path)
        # 自动对齐列：新列补齐、旧列保留
        for k in row.keys():
            if k not in df.columns:
                df[k] = ""
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(path, index=False)


def main(args):
    base_dir = args.base_dir
    work_dir = args.work_dir
    subset = args.subset  # test / all
    threads = args.threads
    label_col = args.label_col

    results_dir = os.path.join(work_dir, "results")
    ensure_dirs(results_dir)

    all_csv = os.path.join(results_dir, "all_results.csv")
    pc_csv = os.path.join(results_dir, "per_class_metrics.csv")

    print(time.localtime(time.time()), "1） 读取元数据和 split 信息...")
    # 1) 与 GNN 同口径：读取元数据、split、label2id/id2label
    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(
        base_dir, label_col=label_col
    )
    allowed = set(label2id.keys())
    label_ids = sorted(id2label.keys())
    label_names = [id2label[i] for i in label_ids]
    num_classes = len(label_ids)

    if subset == "test":
        use_idx = test_idx
        split_id = "split_v1"
    elif subset == "all":
        use_idx = np.arange(len(df))
        split_id = "all"
    else:
        raise ValueError("subset must be test or all")

    print("2） 导出 pangolin 输入文件，运行 pangolin，评估结果...")
    # 2) 导出 FASTA（header 用 Sequence_ID，pangolin 输出 taxon 对应它）
    fasta_path = os.path.join(results_dir, "pangolin_outputs", f"pangolin_input_{subset}.fasta")
    with open(fasta_path, "w") as f:
        for i in use_idx:
            sid = str(df.loc[int(i), "Sequence_ID"])
            seq = str(df.loc[int(i), "Sequence"])
            f.write(f">{sid}\n{wrap_fasta(seq)}\n")

    out_csv = os.path.join(results_dir, "pangolin_outputs", f"pangolin_out_{subset}.csv")

    print("3）组装并运行 pangolin 命令...")
    # 3) 组装 pangolin 命令（兼容 --outfile/--threads）
    supports_outfile = pangolin_cmd_supports("--outfile")
    supports_threads = pangolin_cmd_supports("--threads")

    cmd = [CONDA_BIN, "run", "-n", "pangolin", "pangolin", fasta_path]
    cmd += ["--outfile", out_csv] if supports_outfile else ["-o", out_csv]
    if supports_threads and threads > 1:
        cmd += ["--threads", str(threads)]

    print("Running:", " ".join(cmd))
    r = subprocess.run(cmd, text=True, capture_output=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise RuntimeError("pangolin failed")
    
    print("读取 pangolin 输出并映射到任务标签集合...")
    # 4) 读取 pangolin 输出并映射到任务标签集合
    po = pd.read_csv(out_csv)
    col_taxon = "taxon" if "taxon" in po.columns else po.columns[0]
    col_lin = "lineage" if "lineage" in po.columns else po.columns[1]
    pred_map = dict(zip(po[col_taxon].astype(str), po[col_lin].astype(str)))

    y_true = df.loc[use_idx, "label"].to_numpy()

    pred_task_labels = []
    for i in use_idx:
        sid = str(df.loc[int(i), "Sequence_ID"])
        pred_raw = pred_map.get(sid, None)
        pred_mapped = map_to_task_labels(pred_raw, allowed)
        pred_task_labels.append(pred_mapped)

    y_pred = np.array([label2id[x] if x in label2id else -1 for x in pred_task_labels], dtype=int)

    unmapped = int(np.sum(y_pred == -1))
    unmapped_rate = float(unmapped / len(y_pred)) if len(y_pred) else 0.0

    print("5) 计算指标...")
    # 5) 计算指标（闭集口径 + 报告 unmapped_rate）
    m = compute_metrics_closed_set(y_true, y_pred, label_ids=label_ids)

    run_id = f"pangolin_{subset}__labels{num_classes}__labelcol{label_col}"

    row = {
        "run_id": run_id,
        "feature_type": "pangolin",
        "k": 0,
        "model": "pangolin",
        "graph_type": "none",
        "graph_param": "none",
        "split_id": split_id,
        "seed": 0,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        **m,
        "unmapped": unmapped,
        "unmapped_rate": unmapped_rate,
    }
    append_row_csv(all_csv, row)

    # per-class（只对任务标签集合统计；-1 不会形成“预测为某类”的 FP）
    p, r_, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    pc = pd.DataFrame({
        "run_id": run_id,
        "feature_type": "pangolin",
        "k": 0,
        "model": "pangolin",
        "graph_type": "none",
        "graph_param": "none",
        "seed": 0,
        "lineage": label_names,
        "precision": p,
        "recall": r_,
        "f1": f1,
        "support": s,
    })
    if os.path.exists(pc_csv):
        old = pd.read_csv(pc_csv)
        pc = pd.concat([old, pc], ignore_index=True)
    pc.to_csv(pc_csv, index=False)

    # confusion matrix：只画 num_classes × num_classes；UNMAPPED(-1) 不落入任何列
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    out_png = os.path.join(results_dir, "confusion_matrices_png", f"{run_id}.png")
    out_npy = os.path.join(results_dir, "confusion_matrices_npy", f"{run_id}.npy")
    save_confusion(cm, label_names, out_png, out_npy, f"Confusion Matrix ({subset}) | {run_id}")

    # predictions
    np.savez_compressed(
        os.path.join(results_dir, "predictions", f"{run_id}.npz"),
        idx=use_idx,
        y_true=y_true,
        y_pred=y_pred,
    )

    print("DONE:", run_id, m)
    print(f"Unmapped predictions: {unmapped}/{len(y_pred)} ({unmapped_rate:.3%})")
    print("Saved to:", all_csv, pc_csv, out_png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base_dir",
        type=str,
        default="/root/autodl-tmp/data/202601xinguan_time_perlineage300_ATCGXN/v__QClen29000-30000_hostH_ambKeep__LINlin300-100000__SPLtime80-10-10__s42__hee9cdc3f",
        help="数据准备阶段输出的版本目录（含 AllNuclMetadata_dedup.csv / split_indices.npz 等）"
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default="/root/autodl-tmp/data/202601xinguan_time_perlineage300_SAFE_PH",
        help="工作目录（results 输出在 work_dir/results）"
    )
    parser.add_argument("--label_col", type=str, default="Lineage")
    parser.add_argument("--subset", type=str, default="test", choices=["test", "all"])
    parser.add_argument("--threads", type=int, default=16)

    args = parser.parse_args()
    main(args)

