import os
import time
import argparse
import csv
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from data_utils import load_metadata_and_split


# -----------------------------
# IO helpers
# -----------------------------
def ensure_dirs(res_dir: str):
    os.makedirs(res_dir, exist_ok=True)
    for d in ["confusion_matrices_png", "confusion_matrices_npy", "predictions"]:
        os.makedirs(os.path.join(res_dir, d), exist_ok=True)


def append_row_csv(path: str, row: dict, columns: list[str] | None = None):
    """
    Append one row to a CSV with strict header alignment.

    Backward-compatible:
      - If caller forgets to pass `columns`, we will align to existing header when file exists.
      - If file doesn't exist and columns is None, we use row.keys() order as header.

    This avoids crashing with: TypeError: missing required positional argument 'columns'
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not os.path.exists(path):
        header = columns if columns is not None else list(row.keys())
        pd.DataFrame([row], columns=header).to_csv(path, index=False)
        return

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

    aligned = {col: row.get(col, "") for col in header}
    pd.DataFrame([aligned], columns=header).to_csv(path, mode="a", header=False, index=False)


# -----------------------------
# Metrics / outputs
# -----------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="micro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "micro_f1": float(f_micro),
        "weighted_f1": float(f_w),
        "avg_type": "macro",
    }


def per_class_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
    id2label: dict[int, str],
    run_id: str,
    feature: str,
    k: int,
    model: str,
    seed: int,
) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    rows = []
    for i, lab in enumerate(labels):
        rows.append(
            {
                "run_id": run_id,
                "feature_type": feature,
                "k": int(k),
                "model": model,
                "graph_type": "none",
                "graph_param": "none",
                "seed": int(seed),
                "label_id": int(lab),
                "label_name": id2label[int(lab)],
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
        )
    return pd.DataFrame(rows)


def save_confusion(cm: np.ndarray, label_names: list[str], out_png: str, out_npy: str, title: str):
    np.save(out_npy, cm)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm)
    plt.title(title)
    plt.xticks(range(len(label_names)), label_names, rotation=90, fontsize=6)
    plt.yticks(range(len(label_names)), label_names, fontsize=6)
    # 不在大矩阵上画数字（会极慢）
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()


# -----------------------------
# Models
# -----------------------------
def build_clf(name: str, seed: int, args: argparse.Namespace):
    name = (name or "").lower()
    balanced = bool(getattr(args, "balanced", False))

    if name == "lr":
        return LogisticRegression(
            max_iter=int(getattr(args, "lr_max_iter", 5000)),
            n_jobs=-1,
            random_state=seed,
            class_weight=("balanced" if balanced else None),
        )

    if name == "linsvm":
        return LinearSVC(
            random_state=seed,
            class_weight=("balanced" if balanced else None),
        )

    if name == "rf":
        # RF 本身支持 class_weight；如果用户开启 balanced，我们同时也会在 fit() 传 sample_weight（更稳健）
        return RandomForestClassifier(
            n_estimators=int(getattr(args, "rf_n_estimators", 800)),
            random_state=seed,
            n_jobs=-1,
            class_weight=("balanced_subsample" if balanced else None),
        )

    if name == "hgb":
        # HGB 不支持 class_weight，只能在 fit 时传 sample_weight
        return HistGradientBoostingClassifier(
            random_state=seed,
            max_iter=int(getattr(args, "hgb_max_iter", 200)),
            learning_rate=float(getattr(args, "hgb_learning_rate", 0.1)),
            max_leaf_nodes=int(getattr(args, "hgb_max_leaf_nodes", 255)),
            min_samples_leaf=int(getattr(args, "hgb_min_samples_leaf", 20)),
            l2_regularization=float(getattr(args, "hgb_l2_regularization", 0.0)),
            max_bins=int(getattr(args, "hgb_max_bins", 255)),
        )

    raise ValueError(f"Unknown clf: {name}. choices: lr/linsvm/rf/hgb")


# -----------------------------
# Main
# -----------------------------
def _step_print(tag: str, step_i: int, step_n: int, msg: str):
    print(f"[{tag}] step({step_i}/{step_n}) {msg}", flush=True)


def main(args: argparse.Namespace):
    t0 = time.time()

    base_dir = args.base_dir
    work_dir = args.work_dir
    feature = args.feature
    k = int(args.k)
    clf_name = args.clf
    seed = int(args.seed)
    normalize = bool(args.normalize)
    balanced = bool(args.balanced)

    tag = clf_name.upper()
    steps = 5

    res_dir = os.path.join(work_dir, "results")
    ensure_dirs(res_dir)

    all_csv = os.path.join(res_dir, "all_results.csv")
    pc_csv = os.path.join(res_dir, "per_class_metrics.csv")

    _step_print(tag, 1, steps, "加载 metadata + split_indices + label 映射")
    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(
        base_dir,
        meta_name="AllNuclMetadata_dedup.csv",
        split_name="split_indices.npz",
        label_col="Lineage",
    )
    y = df["label"].to_numpy()
    label_ids = sorted(id2label.keys())
    label_names = [id2label[i] for i in label_ids]

    _step_print(tag, 2, steps, f"加载特征矩阵 X（feature={feature}, k={k}）")
    feat_dir = os.path.join(work_dir, "features", feature, f"k{k}")
    X_path = os.path.join(feat_dir, f"X_{feature}_k{k}.npy")
    if not os.path.exists(X_path):
        raise FileNotFoundError(f"Feature not found: {X_path}")

    # mmap_mode 读大矩阵更稳；后续切片会产生视图/拷贝取决于 numpy
    X = np.load(X_path, mmap_mode="r")

    _step_print(tag, 3, steps, "构建训练/测试数据（含可选 normalize）")
    if normalize:
        sc = StandardScaler()
        X_train = sc.fit_transform(np.asarray(X[train_idx]))
        X_test = sc.transform(np.asarray(X[test_idx]))
    else:
        # 转成 ndarray，避免某些 sklearn 对 memmap 行为差异导致的隐性慢
        X_train = np.asarray(X[train_idx])
        X_test = np.asarray(X[test_idx])

    y_train = y[train_idx]
    y_test = y[test_idx]

    _step_print(tag, 4, steps, "初始化并训练模型")
    clf = build_clf(clf_name, seed, args)

    sw = None
    if balanced:
        # 标准 balanced 权重
        sw = compute_sample_weight(class_weight="balanced", y=y_train)

    # 一次性 fit：比 warm_start 分段训练更快，也更稳定
    if sw is None:
        clf.fit(X_train, y_train)
    else:
        clf.fit(X_train, y_train, sample_weight=sw)

    _step_print(tag, 5, steps, "评估并保存结果（metrics / per-class / confusion matrix / predictions）")
    pred_test = clf.predict(X_test)

    m = compute_metrics(y_test, pred_test, labels=label_ids)
    run_id = f"{feature}_k{k}_{clf_name}_seed{seed}" + ("_balanced" if (balanced and clf_name.lower() == "hgb") else "")

    row = {
        "run_id": run_id,
        "feature_type": feature,
        "k": int(k),
        "model": clf_name,
        "graph_type": "none",
        "graph_param": "none",
        "split_id": "split_v1",
        "seed": int(seed),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        **m,
    }

    cols = [
        "run_id", "feature_type", "k", "model", "graph_type", "graph_param", "split_id", "seed",
        "n_train", "n_val", "n_test",
        "accuracy", "macro_precision", "macro_recall", "macro_f1", "micro_f1", "weighted_f1", "avg_type",
    ]
    append_row_csv(all_csv, row, cols)

    # per-class
    pc = per_class_df(y_test, pred_test, label_ids, id2label, run_id, feature, k, clf_name, seed)
    if os.path.exists(pc_csv):
        old = pd.read_csv(pc_csv)
        out = pd.concat([old, pc], ignore_index=True)
    else:
        out = pc
    out.to_csv(pc_csv, index=False)

    # confusion matrix
    cm = confusion_matrix(y_test, pred_test, labels=label_ids)
    out_npy = os.path.join(res_dir, "confusion_matrices_npy", f"{run_id}.npy")
    out_png = os.path.join(res_dir, "confusion_matrices_png", f"{run_id}.png")
    save_confusion(cm, label_names, out_png, out_npy, title=run_id)

    # predictions
    out_pred = os.path.join(res_dir, "predictions", f"{run_id}.csv")
    pd.DataFrame({"idx": test_idx, "y_true": y_test, "y_pred": pred_test}).to_csv(out_pred, index=False)

    dt = time.time() - t0
    print(f"DONE: {run_id} {m}", flush=True)
    print(f"Saved: {all_csv} {pc_csv} {out_png}", flush=True)
    print(f"[TIME] {dt:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--base_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--feature", type=str, default="knv", choices=["knv", "k2v"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--clf", type=str, default="rf", choices=["lr", "linsvm", "rf", "hgb"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", action="store_true")

    # speed / tuning
    ap.add_argument("--balanced", action="store_true",
                    help="类别均衡：LR/LinearSVC 用 class_weight='balanced'；RF/HGB 用 sample_weight=balanced。")
    ap.add_argument("--rf_n_estimators", type=int, default=800)
    ap.add_argument("--lr_max_iter", type=int, default=5000)

    # HGB tuning (sane defaults for your long-tail multiclass)
    ap.add_argument("--hgb_max_iter", type=int, default=200)
    ap.add_argument("--hgb_learning_rate", type=float, default=0.1)
    ap.add_argument("--hgb_max_leaf_nodes", type=int, default=255)
    ap.add_argument("--hgb_min_samples_leaf", type=int, default=20)
    ap.add_argument("--hgb_l2_regularization", type=float, default=0.0)
    ap.add_argument("--hgb_max_bins", type=int, default=255)

    args = ap.parse_args()
    main(args)
