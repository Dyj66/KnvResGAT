import os
import csv
import json
import time
import hashlib
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    confusion_matrix,
    classification_report,
)

import matplotlib.pyplot as plt


# =============================
# all_results.csv header design
# =============================

# 旧表头（保持顺序不变）
ALL_RESULTS_BASE_FIELDS: List[str] = [
    "run_id",
    "feature_type", "k",
    "model",
    "graph_type", "graph_param",
    "split_id",
    "seed",
    "n_train", "n_val", "n_test",
    "accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "micro_f1", "weighted_f1",
    "avg_type",
    "split",  # 旧表头中存在（有些历史版本会有），这里固定保留
]

# 新增字段（追加到末尾；不改变旧列顺序）
ALL_RESULTS_EXTRA_FIELDS: List[str] = [
    # ---- run/debug ----
    "timestamp",
    "run_tag",
    "cmdline",
    "base_dir",
    "work_dir",
    "data_version_id",

    # ---- feature / multi-k ----
    "normalize",
    "k_mode",
    "k_list",
    "node_feat_k",
    "nat_weight_scheme",
    "nat_weights",

    # ---- k2v params (only meaningful when feature=k2v; otherwise blank) ----
    "k2v_dim",
    "k2v_window",
    "k2v_min_count",
    "k2v_sg",
    "k2v_workers",
    "k2v_max_kmers_train",
    "k2v_max_kmers_embed",

    # ---- model arch ----
    "hidden_dim",
    "dropout",
    "heads",
    "num_layers",

    # ---- train params ----
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "patience",
    "device",

    # ---- graph params ----
    "graph_method",
    "knn_k",
    "metric",
    "graph_undirected",
    "sigma",
    "weight_fn",
    "k_intra",
    "k_inter",
    "rebuild_graph",

    # ---- graph cache / reproducibility ----
    "graph_seed",
    "graph_id",
    "graph_dir",
    "graph_cache_key",

    # ---- diagnostics ----
    "diag_edge_homophily",
    "diag_node_homophily",
    "diag_n_components",
    "diag_lcc_ratio",
    "diag_isolates",
    "diag_n_edges",
    "diag_avg_degree",
    "diag_n_nodes_total",
    "diag_n_graphs",
]

ALL_RESULTS_FIELDS: List[str] = ALL_RESULTS_BASE_FIELDS + [c for c in ALL_RESULTS_EXTRA_FIELDS if c not in ALL_RESULTS_BASE_FIELDS]


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _hash8(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]


def _detect_delimiter(path: str) -> str:
    """
    尽量保持历史文件的分隔符一致：
    - 若首行 '\t' 明显多于 ',' 则认为是 TSV
    - 否则默认 CSV（逗号）
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            line = f.readline()
        if not line:
            return ","
        if line.count("\t") > line.count(","):
            return "\t"
        return ","
    except Exception:
        return ","


def _read_csv_header_and_rows(path: str, delimiter: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter=delimiter)
        header = list(r.fieldnames or [])
        rows = [dict(row) for row in r]
    return header, rows


def _rewrite_csv_with_header(path: str, delimiter: str, header: List[str], rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="all_results_tmp_", suffix=".csv", dir=os.path.dirname(path))
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, delimiter=delimiter, extrasaction="ignore")
            w.writeheader()
            for row in rows:
                aligned = {k: ("" if row.get(k, "") is None else row.get(k, "")) for k in header}
                w.writerow(aligned)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def ensure_results_header(results_csv: str, desired_fields: Optional[List[str]] = None) -> List[str]:
    """
    确保 results_csv 的 header 至少包含 desired_fields：
    - 文件不存在：直接用 desired_fields 创建
    - 文件存在：在不改变旧列顺序的前提下，把缺失列追加到末尾，并重写文件（旧行补空）
    返回最终 header。
    """
    desired_fields = desired_fields or ALL_RESULTS_FIELDS
    os.makedirs(os.path.dirname(results_csv), exist_ok=True)

    if not os.path.exists(results_csv):
        delimiter = ","
        _rewrite_csv_with_header(results_csv, delimiter, desired_fields, rows=[])
        return list(desired_fields)

    delimiter = _detect_delimiter(results_csv)
    header, rows = _read_csv_header_and_rows(results_csv, delimiter)

    # 合并：保留旧列顺序不变，缺失列追加到末尾（按 desired_fields 的顺序）
    merged = list(header)
    for c in desired_fields:
        if c not in merged:
            merged.append(c)

    if merged != header:
        _rewrite_csv_with_header(results_csv, delimiter, merged, rows)

    return merged


def append_row_csv(path: str, fieldnames: List[str], row_dict: Dict[str, Any]) -> None:
    """
    只做“按 fieldnames 对齐写入一行”的追加写入。
    你应该优先通过 ensure_results_header() 获取最新 fieldnames。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    delimiter = _detect_delimiter(path) if os.path.exists(path) else ","
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter, extrasaction="ignore")
        if not file_exists:
            w.writeheader()
        aligned = {k: ("" if row_dict.get(k, "") is None else row_dict.get(k, "")) for k in fieldnames}
        w.writerow(aligned)


def save_results_row(results_csv: str, row: Dict[str, Any]) -> None:
    """
    all_results.csv 的唯一写入口：
    - 自动升级 header（向后兼容）
    - 自动按 header 对齐写入（缺列补空，多余丢弃）
    """
    header = ensure_results_header(results_csv, ALL_RESULTS_FIELDS)
    append_row_csv(results_csv, header, row)


# =============================
# Metrics & per-class (unchanged)
# =============================

def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    f1_micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    return {
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "micro_f1": f1_micro,
        "weighted_f1": f1_weighted,
        "avg_type": "macro",  # 主文默认以 macro 为主
    }


def per_class_metrics(y_true, y_pred, id2label):
    """
    返回 list[dict]，每类一行：precision/recall/f1/support
    """
    labels = sorted(id2label.keys())
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=[id2label[i] for i in labels],
        output_dict=True, zero_division=0
    )
    rows = []
    for i in labels:
        name = id2label[i]
        rows.append({
            "label_id": int(i),
            "lineage": name,
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        })
    return rows


def append_per_class(per_class_csv, run_id, feature_type, k, model, graph_type, graph_param, seed, rows):
    fieldnames = [
        "run_id",
        "feature_type", "k",
        "model",
        "graph_type", "graph_param",
        "seed",
        "label_id", "lineage",
        "precision", "recall", "f1", "support",
    ]
    for r in rows:
        out = {
            "run_id": run_id,
            "feature_type": feature_type,
            "k": k,
            "model": model,
            "graph_type": graph_type,
            "graph_param": graph_param,
            "seed": seed,
            **r,
        }
        append_row_csv(per_class_csv, fieldnames, out)


def save_confusion_matrix(out_png, out_npy, y_true, y_pred, id2label, title):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)

    labels = sorted(id2label.keys())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.save(out_npy, cm)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, [id2label[i] for i in labels], rotation=90)
    plt.yticks(tick_marks, [id2label[i] for i in labels])

    thresh = cm.max() * 0.5 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


# =============================
# Graph diagnostics (new helper)
# =============================

def compute_graph_diagnostics(graphs) -> Dict[str, Any]:
    """
    在“子图集合”层面做轻量诊断，用于 all_results.csv 追溯与筛选：
    - edge/node homophily（按边/按度加权）
    - 连通分量数（均值）与最大连通分量占比（按节点数加权均值）
    - isolates / edges / avg_degree / 节点数总计 / 子图数
    """
    if graphs is None or len(graphs) == 0:
        return {}

    total_edges = 0
    total_nodes = 0
    same_edges = 0

    same_neighbor_sum = 0.0
    deg_sum = 0.0
    isolates_total = 0

    comp_counts = []
    lcc_ratios = []
    node_weights = []

    for g in graphs:
        # tensors -> numpy
        y = g.y.detach().cpu().numpy().astype(np.int64)
        ei = g.edge_index.detach().cpu().numpy().astype(np.int64)
        n = int(y.shape[0])
        e = int(ei.shape[1])

        total_nodes += n
        total_edges += e

        if e > 0:
            src = ei[0]
            dst = ei[1]
            same = (y[src] == y[dst]).astype(np.int64)
            same_edges += int(same.sum())

            deg = np.bincount(src, minlength=n).astype(np.int64)
            isolates_total += int((deg == 0).sum())

            same_nb = np.bincount(src, weights=same, minlength=n).astype(np.float64)
            same_neighbor_sum += float(same_nb.sum())
            deg_sum += float(deg.sum())
        else:
            isolates_total += n

        # ---- connectivity (treat as undirected for components) ----
        parent = np.arange(n, dtype=np.int64)
        size = np.ones(n, dtype=np.int64)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]

        if e > 0:
            for a, b in zip(ei[0].tolist(), ei[1].tolist()):
                union(int(a), int(b))

        # components
        roots = {}
        for i in range(n):
            r = find(i)
            roots[r] = roots.get(r, 0) + 1
        n_comp = len(roots) if roots else 0
        lcc = max(roots.values()) if roots else 0
        comp_counts.append(float(n_comp))
        lcc_ratios.append(float(lcc) / float(n) if n > 0 else 0.0)
        node_weights.append(float(n))

    edge_h = (float(same_edges) / float(total_edges)) if total_edges > 0 else 0.0
    node_h = (float(same_neighbor_sum) / float(deg_sum)) if deg_sum > 0 else 0.0

    # 分量数：用简单均值；LCC 比例：按节点数加权
    diag_n_components = float(np.mean(comp_counts)) if comp_counts else 0.0
    diag_lcc_ratio = float(np.average(lcc_ratios, weights=node_weights)) if lcc_ratios else 0.0

    diag_avg_degree = (float(total_edges) / float(total_nodes)) if total_nodes > 0 else 0.0

    return {
        "diag_edge_homophily": edge_h,
        "diag_node_homophily": node_h,
        "diag_n_components": diag_n_components,
        "diag_lcc_ratio": diag_lcc_ratio,
        "diag_isolates": int(isolates_total),
        "diag_n_edges": int(total_edges),
        "diag_avg_degree": float(diag_avg_degree),
        "diag_n_nodes_total": int(total_nodes),
        "diag_n_graphs": int(len(graphs)),
    }
