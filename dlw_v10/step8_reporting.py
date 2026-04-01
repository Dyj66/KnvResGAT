# -*- coding: utf-8 -*-
# step8_reporting
#
# 变更点（记录 residual/loss 等模型侧参数）：
# 1) all_results.csv row 增加：residual, loss_type, label_smoothing, focal_gamma, class_weighting
# 2) 为避免不同 loss/residual 覆盖产物：当这些参数偏离默认值时，run_id 自动追加 model_suffix
#    - 默认值：residual(None => follow legacy), loss_type=ce, label_smoothing=0, class_weighting=inv_freq, focal_gamma=2
# 3) 其余逻辑不变
#
# 本次最小新增：
# 4) predictions/*.npz 里额外保存 y_prob（用于 calibration/ECE/置信度分析）

import os
import json
import time
import hashlib
import numpy as np

from metrics_utils import (
    compute_metrics,
    per_class_metrics,
    save_confusion_matrix,
    save_results_row,
)


def _hash8(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]


def _fmt_sigma_tag(x: float) -> str:
    try:
        x = float(x)
    except Exception:
        return "auto"
    return "auto" if x <= 0 else f"{x:g}"


def _fmt_subsigma_tag(sub_sigma: float) -> str:
    try:
        sub_sigma = float(sub_sigma)
    except Exception:
        return "base"
    return "base" if sub_sigma <= 0 else f"{sub_sigma:g}"


def _safe_tag(x) -> str:
    s = str(x)
    return s.replace(".", "p")


def _model_suffix(args) -> str:
    """
    当 residual/loss 等参数偏离默认值时，给 run_id 追加 suffix，避免覆盖结果。
    默认：
      residual=None（由模型名决定）、loss_type=ce、label_smoothing=0、class_weighting=inv_freq、focal_gamma=2
    """
    parts = []

    residual = getattr(args, "residual", None)
    if residual is not None:
        parts.append(f"res{int(bool(residual))}")

    loss_type = str(getattr(args, "loss_type", "ce") or "ce").lower()
    if loss_type != "ce":
        parts.append(f"loss{loss_type}")

    ls = float(getattr(args, "label_smoothing", 0.0) or 0.0)
    if ls > 0:
        parts.append(f"ls{_safe_tag(ls)}")

    cw = str(getattr(args, "class_weighting", "inv_freq") or "inv_freq").lower()
    if cw != "inv_freq":
        parts.append(f"cw{cw}")

    if loss_type == "focal":
        fg = float(getattr(args, "focal_gamma", 2.0) or 2.0)
        if abs(fg - 2.0) > 1e-9:
            parts.append(f"fg{_safe_tag(fg)}")

    return ("__" + "_".join(parts)) if parts else ""


def _graph_suffix(args) -> str:
    gm = (getattr(args, "graph_method", "plain") or "plain").lower()
    if gm == "plain":
        return ""

    und = "ud1" if getattr(args, "graph_undirected", True) else "ud0"

    if gm == "mutual":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = _fmt_sigma_tag(sigma)
        return f"__gm_mutual_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm == "mutual_fallback":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = _fmt_sigma_tag(sigma)
        fbk = int(getattr(args, "fallback_k", 1))
        fbs = float(getattr(args, "fallback_scale", 0.1))
        fbs_tag = f"{fbs:g}"
        return f"__gm_mutfb_fk{fbk}_fs{_safe_tag(fbs_tag)}_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm == "weighted":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = _fmt_sigma_tag(sigma)
        return f"__gm_weighted_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm in ("perclass_hybrid", "perclass", "hybrid"):
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = _fmt_sigma_tag(sigma)

        kin = int(getattr(args, "k_intra", 15))
        kex = int(getattr(args, "k_inter", 1))

        sin = float(getattr(args, "sigma_intra", 0.0) or 0.0)
        sie = float(getattr(args, "sigma_inter", 0.0) or 0.0)
        sin_tag = _fmt_subsigma_tag(sin)
        sie_tag = _fmt_subsigma_tag(sie)

        sc = getattr(args, "inter_weight_scale", 1.0)
        try:
            sc = float(sc)
        except Exception:
            sc = 1.0
        sc_tag = f"{sc:g}"

        return (
            f"__gm_pch_kin{kin}_kex{kex}_{wf}_sig{_safe_tag(sigma_tag)}"
            f"_sin{_safe_tag(sin_tag)}_sie{_safe_tag(sie_tag)}_sc{_safe_tag(sc_tag)}_{und}"
        )

    return f"__gm_{gm}_{und}"


def _run_id(args) -> str:
    """
    run_id：尽可能短，但要保证不会覆盖不同设置的产物。
    """
    model_suffix = _model_suffix(args)
    graph_suffix = _graph_suffix(args)

    # k 可能是 multi-k 下的 KValue(str/int)，这里统一转 str 作为 tag
    k_tag = str(getattr(args, "k", "k"))
    base = (
        f"{args.model}_{args.feature}_k{k_tag}"
        f"_{args.metric}_{args.graph_method}_knn{args.knn_k}"
        f"_max{args.max_nodes}_local{args.local_chunk_size}_gpc{args.global_per_class}"
        f"_s{args.seed}"
    )
    return base + graph_suffix + model_suffix


def _ensure_dirs(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def save_experiment_outputs(
    args,
    results_dir: str,
    results_csv: str,
    per_class_csv: str,
    cm_png_dir: str,
    cm_npy_dir: str,
    global_idx: np.ndarray,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    y_prob_all: np.ndarray,
    m_train: np.ndarray,
    m_val: np.ndarray,
    m_test: np.ndarray,
    test_metrics: dict,
    id2label: dict,
    *,
    graph_dir: str = "",
    diag: dict = None,
    cmdline: str = "",
    run_tag: str = "",
):
    t0 = time.time()
    _ensure_dirs(results_dir, cm_png_dir, cm_npy_dir)

    run_id = _run_id(args)
    if run_tag:
        run_id = f"{run_id}__{run_tag}"

    # 1) all_results.csv  (robust CSV writer; handles commas/JSON safely)
    und_tag = f"ud{1 if bool(getattr(args, 'graph_undirected', True)) else 0}"
    gm = str(getattr(args, "graph_method", "") or "")

    # keep legacy-ish graph_type/graph_param for backward compatibility
    if gm == "mutual":
        graph_type = "mutual_knn"
        graph_param = f"k={int(getattr(args, 'knn_k', 0) or 0)},{und_tag}"
    elif gm == "weighted":
        graph_type = "weighted_knn"
        graph_param = f"k={int(getattr(args, 'knn_k', 0) or 0)},{und_tag}"
    elif gm in ("perclass_hybrid", "perclass", "hybrid"):
        graph_type = "perclass_hybrid"
        sig = float(getattr(args, "sigma", 0.0) or 0.0)
        sig_tag = "auto" if sig <= 0 else f"{sig:g}"
        graph_param = (
            f"kin={int(getattr(args, 'k_intra', 0) or 0)},"
            f"kex={int(getattr(args, 'k_inter', 0) or 0)},"
            f"w={str(getattr(args, 'weight_fn', 'exp') or 'exp')},"
            f"sig={sig_tag},"
            f"{und_tag}"
        )
    elif gm == "mutual_fallback":
        graph_type = "mutual_fallback"
        graph_param = f"k={int(getattr(args, 'knn_k', 0) or 0)},{und_tag}"
    else:
        graph_type = gm or "plain"
        graph_param = f"k={int(getattr(args, 'knn_k', 0) or 0)},{und_tag}"

    # try to keep split_id aligned with historical files when possible
    split_id = str(getattr(args, "split_id", "") or "").strip() or "split_v1"

    row = {
        # ---- legacy base fields ----
        "run_id": run_id,
        "feature_type": str(getattr(args, "feature", "") or ""),
        "k": str(getattr(args, "k", "")),
        "model": str(getattr(args, "model", "") or ""),
        "graph_type": graph_type,
        "graph_param": graph_param,
        "split_id": split_id,
        "seed": int(getattr(args, "seed", 0) or 0),
        "n_train": int(np.sum(m_train)),
        "n_val": int(np.sum(m_val)),
        "n_test": int(np.sum(m_test)),
        "accuracy": float(test_metrics.get("accuracy", 0.0)),
        "macro_precision": float(test_metrics.get("macro_precision", 0.0)),
        "macro_recall": float(test_metrics.get("macro_recall", 0.0)),
        "macro_f1": float(test_metrics.get("macro_f1", 0.0)),
        "micro_f1": float(test_metrics.get("micro_f1", 0.0)),
        "weighted_f1": float(test_metrics.get("weighted_f1", 0.0)),
        "avg_type": str(test_metrics.get("avg_type", "macro")),
        "split": split_id,

        # ---- extended fields (safe to be blank) ----
        "timestamp": int(time.time()),
        "run_tag": run_tag,
        "cmdline": cmdline,
        "base_dir": str(getattr(args, "base_dir", "") or ""),
        "work_dir": str(getattr(args, "work_dir", "") or ""),
        "data_version_id": _hash8(str(getattr(args, "base_dir", "") or "")),

        "normalize": int(bool(getattr(args, "normalize", False))),
        "k_mode": str(getattr(args, "k_mode", "single") or "single"),
        "k_list": str(getattr(args, "k_list", "") or ""),
        "node_feat_k": int(getattr(args, "node_feat_k", 0) or 0),
        "nat_weight_scheme": str(getattr(args, "nat_weight_scheme", "") or ""),
        "nat_weights": str(getattr(args, "nat_weights", "") or ""),

        "hidden_dim": int(getattr(args, "hidden_dim", 0) or 0),
        "dropout": float(getattr(args, "dropout", 0.0) or 0.0),
        "heads": int(getattr(args, "heads", 0) or 0),
        "num_layers": int(getattr(args, "num_layers", 0) or 0),

        "epochs": int(getattr(args, "epochs", 0) or 0),
        "batch_size": int(getattr(args, "batch_size", 0) or 0),
        "lr": float(getattr(args, "lr", 0.0) or 0.0),
        "weight_decay": float(getattr(args, "weight_decay", 0.0) or 0.0),
        "patience": int(getattr(args, "patience", 0) or 0),
        "device": str(getattr(args, "device", "") or ""),

        "graph_method": gm,
        "knn_k": int(getattr(args, "knn_k", 0) or 0),
        "metric": str(getattr(args, "metric", "") or ""),
        "graph_undirected": int(bool(getattr(args, "graph_undirected", True))),
        "sigma": float(getattr(args, "sigma", 0.0) or 0.0),
        "weight_fn": str(getattr(args, "weight_fn", "") or ""),
        "k_intra": int(getattr(args, "k_intra", 0) or 0),
        "k_inter": int(getattr(args, "k_inter", 0) or 0),
        "rebuild_graph": int(bool(getattr(args, "rebuild_graph", False))),

        "graph_seed": int(getattr(args, "seed", 0) or 0),
        "graph_id": "",
        "graph_dir": graph_dir,
        "graph_cache_key": "",
    }

    # diagnostics: store as flat columns to avoid CSV corruption (no raw JSON in one field)
    if diag:
        for k, v in diag.items():
            row[k] = v

    save_results_row(results_csv, row)

    # 2) per_class_metrics.csv（test）
    per_cls = per_class_metrics(y_true_all[m_test], y_pred_all[m_test], id2label=id2label)
    per_header = list(per_cls[0].keys()) if per_cls else []
    if per_header:
        if not os.path.exists(per_class_csv):
            with open(per_class_csv, "w", encoding="utf-8") as f:
                f.write(",".join(per_header) + "\n")
        with open(per_class_csv, "a", encoding="utf-8") as f:
            for r in per_cls:
                f.write(",".join(str(r.get(k, "")) for k in per_header) + "\n")

    # 3) confusion matrix（test）
    cm_png = os.path.join(cm_png_dir, f"{run_id}.png")
    cm_npy = os.path.join(cm_npy_dir, f"{run_id}.npy")
    save_confusion_matrix(
        cm_png,
        cm_npy,
        y_true_all[m_test],
        y_pred_all[m_test],
        id2label,
        title=f"Confusion Matrix (test) | {run_id}",
    )

    # 4) predictions（新增 y_prob）
    pred_dir = os.path.join(results_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    payload = {
        "global_idx": global_idx,
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "y_prob": y_prob_all.astype(np.float32, copy=False),
    }

    np.savez_compressed(
        os.path.join(pred_dir, f"{run_id}.npz"),
        **payload,
    )
    print(f"Saved: {results_csv}, {per_class_csv}, confusion matrices, predictions.")
