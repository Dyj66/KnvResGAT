# -*- coding: utf-8 -*-
# step5_graph_subgraph_knn
#
# 本文件改动要点：
# 1) 新增构图策略模块化实现：plain / mutual / weighted / perclass_hybrid（均可参数化）。
# 2) 新增严格缓存命中判断：meta.json 与当前构图关键参数完全一致才 cache_hit，否则自动重建。
# 3) 在不破坏默认行为的前提下，扩展 edge_weight（weighted 可用；其它策略可为 None/默认相似度）。

import os
import json
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.metrics import pairwise_distances

try:
    from step2_features_knv import natural_metric_pai
except Exception:
    natural_metric_pai = None


def _stable_json(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _safe_load_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _safe_save_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _remove_graph_cache(out_dir: str):
    if not os.path.exists(out_dir):
        return
    for fn in os.listdir(out_dir):
        if (fn.startswith("graph_") and fn.endswith(".pt")) or (fn == "meta.json"):
            try:
                os.remove(os.path.join(out_dir, fn))
            except OSError:
                pass


def _meta_matches(meta: dict, expected: dict) -> bool:
    """
    仅比较我们关心的 cache_key 子集，避免未来 meta 扩展造成误判。
    """
    m = meta.get("cache_key", None)
    e = expected.get("cache_key", None)
    if m is None or e is None:
        return False
    return _stable_json(m) == _stable_json(e)


# -----------------------------
# Global nodes selection (unchanged)
# -----------------------------
def select_global_nodes_per_class(labels, per_class, seed=0, candidate_idx: Optional[np.ndarray] = None):
    """从每个类别中随机挑选 global node，确保各子图都有跨区域“共享节点”。

    为了避免 label leakage（例如 perclass_hybrid 只允许使用 train 标签信息），可通过 candidate_idx
    将抽样候选限制在特定集合（通常是 train_idx）。
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)

    if candidate_idx is None:
        cand = np.arange(labels.shape[0], dtype=np.int64)
    else:
        cand = np.asarray(candidate_idx, dtype=np.int64)
        cand = cand[(cand >= 0) & (cand < labels.shape[0])]
        cand = np.unique(cand)

    global_nodes: List[int] = []
    for lab in np.unique(labels[cand]):
        idx = cand[labels[cand] == lab]
        if len(idx) <= per_class:
            chosen = idx
        else:
            chosen = rng.choice(idx, size=per_class, replace=False)
        global_nodes.extend(chosen.tolist())

    global_nodes_arr = np.array(sorted(set(global_nodes)), dtype=np.int64)
    return global_nodes_arr


# -----------------------------
# Distance matrix (euclidean / natural)
# -----------------------------
def _pairwise_distance(
    X_sub: np.ndarray,
    metric: str,
    n_jobs: int,
    *,
    X_sub_by_k: Optional[Dict[int, np.ndarray]] = None,
    k_list: Optional[List[int]] = None,
    nat_weights: Optional[List[float]] = None,
) -> np.ndarray:
    metric_lower = str(metric).lower()
    if metric_lower == "euclidean":
        D = pairwise_distances(X_sub, metric="euclidean", n_jobs=n_jobs)
        return D.astype(np.float32)

    if metric_lower == "cosine":
        D = pairwise_distances(X_sub, metric="cosine", n_jobs=n_jobs)
        return D.astype(np.float32)

    if metric_lower == "natural":
        if natural_metric_pai is None:
            raise ImportError("natural_metric_pai not found in step2_features_knv.py; metric='natural' is unavailable in this codebase.")
        if X_sub_by_k is None or not k_list:
            raise ValueError("metric='natural' requires X_sub_by_k and k_list.")
        if nat_weights is None:
            nat_weights = [1.0] * len(k_list)
        if len(nat_weights) != len(k_list):
            raise ValueError("nat_weights length must match k_list length.")

        # 融合距离：sum_i w_i * natural_metric_pai(X_k[i], X_k[j])
        n = X_sub.shape[0]
        D = np.zeros((n, n), dtype=np.float32)
        for wi, kk in zip(nat_weights, k_list):
            Xk = X_sub_by_k[kk]
            # natural_metric_pai 返回 pairwise distances
            Dk = natural_metric_pai(Xk).astype(np.float32)
            D += float(wi) * Dk
        return D

    raise ValueError(f"Unsupported metric: {metric}")


# -----------------------------
# Edge weight utilities
# -----------------------------
def _compute_edge_weight(dist: np.ndarray, weight_fn: str = "exp", sigma: float = 0.0):
    dist = np.asarray(dist, dtype=np.float32)
    if dist.size == 0:
        return dist, {"sigma": float(sigma)}

    if sigma is None or float(sigma) <= 0:
        # auto: median of dist (avoid zero)
        med = float(np.median(dist))
        sigma_use = med if med > 1e-12 else 1.0
    else:
        sigma_use = float(sigma)

    weight_fn = str(weight_fn or "exp").lower()
    if weight_fn == "exp":
        w = np.exp(-dist / sigma_use)
    elif weight_fn == "inv":
        w = 1.0 / (1.0 + dist / sigma_use)
    else:
        raise ValueError(f"Unknown weight_fn: {weight_fn}")
    return w.astype(np.float32), {"sigma": float(sigma_use)}


# -----------------------------
# Graph methods
# -----------------------------
def _build_plain_knn_edges(D: np.ndarray, knn_k: int, graph_undirected: bool):
    n = D.shape[0]
    kk = min(int(knn_k), max(n - 1, 1))
    # 排除 self
    D2 = D.copy()
    np.fill_diagonal(D2, np.inf)
    nbr = np.argsort(D2, axis=1)[:, :kk]

    src = np.repeat(np.arange(n), kk).astype(np.int64)
    dst = nbr.reshape(-1).astype(np.int64)
    dist = D[src, dst].astype(np.float32)

    if graph_undirected:
        src2 = np.concatenate([src, dst])
        dst2 = np.concatenate([dst, src])
        dist2 = np.concatenate([dist, dist])
        src, dst, dist = src2, dst2, dist2

    edge_index = np.vstack([src, dst]).astype(np.int64)
    return edge_index, None, {"edges_raw": int(edge_index.shape[1])}


def _build_mutual_knn_edges(
    D: np.ndarray,
    knn_k: int,
    graph_undirected: bool,
    *,
    weight_fn: str = "exp",
    sigma: float = 0.0,
    # NEW: for mutual_fallback
    fallback_k: int = 0,
    fallback_scale: float = 0.0,
):
    """
    mutual kNN：只保留 i->j 且 j->i 都在 kNN 内的边。可以带权重。

    NEW (mutual_fallback):
      - 若 fallback_k>0 且 fallback_scale>0，则对“孤立点”（degree=0）每个补 fallback_k 条边，
        连接到其最近邻（来自全 kNN 列表），并将该边权重乘以 fallback_scale（弱边）。
      - 不使用任何 label，不会引入信息泄漏。
    """
    n = D.shape[0]
    kk = min(int(knn_k), max(n - 1, 1))
    fbk = max(int(fallback_k), 0)
    fbs = float(fallback_scale)

    D2 = D.copy()
    np.fill_diagonal(D2, np.inf)
    nbr = np.argsort(D2, axis=1)[:, :kk]  # (n, kk)

    # --- build mutual edges (directed list; mutual naturally yields both directions across rows) ---
    src_list = []
    dst_list = []
    dist_list = []

    # For fast membership check: build boolean adjacency of kNN (n x n) for current subgraph size is acceptable (<=2800)
    knn_mask = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), kk)
    cols = nbr.reshape(-1)
    knn_mask[rows, cols] = True

    for i in range(n):
        for j in nbr[i]:
            if j == i:
                continue
            # mutual condition: i in N(j) and j in N(i)
            if knn_mask[j, i]:
                src_list.append(i)
                dst_list.append(int(j))
                dist_list.append(float(D[i, j]))

    if len(src_list) > 0:
        src = np.asarray(src_list, dtype=np.int64)
        dst = np.asarray(dst_list, dtype=np.int64)
        dist = np.asarray(dist_list, dtype=np.float32)
    else:
        src = np.zeros((0,), dtype=np.int64)
        dst = np.zeros((0,), dtype=np.int64)
        dist = np.zeros((0,), dtype=np.float32)

    # --- fallback for isolates ---
    fb_src = []
    fb_dst = []
    fb_dist = []

    # degree on undirected view
    if src.size > 0:
        deg = np.bincount(np.concatenate([src, dst]), minlength=n)
    else:
        deg = np.zeros((n,), dtype=np.int64)

    isolates = np.where(deg == 0)[0]

    if fbk > 0 and fbs > 0 and isolates.size > 0:
        # avoid duplicates
        exist = set(zip(src.tolist(), dst.tolist())) if src.size > 0 else set()

        for i in isolates.tolist():
            # connect to nearest neighbors (from full kNN list)
            taken = 0
            for t in range(kk):
                j = int(nbr[i, t])
                if j == i:
                    continue
                if (i, j) in exist:
                    continue

                d = float(D[i, j])
                fb_src.append(i); fb_dst.append(j); fb_dist.append(d)
                exist.add((i, j))

                if graph_undirected and (j, i) not in exist:
                    fb_src.append(j); fb_dst.append(i); fb_dist.append(d)
                    exist.add((j, i))

                taken += 1
                if taken >= fbk:
                    break

    # --- compute weights (main + fallback) ---
    w_main, extra_w = _compute_edge_weight(dist, weight_fn=weight_fn, sigma=sigma)
    extra = {"tau": extra_w.get("sigma", 1.0), "edges_raw": int(len(src_list)), **extra_w}

    if len(fb_src) > 0:
        fb_src = np.asarray(fb_src, dtype=np.int64)
        fb_dst = np.asarray(fb_dst, dtype=np.int64)
        fb_dist = np.asarray(fb_dist, dtype=np.float32)
        w_fb, _ = _compute_edge_weight(fb_dist, weight_fn=weight_fn, sigma=sigma)
        w_fb = (w_fb * fbs).astype(np.float32)

        src = np.concatenate([src, fb_src])
        dst = np.concatenate([dst, fb_dst])
        w = np.concatenate([w_main, w_fb]).astype(np.float32)

        extra.update({
            "fallback_enabled": True,
            "fallback_k": int(fbk),
            "fallback_scale": float(fbs),
            "fallback_isolates": int(isolates.size),
            "fallback_edges_added": int(len(fb_src)),
        })
    else:
        w = w_main.astype(np.float32)
        extra.update({
            "fallback_enabled": bool(fbk > 0 and fbs > 0),
            "fallback_k": int(fbk),
            "fallback_scale": float(fbs),
            "fallback_isolates": int(isolates.size),
            "fallback_edges_added": 0,
        })

    # NOTE: mutual edges already largely symmetric due to mutual criterion across rows.
    # We do NOT double-symmetrize here; keep as constructed to avoid duplicate explosion.
    edge_index = np.vstack([src, dst]).astype(np.int64)
    return edge_index, w.astype(np.float32), extra
def _build_weighted_knn_edges(
    D: np.ndarray,
    knn_k: int,
    graph_undirected: bool,
    *,
    weight_fn: str = "exp",
    sigma: float = 0.0,
):
    """
    weighted kNN：保留 kNN 边，并根据距离计算权重。
    """
    n = D.shape[0]
    kk = min(int(knn_k), max(n - 1, 1))
    D2 = D.copy()
    np.fill_diagonal(D2, np.inf)
    nbr = np.argsort(D2, axis=1)[:, :kk]

    src = np.repeat(np.arange(n), kk).astype(np.int64)
    dst = nbr.reshape(-1).astype(np.int64)
    dist = D[src, dst].astype(np.float32)

    w, extra_w = _compute_edge_weight(dist, weight_fn=weight_fn, sigma=sigma)
    extra = {"tau": extra_w.get("sigma", 1.0), "edges_raw": int(len(src)), **extra_w}

    if graph_undirected:
        src2 = np.concatenate([src, dst])
        dst2 = np.concatenate([dst, src])
        w2 = np.concatenate([w, w])
        src, dst, w = src2, dst2, w2

    edge_index = np.vstack([src, dst]).astype(np.int64)
    return edge_index, w.astype(np.float32), extra


def _unique_edges(src: np.ndarray, dst: np.ndarray, w: np.ndarray):
    """
    去重：对 (src,dst) 做唯一化，并对重复边取 max 权重（更合理）。
    """
    if src.size == 0:
        return src, dst, w

    # pack to 64-bit key
    key = (src.astype(np.int64) << 32) ^ dst.astype(np.int64)
    order = np.argsort(key)
    key_s = key[order]
    src_s = src[order]
    dst_s = dst[order]
    w_s = w[order]

    uniq_src, uniq_dst, uniq_w = [], [], []
    i = 0
    while i < len(key_s):
        j = i + 1
        best_w = float(w_s[i])
        while j < len(key_s) and key_s[j] == key_s[i]:
            best_w = max(best_w, float(w_s[j]))
            j += 1
        uniq_src.append(int(src_s[i]))
        uniq_dst.append(int(dst_s[i]))
        uniq_w.append(best_w)
        i = j

    return np.asarray(uniq_src, dtype=np.int64), np.asarray(uniq_dst, dtype=np.int64), np.asarray(uniq_w, dtype=np.float32)


def _build_perclass_hybrid_edges(
    D: np.ndarray,
    y_sub: np.ndarray,
    k_intra: int,
    k_inter: int,
    graph_undirected: bool,
    *,
    weight_fn: str = "exp",
    sigma: float = 0.0,
    sigma_intra: float = 0.0,
    sigma_inter: float = 0.0,
    inter_weight_scale: float = 1.0,
):
    """
    perclass_hybrid：
      - 类内：对每个类别做类内 kNN（k_intra）
      - 跨类：对每个点做跨类 kNN（k_inter），以保证图连通性
    注意：
      - 该策略显式依赖标签 y_sub；为避免泄漏，可将未知标签置为 -1。
      - 为提升泛化，可对 inter 边做降权（inter_weight_scale），并支持 intra/inter 分离 sigma。
    """
    n = D.shape[0]
    y_sub = np.asarray(y_sub).astype(int)

    # ---- intra edges
    src_intra, dst_intra, dist_intra = [], [], []
    for lab in np.unique(y_sub):
        if int(lab) < 0:
            continue
        idx = np.where(y_sub == lab)[0]
        if idx.size <= 1:
            continue
        D_in = D[np.ix_(idx, idx)].copy()
        np.fill_diagonal(D_in, np.inf)
        kk = min(int(k_intra), max(int(idx.size) - 1, 1))
        nbr_in = np.argsort(D_in, axis=1)[:, :kk]
        for row_i, nbrs in enumerate(nbr_in):
            i = int(idx[row_i])
            for col_j in nbrs:
                j = int(idx[int(col_j)])
                src_intra.append(i)
                dst_intra.append(j)
                dist_intra.append(float(D[i, j]))

    # ---- inter edges
    src_inter, dst_inter, dist_inter = [], [], []
    if k_inter and k_inter > 0:
        for i in range(n):
            di = D[i].copy()
            di[i] = np.inf
            if y_sub[i] >= 0:
                # 只屏蔽“同类且已知”的节点；unknown(-1) 不屏蔽（避免使用 val/test 真值标签）
                mask_same_known = (y_sub == y_sub[i]) & (y_sub >= 0)
                di[mask_same_known] = np.inf
            if not np.isfinite(di).any():
                continue
            kk = min(int(k_inter), int(np.isfinite(di).sum()))
            nbr = np.argsort(di)[:kk]
            for j in nbr:
                j = int(j)
                if not np.isfinite(D[i, j]):
                    continue
                src_inter.append(i)
                dst_inter.append(j)
                dist_inter.append(float(D[i, j]))

    # arrays
    src_intra = np.asarray(src_intra, dtype=np.int64)
    dst_intra = np.asarray(dst_intra, dtype=np.int64)
    dist_intra = np.asarray(dist_intra, dtype=np.float32)

    src_inter = np.asarray(src_inter, dtype=np.int64)
    dst_inter = np.asarray(dst_inter, dtype=np.int64)
    dist_inter = np.asarray(dist_inter, dtype=np.float32)

    # weights: intra/inter split sigma (<=0 -> fallback to sigma)
    sigma_intra_use = float(sigma_intra) if (sigma_intra is not None and float(sigma_intra) > 0) else float(sigma)
    sigma_inter_use = float(sigma_inter) if (sigma_inter is not None and float(sigma_inter) > 0) else float(sigma)

    w_intra, extra_intra = _compute_edge_weight(dist_intra, weight_fn=weight_fn, sigma=sigma_intra_use)
    w_inter, extra_inter = _compute_edge_weight(dist_inter, weight_fn=weight_fn, sigma=sigma_inter_use)

    # scale inter weights
    inter_scale = float(inter_weight_scale)
    if inter_scale <= 0:
        inter_scale = 0.0
    w_inter = (w_inter * inter_scale).astype(np.float32)

    # concat
    if src_intra.size == 0:
        src, dst, w = src_inter, dst_inter, w_inter
    elif src_inter.size == 0:
        src, dst, w = src_intra, dst_intra, w_intra
    else:
        src = np.concatenate([src_intra, src_inter])
        dst = np.concatenate([dst_intra, dst_inter])
        w = np.concatenate([w_intra, w_inter]).astype(np.float32)

    extra = {
        "k_intra": int(k_intra),
        "k_inter": int(k_inter),
        "edges_intra_raw": int(src_intra.size),
        "edges_inter_raw": int(src_inter.size),
        "edges_raw": int(src.size),
        "weight_fn": str(weight_fn or "exp").lower(),
        "sigma_intra_used": float(extra_intra.get("sigma", sigma_intra_use)),
        "sigma_inter_used": float(extra_inter.get("sigma", sigma_inter_use)),
        "inter_weight_scale": float(inter_scale),
    }

    if graph_undirected:
        src2 = np.concatenate([src, dst])
        dst2 = np.concatenate([dst, src])
        w2 = np.concatenate([w, w])
        src, dst, w = src2, dst2, w2

    # 去重：重复边取 max 权重
    src_u, dst_u, w_u = _unique_edges(src.astype(np.int64), dst.astype(np.int64), w.astype(np.float32))
    edge_index = np.vstack([src_u, dst_u]).astype(np.int64)
    return edge_index, w_u.astype(np.float32), extra


def build_knn_edges(
    X_sub: np.ndarray,
    y_sub: Optional[np.ndarray],
    knn_k: int,
    metric: str,
    n_jobs: int,
    *,
    graph_method: str = "plain",
    graph_undirected: bool = True,
    sigma: float = 0.0,
    weight_fn: str = "exp",
    k_intra: int = 15,
    k_inter: int = 1,
    sigma_intra: float = 0.0,
    sigma_inter: float = 0.0,
    inter_weight_scale: float = 1.0,
    # natural metric only:
    X_sub_by_k: Optional[Dict[int, np.ndarray]] = None,
    k_list: Optional[List[int]] = None,
    nat_weights: Optional[List[float]] = None,
    # mutual_fallback only:
    fallback_k: int = 0,
    fallback_scale: float = 0.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    返回：
      edge_index (2,E), edge_weight (E,), extra(dict)
    """
    D = _pairwise_distance(
        X_sub=X_sub,
        metric=metric,
        n_jobs=n_jobs,
        X_sub_by_k=X_sub_by_k,
        k_list=k_list,
        nat_weights=nat_weights,
    )

    gm = (graph_method or "plain").lower()
    if gm == "plain":
        return _build_plain_knn_edges(D, knn_k=knn_k, graph_undirected=graph_undirected)
    if gm == "mutual":
        return _build_mutual_knn_edges(D, knn_k=knn_k, graph_undirected=graph_undirected, weight_fn=weight_fn, sigma=sigma)
    if gm == "mutual_fallback":
        return _build_mutual_knn_edges(D, knn_k=knn_k, graph_undirected=graph_undirected, weight_fn=weight_fn, sigma=sigma, fallback_k=fallback_k, fallback_scale=fallback_scale)
    if gm == "weighted":
        return _build_weighted_knn_edges(D, knn_k=knn_k, graph_undirected=graph_undirected, weight_fn=weight_fn, sigma=sigma)
    if gm in ("perclass_hybrid", "perclass", "hybrid"):
        if y_sub is None:
            raise ValueError("perclass_hybrid requires y_sub (labels) for the subgraph.")
        return _build_perclass_hybrid_edges(
            D, y_sub=y_sub, k_intra=k_intra, k_inter=k_inter, graph_undirected=graph_undirected,
            weight_fn=weight_fn, sigma=sigma,
            sigma_intra=sigma_intra, sigma_inter=sigma_inter, inter_weight_scale=inter_weight_scale
        )
    raise ValueError(f"Unknown graph_method: {graph_method} (supported: plain, mutual, weighted, perclass_hybrid)")


# -----------------------------
# Main: build / load subgraphs (cache-aware)
# -----------------------------
def build_subgraphs(
    df,
    X,
    labels,
    train_idx,
    val_idx,
    test_idx,
    out_dir,
    max_nodes=2800,
    local_chunk_size=2500,
    global_per_class=20,
    knn_k=15,
    metric="euclidean",
    shuffle_all=True,
    seed=0,
    rebuild_graph: bool = False,
    # -------- natural metric extension (optional) --------
    X_by_k: Optional[Dict[int, np.ndarray]] = None,
    k_list: Optional[List[int]] = None,
    nat_weights: Optional[List[float]] = None,
    node_feat_k: Optional[int] = None,
    # -------- graph method extension (optional; backward compatible) --------
    graph_method: str = "plain",
    graph_undirected: bool = True,
    sigma: float = 0.0,
    weight_fn: str = "exp",
    k_intra: int = 15,
    k_inter: int = 1,
    sigma_intra: float = 0.0,
    sigma_inter: float = 0.0,
    inter_weight_scale: float = 1.0,    # mutual_fallback only:
    fallback_k: int = 1,
    fallback_scale: float = 0.1,
):
    """
    将全量样本拆成若干个包含 local 节点+global 节点的子图，并缓存到磁盘。
    """
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")

    # 强制重建（忽略 cache）
    if rebuild_graph:
        _remove_graph_cache(out_dir)

    # -------- cache key（严格绑定构图相关参数；不影响特征/Scaler 缓存逻辑） --------
    metric_lower = str(metric).lower()
    gm_lower = str(graph_method or "plain").lower()

    cache_key = {
        "graph_method": gm_lower,
        "graph_undirected": bool(graph_undirected),
        "knn_k": int(knn_k),
        "metric": metric_lower,
        "sigma": float(sigma),
        "weight_fn": str(weight_fn or "exp").lower(),
        "k_intra": int(k_intra),
        "k_inter": int(k_inter),
        "sigma_intra": float(sigma_intra),
        "sigma_inter": float(sigma_inter),
        "inter_weight_scale": float(inter_weight_scale),
        "max_nodes": int(max_nodes),
        "local_chunk_size": int(local_chunk_size),
        "global_per_class": int(global_per_class),
        "shuffle_all": bool(shuffle_all),
        "seed": int(seed),
    }

    # perclass_hybrid: 使用 train-only 标签参与构图（val/test 置为 unknown=-1），避免 label leakage
    if gm_lower in ("perclass_hybrid", "perclass", "hybrid"):
        cache_key["perclass_label_scope"] = "train_only"
        cache_key["unknown_label"] = -1
        cache_key["impl_version"] = 2

    # natural 扩展：只在 metric=natural 时纳入 cache_key（避免污染 euclidean 缓存命中）
    if metric_lower == "natural":
        if natural_metric_pai is None:
            raise ImportError("natural_metric_pai not found in step2_features_knv.py; metric='natural' is unavailable in this codebase.")
        cache_key.update({
            "k_list": list(map(int, k_list or [])),
            "nat_weights": list(map(float, nat_weights or [])),
            "node_feat_k": int(node_feat_k) if node_feat_k is not None else None,
        })

    expected_meta = {"cache_key": cache_key}

    # -------- cache hit? --------
    meta = _safe_load_json(meta_path)
    if meta is not None and _meta_matches(meta, expected_meta):
        # cache_hit：直接返回
        files = sorted([fn for fn in os.listdir(out_dir) if fn.startswith("graph_") and fn.endswith(".pt")])
        if len(files) > 0:
            return

    # cache_miss：重建
    _remove_graph_cache(out_dir)

    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(df), dtype=np.int64)
    if shuffle_all:
        rng.shuffle(all_idx)

    if gm_lower in ("perclass_hybrid", "perclass", "hybrid"):
        # 为避免泄漏：global 节点抽样仅使用 train 集候选
        global_nodes = select_global_nodes_per_class(labels, global_per_class, seed=seed, candidate_idx=train_idx)
    else:
        global_nodes = select_global_nodes_per_class(labels, global_per_class, seed=seed)
    graph_paths = []

    cpu = os.cpu_count() or 16
    # n_jobs = min(max(cpu // 4, 1), 16)
    n_jobs = -1  # 使用所有可用 CPU 核心

    gid = 0
    start = 0
    while start < len(all_idx):
        end = min(start + local_chunk_size, len(all_idx))
        local_idx = all_idx[start:end]
        local_idx = np.array(sorted(set(local_idx.tolist())), dtype=np.int64)

        cap = max_nodes - len(local_idx)
        if cap > 0:
            if len(global_nodes) <= cap:
                gsel = global_nodes
            else:
                gsel = rng.choice(global_nodes, size=cap, replace=False)
        else:
            gsel = np.array([], dtype=np.int64)

        sub_idx = np.array(sorted(set(np.concatenate([local_idx, gsel]).tolist())), dtype=np.int64)
        if len(sub_idx) > max_nodes:
            sub_idx = sub_idx[:max_nodes]

        X_sub = X[sub_idx]
        y_sub = labels[sub_idx]

        # perclass_hybrid 构图：只允许使用 train 标签；val/test 标签置为 unknown(-1)
        y_sub_for_graph = y_sub
        if gm_lower in ("perclass_hybrid", "perclass", "hybrid"):
            is_train_sub = np.isin(sub_idx, train_idx)
            y_sub_for_graph = y_sub.copy()
            y_sub_for_graph[~is_train_sub] = -1
        y_sub_for_graph = np.asarray(y_sub_for_graph, dtype=np.int64)

        # natural：为距离融合准备 X_sub_by_k（注意：节点输入特征 X 仍由 step0 控制）
        X_sub_by_k = None
        if metric_lower == "natural":
            if natural_metric_pai is None:
                raise ImportError("natural_metric_pai not found in step2_features_knv.py; metric='natural' is unavailable in this codebase.")
            X_sub_by_k = {k: X_by_k[k][sub_idx] for k in k_list}

        edge_index, edge_weight, extra = build_knn_edges(
            X_sub=X_sub,
            y_sub=y_sub_for_graph,
            knn_k=knn_k,
            metric=metric,
            n_jobs=n_jobs,
            graph_method=gm_lower,
            graph_undirected=graph_undirected,
            sigma=sigma,
            weight_fn=weight_fn,
            k_intra=k_intra,
            k_inter=k_inter,
            sigma_intra=sigma_intra,
            sigma_inter=sigma_inter,
            inter_weight_scale=inter_weight_scale,
            X_sub_by_k=X_sub_by_k,
            k_list=k_list,
            nat_weights=nat_weights,
        )

        g = Data(
            x=torch.from_numpy(X_sub).float(),
            edge_index=torch.from_numpy(edge_index).long(),
            y=torch.from_numpy(y_sub).long(),
        )
        if edge_weight is not None:
            g.edge_weight = torch.from_numpy(edge_weight).float()
        g.global_idx = torch.from_numpy(sub_idx).long()
        g.graph_id = int(gid)
        # 附加一些可追溯信息
        for k, v in (extra or {}).items():
            try:
                setattr(g, k, v)
            except Exception:
                pass

        fn = os.path.join(out_dir, f"graph_{gid:04d}.pt")
        torch.save(g, fn)
        graph_paths.append(fn)

        gid += 1
        start = end

    # 保存 meta
    meta_save = {
        "cache_key": cache_key,
        "n_graphs": int(gid),
        "graph_files": [os.path.basename(p) for p in graph_paths],
    }
    _safe_save_json(meta_path, meta_save)


def load_subgraphs(graph_dir: str) -> List[Data]:
    files = sorted([fn for fn in os.listdir(graph_dir) if fn.startswith("graph_") and fn.endswith(".pt")])
    graphs = [torch.load(os.path.join(graph_dir, f)) for f in files]
    return graphs


def attach_masks(graphs, train_idx, val_idx, test_idx):
    """把全局索引映射成 train/val/test 三个布尔 mask，方便后续计算 loss。"""
    train_set = set(map(int, train_idx.tolist()))
    val_set = set(map(int, val_idx.tolist()))
    test_set = set(map(int, test_idx.tolist()))
    for g in graphs:
        gi = g.global_idx.cpu().numpy().astype(int)
        g.train_mask = torch.from_numpy(np.array([x in train_set for x in gi], dtype=bool))
        g.val_mask = torch.from_numpy(np.array([x in val_set for x in gi], dtype=bool))
        g.test_mask = torch.from_numpy(np.array([x in test_set for x in gi], dtype=bool))


# === DLW_FORCE_FALLBACK_PATCH_V1 ===
# 目的：保证 mutual_fallback 一定“生效”（对 mutual 后的 isolates 强制补边）
# 方式：在文件末尾包一层 _build_mutual_knn_edges 的 wrapper，不侵入原实现。

import numpy as _np

try:
    _orig__build_mutual_knn_edges = _build_mutual_knn_edges
except NameError:
    _orig__build_mutual_knn_edges = None

def _force_connect_isolates(edge_index, edge_weight, D, graph_undirected, weight_fn, sigma, fallback_k, fallback_scale):
    """
    edge_index: np.ndarray shape (2, E) int64
    edge_weight: np.ndarray shape (E,) float32 or None
    D: np.ndarray shape (N, N) float
    """
    N = int(D.shape[0])
    if edge_index is None or edge_index.size == 0:
        src = _np.array([], dtype=_np.int64)
        dst = _np.array([], dtype=_np.int64)
    else:
        src = edge_index[0].astype(_np.int64, copy=False)
        dst = edge_index[1].astype(_np.int64, copy=False)

    # degree
    deg = _np.bincount(_np.concatenate([src, dst]) if src.size else _np.array([], dtype=_np.int64), minlength=N)
    isolates = _np.where(deg == 0)[0]
    isolates_before = int(isolates.size)

    if isolates_before == 0 or fallback_k <= 0 or fallback_scale <= 0:
        return edge_index, edge_weight, isolates_before, isolates_before, 0

    # weight
    def dist_to_w(dist):
        if weight_fn == "none":
            return 1.0
        if weight_fn == "inv":
            return float(1.0 / (dist + 1e-12))
        # default exp
        if sigma is None or sigma <= 0:
            return float(_np.exp(-dist))
        return float(_np.exp(-dist / float(sigma)))

    exist = set(zip(src.tolist(), dst.tolist())) if src.size else set()

    add_src, add_dst, add_w = [], [], []
    k = int(max(1, fallback_k))

    for u in isolates.tolist():
        row = D[u].copy()
        row[u] = _np.inf
        # 取最近的 k 个
        kk = min(k, N-1)
        nbrs = _np.argpartition(row, kth=kk-1)[:kk]
        nbrs = nbrs[_np.argsort(row[nbrs])]
        taken = 0
        for v in nbrs.tolist():
            if not _np.isfinite(row[v]) or v == u:
                continue
            if (u, v) in exist:
                continue
            d = float(row[v])
            w = dist_to_w(d) * float(fallback_scale)
            add_src.append(u); add_dst.append(v); add_w.append(w)
            exist.add((u, v))
            if graph_undirected and (v, u) not in exist:
                add_src.append(v); add_dst.append(u); add_w.append(w)
                exist.add((v, u))
            taken += 1
            if taken >= k:
                break

        # 兜底：如果由于各种原因一个都没加上，强制 argmin
        if taken == 0:
            v = int(row.argmin())
            if v != u and _np.isfinite(row[v]) and (u, v) not in exist:
                d = float(row[v])
                w = dist_to_w(d) * float(fallback_scale)
                add_src.append(u); add_dst.append(v); add_w.append(w)
                exist.add((u, v))
                if graph_undirected and (v, u) not in exist:
                    add_src.append(v); add_dst.append(u); add_w.append(w)
                    exist.add((v, u))

    if len(add_src) == 0:
        isolates_after = isolates_before
        return edge_index, edge_weight, isolates_before, isolates_after, 0

    add_src = _np.array(add_src, dtype=_np.int64)
    add_dst = _np.array(add_dst, dtype=_np.int64)
    add_w   = _np.array(add_w, dtype=_np.float32)

    src2 = _np.concatenate([src, add_src]) if src.size else add_src
    dst2 = _np.concatenate([dst, add_dst]) if dst.size else add_dst

    if edge_weight is None:
        w0 = _np.ones((src.size,), dtype=_np.float32) if src.size else _np.array([], dtype=_np.float32)
    else:
        w0 = edge_weight.astype(_np.float32, copy=False)
    w2 = _np.concatenate([w0, add_w]) if w0.size else add_w

    edge_index2 = _np.vstack([src2, dst2]).astype(_np.int64)
    deg2 = _np.bincount(_np.concatenate([src2, dst2]) if src2.size else _np.array([], dtype=_np.int64), minlength=N)
    isolates_after = int((deg2 == 0).sum())

    edges_added = int(edge_index2.shape[1] - (edge_index.shape[1] if edge_index is not None and edge_index.size else 0))
    return edge_index2, w2, isolates_before, isolates_after, edges_added


def _build_mutual_knn_edges(D, knn_k=15, graph_undirected=True, weight_fn="exp", sigma=0.0, fallback_k=0, fallback_scale=0.0):
    # 先跑原逻辑
    edge_index, edge_weight, extra = _orig__build_mutual_knn_edges(
        D,
        knn_k=knn_k,
        graph_undirected=graph_undirected,
        weight_fn=weight_fn,
        sigma=sigma,
        fallback_k=fallback_k,
        fallback_scale=fallback_scale,
    )

    # 如果不是 mutual_fallback（或参数无效），直接返回
    if not (fallback_k and fallback_scale and fallback_k > 0 and fallback_scale > 0):
        return edge_index, edge_weight, extra

    # 强制补边：让 fallback 一定生效
    try:
        ei2, ew2, iso_b, iso_a, added = _force_connect_isolates(
            edge_index=edge_index,
            edge_weight=edge_weight,
            D=D,
            graph_undirected=graph_undirected,
            weight_fn=weight_fn,
            sigma=sigma,
            fallback_k=fallback_k,
            fallback_scale=fallback_scale,
        )
        extra["fallback_isolates"] = int(iso_b)
        extra["fallback_isolates_after"] = int(iso_a)
        extra["fallback_edges_added"] = int(added)
        extra["fallback_enabled"] = True
        return ei2, ew2, extra
    except Exception as e:
        extra["fallback_error"] = str(e)
        extra["fallback_enabled"] = False
        return edge_index, edge_weight, extra
