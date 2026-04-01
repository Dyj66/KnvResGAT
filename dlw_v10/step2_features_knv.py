# -*- coding: utf-8 -*-
# step2_features_knv
#
# 阶段职责：
#   对应原脚本中的“② 特征构建：feature=knv 分支（KNV 计算 + joblib 并行 + 缓存命中/重建）”。
#   本次改造：新增“多 k 的 KNV bank 计算与缓存” + “自然度量（natural metric）的权重与距离融合接口”。
#
# 输入：
#   df（来自 step1_dataio）, k/seq_col/cache_path/force_rebuild/n_jobs/batch_size（来自 args 与 step0_cli）
#
# 输出：
#   X（np.ndarray 特征矩阵）并可选落盘到 cache_path（.npy）
#   以及 multi-k 时的 X_by_k（dict[k]->X）与自然度量距离矩阵接口（供 step5 构图使用）
#
# 备注：
#   - 本文件仅做“函数/类移动 + 轻量封装 + import 组织”，不改变原始逻辑分支与默认行为。

import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import joblib
from joblib import Parallel, delayed, cpu_count

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


_BASE2INT = {"A": 0, "C": 1, "G": 2, "T": 3}


def _encode_kmer_base4(seq: str):
    v = 0
    for ch in seq:
        if ch not in _BASE2INT:
            return None
        v = (v << 2) | _BASE2INT[ch]
    return v


def knv_one_sequence_equivalent(seq: str, k: int) -> np.ndarray:
    """
    等价 KNV：freq + mean_pos + second central moment (divide by m=n-k+1)
    用 rolling 2-bit 编码避免 substring，速度比 positions 矩阵法快很多。
    """
    n = len(seq)
    m = n - k + 1
    dim = 4 ** k
    if m <= 0:
        return np.zeros(dim * 3, dtype=np.float32)

    cnt = np.zeros(dim, dtype=np.float32)
    s1 = np.zeros(dim, dtype=np.float32)
    s2 = np.zeros(dim, dtype=np.float32)

    mask = (1 << (2 * k)) - 1
    code = 0
    run = 0

    for i, ch in enumerate(seq):
        v = _BASE2INT.get(ch, None)
        if v is None:
            run = 0
            code = 0
            continue
        code = ((code << 2) | v) & mask
        run += 1
        if run >= k:
            # k-mer 起始位置（1-based）
            pos = float(i - k + 2)
            idx = code
            cnt[idx] += 1.0
            s1[idx] += pos
            s2[idx] += pos * pos

    mean_pos = np.zeros(dim, dtype=np.float32)
    cm2 = np.zeros(dim, dtype=np.float32)

    nz = cnt > 0
    mean_pos[nz] = s1[nz] / cnt[nz]
    cm2[nz] = (s2[nz] - (s1[nz] * s1[nz]) / cnt[nz]) / float(m)

    return np.concatenate([cnt, mean_pos, cm2], axis=0).astype(np.float32)


@contextmanager
def tqdm_joblib(tqdm_object):
    """
    让 joblib 并行任务在完成时更新 tqdm（真实进度，而不是“提交任务进度”）
    """
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_cb = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_cb
        tqdm_object.close()


def compute_knv_features(
    df: pd.DataFrame,
    k: int,
    seq_col: str = "Sequence",
    cache_path: Optional[str] = None,
    force_rebuild: bool = False,
    n_jobs: int = 0,
    batch_size: int = 64,
):
    """
    参考你 3.1-knv-four-model.py 的方法：joblib Parallel 并行计算。
    这里只把单条序列的 KNV 计算换成等价的高效实现，避免超慢/爆内存。
    """
    if cache_path and os.path.exists(cache_path) and (not force_rebuild):
        return np.load(cache_path)

    # 逐条取出序列文本，之后并行计算特征
    seqs = df[seq_col].astype(str).tolist()
    n = len(seqs)
    dim = 3 * (4 ** k)

    # 你的机器是 15 vCPU：这里默认用到 15（或 cpu_count 上限）
    if n_jobs <= 0:
        n_jobs = min(cpu_count(), 15)

    print(f"  - KNV joblib workers: {n_jobs}, batch_size={batch_size}")

    # tqdm_joblib: 让 joblib 的每个 batch 结束时更新进度条
    with tqdm_joblib(tqdm(total=n, desc=f"KNV k={k}", unit="seq")):
        vecs = Parallel(n_jobs=n_jobs, prefer="processes", batch_size=batch_size)(
            delayed(knv_one_sequence_equivalent)(s, k) for s in seqs
        )

    X = np.vstack(vecs).astype(np.float32)
    assert X.shape == (n, dim), f"KNV dim mismatch: got {X.shape}, expected {(n, dim)}"

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, X)

    return X


# -----------------------------
# Multi-k bank + Natural metric
# -----------------------------
def parse_k_list(k_list_str: str) -> List[int]:
    """
    解析类似 "3,4,5,6" 的 k_list。
    允许空格；自动去重并排序（目录命名与缓存更稳定）。
    """
    if k_list_str is None:
        return []
    parts = [p.strip() for p in str(k_list_str).split(",") if p.strip() != ""]
    ks = []
    for p in parts:
        try:
            ks.append(int(p))
        except Exception:
            raise ValueError(f"Invalid k in --k_list: {p!r}")
    ks = sorted(set(ks))
    return ks


def compute_knv_bank(
    df: pd.DataFrame,
    k_list: List[int],
    seq_col: str,
    base_feat_root: str,
    force_rebuild: bool,
    n_jobs: int,
    batch_size: int,
) -> Dict[int, np.ndarray]:
    """
    计算并缓存多个 k 的 KNV 特征，返回 dict[k] -> X_k。
    落盘规则（保持 single 一致）：
      base_feat_root/k{K}/X_knv_k{K}.npy
    """
    X_by_k: Dict[int, np.ndarray] = {}
    for k in k_list:
        feat_dir_k = os.path.join(base_feat_root, f"k{k}")
        os.makedirs(feat_dir_k, exist_ok=True)
        feat_path_k = os.path.join(feat_dir_k, f"X_knv_k{k}.npy")
        Xk = compute_knv_features(
            df=df,
            k=k,
            seq_col=seq_col,
            cache_path=feat_path_k,
            force_rebuild=force_rebuild,
            n_jobs=n_jobs,
            batch_size=batch_size,
        )
        X_by_k[k] = Xk
    return X_by_k


def make_natural_weights(k_list: List[int], scheme: str = "pow2", weights_str: str = "") -> List[float]:
    """
    自然度量权重：
      D(S1,S2) = sum_{k in k_list} w_k * d_k(S1,S2)
    其中 d_k 为 k 对应 KNV 的欧氏距离。

    默认 scheme=pow2：按你图中定义：
      w_1 = 1
      w_k = 1 / (2^k)  (k>1)

    也允许传入 --nat_weights 覆盖（与 k_list 等长，逗号分隔）。
    """
    k_list = list(k_list)

    if weights_str:
        parts = [p.strip() for p in str(weights_str).split(",") if p.strip() != ""]
        w = []
        for p in parts:
            try:
                w.append(float(p))
            except Exception:
                raise ValueError(f"Invalid weight in --nat_weights: {p!r}")
        if len(w) != len(k_list):
            raise ValueError(f"--nat_weights length ({len(w)}) must match k_list length ({len(k_list)}).")
        return w

    scheme = (scheme or "pow2").lower()
    if scheme != "pow2":
        raise ValueError(f"Unknown nat weight scheme: {scheme}")

    w = []
    for k in k_list:
        if k == 1:
            w.append(1.0)
        else:
            w.append(1.0 / float(2 ** k))
    return w


def natural_metric_pairwise_dist(
    X_sub_by_k: Dict[int, np.ndarray],
    k_list: List[int],
    nat_weights: List[float],
    n_jobs: int = 4,
) -> np.ndarray:
    """
    计算自然度量的 pairwise distance matrix（对称）：
      D = sum_k w_k * pairwise_distances(X_k, metric="euclidean")

    注意：
      - 这里严格按“距离融合”实现，不做特征拼接近似。
      - 仅用于构图（kNN 近邻检索），输出 float32。
    """
    from sklearn.metrics import pairwise_distances  # 复用已有依赖（step5 已使用 sklearn）

    if len(k_list) != len(nat_weights):
        raise ValueError("k_list and nat_weights length mismatch.")

    D_sum = None
    for k, w in zip(k_list, nat_weights):
        if k not in X_sub_by_k:
            raise ValueError(f"Missing X for k={k} in X_sub_by_k.")
        Dk = pairwise_distances(X_sub_by_k[k], metric="euclidean", n_jobs=n_jobs)
        if D_sum is None:
            D_sum = (w * Dk)
        else:
            D_sum += (w * Dk)

    if D_sum is None:
        raise ValueError("Empty k_list for natural metric.")

    return D_sum.astype(np.float32)


def natural_metric_pai(Xk: np.ndarray, n_jobs: int = -1) -> np.ndarray:
    """
    兼容接口：供 step5_graph_subgraph_knn.py 在 metric='natural' 分支中调用的
    “单个 k 的 pairwise distance”函数。

    说明：
      - step5 会对不同 k 的距离矩阵做加权求和（D = sum_k w_k * Dk）。
      - 这里按 KNV 的欧氏距离计算 Dk，并返回 float32。
    """
    from sklearn.metrics import pairwise_distances
    return pairwise_distances(Xk, metric="euclidean", n_jobs=n_jobs).astype(np.float32)


# -----------------------------
# Feature: kmer2vec (train on train only + sampling)
# -----------------------------
# （k2v 已在 step3_features_k2v.py 中实现；此处保留分隔注释以匹配原工程结构。）
