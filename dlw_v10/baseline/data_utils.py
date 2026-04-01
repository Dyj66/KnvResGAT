import os
import itertools
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import pairwise_distances

import torch
from torch_geometric.data import Data

# 进度条（用于 GPU NV 模式）
from tqdm.auto import tqdm

# 尝试导入 CuPy（可选，用于 GPU 计算 NV 特征）
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


# =========================
# 1. 读数据 & 标签编码
# =========================

def load_metadata_and_split(
    base_dir: str,
    meta_name: str = "AllNuclMetadata_dedup.csv",
    split_name: str = "split_indices.npz",
    label_col: str = "Lineage",
):
    meta_path = os.path.join(base_dir, meta_name)
    split_path = os.path.join(base_dir, split_name)

    df = pd.read_csv(meta_path)
    splits = np.load(split_path)
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    unique_labels = sorted(df[label_col].unique())
    label2id = {lab: i for i, lab in enumerate(unique_labels)}
    id2label = {i: lab for lab, i in label2id.items()}

    df["label"] = df[label_col].map(label2id).astype(int)
    return df, train_idx, val_idx, test_idx, label2id, id2label


# =========================
# 2. 6-mer 自然向量特征
# =========================

def _calculate_kmer_natural_vector(sequence: str, k: int, xp):
    sequence = str(sequence)
    n = len(sequence)
    bases = ['A', 'C', 'G', 'T']
    kmer_keys = [''.join(p) for p in itertools.product(bases, repeat=k)]
    total_kmers = len(kmer_keys)

    kmer_index = {kmer: idx for idx, kmer in enumerate(kmer_keys)}
    positions = xp.zeros((total_kmers, max(n - k + 1, 1)), dtype=xp.int32)

    for i in range(n - k + 1):
        kmer = sequence[i:i + k]
        if kmer in kmer_index:
            idx = kmer_index[kmer]
            positions[idx, i] = 1

    kmer_freq = positions.sum(axis=1)
    valid = kmer_freq > 0
    pos_axis = xp.arange(1, positions.shape[1] + 1, dtype=xp.float32)

    kmer_avg_pos = xp.zeros_like(kmer_freq, dtype=xp.float32)
    if valid.any():
        kmer_avg_pos[valid] = (positions[valid] * pos_axis).sum(axis=1) / kmer_freq[valid]

    mean_positions = kmer_avg_pos[:, None]
    central_moments = xp.zeros_like(kmer_freq, dtype=xp.float32)
    if valid.any():
        central_moments[valid] = (
            positions[valid] * (pos_axis - mean_positions[valid]) ** 2
        ).sum(axis=1) / positions.shape[1]

    vec = xp.concatenate([
        kmer_freq.astype(xp.float32),
        kmer_avg_pos.astype(xp.float32),
        central_moments.astype(xp.float32),
    ])
    if xp is cp:
        vec = cp.asnumpy(vec)
    return np.asarray(vec, dtype=np.float32)


def build_features_kmerNV(
    df: pd.DataFrame,
    seq_col: str = "Sequence",
    k: int = 6,
    n_jobs: Optional[int] = None,
    use_gpu: bool = False,
):
    """
    为每条序列计算 k-mer 自然向量特征。
    增加了进度信息：
      - CPU：joblib verbose 输出进度
      - GPU：tqdm 进度条
    """
    sequences = df[seq_col].tolist()
    n = len(sequences)

    # 自动决定 CPU 核心数
    if n_jobs is None:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        n_jobs = max(cpu_count - 1, 1)

    if use_gpu and GPU_AVAILABLE:
        xp = cp
        print(f"Using GPU(CuPy) for k-mer NV on {n} sequences ...")
        vectors = []
        for seq in tqdm(sequences, desc="NV (GPU)", unit="seq"):
            vectors.append(_calculate_kmer_natural_vector(seq, k, xp))
    else:
        xp = np
        print(f"Using CPU Parallel for k-mer NV on {n} sequences, n_jobs={n_jobs} ...")
        # verbose=10 会打印分块进度，例如 "Done 1000 out of 50000"
        vectors = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(_calculate_kmer_natural_vector)(seq, k, xp)
            for seq in sequences
        )

    X = np.stack(vectors, axis=0).astype(np.float32)
    print("k-mer NV feature shape:", X.shape)
    return X


# =========================
# 3. 6-mer2vec 特征
# =========================

def _get_kmers(sequence: str, k: int):
    sequence = str(sequence)
    return [sequence[i:i + k] for i in range(len(sequence) - k + 1)]


def build_features_kmer2vec(
    df: pd.DataFrame,
    seq_col: str = "Sequence",
    k: int = 6,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    sg: int = 1,
):
    from gensim.models import Word2Vec

    print("Preparing k-mer sentences for kmer2vec ...")
    sentences = df[seq_col].apply(lambda s: _get_kmers(s, k)).tolist()

    print("Training kmer2vec model ...")
    model = Word2Vec(
        sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=24,
    )

    print("Building kmer2vec sequence embeddings ...")
    embeddings = []
    for sentence in sentences:
        vecs = [model.wv[kmer] for kmer in sentence if kmer in model.wv]
        if len(vecs) > 0:
            emb = np.mean(vecs, axis=0)
        else:
            emb = np.zeros(vector_size, dtype=np.float32)
        embeddings.append(emb)

    X = np.stack(embeddings, axis=0).astype(np.float32)
    print("kmer2vec feature shape:", X.shape)
    return X


# =========================
# 4. 图构建（多策略，带多核信息）
# =========================

def build_graph_from_features(
    X: np.ndarray,
    mode: str = "mean_std",
    param: float = 1.0,
    metric: str = "euclidean",
    n_jobs: Optional[int] = None,
):
    """
    根据特征矩阵 X 构图，返回 edge_index & edge_weight。

    增强版：
      - 自动限制 n_jobs，避免 OpenBLAS 线程数超过 128。
    """
    # 自动决定 n_jobs：适度并行，避免过多进程
    if n_jobs is None:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        # 为了安全，最多 32 个 worker；也不要太少，选大约 1/4 核心
        n_jobs = min(max(cpu_count // 4, 1), 32)

    n = X.shape[0]
    print(f"Computing pairwise distances for graph (n={n}, metric={metric}, n_jobs={n_jobs}) ...")

    # 这里会触发 sklearn + OpenBLAS 的计算，BLAS 线程数已经在脚本顶部用环境变量限制为 1
    D = pairwise_distances(X, metric=metric, n_jobs=n_jobs)
    print("Pairwise distances computed, building graph edges ...")

    triu_i, triu_j = np.triu_indices(n, k=1)
    dists = D[triu_i, triu_j]

    edges_i = []
    edges_j = []
    edge_w = []

    if mode == "mean_std":
        threshold = dists.mean() + param * dists.std()
        print(f"[mean_std] threshold = mean + {param} * std = {threshold:.4f}")
        mask = dists < threshold
        sel_i = triu_i[mask]
        sel_j = triu_j[mask]
        edges_i.extend(sel_i.tolist() + sel_j.tolist())
        edges_j.extend(sel_j.tolist() + sel_i.tolist())
        edge_w.extend(D[sel_i, sel_j].tolist() + D[sel_j, sel_i].tolist())

    elif mode == "percentile":
        threshold = np.percentile(dists, param)
        print(f"[percentile] threshold = {param}th percentile = {threshold:.4f}")
        mask = dists < threshold
        sel_i = triu_i[mask]
        sel_j = triu_j[mask]
        edges_i.extend(sel_i.tolist() + sel_j.tolist())
        edges_j.extend(sel_j.tolist() + sel_i.tolist())
        edge_w.extend(D[sel_i, sel_j].tolist() + D[sel_j, sel_i].tolist())

    elif mode == "knn":
        k = int(param)
        print(f"[knn] k = {k}")
        for i in range(n):
            idx = np.argsort(D[i])
            neighbors = [j for j in idx if j != i][:k]
            for j in neighbors:
                edges_i.append(i)
                edges_j.append(j)
                edge_w.append(D[i, j])
                edges_i.append(j)
                edges_j.append(i)
                edge_w.append(D[j, i])
    else:
        raise ValueError(f"Unknown graph mode: {mode}")

    edge_index = np.vstack([
        np.array(edges_i, dtype=np.int64),
        np.array(edges_j, dtype=np.int64),
    ])
    edge_weight = np.array(edge_w, dtype=np.float32) if edge_w else None

    print(f"Graph built: num_nodes={n}, num_edges={edge_index.shape[1]}")
    return edge_index, edge_weight


# =========================
# 5. 转 PyG Data
# =========================

def build_pyg_data(
    X: np.ndarray,
    labels: np.ndarray,
    edge_index: np.ndarray,
    edge_weight,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
):
    x = torch.from_numpy(X).float()
    y = torch.from_numpy(labels).long()
    ei = torch.from_numpy(edge_index).long()
    data = Data(x=x, y=y, edge_index=ei)

    if edge_weight is not None:
        data.edge_weight = torch.from_numpy(edge_weight).float()

    n = X.shape[0]
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data
