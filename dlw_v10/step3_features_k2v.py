# -*- coding: utf-8 -*-
# step3_features_k2v
#
# 阶段职责：
#   对应原脚本中的“② 特征构建：feature=k2v 分支（仅训练集训练 Word2Vec + 全量 embedding + 缓存）”。
#
# 输入：
#   df/train_idx（来自 step1_dataio）, k 与 k2v 相关参数（来自 args）, model_path/cache_path（来自 step0_cli 路径计算）
#
# 输出：
#   Word2Vec 模型（如需训练则落盘 .model）与 X（np.ndarray 特征矩阵；可选落盘 .npy）
#
# 备注：
#   - 本文件仅做“函数/类移动 + 轻量封装 + import 组织”，不改变原始逻辑分支与默认行为。

import os
import numpy as np
from tqdm.auto import tqdm
from gensim.models import Word2Vec

def get_kmers_sampled(seq: str, k: int, max_kmers: int):
    """采样或完整生成序列的 k-mer 列表，控制长度以节省内存。"""
    m = len(seq) - k + 1
    if m <= 0:
        return []
    if max_kmers <= 0 or max_kmers >= m:
        return [seq[i:i+k] for i in range(m)]
    # 均匀采样索引（可复现）
    idx = np.linspace(0, m - 1, num=max_kmers, dtype=int)
    return [seq[i:i+k] for i in idx]



import os
from gensim.models import Word2Vec

def train_word2vec_on_train(
    df, train_idx, k, model_path,
    vector_size=100, window=5, min_count=1, sg=1,
    max_kmers_per_seq_train=2000, workers=None
):
    # 自动 workers：默认用满 vCPU-1（更稳），你也可以改成用满 vCPU
    if workers is None:
        workers = max(1, (os.cpu_count() or 8) - 1)

    # 可选：限制 BLAS/OMP 线程，避免线程爆炸
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    if os.path.exists(model_path):
        return Word2Vec.load(model_path)

    # 只用训练集序列来构建语料，避免泄露验证/测试信息
    sentences = []
    for i in tqdm(train_idx, desc=f"Build k2v corpus k={k}", unit="seq"):
        seq = str(df.iloc[int(i)]["Sequence"])
        kmers = get_kmers_sampled(seq, k, max_kmers_per_seq_train)
        sentences.append(kmers)

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=workers,
        epochs=5,
    )
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    return model

def embed_k2v(df, model: Word2Vec, k: int, cache_path=None, max_kmers_per_seq_embed=5000):
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)

    dim = model.vector_size
    X = np.zeros((len(df), dim), dtype=np.float32)

    for i in tqdm(range(len(df)), desc=f"k2v embed k={k}", unit="seq"):
        seq = str(df.iloc[i]["Sequence"])
        kmers = get_kmers_sampled(seq, k, max_kmers_per_seq_embed)
        vecs = []
        for token in kmers:
            if token in model.wv:
                vecs.append(model.wv[token])
        if vecs:
            X[i] = np.mean(vecs, axis=0).astype(np.float32)
        else:
            X[i] = np.zeros(dim, dtype=np.float32)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, X)
    return X


# -----------------------------
# Graph: subgraphs kNN within each subgraph
# -----------------------------
