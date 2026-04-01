# -*- coding: utf-8 -*-
# step1_dataio
#
# 阶段职责：
#   对应原脚本中的“① 数据与标签：读取 AllNuclMetadata_dedup.csv + split_indices.npz + 标签映射”。
#
# 输入：
#   base_dir（来自 step0_cli 解析出的 args.base_dir）, label_col（args.label_col）
#
# 输出：
#   df/train_idx/val_idx/test_idx/label2id/id2label（内存对象）
#
# 备注：
#   - 本文件仅做“函数/类移动 + 轻量封装 + import 组织”，不改变原始逻辑分支与默认行为。
#   - 仅新增少量 print 形成“故事线”日志，便于复盘数据读取与标签映射过程。

import os
import time
import numpy as np
import pandas as pd


def _fmt_kv(**kv) -> str:
    """把 kv 格式化为稳定可 grep 的 '键=值 | 键=值' 形式。"""
    parts = []
    for k, v in kv.items():
        parts.append(f"{k}={v}")
    return " | ".join(parts)


def _log(status: str, stage: str, **kv):
    """
    统一日志格式（中文内容 + 稳定前缀）：
      [STEP1][START] 阶段名 | 键=值 | ...
      [STEP1][DONE ] 阶段名 | 键=值 | ...
      [STEP1][CHECK] 阶段名 | ...
      [STEP1][ERROR] 阶段名 | ...
    """
    msg = _fmt_kv(**kv) if kv else ""
    if msg:
        print(f"[STEP1][{status}] {stage} | {msg}")
    else:
        print(f"[STEP1][{status}] {stage}")


def load_metadata_and_split(base_dir: str, label_col="Lineage"):
    """读取预处理好的样本元数据以及训练/验证/测试划分索引。"""
    t0 = time.time()
    # _log("START", "开始读取元数据与划分索引", base_dir=base_dir, 标签列=label_col)

    # ---------- 1) 输入路径检查 ----------
    meta_path = os.path.join(base_dir, "AllNuclMetadata_dedup.csv")
    split_path = os.path.join(base_dir, "split_indices.npz")

    # _log("START", "检查输入文件是否存在", 元数据CSV=meta_path, 划分索引NPZ=split_path)

    if not os.path.exists(meta_path):
        # _log("ERROR", "检查输入文件是否存在", 缺失文件=meta_path)
        raise FileNotFoundError(f"Missing: {meta_path}")
    # _log("CHECK", "检查输入文件是否存在", 已找到=meta_path)

    if not os.path.exists(split_path):
        # _log("ERROR", "检查输入文件是否存在", 缺失文件=split_path)
        raise FileNotFoundError(f"Missing: {split_path}")
    # _log("CHECK", "检查输入文件是否存在", 已找到=split_path)

    # _log("DONE ", "检查输入文件是否存在", 耗时=f"{time.time() - t0:.2f}s")

    # ---------- 2) 读取元数据 CSV ----------
    t_csv = time.time()
    # _log("START", "读取元数据CSV", 路径=meta_path)
    df = pd.read_csv(meta_path)

    # 列名太长会刷屏：只展示前 8 个列名
    cols_preview = list(df.columns)[:8] + (["..."] if df.shape[1] > 8 else [])
    # _log(
        # "DONE ",
        # "读取元数据CSV",
        # 行数=int(len(df)),
        # 列数=int(df.shape[1]),
        # 列名预览=cols_preview,
        # 耗时=f"{time.time() - t_csv:.2f}s",
    # )

    # ---------- 3) 读取 split 索引 ----------
    t_sp = time.time()
    # _log("START", "读取训练/验证/测试划分索引", 路径=split_path)
    sp = np.load(split_path)

    # 这里依赖文件内的键名：train_idx / val_idx / test_idx
    keys = list(sp.keys())
    train_idx = sp["train_idx"]
    val_idx = sp["val_idx"]
    test_idx = sp["test_idx"]

    # _log(
    #     "DONE ",
    #     "读取训练/验证/测试划分索引",
    #     键列表=keys,
    #     训练集样本数=int(train_idx.shape[0]),
    #     验证集样本数=int(val_idx.shape[0]),
    #     测试集样本数=int(test_idx.shape[0]),
    #     索引dtype=str(train_idx.dtype),
    #     耗时=f"{time.time() - t_sp:.2f}s",
    # )

    # ---------- 4) 标签映射（label_col -> df['label']） ----------
    t_map = time.time()
    # _log("START", "构建标签映射并写入df['label']", 标签列=label_col)

    if label_col not in df.columns:
        # _log("ERROR", "构建标签映射并写入df['label']", 原因="标签列不在元数据中", 标签列=label_col)
        raise KeyError(f"label_col not found in metadata columns: {label_col}")

    labels_sorted = sorted(df[label_col].unique().tolist())
    label2id = {lab: i for i, lab in enumerate(labels_sorted)}
    id2label = {i: lab for lab, i in label2id.items()}

    # 打印少量示例映射，便于快速确认
    ex = list(label2id.items())[:3]
    # _log(
    #     "CHECK",
    #     "构建标签映射并写入df['label']",
    #     类别数=int(len(label2id)),
    #     映射示例前3项=ex,
    # )

    df["label"] = df[label_col].map(label2id).astype(int)

    # _log(
    #     "DONE ",
    #     "构建标签映射并写入df['label']",
    #     label列dtype=str(df["label"].dtype),
    #     label最小值=int(df["label"].min()) if len(df) > 0 else None,
    #     label最大值=int(df["label"].max()) if len(df) > 0 else None,
    #     耗时=f"{time.time() - t_map:.2f}s",
    # )

    # ---------- 5) 汇总 ----------
    # _log(
    #     "DONE ",
    #     "完成：读取元数据与划分索引",
    #     总样本数=int(len(df)),
    #     训练集样本数=int(train_idx.shape[0]),
    #     验证集样本数=int(val_idx.shape[0]),
    #     测试集样本数=int(test_idx.shape[0]),
    #     类别数=int(len(label2id)),
    #     总耗时=f"{time.time() - t0:.2f}s",
    # )

    return df, train_idx, val_idx, test_idx, label2id, id2label


# -----------------------------
# Feature: KNV (efficient)
# -----------------------------
