#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

# ======== 按实际情况修改这里 =========
BASE_DIR = "data_prepared_from_info_seq"  
# ====================================

LINEAGE_COUNTS_CSV   = os.path.join(BASE_DIR, "lineage_counts_final.csv")
DEDUP_METADATA_CSV   = os.path.join(BASE_DIR, "AllNuclMetadata_dedup.csv")
SPLIT_INDICES_NPZ    = os.path.join(BASE_DIR, "split_indices.npz")
DEDUP_WITH_SPLIT_CSV = os.path.join(BASE_DIR, "AllNuclMetadata_dedup_with_split.csv")


def check_lineages():
    print("=== 1) 检查谱系统计 ===")
    df_lin = pd.read_csv(LINEAGE_COUNTS_CSV)
    # keep_after_threshold 可能是 bool 也可能是 'True'/'False' 字符串，这里统一成字符串比较
    mask_keep = df_lin["keep_after_threshold"].astype(str) == "True"
    n_keep = mask_keep.sum()

    # 一般第一列就是谱系名称，如 'Lineage'
    lineage_col = df_lin.columns[0]
    kept_lineages = df_lin.loc[mask_keep, lineage_col].tolist()

    print(f"满足阈值的谱系数: {n_keep}")
    print("保留的谱系列表:")
    for name in kept_lineages:
        print("  -", name)

    return n_keep, kept_lineages


def check_dedup_and_split():
    print("\n=== 2) 检查去重后样本数 + 划分比例 ===")
    df = pd.read_csv(DEDUP_METADATA_CSV)
    n_total = len(df)
    print(f"AllNuclMetadata_dedup.csv 行数（去重后样本数）: {n_total}")

    splits = np.load(SPLIT_INDICES_NPZ)
    train_idx = splits["train_idx"]
    val_idx   = splits["val_idx"]
    test_idx  = splits["test_idx"]

    print(f"train size: {len(train_idx)}  ({len(train_idx)/n_total:.3f})")
    print(f"val size:   {len(val_idx)}  ({len(val_idx)/n_total:.3f})")
    print(f"test size:  {len(test_idx)}  ({len(test_idx)/n_total:.3f})")

    return df, train_idx, val_idx, test_idx


def make_dedup_with_split(df, train_idx, val_idx, test_idx):
    print("\n=== 3) 生成 AllNuclMetadata_dedup_with_split.csv ===")
    df2 = df.copy()
    df2["split"] = "unused"
    df2.loc[train_idx, "split"] = "train"
    df2.loc[val_idx,  "split"] = "val"
    df2.loc[test_idx, "split"] = "test"

    # 简单 sanity check
    print("train rows in df2:", (df2["split"] == "train").sum())
    print("val rows in df2:  ", (df2["split"] == "val").sum())
    print("test rows in df2: ", (df2["split"] == "test").sum())

    df2.to_csv(DEDUP_WITH_SPLIT_CSV, index=False)
    print("保存完成:", DEDUP_WITH_SPLIT_CSV)


def main():
    if not os.path.exists(BASE_DIR):
        raise FileNotFoundError(f"BASE_DIR 不存在: {BASE_DIR}")

    n_keep, kept_lineages = check_lineages()

    df, train_idx, val_idx, test_idx = check_dedup_and_split()

    # 如果 with_split 文件不存在，则生成；存在的话只是做检查
    if not os.path.exists(DEDUP_WITH_SPLIT_CSV):
        make_dedup_with_split(df, train_idx, val_idx, test_idx)
    else:
        print("\n已存在 AllNuclMetadata_dedup_with_split.csv，不再重复生成。")

    print("\n=== 总结 ===")
    print(f"- 当前满足阈值的谱系数: {n_keep}（目标是 12）")
    print(f"- 去重后样本总数: {len(df)}")
    print("- train/val/test 比例已在上面输出，请确认大致接近 0.8/0.1/0.1")

if __name__ == "__main__":
    main()
