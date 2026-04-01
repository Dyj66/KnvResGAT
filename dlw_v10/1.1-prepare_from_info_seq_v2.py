#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prepare_from_info_seq_v2.py

从 info/ + seq/ 原始数据重新构建 SARS-CoV-2 数据集，并完成：
1. 合并 info TSV 与 seq FASTA 为 AllNuclMetadata_raw_merged.csv
2. 质量控制（长度 / 简并碱基 / 宿主）
3. 按谱系样本数阈值过滤（MIN_LINEAGE_COUNT = 1550）
4. 去重（Sequence_ID + Sequence）
5. 按 Lineage 分层的 train/val/test 固定划分（80/10/10）
6. 导出：
   - AllNuclMetadata_raw_merged.csv
   - metadata_QC_flagged.csv
   - lineage_counts_final.csv
   - AllNuclMetadata_full.csv
   - AllNuclMetadata_dedup.csv
   - AllNuclMetadata_dedup_with_split.csv
   - split_indices.npz
   - data_summary.md
   - prepare_config_snapshot.json
"""

import os
import json
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from Bio import SeqIO

# =========================
# ======= CONFIG ==========
# =========================

# 1. 原始数据目录：请根据你现在 info / seq 的实际路径修改这里
INFO_DIR = "/Users/dyj/Desktop/组/2-VirusDB/3-新冠数据集/info"   # 例如 "/root/autodl-tmp/xinguan/info"
SEQ_DIR  = "/Users/dyj/Desktop/组/2-VirusDB/3-新冠数据集/seq"    # 例如 "/root/autodl-tmp/xinguan/seq"

# 2. 输出目录（建议是一个新的空目录）
OUTPUT_DIR = "data_prepared_from_info_seq"

# 3. 列名 & 标签配置
LINEAGE_COL = "Lineage"    # 谱系列（info 的列名应该就是 Lineage）
SEQ_COL     = "Sequence"   # 序列列
HOST_COL    = "Host"       # 如果 info 里没有 Host 列，可以设为 None

# 4. QC 规则
MIN_SEQ_LEN = 29000
MAX_SEQ_LEN = 30000
ALLOWABLE_BASES = set("ACGT")  # 只允许 A/C/G/T，其他视作简并/异常碱基

# 5. 谱系样本数过滤 —— 已改为 1550
MIN_LINEAGE_COUNT = 1550
MAX_LINEAGE_COUNT = 100000

# 6. 划分比例与随机种子
TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1
TEST_RATIO  = 0.1
SPLIT_RANDOM_STATE = 42

# 7. 输出文件名
RAW_MERGED_CSV        = "AllNuclMetadata_raw_merged.csv"
QC_FLAGGED_CSV        = "metadata_QC_flagged.csv"
LINEAGE_COUNTS_CSV    = "lineage_counts_final.csv"
FULL_METADATA_CSV     = "AllNuclMetadata_full.csv"
DEDUP_METADATA_CSV    = "AllNuclMetadata_dedup.csv"
DEDUP_WITH_SPLIT_CSV  = "AllNuclMetadata_dedup_with_split.csv"
SPLIT_INDICES_NPZ     = "split_indices.npz"
DATA_SUMMARY_MD       = "data_summary.md"
CONFIG_SNAPSHOT_JSON  = "prepare_config_snapshot.json"


# =========================
# ===== 工具函数 ==========
# =========================

def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def list_pairs(info_dir: str, seq_dir: str) -> Dict[str, Dict[str, str]]:
    """
    在 info_dir 和 seq_dir 中查找 .tsv / .fasta 文件，按文件名（不含后缀）匹配成一对。
    返回:
        { base_name: {"tsv": tsv_path, "fasta": fasta_path}, ...}
    """
    tsv_map: Dict[str, str] = {}
    fasta_map: Dict[str, str] = {}

    for fn in os.listdir(info_dir):
        if fn.lower().endswith(".tsv"):
            base = os.path.splitext(fn)[0]
            tsv_map[base] = os.path.join(info_dir, fn)

    for fn in os.listdir(seq_dir):
        if fn.lower().endswith(".fasta") or fn.lower().endswith(".fa"):
            base = os.path.splitext(fn)[0]
            fasta_map[base] = os.path.join(seq_dir, fn)

    common = sorted(set(tsv_map.keys()) & set(fasta_map.keys()))
    if not common:
        raise RuntimeError(
            f"未在 {info_dir} 和 {seq_dir} 中找到匹配的 .tsv/.fasta 文件，请检查路径或文件名。"
        )

    pairs = {b: {"tsv": tsv_map[b], "fasta": fasta_map[b]} for b in common}
    print("找到以下谱系/文件前缀：")
    for b in common:
        print(f"  - {b}:")
        print(f"      TSV   = {tsv_map[b]}")
        print(f"      FASTA = {fasta_map[b]}")
    return pairs


def load_info_tsv(path: str) -> pd.DataFrame:
    """
    读取单个 info TSV：
    - sep='\t'
    - 列名空格 -> 下划线
    - Virus_name 中的空格 -> '_'
    """
    df = pd.read_csv(path, sep="\t")
    df.columns = df.columns.str.replace(" ", "_")

    if "Virus_name" in df.columns:
        df["Virus_name"] = df["Virus_name"].astype(str).str.replace(" ", "_")

    return df


def fasta_to_dataframe(fasta_file: str) -> pd.DataFrame:
    """使用 Biopython 读取 fasta，输出 Sequence_ID / Description / Sequence 列"""
    records = list(SeqIO.parse(fasta_file, "fasta"))
    data = {
        "Sequence_ID": [r.id for r in records],
        "Description": [r.description for r in records],
        "Sequence": [str(r.seq) for r in records],
    }
    return pd.DataFrame(data)


def build_sequence_id_for_info(df_info: pd.DataFrame) -> pd.DataFrame:
    """
    按之前 ipynb 的方式构造 Sequence_ID:
        Sequence_ID = Virus_name + '|' + Accession_ID + '|' + Collection_date
    """
    required_cols = ["Virus_name", "Accession_ID", "Collection_date"]
    missing = [c for c in required_cols if c not in df_info.columns]
    if missing:
        raise ValueError(
            f"info 表缺少构造 Sequence_ID 所需列: {missing}\n"
            f"当前列：{list(df_info.columns)}"
        )
    df_info = df_info.copy()
    df_info["Sequence_ID"] = (
        df_info["Virus_name"].astype(str)
        + "|"
        + df_info["Accession_ID"].astype(str)
        + "|"
        + df_info["Collection_date"].astype(str)
    )
    return df_info


def merge_one_pair(tsv_path: str, fasta_path: str) -> pd.DataFrame:
    """
    读取一个谱系的 tsv + fasta，并做 merge。
    返回：包含 info + 序列 的 df_merged。
    """
    print(f"\n[MERGE] TSV:   {tsv_path}")
    print(f"[MERGE] FASTA: {fasta_path}")

    df_info = load_info_tsv(tsv_path)
    df_info = build_sequence_id_for_info(df_info)

    df_fasta = fasta_to_dataframe(fasta_path)

    # inner join on Sequence_ID
    df_merged = pd.merge(df_info, df_fasta, on="Sequence_ID", how="inner")

    print(f"  info rows:  {len(df_info)}")
    print(f"  fasta rows: {len(df_fasta)}")
    print(f"  merged rows:{len(df_merged)}")

    # 只保留关心的列（如果缺少则自动跳过）
    cols_we_want = [
        "Virus_name",
        "Accession_ID",
        "Collection_date",
        "Passage",
        "Lineage",
        "Clade",
        "Host",
        "Sequence_ID",
        "Sequence",
    ]
    existing_cols = [c for c in cols_we_want if c in df_merged.columns]
    df_trim = df_merged[existing_cols].copy()

    return df_trim


def build_raw_merged_from_info_seq(info_dir: str, seq_dir: str) -> pd.DataFrame:
    """
    扫描 info_dir & seq_dir，匹配所有 tsv/fasta，对每个谱系做 merge 并拼接。
    最终返回类似 AllNuclMetadata 的大表。
    """
    pairs = list_pairs(info_dir, seq_dir)
    merged_list = []

    for base, paths in pairs.items():
        df_merged = merge_one_pair(paths["tsv"], paths["fasta"])
        merged_list.append(df_merged)

    df_all = pd.concat(merged_list, ignore_index=True)
    print("\n=== 完成所有谱系合并 ===")
    print("Raw merged shape:", df_all.shape)
    print(df_all.head())
    return df_all


# =========================
# ==== QC & 划分函数 ======
# =========================

def add_qc_flags(df: pd.DataFrame) -> pd.DataFrame:
    """添加 QC 标记列：长度 / 简并碱基 / Host（可选）"""
    df = df.copy()
    # 序列长度
    df["seq_len"] = df[SEQ_COL].astype(str).str.len()
    df["length_ok"] = df["seq_len"].between(MIN_SEQ_LEN, MAX_SEQ_LEN)

    # 简并碱基检查
    def has_ambiguous(seq: Any) -> bool:
        s = str(seq).upper()
        if not s:
            return True
        return any(base not in ALLOWABLE_BASES for base in s)

    df["contains_ambiguous"] = df[SEQ_COL].apply(has_ambiguous)
    df["no_ambiguous"] = ~df["contains_ambiguous"]

    # Host 检查（如果有）
    if HOST_COL is not None and HOST_COL in df.columns:
        df["host_ok"] = df[HOST_COL].astype(str).str.lower().str.contains("human")
    else:
        df["host_ok"] = True

    return df


def apply_qc_and_lineage_filter(
    df_qc_flagged: pd.DataFrame,
    label_col: str = LINEAGE_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    应用 QC 条件 + 谱系样本数门槛。
    返回：
        df_final: 通过所有过滤的 DataFrame
        lineage_counts_all: 谱系统计表（含 keep_after_threshold 标记）
    """
    qc_mask = df_qc_flagged["length_ok"] & df_qc_flagged["no_ambiguous"] & df_qc_flagged["host_ok"]
    df_qc = df_qc_flagged.loc[qc_mask].copy()

    lineage_counts = df_qc[label_col].value_counts().sort_index()
    lineage_counts_all = lineage_counts.to_frame(name="count")
    lineage_counts_all["keep_after_threshold"] = (
        (lineage_counts_all["count"] >= MIN_LINEAGE_COUNT)
        & (lineage_counts_all["count"] <= MAX_LINEAGE_COUNT)
    )

    keep_lineages = lineage_counts_all.query("keep_after_threshold").index.tolist()
    print(f"\n谱系筛选阈值: MIN={MIN_LINEAGE_COUNT}, MAX={MAX_LINEAGE_COUNT}")
    print(f"满足阈值的谱系数量: {len(keep_lineages)}")
    print("保留的谱系示例:", keep_lineages[:10])

    df_final = df_qc[df_qc[label_col].isin(keep_lineages)].copy()

    return df_final, lineage_counts_all


def deduplicate_sequences(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    去重：按 Sequence_ID -> 再按 Sequence。
    """
    stats: Dict[str, int] = {}
    n_before = len(df)

    df_id_dedup = df.drop_duplicates(subset=["Sequence_ID"])
    stats["dup_by_id_removed"] = n_before - len(df_id_dedup)

    n_before_seq = len(df_id_dedup)
    df_seq_dedup = df_id_dedup.drop_duplicates(subset=[SEQ_COL])
    stats["dup_by_seq_removed"] = n_before_seq - len(df_seq_dedup)
    stats["final_rows"] = len(df_seq_dedup)

    return df_seq_dedup, stats


def summarize_qc_and_lineages(
    df_raw_merged: pd.DataFrame,
    df_qc_flagged: pd.DataFrame,
    df_final: pd.DataFrame,
    lineage_counts_all: pd.DataFrame,
    dedup_stats: Dict[str, int],
    output_dir: str,
) -> None:
    """输出 QC & 谱系统计为 Markdown + CSV"""

    n_raw = len(df_raw_merged)
    n_qc_all_ok = (df_qc_flagged["length_ok"] & df_qc_flagged["no_ambiguous"] & df_qc_flagged["host_ok"]).sum()
    n_after_lineage = len(df_final)

    n_len_bad = (~df_qc_flagged["length_ok"]).sum()
    n_ambiguous = df_qc_flagged["contains_ambiguous"].sum()
    n_host_bad = (~df_qc_flagged["host_ok"]).sum()

    # 谱系统计
    lineage_counts_path = os.path.join(output_dir, LINEAGE_COUNTS_CSV)
    lineage_counts_all.to_csv(lineage_counts_path, index=True)

    lines = []
    lines.append("# Data & QC Summary\n")
    lines.append("## Overall counts\n")
    lines.append(f"- Raw merged rows (before any QC): **{n_raw}**")
    lines.append(f"- Rows passing all QC (length_ok & no_ambiguous & host_ok): **{n_qc_all_ok}**")
    lines.append(f"- Rows after lineage count filtering: **{n_after_lineage}**")
    lines.append("")
    lines.append("## QC breakdown\n")
    lines.append(f"- Removed because of length out of range: **{n_len_bad}**")
    lines.append(f"- Removed because of ambiguous bases: **{n_ambiguous}**")
    lines.append(f"- Removed because of host not human (if available): **{n_host_bad}**")
    lines.append("")
    lines.append("## Lineage counts (after QC, before threshold)\n")
    lines.append(f"- See `{LINEAGE_COUNTS_CSV}` for full table.")
    lines.append("")
    lines.append("## Deduplication\n")
    lines.append(f"- Removed duplicates by Sequence_ID: **{dedup_stats.get('dup_by_id_removed', 0)}**")
    lines.append(f"- Removed duplicates by Sequence: **{dedup_stats.get('dup_by_seq_removed', 0)}**")
    lines.append(f"- Final rows after deduplication: **{dedup_stats.get('final_rows', 0)}**")
    lines.append("")

    summary_text = "\n".join(lines)
    summary_path = os.path.join(output_dir, DATA_SUMMARY_MD)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n===== Data & QC summary written to =====")
    print(summary_path)


def make_stratified_splits(
    df: pd.DataFrame,
    label_col: str = LINEAGE_COL,
    random_state: int = SPLIT_RANDOM_STATE,
) -> Dict[str, np.ndarray]:
    """
    按 Lineage 做分层的 train/val/test 固定划分。
    返回: {"train_idx": ..., "val_idx": ..., "test_idx": ...}
    """
    labels = df[label_col].to_numpy()
    idx_all = np.arange(len(df))

    # 先划分 test
    test_size = TEST_RATIO
    train_val_idx, test_idx = train_test_split(
        idx_all,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    # 再在 train+val 中按比例划分 val
    val_ratio_in_train_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    labels_train_val = labels[train_val_idx]

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio_in_train_val,
        random_state=random_state,
        stratify=labels_train_val,
    )

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def add_split_column(df: pd.DataFrame, splits: Dict[str, np.ndarray]) -> pd.DataFrame:
    df2 = df.copy()
    df2["split"] = "unused"
    df2.loc[splits["train_idx"], "split"] = "train"
    df2.loc[splits["val_idx"],   "split"] = "val"
    df2.loc[splits["test_idx"],  "split"] = "test"
    return df2


def snapshot_config(output_dir: str) -> None:
    cfg = {
        "INFO_DIR": INFO_DIR,
        "SEQ_DIR": SEQ_DIR,
        "OUTPUT_DIR": OUTPUT_DIR,
        "LINEAGE_COL": LINEAGE_COL,
        "SEQ_COL": SEQ_COL,
        "HOST_COL": HOST_COL,
        "MIN_SEQ_LEN": MIN_SEQ_LEN,
        "MAX_SEQ_LEN": MAX_SEQ_LEN,
        "ALLOWABLE_BASES": sorted(list(ALLOWABLE_BASES)),
        "MIN_LINEAGE_COUNT": MIN_LINEAGE_COUNT,
        "MAX_LINEAGE_COUNT": MAX_LINEAGE_COUNT,
        "TRAIN_RATIO": TRAIN_RATIO,
        "VAL_RATIO": VAL_RATIO,
        "TEST_RATIO": TEST_RATIO,
        "SPLIT_RANDOM_STATE": SPLIT_RANDOM_STATE,
    }
    cfg_path = os.path.join(output_dir, CONFIG_SNAPSHOT_JSON)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Config snapshot saved to: {cfg_path}")


# =========================
# ========= MAIN ==========
# =========================

def main():
    ensure_output_dir(OUTPUT_DIR)

    # 1. 从 info / seq 构建 raw merged 表
    print(f"INFO_DIR = {INFO_DIR}")
    print(f"SEQ_DIR  = {SEQ_DIR}")
    df_raw_merged = build_raw_merged_from_info_seq(INFO_DIR, SEQ_DIR)

    raw_merged_path = os.path.join(OUTPUT_DIR, RAW_MERGED_CSV)
    df_raw_merged.to_csv(raw_merged_path, index=False)
    print(f"\nRaw merged metadata saved to: {raw_merged_path}")

    # 2. 添加 QC 标记
    print("\nAdding QC flags...")
    df_qc_flagged = add_qc_flags(df_raw_merged)
    qc_flagged_path = os.path.join(OUTPUT_DIR, QC_FLAGGED_CSV)
    df_qc_flagged.to_csv(qc_flagged_path, index=False)
    print(f"QC-flagged metadata saved to: {qc_flagged_path}")

    # 3. 应用 QC + 谱系样本数过滤
    print("\nApplying QC & lineage count thresholds...")
    df_after_qc_and_lineage, lineage_counts_all = apply_qc_and_lineage_filter(
        df_qc_flagged, label_col=LINEAGE_COL
    )
    full_metadata_path = os.path.join(OUTPUT_DIR, FULL_METADATA_CSV)
    df_after_qc_and_lineage.to_csv(full_metadata_path, index=False)
    print(f"Metadata after QC & lineage filtering saved to: {full_metadata_path}")
    print(f"Shape after QC & lineage filtering: {df_after_qc_and_lineage.shape}")

    # 4. 去重
    print("\nDeduplicating...")
    df_dedup, dedup_stats = deduplicate_sequences(df_after_qc_and_lineage)
    dedup_metadata_path = os.path.join(OUTPUT_DIR, DEDUP_METADATA_CSV)
    df_dedup.to_csv(dedup_metadata_path, index=False)
    print(f"Deduplicated metadata saved to: {dedup_metadata_path}")
    print(f"Dedup stats: {dedup_stats}")

    # 5. 输出 QC & 谱系统计汇总
    summarize_qc_and_lineages(
        df_raw_merged=df_raw_merged,
        df_qc_flagged=df_qc_flagged,
        df_final=df_after_qc_and_lineage,
        lineage_counts_all=lineage_counts_all,
        dedup_stats=dedup_stats,
        output_dir=OUTPUT_DIR,
    )

    # 6. 做 stratified train/val/test 划分
    print("\nMaking stratified train/val/test splits...")
    splits = make_stratified_splits(df_dedup, label_col=LINEAGE_COL, random_state=SPLIT_RANDOM_STATE)

    split_npz_path = os.path.join(OUTPUT_DIR, SPLIT_INDICES_NPZ)
    np.savez(
        split_npz_path,
        train_idx=splits["train_idx"],
        val_idx=splits["val_idx"],
        test_idx=splits["test_idx"],
    )
    print(f"Split indices saved to: {split_npz_path}")

    # 7. 给 metadata 加 split 列，方便对照
    df_with_split = add_split_column(df_dedup, splits)
    dedup_with_split_path = os.path.join(OUTPUT_DIR, DEDUP_WITH_SPLIT_CSV)
    df_with_split.to_csv(dedup_with_split_path, index=False)
    print(f"Dedup metadata with split column saved to: {dedup_with_split_path}")

    # 8. 保存配置快照
    snapshot_config(OUTPUT_DIR)

    print("\n=== DONE ===")
    print("Phase-1 (from info/seq) data prep & split finished.")
    print("后续所有模型和实验统一使用：")
    print(f"  - Metadata:      {dedup_metadata_path}")
    print(f"  - Split indices: {split_npz_path}")


if __name__ == '__main__':
    main()
