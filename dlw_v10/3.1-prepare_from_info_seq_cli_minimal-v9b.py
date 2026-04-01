#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_from_info_seq_cli_minimal.py (v5)

目标：
- 基于 info_dir + seq_dir 的原始 tsv/fasta 数据，构建 SARS-CoV-2 数据集
- 完成：合并 -> QC -> 按谱系样本数阈值过滤 -> 去重 -> split（分层随机 / 时间外推）
- 仅输出“四件套”（节省磁盘）：
  1) AllNuclMetadata_dedup.csv
  2) split_indices.npz
  3) prepare_config_snapshot.json
  4) data_summary.md

v5 改动（相对 v4）：
- 新增 per-lineage 时间外推 split：--split_strategy time + --time_split_mode per_lineage（每个谱系内部按时间 80/10/10 外推，保证闭集）
- 保留 global 时间外推 split：--time_split_mode global（默认）

v4 改动（相对 v3）：
- 新增时间外推 split：--split_strategy time（按 Collection_date 排序后按比例切分）
- 兼容较乱的 Collection_date：支持 "YYYY/MM/DD"、"YYYY-MM-DD"、"YYYY"、"Mar-20" 等格式
  - "YYYY" 解析为当年 07-01（用于排序）
  - "Mon-YY" 解析为当月 01 日（例如 Mar-20 -> 2020-03-01）
- 时间 split 下若仍存在无法解析的日期，可选：默认丢弃（--keep_invalid_dates 可保留但会报错）
"""

from __future__ import annotations
# -------------------------------
# Multi-CPU QC helpers (v9)
# -------------------------------
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor

_INVALID_IUPAC_RE = re.compile(r"[^ACGTRYSWKMBDHVN]")
_NON_ACGT_RE = re.compile(r"[^ACGT]")

_G_QC_SEQS = None
_G_QC_POLICY = None

def _qc_worker_init(seqs, policy: str):
    global _G_QC_SEQS, _G_QC_POLICY
    _G_QC_SEQS = seqs
    _G_QC_POLICY = policy

def _qc_process_chunk(rng):
    """Process a slice [start, end) of the global sequence list."""
    start, end = rng
    policy = _G_QC_POLICY
    map_to_n = (policy == "map_to_n")

    out = []
    for i in range(start, end):
        s = _G_QC_SEQS[i]
        L = len(s)

        if L == 0:
            amb = 0
            non_acgtn = 0
            invalid = 0
            amb_ratio = 1.0
            s2 = s if map_to_n else None
        else:
            # Fast C-level counts
            a = s.count("A"); c = s.count("C"); g = s.count("G"); t = s.count("T")
            n = s.count("N")
            acgt = a + c + g + t
            amb = L - acgt
            amb_ratio = amb / L

            acgtn = acgt + n
            non_acgtn = L - acgtn

            # invalid (non-IUPAC) – regex is in C and usually fast
            invalid = len(_INVALID_IUPAC_RE.findall(s))

            if map_to_n:
                s2 = _NON_ACGT_RE.sub("N", s) if amb > 0 else s
            else:
                s2 = None

        out.append((L, amb, amb_ratio, non_acgtn, invalid, s2))
    return start, out


import argparse
import datetime as _dt
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from Bio import SeqIO


# -------------------------
# 工具：hash / json / dir
# -------------------------

def _canonical_json_bytes(obj: Any) -> bytes:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return s.encode("utf-8")


def _hash8_from_config(cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(cfg)).hexdigest()[:8]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.replace(" ", "_")
    if "Virus_name" in df.columns:
        df["Virus_name"] = df["Virus_name"].astype(str).str.replace(" ", "_")
    return df


def _has_complete_artifacts(out_dir: str) -> bool:
    required = [
        "AllNuclMetadata_dedup.csv",
        "split_indices.npz",
        "prepare_config_snapshot.json",
        "data_summary.md",
    ]
    return os.path.isdir(out_dir) and all(os.path.exists(os.path.join(out_dir, f)) for f in required)


# -------------------------
# 1) 配对读取：info/ + seq/
# -------------------------

def list_pairs(info_dir: str, seq_dir: str) -> Dict[str, Dict[str, str]]:
    """
    在 info_dir 和 seq_dir 中查找 .tsv / .fasta 文件，按文件名（不含后缀）匹配成一对：
      {basename: {"info": "...tsv", "seq": "...fasta"}}
    """
    def _index_files(d: str, exts: Tuple[str, ...]) -> Dict[str, str]:
        out = {}
        for fn in os.listdir(d):
            low = fn.lower()
            if any(low.endswith(e) for e in exts):
                base = os.path.splitext(fn)[0]
                out[base] = os.path.join(d, fn)
        return out

    info_map = _index_files(info_dir, (".tsv",))
    seq_map  = _index_files(seq_dir, (".fasta", ".fa", ".fas"))

    keys = sorted(set(info_map.keys()) & set(seq_map.keys()))
    pairs = {k: {"info": info_map[k], "seq": seq_map[k]} for k in keys}

    if not pairs:
        raise FileNotFoundError(
            f"未找到可配对的文件。请检查：\n"
            f"- info_dir={info_dir} 是否包含 .tsv\n"
            f"- seq_dir={seq_dir} 是否包含 .fasta/.fa/.fas\n"
            f"- 二者文件名（不含后缀）是否一致"
        )
    return pairs


def load_info_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    return _standardize_columns(df)


def fasta_to_dataframe(fasta_file: str) -> pd.DataFrame:
    """读取 fasta，输出 Sequence_ID / Description / Sequence"""
    records = list(SeqIO.parse(fasta_file, "fasta"))
    return pd.DataFrame({
        "Sequence_ID": [r.id for r in records],
        "Description": [r.description for r in records],
        "Sequence": [str(r.seq) for r in records],
    })


def build_sequence_id_for_info(df_info: pd.DataFrame) -> pd.DataFrame:
    """
    与 v2 对齐：
      Sequence_ID = Virus_name + '|' + Accession_ID + '|' + Collection_date
    """
    required_cols = ["Virus_name", "Accession_ID", "Collection_date"]
    missing = [c for c in required_cols if c not in df_info.columns]
    if missing:
        raise ValueError(f"info TSV 缺少列：{missing}（当前列：{list(df_info.columns)[:30]} ...）")

    df = df_info.copy()
    df["Sequence_ID"] = (
        df["Virus_name"].astype(str) + "|" +
        df["Accession_ID"].astype(str) + "|" +
        df["Collection_date"].astype(str)
    )
    return df


def merge_info_seq(df_info: pd.DataFrame, df_seq: pd.DataFrame) -> pd.DataFrame:
    """按 Sequence_ID inner join。"""
    return df_info.merge(df_seq, on="Sequence_ID", how="inner")


# -------------------------
# 2) QC：长度 / 简并碱基 / Host
# -------------------------

def add_qc_flags(
    df: pd.DataFrame,
    seq_col: str = "Sequence",
    host_col: str = "Host",
    min_seq_len: int = 29000,
    max_seq_len: int = 30000,
    host_human_only: bool = True,
    ambiguous_policy: str = "strict_acgt",
    workers: int = 0,
    qc_chunk_size: int = 256,
) -> pd.DataFrame:
    """
    QC 标记（不直接丢数据，只打标；是否“按简并碱基过滤”由 apply_qc_filter 控制）

    ambiguous_policy:
      - "strict_acgt": 仅允许 A/C/G/T（与旧版 allow_ambiguous=False 一致）
      - "allow_n"     : 允许 N（等价旧版 allow_ambiguous=True 的行为）
      - "skip"        : 不做简并碱基过滤（仍统计 amb_cnt/amb_ratio 等）
      - "map_to_n"    : 将所有非 A/C/G/T 映射为 N 后保留（便于下游按 A/C/G/T/N 处理）

    workers:
      - 0：自动（建议 = CPU 核数）
      - 1：单进程
      - >1：多进程并行统计（主要加速 amb_cnt / non_acgtn_cnt / invalid_iupac_cnt / map_to_n）
    """
    df = df.copy()

    # 规范化策略名
    policy = str(ambiguous_policy).strip().lower()
    if policy not in {"strict_acgt", "allow_n", "skip", "map_to_n"}:
        raise ValueError(f"未知 ambiguous_policy={ambiguous_policy}，可选：strict_acgt/allow_n/skip/map_to_n")

    # 规范化序列：转大写 + 去空白（用 pandas 向量化，比 apply 更快）
    df[seq_col] = (
        df[seq_col].astype(str)
          .str.upper()
          .str.replace(r"\s+", "", regex=True)
    )

    seqs = df[seq_col].tolist()
    n = len(seqs)

    # workers 自动值
    if workers is None:
        workers = 0
    workers = int(workers)
    if workers <= 0:
        workers = os.cpu_count() or 1
    workers = max(1, workers)

    qc_chunk_size = max(32, int(qc_chunk_size))

    # --- 统计：支持多进程 ---
    seq_len = [0] * n
    amb_cnt = [0] * n
    amb_ratio = [1.0] * n
    non_acgtn_cnt = [0] * n
    invalid_iupac_cnt = [0] * n
    mapped_seq = [None] * n  # only for map_to_n

    if workers == 1:
        # 单进程路径（尽量使用 C-level count / regex）
        for i, s in enumerate(seqs):
            L = len(s)
            seq_len[i] = L
            if L == 0:
                amb_cnt[i] = 0
                amb_ratio[i] = 1.0
                non_acgtn_cnt[i] = 0
                invalid_iupac_cnt[i] = 0
                if policy == "map_to_n":
                    mapped_seq[i] = s
                continue

            a = s.count("A"); c = s.count("C"); g = s.count("G"); t = s.count("T")
            nn = s.count("N")
            acgt = a + c + g + t
            amb = L - acgt
            amb_cnt[i] = amb
            amb_ratio[i] = amb / L

            acgtn = acgt + nn
            non_acgtn_cnt[i] = L - acgtn

            invalid_iupac_cnt[i] = len(_INVALID_IUPAC_RE.findall(s))

            if policy == "map_to_n":
                mapped_seq[i] = _NON_ACGT_RE.sub("N", s) if amb > 0 else s
    else:
        # 多进程路径：fork 共享内存（避免复制巨大字符串列表）
        ranges = [(i, min(n, i + qc_chunk_size)) for i in range(0, n, qc_chunk_size)]
        ctx = mp.get_context("fork") if hasattr(mp, "get_context") else None

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_qc_worker_init,
            initargs=(seqs, policy),
            mp_context=ctx
        ) as ex:
            for start, out in ex.map(_qc_process_chunk, ranges):
                for j, (L, amb, ar, non_acgtn, invalid, s2) in enumerate(out):
                    idx = start + j
                    seq_len[idx] = L
                    amb_cnt[idx] = amb
                    amb_ratio[idx] = ar if L else 1.0
                    non_acgtn_cnt[idx] = non_acgtn
                    invalid_iupac_cnt[idx] = invalid
                    if policy == "map_to_n":
                        mapped_seq[idx] = s2

    # 若选择 map_to_n：覆盖序列列，保证下游序列仅含 ACGTN
    if policy == "map_to_n":
        df[seq_col] = mapped_seq

    df["seq_len"] = pd.Series(seq_len, index=df.index).astype(int)
    df["length_ok"] = df["seq_len"].between(int(min_seq_len), int(max_seq_len))

    df["amb_cnt"] = pd.Series(amb_cnt, index=df.index).astype(int)
    df["amb_ratio"] = pd.Series(amb_ratio, index=df.index).astype(float)

    df["non_acgtn_cnt"] = pd.Series(non_acgtn_cnt, index=df.index).astype(int)
    df["invalid_iupac_cnt"] = pd.Series(invalid_iupac_cnt, index=df.index).astype(int)

    df["contains_non_acgt"] = df["amb_cnt"] > 0
    df["contains_non_acgtn"] = df["non_acgtn_cnt"] > 0
    df["contains_invalid_iupac"] = df["invalid_iupac_cnt"] > 0

    # contains_ambiguous / no_ambiguous：与策略保持一致（用于“是否过滤”时的统一逻辑）
    if policy == "strict_acgt":
        df["contains_ambiguous"] = df["contains_non_acgt"]
        df["no_ambiguous"] = ~df["contains_ambiguous"]
    elif policy == "allow_n":
        df["contains_ambiguous"] = df["contains_non_acgtn"]
        df["no_ambiguous"] = ~df["contains_ambiguous"]
    elif policy == "skip":
        # skip：不做过滤，但仍保留 contains_ambiguous 用于统计（这里用严格 ACGT 的标准更直观）
        df["contains_ambiguous"] = df["contains_non_acgt"]
        df["no_ambiguous"] = True
    else:  # map_to_n
        df["contains_ambiguous"] = False
        df["no_ambiguous"] = True

    if host_human_only and host_col in df.columns:
        df["host_ok"] = df[host_col].astype(str).str.lower().str.contains("human")
    else:
        df["host_ok"] = True

    df["ambiguous_policy"] = policy
    df["qc_workers"] = int(workers)
    df["qc_chunk_size"] = int(qc_chunk_size)

    return df


def apply_qc_filter(df_qc: pd.DataFrame, filter_ambiguous: bool = True) -> pd.DataFrame:
    """
    执行 QC 过滤：
      - 必选：length_ok & host_ok
      - 可选：no_ambiguous（由 filter_ambiguous 控制；当 ambiguous_policy="skip" 时应关闭）
    """
    base_mask = df_qc["length_ok"] & df_qc["host_ok"]
    if filter_ambiguous:
        mask = base_mask & df_qc["no_ambiguous"]
    else:
        mask = base_mask
    return df_qc.loc[mask].copy()


# -------------------------
# 3) 谱系阈值过滤 + 去重
# -------------------------

def filter_by_lineage_threshold(
    df_qc_flagged: pd.DataFrame,
    label_col: str,
    min_lineage_count: int,
    max_lineage_count: int,
    filter_ambiguous: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    返回：
      - df_final：通过 QC（含可选 ambiguous 过滤）+ 阈值过滤后的数据
      - lineage_counts_all：QC 通过后的谱系计数表（含 keep_after_threshold）
    """
    df_qc = apply_qc_filter(df_qc_flagged, filter_ambiguous=bool(filter_ambiguous))

    lineage_counts = df_qc[label_col].value_counts().sort_index()
    lineage_counts_all = lineage_counts.to_frame(name="count")
    lineage_counts_all["keep_after_threshold"] = (
        (lineage_counts_all["count"] >= int(min_lineage_count)) &
        (lineage_counts_all["count"] <= int(max_lineage_count))
    )

    keep_lineages = lineage_counts_all.query("keep_after_threshold").index.tolist()
    df_final = df_qc[df_qc[label_col].isin(keep_lineages)].copy()
    return df_final, lineage_counts_all


def deduplicate_sequences(df: pd.DataFrame, seq_col: str = "Sequence", id_col: str = "Sequence_ID") -> Tuple[pd.DataFrame, Dict[str, int]]:
    stats: Dict[str, int] = {}
    n_before = len(df)

    df_id = df.drop_duplicates(subset=[id_col])
    stats["dup_by_id_removed"] = int(n_before - len(df_id))

    n_before2 = len(df_id)
    df_seq = df_id.drop_duplicates(subset=[seq_col])
    stats["dup_by_seq_removed"] = int(n_before2 - len(df_seq))

    stats["final_rows"] = int(len(df_seq))
    return df_seq, stats


# -------------------------
# 4) split：分层随机 / 时间外推
# -------------------------

_DATE_RE_YEAR_ONLY = re.compile(r"^\s*(\d{4})\s*$")
_DATE_RE_MON_YY = re.compile(r"^\s*([A-Za-z]{3})[-/](\d{2}|\d{4})\s*$")


def _parse_collection_date_value(v: Any) -> Optional[_dt.date]:
    """
    尽最大努力解析 Collection_date 的常见混乱格式：
      - YYYY/MM/DD, YYYY-MM-DD, YYYY/M/D 等：pandas.to_datetime 兜底
      - YYYY：解析为 YYYY-07-01（用于排序）
      - Mon-YY / Mon-YYYY（如 Mar-20）：解析为该月 01 日
    返回 date（无时间），解析失败返回 None
    """
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None

    # 纯年份：2020
    m = _DATE_RE_YEAR_ONLY.match(s)
    if m:
        y = int(m.group(1))
        return _dt.date(y, 7, 1)

    # 月-年：Mar-20 / Mar-2020
    m = _DATE_RE_MON_YY.match(s)
    if m:
        mon = m.group(1).title()
        yy = m.group(2)
        try:
            if len(yy) == 2:
                dt = _dt.datetime.strptime(f"{mon}-{yy}", "%b-%y")
            else:
                dt = _dt.datetime.strptime(f"{mon}-{yy}", "%b-%Y")
            return _dt.date(dt.year, dt.month, 1)
        except Exception:
            return None

    # 通用兜底：2020/7/16, 2020-10-16 等
    try:
        dt = pd.to_datetime(s, errors="coerce")
        if pd.isna(dt):
            return None
        return _dt.date(int(dt.year), int(dt.month), int(dt.day))
    except Exception:
        return None


def parse_collection_date_series(series: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """
    对整列日期做解析，返回：
      - parsed_date: datetime64[ns]（NaT 表示失败）
      - stats: {"total":..., "parsed_ok":..., "parsed_fail":..., "year_only":..., "mon_yy":...}
    说明：year_only / mon_yy 为近似统计（基于字符串匹配）
    """
    s = series.astype(str)
    stats = {
        "total": int(len(series)),
        "year_only": int(s.str.match(_DATE_RE_YEAR_ONLY).sum()),
        "mon_yy": int(s.str.match(_DATE_RE_MON_YY).sum()),
    }

    parsed = series.apply(_parse_collection_date_value)
    parsed_dt = pd.to_datetime(parsed, errors="coerce")
    stats["parsed_ok"] = int(parsed_dt.notna().sum())
    stats["parsed_fail"] = int(parsed_dt.isna().sum())
    return parsed_dt, stats


def make_splits_stratified(
    df: pd.DataFrame,
    label_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int
) -> Dict[str, np.ndarray]:
    s = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"split 比例之和必须为 1.0，当前为 {s}")

    labels = df[label_col].to_numpy()
    idx_all = np.arange(len(df))

    train_val_idx, test_idx = train_test_split(
        idx_all,
        test_size=float(test_ratio),
        random_state=int(random_state),
        stratify=labels,
    )

    val_ratio_in_train_val = float(val_ratio) / (float(train_ratio) + float(val_ratio))
    labels_train_val = labels[train_val_idx]

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio_in_train_val,
        random_state=int(random_state),
        stratify=labels_train_val,
    )

    return {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}


def make_splits_time_extrapolation(
    df: pd.DataFrame,
    date_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
    drop_invalid_dates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    """
    时间外推 split：
      1) 解析 date_col 为 datetime
      2) 按日期升序排序
      3) 按比例切分为 train/val/test（index-based，严格按样本数切）
    返回：
      - df_used：可能因 invalid date 被丢弃后的 df（reset_index 后）
      - splits：train/val/test 的索引（针对 df_used）
      - meta：{"date_col":..., "date_parse_stats":..., "train_date_range":..., ...}
    """
    s = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"split 比例之和必须为 1.0，当前为 {s}")

    if date_col not in df.columns:
        raise ValueError(f"time split 需要日期列 '{date_col}'，但当前 df 中不存在。可用列示例：{list(df.columns)[:30]} ...")

    parsed_dt, date_stats = parse_collection_date_series(df[date_col])

    valid_mask = parsed_dt.notna().to_numpy()
    if drop_invalid_dates:
        df_used = df.loc[valid_mask].copy()
        parsed_used = parsed_dt.loc[valid_mask].copy()
    else:
        # 不丢弃则直接报错，避免 silent leakage / 不可解释的排序
        if date_stats["parsed_fail"] > 0:
            raise ValueError(
                f"time split 检测到 {date_stats['parsed_fail']} 条无法解析的日期。"
                f"若希望自动丢弃，请不要使用 --keep_invalid_dates。"
            )
        df_used = df.copy()
        parsed_used = parsed_dt.copy()

    df_used = df_used.reset_index(drop=True)
    parsed_used = parsed_used.reset_index(drop=True)

    N = len(df_used)
    if N < 10:
        raise ValueError(f"time split 可用样本过少（N={N}），无法做稳定划分。")

    # 生成排序索引（同一天内做可复现的 shuffle，减少日期聚集带来的偏置）
    rng = np.random.default_rng(int(random_state))
    order = np.arange(N, dtype=np.int64)

    # stable sort by date, but shuffle within same date bucket deterministically
    dates_np = parsed_used.to_numpy(dtype="datetime64[ns]")
    # 用 (date, rand) 的二级排序实现“同日打乱”
    rand_key = rng.random(N, dtype=np.float64)
    sort_key = np.lexsort((rand_key, dates_np))
    order = order[sort_key]

    n_train = int(round(N * float(train_ratio)))
    n_val = int(round(N * float(val_ratio)))
    # 保证至少 1
    n_train = max(1, min(n_train, N - 2))
    n_val = max(1, min(n_val, N - n_train - 1))
    n_test = N - n_train - n_val
    if n_test <= 0:
        n_test = 1
        n_val = max(1, N - n_train - n_test)

    train_idx = order[:n_train]
    val_idx = order[n_train:n_train + n_val]
    test_idx = order[n_train + n_val:]

    # meta：日期范围与切分点
    def _range(idxs: np.ndarray) -> Dict[str, str]:
        d = parsed_used.iloc[idxs]
        return {
            "min": str(d.min().date()) if pd.notna(d.min()) else "",
            "max": str(d.max().date()) if pd.notna(d.max()) else "",
        }

    meta = {
        "date_col": date_col,
        "date_parse_stats": date_stats,
        "drop_invalid_dates": bool(drop_invalid_dates),
        "N_before_drop": int(len(df)),
        "N_after_drop": int(N),
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "train_date_range": _range(train_idx),
        "val_date_range": _range(val_idx),
        "test_date_range": _range(test_idx),
        "cut_dates": {
            "train_end": str(parsed_used.iloc[train_idx].max().date()),
            "val_end": str(parsed_used.iloc[val_idx].max().date()),
        },
    }

    return df_used, {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}, meta

def make_splits_time_extrapolation_per_lineage(
    df: pd.DataFrame,
    label_col: str,
    date_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
    drop_invalid_dates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    """
    per-lineage 时间外推 split（闭集）：
      - 对每个 lineage 单独按日期排序，然后各自按比例切分 train/val/test
      - 这样可保证每个类别在 train/val/test 中均出现（在 min_lineage_count 足够大时）
    返回：
      - df_used：可能因 invalid date 被丢弃后的 df（reset_index 后）
      - splits：{'train_idx','val_idx','test_idx'}，索引均基于 df_used
      - meta：日期解析统计 + 各 split 的整体日期范围
    """
    s = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"split 比例之和必须为 1.0，当前为 {s}")

    if label_col not in df.columns:
        raise ValueError(f"per-lineage time split 需要标签列 '{label_col}'，但当前 df 中不存在。")
    if date_col not in df.columns:
        raise ValueError(f"per-lineage time split 需要日期列 '{date_col}'，但当前 df 中不存在。")

    parsed_dt, date_stats = parse_collection_date_series(df[date_col])

    valid_mask = parsed_dt.notna().to_numpy()
    if drop_invalid_dates:
        df_used = df.loc[valid_mask].copy()
        parsed_used = parsed_dt.loc[valid_mask].copy()
    else:
        if date_stats["parsed_fail"] > 0:
            raise ValueError(
                f"time split 检测到 {date_stats['parsed_fail']} 条无法解析的日期。"
                f"若希望自动丢弃，请不要使用 --keep_invalid_dates。"
            )
        df_used = df.copy()
        parsed_used = parsed_dt.copy()

    df_used = df_used.reset_index(drop=True)
    parsed_used = parsed_used.reset_index(drop=True)

    N = len(df_used)
    if N < 10:
        raise ValueError(f"time split 可用样本过少（N={N}），无法做稳定划分。")

    # 分组切分
    train_idx_list: List[int] = []
    val_idx_list: List[int] = []
    test_idx_list: List[int] = []

    group_sizes: List[int] = []
    n_groups = 0

    # 为保证每个 lineage 内同日打乱可复现：使用 (random_state + lineage) 派生子种子
    def _seed_for_lineage(seed0: int, lineage: str) -> int:
        h = hashlib.md5((str(seed0) + "||" + str(lineage)).encode("utf-8")).hexdigest()
        return int(h[:8], 16)

    # 预先拿出 numpy dates
    dates_np_all = parsed_used.to_numpy(dtype="datetime64[ns]")

    for lineage, grp in df_used.groupby(label_col, sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        n = int(len(idx))
        if n == 0:
            continue
        n_groups += 1
        group_sizes.append(n)

        # lineage 内按日期排序；同日内做可复现 shuffle
        dates_np = dates_np_all[idx]
        rng = np.random.default_rng(_seed_for_lineage(int(random_state), str(lineage)))
        rand_key = rng.random(n, dtype=np.float64)
        order = np.lexsort((rand_key, dates_np))  # (date, rand)
        idx_sorted = idx[order]

        n_train = int(round(n * float(train_ratio)))
        n_val = int(round(n * float(val_ratio)))

        # 尽量保证三段都有样本（n>=3 时）
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
            n_test = n - n_train - n_val
            if n_test <= 0:
                n_test = 1
                n_val = max(1, n - n_train - n_test)
        else:
            # 极小类兜底：尽量给 train/test 留样本
            n_train = max(1, min(n_train, n - 1))
            n_val = 0
            n_test = n - n_train

        tr = idx_sorted[:n_train]
        va = idx_sorted[n_train:n_train + n_val]
        te = idx_sorted[n_train + n_val:]

        # sanity
        if n >= 3:
            if len(tr) == 0 or len(va) == 0 or len(te) == 0:
                raise RuntimeError(
                    f"per-lineage split 失败：lineage={lineage}, n={n}, "
                    f"train/val/test={len(tr)}/{len(va)}/{len(te)}"
                )

        train_idx_list.extend(tr.tolist())
        val_idx_list.extend(va.tolist())
        test_idx_list.extend(te.tolist())

    # 汇总并打乱各 split（不改变“每类内部时间外推”，只是打乱样本顺序，便于训练）
    rng_all = np.random.default_rng(int(random_state))
    train_idx = np.array(train_idx_list, dtype=np.int64)
    val_idx = np.array(val_idx_list, dtype=np.int64)
    test_idx = np.array(test_idx_list, dtype=np.int64)

    rng_all.shuffle(train_idx)
    rng_all.shuffle(val_idx)
    rng_all.shuffle(test_idx)

    # meta：整体日期范围（全局）
    def _date_range(idxs: np.ndarray) -> Optional[Tuple[str, str]]:
        if idxs.size == 0:
            return None
        d = parsed_used.iloc[idxs]
        return (str(d.min().date()), str(d.max().date()))

    meta = {
        "date_col": str(date_col),
        "label_col": str(label_col),
        "date_parse_stats": date_stats,
        "drop_invalid_dates": bool(drop_invalid_dates),
        "N_before_drop": int(len(df)),
        "N_after_drop": int(len(df_used)),
        "time_split_mode": "per_lineage",
        "n_groups": int(n_groups),
        "group_size_min": int(min(group_sizes)) if group_sizes else 0,
        "group_size_p25": int(np.percentile(group_sizes, 25)) if group_sizes else 0,
        "group_size_median": int(np.median(group_sizes)) if group_sizes else 0,
        "group_size_p75": int(np.percentile(group_sizes, 75)) if group_sizes else 0,
        "group_size_max": int(max(group_sizes)) if group_sizes else 0,
        "train_date_range": _date_range(train_idx),
        "val_date_range": _date_range(val_idx),
        "test_date_range": _date_range(test_idx),
        "train_size": int(train_idx.size),
        "val_size": int(val_idx.size),
        "test_size": int(test_idx.size),
        "cut_dates": None,  # per-lineage 无统一 cut
    }
    return df_used, {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}, meta



# -------------------------
# 5) 输出：四件套 + 摘要
# -------------------------

def build_keys(
    min_len: int, max_len: int, host_human_only: bool, ambiguous_policy: str,
    min_lineage_count: int, max_lineage_count: int,
) -> Dict[str, str]:
    host_tag = "hostH" if host_human_only else "hostAny"

    pol = str(ambiguous_policy).strip().lower()
    if pol == "strict_acgt":
        amb_tag = "amb0"
    elif pol == "allow_n":
        amb_tag = "ambN"
    elif pol == "skip":
        amb_tag = "ambKeep"
    elif pol == "map_to_n":
        amb_tag = "ambMapN"
    else:
        amb_tag = f"amb{pol}"

    qc_key = f"len{min_len}-{max_len}_{host_tag}_{amb_tag}"
    lin_key = f"lin{int(min_lineage_count)}-{int(max_lineage_count)}"
    return {"qc_key": qc_key, "lin_key": lin_key}


def _md_table_from_dict(d: Dict[str, int], headers: Tuple[str, str], limit: Optional[int] = None) -> str:
    lines = []
    lines.append(f"| {headers[0]} | {headers[1]} |")
    lines.append("|---|---:|")
    i = 0
    for k, v in d.items():
                # 值可能是字符串（例如 ambiguous_policy="skip"），因此这里做一次稳健格式化
        try:
            vv = int(v)
        except Exception:
            vv = v
        lines.append(f"| {k} | {vv} |")
        i += 1
        if limit is not None and i >= limit:
            break
    return "\n".join(lines)


def write_data_summary_md(
    path: str,
    version_dir: str,
    hash8: str,
    stage_counts: Dict[str, int],
    qc_fail_breakdown: Dict[str, int],
    label_col: str,
    df_final: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    lineage_counts_all: pd.DataFrame,
    dedup_stats: Dict[str, int],
    cfg: Dict[str, Any],
    split_meta: Optional[Dict[str, Any]] = None,
) -> None:
    N = len(df_final)
    num_classes = int(df_final[label_col].nunique())
    counts = df_final[label_col].value_counts().sort_values(ascending=False).to_dict()

    # split dist
    def _dist(idx: np.ndarray) -> Dict[str, int]:
        sub = df_final.iloc[idx]
        return sub[label_col].value_counts().sort_values(ascending=False).to_dict()

    train_dist = _dist(splits["train_idx"])
    val_dist = _dist(splits["val_idx"])
    test_dist = _dist(splits["test_idx"])

    # lineage counts: keep/filtered summary
    kept = lineage_counts_all[lineage_counts_all["keep_after_threshold"]]
    removed = lineage_counts_all[~lineage_counts_all["keep_after_threshold"]]
    kept_counts = kept["count"].sort_values(ascending=False).to_dict()
    removed_counts = removed["count"].sort_values(ascending=False).to_dict()

    lines: List[str] = []
    lines.append("# 数据版本摘要（info/seq -> dedup + split）\n")
    lines.append(f"- 输出目录：`{version_dir}`")
    lines.append(f"- 配置哈希：`{hash8}`")
    lines.append(f"- 标签列：`{label_col}`")
    lines.append(f"- 最终样本数 N：**{N}**")
    lines.append(f"- 最终类别数：**{num_classes}**\n")

    lines.append("## 一、处理链路规模变化\n")
    lines.append(_md_table_from_dict(stage_counts, ("阶段", "样本数")))
    lines.append("")

    lines.append("## 二、QC 失败原因拆解（计数）\n")
    lines.append(_md_table_from_dict(qc_fail_breakdown, ("原因", "数量")))
    lines.append("")

    lines.append("## 三、谱系阈值过滤\n")
    lines.append(f"- 阈值：min_lineage_count={cfg['min_lineage_count']}，max_lineage_count={cfg['max_lineage_count']}")
    lines.append(f"- QC 通过后谱系总数：{int(lineage_counts_all.shape[0])}")
    lines.append(f"- 满足阈值并保留的谱系数：{int(kept.shape[0])}")
    lines.append(f"- 被过滤谱系数：{int(removed.shape[0])}\n")

    lines.append("### 3.1 保留谱系样本数（按样本数降序，最多展示前 30）\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in kept_counts.items()}, ("Lineage", "count"), limit=30))
    lines.append("")

    lines.append("### 3.2 被过滤谱系样本数（按样本数降序，最多展示前 30）\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in removed_counts.items()}, ("Lineage", "count"), limit=30))
    lines.append("")

    lines.append("## 四、去重统计\n")
    lines.append(f"- 按 Sequence_ID 去重移除：{dedup_stats.get('dup_by_id_removed', 0)}")
    lines.append(f"- 按 Sequence 去重移除：{dedup_stats.get('dup_by_seq_removed', 0)}")
    lines.append(f"- 去重后样本数：{dedup_stats.get('final_rows', N)}\n")

    lines.append("## 五、最终每类样本数（全部列出）\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in counts.items()}, ("Lineage", "N")))
    lines.append("")

    lines.append("## 六、train/val/test 划分\n")
    lines.append(f"- 策略：{cfg.get('split_strategy','stratified')}")
    lines.append(f"- 比例：train={cfg['train_ratio']}，val={cfg['val_ratio']}，test={cfg['test_ratio']}")
    lines.append(f"- train={len(splits['train_idx'])}，val={len(splits['val_idx'])}，test={len(splits['test_idx'])}\n")

    if split_meta and cfg.get("split_strategy") == "time":
        lines.append("### 6.0 时间外推 split 信息\n")
        ds = split_meta.get("date_parse_stats", {})
        lines.append(f"- 日期列：`{split_meta.get('date_col','')}`")
        lines.append(f"- 日期解析：parsed_ok={ds.get('parsed_ok','')}，parsed_fail={ds.get('parsed_fail','')}，year_only≈{ds.get('year_only','')}，mon_yy≈{ds.get('mon_yy','')}")
        lines.append(f"- invalid_date 处理：drop_invalid_dates={split_meta.get('drop_invalid_dates')}")
        lines.append(f"- time_split_mode={split_meta.get('time_split_mode')}")
        lines.append(f"- N_before_drop={split_meta.get('N_before_drop')}，N_after_drop={split_meta.get('N_after_drop')}")
        if split_meta.get("time_split_mode") == "per_lineage":
            lines.append(f"- per_lineage 分组数 n_groups={split_meta.get('n_groups')}")
            lines.append(f"- per_lineage 组大小：min={split_meta.get('group_size_min')}，p25={split_meta.get('group_size_p25')}，median={split_meta.get('group_size_median')}，p75={split_meta.get('group_size_p75')}，max={split_meta.get('group_size_max')}")
        lines.append(f"- train_date_range={split_meta.get('train_date_range')}")
        lines.append(f"- val_date_range={split_meta.get('val_date_range')}")
        lines.append(f"- test_date_range={split_meta.get('test_date_range')}")
        if split_meta.get("time_split_mode") == "global":
            lines.append(f"- cut_dates={split_meta.get('cut_dates')}\n")
        else:
            lines.append(f"- cut_dates=None（per_lineage 无统一 cut）\n")

    lines.append("### 6.1 train 分布\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in train_dist.items()}, ("Lineage", "N")))
    lines.append("\n### 6.2 val 分布\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in val_dist.items()}, ("Lineage", "N")))
    lines.append("\n### 6.3 test 分布\n")
    lines.append(_md_table_from_dict({k: int(v) for k, v in test_dist.items()}, ("Lineage", "N")))
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--info_dir", required=True, help="info TSV 文件目录（文件名需与 seq 同名）")
    ap.add_argument("--seq_dir", required=True, help="seq FASTA 文件目录（文件名需与 info 同名）")

    ap.add_argument("--out_root", default="/root/autodl-tmp/data/202601xinguan_300", help="输出根目录（会在其下创建版本子目录）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（split / time-tie shuffle）")

    ap.add_argument("--label_col", default="Lineage")
    ap.add_argument("--seq_col", default="Sequence")
    ap.add_argument("--host_col", default="Host")
    ap.add_argument("--id_col", default="Sequence_ID")

    ap.add_argument("--min_seq_len", type=int, default=29000)
    ap.add_argument("--max_seq_len", type=int, default=30000)
    ap.add_argument("--host_human_only", action="store_true", help="仅保留 host 包含 human（默认开启）")
    ap.add_argument("--no-host_human_only", dest="host_human_only", action="store_false")
    ap.set_defaults(host_human_only=True)

        # 简并碱基策略（推荐用 ambiguous_policy；保留 allow_ambiguous 作为兼容旧参数）
    ap.add_argument("--ambiguous_policy", choices=["strict_acgt", "allow_n", "skip", "map_to_n"], default=None,
                    help="QC 简并碱基策略：strict_acgt(仅ACGT，默认) / allow_n(允许N) / skip(不做过滤，仅统计) / map_to_n(非ACGT映射为N后保留)")
    ap.add_argument("--skip_ambiguous_filter", action="store_true",
                    help="等价于 --ambiguous_policy skip：不执行“只要ATCG/ACGTN”的过滤步骤（仅统计简并情况）")
    ap.add_argument("--map_ambiguous_to_n", action="store_true",
                    help="等价于 --ambiguous_policy map_to_n：将非ACGT字符映射为N后保留（更利于下游特征提取不报错）")
    ap.add_argument("--allow_ambiguous", action="store_true",
                    help="[兼容旧参数] 等价于 --ambiguous_policy allow_n（允许N；仍会过滤R/Y等其它简并）")
    ap.add_argument("--workers", type=int, default=0,
                    help="CPU 并行 worker 数：0=自动(=CPU核数)；1=单进程；>1 多进程（主要加速QC统计/映射）")
    ap.add_argument("--qc_chunk_size", type=int, default=256,
                    help="多进程QC分块大小（按序列条数），越大越省调度开销，但单块更久")

    ap.add_argument("--min_lineage_count", type=int, default=1550)
    ap.add_argument("--max_lineage_count", type=int, default=100000)

    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)

    # v4：split strategy
    ap.add_argument("--split_strategy", choices=["stratified", "time"], default="stratified",
                    help="划分策略：stratified(默认分层随机) / time(时间外推；可用 --time_split_mode 选择 global 或 per_lineage)")
    ap.add_argument("--date_col", default="Collection_date",
                    help="时间外推 split 使用的日期列（默认 Collection_date）")
    ap.add_argument("--time_split_mode", choices=["global", "per_lineage"], default="global",
                    help="time split 模式：global(全局日期外推，可能引入新类) / per_lineage(谱系内时间外推，闭集)")
    ap.add_argument("--keep_invalid_dates", action="store_true",
                    help="time split 下保留无法解析日期（默认丢弃）。启用后若存在无法解析将直接报错。")

    ap.add_argument("--force", action="store_true", help="即使版本目录已存在，也强制重跑并覆盖四件套")

    args = ap.parse_args()

    # 规范化列名（与 v2 对齐：空格->下划线）
    label_col = args.label_col.replace(" ", "_")
    seq_col   = args.seq_col.replace(" ", "_")
    host_col  = args.host_col.replace(" ", "_")
    id_col    = args.id_col.replace(" ", "_")

    # date_col 也做同样规范化（因为 _standardize_columns 会把空格转下划线）
    date_col = args.date_col.replace(" ", "_")
    # 解析简并碱基策略（优先级：显式 policy > skip/map 便捷开关 > 旧 allow_ambiguous > 默认 strict）
    ambiguous_policy = getattr(args, "ambiguous_policy", None)
    if bool(getattr(args, "skip_ambiguous_filter", False)):
        ambiguous_policy = "skip"
    if bool(getattr(args, "map_ambiguous_to_n", False)):
        ambiguous_policy = "map_to_n"
    if ambiguous_policy is None:
        ambiguous_policy = "allow_n" if bool(getattr(args, "allow_ambiguous", False)) else "strict_acgt"

    keys = build_keys(
        min_len=int(args.min_seq_len),
        max_len=int(args.max_seq_len),
        host_human_only=bool(args.host_human_only),
        ambiguous_policy=str(ambiguous_policy),
        min_lineage_count=int(args.min_lineage_count),
        max_lineage_count=int(args.max_lineage_count),
    )

    split_tag = "time" if args.split_strategy == "time" else "strat"

    # config_core 用于确定性 hash（不含数据统计，便于“同参同目录”）
    config_core = {
        "script": os.path.basename(__file__),
        "info_dir": os.path.abspath(args.info_dir),
        "seq_dir": os.path.abspath(args.seq_dir),
        "out_root": os.path.abspath(args.out_root),
        "columns": {
            "label_col": label_col,
            "seq_col": seq_col,
            "host_col": host_col,
            "id_col": id_col,
            "date_col": date_col,
        },
        "qc": {
            "min_seq_len": int(args.min_seq_len),
            "max_seq_len": int(args.max_seq_len),
            "host_human_only": bool(args.host_human_only),
            "ambiguous_policy": str(ambiguous_policy),
            "qc_key": keys["qc_key"],
            "legacy_allow_ambiguous_flag": bool(getattr(args, "allow_ambiguous", False)),
        },
        "lineage_threshold": {
            "min_lineage_count": int(args.min_lineage_count),
            "max_lineage_count": int(args.max_lineage_count),
            "lin_key": keys["lin_key"],
        },
        "split": {
            "strategy": str(args.split_strategy),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
            "seed": int(args.seed),
            "date_col": date_col if args.split_strategy == "time" else "",
            "time_split_mode": str(getattr(args, "time_split_mode", "global")) if args.split_strategy == "time" else "",
            "drop_invalid_dates": (not bool(args.keep_invalid_dates)) if args.split_strategy == "time" else None,
        },
    }

    hash8 = _hash8_from_config(config_core)

    spl_part = f"{split_tag}{int(args.train_ratio*100)}-{int(args.val_ratio*100)}-{int(args.test_ratio*100)}"
    version_dir_name = f"v__QC{keys['qc_key']}__LIN{keys['lin_key']}__SPL{spl_part}__s{int(args.seed)}__h{hash8}"
    out_dir = os.path.join(args.out_root, version_dir_name)

    if (not args.force) and _has_complete_artifacts(out_dir):
        print(f"[SKIP] 版本目录已存在且四件套完整：{out_dir}")
        return

    _ensure_dir(out_dir)

    # ====== 读取并合并 ======
    pairs = list_pairs(args.info_dir, args.seq_dir)
    print(f"发现可配对数据对数：{len(pairs)}")

    dfs = []
    stage_counts: Dict[str, int] = {"raw_merged_total": 0}
    for name, p in pairs.items():
        print(f"处理数据对：{name}")
        df_info = load_info_tsv(p["info"])
        df_info = build_sequence_id_for_info(df_info)
        df_seq  = fasta_to_dataframe(p["seq"])
        df_m = merge_info_seq(df_info, df_seq)
        stage_counts["raw_merged_total"] += int(len(df_m))
        dfs.append(df_m)

    df_merged = pd.concat(dfs, axis=0, ignore_index=True)
    df_merged = _standardize_columns(df_merged)

    # ====== QC 标记 + 过滤 + lineage 阈值 ======
    df_qc_flagged = add_qc_flags(
        df_merged,
        seq_col=seq_col,
        host_col=host_col,
        min_seq_len=int(args.min_seq_len),
        max_seq_len=int(args.max_seq_len),
        host_human_only=bool(args.host_human_only),
        ambiguous_policy=str(ambiguous_policy),
        workers=int(getattr(args, 'workers', 0)),
        qc_chunk_size=int(getattr(args, 'qc_chunk_size', 256)),
    )
    # QC breakdown（在“标记阶段”就算，方便 summary）
    # 注意：当 ambiguous_policy="skip" 时，简并碱基不会导致过滤失败；这里只做统计与“按当前策略会否失败”的拆解。
    length_bad = int((~df_qc_flagged["length_ok"]).sum())
    host_bad   = int((~df_qc_flagged["host_ok"]).sum())

    # 严格 ACGT 标准下的“含非ACGT”数量（便于衡量“变难程度”）
    non_acgt_cnt = int(df_qc_flagged.get("contains_non_acgt", pd.Series([False] * len(df_qc_flagged))).sum())

    # allow_n 标准下的“含非ACGTN”数量（R/Y 等）
    non_acgtn_cnt = int(df_qc_flagged.get("contains_non_acgtn", pd.Series([False] * len(df_qc_flagged))).sum())

    # 当前策略是否启用 ambiguous 过滤
    filter_ambiguous = (str(ambiguous_policy).lower() != "skip")

    ambig_fail_current = int((~df_qc_flagged["no_ambiguous"]).sum()) if filter_ambiguous else 0
    pass_all = int((
        df_qc_flagged["length_ok"]
        & df_qc_flagged["host_ok"]
        & (df_qc_flagged["no_ambiguous"] if filter_ambiguous else True)
    ).sum())

    qc_fail_breakdown = {
        "length_bad": length_bad,
        "host_bad": host_bad,
        "strict_non_acgt_cnt": non_acgt_cnt,
        "allowN_non_acgtn_cnt": non_acgtn_cnt,
        "ambiguous_fail_under_current_policy": ambig_fail_current,
        "pass_all_under_current_policy": pass_all,
        "ambiguous_policy": str(ambiguous_policy),
    }
    df_after_qc_and_lin, lineage_counts_all = filter_by_lineage_threshold(
        df_qc_flagged=df_qc_flagged,
        label_col=label_col,
        min_lineage_count=int(args.min_lineage_count),
        max_lineage_count=int(args.max_lineage_count),
        filter_ambiguous=(str(ambiguous_policy).lower() != "skip"),
    )
    stage_counts["after_qc_and_lineage"] = int(len(df_after_qc_and_lin))

    # ====== 去重 ======
    df_dedup, dedup_stats = deduplicate_sequences(df_after_qc_and_lin, seq_col=seq_col, id_col=id_col)
    stage_counts["after_dedup"] = int(len(df_dedup))

    # ====== split ======
    df_out = df_dedup.reset_index(drop=True).copy()

    for must in [id_col, seq_col, label_col]:
        if must not in df_out.columns:
            raise RuntimeError(f"输出缺少必要列：{must}，请检查输入列与参数。")

    split_meta: Optional[Dict[str, Any]] = None

    if args.split_strategy == "stratified":
        splits = make_splits_stratified(
            df=df_out,
            label_col=label_col,
            train_ratio=float(args.train_ratio),
            val_ratio=float(args.val_ratio),
            test_ratio=float(args.test_ratio),
            random_state=int(args.seed),
        )
    else:
        # time extrapolation (global / per-lineage)
        if getattr(args, "time_split_mode", "global") == "per_lineage":
            df_out, splits, split_meta = make_splits_time_extrapolation_per_lineage(
                df=df_out,
                label_col=label_col,
                date_col=date_col,
                train_ratio=float(args.train_ratio),
                val_ratio=float(args.val_ratio),
                test_ratio=float(args.test_ratio),
                random_state=int(args.seed),
                drop_invalid_dates=(not bool(args.keep_invalid_dates)),
            )
        else:
            df_out, splits, split_meta = make_splits_time_extrapolation(
                df=df_out,
                date_col=date_col,
                train_ratio=float(args.train_ratio),
                val_ratio=float(args.val_ratio),
                test_ratio=float(args.test_ratio),
                random_state=int(args.seed),
                drop_invalid_dates=(not bool(args.keep_invalid_dates)),
            )
        stage_counts["after_time_split_drop_invalid_date"] = int(len(df_out))

    # ====== 写四件套 ======
    dedup_csv = os.path.join(out_dir, "AllNuclMetadata_dedup.csv")
    npz_path  = os.path.join(out_dir, "split_indices.npz")
    snapshot_json = os.path.join(out_dir, "prepare_config_snapshot.json")
    summary_md = os.path.join(out_dir, "data_summary.md")

    df_out.to_csv(dedup_csv, index=False)

    np.savez(
        npz_path,
        train_idx=splits["train_idx"],
        val_idx=splits["val_idx"],
        test_idx=splits["test_idx"],
    )

    # snapshot（含最终统计，便于可追溯）
    final_counts = df_out[label_col].value_counts().sort_values(ascending=False).to_dict()
    snapshot = {
        "version_dir": out_dir,
        "version_dir_name": version_dir_name,
        "hash8": hash8,
        "hash8_source": "config_core",
        "config_core": config_core,
        "final": {
            "N": int(len(df_out)),
            "num_classes": int(df_out[label_col].nunique()),
            "classes": sorted(df_out[label_col].unique().tolist()),
            "counts_per_class": {k: int(v) for k, v in final_counts.items()},
        },
        "stage_counts": stage_counts,
        "qc_fail_breakdown": qc_fail_breakdown,
        "dedup_stats": dedup_stats,
        "split_meta": split_meta,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }

    with open(snapshot_json, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    # summary.md（把中间过程统计写清楚，替代中间 CSV）
        cfg_for_md = {
        "min_lineage_count": int(args.min_lineage_count),
        "max_lineage_count": int(args.max_lineage_count),
        "train_ratio": float(args.train_ratio),
        "val_ratio": float(args.val_ratio),
        "test_ratio": float(args.test_ratio),
        "split_strategy": str(args.split_strategy),
        "time_split_mode": str(getattr(args, "time_split_mode", "")),
        "ambiguous_policy": str(ambiguous_policy),
    }
    write_data_summary_md(
        path=summary_md,
        version_dir=version_dir_name,
        hash8=hash8,
        stage_counts=stage_counts,
        qc_fail_breakdown=qc_fail_breakdown,
        label_col=label_col,
        df_final=df_out,
        splits=splits,
        lineage_counts_all=lineage_counts_all,
        dedup_stats=dedup_stats,
        cfg=cfg_for_md,
        split_meta=split_meta,
    )

    print("\n=== DONE ===")
    print("版本目录：", out_dir)
    print("仅输出四件套：")
    print("  - AllNuclMetadata_dedup.csv")
    print("  - split_indices.npz")
    print("  - prepare_config_snapshot.json")
    print("  - data_summary.md")
    print(f"最终 N={len(df_out)}，类别数={df_out[label_col].nunique()}，seed={args.seed}，hash8={hash8}")
    if args.split_strategy == "time" and split_meta is not None:
        # v5: per_lineage 模式下 meta 可能没有统一 cut_dates；且为稳健起见使用 get
        tr = int(split_meta.get("train_size", len(splits["train_idx"])))
        va = int(split_meta.get("val_size", len(splits["val_idx"])))
        te = int(split_meta.get("test_size", len(splits["test_idx"])))
        print(
            f"time split: train/val/test={tr}/{va}/{te}, "
            f"time_split_mode={split_meta.get('time_split_mode')}, "
            f"cut_dates={split_meta.get('cut_dates')}, "
            f"date_col={split_meta.get('date_col')}"
        )


if __name__ == "__main__":
    main()