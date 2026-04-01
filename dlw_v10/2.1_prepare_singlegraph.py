#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1.2-prepare_singlegraph_from_raw_merged.py

基于 AllNuclMetadata_raw_merged.csv 生成“单图实验数据版本”（N ≤ max_nodes，默认 2800）
仅输出四件套：
  1) AllNuclMetadata_dedup.csv
  2) split_indices.npz
  3) prepare_config_snapshot.json
  4) data_summary.md（中文）

设计原则：
- 尽量复用 1.1-prepare_from_info_seq_v2.py 的处理语义：QC 标记/过滤、去重、分层划分（train/val/test）
- 改为从 raw_merged.csv 直接起步：QC -> 过滤 -> 去重 -> 类别选择 -> 分层抽样（≤2800）-> 分层划分
- 每次运行生成一个“可读版本目录名”，并用 config 的规范化 hash8 防冲突
- 禁止生成任何额外中间文件

=====================
使用示例（3 选 3）
=====================

# A) topN_by_frequency：取出现频率最高的 12 个谱系，均衡抽样，k-mer/NV/建图阶段直接用输出即可
python 1.2-prepare_singlegraph_from_raw_merged.py \
  --input_csv AllNuclMetadata_raw_merged.csv \
  --out_root singlegraph_versions \
  --label_col Lineage \
  --class_strategy topN_by_frequency \
  --top_n 12 \
  --max_nodes 2800 \
  --per_class_cap 300 \
  --balance \
  --seed 42

# B) min_samples_threshold + max_classes：至少 200/类，最多 12 类；均衡抽样
python 1.2-prepare_singlegraph_from_raw_merged.py \
  --input_csv AllNuclMetadata_raw_merged.csv \
  --out_root singlegraph_versions \
  --class_strategy min_samples_threshold \
  --min_samples_per_class 200 \
  --max_classes 12 \
  --max_nodes 2800 \
  --per_class_cap 280 \
  --balance \
  --seed 42

# C) whitelist/blacklist：白名单（逗号分隔或 txt 路径）；非均衡抽样（按类比例分配，但每类有 cap）
python 1.2-prepare_singlegraph_from_raw_merged.py \
  --input_csv AllNuclMetadata_raw_merged.csv \
  --out_root singlegraph_versions \
  --class_strategy whitelist_blacklist \
  --class_whitelist BA.2,BA.5,XBB.1.5 \
  --max_nodes 2800 \
  --per_class_cap 400 \
  --seed 42 \
  --no-balance
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1.2-prepare_singlegraph_from_raw_merged.py

（说明略，保持不动）
"""
from time import time
import argparse
import datetime as _dt
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# -------------------------
# 1) 与 1.1 脚本语义对齐的默认配置
# -------------------------

DEFAULT_KEEP_COLS = [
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

DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_VAL_RATIO = 0.1
DEFAULT_TEST_RATIO = 0.1


# -------------------------
# 2) 工具函数
# -------------------------

def _now_tag() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M")


def _canonical_json_bytes(obj: Any) -> bytes:
    """用于 hash：确保 key 排序、无多余空格、数值/布尔稳定序列化。"""
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return s.encode("utf-8")


def _hash8_from_config(cfg: Dict[str, Any]) -> str:
    h = hashlib.sha256(_canonical_json_bytes(cfg)).hexdigest()
    return h[:8]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """与 1.1 load_info_tsv 的列名处理保持一致：空格->下划线。"""
    df = df.copy()
    df.columns = df.columns.astype(str).str.replace(" ", "_")
    return df


def _parse_list_or_txt(v: Optional[str]) -> List[str]:
    """
    支持两种输入：
    - 'A,B,C'（逗号分隔）
    - '/path/to/list.txt'（每行一个）
    """
    print(f"解析列表/文本输入：{v}")
    if v is None:
        return []
    v = v.strip()
    if not v:
        return []
    if os.path.exists(v) and os.path.isfile(v) and v.lower().endswith(".txt"):
        items: List[str] = []
        with open(v, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    items.append(s)
        return items
    return [x.strip() for x in v.split(",") if x.strip()]


def _safe_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return s in ("1", "true", "t", "yes", "y")


def _has_complete_artifacts(out_dir: str) -> bool:
    """检查版本目录内四件套是否完整。"""
    required = [
        "AllNuclMetadata_dedup.csv",
        "split_indices.npz",
        "prepare_config_snapshot.json",
        "data_summary.md",
    ]
    return os.path.isdir(out_dir) and all(os.path.exists(os.path.join(out_dir, f)) for f in required)


# -------------------------
# 3) QC（尽量复用 1.1 语义）
# -------------------------

def add_qc_flags_like_11(
    df: pd.DataFrame,
    seq_col: str,
    host_col: Optional[str],
    min_seq_len: int,
    max_seq_len: int,
    allowable_bases: Set[str],
    max_n_ratio: float = 0.0,
    host_human_only: bool = True,
) -> pd.DataFrame:
    """
    （保持不动）
    """
    print("3)=== 添加 QC 标记 ===")
    add_qc_flags_time = time()

    df = df.copy()

    df["seq_len"] = df[seq_col].astype(str).str.len()
    df["length_ok"] = df["seq_len"].between(min_seq_len, max_seq_len)

    def _n_ratio(seq: Any) -> float:
        s = str(seq).upper()
        if not s:
            return 1.0
        return s.count("N") / max(len(s), 1)

    def _has_ambiguous(seq: Any) -> bool:
        s = str(seq).upper()
        if not s:
            return True
        return any(base not in allowable_bases for base in s)

    df["n_ratio"] = df[seq_col].apply(_n_ratio)
    df["n_ratio_ok"] = df["n_ratio"] <= float(max_n_ratio)

    df["contains_ambiguous"] = df[seq_col].apply(_has_ambiguous)
    df["no_ambiguous"] = ~df["contains_ambiguous"]

    if host_human_only:
        if host_col is not None and host_col in df.columns:
            df["host_ok"] = df[host_col].astype(str).str.lower().str.contains("human")
        else:
            df["host_ok"] = True
    else:
        df["host_ok"] = True

    print(f"添加 QC 标记耗时：{time() - add_qc_flags_time:.2f} 秒")
    return df


def apply_qc_filter_like_11(df_qc: pd.DataFrame) -> pd.DataFrame:
    """
    （保持不动）
    """
    print("4) === 应用 QC 过滤 ===")
    mask = (
        df_qc["length_ok"]
        & df_qc["no_ambiguous"]
        & df_qc["host_ok"]
        & df_qc["n_ratio_ok"]
    )
    return df_qc.loc[mask].copy()


# -------------------------
# 4) 去重（复用 1.1 语义）
# -------------------------

def deduplicate_sequences_like_11(
    df: pd.DataFrame,
    seq_col: str,
    id_col: str = "Sequence_ID",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    （保持不动）
    """
    print("=== 去重序列 ===")
    stats: Dict[str, int] = {}
    n_before = len(df)

    df_id_dedup = df.drop_duplicates(subset=[id_col])
    stats["dup_by_id_removed"] = n_before - len(df_id_dedup)

    n_before_seq = len(df_id_dedup)
    df_seq_dedup = df_id_dedup.drop_duplicates(subset=[seq_col])
    stats["dup_by_seq_removed"] = n_before_seq - len(df_seq_dedup)
    stats["final_rows"] = len(df_seq_dedup)
    return df_seq_dedup, stats


# -------------------------
# 5) 类别选择（3 种策略）
# -------------------------

def select_classes(
    df: pd.DataFrame,
    label_col: str,
    strategy: str,
    top_n: int,
    min_samples_per_class: int,
    max_classes: int,
    whitelist: Sequence[str],
    blacklist: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    （保持不动）
    """
    print("5) === 选择类别 ===")
    counts = df[label_col].value_counts()
    info: Dict[str, Any] = {"strategy": strategy}

    if strategy == "topN_by_frequency":
        chosen = counts.head(int(top_n)).index.tolist()
        info.update({"top_n": int(top_n), "chosen_classes": chosen})
        out = df[df[label_col].isin(chosen)].copy()
        return out, info

    if strategy == "min_samples_threshold":
        eligible = counts[counts >= int(min_samples_per_class)]
        if len(eligible) > int(max_classes):
            eligible = eligible.sort_values(ascending=False).head(int(max_classes))
        chosen = eligible.index.tolist()
        info.update({
            "min_samples_per_class": int(min_samples_per_class),
            "max_classes": int(max_classes),
            "chosen_classes": chosen,
        })
        out = df[df[label_col].isin(chosen)].copy()
        return out, info

    if strategy == "whitelist_blacklist":
        w = list(whitelist) if whitelist else []
        b = set(blacklist) if blacklist else set()

        if w:
            chosen = [c for c in w if c in counts.index and c not in b]
        else:
            chosen = [c for c in counts.index.tolist() if c not in b]

        info.update({
            "class_whitelist": list(whitelist),
            "class_blacklist": list(blacklist),
            "chosen_classes": chosen,
        })
        out = df[df[label_col].isin(chosen)].copy()
        return out, info

    raise ValueError(f"Unknown class strategy: {strategy}")


# -------------------------
# 6) 分层抽样（先定最终样本集合，再 split）
# -------------------------

def stratified_sample(
    df: pd.DataFrame,
    label_col: str,
    max_nodes: int,
    per_class_cap: int,
    balance: bool,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    （保持不动）
    """
    print("6) === 分层抽样 ===")
    rng = np.random.default_rng(int(seed))

    counts = df[label_col].value_counts()
    classes = counts.index.tolist()
    k = len(classes)
    if k == 0:
        raise RuntimeError("类别集合为空：请检查 QC/类别策略/label_col 是否正确。")

    max_nodes = int(max_nodes)
    per_class_cap = int(per_class_cap)

    info: Dict[str, Any] = {
        "balance": bool(balance),
        "per_class_cap": per_class_cap,
        "max_nodes": max_nodes,
        "num_classes_before_sampling": k,
        "counts_before_sampling": counts.to_dict(),
    }

    if balance:
        base = max_nodes // k
        target = min(per_class_cap, base, int(counts.min()))
        target = max(target, 1)
        samples = []
        for c in classes:
            sub = df[df[label_col] == c]
            n = min(len(sub), target)
            idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
            samples.append(df.loc[idx])
        df_s = pd.concat(samples, axis=0).sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
        info.update({
            "sampling_mode": "balanced_equal_per_class",
            "target_per_class": target,
            "final_num_classes": k,
            "final_N": int(len(df_s)),
        })
        return df_s, info

    raw_alloc = (counts / counts.sum() * max_nodes).round().astype(int)
    raw_alloc = raw_alloc.clip(lower=1)
    alloc = raw_alloc.clip(upper=per_class_cap)

    total = int(alloc.sum())
    if total > max_nodes:
        order = alloc.sort_values(ascending=True).index.tolist()
        i = 0
        while total > max_nodes and i < 10_000_000:
            c = order[i % len(order)]
            if alloc[c] > 1:
                alloc[c] -= 1
                total -= 1
            i += 1

    samples = []
    for c in classes:
        sub = df[df[label_col] == c]
        n = min(len(sub), int(alloc[c]))
        if n <= 0:
            continue
        idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
        samples.append(df.loc[idx])

    df_s = pd.concat(samples, axis=0)
    df_s = df_s.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)
    if len(df_s) > max_nodes:
        df_s = df_s.iloc[:max_nodes].copy().reset_index(drop=True)

    info.update({
        "sampling_mode": "proportional_capped",
        "alloc_per_class": {k: int(v) for k, v in alloc.to_dict().items()},
        "final_num_classes": int(df_s[label_col].nunique()),
        "final_N": int(len(df_s)),
    })
    return df_s, info


# -------------------------
# 7) 分层划分（复用 1.1 逻辑）
# -------------------------

def make_stratified_splits_like_11(
    df: pd.DataFrame,
    label_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_seed: int,
) -> Dict[str, np.ndarray]:
    """
    （保持不动）
    """
    print("7) === 生成分层划分索引 ===")
    train_ratio = float(train_ratio)
    val_ratio = float(val_ratio)
    test_ratio = float(test_ratio)

    s = train_ratio + val_ratio + test_ratio
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"split 比例之和必须为 1.0，当前为 {s}")

    labels = df[label_col].to_numpy()
    idx_all = np.arange(len(df))

    test_size = test_ratio
    train_val_idx, test_idx = train_test_split(
        idx_all,
        test_size=test_size,
        random_state=int(split_seed),
        stratify=labels,
    )

    val_ratio_in_train_val = val_ratio / (train_ratio + val_ratio)
    labels_train_val = labels[train_val_idx]

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio_in_train_val,
        random_state=int(split_seed),
        stratify=labels_train_val,
    )

    return {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}


# -------------------------
# 8) 版本目录名（改：去掉时间戳）
# -------------------------

def build_qc_key(
    min_len: int, max_len: int, max_n_ratio: float, host_human_only: bool, allow_ambiguous: bool
) -> str:
    print("=== 构建 QC Key ===")
    host_tag = "hostH" if host_human_only else "hostAny"
    amb_tag = "amb0" if (not allow_ambiguous) else "amb1"
    ntag = f"N{max_n_ratio:.3f}".rstrip("0").rstrip(".")
    return f"len{min_len}-{max_len}_{ntag}_{host_tag}_{amb_tag}"


def build_cls_key(strategy: str, top_n: int, min_samples: int, max_classes: int,
                  whitelist: Sequence[str], blacklist: Sequence[str],
                  balance: bool, per_class_cap: int) -> str:
    print("=== 构建 CLS Key ===")
    if strategy == "topN_by_frequency":
        base = f"top{int(top_n)}"
    elif strategy == "min_samples_threshold":
        base = f"min{int(min_samples)}_max{int(max_classes)}"
    elif strategy == "whitelist_blacklist":
        if whitelist:
            base = f"wl{len(list(whitelist))}"
        else:
            base = "wlAll"
        if blacklist:
            base += f"_bl{len(list(blacklist))}"
    else:
        base = "cls"
    bal = "bal" if balance else "strat"
    return f"{base}_{bal}_cap{int(per_class_cap)}"


def build_split_key(train_ratio: float, val_ratio: float, test_ratio: float) -> str:
    def _pct(x: float) -> str:
        return str(int(round(float(x) * 100)))
    return f"{_pct(train_ratio)}-{_pct(val_ratio)}-{_pct(test_ratio)}"


def build_version_dir_name(
    qc_key: str,
    cls_key: str,
    split_key: str,
    nmax: int,
    seed_tag: str,
    hash8: str,
) -> str:
    # 改动点：去掉 v{_now_tag()}
    return f"v__QC{qc_key}__CLS{cls_key}__SPL{split_key}__N{int(nmax)}__s{seed_tag}__h{hash8}"


# -------------------------
# 9) 中文摘要（data_summary.md）
# -------------------------
# （这里保持不动，略：你的 write_data_summary_md 等函数原样保留）
def _md_table_from_dict(d: Dict[str, int], headers: Tuple[str, str]) -> str:
    print("9) === 生成 Markdown 表格 ===")
    lines = []
    lines.append(f"| {headers[0]} | {headers[1]} |")
    lines.append("|---|---:|")
    for k, v in d.items():
        lines.append(f"| {k} | {int(v)} |")
    return "\n".join(lines)


def write_data_summary_md(
    path: str,
    version_dir_name: str,
    snapshot_hash8: str,
    label_col: str,
    df: pd.DataFrame,
    splits: Dict[str, np.ndarray],
    qc_summary: Dict[str, Any],
    dedup_stats: Dict[str, int],
    class_strategy_info: Dict[str, Any],
    sampling_info: Dict[str, Any],
    split_ratios: Dict[str, float],
) -> None:
    print("=== 写入数据摘要 Markdown ===")
    N = len(df)
    num_classes = int(df[label_col].nunique())
    counts = df[label_col].value_counts().sort_values(ascending=False).to_dict()

    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    def _split_dist(idx: np.ndarray) -> Dict[str, int]:
        sub = df.iloc[idx]
        return sub[label_col].value_counts().sort_values(ascending=False).to_dict()

    train_dist = _split_dist(train_idx)
    val_dist = _split_dist(val_idx)
    test_dist = _split_dist(test_idx)

    lines: List[str] = []
    lines.append(f"# 单图实验数据版本摘要\n")
    lines.append(f"- 版本目录名：`{version_dir_name}`")
    lines.append(f"- 配置哈希：`{snapshot_hash8}`")
    lines.append(f"- 标签列：`{label_col}`")
    lines.append(f"- 最终节点数 N：**{N}**（要求 ≤ {sampling_info.get('max_nodes')}）")
    lines.append(f"- 类别数：**{num_classes}**\n")

    lines.append("## 一、QC 条件摘要\n")
    lines.append(f"- 长度范围：{qc_summary['min_seq_len']} ~ {qc_summary['max_seq_len']}")
    lines.append(f"- 最大 N 比例阈值：{qc_summary['max_n_ratio']}")
    lines.append(f"- Host 限制：{'仅 human' if qc_summary['host_human_only'] else '不限制'}")
    lines.append(f"- 简并碱基策略：{'严格仅 A/C/G/T（对齐1.1）' if (not qc_summary['allow_ambiguous']) else '允许非ACGT（不推荐）'}\n")

    lines.append("## 二、去重规则摘要\n")
    lines.append("- 两级去重：先 `Sequence_ID`，再 `Sequence`（对齐 1.1）")
    lines.append(f"- 按 Sequence_ID 去重移除：{dedup_stats.get('dup_by_id_removed', 0)}")
    lines.append(f"- 按 Sequence 去重移除：{dedup_stats.get('dup_by_seq_removed', 0)}\n")

    lines.append("## 三、类别策略与抽样策略\n")
    lines.append(f"- 类别选择策略：`{class_strategy_info.get('strategy')}`")
    if "chosen_classes" in class_strategy_info:
        lines.append(f"- 最终类别集合（{len(class_strategy_info['chosen_classes'])}）：{', '.join(class_strategy_info['chosen_classes'])}")
    lines.append(f"- 分层抽样：{'均衡抽样（每类同数）' if sampling_info.get('balance') else '按比例抽样（每类有上限）'}")
    lines.append(f"- 每类上限 per_class_cap：{sampling_info.get('per_class_cap')}")
    if sampling_info.get("balance"):
        lines.append(f"- 均衡每类抽样数 target_per_class：{sampling_info.get('target_per_class')}")
    lines.append("\n### 最终每类样本数\n")
    lines.append(_md_table_from_dict(counts, ("类别", "样本数")))
    lines.append("")

    lines.append("## 四、train/val/test 划分摘要\n")
    lines.append(f"- 划分比例：train={split_ratios['train_ratio']}, val={split_ratios['val_ratio']}, test={split_ratios['test_ratio']}")
    lines.append(f"- train 样本数：{len(train_idx)}")
    lines.append(f"- val 样本数：{len(val_idx)}")
    lines.append(f"- test 样本数：{len(test_idx)}\n")

    lines.append("### train 各类分布\n")
    lines.append(_md_table_from_dict(train_dist, ("类别", "样本数")))
    lines.append("\n### val 各类分布\n")
    lines.append(_md_table_from_dict(val_dist, ("类别", "样本数")))
    lines.append("\n### test 各类分布\n")
    lines.append(_md_table_from_dict(test_dist, ("类别", "样本数")))
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# -------------------------
# 10) 主流程（加：提前算目录名 + 已存在则跳过）
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--input_csv", default="/Users/dyj/vscode/20251211_paper/data_prepared_from_info_seq/AllNuclMetadata_raw_merged.csv",
                    help="唯一源数据 raw merged CSV")
    ap.add_argument("--out_root", default="singlegraph_versions", help="版本目录输出根路径")
    ap.add_argument("--label_col", default="Lineage", help="标签列（默认 Lineage）")
    ap.add_argument("--seq_col", default="Sequence", help="序列列（默认 Sequence）")
    ap.add_argument("--id_col", default="Sequence_ID", help="ID 列（默认 Sequence_ID）")
    ap.add_argument("--host_col", default="Host", help="Host 列名（默认 Host；若不存在将自动忽略）")

    ap.add_argument("--seed", type=int, default=42, help="主 seed（data_seed/split_seed 默认都取它）")
    ap.add_argument("--data_seed", type=int, default=None, help="数据抽样 seed（可选）")
    ap.add_argument("--split_seed", type=int, default=None, help="划分 seed（可选）")

    ap.add_argument("--max_nodes", type=int, default=2800, help="最终节点上限（默认 2800）")
    ap.add_argument("--per_class_cap", type=int, default=300, help="每类最多抽样数（与 max_nodes 共同约束）")
    ap.add_argument("--balance", dest="balance", action="store_true", help="强制均衡：每类抽同样数量（默认开启）")
    ap.add_argument("--no-balance", dest="balance", action="store_false", help="不均衡：按比例分配（每类有 cap）")
    ap.set_defaults(balance=True)

    ap.add_argument("--train_ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    ap.add_argument("--val_ratio", type=float, default=DEFAULT_VAL_RATIO)
    ap.add_argument("--test_ratio", type=float, default=DEFAULT_TEST_RATIO)

    ap.add_argument("--min_seq_len", type=int, default=29000)
    ap.add_argument("--max_seq_len", type=int, default=30000)
    ap.add_argument("--max_n_ratio", type=float, default=0.0, help="允许 N 的最大比例（默认 0，严格对齐 1.1）")
    ap.add_argument("--host_human_only", action="store_true", help="仅保留 host 包含 human（默认开启）")
    ap.add_argument("--no-host_human_only", dest="host_human_only", action="store_false")
    ap.set_defaults(host_human_only=True)

    ap.add_argument("--allow_ambiguous", action="store_true", help="允许非 A/C/G/T（不推荐，默认关闭）")

    ap.add_argument(
        "--class_strategy",
        choices=["topN_by_frequency", "min_samples_threshold", "whitelist_blacklist"],
        default="min_samples_threshold",
        help="类别选择策略（三选一）",
    )
    ap.add_argument("--top_n", type=int, default=12, help="topN 策略参数")
    ap.add_argument("--min_samples_per_class", type=int, default=200, help="min_samples 策略参数")
    ap.add_argument("--max_classes", type=int, default=12, help="min_samples 策略参数：最多类数")
    ap.add_argument("--class_whitelist", default=None, help="白名单：逗号分隔或 txt 路径")
    ap.add_argument("--class_blacklist", default=None, help="黑名单：逗号分隔或 txt 路径")

    ap.add_argument(
        "--keep_cols",
        default=",".join(DEFAULT_KEEP_COLS),
        help="输出列白名单（逗号分隔）；至少包含 Sequence_ID/Sequence/label_col",
    )

    args = ap.parse_args()

    data_seed = int(args.data_seed) if args.data_seed is not None else int(args.seed)
    split_seed = int(args.split_seed) if args.split_seed is not None else int(args.seed)
    seed_tag = f"{data_seed}_{split_seed}" if data_seed != split_seed else f"{data_seed}"

    # ====== 新增：提前构建 qc_key/cls_key/split_key + config_core_hash8 + 版本目录名 ======
    label_col = args.label_col.replace(" ", "_")
    seq_col = args.seq_col.replace(" ", "_")
    id_col = args.id_col.replace(" ", "_")
    host_col = args.host_col.replace(" ", "_") if args.host_col else None

    keep_cols = [c.strip().replace(" ", "_") for c in args.keep_cols.split(",") if c.strip()]
    for must in [id_col, seq_col, label_col]:
        if must not in keep_cols:
            keep_cols.append(must)

    whitelist = _parse_list_or_txt(args.class_whitelist)
    blacklist = _parse_list_or_txt(args.class_blacklist)

    allowable_bases = set("ACGT") if (not args.allow_ambiguous) else set("ACGTN")

    qc_key = build_qc_key(
        min_len=int(args.min_seq_len),
        max_len=int(args.max_seq_len),
        max_n_ratio=float(args.max_n_ratio),
        host_human_only=bool(args.host_human_only),
        allow_ambiguous=bool(args.allow_ambiguous),
    )
    cls_key = build_cls_key(
        strategy=args.class_strategy,
        top_n=int(args.top_n),
        min_samples=int(args.min_samples_per_class),
        max_classes=int(args.max_classes),
        whitelist=whitelist,
        blacklist=blacklist,
        balance=bool(args.balance),
        per_class_cap=int(args.per_class_cap),
    )
    split_key = build_split_key(float(args.train_ratio), float(args.val_ratio), float(args.test_ratio))

    # 核心配置（只含参数，不含最终统计），用于确定性 hash8
    config_core = {
        "script": os.path.basename(__file__),
        "input_csv": os.path.abspath(args.input_csv),
        "out_root": os.path.abspath(args.out_root),
        "columns": {
            "standardize_rule": "spaces_to_underscore",
            "label_col": label_col,
            "seq_col": seq_col,
            "id_col": id_col,
            "host_col": host_col,
            "keep_cols_requested": keep_cols,
        },
        "seeds": {
            "seed": int(args.seed),
            "data_seed": int(data_seed),
            "split_seed": int(split_seed),
        },
        "limits": {
            "max_nodes": int(args.max_nodes),
            "per_class_cap": int(args.per_class_cap),
            "balance": bool(args.balance),
        },
        "qc": {
            "min_seq_len": int(args.min_seq_len),
            "max_seq_len": int(args.max_seq_len),
            "max_n_ratio": float(args.max_n_ratio),
            "host_human_only": bool(args.host_human_only),
            "allow_ambiguous": bool(args.allow_ambiguous),
            "allowable_bases": sorted(list(allowable_bases)),
            "qc_key": qc_key,
        },
        "class_selection": {
            "strategy": args.class_strategy,
            "top_n": int(args.top_n),
            "min_samples_per_class": int(args.min_samples_per_class),
            "max_classes": int(args.max_classes),
            "class_whitelist": whitelist,
            "class_blacklist": blacklist,
        },
        "split": {
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
            "split_key": split_key,
        },
        "keys": {
            "qc_key": qc_key,
            "cls_key": cls_key,
            "split_key": split_key,
            "seed_tag": seed_tag,
        },
    }

    hash8 = _hash8_from_config(config_core)
    version_dir_name = build_version_dir_name(
        qc_key=qc_key,
        cls_key=cls_key,
        split_key=split_key,
        nmax=int(args.max_nodes),
        seed_tag=seed_tag,
        hash8=hash8,
    )
    out_dir = os.path.join(args.out_root, version_dir_name)

    # ====== 新增：若已存在且四件套齐全，直接跳过 ======
    if _has_complete_artifacts(out_dir):
        print(f"\n[SKIP] 已存在版本目录且四件套完整：{out_dir}")
        print("不再重复执行 QC/去重/抽样/划分。")
        return

    # ====== 下面开始保持你原本的流程（仅把 version_dir_name/hash8/out_dir 的来源换成上面） ======

    if not os.path.exists(args.input_csv):
        print(f"错误：input_csv 不存在：{args.input_csv}")
        raise FileNotFoundError(f"input_csv 不存在：{args.input_csv}")

    df0 = pd.read_csv(args.input_csv)
    df0 = _standardize_columns(df0)

    print(f"输入数据行数：{len(df0)}，列数：{len(df0.columns)}")
    print(f"处理列名格式化...")

    for col in [label_col, seq_col, id_col]:
        if col not in df0.columns:
            raise ValueError(f"输入 CSV 缺少必要列：{col}。当前列：{list(df0.columns)[:30]} ...")

    df_qc = add_qc_flags_like_11(
        df=df0,
        seq_col=seq_col,
        host_col=host_col,
        min_seq_len=int(args.min_seq_len),
        max_seq_len=int(args.max_seq_len),
        allowable_bases=allowable_bases,
        max_n_ratio=float(args.max_n_ratio),
        host_human_only=bool(args.host_human_only),
    )
    df_qc_pass = apply_qc_filter_like_11(df_qc)

    df_dedup_all, dedup_stats = deduplicate_sequences_like_11(df_qc_pass, seq_col=seq_col, id_col=id_col)

    df_cls, cls_info = select_classes(
        df=df_dedup_all,
        label_col=label_col,
        strategy=args.class_strategy,
        top_n=int(args.top_n),
        min_samples_per_class=int(args.min_samples_per_class),
        max_classes=int(args.max_classes),
        whitelist=whitelist,
        blacklist=blacklist,
    )

    df_sampled, sampling_info = stratified_sample(
        df=df_cls,
        label_col=label_col,
        max_nodes=int(args.max_nodes),
        per_class_cap=int(args.per_class_cap),
        balance=bool(args.balance),
        seed=int(data_seed),
    )

    keep_cols_exist = [c for c in keep_cols if c in df_sampled.columns]
    df_out = df_sampled[keep_cols_exist].copy()
    for must in [id_col, seq_col, label_col]:
        if must not in df_out.columns:
            raise RuntimeError(f"输出缺少必要列：{must}（请检查 keep_cols / 列名映射）")

    splits = make_stratified_splits_like_11(
        df=df_out.reset_index(drop=True),
        label_col=label_col,
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        test_ratio=float(args.test_ratio),
        split_seed=int(split_seed),
    )

    qc_summary = config_core["qc"]
    split_ratios = config_core["split"]

    final_classes = sorted(df_out[label_col].unique().tolist())
    final_counts = df_out[label_col].value_counts().sort_values(ascending=False).to_dict()

    snapshot_base: Dict[str, Any] = {
        "script": os.path.basename(__file__),
        "input_csv": os.path.abspath(args.input_csv),
        "out_root": os.path.abspath(args.out_root),
        "version_dir_name": version_dir_name,
        "hash8": hash8,
        "hash8_source": "config_core",  # 关键：目录名 hash8 来自核心配置，保证可提前命中目录
        "config_core": config_core,

        "columns": {
            "standardize_rule": "spaces_to_underscore",
            "label_col": label_col,
            "seq_col": seq_col,
            "id_col": id_col,
            "host_col": host_col,
            "keep_cols_requested": keep_cols,
            "keep_cols_written": keep_cols_exist,
        },

        "limits": {
            "max_nodes": int(args.max_nodes),
            "per_class_cap": int(args.per_class_cap),
            "balance": bool(args.balance),
        },

        "seeds": {
            "seed": int(args.seed),
            "data_seed": int(data_seed),
            "split_seed": int(split_seed),
        },

        "qc": qc_summary,
        "dedup": {
            "rule": "drop_duplicates Sequence_ID then Sequence",
            "stats": dedup_stats,
        },

        "class_selection": cls_info,
        "sampling": sampling_info,
        "split": split_ratios,

        "final": {
            "N": int(len(df_out)),
            "num_classes": int(df_out[label_col].nunique()),
            "classes": final_classes,
            "counts_per_class": {k: int(v) for k, v in final_counts.items()},
        },
    }

    _ensure_dir(out_dir)

    dedup_csv = os.path.join(out_dir, "AllNuclMetadata_dedup.csv")
    split_npz = os.path.join(out_dir, "split_indices.npz")
    snapshot_json = os.path.join(out_dir, "prepare_config_snapshot.json")
    summary_md = os.path.join(out_dir, "data_summary.md")

    df_out.reset_index(drop=True).to_csv(dedup_csv, index=False)

    np.savez(
        split_npz,
        train_idx=splits["train_idx"],
        val_idx=splits["val_idx"],
        test_idx=splits["test_idx"],
    )

    with open(snapshot_json, "w", encoding="utf-8") as f:
        json.dump(snapshot_base, f, ensure_ascii=False, indent=2)

    write_data_summary_md(
        path=summary_md,
        version_dir_name=version_dir_name,
        snapshot_hash8=hash8,
        label_col=label_col,
        df=df_out.reset_index(drop=True),
        splits=splits,
        qc_summary=qc_summary,
        dedup_stats=dedup_stats,
        class_strategy_info=cls_info,
        sampling_info=sampling_info,
        split_ratios=split_ratios,
    )

    print("\n=== 单图版本生成完成 ===")
    print("版本目录：", out_dir)
    print("仅四件套：")
    print("  -", os.path.basename(dedup_csv))
    print("  -", os.path.basename(split_npz))
    print("  -", os.path.basename(snapshot_json))
    print("  -", os.path.basename(summary_md))
    print(f"最终 N={len(df_out)}，类别数={df_out[label_col].nunique()}，seed={seed_tag}，hash8={hash8}")


if __name__ == "__main__":
    main()
