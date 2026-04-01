# -*- coding: utf-8 -*-
# step4_preprocess_scaler
#
# 阶段职责：
#   对应原脚本中的“③ 仅用训练集统计量做标准化：若 scaler_train_only.json 存在且未强制重建则直接复用，否则在训练集上 fit 并写入 JSON”。
#
# 输入：
#   X（来自 step2/step3）, train_idx（来自 step1）, scaler_path（来自 step0）, rebuild_features（args.rebuild_features）
#
# 输出：
#   标准化后的 X（np.ndarray），并在需要时写入 scaler_train_only.json（与原脚本一致）
#
# 备注：
#   - 本文件仅做“函数/类移动 + 轻量封装 + import 组织”，不改变原始逻辑分支与默认行为。

import os
import json
import numpy as np
from sklearn.preprocessing import StandardScaler


def standardize_train_only(
    X: np.ndarray,
    train_idx: np.ndarray,
    scaler_path: str,
    rebuild_features: bool,
) -> np.ndarray:
    """仅用训练集统计量对特征做标准化。"""
    if os.path.exists(scaler_path) and not rebuild_features:
        sc = json.load(open(scaler_path, "r", encoding="utf-8"))
        mean = np.array(sc["mean"], dtype=np.float32)
        std = np.array(sc["std"], dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        X = (X - mean) / std
    else:
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaler.fit(X[train_idx])
        mean = scaler.mean_.astype(np.float32)
        std = scaler.scale_.astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        X = (X - mean) / std
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, open(scaler_path, "w", encoding="utf-8"))
    print("  - normalized with train-only scaler")
    return X

