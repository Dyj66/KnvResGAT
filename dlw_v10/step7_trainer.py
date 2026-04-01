# -*- coding: utf-8 -*-
# step7_trainer
#
# 变更点（loss / residual 参数化配套）：
# 1) 接受模型输出 logits；loss 在此统一计算（CE(label_smoothing) / Focal）
# 2) class_weighting 可选：inv_freq / none（保持默认 inv_freq 与旧行为一致）
# 3) predict_global 改为 softmax(logits) 做概率累加
#
# 本次最小新增：
# 4) predict_global 额外返回 mean_probs（用于校准/置信度分析落盘），不改变 argmax 结果

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from metrics_utils import compute_metrics


def compute_class_weights(labels, train_idx, num_classes):
    y = labels[train_idx]
    cnt = np.bincount(y, minlength=num_classes).astype(np.float32)
    w = 1.0 / np.maximum(cnt, 1.0)
    w = w / w.mean()
    return cnt, w.astype(np.float32)


def _loss_ce(logits, y, weight_t=None, label_smoothing=0.0):
    # PyTorch CE 支持 label_smoothing（较新版本）
    ls = float(label_smoothing or 0.0)
    try:
        return F.cross_entropy(logits, y, weight=weight_t, label_smoothing=ls)
    except TypeError:
        # 兼容旧 torch：退化为无 label_smoothing
        return F.cross_entropy(logits, y, weight=weight_t)


def _loss_focal(logits, y, weight_t=None, gamma=2.0, label_smoothing=0.0):
    """
    多分类 focal loss：
      FL = (1 - pt)^gamma * CE
    注意：若 label_smoothing>0，则 pt 与 CE 均基于 smoothed CE 的实现并不严谨；
         这里采取工程上常用折中：CE 用 label_smoothing（若可用），pt 仍取 softmax 概率。
    """
    ce = _loss_ce(logits, y, weight_t=weight_t, label_smoothing=label_smoothing)
    with torch.no_grad():
        pt = torch.softmax(logits, dim=1).gather(1, y.view(-1, 1)).squeeze(1).clamp(min=1e-8, max=1.0)
    gamma = float(gamma or 2.0)
    mod = (1.0 - pt) ** gamma
    return (mod * ce).mean() if ce.ndim > 0 else mod.mean() * ce


def _compute_loss(args, logits, y, weight_t):
    loss_type = str(getattr(args, "loss_type", "ce") or "ce").lower()
    label_smoothing = float(getattr(args, "label_smoothing", 0.0) or 0.0)
    focal_gamma = float(getattr(args, "focal_gamma", 2.0) or 2.0)

    if loss_type == "ce":
        return _loss_ce(logits, y, weight_t=weight_t, label_smoothing=label_smoothing)
    if loss_type == "focal":
        return _loss_focal(logits, y, weight_t=weight_t, gamma=focal_gamma, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss_type: {loss_type} (supported: ce, focal)")


def train_one_epoch(model, graphs, optimizer, class_weights_t, device, args):
    model.train()
    losses = []

    for g in graphs:
        if g.train_mask.sum().item() == 0:
            continue

        g = g.to(device)
        optimizer.zero_grad()

        logits = model(g)

        use_w = str(getattr(args, "class_weighting", "inv_freq") or "inv_freq").lower()
        weight_t = class_weights_t if use_w == "inv_freq" else None

        loss = _compute_loss(args, logits[g.train_mask], g.y[g.train_mask], weight_t=weight_t)

        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def predict_global(model, graphs, device, n_nodes: int, num_classes: int):
    model.eval()
    sum_probs = np.zeros((n_nodes, num_classes), dtype=np.float32)
    cnt = np.zeros((n_nodes,), dtype=np.int32)

    for g in graphs:
        g = g.to(device)
        logits = model(g)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
        gid = g.global_idx.detach().cpu().numpy().astype(np.int64)

        sum_probs[gid] += probs
        cnt[gid] += 1

    covered = cnt > 0
    mean_probs = np.zeros_like(sum_probs, dtype=np.float32)

    pred = np.full((n_nodes,), -1, dtype=np.int64)
    if covered.any():
        mean_probs[covered] = sum_probs[covered] / cnt[covered][:, None].astype(np.float32)
        pred[covered] = mean_probs[covered].argmax(axis=1).astype(np.int64)

    return pred, mean_probs, covered, cnt


def _make_split_masks(n_nodes: int, train_idx, val_idx, test_idx):
    m_train = np.zeros((n_nodes,), dtype=bool)
    m_val = np.zeros((n_nodes,), dtype=bool)
    m_test = np.zeros((n_nodes,), dtype=bool)

    m_train[np.asarray(train_idx, dtype=np.int64)] = True
    m_val[np.asarray(val_idx, dtype=np.int64)] = True
    m_test[np.asarray(test_idx, dtype=np.int64)] = True
    return m_train, m_val, m_test


def _assert_split_covered(covered: np.ndarray, split_idx: np.ndarray, name: str):
    split_idx = np.asarray(split_idx, dtype=np.int64)
    miss = split_idx[~covered[split_idx]]
    if miss.size > 0:
        raise RuntimeError(
            f"[EVAL] split '{name}' has {miss.size} nodes not covered by any subgraph. "
            f"Example missing idx: {miss[:10].tolist()} "
            f"(This should not happen if local_chunk_size covers all nodes.)"
        )


def run_training(
    args,
    model,
    graphs,
    labels,
    train_idx,
    val_idx,
    test_idx,
    num_classes,
):
    print(f"\n[3/4] Train: model={args.model}, seed={args.seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_nodes = int(len(labels))
    labels = np.asarray(labels, dtype=np.int64)

    class_counts, class_weights = compute_class_weights(labels, train_idx, num_classes)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0

    for epoch in tqdm(range(1, args.epochs + 1), desc="epochs", unit="ep"):
        loss = train_one_epoch(model, graphs, optimizer, class_weights_t, device, args=args)

        pred_global, prob_global, covered, cnt = predict_global(model, graphs, device, n_nodes=n_nodes, num_classes=num_classes)
        _assert_split_covered(covered, val_idx, "val")
        val_metrics = compute_metrics(labels[val_idx], pred_global[val_idx])
        val_f1 = val_metrics["macro_f1"]

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % args.log_interval == 0:
            print(
                f"Epoch {epoch:4d} | loss={loss:.4f} | val_macro_f1={val_f1:.4f} "
                f"| best={best_val_f1:.4f} | no_improve={no_improve}"
            )

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    pred_global, prob_global, covered, cnt = predict_global(model, graphs, device, n_nodes=n_nodes, num_classes=num_classes)
    _assert_split_covered(covered, test_idx, "test")

    test_metrics = compute_metrics(labels[test_idx], pred_global[test_idx])
    print(f"\n[4/4] Final test metrics: {test_metrics}")

    global_idx = np.arange(n_nodes, dtype=np.int64)
    y_true_all = labels
    y_pred_all = pred_global
    m_train, m_val, m_test = _make_split_masks(n_nodes, train_idx, val_idx, test_idx)

    return global_idx, y_true_all, y_pred_all, prob_global, m_train, m_val, m_test, test_metrics
