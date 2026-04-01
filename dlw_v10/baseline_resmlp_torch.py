# baseline_resmlp_torch.py
import os, sys, argparse, time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from step1_dataio import load_metadata_and_split
from step2_features_knv import compute_knv_features
from step4_preprocess_scaler import standardize_train_only

def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    micf = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)[2]
    w_f1 = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]
    return {
        "accuracy": float(acc),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "micro_f1": float(micf),
        "weighted_f1": float(w_f1),
        "avg_type": "macro",
        "unmapped": 0,
        "unmapped_rate": 0.0,
    }

def append_csv(path, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(path):
        df0 = pd.read_csv(path)
        for c in df0.columns:
            if c not in df.columns: df[c] = np.nan
        for c in df.columns:
            if c not in df0.columns: df0[c] = np.nan
        df = df[df0.columns]
        df = pd.concat([df0, df], axis=0, ignore_index=True)
        df.to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)

def append_per_class(path, run_id, feature_type, k, model, seed, id2label, y_true, y_pred):
    rows = []
    labels = np.arange(len(id2label))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    for lid in labels:
        rows.append({
            "run_id": run_id,
            "feature_type": feature_type,
            "k": k,
            "model": model,
            "graph_type": "none",
            "graph_param": "-",
            "seed": seed,
            "label_id": int(lid),
            "lineage": id2label[int(lid)],
            "precision": float(p[lid]),
            "recall": float(r[lid]),
            "f1": float(f1[lid]),
            "support": int(sup[lid]),
        })
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df0 = pd.read_csv(path)
        df = pd.concat([df0, df], axis=0, ignore_index=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

class ResBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.dropout = float(dropout)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        h = self.ln1(x)
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.ln2(h)
        h = self.fc2(h)
        return x + h

class ResMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_blocks, num_classes, dropout):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.out = nn.Linear(hidden_dim, num_classes)
        self.dropout = float(dropout)

    def forward(self, x):
        x = F.relu(self.inp(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        for b in self.blocks:
            x = b(x)
        return self.out(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--num_blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(args.base_dir, label_col="Lineage")
    y = df["label"].to_numpy().astype(int)
    num_classes = len(label2id)

    results_dir = os.path.join(args.work_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_csv = os.path.join(results_dir, "all_results.csv")
    per_class_csv = os.path.join(results_dir, "per_class_metrics.csv")
    pred_dir = os.path.join(results_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    feat_dir = os.path.join(args.work_dir, "features", "knv", f"k{args.k}")
    os.makedirs(feat_dir, exist_ok=True)
    feat_path = os.path.join(feat_dir, f"X_knv_k{args.k}.npy")
    scaler_path = os.path.join(feat_dir, "scaler_train_only.json")

    X = compute_knv_features(df, k=args.k, seq_col="Sequence", cache_path=feat_path, force_rebuild=False, n_jobs=16, batch_size=64)
    if args.normalize:
        X = standardize_train_only(X, train_idx, scaler_path, rebuild_features=False)

    X_t = torch.from_numpy(X).float()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = ResMLP(in_dim=X.shape[1], hidden_dim=args.hidden_dim, num_blocks=args.num_blocks,
                   num_classes=num_classes, dropout=args.dropout).to(device)

    # class weights (inv-freq on train)
    cnt = np.bincount(y[train_idx], minlength=num_classes).astype(np.float32)
    w = 1.0 / np.maximum(cnt, 1.0)
    w = w / w.mean()
    w_t = torch.tensor(w, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def eval_split(idx):
        model.eval()
        with torch.no_grad():
            logits = model(X_t[idx].to(device))
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float32)
            pred = prob.argmax(axis=1).astype(int)
        m = compute_metrics(y[idx], pred)
        return m, prob, pred

    best_val = -1.0
    best_state = None
    no_imp = 0
    t0 = time.time()

    train_idx_np = np.array(train_idx, dtype=np.int64)
    for ep in range(1, args.epochs + 1):
        model.train()
        # mini-batch
        perm = np.random.permutation(train_idx_np)
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            xb = X_t[b].to(device)
            yb = torch.from_numpy(y[b]).long().to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=w_t)
            loss.backward()
            opt.step()

        val_m, _, _ = eval_split(val_idx)
        if val_m["macro_f1"] > best_val + 1e-4:
            best_val = val_m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if ep == 1 or ep % 10 == 0:
            print(f"Epoch {ep:3d} | val_macro_f1={val_m['macro_f1']:.4f} | best={best_val:.4f} | no_improve={no_imp}")

        if no_imp >= args.patience:
            print(f"Early stopping at epoch {ep} (patience={args.patience}).")
            break

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    test_m, test_prob, test_pred = eval_split(test_idx)
    # also store full probs for all nodes (for calibration curves you can store only test; here store all for convenience)
    model.eval()
    with torch.no_grad():
        full_prob = torch.softmax(model(X_t.to(device)), dim=1).detach().cpu().numpy().astype(np.float32)
        full_pred = full_prob.argmax(axis=1).astype(int)

    model_name = "resmlp_torch"
    run_id = f"knv_k{args.k}_{model_name}_seed{args.seed}"

    row = {
        "run_id": run_id,
        "feature_type": "knv",
        "k": int(args.k),
        "model": model_name,
        "graph_type": "none",
        "graph_param": "-",
        "split_id": "split_v1",
        "seed": int(args.seed),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        **test_m,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cmdline": " ".join(sys.argv),
        "base_dir": args.base_dir,
        "work_dir": args.work_dir,
        "normalize": bool(args.normalize),
        "hidden_dim": int(args.hidden_dim),
        "num_blocks": int(args.num_blocks),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "train_time_sec": float(train_time),
    }
    append_csv(results_csv, row)
    append_per_class(per_class_csv, run_id, "knv", int(args.k), model_name, int(args.seed), id2label, y[test_idx], test_pred)

    np.savez_compressed(os.path.join(pred_dir, f"{run_id}.npz"),
                        global_idx=np.arange(len(y)),
                        y_true=y,
                        y_pred=full_pred,
                        y_prob=full_prob)

    print(f"[DONE] {run_id} | test_macro_f1={test_m['macro_f1']:.4f} | test_acc={test_m['accuracy']:.4f}")

if __name__ == "__main__":
    main()
