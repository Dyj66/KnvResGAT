# baseline_mlp_sklearn.py
import os, sys, argparse, time
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix
)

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
        # union columns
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True)
    ap.add_argument("--work_dir", type=str, required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=str, default="512,256")
    ap.add_argument("--alpha", type=float, default=1e-4)
    ap.add_argument("--max_iter", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(args.base_dir, label_col="Lineage")
    labels = df["label"].to_numpy().astype(int)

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

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    model_name = "mlp_sklearn"
    run_id = f"knv_k{args.k}_{model_name}_seed{args.seed}"

    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=args.alpha,
        learning_rate_init=args.lr,
        max_iter=args.max_iter,
        random_state=args.seed,
        early_stopping=True,          # 内置 early stopping（fast）
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=False
    )
    t0 = time.time()
    clf.fit(X[train_idx], labels[train_idx])
    train_time = time.time() - t0

    # proba + pred
    y_prob = clf.predict_proba(X)
    y_pred = y_prob.argmax(axis=1).astype(int)

    m = compute_metrics(labels[test_idx], y_pred[test_idx])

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
        **m,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cmdline": " ".join(sys.argv),
        "base_dir": args.base_dir,
        "work_dir": args.work_dir,
        "normalize": bool(args.normalize),
        "train_time_sec": float(train_time),
    }
    append_csv(results_csv, row)
    append_per_class(per_class_csv, run_id, "knv", int(args.k), model_name, int(args.seed), id2label, labels[test_idx], y_pred[test_idx])

    np.savez_compressed(os.path.join(pred_dir, f"{run_id}.npz"),
                        global_idx=np.arange(len(labels)),
                        y_true=labels,
                        y_pred=y_pred,
                        y_prob=y_prob.astype(np.float32))

    print(f"[DONE] {run_id} | test_macro_f1={m['macro_f1']:.4f} | test_acc={m['accuracy']:.4f}")

if __name__ == "__main__":
    main()

