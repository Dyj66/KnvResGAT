#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, time, glob, argparse

def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def set_thread_env(blas_threads: int):
    # 避免 n_jobs 并行 + BLAS 再并行造成“线程套线程”
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ]:
        os.environ[k] = str(blas_threads)
    # 有些环境下可略微稳定线程调度
    os.environ.setdefault("OMP_PROC_BIND", "true")
    os.environ.setdefault("OMP_PLACES", "cores")

def find_knv_feature_file(work_dir: str, k: int) -> str:
    cand = [
        os.path.join(work_dir, "features", "knv", f"k{k}", f"X_knv_k{k}.npy"),
        os.path.join(work_dir, "features", "knv", f"k{k}", f"X_knv_k{k}.npz"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    d = os.path.join(work_dir, "features", "knv", f"k{k}")
    if os.path.isdir(d):
        hits = sorted(glob.glob(os.path.join(d, "X*.npy")) + glob.glob(os.path.join(d, "X*.npz")))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Cannot find KNV feature file under {work_dir}/features/knv/k{k}/")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", action="store_true")

    # 并行相关
    ap.add_argument("--threads", type=int, default=15, help="SGDClassifier n_jobs (multiclass OvR parallelism)")
    ap.add_argument("--blas_threads", type=int, default=1, help="BLAS/OpenMP threads (suggest 1 when n_jobs>1)")

    # 训练相关
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--eval_interval", type=int, default=1)

    # 训练模式：fit（推荐） / partial（保留旧实现）
    ap.add_argument("--mode", choices=["fit", "partial"], default="fit")
    ap.add_argument("--batch_size", type=int, default=4096, help="only used in mode=partial")

    args = ap.parse_args()

    # 关键：尽量在导入 numpy/sklearn 前设置线程环境
    set_thread_env(args.blas_threads)

    import numpy as np
    import pandas as pd

    from data_utils import load_metadata_and_split
    from sklearn.preprocessing import MaxAbsScaler
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        precision_recall_fscore_support, confusion_matrix
    )

    def ensure_dir(p: str):
        os.makedirs(p, exist_ok=True)

    def append_row_csv(path: str, row: dict, columns: list[str]):
        import csv
        ensure_dir(os.path.dirname(path))
        if not os.path.exists(path):
            pd.DataFrame([row], columns=columns).to_csv(path, index=False)
            return
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
        aligned = {col: row.get(col, "") for col in header}
        pd.DataFrame([aligned], columns=header).to_csv(path, mode="a", header=False, index=False)

    def load_X(path: str):
        if path.endswith(".npy"):
            return np.load(path, mmap_mode=None)
        if path.endswith(".npz"):
            import scipy.sparse as sp
            return sp.load_npz(path)
        raise ValueError(f"Unknown feature file: {path}")

    np.random.seed(args.seed)

    # paths
    res_dir = os.path.join(args.work_dir, "results")
    all_csv = os.path.join(res_dir, "all_results.csv")
    per_class_csv = os.path.join(res_dir, "per_class_metrics.csv")
    cm_dir = os.path.join(res_dir, "confusion_matrices_png")
    pred_dir = os.path.join(res_dir, "predictions")
    ensure_dir(cm_dir); ensure_dir(pred_dir)

    run_id = f"knv_k{args.k}_linsvm_seed{args.seed}"

    print(f"[{ts()}] RUN {run_id} (SGD hinge) mode={args.mode} n_jobs={args.threads} blas_threads={args.blas_threads}", flush=True)

    # load metadata + split + label mapping
    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(
        args.base_dir,
        meta_name="AllNuclMetadata_dedup.csv",
        split_name="split_indices.npz",
        label_col="Lineage",
    )
    classes_names = [id2label[i] for i in sorted(id2label.keys())]
    y = df["label"].to_numpy(dtype=np.int32)

    # load X
    feat_path = find_knv_feature_file(args.work_dir, args.k)
    print(f"[{ts()}] Load X from: {feat_path}", flush=True)
    X = load_X(feat_path)
    print(f"[{ts()}] X loaded. type={type(X)} dtype={getattr(X, 'dtype', None)}", flush=True)

    # cast to float32 + contiguous (dense 情况下更快)
    try:
        if hasattr(X, "dtype") and X.dtype != np.float32:
            X = X.astype(np.float32, copy=False)
    except Exception:
        pass

    Xtr = X[train_idx]
    Xva = X[val_idx]
    Xte = X[test_idx]
    ytr = y[train_idx]
    yva = y[val_idx]
    yte = y[test_idx]

    if isinstance(Xtr, np.ndarray):
        Xtr = np.ascontiguousarray(Xtr, dtype=np.float32)
        Xva = np.ascontiguousarray(Xva, dtype=np.float32)
        Xte = np.ascontiguousarray(Xte, dtype=np.float32)

    # normalize
    if args.normalize:
        print(f"[{ts()}] Normalize: MaxAbsScaler(train-only)", flush=True)
        scaler = MaxAbsScaler(copy=False)
        Xtr = scaler.fit_transform(Xtr)
        Xva = scaler.transform(Xva)
        Xte = scaler.transform(Xte)

    # model: 关键点 n_jobs=threads
    # max_iter=1 + warm_start=True：我们外部控制 epoch（每次 fit 相当于 1 个 epoch）
    clf = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=args.alpha,
        random_state=args.seed,
        learning_rate="optimal",
        fit_intercept=True,
        average=True,
        shuffle=True,
        n_jobs=args.threads,
        max_iter=1,
        tol=None,
        warm_start=True,
        verbose=0,
    )

    best_f1 = -1.0
    best_state = None
    no_improve = 0
    start = time.time()

    print(f"[{ts()}] Train SGD: epochs={args.epochs}, patience={args.patience}, alpha={args.alpha}, eval_interval={args.eval_interval}", flush=True)

    # training loop
    n = len(train_idx)
    order = np.arange(n, dtype=np.int64)

    for ep in range(1, args.epochs + 1):
        if args.mode == "fit":
            # sklearn 内部循环通常比 Python 手写 minibatch 更省开销
            clf.fit(Xtr, ytr)
        else:
            np.random.shuffle(order)
            for s in range(0, n, args.batch_size):
                b = order[s:s + args.batch_size]
                Xb = Xtr[b]
                yb = ytr[b]
                if ep == 1 and s == 0:
                    clf.partial_fit(Xb, yb, classes=np.unique(ytr))
                else:
                    clf.partial_fit(Xb, yb)

        if (ep % args.eval_interval) == 0:
            pva = clf.predict(Xva)
            va_f1 = f1_score(yva, pva, average="macro")
            if va_f1 > best_f1 + 1e-6:
                best_f1 = va_f1
                best_state = (clf.coef_.copy(), clf.intercept_.copy())
                no_improve = 0
            else:
                no_improve += 1

            elapsed = time.time() - start
            print(
                f"[{ts()}] Epoch {ep:03d}/{args.epochs}  val_macro_f1={va_f1:.6f}  "
                f"best={best_f1:.6f}  no_improve={no_improve}/{args.patience}  elapsed={elapsed/60:.1f}min",
                flush=True
            )

            if no_improve >= args.patience:
                print(f"[{ts()}] Early stop at epoch {ep} (patience={args.patience})", flush=True)
                break

    if best_state is not None:
        clf.coef_, clf.intercept_ = best_state

    # test
    pte = clf.predict(Xte)

    metrics = {
        "accuracy": float(accuracy_score(yte, pte)),
        "macro_precision": float(precision_score(yte, pte, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(yte, pte, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(yte, pte, average="macro")),
        "micro_f1": float(f1_score(yte, pte, average="micro")),
        "weighted_f1": float(f1_score(yte, pte, average="weighted")),
        "avg_type": "macro",
    }
    print(f"[{ts()}] Final test metrics: {metrics}", flush=True)

    row = {
        "run_id": run_id,
        "feature_type": "knv",
        "k": args.k,
        "model": "linsvm",
        "graph_type": "none",
        "graph_param": f"impl=sgd;mode={args.mode};alpha={args.alpha};epochs={args.epochs};patience={args.patience};n_jobs={args.threads};blas_threads={args.blas_threads}",
        "split_id": "split_v1",
        "seed": args.seed,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        **metrics
    }
    cols = [
        "run_id","feature_type","k","model","graph_type","graph_param","split_id","seed",
        "n_train","n_val","n_test",
        "accuracy","macro_precision","macro_recall","macro_f1","micro_f1","weighted_f1","avg_type"
    ]
    append_row_csv(os.path.join(res_dir, "all_results.csv"), row, cols)

    # per-class
    pr, rc, f1, sup = precision_recall_fscore_support(yte, pte, zero_division=0)
    pc_rows = []
    for i, cname in enumerate(classes_names):
        pc_rows.append({
            "run_id": run_id,
            "feature_type": "knv",
            "k": args.k,
            "model": "linsvm",
            "class": cname,
            "precision": float(pr[i]) if i < len(pr) else float("nan"),
            "recall": float(rc[i]) if i < len(rc) else float("nan"),
            "f1": float(f1[i]) if i < len(f1) else float("nan"),
            "support": int(sup[i]) if i < len(sup) else 0,
        })
    pc_cols = ["run_id","feature_type","k","model","class","precision","recall","f1","support"]
    per_class_csv = os.path.join(res_dir, "per_class_metrics.csv")
    if os.path.exists(per_class_csv):
        df0 = pd.read_csv(per_class_csv)
        df1 = pd.DataFrame(pc_rows)
        pd.concat([df0, df1], ignore_index=True).to_csv(per_class_csv, index=False)
    else:
        pd.DataFrame(pc_rows, columns=pc_cols).to_csv(per_class_csv, index=False)

    # predictions
    pred_path = os.path.join(pred_dir, f"{run_id}_test_preds.csv")
    pd.DataFrame({"idx": test_idx, "y_true": yte, "y_pred": pte}).to_csv(pred_path, index=False)

    # confusion matrix png
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = confusion_matrix(yte, pte)
        plt.figure(figsize=(8, 8))
        plt.imshow(cm, interpolation="nearest")
        plt.title(run_id)
        plt.xlabel("pred")
        plt.ylabel("true")
        plt.tight_layout()
        out_png = os.path.join(cm_dir, f"{run_id}.png")
        plt.savefig(out_png, dpi=150)
        plt.close()
    except Exception as e:
        print(f"[{ts()}] WARN: failed to save confusion matrix png: {e}", flush=True)

    print(f"[{ts()}] Saved: {all_csv}, {per_class_csv}, {pred_path}", flush=True)

if __name__ == "__main__":
    main()
