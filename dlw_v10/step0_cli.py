# -*- coding: utf-8 -*-
# step0_cli
#
# 变更点：
# - 新增模型侧参数化：--residual/--no-residual
# - 新增 loss 参数化：--loss_type {ce,focal} --label_smoothing --focal_gamma --class_weighting {inv_freq,none}
# - 其余逻辑不变（feature/graph/cache/reporting）
#
# 本次最小新增：
# - 接收 run_training 返回的 y_prob_all，并传给 save_experiment_outputs（用于 predictions npz）

import os
import os, json, shutil
import torch
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import random
import sys
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from step1_dataio import load_metadata_and_split
from step2_features_knv import compute_knv_features, compute_knv_bank, parse_k_list, make_natural_weights
from step3_features_k2v import train_word2vec_on_train, embed_k2v
from step4_preprocess_scaler import standardize_train_only
from step5_graph_subgraph_knn import build_subgraphs, load_subgraphs, attach_masks
from step6_models import build_model
from step7_trainer import run_training
from step8_reporting import save_experiment_outputs

from metrics_utils import compute_graph_diagnostics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class KValue(str):
    def __new__(cls, s: str, k_int: int):
        obj = str.__new__(cls, s)
        obj._k_int = int(k_int)
        return obj

    def __int__(self):
        return self._k_int


def _klist_tag(k_list: List[int]) -> str:
    return "-".join(str(x) for x in k_list)


def _safe_tag(x) -> str:
    s = str(x)
    return s.replace(".", "p")


def _graph_suffix_from_args(args) -> str:
    gm = getattr(args, "graph_method", "plain") or "plain"
    gm = gm.lower()
    if gm == "plain":
        return ""

    und = "ud1" if getattr(args, "graph_undirected", True) else "ud0"

    if gm == "mutual":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = "auto" if sigma <= 0 else f"{sigma:g}"
        return f"__gm_mutual_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm == "mutual_fallback":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = "auto" if sigma <= 0 else f"{sigma:g}"
        fbk = int(getattr(args, "fallback_k", 1))
        fbs = float(getattr(args, "fallback_scale", 0.1))
        fbs_tag = f"{fbs:g}"
        return f"__gm_mutfb_fk{fbk}_fs{_safe_tag(fbs_tag)}_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm == "weighted":
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = "auto" if sigma <= 0 else f"{sigma:g}"
        return f"__gm_weighted_{wf}_sig{_safe_tag(sigma_tag)}_{und}"

    if gm in ("perclass_hybrid", "perclass", "hybrid"):
        wf = (getattr(args, "weight_fn", "exp") or "exp").lower()
        sigma = float(getattr(args, "sigma", 0.0) or 0.0)
        sigma_tag = "auto" if sigma <= 0 else f"{sigma:g}"
        kin = int(getattr(args, "k_intra", 15))
        kex = int(getattr(args, "k_inter", 1))

        sin = float(getattr(args, "sigma_intra", 0.0) or 0.0)
        sie = float(getattr(args, "sigma_inter", 0.0) or 0.0)
        sin_tag = "base" if sin <= 0 else f"{sin:g}"
        sie_tag = "base" if sie <= 0 else f"{sie:g}"

        sc = getattr(args, "inter_weight_scale", 1.0)
        try:
            sc = float(sc)
        except Exception:
            sc = 1.0
        sc_tag = f"{sc:g}"

        return (
            f"__gm_pch_kin{kin}_kex{kex}_{wf}_sig{_safe_tag(sigma_tag)}"
            f"_sin{_safe_tag(sin_tag)}_sie{_safe_tag(sie_tag)}_sc{_safe_tag(sc_tag)}_{und}"
        )

    return f"__gm_{gm}_{und}"


def main(args):
    set_seed(args.seed)

    df, train_idx, val_idx, test_idx, label2id, id2label = load_metadata_and_split(
        args.base_dir, label_col=args.label_col
    )
    labels = df["label"].to_numpy()
    num_classes = len(label2id)

    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)

    results_dir = os.path.join(work_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_csv = os.path.join(results_dir, "all_results.csv")
    per_class_csv = os.path.join(results_dir, "per_class_metrics.csv")
    cm_png_dir = os.path.join(results_dir, "confusion_matrices_png")
    cm_npy_dir = os.path.join(results_dir, "confusion_matrices_npy")

    use_multi = (args.k_mode == "multi") or (args.metric.lower() == "natural")
    graph_suffix = _graph_suffix_from_args(args)

    if not use_multi:
        feat_dir = os.path.join(work_dir, "features", args.feature, f"k{args.k}")
        os.makedirs(feat_dir, exist_ok=True)
        feat_path = os.path.join(feat_dir, f"X_{args.feature}_k{args.k}.npy")
        scaler_path = os.path.join(feat_dir, "scaler_train_only.json")

        graph_dir = os.path.join(
            work_dir, "graphs",
            args.feature, f"k{args.k}",
            f"knn{args.knn_k}_max{args.max_nodes}_local{args.local_chunk_size}_gpc{args.global_per_class}{graph_suffix}"
        )

        print(f"\n[1/4] Feature: {args.feature}, k={args.k}")
        if args.feature == "knv":
            X = compute_knv_features(
                df,
                k=args.k,
                seq_col=args.seq_col,
                cache_path=feat_path,
                force_rebuild=args.rebuild_features,
                n_jobs=args.knv_workers,
                batch_size=args.knv_batch_size,
            )
        elif args.feature == "k2v":
            w2v_path = os.path.join(feat_dir, f"word2vec_k{args.k}_dim{args.k2v_dim}.model")
            model = train_word2vec_on_train(
                df,
                train_idx,
                args.k,
                w2v_path,
                vector_size=args.k2v_dim,
                window=args.k2v_window,
                min_count=args.k2v_min_count,
                sg=args.k2v_sg,
                max_kmers_per_seq_train=args.k2v_max_kmers_train,
                workers=min(args.k2v_workers, (os.cpu_count() or 8)),
            )
            X = embed_k2v(
                df,
                model,
                args.k,
                cache_path=feat_path,
                max_kmers_per_seq_embed=args.k2v_max_kmers_embed,
            )
        else:
            raise ValueError("feature must be knv or k2v")

        if args.normalize:
            X = standardize_train_only(X, train_idx, scaler_path, args.rebuild_features)

        print(f"\n[2/4] Subgraphs: {graph_dir}")
        build_subgraphs(
            df,
            X,
            labels,
            train_idx,
            val_idx,
            test_idx,
            out_dir=graph_dir,
            max_nodes=args.max_nodes,
            local_chunk_size=args.local_chunk_size,
            global_per_class=args.global_per_class,
            knn_k=args.knn_k,
            metric=args.metric,
            shuffle_all=True,
            seed=args.seed,
            rebuild_graph=args.rebuild_graph,
            graph_method=args.graph_method,
            graph_undirected=args.graph_undirected,
            sigma=args.sigma,
            weight_fn=args.weight_fn,
            k_intra=args.k_intra,
            k_inter=args.k_inter,
            sigma_intra=args.sigma_intra,
            sigma_inter=args.sigma_inter,
            inter_weight_scale=args.inter_weight_scale,
            fallback_k=args.fallback_k,
            fallback_scale=args.fallback_scale,
        )

    else:
        if args.feature != "knv":
            raise ValueError("multi-k/natural mode only supports --feature knv (per your constraint).")

        k_list = parse_k_list(args.k_list)
        if not k_list:
            raise ValueError("k_list is empty; please pass --k_list like '3,4,5,6'.")

        node_feat_k = args.node_feat_k if args.node_feat_k > 0 else max(k_list)
        if node_feat_k not in k_list:
            raise ValueError(f"--node_feat_k={node_feat_k} must be in --k_list={k_list} to keep cache logic simple.")

        k_list_str = ",".join(str(x) for x in k_list)
        k_tag = _klist_tag(k_list)
        args.k = KValue(k_list_str, node_feat_k)

        base_feat_root = os.path.join(work_dir, "features", "knv")
        print(f"\n[1/4] Feature: knv (multi), k_list={k_list_str}, node_feat_k={node_feat_k}, metric=natural")

        X_by_k = compute_knv_bank(
            df=df,
            k_list=k_list,
            seq_col=args.seq_col,
            base_feat_root=base_feat_root,
            force_rebuild=args.rebuild_features,
            n_jobs=args.knv_workers,
            batch_size=args.knv_batch_size,
        )

        X = X_by_k[node_feat_k]

        node_feat_dir = os.path.join(base_feat_root, f"k{node_feat_k}")
        os.makedirs(node_feat_dir, exist_ok=True)
        scaler_path = os.path.join(node_feat_dir, "scaler_train_only.json")
        if args.normalize:
            X = standardize_train_only(X, train_idx, scaler_path, args.rebuild_features)

        nat_weights = make_natural_weights(
            k_list=k_list,
            scheme=args.nat_weight_scheme,
            weights_str=args.nat_weights,
        )

        graph_dir = os.path.join(
            work_dir,
            "graphs",
            "knv",
            f"klist{k_tag}",
            f"knn{args.knn_k}_max{args.max_nodes}_local{args.local_chunk_size}_gpc{args.global_per_class}"
            f"_metric{args.metric}_w{args.nat_weight_scheme if not args.nat_weights else 'custom'}{graph_suffix}"
        )

        print(f"\n[2/4] Subgraphs: {graph_dir}")
        build_subgraphs(
            df,
            X,
            labels,
            train_idx,
            val_idx,
            test_idx,
            out_dir=graph_dir,
            max_nodes=args.max_nodes,
            local_chunk_size=args.local_chunk_size,
            global_per_class=args.global_per_class,
            knn_k=args.knn_k,
            metric=args.metric,
            shuffle_all=True,
            seed=args.seed,
            rebuild_graph=args.rebuild_graph,
            X_by_k=X_by_k,
            k_list=k_list,
            nat_weights=nat_weights,
            node_feat_k=node_feat_k,
            graph_method=args.graph_method,
            graph_undirected=args.graph_undirected,
            sigma=args.sigma,
            weight_fn=args.weight_fn,
            k_intra=args.k_intra,
            k_inter=args.k_inter,
            sigma_intra=args.sigma_intra,
            sigma_inter=args.sigma_inter,
            inter_weight_scale=args.inter_weight_scale,
            fallback_k=args.fallback_k,
            fallback_scale=args.fallback_scale,
        )

    graphs = load_subgraphs(graph_dir)
    attach_masks(graphs, train_idx, val_idx, test_idx)
    print(f"  - loaded {len(graphs)} subgraphs")

    diag = compute_graph_diagnostics(graphs)
    diag["diag_n_nodes_total"] = int(len(df))

    print("\n[3/4] Train/Eval")
    in_dim = graphs[0].x.size(1)
    model = build_model(args.model, in_dim=in_dim, num_classes=num_classes, args=args)

    global_idx, y_true_all, y_pred_all, y_prob_all, m_train, m_val, m_test, test_metrics = run_training(
        args=args,
        model=model,
        graphs=graphs,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        num_classes=num_classes,
    )
    
    # feat_dir / scaler_path 训练里已经有：feat_dir = work_dir/features/knv/k6
    # scaler_path = feat_dir/scaler_train_only.json
    bundle_dir = os.path.join(args.work_dir, "infer_bundle", f"{args.model}_knv_k{args.k}_norm{int(args.normalize)}")
    export_infer_bundle(args, model, id2label, feat_dir=feat_dir, scaler_path=scaler_path, out_dir=bundle_dir)

    

    print("\n[4/4] Reporting")
    save_experiment_outputs(
        args=args,
        results_dir=results_dir,
        results_csv=results_csv,
        per_class_csv=per_class_csv,
        cm_png_dir=cm_png_dir,
        cm_npy_dir=cm_npy_dir,
        global_idx=global_idx,
        y_true_all=y_true_all,
        y_pred_all=y_pred_all,
        y_prob_all=y_prob_all,
        m_train=m_train,
        m_val=m_val,
        m_test=m_test,
        test_metrics=test_metrics,
        id2label=id2label,
        graph_dir=graph_dir,
        diag=diag,
        cmdline=" ".join(sys.argv),
        run_tag="",
    )



def export_infer_bundle(args, model, id2label, feat_dir, scaler_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1) model weights
    torch.save(model.state_dict(), os.path.join(out_dir, "model_state.pt"))

    # 2) id2label
    # 注意：json 会把 int key 变成 str，这没问题，推理端按 str 取即可
    with open(os.path.join(out_dir, "id2label.json"), "w", encoding="utf-8") as f:
        json.dump(id2label, f, ensure_ascii=False, indent=2)

    # 3) scaler
    shutil.copy2(scaler_path, os.path.join(out_dir, "scaler_train_only.json"))

    # 4) infer config
    infer_cfg = {
        "model": args.model,                 # enh_gat
        "feature": args.feature,             # knv
        "k": int(args.k),                    # 6
        "normalize": bool(args.normalize),   # True
        "hidden_dim": int(args.hidden_dim),
        "num_layers": int(args.num_layers),
        "heads": int(args.heads),
        "dropout": float(args.dropout),
        "residual": args.residual,           # None/True/False（按训练时实际）
        "feat_dir": str(feat_dir),
    }
    with open(os.path.join(out_dir, "infer_config.json"), "w", encoding="utf-8") as f:
        json.dump(infer_cfg, f, ensure_ascii=False, indent=2)

    # 5) 记录版本（强烈建议，避免两端版本不匹配）
    try:
        import torch_geometric
        versions = {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__}
    except Exception:
        versions = {"torch": torch.__version__, "torch_geometric": None}
    with open(os.path.join(out_dir, "versions.json"), "w", encoding="utf-8") as f:
        json.dump(versions, f, ensure_ascii=False, indent=2)

    print(f"[INFER_BUNDLE] exported to: {out_dir}")



def build_parser():
    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument("--base_dir", type=str, default="/root/autodl-tmp/data/202601xinguan_time_perlineage300_ATCGXN/v__QClen29000-30000_hostH_ambKeep__LINlin300-100000__SPLtime80-10-10__s42__hee9cdc3f")
    parser.add_argument("--work_dir", type=str, default="/root/autodl-tmp/data/202601xinguan_time_perlineage300_SAFE_PH")

    parser.add_argument("--feature", type=str, choices=["knv", "k2v"], default="knv")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seq_col", type=str, default="Sequence")
    parser.add_argument("--label_col", type=str, default="Lineage")

    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--log_interval", type=int, default=10)

    # graph/subgraph
    parser.add_argument("--max_nodes", type=int, default=2800)
    parser.add_argument("--local_chunk_size", type=int, default=2500)
    parser.add_argument("--global_per_class", type=int, default=20)
    parser.add_argument("--knn_k", type=int, default=15)
    parser.add_argument("--metric", type=str, default="euclidean")  # 允许 natural
    parser.add_argument("--rebuild_features", action="store_true")
    parser.add_argument("--rebuild_graph", action="store_true")

    parser.add_argument(
        "--graph_method",
        type=str,
        default="plain",
        choices=["plain", "mutual", "weighted", "perclass_hybrid", "mutual_fallback"],
        help="graph construction method. default=plain (backward compatible).",
    )
    parser.add_argument("--sigma", type=float, default=0.0,
                        help="for weighted/mutual/perclass_hybrid: sigma for weight_fn. <=0 means auto (median dist).")
    parser.add_argument("--weight_fn", type=str, default="exp", choices=["exp", "inv"],
                        help="edge weight function for weighted/mutual/perclass_hybrid.")
    parser.add_argument("--fallback_k", type=int, default=1,
                        help="mutual_fallback: add fallback_k weak edge(s) for each isolate node (default=1).")
    parser.add_argument("--fallback_scale", type=float, default=0.1,
                        help="mutual_fallback: multiply fallback edge weights by this factor (default=0.1).")
    parser.add_argument("--k_intra", type=int, default=15,
                        help="for perclass_hybrid: intra-class knn k.")
    parser.add_argument("--k_inter", type=int, default=1,
                        help="for perclass_hybrid: inter-class knn k (small to keep graph connected).")
    parser.add_argument("--sigma_intra", type=float, default=0.0,
                        help="perclass_hybrid: sigma for intra edges (<=0 uses --sigma).")
    parser.add_argument("--sigma_inter", type=float, default=0.0,
                        help="perclass_hybrid: sigma for inter edges (<=0 uses --sigma).")
    parser.add_argument("--inter_weight_scale", type=float, default=1.0,
                        help="perclass_hybrid: multiply inter-edge weights by this factor (0~1 typical).")
    parser.add_argument("--graph_undirected", action=argparse.BooleanOptionalAction, default=True,
                        help="whether to symmetrize edges. default=True (matches current behavior).")

    # model
    parser.add_argument("--model", type=str, default="enh_gat", choices=["gcn", "gat", "enh_gcn", "enh_gat"])
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)

    # ---- NEW: residual explicit override ----
    # None => follow legacy rule (enh_* True, others False)
    parser.add_argument("--residual", action=argparse.BooleanOptionalAction, default=None,
                        help="explicit residual override. If omitted, enh_* uses residual=True and others False.")

    # train
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")

    # ---- NEW: loss parameterization ----
    parser.add_argument("--loss_type", type=str, default="ce", choices=["ce", "focal"],
                        help="loss type: ce (cross entropy) or focal.")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="label smoothing for CE/focal (if torch supports). default=0.")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="gamma for focal loss. default=2.")
    parser.add_argument("--class_weighting", type=str, default="inv_freq", choices=["inv_freq", "none"],
                        help="use inverse-frequency class weights or not. default=inv_freq.")

    # knv
    parser.add_argument("--knv_workers", type=int, default=16)
    parser.add_argument("--knv_batch_size", type=int, default=64)

    # k2v
    parser.add_argument("--k2v_dim", type=int, default=100)
    parser.add_argument("--k2v_window", type=int, default=5)
    parser.add_argument("--k2v_min_count", type=int, default=1)
    parser.add_argument("--k2v_sg", type=int, default=1)
    parser.add_argument("--k2v_workers", type=int, default=16)
    parser.add_argument("--k2v_max_kmers_train", type=int, default=2000)
    parser.add_argument("--k2v_max_kmers_embed", type=int, default=5000)

    # multi-k / natural metric
    parser.add_argument("--k_mode", type=str, choices=["single", "multi"], default="single",
                        help="single: use --k; multi: use --k_list (currently intended for metric=natural).")
    parser.add_argument("--k_list", type=str, default="1,2,3,4,5,6",
                        help="comma-separated k list, e.g., '1,2,3,4,5,6' or '3,4,5'.")
    parser.add_argument("--node_feat_k", type=int, default=0,
                        help="node input feature k when using k_list; default=max(k_list). Must be in k_list.")
    parser.add_argument("--nat_weight_scheme", type=str, default="pow2", choices=["pow2"],
                        help="natural metric weights. pow2 follows: w1=1, wk=1/2^k for k>1.")
    parser.add_argument("--nat_weights", type=str, default="",
                        help="optional custom weights for k_list, e.g. '0.125,0.0625,0.03125,0.015625'")

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(args)
