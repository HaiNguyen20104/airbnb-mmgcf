# -*- coding: utf-8 -*-
"""Runner đa dataset cho MMGCF (7 bước pipeline trên layout data/processed/<name>).

Không thay thuật toán: dùng đúng MMGCF + train_model + evaluate_ranking của
pipeline Bangkok, chỉ thay nguồn dữ liệu và cho phép feature dim khác nhau.

Ví dụ:
    python src/run_dataset.py --dataset microlens --runs mmgcf,lightgcn \
        --epochs 50 --eval-every 10 --patience 3 --batch-size 2048
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from configs.config import Config, config_to_dict, resolve_device, save_json  # noqa: E402
from evaluation.evaluator import evaluate_ranking, stratified_metrics  # noqa: E402
from model.mmgcf import MMGCF, load_modality_features  # noqa: E402
from train.train import set_seed, train_model  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = BASE_DIR / "data" / "processed"
RESULT_ROOT = BASE_DIR / "results" / "datasets"


def edges_to_csr(df, num_users, num_items):
    u = df["user_idx"].to_numpy(np.int64)
    i = df["item_idx"].to_numpy(np.int64)
    csr = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)),
                        shape=(num_users, num_items), dtype=np.float32)
    csr.data[:] = 1.0
    csr.eliminate_zeros()
    return csr


def load_dataset(name):
    root = DATA_ROOT / name
    graph = root / "graph"
    meta_path = root / "dataset_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        # Bangkok cũ: chỉ có graph_meta.json; suy ra modality từ file có mặt.
        gm_path = graph / "graph_meta.json"
        if not gm_path.exists():
            raise FileNotFoundError(f"Không thấy {meta_path} hoặc {gm_path}.")
        gm = json.loads(gm_path.read_text(encoding="utf-8"))
        feats_dir = root / "features"
        mods = {m: True for m in ("text", "image", "audio", "video")
                if (feats_dir / f"{m}_features.npy").exists()}
        meta = {
            "num_users": int(gm["num_users"]),
            "num_items": int(gm["num_items"]),
            "modalities": mods,
            "has_review_profile": (feats_dir / "review_profile.npy").exists(),
        }
    train = pd.read_parquet(graph / "train_interactions.parquet")
    val = pd.read_parquet(graph / "val_interactions.parquet")
    test = pd.read_parquet(graph / "test_interactions.parquet")
    norm_adj = torch.load(graph / "norm_adj.pt", weights_only=False)
    if norm_adj.dtype != torch.float32:
        norm_adj = norm_adj.to(torch.float32)

    num_users = int(meta["num_users"])
    num_items = int(meta["num_items"])
    train_csr = edges_to_csr(train, num_users, num_items)
    val_csr = edges_to_csr(val, num_users, num_items)
    excl_test = (train_csr + val_csr).tocsr()
    return {
        "root": root, "meta": meta, "num_users": num_users, "num_items": num_items,
        "train": train, "val": val, "test": test, "norm_adj": norm_adj,
        "excl_val": train_csr, "excl_test": excl_test,
        "item_degrees": np.asarray(train_csr.sum(axis=0)).ravel().astype(np.int64),
    }


def make_config(dataset, run_name, args):
    meta = dataset["meta"]
    cfg = Config()
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.eval_every = args.eval_every
    cfg.patience_evals = args.patience
    cfg.batch_size = args.batch_size
    cfg.learning_rate = args.learning_rate
    cfg.top_k = (5, 10, 20)
    cfg.modalities = tuple(meta["modalities"].keys())
    cfg.fusion_modalities = "attention"
    cfg.use_demand = bool(meta.get("has_review_profile")) and not args.no_demand
    cfg.lambda_contrast = args.lambda_contrast
    cfg.temperature = args.temperature
    cfg.cold_content_channel = False

    if run_name == "lightgcn":
        cfg.multimodal = False
        cfg.lambda_contrast = 0.0
        cfg.use_demand = False
        cfg.fusion_modalities = "mean"
    elif run_name == "vbpr":
        cfg.multimodal = True
        cfg.use_demand = False
        cfg.lambda_contrast = 0.0
        cfg.fusion_modalities = "mean"
    elif run_name == "simgcl":
        cfg.multimodal = False
        cfg.use_demand = False
        cfg.lambda_contrast = 0.0
        cfg.fusion_modalities = "mean"
        cfg.simgcl_noise = args.simgcl_noise if args.simgcl_noise > 0 else 0.2
        cfg.simgcl_loss_weight = args.simgcl_weight
    elif run_name == "mmgcf_nocl":
        cfg.lambda_contrast = 0.0
    elif run_name == "coldcc":
        cfg.cold_content_channel = True
        cfg.cold_gamma = args.cold_gamma
        cfg.cold_channel_fusion = "add"
        cfg.cold_content_fallback = True
    elif run_name == "mmgcf_orig":
        cfg.fusion_modalities = "mean"
        cfg.weighting = "original"
        cfg.freeze_mm = False
        cfg.use_demand = False
        cfg.lambda_contrast = 0.0
    elif run_name not in {"mmgcf", "mmgcf_iddrop", "mmgcf_moddrop",
                          "mmgcf_adaptive", "mmgcf_knn", "mmgcf_hardneg",
                          "mmgcf_struct", "mmgcf_full", "mmgcf_noclean"}:
        raise ValueError(f"run không hỗ trợ: {run_name}")

    # --- Phần D: ghi đè chung, áp dụng cho mọi run ---
    if args.modalities:
        cfg.modalities = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
    if args.structural and "struct" not in cfg.modalities:
        cfg.modalities = tuple(cfg.modalities) + ("struct",)
    if run_name == "mmgcf_struct":
        if "struct" not in cfg.modalities:
            cfg.modalities = tuple(cfg.modalities) + ("struct",)
    if run_name == "mmgcf_iddrop" and args.id_dropout <= 0:
        cfg.id_dropout = 0.2
    if run_name == "mmgcf_moddrop" and args.modality_dropout <= 0:
        cfg.modality_dropout = 0.2
    if run_name == "mmgcf_adaptive":
        cfg.adaptive_beta = True
        cfg.fusion_modalities = "mean"
        cfg.use_demand = False
    if run_name == "mmgcf_knn":
        cfg.knn_graph = True
    if run_name == "mmgcf_hardneg":
        if args.hard_negatives <= 0:
            cfg.hard_negatives = 4
    if run_name == "mmgcf_full":
        cfg.id_dropout = args.id_dropout if args.id_dropout > 0 else 0.1
        cfg.modality_dropout = args.modality_dropout if args.modality_dropout > 0 else 0.1
        cfg.adaptive_beta = True
        cfg.knn_graph = True
        cfg.hard_negatives = args.hard_negatives if args.hard_negatives > 0 else 4

    if args.id_dropout > 0:
        cfg.id_dropout = args.id_dropout
    if args.modality_dropout > 0:
        cfg.modality_dropout = args.modality_dropout
    if args.adaptive_beta:
        cfg.adaptive_beta = True
    if args.knn_graph:
        cfg.knn_graph = True
    cfg.knn_k = args.knn_k
    cfg.knn_alpha = args.knn_alpha
    if args.hard_negatives > 0:
        cfg.hard_negatives = args.hard_negatives
    cfg.structural_features = bool(args.structural) or "struct" in cfg.modalities
    cfg.feature_clean = not args.no_feature_clean
    if args.weighting:
        cfg.weighting = args.weighting
    if args.fusion:
        cfg.fusion_modalities = args.fusion
    return cfg


def run_one(dataset, run_name, args, run_dir):
    root = dataset["root"]
    cfg = make_config(dataset, run_name, args)
    cfg.run_name = f"{args.dataset}_{run_name}{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    log_path = run_dir / "train.log"

    if metrics_path.exists() and not args.force:
        print(f"[SKIP] {metrics_path} đã có (--force để chạy lại)")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")

    log(f"\n=== {cfg.run_name} ===")
    log(f"dataset={args.dataset} users={dataset['num_users']:,} items={dataset['num_items']:,} "
        f"train={len(dataset['train']):,} val={len(dataset['val']):,} test={len(dataset['test']):,}")
    log(f"modalities={cfg.modalities} fusion={cfg.fusion_modalities} "
        f"lambda_c={cfg.lambda_contrast} coldcc={cfg.cold_content_channel}")

    feats = {}
    if cfg.multimodal:
        feats = load_modality_features(cfg, dataset["num_items"],
                                       features_dir=root / "features")
        if not feats:
            log("[WARN] không nạp được modality nào -> LightGCN thuần")
            cfg.multimodal = False

    # Phần D: đồ thị kNN nội dung item-item (cộng vào đồ thị user-item).
    norm_adj = dataset["norm_adj"]
    knn_meta = None
    if cfg.knn_graph and cfg.multimodal and feats:
        from graph.build_knn_item_graph import augment_adj_with_item_graph
        norm_adj, knn_meta = augment_adj_with_item_graph(
            norm_adj, {m: f.numpy() for m, f in feats.items()},
            dataset["num_users"], dataset["num_items"],
            k=cfg.knn_k, alpha=cfg.knn_alpha, min_cos=0.0,
        )
        log(f"[KNN] item-item edges={knn_meta.get('edges')} k={cfg.knn_k} "
            f"alpha={cfg.knn_alpha} nnz={knn_meta.get('nnz')}")

    set_seed(cfg.seed)
    t0 = time.time()
    if run_name == "vbpr":
        from model.vbpr import VBPR
        model = VBPR(cfg, dataset["num_users"], dataset["num_items"], feats)
        log(f"[VBPR] visual modality={model.vis_name}")
    else:
        model = MMGCF(cfg, dataset["num_users"], dataset["num_items"], norm_adj,
                      feats, item_degrees=dataset["item_degrees"],
                      train_edges=dataset["train"][["user_idx", "item_idx"]].to_numpy())
    result = train_model(
        cfg, model,
        dataset["train"][["user_idx", "item_idx"]].to_numpy(),
        {"val_df": dataset["val"], "excl_csr": dataset["excl_val"]},
        log_fn=log,
    )

    device = resolve_device("auto")
    model.load_state_dict(result["best_state"])
    model.eval()
    with torch.no_grad():
        user_emb, final_item, _, content_view = model.get_embedding()
    extras = (model.cold_channel_extras(content_view)
              if getattr(model, "use_cold_channel", False) else None)
    test_metrics, detail = evaluate_ranking(
        user_emb, final_item, dataset["excl_test"], dataset["test"],
        tuple(cfg.top_k), device, return_detail=True, extras=extras,
    )
    strat = stratified_metrics(detail, dataset["item_degrees"], ks=(10,))

    def _m(k, name):
        v = test_metrics.get(k, {}).get(name)
        return None if v is None else float(v)

    cold = strat.get("cold(0)", {})
    n_params = int(sum(p.numel() for p in model.parameters()))

    # Chi phí suy luận: chấm toàn bộ item + top-20 cho tất cả user (median 3 lần).
    infer_ms = None
    try:
        import time as _time
        times = []
        for _ in range(3):
            t_i = _time.perf_counter()
            with torch.no_grad():
                u, it, _, _ = model.get_embedding()
                _ = torch.topk(u @ it.t(), 20, dim=1).indices
            times.append(_time.perf_counter() - t_i)
        infer_ms = round(float(np.median(times)) * 1000.0 / max(len(dataset["test"]), 1), 4)
    except Exception as exc:
        log(f"[WARN] không đo được inference latency: {exc}")

    summary = {
        "hr@10": _m(10, "hr"),
        "ndcg@10": _m(10, "ndcg"),
        "hr@5": _m(5, "hr"),
        "ndcg@5": _m(5, "ndcg"),
        "hr@20": _m(20, "hr"),
        "ndcg@20": _m(20, "ndcg"),
        "cold_hr@10": cold.get("hr@10"),
        "cold_ndcg@10": cold.get("ndcg@10"),
        "cold_n_users": cold.get("n_items"),
        "n_eval_users": test_metrics.get(10, {}).get("n_users"),
        "cold_items_degree0": int((dataset["item_degrees"] == 0).sum()),
        "n_params": n_params,
        "infer_ms_per_user": infer_ms,
    }
    wall = time.time() - t0
    attention = None
    try:
        if hasattr(model, "attention_summary"):
            attention = model.attention_summary()
    except Exception as exc:
        log(f"[WARN] không lấy được attention weights: {exc}")
    payload = {
        "name": cfg.run_name,
        "dataset": args.dataset,
        "run": run_name,
        "config": config_to_dict(cfg),
        "dataset_meta": dataset["meta"],
        "knn_meta": knn_meta,
        "attention_weights": attention,
        "best_epoch": result["best_epoch"],
        "val": result["val_metrics"],
        "test": test_metrics,
        "stratified_test": strat,
        "summary": summary,
        "wall_time_s": round(wall, 1),
    }
    save_json(metrics_path, payload)
    pd.DataFrame(result["history"]).to_csv(run_dir / "history.csv", index=False)
    torch.save(result["best_state"], run_dir / "best_model.pt")

    log(f"[RESULT] {cfg.run_name}: HR@10={summary['hr@10']:.4f} "
        f"NDCG@10={summary['ndcg@10']:.4f} | cold HR@10="
        f"{summary['cold_hr@10']} (n={summary['cold_n_users']}) | {wall:.0f}s")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["bangkok", "microlens", "tiktok", "amazon_video_games"])
    ap.add_argument("--runs", default="mmgcf,lightgcn,coldcc")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--lambda-contrast", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--cold-gamma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modalities", default="", help="ghi đè, vd: text,image")
    ap.add_argument("--tag", default="", help="hậu tố tên run, vd: _textimage")
    ap.add_argument("--no-demand", action="store_true")
    ap.add_argument("--force", action="store_true")
    # --- Phần D ---
    ap.add_argument("--id-dropout", type=float, default=0.0)
    ap.add_argument("--modality-dropout", type=float, default=0.0)
    ap.add_argument("--adaptive-beta", action="store_true")
    ap.add_argument("--knn-graph", action="store_true")
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--knn-alpha", type=float, default=0.1)
    ap.add_argument("--hard-negatives", type=int, default=0)
    ap.add_argument("--simgcl-noise", type=float, default=0.0)
    ap.add_argument("--simgcl-weight", type=float, default=0.5)
    ap.add_argument("--structural", action="store_true")
    ap.add_argument("--no-feature-clean", action="store_true")
    ap.add_argument("--weighting", default="")
    ap.add_argument("--fusion", default="")
    args = ap.parse_args()

    dataset = load_dataset(args.dataset)
    print(f"[DATA] {args.dataset}: users={dataset['num_users']:,} "
          f"items={dataset['num_items']:,} modalities={dataset['meta']['modalities']} "
          f"cold(deg0)={int((dataset['item_degrees'] == 0).sum()):,}")

    results = []
    for run_name in [r.strip() for r in args.runs.split(",") if r.strip()]:
        # Tag phải nằm trong TÊN THƯ MỤC, nếu không các ablation sẽ ghi đè
        # lên run gốc (đã từng xảy ra với TikTok).
        run_dir = RESULT_ROOT / args.dataset / f"{run_name}{args.tag}"
        results.append(run_one(dataset, run_name, args, run_dir))

    out = RESULT_ROOT / args.dataset / "summary.json"
    save_json(out, {
        "dataset": args.dataset,
        "meta": dataset["meta"],
        "runs": {r["run"]: r["summary"] for r in results if r},
    })
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
