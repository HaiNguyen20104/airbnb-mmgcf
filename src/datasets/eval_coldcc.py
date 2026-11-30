# -*- coding: utf-8 -*-
"""Đánh giá bước 7 (hồ sơ p_u + kênh nội dung cho item lạnh) trên checkpoint mmgcf.

Kênh cold-start là **inference-time**: không tham gia train, không thêm tham số.
Vì vậy ta không cần train lại — nạp `results/datasets/<ds>/mmgcf/best_model.pt`
vào một MMGCF cấu hình `coldcc` (content fallback + gamma*cos), chấm điểm lại
test, rồi ghi đè `coldcc/metrics.json` với ghi chú rõ nguồn checkpoint.

    python src/datasets/eval_coldcc.py --dataset microlens --gamma 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from configs.config import config_to_dict, resolve_device, save_json  # noqa: E402
from evaluation.evaluator import evaluate_ranking, stratified_metrics  # noqa: E402
from model.mmgcf import MMGCF, load_modality_features  # noqa: E402
from run_dataset import load_dataset, make_config  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_ROOT = BASE_DIR / "results" / "datasets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["microlens", "tiktok", "amazon_video_games"])
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--cos-eval", action="store_true",
                    help="chuẩn hoá user/item trước khi dot để γ·cos cùng thang "
                         "với điểm gốc (bắt buộc khi base score có norm lớn)")
    ap.add_argument("--fusion", choices=["add", "z"], default="add",
                    help="add = score + γcos; z = z-score hoá cột cold, giữ nguyên warm")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = load_dataset(args.dataset)
    meta = ds["meta"]
    ds_dir = RESULT_ROOT / args.dataset
    base_dir = ds_dir / "mmgcf"
    base_metrics_path = base_dir / "metrics.json"
    if not base_metrics_path.exists():
        raise SystemExit(f"Chưa có {base_metrics_path}; chạy run mmgcf trước.")
    base_metrics = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    ckpt_path = base_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"Chưa có {ckpt_path}.")

    # Cấu hình coldcc (kiến trúc y hệt mmgcf, chỉ bật kênh inference-time)
    args_run = argparse.Namespace(
        seed=args.seed, epochs=0, eval_every=1, patience=1, batch_size=1024,
        learning_rate=1e-3, lambda_contrast=0.01, modalities="", no_demand=False,
        cold_gamma=args.gamma,
    )
    cfg = make_config(ds, "coldcc", args_run)
    cfg.run_name = f"{args.dataset}_coldcc"
    cfg.cold_gamma = args.gamma
    cfg.cold_content_fallback = True
    cfg.cold_cos_eval = bool(args.cos_eval)
    cfg.cold_channel_fusion = args.fusion

    feats = load_modality_features(cfg, ds["num_items"], features_dir=ds["root"] / "features")
    model = MMGCF(cfg, ds["num_users"], ds["num_items"], ds["norm_adj"], feats,
                  item_degrees=ds["item_degrees"],
                  train_edges=ds["train"][["user_idx", "item_idx"]].to_numpy())
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    device = resolve_device("auto")
    model.to(device)
    t0 = time.time()
    with torch.no_grad():
        user_emb, final_item, _, content_view = model.get_embedding()
    extras = model.cold_channel_extras(content_view)
    test_metrics, detail = evaluate_ranking(
        user_emb, final_item, ds["excl_test"], ds["test"],
        tuple(cfg.top_k), device, return_detail=True, extras=extras,
    )
    strat = stratified_metrics(detail, ds["item_degrees"], ks=(10,))
    cold = strat.get("cold(0)", {})

    def _m(k, name):
        v = test_metrics.get(k, {}).get(name)
        return None if v is None else float(v)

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
        "cold_items_degree0": int((ds["item_degrees"] == 0).sum()),
    }
    payload = {
        "name": cfg.run_name,
        "dataset": args.dataset,
        "run": "coldcc",
        "config": config_to_dict(cfg),
        "dataset_meta": meta,
        "best_epoch": base_metrics["best_epoch"],
        "val": base_metrics["val"],
        "test": test_metrics,
        "stratified_test": strat,
        "summary": summary,
        "wall_time_s": round(time.time() - t0, 1),
        "initialized_from": "mmgcf/best_model.pt",
        "note": (
            "Kênh cold-start thuần inference-time: dùng lại checkpoint mmgcf, "
            "không train lại. item lạnh = degree 0 trong train; "
            f"score {'= cos(u,i) [chuẩn hoá]' if args.cos_eval else ''} "
            f"+ gamma*cos(profile_u, content_i) trên cột item lạnh, gamma="
            f"{args.gamma}, cos_eval={bool(args.cos_eval)}."
        ),
    }
    out_dir = ds_dir / "coldcc"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "metrics.json", payload)
    print(f"[RESULT] {cfg.run_name}: HR@10={summary['hr@10']:.4f} "
          f"NDCG@10={summary['ndcg@10']:.4f} | cold HR@10="
          f"{summary['cold_hr@10']} (n={summary['cold_n_users']}) | "
          f"{payload['wall_time_s']}s")


if __name__ == "__main__":
    main()
