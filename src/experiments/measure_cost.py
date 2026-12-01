# -*- coding: utf-8 -*-
"""
measure_cost.py
===============
Đo chi phí mô hình cho báo cáo:
  - số tham số (params),
  - thời gian/epoch (median từ history.csv),
  - wall time,
và thống kê trùng lặp/chiều gần như không đổi của feature.

Chạy:
    python src/experiments/measure_cost.py
    python src/experiments/measure_cost.py --runs results/datasets/tiktok/mmgcf_D_s42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from configs.config import Config  # noqa: E402
from model.mmgcf import MMGCF, load_modality_features  # noqa: E402
from model.vbpr import VBPR  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data" / "processed"

DEFAULT_RUNS = [
    "results/runs/mmgcf_orig",
    "results/runs/mmgcf_attn_infonce",
    "results/runs/mmgcf_coldaug_video",
    "results/runs/lightgcn",
    "results/datasets/microlens/mmgcf",
    "results/datasets/amazon_video_games/mmgcf",
    "results/datasets/tiktok/mmgcf",
    "results/datasets/tiktok/mmgcf_D_s42",
    "results/datasets/tiktok/vbpr_D_s42",
    "results/datasets/tiktok/simgcl_D_s42",
]


def _meta_for(root):
    mp = root / "dataset_meta.json"
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    gm = json.loads((root / "graph" / "graph_meta.json").read_text(encoding="utf-8"))
    return {"num_users": gm["num_users"], "num_items": gm["num_items"]}


def build(run_dir, ds):
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    root = DATA / ds
    meta = _meta_for(root)
    cfg = Config()
    for k, v in m["config"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, tuple(v) if k == "modalities" else v)
    cfg.modalities = tuple(cfg.modalities)
    graph = root / "graph"
    train = pd.read_parquet(graph / "train_interactions.parquet")
    deg = np.zeros(meta["num_items"], dtype=np.int64)
    for i, c in train["item_idx"].value_counts().items():
        deg[int(i)] = int(c)
    feats = {}
    if cfg.multimodal:
        feats = load_modality_features(cfg, meta["num_items"],
                                       features_dir=root / "features")
    if m.get("run") == "vbpr":
        model = VBPR(cfg, meta["num_users"], meta["num_items"], feats)
    else:
        model = MMGCF(cfg, meta["num_users"], meta["num_items"],
                      torch.load(graph / "norm_adj.pt", weights_only=False), feats,
                      item_degrees=deg,
                      train_edges=train[["user_idx", "item_idx"]].to_numpy())
    n = sum(p.numel() for p in model.parameters())
    hist = pd.read_csv(run_dir / "history.csv")
    return m, cfg, n, float(hist["time_s"].median()), len(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    args = ap.parse_args()

    print("| Dataset | Run | Config | Modalities | Params | Median s/epoch | Epochs | Wall (s) |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for rel in args.runs:
        run_dir = (BASE / rel) if not Path(rel).is_absolute() else Path(rel)
        if not (run_dir / "metrics.json").exists():
            continue
        ds = (run_dir.parent.name
              if run_dir.parent.parent.name == "datasets" else "bangkok")
        try:
            m, cfg, n, t, e = build(run_dir, ds)
            mods = "+".join(cfg.modalities) if cfg.multimodal else "—"
            print(f"| {ds} | {run_dir.name} | {m.get('run')} | {mods} | "
                  f"{n:,} | {t:.2f} | {e} | {m.get('wall_time_s')} |")
        except Exception as exc:
            print(f"| ? | {run_dir.name} | ERROR: {exc} | | | | | |")

    print("\n## Trùng lặp / chiều gần như không đổi của feature")
    print("| Dataset | Modality | Rows | Unique rows | Unique ratio |")
    print("|---|---|---:|---:|---:|")
    for ds in ["bangkok", "microlens", "amazon_video_games", "tiktok"]:
        fdir = DATA / ds / "features"
        if not fdir.exists():
            continue
        for p in sorted(fdir.glob("*_features.npy")):
            arr = np.load(p)
            if arr.shape[0] * arr.shape[1] > 80_000_000:
                continue
            u = np.unique(np.round(arr, 5), axis=0).shape[0]
            print(f"| {ds} | {p.stem.replace('_features', '')} | {arr.shape[0]:,} | "
                  f"{u:,} | {u / arr.shape[0]:.3f} |")


if __name__ == "__main__":
    main()
