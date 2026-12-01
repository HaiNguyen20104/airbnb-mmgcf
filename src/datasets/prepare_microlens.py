# -*- coding: utf-8 -*-
"""Adapter MicroLens-100k -> layout MMGCF.

Nguồn:
  - Trang dữ liệu: https://recsys.westlake.edu.cn/MicroLens-Dataset/
    (code/định dạng: https://github.com/westlake-repl/MicroLens)
  - Interactions: MicroLens-100k_pairs.tsv (100.000 users, 719.405 interactions,
    item 1..19738, mỗi dòng là 1 user + chuỗi item theo thời gian).
  - Text:  title_en, BGE-M3 1024-d (official extracted features).
  - Image: cover, CLIP-RN50 1024-d.
  - Video: VideoMAE 768-d.
  - Audio: KHÔNG có trong gói extracted_modality_features chính thức
    (chỉ có raw audio trong video; xem REPORT_MULTIDATASET.md).

Cách dùng:
    python src/datasets/prepare_microlens.py [--cold-frac 0.05]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datasets.common import (  # noqa: E402
    BASE_DIR, apply_cold_items, kcore_filter, loo_split, remap_ids, save_bundle,
)

RAW = BASE_DIR / "data" / "raw" / "microlens"
FEAT = RAW / "features"
OUT = BASE_DIR / "data" / "processed" / "microlens"


def load_pairs():
    rows = []
    with open(RAW / "MicroLens-100k_pairs.tsv", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            uid = int(parts[0]) - 1
            for pos, tok in enumerate(parts[1].split()):
                rows.append((uid, int(tok) - 1, pos))
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "pos"])
    print(f"[MicroLens] raw interactions={len(df):,} users={df.user_id.nunique():,} "
          f"items={df.item_id.nunique():,}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-frac", type=float, default=0.05,
                    help="tỉ lệ item bị giữ khỏi train/val để đo cold-start")
    ap.add_argument("--min-count", type=int, default=5)
    args = ap.parse_args()

    df = load_pairs()
    df = kcore_filter(df, args.min_count)
    print(f"[MicroLens] sau {args.min_count}-core: {len(df):,} interactions, "
          f"{df.user_id.nunique():,} users, {df.item_id.nunique():,} items")

    train, val, test = loo_split(df, time_col="pos")
    num_items_raw = 19738
    train, val, test, cold, removed = apply_cold_items(
        train, val, test, num_items_raw, args.cold_frac, seed=42)

    feats = {}
    for name, fn in [
        ("text", "MicroLens-100k_title_en_text_features_BgeM3.npy"),
        ("image", "MicroLens-100k_image_features_CLIPRN50.npy"),
        ("video", "MicroLens-100k_video_features_VideoMAE.npy"),
    ]:
        arr = np.load(FEAT / fn)
        if arr.shape[0] != num_items_raw:
            raise ValueError(f"{fn} có {arr.shape[0]} hàng != {num_items_raw} item.")
        feats[name] = arr

    train, val, test, feats, _, users, items = remap_ids(
        train, val, test, feats, None, seed=42)

    print(f"[MicroLens] split: train={len(train):,} val={len(val):,} test={len(test):,} "
          f"| users={len(users):,} items={len(items):,}")
    print(f"[MicroLens] cold holdout: {removed} | cold test rows={int(test.item_id.isin(set(cold.tolist())).sum()):,}")

    meta = {
        "source": "MicroLens-100k (westlake-repl/MicroLens) — official extracted features",
        "notes": (
            "Official extracted features cover text (BGE-M3 1024-d), cover image "
            "(CLIP-RN50 1024-d) and video (VideoMAE 768-d). Audio features are NOT "
            "distributed in the official extracted-features archive; raw audio is "
            "embedded in the 100k videos (too large to download/encode here). "
            "Cold-start: a random 5% of items are removed from train+val (kept in test)."
        ),
        "id_offset": 1,
        "cold_frac": args.cold_frac,
    }
    save_bundle(
        "microlens", train, val, test, feats, None, users, items,
        source=meta["source"], notes=meta["notes"], out_root=OUT,
        cold_info=removed, extra_meta=meta,
    )


if __name__ == "__main__":
    main()
