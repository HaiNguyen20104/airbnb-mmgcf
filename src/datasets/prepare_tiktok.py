# -*- coding: utf-8 -*-
"""Adapter TikTok (MMGCN toy sample) -> layout MMGCF.

Nguồn: official MMGCN toy release (https://github.com/iLearn-Lab/MM19-MMGCN),
file dataset_sample.zip, TikTok sample:
  - 100 users, 1.651 items, ~2.029 interactions sau split.
  - Visual 128-d, Acoustic 128-d (precomputed).
  - Text: bag-of-words token-id (12950 vocab) -> TF-IDF/SVD 128-d.

Đây là TOY SAMPLE công khai duy nhất của TikTok/MMGCN (full dataset bị giới hạn
bản quyền); mọi số liệu TikTok trong báo cáo phải đọc kèm cảnh báo này.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datasets.common import (  # noqa: E402
    BASE_DIR, apply_cold_items, loo_split, remap_ids, save_bundle,
)

RAW = BASE_DIR / "data" / "raw" / "tiktok" / "extracted" / "dataset_sample" / "tiktok"
OUT = BASE_DIR / "data" / "processed" / "tiktok"


def _last_item_per_user(arr):
    """val/test_sample: mỗi phần tử = [user_id, item1, item2, ...].

    Protocol LOO của MMGCF cần đúng 1 ground-truth/user -> lấy item cuối cùng
    trong danh sách val/test của user (giữ tinh thần "future item").
    """
    rows = []
    for line in arr:
        line = list(line)
        if len(line) < 2:
            continue
        rows.append((int(line[0]), int(line[-1])))
    return pd.DataFrame(rows, columns=["user_id", "item_id"]).astype(np.int64)


def load_split():
    """Dựng split LOO từ toàn bộ interaction của toy sample.

    Các file train/val/test_sample đi kèm là *sample debug*, không disjoint
    (100/100 val item đã nằm trong train của chính user), nên không dùng trực
    tiếp làm ground-truth. Ta gộp tất cả cặp user-item duy nhất từ 3 file
    (train pairs + danh sách item trong val/test) rồi dựng LOO ngẫu nhiên
    có seed — đúng tinh thần random split của MMGCN.
    """
    tr = np.load(RAW / "train_sample.npy", allow_pickle=True)
    va = np.load(RAW / "val_sample.npy", allow_pickle=True)
    te = np.load(RAW / "test_sample.npy", allow_pickle=True)

    pairs = set()
    for u, i in tr:
        pairs.add((int(u), int(i)))
    for arr in (va, te):
        for line in arr:
            line = list(line)
            if len(line) < 2:
                continue
            uid = int(line[0])
            for it in line[1:]:
                pairs.add((uid, int(it)))

    df = pd.DataFrame(sorted(pairs), columns=["user_id", "item_id"])
    rng = np.random.default_rng(42)
    df["pos"] = rng.permutation(len(df))
    train, val, test = loo_split(df, time_col="pos")
    print(f"[TikTok] LOO từ {len(pairs):,} cặp duy nhất: train={len(train):,} "
          f"val={len(val):,} test={len(test):,} users={train.user_id.nunique()} "
          f"items={df.item_id.nunique()}")
    return train, val, test


def build_text_features(num_items=1651, vocab=12950, dim=128):
    """BoW token-id (implicit 1) -> TF-IDF + TruncatedSVD 128-d."""
    idx = torch.load(RAW / "t_feat_sample.pt")
    idx = idx.numpy().astype(np.int64)  # (2, nnz): [item_id, token_id]
    rows, cols = idx[0], idx[1]
    mat = np.zeros((num_items, vocab), dtype=np.float32)
    mat[rows, cols] = 1.0
    svd = TruncatedSVD(n_components=dim, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)
    print(f"[TikTok] text BoW {mat.shape} -> SVD {emb.shape} "
          f"(explained var={svd.explained_variance_ratio_.sum():.3f})")
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-frac", type=float, default=0.10)
    args = ap.parse_args()

    train, val, test = load_split()
    train, val, test, cold, removed = apply_cold_items(train, val, test, 1651, args.cold_frac, 42)
    print(f"[TikTok] cold holdout: {removed}, cold test rows="
          f"{int(test.item_id.isin(set(cold.tolist())).sum())}")

    v = torch.load(RAW / "v_feat_sample.pt").numpy().astype(np.float32)
    a = torch.load(RAW / "a_feat_sample.pt").numpy().astype(np.float32)
    feats = {"video": v, "audio": a, "text": build_text_features()}
    for k, arr in feats.items():
        print(f"[TikTok] {k}: {arr.shape}")

    train, val, test, feats, _, users, items = remap_ids(
        train, val, test, feats, None, seed=42)
    print(f"[TikTok] remap: users={len(users)} items={len(items)} "
          f"train={len(train)} val={len(val)} test={len(test)}")

    notes = (
        "Official MMGCN TikTok toy sample (iLearn-Lab/MM19-MMGCN): 100 users, "
        "1.651 items. Visual/Acoustic are the provided 128-d features; text is "
        "SVD-128 of the provided 12.950-d token BoW (no raw text in the toy). "
        "Full TikTok (36.656 users / 76.085 items) is copyright-restricted and "
        "not publicly downloadable. Cold-start: 10% items held out from train+val."
    )
    save_bundle(
        "tiktok", train, val, test, feats, None, users, items,
        source="MMGCN public toy dataset (TikTok sample)",
        notes=notes, out_root=OUT, cold_info=removed,
        extra_meta={"cold_frac": args.cold_frac, "toy_sample": True},
    )


if __name__ == "__main__":
    main()
