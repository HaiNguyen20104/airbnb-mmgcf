# -*- coding: utf-8 -*-
"""Bộ dựng dataset dùng chung cho các bộ dữ liệu mở rộng (MicroLens/TikTok/Amazon).

Mục tiêu: biến interaction + modality features thô thành đúng layout mà
MMGCF/run_dataset.py cần, giống Bangkok:

    data/processed/<name>/
        features/{text,image,audio,video}_features.npy
        features/review_profile.npy        (tuỳ chọn)
        features/{user,item}_mapping.parquet
        graph/train|val|test_interactions.parquet
        graph/norm_adj.pt, edge_index.pt, graph_meta.json
        dataset_meta.json

Protocol:
  - Lọc k-core (mặc định 5) trên tương tác.
  - Leave-one-out theo thời gian: item cuối = test, item áp chót = val,
    phần còn lại = train (đúng protocol LightGCN/MMGCF).
  - cold_item_frac > 0: giữ nguyên test nhưng xoá train+val của một tỉ lệ
    item được chọn ngẫu nhiên -> đo cold-start thật (item chưa từng thấy
    trong train), content feature là tín hiệu duy nhất.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = BASE_DIR / "data" / "processed"


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Feature phải 2D, nhận {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Feature chứa NaN/Inf.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return (arr / norms).astype(np.float32)


def kcore_filter(df: pd.DataFrame, min_count: int, max_rounds: int = 20) -> pd.DataFrame:
    """Lọc lặp user/item có ít hơn min_count tương tác."""
    out = df
    for _ in range(max_rounds):
        n0 = len(out)
        uc = out.groupby("user_id", observed=True).size()
        ic = out.groupby("item_id", observed=True).size()
        out = out[out["user_id"].isin(uc[uc >= min_count].index)]
        out = out[out["item_id"].isin(ic[ic >= min_count].index)]
        if len(out) == n0:
            break
    return out.reset_index(drop=True)


def loo_split(df: pd.DataFrame, time_col: str | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave-one-out theo user; trả về train/val/test với cột user_id/item_id."""
    if time_col is not None:
        order = df.sort_values(["user_id", time_col, "item_id"], kind="mergesort")
    else:
        # Không có timestamp: giữ nguyên thứ tự xuất hiện (các bộ dữ liệu
        # preprocessed thường đã sắp theo thời gian).
        order = df.reset_index(drop=True).copy()
        order["_pos"] = np.arange(len(order))
        order = order.sort_values(["user_id", "_pos"], kind="mergesort")

    train_rows, val_rows, test_rows = [], [], []
    for uid, g in order.groupby("user_id", sort=False, observed=True):
        items = g["item_id"].tolist()
        if len(items) < 3:
            continue
        for it in items[:-2]:
            train_rows.append((uid, it))
        val_rows.append((uid, items[-2]))
        test_rows.append((uid, items[-1]))

    train = pd.DataFrame(train_rows, columns=["user_id", "item_id"])
    val = pd.DataFrame(val_rows, columns=["user_id", "item_id"])
    test = pd.DataFrame(test_rows, columns=["user_id", "item_id"])
    # Một user có thể lặp item trong lịch sử -> chỉ giữ 1 cạnh train.
    train = train.drop_duplicates(["user_id", "item_id"], keep="last").reset_index(drop=True)
    return train, val, test


def apply_cold_items(train, val, test, num_items, frac, seed):
    """Chọn ngẫu nhiên frac item làm cold: xoá khỏi train+val, giữ test.

    Trả về (train, val, test, cold_item_ids, removed_counts).
    """
    if frac <= 0:
        return train, val, test, np.array([], dtype=np.int64), {}
    rng = np.random.default_rng(seed)
    n_cold = max(1, int(round(num_items * frac)))
    cold = rng.choice(num_items, size=n_cold, replace=False)
    cold_set = set(int(x) for x in cold)

    tr = train[~train["item_id"].isin(cold_set)].reset_index(drop=True)
    va = val[~val["item_id"].isin(cold_set)].reset_index(drop=True)
    te = test.copy()  # giữ test để đo cold HR

    removed = {
        "train": int(len(train) - len(tr)),
        "val": int(len(val) - len(va)),
        "cold_items": int(n_cold),
    }
    return tr, va, te, np.sort(cold), removed


def remap_ids(train, val, test, features, review_profile, min_train=1, seed=42):
    """Filter user không còn train edge, rồi đánh lại index 0..N-1.

    features: dict {name: np.ndarray (num_items_raw, dim)} theo item_id gốc.
    """
    active_users = set(train["user_id"].unique())
    users = sorted(active_users)
    seen_items = set(train["item_id"]) | set(val["item_id"]) | set(test["item_id"])
    # Giữ toàn bộ item gốc để feature index ổn định; item không xuất hiện
    # trong split nào vẫn có thể nằm trong catalog (không ảnh hưởng eval).
    items = sorted(seen_items)

    user_map = {u: i for i, u in enumerate(users)}
    item_map = {it: i for i, it in enumerate(items)}

    def _map(d):
        out = d[d["user_id"].isin(active_users) & d["item_id"].isin(item_map)].copy()
        out["user_idx"] = out["user_id"].map(user_map).astype(np.int64)
        out["item_idx"] = out["item_id"].map(item_map).astype(np.int64)
        return out.reset_index(drop=True)

    tr, va, te = _map(train), _map(val), _map(test)

    # item gốc phải là index 0..N-1 để fancy-index feature.
    raw_items = np.asarray(items, dtype=np.int64)
    if len(raw_items) and (raw_items.min() < 0 or raw_items.max() >= max(
            [f.shape[0] for f in features.values()] + [0])):
        raise ValueError("item_id vượt quá số hàng feature.")

    new_features = {}
    for name, arr in features.items():
        new_features[name] = _l2_normalize(arr[raw_items])
    new_review = None
    if review_profile is not None:
        new_review = _l2_normalize(review_profile[raw_items])

    return tr, va, te, new_features, new_review, users, items


def build_graph(train: pd.DataFrame, num_users: int, num_items: int):
    """Dựng norm_adj = D^-1/2 A D^-1/2 và edge_index từ train."""
    u = train["user_idx"].to_numpy(np.int64)
    i = train["item_idx"].to_numpy(np.int64)
    R = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)),
                      shape=(num_users, num_items), dtype=np.float32)
    R.data[:] = 1.0
    R.eliminate_zeros()

    num_nodes = num_users + num_items
    adj = sp.bmat([[None, R], [R.T, None]], format="csr", dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    inv[nz] = 1.0 / np.sqrt(deg[nz])
    norm = (sp.diags(inv, format="csr") @ adj @ sp.diags(inv, format="csr")).tocsr()
    if norm.nnz == 0 or not np.isfinite(norm.data).all():
        raise ValueError("norm_adj rỗng hoặc chứa NaN/Inf.")

    coo = norm.tocoo()
    norm_t = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64)),
        torch.from_numpy(coo.data.astype(np.float32)),
        size=coo.shape, dtype=torch.float32,
    ).coalesce()

    src = np.concatenate([u, i + num_users])
    dst = np.concatenate([i + num_users, u])
    edge_index = torch.from_numpy(np.vstack((src, dst)).astype(np.int64)).long()

    stats = {
        "num_users": int(num_users),
        "num_items": int(num_items),
        "num_nodes": int(num_nodes),
        "num_train_interactions": int(len(train)),
        "norm_adj_nnz": int(norm.nnz),
        "isolated_nodes": int((~nz).sum()),
        "max_symmetry_diff": float(np.abs((norm - norm.T)).max()) if (norm - norm.T).nnz else 0.0,
    }
    return norm_t, edge_index, stats, np.asarray(R.sum(axis=0)).ravel().astype(np.int64)


def save_bundle(name, train, val, test, features, review_profile, users, items,
                source, notes, out_root=None, cold_info=None, extra_meta=None):
    root = Path(out_root) if out_root else PROCESSED_ROOT / name
    feat_dir = root / "features"
    graph_dir = root / "graph"
    feat_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    num_users, num_items = len(users), len(items)
    pd.DataFrame({"user_idx": np.arange(num_users, dtype=np.int64),
                  "user_id": users}).to_parquet(feat_dir / "user_mapping.parquet", index=False)
    pd.DataFrame({"item_idx": np.arange(num_items, dtype=np.int64),
                  "item_id": items}).to_parquet(feat_dir / "item_mapping.parquet", index=False)

    for split, df in [("train", train), ("val", val), ("test", test)]:
        if df.duplicated(["user_idx", "item_idx"]).any():
            raise ValueError(f"{split} có cặp user-item trùng.")
        df.to_parquet(graph_dir / f"{split}_interactions.parquet", index=False)

    if len(train) == 0:
        raise ValueError("Train rỗng sau khi split.")
    if len(val) == 0:
        raise ValueError("Val rỗng sau khi split.")

    norm_t, edge_index, gstats, degrees = build_graph(train, num_users, num_items)
    torch.save(norm_t, graph_dir / "norm_adj.pt")
    torch.save(edge_index, graph_dir / "edge_index.pt")

    graph_meta = dict(gstats)
    graph_meta["cold_items_degree0"] = int((degrees == 0).sum())
    graph_meta["source"] = source
    (graph_dir / "graph_meta.json").write_text(
        json.dumps(graph_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    modality_dims = {}
    for mname, arr in features.items():
        if arr.shape[0] != num_items:
            raise ValueError(f"{mname} shape {arr.shape} lệch num_items={num_items}.")
        np.save(feat_dir / f"{mname}_features.npy", arr.astype(np.float32))
        modality_dims[mname] = int(arr.shape[1])
    if review_profile is not None:
        np.save(feat_dir / "review_profile.npy", review_profile.astype(np.float32))

    meta = {
        "name": name,
        "source": source,
        "notes": notes,
        "num_users": int(num_users),
        "num_items": int(num_items),
        "num_train": int(len(train)),
        "num_val": int(len(val)),
        "num_test": int(len(test)),
        "modalities": modality_dims,
        "has_review_profile": review_profile is not None,
        "review_dim": None if review_profile is None else int(review_profile.shape[1]),
        "split": "leave-one-out (last=test, second-last=val)",
        "cold_items_degree0": int((degrees == 0).sum()),
        "cold_info": cold_info or {},
    }
    if extra_meta:
        meta.update(extra_meta)
    (root / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {name}: users={num_users:,} items={num_items:,} "
          f"train={len(train):,} val={len(val):,} test={len(test):,} "
          f"mods={modality_dims} cold(deg0)={meta['cold_items_degree0']:,}")
    return meta
