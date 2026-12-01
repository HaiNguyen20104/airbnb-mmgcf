# -*- coding: utf-8 -*-
"""
build_knn_item_graph.py
=======================
Phần D: đồ thị kNN nội dung item-item + lan truyền.

- Ghép các modality nội dung (đã chuẩn hoá L2 từng modality) thành một vector.
- Tìm k láng giềng gần nhất theo cosine cho mỗi item.
- Loại các cạnh trùng lặp hoàn toàn (cos > 0.99999) — đây là hệ quả của feature
  trùng lặp, không phải quan hệ ngữ nghĩa thật.
- Cộng đồ thị item-item vào đồ thị user-item rồi chuẩn hoá đối xứng
  A_hat = D^(-1/2) A D^(-1/2).

Hàm thuần, không sửa dữ liệu gốc; runner gọi khi cfg.knn_graph=True.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def _row_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def build_item_knn_edges(features: dict, k: int = 5,
                         min_cos: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Trả (rows, cols) cạnh item-item có hướng (mỗi item -> k láng giềng)."""
    from sklearn.neighbors import NearestNeighbors

    blocks = []
    for name in sorted(features):
        arr = np.asarray(features[name], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        blocks.append(_row_normalize(arr))
    if not blocks:
        raise ValueError("Không có modality nào để dựng kNN graph.")
    x = np.concatenate(blocks, axis=1).astype(np.float32)

    n = x.shape[0]
    k_eff = min(k + 1, n)  # +1 vì kết quả đầu tiên là chính nó
    nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine", algorithm="brute")
    nn.fit(x)
    dist, idx = nn.kneighbors(x, return_distance=True)
    sim = 1.0 - dist

    rows, cols = [], []
    for i in range(n):
        for s, j in zip(sim[i], idx[i]):
            j = int(j)
            if j == i:
                continue
            if s <= min_cos or s > 0.99999:  # bỏ cạnh trùng lặp hoàn toàn
                continue
            rows.append(i)
            cols.append(j)
    return np.asarray(rows, np.int64), np.asarray(cols, np.int64)


def augment_adj_with_item_graph(norm_adj: torch.Tensor, features: dict,
                                num_users: int, num_items: int,
                                k: int = 5, alpha: float = 0.1,
                                min_cos: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Cộng đồ thị item-item vào norm_adj (user-item) và chuẩn hoá lại."""
    rows, cols = build_item_knn_edges(features, k=k, min_cos=min_cos)
    if len(rows) == 0:
        return norm_adj, {"edges": 0}

    # Ma trận item-item (n_items x n_items) với trọng số alpha.
    a_ii = sp.coo_matrix(
        (np.full(len(rows), alpha, dtype=np.float32), (rows, cols)),
        shape=(num_items, num_items),
    ).tocsr()
    # Đối xứng hoá để lan truyền hai chiều.
    a_ii = (a_ii + a_ii.T) * 0.5

    n = num_users + num_items
    base = norm_adj.coalesce().cpu()
    idx = base.indices().numpy()
    val = base.values().numpy()
    # Chuyển về ma trận thưa rồi cộng khối item-item ở góc dưới phải.
    a = sp.coo_matrix((val, (idx[0], idx[1])), shape=(n, n)).tocsr()
    a_ii = a_ii.tocoo()
    a_item_block = sp.coo_matrix(
        (a_ii.data, (a_ii.row + num_users, a_ii.col + num_users)), shape=(n, n)
    ).tocsr()
    a = (a + a_item_block).tocsr()

    deg = np.asarray(a.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    d_inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    d_mat = sp.diags(d_inv_sqrt)
    a_norm = (d_mat @ a @ d_mat).tocoo()

    out = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([a_norm.row, a_norm.col]).astype(np.int64)),
        torch.from_numpy(a_norm.data.astype(np.float32)),
        size=(n, n),
    ).coalesce()
    meta = {
        "edges": int(len(rows)),
        "alpha": float(alpha),
        "k": int(k),
        "min_cos": float(min_cos),
        "nnz": int(out._nnz()),
    }
    return out, meta
