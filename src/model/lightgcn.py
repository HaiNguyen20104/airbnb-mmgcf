# -*- coding: utf-8 -*-
"""
lightgcn.py
===========
Backbone LightGCN thuần PyTorch, tái tạo đúng công thức bài báo gốc:

    E^(k+1) = A_hat @ E^(k),  E_final = mean(E^(0..K))

Không dùng torch_geometric — tự lan truyền bằng norm_adj (sparse COO) đã chuẩn
bị sẵn ở src/graph/build_bipartite_graph.py (A_hat = D^(-1/2) A D^(-1/2)).

Phần D bổ sung (đều TẮT mặc định):
  - id_dropout: dropout trên embedding ID gốc trước lan truyền (buộc mô hình
    dựa nhiều hơn vào nội dung đa phương thức).
  - propagate_noisy: lan truyền có nhiễu đều U(-eps, eps) từng lớp (SimGCL).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCNBackbone(nn.Module):
    """Embedding table + lan truyền LightGCN trên đồ thị user-item đã chuẩn hoá."""

    def __init__(self, num_nodes, num_users, embedding_dim, n_layers, norm_adj,
                 id_dropout: float = 0.0):
        super().__init__()
        if norm_adj is None:
            raise ValueError("norm_adj là bắt buộc (sparse COO tensor).")
        if norm_adj.layout != torch.sparse_coo:
            raise ValueError("norm_adj phải là sparse COO tensor.")
        if norm_adj.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"norm_adj shape {tuple(norm_adj.shape)} != ({num_nodes}, {num_nodes})."
            )

        self.num_nodes = num_nodes
        self.num_users = num_users
        self.n_layers = n_layers
        self.id_dropout = float(id_dropout)

        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        # Đồ thị là hằng số theo training -> lưu làm buffer (di chuyển theo device).
        self.register_buffer("norm_adj", norm_adj.coalesce())

    def _dropout_ids(self, emb):
        if self.training and self.id_dropout > 0:
            emb = F.dropout(emb, p=self.id_dropout, training=True)
        return emb

    def propagate(self):
        """Lan truyền đầy đủ: trả (num_nodes, d) = mean của E^0..E^n_layers."""
        emb = self._dropout_ids(self.embedding.weight)
        layers = [emb]
        for _ in range(self.n_layers):
            emb = torch.sparse.mm(self.norm_adj, emb)
            layers.append(emb)
        return torch.stack(layers, dim=0).mean(dim=0)

    def get_user_item(self):
        """Tách (user_emb, item_emb) từ embedding sau lan truyền."""
        all_emb = self.propagate()
        return all_emb[: self.num_users], all_emb[self.num_users :]

    def propagate_noisy(self, eps: float = 0.2):
        """SimGCL: hai lần lan truyền với nhiễu đều U(-eps, eps) mỗi lớp.

        Trả về (view1, view2) — mỗi view là embedding sau lan truyền đầy đủ.
        Bám công thức SimGCL (Yu et al., SIGIR 2022): nhiễu cộng vào embedding
        của từng lớp trước khi nhân với ma trận kề.
        """
        base = self._dropout_ids(self.embedding.weight)
        views = []
        for _ in range(2):
            emb = base
            layers = [emb]
            for _ in range(self.n_layers):
                noise = (torch.rand_like(emb) * 2.0 - 1.0) * eps
                emb = torch.sparse.mm(self.norm_adj, emb + noise)
                layers.append(emb)
            views.append(torch.stack(layers, dim=0).mean(dim=0))
        return views[0], views[1]

    def layer_wise(self):
        """Trả toàn bộ danh sách layers (dùng cho debug/đo độ sâu)."""
        emb = self._dropout_ids(self.embedding.weight)
        layers = [emb]
        for _ in range(self.n_layers):
            emb = torch.sparse.mm(self.norm_adj, emb)
            layers.append(emb)
        return layers
