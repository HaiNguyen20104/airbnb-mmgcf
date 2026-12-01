# -*- coding: utf-8 -*-
"""
contrastive.py
=============
Học tương phản tự giám sát đa góc nhìn (G4 - mục tiêu #4; mở rộng ở Phần D).

InfoNCE hai chiều (NT-Xent) để gióng hàng giữa:
  - góc nhìn hành vi đồ thị: embedding item sau lan truyền LightGCN,
  - góc nhìn đa phương thức: embedding item hợp nhất từ nội dung.
Cặp dương = chính item đó qua 2 góc nhìn; âm = các item khác trong batch.

Phần D bổ sung:
  - info_nce_loss(..., hard_negatives=k): thêm k âm cứng nhất (cos cao nhất
    với neo) vào mẫu số, buộc mô hình tách các item nội dung giống nhau.
  - simgcl_loss: InfoNCE giữa hai view nhiễu của cùng đồ thị (SimGCL).
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn.functional as F


def _hard_negative_mask(sim: torch.Tensor, k: int) -> torch.Tensor:
    """Trả mask (B,B) bool: k âm cứng nhất (ngoài đường chéo) cho mỗi hàng."""
    b = sim.shape[0]
    if k <= 0 or k >= b - 1:
        return torch.zeros_like(sim, dtype=torch.bool)
    sim = sim.clone()
    sim.fill_diagonal_(float("-inf"))
    idx = sim.topk(k, dim=1).indices
    mask = torch.zeros_like(sim, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask


def info_nce_loss(z_graph, z_mm, temperature=0.2, hard_negatives: int = 0):
    """
    z_graph, z_mm: (B, d) — hai góc nhìn của CÙNG các item, đã cùng thứ tự.
    hard_negatives: nếu >0, nhân logit của k âm cứng nhất (cos cao nhất với
        neo) với hệ số 2 — tương đương temperature thấp cục bộ cho các âm khó,
        tăng áp lực tách các item gần nhau về nội dung (không đổi tử số).
    Trả về scalar loss (trung bình 2 chiều G->M và M->G).
    """
    if z_graph.shape != z_mm.shape or z_graph.dim() != 2:
        raise ValueError(f"z shape không khớp: {z_graph.shape} vs {z_mm.shape}.")
    if z_graph.shape[0] < 2:
        return z_graph.new_zeros(())

    z1 = F.normalize(z_graph, dim=-1)
    z2 = F.normalize(z_mm, dim=-1)

    logits = z1 @ z2.t() / temperature   # (B, B)
    labels = torch.arange(z1.shape[0], device=z1.device)

    if hard_negatives and hard_negatives > 0:
        # logits đã chứa toàn bộ âm; "hard" ở đây là nhấn mạnh các âm cứng
        # bằng cách nhân logit của chúng với hệ số >1 (temperature thấp cục bộ).
        with torch.no_grad():
            mask = _hard_negative_mask(logits.detach(), hard_negatives)
        logits = torch.where(mask, logits * 2.0, logits)

    loss_g2m = F.cross_entropy(logits, labels)
    loss_m2g = F.cross_entropy(logits.t(), labels)
    return (loss_g2m + loss_m2g) / 2.0


def simgcl_loss(view1, view2, users, items, num_users, temperature=0.2,
                hard_negatives: int = 0):
    """InfoNCE giữa hai view nhiễu, trên embedding của user+item trong batch."""
    nodes = torch.cat([users, num_users + items])
    nodes = torch.unique(nodes)
    return info_nce_loss(view1[nodes], view2[nodes], temperature,
                         hard_negatives=hard_negatives)
