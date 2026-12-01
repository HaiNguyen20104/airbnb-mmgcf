# -*- coding: utf-8 -*-
"""
vbpr.py
=======
VBPR (He & McAuley, 2016) — baseline đa phương thức mạnh, tái triển khai tối giản.

Điểm:  score(u, i) = <u_id, i_id> + <W_u, f_i>
với f_i là đặc trưng thị giác (ở đây dùng feature ảnh CLIP đã có; nếu thiếu ảnh
thì dùng text/struct). Để dùng được evaluator dot-product hiện có, ta gộp:
    item_emb(i) = i_id + W^T f_i
khi đó <u_id, item_emb(i)> = <u_id, i_id> + <W u_id, f_i> — đúng công thức VBPR
(không có bias, không có tương tác bậc cao).

Nguồn: Ruining He, Julian McAuley. "VBPR: Visual Bayesian Personalized Ranking
from Implicit Feedback." AAAI 2016. arXiv:1510.01784.
Đây là bản tái triển khai của chúng tôi, KHÔNG phải code chính thức của tác giả.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F


class VBPR(nn.Module):
    def __init__(self, cfg, num_users, num_items, modality_feats):
        super().__init__()
        self.cfg = cfg
        self.num_users = num_users
        self.num_items = num_items
        self.use_demand = False
        self.use_cold_channel = False
        self.improved = False
        self.multimodal = True

        d = cfg.embedding_dim
        self.user_emb = nn.Embedding(num_users, d)
        self.item_emb = nn.Embedding(num_items, d)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

        # Chọn modality thị giác: image > video > text > struct.
        self.vis_name = None
        for name in ("image", "video", "text", "struct"):
            if name in modality_feats:
                self.vis_name = name
                break
        if self.vis_name is None:
            raise ValueError("VBPR cần ít nhất một modality nội dung.")
        feats = modality_feats[self.vis_name].float()
        self.register_buffer("vis_feat", feats)
        self.vis_proj = nn.Linear(feats.shape[1], d, bias=False)
        nn.init.xavier_uniform_(self.vis_proj.weight)

    def get_embedding(self):
        user = self.user_emb.weight
        item = self.item_emb.weight + self.vis_proj(self.vis_feat)
        return user, item, self.item_emb.weight, self.vis_proj(self.vis_feat)

    def recommendation_loss(self, user_emb, item_emb, pos_users, pos_items,
                            neg_items, lambda_reg):
        pos = (user_emb[pos_users] * item_emb[pos_items]).sum(-1)
        neg = (user_emb[pos_users] * item_emb[neg_items]).sum(-1)
        loss = (-F.logsigmoid(pos - neg)).mean()
        reg = (
            user_emb[pos_users].pow(2).sum(-1)
            + item_emb[pos_items].pow(2).sum(-1)
            + item_emb[neg_items].pow(2).sum(-1)
        ).mean()
        return loss + lambda_reg * reg, pos, neg

    def contrastive_loss(self, graph_view, content_view, batch_items):
        return None
