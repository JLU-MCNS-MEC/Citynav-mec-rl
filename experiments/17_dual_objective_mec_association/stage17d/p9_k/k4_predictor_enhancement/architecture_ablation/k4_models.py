#!/usr/bin/env python3
"""K4-C predictor architectures: M0 (P9-J MLP), M1 (residual MLP), M2 (fusion).

All models consume the same 4786-d Feature-M vector and keep the P9-J output
definitions: action head -> (B,5,4); agreement head -> ((B,4), (B,1)).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Feature block layout of the 4786-d vector (order used by j1_data).
BLOCKS = (("state129", 129), ("cur_pool", 2048), ("target", 512),
          ("hist_vis", 2048), ("belief", 10), ("match", 5),
          ("landmarks", 24), ("uav", 3), ("hist_pose", 3), ("hist_act", 4))


class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = F.gelu(self.fc1(self.norm(x)))
        h = self.fc2(h)
        return F.gelu(x + h)


class MLPHead(nn.Module):
    def __init__(self, d_in, hidden, out, n_blocks=2, dropout=0.0):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden)
                                      for _ in range(n_blocks)])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, out)

    def forward(self, x):
        h = self.blocks(F.gelu(self.inp(x)))
        return self.out(self.drop(h))


class ActionM1(nn.Module):
    def __init__(self, d_in=4786, hidden=512):
        super().__init__()
        self.net = MLPHead(d_in, hidden, 20)

    def forward(self, x):
        return self.net(x).view(-1, 5, 4)


class AgreeM1(nn.Module):
    def __init__(self, d_in=4786, hidden=512, disagree_head=True):
        super().__init__()
        self.net = MLPHead(d_in, hidden, 4 + (1 if disagree_head else 0))
        self.disagree_head = disagree_head

    def forward(self, x):
        o = self.net(x)
        return o[:, :4], (o[:, 4] if self.disagree_head else None)


class M2Trunk(nn.Module):
    def __init__(self, hid=512, fuse=1024):
        super().__init__()
        self.proj = nn.ModuleDict()
        for name, d in BLOCKS:
            if d >= 512:
                h = hid
            elif d >= 128:
                h = 256
            else:
                h = 128
            self.proj[name] = nn.Sequential(nn.Linear(d, h), nn.GELU())
        total = sum(m[-2].out_features for m in self.proj.values())
        self.fuse1 = nn.Linear(total, fuse)
        self.fuse2 = nn.Linear(fuse, fuse)
        self.norm = nn.LayerNorm(fuse)

    def forward(self, x):
        parts = []
        pos = 0
        for name, d in BLOCKS:
            parts.append(self.proj[name](x[:, pos:pos + d]))
            pos += d
        h = torch.cat(parts, 1)
        h = F.gelu(self.fuse1(h))
        h = F.gelu(self.fuse2(h) + h) if self.fuse2.in_features == \
            self.fuse2.out_features else F.gelu(self.fuse2(h))
        return self.norm(h)


class ActionM2(nn.Module):
    def __init__(self, d_in=4786, hid=512, fuse=1024):
        super().__init__()
        self.trunk = M2Trunk(hid, fuse)
        self.head = nn.Linear(fuse, 20)

    def forward(self, x):
        return self.head(self.trunk(x)).view(-1, 5, 4)


class AgreeM2(nn.Module):
    def __init__(self, d_in=4786, hid=512, fuse=1024, disagree_head=True):
        super().__init__()
        self.trunk = M2Trunk(hid, fuse)
        self.head = nn.Linear(fuse, 4 + (1 if disagree_head else 0))
        self.disagree_head = disagree_head

    def forward(self, x):
        o = self.head(self.trunk(x))
        return o[:, :4], (o[:, 4] if self.disagree_head else None)


def build(task, arch, d_in=4786, hidden=256, disagree_head=False):
    if task == "action":
        if arch == "M0":
            from train_predictor import ActionNet
            return ActionNet(d_in, hidden)
        if arch == "M1":
            return ActionM1(d_in, max(hidden, 512))
        if arch == "M2":
            return ActionM2(d_in)
    else:
        if arch == "M0":
            from train_predictor import AgreeNet
            return AgreeNet(d_in, hidden, disagree_head)
        if arch == "M1":
            return AgreeM1(d_in, max(hidden, 512), disagree_head)
        if arch == "M2":
            return AgreeM2(d_in, disagree_head=disagree_head)
    raise ValueError((task, arch))
