#!/usr/bin/env python3
"""P8 unified multi-objective reward.

r_t = -0.2 * D_coll_t / 10000 + 1[successful terminal], gamma=1.
No potential, no progress, no predicted information.
"""
from __future__ import annotations


class RewardP8:
    def __init__(self, delay_weight=0.2, delay_scale_ms=10000.0):
        self.w = float(delay_weight)
        self.scale = float(delay_scale_ms)
        self.total = 0.0
        self.steps = 0

    def reset(self, env=None):
        self.total = 0.0
        self.steps = 0

    def step(self, env, info, done):
        d = float(info.get("d_coll_ms", 0.0) or 0.0)
        r = -self.w * d / self.scale
        if done and bool(env.success):
            r += 1.0
        self.total += r
        self.steps += 1
        return r
