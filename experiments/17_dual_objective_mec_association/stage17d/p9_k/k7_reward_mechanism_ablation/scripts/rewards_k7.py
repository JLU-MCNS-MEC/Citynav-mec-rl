#!/usr/bin/env python3
"""K7 reward mechanisms (A: fixed scale, B: success terminal, C: success gated).

All three keep a Beta-smoothed historical success-rate tracker because the
inherited 159-d state contains reward.sr_base; the tracker is *not* used by any
K7 reward value.  Step rewards telescope exactly to the episode return.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class _Base:
    def __init__(self, success_weight=0.10, delay_weight=0.90,
                 d_upper_ms=80000.0, window=100, prior=20.0,
                 clip_min=0.2, clip_max=1.0):
        self.a = float(success_weight)
        self.b = float(delay_weight)
        self.d_upper = float(d_upper_ms)
        self.window = int(window)
        self.prior = float(prior)
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5
        self.sr_est = 0.5
        self.d_prev = 0.0

    def begin_episode(self):
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior)
                             / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, self.clip_min,
                                    self.clip_max))
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def components(self, d_total, success):
        raise NotImplementedError

    def step(self, d_cum, done, success):
        raise NotImplementedError


class FixedScaleReward(_Base):
    """K7-A: G = a*S + b*(1 - D/U); step r = -b*(d_t)/U."""
    name = "K7-A"

    def components(self, d_total, success):
        d = float(d_total)
        s = 1.0 if success else 0.0
        return {"success_sub_reward": self.a * s,
                "delay_sub_reward": self.b * (1.0 - d / self.d_upper),
                "delay_budget_reward": self.b * (1.0 - d / self.d_upper),
                "episode_return": self.a * s
                + self.b * (1.0 - d / self.d_upper)}

    def step(self, d_cum, done, success):
        d = float(d_cum)
        r_lat = -self.b * (d - self.d_prev) / self.d_upper
        self.d_prev = d
        term = (self.b + self.a * (1.0 if success else 0.0)) if done else 0.0
        return r_lat + term, r_lat, self.a * (1.0 if success else 0.0), term

    def F(self, d_ms):
        return self.b * (1.0 - float(d_ms) / self.d_upper)


class SuccessTerminalReward(_Base):
    """K7-B: G = a*S + b*(S - D/U) = S - b*D/U; terminal +S."""
    name = "K7-B"

    def components(self, d_total, success):
        d = float(d_total)
        s = 1.0 if success else 0.0
        return {"success_sub_reward": s,
                "delay_sub_reward": -self.b * d / self.d_upper,
                "delay_budget_reward": -self.b * d / self.d_upper,
                "episode_return": s - self.b * d / self.d_upper}

    def step(self, d_cum, done, success):
        d = float(d_cum)
        r_lat = -self.b * (d - self.d_prev) / self.d_upper
        self.d_prev = d
        term = (1.0 if success else 0.0) if done else 0.0
        return r_lat + term, r_lat, term, term

    def F(self, d_ms):
        return -self.b * float(d_ms) / self.d_upper


class SuccessGatedReward(_Base):
    """K7-C: G = S * (a + b*max(0, 1 - D/U)); terminal-only reward."""
    name = "K7-C"

    def components(self, d_total, success):
        d = float(d_total)
        g = ((self.a + self.b * max(0.0, 1.0 - d / self.d_upper))
             if success else 0.0)
        return {"success_sub_reward": g, "delay_sub_reward": 0.0,
                "delay_budget_reward": 0.0, "episode_return": g}

    def step(self, d_cum, done, success):
        d = float(d_cum)
        self.d_prev = d
        term = 0.0
        if done and success:
            term = self.a + self.b * max(0.0, 1.0 - d / self.d_upper)
        return term, 0.0, term, term

    def F(self, d_ms):
        return 0.0


MECHANISMS = {"A": FixedScaleReward, "B": SuccessTerminalReward,
              "C": SuccessGatedReward}


def make_reward(mechanism, a=0.10, b=0.90, d_upper_ms=80000.0, window=100):
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown mechanism {mechanism}")
    return MECHANISMS[mechanism](a, b, d_upper_ms, window)
