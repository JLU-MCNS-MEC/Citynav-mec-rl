"""P9-H1 partial-success-gated delay-budget reward.

Episode objective:
    G = a*S + b*[lambda + (1-lambda)*S] * (1 - D/D_upper)
so success:  a + b*(1 - D/U)
   failure:  lambda*b*(1 - D/U)
lambda=1 -> G1-C (no gate); lambda=0 -> G1-E (full gate).

Stepwise implementation (gamma=1):
    r_t = -b * d_t / U                (budget consumption, every step)
    terminal success: +b + a
    terminal failure: +lambda*b + (1-lambda)*b*D/U
which sums exactly to the objective for success, failure, early stop and
step-cap stop alike, with no clipping and no extra penalties.
"""
from __future__ import annotations

from collections import deque


class P9HPartialGateReward:
    def __init__(self, success_weight=0.01, delay_weight=0.99,
                 d_upper_ms=80000.0, lambda_fail=0.95, window=100, hist=None):
        self.a = float(success_weight)
        self.b = float(delay_weight)
        if self.a < 0 or self.b < 0:
            raise ValueError("reward weights must be non-negative")
        if abs(self.a + self.b - 1.0) > 1e-9:
            raise ValueError(f"a + b must equal 1, got {self.a} + {self.b}")
        self.d_upper = float(d_upper_ms)
        if self.d_upper <= 0:
            raise ValueError("D_upper must be positive")
        self.lam = float(lambda_fail)
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError("lambda_fail must be in [0, 1]")
        self.window = int(window)
        self.hist = deque(list(hist or [])[-self.window:], maxlen=self.window)
        self.sr_base = 0.5
        self.d_prev = 0.0

    # state-only historical SR feature (not part of the reward)
    def begin_episode(self):
        self.sr_base = (float(sum(self.hist) / len(self.hist))
                        if self.hist else 0.5)
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def F(self, d_ms):
        return self.b * (1.0 - float(d_ms) / self.d_upper)

    def step(self, d_new, done, success):
        d = float(d_new)
        r_d = self.F(d) - self.F(self.d_prev)          # = -b*d_t/U
        success_sub = self.a * (1.0 if success else 0.0)
        if done:
            if success:
                terminal = self.b + success_sub
            else:
                terminal = self.lam * self.b + (1.0 - self.lam) * self.b * d / self.d_upper
        else:
            terminal = 0.0
        self.d_prev = d
        return r_d + terminal, r_d, success_sub, terminal

    def episode_return(self, success, d_ms):
        s = 1.0 if success else 0.0
        return (self.a * s
                + self.b * (self.lam + (1.0 - self.lam) * s)
                * (1.0 - float(d_ms) / self.d_upper))


def g_eval(success, d_ms, success_weight=0.01, delay_weight=0.99,
           d_upper_ms=80000.0):
    """G1-E evaluation reward, logging only."""
    return (float(success_weight) * (1.0 if success else 0.0)
            + float(delay_weight) * (1.0 - float(d_ms) / float(d_upper_ms)))


def g_ref(success, d_ms, success_weight=0.2, delay_weight=0.8,
          d_upper_ms=80000.0):
    """Historical unified reference reward, logging only."""
    return (float(success_weight) * (1.0 if success else 0.0)
            + float(delay_weight) * (1.0 - float(d_ms) / float(d_upper_ms)))
