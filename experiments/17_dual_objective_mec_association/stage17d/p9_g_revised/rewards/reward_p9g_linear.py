"""P9-G revised reward: linear weighted success + positive delay budget.

Per-step delay-budget difference of

    F(D) = b * (1 - D / D_upper),      D_upper = 200 * 400 ms = 80000 ms

plus a terminal payout  b + a * S  at episode end.  With gamma = 1 the
episode return is exactly

    sum_t r_t = a * S + b * (1 - D / D_upper)

for every episode (success, failure, early stop or step-cap stop alike).
There is NO max/clip on D: if the environment ever reports D > D_upper the
episode return becomes negative and that is a signal of an environment bug,
not something to hide.

The historical-SR rolling window (``sr_base``) is kept ONLY because the
129-d state interface consumes it; it is never part of the reward.
"""
from __future__ import annotations

from collections import deque


class P9GLinearBudgetReward:
    def __init__(self, success_weight=0.2, delay_weight=0.8,
                 d_upper_ms=80000.0, window=100, hist=None):
        self.a = float(success_weight)
        self.b = float(delay_weight)
        if self.a < 0 or self.b < 0:
            raise ValueError("reward weights must be non-negative")
        if abs(self.a + self.b - 1.0) > 1e-9:
            raise ValueError(f"a + b must equal 1, got {self.a} + {self.b}")
        self.d_upper = float(d_upper_ms)
        if self.d_upper <= 0:
            raise ValueError("D_upper must be positive")
        self.window = int(window)
        self.hist = deque(list(hist or [])[-self.window:], maxlen=self.window)
        self.sr_base = 0.5
        self.d_prev = 0.0

    # -- state-only historical SR feature (NOT used by the reward) --------
    def begin_episode(self):
        self.sr_base = (float(sum(self.hist) / len(self.hist))
                        if self.hist else 0.5)
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    # -- reward ----------------------------------------------------------
    def F(self, d_ms):
        """Delay-budget value at cumulative delay ``d_ms`` (no clipping)."""
        return self.b * (1.0 - float(d_ms) / self.d_upper)

    def step(self, d_new, done, success):
        """Return (total, delay_sub, success_sub, terminal_extra).

        ``delay_sub`` is the positive-budget difference F(D_t)-F(D_{t-1});
        negative values merely consume the positive delay budget and are
        not an extra penalty term.  ``success_sub`` is a*S (zero until the
        terminal step in the environment) and ``terminal_extra`` is
        b + a*S on the terminal step.
        """
        d = float(d_new)
        r_d = self.F(d) - self.F(self.d_prev)
        success_sub = self.a * (1.0 if success else 0.0)
        terminal = (self.b + success_sub) if done else 0.0
        self.d_prev = d
        return r_d + terminal, r_d, success_sub, terminal


def g_ref(success, d_ms, success_weight=0.2, delay_weight=0.8,
          d_upper_ms=80000.0):
    """Unified reference reward (A weights), used for logging only."""
    return (float(success_weight) * (1.0 if success else 0.0)
            + float(delay_weight) * (1.0 - float(d_ms) / float(d_upper_ms)))


class P9GGatedLinearBudgetReward(P9GLinearBudgetReward):
    """Success-gated delay budget (2026-12-10 change).

    Episode return:
        success:  a + b * (1 - D/D_upper)      (unchanged joint objective)
        failure:  0      for ANY D              (no delay reward without success)

    Implementation keeps the stepwise budget difference
        r_t = F(D_t) - F(D_{t-1}) = -b * d_t / D_upper
    and settles at the terminal step:
        success: +b + a
        failure: +b * D / D_upper   (refund of the accumulated consumption)
    so failure episodes sum to exactly 0 and are independent of when the
    episode failed; this removes the "fail early to bank delay reward"
    incentive seen in G1-C TD3/DDPG.
    """

    def step(self, d_new, done, success):
        d = float(d_new)
        r_d = self.F(d) - self.F(self.d_prev)
        success_sub = self.a * (1.0 if success else 0.0)
        if done:
            terminal = (self.b + success_sub) if success else (self.b * d / self.d_upper)
        else:
            terminal = 0.0
        self.d_prev = d
        return r_d + terminal, r_d, success_sub, terminal
