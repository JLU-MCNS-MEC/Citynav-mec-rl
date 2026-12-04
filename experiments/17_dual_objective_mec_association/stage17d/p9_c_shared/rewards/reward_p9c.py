"""P9-C episode-level inverse-delay rewards."""
from __future__ import annotations


class RewardP9C:
    """All reward is emitted on the terminal transition.

    C1: S + lambda*S*10000/(D+D0)
    C2: S + lambda*10000/D
    """
    def __init__(self, mode, delay_weight=0.3, d0_ms=1000.0):
        if mode not in ("c1", "c2"):
            raise ValueError(mode)
        self.mode = mode
        self.lam = float(delay_weight)
        self.d0 = float(d0_ms)

    def terminal(self, success, d_sum_ms):
        d = max(float(d_sum_ms), 1e-6)
        if self.mode == "c1":
            return (1.0 + self.lam * 10000.0 / (d + self.d0)) if success else 0.0
        # Control variable: same D0 denominator as C1; only the success gate differs.
        return (1.0 if success else 0.0) + self.lam * 10000.0 / (d + self.d0)
