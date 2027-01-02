#!/usr/bin/env python3
"""Statistical helper functions for diagnostic 3."""
from __future__ import annotations
import numpy as np
from scipy import stats as sps


def corr_pack(x, y, seed=42, kendall_max=50000):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]; y = y[ok]; n = len(x)
    out = {"n": int(n), "pearson": None, "spearman": None, "kendall_tau_b": None, "kendall_n": 0}
    if n < 2: return out
    if np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return out
    out["pearson"] = float(np.corrcoef(x, y)[0, 1])
    try:
        out["spearman"] = float(sps.spearmanr(x, y).statistic)
    except Exception:
        out["spearman"] = None
    try:
        if n > kendall_max:
            rng = np.random.default_rng(seed); idx = rng.choice(n, size=kendall_max, replace=False)
            kt = sps.kendalltau(x[idx], y[idx])
            out["kendall_n"] = int(kendall_max); out["kendall_note"] = "subsampled fixed seed"
        else:
            kt = sps.kendalltau(x, y); out["kendall_n"] = int(n)
        out["kendall_tau_b"] = float(kt.statistic) if np.isfinite(kt.statistic) else None
    except Exception:
        out["kendall_tau_b"] = None
    return out
