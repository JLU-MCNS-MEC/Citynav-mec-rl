#!/usr/bin/env python3
"""P6 potential functions.

R1 uses only observable navigation information: the belief-filtered predicted
target, the current heading, the recent pose history and a revisit penalty.
It never uses the true target position, future trajectory or action labels.
R2/R3/R4 will load frozen predictors once their training data is available.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _predicted_target(env) -> tuple[np.ndarray, bool]:
    if getattr(env, "belief", None) is None:
        return np.asarray(env.pos, np.float64), False
    try:
        est = np.asarray(env.belief.estimate(), np.float64)
    except Exception:  # noqa: BLE001
        return np.asarray(env.pos, np.float64), False
    if est.shape != (2,) or not np.isfinite(est).all():
        return np.asarray(env.pos, np.float64), False
    return est, True


def _angle_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return float(d)


def phi_progress(env) -> float:
    """R1: negative predicted distance - heading error - revisit penalty."""
    est, valid = _predicted_target(env)
    if not valid:
        return 0.0
    delta = est - np.asarray(env.pos, np.float64)
    dist = float(np.linalg.norm(delta))
    bearing = math.atan2(float(delta[1]), float(delta[0]))
    head_err = abs(_angle_diff(bearing, float(env.yaw))) / math.pi
    revisit = 0.0
    hist = getattr(env, "hist", None)
    if hist is not None and len(hist) > 1 and len(hist[1]) > 0:
        pos = np.asarray(env.pos, np.float64)
        near = sum(float(np.linalg.norm(np.asarray(p[:2], np.float64) - pos)) < 10.0
                   for p in hist[1])
        revisit = near / max(len(hist[1]), 1)
    return float(-(dist / 500.0) - 0.1 * head_err - 0.05 * revisit)


def phi_from_config(env, reward_cfg: dict) -> float:
    kind = reward_cfg.get("kind", "R0")
    if kind == "R0":
        return 0.0
    if kind == "R1":
        return phi_progress(env)
    raise NotImplementedError(
        f"potential {kind} requires trained R2/R3 predictors; "
        "run the predictor data collection/training step first")


def terminal_phi() -> float:
    return 0.0
