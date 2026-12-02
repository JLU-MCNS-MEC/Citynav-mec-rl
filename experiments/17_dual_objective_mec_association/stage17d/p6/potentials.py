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
    val = float(-(dist / 500.0) - 0.1 * head_err - 0.05 * revisit)
    return val if math.isfinite(val) else 0.0


def terminal_phi() -> float:
    return 0.0


# ---------------------------------------------------------------------------
# P6 predictor features and frozen predictor wrappers
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "pred_dist_500", "heading_err_pi", "belief_entropy", "belief_unc_100",
    "hist_len_16", "revisit_frac", "step_200", "energy_rem",
    "lat_min_400", "lat_mean_400", "cost_min_budget", "cost_mean_budget",
    "feasible_frac",
]


def nav_features(env) -> np.ndarray:
    """Observable navigation/MEC state features for R2/R3/R4."""
    est, valid = _predicted_target(env)
    if valid:
        delta = est - np.asarray(env.pos, np.float64)
        dist = float(np.linalg.norm(delta))
        bearing = math.atan2(float(delta[1]), float(delta[0]))
        head = abs(_angle_diff(bearing, float(env.yaw))) / math.pi
    else:
        dist, head = 0.0, 0.0
    ent = unc = 0.0
    if getattr(env, "belief", None) is not None:
        try:
            ent = float(env.belief.entropy())
            unc = float(np.sqrt(np.mean(env.belief.vars)))
        except Exception:  # noqa: BLE001
            pass
    hist = getattr(env, "hist", None)
    hlen = min(len(hist[1]), 16) / 16.0 if hist is not None else 0.0
    revisit = 0.0
    if hist is not None and len(hist[1]) > 0:
        pos = np.asarray(env.pos, np.float64)
        revisit = sum(float(np.linalg.norm(np.asarray(p[:2], np.float64) - pos)) < 10.0
                      for p in hist[1]) / max(len(hist[1]), 1)
    rows = env.candidate_table()
    lats = np.asarray([r["latency"]["d_coll_ms"] for r in rows], np.float64)
    costs = np.asarray([r["service_energy_j"] for r in rows], np.float64)
    feas = np.asarray([r["feasible"] for r in rows], np.float64)
    budget = max(float(getattr(env, "energy_budget_j", 360000.0)), 1e-9)
    dmax = max(float(env.cfg.d_max_ms), 1e-9)
    vec = np.asarray([
        dist / 500.0, head, ent, unc / 100.0, hlen, revisit,
        float(getattr(env, "step_idx", 0)) / 200.0,
        float(getattr(env, "remaining_energy_j", budget)) / budget,
        float(lats.min() / dmax) if len(lats) else 0.0,
        float(lats.mean() / dmax) if len(lats) else 0.0,
        float(costs.min() / budget) if len(costs) else 0.0,
        float(costs.mean() / budget) if len(costs) else 0.0,
        float(feas.mean()) if len(feas) else 0.0,
    ], np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=1e6, neginf=-1e6)


class _Predictor:
    def __init__(self, path: Path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.mean = np.asarray(ck["mean"], np.float32)
        self.std = np.asarray(ck["std"], np.float32)
        self.kind = ck["kind"]
        import torch.nn as nn

        d_in = len(self.mean)

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(d_in, 64), nn.ReLU(),
                    nn.Linear(64, 64), nn.ReLU(),
                    nn.Linear(64, 1))

            def forward(self, x):
                return self.net(x).squeeze(-1)

        self.model = MLP()
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.metrics = ck.get("metrics", {})

    def __call__(self, feat: np.ndarray) -> float:
        import torch
        x = (np.asarray(feat, np.float32) - self.mean) / (self.std + 1e-8)
        x = np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        with torch.no_grad():
            out = float(self.model(torch.as_tensor(x[None], dtype=torch.float32))[0])
        if not math.isfinite(out):
            return 0.0
        if self.kind == "success":
            return 1.0 / (1.0 + math.exp(-max(min(out, 60.0), -60.0)))
        return out


_PREDICTOR_CACHE: dict[str, _Predictor] = {}


def _load_predictor(path: str) -> _Predictor:
    if path not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[path] = _Predictor(Path(path))
    return _PREDICTOR_CACHE[path]


def phi_from_config(env, reward_cfg: dict) -> float:
    kind = reward_cfg.get("kind", "R0")
    if kind == "R0":
        return 0.0
    if kind == "R1":
        return phi_progress(env)
    feat = nav_features(env)
    if kind in ("R2", "R4"):
        p2 = _load_predictor(reward_cfg["r2_path"])
        l_hat = p2(feat) * 200.0
    if kind in ("R3", "R4"):
        p3 = _load_predictor(reward_cfg["r3_path"])
        p_hat = p3(feat)
    if kind == "R2":
        val = float(-l_hat / 200.0)
    elif kind == "R3":
        val = float(p_hat)
    else:
        w = float(reward_cfg.get("omega", 0.5))
        val = float(w * p_hat - (1.0 - w) * l_hat / 200.0)
    return val if math.isfinite(val) else 0.0
