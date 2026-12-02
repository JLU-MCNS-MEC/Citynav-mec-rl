#!/usr/bin/env python3
"""P7 state designs S0/S1/S2.

S0 = original 127-d Stage-17 state.
S1 = compact MEC-association state (candidate latency/energy/compute/quality/
     feasibility + UAV energy + step budget + feasible count).
S2 = S1 + a small, directly observable navigation block (history/revisit,
     predicted target distance and heading error, belief confidence).
No predictor, no expert-score network, no visual token stream.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
for p in [REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/16_cumulative_e2e_association/p1"]:
    sys.path.insert(0, str(p))

from state17 import build_state17  # noqa: E402

S1_DIM = 10 * 5 + 3          # 53
S2_NAV_DIM = 7               # history/revisit/predicted navigation
S2_DIM = S1_DIM + S2_NAV_DIM  # 60


def _pred_target(env):
    if getattr(env, "belief", None) is None:
        return None
    try:
        e = np.asarray(env.belief.estimate(), np.float64)
        return e if e.shape == (2,) and np.isfinite(e).all() else None
    except Exception:  # noqa: BLE001
        return None


def build_s1(env) -> np.ndarray:
    rows = env.candidate_table()
    budget = max(float(getattr(env, "energy_budget_j", 360000.0)), 1e-9)
    feats = []
    for r in rows:
        feats += [
            float(r["latency"]["d_coll_ms"]) / max(float(env.cfg.d_max_ms), 1e-9),
            float(r["service_energy_j"]) / budget,
            float(env.flops_map[r["model_type"]]) / 200.0
            if getattr(env, "flops_map", None) else 0.0,
            float(getattr(env, "expert_quality", {}).get(r["model_type"], 0.0)),
            1.0 if r["feasible"] else 0.0,
        ]
    feas = sum(1 for r in rows if r["feasible"])
    out = feats + [
        float(getattr(env, "remaining_energy_j", budget)) / budget,
        float(getattr(env, "step_idx", 0)) / 200.0,
        feas / 10.0,
    ]
    return np.nan_to_num(np.asarray(out, np.float32), nan=0.0,
                         posinf=1e6, neginf=-1e6)


def build_s2(env) -> np.ndarray:
    s1 = build_s1(env)
    hist = getattr(env, "hist", None)
    hlen = min(len(hist[1]), 16) / 16.0 if hist is not None else 0.0
    turns = 0.0
    if hist is not None and len(hist[2]) > 0:
        acts = list(hist[2])
        turns = sum(1 for a in acts if a in (2, 3)) / max(len(acts), 1)
    revisit = 0.0
    if hist is not None and len(hist[1]) > 0:
        pos = np.asarray(env.pos)
        revisit = sum(float(np.linalg.norm(np.asarray(p[:2]) - pos)) < 10.0
                      for p in hist[1]) / max(len(hist[1]), 1)
    est = _pred_target(env)
    if est is None:
        dist, head = 0.0, 0.0
    else:
        d = est - np.asarray(env.pos)
        dist = float(np.linalg.norm(d)) / 500.0
        bearing = math.atan2(float(d[1]), float(d[0]))
        head = abs((bearing - float(env.yaw) + math.pi) % (2 * math.pi)
                   - math.pi) / math.pi
    ent = unc = 0.0
    if getattr(env, "belief", None) is not None:
        try:
            ent = float(env.belief.entropy()) / 5.0
            unc = float(np.sqrt(np.mean(env.belief.vars))) / 100.0
        except Exception:  # noqa: BLE001
            pass
    nav = [turns, revisit, dist, head, ent, unc, hlen]
    return np.nan_to_num(np.concatenate([s1, np.asarray(nav, np.float32)]),
                         nan=0.0, posinf=1e6, neginf=-1e6)


def build(env, cfg, space: str):
    if space == "S0":
        return build_state17(env, cfg)
    if space == "S1":
        return build_s1(env), {"feasible_mec_mask": env.masks()["feasible_mec_mask"]}
    if space == "S2":
        return build_s2(env), {"feasible_mec_mask": env.masks()["feasible_mec_mask"]}
    raise ValueError(space)


S1_NAMES = [f"node{i}_{k}" for i in range(10)
            for k in ("latency", "energy", "gflops", "quality", "feasible")]
S1_NAMES += ["uav_energy_ratio", "step_frac", "feasible_count"]
S2_NAMES = S1_NAMES + ["hist_turn_ratio", "revisit_frac", "pred_dist_500",
                       "heading_err_pi", "belief_entropy_5", "belief_unc_100",
                       "hist_len_16"]
