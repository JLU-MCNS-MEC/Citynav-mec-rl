#!/usr/bin/env python3
"""Deterministic evaluation action mapping for K12-Joint-E-DDPG-A.

This module is a frozen, evaluation-only copy of the DDPG-A deterministic branch of
K12-Joint-E training code `k12_joint_e/scripts/e_train.py` (`execute_action_continuous`,
algo == "ddpg_a", explore=False).  It does NOT train, update weights, touch a replay
buffer, or add heuristic selection rules.  The smoke test in a00_audit.py cross-checks
this implementation against the original training source in an isolated subprocess.
"""
from __future__ import annotations
import math
import numpy as np
import torch

import j_action as ja
import j_nets as jn


def epsilon(ep: int, total: int = 4000) -> float:
    """Exact copy of stage17d/p6/train_p6.py epsilon schedule (recorded only; not applied when explore=False)."""
    return max(0.05, 1.0 - 0.95 * (ep - 1) / max(total - 1, 1))


def ddpg_a_deterministic_action(env, pi_net, s, meta, device, ck_cfg=None, ep=None):
    """Exact DDPG-A deterministic deployment rule.

    - Actor JointActorConditional returns 10 MEC logits, 10 per-node power raw_u (tanh),
      10 per-node bandwidth raw_u (tanh).
    - Feasible MEC mask = meta["joint_info"]["node_mask"] (joint power/bandwidth bounds
      from the environment's conditional feasibility check).
    - p = masked_softmax(logits, mask); select m_star = argmax_m p_m over legal MEC only.
    - Select u_p = raw_u_p_nodes[m_star], u_b = raw_u_b_nodes[m_star] (NOT other nodes,
      NOT averaged across nodes, NOT independent argmax of power/bandwidth).
    - Map to physical P,B with env.phys.continuous_to_physical using the selected node's
      own feasible lower bounds P_lo[m_star], B_lo[m_star] and upper bounds P_MAX_W,B_MAX_HZ.
    - No exploration noise, no epsilon branch, no gradient, no replay, no target actor.
    """
    info = meta["joint_info"]
    mask_np = np.asarray(info["node_mask"], np.float32)
    if not np.any(mask_np > 0.5):
        return None
    p_lo_np = np.asarray(info["p_lo"], np.float32)
    b_lo_np = np.asarray(info["b_lo"], np.float32)
    st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
    mk = torch.as_tensor(mask_np[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = pi_net(st)
        logits = out["logits"]
        p = jn.masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12:
            return None
        uP_nodes = out["raw_u_p_nodes"][0].detach().cpu().numpy()
        uB_nodes = out["raw_u_b_nodes"][0].detach().cpu().numpy()
        # Candidate resources (for diagnostics only; exact same formula as training code)
        P_nodes = p_lo_np + 0.5 * (uP_nodes + 1.0) * (ja.P_MAX_W - p_lo_np)
        B_nodes = b_lo_np + 0.5 * (uB_nodes + 1.0) * (ja.B_MAX_HZ - b_lo_np)
        mec = int(torch.argmax(p[0]).item())
        u_p = float(uP_nodes[mec]); u_b = float(uB_nodes[mec])
    if not bool(mask_np[mec] > 0.5):
        raise RuntimeError(f"DDPG-A selected infeasible MEC {mec} mask={mask_np.tolist()}")
    p_lo = float(p_lo_np[mec]); b_lo = float(b_lo_np[mec])
    P, B = env.phys.continuous_to_physical(u_p, u_b, {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
    cfg = ck_cfg or {}
    eps = float(epsilon(int(ep or 0), int(cfg.get("epsilon_schedule_episodes", 4000)))) if ep is not None else 0.05
    logits_list = [float(x) for x in out["logits"][0].detach().cpu().numpy()]
    prob_list = [float(x) for x in p[0].detach().cpu().numpy()]
    raw_out = {
        "exploration_uniform": False, "epsilon": eps, "deploy_epsilon": 0.0, "deterministic_mode": True,
        "logits": [round(x, 6) for x in logits_list], "masked_probabilities": prob_list,
        "feasible_mask": [int(x) for x in mask_np.tolist()], "mec": mec, "u_p": u_p, "u_b": u_b,
        "node_raw_u_p": [float(x) for x in uP_nodes], "node_raw_u_b": [float(x) for x in uB_nodes],
        "node_power_w": [float(x) for x in P_nodes], "node_bandwidth_hz": [float(x) for x in B_nodes],
        "selected_node_P_lo_w": p_lo, "selected_node_B_lo_hz": b_lo,
        "selected_node_power_w": float(P), "selected_node_bandwidth_hz": float(B),
        "selection_gap_to_second_feasible": _gap_to_second(prob_list, mask_np.tolist()),
    }
    return {"mec": mec, "P": float(P), "B": float(B), "u_P": float(u_p), "u_B": float(u_b),
            "z_p": float(u_p), "z_b": float(u_b), "logp": None, "val": None,
            "exploration_flag": False, "policy_entropy": None, "raw_policy_output": raw_out,
            "epsilon": eps, "deploy_epsilon": 0.0}


def _gap_to_second(probs, mask):
    idx = [i for i, m in enumerate(mask) if m > 0.5]
    vals = sorted([(float(probs[i]), i) for i in idx], reverse=True)
    if len(vals) < 2:
        return None
    return float(vals[0][0] - vals[1][0])


def execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, cfg, explore=True,
                              sample_record=None, eps_value=None, deterministic=False):
    """Interface compatible with eval worker. Formal evaluation always calls with explore=False."""
    if algo != "ddpg_a":
        raise ValueError(f"j_train eval shim only supports ddpg_a, got {algo}")
    if explore:
        # Formal evaluation must never take this path; keep exact training stochastic branch
        # only for smoke equivalence tests if explicitly requested.
        info = meta["joint_info"]
        mask_np = np.asarray(info["node_mask"], np.float32)
        if not np.any(mask_np > 0.5):
            return None
        p_lo_np = np.asarray(info["p_lo"], np.float32); b_lo_np = np.asarray(info["b_lo"], np.float32)
        st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
        mk = torch.as_tensor(mask_np[None], dtype=torch.float32, device=device)
        eps = float(epsilon(int(ep), int(cfg["epsilon_schedule_episodes"])))
        is_explore = bool(rng.random() < eps)
        with torch.no_grad():
            out = ag["pi"](st); p = jn.masked_softmax(out["logits"], mk)
            if float(p.sum()) < 1e-12: return None
            uP_nodes = out["raw_u_p_nodes"][0].detach().cpu().numpy()
            uB_nodes = out["raw_u_b_nodes"][0].detach().cpu().numpy()
            P_nodes = p_lo_np + 0.5 * (uP_nodes + 1.0) * (ja.P_MAX_W - p_lo_np)
            B_nodes = b_lo_np + 0.5 * (uB_nodes + 1.0) * (ja.B_MAX_HZ - b_lo_np)
            if is_explore:
                idx = np.flatnonzero(mask_np > 0.5); mec = int(rng.choice(idx))
                u_p = float(rng.uniform(-1.0, 1.0)); u_b = float(rng.uniform(-1.0, 1.0))
            else:
                mec = int(torch.argmax(p[0]).item()); u_p = float(uP_nodes[mec]); u_b = float(uB_nodes[mec])
        if not bool(mask_np[mec] > 0.5): raise RuntimeError(f"selected infeasible MEC {mec}")
        p_lo = float(p_lo_np[mec]); b_lo = float(b_lo_np[mec])
        P, B = env.phys.continuous_to_physical(u_p, u_b, {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        raw_out = {"exploration_uniform": bool(is_explore), "epsilon": eps,
                   "logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()],
                   "mec": mec, "u_p": u_p, "u_b": u_b,
                   "node_raw_u_p": [float(x) for x in uP_nodes], "node_raw_u_b": [float(x) for x in uB_nodes],
                   "node_power_w": [float(x) for x in P_nodes], "node_bandwidth_hz": [float(x) for x in B_nodes]}
        return {"mec": mec, "P": float(P), "B": float(B), "u_P": float(u_p), "u_B": float(u_b),
                "z_p": float(u_p), "z_b": float(u_b), "logp": None, "val": None,
                "exploration_flag": is_explore, "policy_entropy": None, "raw_policy_output": raw_out, "epsilon": eps}
    return ddpg_a_deterministic_action(env, ag["pi"], s, meta, device, ck_cfg=cfg, ep=ep)
