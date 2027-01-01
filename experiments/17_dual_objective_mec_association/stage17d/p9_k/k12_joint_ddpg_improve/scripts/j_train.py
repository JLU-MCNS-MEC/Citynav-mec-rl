#!/usr/bin/env python3
"""K12-Joint-DDPG-Improve trainer: DDPG-C Expert-Shared Structured Critic and DDPG-D Dual-Objective Gradient Coordination.
Both start from random init seed42 and inherit DDPG-H2 (Batch64, fixed LR1e-4, hidden [256,256]) with identical
environment/action/state/reward/replay/exploration/task mapping; H2 results are reused read-only and never retrained."""
from __future__ import annotations
import argparse, copy, csv, gzip, hashlib, json, math, os, random, shutil, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_env as je
import j_nets as jn
import j_buffers as jb
import j_improve as ji
import k11_common as k11c
import k10_common as k10c
import train17c as base17
from train_p6 import epsilon as epsilon_schedule
from k11_common import make_k11_reward

ALGOS = ["ddpg_c", "ddpg_d"]
OFFLINE_SAMPLE_EPS = {500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000}
OFFLINE_PER_EP = 20
LOG_STD = None


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def set_fixed_lr(ag, lr):
    for k, v in ag.items():
        if isinstance(v, torch.optim.Optimizer):
            for g in v.param_groups:
                g["lr"] = float(lr)


def ppo_lr_for_ep(ep):
    frac = min(max((int(ep) - 1) / 3999.0, 0.0), 1.0)
    return float(5e-4 + (1e-4 - 5e-4) * frac)


def linear_lr_for_ep(ep, start, end, schedule=4000):
    frac = min(max((float(ep) - 1.0) / max(float(schedule) - 1.0, 1.0), 0.0), 1.0)
    return float(float(start) + (float(end) - float(start)) * frac)


def set_lr_by_role(ag, algo, cfg, ep):
    """Set actual optimizer param_group learning rates per K12-B route rules and return them."""
    if algo == "ppo":
        lr = ppo_lr_for_ep(ep)
        set_fixed_lr(ag, lr)
    elif algo == "sac":
        if cfg.get("lr_start") is not None and cfg.get("lr_end") is not None:
            lr = linear_lr_for_ep(ep, cfg["lr_start"], cfg["lr_end"], cfg.get("lr_schedule_episodes", 4000))
        else:
            lr = float(cfg.get("fixed_lr") or 1e-4)
        for key in ("opt_pi", "opt_q"):
            if key in ag:
                for g in ag[key].param_groups: g["lr"] = lr
        alpha_lr = float(cfg.get("alpha_lr", cfg.get("fixed_lr") or lr))
        if "opt_alpha" in ag:
            for g in ag["opt_alpha"].param_groups: g["lr"] = alpha_lr
    elif algo in ("dqn", "ddqn"):
        if cfg.get("lr_start") is not None and cfg.get("lr_end") is not None:
            lr = linear_lr_for_ep(ep, cfg["lr_start"], cfg["lr_end"], cfg.get("lr_schedule_episodes", 4000))
        else:
            lr = float(cfg.get("fixed_lr", 1e-3))
        set_fixed_lr(ag, lr)
    else:  # ddpg, td3
        lr = float(cfg.get("fixed_lr", 1e-4))
        set_fixed_lr(ag, lr)
    return read_opt_lrs(ag, algo)


def read_opt_lrs(ag, algo):
    out = {"lr_actor": None, "lr_critic": None, "lr_alpha": None}
    def first_lr(opt):
        try: return float(opt.param_groups[0]["lr"])
        except Exception: return None
    if algo == "ppo":
        out["lr_actor"] = first_lr(ag.get("opt")); out["lr_critic"] = out["lr_actor"]
    elif algo == "sac":
        out["lr_actor"] = first_lr(ag.get("opt_pi")); out["lr_critic"] = first_lr(ag.get("opt_q")); out["lr_alpha"] = first_lr(ag.get("opt_alpha"))
    elif algo in ("ddpg", "td3", "ddpg_c", "ddpg_d"):
        out["lr_actor"] = first_lr(ag.get("opt_pi")); out["lr_critic"] = first_lr(ag.get("opt_q"))
    else:
        out["lr_critic"] = first_lr(ag.get("opt")); out["lr_actor"] = out["lr_critic"]
    out["learning_rate"] = out["lr_actor"] if out["lr_actor"] is not None else out["lr_critic"]
    return out


def serialize_nstep(nstep):
    if nstep is None: return None
    buf = []
    for item in list(nstep.buf):
        buf.append({"s": np.asarray(item[0], np.float32), "m": np.asarray(item[1], np.float32), "a": int(item[2]),
                    "delay_step_ms": float(item[3]), "r_latency": float(item[4]), "terminal_comp": float(item[5]),
                    "success_term": bool(item[6]), "terminal": bool(item[7]),
                    "s2": np.asarray(item[8], np.float32), "m2": np.asarray(item[9], np.float32),
                    "reward": float(item[10]), "d_cum_ms": float(item[11]), "n_service": int(item[12])})
    return {"n": int(nstep.n), "buf": buf}


def deserialize_nstep(st, nstep):
    if not st or nstep is None: return
    for item in st.get("buf", []):
        nstep.buf.append((item["s"], item["m"], int(item["a"]), float(item["delay_step_ms"]),
                          float(item["r_latency"]), float(item["terminal_comp"]),
                          bool(item["success_term"]), bool(item["terminal"]),
                          item["s2"], item["m2"], float(item["reward"]),
                          float(item["d_cum_ms"]), int(item["n_service"])))


def make_agents(algo, device, cfg):
    h = cfg["hidden_dims"]
    if algo in ("dqn", "ddqn"):
        q = jn.QNetJoint(159, h, 240).to(device)
        qt = jn.QNetJoint(159, h, 240).to(device)
        qt.load_state_dict(q.state_dict())
        lr = float(cfg.get("lr_start", cfg.get("fixed_lr", 1e-3)))
        return {"q": q, "qt": qt, "opt": torch.optim.Adam(q.parameters(), lr=lr),
                "critic_updates": 0, "target_updates": 0}
    if algo == "ppo":
        ac = jn.JointActorCritic(159, h, n_mec=10, stochastic=True, with_value=True).to(device)
        lr = 5e-4
        return {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=lr)}
    if algo == "sac":
        ac = jn.JointActorCritic(159, h, n_mec=10, stochastic=True, with_value=False).to(device)
        q1 = jn.JointCritic(159, h, n_mec=10).to(device)
        q2 = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t = jn.JointCritic(159, h, n_mec=10).to(device)
        q2t = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        with torch.no_grad(): log_alpha.fill_(math.log(float(cfg["sac_alpha_init"])))
        lr = float(cfg.get("lr_start", cfg.get("fixed_lr", 1e-4)))
        alr = float(cfg.get("alpha_lr", cfg.get("fixed_lr", 3e-4)))
        return {"ac": ac, "q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "log_alpha": log_alpha,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
                "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr),
                "opt_alpha": torch.optim.Adam([log_alpha], lr=alr),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    if algo in ("ddpg", "td3"):
        pi = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
        pit = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
        pit.load_state_dict(pi.state_dict())
        lr = float(cfg["fixed_lr"])
        if algo == "ddpg":
            q = jn.JointCritic(159, h, n_mec=10).to(device)
            qt = jn.JointCritic(159, h, n_mec=10).to(device)
            qt.load_state_dict(q.state_dict())
            return {"pi": pi, "pit": pit, "q": q, "qt": qt,
                    "opt_q": torch.optim.Adam(q.parameters(), lr=lr),
                    "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr),
                    "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
        q1 = jn.JointCritic(159, h, n_mec=10).to(device)
        q2 = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t = jn.JointCritic(159, h, n_mec=10).to(device)
        q2t = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        return {"pi": pi, "pit": pit, "q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    if algo in ("ddpg_c", "ddpg_d"):
        pi = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
        pit = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
        pit.load_state_dict(pi.state_dict())
        lr = float(cfg["fixed_lr"])
        if algo == "ddpg_c":
            q = jn.ExpertSharedCritic(159, h, n_mec=10, n_experts=5).to(device)
            qt = jn.ExpertSharedCritic(159, h, n_mec=10, n_experts=5).to(device)
        else:
            q = jn.DualCritic(159, h, n_mec=10).to(device)
            qt = jn.DualCritic(159, h, n_mec=10).to(device)
        qt.load_state_dict(q.state_dict())
        return {"pi": pi, "pit": pit, "q": q, "qt": qt,
                "opt_q": torch.optim.Adam(q.parameters(), lr=lr),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    raise ValueError(algo)


def q_all_mec(qnet, s, p_lo, b_lo, u_p, u_b):
    """Evaluate Q(s, m, P_m(u), B_m(u)) for all 10 candidate MECs. Returns [B,10]."""
    Bsz = s.shape[0]
    P = p_lo + 0.5 * (u_p[:, None] + 1.0) * (ja.P_MAX_W - p_lo)
    Bw = b_lo + 0.5 * (u_b[:, None] + 1.0) * (ja.B_MAX_HZ - b_lo)
    pn = (P - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W)
    bn = (Bw - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ)
    pn = torch.clamp(pn, 0.0, 1.0); bn = torch.clamp(bn, 0.0, 1.0)
    s_exp = s[:, None, :].expand(Bsz, 10, s.shape[1]).reshape(Bsz * 10, s.shape[1])
    act = torch.zeros(Bsz * 10, 12, device=s.device, dtype=torch.float32)
    act[:, :10] = torch.eye(10, device=s.device, dtype=torch.float32).repeat(Bsz, 1)
    act[:, 10] = pn.reshape(-1); act[:, 11] = bn.reshape(-1)
    q = qnet(s_exp, act).reshape(Bsz, 10)
    return q


def execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, cfg, explore=True,
                              sample_record=None, eps_value=None, deterministic=False):
    """Select joint action for PPO/SAC/DDPG/TD3 from state/meta."""
    info = meta["joint_info"]
    mask_np = np.asarray(info["node_mask"], np.float32)
    if not np.any(mask_np > 0.5):
        return None
    p_lo_np = np.asarray(info["p_lo"], np.float32)
    b_lo_np = np.asarray(info["b_lo"], np.float32)
    st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
    mk = torch.as_tensor(mask_np[None], dtype=torch.float32, device=device)
    if algo == "ppo":
        out = ag["ac"](st)
        logits = out["logits"]; val = float(out["value"][0].detach())
        p = jn.masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12:
            return None
        if not explore:
            mec = int(torch.argmax(p[0]).item()); mu_p = out["mu_p"][0]; mu_b = out["mu_b"][0]
            z_p = mu_p; z_b = mu_b; u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
            logp = None
        else:
            mec = int(torch.multinomial(p[0], 1).item())
            mu_p = out["mu_p"][0]; ls_p = out["logstd_p"][0]
            mu_b = out["mu_b"][0]; ls_b = out["logstd_b"][0]
            z_p = mu_p + torch.exp(ls_p) * torch.randn_like(mu_p)
            z_b = mu_b + torch.exp(ls_b) * torch.randn_like(mu_b)
            u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
            lp_m = torch.log(p[0, mec] + 1e-12)
            # bounds scales for selected MEC
            p_lo_m = float(p_lo_np[mec]); b_lo_m = float(b_lo_np[mec])
            sp = max(0.5 * (ja.P_MAX_W - p_lo_m), 1e-12); sb = max(0.5 * (ja.B_MAX_HZ - b_lo_m), 1e-12)
            lsp = float(torch.log(torch.clamp(torch.exp(ls_p), min=1e-12)))
            # use actual logstd values (clamped in network)
            logp = float(lp_m + jn.gaussian_logprob(z_p.reshape(1), mu_p.reshape(1), ls_p.reshape(1)).item()
                         - jn.tanh_log_det_jac(u_p.reshape(1)).item() - math.log(sp)
                         + jn.gaussian_logprob(z_b.reshape(1), mu_b.reshape(1), ls_b.reshape(1)).item()
                         - jn.tanh_log_det_jac(u_b.reshape(1)).item() - math.log(sb))
        p_lo = p_lo_np[mec]; b_lo = b_lo_np[mec]
        P, B = env.phys.continuous_to_physical(float(u_p), float(u_b),
                                               {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        raw_out = {"logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()],
                   "mec": mec, "mu_p": float(out["mu_p"][0]), "mu_b": float(out["mu_b"][0]),
                   "logstd_p": float(out["logstd_p"][0]), "logstd_b": float(out["logstd_b"][0]),
                   "z_p": float(z_p), "z_b": float(z_b), "u_p": float(u_p), "u_b": float(u_b)}
        return {"mec": mec, "P": P, "B": B, "u_P": float(u_p), "u_B": float(u_b),
                "z_p": float(z_p), "z_b": float(z_b), "logp": logp, "val": val,
                "scale_p": max(0.5 * (ja.P_MAX_W - p_lo), 1e-12),
                "scale_b": max(0.5 * (ja.B_MAX_HZ - b_lo), 1e-12),
                "exploration_flag": bool(explore), "policy_entropy": None,
                "raw_policy_output": raw_out}
    if algo == "sac":
        out = ag["ac"](st)
        logits = out["logits"]; p = jn.masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12:
            return None
        if not explore:
            mec = int(torch.argmax(p[0]).item())
            mu_p = out["mu_p"][0]; mu_b = out["mu_b"][0]
            z_p = mu_p; z_b = mu_b; u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
            lp_total = None
        else:
            mec = int(torch.multinomial(p[0], 1).item())
            mu_p = out["mu_p"][0]; ls_p = out["logstd_p"][0]
            mu_b = out["mu_b"][0]; ls_b = out["logstd_b"][0]
            z_p = mu_p + torch.exp(ls_p) * torch.randn_like(mu_p)
            z_b = mu_b + torch.exp(ls_b) * torch.randn_like(mu_b)
            u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
            p_lo_m = float(p_lo_np[mec]); b_lo_m = float(b_lo_np[mec])
            sp = max(0.5 * (ja.P_MAX_W - p_lo_m), 1e-12); sb = max(0.5 * (ja.B_MAX_HZ - b_lo_m), 1e-12)
            lp = (torch.log(p[0, mec] + 1e-12)
                  + jn.gaussian_logprob(z_p.reshape(1), mu_p.reshape(1), ls_p.reshape(1)).reshape(())
                  - jn.tanh_log_det_jac(u_p.reshape(1)).reshape(()) - math.log(sp)
                  + jn.gaussian_logprob(z_b.reshape(1), mu_b.reshape(1), ls_b.reshape(1)).reshape(())
                  - jn.tanh_log_det_jac(u_b.reshape(1)).reshape(()) - math.log(sb))
            lp_total = float(lp.detach())
        p_lo = p_lo_np[mec]; b_lo = b_lo_np[mec]
        P, B = env.phys.continuous_to_physical(float(u_p), float(u_b),
                                               {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        raw_out = {"logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()],
                   "mec": mec, "mu_p": float(out["mu_p"][0]), "mu_b": float(out["mu_b"][0]),
                   "logstd_p": float(out["logstd_p"][0]), "logstd_b": float(out["logstd_b"][0]),
                   "z_p": float(z_p), "z_b": float(z_b), "u_p": float(u_p), "u_b": float(u_b)}
        return {"mec": mec, "P": P, "B": B, "u_P": float(u_p), "u_B": float(u_b),
                "z_p": float(z_p), "z_b": float(z_b), "logp": lp_total, "val": None,
                "exploration_flag": bool(explore), "policy_entropy": None,
                "raw_policy_output": raw_out}
    # ddpg / td3 deterministic actor with epsilon exploration
    eps = float(epsilon_schedule(ep, int(cfg["epsilon_schedule_episodes"])))
    is_explore = bool(explore and (rng.random() < eps))
    if is_explore:
        idx = np.flatnonzero(mask_np > 0.5)
        mec = int(rng.choice(idx))
        u_p = float(rng.uniform(-1.0, 1.0)); u_b = float(rng.uniform(-1.0, 1.0))
        raw_out = {"exploration_uniform": True, "epsilon": eps, "u_p": u_p, "u_b": u_b, "mec": mec}
    else:
        out = ag["pi"](st)
        p = jn.masked_softmax(out["logits"], mk)
        if float(p.sum()) < 1e-12:
            return None
        mec = int(torch.argmax(p[0]).item())
        u_p = float(out["raw_u_p"][0].detach()); u_b = float(out["raw_u_b"][0].detach())
        raw_out = {"logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()],
                   "mec": mec, "u_p": u_p, "u_b": u_b, "epsilon": eps}
    p_lo = p_lo_np[mec]; b_lo = b_lo_np[mec]
    P, B = env.phys.continuous_to_physical(u_p, u_b, {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
    # Numeric boundary guard (DDPG-C/D only): env.joint_node_info stores conditional bounds as float32;
    # at an exact corner (u_p,u_b -> -1) float32 rounding can put the mapped action a few 1e-6 ms past
    # the hard deadline computed in float64. Re-map with exact float64 bounds from env.phys.node_bounds
    # (identical formula/contract; only avoids float rounding infeasibility). No reward/mask/semantics change.
    if algo in ("ddpg_c", "ddpg_d") and env is not None:
        try:
            info_diag = meta["joint_info"]
            dist_m = float(np.asarray(info_diag["distances_m"])[mec])
            mt_m = list(info_diag["model_types"])[mec]
            rem_m = float(info_diag["remaining_energy_j"])
            eb = env.phys.node_bounds(dist_m, mt_m, rem_m)
            if eb.get("feasible"):
                g_lin = float(eb["channel_gain_linear"])
                ok_exact = bool(env.phys.feasible_pred(g_lin, mt_m, P, B, rem_m)) and P >= float(eb["P_lo"]) - 1e-12 and B >= float(eb["B_lo"]) - 1e-6
                if not ok_exact:
                    P0, B0 = P, B
                    P2, B2 = env.phys.continuous_to_physical(float(u_p), float(u_b), eb)
                    P3, B3 = P2, B2
                    if not env.phys.feasible_pred(g_lin, mt_m, P3, B3, rem_m):
                        for kexp in range(1, 10):
                            epsm = 10.0 ** (-kexp)
                            P4 = min(ja.P_MAX_W, max(float(eb["P_lo"]), P2) * (1.0 + epsm) + 1e-12)
                            B4 = min(ja.B_MAX_HZ, max(float(eb["B_lo"]), B2) * (1.0 + epsm) + 1e-3)
                            if env.phys.feasible_pred(g_lin, mt_m, P4, B4, rem_m):
                                P3, B3 = P4, B4; break
                    if not env.phys.feasible_pred(g_lin, mt_m, P3, B3, rem_m):
                        P3, B3 = ja.P_MAX_W, ja.B_MAX_HZ
                    P, B = P3, B3
                    raw_out["numeric_bound_fallback"] = True
                    raw_out["numeric_bound_detail"] = {"P_float32_mapped": float(P0), "B_float32_mapped": float(B0), "P_final": float(P), "B_final": float(B),
                                                       "exact_p_lo": float(eb["P_lo"]), "exact_b_lo": float(eb["B_lo"])}
        except Exception as e:
            raw_out["numeric_bound_guard_error"] = f"{type(e).__name__}: {e}"
    return {"mec": mec, "P": P, "B": B, "u_P": u_p, "u_B": u_b,
            "z_p": u_p, "z_b": u_b, "logp": None, "val": None,
            "exploration_flag": is_explore, "policy_entropy": None,
            "raw_policy_output": raw_out, "epsilon": eps}


def execute_action_discrete(env, algo, ag, s, meta, device, rng, ep, cfg, explore=True):
    info = meta["joint_info"]
    mask240, lat, eng, rows = env.discrete_joint_mask(info)
    if not np.any(mask240 > 0.5):
        return None, None, mask240
    eps = float(epsilon_schedule(ep, int(cfg["epsilon_schedule_episodes"])))
    is_explore = bool(explore and (rng.random() < eps))
    if is_explore:
        idx = np.flatnonzero(mask240 > 0.5)
        a = int(rng.choice(idx)); qval = None
    else:
        st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            q = ag["q"](st)[0].detach().cpu().numpy()
        qm = np.where(mask240 > 0.5, q, -1e18)
        a = int(np.argmax(qm)); qval = float(q[a])
    m, pi, bi = ja.decode_joint_action(a)
    P = ja.P_SET_W[pi]; B = ja.B_SET_HZ[bi]
    u_p, u_b = ja.global_physical_to_norm(P, B)
    raw_out = {"action_id": a, "mec": m, "power_index": pi, "bandwidth_index": bi,
               "power_set_index": pi, "bandwidth_set_index": bi,
               "q_selected": qval, "epsilon": eps, "exploration": is_explore}
    act = {"mec": m, "P": P, "B": B, "u_P": float(u_p), "u_B": float(u_b),
           "exploration_flag": is_explore, "policy_entropy": None,
           "raw_policy_output": raw_out, "action_id": a, "epsilon": eps,
           "discrete_mask240": mask240, "discrete_latency": lat, "discrete_energy": eng}
    return act, a, mask240


def resource_episode_stats(joint_steps, env, algo):
    n = len(joint_steps)
    out = {"resource_n_steps": int(n)}
    if n == 0:
        for k in ["mean_power_w", "std_power_w", "min_power_w", "max_power_w",
                  "mean_bandwidth_hz", "std_bandwidth_hz", "min_bandwidth_hz", "max_bandwidth_hz",
                  "power_sat95", "bandwidth_sat95", "joint_sat95", "power_sat90", "bandwidth_sat90",
                  "joint_sat90", "power_sat99", "bandwidth_sat99", "joint_sat99",
                  "power_exact_max", "bandwidth_exact_max", "joint_exact_max",
                  "norm_power_ge95", "norm_bandwidth_ge95", "norm_joint_ge95",
                  "mean_uplink_rate_bps", "mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms", "mean_service_latency_ms", "mean_transmission_energy_j",
                  "mean_hovering_energy_j", "mean_total_service_energy_j", "resource_constraint_active_ratio",
                  "projection_flag_ratio", "mean_p_lo_w", "mean_b_lo_hz"]:
            out[k] = None
        for q in (10, 25, 50, 75, 90, 95):
            out[f"power_p{q}_w"] = None; out[f"bandwidth_p{q}_hz"] = None
        out.update({"mec_selection_counts": {}, "expert_selection_counts": {},
                    "max_node_share": None, "node_entropy_norm": None,
                    "max_expert_share": None, "expert_entropy_norm": None})
        return out
    P = np.asarray([r["selected_power_w"] for r in joint_steps], np.float64)
    B = np.asarray([r["selected_bandwidth_hz"] for r in joint_steps], np.float64)
    UP = np.asarray([r["normalized_power_action"] for r in joint_steps], np.float64)
    UB = np.asarray([r["normalized_bandwidth_action"] for r in joint_steps], np.float64)
    cfg = ja
    out.update({
        "mean_power_w": float(np.mean(P)), "std_power_w": float(np.std(P, ddof=1)) if n > 1 else 0.0,
        "min_power_w": float(np.min(P)), "max_power_w": float(np.max(P)),
        "mean_bandwidth_hz": float(np.mean(B)), "std_bandwidth_hz": float(np.std(B, ddof=1)) if n > 1 else 0.0,
        "min_bandwidth_hz": float(np.min(B)), "max_bandwidth_hz": float(np.max(B)),
        "power_sat95": float(np.mean(P >= 0.95 * ja.P_MAX_W)),
        "bandwidth_sat95": float(np.mean(B >= 0.95 * ja.B_MAX_HZ)),
        "joint_sat95": float(np.mean((P >= 0.95 * ja.P_MAX_W) & (B >= 0.95 * ja.B_MAX_HZ))),
        "power_sat90": float(np.mean(P >= 0.90 * ja.P_MAX_W)),
        "bandwidth_sat90": float(np.mean(B >= 0.90 * ja.B_MAX_HZ)),
        "joint_sat90": float(np.mean((P >= 0.90 * ja.P_MAX_W) & (B >= 0.90 * ja.B_MAX_HZ))),
        "power_sat99": float(np.mean(P >= 0.99 * ja.P_MAX_W)),
        "bandwidth_sat99": float(np.mean(B >= 0.99 * ja.B_MAX_HZ)),
        "joint_sat99": float(np.mean((P >= 0.99 * ja.P_MAX_W) & (B >= 0.99 * ja.B_MAX_HZ))),
        "power_exact_max": float(np.mean(np.isclose(P, ja.P_MAX_W, atol=1e-9))),
        "bandwidth_exact_max": float(np.mean(np.isclose(B, ja.B_MAX_HZ, atol=1.0))),
        "joint_exact_max": float(np.mean(np.isclose(P, ja.P_MAX_W, atol=1e-9) & np.isclose(B, ja.B_MAX_HZ, atol=1.0))),
        "norm_power_ge95": float(np.mean((UP + 1.0) / 2.0 >= 0.95)),
        "norm_bandwidth_ge95": float(np.mean((UB + 1.0) / 2.0 >= 0.95)),
        "norm_joint_ge95": float(np.mean(((UP + 1.0) / 2.0 >= 0.95) & ((UB + 1.0) / 2.0 >= 0.95))),
        "mean_uplink_rate_bps": float(np.mean([r["uplink_rate_bps"] for r in joint_steps])),
        "mean_uplink_latency_ms": float(np.mean([r["uplink_latency_ms"] for r in joint_steps])),
        "mean_mec_inference_latency_ms": float(np.mean([r["MEC_inference_latency_ms"] for r in joint_steps])),
        "mean_uav_encoding_latency_ms": float(np.mean([r["UAV_compute_latency_ms"] for r in joint_steps])),
        "mean_service_latency_ms": float(np.mean([r["service_latency_ms"] for r in joint_steps])),
        "mean_transmission_energy_j": float(np.mean([r["transmission_energy_j"] for r in joint_steps])),
        "mean_hovering_energy_j": float(np.mean([r["hovering_energy_j"] for r in joint_steps])),
        "mean_total_service_energy_j": float(np.mean([r["total_service_energy_j"] for r in joint_steps])),
        "resource_constraint_active_ratio": float(np.mean([r["resource_constraint_active"] for r in joint_steps])),
        "projection_flag_ratio": float(np.mean([r["projection_flag"] for r in joint_steps])),
        "mean_p_lo_w": float(np.mean([r["feasible_power_bounds"][0] for r in joint_steps])),
        "mean_b_lo_hz": float(np.mean([r["feasible_bandwidth_bounds"][0] for r in joint_steps])),
    })
    for q in (10, 25, 50, 75, 90, 95):
        out[f"power_p{q}_w"] = float(np.percentile(P, q))
        out[f"bandwidth_p{q}_hz"] = float(np.percentile(B, q))
    node_counts = np.zeros(10, np.int64); expert_counts = {k: 0 for k in k11c.EXPERT_ORDER}
    for r in joint_steps:
        node_counts[int(r["selected_mec"])] += 1
        expert_counts[str(r["selected_expert"])] += 1
    def conc(counts):
        c = np.asarray(list(counts), np.float64); tot = c.sum()
        if tot <= 0: return {}, 0.0, 0.0
        share = c / tot; mx = float(share.max())
        nz = share[share > 0]
        H = float(-(nz * np.log(nz)).sum()); Hn = H / math.log(len(c)) if len(c) > 1 else 0.0
        return {str(i): int(cnt) for i, cnt in enumerate(c)}, mx, Hn
    ncd, nmax, nent = conc(node_counts)
    ecd, emax, eent = conc([expert_counts[k] for k in k11c.EXPERT_ORDER])
    out.update({"mec_selection_counts": ncd, "expert_selection_counts": expert_counts,
                "max_node_share": nmax, "node_entropy_norm": nent,
                "max_expert_share": emax, "expert_entropy_norm": eent,
                "mec_node_selection_entropy_raw": (nent * math.log(10.0)) if nent is not None else None})
    return out


def write_step_record(fh, step, ep, task_id, algo, reward, done, success):
    rec = dict(step)
    rec["episode"] = int(ep); rec["task_id"] = str(task_id); rec["algorithm"] = algo
    rec["reward"] = float(reward); rec["terminal"] = bool(done)
    rec["success"] = bool(success) if done else None
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---- algorithm updates ----
def update_ppo(ag, buf, device, cfg, gamma=1.0, gae_lambda=0.99):
    n = len(buf)
    if n == 0: return {}, False
    S = torch.as_tensor(np.asarray(buf.s, np.float32), device=device)
    M = torch.as_tensor(np.asarray(buf.mask, np.float32), device=device)
    MEC = torch.as_tensor(np.asarray(buf.mec, np.int64), dtype=torch.long, device=device)
    ZP = torch.as_tensor(np.asarray(buf.z_p, np.float32), device=device)
    ZB = torch.as_tensor(np.asarray(buf.z_b, np.float32), device=device)
    UP = torch.as_tensor(np.asarray(buf.u_p, np.float32), device=device)
    UB = torch.as_tensor(np.asarray(buf.u_b, np.float32), device=device)
    LSP = torch.as_tensor(np.asarray(buf.log_scale_p, np.float32), device=device)
    LSB = torch.as_tensor(np.asarray(buf.log_scale_b, np.float32), device=device)
    LOGP = torch.as_tensor(np.asarray(buf.logp, np.float32), device=device)
    VAL = torch.as_tensor(np.asarray(buf.val, np.float32), device=device)
    R = torch.as_tensor(np.asarray(buf.r, np.float32), device=device)
    DONE = torch.as_tensor(np.asarray(buf.done, np.float32), device=device)
    S2 = torch.as_tensor(np.asarray(buf.s2, np.float32), device=device)
    # GAE chunks
    chunks = []; start = 0
    for i in range(1, n + 1):
        if i == n or buf.done[i - 1]:
            chunks.append((start, i)); start = i
    adv = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        last = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            if buf.done[t]:
                v_next = 0.0
            elif t == a1 - 1:
                with torch.no_grad():
                    out2 = ag["ac"](S2[t:t + 1])
                    v_next = float(out2["value"][0].item())
            else:
                v_next = float(VAL[t + 1].item())
            delta = float(R[t].item()) + gamma * (1.0 - float(DONE[t].item())) * v_next - float(VAL[t].item())
            last = delta + gamma * gae_lambda * (1.0 - float(DONE[t].item())) * last
            adv[t] = last
    if not np.all(np.isfinite(adv)):
        raise FloatingPointError("nonfinite PPO advantage")
    returns = torch.as_tensor(adv + VAL.detach().cpu().numpy(), device=device, dtype=torch.float32)
    adv_t = torch.as_tensor(adv, device=device, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
    adv_t = torch.clamp(adv_t, -10.0, 10.0)
    mb = int(cfg.get("ppo_minibatch", 128))
    clip = float(cfg.get("ppo_clip", 0.2)); ent_coef = float(cfg.get("ppo_entropy", 0.001))
    epochs = int(cfg.get("ppo_epochs", 4)); target_kl = float(cfg.get("ppo_target_kl", 0.02))
    last = {}; kls_all = []
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        kls = []; losses = []
        for i in range(0, n, mb):
            idx = perm[i:i + mb]
            out = ag["ac"](S[idx])
            p = jn.masked_softmax(out["logits"], M[idx])
            lp_m = torch.log(p.gather(1, MEC[idx, None]).squeeze(1) + 1e-12)
            lp_p = jn.gaussian_logprob(ZP[idx], out["mu_p"], out["logstd_p"]) - jn.tanh_log_det_jac(UP[idx]) - LSP[idx]
            lp_b = jn.gaussian_logprob(ZB[idx], out["mu_b"], out["logstd_b"]) - jn.tanh_log_det_jac(UB[idx]) - LSB[idx]
            logp = lp_m + lp_p + lp_b
            ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
            surr1 = ratio * adv_t[idx]
            ratio_clip = torch.clamp(ratio, 1 - clip, 1 + clip)
            surr2 = ratio_clip * adv_t[idx]
            ent_m = -(p * torch.log(p + 1e-12)).sum(1)
            ent_p = jn.continuous_entropy_proxy(UP[idx], out["logstd_p"])
            ent_b = jn.continuous_entropy_proxy(UB[idx], out["logstd_b"])
            ent_total = ent_m + ent_p + ent_b
            loss_pi = -torch.min(surr1, surr2).mean() - ent_coef * ent_total.mean()
            loss_v = F.mse_loss(out["value"], returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss")
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad(); loss.backward()
            gn = jn.grad_norm(ag["ac"].parameters())
            if not math.isfinite(gn):
                ag["opt"].zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
            ag["opt"].step()
            with torch.no_grad():
                kl = ((ratio - 1.0) - torch.log(ratio)).mean()
                clip_frac = ((ratio - 1.0).abs() > clip).float().mean()
                ratio_mean = float(ratio.mean()); ratio_std = float(ratio.std(unbiased=False))
                ent_m_m = float(ent_m.mean()); ent_p_m = float(ent_p.mean()); ent_b_m = float(ent_b.mean())
            kls.append(float(kl)); losses.append(float(loss.detach()))
            last = {"loss_pi": float(loss_pi.detach()), "loss_v": float(loss_v.detach()),
                    "loss": float(loss.detach()), "grad_pi": float(gn),
                    "approx_kl": float(kl), "clip_frac": float(clip_frac),
                    "policy_entropy": float(ent_total.mean().detach()),
                    "mec_entropy": ent_m_m, "power_entropy": ent_p_m, "bandwidth_entropy": ent_b_m,
                    "ratio_mean": ratio_mean, "ratio_std": ratio_std,
                    "learning_rate": lr_now, "ppo_epochs_done": epoch + 1,
                    "target_kl_early_stop": False, "explained_variance": float(
                        1.0 - torch.var(returns[idx] - out["value"].detach(), unbiased=False) /
                        (torch.var(returns[idx], unbiased=False) + 1e-12))}
        kls_all += kls
        if kls and float(np.mean(kls)) > 1.5 * target_kl:
            last["target_kl_early_stop"] = True
            break
    buf.clear()
    last["approx_kl"] = float(np.mean(kls_all)) if kls_all else last.get("approx_kl")
    return last, True


def update_sac(ag, batch, device, cfg):
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; d = batch["d"]
    gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    log_alpha_pre = float(ag["log_alpha"].detach().item()); alpha_pre = math.exp(log_alpha_pre)
    alpha = ag["log_alpha"].detach().exp()
    # --- target V(s') ---
    with torch.no_grad():
        out2 = ag["ac"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        z2p = out2["mu_p"] + torch.exp(out2["logstd_p"]) * torch.randn_like(out2["mu_p"])
        z2b = out2["mu_b"] + torch.exp(out2["logstd_b"]) * torch.randn_like(out2["mu_b"])
        u2p = torch.tanh(z2p); u2b = torch.tanh(z2b)
        lpz_p = jn.gaussian_logprob(z2p, out2["mu_p"], out2["logstd_p"])
        lpz_b = jn.gaussian_logprob(z2b, out2["mu_b"], out2["logstd_b"])
        jac = jn.tanh_log_det_jac(u2p) + jn.tanh_log_det_jac(u2b)
        sp2 = torch.clamp(0.5 * (ja.P_MAX_W - p_lo2), min=1e-12)
        sb2 = torch.clamp(0.5 * (ja.B_MAX_HZ - b_lo2), min=1e-12)
        logq_m2 = (lpz_p[:, None] + lpz_b[:, None] - jac[:, None]
                   - torch.log(sp2) - torch.log(sb2))
        logp_m2 = torch.log(p2 + 1e-12)
        qmin2_all = torch.min(q_all_mec(ag["q1t"], s2, p_lo2, b_lo2, u2p, u2b),
                              q_all_mec(ag["q2t"], s2, p_lo2, b_lo2, u2p, u2b))
        v2_m = qmin2_all - alpha * (logp_m2 + logq_m2)
        v2 = (p2 * v2_m).sum(1)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        tgt = r + gamma * torch.where(live, v2, torch.zeros_like(v2))
    # --- critic ---
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    q1 = ag["q1"](s, act_vec); q2 = ag["q2"](s, act_vec)
    lq1 = F.smooth_l1_loss(q1, tgt); lq2 = F.smooth_l1_loss(q2, tgt)
    loss_q = lq1 + lq2
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = jn.grad_norm(list(ag["q1"].parameters()) + list(ag["q2"].parameters()))
    if not math.isfinite(gn_q):
        raise FloatingPointError("nonfinite SAC critic grad")
    torch.nn.utils.clip_grad_norm_(list(ag["q1"].parameters()) + list(ag["q2"].parameters()),
                                   float(cfg.get("sac_critic_clip", 1.0)))
    ag["opt_q"].step()
    # --- actor ---
    out = ag["ac"](s)
    p = jn.masked_softmax(out["logits"], mask)
    z_p = out["mu_p"] + torch.exp(out["logstd_p"]) * torch.randn_like(out["mu_p"])
    z_b = out["mu_b"] + torch.exp(out["logstd_b"]) * torch.randn_like(out["mu_b"])
    u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
    lpz_p = jn.gaussian_logprob(z_p, out["mu_p"], out["logstd_p"])
    lpz_b = jn.gaussian_logprob(z_b, out["mu_b"], out["logstd_b"])
    jac = jn.tanh_log_det_jac(u_p) + jn.tanh_log_det_jac(u_b)
    sp = torch.clamp(0.5 * (ja.P_MAX_W - p_lo), min=1e-12)
    sb = torch.clamp(0.5 * (ja.B_MAX_HZ - b_lo), min=1e-12)
    logq_m = lpz_p[:, None] + lpz_b[:, None] - jac[:, None] - torch.log(sp) - torch.log(sb)
    logp_m = torch.log(p + 1e-12)
    qmin_all = torch.min(q_all_mec(ag["q1"], s, p_lo, b_lo, u_p, u_b),
                         q_all_mec(ag["q2"], s, p_lo, b_lo, u_p, u_b))
    loss_pi = (p * (alpha * (logp_m + logq_m) - qmin_all)).sum(1).mean()
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    gn_pi = jn.grad_norm(ag["ac"].parameters())
    if not math.isfinite(gn_pi):
        raise FloatingPointError("nonfinite SAC actor grad")
    torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
    ag["opt_pi"].step()
    # --- temperature / entropy logging ---
    with torch.no_grad():
        out_e = ag["ac"](s)
        pe = jn.masked_softmax(out_e["logits"], mask)
        ent_m = -(pe * torch.log(pe + 1e-12)).sum(1)
        uep = torch.tanh(out_e["mu_p"]); ueb = torch.tanh(out_e["mu_b"])
        ent_p = jn.continuous_entropy_proxy(uep, out_e["logstd_p"])
        ent_b = jn.continuous_entropy_proxy(ueb, out_e["logstd_b"])
        ent_total = ent_m + ent_p + ent_b
        k = mask.sum(1)
        h_target = float(cfg["sac_eta"]) * (torch.log(k.clamp(min=1.0)) + 2.0 * math.log(2.0))
        valid = k > 0.5
        alpha_lo = float(cfg["sac_alpha_min"]); alpha_hi = float(cfg["sac_alpha_max"])
    loss_alpha_val = None; clamped_low = False; clamped_high = False
    if bool(valid.any()) and cfg["sac_auto_alpha"]:
        loss_alpha = (ag["log_alpha"] * (ent_total.detach() - h_target))[valid].mean()
        ag["opt_alpha"].zero_grad(); loss_alpha.backward(); ag["opt_alpha"].step()
        with torch.no_grad():
            pre = float(ag["log_alpha"].item())
            lo = math.log(alpha_lo); hi = math.log(alpha_hi)
            clamped_low = bool(pre < lo); clamped_high = bool(pre > hi)
            ag["log_alpha"].clamp_(lo, hi)
            loss_alpha_val = float(loss_alpha.detach())
    alpha_post = float(ag["log_alpha"].detach().exp().item())
    jn.soft_update(ag["q1t"], ag["q1"], tau); jn.soft_update(ag["q2t"], ag["q2"], tau)
    ag["critic_updates"] += 1
    return {
        "loss_q": float(loss_q.detach()), "loss_q1": float(lq1.detach()), "loss_q2": float(lq2.detach()),
        "loss_pi": float(loss_pi.detach()), "loss_alpha": loss_alpha_val,
        "grad_q": float(gn_q), "grad_pi": float(gn_pi),
        "alpha": alpha_post, "alpha_pre": alpha_pre, "log_alpha": float(ag["log_alpha"].detach().item()),
        "alpha_clamp_low": bool(clamped_low), "alpha_clamp_high": bool(clamped_high),
        "alpha_bound_hit": bool(clamped_low or clamped_high),
        "alpha_min": float(cfg["sac_alpha_min"]), "alpha_max": float(cfg["sac_alpha_max"]),
        "sac_eta": float(cfg["sac_eta"]), "sac_target_entropy_coef": float(cfg["sac_eta"]),
        "mec_entropy": float(ent_m.mean()), "power_entropy": float(ent_p.mean()),
        "bandwidth_entropy": float(ent_b.mean()),
        "entropy": float(ent_total.mean()), "total_entropy": float(ent_total.mean()),
        "sac_target_entropy": float(h_target.mean()),
        "entropy_gap": float((ent_total - h_target).mean()),
        "entropy_regularization_term": float((alpha_post * ent_total.mean()).item()),
        "mean_entropy_bonus": float((alpha_post * ent_total.mean()).item()),
        "mean_env_reward": float(r.mean()), "mean_bellman_target": float(tgt.mean()),
        "mean_q1": float(q1.detach().mean()), "mean_q2": float(q2.detach().mean()),
        "q_value": float(qmin_all.detach().mean()), "critic_td_error": float((q1.detach() - tgt).abs().mean()),
        "actor_max_prob": float(p.max(1).values.mean()),
        "feasible_action_count_mean": float(k.mean()),
        "critic_updates": int(ag["critic_updates"]),
    }


def update_ddpg(ag, batch, device, cfg):
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; d = batch["d"]; gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        a2 = torch.argmax(jn.masked_softmax(out2["logits"], mask2), 1)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1)
        b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (out2["raw_u_p"] + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (out2["raw_u_b"] + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = jn.make_action_vector_onehot(a2, pn2, bn2)
        qn = ag["qt"](s2, act2)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        tgt = r + gamma * torch.where(live, qn, torch.zeros_like(qn))
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    q = ag["q"](s, act_vec)
    loss_q = F.smooth_l1_loss(q, tgt)
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = jn.grad_norm(ag["q"].parameters())
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite DDPG critic grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), 1.0); ag["opt_q"].step()
    out = ag["pi"](s)
    p = jn.masked_softmax(out["logits"], mask)
    u_p = out["raw_u_p"]; u_b = out["raw_u_b"]
    q_all = q_all_mec(ag["q"], s, p_lo, b_lo, u_p, u_b)
    loss_pi = -(q_all * p).sum(1).mean()
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    gn_pi = jn.grad_norm(ag["pi"].parameters())
    if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite DDPG actor grad")
    torch.nn.utils.clip_grad_norm_(ag["pi"].parameters(), 1.0); ag["opt_pi"].step()
    jn.soft_update(ag["qt"], ag["q"], tau); jn.soft_update(ag["pit"], ag["pi"], tau)
    ag["critic_updates"] += 1; ag["actor_updates"] += 1
    return {"loss_q": float(loss_q.detach()), "loss_pi": float(loss_pi.detach()),
            "grad_q": float(gn_q), "grad_pi": float(gn_pi),
            "mean_q": float(q.detach().mean()), "mean_target_q": float(tgt.mean()),
            "td_error": float((q.detach() - tgt).abs().mean()),
            "td_error_abs_mean": float((q.detach() - tgt).abs().mean()),
            "td_error_signed_mean": float((q.detach() - tgt).mean()),
            "batch_size_actual": int(s.shape[0]),
            "actor_max_prob": float(p.max(1).values.mean()),
            "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
            "critic_updates": ag["critic_updates"], "actor_updates": ag["actor_updates"],
            "target_updates": ag["target_updates"]}


def update_td3(ag, batch, device, cfg):
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; d = batch["d"]; gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        live = (mask2.sum(1) > 0.5) & (d < 0.5)
        a2 = torch.zeros(s2.shape[0], dtype=torch.long, device=device)
        if bool(live.any()):
            a2[live] = torch.multinomial(p2[live], 1).squeeze(1)
        noise_std = float(cfg.get("target_noise_std", 0.2)); noise_clip = float(cfg.get("target_noise_clip", 0.5))
        n2p = torch.clamp(torch.randn_like(out2["raw_u_p"]) * noise_std, -noise_clip, noise_clip)
        n2b = torch.clamp(torch.randn_like(out2["raw_u_b"]) * noise_std, -noise_clip, noise_clip)
        u2p = torch.clamp(out2["raw_u_p"] + n2p, -1.0, 1.0)
        u2b = torch.clamp(out2["raw_u_b"] + n2b, -1.0, 1.0)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1)
        b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (u2p + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (u2b + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = jn.make_action_vector_onehot(a2, pn2, bn2)
        qn = torch.min(ag["q1t"](s2, act2), ag["q2t"](s2, act2))
        qn = torch.where(live, qn, torch.zeros_like(qn))
        tgt = r + gamma * torch.where(d < 0.5, qn, torch.zeros_like(qn))
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    q1 = ag["q1"](s, act_vec); q2 = ag["q2"](s, act_vec)
    lq1 = F.smooth_l1_loss(q1, tgt); lq2 = F.smooth_l1_loss(q2, tgt)
    loss_q = lq1 + lq2
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = jn.grad_norm(list(ag["q1"].parameters()) + list(ag["q2"].parameters()))
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite TD3 critic grad")
    torch.nn.utils.clip_grad_norm_(list(ag["q1"].parameters()) + list(ag["q2"].parameters()), 1.0)
    ag["opt_q"].step()
    ag["critic_updates"] += 1
    outm = {"loss_q": float(loss_q.detach()), "loss_q1": float(lq1.detach()), "loss_q2": float(lq2.detach()),
            "grad_q": float(gn_q), "critic_updates": int(ag["critic_updates"]),
            "actor_updated_this_step": False}
    if ag["critic_updates"] % int(cfg.get("policy_delay", 2)) == 0:
        out = ag["pi"](s)
        p = jn.masked_softmax(out["logits"], mask)
        u_p = out["raw_u_p"]; u_b = out["raw_u_b"]
        qmin_all = torch.min(q_all_mec(ag["q1"], s, p_lo, b_lo, u_p, u_b),
                             q_all_mec(ag["q2"], s, p_lo, b_lo, u_p, u_b))
        loss_pi = -(qmin_all * p).sum(1).mean()
        ag["opt_pi"].zero_grad(); loss_pi.backward()
        gn_pi = jn.grad_norm(ag["pi"].parameters())
        if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite TD3 actor grad")
        torch.nn.utils.clip_grad_norm_(ag["pi"].parameters(), 1.0); ag["opt_pi"].step()
        jn.soft_update(ag["pit"], ag["pi"], tau)
        jn.soft_update(ag["q1t"], ag["q1"], tau); jn.soft_update(ag["q2t"], ag["q2"], tau)
        ag["actor_updates"] += 1; ag["target_updates"] += 1
        outm.update({"loss_pi": float(loss_pi.detach()), "grad_pi": float(gn_pi),
                     "actor_updated_this_step": True, "actor_max_prob": float(p.max(1).values.mean()),
                     "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
                     "mean_target_q": float(tgt.mean())})
    outm.update({"actor_updates": int(ag["actor_updates"]), "target_updates": int(ag["target_updates"])})
    return outm


def dqn_target_values(q_on_next, q_target_next, m2, r, d, gamma=1.0, is_ddqn=True):
    with torch.no_grad():
        live = (d < 0.5) & (m2.sum(1) > 0.5)
        if is_ddqn:
            astar = q_on_next.masked_fill(m2 < 0.5, -1e18).argmax(1)
            nxt = q_target_next.gather(1, astar[:, None]).squeeze(1)
        else:
            nxt = q_target_next.masked_fill(m2 < 0.5, -1e18).max(1).values
        return r + float(gamma) * torch.where(live, nxt, torch.zeros_like(nxt))


def update_dqn(ag, replay, device, cfg, is_ddqn):
    s, m, a, r, s2, m2, d = replay.sample(int(cfg.get("batch", cfg.get("batch_size"))), device)
    q_on_next = ag["q"](s2)
    q_target_next = ag["qt"](s2)
    tgt = dqn_target_values(q_on_next, q_target_next, m2, r, d, cfg.get("gamma", 1.0), is_ddqn)
    qall = ag["q"](s)
    q = qall.gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(q, tgt)
    ag["opt"].zero_grad(); loss.backward()
    gn = jn.grad_norm(ag["q"].parameters())
    if not math.isfinite(gn): raise FloatingPointError("nonfinite DQN grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), 1.0); ag["opt"].step()
    ag["critic_updates"] += 1
    if ag["critic_updates"] % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict()); ag["target_updates"] += 1
    qm = qall.detach().masked_fill(m < 0.5, -1e18)
    q_range = float((qm.max(1).values - qall.detach().masked_fill(m < 0.5, 1e18).min(1).values).mean()) if bool((m > 0.5).any()) else 0.0
    return {"loss_q": float(loss.detach()), "grad_q": float(gn),
            "critic_updates": int(ag["critic_updates"]), "target_updates": int(ag["target_updates"]),
            "mean_q": float(q.detach().mean()), "mean_target_q": float(tgt.mean()),
            "td_error": float((q.detach() - tgt).abs().mean()), "q_action_range": q_range}


def save_checkpoint(path, algo, ag, cfg, ep, global_step, updates, reward, replay, ppo_buf,
                    task_meta, rng_state, metrics_last, hist_rows, smoke=False, nstep=None):
    payload = {
        "schema": "k12_joint_ddpg_improve_checkpoint_v1", "experiment": jc.EXP, "algorithm": algo,
        "variant": cfg.get("variant"), "label": cfg.get("label"), "batch_size": int(cfg.get("batch_size", 0)), "fixed_lr": float(cfg.get("fixed_lr", 0.0)),
        "critic_type": ("ExpertSharedCritic" if algo == "ddpg_c" else "DualCritic"),
        "node_expert_mapping": jc.CONFIG["common"]["node_expert_names"],
        "gradient_coordination": (cfg.get("gradient_coordination") if algo == "ddpg_d" else None),
        "reward_decomposition": "r_original = 0.1*r_nav + 0.9*r_lat (exact K10-A per-step and episode cumulative, verbatim DDPG-B decompose_k10a_step)",
        "route": cfg.get("route"), "episode_start": int(cfg.get("start_episode", 0)), "episode_end": int(cfg.get("episodes", ep)),
        "task_name": cfg["task_name"], "task_id": cfg["id"], "episode": int(ep),
        "global_step": int(global_step), "updates": int(updates),
        "hidden_dims": list(cfg["hidden_dims"]), "state_dim": 159,
        "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn") else "hybrid_10x2cont",
        "joint_constants": {"P_MIN_W": ja.P_MIN_W, "P_MAX_W": ja.P_MAX_W,
                            "B_MIN_HZ": ja.B_MIN_HZ, "B_MAX_HZ": ja.B_MAX_HZ,
                            "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ},
        "reward_family": "K10", "reward_config_name": "K10-A", "alpha": 0.1, "beta": 0.9,
        "lambda_hist": 0.0, "d_ref_ms": 400.0, "gamma": 1.0,
        "config": cfg, "policy": jn.policy_state_dicts(ag),
        "optimizers": jn.optimizer_state_dicts(ag),
        "counters": {k: int(ag.get(k, 0)) for k in ("critic_updates", "actor_updates", "target_updates")},
        "replay": replay.state_dict() if hasattr(replay, "state_dict") else replay,
        "ppo_buf": ppo_buf.state_dict() if ppo_buf is not None else None,
        "hist_sr": list(reward.hist), "rng_state": rng_state,
        "metrics_last": metrics_last, "hist_rows": int(hist_rows), "smoke": bool(smoke),
        "nstep": serialize_nstep(nstep) if nstep is not None else None,
        "fresh_episode0_seed42": (cfg.get("route") != "B"),
        "resumed_from_k12a_ep4000": (cfg.get("route") == "B"),
    }
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    torch.save(payload, tmp); os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--variant", choices=["c", "d"], required=True)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-warmup", type=int, default=0)
    ap.add_argument("--smoke-rollout", type=int, default=128)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args()
    algo = args.algorithm
    expected_variant = {"ddpg_c": "c", "ddpg_d": "d"}[algo]
    if args.variant != expected_variant:
        raise SystemExit(f"algorithm {algo} requires --variant {expected_variant}")
    cfg_all = jc.CONFIG
    task_cfg = copy.deepcopy(cfg_all["algorithms"][algo])
    task_cfg["episodes"] = int(args.episodes) if args.smoke else int(task_cfg.get("episodes", 6000))
    task_cfg["id"] = algo; task_cfg["algorithm"] = algo; task_cfg["variant"] = args.variant.upper()
    if args.out:
        out = Path(args.out)
    else:
        out = jc.RUNS_ROOT / task_cfg["task_name"]
    if not args.smoke:
        target_ep = int(cfg_all["algorithms"][algo]["episodes"])
        if args.episodes != target_ep: raise SystemExit(f"formal training requires --episodes {target_ep} for {algo}")
        if args.seed != 42: raise SystemExit("formal training requires seed=42")
        if not str(out.resolve()).startswith(str(jc.RUNS_ROOT.resolve())):
            raise SystemExit("formal output must be under server runs root")
    else:
        if not str(out.resolve()).startswith(str(jc.SMOKE_ROOT.resolve())):
            raise SystemExit("smoke output must be under smoke root")
    # fresh-run duplicate guard (never overwrite/append a previous fresh run)
    hist_path_pre = out / "history.jsonl"
    if not args.smoke and not args.resume and hist_path_pre.exists():
        raise SystemExit(f"fresh training run directory already contains history.jsonl: {out}; refusing duplicate fresh start (use --resume for recovery)")
    out.mkdir(parents=True, exist_ok=True)
    hist_path = out / "history.jsonl"
    upd_path = out / "updates.jsonl"
    steps_path = out / "steps.jsonl.gz"
    offline_path = out / "offline_states.jsonl"
    is_route_b = task_cfg.get("route") == "B"
    initial_from_source = bool(args.resume and is_route_b and Path(args.resume).resolve() == Path(task_cfg.get("source_checkpoint", "")).resolve())
    # seed everything
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    device = args.device
    # data/env
    tasks = jc.load_tasks(); mapping = jc.mapping_for_episode(jc.load_mapping())
    env, env_cfg0, pool, ctx, q_sr, q_f1, qt = je.make_joint_env(device)
    # verify pool / predictors identity
    for k in ("J1A_M", "J1BC_M"):
        if ctx.sha.get(k) != cfg_all["training_data"]["predictor_sha"][k]:
            raise SystemExit(f"predictor SHA mismatch {k}")
    reward = make_k11_reward()
    rng = np.random.default_rng(args.seed)
    ag = make_agents(algo, device, task_cfg)
    set_lr_by_role(ag, algo, task_cfg, 1 if not args.resume else int(task_cfg.get("start_episode", 0)) + 1)
    if not args.resume and not args.smoke:
        # read-only initial parameter fingerprint (no RNG/training effect)
        def _sd_sha(m):
            h = hashlib.sha256()
            sd = m.state_dict()
            for k in sorted(sd.keys()):
                h.update(k.encode())
                h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()
        init_info = {"time": jc.now_bjt(), "experiment": jc.EXP, "variant": task_cfg.get("variant"), "task_name": task_cfg["task_name"], "algorithm": algo,
                     "seed": int(args.seed), "device": str(device), "hidden_dims": list(task_cfg["hidden_dims"]),
                     "batch_size_config": int(task_cfg["batch_size"]), "fixed_lr_config": float(task_cfg["fixed_lr"]),
                     "actor_params": int(sum(p.numel() for p in ag["pi"].parameters())), "critic_params": int(sum(p.numel() for p in ag["q"].parameters())),
                     "target_actor_params": int(sum(p.numel() for p in ag["pit"].parameters())), "target_critic_params": int(sum(p.numel() for p in ag["qt"].parameters())),
                     "critic_type": ("ExpertSharedCritic" if algo == "ddpg_c" else "DualCritic"),
                     "node_expert_mapping": jc.CONFIG["common"]["node_expert_names"],
                     "sha256": {"pi": _sd_sha(ag["pi"]), "pit": _sd_sha(ag["pit"]), "q": _sd_sha(ag["q"]), "qt": _sd_sha(ag["qt"])},
                     "target_actor_equals_actor_init": bool(all(torch.equal(a, b) for a, b in zip(ag["pi"].state_dict().values(), ag["pit"].state_dict().values()))),
                     "target_critic_equals_critic_init": bool(all(torch.equal(a, b) for a, b in zip(ag["q"].state_dict().values(), ag["qt"].state_dict().values()))),
                     "optimizer_lr_initial_actor": float(ag["opt_pi"].param_groups[0]["lr"]), "optimizer_lr_initial_critic": float(ag["opt_q"].param_groups[0]["lr"]),
                     "replay_batch_size_config": int(task_cfg["batch_size"])}
        jc.write_json_atomic(out / "initial_state.json", init_info)
    # buffers
    if algo == "ppo":
        replay = None; ppo_buf = jb.JointPPOBuffer()
    elif algo in ("sac", "ddpg", "td3", "ddpg_c", "ddpg_d"):
        replay = jb.JointReplay(159, 10, int(task_cfg["replay_cap"]), args.seed); ppo_buf = None
    else:
        replay = k10c.K10Replay(159, 240, int(task_cfg["replay_cap"]), args.seed,
                                alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        ppo_buf = None; nstep = k10c.K10NStep(int(task_cfg["n_step"]), replay)
    start_ep = 0; global_step = 0; updates = 0; rng_state = {}
    resume_origin = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        src_exp_ok = (ck.get("experiment") == jc.EXP) or (initial_from_source and ck.get("experiment") in ("K12-Joint-A", jc.CONFIG.get("source_experiment", "K12-Joint-A")))
        id_ok = (ck.get("algorithm") == algo and (ck.get("task_id") == task_cfg["id"] or (initial_from_source and ck.get("task_id") == task_cfg.get("source_task_id"))))
        variant_ok = (ck.get("variant") in (None, task_cfg.get("variant"))) and (ck.get("task_name") in (None, task_cfg.get("task_name")))
        if not (src_exp_ok and id_ok and variant_ok):
            raise SystemExit(f"resume checkpoint identity mismatch exp={ck.get('experiment')} algo={ck.get('algorithm')} task_id={ck.get('task_id')} variant={ck.get('variant')} initial_source={initial_from_source}")
        if initial_from_source:
            if int(ck.get("episode", -1)) != int(task_cfg.get("start_episode", 4000)):
                raise SystemExit(f"source checkpoint episode {ck.get('episode')} != routeB start_episode {task_cfg.get('start_episode')}")
            src_hist = Path(task_cfg["source_history"])
            if not src_hist.exists(): raise SystemExit(f"missing source history {src_hist}")
            # prefix history Ep1-4000 copied byte-identically; source remains read-only
            if hist_path.exists():
                if jc.sha256_file(hist_path) != jc.sha256_file(src_hist):
                    raise SystemExit("initial route B out dir already has a different history.jsonl")
            else:
                tmp = hist_path.with_name(hist_path.name + ".prefix.tmp")
                shutil.copyfile(src_hist, tmp); os.replace(tmp, hist_path)
            if jc.sha256_file(hist_path) != jc.sha256_file(src_hist):
                raise SystemExit("prefix history copy SHA mismatch")
            resume_origin = {
                "experiment": jc.EXP, "algorithm": algo, "route": "B", "task_name": task_cfg["task_name"],
                "time": jc.now_bjt(), "source_experiment": ck.get("experiment"), "source_task_id": ck.get("task_id"),
                "source_run_dir": task_cfg.get("source_tasks_dir"), "source_checkpoint": str(Path(args.resume).resolve()),
                "source_checkpoint_sha256": jc.sha256_file(args.resume), "source_checkpoint_episode": int(ck.get("episode")),
                "source_checkpoint_global_step": int(ck.get("global_step", 0)), "source_checkpoint_updates": int(ck.get("updates", 0)),
                "source_history": str(src_hist), "source_history_sha256": jc.sha256_file(src_hist),
                "prefix_history_rows": jc.count_lines(hist_path), "prefix_copy_sha256": jc.sha256_file(hist_path),
                "continuation_start_episode": int(task_cfg.get("start_episode", 4000)) + 1,
                "continuation_end_episode": int(args.episodes),
                "complete_state_loaded": ["policy", "optimizers", "counters", "hist_sr", "rng_state", "replay" if ck.get("replay") is not None else "ppo_buf"],
                "note": "true full-state continuation; prefix history copied read-only and byte-identical; no optimizer/target/replay/epsilon/lr reset"
            }
            if not (out / "resume_origin.json").exists():
                jc.write_json_atomic(out / "resume_origin.json", resume_origin)
        jn.load_policy_state_dicts(ag, ck["policy"])
        for k, sd in ck.get("optimizers", {}).items():
            if k in ag and isinstance(ag[k], torch.optim.Optimizer): ag[k].load_state_dict(sd)
        for k, v in (ck.get("counters") or {}).items(): ag[k] = int(v)
        start_ep = int(ck["episode"]); global_step = int(ck["global_step"]); updates = int(ck["updates"])
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        rs = ck.get("rng_state") or {}
        rng_state = rs or {}
        if rs.get("rng"): rng.bit_generator.state = rs["rng"]
        if rs.get("torch") is not None:
            torch.set_rng_state(torch.tensor(rs["torch"], dtype=torch.uint8))
        if rs.get("cuda") is not None and torch.cuda.is_available():
            _cuda_states = [torch.tensor(x, dtype=torch.uint8) for x in rs["cuda"]]
            if _cuda_states: torch.cuda.set_rng_state_all(_cuda_states)
        if rs.get("numpy") is not None: np.random.set_state(rs["numpy"])
        if rs.get("python") is not None: random.setstate(rs["python"])
        if replay is not None and ck.get("replay") is not None: replay.load_state_dict(ck["replay"])
        if ppo_buf is not None and ck.get("ppo_buf") is not None: ppo_buf.load_state_dict(ck["ppo_buf"])
        if algo in ("dqn", "ddqn") and ck.get("nstep") is not None:
            deserialize_nstep(ck.get("nstep"), nstep)
    if args.smoke:
        warmup_use = int(args.smoke_warmup)
    else:
        warmup_use = int(task_cfg.get("warmup", 2000))
    update_every = int(task_cfg.get("update_every", 4))
    # effective config/meta
    if is_route_b and resume_origin is None and (out / "resume_origin.json").exists():
        resume_origin = jc.read_json(out / "resume_origin.json", None)
    eff = {"experiment": jc.EXP, "algorithm": algo, "route": task_cfg.get("route"),
           "task_name": task_cfg["task_name"], "task_id": task_cfg["id"],
           "start_episode": int(task_cfg.get("start_episode", 0)), "end_episode": int(args.episodes),
           "episodes": int(args.episodes), "new_episodes_target": int(task_cfg.get("new_episodes_target", args.episodes - int(task_cfg.get("start_episode", 0)))),
           "seed": int(args.seed), "hidden_dims": task_cfg["hidden_dims"], "state_dim": 159,
           "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn") else "hybrid_10x2cont",
           "P_MIN_W": ja.P_MIN_W, "P_MAX_W": ja.P_MAX_W, "B_MIN_HZ": ja.B_MIN_HZ, "B_MAX_HZ": ja.B_MAX_HZ,
           "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ,
           "reward_family": "K10-A", "alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0, "gamma": 1.0,
           "tasks_file": cfg_all["training_data"]["tasks_file"], "tasks_sha256": cfg_all["training_data"]["tasks_sha256"],
           "mapping_file": cfg_all["training_data"]["mapping_file"], "mapping_sha256": cfg_all["training_data"]["mapping_sha256"],
           "task_config": task_cfg, "fresh_episode0_seed42": (not is_route_b), "origin_fresh_episode0_seed42": True,
           "resumed_launch": bool(args.resume), "resumed_from_k12a_ep4000": bool(is_route_b),
           "resume_origin": resume_origin,
           "smoke": bool(args.smoke), "pool_version": pool.version, "pool_sha256": dict(pool.sha256),
           "predictor_sha": dict(ctx.sha)}
    eff["variant"] = task_cfg.get("variant")
    eff["algorithm"] = algo
    eff["task_id"] = task_cfg.get("id")
    eff["route"] = task_cfg.get("route")
    eff["batch_size_config"] = int(task_cfg.get("batch_size"))
    eff["fixed_lr_config"] = float(task_cfg.get("fixed_lr"))
    eff["actor_params"] = int(sum(p.numel() for p in ag["pi"].parameters()))
    eff["critic_params"] = int(sum(p.numel() for p in ag["q"].parameters()))
    eff["target_actor_params"] = int(sum(p.numel() for p in ag["pit"].parameters()))
    eff["target_critic_params"] = int(sum(p.numel() for p in ag["qt"].parameters()))
    eff["critic_type"] = ("ExpertSharedCritic" if algo == "ddpg_c" else "DualCritic")
    eff["node_expert_names"] = jc.CONFIG["common"]["node_expert_names"]
    eff["node_expert_indices"] = jc.CONFIG["common"]["node_expert_indices"]
    eff["actor_source"] = "H2 JointActorCritic deterministic 12 outputs unchanged"
    eff["critic_source"] = ("K12-Joint-DDPG-Improve ExpertSharedCritic" if algo == "ddpg_c" else "K12-Joint-E DDPG-B DualCritic verbatim")
    eff["reward_decomposition"] = "r_original = 0.1*r_nav + 0.9*r_lat exact per-step and episode cumulative; decompose_k10a_step verbatim DDPG-B"
    eff["gradient_coordination"] = (task_cfg.get("gradient_coordination") if algo == "ddpg_d" else None)
    eff["h2_reference"] = {"task_name": cfg_all["h2_reference"]["task_name"], "run_dir": cfg_all["h2_reference"]["run_dir"], "history_sha256": jc.sha256_file(cfg_all["h2_reference"]["history"]), "reuse_policy": "read_only_never_retrained"}
    eff["implementation_source"] = "K12-Joint-DDPG-Hyperparam H2 frozen environment/action/actor/buffer/training-loop implementation + K12-Joint-E DDPG-B verified dual-branch loss/decomposition + DDPG-C ExpertSharedCritic / DDPG-D gradient coordination"
    jc.write_json_atomic(out / "effective_config.json", eff)
    if not args.resume:
        (out / "fresh_origin.json").write_text(json.dumps({
            "experiment": jc.EXP, "algorithm": algo, "task_name": task_cfg["task_name"],
            "initialization": "independent random initialization from Episode 0 seed=42; no H2/DDPG-A/DDPG-B/historical weights/optimizer/replay loaded",
            "time": jc.now_bjt(), "argv": sys.argv, "smoke": bool(args.smoke)}, ensure_ascii=False, indent=2), encoding="utf-8")
    # strict resume cleanup: keep only records <= checkpoint episode/update
    if args.resume and start_ep > 0:
        try:
            if hist_path.exists():
                raw_hist = [ln for ln in hist_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                keep = []
                for ln in raw_hist:
                    try:
                        rr = json.loads(ln)
                        if int(rr.get("episode", 0)) <= start_ep: keep.append(ln)
                    except Exception: continue
                if len(keep) != len(raw_hist):
                    jc.write_text_atomic(hist_path, "\n".join(keep) + ("\n" if keep else ""))
            if upd_path.exists():
                keep = []
                for ln in upd_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip(): continue
                    try:
                        rr = json.loads(ln)
                        if int(rr.get("update_id", 10**12)) <= updates: keep.append(ln)
                    except Exception: continue
                jc.write_text_atomic(upd_path, "\n".join(keep) + ("\n" if keep else ""))
            if steps_path.exists():
                tmp = steps_path.with_name(steps_path.name + ".trim")
                with gzip.open(steps_path, "rt", encoding="utf-8", errors="replace") as fin, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fout:
                    for ln in fin:
                        if not ln.strip(): continue
                        try:
                            rr = json.loads(ln)
                            if int(rr.get("episode", 0)) <= start_ep: fout.write(ln if ln.endswith("\n") else ln + "\n")
                        except Exception: continue
                os.replace(tmp, steps_path)
            if offline_path.exists():
                keep = []
                for ln in offline_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not ln.strip(): continue
                    try:
                        rr = json.loads(ln)
                        if int(rr.get("episode", 0)) <= start_ep: keep.append(ln)
                    except Exception: continue
                jc.write_text_atomic(offline_path, "\n".join(keep) + ("\n" if keep else ""))
            # trim DDPG-D per-update gradient diagnostics and DDPG-C mechanism diagnostics
            gd_path = out / "gradient_diagnostics.jsonl.gz"
            if gd_path.exists() and updates >= 0:
                tmpg = gd_path.with_name(gd_path.name + ".trim")
                with gzip.open(gd_path, "rt", encoding="utf-8", errors="replace") as fin, gzip.open(tmpg, "wt", encoding="utf-8", compresslevel=1) as fout:
                    for ln in fin:
                        if not ln.strip(): continue
                        try:
                            rr = json.loads(ln)
                            if int(rr.get("update_id", 10**12)) <= updates: fout.write(ln if ln.endswith("\n") else ln + "\n")
                        except Exception: continue
                os.replace(tmpg, gd_path)
            md_path = out / "mechanism_diagnostics.jsonl.gz"
            if md_path.exists():
                tmpm = md_path.with_name(md_path.name + ".trim")
                with gzip.open(md_path, "rt", encoding="utf-8", errors="replace") as fin, gzip.open(tmpm, "wt", encoding="utf-8", compresslevel=1) as fout:
                    for ln in fin:
                        if not ln.strip(): continue
                        try:
                            rr = json.loads(ln)
                            if int(rr.get("episode", 0)) <= start_ep: fout.write(ln if ln.endswith("\n") else ln + "\n")
                        except Exception: continue
                os.replace(tmpm, md_path)
            hist_count = jc.count_lines(hist_path)
        except Exception as e:
            print(f"RESUME_TRIM_WARN {type(e).__name__}: {e}", flush=True)
    # open logs
    hist_f = hist_path.open("a", encoding="utf-8")
    upd_f = upd_path.open("a", encoding="utf-8")
    steps_f = gzip.open(steps_path, "at", encoding="utf-8", compresslevel=3)
    offline_f = offline_path.open("a", encoding="utf-8")
    grad_diag_f = None; mech_diag_f = None
    if algo == "ddpg_d":
        grad_diag_f = gzip.open(out / "gradient_diagnostics.jsonl.gz", "at", encoding="utf-8", compresslevel=1)
    if algo == "ddpg_c":
        mech_diag_f = gzip.open(out / "mechanism_diagnostics.jsonl.gz", "at", encoding="utf-8", compresslevel=1)
    grad_diag_write_count = 0
    run_t0 = time.time(); cum_before = float((ck.get("metrics_last", {}) if args.resume else {}).get("cumulative_elapsed_sec", 0.0) or 0.0) if args.resume else 0.0
    last_metrics = (ck.get("metrics_last", {}) if args.resume else {}) or {}
    # cache recent throughput over last 100 episodes
    recent_times = deque(maxlen=100)
    d_roll = deque(maxlen=200)
    hist_count = jc.count_lines(hist_path) if args.resume else 0
    collected_samples = 0
    def collect_sample(ep, task_id, s, meta, algo, extra_mask240=None):
        nonlocal collected_samples
        info = meta["joint_info"]
        row = {"episode": int(ep), "task_id": str(task_id), "algorithm": algo,
               "state": [float(x) for x in np.asarray(s, np.float32)],
               "node_mask": [float(x) for x in np.asarray(info["node_mask"], np.float32)],
               "p_lo": [float(x) for x in np.asarray(info["p_lo"], np.float32)],
               "b_lo": [float(x) for x in np.asarray(info["b_lo"], np.float32)]}
        if extra_mask240 is not None:
            row["mask240"] = [float(x) for x in np.asarray(extra_mask240, np.float32)]
        offline_f.write(json.dumps(row) + "\n")
        collected_samples += 1
    for ep in range(start_ep + 1, int(args.episodes) + 1):
        ep_t0 = time.time()
        lr_info = set_lr_by_role(ag, algo, task_cfg, ep)
        actual_lrs = read_opt_lrs(ag, algo)
        lr_ep = float(actual_lrs["learning_rate"])
        mapr = mapping[ep]
        task_id = mapr["task_id"]; task_order = int(mapr["task_order"])
        task = tasks[task_order]
        if f"{task['map']}:{int(task['index'])}" != task_id:
            raise RuntimeError(f"mapping/task mismatch ep{ep}: {task_id} vs task_order{task_order}")
        env.start(task); env.clear_cache()
        sr_base = reward.begin_episode()
        percept = env.perceive()
        s, meta = je.build_state_joint(env, env_cfg0, reward, percept, ctx, q_sr, q_f1)
        env.prepare(percept)
        ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0
        ep_steps = []; ep_updates = 0
        ep_update_info = {}
        no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
        done = False; n_transitions_buffer = 0; n_buffer_terminal = 0
        collect_this_ep = (ep in OFFLINE_SAMPLE_EPS)
        ep_collected = 0
        ep_ctx = {"decomp": {"r_nav": 0.0, "r_lat": 0.0, "max_err": 0.0, "n": 0},
                  "c_steps": [], "c_upd_diag": [], "c_sampled": [], "c_sampled_count": 0, "d_diag": []}
        # helper for buffer transition additions (off-policy)
        def add_transition(state, masks, action_dict, reward_step, rlat, term, success_flag, terminal,
                           s2, meta2, dstep, d_cum, n_svc, next_action_mask=None):
            nonlocal global_step, updates, last_metrics, ep_updates, ep_update_info, n_transitions_buffer, n_buffer_terminal, grad_diag_write_count
            global_step += 1; n_transitions_buffer += 1
            pn = (action_dict["P"] - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W)
            bn = (action_dict["B"] - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ)
            info = meta["joint_info"]; info2 = meta2["joint_info"] if meta2 is not None else None
            p_lo2 = info2["p_lo"] if info2 is not None else np.full(10, ja.P_MAX_W, np.float32)
            b_lo2 = info2["b_lo"] if info2 is not None else np.full(10, ja.B_MAX_HZ, np.float32)
            mask2 = info2["node_mask"] if info2 is not None else np.zeros(10, np.float32)
            rn_s, rla_s, derr_s = ji.decompose_k10a_step(reward_step, rlat, term, terminal, success_flag, n_svc)
            ep_ctx["decomp"]["r_nav"] += float(rn_s); ep_ctx["decomp"]["r_lat"] += float(rla_s)
            ep_ctx["decomp"]["max_err"] = max(ep_ctx["decomp"]["max_err"], float(derr_s)); ep_ctx["decomp"]["n"] += 1
            replay.add(state, masks, int(action_dict["mec"]), float(pn), float(bn),
                       info["p_lo"], info["b_lo"], s2, mask2, p_lo2, b_lo2,
                       reward_step, 1.0 if terminal else 0.0,
                       action_dict.get("u_P", 0.0), action_dict.get("u_B", 0.0),
                       r_nav=float(rn_s), r_lat=float(rla_s))
            if replay.size >= max(warmup_use, 1) and global_step % update_every == 0:
                batch = replay.sample(int(task_cfg["batch_size"]), device)
                if algo == "ddpg_c":
                    last_metrics = ji.update_ddpg_c(ag, batch, device, task_cfg)
                    ep_ctx["c_upd_diag"].append({k: last_metrics.get(k) for k in (
                        "c_same_expert_qnav_absdiff_mean", "c_same_expert_qnav_absdiff_max",
                        "c_same_expert_qlat_absdiff_mean", "c_same_expert_qlat_absdiff_max",
                        "c_same_expert_qlat_range_mean", "c_same_expert_pair_samples")})
                else:
                    last_metrics = ji.update_ddpg_d(ag, batch, device, task_cfg)
                    gd = last_metrics.pop("_grad_diag", {})
                    upd_id = updates + 1
                    row = {"episode": int(ep), "task_id": task_id, "global_step": int(global_step), "update_id": int(upd_id), **gd}
                    grad_diag_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    grad_diag_write_count += 1
                    if grad_diag_write_count % 50 == 0: grad_diag_f.flush()
                    dsum = {
                        "conflict_shared": int(bool(gd.get("grad_shared_conflict_flag_nav_lat"))),
                        "conflict_mec": int(bool(gd.get("grad_mec_conflict_flag_nav_lat"))),
                        "conflict_whole": int(bool(gd.get("actor_conflict_flag_nav_lat"))),
                        "base_harm_shared": int(bool(gd.get("grad_shared_base_harm_nav_flag"))),
                        "base_harm_mec": int(bool(gd.get("grad_mec_base_harm_nav_flag"))),
                        "projection_shared": int(bool(gd.get("grad_shared_projection_applied"))),
                        "projection_mec": int(bool(gd.get("grad_mec_projection_applied"))),
                        "projection_any": int(bool(gd.get("actor_projection_any"))),
                        "grad_norm_nav_shared": gd.get("grad_shared_gradient_norm_nav"),
                        "grad_norm_nav_mec": gd.get("grad_mec_gradient_norm_nav"),
                        "grad_norm_lat_shared": gd.get("grad_shared_gradient_norm_lat"),
                        "grad_norm_lat_mec": gd.get("grad_mec_gradient_norm_lat"),
                        "actor_grad_norm_nav": gd.get("actor_gradient_norm_nav"),
                        "actor_grad_norm_lat": gd.get("actor_gradient_norm_lat"),
                        "correction_rel_shared": gd.get("grad_shared_correction_relative"),
                        "correction_rel_mec": gd.get("grad_mec_correction_relative"),
                        "correction_rel_whole": gd.get("actor_correction_relative"),
                        "norm_before_proj_shared": gd.get("grad_shared_gradient_norm_before_projection"),
                        "norm_after_proj_shared": gd.get("grad_shared_gradient_norm_after_projection"),
                        "norm_before_proj_mec": gd.get("grad_mec_gradient_norm_before_projection"),
                        "norm_after_proj_mec": gd.get("grad_mec_gradient_norm_after_projection"),
                        "norm_before_proj_whole": gd.get("actor_gradient_norm_before_projection"),
                        "norm_after_proj_whole": gd.get("actor_gradient_norm_after_projection"),
                        "dot_after_nav_shared": gd.get("grad_shared_dot_after_nav"),
                        "dot_after_nav_mec": gd.get("grad_mec_dot_after_nav"),
                        "adam_cos_nav_whole": gd.get("adam_descent_cos_nav_whole"),
                        "adam_cos_nav_shared": gd.get("adam_descent_cos_nav_shared"),
                        "adam_cos_nav_mec": gd.get("adam_descent_cos_nav_mec"),
                        "adam_cos_nav_power": gd.get("adam_descent_cos_nav_power"),
                        "adam_cos_nav_bandwidth": gd.get("adam_descent_cos_nav_bandwidth"),
                        "clip_applied": int(bool(gd.get("grad_clip_applied"))),
                        "grad_clip_ratio": gd.get("grad_clip_ratio"),
                        "actor_grad_norm_before_clip": gd.get("actor_grad_norm_before_clip"),
                        "actor_grad_norm_after_clip": gd.get("actor_grad_norm_after_clip"),
                        "cos_nav_lat_shared": gd.get("grad_shared_cosine_similarity"),
                        "cos_nav_lat_mec": gd.get("grad_mec_cosine_similarity"),
                        "actor_cos_nav_lat": gd.get("actor_cosine_similarity"),
                        "dot_nav_lat_whole": gd.get("actor_gradient_dot_product"),
                    }
                    d_roll.append(dsum); ep_ctx["d_diag"].append(dsum)
                updates += 1; ep_updates += 1; ep_update_info = dict(last_metrics)
                last_metrics.update({"cumulative_elapsed_sec": cum_before + time.time() - run_t0})
                upd_f.write(json.dumps({"update_id": updates, "episode": ep, "global_step": global_step,
                                        **last_metrics}, ensure_ascii=False) + "\n"); upd_f.flush()
        while True:
            if collect_this_ep and ep_collected < OFFLINE_PER_EP:
                extra_m = None
                if algo in ("dqn", "ddqn"):
                    extra_m, _, _, _ = env.discrete_joint_mask(meta["joint_info"])
                collect_sample(ep, task_id, s, meta, algo, extra_m)
                ep_collected += 1
            if algo == "ppo":
                act = execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
                if act is None: a_status = None
            elif algo == "sac":
                act = execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
            elif algo in ("ddpg", "td3", "ddpg_c", "ddpg_d"):
                act = execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
            else:
                act, aid, mask240 = execute_action_discrete(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
            if act is None:
                # no feasible joint node/action
                t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
                env.step(None)
                new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
                r, rl, term, _ = reward.step(new_d, n_svc, True, bool(env.success))
                ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
                if n_transitions_buffer == 0: no_feasible_initial = True
                else: no_feasible_after_action = True
                no_feasible_events += 1; done = True
                break
            env.prepare(percept)
            prev_t = int(env.completed_inference_count); prev_d = float(env.cumulative_coll_latency_ms)
            action_meta = {"u_P": act["u_P"], "u_B": act["u_B"],
                           "raw_policy_output": act.get("raw_policy_output"),
                           "exploration_flag": bool(act.get("exploration_flag", False)),
                           "policy_entropy": act.get("policy_entropy"),
                           "action_id": act.get("action_id")}
            _, done_env, _ = env.step_joint(act["mec"], act["P"], act["B"], action_meta)
            new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
            if new_t != prev_t + 1:
                raise RuntimeError(f"joint step failed to increment completed_inference_count: {prev_t}->{new_t}")
            d_step = max(new_d - prev_d, 0.0)
            r, rl, term, _ = reward.step(new_d, new_t, bool(done_env), bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term
            js = dict(env.last_joint_step or {})
            js["episode"] = int(ep); js["task_id"] = task_id; js["algorithm"] = algo
            js["reward"] = float(r); js["terminal"] = bool(done_env)
            js["success"] = bool(env.success) if done_env else None
            js["exploration_flag"] = bool(act.get("exploration_flag", False))
            try:
                js["expert_agreement_mean"] = float(np.mean(np.asarray(s[149:153], np.float64)))
                js["expert_disagreement"] = float(s[153])
                js["history_sr_feature"] = float(s[128])
            except Exception:
                pass
            if algo == "ddpg_c":
                try:
                    cstep = ji.c_step_same_expert_diagnostics(env, meta, act)
                    js.update(cstep)
                    ep_ctx["c_steps"].append(cstep)
                except Exception as e:
                    js["c_diag_error"] = f"{type(e).__name__}: {e}"
                if (ep % 25 == 1) and ep_ctx["c_sampled_count"] < 2:
                    try:
                        cs = ji.c_sampled_critic_diagnostics(ag, env, s, meta, device)
                        if cs is not None:
                            row_cs = {"episode": int(ep), "task_id": task_id, "step": int(env.step_idx),
                                      "global_step": int(global_step), **cs}
                            if mech_diag_f is not None:
                                mech_diag_f.write(json.dumps(row_cs, ensure_ascii=False) + "\n"); mech_diag_f.flush()
                            ep_ctx["c_sampled"].append(cs); ep_ctx["c_sampled_count"] += 1
                    except Exception as e:
                        js["c_sampled_diag_error"] = f"{type(e).__name__}: {e}"
            steps_f.write(json.dumps(js, ensure_ascii=False) + "\n")
            ep_steps.append(js)
            node_mask10 = np.asarray(meta["joint_info"]["node_mask"], np.float32)
            if done_env:
                terminal_events += 1
                success_flag = 1 if bool(env.success) else 0
                s2_zero = np.zeros_like(s); mask2_zero = np.zeros(10, np.float32)
                add_transition(s, node_mask10, act, r, rl, term, success_flag, True,
                               s2_zero, None, d_step, new_d, new_t, None)
                n_buffer_terminal += 1
                break
            # nonterminal -> next state
            env.clear_cache(); percept2 = env.perceive()
            s2, meta2 = je.build_state_joint(env, env_cfg0, reward, percept2, ctx, q_sr, q_f1)
            mask2_10 = np.asarray(meta2["joint_info"]["node_mask"], np.float32)
            if not bool(np.any(mask2_10 > 0.5)):
                # historical K10 behavior: immediately terminate via env.step(None), combine reward into transition
                prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
                env.step(None)
                new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
                if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on None step")
                r2, rl2, term2, _ = reward.step(new_d2, n2, True, bool(env.success))
                ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
                d_step2 = max(new_d2 - prev_d2, 0.0)
                success_flag = 1 if bool(env.success) else 0
                s2_zero = np.zeros_like(s); mask2_zero = np.zeros(10, np.float32)
                next_m240 = np.zeros(240, np.float32) if algo in ("dqn", "ddqn") else None
                add_transition(s, node_mask10, act, r + r2, rl + rl2, term + term2, success_flag, True,
                               s2_zero, None, d_step + d_step2, new_d2, n2, next_m240)
                n_buffer_terminal += 1; no_feasible_after_action = True; no_feasible_events += 1
                done = True
                break
            next_m240 = None
            if algo in ("dqn", "ddqn"):
                next_m240, _, _, _ = env.discrete_joint_mask(meta2["joint_info"])
            add_transition(s, node_mask10, act, r, rl, 0.0, 0, False, s2, meta2, d_step, new_d, new_t, next_m240)
            s, meta, percept = s2, meta2, percept2
        # episode end
        reward.end_episode(bool(env.success))
        success = bool(env.success); T = int(env.completed_inference_count); D = float(env.cumulative_coll_latency_ms)
        L_i = (D / T) if T > 0 else None
        rs = resource_episode_stats(ep_steps, env, algo)
        ep_wall = time.time() - ep_t0; recent_times.append(ep_wall)
        # metrics fields compatible with historical
        nz = np.asarray([float(v) for v in env.model_selection], np.float64) if hasattr(env, "model_selection") else np.zeros(10)
        tot_nodes = nz.sum(); share = nz / tot_nodes if tot_nodes > 0 else np.zeros(10)
        max_node_share = float(share.max()) if tot_nodes > 0 else None
        if tot_nodes > 0:
            nz_share = share[share > 0]; Hn = float(-(nz_share * np.log(nz_share)).sum() / math.log(10.0))
        else: Hn = None
        exp_counts = {k: 0 for k in k11c.EXPERT_ORDER}
        for i, v in enumerate(getattr(env, "model_selection", [])):
            exp_counts[env.nodes[i]["model_type"]] += int(v)
        exp_tot = sum(exp_counts.values())
        exp_share = np.asarray([exp_counts[k] / exp_tot for k in k11c.EXPERT_ORDER]) if exp_tot > 0 else np.zeros(5)
        max_expert_share = float(exp_share.max()) if exp_tot > 0 else None
        # reward decomposition cumulative validation & mechanism diagnostics aggregates
        ep_rn = float(ep_ctx["decomp"]["r_nav"]); ep_rl = float(ep_ctx["decomp"]["r_lat"])
        decomp_exp_err = None
        if algo in ("ddpg_c", "ddpg_d"):
            expected_rn = 1.0 if (success and T > 0) else 0.0
            expected_rl = (float(r_lat_sum) / 0.9 + (1.0 if T > 0 else 0.0)) if T > 0 else 0.0
            decomp_exp_err = max(abs(ep_rn - expected_rn), abs(ep_rl - expected_rl),
                                 abs((0.1 * ep_rn + 0.9 * ep_rl) - ep_r))
            if decomp_exp_err > 1e-6:
                raise RuntimeError(f"episode reward decomposition identity failed ep={ep} err={decomp_exp_err} r_nav={ep_rn} r_lat={ep_rl} ep_r={ep_r}")
        def _avg_rows(rows, key):
            vs = [float(x.get(key)) for x in rows if x.get(key) is not None and isinstance(x.get(key), (int, float)) and math.isfinite(float(x.get(key)))]
            return float(np.mean(vs)) if vs else None
        def _max_rows(rows, key):
            vs = [float(x.get(key)) for x in rows if x.get(key) is not None and isinstance(x.get(key), (int, float)) and math.isfinite(float(x.get(key)))]
            return float(np.max(vs)) if vs else None
        total_energy = float(env.cumulative_energy_j); remaining_energy = float(env.remaining_energy_j)
        node_counts_rs = rs.get("mec_selection_counts") or {}
        node_total = sum(int(v) for v in node_counts_rs.values())
        node_fracs = {str(i): (int(node_counts_rs.get(str(i), 0)) / node_total if node_total > 0 else None) for i in range(10)}
        expert_fracs = {k: (exp_counts.get(k, 0) / exp_tot if exp_tot > 0 else None) for k in k11c.EXPERT_ORDER}
        rec = {
            "experiment": jc.EXP, "experiment_name": jc.EXP, "algorithm": algo,
            "task_name": task_cfg["task_name"], "task_key": task_cfg["id"],
            "episode": int(ep), "task_id": task_id, "task_index": int(task["index"]),
            "task_order": task_order, "round": int(mapr.get("round", (ep - 1) // 1000 + 1)),
            "round_pos": int(mapr.get("round_pos", (ep - 1) % 1000)), "map": task["map"],
            "seed": int(args.seed), "state_dim": 159,
            "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn") else "hybrid_10x2cont",
            "success": success, "failure": env.failure, "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "service_attempt_count": int(env.service_attempt_count),
            "completed_inference_count": int(T), "valid_mec_service_count": int(T),
            "T_i": int(T), "effective_mec_service_count": int(T),
            "cumulative_e2e_ms": float(D), "d_sum_ms": float(D), "D_i_ms": float(D),
            "avg_single_step_latency_ms": L_i, "average_single_step_latency_ms": L_i, "L_i_ms": L_i,
            "mean_step_latency_ms": L_i, "cumulative_latency_ms": float(D),
            "success_single_step_latency_ms": L_i if success else None,
            "success_cumulative_e2e_ms": float(D) if success else None,
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "training_reward": float(ep_r), "formula_episode_reward": float(reward.components(D, T, success)["training_reward"]),
            "success_reward_component": float(reward.components(D, T, success)["success_reward_component"]),
            "latency_reward_component": float(reward.components(D, T, success)["latency_reward_component"]),
            "terminal_reward_component": float(term_sum), "step_reward_sum": float(r_lat_sum),
            "r_latency_sum": float(r_lat_sum), "reward_components_terminal_sum": float(term_sum),
            "history_sr_raw": float(reward.history_sr_raw), "history_sr_clipped": float(reward.history_sr_clipped),
            "history_sr_effective": float(reward.history_sr_effective),
            "latency_denominator_ms": float(reward.latency_denominator_ms),
            "sr_base": float(sr_base), "alpha_reward": 0.1, "beta_reward": 0.9,
            "zero_service_task": bool(T == 0), "no_feasible_mec_count": int(no_feasible_events),
            "no_feasible_initial": bool(no_feasible_initial), "no_feasible_after_action": bool(no_feasible_after_action),
            "energy_j": float(env.cumulative_energy_j), "remaining_energy_j": float(env.remaining_energy_j),
            "model_selection": [int(x) for x in getattr(env, "model_selection", [])],
            "expert_selection_counts": exp_counts, "expert_selection": exp_counts,
            "max_node_share": max_node_share, "action_entropy": Hn,
            "max_expert_share": max_expert_share,
            "learning_rate": float(actual_lrs["learning_rate"]), "lr": float(actual_lrs["learning_rate"]),
            "lr_actor": actual_lrs["lr_actor"], "lr_critic": actual_lrs["lr_critic"], "lr_alpha": actual_lrs["lr_alpha"],
            "route": task_cfg.get("route"), "episode_segment": ("route_h_fresh_1_6000" if task_cfg.get("route") == "H" else ("route_b_continuation_4001_6000" if is_route_b else ("route_c_fresh_1_6000" if task_cfg.get("route") == "C" else "route_a_fresh_1_4000"))),
            "epsilon": (float(epsilon_schedule(ep, int(task_cfg.get("epsilon_schedule_episodes", 4000))))
                        if algo in ("dqn", "ddqn", "ddpg", "td3", "ddpg_c", "ddpg_d") else None),
            "sac_alpha": (float(ag["log_alpha"].detach().exp().item()) if algo == "sac" else None),
            "global_step": int(global_step), "updates": int(updates), "update_count": int(updates),
            "replay_size": (int(replay.size) if hasattr(replay, "size") else 0),
            "rollout_buffer_size": int(len(ppo_buf)) if ppo_buf is not None else 0,
            **rs,
            **{k: last_metrics.get(k) for k in [
                "loss_q", "loss_pi", "loss_v", "grad_q", "grad_pi", "approx_kl", "clip_frac",
                "policy_entropy", "mec_entropy", "power_entropy", "bandwidth_entropy",
                "entropy", "total_entropy", "alpha", "alpha_pre", "alpha_clamp_low", "alpha_clamp_high",
                "alpha_bound_hit", "sac_target_entropy", "entropy_regularization_term",
                "mean_entropy_bonus", "critic_td_error", "mean_q", "mean_target_q", "td_error",
                "actor_max_prob", "actor_entropy", "ppo_epochs_done", "target_kl_early_stop",
                "critic_updates", "actor_updates", "target_updates", "ratio_mean", "ratio_std",
                "td_error_abs_mean", "td_error_signed_mean", "batch_size_actual"]},
            "variant": task_cfg.get("variant"), "task_config_id": task_cfg.get("id"),
            "batch_size_config": int(task_cfg.get("batch_size")), "fixed_lr_config": float(task_cfg.get("fixed_lr")),
            "actual_batch_size": int(last_metrics.get("batch_size_actual", task_cfg.get("batch_size"))),
            "actor_loss": last_metrics.get("loss_pi"), "critic_loss": last_metrics.get("loss_q"),
            "td_error_abs_mean": last_metrics.get("td_error_abs_mean", last_metrics.get("td_error")),
            "td_error_signed_mean": last_metrics.get("td_error_signed_mean"),
            "actor_grad_norm": last_metrics.get("grad_pi"), "critic_grad_norm": last_metrics.get("grad_q"),
            "gpu_memory_allocated_mb": (float(torch.cuda.memory_allocated(torch.device(device)) / (1024.0 * 1024.0)) if torch.cuda.is_available() else None),
            "gpu_memory_reserved_mb": (float(torch.cuda.memory_reserved(torch.device(device)) / (1024.0 * 1024.0)) if torch.cuda.is_available() else None),
            "gpu_max_memory_allocated_mb": (float(torch.cuda.max_memory_allocated(torch.device(device)) / (1024.0 * 1024.0)) if torch.cuda.is_available() else None),
            "episode_time_sec": float(ep_wall),
            "cumulative_elapsed_sec": float(cum_before + time.time() - run_t0),
            "elapsed_sec": float(run_t0 and time.time() - run_t0),
            "throughput_ep_per_min": float(60.0 / np.mean(list(recent_times))) if recent_times else None,
            "smoke": bool(args.smoke),
        }
        rec.update({
            "reward_nav": ep_rn, "reward_lat": ep_rl,
            "reward_decomposition_episode_max_error": float(ep_ctx["decomp"]["max_err"]) if algo in ("ddpg_c", "ddpg_d") else None,
            "reward_decomposition_expected_identity_error": decomp_exp_err,
            "total_energy_j": total_energy, "remaining_energy_j": remaining_energy,
            "battery_usage_ratio": total_energy / 360000.0,
            "mean_bandwidth_mhz": (float(rs["mean_bandwidth_hz"]) / 1e6 if rs.get("mean_bandwidth_hz") is not None else None),
            "sle_train": float((1.0 - 0.9 * L_i / 400.0) if (success and L_i is not None) else 0.0),
            "SLE_train": float((1.0 - 0.9 * L_i / 400.0) if (success and L_i is not None) else 0.0),
            "mec_selection_counts": node_counts_rs, "mec_selection_fractions": node_fracs,
            "expert_selection_fractions": expert_fracs,
            "node_entropy_norm": rs.get("node_entropy_norm"), "expert_entropy_norm": rs.get("expert_entropy_norm"),
            "actor_policy_entropy": last_metrics.get("actor_entropy"), "actor_max_prob": last_metrics.get("actor_max_prob"),
            "feasibility_constraint_state": {"no_feasible_mec_count": no_feasible_events, "zero_service_task": bool(T == 0),
                                             "resource_constraint_active_ratio": rs.get("resource_constraint_active_ratio"),
                                             "projection_flag_ratio": rs.get("projection_flag_ratio"),
                                             "power_oob_ratio": float(np.mean([js.get("projection_flag", False) for js in ep_steps])) if ep_steps else 0.0},
        })
        for k in ("loss_nav", "loss_lat", "mean_q_nav", "mean_q_lat", "mean_q_joint", "mean_target_q_nav", "mean_target_q_lat",
                  "td_error_nav", "td_error_lat", "td_error_joint", "td_error_signed_nav", "td_error_signed_lat",
                  "mean_r_nav", "mean_r_lat", "reward_decomposition_error_max",
                  "critic_shared_trunk_grad_norm", "critic_q_nav_head_grad_norm", "critic_q_lat_head_grad_norm",
                  "loss_nav_actor", "loss_lat_actor"):
            rec[k] = last_metrics.get(k)
        if algo == "ddpg_c":
            csteps = ep_ctx["c_steps"]; ge2 = [x for x in csteps if x.get("c_n_same_expert_effective", 0) >= 2]
            ep1 = [x for x in csteps if x.get("c_n_same_expert_effective", 0) == 1]
            cu = ep_ctx["c_upd_diag"]; cs = ep_ctx["c_sampled"]
            rec.update({
                "c_n_service_steps": len(csteps), "c_n_ge2_steps": len(ge2), "c_n_effective_eq1_steps": len(ep1),
                "c_ge2_step_fraction": (len(ge2) / len(csteps) if csteps else None),
                "c_same_expert_selected_is_min_latency_rate_all": (float(np.mean([1.0 if x["c_same_expert_selected_is_min_latency"] else 0.0 for x in csteps])) if csteps else None),
                "c_same_expert_selected_is_min_latency_rate_ge2": (float(np.mean([1.0 if x["c_same_expert_selected_is_min_latency"] else 0.0 for x in ge2])) if ge2 else None),
                "c_same_expert_latency_regret_ms_mean_all": _avg_rows(csteps, "c_same_expert_latency_regret_ms"),
                "c_same_expert_latency_regret_ms_mean_ge2": _avg_rows(ge2, "c_same_expert_latency_regret_ms"),
                "c_same_expert_latency_regret_ms_max_all": _max_rows(csteps, "c_same_expert_latency_regret_ms"),
                "c_same_expert_latency_regret_ms_max_ge2": _max_rows(ge2, "c_same_expert_latency_regret_ms"),
                "c_same_expert_effective_range_ms_mean_ge2": _avg_rows(ge2, "c_same_expert_effective_range_ms"),
                "c_same_expert_feasible_range_ms_mean_ge2": _avg_rows(ge2, "c_same_expert_feasible_range_ms"),
                "c_same_expert_n_effective_mean": (float(np.mean([x["c_n_same_expert_effective"] for x in csteps])) if csteps else None),
                "c_same_expert_qnav_absdiff_mean_update": _avg_rows(cu, "c_same_expert_qnav_absdiff_mean"),
                "c_same_expert_qnav_absdiff_max_update": _max_rows(cu, "c_same_expert_qnav_absdiff_max"),
                "c_same_expert_qlat_absdiff_mean_update": _avg_rows(cu, "c_same_expert_qlat_absdiff_mean"),
                "c_same_expert_qlat_range_mean_update": _avg_rows(cu, "c_same_expert_qlat_range_mean"),
                "c_same_expert_qnav_absdiff_mean_sampled": _avg_rows(cs, "c_same_expert_qnav_absdiff_mean"),
                "c_same_expert_qlat_absdiff_mean_sampled": _avg_rows(cs, "c_same_expert_qlat_absdiff_mean"),
                "c_joint_q_latency_pearson_sampled": _avg_rows(cs, "c_joint_q_latency_pearson"),
                "c_joint_q_latency_spearman_sampled": _avg_rows(cs, "c_joint_q_latency_spearman"),
                "c_n_sampled_critic_states": len(cs),
            })
        if algo == "ddpg_d":
            dd = ep_ctx["d_diag"]; roll = list(d_roll)
            rec["d_updates_ep"] = len(dd)
            for scope_name, rows in (("ep", dd), ("roll", roll)):
                rec[f"d_{scope_name}_conflict_rate_shared"] = _avg_rows(rows, "conflict_shared")
                rec[f"d_{scope_name}_conflict_rate_mec"] = _avg_rows(rows, "conflict_mec")
                rec[f"d_{scope_name}_conflict_rate_whole"] = _avg_rows(rows, "conflict_whole")
                rec[f"d_{scope_name}_actor_cos_nav_lat"] = _avg_rows(rows, "actor_cos_nav_lat")
                rec[f"d_{scope_name}_base_harm_rate_shared"] = _avg_rows(rows, "base_harm_shared")
                rec[f"d_{scope_name}_base_harm_rate_mec"] = _avg_rows(rows, "base_harm_mec")
                rec[f"d_{scope_name}_projection_rate_shared"] = _avg_rows(rows, "projection_shared")
                rec[f"d_{scope_name}_projection_rate_mec"] = _avg_rows(rows, "projection_mec")
                rec[f"d_{scope_name}_projection_rate_any"] = _avg_rows(rows, "projection_any")
                rec[f"d_{scope_name}_grad_norm_nav_shared"] = _avg_rows(rows, "grad_norm_nav_shared")
                rec[f"d_{scope_name}_grad_norm_nav_mec"] = _avg_rows(rows, "grad_norm_nav_mec")
                rec[f"d_{scope_name}_grad_norm_lat_shared"] = _avg_rows(rows, "grad_norm_lat_shared")
                rec[f"d_{scope_name}_grad_norm_lat_mec"] = _avg_rows(rows, "grad_norm_lat_mec")
                rec[f"d_{scope_name}_actor_grad_norm_nav"] = _avg_rows(rows, "actor_grad_norm_nav")
                rec[f"d_{scope_name}_actor_grad_norm_lat"] = _avg_rows(rows, "actor_grad_norm_lat")
                rec[f"d_{scope_name}_correction_rel_shared"] = _avg_rows(rows, "correction_rel_shared")
                rec[f"d_{scope_name}_correction_rel_mec"] = _avg_rows(rows, "correction_rel_mec")
                rec[f"d_{scope_name}_correction_rel_whole"] = _avg_rows(rows, "correction_rel_whole")
                rec[f"d_{scope_name}_norm_before_proj_shared"] = _avg_rows(rows, "norm_before_proj_shared")
                rec[f"d_{scope_name}_norm_after_proj_shared"] = _avg_rows(rows, "norm_after_proj_shared")
                rec[f"d_{scope_name}_norm_before_proj_mec"] = _avg_rows(rows, "norm_before_proj_mec")
                rec[f"d_{scope_name}_norm_after_proj_mec"] = _avg_rows(rows, "norm_after_proj_mec")
                rec[f"d_{scope_name}_norm_before_proj_whole"] = _avg_rows(rows, "norm_before_proj_whole")
                rec[f"d_{scope_name}_norm_after_proj_whole"] = _avg_rows(rows, "norm_after_proj_whole")
                rec[f"d_{scope_name}_dot_after_nav_shared"] = _avg_rows(rows, "dot_after_nav_shared")
                rec[f"d_{scope_name}_dot_after_nav_mec"] = _avg_rows(rows, "dot_after_nav_mec")
                rec[f"d_{scope_name}_adam_cos_nav_whole"] = _avg_rows(rows, "adam_cos_nav_whole")
                rec[f"d_{scope_name}_adam_cos_nav_shared"] = _avg_rows(rows, "adam_cos_nav_shared")
                rec[f"d_{scope_name}_adam_cos_nav_mec"] = _avg_rows(rows, "adam_cos_nav_mec")
                rec[f"d_{scope_name}_adam_cos_nav_power"] = _avg_rows(rows, "adam_cos_nav_power")
                rec[f"d_{scope_name}_adam_cos_nav_bandwidth"] = _avg_rows(rows, "adam_cos_nav_bandwidth")
                rec[f"d_{scope_name}_clip_fraction"] = _avg_rows(rows, "clip_applied")
                rec[f"d_{scope_name}_grad_clip_ratio_mean"] = _avg_rows(rows, "grad_clip_ratio")
                rec[f"d_{scope_name}_actor_grad_norm_before_clip"] = _avg_rows(rows, "actor_grad_norm_before_clip")
                rec[f"d_{scope_name}_cos_nav_lat_shared"] = _avg_rows(rows, "cos_nav_lat_shared")
                rec[f"d_{scope_name}_cos_nav_lat_mec"] = _avg_rows(rows, "cos_nav_lat_mec")
                rec[f"d_{scope_name}_dot_nav_lat_whole"] = _avg_rows(rows, "dot_nav_lat_whole")
        hist_f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); hist_f.flush()
        steps_f.flush(); offline_f.flush()
        hist_count += 1
        # checkpointing
        save_every = int(args.save_every)
        rng_state = {"rng": rng.bit_generator.state,
                     "torch": torch.get_rng_state().tolist(),
                     "cuda": [x.tolist() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                     "numpy": np.random.get_state(), "python": random.getstate()}
        if (not args.smoke) and (ep % save_every == 0 or ep == int(args.episodes)):
            save_checkpoint(out / "last.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn") else None))
        if (not args.smoke) and (ep % 500 == 0 or ep == int(args.episodes)):
            save_checkpoint(out / f"stage_{ep}.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn") else None))
        if args.smoke and (ep % 10 == 0 or ep == int(args.episodes)):
            save_checkpoint(out / f"smoke_ep{ep}.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=True, nstep=(nstep if algo in ("dqn", "ddqn") else None))
        if ep % 100 == 0 or ep == int(args.episodes) or args.smoke:
            print(f"[{algo}] episode {ep}/{args.episodes} step={global_step} updates={updates} "
                  f"epR={ep_r:.4f} SR={1 if success else 0} T={T} L={L_i} "
                  f"P={rs.get('mean_power_w')} B={rs.get('mean_bandwidth_hz')} "
                  f"sat95=({rs.get('power_sat95')},{rs.get('bandwidth_sat95')},{rs.get('joint_sat95')})",
                  flush=True)
    # final flush & save
    if not args.smoke and hist_count >= int(args.episodes):
        save_checkpoint(out / "last.pt", algo, ag, task_cfg, int(args.episodes), global_step, updates,
                        reward, replay, ppo_buf, {}, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn") else None))
        save_checkpoint(out / f"stage_{int(args.episodes)}.pt", algo, ag, task_cfg, int(args.episodes),
                        global_step, updates, reward, replay, ppo_buf, {}, rng_state, last_metrics, hist_count, nstep=(nstep if algo in ("dqn", "ddqn") else None))
        (out / "DONE").write_text(json.dumps({"episode": int(args.episodes), "time": jc.now_bjt(),
                                             "route": task_cfg.get("route"), "start_episode": int(task_cfg.get("start_episode", 0)),
                                             "new_episodes_completed": int(hist_count) - int(task_cfg.get("start_episode", 0)),
                                             "hist_rows": int(hist_count),
                                             "global_step": global_step, "updates": updates}, indent=2))
    if grad_diag_f is not None:
        try: grad_diag_f.flush(); grad_diag_f.close()
        except Exception: pass
    if mech_diag_f is not None:
        try: mech_diag_f.flush(); mech_diag_f.close()
        except Exception: pass
    hist_f.close(); upd_f.close(); steps_f.close(); offline_f.close()
    print(json.dumps({"done": True, "algorithm": algo, "episodes": int(args.episodes),
                      "hist_count": hist_count, "updates": updates, "global_step": global_step,
                      "elapsed_sec": time.time() - run_t0, "smoke": bool(args.smoke)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
