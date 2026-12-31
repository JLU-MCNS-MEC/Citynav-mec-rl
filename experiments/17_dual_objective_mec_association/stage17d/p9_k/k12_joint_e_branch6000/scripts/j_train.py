#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 trainer: DDQN-Branch full-state continuation Ep4001-6000 and DQN-Branch fresh Ep1-6000.
Action Branching BranchQNet 21->240 shared by both; only bootstrap target differs: DDQN true Double DQN (online select, target evaluate) vs DQN standard target max over feasible actions."""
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
import k11_common as k11c
import k10_common as k10c
import train17c as base17
from train_p6 import epsilon as epsilon_schedule
from k11_common import make_k11_reward

ALGOS = ["ddqn_branch", "dqn_branch"]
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
    elif algo in ("sac", "sac_hybrid"):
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
    elif algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch"):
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
    elif algo in ("sac", "sac_hybrid"):
        out["lr_actor"] = first_lr(ag.get("opt_pi")); out["lr_critic"] = first_lr(ag.get("opt_q")); out["lr_alpha"] = first_lr(ag.get("opt_alpha"))
    elif algo in ("ddpg", "td3", "ddpg_a", "ddpg_b"):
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
    if algo == "ppo":
        ac = jn.JointActorCritic(159, h, n_mec=10, stochastic=True, with_value=True).to(device)
        return {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=5e-4)}
    if algo == "sac_hybrid":
        ac = jn.JointActorCritic(159, h, n_mec=10, stochastic=True, with_value=False).to(device)
        q1 = jn.JointCritic(159, h, n_mec=10).to(device); q2 = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t = jn.JointCritic(159, h, n_mec=10).to(device); q2t = jn.JointCritic(159, h, n_mec=10).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        with torch.no_grad(): log_alpha.fill_(math.log(float(cfg["sac_alpha_init"])))
        lr = float(cfg.get("lr_start", 3e-4)); alr = float(cfg.get("alpha_lr", 3e-4))
        return {"ac": ac, "q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "log_alpha": log_alpha,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
                "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr),
                "opt_alpha": torch.optim.Adam([log_alpha], lr=alr),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    if algo in ("ddqn_branch", "dqn_branch"):
        q = jn.BranchQNet(159, h, n_mec=10, n_power=4, n_bw=6).to(device)
        qt = jn.BranchQNet(159, h, n_mec=10, n_power=4, n_bw=6).to(device)
        qt.load_state_dict(q.state_dict())
        lr = float(cfg.get("lr_start", 1e-4))
        return {"q": q, "qt": qt, "opt": torch.optim.Adam(q.parameters(), lr=lr), "critic_updates": 0, "target_updates": 0}
    if algo in ("ddpg", "ddpg_a", "ddpg_b"):
        if algo == "ddpg_a":
            pi = jn.JointActorConditional(159, h, n_mec=10).to(device)
            pit = jn.JointActorConditional(159, h, n_mec=10).to(device)
        else:
            pi = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
            pit = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False).to(device)
        pit.load_state_dict(pi.state_dict())
        lr = float(cfg["fixed_lr"])
        if algo == "ddpg_b":
            q = jn.DualCritic(159, h, n_mec=10).to(device); qt = jn.DualCritic(159, h, n_mec=10).to(device)
        else:
            q = jn.JointCritic(159, h, n_mec=10).to(device); qt = jn.JointCritic(159, h, n_mec=10).to(device)
        qt.load_state_dict(q.state_dict())
        return {"pi": pi, "pit": pit, "q": q, "qt": qt,
                "opt_q": torch.optim.Adam(q.parameters(), lr=lr), "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr),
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
    if algo == "sac_hybrid":
        out = ag["ac"](st); logits = out["logits"]; p = jn.masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12: return None
        if not explore:
            mec = int(torch.argmax(p[0]).item()); z_p = out["mu_p"][0]; z_b = out["mu_b"][0]
            u_p = torch.tanh(z_p); u_b = torch.tanh(z_b); lp_total = None
        else:
            mec = int(torch.multinomial(p[0], 1).item())
            mu_p = out["mu_p"][0]; ls_p = out["logstd_p"][0]; mu_b = out["mu_b"][0]; ls_b = out["logstd_b"][0]
            z_p = mu_p + torch.exp(ls_p) * torch.randn_like(mu_p); z_b = mu_b + torch.exp(ls_b) * torch.randn_like(mu_b)
            u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
            lp = (torch.log(p[0, mec] + 1e-12)
                  + jn.normalized_continuous_logprob(z_p.reshape(1), mu_p.reshape(1), ls_p.reshape(1)).reshape(())
                  + jn.normalized_continuous_logprob(z_b.reshape(1), mu_b.reshape(1), ls_b.reshape(1)).reshape(()))
            lp_total = float(lp.detach())
        p_lo = p_lo_np[mec]; b_lo = b_lo_np[mec]
        P, B = env.phys.continuous_to_physical(float(u_p), float(u_b), {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        detP, detB = env.phys.continuous_to_physical(float(torch.tanh(out["mu_p"][0])), float(torch.tanh(out["mu_b"][0])), {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        raw_out = {"logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()], "mec": mec,
                   "mu_p": float(out["mu_p"][0]), "mu_b": float(out["mu_b"][0]), "logstd_p": float(out["logstd_p"][0]), "logstd_b": float(out["logstd_b"][0]),
                   "z_p": float(z_p), "z_b": float(z_b), "u_p": float(u_p), "u_b": float(u_b),
                   "sampled_power_w": float(P), "sampled_bandwidth_hz": float(B),
                   "deterministic_mean_power_w": float(detP), "deterministic_mean_bandwidth_hz": float(detB), "logp_normalized": lp_total}
        return {"mec": mec, "P": P, "B": B, "u_P": float(u_p), "u_B": float(u_b), "z_p": float(z_p), "z_b": float(z_b),
                "logp": lp_total, "val": None, "exploration_flag": bool(explore), "policy_entropy": None, "raw_policy_output": raw_out}
    if algo == "ddpg_a":
        eps = float(epsilon_schedule(ep, int(cfg["epsilon_schedule_episodes"])))
        is_explore = bool(explore and (rng.random() < eps))
        out = ag["pi"](st); p = jn.masked_softmax(out["logits"], mk)
        if float(p.sum()) < 1e-12: return None
        uP_nodes = out["raw_u_p_nodes"][0].detach().cpu().numpy(); uB_nodes = out["raw_u_b_nodes"][0].detach().cpu().numpy()
        P_nodes = p_lo_np + 0.5 * (uP_nodes + 1.0) * (ja.P_MAX_W - p_lo_np)
        B_nodes = b_lo_np + 0.5 * (uB_nodes + 1.0) * (ja.B_MAX_HZ - b_lo_np)
        if is_explore:
            idx = np.flatnonzero(mask_np > 0.5); mec = int(rng.choice(idx))
            u_p = float(rng.uniform(-1.0, 1.0)); u_b = float(rng.uniform(-1.0, 1.0))
        else:
            mec = int(torch.argmax(p[0]).item()); u_p = float(uP_nodes[mec]); u_b = float(uB_nodes[mec])
        p_lo = p_lo_np[mec]; b_lo = b_lo_np[mec]
        P, B = env.phys.continuous_to_physical(u_p, u_b, {"feasible": True, "P_lo": p_lo, "B_lo": b_lo})
        raw_out = {"exploration_uniform": bool(is_explore), "epsilon": eps,
                   "logits": [round(float(x), 6) for x in out["logits"][0].detach().cpu().numpy()], "mec": mec, "u_p": u_p, "u_b": u_b,
                   "node_raw_u_p": [float(x) for x in uP_nodes], "node_raw_u_b": [float(x) for x in uB_nodes],
                   "node_power_w": [float(x) for x in P_nodes], "node_bandwidth_hz": [float(x) for x in B_nodes]}
        return {"mec": mec, "P": P, "B": B, "u_P": u_p, "u_B": u_b, "z_p": u_p, "z_b": u_b, "logp": None, "val": None,
                "exploration_flag": is_explore, "policy_entropy": None, "raw_policy_output": raw_out, "epsilon": eps}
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
                  "mean_uplink_rate_bps", "mean_uplink_latency_ms", "mean_transmission_energy_j",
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
    return {"loss_q": float(loss_q.detach()), "loss_pi": float(loss_pi.detach()), "loss_actor": float(loss_pi.detach()),
            "grad_q": float(gn_q), "grad_pi": float(gn_pi),
            "mean_q": float(q.detach().mean()), "mean_target_q": float(tgt.mean()),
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


def _param_grad_norm(params):
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.detach().pow(2).sum())
    return math.sqrt(tot)

def decompose_k10a_step(r_original, rl, term, done, success, T):
    """Unweighted K10-A decomposition: r_original = 0.1*r_nav + 0.9*r_lat.
    r_nav = success terminal indicator (done & success & T>0); r_lat = -(c_t-c_prev) + 1[done & T>0].
    Zero-service terminal: both 0. Returns (r_nav, r_lat, max_identity_error)."""
    D = bool(done); S = bool(success); T = int(T); r0 = float(r_original); rl = float(rl)
    if D and T <= 0:
        rn = 0.0; rla = 0.0
    else:
        rn = 1.0 if (D and S and T > 0) else 0.0
        rla = rl / 0.9 + (1.0 if (D and T > 0) else 0.0)
    exp_term = (0.9 + 0.1 * (1.0 if S else 0.0)) if (D and T > 0) else 0.0
    weighted = 0.1 * rn + 0.9 * rla
    err = max(abs((rl + exp_term) - r0), abs(weighted - r0))
    if err > 1e-7:
        raise RuntimeError(f"reward decomposition identity failed err={err} r0={r0} rl={rl} term={exp_term} D={D} S={S} T={T} rn={rn} rla={rla}")
    return rn, rla, err

def q_all_mec_conditional(qnet, s, p_lo, b_lo, u_p_nodes, u_b_nodes):
    Bsz = s.shape[0]
    P = p_lo + 0.5 * (u_p_nodes + 1.0) * (ja.P_MAX_W - p_lo)
    Bw = b_lo + 0.5 * (u_b_nodes + 1.0) * (ja.B_MAX_HZ - b_lo)
    pn = torch.clamp((P - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
    bn = torch.clamp((Bw - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
    s_exp = s[:, None, :].expand(Bsz, 10, s.shape[1]).reshape(Bsz * 10, s.shape[1])
    act = torch.zeros(Bsz * 10, 12, device=s.device, dtype=torch.float32)
    act[:, :10] = torch.eye(10, device=s.device, dtype=torch.float32).repeat(Bsz, 1)
    act[:, 10] = pn.reshape(-1); act[:, 11] = bn.reshape(-1)
    q = qnet(s_exp, act).reshape(Bsz, 10)
    return q, P, Bw, pn, bn

def q_all_mec_dual(qnet, s, p_lo, b_lo, u_p, u_b):
    Bsz = s.shape[0]
    P = p_lo + 0.5 * (u_p[:, None] + 1.0) * (ja.P_MAX_W - p_lo)
    Bw = b_lo + 0.5 * (u_b[:, None] + 1.0) * (ja.B_MAX_HZ - b_lo)
    pn = torch.clamp((P - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
    bn = torch.clamp((Bw - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
    s_exp = s[:, None, :].expand(Bsz, 10, s.shape[1]).reshape(Bsz * 10, s.shape[1])
    act = torch.zeros(Bsz * 10, 12, device=s.device, dtype=torch.float32)
    act[:, :10] = torch.eye(10, device=s.device, dtype=torch.float32).repeat(Bsz, 1)
    act[:, 10] = pn.reshape(-1); act[:, 11] = bn.reshape(-1)
    out = qnet(s_exp, act)
    return out["q_nav"].reshape(Bsz, 10), out["q_lat"].reshape(Bsz, 10)

def _spearman_manual(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12: return None
    rx = np.argsort(np.argsort(x)).astype(np.float64); ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])

def update_sac_hybrid(ag, batch, device, cfg):
    """SAC-Hybrid: unified normalized [-1,1] resource log-probability for Actor/Critic/Temperature.
    No physical affine scale term in log_probs/entropy; physical mapping for Critic inputs unchanged.
    Temperature uses the same pre-update policy distribution and same reparameterized sample, detached."""
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; d = batch["d"]
    gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    log_alpha_pre = float(ag["log_alpha"].detach().item()); alpha_pre = math.exp(log_alpha_pre)
    alpha = ag["log_alpha"].detach().exp()
    # ---- target V(s') with normalized joint log-prob ----
    with torch.no_grad():
        out2 = ag["ac"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        eps_p2 = torch.randn_like(out2["mu_p"]); eps_b2 = torch.randn_like(out2["mu_b"])
        z2p = out2["mu_p"] + torch.exp(out2["logstd_p"]) * eps_p2
        z2b = out2["mu_b"] + torch.exp(out2["logstd_b"]) * eps_b2
        u2p = torch.tanh(z2p); u2b = torch.tanh(z2b)
        logpi_p2 = jn.normalized_continuous_logprob(z2p, out2["mu_p"], out2["logstd_p"])
        logpi_b2 = jn.normalized_continuous_logprob(z2b, out2["mu_b"], out2["logstd_b"])
        logp_m2 = torch.log(p2 + 1e-12)
        joint_logp2 = logp_m2 + logpi_p2[:, None] + logpi_b2[:, None]
        qmin2_all = torch.min(q_all_mec(ag["q1t"], s2, p_lo2, b_lo2, u2p, u2b),
                              q_all_mec(ag["q2t"], s2, p_lo2, b_lo2, u2p, u2b))
        v2_m = qmin2_all - alpha * joint_logp2
        v2 = (p2 * v2_m).sum(1)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        tgt = r + gamma * torch.where(live, v2, torch.zeros_like(v2))
    # ---- critics (same physical normalized state/action inputs; target from normalized logp) ----
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    q1 = ag["q1"](s, act_vec); q2 = ag["q2"](s, act_vec)
    lq1 = F.smooth_l1_loss(q1, tgt); lq2 = F.smooth_l1_loss(q2, tgt)
    loss_q = lq1 + lq2
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = jn.grad_norm(list(ag["q1"].parameters()) + list(ag["q2"].parameters()))
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite SAC-Hybrid critic grad")
    torch.nn.utils.clip_grad_norm_(list(ag["q1"].parameters()) + list(ag["q2"].parameters()), float(cfg.get("sac_critic_clip", 1.0)))
    ag["opt_q"].step()
    # ---- actor: same pre-update distribution and one shared reparameterized sample ----
    out = ag["ac"](s)
    p = jn.masked_softmax(out["logits"], mask)
    eps_p = torch.randn_like(out["mu_p"]); eps_b = torch.randn_like(out["mu_b"])
    z_p = out["mu_p"] + torch.exp(out["logstd_p"]) * eps_p
    z_b = out["mu_b"] + torch.exp(out["logstd_b"]) * eps_b
    u_p = torch.tanh(z_p); u_b = torch.tanh(z_b)
    logpi_p = jn.normalized_continuous_logprob(z_p, out["mu_p"], out["logstd_p"])
    logpi_b = jn.normalized_continuous_logprob(z_b, out["mu_b"], out["logstd_b"])
    logp_m = torch.log(p + 1e-12)
    joint_logp = logp_m + logpi_p[:, None] + logpi_b[:, None]
    qmin_all = torch.min(q_all_mec(ag["q1"], s, p_lo, b_lo, u_p, u_b),
                         q_all_mec(ag["q2"], s, p_lo, b_lo, u_p, u_b))
    loss_pi = (p * (alpha * joint_logp - qmin_all)).sum(1).mean()
    # entropy of the exact pre-update distribution & sample for temperature update (detached)
    with torch.no_grad():
        H_mec = -(p * torch.log(p + 1e-12)).sum(1)
        H_power = -logpi_p
        H_bandwidth = -logpi_b
        H_joint = H_mec + H_power + H_bandwidth
        k = mask.sum(1)
        h_target = float(cfg["sac_eta"]) * (torch.log(k.clamp(min=1.0)) + 2.0 * math.log(2.0))
        valid = k > 0.5
        # sampled/deterministic physical resource weighted by pre-update MEC probs
        P_all = p_lo + 0.5 * (u_p[:, None] + 1.0) * (ja.P_MAX_W - p_lo)
        B_all = b_lo + 0.5 * (u_b[:, None] + 1.0) * (ja.B_MAX_HZ - b_lo)
        mean_P_sampled = float((p * P_all).sum(1).mean()); mean_B_sampled = float((p * B_all).sum(1).mean())
        u_p_mu = torch.tanh(out["mu_p"]); u_b_mu = torch.tanh(out["mu_b"])
        P_mu = p_lo + 0.5 * (u_p_mu[:, None] + 1.0) * (ja.P_MAX_W - p_lo)
        B_mu = b_lo + 0.5 * (u_b_mu[:, None] + 1.0) * (ja.B_MAX_HZ - b_lo)
        mean_P_det = float((p * P_mu).sum(1).mean()); mean_B_det = float((p * B_mu).sum(1).mean())
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    gn_pi = jn.grad_norm(ag["ac"].parameters())
    if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite SAC-Hybrid actor grad")
    torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
    ag["opt_pi"].step()
    # post-update entropy with same saved eps and state (diagnostic only)
    with torch.no_grad():
        out_after = ag["ac"](s)
        p_after = jn.masked_softmax(out_after["logits"], mask)
        zp_a = out_after["mu_p"] + torch.exp(out_after["logstd_p"]) * eps_p
        zb_a = out_after["mu_b"] + torch.exp(out_after["logstd_b"]) * eps_b
        logpi_pa = jn.normalized_continuous_logprob(zp_a, out_after["mu_p"], out_after["logstd_p"])
        logpi_ba = jn.normalized_continuous_logprob(zb_a, out_after["mu_b"], out_after["logstd_b"])
        H_after = (-(p_after * torch.log(p_after + 1e-12)).sum(1) - logpi_pa - logpi_ba)
    # ---- temperature update (same pre-update distribution/sample, detached) ----
    loss_alpha_val = None; clamped_low = False; clamped_high = False
    if bool(valid.any()) and bool(cfg["sac_auto_alpha"]):
        loss_alpha = (ag["log_alpha"] * (H_joint.detach() - h_target.detach()))[valid].mean()
        ag["opt_alpha"].zero_grad(); loss_alpha.backward(); ag["opt_alpha"].step()
        with torch.no_grad():
            pre = float(ag["log_alpha"].item()); lo = math.log(float(cfg["sac_alpha_min"])); hi = math.log(float(cfg["sac_alpha_max"]))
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
        "alpha_clamp_low": bool(clamped_low), "alpha_clamp_high": bool(clamped_high), "alpha_bound_hit": bool(clamped_low or clamped_high),
        "alpha_min": float(cfg["sac_alpha_min"]), "alpha_max": float(cfg["sac_alpha_max"]),
        "sac_eta": float(cfg["sac_eta"]), "sac_target_entropy_coef": float(cfg["sac_eta"]),
        "mec_entropy": float(H_mec.mean()), "power_entropy": float(H_power.mean()), "bandwidth_entropy": float(H_bandwidth.mean()),
        "entropy": float(H_joint.mean()), "total_entropy": float(H_joint.mean()),
        "entropy_after_update": float(H_after.mean()), "entropy_before_minus_after": float((H_joint - H_after).mean()),
        "sac_target_entropy": float(h_target.mean()), "entropy_gap": float((H_joint - h_target).mean()),
        "entropy_regularization_term": float(alpha_post * H_joint.mean()), "mean_entropy_bonus": float(alpha_post * H_joint.mean()),
        "mean_env_reward": float(r.mean()), "mean_bellman_target": float(tgt.mean()),
        "mean_q1": float(q1.detach().mean()), "mean_q2": float(q2.detach().mean()),
        "mean_q": float(qmin_all.detach().mean()), "mean_bellman_target": float(tgt.mean()),
        "q_value": float(qmin_all.detach().mean()), "critic_td_error": float((q1.detach() - tgt).abs().mean()),
        "td_error": float((q1.detach() - tgt).abs().mean()), "td_error_q2": float((q2.detach() - tgt).abs().mean()),
        "td_error_signed": float((q1.detach() - tgt).mean()),
        "actor_max_prob": float(p.max(1).values.mean()), "feasible_action_count_mean": float(k.mean()),
        "gaussian_mean_mu_p": float(out["mu_p"].detach().mean()), "gaussian_std_p": float(torch.exp(out["logstd_p"]).detach().mean()),
        "gaussian_mean_mu_b": float(out["mu_b"].detach().mean()), "gaussian_std_b": float(torch.exp(out["logstd_b"]).detach().mean()),
        "sampled_resource_power_w_mean": mean_P_sampled, "sampled_resource_bandwidth_mhz_mean": mean_B_sampled/1e6,
        "deterministic_mean_power_w": mean_P_det, "deterministic_mean_bandwidth_mhz": mean_B_det/1e6,
        "sac_logprob_coordinate": "normalized_u_pm1_no_affine_scale", "critic_updates": int(ag["critic_updates"]),
    }

def update_ddpg_a(ag, batch, device, cfg):
    """DDPG-A: MEC-conditioned resource actor (30 outputs); single critic; per-node own resource only."""
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; d = batch["d"]; gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        a2 = torch.argmax(p2, 1)
        uP_sel = out2["raw_u_p_nodes"].gather(1, a2[:, None]).squeeze(1)
        uB_sel = out2["raw_u_b_nodes"].gather(1, a2[:, None]).squeeze(1)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1); b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (uP_sel + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (uB_sel + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = jn.make_action_vector_onehot(a2, pn2, bn2)
        qn = ag["qt"](s2, act2)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        tgt = r + gamma * torch.where(live, qn, torch.zeros_like(qn))
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    q = ag["q"](s, act_vec)
    loss_q = F.smooth_l1_loss(q, tgt)
    td_err = float((q.detach() - tgt).abs().mean())
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = _param_grad_norm(ag["q"].parameters())
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite DDPG-A critic grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), 1.0); ag["opt_q"].step()
    out = ag["pi"](s)
    p = jn.masked_softmax(out["logits"], mask)
    u_p_nodes = out["raw_u_p_nodes"]; u_b_nodes = out["raw_u_b_nodes"]
    q_all, P_nodes, B_nodes, pn_nodes, bn_nodes = q_all_mec_conditional(ag["q"], s, p_lo, b_lo, u_p_nodes, u_b_nodes)
    loss_pi = -(q_all * p).sum(1).mean()
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    # branch gradient norms before clip
    gn_pi = _param_grad_norm(ag["pi"].parameters())
    gn_power = _param_grad_norm(ag["pi"].power_head.parameters())
    gn_bw = _param_grad_norm(ag["pi"].bw_head.parameters())
    gn_mec = _param_grad_norm(ag["pi"].mec_head.parameters())
    if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite DDPG-A actor grad")
    torch.nn.utils.clip_grad_norm_(ag["pi"].parameters(), 1.0); ag["opt_pi"].step()
    jn.soft_update(ag["qt"], ag["q"], tau); jn.soft_update(ag["pit"], ag["pi"], tau)
    ag["critic_updates"] += 1; ag["actor_updates"] += 1
    with torch.no_grad():
        feas = mask > 0.5
        # per-node statistics over feasible nodes in batch
        def node_stats(X):
            means = []; stds = []
            for m_i in range(10):
                v = X[:, m_i][feas[:, m_i]]
                means.append(float(v.mean()) if v.numel() else None)
                stds.append(float(v.std(unbiased=False)) if v.numel() > 1 else 0.0)
            return means, stds
        p_means, p_stds = node_stats(P_nodes); b_means, b_stds = node_stats(B_nodes)
        # difference across feasible nodes per sample
        cnt_f = feas.sum(1)
        p_range = (torch.where(feas, P_nodes, torch.full_like(P_nodes, -1e9)).max(1).values
                   - torch.where(feas, P_nodes, torch.full_like(P_nodes, 1e9)).min(1).values)
        b_range = (torch.where(feas, B_nodes, torch.full_like(B_nodes, -1e9)).max(1).values
                   - torch.where(feas, B_nodes, torch.full_like(B_nodes, 1e9)).min(1).values)
        p_range = p_range[cnt_f >= 1]; b_range = b_range[cnt_f >= 1]
        # selected (greedy) node resources/probs, Q for selected node, prob-Q rank consistency
        a_sel = torch.argmax(p, 1)
        sel_P = P_nodes.gather(1, a_sel[:, None]).squeeze(1); sel_B = B_nodes.gather(1, a_sel[:, None]).squeeze(1)
        sel_Q = q_all.gather(1, a_sel[:, None]).squeeze(1)
        qmeans = []; qstds = []
        for m_i in range(10):
            v = q_all[:, m_i][feas[:, m_i]]; qmeans.append(float(v.mean()) if v.numel() else None); qstds.append(float(v.std(unbiased=False)) if v.numel() > 1 else 0.0)
        sp_list = []; top1_agree = 0; n_valid = 0
        for bi in range(s.shape[0]):
            idx = torch.nonzero(feas[bi], as_tuple=False).flatten()
            if idx.numel() < 2: continue
            pv = p[bi, idx].detach().cpu().numpy(); qv = q_all[bi, idx].detach().cpu().numpy()
            r = _spearman_manual(pv, qv)
            if r is not None: sp_list.append(r)
            top1_agree += int(int(idx[int(np.argmax(pv))]) == int(idx[int(np.argmax(qv))])); n_valid += 1
        # weighted selected resource and saturation (actor-greedy selected node)
        sel_P_mean = float(sel_P.mean()); sel_B_mean = float(sel_B.mean())
        allP = P_nodes[feas]; allB = B_nodes[feas]
        satP95 = float((allP >= 0.95*ja.P_MAX_W).float().mean()) if allP.numel() else None
        satB95 = float((allB >= 0.95*ja.B_MAX_HZ).float().mean()) if allB.numel() else None
        satJ95 = float(((allP >= 0.95*ja.P_MAX_W) & (allB >= 0.95*ja.B_MAX_HZ)).float().mean()) if allP.numel() else None
    return {"loss_q": float(loss_q.detach()), "loss_pi": float(loss_pi.detach()), "loss_actor": float(loss_pi.detach()),
            "grad_q": float(gn_q), "grad_pi": float(gn_pi),
            "grad_power_head": float(gn_power), "grad_bw_head": float(gn_bw), "grad_mec_head": float(gn_mec),
            "mean_q": float(q.detach().mean()), "mean_target_q": float(tgt.mean()), "td_error": td_err,
            "actor_max_prob": float(p.max(1).values.mean()), "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
            "node_power_means": p_means, "node_power_stds": p_stds, "node_bandwidth_means": b_means, "node_bandwidth_stds": b_stds,
            "node_power_range_mean": float(p_range.mean()) if p_range.numel() else None, "node_bandwidth_range_mean": float(b_range.mean()) if b_range.numel() else None,
            "selected_node_power_mean": sel_P_mean, "selected_node_bandwidth_mean": sel_B_mean, "selected_node_q_mean": float(sel_Q.mean()),
            "node_q_means": qmeans, "prob_q_spearman": float(np.mean(sp_list)) if sp_list else None,
            "prob_q_top1_agreement": (top1_agree/n_valid if n_valid else None),
            "conditional_node_power_sat95": satP95, "conditional_node_bandwidth_sat95": satB95, "conditional_node_joint_sat95": satJ95,
            "critic_updates": int(ag["critic_updates"]), "actor_updates": int(ag["actor_updates"]), "target_updates": int(ag["target_updates"])}

def _ddpg_b_targets_and_q(ag, batch, gamma):
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    rn = batch["r_nav"]; rl = batch["r_lat"]; d = batch["d"]
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        a2 = torch.argmax(p2, 1)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1); b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (out2["raw_u_p"] + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (out2["raw_u_b"] + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = jn.make_action_vector_onehot(a2, pn2, bn2)
        t2 = ag["qt"](s2, act2)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        y_nav = rn + gamma * torch.where(live, t2["q_nav"], torch.zeros_like(t2["q_nav"]))
        y_lat = rl + gamma * torch.where(live, t2["q_lat"], torch.zeros_like(t2["q_lat"]))
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    qout = ag["q"](s, act_vec)
    return qout["q_nav"], qout["q_lat"], y_nav, y_lat, live

def ddpg_b_diag(ag, replay, device, cfg):
    """Diagnostic gradient norms/conflict and stage value errors; no optimizer step, no gradient modification."""
    batch = replay.sample(int(cfg["batch_size"]), device)
    s = batch["s"]; mask = batch["mask"]; p_lo = batch["p_lo"]; b_lo = batch["b_lo"]; nav_step = batch.get("nav_step")
    out = ag["pi"](s); p = jn.masked_softmax(out["logits"], mask)
    qnav, qlat = q_all_mec_dual(ag["q"], s, p_lo, b_lo, out["raw_u_p"], out["raw_u_b"])
    params = [prm for prm in ag["pi"].parameters()]
    shared_params = [prm for prm in ag["pi"].body.parameters()]
    def grad_vec(loss, retain):
        gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        vecs = []; norm2 = 0.0
        for prm, g in zip(params, gs):
            if g is not None:
                vecs.append(g.detach().reshape(-1)); norm2 += float(g.detach().pow(2).sum())
        return (torch.cat(vecs) if vecs else torch.zeros(1, device=device)), math.sqrt(norm2)
    Lnav = -(p * qnav).sum(1).mean(); Llat = -(p * qlat).sum(1).mean(); Ljoint = -(p * (0.1 * qnav + 0.9 * qlat)).sum(1).mean()
    g_nav, n_nav = grad_vec(Lnav, True); g_lat, n_lat = grad_vec(Llat, True); g_joint, n_joint = grad_vec(Ljoint, True)
    dot = float((g_nav * g_lat).sum()) if g_nav.numel() == g_lat.numel() else 0.0
    cos = dot / max(n_nav * n_lat, 1e-12) if n_nav > 0 and n_lat > 0 else None
    conflict_frac = float((g_nav * g_lat < 0).float().mean()) if g_nav.numel() == g_lat.numel() and g_nav.numel() > 0 else None
    def shared_norm(loss, retain):
        gs = torch.autograd.grad(loss, shared_params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().pow(2).sum()) for g in gs if g is not None))
    sn_nav = shared_norm(Lnav, True); sn_lat = shared_norm(Llat, True); sn_joint = shared_norm(Ljoint, False)
    g_weighted = 0.1 * g_nav + 0.9 * g_lat
    n_weighted = float(g_weighted.norm())
    n_unweighted_sum = float((g_nav + g_lat).norm())
    # stage value errors using critic outputs and target values on same batch
    with torch.no_grad():
        qnav_cur, qlat_cur, y_nav, y_lat, _ = _ddpg_b_targets_and_q(ag, batch, float(cfg["gamma"]))
        err_nav = (qnav_cur - y_nav).abs(); err_lat = (qlat_cur - y_lat).abs()
        stage_stats = {}
        if nav_step is not None:
            ns = nav_step.detach().cpu().numpy()
            if ns.max() <= 1.5 and float(ns.max()) <= 1.0:
                pass
            edges = [(1, 50), (51, 100), (101, 150), (151, 200)]
            for a0, a1 in edges:
                sel = (ns >= a0) & (ns <= a1)
                if sel.sum() > 0:
                    idx = torch.as_tensor(sel, device=device)
                    stage_stats[f"{a0}-{a1}"] = {"n": int(sel.sum()), "q_nav_abs_err": float(err_nav[idx].mean()), "q_lat_abs_err": float(err_lat[idx].mean())}
    return {"diag_nav_grad_norm": float(n_nav), "diag_lat_grad_norm": float(n_lat), "diag_joint_grad_norm": float(n_joint),
            "diag_weighted_combo_grad_norm": n_weighted, "diag_unweighted_sum_grad_norm": n_unweighted_sum,
            "diag_weighted_over_0.1nav_plus_0.9lat": float(n_weighted / max(0.1 * n_nav + 0.9 * n_lat, 1e-12)),
            "diag_weighted_over_unweighted_sum": float(n_weighted / max(n_unweighted_sum, 1e-12)),
            "diag_nav_lat_grad_cosine": cos, "diag_nav_lat_grad_conflict_element_fraction": conflict_frac,
            "diag_actor_shared_trunk_grad_norm_nav": sn_nav, "diag_actor_shared_trunk_grad_norm_lat": sn_lat,
            "diag_actor_shared_trunk_grad_norm_joint": sn_joint,
            "diag_stage_value_errors": stage_stats}

def update_ddpg_b(ag, batch, device, cfg, replay_for_diag=None):
    """DDPG-B: dual-objective critic Q_nav/Q_lat with exact K10-A decomposition; actor uses 0.1*Q_nav+0.9*Q_lat."""
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    r = batch["r"]; rn = batch["r_nav"]; rl = batch["r_lat"]; d = batch["d"]; gamma = float(cfg["gamma"]); tau = float(cfg["tau"])
    qnav, qlat, y_nav, y_lat, live = _ddpg_b_targets_and_q(ag, batch, gamma)
    act_vec = jn.make_action_vector_onehot(mec, pn, bn)
    qout = ag["q"](s, act_vec)
    lq_nav = F.smooth_l1_loss(qout["q_nav"], y_nav); lq_lat = F.smooth_l1_loss(qout["q_lat"], y_lat)
    loss_q = 0.5 * (lq_nav + lq_lat)
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = _param_grad_norm(ag["q"].parameters())
    gn_shared = _param_grad_norm(ag["q"].body.parameters())
    gn_qnav_head = _param_grad_norm(ag["q"].q_nav_head.parameters()); gn_qlat_head = _param_grad_norm(ag["q"].q_lat_head.parameters())
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite DDPG-B critic grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), float(cfg.get("grad_clip_norm", 1.0)))
    ag["opt_q"].step()
    out = ag["pi"](s); p = jn.masked_softmax(out["logits"], mask)
    qnav_m, qlat_m = q_all_mec_dual(ag["q"], s, p_lo, b_lo, out["raw_u_p"], out["raw_u_b"])
    q_joint_m = 0.1 * qnav_m + 0.9 * qlat_m
    loss_pi = -(p * q_joint_m).sum(1).mean()
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    gn_pi = _param_grad_norm(ag["pi"].parameters())
    if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite DDPG-B actor grad")
    torch.nn.utils.clip_grad_norm_(ag["pi"].parameters(), float(cfg.get("grad_clip_norm", 1.0)))
    ag["opt_pi"].step()
    jn.soft_update(ag["qt"], ag["q"], tau); jn.soft_update(ag["pit"], ag["pi"], tau)
    ag["critic_updates"] += 1; ag["actor_updates"] += 1
    dec_err = float(torch.max(torch.abs(r - (0.1 * rn + 0.9 * rl))).detach()) if r.numel() else 0.0
    outm = {"loss_q": float(loss_q.detach()), "loss_nav": float(lq_nav.detach()), "loss_lat": float(lq_lat.detach()),
            "loss_critic": float(loss_q.detach()), "loss_pi": float(loss_pi.detach()), "loss_actor": float(loss_pi.detach()),
            "grad_q": float(gn_q), "grad_pi": float(gn_pi),
            "critic_shared_trunk_grad_norm": float(gn_shared), "critic_q_nav_head_grad_norm": float(gn_qnav_head), "critic_q_lat_head_grad_norm": float(gn_qlat_head),
            "mean_q": float(qout["q_nav"].detach().mean()), "mean_target_q": float(y_nav.mean()),
            "mean_q_nav": float(qout["q_nav"].detach().mean()), "mean_q_lat": float(qout["q_lat"].detach().mean()),
            "mean_q_joint": float((0.1 * qout["q_nav"].detach() + 0.9 * qout["q_lat"].detach()).mean()),
            "mean_target_q_nav": float(y_nav.mean()), "mean_target_q_lat": float(y_lat.mean()),
            "td_error_nav": float((qout["q_nav"].detach() - y_nav).abs().mean()), "td_error_lat": float((qout["q_lat"].detach() - y_lat).abs().mean()),
            "td_error": float((qout["q_nav"].detach() - y_nav).abs().mean()),
            "mean_r_nav": float(rn.mean()), "mean_r_lat": float(rl.mean()), "reward_decomposition_error_max": dec_err,
            "actor_max_prob": float(p.max(1).values.mean()), "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
            "critic_updates": int(ag["critic_updates"]), "actor_updates": int(ag["actor_updates"]), "target_updates": int(ag["target_updates"])}
    diag_every = int(cfg.get("diag_grad_every", 100))
    if replay_for_diag is not None and diag_every > 0 and (ag["actor_updates"] % diag_every == 0):
        outm.update(ddpg_b_diag(ag, replay_for_diag, device, cfg))
    return outm

def update_ddqn_branch(ag, replay, device, cfg, is_ddqn=None):
    """BranchQNet 21->240 Q; is_ddqn=True uses true Double DQN (online argmax, target evaluate);
    is_ddqn=False uses standard DQN (target max over feasible next actions). Same mask/loss/optimizer/target sync/diagnostics."""
    mode_ddqn = bool(cfg.get("double_dqn", True)) if is_ddqn is None else bool(is_ddqn)
    if bool(cfg.get("double_dqn", False)) == bool(cfg.get("standard_dqn", False)):
        raise RuntimeError("config must set exactly one of double_dqn/standard_dqn true")
    if mode_ddqn != bool(cfg.get("double_dqn", False)):
        raise RuntimeError(f"target mode mismatch: is_ddqn={mode_ddqn} cfg.double_dqn={cfg.get('double_dqn')} standard_dqn={cfg.get('standard_dqn')}")
    s, m, a, r, s2, m2, d = replay.sample(int(cfg.get("batch", cfg.get("batch_size"))), device)
    parts_on_next = ag["q"].raw_parts(s2); q_on_next = parts_on_next["q240"]
    raw_t_next = ag["qt"].raw_parts(s2); q_target_next = raw_t_next["q240"]
    tgt = dqn_target_values(q_on_next, q_target_next, m2, r, d, cfg.get("gamma", 1.0), mode_ddqn)
    parts = ag["q"].raw_parts(s)
    qall = parts["q240"]
    q = qall.gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(q, tgt)
    ag["opt"].zero_grad(); loss.backward()
    gn = _param_grad_norm(ag["q"].parameters())
    gn_body = _param_grad_norm(ag["q"].body.parameters())
    gn_value = _param_grad_norm(ag["q"].value_head.parameters())
    gn_mec = _param_grad_norm(ag["q"].mec_adv_head.parameters())
    gn_power = _param_grad_norm(ag["q"].power_adv_head.parameters())
    gn_bw = _param_grad_norm(ag["q"].bw_adv_head.parameters())
    if not math.isfinite(gn): raise FloatingPointError("nonfinite DDQN-Branch grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), float(cfg.get("grad_clip_norm", 1.0))); ag["opt"].step()
    ag["critic_updates"] += 1
    synced = False
    if ag["critic_updates"] % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict()); ag["target_updates"] += 1; synced = True
    with torch.no_grad():
        mask_bool = m > 0.5
        qm = qall.detach().masked_fill(m < 0.5, -1e18)
        q_valid = qall.detach()[mask_bool]
        q_range = float((qm.max(1).values - qall.detach().masked_fill(m < 0.5, 1e18).min(1).values).mean()) if bool(mask_bool.any()) else 0.0
        astar = q_on_next.masked_fill(m2 < 0.5, -1e18).argmax(1)
        online_target_sel = float((q_on_next.gather(1, astar[:, None]).squeeze(1) - q_target_next.gather(1, astar[:, None]).squeeze(1)).abs().mean())
        valid2 = m2 > 0.5
        online_target_feas = float((q_on_next - q_target_next).abs()[valid2].mean()) if bool(valid2.any()) else 0.0
        def st(x):
            x = x.float(); return {"mean": float(x.mean()), "std": float(x.std(unbiased=False)), "min": float(x.min()), "max": float(x.max()), "abs_max": float(x.abs().max())} if x.numel() else {}
        # branch head raw distributions (uncentered and centered)
        am_raw = parts["a_m_raw"].detach(); ap_raw = parts["a_p_raw"].detach(); ab_raw = parts["a_b_raw"].detach()
        v = parts["v"].detach()
        # extra read-only DQN series diagnostics (no RNG use, no training effect)
        mask2_valid = m2 > 0.5
        any_feas2 = mask2_valid.any(dim=1)
        q_t_feas = q_target_next[mask2_valid]
        q_on_feas = q_on_next[mask2_valid]
        astar_on = q_on_next.masked_fill(m2 < 0.5, -1e18).argmax(1)
        astar_tgt = q_target_next.masked_fill(m2 < 0.5, -1e18).argmax(1)
        agree = (astar_on == astar_tgt)[any_feas2]
        agree_rate = float(agree.float().mean()) if agree.numel() else None
        td_abs = (q.detach() - tgt).abs()
        td_p95 = float(torch.quantile(td_abs, 0.95)) if td_abs.numel() else None
        a_unique = int(torch.unique(a).numel())
        feas_batch = int(mask2_valid.sum().item())
        target_q_mean = float(q_t_feas.mean()) if q_t_feas.numel() else None
        target_q_min = float(q_t_feas.min()) if q_t_feas.numel() else None
        target_q_max = float(q_t_feas.max()) if q_t_feas.numel() else None
        online_q_mean_feas = float(q_on_feas.mean()) if q_on_feas.numel() else None
        online_q_min_feas = float(q_on_feas.min()) if q_on_feas.numel() else None
        online_q_max_feas = float(q_on_feas.max()) if q_on_feas.numel() else None
        on_tgt_max_gap = float((q_on_next.masked_fill(m2 < 0.5, -1e18).max(1).values - q_target_next.masked_fill(m2 < 0.5, -1e18).max(1).values)[any_feas2].abs().mean()) if bool(any_feas2.any()) else None
        target_double_sel_mae = float((q_on_next.gather(1, astar_on[:, None]).squeeze(1) - q_target_next.gather(1, astar_tgt[:, None]).squeeze(1)).abs()[any_feas2].mean()) if bool(any_feas2.any()) and mode_ddqn else None
    return {"loss_q": float(loss.detach()), "grad_q": float(gn),
            "target_mode_ddqn": bool(mode_ddqn),
            "q_target_mean_feasible": target_q_mean, "q_target_min_feasible": target_q_min, "q_target_max_feasible": target_q_max,
            "q_online_mean_feasible_next": online_q_mean_feas, "q_online_min_feasible_next": online_q_min_feas, "q_online_max_feasible_next": online_q_max_feas,
            "td_error_abs_mean": float(td_abs.mean()), "td_error_p95": td_p95,
            "online_target_action_agreement_rate": agree_rate,
            "online_target_max_action_gap_mean": on_tgt_max_gap,
            "target_double_selected_vs_target_greedy_gap": target_double_sel_mae,
            "batch_joint_action_unique_count": a_unique, "batch_joint_action_coverage": float(a_unique / 240.0),
            "batch_feasible_action_coverage": (float(feas_batch / max(int(m2.numel()), 1))) if m2.numel() else None,
            "grad_body": float(gn_body), "grad_value_head": float(gn_value), "grad_mec_adv_head": float(gn_mec),
            "grad_power_adv_head": float(gn_power), "grad_bw_adv_head": float(gn_bw),
            "critic_updates": int(ag["critic_updates"]), "target_updates": int(ag["target_updates"]), "target_synced_this_update": bool(synced),
            "mean_q": float(q.detach().mean()), "mean_target_q": float(tgt.mean()),
            "td_error": float((q.detach() - tgt).abs().mean()), "td_error_signed": float((q.detach() - tgt).mean()),
            "q_action_range": q_range, "q_mean": float(q_valid.mean()) if q_valid.numel() else None, "q_std": float(q_valid.std(unbiased=False)) if q_valid.numel() else None,
            "q_abs_max": float(q_valid.abs().max()) if q_valid.numel() else None, "q_min": float(q_valid.min()) if q_valid.numel() else None, "q_max": float(q_valid.max()) if q_valid.numel() else None,
            "online_target_mae_feasible": online_target_feas, "online_target_selected_mae": online_target_sel,
            "online_target_mae_all": float((q_on_next - q_target_next).abs().mean()),
            "value_head_mean": float(v.mean()), "value_head_std": float(v.std(unbiased=False)), "value_head_min": float(v.min()), "value_head_max": float(v.max()),
            "mec_adv_mean": float(am_raw.mean()), "mec_adv_std": float(am_raw.std(unbiased=False)), "mec_adv_abs_max": float(am_raw.abs().max()),
            "power_adv_mean": float(ap_raw.mean()), "power_adv_std": float(ap_raw.std(unbiased=False)), "power_adv_abs_max": float(ap_raw.abs().max()),
            "bandwidth_adv_mean": float(ab_raw.mean()), "bandwidth_adv_std": float(ab_raw.std(unbiased=False)), "bandwidth_adv_abs_max": float(ab_raw.abs().max())}


def save_checkpoint(path, algo, ag, cfg, ep, global_step, updates, reward, replay, ppo_buf,
                    task_meta, rng_state, metrics_last, hist_rows, smoke=False, nstep=None):
    payload = {
        "schema": "k12_joint_e_branch6000_checkpoint_v1", "experiment": jc.EXP, "algorithm": algo,
        "continuation_from_episode4000": bool(cfg.get("route") == "E6000"),
        "double_dqn": bool(cfg.get("double_dqn", False)), "standard_dqn": bool(cfg.get("standard_dqn", False)),
        "target_mode": ("double_dqn" if cfg.get("double_dqn", False) else "standard_dqn"),
        "source_checkpoint": cfg.get("source_checkpoint"), "source_checkpoint_sha256": cfg.get("source_checkpoint_sha256"),
        "variant": cfg.get("variant", algo), "base_algorithm": cfg.get("base_algorithm"),
        "policy_io": ({"actor": "10 MEC logits + 4 Gaussian resource params (normalized [-1,1] u)", "critic": "JointCritic input 159+12 global normalized physical action; twin Q",
                       "outputs": 14, "actor_output_dim": 14} if algo == "sac_hybrid" else
                      ({"actor": "BranchQNet shared 159-256-256 -> 21 heads (1 value + 10 MEC adv + 4 power adv + 6 bw adv) expanded 240", "outputs": 21, "expanded_q": 240, "target_mode": cfg.get("target_mode", "double_dqn" if cfg.get("double_dqn") else "standard_dqn")} if algo in ("ddqn_branch", "dqn_branch") else
                       ({"actor": "JointActorConditional 30 outputs (10 MEC logits + 10 per-node power raw_u + 10 per-node bandwidth raw_u)", "critic": "original single JointCritic", "outputs": 30, "actor_output_dim": 30} if algo == "ddpg_a" else
                        {"actor": "JointActorCritic deterministic 12 outputs (10 MEC logits + 2 resource)", "critic": "DualCritic shared 256-256 two scalar heads Q_nav/Q_lat", "outputs": 12, "actor_output_dim": 12}))),
        "route": cfg.get("route"), "episode_start": int(cfg.get("start_episode", 0)), "episode_end": int(cfg.get("episodes", ep)),
        "task_name": cfg["task_name"], "task_id": cfg["id"], "episode": int(ep),
        "global_step": int(global_step), "updates": int(updates),
        "hidden_dims": list(cfg["hidden_dims"]), "state_dim": 159,
        "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else "hybrid_10x2cont",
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
        "epsilon_at_episode": (float(epsilon_schedule(ep, int(cfg.get("epsilon_schedule_episodes", 4000)))) if algo in ("ddqn_branch","dqn_branch","ddpg_a","ddpg_b") else None),
        "lr_at_episode": {k: v for k, v in read_opt_lrs(ag, algo).items()},
        "task_position": {"last_episode": int(ep), "next_episode": int(ep) + 1, "last_task_meta": task_meta},
        "env_resume_note": "episode-boundary checkpoint: next episode starts fresh env.start(task mapping[ep+1]) with saved history SR/RNG/task position; no within-episode env state needed",
        "metrics_last": metrics_last, "hist_rows": int(hist_rows), "smoke": bool(smoke),
        "nstep": serialize_nstep(nstep) if nstep is not None else None,
        "fresh_episode0_seed42": True, "origin_fresh_episode0_seed42": True,
        "resumed_from_k12a_ep4000": False,
    }
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    torch.save(payload, tmp); os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--episodes", type=int, default=4000)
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
    cfg_all = jc.CONFIG
    if args.out:
        out = Path(args.out)
    else:
        out = jc.RUNS_ROOT / jc.TASK_BY_ID[cfg_all["algorithms"][algo]["id"]]["task_name"]
    if not args.smoke:
        target_ep = int(jc.ENDPOINTS[algo])
        if target_ep != 6000: raise SystemExit(f"K12-Joint-E-Branch-6000 requires endpoint 6000, got {target_ep}")
        if args.episodes != target_ep: raise SystemExit(f"formal training requires --episodes {target_ep} for {algo}")
        if args.seed != 42: raise SystemExit("formal training requires seed=42")
        if not str(out.resolve()).startswith(str(jc.RUNS_ROOT.resolve())):
            raise SystemExit("formal output must be under server runs root")
        if algo == "ddqn_branch" and not args.resume:
            raise SystemExit("DDQN-Branch continuation requires --resume <original Ep4000 full checkpoint or own last.pt>; fresh DDQN training is forbidden")
        if algo == "dqn_branch" and not args.resume:
            # fresh DQN must start from empty output; refuse accidental overwrite/restart from leftovers
            for _p in (out / "history.jsonl", out / "last.pt", out / "steps.jsonl.gz", out / "updates.jsonl.gz"):
                if _p.exists() and _p.stat().st_size > 0:
                    raise SystemExit(f"fresh DQN-Branch output not empty ({_p.name}); use --resume own last.pt for recovery")
    else:
        if not str(out.resolve()).startswith(str(jc.SMOKE_ROOT.resolve())):
            raise SystemExit("smoke output must be under smoke root")
    out.mkdir(parents=True, exist_ok=True)
    task_cfg = copy.deepcopy(cfg_all["algorithms"][algo])
    if args.smoke:
        task_cfg["episodes"] = int(args.episodes)
    hist_path = out / "history.jsonl"
    upd_path = out / "updates.jsonl.gz"
    steps_path = out / "steps.jsonl.gz"
    offline_path = out / "offline_states.jsonl"
    is_route_b = False
    is_cont = task_cfg.get("route") == "E6000"
    is_fresh_route = task_cfg.get("route") == "F6000"
    initial_from_source = bool(args.resume and is_cont and Path(args.resume).resolve() == Path(task_cfg.get("source_checkpoint", "")).resolve())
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
    # buffers
    if algo == "ppo":
        replay = None; ppo_buf = jb.JointPPOBuffer()
    elif algo in ("sac", "sac_hybrid", "ddpg", "ddpg_a", "ddpg_b", "td3"):
        replay = jb.JointReplay(159, 10, int(task_cfg["replay_cap"]), args.seed); ppo_buf = None
    else:
        replay = k10c.K10Replay(159, 240, int(task_cfg["replay_cap"]), args.seed,
                                alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        ppo_buf = None; nstep = k10c.K10NStep(int(task_cfg["n_step"]), replay)
    start_ep = 0; global_step = 0; updates = 0; rng_state = {}
    resume_origin = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        src_exp_ok = (ck.get("experiment") == jc.EXP) or (initial_from_source and ck.get("experiment") == task_cfg.get("source_experiment", "K12-Joint-E"))
        id_ok = (ck.get("algorithm") == algo and (ck.get("task_id") == task_cfg["id"] or (initial_from_source and ck.get("task_id") == task_cfg.get("source_task_id"))))
        if not (src_exp_ok and id_ok):
            raise SystemExit(f"resume checkpoint identity mismatch exp={ck.get('experiment')} algo={ck.get('algorithm')} task_id={ck.get('task_id')} initial_source={initial_from_source}")
        if algo == "dqn_branch" and initial_from_source:
            raise SystemExit("DQN-Branch fresh must not load DDQN source checkpoint")
        if initial_from_source:
            exp_src_sha = task_cfg.get("source_checkpoint_sha256")
            got_src_sha = jc.sha256_file(args.resume)
            if exp_src_sha and got_src_sha != exp_src_sha:
                raise SystemExit(f"source checkpoint SHA mismatch {got_src_sha} != {exp_src_sha}")
            if int(ck.get("episode", -1)) != 4000 or int(ck.get("global_step", -1)) != 276806 or int(ck.get("updates", -1)) != 68701:
                raise SystemExit(f"source checkpoint counters unexpected ep={ck.get('episode')} global_step={ck.get('global_step')} updates={ck.get('updates')}")
            pol = ck.get("policy") or {}; opt = ck.get("optimizers") or {}; rep = ck.get("replay") or {}
            if not all(k in pol for k in ("q", "qt")): raise SystemExit("source checkpoint missing q/qt policy")
            if "opt" not in opt: raise SystemExit("source checkpoint missing optimizer state")
            if int(rep.get("size", 0)) != 50000 or int(rep.get("ptr", -1)) != 26806: raise SystemExit(f"source replay incomplete size={rep.get('size')} ptr={rep.get('ptr')}")
            if not ck.get("nstep") or not ck.get("rng_state") or not ck.get("hist_sr"): raise SystemExit("source checkpoint missing nstep/RNG/hist_sr")
            if int((ck.get("counters") or {}).get("critic_updates", -1)) != 68701 or int((ck.get("counters") or {}).get("target_updates", -1)) != 343:
                raise SystemExit(f"source counters unexpected {ck.get('counters')}")
            eps_src=float(ck.get("epsilon_at_episode", -1)); lr_src=float((ck.get("lr_at_episode") or {}).get("learning_rate", -1))
            if abs(eps_src-0.05)>1e-9 or abs(lr_src-3e-5)>1e-12:
                raise SystemExit(f"source schedule state unexpected epsilon={eps_src} lr={lr_src}")
            src_hist = Path(task_cfg["source_history"])
            src_hist_sha = task_cfg.get("source_history_sha256") or jc.sha256_file(src_hist)
            if not src_hist.exists(): raise SystemExit(f"missing source history {src_hist}")
            if jc.sha256_file(src_hist) != src_hist_sha: raise SystemExit("source history SHA changed")
            if hist_path.exists():
                if jc.sha256_file(hist_path) != src_hist_sha:
                    raise SystemExit("initial continuation out dir already has a different history.jsonl")
            else:
                tmp = hist_path.with_name(hist_path.name + ".prefix.tmp")
                shutil.copyfile(src_hist, tmp); os.replace(tmp, hist_path)
            if jc.sha256_file(hist_path) != src_hist_sha:
                raise SystemExit("prefix history copy SHA mismatch")
            resume_origin = {
                "experiment": jc.EXP, "algorithm": algo, "route": "E6000", "task_name": task_cfg["task_name"],
                "time": jc.now_bjt(), "source_experiment": ck.get("experiment"), "source_task_id": ck.get("task_id"),
                "source_run_dir": str(Path(task_cfg["source_checkpoint"]).parent), "source_checkpoint": str(Path(args.resume).resolve()),
                "source_checkpoint_sha256": jc.sha256_file(args.resume), "source_checkpoint_episode": int(ck.get("episode")),
                "source_checkpoint_global_step": int(ck.get("global_step", 0)), "source_checkpoint_updates": int(ck.get("updates", 0)),
                "source_history": str(src_hist), "source_history_sha256": src_hist_sha,
                "prefix_history_rows": jc.count_lines(hist_path), "prefix_copy_sha256": jc.sha256_file(hist_path),
                "continuation_start_episode": 4001, "continuation_end_episode": int(args.episodes),
                "complete_state_loaded": ["policy(q,qt)", "optimizer(opt)", "counters(critic_updates=68701,target_updates=343)", "hist_sr", "rng_state(python,numpy,torch,cuda,replay rng)", "replay(full 50000 buffer ptr=26806+rng)", "nstep(K10NStep n=5 buffer)", "epsilon_schedule_continuity(0.05)", "lr_schedule_continuity(3e-5)", "task_position(Ep4000->4001)"],
                "note": "true full-state DDQN-Branch continuation from K12-Joint-E Ep4000; prefix history read-only byte-identical; no Q/target/optimizer/replay/nstep/epsilon/LR/RNG reset"}
            if not (out / "resume_origin.json").exists():
                jc.write_json_atomic(out / "resume_origin.json", resume_origin)
        if is_cont:
            src_hist = Path(task_cfg["source_history"]); src_lines = src_hist.read_text(encoding="utf-8").splitlines()
            if hist_path.exists():
                cur_lines = hist_path.read_text(encoding="utf-8").splitlines()
                if len(cur_lines) < len(src_lines) or cur_lines[:len(src_lines)] != src_lines:
                    raise SystemExit("DDQN-Branch Ep1-4000 prefix was modified/missing")
            elif not initial_from_source:
                raise SystemExit("DDQN-Branch resume missing history prefix")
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
        if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") and ck.get("nstep") is not None:
            deserialize_nstep(ck.get("nstep"), nstep)
        # full-state load report and continuity verification
        _next_ep = int(task_cfg.get("start_episode",0))+1 if initial_from_source else start_ep+1
        eps_next=float(epsilon_schedule(_next_ep, int(task_cfg.get("epsilon_schedule_episodes",4000))))
        # pure formula, no model construction / no RNG consumption (RNG state already restored from checkpoint)
        lr_sched_expected=float(linear_lr_for_ep(_next_ep, task_cfg["lr_start"], task_cfg["lr_end"], int(task_cfg.get("lr_schedule_episodes",4000))))
        rep={
          "time": jc.now_bjt(), "resume_path": str(Path(args.resume).resolve()), "resume_sha256": jc.sha256_file(args.resume),
          "loaded_experiment": ck.get("experiment"), "loaded_algorithm": ck.get("algorithm"), "loaded_task_id": ck.get("task_id"),
          "loaded_episode": int(ck.get("episode")), "loaded_global_step": int(ck.get("global_step")), "loaded_updates": int(ck.get("updates")),
          "policy_keys": sorted((ck.get("policy") or {}).keys()), "optimizer_keys": sorted((ck.get("optimizers") or {}).keys()),
          "counters_loaded": {k:int(ag.get(k,0)) for k in ("critic_updates","actor_updates","target_updates")},
          "replay_size_loaded": int(replay.size), "replay_ptr_loaded": int(replay.ptr),
          "nstep_n": int(task_cfg.get("n_step",5)), "nstep_buf_len_loaded": int(len(nstep.buf)),
          "hist_sr_len_loaded": int(len(reward.hist)), "rng_state_keys": sorted(rs.keys()),
          "q_online_vs_target_max_abs_diff": float(max((p.detach()-q.detach()).abs().max().item() for p,q in zip(ag["q"].parameters(),ag["qt"].parameters()))),
          "epsilon_loaded_at_episode": ck.get("epsilon_at_episode"), "epsilon_schedule_expected_next": eps_next,
          "epsilon_continuity_ok": bool(ck.get("epsilon_at_episode") is None or abs(float(ck.get("epsilon_at_episode"))-eps_next)<1e-12),
          "lr_loaded_at_episode": (ck.get("lr_at_episode") or {}).get("learning_rate"), "lr_schedule_expected_next": lr_sched_expected,
          "lr_continuity_ok": bool(ck.get("lr_at_episode") is None or abs(float((ck.get("lr_at_episode") or {}).get("learning_rate",0))-lr_sched_expected)<1e-12),
          "target_sync_steps": int(task_cfg.get("target_sync_steps",200)),
          "start_episode_after_load": int(start_ep), "next_episode_to_train": int(start_ep)+1,
          "double_dqn": bool(task_cfg.get("double_dqn")), "standard_dqn": bool(task_cfg.get("standard_dqn")),
          "lr_after_load": read_opt_lrs(ag, algo)}
        jc.write_json_atomic(out / "resume_load_report.json", rep)
        if is_cont and not (rep["epsilon_continuity_ok"] and rep["lr_continuity_ok"] and rep["replay_size_loaded"]==50000):
            raise SystemExit(f"DDQN continuation continuity check failed: {rep}")
    if args.smoke:
        warmup_use = int(args.smoke_warmup)
    else:
        warmup_use = int(task_cfg.get("warmup", 2000))
    update_every = int(task_cfg.get("update_every", 4))
    # effective config/meta
    if (is_cont or algo == "dqn_branch") and resume_origin is None and (out / "resume_origin.json").exists():
        resume_origin = jc.read_json(out / "resume_origin.json", None)
    eff = {"experiment": jc.EXP, "algorithm": algo, "route": task_cfg.get("route"),
           "task_name": task_cfg["task_name"], "task_id": task_cfg["id"],
           "start_episode": int(task_cfg.get("start_episode", 0)), "end_episode": int(args.episodes),
           "episodes": int(args.episodes), "new_episodes_target": int(task_cfg.get("new_episodes_target", args.episodes - int(task_cfg.get("start_episode", 0)))),
           "seed": int(args.seed), "hidden_dims": task_cfg["hidden_dims"], "state_dim": 159,
           "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else "hybrid_10x2cont",
           "P_MIN_W": ja.P_MIN_W, "P_MAX_W": ja.P_MAX_W, "B_MIN_HZ": ja.B_MIN_HZ, "B_MAX_HZ": ja.B_MAX_HZ,
           "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ,
           "reward_family": "K10-A", "alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0, "gamma": 1.0,
           "tasks_file": cfg_all["training_data"]["tasks_file"], "tasks_sha256": cfg_all["training_data"]["tasks_sha256"],
           "mapping_file": cfg_all["training_data"]["mapping_file"], "mapping_sha256": cfg_all["training_data"]["mapping_sha256"],
           "task_config": task_cfg, "fresh_episode0_seed42": True, "origin_fresh_episode0_seed42": True,
           "continuation_from_episode4000": bool(is_cont), "fresh_ep0_to_6000": bool(is_fresh_route),
           "double_dqn": bool(task_cfg.get("double_dqn", False)), "standard_dqn": bool(task_cfg.get("standard_dqn", False)),
           "target_mode": ("double_dqn" if task_cfg.get("double_dqn", False) else "standard_dqn"),
           "resumed_launch": bool(args.resume), "resumed_from_k12a_ep4000": False,
           "source_checkpoint": task_cfg.get("source_checkpoint"), "source_checkpoint_sha256": task_cfg.get("source_checkpoint_sha256"),
           "source_history": task_cfg.get("source_history"), "source_history_sha256": task_cfg.get("source_history_sha256"),
           "resume_origin": resume_origin,
           "smoke": bool(args.smoke), "pool_version": pool.version, "pool_sha256": dict(pool.sha256),
           "predictor_sha": dict(ctx.sha)}
    jc.write_json_atomic(out / "effective_config.json", eff)
    if not args.resume:
        (out / "fresh_origin.json").write_text(json.dumps({
            "experiment": jc.EXP, "algorithm": algo, "task_name": task_cfg["task_name"],
            "initialization": "independent random initialization from Episode 0 seed=42; no historical DRL weights/optimizer/replay loaded",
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
                _op = gzip.open if str(upd_path).endswith(".gz") else open
                with _op(upd_path, "rt", encoding="utf-8", errors="replace") as fin:
                    for ln in fin:
                        if not ln.strip(): continue
                        try:
                            rr = json.loads(ln)
                            if int(rr.get("update_id", 10**12)) <= updates: keep.append(ln if ln.endswith("\n") else ln + "\n")
                        except Exception: continue
                _tmp = upd_path.with_name(upd_path.name + ".trim")
                if str(upd_path).endswith(".gz"):
                    with gzip.open(_tmp, "wt", encoding="utf-8", compresslevel=3) as fout:
                        for ln in keep: fout.write(ln)
                else:
                    _tmp.write_text("".join(keep), encoding="utf-8")
                os.replace(_tmp, upd_path)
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
            hist_count = jc.count_lines(hist_path)
        except Exception as e:
            print(f"RESUME_TRIM_WARN {type(e).__name__}: {e}", flush=True)
    # open logs
    hist_f = hist_path.open("a", encoding="utf-8")
    upd_f = gzip.open(upd_path, "at", encoding="utf-8", compresslevel=3)
    steps_f = gzip.open(steps_path, "at", encoding="utf-8", compresslevel=3)
    offline_f = offline_path.open("a", encoding="utf-8")
    run_t0 = time.time(); cum_before = float((ck.get("metrics_last", {}) if args.resume else {}).get("cumulative_elapsed_sec", 0.0) or 0.0) if args.resume else 0.0
    last_metrics = (ck.get("metrics_last", {}) if args.resume else {}) or {}
    # cache recent throughput over last 100 episodes
    recent_times = deque(maxlen=100)
    hist_count = jc.count_lines(hist_path) if args.resume else 0
    collected_samples = 0
    def collect_sample(ep, task_id, s, meta, algo, extra_mask240=None):
        nonlocal collected_samples
        info = meta["joint_info"]
        row = {"episode": int(ep), "task_id": str(task_id), "algorithm": algo,
               "state": [float(x) for x in np.asarray(s, np.float32)],
               "node_mask": [float(x) for x in np.asarray(info["node_mask"], np.float32)],
               "p_lo": [float(x) for x in np.asarray(info["p_lo"], np.float32)],
               "b_lo": [float(x) for x in np.asarray(info["b_lo"], np.float32)],
               "state_dim": int(len(s)), "sampled_before_action": True,
               "offline_sample_kind": ("public_state_for_offline_q_diagnostic" if algo in ("ddqn_branch", "dqn_branch") else "training_state_snapshot")}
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
        ep_decomp = {"r_nav": 0.0, "r_lat": 0.0, "max_err": 0.0}
        ep_select = {"power": [0]*4, "bandwidth": [0]*6, "joint_actions": {}, "explored_steps": 0, "greedy_steps": 0, "feasible_ids": set()}
        no_feasible_events = 0; no_feasible_initial = False; no_feasible_after_action = False
        done = False; n_transitions_buffer = 0; n_buffer_terminal = 0
        collect_this_ep = (ep in OFFLINE_SAMPLE_EPS)
        ep_collected = 0
        # helper for buffer transition additions (off-policy/PPO)
        def add_transition(state, masks, action_dict, reward_step, rlat, term, success_flag, terminal,
                           s2, meta2, dstep, d_cum, n_svc, next_action_mask=None):
            nonlocal global_step, updates, last_metrics, ep_updates, ep_update_info, n_transitions_buffer, n_buffer_terminal
            global_step += 1; n_transitions_buffer += 1
            if algo == "ppo":
                mec = int(action_dict["mec"])
                p_lo_m = float(action_dict.get("p_lo", meta["joint_info"]["p_lo"][mec]))
                # use stored scale directly from action dict if present
                ppo_buf.add(state, masks, mec, action_dict["z_p"], action_dict["z_b"],
                            action_dict["u_P"], action_dict["u_B"],
                            math.log(max(action_dict.get("scale_p", 1.0), 1e-12)),
                            math.log(max(action_dict.get("scale_b", 1.0), 1e-12)),
                            action_dict["logp"], action_dict["val"], reward_step, terminal, s2)
                if len(ppo_buf) >= (int(args.smoke_rollout) if args.smoke else int(task_cfg.get("ppo_rollout", 2048))):
                    last_metrics, _ = update_ppo(ag, ppo_buf, device, task_cfg, gamma=1.0,
                                                 gae_lambda=float(task_cfg.get("ppo_gae_lambda", 0.99)))
                    updates += 1; ep_updates += 1; ep_update_info = dict(last_metrics)
                    last_metrics.update({"cumulative_elapsed_sec": cum_before + time.time() - run_t0})
                    upd_f.write(json.dumps({"update_id": updates, "episode": ep, "global_step": global_step,
                                            **last_metrics}, ensure_ascii=False) + "\n"); upd_f.flush()
            elif algo in ("sac", "sac_hybrid", "ddpg", "ddpg_a", "ddpg_b", "td3"):
                pn, bn = ja.global_physical_to_norm(action_dict["P"], action_dict["B"])
                # normalize to [0,1] for critic
                pn = (action_dict["P"] - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W)
                bn = (action_dict["B"] - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ)
                info = meta["joint_info"]; info2 = meta2["joint_info"] if meta2 is not None else None
                p_lo2 = info2["p_lo"] if info2 is not None else np.full(10, ja.P_MAX_W, np.float32)
                b_lo2 = info2["b_lo"] if info2 is not None else np.full(10, ja.B_MAX_HZ, np.float32)
                mask2 = info2["node_mask"] if info2 is not None else np.zeros(10, np.float32)
                rn_s = 0.0; rla_s = 0.0; derr_s = 0.0
                if algo == "ddpg_b":
                    rn_s, rla_s, derr_s = decompose_k10a_step(reward_step, rlat, term, bool(terminal), bool(success_flag), int(n_svc))
                    ep_decomp["r_nav"] += rn_s; ep_decomp["r_lat"] += rla_s; ep_decomp["max_err"] = max(ep_decomp["max_err"], derr_s)
                replay.add(state, masks, int(action_dict["mec"]), float(pn), float(bn),
                           info["p_lo"], info["b_lo"], s2, mask2, p_lo2, b_lo2,
                           reward_step, 1.0 if terminal else 0.0,
                           action_dict.get("u_P", 0.0), action_dict.get("u_B", 0.0),
                           r_nav=(rn_s if algo == "ddpg_b" else 0.0), r_lat=(rla_s if algo == "ddpg_b" else 0.0),
                           nav_step=float(env.step_idx))
                if replay.size >= max(warmup_use, 1) and global_step % update_every == 0:
                    batch = replay.sample(int(task_cfg["batch_size"]), device)
                    if algo == "sac_hybrid": last_metrics = update_sac_hybrid(ag, batch, device, task_cfg)
                    elif algo == "ddpg_a": last_metrics = update_ddpg_a(ag, batch, device, task_cfg)
                    elif algo == "ddpg_b": last_metrics = update_ddpg_b(ag, batch, device, task_cfg, replay_for_diag=replay)
                    elif algo == "sac": last_metrics = update_sac(ag, batch, device, task_cfg)
                    elif algo == "ddpg": last_metrics = update_ddpg(ag, batch, device, task_cfg)
                    else: last_metrics = update_td3(ag, batch, device, task_cfg)
                    updates += 1; ep_updates += 1; ep_update_info = dict(last_metrics)
                    last_metrics.update({"cumulative_elapsed_sec": cum_before + time.time() - run_t0})
                    upd_f.write(json.dumps({"update_id": updates, "episode": ep, "global_step": global_step,
                                            **last_metrics}, ensure_ascii=False) + "\n"); upd_f.flush()
            elif algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch"):
                m240 = action_dict["discrete_mask240"]
                m2_240 = next_action_mask if next_action_mask is not None else np.zeros(240, np.float32)
                nstep.add(state, m240, int(action_dict["action_id"]), dstep, rlat, term,
                          success_flag, terminal, s2, m2_240, reward_step, d_cum, n_svc)
                if replay.size >= max(warmup_use, 1) and global_step % update_every == 0:
                    if algo in ("ddqn_branch", "dqn_branch"):
                        last_metrics = update_ddqn_branch(ag, replay, device, task_cfg, is_ddqn=(algo == "ddqn_branch"))
                    else:
                        last_metrics = update_dqn(ag, replay, device, task_cfg, algo == "ddqn")
                    updates += 1; ep_updates += 1; ep_update_info = dict(last_metrics)
                    last_metrics.update({"cumulative_elapsed_sec": cum_before + time.time() - run_t0})
                    upd_f.write(json.dumps({"update_id": updates, "episode": ep, "global_step": global_step,
                                            **last_metrics}, ensure_ascii=False) + "\n"); upd_f.flush()
        while True:
            if collect_this_ep and ep_collected < OFFLINE_PER_EP:
                extra_m = None
                if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch"):
                    extra_m, _, _, _ = env.discrete_joint_mask(meta["joint_info"])
                collect_sample(ep, task_id, s, meta, algo, extra_m)
                ep_collected += 1
            if algo == "ppo":
                act = execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
                if act is None: a_status = None
            elif algo in ("sac", "sac_hybrid"):
                act = execute_action_continuous(env, algo, ag, s, meta, device, rng, ep, task_cfg, explore=True)
            elif algo in ("ddpg", "td3", "ddpg_a", "ddpg_b"):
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
            if algo == "ddpg_b":
                rn_d, rla_d, derr_d = decompose_k10a_step(r, rl, term, bool(done_env), bool(env.success), int(new_t))
                js["r_nav_step"] = float(rn_d); js["r_lat_step"] = float(rla_d); js["decomp_identity_error"] = float(derr_d)
            if bool(act.get("exploration_flag", False)): ep_select["explored_steps"] = ep_select.get("explored_steps", 0) + 1
            else: ep_select["greedy_steps"] = ep_select.get("greedy_steps", 0) + 1
            if algo in ("ddqn_branch", "dqn_branch"):
                aid = int(act.get("action_id", -1))
                if aid >= 0:
                    _m, _p_i, _b_i = ja.decode_joint_action(aid)
                    ep_select["power"][_p_i] += 1; ep_select["bandwidth"][_b_i] += 1
                    ep_select["joint_actions"][str(aid)] = ep_select["joint_actions"].get(str(aid), 0) + 1
                _m240 = act.get("discrete_mask240")
                if _m240 is not None:
                    try: ep_select["feasible_ids"].update(str(int(x)) for x in np.flatnonzero(np.asarray(_m240) > 0.5))
                    except Exception: pass
            try:
                js["expert_agreement_mean"] = float(np.mean(np.asarray(s[149:153], np.float64)))
                js["expert_disagreement"] = float(s[153])
                js["history_sr_feature"] = float(s[128])
            except Exception:
                pass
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
                next_m240 = np.zeros(240, np.float32) if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None
                add_transition(s, node_mask10, act, r + r2, rl + rl2, term + term2, success_flag, True,
                               s2_zero, None, d_step + d_step2, new_d2, n2, next_m240)
                n_buffer_terminal += 1; no_feasible_after_action = True; no_feasible_events += 1
                done = True
                break
            next_m240 = None
            if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch"):
                next_m240, _, _, _ = env.discrete_joint_mask(meta2["joint_info"])
            add_transition(s, node_mask10, act, r, rl, 0.0, 0, False, s2, meta2, d_step, new_d, new_t, next_m240)
            s, meta, percept = s2, meta2, percept2
        # episode end
        reward.end_episode(bool(env.success))
        success = bool(env.success); T = int(env.completed_inference_count); D = float(env.cumulative_coll_latency_ms)
        L_i = (D / T) if T > 0 else None
        if algo == "ddpg_b":
            exp_rn = 1.0 if (success and T > 0) else 0.0
            exp_rl = (1.0 - L_i / 400.0) if T > 0 else 0.0
            ep_decomp["expected_identity_err"] = max(abs(ep_decomp["r_nav"] - exp_rn), abs(ep_decomp["r_lat"] - exp_rl), abs((0.1*ep_decomp["r_nav"] + 0.9*ep_decomp["r_lat"]) - ep_r))
            if ep_decomp["expected_identity_err"] > 1e-6:
                raise RuntimeError(f"DDPG-B episode decomposition identity failed ep={ep} err={ep_decomp['expected_identity_err']} r_nav={ep_decomp['r_nav']} r_lat={ep_decomp['r_lat']} ep_r={ep_r}")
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
        rec = {
            "experiment": jc.EXP, "experiment_name": jc.EXP, "algorithm": algo,
            "task_name": task_cfg["task_name"], "task_key": task_cfg["id"],
            "episode": int(ep), "task_id": task_id, "task_index": int(task["index"]),
            "task_order": task_order, "round": int(mapr.get("round", (ep - 1) // 1000 + 1)),
            "round_pos": int(mapr.get("round_pos", (ep - 1) % 1000)), "map": task["map"],
            "seed": int(args.seed), "state_dim": 159,
            "action_space": "joint_3var", "action_dim": 240 if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else "hybrid_10x2cont",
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
            "energy_j": float(env.cumulative_energy_j), "total_energy_j": float(env.cumulative_energy_j), "remaining_energy_j": float(env.remaining_energy_j),
            "valid_service_count": int(env.service_attempt_count) if hasattr(env, "service_attempt_count") else int(T),
            "exploration_flag_step_count": int(ep_select.get("explored_steps", 0)),
            "greedy_flag_step_count": int(ep_select.get("greedy_steps", 0)),
            "exploration_flag_rate": (float(ep_select.get("explored_steps", 0) / max(ep_select.get("explored_steps", 0) + ep_select.get("greedy_steps", 0), 1)) if algo in ("ddqn_branch","dqn_branch","ddpg_a","ddpg_b") else None),
            "model_selection": [int(x) for x in getattr(env, "model_selection", [])],
            "expert_selection_counts": exp_counts, "expert_selection": exp_counts,
            "max_node_share": max_node_share, "action_entropy": Hn,
            "max_expert_share": max_expert_share,
            "learning_rate": float(actual_lrs["learning_rate"]), "lr": float(actual_lrs["learning_rate"]),
            "lr_actor": actual_lrs["lr_actor"], "lr_critic": actual_lrs["lr_critic"], "lr_alpha": actual_lrs["lr_alpha"],
            "route": task_cfg.get("route"), "episode_segment": ("branch6000_ddqn_continuation_4001_6000" if (algo == "ddqn_branch" and int(ep) >= 4001) else ("branch6000_dqn_fresh_1_6000" if algo == "dqn_branch" else "other")),
            "epsilon": (float(epsilon_schedule(ep, int(task_cfg.get("epsilon_schedule_episodes", 4000))))
                        if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch", "ddpg", "td3", "ddpg_a", "ddpg_b") else None),
            "sac_alpha": (float(ag["log_alpha"].detach().exp().item()) if algo in ("sac", "sac_hybrid") else None),
            "global_step": int(global_step), "updates": int(updates), "update_count": int(updates),
            "replay_size": (int(replay.size) if hasattr(replay, "size") else 0),
            "rollout_buffer_size": int(len(ppo_buf)) if ppo_buf is not None else 0,
            **rs,
            **{k: last_metrics.get(k) for k in [
                "loss_q", "loss_pi", "loss_actor", "loss_v", "loss_q1", "loss_q2", "loss_nav", "loss_lat", "loss_critic", "loss_alpha", "grad_q", "grad_pi", "approx_kl", "clip_frac",
                "policy_entropy", "mec_entropy", "power_entropy", "bandwidth_entropy",
                "entropy", "total_entropy", "entropy_after_update", "entropy_before_minus_after", "alpha", "alpha_pre", "alpha_clamp_low", "alpha_clamp_high",
                "alpha_bound_hit", "sac_target_entropy", "entropy_gap", "entropy_regularization_term", "mean_entropy_bonus",
                "sac_logprob_coordinate", "mean_gaussian_mu_p", "mean_gaussian_mu_b", "gaussian_mean_mu_p", "gaussian_mean_mu_b", "gaussian_std_p", "gaussian_std_b",
                "sampled_resource_power_w_mean", "sampled_resource_bandwidth_mhz_mean", "deterministic_mean_power_w", "deterministic_mean_bandwidth_mhz",
                "critic_td_error", "mean_q", "mean_q1", "mean_q2", "q_value", "mean_target_q", "mean_bellman_target", "td_error", "td_error_q2", "td_error_signed", "td_error_nav", "td_error_lat", "td_error_signed_nav", "td_error_signed_lat",
                "mean_q_nav", "mean_q_lat", "mean_q_joint", "mean_target_q_nav", "mean_target_q_lat", "mean_r_nav", "mean_r_lat", "reward_decomposition_error_max",
                "critic_shared_trunk_grad_norm", "critic_q_nav_head_grad_norm", "critic_q_lat_head_grad_norm",
                "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_joint_grad_norm", "diag_weighted_combo_grad_norm", "diag_unweighted_sum_grad_norm",
                "diag_weighted_over_0.1nav_plus_0.9lat", "diag_weighted_over_unweighted_sum", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction",
                "diag_actor_shared_trunk_grad_norm_nav", "diag_actor_shared_trunk_grad_norm_lat", "diag_actor_shared_trunk_grad_norm_joint", "diag_stage_value_errors",
                "grad_body", "grad_value_head", "grad_mec_adv_head", "grad_power_adv_head", "grad_bw_adv_head",
                "grad_power_head", "grad_bw_head", "grad_mec_head", "node_power_means", "node_power_stds", "node_bandwidth_means", "node_bandwidth_stds",
                "node_power_range_mean", "node_bandwidth_range_mean", "selected_node_power_mean", "selected_node_bandwidth_mean", "selected_node_q_mean",
                "node_q_means", "prob_q_spearman", "prob_q_top1_agreement", "conditional_node_power_sat95", "conditional_node_bandwidth_sat95", "conditional_node_joint_sat95",
                "q_action_range", "q_mean", "q_std", "q_abs_max", "q_min", "q_max", "online_target_mae_feasible", "online_target_selected_mae", "online_target_mae_all",
                "target_mode_ddqn", "q_target_mean_feasible", "q_target_min_feasible", "q_target_max_feasible",
                "q_online_mean_feasible_next", "q_online_min_feasible_next", "q_online_max_feasible_next",
                "td_error_abs_mean", "td_error_p95", "online_target_action_agreement_rate", "online_target_max_action_gap_mean",
                "target_double_selected_vs_target_greedy_gap", "batch_joint_action_unique_count", "batch_joint_action_coverage", "batch_feasible_action_coverage",
                "value_head_mean", "value_head_std", "value_head_min", "value_head_max", "mec_adv_mean", "mec_adv_std", "mec_adv_abs_max",
                "power_adv_mean", "power_adv_std", "power_adv_abs_max", "bandwidth_adv_mean", "bandwidth_adv_std", "bandwidth_adv_abs_max",
                "actor_max_prob", "actor_entropy", "ppo_epochs_done", "target_kl_early_stop",
                "critic_updates", "actor_updates", "target_updates", "ratio_mean", "ratio_std"]},
            "r_nav_sum": (float(ep_decomp["r_nav"]) if algo == "ddpg_b" else None),
            "r_lat_sum": (float(ep_decomp["r_lat"]) if algo == "ddpg_b" else None),
            "reward_decomposition_episode_max_error": (float(ep_decomp["max_err"]) if algo == "ddpg_b" else None),
            "reward_decomposition_expected_identity_error": (float(ep_decomp.get("expected_identity_err", abs((0.1*ep_decomp["r_nav"]+0.9*ep_decomp["r_lat"])-ep_r))) if algo == "ddpg_b" else None),
            "power_selection_counts": ({str(ja.P_SET_W[i]): int(v) for i, v in enumerate(ep_select["power"])} if algo in ("ddqn_branch", "dqn_branch") else None),
            "bandwidth_selection_counts": ({str(ja.B_SET_MHZ[i]): int(v) for i, v in enumerate(ep_select["bandwidth"])} if algo in ("ddqn_branch", "dqn_branch") else None),
            "power_selection_entropy": (float(-sum((v/sum(ep_select["power"]))*math.log(v/sum(ep_select["power"])) for v in ep_select["power"] if v>0)) if algo in ("ddqn_branch", "dqn_branch") and sum(ep_select["power"])>0 else None),
            "bandwidth_selection_entropy": (float(-sum((v/sum(ep_select["bandwidth"]))*math.log(v/sum(ep_select["bandwidth"])) for v in ep_select["bandwidth"] if v>0)) if algo in ("ddqn_branch", "dqn_branch") and sum(ep_select["bandwidth"])>0 else None),
            "joint_action_count_episode": (len(ep_select["joint_actions"]) if algo in ("ddqn_branch", "dqn_branch") else None),
            "joint_action_entropy_episode": (float(-sum((v/sum(ep_select["joint_actions"].values()))*math.log(v/sum(ep_select["joint_actions"].values())) for v in ep_select["joint_actions"].values() if v>0)) if algo in ("ddqn_branch", "dqn_branch") and ep_select["joint_actions"] else None),
            "joint_action_coverage_episode": ((len(ep_select["joint_actions"])/240.0) if algo in ("ddqn_branch", "dqn_branch") else None),
            "feasible_action_coverage_episode": ((len(set(ep_select["joint_actions"].keys()) & ep_select["feasible_ids"])/max(len(ep_select["feasible_ids"]),1)) if algo in ("ddqn_branch", "dqn_branch") else None),
            "feasible_action_union_count_episode": ((len(ep_select["feasible_ids"])) if algo in ("ddqn_branch", "dqn_branch") else None),
            "episode_time_sec": float(ep_wall),
            "cumulative_elapsed_sec": float(cum_before + time.time() - run_t0),
            "elapsed_sec": float(run_t0 and time.time() - run_t0),
            "throughput_ep_per_min": float(60.0 / np.mean(list(recent_times))) if recent_times else None,
            "smoke": bool(args.smoke),
        }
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
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
        if (not args.smoke) and (ep % 500 == 0 or ep == int(args.episodes)):
            save_checkpoint(out / f"stage_{ep}.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
        if args.smoke and ep % 10 == 0:
            save_checkpoint(out / f"smoke_ep{ep}.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=True, nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
        _yf_a = (jc.OPS / f"YIELD_{algo}").exists()
        if (not args.smoke) and int(ep) < int(args.episodes) and _yf_a:
            # Cooperative yield: only between complete episodes, after history durability;
            # save full recovery state and exit cleanly so GPU memory is released safely.
            _reason = "GPU_MEMORY_EMERGENCY_YIELD"
            _flag = str(jc.OPS / f"YIELD_{algo}")
            save_checkpoint(out / "last.pt", algo, ag, task_cfg, ep, global_step, updates,
                            reward, replay, ppo_buf, mapr, rng_state, last_metrics, hist_count, smoke=False,
                            nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
            jc.write_json_atomic(out / "yield_state.json", {
                "time": jc.now_bjt(), "algorithm": algo, "episode": int(ep), "global_step": int(global_step),
                "updates": int(updates), "hist_rows": int(hist_count),
                "reason": _reason, "flag": _flag,
                "note": "yielded at episode boundary after last.pt durability; no in-episode interruption"})
            hist_f.flush(); upd_f.flush(); steps_f.flush(); offline_f.flush()
            hist_f.close(); upd_f.close(); steps_f.close(); offline_f.close()
            print(f"[{algo}] YIELD ({_reason}) at episode {ep}/{args.episodes} checkpoint=last.pt", flush=True)
            return 77
        if ep % 100 == 0 or ep == int(args.episodes) or args.smoke:
            print(f"[{algo}] episode {ep}/{args.episodes} step={global_step} updates={updates} "
                  f"epR={ep_r:.4f} SR={1 if success else 0} T={T} L={L_i} "
                  f"P={rs.get('mean_power_w')} B={rs.get('mean_bandwidth_hz')} "
                  f"sat95=({rs.get('power_sat95')},{rs.get('bandwidth_sat95')},{rs.get('joint_sat95')})",
                  flush=True)
    # final flush & save
    if not args.smoke and hist_count >= int(args.episodes):
        save_checkpoint(out / "last.pt", algo, ag, task_cfg, int(args.episodes), global_step, updates,
                        reward, replay, ppo_buf, {}, rng_state, last_metrics, hist_count, smoke=args.smoke, nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
        save_checkpoint(out / f"stage_{int(args.episodes)}.pt", algo, ag, task_cfg, int(args.episodes),
                        global_step, updates, reward, replay, ppo_buf, {}, rng_state, last_metrics, hist_count, nstep=(nstep if algo in ("dqn", "ddqn", "ddqn_branch", "dqn_branch") else None))
        (out / "DONE").write_text(json.dumps({"episode": int(args.episodes), "time": jc.now_bjt(),
                                             "route": task_cfg.get("route"), "start_episode": int(task_cfg.get("start_episode", 0)),
                                             "new_episodes_completed": int(hist_count) - int(task_cfg.get("start_episode", 0)),
                                             "hist_rows": int(hist_count),
                                             "global_step": global_step, "updates": updates}, indent=2))
    hist_f.close(); upd_f.close(); steps_f.close(); offline_f.close()
    print(json.dumps({"done": True, "algorithm": algo, "episodes": int(args.episodes),
                      "hist_count": hist_count, "updates": updates, "global_step": global_step,
                      "elapsed_sec": time.time() - run_t0, "smoke": bool(args.smoke)}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main() or 0)
