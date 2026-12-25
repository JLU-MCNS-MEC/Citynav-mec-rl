#!/usr/bin/env python3
"""K11-A PPO Improvement (A/B/C) common utilities.

Read-only reuse of historical environment/state/reward/predictor/expert code.
No historical code or experiment directory is modified. All network weights
for A/B/C are trained from Episode 0 random initialization; frozen expert and
predictor checkpoints are environment modules.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P9K = ROOT.parent
REPO = HERE.parents[5]
os.environ.setdefault("MEC_POSITIONS_FILE", str(REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10.json"))
os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")

for _p in [
    str(P9K / "k11_expert_quality_prior/scripts"),
    str(P9K / "k10_additive_single_step_latency/scripts"),
    str(P9K / "scripts"),
    str(P9K / "k10a_k11a_6000_closed_loop_evaluation/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import k11_common as k11c
import k10_common as k10c
import k_common as kc
import train17c as base
from nets17 import ActorCritic17, masked_softmax, mask_logits
import co_common as coc

CONFIG = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
EXPERT_ORDER = list(CONFIG["expert_order"])
EXPERT_IDX = {k: i for i, k in enumerate(EXPERT_ORDER)}
ALPHA = float(CONFIG["reward"]["alpha"])
BETA = float(CONFIG["reward"]["beta"])
D_REF = float(CONFIG["reward"]["d_ref_ms"])
GAMMA = float(CONFIG["ppo"]["gamma"])
GAE_LAMBDA = float(CONFIG["ppo"]["ppo_gae_lambda"])
CLIP = float(CONFIG["ppo"]["ppo_clip"])
ROLLOUT = int(CONFIG["ppo"]["ppo_rollout"])
MINIBATCH = int(CONFIG["ppo"]["ppo_minibatch"])
PPO_EPOCHS = int(CONFIG["ppo"]["ppo_epochs"])
LR_START = float(CONFIG["ppo"]["lr_actor"])
LR_END = float(CONFIG["ppo"]["lr_final"])
LR_SCHEDULE = int(CONFIG["ppo"]["lr_schedule_episodes"])
ENTROPY_COEF = float(CONFIG["ppo"]["ppo_entropy"])
TARGET_KL = float(CONFIG["ppo"]["ppo_target_kl"])
VALUE_COEF = float(CONFIG["ppo"]["value_loss_coef"])
GRAD_CLIP = float(CONFIG["ppo"]["gradient_clip"])
EPISODES = int(CONFIG["ppo"]["episodes"])
SEED = int(CONFIG["ppo"]["seed"])
STATE_DIM = int(CONFIG["state_dim"])
N_ACT = int(CONFIG["action_dim"])
ETA_PHY = float(CONFIG["method_a"]["eta_phy"])
LAT_TOL = float(CONFIG["method_a"]["latency_tie_tol_ms"])
EN_TOL = float(CONFIG["method_a"]["energy_tie_tol_j"])
BETA_PRIOR = float(CONFIG["method_b"]["beta_prior"])
VARIANT_MAP = {"A": "K11-A-PPO-A", "B": "K11-A-PPO-B", "C": "K11-A-PPO-C"}
VARIANT_REV = {v: k for k, v in VARIANT_MAP.items()}
SERVER_ROOT = Path(CONFIG["server_root"])
SERVER_LOG = Path(CONFIG["server_log_root"])
HIST_EVAL_DIR = Path(CONFIG["historical_reference"]["k11a_closed_loop_dir"])

# Ordered pairs i!=j over 10 actions for physical dominance auxiliary loss
PAIR_I = np.asarray([i for i in range(N_ACT) for j in range(N_ACT) if i != j], dtype=np.int64)
PAIR_J = np.asarray([j for i in range(N_ACT) for j in range(N_ACT) if i != j], dtype=np.int64)
assert len(PAIR_I) == 90


def now_bjt() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    raise TypeError(type(x))


def write_json_atomic(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_text_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def write_csv(path, rows, fieldnames=None):
    import csv
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def append_jsonl(path, row, fsync=True):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, default=_json_default) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def load_quality_tables():
    qt = k11c.load_expert_quality_tables()
    q_sr_f32 = np.asarray(qt["q_sr"], np.float32)
    q_f1_f32 = np.asarray(qt["q_f1"], np.float32)
    q_sr64 = np.asarray(q_sr_f32, np.float64)
    q_map = {EXPERT_ORDER[i]: float(q_sr_f32[i]) for i in range(len(EXPERT_ORDER))}
    return qt, q_sr_f32, q_f1_f32, q_sr64, q_map


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def load_train_data():
    td = CONFIG["training_data"]
    tp = Path(td["train_tasks"])
    op = Path(td["round_orders"])
    if sha256_file(tp) != td["train_tasks_sha256"]:
        raise RuntimeError("train tasks SHA mismatch")
    if sha256_file(op) != td["round_orders_sha256"]:
        raise RuntimeError("round orders SHA mismatch")
    tasks = json.loads(tp.read_text())
    orders = json.loads(op.read_text())["orders"]
    return tasks, orders, tp, op


def load_tasks(split):
    ev = CONFIG["evaluation"]["task_manifests"]
    mp = Path(ev[split])
    exp_sha = ev[f"{split}_sha256"]
    if sha256_file(mp) != exp_sha:
        raise RuntimeError(f"{split} manifest SHA mismatch")
    raw = json.loads(mp.read_text())
    if split == "dev300":
        tasks = list(raw["tasks"])
    elif split == "val_seen":
        tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    else:
        raise ValueError(split)
    return tasks, mp, exp_sha


def make_env(device):
    pool = k11c.load_pool_k11(CONFIG["training_data"]["pool_version"], device)
    env_cfg = base.load_config(str(CONFIG["training_data"]["env_config"]))
    norm = load_norm_file(CONFIG["training_data"]["norm_file"])
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models, norm, env_cfg,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    return pool, env_cfg, env, ctx


def make_reward():
    return k11c.make_k11_reward()


def build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1):
    return k11c.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1=q_f1)


class DualCriticActorCritic17(nn.Module):
    """Shared body + original Actor head + two independent value heads."""
    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 256, n_act: int = N_ACT):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_act)
        self.v_s = nn.Linear(hidden, 1)
        self.v_l = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v_s(h).squeeze(-1), self.v_l(h).squeeze(-1)


def make_agent(variant: str, device, cfg: dict | None = None):
    """Construct fresh network + Adam optimizer from random initialization."""
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    lr = float(CONFIG["ppo"]["lr_actor"]) if cfg is None else float(cfg["lr_actor"])
    if v in ("A", "B"):
        ac = ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).to(device)
        if v == "B":
            # Residual Actor last layer zero => initial fused policy is prior policy.
            with torch.no_grad():
                ac.pi.weight.zero_()
                ac.pi.bias.zero_()
        ag = {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=lr), "variant": v}
    elif v == "C":
        ac = DualCriticActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).to(device)
        ag = {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=lr), "variant": v}
    else:
        raise ValueError(variant)
    ag["critic_updates"] = 0
    return ag


def model_parameter_count(variant: str) -> int:
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    if v in ("A", "B"):
        return sum(p.numel() for p in ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).parameters())
    return sum(p.numel() for p in DualCriticActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT).parameters())


def set_lr(ag, ep: int):
    frac = min((ep - 1) / max(LR_SCHEDULE - 1, 1), 1.0)
    lr = LR_START + (LR_END - LR_START) * frac
    for key, opt in ag.items():
        if key.startswith("opt") and key != "opt_alpha":
            for g in opt.param_groups:
                g["lr"] = lr
    return lr


def candidate_arrays(env, meta):
    rows = env.candidate_table()
    lats = np.asarray([float(r["latency"]["d_coll_ms"]) for r in rows], np.float64)
    ens = np.asarray([float(r["service_energy_j"]) for r in rows], np.float64)
    mts = np.asarray([EXPERT_IDX[r["model_type"]] for r in rows], np.int64)
    fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
    if len(rows) != N_ACT or lats.shape != (N_ACT,):
        raise RuntimeError("candidate array shape mismatch")
    return rows, lats, ens, mts, fm


def build_physical_pairs(lats, ens, mts, fm):
    """Ordered dominance pairs (i dominates j): same expert, both feasible,
    d_i < d_j - tol, E_i <= E_j + tol. Pair weight=(d_j-d_i)/400."""
    i = PAIR_I
    j = PAIR_J
    valid = (fm[i] & fm[j] & (mts[i] == mts[j]) &
             (lats[i] < lats[j] - LAT_TOL) & (ens[i] <= ens[j] + EN_TOL))
    pv = valid.astype(np.float32)
    pw = ((lats[j] - lats[i]) / D_REF).astype(np.float32) * pv
    return pv, pw, int(valid.sum())


def compute_prior_B(lats, mts, fm, q_sr64, beta=BETA_PRIOR):
    """RAGA-SR additive utility prior:
    U(m)=0.1*Q_m+0.9*(1-d_m/400); logits=beta*(U-max_feasible_U)."""
    u = 0.1 * q_sr64[mts] + 0.9 * (1.0 - lats / D_REF)
    if fm.any():
        u_shift = u - np.max(u[fm])
        prior_action = int(np.flatnonzero(fm)[int(np.argmax(u[fm]))])
    else:
        u_shift = u.copy()
        prior_action = None
    prior_logits = (beta * u_shift).astype(np.float32)
    return u.astype(np.float64), prior_logits, prior_action


def physical_step_info(lats, ens, mts, fm, action, probs):
    """Same-expert min-latency hit/regret + dominance diagnostics for one decision step."""
    out = {
        "n_feasible": int(fm.sum()), "same_expert_comparable": False,
        "same_expert_feasible_count": 0, "same_expert_min_mec": None,
        "same_expert_min_latency_ms": None, "same_expert_regret_ms": None,
        "same_expert_hit_min": None, "dominated_feasible_count": 0,
        "selected_is_dominated": False, "dominated_extra_latency_ms": 0.0,
        "dominated_extra_energy_j": 0.0, "policy_prob_mass_on_dominated": None,
        "valid_pair_count": 0,
    }
    if action is None or not fm[int(action)]:
        return out
    a = int(action)
    pv, pw, npair = build_physical_pairs(lats, ens, mts, fm)
    out["valid_pair_count"] = npair
    mtype = int(mts[a])
    same_feas = [i for i in range(N_ACT) if fm[i] and int(mts[i]) == mtype]
    out["same_expert_feasible_count"] = len(same_feas)
    if len(same_feas) >= 2:
        d_sel = float(lats[a])
        d_min = min(float(lats[i]) for i in same_feas)
        best = min(same_feas, key=lambda i: float(lats[i]))
        out.update({
            "same_expert_comparable": True, "same_expert_min_mec": int(best),
            "same_expert_min_latency_ms": float(d_min),
            "same_expert_regret_ms": float(d_sel - d_min),
            "same_expert_hit_min": bool(d_sel <= d_min + LAT_TOL),
        })
    # dominated feasible actions across all experts: j dominated if some
    # feasible same-expert i has lower latency and <= energy
    dominated = []
    dominators = {}
    for jj in range(N_ACT):
        if not fm[jj]:
            continue
        doms = [ii for ii in range(N_ACT) if ii != jj and fm[ii] and int(mts[ii]) == int(mts[jj])
                and float(lats[ii]) < float(lats[jj]) - LAT_TOL and float(ens[ii]) <= float(ens[jj]) + EN_TOL]
        if doms:
            dominated.append(jj)
            dominators[jj] = min(doms, key=lambda ii: (float(lats[ii]), float(ens[ii])))
    out["dominated_feasible_count"] = len(dominated)
    if probs is not None and len(dominated) > 0:
        out["policy_prob_mass_on_dominated"] = float(sum(float(probs[jj]) for jj in dominated))
    elif probs is not None:
        out["policy_prob_mass_on_dominated"] = 0.0
    if a in dominators:
        best = dominators[a]
        out["selected_is_dominated"] = True
        out["dominated_extra_latency_ms"] = float(lats[a] - lats[best])
        out["dominated_extra_energy_j"] = float(ens[a] - ens[best])
    return out


def policy_step(variant, ag, s, meta, lats, ens, mts, fm, q_sr64, device, explore=True):
    """One policy forward/action. Returns (action, logp, val_total, extras)."""
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    st = torch.as_tensor(np.asarray(s, np.float32)[None], device=device)
    mk = torch.as_tensor(np.asarray(fm, np.float32)[None], device=device)
    extras = {}
    with torch.no_grad():
        if v == "C":
            residual_logits, vs, vl = ag["ac"](st)
            fused_logits = residual_logits
            val_s = float(vs[0]); val_l = float(vl[0]); val_total = ALPHA * val_s + BETA * val_l
            extras.update({"val_s": val_s, "val_l": val_l})
        else:
            residual_logits, val = ag["ac"](st)
            val_total = float(val[0])
            if v == "B":
                prior_u, prior_logits_np, prior_action = compute_prior_B(lats, mts, fm, q_sr64)
                prior_logits = torch.as_tensor(prior_logits_np[None], device=device)
                fused_logits = residual_logits + prior_logits
                prior_p = masked_softmax(prior_logits, mk)
                fused_p = masked_softmax(fused_logits, mk)
                if float(fused_p.sum()) < 1e-12:
                    return None, None, None, {"empty_mask": True}
                # KL(fused||prior) and KL(prior||fused)
                log_f = torch.log(fused_p.clamp_min(1e-12))
                log_p = torch.log(prior_p.clamp_min(1e-12))
                kl_fp = float((fused_p * (log_f - log_p)).sum())
                kl_pf = float((prior_p * (log_p - log_f)).sum())
                prior_ent = float(-(prior_p * torch.log(prior_p.clamp_min(1e-12))).sum())
                fused_ent = float(-(fused_p * torch.log(fused_p.clamp_min(1e-12))).sum())
                res_np = residual_logits[0].detach().cpu().numpy().astype(np.float64)
                feas_res = res_np[fm] if fm.any() else res_np
                fea_prior = prior_logits_np[fm] if fm.any() else prior_logits_np
                extras.update({
                    "prior_u": prior_u, "prior_logits": prior_logits_np,
                    "prior_action": prior_action,
                    "prior_expert": int(mts[prior_action]) if prior_action is not None else None,
                    "residual_logits": res_np,
                    "residual_logit_mean": float(np.mean(feas_res)),
                    "residual_logit_std": float(np.std(feas_res)),
                    "residual_logit_norm": float(np.linalg.norm(feas_res)),
                    "centered_residual_logit_norm": float(np.linalg.norm(feas_res - np.mean(feas_res))),
                    "prior_logit_range": float(np.max(fea_prior) - np.min(fea_prior)),
                    "prior_policy_entropy": prior_ent,
                    "fused_policy_entropy": fused_ent,
                    "kl_fused_prior": kl_fp,
                    "kl_prior_fused": kl_pf,
                })
            else:
                fused_logits = residual_logits
                fused_p = masked_softmax(fused_logits, mk)
                if float(fused_p.sum()) < 1e-12:
                    return None, None, None, {"empty_mask": True}
        p = masked_softmax(fused_logits, mk)
        if float(p.sum()) < 1e-12:
            return None, None, None, {"empty_mask": True}
        extras["probs_np"] = p[0].detach().cpu().numpy().astype(np.float64)
        if v == "B":
            det_action = int(p[0].argmax())
            extras["det_action"] = det_action
        if explore:
            a = int(torch.multinomial(p[0], 1).item())
            logp = float(torch.log(p[0, a] + 1e-12))
        else:
            a = int(p[0].argmax())
            logp = None
    return a, logp, val_total, extras


# ---------------------------------------------------------------------------
# On-policy rollout buffer
# ---------------------------------------------------------------------------
class ImpPpoBuffer:
    def __init__(self, variant: str):
        self.variant = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
        self.rows_raw = []

    def __len__(self):
        return len(self.rows_raw)

    def clear(self):
        self.rows_raw = []

    def add(self, row: dict):
        v = self.variant
        rw = float(row["reward"]); rl = float(row["r_latency"]); tc = float(row["terminal_comp"])
        done_b = bool(row["terminal"]); succ = bool(row["success"])
        T = int(row["n_service"])
        den = float(row.get("denominator", D_REF))
        if not all(math.isfinite(x) for x in (rw, rl, tc, float(row["d_cum_ms"]), float(row["logp"]),
                                               float(row["val"]), den, float(row["delay_ms"]))):
            raise ValueError("non-finite PPO row")
        if float(row["delay_ms"]) < 0:
            raise ValueError("negative delay_ms")
        if abs(rw - (rl + tc)) > 1e-8:
            raise ValueError(f"reward != r_lat+comp: {rw} vs {rl + tc}")
        if not done_b:
            if tc != 0.0 or succ:
                raise ValueError("nonterminal row has terminal fields")
        else:
            exp_tc = (BETA + ALPHA * (1.0 if succ else 0.0)) if T > 0 else 0.0
            if abs(tc - exp_tc) > 1e-7:
                raise ValueError(f"terminal comp {tc} != {exp_tc}")
            if T <= 0 and (abs(rw) > 1e-12 or abs(tc) > 1e-12 or succ):
                raise ValueError("zero-service terminal must be zero")
        rec = {
            "s": np.asarray(row["s"], np.float32).copy(),
            "m": np.asarray(row["m"], np.float32).copy(),
            "a": int(row["a"]), "reward": rw, "terminal": done_b, "success": succ,
            "r_latency": rl, "terminal_comp": tc, "delay_ms": float(row["delay_ms"]),
            "d_cum_ms": float(row["d_cum_ms"]), "n_service": T, "denominator": den,
            "logp": float(row["logp"]), "val": float(row["val"]),
            "s2": np.asarray(row["s2"], np.float32).copy(),
            "m2": np.asarray(row["m2"], np.float32).copy(),
        }
        if v == "A":
            rec["pair_valid"] = np.asarray(row["pair_valid"], np.float32).copy()
            rec["pair_weight"] = np.asarray(row["pair_weight"], np.float32).copy()
            rec["cand_latency"] = np.asarray(row["cand_latency"], np.float64).copy()
            rec["cand_energy"] = np.asarray(row["cand_energy"], np.float64).copy()
            rec["expert_idx"] = np.asarray(row["expert_idx"], np.int64).copy()
            rec["feasible"] = np.asarray(row["feasible"], np.float32).copy()
        elif v == "B":
            rec["prior_logits"] = np.asarray(row["prior_logits"], np.float32).copy()
            rec["prior_u"] = np.asarray(row["prior_u"], np.float64).copy()
            rec["prior_action"] = int(row["prior_action"])
            rec["cand_latency"] = np.asarray(row["cand_latency"], np.float64).copy()
            rec["cand_energy"] = np.asarray(row["cand_energy"], np.float64).copy()
            rec["expert_idx"] = np.asarray(row["expert_idx"], np.int64).copy()
            rec["feasible"] = np.asarray(row["feasible"], np.float32).copy()
        elif v == "C":
            rs = float(row["r_s"]); rl_unw = float(row["r_l"])
            if abs(rs - (1.0 if (done_b and succ) else 0.0)) > 1e-12:
                raise ValueError(f"r_s mismatch {rs}")
            if not done_b:
                exp_rl = rl / BETA
            elif T > 0:
                exp_rl = rl / BETA + 1.0
            else:
                exp_rl = 0.0
            if abs(rl_unw - exp_rl) > 1e-7:
                raise ValueError(f"r_L mismatch {rl_unw} vs {exp_rl}")
            if abs(rw - (ALPHA * rs + BETA * rl_unw)) > 1e-7:
                raise ValueError(f"reward decomp mismatch {rw} vs {ALPHA*rs+BETA*rl_unw}")
            rec["r_s"] = rs; rec["r_l"] = rl_unw
            rec["val_s"] = float(row["val_s"]); rec["val_l"] = float(row["val_l"])
        self.rows_raw.append(rec)

    def state_dict(self):
        out = []
        for d in self.rows_raw:
            q = {}
            for k, v in d.items():
                q[k] = v.copy() if isinstance(v, np.ndarray) else v
            out.append(q)
        return {"variant": self.variant, "alpha": ALPHA, "beta": BETA, "d_ref": D_REF,
                "gamma": GAMMA, "rows_raw": out}

    def load_state_dict(self, sd):
        if sd.get("variant") != self.variant:
            raise ValueError(f"buffer variant mismatch {sd.get('variant')} vs {self.variant}")
        self.rows_raw = []
        for d in sd.get("rows_raw", []):
            rec = {}
            for k, v in d.items():
                if k in ("s", "m", "s2", "m2"):
                    rec[k] = np.asarray(v, np.float32).copy()
                elif k in ("pair_valid", "pair_weight", "feasible"):
                    rec[k] = np.asarray(v, np.float32).copy()
                elif k in ("cand_latency", "cand_energy", "prior_u"):
                    rec[k] = np.asarray(v, np.float64).copy()
                elif k in ("expert_idx",):
                    rec[k] = np.asarray(v, np.int64).copy()
                elif k in ("prior_logits",):
                    rec[k] = np.asarray(v, np.float32).copy()
                else:
                    rec[k] = v
            self.rows_raw.append(rec)

    def audit(self):
        n = len(self.rows_raw)
        if n == 0:
            return {"n": 0, "pass": True, "max_abs_reward_identity_diff": 0.0,
                    "max_abs_decomp_identity_diff": 0.0, "bad_terminal_comp": 0,
                    "bad_zero_service_rows": 0, "nonterminal_comp_nonzero": 0}
        rw = np.asarray([d["reward"] for d in self.rows_raw], float)
        rl = np.asarray([d["r_latency"] for d in self.rows_raw], float)
        tc = np.asarray([d["terminal_comp"] for d in self.rows_raw], float)
        done = np.asarray([d["terminal"] for d in self.rows_raw], bool)
        succ = np.asarray([d["success"] for d in self.rows_raw], bool)
        T = np.asarray([d["n_service"] for d in self.rows_raw], int)
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm_bad = int(np.sum((~done) & (tc != 0)))
        exp_tc = np.where(done, np.where(T > 0, np.where(succ, BETA + ALPHA, BETA), 0.0), 0.0)
        bad_tc = int(np.sum(done & (np.abs(tc - exp_tc) > 1e-7)))
        bad_zero = int(np.sum((T <= 0) & (done & (succ | (np.abs(rw) > 1e-9) | (np.abs(tc) > 1e-9)))))
        max_decomp = 0.0
        if self.variant == "C":
            rs = np.asarray([d["r_s"] for d in self.rows_raw], float)
            rl_unw = np.asarray([d["r_l"] for d in self.rows_raw], float)
            max_decomp = float(np.max(np.abs(rw - (ALPHA * rs + BETA * rl_unw))))
        ok = bool(max_id <= 1e-6 and nonterm_bad == 0 and bad_tc == 0 and bad_zero == 0 and max_decomp <= 1e-6)
        return {"n": n, "max_abs_reward_identity_diff": max_id,
                "max_abs_decomp_identity_diff": max_decomp, "nonterminal_comp_nonzero": nonterm_bad,
                "bad_terminal_comp": bad_tc, "bad_zero_service_rows": bad_zero,
                "finite": bool(np.all(np.isfinite(rw)) and np.all(np.isfinite(rl))),
                "pass": ok}


# ---------------------------------------------------------------------------
# GAE / PPO updates
# ---------------------------------------------------------------------------
def _chunks(rows):
    chunks, start = [], 0
    n = len(rows)
    for i in range(1, n + 1):
        if i == n or rows[i - 1]["terminal"]:
            chunks.append((start, i))
            start = i
    return chunks


def _bootstrap_values_single(ag, rows, device):
    """Compute V(s2) for nonterminal chunk-end rows of single-critic model."""
    ends = [a1 - 1 for a0, a1 in _chunks(rows) if not rows[a1 - 1]["terminal"]]
    vals = {}
    if ends:
        S2 = torch.as_tensor(np.stack([rows[i]["s2"] for i in ends]), dtype=torch.float32, device=device)
        with torch.no_grad():
            _, v = ag["ac"](S2)
        v = v.detach().cpu().numpy().astype(np.float64)
        for k, i in enumerate(ends):
            vals[i] = float(v[k])
    return vals


def _bootstrap_values_dual(ag, rows, device):
    ends = [a1 - 1 for a0, a1 in _chunks(rows) if not rows[a1 - 1]["terminal"]]
    vs_map, vl_map = {}, {}
    if ends:
        S2 = torch.as_tensor(np.stack([rows[i]["s2"] for i in ends]), dtype=torch.float32, device=device)
        with torch.no_grad():
            _, vs, vl = ag["ac"](S2)
        vs = vs.detach().cpu().numpy().astype(np.float64)
        vl = vl.detach().cpu().numpy().astype(np.float64)
        for k, i in enumerate(ends):
            vs_map[i] = float(vs[k]); vl_map[i] = float(vl[k])
    return vs_map, vl_map


def _gae_single(rows, R, VAL, boot):
    n = len(rows)
    adv = np.zeros(n, np.float64)
    td = np.zeros(n, np.float64)
    for a0, a1 in _chunks(rows):
        last = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            term = 1.0 if rows[t]["terminal"] else 0.0
            if term > 0.5:
                v_next = 0.0
            elif t == a1 - 1:
                v_next = float(boot[t])
            else:
                v_next = float(VAL[t + 1])
            delta = R[t] + GAMMA * (1.0 - term) * v_next - float(VAL[t])
            last = delta + GAMMA * GAE_LAMBDA * (1.0 - term) * last
            td[t] = delta; adv[t] = last
    return adv, td


def _gae_dual(rows, R_S, R_L, R_ORIG, VS, VL, boot_s, boot_l):
    n = len(rows)
    AS = np.zeros(n, np.float64); AL = np.zeros(n, np.float64)
    AO = np.zeros(n, np.float64)
    V_TOT = ALPHA * VS + BETA * VL
    for a0, a1 in _chunks(rows):
        lastS = lastL = lastO = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            term = 1.0 if rows[t]["terminal"] else 0.0
            if term > 0.5:
                vnS = vnL = vnO = 0.0
            elif t == a1 - 1:
                vnS = float(boot_s[t]); vnL = float(boot_l[t]); vnO = ALPHA * vnS + BETA * vnL
            else:
                vnS = float(VS[t + 1]); vnL = float(VL[t + 1]); vnO = float(V_TOT[t + 1])
            dS = R_S[t] + GAMMA * (1.0 - term) * vnS - float(VS[t])
            dL = R_L[t] + GAMMA * (1.0 - term) * vnL - float(VL[t])
            dO = R_ORIG[t] + GAMMA * (1.0 - term) * vnO - float(V_TOT[t])
            lastS = dS + GAMMA * GAE_LAMBDA * (1.0 - term) * lastS
            lastL = dL + GAMMA * GAE_LAMBDA * (1.0 - term) * lastL
            lastO = dO + GAMMA * GAE_LAMBDA * (1.0 - term) * lastO
            AS[t] = lastS; AL[t] = lastL; AO[t] = lastO
    return AS, AL, AO


def _std_clamp(adv_np, device):
    adv = torch.as_tensor(adv_np, dtype=torch.float32, device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return torch.clamp(adv, -10.0, 10.0)


def _explained_variance(pred, target):
    pred = np.asarray(pred, np.float64); target = np.asarray(target, np.float64)
    var = float(np.var(target))
    if var <= 1e-15:
        return None
    return float(1.0 - np.mean((pred - target) ** 2) / var)


def _grad_norm_params(loss, params):
    if not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    tot = 0.0
    for g in grads:
        if g is not None:
            tot += float(g.detach().pow(2).sum().item())
    return math.sqrt(tot)


def ppo_update_imp(ag, buf: ImpPpoBuffer, device, cfg, variant, episode=0, update_idx=0):
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    rows = buf.rows_raw
    n = len(rows)
    if n == 0:
        return {"empty_buffer": True}
    S = torch.as_tensor(np.stack([r["s"] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.stack([r["m"] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r["a"] for r in rows]), dtype=torch.long, device=device)
    R = np.asarray([r["reward"] for r in rows], np.float64)
    TERM = np.asarray([1.0 if r["terminal"] else 0.0 for r in rows], np.float64)
    LOGP = torch.as_tensor(np.asarray([r["logp"] for r in rows]), dtype=torch.float32, device=device)
    VAL = np.asarray([r["val"] for r in rows], np.float64)
    mb = int(cfg.get("ppo_minibatch", MINIBATCH))
    epochs = int(cfg.get("ppo_epochs", PPO_EPOCHS))
    clip = float(cfg.get("ppo_clip", CLIP))
    ent_coef = float(cfg.get("ppo_entropy", ENTROPY_COEF))
    target_kl = float(cfg.get("ppo_target_kl", TARGET_KL))
    grad_clip = float(cfg.get("gradient_clip", GRAD_CLIP))
    c_v = float(cfg.get("value_loss_coef", VALUE_COEF))
    params = [p for p in ag["ac"].parameters() if p.requires_grad]
    last = {}
    sum_stats = {}
    n_updates_mb = 0
    if v in ("A", "B"):
        boot = _bootstrap_values_single(ag, rows, device)
        adv_np, td_np = _gae_single(rows, R, VAL, boot)
        if not (np.isfinite(R).all() and np.isfinite(VAL).all() and np.isfinite(adv_np).all()):
            raise FloatingPointError("nonfinite PPO rollout/GAE")
        returns_np = adv_np + VAL
        adv_t = _std_clamp(adv_np, device)
        returns_t = torch.as_tensor(returns_np, dtype=torch.float32, device=device)
        # extra buffers for A/B
        if v == "A":
            PV = np.stack([r["pair_valid"] for r in rows]).astype(np.float32)  # [n,90]
            PW = np.stack([r["pair_weight"] for r in rows]).astype(np.float32)
            PV_t = torch.as_tensor(PV, device=device)
            PW_t = torch.as_tensor(PW, device=device)
            pair_counts_buf = PV.sum(axis=1)
            mean_pairs_buf = float(pair_counts_buf.mean())
            mean_pairs_nonzero = float(pair_counts_buf[pair_counts_buf > 0].mean()) if np.any(pair_counts_buf > 0) else 0.0
            last_base = {"valid_pair_count": mean_pairs_buf, "valid_pair_count_nonzero_mean": mean_pairs_nonzero,
                         "global_step_rows_with_pair_rate": float(np.mean(pair_counts_buf > 0))}
        else:
            PRIOR = np.stack([r["prior_logits"] for r in rows]).astype(np.float32)
            PRIOR_t = torch.as_tensor(PRIOR, device=device)
            with torch.no_grad():
                res_all, _ = ag["ac"](S)
                fused_all = res_all + PRIOR_t
                p_fused_all = masked_softmax(fused_all, M)
                p_prior_all = masked_softmax(PRIOR_t, M)
                log_f = torch.log(p_fused_all.clamp_min(1e-12))
                log_p = torch.log(p_prior_all.clamp_min(1e-12))
                prior_ent_all = -(p_prior_all * torch.log(p_prior_all.clamp_min(1e-12))).sum(1)
                fused_ent_all = -(p_fused_all * torch.log(p_fused_all.clamp_min(1e-12))).sum(1)
                kl_fp_all = (p_fused_all * (log_f - log_p)).sum(1)
                kl_pf_all = (p_prior_all * (log_p - log_f)).sum(1)
                feas_res_all = res_all.masked_fill(M < 0.5, float("nan"))
                res_mean_all = torch.nanmean(feas_res_all, dim=1)
                res_std_all = torch.nanmean((feas_res_all - res_mean_all[:, None]) ** 2, dim=1).clamp_min(0).sqrt()
                res_centered_all = (feas_res_all - res_mean_all[:, None])
                res_centered_norm_all = torch.sqrt(torch.nansum(res_centered_all.pow(2), dim=1))
                res_norm_all = torch.sqrt(torch.nansum(res_all.pow(2), dim=1))
                prior_masked = PRIOR_t.masked_fill(M < 0.5, float("nan"))
                prior_range_all = (prior_masked.nan_to_num(nan=-1e18).max(1).values -
                                   prior_masked.nan_to_num(nan=1e18).min(1).values)
                last_base = {
                    "prior_policy_entropy": float(prior_ent_all.mean()),
                    "fused_policy_entropy": float(fused_ent_all.mean()),
                    "residual_logit_mean": float(res_mean_all.mean()),
                    "residual_logit_std": float(res_std_all.mean()),
                    "residual_logit_norm": float(res_norm_all.mean()),
                    "centered_residual_logit_norm": float(res_centered_norm_all.mean()),
                    "prior_logit_range": float(prior_range_all.mean()),
                    "kl_fused_prior": float(kl_fp_all.mean()),
                    "kl_prior_fused": float(kl_pf_all.mean()),
                }
        # minibatch loops
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            kls = []
            for i in range(0, n, mb):
                idx = perm[i:i + mb]
                logits_res, val_pred = ag["ac"](S[idx])
                if v == "B":
                    fused = logits_res + PRIOR_t[idx]
                    p = masked_softmax(fused, M[idx])
                else:
                    p = masked_softmax(logits_res, M[idx])
                logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
                ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t[idx]
                ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
                loss_pi = -torch.min(surr1, surr2).mean() - ent_coef * ent
                loss_v = F.mse_loss(val_pred, returns_t[idx])
                aux = torch.zeros((), dtype=torch.float32, device=device)
                aux_grad_norm = 0.0; pi_grad_norm = 0.0; row_loss_mean = 0.0; w_loss_mean = 0.0
                if v == "A":
                    pv = PV_t[idx] > 0.5
                    pw = PW_t[idx]
                    diff = logits_res[:, PAIR_J] - logits_res[:, PAIR_I]
                    terms = torch.where(pv, pw * F.softplus(diff), torch.zeros_like(diff))
                    cnt = pv.sum(dim=1)
                    row_loss = torch.where(cnt > 0, terms.sum(dim=1) / cnt.clamp(min=1).float(),
                                           torch.zeros_like(cnt, dtype=torch.float32))
                    l_phy = row_loss.mean()
                    aux = ETA_PHY * l_phy
                    row_loss_mean = float(l_phy.detach())
                    w_loss_mean = float(aux.detach())
                    if bool(pv.any()):
                        aux_grad_norm = _grad_norm_params(aux, params)
                    pi_grad_norm = _grad_norm_params(loss_pi, params)
                loss = loss_pi + c_v * loss_v + aux
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite PPO loss")
                ag["opt"].zero_grad()
                loss.backward()
                gn = base.grad_norm(ag["ac"].parameters())
                if not np.isfinite(gn):
                    ag["opt"].zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), grad_clip)
                ag["opt"].step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean()
                    clip_frac = ((ratio - 1).abs() > clip).float().mean()
                kls.append(float(kl))
                last = {"loss_pi": float(loss_pi.detach()), "loss_v": float(loss_v.detach()),
                        "grad_pi": float(gn), "approx_kl": float(kl), "clip_frac": float(clip_frac),
                        "policy_entropy": float(ent.detach())}
                if v == "A":
                    last.update({"physical_ranking_loss": row_loss_mean,
                                 "weighted_physical_loss": w_loss_mean,
                                 "auxiliary_gradient_norm": aux_grad_norm,
                                 "policy_gradient_norm": pi_grad_norm,
                                 "physical_pair_count_minibatch_mean": float(cnt.float().mean().item())})
                n_updates_mb += 1
                for k, val in last.items():
                    if isinstance(val, (int, float)):
                        sum_stats[k] = sum_stats.get(k, 0.0) + float(val)
            if float(np.mean(kls)) > 1.5 * target_kl:
                last["ppo_epochs_done"] = epoch + 1
                break
            last["ppo_epochs_done"] = epoch + 1
        # extra aggregate diagnostics
        last.update({"critic_explained_variance": _explained_variance(VAL, returns_np),
                     "critic_value_mae": float(np.mean(np.abs(VAL - returns_np))),
                     "returns_mean": float(np.mean(returns_np)), "values_mean": float(np.mean(VAL)),
                     "advantage_mean_raw": float(np.mean(adv_np)),
                     "advantage_std_raw": float(np.std(adv_np))})
        if v == "B":
            last.update(last_base)
        if v == "A":
            last.update(last_base)
    else:
        # Variant C: dual-critic GAE and combined advantage
        RS = np.asarray([r["r_s"] for r in rows], np.float64)
        RL = np.asarray([r["r_l"] for r in rows], np.float64)
        VS = np.asarray([r["val_s"] for r in rows], np.float64)
        VL = np.asarray([r["val_l"] for r in rows], np.float64)
        VT = ALPHA * VS + BETA * VL
        boot_s, boot_l = _bootstrap_values_dual(ag, rows, device)
        AS, AL, AO = _gae_dual(rows, RS, RL, R, VS, VL, boot_s, boot_l)
        if not (np.isfinite(AS).all() and np.isfinite(AL).all() and np.isfinite(AO).all()):
            raise FloatingPointError("nonfinite dual GAE")
        ret_s = AS + VS; ret_l = AL + VL
        ret_orig = AO + VT
        ret_comb = ALPHA * ret_s + BETA * ret_l
        a_comb = ALPHA * AS + BETA * AL
        adv_t = _std_clamp(a_comb, device)
        ret_s_t = torch.as_tensor(ret_s, dtype=torch.float32, device=device)
        ret_l_t = torch.as_tensor(ret_l, dtype=torch.float32, device=device)
        reward_decomp_err = float(np.max(np.abs(R - (ALPHA * RS + BETA * RL))))
        gae_ident_err = float(np.max(np.abs(AO - a_comb)))
        ret_ident_err = float(np.max(np.abs(ret_orig - ret_comb)))
        last_base = {
            "reward_decomposition_error": reward_decomp_err,
            "gae_identity_error": gae_ident_err,
            "return_identity_error": ret_ident_err,
            "v_s_mean": float(np.mean(VS)), "v_l_mean": float(np.mean(VL)),
            "v_total_mean": float(np.mean(VT)),
            "success_advantage_mean": float(np.mean(AS)), "success_advantage_std": float(np.std(AS)),
            "latency_advantage_mean": float(np.mean(AL)), "latency_advantage_std": float(np.std(AL)),
            "combined_advantage_mean": float(np.mean(a_comb)), "combined_advantage_std": float(np.std(a_comb)),
            "combined_advantage_norm_mean": float(adv_t.mean().detach()),
            "combined_advantage_norm_std": float(adv_t.std(unbiased=False).detach()),
            "success_explained_variance": _explained_variance(VS, ret_s),
            "latency_explained_variance": _explained_variance(VL, ret_l),
            "combined_explained_variance": _explained_variance(VT, ret_comb),
            "success_return_mae": float(np.mean(np.abs(VS - ret_s))),
            "latency_return_mae": float(np.mean(np.abs(VL - ret_l))),
            "combined_return_mae": float(np.mean(np.abs(VT - ret_comb))),
            "success_return_rmse": float(np.sqrt(np.mean((VS - ret_s) ** 2))),
            "latency_return_rmse": float(np.sqrt(np.mean((VL - ret_l) ** 2))),
            "combined_return_rmse": float(np.sqrt(np.mean((VT - ret_comb) ** 2))),
        }
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            kls = []
            for i in range(0, n, mb):
                idx = perm[i:i + mb]
                logits, vs, vl = ag["ac"](S[idx])
                p = masked_softmax(logits, M[idx])
                logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
                ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t[idx]
                ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
                loss_pi = -torch.min(surr1, surr2).mean() - ent_coef * ent
                loss_vs = F.mse_loss(vs, ret_s_t[idx])
                loss_vl = F.mse_loss(vl, ret_l_t[idx])
                loss_v = 0.5 * (loss_vs + loss_vl)
                loss = loss_pi + c_v * loss_v
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite dual PPO loss")
                ag["opt"].zero_grad()
                loss.backward()
                gn = base.grad_norm(ag["ac"].parameters())
                if not np.isfinite(gn):
                    ag["opt"].zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), grad_clip)
                ag["opt"].step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean()
                    clip_frac = ((ratio - 1).abs() > clip).float().mean()
                kls.append(float(kl))
                last = {"loss_pi": float(loss_pi.detach()),
                        "loss_vs": float(loss_vs.detach()), "loss_vl": float(loss_vl.detach()),
                        "loss_v": float(loss_v.detach()), "loss_v_contribution": float((c_v * loss_v).detach()),
                        "grad_pi": float(gn), "approx_kl": float(kl), "clip_frac": float(clip_frac),
                        "policy_entropy": float(ent.detach())}
                n_updates_mb += 1
                for k, val in last.items():
                    if isinstance(val, (int, float)):
                        sum_stats[k] = sum_stats.get(k, 0.0) + float(val)
            if float(np.mean(kls)) > 1.5 * target_kl:
                last["ppo_epochs_done"] = epoch + 1
                break
            last["ppo_epochs_done"] = epoch + 1
        last.update(last_base)
    # average minibatch metrics
    if n_updates_mb > 0:
        for k, tot in sum_stats.items():
            last["mb_mean_" + k] = tot / n_updates_mb
    if v == "C":
        last["success_value_loss"] = last.get("mb_mean_loss_vs", last.get("loss_vs"))
        last["latency_value_loss"] = last.get("mb_mean_loss_vl", last.get("loss_vl"))
        last["combined_value_loss"] = last.get("mb_mean_loss_v", last.get("loss_v"))
    last["update_rows"] = n
    buf.clear()
    return last


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------
def save_checkpoint(path, variant, ag, cfg, ep, global_step, updates, rng_state, ppo_buf, hist_sr,
                    state_meta, pred_sha, q_meta):
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    ck = {
        "improvement": True, "variant": VARIANT_MAP[v],
        "variant_key": v, "experiment": VARIANT_MAP[v], "config_name": VARIANT_MAP[v],
        "algorithm": "ppo", "episode": int(ep), "global_step": int(global_step),
        "updates": int(updates), "critic_updates": int(ag.get("critic_updates", 0)),
        "state_dim": int(STATE_DIM), "action_dim": int(N_ACT), "state_mode": "pred",
        "reward_family": "K10", "k10_config": "K10-A", "alpha": ALPHA, "beta": BETA,
        "lambda_hist": 0.0, "d_ref_ms": D_REF, "gamma": GAMMA,
        "config": cfg, "policy": {"ac": ag["ac"].state_dict()},
        "optimizers": {k: v_.state_dict() for k, v_ in ag.items() if k.startswith("opt")},
        "rng_state": rng_state, "ppo_buf": ppo_buf.state_dict(),
        "hist_sr": list(hist_sr), "predictor_sha": dict(pred_sha), "q_meta": q_meta,
        "state_meta": state_meta,
        "method_metadata": {
            "A": {"eta_phy": ETA_PHY, "latency_tie_tol_ms": LAT_TOL, "energy_tie_tol_j": EN_TOL},
            "B": {"beta_prior": BETA_PRIOR, "prior": "RAGA-SR additive U=0.1*Q_SR+0.9*(1-d/400)",
                  "zero_residual_init": True},
            "C": {"dual_critic": True, "reward_decomposition": "r_S=1{terminal success}; r_L=r_latency/0.9+1{terminal and T>0}",
                  "gae_lambda": GAE_LAMBDA, "value_loss": "0.5*(MSE_VS+MSE_VL), total coef 0.5"},
        }[v],
    }
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(ck, tmp)
    os.replace(tmp, path)


def load_checkpoint_for_resume(path, variant, ag, device):
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not ck.get("improvement") or ck.get("variant_key") != v:
        raise SystemExit(f"resume requires same improvement variant {v}; got {ck.get('variant_key')}")
    if ck.get("algorithm") != "ppo" or int(ck.get("state_dim", -1)) != STATE_DIM:
        raise SystemExit("resume checkpoint algorithm/state_dim mismatch")
    if ck.get("state_mode") != "pred":
        raise SystemExit("resume state_mode mismatch")
    ag["ac"].load_state_dict(ck["policy"]["ac"])
    for k, sd in ck.get("optimizers", {}).items():
        if k in ag:
            ag[k].load_state_dict(sd)
    return ck


def load_policy_for_eval(path, variant, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    v = variant if variant in ("A", "B", "C") else VARIANT_REV[variant]
    if not ck.get("improvement") or ck.get("variant_key") != v:
        raise ValueError(f"checkpoint variant mismatch: expected {v}, got {ck.get('variant_key')}")
    if ck.get("algorithm") != "ppo" or int(ck.get("state_dim", -1)) != STATE_DIM:
        raise ValueError("checkpoint algorithm/state_dim mismatch")
    if ck.get("state_mode") != "pred":
        raise ValueError("checkpoint state_mode != pred")
    ag = make_agent(v, device, ck.get("config"))
    ag["ac"].load_state_dict(ck["policy"]["ac"])
    ag["ac"].eval()
    for p in ag["ac"].parameters():
        p.requires_grad_(False)
    return ck, ag


# ---------------------------------------------------------------------------
# Evaluation metrics helpers (match original formal closed-loop formulas)
# ---------------------------------------------------------------------------
def compute_metrics(rows):
    """Use original unified metrics implementation (per-task L_i=D_i/T_i)."""
    return coc.compute_extended_metrics(rows)


def add_extra_diag_defaults():
    return {
        "n_decision_steps": 0,
        "same_expert_comparable_steps": 0,
        "same_expert_min_hit_count": 0,
        "same_expert_regret_sum_ms": 0.0,
        "same_expert_regret_max_ms": 0.0,
        "dominance_violation_count": 0,
        "dominated_feasible_actions_total": 0,
        "dominated_probability_mass_sum": 0.0,
        "dominated_probability_mass_steps": 0,
        "dominated_extra_latency_sum_ms": 0.0,
        "dominated_extra_energy_sum_j": 0.0,
        "valid_pair_count_sum": 0,
        "valid_pair_count_steps": 0,
        "selected_mec_counts": {},
        "selected_expert_counts": {},
    }
