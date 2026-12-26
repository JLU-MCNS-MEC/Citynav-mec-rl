#!/usr/bin/env python3
"""PPO update implementations for K11-A-PPO-D.

Three real training updates:
  1. ppo_update_netdepth: unchanged Original K11-A PPO update (standard PPO-Clip,
     GAE lambda=0.99, global advantage normalization/clamp, Adam, grad clip 1.0)
     with per-minibatch/update logging.
  2. ppo_update_d1: Original PPO + real asymmetric success-protective gradient
     projection. Reward/advantage decomposition M1 reuses the exact audited
     gd_core.SuccessValueProxy (causal cross-fitted task-fold ridge) and
     gd_core.DiagPpoBuffer metadata; joint normalization/clamp and joint
     PPO-Clip branch are preserved. Projection is ACTUALLY applied to the
     parameters via the optimizer (not shadow/offline only).
  3. ppo_update_d3: Original PPO + differential actor-only GAE
     (lambda_S=1.00, lambda_L=0.99) on M1 sub-advantages; critic target/returns
     remain original total-reward GAE lambda=0.99; joint advantage normalized
     with original denominator/clamp rules. With lambda_S=lambda_L=0.99 the
     update is numerically identical to original PPO (audited).
"""
from __future__ import annotations

import copy
import csv
import gzip
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train17c as base
from nets17 import masked_softmax
import gd_core as gdc

ALPHA = 0.1
BETA = 0.9
DEFAULT_ZERO_THR = 1e-8
ZERO_THRESHOLDS = [1e-12, 1e-10, 1e-8, 1e-6]
EPS_PROJ = 1e-12
CLIP = 0.2


def _flat_grad_of(obj, params, retain_graph=True):
    grads = torch.autograd.grad(obj, params, retain_graph=retain_graph, allow_unused=True, create_graph=False)
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(g.detach().reshape(-1).to(torch.float32))
    return torch.cat(parts)


def _assign_grads_from_flat(params, flat):
    off = 0
    for p in params:
        n = p.numel()
        g = flat[off:off + n].reshape(p.shape)
        if p.grad is None:
            p.grad = g.detach().clone()
        else:
            p.grad.copy_(g)
        off += n


def _flatten_params(params):
    return torch.cat([p.detach().reshape(-1).to(torch.float32) for p in params])


def _cos(a, b):
    na = float(torch.linalg.vector_norm(a))
    nb = float(torch.linalg.vector_norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None, na, nb
    return float(torch.dot(a, b) / (na * nb)), na, nb


def _fnum(x):
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _clone_sd(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: _clone_sd(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone_sd(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone_sd(v) for v in x)
    return copy.deepcopy(x)


class PpoLogger:
    """Writes per-update JSON (update+minibatches) and optional per-transition gz."""

    def __init__(self, log_dir, value_proxy=None, write_transitions=False):
        self.log_dir = Path(log_dir)
        (self.log_dir / "updates").mkdir(parents=True, exist_ok=True)
        self.value_proxy = value_proxy
        self.write_transitions = bool(write_transitions)
        if self.write_transitions:
            (self.log_dir / "transitions").mkdir(parents=True, exist_ok=True)
        self.update_files = []

    def write_update(self, update_info, mb_records, trans_rows=None):
        uid = int(update_info["update_id"])
        p = self.log_dir / "updates" / f"update_{uid:04d}.json"
        tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
        tmp.write_text(__import__("json").dumps({"update": update_info, "minibatches": mb_records,
                                                 "layers": []}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        if self.write_transitions and trans_rows:
            tp = self.log_dir / "transitions" / f"update_{uid:04d}_transitions.csv.gz"
            tmp_tp = tp.with_suffix(".gz.tmp")
            with gzip.open(tmp_tp, "wt", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(trans_rows[0].keys()))
                w.writeheader()
                w.writerows(trans_rows)
            os.replace(tmp_tp, tp)
        self.update_files.append(str(p))

    def truncate_after_update(self, max_update_id):
        removed = []
        if (self.log_dir / "updates").exists():
            for p in sorted((self.log_dir / "updates").glob("update_*.json")):
                try:
                    uid = int(p.stem.split("_")[1])
                except Exception:
                    continue
                if uid > max_update_id:
                    p.unlink(); removed.append(str(p))
                    tp = self.log_dir / "transitions" / f"update_{uid:04d}_transitions.csv.gz"
                    if tp.exists():
                        tp.unlink(); removed.append(str(tp))
        if (self.log_dir / "transitions").exists():
            for tp in sorted((self.log_dir / "transitions").glob("update_*_transitions.csv.gz")):
                try:
                    uid = int(tp.name.split("_")[1])
                except Exception:
                    continue
                if uid > max_update_id and str(tp) not in removed:
                    tp.unlink(); removed.append(str(tp))
        return removed

    def load_existing(self):
        ups = []
        upd_dir = self.log_dir / "updates"
        if not upd_dir.exists():
            return ups
        import json
        for p in sorted(upd_dir.glob("update_*.json")):
            try:
                ups.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
        return ups


def _chunks_of(rows):
    chunks, start = [], 0
    n = len(rows)
    for i in range(1, n + 1):
        if i == n or rows[i - 1][4] or rows[i - 1][5]:
            chunks.append((start, i))
            start = i
    return chunks


def _gae_total(rows, ag, device, gamma, gae_lambda, chunks):
    n = len(rows)
    R = np.asarray([r[3] for r in rows], np.float32)
    TERM = np.asarray([1.0 if r[4] else 0.0 for r in rows], np.float32)
    VAL = np.asarray([r[7] for r in rows], np.float32)
    adv = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        last_gae = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            if TERM[t] > 0.5:
                v_next = 0.0
            elif t == a1 - 1:
                s2 = torch.as_tensor(rows[t][8][None], dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, vn = ag["ac"](s2)
                v_next = float(vn[0])
            else:
                v_next = float(VAL[t + 1])
            delta = R[t] + gamma * (1.0 - TERM[t]) * v_next - float(VAL[t])
            last_gae = delta + gamma * gae_lambda * (1.0 - TERM[t]) * last_gae
            adv[t] = last_gae
    if not (np.isfinite(R).all() and np.isfinite(VAL).all() and np.isfinite(adv).all()):
        raise FloatingPointError("nonfinite PPO rollout")
    if not np.isfinite(adv + VAL).all():
        raise FloatingPointError("nonfinite PPO return")
    return R, TERM, np.asarray([r[7] for r in rows], np.float32), adv


def _normalize_joint(adv_raw_np, device):
    adv_raw_t = torch.as_tensor(adv_raw_np, dtype=torch.float32, device=device)
    mean = float(adv_raw_t.mean())
    std = float(adv_raw_t.std(unbiased=False))
    denom = adv_raw_t.std(unbiased=False) + 1e-8
    pre = (adv_raw_t - adv_raw_t.mean()) / denom
    used = torch.clamp(pre, -10.0, 10.0)
    if not torch.isfinite(used).all():
        raise FloatingPointError("nonfinite normalized advantage")
    clamp_scale = torch.where(pre.abs() > 10.0, 10.0 / pre.abs().clamp(min=1e-12), torch.ones_like(pre))
    clamp_frac = float((pre.abs() > 10.0).float().mean())
    return {"adv_raw_t": adv_raw_t, "mean": mean, "std": std, "denom": float(denom),
            "pre": pre, "used": used, "clamp_scale": clamp_scale, "clamp_frac": clamp_frac}


def _value_proxy_terms(logger, S, M, A, LOGP, VAL, TERM, TRUNC, R_S, R_L, chunks, S2, task_idx, n):
    """M1 causal cross-fitted success-value proxy + exact residual allocation.

    Returns vS_row, vL_row, vS_boot, vL_boot, vp_info, plus next-total bootstrap value
    array (for incomplete chunk tails) computed exactly as GD core.
    """
    vp = getattr(logger, "value_proxy", None)
    use_proxy = vp is not None and np.all(task_idx >= 0)
    if not use_proxy:
        vS_row = np.zeros(n, np.float32)
        vp_info = {"method": "fallback_zero_no_meta", "n": n, "fallback_rows": n,
                   "n_folds_fitted": 0, "clipped_rows": 0, "fallback_folds": [], "ridge_lambda": 10.0}
        vS_next_total = np.zeros(n, np.float32)
    else:
        coefs, vp_info = vp.build_coefs()
        S_np = S.detach().cpu().numpy() if torch.is_tensor(S) else S
        vS_row, pinfo = vp.predict_with_coefs(S_np, task_idx, coefs)
        vp_info.update(pinfo)
        vS_next_total = np.zeros(n, np.float32)
        s2_idx, s2_tasks = [], []
        for a0, a1 in chunks:
            t = a1 - 1
            if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
                s2_idx.append(t); s2_tasks.append(task_idx[t])
        if s2_idx:
            preds, _ = vp.predict_with_coefs(S2[s2_idx], np.asarray(s2_tasks, np.int64), coefs)
            for k, t in enumerate(s2_idx):
                vS_next_total[t] = float(preds[k])
    vL_row = ((VAL.astype(np.float64) - ALPHA * vS_row.astype(np.float64)) / BETA).astype(np.float32)
    return vS_row, vL_row, vS_next_total, vp_info


def _vnext_total_from_ac(ag, rows, chunks, device):
    n = len(rows)
    TERM = np.asarray([1.0 if r[4] else 0.0 for r in rows], np.float32)
    VAL = np.asarray([r[7] for r in rows], np.float32)
    vn = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        for t in range(a1 - 1, a0 - 1, -1):
            if TERM[t] > 0.5:
                vn[t] = 0.0
            elif t == a1 - 1:
                s2f = torch.as_tensor(rows[t][8][None], dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, v_next = ag["ac"](s2f)
                vn[t] = float(v_next[0])
            else:
                vn[t] = float(VAL[t + 1])
    return vn


def _gae_with_sub(R_vec, VAL_sub, vsub_row, vsub_boot, TERM, chunks, gamma, lam):
    n = len(R_vec)
    adv = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        last_gae = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            if TERM[t] > 0.5:
                vn = 0.0
            elif t == a1 - 1:
                vn = float(vsub_boot[t])
            else:
                vn = float(vsub_row[t + 1])
            delta = float(R_vec[t]) + gamma * (1.0 - TERM[t]) * vn - float(VAL_sub[t])
            last_gae = delta + gamma * lam * (1.0 - TERM[t]) * last_gae
            adv[t] = last_gae
    return adv


def _sub_normalized(raw_np, joint_stats, device):
    rt = torch.as_tensor(raw_np, dtype=torch.float32, device=device)
    centered = (rt - rt.mean()) / joint_stats["denom"]
    return centered * joint_stats["clamp_scale"]


def _common_forward(ac, S, M, A, LOGP, adv, idx, clip, ent_coef):
    logits, val = ac(S[idx])
    p = masked_softmax(logits, M[idx])
    logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
    ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
    ratio_clip = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    surr1 = ratio * adv[idx]
    surr2 = ratio_clip * adv[idx]
    surr_min = torch.min(surr1, surr2)
    ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
    loss_pi = -surr_min.mean() - ent_coef * ent
    return logits, val, p, logp, ratio, ratio_clip, surr1, surr2, surr_min, ent, loss_pi


def _kl_stats(ratio, adv, clip, surr1, surr2):
    with torch.no_grad():
        kl = ((ratio - 1) - torch.log(ratio)).mean()
        clip_frac = ((ratio - 1).abs() > clip).float().mean()
        branch = (surr1 <= surr2)
        active_clipped_frac = (~branch).float().mean()
        return {"approx_kl": float(kl), "clip_fraction": float(clip_frac),
                "active_clipped_branch_fraction": float(active_clipped_frac),
                "ratio_mean": float(ratio.mean()), "ratio_std": float(ratio.std(unbiased=False)),
                "advantage_mean_mb": float(adv.mean()),
                "advantage_std_mb": float(adv.std(unbiased=False)) if adv.numel() > 1 else 0.0,
                "advantage_absmax_mb": float(adv.abs().max())}


# ============================================================================
# 1) PPO-NetDepth-FixedLR: exact original update semantics + logging
# ============================================================================
def ppo_update_netdepth(ag, buf, device, cfg, gamma, gae_lambda, logger, update_ctx):
    rows = buf.rows
    n = len(rows)
    if n == 0:
        return {}
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    chunks = _chunks_of(rows)
    R, TERM, VAL, adv_raw = _gae_total(rows, ag, device, gamma, gae_lambda, chunks)
    adv_raw_np = np.asarray(adv_raw, np.float32)
    # original: adv_t = (adv - mean)/(std(unbiased=False)+1e-8); clamp
    adv_raw_t = torch.as_tensor(adv_raw_np, dtype=torch.float32, device=device)
    adv_t = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
    adv_t = torch.clamp(adv_t, -10.0, 10.0)
    if not torch.isfinite(adv_t).all():
        raise FloatingPointError("nonfinite normalized advantage")
    returns = torch.as_tensor(adv_raw + VAL, dtype=torch.float32, device=device)
    clip = float(cfg.get("ppo_clip", 0.2))
    ent_coef = float(cfg.get("ppo_entropy", 0.001))
    mb_size = int(cfg.get("ppo_minibatch", 128))
    n_epochs = int(cfg.get("ppo_epochs", 4))
    target_kl = float(cfg.get("ppo_target_kl", 0.02))

    mb_records = []
    n_mb_total = 0
    early_stopped = False
    ppo_epochs_done = 0
    last = {}
    for epoch in range(n_epochs):
        perm = torch.randperm(n, device=device)
        kls, losses = [], []
        for i in range(0, n, mb_size):
            idx = perm[i:i + mb_size]
            n_mb_total += 1
            mb_local = i // mb_size
            logits, val, p, logp, ratio, ratio_clip, surr1, surr2, surr_min, ent, loss_pi = _common_forward(
                ag["ac"], S, M, A, LOGP, adv_t, idx, clip, ent_coef)
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss or gradient")
            ks = _kl_stats(ratio, adv_t[idx], clip, surr1, surr2)
            with torch.no_grad():
                ent_val = float(ent.detach())
                loss_pi_val = float(loss_pi.detach())
                loss_v_val = float(loss_v.detach())
                explained_var = float(1.0 - torch.var(returns[idx] - val.detach(), unbiased=False) /
                                      (torch.var(returns[idx], unbiased=False) + 1e-12))
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            skipped = False
            if not np.isfinite(gn):
                ag["opt"].zero_grad()
                skipped = True
            else:
                clip_triggered = bool(float(gn) > 1.0)
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                ag["opt"].step()
            kl_val = float(ks["approx_kl"])
            clip_val = float(ks["clip_fraction"])
            kls.append(kl_val); losses.append(float(loss.detach()))
            last = {"loss_pi": loss_pi_val, "loss_v": loss_v_val, "grad_pi": float(gn),
                    "approx_kl": kl_val, "clip_frac": clip_val, "policy_entropy": ent_val,
                    "ppo_epochs_done": epoch + 1}
            rec = {"update_id": int(update_ctx.get("update_id", -1)),
                   "rollout_id": int(update_ctx.get("rollout_id", -1)),
                   "update_count": int(update_ctx.get("update_id", -1)),
                   "global_env_step": int(update_ctx.get("global_env_step", -1)),
                   "episode_start": int(update_ctx.get("episode_start", -1)),
                   "episode_end": int(update_ctx.get("episode_end", -1)),
                   "ppo_epoch": int(epoch + 1), "minibatch_in_epoch": int(mb_local),
                   "minibatch_id": int(n_mb_total), "minibatch_count": int(n_mb_total),
                   "minibatch_size": int(idx.numel()),
                   "policy_loss": loss_pi_val, "value_loss": loss_v_val,
                   "entropy": ent_val, "gradient_norm": float(gn),
                   "gradient_clip_triggered": bool(clip_triggered) if not skipped else False,
                   "update_skipped_nonfinite_grad": bool(skipped),
                   "learning_rate": lr_now,
                   "explained_variance_mb": explained_var,
                   **ks}
            mb_records.append(rec)
        ppo_epochs_done = epoch + 1
        if float(np.mean(kls)) > 1.5 * target_kl:
            early_stopped = True
            last["ppo_epochs_done"] = ppo_epochs_done
            break
        last["ppo_epochs_done"] = ppo_epochs_done
    buf.clear()

    def _m(k):
        v = [r[k] for r in mb_records if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
        return float(np.mean(v)) if v else None

    update_info = {
        "update_id": int(update_ctx.get("update_id", -1)),
        "rollout_id": int(update_ctx.get("rollout_id", -1)),
        "update_count": int(update_ctx.get("update_id", -1)),
        "global_env_step": int(update_ctx.get("global_env_step", -1)),
        "episode_start": int(update_ctx.get("episode_start", -1)),
        "episode_end": int(update_ctx.get("episode_end", -1)),
        "n_rows": int(n), "minibatch_count": int(n_mb_total),
        "ppo_epochs_done": int(ppo_epochs_done), "early_stopped_target_kl": bool(early_stopped),
        "policy_loss_mean": _m("policy_loss"), "value_loss_mean": _m("value_loss"),
        "entropy_mean": _m("entropy"), "approx_kl_mean": _m("approx_kl"),
        "clip_fraction_mean": _m("clip_fraction"), "gradient_norm_mean": _m("gradient_norm"),
        "policy_loss": _m("policy_loss"), "value_loss": _m("value_loss"),
        "entropy": _m("entropy"), "approx_kl": _m("approx_kl"),
        "clip_fraction": _m("clip_fraction"), "gradient_norm": _m("gradient_norm"),
        "gradient_clip_trigger_ratio": (sum(1 for r in mb_records if r.get("gradient_clip_triggered")) /
                                        len(mb_records)) if mb_records else None,
        "learning_rate": float(ag["opt"].param_groups[0]["lr"]),
        "reward_rollout_mean": float(np.mean(R)),
        "done_flag": bool(update_ctx.get("done_flag", False)),
        "variant": "netdepth_fixedlr",
    }
    if logger is not None:
        logger.write_update(update_info, mb_records)
    return last


# ============================================================================
# 2) PPO-D1: joint-branch two-objective asymmetric success-protective projection
# ============================================================================
def ppo_update_d1(ag, buf, device, cfg, gamma, gae_lambda, logger, update_ctx, projection_enabled=True):
    rows = buf.rows
    n = len(rows)
    if n == 0:
        return {}
    meta = list(getattr(buf, "meta", []))
    if len(meta) != n:
        tmp = gdc.DiagPpoBuffer()
        tmp.load_state_dict(buf.state_dict() if hasattr(buf, "state_dict") else {"rows_raw": buf.rows_raw})
        meta = tmp.meta
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    R_S = np.asarray([float(m.get("r_S_unit", 0.0)) for m in meta], np.float32)
    R_L = np.asarray([float(m.get("r_L_scaled", 0.0)) for m in meta], np.float32)
    task_idx = np.asarray([int(m.get("task_index", -1)) for m in meta], np.int64)
    episode_arr = np.asarray([int(m.get("episode", -1)) for m in meta], np.int64)
    chunks = _chunks_of(rows)
    R, TERM, VAL, adv_total_raw = _gae_total(rows, ag, device, gamma, gae_lambda, chunks)
    TRUNC = np.asarray([1.0 if r[5] else 0.0 for r in rows], np.float32)
    S2 = np.asarray([r[8] for r in rows], np.float32)
    # reward identity check
    err_reward_row = float(np.max(np.abs(R.astype(np.float64) - (ALPHA * R_S.astype(np.float64) + BETA * R_L.astype(np.float64)))))
    if err_reward_row > 1e-6:
        raise ValueError(f"D1 reward decomposition identity failed: {err_reward_row}")
    if not (np.isfinite(R).all() and np.isfinite(VAL).all() and np.isfinite(adv_total_raw).all()):
        raise FloatingPointError("nonfinite PPO rollout D1")
    # M1 value proxy
    vp = getattr(logger, "value_proxy", None)
    vS_row, vL_row, vS_next_total, vp_info = _value_proxy_terms(
        logger, S, M, A, LOGP, VAL, TERM, TRUNC, R_S, R_L, chunks, S2, task_idx, n)
    vnext_tot = _vnext_total_from_ac(ag, rows, chunks, device)
    vS_boot = np.zeros(n, np.float32); vL_boot = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vS_boot[t] = vS_next_total[t]
            vL_boot[t] = float((vnext_tot[t] - ALPHA * vS_next_total[t]) / BETA)
    adv_S_raw = _gae_with_sub(R_S, vS_row, vS_row, vS_boot, TERM, chunks, gamma, gae_lambda)
    adv_L_raw = _gae_with_sub(R_L, vL_row, vL_row, vL_boot, TERM, chunks, gamma, gae_lambda)
    err_val_pointwise = float(np.max(np.abs(VAL.astype(np.float64) - (ALPHA * vS_row.astype(np.float64) + BETA * vL_row.astype(np.float64)))))
    err_adv_raw = float(np.max(np.abs(adv_total_raw.astype(np.float64) - (ALPHA * adv_S_raw.astype(np.float64) + BETA * adv_L_raw.astype(np.float64)))))
    if err_adv_raw > 1e-4:
        raise ValueError(f"D1 raw advantage identity failed: {err_adv_raw}")

    joint = _normalize_joint(adv_total_raw, device)
    adv_t = joint["used"]
    A_S_used = _sub_normalized(adv_S_raw, joint, device)
    A_L_used = _sub_normalized(adv_L_raw, joint, device)
    err_adv_used = float((ALPHA * A_S_used + BETA * A_L_used - adv_t).abs().max())
    if err_adv_used > 1e-4:
        raise FloatingPointError(f"D1 normalized advantage identity failed: {err_adv_used}")
    returns = torch.as_tensor(adv_total_raw + VAL, dtype=torch.float32, device=device)

    params = [p for _, p in ag["ac"].named_parameters()]
    clip = float(cfg.get("ppo_clip", 0.2))
    ent_coef = float(cfg.get("ppo_entropy", 0.001))
    mb_size = int(cfg.get("ppo_minibatch", 128))
    n_epochs = int(cfg.get("ppo_epochs", 4))
    target_kl = float(cfg.get("ppo_target_kl", 0.02))

    mb_records = []
    n_mb_total = 0
    n_triggered = 0; n_applied = 0; n_conflict = 0; n_strong = 0; n_valid = 0
    max_grad_id_err = 0.0; max_grad_id_rel = 0.0; max_applied_recon_err = 0.0
    early_stopped = False; ppo_epochs_done = 0; last = {}
    for epoch in range(n_epochs):
        perm = torch.randperm(n, device=device)
        kls, losses = [], []
        for i in range(0, n, mb_size):
            idx = perm[i:i + mb_size]
            n_mb_total += 1; mb_local = i // mb_size
            logits, val, p, logp, ratio, ratio_clip, surr1, surr2, surr_min, ent, loss_pi = _common_forward(
                ag["ac"], S, M, A, LOGP, adv_t, idx, clip, ent_coef)
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss or gradient (D1)")
            ks = _kl_stats(ratio, adv_t[idx], clip, surr1, surr2)
            branch = (surr1 <= surr2).detach()
            surr_S = torch.where(branch, ratio * A_S_used[idx], ratio_clip * A_S_used[idx])
            surr_L = torch.where(branch, ratio * A_L_used[idx], ratio_clip * A_L_used[idx])
            J_pol = surr_min.mean(); J_S = surr_S.mean(); J_L = surr_L.mean()
            scalar_err = abs((ALPHA * float(J_S.detach()) + BETA * float(J_L.detach())) - float(J_pol.detach()))
            g_pol = _flat_grad_of(J_pol, params, retain_graph=True)
            g_S = _flat_grad_of(J_S, params, retain_graph=True)
            g_L = _flat_grad_of(J_L, params, retain_graph=True)
            g_ent_raw = _flat_grad_of(ent, params, retain_graph=True)
            g_ent = g_ent_raw * ent_coef
            g_val = _flat_grad_of(-0.5 * loss_v, params, retain_graph=True)
            g_subs = ALPHA * g_S + BETA * g_L
            err_g = float(torch.linalg.vector_norm(g_pol - g_subs))
            gn_pol = float(torch.linalg.vector_norm(g_pol))
            rel_g = err_g / (gn_pol + 1e-12)
            max_grad_id_err = max(max_grad_id_err, err_g)
            max_grad_id_rel = max(max_grad_id_rel, rel_g)
            finite_sub = bool(torch.isfinite(g_S).all() and torch.isfinite(g_L).all() and
                              torch.isfinite(g_pol).all() and torch.isfinite(g_ent).all() and
                              torch.isfinite(g_val).all())
            dot_SL = float(torch.dot(g_S, g_L))
            cos_SL, normS, normL = _cos(g_S, g_L)
            angle_SL = math.acos(max(-1.0, min(1.0, cos_SL))) if cos_SL is not None else None
            weighted_normS = ALPHA * normS; weighted_normL = BETA * normL
            norm_joint = float(torch.linalg.vector_norm(g_subs))
            cancellation = norm_joint / (weighted_normS + weighted_normL) if (weighted_normS + weighted_normL) > 0 else None
            R_grad = weighted_normL / weighted_normS if weighted_normS > 0 else None
            R_grad_unw = normL / normS if normS > 0 else None
            zeroS = bool(normS <= DEFAULT_ZERO_THR); zeroL = bool(normL <= DEFAULT_ZERO_THR)
            valid = bool(finite_sub and not zeroS and not zeroL and cos_SL is not None)
            conflict = bool(valid and cos_SL < 0.0)
            strong_conflict = bool(conflict and cos_SL < -0.5)
            weak_conflict = bool(conflict and not strong_conflict)
            aligned = bool(valid and cos_SL >= 0.0)
            n_valid += int(valid); n_conflict += int(conflict); n_strong += int(strong_conflict)
            if not finite_sub:
                projection_triggered = False; projection_reason = "nonfinite_subgradient"
            elif dot_SL >= 0.0:
                projection_triggered = False; projection_reason = "dot_nonnegative"
            elif zeroS:
                projection_triggered = False; projection_reason = "success_grad_near_zero"
            elif zeroL:
                projection_triggered = False; projection_reason = "latency_grad_near_zero"
            elif not (normS > DEFAULT_ZERO_THR and dot_SL < 0.0):
                projection_triggered = False; projection_reason = "below_zero_threshold_or_dot_nonnegative"
            else:
                projection_triggered = True; projection_reason = "conflict_dot_negative"
            if projection_triggered:
                n_triggered += 1
                coeff = dot_SL / (float(torch.dot(g_S, g_S)) + EPS_PROJ)
                g_L_proj = g_L - coeff * g_S
                g_proj_policy = ALPHA * g_S + BETA * g_L_proj
                proj_change_norm = float(torch.linalg.vector_norm(g_proj_policy - g_subs))
                proj_change_ratio = proj_change_norm / (norm_joint + 1e-12)
                proj_norm = float(torch.linalg.vector_norm(g_proj_policy))
                cos_SL_after, _, _ = _cos(g_S, g_L_proj)
                cos_S_joint_before = _cos(g_S, g_subs)[0] if norm_joint > 0 else None
                cos_L_joint_before = _cos(g_L, g_subs)[0] if norm_joint > 0 else None
                cos_S_joint_after = _cos(g_S, g_proj_policy)[0] if proj_norm > 0 else None
                cos_L_joint_after = _cos(g_L, g_proj_policy)[0] if proj_norm > 0 else None
            else:
                g_proj_policy = g_subs
                proj_change_norm = 0.0; proj_change_ratio = 0.0; proj_norm = norm_joint
                cos_SL_after = cos_SL
                cos_S_joint_before = _cos(g_S, g_subs)[0] if norm_joint > 0 else None
                cos_L_joint_before = _cos(g_L, g_subs)[0] if norm_joint > 0 else None
                cos_S_joint_after = cos_S_joint_before; cos_L_joint_after = cos_L_joint_before
            proj_apply = bool(projection_enabled and projection_triggered)
            if proj_apply:
                n_applied += 1
            # snapshot before real update
            theta_before = [p.detach().clone() for p in params]
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            # actual update
            applied_recon_err = None
            if proj_apply:
                combined_ascent = g_proj_policy + g_ent + g_val
                descent_flat = -combined_ascent
                _assign_grads_from_flat(params, descent_flat)
                # verify assigned .grad equals expected descent vector
                actual_flat = torch.cat([(p.grad.detach().reshape(-1).to(torch.float32)
                                          if p.grad is not None else torch.zeros(p.numel(), device=p.device))
                                         for p in params])
                applied_recon_err = float(torch.linalg.vector_norm(actual_flat - descent_flat))
                max_applied_recon_err = max(max_applied_recon_err, applied_recon_err)
                gn = base.grad_norm(ag["ac"].parameters())
                skipped = False
                if not np.isfinite(gn):
                    ag["opt"].zero_grad(); skipped = True; clip_triggered = False
                else:
                    clip_triggered = bool(float(gn) > 1.0)
                    torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                    ag["opt"].step()
                actual_backward_source = "projected_policy_grad_plus_original_entropy_value"
            else:
                loss.backward()
                gn = base.grad_norm(ag["ac"].parameters())
                skipped = False
                if not np.isfinite(gn):
                    ag["opt"].zero_grad(); skipped = True; clip_triggered = False
                else:
                    clip_triggered = bool(float(gn) > 1.0)
                    torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                    ag["opt"].step()
                actual_backward_source = "original_loss_backward"
            theta_after = [p.detach().clone() for p in params]
            delta_actual = _flatten_params(theta_after) - _flatten_params(theta_before)
            norm_delta = float(torch.linalg.vector_norm(delta_actual))
            dot_S_actual = float(torch.dot(g_S, delta_actual))
            dot_L_actual = float(torch.dot(g_L, delta_actual))
            dot_J_actual = float(torch.dot(g_subs, delta_actual))
            cosS_delta = _cos(g_S, delta_actual)[0] if (norm_delta > 0 and normS > 0) else None
            cosL_delta = _cos(g_L, delta_actual)[0] if (norm_delta > 0 and normL > 0) else None
            cosJ_delta = _cos(g_subs, delta_actual)[0] if (norm_delta > 0 and norm_joint > 0) else None
            dot_scale = max(1.0, normS * norm_delta, normL * norm_delta)
            near_tol = 1e-12 * dot_scale
            if skipped or norm_delta <= 0:
                update_type = "near_zero_or_skipped"
            elif zeroS or zeroL:
                update_type = "near_zero_gradient"
            elif abs(dot_S_actual) <= near_tol or abs(dot_L_actual) <= near_tol:
                update_type = "near_zero_dot"
            elif dot_S_actual > 0 and dot_L_actual > 0:
                update_type = "Type_I_good_both"
            elif dot_S_actual > 0 and dot_L_actual < 0:
                update_type = "Type_II_success_up_latency_down"
            elif dot_S_actual < 0 and dot_L_actual > 0:
                update_type = "Type_III_latency_up_success_down"
            else:
                update_type = "Type_IV_bad_both"
            kl_val = float(ks["approx_kl"]); clip_val = float(ks["clip_fraction"])
            kls.append(kl_val); losses.append(float(loss.detach()))
            last = {"loss_pi": float(loss_pi.detach()), "loss_v": float(loss_v.detach()),
                    "grad_pi": float(gn), "approx_kl": kl_val, "clip_frac": clip_val,
                    "policy_entropy": float(ent.detach()), "ppo_epochs_done": epoch + 1}
            rec = {
                "update_id": int(update_ctx.get("update_id", -1)),
                "rollout_id": int(update_ctx.get("rollout_id", -1)),
                "update_count": int(update_ctx.get("update_id", -1)),
                "global_env_step": int(update_ctx.get("global_env_step", -1)),
                "episode_start": int(update_ctx.get("episode_start", -1)),
                "episode_end": int(update_ctx.get("episode_end", -1)),
                "ppo_epoch": int(epoch + 1), "minibatch_in_epoch": int(mb_local),
                "minibatch_id": int(n_mb_total), "minibatch_count": int(n_mb_total),
                "minibatch_size": int(idx.numel()),
                "learning_rate": lr_now,
                "policy_loss": float(loss_pi.detach()), "value_loss": float(loss_v.detach()),
                "entropy": float(ent.detach()), "gradient_norm": float(gn),
                "gradient_clip_triggered": bool(clip_triggered), "update_skipped_nonfinite_grad": bool(skipped),
                "explained_variance_mb": float(1.0 - torch.var(returns[idx] - val.detach(), unbiased=False) /
                                                (torch.var(returns[idx], unbiased=False) + 1e-12)),
                "norm_gS": float(normS), "norm_gL": float(normL),
                "weighted_norm_gS": float(weighted_normS), "weighted_norm_gL": float(weighted_normL),
                "norm_joint": float(norm_joint), "R_grad": R_grad, "R_grad_unweighted": R_grad_unw,
                "cancellation_ratio": cancellation, "cos_SL": cos_SL, "angle_SL": angle_SL,
                "dot_SL": float(dot_SL), "valid_subgradient": bool(valid),
                "conflict_flag": bool(conflict), "strong_conflict_flag": bool(strong_conflict),
                "weak_conflict_flag": bool(weak_conflict), "aligned_flag": bool(aligned),
                "zero_success_grad_flag": bool(zeroS), "zero_latency_grad_flag": bool(zeroL),
                "finite_subgradient_flag": bool(finite_sub),
                "projection_triggered": bool(projection_triggered),
                "projection_triggered_diag": bool(projection_triggered),
                "projection_enabled": bool(projection_enabled),
                "projection_applied": bool(proj_apply), "projection_reason": projection_reason,
                "projected_policy_grad_norm": float(proj_norm),
                "projection_grad_change_norm": float(proj_change_norm),
                "projection_grad_change_ratio": float(proj_change_ratio),
                "cos_SL_after_projection": cos_SL_after,
                "angle_SL_before_projection": angle_SL, "angle_SL_after_projection": (
                    math.acos(max(-1.0, min(1.0, cos_SL_after))) if cos_SL_after is not None else None),
                "cos_S_joint_before_projection": cos_S_joint_before,
                "cos_L_joint_before_projection": cos_L_joint_before,
                "cos_S_joint_after_projection": cos_S_joint_after,
                "cos_L_joint_after_projection": cos_L_joint_after,
                "actual_backward_source": actual_backward_source,
                "applied_descent_grad_recon_err": applied_recon_err,
                "norm_actual_parameter_update": norm_delta,
                "dot_success_actual_update": dot_S_actual,
                "dot_latency_actual_update": dot_L_actual,
                "dot_joint_actual_update": dot_J_actual,
                "cos_S_delta": cosS_delta, "cos_L_delta": cosL_delta, "cos_J_delta": cosJ_delta,
                "actual_update_type": update_type, "actual_update_near_tol": float(near_tol),
                "grad_identity_err_m1": err_g, "grad_identity_rel_err_m1": rel_g,
                "scalar_policy_identity_err_m1": scalar_err,
                "vS_proxy_mean": float(np.mean(vS_row[idx.detach().cpu().numpy()])) if idx.numel() else None,
                "epochs_done": int(epoch + 1),
                **ks,
            }
            for thr in ZERO_THRESHOLDS:
                rec[f"zero_S_{thr:g}"] = bool(normS <= thr)
                rec[f"zero_L_{thr:g}"] = bool(normL <= thr)
            mb_records.append(rec)
        ppo_epochs_done = epoch + 1
        if float(np.mean(kls)) > 1.5 * target_kl:
            early_stopped = True
            last["ppo_epochs_done"] = ppo_epochs_done
            break
        last["ppo_epochs_done"] = ppo_epochs_done
    buf.clear()

    def _m(k):
        v = [float(r[k]) for r in mb_records if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
        return float(np.mean(v)) if v else None

    n_mb = len(mb_records)
    update_info = {
        "update_id": int(update_ctx.get("update_id", -1)),
        "rollout_id": int(update_ctx.get("rollout_id", -1)),
        "update_count": int(update_ctx.get("update_id", -1)),
        "global_env_step": int(update_ctx.get("global_env_step", -1)),
        "episode_start": int(update_ctx.get("episode_start", -1)),
        "episode_end": int(update_ctx.get("episode_end", -1)),
        "n_rows": int(n), "minibatch_count": int(n_mb_total),
        "ppo_epochs_done": int(ppo_epochs_done), "early_stopped_target_kl": bool(early_stopped),
        "policy_loss_mean": _m("policy_loss"), "value_loss_mean": _m("value_loss"),
        "entropy_mean": _m("entropy"), "approx_kl_mean": _m("approx_kl"),
        "clip_fraction_mean": _m("clip_fraction"), "gradient_norm_mean": _m("gradient_norm"),
        "policy_loss": _m("policy_loss"), "value_loss": _m("value_loss"),
        "entropy": _m("entropy"), "approx_kl": _m("approx_kl"),
        "clip_fraction": _m("clip_fraction"), "gradient_norm": _m("gradient_norm"),
        "gradient_clip_trigger_ratio": (sum(1 for r in mb_records if r.get("gradient_clip_triggered")) / n_mb) if n_mb else None,
        "learning_rate": float(ag["opt"].param_groups[0]["lr"]),
        "reward_row_identity_max_err": err_reward_row,
        "val_pointwise_identity_max_err": err_val_pointwise,
        "adv_raw_identity_max_err_m1": err_adv_raw,
        "adv_used_identity_max_err_m1": err_adv_used,
        "clamp_fraction": joint["clamp_frac"], "value_proxy_info": vp_info,
        "grad_identity_max_err_m1": max_grad_id_err, "grad_identity_max_rel_err_m1": max_grad_id_rel,
        "max_applied_descent_grad_recon_err": max_applied_recon_err,
        "n_valid": n_valid, "n_conflict": n_conflict, "n_strong_conflict": n_strong,
        "conflict_frac_valid": n_conflict / n_valid if n_valid else None,
        "strong_conflict_frac_valid": n_strong / n_valid if n_valid else None,
        "n_projection_triggered": n_triggered, "projection_trigger_ratio": n_triggered / n_mb if n_mb else None,
        "n_projection_applied": n_applied, "projection_applied_ratio": n_applied / n_mb if n_mb else None,
        "projection_enabled": bool(projection_enabled),
        "done_flag": bool(update_ctx.get("done_flag", False)),
        "variant": "d1",
    }
    if logger is not None:
        logger.write_update(update_info, mb_records)
    return last


# ============================================================================
# 3) PPO-D3: differential actor-only dual-objective GAE
# ============================================================================
def ppo_update_d3(ag, buf, device, cfg, gamma, gae_lambda, logger, update_ctx,
                  lambda_S=1.0, lambda_L=0.99, write_transitions=True):
    rows = buf.rows
    n = len(rows)
    if n == 0:
        return {}
    meta = list(getattr(buf, "meta", []))
    if len(meta) != n:
        tmp = gdc.DiagPpoBuffer()
        tmp.load_state_dict(buf.state_dict() if hasattr(buf, "state_dict") else {"rows_raw": buf.rows_raw})
        meta = tmp.meta
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    R_S = np.asarray([float(m.get("r_S_unit", 0.0)) for m in meta], np.float32)
    R_L = np.asarray([float(m.get("r_L_scaled", 0.0)) for m in meta], np.float32)
    task_idx = np.asarray([int(m.get("task_index", -1)) for m in meta], np.int64)
    episode_arr = np.asarray([int(m.get("episode", -1)) for m in meta], np.int64)
    chunks = _chunks_of(rows)
    R, TERM, VAL, adv_total_raw = _gae_total(rows, ag, device, gamma, gae_lambda, chunks)
    TRUNC = np.asarray([1.0 if r[5] else 0.0 for r in rows], np.float32)
    S2 = np.asarray([r[8] for r in rows], np.float32)
    err_reward_row = float(np.max(np.abs(R.astype(np.float64) - (ALPHA * R_S.astype(np.float64) + BETA * R_L.astype(np.float64)))))
    if err_reward_row > 1e-6:
        raise ValueError(f"D3 reward decomposition identity failed: {err_reward_row}")
    if not (np.isfinite(R).all() and np.isfinite(VAL).all() and np.isfinite(adv_total_raw).all()):
        raise FloatingPointError("nonfinite PPO rollout D3")
    # M1 proxy
    vp = getattr(logger, "value_proxy", None)
    vS_row, vL_row, vS_next_total, vp_info = _value_proxy_terms(
        logger, S, M, A, LOGP, VAL, TERM, TRUNC, R_S, R_L, chunks, S2, task_idx, n)
    vnext_tot = _vnext_total_from_ac(ag, rows, chunks, device)
    vS_boot = np.zeros(n, np.float32); vL_boot = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vS_boot[t] = vS_next_total[t]
            vL_boot[t] = float((vnext_tot[t] - ALPHA * vS_next_total[t]) / BETA)
    adv_S_raw = _gae_with_sub(R_S, vS_row, vS_row, vS_boot, TERM, chunks, gamma, float(lambda_S))
    adv_L_raw = _gae_with_sub(R_L, vL_row, vL_row, vL_boot, TERM, chunks, gamma, float(lambda_L))
    err_val_pointwise = float(np.max(np.abs(VAL.astype(np.float64) - (ALPHA * vS_row.astype(np.float64) + BETA * vL_row.astype(np.float64)))))
    # D3 actor advantage: weighted raw sub-advantages
    adv_D3_raw = (ALPHA * adv_S_raw.astype(np.float64) + BETA * adv_L_raw.astype(np.float64)).astype(np.float32)
    # reconstruction check against original total GAE when lambdas equal original
    err_D3_vs_total_raw = float(np.max(np.abs(adv_D3_raw.astype(np.float64) - adv_total_raw.astype(np.float64))))
    err_restore_raw = err_D3_vs_total_raw if (
        abs(float(lambda_S) - float(gae_lambda)) < 1e-12 and abs(float(lambda_L) - float(gae_lambda)) < 1e-12) else None
    # normalize joint A_D3_raw with original rules
    joint_D3 = _normalize_joint(adv_D3_raw, device)
    adv_t_D3 = joint_D3["used"]
    # original total normalization only for critic returns and diagnostic comparison
    joint_total = _normalize_joint(adv_total_raw, device)
    # diagnostic-only sub normalized with D3 joint denominator/clamp schedule (identity preserved)
    denom_D3 = joint_D3["denom"]; clamp_scale_D3 = joint_D3["clamp_scale"]
    A_S_diag = ((torch.as_tensor(adv_S_raw, dtype=torch.float32, device=device) -
                 torch.as_tensor(adv_S_raw, dtype=torch.float32, device=device).mean()) / denom_D3) * clamp_scale_D3
    A_L_diag = ((torch.as_tensor(adv_L_raw, dtype=torch.float32, device=device) -
                 torch.as_tensor(adv_L_raw, dtype=torch.float32, device=device).mean()) / denom_D3) * clamp_scale_D3
    err_adv_D3_diag = float((ALPHA * A_S_diag + BETA * A_L_diag - adv_t_D3).abs().max())
    if err_adv_D3_diag > 1e-4:
        raise FloatingPointError(f"D3 normalized sub-advantage diagnostic identity failed: {err_adv_D3_diag}")
    returns = torch.as_tensor(adv_total_raw + VAL, dtype=torch.float32, device=device)

    # transition diagnostics rows (built once per update; post-hoc/offline only)
    prog_bin_label = lambda p: ("0-20%" if p <= 0.2 else "20-40%" if p <= 0.4 else
                                "40-60%" if p <= 0.6 else "60-80%" if p <= 0.8 else "80-100%")
    rem_bin_label = lambda r: ("1-10" if r <= 10 else "11-25" if r <= 25 else
                               "26-50" if r <= 50 else "51-100" if r <= 100 else "100+")
    trans_rows = []
    if write_transitions and logger is not None:
        for j in range(n):
            # locate chunk by scanning boundaries (linear total n; chunks small)
            pass
        chunk_of = np.full(n, -1, np.int64)
        for ci, (a0, a1) in enumerate(chunks):
            chunk_of[a0:a1] = ci
        chunk_len = np.zeros(n, np.int64); chunk_pos = np.zeros(n, np.int64); chunk_complete = np.zeros(n, bool)
        ep_success = np.full(n, -1, np.int64); progress = np.full(n, -1.0, np.float32); remaining = np.full(n, -1, np.int64)
        for ci, (a0, a1) in enumerate(chunks):
            L = a1 - a0
            complete = bool(rows[a1 - 1][4]) and TERM[a1 - 1] > 0.5
            succ = -1
            if complete:
                succ = 1 if bool(meta[a1 - 1].get("success_terminal", False)) else 0
            for j in range(a0, a1):
                pos = j - a0 + 1
                chunk_len[j] = L; chunk_pos[j] = pos; chunk_complete[j] = complete
                ep_success[j] = succ
                if complete:
                    progress[j] = pos / float(L)
                    remaining[j] = L - pos + 1
        for j in range(n):
            comp = bool(chunk_complete[j])
            pbin = prog_bin_label(float(progress[j])) if comp else "incomplete"
            rbin = rem_bin_label(int(remaining[j])) if comp else "incomplete"
            trans_rows.append({
                "update_id": int(update_ctx.get("update_id", -1)),
                "global_env_step": int(update_ctx.get("global_env_step", -1)),
                "row_in_buffer": int(j),
                "episode": int(meta[j].get("episode", -1)),
                "task_index": int(meta[j].get("task_index", -1)),
                "decision_step_in_episode": int(meta[j].get("decision_step_in_episode", -1)),
                "transition_index_in_chunk": int(chunk_pos[j]),
                "chunk_len": int(chunk_len[j]),
                "chunk_complete": comp,
                "episode_success": int(ep_success[j]),
                "progress": float(progress[j]),
                "progress_bin": pbin,
                "remaining_steps": int(remaining[j]),
                "remaining_bin": rbin,
                "done": bool(meta[j].get("done", False)),
                "n_service": int(meta[j].get("n_service", 0)),
                "r_total": float(R[j]), "r_S": float(R_S[j]), "r_L": float(R_L[j]),
                "r_latency": float(meta[j].get("r_latency", 0.0)),
                "terminal_comp": float(meta[j].get("terminal_comp", 0.0)),
                "val_total": float(VAL[j]), "vS_proxy": float(vS_row[j]), "vL_proxy": float(vL_row[j]),
                "adv_total_raw": float(adv_total_raw[j]),
                "adv_S_raw": float(adv_S_raw[j]), "adv_L_raw": float(adv_L_raw[j]),
                "adv_D3_raw": float(adv_D3_raw[j]),
                "adv_total_used": float(joint_total["used"][j]),
                "adv_D3_used": float(adv_t_D3[j]),
                "adv_S_used_diag": float(A_S_diag[j]), "adv_L_used_diag": float(A_L_diag[j]),
                "lambda_S": float(lambda_S), "lambda_L": float(lambda_L),
            })

    params = [p for _, p in ag["ac"].named_parameters()]
    clip = float(cfg.get("ppo_clip", 0.2))
    ent_coef = float(cfg.get("ppo_entropy", 0.001))
    mb_size = int(cfg.get("ppo_minibatch", 128))
    n_epochs = int(cfg.get("ppo_epochs", 4))
    target_kl = float(cfg.get("ppo_target_kl", 0.02))
    mb_records = []
    n_mb_total = 0
    early_stopped = False; ppo_epochs_done = 0; last = {}
    for epoch in range(n_epochs):
        perm = torch.randperm(n, device=device)
        kls, losses = [], []
        for i in range(0, n, mb_size):
            idx = perm[i:i + mb_size]
            n_mb_total += 1; mb_local = i // mb_size
            logits, val, p, logp, ratio, ratio_clip, surr1, surr2, surr_min, ent, loss_pi = _common_forward(
                ag["ac"], S, M, A, LOGP, adv_t_D3, idx, clip, ent_coef)
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss or gradient (D3)")
            ks = _kl_stats(ratio, adv_t_D3[idx], clip, surr1, surr2)
            with torch.no_grad():
                ent_val = float(ent.detach()); loss_pi_val = float(loss_pi.detach()); loss_v_val = float(loss_v.detach())
                explained_var = float(1.0 - torch.var(returns[idx] - val.detach(), unbiased=False) /
                                      (torch.var(returns[idx], unbiased=False) + 1e-12))
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            skipped = False
            if not np.isfinite(gn):
                ag["opt"].zero_grad(); skipped = True; clip_triggered = False
            else:
                clip_triggered = bool(float(gn) > 1.0)
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                ag["opt"].step()
            kl_val = float(ks["approx_kl"]); clip_val = float(ks["clip_fraction"])
            kls.append(kl_val); losses.append(float(loss.detach()))
            last = {"loss_pi": loss_pi_val, "loss_v": loss_v_val, "grad_pi": float(gn),
                    "approx_kl": kl_val, "clip_frac": clip_val, "policy_entropy": ent_val,
                    "ppo_epochs_done": epoch + 1}
            ic = idx.detach().cpu().numpy()
            rec = {
                "update_id": int(update_ctx.get("update_id", -1)),
                "rollout_id": int(update_ctx.get("rollout_id", -1)),
                "update_count": int(update_ctx.get("update_id", -1)),
                "global_env_step": int(update_ctx.get("global_env_step", -1)),
                "episode_start": int(update_ctx.get("episode_start", -1)),
                "episode_end": int(update_ctx.get("episode_end", -1)),
                "ppo_epoch": int(epoch + 1), "minibatch_in_epoch": int(mb_local),
                "minibatch_id": int(n_mb_total), "minibatch_count": int(n_mb_total),
                "minibatch_size": int(idx.numel()),
                "learning_rate": lr_now,
                "policy_loss": loss_pi_val, "value_loss": loss_v_val, "entropy": ent_val,
                "gradient_norm": float(gn), "gradient_clip_triggered": bool(clip_triggered),
                "update_skipped_nonfinite_grad": bool(skipped),
                "explained_variance_mb": explained_var,
                "adv_D3_mean": float(adv_D3_raw[ic].mean()), "adv_D3_std": float(adv_D3_raw[ic].std()),
                "adv_D3_used_mean": float(adv_t_D3[idx].mean().detach()),
                "adv_D3_used_std": float(adv_t_D3[idx].std(unbiased=False).detach()),
                "adv_S_raw_mean": float(adv_S_raw[ic].mean()), "adv_S_raw_absmean": float(np.abs(adv_S_raw[ic]).mean()),
                "adv_L_raw_mean": float(adv_L_raw[ic].mean()), "adv_L_raw_absmean": float(np.abs(adv_L_raw[ic]).mean()),
                "adv_total_raw_mean": float(adv_total_raw[ic].mean()),
                "lambda_S": float(lambda_S), "lambda_L": float(lambda_L),
                **ks,
            }
            mb_records.append(rec)
        ppo_epochs_done = epoch + 1
        if float(np.mean(kls)) > 1.5 * target_kl:
            early_stopped = True
            last["ppo_epochs_done"] = ppo_epochs_done
            break
        last["ppo_epochs_done"] = ppo_epochs_done
    buf.clear()

    def _m(k):
        v = [float(r[k]) for r in mb_records if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
        return float(np.mean(v)) if v else None

    update_info = {
        "update_id": int(update_ctx.get("update_id", -1)),
        "rollout_id": int(update_ctx.get("rollout_id", -1)),
        "update_count": int(update_ctx.get("update_id", -1)),
        "global_env_step": int(update_ctx.get("global_env_step", -1)),
        "episode_start": int(update_ctx.get("episode_start", -1)),
        "episode_end": int(update_ctx.get("episode_end", -1)),
        "n_rows": int(n), "minibatch_count": int(n_mb_total),
        "ppo_epochs_done": int(ppo_epochs_done), "early_stopped_target_kl": bool(early_stopped),
        "policy_loss_mean": _m("policy_loss"), "value_loss_mean": _m("value_loss"),
        "entropy_mean": _m("entropy"), "approx_kl_mean": _m("approx_kl"),
        "clip_fraction_mean": _m("clip_fraction"), "gradient_norm_mean": _m("gradient_norm"),
        "policy_loss": _m("policy_loss"), "value_loss": _m("value_loss"),
        "entropy": _m("entropy"), "approx_kl": _m("approx_kl"),
        "clip_fraction": _m("clip_fraction"), "gradient_norm": _m("gradient_norm"),
        "gradient_clip_trigger_ratio": (sum(1 for r in mb_records if r.get("gradient_clip_triggered")) / len(mb_records)) if mb_records else None,
        "learning_rate": float(ag["opt"].param_groups[0]["lr"]),
        "lambda_S": float(lambda_S), "lambda_L": float(lambda_L),
        "critic_gae_lambda_original": float(gae_lambda),
        "reward_row_identity_max_err": err_reward_row,
        "val_pointwise_identity_max_err": err_val_pointwise,
        "adv_D3_diag_identity_max_err": err_adv_D3_diag,
        "adv_restore_identity_max_err_vs_original_total_gae": err_restore_raw,
        "adv_D3_vs_total_raw_max_err": err_D3_vs_total_raw,
        "clamp_fraction_D3": joint_D3["clamp_frac"],
        "value_proxy_info": vp_info,
        "adv_D3_raw_mean": float(adv_D3_raw.mean()),
        "adv_D3_raw_std": float(adv_D3_raw.std()),
        "adv_D3_raw_var": float(adv_D3_raw.var()),
        "adv_D3_used_mean": float(adv_t_D3.mean().detach()),
        "adv_D3_used_std": float(adv_t_D3.std(unbiased=False).detach()),
        "adv_total_raw_var": float(adv_total_raw.var()),
        "adv_S_raw_mean": float(adv_S_raw.mean()), "adv_S_raw_absmean": float(np.abs(adv_S_raw).mean()),
        "adv_L_raw_mean": float(adv_L_raw.mean()), "adv_L_raw_absmean": float(np.abs(adv_L_raw).mean()),
        "reward_rollout_mean": float(np.mean(R)),
        "done_flag": bool(update_ctx.get("done_flag", False)),
        "variant": "d3",
    }
    if logger is not None:
        logger.write_update(update_info, mb_records, trans_rows if write_transitions else None)
    return last
