#!/usr/bin/env python3
"""Original K11-A PPO update (exact ppo_update_p9 semantics) + per-minibatch logs.

Copied read-only semantics for new K11-A-PPO-E-LR5 experiments: PPO-E stores
mask_final in rollout buffer rows[1]; LR5 stores original feasible mask.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train17c as base
from nets17 import masked_softmax


class PpoLogger:
    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        (self.log_dir / "updates").mkdir(parents=True, exist_ok=True)
        self.update_files = []

    def write_update(self, update_info, mb_records):
        uid = int(update_info["update_id"])
        p = self.log_dir / "updates" / f"update_{uid:04d}.json"
        tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps({"update": update_info, "minibatches": mb_records}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, p)
        self.update_files.append(str(p))

    def truncate_after_update(self, max_update_id):
        removed = []
        ud = self.log_dir / "updates"
        if ud.exists():
            for p in sorted(ud.glob("update_*.json")):
                try:
                    uid = int(p.stem.split("_")[1])
                except Exception:
                    continue
                if uid > max_update_id:
                    p.unlink(); removed.append(str(p))
        return removed


def ppo_update_fixedlr(ag, buf, device, cfg, gamma=1.0, gae_lambda=0.99, logger=None, update_ctx=None):
    """Exact original ppo_update_p9 operation sequence, with per-minibatch logging."""
    update_ctx = update_ctx or {}
    rows = buf.rows
    n = len(rows)
    if n == 0:
        return {}
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    R = np.asarray([r[3] for r in rows], np.float32)
    TERM = np.asarray([1.0 if r[4] else 0.0 for r in rows], np.float32)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    VAL = np.asarray([r[7] for r in rows], np.float32)

    chunks, start = [], 0
    for i in range(1, n + 1):
        if i == n or rows[i - 1][4] or rows[i - 1][5]:
            chunks.append((start, i))
            start = i
    adv = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        last_gae = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            if TERM[t] > 0.5:
                v_next = 0.0
            elif t == a1 - 1:
                s2 = torch.as_tensor(rows[t][8][None], dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, v_next = ag["ac"](s2)
                v_next = float(v_next[0])
            else:
                v_next = float(VAL[t + 1])
            delta = R[t] + gamma * (1.0 - TERM[t]) * v_next - float(VAL[t])
            last_gae = delta + gamma * gae_lambda * (1.0 - TERM[t]) * last_gae
            adv[t] = last_gae
    if not (np.isfinite(R).all() and np.isfinite(VAL).all() and
            np.isfinite(LOGP.cpu().numpy()).all() and np.isfinite(adv).all()):
        raise FloatingPointError("nonfinite PPO rollout")
    if not np.isfinite(adv + VAL).all():
        raise FloatingPointError("nonfinite PPO return")
    returns = torch.as_tensor(adv + VAL, dtype=torch.float32, device=device)
    adv_raw_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
    adv_t = (adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)
    adv_t = torch.clamp(adv_t, -10.0, 10.0)
    if not torch.isfinite(adv_t).all():
        raise FloatingPointError("nonfinite normalized advantage")
    adv_mean_raw = float(adv_raw_t.mean()); adv_std_raw = float(adv_raw_t.std(unbiased=False))
    adv_mean_used = float(adv_t.mean()); adv_std_used = float(adv_t.std(unbiased=False))
    ret_mean = float(returns.mean()); ret_std = float(returns.std(unbiased=False))
    clamp_fraction = float(((adv_raw_t - adv_raw_t.mean()) / (adv_raw_t.std(unbiased=False) + 1e-8)).abs().gt(10.0).float().mean())

    mb_size = int(cfg.get("ppo_minibatch", 128))
    clip = float(cfg.get("ppo_clip", 0.2))
    ent_coef = float(cfg.get("ppo_entropy", 0.001))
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
            logits, val = ag["ac"](S[idx])
            p = masked_softmax(logits, M[idx])
            logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
            ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
            surr1 = ratio * adv_t[idx]
            ratio_clip = torch.clamp(ratio, 1 - clip, 1 + clip)
            surr2 = ratio_clip * adv_t[idx]
            ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
            loss_pi = -torch.min(surr1, surr2).mean() - ent_coef * ent
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss or gradient")
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            skipped = False
            if not np.isfinite(gn):
                ag["opt"].zero_grad()
                skipped = True
                clip_triggered = False
                gn_after = None
            else:
                clip_triggered = bool(float(gn) > 1.0)
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                gn_after = base.grad_norm(ag["ac"].parameters())
                ag["opt"].step()
            with torch.no_grad():
                kl = ((ratio - 1) - torch.log(ratio)).mean()
                clip_frac = ((ratio - 1).abs() > clip).float().mean()
                ent_val = float(ent.detach())
                lp_val = float(loss_pi.detach())
                lv_val = float(loss_v.detach())
                ev = float(1.0 - torch.var(returns[idx] - val.detach(), unbiased=False) /
                           (torch.var(returns[idx], unbiased=False) + 1e-12))
                ratio_mean = float(ratio.mean()); ratio_std = float(ratio.std(unbiased=False))
                adv_mb_mean = float(adv_t[idx].mean()); adv_mb_std = float(adv_t[idx].std(unbiased=False)) if idx.numel() > 1 else 0.0
            if not skipped:
                kls.append(float(kl)); losses.append(float(loss.detach()))
            last = {"loss_pi": lp_val, "loss_v": lv_val, "loss": float(loss.detach()),
                    "grad_pi": float(gn), "grad_norm_before_clip": float(gn),
                    "grad_norm_after_clip": float(gn_after) if gn_after is not None else None,
                    "gradient_clipping_triggered": bool(clip_triggered),
                    "approx_kl": float(kl), "clip_frac": float(clip_frac),
                    "policy_entropy": ent_val, "explained_variance": ev,
                    "target_kl_early_stop": False, "ppo_epochs_done": epoch + 1}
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
                "policy_loss": lp_val, "value_loss": lv_val, "entropy": ent_val,
                "approx_kl": float(kl), "clip_fraction": float(clip_frac),
                "gradient_norm_before_clip": float(gn),
                "gradient_norm_after_clip": float(gn_after) if gn_after is not None else None,
                "gradient_clipping_triggered": bool(clip_triggered),
                "update_skipped_nonfinite_grad": bool(skipped),
                "explained_variance": ev,
                "ratio_mean": ratio_mean, "ratio_std": ratio_std,
                "advantage_mean": adv_mb_mean, "advantage_std": adv_mb_std,
                "return_mean": float(returns[idx].mean().detach()),
                "return_std": float(returns[idx].std(unbiased=False).detach()),
                "normalized_advantage_global_mean": adv_mean_used,
                "normalized_advantage_global_std": adv_std_used,
                "clamp_fraction_global": clamp_fraction,
            }
            mb_records.append(rec)
        ppo_epochs_done = epoch + 1
        if len(kls) and float(np.mean(kls)) > 1.5 * target_kl:
            early_stopped = True
            last["ppo_epochs_done"] = ppo_epochs_done
            last["target_kl_early_stop"] = True
            break
        last["ppo_epochs_done"] = ppo_epochs_done
        last["target_kl_early_stop"] = False
    buf.clear()

    def _m(key, only_finite=True):
        vals = []
        for r in mb_records:
            v = r.get(key)
            if v is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            if math.isfinite(fv):
                vals.append(fv)
        return float(sum(vals) / len(vals)) if vals else None
    def _last(key):
        v = last.get(key)
        return float(v) if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) else None
    n_mb = len(mb_records)
    n_skip = sum(1 for r in mb_records if r.get("update_skipped_nonfinite_grad"))
    update_info = {
        "update_id": int(update_ctx.get("update_id", -1)),
        "rollout_id": int(update_ctx.get("rollout_id", -1)),
        "update_count": int(update_ctx.get("update_id", -1)),
        "global_env_step": int(update_ctx.get("global_env_step", -1)),
        "episode_start": int(update_ctx.get("episode_start", -1)),
        "episode_end": int(update_ctx.get("episode_end", -1)),
        "n_rows": int(n), "minibatch_count": int(n_mb_total),
        "actual_minibatch_count": int(n_mb_total),
        "actual_ppo_epochs": int(ppo_epochs_done),
        "ppo_epochs_done": int(ppo_epochs_done),
        "target_kl_early_stop": bool(early_stopped),
        "early_stopped_target_kl": bool(early_stopped),
        "policy_loss": _m("policy_loss"), "value_loss": _m("value_loss"),
        "entropy": _m("entropy"), "approx_kl": _m("approx_kl"),
        "clip_fraction": _m("clip_fraction"),
        "gradient_norm_before_clip": _m("gradient_norm_before_clip"),
        "gradient_norm_after_clip": _m("gradient_norm_after_clip"),
        "gradient_clipping_triggered": bool(any(r.get("gradient_clipping_triggered") for r in mb_records)),
        "gradient_clipping_triggered_ratio": (sum(1 for r in mb_records if r.get("gradient_clipping_triggered")) / n_mb) if n_mb else None,
        "learning_rate": float(ag["opt"].param_groups[0]["lr"]),
        "explained_variance": _m("explained_variance"),
        "advantage_mean": adv_mean_raw, "advantage_std": adv_std_raw,
        "normalized_advantage_mean": adv_mean_used, "normalized_advantage_std": adv_std_used,
        "return_mean": ret_mean, "return_std": ret_std,
        "clamp_fraction": clamp_fraction,
        "n_mb_skipped_nonfinite": int(n_skip),
        "policy_loss_last": _last("loss_pi"), "value_loss_last": _last("loss_v"),
        "entropy_last": _last("policy_entropy"), "approx_kl_last": _last("approx_kl"),
        "clip_fraction_last": _last("clip_frac"),
        "gradient_norm_before_clip_last": _last("grad_pi"),
        "gradient_norm_after_clip_last": _last("grad_norm_after_clip"),
        "done_flag": bool(update_ctx.get("done_flag", False)),
    }
    if logger is not None:
        logger.write_update(update_info, mb_records)
    return last
