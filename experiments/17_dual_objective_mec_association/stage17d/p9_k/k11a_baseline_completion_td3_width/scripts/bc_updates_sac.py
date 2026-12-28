#!/usr/bin/env python3
"""Diagnostic wrappers for TD3 and SAC updates for K11-A-TD3-SAC-Hyperparam.

TD3 math/order/RNG use are copied exactly from train17c.update_offpolicy for
algo='td3' (twin critics, categorical target-policy smoothing, policy delay 2,
soft updates tau, grad clip 1.0, SmoothL1 loss); only extra scalar diagnostics
are returned. SAC math is identical to updates_p9.sac_update_p9 / sf_updates
(same replay batch, target, losses, alpha update/clamp using cfg sac_alpha_max,
soft target updates, grad clip 1.0); only scalar diagnostics are added.
No existing module is modified.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_REPO = _ROOT.parents[4]
for _p in (str(_HERE),
           str(_REPO/"experiments/17_dual_objective_mec_association/stage17d/stage17c"),
           str(_REPO/"experiments/17_dual_objective_mec_association/stage17d/p6"),
           str(_REPO/"experiments/17_dual_objective_mec_association/stage17d/p7"),
           str(_REPO/"experiments/17_dual_objective_mec_association/stage17d/p9/scripts")):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import train17c as base
from updates_p9 import q_range, check_and_clip


def td3_update_diag(ag, replay, device, gamma, total_steps, cfg):
    """Exact copy of train17c.update_offpolicy(td3) + extra diagnostics.

    Same replay.sample, same torch RNG calls (target multinomial), same losses,
    optimizer order, grad clipping, policy_delay and soft updates as baseline
    K11-A-NetDepth-FixedLR TD3. Extra values do not consume RNG.
    """
    bs, bm, ba, br, bs2, bm2, bd = replay.sample(int(cfg["batch"]), device)
    tau = float(cfg["tau"])
    with torch.no_grad():
        lg2, _ = ag["pit"](bs2)
        p2 = base.masked_softmax(lg2, bm2)
        live = (bm2.sum(1) > 0.5) & (bd < 0.5)
        a2 = torch.zeros(p2.shape[0], dtype=torch.long, device=p2.device)
        if bool(live.any()):
            a2[live] = torch.multinomial(p2[live], 1).squeeze(1)
        qn1_t = ag["q1t"](bs2)
        qn2_t = ag["q2t"](bs2)
        qn_all = torch.min(qn1_t, qn2_t)
        qn = qn_all.gather(1, a2[:, None]).squeeze(1)
        qn = torch.where(live, qn, torch.zeros_like(qn))
        tgt = br + gamma * (1 - bd) * qn
    q1_all = ag["q1"](bs)
    q2_all = ag["q2"](bs)
    qv1 = q1_all.gather(1, ba[:, None]).squeeze(1)
    qv2 = q2_all.gather(1, ba[:, None]).squeeze(1)
    lq1 = F.smooth_l1_loss(qv1, tgt)
    lq2 = F.smooth_l1_loss(qv2, tgt)
    loss_q = lq1 + lq2
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = base.grad_norm(list(ag["q1"].parameters()) + list(ag["q2"].parameters()))
    nn.utils.clip_grad_norm_(list(ag["q1"].parameters()) + list(ag["q2"].parameters()), 1.0)
    ag["opt_q"].step()
    ag["critic_updates"] = ag.get("critic_updates", 0) + 1
    actor_updated = False
    loss_pi = gn_pi = None
    actor_max_prob = actor_entropy = actor_logits_std = actor_logits_range = None
    if ag["critic_updates"] % int(cfg.get("policy_delay", 2)) == 0:
        lg, _ = ag["pi"](bs)
        p = base.masked_softmax(lg, bm)
        q = torch.min(ag["q1"](bs), ag["q2"](bs))
        loss_pi = -base.masked_expectation(q, p).mean()
        ag["opt_pi"].zero_grad(); loss_pi.backward()
        gn_pi = base.grad_norm(ag["pi"].parameters())
        nn.utils.clip_grad_norm_(ag["pi"].parameters(), 1.0); ag["opt_pi"].step()
        base.soft_update(ag["pit"], ag["pi"], tau)
        base.soft_update(ag["q1t"], ag["q1"], tau); base.soft_update(ag["q2t"], ag["q2"], tau)
        ag["actor_updates"] = ag.get("actor_updates", 0) + 1
        ag["target_updates"] = ag.get("target_updates", 0) + 1
        actor_updated = True
        with torch.no_grad():
            pd = p.detach(); lgd = lg.detach()
            lm = lgd.masked_fill(bm < 0.5, -1e18)
            actor_max_prob = float(pd.max(1).values.mean())
            actor_entropy = float(-(pd * torch.log(pd + 1e-12)).sum(1).mean())
            actor_logits_std = float(lgd.std())
            actor_logits_range = float((lm.max(1).values - lm.min(1).values).mean())
    qmin_all = torch.min(q1_all, q2_all)
    return {
        "loss_q": float(loss_q.detach()), "loss_q1": float(lq1.detach()), "loss_q2": float(lq2.detach()),
        "grad_q": gn_q, "loss_pi": (float(loss_pi.detach()) if loss_pi is not None else None),
        "grad_pi": gn_pi,
        "critic_updates": ag["critic_updates"], "actor_updates": ag.get("actor_updates", 0),
        "target_updates": ag.get("target_updates", 0), "actor_updated_this_step": bool(actor_updated),
        "q1_mean": float(q1_all.detach().mean()), "q2_mean": float(q2_all.detach().mean()),
        "q1_selected_mean": float(qv1.detach().mean()), "q2_selected_mean": float(qv2.detach().mean()),
        "q1_q2_abs_diff_mean": float((qv1.detach() - qv2.detach()).abs().mean()),
        "q1_q2_signed_diff_mean": float((qv1.detach() - qv2.detach()).mean()),
        "q1_max": float(q1_all.detach().max()), "q2_max": float(q2_all.detach().max()),
        "target_q_mean": float(tgt.mean()), "target_q_max": float(tgt.max()),
        "td_error_abs_mean": float((torch.min(qv1.detach(), qv2.detach()) - tgt).abs().mean()),
        "q_value": float(qmin_all.detach().mean()),
        "q_action_range": float(q_range(qmin_all.detach(), bm)),
        "actor_max_prob": actor_max_prob, "actor_entropy": actor_entropy,
        "actor_logits_std": actor_logits_std, "actor_logits_range": actor_logits_range,
        "sample_batch_size": int(bs.shape[0]),
    }


def sac_update_diag(ag, replay, device, gamma, cfg):
    """Exact SAC update math identical to updates_p9.sac_update_p9 + diagnostics."""
    s, m, a, r, s2, m2, d = replay.sample(int(cfg["batch"]), device)
    sample_bs = int(s.shape[0])
    log_alpha_pre = float(ag["log_alpha"].detach().item())
    alpha_pre = float(math.exp(log_alpha_pre))
    alpha = ag["log_alpha"].detach().exp()
    with torch.no_grad():
        logits2, _ = ag["ac"](s2)
        p2 = base.masked_softmax(logits2, m2)
        logp2 = torch.log(p2 + 1e-12)
        qmin2 = torch.min(ag["q1t"](s2), ag["q2t"](s2))
        live = (d < 0.5) & (m2.sum(1) > 0.5)
        v2 = (p2 * (qmin2 - alpha * logp2)).sum(1)
        tgt = r + gamma * torch.where(live, v2, torch.zeros_like(v2))
    q1 = ag["q1"](s).gather(1, a[:, None]).squeeze(1)
    q2 = ag["q2"](s).gather(1, a[:, None]).squeeze(1)
    lq1 = F.smooth_l1_loss(q1, tgt)
    lq2 = F.smooth_l1_loss(q2, tgt)
    loss_q = lq1 + lq2
    ag["opt_q"].zero_grad()
    gn_q = check_and_clip(list(ag["q1"].parameters()) + list(ag["q2"].parameters()), loss_q)
    ag["opt_q"].step()
    logits, _ = ag["ac"](s)
    p = base.masked_softmax(logits, m)
    logp = torch.log(p + 1e-12)
    with torch.no_grad():
        qmin = torch.min(ag["q1"](s), ag["q2"](s))
    loss_pi = (p * (alpha * logp - qmin)).sum(1).mean()
    ag["opt_pi"].zero_grad()
    gn_pi = check_and_clip(ag["ac"].parameters(), loss_pi)
    ag["opt_pi"].step()
    with torch.no_grad():
        logits, _ = ag["ac"](s)
        p = base.masked_softmax(logits, m)
        ent = -(p * torch.log(p + 1e-12)).sum(1)
        k = m.sum(1)
        htarget = float(cfg["sac_eta"]) * torch.log(k.clamp(min=1))
        valid = k > 1.5
        lm = logits.masked_fill(m < 0.5, -1e18)
    loss_alpha = None
    clamped_low = False; clamped_high = False
    alpha_lo = float(cfg["sac_alpha_min"]); alpha_hi = float(cfg["sac_alpha_max"])
    if valid.any() and cfg["sac_auto_alpha"]:
        loss_alpha_t = (ag["log_alpha"] * (ent - htarget))[valid].mean()
        ag["opt_alpha"].zero_grad()
        loss_alpha_t.backward()
        ag["opt_alpha"].step()
        with torch.no_grad():
            pre_clamp_log = float(ag["log_alpha"].item())
            lo = math.log(alpha_lo); hi = math.log(alpha_hi)
            clamped_low = bool(pre_clamp_log < lo)
            clamped_high = bool(pre_clamp_log > hi)
            ag["log_alpha"].clamp_(lo, hi)
            log_alpha_post = float(ag["log_alpha"].item())
        loss_alpha = float(loss_alpha_t.detach())
    else:
        log_alpha_post = float(ag["log_alpha"].detach().item())
    alpha_post = float(math.exp(log_alpha_post))
    base.soft_update(ag["q1t"], ag["q1"], float(cfg["tau"]))
    base.soft_update(ag["q2t"], ag["q2"], float(cfg["tau"]))
    ag["critic_updates"] += 1
    alpha_lr = float(ag["opt_alpha"].param_groups[0]["lr"]) if "opt_alpha" in ag else None
    return dict(loss_q=float(loss_q.detach()), loss_q1=float(lq1.detach()), loss_q2=float(lq2.detach()),
                loss_pi=float(loss_pi.detach()), loss_alpha=loss_alpha,
                loss_temperature=loss_alpha,
                grad_q=gn_q, grad_pi=gn_pi,
                alpha=alpha_post, alpha_pre=alpha_pre, log_alpha=log_alpha_post,
                log_alpha_pre=log_alpha_pre,
                alpha_clamp_low=clamped_low, alpha_clamp_high=clamped_high,
                alpha_bound_hit=bool(clamped_low or clamped_high),
                actual_alpha_lr=alpha_lr,
                alpha_min=alpha_lo, alpha_max=alpha_hi,
                entropy=float(ent.mean()), sac_target_entropy=float(htarget.mean()),
                entropy_gap=float((ent - htarget).mean()),
                mean_env_reward=float(r.mean()), mean_abs_env_reward=float(r.abs().mean()),
                mean_entropy_bonus=float((alpha * ent).mean()),
                entropy_regularization_term=float((alpha * ent).mean()),
                mean_bellman_target=float(tgt.mean()), mean_q1=float(q1.detach().mean()),
                mean_q2=float(q2.detach().mean()), q1_abs_mean=float(q1.detach().abs().mean()),
                q2_abs_mean=float(q2.detach().abs().mean()),
                q1_q2_abs_diff_mean=float((q1.detach() - q2.detach()).abs().mean()),
                q_value=float(qmin.detach().mean()),
                q_action_range=float(q_range(qmin, m)),
                Q_action_range=float(q_range(qmin, m)),
                critic_td_error=float((q1.detach() - tgt).abs().mean()),
                td_error_q1=float((q1.detach() - tgt).abs().mean()),
                td_error_q2=float((q2.detach() - tgt).abs().mean()),
                actor_max_prob=float(p.max(1).values.mean()),
                actor_max_probability=float(p.max(1).values.mean()),
                actor_logits_std=float(logits.std()),
                actor_logits_range=float((lm.max(1).values - lm.min(1).values).mean()),
                entropy_alpha=alpha_post,
                feasible_action_count_mean=float(k.mean()),
                feasible_action_count_min=float(k.min()),
                feasible_action_count_max=float(k.max()),
                sample_batch_size=sample_bs,
                critic_updates=ag["critic_updates"])
