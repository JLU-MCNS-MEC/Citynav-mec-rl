#!/usr/bin/env python3
"""SAC update for K11-A SAC entropy sensitivity.

Numerically identical SAC update to updates_p9.sac_update_p9 (same replay batch,
same target/v2, same loss_q=F.smooth_l1_loss(q1,tgt)+F.smooth_l1_loss(q2,tgt),
same loss_pi=(p*(alpha*logp-qmin)).sum(1).mean(), same temperature loss
loss_alpha=(log_alpha*(ent-htarget)).mean() with htarget=sac_eta*log(K_t),
same clamp [log(alpha_min),log(alpha_max)], same soft target updates, same
grad clip 1.0). Only additional scalar diagnostic fields are returned.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import train17c as base
from updates_p9 import q_range, check_and_clip


def sac_update_diag(ag, replay, device, gamma, cfg):
    s, m, a, r, s2, m2, d = replay.sample(int(cfg["batch"]), device)
    alpha_pre = float(ag["log_alpha"].detach().exp())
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
    if valid.any() and cfg["sac_auto_alpha"]:
        loss_alpha_t = (ag["log_alpha"] * (ent - htarget))[valid].mean()
        ag["opt_alpha"].zero_grad()
        loss_alpha_t.backward()
        ag["opt_alpha"].step()
        with torch.no_grad():
            # pre-clamp value determines whether bounds were hit
            pre_clamp = float(ag["log_alpha"].item())
            lo = math.log(float(cfg["sac_alpha_min"])); hi = math.log(float(cfg["sac_alpha_max"]))
            clamped_low = bool(pre_clamp < lo)
            clamped_high = bool(pre_clamp > hi)
            ag["log_alpha"].clamp_(lo, hi)
        loss_alpha = float(loss_alpha_t.detach())
    base.soft_update(ag["q1t"], ag["q1"], float(cfg["tau"]))
    base.soft_update(ag["q2t"], ag["q2"], float(cfg["tau"]))
    ag["critic_updates"] += 1
    return dict(loss_q=float(loss_q.detach()), loss_q1=float(lq1.detach()), loss_q2=float(lq2.detach()),
                loss_pi=float(loss_pi.detach()), loss_alpha=loss_alpha,
                loss_temperature=loss_alpha,
                grad_q=gn_q, grad_pi=gn_pi,
                alpha=float(ag["log_alpha"].detach().exp()), alpha_pre=alpha_pre,
                alpha_clamp_low=clamped_low, alpha_clamp_high=clamped_high,
                alpha_bound_hit=bool(clamped_low or clamped_high),
                entropy=float(ent.mean()), sac_target_entropy=float(htarget.mean()),
                mean_env_reward=float(r.mean()), mean_abs_env_reward=float(r.abs().mean()),
                mean_entropy_bonus=float((alpha * ent).mean()),
                mean_bellman_target=float(tgt.mean()), mean_q1=float(q1.detach().mean()),
                mean_q2=float(q2.detach().mean()), q1_abs_mean=float(q1.detach().abs().mean()),
                q2_abs_mean=float(q2.detach().abs().mean()),
                q_action_range=float(q_range(qmin, m)),
                critic_td_error=float((q1.detach() - tgt).abs().mean()),
                td_error_q1=float((q1.detach() - tgt).abs().mean()),
                td_error_q2=float((q2.detach() - tgt).abs().mean()),
                actor_max_prob=float(p.max(1).values.mean()),
                actor_logits_std=float(logits.std()),
                actor_logits_range=float((lm.max(1).values - lm.min(1).values).mean()),
                feasible_action_count_mean=float(k.mean()),
                feasible_action_count_min=float(k.min()),
                feasible_action_count_max=float(k.max()),
                critic_updates=ag["critic_updates"])
