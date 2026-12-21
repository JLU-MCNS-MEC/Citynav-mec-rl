#!/usr/bin/env python3
"""DQN target/update implementations for the comparison:
  standard : ordinary Q network + Standard DQN target max_a Q_target(s',a)
  ddqn     : ordinary Q network + Double DQN target (historical implementation)
  dueling  : Dueling Q network + Standard DQN target (NO Double mechanism)
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F

NEG_INF = -1e18


def dqn_target_standard(ag, bs2, bm2, br, bd, gamma=1.0):
    """Standard DQN: target network selects and evaluates next action.
    Returns br + gamma * max_{a feasible} Q_target(s2,a), zero bootstrap for
    terminal (bd>=0.5) or no feasible next action."""
    with torch.no_grad():
        live = (bd < 0.5) & (bm2.sum(1) > 0.5)
        q_next_all = ag["qt"](bs2)
        masked = q_next_all.masked_fill(bm2 < 0.5, NEG_INF)
        max_q = masked.max(1).values
        nxt = torch.where(bm2.sum(1) > 0.5, max_q, torch.zeros_like(max_q))
        return br + gamma * torch.where(live, nxt, torch.zeros_like(nxt))


def dqn_target_double(ag, bs2, bm2, br, bd, gamma=1.0):
    """Historical DDQN target (exact copy of updates_p9.dqn_target logic)."""
    with torch.no_grad():
        live = (bd < 0.5) & (bm2.sum(1) > 0.5)
        a_star = ag["q"](bs2).masked_fill(bm2 < 0.5, NEG_INF).argmax(1)
        nxt = ag["qt"](bs2).gather(1, a_star[:, None]).squeeze(1)
        return br + gamma * torch.where(live, nxt, torch.zeros_like(nxt))


def q_range(q, m):
    ok = m > 0.5
    hi = q.masked_fill(~ok, NEG_INF).max(1).values
    lo = q.masked_fill(~ok, -NEG_INF).min(1).values
    return torch.where(ok.any(1), hi - lo, torch.zeros_like(hi)).mean()


def check_and_clip(params, loss):
    params = list(params)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return float(gn)


def _q_stats(q):
    fin = q.reshape(-1)
    if fin.numel() == 0: return {}
    qs = torch.quantile(fin.float(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=fin.device))
    return {"q_mean": float(fin.mean()), "q_std": float(fin.std(unbiased=False)),
            "q_min": float(fin.min()), "q_max": float(fin.max()),
            "q_p05": float(qs[0]), "q_p25": float(qs[1]), "q_p50": float(qs[2]),
            "q_p75": float(qs[3]), "q_p95": float(qs[4])}


def dqn_update_comparison(ag, replay, device, gamma, cfg, target_mode, dueling=False):
    assert gamma == 1.0, "K10 n-step replay sums undiscounted rewards"
    s, m, a, r, s2, m2, d = replay.sample(int(cfg["batch"]), device)
    if target_mode == "standard":
        tgt = dqn_target_standard(ag, s2, m2, r, d, gamma)
    elif target_mode == "double":
        tgt = dqn_target_double(ag, s2, m2, r, d, gamma)
    else:
        raise ValueError(target_mode)
    qall = ag["q"](s)
    q = qall.gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(q, tgt)
    ag["opt"].zero_grad()
    gn = check_and_clip(ag["q"].parameters(), loss)
    ag["opt"].step()
    ag["critic_updates"] += 1
    if ag["critic_updates"] % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict())
    stats = dict(loss_q=float(loss.detach()), q_loss=float(loss.detach()),
                 grad_q=gn, critic_updates=int(ag["critic_updates"]),
                 target_updates=int(ag["critic_updates"] // int(cfg["target_sync_steps"])),
                 mean_q=float(q.detach().mean()), mean_target_q=float(tgt.mean()),
                 td_error=float((q.detach() - tgt).abs().mean()),
                 q_action_range=float(q_range(qall.detach(), m)))
    with torch.no_grad():
        qall_f = qall.detach()
        stats.update(_q_stats(qall_f))
        if dueling:
            v, adv = ag["q"].forward_components(s)
            v = v.squeeze(-1); adv = adv
            stats.update({
                "value_mean": float(v.mean()), "value_std": float(v.std(unbiased=False)),
                "value_min": float(v.min()), "value_max": float(v.max()),
                "advantage_mean": float(adv.mean()), "advantage_std": float(adv.std(unbiased=False)),
                "advantage_min": float(adv.min()), "advantage_max": float(adv.max()),
                "advantage_range_mean": float((adv.max(1).values - adv.min(1).values).mean()),
                "advantage_abs_mean": float(adv.abs().mean()),
            })
    return stats
