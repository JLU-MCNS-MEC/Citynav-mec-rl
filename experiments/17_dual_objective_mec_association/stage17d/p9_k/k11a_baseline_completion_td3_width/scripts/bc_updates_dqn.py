#!/usr/bin/env python3
"""Standard DQN target/update for K11-A-DQN-B64-LR1e3-6000.

Exact same replay batch, loss, optimizer, gradient clip and target-sync logic as
historical updates_p9.dqn_update_p9 (DDQN-D3), except the next-state target:
    y_DQN = r + gamma*(1-done)*max_{a' feasible} Q_target(s', a')
No online network action selection. No Dueling/PER/NoisyNet/N-step-return change.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def shared_check_and_clip(params, loss):
    params = list(params)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return float(gn)


def q_range(q, m):
    ok = m > 0.5
    hi = q.masked_fill(~ok, -1e18).max(1).values
    lo = q.masked_fill(~ok, 1e18).min(1).values
    return torch.where(ok.any(1), hi - lo, torch.zeros_like(hi)).mean()


def standard_dqn_target(ag, bs2, bm2, br, bd, gamma=1.0):
    with torch.no_grad():
        live = (bd < 0.5) & (bm2.sum(1) > 0.5)
        q2_all = ag["qt"](bs2).masked_fill(bm2 < 0.5, -1e18)
        # Standard DQN: target network both selects and evaluates max feasible next action.
        nxt = q2_all.max(1).values
        return br + gamma * torch.where(live, nxt, torch.zeros_like(nxt))


def dqn_update_standard(ag, replay, device, gamma, cfg):
    assert gamma == 1.0, "K10 n-step replay sums undiscounted rewards"
    s, m, a, r, s2, m2, d = replay.sample(int(cfg["batch"]), device)
    tgt = standard_dqn_target(ag, s2, m2, r, d, gamma)
    qall = ag["q"](s)
    q = qall.gather(1, a[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(q, tgt)
    ag["opt"].zero_grad()
    gn = shared_check_and_clip(ag["q"].parameters(), loss)
    ag["opt"].step()
    ag["critic_updates"] += 1
    if ag["critic_updates"] % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict())
    return dict(loss_q=float(loss.detach()), grad_q=gn,
                critic_updates=ag["critic_updates"],
                target_updates=ag["critic_updates"] // int(cfg["target_sync_steps"]),
                mean_q=float(q.detach().mean()), mean_target_q=float(tgt.mean()),
                td_error=float((q.detach() - tgt).abs().mean()),
                q_action_range=float(q_range(qall.detach(), m)))
