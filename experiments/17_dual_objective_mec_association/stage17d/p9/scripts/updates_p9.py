"""P9 isolated updates. Historical P6/P7/P8 code is not modified."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import train17c as base

def act_p9(algo, ag, s, mask, device, rng, ep, explore=True):
    from train_p7 import act
    if not np.any(np.asarray(mask) > 0.5):
        return None, None, None
    return act(algo, ag, s, mask, device, rng, ep, explore=explore)

def make_agents_p9(algo, device, cfg, dim):
    from train_p7 import make_agents
    ag = make_agents(algo, device, cfg, dim)
    ag["critic_updates"] = 0
    if algo == "sac":
        with torch.no_grad():
            ag["log_alpha"].fill_(math.log(cfg["sac_alpha_init"]))
        # The P7 fixed negative target is unused by the P8 update.
        ag.pop("target_entropy", None)
    return ag

def dqn_target(ag, bs2, bm2, br, bd, gamma=1.0):
    with torch.no_grad():
        live = (bd < 0.5) & (bm2.sum(1) > 0.5)
        a_star = ag["q"](bs2).masked_fill(bm2 < 0.5, -1e18).argmax(1)
        nxt = ag["qt"](bs2).gather(1, a_star[:, None]).squeeze(1)
        return br + gamma * torch.where(live, nxt, torch.zeros_like(nxt))

def q_range(q, m):
    ok = m > 0.5
    hi = q.masked_fill(~ok, -1e18).max(1).values
    lo = q.masked_fill(~ok, 1e18).min(1).values
    return torch.where(ok.any(1), hi-lo, torch.zeros_like(hi)).mean()

def check_and_clip(params, loss):
    params = list(params)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return float(gn)

def dqn_update_p9(ag, replay, device, gamma, cfg):
    assert gamma == 1.0, "P6 n-step replay sums undiscounted rewards"
    s,m,a,r,s2,m2,d = replay.sample(int(cfg["batch"]), device)
    tgt = dqn_target(ag,s2,m2,r,d,gamma)
    qall = ag["q"](s)
    q = qall.gather(1,a[:,None]).squeeze(1)
    loss = F.smooth_l1_loss(q,tgt)
    ag["opt"].zero_grad()
    gn = check_and_clip(ag["q"].parameters(),loss)
    ag["opt"].step()
    ag["critic_updates"] += 1
    if ag["critic_updates"] % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict())
    return dict(loss_q=float(loss.detach()), grad_q=gn,
                critic_updates=ag["critic_updates"],
                target_updates=ag["critic_updates"]//int(cfg["target_sync_steps"]),
                mean_q=float(q.detach().mean()), mean_target_q=float(tgt.mean()),
                td_error=float((q.detach()-tgt).abs().mean()),
                q_action_range=float(q_range(qall.detach(),m)))

def sac_update_p9(ag,replay,device,gamma,cfg):
    s,m,a,r,s2,m2,d = replay.sample(int(cfg["batch"]),device)
    alpha = ag["log_alpha"].detach().exp()
    with torch.no_grad():
        logits2,_ = ag["ac"](s2)
        p2 = base.masked_softmax(logits2,m2)
        logp2 = torch.log(p2+1e-12)
        qmin2 = torch.min(ag["q1t"](s2),ag["q2t"](s2))
        live = (d < 0.5) & (m2.sum(1)>0.5)
        v2 = (p2*(qmin2-alpha*logp2)).sum(1)
        tgt = r+gamma*torch.where(live,v2,torch.zeros_like(v2))
    q1=ag["q1"](s).gather(1,a[:,None]).squeeze(1)
    q2=ag["q2"](s).gather(1,a[:,None]).squeeze(1)
    loss_q=F.smooth_l1_loss(q1,tgt)+F.smooth_l1_loss(q2,tgt)
    ag["opt_q"].zero_grad()
    gn_q=check_and_clip(list(ag["q1"].parameters())+list(ag["q2"].parameters()),loss_q)
    ag["opt_q"].step()
    logits,_=ag["ac"](s)
    p=base.masked_softmax(logits,m)
    logp=torch.log(p+1e-12)
    with torch.no_grad():
        qmin=torch.min(ag["q1"](s),ag["q2"](s))
    loss_pi=(p*(alpha*logp-qmin)).sum(1).mean()
    ag["opt_pi"].zero_grad()
    gn_pi=check_and_clip(ag["ac"].parameters(),loss_pi)
    ag["opt_pi"].step()
    with torch.no_grad():
        logits,_=ag["ac"](s)
        p=base.masked_softmax(logits,m)
        ent=-(p*torch.log(p+1e-12)).sum(1)
        k=m.sum(1)
        htarget=float(cfg["sac_eta"])*torch.log(k.clamp(min=1))
        valid=k>1.5
    # Correct sign: entropy above target decreases alpha; below increases it.
    if valid.any() and cfg["sac_auto_alpha"]:
        loss_alpha=(ag["log_alpha"]*(ent-htarget))[valid].mean()
        ag["opt_alpha"].zero_grad()
        loss_alpha.backward()
        ag["opt_alpha"].step()
        with torch.no_grad():
            ag["log_alpha"].clamp_(math.log(cfg["sac_alpha_min"]),
                                   math.log(cfg["sac_alpha_max"]))
    base.soft_update(ag["q1t"],ag["q1"],float(cfg["tau"]))
    base.soft_update(ag["q2t"],ag["q2"],float(cfg["tau"]))
    ag["critic_updates"]+=1
    return dict(loss_q=float(loss_q.detach()),loss_pi=float(loss_pi.detach()),
                grad_q=gn_q,grad_pi=gn_pi,alpha=float(ag["log_alpha"].detach().exp()),
                entropy=float(ent.mean()),sac_target_entropy=float(htarget.mean()),
                mean_env_reward=float(r.mean()),mean_abs_env_reward=float(r.abs().mean()),
                mean_entropy_bonus=float((alpha*ent).mean()),
                mean_bellman_target=float(tgt.mean()),mean_q1=float(q1.detach().mean()),
                mean_q2=float(q2.detach().mean()),q_action_range=float(q_range(qmin,m)),
                critic_td_error=float((q1.detach()-tgt).abs().mean()),
                actor_max_prob=float(p.max(1).values.mean()),critic_updates=ag["critic_updates"])

def ppo_update_p9(ag, buf, device, cfg, gamma=1.0, gae_lambda=0.99):
    rows = buf.rows
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32,
                        device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32,
                        device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long,
                        device=device)
    R = np.asarray([r[3] for r in rows], np.float32)
    TERM = np.asarray([1.0 if r[4] else 0.0 for r in rows], np.float32)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32,
                           device=device)
    VAL = np.asarray([r[7] for r in rows], np.float32)
    # episode chunks (rollout updates only at episode boundaries)
    chunks, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i - 1][4] or rows[i - 1][5]:
            chunks.append((start, i))
            start = i
    adv = np.zeros(len(rows), np.float32)
    for a0, a1 in chunks:
        last_gae = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            if TERM[t] > 0.5:
                v_next = 0.0
            elif t == a1 - 1:
                s2 = torch.as_tensor(rows[t][8][None], dtype=torch.float32,
                                     device=device)
                with torch.no_grad():
                    _, v_next = ag["ac"](s2)
                v_next = float(v_next[0])
            else:
                v_next = float(VAL[t + 1])
            delta = R[t] + gamma * (1 - TERM[t]) * v_next - float(VAL[t])
            last_gae = delta + gamma * gae_lambda * (1 - TERM[t]) * last_gae
            adv[t] = last_gae
    if not (np.isfinite(R).all() and np.isfinite(VAL).all()
            and np.isfinite(LOGP.cpu().numpy()).all()
            and np.isfinite(adv).all()):
        raise FloatingPointError('nonfinite PPO rollout')
    if not np.isfinite(adv + VAL).all():
        raise FloatingPointError('nonfinite PPO return')
    returns = torch.as_tensor(adv + VAL, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
    adv_t = torch.clamp(adv_t, -10.0, 10.0)
    if not torch.isfinite(adv_t).all():
        raise FloatingPointError('nonfinite normalized advantage')
    n = len(rows)
    mb = int(cfg.get("ppo_minibatch", 128))
    last = {}
    for epoch in range(int(cfg.get("ppo_epochs", 4))):
        perm = torch.randperm(n, device=device)
        kls, losses = [], []
        for i in range(0, n, mb):
            idx = perm[i:i + mb]
            logits, val = ag["ac"](S[idx])
            p = base.masked_softmax(logits, M[idx])
            logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
            ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 1 - float(cfg.get("ppo_clip", 0.2)),
                                1 + float(cfg.get("ppo_clip", 0.2))) * adv_t[idx]
            ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
            loss_pi = -torch.min(surr1, surr2).mean() \
                - float(cfg.get("ppo_entropy", 0.01)) * ent
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite PPO loss or gradient')
            ag["opt"].zero_grad(); loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            if not np.isfinite(gn):
                ag["opt"].zero_grad()
                continue
            torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
            ag["opt"].step()
            with torch.no_grad():
                kl = ((ratio - 1) - torch.log(ratio)).mean()
                clip_frac = ((ratio - 1).abs()
                             > float(cfg.get("ppo_clip", 0.2))).float().mean()
            kls.append(float(kl)); losses.append(float(loss.detach()))
            last = {"loss_pi": float(loss_pi.detach()),
                    "loss_v": float(loss_v.detach()),
                    "grad_pi": float(gn),
                    "approx_kl": float(kl),
                    "clip_frac": float(clip_frac),
                    "policy_entropy": float(ent.detach())}
        if float(np.mean(kls)) > 1.5 * float(cfg.get("ppo_target_kl", 0.02)):
            last["ppo_epochs_done"] = epoch + 1
            break
        last["ppo_epochs_done"] = epoch + 1
    buf.clear()
    return last
