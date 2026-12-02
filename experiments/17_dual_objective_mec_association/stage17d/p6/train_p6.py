#!/usr/bin/env python3
"""Stage 17-P6 trainer (initial implementation).

Reuses the Stage-17 env/agents/replay from train17c but changes the training
mechanics:
  * episode-based epsilon over the fixed 4,000-episode horizon;
  * episode-linear learning-rate decay;
  * Double-DQN + 5-step returns (DQN);
  * 2,048-step PPO rollouts (mini-batch 128, 4 epochs, entropy 0.01,
    target-KL early stop);
  * potential-based reward shaping (R0/R1 now; R2-R4 require predictors).

Checkpoints include optimizers, replay, RNG and task pointer. No Val-Seen
labels are used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for p in [HERE,
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from potentials import phi_from_config  # noqa: E402

INIT_LR = {"dqn": 1e-4, "ddpg": 3e-4, "td3": 3e-4, "sac": 3e-4, "ppo": 3e-4}
FINAL_LR = {"dqn": 3e-5, "ddpg": 1e-4, "td3": 1e-4, "sac": 1e-4, "ppo": 1e-4}
NSTEP = 5
# The schedule is always defined over the formal 4,000-episode horizon, even
# when a screening run stops at 1,000 episodes.
SCHEDULE_EPISODES = 4000


def epsilon(ep: int, total: int = 4000) -> float:
    return max(0.05, 1.0 - 0.95 * (ep - 1) / max(total - 1, 1))


def set_lr(ag, algo: str, ep: int, total: int) -> float:
    frac = (ep - 1) / max(total - 1, 1)
    lr = INIT_LR[algo] + (FINAL_LR[algo] - INIT_LR[algo]) * frac
    for k, opt in ag.items():
        if k.startswith("opt") and k != "opt_alpha":
            for g in opt.param_groups:
                g["lr"] = lr
    if "opt_alpha" in ag:
        for g in ag["opt_alpha"].param_groups:
            g["lr"] = 3e-4
    return lr


def act_p6(algo, ag, s, mask, device, rng, ep, total, explore=True):
    st = torch.as_tensor(s[None], device=device)
    mk = torch.as_tensor(mask[None], device=device)
    eps = epsilon(ep, total)
    with torch.no_grad():
        if algo == "dqn":
            if explore and rng.random() < eps:
                return base.uniform_feasible(mask, rng), None, None
            return base.masked_argmax(ag["q"](st)[0].cpu().numpy(), mask), None, None
        if algo == "ppo":
            logits, val = ag["ac"](st)
            p = base.masked_softmax(logits, mk)
            if float(p.sum()) < 1e-12:
                return None, None, None
            if not explore:
                return int(p[0].argmax()), None, float(val[0])
            a = int(torch.multinomial(p[0], 1).item())
            return a, float(torch.log(p[0, a] + 1e-12)), float(val[0])
        if algo in ("td3", "ddpg"):
            if explore and rng.random() < eps:
                return base.uniform_feasible(mask, rng), None, None
            logits, _ = ag["pi"](st)
            return base.masked_argmax(logits[0].cpu().numpy(), mask), None, None
        logits, _ = ag["ac"](st)
        p = base.masked_softmax(logits, mk)
        if float(p.sum()) < 1e-12:
            return None, None, None
        if not explore:
            return int(p[0].argmax()), None, None
        return int(torch.multinomial(p[0], 1).item()), None, None


class NStepReplay:
    def __init__(self, n: int, replay):
        self.n = n
        self.replay = replay
        self.buf = deque()

    def add(self, s, m, a, r, terminal, s2, m2):
        self.buf.append((s, m, a, r, s2, m2))
        if terminal:
            while self.buf:
                rsum = sum(x[3] for x in self.buf)
                first, last = self.buf[0], self.buf[-1]
                self.replay.add(first[0], first[1], first[2], rsum,
                                last[4], last[5], 1.0)
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            rsum = sum(x[3] for x in list(self.buf)[:self.n])
            first = self.buf[0]
            last = list(self.buf)[self.n - 1]
            self.replay.add(first[0], first[1], first[2], rsum,
                            last[4], last[5], 0.0)
            self.buf.popleft()

    def flush(self, terminal: bool):
        while self.buf:
            rsum = sum(x[3] for x in self.buf)
            first, last = self.buf[0], self.buf[-1]
            self.replay.add(first[0], first[1], first[2], rsum,
                            last[4], last[5], 1.0 if terminal else 0.0)
            self.buf.popleft()


def dqn_update_p6(ag, replay, device, gamma, total_steps, cfg):
    bs, bm, ba, br, bs2, bm2, bd = replay.sample(int(cfg["batch"]), device)
    with torch.no_grad():
        q_online = ag["q"](bs2)
        a_star = base.masked_argmax_batch(q_online, bm2) \
            if hasattr(base, "masked_argmax_batch") else None
        if a_star is None:
            masked = q_online.masked_fill(bm2 < 0.5, -1e18)
            a_star = masked.argmax(1)
        q_next = ag["qt"](bs2).gather(1, a_star[:, None]).squeeze(1)
        tgt = br + gamma * (1 - bd) * q_next
    qv = ag["q"](bs).gather(1, ba[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(qv, tgt)
    ag["opt"].zero_grad(); loss.backward()
    gn_pre = base.grad_norm(ag["q"].parameters())
    nn_grad = torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), 1.0)
    ag["opt"].step()
    if int(total_steps) % int(cfg["target_sync_steps"]) == 0:
        ag["qt"].load_state_dict(ag["q"].state_dict())
    return {"loss_q": float(loss.detach()), "grad_q": float(gn_pre),
            "grad_clip": float(nn_grad), "td_error": float((qv - tgt).abs().mean()),
            "mean_q": float(qv.mean()), "mean_target_q": float(tgt.mean())}


class PPOBuffer:
    def __init__(self):
        self.rows = []

    def add(self, s, m, a, r, terminal, trunc, logp, value, s2, m2):
        self.rows.append((s, m, a, r, terminal, trunc, logp, value, s2, m2))

    def __len__(self):
        return len(self.rows)

    def clear(self):
        self.rows = []


def ppo_update_p6(ag, buf, device, cfg, gamma=1.0, gae_lambda=0.95):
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
        buf.clear()
        return {"ppo_skipped_nonfinite": 1}
    returns = torch.as_tensor(np.nan_to_num(adv + VAL), dtype=torch.float32,
                              device=device)
    adv_t = torch.as_tensor(np.nan_to_num(adv), dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    adv_t = torch.nan_to_num(torch.clamp(adv_t, -10.0, 10.0))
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
                ag["opt"].zero_grad()
                continue
            ag["opt"].zero_grad(); loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            if not np.isfinite(gn):
                ag["opt"].zero_grad()
                continue
            torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
            ag["opt"].step()
            with torch.no_grad():
                kl = (LOGP[idx] - logp).mean()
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


def save_p6(path, algo, ag, cfg, env_cfg, episode, global_step, state,
            replay=None, ppo_buf=None, best=None):
    d = {
        "p6": True, "algorithm": algo, "episode": episode,
        "global_step": global_step, "config": cfg,
        "policy": base.policy_state(algo, ag),
        "optimizers": base.optimizer_state(algo, ag),
        "state": state, "best": best,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "environment": {"d_max_ms": env_cfg.d_max_ms,
                        "battery_j": env_cfg.task_energy_budget_j},
    }
    if replay is not None:
        d["replay"] = {
            "s": replay.s[:replay.size].copy(), "m": replay.m[:replay.size].copy(),
            "a": replay.a[:replay.size].copy(), "r": replay.r[:replay.size].copy(),
            "s2": replay.s2[:replay.size].copy(), "m2": replay.m2[:replay.size].copy(),
            "d": replay.d[:replay.size].copy(), "size": replay.size,
            "ptr": replay.ptr, "rng": replay.rng.bit_generator.state,
        }
    if ppo_buf is not None:
        d["ppo_rows"] = len(ppo_buf.rows)
        d["ppo_buffer"] = list(ppo_buf.rows)
    torch.save(d, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["dqn", "ddpg", "td3", "sac", "ppo"],
                    required=True)
    ap.add_argument("--reward", choices=["R0", "R1", "R2", "R3", "R4"],
                    default="R0")
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    ap.add_argument("--train-config", default=str(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    ap.add_argument("--reward-config", default="")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed,
                               "eval_every": args.eval_every},
                              Path(args.train_config))
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.01,
                "ppo_target_kl": 0.02})
    reward_cfg = {"kind": args.reward, "beta": 1.0, "omega": 0.5}
    if args.reward_config:
        reward_cfg.update(json.loads(Path(args.reward_config).read_text()))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    pool = base.load_pool("p4", args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256),
                    "checkpoints": dict(pool.checkpoints),
                    "flops": dict(pool.flops), "quality": dict(pool.quality)}
    env_cfg = base.load_config(args.config)
    sp = splits()
    train_tasks, dev60, dev300 = sp["train"], sp["dev60"], sp["dev300"]
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), env_cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=env_cfg.max_steps)
    reward = base.DualObjectiveRewardR1(
        base.RewardConfigR1(1.0, 0.5), env_cfg.d_max_ms, env_cfg.max_steps)
    ag = base.make_agents(args.algorithm, args.device, cfg)
    replay = base.Replay17(base.STATE17_DIM, base.N_ACT,
                           int(cfg["replay_cap"]), int(cfg["seed"]))
    nstep = NStepReplay(NSTEP, replay) if args.algorithm == "dqn" else None
    ppo_buf = PPOBuffer() if args.algorithm == "ppo" else None
    rng = np.random.default_rng(int(cfg["seed"]))
    perm_rng = np.random.default_rng(int(cfg["seed"]))
    perm = perm_rng.permutation(len(train_tasks))
    ptr = cycle = 0
    total_steps = 0
    start_ep = 0
    best = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not ck.get("p6"):
            raise SystemExit("not a P6 checkpoint")
        for k, v in ck["policy"].items():
            if k in ag:
                ag[k].load_state_dict(v)
        for k, v in ck["optimizers"].items():
            if k in ag:
                ag[k].load_state_dict(v)
        st = ck.get("state", {})
        if st.get("perm"):
            perm = np.asarray(st["perm"], np.int64)
            ptr = int(st.get("ptr", 0)); cycle = int(st.get("cycle", 0))
            perm_rng.bit_generator.state = st["perm_rng"]
            rng.bit_generator.state = st["np_rng"]
        total_steps = int(ck.get("global_step", 0))
        start_ep = int(ck.get("episode", 0))
        best = ck.get("best")
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"])
        if "numpy_rng" in ck:
            np.random.set_state(ck["numpy_rng"])
        if "python_rng" in ck:
            random.setstate(ck["python_rng"])
        if args.algorithm != "ppo" and "replay" in ck:
            rp = ck["replay"]
            n = int(rp["size"])
            replay.s[:n] = rp["s"]; replay.m[:n] = rp["m"]
            replay.a[:n] = rp["a"]; replay.r[:n] = rp["r"]
            replay.s2[:n] = rp["s2"]; replay.m2[:n] = rp["m2"]
            replay.d[:n] = rp["d"]; replay.size = n; replay.ptr = int(rp["ptr"])
            replay.rng.bit_generator.state = rp["rng"]
        if args.algorithm == "ppo":
            ppo_buf.rows = list(ck.get("ppo_buffer", []))
        print(f"[resume] {args.resume} episode={start_ep} step={total_steps}",
              flush=True)
    hist = (out / "history.jsonl").open("a")
    devp = (out / "dev.jsonl").open("a")
    conv = (out / "convergence.jsonl").open("a")
    t0 = time.time()
    last_metrics = {}
    for ep in range(start_ep + 1, args.episodes + 1):
        lr = set_lr(ag, args.algorithm, ep, SCHEDULE_EPISODES)
        if ptr >= len(perm):
            perm = perm_rng.permutation(len(train_tasks)); ptr = 0; cycle += 1
        task = train_tasks[int(perm[ptr])]; ptr += 1
        env.start(task); reward.reset(env)
        s, meta = base.build_state17(env, env_cfg)
        phi = phi_from_config(env, reward_cfg)
        phi0 = phi
        done, ep_r, ep_rb = False, 0.0, 0.0
        ep_steps = 0
        while not done:
            a, logp, val = act_p6(args.algorithm, ag, s, meta["feasible_mec_mask"],
                                  args.device, rng, ep, SCHEDULE_EPISODES) \
                if args.algorithm == "dqn" else \
                act_p6(args.algorithm, ag, s, meta["feasible_mec_mask"],
                       args.device, rng, ep, SCHEDULE_EPISODES)
            if a is None:
                _, done, info = env.step(None)
                sig = reward.step(env, info, done)
                ep_rb += sig.total_training_reward
                ep_r += sig.total_training_reward - reward_cfg["beta"] * phi
                done = True
                break
            _, done, info = env.step(a)
            sig = reward.step(env, info, done)
            ep_rb += sig.total_training_reward
            s2, meta2 = base.build_state17(env, env_cfg)
            terminal = bool(done and env.failure != "step_cap")
            phi2 = 0.0 if done else phi_from_config(env, reward_cfg)
            shaped = sig.total_training_reward + reward_cfg["beta"] * (phi2 - phi)
            ep_r += shaped
            ep_steps += 1
            if args.algorithm == "dqn":
                nstep.add(s, meta["feasible_mec_mask"], a, shaped, terminal,
                          s2, meta2["feasible_mec_mask"])
                if replay.size >= int(cfg["warmup"]):
                    last_metrics = dqn_update_p6(
                        ag, replay, args.device, float(cfg["gamma"]),
                        total_steps, cfg)
            elif args.algorithm == "ppo":
                ppo_buf.add(s, meta["feasible_mec_mask"], a, shaped, terminal,
                            bool(done and env.failure == "step_cap"),
                            logp, val, s2, meta2["feasible_mec_mask"])
            else:
                replay.add(s, meta["feasible_mec_mask"], a, shaped, s2,
                           meta2["feasible_mec_mask"],
                           float(1.0 if terminal else 0.0))
                if replay.size >= int(cfg["warmup"]):
                    last_metrics = base.update_offpolicy(
                        args.algorithm, ag, replay, args.device,
                        float(cfg["gamma"]), total_steps, cfg)
            s, meta, phi = s2, meta2, phi2
            total_steps += 1
        if args.algorithm == "dqn":
            nstep.flush(terminal=bool(done and env.failure != "step_cap"))
        if args.algorithm == "ppo" and len(ppo_buf) >= 2048:
            last_metrics = ppo_update_p6(ag, ppo_buf, args.device, cfg,
                                         float(cfg["gamma"]))
        expert_sel = {k: 0 for k in ("small", "medium", "ts", "tm", "large")}
        for i, v in enumerate(env.model_selection):
            expert_sel[env.nodes[i]["model_type"]] += int(v)
        rec = {"episode": ep, "reward": ep_r, "reward_base": ep_rb,
               "phi_start": phi0, "phi_end": 0.0,
               "shaping_sum": ep_r - ep_rb,
               "success": bool(env.success), "map": task.get("map"),
               "expert_selection": expert_sel, "failure": env.failure,
               "steps": int(env.step_idx), "d_sum_ms": float(env.cumulative_coll_latency_ms),
               "energy_j": float(env.cumulative_energy_j), "lr": lr,
               "epsilon": epsilon(ep, SCHEDULE_EPISODES) if args.algorithm in ("dqn", "ddpg", "td3") else None,
               "total_steps": total_steps, "replay_size": replay.size,
               **{k: last_metrics.get(k) for k in (
                   "loss_q", "grad_q", "grad_clip", "td_error", "mean_q",
                   "mean_target_q", "loss_pi", "loss_v", "grad_pi",
                   "approx_kl", "clip_frac", "policy_entropy", "entropy",
                   "alpha", "ppo_epochs_done")},
               "elapsed_sec": round(time.time() - t0, 1)}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        state = {"perm": perm.tolist(), "ptr": ptr, "cycle": cycle,
                 "perm_rng": perm_rng.bit_generator.state,
                 "np_rng": rng.bit_generator.state,
                 "total_steps": total_steps}
        if ep % 100 == 0 or args.smoke:
            save_p6(out / "last.pt", args.algorithm, ag, cfg, env_cfg, ep,
                    total_steps, state, replay, ppo_buf, best)
        if cfg["eval_every"] and ep % int(cfg["eval_every"]) == 0:
            d = base.evaluate(args.algorithm, ag, env, dev60, args.device, n=60)
            score = base.dev_score(d["sr"], d["d_sum_ms"], 1.0, 0.5,
                                   env_cfg.d_max_ms, env_cfg.max_steps)
            d["score"] = score
            d["episode"] = ep
            devp.write(json.dumps(d) + "\n"); devp.flush()
            if best is None or score > best:
                best = score
                save_p6(out / "best.pt", args.algorithm, ag, cfg, env_cfg, ep,
                        total_steps, state, replay, ppo_buf, best)
            if ep % 500 == 0:
                d3 = base.evaluate(args.algorithm, ag, env, dev300, args.device, n=300)
                conv.write(json.dumps({"episode": ep, "dev300": d3,
                                       "dev60": d, "score": score}) + "\n")
                conv.flush()
        print(f"[{args.algorithm}/{args.reward}] ep {ep} R={ep_r:.4f} "
              f"base={ep_rb:.4f} SR={int(env.success)} steps={env.step_idx} "
              f"lr={lr:.2e} eps={epsilon(ep, SCHEDULE_EPISODES):.3f}", flush=True)
        if args.smoke and ep >= args.episodes:
            break


if __name__ == "__main__":
    main()
