#!/usr/bin/env python3
"""P7 small-scale trainer (DQN/PPO, S0/S1/S2, no potential shaping).

Fixes relative to P6:
  * every episode end (including the 200-step cap) is terminal, no bootstrap;
  * n-step windows/GAE never cross a task;
  * replay rows and updates must be finite; a non-finite event saves a
    diagnostic and stops the run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for p in [HERE,
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7/p7c"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from nets17 import ActorCritic17, QNet17  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from state_p7 import build_s1, build_s2  # noqa: E402
from train_p6 import (NStepReplay, PPOBuffer, dqn_update_p6,  # noqa: E402
                      ppo_update_p6, epsilon)

SCHEDULE = 4000


def make_agents(algo, device, cfg, state_dim):
    hidden = int(cfg["hidden"])
    lr = float(cfg["lr_actor"])
    if algo == "dqn":
        q = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        qt = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        qt.load_state_dict(q.state_dict())
        return {"q": q, "qt": qt,
                "opt": torch.optim.Adam(q.parameters(), lr=float(cfg["lr_dqn"]))}
    if algo == "ppo":
        ac = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        return {"ac": ac, "opt": torch.optim.Adam(ac.parameters(), lr=lr)}
    if algo == "td3":
        q1 = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q2 = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q1t = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q2t = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        pi = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        pit = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t,
                "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr)}
    if algo == "ddpg":
        q = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        qt = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        qt.load_state_dict(q.state_dict())
        pi = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        pit = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q": q, "qt": qt, "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(q.parameters(), lr=lr),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr)}
    if algo == "sac":
        q1 = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q2 = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q1t = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q2t = QNet17(state_dim=state_dim, hidden=hidden).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        ac = ActorCritic17(state_dim=state_dim, hidden=hidden).to(device)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "ac": ac,
                "log_alpha": log_alpha,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr),
                "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr),
                "opt_alpha": torch.optim.Adam([log_alpha], lr=lr),
                "target_entropy": -0.5 * math.log(base.N_ACT)}
    raise ValueError(algo)


def state_of(env, cfg, space):
    if space == "S0":
        s, meta = base.build_state17(env, cfg)
        return s, meta
    mask = env.masks()["feasible_mec_mask"]
    s = build_s1(env) if space == "S1" else build_s2(env)
    return s, {"feasible_mec_mask": mask}


def act(algo, ag, s, mask, device, rng, ep, explore=True):
    if algo in ("ppo", "sac"):
        return base.act_policy(algo, ag, s, mask, device, rng,
                               explore=explore, total_steps=10**9)
    with torch.no_grad():
        if explore and rng.random() < epsilon(ep, SCHEDULE):
            return base.uniform_feasible(mask, rng), None, None
        st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
        if algo == "dqn":
            logits = ag["q"](st)[0].cpu().numpy()
        else:
            logits = ag["pi"](st)[0][0].cpu().numpy()
        return base.masked_argmax(logits, mask), None, None


def evaluate(algo, ag, env, tasks, cfg, space, device):
    rows = []
    for t in tasks:
        env.start(t); s, meta = state_of(env, cfg, space)
        done, steps, total = False, 0, 0.0
        reward = base.DualObjectiveRewardR1(base.RewardConfigR1(1.0, 0.5),
                                            cfg.d_max_ms, cfg.max_steps)
        reward.reset(env)
        while not done:
            a, _, _ = act(algo, ag, s, meta["feasible_mec_mask"], device,
                          np.random.default_rng(0), 1, explore=False)
            if a is None:
                _, done, info = env.step(None)
            else:
                _, done, info = env.step(a)
            r = reward.step(env, info, done)
            total += r.total_training_reward
            steps += 1
            if not done:
                s, meta = state_of(env, cfg, space)
        rows.append({"task_index": int(t["index"]), "success": bool(env.success),
                     "reward": total, "steps": int(env.step_idx),
                     "d_sum_ms": float(env.cumulative_coll_latency_ms)})
    return {"n": len(rows), "sr": float(np.mean([r["success"] for r in rows])),
            "reward": float(np.mean([r["reward"] for r in rows])),
            "delay_ms": float(np.mean([r["d_sum_ms"] for r in rows])),
            "steps": float(np.mean([r["steps"] for r in rows]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["dqn", "ddpg", "td3", "sac", "ppo"], required=True)
    ap.add_argument("--space", choices=["S0", "S1", "S2"], required=True)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=50)
    args = ap.parse_args()
    cfg = base.resolve_config({"episodes": args.episodes, "seed": args.seed,
                               "eval_every": args.eval_every},
                              Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.01,
                "ppo_target_kl": 0.02})
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = base.load_pool("p4", args.device)
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256)}
    env_cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    all_tasks = splits()["train"]
    fixed = all_tasks[:args.tasks]
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), env_cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    dim = 127 if args.space == "S0" else (53 if args.space == "S1" else 60)
    ag = make_agents(args.algorithm, args.device, cfg, dim)
    replay = base.Replay17(dim, base.N_ACT, int(cfg["replay_cap"]), args.seed)
    nstep = NStepReplay(5, replay) if args.algorithm == "dqn" else None
    ppo_buf = PPOBuffer() if args.algorithm == "ppo" else None
    rng = np.random.default_rng(args.seed)
    reward = base.DualObjectiveRewardR1(base.RewardConfigR1(1.0, 0.5),
                                        env_cfg.d_max_ms, env_cfg.max_steps)
    hist = (out / "history.jsonl").open("w")
    devp = (out / "dev.jsonl").open("w")
    total_steps = 0
    for ep in range(1, args.episodes + 1):
        # schedules follow the 4000-episode plan
        frac = (ep - 1) / (SCHEDULE - 1)
        lo = 1e-4 if args.algorithm == "dqn" else 3e-4
        hi = 3e-5 if args.algorithm == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups:
                    g["lr"] = lo + (hi - lo) * frac
        task = fixed[(ep - 1) % len(fixed)]
        env.start(task); reward.reset(env); s, meta = state_of(env, env_cfg, args.space)
        done, ep_r = False, 0.0
        while not done:
            a, logp, val = act(args.algorithm, ag, s, meta["feasible_mec_mask"],
                               args.device, rng, ep)
            if a is None:
                _, done, info = env.step(None)
                sig = reward.step(env, info, done); ep_r += sig.total_training_reward
                break
            _, done, info = env.step(a)
            sig = reward.step(env, info, done)
            ep_r += sig.total_training_reward
            s2, meta2 = state_of(env, env_cfg, args.space)
            # EVERY episode end is terminal, including step_cap
            if args.algorithm == "dqn":
                nstep.add(s, meta["feasible_mec_mask"], a,
                          sig.total_training_reward, bool(done), s2,
                          meta2["feasible_mec_mask"])
            elif args.algorithm == "ppo":
                ppo_buf.add(s, meta["feasible_mec_mask"], a,
                            sig.total_training_reward, bool(done), False,
                            logp, val, s2, meta2["feasible_mec_mask"])
            else:
                replay.add(s, meta["feasible_mec_mask"], a,
                           sig.total_training_reward, s2,
                           meta2["feasible_mec_mask"],
                           1.0 if done else 0.0)
            s, meta = s2, meta2
            total_steps += 1
        if args.algorithm == "dqn":
            nstep.flush(terminal=True)
        last = {}
        if args.algorithm == "dqn" and replay.size >= int(cfg["warmup"]):
            last = dqn_update_p6(ag, replay, args.device, float(cfg["gamma"]),
                                 total_steps, cfg)
            if any(isinstance(v, float) and not math.isfinite(v) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "metrics": last}, indent=2))
                raise SystemExit("non-finite DQN update; diagnostic saved")
        if args.algorithm == "ppo" and len(ppo_buf) >= 2048:
            last = ppo_update_p6(ag, ppo_buf, args.device, cfg,
                                 float(cfg["gamma"]))
            if last.get("ppo_skipped_nonfinite"):
                (out / "NUMERIC_SKIP.jsonl").open("a").write(
                    json.dumps({"episode": ep}) + "\n")
        elif args.algorithm in ("ddpg", "td3", "sac") and replay.size >= int(cfg["warmup"]):
            last = base.update_offpolicy(args.algorithm, ag, replay, args.device,
                                         float(cfg["gamma"]), total_steps, cfg)
            if any(isinstance(v, float) and not math.isfinite(v)
                   for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                    {"episode": ep, "metrics": last}, indent=2))
                raise SystemExit("non-finite off-policy update; diagnostic saved")
        opt0 = next(v for k, v in ag.items()
                    if k.startswith("opt") and k != "opt_alpha")
        rec = {"episode": ep, "task_index": int(task["index"]),
               "reward": ep_r, "success": bool(env.success),
               "failure": env.failure, "steps": int(env.step_idx),
               "d_sum_ms": float(env.coll_latency_ms) if hasattr(env, "coll_latency_ms") else float(env.cumulative_coll_latency_ms),
               "lr": float(opt0.param_groups[0]["lr"]),
               "epsilon": epsilon(ep, SCHEDULE) if args.algorithm == "dqn" else None,
               **last}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.eval_every == 0:
            d = evaluate(args.algorithm, ag, env, fixed, env_cfg, args.space,
                         args.device)
            d["episode"] = ep
            devp.write(json.dumps(d) + "\n"); devp.flush()
            print(f"[{args.algorithm}/{args.space}] ep {ep} trainR={ep_r:.3f} "
                  f"devSR={d['sr']:.3f} devR={d['reward']:.3f}", flush=True)
            torch.save({"algorithm": args.algorithm, "space": args.space,
                        "state_dim": dim, "episode": ep,
                        "policy": base.policy_state(args.algorithm, ag),
                        "optimizers": base.optimizer_state(args.algorithm, ag),
                        "config": cfg}, out / "last.pt")
    print("DONE", args.algorithm, args.space, flush=True)


if __name__ == "__main__":
    main()
