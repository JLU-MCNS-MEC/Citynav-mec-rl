#!/usr/bin/env python3
"""P8 formal trainer: S0, unified reward, five algorithms, 4000 episodes."""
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
P8 = HERE.parent
REPO = P8.parents[3]
for p in [HERE, P8 / "rewards",
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from reward_p8 import RewardP8  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from train_p7 import make_agents, act  # noqa: E402
from train_p6 import (NStepReplay, PPOBuffer, dqn_update_p6,  # noqa: E402
                      ppo_update_p6, epsilon)

SCHEDULE = 4000


def state_s0(env, cfg):
    s, meta = base.build_state17(env, cfg)
    return s, meta


def evaluate(algo, ag, env, tasks, cfg, device):
    rows = []
    for t in tasks:
        env.start(t); reward = RewardP8(); reward.reset(env)
        s, meta = state_s0(env, cfg); done = False; total = 0.0
        while not done:
            a, _, _ = act(algo, ag, s, meta["feasible_mec_mask"], device,
                          np.random.default_rng(0), 1, explore=False)
            if a is None:
                _, done, info = env.step(None)
            else:
                _, done, info = env.step(a)
            total += reward.step(env, info, done)
            if not done:
                s, meta = state_s0(env, cfg)
        rows.append({"task_index": int(t["index"]), "success": bool(env.success),
                     "reward": total, "steps": int(env.step_idx),
                     "d_sum_ms": float(env.cumulative_coll_latency_ms)})
    return {"n": len(rows), "sr": float(np.mean([r["success"] for r in rows])),
            "reward": float(np.mean([r["reward"] for r in rows])),
            "delay_ms": float(np.mean([r["d_sum_ms"] for r in rows])),
            "steps": float(np.mean([r["steps"] for r in rows]))}


def save_ckpt(path, algo, ag, cfg, ep, total_steps, perm, ptr, rng,
              perm_rng, replay, ppo_buf, best):
    d = {"p8": True, "algorithm": algo, "episode": ep,
         "global_step": total_steps, "config": cfg,
         "policy": base.policy_state(algo, ag),
         "optimizers": base.optimizer_state(algo, ag),
         "state": {"perm": perm.tolist(), "ptr": ptr,
                   "np_rng": rng.bit_generator.state,
                   "perm_rng": perm_rng.bit_generator.state},
         "rng": {"torch": torch.get_rng_state(),
                 "numpy": np.random.get_state(),
                 "python": random.getstate()},
         "best": best}
    if replay is not None:
        d["replay"] = {"s": replay.s[:replay.size].copy(),
                       "m": replay.m[:replay.size].copy(),
                       "a": replay.a[:replay.size].copy(),
                       "r": replay.r[:replay.size].copy(),
                       "s2": replay.s2[:replay.size].copy(),
                       "m2": replay.m2[:replay.size].copy(),
                       "d": replay.d[:replay.size].copy(),
                       "size": replay.size, "ptr": replay.ptr,
                       "rng": replay.rng.bit_generator.state}
    if ppo_buf is not None:
        d["ppo_rows"] = list(ppo_buf.rows)
    torch.save(d, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["dqn", "ddpg", "td3", "sac", "ppo"],
                    required=True)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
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
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256),
                    "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    sp = splits()
    train_tasks, dev300 = sp["train"], sp["dev300"]
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), env_cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents(args.algorithm, args.device, cfg, 127)
    replay = base.Replay17(127, base.N_ACT, int(cfg["replay_cap"]), args.seed)
    nstep = NStepReplay(5, replay) if args.algorithm == "dqn" else None
    ppo_buf = PPOBuffer() if args.algorithm == "ppo" else None
    rng = np.random.default_rng(args.seed)
    perm_rng = np.random.default_rng(args.seed)
    perm = perm_rng.permutation(len(train_tasks))
    ptr = 0
    total_steps = 0
    start_ep = 0
    best = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not ck.get("p8"):
            raise SystemExit("not a P8 checkpoint")
        for k, v in ck["policy"].items():
            if k in ag: ag[k].load_state_dict(v)
        for k, v in ck["optimizers"].items():
            if k in ag: ag[k].load_state_dict(v)
        st = ck["state"]
        perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]
        perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        total_steps = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0))
        best = ck.get("best")
        if args.algorithm != "ppo" and "replay" in ck:
            rp = ck["replay"]; n = rp["size"]
            replay.s[:n] = rp["s"]; replay.m[:n] = rp["m"]; replay.a[:n] = rp["a"]
            replay.r[:n] = rp["r"]; replay.s2[:n] = rp["s2"]; replay.m2[:n] = rp["m2"]
            replay.d[:n] = rp["d"]; replay.size = n; replay.ptr = rp["ptr"]
            replay.rng.bit_generator.state = rp["rng"]
        if args.algorithm == "ppo":
            ppo_buf.rows = list(ck.get("ppo_rows", []))
        print(f"[resume] episode={start_ep} step={total_steps}", flush=True)
    hist = (out / "history.jsonl").open("a")
    devp = (out / "dev.jsonl").open("a")
    reward = RewardP8()
    for ep in range(start_ep + 1, args.episodes + 1):
        frac = (ep - 1) / (SCHEDULE - 1)
        lo = 1e-4 if args.algorithm == "dqn" else 3e-4
        hi = 3e-5 if args.algorithm == "dqn" else 1e-4
        for key, opt in ag.items():
            if key.startswith("opt") and key != "opt_alpha":
                for g in opt.param_groups: g["lr"] = lo + (hi - lo) * frac
        if ptr >= len(perm):
            perm = perm_rng.permutation(len(train_tasks)); ptr = 0
        task = train_tasks[int(perm[ptr])]; ptr += 1
        env.start(task); reward.reset(env)
        s, meta = state_s0(env, env_cfg)
        done, ep_r = False, 0.0
        while not done:
            a, logp, val = act(args.algorithm, ag, s, meta["feasible_mec_mask"],
                               args.device, rng, ep)
            if a is None:
                _, done, info = env.step(None)
                ep_r += reward.step(env, info, done)
                break
            _, done, info = env.step(a)
            r = reward.step(env, info, done)
            ep_r += r
            s2, meta2 = state_s0(env, env_cfg)
            if args.algorithm == "dqn":
                nstep.add(s, meta["feasible_mec_mask"], a, r, bool(done),
                          s2, meta2["feasible_mec_mask"])
            elif args.algorithm == "ppo":
                ppo_buf.add(s, meta["feasible_mec_mask"], a, r, bool(done),
                            False, logp, val, s2,
                            meta2["feasible_mec_mask"])
            else:
                replay.add(s, meta["feasible_mec_mask"], a, r, s2,
                           meta2["feasible_mec_mask"], 1.0 if done else 0.0)
            s, meta = s2, meta2
            total_steps += 1
        if args.algorithm == "dqn":
            nstep.flush(terminal=True)
        last = {}
        if args.algorithm == "dqn" and replay.size >= int(cfg["warmup"]):
            last = dqn_update_p6(ag, replay, args.device, float(cfg["gamma"]),
                                 total_steps, cfg)
        elif args.algorithm == "ppo" and len(ppo_buf) >= 2048:
            last = ppo_update_p6(ag, ppo_buf, args.device, cfg,
                                 float(cfg["gamma"]))
        elif args.algorithm in ("ddpg", "td3", "sac") and replay.size >= int(cfg["warmup"]):
            last = base.update_offpolicy(args.algorithm, ag, replay, args.device,
                                         float(cfg["gamma"]), total_steps, cfg)
        bad = any(isinstance(v, float) and not math.isfinite(v)
                  for v in last.values())
        if bad:
            (out / "NUMERIC_FAILURE.json").write_text(json.dumps(
                {"episode": ep, "metrics": last}, indent=2))
            raise SystemExit("non-finite update; diagnostic saved")
        expert_sel = {k: 0 for k in ("small", "medium", "ts", "tm", "large")}
        for i, v in enumerate(env.model_selection):
            expert_sel[env.nodes[i]["model_type"]] += int(v)
        rec = {"episode": ep, "task_index": int(task["index"]),
               "expert_selection": expert_sel,
               "model_selection": env.model_selection.astype(int).tolist(),
               "reward": ep_r, "success": bool(env.success),
               "failure": env.failure, "steps": int(env.step_idx),
               "d_sum_ms": float(env.cumulative_coll_latency_ms),
               "lr": float(next(v for k, v in ag.items()
                                if k.startswith("opt") and k != "opt_alpha").param_groups[0]["lr"]),
               "epsilon": epsilon(ep, SCHEDULE) if args.algorithm in ("dqn", "ddpg", "td3") else None,
               **last}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep % args.eval_every == 0:
            save_ckpt(out / "last.pt", args.algorithm, ag, cfg, ep,
                      total_steps, perm, ptr, rng, perm_rng, replay, ppo_buf, best)
        if ep % args.eval_every == 0:
            d = evaluate(args.algorithm, ag, env, dev300, env_cfg, args.device)
            d["episode"] = ep
            devp.write(json.dumps(d) + "\n"); devp.flush()
            print(f"[{args.algorithm}] ep {ep} trainR={ep_r:.4f} "
                  f"devR={d['reward']:.4f} devSR={d['sr']:.3f}", flush=True)
            if best is None or d["reward"] > best:
                best = d["reward"]
                save_ckpt(out / "best.pt", args.algorithm, ag, cfg, ep,
                          total_steps, perm, ptr, rng, perm_rng, replay,
                          ppo_buf, best)
    print("DONE", args.algorithm, flush=True)


if __name__ == "__main__":
    main()
