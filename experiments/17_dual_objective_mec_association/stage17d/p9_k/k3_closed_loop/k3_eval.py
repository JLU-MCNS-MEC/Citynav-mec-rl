#!/usr/bin/env python3
"""P9-K3: deterministic closed-loop evaluation of a K2 DRL checkpoint on Val-Seen.

Uses the original K2 predictors (J1A_M/J1BC_M) and 159-d state.  No learning,
no mu update, no predictor update.  Results are append-only per task.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[0]
STAGE17D = P9K.parent
sys.path.insert(0, str(P9K / "scripts"))
sys.path.insert(0, str(STAGE17D / "p9_j/scripts"))

import j0_common as jc                                # noqa: E402
import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402
from reward_p9g_linear import P9GLinearBudgetReward   # noqa: E402

MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                "06_closed_loop_success_rate/results/seed42/manifest.json")


def build(device, algo):
    pool = jc.lean_pool(device)
    cfg = jc.load_config(jc.ASSOC / "configs/default.json")
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models,
                   jc.ev.load_norm_file(jc.NORM), cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=jc.STEP_CAP)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    ck = torch.load(f"/data/citynav_mec/runs/p9_k/k2/{algo}/last.pt",
                    map_location="cpu", weights_only=False)
    ag = make_agents_p9(algo, device, ck["config"], int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    return pool, cfg, env, ctx, ag, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", required=True,
                    choices=["dqn", "sac", "ppo", "td3", "ddpg"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split", default="val_seen")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    out = Path(args.out or f"/data/citynav_mec/runs/p9_k/k3/{args.algorithm}/shard{args.shard}")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in json.loads(MANIFEST.read_text())["tasks"]
             if t.get("split") == args.split]
    tasks = tasks[args.shard::args.num_shards]
    if args.limit:
        tasks = tasks[:args.limit]
    journal = out / "journal.jsonl"
    done = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                done.add(json.loads(line)["episode_id"])
            except Exception:
                pass
    todo = [t for t in tasks if t["episode_id"] not in done]
    hist = [json.loads(ln)["success"] for ln in
            Path(f"/data/citynav_mec/runs/p9_k/k2/{args.algorithm}/history.jsonl")
            .read_text().splitlines()[-100:] if ln.strip()]
    pool, cfg, env, ctx, ag, ck = build(args.device, args.algorithm)
    rng = np.random.default_rng(20261213 + args.shard)
    t0 = time.time(); n_done = 0
    types = ("small", "medium", "ts", "tm", "large")
    with journal.open("a") as jf:
        for task in todo:
            env.start(task); env.clear_cache()
            reward = P9GLinearBudgetReward(0.01, 0.99, 80000.0, 100, hist=hist)
            reward.begin_episode()
            percept = env.perceive()
            s, meta = kc.build_state(env, cfg, reward, percept, ctx, "pred")
            env.prepare(percept)
            regrets = []; sel = np.zeros(10, np.int64)
            while not env.done:
                mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                lat = np.asarray(meta["candidate_service_latency_ms"], float)
                a, _, _ = act_p9(args.algorithm, ag, s, meta["feasible_mec_mask"],
                                 args.device, rng, 6000, explore=False)
                if a is None:
                    env.step(None)
                    break
                if mask.any():
                    regrets.append(float(lat[a] - lat[mask].min()))
                sel[int(a)] += 1
                env.prepare(percept)
                _, done, info = env.step(a)
                if not done:
                    env.clear_cache()
                    percept = env.perceive()
                    s, meta = kc.build_state(env, cfg, reward, percept, ctx, "pred")
                    env.prepare(percept)
            tx, ty = float(task["target_x"]), float(task["target_y"])
            ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
            shares = {}
            for i, node in enumerate(env.nodes):
                t = node["model_type"]
                shares[t] = shares.get(t, 0) + int(sel[i])
            rec = {"episode_id": task["episode_id"], "index": int(task["index"]),
                   "map": task["map"], "success": bool(env.success),
                   "steps": int(env.step_idx),
                   "d_sum_ms": float(env.cumulative_coll_latency_ms),
                   "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                   "energy_j": float(env.cumulative_energy_j),
                   "ne_m": ne, "failure": env.failure,
                   "type_counts": shares,
                   "predictor_sha": ck.get("predictor_sha")}
            jf.write(json.dumps(rec) + "\n"); jf.flush()
            n_done += 1
            if n_done % 20 == 0:
                rate = n_done / max(time.time() - t0, 1e-9)
                print(f"[{n_done}/{len(todo)}] {args.algorithm} "
                      f"rate={rate*60:.1f}/min eta={(len(todo)-n_done)/rate/60:.0f}min",
                      flush=True)
    print(json.dumps({"algorithm": args.algorithm, "done": n_done,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
