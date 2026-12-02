#!/usr/bin/env python3
"""P7-B fixed-policy control rollouts on the same first 1000 P6 tasks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
for p in [HERE,
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"]:
    sys.path.insert(0, str(p))

import train17c as base  # noqa: E402
from tasks_p6 import splits  # noqa: E402
from nets17 import ActorCritic17, masked_softmax  # noqa: E402

POLICIES = ["random", "max_rate", "min_latency", "max_quality",
            "fixed_small", "fixed_ts", "fixed_large", "frozen_ppo"]
TYPES = {"fixed_small": "small", "fixed_ts": "ts", "fixed_large": "large"}


def choose(policy, env, pool, rng, fallback_counter):
    rows = env.candidate_table()
    feas = [i for i, r in enumerate(rows) if r["feasible"]]
    if not feas:
        return None
    if policy == "random":
        return int(rng.choice(feas))
    if policy == "max_rate":
        return max(feas, key=lambda i: rows[i]["latency"]["uplink_rate_bps"])
    if policy == "min_latency":
        return min(feas, key=lambda i: rows[i]["latency"]["d_coll_ms"])
    if policy == "max_quality":
        return max(feas, key=lambda i: (pool.quality[rows[i]["model_type"]],
                                       -rows[i]["latency"]["d_coll_ms"]))
    if policy in TYPES:
        key = TYPES[policy]
        cand = [i for i in feas if rows[i]["model_type"] == key]
        if cand:
            return min(cand, key=lambda i: rows[i]["latency"]["d_coll_ms"])
        fallback_counter[0] += 1
        return min(feas, key=lambda i: rows[i]["latency"]["d_coll_ms"])
    raise ValueError(policy)


def load_ppo(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ActorCritic17(hidden=256).to(device)
    net.load_state_dict(ck["policy"]["ac"])
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=POLICIES)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ppo-ckpt", default=str(
        REPO / "experiments/17_dual_objective_mec_association/stage17d/p6/"
               "runs/stage3/R3_ppo_fixed/best.pt"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tasks = splits()["train"][:args.limit]
    pool = base.load_pool("p4", args.device)
    cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=cfg.max_steps)
    reward = base.DualObjectiveRewardR1(
        base.RewardConfigR1(1.0, 0.5), cfg.d_max_ms, cfg.max_steps)
    ppo = load_ppo(args.ppo_ckpt, args.device) if args.policy == "frozen_ppo" else None
    rng = np.random.default_rng(args.seed)
    hist = (out / "history.jsonl").open("w")
    fallbacks = 0
    for ep, task in enumerate(tasks, 1):
        env.start(task); reward.reset(env)
        s, meta = base.build_state17(env, cfg)
        done, total, steps = False, 0.0, 0
        fallback = [0]
        while not done:
            if ppo is None:
                a = choose(args.policy, env, pool, rng, fallback)
            else:
                with torch.no_grad():
                    st = torch.as_tensor(s[None], dtype=torch.float32, device=args.device)
                    logits, _ = ppo(st)
                    p = masked_softmax(
                        logits, torch.as_tensor(meta["feasible_mec_mask"][None],
                                                dtype=torch.float32, device=args.device))
                    a = int(p[0].argmax()) if float(p.sum()) > 1e-12 else None
            if a is None:
                _, done, info = env.step(None)
            else:
                _, done, info = env.step(a)
            steps += 1
            sig = reward.step(env, info, done)
            total += sig.total_training_reward
            if not done:
                s, meta = base.build_state17(env, cfg)
        fallbacks += fallback[0]
        expert_sel = {k: 0 for k in ("small", "medium", "ts", "tm", "large")}
        for i, v in enumerate(env.model_selection):
            expert_sel[env.nodes[i]["model_type"]] += int(v)
        rec = {"episode": ep, "policy": args.policy, "task_index": int(task["index"]),
               "map": task.get("map"), "reward": total, "success": bool(env.success),
               "failure": env.failure, "steps": int(env.step_idx),
               "d_sum_ms": float(env.cumulative_coll_latency_ms),
               "energy_j": float(env.cumulative_energy_j),
               "expert_selection": expert_sel,
               "fallback_count": int(fallback[0])}
        hist.write(json.dumps(rec) + "\n"); hist.flush()
        if ep % 100 == 0:
            print(f"[{args.policy}] {ep}/{len(tasks)} fallback={fallbacks}", flush=True)
    hist.close()
    rows = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    def mean(k):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return float(np.mean(vals)) if vals else None
    summary = {"policy": args.policy, "n": len(rows), "episodes": len(tasks),
               "sr": mean("success"), "reward": mean("reward"),
               "d_sum_ms": mean("d_sum_ms"), "steps": mean("steps"),
               "fallback_total": fallbacks,
               "failure_counts": {f: sum(r["failure"] == f for r in rows)
                                  for f in sorted({r["failure"] for r in rows})}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
