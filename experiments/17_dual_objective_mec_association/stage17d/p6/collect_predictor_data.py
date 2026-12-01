#!/usr/bin/env python3
"""Collect closed-loop navigation trajectories for P6 R2/R3 predictors.

Behavior policies use the frozen P4 experts and simple MEC baselines; no
navigation expert is trained.  For every decision state we store the shared
observable feature vector, the final task success flag and the number of
remaining steps to termination.  Predictor-train and predictor-val tasks are
disjoint from the DRL train/Dev-300 sets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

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
from potentials import nav_features, phi_progress  # noqa: E402

POLICIES = ["expert_small", "expert_medium", "expert_ts", "expert_tm",
            "expert_large", "random", "max_quality", "mixture"]


def choose(policy: str, env, pool, rng) -> int | None:
    rows = env.candidate_table()
    feas = [i for i, r in enumerate(rows) if r["feasible"]]
    if not feas:
        return None
    if policy.startswith("expert_"):
        key = policy.split("_", 1)[1]
        cand = [i for i in feas if rows[i]["model_type"] == key]
        if not cand:
            return None
        return min(cand, key=lambda i: rows[i]["latency"]["d_coll_ms"])
    if policy == "max_quality":
        return max(feas, key=lambda i: pool.flops[rows[i]["model_type"]])
    if policy == "random":
        return int(rng.choice(feas))
    if policy == "mixture":
        key = str(rng.choice(["small", "medium", "ts", "tm", "large"]))
        cand = [i for i in feas if rows[i]["model_type"] == key]
        if not cand:
            return None
        return min(cand, key=lambda i: rows[i]["latency"]["d_coll_ms"])
    raise ValueError(policy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["predictor_train", "predictor_val"],
                    default="predictor_train")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tasks = splits()[args.split][:args.limit]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    pool = base.load_pool("p4", args.device)
    cfg = base.load_config(str(REPO / "experiments/17_dual_objective_mec_association/configs/default.json"))
    env = base.EpisodeEnv17(base.build_deployment_by_map(), args.device,
                            pool.models, base.load_norm(), cfg,
                            flops_map=pool.flops, state_e2e_from_pool=True,
                            step_cap=cfg.max_steps)
    rng = np.random.default_rng(args.seed)
    feats, succ, rem, epi, pol, step, fin, fail = [], [], [], [], [], [], [], []
    meta = []
    for ti, task in enumerate(tasks):
        for policy in policies:
            env.start(task)
            rows = []
            done = False
            while not done:
                f = nav_features(env)
                step_i = int(env.step_idx)
                rows.append((f, step_i))
                a = choose(policy, env, pool, rng)
                _, done, _ = env.step(a)
            final_steps = int(env.step_idx)
            for f, s in rows:
                feats.append(f)
                succ.append(int(env.success))
                rem.append(final_steps - s)
                epi.append(ti)
                pol.append(policy)
                step.append(s)
                fin.append(final_steps)
                fail.append(env.failure)
            meta.append({"task_index": int(task["index"]), "policy": policy,
                         "success": bool(env.success), "steps": final_steps,
                         "failure": env.failure})
        print(f"task {ti + 1}/{len(tasks)} {task['map']} states={len(feats)}",
              flush=True)
    feats = np.asarray(feats, np.float32)
    np.savez_compressed(
        out / "data.npz",
        features=feats,
        success=np.asarray(succ, np.int8),
        remaining=np.asarray(rem, np.float32),
        episode=np.asarray(epi, np.int32),
        policy=np.asarray(pol),
        step=np.asarray(step, np.int32),
        final_steps=np.asarray(fin, np.int32),
        failure=np.asarray(fail),
    )
    (out / "meta.json").write_text(json.dumps({
        "split": args.split, "n_tasks": len(tasks), "policies": policies,
        "n_states": int(len(feats)), "feature_names": [
            "pred_dist_500", "heading_err_pi", "belief_entropy", "belief_unc_100",
            "hist_len_16", "revisit_frac", "step_200", "energy_rem",
            "lat_min_400", "lat_mean_400", "cost_min_budget",
            "cost_mean_budget", "feasible_frac"],
        "episodes": meta}, indent=2))
    print("wrote", out / "data.npz", feats.shape)


if __name__ == "__main__":
    main()
