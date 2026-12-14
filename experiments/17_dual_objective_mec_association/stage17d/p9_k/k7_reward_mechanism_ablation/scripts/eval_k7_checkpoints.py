#!/usr/bin/env python3
"""Frozen-policy closed-loop evaluation of K7 checkpoints (Dev-300 or Val-Seen).

No learning, no replay writes, no optimizer/weight updates.  DQN is greedy;
SAC uses the deterministic mean action of the existing discrete-SAC actor
(act_p9 explore=False).  The historical-SR state context is fixed per
checkpoint from that run's last 100 training episodes, matching the K3
closed-loop protocol; evaluation outcomes never update it.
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
K7 = HERE.parents[1]
P9K = K7.parent
for p in [P9K / "scripts", HERE]:
    sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402

RUNS = Path("/data/citynav_mec/runs/p9_k/k7")
TYPES = kc.TYPES
STOP_RADIUS = 20.0


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def sr_base_before(run, ep):
    p = RUNS / run / "history.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    hist = [1.0 if r["success"] else 0.0 for r in rows
            if int(r["episode"]) < ep][-100:]
    return float(np.clip((sum(hist) + 0.5 * 20.0) / (len(hist) + 20.0),
                         0.2, 1.0)), len(hist)


def build_agent(algo, ck, device):
    ag = make_agents_p9(algo, device, ck["config"], int(ck["state_dim"]))
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag["log_alpha"].copy_(v.to(ag["log_alpha"].device))
        elif k in ag:
            ag[k].load_state_dict(v)
    return ag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="A_dqn,A_sac,B_dqn,B_sac")
    ap.add_argument("--episodes", default="1000,2000,3000,4000,4500,5000")
    ap.add_argument("--tasks", default=str(P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(HERE.parent / "journal"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    raw = json.loads(Path(args.tasks).read_text())
    tasks_all = raw["tasks"]
    if args.split:
        tasks_all = [t for t in tasks_all if t.get("split") == args.split]
    if args.limit:
        tasks_all = tasks_all[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool("stage14r", args.device)
    env_cfg = base.load_config(str(
        kc.REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    norm = load_norm_file("/data/citynav_mec/features/"
                          "normalization_statistics_stage14_retrain.json")
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   norm, env_cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(args.device, pool)
    items = [(run, ep) for run in args.runs.split(",")
             for ep in [int(x) for x in args.episodes.split(",")]]
    items = items[args.shard::args.num_shards]
    for run, ep in items:
        algo = run.split("_")[1]
        for _ in [0]:
            ckpt = RUNS / run / f"stage_{ep}.pt"
            if not ckpt.exists():
                print("MISSING", ckpt, flush=True)
                continue
            jp = out / run / f"ep{ep}.jsonl"
            jp.parent.mkdir(parents=True, exist_ok=True)
            done = set()
            if jp.exists():
                for ln in jp.read_text().splitlines():
                    try:
                        done.add(json.loads(ln)["episode_id"])
                    except Exception:
                        pass
            todo = [t for t in tasks_all if t["episode_id"] not in done]
            if not todo:
                print("SKIP", run, ep, "complete", flush=True)
                continue
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            ag = build_agent(algo, ck, args.device)
            sr_base, n_hist = sr_base_before(run, ep)
            reward = kc.SRWeightedReward(0.1, 0.9, 80000.0, 100)
            reward.hist.clear()
            # Keep only the Beta-smoothed value used by build_state.
            reward.sr_base = sr_base
            reward.sr_est = sr_base
            reward.scale = 80000.0 * sr_base
            rng = np.random.default_rng(42)
            t0 = time.time()
            n = 0
            with jp.open("a") as jf:
                for task in todo:
                    env.start(task)
                    env.clear_cache()
                    percept = env.perceive()
                    s, meta = kc.build_state(env, env_cfg, reward, percept,
                                             ctx, "pred")
                    env.prepare(percept)
                    regrets, fea, cov, mins = [], [], [], []
                    sel = np.zeros(10, np.int64)
                    while not env.done:
                        mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                        fea.append(int(mask.sum()))
                        cov.append(int(np.asarray(
                            meta["coverage_valid_mask"]).sum()))
                        lat = np.asarray(
                            meta["candidate_service_latency_ms"], float)
                        a, _, _ = act_p9(algo, ag, s, meta["feasible_mec_mask"],
                                         args.device, rng, ep, explore=False)
                        if a is None:
                            env.step(None)
                            break
                        if mask.any():
                            mn = float(lat[mask].min())
                            mins.append(mn)
                            regrets.append(float(lat[a] - mn))
                        sel[int(a)] += 1
                        env.prepare(percept)
                        _, done, _ = env.step(a)
                        if not done:
                            env.clear_cache()
                            percept = env.perceive()
                            s, meta = kc.build_state(env, env_cfg, reward,
                                                     percept, ctx, "pred")
                            env.prepare(percept)
                    tx, ty = float(task["target_x"]), float(task["target_y"])
                    ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
                    shares = {}
                    for i, node in enumerate(env.nodes):
                        t = node["model_type"]
                        shares[t] = shares.get(t, 0) + int(sel[i])
                    node_list = sel.tolist()
                    failure = env.failure
                    reached_not_stopped = bool(
                        failure == "step_cap" and ne <= STOP_RADIUS)
                    rec = {
                        "run": run, "algorithm": algo, "checkpoint_episode": ep,
                        "episode_id": task["episode_id"],
                        "index": int(task["index"]), "map": task["map"],
                        "success": bool(env.success), "failure": failure,
                        "steps": int(env.step_idx),
                        "d_sum_ms": float(env.cumulative_coll_latency_ms),
                        "mean_step_latency_ms": float(
                            env.cumulative_coll_latency_ms)
                        / max(int(env.service_attempt_count), 1),
                        "service_count": int(env.service_attempt_count),
                        "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                        "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                        "ne_m": ne, "min_dist_m": float(env.min_dist),
                        "stop_dist_m": (float(env.stop_dist)
                                        if getattr(env, "stop_dist", None)
                                        is not None else float("nan")),
                        "energy_j": float(env.cumulative_energy_j),
                        "feasible_mean": float(np.mean(fea)) if fea else 0.0,
                        "coverage_mean": float(np.mean(cov)) if cov else 0.0,
                        "expert_selection": shares,
                        "model_selection": node_list,
                        "reached_not_stopped": reached_not_stopped,
                        "sr_base_context": sr_base,
                        "sr_hist_len": n_hist,
                        "predictor_sha": ck.get("predictor_sha"),
                    }
                    jf.write(json.dumps(rec) + "\n")
                    jf.flush()
                    n += 1
                    if n % 20 == 0:
                        rate = n / max(time.time() - t0, 1e-9)
                        print(f"[{run} ep{ep}] {n}/{len(todo)} "
                              f"{rate*60:.1f}/min eta={(len(todo)-n)/rate/60:.0f}min",
                              flush=True)
            print("DONE_CKPT", run, ep, n, flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
