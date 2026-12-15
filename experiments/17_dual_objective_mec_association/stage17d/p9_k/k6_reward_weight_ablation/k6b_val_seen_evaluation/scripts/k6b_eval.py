#!/usr/bin/env python3
"""K6-B frozen-policy closed-loop evaluator for Dev-300 / Val-Seen.

Supports five DRL algorithms (159-d K2Env, deterministic actions) and the
three historical fixed association policies (min_latency, max_quality,
weighted05).  No updates, no replay writes.  The 129-d state's historical-SR
channel is fixed at the common prior 0.5 for every method and task (uniform
protocol); K6-B reward is recomputed offline in original task order by the
analysis script.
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
P9K = HERE.parents[2]
for p in [P9K / "scripts", HERE]:
    sys.path.insert(0, str(p))

import k_common as kc                                 # noqa: E402
import train17c as base                               # noqa: E402
from pool17 import load_pool                          # noqa: E402
from updates_p9 import act_p9, make_agents_p9         # noqa: E402

VAL_MANIFEST = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                    "06_closed_loop_success_rate/results/seed42/manifest.json")
DEV_MANIFEST = (P9K / "k6_reward_weight_ablation/diagnostics/configs/"
                "dev300_manifest.json")
DEFAULT_OUT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
TYPES = kc.TYPES
STOP_RADIUS = 20.0
SR_CONTEXT = 0.5


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def choose_fixed(rows, feas, pool, policy):
    if not feas:
        return None
    if policy == "min_latency":
        return int(min(feas, key=lambda i: rows[i]["latency"]["d_coll_ms"]))
    if policy == "max_quality":
        return int(max(feas, key=lambda i: (
            pool.quality[rows[i]["model_type"]],
            -rows[i]["latency"]["d_coll_ms"])))
    if policy == "weighted05":
        q = np.asarray([pool.quality[rows[i]["model_type"]] for i in feas], float)
        d = np.asarray([rows[i]["latency"]["d_coll_ms"] for i in feas], float)
        qn = ((q - q.min()) / (q.max() - q.min())) if q.max() > q.min() \
            else np.zeros_like(q)
        dn = ((d - d.min()) / (d.max() - d.min())) if d.max() > d.min() \
            else np.zeros_like(d)
        return int(feas[int((0.5 * qn + 0.5 * (1.0 - dn)).argmax())])
    raise ValueError(policy)


def load_tasks(split, manifest, shard, num_shards, limit):
    raw = json.loads(Path(manifest).read_text())
    if split in ("val_seen", "val_unseen"):
        tasks = [t for t in raw["tasks"] if t.get("split") == split]
    else:
        tasks = raw["tasks"]
    # keep deterministic original order, then interleaved shards (historical
    # P9-G two-shard scheme: tasks[shard::num_shards])
    tasks = tasks[shard::num_shards]
    if limit:
        tasks = tasks[:limit]
    return tasks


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
    ap.add_argument("--split", choices=["dev300", "val_seen", "val_unseen"], required=True)
    ap.add_argument("--algorithm", default="",
                    choices=["", "dqn", "sac", "ppo", "td3", "ddpg"])
    ap.add_argument("--policy", default="",
                    choices=["", "min_latency", "max_quality", "weighted05"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--method", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if not args.policy and not (args.algorithm and args.ckpt):
        raise SystemExit("need --policy or --algorithm+--ckpt")
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    manifest = args.manifest or str(
        VAL_MANIFEST if args.split in ("val_seen", "val_unseen") else DEV_MANIFEST)
    method = args.method or (f"fixed_{args.policy}" if args.policy
                             else f"{args.algorithm}_ep{args.episode}")
    out = Path(args.out_root) / args.split / method / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "journal.jsonl"
    tasks = load_tasks(args.split, manifest, args.shard, args.num_shards,
                       args.limit)
    done = set()
    if jp.exists():
        for ln in jp.read_text().splitlines():
            try:
                done.add(json.loads(ln)["episode_id"])
            except Exception:
                pass
    todo = [t for t in tasks if t["episode_id"] not in done]
    if args.split == "val_unseen":
        os.environ.setdefault(
            "MEC_POSITIONS_FILE",
            "/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
            "mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json")
    pool = load_pool("stage14r", args.device)
    env_cfg = base.load_config(str(
        kc.REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file("/data/citynav_mec/features/"
                                  "normalization_statistics_stage14_retrain.json"),
                   env_cfg, flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = None
    if not args.policy:
        ctx = kc.PredictorCtx(args.device, pool)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ag = build_agent(args.algorithm, ck, args.device)
        reward = kc.SRWeightedReward(0.1, 0.9, 80000.0, 100)
        reward.hist.clear()
        reward.sr_base = SR_CONTEXT
        reward.sr_est = SR_CONTEXT
        reward.scale = 80000.0 * SR_CONTEXT
        rng = np.random.default_rng(42)
    else:
        ck = None
        ag = None
        reward = None
    t0 = time.time()
    n = 0
    with jp.open("a") as jf:
        for task in todo:
            env.start(task)
            env.clear_cache()
            if args.policy:
                regrets, fea, cov, mins = [], [], [], []
                sel = np.zeros(10, np.int64)
                while not env.done:
                    rows = env.candidate_table()
                    feas = [i for i, r in enumerate(rows) if r["feasible"]]
                    fea.append(len(feas))
                    cov.append(int(sum(1 for r in rows if r["coverage_valid"])))
                    a = choose_fixed(rows, feas, pool, args.policy)
                    lat = np.asarray([r["latency"]["d_coll_ms"] for r in rows],
                                     float)
                    if feas:
                        mn = float(min(lat[i] for i in feas))
                        mins.append(mn)
                        if a is not None:
                            regrets.append(float(lat[a] - mn))
                    if a is None:
                        env.step(None)
                        break
                    sel[int(a)] += 1
                    env.step(a)
                meta_feas = fea; meta_cov = cov
            else:
                percept = env.perceive()
                s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
                env.prepare(percept)
                regrets, fea, cov, mins = [], [], [], []
                sel = np.zeros(10, np.int64)
                while not env.done:
                    mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
                    fea.append(int(mask.sum()))
                    cov.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
                    lat = np.asarray(meta["candidate_service_latency_ms"], float)
                    a, _, _ = act_p9(args.algorithm, ag, s,
                                     meta["feasible_mec_mask"], args.device,
                                     rng, 6000, explore=False)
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
                        s, meta = kc.build_state(env, env_cfg, reward, percept,
                                                 ctx, "pred")
                        env.prepare(percept)
                meta_feas = fea; meta_cov = cov
            tx, ty = float(task["target_x"]), float(task["target_y"])
            ne = float(np.hypot(env.pos[0] - tx, env.pos[1] - ty))
            shares = {}
            for i, node in enumerate(env.nodes):
                t = node["model_type"]
                shares[t] = shares.get(t, 0) + int(sel[i])
            failure = env.failure
            rec = {
                "split": args.split, "method": method,
                "algorithm": args.algorithm or None, "policy": args.policy or None,
                "checkpoint_episode": args.episode or None,
                "checkpoint_path": args.ckpt or None,
                "shard": args.shard, "episode_id": task["episode_id"],
                "index": int(task["index"]), "map": task["map"],
                "success": bool(env.success), "failure": failure,
                "steps": int(env.step_idx),
                "d_sum_ms": float(env.cumulative_coll_latency_ms),
                "e2e_ms_success": (float(env.cumulative_coll_latency_ms)
                                   if env.success else None),
                "mean_step_latency_ms": float(env.cumulative_coll_latency_ms)
                / max(int(env.service_attempt_count), 1),
                "service_count": int(env.service_attempt_count),
                "regret_mean": float(np.mean(regrets)) if regrets else 0.0,
                "latency_min_mean": float(np.mean(mins)) if mins else 0.0,
                "ne_m": ne, "min_dist_m": float(env.min_dist),
                "energy_j": float(env.cumulative_energy_j),
                "feasible_mean": float(np.mean(meta_feas)) if meta_feas else 0.0,
                "coverage_mean": float(np.mean(meta_cov)) if meta_cov else 0.0,
                "expert_selection": shares,
                "model_selection": sel.tolist(),
                "reached_not_stopped": bool(failure == "step_cap"
                                            and ne <= STOP_RADIUS),
                "sr_base_state": SR_CONTEXT,
                "predictor_sha": (ck.get("predictor_sha") if ck else None),
                "deployment_file": os.environ.get("MEC_POSITIONS_FILE", "mec_positions_k10.json"),
            }
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            n += 1
            if n % 20 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[{args.split}/{method}/s{args.shard}] {n}/{len(todo)} "
                      f"{rate*60:.1f}/min eta={(len(todo)-n)/rate/60:.0f}min",
                      flush=True)
    print("DONE_EVAL", args.split, method, args.shard, n, flush=True)


if __name__ == "__main__":
    main()
