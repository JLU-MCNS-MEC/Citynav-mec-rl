#!/usr/bin/env python3
"""P9-G revised 2498-task Val-Seen closed-loop evaluation.

Same navigation/termination/constraint semantics as the Stage-17 P4 evaluator,
but:
  * pool `stage14r` (five 2026-12 Stage-14 retrain best checkpoints),
  * Stage-14 retrain normalisation,
  * 129-d P9 state = build_state17 (127) + [cum_latency/10000, sr_base],
    where sr_base is the last-100-episode training success rate (frozen here),
  * records latency regret and per-step service latency.
"""
from __future__ import annotations

import argparse
import os
import csv
import dataclasses
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
ROOT17 = P9.parents[1]
REPO = ROOT17.parents[1]
for p in [ROOT17 / "src", ROOT17 / "stage17c", ROOT17 / "stage17d",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts"]:
    sys.path.insert(0, str(p))

from config17 import load_config                        # noqa: E402
from env16 import build_deployment_by_map               # noqa: E402
from env17 import EpisodeEnv17                          # noqa: E402
from pool17 import KEYS, load_pool                      # noqa: E402
from state17 import build_state17                       # noqa: E402
from evaluate17 import greedy                            # noqa: E402
from nets17 import ActorCritic17, QNet17                 # noqa: E402
from logger17 import episode_record                     # noqa: E402

MANIFEST = (REPO / "experiments/06_closed_loop_success_rate"
            "/results/seed42/manifest.json")
NORM_FILE = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
STOP_RADIUS = 20.0
STEP_CAP = 200
os.environ.setdefault("CITYNAV_DATA",
                      "/data/citynav_mec/datasets/citynav_data")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def load_dev_tasks(path: str, limit: int = 0):
    tasks = json.loads(Path(path).read_text())
    for t in tasks:
        if "episode_id" not in t:
            t["episode_id"] = f"dev:{t.get('index', -1)}"
    if limit:
        tasks = tasks[:limit]
    return tasks


def load_tasks(task_file: str, limit: int):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    tasks = [t for t in manifest["tasks"] if t.get("split") == "val_seen"]
    if task_file:
        wanted = {x.strip() for x in Path(task_file).read_text().splitlines()
                  if x.strip() and not x.startswith("#")}
        tasks = [t for t in tasks if t["episode_id"] in wanted]
    if limit:
        tasks = tasks[:limit]
    ids = [t["episode_id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate episode_ids in selected tasks")
    return tasks


def state129(env, cfg, sr_base):
    v, meta = build_state17(env, cfg)
    return np.concatenate([v, np.asarray(
        [env.cumulative_coll_latency_ms / 10000.0, sr_base],
        np.float32)]).astype(np.float32), meta


def choose_fixed(rows, feas, pool, policy):
    """Fixed expert-selection policies over the feasible candidate nodes.

    min_latency : argmin d_coll_ms
    max_quality : max pool.quality[model_type], tie-break min d_coll_ms
    weighted05  : 0.5 * normalized quality + 0.5 * (1 - normalized latency)
                  with each quantity min-max normalized among feasible nodes
    """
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
        qn = (q - q.min()) / (q.max() - q.min()) if q.max() > q.min() \
            else np.zeros_like(q)
        dn = (d - d.min()) / (d.max() - d.min()) if d.max() > d.min() \
            else np.zeros_like(d)
        score = 0.5 * qn + 0.5 * (1.0 - dn)
        return int(feas[int(score.argmax())])
    raise ValueError(policy)


def run_one(env, task, net, kind, cfg, sr_base, device, policy=None, pool=None):
    env.start(task)
    done = False
    regret, mins = [], []
    while not done:
        if policy:
            rows = env.candidate_table()
            feas = [i for i, r in enumerate(rows) if r["feasible"]]
            a = choose_fixed(rows, feas, pool, policy)
            lat = np.asarray([r["latency"]["d_coll_ms"] for r in rows],
                             np.float64)
            if feas:
                mn = float(min(lat[i] for i in feas))
                mins.append(mn)
                if a is not None:
                    regret.append(float(lat[a] - mn))
        else:
            s, meta = state129(env, cfg, sr_base)
            a = greedy(net, kind, s, meta["feasible_mec_mask"], device)
            lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
            mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
            if mask.any():
                mn = float(lat[mask].min())
                mins.append(mn)
                if a is not None:
                    regret.append(float(lat[a] - mn))
        _, done, _ = env.step(a)
    rec = dataclasses.asdict(episode_record(env, 0, task, cfg))
    target = np.asarray([task["target_x"], task["target_y"]], np.float64)
    start = np.asarray([task["start_x"], task["start_y"]], np.float64)
    expert_sel = {k: 0 for k in KEYS}
    for i, v in enumerate(env.model_selection):
        expert_sel[env.nodes[i]["model_type"]] += int(v)
    svc = max(int(env.service_attempt_count), 1)
    rec.pop("service_latency_components", None)
    rec.update({
        "episode_id": task["episode_id"], "map": task["map"],
        "index": int(task.get("index", -1)),
        "failure": env.failure, "collision": bool(env.collision),
        "out_of_bounds": bool(env.oob),
        "min_dist_m": float(env.min_dist),
        "path_len_m": float(env.n_forward * cfg.forward_m),
        "l_star_m": float(np.linalg.norm(start - target)),
        "d_sum_ms": float(env.cumulative_coll_latency_ms),
        "mean_step_latency_ms": float(env.cumulative_coll_latency_ms) / svc,
        "latency_regret_mean": float(np.mean(regret)) if regret else None,
        "latency_min_mean": float(np.mean(mins)) if mins else None,
        "e2e_ms_success": (float(env.cumulative_coll_latency_ms)
                           if env.success else None),
        "energy_j": float(env.cumulative_energy_j),
        "energy_ratio": float(env.cumulative_energy_j)
        / max(env.energy_budget_j, 1e-9),
        "steps": int(env.step_idx),
        "attempts": int(env.service_attempt_count),
        "model_selection": [int(v) for v in env.model_selection],
        "expert_selection": expert_sel,
        "energy_budget_violation_count": int(env.energy_budget_violation_count),
        "deadline_violation_count": int(env.deadline_violation_count),
        "invalid_mec_action_count": int(env.invalid_mec_action_count),
        "sr_base_state": float(sr_base),
    })
    return rec


def _mean(xs):
    return float(np.mean(xs)) if xs else None


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def summarize(rows, reward_a=0.01, reward_b=0.99, d_upper_ms=80000.0):
    succ = [r for r in rows if r["success"]]
    stopped = [r for r in rows if r["success"]
               or r["failure"] == "premature_stop"]
    d = [float(r["d_sum_ms"]) for r in rows]
    n_succ = len(succ)
    total_d = float(np.sum(d)) if d else 0.0
    # SR-weighted cumulative delay: total cumulative delay spent per successful
    # episode (failures' delay stays in the numerator, so low SR is penalised).
    d_per_success = total_d / max(n_succ, 1)
    # Average closed-loop episode return under the G1-E gated reward:
    # G = S * [a + b*(1 - D/U)], failure return 0.
    mean_reward = _mean([(reward_a + reward_b * (1.0 - float(r["d_sum_ms"]) / d_upper_ms))
                         if r["success"] else 0.0 for r in rows])
    g_eval = mean_reward
    return {
        "n": len(rows),
        "sr": _mean([1.0 if r["success"] else 0.0 for r in rows]),
        "osr": _mean([float(r["osr"]) for r in rows]),
        "spl": _mean([float(r["spl"]) for r in rows]),
        "ne_m": _mean([float(r["ne_m"]) for r in rows]),
        "mean_steps": _mean([float(r["steps"]) for r in rows]),
        "d_sum_ms": _mean(d),
        "d_sum_success_ms": _mean([float(r["d_sum_ms"]) for r in succ]),
        "d_per_success_ms": d_per_success,
        "mean_reward": mean_reward,
        "g_eval": g_eval,
        "d_sum_p50_ms": _pct(d, 50), "d_sum_p95_ms": _pct(d, 95),
        "mean_step_latency_ms": _mean(
            [float(r["mean_step_latency_ms"]) for r in rows]),
        "latency_regret_mean": _mean(
            [float(r["latency_regret_mean"]) for r in rows
             if r["latency_regret_mean"] is not None]),
        "energy_j": _mean([float(r["energy_j"]) for r in rows]),
        "energy_ratio": _mean([float(r["energy_ratio"]) for r in rows]),
        "stop_rate": (len(stopped) / len(rows)) if rows else None,
        "stop_precision": (len(succ) / len(stopped)) if stopped else None,
        "failure_taxonomy": dict(Counter(
            r["failure"] or "none" for r in rows)),
        "constraint": {
            "energy_budget_violations": sum(
                int(r["energy_budget_violation_count"]) for r in rows),
            "deadline_violations": sum(
                int(r["deadline_violation_count"]) for r in rows),
            "invalid_mec_actions": sum(
                int(r["invalid_mec_action_count"]) for r in rows)},
    }


CSV_FIELDS = ["episode_id", "map", "index", "success", "osr", "spl",
              "ne_m", "steps", "d_sum_ms", "mean_step_latency_ms",
              "latency_regret_mean", "latency_min_mean", "e2e_ms_success",
              "energy_j", "energy_ratio", "attempts", "failure",
              "collision", "out_of_bounds", "min_dist_m", "path_len_m",
              "l_star_m", "sr_base_state"]


def main():
    stop = Path("/data/citynav_mec/logs/p9g/EVAL_DISABLED")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="run even when the EVAL_DISABLED marker exists")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--algorithm", default="",
                    choices=["", "dqn", "sac", "ppo", "td3", "ddpg"])
    ap.add_argument("--policy", default="",
                    choices=["", "min_latency", "max_quality", "weighted05"],
                    help="fixed expert-selection policy instead of a DRL agent")
    ap.add_argument("--history", default="",
                    help="training history.jsonl used to fix sr_base")
    ap.add_argument("--sr-base", type=float, default=None)
    ap.add_argument("--task-file", default="")
    ap.add_argument("--tasks-json", default="",
                    help="explicit task list JSON (e.g. dev300_tasks.json)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool", default="stage14r")
    ap.add_argument("--norm-file", default=NORM_FILE)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--step-cap", type=int, default=STEP_CAP)
    ap.add_argument("--reward-a", type=float, default=0.01,
                    help="gated reward success weight for mean_reward reporting")
    ap.add_argument("--reward-b", type=float, default=0.99)
    ap.add_argument("--d-upper-ms", type=float, default=80000.0)
    args = ap.parse_args()
    if stop.exists() and not args.force:
        print("EVAL_DISABLED marker present; exiting without running eval")
        return 0
    if args.step_cap != STEP_CAP:
        raise SystemExit(f"step cap fixed at {STEP_CAP}")
    if not args.policy and (not args.ckpt or not args.algorithm):
        raise SystemExit("--ckpt and --algorithm are required unless --policy is set")

    if args.sr_base is not None:
        sr_base = float(args.sr_base)
    elif args.history:
        succ = []
        for line in Path(args.history).read_text().splitlines()[-100:]:
            try:
                succ.append(1.0 if json.loads(line)["success"] else 0.0)
            except Exception:
                pass
        sr_base = float(np.mean(succ)) if succ else 0.5
    else:
        sr_base = 0.5

    cfg = load_config(ROOT17 / "configs/default.json")
    if args.tasks_json:
        tasks = load_dev_tasks(args.tasks_json, args.limit)
    else:
        tasks = load_tasks(args.task_file, args.limit)
    if args.num_shards > 1:
        tasks = tasks[args.shard::args.num_shards]
    pool = load_pool(args.pool, args.device)
    env = EpisodeEnv17(build_deployment_by_map(), args.device, pool.models,
                       load_norm_file(args.norm_file), cfg,
                       flops_map=pool.flops, state_e2e_from_pool=True,
                       step_cap=STEP_CAP)
    net = kind = None
    if not args.policy:
        ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
        pol = ck["policy"]
        hidden = int(ck.get("config", {}).get("hidden", 256))
        if args.algorithm == "dqn":
            net = QNet17(state_dim=129, hidden=hidden)
            net.load_state_dict(pol["q"]); kind = "q"
        elif args.algorithm in ("ppo", "sac"):
            net = ActorCritic17(state_dim=129, hidden=hidden)
            net.load_state_dict(pol["ac"]); kind = "ac"
        else:  # td3 / ddpg use the actor inside ActorCritic17
            net = ActorCritic17(state_dim=129, hidden=hidden)
            net.load_state_dict(pol["pi"]); kind = "ac"
        net.to(args.device).eval()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = [run_one(env, t, net, kind, cfg, sr_base, args.device,
                    policy=args.policy or None, pool=pool)
            for t in tasks]
    summary = summarize(rows, args.reward_a, args.reward_b, args.d_upper_ms)
    with (out / "journal.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    method = args.algorithm if not args.policy else f"fixed_{args.policy}"
    prov = {"method": method,
            "policy": args.policy or None,
            "policy_definition": ("min d_coll_ms" if args.policy == "min_latency"
                                  else "max pool.quality, tie min d_coll_ms"
                                  if args.policy == "max_quality" else
                                  "0.5*normalized quality + 0.5*(1-normalized latency)"
                                  if args.policy == "weighted05" else None),
            "pool": args.pool, "pool_sha": dict(pool.sha256),
            "norm_file": args.norm_file, "norm_sha": sha256(Path(args.norm_file)),
            "sr_base_state": sr_base, "step_cap": STEP_CAP,
            "success_radius_m": STOP_RADIUS, "n_tasks": len(tasks),
            "seconds": round(time.time() - t0, 1),
            "completed_episodes": len(rows),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if not args.policy:
        prov["ckpt"] = str(Path(args.ckpt).resolve())
        prov["ckpt_sha"] = sha256(Path(args.ckpt))
    (out / "summary.json").write_text(json.dumps({**summary, **prov},
                                                 indent=2) + "\n")
    (out / "eval_config.json").write_text(json.dumps(
        {**prov, "history": args.history or None,
         "task_file": args.task_file or None,
         "tasks_json": args.tasks_json or None,
         "shard": args.shard, "num_shards": args.num_shards}, indent=2) + "\n")
    print(json.dumps({**{k: prov.get(k) for k in
                         ("method", "ckpt_sha", "seconds", "n_tasks")},
                      **{k: summary[k] for k in
                         ("sr", "osr", "spl", "ne_m", "d_sum_ms",
                          "latency_regret_mean")}}, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
