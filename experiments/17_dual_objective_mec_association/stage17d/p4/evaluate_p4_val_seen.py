#!/usr/bin/env python3
"""Stage 17-P4 Val-Seen (2,498) closed-loop evaluation and P4 baselines.

Reuses Stage 17's EpisodeEnv17 / PoolSpec / policy loading / association
policies unchanged; adds:
  * the 2,498-task Val-Seen loader (Stage-14 manifest, task-id aligned),
  * per-task identity + SPL/NE/Stop/failure taxonomy/constraint telemetry,
  * sharding via --task-file, journal.jsonl + CSV + summary.json + failure
    analysis, and provenance (ckpt/manifest/pool SHA).

Evaluation is report-only: it never selects or updates a checkpoint.
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent          # stage17d/p4
ROOT17 = HERE.parents[1]                        # experiments/17_dual_objective_mec_association
REPO = ROOT17.parents[1]
for p in [ROOT17 / "src", ROOT17 / "stage17c", ROOT17 / "stage17d",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation"
                 "/11B_transformer_m_v4/scripts"]:
    sys.path.insert(0, str(p))

from config17 import load_config                        # noqa: E402
from env16 import build_deployment_by_map, load_norm    # noqa: E402
from env17 import EpisodeEnv17                          # noqa: E402
from pool17 import KEYS, load_pool                      # noqa: E402
from state17 import build_state17                       # noqa: E402
from evaluate17 import baseline_choice, greedy, load_policy  # noqa: E402
from logger17 import episode_record                     # noqa: E402

MANIFEST = (REPO / "experiments/06_closed_loop_success_rate"
            "/results/seed42/manifest.json")
STOP_RADIUS = 20.0
STEP_CAP = 200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    return tasks, manifest


def classify(rec: dict) -> str:
    if rec["success"]:
        return "success"
    f = rec.get("failure") or "unknown"
    if f == "collision":
        return "collision"
    if f == "out_of_bounds":
        return "out_of_bounds"
    if f == "step_cap":
        return "never_stop"
    if f == "premature_stop":
        return ("reached_but_not_stopped" if rec.get("osr")
                else "premature_stop")
    return f


def run_one(env, task, chooser, episode: int, cfg) -> dict:
    env.start(task)
    done = False
    while not done:
        a = chooser(env)
        _, done, _ = env.step(a)          # env.step(None) terminates cleanly
    rec = dataclasses.asdict(episode_record(env, episode, task, cfg))
    target = np.asarray([task["target_x"], task["target_y"]], np.float64)
    start = np.asarray([task["start_x"], task["start_y"]], np.float64)
    stop_dist = getattr(env, "stop_dist", None)
    stopped = bool(env.success or env.failure == "premature_stop")
    expert_sel = {k: 0 for k in KEYS}
    for i, v in enumerate(env.model_selection):
        expert_sel[env.nodes[i]["model_type"]] += int(v)
    rec.update({
        "episode_id": task["episode_id"],
        "split": task.get("split", "val_seen"),
        "index": int(task.get("index", -1)),
        "map": task["map"],
        "length_group": task.get("length_group"),
        "cohort": task.get("cohort"),
        "failure": env.failure,
        "taxonomy": classify({"success": bool(env.success),
                              "failure": env.failure,
                              "osr": int(env.success
                                         or env.min_dist <= STOP_RADIUS)}),
        "stopped": stopped,
        "stop_dist": (None if stop_dist is None else float(stop_dist)),
        "stop_reason": (env.failure if stopped
                        else (env.failure or "step_cap")),
        "collision": bool(env.collision),
        "out_of_bounds": bool(env.oob),
        "min_dist_m": float(env.min_dist),
        "final_pos": [float(v) for v in env.pos],
        "start": [float(v) for v in start],
        "target": [float(v) for v in target],
        "path_len_m": float(env.n_forward * cfg.forward_m),
        "l_star_m": float(np.linalg.norm(start - target)),
        "d_sum_ms": float(env.cumulative_coll_latency_ms),
        "energy_j": float(env.cumulative_energy_j),
        "energy_ratio": float(env.cumulative_energy_j)
        / max(env.energy_budget_j, 1e-9),
        "steps": int(env.step_idx),
        "attempts": int(env.service_attempt_count),
        "inferences": int(env.completed_inference_count),
        "executed_nav_actions": int(env.executed_navigation_action_count),
        "model_selection": [int(v) for v in env.model_selection],
        "expert_selection": expert_sel,
        "energy_budget_violation_count": int(env.energy_budget_violation_count),
        "deadline_violation_count": int(env.deadline_violation_count),
        "invalid_mec_action_count": int(env.invalid_mec_action_count),
    })
    rec.pop("service_latency_components", None)
    return rec


def _mean(xs):
    return float(np.mean(xs)) if xs else None


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def summarize_rows(rows: list[dict]) -> dict:
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    stopped = [r for r in rows if r["stopped"]]
    d = [float(r["d_sum_ms"]) for r in rows]
    sel = {k: 0 for k in KEYS}
    for r in rows:
        for k, v in (r.get("expert_selection") or {}).items():
            sel[k] = sel.get(k, 0) + int(v)
    total_sel = float(sum(sel.values()))
    taxonomy = Counter(r["taxonomy"] for r in rows)
    return {
        "n": n,
        "sr": _mean([1.0 if r["success"] else 0.0 for r in rows]),
        "osr": _mean([float(r["osr"]) for r in rows]),
        "spl": _mean([float(r["spl"]) for r in rows]),
        "ne_m": _mean([float(r["ne_m"]) for r in rows]),
        "mean_steps": _mean([float(r["steps"]) for r in rows]),
        "d_sum_ms": _mean(d),
        "d_sum_success_ms": _mean([float(r["d_sum_ms"]) for r in succ]),
        "d_sum_failure_ms": _mean([float(r["d_sum_ms"]) for r in fail]),
        "d_sum_p50_ms": _pct(d, 50),
        "d_sum_p95_ms": _pct(d, 95),
        "energy_j": _mean([float(r["energy_j"]) for r in rows]),
        "energy_ratio": _mean([float(r["energy_ratio"]) for r in rows]),
        "stop_rate": (len(stopped) / n) if n else None,
        "stop_success_rate": (len(succ) / n) if n else None,
        "stop_precision": (len(succ) / len(stopped)) if stopped else None,
        "collisions": sum(1 for r in rows if r["collision"]),
        "out_of_bounds": sum(1 for r in rows if r["out_of_bounds"]),
        "step_cap": sum(1 for r in rows if r["failure"] == "step_cap"),
        "constraint": {
            "energy_budget_violations": sum(
                int(r["energy_budget_violation_count"]) for r in rows),
            "deadline_violations": sum(
                int(r["deadline_violation_count"]) for r in rows),
            "invalid_mec_actions": sum(
                int(r["invalid_mec_action_count"]) for r in rows),
        },
        "failure_taxonomy": dict(taxonomy),
        "model_selection_share": {
            k: (float(sel[k]) / total_sel if total_sel else None) for k in KEYS},
        "model_selection_counts": {k: int(sel[k]) for k in KEYS},
    }


CSV_FIELDS = ["episode_id", "split", "index", "map", "length_group", "cohort",
              "success", "osr", "spl", "ne_m", "steps", "stopped", "stop_dist",
              "stop_reason", "failure", "taxonomy", "collision",
              "out_of_bounds", "d_sum_ms", "energy_j", "energy_ratio",
              "attempts", "inferences", "executed_nav_actions", "min_dist_m",
              "path_len_m", "l_star_m"]


def write_method(out: Path, rows: list[dict], summary: dict, provenance: dict):
    out.mkdir(parents=True, exist_ok=True)
    journal = out / "journal.jsonl"
    with journal.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    (out / "summary.json").write_text(json.dumps(
        {**summary, **provenance}, indent=2) + "\n", encoding="utf-8")
    ex = {k: [r["episode_id"] for r in rows if r["taxonomy"] == k][:20]
          for k in sorted(set(r["taxonomy"] for r in rows))}
    (out / "failure_analysis.json").write_text(json.dumps({
        "counts": dict(Counter(r["taxonomy"] for r in rows)),
        "examples": ex,
        "collisions": [r["episode_id"] for r in rows if r["collision"]][:20],
        "out_of_bounds": [r["episode_id"] for r in rows
                          if r["out_of_bounds"]][:20],
    }, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--algorithm", default="")
    ap.add_argument("--baselines", default="random,min_latency,max_quality")
    ap.add_argument("--task-file", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool", choices=["v1", "v2", "p4"], default="p4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--step-cap", type=int, default=STEP_CAP)
    args = ap.parse_args()
    if args.step_cap != STEP_CAP:
        raise SystemExit(f"P4 evaluation fixes step cap at {STEP_CAP}")
    if not args.ckpt and not args.baselines:
        raise SystemExit("nothing to evaluate")

    cfg = load_config(ROOT17 / "configs/default.json")
    tasks, manifest = load_tasks(args.task_file, args.limit)
    pool = load_pool(args.pool, args.device)
    env = EpisodeEnv17(build_deployment_by_map(), args.device, pool.models,
                       load_norm(), cfg, flops_map=pool.flops,
                       state_e2e_from_pool=(args.pool == "p4"),
                       step_cap=STEP_CAP)
    sha_path = MANIFEST.with_name(MANIFEST.name + ".sha256")
    if not sha_path.exists():
        sha_path = MANIFEST.with_name(MANIFEST.stem + ".sha256")
    provenance = {
        "manifest": str(MANIFEST), "manifest_sha": sha_path.read_text().strip(),
        "pool": args.pool, "pool_sha": dict(pool.sha256),
        "pool_flops": dict(pool.flops), "pool_quality": dict(pool.quality),
        "step_cap": STEP_CAP, "success_radius_m": STOP_RADIUS,
        "seed": args.seed, "n_tasks": len(tasks),
    }
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.ckpt:
        if not args.algorithm:
            raise SystemExit("--ckpt requires --algorithm")
        net, kind = load_policy(args.ckpt, args.algorithm, args.device)

        def chooser(e):
            s, meta = build_state17(e, cfg)
            return greedy(net, kind, s, meta["feasible_mec_mask"], args.device)

        t0 = time.time()
        rows = [run_one(env, t, chooser, i, cfg) for i, t in enumerate(tasks)]
        prov = {**provenance, "method": args.algorithm,
                "ckpt": str(Path(args.ckpt).resolve()),
                "ckpt_sha": sha256(Path(args.ckpt)),
                "seconds": round(time.time() - t0, 1)}
        write_method(out_root, rows, summarize_rows(rows), prov)
        print(json.dumps({**{k: prov[k] for k in ("method", "ckpt_sha",
                                                  "seconds")},
                          **{k: summarize_rows(rows)[k] for k in
                             ("n", "sr", "osr", "spl", "ne_m", "d_sum_ms")}},
                         indent=1))

    for name in [b for b in args.baselines.split(",") if b]:
        rng = np.random.default_rng(args.seed)
        t0 = time.time()
        rows = [run_one(env, t,
                        lambda e, n=name: baseline_choice(
                            n, e.candidate_table(), rng, pool.quality),
                        i, cfg)
                for i, t in enumerate(tasks)]
        prov = {**provenance, "method": name,
                "seconds": round(time.time() - t0, 1)}
        write_method(out_root / name, rows, summarize_rows(rows), prov)
        print(json.dumps({k: prov[k] for k in ("method", "seconds")}, indent=1))

    (out_root / "eval_config.json").write_text(json.dumps({
        **provenance, "ckpt": args.ckpt or None,
        "algorithm": args.algorithm or None,
        "baselines": [b for b in args.baselines.split(",") if b],
        "task_file": args.task_file or None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
