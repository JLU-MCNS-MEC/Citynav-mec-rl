#!/usr/bin/env python3
"""K7-D-SR Phase 1: expert-only closed-loop navigation evaluation on fixed Dev-300.

For each calibration task, a single frozen expert model is used for the entire
episode.  The evaluator reuses the formal K2Env/EpisodeEnv17 perception, expert
input construction, normalization, navigation action execution and termination
semantics, but bypasses MEC association/communication/deployment feasibility:
no MEC node is selected, no latency/energy/coverage constraint is applied, and
no other expert is ever invoked.  The output measures each expert's own
navigation capability on the shared calibration task set, NOT end-edge system
performance under MEC constraints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SR = HERE.parent
K7ROOT = SR.parent
P9K = K7ROOT.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
for p in [P9K / "scripts", K7ROOT / "k7d/scripts", HERE]:
    sys.path.insert(0, str(p))

os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
import k_common as kc  # noqa: E402
import train17c as base  # noqa: E402
from pool17 import load_pool  # noqa: E402
from env16 import NORMALIZED, STOP_RADIUS, FORWARD_M  # noqa: E402

DEV_MANIFEST = P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
NORM_FILE = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
EXPERTS = ("small", "medium", "ts", "tm", "large")


def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32),
                np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def normalize_landmark_inputs(env):
    from env17 import landmark_inputs
    return landmark_inputs(env.belief, env.empty_cands)


@torch.no_grad()
def expert_nav_action(env, expert, percept):
    """Exact EpisodeEnv17.decide input construction with fixed expert mtype."""
    belief_feat = percept["belief_feat"]
    match_feat = percept["match_feat"]
    pose_h = percept["pose_h"]
    if expert in NORMALIZED:
        belief_feat = ((belief_feat - env.norm["belief"][0]) /
                       env.norm["belief"][1]).astype(np.float32)
        match_feat = ((match_feat - env.norm["match"][0]) /
                      env.norm["match"][1]).astype(np.float32)
        pose_h = ((pose_h - env.norm["history_pose"][0]) /
                  env.norm["history_pose"][1]).astype(np.float32)
    batch = {
        "current": percept["cur"],
        "target_emb": torch.from_numpy(env.gdesc[None].copy()).to(env.device),
        "history_vis": torch.from_numpy(percept["vis"]).to(env.device),
        "history_pose": torch.from_numpy(pose_h).to(env.device),
        "history_action": torch.from_numpy(percept["act_h"]).to(env.device),
        "history_mask": torch.from_numpy(percept["hmask"]).to(env.device),
        "belief": torch.from_numpy(belief_feat[None].copy()).to(env.device),
        "match": torch.from_numpy(match_feat[None].copy()).to(env.device),
        "landmarks": torch.from_numpy(
            normalize_landmark_inputs(env)).to(env.device),
        "states": torch.from_numpy(
            np.asarray([[env.pos[0], env.pos[1], env.yaw]], np.float32)).to(env.device),
    }
    logits = env.models[expert](batch)
    return int(logits.argmax(-1).item())


def run_task(env, expert, task):
    env.start(task)
    env.clear_cache()
    start_dist = float(np.linalg.norm(env.pos - env.target))
    min_dist = start_dist
    action_counts = [0, 0, 0, 0]
    l_star = start_dist
    while not env.done:
        percept = env.perceive()
        nav_action = expert_nav_action(env, expert, percept)
        action_counts[int(nav_action)] += 1
        env.transition(nav_action, percept)
        env.clear_cache()
        dist_now = float(np.linalg.norm(env.pos - env.target))
        min_dist = min(min_dist, dist_now)
        if env.step_idx > env.step_cap + 5:
            raise RuntimeError("step cap overrun")
    final_dist = float(np.linalg.norm(env.pos - env.target))
    success = bool(env.success)
    failure = env.failure or ("success" if success else "unknown")
    path_len = float(env.n_forward * FORWARD_M)
    spl = (success * min(1.0, l_star / path_len)) if path_len > 0 else float(success)
    return {
        "success": success, "failure": failure, "steps": int(env.step_idx),
        "stop_dist_m": (float(env.stop_dist) if env.stop_dist is not None else None),
        "final_dist_m": final_dist, "ne_m": final_dist,
        "min_dist_m": float(min_dist), "osr": bool(min_dist <= STOP_RADIUS),
        "spl": float(spl), "path_len_m": path_len, "l_star_m": float(l_star),
        "action_counts": {"Stop": int(action_counts[0]), "Forward": int(action_counts[1]),
                          "TurnLeft": int(action_counts[2]), "TurnRight": int(action_counts[3])},
    }


def summarize(rows, n_expected=300):
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    fc = Counter(r["failure"] for r in fail)
    def mean(xs):
        return float(np.mean(xs)) if xs else None
    return {
        "n_tasks": n, "n_expected": n_expected, "n_success": len(succ),
        "n_fail": len(fail), "SR": len(succ) / n if n else None,
        "mean_steps": mean([r["steps"] for r in rows]),
        "success_mean_steps": mean([r["steps"] for r in succ]),
        "failure_mean_steps": mean([r["steps"] for r in fail]),
        "premature_stop_count": fc.get("premature_stop", 0),
        "premature_stop_rate": fc.get("premature_stop", 0) / n if n else None,
        "out_of_bounds_count": fc.get("out_of_bounds", 0),
        "out_of_bounds_rate": fc.get("out_of_bounds", 0) / n if n else None,
        "collision_count": fc.get("collision", 0),
        "collision_rate": fc.get("collision", 0) / n if n else None,
        "step_cap_count": fc.get("step_cap", 0),
        "step_cap_rate": fc.get("step_cap", 0) / n if n else None,
        "other_failure_count": sum(v for k, v in fc.items() if k not in
                                   ("premature_stop", "out_of_bounds", "collision", "step_cap")),
        "final_ne_mean_m": mean([r["ne_m"] for r in rows]),
        "final_ne_success_mean_m": mean([r["ne_m"] for r in succ]),
        "final_ne_failure_mean_m": mean([r["ne_m"] for r in fail]),
        "osr": mean([1.0 if r["osr"] else 0.0 for r in rows]),
        "spl_mean": mean([r["spl"] for r in rows]),
        "failure_counts": dict(fc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True, choices=list(EXPERTS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", default=str(DEV_MANIFEST))
    ap.add_argument("--out-root", default="/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    manifest_sha = sha256_file(args.manifest)
    raw = json.loads(Path(args.manifest).read_text())
    tasks = raw["tasks"]
    if args.limit:
        tasks = tasks[:args.limit]
    out_dir = Path(args.out_root) / args.expert
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "journal.jsonl"
    # load existing rows safely (drop trailing partial line)
    done = {}
    if jp.exists():
        data = jp.read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n")
            with jp.open("r+b") as f:
                f.truncate(cut + 1 if cut >= 0 else 0)
            data = data[:cut + 1 if cut >= 0 else 0]
        for ln in data.decode("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["episode_id"]] = r
    # verify existing journal is an ordered prefix of tasks
    exp_ids = [t["episode_id"] for t in tasks]
    existing = [r for r in sorted(done.values(), key=lambda r: r["order_idx"])]
    if any(r["order_idx"] != i or r["episode_id"] != exp_ids[i] for i, r in enumerate(existing)):
        raise SystemExit(f"journal prefix/order mismatch in {jp}")
    pending = [(i, t) for i, t in enumerate(tasks) if t["episode_id"] not in done]
    if not pending:
        print(f"[{args.expert}] already complete {len(existing)}/{len(tasks)}")
    else:
        pool = load_pool("stage14r", args.device, verify_sha=True)
        env_cfg = base.load_config(str(
            REPO / "experiments/17_dual_objective_mec_association/stage17d/"
            "p9_g_positive_linear_reward/configs/env500.json"))
        env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                       load_norm_file(NORM_FILE), env_cfg, flops_map=pool.flops,
                       state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
        env.expert_quality = dict(pool.quality)
        ckpt = pool.checkpoints[args.expert]
        ckpt_sha = sha256_file(ckpt)
        t0 = time.time()
        n_new = 0
        with jp.open("a") as jf:
            for oi, task in pending:
                res = run_task(env, args.expert, task)
                rec = {
                    "protocol": "k7d_sr_expert_only_v1", "expert": args.expert,
                    "expert_checkpoint": ckpt, "expert_checkpoint_sha256": ckpt_sha,
                    "calibration_task_set": "fixed Dev-300 (training-side calibration; not independent generalization)",
                    "manifest_path": str(args.manifest), "manifest_sha256": manifest_sha,
                    "task_id": task["episode_id"], "episode_id": task["episode_id"],
                    "order_idx": int(oi), "index": int(task["index"]), "map": task["map"],
                    "start": [float(task["start_x"]), float(task["start_y"]), float(task["start_yaw"])],
                    "target": [float(task["target_x"]), float(task["target_y"])],
                    "step_cap": int(env.step_cap), "mec_association_used": False,
                    "mec_feasibility_constraints_used": False,
                    "expert_weights_frozen": True,
                    **res, "seconds": round(time.time() - t0, 3),
                    "timestamp": time.time(),
                }
                jf.write(json.dumps(rec) + "\n"); jf.flush()
                done[rec["episode_id"]] = rec
                n_new += 1
                if n_new % 10 == 0 or oi == len(tasks) - 1:
                    rate = n_new / max(time.time() - t0, 1e-9)
                    print(f"[{args.expert}] {len(done)}/{len(tasks)} {rate*60:.2f}/min "
                          f"eta={(len(tasks)-len(done))/max(rate,1e-9)/60:.1f}min", flush=True)
    # final validation in manifest order
    rows = []
    seen = set()
    for i, t in enumerate(tasks):
        if t["episode_id"] in done:
            r = done[t["episode_id"]]
            if r["order_idx"] != i or r["episode_id"] != exp_ids[i]:
                raise SystemExit(f"order mismatch final {i} {t['episode_id']}")
            if r["expert_checkpoint_sha256"] != sha256_file(Path(r["expert_checkpoint"])):
                raise SystemExit("checkpoint sha changed during evaluation")
            if r["manifest_sha256"] != manifest_sha:
                raise SystemExit("manifest sha mismatch")
            rows.append(r); seen.add(r["episode_id"])
    complete = len(rows) == len(tasks) and len(seen) == len(tasks)
    # rewrite canonical ordered journal if complete or as prefix
    tmp = jp.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(jp)
    s = summarize(rows, n_expected=len(tasks))
    pool_cfg_path = REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
    pool_cfg = json.loads(pool_cfg_path.read_text())
    ecfg = pool_cfg["experts"][args.expert]
    s.update({"expert": args.expert, "complete": bool(complete), "manifest_sha256": manifest_sha,
              "checkpoint": ecfg["checkpoint"], "checkpoint_sha256": ecfg["sha256"],
              "pool_config_sha256": sha256_file(pool_cfg_path),
              "protocol": "k7d_sr_expert_only_v1", "mec_association_used": False,
              "mec_feasibility_constraints_used": False, "device": args.device,
              "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    if complete and not args.limit:
        (out_dir / "complete.json").write_text(json.dumps(
            {"complete": True, "n_rows": len(rows), "expected": len(tasks),
             "expert": args.expert, "checkpoint_sha256": s["checkpoint_sha256"],
             "manifest_sha256": manifest_sha, "SR": s["SR"]}, indent=1) + "\n")
        (out_dir / "DONE").write_text("ok\n")
    print(f"DONE_EXPERT_EVAL {args.expert} rows={len(rows)}/{len(tasks)} complete={complete} "
          f"SR={s['SR']}", flush=True)
    return 0 if complete or args.limit else 2


if __name__ == "__main__":
    raise SystemExit(main())
