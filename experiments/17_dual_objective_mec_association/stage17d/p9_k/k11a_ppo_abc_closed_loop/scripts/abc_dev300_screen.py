#!/usr/bin/env python3
"""Dev-300 C1 screening for K11-A PPO improvement A/B/C.

Loads frozen environment + expert pool once per group/GPU and evaluates all
11 candidate checkpoints (Episode 1000..6000 step 500) on the 300 Dev-300 tasks
in exact manifest order. Each checkpoint candidate has its own journal/DONE
under <out-root>/ep<ep>; resume is strict and audit-verified.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic
import k10_common as k10c
import abc_eval_worker as ew


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B", "C"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--episodes", default="1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    variant = args.variant
    variant_name = ic.VARIANT_MAP[variant]
    episodes = [int(x) for x in args.episodes.split(",") if x.strip()]
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "2")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tasks_all, mpath, msha = ic.load_tasks("dev300")
    tasks = tasks_all[:args.max_tasks] if args.max_tasks else tasks_all
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.ckpt_root)
    lockf = open(out_root / "screen.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER SCREEN HOLDS LOCK", out_root, flush=True)
        return 3
    qt, q_sr, q_f1, q_sr64, q_map = ic.load_quality_tables()
    pool, env_cfg, env, ctx = ic.make_env(args.device)
    print(f"SCREEN_START {variant_name} device={args.device} tasks={len(tasks)} candidates={episodes}", flush=True)
    prog = {"variant": variant_name, "variant_key": variant, "device": args.device,
            "n_tasks": len(tasks), "candidates": episodes, "status": {}, "started_at": ic.now_bjt()}
    ic.write_json_atomic(out_root / "screen_progress.json", prog)
    for ep in episodes:
        ck_path = ckpt_root / f"stage_{ep}.pt"
        cand_out = out_root / (f"ep{ep}" + (f"_smoke{args.max_tasks}" if args.max_tasks else ""))
        cand_out.mkdir(parents=True, exist_ok=True)
        if not ck_path.exists():
            prog["status"][str(ep)] = {"status": "checkpoint_missing", "path": str(ck_path)}
            ic.write_json_atomic(out_root / "screen_progress.json", prog)
            print(f"[{ep}] checkpoint missing {ck_path}", flush=True)
            continue
        ck_sha = ic.sha256_file(ck_path)
        jp = cand_out / "journal.jsonl"; done_p = cand_out / "DONE"
        rows = []
        hist = deque(maxlen=k10c.HIST_WINDOW)
        if done_p.exists() and not args.max_tasks:
            try:
                rows0 = ew.load_journal_rows(jp)
                aud0 = ew.audit_rows(rows0, tasks, variant, ep, ck_sha)
                if aud0["audit_pass"] and len(rows0) == len(tasks):
                    prog["status"][str(ep)] = {"status": "done", "n": len(rows0), "sha256": ck_sha}
                    ic.write_json_atomic(out_root / "screen_progress.json", prog)
                    print(f"[{ep}] already done n={len(rows0)}", flush=True)
                    continue
                ew.archive_invalid_output(cand_out, "existing DONE journal failed audit")
                rows = []
            except Exception as e:
                ew.archive_invalid_output(cand_out, f"existing DONE journal unreadable: {type(e).__name__}: {e}")
                rows = []
        else:
            try:
                rows = ew.load_journal_rows(jp)
                if len(rows) > len(tasks):
                    raise RuntimeError(f"journal rows {len(rows)} > tasks {len(tasks)}")
                ew.normalize_rows_prior(rows, tasks, variant, ep, ck_sha, ck_path)
                for i, r in enumerate(rows):
                    exp_before = float(k10c.sr_estimate(hist)[0])
                    if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
                        raise RuntimeError(f"history_sr_before mismatch row {i}")
                    hist.append(1 if bool(r.get("success")) else 0)
                    exp_after = float(k10c.sr_estimate(hist)[0])
                    if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
                        raise RuntimeError(f"history_sr_after mismatch row {i}")
            except Exception as e:
                ew.archive_invalid_output(cand_out, f"{type(e).__name__}: {e}")
                rows = []; hist = deque(maxlen=k10c.HIST_WINDOW)
        start = len(rows)
        if start == len(tasks) and not args.max_tasks:
            aud = ew.audit_rows(rows, tasks, variant, ep, ck_sha)
            if not aud["audit_pass"]:
                ew.archive_invalid_output(cand_out, f"complete journal audit failed: {aud['errors'][:3]}")
                rows = []; hist = deque(maxlen=k10c.HIST_WINDOW); start = 0
            else:
                met = ic.compute_metrics(rows)
                comp = {"job_id": f"dev300:{variant_name}:ep{ep}", "split": "dev300",
                        "variant_key": variant, "variant": variant_name, "checkpoint_episode": ep,
                        "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                        "n_rows": len(rows), "audit_pass": True, "metrics": met,
                        "extra_diag": ew.aggregate_eval_diag(rows), "finished_at": ic.now_bjt()}
                ic.write_json_atomic(cand_out / "complete.json", comp); done_p.write_text("done\n")
                prog["status"][str(ep)] = {"status": "done", "n": len(rows), "sha256": ck_sha}
                ic.write_json_atomic(out_root / "screen_progress.json", prog)
                print(f"[{ep}] already complete n={len(rows)}", flush=True)
                continue
        ck, ag = ic.load_policy_for_eval(ck_path, variant, args.device)
        if int(ck.get("episode", -1)) != int(ep):
            raise SystemExit(f"checkpoint ep {ck.get('episode')} != {ep}")
        if dict(ck.get("predictor_sha", {})) != dict(ctx.sha):
            raise SystemExit("predictor SHA mismatch")
        reward = ic.make_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
        meta = {"job_id": f"dev300:{variant_name}:ep{ep}", "split": "dev300",
                "variant_key": variant, "variant": variant_name, "checkpoint_episode": ep,
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                "device": args.device, "seed": args.seed, "manifest_sha256": msha,
                "n_tasks_expected": len(tasks), "max_tasks_smoke": args.max_tasks or None,
                "started_or_resumed_at": ic.now_bjt()}
        rmp = cand_out / "run_meta.json"
        if not rmp.exists():
            ic.write_json_atomic(rmp, meta)
        t0 = time.time(); n_new = 0
        with open(jp, "a", encoding="utf-8") as jf:
            for oi in range(start, len(tasks)):
                task = tasks[oi]
                res = ew.eval_one_task(env, env_cfg, reward, ctx, ag, variant, q_sr, q_f1,
                                       q_sr64, args.device, task, q_map)
                row = {"split": "dev300", "variant_key": variant, "variant": variant_name,
                       "experiment": variant_name, "strategy_key": variant_name,
                       "algorithm": "ppo", "strategy_name": variant_name,
                       "checkpoint_episode": ep, "checkpoint_path": str(ck_path),
                       "checkpoint_sha256": ck_sha, "task_index": int(task["index"]),
                       "task_id": task["episode_id"], "order_idx": int(oi),
                       "map": task["map"], "map_id": task["map"], **res, "timestamp": time.time()}
                jf.write(json.dumps(row, ensure_ascii=False, default=ic._json_default) + "\n")
                jf.flush(); os.fsync(jf.fileno())
                rows.append(row); n_new += 1
                if n_new % 10 == 0 or oi + 1 == len(tasks):
                    el = time.time() - t0; rate = n_new / max(el, 1e-9)
                    eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                    prog["status"][str(ep)] = {"status": "running", "completed": len(rows),
                                               "total": len(tasks), "rate_per_min": rate * 60,
                                               "eta_sec": eta, "sha256": ck_sha}
                    ic.write_json_atomic(out_root / "screen_progress.json", prog)
                    print(f"[{variant_name} ep{ep}] {len(rows)}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min", flush=True)
        aud = ew.audit_rows(rows, tasks, variant, ep, ck_sha)
        if not aud["audit_pass"]:
            raise SystemExit(f"[{ep}] final audit failed: {aud['errors'][:10]}")
        met = ic.compute_metrics(rows)
        extra = ew.aggregate_eval_diag(rows)
        comp = {"job_id": f"dev300:{variant_name}:ep{ep}", "split": "dev300",
                "variant_key": variant, "variant": variant_name, "checkpoint_episode": ep,
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                "n_rows": len(rows), "audit_pass": True, "metrics": met,
                "extra_diag": extra, "audit": aud, "finished_at": ic.now_bjt(),
                "elapsed_sec": time.time() - t0}
        ic.write_json_atomic(cand_out / "complete.json", comp)
        done_p.write_text("done\n")
        prog["status"][str(ep)] = {"status": "done", "n": len(rows), "sha256": ck_sha,
                                   "dev300_avg_reward": met.get("avg_reward"),
                                   "dev300_sr": met.get("sr")}
        ic.write_json_atomic(out_root / "screen_progress.json", prog)
        print(f"[{variant_name} ep{ep}] DONE avg_reward={met.get('avg_reward'):.8f} sr={met.get('sr'):.6f} L_succ={met.get('success_avg_single_step_latency_ms')}", flush=True)
        del ck, ag
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ic.write_json_atomic(out_root / "screen_progress.json", {**prog, "finished_at": ic.now_bjt(), "status_all": "done"})
    (out_root / "SCREEN_DONE").write_text(ic.now_bjt() + "\n")
    print(f"SCREEN_DONE {variant_name}", flush=True)


if __name__ == "__main__":
    main()
