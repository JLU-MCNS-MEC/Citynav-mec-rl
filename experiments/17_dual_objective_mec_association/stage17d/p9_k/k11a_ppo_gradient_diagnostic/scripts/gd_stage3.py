#!/usr/bin/env python3
"""Build lightweight stage-3 milestone summaries at 1000/2000/3000 episodes.

Reads only this experiment's history.jsonl and gradient_logs/updates; writes
data/stage_ep{N}_training_summary.csv and data/stage_ep{N}_gradient_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd
import gd_state as gs


def m100(rows):
    w = rows[-100:]
    if not w:
        return {"n": 0, "reward_m100": None, "sr_m100": None, "latency_ms_m100": None}
    r = sum(float(x.get("episode_reward", 0.0)) for x in w) / len(w)
    succ = [x for x in w if bool(x.get("success"))]
    sr = len(succ) / len(w)
    lat = statistics.mean([float(x.get("success_single_step_latency_ms", x.get("mean_step_latency_ms", 0.0)) or 0.0)
                           for x in succ]) if succ else None
    return {"n": len(w), "reward_m100": r, "sr_m100": sr, "latency_ms_m100": lat,
            "n_success": len(succ)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True)
    args = ap.parse_args()
    N = int(args.episode)
    hist = RUN_DIR_HIST = gd.RUN_DIR / "history.jsonl"
    rows = []
    if hist.exists():
        for ln in hist.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if int(d.get("episode", 0) or 0) <= N:
                rows.append(d)
    outdir = gd.DATA
    outdir.mkdir(parents=True, exist_ok=True)
    windows = [("1-100", 1, 100), ("101-500", 101, 500), ("501-1000", 501, 1000),
               ("1-1000", 1, 1000), ("1-2000", 1, 2000), ("1-3000", 1, 3000)]
    summary_rows = []
    for label, a, b in windows:
        if a > N:
            continue
        w = [r for r in rows if a <= int(r.get("episode", 0) or 0) <= min(b, N)]
        m = m100(w)
        summary_rows.append({"episode_milestone": N, "window": label,
                             "n": len(w), "reward_mean": statistics.mean([float(x.get("episode_reward", 0.0)) for x in w]) if w else None,
                             "sr": (sum(1 for x in w if x.get("success")) / len(w)) if w else None,
                             "reward_m100": m["reward_m100"], "sr_m100": m["sr_m100"],
                             "latency_ms_m100": m["latency_ms_m100"]})
    csv_path = outdir / f"stage_ep{N}_training_summary.csv"
    gd.write_csv(csv_path, summary_rows, list(summary_rows[0].keys()) if summary_rows else
                        ["episode_milestone", "window", "n", "reward_mean", "sr", "reward_m100", "sr_m100", "latency_ms_m100"])
    ups_all = gs.load_updates()
    ups = [u for u in ups_all if int((u.get("update") or {}).get("episode_end", 10 ** 9) or 0) <= N]
    agg = gs.aggregate_grad(ups) if ups else {"n_updates": 0, "n_minibatches": 0}
    st = gd.read_json(gd.RUN_DIR / "status_runtime.json", {}) or {}
    out = {"stage": f"stage3_ep{N}", "generated_at": gd.now_bjt(), "episode_milestone": N,
           "history_rows_total": len(rows), "last_episode": max([int(r.get("episode", 0) or 0) for r in rows]) if rows else None,
           "training": {"last_status": st,
                        "reward_m100": summary_rows[-1]["reward_m100"] if summary_rows else None,
                        "sr_m100": summary_rows[-1]["sr_m100"] if summary_rows else None,
                        "latency_ms_m100": summary_rows[-1]["latency_ms_m100"] if summary_rows else None},
           "gradient_interim": agg,
           "note": "Interim stage-3 milestone summary; partial training; final full analysis in Stage 4."}
    jpath = outdir / f"stage_ep{N}_gradient_summary.json"
    gd.write_json_atomic(jpath, out)
    print(json.dumps({"ok": True, "episode": N, "csv": str(csv_path), "json": str(jpath),
                      "updates": agg.get("n_updates"), "minibatches": agg.get("n_minibatches")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
