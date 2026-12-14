#!/usr/bin/env python3
"""Aggregate K7 frozen-policy evaluation journals (Dev-300 or Val-Seen)."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K7 = HERE.parent


def agg(path):
    rows = ([json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            if path.exists() else [])
    if not rows:
        return None
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    fc = Counter(r["failure"] for r in fail)
    sh = Counter()
    for r in rows:
        for k, v in r["expert_selection"].items():
            sh[k] += v
    tot = sum(sh.values()) or 1
    return {
        "n": len(rows), "sr": np.mean([r["success"] for r in rows]),
        "e2e": np.mean([r["d_sum_ms"] for r in rows]),
        "e2e_succ": np.mean([r["d_sum_ms"] for r in succ]) if succ else np.nan,
        "e2e_fail": np.mean([r["d_sum_ms"] for r in fail]) if fail else np.nan,
        "steps": np.mean([r["steps"] for r in rows]),
        "steps_succ": np.mean([r["steps"] for r in succ]) if succ else np.nan,
        "steps_fail": np.mean([r["steps"] for r in fail]) if fail else np.nan,
        "regret": np.mean([r["regret_mean"] for r in rows]),
        "step_latency": np.mean([r["mean_step_latency_ms"] for r in rows]),
        "ne": np.mean([r["ne_m"] for r in rows]),
        "premature": fc.get("premature_stop", 0) / len(rows),
        "step_cap": fc.get("step_cap", 0) / len(rows),
        "oob": fc.get("out_of_bounds", 0) / len(rows),
        "collision": fc.get("collision", 0) / len(rows),
        "reached_not_stopped": sum(1 for r in rows
                                   if r["reached_not_stopped"]) / len(rows),
        "shares": {k: sh[k] / tot for k in ("small", "medium", "ts", "tm", "large")},
        "sr_base": rows[0].get("sr_base_context"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", default=str(K7 / "journal"))
    ap.add_argument("--out-prefix", default="K7_DEV300_EVAL")
    args = ap.parse_args()
    j = Path(args.journal)
    files = sorted(j.glob("*/*.jsonl"))
    out = []
    for f in files:
        run = f.parent.name
        ep = int(f.stem.replace("ep", ""))
        a = agg(f)
        if not a:
            continue
        out.append({"run": run, "checkpoint_episode": ep, **a,
                    **{f"share_{k}": v for k, v in a["shares"].items()}})
    if not out:
        print("no journals")
        return
    p = K7 / "reports" / f"{args.out_prefix}.csv"
    flat = [{k: v for k, v in r.items() if k != "shares"} for r in out]
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader(); w.writerows(flat)
    lines = ["# K7 冻结策略评测汇总", "",
             "| Run | Ckpt | n | SR | E2E | E2E_succ | E2E_fail | Steps | Steps_succ | Regret | Premature | StepCap | OOB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in out:
        lines.append(
            f"| {r['run']} | {r['checkpoint_episode']} | {r['n']} | "
            f"{r['sr']*100:.1f}% | {r['e2e']:.0f} | {r['e2e_succ']:.0f} | "
            f"{r['e2e_fail']:.0f} | {r['steps']:.1f} | {r['steps_succ']:.1f} | "
            f"{r['regret']:.1f} | {r['premature']*100:.1f}% | "
            f"{r['step_cap']*100:.1f}% | {r['oob']*100:.1f}% |")
    lines += ["", "OSR/SPL/nDTW 不在现有评测器支持范围。"]
    (K7 / "reports" / f"{args.out_prefix}.md").write_text("\n".join(lines) + "\n")
    print("wrote", p, len(out), "checkpoints")


if __name__ == "__main__":
    main()
