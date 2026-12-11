#!/usr/bin/env python3
"""Merge shard results of the 2498-task Val-Seen evaluation.

Reads /data/citynav_mec/runs/p9g_eval_2498/<method>/shard*/journal.jsonl,
recomputes the summary with the evaluator's own summarize(), writes
<method>/summary_merged.json and <method>/episodes.csv, plus a compact
all-methods table (summary_table.json / summary_table.csv).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
EVAL = P9 / "scripts/eval_p9g_revised.py"
ROOT = Path("/data/citynav_mec/runs/p9g_eval_2498")

spec = importlib.util.spec_from_file_location("eval_p9g_revised", EVAL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def load_journal(path: Path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    ROOT = Path(args.root)
    table = []
    for mdir in sorted(ROOT.glob("*")):
        if not mdir.is_dir():
            continue
        rows = []
        shards = sorted(mdir.glob("shard*/journal.jsonl"))
        for j in shards:
            rows.extend(load_journal(j))
        if not rows:
            continue
        summary = mod.summarize(rows)
        (mdir / "summary_merged.json").write_text(json.dumps(
            {"method": mdir.name, "shards": len(shards), "n": len(rows),
             **summary}, indent=2) + "\n")
        with (mdir / "episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=mod.CSV_FIELDS, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        table.append({"method": mdir.name, "n": summary["n"],
                      "sr": summary["sr"], "osr": summary["osr"],
                      "spl": summary["spl"], "ne_m": summary["ne_m"],
                      "d_sum_ms": summary["d_sum_ms"],
                      "d_sum_success_ms": summary["d_sum_success_ms"],
                      "d_per_success_ms": summary["d_per_success_ms"],
                      "mean_reward": summary["mean_reward"],
                      "g_eval": summary["g_eval"],
                      "d_sum_p50_ms": summary["d_sum_p50_ms"],
                      "d_sum_p95_ms": summary["d_sum_p95_ms"],
                      "latency_regret_mean": summary["latency_regret_mean"]})
        print(mdir.name, json.dumps({k: summary[k] for k in
                                     ("n", "sr", "d_sum_ms",
                                      "d_sum_success_ms", "d_sum_p95_ms")}))
    table.sort(key=lambda r: (r["method"] not in ("min_latency", "max_quality",
                                                  "weighted05"), -r["sr"]))
    (ROOT / "summary_table.json").write_text(json.dumps(table, indent=2) + "\n")
    with (ROOT / "summary_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    print("table written to", ROOT / "summary_table.csv")


if __name__ == "__main__":
    main()
