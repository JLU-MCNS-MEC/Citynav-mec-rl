#!/usr/bin/env python3
"""Stratified selection of ~100 expert-disagreement states for I2."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="/home/zhangty/workspaces/Citynav-mec-rl/"
                    "experiments/17_dual_objective_mec_association/stage17d/"
                    "p9_i/i2_counterfactual/collect/all_disagreement_states.jsonl")
    ap.add_argument("--out", default="/home/zhangty/workspaces/Citynav-mec-rl/"
                    "experiments/17_dual_objective_mec_association/stage17d/"
                    "p9_i/i2_counterfactual/selected_states.jsonl")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    rows = [json.loads(x) for x in Path(args.states).read_text().splitlines()
            if x.strip()]
    # cap 2 states per (task, ref) to avoid one episode dominating
    per_task = Counter()
    capped = []
    for r in rows:
        key = (r["episode_id"], r["ref_policy"])
        if per_task[key] >= 2:
            continue
        per_task[key] += 1
        capped.append(r)
    # spread by map x phase x action-count x ref policy, round-robin
    groups = defaultdict(list)
    for r in capped:
        groups[(r["map"], r["phase_bucket"], r["n_actions"],
                r["ref_policy"])].append(r)
    for k in groups:
        groups[k].sort(key=lambda x: x["latency_spread_ms"], reverse=True)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), str(k)))
    selected = []
    idx = 0
    while len(selected) < min(args.n, len(capped)):
        progressed = False
        for k in keys:
            if idx < len(groups[k]) and len(selected) < args.n:
                selected.append(groups[k][idx])
                progressed = True
        idx += 1
        if not progressed:
            break
    (Path(args.out)).write_text(
        "\n".join(json.dumps(s) for s in selected) + "\n")
    meta = {"input": len(rows), "capped": len(capped),
            "selected": len(selected),
            "by_ref": dict(Counter(s["ref_policy"] for s in selected)),
            "by_phase": dict(Counter(s["phase_bucket"] for s in selected)),
            "maps": len({s["map"] for s in selected}),
            "n_actions": dict(Counter(s["n_actions"] for s in selected))}
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
