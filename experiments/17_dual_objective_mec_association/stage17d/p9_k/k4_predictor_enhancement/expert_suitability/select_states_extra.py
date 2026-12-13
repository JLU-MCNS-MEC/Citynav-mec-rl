#!/usr/bin/env python3
"""Select additional K4-D states from collection shards 1/2 (disjoint tasks)."""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/data/citynav_mec/runs/p9_k/k4d")
N_DIS, N_AGREE = 1500, 500
CAP_DIS, CAP_AGREE = 6, 2


def pick(groups, n, cap):
    picked = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda r: r["step"])
        if len(rows) > cap:
            idx = np.linspace(0, len(rows) - 1, cap).round().astype(int)
            rows = [rows[i] for i in idx]
        picked.extend(rows)
    if len(picked) > n:
        step = len(picked) / n
        picked = [picked[int(i * step)] for i in range(n)]
    return picked


def main():
    old = set()
    p = ROOT / "selected/selected_states.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            d = json.loads(line)
            old.add((d["task_index"], d["ref_policy"], d["step"]))
    dis = defaultdict(list); agr = defaultdict(list)
    for shard in ("shard1", "shard2"):
        for f in glob.glob(str(ROOT / "states" / shard / "*.json")):
            d = json.loads(Path(f).read_text())
            key = (d["task_index"], d["ref_policy"], d["step"])
            if key in old:
                continue
            (dis if d["disagree"] else agr)[(d["task_index"],
                                             d["ref_policy"])].append(d)
    sd = pick(dis, N_DIS, CAP_DIS)
    sa = pick(agr, N_AGREE, CAP_AGREE)
    sel = [dict(d, class_="disagree") for d in sd] + \
          [dict(d, class_="agree") for d in sa]
    out = ROOT / "selected/selected_states_extra.jsonl"
    with out.open("w") as f:
        for d in sel:
            f.write(json.dumps(d) + "\n")
    print(json.dumps({"selected": len(sel), "disagree": len(sd),
                      "agree": len(sa),
                      "maps": len({d["map"] for d in sel}),
                      "episodes": len({(d["task_index"], d["ref_policy"])
                                       for d in sel})}, indent=1))


if __name__ == "__main__":
    main()
