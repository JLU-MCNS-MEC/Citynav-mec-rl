#!/usr/bin/env python3
"""Select K4-D counterfactual states: ~1000 disagreement + ~1000 agreement."""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path("/data/citynav_mec/runs/p9_k/k4d/states/shard0")
OUT = Path("/data/citynav_mec/runs/p9_k/k4d/selected")
N_DIS, N_AGREE = 1000, 1000
CAP_DIS, CAP_AGREE = 6, 4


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
    OUT.mkdir(parents=True, exist_ok=True)
    fs = glob.glob(str(SRC / "*.json"))
    dis = defaultdict(list); agr = defaultdict(list)
    for p in fs:
        d = json.loads(Path(p).read_text())
        key = (d["task_index"], d["ref_policy"])
        (dis if d["disagree"] else agr)[key].append(d)
    sd = pick(dis, N_DIS, CAP_DIS)
    sa = pick(agr, N_AGREE, CAP_AGREE)
    sel = [dict(d, class_="disagree") for d in sd] + \
          [dict(d, class_="agree") for d in sa]
    with (OUT / "selected_states.jsonl").open("w") as f:
        for d in sel:
            f.write(json.dumps(d) + "\n")
    maps = sorted({d["map"] for d in sel})
    print(json.dumps({"selected": len(sel), "disagree": len(sd),
                      "agree": len(sa), "maps": len(maps),
                      "episodes": len({(d["task_index"], d["ref_policy"])
                                       for d in sel})}, indent=1))


if __name__ == "__main__":
    main()
