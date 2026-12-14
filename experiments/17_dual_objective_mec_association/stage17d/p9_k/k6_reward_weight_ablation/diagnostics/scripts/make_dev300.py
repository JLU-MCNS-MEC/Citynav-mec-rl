#!/usr/bin/env python3
"""Build the fixed 300-task development set for K6/K7 frozen-policy diagnostics.

Excludes every task used by DRL training (K1-K6 train1000), the Val-Seen
manifest, the K4-A diagnostic tasks and the K4-B predictor tasks.  Selection is
deterministic and stratified by map and start-target distance quartile.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
STAGE = REPO / "experiments/17_dual_objective_mec_association/stage17d"
OUT = Path(__file__).resolve().parents[1] / "configs/dev300_manifest.json"
SOURCE = Path("/data/datasets/CityNav/data/citynav/citynav_train_seen.json")
EP_RANGES = Path("/data/citynav_mec/features/11b_data/train_seen_memmap/ep_ranges.json")
SEED = 20261214


def main():
    data = json.loads(SOURCE.read_text())
    keys = sorted(int(k) for k in json.loads(EP_RANGES.read_text()))
    t1000 = json.loads((STAGE / "p9_g_positive_linear_reward/configs/"
                        "train1000_tasks.json").read_text())
    val = json.loads(Path(REPO / "experiments/06_closed_loop_success_rate/"
                          "results/seed42/manifest.json").read_text())["tasks"]
    dev_a = json.loads((STAGE / "p9_k/k4_predictor_enhancement/datasets/"
                        "k4_dev_tasks_list.json").read_text())
    k4b = json.loads((STAGE / "p9_k/k4_predictor_enhancement/datasets/"
                      "k4_train_tasks_500.json").read_text())["tasks"]
    used = ({int(t["index"]) for t in t1000}
            | {int(t["index"]) for t in val if t.get("split") == "val_seen"}
            | {int(t["index"]) for t in dev_a}
            | {int(t["index"]) for t in k4b})
    allowed_maps = {t["map"] for t in k4b} | {t["map"] for t in dev_a}
    cands = [i for i in keys if i not in used]
    rows = []
    for i in cands:
        e = data[i]
        m = f"{e['area']}_block_{e['block']}"
        if m not in allowed_maps:
            continue
        tr = e["trajectory"][0]
        tp = e["target_positions"][-1]
        dist = float(((tr[0] - tp[0]) ** 2 + (tr[1] - tp[1]) ** 2) ** 0.5)
        rows.append({"episode_id": f"train:{i}", "index": i, "map": m,
                     "start_x": float(tr[0]), "start_y": float(tr[1]),
                     "start_yaw": float(tr[3]), "target_x": float(tp[0]),
                     "target_y": float(tp[1]), "length_m": dist})
    ds = sorted(r["length_m"] for r in rows)
    q1, q2, q3 = (ds[int(len(ds) * q)] for q in (0.25, 0.5, 0.75))
    for r in rows:
        r["dist_bin"] = ("q1" if r["length_m"] <= q1 else
                         "q2" if r["length_m"] <= q2 else
                         "q3" if r["length_m"] <= q3 else "q4")
    strata = defaultdict(list)
    for r in rows:
        strata[(r["map"], r["dist_bin"])].append(r)
    rng = random.Random(SEED)
    for k in strata:
        rng.shuffle(strata[k])
    sel = []
    names = sorted(strata)
    while len(sel) < 300 and any(strata.values()):
        for k in names:
            if strata[k] and len(sel) < 300:
                sel.append(strata[k].pop())
    sel.sort(key=lambda r: r["index"])
    man = {"seed": SEED, "n_tasks": len(sel),
           "source": str(SOURCE), "source_sha256":
           hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           "ep_ranges_sha256": hashlib.sha256(EP_RANGES.read_bytes()).hexdigest(),
           "excluded": {"drl_train_1000": len(t1000),
                        "val_seen": len([t for t in val
                                         if t.get("split") == "val_seen"]),
                        "k4a_dev_300": len(dev_a), "k4b_train_500": len(k4b)},
           "strata": "map x start-target distance quartile",
           "tasks": sel}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(man, indent=1))
    print("wrote", OUT, "n", len(sel), "maps",
          len({r["map"] for r in sel}),
          "dist", {b: sum(r["dist_bin"] == b for r in sel)
                   for b in ("q1", "q2", "q3", "q4")},
          "sha", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
