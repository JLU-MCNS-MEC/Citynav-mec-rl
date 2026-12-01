#!/usr/bin/env python3
"""P6 task splits.

Keeps the P4 train tasks (permutation seed 20261022, order[60:4060]) and adds
an independent fixed Dev-300 (order[4060:4360]) plus predictor-only splits
(order[4360:4860], order[4860:4960]).  No split is used for both training and
evaluation.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for p in [REPO / "experiments/17_dual_objective_mec_association/src",
          REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0, str(p))

from train_association_rl import P  # noqa: E402

SEED = 20261022


def _pool() -> list[dict]:
    raw = json.loads(P.RAW_TRAIN.read_text())
    rows = list(csv.DictReader(open(P.TRAIN_MANIFEST)))
    pool = []
    for r in rows:
        e = raw[int(r["index"])]
        traj = e["trajectory"]
        traj = json.loads(traj) if isinstance(traj, str) else traj
        tgt = e["target_positions"]
        tgt = json.loads(tgt) if isinstance(tgt, str) else tgt
        pool.append({"map": f"{e['area']}_block_{e['block']}",
                     "index": int(r["index"]),
                     "start_x": traj[0][0], "start_y": traj[0][1],
                     "start_yaw": traj[0][3] if len(traj[0]) > 3 else 0.0,
                     "target_x": tgt[0][0], "target_y": tgt[0][1]})
    assert len(pool) == 18521, len(pool)
    return pool


def splits() -> dict:
    pool = _pool()
    order = np.random.default_rng(SEED).permutation(len(pool))
    out = {
        "dev60": [pool[i] for i in order[:60]],
        "train": [pool[i] for i in order[60:4060]],
        "dev300": [pool[i] for i in order[4060:4360]],
        "predictor_train": [pool[i] for i in order[4360:4860]],
        "predictor_val": [pool[i] for i in order[4860:4960]],
    }
    ids = {k: {t["index"] for t in v} for k, v in out.items()}
    assert len(ids["dev60"]) == 60 and len(ids["train"]) == 4000
    assert len(ids["dev300"]) == 300
    assert not (ids["train"] & ids["dev60"])
    assert not (ids["train"] & ids["dev300"])
    assert not (ids["dev60"] & ids["dev300"])
    assert not (ids["predictor_train"] & ids["dev300"])
    assert not (ids["predictor_train"] & ids["train"])
    return out


if __name__ == "__main__":
    s = splits()
    for k, v in s.items():
        print(k, len(v), v[0]["index"], v[-1]["index"])
