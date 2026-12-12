#!/usr/bin/env python3
"""P9-J0: write task-level dataset splits and the dataset manifest."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402


def main():
    tasks = jc.load_train_tasks()
    split = jc.make_splits(tasks)
    out = jc.P9J / "configs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(split, indent=1) + "\n")
    by_map = {}
    for t in tasks:
        s = split[int(t["index"])]
        by_map.setdefault(t["map"], Counter())[s] += 1
    manifest = {
        "n_tasks": len(tasks),
        "seed": 20261212,
        "frac": {"train": 0.8, "val": 0.1, "test": 0.1},
        "policies": ["max_quality", "weighted05", "min_latency"],
        "split_counts": dict(Counter(split.values())),
        "by_map": {k: dict(v) for k, v in sorted(by_map.items())},
        "expert_pool": "stage14r",
        "pool_sha": {k: v for k, v in
                     json.loads(jc.POOL_CFG.read_text())["experts"].items()},
        "source_tasks": str(jc.TRAIN_TASKS),
    }
    (jc.P9J / "j0_dataset").mkdir(parents=True, exist_ok=True)
    (jc.P9J / "j0_dataset/dataset_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["split_counts"], indent=1))


if __name__ == "__main__":
    main()
