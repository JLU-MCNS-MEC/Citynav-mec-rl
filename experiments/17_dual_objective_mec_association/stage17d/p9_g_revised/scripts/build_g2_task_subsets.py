#!/usr/bin/env python3
"""Build fixed G2 task subsets (500 / 250) and their round orders.

The 1000-task G1 training set was sampled from train4000 with map and
distance strata (selection_meta.json).  For G2 we keep that design and draw
smaller fixed subsets proportionally from the same strata, then repeat them
for the same 6000 episodes:

  G2-500: 500 tasks x 12 rounds = 6000 episodes
  G2-250: 250 tasks x 24 rounds = 6000 episodes

Subsets are fixed across rounds (each round is a reshuffle).  All seeds and
SHA256 hashes are recorded in configs/g2/selection_meta_g2.json.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

P9 = Path(__file__).resolve().parents[1]
SRC = P9.parent / "p9_g_positive_linear_reward"
SRC_TASKS = SRC / "configs/train1000_tasks.json"
SRC_META = SRC / "configs/selection_meta.json"
OUT = P9 / "configs/g2"
SUBSET_SEED = 20261211


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distance(t: dict) -> float:
    return math.hypot(t["target_x"] - t["start_x"], t["target_y"] - t["start_y"])


def stratified_pick(tasks, n, cuts, seed):
    """Proportional allocation over (map, distance-quartile) cells."""
    cells = {}
    for i, t in enumerate(tasks):
        q = int(np.searchsorted(cuts, distance(t), side="right"))
        cells.setdefault((t["map"], q), []).append(i)
    total = len(tasks)
    ideal = {c: len(v) * n / total for c, v in cells.items()}
    alloc = {c: int(math.floor(x)) for c, x in ideal.items()}
    left = n - sum(alloc.values())
    for c in sorted(cells, key=lambda c: (-(ideal[c] - alloc[c]), c))[:left]:
        alloc[c] += 1
    rng = np.random.default_rng(seed)
    picked = []
    for c in sorted(cells):
        k = alloc[c]
        if k:
            picked.extend(int(x) for x in rng.choice(cells[c], size=k, replace=False))
    picked.sort()
    assert len(picked) == n
    return picked


def make_orders(n, rounds, seed):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n).tolist() for _ in range(rounds)]


def main():
    tasks = json.loads(SRC_TASKS.read_text())
    meta = json.loads(SRC_META.read_text())
    cuts = meta["distance_quartile_cuts"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"source_tasks": str(SRC_TASKS.relative_to(P9.parent)),
               "source_tasks_sha256": sha256(SRC_TASKS),
               "subset_seed": SUBSET_SEED, "subset": {}}
    for n, rounds in ((500, 12), (250, 24)):
        idx = stratified_pick(tasks, n, cuts, SUBSET_SEED + n)
        subset = [tasks[i] for i in idx]
        orders = make_orders(n, rounds, SUBSET_SEED + 10 * n)
        tpath = OUT / f"train{n}_tasks.json"
        opath = OUT / f"round_orders_{n}.json"
        tpath.write_text(json.dumps(subset, indent=1))
        opath.write_text(json.dumps({"seed": SUBSET_SEED + 10 * n,
                                     "orders": orders}))
        counts = {}
        for t in subset:
            counts[t["map"]] = counts.get(t["map"], 0) + 1
        summary["subset"][str(n)] = {
            "tasks_file": str(tpath.relative_to(P9)),
            "tasks_sha256": sha256(tpath),
            "orders_file": str(opath.relative_to(P9)),
            "orders_sha256": sha256(opath),
            "rounds": rounds, "episodes": n * rounds,
            "map_counts": dict(sorted(counts.items())),
        }
        print(f"{n} tasks: {len(subset)} items, {rounds} rounds -> {n*rounds} episodes")
    (OUT / "selection_meta_g2.json").write_text(json.dumps(summary, indent=1))
    print("written to", OUT)


if __name__ == "__main__":
    main()
