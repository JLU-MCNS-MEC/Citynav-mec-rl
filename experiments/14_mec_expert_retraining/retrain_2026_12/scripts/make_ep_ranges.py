#!/usr/bin/env python3
"""Create train_seen_memmap/ep_ranges.json from the materialised states.csv.

The Stage 14 trainers (train_expert.py / train_stable.py) require an
episode -> [start_state, end_state) mapping; materialize_11b.py does not write
it.  This reproduces it exactly from the memmap's states.csv and verifies:
  * every episode's state ids are contiguous,
  * the ranges cover exactly meta.json["n_states"] states.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DEFAULT_ROOT = Path(
    "/home/zhangty/workspaces/Citynav-mec-rl/experiments/11_teacher_geometry_ablation"
    "/11B_transformer_m_v4/results/data/train_seen_memmap")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--states-csv", default="",
                    help="states.csv path (default: meta.json source_cache)")
    args = ap.parse_args()
    root = Path(args.root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    states_csv = Path(args.states_csv) if args.states_csv else \
        Path(meta.get("source_cache", "")) / "states.csv"
    if not states_csv.exists():
        raise SystemExit(f"states.csv missing: {states_csv}")
    by_ep: dict[int, list[int]] = {}
    with states_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ep = int(row["ep"])
            by_ep.setdefault(ep, []).append(int(row["state_id"]))
    ranges = {}
    total = 0
    for ep, ids in sorted(by_ep.items()):
        ids.sort()
        if ids != list(range(ids[0], ids[-1] + 1)):
            raise SystemExit(f"episode {ep}: non-contiguous state ids")
        ranges[ep] = [ids[0], ids[-1] + 1]
        total += len(ids)
    if total != int(meta["n_states"]):
        raise SystemExit(f"state count mismatch: ranges={total} meta={meta['n_states']}")
    out = root / "ep_ranges.json"
    out.write_text(json.dumps({str(k): v for k, v in ranges.items()}, indent=0) + "\n",
                   encoding="utf-8")
    print(f"episodes={len(ranges)} states={total} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
