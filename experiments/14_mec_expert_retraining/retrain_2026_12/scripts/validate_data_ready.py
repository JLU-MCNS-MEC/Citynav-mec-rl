#!/usr/bin/env python3
"""Gate before formal training: verify the full 18,521 / 1,279,882 pool,
all 24 train-map candidate libraries and the Train-only normalizer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
MEM = (REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4"
       "/results/data/train_seen_memmap")
CANDS = REPO / "experiments/04_visual_goal_global_map_pipeline/cache_v2/candidates24"
SPLITS = Path("/data/citynav_mec/datasets/citynav_data/sbfnav-data/original_citynav")
NORM = Path("/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
HIST_NORM = (REPO / "experiments/14_mec_expert_retraining/stability_revision/"
             "normalization_statistics.json")


def fail(msg: str) -> None:
    print("BLOCKED:", msg)
    raise SystemExit(2)


def main() -> int:
    meta = json.loads((MEM / "meta.json").read_text(encoding="utf-8"))
    if int(meta.get("n_states", 0)) != 1279882:
        fail(f"memmap n_states={meta.get('n_states')} != 1279882")
    ep = json.loads((MEM / "ep_ranges.json").read_text(encoding="utf-8"))
    total = sum(int(v[1]) - int(v[0]) for v in ep.values())
    if total != 1279882:
        fail(f"ep_ranges total={total} != 1279882")
    if len(ep) != 18151:
        fail(f"train episodes={len(ep)} != 18151")

    train_maps = set()
    for r in json.loads((SPLITS / "citynav_train_seen.json").read_text()):
        train_maps.add(f"{r['area']}_block_{r['block']}")
    missing = [m for m in train_maps if not (CANDS / f"{m}.npz").exists()]
    if missing:
        fail(f"candidate libraries missing: {sorted(missing)}")

    if not NORM.exists():
        fail(f"normalizer missing: {NORM}")
    new = json.loads(NORM.read_text(encoding="utf-8"))["standardized"]
    old = json.loads(HIST_NORM.read_text(encoding="utf-8"))["standardized"]
    worst = 0.0
    for key in ("belief", "match", "history_pose"):
        for field in ("mean", "std"):
            a = np.asarray(old[key][field], np.float64)
            b = np.asarray(new[key][field], np.float64)
            worst = max(worst, float(np.abs(a - b).max()))
    if worst > 0.02:
        fail(f"normalizer deviates from historical by {worst:.6g} (>0.02)")

    print(json.dumps({"n_states": 1279882, "train_episodes": 18151,
                      "train_maps": len(train_maps),
                      "candidates_ok": True,
                      "normalizer_max_delta": worst,
                      "PASS": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
