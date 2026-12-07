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
    if len(ep) != 18521:
        fail(f"episodes={len(ep)} != 18521 (18,151 train + 370 dev)")

    train_maps = set()
    for r in json.loads((SPLITS / "citynav_train_seen.json").read_text()):
        train_maps.add(f"{r['area']}_block_{r['block']}")
    missing = [m for m in train_maps if not (CANDS / f"{m}.npz").exists()]
    if missing:
        fail(f"candidate libraries missing: {sorted(missing)}")

    if not NORM.exists():
        fail(f"normalizer missing: {NORM}")
    norm = json.loads(NORM.read_text(encoding="utf-8"))
    meta = norm.get("meta", {})
    if int(meta.get("n_train_episodes", 0)) != 18151:
        fail(f"normalizer train episodes={meta.get('n_train_episodes')} != 18151")
    if int(meta.get("n_train_states", 0)) != 1254793:
        fail(f"normalizer train states={meta.get('n_train_states')} != 1254793")
    new = norm["standardized"]
    old = json.loads(HIST_NORM.read_text(encoding="utf-8"))["standardized"]
    worst_abs = 0.0
    worst_std_units = 0.0
    for key in ("belief", "match", "history_pose"):
        old_std = np.asarray(old[key]["std"], np.float64)
        scale = np.maximum(np.abs(old_std), 1e-6)
        for field in ("mean", "std"):
            a = np.asarray(old[key][field], np.float64)
            b = np.asarray(new[key][field], np.float64)
            worst_abs = max(worst_abs, float(np.abs(a - b).max()))
            # Scale-aware check: a rebuilt feature set may shift a mean by a
            # small fraction of its standard deviation; this catches gross
            # mismatch without failing on coordinates whose old mean is ~0.
            worst_std_units = max(worst_std_units,
                                  float((np.abs(a - b) / scale).max()))
    if worst_std_units > 0.05:
        fail(f"normalizer deviates from historical by "
             f"{worst_std_units:.4f} standard deviations (>0.05)")

    print(json.dumps({"n_states": 1279882, "episodes": 18521,
                      "train_episodes": 18151, "train_states": 1254793,
                      "train_maps": len(train_maps),
                      "candidates_ok": True,
                      "normalizer_max_abs_delta": worst_abs,
                      "normalizer_max_std_units_delta": worst_std_units,
                      "PASS": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
