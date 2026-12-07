#!/usr/bin/env python3
"""Rebuild the Val-Seen four-action teacher reference used for nDTW.

The evaluator (stability_revision/eval_val_seen_norm.py) loads
`11B/results/cache/val_teacher/teacher_val_seen.npz`; that gitignored cache is
absent on this host.  This wrapper imports the unchanged 11B builder and only
overrides its input/output paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
S11B = REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts"
sys.path.insert(0, str(S11B))

import build_val_teacher_11b as bvt  # noqa: E402

bvt.DATA = Path("/data/citynav_mec/datasets/citynav_data/sbfnav-data/original_citynav")
bvt.GROUND_SRC = REPO / "src/data/mapdata.py"
bvt.OUT = (REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4"
           "/results/cache/val_teacher")

if __name__ == "__main__":
    raise SystemExit(bvt.main())
