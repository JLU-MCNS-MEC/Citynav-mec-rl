#!/usr/bin/env python3
"""Regenerate Stage 03 four-action teacher labels on the shared CityNav data.

The historical results/four_action_labels.npz (20.2 MB) is gitignored and was
not copied to this host.  This wrapper imports the unchanged Stage 03
converter, overrides only its input paths (shared CityNav JSON + the
GROUND_LEVEL table in this repo) and writes the new artifact to /data.

Contract expected from the historical report:
  22,002 Train-Seen episodes, 19,105 replay successes (86.83%),
  2,571,989 total states, 1,342,094 states on successful episodes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
S03 = REPO / "experiments/03_fixed50m_four_action_teacher/scripts"
sys.path.insert(0, str(S03))

import convert_four_action_teacher as conv  # noqa: E402

SPLIT_JSON = Path(os.environ.get(
    "CITYNAV_TRAIN_SEEN_JSON",
    "/data/datasets/CityNav/data/citynav/citynav_train_seen.json"))
GROUND_SRC = REPO / "src/data/mapdata.py"
OUT = Path(os.environ.get(
    "STAGE03_LABELS_OUT", "/data/citynav_mec/datasets/stage03_labels"))

conv.SPLIT_JSON = SPLIT_JSON
conv.GROUND_SRC = GROUND_SRC

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--out-dir", str(OUT), *sys.argv[1:]]
    raise SystemExit(conv.main())
