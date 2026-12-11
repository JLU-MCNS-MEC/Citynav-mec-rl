#!/usr/bin/env python3
"""Build configs/expert_pool_stage14r.json from the five 2026-12 Stage-14
retrain best checkpoints.  Run again after the last MEC finishes so the
manifest always points at the final best.pt + SHA256.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[5]
OUT = REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"

EXPERTS = {
    "small": {
        "loader": "stage11_small_mec4",
        "checkpoint": "/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt",
        "kwargs": {"d_model": 256, "dropout": 0.1},
        "gflops": 0.004473344,
        "provenance": "Stage-14 2026-12 Small-R3 retrain (SmallMEC4)",
        "ckpt_epoch": 15, "dev_macro_f1": 0.6132454103678778,
    },
    "medium": {
        "loader": "stage14_preset",
        "checkpoint": "/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt",
        "gflops": 14.978528,
        "provenance": "Stage-14 2026-12 Medium retrain (MediumPreset)",
        "ckpt_epoch": 13, "dev_macro_f1": 0.5994739901581578,
    },
    "ts": {
        "loader": "stage14_preset",
        "checkpoint": "/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt",
        "gflops": 39.671126,
        "provenance": "Stage-14 2026-12 Transformer-S retrain + ep12-16 extension",
        "ckpt_epoch": 19, "dev_macro_f1": 0.6459113914100157,
    },
    "tm": {
        "loader": "stage14_preset",
        "checkpoint": "/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt",
        "gflops": 100.025418,
        "provenance": "Stage-14 2026-12 Transformer-M-R3 retrain",
        "ckpt_epoch": 8, "dev_macro_f1": 0.6421292805855306,
    },
    "large": {
        "loader": "stage14_preset",
        "checkpoint": "/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt",
        "gflops": 199.723981,
        "provenance": "Stage-14 2026-12 Large-R4 retrain",
        "ckpt_epoch": 16, "dev_macro_f1": 0.6394591636780703,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    experts = {}
    for key, e in EXPERTS.items():
        ck = Path(e["checkpoint"])
        if not ck.exists():
            raise SystemExit(f"missing checkpoint: {ck}")
        experts[key] = {
            **e,
            "sha256": sha256(ck),
            "checkpoint_bytes": ck.stat().st_size,
        }
        print(key, experts[key]["ckpt_epoch"], experts[key]["dev_macro_f1"],
              experts[key]["sha256"][:16])
    manifest = {
        "version": "stage14r",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "frozen": True,
        "note": ("P9-G revised 2026-12: five Stage-14 retrained best checkpoints "
                 "(not the historical P4 pool). Input normalisation: "
                 "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"),
        "norm_file": "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json",
        "experts": experts,
        "deployment": {"nodes": 10, "per_model": 2, "mec_tflops": 10.0,
                       "coverage_m": 500.0},
        "unchanged": {"d_max_ms": 400.0, "battery_j": 360000.0,
                      "gamma": 1.0, "max_steps": 200},
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
