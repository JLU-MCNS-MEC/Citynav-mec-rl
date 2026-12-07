#!/usr/bin/env python3
"""Build cache_v2/candidates24 for every map whose rebuilt raster exists.

Historical parameters (04 ADDENDUM / candidate_libraries_stride24.json):
stride 24 m, patch 96 m, min_valid 0.70, min_coverage 0.40, 2048-d embedding.
Maps without a raster are reported and skipped; the script never fabricates a
library for an absent map.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
sys.path.insert(0, str(REPO / "experiments/04_visual_goal_global_map_pipeline/scripts"))

from pipeline import (DATA, CandidateLibrary, FrozenResNet, MapRaster,  # noqa: E402
                      build_candidates)

SPLITS = DATA / "sbfnav-data/original_citynav"
OUT_DEFAULT = REPO / "experiments/04_visual_goal_global_map_pipeline/cache_v2/candidates24"


def dev_maps() -> list[str]:
    names = set()
    for split in ("val_seen", "val_unseen"):
        path = SPLITS / f"citynav_{split}.json"
        for record in json.loads(path.read_text(encoding="utf-8")):
            names.add(f"{record['area']}_block_{record['block']}")
    return sorted(names)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stride", type=float, default=24.0)
    ap.add_argument("--patch", type=float, default=96.0)
    ap.add_argument("--min-valid", type=float, default=0.7)
    ap.add_argument("--min-coverage", type=float, default=0.4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encoder = FrozenResNet(device=args.device)
    maps = dev_maps()
    built, skipped, per_map = [], [], {}
    t0 = time.time()
    for i, name in enumerate(maps, 1):
        png = DATA / "rgbd" / f"{name}.png"
        lib_path = out / f"{name}.npz"
        if not png.exists():
            skipped.append(name)
            print(f"[{i}/{len(maps)}] {name}: SKIP no raster", flush=True)
            continue
        if lib_path.exists():
            lib = CandidateLibrary.load(name, lib_path)
            per_map[name] = len(lib.positions)
            built.append(name)
            print(f"[{i}/{len(maps)}] {name}: cached {len(lib.positions)}", flush=True)
            continue
        raster = MapRaster.load(name)
        lib = build_candidates(raster, encoder, stride=args.stride,
                               half=args.patch / 2.0,
                               min_valid=args.min_valid,
                               min_coverage=args.min_coverage)
        lib.save(lib_path)
        per_map[name] = len(lib.positions)
        built.append(name)
        print(f"[{i}/{len(maps)}] {name}: {len(lib.positions)} candidates "
              f"({time.time() - t0:.0f}s)", flush=True)
        del raster
    summary = {"maps_requested": len(maps), "maps_built": built,
               "maps_skipped_no_raster": skipped, "candidates": int(sum(per_map.values())),
               "stride_m": args.stride, "patch_m": args.patch,
               "min_valid": args.min_valid, "min_coverage": args.min_coverage,
               "per_map": per_map, "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_map"}, indent=2))
    return 0 if not skipped else 2


if __name__ == "__main__":
    raise SystemExit(main())
