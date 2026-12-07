#!/usr/bin/env python3
"""Rebuild north-up RGB PNG + max-Z float64 TIF from SensatUrban PLY.

This replicates the official CityNav rasterisation contract used by Stage 01:
  * 0.1 m/pixel, north-up, pixel (row, col) = ((top-y)/0.1, (x-left)/0.1)
  * elevation = maximum z of all points in the cell, empty cells = -9999
  * RGB = mean red/green/blue of all points in the cell, empty = black

The historical DATA/rgbd (3.59 GB) is absent from this host.  The shared
SensatUrban mirror provides PLY for 25 of the 28 development maps; this script
rebuilds the rasters for those maps and validates the result against
experiments/01_topdown_asset_audit/results/map_assets.csv (z_min / z_median /
z_max / nodata_fraction / raster size), so a rebuilt raster is accepted only
when it matches the historical statistics.

Run with the citynav-mec venv python (rasterio + cv2).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


PLY_DTYPES = {
    "float32": "<f4", "float64": "<f8", "uchar": "u1", "uint8": "u1",
    "char": "i1", "int8": "i1", "ushort": "<u2", "uint16": "<u2",
    "short": "<i2", "int16": "<i2", "uint": "<u4", "uint32": "<u4",
    "int": "<i4", "int32": "<i4", "double": "<f8", "float": "<f4",
}


def parse_ply(path: Path):
    with path.open("rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: truncated header")
            header.append(line)
            if line.strip() == b"end_header":
                break
        data_start = fh.tell()
    text = b"".join(header).decode("ascii", "replace")
    if "format binary_little_endian 1.0" not in text:
        raise ValueError(f"{path}: only binary_little_endian is supported")
    n = int(re.search(r"element vertex (\d+)", text).group(1))
    props, in_vertex = [], False
    for line in text.splitlines():
        if line.startswith("element vertex"):
            in_vertex = True
            continue
        if line.startswith("element ") and not line.startswith("element vertex"):
            in_vertex = False
        if in_vertex and line.startswith("property "):
            _, typ, name = line.split()
            props.append((name, PLY_DTYPES[typ]))
    dtype = np.dtype(props)
    return n, data_start, dtype


def load_asset_rows(csv_path: Path) -> dict[str, dict]:
    with csv_path.open(encoding="utf-8") as fh:
        return {r["map"]: r for r in csv.DictReader(fh)}


def rasterize(ply: Path, row: dict, out_dir: Path, chunk: int = 8_000_000):
    import cv2
    import rasterio
    from rasterio.transform import from_origin

    left = float(row["origin_x"])
    top = float(row["origin_y"])
    width, height = int(row["tif_width"]), int(row["tif_height"])
    res = float(row["res_x"])
    assert abs(float(row["res_y"]) + res) < 1e-12

    n, data_start, dtype = parse_ply(ply)
    needed = {"x", "y", "z", "red", "green", "blue"}
    if not needed.issubset(dtype.names):
        raise ValueError(f"{ply}: missing properties, have {dtype.names}")

    npix = width * height
    zmax = np.full(npix, -np.inf, np.float64)
    rsum = np.zeros(npix, np.float64)
    gsum = np.zeros(npix, np.float64)
    bsum = np.zeros(npix, np.float64)
    count = np.zeros(npix, np.int64)

    read = 0
    with ply.open("rb") as fh:
        fh.seek(data_start)
        while read < n:
            m = min(chunk, n - read)
            buf = fh.read(m * dtype.itemsize)
            a = np.frombuffer(buf, dtype=dtype, count=m)
            read += m
            x = a["x"].astype(np.float64)
            y = a["y"].astype(np.float64)
            z = a["z"].astype(np.float64)
            col = ((x - left) / res).astype(np.int64)
            rr = ((top - y) / res).astype(np.int64)
            ok = (col >= 0) & (col < width) & (rr >= 0) & (rr < height)
            if not ok.any():
                continue
            col, rr = col[ok], rr[ok]
            z = z[ok]
            flat = rr * width + col
            np.maximum.at(zmax, flat, z)
            count += np.bincount(flat, minlength=npix)
            rsum += np.bincount(flat, weights=a["red"][ok], minlength=npix)
            gsum += np.bincount(flat, weights=a["green"][ok], minlength=npix)
            bsum += np.bincount(flat, weights=a["blue"][ok], minlength=npix)

    occ = count > 0
    z_out = np.full(npix, -9999.0, np.float64)
    z_out[occ] = zmax[occ]
    rgb = np.zeros((npix, 3), np.uint8)
    for i, s in enumerate((rsum, gsum, bsum)):
        rgb[occ, i] = np.clip(np.rint(s[occ] / count[occ]), 0, 255).astype(np.uint8)

    z_valid = z_out[occ]
    z_img = z_out.reshape(height, width)
    rgb_img = rgb.reshape(height, width, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    tif_path = out_dir / f"{row['map']}.tif"
    png_path = out_dir / f"{row['map']}.png"
    transform = from_origin(left, top, res, res)
    with rasterio.open(tif_path, "w", driver="GTiff", height=height, width=width,
                       count=1, dtype="float64", crs=None, transform=transform,
                       nodata=-9999.0) as ds:
        ds.write(z_img, 1)
    cv2.imwrite(str(png_path), rgb_img[:, :, ::-1])

    stats = {
        "map": row["map"], "ply": str(ply), "vertices": n,
        "width": width, "height": height, "res": res,
        "left": left, "top": top,
        "nodata_fraction": float(1.0 - occ.mean()),
        "z_min": float(z_valid.min()), "z_median": float(np.median(z_valid)),
        "z_max": float(z_valid.max()),
        "tif_bytes": tif_path.stat().st_size, "png_bytes": png_path.stat().st_size,
    }
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", default="/home/zhangty/workspaces/Citynav-mec-rl/"
                    "experiments/01_topdown_asset_audit/results/map_assets.csv")
    ap.add_argument("--ply-root", default="/data/datasets/CityNav/sensaturban/ply")
    ap.add_argument("--out", default="/data/citynav_mec/datasets/rgbd")
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--chunk", type=int, default=8_000_000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = load_asset_rows(Path(args.assets))
    ply_root = Path(args.ply_root)
    out = Path(args.out)

    wanted = args.maps
    if not wanted:
        wanted = sorted(p.stem for p in ply_root.glob("*.ply") if p.stem in rows)
    report = []
    for i, name in enumerate(wanted, 1):
        row = rows[name]
        ply = ply_root / f"{name}.ply"
        tif = out / f"{name}.tif"
        png = out / f"{name}.png"
        if tif.exists() and png.exists() and not args.overwrite:
            print(f"[{i}/{len(wanted)}] {name}: cached", flush=True)
            continue
        t0 = time.time()
        st = rasterize(ply, row, out, chunk=args.chunk)
        hist = {
            "z_min": float(row["z_min"]), "z_median": float(row["z_median"]),
            "z_max": float(row["z_max"]),
            "nodata_fraction": float(row["nodata_fraction"]),
            "tif_width": int(row["tif_width"]), "tif_height": int(row["tif_height"]),
        }
        checks = {
            "size": (st["width"] == hist["tif_width"]
                     and st["height"] == hist["tif_height"]),
            "z_min": abs(st["z_min"] - hist["z_min"]) < 1e-5,
            "z_median": abs(st["z_median"] - hist["z_median"]) < 1e-5,
            "z_max": abs(st["z_max"] - hist["z_max"]) < 1e-5,
            # Boundary pixels can flip with float rounding; c6/c7 differ by
            # ~1.6e-4 (0.016% of pixels) while all z statistics are exact.
            "nodata": abs(st["nodata_fraction"] - hist["nodata_fraction"]) < 5e-4,
        }
        st["checks"] = checks
        st["seconds"] = round(time.time() - t0, 1)
        report.append(st)
        status = "OK" if all(checks.values()) else "MISMATCH"
        print(f"[{i}/{len(wanted)}] {name}: {status} {st['seconds']}s "
              f"z=[{st['z_min']:.4f},{st['z_median']:.4f},{st['z_max']:.4f}] "
              f"nodata={st['nodata_fraction']:.4f} "
              f"checks={checks}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "raster_rebuild_report.json").write_text(
        json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "maps": report}, indent=2) + "\n", encoding="utf-8")
    bad = [r["map"] for r in report if not all(r["checks"].values())]
    print(f"done: {len(report)} rebuilt, mismatches={bad}", flush=True)
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
