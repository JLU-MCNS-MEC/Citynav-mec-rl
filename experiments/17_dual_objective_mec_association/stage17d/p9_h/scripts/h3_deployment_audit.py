#!/usr/bin/env python3
"""P9-H3: audit the current 10-MEC deployment and build three candidates.

M0 = current mec_positions_k10.json
M1 = farthest-point (uniformly dispersed) placement on the valid area
M2 = mixed: 5 dispersed extremes + 5 task-density cluster centres
M3 = task-density weighted k-means centres (training tasks only)

Coverage radius stays 500 m, 10 nodes per map, and the expert-type order is
unchanged (small, medium, ts, tm, large, small, medium, ts, tm, large).
Only node positions change.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9H = HERE.parent
ASSOC = P9H.parents[1]
REPO = ASSOC.parents[1]
for p in [ASSOC / "src", ASSOC / "stage17c",
          REPO / "experiments/04_visual_goal_global_map_pipeline/scripts"]:
    sys.path.insert(0, str(p))

from config17 import load_config                      # noqa: E402
from latency17 import service_latency_ms, calculate_uplink_payload_bits  # noqa: E402
from pipeline import MapRaster                         # noqa: E402

POSITIONS = (REPO / "experiments/mec_deployment_feasibility/results/"
             "mec_positions_k10.json")
TRAIN = (ASSOC / "stage17d/p9_g_positive_linear_reward/configs/"
         "train1000_tasks.json")
OUT = P9H / "h3_deployment/deployment_audit"
PLOTS = P9H / "plots"
MODEL_ORDER = ["small", "medium", "ts", "tm", "large"]
DEPLOY = MODEL_ORDER * 2
COVERAGE = 500.0
SEED = 20261212


def load_valid(mr: MapRaster, max_pts=20000):
    ys, xs = np.nonzero(mr.validity)
    xy = np.stack([mr.left + xs * mr.valid_scale * mr.res,
                   mr.bottom + ys * mr.valid_scale * mr.res], axis=1)
    if len(xy) > max_pts:
        idx = np.linspace(0, len(xy) - 1, max_pts).astype(int)
        xy = xy[idx]
    return xy


def fps(points, k, start=None):
    pts = np.asarray(points, float)
    chosen = []
    if start is None:
        c = pts.mean(0)
        start = int(np.argmax(((pts - c) ** 2).sum(1)))
    chosen.append(int(start))
    d = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[chosen]


def kmeans(points, k, iters=30, seed=SEED):
    pts = np.asarray(points, float)
    if len(pts) <= k:
        return pts.copy()
    rng = np.random.default_rng(seed)
    cen = fps(pts, k) if len(pts) <= 20000 else \
        pts[rng.choice(len(pts), k, replace=False)]
    for _ in range(iters):
        d = ((pts[:, None] - cen[None]) ** 2).sum(2)
        lab = d.argmin(1)
        new = np.array([pts[lab == j].mean(0) if (lab == j).any() else cen[j]
                        for j in range(k)])
        if np.allclose(new, cen, atol=1e-6):
            break
        cen = new
    return cen


def snap(centers, valid_xy):
    d = ((centers[:, None] - valid_xy[None]) ** 2).sum(2)
    return valid_xy[d.argmin(1)]


def dedup(points, valid_xy, min_d=30.0):
    out = []
    for p in points:
        if all(np.linalg.norm(p - q) >= min_d for q in out):
            out.append(p)
    pool = np.asarray(valid_xy, float)
    while len(out) < 10 and len(pool):
        d = np.min(np.stack([np.linalg.norm(pool - q, axis=1) for q in out]), axis=0)
        i = int(np.argmax(d))
        out.append(pool[i])
        pool = np.delete(pool, i, axis=0)
    return np.asarray(out[:10])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ASSOC / "configs/default.json")
    payload = calculate_uplink_payload_bits(cfg)
    d_max = float(cfg.d_max_ms)
    cur = json.loads(POSITIONS.read_text())
    tasks = json.loads(TRAIN.read_text())
    by_map = {}
    for t in tasks:
        by_map.setdefault(t["map"], []).append(t)
    maps = sorted(set(cur) & set(by_map))
    print(f"maps={len(maps)} tasks={len(tasks)} d_max={d_max}")

    cache = {}

    def dcoll(dist, mtype):
        key = (mtype, round(float(dist) * 2) / 2)
        if key not in cache:
            cache[key] = service_latency_ms(dist, mtype, cfg, payload=payload)["d_coll_ms"]
        return cache[key]

    cand = {"M0_current": {}, "M1_uniform": {}, "M2_mixed": {}, "M3_density": {}}
    samples = {}
    for m in maps:
        mr = MapRaster.load(m)
        valid = load_valid(mr)
        tpts = []
        for t in by_map[m]:
            s = np.asarray([t["start_x"], t["start_y"]], float)
            g = np.asarray([t["target_x"], t["target_y"]], float)
            tpts.append(s); tpts.append(g)
            for f in np.linspace(0.1, 0.9, 8):
                tpts.append(s + f * (g - s))
        tpts = np.asarray(tpts) if tpts else valid
        m0 = np.asarray(cur[m], float)
        m1 = fps(valid, 10)
        dens_c = snap(kmeans(tpts, 10), valid)
        mix_c = snap(np.vstack([fps(valid, 5), kmeans(tpts, 5)]), valid)
        cand["M0_current"][m] = m0.tolist()
        cand["M1_uniform"][m] = dedup(m1, valid).tolist()
        cand["M2_mixed"][m] = dedup(mix_c, valid).tolist()
        cand["M3_density"][m] = dedup(dens_c, valid).tolist()
        samples[m] = {"tasks": tpts, "valid": valid}
        print(f"{m}: tasks={len(by_map[m])} valid_pts={len(valid)}")

    stats = {}
    hist = {}
    for name, dep in cand.items():
        navail, nfeas, all10, zero, spread, minlat = [], [], [], [], [], []
        for m in maps:
            pts = np.vstack([samples[m]["tasks"], samples[m]["valid"][::20]])
            nodes = np.asarray(dep[m], float)
            d = np.linalg.norm(pts[:, None] - nodes[None], axis=2)
            for row in d:
                av = row <= COVERAGE
                n_avail = int(av.sum())
                navail.append(n_avail)
                all10.append(1.0 if n_avail == 10 else 0.0)
                zero.append(1.0 if n_avail == 0 else 0.0)
                lat = np.asarray([dcoll(row[i], DEPLOY[i]) for i in range(10)])
                feas = av & (lat <= d_max)
                nfeas.append(int(feas.sum()))
                if feas.sum() >= 2:
                    spread.append(float(lat[feas].max() - lat[feas].min()))
                if feas.any():
                    minlat.append(float(lat[feas].min()))
        stats[name] = {
            "n_available_mean": float(np.mean(navail)),
            "n_available_min": int(np.min(navail)),
            "all10_frac": float(np.mean(all10)),
            "zero_frac": float(np.mean(zero)),
            "n_feasible_mean": float(np.mean(nfeas)),
            "feasible_lt2_frac": float(np.mean(np.asarray(nfeas) < 2)),
            "latency_spread_mean_ms": float(np.mean(spread)) if spread else None,
            "min_latency_mean_ms": float(np.mean(minlat)) if minlat else None,
            "n_points": len(navail),
        }
        hist[name] = np.asarray(navail)

    (OUT / "deployment_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    (OUT / "candidate_deployments.json").write_text(json.dumps(
        {"model_order": DEPLOY, "coverage_m": COVERAGE,
         "candidates": cand}, indent=1) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    names = list(stats)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [stats[n]["all10_frac"] for n in names], 0.4, label="all-10 fraction")
    ax.bar(x + 0.2, [stats[n]["zero_frac"] for n in names], 0.4, label="zero-coverage fraction")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15)
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(PLOTS / "h3_coverage_fractions.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    for n in names:
        ax.hist(hist[n], bins=np.arange(0, 11) - 0.5, alpha=0.45, label=n,
                density=True)
    ax.set_xlabel("Available MECs per point"); ax.set_ylabel("density")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(PLOTS / "h3_available_hist.png"); plt.close(fig)

    # representative map
    m = "cambridge_block_21" if "cambridge_block_21" in maps else maps[0]
    mr = MapRaster.load(m)
    ys, xs = np.nonzero(mr.validity)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    for ax, name in zip(axes.ravel(), names):
        ax.scatter(xs * mr.valid_scale * mr.res + mr.left,
                   ys * mr.valid_scale * mr.res + mr.bottom,
                   s=0.2, c="#cccccc")
        nodes = np.asarray(cand[name][m])
        ax.scatter(nodes[:, 0], nodes[:, 1], c="#d62728", s=30, zorder=3)
        for i, (x0, y0) in enumerate(nodes):
            ax.add_patch(plt.Circle((x0, y0), COVERAGE, fill=False,
                                    color="#1f77b4", lw=0.4, alpha=0.5))
        ax.set_title(f"{name} ({m})"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(PLOTS / "h3_deployment_maps.png"); plt.close(fig)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
