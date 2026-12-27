#!/usr/bin/env python3
"""Map-cluster paired bootstrap (history method reuse) for Val-Seen comparisons.

Reuses exact historical nonparametric paired map-cluster bootstrap procedure:
sample the 24 maps with replacement (10,000 reps, seed 20261222); all policies
share identical resampled maps/tasks; metrics recomputed from raw per-task
rows. Quantifies task/map sampling uncertainty only, not training-seed
uncertainty; no p-value claims beyond bootstrap tails.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl
import bl_metrics as bm

BOOT_REPS = 10000
BOOT_SEED = 20261222
METRICS = ["avg_reward", "sr", "success_avg_single_step_latency_ms",
           "success_avg_cumulative_latency_ms", "sle_swse"]


def build_vec(rows):
    S = np.asarray([1.0 if bool(bm.parse_row(r)["S"]) else 0.0 for r in rows], dtype=np.float64)
    R = np.asarray([float(bm.parse_row(r)["R"]) for r in rows], dtype=np.float64)
    L = np.asarray([(float(bm.parse_row(r)["L"]) if bm.parse_row(r)["L"] is not None else np.nan) for r in rows], dtype=np.float64)
    C = np.asarray([float(bm.parse_row(r)["D"]) for r in rows], dtype=np.float64)
    sle = np.asarray([(float(bm.parse_row(r)["R"]) if bm.parse_row(r)["S"] else 0.0) for r in rows], dtype=np.float64)
    return {"S": S, "R": R, "L": L, "C": C, "sle": sle}


def metric_value(vec, metric):
    S = vec["S"]; R = vec["R"]; L = vec["L"]; C = vec["C"]; sle = vec["sle"]
    if metric == "avg_reward":
        return float(np.mean(R))
    if metric == "sr":
        return float(np.mean(S))
    if metric == "success_avg_single_step_latency_ms":
        m = (S > 0.5) & np.isfinite(L)
        return float(np.mean(L[m])) if np.any(m) else None
    if metric == "success_avg_cumulative_latency_ms":
        m = (S > 0.5) & np.isfinite(C)
        return float(np.mean(C[m])) if np.any(m) else None
    if metric == "sle_swse":
        return float(np.mean(sle))
    raise ValueError(metric)


def per_map_stats(vec, idx_by_map, maps):
    out = []
    for m in maps:
        ix = idx_by_map[m]
        S = vec["S"][ix]; R = vec["R"][ix]; L = vec["L"][ix]; C = vec["C"][ix]; sle = vec["sle"][ix]
        sl = (S > 0.5) & np.isfinite(L); sc = (S > 0.5) & np.isfinite(C)
        out.append([len(ix), float(S.sum()), float(R.sum()),
                    float(np.sum(L[sl])) if np.any(sl) else 0.0, int(sl.sum()),
                    float(np.sum(C[sc])) if np.any(sc) else 0.0, int(sc.sum()),
                    float(sle.sum())])
    return np.asarray(out, dtype=np.float64)


def compare(vec_new, vec_base, maps, idx_by_map, boot_idxs):
    reps = boot_idxs.shape[0]
    per_n = per_map_stats(vec_new, idx_by_map, maps)
    per_b = per_map_stats(vec_base, idx_by_map, maps)
    ag_n = per_n[boot_idxs].sum(axis=1); ag_b = per_b[boot_idxs].sum(axis=1)
    N = ag_n[:, 0] + 1e-12
    out = {}
    for metric in METRICS:
        pn = metric_value(vec_new, metric); pb = metric_value(vec_base, metric)
        if metric == "avg_reward":
            mn = ag_n[:, 2] / N; mb = ag_b[:, 2] / N
        elif metric == "sr":
            mn = ag_n[:, 1] / N; mb = ag_b[:, 1] / N
        elif metric == "success_avg_single_step_latency_ms":
            mn = np.divide(ag_n[:, 3], ag_n[:, 4], out=np.full(reps, np.nan), where=ag_n[:, 4] > 0)
            mb = np.divide(ag_b[:, 3], ag_b[:, 4], out=np.full(reps, np.nan), where=ag_b[:, 4] > 0)
        elif metric == "success_avg_cumulative_latency_ms":
            mn = np.divide(ag_n[:, 5], ag_n[:, 6], out=np.full(reps, np.nan), where=ag_n[:, 6] > 0)
            mb = np.divide(ag_b[:, 5], ag_b[:, 6], out=np.full(reps, np.nan), where=ag_b[:, 6] > 0)
        else:
            mn = ag_n[:, 7] / N; mb = ag_b[:, 7] / N
        d = mn - mb; d = d[np.isfinite(d)]
        delta = (pn - pb) if (pn is not None and pb is not None) else None
        if len(d) == 0 or delta is None:
            ci_lo = ci_hi = p = None
        else:
            ci_lo = float(np.percentile(d, 2.5)); ci_hi = float(np.percentile(d, 97.5))
            c_le = int(np.sum(d <= 0.0)); c_ge = int(np.sum(d >= 0.0))
            p = min(1.0, 2.0 * min((c_le + 1) / (len(d) + 1), (c_ge + 1) / (len(d) + 1)))
        out[metric] = {
            "baseline_value": pb, "new_value": pn, "delta": delta,
            "relative_pct": ((delta / pb * 100.0) if (delta is not None and pb not in (None, 0.0)) else None),
            "sr_pp_diff": (delta * 100.0) if (metric == "sr" and delta is not None) else None,
            "ci95_low": ci_lo, "ci95_high": ci_hi, "p_boot_two_sided": p,
            "n_tasks": int(len(vec_base["S"])), "n_maps": int(len(maps)),
            "bootstrap_reps": int(len(d)), "bootstrap_seed": BOOT_SEED,
            "cluster_unit": "map_id",
            "reused_task_resample_indices": True,
        }
    return out


def main():
    bl.ensure_dirs()
    ep = bl.CONFIG["eval_protocol"]["val_seen"]
    raw = json.loads(Path(ep["manifest"]).read_text())
    tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    maps = sorted({str(t["map"]) for t in tasks})
    # task map is in row map_id or map; build idx_by_map using each dataset's row order (all same manifest order)
    def idx_by_map_for(rows):
        d = {}
        for i, r in enumerate(rows):
            m = str(r.get("map", r.get("map_id", r.get("map_id", ""))))
            d.setdefault(m, []).append(i)
        return {m: np.asarray(v, dtype=np.int64) for m, v in d.items()}
    # new 4 rows
    new_rows = {}
    for a in bl.ALGO_ORDER:
        rows = bl.read_history(bl.VAL_SEEN_ROOT / a / "journal.jsonl")
        if len(rows) != 2498:
            raise SystemExit(f"{a} val rows {len(rows)}")
        new_rows[a] = rows
    # load references from historical CSV & journals
    with open(bl.CONFIG["historical"]["all_strategy_metrics_csv"], newline="", encoding="utf-8") as f:
        ref = {r["strategy_key"]: r for r in csv.DictReader(f) if r.get("experiment") == "K11-A"}
    ref_rows = {}
    for key in ["ppo", "min_latency", "max_quality_sr", "raga_sr", "ddqn", "ddpg", "td3", "sac"]:
        rows = bl.read_history(ref[key]["source_journal_path"])
        if len(rows) != 2498:
            raise SystemExit(f"ref {key} rows {len(rows)}")
        ref_rows[key] = rows
    # verify all same map order as manifest
    base_maps_order = [str(t["map"]) for t in tasks]
    for name, rows in list(new_rows.items()) + list(ref_rows.items()):
        rm = [str(r.get("map", r.get("map_id"))) for r in rows]
        if rm != base_maps_order:
            raise SystemExit(f"map order mismatch for {name}")
    idx_by_map = idx_by_map_for(new_rows["ddqn"])
    rng = np.random.default_rng(BOOT_SEED)
    boot_idxs = rng.integers(0, len(maps), size=(BOOT_REPS, len(maps)))
    vecs_new = {a: build_vec(new_rows[a]) for a in bl.ALGO_ORDER}
    vecs_ref = {k: build_vec(ref_rows[k]) for k in ref_rows}
    out_rows = []
    # comparisons: each new algo vs Original PPO + 3 fixed + original K11-A two-layer same algo
    pairs = [("ppo", "Original PPO (2-layer decayed LR, C1 ep6000)"),
             ("min_latency", "Min-Latency"), ("max_quality_sr", "Max-Quality-SR"), ("raga_sr", "RAGA-SR")]
    for a in bl.ALGO_ORDER:
        for base_key, base_label in pairs + [(a, f"Original K11-A 2-layer {bm.LABEL[a]} (decayed LR, C1)")]:
            res = compare(vecs_new[a], vecs_ref[base_key], maps, idx_by_map, boot_idxs)
            for metric in METRICS:
                out_rows.append({
                    "new_key": a, "new_label": f"{bm.LABEL[a]}-NetDepth-FixedLR-C1",
                    "baseline_key": base_key, "baseline_label": base_label,
                    "metric": metric, **res[metric]})
    fields = ["new_key", "new_label", "baseline_key", "baseline_label", "metric", "baseline_value",
              "new_value", "delta", "relative_pct", "sr_pp_diff", "ci95_low", "ci95_high",
              "p_boot_two_sided", "n_tasks", "n_maps", "bootstrap_reps", "bootstrap_seed",
              "cluster_unit", "reused_task_resample_indices"]
    bl.write_csv(bl.DATA / "val_seen_bootstrap_paired_vs_baselines.csv", out_rows, fieldnames=fields)
    bl.write_csv(bl.ROOT / "val_seen_bootstrap_paired_vs_baselines.csv", out_rows, fieldnames=fields)
    bl.write_json_atomic(bl.DATA / "val_seen_bootstrap_metadata.json", {
        "schema": "map_cluster_paired_bootstrap_v1", "updated_at": bl.now_bjt(),
        "method": "Nonparametric paired map-cluster bootstrap: sample 24 maps with replacement (equal probability per unique map); all policies share identical resampled maps/tasks; metrics recomputed from raw per-task rows",
        "reps": BOOT_REPS, "seed": BOOT_SEED, "n_maps": len(maps),
        "limitations": ["Single training seed per algorithm/configuration; bootstrap quantifies task/map sampling uncertainty only, not training-seed/random-initialization uncertainty.",
                        "Val-Seen finite sample from 24 maps; map-cluster bootstrap preserves within-map correlation but may understate between-map generalization.",
                        "No claim of significance beyond bootstrap 95% intervals; p-values are coarse two-sided bootstrap tails."],
        "n_rows": len(out_rows)})
    print(json.dumps({"rows": len(out_rows), "reps": BOOT_REPS, "seed": BOOT_SEED, "n_maps": len(maps)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
