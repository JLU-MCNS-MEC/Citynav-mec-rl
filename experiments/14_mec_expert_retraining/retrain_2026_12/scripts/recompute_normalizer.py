#!/usr/bin/env python3
"""Recompute Train-only normalization statistics on the newly materialised
Stage 11B memmap.

Mirrors stability_revision/prepare_normalizer.py exactly for the standardized
features (belief 10, match 5, history_pose 3 valid steps), but:
  * reads the new memmap under /data (not the old server path),
  * does not require current.npy (it is not materialised in this retrain),
  * writes to a NEW file, leaving the historical normalizer untouched.
The output must be used by BOTH training and Val-Seen evaluation for
TS / TM-R3 / Large-R4.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED, DEV_FRAC = 42, 0.02
DEFAULT_DATA = Path(
    "/home/zhangty/workspaces/Citynav-mec-rl/experiments/11_teacher_geometry_ablation"
    "/11B_transformer_m_v4/results/data/train_seen_memmap")
DEFAULT_OUT = Path(
    "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")


def split_index(data: Path) -> np.ndarray:
    ep = {int(k): tuple(v) for k, v in json.loads(
        (data / "ep_ranges.json").read_text(encoding="utf-8")).items()}
    eps = np.asarray(sorted(ep), dtype=np.int64)
    rng = np.random.default_rng(SEED * 7777 + 14)
    perm = rng.permutation(eps)
    n_dev = max(1, int(round(len(eps) * DEV_FRAC)))
    dev = set(int(x) for x in perm[:n_dev])
    train_eps = [k for k in sorted(ep) if k not in dev]
    return (np.concatenate([np.arange(ep[k][0], ep[k][1], dtype=np.int64)
                            for k in train_eps]),
            len(eps), len(train_eps), len(dev))


def moments(a: np.ndarray) -> dict:
    a64 = a.astype(np.float64)
    mean = a64.mean(axis=0)
    std = a64.std(axis=0)
    std_safe = np.where(std < 1e-6, 1.0, std)
    return {"mean": mean.tolist(), "std": std_safe.tolist(),
            "raw_std": std.tolist(),
            "min": a64.min(axis=0).tolist(), "max": a64.max(axis=0).tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--compare", default="/home/zhangty/workspaces/Citynav-mec-rl/"
                    "experiments/14_mec_expert_retraining/stability_revision/"
                    "normalization_statistics.json")
    args = ap.parse_args()
    data = Path(args.data)
    out = Path(args.out)
    if not (data / "ep_ranges.json").exists():
        raise SystemExit(f"BLOCKED: {data}/ep_ranges.json missing; materialise first")

    idx, n_eps, n_train_eps, n_dev_eps = split_index(data)
    print(f"episodes={n_eps} train={n_train_eps} dev={n_dev_eps} "
          f"train_states={len(idx):,}", flush=True)
    belief = np.load(data / "belief.npy", mmap_mode="r")[idx]
    match = np.load(data / "match.npy", mmap_mode="r")[idx]
    hp = np.load(data / "hist_pose.npy", mmap_mode="r")[idx]
    hm = np.load(data / "hist_mask.npy", mmap_mode="r")[idx]
    valid = hm > 0.5

    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(len(idx), size=min(100_000, len(idx)), replace=False))
    hvis = np.load(data / "hist_vis.npy", mmap_mode="r")[idx[sample]]
    tgt = np.load(data / "target_emb.npy", mmap_mode="r")[idx[sample]]
    lm = np.load(data / "landmarks.npy", mmap_mode="r")[idx[sample]]
    st = np.load(data / "states.npy", mmap_mode="r")[idx[sample]]

    stats = {
        "meta": {
            "stage": "14-retrain-2026-12",
            "fit_split": "train (dev-holdout excluded)",
            "seed": SEED, "dev_frac": DEV_FRAC,
            "n_episodes": n_eps, "n_train_episodes": n_train_eps,
            "n_dev_episodes": n_dev_eps, "n_train_states": int(len(idx)),
            "n_history_valid_steps": int(valid.sum()),
            "dev_or_val_seen_used": False,
            "applies_to": ["Transformer-S", "Transformer-M-R3", "Large-R4"],
            "source_memmap": str(data),
        },
        "standardized": {
            "belief": {"dims": 10, "model_indices": [0, 1, 2, 3, 5, 6, 7],
                       **moments(belief)},
            "match": {"dims": 5, "model_indices": [0, 1, 2, 3, 4],
                      **moments(match)},
            "history_pose": {"dims": 3, "note": "valid steps only (hist_mask>0.5)",
                             **moments(hp[valid])},
        },
        "untouched": {
            "history_vis": {"note": "frozen ResNet pooled features",
                            "mean": float(hvis.mean()), "std": float(hvis.std()),
                            "min": float(hvis.min()), "max": float(hvis.max())},
            "target_emb": {"note": "frozen goal descriptor",
                           "mean": float(tgt.mean()), "std": float(tgt.std()),
                           "min": float(tgt.min()), "max": float(tgt.max())},
            "landmarks": {"note": "dist/50 and bearing/pi already applied",
                          "w_min": float(lm[..., 2].min()),
                          "w_median": float(np.median(lm[..., 2])),
                          "w_max": float(lm[..., 2].max())},
            "states": {"note": "world coordinates, relative geometry only",
                       "x_range": [float(st[:, 0].min()), float(st[:, 0].max())],
                       "y_range": [float(st[:, 1].min()), float(st[:, 1].max())],
                       "yaw_range": [float(st[:, 2].min()), float(st[:, 2].max())]},
            "relation": {"note": "derived from landmarks, already normalized"},
            "current": {"note": "not materialised in this retrain; skipped"},
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    print(json.dumps({
        "belief_mean": np.round(stats["standardized"]["belief"]["mean"], 3).tolist(),
        "belief_std": np.round(stats["standardized"]["belief"]["std"], 3).tolist(),
        "match_mean": np.round(stats["standardized"]["match"]["mean"], 3).tolist(),
        "match_std": np.round(stats["standardized"]["match"]["std"], 3).tolist(),
        "pose_mean": np.round(stats["standardized"]["history_pose"]["mean"], 3).tolist(),
        "pose_std": np.round(stats["standardized"]["history_pose"]["std"], 3).tolist(),
    }, indent=1))

    compare = Path(args.compare)
    if compare.exists():
        old = json.loads(compare.read_text(encoding="utf-8"))["standardized"]
        print("\ncomparison vs historical (mean_abs_delta / std_abs_delta):")
        for key in ("belief", "match", "history_pose"):
            for field in ("mean", "std"):
                a = np.asarray(old[key][field], np.float64)
                b = np.asarray(stats["standardized"][key][field], np.float64)
                d = np.abs(a - b)
                print(f"  {key}.{field}: max={d.max():.6g} mean={d.mean():.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
