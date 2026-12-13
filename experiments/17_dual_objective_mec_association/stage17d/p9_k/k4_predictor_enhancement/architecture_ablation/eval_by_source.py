#!/usr/bin/env python3
"""Evaluate a predictor on R-test and R2-test subsets separately.

All models see raw memmap features normalised with their own training stats,
so B0 (Dataset-R) and B1/M1/M2 (R+R2) are compared on the *same* R test rows
and separately on the independent R2 test rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
P9J = STAGE17D / "p9_j"
sys.path.insert(0, str(P9J / "scripts"))
sys.path.insert(0, str(HERE))

import j1_data as jd                                 # noqa: E402
from train_predictor import evaluate_action, predict_agreement, \
    agreement_metrics                            # noqa: E402
import k4_models                                     # noqa: E402

BLOCKS = (("state129", 129), ("cur_pool", 2048), ("target", 512),
          ("hist_vis", 2048), ("belief", 10), ("match", 5),
          ("landmarks", 24), ("uav", 3), ("hist_pose", 3), ("hist_act", 4))


def load_raw(mix, idx):
    parts = []
    for name, _ in BLOCKS:
        a = np.load(mix / f"{name}.npy", mmap_mode="r")
        parts.append(np.asarray(a[idx], np.float32))
    return np.concatenate(parts, axis=1)


def normalise(X, norm_path):
    st = json.loads(Path(norm_path).read_text())
    out, pos = [], 0
    for name, d in BLOCKS:
        mean = np.asarray(st[name]["mean"], np.float32)
        std = np.asarray(st[name]["std"], np.float32)
        out.append((X[:, pos:pos + d] - mean) / np.maximum(std, 1e-6))
        pos += d
    return np.concatenate(out, axis=1)


def stop_f1(y, pred):
    tp = np.sum((y == 0) & (pred == 0)); fp = np.sum((y != 0) & (pred == 0))
    fn = np.sum((y == 0) & (pred != 0))
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return float(2 * p * r / max(p + r, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--task", required=True, choices=["action", "agreement"])
    ap.add_argument("--arch", required=True, choices=["M0", "M1", "M2"])
    ap.add_argument("--norm", required=True)
    ap.add_argument("--mix", default=str(
        P9K / "k4_predictor_enhancement/data_ablation/j1_mix"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    mix = Path(args.mix)
    source = np.load(mix / "source.npy"); split = np.load(mix / "split.npy")
    y_act = np.load(mix / "actions.npy"); y_agree = np.load(mix / "agree.npy")
    y_dis = np.load(mix / "disagree.npy")
    ck = torch.load(Path(args.model_dir) / "best.pt", map_location="cpu",
                    weights_only=False)
    cfg = ck.get("config", {})
    model = k4_models.build(args.task, args.arch,
                            int(cfg.get("d_in", 4786)),
                            int(cfg.get("hidden", 256)),
                            args.task == "agreement")
    model.load_state_dict(ck["model"]); model.to(args.device).eval()
    out = {}
    for src, name in ((0, "R_test"), (1, "R2_test")):
        idx = np.where((source == src) & (split == 2))[0]
        X = normalise(load_raw(mix, idx), args.norm)
        if args.task == "action":
            m, pred = evaluate_action(model, X, y_act[idx], args.device)
            m["stop_f1"] = stop_f1(y_act[idx].ravel(), pred.ravel())
            m["per_head_stop_f1"] = [stop_f1(y_act[idx][:, k], pred[:, k])
                                     for k in range(5)]
        else:
            p, d = predict_agreement(model, X, args.device)
            m = {"agreement": agreement_metrics(p, y_agree[idx])}
            if d is not None:
                m["disagreement"] = jd.binary_metrics(y_dis[idx], d, 0.5)
                m["disagreement"]["auroc"] = jd.auroc(y_dis[idx], d)
                m["disagreement"]["auprc"] = jd.auprc(y_dis[idx], d)
        out[name] = {"n": int(len(idx)), **m}
        print(name, "n", len(idx),
              "F1", round((m["mean_macro_f1"] if args.task == "action"
                           else m["agreement"]["mean_macro_f1"]), 4))
    (Path(args.model_dir) / "test_by_source.json").write_text(
        json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
