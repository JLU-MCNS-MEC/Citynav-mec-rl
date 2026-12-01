#!/usr/bin/env python3
"""Train and validate the P6 R2 (remaining length) and R3 (success) predictors.

R2 is trained on successful trajectories only (failed/truncated trajectories
do not define a meaningful remaining task length).  R3 uses all states and is
calibrated on the disjoint predictor-val split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def ece(prob, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    val = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if m.any():
            val += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(val)


def train(kind, tr, va, out):
    X, y = tr
    Xv, yv = va
    mean, std = X.mean(0), X.std(0) + 1e-8
    Xn = (X - mean) / std
    Xvn = (Xv - mean) / std
    model = MLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss() if kind == "length" else nn.BCEWithLogitsLoss()
    Xt = torch.as_tensor(Xn, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    Xvt = torch.as_tensor(Xvn, dtype=torch.float32)
    yvt = torch.as_tensor(yv, dtype=torch.float32)
    best, best_state, patience = None, None, 0
    for ep in range(300):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xvt)
            vloss = float(lossf(pv, yvt))
        if best is None or vloss < best:
            best, patience = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = model(Xvt)
        pt = model(Xt)
    if kind == "length":
        pred = pv.numpy() * 200.0
        truth = yv * 200.0
        mae = float(np.mean(np.abs(pred - truth)))
        rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        ss_res = float(np.sum((pred - truth) ** 2))
        ss_tot = float(np.sum((truth - truth.mean()) ** 2))
        metrics = {"mae_steps": mae, "rmse_steps": rmse,
                   "r2": 1 - ss_res / max(ss_tot, 1e-9),
                   "val_loss": best, "n_train": len(X), "n_val": len(Xv)}
        prob = None
    else:
        prob = 1.0 / (1.0 + np.exp(-pv.numpy()))
        truth = yv
        pred_lab = (prob >= 0.5).astype(int)
        metrics = {
            "accuracy": float((pred_lab == truth).mean()),
            "brier": float(np.mean((prob - truth) ** 2)),
            "ece_10": ece(prob, truth),
            "base_rate": float(truth.mean()),
            "val_loss": best, "n_train": len(X), "n_val": len(Xv),
        }
        # AUROC
        order = np.argsort(prob)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(prob) + 1)
        pos = truth == 1
        npos, nneg = int(pos.sum()), int((~pos).sum())
        if npos and nneg:
            metrics["auroc"] = float(
                (ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    ck = {"kind": kind, "mean": mean.astype(np.float32),
          "std": std.astype(np.float32), "model": model.state_dict(),
          "metrics": metrics}
    torch.save(ck, out)
    print(kind, json.dumps(metrics, indent=2))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tr = np.load(Path(args.train) / "data.npz")
    va = np.load(Path(args.val) / "data.npz")
    Xtr, ytr = tr["features"], tr["success"].astype(np.float32)
    Xva, yva = va["features"], va["success"].astype(np.float32)
    # R2: successful trajectories only, target remaining steps / 200.
    m2tr, m2va = ytr > 0.5, yva > 0.5
    r2tr = (Xtr[m2tr], tr["remaining"][m2tr].astype(np.float32) / 200.0)
    r2va = (Xva[m2va], va["remaining"][m2va].astype(np.float32) / 200.0)
    m2 = train("length", r2tr, r2va, out / "r2.pt")
    m3 = train("success", (Xtr, ytr), (Xva, yva), out / "r3.pt")
    (out / "metrics.json").write_text(json.dumps({"R2": m2, "R3": m3}, indent=2))
    (out / "config.json").write_text(json.dumps({
        "r2_path": str((out / "r2.pt").resolve()),
        "r3_path": str((out / "r3.pt").resolve()),
        "feature_names": json.loads((Path(args.train) / "meta.json").read_text())["feature_names"],
    }, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
