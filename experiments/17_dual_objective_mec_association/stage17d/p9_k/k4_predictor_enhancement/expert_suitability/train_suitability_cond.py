#!/usr/bin/env python3
"""K4-D suitability predictor conditioned on M2 expert-action predictions.

Input = 4786 state features + 20 M2 action probs + 4 agreement probs + 1
disagreement prob (25) -> five success heads.  Only one controlled change
versus the previous suitability model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P9K / "k4_predictor_enhancement/architecture_ablation"))

import k4_models as km                                # noqa: E402
from train_suitability import (load, masked_metrics,
                               best_expert_metrics, FEAT, FEAT2)  # noqa: E402

ARCH = P9K / "k4_predictor_enhancement/architecture_ablation"


class CondNet(nn.Module):
    def __init__(self, hid=512, fuse=1024, extra=25):
        super().__init__()
        self.trunk = km.M2Trunk(hid, fuse)
        self.extra = nn.Sequential(nn.Linear(extra, 128), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(fuse + 128, 512), nn.GELU())
        self.head = nn.Linear(512, 5)

    def forward(self, x):
        h = self.trunk(x[:, :4786])
        e = self.extra(x[:, 4786:])
        return torch.sigmoid(self.head(self.fuse(torch.cat([h, e], 1))))


def pred_features(X, device):
    ma = km.build("action", "M2", 4786, 256, False).to(device)
    ma.load_state_dict(torch.load(ARCH / "M2_action/best.pt",
                                  map_location=device,
                                  weights_only=False)["model"])
    mb = km.build("agreement", "M2", 4786, 256, True).to(device)
    mb.load_state_dict(torch.load(ARCH / "M2_agree/best.pt",
                                  map_location=device,
                                  weights_only=False)["model"])
    ma.eval(); mb.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(X), 2048):
            xb = torch.as_tensor(X[lo:lo + 2048], device=device)
            P = torch.softmax(ma(xb), -1).flatten(1)
            o, d = mb(xb)
            out.append(torch.cat([P, torch.sigmoid(o), torch.sigmoid(d)[:, None]], 1)
                       .cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--rank-beta", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(HERE / "runs/M2_suit_cond"))
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    X, Y, M, split, task, refsucc = load([str(FEAT), str(FEAT2)])
    P = pred_features(X, args.device)
    X = np.concatenate([X, P], 1).astype(np.float32)
    tr, va, te = split == 0, split == 1, split == 2
    print("states", tr.sum(), va.sum(), te.sum(), "dim", X.shape[1])
    Xtr = torch.as_tensor(X[tr], device=args.device)
    Ytr = torch.as_tensor(Y[tr], device=args.device)
    Mtr = torch.as_tensor(M[tr].astype(np.float32), device=args.device)
    model = CondNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    best = -1; best_ep = -1; hist = []; n = len(Xtr)
    for ep in range(1, args.epochs + 1):
        model.train(); perm = np.random.default_rng(args.seed + ep).permutation(n)
        losses = []
        for lo in range(0, n, args.batch):
            idx = perm[lo:lo + args.batch]
            p = model(Xtr[idx])
            bce = (F.binary_cross_entropy(p, Ytr[idx], reduction="none")
                   * Mtr[idx]).sum() / Mtr[idx].sum().clamp(min=1)
            yb = Ytr[idx]; mb = Mtr[idx]
            rl = 0.0; rn = 0
            for i in range(p.shape[0]):
                ok = torch.where(mb[i] > 0)[0]
                for a in ok:
                    for b in ok:
                        if yb[i, a] > yb[i, b]:
                            rl = rl + F.softplus(-(p[i, a] - p[i, b]))
                            rn += 1
            loss = bce + args.rank_beta * (rl / max(rn, 1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.item()))
        sched.step(); model.eval()
        with torch.no_grad():
            pv = model(torch.as_tensor(X[va], device=args.device)).cpu().numpy()
        met = masked_metrics(pv, Y[va], M[va])
        hist.append({"epoch": ep, "loss": float(np.mean(losses)),
                     "val_f1": met["macro_f1"]})
        state = {"model": model.state_dict(), "epoch": ep, "metrics": met}
        torch.save(state, out / "latest.pt")
        if met["macro_f1"] > best:
            best = met["macro_f1"]; best_ep = ep
            torch.save(state, out / "best.pt")
        print(f"epoch {ep} loss={np.mean(losses):.4f} valF1={best:.4f}@{best_ep}",
              flush=True)
    (out / "history.jsonl").write_text(
        "\n".join(json.dumps(r) for r in hist) + "\n")
    ck = torch.load(out / "best.pt", map_location=args.device,
                    weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        pt = model(torch.as_tensor(X[te], device=args.device)).cpu().numpy()
    met = masked_metrics(pt, Y[te], M[te])
    met.update(best_expert_metrics(pt, Y[te], M[te]))
    met["best_epoch"] = best_ep
    met["params"] = int(sum(p.numel() for p in model.parameters()))
    quality = np.asarray([0.6132, 0.5995, 0.6459, 0.6421, 0.6395])
    base = {}
    for name, order in (("ts", [2]), ("small", [0]),
                        ("quality", list(np.argsort(-quality)))):
        pred = np.zeros_like(pt)
        for k in order:
            pred[:, k] = 1.0
        base[name] = masked_metrics(pred, Y[te], M[te])
    met["baselines"] = base
    (out / "test_metrics.json").write_text(json.dumps(met, indent=1))
    print(json.dumps({k: met[k] for k in ("macro_f1", "acc", "best_epoch",
                                         "n_diff", "best_acc", "pair_acc",
                                         "params")}, indent=1))
    print(json.dumps({k: round(v["macro_f1"], 4) for k, v in base.items()}))


if __name__ == "__main__":
    main()
