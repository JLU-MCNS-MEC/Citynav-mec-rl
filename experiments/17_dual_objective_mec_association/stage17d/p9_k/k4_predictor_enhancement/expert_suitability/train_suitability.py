#!/usr/bin/env python3
"""K4-D: five-head state-level expert suitability predictor (M2 trunk)."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
sys.path.insert(0, str(P9K / "k4_predictor_enhancement/architecture_ablation"))

import k4_models as km                                # noqa: E402

FEAT = Path("/data/citynav_mec/runs/p9_k/k4d/features")
FEAT2 = Path("/data/citynav_mec/runs/p9_k/k4d/features_extra")
NORM = P9K / "k4_predictor_enhancement/data_ablation/j1_mix/norm_stats.json"
KEYS = ["small", "medium", "ts", "tm", "large"]
BLOCKS = (("state129", 129), ("cur_pool", 2048), ("target", 512),
          ("hist_vis", 2048), ("belief", 10), ("match", 5),
          ("landmarks", 24), ("uav", 3), ("hist_pose", 3), ("hist_act", 4))
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")


class SuitNet(nn.Module):
    def __init__(self, d_in=4786, hid=512, fuse=1024):
        super().__init__()
        self.trunk = km.M2Trunk(hid, fuse)
        self.head = nn.Linear(fuse, 5)

    def forward(self, x):
        return torch.sigmoid(self.head(self.trunk(x)))


def load(dirs):
    norm = json.loads(Path(NORM).read_text())
    X, Y, M, split, task, refsucc = [], [], [], [], [], []
    files = []
    for d in dirs:
        files += glob.glob(str(Path(d) / "shard*" / "*.npz"))
    for p in files:
        z = np.load(p)
        parts = []
        for name, d in BLOCKS:
            mean = np.asarray(norm[name]["mean"], np.float32)
            std = np.asarray(norm[name]["std"], np.float32)
            parts.append((np.asarray(z[name], np.float32) - mean) /
                         np.maximum(std, 1e-6))
        X.append(np.concatenate(parts))
        Y.append(np.nan_to_num(z["y"], nan=0.0)); M.append(z["mask"])
        split.append({"train": 0, "val": 1, "test": 2}[str(z["split"])])
        task.append(int(z["task_index"]))
        refsucc.append(int(z["ref_success"]))
    return (np.stack(X), np.stack(Y), np.stack(M), np.asarray(split),
            np.asarray(task), np.asarray(refsucc))


def masked_metrics(p, y, m, thr=0.5):
    ok = m > 0
    yy = y[ok]; pp = p[ok]; pred = (pp >= thr).astype(np.float32)
    f1s = []
    for c in (0, 1):
        tp = np.sum((yy == c) & (pred == c))
        fp = np.sum((yy != c) & (pred == c))
        fn = np.sum((yy == c) & (pred != c))
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        f1s.append(2 * pr * rc / max(pr + rc, 1e-9))
    per = []
    for k in range(5):
        mk = m[:, k] > 0
        if mk.sum() == 0:
            per.append(None); continue
        yk = y[mk, k]; pk = p[mk, k]
        tp = np.sum((yk >= .5) & (pk >= thr)); fp = np.sum((yk < .5) & (pk >= thr))
        fn = np.sum((yk >= .5) & (pk < thr))
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        per.append(float(2 * pr * rc / max(pr + rc, 1e-9)))
    return {"macro_f1": float(np.mean(f1s)), "per_expert_f1": per,
            "acc": float(np.mean(pred == yy))}


def best_expert_metrics(p, y, m):
    ok = m > 0
    n = 0; hit = 0; pair_ok = 0; pair_n = 0
    for i in range(len(y)):
        mk = ok[i]
        if mk.sum() < 2:
            continue
        yy = y[i][mk]; pp = p[i][mk]
        if yy.max() - yy.min() < 1e-9:
            continue
        n += 1
        best = set(np.where(yy == yy.max())[0])
        top = set(np.where(pp == pp.max())[0])
        if best & top:
            hit += 1
        for a in range(len(yy)):
            for b in range(a + 1, len(yy)):
                if yy[a] == yy[b]:
                    continue
                pair_n += 1
                if (yy[a] > yy[b] and pp[a] > pp[b]) or (yy[b] > yy[a] and pp[b] > pp[a]):
                    pair_ok += 1
    return {"n_diff": n, "best_acc": hit / max(n, 1),
            "pair_acc": pair_ok / max(pair_n, 1), "pairs": pair_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(HERE / "runs/M2_suit"))
    ap.add_argument("--features", default=f"{FEAT},{FEAT2}")
    ap.add_argument("--rank-beta", type=float, default=0.5)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dirs = [x for x in args.features.split(",") if Path(x).exists()]
    X, Y, M, split, task, refsucc = load(dirs)
    tr, va, te = split == 0, split == 1, split == 2
    print("states train/val/test", tr.sum(), va.sum(), te.sum())
    Xtr = torch.as_tensor(X[tr], device=args.device)
    Ytr = torch.as_tensor(Y[tr], device=args.device)
    Mtr = torch.as_tensor(M[tr].astype(np.float32), device=args.device)
    model = SuitNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    best = -1; best_ep = -1; hist = []
    n = len(Xtr)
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
            rl = rl / max(rn, 1)
            loss = bce + args.rank_beta * rl
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.item()))
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.as_tensor(X[va], device=args.device)).cpu().numpy()
        met = masked_metrics(pv, Y[va], M[va])
        row = {"epoch": ep, "loss": float(np.mean(losses)),
               "val_macro_f1": met["macro_f1"], "val_acc": met["acc"]}
        hist.append(row)
        state = {"model": model.state_dict(), "epoch": ep, "metrics": met}
        torch.save(state, out / "latest.pt")
        if met["macro_f1"] > best:
            best = met["macro_f1"]; best_ep = ep
            torch.save(state, out / "best.pt")
        print(f"epoch {ep} loss={row['loss']:.4f} valF1={best:.4f}@{best_ep}",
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
    # baselines: fixed expert priors (quality order from stage14r)
    quality = np.asarray([0.6132, 0.5995, 0.6459, 0.6421, 0.6395])
    base = {}
    for name, order in (("ts", [2]), ("small", [0]), ("quality", list(np.argsort(-quality))),
                        ("reverse_quality", list(np.argsort(quality)))):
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
