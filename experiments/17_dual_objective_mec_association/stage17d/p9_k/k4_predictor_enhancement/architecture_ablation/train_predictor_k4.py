#!/usr/bin/env python3
"""K4-C trainer: same P9-J recipe with selectable architecture (M0/M1/M2)
and optional GPU-resident feature cache to reduce per-batch copies."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
P9J = STAGE17D / "p9_j"
sys.path.insert(0, str(P9J / "scripts"))
sys.path.insert(0, str(HERE))

import j1_data as jd                                 # noqa: E402
from train_predictor import (set_seed, class_weights, evaluate_action,
                             predict_agreement, agreement_metrics,
                             swap_opportunity)          # noqa: E402
import k4_models                                     # noqa: E402

KEYS = ["small", "medium", "ts", "tm", "large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["action", "agreement"])
    ap.add_argument("--mode", required=True, choices=["S", "M"])
    ap.add_argument("--arch", default="M0", choices=["M0", "M1", "M2"])
    ap.add_argument("--disagree-head", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu-cache", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()
    import os
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    set_seed(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = jd.J1Data()
    Xtr = data.features("train", args.mode)
    Xva = data.features("val", args.mode)
    Xte = data.features("test", args.mode)
    if args.limit_train:
        Xtr = Xtr[:args.limit_train]
    ytr = data.labels("train")
    yva = data.labels("val")
    yte = data.labels("test")
    if args.limit_train:
        ytr = {k: v[:args.limit_train] for k, v in ytr.items()}
    if len(Xva) == 0:
        nv = min(1024, len(Xtr)); Xva = Xtr[:nv]
        yva = {k: v[:nv] for k, v in ytr.items()}
    if len(Xte) == 0:
        Xte = Xtr[:min(1024, len(Xtr))]
        yte = {k: v[:len(Xte)] for k, v in ytr.items()}
    meta_te = {
        "d_coll": data.selected("d_coll", "test"),
        "feasible": data.selected("feasible", "test"),
        "ref_node": data.selected("ref_node", "test"),
        "ref_action": data.selected("ref_action", "test"),
        "actions": yte["actions"], "policy": data.selected("policy", "test"),
        "agree": yte["agree"],
    }
    d_in = Xtr.shape[1]
    config = vars(args).copy()
    config.update({"d_in": d_in, "n_train": len(Xtr), "n_val": len(Xva),
                   "n_test": len(Xte),
                   "params": None})
    model = k4_models.build(args.task, args.arch, d_in, args.hidden,
                            args.disagree_head).to(args.device)
    config["params"] = int(sum(p.numel() for p in model.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    if args.task == "action":
        cw = [class_weights(ytr["actions"][:, k]).to(args.device)
              for k in range(5)]
        ytr_t = torch.as_tensor(ytr["actions"], device=args.device)
    else:
        pos_w = []
        for k in range(4):
            y = ytr["agree"][:, k]
            pos_w.append(torch.tensor(
                (len(y) - y.sum()) / max(int(y.sum()), 1),
                dtype=torch.float32, device=args.device))
        ytr_t = torch.as_tensor(ytr["agree"], device=args.device)
        dis_t = torch.as_tensor(ytr["disagree"], device=args.device)
        dis_pos = torch.tensor(
            (len(ytr["disagree"]) - ytr["disagree"].sum())
            / max(int(ytr["disagree"].sum()), 1),
            dtype=torch.float32, device=args.device)
    Xg = None
    if args.gpu_cache:
        Xg = torch.as_tensor(Xtr, device=args.device)
        print(f"gpu cache {Xg.numel() * 4 / 1e9:.2f} GB", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = -1.0; best_ep = -1; patience = 0; metric = None; epoch = 0
    hist_path = out / "history.jsonl"
    if hist_path.exists():
        hist_path.unlink()
    n = len(Xtr)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.default_rng(args.seed + epoch).permutation(n)
        t0 = time.time(); losses = []
        for lo in range(0, n, args.batch):
            idx = perm[lo:lo + args.batch]
            if Xg is not None:
                xb = Xg[torch.as_tensor(idx, device=args.device)]
            else:
                xb = torch.as_tensor(Xtr[idx], device=args.device)
            if args.task == "action":
                logits = model(xb)
                yb = ytr_t[idx]
                loss = sum(F.cross_entropy(logits[:, k], yb[:, k],
                                           weight=cw[k])
                           for k in range(5)) / 5
            else:
                o, dlog = model(xb)
                yb = ytr_t[idx]
                loss = sum(F.binary_cross_entropy_with_logits(
                    o[:, k], yb[:, k].float(), pos_weight=pos_w[k])
                    for k in range(4)) / 4
                if dlog is not None:
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                        dlog, dis_t[idx].float(), pos_weight=dis_pos)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.item()))
        sched.step()
        if args.task == "action":
            va, _ = evaluate_action(model, Xva, yva["actions"], args.device)
            metric = va["mean_macro_f1"]
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "val": va, "metric": metric,
                   "seconds": round(time.time() - t0, 1),
                   "lr": sched.get_last_lr()[0]}
        else:
            pv, dv = predict_agreement(model, Xva, args.device)
            am = agreement_metrics(pv, yva["agree"])
            metric = am["mean_macro_f1"]
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "val_agreement": am, "metric": metric,
                   "seconds": round(time.time() - t0, 1),
                   "lr": sched.get_last_lr()[0]}
            if dv is not None:
                row["val_disagreement"] = jd.binary_metrics(
                    yva["disagree"], dv, 0.5)
        with hist_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        state = {"model": model.state_dict(), "epoch": epoch,
                 "metric": metric, "config": config,
                 "optimizer": opt.state_dict()}
        torch.save(state, out / "latest.pt")
        if best >= 0 and (out / "best.pt").exists():
            (out / "prev.pt").write_bytes((out / "best.pt").read_bytes())
        if metric > best:
            best = metric; best_ep = epoch; patience = 0
            torch.save(state, out / "best.pt")
        else:
            patience += 1
        print(f"epoch {epoch} loss={row['train_loss']:.4f} "
              f"metric={metric:.4f} best={best:.4f}@{best_ep} "
              f"pat={patience}", flush=True)
        if patience >= args.patience:
            break
    torch.save({"model": model.state_dict(), "epoch": epoch,
                "metric": metric, "config": config}, out / "final.pt")
    ck = torch.load(out / "best.pt", map_location=args.device,
                    weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    taus = [0.5, 0.9, 0.95, 0.99]
    if args.task == "action":
        ta, pred = evaluate_action(model, Xte, yte["actions"], args.device)
        probs = []
        with torch.no_grad():
            for lo in range(0, len(Xte), 8192):
                xb = torch.as_tensor(Xte[lo:lo + 8192], device=args.device)
                probs.append(torch.softmax(model(xb), -1).cpu().numpy())
        P = np.concatenate(probs, 0)
        agree_prob = np.stack([np.sum(P[:, k] * P[:, 2], axis=1)
                               for k in (0, 1, 3, 4)], axis=1)
        detail = {"action": ta,
                  "derived_agreement": agreement_metrics(
                      agree_prob, yte["agree"]),
                  "swap_opportunity": swap_opportunity(agree_prob, taus,
                                                       meta_te)}
        detail["confusion"] = {}
        for k in range(5):
            cm = np.zeros((4, 4), np.int64)
            for t, p in zip(yte["actions"][:, k], pred[:, k]):
                cm[int(t), int(p)] += 1
            detail["confusion"][KEYS[k]] = cm.tolist()
            detail[f"per_class_{KEYS[k]}"] = jd.per_class_report(
                yte["actions"][:, k], pred[:, k])
    else:
        pt, dt = predict_agreement(model, Xte, args.device)
        detail = {"agreement": agreement_metrics(pt, yte["agree"]),
                  "swap_opportunity": swap_opportunity(pt, taus, meta_te)}
        if dt is not None:
            detail["disagreement"] = jd.binary_metrics(yte["disagree"], dt,
                                                       0.5)
            detail["disagreement"]["auprc"] = jd.auprc(yte["disagree"], dt)
            detail["disagreement"]["auroc"] = jd.auroc(yte["disagree"], dt)
            detail["disagreement"]["miss_rate"] = 1.0 - detail[
                "disagreement"]["recall"]
    detail["best_epoch"] = best_ep
    detail["best_val_metric"] = best
    detail["params"] = int(sum(p.numel() for p in model.parameters()))
    (out / "test_metrics.json").write_text(json.dumps(detail, indent=1) + "\n")
    print(json.dumps({"best_epoch": best_ep, "best_val": best,
                      "params": detail["params"]}, indent=1))


if __name__ == "__main__":
    main()
