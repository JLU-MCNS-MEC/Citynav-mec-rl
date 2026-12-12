#!/usr/bin/env python3
"""P9-J1: train a lightweight action / agreement / disagreement predictor."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j1_data as jd                                  # noqa: E402

AGREE_KEYS = ["small", "medium", "tm", "large"]
KEYS = ["small", "medium", "ts", "tm", "large"]


class Trunk(nn.Module):
    def __init__(self, d_in, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.LayerNorm(hidden))

    def forward(self, x):
        return self.net(x)


class ActionNet(nn.Module):
    def __init__(self, d_in, hidden=256):
        super().__init__()
        self.trunk = Trunk(d_in, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, 4) for _ in range(5)])

    def forward(self, x):
        h = self.trunk(x)
        return torch.stack([head(h) for head in self.heads], dim=1)  # B,5,4


class AgreeNet(nn.Module):
    def __init__(self, d_in, hidden=256, disagree_head=False):
        super().__init__()
        self.trunk = Trunk(d_in, hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(4)])
        self.dis = nn.Linear(hidden, 1) if disagree_head else None

    def forward(self, x):
        h = self.trunk(x)
        out = torch.cat([head(h) for head in self.heads], dim=1)  # B,4
        d = self.dis(h).squeeze(-1) if self.dis is not None else None
        return out, d


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y, k=4):
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    w = len(y) / (k * np.maximum(cnt, 1))
    return torch.tensor(w, dtype=torch.float32)


def evaluate_action(model, X, y, device, bs=8192):
    model.eval(); preds = []
    with torch.no_grad():
        for lo in range(0, len(X), bs):
            xb = torch.as_tensor(X[lo:lo + bs], device=device)
            preds.append(model(xb).argmax(-1).cpu().numpy())
    pred = np.concatenate(preds, 0)
    out = {"heads": [], "all5_correct": float(np.mean(
        np.all(pred == y, axis=1)))}
    for k in range(5):
        acc = float(np.mean(pred[:, k] == y[:, k]))
        f1, _ = jd.macro_f1_multiclass(y[:, k], pred[:, k], 4)
        out["heads"].append({"acc": acc, "macro_f1": f1})
    out["mean_macro_f1"] = float(np.mean([h["macro_f1"] for h in out["heads"]]))
    out["mean_acc"] = float(np.mean([h["acc"] for h in out["heads"]]))
    return out, pred


def predict_agreement(model, X, device, bs=8192):
    model.eval(); probs = []; dis = []
    with torch.no_grad():
        for lo in range(0, len(X), bs):
            xb = torch.as_tensor(X[lo:lo + bs], device=device)
            o, d = model(xb)
            probs.append(torch.sigmoid(o).cpu().numpy())
            if d is not None:
                dis.append(torch.sigmoid(d).cpu().numpy())
    return (np.concatenate(probs, 0),
            np.concatenate(dis, 0) if dis else None)


def agreement_metrics(prob, agree):
    out = {"heads": []}
    for k in range(4):
        m = jd.binary_metrics(agree[:, k], prob[:, k], 0.5)
        m["macro_f1"] = jd.macro_f1_binary(agree[:, k], prob[:, k], 0.5)
        m["auroc"] = jd.auroc(agree[:, k], prob[:, k])
        m["auprc"] = jd.auprc(agree[:, k], prob[:, k])
        m["ece"] = jd.ece(agree[:, k], prob[:, k])
        out["heads"].append(m)
    out["mean_macro_f1"] = float(np.mean([h["macro_f1"] for h in out["heads"]]))
    out["mean_acc"] = float(np.mean([h["acc"] for h in out["heads"]]))
    aurocs = [h["auroc"] for h in out["heads"] if h["auroc"] is not None]
    out["mean_auroc"] = float(np.mean(aurocs)) if aurocs else None
    return out


def swap_opportunity(prob, taus, X_meta, pred_action_disagree=None):
    """Error-swap rate and oracle-saving capture on max_quality test states.

    prob: (N,4) predicted TS-agreement probs (small,medium,tm,large)
    X_meta: dict with d_coll (N,10), feasible (N,10), ref_node, ref_action,
            agree (N,4), actions (N,5), policy (N,).
    """
    d = X_meta["d_coll"]; feas = X_meta["feasible"].astype(bool)
    ref = X_meta["ref_node"].astype(int); ref_act = X_meta["ref_action"]
    acts = X_meta["actions"]; pol = X_meta["policy"]
    mq = pol == 0
    types = np.arange(10) % 5
    out = {}
    for tau in taus:
        trusted_type = np.ones((len(prob), 5), bool)
        for k, t in enumerate((0, 1, 3, 4)):
            trusted_type[:, t] = prob[:, k] >= tau
        swaps = errors = 0
        oracle_s = pred_s = 0.0
        cover_n = cover_hit = 0
        for i in np.where(mq)[0]:
            if not feas[i].any():
                continue
            ref_d = float(d[i, ref[i]])
            # oracle: feasible nodes whose actual action == TS action
            same = np.zeros(10, bool)
            for j in range(10):
                same[j] = acts[i, types[j]] == acts[i, 2]
            c_or = np.where(feas[i] & same)[0]
            if len(c_or) == 0:
                continue
            or_saving = ref_d - float(d[i, c_or].min())
            if or_saving <= 1e-9:
                continue
            oracle_s += or_saving
            cover_n += 1
            cand = np.where(feas[i] & trusted_type[i][types])[0]
            if len(cand) == 0:
                p_saving = 0.0
            else:
                pnode = cand[np.argmin(d[i, cand])]
                p_saving = ref_d - float(d[i, pnode])
                if types[pnode] != 2:
                    swaps += 1
                    if acts[i, types[pnode]] != acts[i, 2]:
                        errors += 1
            if p_saving > 1e-9:
                pred_s += min(p_saving, or_saving)
                cover_hit += 1
        out[str(tau)] = {
            "n_opportunity_states": cover_n,
            "swaps": swaps, "errors": errors,
            "error_swap_rate": errors / max(swaps, 1),
            "oracle_saving_ms": oracle_s,
            "pred_saving_ms": pred_s,
            "capture_ratio": pred_s / max(oracle_s, 1e-9),
            "opportunity_coverage": cover_hit / max(cover_n, 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["action", "agreement"])
    ap.add_argument("--mode", required=True, choices=["S", "M"])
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
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "6")))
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
    if len(Xva) == 0:            # small-dataset robustness
        nv = min(1024, len(Xtr))
        Xva = Xtr[:nv]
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
                   "n_test": len(Xte)})
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")

    if args.task == "action":
        model = ActionNet(d_in, args.hidden).to(args.device)
        cw = [class_weights(ytr["actions"][:, k]).to(args.device)
              for k in range(5)]
        ytr_t = torch.as_tensor(ytr["actions"], device=args.device)
    else:
        model = AgreeNet(d_in, args.hidden, args.disagree_head).to(args.device)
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
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = -1.0; best_ep = -1; patience = 0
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
            xb = torch.as_tensor(Xtr[idx], device=args.device)
            if args.task == "action":
                logits = model(xb)
                yb = ytr_t[idx]
                loss = sum(F.cross_entropy(logits[:, k], yb[:, k], weight=cw[k])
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
                   "seconds": round(time.time() - t0, 1), "lr": sched.get_last_lr()[0]}
        else:
            pv, dv = predict_agreement(model, Xva, args.device)
            am = agreement_metrics(pv, yva["agree"])
            metric = am["mean_macro_f1"]
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                   "val_agreement": am, "metric": metric,
                   "seconds": round(time.time() - t0, 1), "lr": sched.get_last_lr()[0]}
            if dv is not None:
                row["val_disagreement"] = jd.binary_metrics(yva["disagree"], dv, 0.5)
        with hist_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        # checkpoints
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
        print(f"epoch {epoch} loss={row['train_loss']:.4f} metric={metric:.4f} "
              f"best={best:.4f}@{best_ep} pat={patience}", flush=True)
        if patience >= args.patience:
            break
    torch.save({"model": model.state_dict(), "epoch": epoch,
                "metric": metric, "config": config}, out / "final.pt")
    # ---- test with best ----
    ck = torch.load(out / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    taus = [0.5, 0.9, 0.95, 0.99]
    if args.task == "action":
        ta, pred = evaluate_action(model, Xte, yte["actions"], args.device)
        # derived agreement probability sum_u P_j(u) P_ts(u)
        probs = []
        with torch.no_grad():
            for lo in range(0, len(Xte), 8192):
                xb = torch.as_tensor(Xte[lo:lo + 8192], device=args.device)
                probs.append(torch.softmax(model(xb), -1).cpu().numpy())
        P = np.concatenate(probs, 0)   # N,5,4
        agree_prob = np.stack([np.sum(P[:, k] * P[:, 2], axis=1)
                               for k in (0, 1, 3, 4)], axis=1)
        am = agreement_metrics(agree_prob, yte["agree"])
        detail = {"action": ta, "derived_agreement": am,
                  "swap_opportunity": swap_opportunity(agree_prob, taus, meta_te)}
        # action confusion matrices + per-class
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
            detail["disagreement"] = jd.binary_metrics(yte["disagree"], dt, 0.5)
            detail["disagreement"]["auprc"] = jd.auprc(yte["disagree"], dt)
            detail["disagreement"]["auroc"] = jd.auroc(yte["disagree"], dt)
            detail["disagreement"]["miss_rate"] = 1.0 - detail[
                "disagreement"]["recall"]
            # threshold sweep
            detail["disagreement_thresholds"] = {
                str(t): jd.binary_metrics(yte["disagree"], dt, t)
                for t in taus}
        # baselines
        baselines = {}
        for name, p in (("always_agree", np.ones_like(pt)),
                        ("fixed_train_rate", np.tile(
                            ytr["agree"].mean(0), (len(pt), 1))),
                        ("always_no_disagree", np.zeros(len(pt)))):
            if name == "always_no_disagree":
                baselines[name] = jd.binary_metrics(
                    yte["disagree"], p, 0.5)
            else:
                baselines[name] = agreement_metrics(p, yte["agree"])
        detail["baselines"] = baselines
    detail["best_epoch"] = best_ep
    detail["best_val_metric"] = best
    detail["params"] = int(sum(p.numel() for p in model.parameters()))
    (out / "test_metrics.json").write_text(json.dumps(detail, indent=1) + "\n")
    print(json.dumps({"best_epoch": best_ep, "best_val": best,
                      "params": detail["params"]}, indent=1))


if __name__ == "__main__":
    main()
