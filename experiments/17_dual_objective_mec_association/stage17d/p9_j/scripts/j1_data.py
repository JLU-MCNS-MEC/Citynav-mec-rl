#!/usr/bin/env python3
"""P9-J1 data access and metrics helpers (no sklearn dependency)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import os
DATA = Path(os.environ.get("P9J_J1_DATA",
                           "/data/citynav_mec/runs/p9_j/j1_data"))
KEYS = ["small", "medium", "ts", "tm", "large"]
AGREE_KEYS = ["small", "medium", "tm", "large"]
M_FIELDS = [("state129", "state129"), ("cur_pool", "cur_pool"),
            ("target", "target"), ("hist_vis", "hist_vis"),
            ("belief", "belief"), ("match", "match"),
            ("landmarks", "landmarks"), ("uav", "uav"),
            ("hist_pose", "hist_pose"), ("hist_act", "hist_act")]


class J1Data:
    def __init__(self):
        self.manifest = json.loads((DATA / "manifest.json").read_text())
        self.norm = json.loads((DATA / "norm_stats.json").read_text())
        self.idx = {s: np.load(DATA / f"idx_{s}.npy")
                    for s in ("train", "val", "test")}
        self.fields = {}
        for name in ("state129", "cur_pool", "target", "hist_vis", "belief",
                     "match", "landmarks", "uav", "hist_pose", "hist_act",
                     "actions", "agree", "disagree", "d_coll", "feasible",
                     "policy", "task", "step", "ref_node", "ref_action"):
            self.fields[name] = np.load(DATA / f"{name}.npy", mmap_mode="r")
        self.n = len(self.fields["disagree"])

    def norm_field(self, name, arr):
        st = self.norm[name]
        mean = np.asarray(st["mean"], np.float32)
        std = np.asarray(st["std"], np.float32)
        return ((arr.astype(np.float32) - mean) / np.maximum(std, 1e-6))

    def features(self, split, mode="S", idx=None):
        ii = self.idx[split] if idx is None else idx
        if mode == "S":
            return self.norm_field("state129", self.fields["state129"][ii])
        parts = [self.norm_field(n, self.fields[n][ii]) for n, _ in M_FIELDS]
        return np.concatenate(parts, axis=1)

    def labels(self, split, idx=None):
        ii = self.idx[split] if idx is None else idx
        return {
            "actions": np.asarray(self.fields["actions"][ii], np.int64),
            "agree": np.asarray(self.fields["agree"][ii], np.int64),
            "disagree": np.asarray(self.fields["disagree"][ii], np.int64),
        }

    def selected(self, name, split, idx=None):
        ii = self.idx[split] if idx is None else idx
        return np.asarray(self.fields[name][ii])


def confusion_binary(y, p):
    y = y.astype(bool); p = p.astype(bool)
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    return tp, fp, fn, tn


def binary_metrics(y, prob, thr=0.5):
    y = np.asarray(y, np.int64)
    p = (np.asarray(prob) >= thr).astype(np.int64)
    tp, fp, fn, tn = confusion_binary(y, p)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    acc = (tp + tn) / max(len(y), 1)
    return {"acc": float(acc), "precision": float(prec), "recall": float(rec),
            "f1": float(f1), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pos_rate": float(y.mean()), "pred_pos_rate": float(p.mean())}


def macro_f1_binary(y, prob, thr=0.5):
    m = binary_metrics(y, prob, thr)
    tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
    p0 = fn / max(fn + tn, 1); r0 = tn / max(tn + fn, 1)
    f1_0 = 2 * p0 * r0 / max(p0 + r0, 1e-9)
    return float((m["f1"] + f1_0) / 2)


def macro_f1_multiclass(y, pred, k=4):
    f1s = []
    for c in range(k):
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        fn = int(np.sum((y == c) & (pred != c)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    return float(np.mean(f1s)), f1s


def per_class_report(y, pred, k=4):
    out = []
    for c in range(k):
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        fn = int(np.sum((y == c) & (pred != c)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        out.append({"class": c, "precision": float(prec),
                    "recall": float(rec), "f1": float(f1),
                    "support": int(np.sum(y == c))})
    return out


def auroc(y, prob):
    y = np.asarray(y, np.int64); prob = np.asarray(prob, np.float64)
    pos = prob[y == 1]; neg = prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(prob)
    ranks = np.empty(len(prob)); ranks[order] = np.arange(1, len(prob) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(prob, return_inverse=True, return_counts=True)
    sum_ranks = np.zeros(len(counts)); np.add.at(sum_ranks, inv, ranks)
    avg = sum_ranks / counts
    r_pos = avg[inv][y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) /
                 (len(pos) * len(neg)))


def auprc(y, prob):
    y = np.asarray(y, np.int64); prob = np.asarray(prob, np.float64)
    order = np.argsort(-prob)
    y = y[order]; prob = prob[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1e-9)
    rec = tp / max(int(y.sum()), 1)
    # step-wise AP
    ap = 0.0
    prev_r = 0.0
    for i in range(len(y)):
        if y[i]:
            ap += prec[i] * (rec[i] - prev_r)
            prev_r = rec[i]
    return float(ap)


def ece(y, prob, bins=15):
    y = np.asarray(y, np.float64); prob = np.asarray(prob, np.float64)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1
                                  else prob <= edges[i + 1])
        if m.sum():
            total += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(total)
