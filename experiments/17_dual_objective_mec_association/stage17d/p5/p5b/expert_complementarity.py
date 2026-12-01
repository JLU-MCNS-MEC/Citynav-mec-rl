#!/usr/bin/env python3
"""P5-B: state-level complementarity of the five frozen P4 navigation experts.

Loads the same teacher states, runs each expert once on exactly the same
input, and reports single-step prediction accuracy / macro-F1, pairwise
agreement, complementary-correct rates and Oracle accuracy.

This is an offline diagnostic only: true action labels are never used as an
online association input.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

P5B = Path(__file__).resolve().parent
P5 = P5B.parent
REPO = P5B.parents[4]
EXP14 = REPO / "experiments/14_mec_expert_retraining"
SCRIPTS11 = REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts"
SRC17 = REPO / "experiments/17_dual_objective_mec_association/src"
P16 = REPO / "experiments/16_cumulative_e2e_association/p1"
for p in (SCRIPTS11, SRC17, P16, EXP14):
    sys.path.insert(0, str(p))

from dataset11b import ChunkedMemmapDataset, DATA  # noqa: E402
from train_11b import collate11, to_model_batch11  # noqa: E402
from pool17 import load_pool  # noqa: E402

KEYS = ["small", "medium", "ts", "tm", "large"]
CLASSES = ["Stop", "Forward", "TurnLeft", "TurnRight"]
NORM_KEYS = {"ts", "tm", "large"}
COLORS = {"small": "#257de0", "medium": "#f47230", "ts": "#00b894",
          "tm": "#f2a600", "large": "#ee7fac"}
GFLOP = {"small": 0.004473344, "medium": 14.978528, "ts": 39.671126,
         "tm": 100.025418, "large": 199.723981}


def load_norm() -> dict:
    path = EXP14 / "stability_revision/normalization_statistics.json"
    std = json.loads(path.read_text())["standardized"]
    return {k: (np.asarray(std[k]["mean"], np.float32),
                np.asarray(std[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def normalize_np(batch: dict, norm: dict) -> dict:
    out = dict(batch)
    for key, (mean, std) in norm.items():
        if key in out:
            out[key] = ((out[key] - mean) / std).astype(np.float32)
    return out


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    f1s = []
    for c in range(4):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        f1s.append(f1)
    return float(np.mean(f1s))


def per_class(y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    for c, name in enumerate(CLASSES):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        out[name] = {
            "support": int(np.sum(y == c)),
            "accuracy": float(tp / max(np.sum(y == c), 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        }
    return out


def build_indices(split: str, limit: int, seed: int):
    rng = np.random.default_rng(seed)
    if split == "val_seen":
        n = int(np.load(DATA / "val_seen_memmap/labels.npy", mmap_mode="r").shape[0])
        idx = np.arange(n)
    elif split == "train_dev":
        ep = json.loads((DATA / "train_seen_memmap/ep_ranges.json").read_text())
        ep = {int(k): (int(v[0]), int(v[1])) for k, v in ep.items()}
        dev = json.loads((EXP14 / "dev_split/seed42_dev0.020.json").read_text())
        eps = [int(x) for x in dev["dev_episodes"]]
        idx = np.concatenate([np.arange(ep[k][0], ep[k][1], dtype=np.int64)
                              for k in eps])
    elif split == "train_seen":
        n = int(json.loads((DATA / "train_seen_memmap/meta.json").read_text())["n_states"])
        idx = np.arange(n)
    else:
        raise ValueError(split)
    if limit and len(idx) > limit:
        idx = np.sort(rng.choice(idx, size=limit, replace=False))
    return idx


@torch.no_grad()
def run(split: str, limit: int, batch_size: int, device: str, out: Path, seed: int):
    out.mkdir(parents=True, exist_ok=True)
    idx = build_indices(split, limit, seed)
    ds_split = "train_seen" if split == "train_dev" else split
    ds = ChunkedMemmapDataset(ds_split, idx, blank_mask=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, collate_fn=collate11,
                        persistent_workers=False)
    pool = load_pool("p4", device)
    models = pool.models
    norm = load_norm()

    labels_all, meta = [], {"match": [], "hist_len": [], "states": []}
    preds = {k: [] for k in KEYS}
    for bi, batch in enumerate(loader):
        labels = np.asarray(batch["label"], np.int64)
        raw = to_model_batch11(batch, None, device)
        nrm = to_model_batch11(normalize_np(batch, norm), None, device)
        for key in KEYS:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = models[key]((raw if key not in NORM_KEYS else nrm))
            preds[key].append(logits.argmax(-1).cpu().numpy())
        labels_all.append(labels)
        meta["match"].append(np.asarray(batch["match"], np.float32))
        meta["hist_len"].append(np.asarray(batch["history_mask"], np.float32).sum(1))
        meta["states"].append(np.asarray(batch["states"], np.float32))
        if bi % 20 == 0:
            print(f"  batch {bi} states={sum(len(x) for x in labels_all)}", flush=True)

    y = np.concatenate(labels_all)
    P = {k: np.concatenate(v) for k, v in preds.items()}
    match = np.concatenate(meta["match"])
    hist_len = np.concatenate(meta["hist_len"])
    states = np.concatenate(meta["states"])
    C = np.stack([P[k] == y for k in KEYS])          # (5,N)
    correct = {k: (P[k] == y) for k in KEYS}

    metrics = {
        "split": split, "n": int(len(y)), "seed": seed,
        "class_names": CLASSES, "gflops": GFLOP,
        "experts": {},
        "pairwise": {},
        "oracle": {},
    }
    for k in KEYS:
        metrics["experts"][k] = {
            "accuracy": float(np.mean(correct[k])),
            "macro_f1": macro_f1(y, P[k]),
            "per_class": per_class(y, P[k]),
        }
    # pairwise
    for i, a in enumerate(KEYS):
        for b in KEYS[i + 1:]:
            ca, cb = correct[a], correct[b]
            metrics["pairwise"][f"{a}|{b}"] = {
                "agreement": float(np.mean(P[a] == P[b])),
                "both_correct": float(np.mean(ca & cb)),
                "both_wrong": float(np.mean(~ca & ~cb)),
                "complementary_correct": float(np.mean(ca ^ cb)),
                "a_correct_b_wrong": int(np.sum(ca & ~cb)),
                "b_correct_a_wrong": int(np.sum(cb & ~ca)),
            }
    # oracle / uniqueness / best single
    any_c = C.any(axis=0)
    metrics["oracle"] = {
        "oracle_accuracy": float(np.mean(any_c)),
        "best_single": max(metrics["experts"][k]["accuracy"] for k in KEYS),
        "gap_best_single_to_oracle": float(
            np.mean(any_c) - max(metrics["experts"][k]["accuracy"] for k in KEYS)),
        "unique_correct": {
            k: {"count": int(np.sum(correct[k] & (C.sum(0) == 1))),
                "rate": float(np.mean(correct[k] & (C.sum(0) == 1)))}
            for k in KEYS},
    }
    # low-complexity correct / high-complexity wrong
    low = ["small", "medium"]
    high = ["ts", "tm", "large"]
    comp = {}
    for lo in low:
        for hi in high:
            comp[f"{lo}_correct_{hi}_wrong"] = {
                "count": int(np.sum(correct[lo] & ~correct[hi])),
                "rate": float(np.mean(correct[lo] & ~correct[hi])),
            }
    metrics["low_vs_high"] = comp

    # stratified accuracy
    dist = np.hypot(match[:, 0], match[:, 1])
    bearing = np.arctan2(match[:, 1], match[:, 0])
    stage = np.clip(hist_len.astype(int), 0, 16)
    bins = {
        "stage": (stage, [0, 1, 5, 10, 17]),
        "distance_m": (dist, [0, 20, 50, 100, 200, np.inf]),
        "action": (y, [0, 1, 2, 3, 4]),
        "bearing": (bearing, [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]),
    }
    strat = {}
    for name, (vals, edges) in bins.items():
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (vals >= lo) & (vals < hi)
            if not m.any():
                continue
            row = {"bin": f"[{lo:g},{hi:g})" if np.isfinite(hi) else f"[{lo:g},inf)",
                   "n": int(m.sum())}
            for k in KEYS:
                row[k] = float(np.mean(correct[k][m]))
            rows.append(row)
        strat[name] = rows
    metrics["stratified"] = strat

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out / "predictions.npz", labels=y,
                        **{f"pred_{k}": P[k] for k in KEYS},
                        match=match, hist_len=hist_len, states=states)
    with (out / "predictions.csv").open("w") as fh:
        fh.write("index,label," + ",".join(f"pred_{k}" for k in KEYS) +
                 ",match_dx,match_dy,hist_len,x,y,yaw\n")
        for i in range(len(y)):
            fh.write(f"{i},{int(y[i])}," +
                     ",".join(str(int(P[k][i])) for k in KEYS) +
                     f",{match[i,0]:.4f},{match[i,1]:.4f},{hist_len[i]:.1f},"
                     f"{states[i,0]:.3f},{states[i,1]:.3f},{states[i,2]:.4f}\n")

    # ---------------- plots ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc"})
    # 1) accuracy / macro-F1
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(KEYS)); w = 0.38
    acc = [metrics["experts"][k]["accuracy"] for k in KEYS]
    f1 = [metrics["experts"][k]["macro_f1"] for k in KEYS]
    b1 = ax.bar(x - w / 2, acc, w, color=[COLORS[k] for k in KEYS],
                label="Accuracy")
    b2 = ax.bar(x + w / 2, f1, w, color=[COLORS[k] for k in KEYS],
                alpha=0.55, hatch="//", label="Macro-F1")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.3f}",
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(KEYS)
    ax.set_ylim(0, 0.9); ax.set_ylabel("score")
    ax.set_title(f"Single-step expert accuracy / macro-F1 ({split}, n={len(y)})",
                 loc="left", fontsize=11, fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "expert_accuracy_f1.png", dpi=200)
    plt.close(fig)

    # 2) agreement and complementary heatmaps
    def heat(matrix, title, fname, fmt):
        fig, ax = plt.subplots(figsize=(4.6, 3.9))
        im = ax.imshow(matrix, cmap="Blues", vmin=np.nanmin(matrix),
                       vmax=np.nanmax(matrix))
        ax.set_xticks(range(len(KEYS))); ax.set_xticklabels(KEYS)
        ax.set_yticks(range(len(KEYS))); ax.set_yticklabels(KEYS)
        for i in range(len(KEYS)):
            for j in range(len(KEYS)):
                v = matrix[i, j]
                if np.isfinite(v):
                    ax.text(j, i, fmt(v), ha="center", va="center",
                            fontsize=7.5,
                            color="white" if v > (np.nanmax(matrix) + np.nanmin(matrix)) / 2 else "#222222")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig(out / fname, dpi=200)
        plt.close(fig)

    agr = np.full((5, 5), np.nan)
    compm = np.full((5, 5), np.nan)
    for i, a in enumerate(KEYS):
        for j, b in enumerate(KEYS):
            if i == j:
                continue
            key = f"{a}|{b}" if f"{a}|{b}" in metrics["pairwise"] else f"{b}|{a}"
            row = metrics["pairwise"][key]
            agr[i, j] = row["agreement"]
            compm[i, j] = row["complementary_correct"]
    heat(agr, "Pairwise prediction agreement", "pairwise_agreement.png",
         lambda v: f"{v:.2f}")
    heat(compm, "Complementary correctness\n(exactly one correct)",
         "pairwise_complementary.png", lambda v: f"{v:.2f}")

    # 3) stratified accuracy (stage / distance / action)
    for name in ("stage", "distance_m", "action", "bearing"):
        rows = metrics["stratified"][name]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(9, 3.4))
        x = np.arange(len(rows)); w = 0.15
        for i, k in enumerate(KEYS):
            vals = [r[k] for r in rows]
            ax.bar(x + (i - 2) * w, vals, w, color=COLORS[k], label=k)
        ax.set_xticks(x)
        if name == "action":
            labels = [f"{CLASSES[i]}\nn={r['n']}" for i, r in enumerate(rows)]
        else:
            labels = [f"{r['bin']}\nn={r['n']}" for r in rows]
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, 1.0); ax.set_ylabel("accuracy")
        ax.set_title(f"Accuracy by {name}", loc="left", fontsize=10.5,
                     fontweight="semibold")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=5, fontsize=7.5)
        fig.tight_layout(); fig.savefig(out / f"accuracy_by_{name}.png", dpi=200)
        plt.close(fig)

    # 4) best single vs oracle
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    labels = ["Best single", "Oracle"]
    vals = [metrics["oracle"]["best_single"],
            metrics["oracle"]["oracle_accuracy"]]
    bars = ax.bar(labels, vals, color=["#257de0", "#ee7fac"], width=0.5)
    for r in bars:
        ax.annotate(f"{r.get_height():.3f}",
                    (r.get_x() + r.get_width() / 2, r.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.0); ax.set_ylabel("accuracy")
    ax.set_title("Best single expert vs Oracle", loc="left", fontsize=10.5,
                 fontweight="semibold")
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "best_single_vs_oracle.png", dpi=200)
    plt.close(fig)

    print(json.dumps({"n": int(len(y)),
                      "oracle": metrics["oracle"],
                      "experts": {k: metrics["experts"][k]["accuracy"] for k in KEYS}},
                     indent=1))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val_seen", "train_dev", "train_seen"],
                    default="val_seen")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = Path(args.out) if args.out else P5B / f"results_{args.split}"
    run(args.split, args.limit, args.batch, args.device, out, args.seed)


if __name__ == "__main__":
    main()
