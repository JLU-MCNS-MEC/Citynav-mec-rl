#!/usr/bin/env python3
"""Summarize H3 fixed-policy screening (M0/M1/M2 x 3 policies, 300 tasks).

Writes h3_deployment/fixed_screen/summary.json|csv and a markdown table, plus
a grouped bar plot comparing SR / g_eval / cumulative E2E per deployment.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
P9H = HERE.parent
SRC = Path("/data/citynav_mec/runs/p9h_h3_screen")
OUT = P9H / "h3_deployment/fixed_screen"
PLOTS = P9H / "plots"
POLICIES = ("min_latency", "max_quality", "weighted05")
DEPLOYS = ("M0", "M1", "M2")
KEYS = ("sr", "g_eval", "d_sum_ms", "d_sum_success_ms", "d_per_success_ms",
        "latency_regret_mean", "mean_step_latency_ms")


def load(dep, pol):
    p = SRC / dep / pol / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []
    for pol in POLICIES:
        for dep in DEPLOYS:
            s = load(dep, pol)
            if s is None:
                missing.append(f"{dep}/{pol}")
                continue
            rows.append({"policy": pol, "deployment": dep,
                         **{k: s.get(k) for k in KEYS},
                         "n": s.get("n")})
    if missing:
        print("pending:", ", ".join(missing))
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)

    # markdown
    lines = ["| 策略 | 部署 | SR | g_eval | 累积 E2E (ms) | 成功均时延 (ms) | Regret (ms) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['policy']} | {r['deployment']} | {100*r['sr']:.1f}% | "
            f"{r['g_eval']:.4f} | {r['d_sum_ms']:.0f} | "
            f"{r['d_sum_success_ms']:.0f} | {r['latency_regret_mean']:.1f} |")
    table = "\n".join(lines)
    (OUT / "summary.md").write_text(table + "\n")
    print(table)

    # deltas vs M0
    dlines = ["| 策略 | 部署 | ΔSR (pp) | Δg_eval | ΔE2E (ms) |",
              "|---|---|---:|---:|---:|"]
    by = {(r["policy"], r["deployment"]): r for r in rows}
    for pol in POLICIES:
        m0 = by.get((pol, "M0"))
        if not m0:
            continue
        for dep in ("M1", "M2"):
            r = by.get((pol, dep))
            if not r:
                continue
            dlines.append(
                f"| {pol} | {dep} | {100*(r['sr']-m0['sr']):+.1f} | "
                f"{r['g_eval']-m0['g_eval']:+.4f} | "
                f"{r['d_sum_ms']-m0['d_sum_ms']:+.0f} |")
    delta_md = "\n".join(dlines)
    (OUT / "deltas.md").write_text(delta_md + "\n")
    print(delta_md)

    # plot: 3 metrics x 3 policies, bars per deployment
    if rows:
        fig, axes = plt.subplots(3, 3, figsize=(13, 9))
        metrics = [("sr", 100.0, "SR (%)"), ("g_eval", 1.0, "g_eval"),
                   ("d_sum_ms", 1.0, "Cumulative E2E (ms)")]
        colors = {"M0": "#4C72B0", "M1": "#55A868", "M2": "#C44E52"}
        for i, pol in enumerate(POLICIES):
            for j, (key, scale, label) in enumerate(metrics):
                ax = axes[j][i]
                vals, labs = [], []
                for dep in DEPLOYS:
                    r = by.get((pol, dep))
                    if r:
                        vals.append(r[key] * scale)
                        labs.append(dep)
                ax.bar(labs, vals, color=[colors[l] for l in labs])
                ax.set_title(f"{pol} — {label}", fontsize=10)
                ax.grid(axis="y", alpha=0.3)
        fig.suptitle("H3 fixed-policy screening (300 training tasks)")
        fig.tight_layout()
        PLOTS.mkdir(parents=True, exist_ok=True)
        fig.savefig(PLOTS / "h3_fixed_screen.png", dpi=140)
        print("wrote", PLOTS / "h3_fixed_screen.png")

        # SR-E2E scatter, non-dominated markers
        fig, ax = plt.subplots(figsize=(8, 5.5))
        style = {"M0": ("o", 120, "#4C72B0"), "M1": ("s", 100, "#55A868"),
                 "M2": ("^", 110, "#C44E52")}
        pts = [(r["sr"], r["d_sum_ms"], f"{r['policy']}-{r['deployment']}", r)
               for r in rows]
        for sr, e2e, lab, r in pts:
            mk, sz, col = style[r["deployment"]]
            ax.scatter(100 * sr, e2e, marker=mk, s=sz, color=col,
                       edgecolor="k", linewidth=0.6, zorder=3)
            ax.annotate(lab, (100 * sr, e2e), textcoords="offset points",
                        xytext=(5, 5), fontsize=7.5)
        for sr, e2e, lab, r in pts:
            dominated = any((100 * o[0] >= 100 * sr and o[1] <= e2e
                             and (100 * o[0] > 100 * sr or o[1] < e2e))
                            for o in pts if o[2] != lab)
            if not dominated:
                ax.scatter(100 * sr, e2e, marker="o", s=260, facecolors="none",
                           edgecolors="#222", linewidth=1.2, zorder=2)
        ax.set_xlabel("SR (%)")
        ax.set_ylabel("Cumulative E2E (ms)")
        ax.grid(alpha=0.3)
        ax.set_title("H3 fixed policies: SR vs cumulative E2E\n"
                     "(circled = non-dominated; higher SR, lower E2E is better)")
        fig.tight_layout()
        fig.savefig(PLOTS / "h3_fixed_pareto.png", dpi=140)
        print("wrote", PLOTS / "h3_fixed_pareto.png")


if __name__ == "__main__":
    main()
