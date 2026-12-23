#!/usr/bin/env python3
"""Reproducible generation of 4 required K11-A SWGA figures (PNG >=300dpi + PDF)."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; SRC = HERE / "source"; OUT = HERE; DATA = ROOT / "data"
DRL_ORDER = ["DQN", "DDQN", "Dueling DQN", "PPO", "SAC", "TD3", "DDPG"]
FIXED_ORDER = ["Min-Latency", "Max-Quality-SR", "RAGA-SR", "SWGA"]
ALL_ORDER = DRL_ORDER + FIXED_ORDER
COLORS = {
    "DQN": "#1f77b4", "DDQN": "#08306b", "Dueling DQN": "#6baed6",
    "PPO": "#d62728", "SAC": "#ff7f0e", "TD3": "#9467bd", "DDPG": "#2ca02c",
    "Min-Latency": "#9e9e9e", "Max-Quality-SR": "#8b9daf", "RAGA-SR": "#607d8b", "SWGA": "#c2185b",
}
HATCH = {"Min-Latency": "//", "Max-Quality-SR": "\\\\", "RAGA-SR": "xx", "SWGA": "++"}
KEY = {"DQN": "dqn", "DDQN": "ddqn", "Dueling DQN": "dueling_dqn", "PPO": "ppo", "SAC": "sac", "TD3": "td3", "DDPG": "ddpg",
       "Min-Latency": "min_latency", "Max-Quality-SR": "max_quality_sr", "RAGA-SR": "raga_sr", "SWGA": "swga"}


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def fnum(x):
    if x is None or x == "" or x == "None": return None
    try:
        v = float(x); return v if math.isfinite(v) else None
    except Exception: return None


def save(fig, stem, dpi=320):
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def alg_patch(a):
    return Patch(facecolor=COLORS[a], edgecolor="#263238" if a in FIXED_ORDER else COLORS[a],
                 hatch=HATCH.get(a, ""), linewidth=0.8, label=a)


def fig1():
    rows = read_csv(SRC / "fig1_source.csv")
    vals = {(r["algorithm"], r["metric"]): fnum(r["value"]) for r in rows}
    panels = [
        ("avg_original_reward", "(a) Average Original Reward ↑", "{:.4f}"),
        ("sr_pct", "(b) Success Rate (%) ↑", "{:.2f}%"),
        ("success_mean_step_latency_ms", "(c) Successful Mean Step Latency (ms) ↓", "{:.2f}"),
        ("success_cumulative_latency_ms", "(d) Successful Cumulative Latency (ms) ↓", "{:.1f}"),
        ("sle_x100", "(e) SLE × 100 ↑", "{:.4f}"),
        ("lcsr_120_pct", "(f) LCSR@120ms (%) ↑", "{:.2f}%"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(23, 13.2))
    fig.suptitle("Figure 1. K11-A Val-Seen comprehensive performance comparison (N=2498; 7 DRL + 4 fixed heuristics)",
                 fontsize=15, y=0.985)
    # y order top->bottom with gap between DRL and fixed
    ylabels = list(reversed(DRL_ORDER)) + [""] + list(reversed(FIXED_ORDER))
    ypos = list(range(len(ylabels)))
    for pi, (mkey, title, fmt) in enumerate(panels):
        ax = axes[pi // 3, pi % 3]
        allv = [vals.get((a, mkey)) for a in ALL_ORDER if vals.get((a, mkey)) is not None]
        vmax = max(allv) if allv else 1.0
        xmax = vmax * 1.28 if vmax > 0 else 1.0
        for yi, a in zip(ypos, ylabels):
            if not a: continue
            v = vals.get((a, mkey))
            if v is None: continue
            edge = "#263238" if a in FIXED_ORDER else COLORS[a]
            bar = ax.barh([yi], [v], color=COLORS[a], edgecolor=edge, linewidth=0.8, height=0.72)
            if a in HATCH:
                bar[0].set_hatch(HATCH[a])
            ax.text(v + xmax * 0.012, yi, fmt.format(v), va="center", ha="left", fontsize=8.5, color="#212121")
        ax.set_xlim(0, xmax)
        ax.set_yticks(ypos)
        ax.set_yticklabels([a for a in ylabels], fontsize=9.2)
        ax.set_title(title, fontsize=11.2, pad=6)
        ax.set_xlabel("Value", fontsize=8.5)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    handles = [alg_patch(a) for a in ALL_ORDER]
    fig.legend(handles=handles, ncol=11, loc="upper center", bbox_to_anchor=(0.5, 0.952), fontsize=10, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.06, hspace=0.36, wspace=0.22)
    save(fig, "fig1_k11a_comprehensive_comparison")
    return {"figure": 1, "file_stem": "fig1_k11a_comprehensive_comparison"}


def fig2():
    trade = read_csv(SRC / "fig2_vs_boundary_source.csv")
    pts = {name: read_csv(SRC / f"fig2_points_{name}.csv") for name in ("old3", "new4")}
    bnd = {name: read_csv(SRC / f"fig2_boundary_{name}.csv") for name in ("old3", "new4")}
    all_x = []; all_y = []
    for name in ("old3", "new4"):
        for r in pts[name]:
            x = fnum(r["l_succ_ms"]); y = fnum(r["sr_pct"])
            if x is not None and y is not None: all_x.append(x); all_y.append(y)
        for r in bnd[name]:
            x = fnum(r["l_mix_ms"]); y = fnum(r["sr_pct"])
            if x is not None and y is not None: all_x.append(x); all_y.append(y)
    xmin, xmax = min(all_x), max(all_x); ymin, ymax = min(all_y), max(all_y)
    xpad = (xmax - xmin) * 0.09 or 5.0; ypad = (ymax - ymin) * 0.08 or 2.0
    fig, axes = plt.subplots(1, 2, figsize=(19.5, 8.4), sharex=True, sharey=True)
    fig.suptitle("Figure 2. K11-A closed-loop bi-objective trade-off (Successful Mean Step Latency vs Success Rate), with fixed-policy random mixture reference boundaries",
                 fontsize=13.5, y=0.985)
    titles = {"old3": "Left: 7 DRL + original 3 fixed policies + old 3-fixed mixture boundary",
              "new4": "Right: 7 DRL + 4 fixed policies (adds SWGA) + updated 4-fixed mixture boundary"}
    for ax, name in zip(axes, ("old3", "new4")):
        bp = sorted([(fnum(r["l_mix_ms"]), fnum(r["sr_pct"])) for r in bnd[name] if fnum(r["l_mix_ms"]) is not None])
        if bp:
            ax.plot([x for x, _ in bp], [y for _, y in bp], color="#212121", linestyle="--", linewidth=1.7,
                    label=("Old fixed-policy mixture boundary" if name == "old3" else "Updated fixed-policy mixture boundary"), zorder=2)
        for r in pts[name]:
            alg = r["algorithm"]; x = fnum(r["l_succ_ms"]); y = fnum(r["sr_pct"])
            if x is None or y is None: continue
            is_f = alg in FIXED_ORDER
            marker = "s" if is_f else "o"
            size = 145 if alg == "SWGA" else 95
            edge = "black" if alg == "SWGA" else ("#263238" if is_f else COLORS[alg])
            ax.scatter([x], [y], s=size, marker=marker, color=COLORS[alg], edgecolor=edge,
                       linewidth=1.5 if alg == "SWGA" else 0.9, zorder=6)
        # labels with deterministic offsets
        offsets = [(8, 7), (8, -13), (-8, 8), (-8, -13), (10, 18), (10, -24), (-10, 18), (-10, -24),
                   (15, 1), (-15, 1), (0, 12), (0, -16), (16, 10), (-16, -10), (4, 16), (4, -20)]
        for i, r in enumerate(sorted(pts[name], key=lambda z: (fnum(z["sr_pct"]), fnum(z["l_succ_ms"])))):
            alg = r["algorithm"]; x = fnum(r["l_succ_ms"]); y = fnum(r["sr_pct"])
            if x is None or y is None: continue
            dx, dy = offsets[i % len(offsets)]
            ax.annotate(alg, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.7,
                        fontweight=("bold" if alg == "SWGA" else "normal"), color="#111111",
                        ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78), zorder=9)
        ax.set_xlim(xmin - xpad, xmax + xpad); ax.set_ylim(ymin - ypad, ymax + ypad)
        ax.set_xlabel("Successful Mean Step Latency (ms) ↓", fontsize=10.5)
        ax.set_ylabel("Success Rate (%) ↑", fontsize=10.5)
        ax.set_title(titles[name], fontsize=11)
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.55); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    # shared legend
    alg_handles = [Line2D([0], [0], marker="s" if a in FIXED_ORDER else "o", color="none", markerfacecolor=COLORS[a],
                          markeredgecolor="black" if a == "SWGA" else ("#263238" if a in FIXED_ORDER else COLORS[a]),
                          markersize=9, label=a) for a in ALL_ORDER]
    fig.legend(handles=alg_handles + [Line2D([0], [0], color="#212121", linestyle="--", linewidth=1.5, label="Fixed-policy random mixture reference boundary")],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.055), fontsize=8.9, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.17, wspace=0.08)
    save(fig, "fig2_k11a_biobjective_boundary")
    return {"figure": 2, "file_stem": "fig2_k11a_biobjective_boundary"}


def fig3():
    rows = read_csv(SRC / "fig3_sle_ranking_source.csv")
    rows = sorted(rows, key=lambda r: int(r["rank"]))
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    ys = list(range(len(rows)))[::-1]
    vmax = max(fnum(r["sle_x100"]) or 0 for r in rows) * 1.32
    for y, r in zip(ys, rows):
        alg = r["algorithm"]; v = fnum(r["sle_x100"])
        edge = "#263238" if alg in FIXED_ORDER else COLORS[alg]
        bar = ax.barh([y], [v], color=COLORS[alg], edgecolor=edge, linewidth=0.8, height=0.72)
        if alg in HATCH: bar[0].set_hatch(HATCH[alg])
        ax.text(v + vmax * 0.01, y, f"{v:.4f}", va="center", ha="left", fontsize=9.2, color="#212121")
    ax.set_yticks(ys); ax.set_yticklabels([f"{int(r['rank'])}. {r['algorithm']}" for r in rows], fontsize=10.5)
    ax.set_xlim(0, vmax); ax.set_xlabel("SLE × 100 ↑", fontsize=11)
    ax.set_title("Figure 3. K11-A Val-Seen SLE ranking (all 11 strategies; higher is better)", fontsize=13)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    handles = [alg_patch(a) for a in ALL_ORDER]
    fig.subplots_adjust(left=0.115, right=0.975, top=0.925, bottom=0.17)
    ax.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5,
              frameon=False, title="DRL (solid) / Fixed (hatched)")
    save(fig, "fig3_k11a_sle_ranking")
    return {"figure": 3, "file_stem": "fig3_k11a_sle_ranking"}


def fig4():
    exp_rows = read_csv(SRC / "fig4_expert_shares_source.csv")
    mec_rows = read_csv(SRC / "fig4_mec_shares_source.csv")
    policy_order = ["Min-Latency", "Max-Quality-SR", "RAGA-SR", "SWGA", "PPO", "DQN", "Dueling DQN"]
    experts = ["small", "medium", "ts", "tm", "large"]
    exp_colors = {"small": "#4e79a7", "medium": "#f28e2b", "ts": "#e15759", "tm": "#76b7b2", "large": "#59a14f"}
    node_colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.4))
    fig.suptitle("Figure 4. Fixed-policy / selected-DRL decision behavior comparison (K11-A Val-Seen, service-step selection shares)",
                 fontsize=13.5, y=0.985)
    # left expert stacked horizontal bars
    ax = axes[0]
    ys = list(range(len(policy_order)))[::-1]
    exp_by = {(r["algorithm"], r["expert_type"]): fnum(r["share_pct"]) for r in exp_rows}
    left = np.zeros(len(policy_order))
    for k in experts:
        vals = np.array([exp_by.get((a, k), 0.0) or 0.0 for a in policy_order])
        bars = ax.barh(ys, vals, left=left, color=exp_colors[k], edgecolor="white", linewidth=0.8, height=0.72, label=k)
        for y, v, l0 in zip(ys, vals, left):
            if v <= 0: continue
            if v >= 4.5:
                ax.text(l0 + v / 2, y, f"{v:.2f}%", va="center", ha="center", fontsize=6.9, color="white", fontweight="bold")
            else:
                if l0 < 2.0:
                    tx, ha_ = l0 + 0.15, "left"
                elif l0 + v > 98.0:
                    tx, ha_ = l0 + v - 0.15, "right"
                else:
                    tx, ha_ = l0 + v / 2, "center"
                ax.text(tx, y + 0.40, f"{v:.2f}%", va="bottom", ha=ha_, fontsize=5.8, color="#111111", clip_on=False)
        left += vals
    ax.set_yticks(ys); ax.set_yticklabels(policy_order, fontsize=10)
    ax.set_ylim(-0.65, len(policy_order) - 0.30)
    ax.set_xlim(0, 100); ax.set_xlabel("Expert selection share (%)", fontsize=10.5)
    ax.set_title("(a) Expert selection shares (5 frozen experts; labels in %)", fontsize=11.5)
    ax.legend(title="Expert", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5, frameon=False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    # right MEC stacked horizontal bars: include all 7 policies; unavailable rows explicitly marked
    ax = axes[1]
    avail = [a for a in policy_order if any(str(r["available"]).lower() == "true" for r in mec_rows if r["algorithm"] == a)]
    unavailable = [a for a in policy_order if a not in avail]
    ys2 = list(range(len(policy_order)))[::-1]
    mec_by = {(r["algorithm"], int(r["mec_node"])): (str(r["available"]).lower() == "true", fnum(r["share_pct"])) for r in mec_rows}
    for y, a in zip(ys2, policy_order):
        if a in unavailable:
            ax.text(50, y, "UNAVAILABLE - historical journal lacks per-node MEC counts (not fabricated; see expert shares)", 
                    va="center", ha="center", fontsize=7.4, color="#444444",
                    bbox=dict(boxstyle="round,pad=0.30", fc="#f2f2f2", ec="#999999", lw=0.6, linestyle="--"))
            continue
        l0 = 0.0
        for i in range(10):
            v = mec_by.get((a, i), (False, 0.0))[1] or 0.0
            if v <= 0: continue
            bar = ax.barh([y], [v], left=[l0], color=node_colors[i], edgecolor="white", linewidth=0.7, height=0.72)
            if v >= 4.5:
                ax.text(l0 + v / 2, y, f"{v:.2f}", va="center", ha="center", fontsize=6.4, color="black")
            else:
                if l0 < 2.0:
                    tx, ha_ = l0 + 0.15, "left"
                elif l0 + v > 98.0:
                    tx, ha_ = l0 + v - 0.15, "right"
                else:
                    tx, ha_ = l0 + v / 2, "center"
                ax.text(tx, y + 0.40, f"{v:.2f}", va="bottom", ha=ha_, fontsize=5.6, color="#111111", clip_on=False)
            l0 += v
    ax.set_yticks(ys2); ax.set_yticklabels(policy_order, fontsize=10)
    ax.set_ylim(-0.65, len(policy_order) - 0.30)
    ax.set_xlim(0, 100); ax.set_xlabel("MEC node selection share (%)", fontsize=10.5)
    ax.set_title("(b) MEC node selection shares (10 nodes; unavailable historical fixed rows shown explicitly)", fontsize=11.5)
    node_handles = [Patch(facecolor=node_colors[i], edgecolor="white", label=f"MEC{i}") for i in range(10)]
    ax.legend(handles=node_handles, title="MEC node", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.8, frameon=False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.22, wspace=0.22)
    save(fig, "fig4_k11a_decision_behavior")
    return {"figure": 4, "file_stem": "fig4_k11a_decision_behavior"}

def main():
    manifest = []
    for fn in (fig1, fig2, fig3, fig4):
        info = fn(); stem = info["file_stem"]
        png = OUT / f"{stem}.png"; pdf = OUT / f"{stem}.pdf"
        info.update({"png": str(png.relative_to(ROOT)), "pdf": str(pdf.relative_to(ROOT)),
                     "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size,
                     "png_sha256": __import__("hashlib").sha256(png.read_bytes()).hexdigest(),
                     "pdf_sha256": __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()})
        manifest.append(info)
    (OUT / "plots_manifest.json").write_text(json.dumps({
        "schema": "K11A_SWGA_plots_manifest_v1",
        "generated_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dpi": 320, "figures": manifest}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": True, "figures": [m["file_stem"] for m in manifest]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
