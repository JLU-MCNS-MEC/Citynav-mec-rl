#!/usr/bin/env python3
"""Generate Fig6 (Val-Seen bars) and Fig7 (SR-latency Pareto) from current closed-loop metrics."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

DPI = int(pc.CONFIG["figures"]["dpi"])
COL = dict(pc.CONFIG["figures"]["colors"])
LAB = {"original_ppo": "Original PPO", "ppo_e": "PPO-E", "ppo_lr5_decay": "PPO-LR5-Decay", "ppo_lr5_fixed": "PPO-LR5-Fixed",
       "A": "PPO-A", "B": "PPO-B", "C": "PPO-C", "orig_ppo": "Original PPO",
       "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}
COL.update({"A": COL["ppo_a"], "B": COL["ppo_b"], "C": COL["ppo_c"], "orig_ppo": COL["original_ppo"]})


def rcsv(p):
    if not Path(p).exists(): return []
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def fl(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"): return None
        v = float(x); return v if math.isfinite(v) else None
    except Exception: return None


def save(fig, base):
    png = pc.PLOTS / f"{base}.png"; pdf = pc.PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size, "dpi": DPI}


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.grid": True, "grid.color": "#D9D9D9",
                         "lines.linewidth": 1.6, "lines.linestyle": "-", "legend.frameon": True})
    closed = rcsv(pc.DATA / "val_seen_all_metrics.csv")
    if not closed:
        print(json.dumps({"skipped": "no val_seen_all_metrics.csv"})); return
    order = ["orig_ppo", "A", "B", "C", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed", "min_latency", "max_quality_sr", "raga_sr"]
    order = [k for k in order if any(r["strategy_key"] == k for r in closed)]
    cmap = {r["strategy_key"]: r for r in closed}
    def lab(k): return LAB.get(k, cmap.get(k, {}).get("strategy_label", k))
    metrics6 = [("avg_reward", "Average Reward", ".4f"), ("sr_pct", "SR (%)", ".2f"),
                ("success_avg_single_step_latency_ms", "Success Mean Step Latency (ms)", ".2f"),
                ("success_avg_cumulative_latency_ms", "Success Cumulative Latency (ms)", ".2f"),
                ("sle", "SLE", ".4f")]
    fig, axs = plt.subplots(1, 5, figsize=(31.0, 7.2))
    src6 = []
    for ai, (metric, title, fmt) in enumerate(metrics6):
        ax = axs[ai]
        vals = [fl(cmap[k].get(metric)) for k in order]
        xs = np.arange(len(order)); colors = [COL.get(k, "#777777") for k in order]
        bars = ax.bar(xs, vals, color=colors, edgecolor="white", linewidth=0.6)
        for i, k in enumerate(order):
            hl = k in ("orig_ppo", "ppo_e", "raga_sr")
            if hl:
                bars[i].set_edgecolor("#000000"); bars[i].set_linewidth(2.2)
            v = vals[i]
            if v is not None:
                ax.text(xs[i], v, format(v, fmt), ha="center", va="bottom", fontsize=7.6, rotation=90)
                src6.append({"metric": metric, "metric_label": title, "strategy_key": k, "strategy_label": lab(k),
                             "value": v, "highlighted": hl})
        ax.set_xticks(xs); ax.set_xticklabels([lab(k) for k in order], rotation=35, ha="right", fontsize=8.2)
        for tick, k in zip(ax.get_xticklabels(), order):
            if k in ("orig_ppo", "ppo_e", "raga_sr"): tick.set_fontweight("bold")
        ax.set_title(title)
        vv = [v for v in vals if v is not None]
        if vv and min(vv) >= 0: ax.set_ylim(0, max(vv) * 1.22 if max(vv) > 0 else 1)
    fig.suptitle("K11-A-PPO-E-LR5: Val-Seen Closed-Loop Results (only real executed algorithms; Original PPO, PPO-E, RAGA-SR highlighted; unexecuted LR5 groups not shown)", y=1.02)
    fig.tight_layout()
    f6 = save(fig, "fig6_val_seen_closed_loop_bars")
    pc.write_csv(pc.SRC / "fig6_source.csv", src6)
    pts = []
    for k in order:
        r = cmap[k]; x = fl(r.get("success_avg_single_step_latency_ms")); y = fl(r.get("sr_pct"))
        if x is not None and y is not None: pts.append({"strategy_key": k, "label": lab(k), "x": x, "y": y})
    for p in pts:
        p["pareto"] = not any((q["y"] >= p["y"] and q["x"] <= p["x"] and (q["y"] > p["y"] or q["x"] < p["x"])) for q in pts if q["strategy_key"] != p["strategy_key"])
    pc.write_csv(pc.SRC / "fig7_source.csv", [{"strategy_key": p["strategy_key"], "strategy_label": p["label"],
                                                "success_avg_single_step_latency_ms": p["x"], "sr_pct": p["y"],
                                                "pareto_non_dominated": p["pareto"]} for p in pts])
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    for p in pts:
        hl = p["strategy_key"] in ("orig_ppo", "ppo_e", "raga_sr")
        ax.scatter([p["x"]], [p["y"]], s=130 if hl else 90, color=COL.get(p["strategy_key"], "#777777"),
                   marker="o" if p["pareto"] else "X", edgecolors="black" if hl else "#333333",
                   linewidths=1.8 if hl else 0.8, zorder=4)
        ax.annotate(p["label"], (p["x"], p["y"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5,
                    fontweight="bold" if hl else "normal", path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])
    front = sorted([p for p in pts if p["pareto"]], key=lambda p: p["x"])
    if len(front) >= 2:
        ax.plot([p["x"] for p in front], [p["y"] for p in front], color="#444444", linestyle="-", linewidth=1.3, alpha=0.8,
                label="Pareto frontier (non-dominated, SR↑ / latency↓)", zorder=2)
    ax.set_xlabel("Success Mean Step Latency (ms)"); ax.set_ylabel("Success Rate (%)")
    ax.set_title("K11-A-PPO-E-LR5: Val-Seen SR vs Success Mean Step Latency (upper-left better; Pareto non-dominated marked ○)")
    ax.legend(loc="lower left"); fig.tight_layout()
    f7 = save(fig, "fig7_val_seen_sr_latency_pareto")
    pm = pc.read_json(pc.PLOTS / "plot_manifest.json", {}) or {}
    pm.setdefault("figures", {})["fig6"] = f6; pm["figures"]["fig7"] = f7
    pm.setdefault("time", pc.now_bjt()); pc.write_json_atomic(pc.PLOTS / "plot_manifest.json", pm)
    print(json.dumps({"fig6": f6["png"], "fig7": f7["png"], "strategies": order}, ensure_ascii=False))


if __name__ == "__main__":
    main()
