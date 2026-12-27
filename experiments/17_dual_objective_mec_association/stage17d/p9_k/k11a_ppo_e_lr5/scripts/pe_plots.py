#!/usr/bin/env python3
"""Reproducible Figures 1-7 for K11-A-PPO-E-LR5 (PNG>=300dpi + PDF + source CSV)."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DPI = int(pc.CONFIG["figures"]["dpi"])
COL = dict(pc.CONFIG["figures"]["colors"])
LAB = {"original_ppo": "Original PPO", "ppo_e": "PPO-E", "ppo_lr5_decay": "PPO-LR5-Decay",
       "ppo_lr5_fixed": "PPO-LR5-Fixed", "ppo_a": "PPO-A", "ppo_b": "PPO-B", "ppo_c": "PPO-C",
       "ppo_d1": "PPO-D1", "ppo_d3": "PPO-D3", "ppo_fixedlr_2": "PPO-FixedLR-2", "ppo_fixedlr_3": "PPO-FixedLR-3",
       "A": "PPO-A", "B": "PPO-B", "C": "PPO-C", "orig_ppo": "Original PPO",
       "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}
COL.update({"A": COL["ppo_a"], "B": COL["ppo_b"], "C": COL["ppo_c"], "orig_ppo": COL["original_ppo"]})


def rcsv(p):
    p = Path(p)
    if not p.exists(): return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"): return None
        v = float(x); return v if math.isfinite(v) else None
    except Exception:
        return None


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "legend.fontsize": 8.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "lines.linewidth": 1.7, "lines.linestyle": "-", "legend.frameon": True,
        "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC"})


def save_fig(fig, base):
    png = pc.PLOTS / f"{base}.png"; pdf = pc.PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size, "dpi": DPI}


def load_curves():
    d = {}
    for r in rcsv(pc.DATA / "training_reward_curves_m100_m150_m200.csv"):
        k = r["series_key"]
        d.setdefault(k, []).append({"episode": int(r["episode"]), "reward_m100": fnum(r.get("reward_m100")),
                                    "reward_m150": fnum(r.get("reward_m150")), "reward_m200": fnum(r.get("reward_m200")),
                                    "sr_m100": fnum(r.get("sr_m100_pct")), "sr_m200": fnum(r.get("sr_m200_pct")),
                                    "lat_m100": fnum(r.get("success_latency_m100_ms")), "lat_m200": fnum(r.get("success_latency_m200_ms"))})
    for k in d: d[k].sort(key=lambda x: x["episode"])
    return d


def zoom_range(vals, target=(0.50, 0.75), pad=0.02):
    v = [x for x in vals if x is not None and math.isfinite(float(x))]
    if not v: return target
    lo, hi = min(v), max(v)
    if lo >= target[0] and hi <= target[1]:
        return target
    span = max(hi - lo, 1e-3)
    return round(max(0.0, lo - pad * span), 4), round(hi + pad * span, 4)


def draw_grid(axs, curves, keys, rows, cols, xlim, ycfg, src_rows, fig_label_map=None):
    """rows: [(row_name, suffix)], cols: [(metric_key_suffix, title, ylabel)]"""
    for ri, (row_label, msuf) in enumerate(rows):
        for ci, (col_key, ctitle, ylab) in enumerate(cols):
            ax = axs[ri, ci]
            for k in keys:
                ykey = f"{col_key}_{msuf}"
                pts = [(p["episode"], p[ykey]) for p in curves.get(k, []) if p.get(ykey) is not None]
                if not pts: continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL.get(k, "#333333"),
                        linestyle="-", label=LAB.get(k, k), lw=1.7)
                for ep, val in pts:
                    src_rows.append({"figure": fig_label_map, "series_key": k, "series_label": LAB.get(k, k),
                                     "episode": ep, "row": row_label, "metric": col_key, "value": val})
            ax.set_title(f"{ctitle} {row_label}")
            ax.set_ylabel(ylab); ax.set_xlabel("Episode")
            ax.set_xlim(*xlim)
            if col_key == "reward":
                ax.set_ylim(*ycfg["reward"])
            elif col_key == "sr":
                ax.set_ylim(0, 100)
            elif col_key == "lat":
                ax.set_ylim(*ycfg["lat"])
    return axs


def main():
    style(); pc.ensure_dirs()
    curves = load_curves()
    manifest = {"time": pc.now_bjt(), "experiment": pc.EXP, "dpi": DPI,
                "style": "solid lines only; unified colors per algorithm; exact full backward M100/M150/M200 windows; no additional smoothing/fabrication",
                "colors": COL, "figures": {}, "sources": []}

    def unify_y(keys):
        rv, lv = [], []
        for k in keys:
            for p in curves.get(k, []):
                rv += [p.get("reward_m100"), p.get("reward_m150"), p.get("reward_m200")]
                lv += [p.get("lat_m100"), p.get("lat_m200")]
        lat_hi = math.ceil((max([x for x in lv if x is not None] or [200.0])) / 25.0) * 25.0
        return {"reward": zoom_range(rv), "lat": (0, max(lat_hi, 50.0))}

    def write_src(fig, rows):
        name = f"{fig}_source.csv"
        pc.write_csv(pc.SRC / name, rows)
        manifest["sources"].append(name)
        return name

    # ---------- Fig1: 2x3 four PPO M100 ----------
    main4 = ["original_ppo", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"]
    ycfg = unify_y(main4)
    rows1 = []
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 9.0), sharex=True)
    draw_grid(axs, curves, main4, [("M100", "m100")], [("reward", "Reward", "Reward"), ("sr", "SR", "SR (%)"), ("lat", "L_success", "Success Mean Step Latency (ms)")],
              (0, 6000), ycfg, rows1, "fig1")
    axs[0, 0].legend(loc="lower right")
    fig.suptitle("K11-A-PPO-E-LR5: Four PPO Training Convergence (M100; reward y=" +
                 f"{ycfg['reward'][0]:.3f}–{ycfg['reward'][1]:.3f} unified)", y=1.005)
    fig.tight_layout()
    manifest["figures"]["fig1"] = save_fig(fig, "fig1_four_ppo_m100_convergence")
    write_src("fig1", rows1)

    # ---------- Fig2: 1x3 four PPO reward M100/M150/M200 (+0.5-1.0) ----------
    rows2 = []
    all_r = [p[k] for k in main4 for p in curves.get(k, []) for k in ("reward_m100", "reward_m150", "reward_m200") if p[k] is not None]
    y2 = zoom_range(all_r)
    def draw_fig2(ylim, suffix, tag):
        fig, axs = plt.subplots(1, 3, figsize=(20.5, 6.2), sharey=True)
        local = []
        for ci, (ms, title) in enumerate([("m100", "Reward M100"), ("m150", "Reward M150"), ("m200", "Reward M200")]):
            ax = axs[ci]
            for k in main4:
                pts = [(p["episode"], p[f"reward_{ms}"]) for p in curves.get(k, []) if p.get(f"reward_{ms}") is not None]
                if pts:
                    ax.plot([x for x, _ in pts], [y for _, y in pts], color=COL[k], linestyle="-", label=LAB[k], lw=1.7)
                    for ep, val in pts:
                        local.append({"figure": "fig2" + suffix, "series_key": k, "series_label": LAB[k], "episode": ep, "metric": ms, "value": val})
            ax.set_title(f"({chr(97+ci)}) {title}"); ax.set_xlabel("Episode"); ax.set_xlim(0, 6000); ax.set_ylim(*ylim)
            if ci == 0: ax.set_ylabel("Reward")
        axs[0].legend(loc="lower right")
        fig.suptitle(f"K11-A-PPO-E-LR5 Reward Convergence M100/M150/M200 (y={ylim[0]:.3f}–{ylim[1]:.3f}, {tag})", y=1.02)
        fig.tight_layout()
        if tag == "unified zoom":
            rows2.extend(local)
        return save_fig(fig, "fig2_reward_convergence_m100_m150_m200" + suffix)
    manifest["figures"]["fig2"] = draw_fig2(y2, "", "unified zoom")
    write_src("fig2", rows2)
    manifest["figures"]["fig2_reward_ylim_0.5_1.0"] = draw_fig2((0.5, 1.0), "_reward_ylim_0.5_1.0", "0.5–1.0")

    # ---------- Fig3: LR ablation 2x3 ----------
    lr_keys = ["original_ppo", "ppo_fixedlr_2", "ppo_fixedlr_3", "ppo_lr5_decay", "ppo_lr5_fixed"]
    y3 = unify_y(lr_keys)
    rows3 = []
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 9.0), sharex=True)
    draw_grid(axs, curves, lr_keys, [("M100", "m100"), ("M200", "m200")],
              [("reward", "Reward", "Reward"), ("sr", "SR", "SR (%)"), ("lat", "L_success", "Success Mean Step Latency (ms)")],
              (0, 6000), y3, rows3, "fig3")
    axs[0, 0].legend(loc="lower right", fontsize=7.4)
    fig.suptitle("K11-A-PPO-E-LR5: Learning-Rate Ablation (all 2-layer 256; M100/M200; reward unified y=" +
                 f"{y3['reward'][0]:.3f}–{y3['reward'][1]:.3f})", y=1.005)
    fig.tight_layout()
    manifest["figures"]["fig3"] = save_fig(fig, "fig3_lr_ablation_2x3")
    write_src("fig3", rows3)

    # ---------- Fig4: mechanism comparison 2x3 ----------
    mech_keys = ["original_ppo", "ppo_a", "ppo_b", "ppo_c", "ppo_d1", "ppo_d3", "ppo_e"]
    y4 = unify_y(mech_keys)
    rows4 = []
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 9.0), sharex=True)
    draw_grid(axs, curves, mech_keys, [("M100", "m100"), ("M200", "m200")],
              [("reward", "Reward", "Reward"), ("sr", "SR", "SR (%)"), ("lat", "L_success", "Success Mean Step Latency (ms)")],
              (0, 6000), y4, rows4, "fig4")
    axs[0, 0].legend(loc="lower right", fontsize=7.4)
    fig.suptitle("K11-A-PPO-E-LR5: PPO Mechanism Improvement Comparison (M100/M200; D1/D3 actual 5000 ep only, no extrapolation; reward y=" +
                 f"{y4['reward'][0]:.3f}–{y4['reward'][1]:.3f})", y=1.005)
    fig.tight_layout()
    manifest["figures"]["fig4"] = save_fig(fig, "fig4_mechanism_comparison_2x3")
    write_src("fig4", rows4)

    # ---------- Fig5: PPO-E mechanism diagnostics ----------
    ep_rows = rcsv(pc.DATA / "ppo_e_mechanism_episodes.csv")
    ep_act = rcsv(pc.DATA / "training_episode_action_curves.csv")
    def rolling_series(items, w=100):
        out = {}; q = deque(); s = 0.0; cnt = 0
        for ep, v in items:
            if v is None: continue
            q.append(v); s += v; cnt += 1
            if len(q) > w: s -= q.popleft(); cnt -= 1
            if cnt == w: out[ep] = s / w
        return out
    diag = {r["episode"]: r for r in ep_rows}
    eps_diag = sorted(int(k) for k in diag)
    def val_series(field, rows=ep_rows, ep_key="episode"):
        return [(int(r[ep_key]), fnum(r.get(field))) for r in rows]
    def by_key_epact(key, field):
        return [(int(r["episode"]), fnum(r.get(field))) for r in ep_act if r["series_key"] == key]
    m_trig = rolling_series(val_series("pe_mask_trigger_rate_feasible_steps"))
    m_reg = rolling_series(val_series("pe_same_expert_regret_ms_mean"))
    m_nonmin = rolling_series(val_series("pe_same_expert_non_min_selection_rate"))
    m_before = rolling_series(val_series("pe_feasible_before_mean"))
    m_after = rolling_series(val_series("pe_feasible_after_mean"))
    m_ent_e = rolling_series(by_key_epact("ppo_e", "action_entropy"))
    m_ent_o = rolling_series(by_key_epact("original_ppo", "action_entropy"))
    m_ms_e = rolling_series(by_key_epact("ppo_e", "max_node_share"))
    m_ms_o = rolling_series(by_key_epact("original_ppo", "max_node_share"))
    src5 = []
    for ep, v in m_trig.items(): src5.append({"panel": "mask_trigger_rate", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_reg.items(): src5.append({"panel": "same_expert_regret_ms_mean", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_nonmin.items(): src5.append({"panel": "same_expert_non_min_rate", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_before.items(): src5.append({"panel": "feasible_before", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_after.items(): src5.append({"panel": "feasible_after", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_ent_e.items(): src5.append({"panel": "action_entropy", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_ent_o.items(): src5.append({"panel": "action_entropy", "series": "Original PPO", "episode": ep, "value": v})
    for ep, v in m_ms_e.items(): src5.append({"panel": "max_node_share", "series": "PPO-E", "episode": ep, "value": v})
    for ep, v in m_ms_o.items(): src5.append({"panel": "max_node_share", "series": "Original PPO", "episode": ep, "value": v})
    write_src("fig5", src5)
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 9.2), sharex=True)
    def line(ax, d, color, label):
        if d: ax.plot(list(d.keys()), list(d.values()), color=color, linestyle="-", label=label, lw=1.6)
    ax = axs[0, 0]; line(ax, m_nonmin, COL["ppo_e"], "PPO-E")
    ax.set_title("(a) Same-Expert Non-Min-Latency Selection Rate (M100)"); ax.set_ylabel("Rate"); ax.set_ylim(bottom=0)
    ax.text(0.02, 0.97, "Historical Original PPO Dev-300 diagnostic:\n13.01% non-min (per-episode unavailable)", transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(boxstyle="round", facecolor="#FFF4E0", edgecolor="#CCCCCC", alpha=0.9)); ax.legend(loc="lower right")
    ax = axs[0, 1]; line(ax, m_reg, COL["ppo_e"], "PPO-E")
    ax.set_title("(b) Same-Expert Mean Latency Regret (M100)"); ax.set_ylabel("Regret (ms)")
    ax.text(0.02, 0.97, "Historical Original PPO Dev-300 diagnostic:\nmean 5.533 ms, P95 50.654 ms (per-episode unavailable)", transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(boxstyle="round", facecolor="#FFF4E0", edgecolor="#CCCCCC", alpha=0.9)); ax.legend(loc="upper right")
    ax = axs[0, 2]; line(ax, m_trig, COL["ppo_e"], "PPO-E")
    ax.set_title("(c) Dominance Mask Trigger Rate (M100, feasible steps)"); ax.set_ylabel("Rate"); ax.set_ylim(0, 1.0); ax.legend(loc="lower right")
    ax = axs[1, 0]; line(ax, m_before, "#7F7F7F", "before mask |F_t|"); line(ax, m_after, COL["ppo_e"], "after mask |F'_t|")
    ax.set_title("(d) Mean Feasible Action Count Before/After Mask (M100)"); ax.set_ylabel("Count"); ax.set_xlabel("Episode"); ax.set_ylim(bottom=0); ax.legend(loc="lower right")
    ax = axs[1, 1]; line(ax, m_ent_e, COL["ppo_e"], "PPO-E"); line(ax, m_ent_o, COL["original_ppo"], "Original PPO")
    ax.set_title("(e) Action Distribution Normalized Entropy (M100)"); ax.set_ylabel("Normalized Entropy"); ax.set_xlabel("Episode"); ax.set_ylim(0, 1.0); ax.legend(loc="lower right")
    ax = axs[1, 2]; line(ax, m_ms_e, COL["ppo_e"], "PPO-E"); line(ax, m_ms_o, COL["original_ppo"], "Original PPO")
    ax.set_title("(f) Max MEC Node Selection Share (M100)"); ax.set_ylabel("Max Node Share"); ax.set_xlabel("Episode"); ax.set_ylim(0, 1.0); ax.legend(loc="lower right")
    for ax in axs.ravel(): ax.set_xlim(0, 6000)
    fig.suptitle("K11-A-PPO-E Mechanism Diagnostics (PPO-E exact M100 backward windows; historical Original PPO lacks per-episode same-expert/regret/mask metrics — not fabricated)", y=1.005)
    fig.tight_layout()
    manifest["figures"]["fig5"] = save_fig(fig, "fig5_ppo_e_mechanism_diagnostics")

    # ---------- Fig6 & Fig7: Val-Seen closed-loop ----------
    closed = rcsv(pc.DATA / "val_seen_all_metrics.csv")
    if closed:
        order = ["orig_ppo", "A", "B", "C", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed", "min_latency", "max_quality_sr", "raga_sr"]
        order = [k for k in order if any(r["strategy_key"] == k for r in closed)]
        cmap = {r["strategy_key"]: r for r in closed}
        def skey_label(k):
            return LAB.get(k, cmap.get(k, {}).get("strategy_label", k))
        # Figure 6 bars 1x5 large
        metrics6 = [("avg_reward", "Average Reward", ".4f"), ("sr_pct", "SR (%)", ".2f"),
                    ("success_avg_single_step_latency_ms", "Success Mean Step Latency (ms)", ".2f"),
                    ("success_avg_cumulative_latency_ms", "Success Cumulative Latency (ms)", ".2f"),
                    ("sle", "SLE", ".4f")]
        fig, axs = plt.subplots(1, 5, figsize=(31.0, 7.2))
        src6 = []
        for ai, (metric, title, fmt) in enumerate(metrics6):
            ax = axs[ai]
            vals = [fnum(cmap[k].get(metric)) for k in order]
            xs = np.arange(len(order))
            colors = [COL.get(k, "#777777") for k in order]
            bars = ax.bar(xs, vals, color=colors, edgecolor="white", linewidth=0.6)
            for i, k in enumerate(order):
                hl = k in ("orig_ppo", "ppo_e", "raga_sr")
                if hl:
                    bars[i].set_edgecolor("#000000"); bars[i].set_linewidth(2.2)
                v = vals[i]
                if v is not None:
                    ax.text(xs[i], v, format(v, fmt), ha="center", va="bottom", fontsize=7.6, rotation=90)
                    src6.append({"metric": metric, "metric_label": title, "strategy_key": k, "strategy_label": skey_label(k),
                                 "value": v, "highlighted": hl})
            ax.set_xticks(xs); ax.set_xticklabels([skey_label(k) for k in order], rotation=35, ha="right", fontsize=8.2)
            for tick, k in zip(ax.get_xticklabels(), order):
                if k in ("orig_ppo", "ppo_e", "raga_sr"): tick.set_fontweight("bold")
            ax.set_title(title)
            if vals:
                vv = [v for v in vals if v is not None]
                if vv and min(vv) >= 0: ax.set_ylim(0, max(vv) * 1.22 if max(vv) > 0 else 1)
        fig.suptitle("K11-A-PPO-E-LR5: Val-Seen Closed-Loop Results (only real executed algorithms; Original PPO, PPO-E, RAGA-SR highlighted; unexecuted LR5 groups not shown)", y=1.02)
        fig.tight_layout()
        manifest["figures"]["fig6"] = save_fig(fig, "fig6_val_seen_closed_loop_bars")
        write_src("fig6", src6)
        # Figure 7 scatter + pareto
        pts = []
        for k in order:
            r = cmap[k]; x = fnum(r.get("success_avg_single_step_latency_ms")); y = fnum(r.get("sr_pct"))
            if x is not None and y is not None:
                pts.append({"strategy_key": k, "label": skey_label(k), "x": x, "y": y})
        for p in pts:
            p["pareto"] = not any((q["y"] >= p["y"] and q["x"] <= p["x"] and (q["y"] > p["y"] or q["x"] < p["x"])) for q in pts if q["strategy_key"] != p["strategy_key"])
        src7 = [{"strategy_key": p["strategy_key"], "strategy_label": p["label"], "success_avg_single_step_latency_ms": p["x"],
                 "sr_pct": p["y"], "pareto_non_dominated": p["pareto"]} for p in pts]
        write_src("fig7", src7)
        fig, ax = plt.subplots(figsize=(11.5, 7.6))
        from matplotlib import patheffects
        for p in pts:
            hl = p["strategy_key"] in ("orig_ppo", "ppo_e", "raga_sr")
            ax.scatter([p["x"]], [p["y"]], s=130 if hl else 90, color=COL.get(p["strategy_key"], "#777777"),
                       marker="o" if p["pareto"] else "X", edgecolors="black" if hl else "#333333",
                       linewidths=1.8 if hl else 0.8, zorder=4)
            ax.annotate(p["label"], (p["x"], p["y"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5,
                        fontweight="bold" if hl else "normal",
                        path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])
        front = sorted([p for p in pts if p["pareto"]], key=lambda p: p["x"])
        if len(front) >= 2:
            ax.plot([p["x"] for p in front], [p["y"] for p in front], color="#444444", linestyle="-", linewidth=1.3,
                    alpha=0.8, label="Pareto frontier (non-dominated, SR↑ / latency↓)", zorder=2)
        ax.set_xlabel("Success Mean Step Latency (ms)"); ax.set_ylabel("Success Rate (%)")
        ax.set_title("K11-A-PPO-E-LR5: Val-Seen SR vs Success Mean Step Latency (upper-left better; Pareto non-dominated marked ○)")
        ax.legend(loc="lower left")
        fig.tight_layout()
        manifest["figures"]["fig7"] = save_fig(fig, "fig7_val_seen_sr_latency_pareto")
    else:
        manifest["figures"]["fig6"] = {"skipped": "val_seen_all_metrics.csv not yet available"}
        manifest["figures"]["fig7"] = {"skipped": "val_seen_all_metrics.csv not yet available"}
    pc.write_json_atomic(pc.PLOTS / "plot_manifest.json", manifest)
    pc.write_json_atomic(pc.DATA / "plots_done.json", {"time": pc.now_bjt(), "figures": list(manifest["figures"].keys()), "dpi": DPI})
    print(json.dumps({"figures": list(manifest["figures"].keys()), "sources": manifest["sources"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
