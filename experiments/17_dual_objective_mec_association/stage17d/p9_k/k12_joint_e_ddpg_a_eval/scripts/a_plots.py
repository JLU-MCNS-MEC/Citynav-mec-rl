#!/usr/bin/env python3
"""Figures 1-11 for K12-Joint-E-DDPG-A-Eval.

PNG >=300dpi + vector PDF + source CSV + preserved plotting script + figures_manifest.json.
All curves use raw history/closed-loop/metrics data; solid lines; no fitting/smoothing/interpolation.
Colors: PPO deep blue, DDPG red, TD3 orange, SAC-Hybrid green, DDQN-Branch purple, DQN-Branch gold, DDPG-A cyan-blue.
"""
from __future__ import annotations
import csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALGOS7 = ["ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"]
LAB = {"ppo": "PPO-2×256", "ddpg": "DDPG-2×256", "td3": "TD3-2×256", "sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "dqn_branch": "DQN-Branch", "ddpg_a": "DDPG-A"}
COL = {"ppo": "#1F4E79", "ddpg": "#C62828", "td3": "#E67E22", "sac_hybrid": "#2E7D32", "ddqn_branch": "#6A3D9A", "dqn_branch": "#D4A017", "ddpg_a": "#00A6D6"}
MAN = []


def setup():
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"], "font.family": "sans-serif",
                         "axes.unicode_minus": False, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.7, "font.size": 10,
                         "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.3, "figure.titlesize": 14,
                         "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white", "lines.solid_capstyle": "round"})


def style(ax, title="", xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.9)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title, fontsize=11.5)
    if xlab: ax.set_xlabel(xlab, fontsize=10.5)
    if ylab: ax.set_ylabel(ylab, fontsize=10.5)
    ax.tick_params(labelsize=9)


def save_fig(fig, figid, stem, csvs):
    dc.PLOTS.mkdir(parents=True, exist_ok=True); dc.SRC.mkdir(parents=True, exist_ok=True)
    png = dc.PLOTS / f"{stem}.png"; pdf = dc.PLOTS / f"{stem}.pdf"; py = dc.SRC / f"{stem}_source.py"; cpy = dc.SRC / "a_plots.py"
    fig.savefig(png, dpi=300, facecolor="white"); fig.savefig(pdf, facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__, py); shutil.copyfile(__file__, cpy)
    MAN.append({"figure": figid, "stem": stem, "png": str(png), "pdf": str(pdf), "source_csv": [str(x) for x in csvs], "source_script": str(py), "dpi": 300, "time": dc.now_bjt()})


def wcsv(name, rows, fields=None):
    p = dc.SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()), extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else: p.write_text("", encoding="utf-8")
    return p


def fnum(v, default=None):
    try:
        if v is None or v == "": return default
        x = float(v); return x if math.isfinite(x) else default
    except Exception: return default


def load_all():
    with open(dc.DATA / "seven_algo_val_seen_metrics.csv", newline="", encoding="utf-8") as f:
        vm = {r["algorithm"]: r for r in csv.DictReader(f)}
    curves = {}
    with gzip.open(dc.DATA / "training_curves_7algos_M100_M150_M200.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a = r["algorithm"]; W = r["window"]
            d = curves.setdefault(a, {}).setdefault(W, {"ep": [], "reward": [], "sr": [], "lat": []})
            d["ep"].append(int(r["episode"]))
            d["reward"].append(fnum(r.get("reward_mean")))
            d["sr"].append(fnum(r.get("sr")))
            d["lat"].append(fnum(r.get("success_single_step_latency_ms")))
    with open(dc.DATA / "ddpg_vs_ddpg_a_dev300_six_checkpoints.csv", newline="", encoding="utf-8") as f:
        dev6 = list(csv.DictReader(f))
    beh = dc.read_json(dc.DATA / "behavior_ddpg_vs_ddpg_a.json", {}) or {}
    par = dc.read_json(dc.DATA / "seven_algo_pareto_analysis.json", {}) or {}
    cand = dc.read_json(dc.DATA / "val_seen_ddpg_a_candidate_diagnostics.json", {}) or {}
    return vm, curves, dev6, beh, par, cand


def fig1_2_3(curves, vm):
    # Figure 1: DDPG vs DDPG-A training convergence 2x3 (M100 top, M200 bottom)
    rows_csv = []
    for a in ("ddpg", "ddpg_a"):
        for W in (100, 200):
            d = curves[a][f"M{W}"]
            for i in range(len(d["ep"])):
                rows_csv.append({"algorithm": a, "Algorithm": LAB[a], "window": f"M{W}", "episode": d["ep"][i], "reward_mean": d["reward"][i],
                                 "sr": d["sr"][i], "sr_pct": (d["sr"][i] * 100.0 if d["sr"][i] is not None else None), "success_single_step_latency_ms": d["lat"][i]})
    csv1 = wcsv("fig1_ddpg_vs_ddpg_a_training_convergence_source.csv", rows_csv)
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
    metrics = [("reward", "平均奖励", "Reward"), ("sr", "成功率", "SR (%)"), ("lat", "成功任务平均单步时延", "Latency (ms)")]
    for ri, W in enumerate((100, 200)):
        for ci, (mk, ctitle, ylab) in enumerate(metrics):
            ax = axes[ri][ci]
            for a in ("ddpg", "ddpg_a"):
                d = curves[a][f"M{W}"]
                ys = [(v * 100.0 if v is not None else None) for v in d["sr"]] if mk == "sr" else d[mk]
                xs = [d["ep"][i] for i, v in enumerate(ys) if v is not None]; yy = [v for v in ys if v is not None]
                ax.plot(xs, yy, color=COL[a], linewidth=2.1, linestyle="-", label=LAB[a])
            style(ax, f"{'M100' if W == 100 else 'M200'} {ctitle}", "Episode", ylab)
            ax.set_xlim(0, 6000)
            if mk == "reward":
                allv = [v for a in ("ddpg", "ddpg_a") for v in curves[a][f"M{W}"]["reward"] if v is not None]
                lo = max(0.50, math.floor((min(allv) - 0.015) * 50) / 50); hi = min(0.92, math.ceil((max(allv) + 0.015) * 50) / 50)
                ax.set_ylim(lo, hi)
            elif mk == "sr": ax.set_ylim(0, 100)
            else:
                allv = [v for a in ("ddpg", "ddpg_a") for v in curves[a][f"M{W}"]["lat"] if v is not None]
                ax.set_ylim(max(0, min(allv) * 0.88), max(allv) * 1.08)
            ax.legend(frameon=False, loc="best")
    fig.suptitle("Figure 1. DDPG 与 DDPG-A 训练收敛对比（第一行 M100，第二行 M200；6000 Episode）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 1", "fig1_ddpg_vs_ddpg_a_training_convergence", [csv1])

    # Figure 2: seven algos reward M100/M150/M200; two y versions
    rows2 = []
    for a in ALGOS7:
        for W in (100, 150, 200):
            d = curves[a][f"M{W}"]
            for i in range(len(d["ep"])):
                rows2.append({"algorithm": a, "Algorithm": LAB[a], "window": f"M{W}", "episode": d["ep"][i], "reward_mean": d["reward"][i]})
    csv2 = wcsv("fig2_seven_algo_reward_convergence_source.csv", rows2)
    allr = [r["reward_mean"] for r in rows2 if r["reward_mean"] is not None]
    def build_fig2(ylim, tag, figid, stem, zoom=False):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        for ci, W in enumerate((100, 150, 200)):
            ax = axes[ci]
            for a in ALGOS7:
                d = curves[a][f"M{W}"]
                xs = [d["ep"][i] for i, v in enumerate(d["reward"]) if v is not None]; yy = [v for v in d["reward"] if v is not None]
                ax.plot(xs, yy, color=COL[a], linewidth=2.1, linestyle="-", label=LAB[a])
            style(ax, f"({chr(97 + ci)}) Reward M{W}", "Episode", "Reward")
            ax.set_xlim(0, 6000); ax.set_ylim(*ylim); ax.legend(frameon=False, loc="best", ncol=2, fontsize=8)
        title = f"Figure 2{tag}. 七算法奖励收敛对比（M100/M150/M200；纵坐标{'0.5–0.9' if not zoom else '真实数据范围放大'}）"
        fig.suptitle(title); fig.tight_layout(rect=[0, 0, 1, 0.93]); save_fig(fig, figid, stem, [csv2])
    build_fig2((0.5, 0.9), "", "Figure 2", "fig2_seven_algo_reward_05_09", zoom=False)
    lo = max(0.0, math.floor((min(allr) - 0.01) * 100) / 100); hi = min(1.0, math.ceil((max(allr) + 0.01) * 100) / 100)
    build_fig2((lo, hi), " (zoom)", "Figure 2 (zoom)", "fig2_seven_algo_reward_zoom", zoom=True)

    # Figure 3: seven algos three metrics M100 top, M200 bottom
    rows3 = []
    for a in ALGOS7:
        for W in (100, 200):
            d = curves[a][f"M{W}"]
            for i in range(len(d["ep"])):
                rows3.append({"algorithm": a, "Algorithm": LAB[a], "window": f"M{W}", "episode": d["ep"][i], "reward_mean": d["reward"][i],
                              "sr": d["sr"][i], "sr_pct": (d["sr"][i] * 100.0 if d["sr"][i] is not None else None), "success_single_step_latency_ms": d["lat"][i]})
    csv3 = wcsv("fig3_seven_algo_three_metrics_source.csv", rows3)
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
    metrics = [("reward", "平均奖励", "Reward"), ("sr", "成功率", "SR (%)"), ("lat", "成功任务平均单步时延", "Latency (ms)")]
    for ri, W in enumerate((100, 200)):
        for ci, (mk, ctitle, ylab) in enumerate(metrics):
            ax = axes[ri][ci]
            for a in ALGOS7:
                d = curves[a][f"M{W}"]
                ys = [(v * 100.0 if v is not None else None) for v in d["sr"]] if mk == "sr" else d[mk]
                xs = [d["ep"][i] for i, v in enumerate(ys) if v is not None]; yy = [v for v in ys if v is not None]
                ax.plot(xs, yy, color=COL[a], linewidth=2.0, linestyle="-", label=LAB[a])
            style(ax, f"{'M100' if W == 100 else 'M200'} {ctitle}", "Episode", ylab); ax.set_xlim(0, 6000)
            if mk == "reward": ax.set_ylim(0.5, 0.9)
            elif mk == "sr": ax.set_ylim(0, 100)
            else:
                allv = [v for a in ALGOS7 for v in curves[a][f"M{W}"]["lat"] if v is not None]
                ax.set_ylim(max(0, min(allv) * 0.88), max(allv) * 1.08)
            ax.legend(frameon=False, loc="best", ncol=2, fontsize=7.5)
    fig.suptitle("Figure 3. 七算法三指标收敛对比（第一行 M100，第二行 M200；成功单步时延按窗口内成功任务等权）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 3", "fig3_seven_algo_three_metrics", [csv3])


def fig4_5(dev6, vm):
    # Figure 4 DDPG vs DDPG-A C1 screening
    csv4 = wcsv("fig4_ddpg_vs_ddpg_a_c1_screening_source.csv", dev6)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    specs = [("avg_reward", "(a) Average Reward", "Average Reward", 6), ("sr_pct", "(b) SR (%)", "SR (%)", 2),
             ("success_avg_single_step_latency_ms", "(c) Success Single-step Latency", "Latency (ms)", 2), ("sle", "(d) SLE", "SLE", 4)]
    for ax, (k, title, ylab, nd) in zip(axes.flat, specs):
        for a in ("ddpg", "ddpg_a"):
            rows = sorted([r for r in dev6 if r["algorithm"] == a], key=lambda r: int(float(r["episode"])))
            xs = [int(float(r["episode"])) for r in rows]; ys = [float(r[k]) for r in rows]
            ax.plot(xs, ys, color=COL[a], linewidth=2.2, linestyle="-", marker="o", markersize=6, label=LAB[a])
            sel = next((r for r in rows if str(r.get("selected", "")).lower() == "true"), None)
            if sel:
                ep = int(float(sel["episode"])); val = float(sel[k])
                ax.scatter([ep], [val], marker="*", s=230, color=COL[a], edgecolor="black", linewidth=0.8, zorder=6, label=f"{LAB[a]} C1入选 Ep{ep}")
                ax.annotate(f"Ep{ep}: {val:.{nd}f}", (ep, val), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8.5, color=COL[a])
        style(ax, title, "Checkpoint Episode", ylab); ax.set_xticks([3500, 4000, 4500, 5000, 5500, 6000]); ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Figure 4. DDPG 与 DDPG-A 的 Dev-300 C1 六候选 checkpoint 筛选对比")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 4", "fig4_ddpg_vs_ddpg_a_c1_screening", [csv4])

    # Figure 5 closed-loop core bars DDPG vs DDPG-A
    rows5 = []
    for a in ("ddpg", "ddpg_a"):
        x = vm[a]
        rows5.append({"algorithm": a, "Algorithm": LAB[a], "checkpoint_episode": int(float(x["checkpoint_episode"])), "avg_reward": float(x["avg_reward"]), "sr_pct": float(x["sr_pct"]),
                      "success_avg_single_step_latency_ms": float(x["success_avg_single_step_latency_ms"]), "sle": float(x["sle"])})
    csv5 = wcsv("fig5_ddpg_vs_ddpg_a_closed_loop_core_source.csv", rows5)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    specs = [("avg_reward", "(a) Average Reward", "Average Reward", 4, False), ("sr_pct", "(b) SR (%)", "SR (%)", 2, True),
             ("success_avg_single_step_latency_ms", "(c) Success Single-step Latency", "Latency (ms)", 2, False), ("sle", "(d) SLE", "SLE", 4, False)]
    for ax, (k, title, ylab, nd, pctf) in zip(axes.flat, specs):
        vals = [float(next(r for r in rows5 if r["algorithm"] == a)[k]) for a in ("ddpg", "ddpg_a")]
        for i, a in enumerate(("ddpg", "ddpg_a")):
            ax.bar(i, vals[i], color=COL[a], width=0.58)
            ax.text(i, vals[i], (f"{vals[i]:.2f}%" if pctf else f"{vals[i]:.{nd}f}"), ha="center", va="bottom", fontsize=10)
        style(ax, title, "", ylab); ax.set_xticks([0, 1]); ax.set_xticklabels([LAB["ddpg"], LAB["ddpg_a"]]); ax.set_ylim(bottom=0)
    fig.suptitle("Figure 5. DDPG 与 DDPG-A Val-Seen 闭环核心结果对比（2498任务）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 5", "fig5_ddpg_vs_ddpg_a_closed_loop_core", [csv5])


def fig6_7(vm):
    keys = ALGOS7
    rows6 = [{"algorithm": a, "Algorithm": LAB[a], "checkpoint_episode": int(float(vm[a]["checkpoint_episode"])), "avg_reward": float(vm[a]["avg_reward"]), "sr_pct": float(vm[a]["sr_pct"]),
              "success_avg_single_step_latency_ms": float(vm[a]["success_avg_single_step_latency_ms"]), "sle": float(vm[a]["sle"])} for a in keys]
    csv6 = wcsv("fig6_seven_algo_val_seen_closed_loop_source.csv", rows6)
    # Figure 6 2x2 bars highlight best per metric
    fig, axes = plt.subplots(2, 2, figsize=(17, 12.5))
    specs = [("avg_reward", "(a) Average Reward", "Average Reward", 4, False, True), ("sr_pct", "(b) SR (%)", "SR (%)", 2, True, True),
             ("success_avg_single_step_latency_ms", "(c) Success Single-step Latency", "Latency (ms)", 2, False, False), ("sle", "(d) SLE", "SLE", 4, False, True)]
    for ax, (k, title, ylab, nd, pctf, higher) in zip(axes.flat, specs):
        vals = [float(next(r for r in rows6 if r["algorithm"] == a)[k]) for a in keys]
        best_i = (max if higher else min)(range(len(keys)), key=lambda i: vals[i])
        for i, a in enumerate(keys):
            edge = "black" if i == best_i else "none"; lw = 2.6 if i == best_i else 0.0
            ax.bar(i, vals[i], color=COL[a], width=0.62, edgecolor=edge, linewidth=lw, zorder=3)
            lab = f"{vals[i] * 100:.2f}%" if pctf else f"{vals[i]:.{nd}f}"
            if i == best_i: lab += " ★最优"
            ax.text(i, vals[i], lab, ha="center", va="bottom", fontsize=8.5, fontweight=("bold" if i == best_i else "normal"))
        style(ax, title, "", ylab); ax.set_xticks(range(len(keys))); ax.set_xticklabels([LAB[a] for a in keys], rotation=20, ha="right"); ax.set_ylim(bottom=0)
    fig.suptitle("Figure 6. 七算法 Val-Seen 闭环结果对比（2498任务；★为每项最优，非预先指定）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 6", "fig6_seven_algo_val_seen_closed_loop", [csv6])

    # Figure 7 comprehensive 1x2
    rows7 = [{"algorithm": a, "Algorithm": LAB[a], "avg_reward": float(vm[a]["avg_reward"]), "sr": float(vm[a]["sr"]), "sle": float(vm[a]["sle"]),
              "success_avg_single_step_latency_ms": float(vm[a]["success_avg_single_step_latency_ms"])} for a in keys]
    csv7 = wcsv("fig7_seven_algo_comprehensive_eval_source.csv", rows7)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.2)); ax = axes[0]; xs = np.arange(len(keys))
    sles = [float(next(r for r in rows7 if r["algorithm"] == a)["sle"]) for a in keys]
    rews = [float(next(r for r in rows7 if r["algorithm"] == a)["avg_reward"]) for a in keys]
    srs = [float(next(r for r in rows7 if r["algorithm"] == a)["sr"]) for a in keys]
    ax.bar(xs, sles, width=0.55, color=[COL[a] for a in keys], label="SLE (bar)", zorder=2)
    for i, v in enumerate(sles): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.plot(xs, rews, color="#222222", marker="o", linewidth=2.0, linestyle="-", label="Average Reward (line)", zorder=5)
    ax.plot(xs, srs, color="#8E44AD", marker="s", linewidth=2.0, linestyle="-", label="SR (line)", zorder=5)
    for i in range(len(keys)):
        ax.annotate(f"{rews[i]:.4f}", (i, rews[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color="#222222")
        ax.annotate(f"{srs[i]:.2%}", (i, srs[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#8E44AD")
    style(ax, "综合评价：SLE（柱）| Average Reward（折线）| SR（折线），纵坐标0–1", "", "Score (0–1)")
    ax.set_xticks(xs); ax.set_xticklabels([LAB[a] for a in keys], rotation=20, ha="right"); ax.set_ylim(0, 1.0); ax.legend(frameon=False, loc="upper right")
    ax2 = axes[1]; lats = [float(next(r for r in rows7 if r["algorithm"] == a)["success_avg_single_step_latency_ms"]) for a in keys]
    ax2.plot(xs, lats, color="#1F4E79", marker="o", linewidth=2.0, linestyle="-")
    for i, v in enumerate(lats): ax2.annotate(f"{v:.2f} ms", (i, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
    style(ax2, "成功任务平均单步时延", "", "Latency (ms)"); ax2.set_xticks(xs); ax2.set_xticklabels([LAB[a] for a in keys], rotation=20, ha="right"); ax2.set_ylim(0, max(lats) * 1.18)
    fig.suptitle("Figure 7. 七算法综合评价结果（左：SLE/Reward/SR统一0–1；右：成功单步时延）")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save_fig(fig, "Figure 7", "fig7_seven_algo_comprehensive_eval", [csv7])


def fig8_9(vm):
    keys = ALGOS7
    rows8 = [{"algorithm": a, "Algorithm": LAB[a], "mean_power_w": float(vm[a]["mean_power_w"]), "mean_bandwidth_mhz": float(vm[a]["mean_bandwidth_mhz"]),
              "joint_sat95": float(vm[a]["joint_sat95"]), "mean_uplink_latency_ms": float(vm[a]["mean_uplink_latency_ms"])} for a in keys]
    csv8 = wcsv("fig8_seven_algo_communication_resource_source.csv", rows8)
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5))
    specs = [("mean_power_w", "(a) 平均发射功率", "Mean Power (W)", 4, False), ("mean_bandwidth_mhz", "(b) 平均带宽", "Mean Bandwidth (MHz)", 4, False),
             ("joint_sat95", "(c) JointSat95", "JointSat95", 4, True), ("mean_uplink_latency_ms", "(d) 平均上行通信时延", "Mean Uplink Latency (ms)", 2, False)]
    for ax, (k, title, ylab, nd, pctf) in zip(axes.flat, specs):
        vals = [float(next(r for r in rows8 if r["algorithm"] == a)[k]) for a in keys]
        for i, a in enumerate(keys):
            ax.bar(i, vals[i], color=COL[a], width=0.62)
            ax.text(i, vals[i], (f"{vals[i] * 100:.2f}%" if pctf else f"{vals[i]:.{nd}f}"), ha="center", va="bottom", fontsize=8)
        style(ax, title, "", ylab); ax.set_xticks(range(len(keys))); ax.set_xticklabels([LAB[a] for a in keys], rotation=20, ha="right"); ax.set_ylim(bottom=0)
    fig.suptitle("Figure 8. 七算法通信资源对比（任务等权，K12-Joint-D主统计口径）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 8", "fig8_seven_algo_communication_resource", [csv8])

    rows9 = [{"algorithm": a, "Algorithm": LAB[a], "mean_task_total_energy_j": float(vm[a]["mean_task_total_energy_j"]),
              "mean_success_task_energy_j": float(vm[a]["mean_success_task_energy_j"]), "mean_transmission_energy_j": float(vm[a]["mean_transmission_energy_j"]),
              "transmission_energy_share": float(vm[a]["transmission_energy_share"]), "max_battery_usage_ratio": float(vm[a]["max_battery_usage_ratio"]),
              "min_remaining_energy_j": float(vm[a]["min_remaining_energy_j"])} for a in keys]
    csv9 = wcsv("fig9_seven_algo_uav_energy_source.csv", rows9)
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.8))
    specs = [("mean_task_total_energy_j", "(a) 平均任务总能耗", "Mean Task Total Energy (J)", 2, False),
             ("mean_success_task_energy_j", "(b) 成功任务平均总能耗", "Mean Success Task Energy (J)", 2, False),
             ("mean_transmission_energy_j", "(c) 通信发射能耗", "Mean TX Energy (J)", 4, False),
             ("transmission_energy_share", "(d) 通信能耗占比", "TX Energy Share", 5, True),
             ("max_battery_usage_ratio", "(e) 最大电池使用比例", "Max Battery Usage Ratio", 4, True),
             ("min_remaining_energy_j", "(f) 最低剩余能量", "Min Remaining Energy (J)", 2, False)]
    for ax, (k, title, ylab, nd, pctf) in zip(axes.flat, specs):
        vals = [float(next(r for r in rows9 if r["algorithm"] == a)[k]) for a in keys]
        for i, a in enumerate(keys):
            ax.bar(i, vals[i], color=COL[a], width=0.62)
            ax.text(i, vals[i], (f"{vals[i] * 100:.4f}%" if pctf else f"{vals[i]:.{nd}f}"), ha="center", va="bottom", fontsize=7.6)
        style(ax, title, "", ylab); ax.set_xticks(range(len(keys))); ax.set_xticklabels([LAB[a] for a in keys], rotation=20, ha="right")
        if k == "min_remaining_energy_j": ax.set_ylim(bottom=max(0, min(vals) * 0.9))
        else: ax.set_ylim(bottom=0)
    fig.suptitle("Figure 9. 七算法 UAV 能耗对比（任务等权；能耗分项为包含关系已按主统计口径不重复累加）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 9", "fig9_seven_algo_uav_energy", [csv9])


def fig10(beh):
    A = beh.get("ddpg_a") or {}; D = beh.get("original_ddpg") or {}
    if not A or not D: raise RuntimeError("behavior json missing ddpg_a or original_ddpg")
    # source csv long
    rows = []
    for a, b, lab in (("ddpg", D, "DDPG-2×256"), ("ddpg_a", A, "DDPG-A")):
        for i in range(10):
            rows.append({"algorithm": a, "Algorithm": lab, "category": "mec_node_selection_fraction", "name": str(i), "value": (b.get("mec_node_selection_fractions") or {}).get(str(i))})
        for e in ("small", "medium", "ts", "tm", "large"):
            rows.append({"algorithm": a, "Algorithm": lab, "category": "expert_selection_fraction", "name": e, "value": (b.get("expert_selection_fractions") or {}).get(e)})
        for k in ("mec_top1_share", "mec_top3_share", "mec_max_share", "mec_hhi", "mec_entropy_norm"):
            rows.append({"algorithm": a, "Algorithm": lab, "category": "mec_concentration", "name": k, "value": b.get(k)})
        for i in range(10):
            nd = next((x for x in (b.get("by_mec_node") or []) if x["mec_node"] == i), {})
            for kk in ("mean_selected_power_w", "mean_selected_bandwidth_mhz", "mean_selected_service_latency_ms"):
                rows.append({"algorithm": a, "Algorithm": lab, "category": "per_node_" + kk, "name": str(i), "value": nd.get(kk)})
    csv10 = wcsv("fig10_ddpg_vs_ddpg_a_behavior_source.csv", rows)
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.8))
    def grouped(ax, title, cats, vals_d, vals_a, ylab, rot=0):
        x = np.arange(len(cats)); w = 0.38
        vd = [np.nan if v is None else float(v) for v in vals_d]; va = [np.nan if v is None else float(v) for v in vals_a]
        ax.bar(x - w / 2, np.nan_to_num(vd), width=w, color=COL["ddpg"], label="DDPG-2×256")
        ax.bar(x + w / 2, np.nan_to_num(va), width=w, color=COL["ddpg_a"], label="DDPG-A")
        # mark missing bars
        for i, v in enumerate(vd):
            if v is None or math.isnan(v): ax.text(x[i] - w / 2, 0, "n/a", ha="center", va="bottom", fontsize=6.5, rotation=90, color=COL["ddpg"])
        for i, v in enumerate(va):
            if v is None or math.isnan(v): ax.text(x[i] + w / 2, 0, "n/a", ha="center", va="bottom", fontsize=6.5, rotation=90, color=COL["ddpg_a"])
        style(ax, title, "", ylab); ax.set_xticks(x); ax.set_xticklabels(cats, rotation=rot, ha=("right" if rot else "center")); ax.legend(frameon=False, fontsize=8)
    # (a) MEC node frequency
    fd = [(D.get("mec_node_selection_fractions") or {}).get(str(i)) for i in range(10)]
    fa = [(A.get("mec_node_selection_fractions") or {}).get(str(i)) for i in range(10)]
    grouped(axes[0][0], "(a) MEC节点选择频率（步级）", [str(i) for i in range(10)], fd, fa, "Selection fraction")
    # (b) expert frequency
    exps = ["small", "medium", "ts", "tm", "large"]
    grouped(axes[0][1], "(b) 专家选择频率（步级）", exps, [(D.get("expert_selection_fractions") or {}).get(e) for e in exps], [(A.get("expert_selection_fractions") or {}).get(e) for e in exps], "Selection fraction")
    # (c) concentration metrics
    cm = ["mec_top1_share", "mec_top3_share", "mec_max_share", "mec_hhi", "mec_entropy_norm"]
    cm_labels = ["Top1占比", "Top3占比", "最大占比", "HHI", "熵(归一化)"]
    grouped(axes[0][2], "(c) MEC动作集中度", cm_labels, [D.get(k) for k in cm], [A.get(k) for k in cm], "Value (0–1)", rot=20)
    # (d)-(f) per node power/bw/service latency
    def node_vals(b, key):
        return [(next((x for x in (b.get("by_mec_node") or []) if x["mec_node"] == i), {}) or {}).get(key) for i in range(10)]
    grouped(axes[1][0], "(d) MEC节点平均发射功率", [f"M{i}" for i in range(10)], node_vals(D, "mean_selected_power_w"), node_vals(A, "mean_selected_power_w"), "Mean P (W)")
    grouped(axes[1][1], "(e) MEC节点平均带宽", [f"M{i}" for i in range(10)], node_vals(D, "mean_selected_bandwidth_mhz"), node_vals(A, "mean_selected_bandwidth_mhz"), "Mean B (MHz)")
    grouped(axes[1][2], "(f) MEC节点平均服务时延", [f"M{i}" for i in range(10)], node_vals(D, "mean_selected_service_latency_ms"), node_vals(A, "mean_selected_service_latency_ms"), "Mean Service Latency (ms)")
    fig.suptitle("Figure 10. DDPG 与 DDPG-A MEC关联行为与逐节点资源诊断")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 10", "fig10_ddpg_vs_ddpg_a_behavior", [csv10])


def fig11(vm, par):
    keys = ALGOS7
    rows = [{"algorithm": a, "Algorithm": LAB[a], "success_avg_single_step_latency_ms": float(vm[a]["success_avg_single_step_latency_ms"]),
             "sr_pct": float(vm[a]["sr_pct"]), "sle": float(vm[a]["sle"]), "avg_reward": float(vm[a]["avg_reward"]),
             "checkpoint_episode": int(float(vm[a]["checkpoint_episode"])),
             "pareto_non_dominated": bool(str(next((x for x in (par.get("rows") or []) if x["algorithm"] == a), {}).get("pareto_non_dominated", False)))} for a in keys]
    csv11 = wcsv("fig11_seven_algo_double_objective_scatter_source.csv", rows)
    fig, ax = plt.subplots(figsize=(13.2, 9.2))
    xs = [r["success_avg_single_step_latency_ms"] for r in rows]; ys = [r["sr_pct"] for r in rows]
    xmin, xmax = min(xs), max(xs); ymin, ymax = min(ys), max(ys); xpad = max((xmax - xmin) * 0.28, 4.0); ypad = max((ymax - ymin) * 0.28, 2.0)
    xl, xr = xmin - xpad, xmax + xpad; yl, yr = max(0, ymin - ypad), min(100, ymax + ypad)
    ax.add_patch(plt.Rectangle((xl, (yl + yr) / 2), (xl + xr) / 2 - xl, yr - (yl + yr) / 2, facecolor="#E8F5E9", alpha=0.55, edgecolor="none", zorder=0))
    ax.text(xl + (xr - xl) * 0.02, yr - (yr - yl) * 0.04, "左上角更优区域\n（更低成功单步时延 × 更高SR）", fontsize=10, color="#2E7D32", va="top")
    placed = []  # estimated data boxes for collision avoidance
    def box_estimate(x, y, off, ha, va):
        # rough data-coordinate box size based on axis span
        w = (xr - xl) * 0.20; h = (yr - yl) * 0.105
        # convert offset points to data: 72 dpi, axes width approx 11in, height 7.5in
        dx = off[0] / 72.0 / 11.0 * (xr - xl); dy = off[1] / 72.0 / 7.5 * (yr - yl)
        cx = x + dx; cy = y + dy
        if ha == "right": x0, x1 = cx - w, cx
        elif ha == "center": x0, x1 = cx - w / 2, cx + w / 2
        else: x0, x1 = cx, cx + w
        if va == "top": y0, y1 = cy - h, cy
        elif va == "bottom": y0, y1 = cy, cy + h
        else: y0, y1 = cy - h / 2, cy + h / 2
        return (x0, y0, x1, y1)
    def overlap(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
    # place labels: DDPG & DDPG-A first
    order = ["ddpg_a", "ddpg", "dqn_branch", "ddqn_branch", "ppo", "sac_hybrid", "td3"]
    candidates = [((12, 10), "left", "bottom"), ((12, -44), "left", "top"), ((-12, 10), "right", "bottom"), ((-12, -44), "right", "top"),
                  ((12, -18), "left", "center"), ((-12, -18), "right", "center"), ((0, 20), "center", "bottom"), ((0, -64), "center", "top")]
    for a in order:
        r = next(x for x in rows if x["algorithm"] == a)
        x, y = r["success_avg_single_step_latency_ms"], r["sr_pct"]
        is_nd = r["pareto_non_dominated"]
        marker = "*" if a == "ddpg_a" else ("D" if a == "ddpg" else "o")
        size = 300 if a == "ddpg_a" else (200 if a == "ddpg" else 160)
        edge = "black" if (a in ("ddpg_a", "ddpg") or is_nd) else "white"
        lw = 2.0 if a in ("ddpg_a", "ddpg") else (1.6 if is_nd else 1.0)
        ax.scatter([x], [y], s=size, marker=marker, color=COL[a], zorder=6, edgecolor=edge, linewidth=lw, label=(f"{LAB[a]}（Pareto非支配）" if is_nd else LAB[a]))
        best = None
        for off, ha, va in candidates:
            bb = box_estimate(x, y, off, ha, va)
            # keep inside axes
            if bb[0] < xl or bb[2] > xr or bb[1] < yl or bb[3] > yr: continue
            if any(overlap(bb, pb) for pb in placed): continue
            best = (off, ha, va, bb); break
        if best is None: best = ((12, 10), "left", "bottom", box_estimate(x, y, (12, 10), "left", "bottom"))
        off, ha, va, bb = best; placed.append(bb)
        ax.annotate(f"{LAB[a]}\nSR={y:.2f}%  时延={x:.2f} ms\nSLE={r['sle']:.4f}" + ("  ★Pareto" if is_nd else ""),
                    (x, y), textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=8.3, color="#222222",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COL[a], alpha=0.9, lw=1.1))
    # mark pareto frontier visually? non-dominated labels included; legend
    style(ax, "Figure 11. 七算法 SR–成功单步时延双目标权衡散点图（标注SLE；★/黑色边框为Pareto非支配点）", "成功任务平均单步时延 (ms)", "SR (%)")
    ax.set_xlim(xl, xr); ax.set_ylim(yl, yr); ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=1)
    fig.tight_layout(); save_fig(fig, "Figure 11", "fig11_seven_algo_double_objective_scatter", [csv11])


def main():
    dc.ensure_dirs(); setup()
    vm, curves, dev6, beh, par, cand = load_all()
    fig1_2_3(curves, vm)
    fig4_5(dev6, vm)
    fig6_7(vm)
    fig8_9(vm)
    fig10(beh)
    fig11(vm, par)
    dc.write_json_atomic(dc.PLOTS / "figures_manifest.json", {"time": dc.now_bjt(), "experiment": dc.EXP, "figures": MAN, "dpi": 300, "colors": COL,
                                                             "note": "All figures PNG 300dpi + PDF + source CSV + preserved plotting code; solid lines, no fitting/smoothing/interpolation."})
    print(json.dumps({"ok": True, "figures": [m["figure"] for m in MAN], "dir": str(dc.PLOTS)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
