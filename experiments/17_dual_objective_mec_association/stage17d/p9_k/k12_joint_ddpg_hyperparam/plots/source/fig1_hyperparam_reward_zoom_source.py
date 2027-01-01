#!/usr/bin/env python3
"""Figures 1-9 for K12-Joint-DDPG-Hyperparam (PNG>=300dpi + PDF + source CSV + plot code + manifest)."""
from __future__ import annotations
import csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALL = hc.ALL_GROUPS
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
    hc.PLOTS.mkdir(parents=True, exist_ok=True); hc.SRC.mkdir(parents=True, exist_ok=True)
    png = hc.PLOTS / f"{stem}.png"; pdf = hc.PLOTS / f"{stem}.pdf"; py = hc.SRC / f"{stem}_source.py"; cpy = hc.SRC / "h_plots.py"
    fig.savefig(png, dpi=300, facecolor="white"); fig.savefig(pdf, facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__, py); shutil.copyfile(__file__, cpy)
    MAN.append({"figure": figid, "stem": stem, "png": str(png), "pdf": str(pdf), "source_csv": [str(x) for x in csvs], "source_script": str(py), "dpi": 300, "time": hc.now_bjt()})


def wcsv(name, rows, fields=None):
    p = hc.SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()), extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else: p.write_text("", encoding="utf-8")
    return p


def read_csv_gz(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []


def fnum(v, default=None):
    try:
        if v is None or v == "": return default
        x = float(v); return x if math.isfinite(x) else default
    except Exception: return default


def load_data():
    roll = {g: {W: read_csv_gz(hc.TRAINING / f"rolling_m{W}_{g}.csv.gz") for W in (100, 150, 200)} for g in ALL}
    per = {}
    for g in ALL:
        rows = read_csv_gz(hc.TRAINING / f"per_episode_{g}.csv.gz")
        per[g] = rows
    diag = {g: hc.read_json(hc.TRAINING / f"diagnostics_{g}.json", {}) or {} for g in ALL}
    conv = hc.read_json(hc.TRAINING / "convergence_efficiency_all_groups.json", {}) or {}
    inter = hc.read_json(hc.TRAINING / "interaction_analysis.json", {}) or {}
    return roll, per, diag, conv, inter


def rolling_res(rows, W, key):
    xs = []; ys = []
    vals = [fnum(r.get(key)) for r in rows]
    for i in range(W - 1, len(rows)):
        win = [v for v in vals[i - W + 1:i + 1] if v is not None]
        if win:
            xs.append(int(float(rows[i]["episode"]))); ys.append(float(np.mean(win)))
    return xs, ys


def fig1(roll):
    rows_csv = []
    for g in ALL:
        for W in (100, 150, 200):
            for r in roll[g][W]:
                rows_csv.append({"group": g, "Group": hc.LABELS[g], "window": f"M{W}", "episode": int(float(r["episode"])), "reward_mean": float(r["reward_mean"])})
    csvp = wcsv("fig1_hyperparam_reward_curves_source.csv", rows_csv)
    allr = [r["reward_mean"] for r in rows_csv if r["reward_mean"] is not None]
    lo = max(0.0, math.floor((min(allr) - 0.01) * 100) / 100); hi = min(1.0, math.ceil((max(allr) + 0.01) * 100) / 100)
    def build(ylim, tag, figid, stem, note):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        for ci, W in enumerate((100, 150, 200)):
            ax = axes[ci]
            for g in ALL:
                rr = roll[g][W]; xs = [int(float(r["episode"])) for r in rr]; ys = [float(r["reward_mean"]) for r in rr]
                ax.plot(xs, ys, color=hc.COLORS[g], linewidth=2.2, linestyle="-", label=hc.LABELS[g])
            style(ax, f"({chr(97 + ci)}) Reward M{W}", "Episode", "Reward"); ax.set_xlim(0, 6000); ax.set_ylim(*ylim); ax.legend(frameon=False, loc="best")
        fig.suptitle(f"Figure 1{tag}. 四组DDPG奖励收敛曲线（M100/M150/M200；{note}）")
        fig.tight_layout(rect=[0, 0, 1, 0.93]); save_fig(fig, figid, stem, [csvp])
    build((0.5, 0.9), "", "Figure 1", "fig1_hyperparam_reward_05_09", "纵坐标0.5–0.9")
    build((lo, hi), " (zoom)", "Figure 1 (zoom)", "fig1_hyperparam_reward_zoom", "真实数据范围统一放大")


def fig2(roll):
    rows_csv = []
    for g in ALL:
        for W in (100, 200):
            for r in roll[g][W]:
                rows_csv.append({"group": g, "Group": hc.LABELS[g], "window": f"M{W}", "episode": int(float(r["episode"])), "reward_mean": float(r["reward_mean"]),
                                 "sr": fnum(r.get("sr")), "sr_pct": fnum(r.get("sr_pct")), "success_single_step_latency_ms": fnum(r.get("success_single_step_latency_ms"))})
    csvp = wcsv("fig2_hyperparam_three_metrics_source.csv", rows_csv)
    # unified y per metric across M100/M200 all groups
    def vals_for(W, key):
        return [fnum(r.get(key)) for g in ALL for r in roll[g][W] if fnum(r.get(key)) is not None]
    yr = (min(vals_for(100, "reward_mean") + vals_for(200, "reward_mean")), max(vals_for(100, "reward_mean") + vals_for(200, "reward_mean")))
    ysr = (0, 100)
    yl = (min(vals_for(100, "success_single_step_latency_ms") + vals_for(200, "success_single_step_latency_ms")), max(vals_for(100, "success_single_step_latency_ms") + vals_for(200, "success_single_step_latency_ms")))
    yr = (max(0.5, math.floor(yr[0] * 100) / 100), min(0.9, math.ceil(yr[1] * 100) / 100))
    yl = (max(0, math.floor(yl[0] * 0.9)), math.ceil(yl[1] * 1.08))
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
    specs = [("reward_mean", "平均奖励", "Reward", yr, 1.0), ("sr", "成功率", "SR (%)", ysr, 100.0), ("success_single_step_latency_ms", "成功任务平均单步时延", "Latency (ms)", yl, 1.0)]
    for ri, W in enumerate((100, 200)):
        for ci, (key, title, ylab, ylim, scale) in enumerate(specs):
            ax = axes[ri][ci]
            for g in ALL:
                rr = roll[g][W]; xs = []; ys = []
                for r in rr:
                    v = fnum(r.get(key))
                    if v is not None: xs.append(int(float(r["episode"]))); ys.append(v * scale)
                ax.plot(xs, ys, color=hc.COLORS[g], linewidth=2.1, linestyle="-", label=hc.LABELS[g])
            style(ax, f"{'M100' if W == 100 else 'M200'} {title}", "Episode", ylab); ax.set_xlim(0, 6000); ax.set_ylim(*ylim); ax.legend(frameon=False, loc="best", ncol=2, fontsize=7.5)
    fig.suptitle("Figure 2. 四组三指标训练收敛效果（第一行M100，第二行M200；同一指标上下同纵坐标）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 2", "fig2_hyperparam_three_metrics", [csvp])


def fig3(roll):
    rows_csv = []
    for g in ALL:
        for r in roll[g][200]:
            rows_csv.append({"group": g, "Group": hc.LABELS[g], "episode": int(float(r["episode"])), "reward_m200": float(r["reward_mean"])})
    csvp = wcsv("fig3_hyperparam_single_variable_m200_reward_source.csv", rows_csv)
    pairs = [("H0 vs H1: LR5e-5, Batch64 vs 128", ["h0", "h1"], "(a)"), ("H2 vs H3: LR1e-4, Batch64 vs 128", ["h2", "h3"], "(b)"),
             ("H0 vs H2: Batch64, LR5e-5 vs 1e-4", ["h0", "h2"], "(c)"), ("H1 vs H3: Batch128, LR5e-5 vs 1e-4", ["h1", "h3"], "(d)")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    for ax, (title, gs, tag) in zip(axes.flat, pairs):
        for g in gs:
            rr = roll[g][200]; xs = [int(float(r["episode"])) for r in rr]; ys = [float(r["reward_mean"]) for r in rr]
            ax.plot(xs, ys, color=hc.COLORS[g], linewidth=2.2, linestyle="-", label=hc.LABELS[g])
        style(ax, f"{tag} {title}", "Episode", "Reward M200"); ax.set_xlim(0, 6000); ax.set_ylim(0.5, 0.9); ax.legend(frameon=False, loc="best")
    fig.suptitle("Figure 3. Batch Size 与学习率单变量对比（全部使用 M200 奖励曲线，统一纵坐标 0.5–0.9）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 3", "fig3_hyperparam_single_variable_m200_reward", [csvp])


def fig4(per):
    keys = [("mean_power_w", "平均发射功率", "Mean Power (W)", 1.0), ("mean_bandwidth_mhz", "平均带宽", "Mean Bandwidth (MHz)", 1.0), ("joint_sat95", "JointSat95", "JointSat95", 100.0)]
    rows_csv = []
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
    for ri, W in enumerate((100, 200)):
        for ci, (key, title, ylab, scale) in enumerate(keys):
            ax = axes[ri][ci]
            for g in ALL:
                xs, ys = rolling_res(per[g], W, key)
                ys2 = [v * scale for v in ys]
                ax.plot(xs, ys2, color=hc.COLORS[g], linewidth=2.1, linestyle="-", label=hc.LABELS[g])
                for x, y in zip(xs, ys2): rows_csv.append({"group": g, "Group": hc.LABELS[g], "window": f"M{W}", "metric": key, "episode": x, "value": y})
            style(ax, f"{'M100' if W == 100 else 'M200'} {title}", "Episode", ylab); ax.set_xlim(0, 6000); ax.legend(frameon=False, loc="best", ncol=2, fontsize=7.5)
    csvp = wcsv("fig4_hyperparam_resource_convergence_source.csv", rows_csv)
    fig.suptitle("Figure 4. 四组资源分配收敛效果（第一行M100，第二行M200：平均发射功率/平均带宽/JointSat95）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 4", "fig4_hyperparam_resource_convergence", [csvp])


def fig5(per):
    # raw per-episode diagnostics; H0 td_error unavailable -> skip H0 in TD error panel
    specs = [("actor_loss", "Actor loss", "Actor loss", True), ("critic_loss", "Critic loss", "Critic loss", True),
             ("td_error", "TD error (abs mean)", "TD error", False), ("mean_q", "Q value (Mean Q)", "Mean Q", True),
             ("actor_grad_norm", "Actor gradient norm", "Grad norm", True), ("critic_grad_norm", "Critic gradient norm", "Grad norm", True)]
    rows_csv = []
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
    for ax, (key, title, ylab, include_h0_if) in zip(axes.flat, specs):
        for g in ALL:
            xs = []; ys = []
            for r in per[g]:
                v = fnum(r.get(key))
                if v is not None: xs.append(int(float(r["episode"]))); ys.append(v)
            if key == "td_error" and g == "h0" and not ys: continue
            if xs: ax.plot(xs, ys, color=hc.COLORS[g], linewidth=1.5, linestyle="-", label=hc.LABELS[g], alpha=0.9)
            for x, y in zip(xs, ys): rows_csv.append({"group": g, "Group": hc.LABELS[g], "metric": key, "episode": x, "value": y})
        style(ax, title, "Episode", ylab); ax.set_xlim(0, 6000)
        if key == "td_error":
            ax.text(0.02, 0.96, "H0历史未记录TD error（不可用）\n仅展示H1/H2/H3可比记录", transform=ax.transAxes, fontsize=8, va="top", color="#555555")
        ax.legend(frameon=False, loc="best", fontsize=7.5)
    csvp = wcsv("fig5_hyperparam_stability_gradient_diagnostics_source.csv", rows_csv)
    fig.suptitle("Figure 5. 训练稳定性及梯度诊断（原始逐Episode记录，无额外平滑；仅展示具备可比记录的配置）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 5", "fig5_hyperparam_stability_gradient_diagnostics", [csvp])


def fig6(diag, conv):
    conv_map = {(r["group"], r["threshold"]): r for r in (conv.get("rows") or [])}
    metrics = [("reward", "Average Reward", "Average Reward", 6, lambda g: diag[g]["last500"].get("avg_reward")),
               ("sr", "SR (%)", "SR (%)", 2, lambda g: diag[g]["last500"].get("sr_pct")),
               ("lat", "成功任务平均单步时延", "Latency (ms)", 2, lambda g: diag[g]["last500"].get("success_avg_single_step_latency_ms")),
               ("sle", "SLE_train", "SLE_train", 4, lambda g: diag[g]["last500"].get("sle_train")),
               ("m200std", "最后1000轮奖励M200标准差", "M200 std (last1000)", 6, lambda g: diag[g]["last500"].get("M200_std_last1000")),
               ("stable75", "稳定达到0.75奖励所需Episode", "Episode (stable 200-window)", 0, lambda g: (conv_map.get((g, 0.75)) or {}).get("stable_200_episode_start"))]
    rows_csv = []; fig, axes = plt.subplots(2, 3, figsize=(19, 10.8))
    for ax, (key, title, ylab, nd, fn) in zip(axes.flat, metrics):
        vals = [fn(g) for g in ALL]; plot_vals = [float(v) if v is not None else 0.0 for v in vals]
        for i, g in enumerate(ALL): ax.bar(i, plot_vals[i], color=hc.COLORS[g], width=0.62)
        for i, g in enumerate(ALL):
            v = vals[i]; lab = "未达到" if v is None else (f"{v:.{nd}f}" if nd > 0 else f"{int(round(v))}")
            ax.text(i, plot_vals[i], lab, ha="center", va="bottom", fontsize=9 if len(lab) < 10 else 8)
        style(ax, title, "", ylab); ax.set_xticks(range(4)); ax.set_xticklabels([hc.LABELS[g] for g in ALL], rotation=12, ha="right"); ax.set_ylim(bottom=0)
        for i, g in enumerate(ALL): rows_csv.append({"group": g, "Group": hc.LABELS[g], "metric": key, "value": vals[i]})
    csvp = wcsv("fig6_hyperparam_last500_core_bars_source.csv", rows_csv)
    fig.suptitle("Figure 6. 四组最后500轮核心指标对比（柱形由0开始，数值标注；未达到阈值明确标注）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 6", "fig6_hyperparam_last500_core_bars", [csvp])


def fig7(win):
    rows_csv = []
    for r in win:
        rows_csv.append({"group": r["group"], "Group": r["Group"], "window": r["window"], "avg_reward": r.get("avg_reward"), "sr_pct": r.get("sr_pct"),
                         "success_avg_single_step_latency_ms": r.get("success_avg_single_step_latency_ms")})
    csvp = wcsv("fig7_hyperparam_per500_windows_source.csv", rows_csv)
    wins = [r["window"] for r in win if r["group"] == "h0"]
    x = np.arange(len(wins)); labels = [w.replace("-", "–") for w in wins]
    specs = [("avg_reward", "每500轮原始平均奖励", "Average Reward", 1.0), ("sr_pct", "每500轮成功率", "SR (%)", 1.0), ("success_avg_single_step_latency_ms", "每500轮成功任务平均单步时延", "Latency (ms)", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0))
    for ax, (key, title, ylab, sc) in zip(axes, specs):
        for g in ALL:
            rr = sorted([r for r in win if r["group"] == g], key=lambda r: wins.index(r["window"]))
            ys = [fnum(r.get(key)) for r in rr]
            ax.plot(x, ys, color=hc.COLORS[g], linewidth=2.1, linestyle="-", marker="o", markersize=4, label=hc.LABELS[g])
        style(ax, title, "每500轮训练窗口", ylab); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8); ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Figure 7. 每500轮分阶段表现（12个连续训练窗口）")
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save_fig(fig, "Figure 7", "fig7_hyperparam_per500_windows", [csvp])


def fig8(conv):
    rows = conv.get("rows") or []
    thrs = [0.70, 0.75, 0.78, 0.79, 0.80]
    specs = [("first_episode", "(a) 达到阈值所需Episode（首次达到）", "Episode"), ("first_global_step", "(b) 环境交互步数（首次达到）", "Environment interaction steps"), ("first_elapsed_sec", "(c) 实际训练时间（首次达到）", "Training elapsed time (s)")]
    rows_csv = []
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    for ax, (key, title, ylab) in zip(axes, specs):
        for g in ALL:
            xs = []; ys = []
            for t in thrs:
                r = next((r for r in rows if r["group"] == g and abs(float(r["threshold"]) - t) < 1e-9), None)
                v = fnum(r.get(key)) if r else None
                xs.append(t); ys.append(v)
            xs_a = np.array(xs, dtype=float); ys_a = np.array([np.nan if v is None else float(v) for v in ys], dtype=float)
            ax.plot(xs_a, ys_a, color=hc.COLORS[g], linewidth=2.1, linestyle="-", marker="o", markersize=6, label=hc.LABELS[g])
            for t, v in zip(xs, ys):
                if v is None:
                    ax.annotate("未达到", (t, 0), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5, color=hc.COLORS[g], rotation=90)
                rows_csv.append({"group": g, "Group": hc.LABELS[g], "threshold": t, "metric": key, "value": v})
        style(ax, title, "Reward threshold (M200)", ylab); ax.set_xticks(thrs); ax.set_xticklabels([f"{t:.2f}" for t in thrs]); ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    csvp = wcsv("fig8_hyperparam_convergence_efficiency_source.csv", rows_csv)
    fig.suptitle("Figure 8. 收敛效率比较（达到各M200奖励阈值所需Episode/环境交互步数/实际训练时间；未达到明确标注）")
    fig.tight_layout(rect=[0, 0, 1, 0.93]); save_fig(fig, "Figure 8", "fig8_hyperparam_convergence_efficiency", [csvp])


def fig9(diag):
    metrics = [("last500_reward", "(a) 最后500轮训练奖励", "Average Reward", lambda g: diag[g]["last500"].get("avg_reward"), 4),
               ("sr_pct", "(b) SR (%)", "SR (%)", lambda g: diag[g]["last500"].get("sr_pct"), 2),
               ("lat", "(c) 成功任务平均单步时延", "Latency (ms)", lambda g: diag[g]["last500"].get("success_avg_single_step_latency_ms"), 2),
               ("sle", "(d) SLE_train", "SLE_train", lambda g: diag[g]["last500"].get("sle_train"), 4)]
    rows_csv = []; fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    for ax, (key, title, ylab, fn, nd) in zip(axes.flat, metrics):
        # LR 5e-5 line: H0(batch64) -> H1(batch128), line color H0/H1 scheme: use deep blue line, markers in group colors
        v5 = [fn("h0"), fn("h1")]; v1 = [fn("h2"), fn("h3")]
        ax.plot([64, 128], v5, color=hc.COLORS["h0"], linewidth=2.2, linestyle="-", marker="o", markersize=8, label="固定学习率 5e-5 (H0→H1)")
        ax.plot([64, 128], v1, color=hc.COLORS["h2"], linewidth=2.2, linestyle="-", marker="s", markersize=8, label="固定学习率 1e-4 (H2→H3)")
        for g, xpos, yv in (("h0", 64, v5[0]), ("h1", 128, v5[1]), ("h2", 64, v1[0]), ("h3", 128, v1[1])):
            ax.scatter([xpos], [yv], s=120, color=hc.COLORS[g], edgecolor="black", linewidth=0.8, zorder=6, label=None)
            ax.annotate(f"{hc.SHORT[g]}={yv:.{nd}f}", (xpos, yv), textcoords="offset points", xytext=(10, 8 if g in ("h0", "h2") else -16), ha="left", fontsize=8.5, color=hc.COLORS[g])
            rows_csv.append({"group": g, "Group": hc.LABELS[g], "metric": key, "batch_size": xpos, "fixed_lr": 5e-5 if g in ("h0", "h1") else 1e-4, "value": yv})
        style(ax, title, "Batch Size", ylab); ax.set_xticks([64, 128]); ax.set_xticklabels(["64", "128"]); ax.set_xlim(48, 144); ax.legend(frameon=False, fontsize=8, loc="best")
    csvp = wcsv("fig9_hyperparam_interaction_analysis_source.csv", rows_csv)
    fig.suptitle("Figure 9. Batch Size × 学习率 2×2 交互作用分析（H0/H1/H2/H3 末500轮指标，单seed描述性分析）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 9", "fig9_hyperparam_interaction_analysis", [csvp])


def main():
    hc.ensure_dirs(); setup()
    roll, per, diag, conv, inter = load_data()
    fig1(roll)
    fig2(roll)
    fig3(roll)
    fig4(per)
    fig5(per)
    fig6(diag, conv)
    win = hc.load_csv(hc.TRAINING / "window_metrics_all_groups.csv")
    fig7(win)
    fig8(conv)
    fig9(diag)
    hc.write_json_atomic(hc.PLOTS / "figures_manifest.json", {"time": hc.now_bjt(), "experiment": hc.EXP, "figures": MAN, "dpi": 300, "colors": hc.COLORS,
                                                             "note": "All figures PNG 300dpi + PDF + source CSV + preserved plotting code; solid lines, no fitting/smoothing/interpolation."})
    print(json.dumps({"ok": True, "figures": [m["figure"] for m in MAN], "dir": str(hc.PLOTS)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
