#!/usr/bin/env python3
"""Figures 1-8 for K12-Joint-DDPG-Improve (H2 vs DDPG-C vs DDPG-D; PNG 300dpi + PDF + source CSV + code + manifest)."""
from __future__ import annotations
import csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALL = jc.ALL_GROUPS
COL = jc.COLORS
LAB = jc.LABELS
MAN = []


def setup():
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"], "font.family": "sans-serif",
                         "axes.unicode_minus": False, "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.7, "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11.5, "legend.fontsize": 9.5, "figure.titlesize": 15,
                         "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white", "lines.solid_capstyle": "round"})


def style(ax, title="", xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.95)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_linewidth(1.0)
    if title: ax.set_title(title, fontsize=12.5)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.tick_params(labelsize=10)


def save_fig(fig, figid, stem, csvs, note=""):
    jc.PLOTS.mkdir(parents=True, exist_ok=True); jc.SRC.mkdir(parents=True, exist_ok=True)
    png = jc.PLOTS / f"{stem}.png"; pdf = jc.PLOTS / f"{stem}.pdf"; py = jc.SRC / f"{stem}_source.py"; cpy = jc.SRC / "i_plots.py"
    fig.savefig(png, dpi=320, facecolor="white"); fig.savefig(pdf, facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__, py); shutil.copyfile(__file__, cpy)
    MAN.append({"figure": figid, "stem": stem, "png": str(png), "pdf": str(pdf), "source_csv": [str(x) for x in csvs], "source_script": str(py), "dpi": 320, "note": note, "time": jc.now_bjt()})


def wcsv(name, rows, fields=None):
    p = jc.SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        if fields is None:
            fields = []
            for r in rows:
                for k in r.keys():
                    if k not in fields: fields.append(k)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else: p.write_text("", encoding="utf-8")
    return p


def read_gz(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []


def fnum(v, d=None):
    try:
        if v in (None, "", "None"): return d
        x = float(v); return x if math.isfinite(x) else d
    except Exception: return d


def load_data():
    roll = {g: {W: read_gz(jc.TRAINING / f"rolling_m{W}_{g}.csv.gz") for W in (100, 150, 200)} for g in ALL}
    per = {g: jc.load_csv(jc.TRAINING / f"per_episode_{g}.csv.gz") for g in ALL}
    uni = jc.read_json(jc.TRAINING / "unified_summary.json", {}) or {}
    return roll, per, uni


def fig1(roll):
    rows_csv = []
    for g in ALL:
        for W in (100, 150, 200):
            for r in roll[g][W]:
                rows_csv.append({"group": g, "Group": LAB[g], "window": f"M{W}", "episode": int(float(r["episode"])), "reward_mean": float(r["reward_mean"])})
    csvp = wcsv("fig1_reward_full_range_source.csv", rows_csv)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    for ci, W in enumerate((100, 150, 200)):
        ax = axes[ci]
        for g in ALL:
            rr = roll[g][W]; xs = [int(float(r["episode"])) for r in rr]; ys = [float(r["reward_mean"]) for r in rr]
            ax.plot(xs, ys, color=COL[g], linewidth=2.6, linestyle="-", label=LAB[g])
        style(ax, f"({chr(97+ci)}) Reward M{W}", "Episode", "Reward"); ax.set_xlim(0, 6000); ax.set_ylim(0.5, 0.85); ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Figure 1. H2 / DDPG-C / DDPG-D 训练奖励收敛曲线（M100/M150/M200，完整纵坐标0.5–0.85）")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save_fig(fig, "Figure 1", "fig1_reward_m100_m150_m200", [csvp])


def fig2(roll):
    rows_csv = []
    for g in ALL:
        for W in (100, 150, 200):
            for r in roll[g][W]:
                rows_csv.append({"group": g, "Group": LAB[g], "window": f"M{W}", "episode": int(float(r["episode"])), "reward_mean": float(r["reward_mean"])})
    csvp = wcsv("fig2_reward_zoom_source.csv", rows_csv)
    allv = [r["reward_mean"] for r in rows_csv]
    lo = max(0.0, math.floor((min(allv) - 0.004) * 1000) / 1000.0); hi = min(1.0, math.ceil((max(allv) + 0.004) * 1000) / 1000.0)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    for ci, W in enumerate((100, 150, 200)):
        ax = axes[ci]
        for g in ALL:
            rr = roll[g][W]; xs = [int(float(r["episode"])) for r in rr]; ys = [float(r["reward_mean"]) for r in rr]
            ax.plot(xs, ys, color=COL[g], linewidth=2.6, linestyle="-", label=LAB[g])
        style(ax, f"({chr(97+ci)}) Reward M{W}（纵坐标局部放大）", "Episode", "Reward"); ax.set_xlim(0, 6000); ax.set_ylim(lo, hi)
        ax.text(0.015, 0.97, f"局部放大纵坐标 {lo:.3f}–{hi:.3f}（非全范围，完整范围见 Figure 1）\n横坐标完整0–6000，原始滑动窗口", transform=ax.transAxes, va="top", fontsize=8.8, color="#444444", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Figure 2. 奖励曲线局部放大（M100/M150/M200；纵坐标按真实数据范围放大，明确标注非替代 Figure 1）")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save_fig(fig, "Figure 2", "fig2_reward_zoom_late", [csvp], note="y-axis zoomed to actual data range; full range in Figure 1")


def fig3(roll):
    rows_csv = []
    for g in ALL:
        for W in (100, 200):
            for r in roll[g][W]:
                rows_csv.append({"group": g, "Group": LAB[g], "window": f"M{W}", "episode": int(float(r["episode"])), "reward_mean": float(r["reward_mean"]),
                                 "sr_pct": fnum(r.get("sr_pct")), "success_single_step_latency_ms": fnum(r.get("success_single_step_latency_ms"))})
    csvp = wcsv("fig3_three_metrics_m100_m200_source.csv", rows_csv)
    specs = [("reward_mean", "平均奖励", "Reward", 1.0), ("sr_pct", "成功率", "SR (%)", 1.0), ("success_single_step_latency_ms", "成功任务平均单步时延", "Latency (ms)", 1.0)]
    # unified y per column across M100 & M200 and all groups
    ylims = {}
    for key, _, _, sc in specs:
        vals = [fnum(r.get(key)) for r in rows_csv if fnum(r.get(key)) is not None]
        if key == "reward_mean": ylims[key] = (max(0.5, math.floor(min(vals) * 100) / 100 - 0.01), min(0.9, math.ceil(max(vals) * 100) / 100 + 0.01))
        elif key == "sr_pct": ylims[key] = (0, 100)
        else: ylims[key] = (max(0, math.floor(min(vals) * 0.9)), math.ceil(max(vals) * 1.08))
    fig, axes = plt.subplots(2, 3, figsize=(20, 11.2))
    for ri, W in enumerate((100, 200)):
        for ci, (key, title, ylab, sc) in enumerate(specs):
            ax = axes[ri][ci]
            for g in ALL:
                rr = roll[g][W]; xs = []; ys = []
                for r in rr:
                    v = fnum(r.get(key))
                    if v is not None: xs.append(int(float(r["episode"]))); ys.append(v * sc)
                ax.plot(xs, ys, color=COL[g], linewidth=2.4, linestyle="-", label=LAB[g])
            style(ax, f"{'M100' if W == 100 else 'M200'} {title}", "Episode", ylab); ax.set_xlim(0, 6000); ax.set_ylim(*ylims[key]); ax.legend(frameon=False, loc="best")
    fig.suptitle("Figure 3. 三指标训练收敛效果（第一行M100，第二行M200；各列上下同纵坐标）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 3", "fig3_three_metrics_m100_m200", [csvp])


def fig4(uni):
    l5 = uni.get("last500", {})
    specs = [("avg_reward", "Average Reward", "Average Reward", 6), ("sr_pct", "SR (%)", "SR (%)", 2),
             ("success_avg_single_step_latency_ms", "成功任务平均单步时延", "Latency (ms)", 2), ("sle_train", "SLE_train", "SLE_train", 4)]
    rows_csv = []; fig, axes = plt.subplots(2, 2, figsize=(16, 11.2))
    for ax, (key, title, ylab, nd) in zip(axes.flat, specs):
        vals = [fnum(l5.get(g, {}).get(key)) for g in ALL]
        xs = np.arange(3); bars = ax.bar(xs, [v if v is not None else 0.0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
        for i, (g, v) in enumerate(zip(ALL, vals)):
            lab = f"{v:.{nd}f}" if v is not None else "—"
            ax.text(i, (v if v is not None else 0) * 1.015, lab, ha="center", va="bottom", fontsize=11)
            rows_csv.append({"group": g, "Group": LAB[g], "metric": key, "value": v})
        style(ax, title, "", ylab); ax.set_xticks(xs); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right")
        ymax = max([v for v in vals if v is not None] or [1.0]); ax.set_ylim(0, ymax * 1.15); ax.set_ylim(bottom=0)
    csvp = wcsv("fig4_last500_core_bars_source.csv", rows_csv)
    fig.suptitle("Figure 4. 最后500轮核心指标对比（H2 vs DDPG-C vs DDPG-D；柱形从0开始，标注具体数值）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 4", "fig4_last500_core_bars", [csvp])


def fig5(uni):
    l5 = uni.get("last500", {})
    specs = [("mean_power_w", "平均发射功率", "Mean Power (W)", 6), ("mean_bandwidth_mhz", "平均带宽", "Mean Bandwidth (MHz)", 4),
             ("joint_sat95", "JointSat95", "JointSat95", 4), ("mean_energy_j", "平均任务能耗", "Mean Task Energy (J)", 2)]
    rows_csv = []; fig, axes = plt.subplots(2, 2, figsize=(16, 11.2))
    for ax, (key, title, ylab, nd) in zip(axes.flat, specs):
        vals = [fnum(l5.get(g, {}).get(key)) for g in ALL]
        ax.bar(np.arange(3), [v if v is not None else 0.0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
        for i, (g, v) in enumerate(zip(ALL, vals)):
            ax.text(i, (v if v is not None else 0) * 1.01, (f"{v:.{nd}f}" if v is not None else "—"), ha="center", va="bottom", fontsize=10.5)
            rows_csv.append({"group": g, "Group": LAB[g], "metric": key, "value": v})
        style(ax, title, "", ylab); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right")
        ymax = max([v for v in vals if v is not None] or [1.0]); ax.set_ylim(0, ymax * 1.15)
    csvp = wcsv("fig5_resource_energy_source.csv", rows_csv)
    fig.suptitle("Figure 5. 资源分配与能耗对比（最后500轮：平均功率/平均带宽/JointSat95/平均任务能耗）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 5", "fig5_resource_energy", [csvp])


def fig6(uni):
    cw_all = uni.get("c_diagnostics_windows", []) or []
    epw = sorted([w for w in cw_all if str(w.get("window", "")).startswith("Ep")], key=lambda w: int(str(w["window"]).split("-")[0].replace("Ep", "")))
    l5w = [w for w in cw_all if w.get("window") == "last500"]
    cw = epw + l5w
    l5 = uni.get("last500", {})
    beh = uni.get("behavior_last500", {}) or {}
    rows_csv = []
    # panels a/b: per-window C diagnostics (6 windows + last500)
    labels = [w["window"].replace("Ep", "").replace("full_6000", "full").replace("last500", "Last500") for w in cw]
    x = np.arange(len(cw))
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5))
    ax = axes[0][0]
    va_all = [fnum(w.get("c_same_expert_selected_is_min_latency_rate_all")) for w in cw]
    va_ge2 = [fnum(w.get("c_same_expert_selected_is_min_latency_rate_ge2")) for w in cw]
    ax.plot(x, va_all, color=COL["ddpg_c"], linewidth=2.6, marker="o", markersize=6, label="DDPG-C 全部服务步")
    ax.plot(x, va_ge2, color="#66BB6A", linewidth=2.3, linestyle="--", marker="s", markersize=5, label="DDPG-C 仅 n_eff>=2")
    ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.5, label="随机/同专家二选一参考 0.5")
    style(ax, "(a) 同专家最低时延节点选择率", "训练窗口（每1000轮）", "选择率"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.set_ylim(0, 1); ax.legend(frameon=False, loc="best", fontsize=8.8)
    ax.text(0.01, 0.02, "注：H2步骤日志缺全节点条件下界/距离，无法精确复算同专家指标；H2对比见(c)(d)", transform=ax.transAxes, fontsize=7.8, color="#555555")
    for w in cw:
        rows_csv.append({"panel": "a_min_latency_rate", "window": w.get("window"), "metric": "all", "value": w.get("c_same_expert_selected_is_min_latency_rate_all")})
        rows_csv.append({"panel": "a_min_latency_rate", "window": w.get("window"), "metric": "ge2", "value": w.get("c_same_expert_selected_is_min_latency_rate_ge2")})
        rows_csv.append({"panel": "b_regret_ms", "window": w.get("window"), "metric": "all", "value": w.get("c_same_expert_latency_regret_ms_mean_all")})
        rows_csv.append({"panel": "b_regret_ms", "window": w.get("window"), "metric": "ge2", "value": w.get("c_same_expert_latency_regret_ms_mean_ge2")})
    ax = axes[0][1]
    ra = [fnum(w.get("c_same_expert_latency_regret_ms_mean_all")) for w in cw]; rg = [fnum(w.get("c_same_expert_latency_regret_ms_mean_ge2")) for w in cw]
    ax.plot(x, ra, color=COL["ddpg_c"], linewidth=2.6, marker="o", markersize=6, label="DDPG-C 全部服务步")
    ax.plot(x, rg, color="#66BB6A", linewidth=2.3, linestyle="--", marker="s", markersize=5, label="DDPG-C 仅 n_eff>=2")
    style(ax, "(b) 同专家时延遗憾（实际环境时延模型，固定P/B，无投影混入）", "训练窗口（每1000轮）", "Regret (ms)"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.legend(frameon=False)
    # panel c expert selection distribution last500
    ax = axes[1][0]
    exps = jc.CONFIG["common"]["expert_order"]; xx = np.arange(len(exps)); width = 0.26
    for oi, g in enumerate(ALL):
        vals = []
        for e in exps:
            vals.append(fnum((l5.get(g, {}) or {}).get(f"mean_expert_frac_{e}")))
        # per-expert fraction not in window_metrics; derive from per_episode expert_selection_counts
        ep_rows = jc.load_csv(jc.TRAINING / f"per_episode_{g}.csv.gz")[-500:]
        tot = {e: 0 for e in exps}; alltot = 0
        for r in ep_rows:
            try: d = json.loads(r.get("expert_selection_counts") or "{}")
            except Exception: d = {}
            for e in exps:
                c = int(float(d.get(e, 0) or 0)); tot[e] += c; alltot += c
        vals = [tot[e] / alltot if alltot else 0.0 for e in exps]
        ax.bar(xx + (oi - 1) * width, vals, width=width, color=COL[g], label=LAB[g])
        for xi, v in zip(xx, vals): rows_csv.append({"panel": "c_expert_distribution", "window": "last500", "group": g, "metric": e, "value": v})
    style(ax, "(c) 专家选择分布（最后500轮）", "专家类别", "选择比例"); ax.set_xticks(xx); ax.set_xticklabels(exps); ax.legend(frameon=False)
    # panel d node concentration last500 bars
    ax = axes[1][1]
    metrics = [("mean_max_node_share", "最大节点占比"), ("mean_node_entropy_norm", "节点归一化熵"), ("mean_max_expert_share", "最大专家占比"), ("mean_expert_entropy_norm", "专家归一化熵")]
    xx = np.arange(len(metrics)); width = 0.26
    for oi, g in enumerate(ALL):
        vals = [fnum((l5.get(g, {}) or {}).get(k)) for k, _ in metrics]
        ax.bar(xx + (oi - 1) * width, [v if v is not None else 0.0 for v in vals], width=width, color=COL[g], label=LAB[g])
        for xi, (k, _), v in zip(xx, metrics, vals):
            rows_csv.append({"panel": "d_concentration", "window": "last500", "group": g, "metric": k, "value": v})
            if v is not None: ax.text(xi + (oi - 1) * width, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    style(ax, "(d) MEC节点/专家动作集中度（最后500轮）", "", "指标值 (0–1)"); ax.set_xticks(xx); ax.set_xticklabels([m[1] for m in metrics], rotation=15, ha="right"); ax.set_ylim(0, 1.18); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    csvp = wcsv("fig6_c_diagnostics_source.csv", rows_csv)
    fig.suptitle("Figure 6. DDPG-C 专项诊断（同专家时延选择/遗憾、专家分布、节点动作集中度）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 6", "fig6_ddpg_c_diagnostics", [csvp])


def fig7(uni):
    dw = uni.get("d_gradient_windows", []) or []
    # use the 6 episode windows + last500; exclude full_available/last1000 from plot; full windows retained in CSV/source
    epw = sorted([w for w in dw if str(w.get("window", "")).startswith("Ep")], key=lambda w: int(str(w["window"]).split("-")[0].replace("Ep", "")))
    l5w = [w for w in dw if w.get("window") == "last500"]
    wins = epw + l5w
    if not wins: wins = dw
    labels = [w.get("window", "").replace("Ep", "").replace("last500", "Last500") for w in wins]; x = np.arange(len(wins))
    rows_csv = []
    def series(key):
        return [fnum(w.get(key)) for w in wins]
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5))
    ax = axes[0][0]
    for metric, lab, col in (("shared_conflict_rate", "shared层", "#6A3D9A"), ("mec_conflict_rate", "MEC输出层", "#E67E22"), ("actor_conflict_rate", "全Actor", COL["ddpg_d"])):
        ys = series(metric); ax.plot(x, ys, color=col, linewidth=2.5, marker="o", markersize=6, label=lab)
        for xi, v in zip(x, ys): rows_csv.append({"panel": "a_conflict", "window": wins[xi].get("window"), "metric": metric, "value": v})
    style(ax, "(a) 原始双目标梯度冲突比例（cos(g_nav,g_lat)<0 的更新比例）", "训练阶段", "冲突更新比例"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax = axes[0][1]
    for metric, lab, col in (("shared_projection_rate", "shared层投影", "#6A3D9A"), ("mec_projection_rate", "MEC输出层投影", "#E67E22"), ("actor_projection_any_rate", "任一保护组发生投影", COL["ddpg_d"])):
        ys = series(metric); ax.plot(x, ys, color=col, linewidth=2.5, marker="o", markersize=6, label=lab)
        for xi, v in zip(x, ys): rows_csv.append({"panel": "b_projection", "window": wins[xi].get("window"), "metric": metric, "value": v})
    style(ax, "(b) 实际执行梯度投影比例", "训练阶段", "投影更新比例"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax = axes[1][0]
    for metric, lab, col, ls in (("shared_gradient_norm_nav", "shared g_nav", "#6A3D9A", "-"), ("shared_gradient_norm_lat", "shared g_lat", "#AB47BC", "--"),
                                 ("mec_gradient_norm_nav", "MEC g_nav", "#E67E22", "-"), ("mec_gradient_norm_lat", "MEC g_lat", "#F5B041", "--")):
        ys = series(metric); ys = [v * 1000.0 if v is not None else None for v in ys]
        ax.plot(x, ys, color=col, linewidth=2.3, linestyle=ls, marker="o", markersize=5, label=lab)
        for xi, v in zip(x, ys): rows_csv.append({"panel": "c_grad_norm", "window": wins[xi].get("window"), "metric": metric + "_x1e-3", "value": v})
    style(ax, "(c) 分目标Actor梯度范数（×1e-3）", "训练阶段", "Gradient norm (×1e-3)"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right"); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1][1]
    # projection direction change: cosine before/after with nav for shared & MEC (derived from aggregated norms/dots)
    def cos_before_after(pref):
        out = []
        for w in wins:
            nb = fnum(w.get(pref + "gradient_norm_before_projection")); nf = fnum(w.get(pref + "gradient_norm_after_projection"))
            nn = fnum(w.get(pref + "gradient_norm_nav")); db = fnum(w.get(pref + "dot_before_nav")); da = fnum(w.get(pref + "dot_after_nav"))
            cb = db / (nb * nn + 1e-12) if (nb and nn and db is not None) else None
            ca = da / (nf * nn + 1e-12) if (nf and nn and da is not None) else None
            out.append((cb, ca))
        return out
    for pref, lab, col, ls in (("shared_", "shared", "#6A3D9A", "-"), ("mec_", "MEC", "#E67E22", "-")):
        pa = cos_before_after(pref)
        cb = [p[0] for p in pa]; ca = [p[1] for p in pa]
        ax.plot(x, cb, color=col, linewidth=2.3, linestyle="--", marker="o", markersize=5, label=f"{lab} cos(g_base,g_nav) 投影前")
        ax.plot(x, ca, color=col, linewidth=2.5, linestyle=ls, marker="s", markersize=6, label=f"{lab} cos(g_final,g_nav) 投影后")
        for xi, v in zip(x, cb): rows_csv.append({"panel": "d_direction_change", "window": wins[xi].get("window"), "metric": f"{pref}cos_before_nav", "value": v})
        for xi, v in zip(x, ca): rows_csv.append({"panel": "d_direction_change", "window": wins[xi].get("window"), "metric": f"{pref}cos_after_nav", "value": v})
    ax.axhline(0.0, color="#555555", linewidth=1.0, linestyle=":")
    style(ax, "(d) 投影前后梯度方向变化（与导航梯度余弦；投影后≈0且非负）", "训练阶段", "Cosine similarity with g_nav"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right"); ax.legend(frameon=False, fontsize=7.6, loc="best")
    csvp = wcsv("fig7_d_gradient_diagnostics_source.csv", rows_csv)
    fig.suptitle("Figure 7. DDPG-D 专项诊断（梯度冲突比例、投影比例、分目标梯度范数、投影前后方向变化）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 7", "fig7_ddpg_d_gradient_diagnostics", [csvp])


def fig8(uni):
    eff = uni.get("efficiency", []) or []
    inf = uni.get("inference", {}) or {}
    params = uni.get("params", {}) or {}
    rows_csv = []
    fig, axes = plt.subplots(2, 3, figsize=(20, 11.4))
    # a total elapsed
    ax = axes[0][0]
    vals = []
    for g in ALL:
        e = next((x for x in eff if x.get("group") == g), {}) or {}
        v = fnum(e.get("total_training_elapsed_sec")); vals.append(v)
        rows_csv.append({"panel": "a_total_elapsed_s", "group": g, "value": v})
    ax.bar(np.arange(3), [v or 0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
    for i, v in enumerate(vals): ax.text(i, (v or 0) * 1.01, f"{v:.2f}" if v is not None else "—", ha="center", va="bottom", fontsize=10)
    style(ax, "(a) 训练总耗时 (s)", "", "Elapsed (s)"); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right"); ax.set_ylim(0, max([v for v in vals if v is not None] or [1]) * 1.15)
    # b per1000 elapsed grouped bars
    ax = axes[0][1]
    per = {}
    for g in ALL:
        e = next((x for x in eff if x.get("group") == g), {}) or {}
        try: per[g] = json.loads(e.get("per1000") or "[]")
        except Exception: per[g] = []
    wins = [x["window"] for x in per.get("h2", [])]; xx = np.arange(len(wins)); width = 0.26
    for oi, g in enumerate(ALL):
        ys = [fnum(x.get("elapsed_sec")) for x in per.get(g, [])]
        ax.bar(xx + (oi - 1) * width, [y or 0 for y in ys], width=width, color=COL[g], label=LAB[g])
        for xi, (w, y) in zip(xx, zip(wins, ys)):
            rows_csv.append({"panel": "b_per1000_s", "group": g, "window": w, "value": y})
    style(ax, "(b) 每1000轮训练耗时 (s)", "训练窗口", "Elapsed (s)"); ax.set_xticks(xx); ax.set_xticklabels([w.replace("-", "–") for w in wins], rotation=20, ha="right"); ax.legend(frameon=False, fontsize=8)
    # c actor params
    ax = axes[0][2]
    vals = [fnum((params.get(g, {}) or {}).get("actor_params")) for g in ALL]
    ax.bar(np.arange(3), [v or 0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, (v or 0) * 1.005, f"{int(v):,}" if v is not None else "—", ha="center", va="bottom", fontsize=9.5)
        rows_csv.append({"panel": "c_actor_params", "group": g, "value": v})
    style(ax, "(c) Actor参数量（共同12维Actor）", "", "Parameters"); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right"); ax.set_ylim(0, max([v for v in vals if v is not None] or [1]) * 1.25)
    # d critic params
    ax = axes[1][0]
    vals = [fnum((params.get(g, {}) or {}).get("critic_params")) for g in ALL]
    ax.bar(np.arange(3), [v or 0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, (v or 0) * 1.005, f"{int(v):,}" if v is not None else "—", ha="center", va="bottom", fontsize=9.5)
        rows_csv.append({"panel": "d_critic_params", "group": g, "value": v})
    style(ax, "(d) Critic参数量（H2 JointCritic / C ExpertShared / D Dual）", "", "Parameters"); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right"); ax.set_ylim(0, max([v for v in vals if v is not None] or [1]) * 1.25)
    # e inference pure vs full
    ax = axes[1][1]
    pure = [fnum((inf.get(g, {}) or {}).get("pure_actor_forward", {}).get("mean_ms")) if isinstance(inf.get(g), dict) else None for g in ALL]
    full = [fnum((inf.get(g, {}) or {}).get("full_decision_including_mapping", {}).get("mean_ms")) if isinstance(inf.get(g), dict) else None for g in ALL]
    xx = np.arange(3); width = 0.34
    ax.bar(xx - width / 2, [v or 0 for v in pure], width=width, color=[COL[g] for g in ALL], alpha=0.95, label="纯Actor前向")
    ax.bar(xx + width / 2, [v or 0 for v in full], width=width, color=[COL[g] for g in ALL], alpha=0.55, hatch="//", label="完整决策(含映射)")
    for i, (a, b) in enumerate(zip(pure, full)):
        if a is not None: ax.text(i - width / 2, a * 1.01, f"{a:.4f}", ha="center", va="bottom", fontsize=8)
        if b is not None: ax.text(i + width / 2, b * 1.01, f"{b:.4f}", ha="center", va="bottom", fontsize=8)
        rows_csv.append({"panel": "e_inference_ms", "group": ALL[i], "metric": "pure_actor", "value": a})
        rows_csv.append({"panel": "e_inference_ms", "group": ALL[i], "metric": "full_decision", "value": b})
    style(ax, f"(e) Actor在线推理耗时（batch=1，device={inf.get('h2', {}).get('device', '—') if isinstance(inf.get('h2'), dict) else '—'}，预热200次/测1000次）", "", "Latency (ms/sample)"); ax.set_xticks(xx); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#777777", label="左柱：纯Actor前向"), Patch(facecolor="#777777", alpha=0.55, hatch="//", label="右柱：含候选映射完整决策")], frameon=False, fontsize=8)
    # f convergence efficiency: stable 0.78 ep and normalized AUC/bar? use stable 0.78 start ep or first reach
    ax = axes[1][2]
    conv = uni.get("convergence", {}) or {}; vals = []
    for g in ALL:
        c = next((x for x in (conv.get(g, []) or []) if abs(float(x.get("threshold", -1)) - 0.78) < 1e-9), {}) or {}
        v = fnum(c.get("stable_200_episode_start")); vals.append(v)
        rows_csv.append({"panel": "f_stable_078_ep", "group": g, "value": v, "first_078": c.get("first_episode"), "global_step": c.get("global_step"), "updates": c.get("updates"), "elapsed_sec": c.get("cumulative_elapsed_sec")})
    ax.bar(np.arange(3), [v or 0 for v in vals], color=[COL[g] for g in ALL], width=0.58)
    for i, v in enumerate(vals): ax.text(i, (v or 0) + max([x for x in vals if x is not None] or [1]) * 0.01, (f"{int(v)}" if v is not None else "未达到"), ha="center", va="bottom", fontsize=9.5)
    style(ax, "(f) 收敛效率：稳定达到0.78阈值起始Episode（M200连续200窗口）", "", "Episode"); ax.set_xticks(range(3)); ax.set_xticklabels([LAB[g] for g in ALL], rotation=10, ha="right"); ax.set_ylim(0, max([v for v in vals if v is not None] or [1]) * 1.2)
    csvp = wcsv("fig8_convergence_efficiency_compute_source.csv", rows_csv)
    fig.suptitle("Figure 8. 收敛效率与计算复杂度对比（训练耗时、每1000轮耗时、参数量、在线推理耗时、稳定0.78收敛）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); save_fig(fig, "Figure 8", "fig8_convergence_efficiency_compute", [csvp])


def main():
    jc.ensure_dirs(); setup(); roll, per, uni = load_data()
    if not uni: raise SystemExit("unified_summary.json missing; run i_export all + i_analysis first")
    fig1(roll); fig2(roll); fig3(roll); fig4(uni); fig5(uni); fig6(uni); fig7(uni); fig8(uni)
    jc.write_json_atomic(jc.PLOTS / "figures_manifest.json", {"time": jc.now_bjt(), "experiment": jc.EXP, "figures": MAN, "dpi": 320, "colors": jc.COLORS,
                                                             "note": "Solid lines, no fitting/smoothing/interpolation; complete sliding windows; PNG>=300dpi + PDF + source CSV + code."})
    print(json.dumps({"ok": True, "figures": [m["figure"] for m in MAN], "dir": str(jc.PLOTS)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
