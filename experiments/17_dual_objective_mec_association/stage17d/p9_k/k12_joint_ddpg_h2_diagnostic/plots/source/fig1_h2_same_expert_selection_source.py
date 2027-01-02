#!/usr/bin/env python3
"""Figures 1-8 for K12-Joint-DDPG-H2-Diagnostic (PNG 300dpi + PDF + source CSV + reproducible code + manifest)."""
from __future__ import annotations
import csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COL = dc.COLORS; LAB = dc.LABELS; MAN = []
C_H2 = COL["h2"]; C_C = COL["ddpg_c"]; C_D = COL["ddpg_d"]


def setup():
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"], "font.family": "sans-serif",
                         "axes.unicode_minus": False, "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.7, "font.size": 11,
                         "axes.titlesize": 12.5, "axes.labelsize": 11.5, "legend.fontsize": 9.2, "figure.titlesize": 15,
                         "savefig.bbox": "tight", "lines.solid_capstyle": "round"})


def style(ax, title="", xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.95)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title, fontsize=12.2)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.tick_params(labelsize=10)


def write_csv(path, rows):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if not rows: p.write_text("", encoding="utf-8"); return p
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)
    return p


def savefig(fig, num, stem, csvs, note=""):
    png = dc.PLOTS / f"{stem}.png"; pdf = dc.PLOTS / f"{stem}.pdf"; src = dc.SRC / f"{stem}_source.py"
    fig.savefig(png, dpi=320, facecolor="white"); fig.savefig(pdf, facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__, src); shutil.copyfile(__file__, dc.SRC / "d07_plots.py")
    MAN.append({"figure": f"Figure {num}", "stem": stem, "png": str(png.relative_to(dc.ROOT)), "pdf": str(pdf.relative_to(dc.ROOT)),
                "source_csv": [str(Path(c).relative_to(dc.ROOT)) for c in csvs], "source_script": str(src.relative_to(dc.ROOT)), "dpi": 320, "note": note})


def load_all():
    D = {}
    for k, fn in [("d1", "d1_same_expert_selection.json"), ("d2", "d2_same_expert_regret.json"), ("d3", "d3_critic_q_ranking.json"),
                  ("d4", "d4_cross_expert_actions.json"), ("d5", "d5_counterfactual.json"), ("d6", "d6_ddpg_d_collapse.json")]:
        p = dc.DIAG / fn; D[k] = dc.read_json(p, {}) or {}
    D["supp"] = dc.load_csv(dc.DIAG / "d1_fig1_supplement.csv")
    D["actor_sum"] = {g: dc.read_json(dc.DIAG / f"actor_eval_summary_{g}.json", {}).get("checkpoints", []) for g in dc.GROUPS}
    D["d3_csv"] = dc.load_csv(dc.DIAG / "d6_critic_sensitivity_by_checkpoint.csv")
    D["hist_energy"] = dc.load_csv(dc.DIAG / "d5_delta_energy_hist.csv")
    return D


def fig1(D):
    d1 = D["d1"]["D1"]; d3 = D["d3"]; act = {}
    # actual per-checkpoint preceding 500 episodes from d2 per-episode all
    per = dc.load_csv(dc.DIAG / "d2_per_episode_all_h2.csv.gz")
    rows_csv = []
    ckpts = dc.CHECKPOINTS
    act_hit = []; act_reg = []
    for ck in ckpts:
        lo = max(1, ck - 499); hi = ck
        sub = [r for r in per if lo <= int(float(r["episode"])) <= hi]
        hr = [float(r["hit_rate_ge2"]) for r in sub if r.get("hit_rate_ge2") not in ("", None)]
        rg = [float(r["mean_regret_ms"]) for r in sub if r.get("mean_regret_ms") not in ("", None)]
        ah = float(np.mean(hr)) if hr else None; ar = float(np.mean(rg)) if rg else None
        act_hit.append(ah); act_reg.append(ar)
        rows_csv.append({"series": "actual_training_action_window500_macro", "checkpoint": ck, "hit_rate": ah, "regret_mean_ms": ar})
    det = {c["checkpoint"]: c for c in D["actor_sum"]["h2"]}
    cri = {r["checkpoint"]: r for r in d3.get("checkpoints", [])}
    det_hit = [det[c]["hit_ge2"] for c in ckpts]; det_reg = [det[c]["regret_mean_ge2_ms"] for c in ckpts]
    cri_hit = [cri[c]["critic_highest_q_curve"]["hit_ge2"] for c in ckpts]; cri_reg = [cri[c]["critic_highest_q_curve"]["regret_mean_ge2_ms"] for c in ckpts]
    for c in ckpts:
        rows_csv.append({"series": "deterministic_actor", "checkpoint": c, "hit_rate": det[c]["hit_ge2"], "regret_mean_ms": det[c]["regret_mean_ge2_ms"]})
        rows_csv.append({"series": "critic_highest_q", "checkpoint": c, "hit_rate": cri[c]["critic_highest_q_curve"]["hit_ge2"], "regret_mean_ms": cri[c]["critic_highest_q_curve"]["regret_mean_ge2_ms"]})
    # supplement by expert/gap
    for r in D["supp"]:
        if r.get("panel") in ("by_expert", "by_latency_gap"):
            rows_csv.append({"series": f"{r['panel']}:{r['method']}:{r['category']}", "checkpoint": "", "hit_rate": r.get("hit_rate"), "regret_mean_ms": r.get("regret_mean_ms"), "n_states": r.get("n_states")})
    csvp = write_csv(dc.SRC / "fig1_h2_same_expert_selection_source.csv", rows_csv)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    ax = axes[0][0]
    ax.plot(ckpts, [v * 100 if v is not None else np.nan for v in act_hit], color=C_H2, linewidth=2.2, linestyle=":", marker="v", label="实际训练动作（该checkpoint前500episode宏平均）")
    ax.plot(ckpts, [v * 100 for v in det_hit], color=C_H2, linewidth=2.6, marker="o", label="确定性Actor")
    ax.plot(ckpts, [v * 100 for v in cri_hit], color="#6A3D9A", linewidth=2.6, marker="s", label="Critic最高Q动作")
    style(ax, "(a) 各checkpoint最低时延选择率（n_eff>=2）", "Checkpoint Episode", "选择率 (%)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax = axes[0][1]
    ax.plot(ckpts, act_reg, color=C_H2, linewidth=2.2, linestyle=":", marker="v", label="实际训练动作（前500episode宏平均）")
    ax.plot(ckpts, det_reg, color=C_H2, linewidth=2.6, marker="o", label="确定性Actor")
    ax.plot(ckpts, cri_reg, color="#6A3D9A", linewidth=2.6, marker="s", label="Critic最高Q动作")
    style(ax, "(b) 各checkpoint同专家平均时延遗憾", "Checkpoint Episode", "Regret (ms)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1][0]
    exps = dc.CONFIG["common"]["expert_order"]; xx = np.arange(len(exps)); width = 0.26
    methods = [("actual_training_action", "实际训练动作(full)", C_H2, "o"), ("deterministic_actor_ep6000", "确定性Actor(Ep6000)", "#4F81BD", "s"), ("critic_highest_q_ep6000", "Critic最高Q(Ep6000)", "#6A3D9A", "^")]
    for oi, (m, lab, col, mk) in enumerate(methods):
        vals = [next((float(r["hit_rate"]) * 100 for r in D["supp"] if r.get("panel") == "by_expert" and r.get("method") == m and r.get("category") == e and r.get("hit_rate") not in ("", None)), np.nan) for e in exps]
        ax.bar(xx + (oi - 1) * width, [0 if np.isnan(v) else v for v in vals], width=width, color=col, label=lab)
        for x, v in zip(xx, vals):
            if not np.isnan(v): ax.text(x + (oi - 1) * width, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    style(ax, "(c) 不同专家类型最低时延选择率（n_eff>=2）", "专家类型", "选择率 (%)"); ax.set_xticks(xx); ax.set_xticklabels(exps); ax.set_ylim(0, 115); ax.legend(frameon=False, fontsize=8)
    ax = axes[1][1]
    bins_order = ["0-1ms", "1-3ms", "3-5ms", "5-10ms", "10-20ms", "20-50ms", ">50ms"]; xx = np.arange(len(bins_order))
    for oi, (m, lab, col, mk) in enumerate(methods):
        vals = []
        for b in bins_order:
            v = next((r.get("hit_rate") for r in D["supp"] if r.get("panel") == "by_latency_gap" and r.get("method") == m and r.get("category") == b), None)
            vals.append(float(v) * 100 if v not in (None, "") else np.nan)
        ax.plot(xx, vals, color=col, linewidth=2.3, marker=mk, label=lab)
    style(ax, "(d) 不同候选节点时延差距下的选择率", "同专家候选时延范围(ms)", "选择率 (%)"); ax.set_xticks(xx); ax.set_xticklabels(bins_order, rotation=25, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Figure 1. H2 同专家最低时延选择能力（实际训练动作 / 冻结checkpoint确定性Actor / Critic最高Q动作；n_eff>=2主口径）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 1, "fig1_h2_same_expert_selection", [csvp], "Actual curve uses episode-macro of preceding-500-episode historical actions on own states; deterministic/Critic curves evaluate on common full frozen H2 state set (412,435 states). 3 protocols not mixed per point.")


def fig2(D):
    d1 = D["d1"]; act_sum = D["actor_sum"]; ckpts = dc.CHECKPOINTS; rows = []
    H = {c["checkpoint"]: c for c in act_sum["h2"]}; C = {c["checkpoint"]: c for c in act_sum["ddpg_c"]}
    rowsA = [[H[c]["hit_ge2"] * 100 for c in ckpts], [C[c]["hit_ge2"] * 100 for c in ckpts]]
    rowsB = [[H[c]["regret_mean_ge2_ms"] for c in ckpts], [C[c]["regret_mean_ge2_ms"] for c in ckpts]]
    for i, c in enumerate(ckpts):
        for g, arr, key in (("h2", H, "det"), ("ddpg_c", C, "det")):
            rows.append({"panel": "a_hit", "group": g, "checkpoint": c, "value": arr[c]["hit_ge2"] * 100})
            rows.append({"panel": "b_regret", "group": g, "checkpoint": c, "value": arr[c]["regret_mean_ge2_ms"]})
    h2_l5 = d1["D1"]["windows"]["last500"]; c_l5 = d1["C_A_last500"]["last500_historical_step_diag"]
    rows += [{"panel": "a_hit", "group": "h2", "checkpoint": "last500_actual_macro", "value": h2_l5["macro_episode"]["hit_ge2"] * 100},
             {"panel": "a_hit", "group": "ddpg_c", "checkpoint": "last500_actual_macro", "value": c_l5["hit_ge2_macro_episode"] * 100},
             {"panel": "b_regret", "group": "h2", "checkpoint": "last500_actual_macro", "value": h2_l5["macro_episode"]["regret_mean_all_ms"]},
             {"panel": "b_regret", "group": "ddpg_c", "checkpoint": "last500_actual_macro", "value": c_l5["regret_macro_episode_ms"]}]
    # distribution data
    dist = d1["selection_distribution_last500_hist"]
    for g in ("h2", "ddpg_c"):
        for n in range(10): rows.append({"panel": "c_node_dist", "group": g, "checkpoint": "last500_actual", "metric": str(n), "value": dist[g]["node_fraction"][str(n)] * 100})
        for e in dc.CONFIG["common"]["expert_order"]: rows.append({"panel": "d_expert_dist", "group": g, "checkpoint": "last500_actual", "metric": e, "value": dist[g]["expert_fraction"][e] * 100})
    csvp = write_csv(dc.SRC / "fig2_h2_vs_ddpg_c_source.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    ax = axes[0][0]
    ax.plot(ckpts, rowsA[0], color=C_H2, linewidth=2.6, marker="o", label="H2 确定性Actor")
    ax.plot(ckpts, rowsA[1], color=C_C, linewidth=2.6, marker="s", label="DDPG-C 确定性Actor")
    ax.axhline(h2_l5["macro_episode"]["hit_ge2"] * 100, color=C_H2, linestyle="--", linewidth=1.6, label=f"H2 历史实际last500宏平均={h2_l5['macro_episode']['hit_ge2']*100:.2f}%")
    ax.axhline(c_l5["hit_ge2_macro_episode"] * 100, color=C_C, linestyle="--", linewidth=1.6, label=f"C 历史实际last500宏平均={c_l5['hit_ge2_macro_episode']*100:.2f}%")
    style(ax, "(a) 同专家最低时延选择率（n_eff>=2）", "Checkpoint Episode", "选择率 (%)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
    ax = axes[0][1]
    ax.plot(ckpts, rowsB[0], color=C_H2, linewidth=2.6, marker="o", label="H2 确定性Actor")
    ax.plot(ckpts, rowsB[1], color=C_C, linewidth=2.6, marker="s", label="DDPG-C 确定性Actor")
    ax.axhline(h2_l5["macro_episode"]["regret_mean_all_ms"], color=C_H2, linestyle="--", linewidth=1.6, label=f"H2 历史实际last500宏平均={h2_l5['macro_episode']['regret_mean_all_ms']:.2f}ms")
    ax.axhline(c_l5["regret_macro_episode_ms"], color=C_C, linestyle="--", linewidth=1.6, label=f"C 历史实际last500宏平均={c_l5['regret_macro_episode_ms']:.2f}ms")
    style(ax, "(b) 同专家平均时延遗憾", "Checkpoint Episode", "Regret (ms)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.legend(frameon=False, fontsize=8)
    ax = axes[1][0]; xx = np.arange(10); width = 0.38
    for oi, (g, col) in enumerate((("h2", C_H2), ("ddpg_c", C_C))):
        vals = [dist[g]["node_fraction"][str(n)] * 100 for n in range(10)]
        ax.bar(xx + (oi - 0.5) * width, vals, width=width, color=col, label=LAB[g])
    style(ax, "(c) MEC节点选择分布（历史实际last500）", "MEC节点编号", "选择占比 (%)"); ax.set_xticks(xx); ax.set_xticklabels([f"{i}:{dp.NODE_MODEL_NAMES[i]}" for i in range(10)], rotation=25, ha="right"); ax.legend(frameon=False)
    ax = axes[1][1]; exps = dc.CONFIG["common"]["expert_order"]; xx = np.arange(len(exps))
    for oi, (g, col) in enumerate((("h2", C_H2), ("ddpg_c", C_C))):
        vals = [dist[g]["expert_fraction"][e] * 100 for e in exps]
        ax.bar(xx + (oi - 0.5) * width, vals, width=width, color=col, label=LAB[g])
        for xi, v in zip(xx, vals): ax.text(xi + (oi - 0.5) * width, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    style(ax, "(d) 专家选择分布（历史实际last500）", "专家类型", "选择占比 (%)"); ax.set_xticks(xx); ax.set_xticklabels(exps); ax.legend(frameon=False)
    fig.suptitle("Figure 2. H2 与 DDPG-C 同专家选择能力、遗憾及动作分布对比（确定性Actor在相同冻结H2状态集；历史实际口径单独标注）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 2, "fig2_h2_vs_ddpg_c", [csvp], "Deterministic curves on common frozen H2 states; dashed historical actual last500 macro-episode is own-trajectory protocol A and not mixed into deterministic points.")


def fig3(D):
    d3 = D["d3"]; ckpts = dc.CHECKPOINTS; rows = []
    trend = {r["checkpoint"]: r for r in d3.get("trend", [])}
    ck_full = {r["checkpoint"]: r for r in d3.get("checkpoints", [])}
    for c in ckpts:
        t = trend[c]
        rows.append({"panel": "a_agreement", "checkpoint": c, "online": t["hist_online_agreement"] * 100, "target": t["hist_target_agreement"] * 100})
        rows.append({"panel": "b_pqmin", "checkpoint": c, "online": t["hist_online_P_Qmin"] * 100, "target": t["hist_target_P_Qmin"] * 100,
                     "critic_highest_q": t["critic_hit_ge2"] * 100})
        rows.append({"panel": "c_actor_critic", "checkpoint": c, "online": t["P_ActorQ_ge2"] * 100})
        et = ck_full[c]["actor_critic_online"]["error_types_online"]["proportions_of_all_ge2"]
        for k, v in et.items(): rows.append({"panel": "f_error_types", "checkpoint": c, "category": k, "value": v * 100})
    last = ck_full[6000]
    for cname, key in (("online", "history_online"), ("target", "history_target")):
        for thr, obj in last[key]["by_latency_margin_gt"].items():
            rows.append({"panel": "e_gap_agreement", "checkpoint": 6000, "series": cname, "threshold_ms": thr, "agreement_pct": obj["agreement"] * 100, "n_pairs": obj["n_pairs"]})
    csvp = write_csv(dc.SRC / "fig3_critic_q_ranking_source.csv", rows)
    # scatter source copy (gz)
    sc_src = dc.DIAG / "d3_checkpoint6000_last500_pairs.csv.gz"; sc_copy = dc.SRC / "fig3d_q_latency_scatter_source.csv.gz"
    if sc_src.exists(): shutil.copyfile(sc_src, sc_copy)
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    ax = axes[0][0]
    ax.plot(ckpts, [trend[c]["hist_online_agreement"] * 100 for c in ckpts], color=C_H2, linewidth=2.6, marker="o", label="Online Critic")
    ax.plot(ckpts, [trend[c]["hist_target_agreement"] * 100 for c in ckpts], color="#4F81BD", linewidth=2.4, linestyle="--", marker="s", label="Target Critic")
    ax.axhline(50, color="#777777", linestyle=":", linewidth=1.2)
    style(ax, "(a) 同专家Q值-物理时延排序一致率", "Checkpoint Episode", "Pairwise Ranking Agreement (%)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False)
    ax = axes[0][1]
    ax.plot(ckpts, [trend[c]["hist_online_P_Qmin"] * 100 for c in ckpts], color=C_H2, linewidth=2.6, marker="o", label="Online Critic P_Qmin")
    ax.plot(ckpts, [trend[c]["hist_target_P_Qmin"] * 100 for c in ckpts], color="#4F81BD", linewidth=2.4, linestyle="--", marker="s", label="Target Critic P_Qmin")
    det_h = {c["checkpoint"]: c for c in D["actor_sum"]["h2"]}
    ax.plot(ckpts, [det_h[c]["hit_ge2"] * 100 for c in ckpts], color="#6A3D9A", linewidth=2.2, linestyle=":", marker="^", label="确定性Actor最低时延选择率(self协议B)")
    ax.axhline(d3.get("historical_actual_fixed", {}).get("hit_ge2", 0) * 100, color="#555555", linestyle="-.", linewidth=1.4, label=f"历史实际动作full={d3.get('historical_actual_fixed',{}).get('hit_ge2',0)*100:.2f}%")
    style(ax, "(b) Critic最低时延节点命中率", "Checkpoint Episode", "Hit Rate (%)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
    ax = axes[0][2]
    ax.plot(ckpts, [trend[c]["P_ActorQ_ge2"] * 100 for c in ckpts], color=C_H2, linewidth=2.6, marker="o", label="Online Critic P_ActorQ (n_eff>=2)")
    ac_t = [ck_full[c]["actor_critic_target"]["P_ActorQ_ge2"] * 100 for c in ckpts]
    ax.plot(ckpts, ac_t, color="#4F81BD", linewidth=2.4, linestyle="--", marker="s", label="Target Critic P_ActorQ")
    ax.axhline(50, color="#777777", linestyle=":", linewidth=1.2)
    style(ax, "(c) Actor-Critic一致性", "Checkpoint Episode", "P_ActorQ (%)"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 100); ax.legend(frameon=False)
    ax = axes[1][0]
    if sc_src.exists():
        z = np.loadtxt(sc_src, delimiter=",", skiprows=1, usecols=None, dtype=str) if False else None
        rows_sc = []
        with gzip.open(sc_src, "rt", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for i, r in enumerate(rd):
                try:
                    rows_sc.append((float(r["lat_diff_ms"]), float(r["Qonline_low_minus_high"])))
                except Exception: pass
        arr = np.asarray(rows_sc, np.float64)
        if len(arr):
            sel = np.abs(arr[:, 0]) > dc.LAT_TIE_MS
            ax.scatter(arr[sel, 0], arr[sel, 1], s=4, alpha=0.25, color=C_H2, edgecolors="none")
            ax.axhline(0, color="#555555", linewidth=1.0, linestyle=":")
    style(ax, "(d) Q值差与物理时延差散点（H2 Ep6000 last500）", "物理时延差 L_high - L_low (ms)（低时延节点为基准）", "Q_online(低时延) - Q_online(高时延)"); ax.text(0.02, 0.96, "n=last500同专家可比较候选对\nQ差>0 表示Critic认为低时延更优", transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc"))
    ax = axes[1][1]; thrs = ["1", "3", "5", "10", "20"]; xx = np.arange(len(thrs)); width = 0.36
    for oi, (cname, col, lab) in enumerate((("online", C_H2, "Online Critic"), ("target", "#4F81BD", "Target Critic"))):
        vals = []
        for t in thrs:
            v = next((r["agreement_pct"] for r in rows if r.get("panel") == "e_gap_agreement" and r.get("series") == cname and r.get("threshold_ms") == t), np.nan)
            vals.append(v)
        ax.bar(xx + (oi - 0.5) * width, [0 if np.isnan(v) else v for v in vals], width=width, color=col, label=lab)
        for x, v in zip(xx, vals):
            if not np.isnan(v): ax.text(x + (oi - 0.5) * width, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    style(ax, "(e) 不同时延差距下排序正确率（Ep6000）", "时延差距超过阈值 (ms)", "排序一致率 (%)"); ax.set_xticks(xx); ax.set_xticklabels([f">{t}ms" for t in thrs]); ax.set_ylim(0, 100); ax.legend(frameon=False)
    ax = axes[1][2]
    cats = ["A", "B", "C", "D", "tie_or_ambiguous"]; cat_lab = {"A": "A Critic优=最低时延且Actor选最低", "B": "B Critic优=最低时延但Actor选其他", "C": "C Critic优非最低且Actor跟随Critic", "D": "D Critic优非最低但Actor选最低", "tie_or_ambiguous": "并列/单候选/其他"}
    cols = {"A": "#1F4E79", "B": "#6A3D9A", "C": "#E67E22", "D": "#C62828", "tie_or_ambiguous": "#999999"}
    bottom = np.zeros(len(ckpts))
    for cat in cats:
        vals = np.asarray([next((float(r["value"]) for r in rows if r.get("panel") == "f_error_types" and r.get("checkpoint") == c and r.get("category") == cat), 0.0) for c in ckpts])
        ax.bar([str(c) for c in ckpts], vals, bottom=bottom, color=cols[cat], label=cat_lab[cat], width=0.7)
        bottom += vals
    style(ax, "(f) Actor-Critic错误类型占比（各checkpoint）", "Checkpoint Episode", "占全部n_eff>=2状态比例 (%)"); ax.set_ylim(0, 100); ax.tick_params(axis="x", rotation=30); ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.suptitle("Figure 3. H2 Critic Q值排序能力、Actor-Critic一致性及错误类型（同专家候选，固定实际物理资源）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 3, "fig3_h2_critic_q_ranking", [csvp, sc_copy] if sc_src.exists() else [csvp], "Source for (d): full last500 checkpoint6000 candidate pairs (CSV.GZ).")


def load_last500_regret_cache(g, is_c=False):
    if g == "h2":
        cdir = dc.CACHE / "h2_full"; z = np.load(dc.CACHE / "diag12_h2_A.npz"); meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
        mask = meta["episode"] >= 5501
        return z["regret_ms"][mask].astype(np.float64), z["hit"][mask].astype(bool), meta["selected_mec"][mask].astype(np.int64), None
    else:
        cdir = dc.CACHE / "ddpg_c_last500_5501_6000"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz"); meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
        info = dp.pair_fixed_resource_info(np.asarray(s, np.float32), meta["remaining_energy_before_j"].astype(np.float64), meta["selected_power_w"].astype(np.float64),
                                           meta["selected_bandwidth_hz"].astype(np.float64), meta["selected_mec"].astype(np.int64), rp["mask"], rp["p_lo"], rp["b_lo"])
        hr = dp.expert_hit_regret_from_pair(info)
        return hr["regret_ms"], hr["hit"], meta["selected_mec"].astype(np.int64), None


def fig4(D):
    d1 = D["d1"]; d2 = D["d2"]["D2"]; rows = []
    reg_h, hit_h, node_h, _ = load_last500_regret_cache("h2")
    reg_c, hit_c, node_c, _ = load_last500_regret_cache("ddpg_c")
    # CDF values at quantile grid for source
    grid = np.linspace(0, 60, 121); cdf_h = [float(np.mean(reg_h <= x)) for x in grid]; cdf_c = [float(np.mean(reg_c <= x)) for x in grid]
    for x, a, b in zip(grid, cdf_h, cdf_c): rows.append({"panel": "a_regret_cdf", "x_ms": float(x), "h2_cdf": a, "ddpg_c_cdf": b})
    # per-expert last500 via caches
    import gzip as _gz
    def load_str(cache_dir):
        out = []
        with _gz.open(Path(cache_dir) / "steps_strings.jsonl.gz", "rt", encoding="utf-8") as f:
            for ln in f: out.append(json.loads(ln))
        return out
    sh = load_str(dc.CACHE / "h2_full"); ep_h = np.load(dc.CACHE / "h2_full" / "steps_meta.npz", allow_pickle=True)["episode"]; idx_h = np.flatnonzero(ep_h >= 5501)
    sh = [sh[int(i)] for i in idx_h]
    sc = load_str(dc.CACHE / "ddpg_c_last500_5501_6000")
    exps = dc.CONFIG["common"]["expert_order"]
    for e in exps:
        for g, reg, st in (("h2", reg_h, sh), ("ddpg_c", reg_c, sc)):
            sel = np.asarray([x["selected_expert"] == e for x in st], bool)
            rows.append({"panel": "b_expert_regret", "group": g, "expert": e, "regret_mean_ms": float(np.mean(reg[sel])) if sel.any() else None, "n": int(sel.sum())})
    cf = d2.get("offline_counterfactual_last500", {})
    for g in ("h2", "ddpg_c"):
        x = cf.get(g, {})
        rows.append({"panel": "c_latency_actual_vs_ref", "group": g, "actual_ms": x.get("actual_success_task_mean_latency_ms"), "offline_ref_ms": x.get("offline_ref_success_task_mean_latency_ms"), "delta_ms": x.get("potential_latency_reduction_ms")})
    csvp = write_csv(dc.SRC / "fig4_same_expert_regret_space_source.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6))
    ax = axes[0]
    ax.plot(grid, np.asarray(cdf_h) * 100, color=C_H2, linewidth=2.6, label=f"H2 last500 (mean={np.mean(reg_h):.2f}ms)")
    ax.plot(grid, np.asarray(cdf_c) * 100, color=C_C, linewidth=2.6, label=f"DDPG-C last500 (mean={np.mean(reg_c):.2f}ms)")
    style(ax, "(a) 同专家时延遗憾CDF（历史实际动作）", "Regret (ms)", "累计比例 (%)"); ax.set_xlim(0, 60); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]; xx = np.arange(len(exps)); width = 0.36
    for oi, (g, col) in enumerate((("h2", C_H2), ("ddpg_c", C_C))):
        vals = [next((float(r["regret_mean_ms"]) for r in rows if r.get("panel") == "b_expert_regret" and r.get("group") == g and r.get("expert") == e), np.nan) for e in exps]
        ax.bar(xx + (oi - 0.5) * width, [0 if np.isnan(v) else v for v in vals], width=width, color=col, label=LAB[g])
    style(ax, "(b) 不同专家平均时延遗憾（last500历史实际）", "专家类型", "Regret (ms)"); ax.set_xticks(xx); ax.set_xticklabels(exps); ax.legend(frameon=False)
    ax = axes[2]; xx = np.arange(2); width = 0.36
    for oi, (g, col) in enumerate((("h2", C_H2), ("ddpg_c", C_C))):
        x = cf.get(g, {}); vals = [x.get("actual_success_task_mean_latency_ms"), x.get("offline_ref_success_task_mean_latency_ms")]
        ax.bar(xx + (oi - 0.5) * width, [v or 0 for v in vals], width=width, color=col, label=LAB[g])
        for xi, v in zip(xx, vals):
            if v is not None: ax.text(xi + (oi - 0.5) * width, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    style(ax, "(c) 成功任务平均单步时延：实际 vs 同专家最低参考", "", "Latency (ms)"); ax.set_xticks(xx); ax.set_xticklabels(["实际", "同专家最低时延离线参考"]); ax.set_ylim(60, 76 if (cf.get("h2", {}).get("actual_success_task_mean_latency_ms") or 72) < 76 else 100); ax.legend(frameon=False)
    fig.suptitle("Figure 4. H2/DDPG-C 同专家时延优化空间（历史实际last500；离线反事实参考非闭环增益）")
    fig.tight_layout(rect=[0, 0, 1, 0.93]); savefig(fig, 4, "fig4_same_expert_regret_space", [csvp], "Offline task-level reference uses same historical trajectories/success/T; not closed-loop gain.")


def fig5(D):
    d4 = D["d4"]["D4"]; rows = []
    mat = np.asarray(d4["expert_action_agreement_matrix"]["matrix"]); exps = dc.CONFIG["common"]["expert_order"]
    for i, e in enumerate(exps):
        for j, f in enumerate(exps): rows.append({"panel": "a_agreement_matrix", "expert_i": e, "expert_j": f, "agreement": float(mat[i, j])})
    for k in ("same_expert_regret_ms", "same_action_regret_ms"):
        st = d4[k]
        for kk in ("mean", "median", "p90", "p95", "max"): rows.append({"panel": "b_regret_compare", "metric": k, "stat": kk, "value": st.get(kk)})
    for nav, rec in d4["by_nav_action"].items():
        rows.append({"panel": "c_by_nav_action", "nav_action": nav, "n_states": rec["n_states"], "same_action_mean_ms": (rec["same_regret_ms"] or {}).get("mean"), "same_expert_mean_ms": (rec["same_expert_regret_ms"] or {}).get("mean")})
    for lab, rec in d4["by_progress_bin"].items():
        rows.append({"panel": "d_by_progress", "progress_bin": lab, "same_action_mean_ms": (rec["same_regret_ms"] or {}).get("mean"), "same_expert_mean_ms": (rec["same_expert_regret_ms"] or {}).get("mean"), "n_states": rec["n_states"]})
    csvp = write_csv(dc.SRC / "fig5_cross_expert_action_source.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    ax = axes[0][0]
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{mat[i, j]*100:.1f}%", ha="center", va="center", fontsize=8, color=("white" if mat[i, j] > 0.6 else "black"))
    ax.set_xticks(range(5)); ax.set_xticklabels(exps); ax.set_yticks(range(5)); ax.set_yticklabels(exps); ax.set_title("(a) 五专家导航动作一致矩阵"); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = axes[0][1]; stats = ["mean", "median", "p90", "p95"]; xx = np.arange(len(stats)); width = 0.36
    for oi, (k, lab, col) in enumerate((("same_expert_regret_ms", "同专家候选", C_H2), ("same_action_regret_ms", "同导航动作候选", "#6A3D9A"))):
        vals = [d4[k].get(s) or 0 for s in stats]
        ax.bar(xx + (oi - 0.5) * width, vals, width=width, color=col, label=lab)
        for x, v in zip(xx, vals): ax.text(x + (oi - 0.5) * width, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    style(ax, "(b) 同专家与同导航动作时延遗憾（重构历史状态样本）", "", "Regret (ms)"); ax.set_xticks(xx); ax.set_xticklabels(stats.upper() if False else ["Mean", "Median", "P90", "P95"]); ax.legend(frameon=False)
    ax = axes[1][0]; navs = ["STOP", "Forward", "Turn Left", "Turn Right"]; xx = np.arange(len(navs)); width = 0.36
    for oi, (key, lab, col) in enumerate((("same_expert_mean_ms", "同专家候选", C_H2), ("same_action_mean_ms", "同导航动作候选", "#6A3D9A"))):
        vals = [next((float(r[key]) for r in rows if r.get("panel") == "c_by_nav_action" and r.get("nav_action") == nv and r.get(key) not in (None, "None", "")), 0.0) for nv in navs]
        ax.bar(xx + (oi - 0.5) * width, vals, width=width, color=col, label=lab)
    style(ax, "(c) 不同导航动作的时延遗憾", "导航动作类型", "Mean Regret (ms)"); ax.set_xticks(xx); ax.set_xticklabels(navs); ax.legend(frameon=False)
    ax = axes[1][1]; progs = ["0-25%", "25-50%", "50-75%", "75-100%"]; xx = np.arange(len(progs))
    for ki, (k, lab, col, mk) in enumerate((("same_expert_mean_ms", "同专家候选", C_H2, "o"), ("same_action_mean_ms", "同导航动作候选", "#6A3D9A", "s"))):
        vals = [next((float(r[k]) for r in rows if r.get("panel") == "d_by_progress" and r.get("progress_bin") == pb and r.get(k) not in (None, "None", "")), np.nan) for pb in progs]
        ax.plot(xx, vals, color=col, linewidth=2.5, marker=mk, label=lab)
    style(ax, "(d) 不同导航阶段的时延遗憾", "导航进度（episode内比例）", "Mean Regret (ms)"); ax.set_xticks(xx); ax.set_xticklabels(progs); ax.legend(frameon=False)
    fig.suptitle("Figure 5. 跨专家导航动作一致性及优化空间（冻结stage14r专家真实前向；历史动作重放；仅离线分析）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 5, "fig5_cross_expert_action_equivalence", [csvp], "True expert actions obtained by frozen expert forward on reconstructed historical percepts; cannot be used online without oracle leakage. Same-action candidate set is a superset of same-expert pair set (same-expert two nodes always share expert nav action), so regret_action uses a lower min over a larger set and is mathematically >= regret_expert; the difference is additional headroom, not worse policy.")


def fig6(D):
    d5 = D["d5"]; rows = []
    fc = d5["full_union_classification"]
    for c in ("A", "B", "C", "D"): rows.append({"panel": "a_class", "class": c, "count": fc["counts"][c], "proportion": fc["proportions"][c]})
    for r in D["hist_energy"]: rows.append({"panel": "b_energy_delta_hist", **r})
    wc = d5.get("worker_clone_validation", {})
    g = (wc.get("next_state_field_groups") or {})
    for k, v in g.items(): rows.append({"panel": "c_next_state_change", "field_group": k, "frac_states_changed_mean": ((v.get("n_changed_mean") or 0) > 0) if False else None, **v})
    for k, v in (wc.get("cf_s2_arrays", {}).get("fields_changed_fraction") or {}).items():
        rows.append({"panel": "c_next_state_field_fraction", "field": k, "fraction_changed": v})
    ws = wc.get("worker_summaries") or {}
    errs = {"original_replay_reward_max_abs_error": max((ws.get(str(sh), {}) or {}).get("reward_max_abs_diff", 0) or 0 for sh in range(3)),
            "original_replay_state_max_abs_error": max((ws.get(str(sh), {}) or {}).get("state_max_abs_diff", 0) or 0 for sh in range(3)),
            "original_replay_latency_max_abs_error_ms": max((ws.get(str(sh), {}) or {}).get("latency_max_abs_diff", 0) or 0 for sh in range(3)),
            "original_replay_remaining_energy_max_abs_error_j": max((ws.get(str(sh), {}) or {}).get("remaining_energy_max_abs_diff", 0) or 0 for sh in range(3)),
            "clone_orig_next_state_max_abs_error": (wc.get("clone_orig_s2_max_abs_diff_max") or {}).get("max") or 0,
            "clone_orig_reward_max_abs_error": max((ws.get(str(sh), {}) or {}).get("clone_orig_reward_max_abs_diff", 0) or 0 for sh in range(3)),
            "cf_delta_reward_formula_abs_error_max": wc.get("delta_reward_formula_abs_error_max") or 0}
    for k, v in errs.items(): rows.append({"panel": "d_reward_reconstruction_error", "metric": k, "value": v})
    csvp = write_csv(dc.SRC / "fig6_counterfactual_feasibility_source.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    ax = axes[0][0]
    cats = ["A", "B", "C", "D"]; props = [fc["proportions"][c] * 100 for c in cats]
    bars = ax.bar(cats, props, color=["#2E7D32", "#1F4E79", "#E67E22", "#C62828"], width=0.55)
    for i, (c, v) in enumerate(zip(cats, props)):
        ax.text(i, v + 0.8, f"{v:.3f}%\n(n={fc['counts'][c]})", ha="center", va="bottom", fontsize=8.5)
    style(ax, "(a) 反事实状态可重建类别占比（全量H2转移）", "类别", "占比 (%)"); ax.set_ylim(0, 112)
    ax = axes[0][1]
    he = D["hist_energy"]
    if he:
        xs = [0.5 * (float(r["bin_low"]) + float(r["bin_high"])) for r in he]; ys = [float(r["fraction"]) * 100 for r in he]
        ax.bar(xs, ys, width=(xs[1] - xs[0]) * 0.9 if len(xs) > 1 else 0.1, color=C_H2, alpha=0.85)
    style(ax, "(b) 同专家替换后的服务能耗差异分布", "Delta service energy (J) (counterfactual - selected)", "状态占比 (%)")
    ax = axes[1][0]
    ff = wc.get("cf_s2_arrays", {}).get("fields_changed_fraction") or {}
    names = ["xy_pos", "step_index", "episode_mean_e2e", "node_features_4_74", "energy", "ref_candidate_features", "cum_latency", "sr_base", "predictor_features", "quality_prior"]
    vals = [float(ff.get(k, 0) or 0) * 100 for k in names]
    ax.bar(range(len(names)), vals, color=[C_H2 if v > 0 else "#999999" for v in vals], width=0.6)
    for i, v in enumerate(vals): ax.text(i, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    style(ax, "(c) 反事实下一状态各字段组变化比例（A类子集）", "", "字段发生变化的状态比例 (%)"); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_ylim(0, 115)
    ax = axes[1][1]
    ks = list(errs.keys()); vals = [max(float(errs[k]), 1e-18) for k in ks]
    ax.bar(range(len(ks)), vals, color=C_H2, width=0.6); ax.set_yscale("log")
    for i, v in enumerate(vals):
        lbl = "0" if float(errs[ks[i]]) == 0.0 else f"{float(errs[ks[i]]):.1e}"
        ax.text(i, v * 1.8, lbl, ha="center", va="bottom", fontsize=7, rotation=20)
    style(ax, "(d) 重建/反事实奖励误差（log scale）", "", "Max abs error"); ax.set_xticks(range(len(ks))); ax.set_xticklabels(["replay_reward", "replay_state", "replay_latency_ms", "replay_remE_J", "clone_s2", "clone_reward", "cf_delta_r_formula"], rotation=25, ha="right")
    fig.suptitle("Figure 6. 同专家反事实经验构造可行性（A类子集经原环境克隆完整重建并验证；全量A/B/C/D分类）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 6, "fig6_counterfactual_feasibility", [csvp], "Offline feasibility only; full next state not reconstructable from 159-d state alone; do not copy original s_{t+1} for replay. Panel (d) zero errors plotted at 1e-18 floor on log scale and labeled 0.")


def fig7(D):
    d6 = D["d6"]; rows = []
    asum = d6.get("actor_summaries") or D["actor_sum"]
    H = {c["checkpoint"]: c for c in asum["h2"]}; C = {c["checkpoint"]: c for c in asum["ddpg_c"]}; Dd = {c["checkpoint"]: c for c in asum["ddpg_d"]}
    ckpts = dc.CHECKPOINTS
    for c in ckpts:
        rows.append({"panel": "a_max_node_share", "checkpoint": c, "h2": H[c]["max_node_share"], "ddpg_c": C[c]["max_node_share"], "ddpg_d": Dd[c]["max_node_share"]})
        rows.append({"panel": "b_power", "checkpoint": c, "P_mean_w": Dd[c]["P_mean_w"], "P_at_min_frac": Dd[c]["P_at_min_frac"], "P_at_max_frac": Dd[c]["P_at_max_frac"], "P_equals_conditional_p_lo_frac": Dd[c].get("P_equals_conditional_p_lo_frac"), "P_norm_over_max": Dd[c]["P_mean_w"] / 0.2})
        rows.append({"panel": "c_bandwidth", "checkpoint": c, "B_mean_mhz": Dd[c]["B_mean_mhz"], "B_at_min_frac": Dd[c]["B_at_min_frac"], "B_at_max_frac": Dd[c]["B_at_max_frac"], "B_equals_conditional_b_lo_frac": Dd[c].get("B_equals_conditional_b_lo_frac"), "B_norm_over_max": Dd[c]["B_mean_mhz"] / 10.0})
        rows.append({"panel": "d_entropy_gap", "checkpoint": c, "mean_actor_entropy": Dd[c]["mean_actor_entropy"], "mean_top1_minus_top2_logit": Dd[c]["mean_top1_minus_top2_logit"], "gap_norm30": Dd[c]["mean_top1_minus_top2_logit"] / 30.0})
    cs = d6["critic_resource_sensitivity"]["by_checkpoint"]
    for c in ckpts:
        rec = cs.get(str(c), {})
        rows.append({"panel": "e_critic_sensitivity", "checkpoint": c,
                     "corr_Qj_neg_latency_mean": rec.get("corr_Qj_neg_latency_mean"), "frac_states_Qj_corr_negative": rec.get("frac_states_Qj_corr_negative"),
                     "dqj_dP_neg_fraction": (rec.get("djoint_dP") or {}).get("neg_fraction"), "dqj_dB_neg_fraction": (rec.get("djoint_dB") or {}).get("neg_fraction")})
    atw = {r["checkpoint"]: r for r in d6.get("actual_training_windows", [])}
    for c in ckpts:
        r = atw.get(c, {})
        rows.append({"panel": "f_exploration_concentration", "checkpoint": c, "epsilon_mean": r.get("epsilon_mean"), "actual_exploration_flag_fraction": r.get("actual_exploration_flag_fraction"),
                     "actual_max_node_share_mean": r.get("actual_max_node_share_mean"), "deterministic_max_node_share": Dd[c]["max_node_share"]})
    csvp = write_csv(dc.SRC / "fig7_ddpg_d_collapse_source.csv", rows)
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    ax = axes[0][0]
    for g, arr, col, mk in (("h2", H, C_H2, "o"), ("ddpg_c", C, C_C, "s"), ("ddpg_d", Dd, C_D, "^")):
        ax.plot(ckpts, [arr[c]["max_node_share"] for c in ckpts], color=col, linewidth=2.6, marker=mk, label=LAB[g])
    style(ax, "(a) 确定性MEC最大选择比例", "Checkpoint Episode", "Max Node Share"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax = axes[0][1]
    ax.plot(ckpts, [Dd[c]["P_at_min_frac"] for c in ckpts], color=C_D, linewidth=2.4, marker="o", label="P处于全局下界P_MIN比例")
    ax.plot(ckpts, [Dd[c].get("P_equals_conditional_p_lo_frac", np.nan) for c in ckpts], color="#8E24AA", linewidth=2.2, linestyle="-.", marker="^", label="P等于条件下界p_lo比例")
    ax.plot(ckpts, [Dd[c]["P_mean_w"] / 0.2 for c in ckpts], color="#E57373", linewidth=2.2, linestyle="--", marker="s", label="P_mean / P_max")
    style(ax, "(b) 功率输出及下界饱和比例", "Checkpoint Episode", "比例（无量纲）"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7.8)
    ax = axes[0][2]
    ax.plot(ckpts, [Dd[c]["B_at_min_frac"] for c in ckpts], color=C_D, linewidth=2.4, marker="o", label="B处于全局下界B_MIN比例")
    ax.plot(ckpts, [Dd[c].get("B_equals_conditional_b_lo_frac", np.nan) for c in ckpts], color="#8E24AA", linewidth=2.2, linestyle="-.", marker="^", label="B等于条件下界b_lo比例")
    ax.plot(ckpts, [Dd[c]["B_mean_mhz"] / 10.0 for c in ckpts], color="#E57373", linewidth=2.2, linestyle="--", marker="s", label="B_mean / B_max")
    style(ax, "(c) 带宽输出及下界饱和比例", "Checkpoint Episode", "比例（无量纲）"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7.8)
    ax = axes[1][0]
    ax.plot(ckpts, [max(Dd[c]["mean_actor_entropy"], 1e-12) for c in ckpts], color=C_D, linewidth=2.6, marker="o", label="masked softmax熵（log轴）")
    ax.plot(ckpts, [Dd[c]["mean_top1_minus_top2_logit"] for c in ckpts], color="#E57373", linewidth=2.4, linestyle="--", marker="s", label="top1-top2 logit差距（log轴）")
    ax.set_yscale("log"); style(ax, "(d) Actor动作熵及logit间距（对数同轴）", "Checkpoint Episode", "熵 / logit间距（对数轴）"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.legend(frameon=False, fontsize=8)
    ax = axes[1][1]
    ax.plot(ckpts, [cs.get(str(c), {}).get("frac_states_Qj_corr_negative") for c in ckpts], color=C_D, linewidth=2.5, marker="o", label="Q_joint与-时延负相关状态比例")
    ax.plot(ckpts, [(cs.get(str(c), {}).get("djoint_dP") or {}).get("neg_fraction") for c in ckpts], color="#E57373", linewidth=2.3, linestyle="--", marker="s", label="dQ_joint/dP<0 状态比例")
    ax.plot(ckpts, [(cs.get(str(c), {}).get("djoint_dB") or {}).get("neg_fraction") for c in ckpts], color="#8E24AA", linewidth=2.3, linestyle=":", marker="^", label="dQ_joint/dB<0 状态比例")
    style(ax, "(e) Critic资源价值敏感性（资源增大反降Q比例）", "Checkpoint Episode", "状态比例"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=8)
    ax = axes[1][2]
    ax.plot(ckpts, [atw.get(c, {}).get("epsilon_mean") for c in ckpts], color=C_D, linewidth=2.5, marker="o", label="epsilon均值（探索调度）")
    ax.plot(ckpts, [atw.get(c, {}).get("actual_exploration_flag_fraction") for c in ckpts], color="#E57373", linewidth=2.3, linestyle="--", marker="s", label="实际exploration_flag比例")
    ax.plot(ckpts, [atw.get(c, {}).get("actual_max_node_share_mean") for c in ckpts], color="#8E24AA", linewidth=2.3, linestyle=":", marker="^", label="实际训练动作最大节点占比")
    ax.plot(ckpts, [Dd[c]["max_node_share"] for c in ckpts], color="#555555", linewidth=2.2, linestyle="-.", marker="v", label="确定性Actor最大节点占比")
    style(ax, "(f) 探索率与实际/确定性动作集中度", "Checkpoint Episode", "比例"); ax.set_xticks(ckpts); ax.set_xticklabels([str(c) for c in ckpts], rotation=30, ha="right"); ax.set_ylim(0, 1.08); ax.legend(frameon=False, fontsize=7.8)
    fig.suptitle("Figure 7. DDPG-D策略坍塌诊断（共同冻结H2状态集确定性Actor、Critic资源敏感性、探索与实际动作集中度）")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); savefig(fig, 7, "fig7_ddpg_d_collapse_diagnosis", [csvp], "Deterministic actor evaluation on common frozen H2 state set; actual training concentration from historical logged actions; Critic sensitivity scan fixed state/MEC P/B grid.")


def fig8(D):
    d2 = D["d2"]["D2"]; d4 = D["d4"]["D4"]; cf = d2.get("offline_counterfactual_last500", {})
    off4 = d4.get("offline_counterfactual_same_action_on_reconstructed_episodes", {})
    rows = []
    # subset where all three series available
    series = [("actual_subset", off4.get("actual_avg_reward"), off4.get("actual_success_task_mean_latency_ms"), off4.get("actual_sle_train")),
              ("same_expert_ref_subset", off4.get("offline_ref_avg_reward_same_expert"), off4.get("offline_same_expert_ref_success_latency_ms"), off4.get("offline_sle_same_expert")),
              ("same_action_ref_subset", off4.get("offline_ref_avg_reward_same_action"), off4.get("offline_same_action_ref_success_latency_ms"), off4.get("offline_sle_same_action"))]
    full_h2 = cf.get("h2", {})
    for name, r, l, s in series:
        rows.append({"scope": "reconstructed_36_episodes_subset", "series": name, "avg_reward": r, "success_latency_ms": l, "sle_train": s})
    rows.append({"scope": "full_last500_Ep5501_6000", "series": "h2_actual", "avg_reward": full_h2.get("actual_avg_reward"), "success_latency_ms": full_h2.get("actual_success_task_mean_latency_ms"), "sle_train": full_h2.get("actual_sle_train")})
    rows.append({"scope": "full_last500_Ep5501_6000", "series": "h2_same_expert_ref", "avg_reward": full_h2.get("offline_ref_avg_reward"), "success_latency_ms": full_h2.get("offline_ref_success_task_mean_latency_ms"), "sle_train": full_h2.get("offline_ref_sle_train")})
    csvp = write_csv(dc.SRC / "fig8_h2_potential_gain_source.csv", rows)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.8))
    labels = ["原始H2\n(重构子集实际)", "同专家最低时延\n离线参考", "同导航动作最低时延\n离线参考"]
    cols = [C_H2, "#4F81BD", "#6A3D9A"]
    specs = [("avg_reward", "平均奖励", 4), ("success_latency_ms", "成功任务平均单步时延 (ms)", 2), ("sle_train", "SLE_train", 4)]
    for ax, (key, title, nd) in zip(axes, specs):
        vals = [s[1] if key == "avg_reward" else (s[2] if key == "success_latency_ms" else s[3]) for s in series]
        xx = np.arange(3); ax.bar(xx, [v or 0 for v in vals], color=cols, width=0.58)
        for i, v in enumerate(vals):
            if v is not None: ax.text(i, v * 1.002 + (0.002 if key != "success_latency_ms" else 0.3), f"{v:.{nd}f}", ha="center", va="bottom", fontsize=9)
        style(ax, title, "", title.split(" (")[0]); ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=8.5)
        if key == "success_latency_ms":
            lo = min([v for v in vals if v is not None] + [0]) * 0.92; hi = max([v for v in vals if v is not None] + [1]) * 1.04; ax.set_ylim(lo, hi)
        else:
            lo = max(0, min([v for v in vals if v is not None] + [0]) * 0.95); hi = max([v for v in vals if v is not None] + [1]) * 1.04; ax.set_ylim(lo, hi)
    txt = (f"Offline counterfactual estimate\nSubset: reconstructed historical episodes n={off4.get('n_episodes_reconstructed','—')}\n"
           f"full last500 (Ep5501-6000) actual vs same-expert ref:\n"
           f"Reward {full_h2.get('actual_avg_reward', float('nan')):.4f} -> {full_h2.get('offline_ref_avg_reward', float('nan')):.4f}\n"
           f"SuccessLatency {full_h2.get('actual_success_task_mean_latency_ms', float('nan')):.2f} -> {full_h2.get('offline_ref_success_task_mean_latency_ms', float('nan')):.2f} ms\n"
           f"SLE {full_h2.get('actual_sle_train', float('nan')):.4f} -> {full_h2.get('offline_ref_sle_train', float('nan')):.4f}")
    fig.text(0.5, -0.02, txt, ha="center", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#cccccc"))
    fig.suptitle("Figure 8. H2潜在改进收益（Offline counterfactual estimate，非真实闭环测试结果；同导航动作参考仅在重构历史子集可计算）")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94]); savefig(fig, 8, "fig8_h2_potential_gain", [csvp], "All bars are offline counterfactual estimates, not closed-loop gains; subset n=36 reconstructed historical episodes for same-action; full last500 same-expert values shown in note.")


def main():
    dc.ensure_dirs(); setup(); D = load_all()
    missing = [k for k in ("d1", "d2", "d3", "d4", "d5", "d6") if not D[k]]
    if missing: raise SystemExit(f"missing diagnostics: {missing}")
    fig1(D); fig2(D); fig3(D); fig4(D); fig5(D); fig6(D); fig7(D); fig8(D)
    dc.write_json_atomic(dc.PLOTS / "figures_manifest.json", {"time": dc.now_bjt(), "experiment": dc.EXP, "figures": MAN, "dpi": 320, "colors": dc.COLORS,
        "note": "All figures use real diagnostic data; no fabricated/simulated filling; PNG 320dpi + PDF + source CSV + reproducible Python script."})
    print(json.dumps({"ok": True, "figures": [m["figure"] for m in MAN], "dir": str(dc.PLOTS)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
