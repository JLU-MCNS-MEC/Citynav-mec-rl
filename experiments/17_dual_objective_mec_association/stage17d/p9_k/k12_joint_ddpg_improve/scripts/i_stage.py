#!/usr/bin/env python3
"""Stage milestone export / diagnostics / figures / report / GitHub push for K12-Joint-DDPG-Improve.
Stages: 1=ep2000, 2=ep4000, 3=ep6000 per group (Stage3 pushed immediately per group, without waiting the other group).
Also provides --daemon to watch both groups and run stages automatically once per group/milestone.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, os, shutil, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
import i_export as ex
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE_EP = {1: 2000, 2: 4000, 3: 6000}
COL = jc.COLORS; LAB = jc.LABELS
STAGE_INDEX = jc.STAGES / "STAGE_INDEX.json"


def setup_mpl():
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"], "font.family": "sans-serif",
                         "axes.unicode_minus": False, "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.7, "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11.5, "legend.fontsize": 9.5, "figure.titlesize": 15, "savefig.bbox": "tight"})


def style(ax, title="", xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.95)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title, fontsize=12.5)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)


def fmt(v, n=4, dash="—"):
    try: return dash if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{float(v):.{n}f}"
    except Exception: return dash


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()), extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else: path.write_text("", encoding="utf-8")


def mean_key(rows, key, scale=1.0):
    vals = []
    for r in rows:
        try:
            v = r.get(key)
            if v in (None, ""): continue
            v = float(v)
            if math.isfinite(v): vals.append(v * scale)
        except Exception: pass
    return float(np.mean(vals)) if vals else None


def stage_dir(stage, g): return jc.STAGES / f"stage{stage}_ep{STAGE_EP[stage]}_{g}"


def read_gz_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f: return list(csv.DictReader(f))


def diag_windows(g, rows, ep):
    """Per-500-episode diagnostics from exported per-episode rows (C) or gradient diagnostics log (D)."""
    out = []
    for w0 in range(1, ep + 1, 500):
        wr = rows[w0 - 1:min(ep, w0 + 499)]
        if not wr: continue
        rec = {"group": g, "window": f"{w0}-{min(ep, w0 + 499)}", "n": len(wr)}
        if g == "ddpg_c":
            for k in ("c_same_expert_selected_is_min_latency_rate_all", "c_same_expert_selected_is_min_latency_rate_ge2",
                      "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_latency_regret_ms_mean_ge2",
                      "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qlat_absdiff_mean_update",
                      "c_joint_q_latency_pearson_sampled", "c_joint_q_latency_spearman_sampled", "c_ge2_step_fraction",
                      "c_n_service_steps", "c_n_ge2_steps", "c_same_expert_qnav_absdiff_mean_sampled", "c_same_expert_qlat_absdiff_mean_sampled"):
                rec[k] = mean_key(wr, k)
        else:
            for k in ("d_updates_ep", "d_ep_conflict_rate_shared", "d_ep_conflict_rate_mec", "d_ep_conflict_rate_whole",
                      "d_ep_base_harm_rate_shared", "d_ep_base_harm_rate_mec", "d_ep_projection_rate_shared", "d_ep_projection_rate_mec",
                      "d_ep_projection_rate_any", "d_ep_correction_rel_shared", "d_ep_correction_rel_mec", "d_ep_correction_rel_whole",
                      "d_ep_grad_norm_nav_shared", "d_ep_grad_norm_nav_mec", "d_ep_grad_norm_lat_shared", "d_ep_grad_norm_lat_mec",
                      "d_ep_actor_cos_nav_lat", "d_ep_adam_cos_nav_whole", "d_ep_clip_fraction"):
                rec[k] = mean_key(wr, k)
        out.append(rec)
    return out


def make_stage_figures(g, ep, rows, h2rows, ddir, diag):
    fdir = ddir / "stage_figures"; fdir.mkdir(parents=True, exist_ok=True)
    setup_mpl(); man = []
    # rolling data
    rolls = {W: ex.rolling_series(rows, W) for W in (100, 150, 200)}
    h2rolls = {W: ex.rolling_series(h2rows, W) for W in (100, 150, 200)}
    src1 = []
    for gg, rr_list in (("h2", h2rolls), (g, rolls)):
        for W in (100, 150, 200):
            for r in rr_list[W]: src1.append({"group": gg, "window": f"M{W}", **r})
    write_csv(ddir / "stage_fig_reward_rolling_source.csv", src1)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    for ci, W in enumerate((100, 150, 200)):
        ax = axes[ci]
        for gg, rr_list in (("h2", h2rolls), (g, rolls)):
            xs = [x["episode"] for x in rr_list[W]]; ys = [x["reward_mean"] for x in rr_list[W]]
            ax.plot(xs, ys, color=COL[gg], linewidth=2.5, label=LAB[gg])
        style(ax, f"({chr(97+ci)}) Reward M{W}", "Episode", "Reward"); ax.set_xlim(0, 6000 if ep == 6000 else ep); ax.set_ylim(0.5, 0.85); ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"Stage{ {2000:1,4000:2,6000:3}[ep] } {LAB[g]} vs H2 @ ep{ep}（实线完整滑窗，无拟合/插值）")
    png = fdir / f"stage{ {2000:1,4000:2,6000:3}[ep] }_reward_rolling_{g}.png"; pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=320); fig.savefig(pdf); plt.close(fig)
    man.append({"figure": "stage_reward_rolling", "png": str(png.relative_to(jc.ROOT)), "pdf": str(pdf.relative_to(jc.ROOT)), "source_csv": str((ddir / "stage_fig_reward_rolling_source.csv").relative_to(jc.ROOT)), "dpi": 320})
    # three metrics M200
    src3 = []
    for gg, rr in (("h2", h2rolls[200]), (g, rolls[200])):
        for r in rr: src3.append({"group": gg, **r})
    write_csv(ddir / "stage_fig_three_metrics_source.csv", src3)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    specs = [("reward_mean", "Reward", "Reward"), ("sr_pct", "SR (%)", "SR (%)"), ("success_single_step_latency_ms", "成功任务平均单步时延", "Latency (ms)")]
    for ci, (key, title, ylab) in enumerate(specs):
        ax = axes[ci]
        for gg, rr in (("h2", h2rolls[200]), (g, rolls[200])):
            xs = [x["episode"] for x in rr]; ys = [x.get(key) for x in rr]
            ax.plot(xs, ys, color=COL[gg], linewidth=2.5, label=LAB[gg])
        style(ax, f"({chr(97+ci)}) M200 {title}", "Episode", ylab); ax.set_xlim(0, ep); ax.legend(frameon=False, loc="best")
    fig.suptitle(f"Stage{ {2000:1,4000:2,6000:3}[ep] } {LAB[g]} vs H2 @ ep{ep} 三指标（M200）")
    png = fdir / f"stage{ {2000:1,4000:2,6000:3}[ep] }_three_metrics_{g}.png"; pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=320); fig.savefig(pdf); plt.close(fig)
    man.append({"figure": "stage_three_metrics", "png": str(png.relative_to(jc.ROOT)), "pdf": str(pdf.relative_to(jc.ROOT)), "source_csv": str((ddir / "stage_fig_three_metrics_source.csv").relative_to(jc.ROOT)), "dpi": 320})
    # diagnostics
    srcp = ddir / "stage_diagnostics_windows.csv"
    write_csv(srcp, diag)
    xs = np.arange(len(diag)); labels = [r["window"] for r in diag]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.6)); axes = axes.ravel()
    if g == "ddpg_c":
        def line(ax, key, title, ylab, ref=None):
            ys = [r.get(key) for r in diag]; ax.plot(xs, ys, color=COL[g], linewidth=2.5, marker="o", markersize=6)
            if ref is not None: ax.axhline(ref, color="#666666", linestyle=":", linewidth=1.4)
            style(ax, title, "训练窗口（每500轮）", ylab); ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=25, ha="right")
        line(axes[0], "c_same_expert_selected_is_min_latency_rate_all", "(a) 同专家最低时延选择率 all", "选择率", 0.5)
        line(axes[1], "c_same_expert_selected_is_min_latency_rate_ge2", "(b) 同专家最低时延选择率 n_eff>=2", "选择率", 0.5)
        line(axes[2], "c_same_expert_latency_regret_ms_mean_all", "(c) 同专家时延遗憾 all (ms)", "Regret (ms)")
        ax = axes[3]
        ax.plot(xs, [r.get("c_same_expert_qnav_absdiff_mean_update") for r in diag], color="#6A3D9A", linewidth=2.3, marker="o", label="Q_nav同专家差")
        ax.plot(xs, [r.get("c_same_expert_qlat_absdiff_mean_update") for r in diag], color=COL[g], linewidth=2.3, marker="s", label="Q_lat同专家差")
        style(ax, "(d) 同专家Critic Q差异（更新时）", "训练窗口（每500轮）", "Mean abs diff"); ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.legend(frameon=False, fontsize=8.5)
    else:
        def line(ax, keys, title, ylab):
            for key, lab, col, ls in keys:
                ax.plot(xs, [r.get(key) for r in diag], color=col, linewidth=2.4, linestyle=ls, marker="o", markersize=5, label=lab)
            style(ax, title, "训练窗口（每500轮）", ylab); ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.legend(frameon=False, fontsize=8.2)
        line(axes[0], [("d_ep_conflict_rate_shared", "shared", "#6A3D9A", "-"), ("d_ep_conflict_rate_mec", "MEC", "#E67E22", "--"), ("d_ep_conflict_rate_whole", "whole", COL["ddpg_d"], ":")], "(a) 原始梯度冲突比例", "冲突比例")
        line(axes[1], [("d_ep_projection_rate_shared", "shared", "#6A3D9A", "-"), ("d_ep_projection_rate_mec", "MEC", "#E67E22", "--"), ("d_ep_projection_rate_any", "任一", COL["ddpg_d"], ":")], "(b) 实际投影比例", "投影比例")
        line(axes[2], [("d_ep_grad_norm_nav_shared", "shared g_nav", "#6A3D9A", "-"), ("d_ep_grad_norm_lat_shared", "shared g_lat", "#AB47BC", "--"), ("d_ep_grad_norm_nav_mec", "MEC g_nav", "#E67E22", "-"), ("d_ep_grad_norm_lat_mec", "MEC g_lat", "#F5B041", "--")], "(c) 分目标梯度范数", "Grad norm")
        line(axes[3], [("d_ep_base_harm_rate_shared", "base harm shared", "#6A3D9A", "-"), ("d_ep_base_harm_rate_mec", "base harm MEC", "#E67E22", "--"), ("d_ep_adam_cos_nav_whole", "Adam方向·导航cos (whole)", COL["ddpg_d"], ":")], "(d) 基础加权损害导航比例与实际Adam方向", "比例 / cos")
    fig.suptitle(f"Stage{ {2000:1,4000:2,6000:3}[ep] } {LAB[g]} 专项诊断 @ ep{ep}")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    png = fdir / f"stage{ {2000:1,4000:2,6000:3}[ep] }_diagnostics_{g}.png"; pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=320); fig.savefig(pdf); plt.close(fig)
    man.append({"figure": "stage_diagnostics", "png": str(png.relative_to(jc.ROOT)), "pdf": str(pdf.relative_to(jc.ROOT)), "source_csv": str(srcp.relative_to(jc.ROOT)), "dpi": 320})
    jc.write_json_atomic(fdir / "figures_manifest.json", {"time": jc.now_bjt(), "group": g, "episodes": ep, "figures": man})
    return man


def build_stage(stage, g):
    ep = STAGE_EP[stage]; ddir = stage_dir(stage, g); ddir.mkdir(parents=True, exist_ok=True)
    out = ex.export_group(g, up_to=ep, deep_ckpt=False)
    # copy exported files into stage snapshot
    copies = [f"per_episode_{g}.csv.gz", f"rolling_m100_{g}.csv.gz", f"rolling_m150_{g}.csv.gz", f"rolling_m200_{g}.csv.gz",
              f"window_metrics_{g}.json", f"window_metrics_{g}.csv", f"stability_convergence_{g}.json", f"last500_{g}.json",
              f"last1000_{g}.json", f"resource_energy_{g}.csv", f"checkpoint_manifest_{g}.json"]
    for fn in copies:
        sp = jc.TRAINING / fn
        if sp.exists(): shutil.copyfile(sp, ddir / fn)
    gs = jc.DATA / f"group_{g}_summary.json"
    if gs.exists(): shutil.copyfile(gs, ddir / f"group_{g}_summary.json")
    rows = ex.load_rows(g, up_to=ep); h2rows = ex.load_rows("h2", up_to=ep)
    # windows H2 vs g table
    table = []
    for w0 in range(1, ep + 1, 500):
        for gg, rr in (("h2", h2rows), (g, rows)):
            wr = rr[w0 - 1:min(ep, w0 + 499)]
            if not wr: continue
            m = ex.window_metrics(wr); m["group"] = gg; m["window"] = f"{w0}-{min(ep, w0 + 499)}"
            table.append(m)
    table_fields = ["group", "window", "n", "avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train", "mean_power_w",
                    "mean_bandwidth_mhz", "joint_sat95", "mean_energy_j", "mean_action_entropy", "mean_max_node_share", "mean_expert_entropy_norm",
                    "mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms", "mean_service_latency_ms",
                    "reward_decomposition_expected_identity_error_max", "reward_decomposition_error_max", "nan_inf_numeric_count"]
    write_csv(ddir / f"h2_vs_{g}_per500_windows.csv", table, table_fields)
    diag = diag_windows(g, rows, ep)
    write_csv(ddir / f"diagnostics_{g}_per500.csv", diag)
    figs = make_stage_figures(g, ep, rows, h2rows, ddir, diag)
    # stage metadata/summary
    hist_path = jc.history_path(g)
    n_hist = jc.count_lines(hist_path) if hist_path.exists() else 0
    st = jc.read_json(jc.OPS / "ops_state.json", {}) or {}
    job = (st.get("jobs") or {}).get(g, {}) or {}
    last = rows[-1]
    win = {r["group"]: r for r in table if r["window"] == f"{(ep - 500) // 500 * 500 + 1}-{ep}"}
    c500 = win.get(g, {}); h2500 = win.get("h2", {})
    meta = {"time": jc.now_bjt(), "stage": stage, "stage_label": f"stage{stage}_ep{ep}", "group": g, "label": LAB[g],
            "episodes_exported": len(rows), "history_lines_at_build": n_hist, "job_status": job.get("status"), "job_pid": job.get("pid"), "job_gpu": job.get("gpu"),
            "stage3_group_complete": bool(len(rows) >= 6000 and job.get("status") == "completed"),
            "last_episode": last.get("episode"), "global_step": last.get("global_step"), "updates": last.get("updates"),
            "cumulative_elapsed_sec": last.get("cumulative_elapsed_sec"), "last500": out["last500"], "last1000": out["last1000"],
            "stability": out["stability"], "convergence": out["convergence"], "c_diag_summary": out.get("c_diag_summary"),
            "d_grad_summary": out.get("d_grad_summary"),
            "checkpoints": out["checkpoints"], "h2_same_endpoint_window": h2500, "group_last_window": c500,
            "figures": [x["png"] for x in figs],
            "note": ("Stage3 group complete at 6000 episodes; pushed immediately per-group without waiting the other group." if stage == 3 else
                     f"Intermediate stage snapshot at {ep} episodes; formal training still ongoing toward 6000; metrics here are last-500 of the examined endpoint, not final training results.")}
    jc.write_json_atomic(ddir / "stage_summary.json", meta)
    # report md
    L = [f"# K12-Joint-DDPG-Improve Stage{stage} 阶段报告 — {LAB[g]} @ Episode {ep}", "",
         f"- 生成时间（北京时间）：{jc.now_bjt()}",
         f"- 实验组：{LAB[g]}（{g}）；导出截至 Episode {len(rows)}/{6000}；历史记录 {n_hist} 条；训练状态 {job.get('status')}（pid {job.get('pid')}，GPU {job.get('gpu')}）",
         f"- 阶段说明：{meta['note']}",
         "- 继承配置：H2 统一配置（hidden[256,256]、Actor/Critic固定LR 1e-4、batch64、replay50000、warmup2000、update_every4、gamma1.0、tau0.005、grad_clip1.0、epsilon 1→0.05/4000ep、seed42、6000ep、同一1000任务×6映射）；独立fresh Ep0；未加载H2/DDPG-A/B历史权重；未重训H2。", "",
         "## 1. 阶段末窗口核心指标", "",
         f"- 当前Stage最后500轮（Ep{ep-499}-{ep}）：Reward {fmt(c500.get('avg_reward'),6)}；SR {fmt(c500.get('sr_pct'),2)}%；成功任务单步时延 {fmt(c500.get('success_avg_single_step_latency_ms'),2)} ms；SLE_train {fmt(c500.get('sle_train'),4)}",
         f"- H2同窗口对比（Ep{ep-499}-{ep}）：Reward {fmt(h2500.get('avg_reward'),6)}；SR {fmt(h2500.get('sr_pct'),2)}%；时延 {fmt(h2500.get('success_avg_single_step_latency_ms'),2)} ms；SLE {fmt(h2500.get('sle_train'),4)}",
         f"- 当前最后1000轮：Reward {fmt(out['last1000'].get('avg_reward'),6)}；SR {fmt(out['last1000'].get('sr_pct'),2)}%；时延 {fmt(out['last1000'].get('success_avg_single_step_latency_ms'),2)} ms；SLE {fmt(out['last1000'].get('sle_train'),4)}",
         f"- 资源/能耗（Stage最后500轮）：功率 {fmt(c500.get('mean_power_w'),6)} W；带宽 {fmt(c500.get('mean_bandwidth_mhz'),4)} MHz；JointSat95 {fmt(c500.get('joint_sat95'),4)}；平均任务能耗 {fmt(c500.get('mean_energy_j'),2)} J",
         f"- 训练步数/更新次数/累计训练耗时：global_step={last.get('global_step')}；updates={last.get('updates')}；累计耗时={fmt(last.get('cumulative_elapsed_sec'),2)} s",
         f"- 奖励分解误差：窗口最大expected identity误差={c500.get('reward_decomposition_expected_identity_error_max')}；步骤decomposition_error_max={c500.get('reward_decomposition_error_max')}；数值异常计数={c500.get('nan_inf_numeric_count')}", "",
         "## 2. 机制专项诊断（每500轮窗口）", ""]
    if g == "ddpg_c":
        L += ["| 窗口 | 同专家最低时延选择率 all | n_eff>=2 | 时延遗憾 all(ms) | n_eff>=2(ms) | Q_nav同专家差 | Q_lat同专家差 | JointQ-时延Spearman |",
              "|---|---|---|---|---|---|---|---|"]
        for r in diag:
            L.append(f"| {r['window']} | {fmt(r.get('c_same_expert_selected_is_min_latency_rate_all'),4)} | {fmt(r.get('c_same_expert_selected_is_min_latency_rate_ge2'),4)} | {fmt(r.get('c_same_expert_latency_regret_ms_mean_all'),3)} | {fmt(r.get('c_same_expert_latency_regret_ms_mean_ge2'),3)} | {fmt(r.get('c_same_expert_qnav_absdiff_mean_update'),8)} | {fmt(r.get('c_same_expert_qlat_absdiff_mean_update'),6)} | {fmt(r.get('c_joint_q_latency_spearman_sampled'),4)} |")
        L += ["", "- 说明：同专家最低时延选择率随机二选一参考0.5；H2步骤日志缺全节点条件下界/距离，不能精确复算同专家指标，H2通过专家分布/节点集中度对比。Q_nav同专家差的结构性共享导致同专家Q_nav差异为0（近似非严格Bellman恒等，已记录）。"]
    else:
        L += ["| 窗口 | 更新数 | 冲突率 shared | MEC | whole | base harm shared | MEC | 投影率 shared | MEC | any | 修正相对幅度 shared | MEC | Adam方向·导航cos |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in diag:
            L.append(f"| {r['window']} | {fmt(r.get('d_updates_ep'),1)} | {fmt(r.get('d_ep_conflict_rate_shared'),4)} | {fmt(r.get('d_ep_conflict_rate_mec'),4)} | {fmt(r.get('d_ep_conflict_rate_whole'),4)} | {fmt(r.get('d_ep_base_harm_rate_shared'),4)} | {fmt(r.get('d_ep_base_harm_rate_mec'),4)} | {fmt(r.get('d_ep_projection_rate_shared'),4)} | {fmt(r.get('d_ep_projection_rate_mec'),4)} | {fmt(r.get('d_ep_projection_rate_any'),4)} | {fmt(r.get('d_ep_correction_rel_shared'),6)} | {fmt(r.get('d_ep_correction_rel_mec'),6)} | {fmt(r.get('d_ep_adam_cos_nav_whole'),4)} |")
        L += ["", "- 说明：DDPG-D在H2 12维Actor上使用DDPG-B式DualCritic并对shared/MEC输出组执行保护规则投影；D vs H2同时包含双目标Critic与梯度协调，不能全部归因于投影；历史DDPG-B为LR5e-5而H2为LR1e-4，严格单变量归因不可能（详见最终报告）。"]
    L += ["", "## 3. H2与{0}每500轮对比".format(LAB[g]), "",
          "| 组 | 窗口 | Reward | SR(%) | 时延(ms) | SLE | 功率(W) | 带宽(MHz) | JointSat95 | 能耗(J) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        L.append(f"| {r['group']} | {r['window']} | {fmt(r.get('avg_reward'),4)} | {fmt(r.get('sr_pct'),2)} | {fmt(r.get('success_avg_single_step_latency_ms'),2)} | {fmt(r.get('sle_train'),4)} | {fmt(r.get('mean_power_w'),4)} | {fmt(r.get('mean_bandwidth_mhz'),3)} | {fmt(r.get('joint_sat95'),4)} | {fmt(r.get('mean_energy_j'),2)} |")
    L += ["", "## 4. 收敛/稳定性与Checkpoint", "",
          f"- 稳定性：M200_last1000_std={fmt(out['stability'].get('M200_std_last1000'),6)}；slope/ ep={fmt(out['stability'].get('M200_slope_last1000_per_ep'),8)}；maxDD={fmt(out['stability'].get('M200_max_drawdown_full'),4)}；best500={fmt(out['stability'].get('best500_reward'),4)}；best500起始ep={out['stability'].get('best500_start_episode')}",
          f"- 收敛阈值（M200）：" + "; ".join(f"{c['threshold']}: first={c.get('first_episode')}, stable200_start={c.get('stable_200_episode_start')}" for c in out["convergence"]),
          f"- Checkpoint：已存在 {out['checkpoints'].get('n_present')}/13；all_12_exist={out['checkpoints'].get('all_12_exist')}；last_exists={out['checkpoints'].get('last_exists')}（大文件保留服务器侧，repo记录路径/大小/SHA256）",
          f"- 阶段图：" + "; ".join(f"`{x}`" for x in meta["figures"]),
          f"- Stage快照：`{ddir}`；所有文件仅本实验目录内；未影响其他实验/H2只读数据。", ""]
    jc.write_text_atomic(ddir / "STAGE_REPORT.md", "\n".join(L))
    # file hashes manifest
    hashes = {}
    for p in sorted(ddir.rglob("*")):
        if p.is_file() and p.name != "file_manifest.json": hashes[str(p.relative_to(ddir))] = {"size_bytes": p.stat().st_size, "sha256": jc.sha256_file(p)}
    jc.write_json_atomic(ddir / "file_manifest.json", {"time": jc.now_bjt(), "stage": stage, "group": g, "episodes": ep, "files": hashes})
    return meta, ddir


def push_stage(stage, g, meta, ddir):
    idx = jc.read_json(STAGE_INDEX, {}) or {"stages": {}}
    key = f"stage{stage}_{g}_ep{STAGE_EP[stage]}"
    idx.setdefault("stages", {})[key] = {"stage": stage, "group": g, "episodes": STAGE_EP[stage], "dir": str(ddir.relative_to(jc.ROOT)),
                                         "time": jc.now_bjt(), "complete": bool(meta.get("stage3_group_complete") if stage == 3 else None),
                                         "last500": meta.get("last500")}
    jc.write_json_atomic(STAGE_INDEX, idx)
    msg = (f"K12 Joint DDPG Improve Stage{stage} {g} ep{STAGE_EP[stage]}: "
           + ("6000-episode group complete data/figures/diagnostics" if stage == 3 else "stage snapshot data/figures/diagnostics"))
    import i_git_push as gp
    rel_dir = str(ddir.relative_to(jc.ROOT)); rel_idx = str(STAGE_INDEX.relative_to(jc.ROOT))
    keys = [rel_dir, rel_idx]
    res = gp.commit_and_push(msg, [str(jc.ROOT / k) for k in keys], verify_files=[str(jc.ROOT / k) for k in keys])
    res["stage"] = f"Stage{stage}_{g}_ep{STAGE_EP[stage]}"; res["group"] = g; res["episodes"] = STAGE_EP[stage]
    for sp in (jc.OPS / "push_status.json", jc.ROOT / "logs" / "git_push_status.json"):
        prev = jc.read_json(sp, {}) or {}
        stages = dict(prev.get("stages") or {}); stages[res["stage"]] = res
        jc.write_json_atomic(sp, {"last_stage": res["stage"], "last_commit": res["commit"], "remote_verified": True, "time": jc.now_bjt(), "stages": stages})
    idx["stages"][key].update({"pushed": True, "commit": res["commit"], "remote_verified": res.get("remote_verified"), "pushed_time": jc.now_bjt()})
    jc.write_json_atomic(STAGE_INDEX, idx)
    jc.write_text_atomic(ddir / "STAGE_DONE.json", json.dumps({"time": jc.now_bjt(), "stage": stage, "group": g, "episodes": STAGE_EP[stage], "commit": res["commit"], "remote_verified": res.get("remote_verified")}, ensure_ascii=False, indent=1))
    return res


def run_stage(stage, g, do_push=True):
    t0 = time.time(); meta, ddir = build_stage(stage, g)
    res = None
    if do_push:
        res = push_stage(stage, g, meta, ddir)
    return {"ok": True, "stage": stage, "group": g, "episodes": STAGE_EP[stage], "dir": str(ddir), "elapsed": time.time() - t0,
            "commit": (res or {}).get("commit"), "remote_verified": (res or {}).get("remote_verified")}


def daemon(poll=30.0):
    """Watch both training runs; trigger stage 1/2/3 once per group at 2000/4000/6000; then exit."""
    jc.ensure_dirs()
    lock = jc.OPS / "stage_runner.lock"
    try:
        if lock.exists() and jc.pid_alive(int(lock.read_text().strip() or 0)): raise SystemExit("stage runner already alive")
    except Exception:
        pass
    lock.write_text(str(os.getpid()))
    log = jc.LOGS / "stage_runner.log"
    def logl(s):
        with open(log, "a", encoding="utf-8") as f: f.write(f"[{jc.now_bjt()}] {s}\n")
    logl(f"stage runner started pid={os.getpid()} poll={poll}")
    while not (jc.OPS / "STOP_OPS").exists():
        all_done = True
        for g in jc.GROUPS:
            hp = jc.history_path(g)
            n = jc.count_lines(hp) if hp.exists() else 0
            for stage in (1, 2, 3):
                ep = STAGE_EP[stage]; done_marker = stage_dir(stage, g) / "STAGE_DONE.json"
                if n < ep: continue
                if done_marker.exists():
                    try:
                        d = json.loads(done_marker.read_text())
                        if d.get("commit") and d.get("remote_verified"): continue
                    except Exception: pass
                all_done = False
                if n < ep:
                    continue
                if stage == 3 and not (jc.run_dir(g) / "DONE").exists():
                    continue
                try:
                    res = run_stage(stage, g, do_push=True)
                    logl(f"DONE {json.dumps(res, ensure_ascii=False)}")
                except Exception as e:
                    logl(f"ERROR stage{stage} {g}: {type(e).__name__}: {e}")
                    time.sleep(20)
                break
            if n < 6000 or not (stage_dir(3, g) / "STAGE_DONE.json").exists():
                all_done = False
        if all_done:
            logl("all stage1-3 for both groups done; stage runner exiting"); break
        time.sleep(poll)
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, choices=[1, 2, 3]); ap.add_argument("--group", choices=jc.GROUPS)
    ap.add_argument("--no-push", action="store_true"); ap.add_argument("--daemon", action="store_true"); ap.add_argument("--poll", type=float, default=30.0)
    args = ap.parse_args()
    if args.daemon: return daemon(args.poll)
    if not args.stage or not args.group: ap.error("--stage and --group required unless --daemon")
    res = run_stage(args.stage, args.group, do_push=not args.no_push)
    print(json.dumps(res, ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
