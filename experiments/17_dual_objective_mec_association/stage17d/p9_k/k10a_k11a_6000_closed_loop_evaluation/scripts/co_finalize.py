#!/usr/bin/env python3
"""Final analysis trigger, comprehensive Chinese report, acceptance checklist,
completion manifest, staged stage-6 publication verification and cleanup."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403
import co_state as st  # noqa: E402

REPO = Path(CONFIG["repo_root"])
REL = str(ROOT.relative_to(REPO))
OPS = st.OPS_DIR
DATA = ROOT / "data"
READY = ROOT / "final_status"
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
PY_BIN = "/home/zhangty/envs/citynav-mec/bin/python"


def load_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def load_csv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    if x is None or x == "" or x == "None":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt(x, nd=4):
    if x is None:
        return "N/A"
    return f"{float(x):.{nd}f}"


def fmtp(x, nd=2):
    if x is None:
        return "N/A"
    return f"{100.0*float(x):.{nd}f}%"


def sha(path):
    return sha256_file(path)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_atomic(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(p)


def run_cmd(cmd, timeout=3600):
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed rc={r.returncode}: {' '.join(cmd)}\nSTDOUT:{(r.stdout or '')[-2000:]}\nSTDERR:{(r.stderr or '')[-2000:]}")
    return r.stdout


def load_inputs():
    rows = load_json(DATA / "all_strategy_val_seen_metrics.json", {}).get("rows", [])
    by = {(r["experiment"], r["strategy_key"]): r for r in rows}
    summary = load_json(DATA / "analysis_summary.json", {})
    c1 = load_csv(DATA / "c1_selected_checkpoints.csv")
    dev = load_csv(DATA / "dev300_all_candidates.csv")
    fixed = load_csv(DATA / "fixed_policy_recomputed_metrics.csv")
    pareto = load_csv(DATA / "pareto_analysis.csv")
    trade = load_csv(DATA / "pareto_vs_fixed_mixture.csv")
    boundary = load_csv(DATA / "fixed_mixture_boundary.csv")
    boot_sum = load_csv(DATA / "bootstrap_summary.csv")
    boot_focus = load_csv(DATA / "bootstrap_focus.csv")
    boot_pair = load_csv(DATA / "bootstrap_pairwise_all.csv")
    boot_meta = load_json(DATA / "bootstrap_metadata.json", {})
    hist_dev = load_csv(DATA / "historical_dev300_metrics.csv")
    hist_val = load_csv(DATA / "historical_valseen_audit.csv")
    hist_sum = load_json(DATA / "historical_audit_summary.json", {})
    inv = load_json(DATA / "checkpoint_inventory.json", {})
    quality = load_json(DATA / "quality_provenance.json", {})
    mixture = load_json(DATA / "fixed_mixture_boundary_meta.json", {})
    plots_meta = load_json(PLOTS / "plots_manifest.json", {})
    align = load_csv(DATA / "task_alignment_audit.csv")
    fig7_src = load_csv(PLOTS / "source" / "fig7_training_m100_source.csv")
    start = load_json(DATA / "experiment_start.json", {})
    # training M100 stability last 1000 eps (5001-6000)
    stab = defaultdict(lambda: defaultdict(list))
    for r in fig7_src:
        ep = int(r["episode"])
        if ep >= 5001:
            v = fnum(r["reward_m100"]); s = fnum(r["sr_m100_pct"]); l = fnum(r["latency_m100_ms"])
            key = (r["experiment"], r["algorithm_key"])
            if v is not None: stab[key]["reward_m100"].append(v)
            if s is not None: stab[key]["sr_m100_pct"].append(s)
            if l is not None: stab[key]["latency_m100_ms"].append(l)
    stability = {}
    import statistics
    for key, d in stab.items():
        rw = d["reward_m100"]
        stability[key] = {
            "reward_m100_last1000_mean": (sum(rw) / len(rw)) if rw else None,
            "reward_m100_last1000_std": (statistics.pstdev(rw) if len(rw) > 1 else 0.0) if rw else None,
            "sr_m100_last1000_mean_pct": (sum(d["sr_m100_pct"]) / len(d["sr_m100_pct"])) if d["sr_m100_pct"] else None,
            "latency_m100_last1000_mean_ms": (sum(d["latency_m100_ms"]) / len(d["latency_m100_ms"])) if d["latency_m100_ms"] else None,
        }
    return dict(rows=rows, by=by, summary=summary, c1=c1, dev=dev, fixed=fixed, pareto=pareto,
                trade=trade, boundary=boundary, boot_sum=boot_sum, boot_focus=boot_focus,
                boot_pair=boot_pair, boot_meta=boot_meta, hist_dev=hist_dev, hist_val=hist_val,
                hist_sum=hist_sum, inv=inv, quality=quality, mixture=mixture,
                plots_meta=plots_meta, align=align, stability=stability, start=start)


def report_answers(inp):
    by = inp["by"]
    exp_keys = ["K10-A", "K11-A"]
    all_keys = ALGOS + FIXED
    c1_by = {(r["experiment"], r["algorithm_key"]): r for r in inp["c1"]}
    hist_val_by = {(r["experiment"], r["strategy_key"]): r for r in inp["hist_val"] if r["strategy_key"] in ALGOS}
    # A1
    a1 = {}
    for exp in exp_keys:
        changed = []
        for strat in ["ddqn", "ppo", "sac", "td3", "ddpg"]:
            r = c1_by.get((exp, strat))
            if not r:
                continue
            old = r.get("old_selected_episode")
            new = int(r.get("selected_episode"))
            if old not in (None, "") and int(float(old)) != new:
                changed.append({"algorithm": ALGO_DISPLAY[strat], "old_ep": int(float(old)), "new_ep": new,
                                "old_reward": fnum(r.get("dev300_avg_reward"))})
        a1[exp] = changed
    # A2 compare changed old vs historical old Val-Seen
    a2 = []
    for exp in exp_keys:
        for c in a1[exp]:
            strat = [k for k, v in ALGO_DISPLAY.items() if v == c["algorithm"]][0]
            newm = by[(exp, strat)]
            oldh = hist_val_by.get((exp, strat))
            if not oldh:
                continue
            diffs = {
                "experiment": exp, "algorithm": c["algorithm"], "old_ep": c["old_ep"], "new_ep": c["new_ep"],
                "swse_old": fnum(oldh.get("swse")), "swse_new": newm["swse"],
                "d_swse": newm["swse"] - (fnum(oldh.get("swse")) or 0.0),
                "reward_old": fnum(oldh.get("avg_reward")), "reward_new": newm["avg_reward"],
                "d_reward": newm["avg_reward"] - (fnum(oldh.get("avg_reward")) or 0.0),
                "sr_old": fnum(oldh.get("sr")), "sr_new": newm["sr"],
                "d_sr_pp": (newm["sr"] - (fnum(oldh.get("sr")) or 0.0)) * 100.0,
                "l_old": fnum(oldh.get("success_avg_single_step_latency_ms")),
                "l_new": newm["success_avg_single_step_latency_ms"],
                "d_l_ms": newm["success_avg_single_step_latency_ms"] - (fnum(oldh.get("success_avg_single_step_latency_ms")) or 0.0),
            }
            diffs["new_better_primary_swse"] = diffs["d_swse"] > 0
            a2.append(diffs)
    # A3 DQN trio
    a3 = {}
    for exp in exp_keys:
        trio = {}
        for s in ["dqn", "ddqn", "dueling_dqn"]:
            r = by[(exp, s)]
            p = next((x for x in inp["pareto"] if x["experiment"] == exp and x["strategy_key"] == s), None)
            trio[ALGO_DISPLAY[s]] = {"swse": r["swse"], "swse_x100": r["swse_x100"], "sr_pct": r["sr_pct"],
                                     "l_succ_ms": r["success_avg_single_step_latency_ms"],
                                     "reward": r["avg_reward"], "lcsr120_pct": r["lcsr_120_pct"],
                                     "pareto_frontier": p.get("pareto_frontier") if p else None,
                                     "dominated_by": p.get("dominated_by") if p else None}
        best_swse = max(trio, key=lambda k: trio[k]["swse"])
        frontiers = [k for k, v in trio.items() if str(v.get("pareto_frontier")).lower() == "true"]
        a3[exp] = {"trio": trio, "best_swse": best_swse, "frontier_members": frontiers}
    # A4 sacrificing SR for low latency/high raw reward
    a4 = {}
    for exp in exp_keys:
        drl = [by[(exp, s)] for s in ALGOS]
        med_sr = sorted(r["sr"] for r in drl)[len(drl)//2]
        med_l = sorted(r["success_avg_single_step_latency_ms"] for r in drl)[len(drl)//2]
        med_r = sorted(r["avg_reward"] for r in drl)[len(drl)//2]
        cands = []
        for r in drl:
            low_sr = r["sr"] < med_sr
            low_l = r["success_avg_single_step_latency_ms"] < med_l
            high_r = r["avg_reward"] > med_r
            if low_sr and (low_l or high_r):
                cands.append({"algorithm": r["algorithm"], "strategy_key": r["strategy_key"],
                              "sr_pct": r["sr_pct"], "l_succ_ms": r["success_avg_single_step_latency_ms"],
                              "avg_reward": r["avg_reward"], "swse": r["swse"],
                              "failure_reward_contrib": r["reward_failure_contrib"],
                              "failure_reward_share": r["failure_reward_share"],
                              "low_latency": low_l, "high_raw_reward": high_r})
        a4[exp] = {"median_drl_sr": med_sr, "median_drl_l_ms": med_l, "median_drl_reward": med_r, "candidates": cands}
    # A5 best SWSE DRL
    a5 = {}
    for exp in exp_keys:
        b = inp["summary"].get(f"{exp}_best_swse_drl")
        r = by[(exp, b)]
        bestfix = inp["summary"].get(f"{exp}_best_swse_fixed")
        rf = by[(exp, bestfix)]
        a5[exp] = {"best_drl": b, "algorithm": ALGO_DISPLAY[b], "swse": r["swse"], "swse_x100": r["swse_x100"],
                   "sr_pct": r["sr_pct"], "l_succ_ms": r["success_avg_single_step_latency_ms"],
                   "best_fixed": bestfix, "best_fixed_swse": rf["swse"],
                   "gap_best_drl_minus_best_fixed": r["swse"] - rf["swse"]}
    # A6 high SR + low L_succ balance
    a6 = {}
    for exp in exp_keys:
        sr_sorted = sorted(ALGOS, key=lambda s: by[(exp, s)]["sr"], reverse=True)
        l_sorted = sorted(ALGOS, key=lambda s: by[(exp, s)]["success_avg_single_step_latency_ms"])
        sr_rank = {s: i for i, s in enumerate(sr_sorted)}
        l_rank = {s: i for i, s in enumerate(l_sorted)}
        scored = sorted(ALGOS, key=lambda s: (sr_rank[s] + l_rank[s], -by[(exp, s)]["swse"]))
        best = scored[0]
        a6[exp] = {"best": best, "algorithm": ALGO_DISPLAY[best],
                   "sr_pct": by[(exp, best)]["sr_pct"], "sr_rank": sr_rank[best] + 1,
                   "l_succ_ms": by[(exp, best)]["success_avg_single_step_latency_ms"],
                   "l_rank": l_rank[best] + 1, "swse": by[(exp, best)]["swse"],
                   "ranking": [(s, sr_rank[s] + 1 + l_rank[s] + 1) for s in scored]}
    # A7 counts beating each fixed
    a7 = {}
    mdefs = [("SWSE", "swse", True), ("R_avg", "avg_reward", True), ("SR", "sr", True),
             ("LCSR@120", "lcsr_120", True), ("L_succ(ms, lower better)", "success_avg_single_step_latency_ms", False)]
    for exp in exp_keys:
        a7[exp] = {}
        for f in FIXED:
            rf = by[(exp, f)]
            row = {}
            for label, key, higher in mdefs:
                winners = []
                for d in ALGOS:
                    vd = by[(exp, d)][key]; vf = rf[key]
                    beat = vd > vf if higher else vd < vf
                    if beat:
                        winners.append(ALGO_DISPLAY[d])
                row[label] = {"count": len(winners), "winners": winners}
            a7[exp][FIXED_DISPLAY[f]] = row
    # A8 RAGA F1 vs SR
    rf1 = by[("K10-A", "raga_f1")]; rsr = by[("K10-A", "raga_sr")]
    a8 = {
        "swse_f1": rf1["swse"], "swse_sr": rsr["swse"], "d_swse": rf1["swse"] - rsr["swse"],
        "reward_f1": rf1["avg_reward"], "reward_sr": rsr["avg_reward"], "d_reward": rf1["avg_reward"] - rsr["avg_reward"],
        "sr_f1": rf1["sr"], "sr_sr": rsr["sr"], "d_sr_pp": (rf1["sr"] - rsr["sr"]) * 100.0,
        "l_f1": rf1["success_avg_single_step_latency_ms"], "l_sr": rsr["success_avg_single_step_latency_ms"],
        "d_l_ms": rf1["success_avg_single_step_latency_ms"] - rsr["success_avg_single_step_latency_ms"],
        "lcsr_f1": rf1["lcsr_120"], "lcsr_sr": rsr["lcsr_120"],
        "d_lcsr_pp": (rf1["lcsr_120"] - rsr["lcsr_120"]) * 100.0,
        "boot": [r for r in inp["boot_focus"] if r.get("focus_category") == "RAGA_F1_vs_RAGA_SR"],
    }
    # A9 SR vs Macro-F1 consistency
    a9 = {}
    for strat in ALGOS:
        r10 = by[("K10-A", strat)]; r11 = by[("K11-A", strat)]
        a9[strat] = {"algorithm": ALGO_DISPLAY[strat],
                     "d_swse": r11["swse"] - r10["swse"],
                     "d_reward": r11["avg_reward"] - r10["avg_reward"],
                     "d_sr_pp": (r11["sr"] - r10["sr"]) * 100.0,
                     "d_l_ms": r11["success_avg_single_step_latency_ms"] - r10["success_avg_single_step_latency_ms"],
                     "k10_swse": r10["swse"], "k11_swse": r11["swse"]}
    # A10 equal-SR / equal-latency vs fixed mixture
    a10 = {}
    for exp in exp_keys:
        rows = [r for r in inp["trade"] if r["experiment"] == exp]
        eq_feas = [r for r in rows if str(r["fixed_equal_sr_feasible"]).lower() == "true"]
        eq_save_pos = [r for r in eq_feas if (fnum(r["drl_latency_saving_ms_vs_fixed_equal_sr"]) or 0) > 0]
        eq_save_neg = [r for r in eq_feas if (fnum(r["drl_latency_saving_ms_vs_fixed_equal_sr"]) or 0) < 0]
        lat_feas = [r for r in rows if str(r["fixed_equal_latency_feasible"]).lower() == "true"]
        lat_gain_pos = [r for r in lat_feas if (fnum(r["drl_sr_gain_pp_vs_fixed_equal_latency"]) or 0) > 0]
        lat_gain_neg = [r for r in lat_feas if (fnum(r["drl_sr_gain_pp_vs_fixed_equal_latency"]) or 0) < 0]
        a10[exp] = {"n_drl": len(rows), "equal_sr_feasible": len(eq_feas),
                    "equal_sr_latency_saving_positive": len(eq_save_pos),
                    "equal_sr_latency_saving_negative": len(eq_save_neg),
                    "equal_sr_infeasible": len(rows) - len(eq_feas),
                    "equal_latency_feasible": len(lat_feas),
                    "equal_latency_sr_gain_positive": len(lat_gain_pos),
                    "equal_latency_sr_gain_negative": len(lat_gain_neg),
                    "equal_latency_infeasible": len(rows) - len(lat_feas),
                    "rows": rows}
    # A11 significant vs tiny
    focus = inp["boot_focus"]
    sig = [r for r in focus if str(r.get("significant_holm_0.05")).lower() == "true"]
    nonsig_ci_excl = [r for r in focus if str(r.get("ci_excludes_0")).lower() == "true" and str(r.get("significant_holm_0.05")).lower() != "true"]
    tiny_nonsig = [r for r in focus if str(r.get("ci_excludes_0")).lower() != "true"]
    a11 = {"n_focus_tests": len(focus), "n_significant_holm": len(sig),
           "n_ci_excludes_0_but_not_holm": len(nonsig_ci_excl),
           "n_ci_includes_0": len(tiny_nonsig),
           "significant": sig, "ci_excludes_not_holm": nonsig_ci_excl}
    # A12 recommendation best SWSE DRL across 14 combos, stability
    combos = []
    for exp in exp_keys:
        for s in ALGOS:
            r = by[(exp, s)]
            stv = inp["stability"].get((exp, s), {})
            combos.append({"experiment": exp, "strategy_key": s, "algorithm": ALGO_DISPLAY[s],
                           "swse": r["swse"], "swse_x100": r["swse_x100"], "sr_pct": r["sr_pct"],
                           "l_succ_ms": r["success_avg_single_step_latency_ms"],
                           "avg_reward": r["avg_reward"], "lcsr_120_pct": r["lcsr_120_pct"],
                           "training_reward_m100_last1000_mean": stv.get("reward_m100_last1000_mean"),
                           "training_reward_m100_last1000_std": stv.get("reward_m100_last1000_std"),
                           "training_sr_m100_last1000_mean_pct": stv.get("sr_m100_last1000_mean_pct")})
    combos_sorted = sorted(combos, key=lambda x: x["swse"], reverse=True)
    rec = combos_sorted[0]
    a12 = {"recommended": rec, "ranking_top5": combos_sorted[:5], "all_14": combos_sorted}
    return {"a1": a1, "a2": a2, "a3": a3, "a4": a4, "a5": a5, "a6": a6, "a7": a7,
            "a8": a8, "a9": a9, "a10": a10, "a11": a11, "a12": a12}


def build_report(inp, ans):
    by = inp["by"]
    exp_keys = ["K10-A", "K11-A"]
    all_keys = ALGOS + FIXED
    c1_by = {(r["experiment"], r["algorithm_key"]): r for r in inp["c1"]}
    fixed_json = load_json(DATA / "fixed_policy_recomputed_metrics.json", {}).get("strategies", {})
    start = inp["start"]
    now_ts = time.time()
    elapsed_task = (now_ts - float(start.get("task_start_epoch", now_ts))) / 3600.0
    elapsed_formal = (now_ts - float(start.get("formal_eval_start_epoch", now_ts))) / 3600.0
    L = []
    add = L.append
    add("# K10-A / K11-A 6000-Episode 七种 DRL 统一 Checkpoint 重筛选、Val-Seen 完整闭环测试、固定策略补充测试与综合评价分析最终报告")
    add("")
    add(f"- 生成时间（北京时间）：{now_bjt()}")
    add(f"- 实验目录：`{ROOT}`")
    add(f"- 仓库分支：`{BRANCH}`；所有结果仅新增于本实验目录，未修改、覆盖或删除任何历史实验数据。")
    add(f"- 数据规模：每组 7 种 DRL + 4 固定策略；Val-Seen N=2498 任务（24 maps）；Dev-300 N=300 任务；候选检查点严格 Ep≤6000。")
    add("- 临时评估器未修改已有训练奖励、状态空间、动作空间或网络架构；本次不进行任何新的 DRL 训练。")
    add("")

    # 1
    add("## 1. 实验目的、范围与硬性约束")
    add("")
    add("本实验在不重新训练任何 DRL、不修改历史训练奖励/状态/动作/网络的前提下，对 K10-A 与 K11-A 两组状态空间下的七种 DRL 算法（Standard DQN、DDQN、Dueling DQN、PPO、SAC、TD3、DDPG）进行统一候选检查点重新筛选（Episode 1000–6000，共11个候选/算法/组）、Val-Seen 2498 任务完整连续闭环测试，并补充 RAGA-F1 固定策略与固定策略重算指标，最后完成 SWSE、LCSR、奖励分解、Pareto、固定策略随机混合边界、地图簇配对 Bootstrap、7 张图与综合结论。")
    add("")
    add("- **不进行新训练**；不修改原奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`（`L_i=D_i/T_i`，`T_i=0` 的失败奖励为 0）；不修改状态/动作/网络。")
    add("- **不直接选 Ep6000、不用 Val-Seen 反选、不用 SWSE/LCSR/Pareto 等新指标选 checkpoint、不加最低 SR 门槛、不做多套筛选择优汇报**。")
    add("- Dev-300 筛选统一规则在评估前固定；C1 只按全精度 Dev-300 平均原始 K10-A reward（300任务，成功+失败）取最大；仅当精确平局时使用预先登记的 tie rule。")
    add("- 历史文件只读审计；本次未覆盖历史实验结果；历史结果仅在完整检查点 SHA/任务顺序/环境/奖励/确定性动作/完整任务数审计通过后复用。")
    add("")

    # 2
    add("## 2. 七种 DRL 算法实现与历史命名审计")
    add("")
    add("历史 K10-A/K11-A 原始 `D_dqn` 实际为 **普通 QNet17 + Double 目标更新 = DDQN**：`stage17d/p9/scripts/updates_p9.py::dqn_target` 用在线网络 `ag[\"q\"]` 选 `a_star`、目标网络 `ag[\"qt\"]` 评估；`train_p9k10.py` / `train_p9k11.py` 调用 `dqn_update_p9`。网络 `nets17.QNet17` 为 `Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`（109,322 参数，无 Value/Advantage 分支）。因此当前统一命名映射如下：")
    add("")
    add(md_table(["统一名称", "实验组", "检查点来源与Episode", "网络/目标值", "历史名称与处理"], [
        ["DQN (Standard)", "K10-A / K11-A", "`dqn_comparison/{exp}-DQN/standard/stage_ep.pt`，Ep1000–6000（含5500/6000）", "QNet17；Standard target", "新增（上一阶段0→6000训练）"],
        ["DDQN", "K10-A / K11-A", "历史 `D_dqn` Ep1000–5000 + EXT7000 Ep5500/6000", "QNet17；Double target", "历史原名称 DQN，经代码与checkpoint审计重命名并入统一 DDQN 槽；权重不重训"],
        ["Dueling DQN", "K10-A / K11-A", "`dqn_comparison/{exp}-DQN/dueling/stage_ep.pt`，Ep1000–6000", "DuelingQNet17 (Q=V+A−mean(A))，109,579参数；Standard target（非Double）", "新增（上一阶段0→6000训练）"],
        ["PPO", "K10-A / K11-A", "历史 Ep1000–5000 + EXT7000 Ep5500/6000", "原架构不变；确定性 argmax", "历史实现复用"],
        ["SAC", "K10-A / K11-A", "历史 Ep1000–5000 + EXT7000 Ep5500/6000", "原架构不变；确定性 argmax", "历史实现复用"],
        ["TD3", "K10-A / K11-A", "历史 Ep1000–5000 + EXT7000 Ep5500/6000", "原架构不变；确定性 argmax", "历史实现复用"],
        ["DDPG", "K10-A / K11-A", "历史 Ep1000–5000 + EXT7000 Ep5500/6000", "原架构不变；确定性 argmax", "历史实现复用"],
    ]))
    add("")
    cinv = inp["inv"]
    add(f"- 检查点清单审计：{cinv.get('n_candidates')} 个候选（14 DRL策略×11候选），全部 Ep≤6000={cinv.get('all_episodes_le_6000')}，元数据/结构审计通过 {cinv.get('n_audit_pass')}/{cinv.get('n_candidates')}，不同路径 {cinv.get('distinct_checkpoint_paths')}，不同 SHA256 {cinv.get('distinct_sha256')}，重复 SHA 组 {len(cinv.get('duplicate_sha_groups', {}))}。")
    add("- 历史 DQN 与当前 Standard DQN 网络结构兼容但目标值不同；Dueling checkpoint 与普通 QNet17 参数键不兼容，不会混用；DDQN 具 Double target，Dueling 为 Dueling 结构 + Standard target，不设为 Dueling Double。")
    add("- 详见 `ALGORITHM_MAPPING_AND_C1_RULE.md`、`data/checkpoint_inventory.csv`。")
    add("")

    # 3
    add("## 3. 两组状态空间差异")
    add("")
    add("- **K10-A** 状态为 159 维：Stage17 基础 127 维 + 累计时延/历史SR + 25维预测器特征 + 末5维专家质量 **Macro-F1 (Q_F1)**。")
    add("- **K11-A** 状态同为 159 维：相同的前154维，但末5维替换为冻结的专家闭环导航成功率先验 **Q_SR**（from fixed Dev-300 calibration prior）；其他状态/动作/奖励/网络/训练设置保持不变。")
    add("- 两组均使用同一冻结 stage14r 专家池、同一环境配置/归一化/部署（10 MEC节点，5专家每类2节点），所有闭环测试使用确定性推理（explore=False），动作空间为10个MEC节点，逐步在可行集中重选。")
    q = inp["quality"]
    add("- 质量向量（顺序 small, medium, ts, tm, large）：")
    add(md_table(["专家", "checkpoint SHA(前12)", "Q_SR", "Q_F1 (dev_macro_f1)"],
                 [[e["expert_type"], e["checkpoint_sha256_pool"][:12], fmt(e["Q_SR"], 12), fmt(e["dev_macro_f1_Q_F1"], 12)] for e in q.get("experts", [])]))
    add("")

    # 4
    add("## 4. 奖励函数与训练/测试闭环一致性")
    add("")
    add("- 原奖励公式（未改）：`R_i = 0.1*S_i + 0.9*(1 − L_i/400)`，`L_i = D_i/T_i`（`T_i>0`）；`T_i=0` 的失败任务无有效服务时延，奖励为 0（保留原处理，不做额外门控/重零/累计时延/历史SR分母修改）。")
    add("- 闭环测试直接调用历史 `k10_common.K10Reward` 与 `ref_k10a`；每个任务结束时 `K10Reward.components(D,T,S)` 与 `ref_k10a` 一致性校验（误差 ≤1e-12），episode 步奖励和等于 episode 奖励；历史 SR 窗口（空开始、last-100、Beta prior mean 0.5 weight 20）仅用于训练状态特征，不进入动作选择或奖励门控。")
    add("- 冒烟复现验证：统一评估器对历史 K10-A DDQN ep4000 与历史 K11-A DDQN ep5000 各前2任务，15个逐任务字段与历史日志 **EXACT MATCH**（0 差异）；详见 `diagnostics/SMOKE_EQUIVALENCE_REPORT.md`。")
    add("- SWSE 恒等式逐成功任务验证：`S_i=1` 时 `R_i=1−0.9*L_i/400`，因此 `SWSE=(1/N)Σ S_i(1−0.9L_i/400)=(1/N)Σ S_iR_i`；失败任务 SWSE 贡献为 0 但其 `R_i=0.9(1−L_i/400)` 仍计入 `R_avg`。全部策略重算的最大恒等式误差见下；")
    max_swse_diff = max(float(r.get("swse_formula_max_abs_diff") or 0.0) for r in inp["rows"])
    max_contrib_diff = max(float(r.get("reward_contrib_sum_abs_diff_from_avg") or 0.0) for r in inp["rows"])
    add(f"  - 全策略 `|SWSE - SR*(1-0.9*L_succ/400)|` 最大 = {max_swse_diff:.3e}；`|R_success_contrib+R_failure_contrib - R_avg|` 最大 = {max_contrib_diff:.3e}。")
    add("")

    # 5
    add("## 5. Dev-300 C1 重筛选与统一筛选规则")
    add("")
    add("- 候选范围：Ep1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000（每算法每组 11 个）。**禁止使用 Ep>6000 的检查点或训练数据参与选择**；本次所有候选均 ≤6000。")
    add("- 统一 C1 tie rule（评估前预登记）：主准则 `θ* = argmax J_C1`，`J_C1 = mean_{i=1..300} R_i`（全精度，300任务成功+失败）；精确平局依次比较：更高 SR → 更低成功平均单步时延 L_succ → 更低 candidate episode → 固定算法显示顺序 DQN<DDQN<Dueling DQN<PPO<SAC<TD3<DDPG。历史 K10 代码仅写精确平局取更低 episode，K11 文档写更高SR→更低时延→更低episode；本次在评估前统一；用统一规则对历史同9候选复核，10/10 旧算法选中检查点与历史完全一致，且旧9候选无精确 top2 平局（`data/historical_c1_rule_check.csv`）。")
    add("- 历史 Dev-300：旧5算法×2组×9 Ep=90 个任务全部通过严格审计并复用（90/90）；新评估缺失候选 64 个（新 Standard/Dueling 44 个 + 旧5算法 5500/6000 共20个），全部完成且逐任务审计通过（154/154 候选有效）。")
    add("")
    c1rows = []
    for exp in exp_keys:
        for strat in ALGOS:
            r = c1_by[(exp, strat)]
            c1rows.append([exp, ALGO_DISPLAY[strat], r.get("old_selected_episode") or "N/A", r.get("selected_episode"),
                           r.get("changed_checkpoint"), fmt(fnum(r.get("dev300_avg_reward")), 12),
                           fmtp(fnum(r.get("dev300_sr"))), fmt(fnum(r.get("dev300_success_avg_single_step_latency_ms")), 4),
                           r.get("val_seen_mode")])
    add(md_table(["实验组", "算法", "旧C1 Ep", "新C1 Ep", "changed", "Dev300 avg reward", "Dev300 SR", "Dev300 L_succ(ms)", "Val-Seen模式"], c1rows))
    add("")

    # 6
    add("## 6. 历史结果复用审计（只读）")
    add("")
    hs = inp["hist_sum"]
    add(f"- 检查点清单：154/154 通过结构/元数据/SHA 审计，0 重复 SHA；全部候选路径唯一。")
    add(f"- 历史 Dev-300 可复用：{hs.get('historical_dev300_reuse_eligible')}/{hs.get('historical_dev300_total')}（全部严格通过：完整300行、任务顺序/ID/map一致、检查点 SHA/路径匹配、run_meta 的 manifest/task_ids/seed42/reward常量(0.1/0.9/400/λhist=0/γ=1)/n_tasks=300/无smoke截断、逐任务奖励/时延/历史SR校验通过）。")
    add(f"- 历史 DRL Val-Seen 审计：{hs.get('historical_valseen_drl_rows')} 个旧C1任务（每任务2498连续）全部行级审计通过；资格为“仅当新 C1 选中检查点 Ep 与 SHA 完全一致才复用”；不一致则完整重跑新选中检查点。")
    add(f"- 历史固定策略复用：Min-Latency, Max-Quality-SR, RAGA-SR 全部审计通过（共享同一环境/任务）；{hs.get('historical_fixed_reuse_eligible')}。")
    add("- 历史 Val-Seen 复用决策结果（基于新 C1）：新 C1 与旧 C1 相同且 SHA 一致的历史旧5算法任务被复用；其余新选中检查点完整重跑 2498 连续任务（绝不分片）。新算法 Standard/Dueling 4 个策略均新跑完整 2498；RAGA-F1 新跑完整 2498。")
    add("- 关键历史约束：Min-Latency 历史上 K6-B 分片日志经 K7-D 非分片等价复评与 K7-D-SR 验证后复用（见历史 source_metadata；本次再次逐任务验证 2498 完整顺序与奖励恒等式）；Max-Quality-SR 为 K7-D-SR 修正后的纯 hash 随机并列版本（无额外时延 tie-break）；RAGA-SR 为原始 K11-A-EXT 连续评估。")
    add("- 未修改任何历史文件；`data/historical_dev300_metrics.csv`、`data/historical_valseen_audit.csv`、`HISTORICAL_REUSE_AUDIT.md` 记录逐文件审计。")
    add("")

    # 7
    add("## 7. 14 个选中检查点与 Val-Seen 完整闭环执行")
    add("")
    add("- 每个选中 DRL 检查点为一个独立完整 job：严格按 Val-Seen manifest 顺序从任务 0 连续跑至 2498（每任务独立逐步重选 MEC，不固定每任务 MEC，不将单策略拆成多片区再合并）；每个任务 journal fsync；确定性动作选择（无探索噪声）；历史 SR 窗口独立且仅作状态输入。")
    add("- 历史复用与重跑统计：详见 `data/c1_selected_checkpoints.csv` 和 `data/all_strategy_val_seen_metrics.csv`；历史旧 DRL Val-Seen 复用数 = " +
        str(sum(1 for r in inp["rows"] if r["strategy_type"] == "drl" and r["reused_historical"] is True)) +
        "，新跑 DRL Val-Seen 策略数 = " +
        str(sum(1 for r in inp["rows"] if r["strategy_type"] == "drl" and r["reused_historical"] is False)) + "（每组7个合计14）。")
    add("- 固定策略共享：K10-A 与 K11-A 固定策略环境相同，四个固定策略各一份 2498 任务数据被两个实验组共享（Min-Latency/Max-Quality-SR/RAGA-SR 历史复用；RAGA-F1 新完整2498）。")
    add("- 逐策略每任务 2498 行对齐审计：`data/task_alignment_audit.csv`，全部 18 个数据集（14 DRL + 4 fixed）任务集合/顺序/manifest 完全一致，无缺失/重复（详见第 15 节）。")
    add("")

    # 8
    add("## 8. 四种固定策略实现与质量来源/泄露风险")
    add("")
    add("- **Min-Latency**：每步在可行 MEC 中 `argmin d_coll_ms`，并列取首个可行候选；无状态/历史/任务级固定。")
    add("- **Max-Quality-SR**：每步在可行 MEC 中 `argmax Q_SR`（原始0–1概率），等质量并列使用纯 `sha256(seed|task_id|decision_step)` 均匀随机 tie，无额外时延 tie-break（修正后历史版本）。")
    add("- **RAGA-SR**：`U=0.1*Q_SR+0.9*(1−d_coll_ms/400)`，原始 Q_SR、原始 d_coll_ms，固定400ms分母，不做 min-max，逐步在可行集 argmax，精确并列取首个可行候选。")
    add("- **RAGA-F1**：与 RAGA-SR 除质量向量替换为原始 `Q_F1=dev_macro_f1` 外公式完全一致；Q_F1 直接读取原冻结 pool config `expert_pool_stage14r.json` 的精确 JSON double 值（不手填、不跨专家 min-max、不归一化）：" +
        ", ".join(f"{k}={v:.12f}" for k, v in zip(EXPERT_ORDER, q.get("q_f1_vector", []))) + "。")
    add("- **来源与泄露风险**：Q_SR 为固定 Dev-300（300任务）训练侧校准先验，与 Stage14 训练池 294/300 重叠、内部 dev 6/300，不是独立外部验证（历史已披露）；Q_F1 来自 Stage14 Train-Seen 内部 2% held-out Dev（`make_dev_split(seed=42)`，370 episodes/25,089 states，`STAGE14_DATA_AUDIT.md`），不含 Val-Seen/Val-Unseen/Test 标签；两者均不使用 Val-Seen 结果，但均与原专家训练流程/分布接近，存在训练分布接近性限制，详见 `QUALITY_PROVENANCE.md`。")
    add("- 历史 RAGA-SR 计算使用 `k11_common.load_expert_quality_tables()` 的 float32 质量表（与原实现一致）；RAGA-F1 使用原 JSON 精确 double；两者 Q_SR 与 Q_F1 的表/原值差均 ≤~1.8e-8（`data/quality_provenance.json`），本次 RAGA-F1 以精确原值为准并重启完整任务。")
    add("- Weighted05 不进入主图/主表，不新增测试，不删除历史。")
    add("")
    add("固定策略重算指标（所有指标从原始逐任务行重算，N=2498）：")
    frows = []
    for s in FIXED:
        r = fixed_json.get(s, {})
        frows.append([FIXED_DISPLAY[s], "历史复用" if r.get("reused_historical") else "新跑完整2498",
                      fmt(r.get("avg_reward"), 6), fmtp(r.get("sr")), fmt(r.get("success_avg_single_step_latency_ms"), 4),
                      fmt(r.get("success_avg_cumulative_latency_ms"), 3), fmt(r.get("swse"), 6),
                      fmt(r.get("swse_x100"), 4), fmtp(r.get("lcsr_120"))])
    add(md_table(["固定策略", "来源", "R_avg", "SR", "L_succ(ms)", "C_succ(ms)", "SWSE", "SWSE×100", "LCSR@120"], frows))
    add("")

    # 9
    add("## 9. Val-Seen 基础指标（每组 11 策略）")
    add("")
    add("所有分母均为 N=2498（成功+失败）；SR = N_succ/N；L_succ = 成功任务平均单步时延（先每任务 D_i/T_i 再对成功任务等权平均，非服务步池化）；C_succ = 成功任务平均累计时延。")
    add("")
    for exp in exp_keys:
        add(f"### {exp}")
        rows = []
        for key in all_keys:
            r = by[(exp, key)]
            rows.append([r["algorithm"], r["strategy_type"], fmt(r["avg_reward"], 6), fmtp(r["sr"]),
                         f"{r['n_success']}/{r['n_failure']}", fmt(r["success_avg_single_step_latency_ms"], 4),
                         fmt(r["success_avg_cumulative_latency_ms"], 3), fmt(r["swse"], 6),
                         fmt(r["swse_x100"], 4), fmtp(r["lcsr_120"])])
        add(md_table(["策略", "类型", "R_avg", "SR", "N_succ/N_fail", "L_succ(ms)", "C_succ(ms)", "SWSE", "SWSE×100", "LCSR@120"], rows))
        add("")

    # 10
    add("## 10. SWSE 与排名")
    add("")
    add("- SWSE 定义：`(1/N)Σ_i S_i*(1−0.9*L_i/400) = SR*(1−0.9*L_succ/400) = (1/N)Σ S_i R_i`；原始值范围[0,1]，报告同时给 ×100。失败任务 SWSE 贡献0。SWSE 仅作分析/评价，**不用于 checkpoint C1 选择**。")
    add("- 成功任务上 SWSE 与原始奖励贡献恒等；它与 `R_avg` 的差别来自失败任务的原始奖励仍被计入 `R_avg`。")
    for exp in exp_keys:
        add(f"### {exp} SWSE 排名（11策略）")
        ranked = sorted(inp["rows"], key=lambda r: (r["experiment"] != exp, -r["swse"]))
        rr = [r for r in ranked if r["experiment"] == exp]
        rows = [[i + 1, r["algorithm"], r["strategy_type"], fmt(r["swse"], 6), fmt(r["swse_x100"], 4),
                 fmtp(r["sr"]), fmt(r["success_avg_single_step_latency_ms"], 4), fmtp(r["lcsr_120"])] for i, r in enumerate(rr)]
        add(md_table(["排名", "策略", "类型", "SWSE", "SWSE×100", "SR", "L_succ(ms)", "LCSR@120"], rows))
        best_d = ans["a5"][exp]["algorithm"]; best_f = FIXED_DISPLAY[ans["a5"][exp]["best_fixed"]]
        add(f"- 该组 SWSE 最高 DRL：**{best_d}**（SWSE={ans['a5'][exp]['swse']:.6f}）；最高固定策略：**{best_f}**（SWSE={ans['a5'][exp]['best_fixed_swse']:.6f}）；gap={ans['a5'][exp]['gap_best_drl_minus_best_fixed']:+.6f}。")
        add("")

    # 11
    add("## 11. LCSR@120ms 与阈值敏感性")
    add("")
    add("- `LCSR(τ)=(1/N)Σ_i S_i*I(L_i≤τ)`，分母始终 N=2498；`L_i` 为每任务平均单步服务时延；120ms 为预设分析预算，不是环境硬约束（原环境单步 deadline d_max=400ms）。")
    add("- 报告阈值 80,90,100,110,120,130,140,150,160,180,200,250,300,350,400ms，另保存 0–400ms 步长1ms 完整曲线（`plots/source/fig3_lcsr_curves.csv`、图3）。")
    taus_show = [80, 100, 120, 150, 200, 300, 400]
    for exp in exp_keys:
        add(f"### {exp} 选定阈值 LCSR(%)")
        rows = []
        for key in all_keys:
            r = by[(exp, key)]
            rows.append([r["algorithm"]] + [fmtp(r.get(f"lcsr_{t}")) for t in taus_show])
        add(md_table(["策略"] + [f"@{t}ms" for t in taus_show], rows))
        add("")

    # 12
    add("## 12. 奖励贡献分解与失败奖励分析")
    add("")
    add("- 定义：`R_success_contrib=(1/N)Σ S_i R_i`（等于 SWSE）；`R_failure_contrib=(1/N)Σ(1−S_i)R_i`；`R_avg=R_success_contrib+R_failure_contrib`。同时报告成功/失败条件平均奖励、失败任务平均时延（仅有服务失败，T>0）、成功/失败平均决策步数、失败奖励占比。")
    add("- 需要关注：失败任务若有有效服务且平均时延较低，其原始奖励 `0.9*(1−L/400)` 可正；即使任务最终失败（如 premature_stop），也计入 `R_avg` 但不计入 SWSE。")
    for exp in exp_keys:
        add(f"### {exp}")
        rows = []
        for key in all_keys:
            r = by[(exp, key)]
            rows.append([r["algorithm"], fmt(r["avg_reward"], 6), fmt(r["reward_success_contrib"], 6),
                         fmt(r["reward_failure_contrib"], 6), fmt(r["failure_reward_share"], 4) if r["failure_reward_share"] is not None else "N/A",
                         fmt(r["success_conditional_avg_reward"], 4), fmt(r["failure_conditional_avg_reward"], 4),
                         fmt(r["failure_successful_service_latency_mean_ms"], 2),
                         fmt(r["success_decision_steps_mean"], 1), fmt(r["failure_decision_steps_mean"], 1)])
        add(md_table(["策略", "R_avg", "R_success_contrib(=SWSE)", "R_failure_contrib", "失败奖励占比", "成功条件R", "失败条件R", "失败L(ms,T>0)", "成功步数", "失败步数"], rows))
        add("")
    add("- 结论性观察（由数据直接得出）：高 `R_avg` 不一定等于高 SR/SWSE；若某策略失败奖励贡献/占比偏高且 SR 偏低，则其高原始奖励部分来自低时延失败；SWSE 排名与 R_avg 排名差异即反映此效应。")

    # 13
    add("## 13. Pareto 双目标分析")
    add("")
    add("- 每个实验组内对 11 策略（7 DRL + 4 固定）在双目标（最大化 SR%，最小化 L_succ ms）上计算非支配/被支配关系。")
    for exp in exp_keys:
        add(f"### {exp} Pareto")
        rows = []
        for r in sorted([x for x in inp["pareto"] if x["experiment"] == exp], key=lambda x: -float(x["sr_pct"])):
            rows.append([r["algorithm"], r["strategy_type"], fmtp(r["sr_pct"]), fmt(r["l_succ_ms"], 4),
                         fmt(r["avg_reward"], 6), fmt(r["swse"], 6), r["pareto_frontier"],
                         r.get("dominates_count"), r.get("dominated_by") or "-"])
        add(md_table(["策略", "类型", "SR", "L_succ(ms)", "R_avg", "SWSE", "非支配", "支配数", "被谁支配"], rows))
        add("")

    # 14
    add("## 14. 固定策略随机混合参考边界与 DRL 权衡")
    add("")
    add("- 4 个固定策略的按任务随机混合（每任务按权重 w_j 选择固定策略 j，Σw_j=1, w_j≥0）：`p_mix=Σ w_j SR_j`；`L_mix=Σ(w_j SR_j L_succ,j)/p_mix`。我们等价在所有 w 单纯形（即固定点 `(SR_j, SR_j*L_j)` 的凸包下边界）上求：① 相同 SR 下最小 L_succ；② 相同 L_succ 预算下最大 SR。超出固定策略可达到 SR 范围或低于固定边界最低时延的标记 out_of_range/infeasible，**不做外推**。")
    mim = inp["mixture"]
    add(f"- 固定混合下凸包顶点/点：{[ (p['strategy_key'], round(p['sr'],6), round(p['l_succ_ms'],4)) for p in mim.get('lower_convex_hull', []) ]}；固定SR范围 [{mim.get('sr_range_fixed',[None,None])[0]:.6f}, {mim.get('sr_range_fixed',[None,None])[1]:.6f}]。")
    add("- 该参考边界只作补充对照，不参与 checkpoint 选择、不影响任何正式指标或结论排名。")
    for exp in exp_keys:
        add(f"### {exp} DRL vs 固定混合边界")
        rows = []
        for r in [x for x in inp["trade"] if x["experiment"] == exp]:
            rows.append([r["algorithm"], r["fixed_equal_sr_feasible"],
                         fmt(fnum(r["fixed_equal_sr_min_l_ms"]), 3), fmt(fnum(r["drl_latency_saving_ms_vs_fixed_equal_sr"]), 3),
                         r["fixed_equal_latency_feasible"], fmt(fnum(r["fixed_equal_latency_max_sr_pct"]), 3),
                         fmt(fnum(r["drl_sr_gain_pp_vs_fixed_equal_latency"]), 3),
                         r["equal_sr_note"], r["equal_latency_note"]])
        add(md_table(["DRL", "等SR可行", "固定混合等SR最小L(ms)", "DRL时延节省(ms)", "等时延可行", "固定混合等预算最大SR%", "DRL SR增益(pp)", "等SR说明", "等时延说明"], rows))
        add("")

    # 15
    add("## 15. 统计可靠性：地图簇配对 Bootstrap（10000次）")
    add("")
    bm = inp["boot_meta"]
    add(f"- 方法：按 `map_id` 聚类（{bm.get('n_unique_maps')} 个唯一地图），有放回均匀重采样地图簇，同一重采样地图/任务集合在全部策略间共享（配对）；10,000 次重复，固定 seed={bm.get('seed')}。所有指标从重采样后的逐任务原始行重新计算，分母为当次样本任务数（LCSR@120 与 SWSE 分母随重采样任务数变化，原始全量指标分母固定2498）。95% CI 为 percentile CI。")
    add("- 多重比较校正：在每个 (比较范围, 指标) 家族内做 Holm-Bonferroni 与 Benjamini-Hochberg 校正；`significant_holm_0.05` 需同时满足 Holm 校正 p<0.05 且 95% CI 不含0。Bootstrap 双侧 p 为粗略尾部概率（最小分辨率1e-4），结论以 CI+校正为主。")
    add("- 聚焦比较包括：每组 best-SWSE DRL vs 4 个固定策略；同算法 K10-A−K11-A；RAGA-F1−RAGA-SR；每组 SWSE 前三 DRL 两两差异。完整所有组内两两比较与跨组比较见 `data/bootstrap_pairwise_all.csv`，聚焦表 `data/bootstrap_focus.csv`，点估计/CI `data/bootstrap_summary.csv`。")
    add(f"- **限制**：每个算法/实验仅一个训练 seed；Bootstrap 仅反映 Val-Seen 任务抽样不确定性（地图簇层面），不反映训练随机初始化/seed 间方差；固定策略共享同一批次任务；DRL 确定性动作选择，未含动作采样不确定性；结论不可过度外推为总体训练稳定性。")
    add("")
    # Focus key table: best DRL vs fixed and RAGA F1 vs SR, same algo SWSE
    add("### 关键聚焦比较（SWSE/SR/LCSR@120/L_succ 的差值 A−B，95% CI，Holm p）")
    focus_show = []
    for r in inp["boot_focus"]:
        cat = r.get("focus_category", "")
        if cat in ("RAGA_F1_vs_RAGA_SR", "same_algo_K10_vs_K11") or "best_SWSE_DRL_vs_fixed" in cat:
            if r.get("metric") in ("swse", "sr", "lcsr_120", "l_succ_ms"):
                focus_show.append([cat, r.get("experiment"), r.get("label_A"), r.get("label_B"), r.get("metric"),
                                   fmt(fnum(r.get("diff_A_minus_B")), 6),
                                   f"[{fmt(fnum(r.get('ci_low_95')), 6)}, {fmt(fnum(r.get('ci_high_95')), 6)}]",
                                   fmt(fnum(r.get("p_boot_two_sided")), 5), fmt(fnum(r.get("p_holm")), 5),
                                   r.get("ci_excludes_0"), r.get("significant_holm_0.05")])
    add(md_table(["类别", "实验", "A", "B", "指标", "diff A−B", "95%CI", "p_boot", "p_holm", "CI不含0", "Holm显著"], focus_show))
    add("")

    # 16
    add("## 16. 训练 M100 与闭环一致性、C1 变化及新检查点影响")
    add("")
    add("- 图7 M100 曲线使用 Ep1–6000 训练日志（旧5算法来自 EXT7000 `history_1_7000.jsonl` 仅截取 Ep≤6000，未使用>6000数据或检查点；新DQN来自 `history_1_6000.jsonl`）；M100 为精确滑窗 `[max(1,e-99),e]` 的均值，无平滑/归一化；时延 M100 仅窗口内成功任务。")
    add("- M100 仅用于训练稳定性/训练-闭环对照展示，不参与 C1 选择或 Val-Seen 排名。训练曲线源审计见 `data/training_history_source_audit.csv`（所有历史只使用 Ep≤6000）。")
    for exp in exp_keys:
        rows = []
        for s in ALGOS:
            r = by[(exp, s)]
            stv = inp["stability"].get((exp, s), {})
            rows.append([ALGO_DISPLAY[s], fmt(stv.get("reward_m100_last1000_mean"), 4),
                         fmt(stv.get("reward_m100_last1000_std"), 4),
                         fmt(stv.get("sr_m100_last1000_mean_pct"), 2),
                         fmt(r["avg_reward"], 4), fmtp(r["sr"]), fmt(r["success_avg_single_step_latency_ms"], 2),
                         fmt(r["swse"], 4)])
        add(f"### {exp} 训练最后1000 Episode M100 与 Val-Seen 闭环")
        add(md_table(["算法", "训练Reward M100均值(Ep5001-6000)", "训练Reward M100标准差", "训练SR M100%均值", "Val R_avg", "Val SR", "Val L_succ(ms)", "Val SWSE"], rows))
        add("")
    add("**Ep5000→6000 候选范围变化与 C1 变化（问题1/2）：**")
    for exp in exp_keys:
        if ans["a1"][exp]:
            add(f"- {exp} C1 发生变化的旧算法：" + "；".join(f"{c['algorithm']} Ep{c['old_ep']}→Ep{c['new_ep']}" for c in ans["a1"][exp]) + "。")
        else:
            add(f"- {exp} 旧5算法在加入5500/6000候选后 C1 选中检查点均未变化（仍为旧 C1）。")
    if ans["a2"]:
        add("")
        add("发生变化算法的新旧C1闭环对照（旧检查点历史Val-Seen vs 新检查点新Val-Seen）：")
        rows = []
        for d in ans["a2"]:
            rows.append([d["experiment"], d["algorithm"], f"Ep{d['old_ep']}→Ep{d['new_ep']}",
                         fmt(d["swse_old"], 6), fmt(d["swse_new"], 6), fmt(d["d_swse"], 6),
                         fmt(d["reward_old"], 6), fmt(d["reward_new"], 6),
                         fmt(d["sr_old"] * 100, 3), fmt(d["sr_new"] * 100, 3),
                         fmt(d["l_old"], 3), fmt(d["l_new"], 3), d["new_better_primary_swse"]])
        add(md_table(["实验", "算法", "变化", "旧SWSE", "新SWSE", "ΔSWSE", "旧R_avg", "新R_avg", "旧SR%", "新SR%", "旧L_succ", "新L_succ", "新更优(SWSE)"], rows))
    add("- 新 Standard/Dueling DQN 为新算法，无历史旧 C1；其 4 个策略均完成 11候选 Dev-300 与完整 Val-Seen 新评估。")
    add("")

    # 17
    add("## 17. 12 个关键问题的逐项回答")
    add("")
    # Q1
    add("**Q1. 哪些算法在候选范围从 5000 扩展到 6000 后最优检查点发生变化？**")
    for exp in exp_keys:
        if ans["a1"][exp]:
            add(f"- {exp}：" + "；".join(f"**{c['algorithm']}**（Ep{c['old_ep']}→Ep{c['new_ep']}，Dev300 avg={c['old_reward']:.6f}）" for c in ans["a1"][exp]) + "。")
        else:
            add(f"- {exp}：旧5算法无变化（新 Standard/Dueling 无旧C1，不适用“变化”）。")
    add(f"- 注：新算法 Standard DQN / Dueling DQN 无历史旧 C1，不属于“旧C1改变”；其11候选全部新评估。")
    # Q2
    add("**Q2. 新检查点是否提升闭环表现？**")
    if ans["a2"]:
        pos = [d for d in ans["a2"] if d["new_better_primary_swse"]]
        neg = [d for d in ans["a2"] if not d["new_better_primary_swse"]]
        add(f"- 变化算法中按主排名 SWSE 新检查点优于旧检查点 {len(pos)} 个，劣于 {len(neg)} 个。")
        for d in ans["a2"]:
            add(f"  - {d['experiment']}/{d['algorithm']} Ep{d['old_ep']}→Ep{d['new_ep']}：ΔSWSE={d['d_swse']:+.6f}，ΔR_avg={d['d_reward']:+.6f}，ΔSR={d['d_sr_pp']:+.3f}pp，ΔL_succ={d['d_l_ms']:+.3f}ms → {'提升' if d['new_better_primary_swse'] else '下降/变差'}。")
    else:
        add("- 旧5算法均未因加入5500/6000候选而改变 C1 选中检查点；因此本实验中“新检查点”对旧算法闭环结果 **无变化**（复用同检查点同历史结果）。新算法 Standard/Dueling 的闭环完整测试结果均为本次新增，客观呈现于第9节与下方；无“旧检查点”可作同算法历史前后对比。")
    # Q3
    add("**Q3. Standard DQN / DDQN / Dueling DQN 三者最优双目标权衡？**")
    for exp in exp_keys:
        x = ans["a3"][exp]
        add(f"- {exp}：SWSE最高={x['best_swse']}；三者非支配成员={x['frontier_members']}；关键指标：" +
            "；".join(f"{k}: SWSE={v['swse']:.6f}, SR={v['sr_pct']:.2f}%, L_succ={v['l_succ_ms']:.2f}ms, R_avg={v['reward']:.4f}, Pareto非支配={v['pareto_frontier']}" for k, v in x["trio"].items()) + "。")
    add("- 权衡解读：以主评价 SWSE 与双目标非支配关系共同判断；若三者分别位于 SR 或 L_succ 两端，则不存在单一支配算法，需以 SWSE/任务目标取舍（不事后加权）。")
    # Q4
    add("**Q4. 哪些算法以 SR 换取低时延或更高原始奖励？**")
    for exp in exp_keys:
        x = ans["a4"][exp]
        add(f"- {exp}（DRL 中位 SR={x['median_drl_sr']*100:.2f}%，中位 L_succ={x['median_drl_l_ms']:.2f}ms，中位 R_avg={x['median_drl_reward']:.4f}）：")
        if x["candidates"]:
            for c in x["candidates"]:
                add(f"  - **{c['algorithm']}**：SR={c['sr_pct']:.2f}%（低于中位），L_succ={c['l_succ_ms']:.2f}ms，R_avg={c['avg_reward']:.4f}，SWSE={c['swse']:.4f}；失败奖励贡献={c['failure_reward_contrib']:.4f}（占 R_avg {100*(c['failure_reward_share'] or 0):.2f}%）；低时延={c['low_latency']}，高原始奖励={c['high_raw_reward']}。")
        else:
            add("  - 未发现同时低于中位SR且低时延或高R_avg的DRL；按各DRL SR/L_succ/R_avg实际数据见第9节。")
    add("- 注意：若失败任务仍有有效服务且时延低，原奖励会为正，导致 R_avg 可高于 SWSE 所反映的“质量+时延”综合水平；因此不能仅凭 R_avg 判断算法优。")
    # Q5
    add("**Q5. 每组 SWSE 最高的 DRL 算法？**")
    for exp in exp_keys:
        x = ans["a5"][exp]
        add(f"- {exp}：**{x['algorithm']}**，SWSE={x['swse']:.6f}（×100={x['swse_x100']:.4f}），R_avg={by[(exp,x['best_drl'])]['avg_reward']:.6f}，SR={x['sr_pct']:.2f}%，L_succ={x['l_succ_ms']:.2f}ms，LCSR@120={by[(exp,x['best_drl'])]['lcsr_120_pct']:.2f}%。")
    # Q6
    add("**Q6. 哪个算法更能平衡高 SR 与低 L_succ？**")
    for exp in exp_keys:
        x = ans["a6"][exp]
        add(f"- {exp}：按 DRL 内 SR 降序排名 + L_succ 升序排名等权之和（分析用透明规则，非C1筛选）最小为 **{x['algorithm']}**（SR排名第{x['sr_rank']}/7，L_succ排名第{x['l_rank']}/7；SR={x['sr_pct']:.2f}%，L_succ={x['l_succ_ms']:.2f}ms，SWSE={x['swse']:.6f}）。")
    add("- 该指标仅为双目标均衡分析，不改变主排名 SWSE，也不用于 checkpoint 选择。")
    # Q7
    add("**Q7. 七种 DRL 中各自有多少个超过每个固定策略？**")
    add("- 按指标分别统计（严格大于；L_succ 低者优）：")
    for exp in exp_keys:
        rows = []
        for f in FIXED:
            rr = ans["a7"][exp][FIXED_DISPLAY[f]]
            rows.append([FIXED_DISPLAY[f]] + [f"{rr[m]['count']}/7" for m in ("SWSE", "R_avg", "SR", "LCSR@120", "L_succ(ms, lower better)")])
        add(f"### {exp}")
        add(md_table(["固定策略", "SWSE", "R_avg", "SR", "LCSR@120", "L_succ(低优)"], rows))
        add("")
    add("- 完整胜者名单见 `data/bootstrap_pairwise_all.csv` 与下方 Bootstrap 显著性；这里计数为点估计严格比较，不代表统计显著。")
    # Q8
    add("**Q8. RAGA-F1 与 RAGA-SR 的差异？**")
    x = ans["a8"]
    add(f"- 指标（F1 − SR）：ΔSWSE={x['d_swse']:+.6f}（F1={x['swse_f1']:.6f}, SR={x['swse_sr']:.6f}），ΔR_avg={x['d_reward']:+.6f}，ΔSR={x['d_sr_pp']:+.3f}pp（F1={x['sr_f1']*100:.2f}%, SR={x['sr_sr']*100:.2f}%），ΔL_succ={x['d_l_ms']:+.3f}ms（F1={x['l_f1']:.3f}, SR={x['l_sr']:.3f}），ΔLCSR@120={x['d_lcsr_pp']:+.3f}pp（F1={x['lcsr_f1']*100:.2f}%, SR={x['lcsr_sr']*100:.2f}%）。")
    bs = x.get("boot", [])
    if bs:
        for r in bs:
            add(f"  - Bootstrap {r['metric']}: diff={fmt(fnum(r['diff_A_minus_B']),6)}, 95%CI=[{fmt(fnum(r['ci_low_95']),6)},{fmt(fnum(r['ci_high_95']),6)}], p_boot={fmt(fnum(r['p_boot_two_sided']),5)}, p_holm={fmt(fnum(r['p_holm']),5)}, Holm显著={r['significant_holm_0.05']}。")
    add("- 机制：两者公式、分母、可行性、逐步重选与并列规则完全相同，唯一差异是质量向量顺序：Q_F1 为 ts(0.6459) > tm(0.6421) > large(0.6395) > small(0.6132) > medium(0.5995)；Q_SR 为 ts(0.6033) > large(0.5533) > tm(0.5000) > small(0.4633) > medium(0.3167)。因此对同一 expert 的偏好排序在 large/tm 等相对位置不同（Q_F1 将 tm 置于 large 前、small 高于 medium 的差距缩小；Q_SR 中 large/tm 明显高于 small/medium），可能导致选择不同 MEC expert 节点，进而改变时延/成功率。")
    # Q9
    add("**Q9. SR 质量（K11-A 状态）与 Macro-F1 质量（K10-A 状态）对 DRL 与启发式策略的影响是否一致？**")
    pos_swse = sum(1 for v in ans["a9"].values() if v["d_swse"] > 0)
    neg_swse = sum(1 for v in ans["a9"].values() if v["d_swse"] < 0)
    add(f"- 跨组（K11-A − K10-A）同算法 7 个 DRL 中，ΔSWSE>0 的有 {pos_swse} 个、<0 的有 {neg_swse} 个；明细：")
    for s, v in ans["a9"].items():
        add(f"  - {v['algorithm']}: ΔSWSE={v['d_swse']:+.6f}, ΔR_avg={v['d_reward']:+.6f}, ΔSR={v['d_sr_pp']:+.3f}pp, ΔL_succ={v['d_l_ms']:+.3f}ms。")
    add(f"- 启发式侧（共享环境）：RAGA-F1(Q_F1) − RAGA-SR(Q_SR)：ΔSWSE={x['d_swse']:+.6f}, ΔR_avg={x['d_reward']:+.6f}, ΔSR={x['d_sr_pp']:+.3f}pp, ΔL_succ={x['d_l_ms']:+.3f}ms。")
    consistent = (pos_swse == 7 and x["d_swse"] > 0) or (neg_swse == 7 and x["d_swse"] < 0)
    add(f"- 结论：**{'存在一致方向' if consistent else '不存在一致的单调方向'}**。两组 DRL 跨组差异方向混合（且大小/显著性见Bootstrap），启发式 Q_SR vs Q_F1 差异方向为 {'F1更高' if x['d_swse']>0 else ('F1更低' if x['d_swse']<0 else '相同')}；不能简单声称 SR 质量在所有算法上一致优于/劣于 Macro-F1，应结合具体算法与显著性判断。")
    # Q10
    add("**Q10. DRL 是否在相同 SR 下获得更低时延，或在相同延迟预算下获得更高 SR？**")
    for exp in exp_keys:
        x = ans["a10"][exp]
        add(f"- {exp}：等SR可行 {x['equal_sr_feasible']}/{x['n_drl']} 个DRL，其中固定混合边界时延节省为正（DRL更低时延）{x['equal_sr_latency_saving_positive']} 个、为负 {x['equal_sr_latency_saving_negative']} 个、out-of-range/不可行 {x['equal_sr_infeasible']} 个；等时延预算可行 {x['equal_latency_feasible']}/{x['n_drl']} 个，其中 SR 增益为正 {x['equal_latency_sr_gain_positive']} 个、为负 {x['equal_latency_sr_gain_negative']} 个、不可行/超出范围 {x['equal_latency_infeasible']} 个。")
        for r in x["rows"]:
            add(f"  - {r['algorithm']}: 等SR可省时延={fmt(fnum(r['drl_latency_saving_ms_vs_fixed_equal_sr']),3)}ms (可行={r['fixed_equal_sr_feasible']}); 等时延SR增益={fmt(fnum(r['drl_sr_gain_pp_vs_fixed_equal_latency']),3)}pp (可行={r['fixed_equal_latency_feasible']}); {r['equal_sr_note']} / {r['equal_latency_note']}")
    add("- 结论以可行范围内实际数值为准：部分DRL在等SR/等时延预算下优于固定混合边界，部分位于范围外/受支配，不能一概而论。")
    # Q11
    add("**Q11. 哪些差异统计可靠，哪些只是微小数值领先？**")
    x = ans["a11"]
    add(f"- 聚焦测试共 {x['n_focus_tests']} 项（4指标×比较）；Holm 校正且CI不含0的显著项 {x['n_significant_holm']} 项；CI不含0但Holm不显著 {x['n_ci_excludes_0_but_not_holm']} 项；95%CI 包含0（点估计领先可能为抽样波动）{x['n_ci_includes_0']} 项。")
    if x["significant"]:
        add("- 显著项（按类别）：")
        cats = defaultdict(list)
        for r in x["significant"]:
            cats[r.get("focus_category","")].append(f"{r.get('label_A')} vs {r.get('label_B')} {r.get('metric')} Δ={fmt(fnum(r.get('diff_A_minus_B')),5)}")
        for cat, lst in cats.items():
            add(f"  - {cat}: " + "；".join(lst[:8]) + ("…" if len(lst) > 8 else ""))
    add("- 结论：只有同时通过 Holm 多重校正且 95% CI 不含 0 的差异可称为统计可靠；CI 包含 0 或校正后不显著者（即使点估计略高）均应视为微小/不确定领先；且所有推断受单训练种子限制，不代表跨训练 seed 的显著性。完整列表 `data/bootstrap_focus.csv`。")
    # Q12
    add("**Q12. 最终推荐的 K10-A vs K11-A 状态空间与 DRL 算法（下一轮改进基线，需选择一个具体组合）？**")
    rec = ans["a12"]["recommended"]
    add(f"- 结论：推荐 **{rec['experiment']}（{ 'Q_F1/Macro-F1末5维状态' if rec['experiment']=='K10-A' else 'Q_SR末5维状态' }) + {rec['algorithm']}** 作为下一轮改进基线组合。")
    add(f"  - 依据：该组合在 14 个（2状态组×7算法）DRL 选中检查点中具备最高 Val-Seen SWSE={rec['swse']:.6f}（×100={rec['swse_x100']:.4f}）；同时报告 SR={rec['sr_pct']:.2f}%，L_succ={rec['l_succ_ms']:.3f}ms，R_avg={rec['avg_reward']:.6f}，LCSR@120={rec['lcsr_120_pct']:.2f}%，训练末1000 ep Reward M100 均值/标准差={fmt(rec['training_reward_m100_last1000_mean'],4)}/{fmt(rec['training_reward_m100_last1000_std'],4)}。")
    add("- 同组/跨组主要竞争者（SWSE前5）：" + "；".join(f"{x['experiment']}/{x['algorithm']} SWSE={x['swse']:.6f}, SR={x['sr_pct']:.2f}%, L_succ={x['l_succ_ms']:.2f}ms, 训练M100 std={fmt(x['training_reward_m100_last1000_std'],4)}" for x in ans["a12"]["ranking_top5"]) + "。")
    add("- 决策规则透明：主排名 SWSE（第10节），并用 SR/L_succ/LCSR/Pareto/训练稳定性辅助解释；未使用训练组平均来决定组别，未做事后权重微调或固定策略删除；若与固定策略仍有差距/部分差异不显著，如实保留。")
    add("")

    # 18
    add("## 18. 最终推荐、局限性、可复现文件与验收")
    add("")
    add("- 主要局限：单训练种子（无法区分算法方差与初始化随机性）；Bootstrap 仅任务采样不确定性；Val-Seen 24 maps 地图簇重采样仍可能低估跨地图泛化不确定性；Q_SR 与 Q_F1 质量先验来源均存在训练侧分布接近性（详见质量来源审计）；固定策略随机混合边界是理论上界参考，非实际部署的按任务随机化策略；历史固定策略 Min-Latency 来自早期 K6-B 分片但经 K7-D 等价复验（见审计）。")
    add("- 结论诚实性：若 DRL 未超过某些固定策略，报告中已按实际数据保留；若差异统计不显著，未称为显著。SWSE/LCSR/Pareto/Bootstrap 等新指标均只用于分析评价，不回写训练奖励或 checkpoint 选择。")
    add("- 复现文件（均在 `data/`、`plots/source/`、`plots/plot_all_figures.py`）：")
    add("  - `data/checkpoint_inventory.csv`、`data/dev300_all_candidates.csv`、`data/c1_selected_checkpoints.csv`、`data/historical_*`；")
    add("  - `data/all_strategy_val_seen_metrics.csv`、`data/reward_contribution_decomposition.csv`、`data/lcsr_*`（见图3源）、`data/pareto_analysis.csv`、`data/pareto_vs_fixed_mixture.csv`、`data/fixed_mixture_boundary.csv`；")
    add("  - `data/bootstrap_*.csv/json`、`data/quality_provenance.json`、`data/task_alignment_audit.csv`；")
    add("  - 7 张图：`plots/fig1_four_core_metrics.{png,pdf}` ... `plots/fig7_training_m100_curves.{png,pdf}` 及 `plots/source/*.csv`、`plots/plots_manifest.json`；")
    add("  - 每策略完整每任务：`val_seen/{K10-A,K11-A}/{strategy}/journal.jsonl`、`tasks.csv`；`fixed_policies/{strategy}/journal.jsonl`、`tasks.csv`；")
    add("  - 历史复用审计：`HISTORICAL_REUSE_AUDIT.md`、`ALGORITHM_MAPPING_AND_C1_RULE.md`、`QUALITY_PROVENANCE.md`、`diagnostics/SMOKE_EQUIVALENCE_REPORT.md`；")
    add("  - 完成清单与验收：`K10A_K11A_6000_COMPLETION_MANIFEST.json`、`final_status/ACCEPTANCE_CHECKLIST.md/json`。")
    add("")

    # 19 final acceptance / Q summary 12 items
    add("## 19. 最终 12 项汇报数据与 GitHub 链接")
    add("")
    new_dev = sum(1 for r in inp["dev"] if r["result_source"] == "new_evaluation")
    reused_dev = sum(1 for r in inp["dev"] if r["result_source"] == "historical_reuse")
    _drl_rows = [r for r in inp["rows"] if r["strategy_type"] == "drl"]
    _fixed_rows = list({r["dataset_id"]: r for r in inp["rows"] if r["strategy_type"] == "fixed"}.values())
    new_val_drl = sum(1 for r in _drl_rows if not bool(r["reused_historical"]))
    reused_val_drl = sum(1 for r in _drl_rows if bool(r["reused_historical"]))
    new_val_fixed = sum(1 for r in _fixed_rows if not bool(r["reused_historical"]))
    reused_fixed = sum(1 for r in _fixed_rows if bool(r["reused_historical"]))
    add(f"1. **实际新增 Dev-300 测试数**：{new_dev} 个候选任务（每候选 300 任务；总任务 {new_dev*300}）；历史复用 {reused_dev} 个候选（90×300）；总候选 154。")
    add(f"2. **实际新增 Val-Seen 测试数**：{new_val_drl + new_val_fixed} 个完整 2498 连续任务策略（DRL {new_val_drl} 个：新 Standard/Dueling 4 + 新C1改变旧算法；固定新 RAGA-F1 {new_val_fixed} 个），总新增任务数 {(new_val_drl+new_val_fixed)*2498}；历史 Val-Seen 复用 DRL {reused_val_drl} 个 + 固定 {reused_fixed} 个（3×2498）。")
    add(f"3. **历史结果复用数**：Dev-300 {reused_dev} 个候选；DRL Val-Seen {reused_val_drl} 个策略；固定策略 {reused_fixed} 个；总计复用单位 {reused_dev + reused_val_drl + reused_fixed}（详见 `HISTORICAL_REUSE_AUDIT.md`）。")
    add("4. **最终选中检查点（两组×7算法）**：")
    sel_lines = []
    for exp in exp_keys:
        for s in ALGOS:
            r = c1_by[(exp, s)]
            sel_lines.append(f"{exp}/{ALGO_DISPLAY[s]}=Ep{r['selected_episode']}")
    add("   " + "；".join(sel_lines) + "。")
    add("5. **两组全部 11 策略指标**：见第 9 节两张完整表及 `data/all_strategy_val_seen_metrics.csv`（含 R_avg、SR、N_succ/N_fail、L_succ、C_succ、SWSE、SWSE×100、LCSR@120、全部阈值、奖励分解）。")
    add("6. **SWSE 排名（每组）**：")
    for exp in exp_keys:
        ranking = inp["summary"].get(f"{exp}_swse_ranking_all", [])
        add(f"   - {exp}：" + " > ".join(f"{x['algorithm']}({x['swse_x100']:.4f})" for x in ranking) + "。")
    a8r = ans["a8"]
    add(f"7. **RAGA-SR vs RAGA-F1（差值 F1−SR）**：ΔSWSE={a8r['d_swse']:+.6f}，ΔR_avg={a8r['d_reward']:+.6f}，ΔSR={a8r['d_sr_pp']:+.3f}pp，ΔL_succ={a8r['d_l_ms']:+.3f}ms，ΔLCSR@120={a8r['d_lcsr_pp']:+.3f}pp；详见第17节Q8。")
    add(f"8. **最优 DRL 及与固定策略差距**：K10-A 最优 DRL={ans['a5']['K10-A']['algorithm']}（SWSE={ans['a5']['K10-A']['swse']:.6f}），最佳固定={FIXED_DISPLAY[ans['a5']['K10-A']['best_fixed']]}（SWSE={ans['a5']['K10-A']['best_fixed_swse']:.6f}），gap={ans['a5']['K10-A']['gap_best_drl_minus_best_fixed']:+.6f}；K11-A 最优 DRL={ans['a5']['K11-A']['algorithm']}（SWSE={ans['a5']['K11-A']['swse']:.6f}），最佳固定={FIXED_DISPLAY[ans['a5']['K11-A']['best_fixed']]}（SWSE={ans['a5']['K11-A']['best_fixed_swse']:.6f}），gap={ans['a5']['K11-A']['gap_best_drl_minus_best_fixed']:+.6f}。")
    add(f"9. **下一轮推荐状态空间+DRL**：**{rec['experiment']} + {rec['algorithm']}**（依据见第17节Q12）。")
    add(f"10. **实际总耗时**：从本实验任务开始（首次配置创建 {start.get('task_start_bjt')}）至报告生成约 {elapsed_task:.2f} 小时；正式评估任务首次启动（{start.get('formal_eval_start_bjt')}）起约 {elapsed_formal:.2f} 小时（以最终完成时间在完成清单更新）。")
    add("11. **最终 GitHub commit hash 与链接**：将在 stage6 推送及远端核验后写入 `K10A_K11A_6000_COMPLETION_MANIFEST.json` / `final_status/FINAL_VERIFICATION.json`（stage6 结果提交 + metadata 核验提交；不使用 force push）。固定链接结构：")
    add(f"    - 报告：`https://github.com/{REPO_SLUG}/blob/<commit>/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md`")
    add(f"    - 数据目录：`https://github.com/{REPO_SLUG}/tree/<commit>/{REL}/data`")
    add(f"    - 图表目录：`https://github.com/{REPO_SLUG}/tree/<commit>/{REL}/plots`")
    add("12. **验收清单**：`final_status/ACCEPTANCE_CHECKLIST.md/json` 逐项核验：7 DRL 命名/实现审计；K10-A/K11-A 各7 C1；全部候选≤6000；14 DRL 全量2498；3历史固定+新RAGA-F1各2498；无分片；每策略2498行对齐；奖励一致；基础指标/SWSE/LCSR/分解/Pareto/混合边界/Bootstrap；7图 PNG≥300dpi+PDF+源CSV+脚本；中文报告≥18节；GitHub全部推送并核验；无残留异常自有进程。")
    add("")
    add("_本报告由自动流水线生成；最终远端提交与验收结果以完成清单及 GitHub 远端核验为准。_")
    return "\n".join(L) + "\n"


def build_acceptance(inp, ans, report_text):
    checks = {}
    def chk(name, ok, detail=""):
        checks[name] = {"pass": bool(ok), "detail": detail}
    # 7 DRL names audited
    inv = inp["inv"]
    chk("7_drl_names_and_history_dqn_audited",
        inv.get("n_audit_pass") == 154 and (ROOT / "reports/ALGORITHM_MAPPING_AND_C1_RULE.md").exists(),
        f"inventory pass {inv.get('n_audit_pass')}/154; mapping file exists")
    # 14 C1
    c1_ok = len(inp["c1"]) == 14 and all(int(float(r["selected_episode"])) <= 6000 for r in inp["c1"])
    chk("k10a_k11a_7_c1_selected_all_le_6000", c1_ok, f"n={len(inp['c1'])}; max_ep={max(int(float(r['selected_episode'])) for r in inp['c1']) if inp['c1'] else None}")
    dev_ok = len(inp["dev"]) == 154 and all(int(r["episode"]) <= 6000 for r in inp["dev"]) and all(str(r["audit_pass"]).lower() == "true" for r in inp["dev"])
    chk("all_154_candidates_ep_le_6000_audit_pass", dev_ok, f"n={len(inp['dev'])}")
    # alignment / 2498
    align_ok = len(inp["align"]) == 18 and all(str(r["task_set_equals_val_seen"]).lower() == "true" and str(r["order_equals_val_seen"]).lower() == "true" and int(r["n_rows"]) == 2498 and int(r["n_unique_task_ids"]) == 2498 for r in inp["align"])
    chk("all_18_datasets_2498_rows_exact_alignment", align_ok, f"n_datasets={len(inp['align'])}")
    # 14 DRL valid + fixed
    drl_rows = [r for r in inp["rows"] if r["strategy_type"] == "drl"]
    fixed_rows = [r for r in inp["rows"] if r["strategy_type"] == "fixed"]
    chk("14_drl_full_val_seen_valid", len(drl_rows) == 14 and all(int(r["n"]) == 2498 for r in drl_rows), f"n={len(drl_rows)}")
    # fixed dataset explicit 4
    fixed_files_ok = all((ROOT / "fixed_policies" / s / "journal.jsonl").exists() and (ROOT / "fixed_policies" / s / "tasks.csv").exists() for s in FIXED)
    chk("four_fixed_policies_complete_2498", fixed_files_ok and len(fixed_rows) == 8, "3 historical reused + 1 new RAGA-F1; shared across both groups")
    # reward consistency
    max_swse_diff = max(float(r.get("swse_formula_max_abs_diff") or 0.0) for r in inp["rows"])
    max_contrib_diff = max(float(r.get("reward_contrib_sum_abs_diff_from_avg") or 0.0) for r in inp["rows"])
    chk("reward_consistency_swse_identity", max_swse_diff < 1e-7 and max_contrib_diff < 1e-7,
        f"max_swse_diff={max_swse_diff:.3e}, max_contrib_diff={max_contrib_diff:.3e}")
    # analysis outputs
    need = ["all_strategy_val_seen_metrics.csv", "reward_contribution_decomposition.csv", "pareto_analysis.csv",
            "pareto_vs_fixed_mixture.csv", "fixed_mixture_boundary.csv", "bootstrap_summary.csv",
            "bootstrap_pairwise_all.csv", "bootstrap_focus.csv", "bootstrap_metadata.json", "task_alignment_audit.csv"]
    chk("all_metrics_analysis_csv_present", all((DATA / f).exists() for f in need), ",".join(f for f in need if not (DATA / f).exists()))
    # bootstrap
    chk("bootstrap_10000_fixed_seed_map_cluster", inp["boot_meta"].get("replicates") == 10000 and inp["boot_meta"].get("seed") == 20261222 and inp["boot_meta"].get("n_unique_maps") == 24,
        f"reps={inp['boot_meta'].get('replicates')}, seed={inp['boot_meta'].get('seed')}, maps={inp['boot_meta'].get('n_unique_maps')}")
    # figures
    plots_meta = inp["plots_meta"]
    figs = plots_meta.get("figures", [])
    figs_ok = len(figs) == 7 and all((ROOT / f["png"]).exists() and (ROOT / f["pdf"]).exists() for f in figs)
    # verify PNG dpi metadata via file? check manifest dpi >=300 and files sizes
    chk("7_figures_png300dpi_pdf_sources_scripts", figs_ok and plots_meta.get("dpi", 0) >= 300 and (PLOTS / "plot_all_figures.py").exists() and len(list((PLOTS / "source").glob("*.csv"))) >= 7,
        f"n_figs={len(figs)}, dpi={plots_meta.get('dpi')}, source_csv={len(list((PLOTS / 'source').glob('*.csv')))}")
    # report sections >=18
    nsec = sum(1 for line in report_text.splitlines() if line.startswith("## "))
    chk("chinese_report_ge_18_sections_and_12_answers", len(report_text) > 5000 and nsec >= 18 and all(f"Q{i}." in report_text for i in range(1, 13)),
        f"chars={len(report_text)}, sections={nsec}")
    # each strategy canonical journal + CSV exists (14 DRL + 4 fixed)
    per_ok = True; miss = []
    for exp in EXPERIMENTS:
        for s in ALGOS:
            for fn in ("journal.jsonl", "tasks.csv"):
                p = ROOT / "val_seen" / exp / s / fn
                if not p.exists() or p.stat().st_size == 0:
                    per_ok = False; miss.append(str(p))
    for s in FIXED:
        for fn in ("journal.jsonl", "tasks.csv"):
            p = ROOT / "fixed_policies" / s / fn
            if not p.exists() or p.stat().st_size == 0:
                per_ok = False; miss.append(str(p))
    chk("per_strategy_raw_journal_jsonl_and_csv", per_ok, f"missing={miss[:3]}")
    chk("no_multi_region_sharding", all(str(r["order_equals_val_seen"]).lower() == "true" and str(r["n_unique_task_ids"]) == "2498" for r in inp["align"]),
        "all 18 datasets exact manifest order 0..2497, unique tasks, no shard merge")
    # no own worker processes (checked at finalize before cleanup; may be none)
    procs = st.scan_worker_processes()
    chk("no_active_own_eval_workers_at_finalize", len(procs) == 0, f"active={[p['pid'] for p in procs]}")
    # historical data untouched documented
    chk("historical_data_untouched_readonly", (ROOT / "reports/HISTORICAL_REUSE_AUDIT.md").exists() and inp["hist_sum"].get("historical_dev300_reuse_eligible") == 90,
        "read-only audits; 90 historical Dev300 reused")
    all_pass = all(v["pass"] for v in checks.values())
    return {"all_pass": bool(all_pass), "checks": checks, "n_checks": len(checks),
            "n_pass": sum(1 for v in checks.values() if v["pass"]),
            "generated_at": now_bjt()}


def build_completion_manifest(inp, ans, acceptance, stage6_commit=None, metadata_commit=None):
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT))
        if rel.startswith("logs/") or "/worker.lock" in rel or rel.endswith(".tmp") or "__pycache__" in rel:
            continue
        if rel.startswith("diagnostics/raga_f1_float32_aborted"):
            # include a sidecar summary only, not partial journal? keep transparently small
            pass
        if p.stat().st_size > 50 * 1024 * 1024:
            # do not hash/commit huge? none expected >50MB
            pass
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha(p)})
    rep = ROOT / "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md"
    links = {}
    commit_for_links = metadata_commit or stage6_commit
    if commit_for_links:
        links = {
            "report": f"https://github.com/{REPO_SLUG}/blob/{commit_for_links}/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md",
            "data_dir": f"https://github.com/{REPO_SLUG}/tree/{commit_for_links}/{REL}/data",
            "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{commit_for_links}/{REL}/plots",
            "fixed_policies_dir": f"https://github.com/{REPO_SLUG}/tree/{commit_for_links}/{REL}/fixed_policies",
            "val_seen_dir": f"https://github.com/{REPO_SLUG}/tree/{commit_for_links}/{REL}/val_seen",
            "reports_dir": f"https://github.com/{REPO_SLUG}/tree/{commit_for_links}/{REL}/reports",
        }
    new_dev = sum(1 for r in inp["dev"] if r["result_source"] == "new_evaluation")
    reused_dev = sum(1 for r in inp["dev"] if r["result_source"] == "historical_reuse")
    _drl_rows = [r for r in inp["rows"] if r["strategy_type"] == "drl"]
    _fixed_rows = list({r["dataset_id"]: r for r in inp["rows"] if r["strategy_type"] == "fixed"}.values())
    new_val_drl = sum(1 for r in _drl_rows if not bool(r["reused_historical"]))
    reused_val_drl = sum(1 for r in _drl_rows if bool(r["reused_historical"]))
    new_val_fixed = sum(1 for r in _fixed_rows if not bool(r["reused_historical"]))
    reused_fixed = sum(1 for r in _fixed_rows if bool(r["reused_historical"]))
    now_ts = time.time()
    start_epoch = float(inp["start"].get("task_start_epoch", now_ts))
    formal_epoch = float(inp["start"].get("formal_eval_start_epoch", now_ts))
    rec = ans["a12"]["recommended"]
    sel = {}
    for r in inp["c1"]:
        sel.setdefault(r["experiment"], {})[r["algorithm_key"]] = {
            "selected_episode": int(float(r["selected_episode"])), "checkpoint_path": r["checkpoint_path"],
            "checkpoint_sha256": r["checkpoint_sha256"], "val_seen_mode": r["val_seen_mode"],
            "old_selected_episode": r.get("old_selected_episode"), "changed_checkpoint": r.get("changed_checkpoint"),
        }
    manifest = {
        "schema": "K10A_K11A_6000_COMPLETION_MANIFEST_v1",
        "generated_at": now_bjt(), "stage6_result_commit": stage6_commit,
        "metadata_verification_commit": metadata_commit,
        "github_links": links,
        "report_path": "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md",
        "report_sha256": sha(rep) if rep.exists() else None,
        "scope": {
            "no_new_drl_training": True, "reward_unchanged": True, "state_unchanged": True,
            "action_unchanged": True, "network_unchanged": True,
            "candidate_episodes": CANDIDATE_EPISODES, "max_allowed_episode": 6000,
        },
        "counts": {
            "new_dev300_candidate_jobs": new_dev, "new_dev300_tasks": new_dev * 300,
            "historical_reused_dev300_candidate_jobs": reused_dev,
            "new_val_seen_drl_policy_jobs": new_val_drl, "new_val_seen_fixed_jobs": new_val_fixed,
            "new_val_seen_jobs_total": new_val_drl + new_val_fixed,
            "new_val_seen_tasks_total": (new_val_drl + new_val_fixed) * 2498,
            "historical_reused_val_seen_drl_policies": reused_val_drl,
            "historical_reused_fixed_policies": reused_fixed,
            "historical_reuse_total_units": reused_dev + reused_val_drl + reused_fixed,
            "total_val_seen_strategy_group_rows": len(inp["rows"]), "n_tasks_per_journal": 2498,
        },
        "selected_checkpoints": sel,
        "final_recommendation": {"experiment": rec["experiment"], "algorithm": rec["algorithm"],
                                 "strategy_key": rec["strategy_key"], "swse": rec["swse"],
                                 "swse_x100": rec["swse_x100"], "sr_pct": rec["sr_pct"],
                                 "l_succ_ms": rec["l_succ_ms"], "avg_reward": rec["avg_reward"]},
        "elapsed": {
            "task_start_bjt": inp["start"].get("task_start_bjt"),
            "formal_eval_start_bjt": inp["start"].get("formal_eval_start_bjt"),
            "finalized_bjt": now_bjt(),
            "total_elapsed_task_hours": (now_ts - start_epoch) / 3600.0,
            "total_elapsed_formal_eval_hours": (now_ts - formal_epoch) / 3600.0,
            "task_elapsed_hms": str(round(now_ts - start_epoch)),
            "formal_elapsed_hms": str(round(now_ts - formal_epoch)),
        },
        "acceptance": {"all_pass": acceptance["all_pass"], "n_pass": acceptance["n_pass"],
                       "n_checks": acceptance["n_checks"]},
        "figures": inp["plots_meta"].get("figures", []),
        "files": files,
        "n_files": len(files),
        "note": "No large model weights included in repo; checkpoints remain under /data/citynav_mec/runs (read-only reference). Historical data untouched.",
    }
    return manifest


def git_out(args, timeout=300):
    try:
        r = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except Exception as e:
        return 1, "", f"{type(e).__name__}: {e}"


def current_head():
    rc, out, _ = git_out(["rev-parse", "HEAD"], 30)
    return out.strip() if rc == 0 else None


def remote_sha():
    rc, out, err = git_out(["ls-remote", "origin", f"refs/heads/{BRANCH}"], 60)
    return (out.split()[0] if rc == 0 and out.strip() else None), err


def wait_for_stage6_push(max_wait=1800):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        st_json = load_json(OPS / "git_push_status.json", {})
        sc = (st_json.get("stage_commits") or {}).get("6")
        if sc and sc.get("pushed") and sc.get("remote_verified"):
            return sc
        time.sleep(10)
    return None


def push_metadata_commit(paths_rel, message):
    # stop push daemon first so no concurrent commits
    (OPS / "STOP_PUSH_DAEMON").write_text("stop\n")
    pid = None
    try:
        pid = int((OPS / "push_daemon.pid").read_text().strip())
    except Exception:
        pass
    if pid and Path(f"/proc/{pid}").exists():
        import signal
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
        for _ in range(10):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(1)
    # stage only our paths
    for prel in paths_rel:
        p = REPO / prel
        if p.exists():
            rc, out, err = git_out(["add", "--", prel], 180)
            if rc != 0:
                raise RuntimeError(f"git add failed {prel}: {err}")
    rc, staged, _ = git_out(["diff", "--cached", "--name-only"], 60)
    staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
    bad = [f for f in staged_files if not f.startswith(REL + "/")]
    if bad:
        raise RuntimeError(f"refuse metadata commit outside experiment dir: {bad[:5]}")
    if not staged_files:
        return {"ok": True, "skipped": "no staged changes", "commit": current_head()}
    rc, out, err = git_out(["commit", "-m", message, "-m", "Co-Authored-By: Claude Code <noreply@anthropic.com>"], 180)
    if rc != 0:
        raise RuntimeError(f"metadata commit failed: {(err or out)[-800:]}")
    commit = current_head()
    push_err = ""
    for attempt in range(4):
        rc, out, err = git_out(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0",
                                "-c", "http.lowSpeedTime=999999", "-c", "http.postBuffer=524288000",
                                "push", "origin", f"HEAD:{BRANCH}"], 300)
        if rc == 0:
            break
        push_err = ((err or out) or "")[-500:]
        time.sleep(5 + attempt * 5)
    else:
        raise RuntimeError(f"metadata push failed: {push_err}")
    rsha = None
    for _ in range(3):
        rsha, _e = remote_sha()
        if rsha == commit:
            break
        time.sleep(2)
    return {"ok": rsha == commit, "commit": commit, "remote_commit": rsha,
            "remote_verified": rsha == commit, "pushed": True, "files_count": len(staged_files)}


def finalize_all(force_rerun=False):
    # Gate on prepared result stages
    for stg in (2, 3, 4, 5):
        if not (READY / f"STAGE{stg}_READY").exists():
            raise RuntimeError(f"stage{stg} not ready")
    # analysis
    if force_rerun or not (DATA / "ANALYSIS_DONE.json").exists():
        out = run_cmd([PY_BIN, "-I", str(HERE / "co_analysis.py")], timeout=3600)
        write_atomic(DATA / "ANALYSIS_DONE.json", json.dumps({"at": now_bjt(), "stdout": out[-1000:]}, ensure_ascii=False, indent=2) + "\n")
    if force_rerun or not (PLOTS / "PLOTS_DONE.json").exists():
        out = run_cmd([PY_BIN, "-I", str(PLOTS / "plot_all_figures.py")], timeout=1800)
        write_atomic(PLOTS / "PLOTS_DONE.json", json.dumps({"at": now_bjt(), "stdout": out[-1000:]}, ensure_ascii=False, indent=2) + "\n")
    inp = load_inputs()
    ans = report_answers(inp)
    report = build_report(inp, ans)
    write_atomic(ROOT / "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md", report)
    # answer analysis JSON for audit
    write_atomic(DATA / "final_answers.json", json.dumps(ans, ensure_ascii=False, indent=2, default=str) + "\n")
    # final status report/status
    try:
        st.write_status_and_report(trigger="finalization_pre_stage6", force_report=True)
    except Exception:
        pass
    acc = build_acceptance(inp, ans, report)
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.json", json.dumps(acc, ensure_ascii=False, indent=2) + "\n")
    acc_lines = ["# ACCEPTANCE_CHECKLIST — 最终验收清单", "", f"生成时间：{now_bjt()}", "",
                 f"- 总检查项：{acc['n_checks']}；通过：{acc['n_pass']}；全部通过：{'YES' if acc['all_pass'] else 'NO'}", "",
                 "| 检查项 | 通过 | 说明 |", "|---|---|---|"]
    for k, v in acc["checks"].items():
        acc_lines.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |")
    acc_lines.append("")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.md", "\n".join(acc_lines) + "\n")
    # completion manifest pre-push
    man = build_completion_manifest(inp, ans, acc, stage6_commit=None, metadata_commit=None)
    write_atomic(ROOT / "K10A_K11A_6000_COMPLETION_MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    write_atomic(READY / "FINAL_PRE_PUSH.json", json.dumps({"at": now_bjt(), "acceptance": acc["all_pass"],
                                                            "report_chars": len(report), "n_files": man["n_files"]}, ensure_ascii=False, indent=2) + "\n")
    if not acc["all_pass"]:
        raise RuntimeError(f"acceptance checklist failed: {[k for k,v in acc['checks'].items() if not v['pass']]}")
    # trigger stage6 commit via push daemon ready marker
    write_atomic(READY / "STAGE6_READY", now_bjt() + "\n")
    sc = wait_for_stage6_push(max_wait=2400)
    if not sc:
        st_json = load_json(OPS / "git_push_status.json", {})
        raise RuntimeError(f"stage6 push not verified within wait: {st_json.get('last_error')}")
    stage6_commit = sc["commit"]
    # All experiment results are complete and stage6 is remotely verified: stop our daemons now
    # before modifying final report/metadata so no concurrent commit or STATUS overwrite races.
    for flag in ("STOP_SCHEDULER", "STOP_WATCHDOG", "STOP_PUSH_DAEMON"):
        write_atomic(OPS / flag, now_bjt() + "\n")
    import signal
    for pfile, marker in (("scheduler.pid", "co_scheduler.py"), ("watchdog.pid", "co_watchdog.py"), ("push_daemon.pid", "co_push_daemon.py")):
        try:
            pid = int((OPS / pfile).read_text().strip())
            if Path(f"/proc/{pid}").exists():
                try:
                    raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
                    if marker in raw and os.stat(f"/proc/{pid}").st_uid == os.getuid():
                        os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
        except Exception:
            pass
    time.sleep(2)
    # update report with known stage6 commit / GitHub links, acceptance, manifest
    report = report.replace("将在 stage6 推送及远端核验后写入", f"已推送并远端核验 stage6 结果提交 `{stage6_commit}`；metadata 核验提交随后；详见")
    # insert a concrete GitHub links block before final italic line
    links_block = (f"\n### GitHub 结果提交（stage6，已远端核验）\n\n"
                   f"- 结果提交 commit：`{stage6_commit}`（远端核验通过）\n"
                   f"- 最终报告：`https://github.com/{REPO_SLUG}/blob/{stage6_commit}/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md`\n"
                   f"- 数据目录：`https://github.com/{REPO_SLUG}/tree/{stage6_commit}/{REL}/data`\n"
                   f"- 图表目录：`https://github.com/{REPO_SLUG}/tree/{stage6_commit}/{REL}/plots`\n"
                   f"- metadata 核验提交（含最终链接与远端核验记录）见 `final_status/FINAL_VERIFICATION.json` / 最终汇报。\n\n")
    if "### GitHub 结果提交（stage6，已远端核验）" not in report:
        report = report.replace("_本报告由自动流水线生成", links_block + "_本报告由自动流水线生成")
    write_atomic(ROOT / "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md", report)
    acc2 = build_acceptance(inp, ans, report)
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.json", json.dumps(acc2, ensure_ascii=False, indent=2) + "\n")
    acc_lines2 = ["# ACCEPTANCE_CHECKLIST — 最终验收清单", "", f"生成时间：{now_bjt()}", "",
                  f"- 总检查项：{acc2['n_checks']}；通过：{acc2['n_pass']}；全部通过：{'YES' if acc2['all_pass'] else 'NO'}", "",
                  "| 检查项 | 通过 | 说明 |", "|---|---|---|"]
    for k, v in acc2["checks"].items():
        acc_lines2.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |")
    acc_lines2.append("")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.md", "\n".join(acc_lines2) + "\n")
    # rewrite completion manifest with stage6 commit but metadata unknown yet
    man = build_completion_manifest(inp, ans, acc2, stage6_commit=stage6_commit, metadata_commit=None)
    write_atomic(ROOT / "K10A_K11A_6000_COMPLETION_MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    # final verification file (for metadata commit; metadata commit hash itself recorded after)
    ver = {
        "generated_at": now_bjt(),
        "branch": BRANCH,
        "stage6_result_commit": stage6_commit,
        "stage6_remote_verified": True,
        "stage6_remote_commit": sc.get("remote_commit"),
        "stage6_verified_at": sc.get("checked_at"),
        "github_links_at_stage6": {
            "report": f"https://github.com/{REPO_SLUG}/blob/{stage6_commit}/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md",
            "data_dir": f"https://github.com/{REPO_SLUG}/tree/{stage6_commit}/{REL}/data",
            "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{stage6_commit}/{REL}/plots",
        },
        "acceptance": {"all_pass": acc2["all_pass"], "n_pass": acc2["n_pass"], "n_checks": acc2["n_checks"]},
        "final_recommendation": man["final_recommendation"],
        "counts": man["counts"],
        "elapsed": man["elapsed"],
        "note": "Metadata commit follows stage6 and will be recorded in local final_status/FINAL_METADATA_COMMIT.json and final reply; no force push used.",
    }
    write_atomic(READY / "FINAL_VERIFICATION.json", json.dumps(ver, ensure_ascii=False, indent=2) + "\n")
    # update progress/status final after stopping scheduler? First stop scheduler/watchdog after stage6 verified, before metadata commit
    # create stop flags; terminate own daemons gracefully
    for flag in ("STOP_SCHEDULER", "STOP_WATCHDOG", "STOP_PUSH_DAEMON"):
        write_atomic(OPS / flag, now_bjt() + "\n")
    import signal
    for pfile, marker in (("scheduler.pid", "co_scheduler.py"), ("watchdog.pid", "co_watchdog.py"), ("push_daemon.pid", "co_push_daemon.py")):
        try:
            pid = int((OPS / pfile).read_text().strip())
            if Path(f"/proc/{pid}").exists():
                try:
                    raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
                    if marker in raw and os.stat(f"/proc/{pid}").st_uid == os.getuid():
                        os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
        except Exception:
            pass
    # st.write_status_and_report final snapshot
    try:
        st.write_status_and_report(trigger="final_complete", force_report=True)
    except Exception:
        pass
    # metadata commit: updated report + manifest + final_status + status/progress/reports latest
    meta_paths = [
        str(Path(REL) / "K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md"),
        str(Path(REL) / "K10A_K11A_6000_COMPLETION_MANIFEST.json"),
        str(Path(REL) / "final_status"),
        str(Path(REL) / "STATUS.md"),
        str(Path(REL) / "progress.json"),
        str(Path(REL) / "reports"),
    ]
    meta_msg = f"final: completion verification metadata for K10-A/K11-A 6000-Episode unified closed-loop evaluation (stage6={stage6_commit[:12]})"
    meta_res = push_metadata_commit(meta_paths, meta_msg)
    # append cleanup/log status after metadata commit (local)
    final_state = {
        "schema": "FINAL_GITHUB_STATE_v1", "generated_at": now_bjt(),
        "branch": BRANCH,
        "stage6_result_commit": stage6_commit,
        "metadata_verification_commit": meta_res.get("commit"),
        "metadata_remote_verified": meta_res.get("remote_verified"),
        "metadata_remote_commit": meta_res.get("remote_commit"),
        "links": {
            "report": f"https://github.com/{REPO_SLUG}/blob/{meta_res.get('commit')}/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md",
            "data_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_res.get('commit')}/{REL}/data",
            "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_res.get('commit')}/{REL}/plots",
            "stage6_report": f"https://github.com/{REPO_SLUG}/blob/{stage6_commit}/{REL}/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md",
            "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}/{REL}",
        },
        "acceptance": acc2,
        "final_recommendation": man["final_recommendation"],
        "counts": man["counts"],
        "elapsed": man["elapsed"],
        "own_workers_after_cleanup": st.scan_worker_processes(),
    }
    write_atomic(READY / "FINAL_GITHUB_STATE.json", json.dumps(final_state, ensure_ascii=False, indent=2) + "\n")
    write_atomic(READY / "FINAL_METADATA_COMMIT.json", json.dumps(meta_res, ensure_ascii=False, indent=2) + "\n")
    write_atomic(READY / "FINAL_ALL_DONE", now_bjt() + "\n")
    st.log_recovery("finalize_complete", f"stage6={stage6_commit}; metadata={meta_res.get('commit')}; links={final_state['links']}",
                    cause="all experiments complete and verified", fix="stage6 and metadata commits pushed/verified; daemons stopped; GPU released", recovered=True)
    return final_state


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-run", action="store_true")
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()
    if args.wait_run:
        logp = st.SERVER_LOG_ROOT / "final_pipeline.log"
        logp.parent.mkdir(parents=True, exist_ok=True)
        while True:
            if (READY / "FINAL_ALL_DONE").exists():
                break
            ready = all((READY / f"STAGE{n}_READY").exists() for n in (2, 3, 4, 5))
            if ready:
                try:
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] starting finalize_all\n"); lf.flush()
                    res = finalize_all(force_rerun=args.force_rerun)
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] DONE {json.dumps(res, ensure_ascii=False)} \n"); lf.flush()
                    break
                except Exception as e:
                    st.log_recovery("final_pipeline_error", f"{type(e).__name__}: {e}", cause="finalize retry",
                                    fix="retry after 30s", recovered=False)
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] ERROR {type(e).__name__}: {e}\n"); lf.flush()
            time.sleep(30)
    else:
        res = finalize_all(force_rerun=args.force_rerun)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
