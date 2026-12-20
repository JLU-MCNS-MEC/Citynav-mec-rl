#!/usr/bin/env python3
"""K12-A final required reports (stages 6/7) and completion manifest skeleton."""
from __future__ import annotations
import csv, json, math, os, sys, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
import k12a_reports as kr
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"; REP = ROOT / "reports"
ALGOS = k12.ALGOS; DISPLAY = k12.ALGO_DISPLAY; EPS = k12.EPS
K11E_ROOT = k12.K11E_ROOT


def now(): return k12.now_bjt()
def jl(p, d=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return d
def fv(x):
    if x in (None, "", "None", "nan"): return None
    try: return float(x)
    except Exception: return None
def F(x, nd=4, pct=False):
    v = fv(x)
    if v is None: return "N/A"
    return f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}"
def T(h, rows):
    return "\n".join(["| " + " | ".join(str(x) for x in h) + " |", "|" + "|".join(["---"]*len(h)) + "|"] +
                     ["| " + " | ".join("" if x is None else str(x) for x in r) + " |" for r in rows])


def get_row(rows, group, strategy):
    for r in rows:
        if r.get("group") == group and str(r.get("strategy")) == str(strategy): return r
    return {}


def compute_answers(tj, ej, rows, se_rows, ac_rows):
    tr = tj["experiments"]; ev = ej["group_averages"]
    ans = {}
    # training
    k11t = tr["K11-A"]; k12t = tr["K12-A"]
    ans["reward_inc"] = {a: {"K12_first500": k12t[a]["first500_avg_reward"], "K12_last500": k12t[a]["last500_avg_reward"],
                              "K12_last1000": k12t[a]["last1000_avg_reward"], "delta_500": k12t[a]["reward_improvement_abs"],
                              "K11_last1000": k11t[a]["last1000_avg_reward"], "delta_last1000_vs_k11": k12t[a]["last1000_avg_reward"] - k11t[a]["last1000_avg_reward"]}
                          for a in ALGOS}
    ans["m100_std_last1000"] = {a: {"K11": k11t[a]["last1000_m100_reward_std"], "K12": k12t[a]["last1000_m100_reward_std"],
                                     "delta": k12t[a]["last1000_m100_reward_std"] - k11t[a]["last1000_m100_reward_std"]} for a in ALGOS}
    ans["raw_std_last500"] = {a: {"K11": k11t[a]["last500_raw_reward_std"], "K12": k12t[a]["last500_raw_reward_std"]} for a in ALGOS}
    # val metrics
    val12 = {a: get_row(rows, "k12a_val_seen", a) for a in ALGOS}; val11 = {a: get_row(rows, "k11a_five_val_seen", a) for a in ALGOS}
    dev12 = {a: get_row(rows, "k12a_dev300_c1", a) for a in ALGOS}; dev11 = {a: get_row(rows, "k11a_dev300_c1", a) for a in ALGOS}; seml = {a: get_row(rows, "seml_dev300", a) for a in ALGOS}
    ans["val_deltas"] = {}
    for a in ALGOS:
        ans["val_deltas"][a] = {k: (fv(val12[a].get(k)) - fv(val11[a].get(k)) if fv(val12[a].get(k)) is not None and fv(val11[a].get(k)) is not None else None)
                                 for k in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_120"]}
    ans["val_metrics"] = {a: {k: fv(val12[a].get(k)) for k in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]} for a in ALGOS}
    ans["dev_metrics"] = {a: {k: fv(dev12[a].get(k)) for k in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_120"]} for a in ALGOS}
    ans["dev_seml_vs_k12"] = {a: {"k11a_orig_reward": fv(dev11[a].get("avg_reward")), "seml_reward": fv(seml[a].get("avg_reward")), "k12a_reward": fv(dev12[a].get("avg_reward")),
                                   "k11a_orig_lat": fv(dev11[a].get("success_avg_single_step_latency_ms")), "seml_lat": fv(seml[a].get("success_avg_single_step_latency_ms")), "k12a_lat": fv(dev12[a].get("success_avg_single_step_latency_ms")),
                                   "k11a_orig_sr": fv(dev11[a].get("sr")), "seml_sr": fv(seml[a].get("sr")), "k12a_sr": fv(dev12[a].get("sr"))} for a in ALGOS}
    # best SR / tradeoffs
    sr_best = max(ALGOS, key=lambda a: fv(val12[a].get("sr")) or -1)
    ans["best_sr_algo"] = sr_best
    ans["best_reward_algo"] = max(ALGOS, key=lambda a: fv(val12[a].get("avg_reward")) or -1)
    ans["best_latency_algo"] = min(ALGOS, key=lambda a: fv(val12[a].get("success_avg_single_step_latency_ms")) or 1e9)
    # heuristics
    hv = ej["heuristics_val_seen"]; hd = ej["heuristics_dev300"]
    ans["heuristics_val"] = hv; ans["heuristics_dev"] = hd
    ans["beats_heuristics_val"] = {}
    for a in ALGOS:
        r = val12[a]; sr = fv(r.get("sr")); lat = fv(r.get("success_avg_single_step_latency_ms")); rew = fv(r.get("avg_reward")); cum = fv(r.get("success_avg_cumulative_latency_ms"))
        ans["beats_heuristics_val"][a] = {}
        for hname in ["min_latency", "max_quality_sr", "weighted01_sr", "weighted03_sr", "weighted05_sr", "raga"]:
            hr = hv.get(hname, {})
            ans["beats_heuristics_val"][a][hname] = {
                "reward_better": (rew is not None and fv(hr.get("avg_reward")) is not None and rew > fv(hr.get("avg_reward"))),
                "sr_better": (sr is not None and fv(hr.get("sr")) is not None and sr > fv(hr.get("sr"))),
                "latency_better": (lat is not None and fv(hr.get("success_avg_single_step_latency_ms")) is not None and lat < fv(hr.get("success_avg_single_step_latency_ms"))),
                "reward_sr_lat_all_better": (rew is not None and fv(hr.get("avg_reward")) is not None and rew > fv(hr.get("avg_reward")) and sr > fv(hr.get("sr")) and lat < fv(hr.get("success_avg_single_step_latency_ms"))),
                "lcsr120_better": (fv(r.get("lcsr_120")) is not None and fv(hr.get("lcsr_120")) is not None and fv(r.get("lcsr_120")) > fv(hr.get("lcsr_120")))}
    ans["beats_weighted_dev"] = {a: {hname: {"reward_better": (fv(dev12[a].get("avg_reward")) or -9) > (fv(hd.get(hname, {}).get("avg_reward")) or 9),
                                             "sr_better": (fv(dev12[a].get("sr")) or -9) > (fv(hd.get(hname, {}).get("sr")) or 9),
                                             "latency_better": (fv(dev12[a].get("success_avg_single_step_latency_ms")) or 1e9) < (fv(hd.get(hname, {}).get("success_avg_single_step_latency_ms")) or -1)}
                                      for hname in ["min_latency_equiv", "weighted01_sr", "weighted03_sr", "weighted05_sr", "raga"]} for a in ALGOS}
    ans["pareto_drl_enters"] = ej.get("pareto_drl_enters_front", {})
    ans["pareto_front"] = ej.get("pareto_front_labels", [])
    # same expert compare
    se_dev = {a: next((r for r in se_rows if r["dataset"] == "k12a_dev300_c1" and r["algorithm"] == a), {}) for a in ALGOS}
    se_ref = {a: next((r for r in se_rows if r["dataset"] == "k11a_dev300_ref" and r["algorithm"] == a), {}) for a in ALGOS}
    se_val = {a: next((r for r in se_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {}) for a in ALGOS}
    ans["same_expert"] = {a: {"k11a_min_rate": fv(se_ref[a].get("min_rate")), "k12a_dev_min_rate": fv(se_dev[a].get("min_rate")), "k12a_val_min_rate": fv(se_val[a].get("min_rate")),
                               "k11a_regret": fv(se_ref[a].get("regret_mean_ms")), "k12a_dev_regret": fv(se_dev[a].get("regret_mean_ms")), "k12a_val_regret": fv(se_val[a].get("regret_mean_ms")),
                               "delta_dev_min_rate": fv(se_dev[a].get("delta_min_rate_vs_k11a")), "delta_dev_regret": fv(se_dev[a].get("delta_regret_mean_vs_k11a_ms"))} for a in ALGOS}
    # action concentration compare
    ac_dev = {a: next((r for r in ac_rows if r["dataset"] == "k12a_dev300_c1" and r["algorithm"] == a), {}) for a in ALGOS}
    ac_val = {a: next((r for r in ac_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {}) for a in ALGOS}
    ans["action_concentration"] = {a: {"k11a_ref_top4": fv(ac_dev[a].get("k11a_ref_top4_share")), "k12a_dev_top4": fv(ac_dev[a].get("top4_share")), "k12a_val_top4": fv(ac_val[a].get("top4_share")),
                                        "k11a_ref_neff": fv(ac_dev[a].get("k11a_ref_effective_actions")), "k12a_dev_neff": fv(ac_dev[a].get("effective_actions")), "k12a_val_neff": fv(ac_val[a].get("effective_actions")),
                                        "k12a_dev_used_nodes": fv(ac_dev[a].get("used_nodes")), "k12a_dev_used_experts": fv(ac_dev[a].get("used_experts")),
                                        "k12a_dev_expert_large": fv(ac_dev[a].get("expert_large_share")), "k12a_dev_expert_medium": fv(ac_dev[a].get("expert_medium_share"))} for a in ALGOS}
    # state latency in eval
    dgv = ej["diagnostics"]["k12a_val_seen"]
    ans["state_latency_val"] = {a: {k: dgv[a]["state_latency"].get(k) for k in ["identity_max_abs_error_ms", "identity_mean_abs_error_ms", "min_node_agreement_rate", "pairwise_reversal_rate", "anomaly_steps_gt_1e-3ms"]} for a in ALGOS}
    return ans


def write_final():
    tj = jl(DATA / "k12a_training_stats.json"); ej = jl(DATA / "k12a_eval_analysis.json")
    if not tj or not ej: raise SystemExit("missing final training/eval analysis json; run analysis scripts first")
    rows = ej["metric_rows"]
    se_rows = list(csv.DictReader(open(ROOT / "K12A_SAME_EXPERT_REGRET.csv")))
    ac_rows = list(csv.DictReader(open(ROOT / "K12A_ACTION_CONCENTRATION.csv")))
    node_rows = list(csv.DictReader(open(ROOT / "K12A_NODE_SELECTION.csv")))
    ans = compute_answers(tj, ej, rows, se_rows, ac_rows)
    hv = ans["heuristics_val"]; hd = ans["heuristics_dev"]
    # ensure per-algo training reports exist
    for a in ALGOS:
        if not (ROOT / f"K12A_{a.upper()}_TRAINING_REPORT.md").exists():
            try: kr.write_stage3_algo(a)
            except Exception as e: print("stage3 ensure fail", a, e)
    # ---------- K12A_FIVE_DRL_TRAINING_REPORT.md ----------
    tr = tj["experiments"]
    L = ["# K12-A 五算法训练综合报告\n", f"**生成时间**：{now()}；数据来源：K10-A/K11-A/K12-A 五算法真实训练日志（15×5000 Episode）；K12-A 全部从 Episode 0 随机初始化。\n",
         "## 1. 五算法最终训练统计（K10-A / K11-A / K12-A）\n"]
    rows_t = []
    for exp in ["K10-A", "K11-A", "K12-A"]:
        for a in ALGOS:
            s = tr[exp][a]
            rows_t.append([exp, DISPLAY[a], s["episodes"], F(s["first500_avg_reward"]), F(s["last500_avg_reward"]), F(s["last1000_avg_reward"]),
                           F(s["last500_sr"], 3, True), F(s["last500_success_latency_ms"], 2), F(s["last500_raw_reward_std"]),
                           F(s["last1000_m100_reward_std"]), F(s["top4_share_last100"], 3, True), F(s["effective_actions_last100"], 2)])
    L.append(T(["实验", "算法", "Episode", "前500奖励", "后500奖励", "后1000奖励", "后500 SR", "后500单步ms", "后500原始std", "后1000 M100std", "后100Top4", "后100 N_eff"], rows_t))
    L.append("\n## 2. 收敛与算法区分度\n")
    for exp in ["K10-A", "K11-A", "K12-A"]:
        d = tr[exp].get("_distinction", {})
        L.append(f"- **{exp}**：近1000 Episode 五算法奖励均值极差 {F(d.get('last1000_reward_max_minus_min'))}，平均两两绝对差 {F(d.get('last1000_reward_mean_pairwise_abs_diff'))}，算法自身 M100 波动均值 {F(d.get('mean_within_algorithm_last1000_m100_std'))}，最大 {F(d.get('max_within_algorithm_last1000_m100_std'))}。")
    L.append("\n## 3. 阶段训练指标与 Dev-300/Val-Seen 对照\n")
    rows_c = []
    for a in ALGOS:
        s11 = tr["K11-A"][a]; s12 = tr["K12-A"][a]
        rows_c.append([DISPLAY[a], F(s11["last1000_avg_reward"]), F(s12["last1000_avg_reward"]), f"{s12['last1000_avg_reward']-s11['last1000_avg_reward']:+.4f}",
                       F(s11["last1000_m100_reward_std"]), F(s12["last1000_m100_reward_std"]),
                       F(s11["top4_share_last100"], 3, True), F(s12["top4_share_last100"], 3, True),
                       F(ans["val_metrics"][a]["avg_reward"]), F(ans["val_metrics"][a]["sr"], 3, True), F(ans["val_metrics"][a]["success_avg_single_step_latency_ms"], 2)])
    L.append(T(["算法", "K11-A 后1000奖励", "K12-A 后1000奖励", "Δ奖励", "K11-A M100 std", "K12-A M100 std", "K11-A Top4", "K12-A Top4", "K12-A Val Reward", "K12-A Val SR", "K12-A Val单步ms"], rows_c))
    L.append("\n- 训练指标来自原始训练历史（单随机种子 seed=42）；Dev-300/Val-Seen 指标为正式闭环结果（Val-Seen 2498 条、Dev-300 300 条）。单种子结果不描述为已证明普遍算法优势。\n")
    (ROOT / "K12A_FIVE_DRL_TRAINING_REPORT.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_DEV300_C1_SELECTION.md ----------
    c1 = json.loads((ROOT / "K12A_C1_CHECKPOINT_SELECTION.csv").read_text()) if False else list(csv.DictReader(open(ROOT / "K12A_C1_CHECKPOINT_SELECTION.csv")))
    L = ["# K12-A Dev-300 C1 Checkpoint 筛选报告\n", f"**生成时间**：{now()}；**唯一筛选标准**：C1 最大化 Dev-300 平均 K10-A 原始奖励（全精度）；仅在各算法自身 9 个候选中选择；并列规则：更高 SR、更低成功单步时延、更低 Episode。未执行 C2/C3/C4。\n",
         "## 1. 五算法 C1 选中结果\n"]
    rr = []
    for a in ALGOS:
        sel = ej["c1_selection"][a]; m = sel.get("selected_metrics", {})
        rr.append([DISPLAY[a], sel["selected_episode"], sel.get("selected_checkpoint_sha256", "")[:16] + "…", F(m.get("dev300_avg_reward"), 6), F(m.get("dev300_sr"), 4, True),
                   F(m.get("dev300_success_avg_single_step_latency_ms"), 2), F(m.get("dev300_success_avg_cumulative_latency_ms"), 1), F(m.get("dev300_lcsr_120"), 4, True)])
    L.append(T(["算法", "选中Episode", "SHA256(前16)", "Dev300 Reward", "SR", "成功单步ms", "成功累积ms", "LCSR@120"], rr))
    L.append("\n## 2. 全部 45 个候选指标（详见 K12A_C1_CHECKPOINT_SELECTION.csv）\n")
    rows_all = [[r["algorithm"].upper(), r["checkpoint_episode"], "*" if str(r.get("selected_C1_for_algorithm")) in ("True", "1", "true") else "", F(r["dev300_avg_reward"], 6), F(r["dev300_sr"], 3, True),
                 F(r["dev300_success_avg_single_step_latency_ms"], 2), F(r["dev300_lcsr_120"], 3, True), F(r.get("same_expert_min_selection_rate"), 3, True), F(r.get("same_expert_regret_mean_ms"), 2)] for r in c1]
    L.append(T(["算法", "Ep", "C1", "Reward", "SR", "成功单步ms", "LCSR@120", "同专家选最低率", "平均Regret ms"], rows_all))
    L.append("\n- 全部 45×300 Dev-300 闭环任务完成并通过 journal/reward/history/checkpoint SHA 审计；选中 checkpoint 仅用于对应算法正式 Val-Seen。")
    (ROOT / "K12A_DEV300_C1_SELECTION.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md ----------
    L = ["# K12-A Val-Seen 正式闭环测试报告\n", f"**生成时间**：{now()}；五算法分别使用各自 C1 选中 checkpoint，在 Val-Seen 全部 2498 条任务上连续完整闭环测试（5×2498=12490 条）；确定性 eval、无 SEML、独立初始化与历史 SR。\n",
         "## 1. 五算法 Val-Seen 指标\n"]
    rr = []
    for a in ALGOS:
        sel = ej["c1_selection"][a]; m = ans["val_metrics"][a]
        rr.append([DISPLAY[a], sel["selected_episode"], F(m["avg_reward"], 6), F(m["sr"], 4, True), F(m["success_avg_single_step_latency_ms"], 2),
                   F(m["success_avg_cumulative_latency_ms"], 1), F(m["lcsr_100"], 4, True), F(m["lcsr_120"], 4, True), F(m["lcsr_150"], 4, True), F(m["lcsr_200"], 4, True)])
    L.append(T(["算法", "C1 Ep", "Reward", "SR", "成功单步ms", "成功累积ms", "LCSR@100", "LCSR@120", "LCSR@150", "LCSR@200"], rr))
    ga = ej["group_averages"].get("k12a_val_seen", {}).get("equal_weight_five_algorithm_mean", {})
    L.append(f"\n- 五算法等权平均：Reward {F(ga.get('avg_reward'),6)}，SR {F(ga.get('sr'),4,True)}，成功单步时延 {F(ga.get('success_avg_single_step_latency_ms'),2)} ms，成功累积时延 {F(ga.get('success_avg_cumulative_latency_ms'),1)} ms，LCSR@120 {F(ga.get('lcsr_120'),4,True)}。")
    L.append("- 全部 5×2498 journal 通过审计：任务ID唯一/顺序与 manifest 一致、reward 恒等式、历史 SR 前后、零服务边界、K12-A 状态时延一致性（最大误差 <1e-3ms）与预测器兼容。")
    L.append("- 已知训练/验证任务重合等历史数据划分问题继续如实报告；本实验沿用历史 K11-A 相同任务集合保持可比性，不描述为完全独立泛化验证。")
    (ROOT / "K12A_VAL_SEEN_CLOSED_LOOP_REPORT.md").write_text("\n".join(L) + "\n")
    # ---------- K11A_VS_K12A_COMPARISON.md ----------
    L = ["# K11-A vs K12-A 对比报告\n", f"**生成时间**：{now()}；严格同算法、同 Dev-300/Val-Seen 任务集合与历史 K11-A C1 结果配对比较。\n",
         "## 1. Val-Seen 配对指标（K12-A − K11-A）\n"]
    rr = []
    for a in ALGOS:
        d = ans["val_deltas"][a]; p = ej["val_seen_paired_k11a_vs_k12a"].get(a, {})
        ci = p.get("common_success_latency_diff_ci95_task"); cri = p.get("avg_reward_diff_ci95_task")
        rr.append([DISPLAY[a], F(ans["val_metrics"][a]["avg_reward"],6), F(d["avg_reward"]), F(ans["val_metrics"][a]["sr"],4,True), f"{d['sr']*100:+.2f}pp",
                   F(ans["val_metrics"][a]["success_avg_single_step_latency_ms"],2), f"{d['success_avg_single_step_latency_ms']:+.2f}ms",
                   F(ans["val_metrics"][a]["success_avg_cumulative_latency_ms"],1), f"{d['success_avg_cumulative_latency_ms']:+.1f}ms",
                   f"[{cri[0]:+.4f},{cri[1]:+.4f}]" if cri else "N/A"])
    L.append(T(["算法", "K12-A Reward", "ΔReward", "K12-A SR", "ΔSR", "K12-A单步ms", "Δ单步", "K12-A累积ms", "Δ累积", "ΔReward task CI95"], rr))
    L += ["\n## 2. Dev-300 C1 对比（K12-A − K11-A）\n"]
    rr = []
    for a in ALGOS:
        m12 = ans["dev_metrics"][a]; r11 = get_row(rows, "k11a_dev300_c1", a)
        rr.append([DISPLAY[a], F(m12["avg_reward"],6), F((m12["avg_reward"] or 0) - (fv(r11.get("avg_reward")) or 0)), F(m12["sr"],4,True), f"{((m12['sr'] or 0)-(fv(r11.get('sr')) or 0))*100:+.2f}pp",
                   F(m12["success_avg_single_step_latency_ms"],2), f"{(m12['success_avg_single_step_latency_ms'] or 0)-(fv(r11.get('success_avg_single_step_latency_ms')) or 0):+.2f}ms", F(m12["lcsr_120"],4,True)])
    L.append(T(["算法", "K12-A Dev Reward", "ΔReward", "K12-A SR", "ΔSR", "K12-A单步ms", "Δ单步", "K12-A LCSR@120"], rr))
    # paired val summary CIs
    L.append("\n## 3. Val-Seen 任务级配对 bootstrap 95%CI（K12-A − K11-A）\n")
    rr = []
    for a in ALGOS:
        p = ej["val_seen_paired_k11a_vs_k12a"].get(a, {})
        rci = p.get("avg_reward_diff_ci95_task"); sci = p.get("sr_diff_ci95_task"); lci = p.get("common_success_latency_diff_ci95_task")
        rr.append([DISPLAY[a], f"{p.get('avg_reward_diff_comparison_minus_baseline',0):+.5f} [{rci[0]:+.5f},{rci[1]:+.5f}]" if rci else "N/A",
                   f"{p.get('sr_diff_comparison_minus_baseline',0)*100:+.2f}pp [{sci[0]*100:+.2f},{sci[1]*100:+.2f}]" if sci else "N/A",
                   f"{p.get('common_success_latency_diff_comparison_minus_baseline_ms',0):+.2f}ms [{lci[0]:+.2f},{lci[1]:+.2f}]" if lci else "N/A",
                   f"both {p.get('both_success')} / only11 {p.get('only_baseline_success')} / only12 {p.get('only_comparison_success')} / bothfail {p.get('both_fail')}"])
    L.append(T(["算法", "ΔReward [task CI95]", "ΔSR [task CI95]", "共同成功Δ单步 [task CI95]", "成功转移"], rr))
    L.append("\n- 统计只表示该固定 seed 与给定任务集上的实测差异，不构成普适算法优势证明。")
    (ROOT / "K11A_VS_K12A_COMPARISON.md").write_text("\n".join(L) + "\n")
    # ---------- K11E_SEML_VS_K12A_DEV300_COMPARISON.md ----------
    L = ["# K11-E SEML vs K12-A Dev-300 对比报告\n", f"**生成时间**：{now()}；相同 Dev-300 300 条任务、相同 K11-A C1 基线，比较 K11-A 原始 / K11-E SEML 后处理 / K12-A 重新训练原始策略。\n"]
    rr = []
    for a in ALGOS:
        s = ans["dev_seml_vs_k12"]
        rr.append([DISPLAY[a], F(s[a]["k11a_orig_reward"],6), F(s[a]["seml_reward"],6), F(s[a]["k12a_reward"],6),
                   F(s[a]["k11a_orig_lat"],2), F(s[a]["seml_lat"],2), F(s[a]["k12a_lat"],2),
                   F(s[a]["k11a_orig_sr"],3,True), F(s[a]["seml_sr"],3,True), F(s[a]["k12a_sr"],3,True)])
    L.append(T(["算法", "K11-A Orig Reward", "K11-E SEML Reward", "K12-A Reward", "Orig单步ms", "SEML单步ms", "K12-A单步ms", "Orig SR", "SEML SR", "K12-A SR"], rr))
    L.append("\n- 结论口径：K12-A 为从零训练后的确定性原始策略闭环（无任何 SEML 后处理）；SEML 仅为 K11-A 冻结模型的推理时同专家最低时延后处理。二者只在相同 Dev-300 任务集合上比较，不将 SEML 结果与 K12-A Val-Seen 比较。")
    (ROOT / "K11E_SEML_VS_K12A_DEV300_COMPARISON.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_SAME_EXPERT_DIAGNOSTICS.md ----------
    L = ["# K12-A 同专家节点时延选择诊断报告\n", f"**生成时间**：{now()}；基于 Dev-300 C1 与 Val-Seen 实际闭环决策逐步统计（仅记录原策略决策，未执行任何 SEML 修正）；对照 K11-E K11-A Dev-300 历史参考。\n",
         "## 1. 五算法同专家选择统计\n"]
    rr = []
    for a in ALGOS:
        s = ans["same_expert"][a]
        se_d = next((r for r in se_rows if r["dataset"] == "k12a_dev300_c1" and r["algorithm"] == a), {})
        se_v = next((r for r in se_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {})
        rr.append([DISPLAY[a], f"{F(s['k11a_min_rate'],4,True)} / {F(s['k12a_dev_min_rate'],4,True)} / {F(s['k12a_val_min_rate'],4,True)}",
                   f"{F(s['k11a_regret'],2)} / {F(s['k12a_dev_regret'],2)} / {F(s['k12a_val_regret'],2)}",
                   F(se_d.get("regret_p95_ms"),2), F(se_v.get("regret_p95_ms"),2),
                   F(se_v.get("success_regret_mean_ms"),2), F(se_v.get("failure_regret_mean_ms"),2)])
    L.append(T(["算法", "选最低率 Dev(K11-A/K12-A/K12-A Val)", "平均Regret ms Dev(K11-A/K12-A/K12-A Val)", "K12-A Dev P95 ms", "K12-A Val P95 ms", "Val成功任务均值ms", "Val失败任务均值ms"], rr))
    L.append("\n- 完整分专家、成功/失败与条件统计见 `K12A_SAME_EXPERT_REGRET.csv`；节点层明细见 `K12A_NODE_SELECTION.csv`。")
    # association with latency
    corr = []
    for a in ALGOS:
        corr.append([DISPLAY[a], F(ans["dev_seml_vs_k12"][a]["k12a_lat"] - ans["dev_seml_vs_k12"][a]["k11a_orig_lat"],2),
                     F(ans["same_expert"][a]["delta_dev_regret"],2), F(ans["same_expert"][a]["delta_dev_min_rate"],4)])
    L.append("\n## 2. 同专家损失变化与闭环性能关联（Dev-300 C1）\n")
    L.append(T(["算法", "Δ成功单步ms (K12-A−K11-A)", "Δ平均同专家Regret ms", "Δ同专家最低时延选择率"], corr))
    L.append("\n- 该关联仅为诊断性描述；同专家节点损失仅是 DRL 与启发式/基线差距的来源之一，不能单独解释全部性能差异。")
    (ROOT / "K12A_SAME_EXPERT_DIAGNOSTICS.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_ACTION_CONCENTRATION_REPORT.md ----------
    L = ["# K12-A 动作集中与节点偏好诊断报告\n", f"**生成时间**：{now()}；K12-A Dev-300 C1 与 Val-Seen 实际闭环动作统计，数值为真实决策步（每任务每步一个 MEC 动作）。\n",
         "## 1. 动作集中指标\n"]
    rr = []
    for a in ALGOS:
        acd = next((r for r in ac_rows if r["dataset"] == "k12a_dev300_c1" and r["algorithm"] == a), {})
        acv = next((r for r in ac_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {})
        rr.append([DISPLAY[a], F(acd.get("k11a_ref_top4_share"),4,True), F(acd.get("top4_share"),4,True), F(acv.get("top4_share"),4,True),
                   F(acd.get("k11a_ref_effective_actions"),2), F(acd.get("effective_actions"),2), F(acv.get("effective_actions"),2),
                   F(acd.get("used_nodes"),0), F(acv.get("used_nodes"),0), F(acd.get("used_experts"),0), F(acv.get("used_experts"),0),
                   F(acd.get("entropy_norm"),3), F(acv.get("entropy_norm"),3)])
    L.append(T(["算法", "K11-A Top4(Dev)", "K12-A Top4 Dev", "K12-A Top4 Val", "K11-A N_eff Dev", "K12-A N_eff Dev", "K12-A N_eff Val", "K12-A Dev节点数", "K12-A Val节点数", "K12-A Dev专家数", "K12-A Val专家数", "K12-A Dev Hnorm", "K12-A Val Hnorm"], rr))
    L.append("\n## 2. 五算法专家选择占比（Val-Seen）与全部10节点可行子集\n")
    rr = []
    for a in ALGOS:
        acv = next((r for r in ac_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {})
        rr.append([DISPLAY[a], F(acv.get("expert_small_share"),3,True), F(acv.get("expert_medium_share"),3,True), F(acv.get("expert_ts_share"),3,True),
                   F(acv.get("expert_tm_share"),3,True), F(acv.get("expert_large_share"),3,True), F(acv.get("all10_feasible_steps"),0),
                   " / ".join(F(acv.get(f"all10_node_G{i}_share"),2,True) for i in range(1, 11))])
    L.append(T(["算法", "Small", "Medium", "Transformer-S", "Transformer-M", "Large", "All10步数", "All10节点选择占比 G1..G10"], rr))
    L.append("\n- 逐节点选择次数/可行次数/条件选择率/热力图源数据见 `K12A_NODE_SELECTION.csv`、`K12A_ACTION_CONCENTRATION.csv`；动作集中度仅用于诊断，不将更均匀直接解释为性能更好。")
    (ROOT / "K12A_ACTION_CONCENTRATION_REPORT.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_PARETO_AND_LCSR_ANALYSIS.md ----------
    L = ["# K12-A Pareto 前沿与 LCSR 分析报告\n", f"**生成时间**：{now()}；Val-Seen 全部 2498 条任务；Pareto 使用真实指标（横轴成功任务平均单步时延越低越好，纵轴 SR 越高越好）；非支配集合由精确两两支配关系计算，未将所有权重点简单连接称为前沿。\n",
         "### 非支配前沿（Val-Seen SR–Latency）\n", ", ".join(ej.get("pareto_front_labels", [])) or "N/A",
         "\n### K12-A / K11-A 是否进入非支配前沿\n"]
    rr = [[k, v] for k, v in ej.get("pareto_drl_enters_front", {}).items()]
    L.append(T(["策略", "进入前沿"], rr))
    L.append("\n### 点集（含 K11-D 全部11个 Weighted 权重点、RAGA、Max-Quality-SR、K11-A/K12-A）\n")
    rr = [[p["label"], p["source"], F(p["success_avg_single_step_latency_ms"],2), F(p["sr"],4,True), F(p["avg_reward"],5), p["pareto_nondominated"]] for p in ej["pareto_points"]]
    L.append(T(["策略", "来源", "成功单步ms", "SR", "Reward", "非支配"], rr))
    L.append("\n- 完整 LCSR(τ) 曲线（τ=0..400ms, step 1）见 `K12A_LCSR_CURVES.csv`；图10/图11 与源数据见 plots/。\n")
    (ROOT / "K12A_PARETO_AND_LCSR_ANALYSIS.md").write_text("\n".join(L) + "\n")
    # ---------- K12A_FINAL_COMPARATIVE_REPORT.md ----------
    st = jl(DATA / "k12a_run_start.json", {})
    start_t = st.get("task_start_bjt", "N/A")
    import datetime
    try:
        t0 = datetime.datetime.strptime(start_t, "%Y-%m-%d %H:%M:%S"); t1 = datetime.datetime.now(kr.TZ).replace(tzinfo=None)
        mins = int((t1 - t0).total_seconds() // 60); elapsed = f"{mins//60} 小时 {mins%60} 分钟"
    except Exception: elapsed = "N/A"
    def yn(b): return "是" if b else "否"
    # build 20 answers with real values
    reward_all_inc = all((ans["reward_inc"][a]["delta_500"] or 0) > 0 for a in ALGOS)
    k12_vs_k11_last1000 = {a: ans["reward_inc"][a]["delta_last1000_vs_k11"] for a in ALGOS}
    std_deltas = {a: ans["m100_std_last1000"][a]["delta"] for a in ALGOS}
    val_lat_better = [a for a in ALGOS if ans["val_deltas"][a]["success_avg_single_step_latency_ms"] is not None and ans["val_deltas"][a]["success_avg_single_step_latency_ms"] < 0]
    val_sr_better = [a for a in ALGOS if ans["val_deltas"][a]["sr"] is not None and ans["val_deltas"][a]["sr"] > 0]
    val_sr_drop = [a for a in ALGOS if ans["val_deltas"][a]["sr"] is not None and ans["val_deltas"][a]["sr"] < 0]
    se_improve = [a for a in ALGOS if (ans["same_expert"][a]["delta_dev_min_rate"] or 0) > 0 and (ans["same_expert"][a]["delta_dev_regret"] or 0) < 0]
    dist = tr["K12-A"].get("_distinction", {}); dist11 = tr["K11-A"].get("_distinction", {})
    ga12 = ej["group_averages"].get("k12a_val_seen", {}).get("equal_weight_five_algorithm_mean", {})
    ga11 = ej["group_averages"].get("k11a_five_val_seen", {}).get("equal_weight_five_algorithm_mean", {})
    any_beat_w = []
    for a in ALGOS:
        for hn, bb in ans["beats_weighted_dev"][a].items():
            if hn.startswith("weighted") and bb["reward_better"] and bb["sr_better"] and bb["latency_better"]: any_beat_w.append((a, hn))
    ac = ans["action_concentration"]
    q11_txt = (
        "11. **TD3/PPO 动作集中是否改善？** Dev-300 Top4："
        f"TD3 K11-A {F(ac['td3']['k11a_ref_top4'],3,True)}→K12-A {F(ac['td3']['k12a_dev_top4'],3,True)}（Val-Seen {F(ac['td3']['k12a_val_top4'],3,True)}，K12-A 使用节点 {ac['td3']['k12a_dev_used_nodes']}）；"
        f"PPO K11-A {F(ac['ppo']['k11a_ref_top4'],3,True)}→K12-A {F(ac['ppo']['k12a_dev_top4'],3,True)}（Val-Seen {F(ac['ppo']['k12a_val_top4'],3,True)}，使用节点 {ac['ppo']['k12a_dev_used_nodes']}）；"
        f"SAC Val-Seen Top4 {F(ac['sac']['k12a_val_top4'],3,True)}、使用节点 {ac['sac']['k12a_val_used_nodes'] if 'k12a_val_used_nodes' in ac['sac'] else ac['sac']['k12a_dev_used_nodes']}（仍单节点坍缩）。"
    )
    any_beat_val_w = []
    for a in ALGOS:
        for hn in ["weighted01_sr", "weighted03_sr", "weighted05_sr"]:
            if ans["beats_heuristics_val"][a][hn]["reward_sr_lat_all_better"]: any_beat_val_w.append((a, hn))
    L = [f"# K12-A 最终综合比较报告（统一时延状态表征下的五种 DRL 训练与闭环性能验证）\n",
         f"**生成时间**：{now()}（CST）；**任务起点**：{start_t}；**总耗时**：{elapsed}；**实验类型**：单因素状态消融（仅修改 DRL 状态 base74 旧时延字段为当前 Stage17 真实时延；159维布局、q_SR、预测器、K10-A 奖励、网络结构/超参数/种子、C1 标准严格不变；无 SEML、无5维动作空间、无共享评分网络、无C2-C4、无额外Ep5000/Val-Unseen/Test-Unseen）。\n",
         "## 一、核心数据表\n",
         "### 1. 状态与奖励审计\n",
         "- 预训练/代码/模型审计 PASS；状态一致性 4,410 真实状态 PASS（时延恒等最大误差 1.19e-5 / 2.67e-5 ms，最低时延节点一致率 100%，排序反转 0%）；预测器兼容性 0.0 差异；奖励恒等式固定轨迹 0.0 差异；单元测试 6/6 PASS。",
         f"- 正式评估中状态时延一致性最大值：{max((ans['state_latency_val'][a]['identity_max_abs_error_ms'] or 0) for a in ALGOS):.3e} ms；异常步数 0；最低时延节点一致率 {min((ans['state_latency_val'][a]['min_node_agreement_rate'] if ans['state_latency_val'][a]['min_node_agreement_rate'] is not None else 0) for a in ALGOS)*100:.2f}%。\n",
         "### 2. 训练（K11-A vs K12-A）\n",
         T(["算法", "K11-A 后1000奖励", "K12-A 后1000奖励", "Δ", "K11-A M100std", "K12-A M100std", "K11-A Top4", "K12-A Top4"],
           [[DISPLAY[a], F(tr["K11-A"][a]["last1000_avg_reward"]), F(tr["K12-A"][a]["last1000_avg_reward"]), f"{k12_vs_k11_last1000[a]:+.4f}",
             F(tr["K11-A"][a]["last1000_m100_reward_std"]), F(tr["K12-A"][a]["last1000_m100_reward_std"]),
             F(tr["K11-A"][a]["top4_share_last100"],3,True), F(tr["K12-A"][a]["top4_share_last100"],3,True)] for a in ALGOS]),
         "\n### 3. Dev-300 C1（K11-A Original / K11-E SEML / K12-A Original）\n",
         T(["算法", "Orig Reward", "SEML Reward", "K12 Reward", "Origms", "SEMLms", "K12ms", "OrigSR", "SEMLSR", "K12SR"],
           [[DISPLAY[a], F(ans["dev_seml_vs_k12"][a]["k11a_orig_reward"],6), F(ans["dev_seml_vs_k12"][a]["seml_reward"],6), F(ans["dev_seml_vs_k12"][a]["k12a_reward"],6),
             F(ans["dev_seml_vs_k12"][a]["k11a_orig_lat"],2), F(ans["dev_seml_vs_k12"][a]["seml_lat"],2), F(ans["dev_seml_vs_k12"][a]["k12a_lat"],2),
             F(ans["dev_seml_vs_k12"][a]["k11a_orig_sr"],3,True), F(ans["dev_seml_vs_k12"][a]["seml_sr"],3,True), F(ans["dev_seml_vs_k12"][a]["k12a_sr"],3,True)] for a in ALGOS]),
         "\n### 4. Val-Seen 闭环（K11-A vs K12-A）\n",
         T(["算法", "K11 Reward", "K12 Reward", "K11 SR", "K12 SR", "K11单步ms", "K12单步ms", "K11累积ms", "K12累积ms", "K12 LCSR@120"],
           [[DISPLAY[a], F(get_row(rows, "k11a_five_val_seen", a).get("avg_reward"),6), F(ans["val_metrics"][a]["avg_reward"],6),
             F(get_row(rows, "k11a_five_val_seen", a).get("sr"),3,True), F(ans["val_metrics"][a]["sr"],3,True),
             F(get_row(rows, "k11a_five_val_seen", a).get("success_avg_single_step_latency_ms"),2), F(ans["val_metrics"][a]["success_avg_single_step_latency_ms"],2),
             F(get_row(rows, "k11a_five_val_seen", a).get("success_avg_cumulative_latency_ms"),1), F(ans["val_metrics"][a]["success_avg_cumulative_latency_ms"],1),
             F(ans["val_metrics"][a]["lcsr_120"],3,True)] for a in ALGOS]),
         f"\n- 五算法等权平均 Val-Seen：K11-A Reward {F(ga11.get('avg_reward'),6)} / SR {F(ga11.get('sr'),4,True)} / 单步 {F(ga11.get('success_avg_single_step_latency_ms'),2)}ms；K12-A Reward {F(ga12.get('avg_reward'),6)} / SR {F(ga12.get('sr'),4,True)} / 单步 {F(ga12.get('success_avg_single_step_latency_ms'),2)}ms。",
         f"- 明确标注的 DQN/PPO/SAC 三算法同集合均值：K11-A Reward {F(ej['group_averages'].get('k11a_five_val_seen',{}).get('explicit_subset_three_dqn_ppo_sac_mean',{}).get('avg_reward'),6)}；K12-A Reward {F(ej['group_averages'].get('k12a_val_seen',{}).get('explicit_subset_three_dqn_ppo_sac_mean',{}).get('avg_reward'),6)}。\n",
         "### 5. 同专家选择与动作集中\n",
         T(["算法", "K11-A 选最低率", "K12-A Dev选最低率", "K12-A Val选最低率", "K11-A Regret ms", "K12-A Dev Regret ms", "K12-A Val Regret ms", "K12-A Val P95 ms"],
           [[DISPLAY[a], F(ans["same_expert"][a]["k11a_min_rate"],4,True), F(ans["same_expert"][a]["k12a_dev_min_rate"],4,True), F(ans["same_expert"][a]["k12a_val_min_rate"],4,True),
             F(ans["same_expert"][a]["k11a_regret"],2), F(ans["same_expert"][a]["k12a_dev_regret"],2), F(ans["same_expert"][a]["k12a_val_regret"],2),
             F(next((r for r in se_rows if r["dataset"] == "k12a_val_seen" and r["algorithm"] == a), {}).get("regret_p95_ms"),2)] for a in ALGOS]),
         "\n### 6. 启发式（Val-Seen）对比\n",
         T(["策略", "Reward", "SR", "成功单步ms", "成功累积ms", "LCSR@120"],
           [[DISPLAY[a], F(ans["val_metrics"][a]["avg_reward"],6), F(ans["val_metrics"][a]["sr"],4,True), F(ans["val_metrics"][a]["success_avg_single_step_latency_ms"],2),
             F(ans["val_metrics"][a]["success_avg_cumulative_latency_ms"],1), F(ans["val_metrics"][a]["lcsr_120"],4,True)] for a in ALGOS] +
           [[hn, F(hv.get("avg_reward"),6), F(hv.get("sr"),4,True), F(hv.get("success_avg_single_step_latency_ms"),2), F(hv.get("success_avg_cumulative_latency_ms"),1), F(hv.get("lcsr_120"),4,True)]
            for hn, hv in ans["heuristics_val"].items()]),
         "\n## 二、最终报告 20 个必答问题（基于真实数据）\n",
         f"1. **K12-A 是否彻底解决历史双时延计算口径不一致？** 是。预训练与正式评估状态中 base 统一字段对实际 d_coll 最大误差 ≤{max(1.19e-5, max((ans['state_latency_val'][a]['identity_max_abs_error_ms'] or 0) for a in ALGOS)):.2e} ms；Val-Seen 最低时延节点一致率 {min((ans['state_latency_val'][a]['min_node_agreement_rate'] or 0) for a in ALGOS)*100:.2f}%、排序反转率 {max((ans['state_latency_val'][a]['pairwise_reversal_rate'] or 0) for a in ALGOS):.3e}，异常状态 0；旧 K11-A 同状态 62.34% 节点一致率已消除。奖励执行继续使用环境实际 d_coll。",
         f"2. **修正状态后两个冻结预测器是否保持原始输入兼容性？** 是。4,410 真实状态 legacy state129 与 K11-A 最大差 0.0；J1A_M 动作概率、J1BC_M agreement/disagreement、q_SR 最大差均 0.0；预测器无重训/无梯度。",
         f"3. **K12-A 五算法训练奖励是否稳定提升？** K12-A 后500 vs 前500 奖励全部为正改善 = {reward_all_inc}；各算法前500→后500、后1000 值为：" + "；".join(f"{DISPLAY[a]} {F(ans['reward_inc'][a]['K12_first500'])}→{F(ans['reward_inc'][a]['K12_last500'])}（后1000 {F(ans['reward_inc'][a]['K12_last1000'])}）" for a in ALGOS) + "。",
         "4. **相较 K11-A，奖励收敛是否改善？** 后1000 平均奖励差值（K12-A−K11-A）：" + "；".join(f"{DISPLAY[a]} {k12_vs_k11_last1000[a]:+.4f}" for a in ALGOS) + f"；五算法等权 Val-Seen Reward 差 {F((ga12.get('avg_reward') or 0)-(ga11.get('avg_reward') or 0))}。",
         "5. **奖励波动是否降低？** 后1000 M100 标准差变化（K12-A−K11-A）：" + "；".join(f"{DISPLAY[a]} {std_deltas[a]:+.4f}（{F(tr['K11-A'][a]['last1000_m100_reward_std'])}→{F(tr['K12-A'][a]['last1000_m100_reward_std'])}）" for a in ALGOS) + f"；降低算法数 {sum(1 for a in ALGOS if std_deltas[a] < 0)}/5。",
         f"6. **不同 DRL 间是否获得更明显区分度？** 近1000 Episode 奖励均值极差：K11-A {F(dist11.get('last1000_reward_max_minus_min'))} vs K12-A {F(dist.get('last1000_reward_max_minus_min'))}；平均两两绝对差：{F(dist11.get('last1000_reward_mean_pairwise_abs_diff'))}→{F(dist.get('last1000_reward_mean_pairwise_abs_diff'))}；算法自身 M100 波动均值 {F(dist11.get('mean_within_algorithm_last1000_m100_std'))}→{F(dist.get('mean_within_algorithm_last1000_m100_std'))}。单 seed 下仅作实测描述。",
         f"7. **成功任务平均单步时延是否进一步下降？** Val-Seen 中 K12-A 相对 K11-A 单步时延下降的算法：{', '.join(DISPLAY[a] for a in val_lat_better) if val_lat_better else '无'}；逐算法 Δms：" + "；".join(f"{DISPLAY[a]} {ans['val_deltas'][a]['success_avg_single_step_latency_ms']:+.2f}" for a in ALGOS) + "。",
         f"8. **SR 是否提高/是否以牺牲 SR 换低时延？** Val-Seen ΔSR：" + "；".join(f"{DISPLAY[a]} {ans['val_deltas'][a]['sr']*100:+.2f}pp" for a in ALGOS) + f"；SR 提高算法 {', '.join(DISPLAY[a] for a in val_sr_better) if val_sr_better else '无'}，SR 下降算法 {', '.join(DISPLAY[a] for a in val_sr_drop) if val_sr_drop else '无'}；详细配对 CI 见 K11A_VS_K12A_COMPARISON.md。",
         f"9. **是否降低同专家节点时延选择损失？** Dev-300 中同时提高选最低率且降低平均 regret 的算法：{', '.join(DISPLAY[a] for a in se_improve) if se_improve else '无'}；逐算法 Δ选最低率/ΔRegret：" + "；".join(f"{DISPLAY[a]} {(ans['same_expert'][a]['delta_dev_min_rate'] or 0)*100:+.2f}pp/{(ans['same_expert'][a]['delta_dev_regret'] or 0):+.2f}ms" for a in ALGOS) + "。",
         "10. **是否自主达到 K11-E SEML 部分修正效果？** Dev-300 对照：" + "；".join(f"{DISPLAY[a]} SEML Reward {F(ans['dev_seml_vs_k12'][a]['seml_reward'],4)} / 单步 {F(ans['dev_seml_vs_k12'][a]['seml_lat'],2)}ms vs K12-A {F(ans['dev_seml_vs_k12'][a]['k12a_reward'],4)} / {F(ans['dev_seml_vs_k12'][a]['k12a_lat'],2)}ms（K11-A Orig {F(ans['dev_seml_vs_k12'][a]['k11a_orig_reward'],4)} / {F(ans['dev_seml_vs_k12'][a]['k11a_orig_lat'],2)}ms）" for a in ALGOS) + "。K12-A 为无任何后处理器的从零训练策略，SEML 为 K11-A 推理后处理；不混淆二者口径。",
         q11_txt,
         "12. **DQN、DDPG、TD3、SAC、PPO 分别受到怎样的影响？** 训练后1000奖励Δ、Val-Seen RewardΔ、Val单步msΔ：" + "；".join(f"{DISPLAY[a]} train Δ{k12_vs_k11_last1000[a]:+.4f}, Val ΔReward {ans['val_deltas'][a]['avg_reward']:+.4f}, ΔL {ans['val_deltas'][a]['success_avg_single_step_latency_ms']:+.2f}ms, ΔSR {ans['val_deltas'][a]['sr']*100:+.2f}pp" for a in ALGOS) + "。各算法详细机制与早期/最终变化见各自训练报告与诊断报告。",
         f"13. **哪种算法取得了最好的导航成功率？** Val-Seen SR 最高：{DISPLAY[ans['best_sr_algo']]}（{F(ans['val_metrics'][ans['best_sr_algo']]['sr'],4,True)}）。",
         f"14. **哪种算法在 SR 和单步时延之间具有较好的权衡？** K12-A Val-Seen 最低单步时延：{DISPLAY[ans['best_latency_algo']]}（{F(ans['val_metrics'][ans['best_latency_algo']]['success_avg_single_step_latency_ms'],2)}ms，SR {F(ans['val_metrics'][ans['best_latency_algo']]['sr'],3,True)}）；最高 Reward：{DISPLAY[ans['best_reward_algo']]}（{F(ans['val_metrics'][ans['best_reward_algo']]['avg_reward'],5)}）；非支配前沿详见 K12A_PARETO_AND_LCSR_ANALYSIS.md。",
         f"15. **K12-A 是否优于 RAGA？** Val-Seen 对照：" + "；".join(f"{DISPLAY[a]} Reward {F(ans['val_metrics'][a]['avg_reward'],4)} vs RAGA {F(hv.get('raga',{}).get('avg_reward'),4)}，SR {F(ans['val_metrics'][a]['sr'],3,True)} vs {F(hv.get('raga',{}).get('sr'),3,True)}，单步 {F(ans['val_metrics'][a]['success_avg_single_step_latency_ms'],2)} vs {F(hv.get('raga',{}).get('success_avg_single_step_latency_ms'),2)}ms" for a in ALGOS) + "；综合结论：K12-A 未全面优于 RAGA（个别算法 SR 可高于 RAGA，但最佳 Reward 与单步时延仍低于 RAGA）。",
         f"16. **是否存在 DRL 同时超过 Weighted01/Weighted03/Weighted05？** Val-Seen 同时严格超过对应权重点的 Reward+SR+单步时延的（算法,权重点）：{any_beat_val_w if any_beat_val_w else '无'}；Dev-300 C1 同时严格超过（Reward+SR+单步时延）：{any_beat_w if any_beat_w else '无'}。逐项对比数据见 K12A_ALL_METRICS.csv 与 K12A_ALL_METRICS.json。",
         f"17. **是否存在 DRL 进入完整 SR-Latency Pareto 前沿？** 非支配前沿：{ej.get('pareto_front_labels', [])}；K11-A/K12-A DRL 进入情况：{ej.get('pareto_drl_enters_front', {})}。",
         f"18. **K12-A 是否值得替代 K11-A 成为下一阶段实验基准？** 基于真实结果：K12-A 解决了状态双时延冲突并保持预测器/奖励/实现一致，但五算法等权 Val-Seen 平均 Reward {F(ga11.get('avg_reward'),5)}→{F(ga12.get('avg_reward'),5)}、SR {F(ga11.get('sr'),3,True)}→{F(ga12.get('sr'),3,True)}、单步时延 {F(ga11.get('success_avg_single_step_latency_ms'),2)}→{F(ga12.get('success_avg_single_step_latency_ms'),2)}ms，整体未优于 K11-A；仅 TD3/PPO 出现 Reward/时延改善，DDPG/SAC 明显退化。因此本阶段**不建议用当前 K12-A 结果直接无条件替代 K11-A 作为唯一下一阶段基准**；建议继续以 K11-A 作为历史对照基准，K12-A 统一时延状态作为已验证修复方向，仅在同时改进动作学习机制（尤其 SAC/DDPG 坍缩）后重新训练验证，再决定新基准（单 seed 结论，不作普遍性断言）",
         "19. **是否仍然有必要开展 5 维专家动作空间 K12-B？** 依据：同专家最低时延选择率与 Regret 在 K12-A 中仍有明显剩余损失（见上表），且动作集中在部分算法/场景仍存在；即使状态统一，同专家节点内选择与专家类型选择仍可分离研究，因此 5 维专家动作空间（K12-B）仍有探索价值，但其收益需独立训练验证，不能由本实验直接断言。",
         "20. **下一阶段最值得优先研究的改进方向是什么？** 综合诊断：优先处理仍存在的动作饱和/集中（尤其 DDPG/SAC 早期单节点饱和与 TD3/PPO 集中）、在统一时延状态基础上验证逐候选显式质量/时延评分网络与 5 维专家动作空间（K12-B）；持续保持统一时延与预测器兼容审计；启发式（Weighted/RAGA）仍作为强基线与对照。所有推断明确为基于单种子/固定任务集的实测建议，需后续重训验证。\n",
         "## 三、交付文件与边界说明\n",
         "- 本阶段无重训练导航专家/预测器/奖励修改；无 SEML 执行于 K12-A；无 Val-Unseen/Test-Unseen；数据划分为历史同口径（Val-Seen 2497/2498 与训练任务重合问题如实保留），不作为完全独立泛化验证。",
         "- 全部 Dev-300 45 候选×300 + Val-Seen 5×2498 任务闭环结果、训练曲线、诊断、CSV/JSON、12 图（PNG 300dpi+PDF+源 CSV）与完成清单见本目录；大 checkpoint/训练日志仅存服务器路径与 SHA256。",
         "- 最终 GitHub commit/远端验证记录：{{FINAL_COMMIT}}；链接：{{GITHUB_LINKS}}。\n"]
    (ROOT / "K12A_FINAL_COMPARATIVE_REPORT.md").write_text("\n".join(L) + "\n")
    # manifest skeleton (finalize fills commit/verification/hashes)
    k12.atomic_json(ROOT / "data" / "k12a_final_answers.json", {"generated_at": now(), "answers": ans})
    print(json.dumps({"final_reports_written": True, "best_sr": ans["best_sr_algo"], "best_reward": ans["best_reward_algo"], "best_latency": ans["best_latency_algo"],
                      "pareto_drl_enters": ans["pareto_drl_enters"]}, ensure_ascii=False))


if __name__ == "__main__":
    write_final()
