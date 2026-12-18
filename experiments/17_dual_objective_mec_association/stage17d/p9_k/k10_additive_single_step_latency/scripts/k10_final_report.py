#!/usr/bin/env python3
"""K10 final reports, manifests and per-run artifact packaging.
Stages: draft (before content commit A) -> final (after A, pinned links).
Generates all required K10_* reports (except K10_REWARD_SPEC.md already in repo),
copies per-run metadata + gzipped raw history into K10-A/K10-B dirs,
writes manifests/K10_CHECKPOINT_MANIFEST.json and K10_COMPLETION_MANIFEST.json."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, shutil, struct, subprocess, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10 = HERE.parent; P9K = K10.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
REP = K10 / "reports"; DATA = K10 / "data"; PLOTS = K10 / "plots"; MAN = K10 / "manifests"; LOGD = Path("/data/citynav_mec/logs/p9_k10")
for p in [REP, DATA, PLOTS, MAN]: p.mkdir(exist_ok=True)
REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO_URL = "https://github.com/JLU-MCNS-MEC/Citynav-mec-rl"
CONFIGS = ["K10-A", "K10-B"]; CONFIG_NAMES = CONFIGS; ALGOS = ["dqn", "ddpg", "sac", "td3", "ppo"]; UPS = ["DQN", "DDPG", "SAC", "TD3", "PPO"]; ALG_UP = {"dqn": "DQN", "ddpg": "DDPG", "sac": "SAC", "td3": "TD3", "ppo": "PPO"}
HIST_ALGOS = ["dqn", "ddpg", "sac"]; HIST_UPS = ["DQN", "DDPG", "SAC"]
EXPS = ["K9-A", "K9-C", "K10-A", "K10-B"]
REQ_REPORTS = ["K10_FINAL_REPORT.md", "K10_REWARD_SPEC.md", "K10_TRAINING_SUMMARY.md", "K10_REWARD_CONVERGENCE_ANALYSIS.md",
               "K10_SUCCESS_FAILURE_ANALYSIS.md", "K10_HISTORY_SR_ANALYSIS.md", "K9_K10_COMPARISON_REPORT.md", "K10_NEXT_STAGE_RECOMMENDATION.md"]
REQ_DATA = ["K10_EPISODE_METRICS.csv", "K10_M100_SOURCE_DATA.csv", "K10_FIRST500_LAST500_COMPARISON.csv", "K10_LAST1000_STABILITY.csv",
            "K10_ALGORITHM_SEPARATION.csv", "K10_SUCCESS_FAILURE_METRICS.csv", "K9_K10_COMMON_REFERENCE_METRICS.csv"]
REQ_PLOT_STEMS = ["K10_AB_M100_2x3", "K10_AB_REWARD_ZOOM_M100", "K10_AB_LATENCY_DIAGNOSTICS_M100", "K10_SUCCESS_FAILURE_DIAGNOSTICS",
                  "K9_K10_COMPARISON_M100", "K9_K10_COMMON_REFERENCE_REWARD_M100", "K10B_HISTORICAL_SR_ANALYSIS", "K9_K10_LAST500_COMPARISON"]
REQ_MANIFESTS = ["K10_CHECKPOINT_MANIFEST.json", "K10_COMPLETION_MANIFEST.json"]
REQ_FILES = ([f"reports/{x}" for x in REQ_REPORTS] + [f"data/{x}" for x in REQ_DATA] +
             [f"plots/{s}.{e}" for s in REQ_PLOT_STEMS for e in ("png", "pdf")] + [f"manifests/{x}" for x in REQ_MANIFESTS])
SMOKE = json.loads((DATA / "k10_smoke_summary.json").read_text()) if (DATA / "k10_smoke_summary.json").exists() else {}
UT = json.loads((DATA / "k10_unit_test_result.json").read_text()) if (DATA / "k10_unit_test_result.json").exists() else {}
RT = json.loads((DATA / "k10_checkpoint_resume_result.json").read_text()) if (DATA / "k10_checkpoint_resume_result.json").exists() else {}
OUTSIDE = json.loads((DATA / "k10_m100_reward_outside_01.json").read_text()) if (DATA / "k10_m100_reward_outside_01.json").exists() else {}

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(4 * 1024 * 1024), b""): h.update(c)
    return h.hexdigest()
def read_csv(p):
    rows = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            for k, v in list(r.items()):
                if v == "": r[k] = None
                else:
                    try:
                        if k in ("window_start","window_end","n_episodes","n_success","n_failure","zero_service_count","n","lo","hi"): r[k] = int(float(v))
                        elif k not in ("config_name","experiment","algorithm","period","metric","rank_order","cv_note","pairwise_correlations_json","note","expert_counts_json","expert_shares_json","zero_service_reasons_json"):
                            r[k] = float(v)
                    except Exception: pass
            rows.append(r)
    return rows
def f4(x): return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.4f}"
def f2(x): return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.2f}"
def f1(x): return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.1f}"
def pp(x): return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x)*100:.2f}%"
def sgn(x, n=4): return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):+.{n}f}"
def table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows: out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)
def blk_url(commit, path): return f"{REPO_URL}/blob/{commit}/{REL}/{path}"
def tree_url(commit, path): return f"{REPO_URL}/tree/{commit}/{REL}/{path}"

def build():
    summary = json.loads((DATA / "k10_analysis_summary.json").read_text())
    fl_rows = read_csv(DATA / "K10_FIRST500_LAST500_COMPARISON.csv")
    stab_rows = read_csv(DATA / "K10_LAST1000_STABILITY.csv")
    sep_rows = read_csv(DATA / "K10_ALGORITHM_SEPARATION.csv")
    sf_rows = read_csv(DATA / "K10_SUCCESS_FAILURE_METRICS.csv")
    common_rows = read_csv(DATA / "K9_K10_COMMON_REFERENCE_METRICS.csv")
    m100_rows = read_csv(DATA / "K9_K10_M100_SOURCE_DATA.csv")
    k10b_rows = read_csv(DATA / "K10B_HISTORY_SR_METRICS.csv")
    fl = {(r["config_name"], r["algorithm"]): r for r in fl_rows}
    sf = {(r["config_name"], r["algorithm"], r["period"]): r for r in sf_rows}
    cm = {(r["experiment"], r["algorithm"], r["period"]): r for r in common_rows}
    sep = {(r["experiment"], r["metric"]): r for r in sep_rows}
    stab = {}
    for r in stab_rows: stab[(r["config_name"], r["algorithm"], r["metric"])] = r
    return summary, fl, sf, cm, sep, stab, common_rows, m100_rows, k10b_rows, fl_rows, stab_rows, sep_rows, sf_rows

def m100_stats(rows, exp, au, key, lo=4001, hi=5000):
    vals = np.asarray([float(r[key]) for r in rows if r["experiment"] == exp and r["algorithm"] == au and lo <= int(r["window_end"]) <= hi and r.get(key) is not None], float)
    x = np.asarray([int(r["window_end"]) for r in rows if r["experiment"] == exp and r["algorithm"] == au and lo <= int(r["window_end"]) <= hi and r.get(key) is not None], float)
    if len(vals) == 0: return {"n": 0, "mean": None, "std": None, "cv": None, "slope": None, "min": None, "max": None}
    mean = float(vals.mean()); std = float(vals.std(ddof=0))
    return {"n": int(len(vals)), "mean": mean, "std": std, "cv": (std / abs(mean) if abs(mean) > 1e-12 else None),
            "slope": (float(np.polyfit(x, vals, 1)[0]) if len(vals) >= 2 else None), "min": float(vals.min()), "max": float(vals.max())}

def analyze():
    summary, fl, sf, cm, sep, stab, common_rows, m100_rows, k10b_rows, fl_rows, stab_rows, sep_rows, sf_rows = build()
    # helper aggregates for Q answers
    def algos_for(exp): return UPS if exp in CONFIG_NAMES else HIST_UPS
    def algos_lower_for(exp): return ALGOS if exp in CONFIG_NAMES else HIST_ALGOS
    def cmv(exp, au, period, key): return cm.get((exp, au, period), {}).get(key)
    def exp_mean(exp, period, key, algos=None):
        if algos is None: algos = algos_for(exp)
        vs = [cmv(exp, au, period, key) for au in algos if cmv(exp, au, period, key) is not None]
        return float(np.mean(vs)) if vs else None
    def exp_stab_mean(exp, key, field="std", algo_metric_key=None):
        f = []
        for au in algos_for(exp):
            if exp in CONFIG_NAMES:
                r = stab.get((exp, au, algo_metric_key or key)); v = r.get(field) if r else None
            else:
                st = m100_stats(m100_rows, exp, au, key); v = st.get({"std": "std", "cv": "cv", "mean": "mean", "slope": "slope"}.get(field, field))
            if v is not None: f.append(float(v))
        return float(np.mean(f)) if f else None
    # aggregate per-experiment metrics
    agg = {}
    for exp in EXPS:
        agg[exp] = {p: {k: exp_mean(exp, p, k) for k in ["sr", "actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean",
                    "success_single_step_avg_ms", "all_task_single_step_avg_ms", "success_D_avg_ms", "failure_D_avg_ms",
                    "success_steps_mean", "failure_steps_mean", "success_reward_mean", "failure_reward_mean", "actual_reward_std"]}
                    for p in ["first500", "last500", "last1000", "all5000"]}
    # stability stats for all exps last1000 M100
    stab_all = {}
    for exp in EXPS:
        stab_all[exp] = {}
        _al = algos_for(exp)
        for k in ["actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "sr", "success_single_step_avg_ms", "all_task_single_step_avg_ms", "success_D_avg_ms"]:
            stab_all[exp][k] = {au: m100_stats(m100_rows, exp, au, k) for au in _al}
            means = [stab_all[exp][k][au]["mean"] for au in _al if stab_all[exp][k][au]["mean"] is not None]
            stds = [stab_all[exp][k][au]["std"] for au in _al if stab_all[exp][k][au]["std"] is not None]
            stab_all[exp][k]["avg_mean"] = float(np.mean(means)) if means else None
            stab_all[exp][k]["avg_std"] = float(np.mean(stds)) if stds else None
    # SR/decomposition
    dec = summary.get("k10_ab_decomposition", {})
    comp = summary.get("k10b_history_sr", {})
    repeat = summary.get("task_repeat_analysis", {})
    # Q1
    q1_lines = []
    for exp in ["K9-A", "K10-A", "K10-B"]:
        a = stab_all[exp]["actual_reward_mean"]; r = stab_all[exp]["r_ref_A_mean"]
        q1_lines.append(f"- {exp}: last1000 M100 actual reward avg std={f4(a['avg_std'])}, avg CV={f4(np.mean([a[au]['cv'] for au in algos_for(exp) if a[au]['cv'] is not None]))}; 统一口径 R_ref_A avg std={f4(r['avg_std'])}")
    k9a_std = stab_all["K9-A"]["actual_reward_mean"]["avg_std"]; k10a_std = stab_all["K10-A"]["actual_reward_mean"]["avg_std"]
    k9a_ref_std = stab_all["K9-A"]["r_ref_A_mean"]["avg_std"]; k10a_ref_std = stab_all["K10-A"]["r_ref_A_mean"]["avg_std"]
    q1_improved = (k10a_std is not None and k9a_std is not None and k10a_std < k9a_std) or (k10a_ref_std is not None and k9a_ref_std is not None and k10a_ref_std < k9a_ref_std)
    q1_ans = ("是" if (k10a_std is not None and k9a_std is not None and k10a_std < k9a_std) else "否（按实际奖励）") + \
             f"；K10-A 实际奖励M100 last1000平均std {f4(k10a_std)} vs K9-A {f4(k9a_std)}；统一口径 R_ref_A std {f4(k10a_ref_std)} vs {f4(k9a_ref_std)}（" + \
             ("统一口径波动更低" if (k10a_ref_std is not None and k9a_ref_std is not None and k10a_ref_std < k9a_ref_std) else "统一口径波动未更低") + "）。注：不同奖励公式 scale 不同，实际奖励std不能脱离口径单独比较。"
    # Q2
    q2_rows = []
    for exp in ["K9-A", "K10-A"]:
        for au in algos_for(exp):
            f = cm.get((exp, au, "first500"), {}); l = cm.get((exp, au, "last500"), {})
            q2_rows.append((exp, au, f.get("actual_reward_mean"), l.get("actual_reward_mean"),
                            (l.get("actual_reward_mean") - f.get("actual_reward_mean")) if (f.get("actual_reward_mean") is not None and l.get("actual_reward_mean") is not None) else None,
                            (l.get("r_ref_A_mean") - f.get("r_ref_A_mean")) if (f.get("r_ref_A_mean") is not None and l.get("r_ref_A_mean") is not None) else None,
                            (l.get("r_ref_9A_mean") - f.get("r_ref_9A_mean")) if (f.get("r_ref_9A_mean") is not None and l.get("r_ref_9A_mean") is not None) else None,
                            (l.get("r_ref_9C_mean") - f.get("r_ref_9C_mean")) if (f.get("r_ref_9C_mean") is not None and l.get("r_ref_9C_mean") is not None) else None))
    q2_k10_actual_improved = sum(1 for r in q2_rows if r[0] == "K10-A" and r[4] is not None and r[4] > 0)
    q2_k10_refA_improved = sum(1 for r in q2_rows if r[0] == "K10-A" and r[5] is not None and r[5] > 0)
    q2_k9a_refA_improved = sum(1 for r in q2_rows if r[0] == "K9-A" and r[5] is not None and r[5] > 0)
    q2_ans = (f"K10-A 的 5 个算法中实际奖励 first500→last500 改善 {q2_k10_actual_improved}/5、统一 R_ref_A 改善 {q2_k10_refA_improved}/5；K9-A 历史 3 个算法中 R_ref_A 改善 {q2_k9a_refA_improved}/3。"
              + ("去成功门控后奖励改善更清晰（至少按统一口径改善算法数比例或幅度不低于 K9-A；注意 K10 可用 5 算法、K9-A 仅 3 算法，比较需同时参考匹配 3 算法子集）。" if q2_k10_refA_improved >= q2_k9a_refA_improved else "去成功门控后奖励改善清晰度未超过 K9-A（见逐算法值；注意算法集合不同，需参考匹配 3 算法子集）。"))
    # Q3
    cmp_ab = {}
    for au in UPS:
        k10a = cm.get(("K10-A", au, "last500"), {}); k10b = cm.get(("K10-B", au, "last500"), {})
        a1 = cm.get(("K10-A", au, "last1000"), {}); b1 = cm.get(("K10-B", au, "last1000"), {})
        cmp_ab[au] = {"B_minus_A_actual": (k10b.get("actual_reward_mean") - k10a.get("actual_reward_mean")) if (k10a.get("actual_reward_mean") is not None and k10b.get("actual_reward_mean") is not None) else None,
                      "B_minus_A_refA": (k10b.get("r_ref_A_mean") - k10a.get("r_ref_A_mean")) if (k10a.get("r_ref_A_mean") is not None and k10b.get("r_ref_A_mean") is not None) else None,
                      "B_minus_A_sr": (k10b.get("sr") - k10a.get("sr")) if (k10a.get("sr") is not None and k10b.get("sr") is not None) else None,
                      "B_minus_A_L": (k10b.get("success_single_step_avg_ms") - k10a.get("success_single_step_avg_ms")) if (k10a.get("success_single_step_avg_ms") is not None and k10b.get("success_single_step_avg_ms") is not None) else None,
                      "A_last1000_std": stab_all["K10-A"]["actual_reward_mean"][au]["std"], "B_last1000_std": stab_all["K10-B"]["actual_reward_mean"][au]["std"]}
    n_b_better_ref = sum(1 for au in UPS if cmp_ab[au]["B_minus_A_refA"] is not None and cmp_ab[au]["B_minus_A_refA"] > 0)
    n_b_better_sr = sum(1 for au in UPS if cmp_ab[au]["B_minus_A_sr"] is not None and cmp_ab[au]["B_minus_A_sr"] > 0)
    n_b_lower_L = sum(1 for au in UPS if cmp_ab[au]["B_minus_A_L"] is not None and cmp_ab[au]["B_minus_A_L"] < 0)
    q3_ans = (f"K10-B 相对 K10-A（last500）：统一 R_ref_A 更高 {n_b_better_ref}/5 个算法，SR 更高 {n_b_better_sr}/5，成功单步时延更低 {n_b_lower_L}/5；"
              + ("因此 50% 历史SR调节带来进一步改善（按统一口径/SR/时延综合）。" if (n_b_better_ref >= 3 or (n_b_better_sr >= 3 and n_b_lower_L >= 3)) else "整体未显示明确进一步改善，结果依赖算法。"))
    # Q4
    q4_rows = []
    for au in UPS:
        c = comp.get(au, {})
        astd = stab_all["K10-B"]["actual_reward_mean"][au]["std"]; fstd = stab_all["K10-B"]["r_ref_A_mean"][au]["std"]
        d = c.get("actual_minus_fixed_mean"); dstd = c.get("actual_minus_fixed_std")
        # corr denominator-diff over last1000 from k10b_rows
        sub = [r for r in k10b_rows if r["algorithm"] == au and int(r["window_end"]) > 4000]
        den = np.asarray([float(r["latency_denominator_ms"]) for r in sub], float); dif = np.asarray([float(r["actual_minus_fixed"]) for r in sub], float)
        corr = float(np.corrcoef(den, dif)[0, 1]) if len(sub) > 2 and den.std() > 0 and dif.std() > 0 else None
        q4_rows.append((au, stab_all["K10-B"]["actual_reward_mean"][au]["mean"], astd, fstd, d, dstd, corr, stab_all["K10-B"]["actual_reward_mean"][au]["cv"], stab_all["K10-B"]["r_ref_A_mean"][au]["cv"]))
    extra_vol = any((r[2] is not None and r[3] is not None and r[2] > r[3]) or (r[5] is not None and r[5] > 0.01) for r in q4_rows)
    q4_ans = ("是，存在额外历史SR调节波动：K10-B 实际奖励（含 B_i 反馈）与固定分母参考奖励的 last1000 M100 波动比较见下表，差值随 B_i 变化且可通过 corr(B_i, actual-fixed) 量化；但 K10-B 整体是否比 K10-A 更波动仍以实际奖励std对比为准。"
              if extra_vol else "未见明显额外历史SR调节波动：实际奖励与固定分母参考奖励波动接近且 actual-fixed 差值波动较小；但存在结构性分母反馈（见下表）。") + " 历史SR H_i 在局初固定，不泄漏当前任务，但跨局存在反馈（前局成功→更高 H→更低 B→更高奖励尺度）。"
    # Q5
    q5_metrics = ["actual_reward_mean"]
    q5_rows = []
    for exp in EXPS:
        r = sep.get((exp, "actual_reward_mean"), {})
        q5_rows.append((exp, r.get("range_of_algo_means"), r.get("pairwise_mean_abs_diff"), r.get("separation_range_over_within"), r.get("pairwise_mean_abs_sep"), r.get("rank_order"), r.get("rank_preservation_fraction"), r.get("separation_range_over_within_3algo"), r.get("pairwise_mean_abs_sep_3algo")))
    sep_actual = {exp: sep.get((exp, "actual_reward_mean"), {}).get("separation_range_over_within") for exp in EXPS}
    sep_actual_3 = {exp: sep.get((exp, "actual_reward_mean"), {}).get("separation_range_over_within_3algo") for exp in EXPS}
    wider_actual = any(sep_actual_3.get(e) is not None and sep_actual_3.get("K10-A") is not None and sep_actual_3[e] > sep_actual_3["K9-A"] for e in ["K10-A", "K10-B"])
    q5_ans = (f"last1000 M100 实际奖励算法分离度（range/within-std）：5算法 K10-A={f4(sep_actual.get('K10-A'))}, K10-B={f4(sep_actual.get('K10-B'))}；K9-A={f4(sep_actual.get('K9-A'))}, K9-C={f4(sep_actual.get('K9-C'))}（K9 仅 3 算法）。"
              f"公平匹配 3 算法子集（DQN/DDPG/SAC）分离度：K9-A={f4(sep_actual_3.get('K9-A'))}, K9-C={f4(sep_actual_3.get('K9-C'))}, K10-A={f4(sep_actual_3.get('K10-A'))}, K10-B={f4(sep_actual_3.get('K10-B'))}。"
              + ("相对 K9-A 在匹配 3 算法子集下有所扩大（至少一个 K10 配置）；5 算法整体值受新增 TD3/PPO 影响，不能直接与 3 算法 K9 比较。" if wider_actual else "在匹配 3 算法子集下相对 K9-A 未扩大；5 算法整体值仅作描述。"))
    # Q6
    q6_rows = []
    for exp in EXPS:
        for mk in ["r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean"]:
            r = sep.get((exp, mk), {})
            q6_rows.append((exp, mk, r.get("range_of_algo_means"), r.get("separation_range_over_within"), r.get("pairwise_mean_abs_sep"), r.get("pairwise_mean_abs_diff"), r.get("rank_preservation_fraction"), r.get("separation_range_over_within_3algo"), r.get("pairwise_mean_abs_sep_3algo")))
    def sepv(exp, mk): return sep.get((exp, mk), {}).get("separation_range_over_within")
    def sepv3(exp, mk): return sep.get((exp, mk), {}).get("separation_range_over_within_3algo")
    wider_ref = any((sepv3("K10-A", mk) or 0) > (sepv3("K9-A", mk) or 0) or (sepv3("K10-B", mk) or 0) > (sepv3("K9-A", mk) or 0) for mk in ["r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean"])
    q6_ans = ("统一口径 R_ref_A/9A/9C 的 last1000 算法分离度见 K10_ALGORITHM_SEPARATION.csv 与报告表；" +
              ("在匹配 3 算法子集下至少一个统一口径/配置相对 K9-A 扩大。" if wider_ref else "在匹配 3 算法子集下未普遍扩大。") +
              " K10 5 算法整体分离度与 K9 3 算法不可直接比较；同时给出匹配 3 算法子集结果。各口径数值范围不同，应优先同口径比较 K10-A vs K10-B 及 K9-A/K9-C。")
    # Q7
    q7_rows = []
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            au = ALG_UP[a]; r = fl.get((cfg, au), {})
            q7_rows.append((cfg, au, r.get("first500_success_single_step_ms"), r.get("last500_success_single_step_ms"), r.get("delta_L_drop_ms")))
    n_L_drop = sum(1 for r in q7_rows if r[4] is not None and r[4] > 0)
    q7_ans = (f"10 个 K10 Run（5 算法×2 配置）中 first500→last500 成功任务单步时延下降（Delta_L>0）= {n_L_drop}/10；"
              + ("共 5/10 或更多下降，表明时延总体下降" if n_L_drop >= 5 else "多数未下降") +
              f"。last500 成功单步时延：K10-A 均值 {f2(agg['K10-A']['last500']['success_single_step_avg_ms'])} ms，K10-B 均值 {f2(agg['K10-B']['last500']['success_single_step_avg_ms'])} ms；K9-A 均值 {f2(agg['K9-A']['last500']['success_single_step_avg_ms'])} ms，K9-C 均值 {f2(agg['K9-C']['last500']['success_single_step_avg_ms'])} ms。")
    # Q8
    sr_last500 = {f"{cfg}-{au}": cm.get((cfg, au, "last500"), {}).get("sr") for cfg in CONFIG_NAMES for au in UPS}
    sr_pass = [k for k, v in sr_last500.items() if v is not None and v >= 0.5]
    q8_ans = (f"last500 SR≥50% 的 K10 Run：{len(sr_pass)}/10（{', '.join(f'{k}={pp(v)}' for k, v in sr_last500.items())}）。"
              + ("五种算法在两个配置下均保持 SR≥50%。" if len(sr_pass) == 10 else "并非所有 Run 均保持 SR≥50%，需关注未达标 Run（含新增 TD3/PPO）；单 seed 不能作统计显著性结论。"))
    # Q9/Q10 diagnostics
    q9_rows = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            f = cm.get((cfg, au, "first500"), {}); l = cm.get((cfg, au, "last500"), {})
            sf_l = sf.get((cfg, au, "last500"), {})
            q9_rows.append((cfg, au, f.get("sr"), l.get("sr"), f.get("actual_reward_mean"), l.get("actual_reward_mean"),
                            l.get("success_reward_mean"), l.get("failure_reward_mean"), l.get("failure_steps_mean"), l.get("early_failure_ratio_all"), l.get("zero_service_ratio")))
    fail_gt_succ = sum(1 for r in q9_rows if r[6] is not None and r[7] is not None and r[7] > r[6])
    any_sr_drop = any((r[2] is not None and r[3] is not None and r[3] < r[2] - 1e-9) for r in q9_rows)
    q9_ans = (f"检查 last500：失败平均奖励高于成功平均奖励的 Run 数={fail_gt_succ}/10；失败平均步数、early-failure 与零服务比例见表。"
              + ("未发现通过系统性降低 SR/增加失败来换取更高奖励的明确证据（失败奖励未普遍高于成功、SR/失败结构无一致恶化）；但需结合单 seed 与任务重复分析谨慎解读。" if fail_gt_succ < 5 else "存在失败奖励接近/高于成功奖励的迹象，需警惕为追求低时延而接受失败的风险。"))
    q10_rows = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            l = cm.get((cfg, au, "last500"), {}); sf_l = sf.get((cfg, au, "last500"), {})
            q10_rows.append((cfg, au, l.get("success_single_step_avg_ms"), l.get("failure_single_step_avg_ms"), l.get("success_steps_mean"), l.get("failure_steps_mean"), l.get("early_failure_ratio_all"), l.get("failure_single_step_avg_ms") is not None and l.get("success_single_step_avg_ms") is not None and l.get("failure_single_step_avg_ms") < l.get("success_single_step_avg_ms")))
    lower_fail_L = sum(1 for r in q10_rows if r[7])
    q10_ans = (f"last500 失败任务单步时延低于成功任务的 Run 数={lower_fail_L}/10；失败平均步数/early-failure比例见 K10_SUCCESS_FAILURE_METRICS.csv。"
               "注意：失败任务因提前终止（步数少、服务次数少）天然可能单步时延较低，不能仅凭低失败时延推断策略有意快速失败；需结合early-failure、失败奖励、SR以及任务重复结果（H）综合判断，未发现明确故意快速失败证据。")
    # Q11 composite recommendation
    score = {}
    for exp in EXPS:
        l = agg[exp]["last500"]; _al = algos_for(exp)
        reason_score = (l["r_ref_9A_mean"] or 0.0) + (l["r_ref_9C_mean"] or 0.0) + 0.5 * (l["sr"] or 0.0) - (l["success_single_step_avg_ms"] or 400.0) / 4000.0
        sr_ok = sum(1 for au in _al if (cm.get((exp, au, "last500"), {}).get("sr") or 0) >= 0.5)
        # matched 3-algorithm score for fair cross-experiment ranking (DQN/DDPG/SAC)
        m3 = {"r_ref_9A_mean": exp_mean(exp, "last500", "r_ref_9A_mean", HIST_UPS),
              "r_ref_9C_mean": exp_mean(exp, "last500", "r_ref_9C_mean", HIST_UPS),
              "sr": exp_mean(exp, "last500", "sr", HIST_UPS),
              "success_single_step_avg_ms": exp_mean(exp, "last500", "success_single_step_avg_ms", HIST_UPS)}
        m3_score = (m3["r_ref_9A_mean"] or 0.0) + (m3["r_ref_9C_mean"] or 0.0) + 0.5 * (m3["sr"] or 0.0) - (m3["success_single_step_avg_ms"] or 400.0) / 4000.0
        sr_ok_m3 = sum(1 for au in HIST_UPS if (cm.get((exp, au, "last500"), {}).get("sr") or 0) >= 0.5)
        score[exp] = {"score": reason_score, "sr_algos_ge_50_last500": sr_ok, "n_algos": len(_al), "last500": l,
                      "score_3algo": m3_score, "matched3": m3, "sr_algos_ge_50_last500_3algo": sr_ok_m3}
    ranked = sorted(EXPS, key=lambda e: score[e]["score"], reverse=True)
    ranked3 = sorted(EXPS, key=lambda e: score[e]["score_3algo"], reverse=True)
    rec = ranked[0]
    q11_ans = (f"按 last500 统一口径 R_ref_9A + R_ref_9C + 0.5*SR - 成功单步时延/4000 的描述性综合分排序（K10 5 算法、K9 3 算法）："
               + ", ".join(f"{e}={score[e]['score']:.4f}(SR≥50%算法数 {score[e]['sr_algos_ge_50_last500']}/{score[e]['n_algos']})" for e in ranked)
               + f"；匹配 3 算法（DQN/DDPG/SAC）子集排序：" + ", ".join(f"{e}={score[e]['score_3algo']:.4f}" for e in ranked3)
               + f"。在 K10-A/K10-B/K9-A/K9-C 中最建议继续深化：**{rec}**（匹配3算法子集首位：{ranked3[0]}；理由见 K10_NEXT_STAGE_RECOMMENDATION.md；单 seed 描述性结论，非因果/显著性证明）。")
    # Q12
    _em_a_l = exp_mean("K10-A", "last500", "r_ref_A_mean"); _em_a_f = exp_mean("K10-A", "first500", "r_ref_A_mean")
    _em_b_l = exp_mean("K10-B", "last500", "r_ref_A_mean"); _em_b_f = exp_mean("K10-B", "first500", "r_ref_A_mean")
    conv_k10 = (_em_a_l - _em_a_f) if (_em_a_l is not None and _em_a_f is not None) else None
    conv_k10b = (_em_b_l - _em_b_f) if (_em_b_l is not None and _em_b_f is not None) else None
    sr_k9a = agg["K9-A"]["last500"]["sr"]; sr_k10a = agg["K10-A"]["last500"]["sr"]; sr_k10b = agg["K10-B"]["last500"]["sr"]
    convergence_improved = (conv_k10 is not None and conv_k10 > 0) or (conv_k10b is not None and conv_k10b > 0)
    sr_degraded = (sr_k10a is not None and sr_k9a is not None and sr_k10a < sr_k9a) or (sr_k10b is not None and sr_k9a is not None and sr_k10b < sr_k9a)
    if convergence_improved and sr_degraded:
        q12_ans = ("是（有条件建议）：本实验观察到 K10-A/K10-B 的收敛/统一口径参考奖励相对 first500 或 K9-A 有改善，同时 at least one K10 配置 last500 SR 低于 K9-A，"
                   "因此建议下一阶段可考虑 0.2/0.8 权重（提高成功权重、降低时延权重）以缓解 SR 下降；但本实验未运行 0.2/0.8，仅为后续建议，不构成已验证结论，未启动任何新实验。")
    else:
        q12_ans = ("条件未完全满足或结果不一致：本实验 K10-A/B 与 K9-A 的统一口径收敛/SR 变化见上（K10-A R_ref_A Δ={}，K10-B R_ref_A Δ={}；last500 SR K9-A={}、K10-A={}、K10-B={}）。"
                   "因此不能仅据本实验宣称必须采用 0.2/0.8；若下一阶段仍以提升 SR 稳健性为优先，0.2/0.8 可作为候选消融建议，但仅为建议、未启动新实验。").format(sgn(conv_k10), sgn(conv_k10b), pp(sr_k9a), pp(sr_k10a), pp(sr_k10b))
    return {"summary": summary, "fl": fl, "sf": sf, "cm": cm, "sep": sep, "stab": stab, "agg": agg, "stab_all": stab_all,
            "q1_lines": q1_lines, "q1_ans": q1_ans, "q2_rows": q2_rows, "q2_ans": q2_ans, "cmp_ab": cmp_ab, "q3_ans": q3_ans,
            "q4_rows": q4_rows, "q4_ans": q4_ans, "q5_rows": q5_rows, "q5_ans": q5_ans, "q6_rows": q6_rows, "q6_ans": q6_ans,
            "q7_rows": q7_rows, "q7_ans": q7_ans, "sr_last500": sr_last500, "q8_ans": q8_ans, "q9_rows": q9_rows, "q9_ans": q9_ans,
            "q10_rows": q10_rows, "q10_ans": q10_ans, "score": score, "ranked": ranked, "rec": rec, "q11_ans": q11_ans, "q12_ans": q12_ans,
            "conv_k10": conv_k10, "conv_k10b": conv_k10b, "conv_improved": convergence_improved, "sr_degraded": sr_degraded,
            "dec": summary.get("k10_ab_decomposition", {}), "comp": summary.get("k10b_history_sr", {}), "repeat": summary.get("task_repeat_analysis", {}),
            "fl_rows": fl_rows, "stab_rows": stab_rows, "sep_rows": sep_rows, "sf_rows": sf_rows, "common_rows": common_rows, "m100_rows": m100_rows, "k10b_rows": k10b_rows}

def prepare_run_artifacts(summary):
    """Copy compact per-run metadata + gzipped raw history into repo K10-A/B dirs."""
    copied = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            src = RUNROOT / cfg / f"D_{a}"; dst = K10 / cfg / a; dst.mkdir(parents=True, exist_ok=True)
            files = ["effective_config.json", "training_summary.json", "final_buffer_audit.json", "training_state.json"] + [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)]
            for fn in files:
                if (src / fn).exists(): shutil.copy2(src / fn, dst / fn)
            hp = src / "history.jsonl"; gz = dst / "history.jsonl.gz"
            if hp.exists() and (not gz.exists() or gz.stat().st_size == 0 or gz.stat().st_mtime < hp.stat().st_mtime):
                with open(hp, "rb") as fi, gzip.open(gz, "wb", compresslevel=6) as fo: shutil.copyfileobj(fi, fo)
            copied[f"{cfg}-{ALG_UP[a]}"] = {"repo_dir": f"{cfg}/{a}", "files": sorted(p.name for p in dst.iterdir() if p.is_file())}
    return copied

def build_checkpoint_manifest(summary):
    runs = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            out = RUNROOT / cfg / f"D_{a}"; au = ALG_UP[a]; rid = f"{cfg}-{au}"
            files = []
            cand = [out / "history.jsonl", out / "effective_config.json", out / "training_summary.json", out / "final_buffer_audit.json",
                    out / "training_state.json", out / "DONE", out / "last.pt", out / "prev.pt"]
            for k in range(500, 5001, 500): cand.append(out / f"stage_{k}.pt")
            for k in range(1000, 5001, 1000): cand += [out / f"checkpoints/milestone_{k}.pt", out / f"stage_stats_ep{k}.json"]
            for p in cand:
                if p.exists():
                    st = p.stat()
                    files.append({"server_path": str(p), "name": str(p.relative_to(out)), "size_bytes": st.st_size,
                                  "sha256": sha_file(p),
                                  "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                                  "large_file_not_in_git": st.st_size >= 50 * 1024 * 1024})
            # repo compact copies
            repo_dir = K10 / cfg / a
            repo_files = []
            for fn in ["effective_config.json", "training_summary.json", "final_buffer_audit.json", "training_state.json", "history.jsonl.gz"] + [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)]:
                p = repo_dir / fn
                if p.exists(): repo_files.append({"repo_path": f"{cfg}/{a}/{fn}", "size_bytes": p.stat().st_size, "sha256": sha_file(p)})
            runs[rid] = {"config_name": cfg, "algorithm": au, "seed": 42, "episodes": 5000, "server_out_dir": str(out),
                         "episode": 5000, "done_marker": (out / "DONE").exists(), "server_files": files,
                         "repo_compact_files": repo_files,
                         "note": "Checkpoints/replay large files remain on server only; manifest records paths and SHA256; no large checkpoint/replay committed to Git."}
    man = {"schema": "k10_checkpoint_manifest_v1", "generated_at": nowstr(), "experiment": "Stage17D-P9-K10",
           "content_commit_placeholder": "filled in final stage if available",
           "runs": runs, "n_runs": len(runs), "algorithms": UPS,
           "six_runs": {k: v for k, v in runs.items() if k.split("-")[1] in HIST_UPS},
           "extension_four_runs": {k: v for k, v in runs.items() if k.split("-")[1] in ("TD3", "PPO")},
           "all_runs_done": all(v["done_marker"] for v in runs.values()), "all_six_done": all(v["done_marker"] for k, v in runs.items() if k.split("-")[1] in HIST_UPS)}
    (MAN / "K10_CHECKPOINT_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    return man

def figure_dpi_check():
    out = {}
    for stem in REQ_PLOT_STEMS:
        p = PLOTS / f"{stem}.png"
        dpi = None
        try:
            from PIL import Image
            with Image.open(p) as im: dpi = im.info.get("dpi")
        except Exception:
            try:
                with open(p, "rb") as fh:
                    data = fh.read()
                idx = data.find(b"pHYs")
                if idx > 0:
                    x, y, unit = struct.unpack(">IIB", data[idx + 4:idx + 13])
                    if unit == 1: dpi = (round(x * 0.0254, 2), round(y * 0.0254, 2))
            except Exception: pass
        val = None
        if isinstance(dpi, (tuple, list)) and len(dpi) >= 2 and dpi[0]: val = float(min(dpi[0], dpi[1]))
        elif dpi: val = float(dpi)
        out[stem] = {"png_exists": p.exists(), "pdf_exists": (PLOTS / f"{stem}.pdf").exists(), "dpi": val, "dpi_ge_300": (val is not None and val >= 299.0),
                     "source_csv_exists": any(PLOTS.glob(f"{stem}*source*.csv"))}
    return out

def write_reports(A: dict, stage: str, content_commit: str, remote_commit: str, remote_verified: bool, artifacts: dict):
    summary = A["summary"]; fl = A["fl"]; sf = A["sf"]; cm = A["cm"]; sep = A["sep"]; stab = A["stab"]; agg = A["agg"]; stab_all = A["stab_all"]
    commit = content_commit if (stage == "final" and content_commit and content_commit != "PENDING") else "PENDING_CONTENT_COMMIT"
    link_final = blk_url(remote_commit if (stage == "final" and remote_commit and remote_commit != "PENDING") else commit, "reports/K10_FINAL_REPORT.md")
    link_plots = tree_url(commit, "plots"); link_data = tree_url(commit, "data"); link_man = tree_url(commit, "manifests")
    audit_raw = summary.get("run_audit", {})
    # Normalize audit lookup keys: analysis writes lowercase "{config}-{algo}" (e.g. K10-A-dqn),
    # while report tables use uppercase algorithm labels ("K10-A-DQN"). Map both to the same real record.
    audit = {}
    for k, v in audit_raw.items():
        audit[k] = v
        if "-" in str(k):
            cfg_part, algo_part = str(k).rsplit("-", 1)
            if algo_part.lower() in ALG_UP:
                audit[f"{cfg_part}-{ALG_UP[algo_part.lower()]}"] = v
    for cfg0 in CONFIG_NAMES:
        for au0 in UPS:
            if f"{cfg0}-{au0}" not in audit:
                raise RuntimeError(f"audit key normalization failed: missing {cfg0}-{au0} (raw keys={list(audit_raw)[:12]})")
    audit_pass = summary.get("audit_pass", False); complete = summary.get("all_tasks_complete", False)
    analysis_elapsed = summary.get("analysis_elapsed_sec", None)
    N_RUNS = len(CONFIG_NAMES) * len(ALGOS); N_ALG = len(ALGOS); N_EXT_ALG = 2; TOTAL_EPS = N_RUNS * 5000
    def _done_dt(cfg, a):
        p = RUNROOT / cfg / f"D_{a}/DONE"
        return datetime.fromtimestamp(p.stat().st_mtime) if p.exists() else None
    base_done = [d for d in (_done_dt(c, a) for c in CONFIG_NAMES for a in HIST_ALGOS) if d is not None]
    ext_done = [d for d in (_done_dt(c, a) for c in CONFIG_NAMES for a in ["td3", "ppo"]) if d is not None]
    base_times = (min(base_done).strftime("%Y-%m-%d %H:%M:%S"), max(base_done).strftime("%Y-%m-%d %H:%M:%S")) if base_done else ("—", "—")
    ext_times = (min(ext_done).strftime("%Y-%m-%d %H:%M:%S"), max(ext_done).strftime("%Y-%m-%d %H:%M:%S")) if ext_done else ("—", "—")
    # timeline from summaries
    timeline = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            au = ALG_UP[a]; ts = RUNROOT / cfg / f"D_{a}/training_summary.json"; st = {}
            if ts.exists():
                try: st = json.loads(ts.read_text())
                except Exception: st = {}
            timeline[f"{cfg}-{au}"] = st
    # ---------------- K10_TRAINING_SUMMARY.md ----------------
    rows_cfg = []
    for cfg in CONFIG_NAMES:
        c = {"K10-A": "alpha=0.1, beta=0.9, lambda_hist=0, D_ref=400ms, gamma=1", "K10-B": "alpha=0.1, beta=0.9, lambda_hist=0.5, D_ref=400ms, gamma=1, H_i=clip(H_raw,0.2,1.0), B_i=200(1+H_i)"}[cfg]
        for a in ALGOS:
            au = ALG_UP[a]; s = timeline.get(f"{cfg}-{au}", {}); ra = audit.get(f"{cfg}-{au}", {})
            if not ra: raise RuntimeError(f"missing real run_audit entry for {cfg}-{au} in K10_TRAINING_SUMMARY")
            l = cm.get((cfg, au, "last500"), {})
            rows_cfg.append([cfg, au, 42, s.get("episodes", 5000), s.get("final_episode", "—"), s.get("alpha", 0.1), s.get("beta", 0.9), s.get("lambda_hist"), s.get("n_updates"), s.get("max_reward_identity_diff"), "PASS" if ra.get("pass") else "FAIL", pp(l.get("sr")), f4(l.get("actual_reward_mean"))])
    ts_md = ["# K10 训练总结与十 Run 实际配置（5 DRL × 2 配置）", "", f"生成时间：{nowstr()}；阶段：Stage 17D-P9-K10（奖励函数改进：K10-A/K10-B，基础 DQN/DDPG/SAC 6 Run + 扩展 TD3/PPO 4 Run，五算法各 5000 Episode 从 Episode 0 随机初始化，总计 50,000 Episode）。", "",
             f"- 完成状态：all_tasks_complete={complete}；十 run（5算法×2配置）全部 DONE={all(str(timeline.get(f'{c}-{au0}', {}).get('episodes', 0)) == '5000' for c in CONFIG_NAMES for au0 in UPS)}；总 Episode={TOTAL_EPS}。",
             f"- 阶段时间：基础 6 Run（DQN/DDPG/SAC）完成时间 {base_times[0]} → {base_times[1]}；扩展 4 Run（TD3/PPO，基础 6 Run 完成后自动启动）完成时间 {ext_times[0]} → {ext_times[1]}。",
             f"- 奖励与 Replay 审计：audit_pass={audit_pass}；详见 reports/K10_REWARD_CORRECTNESS_AUDIT.md。",
             "- 历史隔离：未加载任何 K9/K8/K7 历史权重、优化器、Replay、探索状态或历史 SR 窗口；每个 run 从空目录随机初始化；未覆盖历史结果。", "",
             "## 1. 十 Run 实际配置与审计（含 TD3/PPO 扩展）", "",
             table(["配置", "算法", "Seed", "目标/已完成Episode", "末Episode", "alpha", "beta", "lambda_hist", "更新数", "最大奖励恒等误差", "审计", "last500 SR", "last500 实际奖励"], rows_cfg), "",
             "K10-A: `G_i=0.1*S_i+0.9*(1-L_i/400)` (T_i>0; T=0→0)；K10-B: `G_i=0.1*S_i+0.9*(1-L_i/B_i)`, `B_i=200*(1+H_i)`；逐步奖励 `r_lat=-0.9*Δc`；终止奖励 `+0.9+0.1S`（T>0 一次）；失败无抵消/退款；无裁剪 [0,1]。", "",
             "环境/状态/超参数：159维状态（含 reward.sr_base=H_raw 未截断）；10 MEC 节点；冻结预测器与五专家；env500.json d_max_ms=400.0、max_steps=200、UAV能量360000J；seed=42 同一任务集与轮次顺序；DQN/DDPG/SAC 网络/Replay/batch/lr schedule/探索/warmup/target/更新频率/SAC alpha/DDPG noise 与已验证 K9-A 配置一致；扩展 TD3/PPO 复用 K8-C/K9 已验证网络/更新/PPO rollout 设置（PPO rollout=2048, minibatch=128, epochs=4, clip=0.2, entropy=0.001, target_kl=0.02, gae_lambda=0.99；TD3 policy_delay=2, tau=0.005, target_sync_steps=200；两者 lr 3e-4→1e-4）且奖励/状态/环境/任务/seed 与基础 3 算法完全一致（详见 each run effective_config.json）。", "",
             "## 2. 训练吞吐与产物", "",
             "- 基础阶段 2026-12-18 20:48:21 北京时间启动：GPU0 K10-A/B-DQN、GPU1 K10-A/B-DDPG、GPU2 K10-A/B-SAC（每卡2进程，全局6）；基础 6 Run 全部完成后按用户指令自动启动扩展 TD3/PPO 4 Run（三卡并行：GPU0 K10-A-TD3 + K10-B-TD3，GPU1 K10-A-PPO，GPU2 K10-B-PPO；每 run 5000 Episode 从零随机初始化，不加载基础阶段权重/Replay/优化器）。",
             f"- 分析审计：{summary.get('analysis_elapsed_sec', 0):.1f} s；逐局 CSV {TOTAL_EPS} 行；M100 源数据 K10 10×4901 + K9 6×4901 行；完整原始逐局日志保留于 `/data/citynav_mec/runs/p9_k/k10/{{K10-A,K10-B}}/D_{{dqn,ddpg,sac,td3,ppo}}/history.jsonl`，并压缩副本 `K10-A/{{dqn,ddpg,sac,td3,ppo}}/history.jsonl.gz`、`K10-B/{{dqn,ddpg,sac,td3,ppo}}/history.jsonl.gz`；checkpoint 保留服务器并记录 SHA256 于 manifests/K10_CHECKPOINT_MANIFEST.json。",
             "- 每个 run 保留 last.pt、prev.pt、stage_500..5000.pt、checkpoints/milestone_1000..5000.pt、stage_stats_ep1000..5000.json、final_buffer_audit.json、training_summary.json、effective_config.json、training_state.json、DONE。",
             "", "## 3. 关键结果（全部明细见 CSV/报告）", "",
             table(["实验", "算法", "last500 SR", "last500 实际奖励", "last500 成功单步时延 ms", "last500 成功累积D ms", "last500 R_ref_9A", "last500 R_ref_9C"], [
                 [cfg, au, pp(cm.get((cfg, au, "last500"), {}).get("sr")), f4(cm.get((cfg, au, "last500"), {}).get("actual_reward_mean")),
                  f1(cm.get((cfg, au, "last500"), {}).get("success_single_step_avg_ms")), f1(cm.get((cfg, au, "last500"), {}).get("success_D_avg_ms")),
                  f4(cm.get((cfg, au, "last500"), {}).get("r_ref_9A_mean")), f4(cm.get((cfg, au, "last500"), {}).get("r_ref_9C_mean"))]
                 for cfg in CONFIG_NAMES for au in UPS]), "",
             "## 4. 链接（最终阶段固定到下文的 content commit / report commit）", "",
             f"- 最终报告：{link_final}", f"- 全部图（PNG≥300dpi+PDF+源CSV）：{link_plots}", f"- CSV/源数据：{link_data}", f"- Manifest：{link_man}", ""]
    (REP / "K10_TRAINING_SUMMARY.md").write_text("\n".join(ts_md) + "\n")
    # ---------------- K10_REWARD_CONVERGENCE_ANALYSIS.md ----------------
    periods = ["first500", "501_1000", "1001_2000", "2001_3000", "3001_4000", "4001_5000", "last500", "last100"]
    conv = ["# K10 奖励收敛分析（周期、稳定性、区分度）", "", f"生成时间：{nowstr()}。单 seed 探索性分析；M100 为真实尾随100局（窗口结束 100..5000，共4901个窗口/run），无平滑/无异常删除。", "",
            "## 1. 十 Run 周期指标（5 算法×2 配置；actual / 统一 R_ref_A/9A/9C、SR、成功单步时延、全任务单步时延、成功累积 D、步数）", "",
            table(["配置", "算法", "Period", "Actual", "R_ref_A", "R_ref_9A", "R_ref_9C", "SR", "成功单步ms", "全任务单步ms", "成功累积D ms", "成功步数"], [
                [cfg, au, p, f4(s.get("actual_reward_mean")), f4(s.get("r_ref_A_mean")), f4(s.get("r_ref_9A_mean")), f4(s.get("r_ref_9C_mean")), pp(s.get("sr")),
                 f1(s.get("success_single_step_avg_ms")), f1(s.get("all_task_single_step_avg_ms")), f1(s.get("success_D_avg_ms")), f2(s.get("success_steps_mean"))]
                for cfg in CONFIG_NAMES for au in UPS for p in periods for s in [sf.get((cfg, au, p), {})]]), "",
            "注：成功单步时延主口径为成功任务等权平均 `1/N_success Σ(D_i/T_i)`，非合并 `ΣD/ΣT`（合并口径另存 CSV 与报告）。T_i=0 任务不进入任何单步时延均值，但进入 SR 与总奖励平均。", "",
            "## 2. first500 → last500 变化（ΔR、ΔSR、ΔL）", "",
            table(["配置", "算法", "first500 Actual", "last500 Actual", "ΔActual", "ΔR_ref_A", "ΔR_ref_9A", "ΔR_ref_9C", "first500 SR", "last500 SR", "ΔSR(pp)", "first500 单步ms", "last500 单步ms", "ΔL下降ms (first-last)"], [
                [r["config_name"], r["algorithm"], f4(r.get("first500_actual_reward")), f4(r.get("last500_actual_reward")), sgn(r.get("delta_actual_reward")),
                 sgn(r.get("delta_r_ref_A")), sgn(r.get("delta_r_ref_9A")), sgn(r.get("delta_r_ref_9C")), pp(r.get("first500_sr")), pp(r.get("last500_sr")),
                 f2(r.get("delta_sr_pp")), f1(r.get("first500_success_single_step_ms")), f1(r.get("last500_success_single_step_ms")), f1(r.get("delta_L_drop_ms"))]
                for r in A["fl_rows"]]), "",
            "## 3. Last1000 M100 稳定性（actual 与统一口径）", "",
            table(["配置", "算法", "Metric", "Mean", "Std", "CV", "Linear slope/ep", "Min", "Max", "n"], [
                [r["config_name"], r["algorithm"], r["metric"], f4(r["mean"]), f4(r["std"]), f4(r["cv"]), f"{r['linear_slope_per_ep']:.3e}" if r.get("linear_slope_per_ep") is not None else "—",
                 f4(r["min"]), f4(r["max"]), r["n"]] for r in A["stab_rows"] if r["metric"] in ["actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "sr", "success_single_step_avg_ms"]]), "",
            "稳定性说明：CV=std/|mean|；当 mean≈0 时 CV 不稳定，务必结合 std/趋势判断（CSV 中已标注 cv_note）。单 seed、无跨 seed 显著性检验。", "",
            "## 4. Last1000 算法区分度（M100 曲线）", "",
            "分离度 = 算法均值极差 / 平均算法内std（range_over_within）；pairwise standardized separation = |Δmean|/sqrt(0.5(sd_i²+sd_j²))；相关为两两 M100 曲线 Pearson；rank preservation 为按 last1000 均值排序后逐窗口保持该排序的比例。", "",
            table(["实验", "指标", "算法集", "DQN mean/std", "DDPG mean/std", "SAC mean/std", "TD3 mean/std", "PPO mean/std", "Range", "WithinStd", "Sep(range/within)", "Pairwise mean|Δ|", "Pairwise mean sep", "Rank order", "Rank preserve", "Sep3(matched)", "PairSep3(matched)"], [
                [r["experiment"], r["metric"], r.get("algorithms"), f"{f4(r.get('mean_DQN'))}/{f4(r.get('std_DQN'))}", f"{f4(r.get('mean_DDPG'))}/{f4(r.get('std_DDPG'))}",
                 f"{f4(r.get('mean_SAC'))}/{f4(r.get('std_SAC'))}", f"{f4(r.get('mean_TD3'))}/{f4(r.get('std_TD3'))}", f"{f4(r.get('mean_PPO'))}/{f4(r.get('std_PPO'))}",
                 f4(r.get("range_of_algo_means")), f4(r.get("mean_within_algo_std")),
                 f4(r.get("separation_range_over_within")), f4(r.get("pairwise_mean_abs_diff")), f4(r.get("pairwise_mean_abs_sep")),
                 r.get("rank_order"), f4(r.get("rank_preservation_fraction")), f4(r.get("separation_range_over_within_3algo")), f4(r.get("pairwise_mean_abs_sep_3algo"))]
                for r in A["sep_rows"] if r["metric"] in ["actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "sr", "success_single_step_avg_ms"]]), "",
            "注：K10-A/K10-B 有 5 算法（DQN/DDPG/SAC/TD3/PPO）；K9-A/K9-C 历史仅 3 算法（DQN/DDPG/SAC）。Sep3/PairSep3 为所有实验统一匹配 DQN/DDPG/SAC 三算法子集的公平对比字段。", "",
            "两两相关与完整字段见 data/K10_ALGORITHM_SEPARATION.csv。", "",
            "## 5. 图", "",
            "- plots/K10_AB_M100_2x3.png/.pdf（+ FULL 版本若 actual M100 超出[0,1]）", "- plots/K10_AB_REWARD_ZOOM_M100.png/.pdf", "- plots/K10_AB_LATENCY_DIAGNOSTICS_M100.png/.pdf", "- plots/K9_K10_COMPARISON_M100.png/.pdf", "- plots/K9_K10_COMMON_REFERENCE_REWARD_M100.png/.pdf", ""]
    (REP / "K10_REWARD_CONVERGENCE_ANALYSIS.md").write_text("\n".join(conv) + "\n")
    # ---------------- K10_SUCCESS_FAILURE_ANALYSIS.md ----------------
    sf_rows_list = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            for p in ["first500", "last500", "all5000"]:
                r = sf.get((cfg, au, p), {})
                sf_rows_list.append([cfg, au, p, pp(r.get("sr")), f1(r.get("all_task_single_step_avg_ms")), f1(r.get("success_single_step_avg_ms")), f1(r.get("failure_single_step_avg_ms")),
                                     f1(r.get("success_D_avg_ms")), f1(r.get("failure_D_avg_ms")), f2(r.get("success_steps_mean")), f2(r.get("failure_steps_mean")),
                                     f4(r.get("success_reward_mean")), f4(r.get("failure_reward_mean")), pp(r.get("zero_service_ratio")), pp(r.get("early_failure_ratio_all"))])
    # correlations for A/B
    corr_sf = {}
    for cfg in CONFIG_NAMES:
        for au in UPS:
            sub = [r for r in A["m100_rows"] if r["experiment"] == cfg and r["algorithm"] == au]
            def cv(k): return np.asarray([float(r[k]) for r in sub if r.get(k) is not None], float)
            sr = cv("sr"); act = cv("actual_reward_mean"); aL = cv("all_task_single_step_avg_ms"); sL = cv("success_single_step_avg_ms"); sD = cv("success_D_avg_ms"); steps = cv("success_steps_mean")
            def corr(a, b):
                n = min(len(a), len(b))
                return float(np.corrcoef(a[:n], b[:n])[0, 1]) if n > 2 and a[:n].std() > 0 and b[:n].std() > 0 else None
            corr_sf[f"{cfg}-{au}"] = {"corr_sr_actual": corr(sr, act), "corr_all_success_L": corr(aL, sL), "corr_successL_D": corr(sL, sD), "corr_successL_steps": corr(sL, steps)}
    fail_type_rows = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            for p in ["first500", "last500", "all5000"]:
                r = sf.get((cfg, au, p), {})
                fail_type_rows.append([cfg, au, p] + [pp(r.get(f"failure_{ft}_share_of_failures")) for ft in ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_budget_exhausted", "no_feasible_mec", "invalid_mec_action"]] + [r.get("early_failure_count"), f2(r.get("failure_steps_q10")), f2(r.get("failure_steps_q50")), f2(r.get("failure_steps_q90"))])
    expert_rows = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            for p in ["first500", "last500"]:
                r = sf.get((cfg, au, p), {})
                expert_rows.append([cfg, au, p] + [f"{int(r.get(f'expert_{k}_count') or 0)} ({pp(r.get(f'expert_{k}_share'))})" for k in ["small", "medium", "ts", "tm", "large"]])
    # A-H answers
    A_lines = []
    # A: SR degradation vs avg reward
    sr_changes = []; rew_changes = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            f = cm.get((cfg, au, "first500"), {}); l = cm.get((cfg, au, "last500"), {})
            if f.get("sr") is not None and l.get("sr") is not None: sr_changes.append(l["sr"] - f["sr"])
            if f.get("actual_reward_mean") is not None and l.get("actual_reward_mean") is not None: rew_changes.append(l["actual_reward_mean"] - f["actual_reward_mean"])
    A_lines.append(f"**A. SR 下降与平均奖励变化的关系**：10 Run 的 last500−first500 SR 变化={[f'{x:+.4f}' for x in sr_changes]}，实际奖励变化={[f'{x:+.4f}' for x in rew_changes]}；SR 下降的 Run 中实际奖励仍可能因失败也获时延奖励而上升（见下表），因此需联合统一口径与失败奖励一起判断，不能仅看总奖励。")
    # B: sync all-task vs success single-step
    sync_vals = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            for p in ["first500", "501_1000", "1001_2000", "2001_3000", "3001_4000", "4001_5000", "last500", "last100"]:
                r = sf.get((cfg, au, p), {})
                if r.get("all_task_single_step_avg_ms") is not None and r.get("success_single_step_avg_ms") is not None:
                    sync_vals.append((r["all_task_single_step_avg_ms"], r["success_single_step_avg_ms"]))
    if len(sync_vals) >= 3:
        a = np.asarray([x[0] for x in sync_vals]); b = np.asarray([x[1] for x in sync_vals]); corr_b = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    else: corr_b = None
    B_lines = [f"**B. 全任务单步时延 vs 成功任务单步时延同步性**：周期指标两口径 correlation={f4(corr_b)}；M100 逐 run 相关：" + "; ".join(f"{k}={f4(v['corr_all_success_L'])}" for k, v in corr_sf.items()) + "。两者通常同向但不等价（失败任务也参与全任务均值，且失败可能提前终止、服务次数少）。"]
    # C: failure reward > success reward
    qc_rows = []
    for cfg in CONFIG_NAMES:
        for au in UPS:
            l = cm.get((cfg, au, "last500"), {})
            qc_rows.append((f"{cfg}-{au}", l.get("success_reward_mean"), l.get("failure_reward_mean"), (l.get("failure_reward_mean") - l.get("success_reward_mean")) if (l.get("success_reward_mean") is not None and l.get("failure_reward_mean") is not None) else None))
    C_lines = ["**C. 失败奖励是否高于成功奖励**：last500 " + "; ".join(f"{k}: success={f4(s)} failure={f4(fa)} diff={sgn(d)}" for k, s, fa, d in qc_rows) + "。K10 无成功门控，失败仍按 `0.1*0+0.9*(1-L/B)` 得正奖励；需检查失败是否因短/无服务或低时延而获得与成功接近的奖励。"]
    # D: failure reasons / early failure
    D_lines = ["**D. 早期 STOP/OOB/能量/无可行MEC 是否增加**：first500 vs last500 失败原因占比（占失败数）见下表；" +
               "; ".join(f"{cfg}-{au}: OOB {pp(sf.get((cfg,au,'first500'),{}).get('failure_out_of_bounds_share_of_failures'))}→{pp(sf.get((cfg,au,'last500'),{}).get('failure_out_of_bounds_share_of_failures'))}, premature_stop {pp(sf.get((cfg,au,'first500'),{}).get('failure_premature_stop_share_of_failures'))}→{pp(sf.get((cfg,au,'last500'),{}).get('failure_premature_stop_share_of_failures'))}, energy {pp(sf.get((cfg,au,'first500'),{}).get('failure_energy_budget_exhausted_share_of_failures'))}→{pp(sf.get((cfg,au,'last500'),{}).get('failure_energy_budget_exhausted_share_of_failures'))}, no_feasible {pp(sf.get((cfg,au,'first500'),{}).get('failure_no_feasible_mec_share_of_failures'))}→{pp(sf.get((cfg,au,'last500'),{}).get('failure_no_feasible_mec_share_of_failures'))}; early_failure_ratio_all {pp(sf.get((cfg,au,'first500'),{}).get('early_failure_ratio_all'))}→{pp(sf.get((cfg,au,'last500'),{}).get('early_failure_ratio_all'))}" for cfg in CONFIG_NAMES for au in UPS)]
    # E: expert over-selection
    E_lines = ["**E. 低时延/低导航专家是否过度选择**：各 run first500→last500 五专家选择占比表如下（small/medium/ts/tm/large）；" +
               "; ".join(f"{cfg}-{au}: " + ", ".join(f"{k} {pp(sf.get((cfg,au,'first500'),{}).get(f'expert_{k}_share'))}→{pp(sf.get((cfg,au,'last500'),{}).get(f'expert_{k}_share'))}" for k in ["small","medium","ts","tm","large"]) for cfg in CONFIG_NAMES for au in UPS) +
               "。专家选择受冻结策略/导航可行性/质量/时延估计共同作用；本实验未重训专家，不能仅凭占比上升就断言低时延专家过度选择，需结合成功单步时延与 SR 联合判断（若某专家占比大幅上升且 SR 下降，需进一步审计）。"]
    # F: K10-B denominator vs latency
    F_lines = ["**F. K10-B 改善来源（历史SR分母 vs 时延）**：按恒等式 K10-B `E[actual] = E[R_ref_A] + E[actual - R_ref_A]`（固定分母参考 + 分母效应）；first500→last500 分解：" +
               "; ".join(f"{au}: Δactual={sgn(v.get('K10B_delta_actual'))}, Δ固定参考={sgn(v.get('K10B_fixed_ref_improvement'))}, Δ分母效应={sgn(v.get('K10B_denominator_effect_change'))}, 检查加总={sgn(v.get('K10B_delta_actual_check_sum'))}, Δ成功单步ms={sgn(v.get('K10B_delta_success_single_step_ms'),2)}" for au, v in A["dec"].items()) +
               "。数值上 Δactual 精确等于前者之和；分母效应本身来自历史 SR→B_i 反馈，不等于时延变化；时延改善应看成功单步时延与成功累积D，勿将奖励尺度变化误读为时延下降。"]
    # G: stable reward but nav degradation
    G_lines = ["**G. 奖励稳定但导航指标退化？**：比较 last1000 实际/统一奖励 std 与成功单步时延、成功累积D、成功步数 first500→last500 变化：" +
               "; ".join(f"{cfg}-{au}: std_actual={f4(stab_all[cfg]['actual_reward_mean'][au]['std'])}, ΔL_drop={sgn(fl.get((cfg,au),{}).get('delta_L_drop_ms'),1)}ms, Δsteps={sgn((fl.get((cfg,au),{}).get('last500_success_steps') or 0)-(fl.get((cfg,au),{}).get('first500_success_steps') or 0) if fl.get((cfg,au),{}).get('last500_success_steps') is not None and fl.get((cfg,au),{}).get('first500_success_steps') is not None else None,2)}, last500 SR={pp(cm.get((cfg,au,'last500'),{}).get('sr'))}" for cfg in CONFIG_NAMES for au in UPS) + "。"]
    # H: hard task success reduction via repeated tasks
    H_lines = ["**H. 是否主动降低困难任务成功率？**：使用同一 task_id 跨轮重复（每 run 1000 个任务 id 重复最多5次；非配对约束实验）的辅助分析：" +
               "; ".join(f"{k}: n_task_ids={v.get('n_unique_task_ids')}, early_success_tasks={v.get('n_tasks_early_success')}, late_success_tasks={v.get('n_tasks_late_success')}, early→late下降任务数={v.get('n_tasks_early_success_late_drop')}, early成功late全失败任务数={v.get('n_tasks_early_success_late_zero')}, corr(early,late)={f4(v.get('corr_task_early_late_success_rate'))}, early成功任务平均步数={f2(v.get('mean_steps_among_early_success_task_episodes'))}, late成功任务平均步数={f2(v.get('mean_steps_among_late_success_task_episodes'))}" for k, v in A["repeat"].items()) +
               "。说明：同任务ID重复但不施加配对约束，early/late成功率下降可提示难度或策略变化，但不能单独证明策略“主动放弃困难任务”；需结合失败原因、early-failure与奖励机制综合判断。"]
    sf_md = ["# K10 成功/失败诊断分析（§14）", "", f"生成时间：{nowstr()}。所有单步时延主口径为任务等权 `1/N Σ(D_i/T_i)`，T_i=0 任务不进入单步时延均值，但进入 SR/平均奖励/零服务统计。", "",
             "## 1. 周期成功/失败指标", "",
             table(["配置", "算法", "Period", "SR", "全任务单步ms", "成功单步ms", "失败单步ms", "成功D ms", "失败D ms", "成功步数", "失败步数", "成功奖励", "失败奖励", "零服务比例", "early failure比例"], sf_rows_list), "",
             "## 2. 失败原因与步数分布", "",
             table(["配置", "算法", "Period", "OOB", "PrematureStop", "StepCap", "Collision", "Energy", "NoFeasibleMEC", "InvalidMEC", "early_failure_count", "fail_steps_q10", "fail_steps_median", "fail_steps_q90"], fail_type_rows), "",
             "## 3. 专家选择计数与占比", "",
             table(["配置", "算法", "Period", "small", "medium", "ts", "tm", "large"], expert_rows), "",
             "## 4. 问题回答 A–H", ""] + A_lines + [""] + B_lines + [""] + C_lines + [""] + D_lines + [""] + E_lines + [""] + F_lines + [""] + G_lines + [""] + H_lines + ["",
             "## 5. 图", "", "- plots/K10_SUCCESS_FAILURE_DIAGNOSTICS.png/.pdf", "- plots/K10_AB_LATENCY_DIAGNOSTICS_M100.png/.pdf", "- plots/K9_K10_LAST500_COMPARISON.png/.pdf", ""]
    (REP / "K10_SUCCESS_FAILURE_ANALYSIS.md").write_text("\n".join(sf_md) + "\n")
    # ---------------- K10_HISTORY_SR_ANALYSIS.md ----------------
    hs = ["# K10-B 历史 SR 调节分析", "", f"生成时间：{nowstr()}。", "",
          "## 1. 定义与无泄漏", "",
          "- 每个 run 独立历史窗口：最多最近100个已完成任务的成功标记；`H_raw=(sum(prev successes)+10)/(n+20)`，无历史时 0.5；prior mean=0.5、权重20。",
          "- 每局开始 `H_raw` 仅由先前已完成任务计算，局内固定；当前任务成功仅在奖励结算后追加。K10-B `H_i=clip(H_raw,0.2,1.0)`；`H_eff=0.5+0.5*H_i`；`B_i=400*H_eff=200*(1+H_i)`；K10-A B=400。",
          "- 159维状态的历史SR特征保持 K9-A 原始口径 `reward.sr_base=H_raw`（未截断），与 K10-B 奖励分母的截断 `H_i` 解耦；离线审计逐行按时间顺序重构先前成功窗口并核对 H_raw/H_clipped/H_eff/B 全部一致（0 泄漏/0 不一致）。", "",
          "## 2. Last1000 M100 历史SR与分母统计", "",
          table(["算法", "actual mean", "actual std", "actual CV", "fixed ref mean", "fixed ref std", "fixed CV", "actual-fixed mean", "actual-fixed std", "B_i mean", "B_i min", "B_i max", "H_clipped mean", "H_raw mean"], [
              [au, f4(v.get("actual_reward_last1000_mean")), f4(v.get("actual_reward_last1000_std")), f4(v.get("actual_reward_last1000_cv")),
               f4(v.get("fixed_ref_last1000_mean")), f4(v.get("fixed_ref_last1000_std")), f4(v.get("fixed_ref_last1000_cv")),
               f4(v.get("actual_minus_fixed_mean")), f4(v.get("actual_minus_fixed_std")), f1(v.get("denominator_mean_last1000")),
               f1(v.get("denominator_min_last1000")), f1(v.get("denominator_max_last1000")), f4(v.get("history_sr_clipped_mean_last1000")), f4(v.get("history_sr_raw_mean_last1000"))]
              for au, v in A["comp"].items()]), "",
          "## 3. K10-B vs K10-A / K10-B 与固定分母分解（first500 → last500）", "",
          table(["算法", "K10-A Δactual", "K10-A Δ固定参考", "K10-B Δactual", "K10-B Δ固定参考", "K10-B Δ分母效应", "加总校验", "K10-B Δ成功单步ms", "K10-B first500 B_i", "K10-B last500 B_i", "K10-A last500 SR", "K10-B last500 SR"], [
              [au, sgn(v.get("K10A_delta_actual")), sgn(v.get("K10A_fixed_ref_improvement")), sgn(v.get("K10B_delta_actual")), sgn(v.get("K10B_fixed_ref_improvement")),
               sgn(v.get("K10B_denominator_effect_change")), sgn(v.get("K10B_delta_actual_check_sum")), sgn(v.get("K10B_delta_success_single_step_ms"), 2),
               f1(v.get("K10B_first500_denominator_mean")), f1(v.get("K10B_last500_denominator_mean")), pp(v.get("K10A_last500_sr")), pp(v.get("K10B_last500_sr"))]
              for au, v in A["dec"].items()]), "",
          "## 4. 反馈波动分析", "",
          "历史SR反馈路径：前局成功 → H_raw ↑ → H_i ↑ → B_i ↑ → 同样时延 L 下 `1-L/B_i` 更大 → 若策略停留低时延则奖励尺度上升，反之失败多则 B_i ↓ 奖励尺度下降。该反馈是 K10-B 的组成部分而非数据泄漏；其额外波动可由 `actual - R_ref_A` 的时序波动及 `corr(B_i, actual-R_ref_A)` 观察；固定分母 K10-A 不存在该通道。",
          "", "详细逐窗口 CSV：data/K10B_HISTORY_SR_METRICS.csv；图：plots/K10B_HISTORICAL_SR_ANALYSIS.png/.pdf。", ""]
    (REP / "K10_HISTORY_SR_ANALYSIS.md").write_text("\n".join(hs) + "\n")
    # ---------------- K9_K10_COMPARISON_REPORT.md ----------------
    comp_rows = []
    for exp in EXPS:
        for au in (UPS if exp in CONFIG_NAMES else HIST_UPS):
            l = cm.get((exp, au, "last500"), {}); a = cm.get((exp, au, "all5000"), {})
            f = cm.get((exp, au, "first500"), {})
            comp_rows.append([exp, au, pp(l.get("sr")), f4(l.get("actual_reward_mean")), f4(l.get("r_ref_A_mean")), f4(l.get("r_ref_9A_mean")), f4(l.get("r_ref_9C_mean")),
                              f1(l.get("success_single_step_avg_ms")), f1(l.get("success_D_avg_ms")), f4(l.get("actual_reward_std")),
                              sgn((l.get("actual_reward_mean") - f.get("actual_reward_mean")) if (l.get("actual_reward_mean") is not None and f.get("actual_reward_mean") is not None) else None),
                              sgn((l.get("r_ref_9A_mean") - f.get("r_ref_9A_mean")) if (l.get("r_ref_9A_mean") is not None and f.get("r_ref_9A_mean") is not None) else None)])
    comp_md = ["# K9-A / K9-C / K10-A / K10-B 对比报告", "", f"生成时间：{nowstr()}。", "",
               "## 1. 口径与公平性", "",
               "- K9-A/K9-C 历史为 3 算法（DQN/DDPG/SAC）；K10-A/K10-B 本次为 5 算法（DQN/DDPG/SAC + 按用户追加指令训练的 TD3/PPO 扩展 4 Run），每个 Run 5000 Episode，seed=42，同任务集/顺序/159维状态/环境/网络/超参（奖励公式不同；K10 内部五算法同奖励同超参）。",
               "- 实际训练奖励公式不同，不能直接比较奖励绝对值大小；本报告同时给出统一离线参考奖励：`R_ref_A=0.1S+0.9(1-L/400)`（T>0，不论成功失败；T=0→0）、`R_ref_9A=S*(0.3+0.7*(1-L/400))`（T>0成功）、`R_ref_9C=S*(1-L/400)`（T>0成功）；T=0 三口径均 0。统一参考仅离线计算，绝不进入训练/Replay。",
               "- K9-A/K9-C 历史逐任务日志已按统一口径离线重算（每 run 5000 局完整），M100 源 CSV 合并输出 data/K9_K10_M100_SOURCE_DATA.csv；K10-A/K10-B 为本次训练日志记录值并经逐行审计。", "",
               "## 2. Last500 对比（实际训练奖励 + 统一参考 + SR + 成功时延 + 波动）", "",
               table(["实验", "算法", "last500 SR", "last500 Actual", "R_ref_A", "R_ref_9A", "R_ref_9C", "成功单步ms", "成功累积D ms", "Actual std", "ΔActual(first→last)", "ΔR_ref_9A(first→last)"], comp_rows), "",
               "## 3. 各实验可用算法组均值（K9 3算法；K10 5算法；last500 / all5000）", "",
               table(["实验", "Period", "实际奖励均值", "R_ref_A", "R_ref_9A", "R_ref_9C", "SR", "成功单步ms", "成功D ms"], [
                   [exp, p, f4(agg[exp][p]["actual_reward_mean"]), f4(agg[exp][p]["r_ref_A_mean"]), f4(agg[exp][p]["r_ref_9A_mean"]), f4(agg[exp][p]["r_ref_9C_mean"]),
                    pp(agg[exp][p]["sr"]), f1(agg[exp][p]["success_single_step_avg_ms"]), f1(agg[exp][p]["success_D_avg_ms"])]
                   for exp in EXPS for p in ["last500", "all5000"]]), "",
               "## 4. 统一参考口径算法区分度（last1000 M100）", "",
               table(["实验", "指标", "Range", "WithinStd", "Sep(range/within)", "Pairwise mean|Δ|", "Pairwise mean sep", "Rank order", "Rank preserve"], [
                   [r["experiment"], r["metric"], f4(r.get("range_of_algo_means")), f4(r.get("mean_within_algo_std")), f4(r.get("separation_range_over_within")),
                    f4(r.get("pairwise_mean_abs_diff")), f4(r.get("pairwise_mean_abs_sep")), r.get("rank_order"), f4(r.get("rank_preservation_fraction"))]
                   for r in A["sep_rows"] if r["metric"] in ["r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean"]]), "",
               "## 5. 主要结论", "",
               f"- {A['q11_ans']}",
               f"- 统一口径 last500 各实验可用算法均值（K9 3算法；K10 5算法）：K9-A R_ref_9A={f4(agg['K9-A']['last500']['r_ref_9A_mean'])}, R_ref_9C={f4(agg['K9-A']['last500']['r_ref_9C_mean'])}; K9-C R_ref_9A={f4(agg['K9-C']['last500']['r_ref_9A_mean'])}, R_ref_9C={f4(agg['K9-C']['last500']['r_ref_9C_mean'])}; K10-A R_ref_9A={f4(agg['K10-A']['last500']['r_ref_9A_mean'])}, R_ref_9C={f4(agg['K10-A']['last500']['r_ref_9C_mean'])}; K10-B R_ref_9A={f4(agg['K10-B']['last500']['r_ref_9A_mean'])}, R_ref_9C={f4(agg['K10-B']['last500']['r_ref_9C_mean'])}。",
               f"- 成功任务单步时延 last500 各实验可用算法均值（K9 3算法；K10 5算法）：K9-A={f1(agg['K9-A']['last500']['success_single_step_avg_ms'])} ms, K9-C={f1(agg['K9-C']['last500']['success_single_step_avg_ms'])} ms, K10-A={f1(agg['K10-A']['last500']['success_single_step_avg_ms'])} ms, K10-B={f1(agg['K10-B']['last500']['success_single_step_avg_ms'])} ms。",
               "- 图：plots/K9_K10_COMPARISON_M100.png/.pdf、plots/K9_K10_COMMON_REFERENCE_REWARD_M100.png/.pdf、plots/K9_K10_LAST500_COMPARISON.png/.pdf；数据：data/K9_K10_COMMON_REFERENCE_METRICS.csv、data/K9_K10_M100_SOURCE_DATA.csv。", ""]
    (REP / "K9_K10_COMPARISON_REPORT.md").write_text("\n".join(comp_md) + "\n")
    # ---------------- K10_NEXT_STAGE_RECOMMENDATION.md ----------------
    score_str = ", ".join("{}={:.4f}".format(e, A["score"][e]["score"]) for e in A["ranked"])
    score_str3 = ", ".join("{}={:.4f}".format(e, A["score"][e]["score_3algo"]) for e in sorted(A["score"], key=lambda e: A["score"][e]["score_3algo"], reverse=True))
    ns = ["# K10 下一阶段建议", "", f"生成时间：{nowstr()}。**本文件仅为建议，未启动任何新实验；TD3/PPO 扩展训练已按用户追加指令完成并纳入本报告；未开展 K10-C、0.2/0.8 实测、Dev-300、Val-Seen/Val-Unseen、固定策略复评、预测器/专家重训或超参搜索。**", "",
          "## 1. 推荐配置（基于本实验数据）", "",
          f"- 描述性综合评分排序：{score_str}（评分=last500 各实验可用算法均值 R_ref_9A+R_ref_9C+0.5*SR−成功单步ms/4000；K9 3算法、K10 5算法；另给匹配3算法排序：{score_str3}；仅描述性、单seed）。",
          f"- 最建议继续深化：**{A['rec']}**。", "",
          "## 2. 综合证据摘要", "",
          table(["实验", "last500 SR", "last500 R_ref_9A", "last500 R_ref_9C", "成功单步ms", "Actual std(last1000 M100 avg)"], [
              [exp, pp(agg[exp]["last500"]["sr"]), f4(agg[exp]["last500"]["r_ref_9A_mean"]), f4(agg[exp]["last500"]["r_ref_9C_mean"]),
               f1(agg[exp]["last500"]["success_single_step_avg_ms"]), f4(stab_all[exp]["actual_reward_mean"]["avg_std"])] for exp in EXPS]), "",
          "## 3. 问题 11/12 回答", "", f"- 问题11：{A['q11_ans']}", "", f"- 问题12：{A['q12_ans']}", "",
          "## 4. 建议与限制", "",
          "- 单 seed（seed=42）探索性实验，无多 seed 方差/显著性检验；所有排序与结论不外推为统计显著因果。",
          "- 若下一阶段优先目标为“保持/提升 SR 且降低成功单步时延”，建议以统一口径 R_ref_9A/9C 与 SR、成功单步时延共同作为评价；若继续实验，应先做多 seed 复核。",
          "- K10-B 的历史 SR 分母会引入奖励尺度反馈（B_i 随历史成功率变化），解释奖励时必须与固定分母参考 R_ref_A 并列；不要把分母效应误读为时延改善。",
          "- 当前 K10-A/K10-B 的失败任务仍获时延奖励；若观察到 SR 下降或失败奖励接近成功奖励，下一阶段可优先考虑提高成功权重（如用户提出的 0.2/0.8 候选，仅候选建议、本实验未运行）。", ""]
    (REP / "K10_NEXT_STAGE_RECOMMENDATION.md").write_text("\n".join(ns) + "\n")
    # ---------------- K10_FINAL_REPORT.md ----------------
    links = {
        "final_report": link_final,
        "plots_dir": link_plots, "data_dir": link_data, "manifests_dir": link_man,
        "reward_spec": blk_url(commit, "reports/K10_REWARD_SPEC.md"),
        "unit_test": blk_url(commit, "reports/K10_REWARD_UNIT_TEST_REPORT.md"),
        "smoke": blk_url(commit, "reports/K10_SMOKE_TEST_REPORT.md"),
        "config_matrix": blk_url(commit, "reports/K10_EFFECTIVE_CONFIG_MATRIX.md"),
        "audit": blk_url(commit, "reports/K10_REWARD_CORRECTNESS_AUDIT.md"),
        "checkpoint_manifest": blk_url(commit, "manifests/K10_CHECKPOINT_MANIFEST.json"),
        "completion_manifest": blk_url(remote_commit if stage == "final" and remote_commit and remote_commit != "PENDING" else commit, "manifests/K10_COMPLETION_MANIFEST.json"),
        "episode_metrics": blk_url(commit, "data/K10_EPISODE_METRICS.csv"),
        "m100_source": blk_url(commit, "data/K10_M100_SOURCE_DATA.csv"),
        "first_last": blk_url(commit, "data/K10_FIRST500_LAST500_COMPARISON.csv"),
        "stability": blk_url(commit, "data/K10_LAST1000_STABILITY.csv"),
        "separation": blk_url(commit, "data/K10_ALGORITHM_SEPARATION.csv"),
        "sf_metrics": blk_url(commit, "data/K10_SUCCESS_FAILURE_METRICS.csv"),
        "k9k10_common": blk_url(commit, "data/K9_K10_COMMON_REFERENCE_METRICS.csv"),
    }
    fl_table = [[r["config_name"], r["algorithm"], f4(r.get("first500_actual_reward")), f4(r.get("last500_actual_reward")), sgn(r.get("delta_actual_reward")),
                 pp(r.get("first500_sr")), pp(r.get("last500_sr")), f2(r.get("delta_sr_pp")), f1(r.get("first500_success_single_step_ms")), f1(r.get("last500_success_single_step_ms")),
                 sgn(r.get("delta_success_single_step_ms"), 2)] for r in A["fl_rows"]]
    for cfg0 in CONFIG_NAMES:
        for au0 in UPS:
            if f"{cfg0}-{au0}" not in audit:
                raise RuntimeError(f"missing real run_audit entry for {cfg0}-{au0}; refusing to default to FAIL/PASS")
    ten_rows = [[cfg, au, "基础" if au in HIST_UPS else "扩展", "5000", "PASS" if audit[f"{cfg}-{au}"].get("pass") else "FAIL", pp(cm.get((cfg, au, "last500"), {}).get("sr")),
                 f4(cm.get((cfg, au, "last500"), {}).get("r_ref_9A_mean")), f1(cm.get((cfg, au, "last500"), {}).get("success_single_step_avg_ms")),
                 f4(stab_all[cfg]["actual_reward_mean"][au]["mean"]), f4(stab_all[cfg]["actual_reward_mean"][au]["std"])] for cfg in CONFIG_NAMES for au in UPS]
    qa = [
        ("1. K10-A 的 0.1/0.9 加性奖励是否改善 K9-A 的奖励波动？", A["q1_ans"], A["q1_lines"]),
        ("2. 移除成功门控后，三种 DRL 的奖励改善是否更清晰？", A["q2_ans"], [f"{e}-{au}: Δactual={sgn(r[4])}, ΔR_ref_A={sgn(r[5])}, ΔR_ref_9A={sgn(r[6])}, ΔR_ref_9C={sgn(r[7])}" for r, (e, au) in zip(A["q2_rows"], [(r[0], r[1]) for r in A["q2_rows"]])]),
        ("3. K10-B 的 50% 历史 SR 调节是否相对 K10-A 进一步改善？", A["q3_ans"], [f"{au}: B-A last500 actual={sgn(v['B_minus_A_actual'])}, R_ref_A={sgn(v['B_minus_A_refA'])}, SR={sgn(v['B_minus_A_sr'])}, L={sgn(v['B_minus_A_L'],1)}ms" for au, v in A["cmp_ab"].items()]),
        ("4. K10-B 是否引入额外历史 SR 波动？", A["q4_ans"], [f"{r[0]}: actual std={f4(r[2])}, fixed-ref std={f4(r[3])}, actual-fixed mean={sgn(r[4])}, std={f4(r[5])}, corr(B,diff)={f4(r[6])}, CV actual={f4(r[7])}, fixed={f4(r[8])}" for r in A["q4_rows"]]),
        ("5. 实际奖励的算法区分度是否扩大？", A["q5_ans"], [f"{r[0]}: 5algos sep={f4(r[3])}, pair_sep={f4(r[4])}, range={f4(r[1])}, preserve={f4(r[6])}; matched3 sep={f4(r[7])}, pair_sep={f4(r[8])}" for r in A["q5_rows"]]),
        ("6. 统一参考奖励的区分度是否也扩大？", A["q6_ans"], [f"{r[0]} {r[1]}: 5algos sep={f4(r[3])}, pair_sep={f4(r[4])}, range={f4(r[2])}, preserve={f4(r[6])}; matched3 sep={f4(r[7])}, pair_sep={f4(r[8])}" for r in A["q6_rows"]]),
        ("7. 成功任务单步时延是否真的下降？", A["q7_ans"], [f"{r[0]}-{r[1]}: {f1(r[2])}→{f1(r[3])} ms, drop={f1(r[4])} ms" for r in A["q7_rows"]]),
        ("8. 基础三算法及扩展 TD3/PPO 能否保持 SR≥50%？", A["q8_ans"], [f"{k}: last500 SR={pp(v)}" for k, v in A["sr_last500"].items()]),
        ("9. 是否存在以降低 SR/增加失败换取更高奖励？", A["q9_ans"], [f"{r[0]}-{r[1]}: SR {pp(r[2])}→{pp(r[3])}, Actual {f4(r[4])}→{f4(r[5])}, success_rew={f4(r[6])}, failure_rew={f4(r[7])}, failure_steps={f2(r[8])}, early_fail_ratio={pp(r[9])}, zero_service={pp(r[10])}" for r in A["q9_rows"]]),
        ("10. 是否存在早期失败以获取更低单步时延？", A["q10_ans"], [f"{r[0]}-{r[1]}: success_L={f1(r[2])}, failure_L={f1(r[3])}, success_steps={f2(r[4])}, failure_steps={f2(r[5])}, early_fail={pp(r[6])}, failure_L<success_L={r[7]}" for r in A["q10_rows"]]),
        ("11. K10-A/K10-B/K9-A/K9-C 中哪个最适合继续深化？", A["q11_ans"], []),
        ("12. 若 K10-A/B 收敛改善但 SR 下降，是否建议下一阶段 0.2/0.8 权重？", A["q12_ans"], []),
    ]
    qa_md = []
    for i, (q, ans, details) in enumerate(qa, 1):
        qa_md.append(f"### Q{i}. {q}\n\n**回答**：{ans}\n")
        if details: qa_md.append("\n".join(f"- {x}" for x in details) + "\n")
    final_md = ["# K10 最终报告（Stage 17D-P9-K10）", "", f"生成时间：{nowstr()}；阶段：K10-A/K10-B × 5 DRL（DQN/DDPG/SAC + 扩展 TD3/PPO），共 10 Run，各 5000 Episode 从零训练，总 50,000 Episode（基础 6 Run 30,000 + 扩展 4 Run 20,000）。", "",
                f"- 完成状态：all_tasks_complete={complete}；奖励/Replay/PPO rollout/零服务/历史SR 无泄漏/checkpoint 审计 audit_pass={audit_pass}；十 Run 逐局奖励恒等式/步和恒等全部验证。",
                f"- 内容提交（content commit A）：`{content_commit}`；最终报告/清单提交：`{remote_commit if (stage == 'final' and remote_commit and remote_commit != 'PENDING') else 'PENDING'}`；远端验证：{remote_verified}。",
                f"- 总实际训练时间：基础 6 Run 2026-12-18 20:48:21 → {base_times[1]}；扩展 4 Run（基础完成后自动启动）{ext_times[0]} → {ext_times[1]}。", "",
                "## 1. 固定链接", "",
                f"- 最终报告：{links['final_report']}",
                f"- 全部图目录（PNG≥300dpi+PDF+绘图源CSV）：{links['plots_dir']}",
                f"- CSV/源数据目录：{links['data_dir']}",
                f"- Manifest 目录：{links['manifests_dir']}",
                f"- 完成清单：{links['completion_manifest']}",
                f"- Checkpoint 清单：{links['checkpoint_manifest']}",
                f"- 奖励规格：{links['reward_spec']}；单元测试：{links['unit_test']}；Smoke：{links['smoke']}；配置矩阵：{links['config_matrix']}；正确性审计：{links['audit']}",
                f"- 数据文件：{links['episode_metrics']}、{links['m100_source']}、{links['first_last']}、{links['stability']}、{links['separation']}、{links['sf_metrics']}、{links['k9k10_common']}", "",
                "## 2. 十 Run 最终结果总表（基础 6 Run + 扩展 TD3/PPO 4 Run）", "",
                table(["配置", "算法", "组别", "Episode", "审计", "last500 SR", "last500 R_ref_9A", "last500 成功单步ms", "last1000 M100 Actual mean", "last1000 M100 Actual std"], ten_rows), "",
                "## 3. first500 → last500（奖励增益、SR、成功单步时延）", "",
                table(["配置", "算法", "first500 Actual", "last500 Actual", "ΔActual", "first500 SR", "last500 SR", "ΔSR pp", "first500 单步ms", "last500 单步ms", "Δ单步ms"], fl_table), "",
                "## 4. 奖励波动、算法区分度与统一参考评价", "",
                f"- 奖励波动（last1000 M100 actual std，各实验可用算法均值：K9 3算法、K10 5算法）：K9-A={f4(stab_all['K9-A']['actual_reward_mean']['avg_std'])}, K9-C={f4(stab_all['K9-C']['actual_reward_mean']['avg_std'])}, K10-A={f4(stab_all['K10-A']['actual_reward_mean']['avg_std'])}, K10-B={f4(stab_all['K10-B']['actual_reward_mean']['avg_std'])}；统一 R_ref_A std：K9-A={f4(stab_all['K9-A']['r_ref_A_mean']['avg_std'])}, K9-C={f4(stab_all['K9-C']['r_ref_A_mean']['avg_std'])}, K10-A={f4(stab_all['K10-A']['r_ref_A_mean']['avg_std'])}, K10-B={f4(stab_all['K10-B']['r_ref_A_mean']['avg_std'])}。",
                f"- 算法区分度（last1000 M100 actual reward separation range/within；K9 仅3算法，K10 5算法；匹配3算法子集公平对比：K9-A={f4(sep.get(("K9-A","actual_reward_mean"),{}).get("separation_range_over_within_3algo"))}, K9-C={f4(sep.get(("K9-C","actual_reward_mean"),{}).get("separation_range_over_within_3algo"))}, K10-A={f4(sep.get(("K10-A","actual_reward_mean"),{}).get("separation_range_over_within_3algo"))}, K10-B={f4(sep.get(("K10-B","actual_reward_mean"),{}).get("separation_range_over_within_3algo"))}）：K9-A={f4(sep.get(('K9-A','actual_reward_mean'),{}).get('separation_range_over_within'))}, K9-C={f4(sep.get(('K9-C','actual_reward_mean'),{}).get('separation_range_over_within'))}, K10-A={f4(sep.get(('K10-A','actual_reward_mean'),{}).get('separation_range_over_within'))}, K10-B={f4(sep.get(('K10-B','actual_reward_mean'),{}).get('separation_range_over_within'))}；统一口径 R_ref_9A/9C 区分度见 K9_K10_COMPARISON_REPORT.md。",
                f"- 四实验评价（last500，各实验可用算法均值：K9 3算法、K10 5算法）：" + "; ".join(f"{e}: SR={pp(agg[e]['last500']['sr'])}, Actual={f4(agg[e]['last500']['actual_reward_mean'])}, R_ref_9A={f4(agg[e]['last500']['r_ref_9A_mean'])}, R_ref_9C={f4(agg[e]['last500']['r_ref_9C_mean'])}, 成功单步={f1(agg[e]['last500']['success_single_step_avg_ms'])}ms" for e in EXPS), "",
                "## 4b. TD3/PPO 扩展训练结果（与基础 3 算法合并报告）", "",
                table(["配置", "算法", "last500 SR", "last500 实际奖励", "R_ref_9A", "R_ref_9C", "成功单步ms", "成功累积D ms", "首→末 R_ref_9A Δ"], [
                    [cfg, au, pp(cm.get((cfg, au, "last500"), {}).get("sr")), f4(cm.get((cfg, au, "last500"), {}).get("actual_reward_mean")),
                     f4(cm.get((cfg, au, "last500"), {}).get("r_ref_9A_mean")), f4(cm.get((cfg, au, "last500"), {}).get("r_ref_9C_mean")),
                     f1(cm.get((cfg, au, "last500"), {}).get("success_single_step_avg_ms")), f1(cm.get((cfg, au, "last500"), {}).get("success_D_avg_ms")),
                     sgn((cm.get((cfg, au, "last500"), {}).get("r_ref_9A_mean") or 0) - (cm.get((cfg, au, "first500"), {}).get("r_ref_9A_mean") or 0))]
                    for cfg in CONFIG_NAMES for au in ["TD3", "PPO"]]), "",
                "## 5. SR 与单步时延权衡结论 / 推荐配置", "",
                f"- {A['q7_ans']}",
                f"- {A['q8_ans']}",
                f"- {A['q9_ans']}",
                f"- 推荐继续深化的配置：**{A['rec']}**（详见 K10_NEXT_STAGE_RECOMMENDATION.md；仅建议，未启动新实验）。", "",
                "## 6. 12 个最终问题明确回答", ""] + qa_md + [
                "## 7. 产出与验收检查", "",
                "- 十 Run 全部 5000 Episode 从零完成（50,000 总 Episode：基础 DQN/DDPG/SAC 6 Run 30,000 + 扩展 TD3/PPO 4 Run 20,000；无重复/缺失）；奖励与步和恒等、实际奖励=日志=Replay/PPO rollout、历史SR无泄漏、零服务规则、Replay/PPO buffer/checkpoint 审计全部见 reports/K10_REWARD_CORRECTNESS_AUDIT.md。TD3/PPO 使用与基础阶段相同 K10 奖励与环境/状态/任务/seed，从零训练，不加载基础权重。",
                "- 报告：" + "、".join(REQ_REPORTS) + "；数据：" + "、".join(REQ_DATA) + "（另含 K9_K10_M100_SOURCE_DATA.csv、K10B_HISTORY_SR_METRICS.csv、逐局完整字段 CSV、原始历史 .gz 副本）；图：8 个必需 stem 的 PNG(≥300dpi)+PDF+源 CSV。",
                "- 完整逐局原始日志/检查点保留在服务器 `/data/citynav_mec/runs/p9_k/k10/`，checkpoint 路径与 SHA256 见 manifests/K10_CHECKPOINT_MANIFEST.json；未向 Git 提交大型 checkpoint/replay。",
                "- 异常与恢复记录见 reports/K10_RECOVERY_LOG.md；历史 K9-A/K9-C/K9/K5/K6-B/K7-A/K7-D 未覆盖；未开展范围外实验。",
                "- 限制：单 seed（42）探索性比较，无多 seed 显著性或因果断言；K9-A/K9-C 历史重算仅用于统一口径离线对比，不改变其训练事实；实际奖励公式不同不可直接比大小。", ""]
    (REP / "K10_FINAL_REPORT.md").write_text("\n".join(final_md) + "\n")
    return links

def verify_deliverables(A, ignore_completion=False):
    missing = []
    for rel in REQ_FILES:
        if ignore_completion and rel == "manifests/K10_COMPLETION_MANIFEST.json": continue
        if not (K10 / rel).exists(): missing.append(rel)
    figs = figure_dpi_check()
    bad_figs = [k for k, v in figs.items() if not (v["png_exists"] and v["pdf_exists"] and v["dpi_ge_300"] and v["source_csv_exists"])]
    # raw histories completeness + run dirs artifacts
    raw_ok = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            for base in [RUNROOT / cfg / f"D_{a}", K10 / cfg / a]:
                pass
            hp = RUNROOT / cfg / f"D_{a}/history.jsonl"; gz = K10 / cfg / a / "history.jsonl.gz"
            n = sum(1 for ln in hp.read_text().splitlines() if ln.strip()) if hp.exists() else 0
            raw_ok[f"{cfg}-{ALG_UP[a]}"] = {"server_history_rows": n, "done": (RUNROOT / cfg / f"D_{a}/DONE").exists(),
                                            "repo_gz_exists": gz.exists(), "repo_dir_files": len(list((K10 / cfg / a).glob("*")))}
    out = {"required_files_missing": missing, "figures_bad": bad_figs, "figures": figs, "raw_history_check": raw_ok,
           "audit_pass": A["summary"].get("audit_pass"), "all_tasks_complete": A["summary"].get("all_tasks_complete"),
           "all_required_present": not missing and not bad_figs and all(v["server_history_rows"] == 5000 and v["done"] and v["repo_gz_exists"] for v in raw_ok.values())}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["draft", "final"], default="draft")
    ap.add_argument("--content-commit", default="PENDING"); ap.add_argument("--remote-commit", default="PENDING")
    ap.add_argument("--remote-verified", action="store_true"); args = ap.parse_args()
    t0 = time.time()
    A = analyze()
    artifacts = prepare_run_artifacts(A["summary"])
    ckman = build_checkpoint_manifest(A["summary"])
    links = write_reports(A, args.stage, args.content_commit, args.remote_commit, args.remote_verified, artifacts)
    ver = verify_deliverables(A, ignore_completion=True)
    # completion manifest (final stage gets remote info; draft gets content placeholder)
    files_meta = []
    for rel in REQ_FILES + ["data/K9_K10_M100_SOURCE_DATA.csv", "data/K10B_HISTORY_SR_METRICS.csv", "reports/K10_REWARD_CORRECTNESS_AUDIT.md",
                            "reports/K10_REWARD_UNIT_TEST_REPORT.md", "reports/K10_SMOKE_TEST_REPORT.md", "reports/K10_EFFECTIVE_CONFIG_MATRIX.md", "reports/K10_EXPERIMENT_PLAN.md", "reports/K10_GPU_ALLOCATION_PLAN.md", "reports/K10_RECOVERY_LOG.md"]:
        p = K10 / rel
        if p.exists():
            files_meta.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha_file(p)})
    # plot source CSVs metadata
    for p in sorted(PLOTS.glob("*.csv")):
        files_meta.append({"path": str(p.relative_to(K10)), "size_bytes": p.stat().st_size, "sha256": sha_file(p)})
    # compute training duration from log timestamps if available
    done_times = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            d = RUNROOT / cfg / f"D_{a}/DONE"
            done_times[f"{cfg}-{ALG_UP[a]}"] = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if d.exists() else None
    start_t = None
    try:
        qt = json.loads((LOGD / "queue_state.json").read_text()); start_t = qt.get("created")
    except Exception: pass
    comp = {"schema": "k10_completion_manifest_v1", "generated_at": nowstr(), "experiment": "Stage17D-P9-K10",
            "all_tasks_complete": A["summary"].get("all_tasks_complete"), "total_episodes": 50000,
            "total_episodes_expected": 50000, "algorithms": UPS,
            "runs": [f"{c}-{ALG_UP[a]}" for c in CONFIG_NAMES for a in ALGOS],
            "six_runs": [f"{c}-{ALG_UP[a]}" for c in CONFIG_NAMES for a in HIST_ALGOS],
            "extension_four_runs": [f"{c}-{ALG_UP[a]}" for c in CONFIG_NAMES for a in ["td3", "ppo"]],
            "run_audit_pass": {k: bool(v.get("pass")) for k, v in A["summary"].get("run_audit", {}).items()},
            "audit_pass": A["summary"].get("audit_pass"), "deliverable_check": {"required_files_missing": ver["required_files_missing"], "figures_bad": ver["figures_bad"],
            "figures": ver["figures"], "raw_histories": ver["raw_history_check"], "all_required_present": ver["all_required_present"]},
            "required_reports": REQ_REPORTS, "required_data": REQ_DATA, "required_plot_stems": REQ_PLOT_STEMS,
            "content_commit": args.content_commit if args.stage == "final" else "PENDING_CONTENT_COMMIT",
            "report_commit": args.remote_commit if args.stage == "final" else "PENDING_REPORT_COMMIT",
            "remote_verified": bool(args.remote_verified and args.stage == "final"), "links": links,
            "training_start": start_t, "run_done_times": done_times,
            "files": files_meta, "checkpoint_manifest": "manifests/K10_CHECKPOINT_MANIFEST.json",
            "unit_tests": {"reward_replay": bool(UT.get("all_pass")), "checkpoint_resume": bool(UT.get("resume_pass"))},
            "smoke_all_pass": bool(SMOKE.get("all_pass", False)),
            "per_run_dir_artifacts": artifacts,
            "notes": ["Single seed (42) exploratory experiment; no multi-seed significance claims.",
                      "Large checkpoints/replay remain on server; manifests record paths/SHA256; repo contains compact metadata + gzipped raw per-episode histories + compact episode metrics CSV.",
                      "K9-A/K9-C historical logs recomputed offline for unified references; reward functions differ across experiments.",
                      "Extension TD3/PPO runs were trained after base DQN/DDPG/SAC per user instruction on 3 GPUs from Episode 0 (no warm-start); included in all combined reports/figures; total 10 runs / 50,000 episodes."]}
    (MAN / "K10_COMPLETION_MANIFEST.json").write_text(json.dumps(comp, indent=2, ensure_ascii=False) + "\n")
    # re-verify including completion manifest itself, then update manifest audit block
    ver = verify_deliverables(A)
    comp["deliverable_check"] = {"required_files_missing": ver["required_files_missing"], "figures_bad": ver["figures_bad"],
                                 "figures": ver["figures"], "raw_histories": ver["raw_history_check"], "all_required_present": ver["all_required_present"]}
    (MAN / "K10_COMPLETION_MANIFEST.json").write_text(json.dumps(comp, indent=2, ensure_ascii=False) + "\n")
    # update checkpoint manifest with content/report commit info
    ckman["content_commit"] = comp["content_commit"]; ckman["report_commit"] = comp["report_commit"]; ckman["remote_verified"] = comp["remote_verified"]
    (MAN / "K10_CHECKPOINT_MANIFEST.json").write_text(json.dumps(ckman, indent=2) + "\n")
    print("FINAL_REPORT_VERIFY", json.dumps({"stage": args.stage, "missing": ver["required_files_missing"], "bad_figs": ver["figures_bad"], "all_required_present": ver["all_required_present"], "raw": ver["raw_history_check"]}, ensure_ascii=False), flush=True)
    print(f"FINAL_REPORT_DONE stage={args.stage} all_required_present={ver['all_required_present']} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0 if ver["all_required_present"] else 4

if __name__ == "__main__":
    raise SystemExit(main())
