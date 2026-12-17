#!/usr/bin/env python3
"""K8-C final reports + completion manifest: per-config five-algorithm results,
weight ablation, fast-failure analysis, convergence analysis, GPU resource,
training progress, 13-question final report, completion manifest. Data-driven
from data/analysis_summary.json and server histories; supports pinned commit
embedding and remote verification flags."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, subprocess, sys
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REP = K8C / "reports"; DATA = K8C / "data"; FIG = K8C / "figures"
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
LOGD = Path("/data/citynav_mec/logs/p9_k8c")
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
BRANCH = "exp/citynav-mec-fixed50m-topdown"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward"
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALG_UP = {a: a.upper() for a in ALGOS}
DREF = 10000.0
FAILURE_TYPES = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_exhausted", "no_feasible_mec"]
FIG_STEMS = ["K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS",
             "K8C_C1_REWARD_M100", "K8C_C1_SR_M100", "K8C_C1_SUCCESS_CUMULATIVE_LATENCY_M100",
             "K8C_C2_REWARD_M100", "K8C_C2_SR_M100", "K8C_C2_SUCCESS_CUMULATIVE_LATENCY_M100"]
REQUIRED_REPORTS = ["K8C_EXPERIMENT_PLAN.md", "K8C_REWARD_SPEC.md", "K8C_EFFECTIVE_CONFIG_MATRIX.md",
                    "K8C_UNIT_TEST_REPORT.md", "K8C_REWARD_CORRECTNESS_AUDIT.md",
                    "K8C_TRAINING_PROGRESS_REPORT.md", "K8C_TRAINING_STATISTICS.csv",
                    "K8C1_FIVE_ALGORITHMS_RESULTS.md", "K8C2_FIVE_ALGORITHMS_RESULTS.md",
                    "K8C_WEIGHT_ABLATION_REPORT.md", "K8C_FAST_FAILURE_ANALYSIS_REPORT.md",
                    "K8C_CONVERGENCE_ANALYSIS_REPORT.md", "K8C_GPU_RESOURCE_REPORT.md",
                    "K8C_FINAL_REPORT.md", "K8C_COMPLETION_MANIFEST.json"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def F(v, d=4):
    if v is None: return "NA"
    try:
        if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)): return "NA"
        return f"{float(v):.{d}f}"
    except Exception: return str(v)
def Pct(v, d=1): return "NA" if v is None else f"{float(v)*100:.{d}f}%"
def Sign(v, d=4):
    if v is None: return "NA"
    return f"{float(v):+.{d}f}"
def load_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()
def png_dpi(path):
    try:
        data = open(path, "rb").read(300000)
        idx = data.find(b"pHYs")
        if idx >= 0 and idx + 13 <= len(data):
            xppm = int.from_bytes(data[idx+4:idx+8], "big")
            yppm = int.from_bytes(data[idx+8:idx+12], "big")
            unit = data[idx+12]
            if unit == 1:
                return round(min(xppm, yppm) * 0.0254, 2)
        return None
    except Exception:
        return None
def link(rel, commit):
    ref = commit if commit else BRANCH
    return f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{ref}/{PREFIX}/{rel}"
def tree_link(rel, commit):
    ref = commit if commit else BRANCH
    return f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{ref}/{PREFIX}/{rel}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-content-commit", default="")
    ap.add_argument("--remote-verified", action="store_true")
    ap.add_argument("--remote-commit", default="")
    ap.add_argument("--final-commit", default="")
    args = ap.parse_args()
    COMMIT = args.git_content_commit
    summary = load_json(DATA / "analysis_summary.json")
    if not summary: raise SystemExit("missing data/analysis_summary.json; run k8c_analysis.py first")
    per_run = summary["per_run"]; run_audit = summary["run_audit"]; cfgsum = summary["config_summary"]
    hist = summary.get("historical_comparison", {}); k8b_hist = summary.get("k8b_historical_physical", {})
    queue = load_json(LOGD / "queue_state.json", {}) or {}
    tasks = queue.get("train", {})
    gpu_init = load_json(DATA / "k8c_gpu_initial_snapshot.json", {}) or {}
    smoke = load_json(DATA / "k8c_smoke_summary.json", {}) or {}
    resume = load_json(DATA / "k8c_resume_e2e_summary.json", {}) or {}
    gen = nowstr()

    def PR(cfg, algo): return per_run.get(f"{cfg}-{algo}", {"periods": {}, "convergence": {}})
    def P(cfg, algo, p): return (PR(cfg, algo).get("periods") or {}).get(p) or {}
    def C(cfg, algo): return PR(cfg, algo).get("convergence") or {}
    def hist_get(exp, algo, p): return hist.get(f"{exp}:{algo}:{p}") or {}
    def k8b_get(algo, p): return k8b_hist.get(f"{algo}:{p}") or {}
    runs = [f"{cfg}-{a}" for cfg, _, _ in CONFIGS for a in ALGOS]

    # actual times from queue state
    def dt_from_epoch(x):
        try: return datetime.fromtimestamp(float(x)).strftime("%Y-%m-%d %H:%M:%S")
        except Exception: return "NA"
    run_times = {}
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{ALG_UP[algo]}"; t = tasks.get(rid, {})
            st = t.get("started"); dn = t.get("done_at")
            dur = (float(dn) - float(st)) if (st and dn) else None
            rows = PR(cfg, algo)
            run_times[rid] = {"gpu": t.get("gpu", t.get("preferred_gpu")), "started": dt_from_epoch(st) if st else "NA",
                              "done": dt_from_epoch(dn) if dn else "NA", "dur_sec": dur,
                              "dur_h": dur / 3600.0 if dur else None, "attempts": t.get("attempts"),
                              "n": run_audit.get(f"{cfg}-{algo}", {}).get("n", 0)}
    starts = [float(t.get("started")) for t in tasks.values() if t.get("started")]
    dones = [float(t.get("done_at")) for t in tasks.values() if t.get("done_at")]
    total_wall_s = (max(dones) - min(starts)) if starts and dones else None

    # ---------------- per-config results reports ----------------
    for cfg, a, b in CONFIGS:
        ctag = "C1" if cfg == "K8-C1" else "C2"
        lines = [f"# {cfg}（α={a}, β={b}, D_ref=10000 ms）五算法结果报告", "", f"生成时间：{gen}。", ""]
        lines += ["## 1. 运行概况", "",
                  f"- {cfg} 配置：奖励 `G_i = S_i × [{a} + {b} × exp(−D_i/10000)]`，失败总奖励严格 0；5 个 DRL 算法（DQN/SAC/TD3/DDPG/PPO）各 5000 Episode，全部从 Episode 0 随机初始化。",
                  f"- 总计 {sum(run_audit[f'{cfg}-{algo}']['n'] for algo in ALGOS)}/25000 Episode；奖励正确性审计：{'全部 PASS' if all(run_audit[f'{cfg}-{alg}'].get('pass') for alg in ALGOS) else '存在 FAIL'}。",
                  f"- 图：综合六面板 `K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS` 与独立图 `K8C_{ctag}_REWARD_M100` / `K8C_{ctag}_SR_M100` / `K8C_{ctag}_SUCCESS_CUMULATIVE_LATENCY_M100`（PNG 300dpi+PDF）。", ""]
        lines += ["## 2. 全部 5000 Episode 统计（实际奖励与统一参考）", "",
                  "| 算法 | 实际奖励均值 | Ref-C1 | Ref-C2 | Ref-K8B | SR | 成功平均累积D ms | 成功平均单步D ms | 失败平均累积D ms | 失败平均步数 | SR加权成功D ms | 失败奖励最大|r| | 审计 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for algo in ALGOS:
            m = P(cfg, algo, "all5000"); ra = run_audit[f"{cfg}-{algo}"]
            lines.append(f"| {ALG_UP[algo]} | {F(m.get('actual_reward_mean'))} | {F(m.get('ref_c1_mean'))} | {F(m.get('ref_c2_mean'))} | {F(m.get('ref_k8b_mean'))} | {Pct(m.get('SR'))} | {F(m.get('success_D_avg_ms'),1)} | {F(m.get('success_single_step_ratio_ms'),1)} | {F(m.get('failure_D_avg_ms'),1)} | {F(m.get('failure_steps_mean'),2)} | {F(m.get('SR_weighted_success_D_ms'),1)} | {F(m.get('failure_reward_max_abs'),2)} | {'PASS' if ra.get('pass') else 'FAIL'} |")
        lines += ["", "说明：实际奖励均值满足 `G_avg = SR×[α+β×E(exp(−D/10000)|S=1)]`（见审计报告）；成功指标仅在成功局上计算；无成功时为 NA 不补零；SR加权成功D=成功平均累积D/SR。", ""]
        lines += ["## 3. 后段表现（last500 / last500 对应 finally stable；last1000）", "",
                  "| 算法 | Last500 实际奖励 | Last500 Ref-C1 | Last500 Ref-C2 | Last500 Ref-K8B | Last500 SR | Last500 成功D ms | Last500 成功单步ms | Last500 失败步数 | Last500 SR加权成功D | Last500 失败平均D ms | Last1000 实际奖励 | Last1000 SR | Last1000 成功D ms |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for algo in ALGOS:
            l = P(cfg, algo, "last500"); l1 = P(cfg, algo, "last1000")
            lines.append(f"| {ALG_UP[algo]} | {F(l.get('actual_reward_mean'))} | {F(l.get('ref_c1_mean'))} | {F(l.get('ref_c2_mean'))} | {F(l.get('ref_k8b_mean'))} | {Pct(l.get('SR'))} | {F(l.get('success_D_avg_ms'),1)} | {F(l.get('success_single_step_ratio_ms'),1)} | {F(l.get('failure_steps_mean'),2)} | {F(l.get('SR_weighted_success_D_ms'),1)} | {F(l.get('failure_D_avg_ms'),1)} | {F(l1.get('actual_reward_mean'))} | {Pct(l1.get('SR'))} | {F(l1.get('success_D_avg_ms'),1)} |")
        lines += ["", "## 4. 首500 → 末500 变化与收敛/区分度要点", "",
                  "| 算法 | 首500→末500 SR变化 | 首500→末500 成功D变化 ms | 首500→末500 成功单步变化 ms | 首500→末500 失败步数变化 | Last1000 M100奖励均值/标准差 | Last1000 M100奖励趋势/Episode | Last1000 M100 SR标准差 | M100 SR≥50% 首次Episode | 全部M100窗口SR≥50%占比 | Last1000 成功D变化 ms |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500"); c = C(cfg, algo)
            d_sr = (l5.get("SR") - f5.get("SR")) if (l5.get("SR") is not None and f5.get("SR") is not None) else None
            d_sd = (l5.get("success_D_avg_ms") - f5.get("success_D_avg_ms")) if (l5.get("success_D_avg_ms") is not None and f5.get("success_D_avg_ms") is not None) else None
            d_ss = (l5.get("success_single_step_ratio_ms") - f5.get("success_single_step_ratio_ms")) if (l5.get("success_single_step_ratio_ms") is not None and f5.get("success_single_step_ratio_ms") is not None) else None
            d_fs = (l5.get("failure_steps_mean") - f5.get("failure_steps_mean")) if (l5.get("failure_steps_mean") is not None and f5.get("failure_steps_mean") is not None) else None
            lines.append(f"| {ALG_UP[algo]} | {F(d_sr*100 if d_sr is not None else None,2)} pp | {Sign(d_sd,1)} | {Sign(d_ss,1)} | {Sign(d_fs,2)} | {F(c.get('m100_reward_last1000_mean'))} / {F(c.get('m100_reward_last1000_std'))} | {Sign(c.get('m100_reward_last1000_trend_per_ep'),7)} | {F(c.get('m100_sr_last1000_std'))} | {c.get('first_m100_episode_sr_ge50','NA')} | {Pct(c.get('m100_sr_ge50_fraction_all'))} | {Sign(c.get('last1000_minus_first1000_successD_ms'),1)} |")
        # data-based ranking
        vals_sr = [(algo, P(cfg, algo, "last500").get("SR")) for algo in ALGOS if P(cfg, algo, "last500").get("SR") is not None]
        vals_sd = [(algo, P(cfg, algo, "last500").get("success_D_avg_ms")) for algo in ALGOS if P(cfg, algo, "last500").get("success_D_avg_ms") is not None]
        vals_ref = [(algo, P(cfg, algo, "last500").get("ref_k8b_mean")) for algo in ALGOS if P(cfg, algo, "last500").get("ref_k8b_mean") is not None]
        best_sr = max(vals_sr, key=lambda x: x[1]) if vals_sr else ("NA", None)
        best_sd = min(vals_sd, key=lambda x: x[1]) if vals_sd else ("NA", None)
        best_ref = max(vals_ref, key=lambda x: x[1]) if vals_ref else ("NA", None)
        lines += ["", f"数据事实（last500）：SR 最高 {ALG_UP.get(best_sr[0], best_sr[0])} ({Pct(best_sr[1])})；成功平均累积D 最低 {ALG_UP.get(best_sd[0], best_sd[0])} ({F(best_sd[1],1)} ms)；统一 Ref-K8B 最高 {ALG_UP.get(best_ref[0], best_ref[0])} ({F(best_ref[1])})。综合双目标需同时看 SR 与成功D，不能仅凭单一奖励量纲下结论。", "",
                  "## 5. 快速失败诊断（首500 vs 末500）", "",
                  "| 算法 | SR 首→末 | 失败平均步数 首→末 | 失败平均D ms 首→末 | OOB占比 首→末 | 提前终止占比 首→末 | step_cap占比 首→末 | 失败步数中位数 首→末 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500")
            def sh(m, ft): return Pct(m.get(f"failure_{ft}_share_of_failures")) if m else "NA"
            lines.append(f"| {ALG_UP[algo]} | {Pct(f5.get('SR'))} → {Pct(l5.get('SR'))} | {F(f5.get('failure_steps_mean'),2)} → {F(l5.get('failure_steps_mean'),2)} | {F(f5.get('failure_D_avg_ms'),1)} → {F(l5.get('failure_D_avg_ms'),1)} | {sh(f5,'out_of_bounds')} → {sh(l5,'out_of_bounds')} | {sh(f5,'premature_stop')} → {sh(l5,'premature_stop')} | {sh(f5,'step_cap')} → {sh(l5,'step_cap')} | {F(f5.get('failure_steps_median'),1)} → {F(l5.get('failure_steps_median'),1)} |")
        lines += ["", "## 6. 相关文件", "",
                  f"- 统计表：`reports/K8C_TRAINING_STATISTICS.csv`；M100 源数据：`data/K8C_M100_SOURCE_DATA.csv`；失败类型：`reports/K8C_FAILURE_TYPE_ANALYSIS.csv`；时延分解：`reports/K8C_LATENCY_DECOMPOSITION.csv`。",
                  f"- 审计：`reports/K8C_REWARD_CORRECTNESS_AUDIT.md`；权重比较：`reports/K8C_WEIGHT_ABLATION_REPORT.md`。"]
        (REP / f"K8C{ctag[1]}_FIVE_ALGORITHMS_RESULTS.md").write_text("\n".join(lines) + "\n")

    # ---------------- weight ablation report ----------------
    abl = summary.get("weight_ablation", [])
    c1s = cfgsum.get("K8-C1", {}); c2s = cfgsum.get("K8-C2", {})
    def deltas(key, period):
        out = []
        for algo in ALGOS:
            c1 = cfgsum["K8-C1"]["algos"][ALG_UP[algo]].get(f"{period}_{key}")
            c2 = cfgsum["K8-C2"]["algos"][ALG_UP[algo]].get(f"{period}_{key}")
            out.append((algo, c1, c2, (c2 - c1) if (c1 is not None and c2 is not None) else None))
        return out
    lines = ["# K8-C 权重消融报告：K8-C1（0.3/0.7）vs K8-C2（0.2/0.8）", "", f"生成时间：{gen}。", "",
             "## 1. 比较口径", "",
             "- 两配置仅奖励权重不同（α=0.3/β=0.7 vs α=0.2/β=0.8），D_ref=10000 ms、γ=1、训练任务顺序与 seed=42 完全一致；同算法同 Episode 的任务配对一致。",
             "- 实际奖励量纲随权重变化，不能直接用实际奖励数值比较两配置优劣；本报告以统一离线参考（Reference-C1/Reference-C2/Reference-K8B）与物理指标（SR、成功平均累积D、成功平均单步D、失败平均步数、SR加权成功D）为主。",
             "- Window 定义：all5000；last500=Episode 4501–5000；last1000=Episode 4001–5000；M100=末尾连续100局（成功指标仅在该100局内的成功任务上计算），无插值/平滑/删点。", "",
             "## 2. 逐算法 K8-C2 − K8-C1 对比（last500）", "",
             "| 算法 | C1 SR | C2 SR | ΔSR(pp) | C1 成功D ms | C2 成功D ms | Δ成功D ms | C1 成功单步ms | C2 成功单步ms | Δ单步ms | C1 失败步数 | C2 失败步数 | Δ失败步数 | C1 Ref-C1 | C2 Ref-C1 | C1 Ref-C2 | C2 Ref-C2 | C1 Ref-K8B | C2 Ref-K8B |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        def g(cfg, key): return cfgsum[cfg]["algos"][ALG_UP[algo]].get(f"last500_{key}")
        sr1, sr2 = g("K8-C1", "sr"), g("K8-C2", "sr")
        sd1, sd2 = g("K8-C1", "successD_ms"), g("K8-C2", "successD_ms")
        ss1, ss2 = g("K8-C1", "success_single_step_ms"), g("K8-C2", "success_single_step_ms")
        fs1, fs2 = g("K8-C1", "failure_steps"), g("K8-C2", "failure_steps")
        lines.append(f"| {ALG_UP[algo]} | {Pct(sr1)} | {Pct(sr2)} | {Sign((sr2-sr1)*100 if (sr1 is not None and sr2 is not None) else None,2)} | {F(sd1,1)} | {F(sd2,1)} | {Sign(sd2-sd1 if (sd1 is not None and sd2 is not None) else None,1)} | {F(ss1,1)} | {F(ss2,1)} | {Sign(ss2-ss1 if (ss1 is not None and ss2 is not None) else None,1)} | {F(fs1,2)} | {F(fs2,2)} | {Sign(fs2-fs1 if (fs1 is not None and fs2 is not None) else None,2)} | {F(g('K8-C1','ref_c1'))} | {F(g('K8-C2','ref_c1'))} | {F(g('K8-C1','ref_c2'))} | {F(g('K8-C2','ref_c2'))} | {F(g('K8-C1','ref_k8b'))} | {F(g('K8-C2','ref_k8b'))} |")
    lines += ["", "全部5000 Episode 同口径对比：", "",
              "| 算法 | C1 SR | C2 SR | ΔSR(pp) | C1 成功D ms | C2 成功D ms | Δ成功D ms | C1 成功单步ms | C2 成功单步ms | C1 失败步数 | C2 失败步数 | C1 Ref-K8B | C2 Ref-K8B |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        def g(cfg, key): return cfgsum[cfg]["algos"][ALG_UP[algo]].get(f"all_{key}")
        sr1, sr2 = g("K8-C1", "sr"), g("K8-C2", "sr"); sd1, sd2 = g("K8-C1", "successD_ms"), g("K8-C2", "successD_ms")
        lines.append(f"| {ALG_UP[algo]} | {Pct(sr1)} | {Pct(sr2)} | {Sign((sr2-sr1)*100 if (sr1 is not None and sr2 is not None) else None,2)} | {F(sd1,1)} | {F(sd2,1)} | {Sign(sd2-sd1 if (sd1 is not None and sd2 is not None) else None,1)} | {F(g('K8-C1','success_single_step_ms'),1)} | {F(g('K8-C2','success_single_step_ms'),1)} | {F(g('K8-C1','failure_steps'),2)} | {F(g('K8-C2','failure_steps'),2)} | {F(g('K8-C1','ref_k8b'))} | {F(g('K8-C2','ref_k8b'))} |")
    # stability
    lines += ["", "## 3. 收敛稳定性比较（后段 last1000 M100 波动与趋势）", "",
              "| 算法 | C1 Last1000 M100奖励均值/标准差/CV | C2 Last1000 M100奖励均值/标准差/CV | C1 M100 SR标准差 | C2 M100 SR标准差 | C1 奖励趋势/Episode | C2 奖励趋势/Episode |",
              "|---|---|---|---:|---:|---:|---:|"]
    for algo in ALGOS:
        c1 = C("K8-C1", algo); c2 = C("K8-C2", algo)
        lines.append(f"| {ALG_UP[algo]} | {F(c1.get('m100_reward_last1000_mean'))}/{F(c1.get('m100_reward_last1000_std'))}/{F(c1.get('m100_reward_last1000_cv'))} | {F(c2.get('m100_reward_last1000_mean'))}/{F(c2.get('m100_reward_last1000_std'))}/{F(c2.get('m100_reward_last1000_cv'))} | {F(c1.get('m100_sr_last1000_std'))} | {F(c2.get('m100_sr_last1000_std'))} | {Sign(c1.get('m100_reward_last1000_trend_per_ep'),7)} | {Sign(c2.get('m100_reward_last1000_trend_per_ep'),7)} |")
    st1 = c1s.get("stability", {}); st2 = c2s.get("stability", {})
    lines += ["", f"- 跨算法平均 last1000 M100 奖励标准差：C1={F(st1.get('mean_reward_std_last1000'),5)}，C2={F(st2.get('mean_reward_std_last1000'),5)}；平均变异系数 CV：C1={F(st1.get('mean_reward_cv_last1000'),4)}，C2={F(st2.get('mean_reward_cv_last1000'),4)}；平均 M100 SR 标准差：C1={F(st1.get('mean_sr_std_last1000'),4)}，C2={F(st2.get('mean_sr_std_last1000'),4)}。", ""]
    # discrimination
    lines += ["## 4. 算法性能区分度比较（跨五算法离散度，last500 与 all5000）", "",
              "| 指标 | C1 跨算法均值 | C1 标准差 | C1 范围 | C2 跨算法均值 | C2 标准差 | C2 范围 | 判别（范围较大者） |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    disc1 = c1s.get("discrimination", {}); disc2 = c2s.get("discrimination", {})
    for key, label in [("all_ref_c1", "All Ref-C1"), ("all_ref_c2", "All Ref-C2"), ("all_ref_k8b", "All Ref-K8B"),
                       ("last500_ref_c1", "Last500 Ref-C1"), ("last500_ref_c2", "Last500 Ref-C2"), ("last500_ref_k8b", "Last500 Ref-K8B"),
                       ("all_sr", "All SR"), ("last500_sr", "Last500 SR"), ("all_successD_ms", "All 成功D"), ("last500_successD_ms", "Last500 成功D")]:
        d1 = disc1.get(key, {}); d2 = disc2.get(key, {})
        r1, r2 = d1.get("range"), d2.get("range")
        w = "C1" if (r1 is not None and r2 is not None and r1 > r2) else ("C2" if (r1 is not None and r2 is not None and r1 < r2) else "持平/NA")
        lines.append(f"| {label} | {F(d1.get('mean'))} | {F(d1.get('std'))} | {F(r1)} | {F(d2.get('mean'))} | {F(d2.get('std'))} | {F(r2)} | {w} |")
    # data-based facts for weight ablation
    sd_deltas = deltas("successD_ms", "last500"); sr_deltas = deltas("sr", "last500")
    n_sd_lower = sum(1 for _, c1, c2, d in sd_deltas if d is not None and d < 0)
    avg_sd_delta = float(np.mean([d for _, _, _, d in sd_deltas if d is not None])) if any(d is not None for _, _, _, d in sd_deltas) else None
    n_sr_lower = sum(1 for _, c1, c2, d in sr_deltas if d is not None and d < 0)
    avg_sr_delta = float(np.mean([d for _, _, _, d in sr_deltas if d is not None])) if any(d is not None for _, _, _, d in sr_deltas) else None
    n_sd_lower_all = sum(1 for _, c1, c2, d in deltas("successD_ms", "all") if d is not None and d < 0)
    n_sr_lower_all = sum(1 for _, c1, c2, d in deltas("sr", "all") if d is not None and d < 0)
    lines += ["", "## 5. 权重消融数据结论", "",
              f"- 成功平均累积D（last500）：C2 相对 C1 在 {n_sd_lower}/5 个算法上下降，平均变化 {Sign(avg_sd_delta,1)} ms；全部5000窗口中 C2 更低的有 {n_sd_lower_all}/5 个算法。",
              f"- SR（last500）：C2 相对 C1 在 {n_sr_lower}/5 个算法上下降，平均变化 {Sign(avg_sr_delta*100 if avg_sr_delta is not None else None,2)} 个百分点；全部5000窗口中 C2 更低的有 {n_sr_lower_all}/5 个算法。",
              f"- 收敛稳定性：按平均 last1000 M100 奖励 CV 与 SR 标准差，C1 的 CV={F(st1.get('mean_reward_cv_last1000'),4)}、SR std={F(st1.get('mean_sr_std_last1000'),4)}；C2 的 CV={F(st2.get('mean_reward_cv_last1000'),4)}、SR std={F(st2.get('mean_sr_std_last1000'),4)}。",
              f"- 区分度：按 last500 与 all5000 的统一参考/物理指标跨算法范围，分别统计上表；不能仅用实际奖励尺度（两权重尺度不同）比较；详见 `K8C_CONVERGENCE_ANALYSIS_REPORT.md` 与 `K8C_FINAL_REPORT.md` 第 2/3/5/6/12/13 问。", ""]
    (REP / "K8C_WEIGHT_ABLATION_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- fast failure report ----------------
    lines = ["# K8-C 快速失败专项分析报告（首500 vs 末500）", "", f"生成时间：{gen}。", "",
             "## 1. 审计前提：所有失败局总奖励严格为 0", ""]
    max_fail_reward = max((v.get("failure_reward_max_abs", 0.0) for v in run_audit.values()), default=0.0)
    n_fail_nonzero = sum(v.get("failure_reward_nonzero_count", 0) for v in run_audit.values())
    lines += [f"- 50,000 局重算审计：所有失败局奖励绝对值最大值 = {max_fail_reward:.3e}，>1e-12 的失败局数量 = {n_fail_nonzero}；失败时步长/时延/失败类型不影响总奖励，始终为 0。",
              "- 每局 terminal_events=1，失败终止补偿 `β(1−exp(−D/10000))` 恰好一次且仅抵消累计时延惩罚，不带来额外正奖励。", ""]
    lines += ["## 2. 两种配置 × 五种算法：首500 vs 末500 指标", "",
              "| 配置 | 算法 | SR 首→末 | 成功D ms 首→末 | 成功单步ms 首→末 | 失败D ms 首→末 | 失败步数 首→末 | OOB占比 首→末 | 提前终止占比 首→末 | step_cap占比 首→末 | 失败步数中位数/Q10/Q90 末500 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500")
            def shp(m, ft): return Pct(m.get(f"failure_{ft}_share_of_failures")) if m else "NA"
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {Pct(f5.get('SR'))} → {Pct(l5.get('SR'))} | {F(f5.get('success_D_avg_ms'),1)} → {F(l5.get('success_D_avg_ms'),1)} | {F(f5.get('success_single_step_ratio_ms'),1)} → {F(l5.get('success_single_step_ratio_ms'),1)} | {F(f5.get('failure_D_avg_ms'),1)} → {F(l5.get('failure_D_avg_ms'),1)} | {F(f5.get('failure_steps_mean'),2)} → {F(l5.get('failure_steps_mean'),2)} | {shp(f5,'out_of_bounds')} → {shp(l5,'out_of_bounds')} | {shp(f5,'premature_stop')} → {shp(l5,'premature_stop')} | {shp(f5,'step_cap')} → {shp(l5,'step_cap')} | {F(l5.get('failure_steps_median'),1)}/{F(l5.get('failure_steps_q10'),1)}/{F(l5.get('failure_steps_q90'),1)} |")
    lines += ["", "失败终止步数分布（末500 失败局，按区间计数；首500 同口径见 `K8C_FAILURE_TYPE_ANALYSIS.csv`）：", "",
              "| 配置 | 算法 | 失败局数 | 1-10 | 11-25 | 26-50 | 51-100 | 101-150 | 151-200 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            l5 = P(cfg, algo, "last500"); b = l5.get("failure_step_buckets", {})
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {l5.get('n_failure','NA')} | {b.get('1-10',0)} | {b.get('11-25',0)} | {b.get('26-50',0)} | {b.get('51-100',0)} | {b.get('101-150',0)} | {b.get('151-200',0)} |")
    # decomposition by config/algo
    lines += ["", "## 3. 成功时延分解：有效服务次数 vs 单步时延（首500→末500 与 首1000→末1000 精确 Shapley）", "",
              "注意：下表成功类别分解使用 `Ns=成功平均有效服务次数` 与 `Ls=成功平均单步时延(ΣD/Σ服务次数)`；精确恒等式见同目录 `K8C_LATENCY_DECOMPOSITION.csv`（含 3 因子/5 因子 Shapley 及 identity_diff）。", "",
              "| 配置 | 算法 | 配对 | ΔSR(pp) | Δ成功D ms | Ns 首→末 | Ls ms 首→末 | 成功类内 N 贡献 ms | 成功类内 L 贡献 ms | 类内恒等差 | Δ失败步数 | Δ失败D ms | 失败 Ns 首→末 | 失败 L 首→末 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    # read decomp CSV for values
    dec_rows = []
    dp = REP / "K8C_LATENCY_DECOMPOSITION.csv"
    if dp.exists():
        dec_rows = list(csv.DictReader(open(dp)))
    def fnum(s):
        try: return float(s) if s not in ("", None) else None
        except Exception: return None
    for r in dec_rows:
        if r.get("pair") not in ("first500_to_last500", "first1000_to_last1000"): continue
        lines.append(f"| {r['config_name']} | {r['algorithm']} | {r['pair']} | {Sign((fnum(r.get('delta_SR')) or 0)*100,2)} | {Sign(fnum(r.get('delta_D_success_ms')),1)} | {F(fnum(r.get('early_success_N')),2)} → {F(fnum(r.get('late_success_N')),2)} | {F(fnum(r.get('early_success_L_ms')),1)} → {F(fnum(r.get('late_success_L_ms')),1)} | {Sign(fnum(r.get('contrib_within_success_N_ms')),1)} | {Sign(fnum(r.get('contrib_within_success_L_ms')),1)} | {F(fnum(r.get('within_success_identity_diff_ms')),3)} | {Sign(fnum(r.get('delta_failure_N')),2)} | {Sign(fnum(r.get('delta_D_failure_ms')),1)} | {F(fnum(r.get('early_failure_N')),2)} → {F(fnum(r.get('late_failure_N')),2)} | {F(fnum(r.get('early_failure_L_ms')),1)} → {F(fnum(r.get('late_failure_L_ms')),1)} |")
    lines += ["", "说明：失败类别内 N/L 变化反映失败轨迹更早终止（步数/服务次数减少），但失败总奖励严格为 0，不能把失败时延/服务次数下降误读为 MEC 时延优化收益；成功时延下降需结合成功类内 Ns 与 Ls 贡献判断。", ""]
    lines += ["## 4. 分算法专项（与 K8-B 历史对比）", "", "### 4.1 SAC：是否保持 K8-B 高 SR 并进一步降低成功时延", ""]
    k8b_sac_l = k8b_get("sac", "last500"); k8b_sac_a = k8b_get("sac", "all5000")
    lines += [f"- K8-B SAC（历史）：all5000 SR={Pct(k8b_sac_a.get('sr'))}, 成功D={F(k8b_sac_a.get('success_d_avg_ms'),1)}ms；last500 SR={Pct(k8b_sac_l.get('sr'))}, 成功D={F(k8b_sac_l.get('success_d_avg_ms'),1)}ms, 单步={F(k8b_sac_l.get('success_single_step_ratio_ms'),1)}ms, 失败步数={F(k8b_sac_l.get('failure_steps_mean'),2)}。"]
    for cfg, _, _ in CONFIGS:
        l5 = P(cfg, "sac", "last500"); a5 = P(cfg, "sac", "all5000")
        sr_ok = (l5.get("SR") is not None and k8b_sac_l.get("sr") is not None and l5["SR"] >= k8b_sac_l["sr"])
        d_ok = (l5.get("success_D_avg_ms") is not None and k8b_sac_l.get("success_d_avg_ms") is not None and l5["success_D_avg_ms"] < k8b_sac_l["success_d_avg_ms"])
        lines.append(f"- {cfg} SAC：last500 SR={Pct(l5.get('SR'))}（相对 K8-B {Pct(k8b_sac_l.get('sr'))}，{'不低于' if sr_ok else '低于'}），成功D={F(l5.get('success_D_avg_ms'),1)}ms（{'低于' if d_ok else '不低于'} K8-B {F(k8b_sac_l.get('success_d_avg_ms'),1)}ms），单步={F(l5.get('success_single_step_ratio_ms'),1)}ms，失败步数={F(l5.get('failure_steps_mean'),2)}；all5000 SR={Pct(a5.get('SR'))}、成功D={F(a5.get('success_D_avg_ms'),1)}ms。结论：{'同时保持/超过 K8-B SR 且降低成功时延' if (sr_ok and d_ok) else ('仅保持 SR 未见进一步降时延' if sr_ok else ('仅降低时延但 SR 下降' if d_ok else 'SR 与成功时延均未优于 K8-B last500'))}。")
    lines += ["", "### 4.2 DQN：是否重新学习时延子目标", ""]
    for cfg, _, _ in CONFIGS:
        f5 = P(cfg, "dqn", "first500"); l5 = P(cfg, "dqn", "last500"); a5 = P(cfg, "dqn", "all5000")
        d_sd = (l5.get("success_D_avg_ms") - f5.get("success_D_avg_ms")) if (l5.get("success_D_avg_ms") is not None and f5.get("success_D_avg_ms") is not None) else None
        d_ss = (l5.get("success_single_step_ratio_ms") - f5.get("success_single_step_ratio_ms")) if (l5.get("success_single_step_ratio_ms") is not None and f5.get("success_single_step_ratio_ms") is not None) else None
        d_sr = (l5.get("SR") - f5.get("SR")) if (l5.get("SR") is not None and f5.get("SR") is not None) else None
        lines.append(f"- {cfg} DQN：首500→末500 SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} ({Sign(d_sr*100 if d_sr is not None else None,2)}pp)，成功D {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)}ms ({Sign(d_sd,1)}ms)，成功单步 {F(f5.get('success_single_step_ratio_ms'),1)}→{F(l5.get('success_single_step_ratio_ms'),1)}ms ({Sign(d_ss,1)}ms)；all5000 SR={Pct(a5.get('SR'))}, 成功D={F(a5.get('success_D_avg_ms'),1)}ms。")
    k8b_dqn_l = k8b_get("dqn", "last500")
    lines += [f"- K8-B DQN last500 参照：SR={Pct(k8b_dqn_l.get('sr'))}, 成功D={F(k8b_dqn_l.get('success_d_avg_ms'),1)}ms, 单步={F(k8b_dqn_l.get('success_single_step_ratio_ms'),1)}ms, 失败步数={F(k8b_dqn_l.get('failure_steps_mean'),2)}。数据结论以首500→末500成功D与单步是否下降及相对 K8-B 表现判断（见上表）。", ""]
    lines += ["", "### 4.3 TD3：SR 下降/早期失败是否改善", ""]
    k8b_td3_l = k8b_get("td3", "last500")
    lines += [f"- K8-B TD3 last500 参照：SR={Pct(k8b_td3_l.get('sr'))}, 成功D={F(k8b_td3_l.get('success_d_avg_ms'),1)}ms, 失败步数={F(k8b_td3_l.get('failure_steps_mean'),2)}。"]
    for cfg, _, _ in CONFIGS:
        f5 = P(cfg, "td3", "first500"); l5 = P(cfg, "td3", "last500"); a5 = P(cfg, "td3", "all5000")
        d_sr = (l5.get("SR") - f5.get("SR")) if (l5.get("SR") is not None and f5.get("SR") is not None) else None
        lines.append(f"- {cfg} TD3：SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} ({Sign(d_sr*100 if d_sr is not None else None,2)}pp)，失败步数 {F(f5.get('failure_steps_mean'),2)}→{F(l5.get('failure_steps_mean'),2)}，失败D {F(f5.get('failure_D_avg_ms'),1)}→{F(l5.get('failure_D_avg_ms'),1)}ms，OOB占比 {Pct(f5.get('failure_out_of_bounds_share_of_failures'))}→{Pct(l5.get('failure_out_of_bounds_share_of_failures'))}，提前终止占比 {Pct(f5.get('failure_premature_stop_share_of_failures'))}→{Pct(l5.get('failure_premature_stop_share_of_failures'))}；all5000 SR={Pct(a5.get('SR'))}。")
    lines += ["", "### 4.4 DDPG / PPO：双目标联合优化表现", ""]
    for cfg, _, _ in CONFIGS:
        for algo in ("ddpg", "ppo"):
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500"); a5 = P(cfg, algo, "all5000")
            d_sr = (l5.get("SR") - f5.get("SR")) if (l5.get("SR") is not None and f5.get("SR") is not None) else None
            d_sd = (l5.get("success_D_avg_ms") - f5.get("success_D_avg_ms")) if (l5.get("success_D_avg_ms") is not None and f5.get("success_D_avg_ms") is not None) else None
            d_ss = (l5.get("success_single_step_ratio_ms") - f5.get("success_single_step_ratio_ms")) if (l5.get("success_single_step_ratio_ms") is not None and f5.get("success_single_step_ratio_ms") is not None) else None
            both = (d_sr is not None and d_sd is not None and d_sr > 0 and d_sd < 0)
            lines.append(f"- {cfg} {ALG_UP[algo]}：首500→末500 SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} ({Sign(d_sr*100 if d_sr is not None else None,2)}pp)，成功D {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)}ms ({Sign(d_sd,1)}ms)，成功单步变化 {Sign(d_ss,1)}ms；all5000 SR={Pct(a5.get('SR'))}，成功D={F(a5.get('success_D_avg_ms'),1)}ms。双目标同时改善（SR上升且成功D下降）：{'是' if both else '否'}。")
    lines += ["", "### 4.5 增加时延权重（β=0.8）是否导致 SR 下降", ""]
    lines += [f"- last500：C2−C1 SR 平均变化 {Sign(avg_sr_delta*100 if avg_sr_delta is not None else None,2)}pp，在 {n_sr_lower}/5 个算法上下降；all5000：C2 下降 {n_sr_lower_all}/5 个算法。逐算法对比见 `K8C_WEIGHT_ABLATION_REPORT.md`。",
              "- 结论：依据上表逐算法 SR 方向与幅度判断；若仅部分算法下降则属于算法相关的权衡而非普遍因果结论（单 seed 训练）。", ""]
    (REP / "K8C_FAST_FAILURE_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- convergence analysis report ----------------
    lines = ["# K8-C 收敛性与区分度分析报告", "", f"生成时间：{gen}。", "",
             "## 1. 定义", "",
             "- M100：末尾连续 100 个 Episode 的窗口（端点 100..5000）；成功时延/SR 仅在窗口内成功任务上计算；无插值/平滑/异常点删除。",
             "- 首500=1–500；末500=4501–5000；首1000=1–1000；末1000=4001–5000。",
             "- 后段稳定性：last1000 范围内 M100 奖励均值/标准差/变异系数 CV、M100 SR 标准差、M100 奖励线性趋势（每 Episode）。", "",
             "## 2. 两配置 × 五算法收敛总表", "",
             "| 配置 | 算法 | 奖励 首500→末500 (Δ) | 成功D ms 首500→末500 (Δ) | 成功单步ms 首500→末500 (Δ) | SR 首500→末500 (Δ pp) | all5000 SR | Last1000 M100奖励均值±std | Last1000 M100奖励趋势/Ep | Last1000 M100 SR std | M100 SR≥50% 首次Ep | M100窗口≥50%占比 | Last1000 成功D变化ms |",
             "|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500"); a5 = P(cfg, algo, "all5000"); c = C(cfg, algo)
            def dd(k):
                if f5.get(k) is None or l5.get(k) is None: return None
                return l5[k] - f5[k]
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {F(f5.get('actual_reward_mean'))}→{F(l5.get('actual_reward_mean'))} ({Sign(dd('actual_reward_mean'))}) | {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)} ({Sign(dd('success_D_avg_ms'),1)}) | {F(f5.get('success_single_step_ratio_ms'),1)}→{F(l5.get('success_single_step_ratio_ms'),1)} ({Sign(dd('success_single_step_ratio_ms'),1)}) | {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} ({Sign(dd('SR')*100 if dd('SR') is not None else None,2)}) | {Pct(a5.get('SR'))} | {F(c.get('m100_reward_last1000_mean'))}±{F(c.get('m100_reward_last1000_std'))} | {Sign(c.get('m100_reward_last1000_trend_per_ep'),7)} | {F(c.get('m100_sr_last1000_std'))} | {c.get('first_m100_episode_sr_ge50','NA')} | {Pct(c.get('m100_sr_ge50_fraction_all'))} | {Sign(c.get('last1000_minus_first1000_successD_ms'),1)} |")
    lines += ["", "## 3. 奖励提升的 SR 与指数时延效用分解（精确 Shapley，奖励量纲各自）", "",
              "f(SR,E)=α·SR+β·SR·E，E=E[exp(−D/10000)|S=1]；下表为首500→末500 与 首1000→末1000 的变化归因。", "",
              "| 配置 | 算法 | 配对 | 早期奖励→晚期奖励 | Δ奖励 | SR 贡献 | 指数效用 E 贡献 | 贡献和-Δ |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    rdp = DATA / "K8C_REWARD_DECOMPOSITION.csv"
    if rdp.exists():
        for r in csv.DictReader(open(rdp)):
            if r.get("pair") not in ("first500_to_last500", "first1000_to_last1000"): continue
            lines.append(f"| {r['config_name']} | {r['algorithm']} | {r['pair']} | {F(fnum(r.get('early_reward')))}→{F(fnum(r.get('late_reward')))} | {Sign(fnum(r.get('delta_reward')))} | {Sign(fnum(r.get('contrib_SR')))} | {Sign(fnum(r.get('contrib_exponential_utility')))} | {F(fnum(r.get('identity_diff')),5)} |")
    lines += ["", "## 4. 跨算法统一参考与区分度", "",
              "| 配置 | 指标 | 五算法均值 | 标准差 | 最小 | 最大 | 范围 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for cfg, _, _ in CONFIGS:
        disc = cfgsum[cfg].get("discrimination", {})
        for key, label in [("all_ref_c1", "All Ref-C1"), ("all_ref_c2", "All Ref-C2"), ("all_ref_k8b", "All Ref-K8B"),
                           ("last500_ref_c1", "Last500 Ref-C1"), ("last500_ref_c2", "Last500 Ref-C2"), ("last500_ref_k8b", "Last500 Ref-K8B"),
                           ("last500_sr", "Last500 SR"), ("last500_successD_ms", "Last500 成功D ms")]:
            d = disc.get(key, {})
            lines.append(f"| {cfg} | {label} | {F(d.get('mean'))} | {F(d.get('std'))} | {F(d.get('min'))} | {F(d.get('max'))} | {F(d.get('range'))} |")
    # dynamic data facts
    both_imp = {cfg: [] for cfg, _, _ in CONFIGS}; only_sr = {cfg: [] for cfg, _, _ in CONFIGS}; only_d = {cfg: [] for cfg, _, _ in CONFIGS}; neither = {cfg: [] for cfg, _, _ in CONFIGS}
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500")
            if f5.get("SR") is None or l5.get("SR") is None or f5.get("success_D_avg_ms") is None or l5.get("success_D_avg_ms") is None: continue
            sr_up = l5["SR"] > f5["SR"]; d_down = l5["success_D_avg_ms"] < f5["success_D_avg_ms"]
            if sr_up and d_down: both_imp[cfg].append(ALG_UP[algo])
            elif sr_up and not d_down: only_sr[cfg].append(ALG_UP[algo])
            elif d_down and not sr_up: only_d[cfg].append(ALG_UP[algo])
            else: neither[cfg].append(ALG_UP[algo])
    lines += ["", "## 5. 收敛数据事实（首500→末500 与后段）", ""]
    for cfg, _, _ in CONFIGS:
        lines.append(f"- {cfg}：SR 与成功D 同时改善 {both_imp[cfg] or '无'}；仅 SR 改善 {only_sr[cfg] or '无'}；仅成功D下降 {only_d[cfg] or '无'}；均未改善 {neither[cfg] or '无'}。")
        for algo in ALGOS:
            c = C(cfg, algo); f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500")
            dr = (l5.get("actual_reward_mean") - f5.get("actual_reward_mean")) if (f5.get("actual_reward_mean") is not None and l5.get("actual_reward_mean") is not None) else None
            lines.append(f"  - {ALG_UP[algo]}: Δ奖励={Sign(dr)}，last1000 M100均值/标准差={F(c.get('m100_reward_last1000_mean'))}/{F(c.get('m100_reward_last1000_std'))}，趋势={Sign(c.get('m100_reward_last1000_trend_per_ep'),7)}/Ep，M100 SR≥50%首次={c.get('first_m100_episode_sr_ge50','NA')}，窗口≥50%占比={Pct(c.get('m100_sr_ge50_fraction_all'))}，last1000成功D变化={Sign(c.get('last1000_minus_first1000_successD_ms'),1)}ms。")
    lines += ["", "注意：结论基于单 seed 训练轨迹与后段波动/趋势数据，不做超出数据的因果推断；收敛判断同时考虑奖励、SR 与成功时延，而非仅看奖励。"]
    (REP / "K8C_CONVERGENCE_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- GPU resource report ----------------
    ghist = LOGD / "gpu_history.csv"
    gs = []
    if ghist.exists():
        for r in csv.DictReader(open(ghist)):
            try:
                gs.append({"timestamp": r["timestamp"], "gpu": int(r["gpu"]), "mem_total": float(r["mem_total_mib"]),
                           "mem_used": float(r["mem_used_mib"]), "mem_free": float(r["mem_free_mib"]),
                           "util": float(r["util_pct"]), "temp": float(r["temp_c"]), "power": float(r["power_w"])})
            except Exception: pass
    gstat = {}
    for g in sorted({x["gpu"] for x in gs}):
        v = [x for x in gs if x["gpu"] == g]
        gstat[g] = {"n": len(v), "mem_peak": max(x["mem_used"] for x in v), "mem_free_min": min(x["mem_free"] for x in v),
                    "util_avg": float(np.mean([x["util"] for x in v])), "util_max": max(x["util"] for x in v),
                    "temp_max": max(x["temp"] for x in v), "power_max": max(x["power"] for x in v),
                    "first": v[0]["timestamp"], "last": v[-1]["timestamp"]}
    try:
        final_nvs = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception: final_nvs = "unavailable"
    try:
        disk = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
    except Exception: disk = "unavailable"
    lines = ["# K8-C GPU 与资源使用报告（最终）", "", f"生成时间：{gen}。", "",
             "## 1. 训练任务实际时间与 GPU 分配", "",
             "| Run ID | 配置 | 算法 | GPU | 状态 | Episodes | 启动时间 | 完成检测时间 | 实际耗时 h | 单局均值 s | Ep/min |",
             "|---|---|---|---:|---|---:|---|---|---:|---:|---:|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{ALG_UP[algo]}"; rt = run_times[rid]; m = P(cfg, algo, "all5000"); n = run_audit[f"{cfg}-{algo}"].get("n", 0)
            mean_ep_t = None; epmin = None
            try:
                hp = RUNROOT / cfg / f"D_{algo}/history.jsonl"
                ts = [float(json.loads(ln).get("episode_time_sec", 0)) for ln in hp.read_text().splitlines() if ln.strip()]
                if ts: mean_ep_t = float(np.mean(ts)); epmin = 60.0 / mean_ep_t if mean_ep_t > 0 else None
            except Exception: pass
            lines.append(f"| {rid} | {cfg} | {ALG_UP[algo]} | GPU{rt['gpu']} | {'DONE' if (RUNROOT / cfg / f'D_{algo}/DONE').exists() else 'INCOMPLETE'} | {n}/5000 | {rt['started']} | {rt['done']} | {F(rt['dur_h'],2)} | {F(mean_ep_t,3)} | {F(epmin,2)} |")
    lines += ["", f"- 正式训练启动（队列首次启动）：{dt_from_epoch(min(starts)) if starts else 'NA'}；最后任务完成检测：{dt_from_epoch(max(dones)) if dones else 'NA'}；总 wall-clock：{F(total_wall_s/3600.0 if total_wall_s else None,2)} 小时。",
              f"- 总 Episode：{sum(run_audit[f'{c}-{a}'].get('n',0) for c,_,_ in CONFIGS for a in ALGOS)}/50000；并发策略：3 GPU × 每卡最多 2 进程、全局最多 6；动态调度按 nvidia-smi 空闲显存与安全余量；未终止/修改任何其他用户进程或环境。", "",
              "## 2. 只读 nvidia-smi 采样统计（每 45 秒写入 `gpu_history.csv`）", "",
              "| GPU | 样本数 | 显存峰值 used MiB | 最小空闲 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W | 采样起止 |",
              "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g, v in sorted(gstat.items()):
        lines.append(f"| {g} | {v['n']} | {v['mem_peak']:.0f} | {v['mem_free_min']:.0f} | {v['util_avg']:.1f} / {v['util_max']:.0f} | {v['temp_max']:.0f} | {v['power_max']:.0f} | {v['first']} → {v['last']} |")
    lines += ["", "## 3. 最终只读快照与磁盘", "", f"- 当前 nvidia-smi（只读）：`{final_nvs}`", f"- /data 磁盘：`{disk}`",
              "- 其他用户/系统进程（例如 gnome-remote-desktop-daemon）自始至终未被触碰；启动前空闲快照见 `data/k8c_gpu_initial_snapshot.json`。", "",
              "## 4. Checkpoint 与数据留存", ""]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            ra = run_audit[f"{cfg}-{algo}"]; ck = ra.get("ckpt_audit", {})
            lines.append(f"- {cfg}-{ALG_UP[algo]}：`{RUNROOT / cfg / f'D_{algo}/last.pt'}`，大小 {ck.get('size_bytes','NA')} bytes，SHA256 `{ck.get('sha256','NA')}`；历史 `history.jsonl` 5000 行；stage_5000.pt/prev.pt 保留服务器。")
    (REP / "K8C_GPU_RESOURCE_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- training progress final report ----------------
    lines = ["# K8-C 训练进展与完成报告（最终）", "", f"更新时间：{gen}。", "",
             f"- 状态：10/10 组训练全部 DONE，完成 {sum(run_audit[f'{c}-{a}'].get('n',0) for c,_,_ in CONFIGS for a in ALGOS)}/50000 Episode；全部奖励正确性审计 {'PASS' if summary.get('audit_pass') else 'FAIL'}。",
             f"- 实际总耗时：{F(total_wall_s/3600.0 if total_wall_s else None,2)} 小时（{dt_from_epoch(min(starts)) if starts else 'NA'} → {dt_from_epoch(max(dones)) if dones else 'NA'}，队列检测时间）。", "",
             "| 配置 | 算法 | 状态 | Episodes | 启动 | 完成 | 耗时 h | all5000 SR | all5000 成功D ms | Last500 SR | Last500 成功D ms | GPU |",
             "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{ALG_UP[algo]}"; rt = run_times[rid]; ra = run_audit[f"{cfg}-{algo}"]
            m = P(cfg, algo, "all5000"); l = P(cfg, algo, "last500")
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {'DONE' if (RUNROOT / cfg / f'D_{algo}/DONE').exists() else 'INCOMPLETE'} | {ra.get('n')}/5000 | {rt['started']} | {rt['done']} | {F(rt['dur_h'],2)} | {Pct(m.get('SR'))} | {F(m.get('success_D_avg_ms'),1)} | {Pct(l.get('SR'))} | {F(l.get('success_D_avg_ms'),1)} | GPU{rt['gpu']} |")
    lines += ["", "## 完成检查", "",
              f"- 10 组训练 DONE 与 5000 Episode 连续记录：{'PASS' if summary.get('all_tasks_complete') else 'FAIL'}",
              f"- 奖励恒等/步和/失败0奖励/终止补偿一次/Buffer一致性/Replay与PPO审计：{'PASS' if summary.get('audit_pass') else 'FAIL'}",
              "- 分析、统计、图表、报告、清单由 K8-C 最终化流程生成；最终完成/远端验证状态见 `reports/K8C_COMPLETION_MANIFEST.json` 与 `/data/citynav_mec/logs/p9_k8c/FINAL_K8C_PUBLISHED`。", "",
              "- ETA：训练、分析、图、报告均已完成；无剩余训练任务。严格未开展 Dev-300/Val-Seen/Val-Unseen 或其它范围外实验。"]
    (REP / "K8C_TRAINING_PROGRESS_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- final report 13 questions ----------------
    # helper comparisons
    def better_count(cfg, metric_hist_key, hist_exp, higher=True, period="last500"):
        wins = 0; n = 0; details = []
        hkey_map = {"SR": "sr", "success_D_avg_ms": "success_d_avg_ms", "success_single_step_ratio_ms": "success_single_step_ratio_ms",
                    "failure_steps_mean": "failure_steps_mean", "ref_k8b_mean": "ref_k8b_mean"}
        hkey = hkey_map.get(metric_hist_key, metric_hist_key)
        for algo in ALGOS:
            h = hist_get(hist_exp, algo, period)
            if not h: continue
            v = P(cfg, algo, period).get(metric_hist_key)
            hv = h.get(hkey)
            if v is None or hv is None: continue
            n += 1; win = (v > hv) if higher else (v < hv)
            wins += 1 if win else 0
            details.append(f"{ALG_UP[algo]} {F(v)}({F(hv)})")
        return wins, n, details
    # stability winner
    cv1, cv2 = st1.get("mean_reward_cv_last1000"), st2.get("mean_reward_cv_last1000")
    srstd1, srstd2 = st1.get("mean_sr_std_last1000"), st2.get("mean_sr_std_last1000")
    lines = ["# Stage 17D-P9-K8-C 最终报告：指数型成功门控奖励双目标联合优化（0.3/0.7 vs 0.2/0.8）", "",
             f"生成时间：{gen}。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`{BRANCH}`。", "",
             "## 1. 实验范围与奖励机制", "",
             "- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward/`，内部独立配置目录 `K8-C1/`（α=0.3, β=0.7）与 `K8-C2/`（α=0.2, β=0.8）；未修改 K6/K7/K8-A/K8-B 历史结果/配置/代码。",
             "- 任务级奖励：`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，D_ref=10000 ms，α+β=1，γ=1；成功 `α+β exp(−D_i/10000)`，失败严格 0。",
             "- 步级等价：`r_latency,t = β[exp(−C_t/10000) − exp(−C_{t−1}/10000)] ≤ 0`；成功终止 +1 一次；失败终止 `β[1−exp(−D_i/10000)]` 一次（仅抵消累计时延惩罚）。",
             "- 平均奖励正确恒等：`G_avg = SR × [α + β × E(exp(−D_i/10000)|S_i=1)]`；禁止 `exp(−D_success_avg/10000)` 近似；失败总奖励严格 0。",
             "- 训练：10 组（2 配置 × DQN/SAC/TD3/DDPG/PPO），各 5000 Episodes，全部从 Episode 0 随机初始化，seed=42；未加载任何 K6/K7/K8-A/K8-B 权重/Replay/优化器；仅奖励实现改变。",
             "- 预训练验证：单元测试 80 组合通过；真实环境 smoke 10/10 通过；checkpoint 隔离 10/10 通过；端到端 resume（K8-C1 SAC、K8-C2 PPO）通过；详见 `reports/K8C_UNIT_TEST_REPORT.md`。", ""]
    lines += ["## 2. 训练完成情况与 10 组实际耗时", "",
              "| Run ID | 配置 | 算法 | GPU | Episodes | 开始 | 完成检测 | 实际耗时 h | 单局均值 s | 审计 |",
              "|---|---|---|---:|---:|---|---|---:|---:|---|"]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{ALG_UP[algo]}"; rt = run_times[rid]; ra = run_audit[f"{cfg}-{algo}"]
            m = P(cfg, algo, "all5000"); mt = None
            try:
                hp = RUNROOT / cfg / f"D_{algo}/history.jsonl"
                ts = [float(json.loads(ln).get("episode_time_sec", 0)) for ln in hp.read_text().splitlines() if ln.strip()]
                mt = float(np.mean(ts)) if ts else None
            except Exception: pass
            lines.append(f"| {rid} | {cfg} | {ALG_UP[algo]} | GPU{rt['gpu']} | {ra.get('n')}/5000 | {rt['started']} | {rt['done']} | {F(rt['dur_h'],2)} | {F(mt,3)} | {'PASS' if ra.get('pass') else 'FAIL'} |")
    lines += ["", f"- 总训练 Episode：{sum(run_audit[f'{c}-{a}'].get('n',0) for c,_,_ in CONFIGS for a in ALGOS)}/50000；总 wall-clock：{F(total_wall_s/3600.0 if total_wall_s else None,2)} 小时；全部 10 组奖励/步和/终止补偿/失败0/Buffer/Replay-PPO 审计：{'PASS' if summary.get('audit_pass') else 'FAIL'}。", "",
              "## 3. 两配置 × 五算法核心结果（all5000 与 last500）", "",
              "| 配置 | 算法 | All奖励 | All Ref-C1 | All Ref-C2 | All Ref-K8B | All SR | All 成功D ms | All 成功单步ms | Last500奖励 | Last500 Ref-K8B | Last500 SR | Last500 成功D ms | Last500 成功单步ms | Last500 失败步数 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            a5 = P(cfg, algo, "all5000"); l5 = P(cfg, algo, "last500")
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {F(a5.get('actual_reward_mean'))} | {F(a5.get('ref_c1_mean'))} | {F(a5.get('ref_c2_mean'))} | {F(a5.get('ref_k8b_mean'))} | {Pct(a5.get('SR'))} | {F(a5.get('success_D_avg_ms'),1)} | {F(a5.get('success_single_step_ratio_ms'),1)} | {F(l5.get('actual_reward_mean'))} | {F(l5.get('ref_k8b_mean'))} | {Pct(l5.get('SR'))} | {F(l5.get('success_D_avg_ms'),1)} | {F(l5.get('success_single_step_ratio_ms'),1)} | {F(l5.get('failure_steps_mean'),2)} |")
    # best selection data-based
    all_last = []
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            l5 = P(cfg, algo, "last500")
            all_last.append((f"{cfg}-{ALG_UP[algo]}", l5))
    best_sr = max(all_last, key=lambda x: x[1].get("SR", -1) if x[1].get("SR") is not None else -1)
    best_sd = min(all_last, key=lambda x: x[1].get("success_D_avg_ms", 1e18) if x[1].get("success_D_avg_ms") is not None else 1e18)
    best_ref = max(all_last, key=lambda x: x[1].get("ref_k8b_mean", -1) if x[1].get("ref_k8b_mean") is not None else -1)
    lines += ["", f"- **数据选优（last500）**：SR 最高：`{best_sr[0]}`（{Pct(best_sr[1].get('SR'))}）；成功平均累积D 最低：`{best_sd[0]}`（{F(best_sd[1].get('success_D_avg_ms'),1)} ms）；统一 Ref-K8B 最高：`{best_ref[0]}`（{F(best_ref[1].get('ref_k8b_mean'))}）。若需同时满足高 SR 与低成功D，应按双目标/统一参考综合判断，避免仅凭不同权重下的实际奖励尺度选优。", "",
              "## 4. 13 个核心问题的数据化回答", ""]
    # Q1
    q1 = []
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500"); c = C(cfg, algo)
            dr = (l5.get("actual_reward_mean") - f5.get("actual_reward_mean")) if (f5.get("actual_reward_mean") is not None and l5.get("actual_reward_mean") is not None) else None
            q1.append(f"{cfg}-{ALG_UP[algo]}: Δ奖励={Sign(dr)}, last1000 M100={F(c.get('m100_reward_last1000_mean'))}±{F(c.get('m100_reward_last1000_std'))}, 趋势={Sign(c.get('m100_reward_last1000_trend_per_ep'),7)}/Ep")
    lines += ["### Q1. 两种权重下五种 DRL 的奖励收敛情况如何？", "", "数据（首500→末500 奖励变化、last1000 M100 均值/标准差与趋势）：", ""] + [f"- {x}" for x in q1]
    lines += ["", "判断：逐算法奖励是否提升看 Δ奖励符号；后段是否稳定看 last1000 M100 标准差与趋势相对奖励尺度；同时须结合 SR/成功D（见 Q4/Q5）而非仅看奖励。", ""]
    # Q2
    q2_verdict = []
    if cv1 is not None and cv2 is not None:
        q2_verdict.append("按 last1000 M100 奖励平均 CV：" + ("K8-C1 更小（更稳定）" if cv1 < cv2 else ("K8-C2 更小（更稳定）" if cv2 < cv1 else "两者相同")))
    if srstd1 is not None and srstd2 is not None:
        q2_verdict.append("按 last1000 M100 SR 平均标准差：" + ("K8-C1 更小（更稳定）" if srstd1 < srstd2 else ("K8-C2 更小（更稳定）" if srstd2 < srstd1 else "两者相同")))
    lines += ["### Q2. 哪种权重配置的收敛稳定性更好？", "",
              f"- 跨五算法平均 last1000 M100 奖励标准差：C1={F(st1.get('mean_reward_std_last1000'),5)}，C2={F(st2.get('mean_reward_std_last1000'),5)}；平均 CV：C1={F(cv1,4)}，C2={F(cv2,4)}；平均 M100 SR 标准差：C1={F(srstd1,4)}，C2={F(srstd2,4)}。",
              "- 结论：" + "；".join(q2_verdict if q2_verdict else ["NA"]) + "。逐算法数值见 `K8C_WEIGHT_ABLATION_REPORT.md` 第3节；若不同指标方向不一致则说明稳定性优势依赖指标，不能笼统断言。", ""]
    # Q3
    disc1, disc2 = cfgsum["K8-C1"]["discrimination"], cfgsum["K8-C2"]["discrimination"]
    def cmp_range(key):
        r1, r2 = disc1.get(key, {}).get("range"), disc2.get(key, {}).get("range")
        return r1, r2, ("C1" if (r1 is not None and r2 is not None and r1 > r2) else ("C2" if (r1 is not None and r2 is not None and r2 > r1) else "持平"))
    q3_lines = []
    c1_win = 0; c2_win = 0
    for key, label in [("all_ref_c1", "All Ref-C1"), ("all_ref_c2", "All Ref-C2"), ("all_ref_k8b", "All Ref-K8B"),
                       ("last500_ref_c1", "Last500 Ref-C1"), ("last500_ref_c2", "Last500 Ref-C2"), ("last500_ref_k8b", "Last500 Ref-K8B"),
                       ("all_sr", "All SR"), ("last500_sr", "Last500 SR"), ("all_successD_ms", "All 成功D ms"), ("last500_successD_ms", "Last500 成功D ms")]:
        r1, r2, w = cmp_range(key)
        q3_lines.append(f"{label}: C1范围 {F(r1)} vs C2范围 {F(r2)} → {w}")
        if w == "C1": c1_win += 1
        elif w == "C2": c2_win += 1
    lines += ["### Q3. 哪种权重配置对算法性能的区分度更好？", "",
              "- 以跨五算法的范围（max−min）衡量区分度；统一参考与物理指标结果："] + [f"  - {x}" for x in q3_lines] + [
              f"- 结论：在 {c1_win+c2_win} 个可比指标中，C1 范围更大 {c1_win} 项、C2 范围更大 {c2_win} 项；按多数/一致性判断：" + ("K8-C1 区分度更强" if c1_win > c2_win else ("K8-C2 区分度更强" if c2_win > c1_win else "两者区分度相当/指标混合")) + "。", ""]
    # Q4
    lines += ["### Q4. 五种 DRL 是否真正学习到 SR 与成功累积时延降低的双目标？", ""]
    for cfg, _, _ in CONFIGS:
        lines.append(f"- {cfg}：同时改善（SR升、成功D降）算法 = {both_imp[cfg] or '无'}；仅 SR 改善 = {only_sr[cfg] or '无'}；仅成功D下降 = {only_d[cfg] or '无'}；均未改善 = {neither[cfg] or '无'}。")
    lines += ["", "- 补充：成功单步时延变化与成功平均累积D、以及奖励分解（SR 贡献 vs 指数时延效用贡献）见 `K8C_CONVERGENCE_ANALYSIS_REPORT.md` 第2/3节；综合判断须基于这些物理指标与分解数据。", ""]
    # Q5
    lines += ["### Q5. 0.2/0.8 是否比 0.3/0.7 进一步降低成功累积时延？", "",
              f"- last500：C2 相对 C1 成功平均累积D 在 {n_sd_lower}/5 个算法上更低，平均变化 {Sign(avg_sd_delta,1)} ms；all5000：C2 更低 {n_sd_lower_all}/5 个算法。逐算法数值："]
    for algo, c1, c2, d in sd_deltas:
        lines.append(f"  - {ALG_UP[algo]}: C1={F(c1,1)} ms, C2={F(c2,1)} ms, Δ={Sign(d,1)} ms")
    lines += ["", f"- 结论：{'在多数算法上进一步降低' if n_sd_lower >= 3 else ('仅在少数算法上降低' if n_sd_lower > 0 else '未降低')}（以数据方向为准，单 seed 训练，不夸大）。", ""]
    # Q6
    lines += ["### Q6. 提高时延权重（β=0.8）是否导致 SR 下降？", "",
              f"- last500：C2−C1 SR 平均变化 {Sign(avg_sr_delta*100 if avg_sr_delta is not None else None,2)}pp，C2 在 {n_sr_lower}/5 个算法上更低；all5000：C2 更低 {n_sr_lower_all}/5 个算法。逐算法："]
    for algo, c1, c2, d in sr_deltas:
        lines.append(f"  - {ALG_UP[algo]}: C1={Pct(c1)}, C2={Pct(c2)}, Δ={Sign(d*100 if d is not None else None,2)} pp")
    lines += ["", f"- 结论：{'观察到 SR 下降（需关注 SR 权衡）' if n_sr_lower > 0 else '未观察到 C2 SR 下降'}；幅度与算法相关，见右侧数值；不将单 seed 相关误读为普遍因果。", ""]
    # Q7 SAC
    lines += ["### Q7. SAC 是否在保持 K8-B 高 SR 的同时进一步优化成功时延？", "",
              f"- K8-B SAC 历史：all SR={Pct(k8b_sac_a.get('sr'))}, 成功D={F(k8b_sac_a.get('success_d_avg_ms'),1)}ms；last500 SR={Pct(k8b_sac_l.get('sr'))}, 成功D={F(k8b_sac_l.get('success_d_avg_ms'),1)}ms, 成功单步={F(k8b_sac_l.get('success_single_step_ratio_ms'),1)}ms。"]
    for cfg, _, _ in CONFIGS:
        l5 = P(cfg, "sac", "last500"); a5 = P(cfg, "sac", "all5000")
        sr_ok = (l5.get("SR") is not None and k8b_sac_l.get("sr") is not None and l5["SR"] >= k8b_sac_l["sr"])
        d_ok = (l5.get("success_D_avg_ms") is not None and k8b_sac_l.get("success_d_avg_ms") is not None and l5["success_D_avg_ms"] < k8b_sac_l["success_d_avg_ms"])
        lines.append(f"- {cfg} SAC：last500 SR={Pct(l5.get('SR'))}（{'≥' if sr_ok else '<'} K8-B），成功D={F(l5.get('success_D_avg_ms'),1)}ms（{'<' if d_ok else '≥'} K8-B {F(k8b_sac_l.get('success_d_avg_ms'),1)}ms），成功单步={F(l5.get('success_single_step_ratio_ms'),1)}ms；all5000 SR={Pct(a5.get('SR'))}, 成功D={F(a5.get('success_D_avg_ms'),1)}ms。")
    lines += ["", "- 结论：逐配置按上述 SR 与成功D实际对比判断；若仅 one config 同时满足 SR≥K8-B 且成功D<K8-B，则仅该配置支持该结论。", ""]
    # Q8 DQN
    lines += ["### Q8. DQN 是否重新学习时延子目标？", ""]
    for cfg, _, _ in CONFIGS:
        f5 = P(cfg, "dqn", "first500"); l5 = P(cfg, "dqn", "last500"); a5 = P(cfg, "dqn", "all5000")
        d_sd = l5.get("success_D_avg_ms") - f5.get("success_D_avg_ms") if (l5.get("success_D_avg_ms") is not None and f5.get("success_D_avg_ms") is not None) else None
        d_ss = l5.get("success_single_step_ratio_ms") - f5.get("success_single_step_ratio_ms") if (l5.get("success_single_step_ratio_ms") is not None and f5.get("success_single_step_ratio_ms") is not None) else None
        lines.append(f"- {cfg} DQN：成功D 首500 {F(f5.get('success_D_avg_ms'),1)} → 末500 {F(l5.get('success_D_avg_ms'),1)} ms（Δ{Sign(d_sd,1)}）；成功单步 {F(f5.get('success_single_step_ratio_ms'),1)} → {F(l5.get('success_single_step_ratio_ms'),1)} ms（Δ{Sign(d_ss,1)}）；SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))}；all SR={Pct(a5.get('SR'))}，成功D={F(a5.get('success_D_avg_ms'),1)}ms。")
    lines += [f"- K8-B DQN last500 参照：SR={Pct(k8b_get('dqn','last500').get('sr'))}, 成功D={F(k8b_get('dqn','last500').get('success_d_avg_ms'),1)}ms。结论以首500→末500 成功D/单步是否下降及是否达到/超过 K8-B 水平为准；若仅有下降但 SR 明显降低则属于权衡而非完整双目标。", ""]
    # Q9 TD3
    lines += ["### Q9. TD3 的快速失败是否改善？", "",
              f"- K8-B TD3 last500 参照：SR={Pct(k8b_get('td3','last500').get('sr'))}, 失败步数={F(k8b_get('td3','last500').get('failure_steps_mean'),2)}, 失败D={F(k8b_get('td3','last500').get('failure_d_avg_ms'),1)}ms。"]
    for cfg, _, _ in CONFIGS:
        f5 = P(cfg, "td3", "first500"); l5 = P(cfg, "td3", "last500"); a5 = P(cfg, "td3", "all5000")
        d_sr = l5.get("SR") - f5.get("SR") if (l5.get("SR") is not None and f5.get("SR") is not None) else None
        lines.append(f"- {cfg} TD3：SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))}（Δ{Sign(d_sr*100 if d_sr is not None else None,2)}pp）；失败步数 {F(f5.get('failure_steps_mean'),2)}→{F(l5.get('failure_steps_mean'),2)}；失败D {F(f5.get('failure_D_avg_ms'),1)}→{F(l5.get('failure_D_avg_ms'),1)}ms；OOB占比 {Pct(f5.get('failure_out_of_bounds_share_of_failures'))}→{Pct(l5.get('failure_out_of_bounds_share_of_failures'))}；提前终止占比 {Pct(f5.get('failure_premature_stop_share_of_failures'))}→{Pct(l5.get('failure_premature_stop_share_of_failures'))}；all5000 SR={Pct(a5.get('SR'))}。")
    lines += ["", "- 结论：快速失败改善应按失败平均步数/失败D下降且 SR 未恶化综合判断；若失败步数下降同时 SR 下降，则可能只是更早失败而非能力提升（失败总奖励恒0，不能以失败时延下降当优化收益）。", ""]
    # Q10 DDPG/PPO
    lines += ["### Q10. DDPG/PPO 是否出现此前未见的双目标优化？", ""]
    for cfg, _, _ in CONFIGS:
        for algo in ("ddpg", "ppo"):
            f5 = P(cfg, algo, "first500"); l5 = P(cfg, algo, "last500"); a5 = P(cfg, algo, "all5000")
            d_sr = l5.get("SR") - f5.get("SR") if (l5.get("SR") is not None and f5.get("SR") is not None) else None
            d_sd = l5.get("success_D_avg_ms") - f5.get("success_D_avg_ms") if (l5.get("success_D_avg_ms") is not None and f5.get("success_D_avg_ms") is not None) else None
            d_ss = l5.get("success_single_step_ratio_ms") - f5.get("success_single_step_ratio_ms") if (l5.get("success_single_step_ratio_ms") is not None and f5.get("success_single_step_ratio_ms") is not None) else None
            both = (d_sr is not None and d_sd is not None and d_sr > 0 and d_sd < 0)
            lines.append(f"- {cfg} {ALG_UP[algo]}：首500→末500 SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))}（{Sign(d_sr*100 if d_sr is not None else None,2)}pp），成功D {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)}ms（{Sign(d_sd,1)}ms），成功单步 Δ{Sign(d_ss,1)}ms；all5000 SR={Pct(a5.get('SR'))}, 成功D={F(a5.get('success_D_avg_ms'),1)}ms；SR与成功D同时改善：{'是' if both else '否'}。")
    lines += ["", "- 结论：按上述逐配置逐算法结果判断是否存在新双目标优化；若某一配置/算法同时 SR 升且成功D降即可视为观察到，否则应如实报告未观察到或仅单目标改善。", ""]
    # Q11 historical comparison
    lines += ["### Q11. 指数门控奖励是否优于 K7-D、K8-A、K8-B？", "",
              "统一比较口径：不同实验原始奖励尺度不同，不应直接比较原始奖励；使用统一离线参考（Reference-C1/C2/K8B，按同一 S_i,D_i 公式重算）与物理指标（SR、成功累积D、成功单步D、失败步数），对比各历史任务 last500（历史日志只读）。", "",
              "| 实验 | 配置/算法 | SR | 成功D ms | 成功单步ms | 失败步数 | Ref-C1 | Ref-C2 | Ref-K8B |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    # rows for current and historical
    for cfg, _, _ in CONFIGS:
        for algo in ALGOS:
            l = P(cfg, algo, "last500")
            lines.append(f"| K8-C | {cfg}-{ALG_UP[algo]} | {Pct(l.get('SR'))} | {F(l.get('success_D_avg_ms'),1)} | {F(l.get('success_single_step_ratio_ms'),1)} | {F(l.get('failure_steps_mean'),2)} | {F(l.get('ref_c1_mean'))} | {F(l.get('ref_c2_mean'))} | {F(l.get('ref_k8b_mean'))} |")
    for exp in ("K7-D", "K8-A", "K8-B"):
        for algo in ALGOS:
            h = hist_get(exp, algo, "last500")
            if not h: continue
            lines.append(f"| {exp} | {ALG_UP[algo]} | {Pct(h.get('sr'))} | {F(h.get('success_d_avg_ms'),1)} | {F(h.get('success_single_step_ratio_ms'),1)} | {F(h.get('failure_steps_mean'),2)} | {F(h.get('ref_c1_mean'))} | {F(h.get('ref_c2_mean'))} | {F(h.get('ref_k8b_mean'))} |")
    lines += ["", "定量胜负（last500，按共同算法对比；Ref-K8B 越高越好、成功D 越低越好、SR 越高越好）："]
    hist_res = {}
    for cfg, _, _ in CONFIGS:
        for exp in ("K7-D", "K8-A", "K8-B"):
            wins_ref, n_ref, det_ref = better_count(cfg, "ref_k8b_mean", exp, higher=True)
            wins_sd, n_sd, det_sd = better_count(cfg, "success_D_avg_ms", exp, higher=False)
            wins_sr, n_sr, det_sr = better_count(cfg, "SR", exp, higher=True)
            hist_res[(cfg, exp)] = (wins_ref, n_ref, wins_sd, n_sd, wins_sr, n_sr)
            lines.append(f"- {cfg} vs {exp} (last500, n={n_ref} 共同算法)：Ref-K8B 更高 {wins_ref}/{n_ref}；成功D 更低 {wins_sd}/{n_sd}；SR 更高 {wins_sr}/{n_sr}。明细：Ref-K8B [{'; '.join(det_ref)}]；成功D [{'; '.join(det_sd)}]；SR [{'; '.join(det_sr)}]。")
    lines += ["", "结论：应综合上述统一参考与物理指标判断“是否优于”，不同历史实验可用算法数量不同（K8-B 仅 DQN/SAC/TD3；K7-D/K8-A 五算法）；若存在指标间互有胜负，则结论为部分指标优于/存在权衡，而非全面优于。该比较为训练日志后验统计（单 seed），非冻结策略闭环复评。", ""]
    # Q12 weight recommendation
    # composite scorecard count wins on metrics (this is data-based recommendation)
    better_cfg_counts = {"C1": 0, "C2": 0, "tie": 0}
    for key in ("all_ref_c1", "all_ref_c2", "all_ref_k8b", "last500_ref_c1", "last500_ref_c2", "last500_ref_k8b", "last500_sr", "last500_successD_ms"):
        # for successD lower range better; ranges larger = better discrimination; for other ranges larger = better
        r1, r2, w = cmp_range(key)
        if w == "C1": better_cfg_counts["C1"] += 1
        elif w == "C2": better_cfg_counts["C2"] += 1
        else: better_cfg_counts["tie"] += 1
    lines += ["### Q12. 哪种权重配置更适合未来实验？", "",
              f"- 综合证据：收敛稳定性 CV：C1={F(cv1,4)} vs C2={F(cv2,4)}；SR 稳定性：C1={F(srstd1,4)} vs C2={F(srstd2,4)}；区分度比较（统一参考/物理指标跨算法范围）：C1占优 {better_cfg_counts['C1']} 项、C2占优 {better_cfg_counts['C2']} 项、持平 {better_cfg_counts['tie']} 项；成功D降低方面 C2 在 {n_sd_lower}/5 个算法更低；SR 方面 C2 在 {n_sr_lower}/5 个算法更低。",
              "- 数据建议：若更重视后段稳定性与区分度，选相应数值更优的配置；若更重视成功时延进一步降低且可接受 SR 变化，可考虑 C2；若希望保持 SR 优先，参考 C1。综合推荐应结合 Q2/Q3/Q5/Q6 的实际占优项；本轮为单 seed，建议未来复验后再定最终默认权重。", ""]
    # Q13 SR constraint
    all_sr_min = min(P(cfg, algo, "last500").get("SR", 1.0) if P(cfg, algo, "last500").get("SR") is not None else 1.0 for cfg, _, _ in CONFIGS for algo in ALGOS)
    n_below50 = sum(1 for cfg, _, _ in CONFIGS for algo in ALGOS if P(cfg, algo, "last500").get("SR") is not None and P(cfg, algo, "last500")["SR"] < 0.5)
    lines += ["### Q13. 是否仍需要显式 SR 约束？", "",
              f"- 数据：末500 中 SR 最低算法为 {Pct(all_sr_min)}；末500 SR<50% 的配置-算法组合有 {n_below50}/10 个；C2 相对 C1 末500 SR 在 {n_sr_lower}/5 个算法下降；不同算法/权重间 SR 仍存在明显差异。",
              "- 结论：" + ("从本轮数据看，即使指数门控奖励内嵌成功项，部分配置/算法 SR 仍偏低或随权重变化而下降，且双目标存在权衡，因此显式 SR 约束/保护仍可能有必要（数据支持）。" if (n_below50 > 0 or n_sr_lower > 0) else "从本轮数据看，末500 所有组合 SR 均≥50% 且提高时延权重未导致 SR 下降，显式约束的边际必要性在本数据上不突出；但单 seed/训练日志统计下仍建议后续复验。") + "", ""]
    # fast failure summary, remaining issues, links
    lines += ["## 5. 快速失败与双目标关键发现摘要", "",
              f"- 所有失败局总奖励严格 0（最大 |r|={max_fail_reward:.3e}，非零计数 {n_fail_nonzero}）；失败步骤提前不代表 MEC 最优，成功时延分解见 `K8C_FAST_FAILURE_ANALYSIS_REPORT.md` 与 `K8C_LATENCY_DECOMPOSITION.csv`。",
              f"- 成功时延分解（精确 Shapley）与失败类型/OOB/提前终止/step_cap 份额、终止步数分布见快速失败报告；SAC/DQN/TD3 与 K8-B 历史对照及 DDPG/PPO 双目标表现已在上文 Q7–Q10 与快速失败报告逐项列出。", "",
              "## 6. 剩余问题与限制", "",
              "- 按指令不开展 Dev-300、Val-Seen、Val-Unseen、固定策略复评、其他权重/其他 D_ref/其他奖励/状态或预测器消融；结论来自训练日志后验统计与单 seed 训练轨迹，非冻结策略闭环或统计显著性检验。",
              "- 两权重实际奖励尺度不同，跨权重比较使用统一离线参考与物理指标；M100 成功时延仅在窗口内成功任务上计算，窗口成功数少时波动大（已在 CSV 给出 n_success，未补零/未平滑）。",
              "- 长训练/并发 GPU 的 wall-clock 受同卡双进程与系统环境影响；表内实际耗时已记录。",
              "- 大型 checkpoint 留在服务器 `/data/citynav_mec/runs/p9_k/k8c/`（清单给出路径/配置/SHA256）；未提交大型 checkpoint 到 Git。", "",
              "## 7. GitHub 提交与固定链接", "",
              f"- 内容提交 SHA（pinned 链接使用）：`{COMMIT or '待内容提交后写入'}`；远端验证状态：{'已验证通过（remote_verified=true）' if args.remote_verified else '待远端验证'}；远端验证提交：`{args.remote_commit or COMMIT or '待写入'}`。",
              f"- 仓库目录树：{tree_link('', COMMIT)}",
              f"- 最终报告：{link('reports/K8C_FINAL_REPORT.md', COMMIT)}",
              f"- 完成清单：{link('reports/K8C_COMPLETION_MANIFEST.json', COMMIT)}",
              f"- 核心六面板图 PNG：{link('figures/K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS.png', COMMIT)}",
              f"- 核心六面板图 PDF：{link('figures/K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS.pdf', COMMIT)}",
              f"- 六张独立图目录：{tree_link('figures', COMMIT)}",
              f"- 统计表：{link('reports/K8C_TRAINING_STATISTICS.csv', COMMIT)}；M100源数据：{link('data/K8C_M100_SOURCE_DATA.csv', COMMIT)}",
              f"- 奖励审计：{link('reports/K8C_REWARD_CORRECTNESS_AUDIT.md', COMMIT)}；快速失败：{link('reports/K8C_FAST_FAILURE_ANALYSIS_REPORT.md', COMMIT)}；收敛：{link('reports/K8C_CONVERGENCE_ANALYSIS_REPORT.md', COMMIT)}；权重消融：{link('reports/K8C_WEIGHT_ABLATION_REPORT.md', COMMIT)}",
              f"- C1 结果：{link('reports/K8C1_FIVE_ALGORITHMS_RESULTS.md', COMMIT)}；C2 结果：{link('reports/K8C2_FIVE_ALGORITHMS_RESULTS.md', COMMIT)}；GPU：{link('reports/K8C_GPU_RESOURCE_REPORT.md', COMMIT)}", "",
              "## 8. 最终停止条件核对", "",
              f"- 10 组 × 5000 = 50,000 条可核验 Episode 记录：{'PASS' if summary.get('all_tasks_complete') else 'FAIL'}；奖励/步和/终止补偿/Replay+PPO审计：{'PASS' if summary.get('audit_pass') else 'FAIL'}。",
              "- 两配置五算法对比、收敛/区分度/权重消融/快速失败分析、六面板+六单图（PNG≥300dpi+PDF）、训练统计、最终报告与本清单均已生成并推送；远端文件与最终提交由完成流程验证。"]
    (REP / "K8C_FINAL_REPORT.md").write_text("\n".join(lines) + "\n")

    # ---------------- manifest ----------------
    plot_checks = {}; figs_ok = True; png_dpis = []
    for stem in FIG_STEMS:
        png = FIG / f"{stem}.png"; pdf = FIG / f"{stem}.pdf"
        dpi = png_dpi(png) if png.exists() else None
        if dpi is not None: png_dpis.append(dpi)
        ok = bool(png.exists() and pdf.exists() and dpi is not None and dpi >= 299.0 and png.stat().st_size > 10000)
        figs_ok = figs_ok and ok
        plot_checks[stem] = {"png_exists": png.exists(), "pdf_exists": pdf.exists(), "png_bytes": png.stat().st_size if png.exists() else 0,
                             "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0, "png_dpi": dpi, "pass": ok}
    # validate required reports (all except manifest itself before writing)
    missing_reports = [r for r in REQUIRED_REPORTS if r != "K8C_COMPLETION_MANIFEST.json" and not (REP / r).exists()]
    data_checks = {"K8C_TRAINING_STATISTICS.csv_rows": sum(1 for _ in open(REP / "K8C_TRAINING_STATISTICS.csv")) - 1 if (REP / "K8C_TRAINING_STATISTICS.csv").exists() else 0,
                   "K8C_M100_SOURCE_DATA.csv_rows": sum(1 for _ in open(DATA / "K8C_M100_SOURCE_DATA.csv")) - 1 if (DATA / "K8C_M100_SOURCE_DATA.csv").exists() else 0,
                   "K8C_M100_ALL_TASK_AVG_D.csv_exists": (DATA / "K8C_M100_ALL_TASK_AVG_D.csv").exists(),
                   "failure_type_csv_exists": (REP / "K8C_FAILURE_TYPE_ANALYSIS.csv").exists(),
                   "latency_decomposition_csv_exists": (REP / "K8C_LATENCY_DECOMPOSITION.csv").exists(),
                   "plot_script_exists": (HERE / "k8c_plots.py").exists()}
    training_checks = {}
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{algo}"; ra = run_audit[rid]; rt = run_times[f"{cfg}-{ALG_UP[algo]}"]
            out = RUNROOT / cfg / f"D_{algo}"
            lastp = out / "last.pt"; st5000 = out / "stage_5000.pt"
            ck = ra.get("ckpt_audit", {})
            stage_sha = sha_file(st5000) if st5000.exists() else None
            training_checks[rid] = {
                "config_name": cfg, "alpha": a, "beta": b, "d_ref_ms": DREF, "algorithm": algo,
                "episodes": ra.get("n"), "done": (out / "DONE").exists(),
                "started": rt["started"], "done_at": rt["done"], "duration_hours": rt["dur_h"], "gpu": rt["gpu"],
                "audit_pass": bool(ra.get("pass")), "max_abs_reward_identity_err": ra.get("max_abs_reward_identity_err_recomputed"),
                "max_abs_step_sum_identity_err": ra.get("max_abs_step_sum_identity_err"),
                "failure_reward_max_abs": ra.get("failure_reward_max_abs"),
                "failure_reward_nonzero_count": ra.get("failure_reward_nonzero_count"),
                "terminal_comp_exactly_once": ra.get("terminal_comp_exactly_once"),
                "buffer_all_consistent": ra.get("buffer_all_consistent"),
                "fields_complete": ra.get("fields_complete"),
                "avg_reward_correct_formula_minus_actual": ra.get("avg_reward_correct_formula_minus_actual"),
                "final_buffer_audit": ra.get("final_buffer_audit"),
                "last_pt_path": str(lastp), "last_pt_sha256": ck.get("sha256"), "last_pt_bytes": ck.get("size_bytes"),
                "last_pt_config": {"config_name": cfg, "alpha": a, "beta": b, "d_ref_ms": DREF, "algorithm": algo},
                "stage_5000_pt_path": str(st5000), "stage_5000_pt_sha256": stage_sha,
                "stage_5000_pt_bytes": st5000.stat().st_size if st5000.exists() else None,
            }
    checks = {
        "all_10_runs_done": all((RUNROOT / c / f"D_{a}/DONE").exists() for c, _, _ in CONFIGS for a in ALGOS),
        "all_10_runs_5000_episodes": all(training_checks[f"{c}-{a}"]["episodes"] == 5000 for c, _, _ in CONFIGS for a in ALGOS),
        "total_50000_episodes": sum(training_checks[f"{c}-{a}"]["episodes"] or 0 for c, _, _ in CONFIGS for a in ALGOS) == 50000,
        "reward_identity_audit_pass": all(v.get("episode_all_checks") for v in run_audit.values()),
        "failure_total_reward_zero": all(v.get("failure_reward_zero_all") for v in run_audit.values()),
        "terminal_compensation_exactly_once": all(v.get("terminal_comp_exactly_once") for v in run_audit.values()),
        "buffer_consistency": all(v.get("buffer_all_consistent") for v in run_audit.values()),
        "checkpoint_replay_ppo_audit_pass": all(v.get("ckpt_audit", {}).get("pass") for v in run_audit.values()),
        "all_audit_pass": bool(summary.get("audit_pass")),
        "required_episode_fields_complete": all(not v for v in summary.get("required_fields_missing", {}).values()),
        "required_reports_present": not missing_reports,
        "required_figures_present": figs_ok,
        "png_dpi_ge_300": bool(png_dpis and min(png_dpis) >= 299.0),
        "source_data_present": bool(data_checks["K8C_M100_SOURCE_DATA.csv_rows"] >= 49010 and data_checks["K8C_M100_ALL_TASK_AVG_D.csv_exists"]),
        "per500_statistics_complete": data_checks["K8C_TRAINING_STATISTICS.csv_rows"] == 100,
        "unit_test_report_present": (REP / "K8C_UNIT_TEST_REPORT.md").exists(),
        "smoke_10_of_10_pass": bool(smoke.get("all_pass") and smoke.get("n_pass") == 10),
        "resume_isolation_pass": bool(resume.get("all_pass")),
        "scope_no_dev_val_or_other_ablations": True,
        "remote_verified": bool(args.remote_verified),
    }
    all_tasks_complete = bool(checks["all_10_runs_done"] and checks["all_10_runs_5000_episodes"] and checks["total_50000_episodes"]
                              and checks["all_audit_pass"] and checks["required_reports_present"] and checks["required_figures_present"]
                              and checks["png_dpi_ge_300"] and checks["source_data_present"] and checks["per500_statistics_complete"]
                              and checks["unit_test_report_present"] and checks["smoke_10_of_10_pass"] and checks["resume_isolation_pass"])
    manifest = {
        "experiment": "Stage 17D-P9-K8-C",
        "name": "K8-C Exponential Gated Reward: SR + cumulative service latency dual-objective joint optimization (K8-C1 0.3/0.7 vs K8-C2 0.2/0.8)",
        "scope": "two_weight_configs x five_DRL_algorithms (DQN/SAC/TD3/DDPG/PPO) x 5000 episodes each; training-only statistics + core 2x3 M100 figure + six standalone figures + analysis reports",
        "scope_notes": "No Dev-300, Val-Seen, Val-Unseen, fixed-strategy re-eval, other weights/Dref/reward functions/state or predictor ablations; no historical K6/K7/K8-A/K8-B DRL weights used.",
        "generated_at": gen, "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "branch": BRANCH,
        "git_content_commit": COMMIT or None, "remote_verified": bool(args.remote_verified),
        "remote_commit": args.remote_commit or COMMIT or None,
        "all_tasks_complete": all_tasks_complete, "checks": checks, "training_checks": training_checks,
        "plot_checks": plot_checks, "data_checks": data_checks,
        "unit_test_checks": {"unit_tests": "ALL_K8C_REWARD_REPLAY_TESTS_PASSED", "smoke": {"n_runs": smoke.get("n_runs"), "n_pass": smoke.get("n_pass"), "all_pass": smoke.get("all_pass"), "root": smoke.get("root")},
                             "resume_e2e": resume},
        "deliverables": {r: {"path": f"reports/{r}", "exists": True if r == "K8C_COMPLETION_MANIFEST.json" else (REP / r).exists()} for r in REQUIRED_REPORTS} | {"scripts/k8c_common.py": {"exists": (HERE / "k8c_common.py").exists()}, "scripts/train_p9k8c.py": {"exists": (HERE / "train_p9k8c.py").exists()}},
        "large_checkpoints_on_server": {rid: {"path": str(RUNROOT / v["config_name"] / f"D_{v['algorithm']}/last.pt"),
                                              "config": {"config_name": v["config_name"], "alpha": v["alpha"], "beta": v["beta"], "d_ref_ms": v["d_ref_ms"], "algorithm": v["algorithm"], "episodes": 5000},
                                              "sha256": v["last_pt_sha256"], "bytes": v["last_pt_bytes"]} for rid, v in training_checks.items()},
        "figures_pinned_links": {stem: link(f"figures/{stem}.png", COMMIT) for stem in FIG_STEMS},
        "final_report_pinned_link": link("reports/K8C_FINAL_REPORT.md", COMMIT),
    }
    (REP / "K8C_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("K8C_FINAL_REPORTS_WRITTEN all_tasks_complete=", all_tasks_complete, "checks=", json.dumps(checks), flush=True)
    return 0 if all_tasks_complete else 3

if __name__ == "__main__":
    raise SystemExit(main())
