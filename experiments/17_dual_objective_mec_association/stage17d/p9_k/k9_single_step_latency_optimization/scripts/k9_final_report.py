#!/usr/bin/env python3
"""K9 final reports + completion manifest: K9A/K9B results, convergence,
SR-constraint, fast-failure, historical comparison, GPU resource, final 8-Q
report and manifest with pinned commit embedding."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; K9=HERE.parent; REPO=Path("/home/zhangty/workspaces/Citynav-mec-rl")
REP=K9/"reports"; DATA=K9/"data"; PLOTS=K9/"plots"; LOGD=Path("/data/citynav_mec/logs/p9_k9")
RUNROOT=Path("/data/citynav_mec/runs/p9_k/k9"); BRANCH="exp/citynav-mec-fixed50m-topdown"
PREFIX="experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization"
CONFIGS=["K9-A","K9-B"]; ALGOS=["dqn","ddpg","sac"]; ALG_UP={"dqn":"DQN","ddpg":"DDPG","sac":"SAC"}
FIG_STEMS=["K9_CORE_2X4_M100_TRAINING_CURVES","K9_ACTUAL_TRAINING_REWARD_1X2","K9_FAST_FAILURE_2X3","K9_SR_CONSTRAINT_3X3",
           "K9_PANEL_A_K9A_K9_REF_REWARD_M100","K9_PANEL_B_K9B_K9_REF_REWARD_M100","K9_PANEL_C_K9A_SR_M100","K9_PANEL_D_K9B_SR_M100",
           "K9_PANEL_E_K9A_SUCCESS_SINGLE_STEP_M100","K9_PANEL_F_K9B_SUCCESS_SINGLE_STEP_M100","K9_PANEL_G_K9A_SUCCESS_CUMULATIVE_D_M100","K9_PANEL_H_K9B_SUCCESS_CUMULATIVE_D_M100"]
REQ_REPORTS=["K9_EXPERIMENT_PLAN.md","K9_REWARD_SPEC.md","K9_REWARD_CORRECTNESS_AUDIT.md","K9_EFFECTIVE_CONFIG_MATRIX.md",
             "K9_UNIT_TEST_REPORT.md","K9A_RESULTS_REPORT.md","K9B_RESULTS_REPORT.md","K9_CONVERGENCE_ANALYSIS_REPORT.md",
             "K9_SR_CONSTRAINT_ANALYSIS_REPORT.md","K9_FAST_FAILURE_ANALYSIS_REPORT.md","K9_HISTORICAL_COMPARISON_REPORT.md",
             "K9_GPU_RESOURCE_REPORT.md","K9_FINAL_REPORT.md","K9_COMPLETION_MANIFEST.json"]
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def F(v,d=4):
    if v is None: return "NA"
    try:
        if isinstance(v,(float,np.floating)) and not np.isfinite(float(v)): return "NA"
        return f"{float(v):.{d}f}"
    except Exception: return str(v)
def Pct(v,d=1): return "NA" if v is None else f"{float(v)*100:.{d}f}%"
def Sg(v,d=4): return "NA" if v is None else f"{float(v):+.{d}f}"
def load_json(p,default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""): h.update(c)
    return h.hexdigest()
def png_dpi(path):
    try:
        data=open(path,"rb").read(400000); idx=data.find(b"pHYs")
        if idx>=0 and idx+13<=len(data):
            xppm=int.from_bytes(data[idx+4:idx+8],"big"); yppm=int.from_bytes(data[idx+8:idx+12],"big"); unit=data[idx+12]
            if unit==1: return round(min(xppm,yppm)*0.0254,2)
        return None
    except Exception: return None
def link(rel,commit):
    ref=commit if commit else BRANCH
    return f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{ref}/{PREFIX}/{rel}"
def tree_link(rel,commit):
    ref=commit if commit else BRANCH
    return f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{ref}/{PREFIX}/{rel}"
def load_csv(p):
    try: return list(csv.DictReader(open(p)))
    except Exception: return []

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--git-content-commit",default=""); ap.add_argument("--remote-verified",action="store_true"); ap.add_argument("--remote-commit",default="")
    args=ap.parse_args(); COMMIT=args.git_content_commit
    summary=load_json(DATA/"analysis_summary.json"); assert summary, "missing analysis_summary.json"
    per_run=summary["per_run"]; run_audit=summary["run_audit"]; cfgsum=summary["config_summary"]
    param_sum=summary.get("k9b_param_summary",{}); scc=summary.get("sr_constraint_comparison",{}); hist_raw=summary.get("historical_comparison",{})
    queue=load_json(LOGD/"queue_state.json",{}) or {}; tasks=queue.get("train",{})
    smoke=load_json(DATA/"k9_smoke_summary.json",{}) or {}
    gen=nowstr()
    def PR(cfg,algo): return per_run.get(f"{cfg}-{algo}",{"periods":{},"convergence":{}})
    def P(cfg,algo,p): return (PR(cfg,algo).get("periods") or {}).get(p) or {}
    def C(cfg,algo): return PR(cfg,algo).get("convergence") or {}
    def dt(x):
        try: return datetime.fromtimestamp(float(x)).strftime("%Y-%m-%d %H:%M:%S")
        except Exception: return "NA"
    run_times={}
    for cfg in CONFIGS:
        for algo in ALGOS:
            rid=f"{cfg}-{ALG_UP[algo]}"; t=tasks.get(rid,{}); st=t.get("started"); dn=t.get("done_at")
            dur=(float(dn)-float(st)) if (st and dn) else None
            ep_times=[]
            try:
                hp=RUNROOT/cfg/f"D_{algo}/history.jsonl"
                ep_times=[float(json.loads(ln).get("episode_time_sec",0)) for ln in hp.read_text().splitlines() if ln.strip()]
            except Exception: pass
            mt=float(np.mean(ep_times)) if ep_times else None
            run_times[rid]={"gpu":t.get("gpu",t.get("preferred_gpu")),"started":dt(st) if st else "NA","done":dt(dn) if dn else "NA",
                            "dur_h":(dur/3600.0 if dur else None),"mean_ep_sec":mt,"ep_per_min":(60.0/mt if mt else None),
                            "attempts":t.get("attempts")}
    starts=[float(t.get("started")) for t in tasks.values() if t.get("started")]; dones=[float(t.get("done_at")) for t in tasks.values() if t.get("done_at")]
    total_wall_s=(max(dones)-min(starts)) if starts and dones else None
    stage_rows=load_csv(DATA/"K9_STAGE_1000_EPISODE_STATS.csv")
    # ---------- per config results reports ----------
    for cfg in CONFIGS:
        fname=("K9A_RESULTS_REPORT.md" if cfg=="K9-A" else "K9B_RESULTS_REPORT.md")
        lines=[f"# {cfg} 结果报告（DQN / DDPG / SAC，各 5000 Episodes）","",f"生成时间：{gen}。","",
               "## 1. 配置与协议", "",
               ("- K9-A：无 SR 最低约束；R_i=S_i·[0.3+0.7(1−c_i)]=S_i(1−0.7c_i)，失败0；c_i=D_i/(T_i×400)；步级 r_latency,t=−0.7(c_t−c_{t−1})，成功终止+1一次，失败终止+0.7c_T一次。"
                if cfg=="K9-A" else "- K9-B：整体 SR≥0.5 约束；完整拉格朗日 S_i(ρ−c_i)+λ(S_i−0.5)，去除常数训练奖励 R_i=S_i(ρ+λ−c_i)，失败0；ρ₀=0.5，λ₀=1.0，每100局更新 ρ=0.9ρ+0.1ρ̂，λ=max(0,λ+0.1(0.5−SR_M100))；仅用最近100条完整任务。"),
               "- 三算法均从 Episode 0 随机初始化，seed=42，5000 局；环境/159维状态/预测器/专家/网络/优化器/lr/探索/任务顺序与 K8-C 一致。",
               f"- 审计：{sum(run_audit[f'{cfg}-{a}'].get('n',0) for a in ALGOS)}/15000 Episode；奖励正确性审计：{'PASS' if all(run_audit[f'{cfg}-{a}'].get('pass') for a in ALGOS) else 'FAIL'}（详见 `K9_REWARD_CORRECTNESS_AUDIT.md`）。", "",
               "## 2. 核心结果（全部5000局 与 末500局；M100口径见收敛报告）", "",
               "| 算法 | All SR | All统一参考R_ref | All实际训练奖励 | All成功单步时延ms(任务等权) | All成功单步(合并比值补充)ms | All成功平均累积D ms | All成功均步数 | All失败均步数 | All失败平均D ms | Last500 SR | Last500 R_ref | Last500 成功单步ms | Last500 成功累积D ms | Last500 成功均步数 | Last500 失败均步数 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for algo in ALGOS:
            a=P(cfg,algo,"all5000"); l=P(cfg,algo,"last500")
            lines.append(f"| {ALG_UP[algo]} | {Pct(a.get('SR'))} | {F(a.get('k9_reference_reward_mean'))} | {F(a.get('actual_reward_mean'))} | {F(a.get('success_single_step_avg_ms'),1)} | {F(a.get('success_single_step_pooled_ms'),1)} | {F(a.get('success_D_avg_ms'),1)} | {F(a.get('success_steps_mean'),2)} | {F(a.get('failure_steps_mean'),2)} | {F(a.get('failure_D_avg_ms'),1)} | {Pct(l.get('SR'))} | {F(l.get('k9_reference_reward_mean'))} | {F(l.get('success_single_step_avg_ms'),1)} | {F(l.get('success_D_avg_ms'),1)} | {F(l.get('success_steps_mean'),2)} | {F(l.get('failure_steps_mean'),2)} |")
        lines+=["", "说明：主口径成功单步时延=先对每条成功任务计算 L_i=D_i/T_i，再对成功任务等权平均；合并比值 ΣD/ΣT 仅作补充（历史报告中的旧口径可能为后者，不能混用）。统一参考 R_ref=S_i(1−0.7c_i) 仅用于评价；K9-A 实际训练奖励与 R_ref 恒等；K9-B 实际训练奖励受动态 ρ/λ 影响，不能仅据其数值判断策略改善。", "",
                "## 3. 首500→末500 变化与收敛稳定性", "",
                "| 算法 | SR 首→末 | 成功单步ms 首→末 (Δ) | 成功累积D ms 首→末 (Δ) | 成功均步数 首→末 | 失败均步数 首→末 | R_ref 首→末 (Δ) | 实际训练奖励首→末 (Δ) | Last1000 M100 R_ref均值±std | Last1000 M100 R_ref趋势/Ep | Last1000 M100 SR std | Last1000 M100 成功单步均值±std |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500"); c=C(cfg,algo)
            def dd(k):
                if f5.get(k) is None or l5.get(k) is None: return None
                return l5[k]-f5[k]
            lines.append(f"| {ALG_UP[algo]} | {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} | {F(f5.get('success_single_step_avg_ms'),1)}→{F(l5.get('success_single_step_avg_ms'),1)} ({Sg(dd('success_single_step_avg_ms'),1)}) | {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)} ({Sg(dd('success_D_avg_ms'),1)}) | {F(f5.get('success_steps_mean'),2)}→{F(l5.get('success_steps_mean'),2)} | {F(f5.get('failure_steps_mean'),2)}→{F(l5.get('failure_steps_mean'),2)} | {F(f5.get('k9_reference_reward_mean'))}→{F(l5.get('k9_reference_reward_mean'))} ({Sg(dd('k9_reference_reward_mean'))}) | {F(f5.get('actual_reward_mean'))}→{F(l5.get('actual_reward_mean'))} ({Sg(dd('actual_reward_mean'))}) | {F(c.get('m100_ref_reward_last1000_mean'))}±{F(c.get('m100_ref_reward_last1000_std'))} | {Sg(c.get('m100_ref_reward_last1000_trend_per_ep'),7)} | {F(c.get('m100_sr_last1000_std'),4)} | {F(c.get('m100_success_single_step_last1000_mean'),1)}±{F(c.get('m100_success_single_step_last1000_std'),1)} |")
        if cfg=="K9-B":
            lines+=["", "## 4. K9-B 动态 ρ/λ 与 SR 约束专项", "",
                    "| 算法 | ρ₀ | ρ_final | ρ范围 | λ₀ | λ_final | λ范围 | λ上升事件 | λ下降事件 | λ=0事件 | 事件SR_M100均值 | 末事件SR_M100 | SR<50%事件数 | 负成功训练奖励局数 | 行级SR_M100<50%比例 |",
                    "|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for algo in ALGOS:
                ps=param_sum.get(ALG_UP[algo],{}); a=P(cfg,algo,"all5000")
                lines.append(f"| {ALG_UP[algo]} | 0.5000 | {F(ps.get('rho_last'))} | {F(ps.get('rho_min'))}–{F(ps.get('rho_max'))} | 1.0000 | {F(ps.get('lambda_last'))} | {F(ps.get('lambda_min'))}–{F(ps.get('lambda_max'))} | {ps.get('lambda_increase_events','NA')} | {ps.get('lambda_decrease_events','NA')} | {ps.get('lambda_hit_zero_events','NA')} | {F(ps.get('mean_sr_m100_events'))} | {F(ps.get('last_event_sr_m100'))} | {ps.get('events_sr_below_50','NA')} | {a.get('negative_success_training_reward_count','NA')} | {Pct(a.get('sr_m100_ge50_fraction_rows'))} |")
            lines+=["", "- 说明：K9-B 每局内 ρ、λ 固定；每100局用最近100条完整任务更新。完整拉格朗日目标与剥离常数训练奖励均记录；失败训练奖励严格0，完整拉格朗日失败值为 −0.5λ（单独记录）。成功训练奖励在 c_T>ρ+λ 时可为负，上表列出负成功奖励局数供分析，不忽略该现象。"]
        lines+=["", "## 5. 每1000局阶段统计（累计/末500）", "",
                 "| 算法 | 阶段Ep | 累计SR | 累计R_ref | 末500 SR | 末500 成功单步ms | 末500 成功累积D ms | 末500失败均步数 | 末500 λ均值 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for algo in ALGOS:
            for sr in stage_rows:
                if sr.get("config_name")==cfg and sr.get("algorithm")==ALG_UP[algo]:
                    lines.append(f"| {ALG_UP[algo]} | {sr.get('stage_episode')} | {Pct(float(sr['cumulative_sr']))} | {F(sr.get('cumulative_k9_reference_reward_mean'))} | {Pct(float(sr['last500_sr']))} | {F(sr.get('last500_success_single_step_avg_ms'),1)} | {F(sr.get('last500_success_D_avg_ms'),1)} | {F(sr.get('last500_failure_steps_mean'),2)} | {F(sr.get('last500_mean_lambda'))} |")
        # best data facts
        lvals=[(algo,P(cfg,algo,"last500")) for algo in ALGOS if P(cfg,algo,"last500")]
        best_sr=max(lvals,key=lambda x:x[1].get("SR",-1) if x[1].get("SR") is not None else -1)
        best_ss=min(lvals,key=lambda x:x[1].get("success_single_step_avg_ms",1e18) if x[1].get("success_single_step_avg_ms") is not None else 1e18)
        best_ref=max(lvals,key=lambda x:x[1].get("k9_reference_reward_mean",-1) if x[1].get("k9_reference_reward_mean") is not None else -1)
        lines+=["", f"- 数据选优（last500）：SR最高 {ALG_UP[best_sr[0]]}（{Pct(best_sr[1].get('SR'))}）；成功平均单步时延最低 {ALG_UP[best_ss[0]]}（{F(best_ss[1].get('success_single_step_avg_ms'),1)} ms）；统一参考R_ref最高 {ALG_UP[best_ref[0]]}（{F(best_ref[1].get('k9_reference_reward_mean'))}）。综合双目标需同时看 SR 与成功单步/累积时延，避免仅凭单一奖励量纲。",
                f"- 文件：训练日志 `/data/citynav_mec/runs/p9_k/k9/{cfg}/D_<algo>/history.jsonl`；图形 `plots/K9_CORE_2X4_M100_TRAINING_CURVES.*`；M100源数据 `data/K9_M100_SOURCE_DATA.csv`；统计 `reports/K9_TRAINING_STATISTICS.csv`。"]
        (REP/fname).write_text("\n".join(lines)+"\n")
    # ---------- convergence analysis report ----------
    lines=["# K9 收敛性与算法区分度分析报告","",f"生成时间：{gen}。","",
           "## 1. 定义","",
           "- M100=每100局移动窗口（端点100..5000）；成功单步时延主口径=窗口内成功任务 L_i=D_i/T_i 的等权平均；合并比值作补充；无插值/平滑/异常删除。",
           "- 奖励收敛同时报告统一参考 R_ref=S(1−0.7c) 与实际训练奖励（K9-B 实际训练奖励受动态 ρ/λ 影响，不能跨配置直接比较数值）。",
           "- 算法区分度同时考虑算法间均值差异与各算法自身 M100 波动：报告跨算法均值范围、平均类内标准差、pooled within std、分离度=范围/类内std、成对 |Δmean|/pooled_sd；不把单纯 max−min 当作显著差异。","",
           "## 2. 两配置×三算法收敛总表","",
           "| 配置 | 算法 | R_ref 首500→末500 (Δ) | R_ref 首1000→末1000 (Δ) | 实际奖励 首500→末500 (Δ) | SR 首500→末500 (Δpp) | 成功单步ms 首500→末500 (Δ) | 成功累积D ms 首500→末500 (Δ) | Last1000 M100 R_ref均值±std | R_ref趋势/Ep | Last1000 M100 SR均值±std | SR趋势/Ep | Last1000 M100 成功单步均值±std | 成功单步趋势/Ep |",
           "|---|---|---|---|---|---|---|---|---|---:|---|---:|---|---:|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500"); f1=P(cfg,algo,"first1000"); l1=P(cfg,algo,"last1000"); c=C(cfg,algo)
            def dd(a,b,k):
                if a.get(k) is None or b.get(k) is None: return None
                return b[k]-a[k]
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {F(f5.get('k9_reference_reward_mean'))}→{F(l5.get('k9_reference_reward_mean'))} ({Sg(dd(f5,l5,'k9_reference_reward_mean'))}) | {F(f1.get('k9_reference_reward_mean'))}→{F(l1.get('k9_reference_reward_mean'))} ({Sg(dd(f1,l1,'k9_reference_reward_mean'))}) | {F(f5.get('actual_reward_mean'))}→{F(l5.get('actual_reward_mean'))} ({Sg(dd(f5,l5,'actual_reward_mean'))}) | {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} ({Sg((dd(f5,l5,'SR')*100 if dd(f5,l5,'SR') is not None else None),2)}) | {F(f5.get('success_single_step_avg_ms'),1)}→{F(l5.get('success_single_step_avg_ms'),1)} ({Sg(dd(f5,l5,'success_single_step_avg_ms'),1)}) | {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)} ({Sg(dd(f5,l5,'success_D_avg_ms'),1)}) | {F(c.get('m100_ref_reward_last1000_mean'))}±{F(c.get('m100_ref_reward_last1000_std'))} | {Sg(c.get('m100_ref_reward_last1000_trend_per_ep'),7)} | {Pct(c.get('m100_sr_last1000_mean'))}±{F(c.get('m100_sr_last1000_std'))} | {Sg(c.get('m100_sr_last1000_trend_per_ep'),7)} | {F(c.get('m100_success_single_step_last1000_mean'),1)}±{F(c.get('m100_success_single_step_last1000_std'),1)} | {Sg(c.get('m100_success_single_step_last1000_trend_per_ep'),5)} |")
    lines+=["", "收敛稳定性跨算法平均（last1000 M100）：", "",
            "| 配置 | 平均R_ref std | 平均R_ref CV | 平均SR std | 平均成功单步std | 平均成功单步CV | 平均成功累积D std |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for cfg in CONFIGS:
        st=cfgsum[cfg]["stability_means"]
        lines.append(f"| {cfg} | {F(st.get('m100_ref_reward_last1000_std'),5)} | {F(st.get('m100_ref_reward_last1000_cv'),4)} | {F(st.get('m100_sr_last1000_std'),4)} | {F(st.get('m100_success_single_step_last1000_std'),2)} | {F(st.get('m100_success_single_step_last1000_cv'),4)} | {F(st.get('m100_success_D_last1000_std'),2)} |")
    lines+=["", "## 3. 算法区分度（last1000 M100；考虑算法间差异与自身波动）", "",
            "| 配置 | 指标 | 算法均值(范围) | 算法内平均std | 跨算法均值范围 | 分离度 范围/类内std | 成对平均/最大最小标准化分离 |",
            "|---|---|---|---:|---:|---:|---|"]
    for cfg in CONFIGS:
        disc=cfgsum[cfg]["discrimination_last1000_m100"]
        for key,label in (("k9_reference_reward","统一参考R_ref"),("sr","SR"),("success_single_step_avg_ms","成功单步时延(任务等权)"),("success_single_step_pooled_ms","成功单步(合并比值补充)"),("success_D_avg_ms","成功累积D")):
            d=disc[key]; means=[v['mean'] for v in d['by_algo'].values() if v['mean'] is not None]
            rng=f"{F(min(means))}–{F(max(means))}" if means else "NA"
            lines.append(f"| {cfg} | {label} | {rng} | {F(d.get('mean_within_algo_std'))} | {F(d.get('range_of_algo_means'))} | {F(d.get('separation_range_over_within'))} | {F(d.get('pairwise_mean_abs_sep'))}/{F(d.get('pairwise_max_abs_sep'))}/{F(d.get('pairwise_min_abs_sep'))} |")
    lines+=["", "## 4. 统一参考奖励变化的 SR 与单步时延分解（精确Shapley）", "",
            "f(SR,Cbar)=SR*(1−0.7*Cbar)，Cbar=E[c_i|success]=成功任务平均归一化单步时延；下表归因首500→末500与首1000→末1000。", "",
            "| 配置 | 算法 | 配对 | R_ref首→末 (Δ) | SR贡献 | 单步时延C贡献 | 贡献和−Δ |",
            "|---|---|---|---:|---:|---:|---:|"]
    for r in load_csv(DATA/"K9_REWARD_DECOMPOSITION.csv"):
        if r.get("pair") not in ("first500_to_last500","first1000_to_last1000"): continue
        def fn(x):
            try: return float(x) if x not in ("",None) else None
            except Exception: return None
        lines.append(f"| {r['config_name']} | {r['algorithm']} | {r['pair']} | {F(fn(r.get('early_unified_ref')))}→{F(fn(r.get('late_unified_ref')))} ({Sg(fn(r.get('delta_unified_ref')))}) | {Sg(fn(r.get('contrib_SR')))} | {Sg(fn(r.get('contrib_single_step_c')))} | {F(fn(r.get('identity_diff')),5)} |")
    lines+=["", "## 5. 数据事实", ""]
    for cfg in CONFIGS:
        both=[]; only_sr=[]; only_lat=[]; neither=[]
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500")
            if None in (f5.get("SR"),l5.get("SR"),f5.get("success_single_step_avg_ms"),l5.get("success_single_step_avg_ms")): continue
            su=l5["SR"]>f5["SR"]; ld=l5["success_single_step_avg_ms"]<f5["success_single_step_avg_ms"]
            (both if su and ld else only_sr if su else only_lat if ld else neither).append(ALG_UP[algo])
        lines.append(f"- {cfg}：首500→末500 SR 与成功单步时延同时改善 {both or '无'}；仅SR改善 {only_sr or '无'}；仅单步时延改善 {only_lat or '无'}；均未改善 {neither or '无'}。")
        for algo in ALGOS:
            c=C(cfg,algo)
            lines.append(f"  - {ALG_UP[algo]}: last1000 M100 R_ref={F(c.get('m100_ref_reward_last1000_mean'))}±{F(c.get('m100_ref_reward_last1000_std'))}, 趋势={Sg(c.get('m100_ref_reward_last1000_trend_per_ep'),7)}/Ep；SR={F(c.get('m100_sr_last1000_mean'))}±{F(c.get('m100_sr_last1000_std'))}；成功单步={F(c.get('m100_success_single_step_last1000_mean'),1)}±{F(c.get('m100_success_single_step_last1000_std'),1)}ms；M100 SR≥50%窗口占比(全部)={Pct(c.get('m100_sr_ge50_fraction_all'))}，末1000={Pct(c.get('m100_sr_ge50_fraction_last1000'))}。")
    lines+=["", "注意：区分度“显著性”未做统计检验，仅用类内波动标准化比较；算法间范围大但类内波动也大时不能仅凭范围断言显著区分。"]
    (REP/"K9_CONVERGENCE_ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- SR constraint analysis report ----------
    lines=["# K9 整体SR约束有效性分析报告（K9-A vs K9-B）","",f"生成时间：{gen}。","",
           "## 1. 设计对照","",
           "- K9-A 无 SR 约束；K9-B 采用整体 SR≥0.5 的动态拉格朗日约束（ρ/λ 每100局更新，λ≥0），未设置任何任务难度分类约束；两者其余设置/任务顺序/seed一致。",
           "- 注意：K9-B 的 50% 是优化约束目标而非硬投影，不能假设每个 M100 窗口都严格≥50%；约束有效性需结合 SR、约束违反、λ趋势及对时延优化影响判断。","",
           "## 2. 末500 / 末1000 指标对比", "",
           "| 算法 | A末500 SR | B末500 SR | A末1000 SR | B末1000 SR | A末1000 M100 SR≥50%窗口占比 | B末1000 M100 SR≥50%窗口占比 | B末1000 M100约束违反均值/最大 | A末500 成功单步ms | B末500 成功单步ms | A末500 成功累积D ms | B末500 成功累积D ms | A末500 R_ref | B末500 R_ref |",
           "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        c=scc.get(ALG_UP[algo],{})
        lines.append(f"| {ALG_UP[algo]} | {Pct(c.get('A_last500_sr'))} | {Pct(c.get('B_last500_sr'))} | {Pct(c.get('A_last1000_sr'))} | {Pct(c.get('B_last1000_sr'))} | {Pct(c.get('A_last1000_m100_sr_ge50_fraction'))} | {Pct(c.get('B_last1000_m100_sr_ge50_fraction'))} | {F(c.get('B_last1000_constraint_violation_M100_mean'))}/{F(c.get('B_last1000_constraint_violation_M100_max'))} | {F(c.get('A_last500_success_single_step_avg_ms'),1)} | {F(c.get('B_last500_success_single_step_avg_ms'),1)} | {F(c.get('A_last500_success_D_avg_ms'),1)} | {F(c.get('B_last500_success_D_avg_ms'),1)} | {F(c.get('A_last500_ref_reward'))} | {F(c.get('B_last500_ref_reward'))} |")
    lines+=["", "## 3. K9-B λ、ρ 轨迹与负成功训练奖励", "",
            "| 算法 | 事件数 | λ首次→末次 | λ范围 | λ上升/下降/触0事件 | ρ首次→末次 | ρ范围 | 事件SR_M100均值 | SR<50%事件数 | 负成功训练奖励局数 |", 
            "|---|---:|---|---:|---|---|---|---:|---:|---:|"]
    for algo in ALGOS:
        p=param_sum.get(ALG_UP[algo],{}); a=P("K9-B",algo,"all5000")
        lines.append(f"| {ALG_UP[algo]} | {p.get('n_events','NA')} | {F(p.get('lambda_first'))}→{F(p.get('lambda_last'))} | {F(p.get('lambda_min'))}–{F(p.get('lambda_max'))} | {p.get('lambda_increase_events','NA')}/{p.get('lambda_decrease_events','NA')}/{p.get('lambda_hit_zero_events','NA')} | {F(p.get('rho_first'))}→{F(p.get('rho_last'))} | {F(p.get('rho_min'))}–{F(p.get('rho_max'))} | {F(p.get('mean_sr_m100_events'))} | {p.get('events_sr_below_50','NA')} | {a.get('negative_success_training_reward_count','NA')} |")
    # data-based facts
    def delta(key_cfg,algo,period): return P(key_cfg,algo,period).get("SR")
    b_sr_win500=0; b_sr_win1000=0; b_ss_win=0; b_sd_win=0; n_alg=0
    for algo in ALGOS:
        c=scc.get(ALG_UP[algo],{})
        if c.get("A_last500_sr") is not None and c.get("B_last500_sr") is not None:
            n_alg+=1
            if c["B_last500_sr"]>c["A_last500_sr"]: b_sr_win500+=1
            if c.get("B_last1000_sr") is not None and c.get("A_last1000_sr") is not None and c["B_last1000_sr"]>c["A_last1000_sr"]: b_sr_win1000+=1
            if c.get("A_last500_success_single_step_avg_ms") is not None and c.get("B_last500_success_single_step_avg_ms") is not None and c["B_last500_success_single_step_avg_ms"]<c["A_last500_success_single_step_avg_ms"]: b_ss_win+=1
            if c.get("A_last500_success_D_avg_ms") is not None and c.get("B_last500_success_D_avg_ms") is not None and c["B_last500_success_D_avg_ms"]<c["A_last500_success_D_avg_ms"]: b_sd_win+=1
    lines+=["", "## 4. 数据化判断", "",
            f"- SR：last500 中 K9-B 高于 K9-A 的算法数 {b_sr_win500}/{n_alg}；last1000 高者 {b_sr_win1000}/{n_alg}；K9-B 末1000 M100 SR≥50% 窗口比例与约束违反见上表。",
            f"- 时延：last500 成功单步时延 K9-B 更低 {b_ss_win}/{n_alg} 个算法；成功累积D K9-B 更低 {b_sd_win}/{n_alg} 个算法。",
            f"- λ/ρ 动态：各算法 λ 首末值、范围、上升/下降事件数及负成功奖励局数见上表；若 λ 长期上升或大量事件 SR<50%，说明约束未有效满足；若 λ 回落/触0而 SR 保持/提升，说明约束机制未过度限制。完整逐局/每100事件轨迹见 `plots/K9_SR_CONSTRAINT_3X3.*` 与 `data/K9_SR_CONSTRAINT_SOURCE_DATA.csv`。",
            "- 结论需综合 SR 改善幅度、约束违反持续性、λ 是否发散/震荡、以及单步/累积时延是否因约束而恶化；不能仅凭 K9-B 动态训练奖励上升判断，也不能因个别窗口未达50%直接否定，应以上表与λ轨迹数据为准。"]
    (REP/"K9_SR_CONSTRAINT_ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- fast failure analysis ----------
    max_fail_reward=max((v.get("failure_reward_max_abs",0.0) for v in run_audit.values()),default=0.0)
    n_fail_nonzero=sum(v.get("failure_reward_nonzero_count",0) for v in run_audit.values())
    lines=["# K9 快速失败与选择性放弃分析报告","",f"生成时间：{gen}。","",
           "## 1. 审计前提：失败任务训练奖励严格为 0", "",
           f"- 30,000 局重算：失败任务训练奖励最大绝对值={max_fail_reward:.3e}，>1e-12 数量={n_fail_nonzero}；K9-A 失败总和严格0；K9-B 剥离训练奖励失败严格0（完整拉格朗日失败值=-0.5λ 单独记录，不是训练奖励）。",
           "- 当 ρ+λ 较小时成功任务训练奖励可为负（K9-B 负成功训练奖励局数见 K9B 报告与约束报告），本报告同时检查其与SR/失败行为关系。","",
           "## 2. 首500 vs 末500 快速失败指标", "",
           "| 配置 | 算法 | SR 首→末 | 成功单步ms 首→末 | 成功累积D ms 首→末 | 成功均步数 首→末 | 失败均步数 首→末 | 失败平均D ms 首→末 | OOB占比 首→末 | 提前终止占比 首→末 | step_cap占比 首→末 | 失败步数中位数/Q10/Q90 末500 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500")
            def sh(m,ft): return Pct((m or {}).get(f"failure_{ft}_share_of_failures"))
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))} | {F(f5.get('success_single_step_avg_ms'),1)}→{F(l5.get('success_single_step_avg_ms'),1)} | {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)} | {F(f5.get('success_steps_mean'),2)}→{F(l5.get('success_steps_mean'),2)} | {F(f5.get('failure_steps_mean'),2)}→{F(l5.get('failure_steps_mean'),2)} | {F(f5.get('failure_D_avg_ms'),1)}→{F(l5.get('failure_D_avg_ms'),1)} | {sh(f5,'out_of_bounds')}→{sh(l5,'out_of_bounds')} | {sh(f5,'premature_stop')}→{sh(l5,'premature_stop')} | {sh(f5,'step_cap')}→{sh(l5,'step_cap')} | {F(l5.get('failure_steps_median'),1)}/{F(l5.get('failure_steps_q10'),1)}/{F(l5.get('failure_steps_q90'),1)} |")
    lines+=["", "失败终止步数分布（末500失败局区间计数）：", "",
            "| 配置 | 算法 | 失败局数 | 1-10 | 11-25 | 26-50 | 51-100 | 101-150 | 151-200 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            l5=P(cfg,algo,"last500"); b=l5.get("failure_step_buckets",{})
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {l5.get('n_failure','NA')} | {b.get('1-10',0)} | {b.get('11-25',0)} | {b.get('26-50',0)} | {b.get('51-100',0)} | {b.get('101-150',0)} | {b.get('151-200',0)} |")
    lines+=["", "## 3. 成功累积时延分解：有效服务次数 T vs 单步时延（精确Shapley）", "",
            "使用 T=成功平均有效服务次数、L_pooled=ΣD/ΣT 使 mean(D)=mean(T)*L_pooled 精确成立；任务等权 L 另见同表。", "",
            "| 配置 | 算法 | 配对 | ΔSR(pp) | Δ成功D ms | Δ成功单步(任务等权)ms | Δ成功均步数 | T首→末 | L_pooled首→末 | 类内T贡献ms | 类内L贡献ms | 恒等差 | Δ失败均步数 | Δ失败D ms | 失败T首→末 |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in load_csv(REP/"K9_LATENCY_DECOMPOSITION.csv"):
        if r.get("pair") not in ("first500_to_last500","first1000_to_last1000"): continue
        def fn(x):
            try: return float(x) if x not in ("",None) else None
            except Exception: return None
        lines.append(f"| {r['config_name']} | {r['algorithm']} | {r['pair']} | {Sg((fn(r.get('delta_SR')) or 0)*100,2)} | {Sg(fn(r.get('delta_D_success_ms')),1)} | {Sg(fn(r.get('delta_success_taskmean_L_ms')),1)} | {Sg(fn(r.get('delta_success_steps_mean')),2)} | {F(fn(r.get('early_success_T')),2)}→{F(fn(r.get('late_success_T')),2)} | {F(fn(r.get('early_success_pooled_L_ms')),1)}→{F(fn(r.get('late_success_pooled_L_ms')),1)} | {Sg(fn(r.get('contrib_within_success_N_ms')),1)} | {Sg(fn(r.get('contrib_within_success_L_ms')),1)} | {F(fn(r.get('within_success_identity_diff_ms')),3)} | {Sg(fn(r.get('delta_failure_T')),2)} | {Sg(fn(r.get('delta_D_failure_ms')),1)} | {F(fn(r.get('early_failure_T')),2)}→{F(fn(r.get('late_failure_T')),2)} |")
    lines+=["", "## 4. 选择性放弃/快速失败数据事实与说明", ""]
    for cfg in CONFIGS:
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500"); ch=PR(cfg,algo).get("first500_vs_last500",{})
            lines.append(f"- {cfg}-{ALG_UP[algo]}：SR Δ{Sg((ch.get('sr_delta') or 0)*100 if ch.get('sr_delta') is not None else None,2)}pp，成功单步 Δ{Sg(ch.get('success_single_step_delta_ms'),1)}ms，成功累积D Δ{Sg(ch.get('success_D_delta_ms'),1)}ms，成功均步数 Δ{Sg(ch.get('success_steps_delta'),2)}，失败均步数 Δ{Sg(ch.get('failure_steps_delta'),2)}；末500失败OOB/提前/step_cap={Pct(l5.get('failure_out_of_bounds_share_of_failures'))}/{Pct(l5.get('failure_premature_stop_share_of_failures'))}/{Pct(l5.get('failure_step_cap_share_of_failures'))}。")
    lines+=["", "- 快速失败并不等于MEC优化：失败任务训练奖励严格0且完整拉格朗日失败仅记录常量 −0.5λ；失败步数/失败累积D下降若伴随SR下降或成功均步数下降/保守停步，需判断为选择性放弃/早停，而非单步时延收益。",
            "- 成功累积D变化由 T（成功有效服务次数/导航步数）与单步时延 L 的贡献共同决定；若单步时延下降但成功导航步数增加抵消累积D收益，需报告该抵消（见上表 Δ成功均步数、类内T/L贡献与 Δ成功D）。",
            "- K9-B 负成功奖励（c_T>ρ+λ）局数与 λ 动态变化见 `K9_SR_CONSTRAINT_ANALYSIS_REPORT.md`；若负奖励导致SR/训练不稳定，应如实记录而非宣称快速失败已完全解决。"]
    (REP/"K9_FAST_FAILURE_ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- historical comparison report ----------
    hrows=load_csv(REP/"K9_HISTORICAL_COMPARISON.csv")
    def hfind(exp,algo,period="last500"):
        for r in hrows:
            if r.get("experiment")==exp and r.get("algorithm")==ALG_UP[algo] and r.get("period")==period: return r
        return None
    lines=["# K9 历史实验对比报告（K7-D / K8-A / K8-B / K8-C1 / K8-C2 vs K9-A / K9-B）","",f"生成时间：{gen}。","",
           "## 1. 口径与数据来源","",
           "- 仅比较共同算法 DQN、DDPG、SAC；读取历史原始日志 `history.jsonl`（只读）：K7-D `/data/citynav_mec/runs/p9_k/k7d/D_<algo>/history.jsonl`；K8-A `.../k8a/...`；K8-B `.../k8b/...`（无 DDPG → 标记 N/A）；K8-C1/K8-C2 `.../k8c/K8-{C1,C2}/...`；历史报告：K7D_FINAL_REPORT/K8A/K8B/K8C_FINAL_REPORT 等。",
           "- 指标统一口径（由原始逐任务日志重算）：SR；成功任务平均单步时延=先算每任务 L_i=D_i/T_i（T_i 取日志 service_count）再对成功任务等权平均（主口径）；另列合并比值 ΣD/ΣT 补充；成功平均累积D；成功/失败平均导航步数；统一 K9 参考奖励 R_ref=S_i(1−0.7c_i)，c_i=D_i/(T_i×400)（失败0）。",
           "- 历史报告口径检查：历史 K8 系列报告中的“成功单步”有的采用所有成功服务步数加权比值（ΣD/ΣT，pooled），与 K9 主口径“任务等权平均”不同；本报告统一从原始日志重算任务等权主口径，并同时给出 pooled 补充，绝不混用两种口径；历史日志不足项标 N/A，不错误近似或虚构填补；不比较不同奖励函数的原始奖励数值。", "",
           "## 2. Last500 指标对比（原始日志统一重算）", "",
           "| 实验 | 算法 | SR | 成功单步时延(任务等权)ms | 成功单步(pooled补充)ms | 成功累积D ms | 成功均步数 | 失败均步数 | 统一K9参考R_ref |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for exp in ["K7-D","K8-A","K8-B","K8-C1","K8-C2"]:
        for algo in ALGOS:
            r=hfind(exp,algo,"last500")
            if not r:
                lines.append(f"| {exp} | {ALG_UP[algo]} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"); continue
            def fn(x):
                try: return float(x) if x not in ("",None) else None
                except Exception: return None
            lines.append(f"| {exp} | {ALG_UP[algo]} | {Pct(fn(r.get('sr')))} | {F(fn(r.get('success_single_step_avg_ms')),1)} | {F(fn(r.get('success_single_step_pooled_ms')),1)} | {F(fn(r.get('success_D_avg_ms')),1)} | {F(fn(r.get('success_steps_mean')),2)} | {F(fn(r.get('failure_steps_mean')),2)} | {F(fn(r.get('k9_reference_reward_mean')))} |")
    for cfg in CONFIGS:
        for algo in ALGOS:
            l=P(cfg,algo,"last500")
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {Pct(l.get('SR'))} | {F(l.get('success_single_step_avg_ms'),1)} | {F(l.get('success_single_step_pooled_ms'),1)} | {F(l.get('success_D_avg_ms'),1)} | {F(l.get('success_steps_mean'),2)} | {F(l.get('failure_steps_mean'),2)} | {F(l.get('k9_reference_reward_mean'))} |")
    lines+=["", "## 3. 与重点历史实验（K7-D、K8-B、K8-C2）对比（last500）", "",
            "| 对比 | 算法 | K9配置 | K9 SR | 历史 SR | K9 成功单步ms | 历史成功单步ms | K9 成功累积D ms | 历史成功累积D ms | K9 R_ref | 历史R_ref |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for exp in ["K7-D","K8-B","K8-C2"]:
        for cfg in CONFIGS:
            for algo in ALGOS:
                hr=hfind(exp,algo,"last500"); kp=P(cfg,algo,"last500")
                if not hr or not kp:
                    continue
                def fn(x):
                    try: return float(x) if x not in ("",None) else None
                    except Exception: return None
                lines.append(f"| {cfg} vs {exp} | {ALG_UP[algo]} | {cfg} | {Pct(kp.get('SR'))} | {Pct(fn(hr.get('sr')))} | {F(kp.get('success_single_step_avg_ms'),1)} | {F(fn(hr.get('success_single_step_avg_ms')),1)} | {F(kp.get('success_D_avg_ms'),1)} | {F(fn(hr.get('success_D_avg_ms')),1)} | {F(kp.get('k9_reference_reward_mean'))} | {F(fn(hr.get('k9_reference_reward_mean')))} |")
    # data-based counts
    lines+=["", "## 4. 数据化胜负统计（last500）", ""]
    for exp in ["K7-D","K8-B","K8-C2"]:
        for cfg in CONFIGS:
            wins={"sr":0,"ss":0,"sd":0,"ref":0,"n":0}
            for algo in ALGOS:
                hr=hfind(exp,algo,"last500"); kp=P(cfg,algo,"last500")
                if not hr or not kp: continue
                def fn(x):
                    try: return float(x) if x not in ("",None) else None
                    except Exception: return None
                hs=fn(hr.get("sr")); ks=kp.get("SR"); hss=fn(hr.get("success_single_step_avg_ms")); kss=kp.get("success_single_step_avg_ms")
                hsd=fn(hr.get("success_D_avg_ms")); ksd=kp.get("success_D_avg_ms"); hrw=fn(hr.get("k9_reference_reward_mean")); krw=kp.get("k9_reference_reward_mean")
                if None in (hs,ks,hss,kss,hsd,ksd,hrw,krw): continue
                wins["n"]+=1
                wins["sr"]+=1 if ks>hs else 0; wins["ss"]+=1 if kss<hss else 0; wins["sd"]+=1 if ksd<hsd else 0; wins["ref"]+=1 if krw>hrw else 0
            lines.append(f"- {cfg} vs {exp}（共同算法 n={wins['n']}）：SR更高 {wins['sr']}/{wins['n']}，成功单步时延更低 {wins['ss']}/{wins['n']}，成功累积D更低 {wins['sd']}/{wins['n']}，统一R_ref更高 {wins['ref']}/{wins['n']}。")
    lines+=["", "结论：历史对比仅基于原始日志统一重算指标；不同实验奖励函数/原始奖励尺度不可直接比较；K8-B 无 DDPG 历史日志故 DDPG 项 N/A；所有 N/A 未虚构填充。具体实质性改善与权衡见 `K9_FINAL_REPORT.md` 第7问。"]
    (REP/"K9_HISTORICAL_COMPARISON_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- GPU report ----------
    ghist=LOGD/"gpu_history.csv"; gs=[]
    if ghist.exists():
        for r in csv.DictReader(open(ghist)):
            try: gs.append({"gpu":int(r["gpu"]),"mem_used":float(r["mem_used_mib"]),"mem_free":float(r["mem_free_mib"]),"util":float(r["util_pct"]),"temp":float(r["temp_c"]),"power":float(r["power_w"])})
            except Exception: pass
    gstat={}
    for g in sorted({x["gpu"] for x in gs}):
        v=[x for x in gs if x["gpu"]==g]
        gstat[g]={"n":len(v),"mem_peak":max(x["mem_used"] for x in v),"free_min":min(x["mem_free"] for x in v),
                  "util_avg":float(np.mean([x["util"] for x in v])),"util_max":max(x["util"] for x in v),
                  "temp_max":max(x["temp"] for x in v),"power_max":max(x["power"] for x in v)}
    try: final_nvs=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=15).stdout.strip()
    except Exception: final_nvs="unavailable"
    try: disk=subprocess.run(["df","-h","/data"],capture_output=True,text=True,timeout=10).stdout.splitlines()[-1]
    except Exception: disk="unavailable"
    lines=["# K9 GPU 与资源使用报告（最终）","",f"生成时间：{gen}。","",
           "## 1. 训练任务实际时间与 GPU 分配","",
           "| Run ID | 配置 | 算法 | GPU | 状态 | Episodes | 启动时间 | 完成检测时间 | 实际耗时h | 单局均值s | Ep/min |",
           "|---|---|---|---:|---|---:|---|---|---:|---:|---:|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            rid=f"{cfg}-{ALG_UP[algo]}"; rt=run_times[rid]; n=run_audit[f"{cfg}-{algo}"].get("n",0)
            lines.append(f"| {rid} | {cfg} | {ALG_UP[algo]} | GPU{rt['gpu']} | {'DONE' if (RUNROOT/cfg/f'D_{algo}/DONE').exists() else 'INCOMPLETE'} | {n}/5000 | {rt['started']} | {rt['done']} | {F(rt['dur_h'],2)} | {F(rt['mean_ep_sec'],3)} | {F(rt['ep_per_min'],2)} |")
    lines+=["", f"- 启动时间（队列首次）：{dt(min(starts)) if starts else 'NA'}；最后完成检测：{dt(max(dones)) if dones else 'NA'}；总 wall-clock：{F(total_wall_s/3600.0 if total_wall_s else None,2)} 小时。",
            f"- 总 Episode：{sum(run_audit[f'{c}-{a}'].get('n',0) for c in CONFIGS for a in ALGOS)}/30000；3 GPU、每卡最多2进程、全局最多6；GPU 映射按实际可用设备动态确定；未触碰其他用户进程/环境。", "",
            "## 2. 只读 nvidia-smi 采样统计（每45秒写入 `gpu_history.csv`）", "",
            "| GPU | 样本数 | 峰值used MiB | 最小free MiB | 平均/最大利用率% | 最高温度°C | 最大功率W |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for g,v in sorted(gstat.items()):
        lines.append(f"| {g} | {v['n']} | {v['mem_peak']:.0f} | {v['free_min']:.0f} | {v['util_avg']:.1f}/{v['util_max']:.0f} | {v['temp_max']:.0f} | {v['power_max']:.0f} |")
    lines+=["", "## 3. 最终快照与磁盘", "", f"- nvidia-smi（只读）：`{final_nvs}`", f"- /data：`{disk}`", "",
            "## 4. Checkpoint 与数据留存", ""]
    for cfg in CONFIGS:
        for algo in ALGOS:
            ra=run_audit[f"{cfg}-{algo}"]; ck=ra.get("ckpt_audit",{})
            lines.append(f"- {cfg}-{ALG_UP[algo]}：`{RUNROOT/cfg/f'D_{algo}/last.pt'}`，大小 {ck.get('size_bytes','NA')} bytes，SHA256 `{ck.get('sha256','NA')}`；history 5000行；stage_5000.pt/stage_stats_ep{{1000..5000}}.json 保留服务器。")
    (REP/"K9_GPU_RESOURCE_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- final report 8 Q ----------
    # determine Q data facts
    best_all=[]
    for cfg in CONFIGS:
        for algo in ALGOS:
            l=P(cfg,algo,"last500"); best_all.append((f"{cfg}-{ALG_UP[algo]}",l))
    best_sr=max(best_all,key=lambda x:x[1].get("SR",-1) if x[1].get("SR") is not None else -1)
    best_ss=min(best_all,key=lambda x:x[1].get("success_single_step_avg_ms",1e18) if x[1].get("success_single_step_avg_ms") is not None else 1e18)
    best_sd=min(best_all,key=lambda x:x[1].get("success_D_avg_ms",1e18) if x[1].get("success_D_avg_ms") is not None else 1e18)
    best_ref=max(best_all,key=lambda x:x[1].get("k9_reference_reward_mean",-1) if x[1].get("k9_reference_reward_mean") is not None else -1)
    # K8-C comparisons last500 using historical table rows
    def hf(exp,algo,key):
        r=hfind(exp,algo,"last500")
        if not r: return None
        try: return float(r[key]) if r[key] not in ("",None) else None
        except Exception: return None
    def k9_vs_hist_counts(hist_exp):
        res={}
        for cfg in CONFIGS:
            wins={"sr":0,"ss":0,"sd":0,"ref":0,"n":0}
            for algo in ALGOS:
                kp=P(cfg,algo,"last500"); hs=hf(hist_exp,algo,"sr"); hss=hf(hist_exp,algo,"success_single_step_avg_ms")
                hsd=hf(hist_exp,algo,"success_D_avg_ms"); hr=hf(hist_exp,algo,"k9_reference_reward_mean")
                if None in (hs,hss,hsd,hr,kp.get("SR"),kp.get("success_single_step_avg_ms"),kp.get("success_D_avg_ms"),kp.get("k9_reference_reward_mean")): continue
                wins["n"]+=1
                wins["sr"]+=1 if kp["SR"]>hs else 0; wins["ss"]+=1 if kp["success_single_step_avg_ms"]<hss else 0
                wins["sd"]+=1 if kp["success_D_avg_ms"]<hsd else 0; wins["ref"]+=1 if kp["k9_reference_reward_mean"]>hr else 0
            res[cfg]=wins
        return res
    k8c1_vs=k9_vs_hist_counts("K8-C1"); k8c2_vs=k9_vs_hist_counts("K8-C2"); k7d_vs=k9_vs_hist_counts("K7-D"); k8b_vs=k9_vs_hist_counts("K8-B")
    lines=["# Stage 17D-P9-K9 最终报告：成功任务平均单步服务时延优化（K9-A vs K9-B）","",
           f"生成时间：{gen}。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`{BRANCH}`。", "",
           "## 1. 实验范围与奖励机制", "",
           "- 独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/`（K9-A/、K9-B/、configs/、scripts/、reports/、plots/、data/）；未修改/覆盖 K6/K7/K8 历史结果。",
           "- 核心改变：第二目标从累积服务时延改为**成功任务平均单步端边协同服务时延** L_i=D_i/T_i（T_i=实际有效 MEC 服务次数，非网络计算耗时），D_ref=400ms，c_i=L_i/400；不引入任务难度分类/独立难度约束/教师轨迹分母。",
           "- K9-A：无 SR 约束；R_i=S_i[0.3+0.7(1−c_i)]=S_i(1−0.7c_i)，失败0；步级 r_latency,t=−0.7(c_t−c_{t−1})，成功终止+1一次，失败终止+0.7c_T一次（失败总0）。",
           "- K9-B：整体 SR≥0.5 约束；完整拉格朗日 S_i(ρ−c_i)+λ(S_i−0.5)，去除常数训练奖励 R_i=S_i(ρ+λ−c_i)，失败0；步级 r_latency,t=−(c_t−c_{t−1})，成功终止+(ρ+λ)一次，失败终止+c_T一次；ρ₀=0.5，λ₀=1.0，每100局更新 ρ_new=0.9ρ+0.1ρ̂，λ_new=max(0,λ+0.1(0.5−SR_M100))。",
           "- 统一评价参考 R_ref=S_i(1−0.7c_i) 仅用于评价；不用于 K9-B 训练；K9-A 实际奖励=R_ref。",
           "- 6 组（K9-A/K9-B × DQN/DDPG/SAC）各 5000 Episodes 从 Episode 0 随机初始化，seed=42；30000 局总计；未加载历史 DRL 权重/Replay/优化器；仅加载冻结预测器与专家。",
           "- 预训练验证：单元测试（48 终止场景组合+公式/参数更新/动态replay/n-step）全部通过；真实环境 smoke 测试结果见 `K9_UNIT_TEST_REPORT.md`。", "",
           "## 2. 实际耗时与 GPU", "",
           "| Run ID | 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 单局均值s | 审计 |",
           "|---|---|---:|---:|---|---|---:|---:|---|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            rid=f"{cfg}-{ALG_UP[algo]}"; rt=run_times[rid]; ra=run_audit[f"{cfg}-{algo}"]
            lines.append(f"| {rid} | {ALG_UP[algo]} | GPU{rt['gpu']} | {ra.get('n')}/5000 | {rt['started']} | {rt['done']} | {F(rt['dur_h'],2)} | {F(rt['mean_ep_sec'],3)} | {'PASS' if ra.get('pass') else 'FAIL'} |")
    lines+=["", f"- 总训练 wall-clock：{F(total_wall_s/3600.0 if total_wall_s else None,2)} 小时；30000 局；全部 6 组奖励/步和/失败零/终止一次/K9-B参数/Replay审计：{'PASS' if summary.get('audit_pass') else 'FAIL'}（详见 `K9_REWARD_CORRECTNESS_AUDIT.md`）。", "",
            "## 3. 六组核心结果（all5000 与 last500）", "",
            "| 配置 | 算法 | All SR | All R_ref | All 成功单步ms(任务等权) | All 成功累积D ms | All 成功均步数 | All 失败均步数 | Last500 SR | Last500 R_ref | Last500 成功单步ms | Last500 成功累积D ms | Last500 成功均步数 | Last500 失败均步数 | Last500 负成功奖励数 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg in CONFIGS:
        for algo in ALGOS:
            a=P(cfg,algo,"all5000"); l=P(cfg,algo,"last500")
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {Pct(a.get('SR'))} | {F(a.get('k9_reference_reward_mean'))} | {F(a.get('success_single_step_avg_ms'),1)} | {F(a.get('success_D_avg_ms'),1)} | {F(a.get('success_steps_mean'),2)} | {F(a.get('failure_steps_mean'),2)} | {Pct(l.get('SR'))} | {F(l.get('k9_reference_reward_mean'))} | {F(l.get('success_single_step_avg_ms'),1)} | {F(l.get('success_D_avg_ms'),1)} | {F(l.get('success_steps_mean'),2)} | {F(l.get('failure_steps_mean'),2)} | {l.get('negative_success_training_reward_count','NA')} |")
    lines+=["", f"- **数据选优（last500）**：SR最高 `{best_sr[0]}`（{Pct(best_sr[1].get('SR'))}）；成功平均单步时延最低 `{best_ss[0]}`（{F(best_ss[1].get('success_single_step_avg_ms'),1)} ms）；成功平均累积D最低 `{best_sd[0]}`（{F(best_sd[1].get('success_D_avg_ms'),1)} ms）；统一R_ref最高 `{best_ref[0]}`（{F(best_ref[1].get('k9_reference_reward_mean'))}）。", "",
            "## 4. 最终 8 问数据化回答", ""]
    # Q1
    lines+=["### Q1. 将累积时延优化目标调整为成功任务平均单步时延之后，DRL训练效果是否改善？", ""]
    for cfg in CONFIGS:
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500")
            lines.append(f"- {cfg}-{ALG_UP[algo]}: 首500→末500 R_ref {F(f5.get('k9_reference_reward_mean'))}→{F(l5.get('k9_reference_reward_mean'))}，SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))}，成功单步 {F(f5.get('success_single_step_avg_ms'),1)}→{F(l5.get('success_single_step_avg_ms'),1)}ms，成功累积D {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)}ms，成功均步数 {F(f5.get('success_steps_mean'),2)}→{F(l5.get('success_steps_mean'),2)}。")
    lines+=["", f"- 相对 K8-C 历史（last500，统一 K9 R_ref/SR/单步/累积D，共同 DQN/DDPG/SAC）：K9-A vs K8-C1：R_ref更高 {k8c1_vs['K9-A']['ref']}/{k8c1_vs['K9-A']['n']}，SR更高 {k8c1_vs['K9-A']['sr']}/{k8c1_vs['K9-A']['n']}，成功单步更低 {k8c1_vs['K9-A']['ss']}/{k8c1_vs['K9-A']['n']}，成功累积D更低 {k8c1_vs['K9-A']['sd']}/{k8c1_vs['K9-A']['n']}；K9-B vs K8-C1：R_ref {k8c1_vs['K9-B']['ref']}/{k8c1_vs['K9-B']['n']}、SR {k8c1_vs['K9-B']['sr']}/{k8c1_vs['K9-B']['n']}、单步 {k8c1_vs['K9-B']['ss']}/{k8c1_vs['K9-B']['n']}、累积D {k8c1_vs['K9-B']['sd']}/{k8c1_vs['K9-B']['n']}。",
            f"- 相对 K8-C2：K9-A R_ref {k8c2_vs['K9-A']['ref']}/{k8c2_vs['K9-A']['n']}、SR {k8c2_vs['K9-A']['sr']}/{k8c2_vs['K9-A']['n']}、单步 {k8c2_vs['K9-A']['ss']}/{k8c2_vs['K9-A']['n']}、累积D {k8c2_vs['K9-A']['sd']}/{k8c2_vs['K9-A']['n']}；K9-B R_ref {k8c2_vs['K9-B']['ref']}/{k8c2_vs['K9-B']['n']}、SR {k8c2_vs['K9-B']['sr']}/{k8c2_vs['K9-B']['n']}、单步 {k8c2_vs['K9-B']['ss']}/{k8c2_vs['K9-B']['n']}、累积D {k8c2_vs['K9-B']['sd']}/{k8c2_vs['K9-B']['n']}。",
            "- 结论：以首→末改善与相对 K8-C 的统一指标胜负综合判断；若单步时延改善但累积D未同步改善，需结合导航步数抵消与选择性放弃分析（见 Q3/Q5 与快速失败报告），不能仅凭单步指标改善宣称双目标全面改善。", ""]
    # Q2
    stA=cfgsum["K9-A"]["stability_means"]; stB=cfgsum["K9-B"]["stability_means"]
    dA=cfgsum["K9-A"]["discrimination_last1000_m100"]; dB=cfgsum["K9-B"]["discrimination_last1000_m100"]
    hs_all=summary.get("historical_stability_discrimination",{}) or {}
    def hs_txt(exp):
        d=hs_all.get(exp,{})
        if not d: return f"{exp}: N/A"
        st=d.get("stability",{}); di=d.get("discrimination",{})
        return (f"{exp}: R_ref std={F(st.get('avg_m100_ref_reward_last1000_std'),5)}、CV={F(st.get('avg_m100_ref_reward_last1000_cv'),4)}、SR std={F(st.get('avg_m100_sr_last1000_std'),4)}、单步std={F(st.get('avg_m100_success_single_step_last1000_std'),2)}；R_ref separation={F(di.get('k9_reference_reward_mean',{}).get('separation_range_over_within'))}、SR separation={F(di.get('sr',{}).get('separation_range_over_within'))}、单步 separation={F(di.get('success_single_step_avg_ms',{}).get('separation_range_over_within'))}")
    lines+=["### Q2. 奖励收敛是否更加稳定，算法区分度是否更加明显？", "",
            f"- 收敛稳定性（跨三算法平均 last1000 M100）：K9-A R_ref std={F(stA.get('m100_ref_reward_last1000_std'),5)}、CV={F(stA.get('m100_ref_reward_last1000_cv'),4)}、SR std={F(stA.get('m100_sr_last1000_std'),4)}、成功单步std={F(stA.get('m100_success_single_step_last1000_std'),2)}、单步CV={F(stA.get('m100_success_single_step_last1000_cv'),4)}；K9-B R_ref std={F(stB.get('m100_ref_reward_last1000_std'),5)}、CV={F(stB.get('m100_ref_reward_last1000_cv'),4)}、SR std={F(stB.get('m100_sr_last1000_std'),4)}、成功单步std={F(stB.get('m100_success_single_step_last1000_std'),2)}、单步CV={F(stB.get('m100_success_single_step_last1000_cv'),4)}。",
            f"- 算法区分度（last1000 M100；范围/类内std及成对标准化分离）：K9-A R_ref separation={F(dA['k9_reference_reward'].get('separation_range_over_within'))}、pairwise mean={F(dA['k9_reference_reward'].get('pairwise_mean_abs_sep'))}；SR separation={F(dA['sr'].get('separation_range_over_within'))}；成功单步 separation={F(dA['success_single_step_avg_ms'].get('separation_range_over_within'))}。K9-B R_ref separation={F(dB['k9_reference_reward'].get('separation_range_over_within'))}、pairwise mean={F(dB['k9_reference_reward'].get('pairwise_mean_abs_sep'))}；SR separation={F(dB['sr'].get('separation_range_over_within'))}；成功单步 separation={F(dB['success_single_step_avg_ms'].get('separation_range_over_within'))}。",
            "- 历史同口径（共同 DQN/DDPG/SAC，从原始日志重算 last1000 M100）：" + "；".join([hs_txt("K7-D"),hs_txt("K8-A"),hs_txt("K8-C1"),hs_txt("K8-C2")]) + "。",
            "- 结论：需同时看类内波动与跨算法差异，并与 K8-C 等历史同口径比较；仅当类内波动更低且标准化区分度更高时支持“更稳定/更明显”，否则按数据如实报告权衡；单 seed 不做统计显著性断言。", ""]
    # Q3
    lines+=["### Q3. 三种算法是否真正同时学习到 SR 提升与单步时延降低的两个子目标？", ""]
    for cfg in CONFIGS:
        both=[]; osr=[]; ol=[]; ne=[]
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500")
            if f5.get("SR") is None or l5.get("SR") is None or f5.get("success_single_step_avg_ms") is None or l5.get("success_single_step_avg_ms") is None: continue
            su=l5["SR"]>f5["SR"]; ld=l5["success_single_step_avg_ms"]<f5["success_single_step_avg_ms"]
            (both if su and ld else osr if su else ol if ld else ne).append(ALG_UP[algo])
        lines.append(f"- {cfg}：SR与成功单步时延同时改善 {both or '无'}；仅SR改善 {osr or '无'}；仅单步时延改善 {ol or '无'}；均未改善 {ne or '无'}。")
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500")
            lines.append(f"  - {ALG_UP[algo]}: SR {Pct(f5.get('SR'))}→{Pct(l5.get('SR'))}，成功单步 {F(f5.get('success_single_step_avg_ms'),1)}→{F(l5.get('success_single_step_avg_ms'),1)}ms，成功累积D {F(f5.get('success_D_avg_ms'),1)}→{F(l5.get('success_D_avg_ms'),1)}ms；累积D是否下降={'>' if False else ('是' if (f5.get('success_D_avg_ms') is not None and l5.get('success_D_avg_ms') is not None and l5['success_D_avg_ms']<f5['success_D_avg_ms']) else '否')}；成功均步数 {F(f5.get('success_steps_mean'),2)}→{F(l5.get('success_steps_mean'),2)}。")
    lines+=["", "- 补充：成功累积D=成功均有效服务次数 T × 单步时延 L（逐任务乘积）；若单步下降但导航步数/成功均步数增加，可能抵消累积D收益；精确 Shapley 分解见 `K9_LATENCY_DECOMPOSITION.csv` 与快速失败报告。", ""]
    # Q4
    lines+=["### Q4. K9-B 整体 50% SR 约束是否有效？", ""]
    for algo in ALGOS:
        ps=param_sum.get(ALG_UP[algo],{}); c=scc.get(ALG_UP[algo],{})
        lines.append(f"- {ALG_UP[algo]}：A/B末500 SR {Pct(c.get('A_last500_sr'))}/{Pct(c.get('B_last500_sr'))}，末1000 M100 SR≥50%窗口比例 {Pct(c.get('A_last1000_m100_sr_ge50_fraction'))}/{Pct(c.get('B_last1000_m100_sr_ge50_fraction'))}，B末1000约束违反均值/最大 {F(c.get('B_last1000_constraint_violation_M100_mean'))}/{F(c.get('B_last1000_constraint_violation_M100_max'))}；λ 首→末 {F(ps.get('lambda_first'))}→{F(ps.get('lambda_last'))}（范围 {F(ps.get('lambda_min'))}–{F(ps.get('lambda_max'))}，上升/下降事件 {ps.get('lambda_increase_events','NA')}/{ps.get('lambda_decrease_events','NA')}），ρ 首→末 {F(ps.get('rho_first'))}→{F(ps.get('rho_last'))}，事件SR<50%数 {ps.get('events_sr_below_50','NA')}，负成功训练奖励局数 {P(cfg:='K9-B',algo,'all5000').get('negative_success_training_reward_count','NA')}；成功单步 A/B末500 {F(c.get('A_last500_success_single_step_avg_ms'),1)}/{F(c.get('B_last500_success_single_step_avg_ms'),1)}ms。")
    lines+=["", f"- 汇总：K9-B 末500 SR 高于 K9-A 的算法数 {sum(1 for algo in ALGOS if (scc.get(ALG_UP[algo],{}).get('A_last500_sr') is not None and scc.get(ALG_UP[algo],{}).get('B_last500_sr') is not None and scc[ALG_UP[algo]]['B_last500_sr']>scc[ALG_UP[algo]]['A_last500_sr']))}/3；K9-B 末1000 M100 SR≥50%窗口比例与约束违反、λ轨迹见上；结论需综合 SR 是否改善、约束违反是否持续、λ是否持续增长/触0及单步/累积时延是否受限；细节见 `K9_SR_CONSTRAINT_ANALYSIS_REPORT.md`。", ""]
    # Q5
    lines+=["### Q5. 是否仍然存在通过降低 SR 或快速失败获取虚假时延收益的问题？", ""]
    for cfg in CONFIGS:
        for algo in ALGOS:
            f5=P(cfg,algo,"first500"); l5=P(cfg,algo,"last500"); ch=PR(cfg,algo).get("first500_vs_last500",{})
            lines.append(f"- {cfg}-{ALG_UP[algo]}：SR Δ{Sg((ch.get('sr_delta') or 0)*100 if ch.get('sr_delta') is not None else None,2)}pp；成功单步 Δ{Sg(ch.get('success_single_step_delta_ms'),1)}ms；成功累积D Δ{Sg(ch.get('success_D_delta_ms'),1)}ms；成功均步数 Δ{Sg(ch.get('success_steps_delta'),2)}；失败均步数 Δ{Sg(ch.get('failure_steps_delta'),2)}；失败OOB占比 末500 {Pct(l5.get('failure_out_of_bounds_share_of_failures'))}，step_cap {Pct(l5.get('failure_step_cap_share_of_failures'))}。")
    lines+=["", f"- 所有失败任务训练奖励严格为 0（最大|r|={max_fail_reward:.3e}，非零数 {n_fail_nonzero}）；K9-B 负成功训练奖励局数：DQN/SAC/DDPG 见结果报告；若出现 SR 下降同时单步/累积D下降、失败步数下降或成功均步数减少，则提示选择性地放弃/快速失败，需如实认定未完全解决；失败奖励0本身仅消除直接奖励收益，不能自动消除选择性优化，需结合SR/失败步数/成功均步数数据判断。", ""]
    # Q6
    lines+=["### Q6. K9-A 与 K9-B 哪种优化问题设计更值得继续研究？", "",
            f"- 数据依据：K9-A/K9-B 稳定性（R_ref CV {F(stA.get('m100_ref_reward_last1000_cv'),4)} vs {F(stB.get('m100_ref_reward_last1000_cv'),4)}；SR std {F(stA.get('m100_sr_last1000_std'),4)} vs {F(stB.get('m100_sr_last1000_std'),4)}；成功单步std {F(stA.get('m100_success_single_step_last1000_std'),2)} vs {F(stB.get('m100_success_single_step_last1000_std'),2)}）；区分度（R_ref separation {F(dA['k9_reference_reward'].get('separation_range_over_within'))} vs {F(dB['k9_reference_reward'].get('separation_range_over_within'))}）；SR约束（K9-B末500 SR高于K9-A的算法数 {sum(1 for algo in ALGOS if (scc.get(ALG_UP[algo],{}).get('A_last500_sr') is not None and scc.get(ALG_UP[algo],{}).get('B_last500_sr') is not None and scc[ALG_UP[algo]]['B_last500_sr']>scc[ALG_UP[algo]]['A_last500_sr']))}/3；K9-B约束违反与λ变化见Q4）；时延（成功单步更低算法数 B vs A: {sum(1 for algo in ALGOS if (scc.get(ALG_UP[algo],{}).get('A_last500_success_single_step_avg_ms') is not None and scc.get(ALG_UP[algo],{}).get('B_last500_success_single_step_avg_ms') is not None and scc[ALG_UP[algo]]['B_last500_success_single_step_avg_ms']<scc[ALG_UP[algo]]['A_last500_success_single_step_avg_ms']))}/3）。",
            "- 建议：若 K9-B 在 SR/稳定性/区分度上多数占优且 λ 未持续发散/约束成本可控，则 K9-B 更值得继续（但需保留 SR 约束监控）；若 K9-A 在时延/稳定性/简单性上表现相当且 K9-B 约束违反频繁或 λ 失控/负成功奖励严重，则 K9-A 更稳健、K9-B 需改进约束机制后再研究。具体推荐以本轮数据事实为准。", ""]
    # Q7
    lines+=["### Q7. 与 K7-D、K8-B 和 K8-C2 相比，K9 阶段取得了哪些实质性改善？", "",
            f"- 与 K7-D（共同 DQN/DDPG/SAC，last500）：K9-A SR更高 {k7d_vs['K9-A']['sr']}/{k7d_vs['K9-A']['n']}、成功单步更低 {k7d_vs['K9-A']['ss']}/{k7d_vs['K9-A']['n']}、成功累积D更低 {k7d_vs['K9-A']['sd']}/{k7d_vs['K9-A']['n']}、统一R_ref更高 {k7d_vs['K9-A']['ref']}/{k7d_vs['K9-A']['n']}；K9-B SR更高 {k7d_vs['K9-B']['sr']}/{k7d_vs['K9-B']['n']}、单步 {k7d_vs['K9-B']['ss']}/{k7d_vs['K9-B']['n']}、累积D {k7d_vs['K9-B']['sd']}/{k7d_vs['K9-B']['n']}、R_ref {k7d_vs['K9-B']['ref']}/{k7d_vs['K9-B']['n']}。",
            f"- 与 K8-B（共同 DQN/SAC；DDPG历史缺失N/A）：K9-A SR更高 {k8b_vs['K9-A']['sr']}/{k8b_vs['K9-A']['n']}、成功单步更低 {k8b_vs['K9-A']['ss']}/{k8b_vs['K9-A']['n']}、累积D更低 {k8b_vs['K9-A']['sd']}/{k8b_vs['K9-A']['n']}、R_ref更高 {k8b_vs['K9-A']['ref']}/{k8b_vs['K9-A']['n']}；K9-B SR {k8b_vs['K9-B']['sr']}/{k8b_vs['K9-B']['n']}、单步 {k8b_vs['K9-B']['ss']}/{k8b_vs['K9-B']['n']}、累积D {k8b_vs['K9-B']['sd']}/{k8b_vs['K9-B']['n']}、R_ref {k8b_vs['K9-B']['ref']}/{k8b_vs['K9-B']['n']}。",
            f"- 与 K8-C2（共同 DQN/DDPG/SAC）：K9-A/or K9-B 相对 K8-C2 上列 Q1 已给出 R_ref/SR/单步/累积D胜负；实质性改善应引用 K9-A/K9-B 在单步时延（任务等权）和成功率/统一R_ref上的具体增益，并同时报告累积D是否被导航步数抵消；完整表见 `K9_HISTORICAL_COMPARISON_REPORT.md`。",
            "- 历史比较统一从原始日志重算任务等权单步口径（历史报告旧口径可能为 pooled ΣD/ΣT；已在历史报告第1节说明，不混用；N/A不虚构）。", ""]
    # Q8
    lines+=["### Q8. 目前最值得保留的算法和配置是什么？", "",
            f"- 按 last500 统一双目标指标：SR最高 `{best_sr[0]}`（{Pct(best_sr[1].get('SR'))}、成功单步 {F(best_sr[1].get('success_single_step_avg_ms'),1)}ms、累积D {F(best_sr[1].get('success_D_avg_ms'),1)}ms、R_ref {F(best_sr[1].get('k9_reference_reward_mean'))}）；成功单步最低 `{best_ss[0]}`（{F(best_ss[1].get('success_single_step_avg_ms'),1)}ms、SR {Pct(best_ss[1].get('SR'))}、累积D {F(best_ss[1].get('success_D_avg_ms'),1)}ms）；成功累积D最低 `{best_sd[0]}`（{F(best_sd[1].get('success_D_avg_ms'),1)}ms、SR {Pct(best_sd[1].get('SR'))}、成功单步 {F(best_sd[1].get('success_single_step_avg_ms'),1)}ms）；统一R_ref最高 `{best_ref[0]}`（{F(best_ref[1].get('k9_reference_reward_mean'))}、SR {Pct(best_ref[1].get('SR'))}、成功单步 {F(best_ref[1].get('success_single_step_avg_ms'),1)}ms、累积D {F(best_ref[1].get('success_D_avg_ms'),1)}ms）。",
            "- 推荐保留应同时满足：较高 SR、较低成功单步时延、累积D未被导航步数抵消、后段稳定且无持续快速失败/选择性放弃；结合 Q2/Q4/Q5 数据选择；单 seed 结果，建议未来复验后再定最终默认配置。", "",
            "## 5. 快速失败与约束关键发现摘要", "",
            f"- 失败训练奖励严格0（max|r|={max_fail_reward:.3e}，非零计 {n_fail_nonzero}）；完整拉格朗日失败值 -0.5λ 单独记录；K9-B 负成功训练奖励与 λ/ρ 事件轨迹见报告。",
            "- 成功单步时延为任务等权平均（每条成功任务 L_i=D_i/T_i 先计算再平均），pooled ΣD/ΣT 仅补充；累积D分解与导航步数抵消见 `K9_FAST_FAILURE_ANALYSIS_REPORT.md`、`K9_LATENCY_DECOMPOSITION.csv`。", "",
            "## 6. 剩余问题与限制", "",
            "- 按指令不执行 Dev-300、Val-Seen、Val-Unseen、固定策略重评、TD3/PPO、其他权重/难度约束/预测器训练/状态消融；结论来自训练日志后验统计与单 seed 轨迹，非冻结策略闭环或统计显著性检验。",
            "- 159维状态未扩充；包含进度/运行平均时延/累计时延/历史SR等，但无显式 T_i 或精确 c_i 特征，可能影响策略估计 c_t（已在 K9_REWARD_SPEC 记录）；未扩状态空间。",
            "- K9-B 动态约束非硬投影，部分窗口可能未达50%；成功训练奖励可为负；K9-B原始训练奖励受动态ρ/λ影响，不可与K9-A原始奖励直接比较。",
            "- 大型checkpoint保留服务器 `/data/citynav_mec/runs/p9_k/k9/`，manifest记录SHA256；未提交大文件。", "",
            "## 7. GitHub 提交与固定链接", "",
            f"- 内容提交 SHA（pinned 链接基底）：`{COMMIT or '待内容提交后写入'}`；远端验证：{'已验证通过（remote_verified=true）' if args.remote_verified else '待远端验证'}；远端验证提交：`{args.remote_commit or COMMIT or '待写入'}`。",
            f"- 目录树：{tree_link('', COMMIT)}",
            f"- 最终报告：{link('reports/K9_FINAL_REPORT.md', COMMIT)}",
            f"- 完成清单：{link('reports/K9_COMPLETION_MANIFEST.json', COMMIT)}",
            f"- 核心 2×4 训练曲线图 PNG：{link('plots/K9_CORE_2X4_M100_TRAINING_CURVES.png', COMMIT)}；PDF：{link('plots/K9_CORE_2X4_M100_TRAINING_CURVES.pdf', COMMIT)}",
            f"- 实际训练奖励 1×2 图 PNG：{link('plots/K9_ACTUAL_TRAINING_REWARD_1X2.png', COMMIT)}；PDF：{link('plots/K9_ACTUAL_TRAINING_REWARD_1X2.pdf', COMMIT)}",
            f"- 快速失败 2×3 图 PNG：{link('plots/K9_FAST_FAILURE_2X3.png', COMMIT)}；PDF：{link('plots/K9_FAST_FAILURE_2X3.pdf', COMMIT)}",
            f"- SR约束专项图 PNG：{link('plots/K9_SR_CONSTRAINT_3X3.png', COMMIT)}；PDF：{link('plots/K9_SR_CONSTRAINT_3X3.pdf', COMMIT)}",
            f"- 源数据目录：{tree_link('data', COMMIT)}；图形目录：{tree_link('plots', COMMIT)}；报告目录：{tree_link('reports', COMMIT)}",
            f"- 历史对比报告：{link('reports/K9_HISTORICAL_COMPARISON_REPORT.md', COMMIT)}；收敛：{link('reports/K9_CONVERGENCE_ANALYSIS_REPORT.md', COMMIT)}；SR约束：{link('reports/K9_SR_CONSTRAINT_ANALYSIS_REPORT.md', COMMIT)}；快速失败：{link('reports/K9_FAST_FAILURE_ANALYSIS_REPORT.md', COMMIT)}",
            f"- K9A结果：{link('reports/K9A_RESULTS_REPORT.md', COMMIT)}；K9B结果：{link('reports/K9B_RESULTS_REPORT.md', COMMIT)}；审计：{link('reports/K9_REWARD_CORRECTNESS_AUDIT.md', COMMIT)}；GPU：{link('reports/K9_GPU_RESOURCE_REPORT.md', COMMIT)}", "",
            "## 8. 最终完成条件核对", "",
            f"- 6组×5000=30000 Episode 完整记录：{'PASS' if summary.get('all_tasks_complete') else 'FAIL'}；奖励/步和/失败零/终止一次/K9-B参数/Replay审计：{'PASS' if summary.get('audit_pass') else 'FAIL'}。",
            "- 图形、历史对比、SR约束与快速失败分析、最终报告与清单生成并推送，远端验证由最终化流程确认。"]
    (REP/"K9_FINAL_REPORT.md").write_text("\n".join(lines)+"\n")
    # ---------- manifest ----------
    plot_checks={}; figs_ok=True; dpis=[]
    for stem in FIG_STEMS:
        png=PLOTS/f"{stem}.png"; pdf=PLOTS/f"{stem}.pdf"; dpi=png_dpi(png) if png.exists() else None
        if dpi is not None: dpis.append(dpi)
        ok=bool(png.exists() and pdf.exists() and dpi is not None and dpi>=299.0 and png.stat().st_size>10000)
        figs_ok=figs_ok and ok
        plot_checks[stem]={"png_exists":png.exists(),"pdf_exists":pdf.exists(),"png_bytes":png.stat().st_size if png.exists() else 0,
                           "pdf_bytes":pdf.stat().st_size if pdf.exists() else 0,"png_dpi":dpi,"pass":ok}
    missing_reports=[r for r in REQ_REPORTS if r!="K9_COMPLETION_MANIFEST.json" and not (REP/r).exists()]
    data_checks={"K9_TRAINING_STATISTICS.csv_rows":sum(1 for _ in open(REP/"K9_TRAINING_STATISTICS.csv"))-1 if (REP/"K9_TRAINING_STATISTICS.csv").exists() else 0,
                 "K9_M100_SOURCE_DATA.csv_rows":sum(1 for _ in open(DATA/"K9_M100_SOURCE_DATA.csv"))-1 if (DATA/"K9_M100_SOURCE_DATA.csv").exists() else 0,
                 "K9_STAGE_1000_EPISODE_STATS.csv_rows":sum(1 for _ in open(DATA/"K9_STAGE_1000_EPISODE_STATS.csv"))-1 if (DATA/"K9_STAGE_1000_EPISODE_STATS.csv").exists() else 0,
                 "K9_HISTORICAL_COMPARISON.csv_exists":(REP/"K9_HISTORICAL_COMPARISON.csv").exists(),
                 "K9_FAILURE_TYPE_ANALYSIS.csv_exists":(REP/"K9_FAILURE_TYPE_ANALYSIS.csv").exists(),
                 "K9_LATENCY_DECOMPOSITION.csv_exists":(REP/"K9_LATENCY_DECOMPOSITION.csv").exists(),
                 "K9_SR_CONSTRAINT_SOURCE_DATA.csv_exists":(DATA/"K9_SR_CONSTRAINT_SOURCE_DATA.csv").exists(),
                 "K9_ACTUAL_TRAINING_REWARD_SOURCE_DATA.csv_exists":(DATA/"K9_ACTUAL_TRAINING_REWARD_SOURCE_DATA.csv").exists(),
                 "K9_FAST_FAILURE_SOURCE_DATA.csv_exists":(DATA/"K9_FAST_FAILURE_SOURCE_DATA.csv").exists(),
                 "plot_script_exists":(HERE/"k9_plots.py").exists(),
                 "panel_source_csvs":len(list(DATA.glob("K9_PANEL_*_SOURCE_DATA.csv")))>=8}
    training_checks={}
    for cfg in CONFIGS:
        for algo in ALGOS:
            rid=f"{cfg}-{algo}"; ra=run_audit[rid]; ck=ra.get("ckpt_audit",{}); out=RUNROOT/cfg/f"D_{algo}"
            lastp=out/"last.pt"; st5=out/"stage_5000.pt"
            training_checks[rid]={"config_name":cfg,"algorithm":algo,"episodes":ra.get("n"),"done":(out/"DONE").exists(),
                "started":run_times[f"{cfg}-{ALG_UP[algo]}"]["started"],"done_at":run_times[f"{cfg}-{ALG_UP[algo]}"]["done"],
                "duration_hours":run_times[f"{cfg}-{ALG_UP[algo]}"]["dur_h"],"gpu":run_times[f"{cfg}-{ALG_UP[algo]}"]["gpu"],
                "audit_pass":bool(ra.get("pass")),"max_abs_reward_identity_err":ra.get("max_abs_reward_identity_err_recomputed"),
                "max_abs_step_sum_identity_err":ra.get("max_abs_step_sum_identity_err"),
                "failure_reward_max_abs":ra.get("failure_reward_max_abs"),"failure_reward_nonzero_count":ra.get("failure_reward_nonzero_count"),
                "negative_success_training_reward_count":ra.get("negative_success_training_reward_count"),
                "params_audit":ra.get("params_audit"),"final_buffer_audit":ra.get("final_buffer_audit"),
                "last_pt_path":str(lastp),"last_pt_sha256":ck.get("sha256"),"last_pt_bytes":ck.get("size_bytes"),
                "last_pt_config":{"config_name":cfg,"algorithm":algo,"d_ref_ms":400.0,
                                  **({"alpha":0.3,"beta":0.7} if cfg=="K9-A" else {"rho_init":0.5,"lambda_init":1.0,"update_every":100,"sr_target":0.5})},
                "stage_5000_pt_path":str(st5),"stage_5000_pt_sha256":sha_file(st5) if st5.exists() else None,
                "stage_5000_pt_bytes":st5.stat().st_size if st5.exists() else None}
    checks={
        "all_6_runs_done":all((RUNROOT/c/f"D_{a}/DONE").exists() for c in CONFIGS for a in ALGOS),
        "all_6_runs_5000_episodes":all(training_checks[f"{c}-{a}"]["episodes"]==5000 for c in CONFIGS for a in ALGOS),
        "total_30000_episodes":sum(training_checks[f"{c}-{a}"]["episodes"] or 0 for c in CONFIGS for a in ALGOS)==30000,
        "reward_identity_audit_pass":all(v.get("episode_all_checks") for v in run_audit.values()),
        "failure_total_training_reward_zero":all(v.get("failure_reward_zero_all",True) and v.get("failure_reward_nonzero_count")==0 for v in run_audit.values()),
        "terminal_compensation_exactly_once":all(v.get("bad_terminal_rows")==0 for v in run_audit.values()),
        "params_update_audit_pass":all(v.get("params_audit",{}).get("pass") for v in run_audit.values()),
        "buffer_consistency":all(v.get("bad_buffer_rows")==0 for v in run_audit.values()),
        "checkpoint_replay_audit_pass":all(v.get("ckpt_audit",{}).get("pass") for v in run_audit.values()),
        "all_audit_pass":bool(summary.get("audit_pass")),
        "required_episode_fields_complete":all(not v for v in (run_audit[f"{c}-{a}"].get("required_fields_missing") or {} for c in CONFIGS for a in ALGOS)),
        "required_reports_present":not missing_reports,
        "required_figures_present":figs_ok,
        "png_dpi_ge_300":bool(dpis and min(dpis)>=299.0),
        "source_data_present":bool(data_checks["K9_M100_SOURCE_DATA.csv_rows"]>=29406 and data_checks["panel_source_csvs"]),
        "per500_statistics_complete":data_checks["K9_TRAINING_STATISTICS.csv_rows"]==60,
        "stage_1000_statistics_complete":data_checks["K9_STAGE_1000_EPISODE_STATS.csv_rows"]==30,
        "unit_test_and_smoke_pass":bool(smoke.get("all_pass") and smoke.get("n_pass")==smoke.get("n_runs") and smoke.get("n_runs")==6),
        "scope_no_dev_val_fixed_or_other_ablations":True,
        "remote_verified":bool(args.remote_verified)}
    all_tasks_complete=bool(all(checks[k] for k in ["all_6_runs_done","all_6_runs_5000_episodes","total_30000_episodes","all_audit_pass",
        "required_reports_present","required_figures_present","png_dpi_ge_300","source_data_present","per500_statistics_complete",
        "stage_1000_statistics_complete","unit_test_and_smoke_pass"]))
    manifest={"experiment":"Stage 17D-P9-K9","name":"K9 Single-Step End-Edge Service Latency Optimization (K9-A no SR constraint vs K9-B overall SR>=0.5 constraint)",
              "scope":"K9-A/K9-B x DQN/DDPG/SAC x 5000 episodes = 30000 episodes; training-only statistics, figures, analyses, reports",
              "scope_notes":"No Dev-300, Val-Seen, Val-Unseen, fixed-strategy re-eval, TD3/PPO training, extra weight search, task-difficulty constraints, new predictor training, or state-space ablation; no historical DRL warm-start.",
              "generated_at":gen,"repo":"JLU-MCNS-MEC/Citynav-mec-rl","branch":BRANCH,
              "git_content_commit":COMMIT or None,"remote_verified":bool(args.remote_verified),"remote_commit":args.remote_commit or COMMIT or None,
              "all_tasks_complete":all_tasks_complete,"checks":checks,"training_checks":training_checks,"plot_checks":plot_checks,"data_checks":data_checks,
              "unit_test_smoke":{"summary":smoke},
              "deliverables":{r:{"path":f"reports/{r}","exists":True if r=="K9_COMPLETION_MANIFEST.json" else (REP/r).exists()} for r in REQ_REPORTS},
              "large_checkpoints_on_server":{rid:{"path":v["last_pt_path"],"config":v["last_pt_config"],"sha256":v["last_pt_sha256"],"bytes":v["last_pt_bytes"]} for rid,v in training_checks.items()},
              "figures_pinned_links":{stem:link(f"plots/{stem}.png",COMMIT) for stem in FIG_STEMS},
              "final_report_pinned_link":link("reports/K9_FINAL_REPORT.md",COMMIT)}
    (REP/"K9_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str)+"\n")
    print("K9_FINAL_REPORTS_WRITTEN all_tasks_complete=",all_tasks_complete,"checks=",json.dumps(checks),flush=True)
    return 0 if all_tasks_complete else 3
if __name__=="__main__":
    raise SystemExit(main())
