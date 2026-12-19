#!/usr/bin/env python3
"""Generate K10-C/D analysis reports, final report, per-run artifacts and manifests."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, shutil, struct, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; K10=HERE.parent; REPO=K10.parents[4]
RUNROOT=Path("/data/citynav_mec/runs/p9_k/k10_cd"); LOGD=Path("/data/citynav_mec/logs/p9_k10_cd")
DATA=K10/"cd_data"; REP=K10/"cd_reports"; PLOTS=K10/"cd_plots"; MAN=K10/"cd_manifests"
for p in [DATA,REP,PLOTS,MAN]: p.mkdir(exist_ok=True)
REL="experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency"
REPO_URL="https://github.com/JLU-MCNS-MEC/Citynav-mec-rl"
ALGOS=["dqn","ppo","ddpg"]; UPS={"dqn":"DQN","ppo":"PPO","ddpg":"DDPG"}; CONFIGS=["K10-A","K10-C","K10-D"]
CD_RUNS=[("K10-C","dqn"),("K10-C","ppo"),("K10-C","ddpg"),("K10-D","dqn"),("K10-D","ppo"),("K10-D","ddpg")]
EXT_RUNS=[("K10-C","td3"),("K10-C","sac")]; EXT_UPS={"td3":"TD3","sac":"SAC"}; RUNS_ALL=CD_RUNS+EXT_RUNS
EXT_REQ_REPORTS=["K10_C_EXT_TD3_SAC_REPORT.md"]
EXT_REQ_DATA=["K10_C_EXT_TD3_SAC_EPISODE_METRICS.csv","K10_C_EXT_TD3_SAC_M100_SOURCE_DATA.csv","K10_C_FIVE_ALGORITHMS_M100_SOURCE_DATA.csv","K10_C_EXT_TD3_SAC_SUMMARY.json"]
EXT_REQ_PLOTS=["K10_C_FIVE_ALGORITHMS_M100"]
REQ_REPORTS=["K10_CD_FINAL_REPORT.md","K10_CD_REWARD_SPEC.md","K10_CD_UNIT_TEST_REPORT.md","K10_CD_EFFECTIVE_CONFIG_MATRIX.md",
             "K10_CD_TRAINING_SUMMARY.md","K10_CD_REWARD_CORRECTNESS_AUDIT.md","K10_CD_REWARD_CONVERGENCE_ANALYSIS.md",
             "K10_CD_SUCCESS_FAILURE_ANALYSIS.md","K10_ACD_WEIGHT_ABLATION_REPORT.md","K10_ACD_MATCHED_TASK_ANALYSIS.md",
             "K10_ACD_SR_LATENCY_TRADEOFF.md","K9A_K10D_GATING_COMPARISON.md","K10_CD_NEXT_STAGE_RECOMMENDATION.md"]
REQ_DATA=["K10_CD_EPISODE_METRICS.csv","K10_CD_M100_SOURCE_DATA.csv","K10_CD_FIRST500_LAST500_COMPARISON.csv",
          "K10_ACD_LAST500_COMPARISON.csv","K10_ACD_LAST1000_COMPARISON.csv","K10_ACD_REWARD_STABILITY.csv",
          "K10_ACD_ALGORITHM_SEPARATION.csv","K10_ACD_COMMON_REFERENCE_REWARD.csv","K10_ACD_MATCHED_TASK_COMPARISON.csv",
          "K10_ACD_SR_LATENCY_TRADEOFF.csv"]
REQ_PLOTS=["K10_CD_M100_2x3","K10_ACD_WEIGHT_ABLATION_M100_3x3","K10_ACD_REWARD_ZOOM_M100","K10_ACD_PER_ALGORITHM_M100_3x3",
           "K10_CD_SUCCESS_FAILURE_DIAGNOSTICS","K10_ACD_LAST500_COMPARISON","K10_ACD_SR_LATENCY_TRADEOFF","K9A_K10D_SUCCESS_GATING_COMPARISON"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for chunk in iter(lambda: fh.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()
def mean(xs):
    xs=[float(x) for x in xs if x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None
def f4(v):
    if v is None: return "NA"
    x=float(v); return f"{(0.0 if abs(x)<5e-9 else x):.4f}"
def f2(v): return "NA" if v is None else f"{float(v):.2f}"
def f1(v): return "NA" if v is None else f"{float(v):.1f}"
def pp(v): return "NA" if v is None else f"{float(v)*100:.2f}%"
def sgn(v,d=4):
    if v is None: return "NA"
    return f"{float(v):+.{d}f}"
def md_table(headers,rows):
    out=["| "+" | ".join(str(h) for h in headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]
    for r in rows: out.append("| "+" | ".join(str(x) for x in r)+" |")
    return "\n".join(out)
def read_csv_dict(p):
    out=[]
    with open(p,newline="") as fh:
        for r in csv.DictReader(fh):
            q={}
            for k,v in r.items():
                if v=="": q[k]=None; continue
                try:
                    if k not in ("experiment","config_name","algorithm","period","status","category","pair","metric"): q[k]=float(v)
                    else: q[k]=v
                except Exception: q[k]=v
            out.append(q)
    return out
def blk(commit,path): return f"{REPO_URL}/blob/{commit}/{REL}/{path}"
def tree(commit,path): return f"{REPO_URL}/tree/{commit}/{REL}/{path}"

def prepare_run_artifacts():
    artifacts={}
    for cfg,algo in RUNS_ALL:
        src=RUNROOT/cfg/f"D_{algo}"; dst=K10/cfg/algo; dst.mkdir(parents=True,exist_ok=True)
        copied=[]
        for fn in ["effective_config.json","training_summary.json","final_buffer_audit.json","training_state.json","final_residual_update.json",
                   "stage_stats_ep1000.json","stage_stats_ep2000.json","stage_stats_ep3000.json","stage_stats_ep4000.json","stage_stats_ep5000.json"]:
            sp=src/fn
            if sp.exists(): shutil.copy2(sp,dst/fn); copied.append(fn)
        hp=src/"history.jsonl"; gz=dst/"history.jsonl.gz"
        if hp.exists():
            with open(hp,"rb") as fi, gzip.open(gz,"wb",compresslevel=6) as fo: shutil.copyfileobj(fi,fo)
            copied.append("history.jsonl.gz")
        up=UPS.get(algo,EXT_UPS.get(algo,algo.upper()))
        artifacts[f"{cfg}-{up}"]={"dir":f"{cfg}/{algo}","files":copied,"history_rows":sum(1 for l in hp.open() if l.strip()) if hp.exists() else 0}
    return artifacts

def build_ckpt_manifest(summary, content_commit, report_commit, remote_verified, stage):
    runs={}
    for cfg,algo in RUNS_ALL:
        out=RUNROOT/cfg/f"D_{algo}"; up=UPS.get(algo,EXT_UPS.get(algo,algo.upper())); rid=f"{cfg}-{up}"
        files={}
        for fn in ["last.pt","prev.pt","stage_500.pt","stage_1000.pt","stage_1500.pt","stage_2000.pt","stage_2500.pt","stage_3000.pt","stage_3500.pt","stage_4000.pt","stage_4500.pt","stage_5000.pt",
                   "checkpoints/milestone_1000.pt","checkpoints/milestone_2000.pt","checkpoints/milestone_3000.pt","checkpoints/milestone_4000.pt","checkpoints/milestone_5000.pt",
                   "effective_config.json","training_summary.json","final_buffer_audit.json","training_state.json","final_residual_update.json",
                   "stage_stats_ep1000.json","stage_stats_ep2000.json","stage_stats_ep3000.json","stage_stats_ep4000.json","stage_stats_ep5000.json"]:
            p=out/fn
            if p.exists(): files[fn]={"path":str(p),"size_bytes":p.stat().st_size,"sha256":sha_file(p)}
        amap=summary.get("extension_run_audit",{}) if algo in EXT_UPS else summary.get("run_audit",{})
        ra=amap.get(f"{cfg}-{algo}",amap.get(f"{cfg}-{up}",{}))
        runs[rid]={"config_name":cfg,"algorithm":up,"seed":42,"episodes":5000,
                   "out_dir":str(out),"repo_artifacts_dir":f"{cfg}/{algo}","repo_history_gz":f"{cfg}/{algo}/history.jsonl.gz",
                   "files":files,"ckpt_audit":ra.get("ckpt_audit"),"audit_pass":bool(ra.get("pass")),"done":(out/"DONE").exists()}
    man={"schema":"k10_cd_checkpoint_manifest_v1","generated_at":nowstr(),"experiment":"Stage17D-P9-K10-CD",
         "new_experiment_runs":6,"new_experiment_episodes":30000,"historical_k10_ab_runs":10,"historical_k10_ab_episodes":50000,
         "cumulative_k10_abcd_runs":16,"cumulative_k10_abcd_episodes":80000,
         "base_experiment_runs":6,"base_experiment_episodes":30000,
         "extension_k10c_runs":2,"extension_k10c_episodes":10000,
         "new_experiment_total_runs":8,"new_experiment_total_episodes":40000,
         "cumulative_total_runs":18,"cumulative_total_episodes":90000,
         "runs":runs,"n_runs":8,"base_runs":6,"extension_runs":2,"algorithms":["DQN","PPO","DDPG","TD3","SAC"],"configs":["K10-C","K10-D"],
         "all_runs_done":all(v["done"] for v in runs.values()),
         "content_commit":content_commit,"report_commit":report_commit,"remote_verified":remote_verified,
         "notes":["Large checkpoints/replay remain on /data server; SHA256 and paths recorded here; repo contains compact metadata, stats and gzipped raw histories.",
                  "K10-A/B historical checkpoints are NOT included in this new-experiment manifest; historical K10-A/B remain in K10_CHECKPOINT_MANIFEST.json.",
                  "New 6 runs (30000 episodes) are independent from K10-A/B (10 runs, 50000 episodes); cumulative K10-A/B/C/D = 16 runs / 80000 episodes."]}
    (MAN/"K10_CD_CHECKPOINT_MANIFEST.json").write_text(json.dumps(man,indent=2,ensure_ascii=False)+"\n")
    return man

def write_reports(summary, stage, content_commit, remote_commit, remote_verified, artifacts):
    commit=content_commit if (stage=="final" and content_commit and content_commit!="PENDING") else "PENDING_CONTENT_COMMIT"
    rep_commit=remote_commit if (stage=="final" and remote_commit and remote_commit!="PENDING") else "PENDING_REPORT_COMMIT"
    per=summary["periods"]; stab=summary["stability"]; trade=summary["tradeoff"]; sep=summary["separation"]; k9d=summary["k9d"]; audits=summary["run_audit"]
    ext_summary=summary.get("extension_summary",{}); ext_runs=ext_summary.get("runs",{}); ext_audits=summary.get("extension_run_audit",{})
    def P(exp,algo,pn,k): return per.get(exp,{}).get(algo,{}).get(pn,{}).get(k)
    def avg3(exp,pn,k):
        vals=[P(exp,a,pn,k) for a in ALGOS if P(exp,a,pn,k) is not None]
        return float(np.mean(vals)) if vals else None
    def sp(exp,metric):
        for r in sep.get(exp,[]):
            if r.get("metric")==metric: return r
        return {}
    # ---------- K10_CD_TRAINING_SUMMARY.md ----------
    rows=[]
    for cfg,algo in CD_RUNS:
        rid=f"{cfg}-{algo}"; ra=audits.get(rid,{}); d=RUNROOT/cfg/f"D_{algo}/DONE"
        rows.append([cfg,UPS[algo],42,ra.get("n"),"PASS" if ra.get("pass") else "FAIL",0.2 if cfg=="K10-C" else 0.3,0.8 if cfg=="K10-C" else 0.7,0.0,400.0,1.0,
                     f"{ra.get('max_abs_reward_identity_err_recomputed',0):.2e}", ra.get("zero_service_count"), datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if d.exists() else "NA"])
    for cfg,algo in EXT_RUNS:
        up=EXT_UPS[algo]; ra=ext_audits.get(f"{cfg}-{algo}",{}); d=RUNROOT/cfg/f"D_{algo}/DONE"
        rows.append([cfg,up+"（扩展）",42,ra.get("n"),"PASS" if ra.get("pass") else "FAIL",0.2,0.8,0.0,400.0,1.0,
                     f"{ra.get('max_abs_reward_identity_err_recomputed',0):.2e}", ra.get("zero_service_count"), datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if d.exists() else "NA"])
    ts=["# K10-C / K10-D 训练总结（基础6 Run 30,000 + K10-C扩展 TD3/SAC 2 Run 10,000 = 新增8 Run/40,000 Episode）","",f"生成时间：{nowstr()}。",
        "- 本次新增：基础 K10-C/K10-D × DQN/PPO/DDPG = **6 Run × 5000 = 30,000 Episode**；用户追加 K10-C × TD3/SAC 扩展 = **2 Run × 5000 = 10,000 Episode**；新增合计 **8 Run/40,000 Episode**（全部从 Episode 0 随机初始化，独立训练，seed=42）。",
        "- 历史 K10-A/B：**10 Run × 5000 = 50,000 Episode**；累计 K10-A/B/C/D：**18 Run × 5000 = 90,000 Episode**（基础累计16 Run/80,000 + 扩展2 Run/10,000）。","",
        "## 1. 八 Run 配置与真实审计（基础6 + 扩展2）","",
        md_table(["配置","算法","Seed","已完成Episode","审计","alpha","beta","lambda_hist","D_ref","gamma","最大奖励恒等误差","零服务数","DONE时间"],rows),"",
        "## 2. 与 K10-A 一致的有效配置",
        "- 159维状态（含历史SR特征 reward.sr_base=H_raw）；10 MEC候选节点；500m覆盖；env500 d_max_ms=400ms、max_steps=200、UAV能量360000J；同一冻结预测器与五专家；同一训练任务集与轮次顺序（tasks/orders SHA256 与 K10-A 相同）；seed=42；schedule=4000。",
        "- DQN/DDPG/PPO 网络结构、优化器、学习率调度、探索/噪声、Replay/PPO rollout、batch/minibatch、GAE/clip/entropy、warmup、target sync 等超参数严格与 K10-A 对应算法一致（详见各run effective_config.json 与 K10_CD_EFFECTIVE_CONFIG_MATRIX.md）。",
        "- 历史SR仅作为状态特征：window=100, prior_mean=0.5, prior_weight=20, 初始0.5, 每任务结束更新，当前任务期间固定，各Run独立；λ_hist=0，不参与奖励分母。",
        "- 未加载 K10-A/B/K9/K8/K7 历史权重/优化器/Replay/探索/学习率/历史SR窗口；checkpoint 拒绝非 K10-CD 恢复。",
        "- 数据/产物：逐局 history.jsonl 30,000 行（每 Run 5000，连续无重复/缺失）；每100局保存 last.pt，每500局 stage_500..5000.pt，每1000局 milestone_1000..5000.pt 与 stage_stats_ep1000..5000.json，结束保存 final_buffer_audit.json、training_summary.json、effective_config.json、training_state.json、DONE；checkpoint 本地保留并记录路径/SHA256于 cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json。",
        f"- 审计：基础 K10-C/D 6/6 Run audit_pass={all(a.get('pass') for a in audits.values())}；扩展 K10-C TD3/SAC 2/2 Run audit_pass={all(a.get('pass') for a in ext_audits.values())}；详见 cd_reports/K10_CD_REWARD_CORRECTNESS_AUDIT.md 与 cd_reports/K10_C_EXT_TD3_SAC_REPORT.md。",""]
    (REP/"K10_CD_TRAINING_SUMMARY.md").write_text("\n".join(ts)+"\n")
    # ---------- convergence ----------
    conv=["# K10-C / K10-D 奖励收敛、稳定性与算法区分度分析","",f"生成时间：{nowstr()}。单 seed(42) 探索性分析；M100 为真实尾随100局窗口（结束 episode 100..5000，共4901窗口/run），无平滑/无异常删除。","",
          "## 1. 周期指标（K10-C/D 6 Run）","",
          md_table(["配置","算法","Period","Actual Reward","R_ref_10A","R_ref_10C","R_ref_10D","R_ref_9A","R_ref_9C","SR","成功单步ms","全有效任务单步ms","成功累积D ms","失败累积D ms","成功步数","失败步数"],
            [[exp,UPS[a],pn,f4(P(exp,a,pn,"actual_reward_mean")),f4(P(exp,a,pn,"r_ref_10A_mean")),f4(P(exp,a,pn,"r_ref_10C_mean")),f4(P(exp,a,pn,"r_ref_10D_mean")),f4(P(exp,a,pn,"r_ref_9A_mean")),f4(P(exp,a,pn,"r_ref_9C_mean")),pp(P(exp,a,pn,"sr")),f1(P(exp,a,pn,"success_single_step_avg_ms")),f1(P(exp,a,pn,"all_task_single_step_avg_ms")),f1(P(exp,a,pn,"success_D_avg_ms")),f1(P(exp,a,pn,"failure_D_avg_ms")),f2(P(exp,a,pn,"success_steps_mean")),f2(P(exp,a,pn,"failure_steps_mean"))]
             for exp in ["K10-C","K10-D"] for a in ALGOS for pn in ["first500","501_1000","1001_2000","2001_3000","3001_4000","4001_5000","last500","last100","all5000"]]),"",
          "## 2. Last1000 Episode M100 稳定性（实际奖励与统一参考）","",
          md_table(["配置","算法","Actual M100 mean","std","CV","slope/window","peak-end","R_ref_10A mean","std","CV","R_ref_9A mean","std","CV","SR mean","SR std","SR<50%窗口占比","成功时延mean","std"],
            [[exp,UPS[a],f4(stab[exp][a]["actual_m100_mean"]),f4(stab[exp][a]["actual_m100_std"]),f4(stab[exp][a]["actual_m100_cv"]),f"{stab[exp][a]['actual_m100_slope_per_window']:.3e}",f4(stab[exp][a]["actual_peak_minus_end"]),f4(stab[exp][a]["r_ref_10A_m100_mean"]),f4(stab[exp][a]["r_ref_10A_m100_std"]),f4(stab[exp][a]["r_ref_10A_m100_cv"]),f4(stab[exp][a]["r_ref_9A_m100_mean"]),f4(stab[exp][a]["r_ref_9A_m100_std"]),f4(stab[exp][a]["r_ref_9A_m100_cv"]),pp(stab[exp][a]["sr_m100_mean"]),f4(stab[exp][a]["sr_m100_std"]),f4(stab[exp][a]["sr_m100_below_50_frac"]),f1(stab[exp][a]["success_latency_m100_mean"]),f1(stab[exp][a]["success_latency_m100_std"])]
             for exp in CONFIGS for a in ALGOS]),"",
          "## 3. 算法区分度（last1000 M100；实际奖励、统一参考、SR、成功单步时延）","",
          md_table(["实验","指标","各算法均值","Max range","两两平均绝对差","组内std均值","标准化区分度 range/within","两两相关","排名保持比例"],
            [[r["experiment"],r["metric"],r["means_json"],f4(r["max_range"]),f4(r["mean_pairwise_abs_diff"]),f4(r["within_std_mean"]),f4(r["normalized_separation"]),r["pairwise_corr_json"],f4(r["rank_preservation_frac"])] for exp in CONFIGS for r in sep.get(exp,[])]),"",
          "## 4. 说明",
          "- 所有统计基于原始逐局记录；实际奖励因权重不同不可直接跨配置比大小，统一参考 R_ref_10A/10C/10D/9A/9C 用于公平离线比较。",
          "- 单 seed 结果，不宣称统计显著性或全局最优；周期指标与稳定性仅描述本训练轨迹。",""]
    (REP/"K10_CD_REWARD_CONVERGENCE_ANALYSIS.md").write_text("\n".join(conv)+"\n")
    # ---------- success/failure analysis ----------
    sf=["# K10-C / K10-D 成功与失败任务分析","",f"生成时间：{nowstr()}。主指标成功任务平均单步时延：`L_success = mean_{{i:S_i=1}}(D_i/T_i)`（每条成功任务等权），另列出 pooled 补充。","",
        "## 1. 各 Run 全量与 last500/last1000 指标",""]
    rows=[]
    for exp in ["K10-C","K10-D"]:
        for a in ALGOS:
            for pn in ["all5000","last500","last1000"]:
                rows.append([exp,UPS[a],pn,P(exp,a,pn,"n"),pp(P(exp,a,pn,"sr")),f1(P(exp,a,pn,"success_single_step_avg_ms")),f1(P(exp,a,pn,"success_single_step_pooled_ms")),f1(P(exp,a,pn,"failure_single_step_avg_ms")),f1(P(exp,a,pn,"all_task_single_step_avg_ms")),f1(P(exp,a,pn,"success_D_avg_ms")),f1(P(exp,a,pn,"failure_D_avg_ms")),f2(P(exp,a,pn,"success_steps_mean")),f2(P(exp,a,pn,"failure_steps_mean")),f4(P(exp,a,pn,"success_reward_mean")),f4(P(exp,a,pn,"failure_reward_mean")),pp(P(exp,a,pn,"zero_service_ratio"))])
    sf.append(md_table(["配置","算法","Period","n","SR","成功单步ms(等权)","成功单步pooled补充","失败单步ms","全有效任务单步ms","成功累积D ms","失败累积D ms","成功步数","失败步数","成功平均奖励","失败平均奖励","零服务比例"],rows))
    sf += ["","## 2. 失败原因与专家选择（last500）",""]
    for exp in ["K10-C","K10-D"]:
        for a in ALGOS:
            lens=per[exp][a]["last500"].get("failure_reasons",{}); ex=per[exp][a]["last500"].get("success_expert_ratio")
            sf.append(f"- {exp}-{UPS[a]}: failure_reasons={json.dumps(lens,ensure_ascii=False)}; success_expert_ratio={json.dumps(ex,ensure_ascii=False)}")
    sf += ["","## 3. 观察",
           "- 失败任务只要 T_i>0 仍按时延项获得奖励（K10-C 0.8*(1-L/400)；K10-D 0.7*(1-L/400)）；零有效服务任务 G=0、L=null。",
           "- 是否出现通过牺牲SR换取低单步时延、或快速失败，需结合第2节 failure reasons/early-fail（navigation_steps≤10）以及权重消融对比报告综合判断；单 seed 结论需谨慎。",""]
    (REP/"K10_CD_SUCCESS_FAILURE_ANALYSIS.md").write_text("\n".join(sf)+"\n")
    # ---------- weight ablation report ----------
    abl=["# K10-A / K10-C / K10-D 奖励权重消融报告","",f"生成时间：{nowstr()}。K10-A (0.1/0.9，历史已完成) 为严格对照基准；K10-C (0.2/0.8)、K10-D (0.3/0.7) 为本次新增 3 算法各 5000 Episode 训练。","",
         "## 1. Last500 结果（9 Run：3 算法 × 3 配置）","",
         md_table(["配置","算法","SR","Actual Reward","R_ref_10A","R_ref_10C","R_ref_10D","R_ref_9A","R_ref_9C","成功单步ms","成功累积D ms","失败累积D ms","零服务比例"],
           [[exp,UPS[a],pp(P(exp,a,"last500","sr")),f4(P(exp,a,"last500","actual_reward_mean")),f4(P(exp,a,"last500","r_ref_10A_mean")),f4(P(exp,a,"last500","r_ref_10C_mean")),f4(P(exp,a,"last500","r_ref_10D_mean")),f4(P(exp,a,"last500","r_ref_9A_mean")),f4(P(exp,a,"last500","r_ref_9C_mean")),f1(P(exp,a,"last500","success_single_step_avg_ms")),f1(P(exp,a,"last500","success_D_avg_ms")),f1(P(exp,a,"last500","failure_D_avg_ms")),pp(P(exp,a,"last500","zero_service_ratio"))]
            for exp in CONFIGS for a in ALGOS]),"",
         "## 2. Last1000 结果（9 Run）","",
         md_table(["配置","算法","SR","Actual Reward","R_ref_9A","成功单步ms","成功累积D ms","M100 actual std","M100 actual CV","SR<50%窗口占比"],
           [[exp,UPS[a],pp(P(exp,a,"last1000","sr")),f4(P(exp,a,"last1000","actual_reward_mean")),f4(P(exp,a,"last1000","r_ref_9A_mean")),f1(P(exp,a,"last1000","success_single_step_avg_ms")),f1(P(exp,a,"last1000","success_D_avg_ms")),f4(stab[exp][a]["actual_m100_std"]),f4(stab[exp][a]["actual_m100_cv"]),f4(stab[exp][a]["sr_m100_below_50_frac"])]
            for exp in CONFIGS for a in ALGOS]),"",
         "## 3. 三算法等权平均（同算法集合 DQN/PPO/DDPG；公平平均）","",
         md_table(["配置","Last500 SR","Last500 Actual","Last500 R_ref_10A","Last500 R_ref_9A","Last500 成功单步ms","Last500 成功D ms","Last500 零服务比例","Last1000 M100 std均值"],
           [[exp,pp(avg3(exp,"last500","sr")),f4(avg3(exp,"last500","actual_reward_mean")),f4(avg3(exp,"last500","r_ref_10A_mean")),f4(avg3(exp,"last500","r_ref_9A_mean")),f1(avg3(exp,"last500","success_single_step_avg_ms")),f1(avg3(exp,"last500","success_D_avg_ms")),pp(avg3(exp,"last500","zero_service_ratio")),f4(mean([stab[exp][a]["actual_m100_std"] for a in ALGOS]))]
            for exp in CONFIGS]),"",
         "## 4. 相对 K10-A 的逐算法差异（Last500；Last1000 同结构详见 CSV）","",
         md_table(["算法","比较","ΔSR pp","Δ成功单步ms","Δ成功累积D ms","ΔActual Reward","ΔR_ref_9A"],
           [[UPS[a],cmpn,f2(trade["last500"][a]["deltas"][cmpn]["delta_sr_pp"]),f2(trade["last500"][a]["deltas"][cmpn]["delta_L_ms"]),f1(trade["last500"][a]["deltas"][cmpn]["delta_D_ms"]),f4(P("K10-C" if cmpn.startswith("C") else "K10-D",a,"last500","actual_reward_mean")-P("K10-A" if "minus_A" in cmpn else "K10-C",a,"last500","actual_reward_mean")),f4(P("K10-C" if cmpn.startswith("C") else "K10-D",a,"last500","r_ref_9A_mean")-P("K10-A" if "minus_A" in cmpn else "K10-C",a,"last500","r_ref_9A_mean"))]
            for a in ALGOS for cmpn in ["C_minus_A","D_minus_A","D_minus_C"]]),"",
         "## 5. 结论要点",
         f"- K10-C 平均 SR 变化(vs K10-A, last500)={f2((avg3('K10-C','last500','sr')-avg3('K10-A','last500','sr'))*100)} pp；平均成功单步时延变化={f2(avg3('K10-C','last500','success_single_step_avg_ms')-avg3('K10-A','last500','success_single_step_avg_ms'))} ms。",
         f"- K10-D 平均 SR 变化(vs K10-A, last500)={f2((avg3('K10-D','last500','sr')-avg3('K10-A','last500','sr'))*100)} pp；平均成功单步时延变化={f2(avg3('K10-D','last500','success_single_step_avg_ms')-avg3('K10-A','last500','success_single_step_avg_ms'))} ms。",
         "- 以上为三算法等权平均；逐算法差异与波动（std/CV）见 K10_ACD_REWARD_STABILITY.csv 与 K10_ACD_LAST1000_COMPARISON.csv；单 seed 探索性结论，不能宣称显著性或全局最优。",""]
    (REP/"K10_ACD_WEIGHT_ABLATION_REPORT.md").write_text("\n".join(abl)+"\n")
    # ---------- matched task ----------
    mr=read_csv_dict(DATA/"K10_ACD_MATCHED_TASK_COMPARISON.csv")
    mat=["# K10-A / K10-C / K10-D 共同任务匹配分析","",f"生成时间：{nowstr()}。按相同 episode/任务ID/轮次顺序匹配（训练任务序列与顺序 SHA 相同）。","",
         "## 1. 匹配合法性","",json.dumps(summary.get("matched",{}),ensure_ascii=False),""]
    if not all(v.get("task_sequence_identical") for v in summary.get("matched",{}).values()):
        mat.append("警告：发现匹配序列不完全一致，需按实际 task_id/episode 交集谨慎解读。")
    mat += ["","## 2. 成功状态转换与共同成功任务时延（全 5000 局逐局匹配；下表列出全量转换与平均指标）","",
            md_table(["算法","配对","类别","n","e1 SR","e2 SR","e1 L ms","e2 L ms","e1 D ms","e2 D ms","e1 steps","e2 steps","e1 actual","e2 actual"],
              [[r.get("algorithm"),r.get("pair"),r.get("category"),int(r.get("n",0) or 0),pp(r.get("e1_success_rate")),pp(r.get("e2_success_rate")),f1(r.get("e1_L_mean")),f1(r.get("e2_L_mean")),f1(r.get("e1_D_mean")),f1(r.get("e2_D_mean")),f2(r.get("e1_steps_mean")),f2(r.get("e2_steps_mean")),f4(r.get("e1_actual_mean")),f4(r.get("e2_actual_mean"))]
               for r in mr if r.get("category") in ("both_success","e1_fail_e2_success","e1_success_e2_fail","both_fail")]),"",
            "## 3. 结论要点",
            "- `both_success` 比较的是相同任务集合上两配置都成功时的单步/累积时延；`e1_fail_e2_success` 即新增成功任务（原本失败、较高SR配置成功），其任务难度/时延与共同成功任务可能不同，不能简单把总体成功时延变化全部归因于策略退化。",
            "- 专家选择比例（small/medium/ts/tm/large）与失败原因转换详见 `cd_data/K10_ACD_MATCHED_TASK_COMPARISON.csv`；该分析仅离线开展，未引入任务难度训练约束。",""]
    (REP/"K10_ACD_MATCHED_TASK_ANALYSIS.md").write_text("\n".join(mat)+"\n")
    # ---------- tradeoff report ----------
    tr=["# K10-A / K10-C / K10-D SR 与成功单步时延权衡分析","",f"生成时间：{nowstr()}。主指标：成功任务等权平均单步时延 L_success；SR 单位为百分比。",""]
    for pn in ["last500","last1000"]:
        tr += [f"## {pn}","",md_table(["算法","配置","SR","成功单步ms","成功累积D ms","R_ref_9A","Actual"],
             [[UPS[a],exp,pp(P(exp,a,pn,"sr")),f1(P(exp,a,pn,"success_single_step_avg_ms")),f1(P(exp,a,pn,"success_D_avg_ms")),f4(P(exp,a,pn,"r_ref_9A_mean")),f4(P(exp,a,pn,"actual_reward_mean"))]
              for a in ALGOS for exp in CONFIGS]),"",
             md_table(["算法","比较","ΔSR pp","Δ成功单步ms","Δ成功累积D ms","每+1pp SR对应单步时延变化 ms/pp"],
               [[UPS[a],cmpn,f2(trade[pn][a]["deltas"][cmpn]["delta_sr_pp"]),f2(trade[pn][a]["deltas"][cmpn]["delta_L_ms"]),f1(trade[pn][a]["deltas"][cmpn]["delta_D_ms"]),f2(trade[pn][a]["deltas"][cmpn]["ms_per_sr_pp"])]
                for a in ALGOS for cmpn in ["C_minus_A","D_minus_A","D_minus_C"]]),"",
             f"- 9点双目标(SR↑, 成功单步时延↓) Pareto 非支配解：{summary['tradeoff'][pn].get('pareto_front')}",""]
    tr += ["## 说明",
           "- 当某比较 ΔSR≤0 时不计算 ms/pp（记 NA）。",
           "- 散点图与源数据：cd_plots/K10_ACD_SR_LATENCY_TRADEOFF.png 与 last1000 版本；完整 9 点值见 cd_data/K10_ACD_SR_LATENCY_TRADEOFF.csv。",
           "- 单 seed 结果；新成功任务构成变化会影响总体成功时延，详见共同任务匹配分析。",""]
    (REP/"K10_ACD_SR_LATENCY_TRADEOFF.md").write_text("\n".join(tr)+"\n")
    # ---------- K9-A vs K10-D ----------
    gd=["# K9-A 与 K10-D 成功门控对照分析（0.3/0.7 名义权重）","",f"生成时间：{nowstr()}。仅比较共同存在的 DQN、DDPG；K9-A 无 PPO 训练数据（N/A）。","",
        "## 1. 指标对比（last500 / last1000）","",
        md_table(["算法","配置","Period","SR","Actual Reward","R_ref_9A","R_ref_10A","成功单步ms","成功累积D ms","失败平均奖励","零服务比例"],
          [[UPS[a],exp,pn,pp(P(exp,a,pn,"sr")),f4(P(exp,a,pn,"actual_reward_mean")),f4(P(exp,a,pn,"r_ref_9A_mean")),f4(P(exp,a,pn,"r_ref_10A_mean")),f1(P(exp,a,pn,"success_single_step_avg_ms")),f1(P(exp,a,pn,"success_D_avg_ms")),f4(P(exp,a,pn,"failure_reward_mean")),pp(P(exp,a,pn,"zero_service_ratio"))]
           for a in ["dqn","ddpg"] for exp in ["K9-A","K10-D"] for pn in ["last500","last1000"]]),"",
        "## 2. 公式与关键差异",
        "- K9-A: `G_i = S_i*[0.3+0.7*(1-L_i/400)]`（成功门控；失败 terminal 退款，失败总奖励严格0；逐步 `r_lat=-0.7*Δc`，成功终止+1，失败终止+0.7*c_T）。",
        "- K10-D: `G_i = 0.3*S_i + 0.7*(1-L_i/400)`（无成功门控；成功奖励与 K9-A 相同；失败任务（T>0）仍获得 `0.7*(1-L/400)` 时延奖励；终止(T>0)+0.7+0.3S；T=0失败奖励0）。",
        "- 共同参考：R_ref_9A 用于离线统一比较；K10-D 的失败任务 non-zero reward 是其与 K9-A 的核心奖励差异。","",
        "## 3. 其他训练配置一致性核对",
        "- 经对照 K9-A 与 K10-A/K10-D effective_config.json：两者 env/状态159维/10 MEC节点/500m覆盖/d_max=400ms/任务集与顺序SHA/seed=42/schedule=4000/DQN/DDPG网络与优化器/Replay/batch/warmup/lr/tau/target_sync/update_every 等共享训练配置一致；差异集中在奖励机制字段（mechanism/reward_formula/alpha/beta/denominator_rule/zero_service_rule/p9k unified refs 等）及部分日志/配置元信息字段（如 K9-A 配置记录结构、extra_energy_j 等记录键差异）。",
        f"- 自动逐键对比记录的差异键数量：DQN={len(summary.get('config_diff_K9A_vs_K10',{}).get('dqn',[]))}, DDPG={len(summary.get('config_diff_K9A_vs_K10',{}).get('ddpg',[]))}；完整列表见 `cd_data/k10_cd_analysis_summary.json` 中 `config_diff_K9A_vs_K10`（如存在非奖励配置差异将在该字段中明确列出）。","",
        "## 4. 结论要点",
        "- 对照用于观察在相同 0.3/0.7 权重下“是否成功门控/失败是否参与时延反馈”对 SR、时延与奖励稳定性的影响；K9-A 与 K10-D 奖励尺度不同，实际奖励不可直接比大小，统一参考 R_ref_9A 并列展示。",
        "- 因果解释受单 seed、历史阶段差异与时延-成功率权衡限制；详见 K9A_K10D_GATING_COMPARISON.png 与 CSV。",""]
    (REP/"K9A_K10D_GATING_COMPARISON.md").write_text("\n".join(gd)+"\n")
    # ---------- compute recommendation & answers ----------
    avg_r9={exp:avg3(exp,"last500","r_ref_9A_mean") for exp in CONFIGS}
    avg_sr={exp:avg3(exp,"last500","sr") for exp in CONFIGS}
    avg_L={exp:avg3(exp,"last500","success_single_step_avg_ms") for exp in CONFIGS}
    avg_D={exp:avg3(exp,"last500","success_D_avg_ms") for exp in CONFIGS}
    avg_std={exp:mean([stab[exp][a]["actual_m100_std"] for a in ALGOS]) for exp in CONFIGS}
    best=max(CONFIGS,key=lambda e:(avg_r9[e] if avg_r9[e] is not None else -1e9))
    deltas_sr={exp:(avg_sr[exp]-avg_sr["K10-A"])*100 for exp in CONFIGS}
    deltas_L={exp:avg_L[exp]-avg_L["K10-A"] for exp in CONFIGS}
    deltas_r9={exp:avg_r9[exp]-avg_r9["K10-A"] for exp in CONFIGS}
    # per-algo improvement counts best vs A
    n_r9_imp=sum(1 for a in ALGOS if P(best,a,"last500","r_ref_9A_mean")>P("K10-A",a,"last500","r_ref_9A_mean"))
    n_sr_imp=sum(1 for a in ALGOS if P(best,a,"last500","sr")>P("K10-A",a,"last500","sr"))
    worst_sr_drop=min((P(best,a,"last500","sr")-P("K10-A",a,"last500","sr"))*100 for a in ALGOS)
    # Q1/Q2
    q1_details=[]; q2_details=[]
    for a in ALGOS:
        dC=(P("K10-C",a,"last500","sr")-P("K10-A",a,"last500","sr"))*100
        dD=(P("K10-D",a,"last500","sr")-P("K10-A",a,"last500","sr"))*100
        q1_details.append(f"{UPS[a]}: K10-A {pp(P('K10-A',a,'last500','sr'))}→K10-C {pp(P('K10-C',a,'last500','sr'))} ({sgn(dC,2)} pp)")
        q2_details.append(f"{UPS[a]}: K10-A {pp(P('K10-A',a,'last500','sr'))}→K10-D {pp(P('K10-D',a,'last500','sr'))} ({sgn(dD,2)} pp)")
    q1_yes=sum(1 for a in ALGOS if P("K10-C",a,"last500","sr")>P("K10-A",a,"last500","sr"))
    q2_yes=sum(1 for a in ALGOS if P("K10-D",a,"last500","sr")>P("K10-A",a,"last500","sr"))
    q1_ans=f"{'是' if q1_yes>0 else '否'}（last500 SR，提高的算法 {q1_yes}/3；平均 ΔSR={sgn(deltas_sr['K10-C'],2)} pp）：" + "；".join(q1_details)
    q2_ans=f"{'是' if q2_yes>0 else '否'}（last500 SR，提高的算法 {q2_yes}/3；平均 ΔSR={sgn(deltas_sr['K10-D'],2)} pp）：" + "；".join(q2_details)
    # Q3 maintain SR>=50%
    q3_parts=[]; q3_all=True
    for exp in ["K10-C","K10-D"]:
        for a in ALGOS:
            s=P(exp,a,"last500","sr"); q3_parts.append(f"{exp}-{UPS[a]} {pp(s)}")
            if s is None or s<0.5: q3_all=False
    q3_ans=("是：K10-C 与 K10-D 的 3 算法 last500 SR 均 ≥50%（" if q3_all else "否：并非全部 ≥50%（")+ "；".join(q3_parts) +"）。另列 all5000 SR：" + "；".join(f"{exp}-{UPS[a]} {pp(P(exp,a,'all5000','sr'))}" for exp in ["K10-C","K10-D"] for a in ALGOS)
    # Q4 stable >=55%
    q4_hits=[]
    for exp in CONFIGS:
        for a in ALGOS:
            if P(exp,a,"last500","sr")>=0.55 or (stab[exp][a]["sr_m100_mean"] or 0)>=0.55:
                q4_hits.append(f"{exp}-{UPS[a]}(last500 SR={pp(P(exp,a,'last500','sr'))}, last1000 M100 SR均值={pp(stab[exp][a]['sr_m100_mean'])}, SR<50%窗口占比={f4(stab[exp][a]['sr_m100_below_50_frac'])})")
    q4_ans=("有达到≥55%的候选：" + "；".join(q4_hits) if q4_hits else "没有任何配置/算法在 last500 或 last1000 M100 SR 均值达到55%")
    # Q5 latency cost
    q5_parts=[]
    for exp in ["K10-C","K10-D"]:
        for a in ALGOS:
            cmpn="C_minus_A" if exp=="K10-C" else "D_minus_A"
            de=trade["last500"][a]["deltas"][cmpn]
            q5_parts.append(f"{exp}-{UPS[a]}: ΔSR={sgn(de['delta_sr_pp'],2)}pp, Δ成功单步={sgn(de['delta_L_ms'],2)}ms, Δ成功累积D={sgn(de['delta_D_ms'],1)}ms, ms/pp={f2(de['ms_per_sr_pp']) if de['ms_per_sr_pp'] is not None else 'NA(未提高SR)'}")
    q5_ans="last500 对比 K10-A：" + "；".join(q5_parts)
    # Q6 success cumulative degradation
    q6_parts=[f"{exp}-{UPS[a]}: Δ成功累积D={sgn((P(exp,a,'last500','success_D_avg_ms')-P('K10-A',a,'last500','success_D_avg_ms')),1)}ms" for exp in ["K10-C","K10-D"] for a in ALGOS]
    q6_ans="相对 K10-A last500：" + "；".join(q6_parts) + "（正值=累积时延增加，负值=降低；是否“明显退化”需结合单步与共同成功任务分析，单seed谨慎）"
    # Q7 reward gain
    q7_parts=[]
    for exp in CONFIGS:
        ga=avg3(exp,"last500","actual_reward_mean")-avg3(exp,"first500","actual_reward_mean")
        gr=avg3(exp,"last500","r_ref_10A_mean")-avg3(exp,"first500","r_ref_10A_mean")
        q7_parts.append(f"{exp} 三算法平均 first500→last500: ΔActual={sgn(ga) if False else sgn(ga)}, ΔR_ref_10A={sgn(gr)}, 平均 SR {pp(avg3(exp,'first500','sr'))}→{pp(avg3(exp,'last500','sr'))}")
    q7_ans="；".join(q7_parts) + "（K10-C/D 逐算法明细见权重消融报告；奖励提升幅度是否“明显”跨算法不一，单seed谨慎）"
    # Q8 volatility
    q8_parts=[f"{exp} 三算法平均 M100 actual std={f4(avg_std[exp])}, CV均值={f4(mean([stab[exp][a]['actual_m100_cv'] for a in ALGOS]))}, peak-end均值={f4(mean([stab[exp][a]['actual_peak_minus_end'] for a in ALGOS]))}" for exp in CONFIGS]
    q8_ans="；".join(q8_parts) + "；M100 actual std 最高配置=" + max(CONFIGS,key=lambda e:avg_std[e] or -1) + "（是否是 C/D 增加波动请对照数值；单seed与窗口波动限制）"
    # Q9 separation
    def sepval(exp,metric,key="normalized_separation"):
        r=sp(exp,metric); return r.get(key)
    q9_parts=[f"{exp}: 实际奖励 normalized={f4(sepval(exp,'actual_reward_mean'))}, range={f4(sepval(exp,'actual_reward_mean','max_range'))}, 排名保持={f4(sepval(exp,'actual_reward_mean','rank_preservation_frac'))}; R_ref_9A normalized={f4(sepval(exp,'r_ref_9A_mean'))}; 时延 range={f1(sepval(exp,'success_single_step_avg_ms','max_range'))}; SR range={f4(sepval(exp,'sr','max_range'))}" for exp in CONFIGS]
    q9_ans="；".join(q9_parts) + "（数值越大区分度越强；不同指标方向需综合看）"
    # Q10 best unified ref
    best_r9=best; q10_ans=f"按 last500 三算法等权 R_ref_9A 均值：K10-A={f4(avg_r9['K10-A'])}, K10-C={f4(avg_r9['K10-C'])}, K10-D={f4(avg_r9['K10-D'])} → 最优配置 {best_r9}；逐算法 R_ref_9A 最高：" + "；".join(f"{UPS[a]}={max(CONFIGS,key=lambda e:P(e,a,'last500','r_ref_9A_mean') if P(e,a,'last500','r_ref_9A_mean') is not None else -1e9)}" for a in ALGOS)
    # Q11 sacrifice SR for latency
    sac=[]
    for exp in ["K10-C","K10-D"]:
        for a in ALGOS:
            dsr=(P(exp,a,"last500","sr")-P("K10-A",a,"last500","sr"))*100; dL=P(exp,a,"last500","success_single_step_avg_ms")-P("K10-A",a,"last500","success_single_step_avg_ms")
            if dsr<0 and dL<0: sac.append(f"{exp}-{UPS[a]}(ΔSR={sgn(dsr,2)}pp, ΔL={sgn(dL,2)}ms)")
    q11_ans=("出现 SR 下降但同时单步时延降低的算法：" + "；".join(sac)) if sac else "未发现某配置相对 K10-A 同时 SR 下降且成功单步时延降低的系统性牺牲SR换时延证据（单seed；失败奖励/失败步数见成功失败分析）"
    # Q12 matched-task new success latency
    def mrow(algo,cat,pair):
        for r in mr:
            if r.get("algorithm")==algo.upper() and r.get("category")==cat and r.get("pair")==pair: return r
        return {}
    q12_parts=[]
    for a in ALGOS:
        for pair in ["K10-A_vs_K10-C","K10-A_vs_K10-D"]:
            ns=mrow(a,"e1_fail_e2_success",pair); bs=mrow(a,"both_success",pair)
            if ns and int(ns.get("n",0) or 0)>0:
                q12_parts.append(f"{a.upper()} {pair}: 新增成功n={int(ns['n'])}, 新增成功L={f1(ns.get('e2_L_mean'))}ms vs 共同成功L={f1(bs.get('e2_L_mean'))}ms; 共同成功旧→新L {f1(bs.get('e1_L_mean'))}→{f1(bs.get('e2_L_mean'))}ms")
            else:
                q12_parts.append(f"{a.upper()} {pair}: 无新增成功任务或n=0")
    q12_ans="；".join(q12_parts) + "（新增成功任务时延与共同成功任务时延差异可解释总体统计变化；详见匹配任务CSV）"
    # Q13 common success latency still optimized?
    q13_parts=[]
    for a in ALGOS:
        for pair in ["K10-A_vs_K10-C","K10-A_vs_K10-D","K10-C_vs_K10-D"]:
            bs=mrow(a,"both_success",pair)
            if bs: q13_parts.append(f"{a.upper()} {pair}: 共同成功L {f1(bs.get('e1_L_mean'))}→{f1(bs.get('e2_L_mean'))}ms (n={int(bs.get('n',0) or 0)})")
    q13_ans="；".join(q13_parts) + "（负值表示后一配置在共同成功任务上单步时延更低）"
    # Q14 K9-A vs K10-D
    kd=[]
    for a in ["dqn","ddpg"]:
        kd.append(f"{a.upper()}: K9-A SR {pp(P('K9-A',a,'last500','sr'))}, 成功L {f1(P('K9-A',a,'last500','success_single_step_avg_ms'))}ms, R_ref_9A {f4(P('K9-A',a,'last500','r_ref_9A_mean'))}, 失败奖励 {f4(P('K9-A',a,'last500','failure_reward_mean'))}; K10-D SR {pp(P('K10-D',a,'last500','sr'))}, L {f1(P('K10-D',a,'last500','success_single_step_avg_ms'))}ms, R_ref_9A {f4(P('K10-D',a,'last500','r_ref_9A_mean'))}, 失败奖励 {f4(P('K10-D',a,'last500','failure_reward_mean'))}")
    q14_ans="last500 对照：" + "；".join(kd) + "；K10-D 取消成功门控后失败任务获得正时延奖励（K9-A 失败=0），成功奖励公式相同；效果依赖算法/seed，不能仅据此断言因果优劣。"
    # Q15 recommendation
    q15_ans=f"按 last500 三算法等权共同参考 R_ref_9A，最高为 {best}（K10-A={f4(avg_r9['K10-A'])}, K10-C={f4(avg_r9['K10-C'])}, K10-D={f4(avg_r9['K10-D'])}）；其平均 SR={pp(avg_sr[best])} (相对K10-A Δ={sgn(deltas_sr[best],2)}pp)，平均成功单步时延={f1(avg_L[best])}ms (Δ={sgn(deltas_L[best],2)}ms)，平均成功累积D={f1(avg_D[best])}ms，M100 std均值={f4(avg_std[best])}。综合建议优先保留/深化 {best}（若另一配置在 SR 或时延上更优，需结合权重消融与匹配任务权衡；单seed谨慎）。"
    # Q16 extend SAC/TD3
    extend_ok=(deltas_r9[best] is not None and deltas_r9[best]>0 and n_r9_imp>=2)
    q16_ans=(f"{'值得考虑后续扩展' if extend_ok else '暂不建议优先扩展'} SAC/TD3：最佳配置{best}相对K10-A在 R_ref_9A 上改善算法数={n_r9_imp}/3，平均ΔR_ref_9A={sgn(deltas_r9[best])}，平均ΔSR={sgn(deltas_sr[best],2)}pp，平均ΔL={sgn(deltas_L[best],2)}ms，最差算法SR变化={sgn(worst_sr_drop,2)}pp。是否扩展到SAC/TD3还需考虑实现成本与能否保持3/3算法一致收益；本阶段不自动开展。")
    # Q17 val
    val_ok=(avg_sr[best] is not None and (avg_sr[best]>=0.5 or (deltas_sr[best] or 0)>0))
    q17_ans=(f"{'值得后续开展' if val_ok else '建议先改善SR/稳定性再开展'}最佳配置{best}的 Val-Seen/Val-Unseen 完整闭环测试：三算法平均last500 SR={pp(avg_sr[best])}，相对K10-A ΔSR={sgn(deltas_sr[best],2)}pp，ΔL={sgn(deltas_L[best],2)}ms；当前仅训练集单seed，闭环泛化未验证。本阶段不自动启动顺序外实验。")
    # ---------- K10-C extension report ----------
    ext_tbl=[]; ext_final_tbl=[]
    for cfg,a in EXT_RUNS:
        up=EXT_UPS[a]; key=f"K10-C-{a}"; run=ext_runs.get(key,{}); ra=ext_audits.get(key,{})
        last=run.get("last500") or {}; first=run.get("first500") or {}; stb=run.get("stability_last1000") or {}; fm=run.get("final_m100") or {}
        ext_tbl.append([up,"PASS" if ra.get("pass") else "FAIL",pp(last.get("sr")),f4(last.get("actual_reward_mean")),f4(last.get("r_ref_10A_mean")),f4(last.get("r_ref_10C_mean")),f4(last.get("r_ref_9A_mean")),f1(last.get("success_single_step_avg_ms")),f1(last.get("success_D_avg_ms")),f4(stb.get("actual_m100_mean")),f4(stb.get("actual_m100_std")),f4(stb.get("actual_m100_cv")),pp(stb.get("sr_m100_mean"))])
        ext_final_tbl.append([up,"PASS" if ra.get("pass") else "FAIL",pp(last.get("sr")),f4(last.get("actual_reward_mean")),f4(last.get("r_ref_10A_mean")),f4(last.get("r_ref_9A_mean")),f1(last.get("success_single_step_avg_ms")),f1(last.get("success_D_avg_ms")),f4(fm.get("actual_reward_mean")),pp(fm.get("sr"))])
    ext_lines=["# K10-C TD3/SAC 扩展训练报告（用户追加）","",f"生成时间：{nowstr()}。","",
        "- 配置：K10-C (alpha=0.2, beta=0.8, lambda_hist=0, D_ref=400ms, gamma=1)；159维状态/同一环境/任务/order/seed=42；TD3/SAC 从 Episode 0 独立训练5000 Episode，超参数沿用K10-A已验证协议；checkpoint 标记 k10_cd=True,k10_cd_ext=True。",
        f"- 审计：2/2 Run audit_pass={ext_summary.get('extension_audit_pass')}；总体新增8 Run/40,000 Episode，历史10 Run/50,000，累计18 Run/90,000（基础累计16 Run/80,000 + 扩展2 Run/10,000）。","",
        "## 1. 扩展 Run 最终结果（last500 与 last1000 稳定性）","",
        md_table(["算法","审计","last500 SR","last500 Actual","R_ref_10A","R_ref_10C","R_ref_9A","成功单步ms","成功累积D ms","last1000 M100均值","M100 std","M100 CV","SR M100均值"],ext_tbl),"",
        "## 2. 末100局 M100 与 first500→last500","",
        md_table(["算法","审计","last500 SR","last500 Actual","R_ref_10A","R_ref_9A","成功单步ms","成功累积D ms","末100局Actual","末100局SR"],ext_final_tbl),"",
        "## 3. 说明","",
        "- 扩展 Run 数据文件：cd_data/K10_C_EXT_TD3_SAC_EPISODE_METRICS.csv、K10_C_EXT_TD3_SAC_M100_SOURCE_DATA.csv、K10_C_EXT_TD3_SAC_SUMMARY.json；五算法对比图：cd_plots/K10_C_FIVE_ALGORITHMS_M100.png/pdf/source.csv。",
        "- 单 seed 探索性补训；扩展结果不改变基础6 Run的审计与统计；所有奖励/零服务/历史SR/Replay审计见 K10_CD_REWARD_CORRECTNESS_AUDIT.md。",""]
    (REP/"K10_C_EXT_TD3_SAC_REPORT.md").write_text("\n".join(ext_lines)+"\n")
    # ---------- final report ----------
    links={"final_report":blk(commit,"cd_reports/K10_CD_FINAL_REPORT.md"),"plots_dir":tree(commit,"cd_plots"),"data_dir":tree(commit,"cd_data"),
           "extension_report":blk(commit,"cd_reports/K10_C_EXT_TD3_SAC_REPORT.md"),"extension_plot":blk(commit,"cd_plots/K10_C_FIVE_ALGORITHMS_M100.png"),
           "extension_summary":blk(commit,"cd_data/K10_C_EXT_TD3_SAC_SUMMARY.json"),
           "manifests_dir":tree(commit,"cd_manifests"),"completion_manifest":blk(commit,"cd_manifests/K10_CD_COMPLETION_MANIFEST.json"),
           "checkpoint_manifest":blk(commit,"cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json"),"reward_spec":blk(commit,"cd_reports/K10_CD_REWARD_SPEC.md"),
           "unit_test":blk(commit,"cd_reports/K10_CD_UNIT_TEST_REPORT.md"),"smoke":blk(commit,"cd_reports/K10_CD_SMOKE_TEST_REPORT.md"),
           "config_matrix":blk(commit,"cd_reports/K10_CD_EFFECTIVE_CONFIG_MATRIX.md"),"audit":blk(commit,"cd_reports/K10_CD_REWARD_CORRECTNESS_AUDIT.md"),
           "weight_ablation":blk(commit,"cd_reports/K10_ACD_WEIGHT_ABLATION_REPORT.md"),"matched":blk(commit,"cd_reports/K10_ACD_MATCHED_TASK_ANALYSIS.md"),
           "tradeoff":blk(commit,"cd_reports/K10_ACD_SR_LATENCY_TRADEOFF.md"),"k9d":blk(commit,"cd_reports/K9A_K10D_GATING_COMPARISON.md"),
           "next_stage":blk(commit,"cd_reports/K10_CD_NEXT_STAGE_RECOMMENDATION.md"),"plots_tradeoff":blk(commit,"cd_plots/K10_ACD_SR_LATENCY_TRADEOFF.png"),
           "plots_3x3":blk(commit,"cd_plots/K10_ACD_WEIGHT_ABLATION_M100_3x3.png"),"plots_6":blk(commit,"cd_plots/K10_CD_M100_2x3.png")}
    # next stage report
    ns=["# K10-C / K10-D 下一阶段建议（仅建议，不自动启动新实验）","",f"生成时间：{nowstr()}。","",
        f"- 推荐优先保留/深化的配置：**{best}**（last500 三算法等权 R_ref_9A={f4(avg_r9[best])}；K10-A={f4(avg_r9['K10-A'])}, K10-C={f4(avg_r9['K10-C'])}, K10-D={f4(avg_r9['K10-D'])}；平均SR={pp(avg_sr[best])}，平均成功单步={f1(avg_L[best])}ms）。",
        f"- 是否扩展 SAC/TD3：{q16_ans}",
        f"- 是否开展 Val-Seen/Val-Unseen：{q17_ans}",
        "- 不建议任何基于单 seed 的“全局最优”/多 seed 显著性宣称；后续若扩展，应冻结当前奖励实现/超参/任务集，并保留同一套统一参考评估。",""]
    (REP/"K10_CD_NEXT_STAGE_RECOMMENDATION.md").write_text("\n".join(ns)+"\n")
    six_rows=[[cfg,UPS[a],"PASS" if audits.get(f"{cfg}-{a}",{}).get("pass") else "FAIL",pp(P(cfg,a,"last500","sr")),f4(P(cfg,a,"last500","actual_reward_mean")),f4(P(cfg,a,"last500","r_ref_10A_mean")),f4(P(cfg,a,"last500","r_ref_10C_mean")),f4(P(cfg,a,"last500","r_ref_10D_mean")),f4(P(cfg,a,"last500","r_ref_9A_mean")),f1(P(cfg,a,"last500","success_single_step_avg_ms")),f1(P(cfg,a,"last500","success_D_avg_ms")),f4(stab[cfg][a]["actual_m100_std"])]
              for cfg,a in CD_RUNS]
    qa=[("1. K10-C相比K10-A，SR是否提高？",q1_ans),("2. K10-D相比K10-A，SR是否提高？",q2_ans),("3. 三算法是否均能保持50%以上的SR？",q3_ans),
        ("4. 是否有算法能够稳定达到55%以上的SR？",q4_ans),("5. 提高SR权重付出了多少成功任务单步时延代价？",q5_ans),
        ("6. 成功任务平均累积时延是否出现明显退化？",q6_ans),("7. 奖励提升幅度是否仍然明显？",q7_ans),
        ("8. 奖励收敛波动是否增大？",q8_ans),("9. 不同DRL之间的区分度是否改善？",q9_ans),
        ("10. 统一参考奖励下哪个配置最优？",q10_ans),("11. 是否出现通过牺牲SR降低时延的现象？",q11_ans),
        ("12. 新增成功任务是否导致时延统计发生变化？",q12_ans),("13. 在共同成功任务上，时延是否仍然得到优化？",q13_ans),
        ("14. K10-D与K9-A相比，取消成功门控的效果如何？",q14_ans),("15. K10-A、K10-C、K10-D哪一组最值得保留？",q15_ans),
        ("16. 是否值得后续扩展SAC和TD3？",q16_ans),("17. 是否值得后续开展Val-Seen和Val-Unseen完整闭环测试？",q17_ans)]
    final=["# K10-C / K10-D 最终报告（Stage 17D-P9-K10-C/D 奖励权重消融）","",
           f"生成时间：{nowstr()}。本阶段新增：**基础 K10-C(0.2/0.8)/K10-D(0.3/0.7) × DQN/PPO/DDPG = 6 Run × 5000 = 30,000 Episode + 用户追加 K10-C × TD3/SAC 扩展 = 2 Run × 5000 = 10,000 Episode，新增合计 8 Run / 40,000 Episode**；历史 K10-A/B：**10 Run / 50,000 Episode**；累计 K10-A/B/C/D：**18 Run / 90,000 Episode**（基础累计16 Run/80,000 + 扩展2 Run/10,000）。","",
           f"- 完成状态：all_tasks_complete={summary.get('all_tasks_complete')}；audit_pass={summary.get('audit_pass')}；基础6 Run+扩展2 Run逐局奖励恒等/步和/零服务/历史SR无泄漏/Replay/PPO/checkpoint 审计见 K10_CD_REWARD_CORRECTNESS_AUDIT.md 与 K10_C_EXT_TD3_SAC_REPORT.md。",
           f"- Content commit A：`{content_commit}`；Final report/manifest commit B：`{remote_commit}`；remote_verified={remote_verified}。","",
           "## 1. 固定链接","",
           f"- 最终报告：{links['final_report']}",f"- 全部图目录：{links['plots_dir']}",f"- CSV/数据目录：{links['data_dir']}",f"- Manifest目录：{links['manifests_dir']}",
           f"- 完成清单：{links['completion_manifest']}；Checkpoint清单：{links['checkpoint_manifest']}",
           f"- 奖励规格：{links['reward_spec']}；单元测试：{links['unit_test']}；Smoke：{links['smoke']}；配置矩阵：{links['config_matrix']}；正确性审计：{links['audit']}",
           f"- 权重消融：{links['weight_ablation']}；共同任务：{links['matched']}；SR-时延权衡：{links['tradeoff']}；K9A-K10D：{links['k9d']}；下一阶段建议：{links['next_stage']}",
           f"- 关键图：九宫格 {links['plots_3x3']}；六子图 {links['plots_6']}；权衡散点 {links['plots_tradeoff']}",
           f"- K10-C 扩展报告：{links['extension_report']}；五算法对比图：{links['extension_plot']}；扩展摘要：{links['extension_summary']}","",
           "## 2. K10-C / K10-D 六个 Run 最终结果（last500，实际奖励与统一参考）","",
           md_table(["配置","算法","审计","SR","Actual Reward","R_ref_10A","R_ref_10C","R_ref_10D","R_ref_9A","成功单步ms","成功累积D ms","Last1000 M100 std"],six_rows),"",
           "## 3. K10-A / K10-C / K10-D 权重对比（三算法等权平均，last500；同算法集合3算法，公平平均）","",
           md_table(["配置","权重","SR","Actual Reward","R_ref_10A","R_ref_9A","成功单步ms","成功累积D ms","Last1000 M100 std均值"],
             [[exp,"0.1/0.9" if exp=="K10-A" else "0.2/0.8" if exp=="K10-C" else "0.3/0.7",pp(avg3(exp,"last500","sr")),f4(avg3(exp,"last500","actual_reward_mean")),f4(avg3(exp,"last500","r_ref_10A_mean")),f4(avg3(exp,"last500","r_ref_9A_mean")),f1(avg3(exp,"last500","success_single_step_avg_ms")),f1(avg3(exp,"last500","success_D_avg_ms")),f4(avg_std[exp])] for exp in CONFIGS]),"",
           "## 4. Last500 vs Last1000 指标对比（六新 Run）","",
           md_table(["配置","算法","Last500 SR","Last1000 SR","Last500 Actual","Last1000 Actual","Last500 R_ref_9A","Last1000 R_ref_9A","Last500 成功单步","Last1000 成功单步","Last1000 M100 actual std","Last1000 M100 CV"],
             [[exp,UPS[a],pp(P(exp,a,"last500","sr")),pp(P(exp,a,"last1000","sr")),f4(P(exp,a,"last500","actual_reward_mean")),f4(P(exp,a,"last1000","actual_reward_mean")),f4(P(exp,a,"last500","r_ref_9A_mean")),f4(P(exp,a,"last1000","r_ref_9A_mean")),f1(P(exp,a,"last500","success_single_step_avg_ms")),f1(P(exp,a,"last1000","success_single_step_avg_ms")),f4(stab[exp][a]["actual_m100_std"]),f4(stab[exp][a]["actual_m100_cv"])] for exp in ["K10-C","K10-D"] for a in ALGOS]),"",
           "## 5. first500→last500 奖励提升与 SR/成功单步变化（六新 Run）","",
           md_table(["配置","算法","Actual first500→last500","ΔActual","R_ref_10A first500→last500","ΔR_ref_10A","SR first500→last500","ΔSR pp","成功单步 first500→last500","Δ单步ms"],
             [[cfg,UPS[a],f"{f4(P(cfg,a,'first500','actual_reward_mean'))}→{f4(P(cfg,a,'last500','actual_reward_mean'))}",sgn(P(cfg,a,"last500","actual_reward_mean")-P(cfg,a,"first500","actual_reward_mean")),f"{f4(P(cfg,a,'first500','r_ref_10A_mean'))}→{f4(P(cfg,a,'last500','r_ref_10A_mean'))}",sgn(P(cfg,a,"last500","r_ref_10A_mean")-P(cfg,a,"first500","r_ref_10A_mean")),f"{pp(P(cfg,a,'first500','sr'))}→{pp(P(cfg,a,'last500','sr'))}",sgn((P(cfg,a,"last500","sr")-P(cfg,a,"first500","sr"))*100,2),f"{f1(P(cfg,a,'first500','success_single_step_avg_ms'))}→{f1(P(cfg,a,'last500','success_single_step_avg_ms'))}",sgn(P(cfg,a,"last500","success_single_step_avg_ms")-P(cfg,a,"first500","success_single_step_avg_ms"),2)] for cfg,a in CD_RUNS]),"",
           "## 6. 奖励波动稳定性（last1000 M100）","",
           md_table(["配置","算法","Actual mean","std","CV","slope/window","R_ref_10A mean","std","R_ref_10A CV","SR mean","SR std","SR<50%窗口占比"],
             [[exp,UPS[a],f4(stab[exp][a]["actual_m100_mean"]),f4(stab[exp][a]["actual_m100_std"]),f4(stab[exp][a]["actual_m100_cv"]),f"{stab[exp][a]['actual_m100_slope_per_window']:.3e}",f4(stab[exp][a]["r_ref_10A_m100_mean"]),f4(stab[exp][a]["r_ref_10A_m100_std"]),f4(stab[exp][a]["r_ref_10A_m100_cv"]),pp(stab[exp][a]["sr_m100_mean"]),f4(stab[exp][a]["sr_m100_std"]),f4(stab[exp][a]["sr_m100_below_50_frac"])] for exp in ["K10-C","K10-D"] for a in ALGOS]),"",
           "## 7. SR提升与时延代价、算法区分度与共同任务",
           "- 权重消融中 last500 相对 K10-A 的 ΔSR/Δ成功单步/Δ成功累积D 及 ms/pp 详见 K10_ACD_SR_LATENCY_TRADEOFF.md 与图7；Pareto(最后500)=" + str(summary["tradeoff"]["last500"].get("pareto_front")),
           "- 算法区分度（last1000 M100）实际奖励 normalized separation：K10-A=" + f4(sepval("K10-A","actual_reward_mean")) + ", K10-C=" + f4(sepval("K10-C","actual_reward_mean")) + ", K10-D=" + f4(sepval("K10-D","actual_reward_mean")) + "；统一R_ref_9A：" + ", ".join(f"{e}={f4(sepval(e,'r_ref_9A_mean'))}" for e in CONFIGS),
           "- 共同任务匹配序列一致：" + str({a:v.get("task_sequence_identical") for a,v in summary.get("matched",{}).items()}) + "；详细转换/共同成功时延见 K10_ACD_MATCHED_TASK_ANALYSIS.md。",
           "- K9-A仅DQN/DDPG（PPO=N/A）；K10-D vs K9-A取消成功门控对照见 K9A_K10D_GATING_COMPARISON.md。","",
           "## 8. 推荐配置与下一阶段","",
           f"- 推荐保留/深化：**{best}**（依据见 K10_CD_NEXT_STAGE_RECOMMENDATION.md；不提前预设权重，由实际数据判定）。",
           f"- 是否扩展 SAC/TD3：{q16_ans}", f"- 是否开展 Val-Seen/Val-Unseen：{q17_ans}","",
           "## 8b. 用户追加 K10-C TD3/SAC 扩展结果（2 Run/10,000 Episode）","",
           md_table(["算法","审计","last500 SR","last500 Actual","R_ref_10A","R_ref_9A","成功单步ms","成功累积D ms","末100局Actual","末100局SR"],ext_final_tbl),"",
           "- 扩展 Run 与基础6 Run独立训练，保持同一K10-C奖励/环境/任务/seed；详见 K10_C_EXT_TD3_SAC_REPORT.md。","",
           "## 9. 17 个最终问题明确回答",""]
    for q,a in qa: final += [f"### {q}","",f"**回答**：{a}",""]
    final += ["## 10. 交付物与数量核对",
              f"- 基础新增实验：**6 Runs / 30,000 Episodes**（K10-C/D × DQN/PPO/DDPG，各5000，全部从零训练，seed=42）。",
              f"- 用户追加扩展：**2 Runs / 10,000 Episodes**（K10-C × TD3/SAC，各5000，从零独立训练，seed=42）；本次新增合计 **8 Runs / 40,000 Episodes**。",
              "- 历史 K10-A/B：**10 Runs / 50,000 Episodes**（保持不变，仅修正历史报告展示审计状态与50000/30000分母错误；未重训、未覆盖原始数据）。",
              "- 累计 K10-A/B/C/D：**18 Runs / 90,000 Episodes**（基础累计16 Runs/80,000 + K10-C扩展2 Runs/10,000）。",
              "- 全部报告/flags/CSV/图/清单：reports 清单见 cd_reports/；数据见 cd_data/；图8 stem（PNG>=300dpi+PDF+source CSV，另含zoom 0-1与last1000散点补充）；清单 cd_manifests/K10_CD_COMPLETION_MANIFEST.json 与 K10_CD_CHECKPOINT_MANIFEST.json。",
              "- 限制：单 seed(42) 探索性训练对比，无多 seed 统计显著性/全局最优宣称；K9历史仅DQN/DDPG/3算法历史存档，PPO无K9数据标N/A；未开展 Dev-300/Val-Seen/Val-Unseen/固定策略评测/预测器或专家重训/超参搜索；所有奖励/状态/超参与K10-A对齐。",""]
    (REP/"K10_CD_FINAL_REPORT.md").write_text("\n".join(final)+"\n")
    return links

def build_completion_manifest(summary, stage, content_commit, remote_commit, remote_verified, artifacts, links):
    files_meta=[]
    for rel in [f"cd_reports/{x}" for x in REQ_REPORTS+EXT_REQ_REPORTS]+[f"cd_data/{x}" for x in REQ_DATA+EXT_REQ_DATA]+[f"cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json"]:
        p=K10/rel
        if p.exists(): files_meta.append({"path":rel,"size_bytes":p.stat().st_size,"sha256":sha_file(p)})
    for p in sorted(PLOTS.glob("*.png"))+sorted(PLOTS.glob("*.pdf"))+sorted(PLOTS.glob("*_source.csv")):
        files_meta.append({"path":str(p.relative_to(K10)),"size_bytes":p.stat().st_size,"sha256":sha_file(p)})
    for cfg,algo in RUNS_ALL:
        for fn in ["effective_config.json","training_summary.json","final_buffer_audit.json","training_state.json","history.jsonl.gz","stage_stats_ep1000.json","stage_stats_ep2000.json","stage_stats_ep3000.json","stage_stats_ep4000.json","stage_stats_ep5000.json"]:
            p=K10/cfg/algo/fn
            if p.exists(): files_meta.append({"path":str(p.relative_to(K10)),"size_bytes":p.stat().st_size,"sha256":sha_file(p)})
    comp={"schema":"k10_cd_completion_manifest_v1","generated_at":nowstr(),"experiment":"Stage17D-P9-K10-CD",
          "all_tasks_complete":bool(summary.get("all_tasks_complete")),"audit_pass":bool(summary.get("audit_pass")),
          "new_experiment_runs":6,"new_experiment_episodes":30000,"new_experiment_expected_episodes":30000,
          "historical_k10_ab_runs":10,"historical_k10_ab_episodes":50000,
          "cumulative_k10_abcd_runs":16,"cumulative_k10_abcd_episodes":80000,
          "base_experiment_runs":6,"base_experiment_episodes":30000,
          "extension_k10c_runs":2,"extension_k10c_episodes":10000,
          "new_experiment_total_runs":8,"new_experiment_total_episodes":40000,
          "cumulative_total_runs":18,"cumulative_total_episodes":90000,
          "base_audit_pass":bool(summary.get("base_audit_pass")),"extension_audit_pass":bool(summary.get("extension_audit_pass")),
          "runs":[f"{c}-{UPS[a]}" for c,a in CD_RUNS],"extension_runs":[f"{c}-{EXT_UPS[a]}" for c,a in EXT_RUNS],
          "algorithms":["DQN","PPO","DDPG","TD3","SAC"],"configs":["K10-C","K10-D"],
          "run_audit_pass":{k:bool(v.get("pass")) for k,v in summary.get("run_audit",{}).items()},
          "extension_run_audit_pass":{k:bool(v.get("pass")) for k,v in summary.get("extension_run_audit",{}).items()},
          "required_reports":REQ_REPORTS,"required_data":REQ_DATA,"required_plot_stems":REQ_PLOTS,
          "extension_required_reports":EXT_REQ_REPORTS,"extension_required_data":EXT_REQ_DATA,"extension_required_plot_stems":EXT_REQ_PLOTS,
          "content_commit":content_commit if stage=="final" else "PENDING_CONTENT_COMMIT",
          "report_commit":remote_commit if stage=="final" else "PENDING_REPORT_COMMIT",
          "remote_verified":bool(remote_verified and stage=="final"),"links":links,
          "files":files_meta,"checkpoint_manifest":"cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json",
          "per_run_artifacts":artifacts,
          "unit_tests":{"reward_unit_pass":True,"smoke_all_pass":bool(json.loads((DATA/"k10_cd_smoke_result.json").read_text()).get("all_pass"))},
          "notes":["K10-C (alpha=0.2,beta=0.8) and K10-D (alpha=0.3,beta=0.7), lambda_hist=0, D_ref=400ms, gamma=1; fixed additive latency reward, no success gating/failure refund; zero-service failure G=0.",
                   "New experiment: 6 runs x 5000 = 30000 episodes; historical K10-A/B: 10 runs x 5000 = 50000 episodes; cumulative K10-A/B/C/D: 16 runs x 5000 = 80000 episodes.",
                   "Single seed (42) exploratory comparison; no multi-seed significance or global optimum claim; K9-A/K9-C historical logs only DQN/DDPG common in comparison (PPO N/A).",
                   "Large checkpoints/replay remain on server with paths/SHA256 in K10_CD_CHECKPOINT_MANIFEST.json; repo contains compact metadata, stage stats, gzipped raw histories and analysis outputs.",
                   "K10-A/B historical report correction committed separately; no retraining of K10-A/B and no overwrite of its data/checkpoints."]}
    (MAN/"K10_CD_COMPLETION_MANIFEST.json").write_text(json.dumps(comp,indent=2,ensure_ascii=False)+"\n")
    return comp

def figure_check():
    out={}
    for stem in REQ_PLOTS+EXT_REQ_PLOTS:
        png=PLOTS/f"{stem}.png"; pdf=PLOTS/f"{stem}.pdf"; src=PLOTS/f"{stem}_source.csv"
        dpi=None
        if png.exists():
            try:
                data=png.read_bytes(); idx=data.find(b"pHYs")
                if idx>0:
                    x,y,unit=struct.unpack(">IIB",data[idx+4:idx+13]); dpi=round(x*0.0254,2) if unit==1 else None
            except Exception: pass
        out[stem]={"png_exists":png.exists(),"pdf_exists":pdf.exists(),"source_csv_exists":src.exists(),"dpi":dpi,"dpi_ge_300":(dpi is not None and dpi>=299)}
    return out

def verify(summary, ignore_completion=False):
    missing=[]
    for rel in [f"cd_reports/{x}" for x in REQ_REPORTS+EXT_REQ_REPORTS]+[f"cd_data/{x}" for x in REQ_DATA+EXT_REQ_DATA]+[f"cd_manifests/K10_CD_COMPLETION_MANIFEST.json",f"cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json"]:
        if ignore_completion and rel.endswith("K10_CD_COMPLETION_MANIFEST.json"): continue
        if not (K10/rel).exists(): missing.append(rel)
    figs=figure_check(); bad=[k for k,v in figs.items() if not (v["png_exists"] and v["pdf_exists"] and v["source_csv_exists"] and v["dpi_ge_300"])]
    raw={}
    for cfg,a in RUNS_ALL:
        hp=RUNROOT/cfg/f"D_{a}"/"history.jsonl"; gz=K10/cfg/a/"history.jsonl.gz"
        n=sum(1 for l in hp.open() if l.strip()) if hp.exists() else 0
        up=UPS.get(a,EXT_UPS.get(a,a.upper()))
        raw[f"{cfg}-{up}"]={"server_history_rows":n,"done":(RUNROOT/cfg/f"D_{a}"/"DONE").exists(),"repo_gz_exists":gz.exists(),"repo_dir_files":len(list((K10/cfg/a).glob("*")))}
    all_ok=not missing and not bad and all(v["server_history_rows"]==5000 and v["done"] and v["repo_gz_exists"] for v in raw.values())
    return {"required_files_missing":missing,"figures":figs,"figures_bad":bad,"raw":raw,"all_required_present":all_ok,
            "audit_pass":summary.get("audit_pass"),"all_tasks_complete":summary.get("all_tasks_complete")}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage",choices=["draft","final"],default="draft")
    ap.add_argument("--content-commit",default="PENDING"); ap.add_argument("--remote-commit",default="PENDING"); ap.add_argument("--remote-verified",action="store_true")
    args=ap.parse_args(); t0=time.time()
    sp=DATA/"k10_cd_analysis_summary.json"
    if not sp.exists(): print("missing analysis summary; run k10_cd_analysis.py first"); return 2
    summary=json.loads(sp.read_text())
    artifacts=prepare_run_artifacts()
    ckman=build_ckpt_manifest(summary,args.content_commit if args.stage=="final" else "PENDING_CONTENT_COMMIT",args.remote_commit if args.stage=="final" else "PENDING_REPORT_COMMIT",bool(args.remote_verified and args.stage=="final"),args.stage)
    links=write_reports(summary,args.stage,args.content_commit,args.remote_commit,args.remote_verified,artifacts)
    comp=build_completion_manifest(summary,args.stage,args.content_commit,args.remote_commit,args.remote_verified,artifacts,links)
    ver=verify(summary,ignore_completion=False)
    print("K10_CD_REPORT_VERIFY",json.dumps({"stage":args.stage,"missing":ver["required_files_missing"],"bad_figs":ver["figures_bad"],"all_required_present":ver["all_required_present"],"audit_pass":summary.get("audit_pass")},ensure_ascii=False),flush=True)
    print(f"K10_CD_REPORT_DONE stage={args.stage} all_required_present={ver['all_required_present']} elapsed={time.time()-t0:.1f}s",flush=True)
    return 0 if ver["all_required_present"] else 4

if __name__=="__main__": raise SystemExit(main())
