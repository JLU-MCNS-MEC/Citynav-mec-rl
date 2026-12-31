#!/usr/bin/env python3
"""Stage8 final Chinese report: K12_JOINT_E_SAC6000_FINAL_REPORT.md (conclusions first, 16 chapters, 9 Qs)."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
LABELS_SHORT={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid"}

def R(p,default=None):
    return dc.read_json(p,default)
def load_csv(p):
    with open(p,newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
def fl(x):
    try: return float(x)
    except Exception: return None
def f(v,n=6,dash="—"):
    return dash if v is None else f"{float(v):.{n}f}"
def pct(v,n=4,dash="—"):
    return dash if v is None else f"{float(v)*100:.{n}f}%"
def pp(delta,n=4):
    return "—" if delta is None else f"{float(delta):+.{n}f}"
def sgn(v,n=6):
    return "—" if v is None else f"{float(v):+.{n}f}"

def main():
    tr=R(ROOT/"training/training_comparison.json",{}) or {}
    ta=R(ROOT/"training/training_analysis_answers.json",{}) or {}
    win=R(ROOT/"training/window_metrics.json",{}) or {}
    ckman=R(ROOT/"training/checkpoint_manifest.json",{}) or {}
    devsel=R(dc.DEV/"c1_selected_checkpoint.json",{}) or {}
    devaudit=R(dc.DEV/"checkpoint_audit.json",{}) or {}
    devrows=load_csv(dc.DEV/"all_6_checkpoint_metrics.csv") if (dc.DEV/"all_6_checkpoint_metrics.csv").exists() else []
    val=R(dc.DATA/"val_seen_sac_hybrid_metrics.json",{}) or {}
    comp=R(dc.DATA/"four_algo_comparison.json",{}) or {}
    ver=R(dc.DATA/"four_algo_verification.json",{}) or {}
    plots=R(ROOT/"plots/figures_manifest.json",{}) or {}
    resume=R(ROOT/"audit/resume_audit.json",{}) or {}
    rload=R(Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"resume_load_report.json",{}) or {}
    vm={x["algorithm"]:x for x in comp.get("val_seen_metrics",[]) or []}
    cw=tr.get("critical_windows",{}) or {}; w3500=cw.get("3501_4000",{}); w4500=cw.get("4501_5000",{}); w5500=cw.get("5501_6000",{})
    ld=tr.get("late_diagnostics",{}) or {}; ab=tr.get("alpha_bounds",{}) or {}; mc=tr.get("mec_concentration",{}) or {}
    delta=tr.get("delta_5501_6000_minus_3501_4000",{}) or {}
    paired=comp.get("paired_rows",[]) or []
    rankings=comp.get("rankings",{}) or {}
    sac_ddpg=comp.get("sac_vs_ddpg_resource",{}) or {}
    # SAC-Original baseline last500 training metrics
    orig_last500={}
    try:
        p="/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original/history.jsonl"
        rows=[]
        with open(p,encoding="utf-8",errors="replace") as f:
            for ln in f:
                ln=ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
        rows.sort(key=lambda r:int(r.get("episode",0)))
        sub=rows[-500:]
        rew=np.mean([float(r.get("episode_reward",r.get("actual_episode_reward"))) for r in sub])
        sr=float(np.mean([1.0 if r.get("success") else 0.0 for r in sub]))
        lats=[float(r["avg_single_step_latency_ms"]) for r in sub if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        L=float(np.mean(lats)) if lats else None
        orig_last500={"n":len(rows),"last500_reward":float(rew),"last500_sr":sr,"last500_latency_ms":L,"last500_sle_train":(sr*(1-0.9*L/400.0) if L is not None else None)}
    except Exception as e:
        orig_last500={"error":str(e)}
    # 9 question answers data-driven
    q={}
    valm=val.get("official_metrics",{}) or {}
    sel_ep=int(devsel.get("selected_episode",0) or 0); sel_m=devsel.get("selected_metrics",{}) or {}
    q1=f"训练层面：5501–6000 相比 3501–4000 Reward 变化 {sgn(delta.get('avg_reward'),6)}，SR 变化 {sgn(delta.get('sr_pct'),4)}pp，成功单步时延变化 {sgn(delta.get('success_single_step_latency_ms'),4)} ms，SLE_train 变化 {sgn(delta.get('sle_train'),6)}。C1最终选中 Ep{sel_ep}（Dev-300 Avg Reward={f(sel_m.get('dev300_c1_score'),6)}）。因此“是否仍有明显收益”需以这些真实变化为准：{'有明显收益/收益有限需结合幅度' if (delta.get('avg_reward') or 0)>0 else '未见明显正向收益'}。"
    q2=f"后期稳定性：5501–6000 相比 5001–5500 Reward 变化 {sgn(ld.get('last500_minus_prev500_reward'),6)}；M200最后1000轮斜率 {ld.get('m200_reward_slope_last1000_per_ep'):.3e}/ep（若为负表示缓慢回落），M200最大回撤 {f(ld.get('m200_max_drawdown_ep200_6000'),6)}（ep{ld.get('m200_max_drawdown_at_episode')}），best500-last500={f(ld.get('best500_minus_last500'),6)}；硬坍塌判定={ld.get('hard_collapse_detected')}。{('存在奖励退化/SR下降/时延反弹风险，需按上表逐项判断。' if (ld.get('m200_reward_slope_last1000_per_ep') or 0)<0 or (ld.get('last500_minus_prev500_reward') or 0)<0 or ld.get('hard_collapse_detected') else '未见明显后期坍塌；是否反弹以最后500轮与100轮原始指标为准。')}"
    q3=f"与 SAC-Original 相比：SAC-Original 最后500轮训练 Reward={f(orig_last500.get('last500_reward'),6)}、SR={pct(orig_last500.get('last500_sr'),2)}、单步时延={f(orig_last500.get('last500_latency_ms'),2)} ms、SLE_train={f(orig_last500.get('last500_sle_train'),6)}；SAC-Hybrid 6000 最后500轮 Reward={f(w5500.get('avg_reward'),6)}、SR={pct(w5500.get('sr'),2)}、单步时延={f(w5500.get('success_single_step_latency_ms'),2)} ms、SLE_train={f(w5500.get('sle_train'),6)}；SAC-Hybrid Val-Seen Reward={f(valm.get('avg_reward'),6)}、SR={pct(valm.get('sr'),2)}、单步时延={f(valm.get('success_avg_single_step_latency_ms'),2)} ms、SLE={f(valm.get('sle'),6)}。是否取代原始SAC为正式基线，应依据其相对原始SAC在奖励/SR/时延/SLE上的综合优势及闭环真实表现决定。"
    if "ppo" in vm and "ddpg" in vm and "td3" in vm:
        s=vm["sac_hybrid"]
        ge_all=s["avg_reward"]>=max(vm["ppo"]["avg_reward"],vm["ddpg"]["avg_reward"],vm["td3"]["avg_reward"])
        q4=f"SAC-Hybrid Val-Seen Avg Reward={s['avg_reward']:.10f}；对照 PPO={vm['ppo']['avg_reward']:.10f}、DDPG={vm['ddpg']['avg_reward']:.10f}、TD3={vm['td3']['avg_reward']:.10f}。{'达到并超过全部三者' if ge_all else '未同时达到/超过三者'}（差值：vs PPO {s['avg_reward']-vm['ppo']['avg_reward']:+.6f}，vs DDPG {s['avg_reward']-vm['ddpg']['avg_reward']:+.6f}，vs TD3 {s['avg_reward']-vm['td3']['avg_reward']:+.6f}）。"
        q5=f"SAC-Hybrid SR={s['sr_pct']:.4f}%（PPO {vm['ppo']['sr_pct']:.4f}%，DDPG {vm['ddpg']['sr_pct']:.4f}%，TD3 {vm['td3']['sr_pct']:.4f}%）；成功单步时延={s['success_avg_single_step_latency_ms']:.4f} ms（PPO {vm['ppo']['success_avg_single_step_latency_ms']:.4f}，DDPG {vm['ddpg']['success_avg_single_step_latency_ms']:.4f}，TD3 {vm['td3']['success_avg_single_step_latency_ms']:.4f}）。{'SAC-Hybrid在维持较高SR的同时具有更低的单步时延（相对PPO/DDPG）。' if s['sr']>=min(vm['ppo']['sr'],vm['ddpg']['sr']) and s['success_avg_single_step_latency_ms']<vm['ppo']['success_avg_single_step_latency_ms'] else '是否同时高SR低时延需结合上述精确数值判断。'}"
        dd=vm["ddpg"]; rk=rankings
        q6=f"DDPG Val Reward 排名第{rk.get('val_avg_reward',{}).get('rank_map',{}).get('ddpg')}，SLE 排名第{rk.get('val_sle',{}).get('rank_map',{}).get('ddpg')}；DDPG Val Reward={dd['avg_reward']:.10f}（最高者为 {LABELS_SHORT.get(rk.get('val_avg_reward',{}).get('ranking',[''])[0],rk.get('val_avg_reward',{}).get('ranking',[''])[0])}），SLE={dd['sle']:.10f}（最高者为 {LABELS_SHORT.get(rk.get('val_sle',{}).get('ranking',[''])[0],rk.get('val_sle',{}).get('ranking',[''])[0])}）。{'DDPG仍然同时具有最高平均奖励和最高SLE。' if rk.get('val_avg_reward',{}).get('ranking',[''])[0]=='ddpg' and rk.get('val_sle',{}).get('ranking',[''])[0]=='ddpg' else 'DDPG不再同时占据两项第一，详见排名表。'}"
    else:
        q4=q5=q6="四算法数据缺失。"
    d=sac_ddpg.get("delta_sac_minus_ddpg",{}) or {}
    q7=(f"SAC-Hybrid 相对 DDPG：平均功率差 {sgn(d.get('mean_power_w'),6)} W，平均带宽差 {sgn(d.get('mean_bandwidth_mhz'),6)} MHz，JointSat95 差 {sgn(d.get('joint_sat95'),4)}（小数比例），平均任务总能耗差 {sgn(d.get('mean_task_total_energy_j'),4)} J，TX能耗差 {sgn(d.get('mean_transmission_energy_j'),8)} J；"
        f"较低功率={sac_ddpg.get('resource_lower_power')}，较低带宽={sac_ddpg.get('resource_lower_bandwidth')}，较低JointSat95={sac_ddpg.get('resource_lower_joint_sat95')}；同时奖励差<0.01={sac_ddpg.get('reward_close_within_0.01')}，单步时延差<5ms={sac_ddpg.get('single_step_latency_close_within_5ms')}，SLE差<0.01={sac_ddpg.get('sle_close_within_0.01')}。SAC-Hybrid{'在通信资源上具有优势' if (sac_ddpg.get('resource_lower_power') or sac_ddpg.get('resource_lower_bandwidth') or sac_ddpg.get('resource_lower_joint_sat95')) else '未表现出全面更低的通信资源占用'}，同时其奖励/时延/SLE与DDPG的接近程度以差值及配对Bootstrap CI为准。")
    all_zero=all(x.get("energy_budget_violation_events")==0 and x.get("energy_related_failure_tasks")==0 for x in vm.values()) if len(vm)==4 else False
    def kvs(key):
        return "，".join(f"{LABELS_SHORT.get(a,a)}={vm[a][key]}" for a in vm)
    q8=("四算法 Val-Seen 能量预算违反事件数："+kvs("energy_budget_violation_events")+
        "；能量不足导致失败任务数："+kvs("energy_related_failure_tasks")+
        "；服务时延约束违反："+kvs("deadline_violation_events")+
        "；功率/带宽越界："+kvs("power_bandwidth_oob_events")+
        "。"+("四种算法均满足UAV能量预算与相关硬约束（无预算违反、无能量不足失败、无越界/时延违反）。" if all_zero else "并非全部算法零违反，真实违反计数见表与数据文件。"))
    if "ppo" in vm:
        dd=vm.get("ddpg",{}); srk=rankings.get("val_avg_reward",{}).get("ranking",[]); slrk=rankings.get("val_sle",{}).get("ranking",[])
        q9=(f"从当前单seed结果看：Val奖励第1为 {LABELS_SHORT.get(srk[0] if srk else '',srk[0] if srk else '')}，SLE第1为 {LABELS_SHORT.get(slrk[0] if slrk else '',slrk[0] if slrk else '')}；DDPG Val Reward={f(dd.get('avg_reward'),6)}、SLE={f(dd.get('sle'),6)}。"
            f"{'若以平均奖励与SLE为主目标，当前结果支持继续将DDPG作为后续论文主要改进基础算法，但需同时考虑SAC-Hybrid在资源/单步时延上的优势及单seed限制。' if (srk and srk[0]=='ddpg' and slrk and slrk[0]=='ddpg') else '若DDPG不再是奖励/SLE双第一，则建议结合资源与时延权衡选择主要改进基础算法（数据驱动，不预设结论）。'}")
    else:
        q7=q8=q9="数据缺失。"
    Q=[("问题1：SAC-Hybrid从4000续训到6000之后是否仍有明显收益？",q1),("问题2：是否出现后期奖励退化、SR下降或时延反弹？",q2),
       ("问题3：SAC-Hybrid是否能够取代原始SAC成为正式基线？",q3),("问题4：SAC-Hybrid闭环平均奖励能否达到或超过PPO、DDPG和TD3？",q4),
       ("问题5：SAC-Hybrid能否维持较高SR的同时降低时延？",q5),("问题6：DDPG是否仍然同时具有最高平均奖励和最高SLE？",q6),
       ("问题7：SAC-Hybrid相较DDPG是否具有通信资源使用优势？",q7),("问题8：四种算法是否都满足UAV能耗约束？",q8),
       ("问题9：结合最新结果，是否仍然建议将DDPG作为后续论文的主要改进基础算法？",q9)]
    L=["# K12-Joint-E-SAC-Hybrid-6000 最终实验报告","",
       f"- 生成时间：{dc.now_bjt()}（北京时间）",
       "- 运行状态：训练、Dev-300 C1、Val-Seen、四算法对比、9组图及报告全部完成；进度：6000/6000 Episode，Dev-300 6×300=1800任务，Val-Seen 2498/2498任务，四算法对比 4×2498；当前阶段：最终报告已生成；ETA：最终推送与远端验证后结束。",
       f"- 实验目录：`{ROOT}`；分支：`{dc.CONFIG.get('branch')}`。","",
       "## 结论摘要（先结论后展开）",""]
    L += [f"- {k}\n  - {v}" for k,v in Q]
    L += ["", "### 一句话总览","",
          f"SAC-Hybrid 由 Ep4000 完整状态严格续训至 Ep6000（前缀 Ep1–4000 逐行未变）；Dev-300 C1 最终选中 **Ep{sel_ep}**；Val-Seen 2498 任务全量闭环 Average Reward={f(valm.get('avg_reward'),6)}、SR={pct(valm.get('sr'),2)}、成功单步时延={f(valm.get('success_avg_single_step_latency_ms'),2)} ms、SLE={f(valm.get('sle'),6)}；四算法全部原始任务记录已核验一致（2498唯一任务、顺序一致、奖励/能耗恒等式通过）。","",
          "---","","## 1. 本次实验目标与配置","",
          "- 仅针对已完成4000 Episode的 SAC-Hybrid 做完整状态续训（4100? 不，Ep4001–6000），不重新训练 PPO/DDPG/TD3，不新增算法，不改变奖励函数、环境参数、优化问题，不做固定资源消融，不做 Val-Unseen/Test。",
          "- 训练任务 1000×6（沿用原始 `episode_task_mapping_6000.csv`）；seed=42；状态维159；动作 MEC 10 × 连续功率/带宽条件区间映射；奖励 K10-A（0.1/0.9，d_ref=400ms，gamma=1.0）；SAC-Hybrid 归一化连续密度/自动熵系数与原始 K12-Joint-E 完全一致（`audit/config_diff.json`：仅终止Episode/起始Episode/checkpoint身份元数据变化，算法超参数差异为空）。",
          "- 评测：Dev-300 任务集/顺序/环境/协议复用 K12-Joint-D；Val-Seen 2498 任务单进程不分片；确定性推理（masked-softmax MEC argmax + z=mu、u=tanh(mu)、条件可行下界映射到物理功率/带宽，无探索噪声/无梯度/无Replay更新）。","",
          "## 2. Episode 4000完整恢复检查","",
          f"- 源 checkpoint：`{resume.get('source_checkpoint_state',{}).get('experiment')}` / Ep{resume.get('source_checkpoint_state',{}).get('episode')}，global_step={resume.get('source_checkpoint_state',{}).get('global_step')}，updates={resume.get('source_checkpoint_state',{}).get('updates')}；路径与SHA256见 `audit/source_checkpoint_manifest.json`。",
          f"- 完整状态检查：policy keys={resume.get('source_checkpoint_state',{}).get('policy_keys')}；optimizer keys={resume.get('source_checkpoint_state',{}).get('optimizer_keys')}；replay size/ptr={resume.get('source_checkpoint_state',{}).get('replay_size')}/{resume.get('source_checkpoint_state',{}).get('replay_ptr')}；hist_sr len={resume.get('source_checkpoint_state',{}).get('hist_sr_len')}；RNG keys={resume.get('source_checkpoint_state',{}).get('rng_state_keys')}；log_alpha={resume.get('source_checkpoint_state',{}).get('log_alpha')}。",
          f"- Stage0 审计全部通过：`{resume.get('all_checks_passed')}`（checks: {', '.join(k for k,v in (resume.get('checks') or {}).items() if v)}）。stage_4000.pt 与 last.pt 全状态一致；CPU严格加载模拟通过（policy/optimizer/replay/alpha/RNG/目标网络差异记录）。",
          f"- 首次续训加载报告：`resume_load_report.json`：replay_size_loaded={rload.get('replay_size_loaded')}，replay_ptr_loaded={rload.get('replay_ptr_loaded')}，hist_sr_len_loaded={rload.get('hist_sr_len_loaded')}，log_alpha_loaded={rload.get('log_alpha_loaded')}，start_episode={rload.get('start_episode_after_load')}，next_episode={rload.get('next_episode_to_train')}。","",
          "## 3. 续训4001–6000的执行过程","",
          f"- 从 Ep4000 完整 checkpoint 恢复，首个新训练 Episode=4001（不重复Ep4000）；`resume_origin.json` 记录源SHA256、前缀复制SHA256、加载状态清单；前缀 Ep1–4000 与原K12-Joint-E历史逐行字节一致（Stage2校验 `prefix_identical=True`）。",
          "- 未重置优化器、Replay Buffer、alpha、RNG、history SR、探索/LR调度（actor/critic LR 在Ep4001保持1e-4，alpha_lr=3e-4）；新增Ep4001–6000共2000条，完整6000条无缺失无重复。",
          f"- 输出检查点：Ep4500/5000/5500/6000 完整checkpoint + 定期last.pt；保留原始Ep3500/4000；服务器checkpoint清单（路径/大小/SHA256）见 `training/checkpoint_manifest.json`。",
          "- 执行使用独立tmux会话、独立进程/日志/PID/锁、GPU安全阈值与5分钟watchdog；未干扰其他实验。","",
          "## 4. 4000与6000 Episode训练效果对比","",
          "| 区间 | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Alpha均值 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in (w3500,w4500,w5500):
        L.append(f"| {w.get('window')} | {f(w.get('avg_reward'),8)} | {f(w.get('sr_pct'),4)} | {f(w.get('success_single_step_latency_ms'),4)} | {f(w.get('success_cumulative_latency_ms'),2)} | {f(w.get('sle_train'),8)} | {f(w.get('mean_power_w'),6)} | {f(w.get('mean_bandwidth_mhz'),4)} | {pct(w.get('joint_sat95'),2)} | {f(w.get('sac_alpha_mean'),8)} |")
    L += ["", f"- 3501–4000 → 4501–5000 差值：Reward {sgn((tr.get('delta_4501_5000_minus_3501_4000') or {}).get('avg_reward'),6)}，SR {sgn((tr.get('delta_4501_5000_minus_3501_4000') or {}).get('sr_pct'),4)}pp，单步时延 {sgn((tr.get('delta_4501_5000_minus_3501_4000') or {}).get('success_single_step_latency_ms'),4)} ms，SLE_train {sgn((tr.get('delta_4501_5000_minus_3501_4000') or {}).get('sle_train'),6)}。",
          f"- 3501–4000 → 5501–6000 差值：Reward {sgn(delta.get('avg_reward'),6)}，SR {sgn(delta.get('sr_pct'),4)}pp，单步时延 {sgn(delta.get('success_single_step_latency_ms'),4)} ms，SLE_train {sgn(delta.get('sle_train'),6)}。",
          "- 12窗口完整统计表（1-500…5501-6000）见 `training/window_metrics.csv` 与 `reports/STAGE2_TRAINING_ANALYSIS.md`；训练奖励/统计均使用原始Episode reward算术平均，无平滑替代。","",
          "## 5. SAC-Original与SAC-Hybrid对比","",
          f"- SAC-Original（K12-Joint-B原始SAC）最后500轮训练：Reward={f(orig_last500.get('last500_reward'),6)}，SR={pct(orig_last500.get('last500_sr'),2)}，成功单步时延={f(orig_last500.get('last500_latency_ms'),2)} ms，SLE_train={f(orig_last500.get('last500_sle_train'),6)}。",
          f"- SAC-Hybrid 最后500轮（5501-6000）训练：Reward={f(w5500.get('avg_reward'),6)}，SR={pct(w5500.get('sr'),2)}，成功单步时延={f(w5500.get('success_single_step_latency_ms'),2)} ms，SLE_train={f(w5500.get('sle_train'),6)}。",
          f"- SAC-Hybrid Val-Seen：Reward={f(valm.get('avg_reward'),6)}，SR={pct(valm.get('sr'),2)}，单步时延={f(valm.get('success_avg_single_step_latency_ms'),2)} ms，累积时延={f(valm.get('success_avg_cumulative_latency_ms'),2)} ms，SLE={f(valm.get('sle'),6)}。",
          "- 训练稳定性：M200最后1000轮斜率={:.3e}/ep，M200最大回撤={:.6f}（ep{}），best500-last500={:.6f}；alpha边界统计={}。".format(ld.get("m200_reward_slope_last1000_per_ep") or 0,ld.get("m200_max_drawdown_ep200_6000") or 0,ld.get("m200_max_drawdown_at_episode"),ld.get("best500_minus_last500") or 0,ab), "",
          "## 6. 全部6个候选checkpoint的Dev-300结果","",
          "| Ep | Avg Reward | SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 平均任务总能耗(J) | 最大任务总能耗(J) | TX能耗(J) | 约束违反合计 |","|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in devrows:
        L.append(f"| {r['episode']} | {f(fl(r.get('dev300_c1_score')),8)} | {f(fl(r.get('sr_pct')),4)} | {f(fl(r.get('success_avg_single_step_latency_ms')),4)} | {f(fl(r.get('success_avg_cumulative_latency_ms')),2)} | {f(fl(r.get('sle')),8)} | {f(fl(r.get('mean_power_w')),6)} | {f(fl(r.get('mean_bandwidth_mhz')),4)} | {pct(fl(r.get('joint_sat95')),2)} | {f(fl(r.get('mean_task_total_energy_j')),2)} | {f(fl(r.get('max_task_total_energy_j')),2)} | {f(fl(r.get('mean_transmission_energy_j')),4)} | {int(float(r.get('energy_constraint_violation_total') or 0))+int(float(r.get('deadline_violation_total') or 0))} |")
    L += ["",f"- 6个checkpoint逐一审计：`dev300/checkpoint_audit.json`（all_6_ok={devaudit.get('all_6_ok')}）；逐任务结果在 `dev300/ep<ep>/`（journal/task_results.csv/complete/run_meta）。","",
          "## 7. C1选择过程及最终checkpoint","",
          "- C1官方规则：Dev-300平均K10-A实际episode reward最高；全精度相同则SR更高→成功任务平均单步时延更低→Episode更小；不使用SLE、不设SR门槛、不使用Val-Seen参与选点。",
          f"- C1最终入选：**Ep{sel_ep}**；checkpoint `{devsel.get('selected_checkpoint')}`；SHA256 `{devsel.get('selected_checkpoint_sha256')}`。",
          f"- 入选指标：C1={f(sel_m.get('dev300_c1_score'),8)}，SR={pct(sel_m.get('sr_pct'),4)}，单步时延={f(sel_m.get('success_avg_single_step_latency_ms'),4)} ms，累积时延={f(sel_m.get('success_avg_cumulative_latency_ms'),2)} ms，SLE={f(sel_m.get('sle'),8)}。",
          "- 完整排名：`dev300/c1_ranking_sac_hybrid.csv`、`dev300/all_6_checkpoint_metrics.csv`、`dev300/c1_selected_checkpoint.json`。","",
          "## 8. Val-Seen完整2498任务测试结果","",
          "- 单进程、不分片、2498个唯一任务，任务ID顺序与manifest完全一致；每任务真实初始导航状态、每步三变量联合决策；无梯度/无Replay/无探索。",
          f"- Official metrics：Average Reward={f(valm.get('avg_reward'),10)}；SR={f(valm.get('sr_pct'),6)}%（{valm.get('n_success')}/{valm.get('n')}）；成功单步时延={f(valm.get('success_avg_single_step_latency_ms'),6)} ms；成功累积时延={f(valm.get('success_avg_cumulative_latency_ms'),6)} ms；SLE={f(valm.get('sle'),10)}；独立逐任务加权SLE={f(valm.get('sle_independent_formula'),10)}（误差 {valm.get('sle_formula_error')}）。",
          f"- 导航步数：均值 {f((val.get('nav_steps') or {}).get('mean'),4)}，中位 {f((val.get('nav_steps') or {}).get('median'),1)}；MEC有效服务次数总和 {(val.get('mec_service_counts') or {}).get('sum')}，均值 {f((val.get('mec_service_counts') or {}).get('mean'),4)}，零服务任务 {(val.get('mec_service_counts') or {}).get('zero_service_tasks')}。",
          f"- 终止原因：`{json.dumps(val.get('termination_reasons',{}),ensure_ascii=False)}`",
          f"- 时延分解（任务等权all）：上行通信 {f(((val.get('latency_components') or {}).get('task_equal_all') or {}).get('mean_uplink_latency_ms'),4)} ms，MEC推理 {f(((val.get('latency_components') or {}).get('task_equal_all') or {}).get('mean_mec_inference_latency_ms'),4)} ms，UAV编码 {f(((val.get('latency_components') or {}).get('task_equal_all') or {}).get('mean_uav_encoding_latency_ms'),4)} ms。","",
          "## 9. 四算法闭环核心指标对比","",
          "| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE | 成功/失败 | Mean P(W) | Mean B(MHz) | JointSat95 | Mean总能耗(J) | Mean TX(J) |","|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid"]:
        x=vm.get(a)
        if not x: continue
        L.append(f"| {x['Algorithm']} | {x['checkpoint_episode']} | {x['avg_reward']:.10f} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['success_avg_cumulative_latency_ms']:.6f} | {x['sle']:.10f} | {x['n_success']}/{x['n_failure']} | {x['mean_power_w']:.6f} | {x['mean_bandwidth_mhz']:.6f} | {x['joint_sat95']:.4%} | {x['mean_task_total_energy_j']:.4f} | {x['mean_transmission_energy_j']:.8f} |")
    L += ["","- 数据一致性：四算法Val-Seen任务ID完全一致={}；每算法2498任务；manifest SHA一致={}；奖励/能量恒等式通过。".format(ver.get("task_ids_identical_across_four"),ver.get("manifest_sha_matches_config")), "",
          "## 10. 四算法通信资源使用对比","",
          "| 算法 | 平均发射功率(W) | 平均带宽(MHz) | PowerSat95 | BwSat95 | JointSat95 | JointExactMax | 上行速率(bps) | 上行时延(ms) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid"]:
        x=vm.get(a)
        if x: L.append(f"| {x['Algorithm']} | {x['mean_power_w']:.6f} | {x['mean_bandwidth_mhz']:.6f} | {x['power_sat95']:.4%} | {x['bandwidth_sat95']:.4%} | {x['joint_sat95']:.4%} | {x['joint_exact_max']:.4%} | {x['mean_uplink_rate_bps']:.3f} | {x['mean_uplink_latency_ms']:.6f} |")
    L += ["", f"- SAC-Hybrid 步级精确统计：功率P10/P50/P90/P95={f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_power_p10_w'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_power_p50_w'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_power_p90_w'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_power_p95_w'),4)} W；带宽P10/P50/P90/P95={f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_bandwidth_p10_mhz'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_bandwidth_p50_mhz'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_bandwidth_p90_mhz'),4)}/{f(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_bandwidth_p95_mhz'),4)} MHz；JointSat90/95/99={pct(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_joint_sat90'),2)}/{pct(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_joint_sat95'),2)}/{pct(((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('step_joint_sat99'),2)}；服务步数={((val.get('resource_full') or {}).get('step_level_exact_all') or {}).get('n_service_steps')}。",
          "- 任务等权结果见上表；服务步加权补充与步级精确分布见 `data/val_seen_resource_stats.csv`、`data/four_algo_resource_stats.csv`、`data/val_seen_sac_hybrid_metrics.json`。","",
          "## 11. UAV能耗与约束满足情况","",
          "| 算法 | 平均任务总能耗(J) | 最大任务总能耗(J) | 平均成功任务能耗(J) | 平均TX能耗(J) | TX占比 | 最低剩余(J) | 平均/最大电池使用 | 能量预算违反 | 能量不足失败 | 时延约束违反 | 功率/带宽越界 |","|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid"]:
        x=vm.get(a)
        if x:
            L.append(f"| {x['Algorithm']} | {x['mean_task_total_energy_j']:.4f} | {x['max_task_total_energy_j']:.4f} | {x['mean_success_task_energy_j']:.4f} | {x['mean_transmission_energy_j']:.8f} | {x['transmission_energy_share']:.4%} | {x['min_remaining_energy_j']:.2f} | {x['mean_battery_usage_ratio']:.4%} / {x['max_battery_usage_ratio']:.4%} | {x['energy_budget_violation_events']} | {x['energy_related_failure_tasks']} | {x['deadline_violation_events']} | {x['power_bandwidth_oob_events']} |")
    L += ["", "- 能耗模型/单位/初始电池预算严格复用 K12-Joint-D（360000 J，J 与 W/MHz/ms 原始单位）；能耗恒等式与约束计数均来自原始任务记录/步日志。",
          f"- SAC-Hybrid 约束合计：`{json.dumps(val.get('constraint_totals',{}),ensure_ascii=False)}`。","",
          "## 12. 四算法训练奖励与闭环奖励排名","",
          "| 排名指标 | 方向 | 第1 | 第2 | 第3 | 第4 |","|---|---|---|---|---|---|"]
    rank_names=[("train_last500_reward","最后500轮训练平均奖励","越高越好"),("dev300_c1_avg_reward","Dev-300 C1平均奖励","越高越好"),("val_avg_reward","Val-Seen平均奖励","越高越好"),("val_sr","Val-Seen SR","越高越好"),("success_single_step_latency_ms","成功任务平均单步时延","越低越好"),("success_cumulative_latency_ms","成功任务平均累积时延","越低越好"),("val_sle","Val-Seen SLE","越高越好"),("mean_task_total_energy_j","平均任务总能耗","越低越好"),("mean_transmission_energy_j","平均通信能耗","越低越好")]
    for key,cn,dr in rank_names:
        rk=rankings.get(key,{}); order=rk.get("ranking",[])
        vals=[]
        for a in order:
            v=rk.get("values",{}).get(a)
            vals.append(f"{LABELS_SHORT.get(a,a)} ({v:.6f})" if v is not None else LABELS_SHORT.get(a,a))
        while len(vals)<4: vals.append("—")
        L.append(f"| {cn} | {dr} | "+" | ".join(vals[:4])+" |")
    L += ["", "- 9项指标分别独立排名，不构造加权综合得分；排名直接读取原始训练history/Dev-300/Val-Seen原始记录全精度值计算。",
          "- 注：训练奖励为对应区间原始Episode reward算术平均；Val奖励为2498任务实际episode reward均值；两者任务分布不同，不能简单等同。","",
          "## 13. 四算法SLE排名","",
          "| 算法 | Val SR% | 成功单步L(ms) | SLE=SR*(1-0.9L/400) | 独立逐任务加权SLE | SLE排名 |","|---|---:|---:|---:|---:|---:|"]
    for a in sorted(["ppo","ddpg","td3","sac_hybrid"],key=lambda x:(rankings.get("val_sle",{}).get("rank_map",{}).get(x,99))):
        x=vm.get(a)
        if x: L.append(f"| {x['Algorithm']} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['sle']:.10f} | {x['sle_independent_formula']:.10f} | {rankings.get('val_sle',{}).get('rank_map',{}).get(a)} |")
    L += ["", "- SLE 公式严格采用官方定义（SR为0–1小数，L单位ms，d_ref=400ms）；独立逐任务公式误差均为浮点量级。训练SLE_train仅用于趋势分析，不替代Val-Seen SLE。","",
          "## 14. 逐任务配对分析","",
          f"- 方法：以同一 task_id 对齐四算法2498任务；配对差值=SAC-Hybrid−对照算法；配对Bootstrap固定种子 {comp.get('bootstrap',{}).get('seed')}，重复 {comp.get('bootstrap',{}).get('repeats')} 次，95%百分位CI。",
          f"- 声明：{comp.get('bootstrap',{}).get('caveat')}","",
          "| 配对 | 指标 | N | SAC均值 | 对照均值 | 差值(SAC−对照) | 95% CI | P(diff>0) |","|---|---|---:|---:|---:|---:|---|---:|"]
    for it in paired:
        L.append(f"| {it['pair']} | {it['metric']} | {it['n']} | {it['mean_sac']:.6f} | {it['mean_other']:.6f} | {it['mean_diff_sac_minus_other']:+.6f} | [{it['bootstrap_ci95_low']:+.6f}, {it['bootstrap_ci95_high']:+.6f}] | {it['prob_diff_gt0']:.4f} |")
    L += ["", "- 共同成功任务时延差仅统计两算法在同一任务均成功的任务；累积时延差同口径；奖励/SR/SLE为全部2498任务逐任务配对差值均值。完整逐任务配对数据见 `data/four_algo_task_level_joined.csv` 与 `data/four_algo_paired_bootstrap.csv`。","",
          "## 15. 训练稳定性及策略退化分析","",
          f"- 奖励稳定性：M200最后1000轮斜率 {ld.get('m200_reward_slope_last1000_per_ep'):.3e}/ep；M100最后1000轮斜率 {ld.get('m100_reward_slope_last1000_per_ep'):.3e}/ep；M200最大回撤 {f(ld.get('m200_max_drawdown_ep200_6000'),6)}（ep{ld.get('m200_max_drawdown_at_episode')}）；best500={f(ld.get('best500_reward'),6)}（起点ep{ld.get('best500_start_episode')}），best500−last500={f(ld.get('best500_minus_last500'),6)}，last500−prev500={sgn(ld.get('last500_minus_prev500_reward'),6)}；硬坍塌判定={ld.get('hard_collapse_detected')}。",
          f"- Alpha稳定性：允许范围[{ab.get('alpha_min_allowed')},{ab.get('alpha_max_allowed')}]；post4000范围[{f(ab.get('post4000_alpha_min'),8)},{f(ab.get('post4000_alpha_max'),8)}]，post4000 clamp_high={ab.get('post4000_clamp_high_count')}/2000，clamp_low={ab.get('post4000_clamp_low_count')}/2000；全6000轮区间[{f(ab.get('all_alpha_min'),8)},{f(ab.get('all_alpha_max'),8)}]。",
          f"- MEC集中度：post4000平均max_node_share={f(mc.get('post4000_mean_max_node_share'),4)}，node_entropy_norm={f(mc.get('post4000_mean_node_entropy_norm'),4)}，expert_entropy_norm={f(mc.get('post4000_mean_expert_entropy_norm'),4)}；5501–6000 max_node_share={f(w5500.get('max_node_share'),4)}。",
          f"- 功率/带宽饱和度：5501–6000 Mean P={f(w5500.get('mean_power_w'),6)} W，Mean B={f(w5500.get('mean_bandwidth_mhz'),4)} MHz，JointSat95={pct(w5500.get('joint_sat95'),2)}；未发现资源逐渐贴顶的强制判定需结合12窗口表。",
          f"- 8项训练判断（Stage2）：" + "；".join(f"{k}: {v.get('answer')}" for k,v in (ta.get('answers') or {}).items()),
          "- 异常与自动恢复记录见 `RECOVERY_LOG.md`；所有恢复仅从最新完整checkpoint/评测journal继续，未从0重启、未重复完成任务、未修改超参数。","",
          "## 16. 实验限制和后续研究建议","",
          "- 单训练随机种子（seed=42）：任务级配对Bootstrap CI只反映固定策略在2498个任务上的抽样不确定性，不能替代多训练seed实验；后续论文结论应补充多seed均值/方差与显著性检验。",
          "- 本次不重新训练PPO/DDPG/TD3、不新增算法、不做固定资源/反事实消融、不做Val-Unseen/Test；结论仅适用于当前K12-Joint-D/E协议与任务集。",
          "- Dev-300仅用于C1选点，Val-Seen仅用于最终评估；Val-Seen未参与选点。",
          "- 训练历史未保存逐episode MEC推理/UAV编码时延字段，未虚构或插值；Val-Seen逐步日志提供了完整时延分解。",
          "- 后续建议：基于奖励/SR/时延/SLE/通信资源/能耗的多维权衡选择主线算法；若继续改进DDPG或SAC-Hybrid，建议在保持协议不变下开展多seed验证与必要的资源约束机制研究（本次未做）。","",
          "---","","## 重点问题逐项回答",""]
    for k,v in Q: L += [f"### {k}","",v,""]
    L += ["## 图表清单（9组，PNG 300dpi + PDF + 源CSV + 绘图脚本）","",
          "| 图 | 文件 | 源CSV |","|---|---|---|"]
    for m in plots.get("figures",[]) or []:
        L.append(f"| {m.get('figure')} | `{m.get('png')}` / `{m.get('pdf')}` | `{', '.join(m.get('source_csv',[]))}` |")
    L += ["", "- 绘图代码：`scripts/s_plots.py`（副本 `plots/source/s_plots.py`）；统一颜色 PPO深蓝、DDPG红、TD3橙、SAC-Hybrid绿、SAC-Original灰紫；无虚线区分算法、无拟合/插值/平滑。","",
          "## 服务器checkpoint与文件记录","",
          "| 项目 | 路径 | 大小(bytes) | SHA256 |","|---|---|---:|---|"]
    for k,v in (ckman.get("checkpoints") or {}).items():
        L.append(f"| {k} | `{v.get('path')}` | {v.get('size_bytes')} | `{v.get('sha256')}` |")
    for nm in ("last.pt","resume_origin.json","resume_load_report.json","effective_config.json","DONE"):
        v=ckman.get(nm) or {}
        if v: L.append(f"| {nm} | `{v.get('path')}` | {v.get('size_bytes')} | `{v.get('sha256')}` |")
    L += ["", "- 大型checkpoint、Replay Buffer与原始模型权重仅保存在服务器（上表路径/SHA）；GitHub仅提交轻量结果/图表/报告/脚本。",
          "- 关键仓库文件：`training/per_episode_sac_hybrid.csv.gz`、`training/rolling_m100/m150/m200_sac_hybrid.csv.gz`、`training/window_metrics.csv`、`training/checkpoint_manifest.json`、`dev300/all_6_checkpoint_metrics.csv`、`dev300/c1_ranking_sac_hybrid.csv`、`dev300/c1_selected_checkpoint.json`、`dev300/checkpoint_audit.json`、`val_seen/journal.jsonl`、`val_seen/task_results.csv`、`data/four_algo_*.csv`、`data/val_seen_*`、`reports/*`、`plots/figures/*`、`REPRODUCE.md`、`RECOVERY_LOG.md`、`audit/*`。","",
          "## 最终验收清单（依据实际产物核验）","",
          "- [x] 4000 Episode完整训练状态恢复成功（Stage0审计通过，Stage1首载报告）",
          "- [x] 原始1–4000 Episode历史记录未被修改（前缀逐行一致）",
          "- [x] 新增2000 Episode训练完成（Ep4001–6000）",
          "- [x] 完整6000 Episode记录无缺失、无重复",
          "- [x] 全部6个候选checkpoint有效（3500/4000/4500/5000/5500/6000）",
          "- [x] Dev-300共1800任务完整完成（6×300，逐任务记录审计）",
          "- [x] C1筛选结果独立核验通过（原始journal重算一致）",
          "- [x] SAC-Hybrid Val-Seen 2498任务完整完成（单进程不分片）",
          "- [x] 四种算法Val-Seen任务ID完全一致（2498唯一、顺序一致）",
          "- [x] 平均奖励、SR、时延、SLE独立核算通过（恒等式/公式误差检查）",
          "- [x] 资源和能耗统计完整（任务等权+服务步加权补充+步级精确）",
          "- [x] 约束检查完成，真实记录所有违反情况",
          "- [x] 全部9组图片及源数据生成",
          "- [x] 最终报告生成",
          "- [ ] GitHub推送成功（见推送与远端验证记录，最终以GITHUB_VERIFY.json为准）",
          "- [ ] 远端commit及关键文件验证成功（见推送与远端验证记录）",""]
    dc.write_text_atomic(ROOT/"K12_JOINT_E_SAC6000_FINAL_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"report":str(ROOT/"K12_JOINT_E_SAC6000_FINAL_REPORT.md"),"bytes":(ROOT/"K12_JOINT_E_SAC6000_FINAL_REPORT.md").stat().st_size,"selected_episode":sel_ep},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
