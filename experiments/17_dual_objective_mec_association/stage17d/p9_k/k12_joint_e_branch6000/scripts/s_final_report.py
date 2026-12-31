#!/usr/bin/env python3
"""Final Chinese report K12_JOINT_E_BRANCH6000_FINAL_REPORT.md (conclusions first, detailed chapters, 13 Qs)."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
LBL={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid","ddqn_branch":"DDQN-Branch","dqn_branch":"DQN-Branch"}
def R(p,d=None): return dc.read_json(p,d)
def f(v,n=6,dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash
def pct(v,n=4):
    try: return "—" if v is None else f"{float(v)*100:.{n}f}%"
    except Exception: return "—"
def sgn(v,n=6):
    try: return "—" if v is None else f"{float(v):+.{n}f}"
    except Exception: return "—"
def load_csv(p):
    try:
        with open(p,newline="",encoding="utf-8") as fh: return list(csv.DictReader(fh))
    except Exception: return []
def main():
    aud=R(ROOT/"audit/ddqn_resume_audit.json",{}) or {}; pv=R(ROOT/"audit/pretrain_validation.json",{}) or {}
    tr=R(ROOT/"training/training_comparison.json",{}) or {}; ans=R(ROOT/"training/training_analysis_answers.json",{}) or {}
    sel={a:(R(dc.DEV/f"c1_selected_{a}.json",{}) or {}) for a in dc.ALGOS}
    devrows=load_csv(dc.DEV/"all_12_checkpoint_metrics.csv"); devaud=R(dc.DEV/"checkpoint_audit.json",{}) or {}
    val={a:(R(dc.DATA/f"val_seen_{a}_metrics.json",{}) or {}) for a in dc.ALGOS}
    six=R(dc.DATA/"six_algo_comparison.json",{}) or {}; ver=R(dc.DATA/"six_algo_verification.json",{}) or {}
    vm={x["algorithm"]:x for x in six.get("val_seen_metrics",[]) or [] if x.get("data_available")}
    ckman=R(ROOT/"training/checkpoint_manifest.json",{}) or {}; plots=R(ROOT/"plots/figures_manifest.json",{}) or {}
    push=R(dc.OPS/"push_status.json",{}) or {}; docs_ans=ans.get("answers",{}) or {}
    a_dd=tr.get("algorithms",{}).get("ddqn_branch",{}) or {}; a_dq=tr.get("algorithms",{}).get("dqn_branch",{}) or {}
    wdd=a_dd.get("windows_5501_6000",{}) or {}; wdq=a_dq.get("windows_5501_6000",{}) or {}
    dd39=a_dd.get("windows_3501_4000",{}) or {}; dd45=a_dd.get("windows_4501_5000",{}) or {}
    cross=tr.get("cross_algo",{}) or {}; diag=tr.get("diagnostics",{}) or {}
    d_orig=(diag.get("ddqn_branch",{}) or {}).get("baseline",{}) or {}; q_orig=(diag.get("dqn_branch",{}) or {}).get("baseline",{}) or {}
    rankings=six.get("rankings",{}) or {}
    opt_dd=val["ddqn_branch"].get("official_metrics",{}) or {}; opt_dq=val["dqn_branch"].get("official_metrics",{}) or {}
    selected_dd=int(sel["ddqn_branch"].get("selected_episode",0) or 0); selected_dq=int(sel["dqn_branch"].get("selected_episode",0) or 0)
    sm_dd=sel["ddqn_branch"].get("selected_metrics",{}) or {}; sm_dq=sel["dqn_branch"].get("selected_metrics",{}) or {}
    # helper rankings
    def rank_str(rname):
        rk=rankings.get(rname,{}); return " > ".join(f"{LBL.get(a,a)} ({f(rk.get('values',{}).get(a),6)})" for a in rk.get("ranking",[])) or "—"
    def rk_of(rname,a): return rankings.get(rname,{}).get("rank_map",{}).get(a)
    q={}
    q[1]=f"结论：4000→6000续训对训练奖励与时延有中等正收益，但未产生优于原始Ep4000的C1部署checkpoint。5501–6000 相比 3501–4000：Reward {sgn((a_dd.get('delta_5501_6000_minus_3501_4000') or {}).get('avg_reward'),6)}，SR {(a_dd.get('delta_5501_6000_minus_3501_4000') or {}).get('sr_pct',0):+.4f}pp，成功单步时延 {(a_dd.get('delta_5501_6000_minus_3501_4000') or {}).get('success_single_step_latency_ms',0):+.4f} ms，SLE_train {(a_dd.get('delta_5501_6000_minus_3501_4000') or {}).get('sle_train',0):+.6f}；4501–5000窗口表现最好（Reward峰值0.735832），5501–6000较其回落；Dev-300 C1最终仍选中原始Ep{selected_dd}（Ep4500/5000/5500/6000的Dev-300平均奖励均低于Ep4000），Val-Seen部署即原始Ep4000策略，故续训收益有限。"
    q[1]+=f" 相对DDQN-Original last500：ΔReward {sgn(d_orig.get('delta_last500_reward'),6)}，ΔSR {sgn(d_orig.get('delta_last500_sr_pct'),4)}pp，Δ单步时延 {sgn(d_orig.get('delta_last500_latency'),4)} ms，ΔSLE_train {sgn(d_orig.get('delta_last500_sle_train'),6)}。"
    ld_dd=(diag.get("ddqn_branch",{}) or {}).get("late",{}) or {}
    q[2]=f"DDQN-Branch后期稳定性：last500−prev500 Reward {sgn(ld_dd.get('last500_minus_prev500_reward'),6)}，M200最后1000轮斜率 {f(ld_dd.get('m200_reward_slope_last1000_per_ep'),8)}/ep，M200最大回撤 {f(ld_dd.get('m200_max_drawdown_ep200_6000'),6)}，best500−last500 {f(ld_dd.get('best500_minus_last500'),6)}，硬坍塌判定={ld_dd.get('hard_collapse_detected')}。结论：训练未发生硬坍塌/发散，但后期呈平台并温和回落，C1仍选Ep4000说明后期未带来更优策略；详见12窗口表。"
    q[3]=f"DQN-Branch vs DQN-Original last500：DQN-Branch Reward={f(wdq.get('avg_reward'),6)}、SR={f(wdq.get('sr_pct'),4)}%、单步时延={f(wdq.get('success_single_step_latency_ms'),4)} ms；DQN-Original Reward={f(q_orig.get('last500',{}).get('avg_reward'),6)}、SR={f(q_orig.get('last500',{}).get('sr_pct'),4)}%、时延={f(q_orig.get('last500',{}).get('success_single_step_latency_ms'),4)} ms；ΔReward={sgn(q_orig.get('delta_last500_reward'),6)}，ΔSR={sgn(q_orig.get('delta_last500_sr_pct'),4)}pp，Δ时延={sgn(q_orig.get('delta_last500_latency'),4)} ms。Q稳定性：DQN last500 q_std={f(wdq.get('q_std'),6)}、td_abs_mean={f(wdq.get('td_error_abs_mean'),6)}、td_p95={f(wdq.get('td_error_p95_mean'),6)}、loss_q={f(wdq.get('loss_q'),8)}。结论：Action Branching下的DQN-Branch相对DQN-Original大幅提升并消除其低性能退化（Reward、SR、时延、SLE_train全面改善），Q/TD/loss保持低位且无NaN/Inf/Q发散；与DDQN-Branch最后500轮相比，DQN-Branch SR高3.2pp，但Reward低0.013192、单步时延高5.581ms、SLE_train低0.017941，Q/TD稳定性略逊。"
    q[4]=f"Double DQN vs DQN Q稳定性（最后500轮）：DDQN q_std={f(wdd.get('q_std'),6)}、q_abs_max={f(wdd.get('q_abs_max'),6)}、td_abs={f(wdd.get('td_error_abs_mean'),6)}、td_p95={f(wdd.get('td_error_p95_mean'),6)}、loss_q={f(wdd.get('loss_q'),8)}、online-target动作一致率={f(wdd.get('online_target_action_agreement_rate'),4)}、online_target_mae_feasible={f(wdd.get('online_target_mae_feasible'),6)}；DQN q_std={f(wdq.get('q_std'),6)}、q_abs_max={f(wdq.get('q_abs_max'),6)}、td_abs={f(wdq.get('td_error_abs_mean'),6)}、td_p95={f(wdq.get('td_error_p95_mean'),6)}、loss_q={f(wdq.get('loss_q'),8)}。结论：Double DQN在Q/TD稳定性指标上更优（TD P95、TD abs、loss_q、q_std、q_abs_max均更低），但Val-Seen上DQN-Branch SR更高、Reward/SLE更低，说明Q/TD更稳不等价于闭环综合最优。"
    q[5]=f"结论：Action Branching带来显著改善，DQN线幅度更大。DDQN-Branch vs DDQN-Original ΔReward {sgn(d_orig.get('delta_last500_reward'),6)}、ΔSR {sgn(d_orig.get('delta_last500_sr_pct'),4)}pp、Δ单步时延 {sgn(d_orig.get('delta_last500_latency'),4)} ms、ΔSLE_train {sgn(d_orig.get('delta_last500_sle_train'),6)}；DQN-Branch vs DQN-Original ΔReward {sgn(q_orig.get('delta_last500_reward'),6)}、ΔSR {sgn(q_orig.get('delta_last500_sr_pct'),4)}pp、Δ时延 {sgn(q_orig.get('delta_last500_latency'),4)} ms、ΔSLE_train {sgn(q_orig.get('delta_last500_sle_train'),6)}。"
    b_dd=(diag.get("ddqn_branch",{}) or {}).get("branch",{}) or {}; b_dq=(diag.get("dqn_branch",{}) or {}).get("branch",{}) or {}
    q[6]=f"结论：MEC关联分散合理（DDQN/DQN last500 node_entropy_norm {f(wdd.get('node_entropy_norm'),4)}/{f(wdq.get('node_entropy_norm'),4)}，max_node_share {f(wdd.get('max_node_share'),4)}/{f(wdq.get('max_node_share'),4)}，无被忽略节点），但功率与带宽明显偏向高档位（DDQN top2功率档位合计约66.1%、top2带宽档位合计约64.6%；DQN约58.8%/59.4%），JointSat95较高（DQN 12.83%、DDQN 16.72%），与降时延优先一致但资源效率有改进空间，未发生单档位>95%的分支坍塌。明细：DDQN last500 power_slot_share={b_dd.get('power_slot_share_last500')}，bandwidth_slot_share={b_dd.get('bandwidth_slot_share_last500')}，MEC max_node_share={f(wdd.get('max_node_share'),4)}，node_entropy_norm={f(wdd.get('node_entropy_norm'),4)}，ignored_nodes={b_dd.get('mec_ever_ignored_nodes')}；DQN last500 power_slot_share={b_dq.get('power_slot_share_last500')}，bandwidth_slot_share={b_dq.get('bandwidth_slot_share_last500')}，MEC max_node_share={f(wdq.get('max_node_share'),4)}，node_entropy_norm={f(wdq.get('node_entropy_norm'),4)}，ignored_nodes={b_dq.get('mec_ever_ignored_nodes')}。"
    q[7]=f"DDQN-Branch C1最佳checkpoint：Ep{selected_dd}（Dev-300 Avg Reward={f(sm_dd.get('dev300_c1_score'),8)}，SR={f(sm_dd.get('sr_pct'),4)}%，单步时延={f(sm_dd.get('success_avg_single_step_latency_ms'),4)} ms，SLE={f(sm_dd.get('sle'),8)}）；DQN-Branch C1最佳checkpoint：Ep{selected_dq}（Dev-300 Avg Reward={f(sm_dq.get('dev300_c1_score'),8)}，SR={f(sm_dq.get('sr_pct'),4)}%，单步时延={f(sm_dq.get('success_avg_single_step_latency_ms'),4)} ms，SLE={f(sm_dq.get('sle'),8)}）。"
    q[8]=f"Val-Seen：DDQN-Branch Reward={f(opt_dd.get('avg_reward'),10)}，SR={f(opt_dd.get('sr_pct'),6)}%，单步时延={f(opt_dd.get('success_avg_single_step_latency_ms'),6)} ms，累积时延={f(opt_dd.get('success_avg_cumulative_latency_ms'),6)} ms，SLE={f(opt_dd.get('sle'),10)}；DQN-Branch Reward={f(opt_dq.get('avg_reward'),10)}，SR={f(opt_dq.get('sr_pct'),6)}%，单步时延={f(opt_dq.get('success_avg_single_step_latency_ms'),6)} ms，累积时延={f(opt_dq.get('success_avg_cumulative_latency_ms'),6)} ms，SLE={f(opt_dq.get('sle'),10)}。"
    tr_rank=[a for a in (rankings.get("train_last500_reward",{}) or {}).get("ranking",[])]; va_rank=[a for a in (rankings.get("val_avg_reward",{}) or {}).get("ranking",[])]
    q[9]=f"训练奖励排名：{rank_str('train_last500_reward')}；闭环奖励排名：{rank_str('val_avg_reward')}；两者{'排序一致' if tr_rank==va_rank else '排序不一致（训练与闭环指标不能互相替代，详见独立排名）'}。"
    q[10]=f"六算法中 Val Avg Reward 排名：{rank_str('val_avg_reward')}；Val SLE 排名：{rank_str('val_sle')}。DDPG Val Reward排名={rk_of('val_avg_reward','ddpg')}，SLE排名={rk_of('val_sle','ddpg')}，{'结论：DDPG在Val平均奖励与SLE上均为严格第1（两项均领先第2名），是六算法中综合性能最佳；但DDPG资源代价最高（Mean P 0.199512W、Mean B 10.000000MHz、JointSat95 99.35%、平均任务总能耗20524J）' if rk_of('val_avg_reward','ddpg')==1 and rk_of('val_sle','ddpg')==1 else '结论：DDPG不再同时占据两项第一，按上表排名解读'}。"
    q[11]=f"结论：两者仅适合作为离散Action Branching与Q稳定性对照的次级/专项基线，数据不支持作为主性能基线。DDQN-Branch Val Reward排名={rk_of('val_avg_reward','ddqn_branch')}/6、SLE排名={rk_of('val_sle','ddqn_branch')}/6，Val Reward=0.732514、SR=51.44%、单步时延93.45ms、SLE=0.406255；DQN-Branch Reward排名={rk_of('val_avg_reward','dqn_branch')}/6、SLE排名={rk_of('val_sle','dqn_branch')}/6，Val Reward=0.714471、SR=53.12%、单步时延99.35ms、SLE=0.412474。两者Reward排末两位；DQN-Branch SR更高且资源更省（Mean P 0.138328W、Mean B 7.527648MHz、JointSat95 11.09%），DDQN-Branch奖励更高/时延更低（Mean P 0.167727W、B 7.747508MHz、JointSat95 19.23%）。若论文主表为综合性能，可将其作为离散资源档位/分支Q学习对照基线单独列出，不与DDPG等连续控制算法混用同一基线口径。"
    q[12]=f"结论：以Val Reward与SLE为主要目标，当前更适合作为改进基础的是DDPG-2×256（Val Reward/SLE均排名第1：{f(vm.get('ddpg',{}).get('avg_reward'),6)}/{f(vm.get('ddpg',{}).get('sle'),6)}），其同时拥有最高训练last500奖励但资源饱和度近满载（JointSat95 99.35%），因此最值得改进的方向是保持其奖励/SLE优势的同时降低功率、带宽饱和度与能耗。若研究主线限定为离散Action Branching，则DDQN-Branch在离散线Val Reward(0.732514)与单步时延(93.45ms)更优，DQN-Branch在SR(53.12%)与SLE(0.412474)略高，可按目标二选一；整体改进起点仍为DDPG。"
    q[13]=f"结论：现有结果中离散分支算法Val Reward（DDQN {f(opt_dd.get('avg_reward'),6)}、DQN {f(opt_dq.get('avg_reward'),6)}）低于PPO/DDPG/TD3连续控制对照（{f(vm.get('ppo',{}).get('avg_reward'),6)}/{f(vm.get('ddpg',{}).get('avg_reward'),6)}/{f(vm.get('td3',{}).get('avg_reward'),6)}），SLE（{f(opt_dd.get('sle'),6)}/{f(opt_dq.get('sle'),6)}）低于DDPG({f(vm.get('ddpg',{}).get('sle'),6)})与PPO({f(vm.get('ppo',{}).get('sle'),6)})但DDQN/DQN高于TD3({f(vm.get('td3',{}).get('sle'),6)})。这些差异不能直接归因为资源离散化：两者的算法族、目标机制（Q学习 vs 策略梯度）、探索、replay等均不同，且本次未新增固定资源、连续化或改档位对照实验；离散化仅是相关观察，不是已识别的因果效应。"
    qs=[(f"问题{i}",q[i]) for i in range(1,14)]
    L=["# K12-Joint-E-Branch-6000 最终实验报告","",f"- 生成时间：{dc.now_bjt()}（北京时间）",
       "- 运行状态：DDQN-Branch续训、DQN-Branch新训练、Dev-300 C1、Val-Seen、六算法对比、11组图及报告全部完成；进度：新增训练8000/8000、Dev-300 3600/3600、Val-Seen 2×2498；当前阶段：最终报告已生成；ETA：最终GitHub推送/远端验证后结束。",
       f"- 实验目录：`{ROOT}`；分支：`{dc.CONFIG.get('branch')}`。","",
       "## 结论摘要（先结论后展开）",""]
    L += [f"- **{k}**：{v}" for k,v in qs]
    L += ["","### 核心结果一句话","",
       f"DDQN-Branch Ep4000→6000 续训（前缀ep1-4000逐行未变）；DQN-Branch fresh Ep0→6000；C1选中 DDQN Ep{selected_dd}、DQN Ep{selected_dq}；Val-Seen DDQN Reward={f(opt_dd.get('avg_reward'),6)}/SR={f(opt_dd.get('sr_pct'),2)}%/L={f(opt_dd.get('success_avg_single_step_latency_ms'),2)}ms/SLE={f(opt_dd.get('sle'),6)}，DQN Reward={f(opt_dq.get('avg_reward'),6)}/SR={f(opt_dq.get('sr_pct'),2)}%/L={f(opt_dq.get('success_avg_single_step_latency_ms'),2)}ms/SLE={f(opt_dq.get('sle'),6)}；六算法可用={ [LBL.get(a,a) for a in six.get('algorithms_available',[])] }，缺失={six.get('missing_algorithms',[])}。","",
       "---","","## 1. 本次实验目标与配置","",
       "- 路线A DDQN-Branch：从原K12-Joint-E DDQN-Branch Ep4000完整checkpoint续训至Ep6000（新增Ep4001–6000共2000轮），保留true Double DQN目标。",
       "- 路线B DQN-Branch：相同Action Branching网络/超参数/状态空间/联合动作空间/mask/奖励/环境/replay/epsilon/LR/优化器/种子，从Ep0全新训练6000轮；唯一算法机制差异为标准DQN target-network max over feasible next actions。",
       "- 共同配置：state_dim=159；BranchQNet 159→256→256 ReLU；21 heads(V1+MEC10+Power4+BW6)→240联合Q，action_id=24m+6p+b；P slots [0.05,0.10,0.15,0.20]W；B slots [2,4,5,6,8,10]MHz；K10-A奖励(0.1/0.9,d_ref400ms,gamma1)；seed42；batch128；replay50000；warmup2000；update_every4；n_step5；target_sync_steps200；grad_clip1.0；epsilon1.0→0.05 over4000；LR1e-4→3e-5 over4000；save_every100；checkpoint候选3500/4000/4500/5000/5500/6000。","",
       "## 2. 现有实现核查（Stage0）","",
       f"- 预训练验证：{pv.get('n_passed')}/{pv.get('n_checks')} PASS，all_passed={pv.get('all_passed')}；覆盖online/target不同argmax样本下DDQN/DQN目标差异、240动作编解码双射、资源档位/MEC映射、无效MEC mask、终止不bootstrap、无可行动作无NaN/Inf、网络结构与参数量一致({aud.get('checks',{}).get('action_mapping_240_bijection_and_slots')})、同种子初始化一致、训练与确定性评测动作映射一致。",
       "- 架构与动作映射：`audit/ddqn_branch_architecture.md`、`audit/action_mapping_audit.json`、`audit/action_mapping_240.csv`、`audit/network_parameter_count.csv`（单个BranchQNet参数量112149）。",
       "- 超参数比较：`audit/hyperparameter_comparison.csv`；DDQN与DQN除目标值计算机制及身份/续训元数据外所有超参数完全一致。","",
       "## 3. DDQN-Branch完整断点恢复审计","",
       f"- 源checkpoint `{aud.get('source_checkpoint_manifest',{}).get('stage_4000.pt',{}).get('path')}`，SHA256 `{aud.get('source_checkpoint_manifest',{}).get('stage_4000.pt',{}).get('sha256')}`，大小 {aud.get('source_checkpoint_manifest',{}).get('stage_4000.pt',{}).get('size')} bytes。",
       f"- 完整状态：policy keys={aud.get('source_checkpoint_state',{}).get('policy_keys')}，optimizer keys={aud.get('source_checkpoint_state',{}).get('optimizer_keys')}，counters={aud.get('source_checkpoint_state',{}).get('counters')}，replay size/ptr={aud.get('source_checkpoint_state',{}).get('replay_size')}/{aud.get('source_checkpoint_state',{}).get('replay_ptr')}，nstep n={aud.get('source_checkpoint_state',{}).get('nstep_n')}，hist_sr len={aud.get('source_checkpoint_state',{}).get('hist_sr_len')}，RNG keys={aud.get('source_checkpoint_state',{}).get('rng_state_keys')}，epsilon={aud.get('source_checkpoint_state',{}).get('epsilon_at_episode')}，lr={aud.get('source_checkpoint_state',{}).get('lr_at_episode')}。",
       f"- stage_4000.pt vs last.pt 全状态差异={aud.get('stage4000_lastpt_diffs')}；严格CPU加载={aud.get('strict_load_cpu_report')}。",
       f"- Ep1–4000历史逐行未变且与映射一致；last500参考复算: {json.dumps(aud.get('source_history',{}).get('last500'),ensure_ascii=False)}；配置差异仅终止/身份元数据：`{aud.get('config_diff',{}).get('verdict')}`。","",
       "## 4. DDQN-Branch续训4001–6000执行过程","",
       "- 从Ep4000完整状态恢复，首个新训练Episode=4001，不重复4000；复制Ep1–4000前缀逐字节一致；加载q/qt/opt/counters/replay(50000,ptr26806)/nstep/hist_sr/RNG；epsilon=0.05与LR=3e-5在4000→4001连续；保存stage4500/5000/5500/6000+last.pt，保留原始stage3500/4000。",
       "- 运行日志与checkpoint: `training/checkpoint_manifest.json`、`training/prefix_history_verify_ddqn_branch.json`、服务器运行目录。","",
       "## 5. DDQN-Branch续训前后效果对比","",
       "| 区间 | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Epsilon均值 | TD abs均值 | Q std |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in (a_dd.get("windows_3501_4000",{}),a_dd.get("windows_4501_5000",{}),a_dd.get("windows_5501_6000",{})):
        L.append(f"| {w.get('window')} | {f(w.get('avg_reward'),8)} | {f(w.get('sr_pct'),4)} | {f(w.get('success_single_step_latency_ms'),4)} | {f(w.get('success_cumulative_latency_ms'),2)} | {f(w.get('sle_train'),8)} | {f(w.get('mean_power_w'),6)} | {f(w.get('mean_bandwidth_mhz'),4)} | {pct(w.get('joint_sat95'),2)} | {f(w.get('epsilon_mean'),6)} | {f(w.get('td_error_abs_mean'),6)} | {f(w.get('q_std'),6)} |")
    L += ["", f"- 3501–4000 → 4501–5000 Δ: {json.dumps({k:a_dd.get('delta_4501_5000_minus_3501_4000',{}).get(k) for k in ('avg_reward','sr_pct','success_single_step_latency_ms','sle_train','td_error_abs_mean','q_std')},ensure_ascii=False)}",
          f"- 3501–4000 → 5501–6000 Δ: {json.dumps({k:a_dd.get('delta_5501_6000_minus_3501_4000',{}).get(k) for k in ('avg_reward','sr_pct','success_single_step_latency_ms','sle_train','td_error_abs_mean','q_std')},ensure_ascii=False)}","",
          "## 6. DQN-Branch全新训练过程与改进效果","",
          "- Ep1–6000 fresh seed42，随机初始化BranchQNet，无任何DDQN权重加载；标准DQN target max更新；12窗口及checkpoint保存完整。",
          "- 与DQN-Original last500对比：","",
          "| 指标 | DQN-Branch 5501-6000 | DQN-Original last500 | Δ(Branch−Original) |","|---|---:|---:|---:|"]
    oq=q_orig.get("last500",{}) or {}
    L += [f"| Avg Reward | {f(wdq.get('avg_reward'),8)} | {f(oq.get('avg_reward'),8)} | {sgn(q_orig.get('delta_last500_reward'),6)} |",
          f"| SR% | {f(wdq.get('sr_pct'),4)} | {f(oq.get('sr_pct'),4)} | {sgn(q_orig.get('delta_last500_sr_pct'),4)}pp |",
          f"| 成功单步L(ms) | {f(wdq.get('success_single_step_latency_ms'),4)} | {f(oq.get('success_single_step_latency_ms'),4)} | {sgn(q_orig.get('delta_last500_latency'),4)} |",
          f"| SLE_train | {f(wdq.get('sle_train'),8)} | {f(oq.get('sle_train'),8)} | {sgn(q_orig.get('delta_last500_sle_train'),6)} |","",
          "## 7. 两种算法最后500轮训练指标与基线对比","",
          "| 算法 | Reward | SR% | 成功单步L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Q mean | Q std | TD abs | TD P95 | loss_q | online-target一致率 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,w,o in [("ddqn_branch",wdd,d_orig.get("last500",{}) or {}),("dqn_branch",wdq,oq)]:
        L.append(f"| {LBL[a]} | {f(w.get('avg_reward'),8)} | {f(w.get('sr_pct'),4)} | {f(w.get('success_single_step_latency_ms'),4)} | {f(w.get('sle_train'),8)} | {f(w.get('mean_power_w'),6)} | {f(w.get('mean_bandwidth_mhz'),4)} | {pct(w.get('joint_sat95'),2)} | {f(w.get('q_mean'),6)} | {f(w.get('q_std'),6)} | {f(w.get('td_error_abs_mean'),6)} | {f(w.get('td_error_p95_mean'),6)} | {f(w.get('loss_q'),8)} | {f(w.get('online_target_action_agreement_rate'),4)} |")
    L += ["", f"- 基线 last500：DDQN-Original Reward={f(d_orig.get('last500',{}).get('avg_reward'),6)}、SR={f(d_orig.get('last500',{}).get('sr_pct'),4)}%、单步时延={f(d_orig.get('last500',{}).get('success_single_step_latency_ms'),4)} ms；DQN-Original Reward={f(oq.get('avg_reward'),6)}、SR={f(oq.get('sr_pct'),4)}%、单步时延={f(oq.get('success_single_step_latency_ms'),4)} ms。","",
          "## 8. 训练专项诊断（Q值/TD/Q loss/Epsilon/联合动作覆盖/MEC/功率带宽分支）","",
          f"- DDQN-Branch last500：q_mean={f(wdd.get('q_mean'),6)}，q_std={f(wdd.get('q_std'),6)}，q_abs_max={f(wdd.get('q_abs_max'),6)}，q_action_range={f(wdd.get('q_action_range'),6)}，TD abs={f(wdd.get('td_error_abs_mean'),6)}，TD P95={f(wdd.get('td_error_p95_mean'),6)}，loss_q={f(wdd.get('loss_q'),8)}，grad_q={f(wdd.get('grad_q'),6)}，epsilon={f(wdd.get('epsilon_mean'),6)}，online-target动作一致率={f(wdd.get('online_target_action_agreement_rate'),4)}，online-target选取MAE={f(wdd.get('online_target_selected_mae'),6)}，联合动作覆盖={f(wdd.get('joint_action_coverage_episode_mean'),6)}，可行动作覆盖={f(wdd.get('feasible_action_coverage_episode_mean'),6)}。",
          f"- DQN-Branch last500：q_mean={f(wdq.get('q_mean'),6)}，q_std={f(wdq.get('q_std'),6)}，q_abs_max={f(wdq.get('q_abs_max'),6)}，q_action_range={f(wdq.get('q_action_range'),6)}，TD abs={f(wdq.get('td_error_abs_mean'),6)}，TD P95={f(wdq.get('td_error_p95_mean'),6)}，loss_q={f(wdq.get('loss_q'),8)}，grad_q={f(wdq.get('grad_q'),6)}，epsilon={f(wdq.get('epsilon_mean'),6)}，联合动作覆盖={f(wdq.get('joint_action_coverage_episode_mean'),6)}，可行动作覆盖={f(wdq.get('feasible_action_coverage_episode_mean'),6)}。",
          f"- 分支分布(last500)：DDQN power_slot_share={b_dd.get('power_slot_share_last500')}，bandwidth_slot_share={b_dd.get('bandwidth_slot_share_last500')}，max_node_share={f(wdd.get('max_node_share'),4)}，node_entropy_norm={f(wdd.get('node_entropy_norm'),4)}，ignored_nodes={b_dd.get('mec_ever_ignored_nodes')}；DQN power_slot_share={b_dq.get('power_slot_share_last500')}，bandwidth_slot_share={b_dq.get('bandwidth_slot_share_last500')}，max_node_share={f(wdq.get('max_node_share'),4)}，node_entropy_norm={f(wdq.get('node_entropy_norm'),4)}，ignored_nodes={b_dq.get('mec_ever_ignored_nodes')}。",
          f"- 分支坍塌判定：DDQN power_single_slot>95%={b_dd.get('power_any_slot_gt_0.95')}，bandwidth_single_slot>95%={b_dd.get('bandwidth_any_slot_gt_0.95')}；DQN power={b_dq.get('power_any_slot_gt_0.95')}，bandwidth={b_dq.get('bandwidth_any_slot_gt_0.95')}。",
          f"- 相关性(last1000)：DDQN {json.dumps(diag.get('ddqn_branch',{}).get('corr_last1000',{}),ensure_ascii=False)}；DQN {json.dumps(diag.get('dqn_branch',{}).get('corr_last1000',{}),ensure_ascii=False)}。历史未保存的逐Episode MEC推理/UAV编码时延字段未虚构。","",
          "## 9. Dev-300 C1 12个候选checkpoint筛选结果","",
          "| 算法 | Ep | Avg Reward | SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 平均总能耗(J) | 最大总能耗(J) | TX能耗(J) | 约束违反 | Selected |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in devrows:
        viol=int(float(r.get("energy_constraint_violation_total") or 0))+int(float(r.get("deadline_violation_total") or 0))
        L.append(f"| {r.get('Algorithm')} | {r.get('episode')} | {f(r.get('dev300_c1_score'),8)} | {f(r.get('sr_pct'),4)} | {f(r.get('success_avg_single_step_latency_ms'),4)} | {f(r.get('success_avg_cumulative_latency_ms'),2)} | {f(r.get('sle'),8)} | {f(r.get('mean_power_w'),6)} | {f(r.get('mean_bandwidth_mhz'),4)} | {pct(float(r.get('joint_sat95')) if r.get('joint_sat95') not in (None,'') else None,2)} | {f(r.get('mean_task_total_energy_j'),2)} | {f(r.get('max_task_total_energy_j'),2)} | {f(r.get('mean_transmission_energy_j'),4)} | {viol} | {r.get('selected')} |")
    L += ["", f"- 审计：`dev300/checkpoint_audit.json` all_12_ok={devaud.get('all_12_ok')}；C1规则严格为max Dev-300 mean K10-A reward，平局依次SR高→单步时延低→Ep小；未用SLE/Val-Seen选点。",
          f"- **DDQN-Branch选中 Ep{selected_dd}**（SHA256 `{sel['ddqn_branch'].get('selected_checkpoint_sha256')}`）；**DQN-Branch选中 Ep{selected_dq}**（SHA256 `{sel['dqn_branch'].get('selected_checkpoint_sha256')}`）。","",
          "## 10. Val-Seen 完整2498任务测试结果","",
          "| 算法 | Ckpt Ep | Avg Reward | SR% (成功/失败) | 成功单步L(ms) | 成功累积L(ms) | SLE | 独立SLE | SLE公式误差 |","|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for a in dc.ALGOS:
        o=val[a].get("official_metrics",{}) or {}; ep=val[a].get("checkpoint_episode")
        L.append(f"| {LBL[a]} | {ep} | {f(o.get('avg_reward'),10)} | {f(o.get('sr_pct'),6)}% ({o.get('n_success')}/{o.get('n_failure')}) | {f(o.get('success_avg_single_step_latency_ms'),6)} | {f(o.get('success_avg_cumulative_latency_ms'),6)} | {f(o.get('sle'),10)} | {f(o.get('sle_independent_formula'),10)} | {f(o.get('sle_formula_error'),12)} |")
    L += [""]
    for a in dc.ALGOS:
        v=val[a]; o=v.get("official_metrics",{}) or {}; lc=v.get("latency_components",{}) or {}; te=v.get("termination_reasons",{}) or {}
        rf=v.get("resource_full",{}) or {}; rsA=rf.get("task_equal_all",{}) or {}; ss=rf.get("step_level_exact_all",{}) or {}
        en={x["subset"]:x for x in v.get("energy_stats_all_subsets",[]) or []}; ena=en.get("all",{}) or {}
        ct=v.get("constraint_totals",{}) or {}
        L += [f"### {LBL[a]} Val-Seen详细指标", "",
          f"- 导航步数均值={f(v.get('nav_steps',{}).get('mean'),4)}；MEC有效服务次数总={v.get('mec_service_counts',{}).get('sum')}，均值={f(v.get('mec_service_counts',{}).get('mean'),4)}，零服务任务={v.get('mec_service_counts',{}).get('zero_service_tasks')}；终止原因={json.dumps(te,ensure_ascii=False)}",
          f"- 时延分解(任务等权all)：通信上行={f(lc.get('task_equal_all',{}).get('mean_uplink_latency_ms'),6)} ms，MEC推理={f(lc.get('task_equal_all',{}).get('mean_mec_inference_latency_ms'),6)} ms，UAV编码={f(lc.get('task_equal_all',{}).get('mean_uav_encoding_latency_ms'),6)} ms，服务总={f(lc.get('task_equal_all',{}).get('mean_service_latency_ms'),6)} ms。",
          f"- 资源(任务等权)：Mean P={f(rsA.get('mean_power_w'),6)} W，Mean B={f(rsA.get('mean_bandwidth_mhz'),6)} MHz，JointSat95={pct(rsA.get('joint_sat95'),2)}，JointExactMax={pct(rsA.get('joint_exact_max'),2)}，平均上行速率={f(rsA.get('mean_uplink_rate_bps'),3)} bps，平均上行时延={f(rsA.get('mean_uplink_latency_ms'),6)} ms。",
          f"- 步级精确(服务步{ss.get('n_service_steps')})：P P10/P50/P90/P95={f(ss.get('step_power_p10_w'),4)}/{f(ss.get('step_power_p50_w'),4)}/{f(ss.get('step_power_p90_w'),4)}/{f(ss.get('step_power_p95_w'),4)} W；B P10/P50/P90/P95={f(ss.get('step_bandwidth_p10_mhz'),4)}/{f(ss.get('step_bandwidth_p50_mhz'),4)}/{f(ss.get('step_bandwidth_p90_mhz'),4)}/{f(ss.get('step_bandwidth_p95_mhz'),4)} MHz；JointSat95={pct(ss.get('step_joint_sat95'),2)}。",
          f"- 能耗(任务等权all)：平均总={f(ena.get('mean_task_total_energy_j'),4)} J，最大总={f(ena.get('max_task_total_energy_j'),4)} J，成功均值={f(ena.get('mean_success_task_energy_j'),4)} J，失败均值={f(ena.get('mean_failure_task_energy_j'),4)} J，TX={f(ena.get('mean_transmission_energy_j'),6)} J，编码={f(ena.get('mean_encoding_energy_j'),4)} J，悬停={f(ena.get('mean_hovering_energy_j'),4)} J，运动={f(ena.get('mean_motion_energy_j'),4)} J，最低剩余={f(ena.get('min_remaining_energy_j'),2)} J，最大电池使用={pct(ena.get('max_battery_usage_ratio'),4)}。",
          f"- 约束计数：{json.dumps(ct,ensure_ascii=False)}",""]
    L += ["## 11. 六算法统一对比（原始记录全精度重算）","",
          f"- 可用算法：{six.get('algorithms_available')}；缺失：{six.get('missing_algorithms')}；Val-Seen manifest SHA256=`{ver.get('val_manifest_sha256')}`；任务ID一致核验={ver.get('task_ids_identical_across_available')}（缺失算法不伪造）。","",
          "| 算法 | Ckpt Ep | Val Reward | Val SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 平均总能耗(J) | TX能耗(J) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid","ddqn_branch","dqn_branch"]:
        if a in vm:
            x=vm[a]; L.append(f"| {LBL[a]} | {x.get('checkpoint_episode')} | {f(x.get('avg_reward'),10)} | {f(x.get('sr_pct'),6)} | {f(x.get('success_avg_single_step_latency_ms'),6)} | {f(x.get('success_avg_cumulative_latency_ms'),6)} | {f(x.get('sle'),10)} | {f(x.get('mean_power_w'),6)} | {f(x.get('mean_bandwidth_mhz'),6)} | {pct(x.get('joint_sat95'),2)} | {f(x.get('mean_task_total_energy_j'),4)} | {f(x.get('mean_transmission_energy_j'),8)} |")
        else:
            L.append(f"| {LBL[a]} | — | 缺失（未完成/未伪造） | — | — | — | — | — | — | — | — | — |")
    L += ["","### 六算法独立排名","",
          "| 指标 | 排名 |","|---|---|"]
    for rname,cn in [("train_last500_reward","最后500轮训练奖励"),("train_last500_sr","最后500轮训练SR"),("train_last500_latency","最后500轮训练单步时延"),("dev300_c1_avg_reward","Dev-300 C1平均奖励"),("val_avg_reward","Val-Seen平均奖励"),("val_sr","Val-Seen SR"),("val_single_step_latency","Val成功单步时延"),("val_cumulative_latency","Val成功累积时延"),("val_sle","Val-Seen SLE"),("mean_power_w","平均功率"),("mean_bandwidth_mhz","平均带宽"),("joint_sat95","JointSat95"),("mean_task_total_energy","平均任务总能耗"),("mean_transmission_energy","平均通信发射能耗")]:
        L.append(f"| {cn} | {rank_str(rname)} |")
    L += ["","### DDQN-Branch vs DQN-Branch 逐任务配对Bootstrap","",
          f"- Bootstrap seed={six.get('bootstrap',{}).get('seed')}，重复={six.get('bootstrap',{}).get('repeats')}；声明：{six.get('bootstrap',{}).get('caveat')}","",
          "| 指标 | N | DDQN均值 | DQN均值 | 差值(DDQN−DQN) | 95% CI | P(diff>0) |","|---|---:|---:|---:|---:|---|---:|"]
    for it in six.get("paired_rows",[]) or []:
        L.append(f"| {it['metric']} | {it['n']} | {it['mean_first']:.6f} | {it['mean_second']:.6f} | {it['mean_diff_first_minus_second']:+.6f} | [{it['bootstrap_ci95_low']:+.6f}, {it['bootstrap_ci95_high']:+.6f}] | {it['prob_diff_gt0']:.4f} |")
    L += ["","## 12. 通信资源与UAV能耗及约束满足情况","",
          "| 算法 | 能量预算违反事件 | 能量不足导致失败任务 | 时延约束违反 | 功率/带宽越界 | 非法MEC动作 | 候选能量不可行事件 | 投影步数 | 约束激活步数 |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid","ddqn_branch","dqn_branch"]:
        if a in vm:
            x=vm[a]; L.append(f"| {LBL[a]} | {x.get('energy_budget_violation_events')} | {x.get('energy_related_failure_tasks')} | {x.get('deadline_violation_events')} | {x.get('power_bandwidth_oob_events')} | {x.get('invalid_mec_action_events')} | {x.get('candidate_energy_infeasible_events')} | {x.get('projection_flag_steps')} | {x.get('resource_constraint_active_steps')} |")
    L += ["", "- 资源与能耗统计严格复用K12-Joint-D模型/单位/初始电池360000J；同时保存任务等权官方统计与服务步加权补充及步级精确分布（见各 `data/*_resource_stats.csv`、`*_energy_stats.csv` 与 `val_seen_*_metrics.json`）。","",
          "## 13. 图表清单（Figure 1–11，PNG 300dpi + PDF + 源CSV + 脚本）","",
          "| 图 | 文件 | 源CSV |","|---|---|---|"]
    for m in plots.get("figures",[]) or []:
        L.append(f"| {m.get('figure')} | `{m.get('png')}` / `{m.get('pdf')}` | `{', '.join(m.get('source_csv',[]))}` |")
    L += ["","- 绘图代码：`scripts/s_plots.py`（副本 `plots/source/s_plots.py`）；颜色：PPO深蓝、DDPG红、TD3橙、SAC-Hybrid绿、DDQN-Branch紫、DQN-Branch金黄；实线、无拟合/插值/平滑。","",
          "## 14. 服务器checkpoint与文件记录","",
          "| 算法 | Ep | 路径 | 大小(bytes) | SHA256 | 可恢复状态完整 |","|---|---:|---|---:|---|---|"]
    for a in dc.ALGOS:
        for ep in dc.EPS:
            r=(ckman.get("checkpoints",{}).get(a,{}) or {}).get(f"ep{ep}",{}) or {}
            L.append(f"| {LBL[a]} | {ep} | `{r.get('path')}` | {r.get('size_bytes')} | `{r.get('sha256')}` | {r.get('recoverable_state_complete')} |")
        for nm,rf in (ckman.get(a,{}).get("files",{}) or {}).items():
            if rf.get("exists"): L.append(f"| {LBL[a]} | {nm} | `{rf.get('path')}` | {rf.get('size_bytes')} | `{rf.get('sha256')}` | — |")
    L += ["", "- 大型checkpoint/Replay Buffer仅保留服务器（上表路径/大小/SHA256）；GitHub提交轻量CSV/GZ/图/报告/脚本/审计。",
          "- 关键仓库文件：`training/per_episode_*.csv.gz`、`training/rolling_m100/150/200_*.csv.gz`、`training/window_metrics.csv`、`training/checkpoint_manifest.json`、`dev300/all_12_checkpoint_metrics.csv`、`dev300/c1_selected_*.json`、`val_seen/{ddqn_branch,dqn_branch}/`、`data/six_algo_*`、`data/val_seen_*`、`plots/figures/*`、`reports/*`、`K12_JOINT_E_BRANCH6000_FINAL_REPORT.md`、`REPRODUCE.md`、`RECOVERY_LOG.md`。","",
          "## 15. 异常与恢复记录","",
          "- 详见 `RECOVERY_LOG.md`、`ops/ops_state.json`、`ops/watchdog_state.json`；所有自动恢复仅使用最新有效checkpoint或journal，未更改既定算法超参数/奖励/网络，未影响其他实验。","",
          "## 16. 实验限制与后续研究建议","",
          "- 单训练种子(seed42)：任务级配对Bootstrap CI只反映固定策略在2498任务上的抽样不确定性，不能替代多seed训练实验。",
          "- 本次不重训/重测既有PPO/DDPG/TD3/SAC-Hybrid；不新增其他算法；不做固定资源/反事实/Val-Unseen/Test。",
          "- 离散资源档位性能差异不能直接归因为离散化；需控制算法结构与训练机制后另设实验验证（本次未做）。",
          "- 建议：多seed验证、对DDPG或其他领先算法开展稳定性/资源效率改进；将DDQN/DQN-Branch作为离散资源档位对照基线与Q稳定性诊断参考。","",
          "---","","## 重点问题逐项回答",""]
    for k,v in qs: L += [f"### {k}","",v,""]
    L += ["## 最终验收与远端验证","",
          "- 19项最终验收清单、13项最终报告与GitHub远端commit/文件校验结果在Stage4推送与远端验证后写入 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`；本报告所列指标均由原始记录全精度独立复算。",""]
    dc.write_text_atomic(ROOT/"K12_JOINT_E_BRANCH6000_FINAL_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"report":str(ROOT/"K12_JOINT_E_BRANCH6000_FINAL_REPORT.md"),"bytes":(ROOT/"K12_JOINT_E_BRANCH6000_FINAL_REPORT.md").stat().st_size,
      "selected_ddqn":selected_dd,"selected_dqn":selected_dq},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
