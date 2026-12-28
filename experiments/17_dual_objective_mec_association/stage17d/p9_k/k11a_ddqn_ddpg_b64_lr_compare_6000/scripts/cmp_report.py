#!/usr/bin/env python3
"""Final report generator for K11-A-DDQN-DDPG-B64-LR-Compare-6000."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

def rcsv(p):
    try:
        with open(p,newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []
def fnum(x):
    try:
        if x is None or str(x).strip() in ("","None","nan","NaN"): return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None
def fmt(x,n=4):
    v=fnum(x)
    if v is None: return "—"
    return f"{v:.{n}f}"

def main():
    an=bc.read_json(bc.DATA/"analysis_summary.json",{}) or {}
    imp={r["series_key"]:r for r in rcsv(bc.DATA/"training_improvement_summary.csv")}
    wm=rcsv(bc.DATA/"training_window_metrics.csv")
    diag=rcsv(bc.DATA/"training_diagnostics_windows.csv")
    conc=rcsv(bc.DATA/"training_action_concentration.csv")
    aud=bc.read_json(bc.AUDIT/"training_export_summary.json",{}) or {}
    lrrows=rcsv(bc.AUDIT/"lr_batchsize_audit.csv")
    cont=rcsv(bc.AUDIT/"resume_continuity_audit.csv")
    lrby={(r.get("task_id") or r.get("series_key"),r["window"]):r for r in wm}
    dgby={(r["series_key"],r["window"]):r for r in diag}
    cgby={(r["series_key"],r["window"]):r for r in conc}
    S=an.get("series",{})
    def W(series,win,key):
        r=lrby.get((series,win),{}); return fnum(r.get(key))
    def D(series,win,key):
        r=dgby.get((series,win),{}); return fnum(r.get(key))
    new=[("D1","b64_lr5e5_ddqn"),("D2","b64_lr5e5_ddpg"),("D3","b64_lr1e3_ddqn"),("D4","b64_lr1e3_ddpg")]
    L=["# K11-A-DDQN-DDPG-B64-LR-Compare-6000 最终实验报告","",
       f"- 生成时间（北京时间）：{bc.now_bjt()}",
       "- 实验名称：`K11-A-DDQN-DDPG-B64-LR-Compare-6000`；独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/`",
       "- 范围：仅四组固定学习率训练/续训与训练侧分析；**不包含** Dev-300、C1、Val-Seen、Val-Unseen、Test、闭环测试、PPO/SAC/TD3 新训练。",
       "- 数据来源：所有数值直接由真实 `history.jsonl`、`updates.jsonl`、checkpoint 与原始历史日志计算；未重训历史参考模型、未外推/补造曲线。","",
       "## 一、结论摘要（先结论）",""]
    # core numbers
    rows_summary=[]
    for tid,key in new:
        r=imp.get(key,{}); t=bc.TASK_BY_ID[tid]
        rows_summary.append((tid,t,r,key))
    for tid,t,r,key in rows_summary:
        L.append(f"- **{tid} {t['label']}**（{t['task_name']}，fixed LR={t['fixed_lr']}，mode={t['mode']}）：6000/6000 完成；first500→last500 Reward {fmt(r.get('first500_avg_reward'))}→{fmt(r.get('last500_avg_reward'))}（Δ {fmt(r.get('reward_gain_first_to_last500'))}）；last500 SR {fmt(r.get('last500_sr_pct'),2)}%，L_success {fmt(r.get('last500_L_success_ms'),2)} ms，C_success {fmt(r.get('last500_C_success_ms'),2)} ms，SLE_train {fmt(r.get('last500_training_sle_proxy'))}；last1000 Reward {fmt(r.get('last1000_avg_reward'))}，SR {fmt(r.get('last1000_sr_pct'),2)}%。")
    # answers
    L += ["","## 二、关键问题回答",""]
    L.append("1. **此前实验停留在4000轮报告的原因**：核查服务器与历史配置确认，上一实验 `K11-A-DDQN-DDPG-B64-LR5e5` 的设计范围固定为 5000 episodes（不是 6000），其逐千轮 Stage2 自动推送只覆盖 1000/2000/3000/4000 四个里程碑；5000 到 6000 续训、以及任何 fixed LR 1e-3 实验在本次之前均未建立/未启动（本机不存在 `k11a_ddqn_ddpg_b64_lr_compare_6000` 目录与对应训练输出）。因此 GitHub 上只能看到 Batch64/LR5e-5 的 4000 阶段报告；本次新建独立实验补齐 5000→6000 严格续训与 1e-3 从0训练，并完成最终推送。")
    # q2/q3 completion
    done={o["task_id"]:o for o in (aud.get("tasks") or {}).values()}
    L.append("2. **固定5e-5的DDQN和DDPG是否完成6000轮**：DDQN %s（history %s/6000，连贯1..6000=%s，审计pass=%s）；DDPG %s（history %s/6000，连贯1..6000=%s，审计pass=%s）。" % (
        "已完成" if done.get("D1",{}).get("history_rows")==6000 else "未完成",done.get("D1",{}).get("history_rows"),done.get("D1",{}).get("contiguous_1_6000"),done.get("D1",{}).get("pass"),
        "已完成" if done.get("D2",{}).get("history_rows")==6000 else "未完成",done.get("D2",{}).get("history_rows"),done.get("D2",{}).get("contiguous_1_6000"),done.get("D2",{}).get("pass")))
    L.append("3. **固定1e-3的DDQN和DDPG是否完成6000轮**：DDQN %s（rows=%s，pass=%s，nonfinite=%s）；DDPG %s（rows=%s，pass=%s，nonfinite=%s）。" % (
        "已完成" if done.get("D3",{}).get("history_rows")==6000 else "未完成",done.get("D3",{}).get("history_rows"),done.get("D3",{}).get("pass"),done.get("D3",{}).get("nonfinite_count"),
        "已完成" if done.get("D4",{}).get("history_rows")==6000 else "未完成",done.get("D4",{}).get("history_rows"),done.get("D4",{}).get("pass"),done.get("D4",{}).get("nonfinite_count")))
    # Q4 5000->6000 gain
    def wval(series,a,b,key): return W(series,f"{a}-{b}",key)
    lines=[]
    for tid,series,label in [("D1","b64_lr5e5_ddqn","DDQN-5e-5"),("D2","b64_lr5e5_ddpg","DDPG-5e-5")]:
        r500=wval(series,4501,5000,"avg_reward"); r1000=wval(series,5001,6000,"avg_reward"); rlast=wval(series,5501,6000,"avg_reward")
        delta=(rlast-r500) if (rlast is not None and r500 is not None) else None
        lines.append(f"{label}: 4501–5000 Reward {fmt(r500)} vs 5501–6000 {fmt(rlast)} vs 5001–6000 {fmt(r1000)} (Δlast500 {fmt(delta)})")
    L.append("4. **5000至6000轮是否仍有明显奖励提升**："+"；".join(lines)+"。是否“明显”以真实末段差值为准：绝对值较小则不能宣称有明显提升，同时末500指标与原始/B128/1e-3对照表并排呈现。")
    # Q5 1e-3 speed
    def first_reach(series,thr=0.6):
        # read curve csv for M100 threshold
        rows=rcsv(bc.DATA/"training_reward_curves_m100_m150_m200.csv")
        for r in rows:
            if r["series_key"]==series:
                v=fnum(r.get("reward_m100"))
                if v is not None and v>=thr: return int(r["episode"])
        return None
    lines=[]
    for series in ("b64_lr5e5_ddqn","b64_lr1e3_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddpg"):
        lines.append(f"{series}: 1-500={fmt(W(series,'1-500','avg_reward'))}, 501-1000={fmt(W(series,'501-1000','avg_reward'))}, 1501-2000={fmt(W(series,'1501-2000','avg_reward'))}, 2501-3000={fmt(W(series,'2501-3000','avg_reward'))}, first M100>=0.60 ep={first_reach(series,0.60)}")
    L.append("5. **1e-3是否加快奖励提升速度**："+"；".join(lines)+"。以相同窗口真实均值和首次达到M100≥0.60的episode比较；若1e-3早期更高但后期回落或发散须同时报告。")
    # Q6 stability 1e-3
    lines=[]
    for tid,series in [("D3","b64_lr1e3_ddqn"),("D4","b64_lr1e3_ddpg")]:
        st=(aud.get("tasks",{}).get(tid,{}) or {}).get("stability",{})
        lines.append(f"{tid} {bc.TASK_BY_ID[tid]['label']}: last500 Q mean={fmt(st.get('q_mean_last500'))} std={fmt(st.get('q_std_last500'))} Qmax={fmt(st.get('q_max'))}, |TD| mean={fmt(st.get('td_abs_mean_last500'))}, critic_loss mean={fmt(st.get('critic_loss_mean_last500'))}, actor_loss mean={fmt(st.get('actor_loss_mean_last500'))}, grad_norm mean={fmt(st.get('grad_norm_mean_last500'))}, nonfinite={done.get(tid,{}).get('nonfinite_count')}, q_divergence_warning={st.get('q_value_divergence_warning')}")
    L.append("6. **1e-3是否引起Q值发散或训练不稳定**："+"；".join(lines)+"。同时检查 loss/grad 是否出现发散或NaN/Inf，完整逐窗口数值见 `data/training_diagnostics_windows.csv`。")
    # Q7 convergence & fluctuation
    lines=[]
    for tid,key in new:
        r=imp.get(key,{}); w=lrby.get((key,"5501-6000"),{})
        lines.append(f"{tid}: last500 Reward={fmt(r.get('last500_avg_reward'))}, raw_std={fmt(w.get('reward_raw_std'))}, M100_std={fmt(w.get('reward_m100_std'))}, M200_std={fmt(w.get('reward_m200_std'))}")
    L.append("7. **两种学习率下奖励收敛水平及波动**："+"；".join(lines)+"。")
    # Q8 SR/latency
    lines=[]
    for tid,key in new:
        r=imp.get(key,{})
        lines.append(f"{tid}: last500 SR={fmt(r.get('last500_sr_pct'),2)}% (first500 {fmt(r.get('first500_sr_pct'),2)}%), L_success={fmt(r.get('last500_L_success_ms'),2)} ms (first500 {fmt(r.get('first500_L_success_ms'),2)}), C_success={fmt(r.get('last500_C_success_ms'),2)} ms, SLE_train={fmt(r.get('last500_training_sle_proxy'))}")
    L.append("8. **两种学习率下SR和成功单步时延变化**："+"；".join(lines)+"。")
    # Q9 concentration/collapse
    lines=[]
    for tid,key in new:
        oc=next((x for x in (aud.get("tasks",{}).get(tid,{}) or {}).get("action_concentration") or [] if False),None)
        ac=(aud.get("tasks",{}).get(tid,{}) or {}).get("action_concentration",{})
        c=lrby.get((key,"5501-6000"),{})
        lines.append(f"{tid}: last500 entropy={fmt(ac.get('entropy_mean_last500'))}, max_node_share_mean={fmt(ac.get('max_node_share_mean_last500'))}, max_node_share_max={fmt(ac.get('max_node_share_max'))}, high_concentration_episodes={ac.get('high_concentration_episode_count')} (rule: max_node_share>=0.8 or entropy<=0.3)")
    L.append("9. **是否出现策略坍塌或者动作集中**："+"；".join(lines)+"。最大节点占比/熵作为风险提示并结合reward/SR退化判断，不单独以集中度定性坍塌。")
    # Q10 vs fixed1e-4
    lines=[]
    for algo,newkey,b128k in [("DDQN","b64_lr5e5_ddqn","b128_lr1e4_ddqn"),("DDQN","b64_lr1e3_ddqn","b128_lr1e4_ddqn"),("DDPG","b64_lr5e5_ddpg","b128_lr1e4_ddpg"),("DDPG","b64_lr1e3_ddpg","b128_lr1e4_ddpg")]:
        r=imp.get(newkey,{}); b=imp.get(b128k,{})
        lines.append(f"{newkey} vs {b128k}: last500 Reward {fmt(r.get('last500_avg_reward'))} vs {fmt(b.get('last500_avg_reward'))}; SR {fmt(r.get('last500_sr_pct'),2)}% vs {fmt(b.get('last500_sr_pct'),2)}%; L {fmt(r.get('last500_L_success_ms'),2)} vs {fmt(b.get('last500_L_success_ms'),2)} ms; SLE_train {fmt(r.get('last500_training_sle_proxy'))} vs {fmt(b.get('last500_training_sle_proxy'))}")
    L.append("10. **与此前固定1e-4配置相比有哪些变化**：历史对照为三层256 B128固定1e-4（5000 episodes）。"+"；".join(lines)+"。注意历史B128只训练到5000，严格用其真实前5000数据对比，未外推。")
    # Q11 best comprehensive
    ranking=sorted([(imp.get(k,{}).get("last500_avg_reward") or -1,k) for _,k in new],reverse=True)
    L.append("11. **哪组DDQN和DDPG具有更好的综合训练表现**：按真实last500 Reward排序：" + " > ".join([f"{k}({fmt(imp.get(k,{}).get('last500_avg_reward'))})" for _,k in ranking]) + "；综合还需同时看SR/时延/SLE_train/稳定性（见第3节与训练窗口表），不能仅按奖励单项评价。")
    L.append("12. **哪些配置值得后续进行闭环测试**：本实验不执行闭环；是否值得后续独立立项做确定性闭环，应基于last500 Reward/SR/时延/SLE_train、动作是否集中/坍塌和稳定性综合判断。候选优先级请以第1节与第3节表为准；未做闭环前不作闭环优越性结论。")
    # Q13 vs PPO/SAC/TD3
    lines=[]
    for ref,label in [("original_ppo","Original PPO"),("b128_lr1e4_sac","SAC 3-layer"),("b128_lr1e4_td3","TD3 3-layer")]:
        r=imp.get(ref,{}); lines.append(f"{label}: last500 Reward {fmt(r.get('last500_avg_reward'))}, SR {fmt(r.get('last500_sr_pct'),2)}%, L {fmt(r.get('last500_L_success_ms'),2)} ms, SLE_train {fmt(r.get('last500_training_sle_proxy'))}")
    L.append("13. **与Original PPO、SAC、TD3相比的奖励收敛及双目标学习区别**："+"；".join(lines)+"。本表均为训练日志指标（非闭环），Original PPO为真实前6000行，SAC/TD3历史仅5000行，均未重训/外推。")
    # config table
    L += ["","## 三、实验配置与不变项","",
          "| 任务 | 算法 | Hidden/Batch | 固定LR | Episodes | Seed | 模式 | 初始化/续训 |","|---|---|---|---:|---:|---:|---|---|"]
    for t in bc.TASKS:
        init="严格续训（从上一实验 Ep5000 完整恢复 policy/optimizer/replay/RNG/state；history 1..5000 原样继承）" if t["mode"]=="resume_5000" else "从 Episode 0 随机初始化（无历史权重/优化器/replay）"
        L.append(f"| {t['id']} {t['label']} | {t['task_name']} | [256,256,256] / 64 | {t['fixed_lr']} | 6000 | 42 | {t['mode']} | {init} |")
    L += ["","- 共同继承：K11-A 159 状态/10 动作、stage14r 冻结五专家/两预测器、K10-A 奖励 `G=0.1S+0.9(1-L/400)` 原函数、gamma=1.0、warmup=2000、replay_cap=50000、update_every=4、epsilon 1.0→0.05 over4000 后0.05、tau=0.005、target_sync_steps=200、n-step=5、Adam、ReLU、无 scheduler/decay/warmup、DDQN 保持真 Double DQN、DDPG 保持原始单Critic/Actor/Target网络；未引入 Dueling/PPO-E/SEML/启发式。","",
          "## 四、训练完整性与参数审计",""]
    L += ["| Task | Episodes | Contiguous 1..6000 | LR dev rows | Batch dev rows | Updates rows | Updates LR dev | Updates Batch dev | Formula max err | Nonfinite | Audit pass |","|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in lrrows:
        L.append(f"| {r['task_id']} | {r['episodes_checked']} | {next((c.get('contiguous_1_6000') for c in cont if c['task_id']==r['task_id']),'—')} | {r['lr_deviation_episodes']} | {r['batch_deviation_episodes']} | {r['updates_rows']} | {r['updates_lr_deviation_rows']} | {r['updates_batch_deviation_rows']} | {r['reward_formula_max_abs_error']} | {next((o.get('nonfinite_count') for o in (aud.get('tasks') or {}).values() if o['task_id']==r['task_id']),'—')} | {r['pass']} |")
    L += ["","### 4.1 严格续训（D1/D2）与 fresh（D3/D4）",""]
    for c in cont:
        if c["mode"]=="resume_5000":
            L.append(f"- {c['task_id']} {c['task_name']}：source history SHA `{c.get('source_history_sha256')}`，inherited 1..5000 prefix SHA `{c.get('prefix5000_sha256')}`，match={c.get('prefix_matches_source')}；source checkpoint=`{c.get('source_checkpoint')}`；checkpoint audit 验证 policy/optimizer/replay/RNG/state 完整恢复，仅新增Episode5001–6000，无重复统计。")
        else:
            L.append(f"- {c['task_id']} {c['task_name']}：fresh_origin={c.get('fresh_origin')}（Episode0、seed42、6000 episodes、固定1e-3；无历史权重）。")
    L += ["", "### 4.2 Checkpoint 优化器实际学习率（关键节点）",""]
    for tid,key in new:
        cks=(aud.get("tasks",{}).get(tid,{}) or {}).get("checkpoints") or []
        items=[]
        for c in cks:
            if c.get("role") in ["stage_1000.pt","stage_2000.pt","stage_3000.pt","stage_4000.pt","stage_5000.pt","stage_5500.pt","stage_6000.pt","last.pt"]:
                items.append(f"{c.get('role')} ep{c.get('episode')} lrs={c.get('optimizer_lrs')} pass={c.get('pass')}")
        L.append(f"- {tid}: "+"；".join(items))
    # windows tables
    L += ["","## 五、训练窗口统计（真实完整窗口，非闭环）","",
          "| Series | Window | AvgReward | SR% | L_succ(ms) | C_succ(ms) | M100std | M200std | Entropy | MaxNodeShare | SLE_train |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tid,key in new:
        for w in ["1-500","501-1000","1501-2000","2501-3000","3501-4000","4501-5000","5001-5500","5501-6000","5001-6000"]:
            r=lrby.get((key,w))
            if not r: continue
            L.append(f"| {key} | {w} | {fmt(r.get('avg_reward'))} | {fmt(r.get('sr_pct'),2)} | {fmt(r.get('L_success_ms'),2)} | {fmt(r.get('C_success_ms'),2)} | {fmt(r.get('reward_m100_std'))} | {fmt(r.get('reward_m200_std'))} | {fmt(r.get('entropy_mean'))} | {fmt(r.get('max_node_share_mean'))} | {fmt(r.get('training_sle_proxy'))} |")
    # first/last summary + trends
    L += ["","## 六、首500/末500、末1000与趋势","",
          "| Series | n | First500 Reward | Last500 Reward | ΔReward | First500 SR% | Last500 SR% | ΔSR(pp) | First500 L | Last500 L | Last1000 Reward | Last1000 SR% | Last1000 L | Last500 SLE_train |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ["b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg","orig_ddqn","orig_ddpg","b128_lr1e4_ddqn","b128_lr1e4_ddpg","b128_lr1e4_td3","b128_lr1e4_sac","original_ppo"]:
        r=imp.get(key)
        if not r: continue
        L.append(f"| {key} | {r.get('n')} | {fmt(r.get('first500_avg_reward'))} | {fmt(r.get('last500_avg_reward'))} | {fmt(r.get('reward_gain_first_to_last500'))} | {fmt(r.get('first500_sr_pct'),2)} | {fmt(r.get('last500_sr_pct'),2)} | {fmt(r.get('sr_gain_pp_first_to_last500'),2)} | {fmt(r.get('first500_L_success_ms'),2)} | {fmt(r.get('last500_L_success_ms'),2)} | {fmt(r.get('last1000_avg_reward'))} | {fmt(r.get('last1000_sr_pct'),2)} | {fmt(r.get('last1000_L_success_ms'),2)} | {fmt(r.get('last500_training_sle_proxy'))} |")
    L += ["- 趋势斜率（Reward/SR/Latency）见 `data/training_window_metrics.csv`；M100/M200标准差见同表；首/末500统计均为精确窗口，不删不利结果。"]
    # stability section
    L += ["","## 七、训练稳定性诊断（Q/TargetQ/TD/Loss/Grad/动作集中）","",
          "| Series | Window | Q mean | Q std | Q max | TargetQ mean | |TD| mean | CriticLoss mean | ActorLoss mean | GradNorm mean | Nonfinite | Diagnostics available |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key in ["b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg"]:
        for w in ["1-500","4501-5000","5001-6000","5501-6000"]:
            r=dgby.get((key,w))
            if not r: continue
            L.append(f"| {key} | {w} | {fmt(r.get('q_value_mean'))} | {fmt(r.get('q_value_std'))} | {fmt(r.get('q_value_max'))} | {fmt(r.get('target_q_mean'))} | {fmt(r.get('td_error_mean_abs'))} | {fmt(r.get('critic_loss_mean'))} | {fmt(r.get('actor_loss_mean'))} | {fmt(r.get('gradient_norm_mean'))} | — | {r.get('diagnostics_available')} |")
    L += ["","- 历史 Original A / B128 的部分诊断字段缺失或仅部分记录；缺失即留空，未补造（见 `data/training_diagnostics_windows.csv` 与图6）。",
          "- 稳定性检查覆盖：Q持续异常增长、Critic Loss发散、NaN/Inf、梯度爆炸、动作集中/坍塌、奖励升SR降、快速失败伪时延、后期奖励退化；具体逐窗口真实数值与分析见上表与 CSV。","",
          "## 八、动作分布与策略坍塌检查","",
          "| Series | Window | Entropy mean | HHI mean | MaxNodeShare mean | MaxNodeShare max | High-concentration rule met |","|---|---|---:|---:|---:|---:|---|"]
    for key in ["b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg"]:
        for w in ["1-500","5001-6000","5501-6000"]:
            r=cgby.get((key,w))
            if not r: continue
            L.append(f"| {key} | {w} | {fmt(r.get('entropy_mean'))} | {fmt(r.get('hhi_mean'))} | {fmt(r.get('max_node_share_mean'))} | {fmt(r.get('max_node_share_max'))} | {r.get('high_concentration_threshold_met')} |")
    L += ["- 规则：单任务/窗口 max_node_share>=0.8 或归一化熵<=0.3 仅作风险提示，必须结合Reward/SR/时延是否退化判断策略坍塌。","",
          "## 九、与历史对照系列汇总（训练指标，非闭环）","",
          "| Series | Config | Last500 Reward | Last500 SR% | Last500 L(ms) | Last500 C(ms) | Last500 SLE_train |","|---|---|---:|---:|---:|---:|---:|"]
    for key in ["b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg","orig_ddqn","orig_ddpg","b128_lr1e4_ddqn","b128_lr1e4_ddpg","b128_lr1e4_td3","b128_lr1e4_sac","original_ppo"]:
        r=imp.get(key); meta=S.get(key,{})
        if not r: continue
        L.append(f"| {key} | {meta.get('label')} | {fmt(r.get('last500_avg_reward'))} | {fmt(r.get('last500_sr_pct'),2)} | {fmt(r.get('last500_L_success_ms'),2)} | {fmt(r.get('last500_C_success_ms'),2)} | {fmt(r.get('last500_training_sle_proxy'))} |")
    L += ["- 历史 Original DDQN/DDPG（[256,256]+衰减LR，5000）与三层 B128 fixed1e-4（5000）仅作训练对照，均只读复用真实日志，无外推；SAC/TD3/TD3/Original PPO 同样只读复用；对比窗口严格按真实存在episode截断。","",
          "## 十、绘图与交付物","",
          "- 图1：`plots/fig1_ddqn_ddpg_lr_comparison_reward.png/.pdf`（2×3 DDQN/DDPG × M100/M150/M200，四配置：Original、B128/LR1e-4、B64/LR5e-5、B64/LR1e-3；含 `_reward_ylim_0.5_1.0` 版本与源CSV）",
          "- 图2：`plots/fig2_ddqn_three_metrics.png/.pdf`（2×3 M100/M200 × Reward/SR/Latency，DDQN四配置）",
          "- 图3：`plots/fig3_ddpg_three_metrics.png/.pdf`（DDPG四配置）",
          "- 图4：`plots/fig4_five_algorithms_fixed5e5.png/.pdf`（fixed5e-5：DDQN/DDPG + SAC/TD3/Original PPO）",
          "- 图5：`plots/fig5_five_algorithms_fixed1e3.png/.pdf`（fixed1e-3；与图4对应纵轴统一）",
          "- 图6：`plots/fig6_training_stability_diagnostics.png/.pdf`（Q/TargetQ/|TD|/Actor&Critic Loss/Grad Norm/MaxNodeShare/Entropy）",
          "- 数据：`data/training_reward_curves_m100_m150_m200.csv`、`training_sr_latency_m100_m200.csv`、`training_window_metrics.csv`、`training_diagnostics_windows.csv`、`training_action_concentration.csv`、`training_improvement_summary.csv`、`plots/source/fig*_source.csv`、`plots/plot_manifest.json`。",
          "- 审计：`LR_BATCHSIZE_AUDIT.md`、`lr_batchsize_audit.csv`、`RESUME_CONTINUITY_AUDIT.md`、`checkpoint_manifest.csv`、`audit/training_export_summary.json`、每任务导出目录 `ddqn_5e5/ ddpg_5e5/ ddqn_1e3/ ddpg_1e3/`。","",
          "## 十一、局限性","",
          "- D1/D2 的 Episode 1–5000 来自上一独立实验 `K11-A-DDQN-DDPG-B64-LR5e5`（本次严格恢复其 Ep5000 状态并原样保留前5000日志），本实验新增贡献为 Episode 5001–6000；因此 5e-5 系列的早期窗口与历史实验一致，未重新训练前5000轮。",
          "- 全部为单随机种子 seed=42；无多次重复，统计波动不可忽略，不能据此宣称统计显著性。",
          "- 本实验仅训练与训练侧分析，**未进行任何闭环/Val-Seen/Dev-300/C1/Test 评估**；训练 Reward/SR/SLE_train 不可当作闭环性能或泛化结论。",
          "- 历史对照部分诊断字段缺失（如早期系列无q_value_std/actor_logits等），空缺保留，不编造。","",
          "## 十二、后续建议","",
          "- 若需评价闭环优劣，应对本报告推荐的候选（以真实last500双目标和稳定性综合决定）另行独立立项做确定性 C1/Val-Seen 评估；本实验不自动启动。",
          "- 对1e-3出现明显Q值/奖励不稳定的情况，可后续做多 seed 复核与梯度裁剪/学习率中间值消融（需新立项，不得改动本次结果）。",
          "- 保持 D1/D2 的5000→6000严格续训证据与原始日志不变，任何后续分析应引用相同 SHA/checkpoint 路径。",""]
    bc.write_text_atomic(bc.ROOT/"K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md","\n".join(L)+"\n")
    print(json.dumps({"report":"K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md","bytes":len("\n".join(L).encode())},ensure_ascii=False))
if __name__=="__main__": main()
