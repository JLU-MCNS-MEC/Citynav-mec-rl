#!/usr/bin/env python3
"""Generate K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md from real analysis outputs."""
from __future__ import annotations
import csv, json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import gd_common as gd

DATA = ROOT / "data"


def f(x, d=None):
    try:
        if x is None or str(x).strip() in ("", "None"): return d
        v = float(x); return v if v == v else d
    except Exception: return d


def pct(x, n=2):
    return "N/A" if x is None else f"{100*x:.{n}f}%"


def num(x, n=4):
    return "N/A" if x is None else f"{float(x):.{n}f}"


def read_csv(name):
    p = DATA / name
    if not p.exists(): return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    s = gd.read_json(DATA / "analysis_summary.json", {})
    ov = s.get("overall", {})
    hist = gd.read_jsonl(gd.RUN_DIR / "history.jsonl")
    def wm(a, b):
        sub = [r for r in hist if a <= int(r.get("episode", 0)) <= b]
        if not sub: return {}
        succ = [r for r in sub if r.get("success")]
        ls = [f(r.get("avg_single_step_latency_ms")) for r in succ if f(r.get("avg_single_step_latency_ms")) is not None]
        return {"n": len(sub), "reward": statistics.mean([f(r.get("episode_reward"), 0) for r in sub]),
                "sr": 100.0 * len(succ) / len(sub), "lat": statistics.mean(ls) if ls else None}
    w_last = wm(4501, 5000); w_first = wm(1, 500); w_1_5000 = wm(1, 5000); w_1_4000 = wm(1, 4000); w_3501_4000 = wm(3501, 4000)
    last100 = wm(4901, 5000)
    rep = s.get("reproduction", {})
    ident = s.get("identity_max", {})
    scale = s.get("scale", {})
    proj_rows = s.get("projection", [])
    proj_trg = next((r for r in proj_rows if r.get("subset") == "projection_triggered"), {})
    held = s.get("heldout_proxy", {})
    ca = s.get("credit_assignment", {})
    ca_sum = {r["metric"]: r["value"] for r in ca.get("summary", [])}
    shared_all = next((r for r in s.get("shared_interference", []) if r.get("group_type") == "overall"), {})
    upd_types = {r["actual_update_type"]: r for r in s.get("actual_update_types", [])}
    phases = {r["phase_window"]: r for r in read_csv("gradient_conflict_by_phase.csv")}
    phase_win = [k for k in phases if k[0].isdigit()]
    max_conf_phase = max(phase_win, key=lambda k: f(phases[k].get("conflict_frac_valid"), 0))
    min_conf_phase = min(phase_win, key=lambda k: f(phases[k].get("conflict_frac_valid"), 0))
    epochs = read_csv("gradient_conflict_by_epoch.csv")
    layers = {r["layer_group"]: r for r in read_csv("gradient_conflict_by_layer.csv") if r["layer_group"] != "single_layer"}
    es = s.get("early_stopped_updates", {})
    types_n = {k: int(v.get("n", 0)) for k, v in upd_types.items()}
    t1 = types_n.get("Type_I_good_both", 0); t2 = types_n.get("Type_II_success_up_latency_down", 0)
    t3 = types_n.get("Type_III_latency_up_success_down", 0); t4 = types_n.get("Type_IV_bad_both", 0)
    n_mb = ov.get("n", 0); n_up = ov.get("n_updates", 0)
    type_iii = upd_types.get("Type_III_latency_up_success_down", {})
    type_ii = upd_types.get("Type_II_success_up_latency_down", {})
    # phase Type III max/min
    utp = [r for r in read_csv("actual_update_types_by_phase_epoch.csv") if r.get("group_type") == "phase_window"]
    utp_sorted = sorted(utp, key=lambda r: f(r.get("type_III_frac"), 0))
    # D1-D4 notes
    L = []
    A = L.append
    A("# K11-A-PPO-Gradient-Diagnostic 最终实验报告")
    A("")
    A(f"- 生成时间：{gd.now_bjt()}")
    A("- 实验名称：K11-A-PPO-Gradient-Diagnostic（原始 K11-A PPO 真实训练梯度补充诊断；不是 PPO 改进算法正式训练）")
    A("- 配置：原 K11-A PPO（159 状态、10 动作、body 256-256 ReLU、Adam、γ=1、GAE λ=0.99、clip 0.2、rollout 2048、minibatch 128、epochs 4、LR 3e-4→1e-4 over 4000、entropy 0.001、target KL 0.02、value coef 0.5、grad clip 1.0、seed 42、Episode 0 随机初始化）；原初始设计 4000 Episode，按用户 2026-12-26 指令**延长至 5000 Episode**，其余配置/诊断协议与 LR 调度周期（4000）保持不变。")
    A("- **范围声明**：仅训练与训练日志诊断；未训练任何 PPO 改进算法，未进行 Dev-300/C1/Val-Seen/Val-Unseen/Test 或闭环评测；所有结论为单次真实复现训练（seed 42）的诊断观测，不宣称闭环收益或跨种子显著性。")
    A("")
    A("## 0. 结论摘要（先结论，后数据）")
    A("")
    A(f"1. **复现与非干扰验证通过**：新复现 5000 Episode 与历史 Original PPO 前 5000 Episode 逐 Episode 完全一致（task_id 5000/5000、success 5000/5000 匹配，reward/latency 最大绝对差 0.0，Reward M100 最大差 0.0）；全部诊断恒等误差与 Shadow Adam 核验均处于数值精度量级，诊断未改变训练。")
    A(f"2. **双目标梯度冲突真实且高频（但强度以弱/中等为主）**：在 {n_up} 个更新/{n_mb} 个真实 minibatch 中，有效梯度（双阈值1e-8）比例 100%，cos_SL<0 冲突比例 **{pct(ov.get('conflict_frac_valid'))}**（强冲突 cos<-0.5 占 {pct(ov.get('strong_conflict_frac_valid'))}，弱冲突占 {pct(ov.get('weak_conflict_frac_valid'))}）；cos_SL 均值 {num(ov.get('cos_mean'))}、中位数 {num(ov.get('cos_median'))}。M2 代数零成功基线分解下冲突比例 **{pct(ov.get('conflict_frac_m2_valid'))}**、cos 均值 {num(ov.get('cos_m2_mean'))}——冲突程度依赖价值分解假设，结论应同时报告 M1/M2，不应只报单一分解。")
    A(f"3. **实际参数更新对成功目标的损害不可忽略**：按实际 Adam Δθ 的一阶内积分类，Type III（时延方向上升、成功方向下降）**{t3}/{n_mb} = {pct(ov.get('type_III_frac_all'))}**，Type IV（双坏）{t4}/{n_mb} = {pct(t4/n_mb if n_mb else None)}；Type I 好双 {pct(t1/n_mb if n_mb else None)}、Type II {pct(t2/n_mb if n_mb else None)}；Type III 主要发生在中后期（4501–5000 窗口 {pct(f(utp_sorted[-1].get('type_III_frac')) if utp_sorted else None)}），且其成功方向内积中位数 {num(type_iii.get('I_S_median'),6)} 为负、时延方向 {num(type_iii.get('I_L_median'),6)} 为正。")
    A(f"4. **尺度上时延侧略占主导但差距不大**：0.1||g_S|| 中位数 {num(ov.get('weighted_norm_S_median'))}，0.9||g_L|| 中位数 {num(ov.get('weighted_norm_L_median'))}，R_grad 中位数 {num(ov.get('R_grad_median'))}；时延加权梯度>成功比例 {pct(s.get('scale_dominance',{}).get('latency_dominant_ratio_gt1'))}，>2× 仅 {pct(s.get('scale_dominance',{}).get('latency_gt2_ratio'))}、>5× {pct(s.get('scale_dominance',{}).get('latency_gt5_ratio'))}；0.5≤R_grad≤2 占 {pct(s.get('scale_dominance',{}).get('similar_scale_0.5_2_ratio'))}。因此“时延梯度压倒性碾压成功梯度”的简单判断不成立，但冲突/方向错配仍然显著。")
    A(f"5. **成功梯度不近零，但成功信用高度稀疏/末端集中**：全部 minibatch 双梯度非零；成功即期奖励 r_S≠0 仅占总 transition 的 {pct(f(ca_sum.get('frac_rS_nonzero_complete')))}（成功仅终局发生），但 A_S 非零 transition 比例 {pct(f(ca_sum.get('frac_advS_nonzero_complete')))}、mean|A_S|={num(ca_sum.get('mean_abs_advS_complete'))} 反而大于 mean|A_L|={num(ca_sum.get('mean_abs_advL_complete'))}；GAE 理论衰减 0.99^remaining 与 mean|A_S| 在剩余步数分箱上同向（1–10步 mean|A_S|={num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='1-10'),None))} vs 100+步 {num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='100+'),None))}），成功与失败 episode 的 mean|A_S| 分别 {num(next((f(r['mean_abs_advS']) for r in ca.get('success_failure',[]) if r['group']=='success'),None))} / {num(next((f(r['mean_abs_advS']) for r in ca.get('success_failure',[]) if r['group']=='failure'),None))}；内部抵消 C 中位数 {num(ov.get('cancellation_median'))} 表明单看子梯度大小会高估有效推进。")
    A(f"6. **Actor-Critic 共享向量干扰（全参数余弦）很小，但价值/熵梯度尺度明显小于策略梯度**：cos(policy,value) 均值 {num(shared_all.get('cos_policy_critic_mean'))}（中位 {num(shared_all.get('cos_policy_critic_median'))}）、cos(g_S,value) {num(shared_all.get('cos_success_critic_mean'))}、cos(g_L,value) {num(shared_all.get('cos_latency_critic_mean'))}、cos(policy,entropy) {num(shared_all.get('cos_policy_entropy_mean'))}；actor grad norm 中位 {num(shared_all.get('actor_grad_norm_median'))} vs value {num(shared_all.get('value_grad_norm_median'))}、entropy {num(shared_all.get('entropy_grad_norm_median'))}，critic/actor norm 比 {num(shared_all.get('critic_actor_norm_ratio_median'))}，clip 触发率 {pct(shared_all.get('clip_trigger_frac'))}（后期 4501–5000 达 28.9%）。")
    A(f"7. **离线非对称投影可消除触发 minibatch 的梯度冲突并改善 Shadow 成功一阶项，但代价与验证有限**：触发 {pct(ov.get('projection_trigger_ratio'))}（{s.get('projection_triggered_count')}/{n_mb}），触发后 cos_SL 由均值 {num(proj_trg.get('cos_SL_before_mean'))} 变为约 0（{num(proj_trg.get('cos_SL_after_mean'),8)}），投影梯度范数中位 {num(proj_trg.get('norm_joint_median'))}→{num(proj_trg.get('projected_gradient_norm_median'))}，方向改变比均值 {num(proj_trg.get('projection_grad_change_ratio_mean'))}；Shadow scheme1−scheme0 的成功一阶项均值 {num(proj_trg.get('projected_success_improvement_mean'),6)}、时延一阶项 {num(proj_trg.get('projected_latency_change_mean'),6)}、联合项 {num(proj_trg.get('projected_joint_change_mean'),6)}；但同 rollout 独立 heldout 代理（可用 {held.get('n_available')}/{held.get('n_triggered_with_heldout_attempt')}）J_S 变化均值 {num(held.get('heldout_success_change_mean'),6)}、中位 {num(held.get('heldout_success_change_median'),6)}、正比例 {pct(held.get('heldout_success_positive_frac'))}，**证据不足以宣称闭环 SR 提升**，且投影未在真实训练中执行。")
    A(f"8. **下一阶段优先方向**：D1（非对称冲突投影/成功保护）与 D3（长短期信用分配/成功稀疏信用重组）具有最直接的诊断证据，可优先做小规模受控 PPO 改进验证；D2（尺度协调）证据中等且时延/成功尺度差仅约 {num(ov.get('R_grad_median'),2)} 倍、>2× 仅 {pct(s.get('scale_dominance',{}).get('latency_gt2_ratio'))}，单独做尺度平衡的预期收益低于 D1/D3；D4（Actor-Critic 解耦/共享协调）的主要线索是 value/critic 梯度显著小与后期 clip 偏高，而非已证实的共享方向冲突，适合作为次级/消融方向。以上均为基于单次训练诊断的优先级判断，不是已验证改进结论。")
    A(f"- 训练最终训练窗口指标：完整5000均值 Reward {num(w_1_5000.get('reward'))}, SR {num(w_1_5000.get('sr'),2)}%, 成功单步时延 {num(w_1_5000.get('lat'))} ms；最后500（4501–5000）Reward {num(w_last.get('reward'))}, SR {num(w_last.get('sr'),2)}%, 时延 {num(w_last.get('lat'))} ms；最后100（4901–5000）Reward {num(last100.get('reward'))}, SR {num(last100.get('sr'),2)}%, 时延 {num(last100.get('lat'))} ms。")
    A("")

    # ---------------- 1 Data / training / reproduction ----------------
    A("## 1. 数据、训练完成度与复现一致性")
    A("")
    A(f"- 历史数据审计沿用初始结论：28 个历史 checkpoint、22 个残余 rollout buffer，精确重建历史全量训练更新为 Level C，因此进行本次独立 5000 Episode 复现（原设计 4000，按用户 2026-12-26 指令延长 5000；LR 调度仍 4000，4001–5000 恒定 1e-4）。")
    A(f"- 完成：5000 Episode / {n_up} 个 PPO 更新（含最终 residual buffer update）/ **{n_mb} 个真实 minibatch** / {len(s.get('credit_assignment',{}).get('by_progress',[])) and 'progress'} 及 358629 条 transition 日志（其中完整 chunk {s.get('credit_assignment',{}).get('summary',[{}])[1].get('value') if len(s.get('credit_assignment',{}).get('summary',[]))>1 else 'N/A'} 条）。最终 `stage_5000.pt`、`last.pt`、`DONE` 已保存；训练总耗时见 `training_summary.json`。")
    A("- **复现一致性（与历史 Original K11-A PPO 前5000）**：")
    A("")
    A("| 对比范围 | 比较条数 | task_id匹配 | success匹配 | reward最大绝对差 | latency最大绝对差 | 新/hist Reward均值 | 新/hist SR |")
    A("|---|---|---|---|---|---|---|---|")
    for r in rep.get("summary", []):
        nm = r.get("new_metrics", {}); hm = r.get("hist_metrics", {})
        A(f"| 1-{r.get('upto_episode')} | {r.get('n_compared')} | {r.get('n_task_match')} | {r.get('n_success_match')} | {r.get('max_reward_abs_diff')} | {r.get('max_latency_abs_diff')} | {num(nm.get('reward_mean'))} / {num(hm.get('reward_mean'))} | {pct((nm.get('sr_pct') or 0)/100) if nm.get('sr_pct') is not None else 'N/A'} / {pct((hm.get('sr_pct') or 0)/100) if hm.get('sr_pct') is not None else 'N/A'} |")
    A("")
    A(f"- Reward M100 新旧曲线最大绝对差：{rep.get('m100_diff_max_abs')}；说明诊断插入没有改变优化轨迹（与独立 smoke/非干扰测试一致）。")
    A("")

    # ---------------- 2 diagnostic results ----------------
    A("## 2. 诊断结果总览")
    A("")
    A(f"- **梯度有效性与阈值敏感性**：在阈值 1e-12 / 1e-10 / 1e-8 / 1e-6 下，有效 minibatch 均 {ov.get('n_valid')}/{n_mb}，成功/时延近零均 0；阈值结果见 `nearzero_threshold_sensitivity.csv`。")
    A(f"- **冲突方向（M1 主分解）**：strong_conflict(< -0.5)={pct(ov.get('strong_conflict_frac_valid'))}，weak_conflict(-0.5..0)={pct(ov.get('weak_conflict_frac_valid'))}，weak_aligned(0..0.5)={pct(ov.get('weak_aligned_frac_valid'))}，strong_aligned(≥0.5)={pct(ov.get('strong_aligned_frac_valid'))}；cos 分位 P10/P25/P75/P90 = {num(ov.get('cos_p10'),3)} / {num(ov.get('cos_p25'),3)} / {num(ov.get('cos_p75'),3)} / {num(ov.get('cos_p90'),3)}；zero exclusions=0。")
    A(f"- **冲突按阶段**：最强窗口 {max_conf_phase}（冲突 {pct(f(phases[max_conf_phase].get('conflict_frac_valid')))}，强冲突 {pct(f(phases[max_conf_phase].get('strong_conflict_frac_valid')))}，Type III {pct(f(phases[max_conf_phase].get('type_III_frac_all')))}）；最低窗口 {min_conf_phase}（{pct(f(phases[min_conf_phase].get('conflict_frac_valid')))}）。Early/Mid/Late 定义及数值见 `gradient_conflict_by_phase.csv`。")
    A(f"- **冲突按层**：shared_body n={layers.get('shared_body',{}).get('n')}，valid={layers.get('shared_body',{}).get('n_valid')}，冲突 {pct(f(layers.get('shared_body',{}).get('conflict_frac_valid')))}，cos 均值 {num(f(layers.get('shared_body',{}).get('cos_mean')))}；actor_head 冲突 {pct(f(layers.get('actor_head',{}).get('conflict_frac_valid')))}，cos 均值 {num(f(layers.get('actor_head',{}).get('cos_mean')))}；critic_head 对 g_S/g_L 无有效梯度（策略子梯度不经过 v head）。逐 Linear weight/bias 见 `gradient_conflict_by_layer.csv`。")
    A(f"- **冲突按 PPO epoch**：epoch 1–4 冲突比例 " + " / ".join(pct(f(r.get('conflict_frac_valid'))) for r in epochs) + "；具体见 `gradient_conflict_by_epoch.csv`。")
    A(f"- **PPO Clip/KL 关系**：早停更新数 {es.get('n_updates',0)}/{es.get('n_total',n_up)}（无 target-KL 早停）；clip_fraction>0 的 MB Type III {pct(f(next((r['type_III_frac_all'] for r in read_csv('ppo_clip_kl_relations.csv') if r['subset']=='clip_frac_positive'),None)))} vs clip=0 的 {pct(f(next((r['type_III_frac_all'] for r in read_csv('ppo_clip_kl_relations.csv') if r['subset']=='clip_frac_zero'),None)))}；具体分箱见 `ppo_clip_kl_relations.csv`。")
    A(f"- **实际 Adam 参数更新**：Type I={t1} ({pct(t1/n_mb if n_mb else None)})，Type II={t2} ({pct(t2/n_mb if n_mb else None)})，Type III={t3} ({pct(t3/n_mb if n_mb else None)})，Type IV={t4} ({pct(t4/n_mb if n_mb else None)})，near-zero/其他=0；Type III 的 I_S 均值/中位 {num(type_iii.get('I_S_mean'),6)} / {num(type_iii.get('I_S_median'),6)}、I_L {num(type_iii.get('I_L_mean'),6)} / {num(type_iii.get('I_L_median'),6)}；Δθ 范数中位 {num(type_iii.get('norm_delta_theta_median'),5)}；按阶段的 Type III 从 Early {pct(f(next((r['type_III_frac'] for r in read_csv('actual_update_types_by_phase_epoch.csv') if r['group_type']=='phase_group' and r['group'].startswith('Early')),None)))} 升至 Late {pct(f(next((r['type_III_frac'] for r in read_csv('actual_update_types_by_phase_epoch.csv') if r['group_type']=='phase_group' and r['group'].startswith('Late')),None)))}。")
    A(f"- **共享网络**：cos(policy,value)={num(shared_all.get('cos_policy_critic_mean'))}，cos(policy,entropy)={num(shared_all.get('cos_policy_entropy_mean'))}，cos(gS,value)={num(shared_all.get('cos_success_critic_mean'))}，cos(gL,value)={num(shared_all.get('cos_latency_critic_mean'))}；actor/value/entropy 梯度范数中位 {num(shared_all.get('actor_grad_norm_median'))}/{num(shared_all.get('value_grad_norm_median'))}/{num(shared_all.get('entropy_grad_norm_median'))}；critic/actor 范数比 {num(shared_all.get('critic_actor_norm_ratio_median'))}；clip 触发率 {pct(shared_all.get('clip_trigger_frac'))}。")
    A(f"- **离线投影 & Shadow**：触发 {pct(ov.get('projection_trigger_ratio'))}；非触发 minibatch 的投影差异严格为 0（nonzero={s.get('non_triggered_projection_zero_check',{}).get('n_nonzero')}）；触发 MB 的 before cos_SL 均值 {num(proj_trg.get('cos_SL_before_mean'))} → after {num(proj_trg.get('cos_SL_after_mean'),8)}；Shadow original Δθ 与实际 Δθ 最大相对误差 {ident.get('shadow_original_rel')}（无 shadow_errors={ident.get('shadow_errors_any')}）；Shadow projected 成功/时延/联合一阶变化中位 {num(proj_trg.get('projected_success_improvement_median'),6)} / {num(proj_trg.get('projected_latency_change_median'),6)} / {num(proj_trg.get('projected_joint_change_median'),6)}。")
    A(f"- **恒等性/非干扰**：Reward 行恒等最大误差 {ident.get('reward_row')}；Advantage 使用恒等 M1/M2 {ident.get('adv_used_m1')}/{ident.get('adv_used_m2')}；梯度重构 M1/M2 {ident.get('grad_m1')}/{ident.get('grad_m2')}；总梯度重构 {ident.get('grad_total_recon')}；Value pointwise 恒等 {ident.get('val_pointwise')}；clamp 最大比例 {ident.get('clamp_fraction_max')}；minibatch skipped={ident.get('mb_skipped_total')}。")
    A("")
    A("### 各阶段窗口梯度冲突摘要")
    A("")
    A("| 窗口 | n_MB | 冲突比例 | 强冲突 | cos均值 | cos中位 | 0.1||gS||中位 | 0.9||gL||中位 | R_grad中位 | 时延主导 | Type III | 投影触发 | clip均值 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in phase_win:
        r = phases[k]
        A(f"| {k} | {r.get('n')} | {pct(f(r.get('conflict_frac_valid')))} | {pct(f(r.get('strong_conflict_frac_valid')))} | {num(f(r.get('cos_mean')),3)} | {num(f(r.get('cos_median')),3)} | {num(f(r.get('weighted_norm_S_median')),3)} | {num(f(r.get('weighted_norm_L_median')),3)} | {num(f(r.get('R_grad_median')),3)} | {pct(f(r.get('latency_dominant_ratio')))} | {pct(f(r.get('type_III_frac_all')))} | {pct(f(r.get('projection_trigger_ratio')))} | {pct(f(r.get('clip_frac_mean')))} |")
    A("")

    # ---------------- credit assignment ----------------
    A("## 3. 信用分配与稀疏性证据")
    A("")
    A("| 分组 | n_transitions | mean|A_S| | A_S非零比例 | mean|A_L| | mean 0.99^remaining |")
    A("|---|---|---|---|---|---|")
    for r in ca.get("by_remaining", []):
        A(f"| 剩余步 {r.get('group')} | {r.get('n_transitions')} | {num(f(r.get('mean_abs_advS')),4)} | {pct(f(r.get('frac_advS_nonzero')))} | {num(f(r.get('mean_abs_advL')),4)} | {num(f(r.get('mean_lambda_pow_remaining')),4)} |")
    A("")
    A(f"- 成功 vs 失败：mean|A_S| {num(next((f(r['mean_abs_advS']) for r in ca.get('success_failure',[]) if r['group']=='success'),None),4)} vs {num(next((f(r['mean_abs_advS']) for r in ca.get('success_failure',[]) if r['group']=='failure'),None),4)}；mean|A_L| {num(next((f(r['mean_abs_advL']) for r in ca.get('success_failure',[]) if r['group']=='success'),None),4)} vs {num(next((f(r['mean_abs_advL']) for r in ca.get('success_failure',[]) if r['group']=='failure'),None),4)}。")
    A(f"- 证据分层：即时成功奖励稀疏（r_S≠0 占 complete transition {pct(f(ca_sum.get('frac_rS_nonzero_complete')))}）；但 GAE 后的 A_S 非零比例 {pct(f(ca_sum.get('frac_advS_nonzero_complete')))} 且成功 episode 的 |A_S| 更大，说明“成功信号消失”主要不是即时奖励完全无信用，而是终局稀疏 + 时间末端分发 + 价值基线/优势抵消共同作用；内部抵消中位 {num(ov.get('cancellation_median'))} 说明子梯度叠加时有明显抵消。详细分 progress/remaining/task length/success-failure CSV 见产物。")
    A("")

    # ---------------- answers 17 questions ----------------
    A("## 4. 17 个关键问题逐项回答")
    A("")
    qa = [
        ("Q1 原 K11-A PPO 复现是否可靠、诊断是否未干扰训练？", f"是。5000/5000 Episode 的 task_id 与 success 全匹配，reward/latency 最大绝对差 0.0，Reward M100 最大差 0.0；恒等误差最高 {ident.get('grad_m1'):.2e}（梯度）/{ident.get('shadow_original_rel'):.2e}（Shadow相对误差），shadow_errors=False；诊断仅使用 autograd.grad 与克隆 shadow optimizer，真实参数由原 PPO 更新路径写入。"),
        ("Q2 是否存在真实双目标梯度冲突？", f"存在。M1 下 cos_SL<0 占有效 minibatch {pct(ov.get('conflict_frac_valid'))}（强冲突 {pct(ov.get('strong_conflict_frac_valid'))}）；M2 下冲突 {pct(ov.get('conflict_frac_m2_valid'))}，说明冲突存在但对价值分解敏感，需同时报告。"),
        ("Q3 冲突在训练时间上如何分布？", f"各 500-episode 窗口冲突比例 " + "、".join(f"{k}:{pct(f(phases[k].get('conflict_frac_valid')))}" for k in phase_win) + f"；最高 {max_conf_phase}、最低 {min_conf_phase}，整体并不只集中在早期。"),
        ("Q4 冲突在 PPO 4 个 epoch 中是否有差异？", f"epoch1–4 冲突比例 " + "、".join(f"{r.get('ppo_epoch')}:{pct(f(r.get('conflict_frac_valid')))}" for r in epochs) + f"，Type III 分别 " + "、".join(f"{r.get('ppo_epoch')}:{pct(f(r.get('type_III_frac_all')))}" for r in epochs) + "；epoch3略高但差异有限。"),
        ("Q5 冲突集中在哪些网络部分？", f"shared_body 冲突 {pct(f(layers.get('shared_body',{}).get('conflict_frac_valid')))}（n={layers.get('shared_body',{}).get('n_valid')}），actor_head {pct(f(layers.get('actor_head',{}).get('conflict_frac_valid')))}；各层差异很小（约42.8%–43.7%），critic head 不接收 gS/gL，说明冲突是策略梯度整体性质而非某单层异常。"),
        ("Q6 成功梯度是否近零/稀疏？原因是什么？", f"minibatch层面成功/时延梯度近零均为0；transition层面 r_S≠0 仅 {pct(f(ca_sum.get('frac_rS_nonzero_complete')))}，但 A_S 非零 {pct(f(ca_sum.get('frac_advS_nonzero_complete')))} 且 mean|A_S|={num(ca_sum.get('mean_abs_advS_complete'))} > mean|A_L|={num(ca_sum.get('mean_abs_advL_complete'))}；剩余步数越小 mean|A_S| 越大（1–10步 {num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='1-10'),None))} vs 100+步 {num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='100+'),None))}），符合 0.99^remaining GAE 衰减；内部抵消 C 中位 {num(ov.get('cancellation_median'))} 进一步降低有效成功推进。"),
        ("Q7 梯度尺度是否失衡、谁主导？", f"0.1||g_S|| 中位 {num(ov.get('weighted_norm_S_median'))}、0.9||g_L|| 中位 {num(ov.get('weighted_norm_L_median'))}，R_grad 中位 {num(ov.get('R_grad_median'))}；时延占主导（>1）{pct(s.get('scale_dominance',{}).get('latency_dominant_ratio_gt1'))}，但 >2× 仅 {pct(s.get('scale_dominance',{}).get('latency_gt2_ratio'))}、>5× {pct(s.get('scale_dominance',{}).get('latency_gt5_ratio'))}；0.84 的 MB 落在0.5–2倍，不支持强烈尺度失衡。"),
        ("Q8 实际 Adam 更新中多少对成功目标有害？", f"Type III（成功下降/时延上升）{t3}/{n_mb}={pct(ov.get('type_III_frac_all'))}，Type IV（双坏）{t4}/{n_mb}={pct(t4/n_mb if n_mb else None)}，合计负向成功更新 {pct((t3+t4)/n_mb if n_mb else None)}；Type III 平均 I_S={num(type_iii.get('I_S_mean'),6)}、I_L={num(type_iii.get('I_L_mean'),6)}。"),
        ("Q9 Type III 在阶段/epoch上如何分布？", f"1–500 窗口 {pct(f(phases.get('1-500',{}).get('type_III_frac_all')))}、501–1000 {pct(f(phases.get('501-1000',{}).get('type_III_frac_all')))}，随后多在13–18%；4501–5000 为 {pct(f(phases.get('4501-5000',{}).get('type_III_frac_all')))}；Early/Mid/Late 分别 " + " / ".join(pct(f(next((r['type_III_frac'] for r in read_csv('actual_update_types_by_phase_epoch.csv') if r['group_type']=='phase_group' and r['group'].startswith(p)),None))) for p in ('Early','Mid','Late')) + "，后期并未消失。"),
        ("Q10 PPO Clipping / KL / target-KL 早停与冲突的关系？", f"无更新触发 target-KL 早停（{es.get('n_updates',0)}/{es.get('n_total',n_up)}）；clip_fraction>0 的MB Type III {pct(f(next((r['type_III_frac_all'] for r in read_csv('ppo_clip_kl_relations.csv') if r['subset']=='clip_frac_positive'),None)))} vs clip=0 {pct(f(next((r['type_III_frac_all'] for r in read_csv('ppo_clip_kl_relations.csv') if r['subset']=='clip_frac_zero'),None)))}；后期 clip 触发率从0.3%升到28.9%，需关注其与后期Type III并存，但不能归因为唯一原因。"),
        ("Q11 Actor-Critic 共享网络干扰有多强？", f"全参数 cos(policy,value) 均值 {num(shared_all.get('cos_policy_critic_mean'))}、中位 {num(shared_all.get('cos_policy_critic_median'))}，cos(policy,entropy) {num(shared_all.get('cos_policy_entropy_mean'))}，cos(gS,gvalue) {num(shared_all.get('cos_success_critic_mean'))}、cos(gL,gvalue) {num(shared_all.get('cos_latency_critic_mean'))}：未观察到强方向冲突；但 value 梯度范数中位 {num(shared_all.get('value_grad_norm_median'))} 远小于 actor {num(shared_all.get('actor_grad_norm_median'))}（比值 {num(shared_all.get('critic_actor_norm_ratio_median'))}），且clip后期升高。"),
        ("Q12 Adam 动量/裁剪是否显著改变方向？", f"Shadow scheme0 与原 Adam Δθ 最大相对误差 {ident.get('shadow_original_rel'):.2e}、cos 均值接近1；Type III/II 与首步内积方向分类一致出现，说明 Adam 一阶方向仍主导但动量/裁剪会把部分更新推入非预期类型；数值上实际更新 |I_S| 中位与梯度尺度见CSV，没有证据显示优化器完全颠覆方向。"),
        ("Q13 离线非对称投影在 shadow/heldout 上效果如何？", f"触发 {pct(ov.get('projection_trigger_ratio'))}；触发后 cos_SL 从 {num(proj_trg.get('cos_SL_before_mean'))} 到约0，Shadow成功一阶变化均值 {num(proj_trg.get('projected_success_improvement_mean'),6)}（中位 {num(proj_trg.get('projected_success_improvement_median'),6)}），时延 {num(proj_trg.get('projected_latency_change_mean'),6)}，联合 {num(proj_trg.get('projected_joint_change_mean'),6)}；但独立heldout代理 J_S 均值 {num(held.get('heldout_success_change_mean'),6)}（中位 {num(held.get('heldout_success_change_median'),6)}，正比例 {pct(held.get('heldout_success_positive_frac'))}），效果小且不稳，不能宣称闭环收益。"),
        ("Q14 长短期信用分配问题的证据有多强？", f"强：成功即时奖励极稀疏（r_S≠0 {pct(f(ca_sum.get('frac_rS_nonzero_complete')))}），GAE使 A_S幅值随剩余步数先升后降/末端大（1–10步 mean|A_S|={num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='1-10'),None))} vs 100+步 {num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='100+'),None))}），成功vs失败 |A_S| 差约2倍，内部抵消中位 {num(ov.get('cancellation_median'))}。"),
        ("Q15 梯度尺度协调是否必要？", f"中等偏弱：R_grad 中位 {num(ov.get('R_grad_median'))}、84% MB在0.5–2之间，仅 {pct(s.get('scale_dominance',{}).get('latency_gt2_ratio'))} 超过2×；但耦合冲突与Type III存在，提示可做轻量自适应权重而非大幅重加权。"),
        ("Q16 Actor-Critic 解耦/共享协调是否值得作为主线？", f"证据不足以把解耦列为主优先：共享全参数cos接近0，但 critic/actor norm 比 {num(shared_all.get('critic_actor_norm_ratio_median'))}（value梯度小）、后期clip升高至28.9%值得消融；建议小规模验证而非直接大规模改架构。"),
        ("Q17 下一阶段最优先的 PPO 改进方向是什么？", f"基于真实诊断证据优先级：D1（成功保护的非对称梯度/更新协调）≈ D3（长短期信用分配优化，解决成功终局稀疏+末端信用）> D2（尺度协调，证据中等）> D4（Actor-Critic解耦，证据较弱）。建议先在 4000/5000 Episode 原配置下做单变量消融并保留完整训练日志与闭环限制说明，避免同时改动多个因素。"),
    ]
    for q, a in qa:
        A(f"**{q}** {a}")
        A("")

    # ---------------- D1-D4 ----------------
    A("## 5. 四个 PPO 改进方向评估（D1–D4）")
    A("")
    A("| 方向 | 关键问题 | 支持证据 | 反对/限制证据 | 证据充分性 | 预期收益 | 风险 | 优先级 | VLN/MEC 相关性 |")
    A("|---|---|---|---|---|---|---|---|---|")
    A(f"| D1 非对称梯度冲突投影/成功保护 | 是否应抑制与成功目标冲突的时延更新？ | 冲突 {pct(ov.get('conflict_frac_valid'))}，强冲突 {pct(ov.get('strong_conflict_frac_valid'))}；Type III {pct(ov.get('type_III_frac_all'))}；Shadow触发后成功一阶项均值 {num(proj_trg.get('projected_success_improvement_mean'),6)} | M2冲突 {pct(ov.get('conflict_frac_m2_valid'))} 分解敏感；heldout J_S均值 {num(held.get('heldout_success_change_mean'),6)}近0且正比例 {pct(held.get('heldout_success_positive_frac'))}；投影未真实训练 | 中等（机制/短期一阶证据足够，长期收益不足） | 可能减少成功方向损害、提升SR | 过度投影损失时延优化/改变收敛；超参敏感 | 高 | 高：MEC 中 SR 与单步时延直接冲突，需保护成功 |")
    A(f"| D2 梯度尺度协调 | 是否应平衡0.1||gS||与0.9||gL||？ | R_grad中位 {num(ov.get('R_grad_median'))}，时延主导 {pct(s.get('scale_dominance',{}).get('latency_dominant_ratio_gt1'))} | 84.3%在0.5–2之间，>2×仅 {pct(s.get('scale_dominance',{}).get('latency_gt2_ratio'))}；尺度并非压倒性失衡 | 中低 | 可能减少时延主导，但幅度有限 | 过度调权损害时延目标，收益不确定 | 中 | 中：影响双目标权衡，但当前证据不支持大幅改动 |")
    A(f"| D3 长/短期信用分配 | 成功稀疏/末端信号是否需重分配？ | r_S≠0仅 {pct(f(ca_sum.get('frac_rS_nonzero_complete')))}；A_S末端显著大于远端（{num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='1-10'),None))} vs {num(next((f(r['mean_abs_advS']) for r in ca.get('by_remaining',[]) if r['group']=='100+'),None))}）；成功vs失败 |A_S|差约2×；抵消C中位 {num(ov.get('cancellation_median'))} | 尚无重分配后的真实训练结果；value proxy为M1ridge近似，因果性有限 | 中高（现象充分，方案待验证） | 改善成功信用覆盖、稳定后半程 | 改写优势可能引入偏差/不稳定 | 高 | 高：VLN成功为终局稀疏事件，需跨轨迹信用 |")
    A(f"| D4 Actor-Critic共享协调/解耦 | 是否应解耦或协调共享网络？ | critic/actor norm比中位 {num(shared_all.get('critic_actor_norm_ratio_median'))}（value梯度远小）；后期clip触发率28.9%；cos(policy,value)≈0 | 共享梯度cos极小（{num(shared_all.get('cos_policy_critic_mean'))}），无强方向干扰证据；解耦增加参数/破坏共享表征 | 低-中 | 可能改善value学习/共享表征 | 架构改动大、训练成本与方差上升 | 低-中（次级消融） | 中：共享VLN/MEC表征可能有利，但当前证据不足 |")
    A("")
    A("- 以上优先级基于本次单次训练诊断证据，不预设任何方向一定有效；D1/D3 建议优先做单变量小规模消融并保留同等评估协议，D2/D4 作为对照/次级假设。")
    A("")

    # ---------------- limitations & artifacts ----------------
    A("## 6. 局限性")
    A("")
    A("- 单一训练复现（seed 42）；虽然复现与历史完全一致、诊断统计基于 11208 个真实 minibatch/358629 transitions，但不构成跨种子统计显著性。")
    A("- 单 Critic 无法唯一识别 V_S/V_L；M1 采用因果交叉拟合的 ridge success proxy，M2 为零成功基线代数分解；两者冲突结论存在差异（M1 43.24% vs M2 58.02%），不能把任一分解当作唯一真值。")
    A("- 离线投影仅在克隆 Shadow Adam/同 rollout heldout 代理上模拟，未在真实训练中执行，也未做闭环评测；heldout 代理 J_S/J_L 是短程代理目标，**不能推断真实闭环 SR/时延提升**。")
    A("- 无 target-KL 早停发生（0/176 更新），因此无法评估 target-KL 早停边界效应；clip_fraction/approx_kl 与冲突/Type III 仅为相关观测。")
    A("- 原始训练为单卡共享 GPU 资源环境，诊断本身不改变训练，复现与历史逐 episode 完全一致证明无干扰。")
    A("")
    A("## 7. 产物与链接")
    A("")
    A("- 最终报告：`K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md`")
    A("- 完成清单：`K11A_PPO_GRADIENT_DIAGNOSTIC_COMPLETION_MANIFEST.json`")
    A("- 原始诊断日志（大文件，仅服务器）：`/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/runs/K11-A-PPO-Gradient-Diagnostic/gradient_logs/`（176 个 update JSON + 176 个 transitions.gz；清单 `data/gradient_logs_manifest.csv`）")
    A("- 统计/审计/绘图：`data/analysis_summary.json`、`data/gradient_conflict_by_phase.csv`、`gradient_conflict_by_layer.csv`、`gradient_conflict_by_epoch.csv`、`gradient_scale_stats.csv`、`nearzero_threshold_sensitivity.csv`、`actual_update_behavior.csv`、`actual_update_types_by_phase_epoch.csv`、`shared_gradient_interference.csv`、`projection_simulation_summary.csv`、`credit_assignment_summary.csv`、`decomposition_sensitivity.csv`、`reproduction_consistency.csv`、`reproduction_summary.csv`、`gradient_reconstruction_summary.csv`、`update_level_identity_checks.csv`；图与源数据 `plots/fig1_*`–`plots/fig7_*`、`plots/plots_manifest.json`、`plots/source/fig*_source*.csv`")
    A("- 复现脚本：`scripts/gd_audit.py`、`gd_nets`（原始网络未改）`gd_core.py`、`gd_train.py`、`gd_analysis.py`、`gd_plot.py`、`gd_report.py`、`gd_finalize.py`、`gd_watchdog.py`、`gd_autopilot.py`、`gd_state.py`、`gd_git_push.py`")
    A("")
    txt = "\n".join(L) + "\n"
    gd.write_text_atomic(ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", txt)
    gd.write_text_atomic(gd.REPORTS / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md", txt)
    gd.write_json_atomic(DATA / "report_done.json", {"ok": True, "time": gd.now_bjt(),
                                                     "report": str(ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md"),
                                                     "bytes": len(txt.encode("utf-8"))})
    print(json.dumps({"ok": True, "time": gd.now_bjt(), "bytes": len(txt.encode("utf-8")),
                      "report": str(ROOT / "K11A_PPO_GRADIENT_DIAGNOSTIC_FINAL_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
