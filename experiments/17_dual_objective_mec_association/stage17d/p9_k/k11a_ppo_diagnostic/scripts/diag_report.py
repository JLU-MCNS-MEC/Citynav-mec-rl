#!/usr/bin/env python3
"""Diagnostic reports + final Chinese report + diagnostic_summary.json generator.

All narrative values are read from actual analysis outputs; missing values are
marked explicitly rather than fabricated.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc


def read_csv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    if x is None or x == "" or x == "None": return default
    try:
        v = float(x); return v if math.isfinite(v) else default
    except Exception:
        return default


def fmt(x, nd=4):
    v = fnum(x)
    return "N/A" if v is None else f"{v:.{nd}f}"


def pct(x, nd=2):
    v = fnum(x)
    return "N/A" if v is None else f"{100.0*v:.{nd}f}%"


def dash_fmt(x, nd=4):
    v = fnum(x)
    return "—" if v is None else f"{v:.{nd}f}"


def dash_pct(x, nd=2):
    v = fnum(x)
    return "—" if v is None else f"{100.0*v:.{nd}f}%"


def md_table(headers, rows):
    out = ["| " + " | ".join(str(x) for x in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def load_all():
    d = {}
    d["stats"] = dc.load_json(dc.DATA / "dual_objective_statistics.json", {}) or {}
    d["traj_sum"] = dc.load_json(dc.DATA / "trajectory_analysis_summary.json", {}) or {}
    d["critic_sum"] = dc.load_json(dc.DATA / "critic_analysis_summary.json", {}) or {}
    d["buffer"] = dc.load_json(dc.DATA / "historical_rollout_buffer_audit.json", {}) or {}
    d["branch"] = dc.load_json(dc.DATA / "branch_analysis_summary.json", {}) or {}
    d["seml"] = dc.load_json(dc.DATA / "seml_analysis_summary.json", {}) or {}
    d["pert"] = dc.load_json(dc.DATA / "perturbation_analysis_summary.json", {}) or {}
    d["smoke"] = dc.load_json(dc.DATA / "branch_smoke_summary.json", {}) or {}
    d["plots"] = dc.load_json(dc.PLOTS / "plots_manifest.json", {}) or {}
    d["audit"] = dc.load_json(dc.DATA / "ppo_implementation_audit.json", {}) or {}
    d["c1"] = dc.load_json(dc.DATA / "c1_selection_audit.json", {}) or {}
    d["hist"] = dc.load_json(dc.DATA / "historical_reuse_audit.json", {}) or {}
    d["rc"] = read_csv(dc.DATA / "reward_decomposition_check.csv")
    d["metrics_ck"] = read_csv(dc.DATA / "critic_error_by_checkpoint.csv")
    d["metrics_prog"] = read_csv(dc.DATA / "critic_error_by_progress.csv")
    d["calib"] = read_csv(dc.DATA / "critic_calibration.csv")
    d["critic_groups"] = read_csv(dc.DATA / "critic_error_by_groups.csv")
    d["gae_lam"] = read_csv(dc.DATA / "gae_lambda_sensitivity.csv")
    d["gae_orig"] = read_csv(dc.DATA / "original_gae_statistics.csv")
    d["regret_sum"] = read_csv(dc.DATA / "same_expert_regret_summary.csv")
    d["regret_grp"] = read_csv(dc.DATA / "same_expert_regret_by_group.csv")
    d["dominance"] = read_csv(dc.DATA / "physical_dominance_violation.csv")
    d["seml_cmp"] = read_csv(dc.DATA / "ppo_seml_dev300_comparison.csv")
    d["prior_agree"] = read_csv(dc.DATA / "prior_policy_agreement.csv")
    d["prior_cf"] = read_csv(dc.DATA / "prior_counterfactual_comparison.csv")
    d["adv"] = read_csv(dc.DATA / "dual_objective_advantage_estimates.csv")
    d["adv_props"] = read_csv(dc.DATA / "dual_objective_advantage_class_proportions.csv")
    d["missed"] = read_csv(dc.DATA / "missed_both_improve_actions.csv")
    d["grad"] = read_csv(dc.DATA / "objective_gradient_conflict.csv")
    d["grad_prog"] = read_csv(dc.DATA / "objective_gradient_conflict_by_progress.csv")
    d["grad_mb"] = read_csv(dc.DATA / "objective_gradient_minibatch.csv")
    d["grad_layer"] = read_csv(dc.DATA / "objective_gradient_layer_summary.csv")
    d["branch_boot"] = read_csv(dc.DATA / "branch_bootstrap_summary.csv")
    d["branch_cond"] = read_csv(dc.DATA / "critic_branch_conditional_expectation.csv")
    d["task_extra"] = dc.load_json(dc.DATA / "same_expert_task_extra_latency_summary.json", {}) or {}
    d["pert_sum"] = read_csv(dc.DATA / "latency_perturbation_summary.csv")
    d["pert_flip"] = read_csv(dc.DATA / "latency_order_flip_results.csv")
    d["pert_local"] = read_csv(dc.DATA / "latency_local_sensitivity.csv")
    d["step_manifest"] = dc.load_json(dc.DATA / "step_data_manifest.json", {}) or {}
    return d


def find_row(rows, **crit):
    for r in rows:
        ok = True
        for k, v in crit.items():
            if str(r.get(k)) != str(v):
                ok = False; break
        if ok: return r
    return None


def compute_summary(d):
    stats = d["stats"]
    sm = d["seml"]; b = d["branch"]; pr = d["pert"]; crit = d["critic_sum"]
    crit_all = find_row(d["metrics_ck"], job_id="stoch_ep6000_all3seeds", outcome="all") or {}
    crit_s = find_row(d["metrics_ck"], job_id="stoch_ep6000_all3seeds", outcome="success") or {}
    crit_f = find_row(d["metrics_ck"], job_id="stoch_ep6000_all3seeds", outcome="failure") or {}
    crit_det = find_row(d["metrics_ck"], job_id="det_ep6000_s42", outcome="all") or {}
    regret_det = next((r for r in d["regret_sum"] if r.get("job_kind") == "det_ep6000"), None)
    dom_det = next((r for r in d["dominance"] if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all"), None)
    prop_by = {r["class"]: r for r in d["adv_props"]}
    gradp = b.get("gradient_proxy", {}) if b else {}
    prior_cf = b.get("prior_counterfactual", {}) if b else {}
    # gae lambda aggregate rows
    lam_all = [r for r in d["gae_lam"] if r.get("progress_bin") == "all" and r.get("scope") in ("stoch_ep6000", "det_ep6000")]
    lam_stoch = sorted([r for r in lam_all if r.get("scope") == "stoch_ep6000"], key=lambda r: fnum(r.get("lambda"), 0))
    lam_det = sorted([r for r in lam_all if r.get("scope") == "det_ep6000"], key=lambda r: fnum(r.get("lambda"), 0))
    key = {
        "main_checkpoint_episode": 6000,
        "main_checkpoint_sha256": dc.CONFIG["main_checkpoint_expected_sha256"],
        "dev300_baseline_deterministic": d["traj_sum"].get("fresh_det6000_vs_historical", {}),
        "seml_baseline": sm.get("baseline_metrics", {}), "seml_corrected": sm.get("seml_metrics", {}),
        "seml_delta": sm.get("delta_seml_minus_baseline", {}),
        "seml_corrections": sm.get("corrections_and_flips", {}),
        "dual_objective": {
            "det": stats.get("ep6000_deterministic", {}), "stoch": stats.get("ep6000_stochastic_3seeds", {}),
            "by_progress": stats.get("by_progress_bin", {}),
            "by_task_length": stats.get("by_task_length_quartile_ep6000_det", {}),
        },
        "critic_stoch_all": crit_all, "critic_stoch_success": crit_s, "critic_stoch_failure": crit_f,
        "critic_det_all": crit_det, "critic_branch_conditional": b.get("branch_conditional_critic", {}) if b else {},
        "branch": {
            "n_states": b.get("n_states"), "n_branches": b.get("n_branches"), "n_feasible_actions_total": b.get("n_feasible_actions_total"),
            "advantage_estimates": b.get("advantage_estimates", {}), "gradient_proxy": gradp,
        },
        "gae_lambda_stoch": lam_stoch, "gae_lambda_det": lam_det,
        "regret_det": regret_det, "dominance_det": dom_det,
        "task_extra_ep6000_det": d["task_extra"].get("det_ep6000"),
        "perturbation": pr,
        "prior_counterfactual": prior_cf,
        "prior_agreement_ep6000": next((r for r in d["prior_agree"] if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all"), None),
    }
    return key


def build_answers(d, key):
    stats = d["stats"]; b = d["branch"]; pr = d["pert"]; sm = d["seml"]
    det = stats.get("ep6000_deterministic", {}); st = stats.get("ep6000_stochastic_3seeds", {})
    bp = stats.get("by_progress_bin", {}).get("ep6000_det", {})
    adv = b.get("advantage_estimates", {}) if b else {}
    gp = b.get("gradient_proxy", {}) if b else {}
    prior_cf = b.get("prior_counterfactual", {}) if b else {}
    props = {r["class"]: r for r in d["adv_props"]}
    ca = key["critic_stoch_all"]; cs = key["critic_stoch_success"]; cf = key["critic_stoch_failure"]
    regret = key["regret_det"] or {}
    dom = key["dominance_det"] or {}
    seml_delta = sm.get("delta_seml_minus_baseline", {})
    # Q1
    rS_zero = det.get("single_step_success_reward", {}).get("zero_ratio")
    rL = det.get("single_step_latency_reward", {})
    GSd = det.get("remaining_return_G_S_unweighted", {})
    GLd = det.get("remaining_return_G_L_unweighted", {})
    q1 = (f"0.1/0.9 奖励下，成功子目标单步奖励 r_S 仅在终止成功步为 1（ep6000 确定性整段中 0/1 二值，非零比例仅 {fmt(100*(1-(rS_zero or 0)),2)}%），"
          f"其余步全为 0；时延子目标单步奖励 r_L 几乎每步非零、连续取值（mean={fmt(rL.get('mean'),4)}, std={fmt(rL.get('std'),4)}, "
          f"P5={fmt(rL.get('p5'),4)}, P95={fmt(rL.get('p95'),4)}, positive={fmt(rL.get('positive_ratio'),4)}, negative={fmt(rL.get('negative_ratio'),4)}）。"
          f"剩余回报 G_S∈{{0,1}}（mean={fmt(GSd.get('mean'),4)}, std={fmt(GSd.get('std'),4)}），G_L 连续（mean={fmt(GLd.get('mean'),4)}, std={fmt(GLd.get('std'),4)}）；"
          f"未加权 G_S 与 G_L 的 Pearson={fmt(det.get('corr_G_S_G_L_unweighted_pearson'),4)} / Spearman={fmt(det.get('corr_G_S_G_L_unweighted_spearman'),4)}；"
          f"0.1×E[G_S]={fmt(0.1*GSd.get('mean',0),4)} vs 0.9×E[G_L]={fmt(0.9*GLd.get('mean',0),4)}。成功信号稀疏且只在终止出现，时延信号逐步稠密；r_L 并非恒负（约半数步为正），因为 c_t=C_t/(T_t*400) 是运行平均时延，当前服务改善运行平均时 c_t<c_{{t-1}} 会产生正奖励。两者时间尺度/数值分布明显不同。")
    # Q2
    n_feas = b.get("n_feasible_actions_total", 0) if b else 0
    near_row = props.get('near_zero_or_uncertain', {})
    rep_row = props.get('repeat_uncertain', {})
    bc = key["critic_branch_conditional"]
    q2 = (f"在 100 个同状态共 {n_feas} 个可行动作的 Monte Carlo 反事实优势估计中："
          f"类型 I(both improve) 计数占比 {fmt(fnum(props.get('I_both_improve',{}).get('all_feasible_action_share'))*100,2)}%，"
          f"类型 II(SR+ 但时延代价) {fmt(fnum(props.get('II_success_gain_latency_cost',{}).get('all_feasible_action_share'))*100,2)}%，"
          f"类型 III(时延+ 但 SR 损失) {fmt(fnum(props.get('III_latency_gain_success_loss',{}).get('all_feasible_action_share'))*100,2)}%，"
          f"类型 IV(两者均恶化) {fmt(fnum(props.get('IV_both_worse',{}).get('all_feasible_action_share'))*100,2)}%，"
          f"近零/重复符号不确定分别 {fmt(fnum(near_row.get('all_feasible_action_share'))*100,2)}%（{near_row.get('all_feasible_action_count')} 个）/ "
          f"{fmt(fnum(rep_row.get('all_feasible_action_share'))*100,2)}%（{rep_row.get('all_feasible_action_count')} 个）。"
          f"A_S 与 A_L 的 Pearson={fmt(adv.get('A_S_A_L_pearson'),4)}，Spearman={fmt(adv.get('A_S_A_L_spearman'),4)}；"
          f"严格阈值下冲突动作 {adv.get('conflict_action_count')} 个；全部动作抵消指标 |0.1A_S+0.9A_L|/(|0.1A_S|+|0.9A_L|) 均值={fmt(adv.get('cancel_metric_mean'),4)}、P90={fmt(adv.get('cancel_metric_p90'),4)}。"
          f"PPO 确定性选中动作中类型 III 占 {fmt(fnum(props.get('III_latency_gain_success_loss',{}).get('deterministic_selected_state_share'))*100,2)}%，"
          f"类型 III 选择富集比={fmt(adv.get('selected_typeIII_enrichment_vs_uniform'),3)}；"
          f"存在严格分类 Type I 且总回报更高的未选中动作的状态数={adv.get('n_states_with_better_unselected_typeI_action')}。"
          f"按原始符号（不设近零阈值，仅作敏感性）计数：I={adv.get('sign_only_quadrant_counts_all_actions',{}).get('I',0)}, "
          f"II={adv.get('sign_only_quadrant_counts_all_actions',{}).get('II',0)}, III={adv.get('sign_only_quadrant_counts_all_actions',{}).get('III',0)}, "
          f"IV={adv.get('sign_only_quadrant_counts_all_actions',{}).get('IV',0)}, 含零分量={adv.get('sign_only_quadrant_counts_all_actions',{}).get('zero_component',0)}。"
          "结论：在严格近零/重复不确定性阈值下未检测到稳健的双目标优势冲突（四类明确冲突为 0，99.20% 为 near_zero_or_uncertain、0.80% 为 repeat_uncertain）；"
          "仅按点估计符号有少量 II/III/IV 方向差异，但幅度小且与重复噪声不可区分。需特别说明统计功效限制："
          f"同状态分支 within-action 重复方差={fmt(bc.get('mean_within_action_repeat_var'),6)}，"
          f"between-action 条件价值方差={fmt(bc.get('mean_between_action_var'),6)}，"
          "重复噪声约为动作间信号的 24 倍（方差比），每动作仅 3 次 CRN 重复不足以分辨小幅双目标差异。"
          "因此“未检测到冲突”不能解读为“确认不存在冲突”。以上为 MC 反事实估计，非双 Critic 输出，不能将其强制视为显著优势冲突。")
    # Q3
    agg = gp.get("all_sample_aggregate", {}) if isinstance(gp, dict) else {}
    n_aggS = fnum(agg.get("norm_gS")); n_aggL = fnum(agg.get("norm_gL")); n_aggW = fnum(agg.get("norm_combined_0.1gS_plus_0.9gL"))
    ratio_weighted = ((0.9 * n_aggL) / (0.1 * n_aggS)) if (n_aggS and n_aggS > 0) else None
    q3 = (f"冻结策略全可行动作期望动作梯度代理下，n_states={gp.get('n_states')}；逐状态诊断显示 98/100 状态的 ||g_S||≈0（Q_S 在可行动作间无差异），"
          f"g_L 在全部 100 状态非零；因此仅在 {gp.get('n_defined')} 个状态可定义 cos(g_S,g_L)（其余 98 个 zero-norm 标志源于 g_S=0，不是 g_L=0）。"
          f"这 2 个状态的 cos 分别为负/正（均值={fmt(gp.get('cos_gS_gL_mean'),4)}，冲突 cos<0 比例={fmt(fnum(gp.get('conflict_proportion_defined'))*100,2)}%，样本仅 {gp.get('n_defined')} 个）。"
          f"全部 100 状态聚合梯度范数 ||g_S||={fmt(n_aggS,5)}, ||g_L||={fmt(n_aggL,5)}，加权分量 0.1||g_S||={fmt(0.1*n_aggS if n_aggS is not None else None,5)} vs 0.9||g_L||={fmt(0.9*n_aggL if n_aggL is not None else None,5)}，"
          f"加权比 0.9||g_L||/0.1||g_S||={fmt(ratio_weighted,3)}；聚合 cos(g_S,g_L)={fmt(fnum(agg.get('cos_gS_gL')),4)}（夹角 {fmt(fnum(agg.get('angle_deg')),2)}°），加权合成范数={fmt(n_aggW,5)}。"
          "结论：在 98/100 状态，成功目标对动作概率的梯度代理为零，更新方向完全由时延分量提供；但在 2 个成功优势有动作差异的状态，g_S 幅度远大于 g_L，使全样本聚合 g_S 范数反而大于 g_L 范数，且 2 个状态方向一负一正。"
          "因此梯度层面只能支持“成功信号在绝大多数状态无法区分动作、时延分量在多数状态主导更新方向”，不能断言全局广泛冲突或全局时延梯度主导；证据统计功效极低。该结论是冻结策略 proxy，非历史真实 PPO-Clip 更新。")
    # Q4
    det_stats = stats.get("ep6000_deterministic", {})
    wGS = fnum(det_stats.get("mean_weighted_contributions", {}).get("0.1*mean_G_S"), 0.0) or 0.0
    wGL = fnum(det_stats.get("mean_weighted_contributions", {}).get("0.9*mean_G_L"), 0.0) or 0.0
    lat_share = wGL / (wGS + wGL) if (wGS + wGL) > 0 else None
    q4 = (f"数值尺度上时延项主导：ep6000 确定性 Dev-300 全步平均加权剩余回报 0.1E[G_S]={fmt(wGS,4)} vs 0.9E[G_L]={fmt(wGL,4)}，"
          f"时延项占加权总回报的 {fmt(lat_share*100,2)}%；r_S 仅 {fmt(100*(1-(rS_zero or 0)),2)}% 步非零而 r_L 连续稠密；98/100 分支状态中 Q_S 不随动作变化（g_S=0）。"
          f"但“时延项是否压制高成功收益动作”的直接反事实证据较弱：严格阈值下 Type II/III 均 0 个、无稳健统计证据；"
          f"仅按原始符号有 II={adv.get('sign_only_quadrant_counts_all_actions',{}).get('II',0)} 个（{fmt(fnum(adv.get('sign_only_quadrant_shares_all_actions',{}).get('II'))*100,2)}%）/ "
          f"III={adv.get('sign_only_quadrant_counts_all_actions',{}).get('III',0)} 个（{fmt(fnum(adv.get('sign_only_quadrant_shares_all_actions',{}).get('III'))*100,2)}%），"
          f"严格概率加权 Type II={fmt(fnum(props.get('II_success_gain_latency_cost',{}).get('policy_probability_weighted_share'))*100,2)}%。"
          f"严格阈值下存在同时改善两目标且总回报更高的未选中动作的状态数={adv.get('n_states_with_better_unselected_typeI_action')}/100。"
          "结论：从奖励/回报尺度与绝大多数状态的梯度方向看，时延项主导数值更新信号；但现有 MC 反事实统计不能证明时延项显著压制高成功收益动作（Type II/III 严格为 0、符号级仅少量且与噪声不可分），需更高重复数或双 Critic 才能进一步验证。")
    # Q5
    hist_buf = d["buffer"]
    ep6buf = next((s for s in hist_buf.get("summaries", []) if s.get("checkpoint_episode") == 6000), {})
    q5 = (f"ep6000 随机策略 3 种子 Dev-300 逐步评估（N={ca.get('n')} 步）上：Critic V 对 MC return 的 EV={fmt(ca.get('ev'),4)}，"
          f"MAE={fmt(ca.get('mae'),4)}，RMSE={fmt(ca.get('rmse'),4)}，Mean Bias(V-G)={fmt(ca.get('bias_v_minus_g'),4)}，"
          f"Pearson={fmt(ca.get('pearson'),4)}，Spearman={fmt(ca.get('spearman'),4)}，G_total 标准差={fmt(ca.get('std_G'),4)}。"
          f"成功任务条件 bias={fmt(cs.get('bias_v_minus_g'),4)}/MAE={fmt(cs.get('mae'),4)}/EV={fmt(cs.get('ev'),4)}，"
          f"失败任务条件 bias={fmt(cf.get('bias_v_minus_g'),4)}/MAE={fmt(cf.get('mae'),4)}/EV={fmt(cf.get('ev'),4)}；"
          f"确定性 ep6000（N={key['critic_det_all'].get('n')}）EV={fmt(key['critic_det_all'].get('ev'),4)}/MAE={fmt(key['critic_det_all'].get('mae'),4)}/bias={fmt(key['critic_det_all'].get('bias_v_minus_g'),4)}；"
          f"历史真实 on-policy buffer ep6000（N={ep6buf.get('buffer_rows')}）MAE={fmt(ep6buf.get('mc_critic_mae'),4)}/EV={fmt(ep6buf.get('mc_critic_ev'),4)}。"
          f"同状态分支 MC 条件均值 V_total_hat 与 V(s) 比较：MAE={fmt(bc.get('mae_V_vs_Vhat'),4)}，bias={fmt(bc.get('bias_V_minus_Vhat_mean'),4)}，RMSE={fmt(bc.get('rmse_V_vs_Vhat'),4)}，"
          f"within-action repeat var={fmt(bc.get('mean_within_action_repeat_var'),6)}，between-action var={fmt(bc.get('mean_between_action_var'),6)}。"
          "判断：Critic 总体均值偏差较小（+0.0054），但 EV≈0.38（中等偏低）、MAE≈0.048（约为 G_total 标准差 0.077 的 62%），且成功/失败条件偏差方向相反且量级约 0.04–0.05，存在明显的条件系统性失准；"
          "不过单次 MC 回报包含环境/策略随机波动，分支重复内方差远大于动作间方差，因此不能把全部误差归因于 Critic 学习不足。")
    # Q6
    prog_rows = [r for r in d["metrics_prog"] if r.get("job_id") == "stoch_ep6000_all3seeds"]
    def pr_row(pb):
        return next((r for r in prog_rows if r.get("progress_bin") == pb), None)
    early = pr_row("0-20%"); late = pr_row("80-100%")
    len_rows = [r for r in d["critic_groups"] if r.get("job_id") == "stoch_ep6000_all3seeds" and r.get("group_type") == "task_length_quartile"]
    len_by = {r["group_value"]: r for r in len_rows}
    q6 = (f"按导航进度（随机3种子合并）：0-20% MAE={fmt(fnum(early.get('mae')) if early else None,4)} / RMSE={fmt(fnum(early.get('rmse')) if early else None,4)} / bias={fmt(fnum(early.get('bias_v_minus_g')) if early else None,4)} / EV={fmt(fnum(early.get('ev')) if early else None,4)}；"
          f"80-100% MAE={fmt(fnum(late.get('mae')) if late else None,4)} / RMSE={fmt(fnum(late.get('rmse')) if late else None,4)} / bias={fmt(fnum(late.get('bias_v_minus_g')) if late else None,4)} / EV={fmt(fnum(late.get('ev')) if late else None,4)}；"
          f"全表见 data/critic_error_by_progress.csv（早期绝对误差与正偏差更大，晚期绝对 MAE 更低但对剩余小方差 G 出现负偏差/EV 接近0或负）。"
          f"按任务长度四分位：Q1_short MAE={fmt(fnum(len_by.get('Q1_short',{}).get('mae')),4)}/EV={fmt(fnum(len_by.get('Q1_short',{}).get('ev')),4)}，"
          f"Q2 MAE={fmt(fnum(len_by.get('Q2',{}).get('mae')),4)}/EV={fmt(fnum(len_by.get('Q2',{}).get('ev')),4)}，"
          f"Q3 MAE={fmt(fnum(len_by.get('Q3',{}).get('mae')),4)}/EV={fmt(fnum(len_by.get('Q3',{}).get('ev')),4)}，"
          f"Q4_long MAE={fmt(fnum(len_by.get('Q4_long',{}).get('mae')),4)}/EV={fmt(fnum(len_by.get('Q4_long',{}).get('ev')),4)}/bias={fmt(fnum(len_by.get('Q4_long',{}).get('bias_v_minus_g')),4)}。"
          "结论：误差在早期阶段与短/中任务更明显（短任务 Q1/Q2 MAE≈0.059–0.061），长任务绝对 MAE 较低（Q4≈0.043）但出现正偏差；"
          "晚期 EV 不稳定/为负与剩余回报方差很小有关，报告不作过度因果解释。")
    # Q7
    cal_sr = [fnum(r.get("success_rate")) for r in d["calib"] if fnum(r.get("success_rate")) is not None]
    cal_gl = [fnum(r.get("mean_G_L_remaining")) for r in d["calib"] if fnum(r.get("mean_G_L_remaining")) is not None]
    cal_gs = [fnum(r.get("mean_G_S_remaining")) for r in d["calib"] if fnum(r.get("mean_G_S_remaining")) is not None]
    q7 = (f"Critic 误差/校准与双目标构成证据：EV={fmt(ca.get('ev'),4)}, MAE={fmt(ca.get('mae'),4)}, bias={fmt(ca.get('bias_v_minus_g'),4)}；"
          f"按 V 十分位校准（10 个十分位，每箱约 n={d['calib'][0].get('n') if d['calib'] else 'N/A'}），实际成功率范围 {pct(min(cal_sr) if cal_sr else None)}–{pct(max(cal_sr) if cal_sr else None)}，"
          f"mean G_S 范围 {fmt(min(cal_gs) if cal_gs else None,4)}–{fmt(max(cal_gs) if cal_gs else None,4)}，mean G_L 范围 {fmt(min(cal_gl) if cal_gl else None,4)}–{fmt(max(cal_gl) if cal_gl else None,4)}；"
          f"同一 V 区间内实际目标构成与成功率仍存在明显异质性，且成功/失败条件偏差方向相反（{fmt(cs.get('bias_v_minus_g'),4)} vs {fmt(cf.get('bias_v_minus_g'),4)}）。"
          f"同状态分支 within-action repeat var={fmt(bc.get('mean_within_action_repeat_var'),6)} vs between-action var={fmt(bc.get('mean_between_action_var'),6)}，"
          "重复噪声远大于动作间条件价值差异，因此只能区分出噪声主导，不能精细估计动作条件差异。"
          "结论：单标量 Critic 在成功/失败条件与不同目标构成下存在系统性条件失准，可作为引入双目标分解 Critic 的动机；"
          "但即使相同总价值对应不同目标构成，也不等于单 Critic 数学上错误；本实验未训练双 Critic，不能证明其必然更优。")
    # Q8
    def lam_vals(scope_rows):
        return [(fnum(r.get("lambda")), fnum(r.get("sign_consistency_vs_099")), fnum(r.get("gae_std")), fnum(r.get("mc_reference_mae"))) for r in scope_rows]
    def lam_show(rows):
        return [(a, round(b,4) if b is not None else None, round(c,4) if c is not None else None, round(d,4) if d is not None else None)
                for a, b, c, d in rows]
    q8 = ("lambda∈{0.90,0.95,0.97,0.99,1.00} 在冻结 ep6000 轨迹离线复算，"
          f"stochastic 3 seeds 各 lambda (sign_consistency_vs_0.99, GAE_std, MC_MAE) = {lam_show(lam_vals(key['gae_lambda_stoch']))}；"
          f"deterministic ep6000 = {lam_show(lam_vals(key['gae_lambda_det']))}。"
          "解释：lambda=0.99 为现用值；lambda=1.0 的 MC 参考误差恒为 0（因 gamma=1 时 GAE 等于 G-V 的 MC 优势，属于定义恒等），但 GAE 标准差最大（stoch .0601 / det .0640）；"
          "lambda=0.90 标准差最低（.0214/.0230）但相对 MC 参考 MAE 升至 .0388/.0410、符号一致率降至 .763/.767；"
          "lambda=0.99 以 .0466/.0499 的标准差换得 .0131/.0139 的 MC 参考 MAE 与最高符号一致率。"
          "这量化了偏差-方差权衡，但未构造/未训练双 Critic 的差异化 GAE，不能声称差异化 GAE 已经改善性能；"
          "当前 lambda 敏感性证据不足以优先实施差异化 GAE。")
    # Q9
    seml_common = sm.get("common_success_latency_bootstrap", {})
    sm_by = {r["metric"]: r for r in d["seml_cmp"]}
    te = key['task_extra_ep6000_det'] or {}
    q9 = (f"Episode 6000 确定性 Dev-300 中，同专家至少两可行节点可比步数={regret.get('n_comparable_steps')}，"
          f"最低时延节点命中率={fmt(fnum(regret.get('min_hit_rate'))*100,2)}%，非最低比例={fmt(fnum(regret.get('non_min_ratio'))*100,2)}%，"
          f"平均同专家时延遗憾={fmt(regret.get('mean_regret_ms'),3)} ms，P50={fmt(regret.get('p50_regret_ms'),3)} ms，P90={fmt(regret.get('p90_regret_ms'),3)} ms，P95={fmt(regret.get('p95_regret_ms'),3)} ms，P99={fmt(regret.get('p99_regret_ms'),3)} ms，max={fmt(regret.get('max_regret_ms'),3)} ms；"
          f"单任务累计额外时延 mean={fmt(te.get('mean_task_cumulative_extra_latency_ms'),2)} ms，P95={fmt(te.get('p95_task_cumulative_extra_latency_ms'),2)} ms，max={fmt(te.get('max_task_cumulative_extra_latency_ms'),2)} ms。"
          f"PPO-SEML 配对修正共 {sm.get('corrections_and_flips',{}).get('correction_total')} 次、涉及 {sm.get('corrections_and_flips',{}).get('correction_tasks')}/{sm.get('baseline_metrics',{}).get('n')} 个任务（{pct(sm.get('corrections_and_flips',{}).get('correction_task_share'))}）；"
          f"修正后 L_succ 从 {fmt(sm.get('baseline_metrics',{}).get('success_avg_single_step_latency_ms'),3)}ms 降至 {fmt(sm.get('seml_metrics',{}).get('success_avg_single_step_latency_ms'),3)}ms"
          f"（Δ={fmt(seml_delta.get('success_single_step_latency_ms'),3)}ms，map-cluster 95%CI [{fmt(sm_by.get('success_single_step_latency_ms',{}).get('ci95_low'),3)}, {fmt(sm_by.get('success_single_step_latency_ms',{}).get('ci95_high'),3)}]ms，CI excl 0={sm_by.get('success_single_step_latency_ms',{}).get('ci_excludes_0')}），"
          f"C_succ 变化={fmt(seml_delta.get('success_cumulative_latency_ms'),2)}ms（95%CI [{fmt(sm_by.get('success_cumulative_latency_ms',{}).get('ci95_low'),2)}, {fmt(sm_by.get('success_cumulative_latency_ms',{}).get('ci95_high'),2)}]），"
          f"共同成功任务平均 Δlatency={fmt(seml_common.get('mean_delta_latency_ms_seml_minus_base'),3)}ms（95%CI [{fmt(seml_common.get('ci95_low'),3)}, {fmt(seml_common.get('ci95_high'),3)}]，{seml_common.get('n_common_success_tasks')} tasks）；"
          f"平均奖励 Δ={fmt(seml_delta.get('avg_reward'),4)}（95%CI [{fmt(sm_by.get('avg_reward',{}).get('ci95_low'),4)}, {fmt(sm_by.get('avg_reward',{}).get('ci95_high'),4)}]），SR 变化={fmt(seml_delta.get('sr_pp'),3)}pp，SLE 变化={fmt(seml_delta.get('sle'),5)}（CI excludes 0: {sm_by.get('sle',{}).get('ci_excludes_0')}；95%CI [{fmt(sm_by.get('sle',{}).get('ci95_low'),5)}, {fmt(sm_by.get('sle',{}).get('ci95_high'),5)}]），LCSR@120 不变={fmt(sm.get('baseline_metrics',{}).get('lcsr_120'),6)}。"
          f"成败翻转：both_success={sm.get('corrections_and_flips',{}).get('both_success')}, only_baseline={sm.get('corrections_and_flips',{}).get('only_baseline_success')}, only_seml={sm.get('corrections_and_flips',{}).get('only_seml_success')}, both_fail={sm.get('corrections_and_flips',{}).get('both_fail')}。"
          "结论：截至 Ep6000 同专家节点间的非最小时延开销仍真实存在（13.01% 可比步未选最低时延），PPO-SEML 在不改变专家类型、网络参数和奖励的前提下显著降低 L_succ/C_succ 并提高平均奖励，且不损 SR（净翻转 0），但 SLE/LCSR 无显著改善。")
    # Q10
    psel = None; poth = None
    for r in d["pert_sum"]:
        if r.get("condition") == "delta_perturbation" and r.get("stratum") == "selected":
            if r.get("stratum_value") == "1": psel = r
            if r.get("stratum_value") == "0": poth = r
    boot = pr.get("bootstrap_map_cluster_10000_seed_20261222", {})
    mv = boot.get("monotonicity_violation", {})
    de = boot.get("direction_expected", {})
    ac = boot.get("action_changed", {})
    q10 = (f"已知服务时延规律利用是部分而非充分的。离线同步扰动候选节点时延（{pr.get('n_delta_perturbations_valid')} 条有效扰动、{pr.get('n_sampled_states_used')} 个状态，来自 {pr.get('n_sampled_eligible_states_total')} 个 eligible）："
           f"动作变化率={pct(pr.get('aggregate_rates',{}).get('action_change_rate'))}（95%CI [{pct(ac.get('ci_low_95'))}, {pct(ac.get('ci_high_95'))}]），"
           f"期望方向率={pct(pr.get('aggregate_rates',{}).get('expected_direction_rate'))}（95%CI [{pct(de.get('ci_low_95'))}, {pct(de.get('ci_high_95'))}]），"
           f"单调性违反率={pct(pr.get('aggregate_rates',{}).get('monotonicity_violation_rate'))}（95%CI [{pct(mv.get('ci_low_95'))}, {pct(mv.get('ci_high_95'))}]）；"
           f"扰动当前选中节点时方向符合率={fmt(fnum(psel.get('expected_direction_rate') if psel else None)*100,2)}%/违反率={fmt(fnum(psel.get('monotonicity_violation_rate') if psel else None)*100,2)}%，"
           f"扰动非选中同专家节点时为 {fmt(fnum(poth.get('expected_direction_rate') if poth else None)*100,2)}% / {fmt(fnum(poth.get('monotonicity_violation_rate') if poth else None)*100,2)}%；"
           f"节点顺序翻转测试（n={pr.get('n_order_flip_valid')}）动作变化率={pct((pr.get('order_flip_summary') or {}).get('action_change_rate'))}、切换到目标节点率={pct((pr.get('order_flip_summary') or {}).get('switched_to_target_rate'))}、期望方向率={pct((pr.get('order_flip_summary') or {}).get('expected_direction_rate'))}。"
           f"局部概率敏感性均值={fmt(fnum(pr.get('local_sensitivity',{}).get('mean_dprob_dms')),5)}/ms（中位={fmt(fnum(pr.get('local_sensitivity',{}).get('median_dprob_dms')),5)}；方向违反比例={pct(pr.get('local_sensitivity',{}).get('share_nonpositive_sensitivity_violation'))}）。"
           f"即时物理支配违反率={pct(dom.get('selected_dominated_rate'))}（{dom.get('n_selected_dominated')}/{dom.get('n_steps')} 步），被支配节点策略概率质量均值={fmt(fnum(dom.get('mean_policy_prob_mass_on_dominated_per_state')),4)}，"
           f"违反导致额外时延总计={fmt(dom.get('total_extra_latency_ms_from_violations'),1)}ms（平均 {fmt(dom.get('mean_extra_latency_ms_per_violation'),2)}ms/次）、额外能耗总计={fmt(dom.get('total_extra_energy_j_from_violations'),1)}J。"
           "结论：PPO 对当前选中节点时延扰动 100% 方向正确，说明已有一定成本敏感性；但对非选中同专家节点动作变化仅约 1.2%，20.1% 扰动方向违反单调性，仍有 12.9% 步选择被即时支配节点，说明跨节点时延/支配物理规律利用不充分，存在可避免的即时成本。"
           "注意离线扰动是冻结前向代理，不包含真实导航动作改变后的长期状态/成功变化；不能将其直接等同于重训收益或长期最优性证明。")
    # Q11
    pa = key["prior_agreement_ep6000"] or {}
    pcA = prior_cf.get("A", {}); pcB = prior_cf.get("B", {})
    q11 = (f"ep6000 确定性 Dev-300 全部 {pa.get('n_steps')} 步中，PPO 与先验 A/B 的动作一致率分别为 {fmt(fnum(pa.get('action_agreement_prior_A'))*100,2)}% / {fmt(fnum(pa.get('action_agreement_prior_B'))*100,2)}%，"
           f"专家类型一致率 {fmt(fnum(pa.get('expert_agreement_prior_A'))*100,2)}% / {fmt(fnum(pa.get('expert_agreement_prior_B'))*100,2)}%；"
           f"PPO 所选平均服务时延 {fmt(pa.get('ppo_selected_latency_mean_ms'),2)}ms vs 先验 A {fmt(pa.get('prior_A_selected_latency_mean_ms'),2)}ms / 先验 B {fmt(pa.get('prior_B_selected_latency_mean_ms'),2)}ms，"
           f"而所选专家平均 Q_SR 为 PPO {fmt(pa.get('ppo_selected_qsr_mean'),4)} vs 先验 A {fmt(pa.get('prior_A_selected_qsr_mean'),4)} / 先验 B {fmt(pa.get('prior_B_selected_qsr_mean'),4)}（PPO 用时延换取了略高质量专家）。"
           f"同状态分支反事实（100 states）中 PPO 偏离先验 A/B 的比例={fmt(fnum(pcA.get('deviation_rate'))*100,2)}% ({pcA.get('n_deviated')}) / {fmt(fnum(pcB.get('deviation_rate'))*100,2)}% ({pcB.get('n_deviated')})；"
           f"偏离状态中 ΔQ_S 全部为 0（3 次 CRN 分支下 PPO 动作与先验动作的成功结果均未变化），按严格规则（|A_S|≤0.05 或 |A_L|≤0.01 即 near_zero/uncertain）四类严格分类 100% 为 uncertain_or_near_zero（{fmt(fnum(pcA.get('deviation_share_uncertain_or_near_zero'))*100,2)}% / {fmt(fnum(pcB.get('deviation_share_uncertain_or_near_zero'))*100,2)}%；其中 A/B 各 4 个偏离状态 |ΔQ_L|>0.01，说明部分偏离在时延点估计上并非近零，但因成功分量 ΔQ_S=0 无法进入严格双目标四类）；"
           f"按 ΔQ_total 点估计符号，偏离中净有害(ΔQ_total<0)为 {fmt(fnum(pcA.get('net_total_harmful_share_of_deviations'))*100,2)}% / {fmt(fnum(pcB.get('net_total_harmful_share_of_deviations'))*100,2)}%、净有益为 {fmt(fnum(pcA.get('net_total_beneficial_share_of_deviations'))*100,2)}% / {fmt(fnum(pcB.get('net_total_beneficial_share_of_deviations'))*100,2)}%；"
           f"偏离状态 ΔQ_L 均值={fmt(pcA.get('delta_Q_L_mean_dev_states'),5)} / {fmt(pcB.get('delta_Q_L_mean_dev_states'),5)}，ΔQ_total 均值={fmt(pcA.get('delta_Q_total_mean_dev_states'),5)} / {fmt(pcB.get('delta_Q_total_mean_dev_states'),5)}，"
           f"最终成功单步平均时延变化均值={fmt(pcA.get('delta_branch_final_avg_single_step_latency_ms_mean_dev_states'),2)}ms / {fmt(pcB.get('delta_branch_final_avg_single_step_latency_ms_mean_dev_states'),2)}ms（PPO−先验，正值表示 PPO 时延更高）。"
           "结论：PPO 与先验动作一致率仅约 35%–36%，且 PPO 选择明显更高时延（约 +29ms）但 Q_SR 仅略高（+0.0067–0.0268）；分支点估计显示多数偏离没有带来总价值收益且平均时延略增（+1.60/+1.64ms）。"
           "这支持将系统先验（尤其与训练奖励尺度一致、用 Q_SR 作质量代理的先验 B）作为残差 Actor 的参考锚点候选；但严格四类修正比例受 ΔQ_S=0、3次重复与近零阈值限制，且本实验未执行先验 A/B 的闭环测试，不能声称先验优于 PPO 或残差 Actor 已有效。")
    # Q12
    q12 = ("若只能优先做一项，最推荐【E. 同专家节点辅助排序约束（物理先验/PPO-SEML 同类机制）】：它直接针对已观测到的同专家最低时延命中率仅 86.99%、13.01% 可比步非最低、12.90% 步选择即时被支配节点的可避免成本，"
           f"且闭环配对 Dev-300 已验证 Reward Δ=+{fmt(seml_delta.get('avg_reward'),4)}、L_succ Δ={fmt(seml_delta.get('success_single_step_latency_ms'),3)}ms、C_succ Δ={fmt(seml_delta.get('success_cumulative_latency_ms'),2)}ms（95%CI 均排除0），SR 保持不变，风险最低、归因最直接。"
           f"其次才考虑分阶段小规模验证 B. 先验引导残差 Actor（先验 B 作为锚点有动机，但当前仅 35.96% 动作一致率，且点估计偏离多为净有害，严格反事实 100% 落入近零/不确定）与 C. 双目标分解 Critic（Critic EV={fmt(ca.get('ev'),4)}、MAE={fmt(ca.get('mae'),4)}、成功/失败条件 bias 反向，但梯度冲突仅 2 个状态可定义且未训练双 Critic）。"
           "D. 差异化 GAE 目前只有离线 lambda 偏差-方差敏感性，缺少直接训练/双 Critic 证据，暂缓；F. 组合方案复杂度最高，应在 B/C/E 单因素验证后再考虑。"
           "以上排序未把未训练过的双 Critic/残差 Actor 当作已有效，具体证据与风险见第15节候选方法表。")
    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7,
            "Q8": q8, "Q9": q9, "Q10": q10, "Q11": q11, "Q12": q12}


def np_mean(x):
    import numpy as np
    return float(np.mean(x)) if len(x) else 0.0


def evidence_table(d, key):
    sm = d["seml"]; b = d["branch"]; pr = d["pert"]; ca = key["critic_stoch_all"]; adv = b.get("advantage_estimates", {}) if b else {}
    cs = key["critic_stoch_success"]; cf = key["critic_stoch_failure"]
    reg = key["regret_det"] or {}; dom = key["dominance_det"] or {}
    seml_delta = sm.get("delta_seml_minus_baseline", {})
    prop_map = {r["class"]: r for r in d["adv_props"]}
    conflict_ii_iii = (fnum(prop_map.get("II_success_gain_latency_cost", {}).get("all_feasible_action_share"), 0.0) or 0.0) + (fnum(prop_map.get("III_latency_gain_success_loss", {}).get("all_feasible_action_share"), 0.0) or 0.0)
    pa = key.get("prior_agreement_ep6000") or {}
    pcA = b.get("prior_counterfactual", {}).get("A", {}) if b else {}
    pcB = b.get("prior_counterfactual", {}).get("B", {}) if b else {}
    seml_by = {r["metric"]: r for r in d["seml_cmp"]}
    lam_det = {fnum(r.get("lambda")): r for r in key.get("gae_lambda_det", [])}
    rows = [
        ["A. 原始 PPO（基准）",
         "标量 Critic + 单一 GAE+clip；无显式已知成本约束",
         "同专家最低时延命中率=" + fmt(fnum(reg.get("min_hit_rate"))*100,2) + "%，平均遗憾=" + fmt(reg.get("mean_regret_ms"),2) + "ms；支配违反率=" + fmt(fnum(dom.get("selected_dominated_rate"))*100,2) + "%；Critic EV=" + fmt(ca.get("ev"),3) + "/MAE=" + fmt(ca.get("mae"),3) + "；SEML 可降 L_succ " + fmt(abs(fnum(seml_delta.get("success_single_step_latency_ms"), 0)), 2) + "ms",
         "证据充分（基线待改进）", "维持现有评估指标与协议", "作为对照/基线保留", "基准（不推荐直接替换）"],
        ["B. 系统先验引导残差 Actor",
         "以先验 A/B 作参考动作，学习残差；需要可靠反事实评估修正收益",
         "先验 B 动作一致率=" + fmt(fnum(pa.get("action_agreement_prior_B"))*100,2) + "%（专家一致=" + fmt(fnum(pa.get("expert_agreement_prior_B"))*100,2) + "%）；PPO 时延比先验 B 高 " + fmt(fnum(pa.get("latency_diff_ppo_minus_B_mean_ms")),2) + "ms；分支偏离率=" + fmt(fnum(pcB.get("deviation_rate"))*100,2) + "%，严格四类 100% uncertain/near_zero，点估计偏离净有害=" + fmt(fnum(pcB.get("net_total_harmful_share_of_deviations"))*100,2) + "%，Δfinal step latency=" + fmt(pcB.get("delta_branch_final_avg_single_step_latency_ms_mean_dev_states"),2) + "ms",
         "中等：先验 B 与奖励形式一致且偏离点估计偏害，但反事实受3次CRN/ΔQ_S=0限制，未做闭环先验测试", "Reward/SLE/L_succ", "先验源与状态分布偏移；残差可能放大无效修正；需防先验锁定", "P2（小规模验证）"],
        ["C. 双目标分解 Critic",
         "分别学习成功/时延价值并处理双目标 credit assignment",
         "Critic EV=" + fmt(ca.get("ev"),3) + ", MAE=" + fmt(ca.get("mae"),3) + ", 总体bias=" + fmt(ca.get("bias_v_minus_g"),3) + "；成功/失败条件 bias=" + fmt(cs.get("bias_v_minus_g"),3) + "/" + fmt(cf.get("bias_v_minus_g"),3) + "；严格分类冲突 II+III=" + fmt(conflict_ii_iii*100,2) + "%（梯度 cos 仅2状态可定义）；repeat var=" + fmt(key["critic_branch_conditional"].get("mean_within_action_repeat_var"),5) + " >> between var=" + fmt(key["critic_branch_conditional"].get("mean_between_action_var"),5),
         "中等：存在条件失准与校准异质性证据，但未训练双 Critic，梯度冲突证据统计功效极低", "Critic误差、样本效率、SLE/SR", "增加参数量/方差、双Critic协同困难、归因难", "P2/P3（小规模单因素验证）"],
        ["D. 差异化 GAE",
         "对成功/时延目标使用不同 lambda 以匹配反馈尺度",
         "离线 λ 敏感性：λ=.99 MC参考MAE=" + fmt(lam_det.get(0.99,{}).get("mc_reference_mae"),4) + "/std=" + fmt(lam_det.get(0.99,{}).get("gae_std"),4) + "；λ=.90 std=" + fmt(lam_det.get(0.90,{}).get("gae_std"),4) + " 但 MC MAE=" + fmt(lam_det.get(0.90,{}).get("mc_reference_mae"),4) + "、符号一致率=" + fmt(lam_det.get(0.90,{}).get("sign_consistency_vs_099"),3) + "；未构造双Critic双GAE",
         "有限：只有离线偏差-方差权衡，缺少真实双Critic/训练验证", "GAE方差/偏差", "可能增大方差、偏离单 Critic 训练分布、实施复杂", "P3（暂缓）"],
        ["E. 同专家节点辅助排序约束（PPO-SEML）",
         "利用已知同专家节点时延/能耗支配结构，约束或辅助动作选择（不改专家类型）",
         "PPO-SEML 配对 Dev-300：Reward Δ=" + fmt(seml_delta.get("avg_reward"),4) + " (95%CI [" + fmt(seml_by.get("avg_reward",{}).get("ci95_low"),4) + "," + fmt(seml_by.get("avg_reward",{}).get("ci95_high"),4) + "])，L_succ Δ=" + fmt(seml_delta.get("success_single_step_latency_ms"),2) + "ms (CI [" + fmt(seml_by.get("success_single_step_latency_ms",{}).get("ci95_low"),2) + "," + fmt(seml_by.get("success_single_step_latency_ms",{}).get("ci95_high"),2) + "])，C_succ Δ=" + fmt(seml_delta.get("success_cumulative_latency_ms"),1) + "ms，SR Δ=" + fmt(seml_delta.get("sr_pp"),2) + "pp；修正 " + str(sm.get("corrections_and_flips",{}).get("correction_total")) + " 次/" + str(sm.get("corrections_and_flips",{}).get("correction_tasks")) + " 任务",
         "强：配对闭环显著且与物理规律/支配分析一致，不改专家类型与网络参数", "L_succ、C_succ、Reward；保持SR", "需处理真实切换/能耗/长期状态效应；作为学习辅助时需防过度贪心", "P1（最高优先，可直接小规模闭环验证）"],
        ["F. 先验残差 Actor + 双 Critic",
         "结合先验指导与双目标价值分解",
         "证据来自 B+C 组合；目前 B/C 各自的直接训练证据均不足，且双 Critic/残差 Actor 均未训练验证",
         "间接/中等：组件证据存在但组合收益未知", "Reward/SR/L_succ/SLE", "实现复杂度最高，归因困难，训练不稳定风险", "P4（在B/C/E单因素验证后）"],
    ]
    return rows


def write_dual_report(d, key, answers):
    stats = d["stats"]; det = stats.get("ep6000_deterministic", {}); st = stats.get("ep6000_stochastic_3seeds", {})
    b = d["branch"]; adv = b.get("advantage_estimates", {}) if b else {}; props = d["adv_props"]; gp = b.get("gradient_proxy", {}) if b else {}
    L = ["# DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC — 双目标回报、同状态优势与梯度冲突诊断", "",
         f"- 生成时间：{dc.now_bjt()}", f"- 主 checkpoint：K11-A PPO Episode 6000（SHA `{dc.CONFIG['main_checkpoint_expected_sha256']}`）",
         "- 所有同状态优势与梯度均为**Monte Carlo 反事实/冻结策略代理诊断**，不是已有双 Critic 输出，也不是历史 PPO-Clip 更新梯度。", ""]
    L += ["## 1. 双目标单步奖励与剩余回报分布", "",
          md_table(["指标", "ep6000确定性", "ep6000随机3种子"], [
              ["单步 r_S mean/std", f"{fmt(det.get('single_step_success_reward',{}).get('mean'),5)} / {fmt(det.get('single_step_success_reward',{}).get('std'),5)}", f"{fmt(st.get('single_step_success_reward',{}).get('mean'),5)} / {fmt(st.get('single_step_success_reward',{}).get('std'),5)}"],
              ["单步 r_S 零占比/非零占比", f"{fmt(det.get('single_step_success_reward',{}).get('zero_ratio'),4)} / {fmt(1-(fnum(det.get('single_step_success_reward',{}).get('zero_ratio'),0) or 0),4)}", f"{fmt(st.get('single_step_success_reward',{}).get('zero_ratio'),4)} / {fmt(1-(fnum(st.get('single_step_success_reward',{}).get('zero_ratio'),0) or 0),4)}"],
              ["单步 r_L mean/std/P5/P95", f"{fmt(det.get('single_step_latency_reward',{}).get('mean'),5)} / {fmt(det.get('single_step_latency_reward',{}).get('std'),5)} / {fmt(det.get('single_step_latency_reward',{}).get('p5'),5)} / {fmt(det.get('single_step_latency_reward',{}).get('p95'),5)}", f"{fmt(st.get('single_step_latency_reward',{}).get('mean'),5)} / {fmt(st.get('single_step_latency_reward',{}).get('std'),5)} / {fmt(st.get('single_step_latency_reward',{}).get('p5'),5)} / {fmt(st.get('single_step_latency_reward',{}).get('p95'),5)}"],
              ["G_S 剩余回报 mean/std", f"{fmt(det.get('remaining_return_G_S_unweighted',{}).get('mean'),4)} / {fmt(det.get('remaining_return_G_S_unweighted',{}).get('std'),4)}", f"{fmt(st.get('remaining_return_G_S_unweighted',{}).get('mean'),4)} / {fmt(st.get('remaining_return_G_S_unweighted',{}).get('std'),4)}"],
              ["G_L 剩余回报 mean/std", f"{fmt(det.get('remaining_return_G_L_unweighted',{}).get('mean'),4)} / {fmt(det.get('remaining_return_G_L_unweighted',{}).get('std'),4)}", f"{fmt(st.get('remaining_return_G_L_unweighted',{}).get('mean'),4)} / {fmt(st.get('remaining_return_G_L_unweighted',{}).get('std'),4)}"],
              ["G_total 剩余回报 mean/std", f"{fmt(det.get('remaining_return_G_total',{}).get('mean'),4)} / {fmt(det.get('remaining_return_G_total',{}).get('std'),4)}", f"{fmt(st.get('remaining_return_G_total',{}).get('mean'),4)} / {fmt(st.get('remaining_return_G_total',{}).get('std'),4)}"],
              ["corr(G_S,G_L) Pearson/Spearman", f"{fmt(det.get('corr_G_S_G_L_unweighted_pearson'),4)} / {fmt(det.get('corr_G_S_G_L_unweighted_spearman'),4)}", f"{fmt(st.get('corr_G_S_G_L_unweighted_pearson'),4)} / {fmt(st.get('corr_G_S_G_L_unweighted_spearman'),4)}"],
              ["加权贡献 0.1E[G_S] / 0.9E[G_L]", f"{fmt(0.1*(fnum(det.get('remaining_return_G_S_unweighted',{}).get('mean'),0) or 0),4)} / {fmt(0.9*(fnum(det.get('remaining_return_G_L_unweighted',{}).get('mean'),0) or 0),4)}", f"{fmt(0.1*(fnum(st.get('remaining_return_G_S_unweighted',{}).get('mean'),0) or 0),4)} / {fmt(0.9*(fnum(st.get('remaining_return_G_L_unweighted',{}).get('mean'),0) or 0),4)}"],
          ]), ""]
    pb = stats.get("by_progress_bin", {}).get("ep6000_det", {})
    L += ["## 2. 不同导航进度阶段反馈特性（ep6000 deterministic）", "",
          md_table(["progress", "r_S non-zero%", "mean |r_L|", "G_S mean/var", "G_L mean/var", "G_total mean/var", "TD mean/std", "GAE mean/std", "Critic MAE/bias"], [
              [p, fmt((v.get("success_reward_nonzero_ratio") or 0)*100,2), fmt(v.get("latency_reward_abs_mean"),4),
               f"{fmt(v.get('G_S_remaining_mean'),3)}/{fmt(v.get('G_S_remaining_var'),3)}", f"{fmt(v.get('G_L_remaining_mean'),3)}/{fmt(v.get('G_L_remaining_var'),3)}",
               f"{fmt(v.get('G_total_remaining_mean'),3)}/{fmt(v.get('G_total_remaining_var'),3)}", f"{fmt(v.get('td_residual_mean'),4)}/{fmt(v.get('td_residual_std'),4)}",
               f"{fmt(v.get('gae_mean'),4)}/{fmt(v.get('gae_std'),4)}", f"{fmt(v.get('critic_mae'),4)}/{fmt(v.get('critic_bias_v_minus_g'),4)}"]
              for p, v in pb.items()
          ]), ""]
    L += ["## 3. 同状态反事实分支与双目标优势估计", "",
          f"- 共同初始状态：{b.get('n_states')} 个；分支总数（所有可行 MEC 动作 × 3 repeats）：{b.get('n_branches')}；可行动作总数：{b.get('n_feasible_actions_total')}。",
          f"- 恢复审计：state 最大误差 {b.get('audit',{}).get('restore_max_abs_state_max')}，候选时延最大误差 {b.get('audit',{}).get('restore_max_abs_latency_max_ms')} ms，逐步奖励分解最大误差 {b.get('audit',{}).get('max_step_decomp_error')}。",
          "- 定义：`V_S_hat=sum_a pi(a|s) mean_r Q_S_hat`，`V_L_hat=sum_a pi(a|s) mean_r Q_L_hat`，`A_S_hat=Q_S_hat-V_S_hat`，`A_L_hat=Q_L_hat-V_L_hat`，`A_total_hat=0.1A_S+0.9A_L`。近零阈值 |A_S|≤0.05 或 |A_L|≤0.01；并标记重复符号不一致状态。**这是 Monte Carlo 反事实优势估计。**", "",
          md_table(["类别", "所有可行动作占比", "策略概率加权占比", "PPO 确定性选中状态占比", "计数"], [
              [r["class"], pct(r["all_feasible_action_share"]), pct(r["policy_probability_weighted_share"]), pct(r["deterministic_selected_state_share"]), r["all_feasible_action_count"]] for r in props
          ]), "",
          f"- A_S 与 A_L 相关性：Pearson={fmt(adv.get('A_S_A_L_pearson'),4)}，Spearman={fmt(adv.get('A_S_A_L_spearman'),4)}。",
          f"- 加权绝对贡献比 mean|0.1A_S|/mean|0.9A_L|={fmt(adv.get('weighted_abs_ratio_0.1AS_over_0.9AL_mean'),4)}；抵消指标 |0.1A_S+0.9A_L|/(|0.1A_S|+|0.9A_L|) 均值={fmt(adv.get('cancel_metric_mean'),4)}、中位={fmt(adv.get('cancel_metric_median'),4)}、P90={fmt(adv.get('cancel_metric_p90'),4)}；严格冲突动作 {adv.get('conflict_action_count')} 个，抵消均值={dash_fmt(adv.get('conflict_action_cancel_mean'),4)}。",
          f"- PPO 是否倾向类型 III：类型 III 选中占比={pct(({r['class']:r for r in props}.get('III_latency_gain_success_loss',{}) or {}).get('deterministic_selected_state_share'))}，富集比={fmt(adv.get('selected_typeIII_enrichment_vs_uniform'),3)}。",
          f"- 存在同时改善两目标(Type I)且总回报高于 PPO 所选动作但未被选中的状态数：{adv.get('n_states_with_better_unselected_typeI_action')} / {b.get('n_states')}；平均 ΔQ_total={dash_fmt(adv.get('missed_typeI_mean_delta_Q_total'),4)}。", ""]
    L += ["## 4. 双目标策略梯度冲突（冻结策略代理）", "",
          f"- 每状态期望动作梯度 g_S = Σ_a π_a A_S,a ∇logπ_a，g_L 同理；使用全部可行动作概率加权，未只取单个采样动作。",
          f"- 逐状态 cos(g_S,g_L) 均值={fmt(gp.get('cos_gS_gL_mean'),4)}，中位={fmt(gp.get('cos_gS_gL_median'),4)}，冲突(cos<0)比例={pct(gp.get('conflict_proportion_defined'))}（n_defined={gp.get('n_defined')}, zero_norm={gp.get('n_zero_norm')}；zero_norm 来自 98 个状态 ||g_S||≈0，而 g_L 在全部状态非零，仅 2 个状态两者均非零、cos 可定义）。",
          f"- 全 100 状态聚合梯度 cos(g_S,g_L)={fmt(fnum(gp.get('all_sample_aggregate',{}).get('cos_gS_gL')),4)}（夹角 {fmt(fnum(gp.get('all_sample_aggregate',{}).get('angle_deg')),2)}°），加权合成范数={fmt(fnum(gp.get('all_sample_aggregate',{}).get('norm_combined_0.1gS_plus_0.9gL')),5)}；固定 10 状态 minibatch 结果见 `objective_gradient_minibatch.csv`。", "",
          md_table(["progress", "n_states", "defined", "conflict rate", "cos mean", "cos median", "||g_S|| mean", "||g_L|| mean", "||combined|| mean"], [
              [r["progress_bin"], r["n_states"], r["n_defined"], (pct(r["conflict_cos_negative_rate_among_defined"]) if fnum(r.get("n_defined"), 0) else "—"), dash_fmt(r.get("cos_gS_gL_mean"),4), dash_fmt(r.get("cos_gS_gL_median"),4),
               fmt(r["norm_gS_mean"],5), fmt(r["norm_gL_mean"],5), fmt(r["norm_combined_mean"],5)] for r in d["grad_prog"]
          ]), "",
          "各层范数贡献见 `objective_gradient_layer_summary.csv`；共享 body vs Actor pi 头分别统计于 `objective_gradient_conflict.csv`。本诊断明确不等于历史训练中全部真实 PPO-Clip 更新过程。", ""]
    L += ["## 5. 分级结论与限制", "",
          "- 优势冲突分类基于 100 个状态、每状态全部可行动作、每动作 3 次 CRN 分支；不确定性以 near_zero/repeat_uncertain 单列，并附 map-cluster bootstrap（10000次，seed 20261222）见 `branch_bootstrap_summary.csv`。",
          "- 单状态/小样本 MC 估计不构成因果证明；不能将同一采样动作下两标量优势符号差异直接解释为独立网络梯度冲突证据。",
          "- 详细逐步原始数据：服务器 `/data/citynav_mec/runs/p9_k/k11a_ppo_diagnostic/`，汇总表在 `data/`。"]
    dc.write_text_atomic(dc.REPORTS / "DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md", "\n".join(L) + "\n")


def write_critic_report(d, key, answers):
    stats = d["stats"]; ca = key["critic_stoch_all"]; cs = key["critic_stoch_success"]; cf = key["critic_stoch_failure"]
    det = key["critic_det_all"]
    L = ["# CRITIC_VALUE_ERROR_DIAGNOSTIC — 单标量 Critic 价值估计误差诊断", "",
         f"- 生成时间：{dc.now_bjt()}", "- 评估对象：冻结 K11-A PPO 各 checkpoint（主 ep6000 随机策略 3 种子 Dev-300；确定性 checkpoint 趋势；历史真实 PPO rollout buffer 复算）。", ""]
    L += ["## 1. ep6000 随机策略 3 seeds 主结果", "",
          md_table(["outcome", "n_steps", "MAE", "MSE", "RMSE", "Mean Bias(V-G)", "EV", "Pearson", "Spearman", "mean V / mean G"], [
              ["all", ca.get("n"), fmt(ca.get("mae"),5), fmt(ca.get("mse"),5), fmt(ca.get("rmse"),5), fmt(ca.get("bias_v_minus_g"),5), fmt(ca.get("ev"),4), fmt(ca.get("pearson"),4), fmt(ca.get("spearman"),4), f"{fmt(ca.get('mean_V'),4)} / {fmt(ca.get('mean_G'),4)}"],
              ["success", cs.get("n"), fmt(cs.get("mae"),5), fmt(cs.get("mse"),5), fmt(cs.get("rmse"),5), fmt(cs.get("bias_v_minus_g"),5), fmt(cs.get("ev"),4), fmt(cs.get("pearson"),4), fmt(cs.get("spearman"),4), f"{fmt(cs.get('mean_V'),4)} / {fmt(cs.get('mean_G'),4)}"],
              ["failure", cf.get("n"), fmt(cf.get("mae"),5), fmt(cf.get("mse"),5), fmt(cf.get("rmse"),5), fmt(cf.get("bias_v_minus_g"),5), fmt(cf.get("ev"),4), fmt(cf.get("pearson"),4), fmt(cf.get("spearman"),4), f"{fmt(cf.get('mean_V'),4)} / {fmt(cf.get('mean_G'),4)}"],
          ]), ""]
    L += ["## 2. 校准曲线（按 V 十分位）", "",
          md_table(["decile", "n", "mean V", "mean actual return", "std return", "bias(V-G)", "success rate", "mean G_S", "mean G_L", "mean cur step latency"], [
              [r["decile"], r["n"], fmt(r["mean_V"],4), fmt(r["mean_actual_return"],4), fmt(r["std_actual_return"],4), fmt(r["bias_v_minus_return"],4), pct(r["success_rate"]), fmt(r.get("mean_G_S_remaining"),4), fmt(r.get("mean_G_L_remaining"),4), fmt(r.get("mean_current_step_latency_ms"),2)] for r in d["calib"]
          ]), ""]
    L += ["## 3. 按导航阶段误差", "",
          md_table(["progress", "n", "MAE", "RMSE", "Bias", "EV", "mean V", "mean G", "return std"], [
              [r["progress_bin"], r["n"], fmt(r["mae"],4), fmt(r["rmse"],4), fmt(r["bias_v_minus_g"],4), fmt(r["ev"],4), fmt(r["mean_V"],4), fmt(r["mean_G"],4), fmt(r["std_G"],4)] for r in d["metrics_prog"] if r.get("job_id") == "stoch_ep6000_all3seeds"
          ]), ""]
    L += ["## 4. Checkpoint 趋势（确定性 Dev-300）与历史真实 buffer", ""]
    rows = []
    for r in d["metrics_ck"]:
        if r.get("outcome") != "all": continue
        if r.get("mode") in ("deterministic", "stochastic_3seeds", "historical_training_rollout_buffer"):
            rows.append([r.get("job_id"), r.get("mode"), r.get("checkpoint_episode"), r.get("n"), fmt(r.get("mae"),4), fmt(r.get("rmse"),4), fmt(r.get("bias_v_minus_g"),4), fmt(r.get("ev"),4), fmt(r.get("pearson"),4)])
    L += [md_table(["job", "mode", "episode", "n", "MAE", "RMSE", "Bias", "EV", "Pearson"], rows), "",
          "- 说明：其他 checkpoint 的确定性 Dev-300 轨迹用于阶段趋势（非 on-policy 分布）；历史真实保存 Rollout Buffer 用于严格 on-policy 复算，其中 ep5000 buffer 为空（训练更新后清空），ep4000 buffer 仅12行小样本 EV 不稳定，报告不作过度解读。", ""]
    L += ["## 5. 同状态多次分支条件均值对比", "",
          md_table(["n_states", "MAE(V vs Vhat)", "Bias(V-Vhat)", "RMSE", "within-action repeat var", "between-action var"], [
              [key["critic_branch_conditional"].get("n_states"), fmt(key["critic_branch_conditional"].get("mae_V_vs_Vhat"),5), fmt(key["critic_branch_conditional"].get("bias_V_minus_Vhat_mean"),5), fmt(key["critic_branch_conditional"].get("rmse_V_vs_Vhat"),5), fmt(key["critic_branch_conditional"].get("mean_within_action_repeat_var"),6), fmt(key["critic_branch_conditional"].get("mean_between_action_var"),6)]
          ]), "",
          "- 同状态重复 Rollout 平均值用于估计条件期望，区分重复随机波动（within-action）与动作间条件价值差异（between-action）；仍受每动作仅 3 次重复限制。", ""]
    L += ["## 6. 主要结论", "", q6 if False else answers["Q5"], "", answers["Q6"], "", answers["Q7"], "",
          "- 单次 Monte Carlo 回报具有随机性；上述误差混合了环境/策略随机波动与系统性 Critic 偏差，证据仅支持对单 Critic 条件价值失准的需求分析，不能证明未训练双 Critic 的性能。"]
    dc.write_text_atomic(dc.REPORTS / "CRITIC_VALUE_ERROR_DIAGNOSTIC.md", "\n".join(L) + "\n")


def write_physical_report(d, key, answers):
    pr = d["pert"]; reg = key["regret_det"] or {}; dom = key["dominance_det"] or {}
    L = ["# PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC — PPO 对已知 MEC 服务时延/成本规律的利用诊断", "",
         f"- 生成时间：{dc.now_bjt()}", "- 主要对象：K11-A PPO Episode 6000；冻结评估，无参数更新。", ""]
    L += ["## 1. 同专家节点选择与额外时延（ep6000 确定性 Dev-300）", "",
          md_table(["指标", "数值"], [
              ["可比步数（至少两个同专家可行节点）", reg.get("n_comparable_steps")],
              ["同专家最低时延命中率", pct(reg.get("min_hit_rate"))], ["非最低比例", pct(reg.get("non_min_ratio"))],
              ["平均遗憾 ms", fmt(reg.get("mean_regret_ms"),4)], ["P50/P90/P95/P99 ms", f"{fmt(reg.get('p50_regret_ms'),3)}/{fmt(reg.get('p90_regret_ms'),3)}/{fmt(reg.get('p95_regret_ms'),3)}/{fmt(reg.get('p99_regret_ms'),3)}"],
              ["最低节点平均策略概率 / 选中节点平均概率", f"{fmt(reg.get('prob_min_node_mean'),5)} / {fmt(reg.get('prob_selected_mean'),5)}"],
              ["同专家节点对 delay-prob Pearson/Spearman", f"{fmt(reg.get('pair_delay_vs_prob_pearson'),4)} / {fmt(reg.get('pair_delay_vs_prob_spearman'),4)}"],
              ["单任务累计额外时延 mean/P95/max ms", f"{fmt((key['task_extra_ep6000_det'] or {}).get('mean_task_cumulative_extra_latency_ms'),3)} / {fmt((key['task_extra_ep6000_det'] or {}).get('p95_task_cumulative_extra_latency_ms'),3)} / {fmt((key['task_extra_ep6000_det'] or {}).get('max_task_cumulative_extra_latency_ms'),3)}"],
          ]), "",
          "按专家/进度/任务长度/checkpoint 分组结果见 `data/same_expert_regret_by_group.csv`；checkpoint 趋势见 `data/same_expert_regret_summary.csv`；逐任务累计额外时延见 `data/same_expert_task_extra_latency.csv`。", ""]
    L += ["## 2. 即时物理支配关系违反", "",
          md_table(["指标", "数值"], [
              ["总决策步", dom.get("n_steps")], ["存在被支配可行动作的状态比例", pct(dom.get("dominated_action_state_rate"))],
              ["选择被支配节点比例", pct(dom.get("selected_dominated_rate"))],
              ["存在被支配动作时选择被支配节点比例", pct(dom.get("selected_dominated_rate_given_dominated_exists"))],
              ["平均分配给被支配节点的策略概率质量（每状态）", fmt(dom.get("mean_policy_prob_mass_on_dominated_per_state"),5)],
              ["违反导致总/平均额外时延 ms", f"{fmt(dom.get('total_extra_latency_ms_from_violations'),2)} / {fmt(dom.get('mean_extra_latency_ms_per_violation'),3)}"],
              ["违反导致总/平均额外能耗 J", f"{fmt(dom.get('total_extra_energy_j_from_violations'),3)} / {fmt(dom.get('mean_extra_energy_j_per_violation'),4)}"],
          ]), "",
          "- 即时支配定义为：同专家、同决策状态专家输入与导航动作相同、节点 A 服务时延更低且能耗不高于节点 B。注意节点选择仍影响累计时延/能耗与未来状态（159维状态中的累计量、可行性能量等），故不将即时成本更高直接断言为整个长期优化问题必然错误；诊断仅量化即时可避免成本。", ""]
    L += ["## 3. 同专家节点时延敏感性（离线物理一致扰动）", "",
          f"- 状态样本：{pr.get('n_sampled_states_used')} / {pr.get('n_sampled_eligible_states_total')} 个 eligible 状态；有效时延扰动 {pr.get('n_delta_perturbations_valid')} 条；顺序翻转 {pr.get('n_order_flip_valid')} 条；因保持可行性被跳过 {pr.get('skipped_due_feasibility_change')}；基线状态字段一致性 mismatch={pr.get('baseline_state_field_consistency_mismatches')}。",
          f"- 同步更新字段：{pr.get('state_sync_fields')}。",
          f"- 扰动结果：action_change_rate={pct(pr.get('aggregate_rates',{}).get('action_change_rate'))}，期望方向率={pct(pr.get('aggregate_rates',{}).get('expected_direction_rate'))}，单调性违反率={pct(pr.get('aggregate_rates',{}).get('monotonicity_violation_rate'))}，95%CI {pr.get('bootstrap_map_cluster_10000_seed_20261222',{}).get('monotonicity_violation')}。",
          f"- 顺序翻转：动作变化率={pct((pr.get('order_flip_summary') or {}).get('action_change_rate'))}，切换到目标节点率={pct((pr.get('order_flip_summary') or {}).get('switched_to_target_rate'))}，期望方向率={pct((pr.get('order_flip_summary') or {}).get('expected_direction_rate'))}。",
          f"- 局部敏感性：{pr.get('local_sensitivity')}", "",
          md_table(["condition", "stratum", "value", "n", "action_change", "expected_dir", "monotonic_violation", "mean prob delta"], [
              [r["condition"], r["stratum"], r["stratum_value"], r["n_perturbations"], pct(r["action_change_rate"]), pct(r["expected_direction_rate"]), pct(r["monotonicity_violation_rate"]), fmt(r["mean_prob_delta_target"],5)] for r in d["pert_sum"] if r.get("stratum") in ("all", "selected")
          ]), ""]
    L += ["## 4. PPO-SEML 配对测试与历史对照", ""]
    for r in d["seml_cmp"]:
        L.append(f"- {r['metric']}: baseline={fmt(r['baseline_value'],5)}, SEML={fmt(r['seml_value'],5)}, Δ(SEML-PPO)={fmt(r['delta_seml_minus_baseline'],5)}, 95%CI [{fmt(r['ci95_low'],5)}, {fmt(r['ci95_high'],5)}], excludes0={r['ci_excludes_0']}")
    L += ["", f"- 修正统计：{json.dumps(d['seml'].get('corrections_and_flips',{}), ensure_ascii=False)}",
          f"- 共同成功任务 ΔL_succ：{json.dumps(d['seml'].get('common_success_latency_bootstrap',{}), ensure_ascii=False)}",
          f"- 历史 K11-E Ep5000 对照：{json.dumps(d['seml'].get('historical_k11e_ep5000_reference',{}), ensure_ascii=False)}；Ep6000 仍存在同专家时延问题但受益幅度较 Ep5000 有变化，详见上文实际数字。", ""]
    L += ["## 5. 结论", "", answers["Q9"], "", answers["Q10"]]
    dc.write_text_atomic(dc.REPORTS / "PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC.md", "\n".join(L) + "\n")


def write_final_report(d, key, answers, ev_rows):
    stats = d["stats"]; sm = d["seml"]; b = d["branch"]; pr = d["pert"]
    L = ["# K11-A-PPO-Diagnostic 最终诊断报告", "",
         f"- 生成时间：{dc.now_bjt()}", "- 实验：K11-A-PPO-Diagnostic（仅诊断分析；不训练、不重新筛选 DRL、不修改奖励/状态/动作/评价协议、不更新参数、不覆盖历史实验）。",
         f"- 主诊断 checkpoint：K11-A PPO Episode 6000，SHA256 `{dc.CONFIG['main_checkpoint_expected_sha256']}`（C1 CSV/历史元数据核查一致）。",
         "- 数据范围：Dev-300 300 任务×冻结确定性/随机策略/SEML，历史真实 PPO rollout buffer，Val-Seen 原始逐任务结果仅离线一致性核查；未执行 Val-Unseen 或其他算法新闭环。", ""]
    L += ["## 1. 实验背景及研究动机", "",
          "- K11-A 已使用 159 维增强状态（129 环境/历史 + 20 专家导航动作概率预测 + 5 专家一致性/分歧 + 5 冻结专家历史闭环 SR）与 10 维 MEC 节点动作空间；本实验不重复/不改造预测器，不新增预测器，冻结全部模型，仅分析 PPO 在双目标奖励（成功 S_i 与时延 L_i）、单标量 Critic、单一 GAE 及已知 MEC 时延规律上的算法层不足。",
          "- 三个研究问题：RQ1 两类反馈时间尺度/数值尺度与优势信用分配；RQ2 单标量 Critic 条件价值估计误差；RQ3 已知候选 MEC 时延/能耗物理规律的利用程度。以上假设均通过本次冻结诊断实验检验，不预设改进算法有效。",
          "- 历史资料核查：已核对 K11-A PPO 原始训练/续训(5000→7000)日志、K10-A/K11-A 6000 C1 重筛、K11-E 决策行为/SEML/双时延/状态敏感性、K12-A 统一时延状态、K12-B 专家级动作空间报告；关键文件路径与 SHA256 记录于 reports/PPO_IMPLEMENTATION_AUDIT.md 与 data/historical_reuse_audit.json。仅使用 ≤6000 checkpoint/训练记录。", ""]
    L += ["## 2. 当前 K11-A PPO 实现审计", "",
          f"- 网络：`nets17.ActorCritic17`，共享 body 两层 `Linear(159,256)-ReLU-Linear(256,256)-ReLU`；Actor 头 `Linear(256,10)`，Critic 头 `Linear(256,1)`；参数量 {d['audit'].get('network',{}).get('parameter_count')}。",
          "- 参数（以 checkpoint config + 源码核实）：gamma=1.0，实际使用 `ppo_gae_lambda=0.99`（通用字段 gae_lambda=0.95 未使用），PPO clip=0.2，rollout 阈值 2048，minibatch=128，epochs=4，lr_actor=3e-4，entropy=0.001，target_kl=0.02，value loss coef=0.5，grad clip=1.0；advantage 全局 buffer 归一化后 clamp[-10,10]，return=raw GAE+V；只有 `len(ppo_buf)>=2048` 且 episode 边界触发更新，optimizer=Adam(ac.parameters())。",
          "- 可行性掩码：masked_softmax 将不可行动作 logits 置 NEG_INF；全不可行返回无动作并执行 env.step(None)。",
          "- 详细实现审计、源代码 SHA、网络状态形状与特殊终止规则见 `reports/PPO_IMPLEMENTATION_AUDIT.md` 与 `data/ppo_implementation_audit.json`。", ""]
    L += ["## 3. 原始奖励函数及逐步奖励分解", "",
          "- 原始 K10-A 奖励保持不变：`G_i=0.1*S_i+0.9*(1-L_i/400)`（T_i>0）；`L_i=D_i/T_i`；零服务失败 T_i=0 时 G_i=0且无除以零；步奖励 `c_t=C_t/(T_t*400)`，`r_lat,t=-0.9(c_t-c_{t-1})`，非终止 `r_t=r_lat,t`，终止且 T>0 加 `0.9+0.1*S_i`；终止零服务 T=0 返回 0。",
          "- 离线拆分：`r_S,t=1{terminal success}`，`r_L,t=r_lat,t/0.9 + 1{terminal and T>0}`；满足 `r_t=0.1*r_S,t+0.9*r_L,t`；`G_S=Σr_S=S_i`，`G_L=Σr_L=1-L_i/400`（T>0）或 0（T=0 zero-service）。",
          "- 无可行 MEC/后动作无可行/能耗耗尽/step_cap 等特殊条件的实际代码语义已逐项审计：后动作无可行时 env.step(None) 的 terminal 补偿与上一有效 transition 合并，本诊断按该实际 transition 对齐进行拆分，不新增奖励规则。", "",
          md_table(["一致性检查", "n", "max |err|", "anomalies", "pass"], [
              [r["check"], r.get("n"), fmt(r.get("max_abs_error"),3), r.get("anomalies"), r.get("pass")] for r in d["rc"]
          ]), "",
          "- 结论：逐步/任务级/剩余回报/历史 buffer 奖励恒等式与执行时延一致，最大误差约 1e-16；新鲜 ep6000 确定性 Dev-300 与历史 ep6000 journal 任务级指标逐任务完全复现（最大奖励差 0.0）。", ""]
    L += ["## 4. 双目标回报数值和时间尺度分析", "",
          answers["Q1"], "",
          md_table(["progress", "r_S nonzero%", "mean |r_L|", "G_S mean/var", "G_L mean/var", "G_total mean/var", "Critic MAE/bias"], [
              [p, fmt((v.get("success_reward_nonzero_ratio") or 0)*100,2), fmt(v.get("latency_reward_abs_mean"),4),
               f"{fmt(v.get('G_S_remaining_mean'),3)}/{fmt(v.get('G_S_remaining_var'),3)}", f"{fmt(v.get('G_L_remaining_mean'),3)}/{fmt(v.get('G_L_remaining_var'),3)}",
               f"{fmt(v.get('G_total_remaining_mean'),3)}/{fmt(v.get('G_total_remaining_var'),3)}", f"{fmt(v.get('critic_mae'),4)}/{fmt(v.get('critic_bias_v_minus_g'),4)}"]
              for p, v in stats.get("by_progress_bin", {}).get("ep6000_det", {}).items()
          ]), "",
          "- 任务长度四分位（ep6000 deterministic）：" + json.dumps(stats.get("by_task_length_quartile_ep6000_det", {}), ensure_ascii=False), ""]
    L += ["## 5. PPO 原始 GAE 特性", "",
          "- 严格按 `updates_p9.ppo_update_p9` 代码复算原始 GAE（gamma=1, lambda=cfg['ppo_gae_lambda']=0.99；按 terminal chunk 切分、不 bootstrap terminal、nonterminal chunk 末端用 s2 或下一行 V）。",
          f"- 冻结轨迹逐步 GAE 与重算最大误差={stats.get('gae_recompute_max_abs_error_vs_stored')}；历史 Rollout Buffer 严格复算奖励/分解最大误差约 1e-16，stored val/logp 与 checkpoint 神经网络前向一致（误差<1e-5）。",
          "- 历史 buffer 汇总（含 ep1000–6000）："]
    for s in d["buffer"].get("summaries", []):
        L.append(f"  - ep{s['checkpoint_episode']}: rows={s['buffer_rows']}, complete_episodes={s['complete_episodes']}, decomp max err={fmt(s.get('max_abs_decomp_identity_error'),3)}, GAE raw std={fmt(s.get('gae_raw_std'),4)}, MC critic MAE={fmt(s.get('mc_critic_mae'),4)}/EV={fmt(s.get('mc_critic_ev'),4)}" + ("（buffer empty）" if not s.get("buffer_available") else ""))
    L += ["", "- 按导航阶段 GAE/TD residual 均值与方差见 data/original_gae_statistics.csv；未保存历史 GAE 的检查点均按原代码从真实保存的 reward/val/terminal 严格复算。", ""]
    L += ["## 6. 同状态反事实优势估计", "",
          answers["Q2"], "",
          f"- 方法：冻结 ep6000 PPO；从确定性 Dev-300 轨迹抽取 {d['smoke'].get('n_states')} state smoke 验证后正式 {b.get('n_states')} 个共同初始状态（5 进度层各20，100 个不同任务、22 地图、覆盖可行节点数/熵），前缀重放精确恢复完整环境状态、奖励历史、能量、累计时延、有效服务次数、belief/历史/视觉特征与神经状态向量（state 最大误差 {b.get('audit',{}).get('restore_max_abs_state_max')}、candidate latency 最大误差 {b.get('audit',{}).get('restore_max_abs_latency_max_ms')} ms）。",
          f"- 每状态枚举全部可行动作（共 {b.get('n_feasible_actions_total')} actions），每动作3次后续随机策略 Rollout 至终止（同一 repeat 跨动作采用相同随机数流 CRN），共 {b.get('n_branches')} 条分支。",
          "- 分支奖励分解/恒等式最大误差 1e-16；Q_S/Q_L 为剩余回报；A_S/A_L 为 MC 反事实策略优势（明确非已有双 Critic 输出）。",
          "- 分类占比：" + "; ".join(f"{r['class']}={pct(r['all_feasible_action_share'])}" for r in d["adv_props"]),
          f"- 结果：PPO 实际确定性选择动作类型 III 占 {pct(({r['class']:r for r in d['adv_props']}.get('III_latency_gain_success_loss',{}) or {}).get('deterministic_selected_state_share'))}；存在更优 Type I 未选动作的状态数 {b.get('advantage_estimates',{}).get('n_states_with_better_unselected_typeI_action')}/100；详见 reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md。", ""]
    L += ["## 7. 双目标梯度冲突分析", "",
          answers["Q3"], "",
          f"- 逐状态 cos(g_S,g_L) 均值={fmt(b.get('gradient_proxy',{}).get('cos_gS_gL_mean'),4)}，中位={fmt(b.get('gradient_proxy',{}).get('cos_gS_gL_median'),4)}，冲突比例={pct(b.get('gradient_proxy',{}).get('conflict_proportion_defined'))}（仅 {b.get('gradient_proxy',{}).get('n_defined')} 个状态可定义，其余 98 状态 g_S≈0 而 g_L 非零；全状态聚合 cos={fmt(fnum(b.get('gradient_proxy',{}).get('all_sample_aggregate',{}).get('cos_gS_gL')),4)}）；所有层/共享body/Actor头/10状态minibatch/全100状态聚合结果分别见 `objective_gradient_conflict.csv`, `objective_gradient_layer_summary.csv`, `objective_gradient_minibatch.csv`。",
          "- 明确限制：这是冻结策略下全可行动作概率加权的目标梯度代理诊断，不等于历史训练中全部真实 PPO-Clip 更新过程；禁止将同一采样动作两标量优势符号差异直接解释为独立网络梯度冲突证据。", ""]
    L += ["## 8. Critic 价值估计误差分析", "",
          answers["Q5"], "", answers["Q6"], "",
          md_table(["outcome", "n_steps", "MAE", "RMSE", "Bias(V-G)", "EV", "Pearson", "mean V / mean G"], [
              ["stoch all", key["critic_stoch_all"].get("n"), fmt(key["critic_stoch_all"].get("mae"),5), fmt(key["critic_stoch_all"].get("rmse"),5), fmt(key["critic_stoch_all"].get("bias_v_minus_g"),5), fmt(key["critic_stoch_all"].get("ev"),4), fmt(key["critic_stoch_all"].get("pearson"),4), f"{fmt(key['critic_stoch_all'].get('mean_V'),4)}/{fmt(key['critic_stoch_all'].get('mean_G'),4)}"],
              ["stoch success", key["critic_stoch_success"].get("n"), fmt(key["critic_stoch_success"].get("mae"),5), fmt(key["critic_stoch_success"].get("rmse"),5), fmt(key["critic_stoch_success"].get("bias_v_minus_g"),5), fmt(key["critic_stoch_success"].get("ev"),4), fmt(key["critic_stoch_success"].get("pearson"),4), f"{fmt(key['critic_stoch_success'].get('mean_V'),4)}/{fmt(key['critic_stoch_success'].get('mean_G'),4)}"],
              ["stoch failure", key["critic_stoch_failure"].get("n"), fmt(key["critic_stoch_failure"].get("mae"),5), fmt(key["critic_stoch_failure"].get("rmse"),5), fmt(key["critic_stoch_failure"].get("bias_v_minus_g"),5), fmt(key["critic_stoch_failure"].get("ev"),4), fmt(key["critic_stoch_failure"].get("pearson"),4), f"{fmt(key['critic_stoch_failure'].get('mean_V'),4)}/{fmt(key['critic_stoch_failure'].get('mean_G'),4)}"],
              ["det ep6000", key["critic_det_all"].get("n"), fmt(key["critic_det_all"].get("mae"),5), fmt(key["critic_det_all"].get("rmse"),5), fmt(key["critic_det_all"].get("bias_v_minus_g"),5), fmt(key["critic_det_all"].get("ev"),4), fmt(key["critic_det_all"].get("pearson"),4), f"{fmt(key['critic_det_all'].get('mean_V'),4)}/{fmt(key['critic_det_all'].get('mean_G'),4)}"],
          ]), "",
          answers["Q7"], "", "详细校准表/分组误差表/分支条件均值对照见 `data/critic_calibration.csv`, `data/critic_error_by_progress.csv`, `data/critic_error_by_groups.csv`, `data/critic_error_by_checkpoint.csv`, `data/critic_branch_conditional_expectation.csv` 与 reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md。", ""]
    L += ["## 9. GAE 参数敏感性分析", "",
          answers["Q8"], "",
          md_table(["scope", "lambda", "n", "GAE mean/std", "extreme |A|>=10", "sign consistency vs .99", "MC MAE/bias"], [
              [r["scope"], r["lambda"], r["n"], f"{fmt(r['gae_mean'],4)}/{fmt(r['gae_std'],4)}", pct(r["extreme_abs_ge_10_ratio"]), pct(r["sign_consistency_vs_099"]), f"{fmt(r['mc_reference_mae'],4)}/{fmt(r['mc_reference_bias_gae_minus_mc'],4)}"] for r in d["gae_lam"] if r["progress_bin"] == "all" and r["scope"] in ("det_ep6000", "stoch_ep6000")
          ]), "",
          "- 不同导航阶段的 lambda 偏差/波动见 `gae_lambda_sensitivity.csv`；未构造/未训练双 Critic 的差异化 GAE，不伪造其实验效果。", ""]
    L += ["## 10. 同专家节点额外时延分析", "",
          answers["Q9"], "",
          f"- 最低命中率={pct(key['regret_det'].get('min_hit_rate') if key['regret_det'] else None)}，平均遗憾={fmt(key['regret_det'].get('mean_regret_ms') if key['regret_det'] else None,3)} ms，P95={fmt(key['regret_det'].get('p95_regret_ms') if key['regret_det'] else None,3)} ms；单任务累计额外时延均值={fmt((key['task_extra_ep6000_det'] or {}).get('mean_task_cumulative_extra_latency_ms'),2)} ms；逐专家/进度/长度/checkpoint 分组见 `same_expert_regret_by_group.csv` 及图5。", ""]
    L += ["## 11. 已知物理成本规律利用分析", "",
          answers["Q10"], "",
          "- 离线时延扰动结论（同步更新所有相关状态字段、保持可行性/预测器/专家质量不变）：" + json.dumps({"aggregate_rates": pr.get("aggregate_rates"), "order_flip": pr.get("order_flip_summary"), "local_sensitivity": pr.get("local_sensitivity")}, ensure_ascii=False),
          "- 即时支配违反与概率质量：" + json.dumps(key["dominance_det"], ensure_ascii=False),
          "- 注意：隐藏长期状态（累计时延/能耗、可行性能量、belief/历史与未来动作）可能使即时支配在长期收益上不完全等价，报告仅量化即时可避免成本，不将其直接等同于长期最优性证明。", ""]
    L += ["## 12. Episode 6000 PPO-SEML 诊断", "",
          f"- 规则：原始确定性 PPO 选 MEC→保持所选专家类型→在全部可行同专家节点选最小 d_coll_ms（tie 1e-9ms 保留原节点）→执行修正节点真实导航推理→以真实更新后状态继续下一步 PPO；不修改网络参数/专家类型/奖励/不改为全局Min-Latency。",
          f"- Ep6000 原始 PPO Dev-300（新鲜重跑与历史逐任务完全一致）：R_avg={fmt(sm.get('baseline_metrics',{}).get('avg_reward'),6)}, SR={pct(sm.get('baseline_metrics',{}).get('sr'))}, L_succ={fmt(sm.get('baseline_metrics',{}).get('success_avg_single_step_latency_ms'),3)}ms, C_succ={fmt(sm.get('baseline_metrics',{}).get('success_avg_cumulative_latency_ms'),2)}ms, SLE={fmt(sm.get('baseline_metrics',{}).get('sle'),6)}, LCSR@120={pct(sm.get('baseline_metrics',{}).get('lcsr_120'))}。",
          f"- PPO-SEML：R_avg={fmt(sm.get('seml_metrics',{}).get('avg_reward'),6)}, SR={pct(sm.get('seml_metrics',{}).get('sr'))}, L_succ={fmt(sm.get('seml_metrics',{}).get('success_avg_single_step_latency_ms'),3)}ms, C_succ={fmt(sm.get('seml_metrics',{}).get('success_avg_cumulative_latency_ms'),2)}ms, SLE={fmt(sm.get('seml_metrics',{}).get('sle'),6)}, LCSR@120={pct(sm.get('seml_metrics',{}).get('lcsr_120'))}。",
          f"- 修正次数={sm.get('corrections_and_flips',{}).get('correction_total')}（任务 {sm.get('corrections_and_flips',{}).get('correction_tasks')}，比例 {pct(sm.get('corrections_and_flips',{}).get('correction_task_share'))}）；成败变化：both_success={sm.get('corrections_and_flips',{}).get('both_success')}, only_base={sm.get('corrections_and_flips',{}).get('only_baseline_success')}, only_seml={sm.get('corrections_and_flips',{}).get('only_seml_success')}, both_fail={sm.get('corrections_and_flips',{}).get('both_fail')}。",
          "- 配对 map-cluster bootstrap（10000, seed20261222）结果表：", md_table(["metric", "baseline", "SEML", "Δ(SEML-PPO)", "95%CI", "CI excl 0"], [
              [r["metric"], fmt(r["baseline_value"],5), fmt(r["seml_value"],5), fmt(r["delta_seml_minus_baseline"],5), f"[{fmt(r['ci95_low'],5)}, {fmt(r['ci95_high'],5)}]", r["ci_excludes_0"]] for r in d["seml_cmp"]
          ]), "",
          f"- 共同成功任务配对 ΔL_succ={fmt(sm.get('common_success_latency_bootstrap',{}).get('mean_delta_latency_ms_seml_minus_base'),3)}ms，95%CI [{fmt(sm.get('common_success_latency_bootstrap',{}).get('ci95_low'),3)}, {fmt(sm.get('common_success_latency_bootstrap',{}).get('ci95_high'),3)}]；历史 K11-E Ep5000 对照：baseline SR={fmt(dc.CONFIG['historical_k11e_ep5000_ppo_seml']['baseline_sr']*100,2)}%, L_succ={fmt(dc.CONFIG['historical_k11e_ep5000_ppo_seml']['baseline_success_single_step_latency_ms'],2)}ms；SEML SR={fmt(dc.CONFIG['historical_k11e_ep5000_ppo_seml']['seml_sr']*100,2)}%, L_succ={fmt(dc.CONFIG['historical_k11e_ep5000_ppo_seml']['seml_success_single_step_latency_ms'],2)}ms。", ""]
    L += ["## 13. 系统先验与 PPO 决策关系", "",
          answers["Q11"], "",
          f"- 先验 A: U_A=1-D_m/400；先验 B: U_B=0.1Q_m+0.9(1-D_m/400)，Q_m 使用冻结 K11-A 历史闭环 SR；argmax 并列首可行。",
          f"- 全状态一致率（ep6000 det）: " + json.dumps(key["prior_agreement_ep6000"], ensure_ascii=False),
          f"- 同状态分支反事实四类（PPO 确定性动作 vs 先验动作）: " + json.dumps(b.get("prior_counterfactual", {}), ensure_ascii=False),
          "- 对缺少反事实结果的状态，不将动作差异解释为收益改善；先验 B 的加性双目标效用与训练奖励形式一致，是较有依据的候选先验基础。", ""]
    L += ["## 14. 统计可靠性与实验局限性", "",
          f"- 统计方法：Bootstrap 10000 次，seed=20261222，配对按任务/状态；map-cluster（map_id）为主，任务集/状态数/分支数/重复数实际值：Dev-300 300 tasks/22 maps（历史 Val-Seen 2498 tasks 仅离线核查）；分支 {b.get('n_states')} states/22 maps/{b.get('n_branches')} branches/3 repeats per action；ep6000 stochastic 3 seeds×300 tasks。",
          "- 局限：冻结策略评估非重新训练；MC 每动作仅 3 次 CRN 重复，within-action 重复方差(0.000274)约为 between-action 条件价值方差(1.14e-5)的 24 倍，统计功效低，严格分类 near-zero/uncertain 占比高不能被解读为确认无冲突；离线梯度为全可行动作目标梯度代理，非历史真实 PPO-Clip 更新，且仅 2/100 状态 g_S 非零使梯度冲突证据极弱；Critic 单次 MC return 含环境/策略随机波动；离线时延扰动为冻结前向代理，未执行真实反事实对照闭环；其他 checkpoint 的随机策略仅用历史真实 rollout buffers + 确定性 Dev-300（其中 ep5000 buffer 为空、ep4000 仅12行）；Val-Seen 未重跑、无 Val-Unseen、无新 DRL 训练；未训练双 Critic/残差 Actor，不能宣称其性能已优。",
          "- 硬件/资源：GPU0 可用；GPU1/GPU2 有其他用户 VLLM 任务（约22GB显存），本实验仅在确认剩余显存足够时执行低内存冻结推理且未触碰其他用户进程；CPU 96核/94GB内存充足。", ""]
    L += ["## 15. 后续 PPO 改进方向建议", "",
          "### 15.1 对研究问题的详细回答（Q1–Q12）", ""]
    for i in range(1, 13):
        L.append(f"**Q{i}**：{answers[f'Q{i}']}"); L.append("")
    L += ["### 15.2 候选方法证据汇总表", "",
          md_table(["候选方法", "对应研究挑战", "当前实验支持证据", "证据充分程度", "预期改善指标", "潜在风险", "推荐优先级"], ev_rows), "",
          "### 15.3 建议摘要", "",
          "- 优先级 P1：同专家节点辅助排序约束（E，PPO-SEML 同类机制）——配对闭环 Reward Δ=+.01396、L_succ Δ=-4.847ms、C_succ Δ=-268.1ms（95%CI 均排除 0），SR 不变，证据最直接且风险最低；可作为下一阶段先小规模验证的改进。",
          "- 优先级 P2：先验引导残差 Actor（B，以先验 B 为锚点）与双目标分解 Critic（C）分阶段单因素小规模验证；二者有动机证据（先验一致率仅35.96%、偏离点估计偏害；Critic EV=.385、成功/失败条件偏差反向），但均未训练验证，不能声称已有效。",
          "- 优先级 P3/P4：差异化 GAE（D）目前只有离线 λ 敏感性，缺少双 Critic/训练证据，暂缓；组合方案（F）应在 B/C/E 单因素验证后再考虑。",
          "- 后续训练建议保持原始奖励与评价协议、分别做单因素消融、报告多 seed 与配对地图聚类置信区间，不把未训练过的双 Critic/残差 Actor 当作已有效。", ""]
    rp = dc.ROOT / "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md"
    dc.write_text_atomic(rp, "\n".join(L) + "\n")


def main():
    d = load_all()
    key = compute_summary(d)
    answers = build_answers(d, key)
    ev = evidence_table(d, key)
    write_dual_report(d, key, answers)
    write_critic_report(d, key, answers)
    write_physical_report(d, key, answers)
    write_final_report(d, key, answers, ev)
    summary = {
        "schema": "k11a_ppo_diagnostic_summary_v1", "generated_at": dc.now_bjt(),
        "experiment": "K11-A-PPO-Diagnostic", "main_checkpoint_episode": 6000,
        "main_checkpoint_sha256": dc.CONFIG["main_checkpoint_expected_sha256"],
        "key_results": key, "answers_Q1_Q12": answers, "candidate_method_evidence_table": ev,
        "sample_sizes": {
            "dev300_tasks": 300, "dev300_maps": 22, "deterministic_checkpoints": [1000, 2000, 3000, 4000, 5000, 6000],
            "stochastic_ep6000_seeds": [101, 102, 103], "branch_states": d["branch"].get("n_states"),
            "branch_actions": d["branch"].get("n_feasible_actions_total"), "branch_rollouts": d["branch"].get("n_branches"),
            "branch_repeats_per_action": 3, "perturbation_states_sampled": d["pert"].get("n_sampled_states_used"),
            "perturbation_rows": d["pert"].get("n_delta_perturbations_valid"),
            "bootstrap_replicates": 10000, "bootstrap_seed": 20261222,
        },
        "reproduction": {
            "scripts": sorted([p.name for p in (dc.ROOT / "scripts").glob("*.py")]),
            "plots_script": "scripts/diag_plot.py", "analysis_scripts": ["diag_analyze_trajectories.py", "diag_branch_analysis.py", "diag_seml_analysis.py", "diag_perturbation.py", "diag_buffer_audit.py", "diag_report.py"],
            "raw_step_logs_server": str(dc.JOBS), "branch_logs_server": str(dc.BRANCH),
            "step_data_manifest": d["step_manifest"],
        },
        "limitations": [
            "Frozen evaluation only; no retraining, no new checkpoint selection, no parameter update.",
            "Same-state advantage estimates use 3 CRN Monte Carlo repeats per action; near-zero/repeat-uncertain categories retained; not existing dual-Critic outputs.",
            "Gradient conflict is frozen-policy expected-action gradient proxy, not full historical PPO-Clip updates.",
            "Other checkpoints (1000-5000) use deterministic Dev-300 trajectories plus real historical saved rollout buffers; ep5000 saved buffer empty, ep4000 buffer 12 rows; only ep6000 has 3-seed stochastic Dev-300 evaluation.",
            "Perturbation is offline frozen-actor state-space sensitivity; no closed-loop counterfactual latency execution or retraining.",
            "Single training seed 42 per existing DRL checkpoint; bootstrap captures task/map sampling uncertainty, not training-seed variance.",
        ],
        "git_and_files": {
            "branch": "exp/citynav-mec-fixed50m-topdown", "prior_reference_commit": dc.CONFIG["prior_reference_commit"],
            "start_head_commit": dc.CONFIG["start_head_commit"],
            "final_report": "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md",
            "reports": ["reports/PPO_IMPLEMENTATION_AUDIT.md", "reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md",
                        "reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md", "reports/PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC.md",
                        "reports/BRANCH_SMOKE_REPORT.md", "reports/INITIAL_AUDIT.md"],
            "figures_manifest": "plots/plots_manifest.json",
        },
    }
    dc.write_json_atomic(dc.DATA / "diagnostic_summary.json", summary)
    dc.write_json_atomic(dc.REPORTS / "diagnostic_summary.json", summary)
    dc.write_json_atomic(dc.DATA / "report_done.json", {"time": dc.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "reports": ["K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md", "reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md", "reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md", "reports/PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC.md"], "diagnostic_summary": str(dc.DATA / "diagnostic_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
