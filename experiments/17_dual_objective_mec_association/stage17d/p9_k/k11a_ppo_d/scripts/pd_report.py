#!/usr/bin/env python3
"""Generate Chinese final report K11A_PPO_D_FINAL_REPORT.md (conclusions first, 15 Q&A)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd

PPO_ORDER = ["Original_PPO", "PPO_NetDepth_FixedLR", "PPO_D1", "PPO_D3"]
PPO_LABEL = {"Original_PPO": "Original PPO", "PPO_NetDepth_FixedLR": "PPO-NetDepth-FixedLR",
             "PPO_D1": "PPO-D1", "PPO_D3": "PPO-D3"}
FIVE_ORDER = ["DDQN-NetDepth-FixedLR", "DDPG-NetDepth-FixedLR", "TD3-NetDepth-FixedLR",
              "SAC-NetDepth-FixedLR", "PPO-NetDepth-FixedLR"]


def fnum(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt(x, nd=4, pct=False, suffix=""):
    v = fnum(x)
    if v is None:
        return "NaN"
    if pct:
        return f"{v:.{nd}f}%"
    return f"{v:.{nd}f}{suffix}"


def delta_str(a, b, nd=4, pp=False, suffix=""):
    va, vb = fnum(a), fnum(b)
    if va is None or vb is None:
        return "NaN"
    d = va - vb
    return f"{d:+.{nd}f}" + (" pp" if pp else suffix)


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    pd.ensure_dirs()
    summary = pd.read_json(pd.DATA / "analysis_summary.json", {}) or {}
    win_rows = read_csv(pd.DATA / "ppo_window_metrics.csv")
    five_win = read_csv(pd.DATA / "five_algorithms_netdepth_window_metrics.csv")
    impr = read_csv(pd.DATA / "ppo_improvements_stability.csv")
    five_impr = read_csv(pd.DATA / "five_algorithms_netdepth_improvements.csv")
    d1_rows = read_csv(pd.DATA / "d1_gradient_stats_by_phase.csv")
    d3_rem = read_csv(pd.DATA / "d3_credit_by_remaining.csv")
    d3_prog = read_csv(pd.DATA / "d3_credit_by_progress.csv")
    d3_sf = read_csv(pd.DATA / "d3_credit_by_success_failure.csv")
    d3_sum = read_csv(pd.DATA / "d3_credit_summary.csv")
    d3_var = read_csv(pd.DATA / "d3_advantage_variance_by_phase.csv")
    d3_kl = read_csv(pd.DATA / "d3_kl_clip_by_phase.csv")
    action = read_csv(pd.DATA / "action_concentration.csv")
    plots_manifest = pd.read_json(pd.PLOTS / "plots_manifest.json", {}) or {}
    audit = pd.read_json(pd.AUDIT / "preflight_audit.json", {}) or {}

    def win_map(rows, key_field="group"):
        return {(r.get(key_field), r.get("window")): r for r in rows}
    wm = win_map(win_rows)
    fw = win_map(five_win, "label")
    def get(key, w): return wm.get((key, w), {})
    def getf(label, w): return fw.get((label, w), {})
    stab = summary.get("ppo_stability", {})

    # ---------- helper values for conclusions/Q&A ----------
    lastW = "4501-5000"; firstW = "1-500"; allW = "1-5000"
    def wv(key, w, f): return fnum(get(key, w).get(f))
    def dv(key, f, w=lastW, base="Original_PPO", pp=False):
        a = wv(key, w, f); b = wv(base, w, f)
        if a is None or b is None:
            return None
        return a - b
    nd_d_rew = dv("PPO_NetDepth_FixedLR", "reward_mean")
    nd_d_sr = dv("PPO_NetDepth_FixedLR", "sr_pct")
    nd_d_lat = dv("PPO_NetDepth_FixedLR", "success_avg_single_step_latency_ms")
    d1_d_rew = dv("PPO_D1", "reward_mean"); d1_d_sr = dv("PPO_D1", "sr_pct"); d1_d_lat = dv("PPO_D1", "success_avg_single_step_latency_ms")
    d3_d_rew = dv("PPO_D3", "reward_mean"); d3_d_sr = dv("PPO_D3", "sr_pct"); d3_d_lat = dv("PPO_D3", "success_avg_single_step_latency_ms")
    orig_d1 = next((r for r in d1_rows if r.get("algorithm") == "Original_PPO" and r.get("phase") == "overall"), {})
    d1_overall = next((r for r in d1_rows if r.get("algorithm") == "PPO_D1" and r.get("phase") == "overall"), {})
    d3_sum_map = {}
    for r in d3_sum:
        d3_sum_map[(r.get("algorithm"), r.get("metric"))] = fnum(r.get("value"))
    # credit by remaining 100+
    def credit_map(rows, alg, key="1-10", field="mean_abs_advS_used"):
        for r in rows:
            if r.get("algorithm") == alg and r.get("group") == key:
                return fnum(r.get(field))
        return None
    # action last1000 map
    act_map = {r.get("group"): r for r in action}
    def act_val(key, field):
        r = act_map.get(key) or {}
        return fnum(r.get(field))
    # best five algorithm last500 reward / stability
    five_last500 = []
    for label in FIVE_ORDER:
        r = getf(label, lastW)
        five_last500.append((label, fnum(r.get("reward_mean")), fnum(r.get("sr_pct")),
                             fnum(r.get("success_avg_single_step_latency_ms"))))
    five_last500_sorted = sorted([x for x in five_last500 if x[1] is not None], key=lambda x: -x[1])
    five_best = five_last500_sorted[0][0] if five_last500_sorted else "NaN"
    five_worst = five_last500_sorted[-1][0] if five_last500_sorted else "NaN"
    # report metadata / training times
    rmeta = {}
    for t in pd.TASKS:
        rm = pd.read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        ts = pd.read_json(Path(t["run_dir"]) / "training_summary.json", {}) or {}
        rmeta[t["variant"]] = {"task_name": t["task_name"], "started_at": rm.get("started_at"),
                               "finished_at": rm.get("finished_at"), "elapsed_sec": rm.get("elapsed_sec"),
                               "updates": rm.get("updates"), "n_updates": ts.get("n_updates"),
                               "episodes": rm.get("episodes"), "run_dir": t["run_dir"],
                               "hidden_dims": t["hidden_dims"], "lr_mode": t["lr_mode"]}

    lines = []
    lines += ["# K11-A-PPO-D 最终实验报告", "",
              f"- 生成时间：{pd.now_bjt()}",
              "- 实验名称：K11-A-PPO-D；分支：`exp/citynav-mec-fixed50m-topdown`",
              "- 三组正式训练任务：K11-A-PPO-NetDepth-FixedLR、K11-A-PPO-D1、K11-A-PPO-D3，均 Episode 0 随机初始化、seed=42、各 5000 Episode（合计 15000 Episode）。",
              "- 对照：Original PPO 复用 K11-A-PPO-Gradient-Diagnostic 已验证与历史原始 PPO 完全一致的 5000 Episode 真实训练日志；DDQN/DDPG/TD3/SAC 复用 K11-A-NetDepth-FixedLR 的 5000 Episode 真实日志（未重训）。",
              "- **范围声明**：仅训练及训练日志分析；未执行 Dev-300、C1、Val-Seen、Val-Unseen、Test、固定策略测试或任何闭环测试；未修改奖励/状态/动作空间/专家/预测器/历史结果；单随机种子（42）观测，不宣称统计显著性，不将训练表现描述为闭环性能。",
              ""]
    # ---------- section 0 conclusions ----------
    lines += ["## 0. 结论摘要（先结论，后数据）", ""]
    lines.append(f"1. **PPO-NetDepth-FixedLR（三层256 + 固定LR 1e-4）**：末500（4501–5000）Reward **{fmt(wv('PPO_NetDepth_FixedLR', lastW, 'reward_mean'))}**、SR **{fmt(wv('PPO_NetDepth_FixedLR', lastW, 'sr_pct'), 2, pct=True)}**、成功单步时延 **{fmt(wv('PPO_NetDepth_FixedLR', lastW, 'success_avg_single_step_latency_ms'), 2, suffix=' ms')}**；相对 Original PPO 末500差值：Reward **{fmt(nd_d_rew, 4)}**、SR **{fmt(nd_d_sr, 2, suffix=' pp')}**、时延 **{fmt(nd_d_lat, 2, suffix=' ms')}**。首500→末500 Reward 提升 **{fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_diff_last_minus_first'))}**（相对 {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_relative_improvement_pct_vs_first'), 2, pct=True)}），末1000 M100 Reward std **{fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('last1000_m100_reward_std'))}**；与 Original 同项对比：提升 {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}、std {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}。是否改善须按上述真实数值判定，不预设为正。")
    lines.append(f"2. **PPO-D1（真实非对称成功保护梯度投影）**：训练日志 minibatch 冲突比例（M1，有效MB）**{fmt(d1_overall.get('conflict_frac_valid'), 4)}** vs Original **{fmt(orig_d1.get('conflict_frac_valid'), 4)}**；强冲突 **{fmt(d1_overall.get('strong_conflict_frac_valid'), 4)}** vs **{fmt(orig_d1.get('strong_conflict_frac_valid'), 4)}**；投影触发/实际应用 **{d1_overall.get('projection_triggered_count','N/A')}/{d1_overall.get('projection_applied_count','N/A')}**（触发比例 {fmt(d1_overall.get('projection_trigger_ratio'), 4)}）；Type III 比例 **{fmt(d1_overall.get('type_III_frac_all'), 4)}** vs Original **{fmt(orig_d1.get('type_III_frac_all'), 4)}**，Type IV **{fmt(d1_overall.get('type_IV_frac_all'), 4)}** vs **{fmt(orig_d1.get('type_IV_frac_all'), 4)}**；末500 Reward/SR/时延相对 Original 差值 **{fmt(d1_d_rew, 4)} / {fmt(d1_d_sr, 2, suffix=' pp')} / {fmt(d1_d_lat, 2, suffix=' ms')}**。")
    lines.append(f"3. **PPO-D3（差异化 actor-only 双目标 GAE：lambda_S=1.00, lambda_L=0.99）**：末500 Reward/SR/时延相对 Original 差值 **{fmt(d3_d_rew, 4)} / {fmt(d3_d_sr, 2, suffix=' pp')} / {fmt(d3_d_lat, 2, suffix=' ms')}**；成功优势 100+ 剩余步均值 |A_S|（联合尺度 used）：Original **{fmt(credit_map(d3_rem,'Original_PPO','100+'),4)}** → D3 **{fmt(credit_map(d3_rem,'PPO_D3','100+'),4)}**；1–10 步 Original **{fmt(credit_map(d3_rem,'Original_PPO','1-10'),4)}** → D3 **{fmt(credit_map(d3_rem,'PPO_D3','1-10'),4)}**；联合原始优势方差（完整 transitions）Original **{fmt(d3_sum_map.get(('Original_PPO','var_rawJ')),6)}** → D3 **{fmt(d3_sum_map.get(('PPO_D3','var_rawJ')),6)}**。是否改善须结合奖励/SR/时延与方差综合判定。")
    lines.append(f"4. **五种三层256固定LR算法对照**：末500（4501–5000）Reward 最高 **{five_best}**（{fmt(next((x[1] for x in five_last500_sorted if x[0]==five_best), None))}），最低 **{five_worst}**（{fmt(next((x[1] for x in five_last500_sorted if x[0]==five_worst), None))}）；全部五算法末500指标见第4节与 `five_algorithms_netdepth_window_metrics.csv`。")
    lines.append(f"5. **策略坍塌/动作集中**：末1000 高集中 Episode 比例与最大节点份额：Original PPO 高集中 {fmt(act_val('Original_PPO','last1000_high_concentration_ratio'),4)}/最大份额 {fmt(act_val('Original_PPO','last1000_max_node_share'),4)}；PPO-NetDepth {fmt(act_val('PPO_NetDepth_FixedLR','last1000_high_concentration_ratio'),4)}/{fmt(act_val('PPO_NetDepth_FixedLR','last1000_max_node_share'),4)}；PPO-D1 {fmt(act_val('PPO_D1','last1000_high_concentration_ratio'),4)}/{fmt(act_val('PPO_D1','last1000_max_node_share'),4)}；PPO-D3 {fmt(act_val('PPO_D3','last1000_high_concentration_ratio'),4)}/{fmt(act_val('PPO_D3','last1000_max_node_share'),4)}。是否构成策略坍塌需结合 SR/奖励是否同步恶化判断；报告不预设坍塌。")
    lines.append(f"6. **总体训练阶段结论**：Original PPO 末500三指标为 Reward {fmt(wv('Original_PPO',lastW,'reward_mean'))}、SR {fmt(wv('Original_PPO',lastW,'sr_pct'),2,pct=True)}、时延 {fmt(wv('Original_PPO',lastW,'success_avg_single_step_latency_ms'),2,suffix=' ms')}；三组新 PPO 数值见第2节；单种子训练结果不等同闭环收益，也不支持对统计显著性的宣称。")
    lines.append("")
    # ---------- section 1 ----------
    lines += ["## 1. 训练完成度、网络/学习率与审计", "",
              "- 三组正式训练均从 Episode 0 随机初始化（`fresh_origin.json`），未加载历史权重/优化器/rollout；无闭环测试。"]
    rows = []
    for v in ("netdepth_fixedlr", "d1", "d3"):
        r = rmeta[v]
        rows.append([r["task_name"], v, str(r.get("episodes")), r.get("started_at"), r.get("finished_at"),
                     f"{(fnum(r.get('elapsed_sec')) or 0)/3600:.2f}", str(r.get("updates")),
                     str(r["hidden_dims"]), r["lr_mode"]])
    lines += [md_table(["任务", "variant", "Episodes", "开始", "完成", "耗时(h)", "updates", "hidden_dims", "LR 模式"], rows), ""]
    lines += [f"- 预检审计：`audit/preflight_audit.json` all_pass={audit.get('all_pass')}（{len(audit.get('checks') or [])} 项）；D1 关闭投影原梯度恢复 param/opt err=0、打开投影真实更新触发/应用={((audit.get('d1_real_projection_update') or {}).get('update_n_projection_triggered'))}/{(audit.get('d1_real_projection_update') or {}).get('update_n_projection_applied')}、独立手工参考参数误差={fmt((audit.get('d1_real_projection_update') or {}).get('manual_reference_parameter_max_abs_err'), 3)}（wait manual key → 见 JSON）；D3 lambda=.99 恢复全缓冲参数误差={fmt(((audit.get('d3_recovery_lambda_099') or {}).get('full') or {}).get('param_max_abs_err'), 3)}、截断前缀误差={fmt(((audit.get('d3_recovery_lambda_099') or {}).get('truncated_prefix') or {}).get('param_max_abs_err'), 3)}；D3 lambda_S=1.0 相对原始联合优势变化={fmt((audit.get('d3_differential_gae_effect') or {}).get('adv_D3_raw_vs_original_total_max_abs_diff'), 4)}，critic returns 差={fmt((audit.get('d3_differential_gae_effect') or {}).get('critic_returns_original_total_max_abs_diff'), 3)}。",
              "- 网络：PPO-NetDepth-FixedLR 使用独立 `ActorCriticPPONetDepth`（3×256 ReLU，共享 body + pi(256,10)+v(256,1)，175371 参数）；PPO-D1/D3 使用原始 `nets17.ActorCritic17`（2×256，109579 参数）。",
              "- 学习率：PPO-NetDepth-FixedLR 全部优化器 param_group 全程固定 1e-4（无 scheduler）；PPO-D1/D3 保持原始线性 3e-4→1e-4（4000 Episode）后保持 1e-4 至 5000；逐 Episode 审计 `lr_deviation_episodes=0`。",
              "- 奖励/环境/动作：K10-A 奖励实现未改动，状态 159、动作 10、动作掩码、专家/预测器/任务顺序全部继承原始 K11-A PPO。",
              ""]
    # ---------- section 2: four PPO main table ----------
    lines += ["## 2. 四组 PPO 训练结果（统一 Episode 1–5000 训练日志口径）", ""]
    rows = []
    for key in PPO_ORDER:
        st = stab.get(key, {})
        r500 = get(key, lastW); rfirst = get(key, firstW); r1000 = get(key, "4001-5000"); rall = get(key, allW)
        rows.append([PPO_LABEL[key],
                     fmt(rfirst.get("reward_mean")), fmt(r500.get("reward_mean")), fmt(r1000.get("reward_mean")),
                     fmt(st.get("reward_diff_last_minus_first")), fmt(st.get("reward_relative_improvement_pct_vs_first"), 2, pct=True),
                     fmt(rfirst.get("sr_pct"), 2, pct=True), fmt(r500.get("sr_pct"), 2, pct=True),
                     fmt(st.get("sr_improvement_pp"), 2, suffix=" pp"),
                     fmt(rfirst.get("success_avg_single_step_latency_ms"), 2), fmt(r500.get("success_avg_single_step_latency_ms"), 2),
                     fmt(st.get("success_latency_reduction_ms"), 2),
                     fmt(st.get("last1000_m100_reward_std")), fmt(st.get("last1000_m200_reward_std")),
                     fmt(st.get("last1000_m100_reward_slope_per_episode"), 7),
                     fmt(rall.get("sle_train_proxy"), 4)])
    lines += [md_table(["组", "首500 Reward", "末500 Reward", "末1000 Reward", "Reward绝对提升", "相对提升%", "首500 SR", "末500 SR", "SR提升", "首500时延ms", "末500时延ms", "时延降低ms", "末1000 M100 Reward std", "末1000 M200 Reward std", "末1000 M100斜率", "末500 SLE_train代理"], rows), ""]
    lines += ["- 严格 12 个窗口（1–500 … 4501–5000、4001–5000、1–5000）的全指标 CSV 见 `data/ppo_window_metrics.csv`、`data/ppo_four_group_window_comparison.csv`；成功时延仅对成功 Episode 按任务等权平均，失败/零服务不填 0 参与；无成功窗口记 NaN。",
              "- `SLE_train = SR*(1 - 0.9*L_success/400)` 仅为训练轨迹统计代理，不是 Val-Seen 闭环结果，也未改变训练奖励。",
              "- 稳定性/动作集中/策略熵汇总见 `data/ppo_improvements_stability.csv` 与 `data/action_concentration.csv`；末1000主节点份额及高集中比例见第0节第5条与第3节逐组分析。",
              ""]
    # ---------- section 3 per-group analysis ----------
    lines += ["## 3. 逐组 PPO 分析（含动作集中/策略熵/稳定性）", ""]
    for key in PPO_ORDER:
        st = stab.get(key, {}); a = st.get("action_last1000") or {}; r = get(key, lastW)
        lines += [f"### {PPO_LABEL[key]}",
                  f"- 末500（4501–5000）：Reward {fmt(r.get('reward_mean'))}、SR {fmt(r.get('sr_pct'),2,pct=True)}、成功单步时延 {fmt(r.get('success_avg_single_step_latency_ms'),2,suffix=' ms')}、成功累积时延 {fmt(r.get('success_avg_cumulative_latency_ms'),2,suffix=' ms')}、零服务 Episode {r.get('zero_service_episodes','NaN')}。",
                  f"- 收敛/稳定性：首500→末500 Reward 变化 {fmt(st.get('reward_diff_last_minus_first'))}（{fmt(st.get('reward_relative_improvement_pct_vs_first'),2,pct=True)}），SR 变化 {fmt(st.get('sr_improvement_pp'),2,suffix=' pp')}；末1000 M100 Reward std {fmt(st.get('last1000_m100_reward_std'))}、SR std {fmt(st.get('last1000_m100_sr_std_pct'),2)}%、时延 std {fmt(st.get('last1000_m100_latency_std_ms'),2)} ms；末1000 M100 Reward 斜率 {fmt(st.get('last1000_m100_reward_slope_per_episode'),7)}/ep；最大回撤 {fmt(st.get('reward_m100_max_drawdown_abs'))}。",
                  f"- 动作集中/策略熵：末1000 归一化动作熵 {fmt(a.get('aggregate_normalized_entropy'))}、最大节点份额 {fmt(a.get('aggregate_max_node_share'))}、最高频节点 {a.get('most_selected_mec_node','NaN')}、高集中 Episode 比例 {fmt(a.get('high_concentration_episode_ratio'))}；`near_single_node` 指标={a.get('near_single_node_policy_indicator')}；训练日志策略熵（末1000均值）{fmt(st.get('policy_entropy_mean_last1000'))}、全期均值 {fmt(st.get('policy_entropy_mean_all'))}。",
                  f"- 是否奖励升而 SR 降：{bool(fnum(st.get('reward_diff_last_minus_first')) is not None and fnum(st.get('sr_improvement_pp')) is not None and st.get('reward_diff_last_minus_first') > 0 and st.get('sr_improvement_pp') < 0)}（仅作诊断观察；动作集中不等同策略坍塌）。",
                  ""]
    # ---------- section 4 five algos ----------
    lines += ["## 4. 三层256固定LR 五算法对照（DDQN/DDPG/TD3/SAC/PPO-NetDepth-FixedLR）", ""]
    rows = []
    for label in FIVE_ORDER:
        r = getf(label, lastW); st = next((x for x in five_impr if x.get("label") == label), {})
        rows.append([label, fmt(r.get("reward_mean")), fmt(r.get("sr_pct"),2,pct=True),
                     fmt(r.get("success_avg_single_step_latency_ms"),2),
                     fmt(st.get("reward_diff_last_minus_first")),
                     fmt(st.get("last1000_m100_reward_std")),
                     fmt(st.get("action_last1000_agg_norm_entropy")),
                     fmt(st.get("action_last1000_max_node_share")),
                     fmt(st.get("action_last1000_high_concentration_ratio"))])
    lines += [md_table(["算法", "末500 Reward", "末500 SR", "末500时延ms", "首500→末500 Reward提升", "末1000 M100 std", "末1000动作熵", "末1000最大节点份额", "末1000高集中比例"], rows), ""]
    lines += ["- TD3 的真实训练结果原样保留，不因动作集中删除；五算法全部 12 窗口与 M100/M200 曲线源数据见 `data/five_algorithms_netdepth_window_metrics.csv`、`data/five_algorithms_netdepth_curves.csv` 与图3/图3b。",
              ""]
    # ---------- section 5 D1 diagnostics ----------
    lines += ["## 5. PPO-D1 双目标梯度冲突与真实投影诊断", ""]
    rows = []
    for alg in ("Original_PPO", "PPO_D1"):
        o = next((r for r in d1_rows if r.get("algorithm") == alg and r.get("phase") == "overall"), {})
        rows.append([alg, o.get("n"), fmt(o.get("n_valid")), fmt(o.get("conflict_frac_valid"),4), fmt(o.get("strong_conflict_frac_valid"),4),
                     fmt(o.get("projection_trigger_ratio"),4), fmt(o.get("projection_applied_ratio"),4),
                     fmt(o.get("R_grad_median"),4), fmt(o.get("cancellation_median"),4),
                     fmt(o.get("cos_J_delta_mean"),4),
                     fmt(o.get("type_I_frac_all"),4), fmt(o.get("type_II_frac_all"),4), fmt(o.get("type_III_frac_all"),4), fmt(o.get("type_IV_frac_all"),4),
                     fmt(o.get("clip_frac_mean"),5), fmt(o.get("approx_kl_mean"),5)])
    lines += [md_table(["算法", "minibatches", "valid", "冲突比例", "强冲突", "投影触发", "投影实际应用", "R_grad中位", "cancellation中位", "实际更新cos(g_joint,Δθ)均值", "Type I", "Type II", "Type III", "Type IV", "clip_fraction均值", "approx_kl均值"], rows), ""]
    d1s = summary.get("d1_diagnostics") or {}
    lines += [f"- 实际训练投影应用核验：全部更新中 `projection_triggered` 与 `projection_applied` 计数一致（overall trigger={fmt((d1s.get('overall') or {}).get('projection_triggered_count'),0)}，applied={fmt((d1s.get('overall') or {}).get('projection_applied_count'),0)}）；触发 minibatch 实际 `actual_backward_source=projected_policy_grad_plus_original_entropy_value`，非触发走原始 `loss.backward()`；最大已应用梯度重构误差 {fmt(d1s.get('max_applied_grad_recon_err'), 3)}；梯度恒等最大相对误差 {fmt(d1s.get('grad_identity_max_rel'), 3)}；优势归一化恒等最大误差 {fmt(d1s.get('normalization_identity_max'), 3)}。",
              "- 投影规则：`dot(g_S,g_L)<0` 且子梯度有效（范数>1e-8，有限）时 `g_L_proj=g_L - [dot(g_L,g_S)/(||g_S||^2+1e-12)]g_S`，`g_final=0.1*g_S+0.9*g_L_proj`；否则保持原始联合策略梯度；只替换策略梯度分量，entropy/value 梯度、global grad clip(1.0)、Adam 状态与更新顺序保持原始。",
              "- 是否减少有害更新/损害时延：以 Type III/IV 与末500 Reward/SR/时延实测为准（见上表与第2节）；投影后 cosine 趋近 0 本身不作为有效证明。",
              "- 逐500 Episode 阶段表见 `data/d1_gradient_stats_by_phase.csv`，图5源数据见 `plots/source/fig5_source.csv`。",
              ""]
    # ---------- section 6 D3 diagnostics ----------
    lines += ["## 6. PPO-D3 差异化时序信用分配诊断", ""]
    rows = []
    for alg in ("Original_PPO", "PPO_D3"):
        l10 = credit_map(d3_rem, alg, "1-10"); r100 = credit_map(d3_rem, alg, "100+")
        s_succ = next((r for r in d3_sf if r.get("algorithm") == alg and r.get("group") == "success"), {})
        s_fail = next((r for r in d3_sf if r.get("algorithm") == alg and r.get("group") == "failure"), {})
        rows.append([alg, fmt(l10), fmt(r100), fmt(s_succ.get("mean_abs_advS_used")), fmt(s_fail.get("mean_abs_advS_used")),
                     fmt(d3_sum_map.get((alg, "mean_abs_advS_used"))), fmt(d3_sum_map.get((alg, "mean_abs_advL_used"))),
                     fmt(d3_sum_map.get((alg, "var_rawJ")), 6), fmt(d3_sum_map.get((alg, "var_advJ_used")), 6)])
    lines += [md_table(["算法", "剩余1-10步 mean|A_S| used", "剩余100+步 mean|A_S| used", "成功任务 mean|A_S|", "失败任务 mean|A_S|", "全complete mean|A_S|", "全complete mean|A_L|", "原始联合优势方差", "归一化联合优势方差"], rows), ""]
    # KL/clip phase means last etc
    def kl_mean(alg, field):
        vals = [fnum(r.get(field)) for r in d3_kl if r.get("algorithm") == alg]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    lines += [f"- 信用分配验证：M1 value proxy 与残差分配保持；lambda_S=1.00, lambda_L=0.99 时原始联合优势最大变化 {fmt(((summary.get('d3_update_diagnostics') or {}).get('max_adv_D3_vs_total_raw_err')), 4)}；lambda_S=lambda_L=0.99 恢复测试（历史真实 residual buffer）参数最大误差 {fmt(((audit.get('d3_recovery_lambda_099') or {}).get('full') or {}).get('param_max_abs_err'), 3)}，截断前缀 {fmt(((audit.get('d3_recovery_lambda_099') or {}).get('truncated_prefix') or {}).get('param_max_abs_err'), 3)}。",
              f"- Critic 目标保持原始联合奖励 GAE lambda=0.99（`returns=A_total_raw+V`），未随 actor lambda_S 改变；D3 无 D1 投影、无额外网络层、无奖励/环境修改。",
              f"- PPO KL/clip 均值：Original approx_kl={fmt(kl_mean('Original_PPO','approx_kl_mean'),5)}、clip={fmt(kl_mean('Original_PPO','clip_fraction_mean'),5)}；PPO-D3 approx_kl={fmt(kl_mean('PPO_D3','approx_kl_mean'),5)}、clip={fmt(kl_mean('PPO_D3','clip_fraction_mean'),5)}；逐阶段见 `data/d3_kl_clip_by_phase.csv` 与图6源数据 `plots/source/fig6_source.csv`。",
              "- 是否改善长时序成功信用/是否保持时延与 SR：以剩余步数成功优势、成功/失败任务优势、联合优势方差与末500真实训练指标综合判定；不能仅凭 lambda_S=1.0 宣称已解决长期信用分配。",
              ""]
    # ---------- section 7 15 Q&A ----------
    lines += ["## 7. 15 个关键问题逐项回答", ""]
    def cmp_sentence(key, base="Original_PPO", w=lastW):
        return (f"末500 Reward {fmt(wv(key,w,'reward_mean'))} vs Orig {fmt(wv(base,w,'reward_mean'))}（Δ {delta_str(wv(key,w,'reward_mean'), wv(base,w,'reward_mean'))}），"
                f"SR {fmt(wv(key,w,'sr_pct'),2,pct=True)} vs {fmt(wv(base,w,'sr_pct'),2,pct=True)}（Δ {delta_str(wv(key,w,'sr_pct'), wv(base,w,'sr_pct'),2,pp=True)}），"
                f"时延 {fmt(wv(key,w,'success_avg_single_step_latency_ms'),2,suffix=' ms')} vs {fmt(wv(base,w,'success_avg_single_step_latency_ms'),2,suffix=' ms')}（Δ {delta_str(wv(key,w,'success_avg_single_step_latency_ms'), wv(base,w,'success_avg_single_step_latency_ms'),2,suffix=' ms')}）")
    lines.append(f"**Q1 三层256固定学习率是否改善PPO训练效果？** 训练日志对照：PPO-NetDepth-FixedLR {cmp_sentence('PPO_NetDepth_FixedLR')}；首500→末500 Reward提升 {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_diff_last_minus_first'))} vs Original {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}。是否“改善”按指标分别判断，未混同。")
    lines.append(f"**Q2 相比原始PPO，奖励提升幅度是否增加？** PPO-NetDepth-FixedLR 首500→末500 Reward 绝对提升 {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_diff_last_minus_first'))} vs Original {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}；相对提升 {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)} vs {fmt((stab.get('Original_PPO') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)}。")
    lines.append(f"**Q3 相比原始PPO，奖励是否更加稳定收敛？** 末1000 M100 Reward std：PPO-NetDepth {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('last1000_m100_reward_std'))} vs Original {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}；M200 std {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('last1000_m200_reward_std'))} vs {fmt((stab.get('Original_PPO') or {}).get('last1000_m200_reward_std'))}；末1000斜率 {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('last1000_m100_reward_slope_per_episode'),7)} vs {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_slope_per_episode'),7)}/ep。")
    lines.append(f"**Q4 PPO-NetDepth-FixedLR能否在相同网络配置下超过DDPG、SAC、TD3和DDQN？** 同三层256固定LR 五算法末500 Reward：DDQN {fmt(getf('DDQN-NetDepth-FixedLR',lastW).get('reward_mean'))}、DDPG {fmt(getf('DDPG-NetDepth-FixedLR',lastW).get('reward_mean'))}、TD3 {fmt(getf('TD3-NetDepth-FixedLR',lastW).get('reward_mean'))}、SAC {fmt(getf('SAC-NetDepth-FixedLR',lastW).get('reward_mean'))}、PPO-NetDepth {fmt(getf('PPO-NetDepth-FixedLR',lastW).get('reward_mean'))}；排序第一为 {five_best}，末位为 {five_worst}。按真实数值回答“能否超过”。")
    lines.append(f"**Q5 PPO-D1是否真实减少梯度冲突造成的有害更新？** 实际更新类型：Original Type III {fmt(orig_d1.get('type_III_frac_all'),4)}、Type IV {fmt(orig_d1.get('type_IV_frac_all'),4)}；D1 Type III {fmt(d1_overall.get('type_III_frac_all'),4)}、Type IV {fmt(d1_overall.get('type_IV_frac_all'),4)}；冲突/强冲突 {fmt(d1_overall.get('conflict_frac_valid'),4)}/{fmt(d1_overall.get('strong_conflict_frac_valid'),4)} vs {fmt(orig_d1.get('conflict_frac_valid'),4)}/{fmt(orig_d1.get('strong_conflict_frac_valid'),4)}；实际应用投影 {fmt(d1_overall.get('projection_applied_ratio'),4)}。Type III/IV 变化给出直接证据，但不以投影后 cosine≈0 作为有效性证明。")
    lines.append(f"**Q6 PPO-D1是否出现保护SR但损害时延的现象？** 末500 D1 SR {fmt(wv('PPO_D1',lastW,'sr_pct'),2,pct=True)}（vs Orig {fmt(wv('Original_PPO',lastW,'sr_pct'),2,pct=True)}），时延 {fmt(wv('PPO_D1',lastW,'success_avg_single_step_latency_ms'),2,suffix=' ms')}（vs Orig {fmt(wv('Original_PPO',lastW,'success_avg_single_step_latency_ms'),2,suffix=' ms')}）；Reward {fmt(wv('PPO_D1',lastW,'reward_mean'))} vs {fmt(wv('Original_PPO',lastW,'reward_mean'))}。按这三项是否出现“SR提高且时延延长/奖励退化”判断。")
    lines.append(f"**Q7 PPO-D3是否增强长时序导航成功信用信号？** 剩余100+步 mean|A_S| used：Original {fmt(credit_map(d3_rem,'Original_PPO','100+'))} → D3 {fmt(credit_map(d3_rem,'PPO_D3','100+'))}；剩余1-10步 {fmt(credit_map(d3_rem,'Original_PPO','1-10'))} → {fmt(credit_map(d3_rem,'PPO_D3','1-10'))}；成功任务 mean|A_S| {fmt(credit_map(d3_sf,'Original_PPO','success','mean_abs_advS_used'))} → {fmt(credit_map(d3_sf,'PPO_D3','success','mean_abs_advS_used'))}；失败任务 {fmt(credit_map(d3_sf,'Original_PPO','failure','mean_abs_advS_used'))} → {fmt(credit_map(d3_sf,'PPO_D3','failure','mean_abs_advS_used'))}。")
    lines.append(f"**Q8 PPO-D3是否提高成功率，同时保持时延优化能力？** 末500 D3 SR {fmt(wv('PPO_D3',lastW,'sr_pct'),2,pct=True)} vs Orig {fmt(wv('Original_PPO',lastW,'sr_pct'),2,pct=True)}（Δ {delta_str(wv('PPO_D3',lastW,'sr_pct'), wv('Original_PPO',lastW,'sr_pct'),2,pp=True)}）；时延 {fmt(wv('PPO_D3',lastW,'success_avg_single_step_latency_ms'),2,suffix=' ms')} vs {fmt(wv('Original_PPO',lastW,'success_avg_single_step_latency_ms'),2,suffix=' ms')}；Reward {fmt(wv('PPO_D3',lastW,'reward_mean'))} vs {fmt(wv('Original_PPO',lastW,'reward_mean'))}。")
    lines.append(f"**Q9 两种改进是否引入新的梯度振荡或策略坍塌？** D1/D3 与 Original 的末1000 M100 Reward std：{fmt((stab.get('PPO_D1') or {}).get('last1000_m100_reward_std'))}/{fmt((stab.get('PPO_D3') or {}).get('last1000_m100_reward_std'))}/{fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}；末1000动作熵：{fmt(act_val('PPO_D1','last1000_agg_norm_entropy'))}/{fmt(act_val('PPO_D3','last1000_agg_norm_entropy'))}/{fmt(act_val('Original_PPO','last1000_agg_norm_entropy'))}；末1000高集中比例：{fmt(act_val('PPO_D1','last1000_high_concentration_ratio'))}/{fmt(act_val('PPO_D3','last1000_high_concentration_ratio'))}/{fmt(act_val('Original_PPO','last1000_high_concentration_ratio'))}；approx_kl/clip 阶段变化见 `data/d3_kl_clip_by_phase.csv` 与图5/图6。")
    lines.append(f"**Q10 各组是否存在通过牺牲SR提高奖励的现象？** 首500→末500：Original Reward {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}/SR {fmt((stab.get('Original_PPO') or {}).get('sr_improvement_pp'),2,suffix=' pp')}；PPO-NetDepth {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('reward_diff_last_minus_first'))}/{fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('sr_improvement_pp'),2,suffix=' pp')}；PPO-D1 {fmt((stab.get('PPO_D1') or {}).get('reward_diff_last_minus_first'))}/{fmt((stab.get('PPO_D1') or {}).get('sr_improvement_pp'),2,suffix=' pp')}；PPO-D3 {fmt((stab.get('PPO_D3') or {}).get('reward_diff_last_minus_first'))}/{fmt((stab.get('PPO_D3') or {}).get('sr_improvement_pp'),2,suffix=' pp')}。以 Reward 上升同时 SR 下降为观察标准，不预设。")
    lines.append(f"**Q11 哪种PPO在训练阶段同时具有较好的奖励、SR、成功单步时延和稳定性？** 综合末500 Reward/SR/时延与末1000 M100 std：Original ({fmt(wv('Original_PPO',lastW,'reward_mean'))}, {fmt(wv('Original_PPO',lastW,'sr_pct'),2,pct=True)}, {fmt(wv('Original_PPO',lastW,'success_avg_single_step_latency_ms'),2)} ms, std {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))})；PPO-NetDepth ({fmt(wv('PPO_NetDepth_FixedLR',lastW,'reward_mean'))}, {fmt(wv('PPO_NetDepth_FixedLR',lastW,'sr_pct'),2,pct=True)}, {fmt(wv('PPO_NetDepth_FixedLR',lastW,'success_avg_single_step_latency_ms'),2)} ms, std {fmt((stab.get('PPO_NetDepth_FixedLR') or {}).get('last1000_m100_reward_std'))})；PPO-D1 ({fmt(wv('PPO_D1',lastW,'reward_mean'))}, {fmt(wv('PPO_D1',lastW,'sr_pct'),2,pct=True)}, {fmt(wv('PPO_D1',lastW,'success_avg_single_step_latency_ms'),2)} ms, std {fmt((stab.get('PPO_D1') or {}).get('last1000_m100_reward_std'))})；PPO-D3 ({fmt(wv('PPO_D3',lastW,'reward_mean'))}, {fmt(wv('PPO_D3',lastW,'sr_pct'),2,pct=True)}, {fmt(wv('PPO_D3',lastW,'success_avg_single_step_latency_ms'),2)} ms, std {fmt((stab.get('PPO_D3') or {}).get('last1000_m100_reward_std'))})。多指标无单一全优时按各项真实数值并列，不预设结论。")
    lines.append("**Q12 下一阶段是否值得开展PPO-E物理支配机制？** 基于本次单种子训练日志：需先看 D1/D3 是否带来可复现收益及五算法对照；在未获得跨种子与闭环证据前，不建议把 PPO-E 作为无条件主线。若本阶段显示 D1 降低 Type III 且不损时延、D3 增强长程成功信号且保持时延，可将 PPO-E 作为下一阶段候选单变量消融；否则优先修复/复验 D1/D3 假设。")
    lines.append(f"**Q13 D1和D3是否值得进行联合改进？** D1 末500 Reward/SR/时延 {fmt(wv('PPO_D1',lastW,'reward_mean'))}/{fmt(wv('PPO_D1',lastW,'sr_pct'),2,pct=True)}/{fmt(wv('PPO_D1',lastW,'success_avg_single_step_latency_ms'),2)} ms；D3 {fmt(wv('PPO_D3',lastW,'reward_mean'))}/{fmt(wv('PPO_D3',lastW,'sr_pct'),2,pct=True)}/{fmt(wv('PPO_D3',lastW,'success_avg_single_step_latency_ms'),2)} ms；Original {fmt(wv('Original_PPO',lastW,'reward_mean'))}/{fmt(wv('Original_PPO',lastW,'sr_pct'),2,pct=True)}/{fmt(wv('Original_PPO',lastW,'success_avg_single_step_latency_ms'),2)} ms。仅当两者各自相对 Original 有值得保留的正向证据且互补时，才建议后续联合消融；本实验未训练联合组，不作既成结论。")
    lines.append("**Q14 后续正式闭环测试应优先选择哪些算法？** 本实验未做闭环；若仅按训练日志筛选候选：需优先纳入五算法中末500 Reward/SR/时延/稳定性综合排名靠前者以及有明确机制证据的改进 PPO（Original/PPO-NetDepth/PPO-D1/PPO-D3 中按本次真实数值选择），并在正式闭环前预先固定 checkpoint 选择规则与评估协议；不得将本训练排名当作闭环结果。")
    lines.append(f"**Q15 当前证据是否足以支持继续以PPO作为主要改进基础，还是应该进一步考察DDPG？** 同三层256固定LR 末500 Reward：PPO-NetDepth {fmt(getf('PPO-NetDepth-FixedLR',lastW).get('reward_mean'))} vs DDPG {fmt(getf('DDPG-NetDepth-FixedLR',lastW).get('reward_mean'))}；SR：{fmt(getf('PPO-NetDepth-FixedLR',lastW).get('sr_pct'),2,pct=True)} vs {fmt(getf('DDPG-NetDepth-FixedLR',lastW).get('sr_pct'),2,pct=True)}；时延：{fmt(getf('PPO-NetDepth-FixedLR',lastW).get('success_avg_single_step_latency_ms'),2)} vs {fmt(getf('DDPG-NetDepth-FixedLR',lastW).get('success_avg_single_step_latency_ms'),2)} ms。在单种子训练日志下只能作探索性权衡；若 PPO 系列未显示稳定优势，应同步把 DDPG 纳入下一阶段候选而非预先排除。")
    lines.append("")
    # ---------- section 8 limitations ----------
    lines += ["## 8. 局限性", "",
              "- 单随机种子 seed=42，所有比较为训练日志观测，不提供跨种子统计显著性。",
              "- 仅训练日志分析；无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略或其他闭环验证，不能推断部署收益。",
              "- 原始 PPO 与四个 NetDepth baseline 均为历史真实日志复用；未重新训练对照。历史/当前均按相同 K11-A 协议，但训练时长/硬件已由历史记录与本轮实际时间分别给出。",
              "- D1 的 M1 成功价值代理是因果交叉拟合 ridge 近似，非真实 V_S；M2 敏感性在本训练组未实时计算梯度（预检/诊断审计保留 M1 结构）；投影只基于一阶 minibatch 梯度，不保证长期回报。",
              "- D3 改变 actor 优势时间信用分配但未改变 critic target；A_S/A_L 仍受 V_S 代理误差影响；优势方差/奖励/SR 变化需结合真实训练日志审慎解读。",
              "- 动作集中指标不等同策略坍塌；训练曲线不能替代闭环测试。",
              ""]
    # ---------- section 9 artifacts ----------
    figs = plots_manifest.get("figures", {})
    lines += ["## 9. 产物与链接", "",
              "- 最终报告：`K11A_PPO_D_FINAL_REPORT.md`（本文件）",
              "- 完成清单：`K11A_PPO_D_COMPLETION_MANIFEST.json`",
              "- 预检/审计：`audit/preflight_audit.json`、`audit/PPO_D_IMPLEMENTATION_AUDIT.md`、`audit/NETWORK_ARCHITECTURE_AUDIT.md`、`audit/CONFIG_CONSISTENCY_AUDIT.md`、`audit/D1_GRADIENT_RECOVERY_AUDIT.md`、`audit/D3_ADVANTAGE_RECOVERY_AUDIT.md`、`audit/HISTORICAL_REFERENCE_AUDIT.md`",
              "- 冒烟/启动报告：`reports/SMOKE_TEST_REPORT.md`、`reports/FORMAL_LAUNCH_REPORT.md`",
              "- 训练导出：`ppo_netdepth_fixedlr/`、`ppo_d1/`、`ppo_d3/`（`history.jsonl.gz`、`effective_config.json`、`training_audit.json`、`checkpoint_manifest.csv`、专项 minibatch/transition 摘要 CSV.GZ）",
              "- 数据：`data/ppo_window_metrics.csv`、`data/ppo_improvements_stability.csv`、`data/ppo_four_group_window_comparison.csv`、`data/five_algorithms_netdepth_window_metrics.csv`、`data/d1_gradient_stats_by_phase.csv`、`data/d3_credit_by_remaining.csv`、`data/d3_credit_by_progress.csv`、`data/d3_credit_by_success_failure.csv`、`data/d3_credit_summary.csv`、`data/d3_advantage_variance_by_phase.csv`、`data/d3_kl_clip_by_phase.csv`、`data/d3_advantage_histograms.csv`、`data/action_concentration.csv`、`data/action_heatmap_mec_nodes.csv`、`data/action_heatmap_experts.csv`、`data/analysis_summary.json`",
              "- 图表：`plots/` PNG(320dpi)+PDF；源数据 `plots/source/fig*_source.csv`；清单 `plots/plots_manifest.json`；图列表："]
    for name, rec in figs.items():
        lines.append(f"  - `{name}`：`{Path(rec['png']).name}` / `{Path(rec['pdf']).name}`")
    lines += ["- 服务器 checkpoint/replay（大文件保留服务器）：" + "；".join(
        f"{t['task_name']}={t['run_dir']}" for t in pd.TASKS),
        "- 服务器运行/恢复日志：`/data/citynav_mec/logs/p9_k/k11a_ppo_d/`、`/data/citynav_mec/runs/p9_k/k11a_ppo_d/ops/RECOVERY_LOG.md`",
        "- GitHub 仓库：`JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`；结果提交与 pin 提交在 finalize 后写入本报告与完成清单。",
        ""]
    txt = "\n".join(lines) + "\n"
    pd.write_text_atomic(pd.ROOT / "K11A_PPO_D_FINAL_REPORT.md", txt)
    pd.write_text_atomic(pd.REPORTS / "K11A_PPO_D_FINAL_REPORT.md", txt)
    pd.write_json_atomic(pd.DATA / "report_done.json", {"time": pd.now_bjt(), "bytes": len(txt.encode("utf-8"))})
    print(json.dumps({"ok": True, "report": str(pd.ROOT / "K11A_PPO_D_FINAL_REPORT.md"),
                      "bytes": len(txt.encode("utf-8"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
