#!/usr/bin/env python3
"""Generate Chinese final report K11A_PPO_FIXEDLR_FINAL_REPORT.md (17 Q&A)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fl_common as fl

PPO_ORDER = ["Original_PPO", "PPO_FixedLR_2", "PPO_FixedLR_3"]
PPO_LABEL = {"Original_PPO": "Original PPO", "PPO_FixedLR_2": "PPO-FixedLR-2", "PPO_FixedLR_3": "PPO-FixedLR-3"}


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
    return (f"{v:.{nd}f}%" if pct else f"{v:.{nd}f}{suffix}")


def dstr(a, b, nd=4, pp=False, suffix=""):
    va, vb = fnum(a), fnum(b)
    if va is None or vb is None:
        return "NaN"
    return f"{va - vb:+.{nd}f}" + (" pp" if pp else suffix)


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    fl.ensure_dirs()
    summary = fl.read_json(fl.DATA / "analysis_summary.json", {}) or {}
    win_rows = read_csv(fl.DATA / "ppo_window_metrics.csv")
    impr = read_csv(fl.DATA / "ppo_improvements_stability.csv")
    lr_rows = read_csv(fl.DATA / "lr_consistency_summary.csv")
    upd_rows = read_csv(fl.DATA / "update_stability_by_phase.csv")
    lr_phase = read_csv(fl.DATA / "lr_by_phase.csv")
    action = read_csv(fl.DATA / "action_concentration.csv")
    seven_win = read_csv(fl.DATA / "seven_algorithms_last500_first5000.csv")
    pm = fl.read_json(fl.PLOTS / "plots_manifest.json", {}) or {}
    audit = fl.read_json(fl.AUDIT / "preflight_audit.json", {}) or {}
    wm = {(r.get("group"), r.get("window")): r for r in win_rows}
    sw = {r.get("label"): r for r in seven_win}
    def get(k, w): return wm.get((k, w), {})
    stab = summary.get("ppo_stability", {})
    act_map = {r.get("group"): r for r in action}
    def av(k, field):
        return fnum((act_map.get(k) or {}).get(field))
    lr_map = {r.get("variant"): r for r in lr_rows}
    upd_map = {(r.get("algorithm"), r.get("phase")): r for r in upd_rows}
    lr_phase_map = {(r.get("group"), r.get("phase")): r for r in lr_phase}
    # training meta
    meta = {}
    for t in fl.TASKS:
        rm = fl.read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        ts = fl.read_json(Path(t["run_dir"]) / "training_summary.json", {}) or {}
        meta[t["variant"]] = {"task_name": t["task_name"], "started_at": rm.get("started_at"),
                              "finished_at": rm.get("finished_at"), "elapsed_sec": fnum(rm.get("elapsed_sec") or ts.get("elapsed_sec")),
                              "updates": rm.get("updates") or ts.get("n_updates"), "episodes": rm.get("episodes"),
                              "run_dir": t["run_dir"], "fixed_lr": t["fixed_lr"]}
    # PPO-D comparison data
    ppo_d_win = {}
    p = Path(fl.HIST.get("ppo_d_window_metrics", "")) if fl.HIST.get("ppo_d_window_metrics") else None
    if p and p.exists():
        for r in read_csv(p):
            ppo_d_win[(r.get("group"), r.get("window"))] = r
    def pdv(key, w="4501-5000", f="reward_mean"):
        return fnum((ppo_d_win.get((key, w)) or {}).get(f))

    lines = ["# K11-A-PPO-FixedLR 最终实验报告", "",
             f"- 生成时间：{fl.now_bjt()}",
             "- 实验名称：K11-A-PPO-FixedLR；分支：`exp/citynav-mec-fixed50m-topdown`",
             "- 两组新增正式训练：`K11-A-PPO-FixedLR-2`（hidden [256,256]，固定 LR 2e-4，6000 Episode）、`K11-A-PPO-FixedLR-3`（hidden [256,256]，固定 LR 3e-4，6000 Episode），均从 Episode 0 随机初始化、seed=42，共 12000 Episode。",
             "- 历史对照：Original K11-A PPO（hidden [256,256]，LR 3e-4→1e-4 前4000线性衰减后保持1e-4），复用已验证同一条真实训练轨迹前6000 Episode（5001–6000 来自同一续训记录）。",
             "- **范围声明**：仅训练及训练日志分析；未执行 Dev-300、C1、Val-Seen、Val-Unseen、Test、固定策略或任何闭环测试；未新增其他改进/训练任务；未修改奖励/状态/动作/专家/预测器/历史结果；单随机种子（42）训练日志观测，不构成统计显著性，不将训练 SLE 代理描述为 Val-Seen 闭环 SLE。",
             ""]
    # ---- conclusions ----
    def last(k, f): return fnum(get(k, "5501-6000").get(f))
    lines += ["## 0. 结论摘要（先结论，后数据）", ""]
    lines.append(f"1. **PPO-FixedLR-2（2e-4）**：末500（5501–6000）Reward **{fmt(last('PPO_FixedLR_2','reward_mean'))}**、SR **{fmt(last('PPO_FixedLR_2','sr_pct'),2,pct=True)}**、成功单步时延 **{fmt(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'),2,suffix=' ms')}**；较 Original PPO 末500：Reward **{dstr(last('PPO_FixedLR_2','reward_mean'), last('Original_PPO','reward_mean'))}**、SR **{dstr(last('PPO_FixedLR_2','sr_pct'), last('Original_PPO','sr_pct'),2,pp=True)}**、时延 **{dstr(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'), last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}**；首500→末500 Reward提升 **{fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_diff_last_minus_first'))}**（{fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)}）。")
    lines.append(f"2. **PPO-FixedLR-3（3e-4）**：末500 Reward **{fmt(last('PPO_FixedLR_3','reward_mean'))}**、SR **{fmt(last('PPO_FixedLR_3','sr_pct'),2,pct=True)}**、成功单步时延 **{fmt(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'),2,suffix=' ms')}**；较 Original PPO 末500：Reward **{dstr(last('PPO_FixedLR_3','reward_mean'), last('Original_PPO','reward_mean'))}**、SR **{dstr(last('PPO_FixedLR_3','sr_pct'), last('Original_PPO','sr_pct'),2,pp=True)}**、时延 **{dstr(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'), last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}**；首500→末500 Reward提升 **{fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_diff_last_minus_first'))}**（{fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)}）。")
    lines.append(f"3. **Original PPO 对照**：末500 Reward **{fmt(last('Original_PPO','reward_mean'))}**、SR **{fmt(last('Original_PPO','sr_pct'),2,pct=True)}**、成功单步时延 **{fmt(last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}**；末1000（5001–6000）Reward **{fmt(get('Original_PPO','5001-6000').get('reward_mean'))}**；首500→末500 Reward提升 **{fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}**。")
    lines.append(f"4. **稳定性/动作集中（末1000）**：M100 Reward std：Original **{fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}**、Fixed2 **{fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m100_reward_std'))}**、Fixed3 **{fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m100_reward_std'))}**；动作归一化熵/最大节点份额/高集中比例：Original {fmt(av('Original_PPO','last1000_agg_norm_entropy'))}/{fmt(av('Original_PPO','last1000_max_node_share'))}/{fmt(av('Original_PPO','last1000_high_concentration_ratio'))}；Fixed2 {fmt(av('PPO_FixedLR_2','last1000_agg_norm_entropy'))}/{fmt(av('PPO_FixedLR_2','last1000_max_node_share'))}/{fmt(av('PPO_FixedLR_2','last1000_high_concentration_ratio'))}；Fixed3 {fmt(av('PPO_FixedLR_3','last1000_agg_norm_entropy'))}/{fmt(av('PPO_FixedLR_3','last1000_max_node_share'))}/{fmt(av('PPO_FixedLR_3','last1000_high_concentration_ratio'))}。标准差较小不等同收敛更好；需结合奖励水平、斜率、SR 与时延综合判断。")
    lines.append(f"5. **更新稳定性（末阶段均值，5001–6000）**：Fixed2 approx_kl={fmt((upd_map.get(('PPO-FixedLR-2','5001-5500')) or {}).get('approx_kl_mean'),5)} / {fmt((upd_map.get(('PPO-FixedLR-2','5501-6000')) or {}).get('approx_kl_mean'),5)}，clip={fmt((upd_map.get(('PPO-FixedLR-2','5501-6000')) or {}).get('clip_fraction_mean'),4)}，entropy={fmt((upd_map.get(('PPO-FixedLR-2','5501-6000')) or {}).get('policy_entropy_mean'),4)}；Fixed3 approx_kl={fmt((upd_map.get(('PPO-FixedLR-3','5001-5500')) or {}).get('approx_kl_mean'),5)} / {fmt((upd_map.get(('PPO-FixedLR-3','5501-6000')) or {}).get('approx_kl_mean'),5)}，clip={fmt((upd_map.get(('PPO-FixedLR-3','5501-6000')) or {}).get('clip_fraction_mean'),4)}，entropy={fmt((upd_map.get(('PPO-FixedLR-3','5501-6000')) or {}).get('policy_entropy_mean'),4)}。Original update-level 日志仅覆盖1–5000，5001–6000 缺失不伪造。")
    lines.append(f"6. **学习率一致性**：Fixed2 history min/max={fmt((lr_map.get('fixedlr_2') or {}).get('actual_min_lr'),6)}/{fmt((lr_map.get('fixedlr_2') or {}).get('actual_max_lr'),6)}、偏离 Episode={ (lr_map.get('fixedlr_2') or {}).get('lr_deviation_episodes','NaN') }、update层偏离={ (lr_map.get('fixedlr_2') or {}).get('update_level_lr_deviations','NaN') }；Fixed3 min/max={fmt((lr_map.get('fixedlr_3') or {}).get('actual_min_lr'),6)}/{fmt((lr_map.get('fixedlr_3') or {}).get('actual_max_lr'),6)}、偏离 Episode={ (lr_map.get('fixedlr_3') or {}).get('lr_deviation_episodes','NaN') }、update层偏离={ (lr_map.get('fixedlr_3') or {}).get('update_level_lr_deviations','NaN') }。完整审计见 `LR_CONSISTENCY_AUDIT.md` / `lr_consistency_summary.csv`。")
    lines.append("")
    # ---- section 1 ----
    lines += ["## 1. 训练完成度、网络/学习率与历史数据审计", ""]
    rows = []
    for v, key in (("fixedlr_2", "PPO_FixedLR_2"), ("fixedlr_3", "PPO_FixedLR_3")):
        m = meta[v]
        rows.append([m["task_name"], v, str(m.get("episodes")), m.get("fixed_lr"),
                     f"{(fnum(m.get('elapsed_sec')) or 0)/3600:.2f}", str(m.get("updates")),
                     m.get("started_at"), m.get("finished_at")])
    lines += [table(["任务", "variant", "Episodes", "固定LR", "耗时(h)", "updates", "开始", "完成"], rows), ""]
    lines += [f"- 预检审计 `audit/preflight_audit.json`: all_pass={audit.get('all_pass')}（{len(audit.get('checks') or [])} 项）；Original PPO vs 新实现单次更新 identity（历史真实 residual buffer，2e-4/3e-4）：参数/优化器/输出/指标误差均为 0（见 `audit/identity_update_checks.csv`）。",
              "- 网络：严格 ActorCritic17 `Linear(159,256)-ReLU-Linear(256,256)-ReLU; pi=Linear(256,10); v=Linear(256,1)`，109579 参数；共享主干、禁用项均无；优化器 Adam(betas=(0.9,0.999), eps=1e-8, weight_decay=0)。",
              "- 学习率：trainer 在每个 Episode 开始把全部优化器 param_group 设为固定目标值（2e-4 / 3e-4），不调用任何线性/余弦衰减、warmup、OneCycle、ReduceLROnPlateau 或 scheduler；保留原始 target KL 提前停止（1.5×0.02=0.03）。",
              "- 历史 Original PPO 6000 数据：`HISTORICAL_PPO_REFERENCE_AUDIT.md` 核验 5000 行 D_ppo、5000 行 GD 复现、7000 行续训前5000字段完全一致；7000行 Episode 连续 1..7000；5000→7000 续训来源 `D_ppo last.pt` episode 5000（SHA一致）；Original 对照严格取同一轨迹 1..6000；LR 3e-4→1e-4 前4000线性后保持1e-4。",
              ""]
    # ---- section 2 ----
    lines += ["## 2. 三组学习率核心训练结果（统一 1–6000；12 个 500 窗口 + 汇总窗口）", ""]
    rows = []
    for key in PPO_ORDER:
        st = stab.get(key, {}); f500 = get(key, "1-500"); l500 = get(key, "5501-6000"); l1000 = get(key, "5001-6000"); allw = get(key, "1-6000")
        rows.append([PPO_LABEL[key], fmt(f500.get("reward_mean")), fmt(l500.get("reward_mean")), fmt(l1000.get("reward_mean")),
                     fmt(st.get("reward_diff_last_minus_first")), fmt(st.get("reward_relative_improvement_pct_vs_first"), 2, pct=True),
                     fmt(f500.get("sr_pct"), 2, pct=True), fmt(l500.get("sr_pct"), 2, pct=True), fmt(st.get("sr_improvement_pp"), 2, suffix=" pp"),
                     fmt(f500.get("success_avg_single_step_latency_ms"), 2), fmt(l500.get("success_avg_single_step_latency_ms"), 2),
                     fmt(st.get("success_latency_reduction_ms"), 2), fmt(st.get("success_latency_reduction_pct"), 2, pct=True),
                     fmt(st.get("last1000_m100_reward_std")), fmt(st.get("last1000_m200_reward_std")),
                     fmt(st.get("last1000_m100_reward_slope_per_episode"), 7),
                     fmt(st.get("last1000_m200_reward_slope_per_episode"), 7),
                     fmt(st.get("reward_m100_max_drawdown_abs")), fmt(l500.get("sle_train_proxy"))])
    lines += [table(["配置", "首500 Reward", "末500 Reward", "末1000 Reward", "Reward绝对提升", "相对提升%", "首500 SR", "末500 SR", "SR提升", "首500时延ms", "末500时延ms", "时延降低ms", "时延降低%", "末1000 M100 std", "末1000 M200 std", "末1000 M100斜率", "末1000 M200斜率", "M100最大回撤", "末500 SLE_train"], rows), ""]
    lines += ["- 全窗口完整指标（平均奖励/标准差、SR、成功单步/累积时延、全任务平均单步时延、平均导航步数、成功/失败导航步数、失败类型占比、主要 MEC 节点份额、专家类型选择比例、动作归一化熵、PPO策略熵、LR min/max/mean）见 `data/ppo_window_metrics.csv`；改进/稳定性见 `data/ppo_improvements_stability.csv`。",
              "- 统计口径：平均奖励/SR 统计全部任务；成功时延仅成功任务先任务内平均再等权平均，失败/零服务不填0；无成功窗口记 NaN；SLE_train 仅为训练代理指标，不是闭环 Val-Seen 结果。",
              ""]
    # ---- section 3 per config ----
    lines += ["## 3. 逐配置分析与动作/专家集中", ""]
    for key in PPO_ORDER:
        st = stab.get(key, {}); a = st.get("action_last1000") or {}; l500 = get(key, "5501-6000")
        lines += [f"### {PPO_LABEL[key]}",
                  f"- 末500：Reward {fmt(l500.get('reward_mean'))}、SR {fmt(l500.get('sr_pct'),2,pct=True)}、成功单步时延 {fmt(l500.get('success_avg_single_step_latency_ms'),2,suffix=' ms')}、成功累积时延 {fmt(l500.get('success_avg_cumulative_latency_ms'),2,suffix=' ms')}、全任务平均单步时延 {fmt(l500.get('all_task_avg_single_step_latency_ms'),2,suffix=' ms')}、平均导航步数 {fmt(l500.get('avg_navigation_steps_all'),2)}。",
                  f"- 失败类型占比（末500，占失败任务）：out_of_bounds {fmt(l500.get('failure_share_out_of_bounds'),3)}、step_cap {fmt(l500.get('failure_share_step_cap'),3)}、premature_stop {fmt(l500.get('failure_share_premature_stop'),3)}、collision {fmt(l500.get('failure_share_collision'),3)}、zero_service {fmt(l500.get('failure_share_zero_service'),3)}、other {fmt(l500.get('failure_share_other'),3)}。",
                  f"- 动作/专家：末1000 归一化动作熵 {fmt(a.get('aggregate_normalized_entropy'))}、最大节点份额 {fmt(a.get('aggregate_max_node_share'))}、最高频 MEC 节点 {a.get('most_selected_mec_node')}、高集中 Episode 比例 {fmt(a.get('high_concentration_episode_ratio'))}、near_single={a.get('near_single_node_policy_indicator')}；专家份额={json.dumps(a.get('expert_share', {}), sort_keys=True, ensure_ascii=False)}；PPO策略熵末1000均值 {fmt(st.get('policy_entropy_mean_last1000'))}、全期均值 {fmt(st.get('policy_entropy_mean_all'))}。",
                  f"- 稳定性：末1000 M100 Reward std {fmt(st.get('last1000_m100_reward_std'))}、M200 std {fmt(st.get('last1000_m200_reward_std'))}、SR std {fmt(st.get('last1000_m100_sr_std_pct'),2)}%、时延 std {fmt(st.get('last1000_m100_latency_std_ms'),2)} ms；末1000 M100 首→末变化 {fmt(st.get('last1000_m100_reward_first_to_last'))}、斜率 {fmt(st.get('last1000_m100_reward_slope_per_episode'),7)}/ep；最大回撤 {fmt(st.get('reward_m100_max_drawdown_abs'))}。是否策略坍塌需结合 SR/奖励是否同步恶化判断，不仅依据动作集中。",
                  ""]
    # ---- section 4 LR/update stability ----
    lines += ["## 4. 学习率与 PPO 更新稳定性", ""]
    rows = []
    for key in PPO_ORDER:
        label = PPO_LABEL[key]
        for ph in ("1-500", "2001-2500", "3501-4000", "4501-5000", "5001-5500", "5501-6000"):
            r = upd_map.get((label, ph), {})
            lrp = lr_phase_map.get((key, ph), {})
            rows.append([label, ph, fmt(lrp.get("lr_mean"), 7), fmt(r.get("approx_kl_mean"), 5), fmt(r.get("clip_fraction_mean"), 4),
                         fmt(r.get("policy_entropy_mean"), 4), fmt(r.get("gradient_norm_before_clip_mean"), 4),
                         fmt(r.get("gradient_norm_after_clip_mean"), 4), fmt(r.get("value_loss_mean"), 5),
                         fmt(r.get("explained_variance_mean"), 4), r.get("actual_ppo_epochs_mean", "—"),
                         r.get("target_kl_early_stop_count", "—"), r.get("note_missing", "")[:40]])
    lines += [table(["配置", "阶段", "LR均值", "approx_kl", "clip_fraction", "policy_entropy", "grad_before_clip", "grad_after_clip", "value_loss", "explained_var", "actual_ppo_epochs", "early_stop_count", "缺失说明"], rows), ""]
    # full per-update early stop summary from update_stability rows
    for label in ("PPO-FixedLR-2", "PPO-FixedLR-3"):
        tot_es = sum(int(float(r.get("target_kl_early_stop_count") or 0)) for r in upd_rows if r.get("algorithm") == label)
        tot_u = sum(int(float(r.get("n_updates_available") or 0)) for r in upd_rows if r.get("algorithm") == label)
        upd_lrs = [fnum(r.get("update_learning_rate_mean")) for r in upd_rows if r.get("algorithm") == label]
        lines.append(f"- {label}: 总 update 数（分阶段累计）={tot_u}，target KL 早停 update 数={tot_es}；各阶段 update LR 均值非空范围="
                     f"{fmt(min([x for x in upd_lrs if x is not None]) if any(x is not None for x in upd_lrs) else None,7)}–{fmt(max([x for x in upd_lrs if x is not None]) if any(x is not None for x in upd_lrs) else None,7)}。逐阶段完整数据见 `data/update_stability_by_phase.csv`，学习率逐阶段见 `data/lr_by_phase.csv`；图3源数据 `plots/source/fig3_source.csv`。")
    lines.append("- Original PPO 更新级日志仅来自历史 GD 诊断（覆盖 Episode 1–5000）；5001–6000 更新级指标缺失，图中/表中明确留空，不推算、不伪造。Original 缺失字段（after-clip norm、explained variance、target-KL 早停标志）同样按缺失处理。")
    lines.append("")
    # ---- section 5 seven algorithms ----
    lines += ["## 5. 历史四算法（三层256固定1e-4）与三组 PPO 学习率配置对比（统一前5000）", ""]
    rows = []
    for label in ["DDQN-NetDepth-FixedLR", "DDPG-NetDepth-FixedLR", "TD3-NetDepth-FixedLR", "SAC-NetDepth-FixedLR",
                  "Original PPO", "PPO-FixedLR-2", "PPO-FixedLR-3"]:
        r = sw.get(label, {})
        rows.append([label, fmt(r.get("reward_mean")), fmt(r.get("sr_pct"),2,pct=True),
                     fmt(r.get("success_avg_single_step_latency_ms"),2), fmt(r.get("sle_train_proxy")),
                     "3×256 固定1e-4" if "NetDepth" in label else "2×256 不同LR配置"])
    lines += [table(["算法", "前5000末500 Reward", "SR", "成功单步时延ms", "SLE_train代理", "网络/学习率说明"], rows), ""]
    lines += ["- 注意：四种非PPO算法为三层256（[256,256,256]）固定 LR 1e-4；三种PPO为两层256（[256,256]）不同学习率配置（Original 衰减、Fixed2/3 固定）；**不是完全相同网络配置的严格单变量对照**，不得据此把差异单独归因于算法或深度。",
              "- 源数据见 `data/seven_algorithms_curves_first5000.csv`、`data/seven_algorithms_last500_first5000.csv`；图6/图6b源数据 `plots/source/fig6_source.csv`。",
              ""]
    # ---- section 6 17 Q&A ----
    lines += ["## 6. 17 个关键问题逐项回答", ""]
    def cmp_last(key, base="Original_PPO"):
        return (f"末500 Reward {fmt(last(key,'reward_mean'))} vs {fmt(last(base,'reward_mean'))}（Δ {dstr(last(key,'reward_mean'), last(base,'reward_mean'))}），"
                f"SR {fmt(last(key,'sr_pct'),2,pct=True)} vs {fmt(last(base,'sr_pct'),2,pct=True)}（Δ {dstr(last(key,'sr_pct'), last(base,'sr_pct'),2,pp=True)}），"
                f"时延 {fmt(last(key,'success_avg_single_step_latency_ms'),2,suffix=' ms')} vs {fmt(last(base,'success_avg_single_step_latency_ms'),2,suffix=' ms')}（Δ {dstr(last(key,'success_avg_single_step_latency_ms'), last(base,'success_avg_single_step_latency_ms'),2,suffix=' ms')}）")
    lines.append(f"**Q1 固定2e-4是否优于原始衰减学习率？** 训练日志对照：{cmp_last('PPO_FixedLR_2')}；首500→末500 Reward提升 {fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_diff_last_minus_first'))} vs Original {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}；按指标分别判断，未预设。")
    lines.append(f"**Q2 固定3e-4是否优于原始衰减学习率？** {cmp_last('PPO_FixedLR_3')}；首500→末500 Reward提升 {fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_diff_last_minus_first'))} vs Original {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}。")
    lines.append(f"**Q3 哪种学习率的奖励提升幅度最大？** 首500→末500 Reward 绝对提升：Original {fmt((stab.get('Original_PPO') or {}).get('reward_diff_last_minus_first'))}、Fixed2 {fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_diff_last_minus_first'))}、Fixed3 {fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_diff_last_minus_first'))}；相对提升：{fmt((stab.get('Original_PPO') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_relative_improvement_pct_vs_first'),2,pct=True)}。")
    lines.append(f"**Q4 哪种学习率的最终奖励最高？** 末500 Reward：Original {fmt(last('Original_PPO','reward_mean'))}、Fixed2 {fmt(last('PPO_FixedLR_2','reward_mean'))}、Fixed3 {fmt(last('PPO_FixedLR_3','reward_mean'))}；末1000（5001–6000）Reward：{fmt(get('Original_PPO','5001-6000').get('reward_mean'))} / {fmt(get('PPO_FixedLR_2','5001-6000').get('reward_mean'))} / {fmt(get('PPO_FixedLR_3','5001-6000').get('reward_mean'))}。")
    lines.append(f"**Q5 哪种学习率的奖励收敛最稳定？** 末1000 M100 Reward std：Original {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}、Fixed2 {fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m100_reward_std'))}、Fixed3 {fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m100_reward_std'))}；M200 std：{fmt((stab.get('Original_PPO') or {}).get('last1000_m200_reward_std'))} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m200_reward_std'))} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m200_reward_std'))}；M100斜率：{fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_slope_per_episode'),7)} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m100_reward_slope_per_episode'),7)} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m100_reward_slope_per_episode'),7)}；最大回撤：{fmt((stab.get('Original_PPO') or {}).get('reward_m100_max_drawdown_abs'))} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_m100_max_drawdown_abs'))} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_m100_max_drawdown_abs'))}。不能仅以 std 较小认定更好，需结合水平/斜率/SR/时延。")
    lines.append(f"**Q6 哪种学习率的SR最高？** 末500 SR：Original {fmt(last('Original_PPO','sr_pct'),2,pct=True)}、Fixed2 {fmt(last('PPO_FixedLR_2','sr_pct'),2,pct=True)}、Fixed3 {fmt(last('PPO_FixedLR_3','sr_pct'),2,pct=True)}；首500→末500 SR 变化：{fmt((stab.get('Original_PPO') or {}).get('sr_improvement_pp'),2,suffix=' pp')} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('sr_improvement_pp'),2,suffix=' pp')} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('sr_improvement_pp'),2,suffix=' pp')}。")
    lines.append(f"**Q7 哪种学习率更有效降低成功任务平均单步时延？** 末500 成功单步时延：Original {fmt(last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}、Fixed2 {fmt(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'),2,suffix=' ms')}、Fixed3 {fmt(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'),2,suffix=' ms')}；首500→末500时延降低：{fmt((stab.get('Original_PPO') or {}).get('success_latency_reduction_ms'),2,suffix=' ms')} / {fmt((stab.get('PPO_FixedLR_2') or {}).get('success_latency_reduction_ms'),2,suffix=' ms')} / {fmt((stab.get('PPO_FixedLR_3') or {}).get('success_latency_reduction_ms'),2,suffix=' ms')}。")
    lines.append(f"**Q8 较高固定学习率是否突破原始PPO在5000轮之后的奖励平台？** 末500（5501–6000）vs Original：Fixed2 {dstr(last('PPO_FixedLR_2','reward_mean'), last('Original_PPO','reward_mean'))}、Fixed3 {dstr(last('PPO_FixedLR_3','reward_mean'), last('Original_PPO','reward_mean'))}；末1000（5001–6000）vs Original：Fixed2 {dstr(get('PPO_FixedLR_2','5001-6000').get('reward_mean'), get('Original_PPO','5001-6000').get('reward_mean'))}、Fixed3 {dstr(get('PPO_FixedLR_3','5001-6000').get('reward_mean'), get('Original_PPO','5001-6000').get('reward_mean'))}；Original 自身 4501–5000 → 5501–6000 变化 {fmt((fnum(get('Original_PPO','5501-6000').get('reward_mean')) or 0) - (fnum(get('Original_PPO','4501-5000').get('reward_mean')) or 0))}。")
    def reward_sr_case(key):
        st = stab.get(key, {})
        return (f"Reward {fmt(st.get('reward_diff_last_minus_first'))}/SR {fmt(st.get('sr_improvement_pp'),2,suffix=' pp')}")
    lines.append(f"**Q9 是否存在牺牲SR换取低时延的行为？** 首500→末500：Original {reward_sr_case('Original_PPO')}、Fixed2 {reward_sr_case('PPO_FixedLR_2')}、Fixed3 {reward_sr_case('PPO_FixedLR_3')}；末500时延与 Original 差：Fixed2 {dstr(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'), last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}、Fixed3 {dstr(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'), last('Original_PPO','success_avg_single_step_latency_ms'),2,suffix=' ms')}；若 Reward/SR 与低时延权衡出现不一致，按上述数值分别报告，不预设。")
    lines.append(f"**Q10 是否存在较高固定学习率导致的策略振荡、动作集中或策略坍塌？** 末1000 M100 Reward std：Original {fmt((stab.get('Original_PPO') or {}).get('last1000_m100_reward_std'))}、Fixed2 {fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m100_reward_std'))}、Fixed3 {fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m100_reward_std'))}；最大回撤：{fmt((stab.get('Original_PPO') or {}).get('reward_m100_max_drawdown_abs'))}/{fmt((stab.get('PPO_FixedLR_2') or {}).get('reward_m100_max_drawdown_abs'))}/{fmt((stab.get('PPO_FixedLR_3') or {}).get('reward_m100_max_drawdown_abs'))}；末1000动作归一化熵：{fmt(av('Original_PPO','last1000_agg_norm_entropy'))}/{fmt(av('PPO_FixedLR_2','last1000_agg_norm_entropy'))}/{fmt(av('PPO_FixedLR_3','last1000_agg_norm_entropy'))}；最高节点份额：{fmt(av('Original_PPO','last1000_max_node_share'))}/{fmt(av('PPO_FixedLR_2','last1000_max_node_share'))}/{fmt(av('PPO_FixedLR_3','last1000_max_node_share'))}；高集中比例：{fmt(av('Original_PPO','last1000_high_concentration_ratio'))}/{fmt(av('PPO_FixedLR_2','last1000_high_concentration_ratio'))}/{fmt(av('PPO_FixedLR_3','last1000_high_concentration_ratio'))}；PPO策略熵末1000均值：{fmt((stab.get('Original_PPO') or {}).get('policy_entropy_mean_last1000'))}/{fmt((stab.get('PPO_FixedLR_2') or {}).get('policy_entropy_mean_last1000'))}/{fmt((stab.get('PPO_FixedLR_3') or {}).get('policy_entropy_mean_last1000'))}。动作集中不等同策略坍塌，需结合SR/奖励是否同步恶化判断。")
    def klvals(key):
        return [fnum((upd_map.get((key, ph)) or {}).get("approx_kl_mean")) for ph in ("5001-5500", "5501-6000")]
    def clipvals(key):
        return [fnum((upd_map.get((key, ph)) or {}).get("clip_fraction_mean")) for ph in ("5001-5500", "5501-6000")]
    def gnvals(key):
        return [fnum((upd_map.get((key, ph)) or {}).get("gradient_norm_before_clip_mean")) for ph in ("5001-5500", "5501-6000")]
    def es_count(key):
        return sum(int(float(r.get("target_kl_early_stop_count") or 0)) for r in upd_rows if r.get("algorithm") == key)
    lines.append(f"**Q11 固定学习率对KL、Entropy、Gradient Norm、Clip Fraction和提前停止频率有什么影响？** 5001–5500/5501–6000 阶段均值：Fixed2 approx_kl {fmt(klvals('PPO-FixedLR-2')[0],5)}/{fmt(klvals('PPO-FixedLR-2')[1],5)}、clip {fmt(clipvals('PPO-FixedLR-2')[0],4)}/{fmt(clipvals('PPO-FixedLR-2')[1],4)}、grad_before {fmt(gnvals('PPO-FixedLR-2')[0],4)}/{fmt(gnvals('PPO-FixedLR-2')[1],4)}、early_stop累计 {es_count('PPO-FixedLR-2')}；Fixed3 approx_kl {fmt(klvals('PPO-FixedLR-3')[0],5)}/{fmt(klvals('PPO-FixedLR-3')[1],5)}、clip {fmt(clipvals('PPO-FixedLR-3')[0],4)}/{fmt(clipvals('PPO-FixedLR-3')[1],4)}、grad_before {fmt(gnvals('PPO-FixedLR-3')[0],4)}/{fmt(gnvals('PPO-FixedLR-3')[1],4)}、early_stop累计 {es_count('PPO-FixedLR-3')}；entropy 末段 Fixed2 {fmt((upd_map.get(('PPO-FixedLR-2','5501-6000')) or {}).get('policy_entropy_mean'),4)}、Fixed3 {fmt((upd_map.get(('PPO-FixedLR-3','5501-6000')) or {}).get('policy_entropy_mean'),4)}；Original更新级日志只到5000，5001–6000缺失不可比（缺失不伪造），1–5000对比见 `data/update_stability_by_phase.csv` 与图3。")
    lines.append(f"**Q12 固定2e-4与3e-4哪一个更适合作为后续PPO改进实验的基础配置？** 基于本次单种子训练日志：末500 Reward Fixed2 {fmt(last('PPO_FixedLR_2','reward_mean'))} vs Fixed3 {fmt(last('PPO_FixedLR_3','reward_mean'))}；SR {fmt(last('PPO_FixedLR_2','sr_pct'),2,pct=True)} vs {fmt(last('PPO_FixedLR_3','sr_pct'),2,pct=True)}；时延 {fmt(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'),2,suffix=' ms')} vs {fmt(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'),2,suffix=' ms')}；末1000 M100 std {fmt((stab.get('PPO_FixedLR_2') or {}).get('last1000_m100_reward_std'))} vs {fmt((stab.get('PPO_FixedLR_3') or {}).get('last1000_m100_reward_std'))}；early_stop {es_count('PPO-FixedLR-2')} vs {es_count('PPO-FixedLR-3')}；KL/clip见Q11。若某配置在奖励/SR/时延/稳定性综合更优且更新更稳定，可作为后续基础；本报告不预设单一答案。")
    lines.append(f"**Q13 与历史三层256固定1e-4的四种DRL相比，PPO的训练效果是否得到改善？** 前5000末500 Reward：DDQN {fmt(sw.get('DDQN-NetDepth-FixedLR',{}).get('reward_mean'))}、DDPG {fmt(sw.get('DDPG-NetDepth-FixedLR',{}).get('reward_mean'))}、TD3 {fmt(sw.get('TD3-NetDepth-FixedLR',{}).get('reward_mean'))}、SAC {fmt(sw.get('SAC-NetDepth-FixedLR',{}).get('reward_mean'))} vs PPO Original {fmt(sw.get('Original PPO',{}).get('reward_mean'))}、Fixed2 {fmt(sw.get('PPO-FixedLR-2',{}).get('reward_mean'))}、Fixed3 {fmt(sw.get('PPO-FixedLR-3',{}).get('reward_mean'))}；注意网络/学习率配置不同（非PPO为3×256固定1e-4，PPO为2×256不同LR），不是严格同配置对照，若差异存在需按真实数值解读，不单独归因算法。")
    lines.append(f"**Q14 与此前Original PPO及PPO-D1、PPO-D3已有有效结果相比，哪种配置更值得继续研究？** 同为前5000（4501–5000）窗口：Original {fmt(pdv('Original_PPO'))}/{fmt(pdv('Original_PPO','4501-5000','sr_pct'),2,pct=True)}/{fmt(pdv('Original_PPO','4501-5000','success_avg_single_step_latency_ms'),2)} ms；PPO-D1 {fmt(pdv('PPO_D1'))}/{fmt(pdv('PPO_D1','4501-5000','sr_pct'),2,pct=True)}/{fmt(pdv('PPO_D1','4501-5000','success_avg_single_step_latency_ms'),2)} ms；PPO-D3 {fmt(pdv('PPO_D3'))}/{fmt(pdv('PPO_D3','4501-5000','sr_pct'),2,pct=True)}/{fmt(pdv('PPO_D3','4501-5000','success_avg_single_step_latency_ms'),2)} ms（来自 PPO-D 已推送结果，只读复用）；本次 FixedLR-2 {fmt(get('PPO_FixedLR_2','4501-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_2','4501-5000').get('sr_pct'),2,pct=True)}/{fmt(get('PPO_FixedLR_2','4501-5000').get('success_avg_single_step_latency_ms'),2)} ms、FixedLR-3 {fmt(get('PPO_FixedLR_3','4501-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_3','4501-5000').get('sr_pct'),2,pct=True)}/{fmt(get('PPO_FixedLR_3','4501-5000').get('success_avg_single_step_latency_ms'),2)} ms。按同窗口多指标真实数值决定更值得继续研究的方向，不预设；PPO-D1/D3为不同算法改动，与固定LR单变量实验不同。")
    lines.append(f"**Q15 4000、5000、6000 Episode三个训练预算对PPO训练效果有什么区别？** 各配置区间 Reward/SR/成功时延：Original 3001–4000={fmt(get('Original_PPO','3001-4000').get('reward_mean'))}/{fmt(get('Original_PPO','3001-4000').get('sr_pct'),2,pct=True)}/{fmt(get('Original_PPO','3001-4000').get('success_avg_single_step_latency_ms'),2)}，4001–5000={fmt(get('Original_PPO','4001-5000').get('reward_mean'))}/{fmt(get('Original_PPO','4001-5000').get('sr_pct'),2,pct=True)}/{fmt(get('Original_PPO','4001-5000').get('success_avg_single_step_latency_ms'),2)}，5001–6000={fmt(get('Original_PPO','5001-6000').get('reward_mean'))}/{fmt(get('Original_PPO','5001-6000').get('sr_pct'),2,pct=True)}/{fmt(get('Original_PPO','5001-6000').get('success_avg_single_step_latency_ms'),2)}；Fixed2={fmt(get('PPO_FixedLR_2','3001-4000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_2','4001-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_2','5001-6000').get('reward_mean'))}（Reward）；Fixed3={fmt(get('PPO_FixedLR_3','3001-4000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_3','4001-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_3','5001-6000').get('reward_mean'))}。累积预算 1–4000 / 1–5000 / 1–6000 Reward：Original {fmt(get('Original_PPO','1-4000').get('reward_mean'))}/{fmt(get('Original_PPO','1-5000').get('reward_mean'))}/{fmt(get('Original_PPO','1-6000').get('reward_mean'))}；Fixed2 {fmt(get('PPO_FixedLR_2','1-4000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_2','1-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_2','1-6000').get('reward_mean'))}；Fixed3 {fmt(get('PPO_FixedLR_3','1-4000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_3','1-5000').get('reward_mean'))}/{fmt(get('PPO_FixedLR_3','1-6000').get('reward_mean'))}。完整统计见 `data/ppo_window_metrics.csv`（含所有18窗口）。")
    lines.append("**Q16 后续是否建议继续开展信用分配和MEC物理支配机制的联合改进？** 本次实验仅检验固定学习率单变量，不包含信用分配/物理支配机制改动；建议依据本次固定LR结果先选出更合适的PPO基础学习率配置，再在独立单变量实验中验证信用分配或物理支配机制，最后才考虑联合改进；在本次单种子训练证据与缺失闭环验证的前提下，不建议直接跳过基础配置选择进行多因素联合；不预设联合改进有效。")
    lines.append(f"**Q17 从当前训练证据来看，哪一组最值得优先进入后续独立闭环测试？** 训练末500指标：Original {fmt(last('Original_PPO','reward_mean'))}/{fmt(last('Original_PPO','sr_pct'),2,pct=True)}/{fmt(last('Original_PPO','success_avg_single_step_latency_ms'),2)} ms；Fixed2 {fmt(last('PPO_FixedLR_2','reward_mean'))}/{fmt(last('PPO_FixedLR_2','sr_pct'),2,pct=True)}/{fmt(last('PPO_FixedLR_2','success_avg_single_step_latency_ms'),2)} ms；Fixed3 {fmt(last('PPO_FixedLR_3','reward_mean'))}/{fmt(last('PPO_FixedLR_3','sr_pct'),2,pct=True)}/{fmt(last('PPO_FixedLR_3','success_avg_single_step_latency_ms'),2)} ms；结合训练稳定性/更新稳定性（Q5/Q10/Q11）按多指标综合排序选择候选；本训练排名不等同闭环结果，后续独立闭环需预注册评估协议与checkpoint规则，不得将训练SLE代理当作Val-Seen闭环SLE。")
    lines.append("")
    # ---- limitations ----
    lines += ["## 7. 局限性", "",
              "- 单随机种子 seed=42，所有比较为训练日志观测，不提供跨种子统计显著性；不得将结果宣称为统计显著。",
              "- 仅训练日志分析；无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环测试；训练SLE代理不是闭环SLE。",
              "- Original PPO 为历史真实日志复用；其更新级诊断日志仅覆盖 Episode 1–5000，5001–6000 及部分字段缺失，已明确标注、未伪造/推算。",
              "- 与四层/三层非PPO历史算法的图6对比并非完全相同网络/学习率配置的严格对照，不能把差异单独归因于某一因素。",
              "- 平均成功单步时延按成功任务先任务内平均再等权平均；失败/零服务不填0；无成功窗口为NaN。",
              "- 固定LR高于原始早期LR（3e-4在FixedLR-3保持全程而原衰减到1e-4；FixedLR-2保持2e-4）为单变量LR设置；不预设固定LR一定优于衰减LR。",
              ""]
    # ---- artifacts ----
    figs = pm.get("figures", {})
    lines += ["## 8. 产物与链接", "",
              "- 最终报告：`K11A_PPO_FIXEDLR_FINAL_REPORT.md`；完成清单：`K11A_PPO_FIXEDLR_COMPLETION_MANIFEST.json`",
              "- 学习率一致审计：`LR_CONSISTENCY_AUDIT.md`、`lr_consistency_summary.csv`",
              "- 预检/历史/审计：`audit/preflight_audit.json`、`audit/K11A_PPO_FIXEDLR_IMPLEMENTATION_AUDIT.md`、`audit/NETWORK_LR_AUDIT.md`、`audit/HISTORICAL_PPO_REFERENCE_AUDIT.md`、`audit/identity_update_checks.json`、`reports/SMOKE_TEST_REPORT.md`、`reports/FORMAL_LAUNCH_REPORT.md`",
              "- 训练导出：`ppo_fixedlr_2/`、`ppo_fixedlr_3/`（`history.jsonl.gz`、`effective_config.json`、`training_audit.json`、`checkpoint_manifest.csv`、`minibatches.csv.gz`、`updates_summary.csv.gz`）",
              "- 数据：`data/ppo_window_metrics.csv`、`data/ppo_improvements_stability.csv`、`data/ppo_curves_m100_m150_m200.csv`、`data/action_concentration.csv`、`data/action_heatmap_mec_nodes.csv`、`data/action_heatmap_experts.csv`、`data/update_stability_by_phase.csv`、`data/lr_by_phase.csv`、`data/seven_algorithms_curves_first5000.csv`、`data/seven_algorithms_last500_first5000.csv`、`data/analysis_summary.json`",
              "- 图表（PNG 320dpi + PDF + 源CSV）：`plots/`、`plots/source/`、`plots/plots_manifest.json`："]
    for name, rec in figs.items():
        lines.append(f"  - `{name}`：`{Path(rec['png']).name}` / `{Path(rec['pdf']).name}`")
    lines += ["- 服务器大型 checkpoint/replay（保留服务器供后续 Dev-300/闭环测试）：" + "；".join(f"{t['task_name']}={t['run_dir']}" for t in fl.TASKS),
              "- 服务器运行/恢复日志：`/data/citynav_mec/logs/p9_k/k11a_ppo_fixedlr/`、`/data/citynav_mec/runs/p9_k/k11a_ppo_fixedlr/ops/RECOVERY_LOG.md`",
              "- GitHub 仓库：`JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`；结果提交与 pin 提交在 finalize 后写入本报告与完成清单。",
              ""]
    txt = "\n".join(lines) + "\n"
    fl.write_text_atomic(fl.ROOT / "K11A_PPO_FIXEDLR_FINAL_REPORT.md", txt)
    fl.write_text_atomic(fl.REPORTS / "K11A_PPO_FIXEDLR_FINAL_REPORT.md", txt)
    fl.write_json_atomic(fl.DATA / "report_done.json", {"time": fl.now_bjt(), "bytes": len(txt.encode("utf-8"))})
    print(json.dumps({"ok": True, "report": str(fl.ROOT / "K11A_PPO_FIXEDLR_FINAL_REPORT.md"),
                      "bytes": len(txt.encode("utf-8"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
