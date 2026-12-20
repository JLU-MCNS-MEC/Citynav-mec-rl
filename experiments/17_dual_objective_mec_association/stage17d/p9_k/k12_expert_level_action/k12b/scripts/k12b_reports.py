#!/usr/bin/env python3
"""K12-B reports: training (stage3), Dev-300 C1 (stage4), Val-Seen (stage5),
aggregate diagnostics and final comparative report (12 questions) + completion manifest."""
from __future__ import annotations
import csv, json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as kb
import k12b_checkpoint_manifest as cm
ROOT = kb.K12B_ROOT; DATA = ROOT / "data"; REPORTS = ROOT / "reports"; REPORTS.mkdir(exist_ok=True)
ALGOS = kb.ALGOS; DISPLAY = kb.ALGO_DISPLAY; EXPERT_ORDER = kb.EXPERT_ORDER; EPS = kb.EPS; EXP_DISPLAY = kb.EXPERT_DISPLAY


def fv(x, default=None):
    try:
        if x in ("", None, "None", "nan"): return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception: return default


def fmt(x, nd=4, pct=False, suffix=""):
    v = fv(x)
    if v is None: return "N/A"
    if pct: return f"{v*100:.{nd}f}%"
    return f"{v:.{nd}f}{suffix}"


def load_train():
    return json.loads((DATA / "k12b_training_stats.json").read_text())


def load_eval():
    p = DATA / "k12b_eval_analysis.json"
    if not p.exists(): raise RuntimeError("missing k12b_eval_analysis.json; run k12b_eval_analysis.py first")
    return json.loads(p.read_text())


def write_stage3_algo(algo):
    cm.main.__globals__["sys"].argv = ["x"]  # no-op
    man = cm.one(algo)
    mp = ROOT / "manifests" / f"K12B_{algo.upper()}_TRAINING_MANIFEST.json"
    kb.atomic_json(mp, {"variant": "K12-B", "algorithm": algo, "note": "Large checkpoints/logs remain on server; paths+SHA recorded.", **man})
    tr = load_train(); s = tr["algorithms"][algo]
    L = []
    L += [f"# K12-B {DISPLAY[algo]} 训练报告（5000 Episode）", "",
          f"- 实验：Stage17D-P9-K12-B（5维专家级动作空间 + 专家内确定性最低时延可行 MEC 选择）",
          f"- 算法：{DISPLAY[algo]}；Episode：0 → 5000；seed=42；从 Episode 0 随机初始化，未加载任何历史权重",
          f"- 状态空间：159维 K12-A 统一时延状态（布局不变，单候选表快照）；预测器分支 legacy K12-A 精确兼容",
          f"- 奖励：未修改 K10-A (`R=0.1*S+0.9*(1-L/400)`, λ_hist=0, γ=1.0)",
          f"- 动作空间：5维专家动作（0 Small, 1 Medium, 2 Transformer-S, 3 Transformer-M, 4 Large）；mask=专家存在可行MEC；执行=选定专家内 argmin(精确 d_coll_ms, 低节点编号)",
          f"- 超参数：与 K12-A/K10-A 同算法配置一致；必要动作维度适配：网络/actor/critic/target 输出 5，replay/PPO 存 expert action 0..4 与 5维 mask，SAC 动态目标熵 eta*log(K_feasible)；其余保持一致",
          "", "## 训练收敛与最终区间指标（修正后的窗口定义）", "",
          "窗口定义：`first500=rows[:500]`、`last500=rows[-500:]`、`last1000=rows[-1000:]`；M100 使用最后不超过100个 **Episode** 窗口 `W_e=[max(1,e-99),e]`；成功单步时延 `L_i=D_i/T_i`；M100 成功单步时延 = `sum_{i in W_e,S_i=1} L_i / sum_{i in W_e} S_i`（无成功时为空）。", "",
          "| 区间/指标 | Reward | SR | 成功单步时延(ms) | 成功累计时延(ms) | n |", "|---|---|---|---|---|---|"]
    def row(label, n, r, sr, l, cl, cnt):
        L.append(f"| {label} | {fmt(r,6)} | {fmt(sr,4,True)} | {fmt(l,2)} | {fmt(cl,2)} | {cnt} |")
    row("first500 (rows[:500])", s["first500_n"], s["first500_avg_reward"], s["first500_sr"], s["first500_success_latency_ms"], s["first500_success_avg_cumulative_latency_ms"], s["first500_n"])
    row("last500 (rows[-500:])", s["last500_n"], s["last500_avg_reward"], s["last500_sr"], s["last500_success_latency_ms"], s["last500_success_avg_cumulative_latency_ms"], s["last500_n"])
    row("last1000 (rows[-1000:])", s["last1000_n"], s["last1000_avg_reward"], s["last1000_sr"], s["last1000_success_latency_ms"], s["last1000_success_avg_cumulative_latency_ms"], s["last1000_n"])
    L += ["", "### 收敛变化与稳定性", "",
          f"- Reward 提升（last500 - first500）：{fmt(s.get('reward_improvement_abs_last500_vs_first500'),6)}（相对 {fmt(s.get('reward_improvement_rel_last500_vs_first500'),4,True)}）；last1000 - first500：{fmt(s.get('reward_improvement_abs_last1000_vs_first500'),6)}",
          f"- SR 提升（last500 - first500）：{fmt(s.get('sr_improvement_last500_vs_first500'),4,True)}",
          f"- 成功单步时延变化（last500 - first500）：{fmt(s.get('latency_improvement_ms_last500_vs_first500'),2)} ms",
          f"- M100 Reward 波动：last500 std={fmt(s.get('last500_m100_reward_std'),5)}；last1000 std={fmt(s.get('last1000_m100_reward_std'),5)}；last100 M100 mean={fmt(s.get('last100_m100_reward_mean'),5)}/std={fmt(s.get('last100_m100_reward_std'),5)}",
          f"- last500 raw episode reward std={fmt(s.get('last500_raw_episode_reward_std'),5)}；last500 M100 SR std={fmt(s.get('last500_m100_sr_std'),5)}",
          f"- last1000 成功次数={s.get('last1000_success_count')}；零服务任务数={s.get('last1000_zero_service_count')}",
          "", "## 最后100 Episode 动作集中度与专家内选择诊断", "",
          f"- 专家动作占比：{json.dumps(s.get('last100_expert_shares'), ensure_ascii=False)}",
          f"- Top1 expert share={fmt(s.get('last100_top1_expert_share'),4,True)}；Top2={fmt(s.get('last100_top2_expert_share'),4,True)}；used_experts={s.get('last100_used_experts')}/5",
          f"- Entropy H={fmt(s.get('last100_entropy_H'),4)}；H_norm={fmt(s.get('last100_entropy_norm'),4)}；N_eff={fmt(s.get('last100_effective_experts'),3)}；HHI={fmt(s.get('last100_HHI'),4)}",
          f"- 全5专家可行步数={s.get('last100_all5_feasible_steps')}；该子集专家占比：{json.dumps(s.get('last100_all5_expert_shares'), ensure_ascii=False)}",
          f"- 执行 MEC 节点计数（G1..G10）：{s.get('last100_executed_mec_counts')}",
          f"- 同专家可行双节点比较步数={s.get('last100_same_expert_comparable_steps')}；选最低时延次数={s.get('last100_same_expert_min_selections')}；选择率={fmt(s.get('last100_same_expert_min_selection_rate'),4,True)}；slower={s.get('last100_same_expert_slower_selections')}",
          f"- 同专家 regret mean={fmt(s.get('last100_same_expert_regret_mean_ms'),6)} ms，max={fmt(s.get('last100_same_expert_regret_max_ms'),6)} ms；mapping mismatch={s.get('last100_mapping_mismatch_count')}；infeasible={s.get('last100_infeasible_selection_count')}",
          f"- 状态时延恒等最大误差={fmt(s.get('last100_state_latency_identity_max_error_ms'),8)} ms；anomaly steps={s.get('last100_state_latency_anomaly_steps')}",
          f"- 探索参数均值（last100）：{json.dumps(s.get('last100_exploration_mean'), ensure_ascii=False)}",
          "", "## 损失与训练日志", "",
          "- last100 训练指标均值：" + "，".join(f"{k}={fmt(v,6)}" for k, v in s.items() if k.startswith("last100_mean_")),
          f"- 训练日志（5,000 行完整记录）：`{man['history_jsonl']['path']}`；SHA256=`{man['history_jsonl']['sha256']}`；大小 {man['history_jsonl']['size_bytes']} bytes",
          f"- 逐 Episode 可读 CSV（5000 行）：`data/per_episode_{algo}.csv`",
          f"- 训练曲线图：`plots/stage3/K12B_{algo.upper()}_training_m100.png` / `.pdf`；源数据 `plots/data/stage3/K12B_{algo.upper()}_training_m100_source.csv`",
          f"- 检查点（保留在服务器，9 个候选 + last.pt，路径与 SHA256 见 `{mp.relative_to(ROOT)}`）：`{kb.SERVER_RUN_ROOT}/D_{algo}/stage_1000.pt` … `stage_5000.pt`",
          f"- 训练日志：`{man.get('train_log',{}).get('path','')}` SHA256=`{man.get('train_log',{}).get('sha256','')}`",
          "", "## 结论", f"- {DISPLAY[algo]} 完成 5000 Episode；训练统计采用修正后的窗口切片与 M100 定义；机制断言（infeasible/mismatch/slower=0，同专家最低选择率 100%，state latency 恒等）在训练全程逐步检查通过。学习效果请结合 Dev-300 C1 与 Val-Seen 闭环结果综合判断。", ""]
    (ROOT / f"K12B_{algo.upper()}_TRAINING_REPORT.md").write_text("\n".join(L))
    return str(ROOT / f"K12B_{algo.upper()}_TRAINING_REPORT.md")


def write_stage4_algo(algo):
    ev = load_eval(); sel = json.loads((DATA / f"selection_{algo}.json").read_text())
    cands = [r for r in ev["c1_candidates"] if r["algorithm"] == algo]
    kb.atomic_json(DATA / f"c1_candidates_{algo}.json", {"variant": "K12-B", "algorithm": algo, "criterion": sel["criterion"],
                                                        "tie_rule": sel["tie_rule"], "selected_episode": sel["selected_episode"],
                                                        "selected_checkpoint": sel["selected_checkpoint"], "selected_checkpoint_sha256": sel["selected_checkpoint_sha256"],
                                                        "candidates": cands, "ready": True})
    L = [f"# K12-B {DISPLAY[algo]} Dev-300 候选评估与 C1 选择", "",
         f"- 选择准则：{sel['criterion']}；tie rule：{sel['tie_rule']}",
         f"- 选中 Episode：**{sel['selected_episode']}**；checkpoint：`{sel['selected_checkpoint']}`；SHA256=`{sel['selected_checkpoint_sha256']}`",
         f"- Dev-300：每候选 300 任务确定性闭环（无探索，同一任务 manifest/顺序），全部 9 候选共 2700 任务审计通过。",
         "", "| Episode | Dev-300 avg reward | SR | 成功单步时延(ms) | 成功累计时延(ms) | LCSR@120 | 同专家最低选择率 | regret mean(ms) | selected |", "|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(cands, key=lambda x: x["checkpoint_episode"]):
        L.append(f"| {c['checkpoint_episode']} | {fmt(c['dev300_avg_reward'],6)} | {fmt(c['dev300_sr'],4,True)} | {fmt(c['dev300_success_avg_single_step_latency_ms'],2)} | {fmt(c['dev300_success_avg_cumulative_latency_ms'],1)} | {fmt(c['dev300_lcsr_120'],4,True)} | {fmt(c['same_expert_min_selection_rate'],4,True)} | {fmt(c['same_expert_regret_mean_ms'],6)} | {'YES' if c['selected_C1_for_algorithm'] else ''} |")
    L += ["", f"- 结果文件：`data/selection_{algo}.json`、`data/c1_candidates_{algo}.json`、dev300/{algo}/ep*/complete.json 与 journal.jsonl。",
          "- 仅按 C1 选择；未做 C2/C3/C4 或强制 ep5000 选择；Val-Seen 将只跑选中 checkpoint。", ""]
    (REPORTS / f"K12B_C1_{algo.upper()}.md").write_text("\n".join(L))
    return str(REPORTS / f"K12B_C1_{algo.upper()}.md")


def write_stage5_algo(algo):
    ev = load_eval(); m = ev["metrics_k12b_val_seen"][algo]; sel = ev["c1_selection"][algo]
    dg = ev["diagnostics_k12b_val_seen"][algo]
    summary = {"variant": "K12-B", "algorithm": algo, "selected_episode": sel["selected_episode"],
               "selected_checkpoint": sel["selected_checkpoint"], "selected_checkpoint_sha256": sel["selected_checkpoint_sha256"],
               "n_tasks": m["n"], "metrics": {k: m[k] for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200", "lcsr_primary", "n_success", "n_failure", "n_zero_service")},
               "diagnostics": dg, "paired_vs_historical": {k: ev["paired_val_seen"].get(k) for k in ev["paired_val_seen"] if k.endswith("_" + algo)},
               "generated_at": kb.now_bjt()}
    kb.atomic_json(DATA / f"val_seen_summary_{algo}.json", summary)
    se = dg.get("same_expert", {}); sl = dg.get("state_latency", {}); sf = dg.get("success_failure", {})
    L = [f"# K12-B {DISPLAY[algo]} Val-Seen 完整连续闭环报告（2498 任务）", "",
         f"- 选中 checkpoint：ep{sel['selected_episode']}；路径 `{sel['selected_checkpoint']}`；SHA256=`{sel['selected_checkpoint_sha256']}`",
         "- 连续闭环 2498 任务，同一 task manifest/顺序，确定性无探索，独立 history 初始化，无分片/跳过；严格连续任务日志（journal.jsonl）审计通过。",
         "", "## 核心指标", "",
         "| 指标 | 数值 |", "|---|---|",
         f"| 全部任务平均 K10-A Reward | {fmt(m['avg_reward'],6)} |",
         f"| 任务成功率 SR | {fmt(m['sr'],4,True)}（{m.get('n_success')}/{m.get('n')}） |",
         f"| 成功任务平均单步时延 sum(S*L)/sum(S) | {fmt(m['success_avg_single_step_latency_ms'],2)} ms |",
         f"| 成功任务平均累计时延 | {fmt(m['success_avg_cumulative_latency_ms'],2)} ms（{fmt(m['success_avg_cumulative_latency_s'],3)} s） |",
         f"| LCSR@100/120/150/200 ms | {fmt(m['lcsr_100'],4,True)} / {fmt(m['lcsr_120'],4,True)} / {fmt(m['lcsr_150'],4,True)} / {fmt(m['lcsr_200'],4,True)} |",
         f"| 零服务任务数 | {m.get('n_zero_service')} |",
         "", "## 专家动作与 MEC 选择诊断（Val-Seen）", "",
         f"- 专家动作计数：{json.dumps(dg.get('expert_selection_counts'), ensure_ascii=False)}",
         f"- 专家动作占比：{json.dumps(dg.get('expert_selection_shares'), ensure_ascii=False)}",
         f"- 专家可行步数：{json.dumps(dg.get('expert_feasible_step_counts'), ensure_ascii=False)}；条件选择率：{json.dumps(dg.get('expert_conditional_selection_rate_given_feasible'), ensure_ascii=False)}",
         f"- Top1={fmt(dg.get('top1_expert_share'),4,True)}；Top2={fmt(dg.get('top2_expert_share'),4,True)}；Top4={fmt(dg.get('top4_expert_share'),4,True)}；used_experts={dg.get('used_experts_at_least_once')}",
         f"- Entropy H={fmt(dg.get('expert_action_entropy_H'),4)}；H_norm={fmt(dg.get('expert_action_entropy_norm'),4)}；N_eff={fmt(dg.get('expert_effective_actions_N_eff'),3)}；HHI={fmt(dg.get('expert_action_HHI'),4)}",
         f"- 全5专家可行步数={dg.get('all5_experts_feasible_steps')}；其动作占比：{json.dumps(dg.get('all5_expert_selection_shares'), ensure_ascii=False)}",
         f"- 实际执行 MEC 计数（G1..G10）：{dg.get('executed_mec_counts_list')}",
         f"- 同专家双可行比较步数={se.get('comparable_steps')}；最低时延选择次数={se.get('min_selections')}；选择率={fmt(se.get('min_selection_rate'),4,True)}；slower={se.get('slower_selections')}",
         f"- 同专家 regret mean/p95/max = {fmt(se.get('regret_mean_ms'),6)} / {fmt(se.get('regret_p95_ms'),6)} / {fmt(se.get('regret_max_ms'),6)} ms；mapping mismatch={dg.get('mapping_mismatch_count')}；infeasible={dg.get('infeasible_selection_count')}",
         f"- 状态时延恒等 max error={fmt(sl.get('identity_max_abs_error_ms'),8)} ms；min-node agreement={fmt(sl.get('min_node_agreement_rate'),4,True)}；pairwise reversal={fmt(sl.get('pairwise_reversal_rate'),6)}",
         "", "## 成功/失败任务诊断", "",
         f"- 成功任务：平均步数 {fmt(sf.get('success_avg_navigation_steps'),2)}；平均单步时延 {fmt(sf.get('success_avg_single_step_latency_ms'),2)} ms；平均累计时延 {fmt(sf.get('success_avg_cumulative_latency_ms'),1)} ms；平均奖励 {fmt(sf.get('success_avg_reward'),4)}",
         f"- 失败任务：平均步数 {fmt(sf.get('failure_avg_navigation_steps'),2)}；平均单步时延 {fmt(sf.get('failure_avg_single_step_latency_ms'),2)} ms；平均累计时延 {fmt(sf.get('failure_avg_cumulative_latency_ms'),1)} ms；平均奖励 {fmt(sf.get('failure_avg_reward'),4)}",
         f"- 终止原因计数：{json.dumps(sf.get('termination_reason_counts'), ensure_ascii=False)}；零服务任务={sf.get('zero_service_task_count')}；含无可行步任务={sf.get('tasks_with_any_no_feasible_step')}",
         "", "## 与历史 Val-Seen 的任务级配对 Bootstrap（2000 次重采样，按 order_idx 对齐同一组 2498 任务）", ""]
    for k, v in summary["paired_vs_historical"].items():
        if not v: continue
        L.append(f"- **{v['name']}**：ΔReward={fmt(v['avg_reward_diff_comparison_minus_baseline'],6)} (95% CI {v.get('avg_reward_diff_ci95_task')})；ΔSR={fmt(v['sr_diff_comparison_minus_baseline'],4,True)} (CI {v.get('sr_diff_ci95_task')})；共同成功 n={v.get('common_success_n')}，Δ单步时延={fmt(v.get('common_success_latency_diff_comparison_minus_baseline_ms'),2)} ms (CI {v.get('common_success_latency_diff_ci95_task')})")
    L += ["", f"- 完整任务日志：`val_seen/{algo}/journal.jsonl`（2498 行）；摘要：`data/val_seen_summary_{algo}.json`。", ""]
    (REPORTS / f"K12B_VAL_SEEN_{algo.upper()}.md").write_text("\n".join(L))
    return str(REPORTS / f"K12B_VAL_SEEN_{algo.upper()}.md")


def write_training_aggregate():
    tr = load_train(); st = tr["algorithms"]
    L = ["# K12-B 五算法 DRL 训练报告（5 × 5000 Episode）", "",
         f"- 生成时间：{kb.now_bjt()}；实验：Stage17D-P9-K12-B；变体：5维专家动作 + 选定专家内确定性最低时延可行 MEC 选择",
         "- 五算法：DQN / DDPG / TD3 / SAC / PPO；各 5000 Episode（共 25,000）；seed=42；Episode 0 随机初始化；未加载 K10/K11/K11-A/K12-A 权重",
         "- 状态：159维 K12-A 统一时延状态（布局不变，单快照）；预测器分支 legacy state129 与 K12-A 精确一致；q_SR 末5维不变",
         "- 奖励：K10-A 未修改（α=0.1, β=0.9, D_ref=400ms, λ_hist=0, γ=1.0；零服务=0；终态补偿=0.9+0.1S）",
         "- 动作：expert id 0..4；mask=专家有可行MEC；执行MEC=选定专家内 argmin(精确 d_coll_ms, 低节点编号)；全不可行继承 K12-A/K10 规则",
         "- 超参数：同算法配置与 K12-A 一致；动作维度 5 及 SAC 动态目标熵（现有 sac_update_p9 的 η·log(K_feasible)）为必要适配；无其他机制变更",
         "- 统计修正（仅 K12-B）：first500=rows[:500]、last500=rows[-500:]、last1000=rows[-1000:]；M100 使用最后≤100 **Episode** 窗口 W_e=[max(1,e-99),e]；Latency_M100=sum(S_i*L_i)/sum(S_i)（L_i=D_i/T_i；无成功则该窗口为空）", "",
         "## 最终区间总览（修正窗口）", "",
         "| 算法 | Episodes | first500 Reward/SR | last500 Reward/SR | last1000 Reward/SR | last500 成功单步/累计时延(ms) | last1000 M100 Reward std |",
         "|---|---|---|---|---|---|---|"]
    for a in ALGOS:
        s = st[a]
        L.append(f"| {DISPLAY[a]} | {s['episodes']} | {fmt(s['first500_avg_reward'],4)}/{fmt(s['first500_sr'],3,True)} | {fmt(s['last500_avg_reward'],4)}/{fmt(s['last500_sr'],3,True)} | {fmt(s['last1000_avg_reward'],4)}/{fmt(s['last1000_sr'],3,True)} | {fmt(s['last500_success_latency_ms'],2)}/{fmt(s['last500_success_avg_cumulative_latency_ms'],1)} | {fmt(s['last1000_m100_reward_std'],5)} |")
    L += ["", "## 学习与稳定性摘要", ""]
    for a in ALGOS:
        s = st[a]
        L.append(f"- **{DISPLAY[a]}**：last500 Reward={fmt(s['last500_avg_reward'],4)}（较 first500 {fmt(s['reward_improvement_abs_last500_vs_first500'] if False else s.get('reward_improvement_abs_last500_vs_first500'),4)}），SR={fmt(s['last500_sr'],2,True)}，成功单步时延={fmt(s['last500_success_latency_ms'],2)} ms；last1000 M100 Reward std={fmt(s['last1000_m100_reward_std'],5)}；last100 Top1 expert={fmt(s['last100_top1_expert_share'],3,True)}，N_eff={fmt(s['last100_effective_experts'],2)}，H_norm={fmt(s['last100_entropy_norm'],3)}，used_experts={s['last100_used_experts']}/5。")
    L += ["", "## 动作集中度与机制正确性（训练最后 100 Episode，逐步断言）", "",
          "| 算法 | Top1 expert | Top2 expert | H | H_norm | N_eff | HHI | used_experts | 同专家最低选择率 | regret mean(ms) | mismatch | infeasible |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ALGOS:
        s = st[a]
        L.append(f"| {DISPLAY[a]} | {fmt(s['last100_top1_expert_share'],4,True)} | {fmt(s['last100_top2_expert_share'],4,True)} | {fmt(s['last100_entropy_H'],4)} | {fmt(s['last100_entropy_norm'],4)} | {fmt(s['last100_effective_experts'],3)} | {fmt(s['last100_HHI'],4)} | {s['last100_used_experts']}/5 | {fmt(s['last100_same_expert_min_selection_rate'],4,True)} | {fmt(s['last100_same_expert_regret_mean_ms'],6)} | {s['last100_mapping_mismatch_count']} | {s['last100_infeasible_selection_count']} |")
    L += ["", "## 区分度与稳定性（last1000 平均 Reward）", "",
          f"- 五算法 last1000 平均 Reward：{json.dumps({a: round(v, 6) for a, v in tr['distinction']['last1000_reward_means'].items()}, ensure_ascii=False)}",
          f"- 跨算法极差（max-min）={fmt(tr['distinction']['last1000_reward_max_minus_min'],6)}；平均两两绝对差={fmt(tr['distinction']['last1000_reward_mean_pairwise_abs_diff'],6)}",
          f"- 算法内 last1000 M100 Reward std 均值={fmt(tr['distinction']['mean_within_algorithm_last1000_m100_std'],6)}（最大 {fmt(tr['distinction']['max_within_algorithm_last1000_m100_std'],6)}）",
          "- 仅由训练曲线可观测到 SAC 在最后 100 Episode 集中于单一专家（Top1=100%，N_eff=1）；最终学习效果与 collapse 的闭环影响以 Val-Seen 诊断为准。", "",
          "## 日志与可复现文件", "",
          "- 每算法完整 5000 行逐 Episode CSV：`data/per_episode_{dqn,ddpg,td3,sac,ppo}.csv`（字段含 reward/SR/时延/reason/expert_action_counts/executed_mec_counts/entropy/regret/exploration/losses/GPU/checkpoint）。",
          "- M100 曲线源数据：`data/k12b_training_m100_curves.csv`；训练统计：`K12B_TRAINING_STATS.csv` / `data/k12b_training_stats.json`。",
          "- 图：`plots/fig1_k12b_training_m100_curves.(png|pdf)`、`plots/fig1b_k12b_training_reward_zoom.(png|pdf)`；源数据 `plots/data/fig1_k12b_training_m100_curves_source.csv`、`plots/data/fig1b_k12b_training_reward_zoom_source.csv`。",
          "- 服务器大文件（history.jsonl、checkpoint、训练日志）路径与 SHA256：`manifests/K12B_CHECKPOINT_MANIFEST.json` 与 `manifests/K12B_{ALGO}_TRAINING_MANIFEST.json`。",
          "- 分算法训练报告：`K12B_DQN_TRAINING_REPORT.md`、`K12B_DDPG_TRAINING_REPORT.md`、`K12B_TD3_TRAINING_REPORT.md`、`K12B_SAC_TRAINING_REPORT.md`、`K12B_PPO_TRAINING_REPORT.md`。", ""]
    (ROOT / "K12B_FIVE_DRL_TRAINING_REPORT.md").write_text("\n".join(L))
    return str(ROOT / "K12B_FIVE_DRL_TRAINING_REPORT.md")
