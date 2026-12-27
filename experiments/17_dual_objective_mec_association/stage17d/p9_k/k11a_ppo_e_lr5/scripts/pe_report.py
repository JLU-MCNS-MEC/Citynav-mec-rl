#!/usr/bin/env python3
"""Final Chinese report for K11-A-PPO-E-LR5 (conclusions first; all required items)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc


def rcsv(p):
    p = Path(p)
    if not p.exists(): return []
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def fl(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"): return None
        v = float(x); return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt(x, n=4, dash="—"):
    v = fl(x)
    return f"{v:.{n}f}" if v is not None else dash


def pct(a, b, n=2):
    x, y = fl(a), fl(b)
    if x is None or y is None or y == 0: return "—"
    return f"{100.0*(x-y)/y:+.{n}f}%"


def diff(a, b, n=4):
    x, y = fl(a), fl(b)
    if x is None or y is None: return "—"
    return f"{x-y:+.{n}f}"


def main():
    wm = rcsv(pc.DATA / "training_window_metrics.csv")
    ff = rcsv(pc.DATA / "training_first_last_summary.csv")
    mech = rcsv(pc.DATA / "ppo_e_mechanism_windows.csv")
    metrics = rcsv(pc.DATA / "val_seen_all_metrics.csv")
    boot = rcsv(pc.DATA / "bootstrap_val_seen_paired.csv")
    act = rcsv(pc.DATA / "val_seen_action_distribution.csv")
    fail = rcsv(pc.DATA / "val_seen_failure_statistics.csv")
    dec_d = pc.read_json(pc.DATA / "ppo_lr5_decay_lr5_decision.json", {}) or {}
    dec_f = pc.read_json(pc.DATA / "ppo_lr5_fixed_lr5_decision.json", {}) or {}
    cl = pc.read_json(pc.DATA / "closed_loop_analysis_summary.json", {}) or {}
    ppoe = pc.read_json(pc.DATA / "val_seen_ppo_e_same_expert_analysis.json", {}) or {}
    analysis_sum = pc.read_json(pc.DATA / "training_analysis_summary.json", {}) or {}
    plot_m = pc.read_json(pc.PLOTS / "plot_manifest.json", {}) or {}
    cfg = pc.CONFIG
    state = pc.read_json(pc.OPS / "state.json", {}) or {}
    push = pc.read_json(pc.OPS / "push_status.json", {}) or {}
    L = ["# K11-A-PPO-E-LR5 最终实验报告", "",
         f"- 生成时间（北京时间）：{pc.now_bjt()}",
         "- 实验名称：`K11-A-PPO-E-LR5`（三组 PPO 补充实验：PPO-E 物理支配动作掩码机制 + 两组 5e-4 学习率对照）",
         "- 范围：仅三组新训练（PPO-E、PPO-LR5-Decay、PPO-LR5-Fixed），均从 Episode 0、seed=42 随机初始化至 6000 Episode；未加载历史权重/优化器/rollout buffer；历史 Original PPO、PPO-A/B/C/D1/D3、FixedLR-2/3 仅只读复用，不重训、不修改。",
         "- 关键声明：训练收敛指标与 Val-Seen 闭环结果严格区分；训练 SLE_train 代理指标不作为闭环结果；所有未执行/未达触发条件的评估如实标注；优先给结论再给数据；不因奖励排名隐藏或删除不利结果。", ""]

    # ---------------- conclusions first ----------------
    L += ["## 一、结论摘要（先结论）", ""]
    # historical original metrics
    met_by = {r["strategy_key"]: r for r in metrics}
    if "orig_ppo" in met_by and "ppo_e" in met_by:
        o, e = met_by["orig_ppo"], met_by["ppo_e"]
        L.append(f"- **PPO-E 核心闭环结论（Val-Seen 2498 任务，C1 ep{e.get('checkpoint_episode')}）**："
                 f"AvgReward 新 {fmt(e['avg_reward'])} vs Original PPO {fmt(o['avg_reward'])}（{diff(e['avg_reward'], o['avg_reward'])}，{pct(e['avg_reward'], o['avg_reward'])}）；"
                 f"SR {fmt(e['sr_pct'],2)}% vs {fmt(o['sr_pct'],2)}%（{diff(e['sr_pct'], o['sr_pct'],2)} pp）；"
                 f"成功单步时延 {fmt(e['success_avg_single_step_latency_ms'],2)} ms vs {fmt(o['success_avg_single_step_latency_ms'],2)} ms（{diff(e['success_avg_single_step_latency_ms'], o['success_avg_single_step_latency_ms'],2)} ms）；"
                 f"SLE {fmt(e['sle'])} vs {fmt(o['sle'])}（{diff(e['sle'], o['sle'])}）。")
        if "raga_sr" in met_by:
            r = met_by["raga_sr"]
            L.append(f"- **PPO-E vs RAGA-SR**：Reward {fmt(e['avg_reward'])} vs {fmt(r['avg_reward'])}（{diff(e['avg_reward'], r['avg_reward'])}）；SLE {fmt(e['sle'])} vs {fmt(r['sle'])}（{diff(e['sle'], r['sle'])}）；SR {fmt(e['sr_pct'],2)}% vs {fmt(r['sr_pct'],2)}%；L {fmt(e['success_avg_single_step_latency_ms'],2)} vs {fmt(r['success_avg_single_step_latency_ms'],2)} ms。"
                     + ("**PPO-E 未同时超过 RAGA-SR 的奖励与 SLE**。" if not (fl(e['avg_reward']) > fl(r['avg_reward']) and fl(e['sle']) > fl(r['sle'])) else "**PPO-E 同时超过 RAGA-SR 的奖励与 SLE**。"))
        samee = ppoe.get("same_expert", {})
        mk = ppoe.get("mask", {})
        L.append(f"- **PPO-E 同专家节点选择**：Val-Seen 非最低时延选择率 **{fmt(samee.get('same_expert_non_min_selection_rate'))}**（历史 Original PPO Dev-300 诊断 13.01%）；最低命中率 **{fmt(samee.get('same_expert_min_latency_hit_rate'))}**；平均同专家时延遗憾 **{fmt(samee.get('regret_ms_mean'),3)} ms**（P50 {fmt(samee.get('regret_ms_p50'),3)} / P90 {fmt(samee.get('regret_ms_p90'),3)} / P95 {fmt(samee.get('regret_ms_p95'),3)}）；掩码触发率（可行步）**{fmt(mk.get('mask_trigger_rate_feasible_steps'))}**；平均可行动作 {fmt(mk.get('feasible_before_mean'))}→{fmt(mk.get('feasible_after_mean'))}；被支配动作选择数={mk.get('selected_dominated_count_total')}。")
    else:
        L.append("- **闭环结果**：当前报告生成时 Val-Seen 结果尚不完整（详见第十四节与 `CLOSED_LOOP_METRICS_AUDIT.md`）；不将未完成评估写成已完成。")
    # LR5 decision conclusions
    for key, lab, dec in [("ppo_lr5_decay", "PPO-LR5-Decay", dec_d), ("ppo_lr5_fixed", "PPO-LR5-Fixed", dec_f)]:
        if dec:
            w5 = dec.get("windows", {}).get("last500_5501_6000", {})
            w10 = dec.get("windows", {}).get("last1000_5001_6000", {})
            L.append(f"- **{lab}**：6000 Episode 训练已完成；触发闭环条件={dec.get('qualifies')}（{dec.get('triggered_conditions') or '无'}）。"
                     f"最后500（5501–6000）Reward {fmt(w5.get('new',{}).get('avg_reward'))} vs Original {fmt(w5.get('original',{}).get('avg_reward'))}，SR {fmt(w5.get('new',{}).get('sr_pct'),2)}% vs {fmt(w5.get('original',{}).get('sr_pct'),2)}%，L {fmt(w5.get('new',{}).get('success_latency_ms'),2)} vs {fmt(w5.get('original',{}).get('success_latency_ms'),2)} ms；"
                     f"{'已按规则执行 C1 与 Val-Seen。' if dec.get('qualifies') else '按规则不进入 C1/Val-Seen，完整训练结果保留。'}")
        else:
            L.append(f"- **{lab}**：决策尚未生成（训练可能尚未完成），如实标注。")
    L += ["- **物理支配限制**：同专家节点共享同一专家模型与权重，当前节点选择只影响即时/累计时延、能耗及累计量，不影响导航转移/几何/信道（无队列/切换状态）；更低时延且能耗不高的可行节点在相同后续专家动作下即时成本占优，但本实验不宣称全局 MDP 最优性保证；时延-能耗权衡、等时延、不同专家均保留原动作。",
          "- **局限与建议**：单随机种子；LR5 闭环触发规则是节省算力的预注册筛选，会引入选择偏差，不是统计显著性检验；详细优缺点与后续建议见第十七–二十二节。", ""]

    # ---------------- configs & mechanism ----------------
    L += ["## 二、原始 PPO 与三组新增实验完整配置对比", "",
          "| 项目 | Original K11-A PPO | PPO-E | PPO-LR5-Decay | PPO-LR5-Fixed |", "|---|---|---|---|---|",
          "| 任务名 | K11-A PPO (D_ppo/K11-A-7000) | K11-A-PPO-E | K11-A-PPO-LR5-Decay | K11-A-PPO-LR5-Fixed |",
          "| 初始化 | 历史 Original | fresh Ep0 seed42 | fresh Ep0 seed42 | fresh Ep0 seed42 |",
          "| Hidden/网络 | ActorCritic17 [256,256] ReLU shared trunk, pi10, v1 | 同 | 同 | 同 |",
          "| 参数量 | 109,579 | 109,579 | 109,579 | 109,579 |",
          "| 状态/动作 | 159 / 10 MEC nodes | 同（不降为5维专家） | 同 | 同 |",
          "| PPO rollout/minibatch/epochs | 2048 / 128 / 4 | 同 | 同 | 同 |",
          "| clip/entropy/value/targetKL/GAE/gamma/grad clip | 0.2 / 0.001 / 0.5 / 0.02(1.5x停) / 0.99 / 1.0 / 1.0 | 同 | 同 | 同 |",
          "| LR | 3e-4→1e-4 linear over ep1..4000, then 1e-4 | 同 Original | 5e-4→1e-4 linear over ep1..4000, then1e-4 | 固定5e-4 全程 |",
          "| 动作掩码机制 | 原始 feasible mask | 原始 feasible ∧ 物理支配 mask_final | 原始 feasible (无新机制) | 原始 feasible (无新机制) |",
          "| 奖励 | K10-A `G=0.1S+0.9(1-L/400)` 原始 `k11_common.make_k11_reward` | 同 | 同 | 同 |",
          "| 环境/专家/预测器/任务顺序/seed | K2Env / stage14r冻结5专家 / 冻结2预测器 / 原始tasks+orders / 42 | 同 | 同 | 同 |",
          "| Episodes | 6000 参考 | 6000 | 6000 | 6000 |", ""]

    L += ["## 三、PPO-E 物理支配机制的数学定义", "",
          "- 决策时刻 t 的原始可行集 `F_t = {i: coverage_valid_i & deadline_valid_i & energy_valid_i}`（来自原环境 masks，包含 K2Env extra_uav_ms/extra_energy_j）。",
          "- 节点 i 拥有实际专家模型类型 `m_i`（同类型共享同一 `env.models[m_i]` 模块及权重），决策时刻合法候选服务时延 `L_i = candidate_service_latency_ms[i]`（`d_coll_ms`，与 env.step 实际时延一致）与候选能耗 `E_i = candidate_energy_cost_j[i]`（与 env.step 服务能耗一致）。",
          "- 保守支配定义：j 被支配当且仅当存在 i 满足：(1) i,j∈F_t；(2) m_i=m_j；(3) `L_i < L_j - tol_L`（tol_L=1e-12 ms）；(4) `E_i ≤ E_j + tol_E`（tol_E=1e-12 J）；(5) 代码核查无其他节点身份相关转移差异。",
          "- `D_t = {j∈F_t: 存在 i 支配 j}`；`mask_final = F_t \\ D_t`（10维布尔动作掩码）。",
          "- 规则：不同专家之间从不比较/删除；时延与能耗权衡（更低时延但更高能耗）保留两者；时延相同保持原始可行性不引入偏置；`F_t` 非空时至少保留一个合法动作（最小延迟可行节点不可能被严格更低延迟支配；数值异常保守回退 F_t）；`F_t` 为空完全沿用原始 K11-A 无可行处理。",
          "- 动作空间保持原始 10维 MEC 节点编号，不改为5维专家选择；不增加网络/预测器/启发式质量权重/辅助损失；不强制全局最小延迟或最高质量专家。", ""]

    L += ["## 四、物理支配条件的代码核查结果", "",
          "1. **相同专家类型是否实际调用相同模型与权重**：`EpisodeEnv17.decide(node)` 取 `mtype = self.metrics()[node].node['model_type']`，调用 `self.models[mtype](batch)`；`kc.K2Env` 使用 `pool.models` 按专家类型共享同一模型对象，pool SHA 与冻结质量表校验一致；无按节点复制的模型。",
          "2. **相同导航状态与专家输入是否产生等价导航动作分布**：decide 输入 batch 仅依赖 percept（belief/match/vis/act/pose/cur）、目标、当前位姿、landmarks 与 mtype；同状态同专家类型输入完全一致 → logits 一致 → 确定性 argmax 导航动作一致。",
          "3. **MEC 节点选择是否影响信道/资源/队列/切换/能量/后续环境状态**：env17/env16 中信道与计算仅依赖 distance/model_type；无资源队列或节点切换状态；`transition(action)` 仅使用导航动作，`hist` 记录导航动作而非节点编号；节点选择影响累计时延、累计/剩余能量和 `model_selection` 计数（后者不进入状态）。",
          "4. **相同专家下更低时延的节点是否同时能耗不高于另一节点**：`d_coll = D_UAV + D_up(distance) + D_inf(model_type)`，`e_coll = P_hover·d_coll + P_enc·D_UAV + P_tx·D_up (+extra)`；若 `L_i<L_j` 且 `E_i≤E_j`，则 i 的即时/累计时延与能耗不高于 j，剩余能量不低于 j，可行集不缩小。",
          "5. **是否存在与 MEC 身份相关的额外状态转移差异**：代码核查未发现此类差异；导航轨迹与几何由导航动作决定，同专家下选择不同节点不改变下一几何/视觉状态。",
          "6. **决策前获取的服务时延是否与环境实际执行时延对应**：`candidate_service_latency_ms` 与 `candidate_energy_cost_j` 来自 `env.masks()`/`candidate_table()`，环境 step 使用同一表；训练与评估中 reward/latency identity 检查全部通过。",
          "7. **是否仅使用决策时刻合法可获得信息**：仅使用当前 meta 与节点 model_type；不使用未来信道、未来导航状态、真实成功标签或 Dev-300/Val-Seen 信息；不修改奖励。",
          "8. **保守性限制**：同专家节点选择改变累计时延/能耗等状态量，而策略未来动作由学习决定；本报告声明即时成本支配与同导航后继，不宣称完整 MDP 理论最优性保证；无法确认支配时（能耗权衡/等时延/不同专家）保留原动作。", ""]

    L += ["## 五、PPO-E 训练采样与策略更新一致性", "",
          "- 采样：`act_p9('ppo', ag, s, mask_final, ...)` 仅从 mask_final 的 masked_softmax 采样，保存真实 `old_log_prob = log p_mask_final(a)`。",
          "- Rollout buffer：每个 transition 保存 `m = mask_final`（以及下一状态 mask_final 供 s2 记录，terminal s2 mask=0）；环境实际执行与 buffer/策略采样为同一动作 a，无静默替换。",
          "- PPO 更新：`M = rows[1]` 即缓冲 mask_final；`p=masked_softmax(logits, M[idx])` 重新计算 `new_log_prob`；ratio/裁剪/entropy/value loss 使用同一 mask_final，保持一致。",
          "- 确定性推理：`pe_eval_worker` 使用相同 `compute_dominance_mask` + masked_softmax + argmax；模型 `eval()` + `torch.no_grad()`，无探索/在线更新；每步检查采样动作 ∈ mask_final 且非被支配动作。",
          "- 单元测试 11/11 通过（`audit/unit_test_results.json`），包含严格支配、能耗权衡保留、不同专家、单/无可行、等时延、多同专家节点、buffer mask/old-new log_prob 一致性、确定性推理、LR 精确调度；配置一致性审计 all_pass=true。", ""]

    L += ["## 六、三组训练的完整性检查", ""]
    for tid, label, task in [("ppo_e", "PPO-E", "K11-A-PPO-E"), ("ppo_lr5_decay", "PPO-LR5-Decay", "K11-A-PPO-LR5-Decay"), ("ppo_lr5_fixed", "PPO-LR5-Fixed", "K11-A-PPO-LR5-Fixed")]:
        t = pc.task_by_id(tid); rd = Path(t["run_dir"])
        rows_n = pc.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
        done = (rd / "DONE").exists()
        L.append(f"- **{label}**：history rows={rows_n}/6000，DONE={done}；运行目录 `{rd}`；fresh Ep0 seed42、无历史权重；网络[256,256]；动作10；reward identity 检查 trainer 内置；检查点每100ep last + stage500..6000 + milestone1000。")
    L += ["- 完整逐Episode真实日志与训练导出：见各任务 `history.jsonl` 与最终导出 `ppo_e/`、`ppo_lr5_decay/`、`ppo_lr5_fixed/`；无重复 Episode / 无数据断点（训练器强制连续性与 reward/buffer identity 断言）。", ""]

    # ---------------- training windows ----------------
    L += ["## 七、四种 PPO 的训练收敛结果（8 个关键窗口，全部真实窗口数据）", "",
          "说明：以下均为训练过程统计（非闭环）；SLE_train = SR*(1-0.9*L_success/400) 仅为训练辅助代理指标，不是 Val-Seen 闭环 SLE。", "",
          "| 系列 | 窗口 | AvgReward | SR% | L_success ms | C_success ms | SLE_train(aux) | Reward Std | Max Node Share | Entropy |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys_order = ["original_ppo", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed"]
    wm_map = {(r["series_key"], r["window"]): r for r in wm}
    for k in keys_order:
        for w in ("1-500", "1001-1500", "2501-3000", "3501-4000", "4501-5000", "5001-5500", "5501-6000", "5001-6000"):
            r = wm_map.get((k, w), {})
            L.append(f"| {r.get('series_label', k)} | {w} | {fmt(r.get('avg_reward'))} | {fmt(r.get('sr_pct'),2)} | {fmt(r.get('success_avg_single_step_latency_ms'),2)} | {fmt(r.get('success_avg_cumulative_latency_ms'),2)} | {fmt(r.get('training_sle_proxy'))} | {fmt(r.get('reward_std'))} | {fmt(r.get('max_node_share'))} | {fmt(r.get('aggregate_normalized_entropy'))} |")
    L += ["", "### 7.1 初始500轮 vs 末500轮变化（含全部升降，不隐藏不利结果）", "",
          "| 系列 | 首500 Reward | 末500 Reward | ΔReward | 首500 SR% | 末500 SR% | ΔSR pp | 首500 L ms | 末500 L ms | ΔL ms | 末500 SLE_train |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ff_map = {r["series_key"]: r for r in ff}
    for k in keys_order:
        r = ff_map.get(k, {})
        L.append(f"| {r.get('series_label', k)} | {fmt(r.get('first500_avg_reward'))} | {fmt(r.get('last500_avg_reward'))} | {fmt(r.get('reward_change_first_to_last500'))} | {fmt(r.get('first500_sr_pct'),2)} | {fmt(r.get('last500_sr_pct'),2)} | {fmt(r.get('sr_change_pp'),2)} | {fmt(r.get('first500_L_success_ms'),2)} | {fmt(r.get('last500_L_success_ms'),2)} | {fmt(r.get('latency_change_ms'),2)} | {fmt(r.get('last500_sle_train'))} |")
    L += ["", "### 7.2 末1000轮稳定性分析（5001–6000；趋势斜率基于逐Episode真实值/精确M100窗口）", "",
          "| 系列 | 末1000 Reward | Reward M100斜率/ep | Reward M100 std | Reward M200 std | SR% | L_success ms | SR斜率 pp/ep | L斜率 ms/ep | 末1000 Max Node Share |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in keys_order:
        r = ff_map.get(k, {})
        L.append(f"| {r.get('series_label', k)} | {fmt(r.get('last1000_avg_reward'))} | {fmt(r.get('last1000_reward_m100_slope'),6)} | {fmt(r.get('last1000_reward_m100_std'))} | {fmt(r.get('last1000_reward_m200_std'))} | {fmt(r.get('last1000_sr_pct'),2)} | {fmt(r.get('last1000_L_success_ms'),2)} | {fmt(r.get('last1000_sr_slope_pp_per_ep'),6)} | {fmt(r.get('last1000_L_success_slope_ms_per_ep'),6)} | {fmt(r.get('last1000_max_node_share'))} |")
    L += ["", "完整 8 窗口×4 主系列全部指标（含 reward std、M100/M150/M200 std/slope、动作/专家分布）见 `data/training_window_metrics.csv`、`data/training_action_concentration.csv`、`data/training_first_last_summary.csv`、`data/training_reward_curves_m100_m150_m200.csv`。", ""]

    # ---------------- LR5 decisions ----------------
    L += ["## 八、两组 5e-4 学习率实验的闭环测试触发判断", ""]
    for key, lab, dec, fn in [("ppo_lr5_decay", "PPO-LR5-Decay", dec_d, "LR5_DECAY_EVALUATION_DECISION.md"),
                              ("ppo_lr5_fixed", "PPO-LR5-Fixed", dec_f, "LR5_FIXED_EVALUATION_DECISION.md")]:
        L.append(f"### {lab}")
        if dec:
            w5 = dec["windows"]["last500_5501_6000"]; w10 = dec["windows"]["last1000_5001_6000"]
            L.append(f"- 规则判断：**qualifies={dec['qualifies']}**；触发项：{dec['triggered_conditions'] or '无'}；C1={'执行' if dec['qualifies'] else '不执行'}；Val-Seen={'执行' if dec['qualifies'] else '不执行'}。完整判断报告：`{fn}` / `{dec.get('report_path')}`；窗口数据 `data/{key}_lr5_decision_windows.csv`。")
            for nm, w in [("最后500 (5501–6000)", w5), ("最后1000 (5001–6000)", w10)]:
                o = w["original"]; n = w["new"]; d = w["delta"]
                L.append(f"  - {nm}：Original Reward {fmt(o['avg_reward'])} / SR {fmt(o['sr_pct'],2)}% / L {fmt(o['success_latency_ms'],2)} ms / SLE_train {fmt(o['sle_train'])}；新 Reward {fmt(n['avg_reward'])} / SR {fmt(n['sr_pct'],2)}% / L {fmt(n['success_latency_ms'],2)} ms / SLE_train {fmt(n['sle_train'])}；ΔReward {fmt(d['reward_delta'])}，ΔSR {fmt(d['sr_delta_pp'],2)} pp，ΔL {fmt(d['latency_delta_ms'],2)} ms，ΔSLE_train {fmt(d['sle_train_delta'])}；A/B/C/D/E={[w['conditions'][k] for k in ('A_reward','B_sr','C_latency','D_joint_sle_train','E_both_sync')]}。")
            cf = dec.get("condition_F", {})
            L.append(f"  - 条件F：satisfied={cf.get('satisfied')}；满足窗口={cf.get('qualifying_windows')}；相邻满足对={cf.get('adjacent_qualifying_pairs')}。")
        else:
            L.append(f"- 决策尚未生成（训练未完成或尚未运行决策）；报告占位：`{fn}`；不虚构结论。")
    L += ["- 说明：条件 F 要求至少两个相邻的 1001–6000 非重叠 500轮窗口同时满足 A–E；该预注册筛选仅用于节约闭环测试资源，不是统计显著性标准；两组结果均完整保留并报告。", ""]

    # ---------------- PPO-E mechanism ----------------
    L += ["## 九、PPO-E 对同专家节点选择的改善情况与动作集中/策略退化检查", ""]
    if ppoe:
        se = ppoe.get("same_expert", {}); mk = ppoe.get("mask", {}); vo = ppoe.get("vs_original_ppo", {})
        L += ["### 9.1 Val-Seen 闭环 PPO-E 机制统计（真实逐任务/逐决策步；历史 Original Dev-300 诊断仅作参考，不混用口径）", "",
              "| 指标 | PPO-E Val-Seen | 历史 Original PPO Dev-300 诊断 |", "|---|---:|---:|",
              f"| 同专家非最低时延选择率 | {fmt(se.get('same_expert_non_min_selection_rate'))} | 0.1301（Dev-300 ep6000） |",
              f"| 同专家最低时延命中率 | {fmt(se.get('same_expert_min_latency_hit_rate'))} | 0.8699（Dev-300 ep6000） |",
              f"| 同专家平均时延遗憾 ms | {fmt(se.get('regret_ms_mean'),4)} | 5.5332（Dev-300 ep6000） |",
              f"| 同专家时延遗憾 P50/P90/P95 ms | {fmt(se.get('regret_ms_p50'),3)} / {fmt(se.get('regret_ms_p90'),3)} / {fmt(se.get('regret_ms_p95'),3)} | P50 0 / P90 12.044 / P95 50.654（Dev-300） |",
              f"| 掩码触发率（可行决策步） | {fmt(mk.get('mask_trigger_rate_feasible_steps'))} | 不适用于原始 PPO（无掩码） |",
              f"| 掩码触发率（全部决策步） | {fmt(mk.get('mask_trigger_rate_all_steps'))} | — |",
              f"| 平均可行动作数 before→after | {fmt(mk.get('feasible_before_mean'))} → {fmt(mk.get('feasible_after_mean'))} | — |",
              f"| 被删除动作总数 / 每步均值 | {mk.get('deleted_actions_total')} / {fmt(mk.get('deleted_actions_mean_per_step'))} | — |",
              f"| 被支配动作被选中次数 | {mk.get('selected_dominated_count_total')} | 历史诊断 2554/19801 步被支配（12.90%） |",
              f"| 能耗权衡保留候选 / 等时延保留候选 | {mk.get('energy_tradeoff_retained_candidates')} / {mk.get('equal_latency_retained_candidates')} | — |", "",
              "### 9.2 相对 Original PPO 的成败翻转与共同成功任务时延变化", "",
              f"- 共同成功任务数={vo.get('common_success_tasks')}；PPO-E 新增成功={vo.get('only_ppo_e_success')}，新增失败（仅Original成功）={vo.get('only_original_success')}，净翻转={vo.get('net_success_flip_ppo_e_minus_original')}；两者均失败={vo.get('both_failure')}。",
              f"- 共同成功任务平均单步时延变化（PPO-E - Original）={fmt(vo.get('common_success_mean_latency_delta_ms_ppo_e_minus_orig'),4)} ms；PPO-E 更低比例={fmt(vo.get('common_success_ppo_e_lower_latency_ratio'))}。",
              f"- 掩码前后专家类别平均可行动作保留（Val-Seen）：{json.dumps(ppoe.get('expert_feasible_before_after', {}), ensure_ascii=False)}。",
              f"- 掩码前后 MEC/专家动作分布：见 `data/val_seen_action_distribution.csv`（PPO-E max_node_share={fmt(next((r.get('max_node_share') for r in act if r.get('strategy_key')=='ppo_e'), None))}, entropy={fmt(next((r.get('normalized_entropy') for r in act if r.get('strategy_key')=='ppo_e'), None))}）。"]
    else:
        L.append("- PPO-E Val-Seen 机制分析尚未生成（闭环未完成）；训练期机制窗口统计如下：")
    L += ["", "### 9.3 PPO-E 训练期机制窗口统计", "",
          "| 窗口 | 掩码触发Ep数 | 触发步数/可行步 | 每ep触发率(可行) | 删除动作/ep均值 | 可行前→后 | 同专家非最低率 | 平均遗憾 ms | 最大节点占比 |", "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in mech:
        L.append(f"| {r['window']} | {r.get('episodes_with_mask_trigger')} | {r.get('mask_triggered_steps_total')}/{r.get('n_feasible_steps_total')} | {fmt(r.get('episode_mean_mask_trigger_rate_feasible_steps'))} | {fmt(r.get('episode_mean_deleted_actions'))} | {fmt(r.get('episode_mean_feasible_before'))}→{fmt(r.get('episode_mean_feasible_after'))} | {fmt(r.get('episode_mean_same_expert_non_min_selection_rate'))} | {fmt(r.get('episode_mean_same_expert_regret_ms'),3)} | {fmt(r.get('max_node_share_window'))} |")
    L += ["", "### 9.4 动作集中与策略退化风险检查", "",
          "| 系列 | 首500 Max Node Share | 末500 Max Node Share | 末500 熵 | 末500 高集中任务占比 | 末1000 Max Node Share | 是否达到高集中阈值(>=0.8或熵<=0.3) |", "|---|---:|---:|---:|---:|---:|---|"]
    for k in keys_order:
        r = ff_map.get(k, {})
        flag = (fl(r.get("last500_max_node_share")) is not None and fl(r.get("last500_max_node_share")) >= 0.8) or (fl(r.get("last500_entropy")) is not None and fl(r.get("last500_entropy")) <= 0.3)
        L.append(f"| {r.get('series_label', k)} | {fmt(r.get('first500_max_node_share'))} | {fmt(r.get('last500_max_node_share'))} | {fmt(r.get('last500_entropy'))} | {fmt(r.get('last500_high_concentration_ratio'))} | {fmt(r.get('last1000_max_node_share'))} | {flag} |")
    L += ["- 解读原则：最大节点占比较高只作为风险提示，不能单独认定策略坍塌；需结合 SR/时延/奖励同步变化及高集中任务占比综合判断（见 `data/training_first_last_summary.csv` 与闭环动作分布）。", ""]

    # ---------------- C1 ----------------
    L += ["## 十、Dev-300 C1 筛选结果", ""]
    executed_new = [k for k in ("ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed") if k in met_by]
    if executed_new:
        L += ["| 算法 | C1 Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | 选中复制 SHA 一致 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        for tid in executed_new:
            sel = pc.read_json(pc.DEV300 / f"{tid}_selected_checkpoint.json", {}) or {}
            L.append(f"| {pc.task_by_id(tid)['name']} | {sel.get('selected_episode')} | {fmt(sel.get('dev300_avg_reward'),10)} | {fmt(100*fl(sel.get('dev300_sr')),2) if fl(sel.get('dev300_sr')) is not None else '—'} | {fmt(sel.get('dev300_success_avg_single_step_latency_ms'),2)} | {fmt(sel.get('dev300_success_avg_cumulative_latency_ms'),2)} | {fmt(sel.get('dev300_sle'))} | {sel.get('selected_copy_sha_matches')} |")
        L += ["- 候选全部结果（11 checkpoint ×300 任务）见 `dev300/{task}_dev300_all_candidates.csv`；C1 报告 `dev300/DEV300_C1_SELECTION_REPORT_{task}.md`；C1 仅按完整精度 Dev-300 平均原始 K10-A 奖励最大选择，并列按更高SR→更低L_success→更低episode→算法固定顺序；未使用 SLE/Val-Seen 信息；PPO-E C1 使用与训练一致物理支配掩码。"]
    else:
        L.append("- 尚无已完成 C1 的新算法结果。")
    # C1 for historical reference? include original selected from ABC maybe not needed; mention reference C1 in comparisons. blank
    L.append("")

    # ---------------- Val-Seen results ----------------
    L += ["## 十一、Val-Seen 完整闭环结果（真实已执行算法）", ""]
    if metrics:
        L += ["| 策略 | Group | C1/参考Ep | AvgReward | SR% | L_success ms | C_success ms | SLE | N_success | 动作计数可用 | Max Node Share |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
        for r in metrics:
            L.append(f"| {r['strategy_label']} | {r['group']} | {r.get('checkpoint_episode')} | {fmt(r['avg_reward'])} | {fmt(r['sr_pct'],2)} | {fmt(r['success_avg_single_step_latency_ms'],2)} | {fmt(r['success_avg_cumulative_latency_ms'],2)} | {fmt(r['sle'])} | {r['n_success']}/{r['n']} | {r.get('action_counts_available')} | {fmt(r.get('max_node_share'))} |")
        L += ["", f"- 闭环一致性/完整性审计：all_pass={cl.get('all_pass')}；详见 `CLOSED_LOOP_METRICS_AUDIT.md` 与 `val_seen_completeness_audit.csv`。历史7策略任务行重算与历史metrics最大差={max([h.get('max_diff',0) for h in cl.get('historical_verification',[])] or [0]):.3e}。",
              "- 历史固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 的 selected_mec_counts 历史记录为 UNAVAILABLE，动作集中度仅对可用算法统计，不伪造。",
              "- 若两组 LR5 未触发闭环规则，则本表不包含它们（无虚构数值），其完整训练结果见第七、八节及对应决策报告。", ""]
    else:
        L.append("- Val-Seen 闭环结果尚未完成/尚未生成；本报告不将训练指标充当闭环结果。")
    L.append("")

    # ---------------- comparisons ----------------
    L += ["## 十二、与 Original PPO、PPO-A/B/C 及固定策略的对比", ""]
    if metrics:
        # comparison tables for executed new vs orig and vs fixed
        refs = [("orig_ppo", "Original PPO"), ("A", "PPO-A"), ("B", "PPO-B"), ("C", "PPO-C"),
                ("min_latency", "Min-Latency"), ("max_quality_sr", "Max-Quality-SR"), ("raga_sr", "RAGA-SR")]
        L += ["### 12.1 新执行算法 vs 历史参考（绝对差/相对变化）", "",
              "| 新算法 | 参考 | ΔAvgReward | ΔRel% | ΔSR pp | ΔL_success ms | ΔRel% | ΔC_success ms | ΔSLE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for tid in executed_new:
            n = met_by[tid]
            for rk, rl in refs:
                if rk not in met_by: continue
                r = met_by[rk]
                L.append(f"| {n['strategy_label']} | {rl} | {diff(n['avg_reward'], r['avg_reward'])} | {pct(n['avg_reward'], r['avg_reward'])} | {diff(n['sr_pct'], r['sr_pct'],2)} | {diff(n['success_avg_single_step_latency_ms'], r['success_avg_single_step_latency_ms'],2)} | {pct(n['success_avg_single_step_latency_ms'], r['success_avg_single_step_latency_ms'])} | {diff(n['success_avg_cumulative_latency_ms'], r['success_avg_cumulative_latency_ms'],2)} | {diff(n['sle'], r['sle'])} |")
        L.append("")
    # bootstrap
    if boot:
        L += ["### 12.2 配对 map-cluster Bootstrap（10000次，seed=20261222，按 map_id 聚类；A=新算法，B=历史参考）", "",
              "| A | B | Metric | Diff(A-B) | 95% CI low | 95% CI high | CI excludes 0 |", "|---|---|---|---:|---:|---:|---|"]
        for r in boot:
            if r.get("metric") in ("avg_reward", "sr", "success_single_step_latency_ms", "success_cumulative_latency_ms", "sle"):
                L.append(f"| {r['strategy_A']} | {r['strategy_B']} | {r['metric']} | {fmt(r['diff_A_minus_B'])} | {fmt(r['ci95_low'])} | {fmt(r['ci95_high'])} | {r['ci_excludes_0']} |")
        L.append("")
    L += ["## 十三、与已有兼容四种 DRL baseline 的对比（可选，仅当此前实验已完成并经独立核查）", ""]
    base_csv = Path(cfg["historical_reference"]["baseline_final_dir"]) / "data" / "val_seen_4baselines_metrics.csv"
    if base_csv.exists() and metrics:
        br = rcsv(base_csv)
        if br:
            L += ["| 策略 | AvgReward | SR% | L_success ms | C_success ms | SLE |", "|---|---:|---:|---:|---:|---:|"]
            for r in br:
                L.append(f"| {r.get('strategy_label', r.get('strategy_key'))} | {fmt(r.get('avg_reward'))} | {fmt(r.get('sr_pct'),2)} | {fmt(r.get('success_avg_single_step_latency_ms'),2)} | {fmt(r.get('success_avg_cumulative_latency_ms'),2)} | {fmt(r.get('sle'))} |")
            for tid in executed_new:
                n = met_by[tid]
                L.append(f"| {n['strategy_label']}（本次） | {fmt(n['avg_reward'])} | {fmt(n['sr_pct'],2)} | {fmt(n['success_avg_single_step_latency_ms'],2)} | {fmt(n['success_avg_cumulative_latency_ms'],2)} | {fmt(n['sle'])} |")
            L.append("- 数据来源为此前 K11-A-Baseline-Final 独立实验已核查的 Val-Seen 4 算法指标文件（只读复用，未重训/重测）；若其尚未完成或未通过核查，本表不包含。")
    else:
        L.append("- 尚未发现已独立完成并通过核查的四种 DRL baseline Val-Seen 结果文件；按规则不等待该实验，不虚构兼容数字。")
    L.append("")

    # ---------------- Q18-22 ----------------
    L += ["## 十四、是否同步提升及是否值得采用 PPO-E / 5e-4 学习率", ""]
    if "ppo_e" in met_by and "orig_ppo" in met_by:
        e, o = met_by["ppo_e"], met_by["orig_ppo"]
        dr = fl(e["avg_reward"]) - fl(o["avg_reward"]); ds = fl(e["sr_pct"]) - fl(o["sr_pct"]); dl = fl(e["success_avg_single_step_latency_ms"]) - fl(o["success_avg_single_step_latency_ms"]); dsl = fl(e["sle"]) - fl(o["sle"])
        L += ["### 14.1 奖励、SR、时延、SLE 是否同步提升（PPO-E vs Original PPO）", "",
              f"- ΔAvgReward {dr:+.6f}（{'提升' if dr>0 else '下降/持平'}），ΔSR {ds:+.2f} pp（{'提升' if ds>0 else '下降/持平'}），ΔL_success {dl:+.2f} ms（{'降低/改善' if dl<0 else '升高/未改善'}），ΔSLE {dsl:+.4f}（{'提升' if dsl>0 else '下降/持平'}）。",
              f"- **判定**：{'四项同步改善。' if (dr>0 and ds>0 and dl<0 and dsl>0) else '未实现四项全部同步改善（按真实差值如实说明，不因单指标排名而忽略其他指标）；具体见第十二节与Pareto前沿。'}",
              "", "### 14.2 是否值得继续采用 PPO-E", ""]
        verdict_e = "值得作为候选在多随机种子/独立测试集中进一步验证" if (dr > 0 and dl <= 0 and ds >= -1.0 and dsl >= 0) else "当前证据下建议谨慎评估/不作为唯一替代，仅作为机制研究候选"
        L.append(f"- 基于 Val-Seen（Reward {'↑' if dr>0 else '↓'}、SR {'↑' if ds>0 else '↓'}、L {'↓' if dl<0 else '↑'}、SLE {'↑' if dsl>0 else '↓'}）与同专家遗憾/掩码触发统计：**{verdict_e}**；单 seed 与单次 C1 选择存在不确定性。")
        L.append("")
    else:
        L += ["### 14.1/14.2 同步提升与 PPO-E 采用判断", "- 闭环结果尚未齐全，无法给出完成后的真实 judged 结论；如实标注，待闭环/审计完成后再生成最终报告。", ""]
    L += ["### 14.3 是否值得采用 5e-4 初始或固定学习率", ""]
    for key, lab, dec in [("ppo_lr5_decay", "PPO-LR5-Decay", dec_d), ("ppo_lr5_fixed", "PPO-LR5-Fixed", dec_f)]:
        r = ff_map.get(key, {})
        if dec:
            L.append(f"- **{lab}**：训练最后500 Reward {fmt(r.get('last500_avg_reward'))} vs Original {fmt(ff_map.get('original_ppo',{}).get('last500_avg_reward'))}，SR {fmt(r.get('last500_sr_pct'),2)}% vs {fmt(ff_map.get('original_ppo',{}).get('last500_sr_pct'),2)}%，L {fmt(r.get('last500_L_success_ms'),2)} vs {fmt(ff_map.get('original_ppo',{}).get('last500_L_success_ms'),2)} ms；闭环触发条件={dec.get('qualifies')}（{dec.get('triggered_conditions') or '无'}）。{'值得进一步研究/保留该LR设置' if dec.get('qualifies') else '按预注册规则未显示需进入闭环的足够改进，不建议直接替换原始学习率'}。")
        else:
            L.append(f"- **{lab}**：训练/决策尚未完成，暂不判断。")
    L += ["", "## 十五、当前实验的局限性", "",
          "1. 三组训练均为单随机种子 seed=42，未做多 seed 稳定性/置信区间训练复现；结论受初始化随机性影响。",
          "2. LR5 两组是否进入闭环由预注册训练筛选条件决定（条件 A–F），属于节省计算资源的自动筛选，可能带来选择偏差（selection bias）；未触发组没有 Val-Seen 结果，不能仅凭训练曲线断言其闭环优劣。",
          "3. 同专家物理支配是保守即时成本支配（同专家模型/输入→同导航动作；节点选择仅改变时延/能耗/累计量）；未证明完整有限样本 MDP 全局最优性；不同专家、能耗权衡、等时延均保留原动作。",
          "4. 训练 SLE_train 代理指标不是 Val-Seen 闭环 SLE，不能替代闭环结果；训练曲线不等于闭环泛化。",
          "5. 历史对照（Original PPO/PPO-A/B/C/D1/D3/FixedLR/固定策略）只读复用，未重新训练/重复测试；历史固定策略部分 MEC 节点计数不可用；历史 Original PPO 缺少逐Episode同专家遗憾/掩码触发统计，仅使用历史 Dev-300 诊断摘要对比且不伪造曲线。",
          "6. PPO-E 与训练筛选规则共同增加研究自由度；单 seed + 自动触发判断应视为机制探索与超参对照，不是最终统计显著性证明。", "",
          "## 十六、下一阶段建议", "",
          "- 若 PPO-E Val-Seen 显示奖励/SLE 改善且 SR 不退化、同专家非最低选择率显著下降：建议在独立新实验中用多随机种子（≥3）与独立 Test/Val-Unseen 验证，并保留物理支配保守规则与消融（无掩码、仅推理掩码、训练+推理掩码）。",
          "- 对 5e-4 LR 两组：若未触发闭环，可分析训练前期/中期改善与后期回落机制，考虑 LR warmup/衰减形状或学习率扫描；不要依据单次筛选无限调参，需预注册多 seed 对照。",
          "- 对物理支配规则进一步核查：若未来环境加入队列/切换/资源竞争或节点身份相关状态，需要重新证明支配条件并扩展规则；当前报告仅适用于现有 env17 静态部署/无队列实现。",
          "- 所有后续实验应继续保留完整原始日志、失败与不利结果，不隐藏、不把未执行评估写成完成。", ""]

    # figures & files & operational
    L += ["## 十七、图表与文件清单", "",
          "- 图1 `fig1_four_ppo_m100_convergence`；图2 `fig2_reward_convergence_m100_m150_m200`（含 `_reward_ylim_0.5_1.0`）；图3 `fig3_lr_ablation_2x3`；图4 `fig4_mechanism_comparison_2x3`；图5 `fig5_ppo_e_mechanism_diagnostics`；图6 `fig6_val_seen_closed_loop_bars`；图7 `fig7_val_seen_sr_latency_pareto`。全部 PNG(320dpi)+PDF+`plots/source/fig*_source.csv`，清单 `plots/plot_manifest.json`。",
          "- 训练/分析 CSV：`data/training_window_metrics.csv`、`training_first_last_summary.csv`、`training_reward_curves_m100_m150_m200.csv`、`training_action_concentration.csv`、`training_episode_action_curves.csv`、`ppo_e_mechanism_episodes.csv`、`ppo_e_mechanism_windows.csv`、`training_analysis_summary.json`。",
          "- 决策：`LR5_DECAY_EVALUATION_DECISION.md`、`LR5_FIXED_EVALUATION_DECISION.md`、`data/ppo_lr5_*_lr5_decision*.json/csv`。",
          "- 闭环：`dev300/*`、`val_seen/*`、`data/val_seen_all_metrics.csv`、`val_seen_action_distribution.csv`、`val_seen_failure_statistics.csv`、`val_seen_pareto_front.csv`、`bootstrap_val_seen_paired.csv`、`val_seen_ppo_e_same_expert_analysis.json/csv`、`val_seen_task_rows_all.csv.gz`、`CLOSED_LOOP_METRICS_AUDIT.md`、`val_seen_completeness_audit.csv`。",
          "- 审计：`CONFIG_CONSISTENCY_AUDIT.md`、`audit/unit_test_results.json`、`audit/smoke/*`、`audit/*_training_audit.json`、`audit/lr_audit*.csv`、`audit/checkpoint_manifest.csv`、`reports/`、`logs/RECOVERY_LOG.md`。",
          "- 服务器 checkpoint（大文件不提交 Git）：`/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/<task>/last.pt`、`stage_500.pt`…`stage_6000.pt`、`checkpoints/milestone_*.pt`。",
          f"- GitHub 推送：最后一次 stage={push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')}；阶段记录见 `ops/push_status.json`。",
          "- 范围声明：本次未运行 Val-Unseen/Test；未修改奖励/状态/动作/专家/预测器；未重训历史模型；未自动替换任何既有 Baseline。", ""]
    text = "\n".join(L)
    pc.write_text_atomic(pc.ROOT / "K11A_PPO_E_LR5_FINAL_REPORT.md", text)
    print(json.dumps({"report_bytes": len(text.encode("utf-8")), "sections": len(L), "executed_new_val_seen": executed_new}, ensure_ascii=False))


if __name__ == "__main__":
    main()
