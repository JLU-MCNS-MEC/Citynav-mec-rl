#!/usr/bin/env python3
"""Final Chinese report for K11-A-DDQN-DDPG-B64-LR5e5 (Q1-Q16, all windows)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

DATA = bb.DATA


def rcsv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt(x, n=4, dash="—"):
    v = fl(x)
    return f"{v:.{n}f}" if v is not None else dash


def pct(new, old, n=2):
    a, b = fl(new), fl(old)
    if a is None or b is None or b == 0:
        return "—"
    return f"{100.0*(a-b)/b:+.{n}f}%"


def diff(a, b, n=4):
    x, y = fl(a), fl(b)
    if x is None or y is None:
        return "—"
    return f"{x-y:+.{n}f}"


def verdict_dir(new, old, higher_good=True, eps=0.0):
    a, b = fl(new), fl(old)
    if a is None or b is None:
        return "无数据"
    if abs(a - b) <= eps:
        return "基本持平"
    up = a > b
    return ("上升" if up else "下降") + ("（有利）" if up == higher_good else "（不利）")


def main():
    summ = bb.read_json(DATA / "analysis_summary.json", {}) or {}
    wm = rcsv(DATA / "training_window_metrics.csv")
    imp = rcsv(DATA / "training_improvement_summary.csv")
    cmp_rows = rcsv(DATA / "training_new_vs_original_summary.csv")
    diag = rcsv(DATA / "training_diagnostics_windows.csv")
    audit = bb.read_json(bb.AUDIT / "training_export_summary.json", {}) or {}
    audit_full = {a: bb.read_json(bb.AUDIT / a / "training_audit.json", {}) or {} for a in bb.ALGO_ORDER}
    plot_manifest = bb.read_json(bb.PLOTS / "plot_manifest.json", {}) or {}
    cfg_audit = bb.read_json(bb.AUDIT / "config_consistency_audit.json", {}) or {}
    smoke = bb.read_json(bb.AUDIT / "smoke_test_results.json", {}) or {}
    ck_rows = rcsv(bb.ROOT / "checkpoint_manifest.csv")
    windows = ["1-500", "501-1000", "1001-1500", "1501-2000", "2001-2500", "2501-3000",
               "3001-3500", "3501-4000", "4001-4500", "4501-5000", "3001-4000", "4001-5000", "1-5000"]

    def wrow(key, w):
        return next((r for r in wm if r["series_key"] == key and r["window"] == w), {}) or {}

    def wmget(key, w, f):
        return fl(wrow(key, w).get(f))

    def impget(key, f):
        r = next((r for r in imp if r["series_key"] == key), {}) or {}
        return fl(r.get(f))

    def diagget(key, w, f):
        r = next((r for r in diag if r["series_key"] == key and r["window"] == w), {}) or {}
        return fl(r.get(f))

    def cmpget(algo, f):
        r = next((r for r in cmp_rows if r["algorithm"] == algo), {}) or {}
        return fl(r.get(f))

    keys = {"ddqn_old": "ddqn_original_b128_lr1e4", "ddqn_new": "ddqn_new_b64_lr5e5",
            "ddpg_old": "ddpg_original_b128_lr1e4", "ddpg_new": "ddpg_new_b64_lr5e5",
            "td3": "td3_original_b128_lr1e4", "sac": "sac_original_b128_lr1e4", "ppo": "original_ppo"}
    labels = {"ddqn_old": "DDQN-B128-LR1e4（原三层配置E）", "ddqn_new": "DDQN-B64-LR5e5（新配置）",
              "ddpg_old": "DDPG-B128-LR1e4（原三层配置E）", "ddpg_new": "DDPG-B64-LR5e5（新配置）",
              "td3": "TD3-NetDepth-FixedLR（历史参考）", "sac": "SAC-NetDepth-FixedLR（历史参考）",
              "ppo": "Original K11-A PPO（历史参考）"}

    L = ["# K11-A-DDQN-DDPG-B64-LR5e5 最终实验报告", "",
         f"- 生成时间（北京时间）：{bb.now_bjt()}",
         f"- 实验名称：`{bb.EXP}`",
         "- 实验定位：**超参数敏感性对照实验**（仅改变 Batch Size 128→64 与固定学习率 1e-4→5e-5；不自动替换正式 Baseline）。",
         "- 范围：仅两组新正式训练 DDQN、DDPG，自 Episode 0、seed=42 独立随机初始化各 5000 Episode（2×5000=10000）；未进行 Dev-300/C1/Val-Seen/Val-Unseen/Test 测评，未启动新 TD3/SAC/PPO，未进行其他超参数搜索，未修改状态/动作/专家/预测器/奖励/任务顺序/RNG/其他超参数。",
         "- 数据来源：以下所有数值均由本次真实训练 `history.jsonl`、`updates.jsonl`、checkpoint 与历史参考数据经脚本计算生成，不硬编码、不伪造；所有窗口（含变好与变差）完整保留于 `data/training_window_metrics.csv` 等文件。", ""]

    # ---------- conclusions first ----------
    L += ["## 一、结论摘要（先结论）", ""]
    for algo, o, n in [("DDQN", "ddqn_old", "ddqn_new"), ("DDPG", "ddpg_old", "ddpg_new")]:
        L.append(f"- **{algo}**：首个500→最后500平均奖励：新配置 {fmt(wmget(n,'1-500','avg_reward'))}→{fmt(wmget(n,'4501-5000','avg_reward'))}"
                 f"（提升 {diff(wmget(n,'4501-5000','avg_reward'), wmget(n,'1-500','avg_reward'))}），"
                 f"原配置 {fmt(wmget(o,'1-500','avg_reward'))}→{fmt(wmget(o,'4501-5000','avg_reward'))}"
                 f"（提升 {diff(wmget(o,'4501-5000','avg_reward'), wmget(o,'1-500','avg_reward'))}）；"
                 f"最后500平均奖励较原配置 {diff(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}（{pct(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}）。"
                 f"训练成功率（最后一个500）：{fmt(wmget(n,'4501-5000','sr_pct'),2)}% vs 原 {fmt(wmget(o,'4501-5000','sr_pct'),2)}%（{diff(wmget(n,'4501-5000','sr_pct'), wmget(o,'4501-5000','sr_pct'),2)} pp）；"
                 f"成功单步时延：{fmt(wmget(n,'4501-5000','success_avg_single_step_latency_ms'),2)} ms vs 原 {fmt(wmget(o,'4501-5000','success_avg_single_step_latency_ms'),2)} ms。")
    L += ["- 稳定性与集中度：详见第四节 Q4–Q6、Q10；Q/TD 与 actor/critic 稳定性详见 Q11–Q12；新配置的优缺点、继续训练到6000与独立闭环测试价值分别见 Q13–Q16。",
          "- **重要归因限制**：本实验同时改变 Batch Size 与固定学习率，所有新旧差异只能归因于“Batch64+LR5e-5 组合”，**不能单独归因于其中某一个超参数**；本实验不因结果好坏自动调参，也不自动替代正式基线。", ""]

    # ---------- design & completion ----------
    L += ["## 二、实验完成情况与可审计性", ""]
    for algo in bb.ALGO_ORDER:
        a = audit.get("algorithms", {}).get(algo, {})
        L.append(f"- **{bb.LABEL[algo]}**：真实连续记录 {a.get('history_rows')} 条（Episode 1..5000 连续无重复/缺失），"
                 f"梯度更新记录 {a.get('updates_logged')} 条，LR 偏差 {a.get('lr_deviation_count')}，Batch 偏差 {a.get('batch_deviation_count')}，"
                 f"审计通过：**{a.get('pass')}**；errors={a.get('errors')}。")
    L += [f"- 配置一致性审计：`CONFIG_CONSISTENCY_AUDIT.md` all_pass={cfg_audit.get('all_pass')}；DDQN 真 Double DQN 源码审计={cfg_audit.get('source_code_audit',{}).get('ddqn_pass')}；DDPG 原版实现源码审计={cfg_audit.get('source_code_audit',{}).get('ddpg_pass')}。",
          f"- Smoke 测试：DDQN={smoke.get('results',{}).get('ddqn',{}).get('all_pass')}，DDPG={smoke.get('results',{}).get('ddpg',{}).get('all_pass')}（临时 smoke 状态已清除，正式训练自 Ep0 seed42 重新初始化）。",
          "- 新训练配置：hidden `[256,256,256]` ReLU；state 159 / action 10；batch 64；fixed LR 5e-5（DDQN `opt`；DDPG `opt_q`、`opt_pi`，全部参数组）；Adam；无 scheduler/衰减/warmup；gamma=1.0；warmup=2000；replay=50000；update_every=4；target_sync_steps=200；tau=0.005；n-step=5；epsilon 1.0→0.05 over 4000 后保持 0.05；K10-A 原奖励 `0.1*S+0.9*(1-L/400)`；原任务采样顺序与 RNG；原专家/预测器冻结。",
          "- 完整 LR/Batch Size 审计见 `LR_BATCHSIZE_AUDIT.md` 与 `lr_batchsize_audit.csv`；每梯度更新实际 batch 与每参数组 LR 详见 `ddqn/updates.csv.gz`、`ddpg/updates.csv.gz`；每 Episode 实际 LR/Batch 详见 `ddqn/history.jsonl.gz`、`ddpg/history.jsonl.gz`。",
          "- Checkpoint：`last.pt` 每 100 Episode 更新并保存可恢复状态，独立 stage checkpoint Episode 500,1000,...,5000；清单与 SHA256 见 `checkpoint_manifest.csv`；服务器路径如下："]
    for t in bb.TASKS:
        L.append(f"  - {t['label']}：`{t['run_dir']}`")
    L += ["- 本次没有使用历史 5000/6000 权重、优化器或 Replay；未进行任何闭环测试/Dev-300/C1 筛选。",
          "- 历史参考数据使用校验：原三层固定学习率 DDQN/DDPG 与历史 TD3/SAC/原版 PPO 均读取真实 `history.jsonl` 的前 5000 Episode（即使历史后续延长到 6000/7000，均严格截断到 1..5000）；无重新训练历史模型。", ""]

    # ---------- all-window table ----------
    L += ["## 三、全窗口训练指标（所有 13 个窗口，含变好与变差）", "",
          "指标定义：每窗口按 Episode 等权（task-equal/row-equal）统计；成功时延仅统计成功 Episode；`SLE_train_proxy = SR*(1-0.9*L_success/400)` 仅为**训练辅助统计**，不是闭环 SLE，也不是训练奖励；真实逐任务行无重复平滑。", "",
          "### 3.1 新配置（B64-LR5e5）与对应算法原配置（B128-LR1e4）", "",
          "| 窗口 | DDQN 原 Reward | DDQN 原 SR% | DDQN 原 L_succ ms | DDQN 新 Reward | DDQN 新 SR% | DDQN 新 L_succ ms | DDQN ΔReward | DDQN ΔSR pp | DDPG 原 Reward | DDPG 原 SR% | DDPG 原 L_succ ms | DDPG 新 Reward | DDPG 新 SR% | DDPG 新 L_succ ms | DDPG ΔReward | DDPG ΔSR pp |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in windows:
        ro, rn, po, pn = keys["ddqn_old"], keys["ddqn_new"], keys["ddpg_old"], keys["ddpg_new"]
        o_r, n_r = wmget(ro, w, "avg_reward"), wmget(rn, w, "avg_reward")
        o_s, n_s = wmget(ro, w, "sr_pct"), wmget(rn, w, "sr_pct")
        o_l, n_l = wmget(ro, w, "success_avg_single_step_latency_ms"), wmget(rn, w, "success_avg_single_step_latency_ms")
        po_r, pn_r = wmget(po, w, "avg_reward"), wmget(pn, w, "avg_reward")
        po_s, pn_s = wmget(po, w, "sr_pct"), wmget(pn, w, "sr_pct")
        po_l, pn_l = wmget(po, w, "success_avg_single_step_latency_ms"), wmget(pn, w, "success_avg_single_step_latency_ms")
        L.append(f"| {w} | {fmt(o_r)} | {fmt(o_s,2)} | {fmt(o_l,2)} | {fmt(n_r)} | {fmt(n_s,2)} | {fmt(n_l,2)} | "
                 f"{diff(n_r,o_r)} | {diff(n_s,o_s,2)} | {fmt(po_r)} | {fmt(po_s,2)} | {fmt(po_l,2)} | "
                 f"{fmt(pn_r)} | {fmt(pn_s,2)} | {fmt(pn_l,2)} | {diff(pn_r,po_r)} | {diff(pn_s,po_s,2)} |")
    L += ["", "### 3.2 新配置全窗口补充指标（reward_std / 累计时延 / SLE_train 辅助 / 最大节点占比）", "",
          "| 算法 | 窗口 | Reward Std | 成功累计时延 ms | SLE_train_proxy | Max Node Share | 最常选节点 | 归一化熵 | 高集中任务占比 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in bb.ALGO_ORDER:
        k = keys[f"{algo}_new"]
        for w in windows:
            r = wrow(k, w)
            L.append(f"| {algo.upper()} | {w} | {fmt(r.get('reward_std'))} | {fmt(r.get('success_avg_cumulative_latency_ms'),2)} | "
                     f"{fmt(r.get('training_sle_proxy'))} | {fmt(r.get('max_node_share'))} | {r.get('most_selected_mec_node','—')} | "
                     f"{fmt(r.get('aggregate_normalized_entropy'))} | {fmt(r.get('high_concentration_episode_ratio'))} |")
    L += ["", "### 3.3 历史参考系列（TD3/SAC/原版 PPO，均截断前5000 Episode；仅作训练指标参考，非闭环结果）", "",
          "| 系列 | 窗口 | AvgReward | SR% | 成功单步时延 ms | 成功累计时延 ms | SLE_train_proxy | Reward Std | Max Node Share |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("td3", "sac", "ppo"):
        for w in ("1-500", "4501-5000", "1-5000"):
            r = wrow(keys[key], w)
            L.append(f"| {labels[key]} | {w} | {fmt(r.get('avg_reward'))} | {fmt(r.get('sr_pct'),2)} | "
                     f"{fmt(r.get('success_avg_single_step_latency_ms'),2)} | {fmt(r.get('success_avg_cumulative_latency_ms'),2)} | "
                     f"{fmt(r.get('training_sle_proxy'))} | {fmt(r.get('reward_std'))} | {fmt(r.get('max_node_share'))} |")
    L += ["", "说明：完整 7 个系列 × 13 窗口全部指标（含 M100/M150/M200 标准差、拟合斜率、去趋势标准差、最大局部回撤、改进幅度等）见 `data/training_window_metrics.csv`；M100/M150/M200 全量曲线见 `data/training_reward_m100_m150_m200.csv`、`data/training_sr_latency_m100_m200.csv`；动作集中度见 `data/training_action_concentration.csv`；稳定性汇总见 `data/training_improvement_summary.csv`；诊断见 `data/training_diagnostics_windows.csv`。", ""]

    # ---------- Q1-Q16 ----------
    L += ["## 四、16 个问题逐项回答", ""]
    def qa_series(algo):
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        first_new = wmget(n, "1-500", "avg_reward"); last_new = wmget(n, "4501-5000", "avg_reward")
        first_old = wmget(o, "1-500", "avg_reward"); last_old = wmget(o, "4501-5000", "avg_reward")
        gain_new = (last_new - first_new) if (last_new is not None and first_new is not None) else None
        gain_old = (last_old - first_old) if (last_old is not None and first_old is not None) else None
        w1n, w2n, w3n = wmget(n, "501-1000", "avg_reward"), wmget(n, "1001-1500", "avg_reward"), wmget(n, "1501-2000", "avg_reward")
        w1o, w2o, w3o = wmget(o, "501-1000", "avg_reward"), wmget(o, "1001-1500", "avg_reward"), wmget(o, "1501-2000", "avg_reward")
        return (o, n, first_new, last_new, first_old, last_old, gain_new, gain_old,
                w1n, w2n, w3n, w1o, w2o, w3o)

    for qi, algo in [(1, "ddqn"), (2, "ddpg")]:
        o, n, fn, ln, fo, lo, gn, go, w1n, w2n, w3n, w1o, w2o, w3o = qa_series(algo)
        speed = "—"
        if gn is not None and go is not None:
            if gn > go * 1.05: speed = "首末500提升幅度更大（收敛/提升速度更快）"
            elif gn < go * 0.95: speed = "首末500提升幅度更小（奖励提升速度较慢）"
            else: speed = "首末500提升幅度接近原配置"
        L += [f"### Q{qi}：降低 Batch 到 64 并降低固定 LR 到 5e-5 后，{algo.upper()} 的 Reward 提升速度有何变化？", "",
              f"- 新配置窗口均值：1–500={fmt(fn)}，501–1000={fmt(w1n)}，1001–1500={fmt(w2n)}，1501–2000={fmt(w3n)}，4501–5000={fmt(ln)}；首末500提升 {diff(ln, fn)}。",
              f"- 原配置窗口均值：1–500={fmt(fo)}，501–1000={fmt(w1o)}，1001–1500={fmt(w2o)}，1501–2000={fmt(w3o)}，4501–5000={fmt(lo)}；首末500提升 {diff(lo, fo)}。",
              f"- 对比：新首500较原配置 {diff(fn, fo)}，新末500较原配置 {diff(ln, lo)}（{pct(ln, lo)}）；首末500提升幅度差 {diff(gn, go)}。",
              f"- **回答**：{speed}。这里“提升速度”按首末500均值提升幅度及分段窗口均值衡量；同时 Batch 与 LR 一起改变，不能单独归因。", ""]

    for qi, algo, fld in [(3, "ddqn", "reward_last500_change_vs_orig"), (3, "ddpg", "reward_last500_change_vs_orig")]:
        pass
    L += ["### Q3：Reward 收敛后的最终数值变化（原配置 vs 新配置）", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：最后500（4501–5000）平均奖励 新 {fmt(wmget(n,'4501-5000','avg_reward'))} vs 原 {fmt(wmget(o,'4501-5000','avg_reward'))}，差 {diff(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}（{pct(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}）；全5000均值 新 {fmt(wmget(n,'1-5000','avg_reward'))} vs 原 {fmt(wmget(o,'1-5000','avg_reward'))}；最后1000（4001–5000）新 {fmt(wmget(n,'4001-5000','avg_reward'))} vs 原 {fmt(wmget(o,'4001-5000','avg_reward'))}。")
    L.append("")

    L += ["### Q4：Reward 波动是否减小？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：最后500 reward std 新 {fmt(wmget(n,'4501-5000','reward_std'))} vs 原 {fmt(wmget(o,'4501-5000','reward_std'))}（差 {diff(wmget(n,'4501-5000','reward_std'), wmget(o,'4501-5000','reward_std'))}）；全5000 reward std 新 {fmt(wmget(n,'1-5000','reward_std'))} vs 原 {fmt(wmget(o,'1-5000','reward_std'))}；全5000 M100 std 新 {fmt(wmget(n,'1-5000','m100_std'))} vs 原 {fmt(wmget(o,'1-5000','m100_std'))}；M200 std 新 {fmt(wmget(n,'1-5000','m200_std'))} vs 原 {fmt(wmget(o,'1-5000','m200_std'))}；最后1000 M100 std 新 {fmt(wmget(n,'4001-5000','m100_std'))} vs 原 {fmt(wmget(o,'4001-5000','m100_std'))}。")
    L.append("- **回答**：以上同时列出去均值窗口波动（std）与整段对比；若新配置数值低于原配置则波动减小，反之增大；逐 Episode std 与平滑窗口 std 可能方向不一致，均如实保留。")
    L.append("")

    L += ["### Q5：去趋势后波动是否减小？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：全5000 M100 去趋势 std 新 {fmt(wmget(n,'1-5000','m100_detrended_std'))} vs 原 {fmt(wmget(o,'1-5000','m100_detrended_std'))}；M150 新 {fmt(wmget(n,'1-5000','m150_detrended_std'))} vs 原 {fmt(wmget(o,'1-5000','m150_detrended_std'))}；M200 新 {fmt(wmget(n,'1-5000','m200_detrended_std'))} vs 原 {fmt(wmget(o,'1-5000','m200_detrended_std'))}；尾部4001–5000 M100 去趋势 std 新 {fmt(wmget(n,'4001-5000','m100_detrended_std'))} vs 原 {fmt(wmget(o,'4001-5000','m100_detrended_std'))}。")
    L.append("- **回答**：去趋势指标通过对窗口内 M100/M150/M200 曲线做线性去趋势后取残差标准差；数值下降表示去趋势波动减小，数值上升表示增大（见上表，不强制单一结论）。")
    L.append("")

    L += ["### Q6：Reward 是否仍有清晰上升趋势？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        slope = wmget(n, "1-5000", "m100_slope"); slope_tail = wmget(n, "4001-5000", "m100_slope")
        first, last = wmget(n, "1-500", "avg_reward"), wmget(n, "4501-5000", "avg_reward")
        last1000 = wmget(n, "4001-5000", "avg_reward")
        up = (slope is not None and slope > 0)
        tail_up = (slope_tail is not None and slope_tail > 0)
        L.append(f"- **{algo.upper()}**：全5000 M100 线性拟合斜率 {fmt(slope,6)}（单位 reward/episode），4001–5000 M100 斜率 {fmt(slope_tail,6)}；1–500→4501–5000 均值由 {fmt(first)} 到 {fmt(last)}（{diff(last, first)}），4001–5000 均值 {fmt(last1000)}。整体趋势判定：{'正向/上升' if up else '非上升'}；尾部趋势：{'仍上升' if tail_up else '趋平或回落'}。")
    L.append("- **回答**：以全段和尾部的 M100 线性斜率与分段均值变化同时判断；若整体斜率为正且尾部斜率为正，则仍有清晰上升趋势；若尾部转平/转负，则提升趋缓或见顶（以数据为准）。")
    L.append("")

    L += ["### Q7：成功率（训练 SR）是上升还是下降？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：最后500 SR 新 {fmt(wmget(n,'4501-5000','sr_pct'),2)}% vs 原 {fmt(wmget(o,'4501-5000','sr_pct'),2)}%（{diff(wmget(n,'4501-5000','sr_pct'), wmget(o,'4501-5000','sr_pct'),2)} pp）；全5000 SR 新 {fmt(wmget(n,'1-5000','sr_pct'),2)}% vs 原 {fmt(wmget(o,'1-5000','sr_pct'),2)}%（{diff(wmget(n,'1-5000','sr_pct'), wmget(o,'1-5000','sr_pct'),2)} pp）；首个500 新 {fmt(wmget(n,'1-500','sr_pct'),2)}% vs 原 {fmt(wmget(o,'1-500','sr_pct'),2)}%。")
    L.append("- 注：此处为训练过程 SR（epsilon 随 schedule 在 4000 前逐步下降），不是确定性闭环测试 SR；本实验按范围未执行闭环/Dev-300。")
    L.append("")

    L += ["### Q8：成功任务平均单步时延是否改善？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：最后500成功单步时延 新 {fmt(wmget(n,'4501-5000','success_avg_single_step_latency_ms'),2)} ms vs 原 {fmt(wmget(o,'4501-5000','success_avg_single_step_latency_ms'),2)} ms（变化 {diff(wmget(n,'4501-5000','success_avg_single_step_latency_ms'), wmget(o,'4501-5000','success_avg_single_step_latency_ms'),2)} ms，{pct(wmget(n,'4501-5000','success_avg_single_step_latency_ms'), wmget(o,'4501-5000','success_avg_single_step_latency_ms'))}）；全5000 新 {fmt(wmget(n,'1-5000','success_avg_single_step_latency_ms'),2)} ms vs 原 {fmt(wmget(o,'1-5000','success_avg_single_step_latency_ms'),2)} ms；成功累计时延最后500 新 {fmt(wmget(n,'4501-5000','success_avg_cumulative_latency_ms'),2)} ms vs 原 {fmt(wmget(o,'4501-5000','success_avg_cumulative_latency_ms'),2)} ms。")
    L.append("- 注：时延仅对成功 Episode 求均值（失败不入分母、不补零）；新配置较原配置毫秒数下降表示改善。")
    L.append("")

    L += ["### Q9：是否存在为了时延牺牲成功率的现象？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        dr = (wmget(n,'4501-5000','avg_reward') - wmget(o,'4501-5000','avg_reward')) if wmget(n,'4501-5000','avg_reward') is not None and wmget(o,'4501-5000','avg_reward') is not None else None
        ds = (wmget(n,'4501-5000','sr_pct') - wmget(o,'4501-5000','sr_pct')) if wmget(n,'4501-5000','sr_pct') is not None and wmget(o,'4501-5000','sr_pct') is not None else None
        dl = (wmget(n,'4501-5000','success_avg_single_step_latency_ms') - wmget(o,'4501-5000','success_avg_single_step_latency_ms')) if wmget(n,'4501-5000','success_avg_single_step_latency_ms') is not None and wmget(o,'4501-5000','success_avg_single_step_latency_ms') is not None else None
        sig = "存在（SR下降而成功时延下降）" if (ds is not None and dl is not None and ds < -1e-9 and dl < -1e-9) else ("存在（SR上升但时延下降时仍需权衡）" if False else "不明显/方向不一致")
        if ds is not None and dl is not None:
            if ds < -1e-9 and dl < -1e-9: sig = "存在：SR下降且成功时延下降（奖励中时延权重0.9可能驱动以SR换时延）"
            elif ds > 1e-9 and dl < -1e-9: sig = "SR与时延同时改善，未见以SR换时延"
            elif ds < -1e-9 and dl >= 0: sig = "SR下降且时延未改善，无换到更好时延"
            elif ds >= 0 and dl >= 0: sig = "SR与时延均未改善"
        L.append(f"- **{algo.upper()}**：最后500 新-原：Reward {diff(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}，SR {diff(wmget(n,'4501-5000','sr_pct'), wmget(o,'4501-5000','sr_pct'),2)} pp，成功单步时延 {diff(wmget(n,'4501-5000','success_avg_single_step_latency_ms'), wmget(o,'4501-5000','success_avg_single_step_latency_ms'),2)} ms。判定：{sig}。")
    L.append("- 说明：奖励 `0.1*S+0.9*(1-L/400)` 对时延赋予0.9权重，因此需同时观察 SR 与时延，不能只看 Reward；以上为训练指标，需后续独立闭环验证。")
    L.append("")

    L += ["### Q10：动作集中度/策略坍缩是否出现？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        L.append(f"- **{algo.upper()}**：最后500 max_node_share 新 {fmt(wmget(n,'4501-5000','max_node_share'))} vs 原 {fmt(wmget(o,'4501-5000','max_node_share'))}；全5000 新 {fmt(wmget(n,'1-5000','max_node_share'))} vs 原 {fmt(wmget(o,'1-5000','max_node_share'))}；最后500 归一化熵 新 {fmt(wmget(n,'4501-5000','aggregate_normalized_entropy'))} vs 原 {fmt(wmget(o,'4501-5000','aggregate_normalized_entropy'))}；HHI 新 {fmt(wmget(n,'4501-5000','hhi'))} vs 原 {fmt(wmget(o,'4501-5000','hhi'))}；高集中任务占比 新 {fmt(wmget(n,'4501-5000','high_concentration_episode_ratio'))} vs 原 {fmt(wmget(o,'4501-5000','high_concentration_episode_ratio'))}；最常选节点 新 {wrow(n,'4501-5000').get('most_selected_mec_node','—')} / 原 {wrow(o,'4501-5000').get('most_selected_mec_node','—')}。")
    L.append("- 高集中判定规则（与基线评价一致）：max_node_share >= 0.8 或归一化熵 <= 0.3；若最后500达到该阈值或相较原配置显著升高，提示明显集中/策略坍缩风险。动作热图见 Fig5 与 `plots/source/fig5_source.csv`。")
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        ms = wmget(n, '4501-5000', 'max_node_share'); en = wmget(n, '4501-5000', 'aggregate_normalized_entropy')
        hc = wmget(n, '4501-5000', 'high_concentration_episode_ratio')
        conc = (ms is not None and ms >= 0.8) or (en is not None and en <= 0.3)
        L.append(f"   - {algo.upper()} 新配置最后500是否触发高集中阈值：**{conc}**（max_node_share={fmt(ms)}, normalized_entropy={fmt(en)}, high_concentration_episode_ratio={fmt(hc)}）。")
    L.append("")

    L += ["### Q11：DDQN 的 Q 值/TD 误差是否更稳定？", ""]
    for key, tag in [(keys["ddqn_old"], "原配置"), (keys["ddqn_new"], "新配置")]:
        d_last = {f: diagget(key, "4501-5000", f"{f}_mean") for f in ["q_value_mean", "q_value_std", "target_q", "td_error_mean_abs", "q_loss_value", "critic_grad_norm"]}
        sd_last = {f: diagget(key, "4501-5000", f"{f}_std") for f in ["q_value_mean", "td_error_mean_abs", "q_loss_value"]}
        L.append(f"- **DDQN {tag} 最后500（4501–5000）**：Q 均值 {fmt(d_last['q_value_mean'])}，Q std（窗口内每 episode Q 的 std 均值）{fmt(d_last['q_value_std'])}，Target Q {fmt(d_last['target_q'])}，|TD| 均值 {fmt(d_last['td_error_mean_abs'])}，Q loss 均值 {fmt(d_last['q_loss_value'])}，critic grad norm {fmt(d_last['critic_grad_norm'])}；跨 episode 的 Q 均值 std={fmt(sd_last['q_value_mean'])}、|TD| std={fmt(sd_last['td_error_mean_abs'])}、Q loss std={fmt(sd_last['q_loss_value'])}。")
    L.append(f"- 对比原/新最后500：|TD| 均值 {diff(diagget(keys['ddqn_new'],'4501-5000','td_error_mean_abs_mean'), diagget(keys['ddqn_old'],'4501-5000','td_error_mean_abs_mean'))}，Q loss 均值 {diff(diagget(keys['ddqn_new'],'4501-5000','q_loss_value_mean'), diagget(keys['ddqn_old'],'4501-5000','q_loss_value_mean'))}，Q 均值标准差 {diff(diagget(keys['ddqn_new'],'4501-5000','q_value_mean_std'), diagget(keys['ddqn_old'],'4501-5000','q_value_mean_std'))}；全5000 数值见 `data/training_diagnostics_windows.csv`。")
    L.append("- **回答**：以 |TD| 均值/标准差、Q loss 与 Q 值均值稳定性综合判断（数值更低通常更稳定；若 TD 误差未下降或伴随 Q 值漂移，则稳定性未改善/变差）；本实验所有窗口数值均保留，不掩盖不利窗口。历史原配置仅记录 q_value/target_q/td_error/critic_loss/gradient_norm 等标量（未记录 q_value_std 等扩展诊断），缺失字段以 — 表示；新配置记录完整 Q 统计。")
    L.append("")

    L += ["### Q12：DDPG 的 actor/critic 更新是否稳定？", ""]
    for key, tag in [(keys["ddpg_old"], "原配置"), (keys["ddpg_new"], "新配置")]:
        flds = ["critic_loss_value", "actor_loss_value", "td_error_mean_abs", "critic_grad_norm", "actor_grad_norm", "q_value_mean", "target_q", "actor_logits_std", "actor_max_prob", "actor_entropy"]
        s = ", ".join(f"{f}={fmt(diagget(key,'4501-5000',f+'_mean'))}" for f in flds)
        L.append(f"- **DDPG {tag} 最后500（4501–5000）**：{s}。")
    L.append(f"- 对比原/新最后500：critic loss {diff(diagget(keys['ddpg_new'],'4501-5000','critic_loss_value_mean'), diagget(keys['ddpg_old'],'4501-5000','critic_loss_value_mean'))}，actor loss {diff(diagget(keys['ddpg_new'],'4501-5000','actor_loss_value_mean'), diagget(keys['ddpg_old'],'4501-5000','actor_loss_value_mean'))}，|TD| {diff(diagget(keys['ddpg_new'],'4501-5000','td_error_mean_abs_mean'), diagget(keys['ddpg_old'],'4501-5000','td_error_mean_abs_mean'))}，critic grad {diff(diagget(keys['ddpg_new'],'4501-5000','critic_grad_norm_mean'), diagget(keys['ddpg_old'],'4501-5000','critic_grad_norm_mean'))}，actor grad {diff(diagget(keys['ddpg_new'],'4501-5000','actor_grad_norm_mean'), diagget(keys['ddpg_old'],'4501-5000','actor_grad_norm_mean'))}；actor 输出分布/梯度/损失跨 episode 标准差详见 `data/training_diagnostics_windows.csv`。")
    L.append("- **回答**：若 actor/critic loss、梯度范数与 |TD| 误差未出现异常放大或振荡且最后500趋于平稳，则更新更稳定；若 actor 输出熵显著下降、max_prob 接近1或梯度异常，则提示策略退化/坍缩风险。历史原配置部分梯度/诊断键名与新配置不同，缺失项以 — 表示（可用项已按实际值对比）。")
    L.append("")

    L += ["### Q13：新配置相对原配置的主要优点与缺点？", ""]
    for algo in bb.ALGO_ORDER:
        o, n = keys[f"{algo}_old"], keys[f"{algo}_new"]
        pros = []; cons = []
        rdiff = cmpget(algo, "reward_last500_change_vs_orig")
        sdiff = cmpget(algo, "sr_last500_pp_change_vs_orig")
        ldiff = cmpget(algo, "latency_last500_change_ms_vs_orig")
        std_diff = cmpget(algo, "reward_std_last500_diff_vs_orig")
        m100_diff = cmpget(algo, "m100_std_full_diff_vs_orig")
        conc_diff = cmpget(algo, "max_node_share_last500_diff_vs_orig")
        gain_diff = cmpget(algo, "reward_gain_diff_vs_orig")
        if rdiff is not None: (pros if rdiff > 0 else cons).append(f"最后500 Reward {diff(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}（{pct(wmget(n,'4501-5000','avg_reward'), wmget(o,'4501-5000','avg_reward'))}）")
        if sdiff is not None: (pros if sdiff > 0 else cons).append(f"最后500 SR {diff(wmget(n,'4501-5000','sr_pct'), wmget(o,'4501-5000','sr_pct'),2)} pp")
        if ldiff is not None: (pros if ldiff < 0 else cons).append(f"最后500成功单步时延 {diff(wmget(n,'4501-5000','success_avg_single_step_latency_ms'), wmget(o,'4501-5000','success_avg_single_step_latency_ms'),2)} ms")
        if std_diff is not None: (pros if std_diff < 0 else cons).append(f"最后500 reward std {diff(wmget(n,'4501-5000','reward_std'), wmget(o,'4501-5000','reward_std'))}")
        if m100_diff is not None: (pros if m100_diff < 0 else cons).append(f"全5000 M100 std {diff(wmget(n,'1-5000','m100_std'), wmget(o,'1-5000','m100_std'))}")
        if conc_diff is not None: (pros if conc_diff < 0 else cons).append(f"最后500 max_node_share {diff(wmget(n,'4501-5000','max_node_share'), wmget(o,'4501-5000','max_node_share'))}")
        if gain_diff is not None: (pros if gain_diff > 0 else cons).append(f"首末500提升幅度 {diff(impget(n,'reward_change_abs'), impget(o,'reward_change_abs'))}")
        L.append(f"- **{algo.upper()}**：")
        L.append(f"  - 相对优点：{'; '.join(pros) if pros else '无明显优势项（按上述指标）'}。")
        L.append(f"  - 相对缺点：{'; '.join(cons) if cons else '无明显劣势项（按上述指标）'}。")
    L.append("- 共同注意：同时改变 Batch 与 LR，无法拆分单因素贡献；且训练指标不等于闭环评价；未因结果调整任何超参数。")
    L.append("")

    L += ["### Q14：与原版 PPO/TD3/SAC 的 Reward 区分度如何？", ""]
    for algo in bb.ALGO_ORDER:
        n = keys[f"{algo}_new"]
        parts = []
        for hk in ("ppo", "td3", "sac"):
            h = keys[hk]
            parts.append(f"{labels[hk]} 最后500={fmt(wmget(h,'4501-5000','avg_reward'))} / 全5000={fmt(wmget(h,'1-5000','avg_reward'))}")
        L.append(f"- **{algo.upper()} 新配置**：最后500={fmt(wmget(n,'4501-5000','avg_reward'))} / 全5000={fmt(wmget(n,'1-5000','avg_reward'))}；历史参考（前5000）：" + "；".join(parts) + "。")
    L.append("- **回答**：以最后500及全5000训练 Reward 与历史 PPO/TD3/SAC 参考区间对比判断区分度；若新配置落入/超过原版 DRL 范围，则说明其训练 reward 可与原版 DRL 区分比较；但历史模型结构/超参/训练协议不同，且本实验没有闭环结果，不能把训练 Reward 差异直接等同于闭环优劣。历史序列均按真实记录截断前5000并保留，不重训、不硬编码。")
    L.append("")

    # Q15 dynamic verdict
    L += ["### Q15：是否值得继续训练到 6000 Episode？", ""]
    verdict15 = []
    for algo in bb.ALGO_ORDER:
        n = keys[f"{algo}_new"]
        tail_slope = wmget(n, "4001-5000", "m100_slope")
        tail_gain = (wmget(n, "4501-5000", "avg_reward") - wmget(n, "4001-4500", "avg_reward")) if wmget(n, "4501-5000", "avg_reward") is not None and wmget(n, "4001-4500", "avg_reward") is not None else None
        first_last = (wmget(n, "4501-5000", "avg_reward") - wmget(n, "1-500", "avg_reward")) if wmget(n, "4501-5000", "avg_reward") is not None and wmget(n, "1-500", "avg_reward") is not None else None
        L.append(f"- **{algo.upper()}**：4001–5000 M100 斜率 {fmt(tail_slope,6)}；最后500（4501–5000）较前500（4001–4500）Reward 变化 {diff(wmget(n,'4501-5000','avg_reward'), wmget(n,'4001-4500','avg_reward'))}；整体首末500变化 {diff(wmget(n,'4501-5000','avg_reward'), wmget(n,'1-500','avg_reward'))}；最后500 SR {fmt(wmget(n,'4501-5000','sr_pct'),2)}%，max_node_share {fmt(wmget(n,'4501-5000','max_node_share'))}。")
        still = (tail_slope is not None and tail_slope > 0) or (tail_gain is not None and tail_gain > 0)
        verdict15.append((algo, still))
    L.append("- **回答**：若尾部 M100 斜率/最后500较前500仍在上升，且 SR/时延/集中度未明显恶化，则**值得作为后续独立实验申请继续训练到6000以观察尾部趋势**；若尾部已趋平或回落，则当前证据下**不建议自动延长**。本次按范围仅训练5000，不自动延长。逐算法判断：" + "；".join(f"{a}={'尾部仍有上升迹象，可考虑独立验证6000' if s else '尾部趋平/回落，暂不建议自动延长'}" for a, s in verdict15) + "。")
    L.append("")

    L += ["### Q16：是否值得进行独立闭环测试？", ""]
    verdict16 = []
    for algo in bb.ALGO_ORDER:
        n = keys[f"{algo}_new"]
        ms = wmget(n, "4501-5000", "max_node_share"); en = wmget(n, "4501-5000", "aggregate_normalized_entropy")
        conc = (ms is not None and ms >= 0.8) or (en is not None and en <= 0.3)
        good = (wmget(n, "4501-5000", "avg_reward") is not None and wmget(n, "4501-5000", "sr_pct") is not None and not conc)
        verdict16.append((algo, good, conc))
        L.append(f"- **{algo.upper()}**：最后500训练 Reward={fmt(wmget(n,'4501-5000','avg_reward'))}，SR={fmt(wmget(n,'4501-5000','sr_pct'),2)}%，成功单步时延={fmt(wmget(n,'4501-5000','success_avg_single_step_latency_ms'),2)} ms，max_node_share={fmt(ms)}，正常熵={fmt(en)}，高集中触发={conc}。")
    L.append("- **回答**：闭环测试价值需综合训练 Reward/SR/时延与动作是否坍缩判断；若训练最后500达到有竞争力的奖励且 SR/时延未明显恶化、无高集中策略坍缩，则**值得在后续独立立项中做确定性闭环验证**；若存在明显高集中/坍缩或训练指标劣化，则应先排查原因、谨慎评估。**本实验按范围未执行 Dev-300/C1/Val-Seen/闭环测试，训练指标不能替代闭环结论。** 逐算法：" + "；".join(f"{a}={'建议后续独立闭环验证（须新立项，本次未执行）' if g else '暂不建议直接闭环，需先排查集中度/训练表现'}" for a, g, c in verdict16) + "。")
    L.append("")

    # ---------- figures ----------
    L += ["## 五、图 1–5 说明与文件", ""]
    fig_desc = {
        "fig1": "图1（2×3）：DDQN/DDPG 旧配置 B128+LR1e-4 与新配置 B64+LR5e-5 的 M100 Reward、SR、成功单步时延对比；含统一 Reward y 轴缩放版与 Reward y 0.5–1.0 特写版。",
        "fig2": "图2（2×3）：同上布局，全部为 M200。",
        "fig3": "图3（1×3）：四组（DDQN/DDPG × 旧/新）Reward M100/M150/M200 收敛对比；含统一 y 轴与 0.5–1.0 特写版。",
        "fig4": "图4（1×3）：七条 DRL 曲线（原三层 DDQN/DDPG/TD3/SAC、原版 K11-A PPO、新 DDQN/DDPG-B64-LR5e5），均截断前5000 Episode；M100/M150/M200 Reward；含 0.5–1.0 特写版。",
        "fig5": "图5（2×2）：DDQN 旧/新、DDPG 旧/新的 10 MEC 节点动作选择热图（5 个训练阶段，统一色标与分箱），用于检查训练前后动作集中度。",
    }
    figs = plot_manifest.get("figures", {})
    for base_prefix, desc in fig_desc.items():
        matches = [(k, v) for k, v in figs.items() if k.startswith(base_prefix) and not (base_prefix == "fig1" and k.startswith("fig10"))]
        L.append(f"- {desc}")
        for k, v in sorted(matches):
            L.append(f"  - `{k}`：PNG `{v.get('png')}`（{v.get('dpi')} dpi），PDF `{v.get('pdf')}`")
    L += ["- 全部图均为实线、统一颜色方案、无额外平滑/无虚线点线；源 CSV 位于 `plots/source/`；绘图脚本 `scripts/bb_plots.py`；清单 `plots/plot_manifest.json`。", ""]

    # ---------- files & provenance ----------
    L += ["## 六、数据、审计与代码文件清单", "",
          "- 训练分析 CSV：`data/training_window_metrics.csv`（7 系列×13窗口全指标）、`data/training_improvement_summary.csv`、`data/training_new_vs_original_summary.csv`、`data/training_reward_m100_m150_m200.csv`、`data/training_sr_latency_m100_m200.csv`、`data/training_action_concentration.csv`、`data/training_action_heatmap_bins.csv`、`data/training_diagnostics_windows.csv`、`data/analysis_summary.json`。",
          "- 训练导出：`ddqn/history.jsonl.gz`、`ddpg/history.jsonl.gz`、`ddqn/updates.csv.gz`、`ddpg/updates.csv.gz`、`ddqn/effective_config.json`、`ddpg/effective_config.json`、`ddqn/run_meta.json`、`ddpg/run_meta.json`、`ddqn/training_audit.json`、`ddpg/training_audit.json`、`checkpoint_manifest.csv`、`audit/training_export_summary.json`。",
          "- 审计：`CONFIG_CONSISTENCY_AUDIT.md`、`config_consistency_audit.csv`、`audit/config_consistency_audit.json`、`LR_BATCHSIZE_AUDIT.md`、`lr_batchsize_audit.csv`、`audit/LR_BATCHSIZE_PRECHECK.md`、`audit/smoke_test_results.json`、`audit/training_export_summary.json`。",
          "- 图表：`plots/fig1_...`、`plots/fig2_...`、`plots/fig3_...`、`plots/fig4_...`、`plots/fig5_...`（PNG+PDF及源 CSV）、`plots/plot_manifest.json`、`plots/source/fig{1..5}_source.csv`。",
          "- 报告与监控：`K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md`、`K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json`、`reports/STAGE1_LAUNCH_REPORT.md`、`reports/STAGE2_PROGRESS_REPORT.md`、`monitor/`、`logs/RECOVERY_LOG.md`。",
          "- 服务器 checkpoint（完整权重大文件不提交 Git）："]
    for t in bb.TASKS:
        L.append(f"  - {t['label']}：`{t['run_dir']}/last.pt`、`stage_500.pt`…`stage_5000.pt`、`checkpoints/milestone_*.pt`；运行日志 `{t['run_dir']}/history.jsonl`、`updates.jsonl`。")
    L += ["- 历史参考校验（只读，不修改）：原三层固定 LR 历史运行根 `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/`；原版 PPO/TD3/SAC 历史 `history.jsonl` 路径见 `configs/config.json` 的 `historical`；均截断前 5000 Episode 后参与对比，并经脚本重算验证连续性与数值。",
          "- 本实验未提交任何大模型 checkpoint/密钥；GitHub 仅选择性提交本实验目录下代码/配置/审计/报告/CSV/图/源数据；与 Baseline-Final 通过共享推送锁协调，不覆盖其他实验与历史记录。", ""]

    L += ["## 七、范围声明与最终说明", "",
          "- 本实验仅为超参数敏感性对照（Batch 128→64 与固定 LR 1e-4→5e-5 同时改变），两组新训练自 Episode 0 seed=42 独立训练 5000 Episode；未进行任何闭环/ Dev-300/C1/Val-Seen/Test 评估，未做新 TD3/SAC/PPO，未做其他超参数搜索，未使用历史权重/优化器/Replay，未修改奖励/状态/动作/专家/预测器/任务顺序/RNG。",
          "- 不因本实验奖励/SR/时延好坏自动调参；所有窗口（包含变差或不利项）与原始数据完整保留；不自动替换 `K11-A-Baseline-Final` 或任何正式基线配置。",
          "- 结论仅适用于本实验设定与训练指标；后续如需正式采用新配置或判定闭环收益，应另行立项开展完整独立闭环评测与更严格对照。", ""]
    text = "\n".join(L)
    bb.write_text_atomic(bb.ROOT / "K11A_DDQN_DDPG_B64_LR5E5_FINAL_REPORT.md", text)
    print(json.dumps({"report_bytes": len(text.encode("utf-8")), "sections": len(L)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
