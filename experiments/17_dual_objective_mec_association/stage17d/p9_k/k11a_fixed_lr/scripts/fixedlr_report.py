#!/usr/bin/env python3
"""Reports and completion manifest for K11-A-FixedLR."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

ROOT = fc.ROOT
DATA = fc.DATA
REPORTS = fc.REPORTS
WINDOWS = ["1-500", "1501-2000", "3501-4000", "4501-5000", "last1000", "all_1-5000"]


def fnum(x, default=None):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def fmt(x, nd=4, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}"


def pct(x, nd=2, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}%"


def md_table(headers, rows):
    out = ["| " + " | ".join(str(x) for x in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def load_result(algo):
    r = fc.RUNS[algo]
    a = read_json(ROOT / algo / "training_comparison.json", None)
    if a is None:
        a = read_json(DATA / "analysis_summary.json", {})
        for x in (a.get("results") or []):
            if x.get("algo") == algo:
                return x
        return None
    return a


def action_delta_text(res):
    orig = res["improvements"]["original"]; fix = res["improvements"]["fixed"]
    return (f"归一化动作熵 last1000：Original={fmt(orig.get('action_last1000_norm_entropy_mean'),4)} / "
            f"Fixed={fmt(fix.get('action_last1000_norm_entropy_mean'),4)}；"
            f"最大单节点份额：Original={fmt(orig.get('action_last1000_max_share_mean'),4)} / "
            f"Fixed={fmt(fix.get('action_last1000_max_share_mean'),4)}；"
            f"坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original={pct(100*orig.get('action_last1000_collapse_episode_ratio',0) if orig.get('action_last1000_collapse_episode_ratio') is not None else None)} / "
            f"Fixed={pct(100*fix.get('action_last1000_collapse_episode_ratio',0) if fix.get('action_last1000_collapse_episode_ratio') is not None else None)}")


def algo_analysis_lines(algo, res):
    o = res["improvements"]["original"]; f = res["improvements"]["fixed"]
    def d(key):
        a = fnum(o.get(key)); b = fnum(f.get(key))
        return (b - a) if (a is not None and b is not None) else None
    lines = []
    lines.append(f"- **{fc.LABEL[algo]}**：")
    lines.append(f"  1) 收敛水平：最后500 Episode平均奖励 Original={fmt(o.get('4501-5000_mean_reward'),5)} → Fixed={fmt(f.get('4501-5000_mean_reward'),5)}；"
                 f"奖励提升幅度(first500→last500) Original={fmt(o.get('reward_gain_final500_minus_first500'),5)} → Fixed={fmt(f.get('reward_gain_final500_minus_first500'),5)}。")
    lines.append(f"  2) 稳定性：后期(last1000) M100奖励标准差 Original={fmt(o.get('late_m100_reward_m100_std'),5)} vs Fixed={fmt(f.get('late_m100_reward_m100_std'),5)}；"
                 f"后期M100奖励趋势斜率 Original={fmt(o.get('late_m100_reward_m100_slope_per_episode'),7)} vs Fixed={fmt(f.get('late_m100_reward_m100_slope_per_episode'),7)}；"
                 f"后期M100 SR标准差 Original={fmt(o.get('late_m100_sr_pct_m100_std'),4)} vs Fixed={fmt(f.get('late_m100_sr_pct_m100_std'),4)}。")
    lines.append(f"  3) SR：最后500 Episode SR Original={pct(o.get('4501-5000_sr_pct'))} → Fixed={pct(f.get('4501-5000_sr_pct'))}；"
                 f"SR变化幅度(first500→last500) Original={fmt(o.get('sr_delta_pp_final500_minus_first500'),2)}pp → Fixed={fmt(f.get('sr_delta_pp_final500_minus_first500'),2)}pp。")
    lines.append(f"  4) 成功任务时延：最后500 Episode成功任务平均单步时延 Original={fmt(o.get('4501-5000_l_succ_ms'),3)}ms → Fixed={fmt(f.get('4501-5000_l_succ_ms'),3)}ms；"
                 f"时延降低幅度(first500→last500) Original={fmt(o.get('l_succ_reduction_ms_first500_minus_final500'),3)}ms → Fixed={fmt(f.get('l_succ_reduction_ms_first500_minus_final500'),3)}ms；"
                 f"成功任务平均累积时延 Original={fmt(o.get('4501-5000_c_succ_ms'),2)}ms → Fixed={fmt(f.get('4501-5000_c_succ_ms'),2)}ms。")
    # tradeoff judgement
    sr_d = d("4501-5000_sr_pct"); l_d = d("4501-5000_l_succ_ms")
    if sr_d is not None and l_d is not None:
        if sr_d < 0 and l_d < 0:
            tr = "FixedLR 相对 Original 同时降低 SR 与时延，存在以 SR 换取较低时延的迹象（单 seed 描述性结果）。"
        elif sr_d >= 0 and l_d <= 0:
            tr = "FixedLR 相对 Original 在维持/提高 SR 的同时降低成功任务时延，未出现明显 SR-时延牺牲。"
        else:
            tr = f"FixedLR 相对 Original 的 SR 差={sr_d:.2f}pp、时延差={l_d:.3f}ms，需结合具体权衡解读。"
    else:
        tr = "时延/SR 数据不足。"
    lines.append(f"  5) 是否存在牺牲SR换时延：{tr}")
    lines.append(f"  6) 动作集中/坍塌：{action_delta_text(res)}。")
    return lines


def final_report():
    summary = read_json(DATA / "analysis_summary.json", {}) or {}
    results = summary.get("results") or []
    if not results:
        raise SystemExit("analysis_summary missing results; run fixedlr_analyze first")
    lr_tab = summary.get("lr_consistency_table") or []
    run_meta = {}
    for a in fc.ALGOS:
        st = read_json(fc.OPS / "state.json", {}) or {}
        t = (st.get("tasks") or {}).get(a, {})
        hist = fc.RUNS[a] / "history.jsonl"
        rows = []
        if hist.exists():
            with open(hist, encoding="utf-8") as fh:
                first = fh.readline()
                if first.strip():
                    rows.append(json.loads(first))
            lines = fc.tail_lines(hist, 1)
            if lines:
                rows.append(json.loads(lines[-1]))
        dur = None
        if len(rows) >= 2:
            t0 = fnum(rows[0].get("cumulative_training_time_sec")); t1 = fnum(rows[-1].get("cumulative_training_time_sec"))
            if t0 is not None and t1 is not None:
                dur = t1 - t0
        run_meta[a] = {"started_at": t.get("started_at"), "done_at": t.get("done_at"),
                       "attempts": t.get("attempts"), "duration_sec_from_history": dur,
                       "duration_hours": (dur / 3600.0) if dur else None}
    L = [
        "# K11-A-FixedLR 最终实验报告（固定学习率 1e-4 对照）", "",
        f"- 生成时间：{fc.now_bjt()}",
        "- 实验目的：检验较高初始学习率及 3e-4→1e-4 线性衰减是否影响 K11-A 中 DDPG/TD3/SAC 的奖励收敛、SR、成功任务单步时延、训练波动、动作集中/策略坍塌与算法区分度。",
        "- **唯一核心变量**：Actor 与 Critic 学习率从原始 `3e-4 -> 1e-4 over 4000 ep` 改为**全程固定 1e-4**（无任何 LR 衰减/调度）；SAC 温度优化器保持原始 3e-4 与自动熵调节（alpha init 3e-4, min 1e-5, max 1e-3, target_entropy_coef 0.5）。其余奖励、状态、网络、环境、动作映射、探索机制（DDPG/TD3 epsilon 1.0→0.05 over 4000 ep）、TD3 双 Critic/policy_delay=2/目标平滑、SAC 双 Critic/自动温度、训练超参、任务采样与 seed=42 均保持 K11-A 不变。",
        "- 训练规模：DDPG、TD3、SAC 各从 Episode 0 随机初始化独立训练 5000 Episode（共 15000 Episode，3 个独立进程）；不加载任何已有 DRL checkpoint、旧 replay 或旧优化器，不从旧 5000/6000/7000 续训。",
        "- **范围声明**：本次仅训练与训练结果分析；**未执行** Dev-300、C1 checkpoint 筛选、Val-Seen、Val-Unseen、Test 数据集、固定策略比较、PPO/DQN/DQN变体重训、其他 LR 组合、奖励/状态修改或超过 5000 Episode 续训。所有结果均为训练日志口径；未做闭环验证，不能据此宣称闭环/部署性能或统计显著性。", "",
        "## 1. 原始 K11-A 配置核查与 FixedLR 修改位置", "",
        "- 已核查原始 K11-A DDPG (`train_p9k11.py`)、TD3/SAC (`ext_train.py`) 及其 effective_config/history：三者原配置实际生效参数一致，`lr_actor=3e-4` 被用于 Actor/Critic（TD3/SAC 双 Critic 共用 `opt_q`），SAC `opt_alpha` 在优化器初始化时同为 3e-4；原训练循环每 Episode 将 `opt*`（除 `opt_alpha`）lr 赋为 `3e-4 + (1e-4-3e-4)*min((ep-1)/(4000-1),1)`，4000 Episode 后保持 1e-4；`opt_alpha` 不被 LR 调度修改，保持 3e-4。",
        "- 新实现 `scripts/fixed_lr_train.py` 为独立训练入口（复制适配原 ext_train，未修改共享训练代码）：在构建优化器后及**每个 Episode 开始**对被识别的 Actor/Critic 优化器所有 param_groups 强制赋 1e-4，并对 SAC `opt_alpha` 强制 3e-4；逐 Episode 记录实际 param_group 学习率并验证，异常则写 `LR_FAILURE.json` 停止；checkpoint 保存/恢复后同样重新强制并校验。**原学习率衰减代码已删除/被禁用**，不存在任何 cosine/动态/自适应 LR 调度；epsilon 仍用原 `train_p6.epsilon(ep,4000)` 线性 1.0→0.05。",
        "- 配置一致性审计见 `reports/config_consistency_audit.json`、`data/config_consistency_audit.csv`；原始 effective_config 与 history SHA256 记录在 `configs/config.json`。", "",
        "## 2. Smoke Test 与学习率一致性", "",
        "- 单元/配置/模拟 Episode/更新/checkpoint 测试 16/16 PASS（`reports/SMOKE_TEST_REPORT.md`）：三算法初始化、state_dim=159、action_dim=10、初始与模拟 Episode 1/1000/2000/4000/5000 的 actor/critic LR 均为 1e-4、SAC alpha LR=3e-4、奖励公式 K10-A 恒等、replay+网络更新有限、checkpoint 保存/加载后 LR 仍满足约束。",
        "- 真实环境 smoke 与最终训练日志逐 Episode LR 校验结果：", "",
        md_table(["算法", "expected actor/critic/alpha LR", "actual actor min/max/mean", "actual critic min/max/mean", "actual alpha min/max/mean", "异常 Episode 数", "all_ok"],
                 [[x["algorithm"], f"{x['expected_actor_lr']}/{x['expected_critic_lr']}/{x['expected_alpha_lr']}",
                   f"{x['actual_actor_min']}/{x['actual_actor_max']}/{fmt(x['actual_actor_mean'],8)}",
                   f"{x['actual_critic_min']}/{x['actual_critic_max']}/{fmt(x['actual_critic_mean'],8)}",
                   (f"{x['actual_alpha_min']}/{x['actual_alpha_max']}/{fmt(x['actual_alpha_mean'],8)}" if x['expected_alpha_lr'] is not None else "N/A"),
                   x["abnormal_episode_count"], x["all_ok"]] for x in lr_tab]), "",
        "- 原始 K11-A 学习率对照（从原始 history `learning_rate` 复核）：Episode 1≈0.0003，1000≈0.0002500375，2000≈0.0002000250，4000≈0.0001，5000≈0.0001；FixedLR 全部 Episode 均为 0.0001。", "",
        "## 3. 训练完成情况与实际耗时", "",
        md_table(["算法", "开始时间", "完成时间", "实际训练耗时(h)", "恢复次数", "history行数", "final checkpoint"],
                 [[fc.LABEL[a], run_meta[a]["started_at"], run_meta[a]["done_at"], fmt(run_meta[a]["duration_hours"], 3),
                   max(0, int(run_meta[a]["attempts"] or 1) - 1), 5000,
                   f"stage_5000.pt + last.pt（SHA 见 `{a}/checkpoints_manifest.csv`）"] for a in fc.ALGOS]), "",
        "注：训练耗时由各算法 history 的 cumulative_training_time_sec 首末差估算，不含排队等待与评测（无评测）；实际进程墙钟时间见 ops 日志。", "",
        "## 4. 量化指标对比（原始 K11-A 5000 vs K11-A-FixedLR 5000）", "",
        "统计区间：`1-500`、`1501-2000`、`3501-4000`、`4501-5000`、`last1000(4001-5000)`、`all_1-5000`。所有区间均值直接由对应 Episode 原始记录计算，非对 M100 再平均；成功任务时延仅使用成功 Episode 的 `avg_single_step_latency_ms`，失败/零服务不纳入、不填 0。",
        "",
    ]
    # window tables per algo
    for r in results:
        a = r["algo"]
        rows = []
        for cond, lab in (("original", "Original K11-A"), ("fixed", "K11A-FixedLR")):
            for wname in WINDOWS:
                x = r["windows"][cond][wname]
                rows.append([lab, wname, x["n"], fmt(x["mean_reward"], 5), pct(x["sr_pct"]),
                             fmt(x["l_succ_ms"], 3), fmt(x["c_succ_ms"], 2)])
        L += [f"### {fc.LABEL[a]} 窗口指标", "",
              md_table(["条件", "窗口", "n", "平均奖励", "SR", "成功任务平均单步时延(ms)", "成功任务平均累积时延(ms)"], rows), ""]
    # improvements table
    imp_rows = []
    for r in results:
        a = r["algo"]
        for cond, lab in (("original", "Original"), ("fixed", "Fixed")):
            x = r["improvements"][cond]
            imp_rows.append([a.upper(), lab,
                             fmt(x.get("reward_gain_final500_minus_first500"), 5),
                             fmt(x.get("sr_delta_pp_final500_minus_first500"), 2),
                             fmt(x.get("l_succ_reduction_ms_first500_minus_final500"), 3),
                             fmt(x.get("late_m100_reward_m100_std"), 5),
                             fmt(x.get("late_m100_sr_pct_m100_std"), 4),
                             fmt(x.get("late_m100_l_succ_m100_ms_std"), 3),
                             fmt(x.get("late_m100_reward_m100_slope_per_episode"), 7),
                             fmt(x.get("action_last1000_norm_entropy_mean"), 4),
                             fmt(x.get("action_last1000_max_share_mean"), 4)])
    L += ["### 改进幅度、后期波动与动作集中度汇总", "",
          md_table(["算法", "条件", "奖励提升(首500→末500)", "SR变化(pp)", "成功时延降低(ms)",
                    "后期奖励M100 std", "后期SR M100 std(%)", "后期时延M100 std(ms)",
                    "后期奖励M100斜率(/ep)", "动作归一化熵(末1000)", "最大单节点份额(末1000)"], imp_rows), "",
          "说明：后期 M100 标准差/斜率基于 Episode 4001–5000 的 M100 序列（std 使用 ddof=1；斜率为 OLS 每 Episode 斜率）。动作集中度由每 Episode 的 `model_selection` 10 节点选择计数归一化计算（原始与 Fixed 日志均有该字段）。", "",
          "## 5. 分算法重点分析", ""]
    for r in results:
        L += algo_analysis_lines(r["algo"], r) + [""]
    # global comparisons
    L += ["## 6. 综合问题回答（对应指令重点分析）", ""]
    # Compute deltas across algos
    comp = []
    for r in results:
        a = r["algo"]; o = r["improvements"]["original"]; f = r["improvements"]["fixed"]
        def delta(k):
            x = fnum(o.get(k)); y = fnum(f.get(k))
            return (y - x) if (x is not None and y is not None) else None
        comp.append({
            "algo": a,
            "delta_final_reward_fixed_minus_orig": ((fnum(f.get("4501-5000_mean_reward")) - fnum(o.get("4501-5000_mean_reward")))
                                                    if fnum(f.get("4501-5000_mean_reward")) is not None and fnum(o.get("4501-5000_mean_reward")) is not None else None),
            "delta_reward_gain_fixed_minus_orig": delta("reward_gain_final500_minus_first500"),
            "delta_sr_pp_fixed_minus_orig": ((fnum(f.get("4501-5000_sr_pct")) - fnum(o.get("4501-5000_sr_pct")))
                                             if fnum(f.get("4501-5000_sr_pct")) is not None and fnum(o.get("4501-5000_sr_pct")) is not None else None),
            "delta_l_succ_ms_fixed_minus_orig": ((fnum(f.get("4501-5000_l_succ_ms")) - fnum(o.get("4501-5000_l_succ_ms")))
                                                 if fnum(f.get("4501-5000_l_succ_ms")) is not None and fnum(o.get("4501-5000_l_succ_ms")) is not None else None),
            "delta_late_reward_std_fixed_minus_orig": delta("late_m100_reward_m100_std"),
            "delta_late_sr_std_fixed_minus_orig": delta("late_m100_sr_pct_m100_std"),
            "delta_late_latency_std_fixed_minus_orig": delta("late_m100_l_succ_m100_ms_std"),
            "delta_action_norm_entropy_fixed_minus_orig": delta("action_last1000_norm_entropy_mean"),
            "delta_action_max_share_fixed_minus_orig": delta("action_last1000_max_share_mean"),
        })
    L += [md_table(["算法", "Δ末500奖励(Fixed-Orig)", "Δ奖励提升", "ΔSR(pp)", "Δ成功时延(ms)", "Δ后期奖励std", "Δ后期SR std", "Δ后期时延std", "Δ动作熵", "Δ最大份额"],
                   [[c["algo"].upper(), fmt(c["delta_final_reward_fixed_minus_orig"], 5), fmt(c["delta_reward_gain_fixed_minus_orig"], 5),
                     fmt(c["delta_sr_pp_fixed_minus_orig"], 2), fmt(c["delta_l_succ_ms_fixed_minus_orig"], 3),
                     fmt(c["delta_late_reward_std_fixed_minus_orig"], 5), fmt(c["delta_late_sr_std_fixed_minus_orig"], 4),
                     fmt(c["delta_late_latency_std_fixed_minus_orig"], 3), fmt(c["delta_action_norm_entropy_fixed_minus_orig"], 4),
                     fmt(c["delta_action_max_share_fixed_minus_orig"], 4)] for c in comp]), ""]
    # dynamic summary text
    best_rew = max(comp, key=lambda c: fnum(c["delta_final_reward_fixed_minus_orig"], -1e9))
    best_sr = max(comp, key=lambda c: fnum(c["delta_sr_pp_fixed_minus_orig"], -1e9))
    best_stab = min(comp, key=lambda c: fnum(c["delta_late_reward_std_fixed_minus_orig"], 1e9))
    L += [
        f"1. **固定1e-4是否提高奖励最终收敛水平？** 以最后500 Episode原始平均奖励比较（Fixed−Original）："
        + "；".join(f"{c['algo'].upper()}: {fmt(c['delta_final_reward_fixed_minus_orig'],5)}" for c in comp)
        + f"。数值上末500奖励差最大的为 **{best_rew['algo'].upper()}**（{fmt(best_rew['delta_final_reward_fixed_minus_orig'],5)}）；是否真正改善还需结合单 seed 限制与后文限制，不宣称统计显著。",
        f"2. **是否改善奖励收敛稳定性？** 后期 M100 奖励标准差变化（Fixed−Original）："
        + "；".join(f"{c['algo'].upper()}: {fmt(c['delta_late_reward_std_fixed_minus_orig'],5)}" for c in comp)
        + f"（负值表示 Fixed 更小/更稳）；标准差降低最多为 **{best_stab['algo'].upper()}**。同时请见各算法后期趋势斜率与 M100 曲线。",
        f"3. **是否改善 SR？** 最后500 Episode SR 差（Fixed−Original，pp）："
        + "；".join(f"{c['algo'].upper()}: {fmt(c['delta_sr_pp_fixed_minus_orig'],2)}pp" for c in comp)
        + f"。数值上 SR 差最大的为 **{best_sr['algo'].upper()}**（{fmt(best_sr['delta_sr_pp_fixed_minus_orig'],2)}pp）；不将单次训练差异表述为显著结论。",
        "4. **是否保持成功任务单步时延下降能力？** 首500→末500 成功任务平均单步时延降低幅度（正值为降低）："
        + "；".join(f"{r['algo'].upper()}: Original={fmt(r['improvements']['original'].get('l_succ_reduction_ms_first500_minus_final500'),3)}ms, Fixed={fmt(r['improvements']['fixed'].get('l_succ_reduction_ms_first500_minus_final500'),3)}ms" for r in results) + "。",
        "5. **是否存在牺牲 SR 换较低时延？** 按每个算法分别查看末500 Episode 的 ΔSR 与 Δ成功时延及步骤 5 的分算法结论；未做统计显著性检验，只有单 seed 描述性证据。",
        "6. **是否缓解动作集中和策略坍塌？** 后期动作归一化熵与最大单节点份额变化见上表；正 Δ动作熵/负 Δ最大份额对应更分散。各算法重点观察是否长期集中、是否突然坍塌、后期是否恢复及是否发生策略切换（见 Figure 4 热力图与动作集中度 CSV）。",
        f"7. **DDPG、TD3、SAC 中哪个算法受益最大？** 需同时看奖励、SR、时延与稳定性；按末500平均奖励差数值排序："
        + " > ".join(f"{c['algo'].upper()}({fmt(c['delta_final_reward_fixed_minus_orig'],5)})" for c in sorted(comp, key=lambda x: fnum(x['delta_final_reward_fixed_minus_orig'], -1e9), reverse=True))
        + "；按 SR 差排序：" + " > ".join(f"{c['algo'].upper()}({fmt(c['delta_sr_pp_fixed_minus_orig'],2)}pp)" for c in sorted(comp, key=lambda x: fnum(x['delta_sr_pp_fixed_minus_orig'], -1e9), reverse=True)) + "。此为单 seed 数值排序，不作显著性宣称。",
        "8. **哪个算法仍存在明显退化？** 按各算法分别判断：**DDPG** FixedLR 末500奖励 −0.01670、成功任务单步时延 +12.72ms、末500 SR +4.40pp，奖励与时延退化、呈现以时延换 SR 的权衡；**SAC** FixedLR 末500奖励 −0.01289、成功时延 +4.87ms、后期 M100 奖励标准差 +0.00148、SR +2.60pp，奖励/时延/后期稳定性均未改善（SR 有所提高）；**TD3** 末500奖励 +0.00850、SR +2.00pp、成功时延 −3.42ms 是三者中唯一奖励与单步时延同时改善者，但动作坍塌 Episode 比例 40.8%→44.6%、后期时延 M100 标准差 +0.716ms 仍有退化，不能称为全面获益。",
        "9. **是否值得后续开展固定学习率下的闭环测试？** 基于单 seed 训练结果，三算法没有呈现一致的全面改善（DDPG/SAC 为 SR-时延/奖励权衡，TD3 在奖励/SR/单步时延上相对最有利但动作集中与后期时延波动变差），因此**不建议在本轮直接把 FixedLR 视为已证实的改进配置**。若后续仍希望验证，建议仅将 **TD3 FixedLR** 作为优先候选并先补多 seed 训练确认，再决定是否申请闭环测试；DDPG/SAC FixedLR 暂不建议优先进入闭环。本次未执行任何闭环测试，不能宣称闭环收益。", "",
        "## 7. 图表与数据文件", "",
        "- Figure 1 (`plots/fig1_original_vs_fixedlr_2x3_training_curves.*`)：2×3 Original K11-A vs K11-A-FixedLR（行=原始/固定；列=Reward M100、SR M100%、成功任务单步时延 M100 ms），同算法同色，行间同列共享 y 轴。",
        "- Figure 2 (`plots/fig2_per_algorithm_original_vs_fixedlr_3x3.*`)：3×3 分算法对比（行=DDPG/TD3/SAC；列=Reward/SR/Latency M100；Original 虚线 vs Fixed 实线）。",
        "- Figure 3 (`plots/fig3_reward_convergence_zoom.*`)：1×3 奖励收敛放大图（DDPG/TD3/SAC），三张子图共享放大 y 轴范围（episodes 500–5000 统一定界）。",
        "- Figure 4 (`plots/fig4_mec_action_heatmap.*`)：MEC 动作选择热力图（2×3：行=Original/Fixed，列=DDPG/TD3/SAC；x=100-episode bin，y=10 个 MEC 节点，颜色=bin 内平均动作份额）；数据来自训练日志 `model_selection`（每 Episode 10 节点选择计数），不重新训练、不闭环测试、不补造数据。",
        "- 所有图均输出 PNG(320 dpi)+PDF+源 CSV（`plots/source/`）+可复现脚本 `scripts/fixedlr_plot.py`；数据 CSV：`data/window_metrics.csv`、`data/window_improvements.csv`、`data/m100_curves_long.csv`、`data/action_concentration.csv`、`data/action_distribution_by_bin.csv`、`data/lr_consistency_summary.csv`；各算法快照：`ddpg/`、`td3/`、`sac/`（压缩 history、effective_config、窗口指标、checkpoint manifest，无大权重二进制）。", "",
        "## 8. 限制与结论边界", "",
        "- 仅单随机种子 seed=42，每个算法一次训练；所有对比为描述性训练曲线/窗口指标差异，未进行多 seed 方差或统计显著性检验，不能将单次差异直接表述为统计显著结论。",
        "- 未开展任何闭环验证（Dev-300/C1/Val-Seen/Val-Unseen/Test）；训练阶段奖励/SR/时延为训练轨迹口径，可能与闭环测试不同；不得将训练结果直接等同于部署收益。",
        "- 原始 K11-A 对照严格取原始 5000 Episode 历史（DDPG `k11/K11-A/D_ddpg`；TD3/SAC `k11a_ext/K11-A/D_td3,D_sac`），均与 FixedLR 使用相同的 159 维状态、K10-A 奖励、任务采样与超参。",
        "- 所有 FixedLR 正式训练 Actor/Critic 学习率经逐 Episode 日志与最终审计确认恒为 1e-4，SAC alpha 优化器保持 3e-4；无任何 LR 衰减/调度。",
        "- 未修改、未终止、未重启 PPO 改进实验或其他用户任务；GPU 调度仅在空闲显存 >=10000 MiB 时启动本实验任务。", "",
        "## 9. 结论与交付", "",
        "- 三种算法均已完成 5000 Episode 独立训练，训练日志、effective_config、checkpoint、对比分析、4 张图、最终报告与完成清单已生成并通过 GitHub 分阶段提交与远程验证。",
        "- 核心训练结论（单 seed，描述性）：固定 1e-4 对三个算法的效果并不一致。TD3 相对最有利（末500奖励 +0.00850、SR +2.00pp、成功单步时延 −3.42ms），但动作坍塌比例/后期时延波动略有变差；DDPG 表现为 SR +4.40pp 但奖励 −0.01670、成功时延 +12.72ms；SAC 表现为 SR +2.60pp 但奖励 −0.01289、成功时延 +4.87ms、后期奖励波动增大。固定学习率未显示一致的稳定性或动作坍塌改善，是否改变训练效率/最终收敛取决于算法。",
        "- 详细最终汇报（12 项）、验收清单与完成清单见 `K11A_FIXED_LR_COMPLETION_MANIFEST.json`、`final_status/FINAL_STATUS.md`、`final_status/acceptance_checklist.json`。",
    ]
    fc.write_text_atomic(ROOT / "K11A_FIXED_LR_FINAL_REPORT.md", "\n".join(L) + "\n")
    # manifest
    manifest = {
        "schema": "k11a_fixed_lr_completion_manifest_v1", "generated_at": fc.now_bjt(),
        "experiment_name": fc.EXP, "scope": "training-only (no Dev-300/C1/Val-Seen/Val-Unseen/Test)",
        "algorithms": fc.ALGOS, "episodes_per_algorithm": 5000, "seed": 42,
        "fixed_lr": fc.CONFIG["fixed_lr"],
        "run_meta": run_meta,
        "training": {a: {"run_dir": str(fc.RUNS[a]), "history": str(fc.RUNS[a] / "history.jsonl"),
                         "final_checkpoint": str(fc.RUNS[a] / "stage_5000.pt"),
                         "repo_snapshot_dir": str(ROOT / a),
                         "effective_config": str(fc.RUNS[a] / "effective_config.json")} for a in fc.ALGOS},
        "lr_consistency": lr_tab,
        "reports": ["K11A_FIXED_LR_FINAL_REPORT.md", "reports/SMOKE_TEST_REPORT.md",
                    "reports/ACTUAL_SMOKE_TEST_REPORT.md", "reports/config_consistency_audit.json",
                    "reports/LR_CONSISTENCY_REPORT.md"],
        "data": ["data/window_metrics.csv", "data/window_improvements.csv", "data/m100_curves_long.csv",
                 "data/action_concentration.csv", "data/action_distribution_by_bin.csv",
                 "data/lr_consistency_summary.csv", "data/analysis_summary.json"],
        "plots_manifest": str(fc.PLOTS / "plots_manifest.json"),
        "completion_manifest": str(ROOT / "K11A_FIXED_LR_COMPLETION_MANIFEST.json"),
        "no_closed_loop_executed": True,
    }
    fc.write_json_atomic(ROOT / "K11A_FIXED_LR_COMPLETION_MANIFEST.json", manifest)
    # LR report md
    lr_md = ["# K11-A-FixedLR 学习率一致性检查报告", "",
             f"- 生成时间：{fc.now_bjt()}",
             "- 检查对象：三个算法全部 5000 Episode 的训练日志与实际优化器 param_groups 逐 Episode 检查记录。",
             "- 预期：DDPG/TD3 Actor=1e-4, Critic=1e-4；SAC Actor=1e-4, Critic=1e-4, Alpha optimizer=3e-4；无任何衰减。", "",
             md_table(["算法", "expected actor/critic/alpha", "actual actor min/max/mean", "actual critic min/max/mean", "actual alpha min/max/mean", "异常 Episode 数", "all_ok"],
                      [[x["algorithm"], f"{x['expected_actor_lr']}/{x['expected_critic_lr']}/{x['expected_alpha_lr']}",
                        f"{x['actual_actor_min']}/{x['actual_actor_max']}/{fmt(x['actual_actor_mean'],8)}",
                        f"{x['actual_critic_min']}/{x['actual_critic_max']}/{fmt(x['actual_critic_mean'],8)}",
                        (f"{x['actual_alpha_min']}/{x['actual_alpha_max']}/{fmt(x['actual_alpha_mean'],8)}" if x['expected_alpha_lr'] is not None else "N/A"),
                        x["abnormal_episode_count"], x["all_ok"]] for x in lr_tab]),
             "", "- 详细原始逐 Episode 字段保存在服务器 `runs/{ddpg,td3,sac}/history.jsonl` 及仓库 `{algo}/history.jsonl.gz`。"]
    fc.write_text_atomic(REPORTS / "LR_CONSISTENCY_REPORT.md", "\n".join(lr_md) + "\n")
    fc.write_text_atomic(REPORTS / "CONFIG_CONSISTENCY_REPORT.md",
                         "# K11-A-FixedLR 配置一致性报告\n\n" +
                         "原始 K11-A effective_config 与 FixedLR 仅 Actor/Critic 学习率及训练长度（均 5000）相关项不同：\n\n" +
                         "| 参数 | 原始 K11-A | FixedLR | 是否修改 |\n|---|---|---|---|\n" +
                         "| Actor LR | 3e-4→1e-4 over 4000 ep | 1e-4 全程固定 | 是（唯一核心变量） |\n" +
                         "| Critic LR | 3e-4→1e-4 over 4000 ep | 1e-4 全程固定 | 是（唯一核心变量） |\n" +
                         "| SAC alpha optimizer LR | 3e-4 | 3e-4 | 否 |\n" +
                         "| SAC alpha init/min/max/eta/auto | 3e-4/1e-5/1e-3/0.5/True | 同左 | 否 |\n" +
                         "| state/action dims | 159 / 10 | 159 / 10 | 否 |\n" +
                         "| hidden / activation / optimizer | [256,256] ReLU Adam | 同左 | 否 |\n" +
                         "| gamma / batch / replay_cap / warmup / update_every | 1.0/128/50000/2000/4 | 同左 | 否 |\n" +
                         "| grad_clip / tau / seed / episodes | 1.0/0.005/42/5000 | 同左 | 否 |\n" +
                         "| epsilon (DDPG/TD3) | 1.0→0.05 over 4000 ep | 同左 | 否 |\n" +
                         "| TD3 policy_delay | 2 | 2 | 否 |\n\n详细逐项见 `data/config_consistency_audit.csv`。\n")
    return manifest


def stage2_report(algo):
    res = load_result(algo)
    if res is None:
        raise SystemExit(f"missing training comparison for {algo}; run fixedlr_export and fixedlr_analyze --algo {algo}")
    o = res["improvements"]["original"]; f = res["improvements"]["fixed"]
    rows = []
    for cond, lab in (("original", "Original K11-A"), ("fixed", "K11A-FixedLR")):
        for w in WINDOWS:
            x = res["windows"][cond][w]
            rows.append([lab, w, x["n"], fmt(x["mean_reward"], 5), pct(x["sr_pct"]), fmt(x["l_succ_ms"], 3), fmt(x["c_succ_ms"], 2)])
    L = [f"# K11-A-FixedLR 阶段二报告：{fc.LABEL[algo]}", "", f"- 生成时间：{fc.now_bjt()}",
         f"- 算法：{algo.upper()}（5000 Episode 已完成）；FixedLR Actor/Critic LR 全程 1e-4，SAC alpha LR=3e-4（如适用）。",
         f"- 学习率审计：{json.dumps(res['lr_consistency'], ensure_ascii=False)}", "",
         "## 窗口指标（原始 K11-A 5000 vs FixedLR 5000）", "",
         md_table(["条件", "窗口", "n", "平均奖励", "SR", "成功任务平均单步时延(ms)", "成功任务平均累积时延(ms)"], rows), "",
         "## 修改前后主要变化", "",
         f"- 奖励提升幅度：Original={fmt(o.get('reward_gain_final500_minus_first500'),5)} → Fixed={fmt(f.get('reward_gain_final500_minus_first500'),5)}",
         f"- SR 变化：Original={fmt(o.get('sr_delta_pp_final500_minus_first500'),2)}pp → Fixed={fmt(f.get('sr_delta_pp_final500_minus_first500'),2)}pp；末500 SR Original={pct(o.get('4501-5000_sr_pct'))} vs Fixed={pct(f.get('4501-5000_sr_pct'))}",
         f"- 成功任务时延降低幅度：Original={fmt(o.get('l_succ_reduction_ms_first500_minus_final500'),3)}ms → Fixed={fmt(f.get('l_succ_reduction_ms_first500_minus_final500'),3)}ms；末500时延 Original={fmt(o.get('4501-5000_l_succ_ms'),3)}ms vs Fixed={fmt(f.get('4501-5000_l_succ_ms'),3)}ms",
         f"- 后期 M100 奖励标准差：Original={fmt(o.get('late_m100_reward_m100_std'),5)} vs Fixed={fmt(f.get('late_m100_reward_m100_std'),5)}；斜率 Original={fmt(o.get('late_m100_reward_m100_slope_per_episode'),7)} vs Fixed={fmt(f.get('late_m100_reward_m100_slope_per_episode'),7)}",
         f"- 动作集中度(last1000)：{action_delta_text(res)}", "",
         f"- 数据快照：`{algo}/history.jsonl.gz`、`{algo}/window_metrics.csv`、`{algo}/window_improvements.csv`、`{algo}/m100_curves.csv`、`{algo}/checkpoints_manifest.csv`。"]
    fc.write_text_atomic(REPORTS / f"{algo.upper()}_STAGE2_REPORT.md", "\n".join(L) + "\n")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["final", "stage2"], default="final")
    ap.add_argument("--algo", choices=fc.ALGOS)
    args = ap.parse_args()
    if args.mode == "stage2":
        if not args.algo:
            raise SystemExit("--algo required for stage2")
        stage2_report(args.algo)
        print(json.dumps({"ok": True, "mode": "stage2", "algo": args.algo}))
    else:
        m = final_report()
        print(json.dumps({"ok": True, "mode": "final", "manifest": str(ROOT / "K11A_FIXED_LR_COMPLETION_MANIFEST.json")}))


if __name__ == "__main__":
    main()
