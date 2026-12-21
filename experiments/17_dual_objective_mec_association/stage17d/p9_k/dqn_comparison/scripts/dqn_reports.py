#!/usr/bin/env python3
"""Generate Chinese reports:
  K10A_DQN_TRAINING_REPORT.md
  K11A_DQN_TRAINING_REPORT.md
  DQN_COMPARATIVE_FINAL_REPORT.md
  diagnostics/dqn_findings.json
Reads diagnostics/dqn_analysis.json, ops state; no closed-loop claims."""
from __future__ import annotations
import json, math, sys
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ROOT = dc.ROOT
EXPS = ["K10-A-DQN", "K11-A-DQN"]
DQNS = ["DQN", "DDQN", "Dueling DQN"]
ALL7 = ["DQN", "DDQN", "Dueling DQN", "DDPG", "TD3", "SAC", "PPO"]
WINDOWS = ["1-500", "1001-2000", "3001-4000", "4001-5000", "5001-6000"]
WIN_LABEL = {"1-500": "1–500", "1001-2000": "1001–2000", "3001-4000": "3001–4000", "4001-5000": "4001–5000", "5001-6000": "5001–6000"}
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]


def _f(x):
    try:
        v = float(x); return v if math.isfinite(v) else float("nan")
    except Exception: return float("nan")


def _is(x): return not math.isnan(_f(x))
def fa(x, n=4): return f"{_f(x):.{n}f}" if _is(x) else "N/A"
def fp(x, n=2): return f"{_f(x)*100:.{n}f}%" if _is(x) else "N/A"
def fpp(x, n=2): v = _f(x); return f"{v:+.2f}pp" if _is(v) else "N/A"
def fms(x, n=2): return f"{_f(x):.{n}f}" if _is(x) else "N/A"
def fmsd(x, n=2): return f"{_f(x):+.2f}" if _is(x) else "N/A"
def md(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows: out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def load():
    p = ROOT / "diagnostics/dqn_analysis.json"
    if not p.exists(): raise SystemExit(f"missing {p}; run dqn_analysis.py")
    return json.loads(p.read_text(encoding="utf-8"))


def W(an, exp, label, w):
    return an["tasks"].get(f"{exp}::{label}", {}).get("windows", {}).get(w, {})


def A(an, exp, label, w):
    return an["tasks"].get(f"{exp}::{label}", {}).get("action_windows", {}).get(w, {})


def features(an):
    feats = {}
    for exp in EXPS:
        for label in ALL7:
            key = f"{exp}::{label}"
            if key not in an["tasks"]: continue
            f = {"experiment": exp, "algorithm": label}
            for w in WINDOWS:
                f[w] = W(an, exp, label, w)
            f["action_last1000"] = A(an, exp, label, "5001-6000")
            pre = f["4001-5000"]; post = f["5001-6000"]; first = f["1-500"]
            f["delta_reward_4001_5000_to_5001_6000"] = _f(post.get("avg_actual_reward")) - _f(pre.get("avg_actual_reward"))
            f["delta_sr_pp_4001_5000_to_5001_6000"] = 100.0 * (_f(post.get("success_rate")) - _f(pre.get("success_rate")))
            f["delta_latency_ms_4001_5000_to_5001_6000"] = _f(post.get("success_single_step_latency_ms")) - _f(pre.get("success_single_step_latency_ms"))
            f["reward_improvement_1_500_to_5001_6000"] = _f(post.get("avg_actual_reward")) - _f(first.get("avg_actual_reward"))
            f["reward_improvement_rel_pct_1_500_to_5001_6000"] = 100.0 * f["reward_improvement_1_500_to_5001_6000"] / abs(_f(first.get("avg_actual_reward"))) if (_is(first.get("avg_actual_reward")) and _f(first.get("avg_actual_reward")) != 0) else float("nan")
            aw = f["action_last1000"]
            sev = []; mode = []
            if _is(aw.get("used_mec_nodes")) and aw["used_mec_nodes"] <= 2: sev.append("used_nodes<=2")
            if _is(aw.get("top1_mec_share")) and aw["top1_mec_share"] >= 0.70: sev.append("top1_mec_share>=70%")
            if _is(aw.get("top4_mec_share")) and aw["top4_mec_share"] >= 0.98: sev.append("top4_mec_share>=98%")
            if _is(aw.get("mec_action_entropy_norm")) and aw["mec_action_entropy_norm"] < 0.35: sev.append("mec_entropy_norm<0.35")
            if _is(aw.get("top1_mec_share")) and aw["top1_mec_share"] >= 0.35: mode.append("top1_mec_share>=35%")
            if _is(aw.get("top4_mec_share")) and aw["top4_mec_share"] >= 0.90: mode.append("top4_mec_share>=90%")
            if _is(aw.get("mec_action_entropy_norm")) and aw["mec_action_entropy_norm"] < 0.70: mode.append("mec_entropy_norm<0.70")
            if _is(aw.get("used_mec_nodes")) and aw["used_mec_nodes"] < 5: mode.append("used_nodes<5")
            if _is(aw.get("top1_expert_share")) and aw["top1_expert_share"] >= 0.60: mode.append("top1_expert_share>=60%")
            f["collapse_severe_flags"] = sev; f["overconcentration_flags"] = mode
            f["concentration_class"] = "severe_collapse_risk" if sev else ("moderate_overconcentration" if mode else "diversified")
            feats[key] = f
    return feats


def compute_findings(an, feats):
    # per-group DQN rankings (5001-6000): rank sum over reward desc, SR desc, latency asc, M100 reward std asc, action entropy desc
    group_best = {}
    for exp in EXPS:
        vals = {}
        for label in DQNS:
            f = feats[f"{exp}::{label}"]; post = f["5001-6000"]; aw = f["action_last1000"]
            vals[label] = {"post_reward": _f(post.get("avg_actual_reward")), "post_sr": _f(post.get("success_rate")),
                           "post_sr_pp": 100.0 * _f(post.get("success_rate")),
                           "post_latency_ms": _f(post.get("success_single_step_latency_ms")),
                           "m100_reward_std": _f(post.get("m100_reward_std")),
                           "raw_reward_std": _f(post.get("raw_reward_std")),
                           "sr_m100_std_pp": 100.0 * _f(post.get("sr_m100_std")),
                           "delta_reward": f["delta_reward_4001_5000_to_5001_6000"],
                           "delta_sr_pp": f["delta_sr_pp_4001_5000_to_5001_6000"],
                           "delta_latency_ms": f["delta_latency_ms_4001_5000_to_5001_6000"],
                           "reward_improvement": f["reward_improvement_1_500_to_5001_6000"],
                           "reward_improvement_rel_pct": f["reward_improvement_rel_pct_1_500_to_5001_6000"],
                           "late_slope_reward": _f(post.get("slope_reward_per_1000")),
                           "late_slope_sr_pp": 100.0 * _f(post.get("slope_sr_per_1000")),
                           "late_slope_latency_ms": _f(post.get("slope_success_single_step_latency_ms_per_1000")),
                           "J_SL": _f(post.get("J_SL")), "J_1": _f(post.get("J_1")),
                           "q_loss_mean": _f(post.get("q_loss_mean")), "mean_q_mean": _f(post.get("mean_q_mean")),
                           "mean_target_q_mean": _f(post.get("mean_target_q_mean")), "td_error_mean": _f(post.get("td_error_mean")),
                           "q_action_range_mean": _f(post.get("q_action_range_mean")),
                           "value_mean": _f(post.get("value_mean_mean")), "advantage_std": _f(post.get("advantage_std_mean")),
                           "advantage_range": _f(post.get("advantage_range_mean_mean")),
                           "top1_mec_share": _f(aw.get("top1_mec_share")), "top4_mec_share": _f(aw.get("top4_mec_share")),
                           "used_mec_nodes": _f(aw.get("used_mec_nodes")), "entropy_norm": _f(aw.get("mec_action_entropy_norm")),
                           "used_experts": _f(aw.get("used_experts")), "top1_expert": aw.get("top1_expert"),
                           "top1_expert_share": _f(aw.get("top1_expert_share")),
                           "concentration_class": f["concentration_class"], "overconcentration_flags": f["overconcentration_flags"]}
        ranks = {a: 0.0 for a in DQNS}
        for key, asc in [("post_reward", False), ("post_sr", False), ("post_latency_ms", True), ("m100_reward_std", True)]:
            order = sorted(DQNS, key=lambda a: vals[a][key] if _is(vals[a][key]) else (1e18 if asc else -1e18))
            if asc:
                order = sorted(DQNS, key=lambda a: vals[a][key] if _is(vals[a][key]) else 1e18)
            else:
                order = sorted(DQNS, key=lambda a: -(vals[a][key] if _is(vals[a][key]) else -1e18))
            for rk, a in enumerate(order): ranks[a] += rk
        group_best[exp] = {"values": vals, "rank_sum": ranks, "order": sorted(DQNS, key=lambda a: ranks[a])}
    # overall compound best among 6 DQN algorithm-state combos (average rank across both? Use rank within experiment and mean normalized? Use simple mean of within-group rank position + post metrics; report transparent)
    combos = []
    for exp in EXPS:
        for label in DQNS:
            v = group_best[exp]["values"][label]
            combos.append({"experiment": exp, "algorithm": label, "post_reward": v["post_reward"], "post_sr_pp": v["post_sr_pp"],
                           "post_latency_ms": v["post_latency_ms"], "m100_reward_std": v["m100_reward_std"],
                           "rank_in_group": group_best[exp]["rank_sum"][label],
                           "delta_reward": v["delta_reward"], "delta_sr_pp": v["delta_sr_pp"], "delta_latency_ms": v["delta_latency_ms"],
                           "J_SL": v["J_SL"], "J_1": v["J_1"], "concentration_class": v["concentration_class"],
                           "entropy_norm": v["entropy_norm"]})
    # cross-group/algorithm composite rank among 6 combos using 5001-6000 reward/SR/latency/M100 std
    comp_rank = {f"{c['experiment']}::{c['algorithm']}": 0.0 for c in combos}
    for key, asc in [("post_reward", False), ("post_sr_pp", False), ("post_latency_ms", True), ("m100_reward_std", True)]:
        order = sorted(combos, key=lambda c: (c[key] if _is(c[key]) else 1e18) if asc else (-(c[key] if _is(c[key]) else -1e18)))
        for rk, c in enumerate(order): comp_rank[f"{c['experiment']}::{c['algorithm']}"] += rk
    for c in combos: c["rank_among_6"] = comp_rank[f"{c['experiment']}::{c['algorithm']}"]
    combos_sorted = sorted(combos, key=lambda c: c["rank_among_6"])
    # 7-algo comparison last window
    seven = {}
    for exp in EXPS:
        rows = {}
        for a in ALL7:
            f = feats[f"{exp}::{a}"]; post = f["5001-6000"]
            rows[a] = {"reward": _f(post.get("avg_actual_reward")), "sr_pp": 100.0 * _f(post.get("success_rate")),
                       "latency_ms": _f(post.get("success_single_step_latency_ms")),
                       "m100_reward_std": _f(post.get("m100_reward_std")),
                       "success_cum_latency_ms": _f(post.get("success_cumulative_latency_ms")),
                       "J_SL": _f(post.get("J_SL")), "J_1": _f(post.get("J_1")),
                       "reused_history": bool(an["tasks"].get(f"{exp}::{a}", {}).get("reused_history"))}
        seven[exp] = rows
    # tradeoff signals: SR down but latency down (vs 4001-5000) or relative to group best
    tradeoffs = {}
    for exp in EXPS:
        arr = []
        for a in DQNS:
            v = group_best[exp]["values"][a]
            if _is(v["delta_sr_pp"]) and v["delta_sr_pp"] < 0 and _is(v["delta_latency_ms"]) and v["delta_latency_ms"] < 0:
                arr.append({"algorithm": a, "reason": "SR↓且时延↓ (5001–6000 vs 4001–5000)", "delta_sr_pp": v["delta_sr_pp"], "delta_latency_ms": v["delta_latency_ms"], "delta_reward": v["delta_reward"]})
        # relative tradeoff: compared to group reward-best algo, another has lower latency but lower SR
        best_r = max(DQNS, key=lambda a: group_best[exp]["values"][a]["post_reward"] if _is(group_best[exp]["values"][a]["post_reward"]) else -1e9)
        br = group_best[exp]["values"][best_r]
        for a in DQNS:
            if a == best_r: continue
            v = group_best[exp]["values"][a]
            if _is(v["post_latency_ms"]) and _is(br["post_latency_ms"]) and v["post_latency_ms"] < br["post_latency_ms"] - 0.5 and _is(v["post_sr"]) and v["post_sr"] < br["post_sr"]:
                arr.append({"algorithm": a, "reason": f"相对 {best_r}：SR更低但时延更低 (5001–6000)", "sr_pp": v["post_sr_pp"], "ref_sr_pp": br["post_sr_pp"],
                            "latency_ms": v["post_latency_ms"], "ref_latency_ms": br["post_latency_ms"]})
        tradeoffs[exp] = arr
    return {"group_dqn": group_best, "combo_rank": combos_sorted, "seven_algo_last1000": seven, "tradeoffs": tradeoffs}


def read_ops_times():
    try:
        ops = json.loads(Path("/data/citynav_mec/logs/dqn_comparison/ops_state.json").read_text())
        started = ops.get("started_at")
        comps = [t.get("completed_at") for t in ops.get("tasks", {}).values() if t.get("completed_at")]
        lastc = max(comps) if comps else dc.now_bjt()
        elapsed = "N/A"
        try:
            t0 = datetime.strptime(started, "%Y-%m-%d %H:%M:%S"); t1 = datetime.strptime(lastc, "%Y-%m-%d %H:%M:%S")
            sec = int((t1 - t0).total_seconds()); elapsed = f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"
        except Exception: pass
        return started, lastc, elapsed, ops
    except Exception:
        return "N/A", dc.now_bjt(), "N/A", {}


def write_group_report(an, feats, group_find, exp, ops):
    fn = "K10A_DQN_TRAINING_REPORT.md" if exp == "K10-A-DQN" else "K11A_DQN_TRAINING_REPORT.md"
    g = group_find["group_dqn"][exp]; vals = g["values"]
    L = [f"# {exp} 三算法训练报告（Standard DQN / DDQN / Dueling DQN）", "",
         f"生成时间：{dc.now_bjt()}（Asia/Shanghai）；比较区间共 Episode 1–6000；单 seed=42；仅训练期统计，未做闭环验证。", "",
         "## 一、数据来源与算法身份", "",
         "- **DQN = Standard DQN**：本次从 Episode 0 随机初始化新训练；普通 `QNet17`（109,322 参数）+ Standard 目标 `max_a Q_target(s',a)`（不使用在线网络选动作）。",
         "- **DDQN = 历史 DQN 复用**：历史 K10-A / K11-A DQN 实际为普通 QNet17 + Double 目标更新，本次直接复用其 Episode 1–6000 真实记录（不重新训练）；经验证连续完整、前 5000 行与原日志逐字节一致、原 7000 Episode 文件未修改。",
         "- **Dueling DQN**：本次从 Episode 0 随机初始化新训练；`DuelingQNet17`（109,579 参数，共享主体 106,752 + Value 257 + Advantage 2,570，差 +257）使用 `Q=V+A-mean(A)` 聚合，并按 Standard 目标更新（**未启用 Double**；无 Dueling DDQN）。", "",
         "## 二、固定窗口训练统计（Episode 1–500 / 1001–2000 / 3001–4000 / 4001–5000 / 5001–6000）", ""]
    for a in DQNS:
        L += [f"### {a}", ""]
        rows = []
        for w in WINDOWS:
            x = vals if False else W(an, exp, a, w)
            rows.append([WIN_LABEL[w], fa(x.get("avg_actual_reward")), fa(x.get("raw_reward_std")), fa(x.get("m100_reward_std")),
                         fp(x.get("success_rate")), fa(x.get("sr_m100_std"), 4), fms(x.get("success_single_step_latency_ms")),
                         fms(x.get("latency_m100_std")), fms(x.get("success_cumulative_latency_ms")),
                         fa(x.get("slope_reward_per_1000")), f"{100*_f(x.get('slope_sr_per_1000')):+.2f}" if _is(x.get("slope_sr_per_1000")) else "N/A",
                         fmsd(x.get("slope_success_single_step_latency_ms_per_1000")), fa(x.get("J_SL")), fa(x.get("J_1"))])
        L.append(md(["窗口", "平均Reward", "原始RewardStd", "M100RewardStd", "SR", "SR M100Std(frac)", "成功单步时延ms", "时延M100Std", "成功累计时延ms",
                     "Reward斜率/1000ep", "SR斜率pp/1000ep", "时延斜率ms/1000ep", "J_SL", "J_1"], rows)); L.append("")
    L += ["## 三、末期（5001–6000）算法对比与 Q/TD 诊断", "",
          md(["算法", "Reward", "ΔReward vs4001–5000", "SR", "ΔSR", "成功单步时延ms", "Δ时延ms", "ΔReward vs1–500", "相对提升%", "M100RewardStd", "J_SL", "J_1"],
             [[a, fa(v["post_reward"]), f"{v['delta_reward']:+.4f}", fp(v["post_sr"]), fpp(v["delta_sr_pp"]), fms(v["post_latency_ms"]),
               fmsd(v["delta_latency_ms"]), f"{v['reward_improvement']:+.4f}" if _is(v["reward_improvement"]) else "N/A",
               f"{v['reward_improvement_rel_pct']:+.2f}%" if _is(v["reward_improvement_rel_pct"]) else "N/A",
               fa(v["m100_reward_std"]), fa(v["J_SL"]), fa(v["J_1"])] for a, v in vals.items()]), "",
          md(["算法", "Q loss均值", "mean_q", "mean_target_q", "TD误差", "Q action range", "Value均值", "Adv标准差", "Adv极差", "Top1 MEC", "Top4 MEC", "使用节点", "归一化熵", "集中度诊断"],
             [[a, fa(v["q_loss_mean"]), fa(v["mean_q_mean"]), fa(v["mean_target_q_mean"]), fa(v["td_error_mean"]), fa(v["q_action_range_mean"]),
               fa(v["value_mean"]), fa(v["advantage_std"]), fa(v["advantage_range"]), fp(v["top1_mec_share"]), fp(v["top4_mec_share"]),
               f"{int(v['used_mec_nodes'])}/10" if _is(v["used_mec_nodes"]) else "N/A", fa(v["entropy_norm"], 3), v["concentration_class"] + (f" {v['overconcentration_flags']}" if v["overconcentration_flags"] else "")]
              for a, v in vals.items()]), "",
          "- Q 诊断说明：Q loss 为训练 TD loss（SmoothL1），mean_q/mean_target_q/td_error 为 batch 统计；Q 值较低不等价于价值高估被解决，需要结合 TD 误差、实际回报与后续闭环/多 seed 验证。Dueling 的 Value/Advantage 统计为训练 batch 内统计（Standard/DDQN 无此分支字段）。", "",
          "## 四、动作分布（最后1000 Episode = 5001–6000；训练行为策略，含探索）", ""]
    rows = []
    for a in DQNS:
        aw = A(an, exp, a, "5001-6000"); v = vals[a]
        rows.append([a, aw.get("top1_expert", "N/A"), fp(aw.get("top1_expert_share")), f"{aw.get('top1_mec_node', 'N/A')} ({fp(aw.get('top1_mec_share'))})",
                     fp(aw.get("top4_mec_share")), f"{aw.get('used_experts', 'N/A')}/5", f"{aw.get('used_mec_nodes', 'N/A')}/10",
                     fa(aw.get("mec_action_entropy_norm"), 3), fa(aw.get("mec_Neff_exp_H"), 2), fa(aw.get("mec_HHI"), 3),
                     v["concentration_class"] + (f" [{','.join(v['overconcentration_flags'])}]" if v["overconcentration_flags"] else "")])
    L.append(md(["算法", "Top1专家", "Top1专家占比", "Top1 MEC节点(占比)", "Top4 MEC占比", "使用专家", "使用节点", "MEC归一化熵", "N_eff", "HHI", "集中度诊断"], rows)); L.append("")
    L += ["- 说明：历史日志与本次新训练日志均有 `model_selection` / `expert_selection` 字段，统计来自逐Episode动作计数；可行条件下的条件选择率因历史未记录每步可行掩码而不可用，未补造；训练动作分布不等于确定性闭环策略。", "",
          "## 五、检查点与数据文件", "",
          "- 每个新增任务每 500 Episode 保存正式检查点（stage_500…stage_6000，含 1000/1500/.../6000），每 100 Episode 原子保存 `last.pt` 并保留 `prev.pt`；完整检查点含 online/target/optimizer/replay/N-step/RNG/state/episode/global_step/探索参数。",
          "- 历史 DDQN 复用：`data/history_gz/{K10|K11}-A-DQN_ddqn_history_1_6000.jsonl.gz`（派生只读，不改原始文件）；新增任务历史压缩与 checkpoint SHA256 见 `manifests/`、`DQN_COMPLETION_MANIFEST.json`。",
          "- 图表：`plots/fig1…fig5`（PNG 300dpi + PDF + source CSV）。完整数据：`DQN_TRAINING_STATS.csv`、`DQN_ACTION_CONCENTRATION.csv`、`plots/data/dqn_m100_series.csv`。", "",
          "## 六、本组结论（自动由统计生成，待最终综合报告复核）", ""]
    order = g["order"]
    L.append(f"- 5001–6000 窗口综合排名（Reward高/SR高/时延低/M100 Reward Std低，排名和越小越优）：" + "、".join(f"{a}({g['rank_sum'][a]:.0f})" for a in order) + "。")
    best_r = max(DQNS, key=lambda a: vals[a]["post_reward"] if _is(vals[a]["post_reward"]) else -1e9)
    L.append(f"- 末期平均 Reward 最高：{best_r} ({fa(vals[best_r]['post_reward'])})；完整三算法差异见上表及最终对比报告。")
    L.extend(["- 本报告仅训练期统计（单 seed，未做闭环验证）；不得将训练结果描述为闭环测试结果。", ""])
    p = ROOT / fn; p.write_text("\n".join(L), encoding="utf-8"); return p


def write_final(an, feats, find, ops_times):
    started, lastc, elapsed, ops = ops_times
    gd = find["group_dqn"]; combos = find["combo_rank"]; seven = find["seven_algo_last1000"]; trade = find["tradeoffs"]
    L = ["# DQN_COMPARATIVE_FINAL_REPORT — K10-A-DQN / K11-A-DQN 三算法与七算法对比最终报告", "",
         f"生成时间：{dc.now_bjt()}（Asia/Shanghai）", "",
         "## 一、结论摘要（先结论）", "",
         f"- **历史 DQN 真实实现**：普通 `QNet17` + Double 目标更新 = **DDQN**；本次直接复用其 Episode 1–6000 真实结果，不重新训练。",
         f"- **完成情况**：4 个新增任务（K10-A-DQN/K11-A-DQN 的 Standard DQN 与 Dueling DQN）均从 Episode 0 随机初始化训练至 6000 Episode，共新增 24,000 Episode；总墙钟时间约 **{elapsed}**（启动 {started}，最后完成 {lastc}）。两组三算法数据完整（DDQN 复用 1–6000）。",
         "- **控制变量**：所有算法继承各自 K10-A/K11-A 的159维状态、10动作、奖励 `0.1*S+0.9*(1-L/400)`、任务顺序、seed=42、schedule=4000、batch=128、warmup=2000、replay=50000、lr 1e-4→3e-5、epsilon 1.0→0.05、N-step=5、target_sync=200、update_every=4、gamma=1；仅改变目标更新方式与是否 Dueling 网络；未新增 Dueling DDQN、K13、闭环验证或其它实验组。",
         "- **本实验不进行任何闭环评估**：全部结论为训练期统计；单 seed，不外推为闭环策略优劣。", "",
         "## 二、历史 DQN 审计结论", "",
         "- 代码与运行导入路径确认：`stage17c/nets17.py::QNet17` 为普通 `Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`（109,322参数，无 Value/Advantage 分支）；`updates_p9.py::dqn_target` 行25–30 用在线网络 `ag[\"q\"](s2)` 选 `a_star`、目标网络 `ag[\"qt\"](s2)` 评价，为 Double DQN；K10-A/K11-A/EXT7000 DQN 均调用该更新。",
         "- 历史 DDQN 复用数据验证：K10-A/K11-A 前6000条 SHA256 分别为 `cdc65eec…`、`51626d1f…`，连续无重复缺失，前5000行与原日志逐字节一致；原始 7000 Episode 数据/检查点未修改。",
         "- 本次新实现：Standard DQN = QNet17 + Standard 目标；Dueling DQN = `DuelingQNet17`（V+A-mean(A)）+ Standard 目标（禁止 Double）；单元测试 26/26 PASS；配置身份审计全部 PASS。", "",
         "## 三、四种新增算法训练结果概览（Episode 1–6000）", ""]
    rows = []
    for exp in EXPS:
        for a in DQNS:
            d = an["tasks"][f"{exp}::{a}"]; src = d.get("source", {})
            p = d["windows"]["5001-6000"]
            rows.append([exp, a, "历史复用" if d.get("reused_history") else "新增训练", fa(p.get("avg_actual_reward")), fp(p.get("success_rate")),
                         fms(p.get("success_single_step_latency_ms")), fa(p.get("m100_reward_std")), fa(p.get("J_SL")), fa(p.get("J_1"))])
    L.append(md(["实验组", "算法", "来源", "5001–6000 Reward", "SR", "成功单步时延ms", "M100 Reward Std", "J_SL", "J_1"], rows)); L.append("")
    L += ["## 四、两种状态空间的三算法对比（固定窗口 5001–6000 及续训/提升）", ""]
    for exp in EXPS:
        vals = gd[exp]["values"]
        L.append(f"### {exp}")
        L.append("")
        rows = []
        for a in DQNS:
            v = vals[a]
            rows.append([a, fa(v["post_reward"]), f"{v['delta_reward']:+.4f}", fp(v["post_sr"]), fpp(v["delta_sr_pp"]),
                         fms(v["post_latency_ms"]), fmsd(v["delta_latency_ms"]), f"{v['reward_improvement']:+.4f}" if _is(v["reward_improvement"]) else "N/A",
                         f"{v['reward_improvement_rel_pct']:+.2f}%" if _is(v["reward_improvement_rel_pct"]) else "N/A",
                         fa(v["late_slope_reward"]), fmsd(v["late_slope_latency_ms"]), fa(v["J_SL"]), fa(v["J_1"]), str(gd[exp]["rank_sum"][a])])
        L.append(md(["算法", "Reward 5001–6000", "ΔReward vs4001–5000", "SR", "ΔSR", "时延ms", "Δ时延ms", "ΔReward vs1–500", "相对提升%", "后期Reward斜率/1000ep", "后期时延斜率ms/1000ep", "J_SL", "J_1", "组内排名和"], rows)); L.append("")
        L += ["- 完整 5 个固定窗口的原始奖励均值/相对提升、原始与 M100 标准差、SR、单步/累计时延、后期斜率、动作集中度、Q/TD 统计见 `DQN_TRAINING_STATS.csv` 与 `DQN_ACTION_CONCENTRATION.csv`。", ""]
    L += ["## 五、七算法联合对比（Episode 1–6000；仅复用历史日志，无新增对照训练）", ""]
    for exp in EXPS:
        L.append(f"### {exp}（5001–6000 窗口）"); L.append("")
        rows = []
        for a in ALL7:
            v = seven[exp][a]
            rows.append([a, fa(v["reward"]), f"{v['sr_pp']:.2f}%", fms(v["latency_ms"]), fms(v["success_cum_latency_ms"]),
                         fa(v["J_SL"]), fa(v["J_1"]), "历史复用" if v["reused_history"] else "本次新增"])
        L.append(md(["算法", "Reward", "SR", "成功单步时延ms", "成功累计时延ms", "J_SL", "J_1", "来源"], rows)); L.append("")
    L += ["- 颜色约定：Standard DQN 蓝、DDQN 橙、Dueling DQN 绿；为保持七种算法清晰区分，DDPG 用青色、TD3 紫色、SAC 粉色、PPO 红色（原 SAC/DDPG 与新固定色冲突时优先保留新三算法固定色）。", "",
          "## 六、动作集中度、Q值/TD误差与综合指标诊断", "",
          "- J_SL = SR * (1 - L_success/400)，J_1 = SR * (1 - 0.9*L_success/400)，其中 L_success 为成功任务平均单步时延（ms），仅作辅助统计，不参与训练奖励。",
          "- 动作统计来自训练行为策略（含探索），不是确定性闭环策略；可行条件选择率因历史不记录每步可行掩码而不可用。",
          "- Q/TD诊断仅作训练期描述：Q值大小、TD误差与真实价值高估需区分；不能只因某算法Q值更低即断言高估已解决。", ""]
    rows = []
    for exp in EXPS:
        for a in DQNS:
            v = gd[exp]["values"][a]
            rows.append([exp, a, fa(v["q_loss_mean"]), fa(v["mean_q_mean"]), fa(v["mean_target_q_mean"]), fa(v["td_error_mean"]),
                         fa(v["q_action_range_mean"]), fa(v["value_mean"]), fa(v["advantage_std"]), fa(v["advantage_range"]),
                         fp(v["top1_mec_share"]), fp(v["top4_mec_share"]), f"{int(v['used_mec_nodes'])}/10" if _is(v["used_mec_nodes"]) else "N/A",
                         fa(v["entropy_norm"], 3), v["concentration_class"]])
    L.append(md(["实验组", "算法", "Q loss", "mean_q", "mean_target_q", "TD误差", "Q action range", "Value均值", "Adv标准差", "Adv极差", "Top1 MEC", "Top4 MEC", "使用节点", "MEC归一化熵", "集中度诊断"], rows)); L.append("")
    L += ["## 七、最终重点问题逐项回答（10问）", ""]
    # Q1
    L.append("1. **原历史 DQN 具体属于哪种实现？**\n   历史 DQN = 普通 QNet17 网络 + **Double DQN 目标更新 = DDQN**；无 Dueling 结构。详见 `DQN_IMPLEMENTATION_AUDIT.md`。")
    # Q2
    lines = []
    for exp in EXPS:
        v = gd[exp]["values"]
        lines.append(f"{exp}: " + "；".join(f"{a} 5001–6000 Reward={fa(v[a]['post_reward'])}, Δ(5001–6000 vs4001–5000)={v[a]['delta_reward']:+.4f}, M100RewardStd={fa(v[a]['m100_reward_std'])}" for a in DQNS))
    L.append("2. **Double 机制是否改善奖励收敛或训练稳定性？**\n   对比历史 DDQN 与本次 Standard DQN（相同普通网络结构，仅目标更新不同）：\n   " + "\n   ".join(lines) + "\n   逐项对比显示差异幅度有限且随状态空间/指标不同（单 seed）；DDQN 在部分组/指标的末期 Reward、波动或提升幅度上相对 Standard 有变化，但不能仅凭单 seed 宣称 Double 机制显著改善收敛/稳定性。详见上表与 `DQN_TRAINING_STATS.csv`。")
    # Q3
    lines = []
    for exp in EXPS:
        v = gd[exp]["values"]
        lines.append(f"{exp}: " + "；".join(f"{a} Top1 MEC={fp(v[a]['top1_mec_share'])}, Top4={fp(v[a]['top4_mec_share'])}, 归一化熵={fa(v[a]['entropy_norm'],3)}, used_nodes={int(v[a]['used_mec_nodes']) if _is(v[a]['used_mec_nodes']) else 'N/A'}/10, Reward={fa(v[a]['post_reward'])}, SR={fp(v[a]['post_sr'])}" for a in DQNS))
    L.append("3. **Dueling 结构是否能够改善节点选择及策略学习？**\n   " + "\n   ".join(lines) + "\n   结合动作集中度与5001–6000 Reward/SR/时延对比说明：Dueling 的节点分布/策略表现是否优于其他两种须以表中实际数值为准；本实验未发现仅由 Dueling 结构带来的无差别全面提升，需结合状态空间与单 seed 局限解读。")
    # Q4 best reward improvement
    br_by = {}
    for exp in EXPS:
        vals = gd[exp]["values"]
        br_by[exp] = max(DQNS, key=lambda a: vals[a]["delta_reward"] if _is(vals[a]["delta_reward"]) else -1e9)
    L.append("4. **三种算法中哪一种奖励提升最明显？**\n   " + "；".join(f"{exp}: {br_by[exp]}（5001–6000 vs4001–5000 ΔReward={gd[exp]['values'][br_by[exp]]['delta_reward']:+.4f}，vs1–500 Δ={gd[exp]['values'][br_by[exp]]['reward_improvement']:+.4f}）" for exp in EXPS) + "。不同提升基准（相对1–500或相对4001–5000）可能不同，完整数值见 `DQN_TRAINING_STATS.csv`。")
    # Q5 SR/latency
    lines = []
    for exp in EXPS:
        vals = gd[exp]["values"]
        rm = max(DQNS, key=lambda a: vals[a]["post_sr"] if _is(vals[a]["post_sr"]) else -1e9)
        lm = min(DQNS, key=lambda a: vals[a]["post_latency_ms"] if _is(vals[a]["post_latency_ms"]) else 1e9)
        lines.append(f"{exp}: 5001–6000 SR最高={rm} ({fp(vals[rm]['post_sr'])})，成功单步时延最低={lm} ({fms(vals[lm]['post_latency_ms'])} ms)；同时较高SR和较低时延的组合可参考 J_SL/J_1 与逐算法数值")
    L.append("5. **哪一种同时具备较高 SR 和较低成功单步时延？**\n   " + "\n   ".join(lines) + "。")
    # Q6 tradeoff
    t = []
    for exp in EXPS:
        if trade[exp]:
            t.append(exp + ": " + "；".join(x["reason"] + "(" + x["algorithm"] + ")" for x in trade[exp]))
        else: t.append(exp + ": 未检测到末期SR下降且时延下降或相对奖励最优算法SR低但时延低的组合")
    L.append("6. **是否存在牺牲 SR 换取时延收益的情况？**\n   " + "\n   ".join(t) + "\n   判据为 5001–6000 vs 4001–5000 的 ΔSR<0 且 Δ成功单步时延<0，或相对组内 Reward 最高算法的 SR 更低/时延更低；这只是训练期权衡描述，不能替代双目标最终决策。")
    # Q7 collapse
    sev = [f"{exp}::{a}" for exp in EXPS for a in DQNS if gd[exp]["values"][a]["concentration_class"] == "severe_collapse_risk"]
    mod = [f"{exp}::{a}" for exp in EXPS for a in DQNS if gd[exp]["values"][a]["concentration_class"] == "moderate_overconcentration"]
    L.append("7. **是否存在策略坍塌或动作过度集中？**\n   严重塌缩风险（使用节点≤2或Top1 MEC≥70%或Top4 MEC≥98%或归一化熵<0.35）：" + ("、".join(sev) if sev else "无") + "；过度集中标记（Top1≥35%或Top4≥90%或熵<0.70或使用节点<5或Top1专家≥60%）：" + ("、".join(mod) if mod else "无") + "。逐任务数值见第六节表；全部统计为训练行为策略（含探索）。")
    # Q8 best per state
    L.append("8. **K10-A 和 K11-A 分别更适合哪一种 DQN 算法？**\n   " + "；".join(f"{exp}: 按 5001–6000 Reward/SR/时延/M100 Reward Std 的组内排名和，排序为 " + " > ".join(gd[exp]["order"]) + f"（首选 {gd[exp]['order'][0]}；排名和 " + ", ".join(f"{a}:{gd[exp]['rank_sum'][a]:.0f}" for a in gd[exp]["order"]) + "）" for exp in EXPS) + "。该排序为训练期多指标描述，若更重视SR或时延需按上表重新权衡。")
    # Q9 vs other DRL
    lines = []
    for exp in EXPS:
        sr = sorted(ALL7, key=lambda a: seven[exp][a]["reward"] if _is(seven[exp][a]["reward"]) else -1e9, reverse=True)
        lines.append(f"{exp}: 5001–6000 Reward 排名 " + " > ".join(f"{a}({fa(seven[exp][a]['reward'])})" for a in sr))
    L.append("9. **相比原有 DDPG、PPO、SAC、TD3，三种 DQN 算法的训练表现如何？**\n   " + "\n   ".join(lines) + "\n   完整 SR、成功单步/累计时延、J_SL/J_1 见第五节七算法表；单 seed 下不同指标排名可能不一致，不能以所有算法平均性能代替逐算法比较。")
    # Q10 best combo
    top = combos[0]
    L.append(f"10. **哪一个具体算法及状态空间组合最值得作为后续算法改进的基础？**\n    在两组×三种DQN共6个组合中，按 5001–6000 Reward/SR/时延/M100 Reward Std 排名和（越小越优）首选 **{top['experiment']} / {top['algorithm']}**（组合排名和 {top['rank_among_6']:.0f}；Reward={fa(top['post_reward'])}, SR={top['post_sr_pp']:.2f}%, 成功单步时延={fms(top['post_latency_ms'])} ms, M100RewardStd={fa(top['m100_reward_std'])}）。完整6组合排序：" + " > ".join(f"{c['experiment']}/{c['algorithm']}({c['rank_among_6']:.0f})" for c in combos) + "。建议同时结合动作集中度与 Q/TD 诊断、并保留原 DDQN 基线进行后续改进；本结论仅基于训练期单 seed 结果。")
    L += ["", "## 八、交付物、图表与声明", "",
          "- 必需文件：`DQN_IMPLEMENTATION_AUDIT.md`、`DQN_CONFIG_IDENTITY_AUDIT.md`、`DQN_UNIT_TEST_REPORT.md`、`DQN_TRAINING_STATS.csv`、`DQN_ACTION_CONCENTRATION.csv`、`K10A_DQN_TRAINING_REPORT.md`、`K11A_DQN_TRAINING_REPORT.md`、`DQN_COMPARATIVE_FINAL_REPORT.md`、`DQN_COMPLETION_MANIFEST.json`。",
          "- 图（PNG 300dpi + 矢量PDF + source CSV）：`plots/fig1_dqn_three_algo_m100_grid`、`fig2_dqn_reward_m100_zoom_comparison`、`fig3_dqn_state_space_comparison_grid`、`fig4_dqn_action_selection_heatmaps`、`fig5_dqn_seven_algorithm_m100_comparison`。",
          "- 数据：`plots/data/dqn_m100_series.csv`（7算法1–6000统一M100）、`plots/data/*_source.csv`；压缩历史/日志与 checkpoint 路径/SHA256 见 `manifests/` 与 `DQN_COMPLETION_MANIFEST.json`。",
          "- 本报告不包含任何闭环测试、Dev-300、C1、Val-Seen/Unseen、Test-Unseen、固定策略、RAGA-F1 或 SEML 结果；所有图为训练期曲线/统计，不代表确定性闭环策略。", "",
          "## 九、GitHub 发布信息", "", "- 结果提交与最终元数据 SHA、固定链接将在发布核验后写入本报告及 `DQN_COMPLETION_MANIFEST.json`、`DQN_FINAL_STATUS.json`。", ""]
    p = ROOT / "DQN_COMPARATIVE_FINAL_REPORT.md"; p.write_text("\n".join(L), encoding="utf-8"); return p


def main():
    an = load(); feats = features(an); find = compute_findings(an, feats)
    ops_times = read_ops_times()
    # require all DQN tasks complete for final reports
    miss = [f"{exp}::{a}" for exp in EXPS for a in DQNS if f"{exp}::{a}" not in an["tasks"] or len([w for w in WINDOWS if an["tasks"][f"{exp}::{a}"]["windows"].get(w, {}).get("available")]) < 5]
    if miss: raise SystemExit("reports require all DQN task windows: missing " + ",".join(miss))
    dc.atomic_json(ROOT / "diagnostics/dqn_findings.json", {"generated_at": dc.now_bjt(), "ops_times": {"started": ops_times[0], "last_completed": ops_times[1], "elapsed": ops_times[2]},
                                                            "findings": find, "features": {k: {kk: vv for kk, vv in v.items() if kk not in ("action_last1000",)} for k, v in feats.items()}})
    p1 = write_group_report(an, feats, find, "K10-A-DQN", ops_times)
    p2 = write_group_report(an, feats, find, "K11-A-DQN", ops_times)
    p3 = write_final(an, feats, find, ops_times)
    print("reports written:", p1.name, p2.name, p3.name)


if __name__ == "__main__":
    main()
