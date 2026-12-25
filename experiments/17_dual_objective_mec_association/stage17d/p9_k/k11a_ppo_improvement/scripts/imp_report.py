#!/usr/bin/env python3
"""Generate K11-A PPO improvement stage reports + final Chinese report (15 sections, Q1-Q11)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

ROOT = ic.ROOT
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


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
    return default if v is None else f"{v*100:.{nd}f}%"


def pct_pp(x, nd=2, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}pp"


def read_csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def md_table(headers, rows):
    out = ["| " + " | ".join(str(x) for x in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def load_data():
    d = {}
    d["analysis"] = read_json(DATA / "analysis_summary.json", {}) or {}
    d["train"] = read_json(DATA / "training_full_summary.json", {}) or {}
    d["metrics13"] = read_csv(DATA / "val_seen_all_metrics.csv")
    d["dev_all"] = read_csv(DATA / "dev300_all_candidates.csv")
    d["dev_sel"] = read_csv(DATA / "dev300_selected_checkpoints.csv")
    d["boot"] = read_csv(DATA / "bootstrap_paired_vs_baseline.csv")
    d["boot_pair"] = read_csv(DATA / "bootstrap_pairwise_improved.csv")
    d["mech"] = read_json(DATA / "mechanism_diagnostics.json", {}) or {}
    d["mix_meta"] = read_json(DATA / "fixed_mixture_boundary_meta.json", {}) or {}
    d["pareto"] = read_csv(DATA / "val_seen_pareto.csv")
    d["plots"] = read_json(ROOT / "plots" / "plots_manifest.json", {}) or {}
    d["audit"] = read_json(DATA / "baseline_config_audit.json", {}) or {}
    d["exp_shares"] = read_csv(DATA / "val_seen_four_ppo_expert_selection.csv")
    return d


KEY4 = ["orig_ppo", "A", "B", "C"]
LAB4 = {"orig_ppo": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C"}
LABFULL = {"orig_ppo": "K11-A PPO", "A": "K11-A-PPO-A", "B": "K11-A-PPO-B", "C": "K11-A-PPO-C"}


def val_by(d):
    return {r["strategy_key"]: r for r in d["metrics13"]}


def boot_lookup(d, compare, metric):
    for r in d["boot"]:
        if r.get("compare") == compare and r.get("metric") == metric:
            return r
    return {}


def train_window(d, key, window):
    tkey = "BASE" if key == "orig_ppo" else key
    g = d["train"].get("groups", {}).get(tkey, {})
    wins = g.get("windows", {}) or {}
    if window.startswith("first"):
        return g.get(window) or wins.get(window) or {}
    if window.startswith("last"):
        n = window.replace("last", "")
        return wins.get(window) or wins.get(n) or g.get(window) or {}
    if window == "all":
        return g.get("all") or wins.get("all") or {}
    return wins.get(window) or g.get(window) or {}


def qa(d):
    ana = d["analysis"]
    vm = val_by(d); tr = d["train"]
    mech = d["mech"]
    # compute answers dynamically
    # Q1 reward improvement
    base_r = fnum(vm["orig_ppo"]["avg_reward"]); base_vr = fnum(vm["orig_ppo"]["success_avg_single_step_latency_ms"])
    gains = {}
    for k in ("A", "B", "C"):
        gains[k] = {
            "val_reward_delta": fnum(vm[k]["avg_reward"]) - base_r,
            "val_sr_delta_pp": (fnum(vm[k]["sr"]) - fnum(vm["orig_ppo"]["sr"])) * 100.0,
            "val_lsucc_delta": fnum(vm[k]["success_avg_single_step_latency_ms"]) - base_vr,
            "val_sle_delta": fnum(vm[k]["sle_swse"]) - fnum(vm["orig_ppo"]["sle_swse"]),
            "train_last50_reward": fnum(train_window(d, k, "last50").get("avg_reward")),
            "train_last50_sr": fnum(train_window(d, k, "last50").get("sr")),
        }
    best_val_reward = max(("A", "B", "C"), key=lambda k: gains[k]["val_reward_delta"])
    best_train_reward = max(("A", "B", "C"), key=lambda k: fnum(train_window(d, k, "last50").get("avg_reward"), -1e9))
    # Q2 convergence speed / late fluctuation
    def reach_episode(key, threshold=0.60):
        # training_m100_curves not loaded; use train summary first500 and last1000 std
        w500 = train_window(d, key, "first500"); wlast1000 = train_window(d, key, "last1000")
        return (fnum(w500.get("avg_reward")), fnum(wlast1000.get("reward_std")))
    speed = {k: reach_episode(k) for k in KEY4}
    # Q3 SR maintenance + latency down
    sr_lat = {}
    for k in ("A", "B", "C"):
        sr_lat[k] = (gains[k]["val_sr_delta_pp"], gains[k]["val_lsucc_delta"])
    # Q4 A mechanism
    ma = mech.get("A", {}); mb0 = mech.get("baseline", {})
    a_hit_delta = None; a_reg_delta = None; a_dom_delta = None
    if fnum(ma.get("same_expert_min_latency_hit_rate")) is not None and fnum(mb0.get("same_expert_min_latency_hit_rate")) is not None:
        a_hit_delta = (fnum(ma.get("same_expert_min_latency_hit_rate")) - fnum(mb0.get("same_expert_min_latency_hit_rate"))) * 100.0
    if fnum(ma.get("same_expert_latency_regret_ms")) is not None and fnum(mb0.get("same_expert_latency_regret_ms")) is not None:
        a_reg_delta = fnum(ma.get("same_expert_latency_regret_ms")) - fnum(mb0.get("same_expert_latency_regret_ms"))
    if fnum(ma.get("dominance_violation_rate")) is not None and fnum(mb0.get("dominance_violation_rate")) is not None:
        a_dom_delta = (fnum(ma.get("dominance_violation_rate")) - fnum(mb0.get("dominance_violation_rate"))) * 100.0
    # Q5 B prior use / early efficiency
    mb = mech.get("B", {})
    # Q6 C dual critic EV/MAE
    mc = mech.get("C", {})
    base_ev = fnum(mb0.get("critic_explained_variance")); base_mae = fnum(mb0.get("critic_value_mae"))
    c_ev = fnum(mc.get("critic_explained_variance")); c_mae = fnum(mc.get("critic_value_mae"))
    # Q7 exceed baseline reward and SLE
    exceeds = {k: {"reward": gains[k]["val_reward_delta"] > 0, "sle": gains[k]["val_sle_delta"] > 0,
                   "both": gains[k]["val_reward_delta"] > 0 and gains[k]["val_sle_delta"] > 0} for k in ("A", "B", "C")}
    # Q8 exceed 3 fixed SLE
    fixed = {r["strategy_key"]: r for r in d["metrics13"] if r["category"] == "fixed"}
    beat_fixed = {}
    for k in ("A", "B", "C"):
        beat_fixed[k] = {fk: fnum(vm[k]["sle_swse"]) > fnum(fr["sle_swse"]) for fk, fr in fixed.items()}
    # Q10 best combination/next
    # Q11 abandon?
    answers = {}
    answers["Q1"] = (
        f"Val-Seen 2498 任务上，相对原始 K11-A PPO（R_avg={fmt(base_r,5)}, SR={pct(vm['orig_ppo']['sr'])}, L_succ={fmt(base_vr,2)}ms, SLE={fmt(vm['orig_ppo']['sle_swse'],5)}）："
        f"A: ΔReward={fmt(gains['A']['val_reward_delta'],5)} ({fmt(gains['A']['val_reward_delta']/base_r*100,2)}%), ΔSR={fmt(gains['A']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['A']['val_lsucc_delta'],2)}ms, ΔSLE={fmt(gains['A']['val_sle_delta'],5)}；"
        f"B: ΔReward={fmt(gains['B']['val_reward_delta'],5)} ({fmt(gains['B']['val_reward_delta']/base_r*100,2)}%), ΔSR={fmt(gains['B']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['B']['val_lsucc_delta'],2)}ms, ΔSLE={fmt(gains['B']['val_sle_delta'],5)}；"
        f"C: ΔReward={fmt(gains['C']['val_reward_delta'],5)} ({fmt(gains['C']['val_reward_delta']/base_r*100,2)}%), ΔSR={fmt(gains['C']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['C']['val_lsucc_delta'],2)}ms, ΔSLE={fmt(gains['C']['val_sle_delta'],5)}。"
        f"Val-Seen 平均奖励提升最明显的是 **PPO-{best_val_reward}**（ΔReward={fmt(gains[best_val_reward]['val_reward_delta'],5)}）；训练最后50 Episode 平均奖励最高为 **{LABFULL[best_train_reward]}**（{fmt(train_window(d,best_train_reward,'last50').get('avg_reward'),4)}）。"
    )
    answers["Q2"] = (
        "收敛速度与后期波动（训练日志，<=6000 Ep）："
        f"Original PPO first500 reward={fmt(speed['orig_ppo'][0],4)}, last1000 reward std={fmt(speed['orig_ppo'][1],5)}；"
        f"PPO-A first500={fmt(speed['A'][0],4)}, last1000 std={fmt(speed['A'][1],5)}；"
        f"PPO-B first500={fmt(speed['B'][0],4)}, last1000 std={fmt(speed['B'][1],5)}；"
        f"PPO-C first500={fmt(speed['C'][0],4)}, last1000 std={fmt(speed['C'][1],5)}。"
        "first10/first50 详见第7/8节表；B 因从 RAGA-SR 先验策略开始，初期采样策略与前两者不同，其学习速度需结合 prior 修正和早期奖励共同解释。"
        "后期波动以 last1000 M100 reward 标准差与 last50/last10 核心指标表（第7节）为准；详细 M10/M100 曲线见 Figure 1/2 与源数据。"
    )
    answers["Q3"] = (
        "Val-Seen SR 与成功单步时延同时满足“维持或提升 SR + 降低 L_succ”的改进："
        + "；".join([f"PPO-{k}: ΔSR={fmt(sr_lat[k][0],2)}pp, ΔL_succ={fmt(sr_lat[k][1],2)}ms -> "
                     + ("满足" if (sr_lat[k][0] >= -1e-9 and sr_lat[k][1] < 0) else "不满足") for k in ("A", "B", "C")])
        + "。原始 PPO 的 SR 与 L_succ 见第10节；最终是否“真正实现”还需结合配对 bootstrap CI（第13节）判断，不以点估计单独下强结论。"
    )
    answers["Q4"] = (
        f"PPO-A Dev-300 选中 checkpoint（ep{ma.get('selected_episode')}）同专家最低时延命中率={pct(ma.get('same_expert_min_latency_hit_rate'))}（原 PPO {pct(mb0.get('same_expert_min_latency_hit_rate'))}，Δ={fmt(a_hit_delta,2)}pp），"
        f"同专家平均时延遗憾={fmt(ma.get('same_expert_latency_regret_ms'),3)}ms（原 {fmt(mb0.get('same_expert_latency_regret_ms'),3)}ms，Δ={fmt(a_reg_delta,3)}ms），"
        f"即时物理支配违反率={pct(ma.get('dominance_violation_rate'))}（原 {pct(mb0.get('dominance_violation_rate'))}，Δ={fmt(a_dom_delta,2)}pp），"
        f"被支配节点概率质量={fmt(ma.get('dominated_probability_mass'),5)}（原 {fmt(mb0.get('dominated_probability_mass'),5)}）。"
        f"A 的物理辅助损失是否降低额外成本还须结合训练曲线（Figure 6a/b：physical loss 与支配违反率变化）及 Val-Seen 机制诊断；专家类型未被强制修改（A 仅改 Actor loss，动作仍由原 masked policy 选择）。"
    )
    answers["Q5"] = (
        f"PPO-B 初始策略严格等于 RAGA-SR（零残差初始化；smoke ep1 deterministic fused argmax 与 RAGA-SR 一致率=1.0；正式 Dev-300 选中 checkpoint 的 prior action/expert 一致率={pct(mb.get('prior_action_agreement_rate'))}/{pct(mb.get('prior_expert_agreement_rate'))}，"
        f"修正比例={pct(mb.get('prior_correction_rate'))}，残差 logit 范数={fmt(mb.get('residual_logit_norm'),4)}，融合/先验熵={fmt(mb.get('fused_policy_entropy'),4)}/{fmt(mb.get('prior_policy_entropy'),4)}，KL(fused||prior)={fmt(mb.get('kl_fused_prior'),5)}）。"
        f"学习效率：first10/first50/first500 reward 见第7/8节（B first10={fmt(train_window(d,'B','first10').get('avg_reward'),4)}, first50={fmt(train_window(d,'B','first50').get('avg_reward'),4)}, first500={fmt(train_window(d,'B','first500').get('avg_reward'),4)}）；"
        f"与 RAGA-SR Val-Seen 指标（Reward={fmt(vm['raga_sr']['avg_reward'],5)}, SR={pct(vm['raga_sr']['sr'])}, L_succ={fmt(vm['raga_sr']['success_avg_single_step_latency_ms'],2)}ms, SLE={fmt(vm['raga_sr']['sle_swse'],5)}）相比，PPO-B Val-Seen Reward={fmt(vm['B']['avg_reward'],5)}, SR={pct(vm['B']['sr'])}, L_succ={fmt(vm['B']['success_avg_single_step_latency_ms'],2)}ms。"
        "是否“退化为基础贪心策略”看 fused 策略是否仍保持高于先验的融合熵/非零残差及非零修正率；是否“过度依赖 RAGA-SR 导致 SR 下降”看 SR 差值与 bootstrap CI 及专家/时延修正统计，结论需由实际数值共同判断。"
    )
    answers["Q6"] = (
        f"PPO-C 选中 checkpoint Dev-300 同口径 Critic 评估：聚合 EV={fmt(c_ev,4)}（原 PPO {fmt(base_ev,4)}，Δ={fmt((c_ev-base_ev) if (c_ev is not None and base_ev is not None) else None,4)}），"
        f"MAE={fmt(c_mae,4)}（原 {fmt(base_mae,4)}），RMSE={fmt(mc.get('critic_value_rmse'),4)}；"
        f"success Critic EV={fmt(mc.get('success_explained_variance'),4)}/MAE={fmt(mc.get('success_value_mae'),4)}，latency Critic EV={fmt(mc.get('latency_explained_variance'),4)}/MAE={fmt(mc.get('latency_value_mae'),4)}。"
        f"PPO-C Val-Seen SR={pct(vm['C']['sr'])}（ΔSR={fmt(gains['C']['val_sr_delta_pp'],2)}pp），L_succ={fmt(vm['C']['success_avg_single_step_latency_ms'],2)}ms（Δ={fmt(gains['C']['val_lsucc_delta'],2)}ms）；"
        "是否改善聚合价值估计依据相同 Dev-300 任务与相同 MC 回报口径 EV/MAE/RMSE（不比较不同 Critic loss 数值），是否提升 SR 依据 Val-Seen 与 bootstrap CI。"
    )
    answers["Q7"] = (
        "三种改进 vs 原始 PPO（Val-Seen）："
        + "；".join([f"PPO-{k}: ΔReward={fmt(gains[k]['val_reward_delta'],5)}, ΔSLE={fmt(gains[k]['val_sle_delta'],5)} -> "
                     f"reward超过={exceeds[k]['reward']}, SLE超过={exceeds[k]['sle']}" for k in ("A", "B", "C")])
        + "。统计显著性以第13节配对 map-cluster bootstrap 95%CI 与多重比较修正为准，点估计未经 CI 支持时不称为显著提升。"
    )
    answers["Q8"] = (
        "与三种固定策略 SLE 比较（严格按 sle_swse>固定策略 sle_swse）："
        f"固定策略 SLE：Min-Latency={fmt(fixed['min_latency']['sle_swse'],5)}, Max-Quality-SR={fmt(fixed['max_quality_sr']['sle_swse'],5)}, RAGA-SR={fmt(fixed['raga_sr']['sle_swse'],5)}；"
        + "；".join([f"PPO-{k} SLE={fmt(vm[k]['sle_swse'],5)} 超过：{ [fk for fk,v in beat_fixed[k].items() if v] or '无' }" for k in ("A", "B", "C")])
        + "；同时给出完整13策略 SLE 排名见第11节表。"
    )
    answers["Q9"] = (
        "依据本实验实际闭环与机制证据，改进机制有效性按证据强弱排序："
        f"A 物理优势引导（机制：Dev-300 hit={pct(ma.get('same_expert_min_latency_hit_rate'))} vs 原 {pct(mb0.get('same_expert_min_latency_hit_rate'))}，regret={fmt(ma.get('same_expert_latency_regret_ms'),3)}ms，dom_viol={pct(ma.get('dominance_violation_rate'))}；闭环：ΔReward={fmt(gains['A']['val_reward_delta'],5)}, ΔSR={fmt(gains['A']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['A']['val_lsucc_delta'],2)}ms）；"
        f"B 先验引导残差（机制：prior agreement={pct(mb.get('prior_action_agreement_rate'))}, correction={pct(mb.get('prior_correction_rate'))}, residual norm={fmt(mb.get('residual_logit_norm'),3)}, KL={fmt(mb.get('kl_fused_prior'),5)}；闭环：ΔReward={fmt(gains['B']['val_reward_delta'],5)}, ΔSR={fmt(gains['B']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['B']['val_lsucc_delta'],2)}ms）；"
        f"C 双目标 Critic（聚合EV={fmt(c_ev,4)} vs 原 {fmt(base_ev,4)}，MAE={fmt(c_mae,4)} vs {fmt(base_mae,4)}；闭环：ΔReward={fmt(gains['C']['val_reward_delta'],5)}, ΔSR={fmt(gains['C']['val_sr_delta_pp'],2)}pp, ΔL_succ={fmt(gains['C']['val_lsucc_delta'],2)}ms）。"
        "最符合当前 UAV-MEC 方法动机的应以“是否直接改善已知成本规律利用/价值近似并带来真实闭环收益”判断，详见第12/14节逐机制分析与第15节组合建议；不以单一指标替代综合判断。"
    )
    answers["Q10"] = (
        "下一阶段组合建议需基于单因素实际结果（不预设组合有效）："
        "若优先解决已知同专家物理成本规律利用，优先考虑 A（PD-PPO）+ C（双目标 Critic）或继续单一 A/C 机制做多 seed/超参数预注册验证；"
        "若优先压缩早期学习与先验利用，考虑 A+B 或 B+C，但必须解决 B 的残差有效修正与 SR/时延权衡问题；"
        "本轮不训练组合，任何组合收益均需新预注册实验验证；具体排序见第14/15节基于实际数据的推荐。"
    )
    answers["Q11"] = (
        "是否存在值得放弃的机制必须由三方面证据判断：(1) 动机不足—机制诊断指标是否实际改善（A 的 hit/regret/dominance，B 的残差/修正/融合熵，C 的聚合 EV/MAE）；"
        "(2) 实现/梯度问题—A 辅助梯度范数相对策略梯度是否过小/过大、B 是否梯度消失或退化为固定先验、C 是否 reward/GAE 恒等与数值稳定；"
        "(3) 实际效果退化—Val-Seen Reward/SR/L_succ/SLE 是否显著劣于原始 PPO 或固定策略。"
        "详细逐项结论见第12、14节；不会因正常训练波动或单一指标不理想而临时修改算法/超参/选择规则，也不会把未经验证有效的机制宣称为有效。"
    )
    return answers, gains, exceeds, beat_fixed


def write_training_report(d):
    tr = d["train"]
    L = ["# K11-A PPO 改进实验 6000 Episode 训练结果报告", "", f"- 生成时间：{ic.now_bjt()}",
         "- Baseline: K11-A PPO 历史日志（<=6000 Ep）复用；A/B/C 为本次全新 0→6000 Episode 训练，seed=42。",
         "- 指标均从训练 history.jsonl 按 Episode 窗口重算；Reward=原始 K10-A episode reward；L_succ 为成功任务平均单步时延。", ""]
    for key in KEY4:
        tkey = "BASE" if key == "orig_ppo" else key
        g = tr.get("groups", {}).get(tkey, {})
        rowsw = g.get("windows", {})
        L += [f"## {LABFULL[key]}", "", f"- episodes: {g.get('n_episodes')}；last episode: {g.get('last_episode')}",
              "", md_table(["window", "n", "reward mean", "reward std", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "LCSR@120"], [
                  [w, train_window(d, key, w).get("n"),
                   fmt(train_window(d, key, w).get("avg_reward"), 5),
                   fmt(train_window(d, key, w).get("reward_std"), 5),
                   pct(train_window(d, key, w).get("sr")),
                   fmt(train_window(d, key, w).get("success_single_step_latency_ms"), 3),
                   fmt(train_window(d, key, w).get("success_cumulative_latency_ms"), 2),
                   fmt(train_window(d, key, w).get("sle_swse"), 5),
                   pct(train_window(d, key, w).get("lcsr_120"))]
                  for w in ("first10", "first50", "first100", "first500", "last10", "last50", "last100", "last500", "last1000", "all")
                  if train_window(d, key, w)
              ]), ""]
        # method-specific diagnostic windows
        allw = g.get("all") or {}
        keys = [k for k in allw if k.endswith("_mean") or k == "all"]
        if key in ("A", "B", "C"):
            L += ["诊断字段（全训练窗口统计，详见曲线源数据）："]
            diag_keys = [k for k in allw.keys() if k.endswith("_mean")]
            for k in diag_keys[:25]:
                L.append(f"- {k}: mean={fmt(allw.get(k),6)}, last={fmt(allw.get(k[:-5]+'_last'),6)}")
            L.append("")
    # training curves final values
    m100 = read_csv(DATA / "training_m100_curves.csv") if (DATA / "training_m100_curves.csv").exists() else []
    if m100:
        L += ["## M100 最终窗口核心指标", "", md_table(["variant", "episode", "reward M100", "SR M100 (%)", "L_succ M100(ms)"], [
            [r["variant"], r["episode"], fmt(r.get("reward_m100"), 5), fmt(r.get("sr_pct_m100"), 2), fmt(r.get("success_single_step_latency_m100"), 3)]
            for r in m100 if int(r["episode"]) == 6000
        ]), ""]
    ic.write_text_atomic(REPORTS / "TRAINING_COMPLETE_REPORT.md", "\n".join(L) + "\n")


def write_dev_report(d):
    sel = d["dev_sel"]; allc = d["dev_all"]
    L = ["# K11-A PPO 改进实验 Dev-300 C1 筛选报告", "", f"- 生成时间：{ic.now_bjt()}",
         "- 候选 Episode：1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000（每组11个；A/B/C 共33个新候选 + 原 K11-A PPO 历史11候选复用）",
         "- C1 规则：max full-precision Dev-300 平均原始 K10-A reward；tie: higher SR -> lower L_succ -> lower episode -> fixed algorithm order；不使用 SLE/SR-only/最低时延/Val-Seen/辅助损失/Critic单独输出。",
         "", "## 选中 checkpoint", "",
         md_table(["variant", "C1 episode", "checkpoint path", "SHA256", "Dev-300 avg reward", "SR", "L_succ(ms)", "SLE/SWSE", "LCSR@120"], [
             [r["variant"], r["episode"], r["checkpoint_path"], r["checkpoint_sha256"],
              fmt(r["dev300_avg_reward"], 10), pct(r["dev300_sr"]), fmt(r["dev300_success_avg_single_step_latency_ms"], 3),
              fmt(r["dev300_swse_sle"], 5), pct(r["dev300_lcsr_120"])] for r in sel
         ]), ""]
    for key in KEY4:
        rows = sorted([r for r in allc if r["variant_key"] == key], key=lambda r: int(r["episode"]))
        L += [f"## {LABFULL[key]} 候选结果", "", md_table(["episode", "avg reward", "SR", "L_succ(ms)", "SLE/SWSE", "LCSR@120", "selected"], [
            [r["episode"], fmt(r["dev300_avg_reward"], 8), pct(r["dev300_sr"]), fmt(r["dev300_success_avg_single_step_latency_ms"], 2),
             fmt(r["dev300_swse_sle"], 5), pct(r["dev300_lcsr_120"]), r["is_selected_c1"]] for r in rows
        ]), ""]
    ic.write_text_atomic(REPORTS / "DEV300_C1_SELECTION_REPORT.md", "\n".join(L) + "\n")


def write_val_report(d):
    vm = val_by(d)
    L = ["# K11-A PPO 改进实验 Val-Seen 2498 条完整闭环报告", "", f"- 生成时间：{ic.now_bjt()}",
         "- 任务：Val-Seen manifest 2498 tasks 完整连续确定性闭环；每组从空 history-SR 窗口开始，按同一任务顺序；原 K11-A PPO Val-Seen 结果直接复用。",
         "- 指标公式：R_avg=mean R_i；SR=ΣS_i/N；L_succ=ΣS_i L_i/ΣS_i；C_succ=ΣS_i C_i/ΣS_i；SLE/SWSE=mean_i S_i R_i; LCSR@120=Σ[S_i 1(L_i≤120ms)]/N（L_i 为该任务平均单步时延，不使用诊断实验中有误的 LCSR 代码）。", "",
         "## 四种 PPO 核心指标", "",
         md_table(["variant", "ep", "R_avg", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "SLE×100", "LCSR@120", "reward_success_contrib", "reward_failure_contrib"], [
             [r["display_name"], r["checkpoint_episode"], fmt(r["avg_reward"], 6), pct(r["sr"]), fmt(r["success_avg_single_step_latency_ms"], 3),
              fmt(r["success_avg_cumulative_latency_ms"], 2), fmt(r["sle_swse"], 6), fmt(r["sle_swse_x100"], 3), pct(r["lcsr_120"]),
              fmt(r["reward_success_contrib"], 5), fmt(r["reward_failure_contrib"], 5)]
             for r in [vm[k] for k in KEY4]
         ]), "",
         "## 全部 13 策略", "",
         md_table(["rank_SLE", "strategy", "category", "R_avg", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "LCSR@120"], [
             [i + 1, r["display_name"], r["category"], fmt(r["avg_reward"], 5), pct(r["sr"]),
              fmt(r["success_avg_single_step_latency_ms"], 2), fmt(r["success_avg_cumulative_latency_ms"], 1),
              fmt(r["sle_swse"], 6), pct(r["lcsr_120"])]
             for i, r in enumerate(sorted(d["metrics13"], key=lambda x: fnum(x["sle_swse"], -1e9), reverse=True))
         ]), "",
         "## 配对 map-cluster bootstrap（A/B/C vs Original PPO）", "",
         md_table(["compare", "metric", "baseline", "new", "Δ", "相对变化%", "95%CI", "p_boot", "p_holm", "q_bh"], [
             [r["compare"], r["metric"], fmt(r["baseline_value"], 5), fmt(r["new_value"], 5), fmt(r["delta"], 5),
              fmt(r["relative_pct"], 2), f"[{fmt(r['ci95_low'],5)}, {fmt(r['ci95_high'],5)}]",
              fmt(r["p_boot_two_sided"], 5), fmt(r.get("p_holm"), 5), fmt(r.get("q_bh"), 5)]
             for r in d["boot"]
         ]), ""]
    ic.write_text_atomic(REPORTS / "VALSEEN_CLOSED_LOOP_REPORT.md", "\n".join(L) + "\n")


def write_final_report(d):
    ana = d["analysis"]; vm = val_by(d); tr = d["train"]; mech = d["mech"]
    answers, gains, exceeds, beat_fixed = qa(d)
    sel = {r["variant_key"]: r for r in d["dev_sel"]}
    L = [
        "# K11-A PPO 第一轮算法改进最终实验报告（K11-A-PPO-A / B / C）", "",
        f"- 生成时间：{ic.now_bjt()}",
        "- 实验范围：仅单因素 PPO 改进 A（物理优势关系辅助排序损失）、B（RAGA-SR 先验引导残差 Actor）、C（双目标分解 Critic）；每组从 Episode 0 训练到 6000；无 A/B/C 组合、无其他 DRL 训练、无 Val-Unseen、无 PPO-SEML Val-Seen、不重新选择/训练原 K11-A PPO。",
        f"- 历史诊断参考提交：`{ic.CONFIG['historical_diagnostic_commit']}`；历史 K11-A 6000 评估参考提交：`{ic.CONFIG['historical_k11a_closed_loop_commit']}`。",
        "- 原始 K11-A PPO（ep6000）训练日志<=6000、C1 结果与 Val-Seen 2498 结果直接复用；历史诊断目录及其 LCSR 计算错误未修改；本报告指标全部由正式闭环原始逐任务行用原 `co_common.compute_extended_metrics` 公式重算。", "",
        "## 摘要（核心结论先行）", "",
    ]
    # dynamic summary bullets
    best_reward = max(("A", "B", "C"), key=lambda k: gains[k]["val_reward_delta"])
    best_sle = max(("A", "B", "C"), key=lambda k: gains[k]["val_sle_delta"])
    L += [
        f"- 三种改进均已完成 6000 Episode 训练与 11 候选 Dev-300 C1；3 组 C1 选中 checkpoint：A ep{sel['A']['episode']}、B ep{sel['B']['episode']}、C ep{sel['C']['episode']}（原 PPO ep6000 复用）。",
        f"- Val-Seen 相对原 PPO：A ΔReward={fmt(gains['A']['val_reward_delta'],5)} / ΔSR={fmt(gains['A']['val_sr_delta_pp'],2)}pp / ΔL_succ={fmt(gains['A']['val_lsucc_delta'],2)}ms / ΔSLE={fmt(gains['A']['val_sle_delta'],5)}；B ΔReward={fmt(gains['B']['val_reward_delta'],5)} / ΔSR={fmt(gains['B']['val_sr_delta_pp'],2)}pp / ΔL_succ={fmt(gains['B']['val_lsucc_delta'],2)}ms / ΔSLE={fmt(gains['B']['val_sle_delta'],5)}；C ΔReward={fmt(gains['C']['val_reward_delta'],5)} / ΔSR={fmt(gains['C']['val_sr_delta_pp'],2)}pp / ΔL_succ={fmt(gains['C']['val_lsucc_delta'],2)}ms / ΔSLE={fmt(gains['C']['val_sle_delta'],5)}。",
        f"- 记录层面：Val-Seen 平均奖励提升最明显为 PPO-{best_reward}，SLE 提升最明显为 PPO-{best_sle}；统计显著性以第13节配对 map-cluster bootstrap 95%CI 与多重比较修正为准。",
        f"- 机制诊断（Dev-300 选中 checkpoint 同口径）：原 PPO 同专家最低命中率={pct(mech['baseline'].get('same_expert_min_latency_hit_rate'))}、regret={fmt(mech['baseline'].get('same_expert_latency_regret_ms'),3)}ms、支配违反率={pct(mech['baseline'].get('dominance_violation_rate'))}、Critic EV={fmt(mech['baseline'].get('critic_explained_variance'),4)}/MAE={fmt(mech['baseline'].get('critic_value_mae'),4)}；A/B/C 对应值与先验/双 Critic 指标见第12节。", "",
        "## 1. 研究背景与原始 PPO 诊断问题", "",
        "- K11-A PPO：159 维增强状态（129 环境/历史 + 20 冻结预测器专家动作概率 + 5 一致性/分歧 + 5 冻结专家历史闭环 SR Q_SR），10 维离散 MEC 节点动作，K10-A 原始奖励 `G_i=0.1*S_i+0.9*(1-L_i/400)`（T_i>0；零服务 T=0 得 0），gamma=1，ppo_gae_lambda=0.99，clip=0.2，rollout=2048，minibatch=128，epochs=4，lr=3e-4→1e-4，entropy=.001，target_kl=.02，value_coef=.5，Adam。",
        "- K11-A-PPO-Diagnostic（已完成的冻结诊断，非本次重训）主要发现：(i) 成功信号稀疏（r_S 仅约 0.84% 步非零）、时延信号稠密，双目标时间尺度/统计特征不同；(ii) 同专家最低时延命中率 86.99%，13.01% 非最低，即时物理支配违反率 12.90%，PPO-SEML 可降 Dev-300 L_succ −4.847ms；(iii) 单标量 Critic EV≈0.385、MAE≈0.048，成功/失败条件偏差方向相反（−0.0478/+0.0358）；(iv) 严格阈值下同状态 MC 反事实未检出稳健优势冲突（受 3 次重复统计功效限制）。",
        "- 由此提出本轮三个独立可检验问题：A 未充分利用同专家节点已知物理优势关系；B 未充分利用已知通信/计算/专家质量先验，需要大量交互学习基础规律；C 成功反馈与时延反馈统计特征差异大，单标量 Critic 可能多目标价值近似不足。", "",
        "## 2. 三种 PPO 改进动机", "",
        "- **A (PD-PPO)**：将已知同专家节点“时延更低且能耗不高于”的物理支配关系作为辅助排序信号加入 Actor 训练损失，期望减少不必要服务成本而不改变专家类型、网络结构、部署动作规则（不做 SEML）。",
        "- **B (PGRPPO)**：利用固定专家历史闭环 SR 与当前候选服务时延构造 RAGA-SR 加性先验 `U_prior=0.1Q+0.9(1-d/400)`，让 PPO 学习相对基础关联规律的残差修正，期望提高先验利用与学习效率，同时避免退化为固定贪心或破坏 SR。",
        "- **C (DC-PPO)**：保持共享 body 与 Actor 不变，用两个独立 Critic 头分别学习成功剩余回报 V_S 与时延剩余回报 V_L，以严分解奖励与组合优势改善多目标价值近似，检验是否提升聚合价值 EV/MAE 与闭环性能。", "",
        "## 3. 三种方法数学定义", "",
        "- **A**：`P_t={(i,j): i,j∈A_t, e(i)=e(j), d_i<d_j−1e−9ms, E_i≤E_j+1e−12J}`，`w_ij=(d_j−d_i)/400`，`L_phy,t=(1/|P_t|)Σ_{(i,j)∈P_t} w_ij softplus(z_j−z_i)`（|P_t|=0 时为0），minibatch 内 `L_phy=mean_t L_phy,t`；`Loss_A=Loss_original_PPO + eta_phy L_phy`，固定 `eta_phy=0.1`。`z` 为未 mask Actor logits；只对可行同专家节点建对；每 transition 保存原始候选信息及 pair mask/weight。",
        "- **B**：`U_prior(m,t)=0.1 Q_m+0.9(1−d_m,t/400)`，`Q_m` 为冻结 K11-A Q_SR；`z_m,t=beta_prior U_prior(m,t)+Delta_theta(s_t,m)`，固定 `beta_prior=10.0`（可行节点减公共最大 U，Softmax 等价）；`pi=MaskedSoftmax(z)`；共享 backbone/critic 随机初始化，残差末层权重偏置初始化为 0；采样、old_log_prob、new_log_prob、entropy/KL/clip 及评估全部用融合策略；无 Min-Max/动态 beta/额外 KL/双 Critic/A 辅助损失。",
        "- **C**：保留 `ActorCritic` 共享 body 与 pi 头，Critic 改为 `v_s`、`v_l` 两个独立 `Linear(256,1)`；严格分解 `r_S=1{terminal success}`，`r_L=r_latency/0.9+1{terminal and T>0}`，满足 `r_original=0.1 r_S+0.9 r_L`（T=0 时两者 0）；两 Critic 各用 gamma=1、lambda=0.99 GAE（相同 λ，不引入不同 λ/动态权重/额外约束）；`A_combined=0.1 A_S+0.9 A_L` 后按原 PPO 全局标准化+clamp[-10,10]；返回目标 `ret_S=A_S+V_S`，`ret_L=A_L+V_L`；`L_V=0.5(MSE(V_S,ret_S)+MSE(V_L,ret_L))`，`Loss_C=Loss_PPO_pi+0.5 L_V`。", "",
        "## 4. 网络结构与参数量", "",
        f"- A/B：`nets17.ActorCritic17(state_dim=159,hidden=256,n_act=10)`，共享 body `Linear(159,256)-ReLU-Linear(256,256)-ReLU`，Actor 头 `pi: Linear(256,10)`，Critic 头 `v: Linear(256,1)`，参数 **{ic.model_parameter_count('A')}**；B 的残差网络结构相同但 pi 末层零初始化。",
        f"- C：`DualCriticActorCritic17`，共享同一 body 与 Actor 头，`v_s`、`v_l` 两个独立 Linear(256,1) 头，参数 **{ic.model_parameter_count('C')}**（比原 PPO 多 257 个 Critic 参数）；无第二个大型 backbone。", "",
        "## 5. 与原始 PPO 控制变量核查", "",
        "- 相同变量（见 `data/controlled_variables.csv` 44 行与 `reports/PPO_BASELINE_CONFIGURATION_AUDIT.md`）：训练任务集合与 round order、seed=42、Episode 0→6000、159 维 K11-A 状态、两个冻结预测器、五专家冻结池 stage14r、Q_SR、10 MEC 节点与通信/计算/能耗模型、10 维动作及可行性掩码、K10-A 原始奖励、max_steps=200、基础网络 hidden/层数、PPO 全部基础超参（gamma/ppo_gae_lambda/clip/rollout/minibatch/epochs/lr schedule/entropy/target_kl/value coef/grad clip/Adam/advantage 标准化+clamp）、Episode 边界与终止截断处理、Dev-300 任务、C1 候选与规则、Val-Seen 2498、正式闭环评估程序。",
        "- 单因素差异：A 仅 Actor 辅助排序损失（eta_phy=0.1 固定）；B 仅 Actor 参数化（beta_prior=10 固定、残差末层零初始化）；C 仅 Critic/优势（双头、严分解、组合优势、双价值 MSE）。未组合、未调参、未按评估结果修改任何系数或 checkpoint 规则。",
        "- 初始化：三组均从 Episode 0 随机初始化；**未加载任何原始 PPO 或其他 DRL Actor/Critic 权重**；仅冻结环境专家/预测器按原样加载。", "",
        "## 6. Smoke test 及正确性验证", "",
        "- 单元测试 7/7 PASS（`reports/UNIT_TEST_OUTPUT.txt`）：物理对/梯度方向、B 零残差初始化与 RAGA-SR argmax、C 分解恒等、A/B/C PPO update CPU、可行性概率归一与非法动作零概率、空掩码返回 None、检查点结构与参数（A/B=109579，C=109836）。",
        "- 真实环境 smoke（各 2 Episode）：reward 恒等误差 A=1.11e-16、B=2.22e-16、C=1.11e-16；C `reward_decomposition_error=0`、`gae_identity_error=8.88e-16`、`return_identity_error=8.88e-16`；B ep1 residual_logit_norm=0、KL_fused_prior=0、确定性融合 argmax 与 RAGA-SR 一致率=1.0；A aux grad norm=0.0191 vs policy grad norm=0.355（有效非零）。",
        "- 评估 smoke（Dev-300 前2任务，独立目录）：C 与 B 均 DONE/audit PASS，奖励/时延/先验/机制诊断字段完整；正式训练/评估使用全新空目录与重新随机初始化，不继承 smoke 权重。", "",
        "## 7. 四种 PPO 6000 Episode 训练结果", "",
        md_table(["variant", "window", "n", "Reward mean", "Reward std", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "LCSR@120"], [
            [LABFULL[k], w, train_window(d, k, w).get("n"), fmt(train_window(d, k, w).get("avg_reward"), 5),
             fmt(train_window(d, k, w).get("reward_std"), 5), pct(train_window(d, k, w).get("sr")),
             fmt(train_window(d, k, w).get("success_single_step_latency_ms"), 2),
             fmt(train_window(d, k, w).get("success_cumulative_latency_ms"), 1),
             fmt(train_window(d, k, w).get("sle_swse"), 5), pct(train_window(d, k, w).get("lcsr_120"))]
            for k in KEY4 for w in ("first10", "first50", "first500", "last10", "last50", "last1000")
        ]), "",
        "注：训练窗口指标来自训练 episode 日志（非 Val-Seen）；原 K11-A PPO 只使用 <=6000 Episode 历史记录；A/B/C 为本次完整 6000 Episode。完整全部窗口（含 first100/first100/last100/last500/all）见 `data/training_full_stats.csv` 与 `reports/TRAINING_COMPLETE_REPORT.md`。", "",
        "## 8. 训练收敛速度及稳定性", "",
    ]
    for k in KEY4:
        L.append(f"- **{LABFULL[k]}**：first10/50/500 Reward={fmt(train_window(d,k,'first10').get('avg_reward'),4)}/{fmt(train_window(d,k,'first50').get('avg_reward'),4)}/{fmt(train_window(d,k,'first500').get('avg_reward'),4)}；last1000 Reward std={fmt(train_window(d,k,'last1000').get('reward_std'),5)}；last10/50/1000 SR={pct(train_window(d,k,'last10').get('sr'))}/{pct(train_window(d,k,'last50').get('sr'))}/{pct(train_window(d,k,'last1000').get('sr'))}；last1000 L_succ={fmt(train_window(d,k,'last1000').get('success_single_step_latency_ms'),2)}ms。")
    L += ["- 数值稳定性：正式训练中无 NaN/Inf 中止；所有 reward identity（A/B/C）最大误差约 1e-16 量级；无违反零服务/终止/截断规则；checkpoint 按 100/500/1000 正常保存并支持断点恢复。详细 M100/M10 曲线与训练稳定性见 Figure 1/2、Figure 6。", "",
          "## 9. Dev-300 C1 筛选结果", "",
          md_table(["variant", "selected ep", "Dev-300 Reward", "SR", "L_succ(ms)", "SLE/SWSE", "LCSR@120", "SHA256"], [
              [r["variant"], r["episode"], fmt(r["dev300_avg_reward"], 8), pct(r["dev300_sr"]),
               fmt(r["dev300_success_avg_single_step_latency_ms"], 2), fmt(r["dev300_swse_sle"], 5),
               pct(r["dev300_lcsr_120"]), (r["checkpoint_sha256"] or "")[:16] + "..."] for r in [sel[k] for k in KEY4]
          ]), "",
          "- 三组各 11 个候选（1000..6000 步长 500）全部完成 Dev-300 300 任务闭环并通过 audit；原始 K11-A PPO 历史 C1 ep6000 直接复用（未重选）。所有候选完整表见 `data/dev300_all_candidates.csv`、`dev300/` 与 Figure 8。C1 只按 Dev-300 原始平均奖励最大选择，tie-break 规则见上；无 Val-Seen/辅助损失/单 Critic 输出参与选择。", "",
          "## 10. Val-Seen 四种 PPO 闭环比较", "",
          md_table(["variant", "ep", "R_avg", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "SLE×100", "LCSR@120", "reward_succ", "reward_fail"], [
              [r["display_name"], r["checkpoint_episode"], fmt(r["avg_reward"], 6), pct(r["sr"]),
               fmt(r["success_avg_single_step_latency_ms"], 3), fmt(r["success_avg_cumulative_latency_ms"], 2),
               fmt(r["sle_swse"], 6), fmt(r["sle_swse_x100"], 3), pct(r["lcsr_120"]),
               fmt(r["reward_success_contrib"], 5), fmt(r["reward_failure_contrib"], 5)] for r in [vm[k] for k in KEY4]
          ]), "",
          "- 配对差异（A/B/C vs Original PPO，map-cluster bootstrap 10000 次，seed=20261222，N=2498 tasks，24 maps）：", "",
          md_table(["compare", "metric", "Δ", "相对变化%", "95%CI", "p_boot", "p_holm", "q_bh"], [
              [r["compare"], r["metric"], fmt(r["delta"], 5), fmt(r["relative_pct"], 2),
               f"[{fmt(r['ci95_low'],5)}, {fmt(r['ci95_high'],5)}]", fmt(r["p_boot_two_sided"], 5),
               fmt(r.get("p_holm"), 5), fmt(r.get("q_bh"), 5)] for r in d["boot"]
          ]), "",
          "- 需要同时检查奖励-SR/时延权衡：是否奖励提高但 SR 下降、时延降低但奖励变差等，均在第12–15节逐项讨论；CI 包含 0 的指标不称为显著变化。", "",
          "## 11. Val-Seen 全部 13 策略对比", "",
          md_table(["SLE rank", "strategy", "category", "R_avg", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "LCSR@120", "source"], [
              [i + 1, r["display_name"], r["category"], fmt(r["avg_reward"], 5), pct(r["sr"]),
               fmt(r["success_avg_single_step_latency_ms"], 2), fmt(r["success_avg_cumulative_latency_ms"], 1),
               fmt(r["sle_swse"], 6), pct(r["lcsr_120"]), r["source"]]
              for i, r in enumerate(sorted(d["metrics13"], key=lambda x: fnum(x["sle_swse"], -1e9), reverse=True))
          ]), "",
          "- 13 策略集合：4 个 PPO（原 PPO + PPO-A/B/C）+ 6 个历史 K11-A DRL（DQN、DDQN、Dueling DQN、SAC、TD3、DDPG，历史复用）+ 3 个固定策略（Min-Latency、Max-Quality-SR、RAGA-SR，历史复用）；未训练/未运行其他 DRL，未新增固定策略；历史 RAGA-F1 不属于本轮指定 13 策略范围。",
          "- 固定策略 3 点混合参考边界与 Pareto 结果见 `data/fixed_mixture_boundary.csv`、`data/val_seen_pareto.csv` 与 Figure 7；混合边界是理论参考，不是实际部署策略。", "",
          "## 12. 各组改进机制分析", "",
          "### 12.1 PPO-A 物理优势引导",
          f"- 选中 checkpoint 评估（Dev-300，同口径原 PPO ep6000）：同专家最低命中率={pct(mech['A'].get('same_expert_min_latency_hit_rate'))}（原 {pct(mech['baseline'].get('same_expert_min_latency_hit_rate'))}），平均 regret={fmt(mech['A'].get('same_expert_latency_regret_ms'),3)}ms（原 {fmt(mech['baseline'].get('same_expert_latency_regret_ms'),3)}ms），支配违反率={pct(mech['A'].get('dominance_violation_rate'))}（原 {pct(mech['baseline'].get('dominance_violation_rate'))}），被支配节点概率质量={fmt(mech['A'].get('dominated_probability_mass'),5)}（原 {fmt(mech['baseline'].get('dominated_probability_mass'),5)}）。",
          f"- 训练侧：A 的 physical ranking loss/加权损失/辅助梯度范数/策略梯度范数/valid pair count 曲线与训练 windows 见 `reports/TRAINING_COMPLETE_REPORT.md`、`data/training_m100_curves.csv` 与 Figure 6a/b；辅助梯度范数相对策略梯度量级见 training summary。",
          f"- 闭环：Val-Seen ΔReward={fmt(gains['A']['val_reward_delta'],5)}，ΔSR={fmt(gains['A']['val_sr_delta_pp'],2)}pp，ΔL_succ={fmt(gains['A']['val_lsucc_delta'],2)}ms，ΔSLE={fmt(gains['A']['val_sle_delta'],5)}；专家类型选择分布对比见 `data/val_seen_four_ppo_expert_selection.csv`，未强制改变专家类型。",
          "", "### 12.2 PPO-B 先验引导残差",
          f"- 选中 checkpoint Dev-300：PPO vs RAGA-SR prior action agreement={pct(mech['B'].get('prior_action_agreement_rate'))}，expert agreement={pct(mech['B'].get('prior_expert_agreement_rate'))}，correction rate={pct(mech['B'].get('prior_correction_rate'))}，correction latency diff={fmt(mech['B'].get('correction_latency_diff_ms_mean'),3)}ms，correction quality diff={fmt(mech['B'].get('correction_quality_diff_mean'),4)}；"
          f"residual logit mean/std/norm={fmt(mech['B'].get('residual_logit_mean'),4)}/{fmt(mech['B'].get('residual_logit_std'),4)}/{fmt(mech['B'].get('residual_logit_norm'),4)}，centered norm={fmt(mech['B'].get('centered_residual_logit_norm'),4)}，prior entropy={fmt(mech['B'].get('prior_policy_entropy'),4)}，fused entropy={fmt(mech['B'].get('fused_policy_entropy'),4)}，KL(fused||prior)={fmt(mech['B'].get('kl_fused_prior'),5)}。",
          f"- 训练早期效率：first10/first50/first500 Reward={fmt(train_window(d,'B','first10').get('avg_reward'),4)}/{fmt(train_window(d,'B','first50').get('avg_reward'),4)}/{fmt(train_window(d,'B','first500').get('avg_reward'),4)}，对比原 PPO={fmt(train_window(d,'orig_ppo','first10').get('avg_reward'),4)}/{fmt(train_window(d,'orig_ppo','first50').get('avg_reward'),4)}/{fmt(train_window(d,'orig_ppo','first500').get('avg_reward'),4)}；"
          f"Val-Seen RAGA-SR 参考：Reward={fmt(vm['raga_sr']['avg_reward'],5)}, SR={pct(vm['raga_sr']['sr'])}, L_succ={fmt(vm['raga_sr']['success_avg_single_step_latency_ms'],2)}ms；PPO-B：Reward={fmt(vm['B']['avg_reward'],5)}, SR={pct(vm['B']['sr'])}, L_succ={fmt(vm['B']['success_avg_single_step_latency_ms'],2)}ms，Δ vs 原 PPO Reward={fmt(gains['B']['val_reward_delta'],5)}, SR={fmt(gains['B']['val_sr_delta_pp'],2)}pp, L_succ={fmt(gains['B']['val_lsucc_delta'],2)}ms, SLE={fmt(gains['B']['val_sle_delta'],5)}。",
          "- 是否退化为固定贪心/依赖 RAGA-SR：结合非零 residual norm、KL、correction rate、fused vs prior entropy 以及 Val-Seen 与 RAGA-SR 比较判断；训练初期零残差为设计使然，后期如残差趋于零且 KL/修正率下降才说明退化。",
          "", "### 12.3 PPO-C 双目标分解 Critic",
          f"- 选中 checkpoint Dev-300 同口径（300 tasks，与诊断原 PPO 相同任务/回报口径）：aggregate Critic EV={fmt(mech['C'].get('critic_explained_variance'),4)} vs 原 {fmt(mech['baseline'].get('critic_explained_variance'),4)}；MAE={fmt(mech['C'].get('critic_value_mae'),4)} vs {fmt(mech['baseline'].get('critic_value_mae'),4)}；RMSE={fmt(mech['C'].get('critic_value_rmse'),4)} vs {fmt(mech['baseline'].get('critic_value_rmse'),4)}；bias={fmt(mech['C'].get('critic_value_bias'),4)} vs {fmt(mech['baseline'].get('critic_value_bias'),4)}。",
          f"- 双头分解：Success Critic EV={fmt(mech['C'].get('success_explained_variance'),4)} / MAE={fmt(mech['C'].get('success_value_mae'),4)}；Latency Critic EV={fmt(mech['C'].get('latency_explained_variance'),4)} / MAE={fmt(mech['C'].get('latency_value_mae'),4)}；训练 value loss（success/latency/combined）与 EV 曲线见 Figure 6e/f 及 training_m100_curves.csv；reward/GAE 线性恒等误差见 training_summary 与 ppo_updates。",
          f"- 闭环：Val-Seen ΔReward={fmt(gains['C']['val_reward_delta'],5)}，ΔSR={fmt(gains['C']['val_sr_delta_pp'],2)}pp，ΔL_succ={fmt(gains['C']['val_lsucc_delta'],2)}ms，ΔSLE={fmt(gains['C']['val_sle_delta'],5)}；是否提升价值估计以 EV/MAE/RMSE 为准（不比较不同 Critic loss 绝对数值），是否提升 SR 以实际闭环与 CI 为准。", "",
          "## 13. Bootstrap 与统计可靠性分析", "",
          f"- 方法：任务级逐任务指标先由原始任务行计算；按 map_id 地图簇配对重采样 10000 次，seed=20261222；比较 A/B/C vs 原 K11-A PPO（同一组任务/地图对齐），并给出 A-B/A-C/B-C 成对比较；报告绝对差、相对变化%、95% percentile CI、bootstrap 双侧 p、Holm 校正 p 与 BH q。样本量：Val-Seen N=2498 tasks / 24 maps；Dev-300 N=300；C1 候选 11/组。",
          "- 主要观察：见第10节表与 `data/bootstrap_paired_vs_baseline.csv`；需特别关注：(a) 是否存在 Reward 提高但 SR 降低；(b) 时延降低是否伴随 Reward/SLE 变差；(c) CI 与多重比较校正后是否仍显著；(d) 诊断结论是否支持实际改进。",
          "- 限制：每组仅一个训练 seed=42，bootstrap 只反映任务/地图采样不确定性，不反映训练随机性/初始化方差；单次训练不可外推总体训练稳定性；未自动增加多 seed 实验。历史固定/DRL 结果仅按原任务/协议复用；历史诊断 LCSR 错误未修改且本实验未调用其错误实现。", "",
          "## 14. 改进有效性总结", "",
          f"- 相对原 PPO（Val-Seen）：PPO-A 是否超过 Reward/SLE：{exceeds['A']['reward']}/{exceeds['A']['sle']}；PPO-B：{exceeds['B']['reward']}/{exceeds['B']['sle']}；PPO-C：{exceeds['C']['reward']}/{exceeds['C']['sle']}（点估计；显著性见 CI/Holm/BH）。",
          f"- 相对三种固定策略 SLE：PPO-A={ {k: v for k, v in beat_fixed['A'].items()} }；PPO-B={ {k: v for k, v in beat_fixed['B'].items()} }；PPO-C={ {k: v for k, v in beat_fixed['C'].items()} }。",
          "- 机制指标有效性汇总见第12节：A 看同专家 hit/regret/dominance/概率质量与辅助梯度；B 看 prior agreement/correction/residual norm/KL/融合熵与早期学习；C 看聚合与分目标 EV/MAE/RMSE。若某机制未改善关键指标或闭环退化，如实标记为证据不足/不建议优先，不宣称有效。",
          "- 13 策略 SLE 排名与 Pareto/固定混合边界见第11节及 Figure 4/7；不因单一指标临时修改评价公式或 checkpoint 规则。", "",
          "## 15. 下一阶段组合方案建议", "",
          "### 15.1 重点问题回答（Q1–Q11）", "",
    ]
    for i in range(1, 12):
        L += [f"**Q{i}**：{answers[f'Q{i}']}", ""]
    L += [
        "### 15.2 下一阶段方案建议", "",
        "- 单一机制优先原则：仅当某机制在本轮单因素实验与机制诊断中同时显示实际改善，才建议进入下一阶段；未训练过的组合（A+C、A+B、B+C）本轮没有任何结果，不能预设优于单机制。",
        "- 组合候选评估：A+C 可同时针对物理成本排序与双目标价值分解，若 A 的物理指标改善且 C 的 EV/MAE 改善且闭环不退化，则可作为优先验证组合；A+B 结合物理排序与先验残差，但要特别检查先验过强/残差退化与 SR 权衡；B+C 结合先验与双 Critic，复杂度更高且 B/C 单独有效性未明时不宜优先。",
        "- 无论选择何种下一阶段，应保持原始奖励/状态/动作/评估协议，做多 seed 和小规模预注册消融，报告 map-cluster 配对 CI、训练稳定性与机制指标；不自动新增未授权训练实验。", "",
        "### 15.3 交付与复现", "",
        "- 主表：`data/val_seen_all_metrics.csv`, `data/val_seen_task_rows.csv.gz`, `data/dev300_all_candidates.csv`, `data/dev300_selected_checkpoints.csv`, `data/bootstrap_paired_vs_baseline.csv`, `data/mechanism_diagnostics_dev300_selected.csv`, `data/training_full_summary.json`, `data/training_m100_curves.csv`, `data/training_m10_curves.csv`, `data/analysis_summary.json`。",
        "- 图：`plots/` 8 张（PNG 320dpi + PDF）+ `plots/source/` + 可复现脚本 `scripts/imp_plot.py`；训练曲线与机制图源数据同目录。",
        "- 模型二进制权重保留服务器 `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/{A,B,C}`，checkpoint 路径与 SHA256 记录在 `ppo_a/b/c/checkpoints_manifest.csv` 与 `data/dev300_checkpoint_audit.json`；未上传大型权重。",
    ]
    ic.write_text_atomic(ROOT / "K11A_PPO_ABC_FINAL_REPORT.md", "\n".join(L) + "\n")


def update_readme(d):
    vm = val_by(d)
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8") if p.exists() else "# K11-A PPO Improvement\n"
    marker = "## Final results (auto-generated)"
    if marker in txt:
        txt = txt.split(marker)[0].rstrip() + "\n\n"
    lines = [marker, "", f"- Generated: {ic.now_bjt()}",
             "- Main report: `K11A_PPO_ABC_FINAL_REPORT.md`; training/Dev-300/Val-Seen reports under `reports/`.",
             "- Figures (PNG 320dpi + PDF + source CSV + manifest): `plots/`, `plots/source/`, `plots/plots_manifest.json`.",
             "- Final acceptance status: `final_status/FINAL_STATUS.md`, `final_status/acceptance_checklist.json`.", "",
             "| PPO variant | C1 ep | Val-Seen R_avg | SR | L_succ(ms) | SLE/SWSE | LCSR@120 |",
             "|---|---|---|---|---|---|---|"]
    for k in KEY4:
        r = vm[k]
        lines.append(f"| {r['display_name']} | {r['checkpoint_episode']} | {fmt(r['avg_reward'],6)} | {pct(r['sr'])} | "
                     f"{fmt(r['success_avg_single_step_latency_ms'],3)} | {fmt(r['sle_swse'],6)} | {pct(r['lcsr_120'])} |")
    lines += ["", "13-strategy SLE ranking (descending):", "",
              "| rank | strategy | SLE/SWSE | R_avg | SR | L_succ(ms) |",
              "|---|---|---|---|---|---|"]
    for i, r in enumerate(sorted(d["metrics13"], key=lambda x: fnum(x["sle_swse"], -1e9), reverse=True)):
        lines.append(f"| {i+1} | {r['display_name']} | {fmt(r['sle_swse'],6)} | {fmt(r['avg_reward'],5)} | {pct(r['sr'])} | {fmt(r['success_avg_single_step_latency_ms'],2)} |")
    lines += ["", "Data: `data/val_seen_all_metrics.csv`, `data/val_seen_task_rows.csv.gz`, `data/dev300_all_candidates.csv`, "
              "`data/bootstrap_paired_vs_baseline.csv`, `data/training_full_summary.json`, `data/training_m100_curves.csv`."]
    p.write_text(txt + "\n".join(lines) + "\n", encoding="utf-8")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "training", "c1"], default="all")
    args = ap.parse_args()
    d = load_data()
    if args.mode == "training":
        write_training_report(d)
        ic.write_json_atomic(DATA / "training_report_done.json", {"time": ic.now_bjt(), "ok": True})
        print(json.dumps({"ok": True, "mode": "training"}, ensure_ascii=False))
        return
    if args.mode == "c1":
        write_dev_report(d)
        ic.write_json_atomic(DATA / "c1_report_done.json", {"time": ic.now_bjt(), "ok": True})
        print(json.dumps({"ok": True, "mode": "c1"}, ensure_ascii=False))
        return
    write_training_report(d)
    write_dev_report(d)
    write_val_report(d)
    write_final_report(d)
    update_readme(d)
    # summary json for final status
    answers, gains, exceeds, beat_fixed = qa(d)
    vm = val_by(d)
    summary = {
        "schema": "k11a_ppo_improvement_reports_summary_v1", "generated_at": ic.now_bjt(),
        "four_ppo_val_seen": {k: {x: vm[k].get(x) for x in ("display_name", "checkpoint_episode", "avg_reward", "sr",
                                                              "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                                                              "sle_swse", "sle_swse_x100", "lcsr_120")} for k in KEY4},
        "all_13_sle_ranking": [{"rank": i + 1, "strategy_key": r["strategy_key"], "display_name": r["display_name"],
                                "sle_swse": r["sle_swse"], "avg_reward": r["avg_reward"], "sr": r["sr"],
                                "l_succ_ms": r["success_avg_single_step_latency_ms"], "lcsr_120": r["lcsr_120"]}
                               for i, r in enumerate(sorted(d["metrics13"], key=lambda x: fnum(x["sle_swse"], -1e9), reverse=True))],
        "delta_vs_baseline": gains, "exceeds_baseline_reward_sle": exceeds, "beat_fixed_sle": beat_fixed,
        "answers_Q1_Q11": answers,
        "reports": ["K11A_PPO_ABC_FINAL_REPORT.md", "reports/TRAINING_COMPLETE_REPORT.md",
                    "reports/DEV300_C1_SELECTION_REPORT.md", "reports/VALSEEN_CLOSED_LOOP_REPORT.md",
                    "reports/PPO_BASELINE_CONFIGURATION_AUDIT.md", "reports/IMPLEMENTATION_AND_CONTROL_AUDIT.md",
                    "reports/SMOKE_AND_UNIT_TEST_REPORT.md"],
    }
    ic.write_json_atomic(DATA / "reports_summary.json", summary)
    ic.write_json_atomic(DATA / "report_done.json", {"time": ic.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "reports": summary["reports"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
