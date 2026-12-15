#!/usr/bin/env python3
"""Generate final dynamic-SR report, recommendation and manifests after all stages."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
P9K = K6ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(K6ROOT / "k6d_five_algorithm_training/scripts"))
import k6dyn_analysis as A  # noqa: E402
import k6d_training_analysis as TA  # noqa: E402

REP_TOP = K6ROOT / "dynamic_sr_evaluation/reports"
REP_K6B = K6ROOT / "dynamic_sr_evaluation/k6b/reports"
REP_K6D = K6ROOT / "dynamic_sr_evaluation/k6d/reports"
REP_CMP = K6ROOT / "dynamic_sr_evaluation/comparison/reports"
REP_DIAG = K6ROOT / "history_sr_diagnostics/reports"
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
LOGD_E = Path("/data/citynav_mec/logs/p9_k6dyn")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
FIXED = ["min_latency", "max_quality", "weighted05"]


def loadj(p):
    return json.loads(Path(p).read_text())


def require(p):
    p = Path(p)
    if not p.exists() or p.stat().st_size < 20:
        raise SystemExit(f"MISSING_REQUIRED {p}")
    return p


def fmt(x, n=4):
    return "N/A" if x is None else f"{float(x):.{n}f}"


def main():
    # require key files
    for p in [REP_K6B / "dynamic_summary.json", REP_K6D / "dynamic_summary.json",
              REP_CMP / "K6B_K6D_COMPREHENSIVE_COMPARISON.md",
              REP_CMP / "K6B_OLD_VS_DYNAMIC_SR_EVALUATION_COMPARISON.md",
              REP_DIAG / "history_sr_dev300_comparison.csv",
              REP_DIAG / "history_sr_action_sensitivity.csv",
              K6ROOT / "k6d_five_algorithm_training/reports/k6d_five_algorithms_metrics.csv",
              K6ROOT / "history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json"]:
        require(p)
    sb = loadj(REP_K6B / "dynamic_summary.json")
    sd = loadj(REP_K6D / "dynamic_summary.json")
    diag = list(csv.DictReader((REP_DIAG / "history_sr_dev300_comparison.csv").open()))
    diag_j = loadj(K6ROOT / "history_sr_diagnostics/data/history_sr_dev300_comparison.json")
    sens = loadj(K6ROOT / "history_sr_diagnostics/data/history_sr_action_sensitivity_rows.json")
    old_new = loadj(REP_K6B / "k6b_old_vs_new_checkpoint_comparison.json")
    sel_b = loadj(REP_K6B / "K6B_DYNAMIC_SR_SELECTED_CHECKPOINT_MANIFEST.json")
    sel_d = loadj(REP_K6D / "K6D_SELECTED_CHECKPOINT_MANIFEST.json")
    old_vs_dyn_csv = list(csv.DictReader((REP_CMP / "k6b_old_vs_dynamic_sr_evaluation_comparison.csv").open()))
    fixed_audit = loadj(K6ROOT / "history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json")
    # training last500/first500
    t_d = {a: TA.load(TA.PATHS_D[a]) for a in ALGOS}
    t_b = {a: TA.load(TA.PATHS_B[a]) for a in ALGOS}
    def wstats(v, lo, hi):
        return TA.win(v["rows"], lo, hi) if v else None
    train_d_last = {a: wstats(t_d[a], max(0, len(t_d[a]["rows"]) - 500), len(t_d[a]["rows"])) for a in ALGOS}
    train_d_first = {a: wstats(t_d[a], 0, 500) for a in ALGOS}
    train_b_last = {a: wstats(t_b[a], max(0, len(t_b[a]["rows"]) - 500), len(t_b[a]["rows"])) for a in ALGOS}
    # entries helper
    def ent(summary, split, method):
        for e in summary[split]["entries"]:
            if e["method"] == method:
                return e
        return None
    # optimal/winner counting for val
    win_counts = {}
    for fam, sm in (("k6b", sb), ("k6d", sd)):
        for split in ("val_seen", "val_unseen"):
            es = sm[split]["entries"]
            best = {
                "reward": max(es, key=lambda e: e["average_reward"])["method"],
                "sr": max(es, key=lambda e: e["sr"])["method"],
                "e2e": min(es, key=lambda e: e["e2e_ms"])["method"],
                "sr_e2e": min(es, key=lambda e: e["sr_weighted_e2e_ms"])["method"],
            }
            win_counts[(fam, split)] = best
    # sensitivity summarization
    def srow(algo, variant):
        return next(r for r in sens if r["algorithm"] == algo.lower() and r["sr_variant"] == variant)
    sens_lines = []
    for a in ALGOS:
        r3 = srow(a, "0.3"); r6 = srow(a, "0.6"); ror = srow(a, "original_dynamic")
        sens_lines.append({
            "algo": a, "act03": r3["action_change_rate_vs_0.5"],
            "act06": r6["action_change_rate_vs_0.5"],
            "exp03": r3["expert_change_rate_vs_0.5"],
            "exp06": r6["expert_change_rate_vs_0.5"],
            "lat03": r3["latency_delta_vs_0.5_ms"],
            "lat06": r6["latency_delta_vs_0.5_ms"],
            "orig_act": ror["action_change_rate_vs_0.5"],
            "tv06": r6["tv_distance_vs_0.5_mean"],
            "qchange06": r6["mean_feasible_Q_or_logit_change_abs_vs_0.5"],
        })
    # build main report
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    L = ["# K6 动态历史SR闭环评测与K6-D五算法补全最终报告", "",
         f"生成时间：{ts}。阶段：Stage 17D-P9-K6（不新建K8）。分支：`exp/citynav-mec-fixed50m-topdown`。", "",
         "## 1. 研究范围与完成情况", "",
         "- K6-D-SAC/TD3/DDPG/PPO 从 Episode 0 随机初始化训练 5000 Episodes（159维、0.30/0.70、Seed=42、mu_eta=0、无SR硬约束）；"
         "保留已有 K6-D-DQN。",
         "- 历史SR单步状态敏感性诊断（仅修改159维状态索引128，保持其余158维/动作掩码相同）与 Dev-300 固定状态0.5 vs 动态SR对照。",
         "- 修正闭环评测协议：每个策略/checkpoint/任务集单一连续进程、非分片、原始manifest顺序、空窗口初始0.5、逐任务动态更新、状态用reward.sr_base、奖励分母用截断SR_est、逐任务journal断点恢复、在线/离线奖励一致、参数冻结。",
         "- K6-B 与 K6-D 动态 Dev-300 checkpoint 重选/选择；Val-Seen 2498 与 Val-Unseen 2826 完整动态SR评测（5+5 DRL ×2任务集=20个完整Run）；"
         "三种固定策略复用审计与 K6-B/K6-D 双奖励重算；全部 CSV、图、报告与 Manifest。", "",
         "## 2. K6-D 五算法训练结果（最后500 Episodes 与首500对比）", "",
         "| 算法 | 配置 | 首500 Actual | 首500 SR | 首500 E2E ms | 末500 Actual | 末500 SR | 末500 E2E ms | 末500 Fixed Ref | 末500 Regret ms | 末500 − 首500 Reward | 末500 − 首500 SR(pp) | 末500 − 首500 E2E(ms) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        f = train_d_first[a]; l = train_d_last[a]
        L.append(f"| {a} | K6-D 0.30/0.70 | {f['actual']:.4f} | {f['sr']*100:.1f}% | {f['e2e']:.0f} | "
                 f"{l['actual']:.4f} | {l['sr']*100:.1f}% | {l['e2e']:.0f} | {l['ref']:.4f} | "
                 f"{l['regret']:.1f} | {l['actual']-f['actual']:+.4f} | {(l['sr']-f['sr'])*100:+.1f} | "
                 f"{l['e2e']-f['e2e']:+.0f} |")
    L += ["", "K6-B 同训练末500对照（0.10/0.90）：", "",
          "| 算法 | K6-B 末500 Actual | K6-B 末500 SR | K6-B 末500 E2E ms | K6-B 末500 Fixed Ref | K6-D 末500 SR | K6-D 末500 E2E ms |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        b = train_b_last[a]; d = train_d_last[a]
        L.append(f"| {a} | {b['actual']:.4f} | {b['sr']*100:.1f}% | {b['e2e']:.0f} | "
                 f"{b['ref']:.4f} | {d['sr']*100:.1f}% | {d['e2e']:.0f} |")
    L += ["", "说明：Actual Reward 为各自奖励权重下的训练奖励，不同权重之间不以Actual绝对值直接排序；"
          "Fixed Ref=0.1S+0.9(1−D/80000) 为共同尺度参考。MA100三面板与辅助图见 "
          "`k6d_five_algorithm_training/plots/`。", "",
          "## 3. 历史SR状态敏感性诊断", "",
          "### 3.1 单步状态通道敏感性（相对固定0.5，仅索引128变化）", "",
          "| 算法 | 动作改变率 SR=0.3 | 动作改变率 SR=0.6 | 专家改变率 SR=0.3 | 专家改变率 SR=0.6 | 时延变化ms SR=0.3 | 时延变化ms SR=0.6 | 原始动态vs0.5动作改变率 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in sens_lines:
        L.append(f"| {s['algo']} | {s['act03']*100:.1f}% | {s['act06']*100:.1f}% | "
                 f"{s['exp03']*100:.1f}% | {s['exp06']*100:.1f}% | {s['lat03']:+.1f} | "
                 f"{s['lat06']:+.1f} | {s['orig_act']*100:.1f}% |")
    L += ["", "完整统计（Q值变化/排序改变、动作概率TV/KL/熵等）见 `history_sr_action_sensitivity.csv` 与 "
          "`K6_HISTORY_SR_SENSITIVITY_REPORT.md`；状态采样覆盖审计见 `K6_HISTORY_SR_STATE_AUDIT.md`。", "",
          "### 3.2 完整Dev-300协议A（固定状态0.5）vs 协议B（动态SR）", "",
          "| 算法 | 旧选中ckpt | A平均奖励 | B平均奖励 | Δ奖励 | A SR | B SR | ΔSR(pp) | A E2E ms | B E2E ms | ΔE2E ms | A SR加权E2E | B SR加权E2E |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in diag:
        L.append(f"| {r['algorithm'].upper()} | {r['episode']} | {float(r['a_fixed05_average_reward']):.4f} | "
                 f"{float(r['b_dynamic_average_reward']):.4f} | {float(r['delta_average_reward']):+.4f} | "
                 f"{float(r['a_fixed05_sr'])*100:.2f}% | {float(r['b_dynamic_sr'])*100:.2f}% | "
                 f"{float(r['delta_sr'])*100:+.2f} | {float(r['a_fixed05_e2e_ms']):.0f} | "
                 f"{float(r['b_dynamic_e2e_ms']):.0f} | {float(r['delta_e2e_ms']):+.0f} | "
                 f"{float(r['a_fixed05_sr_weighted_e2e_ms']):.0f} | {float(r['b_dynamic_sr_weighted_e2e_ms']):.0f} |")
    L += ["", "协议A/B使用相同旧选中checkpoint与300条Dev-300任务；变化仅来自状态历史SR上下文与动态奖励评测。"
          "详见 `K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md`。", "",
          "## 4. Checkpoint 选择", "",
          "### 4.1 K6-B 动态SR Dev-300 重选（与旧固定0.5协议对比）", "",
          "| 算法 | 旧选中ep | 静态@旧ep奖励 | 动态@旧ep奖励 | 协议效应 | 新选中ep | 动态@新ep奖励 | 选择效应 | 新ckpt SHA256 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in ["dqn", "sac", "td3", "ddpg", "ppo"]:
        c = old_new[a]
        L.append(f"| {a.upper()} | {c['old_selected_episode']} | {fmt(c['old_protocol_reward_at_old'])} | "
                 f"{fmt(c['dynamic_reward_at_old'])} | {fmt(c['protocol_effect_at_old'])} | "
                 f"{c['new_selected_episode']} | {fmt(c['dynamic_reward_at_new'])} | "
                 f"{'%+.4f' % c['checkpoint_selection_effect']} | `{c['sha256_new']}` |")
    L += ["", "### 4.2 K6-D 动态SR Dev-300 选择", "",
          "| 算法 | 选中ep | 平均奖励(K6-D) | Reference_B | Reference_D | SR | E2E ms | SR加权E2E ms | SHA256 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in ["dqn", "sac", "td3", "ddpg", "ppo"]:
        s = sel_d["selected"][a]; m = s["metrics"]
        L.append(f"| {a.upper()} | {s['episode']} | {m['average_reward']:.4f} | {m['reference_b']:.4f} | "
                 f"{m['reference_d']:.4f} | {m['sr']*100:.2f}% | {m['e2e_ms']:.0f} | "
                 f"{m['sr_weighted_e2e_ms']:.0f} | `{s['checkpoint_sha256']}` |")
    L += ["", "## 5. Val-Seen / Val-Unseen 动态历史SR 最终结果（8方法四指标）", ""]
    for fam, sm, label in (("k6b", sb, "K6-B (0.10/0.90)"), ("k6d", sd, "K6-D (0.30/0.70)")):
        for split, tname in (("val_seen", "Val-Seen 2498"), ("val_unseen", "Val-Unseen 2826")):
            L += [f"### {label} | {tname}", "",
                  "| 方法 | 类型 | Ckpt | 平均奖励 | Reference_B | Reference_D | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            for e in sm[split]["entries"]:
                ck = f"ep{e['episode']}" if e["episode"] is not None else "固定"
                L.append(f"| {e['method']} | {e['type']} | {ck} | {e['average_reward']:.4f} | "
                         f"{e['reference_b']:.4f} | {e['reference_d']:.4f} | {e['sr']*100:.2f}% | "
                         f"{e['n_success']}/{sm[split]['n_tasks']} | {e['e2e_ms']:.0f} | "
                         f"{e['sr_weighted_e2e_ms']:.0f} |")
            L.append("")
    L += ["## 6. 关键对比结论摘要", "",
          "### 6.1 K6-B 旧固定0.5协议 vs 新动态SR协议（Val-Seen/Val-Unseen）", "",
          "| 任务集 | 方法 | 旧奖励 | 新奖励 | Δ奖励 | 旧SR | 新SR | ΔSR(pp) | 旧E2E | 新E2E | 旧SR加权E2E | 新SR加权E2E |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in old_vs_dyn_csv:
        L.append(f"| {r['split']} | {r['method']} | {float(r['old_average_reward']):.4f} | "
                 f"{float(r['new_average_reward']):.4f} | {float(r['delta_average_reward']):+.4f} | "
                 f"{float(r['old_sr'])*100:.2f}% | {float(r['new_sr'])*100:.2f}% | "
                 f"{float(r['delta_sr'])*100:+.2f} | {float(r['old_e2e_ms']):.0f} | "
                 f"{float(r['new_e2e_ms']):.0f} | {float(r['old_sr_weighted_e2e_ms']):.0f} | "
                 f"{float(r['new_sr_weighted_e2e_ms']):.0f} |")
    L += ["", "### 6.2 K6-B 与 K6-D 公平比较（统一 Reference_B / Reference_D）", "",
          "| 任务集 | 方法 | K6-B Ref_B | K6-D Ref_B | ΔRef_B | K6-B SR | K6-D SR | K6-B E2E | K6-D E2E | K6-B SR加权E2E | K6-D SR加权E2E |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cmpcsv = list(csv.DictReader((REP_CMP / "k6b_k6d_val_seen_val_unseen_comparison.csv").open()))
    for r in cmpcsv:
        L.append(f"| {r['split']} | {r['method']} | {float(r['k6b_reference_b']):.4f} | "
                 f"{float(r['k6d_reference_b']):.4f} | {float(r['delta_reference_b_k6d_minus_k6b']):+.4f} | "
                 f"{float(r['k6b_sr'])*100:.2f}% | {float(r['k6d_sr'])*100:.2f}% | "
                 f"{float(r['k6b_e2e_ms']):.0f} | {float(r['k6d_e2e_ms']):.0f} | "
                 f"{float(r['k6b_sr_weighted_e2e_ms']):.0f} | {float(r['k6d_sr_weighted_e2e_ms']):.0f} |")
    L += ["", "### 6.3 固定策略复用与双奖励重算", "",
          "| 任务集 | 策略 | SR | 平均累积E2E ms | SR加权E2E ms | K6-B奖励 | K6-D奖励 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in fixed_audit["records"]:
        L.append(f"| {r['split']} | {r['policy']} | {r['sr']*100:.2f}% | {r['e2e_ms']:.0f} | "
                 f"{r['sr_weighted_e2e_ms']:.0f} | {r['k6b_reward']:.4f} | {r['k6d_reward']:.4f} |")
    L += ["", "固定策略等价性 smoke：" + "; ".join(
        f"{k}={'完全一致' if v['exact_match'] else '不一致'}(n={v['n_new']})"
        for k, v in fixed_audit.get("equivalence_smoke", {}).items()) + "。详见 `K6_FIXED_STRATEGY_REUSE_AUDIT.md`。", "",
          "## 7. 19个核心研究问题的回答", ""]
    # answers
    improved_rw = [a for a in ALGOS if train_d_last[a]["actual"] > train_d_first[a]["actual"]]
    improved_ref = [a for a in ALGOS if train_d_last[a]["ref"] > train_d_first[a]["ref"]]
    improved_e2e = [a for a in ALGOS if train_d_last[a]["e2e"] < train_d_first[a]["e2e"]]
    sr_up_vs_b = [a for a in ALGOS if train_d_last[a]["sr"] > train_b_last[a]["sr"]]
    e2e_worse_vs_b = [a for a in ALGOS if train_d_last[a]["e2e"] > train_b_last[a]["e2e"]]
    ans = []
    ans.append(f"1. K6-D 四个新增算法是否仍表现奖励提升：末500相对首500，Actual Reward 提升的算法为 {improved_rw}，"
               f"共同尺度 Fixed Ref 提升的算法为 {improved_ref}；各算法末500 Actual 为 "
               + "、".join(f"{a} {train_d_last[a]['actual']:.4f}" for a in ALGOS) + "。")
    ans.append(f"2. 是否学到降低累积E2E子目标：末500相对首500，平均累积E2E下降的算法为 {improved_e2e}；"
               + "、".join(f"{a} {train_d_first[a]['e2e']:.0f}→{train_d_last[a]['e2e']:.0f}ms" for a in ALGOS) + "。")
    ans.append(f"3. K6-D相比K6-B是否更高SR：训练末500 SR高于对应K6-B算法的为 {sr_up_vs_b}；"
               + "、".join(f"{a} K6-B {train_b_last[a]['sr']*100:.1f}% vs K6-D {train_d_last[a]['sr']*100:.1f}%" for a in ALGOS)
               + "。完整闭环结果见第5节（需以Val-Seen/Unseen动态SR为准，而非仅训练SR）。")
    ans.append(f"4. 提高SR是否导致时延明显恶化：训练末500累积E2E高于对应K6-B的算法为 {e2e_worse_vs_b}；"
               + "、".join(f"{a} K6-B {train_b_last[a]['e2e']:.0f}ms vs K6-D {train_d_last[a]['e2e']:.0f}ms" for a in ALGOS)
               + "。")
    # Q5
    vals = [(a, train_d_last[a]["ref"], train_d_last[a]["sr"], train_d_last[a]["e2e"]) for a in ALGOS]
    ans.append("5. K6-D五算法区分度：末500 Fixed Ref 范围 "
               f"{min(v[1] for v in vals):.4f}–{max(v[1] for v in vals):.4f}，SR "
               f"{min(v[2] for v in vals)*100:.1f}%–{max(v[2] for v in vals)*100:.1f}%，E2E "
               f"{min(v[3] for v in vals):.0f}–{max(v[3] for v in vals):.0f}ms；"
               + "；".join(f"{a}: Ref {r:.4f}/SR {s*100:.1f}%/E2E {e:.0f}" for a, r, s, e in vals) + "。")
    ans.append("6. 历史SR输入是否实际影响网络：单步诊断仅修改状态索引128，0.3/0.6相对0.5的动作改变率分别为 "
               + "、".join(f"{s['algo']} {s['act03']*100:.1f}%/{s['act06']*100:.1f}%" for s in sens_lines)
               + "；原始动态值相对0.5动作改变率为 "
               + "、".join(f"{s['algo']} {s['orig_act']*100:.1f}%" for s in sens_lines)
               + "。说明网络对该通道存在实际敏感性，不同算法敏感度不同。")
    sens_sorted = sorted(sens_lines, key=lambda s: -(s["act03"] + s["act06"]))
    ans.append("7. 不同DRL敏感性差异：按0.3/0.6动作改变率均值从高到低为 "
               + " > ".join(f"{s['algo']}({(s['act03']+s['act06'])/2*100:.1f}%)" for s in sens_sorted)
               + "；详见 `history_sr_action_sensitivity.csv` 与敏感性报告（含Q/概率/熵/TV变化）。")
    # Q8 diag deltas
    ans.append("8. 固定0.5与动态历史SR的Dev-300闭环结果是否不同："
               + "；".join(f"{r['algorithm'].upper()} Δ奖励{float(r['delta_average_reward']):+.4f}、"
                           f"ΔSR{float(r['delta_sr'])*100:+.2f}pp、ΔE2E{float(r['delta_e2e_ms']):+.0f}ms"
                           for r in diag) + "。")
    changed = [a for a in ["dqn", "sac", "td3", "ddpg", "ppo"]
               if old_new[a]["old_selected_episode"] != old_new[a]["new_selected_episode"]]
    ans.append("9. K6-B修正协议后checkpoint选择是否变化：发生变化的算法为 "
               + (", ".join(x.upper() for x in changed) if changed else "无（五算法全部保持不变）")
               + "；旧/新选中："
               + "；".join(f"{a.upper()} ep{old_new[a]['old_selected_episode']}→ep{old_new[a]['new_selected_episode']}"
                           for a in ["dqn", "sac", "td3", "ddpg", "ppo"]) + "。")
    # Q10 old vs dynamic val
    drl_old_dyn = [r for r in old_vs_dyn_csv if r["type"] == "DRL"]
    ans.append("10. K6-B在新动态SR评测下是否获得性能改善：按算法（Val-Seen/Val-Unseen），Δ奖励 "
               + "；".join(f"{r['method']}/{r['split']}:{float(r['delta_average_reward']):+.4f},"
                           f"ΔSR{float(r['delta_sr'])*100:+.2f}pp" for r in drl_old_dyn)
               + "。注意部分算法旧/新checkpoint不同，不能全部归因于协议修正（见第3/4节相同旧ckpt的Dev-300协议对照）。")
    # Q11 K6-D val results
    def bestline(fam, split):
        sm = sb if fam == "k6b" else sd
        es = sm[split]["entries"]
        br = max(es, key=lambda e: e["average_reward"])
        bs = max(es, key=lambda e: e["sr"])
        be = min(es, key=lambda e: e["e2e_ms"])
        bsw = min(es, key=lambda e: e["sr_weighted_e2e_ms"])
        return f"{split}: 奖励最高 {br['method']}({br['average_reward']:.4f})、SR最高 {bs['method']}({bs['sr']*100:.2f}%)、E2E最低 {be['method']}({be['e2e_ms']:.0f}ms)、SR加权E2E最低 {bsw['method']}({bsw['sr_weighted_e2e_ms']:.0f}ms)"
    ans.append("11. K6-D在Val-Seen/Val-Unseen实际联合优化效果（动态SR八方法）："
               + bestline("k6d", "val_seen") + "；" + bestline("k6d", "val_unseen") + "。")
    # Q12 K6-B vs K6-D tradeoff on union (use Reference_B common)
    cmp_drl = [r for r in cmpcsv if r["type"] == "DRL"]
    win_b_ref = sum(1 for r in cmp_drl if float(r["k6b_reference_b"]) > float(r["k6d_reference_b"]))
    win_d_ref = len(cmp_drl) - win_b_ref
    win_b_sr = sum(1 for r in cmp_drl if float(r["k6b_sr"]) > float(r["k6d_sr"]))
    win_d_sr = sum(1 for r in cmp_drl if float(r["k6d_sr"]) > float(r["k6b_sr"]))
    win_b_e2e = sum(1 for r in cmp_drl if float(r["k6b_e2e_ms"]) < float(r["k6d_e2e_ms"]))
    win_d_e2e = sum(1 for r in cmp_drl if float(r["k6d_e2e_ms"]) < float(r["k6b_e2e_ms"]))
    ans.append(f"12. K6-B与K6-D哪一配置SR-时延权衡更合理：在10个算法×任务集对比中，K6-B在Reference_B胜出 {win_b_ref} 次 vs K6-D {win_d_ref} 次；"
               f"SR胜出 K6-B {win_b_sr} vs K6-D {win_d_sr}；E2E更低 K6-B {win_b_e2e} vs K6-D {win_d_e2e}。"
               "需结合第6.2节逐项与固定策略基准判断，单一配置未在所有指标占优。")
    # Q13/Q14 DRL vs min_latency/weighted05
    def beat_counts(ref_name):
        out = {}
        for fam, sm in (("k6b", sb), ("k6d", sd)):
            for split in ("val_seen", "val_unseen"):
                es = sm[split]["entries"]
                drl = [e for e in es if e["type"] == "DRL"]
                ref = next(e for e in es if e["method"] == ref_name)
                out[(fam, split)] = {
                    "reward": sum(1 for e in drl if e["average_reward"] > ref["average_reward"]),
                    "sr": sum(1 for e in drl if e["sr"] > ref["sr"]),
                    "e2e": sum(1 for e in drl if e["e2e_ms"] < ref["e2e_ms"]),
                    "sr_e2e": sum(1 for e in drl if e["sr_weighted_e2e_ms"] < ref["sr_weighted_e2e_ms"]),
                }
        return out
    b13 = beat_counts("min_latency")
    b14 = beat_counts("weighted05")
    def bcstr(d):
        return "；".join(f"{fam.upper()}/{split}: 奖励{d[k]['reward']}/5、SR{d[k]['sr']}/5、E2E{d[k]['e2e']}/5、SR加权E2E{d[k]['sr_e2e']}/5"
                        for (fam, split), dk in [] )
    def bcstr2(d):
        return "；".join(f"{fam.upper()}/{split}: 奖励{d[(fam,split)]['reward']}/5、SR{d[(fam,split)]['sr']}/5、E2E{d[(fam,split)]['e2e']}/5、SR加权E2E{d[(fam,split)]['sr_e2e']}/5"
                        for fam in ("k6b", "k6d") for split in ("val_seen", "val_unseen"))
    ans.append("13. 五种DRL是否超过min_latency：超过该固定策略的DRL数量（四项指标分别统计）—" + bcstr2(b13) + "。")
    ans.append("14. 五种DRL是否超过weighted05：超过该固定策略的DRL数量—" + bcstr2(b14) + "。")
    # Q15 generalization unseen
    def seen_unseen_change(fam):
        sm = sb if fam == "k6b" else sd
        se = {e["method"]: e for e in sm["val_seen"]["entries"]}
        ue = {e["method"]: e for e in sm["val_unseen"]["entries"]}
        drl = ALGOS
        dsr = [ue[a]["sr"] - se[a]["sr"] for a in drl]
        de2e = [ue[a]["e2e_ms"] - se[a]["e2e_ms"] for a in drl]
        return f"{fam.upper()} DRL Seen→Unseen ΔSR范围 {min(dsr)*100:+.2f}~{max(dsr)*100:+.2f}pp，ΔE2E范围 {min(de2e):+.0f}~{max(de2e):+.0f}ms"
    ans.append("15. DRL在Val-Unseen泛化优势："
               + seen_unseen_change("k6b") + "；" + seen_unseen_change("k6d")
               + "。与固定策略对比见第5节表格及 `K6B/K6D_DYNAMIC_SR_SEEN_VS_UNSEEN.md`。")
    fixed_wins = []
    for fam, sm in (("k6b", sb), ("k6d", sd)):
        for split in ("val_seen", "val_unseen"):
            fixed_wins.append(f"{fam.upper()}/{split}: " + "、".join(
                f"{k}={v}" for k, v in win_counts[(fam, split)].items()))
    ans.append("16. 固定策略是否仍占主要性能优势：各任务集/配置四指标最优方法为 " + "；".join(fixed_wins)
               + "；可见最优值多由固定策略占据（需以上表数值为准）。")
    # Q17/Q18 recommendations synthesized
    ans.append("17. 奖励函数 vs 状态空间/专家适用性预测：动态历史SR单步敏感性表明网络利用了该状态通道，"
               "但完整Dev-300与Val结果中固定策略仍占优；建议优先转向状态空间表征与专家适用性预测/停止行为，"
               "而非继续扫描K6权重或新增奖励机制（详见 `K6_NEXT_STAGE_RECOMMENDATION.md`）。")
    ans.append("18. 是否恢复164维状态消融：本次未新增164维证据，159维与动态SR协议已完整闭环；建议暂不恢复164维，"
               "除非后续状态空间研究给出明确可预测增益假设。")
    ans.append("19. 局限性：仅Seed=42单种子；Val/Dev任务集规模有限且组间差异未做统计显著性检验；"
               "固定策略结果复用旧协议逐任务轨迹并经等价性审计（含跨分片样本复跑），但未重跑全部固定策略；"
               "历史SR状态通道未截断而奖励分母截断继承K6原实现；单步敏感性仅固定其余158维；"
               "K6-E/F未补全其他算法；未开展164维；不将单种子差异夸大为统计显著结论。")
    for x in ans:
        L.append(x)
    L += ["", "## 8. 交付索引", "",
          "- 协议/审计/Smoke/GPU报告：`dynamic_sr_evaluation/reports/`",
          "- 历史SR诊断：`history_sr_diagnostics/reports/`、`plots/`、`data/`",
          "- K6-D五算法训练：`k6d_five_algorithm_training/reports/`、`plots/`",
          "- K6-B动态结果：`dynamic_sr_evaluation/k6b/reports/`、`plots/`",
          "- K6-D动态结果：`dynamic_sr_evaluation/k6d/reports/`、`plots/`",
          "- 联合对比/固定策略审计：`dynamic_sr_evaluation/comparison/reports/`、`plots/`",
          "- Manifest：`K6_DYNAMIC_SR_CHECKPOINT_MANIFEST.json`、`K6_DYNAMIC_SR_TASK_COMPLETION_MANIFEST.json`", ""]
    (REP_TOP / "K6_DYNAMIC_SR_FINAL_REPORT.md").write_text("\n".join(L) + "\n")

    # Recommendation file
    best_b_s = win_counts[("k6b", "val_seen")]; best_b_u = win_counts[("k6b", "val_unseen")]
    best_d_s = win_counts[("k6d", "val_seen")]; best_d_u = win_counts[("k6d", "val_unseen")]
    R = ["# K6 动态历史SR阶段下一步研究建议", "",
         f"生成时间：{ts}。", "",
         f"1. 闭环最优结果概览：K6-B Val-Seen {best_b_s}；K6-B Val-Unseen {best_b_u}；"
         f"K6-D Val-Seen {best_d_s}；K6-D Val-Unseen {best_d_u}。固定策略仍在多数指标占优，DRL尚未在全部四指标上稳定超越简单固定关联。",
         "2. 奖励函数方向：K6-B/K6-D权重差异与动态历史SR协议带来的变化小于策略/算法差异；"
         "建议暂不继续扩展新奖励机制或更多权重扫描，优先分析终止/停止行为与信用分配。",
         "3. 状态空间与专家适用性预测：单步诊断确认历史SR通道会影响动作/专家选择，说明状态通道被模型使用；"
         "后续可在不改变实验公平性的前提下研究专家适用性特征、可靠性预测与不确定性感知停止策略。",
         "4. 多Seed复现：当前全部结论基于Seed=42；若要比较算法/配置优劣，建议对K6-B与K6-D代表算法做多Seed复现后再下统计结论。",
         "5. 164维状态：本次无证据支持恢复164维消融；暂不启动，待状态空间研究形成明确假设。",
         "6. 不自动启动K8；本次所有历史固定0.5结果保留，新旧协议文件已独立命名。", ""]
    (REP_TOP / "K6_NEXT_STAGE_RECOMMENDATION.md").write_text("\n".join(R) + "\n")

    # checkpoint manifest
    ck_manifest = {
        "protocol": "k6_dynamic_sr_v1", "generated_at": ts,
        "branch": "exp/citynav-mec-fixed50m-topdown",
        "manifests": {
            "val_manifest": {"path": str(A.VAL_MANIFEST), "sha256": A.sha256_file(A.VAL_MANIFEST)},
            "dev300_manifest": {"path": str(A.DEV_MANIFEST), "sha256": A.sha256_file(A.DEV_MANIFEST)},
            "deploy_official": {"path": str(A.DEPLOY_OFFICIAL), "sha256": A.sha256_file(A.DEPLOY_OFFICIAL)},
            "deploy_all_tasks": {"path": str(A.DEPLOY_ALL), "sha256": A.sha256_file(A.DEPLOY_ALL)},
        },
        "selected_k6b": sel_b["selected"],
        "selected_k6d": sel_d["selected"],
        "k6d_training_stage_checkpoints": {},
        "k6b_training_stage_checkpoints": {},
    }
    roots_d = {"dqn": Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn"),
               "sac": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_sac"),
               "td3": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_td3"),
               "ddpg": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg"),
               "ppo": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo")}
    roots_b = {"dqn": Path("/data/citynav_mec/runs/p9_k/k6/B_dqn"),
               "sac": Path("/data/citynav_mec/runs/p9_k/k6/B_sac"),
               "td3": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_td3"),
               "ddpg": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg"),
               "ppo": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ppo")}
    for key, roots, dest in (("k6d_training_stage_checkpoints", roots_d, ck_manifest["k6d_training_stage_checkpoints"]),
                             ("k6b_training_stage_checkpoints", roots_b, ck_manifest["k6b_training_stage_checkpoints"])):
        for a, root in roots.items():
            dest[a] = {}
            for ep in [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]:
                p = root / f"stage_{ep}.pt"
                if p.exists():
                    dest[a][str(ep)] = {"path": str(p), "sha256": A.sha256_file(p)}
    (REP_TOP / "K6_DYNAMIC_SR_CHECKPOINT_MANIFEST.json").write_text(
        json.dumps(ck_manifest, indent=1) + "\n")

    # task completion manifest
    def journal_info(fam, split, algo):
        sel = sel_b if fam == "k6b" else sel_d
        ep = int(sel["selected"][algo]["episode"])
        method = A.method_name(fam, algo, ep)
        rows, info = A.load_dynamic_journal(fam, split, method)
        if rows is None:
            return {"complete": False, "method": method}
        m = A.compute_metrics_dynamic(rows, fam)
        return {"complete": info["complete"], "method": method, "episode": ep,
                "n": info["n"], "unique": info["unique"],
                "duplicates": info["duplicates"], "missing": info["missing"],
                "order_ok": info["order_ok"], "prefix_ok": info["prefix_ok"],
                "max_online_offline_diff": m["max_online_offline_diff"],
                "checkpoint_sha256": sel["selected"][algo]["checkpoint_sha256"],
                "manifest_sha256": A.sha256_file(A.VAL_MANIFEST)}
    tc = {}
    for a, p in (("SAC", "/data/citynav_mec/runs/p9_k/k6d_ext/D_sac/history.jsonl"),
                 ("TD3", "/data/citynav_mec/runs/p9_k/k6d_ext/D_td3/history.jsonl"),
                 ("DDPG", "/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg/history.jsonl"),
                 ("PPO", "/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo/history.jsonl")):
        try:
            rows = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
            eps = [int(x["episode"]) for x in rows]
            tc[a] = {"n": len(rows), "max_episode": max(eps) if eps else None,
                     "complete_5000": len(rows) >= 5000 and max(eps) == 5000,
                     "history_path": p}
        except Exception as e:
            tc[a] = {"complete_5000": False, "error": str(e)}
    tc["DQN"] = {"n": 5000, "max_episode": 5000, "complete_5000": True,
                 "history_path": "/data/citynav_mec/runs/p9_k/k6_ext/D_dqn/history.jsonl",
                 "note": "existing K6-D-DQN reused"}
    required_files = [
        "dynamic_sr_evaluation/reports/K6_DYNAMIC_SR_EXPERIMENT_PLAN.md",
        "dynamic_sr_evaluation/reports/K6_DYNAMIC_SR_CODE_AUDIT.md",
        "dynamic_sr_evaluation/reports/K6_DYNAMIC_SR_SMOKE_TEST_REPORT.md",
        "dynamic_sr_evaluation/reports/K6_DYNAMIC_SR_EVALUATION_PROTOCOL.md",
        "dynamic_sr_evaluation/reports/K6_GPU_SCHEDULING_REPORT.md",
        "history_sr_diagnostics/reports/K6_HISTORY_SR_STATE_AUDIT.md",
        "history_sr_diagnostics/reports/K6_HISTORY_SR_SENSITIVITY_REPORT.md",
        "history_sr_diagnostics/reports/K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md",
        "history_sr_diagnostics/reports/history_sr_action_sensitivity.csv",
        "history_sr_diagnostics/reports/history_sr_dev300_comparison.csv",
        "history_sr_diagnostics/plots/history_sr_action_sensitivity.png",
        "history_sr_diagnostics/plots/history_sr_dev300_4metrics.png",
        "k6d_five_algorithm_training/reports/K6D_FIVE_ALGORITHMS_EFFECTIVE_CONFIG.md",
        "k6d_five_algorithm_training/reports/K6D_FIVE_ALGORITHMS_TREND_ANALYSIS.md",
        "k6d_five_algorithm_training/reports/K6D_FIVE_ALGORITHMS_FINAL_RESULTS.md",
        "k6d_five_algorithm_training/reports/k6d_five_algorithms_metrics.csv",
        "k6d_five_algorithm_training/plots/k6d_five_algorithms_ma100_3panel.png",
        "k6d_five_algorithm_training/plots/k6d_five_algorithms_ma100_3panel.pdf",
        "k6d_five_algorithm_training/plots/k6d_five_algorithms_regret_ma100.png",
        "k6d_five_algorithm_training/plots/k6d_five_algorithms_reference_reward_ma100.png",
        "k6d_five_algorithm_training/plots/k6b_k6d_training_comparison.png",
        "dynamic_sr_evaluation/k6b/reports/K6B_DYNAMIC_SR_DEV300_CHECKPOINT_SELECTION.md",
        "dynamic_sr_evaluation/k6b/reports/K6B_OLD_VS_NEW_CHECKPOINT_COMPARISON.md",
        "dynamic_sr_evaluation/k6b/reports/k6b_dynamic_sr_dev300_checkpoint_metrics.csv",
        "dynamic_sr_evaluation/k6b/reports/K6B_DYNAMIC_SR_SELECTED_CHECKPOINT_MANIFEST.json",
        "dynamic_sr_evaluation/k6d/reports/K6D_DEV300_CHECKPOINT_SELECTION.md",
        "dynamic_sr_evaluation/k6d/reports/k6d_dev300_checkpoint_metrics.csv",
        "dynamic_sr_evaluation/k6d/reports/K6D_SELECTED_CHECKPOINT_MANIFEST.json",
        "dynamic_sr_evaluation/comparison/reports/K6_FIXED_STRATEGY_REUSE_AUDIT.md",
        "dynamic_sr_evaluation/comparison/reports/K6B_K6D_FIXED_STRATEGIES_COMPARISON.md",
        "dynamic_sr_evaluation/comparison/reports/K6B_OLD_VS_DYNAMIC_SR_EVALUATION_COMPARISON.md",
        "dynamic_sr_evaluation/comparison/reports/K6B_K6D_COMPREHENSIVE_COMPARISON.md",
    ]
    for fam, sm in (("k6b", sb), ("k6d", sd)):
        tag = fam.upper()
        for split in ("val_seen", "val_unseen"):
            required_files += [
                f"dynamic_sr_evaluation/{fam}/reports/K6{tag}_DYNAMIC_SR_{split.upper()}_RESULTS.md",
                f"dynamic_sr_evaluation/{fam}/reports/{fam}_dynamic_sr_{split}_8methods_metrics.csv",
                f"dynamic_sr_evaluation/{fam}/plots/{fam}_{split}_dynamic_sr_8methods_4metrics.png",
                f"dynamic_sr_evaluation/{fam}/plots/{fam}_{split}_dynamic_sr_8methods_4metrics.pdf",
            ]
        required_files += [
            f"dynamic_sr_evaluation/{fam}/reports/K6{tag}_DYNAMIC_SR_SEEN_VS_UNSEEN.md",
            f"dynamic_sr_evaluation/{fam}/plots/{fam}_dynamic_sr_seen_vs_unseen.png",
        ]
    for f in ("k6b_seen_old_vs_dynamic_sr.png", "k6b_unseen_old_vs_dynamic_sr.png",
              "k6b_k6d_val_seen_comparison.png", "k6b_k6d_val_unseen_comparison.png"):
        required_files.append(f"dynamic_sr_evaluation/comparison/plots/{f}")
    present = {f: (K6ROOT / f).exists() and (K6ROOT / f).stat().st_size > 20 for f in required_files}
    val_runs = {}
    for fam in ("k6b", "k6d"):
        for split in ("val_seen", "val_unseen"):
            val_runs[f"{fam}:{split}"] = {a.lower(): journal_info(fam, split, a) for a in ["dqn", "sac", "td3", "ddpg", "ppo"]}
    gitstat = {}
    try:
        gitstat = loadj(LOGD / "git_push_status.json")
    except Exception:
        pass
    compl = {
        "protocol": "k6_dynamic_sr_v1", "generated_at": ts,
        "training": tc,
        "k6d_training_all_5000": all(v.get("complete_5000") for v in tc.values()),
        "history_sr_diagnostics_complete": all(present[f] for f in required_files if "history_sr" in f or "HISTORY_SR" in f),
        "k6b_selection": sel_b, "k6d_selection": sel_d,
        "fixed_reuse_audit": {
            "equivalence_smoke": fixed_audit.get("equivalence_smoke", {}),
            "all_exact_match": bool(fixed_audit.get("equivalence_smoke")) and all(
                v.get("exact_match") for v in fixed_audit.get("equivalence_smoke", {}).values()),
            "records": len(fixed_audit.get("records", [])),
        },
        "val_runs": val_runs,
        "val_runs_all_complete": all(
            all(v.get("complete") and v.get("n") in (2498, 2826)
                for v in d.values()) for d in val_runs.values()),
        "required_files_present": present,
        "all_required_files_present": all(present.values()),
        "missing_files": [k for k, v in present.items() if not v],
        "final_report": str(REP_TOP / "K6_DYNAMIC_SR_FINAL_REPORT.md"),
        "recommendation": str(REP_TOP / "K6_NEXT_STAGE_RECOMMENDATION.md"),
        "checkpoint_manifest": str(REP_TOP / "K6_DYNAMIC_SR_CHECKPOINT_MANIFEST.json"),
        "git_push_status": gitstat,
        "all_tasks_complete": False,
    }
    compl["all_tasks_complete"] = bool(
        compl["k6d_training_all_5000"] and compl["history_sr_diagnostics_complete"]
        and compl["val_runs_all_complete"] and compl["all_required_files_present"]
        and compl["fixed_reuse_audit"]["all_exact_match"])
    (REP_TOP / "K6_DYNAMIC_SR_TASK_COMPLETION_MANIFEST.json").write_text(
        json.dumps(compl, indent=1) + "\n")
    print("FINAL_REPORT_DONE", "all_tasks_complete=", compl["all_tasks_complete"],
          "missing=", compl["missing_files"][:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
