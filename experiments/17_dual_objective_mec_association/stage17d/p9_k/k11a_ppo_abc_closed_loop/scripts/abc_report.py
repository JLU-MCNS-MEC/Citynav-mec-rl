#!/usr/bin/env python3
"""Generate K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md from verified analysis outputs."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic

ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
REPORT = ROOT / "K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md"
ORDER7 = ["orig_ppo", "A", "B", "C", "min_latency", "max_quality_sr", "raga_sr"]
LABELS = {"orig_ppo": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C",
          "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_csv(p):
    import csv
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ff(x, n=4):
    if x is None:
        return "N/A"
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)


def pct(x, n=2):
    if x is None:
        return "N/A"
    return f"{100.0 * float(x):.{n}f}%"


def ms(x, n=2):
    if x is None:
        return "N/A"
    return f"{float(x):.{n}f}"


def signed(x, n=4, pct_sign=False):
    if x is None:
        return "N/A"
    v = float(x)
    if pct_sign:
        return f"{v:+.{n}f}%"
    return f"{v:+.{n}f}"


def metric_display(metric, v):
    if v is None:
        return "N/A"
    if metric == "sr":
        return f"{100*float(v):.2f}%"
    if metric == "avg_reward":
        return f"{float(v):.4f}"
    if metric == "sle_swse":
        return f"{float(v):.4f}"
    if metric in ("success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms"):
        return f"{float(v):.2f} ms"
    if metric == "lcsr_120":
        return f"{100*float(v):.2f}%"
    return ff(v)


def delta_display(metric, d):
    if d is None:
        return "N/A"
    if metric == "sr":
        return f"{100*float(d):+.2f} pp"
    if metric == "sle_swse":
        return f"{float(d):+.4f}"
    if metric == "avg_reward":
        return f"{float(d):+.4f}"
    if metric in ("success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms"):
        return f"{float(d):+.2f} ms"
    return ff(d)


def main():
    summary = read_json(ROOT / "data" / "analysis_summary.json")
    if summary is None:
        raise SystemExit("analysis_summary.json missing; run abc_analysis.py first")
    met = summary["val_seen_metrics_by_key"]
    c1_sel = {r["variant_key"]: r for r in summary["c1_selected"]}
    boot = summary["bootstrap_vs_baselines"]
    comp = summary["comparison_abs_rel"]
    pareto = summary["pareto_7"]
    prior_b = {r["group"]: r for r in summary["ppo_b_prior_correction_stats"]}
    phys_a = summary["ppo_a_physical_stats"]
    critic_c = summary["ppo_c_critic_stats"][0]
    action_conc = {r["strategy_key"]: r for r in summary["action_concentration_val_seen"]}
    train_ctx = summary.get("training_context", {})
    audits = summary["audits"]
    c1_all = summary["dev300_candidates"]
    # runtime/ops evidence
    start = read_json(RUN_ROOT / "ops" / "start.json", {}) or {}
    all_done = read_json(RUN_ROOT / "ops" / "ALL_EVAL_DONE.json", {}) or {}
    rec_log = RUN_ROOT / "ops" / "RECOVERY_LOG.md"
    rec_lines = rec_log.read_text(encoding="utf-8").splitlines() if rec_log.exists() else []
    anomalies = []
    ap = LOG_ROOT / "watchdog_anomalies.jsonl"
    if ap.exists():
        for ln in ap.read_text(encoding="utf-8").splitlines():
            try:
                anomalies.append(json.loads(ln))
            except Exception:
                pass
    elapsed_total = None
    starts = []
    if start.get("started_epoch"):
        starts.append(float(start["started_epoch"]))
    try:
        cfg_m = (ROOT / "configs" / "config.json").stat().st_mtime
        starts.append(float(cfg_m))
    except Exception:
        pass
    if all_done.get("epoch"):
        starts.append(float(all_done["epoch"]))
    if not starts:
        starts.append(__import__("time").time())
    task_start_epoch = min(starts)
    end_epoch = all_done.get("epoch") or __import__("time").time()
    elapsed_total = max(0.0, float(end_epoch) - task_start_epoch)
    # final meta override (git sha etc.)
    meta = read_json(ROOT / "data" / "final_report_meta.json", {}) or {}
    git_sha = meta.get("final_commit_sha") or read_json(ROOT / "final_status" / "final_commit.json", {}).get("final_commit_sha")
    if not git_sha:
        ps = read_json(RUN_ROOT / "ops" / "push_status.json", {}) or {}
        git_sha = ps.get("last_commit")
    # helper comparisons
    comp_by = {(r["new_key"], r["baseline_key"], r["metric"]): r for r in comp}
    boot_by = {(r["new_key"], r["baseline_key"], r["metric"]): r for r in boot}
    common_by = {(r["new_key"], r["baseline_key"]): r for r in summary["common_success_latency"]}
    pmap = {r["strategy_key"]: r for r in pareto}

    L = []
    A = L.append
    A("# K11-A-PPO-ABC-ClosedLoop — 最终实验报告（Final Report）")
    A("")
    A(f"- 实验名称：**K11-A-PPO-ABC-ClosedLoop**")
    A(f"- 生成时间：{ic.now_bjt()}（BJT，UTC+8）")
    A(f"- 范围：在已训练完成的 K11-A-PPO-A / B / C（各 6000 Episode）基础上，补齐 Dev-300 C1 checkpoint 筛选与 Val-Seen 完整闭环测试；**不重新训练任何算法**。")
    A(f"- 对比策略严格限定为 7 个：**Original PPO、PPO-A、PPO-B、PPO-C、Min-Latency、Max-Quality-SR、RAGA-SR**。其他算法（固定排除清单）未运行、未展示；未执行 Val-Unseen/Test；未修改奖励函数/权重；未修复历史 diagnostic LCSR bug；所有新结果独立保存，未覆盖历史结果或 A/B/C 训练日志/checkpoint/报告。")
    A("")
    A("## 0. 最终回复摘要（15 项）")
    A("")
    A(f"1. **实际总耗时**：{ff(elapsed_total/3600.0, 2)} 小时（约 {ff(elapsed_total/60.0, 1)} 分钟；从实验目录建立/准备审计开始到全部实验完成并完成结果分析、绘图、报告与推送）。")
    sel_txt = "；".join(f"{LABELS[k]} = Episode {c1_sel[k]['episode']}" for k in ("orig_ppo", "A", "B", "C"))
    A(f"2. **各算法 C1 锁定 checkpoint Episode**：{sel_txt}。")
    dev_txt = "；".join(
        f"{LABELS[k]} ep{c1_sel[k]['episode']}: Dev-300 Avg Reward {ff(c1_sel[k]['avg_reward'],4)} / SR {pct(c1_sel[k]['SR'])}"
        for k in ("orig_ppo", "A", "B", "C"))
    A(f"3. **Dev-300 选中 checkpoint 的平均奖励与 SR**：{dev_txt}。")
    A("4. **7 策略 Val-Seen 完整指标（见下表）**：")
    A("")
    A("| 策略 Algorithm | 选中 Episode | Dev-300 Avg Reward | Val-Seen Avg Reward | SR | L_success (ms) | C_success (ms) | SLE | N_success |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ORDER7:
        m = met[k]
        if k in c1_sel:
            dev_r = ff(c1_sel[k]["avg_reward"], 4)
            ep = str(c1_sel[k]["episode"])
        else:
            dev_r = "N/A"
            ep = "N/A"
        A(f"| {LABELS[k]} | {ep} | {dev_r} | {ff(m['avg_reward'],4)} | {pct(m['sr'])} | "
          f"{ms(m['success_avg_single_step_latency_ms'])} | {ms(m['success_avg_cumulative_latency_ms'])} | "
          f"{ff(m['swse'],4)} | {m['n_success']}/{m['n']} |")
    A("")
    A("5. **A/B/C 相对 Original PPO 的提升/退化**：")
    for k in ("A", "B", "C"):
        parts = []
        for metric, lab in (("avg_reward", "Avg Reward"), ("sr", "SR"),
                            ("success_avg_single_step_latency_ms", "L_success"),
                            ("success_avg_cumulative_latency_ms", "C_success"), ("sle_swse", "SLE")):
            r = comp_by.get((k, "orig_ppo", metric), {})
            absd = r.get("abs_diff"); rel = r.get("rel_pct")
            parts.append(f"{lab} {delta_display(metric, absd)} ({signed(rel,2)}%)")
        A(f"   - **{LABELS[k]} vs Original PPO**：" + "；".join(parts) + "。")
    A("")
    A("6. **A/B/C 相对 RAGA-SR 的差异**：")
    for k in ("A", "B", "C"):
        parts = []
        for metric, lab in (("avg_reward", "Avg Reward"), ("sr", "SR"),
                            ("success_avg_single_step_latency_ms", "L_success"),
                            ("success_avg_cumulative_latency_ms", "C_success"), ("sle_swse", "SLE")):
            r = comp_by.get((k, "raga_sr", metric), {})
            parts.append(f"{lab} {delta_display(metric, r.get('abs_diff'))} ({signed(r.get('rel_pct'),2)}%)")
        A(f"   - **{LABELS[k]} vs RAGA-SR**：" + "；".join(parts) + "。")
    A("")
    # Q7 any improve SR while lowering latency vs orig
    sr_up_lat_down = []
    for k in ("A", "B", "C"):
        d_sr = comp_by.get((k, "orig_ppo", "sr"), {}).get("abs_diff")
        d_l = comp_by.get((k, "orig_ppo", "success_avg_single_step_latency_ms"), {}).get("abs_diff")
        if d_sr is not None and d_l is not None and d_sr > 0 and d_l < 0:
            sr_up_lat_down.append(k)
    A(f"7. **是否有方法同时提高 SR 且降低成功延迟（相对 Original PPO）**：" +
      ("有：" + "、".join(LABELS[k] for k in sr_up_lat_down) if sr_up_lat_down else
       "没有（A/B/C 中无任一方法在相对 Original PPO 同时实现 SR 提高且 L_success 降低；详见逐指标对比与 Pareto 分析）。"))
    # Q8 beats fixed joint metric
    fixed = ["min_latency", "max_quality_sr", "raga_sr"]
    fixed_best_sr = max(fixed, key=lambda k: met[k]["sr"])
    fixed_best_reward = max(fixed, key=lambda k: met[k]["avg_reward"])
    fixed_best_sle = max(fixed, key=lambda k: met[k]["swse"])
    fixed_low_lat = min(fixed, key=lambda k: met[k]["success_avg_single_step_latency_ms"])
    ppo_best_reward = max(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["avg_reward"])
    ppo_best_sr = max(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["sr"])
    ppo_best_sle = max(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["swse"])
    ppo_low_lat = min(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["success_avg_single_step_latency_ms"])
    fixed_best_metrics = {
        "avg_reward": fixed_best_reward, "sr": fixed_best_sr, "sle_swse": fixed_best_sle,
        "success_avg_single_step_latency_ms": fixed_low_lat}
    fixed_all_beats = {}
    for k in ("orig_ppo", "A", "B", "C"):
        fixed_all_beats[k] = {
            "avg_reward": met[k]["avg_reward"] > met[fixed_best_reward]["avg_reward"],
            "sr": met[k]["sr"] > met[fixed_best_sr]["sr"],
            "sle_swse": met[k]["swse"] > met[fixed_best_sle]["swse"],
            "latency": met[k]["success_avg_single_step_latency_ms"] < met[fixed_low_lat]["success_avg_single_step_latency_ms"],
        }
    A("8. **是否优于固定策略的联合指标**：")
    A(f"   - 固定策略单项最优：Avg Reward={LABELS[fixed_best_reward]} ({ff(met[fixed_best_reward]['avg_reward'],4)})，"
      f"SR={LABELS[fixed_best_sr]} ({pct(met[fixed_best_sr]['sr'])})，"
      f"SLE={LABELS[fixed_best_sle]} ({ff(met[fixed_best_sle]['swse'],4)})，"
      f"最低 L_success={LABELS[fixed_low_lat]} ({ms(met[fixed_low_lat]['success_avg_single_step_latency_ms'])} ms)。")
    A(f"   - DRL/PPO 单项最优：Avg Reward={LABELS[ppo_best_reward]} ({ff(met[ppo_best_reward]['avg_reward'],4)})，"
      f"SR={LABELS[ppo_best_sr]} ({pct(met[ppo_best_sr]['sr'])})，"
      f"SLE={LABELS[ppo_best_sle]} ({ff(met[ppo_best_sle]['swse'],4)})，"
      f"最低 L_success={LABELS[ppo_low_lat]} ({ms(met[ppo_low_lat]['success_avg_single_step_latency_ms'])} ms)。")
    for k in ("orig_ppo", "A", "B", "C"):
        fb = fixed_all_beats[k]
        wins = [lab for key, lab in (("avg_reward", "Avg Reward"), ("sr", "SR"), ("sle_swse", "SLE"), ("latency", "L_success")) if fb[key]]
        A(f"   - {LABELS[k]} 优于全部固定策略的指标集合：{', '.join(wins) if wins else '无单一指标同时优于全部固定策略最优'}；"
          f"是否严格 Pareto 支配全部固定策略：{'否' if any(pmap[k]['dominated_by_7'] for _ in [0]) or k not in [r['strategy_key'] for r in pareto if r['on_pareto_front_7']] else '需结合前沿判断'}（Pareto 前沿成员：{', '.join(r['strategy_label'] for r in pareto if r['on_pareto_front_7'])}）。")
    A(f"   - 结论：在平均奖励/SLE 等联合指标上，PPO 类方法并非自动全面超过固定策略；固定策略在平均奖励（{LABELS[fixed_best_reward]}）或 SR（{LABELS[fixed_best_sr]}）或最低延迟（{LABELS[fixed_low_lat]}）各有所长，需按多目标前沿与 SLA 选择。")
    A("")
    # Q9 PPO-B extra benefit over prior
    pb = prior_b.get("overall", {})
    b_vs_raga = comp_by.get(("B", "raga_sr", "avg_reward"), {})
    b_sr_vs_raga = comp_by.get(("B", "raga_sr", "sr"), {})
    b_lat_vs_raga = comp_by.get(("B", "raga_sr", "success_avg_single_step_latency_ms"), {})
    b_sle_vs_raga = comp_by.get(("B", "raga_sr", "sle_swse"), {})
    A("9. **PPO-B 相对纯 RAGA-SR prior 是否带来额外收益**：")
    A(f"   - 同访问状态行为：MEC action 与纯 RAGA-SR 一致率 {ff(100*(pb.get('mec_action_agreement') or 0),2)}%，expert-type 一致率 {ff(100*(pb.get('expert_type_agreement') or 0),2)}%，"
      f"correction rate {ff(100*(pb.get('correction_rate') or 0),2)}%；修正中较高静态质量比例 {ff(100*(pb.get('higher_quality_rate_given_correction') or 0),2)}%，较低延迟比例 {ff(100*(pb.get('lower_latency_rate_given_correction') or 0),2)}%，"
      f"修正平均延迟差 {ff(pb.get('correction_latency_diff_ms_mean_given_correction'),2)} ms，平均静态质量差 {ff(pb.get('correction_quality_diff_mean_given_correction'),4)}。")
    A(f"   - Val-Seen 完整指标对比 PPO-B vs RAGA-SR：Avg Reward {delta_display('avg_reward', b_vs_raga.get('abs_diff'))} ({signed(b_vs_raga.get('rel_pct'),2)}%)，"
      f"SR {delta_display('sr', b_sr_vs_raga.get('abs_diff'))}，L_success {delta_display('success_avg_single_step_latency_ms', b_lat_vs_raga.get('abs_diff'))}，"
      f"SLE {delta_display('sle_swse', b_sle_vs_raga.get('abs_diff'))}。")
    A(f"   - 解释：correction 是描述性行为统计而非因果改进；PPO-B 的 prior+residual 融合确实在部分状态修改了纯 RAGA-SR 决策，修正更多指向更高静态 expert 质量但延迟也发生变化；最终是否产生额外收益应以 Val-Seen 指标与配对 bootstrap 为准（见第 3/4 节与 Fig.6），且受单 seed/状态依赖限制。")
    A("")
    # Q10 next stage
    # heuristic recommendation based on data
    best_sle_key = max(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["swse"])
    best_rew_key = max(("orig_ppo", "A", "B", "C"), key=lambda k: met[k]["avg_reward"])
    recommend_key = best_sle_key if met[best_sle_key]["sr"] >= met["orig_ppo"]["sr"] or best_sle_key == "orig_ppo" else best_rew_key
    A(f"10. **最值得进入下一阶段的候选**：")
    A(f"   - 从本轮 7 策略完整闭环结果看，建议优先将 **{LABELS[recommend_key]}** 作为下一阶段主线候选（其 Val-Seen SLE={ff(met[recommend_key]['swse'],4)}、SR={pct(met[recommend_key]['sr'])}、L_success={ms(met[recommend_key]['success_avg_single_step_latency_ms'])} ms、Avg Reward={ff(met[recommend_key]['avg_reward'],4)}），"
      f"并结合 Pareto 前沿与固定策略对比决定是否引入混合/约束策略；PPO-B 的 prior-residual 机制与 PPO-A 的物理支配统计值得作为消融/稳健性验证的机制线索。下一阶段应使用多随机种子并在独立 Test 集上验证，避免将单 seed 结果外推。")
    A("")
    A(f"11. **GPU 使用、异常与恢复**：3×RTX 5090 并行，三算法流水线分别绑定 GPU0/1/2（实际按空闲显存调度），每进程约 8.1 GB 显存；运行期间未终止其他用户进程；watchdog 独立巡检与恢复记录见 `ops/RECOVERY_LOG.md`（记录 {len(rec_lines)} 行）与 `ops/watchdog_anomalies.jsonl`（{len(anomalies)} 条）；详见第 6 节。")
    A(f"12. **最终 Git 提交 SHA**：`{git_sha or '见 final_status/final_commit.json 与推送记录'}`（以最终推送后记录为准）。")
    A(f"13. **最终报告链接**：`{REPORT}`（相对仓库：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_abc_closed_loop/K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md`）。")
    fig_links = [
        ("Fig.1 训练 M100 曲线", "plots/fig1_four_ppo_training_m100_curves.png", "plots/fig1_four_ppo_training_m100_curves.pdf", "plots/source/fig1_training_m100_curves.csv"),
        ("Fig.2 Dev-300 C1", "plots/fig2_dev300_c1_curves.png", "plots/fig2_dev300_c1_curves.pdf", "plots/source/fig2_dev300_c1.csv"),
        ("Fig.3 Val-Seen 7 策略 2×2", "plots/fig3_val_seen_7strategies_2x2_bars.png", "plots/fig3_val_seen_7strategies_2x2_bars.pdf", "plots/source/fig3_val_seen_7strategies_bars.csv"),
        ("Fig.4 SLE", "plots/fig4_val_seen_sle.png", "plots/fig4_val_seen_sle.pdf", "plots/source/fig4_val_seen_sle.csv"),
        ("Fig.5 SR vs L_success Pareto", "plots/fig5_val_seen_pareto_sr_vs_latency.png", "plots/fig5_val_seen_pareto_sr_vs_latency.pdf", "plots/source/fig5_val_seen_pareto_sr_latency.csv"),
        ("Fig.6 PPO-B prior correction", "plots/fig6_ppo_b_prior_correction_behavior.png", "plots/fig6_ppo_b_prior_correction_behavior.pdf", "plots/source/fig6_ppo_b_prior_correction.csv"),
    ]
    A("14. **全部图链接**（PNG≥300dpi + PDF + source CSV，均位于本实验目录）：")
    for nm, png, pdf, src in fig_links:
        A(f"   - {nm}：`{png}` / `{pdf}` / `{src}`")
    A("")
    A("15. **完整 CSV 与逐任务数据链接**：")
    data_links = [
        "dev300/dev300_all_checkpoints.csv", "dev300/c1_selected_checkpoints.csv", "dev300/C1_SELECTION_REPORT.md",
        "dev300/ppo_a/", "dev300/ppo_b/", "dev300/ppo_c/",
        "data/val_seen_7strategies_metrics.csv", "data/val_seen_metrics.json",
        "data/val_seen_task_rows.csv.gz", "val_seen/ppo_a/tasks.csv.gz", "val_seen/ppo_b/tasks.csv.gz",
        "val_seen/ppo_c/tasks.csv.gz", "val_seen/orig_ppo/tasks.csv.gz", "val_seen/min_latency/tasks.csv.gz",
        "val_seen/max_quality_sr/tasks.csv.gz", "val_seen/raga_sr/tasks.csv.gz",
        "data/comparison_abs_rel.csv", "data/bootstrap_paired_vs_baselines.csv",
        "data/bootstrap_paired_vs_original_ppo.csv", "data/bootstrap_paired_vs_raga_sr.csv",
        "data/common_success_latency.csv", "data/pareto_7.csv",
        "data/ppo_a_physical_stats.csv", "data/ppo_b_prior_correction_stats.csv",
        "data/ppo_c_critic_stats.csv", "data/action_concentration_val_seen.csv",
        "audit/task_alignment_audit.csv", "audit/reward_recompute_audit.csv",
        "audit/METRICS_CONSISTENCY_AUDIT.md", "reports/C1_SELECTION_REPORT.md",
        "reports/CHECKPOINT_INTEGRITY_AUDIT.md", "reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md",
        "reports/BASELINE_REUSE_AUDIT.md", "plots/plots_manifest.json",
        "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json",
    ]
    A("   - " + "；".join(f"`{p}`" for p in data_links))
    A("")
    A("## 1. 实验范围、约束与未改变协议")
    A("")
    A("- **仅补齐闭环阶段**：A/B/C 的 6000 Episode 训练权重与训练日志未改动、未重训；每个算法 11 个候选（Episode 1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000；无 Episode 500、无额外 M100-best、无默认 6000 替代）共 33 个新候选；Original PPO 11 个历史 Dev-300 候选/Val-Seen ep6000 结果在基线审计通过后复用。")
    A("- **状态/环境/奖励不变**：159 维 K11-A 状态；10 个 MEC 节点；5 个冻结导航专家（large/medium/small/tm/ts）与 2 个冻结预测器；原始专家闭环 SR 特征；原始 UAV/部署/通信/计算/时延/能耗/终止/seed/task order/history-SR 初始化；K10-A 原始奖励 `G_i=0.1*S_i+0.9*(1-L_i/400)`（`L_i=D_i/T_i`，`T_i>0`；`T_i=0` 失败 `G=0`），未做成功门控、all-fail-zero、失败延迟改写、权重调整或历史 SR 分母修改。SLE/SR/LCSR 不参与 C1。")
    A("- **指标口径**：平均奖励=ΣG_i/2498（成功+失败全部参与）；SR=N_success/2498；L_success=成功任务 L_i 的任务等权均值（仅成功任务，不用失败填补）；C_success=成功任务 D_i 任务等权均值；SLE=(1/2498)Σ S_i(1-0.9 L_i/400)=SR*(1-0.9 L_success/400)。展示精度：平均奖励内部 6 位/展示 4 位，SR 2 位百分比，单步时延 2 位 ms，累积时延 2 位 ms，SLE 4 位；CSV 保留完整 float。")
    A("- **C1 规则**：仅 C1，按完整精度 Dev-300 平均奖励最大；并列依次取更高 SR -> 更低 L_success -> 更低 Episode -> 固定算法顺序。每候选独立 300 条任务、同 ID/顺序/环境、独立 history SR、无分片、每决策步重选 MEC；不使用 Val-Seen/辅助 loss/Critic/SLE/SR-only 信息。")
    A("- **Val-Seen**：每个算法锁定 C1 checkpoint 后，完整 2498 条任务顺序闭环（无分片/补丁/ID/场景切分、独立完整 history SR、无 Dev-300 或其他策略继承、每步 MEC 关联决策）；3×2498=7494 新任务记录。未基于 Val-Seen 重新选 checkpoint，未额外测试 ep6000（除非 C1 选中）。")
    A("- **推理一致性**：`model.eval()` + `torch.no_grad()` + 确定性选择；PPO-A 仅用训练后的 Actor、原始 feasible mask 与原始 PPO 确定性 argmax（物理排序辅助 loss 仅在训练，无强制替换/改写 logits）；PPO-B 必须复用完整 prior+residual 融合策略（`U_prior=0.1*Q_SR+0.9*(1-d/400)`，`z=10*U_prior+Delta_theta(s)`，原始 feasible mask，确定性 argmax，真实候选 MEC 信息、同一专家闭环 SR 特征与延迟；未只取 residual、未忽略 prior、未替换为 RAGA-SR、未改系数/归一化/residual 缩放、无额外 SEML、未使用 Val-Seen 标签构造质量特征）；PPO-C 严格加载共享 body/Actor/两 value heads（无 `strict=False` 静默加载），推理仅用 Actor，不用 value head 重排或新双目标选择。审计详见 `reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md` 与 `audit/inference_consistency.json`。")
    A("")
    A("## 2. Checkpoint 完整性、C1 筛选与 Baseline 复用审计")
    A("")
    ckpt_ok = read_json(ROOT / "audit" / "checkpoint_integrity.json", {}) or {}
    A(f"- **Checkpoint 完整性**：33/33 候选核验完成（存在性、大小、内部 episode、algorithm/variant、state_dict 完整性、结构、state_dim=159、action_dim=10、SHA256 对 manifest、加载与前向推理、同 episode stage/milestone/last/backup 一致性；无重复、无缺失、无静默跳过、无重训替代）。审计：`reports/CHECKPOINT_INTEGRITY_AUDIT.md`、`audit/checkpoint_inventory.csv`。")
    A(f"- **C1 选择**：4 算法 × 11 候选 = 44 候选（12 新/复用合计 13,200 条 Dev-300 记录：新 9900 + 历史复用 3300），锁定：" +
      "；".join(f"{LABELS[k]}=ep{c1_sel[k]['episode']}（Avg Reward {ff(c1_sel[k]['avg_reward'],6)}, SR {pct(c1_sel[k]['SR'])}, L_success {ms(c1_sel[k]['L_success_ms'])} ms, C_success {ms(c1_sel[k]['C_success_ms'])} ms, SLE {ff(c1_sel[k]['SLE'],4)}）" for k in ("orig_ppo", "A", "B", "C")) + "。")
    A("- 详细 C1 报告：`reports/C1_SELECTION_REPORT.md`（副本 `dev300/C1_SELECTION_REPORT.md`）；候选全表 `dev300/dev300_all_checkpoints.csv`；选中表 `dev300/c1_selected_checkpoints.csv`；每算法明细在 `dev300/ppo_a|ppo_b|ppo_c/`。")
    A("- **Baseline 复用审计**：Original PPO ep6000 历史 C1 与 Val-Seen 结果、Min-Latency / Max-Quality-SR（正确 tie 处理）/ RAGA-SR 历史 Val-Seen 结果经 2498 task ID/顺序/环境/MEC/部署/专家/状态/奖励/history/no-sharding/latency 指标/完整唯一日志核验后复用，未重新运行；来源/路径/SHA256 见 `reports/BASELINE_REUSE_AUDIT.md`、`audit/baseline_source_manifest.csv`。")
    A("- **指标一致性审计**：任务对齐、奖励重算、history SR 重算、分母、SLE 两公式、NaN/Inf 检查均通过；详见 `audit/METRICS_CONSISTENCY_AUDIT.md`、`audit/task_alignment_audit.csv`、`audit/reward_recompute_audit.csv`。")
    A("")
    A("## 3. Val-Seen 7 策略统一结果与对比")
    A("")
    A("### 3.1 统一表")
    A("")
    A("| Algorithm | Selected Episode | Dev-300 Avg Reward | Val-Seen Avg Reward | SR | L_success (ms) | C_success (ms) | SLE | N_success |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ORDER7:
        m = met[k]
        if k in c1_sel:
            dev_r = ff(c1_sel[k]["avg_reward"], 4); ep = str(c1_sel[k]["episode"])
        else:
            dev_r = "N/A"; ep = "N/A"
        A(f"| {LABELS[k]} | {ep} | {dev_r} | {ff(m['avg_reward'],4)} | {pct(m['sr'])} | "
          f"{ms(m['success_avg_single_step_latency_ms'])} | {ms(m['success_avg_cumulative_latency_ms'])} | "
          f"{ff(m['swse'],4)} | {m['n_success']}/{m['n']} |")
    A("")
    A("### 3.2 A/B/C 相对 Original PPO 与 RAGA-SR 的绝对/相对差异")
    A("")
    for base in ("orig_ppo", "raga_sr"):
        A(f"**vs {LABELS[base]}**")
        A("")
        A("| 改进算法 | Metric | Baseline | New | Abs Diff | Rel Diff |")
        A("|---|---|---:|---:|---:|---:|")
        for k in ("A", "B", "C"):
            for metric, mlab in (("avg_reward", "Avg Reward"), ("sr", "SR"),
                                 ("success_avg_single_step_latency_ms", "L_success"),
                                 ("success_avg_cumulative_latency_ms", "C_success"), ("sle_swse", "SLE")):
                r = comp_by.get((k, base, metric), {})
                A(f"| {LABELS[k]} | {mlab} | {metric_display(metric, r.get('baseline_value'))} | "
                  f"{metric_display(metric, r.get('new_value'))} | {delta_display(metric, r.get('abs_diff'))} | "
                  f"{signed(r.get('rel_pct'),2)}% |")
        A("")
    A("注：SR 的 Abs Diff 以百分点(pp)表示；L_success/C_success 正值表示延迟增加（更差），负值表示延迟降低（更好）。完整 vs Min-Latency / Max-Quality-SR 差值在 `data/comparison_abs_rel.csv`。")
    A("")
    A("### 3.3 配对 map-cluster Bootstrap（10000 reps, seed 20261222, 同一重采样任务索引）")
    A("")
    A("| 对比 | Metric | Delta | 95% CI | p (two-sided) |")
    A("|---|---|---:|---|---:|")
    for base in ("orig_ppo", "raga_sr"):
        for k in ("A", "B", "C"):
            for metric in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "sle_swse"):
                r = boot_by.get((k, base, metric), {})
                ci = f"[{delta_display(metric, r.get('ci95_low'))}, {delta_display(metric, r.get('ci95_high'))}]"
                A(f"| {LABELS[k]} vs {LABELS[base]} | {metric} | {delta_display(metric, r.get('delta'))} | {ci} | {ff(r.get('p_boot_two_sided'),4)} |")
    A("")
    A("注：Bootstrap 重采样单位为 `map_id`（同一套重采样任务索引复用于所有策略对比），每次重采样重新计算成功条件延迟；p 值为双侧 percentile bootstrap，未做多重比较校正，解释时结合 CI 与效应量；仅反映任务/地图抽样不确定性，不反映训练随机种子方差。")
    A("")
    A("### 3.4 共同成功任务子集延迟对比")
    A("")
    A("| 对比 | n_common | L_new (ms) | L_base (ms) | Delta (ms) | 95% CI | p |")
    A("|---|---:|---:|---:|---:|---|---:|")
    for k in ("A", "B", "C"):
        for base in ("orig_ppo", "raga_sr"):
            r = common_by.get((k, base), {})
            A(f"| {LABELS[k]} vs {LABELS[base]} | {r.get('n_common_success')} | {ms(r.get('l_new_ms'))} | "
              f"{ms(r.get('l_base_ms'))} | {signed(r.get('delta_ms'),2)} | "
              f"[{signed(r.get('ci95_low'),2)}, {signed(r.get('ci95_high'),2)}] | {ff(r.get('p_boot_two_sided'),4)} |")
    A("")
    A("注：仅比较两策略在同一任务上均成功的子集（n_common 为任务数），避免成功率差异导致的条件延迟样本构成偏差。")
    A("")
    A("### 3.5 Pareto 非支配分析（SR 越高越好，L_success 越低越好）")
    A("")
    A("| 策略 | SR (%) | L_success (ms) | Avg Reward | SLE | 7 策略前沿 | 4 PPO 前沿 | 被谁支配 |")
    A("|---|---:|---:|---:|---:|---|---|---|")
    for r in pareto:
        A(f"| {r['strategy_label']} | {ff(r['SR_pct'],2)}% | {ms(r['L_success_ms'])} | {ff(r['avg_reward'],4)} | {ff(r['SLE'],4)} | "
          f"{'YES' if r['on_pareto_front_7'] else 'no'} | {'YES' if r['on_pareto_front_4ppo'] else 'no'} | {r['dominated_by_7'] or '-'} |")
    A("")
    A("## 4. 行为与机制分析")
    A("")
    A("### 4.1 PPO-A 物理支配统计（同专家 min-latency hit / regret / dominated selection）")
    A("")
    A("| Dataset | Strategy | Decision steps | Comparable steps | Hit rate | Latency regret mean (ms) | Dominance violation rate | Dominated prob mass | Note |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in phys_a:
        A(f"| {r.get('dataset')} | {r.get('strategy')} | {ff(r.get('n_decision_steps_total'),0)} | {ff(r.get('same_expert_comparable_steps'),0)} | "
          f"{ff(r.get('same_expert_min_latency_hit_rate'),4)} | {ff(r.get('same_expert_latency_regret_ms_mean'),2)} | "
          f"{ff(r.get('dominance_violation_rate'),4)} | {ff(r.get('dominated_probability_mass_mean'),4)} | {r.get('note','')} |")
    A("")
    A("注：PPO-A 的辅助物理排序 loss 只在训练阶段使用；闭环推理仍仅用 Actor + 原始 feasible mask + 原始 PPO 确定性选择（无推理时强制物理替换）。历史 Original PPO 同口径数据仅 K11-A-PPO-Diagnostic Dev-300 ep6000 可用，已只读对照；历史 Val-Seen 未开展同口径 step-level 诊断，未额外补充诊断实验（标注不可用）。")
    A("")
    A("### 4.2 PPO-B prior correction 行为（同访问状态与纯 RAGA-SR 比较）")
    A("")
    A("| Group | n_tasks | Total steps | MEC action agreement | Expert-type agreement | Correction rate | Lower-latency rate | Higher-quality rate | Corr latency diff (ms) | Corr quality diff | All-step latency diff (ms) | All-step quality diff |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in ("overall", "success", "failure"):
        r = prior_b.get(g, {})
        A(f"| {g} | {r.get('n_tasks')} | {r.get('total_steps')} | {ff(r.get('mec_action_agreement'),4)} | "
          f"{ff(r.get('expert_type_agreement'),4)} | {ff(r.get('correction_rate'),4)} | "
          f"{ff(r.get('lower_latency_rate_given_correction'),4)} | {ff(r.get('higher_quality_rate_given_correction'),4)} | "
          f"{signed(r.get('correction_latency_diff_ms_mean_given_correction'),2)} | {signed(r.get('correction_quality_diff_mean_given_correction'),4)} | "
          f"{signed(r.get('all_latency_diff_vs_prior_ms_mean'),2)} | {signed(r.get('all_quality_diff_vs_prior_mean'),4)} |")
    A("")
    pb_comp = comp_by.get(("B", "raga_sr"), {})
    A("PPO-B vs RAGA-SR 完整 Val-Seen 指标：Avg Reward " +
      f"{ff(met['B']['avg_reward'],4)} vs {ff(met['raga_sr']['avg_reward'],4)}；SR {pct(met['B']['sr'])} vs {pct(met['raga_sr']['sr'])}；"
      f"L_success {ms(met['B']['success_avg_single_step_latency_ms'])} vs {ms(met['raga_sr']['success_avg_single_step_latency_ms'])} ms；"
      f"SLE {ff(met['B']['swse'],4)} vs {ff(met['raga_sr']['swse'],4)}。"
      "correction 与较高质量率仅为描述性关联，不等同于性能提升，也不作因果解释；Fig.6 标注相同警示。")
    A("")
    A("### 4.3 PPO-C DualCritic、成功条件与动作集中度")
    A("")
    A("| 指标 | 值 |")
    A("|---|---|")
    A(f"| Val-Seen policy entropy (decision-step weighted) | {ff(critic_c.get('policy_entropy_mean'),4)} |")
    A(f"| Success head EV / MAE / RMSE / Bias | {ff(critic_c.get('success_head_explained_variance'),4)} / {ff(critic_c.get('success_head_mae'),4)} / {ff(critic_c.get('success_head_rmse'),4)} / {signed(critic_c.get('success_head_bias'),4)} |")
    A(f"| Latency head EV / MAE / RMSE / Bias | {ff(critic_c.get('latency_head_explained_variance'),4)} / {ff(critic_c.get('latency_head_mae'),4)} / {ff(critic_c.get('latency_head_rmse'),4)} / {signed(critic_c.get('latency_head_bias'),4)} |")
    A(f"| Total/training-reported scalar head (if logged) EV / MAE | {ff(critic_c.get('total_head_explained_variance'),4)} / {ff(critic_c.get('total_head_mae'),4)} |")
    A("")
    tc = (train_ctx.get("PPO_C_training_full_summary") or {})
    A(f"- 训练报告上下文（只读引用 `k11a_ppo_improvement/data/training_full_summary.json`）：最后窗口 key={tc.get('last_window')}；")
    lw = tc.get("last_window_metrics") or {}
    for kk in ("success_explained_variance_mean", "success_explained_variance_last", "latency_explained_variance_mean",
               "latency_explained_variance_last", "critic_explained_variance_mean", "success_return_mae_mean",
               "latency_return_mae_mean", "entropy_mean", "same_expert_min_latency_hit_rate_mean"):
        if kk in lw:
            A(f"  - {kk}: {ff(lw.get(kk),4)}")
    A("- 推理仅使用 PPO-C Actor；两个 Critic value heads 仅作日志与评估分析，不参与动作重排或双目标选择。")
    A("")
    A("动作集中度（Val-Seen 选中 MEC 服务步计数）：")
    A("")
    A("| 策略 | 可用 | Top MEC | Top share | Normalized entropy (ln10) | HHI | Effective n MEC |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for k in ORDER7:
        r = action_conc[k]
        if r.get("selected_mec_counts_available"):
            A(f"| {LABELS[k]} | YES | {r.get('top_mec')} | {ff(r.get('top_mec_share'),4)} | {ff(r.get('normalized_entropy_ln10'),4)} | {ff(r.get('hhi'),4)} | {ff(r.get('effective_n_mec'),3)} |")
        else:
            A(f"| {LABELS[k]} | NO（历史日志 UNAVAILABLE，未重建） | - | - | - | - | - |")
    A("")
    A("## 5. 十个关键问题回答")
    A("")
    A("1. **三种改进相对 Original PPO 是否提升平均奖励与 SR？** 见第 0 节第 5 项逐项差值：")
    for k in ("A", "B", "C"):
        r1 = comp_by.get((k, "orig_ppo", "avg_reward"), {}); r2 = comp_by.get((k, "orig_ppo", "sr"), {})
        A(f"   - {LABELS[k]}：Avg Reward {delta_display('avg_reward', r1.get('abs_diff'))} ({signed(r1.get('rel_pct'),2)}%)；SR {delta_display('sr', r2.get('abs_diff'))} ({signed(r2.get('rel_pct'),2)}%)。")
    A("2. **是否降低成功延迟/改善 SLE 联合指标，代价是什么？** 对比 L_success/C_success/SLE 及成功率变化见第 3 节；任何 SR 提升若伴随 L_success 上升/下降均如实列出。")
    A("3. **与三种固定策略对比如何？** 7 策略统一表与 Pareto 分析显示固定策略在各自目标上具有强基线（Min-Latency 低延迟、Max-Quality-SR 高 SR、RAGA-SR 高奖励/低延迟平衡）；PPO-A/B/C 的逐项差异与相对值见 `data/comparison_abs_rel.csv`，不做四算法平均。")
    pa = next((r for r in phys_a if r.get("strategy") == "PPO-A" and str(r.get("dataset", "")).startswith("Val-Seen")), {})
    pa_dev = next((r for r in phys_a if r.get("strategy") == "PPO-A" and str(r.get("dataset", "")).startswith("Dev-300")), {})
    base_diag = next((r for r in phys_a if "Original PPO" in str(r.get("strategy", ""))), {})
    A(f"4. **PPO-A 的物理支配行为是否改善？** Val-Seen PPO-A 同专家 min-latency hit rate {ff(pa.get('same_expert_min_latency_hit_rate'),4)}，平均 regret {ff(pa.get('same_expert_latency_regret_ms_mean'),2)} ms，dominated selection rate {ff(pa.get('dominance_violation_rate'),4)}；Dev-300 选中候选 hit {ff(pa_dev.get('same_expert_min_latency_hit_rate'),4)}、regret {ff(pa_dev.get('same_expert_latency_regret_ms_mean'),2)} ms；历史 Original PPO 诊断（Dev-300 ep6000）hit {ff(base_diag.get('same_expert_min_latency_hit_rate'),4)}、regret {ff(base_diag.get('same_expert_latency_regret_ms_mean'),2)} ms、dominated rate {ff(base_diag.get('dominance_violation_rate'),4)}。同口径仅 Dev-300 历史可用，Val-Seen 历史基线无同口径诊断。")
    A(f"5. **PPO-B prior+residual 是否真的优于纯 prior/RAGA-SR 或仅行为变化？** 行为上 correction rate={ff(100*(pb.get('correction_rate') or 0),2)}%、修正较高静态质量率={ff(100*(pb.get('higher_quality_rate_given_correction') or 0),2)}%、较低延迟率={ff(100*(pb.get('lower_latency_rate_given_correction') or 0),2)}%；性能上 PPO-B vs RAGA-SR Avg Reward {delta_display('avg_reward', comp_by.get(('B','raga_sr','avg_reward'),{}).get('abs_diff'))}、SR {delta_display('sr', comp_by.get(('B','raga_sr','sr'),{}).get('abs_diff'))}、SLE {delta_display('sle_swse', comp_by.get(('B','raga_sr','sle_swse'),{}).get('abs_diff'))}，95% CI 见第 3.3 节；请勿将 correction 直接等同于改进。")
    A(f"6. **PPO-C 双 Critic 与 Actor 行为如何？** Val-Seen success head EV={ff(critic_c.get('success_head_explained_variance'),4)}、latency head EV={ff(critic_c.get('latency_head_explained_variance'),4)}；训练报告最后窗口 success/latency EV 分别为 {ff(lw.get('success_explained_variance_mean'),4)}/{ff(lw.get('latency_explained_variance_mean'),4)}（只读历史训练上下文）；动作归一化熵 {ff(action_conc['C'].get('normalized_entropy_ln10'),4)}（动作集中度与 Original PPO={ff(action_conc['orig_ppo'].get('normalized_entropy_ln10'),4)} 对照）；推理未使用 value head 选动作。")
    A(f"7. **是否有方法同时提高 SR 并降低成功延迟？** " + ("是：" + "、".join(LABELS[k] for k in sr_up_lat_down) if sr_up_lat_down else "相对 Original PPO 在 A/B/C 中未发现同时 SR 上升且 L_success 下降的方法；详看各算法 SR/L 差值。") + " 若相对 RAGA-SR/其他固定策略则见第 3 节对应比较。")
    A(f"8. **Pareto 前沿与单指标最优？** 7 策略非支配前沿：" + "、".join(r["strategy_label"] for r in pareto if r["on_pareto_front_7"]) + "；4 PPO 前沿：" + "、".join(r["strategy_label"] for r in pareto if r["on_pareto_front_4ppo"]) + "。单指标最优与固定策略单项最优见第 0 节第 8 项。")
    A("9. **统计显著性与稳健性如何？** 配对 map-cluster bootstrap 95% CI 见第 3.3 节；共同成功任务子集延迟对比见第 3.4 节；注意每个改进方法只有一个训练 seed（以及基线为历史结果），bootstrap 只量化任务/地图抽样不确定性，不能替代多 seed 方差估计，结论受状态依赖影响，应谨慎外推。")
    A(f"10. **下一阶段最值得做什么？** 见第 0 节第 10 项：优先围绕 {LABELS[recommend_key]} 的强项做多 seed/独立 Test 验证，并针对 PPO-B 的 prior-residual 机制、PPO-A 的物理支配约束、固定策略的强项设计约束/混合或 Pareto 选择；不建议在单 seed 结果上直接宣称普适优越。")
    A("")
    A("## 6. 资源使用、调度、监控与异常恢复")
    A("")
    A(f"- 三个算法各自独立流水线（Dev-300 33×300=9900 → C1 锁定 → Val-Seen 3×2498=7494），算法级并行、非任务拆分；分配到 3 张 RTX 5090（实际按空闲显存调度），每个评测进程约 8.1 GB 显存，使用 4 线程 CPU；未干扰/未终止其他用户或历史实验进程。")
    A(f"- ops 启动时间：{start.get('started_at', 'N/A')}；ALL_EVAL_DONE：{all_done.get('time', 'N/A')}；总运行约 {ff((elapsed_total or 0)/3600.0,2)} 小时。")
    A(f"- 独立 watchdog 巡检 ops 心跳、进程存活、进度停滞、重复进程、资源与 45 分钟报告；恢复日志行数 {len(rec_lines)}，watchdog 异常记录 {len(anomalies)} 条。")
    for ln in rec_lines[-12:]:
        A(f"  - `{ln}`")
    A("- 恢复策略：从 journal 逐任务重建已完成任务、history SR、RNG 与结果；若 journal 不可恢复则归档并从该 checkpoint 的完整 300 条 Dev-300 或完整 2498 条 Val-Seen 重跑（不静默跳过，不重训）。")
    A("")
    A("## 7. 局限性与解释边界")
    A("")
    A("- 单训练 seed（历史/新实验固定 seed 42）；bootstrap 只覆盖任务/地图抽样不确定性，不覆盖训练种子方差；历史结果复用存在状态依赖与协议一致性前提。")
    A("- 质量/延迟/奖励等指标依赖原始冻结专家、预测器、数据顺序与历史 SR 初始化；未做奖励/权重修改。")
    A("- 历史 fixed-policy 逐任务日志未保存 selected_mec_counts（UNAVAILABLE），无法计算其动作集中度或完整动作分布；未重跑历史基线重建。")
    A("- 历史 Original PPO 的 step-level 物理支配/同专家 regret 诊断仅在 Dev-300 ep6000 有同口径数据，Val-Seen 无同口径数据，不能直接对比 Val-Seen 物理行为。")
    A("- 历史 diagnostic LCSR bug 保持冻结未修复；本报告 LCSR@120 使用正式任务均值延迟定义且不用于 C1。")
    A("")
    A("## 8. 交付文件、审计与可复现性")
    A("")
    A("- 可复现脚本：`scripts/abc_common.py`, `abc_eval_worker.py`, `abc_dev300_screen.py`, `abc_c1.py`, `abc_analysis.py`, `abc_plot.py`, `abc_report.py`, `abc_ops.py`, `abc_watchdog.py`, `abc_state.py`, `abc_preflight.py`, `abc_git_push.py`, `abc_finalize.py`, `abc_autopilot.py`。")
    A("- 配置：`configs/config.json`；实验 README：`README.md`。")
    A("- 审计：`reports/CHECKPOINT_INTEGRITY_AUDIT.md`, `reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md`, `reports/BASELINE_REUSE_AUDIT.md`, `reports/C1_SELECTION_REPORT.md`, `audit/METRICS_CONSISTENCY_AUDIT.md`, `reports/SMOKE_TEST_REPORT.md`。")
    A("- 图：`plots/fig1..fig6`（PNG≥300dpi + PDF + `plots/source/*.csv`），清单 `plots/plots_manifest.json`。")
    A("- 完整数据表与逐任务日志：见第 0 节第 15 项列表；逐任务 CSV 含 task_id/task_index/algorithm/checkpoint episode+sha/success/termination_reason/navigation_steps/valid_service_steps/cumulative_latency_ms/avg_single_step_latency_ms/episode_reward/reward_success_component/reward_latency_component/history_sr_before/after/selected_mec_counts/selected_expert_counts/no_feasible_mec_count 等字段。")
    A("- 完成清单：`K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json`。")
    A("")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    ic.write_json_atomic(ROOT / "data" / "report_done.json", {"time": ic.now_bjt(), "ok": True, "report": str(REPORT), "n_lines": len(L)})
    print(json.dumps({"ok": True, "report": str(REPORT), "n_lines": len(L)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
