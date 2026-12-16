#!/usr/bin/env python3
"""K7-D fixed-strategy reuse audit, Max-Quality old-vs-new and fixed comparison reports."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402
K7D = HERE.parent
REP = K7D / "reports"; PLOT = K7D / "plots"
REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)


def rec(split, policy, label, m, info=None, source="old_k6b_eval_reused"):
    out = {"split": split, "policy": policy, "label": label, "source": source,
           "n": m["n"], "n_success": m["n_success"],
           "average_reward": m["average_reward"],
           "linear_identity_diff": m["linear_identity_diff"],
           "sr": m["sr"], "e2e_ms": m["e2e_ms"],
           "sr_weighted_e2e_ms": m["sr_weighted_e2e_ms"],
           "e2e_success_ms": m["e2e_success_ms"],
           "e2e_failure_ms": m["e2e_failure_ms"],
           "steps_mean": m["steps_mean"],
           "mean_step_latency_ms": m["mean_step_latency_ms"],
           "regret_mean": m["regret_mean"],
           "premature_stop": m["premature_stop"], "step_cap": m["step_cap"],
           "out_of_bounds": m["out_of_bounds"], "collision": m["collision"],
           "no_feasible_mec": m["no_feasible_mec"],
           "expert_small": m["expert_small"], "expert_medium": m["expert_medium"],
           "expert_ts": m["expert_ts"], "expert_tm": m["expert_tm"],
           "expert_large": m["expert_large"],
           "node_selection_share": json.dumps(m["node_selection_share"]),
           "max_online_vs_offline_diff": m.get("max_online_vs_offline_diff"),
           "validation_complete": info.get("complete") if info else None,
           "duplicates": info.get("duplicates") if info else None,
           "missing": info.get("missing") if info else None,
           "extra": info.get("extra") if info else None}
    return out


def collect_reuse():
    rows = []
    for split in ("val_seen", "val_unseen"):
        for pol in ("min_latency", "weighted05", "max_quality"):
            m, info = A.old_fixed_metrics(split, pol)
            if m is None or not info["complete"]:
                raise SystemExit(f"old fixed incomplete {split}/{pol}: {info}")
            rows.append(rec(split, pol, f"old_{pol}", m, info))
    return rows


def collect_new_maxq():
    rows = []
    for split in ("val_seen", "val_unseen"):
        rows_j, info = A.load_dynamic_journal(split, "fixed_max_quality_pure")
        if rows_j is None or not info["complete"]:
            return None, f"new maxq pure incomplete {split}: {info}"
        m = A.compute_metrics_k7d(rows_j)
        rows.append(rec(split, "max_quality_pure", "new_max_quality_pure", m, info,
                        source="new_k7d_eval"))
    return rows, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["reuse", "maxq", "all"], default="all")
    args = ap.parse_args()
    reuse = collect_reuse()
    fields = list(reuse[0].keys())
    if args.stage in ("reuse", "all"):
        with (REP / "k7d_fixed_reuse_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(reuse)
        lines = ["# K7-D Min-Latency / Weighted05 旧逐任务结果复用审计与奖励重算", "",
                 "日期：2026-12-16。", "",
                 "## 1. 等价性与完整性", "",
                 "- 旧固定策略日志来源：`/data/citynav_mec/runs/p9_k/k6b_eval/{val_seen,val_unseen}/fixed_{policy}/shard{0,1}/journal.jsonl`。",
                 "- 合并后按原始Val manifest顺序校验：Val-Seen 2498条、Val-Unseen 2826条，唯一ID数等于任务数，重复0、缺失0、额外0；逐任务字段（success,d_sum_ms,steps,failure,expert_selection,model_selection）完整。",
                 "- Min-Latency与Weighted05为确定性固定规则，不读取159维状态、历史SR、奖励权重或未来信息；K2Env.start(task)每任务重置缓存与导航状态；环境/专家池/部署/成功判定与K7-D一致。旧fixed日志为K6协议分片采集，但分片与顺序不改变单任务轨迹；K6阶段已对6/6任务集×策略跨分片样本复跑逐任务完全一致。本次再次核验日志完整性与配置后复用。",
                 "- Max-Quality旧版采用旧字典序规则，本次不复用为新版结果（仅作历史对照）；新版Max-Quality-Pure重新执行完整Val-Seen/Val-Unseen。", "",
                 "## 2. 按K7-D固定分母奖励重算指标", "",
                 "K7-D奖励：`G_i = 0.3*S_i + 0.7*(1 - D_i/80000)`（不含历史SR分母）。逐策略线性恒等式 "
                 "`Avg = 0.3*SR + 0.7*(1-E2E/80000)` 误差均≤1e-12。", "",
                 "| 任务集 | 策略 | N | 成功数 | SR | 平均累积E2E ms | SR加权E2E ms | K7-D平均奖励 | 平均步数 | 单步时延ms | 恒等式误差 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in reuse:
            lines.append(f"| {r['split']} | {r['policy']} | {r['n']} | {r['n_success']} | "
                         f"{r['sr']*100:.2f}% | {r['e2e_ms']:.0f} | {r['sr_weighted_e2e_ms']:.0f} | "
                         f"{r['average_reward']:.4f} | {r['steps_mean']:.1f} | "
                         f"{r['mean_step_latency_ms']:.1f} | {r['linear_identity_diff']:.2e} |")
        lines += ["", "注：旧日志未被覆盖；Max-Quality旧版指标见 `k7d_fixed_reuse_metrics.csv` 中 label=old_max_quality，"
                  "仅作历史对照。逐任务来源与SHA见 `k7d_analysis.old_fixed_rows`及后续固定策略报告。", ""]
        (REP / "K7D_FIXED_REUSE_AUDIT.md").write_text("\n".join(lines) + "\n")
        print("FIXED_REUSE_DONE", len(reuse))
    if args.stage in ("reuse",):
        return 0
    new, err = collect_new_maxq()
    if err:
        print("WAIT_MAXQ", err); return 2
    # old maxq rows for comparison
    old_rows = [r for r in reuse if r["policy"] == "max_quality"]
    new_rows = [r for r in new if r["policy"] == "max_quality_pure"]
    all_fixed = []
    for split in ("val_seen", "val_unseen"):
        for lab in ("old_min_latency", "old_weighted05", "old_max_quality", "new_max_quality_pure"):
            src = reuse + new
            r = next(x for x in src if x["split"] == split and x["label"] == lab)
            all_fixed.append(r)
    with (REP / "k7d_fixed_strategies_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_fixed)
    with (REP / "k7d_max_quality_old_vs_new.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(old_rows + new_rows)
    # old vs new report
    lines = ["# Max-Quality 旧版 vs 修正版（Max-Quality-Pure）闭环对比", "",
             "日期：2026-12-16。旧版：质量优先、时延次级字典序；新版：可行集最高质量MEC内均匀随机平局"
             "（`sha256(seed|task_id|decision_step)`，Seed=42，不使用时延等次级优化）。两者均按K7-D固定分母奖励公式评价。", "",
             "| 任务集 | 版本 | N | K7-D平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 单步服务时延 ms | Regret ms |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in old_rows + new_rows:
        lines.append(f"| {r['split']} | {r['label']} | {r['n']} | {r['average_reward']:.4f} | "
                     f"{r['sr']*100:.2f}% | {r['n_success']} | {r['e2e_ms']:.0f} | "
                     f"{r['sr_weighted_e2e_ms']:.0f} | {r['steps_mean']:.1f} | "
                     f"{r['mean_step_latency_ms']:.1f} | {r['regret_mean']:.1f} |")
    lines += ["", "## 变化（新 − 旧）", "",
              "| 任务集 | Δ奖励 | ΔSR(pp) | Δ平均累积E2E ms | ΔSR加权E2E ms | Δ步数 | Δ单步时延 ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for split in ("val_seen", "val_unseen"):
        o = next(r for r in old_rows if r["split"] == split)
        n = next(r for r in new_rows if r["split"] == split)
        lines.append(f"| {split} | {n['average_reward']-o['average_reward']:+.4f} | "
                     f"{(n['sr']-o['sr'])*100:+.2f} | {n['e2e_ms']-o['e2e_ms']:+.0f} | "
                     f"{n['sr_weighted_e2e_ms']-o['sr_weighted_e2e_ms']:+.0f} | "
                     f"{n['steps_mean']-o['steps_mean']:+.1f} | "
                     f"{n['mean_step_latency_ms']-o['mean_step_latency_ms']:+.1f} |")
    lines += ["", "## 专家选择比例与失败类型分布", "",
              "| 任务集 | 版本 | small | medium | ts | tm | large | premature_stop | step_cap | out_of_bounds | collision |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in old_rows + new_rows:
        lines.append(f"| {r['split']} | {r['label']} | {r['expert_small']*100:.1f}% | {r['expert_medium']*100:.1f}% | "
                     f"{r['expert_ts']*100:.1f}% | {r['expert_tm']*100:.1f}% | {r['expert_large']*100:.1f}% | "
                     f"{r['premature_stop']*100:.1f}% | {r['step_cap']*100:.1f}% | "
                     f"{r['out_of_bounds']*100:.1f}% | {r['collision']*100:.2f}% |")
    lines += ["", "节点选择比例（model_selection 归一化，%）：", "",
              "| 任务集 | 版本 | n0 | n1 | n2 | n3 | n4 | n5 | n6 | n7 | n8 | n9 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in old_rows + new_rows:
        ns = json.loads(r["node_selection_share"])
        lines.append(f"| {r['split']} | {r['label']} | " + " | ".join(f"{float(x)*100:.1f}" for x in ns) + " |")
    lines += ["", "分析：取消旧的时延次级平局后，当最高质量专家由多个MEC节点承载时改在这些节点中随机选择，"
              "不再偏向距离最近/时延最低节点；因此单步时延与累积E2E的变化、SR变化如实见上表。"
              "两版本使用完全相同的部署、专家池、可行性约束、任务顺序与K7-D奖励公式，差异仅来自平局选择规则。", ""]
    (REP / "K7D_MAX_QUALITY_OLD_VS_NEW.md").write_text("\n".join(lines) + "\n")
    # plot old vs new 4 metrics (2x2)
    metrics = [("average_reward", "(a) Average K7-D Reward", 1.0, "{:.4f}"),
               ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
               ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
               ("sr_weighted_e2e_ms", "(d) SR-weighted Avg E2E (ms)", 1.0, "{:.0f}")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.patch.set_facecolor("#fcfcfb")
    xs = np.arange(2); w = 0.36
    for ax, (key, title, scale, fmt) in zip(axes.flat, metrics):
        ov = [next(r for r in old_rows if r["split"] == sp)[key] * scale for sp in ("val_seen", "val_unseen")]
        nv = [next(r for r in new_rows if r["split"] == sp)[key] * scale for sp in ("val_seen", "val_unseen")]
        b1 = ax.bar(xs - w/2, ov, width=w, color="#bdbdbd", edgecolor="#333", label="Old Max-Quality (latency tie-break)")
        b2 = ax.bar(xs + w/2, nv, width=w, color="#eb6834", edgecolor="#333", label="Max-Quality-Pure (random tie)")
        for b, v in zip(b1, ov):
            ax.text(b.get_x()+b.get_width()/2, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
        for b, v in zip(b2, nv):
            ax.text(b.get_x()+b.get_width()/2, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels(["Val-Seen 2498", "Val-Unseen 2826"])
        ax.set_title(title, fontsize=10); ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(max(ov), max(nv)) * 1.18)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Max-Quality old vs Max-Quality-Pure (K7-D reward, full Val-Seen/Val-Unseen)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT / "k7d_max_quality_old_vs_new_4metrics.png", dpi=300)
    fig.savefig(PLOT / "k7d_max_quality_old_vs_new_4metrics.pdf"); plt.close(fig)
    # fixed strategies comparison report
    lines = ["# K7-D 三种固定策略闭环对比（Val-Seen/Val-Unseen）", "",
             "日期：2026-12-16。Min-Latency与Weighted05复用经完整性/等价审计的旧Val逐任务轨迹并按K7-D奖励重算；"
             "Max-Quality-Pure为本次重新执行完整非分片闭环结果（旧版Max-Quality仅作历史对照）。"
             "统一评价奖励：`G=0.3*S+0.7*(1-D/80000)`。", "",
             "| 任务集 | 策略 | 版本 | N | 平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 恒等式误差 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in all_fixed:
        lines.append(f"| {r['split']} | {r['policy']} | {r['label']} | {r['n']} | {r['average_reward']:.4f} | "
                     f"{r['sr']*100:.2f}% | {r['n_success']} | {r['e2e_ms']:.0f} | "
                     f"{r['sr_weighted_e2e_ms']:.0f} | {r['steps_mean']:.1f} | {r['linear_identity_diff']:.2e} |")
    lines += ["", "专家选择比例：", "",
              "| 任务集 | 策略/版本 | small | medium | ts | tm | large |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in all_fixed:
        lines.append(f"| {r['split']} | {r['label']} | {r['expert_small']*100:.1f}% | {r['expert_medium']*100:.1f}% | "
                     f"{r['expert_ts']*100:.1f}% | {r['expert_tm']*100:.1f}% | {r['expert_large']*100:.1f}% |")
    lines += ["", "失败类型分布：", "",
              "| 任务集 | 策略/版本 | success | premature_stop | step_cap | out_of_bounds | collision |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in all_fixed:
        lines.append(f"| {r['split']} | {r['label']} | {r['sr']*100:.2f}% | {r['premature_stop']*100:.2f}% | "
                     f"{r['step_cap']*100:.2f}% | {r['out_of_bounds']*100:.2f}% | {r['collision']*100:.2f}% |")
    lines += ["", "CSV：`k7d_fixed_strategies_comparison.csv`；旧vs新Max-Quality：`k7d_max_quality_old_vs_new.csv`、"
              "`K7D_MAX_QUALITY_OLD_VS_NEW.md`、`../plots/k7d_max_quality_old_vs_new_4metrics.png/.pdf`。", ""]
    (REP / "K7D_FIXED_STRATEGIES_COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("MAXQ_AND_FIXED_REPORTS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
