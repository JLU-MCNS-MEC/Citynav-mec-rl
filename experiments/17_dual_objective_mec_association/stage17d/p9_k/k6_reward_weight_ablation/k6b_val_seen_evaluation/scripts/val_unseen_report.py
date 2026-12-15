#!/usr/bin/env python3
"""Merge Val-Unseen shards, verify 2826 tasks, compute metrics and reports."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[2]
sys.path.insert(0, str(HERE))
from k6b_analysis import compute_metrics, load_merged  # noqa: E402

REP = HERE.parent / "reports"
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
FIXED = ["min_latency", "max_quality", "weighted05"]
N_EXPECTED = 2826


def main():
    sel = json.loads((LOGD / "selected_checkpoints.json").read_text())["selected"]
    entries = []
    for algo in ALGOS:
        ep = sel[algo]["episode"]
        method = f"k6b_{algo}_ep{ep}"
        rows, info = load_merged("val_unseen", method)
        if not info["complete"]:
            print("INCOMPLETE", method, info); return 1
        if info["n"] != N_EXPECTED:
            print("BAD_COUNT", method, info); return 1
        m = compute_metrics(rows)
        entries.append({"method": algo.upper(), "key": method, "type": "DRL",
                        "checkpoint": ep, "sha256": sel[algo]["sha256"],
                        "info": info, **m})
    for pol in FIXED:
        method = f"fixed_{pol}"
        rows, info = load_merged("val_unseen", method)
        if not info["complete"]:
            print("INCOMPLETE", method, info); return 1
        if info["n"] != N_EXPECTED:
            print("BAD_COUNT", method, info); return 1
        m = compute_metrics(rows)
        entries.append({"method": pol, "key": method, "type": "Fixed",
                        "checkpoint": None, "sha256": None, "info": info, **m})
    for e in entries:
        assert e["info"]["n"] == N_EXPECTED and e["info"]["unique"] == N_EXPECTED
        assert e["info"]["duplicates"] == 0 and e["info"]["missing"] == 0
    fields = ["method", "key", "type", "checkpoint", "sha256", "n", "n_success",
              "k6b_reward", "fixed_ref_reward", "sr", "e2e_ms", "e2e_success_ms",
              "e2e_failure_ms", "sr_weighted_e2e_ms", "regret_mean", "steps_mean",
              "steps_success", "steps_failure", "premature_stop", "step_cap",
              "out_of_bounds", "collision", "sr_hist_mean", "sr_hist_last",
              "expert_small", "expert_medium", "expert_ts", "expert_tm",
              "expert_large", "unique", "duplicates", "missing"]
    with (REP / "k6b_val_unseen_8methods_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for e in entries:
            w.writerow({k: e.get(k) for k in fields})
    best = {
        "reward": max(entries, key=lambda e: e["k6b_reward"])["method"],
        "sr": max(entries, key=lambda e: e["sr"])["method"],
        "e2e": min(entries, key=lambda e: e["e2e_ms"])["method"],
        "sr_e2e": min([e for e in entries if e["sr_weighted_e2e_ms"] is not None],
                      key=lambda e: e["sr_weighted_e2e_ms"])["method"],
    }

    def table(es):
        lines = ["| 方法 | 类型 | 选中Ckpt | 平均奖励 ↑ | SR ↑ | 成功任务数 | 平均累积E2E (ms) ↓ | SR加权E2E (ms) ↓ | Fixed Ref | 平均步数 | Regret (ms) |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for e in es:
            lines.append(
                f"| {e['method']} | {e['type']} | "
                f"{('ep' + str(e['checkpoint'])) if e['checkpoint'] is not None else '固定'} | "
                f"{e['k6b_reward']:.4f} | {e['sr']*100:.2f}% | {e['n_success']}/{N_EXPECTED} | "
                f"{e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} | "
                f"{e['fixed_ref_reward']:.4f} | {e['steps_mean']:.1f} | "
                f"{e['regret_mean']:.1f} |")
        return lines

    common_note = [
        "评测任务：Val-Unseen 2826 条（manifest SHA 2da37816…123446 的 split=val_unseen），双片区合并校验 2826 唯一、0 重复、0 缺失。",
        "评价协议与 Val-Seen 完全相同：159 维冻结策略（DQN greedy；SAC/PPO/TD3/DDPG 确定动作）；策略状态历史SR固定共同先验0.5；",
        "主要 Average Reward = 按原始任务顺序离线顺序计算的 K6-B 奖励（0.10/0.90，历史SR分母，最近100 Beta先验0.5/权重20，截断[0.2,1.0]）；",
        "SR=成功任务数/2826；平均累积E2E包含成功与失败；SR加权平均累积E2E=平均累积E2E/SR（SR为0–1小数）。",
        "DRL 使用与 Val-Seen 相同的 checkpoint：DQN ep4500、SAC ep4500、TD3 ep1000、DDPG ep4500、PPO ep4500；固定策略 min_latency/max_quality/weighted05。", ""]
    drl = entries[:5]
    fixed = entries[5:]
    (REP / "K6B_VAL_UNSEEN_FIVE_ALGORITHMS_RESULTS.md").write_text(
        "# K6-B 五算法 Val-Unseen 结果\n\n" + "\n".join(common_note) + "\n".join(table(drl)) + "\n")
    (REP / "K6B_VAL_UNSEEN_FIXED_STRATEGIES_RESULTS.md").write_text(
        "# 三种固定策略 Val-Unseen 结果\n\n" + "\n".join(common_note) + "\n".join(table(fixed)) + "\n")
    lines = ["# K6-B Val-Unseen 八方法综合对比", "", *common_note,
             "## 五算法对比表", "", *table(drl), "",
             "## 五算法与三种固定策略综合对比表", "", *table(entries), "",
             "## 最优值", "",
             f"- 平均奖励最高：{best['reward']}（{max(e['k6b_reward'] for e in entries):.4f}）",
             f"- SR 最高：{best['sr']}（{max(e['sr'] for e in entries)*100:.2f}%）",
             f"- 平均累积E2E最低：{best['e2e']}（{min(e['e2e_ms'] for e in entries):.0f} ms）",
             f"- SR加权E2E最低：{best['sr_e2e']}（{min(e['sr_weighted_e2e_ms'] for e in entries if e['sr_weighted_e2e_ms'] is not None):.0f} ms）",
             "", "注：SR加权平均累积E2E不等于成功任务平均时延；全方法使用相同任务顺序、相同历史SR先验与相同评价协议。"]
    (REP / "K6B_VAL_UNSEEN_COMPREHENSIVE_COMPARISON.md").write_text("\n".join(lines) + "\n")
    (REP / "val_unseen_summary.json").write_text(json.dumps(
        {"best": best, "entries": [{k: v for k, v in e.items() if k != "info"}
                                   for e in entries]}, indent=1) + "\n")

    # Val-Seen vs Val-Unseen comparison
    seenp = REP / "val_seen_summary.json"
    if seenp.exists():
        seen = {e["method"]: e for e in json.loads(seenp.read_text())["entries"]}
        cl = ["# Val-Seen 与 Val-Unseen 对比（同 checkpoint/协议）", "",
              "| 方法 | Val-Seen 奖励 | Val-Unseen 奖励 | Δ奖励 | Seen SR | Unseen SR | ΔSR | Seen E2E ms | Unseen E2E ms | Seen SR加权E2E | Unseen SR加权E2E |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for e in entries:
            s = seen.get(e["method"])
            if not s:
                continue
            cl.append(
                f"| {e['method']} | {s['k6b_reward']:.4f} | {e['k6b_reward']:.4f} | "
                f"{e['k6b_reward']-s['k6b_reward']:+.4f} | {s['sr']*100:.2f}% | "
                f"{e['sr']*100:.2f}% | {(e['sr']-s['sr'])*100:+.2f} pp | "
                f"{s['e2e_ms']:.0f} | {e['e2e_ms']:.0f} | "
                f"{s['sr_weighted_e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} |")
        (REP / "K6B_VAL_SEEN_VS_UNSEEN_COMPARISON.md").write_text("\n".join(cl) + "\n")
    print("wrote val_unseen reports; best", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
