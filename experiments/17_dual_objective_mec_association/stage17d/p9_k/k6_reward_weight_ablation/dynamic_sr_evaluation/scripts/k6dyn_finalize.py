#!/usr/bin/env python3
"""Generate dynamic-SR Val-Seen/Val-Unseen reports, CSVs, bar charts, comparisons.

Stages:
  --stage k6b        K6-B val_seen/val_unseen dynamic results (needs 10 DRL runs)
  --stage k6d        K6-D val_seen/val_unseen dynamic results (needs 10 DRL runs)
  --stage comparison old-vs-dynamic, K6-B vs K6-D, seen-vs-unseen, fixed comparison
  --stage final      final report, recommendation, checkpoint/task manifests
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
P9K = K6ROOT.parent
sys.path.insert(0, str(HERE))
import k6dyn_analysis as A  # noqa: E402

COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "PPO": "#1b9e77",
       "TD3": "#8e44ad", "DDPG": "#9c6644", "min_latency": "#7f7f7f",
       "max_quality": "#17becf", "weighted05": "#c2185b"}
HATCH = {"min_latency": "///", "max_quality": "\\\\", "weighted05": ".."}
ALGO_DISPLAY = {"dqn": "DQN", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO"}
LOGD = Path("/data/citynav_mec/logs/p9_k6dyn")
OLD_VAL_SUMMARIES = {
    "val_seen": K6ROOT / "k6b_val_seen_evaluation/reports/val_seen_summary.json",
    "val_unseen": K6ROOT / "k6b_val_seen_evaluation/reports/val_unseen_summary.json",
}
DYN = {"k6b": K6ROOT / "dynamic_sr_evaluation/k6b",
       "k6d": K6ROOT / "dynamic_sr_evaluation/k6d",
       "comparison": K6ROOT / "dynamic_sr_evaluation/comparison"}
N_TASKS = {"val_seen": 2498, "val_unseen": 2826}
plt.rcParams.update({"axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb"})


def selected_manifest(fam):
    p = DYN[fam] / "reports" / ("K6B_DYNAMIC_SR_SELECTED_CHECKPOINT_MANIFEST.json"
                                if fam == "k6b" else "K6D_SELECTED_CHECKPOINT_MANIFEST.json")
    if not p.exists():
        p = LOGD / f"selected_{fam}_dynamic.json"
    return json.loads(p.read_text())


def record_fields(m):
    out = {}
    for k in ("n", "n_success", "average_reward", "k6b_reward", "k6d_reward",
              "reference_b", "reference_d", "fixed_ref_reward", "fixed_ref_d",
              "sr", "e2e_ms", "e2e_success_ms", "e2e_failure_ms",
              "sr_weighted_e2e_ms", "regret_mean", "steps_mean", "steps_success",
              "steps_failure", "premature_stop", "step_cap", "out_of_bounds",
              "collision", "sr_hist_mean", "sr_hist_last", "sr_base_mean",
              "sr_base_min", "sr_base_max", "expert_small", "expert_medium",
              "expert_ts", "expert_tm", "expert_large", "max_online_offline_diff"):
        out[k] = m.get(k)
    out["node_selection_share"] = json.dumps(m.get("node_selection_share"))
    return out


def load_family_entries(fam, split):
    sel = selected_manifest(fam)
    entries = []
    for algo in A.ALGOS:
        s = sel["selected"][algo]
        ep = int(s["episode"])
        method = A.method_name(fam, algo, ep)
        rows, info = A.load_dynamic_journal(fam, split, method)
        if rows is None or not info["complete"] or info["n"] != N_TASKS[split]:
            return None, f"incomplete {fam} {split} {algo} ep{ep}: {info}"
        m = A.compute_metrics_dynamic(rows, fam)
        if m["max_online_offline_diff"] > 1e-5:
            return None, f"online/offline mismatch {method} split {split}"
        rec = {"method": ALGO_DISPLAY[algo], "key": method, "type": "DRL",
               "algorithm": algo, "episode": ep,
               "checkpoint": s["checkpoint"],
               "checkpoint_sha256": s["checkpoint_sha256"],
               "reward_family": fam, **record_fields(m)}
        entries.append(rec)
    fixed_data = json.loads((K6ROOT / "history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json").read_text()) \
        if (K6ROOT / "history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json").exists() else None
    for pol in A.FIXED:
        rows, info = A.old_fixed_rows(split, pol)
        if not info["complete"] or info["n"] != N_TASKS[split]:
            return None, f"fixed old incomplete {split}/{pol}: {info}"
        m = A.compute_metrics_dynamic(rows, fam)
        rec = {"method": pol, "key": f"fixed_{pol}", "type": "Fixed",
               "algorithm": None, "episode": None, "checkpoint": None,
               "checkpoint_sha256": None, "reward_family": fam,
               **record_fields(m)}
        rec["reused_old_fixed"] = True
        entries.append(rec)
    return entries, None


CSV_FIELDS = ["method", "key", "type", "algorithm", "episode", "checkpoint",
              "checkpoint_sha256", "reward_family", "n", "n_success",
              "average_reward", "k6b_reward", "k6d_reward", "reference_b",
              "reference_d", "fixed_ref_reward", "fixed_ref_d", "sr", "e2e_ms",
              "e2e_success_ms", "e2e_failure_ms", "sr_weighted_e2e_ms",
              "regret_mean", "steps_mean", "steps_success", "steps_failure",
              "premature_stop", "step_cap", "out_of_bounds", "collision",
              "sr_hist_mean", "sr_hist_last", "sr_base_mean", "sr_base_min",
              "sr_base_max", "expert_small", "expert_medium", "expert_ts",
              "expert_tm", "expert_large", "max_online_offline_diff",
              "node_selection_share", "reused_old_fixed"]


def write_metrics_csv(entries, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(entries)


def plot_8methods(entries, fam, split, png, pdf):
    names = [e["method"] for e in entries]
    x = np.arange(len(names))
    a, b = A.REWARD_CFG[fam]
    metrics = [("average_reward", f"(a) Average Reward (K6-{fam[-1].upper()} {a:.2f}/{b:.2f}, dynamic SR)", 1.0, "{:.4f}"),
               ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
               ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
               ("sr_weighted_e2e_ms", "(d) SR-weighted Avg Cumulative E2E (ms)", 1.0, "{:.0f}")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
        vals = [e[key] * scale for e in entries]
        bars = ax.bar(x, vals, width=0.7, color=[COL[n] for n in names],
                      hatch=[HATCH.get(n, "") for n in names],
                      edgecolor="#333333", linewidth=0.8)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.16)
    split_title = "Val-Seen 2498" if split == "val_seen" else "Val-Unseen 2826"
    fig.suptitle(f"K6-{fam[-1].upper()} dynamic historical SR ({a:.2f}/{b:.2f}) | "
                 f"{split_title} tasks | non-sharded single-process evaluation",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png, dpi=300); fig.savefig(pdf); plt.close(fig)


def table_lines(entries, n_expected):
    lines = ["| 方法 | 类型 | Checkpoint | 平均奖励 | Reference_B | Reference_D | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms | Fixed Ref | Regret ms |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in entries:
        ck = f"ep{e['episode']}" if e["episode"] is not None else "固定"
        lines.append(
            f"| {e['method']} | {e['type']} | {ck} | {e['average_reward']:.4f} | "
            f"{e['reference_b']:.4f} | {e['reference_d']:.4f} | {e['sr']*100:.2f}% | "
            f"{e['n_success']}/{n_expected} | {e['e2e_ms']:.0f} | "
            f"{e['sr_weighted_e2e_ms']:.0f} | {e['fixed_ref_reward']:.4f} | "
            f"{e['regret_mean']:.1f} |")
    return lines


def report_table5(entries, n_expected):
    lines = ["| 方法 | Checkpoint | 平均奖励 | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for e in entries[:5]:
        lines.append(f"| {e['method']} | ep{e['episode']} | {e['average_reward']:.4f} | "
                     f"{e['sr']*100:.2f}% | {e['n_success']}/{n_expected} | "
                     f"{e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} |")
    return lines


def build_family(fam, splits=("val_seen", "val_unseen")):
    repdir = DYN[fam] / "reports"; plotdir = DYN[fam] / "plots"
    repdir.mkdir(parents=True, exist_ok=True); plotdir.mkdir(parents=True, exist_ok=True)
    sump = repdir / "dynamic_summary.json"
    summaries = json.loads(sump.read_text()) if sump.exists() else {}
    for split in splits:
        entries, err = load_family_entries(fam, split)
        if err:
            print("WAIT", err); return False
        csv_name = f"{fam}_dynamic_sr_{split}_8methods_metrics.csv"
        write_metrics_csv(entries, repdir / csv_name)
        plot_8methods(entries, fam, split,
                      plotdir / f"{fam}_{split}_dynamic_sr_8methods_4metrics.png",
                      plotdir / f"{fam}_{split}_dynamic_sr_8methods_4metrics.pdf")
        # best
        drl = entries[:5]; fixed = entries[5:]
        best = {
            "reward": max(entries, key=lambda e: e["average_reward"])["method"],
            "sr": max(entries, key=lambda e: e["sr"])["method"],
            "e2e": min(entries, key=lambda e: e["e2e_ms"])["method"],
            "sr_e2e": min([e for e in entries if e["sr_weighted_e2e_ms"] is not None],
                          key=lambda e: e["sr_weighted_e2e_ms"])["method"],
            "reward_drl": max(drl, key=lambda e: e["average_reward"])["method"],
            "sr_drl": max(drl, key=lambda e: e["sr"])["method"],
            "e2e_drl": min(drl, key=lambda e: e["e2e_ms"])["method"],
            "sr_e2e_drl": min(drl, key=lambda e: e["sr_weighted_e2e_ms"])["method"],
        }
        a, b = A.REWARD_CFG[fam]
        n_exp = N_TASKS[split]
        common = [
            f"评测任务：{'Val-Seen' if split == 'val_seen' else 'Val-Unseen'} {n_exp} 条"
            f"（manifest SHA `{A.sha256_file(A.VAL_MANIFEST)[:12]}…`），原始顺序完整非分片单进程；"
            "总任务数/唯一任务数/任务顺序校验通过，重复0、缺失0。",
            f"协议：k6_dynamic_sr_v1，空历史SR窗口初始0.5，逐任务更新最近100窗口；状态使用 reward.sr_base（索引128），"
            f"奖励分母使用截断 SR_est；K6-{fam[-1].upper()} 奖励权重 {a:.2f}/{b:.2f}，D_ref=80000ms。",
            "指标：平均奖励=全部任务实际配置动态历史SR Episode Reward平均；SR=成功数/总任务数；"
            "平均累积E2E包含成功与失败；SR加权平均累积E2E=平均累积E2E/SR（SR为0–1小数）。",
            "Reference_B=0.1S+0.9[1−D/(80000×SR_est)]；Reference_D=0.3S+0.7[1−D/(80000×SR_est)]"
            "（同一动态SR_est序列交叉评价）；Fixed Reference=0.1S+0.9(1−D/80000)。", ""]
        lines = [f"# K6-{fam[-1].upper()} 动态历史SR {'Val-Seen' if split=='val_seen' else 'Val-Unseen'} 结果", "",
                 *common,
                 "## 五DRL算法结果", "", *report_table5(entries, n_exp), "",
                 "## 五DRL与三种固定策略综合对比", "", *table_lines(entries, n_exp), "",
                 "## 最优值", "",
                 f"- 平均奖励最高：{best['reward']}（{max(e['average_reward'] for e in entries):.4f}）；DRL最高：{best['reward_drl']}",
                 f"- SR最高：{best['sr']}（{max(e['sr'] for e in entries)*100:.2f}%）；DRL最高：{best['sr_drl']}",
                 f"- 平均累积E2E最低：{best['e2e']}（{min(e['e2e_ms'] for e in entries):.0f} ms）；DRL最低：{best['e2e_drl']}",
                 f"- SR加权E2E最低：{best['sr_e2e']}（{min(e['sr_weighted_e2e_ms'] for e in entries if e['sr_weighted_e2e_ms'] is not None):.0f} ms）；DRL最低：{best['sr_e2e_drl']}",
                 "", f"完整CSV：`{csv_name}`；图：`../plots/{fam}_{split}_dynamic_sr_8methods_4metrics.png/.pdf`。",
                 "固定策略为复用旧逐任务结果并按本协议动态历史SR重算（见 `K6_FIXED_STRATEGY_REUSE_AUDIT.md`）。", ""]
        repname = f"K6{fam[-1].upper()}_DYNAMIC_SR_{split.upper()}_RESULTS.md"
        (repdir / repname).write_text("\n".join(lines) + "\n")
        summaries[split] = {
            "family": fam, "split": split, "n_tasks": n_exp,
            "reward_family": fam, "reward_a": a, "reward_b": b,
            "best": best,
            "entries": [{k: v for k, v in e.items() if k != "info"} for e in entries],
        }
    sump.write_text(json.dumps(summaries, indent=1) + "\n")
    # seen vs unseen report/plot
    if "val_seen" in summaries and "val_unseen" in summaries:
        se = {e["method"]: e for e in summaries["val_seen"]["entries"]}
        ue = {e["method"]: e for e in summaries["val_unseen"]["entries"]}
        names = [e["method"] for e in summaries["val_seen"]["entries"]]
        cl = [f"# K6-{fam[-1].upper()} 动态历史SR Seen与Unseen泛化对比", "",
              "| 方法 | Seen 奖励 | Unseen 奖励 | Δ奖励 | Seen SR | Unseen SR | ΔSR | Seen E2E ms | Unseen E2E ms | Seen SR加权E2E | Unseen SR加权E2E |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        csvrows = []
        for n in names:
            s = se[n]; u = ue[n]
            row = {"method": n, "type": s["type"],
                   "val_seen_average_reward": s["average_reward"],
                   "val_unseen_average_reward": u["average_reward"],
                   "delta_average_reward": u["average_reward"] - s["average_reward"],
                   "val_seen_sr": s["sr"], "val_unseen_sr": u["sr"],
                   "delta_sr": u["sr"] - s["sr"],
                   "val_seen_e2e_ms": s["e2e_ms"], "val_unseen_e2e_ms": u["e2e_ms"],
                   "delta_e2e_ms": u["e2e_ms"] - s["e2e_ms"],
                   "val_seen_sr_weighted_e2e_ms": s["sr_weighted_e2e_ms"],
                   "val_unseen_sr_weighted_e2e_ms": u["sr_weighted_e2e_ms"],
                   "delta_sr_weighted_e2e_ms": u["sr_weighted_e2e_ms"] - s["sr_weighted_e2e_ms"],
                   "val_seen_fixed_ref_reward": s["fixed_ref_reward"],
                   "val_unseen_fixed_ref_reward": u["fixed_ref_reward"]}
            csvrows.append(row)
            cl.append(
                f"| {n} | {s['average_reward']:.4f} | {u['average_reward']:.4f} | "
                f"{u['average_reward']-s['average_reward']:+.4f} | {s['sr']*100:.2f}% | "
                f"{u['sr']*100:.2f}% | {(u['sr']-s['sr'])*100:+.2f} pp | "
                f"{s['e2e_ms']:.0f} | {u['e2e_ms']:.0f} | {s['sr_weighted_e2e_ms']:.0f} | "
                f"{u['sr_weighted_e2e_ms']:.0f} |")
        with (repdir / f"{fam}_dynamic_sr_seen_vs_unseen_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
        (repdir / f"K6{fam[-1].upper()}_DYNAMIC_SR_SEEN_VS_UNSEEN.md").write_text("\n".join(cl) + "\n")
        # plot seen vs unseen 4 metrics grouped
        metrics = [("average_reward", "(a) Average Reward", 1.0, "{:.4f}"),
                   ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
                   ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
                   ("sr_weighted_e2e_ms", "(d) SR-weighted Avg E2E (ms)", 1.0, "{:.0f}")]
        fig, axs = plt.subplots(2, 2, figsize=(15, 9))
        xs = np.arange(len(names)); w = 0.38
        for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
            sv = [se[n][key] * scale for n in names]
            uv = [ue[n][key] * scale for n in names]
            b1 = ax.bar(xs - w / 2, sv, width=w, color="#9ecae1", label="Val-Seen",
                        edgecolor="#333", linewidth=0.5)
            b2 = ax.bar(xs + w / 2, uv, width=w, color=[COL[n] for n in names],
                        hatch=[HATCH.get(n, "") for n in names],
                        edgecolor="#333", linewidth=0.7, label="Val-Unseen")
            for b, v in zip(b2, uv):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                        va="bottom", fontsize=7)
            ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(max(sv), max(uv)) * 1.18)
        axs[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"K6-{fam[-1].upper()} dynamic historical SR: Val-Seen (2498) vs Val-Unseen (2826)",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(plotdir / f"{fam}_dynamic_sr_seen_vs_unseen.png", dpi=300)
        fig.savefig(plotdir / f"{fam}_dynamic_sr_seen_vs_unseen.pdf"); plt.close(fig)
    print("BUILD_FAMILY_DONE", fam)
    return True


def old_vs_dynamic():
    repdir = DYN["comparison"] / "reports"; plotdir = DYN["comparison"] / "plots"
    repdir.mkdir(parents=True, exist_ok=True); plotdir.mkdir(parents=True, exist_ok=True)
    dyn_summary_p = DYN["k6b"] / "reports/dynamic_summary.json"
    if not dyn_summary_p.exists():
        print("WAIT k6b dynamic summary"); return False
    dyn = json.loads(dyn_summary_p.read_text())
    old_sel = json.loads(Path("/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json").read_text())["selected"]
    new_sel = selected_manifest("k6b")["selected"]
    ck_status = {a: {"old_ep": int(old_sel[a]["episode"]),
                     "new_ep": int(new_sel[a]["episode"]),
                     "same": int(old_sel[a]["episode"]) == int(new_sel[a]["episode"])}
                 for a in A.ALGOS}
    rows = []
    for split in ("val_seen", "val_unseen"):
        oldp = OLD_VAL_SUMMARIES[split]
        if not oldp.exists():
            print("WAIT old summary", oldp); return False
        old = {e["method"]: e for e in json.loads(oldp.read_text())["entries"]}
        new = {e["method"]: e for e in dyn[split]["entries"]}
        names = [e["method"] for e in dyn[split]["entries"]]
        # plot old vs new 4 metrics
        metrics = [("average_reward", "(a) Average Reward (K6-B, dynamic/old protocol)", 1.0, "{:.4f}"),
                   ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
                   ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
                   ("sr_weighted_e2e_ms", "(d) SR-weighted Avg E2E (ms)", 1.0, "{:.0f}")]
        fig, axs = plt.subplots(2, 2, figsize=(15, 9))
        xs = np.arange(len(names)); w = 0.38
        for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
            if key == "average_reward":
                ov = [old[n]["k6b_reward"] * scale for n in names]
                nv = [new[n]["average_reward"] * scale for n in names]
            else:
                ov = [old[n][key] * scale for n in names]
                nv = [new[n][key] * scale for n in names]
            b1 = ax.bar(xs - w / 2, ov, width=w, color="#c9c9c9", edgecolor="#333",
                        linewidth=0.5, label="Old protocol: fixed state SR=0.5")
            b2 = ax.bar(xs + w / 2, nv, width=w, color=[COL[n] for n in names],
                        hatch=[HATCH.get(n, "") for n in names],
                        edgecolor="#333", linewidth=0.7, label="Dynamic historical SR")
            for b, v in zip(b2, nv):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                        va="bottom", fontsize=7)
            ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(max(ov), max(nv)) * 1.18)
        axs[0, 0].legend(frameon=False, fontsize=8)
        same_n = sum(1 for a in A.ALGOS if ck_status[a]["same"])
        fig.suptitle(f"K6-B {split.replace('_','-').title()}: old fixed-0.5 protocol vs new dynamic-SR protocol "
                     f"(selected checkpoints identical for {same_n}/5 DRL algorithms)",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        png = "k6b_seen_old_vs_dynamic_sr.png" if split == "val_seen" else "k6b_unseen_old_vs_dynamic_sr.png"
        fig.savefig(plotdir / png, dpi=300)
        fig.savefig(plotdir / png.replace(".png", ".pdf")); plt.close(fig)
        for n in names:
            o = old[n]; nw = new[n]
            ov_reward = o["k6b_reward"]
            rec = {
                "split": split, "method": n, "type": nw["type"],
                "old_selected_algo_checkpoint": (f"ep{ck_status[nw['algorithm']]['old_ep']}" if nw["type"] == "DRL" else "固定"),
                "new_selected_algo_checkpoint": (f"ep{nw['episode']}" if nw["type"] == "DRL" else "固定"),
                "checkpoint_same": (ck_status[nw["algorithm"]]["same"] if nw["type"] == "DRL" else True),
                "old_average_reward": ov_reward, "new_average_reward": nw["average_reward"],
                "delta_average_reward": nw["average_reward"] - ov_reward,
                "old_sr": o["sr"], "new_sr": nw["sr"], "delta_sr": nw["sr"] - o["sr"],
                "old_e2e_ms": o["e2e_ms"], "new_e2e_ms": nw["e2e_ms"],
                "delta_e2e_ms": nw["e2e_ms"] - o["e2e_ms"],
                "old_sr_weighted_e2e_ms": o["sr_weighted_e2e_ms"],
                "new_sr_weighted_e2e_ms": nw["sr_weighted_e2e_ms"],
                "delta_sr_weighted_e2e_ms": nw["sr_weighted_e2e_ms"] - o["sr_weighted_e2e_ms"],
            }
            rows.append(rec)
    with (repdir / "k6b_old_vs_dynamic_sr_evaluation_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Dev-300 same-checkpoint protocol control
    diag_csv = K6ROOT / "history_sr_diagnostics/reports/history_sr_dev300_comparison.csv"
    diag_rows = []
    if diag_csv.exists():
        diag_rows = list(csv.DictReader(diag_csv.open()))
    lines = ["# K6-B 旧固定0.5协议 vs 新动态历史SR协议 评测对比", "",
             "日期：2026-12-15。旧结果保留不覆盖，新结果为 k6_dynamic_sr_v1。", "",
             "## 1. 新旧选中 checkpoint 是否相同", "",
             "| 算法 | 旧选中ep | 新选中ep | 是否相同 |", "|---|---:|---:|---|"]
    for a in A.ALGOS:
        c = ck_status[a]
        lines.append(f"| {a.upper()} | {c['old_ep']} | {c['new_ep']} | {'相同' if c['same'] else '不同'} |")
    lines += ["", "注意：当新旧checkpoint不同，Val-Seen/Val-Unseen上新旧差异同时包含协议修正与checkpoint变化，"
              "不能全部归因于历史SR评测修正；相同checkpoint的Dev-300对照见下方第3节。", "",
              "## 2. Val-Seen / Val-Unseen 新旧协议四指标对比", "",
              "| 任务集 | 方法 | 类型 | 旧协议奖励 | 新动态奖励 | Δ奖励 | 旧SR | 新SR | ΔSR | 旧E2E ms | 新E2E ms | 旧SR加权E2E | 新SR加权E2E |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['split']} | {r['method']} | {r['type']} | {r['old_average_reward']:.4f} | "
            f"{r['new_average_reward']:.4f} | {r['delta_average_reward']:+.4f} | "
            f"{r['old_sr']*100:.2f}% | {r['new_sr']*100:.2f}% | {r['delta_sr']*100:+.2f} pp | "
            f"{r['old_e2e_ms']:.0f} | {r['new_e2e_ms']:.0f} | "
            f"{r['old_sr_weighted_e2e_ms']:.0f} | {r['new_sr_weighted_e2e_ms']:.0f} |")
    lines += ["", "## 3. Dev-300 相同旧选中checkpoint：仅协议本身效应（协议A固定状态0.5 vs 协议B动态SR）", ""]
    if diag_rows:
        lines += ["| 算法 | 旧选中ep | Δ平均奖励 | ΔSR (pp) | Δ平均累积E2E ms | ΔSR加权E2E ms |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in diag_rows:
            lines.append(
                f"| {r['algorithm'].upper()} | {r['episode']} | {float(r['delta_average_reward']):+.4f} | "
                f"{float(r['delta_sr'])*100:+.2f} | {float(r['delta_e2e_ms']):+.0f} | "
                f"{float(r['delta_sr_weighted_e2e_ms']):+.0f} |")
    else:
        lines.append("（Dev-300诊断尚未生成）")
    lines += ["", "说明：旧协议固定状态历史SR=0.5但奖励仍按原顺序历史成功窗口离线重算；新协议状态与奖励均使用动态历史SR。"
              "固定策略不读历史SR状态，SR/E2E/SR加权E2E保持不变；其奖励为同口径顺序动态SR重算。",
              "图：`../plots/k6b_seen_old_vs_dynamic_sr.png`、`../plots/k6b_unseen_old_vs_dynamic_sr.png`；"
              "CSV：`k6b_old_vs_dynamic_sr_evaluation_comparison.csv`。", ""]
    (repdir / "K6B_OLD_VS_DYNAMIC_SR_EVALUATION_COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("OLD_VS_DYNAMIC_DONE")
    return True


def k6b_k6d_comparison():
    repdir = DYN["comparison"] / "reports"; plotdir = DYN["comparison"] / "plots"
    repdir.mkdir(parents=True, exist_ok=True); plotdir.mkdir(parents=True, exist_ok=True)
    pb = DYN["k6b"] / "reports/dynamic_summary.json"; pd = DYN["k6d"] / "reports/dynamic_summary.json"
    if not (pb.exists() and pd.exists()):
        print("WAIT both dynamic summaries"); return False
    sb = json.loads(pb.read_text()); sd = json.loads(pd.read_text())
    all_rows = []
    lines = ["# K6-B 与 K6-D 动态历史SR综合对比（统一参考奖励）", "",
             "日期：2026-12-15。由于K6-B与K6-D奖励权重不同，使用统一参考函数 Reference_B=0.1S+0.9[1−D/(80000×SR_est)] "
             "与 Reference_D=0.3S+0.7[1−D/(80000×SR_est)] 对两者轨迹交叉评价；不直接按各自Actual Reward绝对值排序。", ""]
    for split in ("val_seen", "val_unseen"):
        eb = {e["method"]: e for e in sb[split]["entries"]}
        ed = {e["method"]: e for e in sd[split]["entries"]}
        names = [e["method"] for e in sb[split]["entries"]]
        rows = []
        for n in names:
            b = eb[n]; d = ed[n]
            rec = {
                "split": split, "method": n, "type": b["type"],
                "k6b_checkpoint": b["episode"] if b["episode"] is not None else "fixed",
                "k6d_checkpoint": d["episode"] if d["episode"] is not None else "fixed",
                "k6b_average_reward": b["average_reward"], "k6d_average_reward": d["average_reward"],
                "k6b_reference_b": b["reference_b"], "k6b_reference_d": b["reference_d"],
                "k6d_reference_b": d["reference_b"], "k6d_reference_d": d["reference_d"],
                "delta_reference_b_k6d_minus_k6b": d["reference_b"] - b["reference_b"],
                "delta_reference_d_k6d_minus_k6b": d["reference_d"] - b["reference_d"],
                "k6b_sr": b["sr"], "k6d_sr": d["sr"], "delta_sr": d["sr"] - b["sr"],
                "k6b_e2e_ms": b["e2e_ms"], "k6d_e2e_ms": d["e2e_ms"],
                "delta_e2e_ms": d["e2e_ms"] - b["e2e_ms"],
                "k6b_sr_weighted_e2e_ms": b["sr_weighted_e2e_ms"],
                "k6d_sr_weighted_e2e_ms": d["sr_weighted_e2e_ms"],
                "delta_sr_weighted_e2e_ms": d["sr_weighted_e2e_ms"] - b["sr_weighted_e2e_ms"],
                "k6b_fixed_ref_reward": b["fixed_ref_reward"],
                "k6d_fixed_ref_reward": d["fixed_ref_reward"],
            }
            rows.append(rec); all_rows.append(rec)
        with (repdir / f"k6b_k6d_{split}_comparison.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        # plot DRL only 2x2 with common reference B as unified reward plus Reference_D maybe? use Reference_B
        drl_names = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
        metrics = [
            ("reference_b", "(a) Common Reference_B Reward (0.1/0.9 dynamic SR)", 1.0, "{:.4f}"),
            ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
            ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
            ("sr_weighted_e2e_ms", "(d) SR-weighted Avg Cumulative E2E (ms)", 1.0, "{:.0f}")]
        fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.5))
        xs = np.arange(len(drl_names)); w = 0.38
        for ax, (key, title, scale, fmt) in zip(axs.flat, metrics):
            bv = [eb[n][key] * scale for n in drl_names]
            dv = [ed[n][key] * scale for n in drl_names]
            b1 = ax.bar(xs - w / 2, bv, width=w, color="#9ecae1", edgecolor="#333",
                        label="K6-B (0.10/0.90)")
            b2 = ax.bar(xs + w / 2, dv, width=w, color="#f4a582", edgecolor="#333",
                        label="K6-D (0.30/0.70)")
            for b, v in zip(b1, bv):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                        va="bottom", fontsize=7)
            for b, v in zip(b2, dv):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                        va="bottom", fontsize=7)
            ax.set_xticks(xs); ax.set_xticklabels(drl_names)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(max(bv), max(dv)) * 1.18)
        axs[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"K6-B vs K6-D dynamic-SR comparison | {'Val-Seen 2498' if split=='val_seen' else 'Val-Unseen 2826'}",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(plotdir / f"k6b_k6d_{split}_comparison.png", dpi=300)
        fig.savefig(plotdir / f"k6b_k6d_{split}_comparison.pdf"); plt.close(fig)
        lines += [f"## {'Val-Seen 2498' if split == 'val_seen' else 'Val-Unseen 2826'}", "",
                  "### 五DRL算法（共同参考奖励）", "",
                  "| 方法 | K6-B ckpt | K6-D ckpt | K6-B Actual | K6-D Actual | K6-B Ref_B | K6-D Ref_B | ΔRef_B | K6-B Ref_D | K6-D Ref_D | K6-B SR | K6-D SR | K6-B E2E | K6-D E2E | K6-B SR加权E2E | K6-D SR加权E2E |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows[:5]:
            lines.append(
                f"| {r['method']} | ep{r['k6b_checkpoint']} | ep{r['k6d_checkpoint']} | "
                f"{r['k6b_average_reward']:.4f} | {r['k6d_average_reward']:.4f} | "
                f"{r['k6b_reference_b']:.4f} | {r['k6d_reference_b']:.4f} | "
                f"{r['delta_reference_b_k6d_minus_k6b']:+.4f} | {r['k6b_reference_d']:.4f} | "
                f"{r['k6d_reference_d']:.4f} | {r['k6b_sr']*100:.2f}% | {r['k6d_sr']*100:.2f}% | "
                f"{r['k6b_e2e_ms']:.0f} | {r['k6d_e2e_ms']:.0f} | "
                f"{r['k6b_sr_weighted_e2e_ms']:.0f} | {r['k6d_sr_weighted_e2e_ms']:.0f} |")
        lines += ["", "### 三种固定策略（同一轨迹，奖励按配置重算）", "",
                  "| 策略 | K6-B Actual | K6-D Actual | Ref_B | Ref_D | SR | E2E ms | SR加权E2E ms |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows[5:]:
            lines.append(
                f"| {r['method']} | {r['k6b_average_reward']:.4f} | {r['k6d_average_reward']:.4f} | "
                f"{r['k6b_reference_b']:.4f} | {r['k6b_reference_d']:.4f} | {r['k6b_sr']*100:.2f}% | "
                f"{r['k6b_e2e_ms']:.0f} | {r['k6b_sr_weighted_e2e_ms']:.0f} |")
        lines.append("")
    (repdir / "K6B_K6D_COMPREHENSIVE_COMPARISON.md").write_text("\n".join(lines) + "\n")
    with (repdir / "k6b_k6d_val_seen_val_unseen_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    # fixed strategies comparison report
    fl = ["# K6-B 与 K6-D 固定策略动态SR指标重算对比", "",
          "固定策略不读取历史SR/奖励状态；同一任务集上两配置的SR、平均累积E2E、SR加权平均累积E2E完全相同，"
          "仅平均奖励按0.10/0.90与0.30/0.70重算（同轨迹、同动态SR_est序列）。", "",
          "| 任务集 | 策略 | SR | 平均累积E2E ms | SR加权E2E ms | K6-B Actual | K6-D Actual | Reference_B | Reference_D |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in all_rows:
        if r["type"] != "Fixed": continue
        fl.append(f"| {r['split']} | {r['method']} | {r['k6b_sr']*100:.2f}% | "
                  f"{r['k6b_e2e_ms']:.0f} | {r['k6b_sr_weighted_e2e_ms']:.0f} | "
                  f"{r['k6b_average_reward']:.4f} | {r['k6d_average_reward']:.4f} | "
                  f"{r['k6b_reference_b']:.4f} | {r['k6b_reference_d']:.4f} |")
    fl += ["", "数据来源：旧固定策略逐任务结果完整性/等价性审计通过后，按原manifest顺序动态历史SR重算；"
           "详见 `K6_FIXED_STRATEGY_REUSE_AUDIT.md`。", ""]
    (repdir / "K6B_K6D_FIXED_STRATEGIES_COMPARISON.md").write_text("\n".join(fl) + "\n")
    print("K6B_K6D_COMPARISON_DONE")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["k6b", "k6d", "comparison", "old_vs_dynamic", "k6b_k6d", "all"], required=True)
    ap.add_argument("--split", choices=["val_seen", "val_unseen", "all"], default="all")
    args = ap.parse_args()
    splits = ("val_seen", "val_unseen") if args.split == "all" else (args.split,)
    if args.stage in ("k6b", "all"):
        if not build_family("k6b", splits):
            return 2
    if args.stage in ("k6d", "all"):
        if not build_family("k6d", splits):
            return 2
    if args.stage in ("comparison", "old_vs_dynamic", "all"):
        if args.stage != "k6b_k6d":
            if not old_vs_dynamic():
                return 2
    if args.stage in ("comparison", "k6b_k6d", "all"):
        if not k6b_k6d_comparison():
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
