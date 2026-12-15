#!/usr/bin/env python3
"""Dynamic-SR Dev-300 checkpoint selection for K6-B / K6-D."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k6dyn_analysis as A  # noqa: E402

K6ROOT = HERE.parents[1]
LOGD = Path("/data/citynav_mec/logs/p9_k6dyn")
CHECKPOINT_ROOTS = {
    "k6b": {
        "dqn": Path("/data/citynav_mec/runs/p9_k/k6/B_dqn"),
        "sac": Path("/data/citynav_mec/runs/p9_k/k6/B_sac"),
        "td3": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_td3"),
        "ddpg": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg"),
        "ppo": Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ppo"),
    },
    "k6d": {
        "dqn": Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn"),
        "sac": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_sac"),
        "td3": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_td3"),
        "ddpg": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg"),
        "ppo": Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo"),
    },
}
REPDIR = {
    "k6b": K6ROOT / "dynamic_sr_evaluation/k6b/reports",
    "k6d": K6ROOT / "dynamic_sr_evaluation/k6d/reports",
}
FIELDS = ["algorithm", "episode", "checkpoint", "checkpoint_sha256", "method",
          "reward_family", "average_reward", "k6b_reward", "k6d_reward",
          "reference_b", "reference_d", "fixed_ref_reward", "fixed_ref_d",
          "sr", "n_success", "n", "e2e_ms", "e2e_success_ms", "e2e_failure_ms",
          "sr_weighted_e2e_ms", "regret_mean", "steps_mean", "steps_success",
          "steps_failure", "premature_stop", "step_cap", "out_of_bounds",
          "collision", "sr_hist_mean", "sr_hist_last", "sr_base_mean",
          "sr_base_min", "sr_base_max", "expert_small", "expert_medium",
          "expert_ts", "expert_tm", "expert_large", "max_online_offline_diff",
          "selected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["k6b", "k6d"], required=True)
    args = ap.parse_args()
    fam = args.family
    rep = REPDIR[fam]
    rep.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    table = []
    missing = []
    for algo in A.ALGOS:
        for ep in A.EPS:
            method = A.method_name(fam, algo, ep)
            rows, info = A.load_dynamic_journal(fam, "dev300", method)
            ckpt = CHECKPOINT_ROOTS[fam][algo] / f"stage_{ep}.pt"
            if rows is None or not info["complete"]:
                missing.append(f"{method}:{info['n']}/{info['expected']}")
                continue
            if not ckpt.exists():
                missing.append(f"{method}:no_ckpt")
                continue
            m = A.compute_metrics_dynamic(rows, fam)
            rec = {"algorithm": algo, "episode": ep, "checkpoint": str(ckpt),
                   "checkpoint_sha256": A.sha256_file(ckpt),
                   "method": method, "reward_family": fam,
                   **{k: m[k] for k in FIELDS if k in m},
                   "validation": {"complete": info["complete"],
                                  "order_ok": info["order_ok"],
                                  "prefix_ok": info["prefix_ok"],
                                  "duplicates": info["duplicates"],
                                  "missing": info["missing"],
                                  "extra": info["extra"]}}
            table.append(rec)
    if missing:
        print("INCOMPLETE:", missing[:10], "count", len(missing))
    selected = {}
    close_info = {}
    for algo in A.ALGOS:
        cands = [r for r in table if r["algorithm"] == algo]
        if len(cands) != len(A.EPS):
            print("WAITING_ALGO", algo, len(cands)); continue
        pick, close = A.select_from_metrics(cands)
        selected[algo] = pick
        close_info[algo] = [c["episode"] for c in close]
    if len(selected) != 5:
        print("SELECTION_INCOMPLETE", {a: a in selected for a in A.ALGOS})
        return 1
    csv_name = ("k6b_dynamic_sr_dev300_checkpoint_metrics.csv" if fam == "k6b"
                else "k6d_dev300_checkpoint_metrics.csv")
    with (rep / csv_name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in table:
            sel = selected.get(r["algorithm"])
            r2 = {k: r.get(k) for k in FIELDS if k != "selected"}
            r2["selected"] = bool(sel and sel["episode"] == r["episode"])
            w.writerow(r2)
    man = {
        "protocol": "k6_dynamic_sr_v1",
        "family": fam,
        "split": "dev300", "n_tasks": 300,
        "manifest": str(A.DEV_MANIFEST),
        "manifest_sha256": A.sha256_file(A.DEV_MANIFEST),
        "reward_family": fam,
        "reward_a": A.REWARD_CFG[fam][0], "reward_b": A.REWARD_CFG[fam][1],
        "candidates": A.EPS,
        "selection_rule": ("max average dynamic-SR reward; candidates within "
                           f"{A.CLOSE} of best: lower SR-weighted E2E, higher SR, "
                           "smaller episode"),
        "selected": {},
    }
    for algo, p in selected.items():
        man["selected"][algo] = {
            "episode": p["episode"], "method": p["method"],
            "checkpoint": p["checkpoint"],
            "checkpoint_sha256": p["checkpoint_sha256"],
            "metrics": {k: p[k] for k in (
                "average_reward", "k6b_reward", "k6d_reward", "reference_b",
                "reference_d", "fixed_ref_reward", "sr", "e2e_ms",
                "e2e_success_ms", "sr_weighted_e2e_ms", "regret_mean",
                "steps_mean", "max_online_offline_diff")},
            "close_candidates_within_0.005": close_info[algo],
        }
    man_name = ("K6B_DYNAMIC_SR_SELECTED_CHECKPOINT_MANIFEST.json" if fam == "k6b"
                else "K6D_SELECTED_CHECKPOINT_MANIFEST.json")
    (rep / man_name).write_text(json.dumps(man, indent=1) + "\n")
    (LOGD / f"selected_{fam}_dynamic.json").write_text(json.dumps(man, indent=1) + "\n")

    # Markdown selection report
    title = ("K6-B 动态历史SR Dev-300 checkpoint 选择" if fam == "k6b"
             else "K6-D 动态历史SR Dev-300 checkpoint 选择")
    lines = [f"# {title}", "",
             f"协议：k6_dynamic_sr_v1；完整非分片 Dev-300 300 条任务（manifest SHA "
             f"`{man['manifest_sha256'][:12]}…`）；空历史SR窗口初始 0.5；逐任务动态更新；"
             f"奖励 {A.REWARD_CFG[fam][0]:.2f}/{A.REWARD_CFG[fam][1]:.2f}；"
             "冻结确定性策略。",
             f"选择规则：Dev-300 平均实际奖励最高；与最高奖励相差 < {A.CLOSE} 的候选依次比较"
             "SR加权平均累积E2E 更低、SR 更高、Episode 更小。", "",
             "| 算法 | 选中 ckpt | 实际平均奖励 | Reference_B | Reference_D | SR | 平均累积E2E ms | SR加权E2E ms | Fixed Ref | 理由 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for algo in A.ALGOS:
        p = selected[algo]
        cands = [r for r in table if r["algorithm"] == algo]
        best = max(r["average_reward"] for r in cands)
        reason = ("最高平均奖励" if len(close_info[algo]) == 1 else
                  f"奖励差<{A.CLOSE}，选择SR加权E2E更低/SR更高者（近邻ep{close_info[algo]}）")
        lines.append(
            f"| {algo.upper()} | ep{p['episode']} | {p['average_reward']:.4f} | "
            f"{p['reference_b']:.4f} | {p['reference_d']:.4f} | {p['sr']*100:.2f}% | "
            f"{p['e2e_ms']:.0f} | {p['sr_weighted_e2e_ms']:.0f} | "
            f"{p['fixed_ref_reward']:.4f} | {reason} |")
    lines += ["", "## 全部候选指标", "",
              "| 算法 | Episode | 平均奖励 | SR | E2E ms | SR加权E2E ms | Fixed Ref | 选中 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(table, key=lambda x: (A.ALGOS.index(x["algorithm"]), x["episode"])):
        lines.append(f"| {r['algorithm'].upper()} | {r['episode']} | {r['average_reward']:.4f} | "
                     f"{r['sr']*100:.2f}% | {r['e2e_ms']:.0f} | "
                     f"{r['sr_weighted_e2e_ms']:.0f} | {r['fixed_ref_reward']:.4f} | "
                     f"{'是' if r['episode'] == selected[r['algorithm']]['episode'] else ''} |")
    lines += ["", f"完整 CSV：`{csv_name}`；checkpoint SHA256 与选中 manifest 见 `{man_name}`。", ""]
    rep_name = ("K6B_DYNAMIC_SR_DEV300_CHECKPOINT_SELECTION.md" if fam == "k6b"
                else "K6D_DEV300_CHECKPOINT_SELECTION.md")
    (rep / rep_name).write_text("\n".join(lines) + "\n")

    if fam == "k6b":
        # old vs new comparison
        old_man_p = Path("/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json")
        old_man = json.loads(old_man_p.read_text())["selected"]
        old_csv = K6ROOT / "k6b_five_algorithm_training/reports/k6b_dev300_checkpoint_metrics.csv"
        old_rows = {}
        if old_csv.exists():
            for r in csv.DictReader(old_csv.open()):
                key = (r["algorithm"], int(r["episode"]))
                old_rows[key] = r
        cl = ["# K6-B 新旧 checkpoint 选择对比（固定0.5协议 vs 动态SR协议）", "",
              "注意：下表区分评价协议变化与新 checkpoint 选择的影响。旧协议 = K6-B 固定历史SR状态0.5；"
              "新协议 = k6_dynamic_sr_v1 完整非分片动态历史SR。", "",
              "| 算法 | 旧选中 ep | 旧协议@旧ckpt 奖励 | 动态@旧ckpt 奖励 | 协议效应(Δ) | 新选中 ep | 动态@新ckpt 奖励 | 旧协议@新ckpt 奖励 | 选择效应(Δ) | 总变化 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        comp = {}
        for algo in A.ALGOS:
            old_ep = int(old_man[algo]["episode"])
            new_ep = selected[algo]["episode"]
            dyn_by_ep = {r["episode"]: r for r in table if r["algorithm"] == algo}
            old_old = old_rows.get((algo, old_ep))
            old_new = old_rows.get((algo, new_ep))
            def old_rew(ep):
                r = old_rows.get((algo, ep))
                if not r: return None
                return float(r["k6b_reward"])
            def old_sr(ep):
                r = old_rows.get((algo, ep))
                return float(r["sr"]) if r else None
            old_at_old = old_rew(old_ep)
            dyn_at_old = dyn_by_ep[old_ep]["average_reward"]
            dyn_at_new = dyn_by_ep[new_ep]["average_reward"]
            old_at_new = old_rew(new_ep)
            prot = (dyn_at_old - old_at_old) if old_at_old is not None else None
            sel_eff = dyn_at_new - dyn_at_old
            tot = dyn_at_new - old_at_old if old_at_old is not None else None
            comp[algo] = {
                "old_selected_episode": old_ep,
                "old_protocol_reward_at_old": old_at_old,
                "dynamic_reward_at_old": dyn_at_old,
                "protocol_effect_at_old": prot,
                "new_selected_episode": new_ep,
                "dynamic_reward_at_new": dyn_at_new,
                "old_protocol_reward_at_new": old_at_new,
                "checkpoint_selection_effect": sel_eff,
                "total_change": tot,
                "old_protocol_sr_at_old": old_sr(old_ep),
                "dynamic_sr_at_old": dyn_by_ep[old_ep]["sr"],
                "dynamic_sr_at_new": dyn_by_ep[new_ep]["sr"],
                "old_protocol_sr_at_new": old_sr(new_ep),
                "sha256_new": dyn_by_ep[new_ep]["checkpoint_sha256"],
            }
            def f(x): return "N/A" if x is None else f"{x:.4f}"
            cl.append(f"| {algo.upper()} | {old_ep} | {f(old_at_old)} | {f(dyn_at_old)} | "
                      f"{'N/A' if prot is None else f'{prot:+.4f}'} | {new_ep} | "
                      f"{f(dyn_at_new)} | {f(old_at_new)} | {sel_eff:+.4f} | "
                      f"{'N/A' if tot is None else f'{tot:+.4f}'} |")
        cl += ["", "拆分规则：协议效应 = 动态SR@旧checkpoint − 旧协议@旧checkpoint；"
               "选择效应 = 动态SR@新checkpoint − 动态SR@旧checkpoint；总变化 = 协议效应+选择效应。",
               "", "| 算法 | 旧协议 SR(旧ckpt) | 动态 SM SR(旧ckpt) | 动态 SR(新ckpt) | 旧协议 SR(新ckpt) |",
               "|---|---:|---:|---:|---:|"]
        for algo in A.ALGOS:
            c = comp[algo]
            def p(x): return "N/A" if x is None else f"{x*100:.2f}%"
            cl.append(f"| {algo.upper()} | {p(c['old_protocol_sr_at_old'])} | "
                      f"{p(c['dynamic_sr_at_old'])} | {p(c['dynamic_sr_at_new'])} | "
                      f"{p(c['old_protocol_sr_at_new'])} |")
        (rep / "K6B_OLD_VS_NEW_CHECKPOINT_COMPARISON.md").write_text("\n".join(cl) + "\n")
        (rep / "k6b_old_vs_new_checkpoint_comparison.json").write_text(
            json.dumps(comp, indent=1) + "\n")
    print("SELECTED", fam, {a: p["episode"] for a, p in selected.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
