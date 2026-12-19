#!/usr/bin/env python3
"""Lock best K10-A checkpoint per algorithm: ONLY highest Dev-300 mean K10-A
reward (full precision; exact tie -> lower candidate episode)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

CSV_FIELDS = [
    "config", "algorithm", "episode", "checkpoint_path", "checkpoint_sha256",
    "dev300_n", "dev300_n_success", "dev300_n_failure", "dev300_sr",
    "dev300_avg_reward", "success_avg_single_step_latency_ms",
    "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s",
    "n_zero_service", "max_reward_identity_error", "max_history_error", "audit_pass",
]


def algo_entries(algo, ck_manifest, tasks):
    out = []
    for ep in CANDIDATE_EPISODES:
        key = f"K10-A-{ALGO_DISPLAY[algo]}-ep{ep}"
        ce = ck_manifest["entries"].get(key, {})
        jp = DEV300_DIR / algo / f"ep{ep:04d}" / "journal.jsonl"
        done = (DEV300_DIR / algo / f"ep{ep:04d}" / "DONE").exists()
        e = {
            "config_name": "K10-A", "algorithm": algo, "algorithm_display": ALGO_DISPLAY[algo],
            "episode": int(ep), "checkpoint_path": str(checkpoint_path(algo, ep)),
            "checkpoint_sha256": ce.get("sha256"),
            "checkpoint_valid": bool(ce.get("valid")),
            "journal_path": str(jp), "done": bool(done), "complete": False,
        }
        rows = read_journal(jp, drop_partial=True) if jp.exists() else []
        if len(rows) == len(tasks):
            aud = audit_rows(rows, tasks, "dev300", checkpoint_episode=ep,
                             checkpoint_sha256=e["checkpoint_sha256"])
            m = aud["metrics"]
            e.update({
                "complete": True,
                "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"],
                "sr": m["sr"], "dev300_avg_reward": m["avg_reward"],
                "success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                "success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                "success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                "n_zero_service": sum(1 for r in rows if int(r["valid_mec_service_count"]) <= 0),
                "max_reward_identity_error": max((float(r["reward_identity_error"]) for r in rows), default=0.0),
                "max_history_error": max(aud["max_history_before_error"], aud["max_history_after_error"]),
                "audit_pass": bool(aud["audit_pass"] and ce.get("valid")),
                "audit_errors": aud["errors"][:5],
            })
            if e["checkpoint_sha256"] is None:
                e["checkpoint_sha256"] = ce.get("sha256")
        else:
            e.update({"n": len(rows), "complete": False, "audit_pass": False})
        out.append(e)
    return out


def write_csv(all_entries):
    # Stable order: only complete checkpoints count; include all rows with complete flag at end.
    rows = []
    for algo in ALGOS:
        for e in all_entries.get(algo, []):
            rows.append({
                "config": "K10-A",
                "algorithm": ALGO_DISPLAY[algo],
                "episode": e["episode"],
                "checkpoint_path": e["checkpoint_path"],
                "checkpoint_sha256": e.get("checkpoint_sha256", ""),
                "dev300_n": e.get("n", 0),
                "dev300_n_success": e.get("n_success", ""),
                "dev300_n_failure": e.get("n_failure", ""),
                "dev300_sr": e.get("sr", ""),
                "dev300_avg_reward": e.get("dev300_avg_reward", ""),
                "success_avg_single_step_latency_ms": e.get("success_avg_single_step_latency_ms", ""),
                "success_avg_cumulative_latency_ms": e.get("success_avg_cumulative_latency_ms", ""),
                "success_avg_cumulative_latency_s": e.get("success_avg_cumulative_latency_s", ""),
                "n_zero_service": e.get("n_zero_service", ""),
                "max_reward_identity_error": e.get("max_reward_identity_error", ""),
                "max_history_error": e.get("max_history_error", ""),
                "audit_pass": e.get("audit_pass", False),
            })
    p = DATA_DIR / "K10A_DEV300_ALL_CHECKPOINT_METRICS.csv"
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(p)


def write_report(all_entries, selected):
    lines = []
    lines.append("# K10-A Dev-300 checkpoint 筛选结果")
    lines.append("")
    lines.append(f"更新时间：{now_bjt()}。评测协议：固定 Dev-300 共 300 条唯一任务，任务顺序固定，全部成功与失败任务均计入 K10-A 原始平均奖励。唯一筛选标准：每种算法分别选择 Dev-300 全部 300 条任务 K10-A 平均奖励 `J_dev(theta)=sum_i G_i/300` 最高的候选 checkpoint；完整精度比较；若平均奖励完全相等，按候选 Episode 升序取第一个最大值，不引入其他指标。未使用 SR、时延、K9-A/K9-C 奖励或 Val-Seen 结果筛选。")
    lines.append("")
    for algo in ALGOS:
        es = all_entries.get(algo, [])
        completed = [e for e in es if e.get("audit_pass")]
        sel = selected.get(algo)
        if sel:
            m = sel["dev300_metrics"]
            lines.append(f"{ALGO_DISPLAY[algo]}：9 个候选 checkpoint 已完成 {len(completed)}/9，选中 Episode {sel['episode']}，checkpoint `{sel['checkpoint_path']}`，SHA256 `{sel['checkpoint_sha256']}`；Dev-300 平均奖励 {m['dev300_avg_reward']:.9f}，SR {m['sr']*100:.2f}%，成功任务平均单步服务时延 {m['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延 {m['success_avg_cumulative_latency_ms']:.3f} ms（{m['success_avg_cumulative_latency_s']:.3f} s），成功 {m['n_success']} 条、失败 {m['n_failure']} 条。")
            others = sorted([e for e in es], key=lambda x: int(x["episode"]))
            detail = "；".join(f"Episode {e['episode']} 平均奖励 {e.get('dev300_avg_reward', float('nan')):.9f}" for e in others if e.get("complete"))
            if detail:
                lines.append(f"候选比较（仅记录，不参与排名）：{detail}。")
        else:
            lines.append(f"{ALGO_DISPLAY[algo]}：Dev-300 已完成 {len(completed)}/9 个候选 checkpoint，最佳 checkpoint 尚未锁定。")
        lines.append("")
    lines.append("筛选严格以 Dev-300 K10-A 平均奖励最大值为唯一标准；Episode 5000 与其他候选完全相同地参与排名，不额外执行 Episode 5000 的 Val-Seen 对照实验；每种算法只使用由 Dev-300 选出的单个最佳 checkpoint 进行 Val-Seen 正式闭环评测。")
    lines.append("")
    (REPORTS_DIR / "K10A_DEV300_CHECKPOINT_SELECTION.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=ALGOS + ["all"], default="all")
    args = ap.parse_args()
    tasks, _mpath, _msha, _isha = load_tasks("dev300")
    ck_manifest = json.loads((MANIFESTS_DIR / "K10A_DEV300_CHECKPOINT_MANIFEST.json").read_text())
    sel_p = MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json"
    existing = json.loads(sel_p.read_text()) if sel_p.exists() else {}
    selected = existing.get("selected", {})
    all_entries = {}
    algos = ALGOS if args.algorithm == "all" else [args.algorithm]
    # Compute entries for all algorithms if possible to keep CSV consistent, or at least requested + previously complete.
    for algo in ALGOS:
        all_entries[algo] = algo_entries(algo, ck_manifest, tasks)
    for algo in algos:
        es = all_entries[algo]
        complete_valid = [e for e in es if e.get("complete") and e.get("audit_pass")]
        if len(complete_valid) == len(CANDIDATE_EPISODES):
            best = select_best_checkpoint(complete_valid)
            m = {
                "n": best["n"], "n_success": best["n_success"], "n_failure": best["n_failure"],
                "sr": best["sr"], "dev300_avg_reward": best["dev300_avg_reward"],
                "success_avg_single_step_latency_ms": best["success_avg_single_step_latency_ms"],
                "success_avg_cumulative_latency_ms": best["success_avg_cumulative_latency_ms"],
                "success_avg_cumulative_latency_s": best["success_avg_cumulative_latency_s"],
                "n_zero_service": best["n_zero_service"],
                "max_reward_identity_error": best["max_reward_identity_error"],
                "max_history_error": best["max_history_error"],
            }
            selected[algo] = {
                "config_name": "K10-A", "algorithm": algo, "algorithm_display": ALGO_DISPLAY[algo],
                "episode": int(best["episode"]),
                "checkpoint_path": best["checkpoint_path"],
                "checkpoint_sha256": best["checkpoint_sha256"],
                "selection_criterion": "argmax Dev-300 mean K10-A raw reward (all 300 tasks, full precision); exact tie -> lower episode",
                "selection_reason": "highest_dev300_k10a_avg_reward",
                "selected_at": now_bjt(),
                "dev300_metrics": m,
                "candidate_metrics": [
                    {k: e.get(k) for k in ("episode", "checkpoint_sha256", "dev300_avg_reward", "sr",
                                           "success_avg_single_step_latency_ms",
                                           "success_avg_cumulative_latency_ms", "n_success", "n_failure")}
                    for e in sorted(es, key=lambda x: int(x["episode"]))
                ],
            }
            print(f"SELECTED {algo} ep={best['episode']} avg_reward={best['dev300_avg_reward']:.12f} sr={best['sr']:.6f}", flush=True)
    obj = {
        "schema": "k10a_selected_checkpoints_v1",
        "updated_at": now_bjt(),
        "config_name": "K10-A",
        "criterion": "Dev-300 mean K10-A reward over all 300 tasks (success + failure); higher is better; exact tie -> lower episode; no other metric used",
        "candidate_episodes": CANDIDATE_EPISODES,
        "selected": selected,
    }
    write_json_atomic(sel_p, obj)
    write_csv(all_entries)
    write_report(all_entries, selected)
    print("SELECT_DONE", sorted(selected.keys()))


if __name__ == "__main__":
    main()
