#!/usr/bin/env python3
"""Export independent per-task logs for Dev-300 (44x300) and Val-Seen (4x2498).

Writes compressed CSVs under dev300/per_task/ and val_seen/per_task/, plus
complete-summary copies and a manifest. Server journals remain canonical raw.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

FIELDS = ["split", "task_id", "task_order", "task_index", "map_id", "algorithm", "model_name",
          "checkpoint_episode", "checkpoint_path", "checkpoint_sha256", "success", "reward",
          "reward_success_component", "reward_latency_component", "avg_single_step_latency_ms",
          "cumulative_latency_ms", "cumulative_e2e_ms", "valid_service_count", "navigation_steps",
          "termination_reason", "failure_reason", "zero_service_task", "no_feasible_mec_count",
          "mec_selection_counts", "expert_selection_counts", "history_sr_before", "history_sr_after",
          "formula_episode_reward", "sum_step_rewards", "reward_identity_error",
          "eval_deterministic", "exploration_off"]


def to_row(r, split, algo, ep, model_name):
    def js(v):
        return json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
    reward = bl.fnum(r.get("actual_episode_reward", r.get("reward", r.get("original_reward", 0.0))), 0.0)
    T = int(bl.fnum(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("valid_service_count", 0))), 0) or 0)
    D = bl.fnum(r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0))), 0.0)
    L = (D / T) if T > 0 else None
    S = bool(r.get("success"))
    mec = r.get("mec_selection_counts", r.get("selected_mec_counts"))
    ex = r.get("expert_selection_counts", r.get("selected_expert_counts"))
    return {
        "split": split, "task_id": r.get("task_id"), "task_order": r.get("order_idx", r.get("task_order")),
        "task_index": r.get("task_index"), "map_id": r.get("map", r.get("map_id")),
        "algorithm": algo, "model_name": model_name,
        "checkpoint_episode": ep, "checkpoint_path": r.get("checkpoint_path"),
        "checkpoint_sha256": r.get("checkpoint_sha256"),
        "success": int(S), "reward": reward,
        "reward_success_component": bl.fnum(r.get("reward_success_component"), 0.1 if S else 0.0),
        "reward_latency_component": bl.fnum(r.get("reward_latency_component"), (0.9 * (1 - L / 400.0)) if (T > 0 and L is not None) else 0.0),
        "avg_single_step_latency_ms": L if L is not None else "",
        "cumulative_latency_ms": D, "cumulative_e2e_ms": D,
        "valid_service_count": T, "navigation_steps": r.get("navigation_steps", r.get("decision_steps")),
        "termination_reason": r.get("termination_reason", r.get("terminal_reason")),
        "failure_reason": r.get("failure_reason", "" if S else r.get("termination_reason", r.get("terminal_reason"))),
        "zero_service_task": bool(T <= 0),
        "no_feasible_mec_count": r.get("no_feasible_mec_count", 0),
        "mec_selection_counts": js(mec), "expert_selection_counts": js(ex),
        "history_sr_before": r.get("history_sr_before"), "history_sr_after": r.get("history_sr_after"),
        "formula_episode_reward": r.get("formula_episode_reward"),
        "sum_step_rewards": r.get("sum_step_rewards"),
        "reward_identity_error": r.get("reward_identity_error"),
        "eval_deterministic": r.get("eval_deterministic"), "exploration_off": r.get("exploration_off"),
    }


def write_gz_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{__import__('os').getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev300-only", action="store_true")
    ap.add_argument("--val-seen-only", action="store_true")
    ap.add_argument("--algorithm", default="")
    args = ap.parse_args()
    bl.ensure_dirs()
    man = []
    sel_man = bl.read_json(bl.ROOT / "checkpoint_selection_manifest.json", {}) or {}
    sel = {s["algorithm_key"]: s for s in sel_man.get("selected", [])}
    if not args.val_seen_only:
        # Dev-300 all 44 candidates
        cdir = bl.DEV300 / "complete"; cdir.mkdir(parents=True, exist_ok=True)
        for algo in bl.ALGO_ORDER:
            for ep in bl.CANDIDATE_EPISODES:
                src = bl.DEV300_ROOT / algo / f"ep{ep}"
                jp = src / "journal.jsonl"
                if not jp.exists() or not (src / "DONE").exists():
                    raise SystemExit(f"Dev-300 journal missing/incomplete: {jp}")
                rows = [to_row(r, "dev300", algo, ep, f"{bl.LABEL[algo]}-NetDepth-FixedLR-ep{ep}")
                        for r in bl.read_history(jp)]
                out = bl.DEV300 / "per_task" / f"{algo}_ep{ep}.csv.gz"
                write_gz_csv(out, rows)
                csrc = src / "complete.json"
                cdst = cdir / f"{algo}_ep{ep}.json"
                if csrc.exists():
                    shutil.copy2(csrc, cdst)
                man.append({"split": "dev300", "algorithm": algo, "episode": ep, "n_rows": len(rows),
                            "repo_path": str(out), "size_bytes": out.stat().st_size,
                            "sha256": bl.sha256_file(out), "server_journal": str(jp),
                            "server_journal_sha256": bl.sha256_file(jp),
                            "complete_json": str(cdst)})
    if args.dev300_only:
        bl.write_csv(bl.DATA / "per_task_logs_manifest_dev300.csv", man)
        print(json.dumps({"n_files": len(man), "rows_dev300": sum(x["n_rows"] for x in man)}, ensure_ascii=False))
        return
    # Val-Seen 4 selected
    vdir = bl.VAL_SEEN / "complete"; vdir.mkdir(parents=True, exist_ok=True)
    val_algos = [args.algorithm] if args.algorithm else bl.ALGO_ORDER
    for algo in val_algos:
        src = bl.VAL_SEEN_ROOT / algo
        jp = src / "journal.jsonl"
        if not jp.exists() or not (src / "DONE").exists():
            raise SystemExit(f"Val-Seen journal missing/incomplete: {jp}")
        ep = int(sel[algo]["selected_episode"])
        rows = [to_row(r, "val_seen", algo, ep, f"{bl.LABEL[algo]}-NetDepth-FixedLR-C1")
                for r in bl.read_history(jp)]
        out = bl.VAL_SEEN / "per_task" / f"{algo}.csv.gz"
        write_gz_csv(out, rows)
        csrc = src / "complete.json"
        cdst = vdir / f"{algo}.json"
        if csrc.exists():
            shutil.copy2(csrc, cdst)
        man.append({"split": "val_seen", "algorithm": algo, "episode": ep, "n_rows": len(rows),
                    "repo_path": str(out), "size_bytes": out.stat().st_size,
                    "sha256": bl.sha256_file(out), "server_journal": str(jp),
                    "server_journal_sha256": bl.sha256_file(jp),
                    "complete_json": str(cdst)})
    if not args.val_seen_only:
        # Merge with existing dev300 manifest entries if needed
        pass
    if args.algorithm:
        bl.write_csv(bl.VAL_SEEN / "per_task" / f"manifest_{args.algorithm}.csv", man)
        bl.write_json_atomic(bl.VAL_SEEN / "per_task" / f"manifest_{args.algorithm}.json",
                             {"time": bl.now_bjt(), "algorithm": args.algorithm, "fields": FIELDS, "entries": man})
        print(json.dumps({"algorithm": args.algorithm, "n_files": len(man),
                          "rows_val_seen": sum(x["n_rows"] for x in man if x["split"] == "val_seen")}, ensure_ascii=False))
        return
    bl.write_csv(bl.DATA / "per_task_logs_manifest.csv", man)
    bl.write_json_atomic(bl.DATA / "per_task_logs_manifest.json", {
        "time": bl.now_bjt(), "fields": FIELDS,
        "total_rows_dev300": 44 * 300, "total_rows_val_seen": 4 * 2498,
        "entries": man})
    print(json.dumps({"n_files": len(man), "rows_dev300": sum(x["n_rows"] for x in man if x["split"] == "dev300"),
                      "rows_val_seen": sum(x["n_rows"] for x in man if x["split"] == "val_seen")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
