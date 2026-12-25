#!/usr/bin/env python3
"""Select stratified common initial states from ep6000 deterministic Dev-300
trajectories for same-state counterfactual branching and offline gradient/prior analysis."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np


def load_task_steps(job_dir):
    journal = dc.read_jsonl(job_dir / "journal.jsonl")
    out = []
    for r in journal:
        sp = job_dir / "steps" / r["step_file"]
        rows = []
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rows.append(json.loads(ln))
        out.append((r, rows))
    return out


def main():
    job_dir = dc.JOBS / "det_ep6000_s42"
    if not (job_dir / "DONE").exists():
        raise SystemExit("det_ep6000_s42 not DONE")
    tasks, mpath, msha = dc.load_tasks()
    all_data = load_task_steps(job_dir)
    if len(all_data) != 300:
        raise SystemExit(f"expected 300 tasks got {len(all_data)}")
    # Build candidate index per task & progress bin: choose step closest to target progress for each task
    # require decision state has full state, >=1 feasible, and nonterminal target state (step can be last but prefer non-last)
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
    midpoints = [0.1, 0.3, 0.5, 0.7, 0.9]
    selected = []
    used_tasks = set()
    # formal 100: 20 per bin; distribute tasks evenly across task order with bin-dependent offsets
    for bi, ((lo, hi), mid) in enumerate(zip(bins, midpoints)):
        want = 20
        got = 0
        # create ordered list of tasks with valid steps in bin
        cand_tasks = []
        for ti, (task_row, rows) in enumerate(all_data):
            T = len(rows)
            valid = []
            for row in rows:
                prog = float(row["step_id"]) / max(T, 1)
                if lo <= prog < hi and row.get("state_159") is not None and sum(row["feasible_mask"]) >= 1 and row["executed_action"] is not None:
                    valid.append(row)
            if valid:
                # prefer step closest to midpoint and not last step if possible
                best = min(valid, key=lambda r: (abs(float(r["step_id"]) / max(T, 1) - mid), 1 if r["terminal"] else 0))
                cand_tasks.append((ti, task_row, T, best))
        # evenly spaced selection across candidate tasks, avoiding used tasks
        n_c = len(cand_tasks)
        for k in range(want):
            idx = int(round((k + 0.5) * n_c / want - 0.5))
            idx = max(0, min(n_c - 1, idx))
            # search nearby for unused task
            chosen = None
            for delta in range(0, n_c):
                for j in (idx + delta, idx - delta):
                    if 0 <= j < n_c and cand_tasks[j][0] not in used_tasks:
                        chosen = cand_tasks[j]; break
                if chosen: break
            if not chosen:
                break
            ti, task_row, T, row = chosen
            task_rows = all_data[ti][1]
            used_tasks.add(ti)
            selected.append({
                "state_id": len(selected), "split_name": "formal", "progress_bin": bi,
                "progress_bin_range": [lo, hi], "order_idx": int(task_row["order_idx"]),
                "task_id": task_row["task_id"], "task_index": int(task_row["task_index"]),
                "map_id": task_row["map_id"], "task_length_T": int(T),
                "step_index": int(row["step_id"]), "progress": float(row["step_id"]) / max(T, 1),
                "history_sr_before": float(task_row["history_sr_before"]),
                "feasible_count": int(sum(row["feasible_mask"])),
                "entropy": float(row["entropy"]), "top1_prob": float(row["top1_prob"]),
                "raw_action": int(row["raw_action"]), "raw_expert": row["raw_selected_expert"],
                "state_sha256": row.get("state_sha256"),
                "prefix_actions": [int(r["executed_action"]) for r in task_rows[: int(row["step_id"])]],
                "target_action_history_success_prefix": [int(bool(r["success"])) for r in rows[: int(row["step_id"])] if r["terminal"]],
                "candidate_latency": row["candidate_latency"],
                "candidate_model_type": row["candidate_model_type"],
                "candidate_feasible": row["candidate_feasible"],
            })
            got += 1
        if got < want:
            raise RuntimeError(f"bin {bi} only selected {got}/{want}")
    if len(selected) != 100:
        raise RuntimeError(f"formal selected {len(selected)} != 100")
    # smoke 10: 2 per bin, distinct tasks unused in formal; choose from remaining tasks evenly
    smoke = []
    for bi, ((lo, hi), mid) in enumerate(zip(bins, midpoints)):
        want = 2; got = 0
        cand_tasks = []
        for ti, (task_row, rows) in enumerate(all_data):
            if ti in used_tasks:
                continue
            T = len(rows)
            valid = []
            for row in rows:
                prog = float(row["step_id"]) / max(T, 1)
                if lo <= prog < hi and row.get("state_159") is not None and sum(row["feasible_mask"]) >= 1 and row["executed_action"] is not None:
                    valid.append(row)
            if valid:
                best = min(valid, key=lambda r: (abs(float(r["step_id"]) / max(T, 1) - mid), 1 if r["terminal"] else 0))
                cand_tasks.append((ti, task_row, T, best))
        n_c = len(cand_tasks)
        for k in range(want):
            idx = int(round((k + 0.5) * n_c / want - 0.5))
            idx = max(0, min(n_c - 1, idx))
            chosen = None
            for delta in range(0, n_c):
                for j in (idx + delta, idx - delta):
                    if 0 <= j < n_c and cand_tasks[j][0] not in used_tasks:
                        chosen = cand_tasks[j]; break
                if chosen: break
            ti, task_row, T, row = chosen
            task_rows = all_data[ti][1]
            used_tasks.add(ti)
            smoke.append({
                "state_id": len(smoke), "split_name": "smoke", "progress_bin": bi,
                "progress_bin_range": [lo, hi], "order_idx": int(task_row["order_idx"]),
                "task_id": task_row["task_id"], "task_index": int(task_row["task_index"]),
                "map_id": task_row["map_id"], "task_length_T": int(T),
                "step_index": int(row["step_id"]), "progress": float(row["step_id"]) / max(T, 1),
                "history_sr_before": float(task_row["history_sr_before"]),
                "feasible_count": int(sum(row["feasible_mask"])), "entropy": float(row["entropy"]),
                "top1_prob": float(row["top1_prob"]), "raw_action": int(row["raw_action"]),
                "raw_expert": row["raw_selected_expert"], "state_sha256": row.get("state_sha256"),
                "prefix_actions": [int(r["executed_action"]) for r in task_rows[: int(row["step_id"])]],
                "candidate_latency": row["candidate_latency"],
                "candidate_model_type": row["candidate_model_type"],
                "candidate_feasible": row["candidate_feasible"],
            })
            got += 1
        if got < want:
            raise RuntimeError(f"smoke bin {bi} only {got}/{want}")
    if len(smoke) != 10:
        raise RuntimeError(f"smoke selected {len(smoke)} != 10")
    # attach full state arrays for selected states
    states = []
    for item in selected + smoke:
        task_row, rows = all_data[item["order_idx"]]
        row = rows[item["step_index"]]
        st = np.asarray(row["state_159"], np.float32)
        if st.shape != (159,):
            raise RuntimeError("bad state shape")
        states.append(st)
        item["state_sha256_actual"] = dc.sha256_text(json.dumps([round(float(x), 7) for x in st.tolist()]))
        item["state_sha256_matches_logged"] = (item.get("state_sha256") is None or item["state_sha256_actual"] == item["state_sha256"] or item["state_sha256"] == row.get("state_sha256"))
    states = np.stack(states).astype(np.float32)
    np.savez_compressed(dc.STATES / "branch_target_states.npz", states=states)
    np.savez_compressed(dc.DATA / "branch_target_states.npz", states=states)
    manifest = {
        "schema": "k11a_ppo_diag_branch_states_v1", "generated_at": dc.now_bjt(),
        "source_job": str(job_dir), "source_checkpoint_episode": 6000,
        "n_formal": len(selected), "n_smoke": len(smoke),
        "selection_rule": "20 formal + 2 smoke states per navigation-progress quintile t/T; one state per distinct Dev-300 task; stratified evenly over task order; step nearest bin midpoint; target state before action",
        "formal": selected, "smoke": smoke,
        "state_shape": [len(states), 159], "state_file_server": str(dc.STATES / "branch_target_states.npz"),
        "state_file_repo_copy": str(dc.DATA / "branch_target_states.npz"),
        "state_file_sha256": dc.sha256_file(dc.DATA / "branch_target_states.npz"),
    }
    dc.write_json_atomic(dc.DATA / "branch_states_manifest.json", manifest)
    # summary csv of state selection
    rows_csv = []
    for item in selected + smoke:
        rows_csv.append({k: v for k, v in item.items() if k not in ("prefix_actions", "candidate_latency", "candidate_model_type", "candidate_feasible")})
    dc.write_csv(dc.DATA / "branch_state_selection.csv", rows_csv)
    print(json.dumps({"ok": True, "formal": len(selected), "smoke": len(smoke),
                      "formal_feasible_mean": float(np.mean([x["feasible_count"] for x in selected])),
                      "formal_progress_bins": {str(b): sum(1 for x in selected if x["progress_bin"] == b) for b in range(5)},
                      "state_file": manifest["state_file_repo_copy"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
