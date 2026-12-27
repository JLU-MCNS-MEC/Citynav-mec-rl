#!/usr/bin/env python3
"""Dev-300 C1 checkpoint selection for PPO-E / PPO-LR5-Decay / PPO-LR5-Fixed.

C1: maximize full-precision Dev-300 mean original K10-A reward; ties: higher SR
-> lower L_success -> lower episode -> fixed task order. No SLE/SR-only/aux
loss/Val-Seen feedback."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc


def load_candidates(dev_root, task_def, episodes, ckpt_root):
    rows = []; errs = []
    for idx, ep in enumerate(episodes):
        cdir = dev_root / f"ep{ep}"
        comp_p = cdir / "complete.json"
        if not comp_p.exists():
            errs.append(f"missing complete.json ep{ep}"); continue
        comp = pc.read_json(comp_p, {}) or {}
        if not comp.get("audit_pass"):
            errs.append(f"audit fail ep{ep}"); continue
        jp = cdir / "journal.jsonl"
        jrows = pc.read_history(jp)
        if len(jrows) != 300:
            errs.append(f"journal rows {len(jrows)} != 300 ep{ep}"); continue
        # independent recompute from raw journal
        met = pc.compute_metrics(jrows)
        stored = comp.get("metrics", {})
        diff = abs(float(met["avg_reward"]) - float(stored.get("avg_reward", -999)))
        if diff > 1e-9:
            errs.append(f"complete.json avg_reward mismatch ep{ep}: diff={diff}")
        ck_path = ckpt_root / f"stage_{ep}.pt"
        if not ck_path.exists():
            errs.append(f"missing checkpoint ep{ep}"); continue
        sha = pc.sha256_file(ck_path)
        if sha != comp.get("checkpoint_sha256"):
            errs.append(f"checkpoint SHA mismatch ep{ep}"); continue
        # verify checkpoint metadata
        _, ckerrs = pc.validate_ppo_checkpoint(ck_path, task_def, ep)
        if ckerrs:
            errs.append(f"checkpoint validation ep{ep}: {ckerrs}"); continue
        rows.append({
            "experiment": task_def["task_name"], "task_key": task_def["id"], "algorithm": "ppo",
            "candidate_index": idx, "episode": ep,
            "checkpoint_path": str(ck_path), "checkpoint_sha256": sha,
            "n_tasks": met.get("n"), "n_success": met.get("n_success"), "n_failure": met.get("n_failure"),
            "n_zero_service": met.get("n_zero_service"),
            "dev300_avg_reward": met.get("avg_reward"),
            "dev300_sr": met.get("sr"),
            "dev300_n_success": met.get("n_success"), "dev300_n_failure": met.get("n_failure"),
            "dev300_success_avg_single_step_latency_ms": met.get("success_avg_single_step_latency_ms"),
            "dev300_success_avg_cumulative_latency_ms": met.get("success_avg_cumulative_latency_ms"),
            "dev300_sle": met.get("swse"), "dev300_swse_sle": met.get("swse"),
            "dev300_sle_two_formula_diff": met.get("swse_formula_max_abs_diff"),
            "dev300_lcsr_120": met.get("lcsr_120"),
            "reward_success_contrib": met.get("reward_success_contrib"),
            "reward_failure_contrib": met.get("reward_failure_contrib"),
            "audit_pass": True, "journal_path": str(jp),
            "extra_diag": comp.get("extra_diag", {}),
        })
    return rows, errs


def select_c1(rows, order_idx):
    def key(r):
        lsucc = r["dev300_success_avg_single_step_latency_ms"]
        if lsucc is None: lsucc = float("inf")
        return (-float(r["dev300_avg_reward"]), -float(r["dev300_sr"]), float(lsucc), int(r["episode"]), int(order_idx))
    return sorted(rows, key=key)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=pc.TASK_ID_ORDER, required=True)
    ap.add_argument("--dev-root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", default=str(pc.DEV300))
    ap.add_argument("--episodes", default=",".join(str(x) for x in pc.CAND_EPISODES))
    args = ap.parse_args()
    task = pc.task_by_id(args.task)
    episodes = [int(x) for x in args.episodes.split(",") if x.strip()]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, errs = load_candidates(Path(args.dev_root), task, episodes, Path(args.ckpt_root))
    if errs or len(rows) != len(episodes):
        raise SystemExit(f"C1 cannot proceed for {task['task_name']}: errors={errs[:10]} rows={len(rows)}/{len(episodes)}")
    # rank all candidates
    ranked = sorted(rows, key=lambda r: (-float(r["dev300_avg_reward"]), -float(r["dev300_sr"]),
                                          float(r["dev300_success_avg_single_step_latency_ms"] if r["dev300_success_avg_single_step_latency_ms"] is not None else "inf"),
                                          int(r["episode"])))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    best = select_c1(rows, pc.TASK_ID_ORDER.index(args.task))
    for r in rows:
        r["selected"] = (int(r["episode"]) == int(best["episode"]))
    pc.write_csv(out_dir / f"{args.task}_dev300_all_candidates.csv", rows)
    sel_row = {
        "task_key": args.task, "experiment": task["task_name"], "algorithm_key": "ppo", "algorithm": "PPO",
        "selected_episode": best["episode"], "selected_rank": best["rank"],
        "checkpoint_path": best["checkpoint_path"], "checkpoint_sha256": best["checkpoint_sha256"],
        "dev300_avg_reward": best["dev300_avg_reward"], "dev300_sr": best["dev300_sr"],
        "dev300_n_success": best["dev300_n_success"], "dev300_n_failure": best["dev300_n_failure"],
        "dev300_success_avg_single_step_latency_ms": best["dev300_success_avg_single_step_latency_ms"],
        "dev300_success_avg_cumulative_latency_ms": best["dev300_success_avg_cumulative_latency_ms"],
        "dev300_sle": best["dev300_sle"], "dev300_lcsr_120": best["dev300_lcsr_120"],
        "selection_criterion": "C1 max full-precision Dev-300 mean original K10-A reward; tie: higher SR -> lower L_success -> lower episode -> fixed task order; no SLE/SR-only/aux/Val-Seen",
        "dominance_mask": bool(task["dominance_mask"]), "lr_mode": task["lr_mode"],
        "selected_at": pc.now_bjt(),
    }
    # copy selected checkpoint to independent selected_checkpoints server dir
    dst = pc.SERVER_ROOT / "selected_checkpoints" / args.task / f"{task['task_name']}-C1.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["checkpoint_path"], dst)
    sha_copy = pc.sha256_file(dst)
    sel_row.update({"selected_server_copy_path": str(dst), "selected_server_copy_sha256": sha_copy,
                    "selected_copy_sha_matches": sha_copy == best["checkpoint_sha256"]})
    pc.write_csv(out_dir / f"{args.task}_dev300_selected_checkpoint.csv", [sel_row])
    pc.write_json_atomic(out_dir / f"{args.task}_selected_checkpoint.json", sel_row)
    audit = {"schema": "k11a_ppo_e_lr5_dev300_c1_audit_v1", "generated_at": pc.now_bjt(),
             "task_key": args.task, "task_name": task["task_name"], "n_candidates": len(rows),
             "candidate_episodes": episodes, "selected": sel_row, "all_candidates": rows,
             "dev_root": args.dev_root, "ckpt_root": args.ckpt_root, "rule": sel_row["selection_criterion"]}
    pc.write_json_atomic(out_dir / f"{args.task}_dev300_c1_audit.json", audit)
    L = [f"# {task['task_name']} — Dev-300 C1 Selection Report", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Candidates: {len(rows)} ({episodes}); each 300 Dev-300 tasks, continuous original order; PPO-E mask active={'yes' if task['dominance_mask'] else 'no (original PPO feasible mask)'}",
         f"- C1 rule: {sel_row['selection_criterion']}",
         f"- **Selected checkpoint: Episode {best['episode']}** (rank {best['rank']}); Dev-300 AvgReward **{best['dev300_avg_reward']:.10f}**, SR **{100*best['dev300_sr']:.2f}%**, L_success {best['dev300_success_avg_single_step_latency_ms']}, C_success {best['dev300_success_avg_cumulative_latency_ms']} ms, SLE {best['dev300_sle']} (auxiliary listing only, not used for selection)",
         f"- Checkpoint path: `{best['checkpoint_path']}`; SHA256 `{best['checkpoint_sha256']}`; selected copy `{dst}` (sha_match={sel_row['selected_copy_sha_matches']})", "",
         "| Rank | Episode | Dev-300 AvgReward | SR% | L_success ms | C_success ms | SLE(aux) | Selected |", "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in ranked:
        L.append(f"| {r['rank']} | {r['episode']} | {r['dev300_avg_reward']:.10f} | {100*r['dev300_sr']:.2f} | "
                 f"{r['dev300_success_avg_single_step_latency_ms']} | {r['dev300_success_avg_cumulative_latency_ms']} | "
                 f"{r['dev300_sle']} | **{r['selected']}** |")
    pc.write_text_atomic(out_dir / f"DEV300_C1_SELECTION_REPORT_{args.task}.md", "\n".join(L) + "\n")
    pc.write_text_atomic(pc.REPORTS / f"DEV300_C1_SELECTION_REPORT_{args.task}.md", "\n".join(L) + "\n")
    print(f"C1_DONE {task['task_name']} selected_ep={best['episode']} dev_reward={best['dev300_avg_reward']:.10f} sr={best['dev300_sr']} L_succ={best['dev300_success_avg_single_step_latency_ms']}")


if __name__ == "__main__":
    main()
