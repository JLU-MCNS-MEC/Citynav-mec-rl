#!/usr/bin/env python3
"""Dev-300 C1 selection for K11-A-Baseline-Final (44 candidates -> 4 selected).

C1 rule (identical to original K11-A/K10-A formal C1):
  maximize unrounded J_C1 = (1/300) * sum_i G_i on the fixed Dev-300 task list;
  tie -> higher SR -> lower successful mean single-step latency -> lower
  checkpoint episode -> fixed historical algorithm order.
SLE is auxiliary only and never used for selection. Val-Seen is not read here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl
import bl_metrics as bm

CFG = bl.CONFIG
ALGO_ORDER = ["ddqn", "ddpg", "td3", "sac"]
# Historical display order from original closed-loop config; used only as final exact-tie fallback.
HIST_FIXED_ORDER = ["DQN", "DDQN", "Dueling DQN", "PPO", "SAC", "TD3", "DDPG"]


def load_dev_tasks():
    ep = CFG["eval_protocol"]["dev300"]
    p = Path(ep["manifest"])
    raw = json.loads(p.read_text(encoding="utf-8"))
    tasks = list(raw["tasks"])
    sha = bl.sha256_file(p)
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if sha != ep["manifest_sha256"] or ids_sha != ep["task_ids_sha256"]:
        raise SystemExit("Dev-300 manifest/task_ids SHA mismatch vs config")
    if len(tasks) != int(ep["n_tasks"]):
        raise SystemExit(f"Dev-300 n_tasks mismatch {len(tasks)}")
    return tasks, sha, ids_sha


def candidate_checkpoint(algo, ep):
    t = bl.TASK_BY_ALGO[algo]
    if ep <= 5000:
        return Path(t["historical_run_dir"]) / f"stage_{ep}.pt"
    return Path(t["run_dir"]) / f"stage_{ep}.pt"


def select_best(rows):
    def key(r):
        L = r.get("dev300_success_avg_single_step_latency_ms")
        L = float("inf") if L is None else float(L)
        return (-float(r["dev300_avg_reward"]), -float(r["dev300_sr"]), L, int(r["episode"]))
    # verify exact avg reward ties for documentation
    ordered = sorted(rows, key=key)
    best = ordered[0]
    max_reward = max(float(r["dev300_avg_reward"]) for r in rows)
    ties_reward = [r for r in rows if abs(float(r["dev300_avg_reward"]) - max_reward) <= 0.0]
    return best, ordered, ties_reward


def main():
    bl.ensure_dirs()
    tasks, dev_msha, dev_ids_sha = load_dev_tasks()
    n_tasks_expected = len(tasks)
    all_rows = []
    selected_rows = []
    selected_manifest = []
    candidate_summaries = []
    tie_notes = []
    for algo in ALGO_ORDER:
        lab = bl.LABEL[algo]
        t = bl.TASK_BY_ALGO[algo]
        rows_a = []
        for ci, ep in enumerate(bl.CANDIDATE_EPISODES):
            out = bl.DEV300_ROOT / algo / f"ep{ep}"
            comp_p = out / "complete.json"
            jp = out / "journal.jsonl"
            if not comp_p.exists() or not jp.exists() or not (out / "DONE").exists():
                raise SystemExit(f"missing complete Dev-300 result for {algo} ep{ep}: {out}")
            comp = json.loads(comp_p.read_text())
            if not comp.get("audit_pass"):
                raise SystemExit(f"complete.json audit_pass false for {algo} ep{ep}")
            ck_path = candidate_checkpoint(algo, ep)
            if not ck_path.exists():
                raise SystemExit(f"candidate checkpoint missing: {ck_path}")
            ck_sha = bl.sha256_file(ck_path)
            comp_ck = Path(comp.get("checkpoint_path", ""))
            if comp_ck.resolve() != ck_path.resolve() if comp.get("checkpoint_path") else False:
                raise SystemExit(f"complete checkpoint path mismatch for {algo} ep{ep}: {comp_ck} vs {ck_path}")
            if ck_sha != comp.get("checkpoint_sha256"):
                raise SystemExit(f"checkpoint SHA mismatch vs complete for {algo} ep{ep}")
            raw_rows = bl.read_history(jp)
            if len(raw_rows) != n_tasks_expected:
                raise SystemExit(f"{algo} ep{ep}: journal rows {len(raw_rows)} != {n_tasks_expected}")
            aud = bm.audit_rows(raw_rows, tasks, "dev300", checkpoint_episode=ep,
                                checkpoint_sha256=ck_sha, algorithm=algo,
                                require_deterministic=True)
            if not aud["audit_pass"]:
                raise SystemExit(f"independent raw-row audit failed {algo} ep{ep}: {aud['errors'][:5]}")
            m = aud["metrics"]
            cm = comp.get("metrics") or {}
            # Cross-check formal complete.json metrics vs independent recompute.
            max_metric_diff = 0.0
            for k_src, k_new in (("avg_reward", "avg_reward"), ("sr", "sr"),
                                 ("success_avg_single_step_latency_ms", "L_success_ms"),
                                 ("success_avg_cumulative_latency_ms", "C_success_ms"),
                                 ("swse", "sle_primary")):
                a = cm.get(k_src); b = m.get(k_new)
                if a is None or b is None:
                    if a != b:
                        max_metric_diff = max(max_metric_diff, 1.0)
                else:
                    max_metric_diff = max(max_metric_diff, abs(float(a) - float(b)))
            reward_formula_err = max(float(aud["metrics"].get("reward_formula_max_abs_error", 0.0)),
                                     float(comp.get("max_actual_formula_error", 0.0) or 0.0))
            row = {
                "experiment": "K11-A-Baseline-Final",
                "base_experiment": "K11-A-NetDepth-FixedLR",
                "algorithm_key": algo, "algorithm": lab,
                "candidate_index": ci, "episode": int(ep),
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                "checkpoint_source": "new_baseline_final_resume" if ep > 5000 else "historical_netdepth_fixedlr_read_only",
                "n_tasks": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"],
                "n_zero_service": m["n_zero_service"],
                "dev300_avg_reward": m["avg_reward"],
                "dev300_avg_reward_unrounded": m["avg_reward"],
                "dev300_sr": m["sr"], "dev300_sr_pct": m["sr_pct"],
                "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
                "dev300_success_avg_single_step_latency_ms": m["L_success_ms"],
                "dev300_success_avg_cumulative_latency_ms": m["C_success_ms"],
                "dev300_sle": m["sle_primary"], "dev300_sle_per_task": m["sle_per_task"],
                "dev300_sle_formula_abs_diff": m["sle_formula_abs_diff"],
                "dev300_sle_auxiliary_only": True,
                "reward_success_contribution": m["reward_success_contribution"],
                "reward_failure_contribution": m["reward_failure_contribution"],
                "reward_formula_max_abs_error": reward_formula_err,
                "reward_consistency_check": bool(aud["metrics"]["reward_formula_max_abs_error"] <= 1e-7),
                "recompute_vs_complete_metrics_max_abs_diff": max_metric_diff,
                "audit_pass": bool(aud["audit_pass"] and max_metric_diff <= 1e-7),
                "execution_time_sec": comp.get("elapsed_sec"),
                "source_complete_path": str(comp_p),
                "source_journal_path": str(jp),
                "source_journal_sha256": bl.sha256_file(jp),
                "selection_criterion": CFG["eval_protocol"]["c1_rule"]["objective"],
                "selected_by_C1": False, "selected_flag": False,
                "selected_checkpoint_path": "", "selected_checkpoint_sha256": "",
            }
            rows_a.append(row)
        best, ordered, ties = select_best(rows_a)
        selected_path = best["checkpoint_path"]; selected_sha = best["checkpoint_sha256"]
        for r in rows_a:
            is_sel = (int(r["episode"]) == int(best["episode"]))
            r["selected_by_C1"] = bool(is_sel)
            r["selected_flag"] = bool(is_sel)
            r["selected_checkpoint_path"] = selected_path
            r["selected_checkpoint_sha256"] = selected_sha
            r["c1_rank_within_algorithm"] = ordered.index(r) + 1
        all_rows.extend(rows_a)
        model_name = f"{lab}-NetDepth-FixedLR-C1"
        # Save selected checkpoint as an independent canonical copy in the new server root
        # (historical source files remain untouched; SHA verified equal).
        sel_copy_dir = bl.SERVER_ROOT / "selected_checkpoints" / algo
        sel_copy_dir.mkdir(parents=True, exist_ok=True)
        sel_copy_path = sel_copy_dir / f"{model_name}.pt"
        tmp_copy = sel_copy_path.with_name(sel_copy_path.name + ".tmp.copy")
        shutil.copy2(selected_path, tmp_copy)
        import os as _os
        _os.replace(tmp_copy, sel_copy_path)
        sel_copy_sha = bl.sha256_file(sel_copy_path)
        if sel_copy_sha != selected_sha:
            raise SystemExit(f"selected checkpoint copy SHA mismatch for {algo}: {sel_copy_sha} != {selected_sha}")
        sel_row = {
            "experiment": "K11-A-Baseline-Final",
            "algorithm_key": algo, "algorithm": lab, "model_name": model_name,
            "selected_episode": int(best["episode"]), "episode": int(best["episode"]),
            "checkpoint_path": selected_path, "checkpoint_sha256": selected_sha,
            "selected_server_copy_path": str(sel_copy_path),
            "selected_server_copy_sha256": sel_copy_sha,
            "selected_copy_sha_matches": True,
            "dev300_avg_reward": best["dev300_avg_reward"],
            "dev300_sr": best["dev300_sr"], "dev300_sr_pct": best["dev300_sr_pct"],
            "dev300_n_success": best["n_success"], "dev300_n_failure": best["n_failure"],
            "dev300_success_avg_single_step_latency_ms": best["dev300_success_avg_single_step_latency_ms"],
            "dev300_success_avg_cumulative_latency_ms": best["dev300_success_avg_cumulative_latency_ms"],
            "dev300_sle": best["dev300_sle"], "dev300_sle_auxiliary_only": True,
            "selected_by_C1": True, "selected_flag": True,
            "selection_criterion": ("C1 maximize unrounded Dev-300 mean G_i; tie: higher SR -> lower successful "
                                    "mean single-step latency -> earlier episode -> fixed historical algorithm order; "
                                    "SLE auxiliary only, never used for selection"),
            "selected_at": bl.now_bjt(),
        }
        selected_rows.append(sel_row)
        selected_manifest.append(dict(sel_row))
        tie_notes.append({"algorithm": algo, "label": lab, "exact_avg_reward_tie_count": len(ties),
                          "top_reward": max(float(r["dev300_avg_reward"]) for r in rows_a),
                          "selected_episode": int(best["episode"]),
                          "selected_dev300_avg_reward": best["dev300_avg_reward"]})
        candidate_summaries.append({"algorithm": algo, "label": lab, "n_candidates": len(rows_a),
                                    "all_audit_pass": all(r["audit_pass"] for r in rows_a),
                                    "selected_episode": int(best["episode"]),
                                    "selected_avg_reward": best["dev300_avg_reward"]})

    if len(all_rows) != 44:
        raise SystemExit(f"expected 44 candidates, got {len(all_rows)}")
    if not all(r["audit_pass"] for r in all_rows):
        raise SystemExit("some candidates failed audit")
    fields = ["experiment", "base_experiment", "algorithm_key", "algorithm", "candidate_index", "episode",
              "checkpoint_path", "checkpoint_sha256", "checkpoint_source", "n_tasks", "n_success",
              "n_failure", "n_zero_service", "dev300_avg_reward", "dev300_avg_reward_unrounded",
              "dev300_sr", "dev300_sr_pct", "dev300_n_success", "dev300_n_failure",
              "dev300_success_avg_single_step_latency_ms", "dev300_success_avg_cumulative_latency_ms",
              "dev300_sle", "dev300_sle_per_task", "dev300_sle_formula_abs_diff",
              "dev300_sle_auxiliary_only", "reward_success_contribution", "reward_failure_contribution",
              "reward_formula_max_abs_error", "reward_consistency_check",
              "recompute_vs_complete_metrics_max_abs_diff", "audit_pass", "execution_time_sec",
              "source_complete_path", "source_journal_path", "source_journal_sha256",
              "selection_criterion", "c1_rank_within_algorithm", "selected_by_C1", "selected_flag",
              "selected_checkpoint_path", "selected_checkpoint_sha256"]
    bl.write_csv(bl.ROOT / "dev300_c1_all_candidates.csv", all_rows, fieldnames=fields)
    bl.write_csv(bl.DEV300 / "dev300_c1_all_candidates.csv", all_rows, fieldnames=fields)
    sfields = ["experiment", "algorithm_key", "algorithm", "model_name", "selected_episode", "episode",
               "checkpoint_path", "checkpoint_sha256", "selected_server_copy_path", "selected_server_copy_sha256",
               "selected_copy_sha_matches", "dev300_avg_reward", "dev300_sr", "dev300_sr_pct",
               "dev300_n_success", "dev300_n_failure", "dev300_success_avg_single_step_latency_ms",
               "dev300_success_avg_cumulative_latency_ms", "dev300_sle", "dev300_sle_auxiliary_only",
               "selected_by_C1", "selected_flag", "selection_criterion", "selected_at"]
    bl.write_csv(bl.ROOT / "dev300_c1_selected_checkpoints.csv", selected_rows, fieldnames=sfields)
    bl.write_csv(bl.DEV300 / "dev300_c1_selected_checkpoints.csv", selected_rows, fieldnames=sfields)
    manifest = {
        "schema": "k11a_baseline_final_c1_manifest_v1",
        "experiment": "K11-A-Baseline-Final",
        "generated_at": bl.now_bjt(),
        "dev300_manifest": CFG["eval_protocol"]["dev300"]["manifest"],
        "dev300_manifest_sha256": dev_msha,
        "dev300_task_ids_sha256": dev_ids_sha,
        "dev300_n_tasks": n_tasks_expected,
        "candidate_episodes": bl.CANDIDATE_EPISODES,
        "n_candidates_total": len(all_rows),
        "n_tasks_total": len(all_rows) * n_tasks_expected,
        "n_selected": len(selected_manifest),
        "rule": ("J_C1(a,k)=(1/300)*sum_i G_i(a,k), G_i=0.1*S_i+0.9*(1-L_i/400); select argmax unrounded; "
                 "ties: higher SR -> lower successful mean single-step latency -> earlier episode -> fixed historical "
                 "algorithm order; SLE auxiliary only; no Val-Seen information used"),
        "candidate_episodes_by_algorithm": {a: bl.CANDIDATE_EPISODES for a in ALGO_ORDER},
        "all_candidates": all_rows,
        "selected": selected_manifest,
        "tie_checks": tie_notes,
        "all_candidates_audit_pass": all(r["audit_pass"] for r in all_rows),
        "all_reward_consistency_check": all(r["reward_consistency_check"] for r in all_rows),
        "historical_two_layer_dev300_results_used": False,
        "val_seen_used_for_selection": False,
        "sle_used_for_selection": False,
    }
    bl.write_json_atomic(bl.ROOT / "checkpoint_selection_manifest.json", manifest)
    bl.write_json_atomic(bl.DEV300 / "checkpoint_selection_manifest.json", manifest)
    bl.write_json_atomic(bl.DEV300 / "c1_selection.json", manifest)

    L = ["# K11-A-Baseline-Final Dev-300 C1 Selection Report", "",
         f"- Generated (Beijing): {bl.now_bjt()}",
         "- Scope: 4 algorithms x 11 candidate episodes = 44 candidates x 300 fixed Dev-300 tasks = **13200 tasks**.",
         "- Checkpoints: Episodes 1000–5000 from historical K11-A-NetDepth-FixedLR stage checkpoints (read-only, metadata/SHA verified); Episodes 5500 and 6000 from new strict-resume Baseline-Final stage checkpoints.",
         "- Evaluation protocol: deterministic closed-loop, exact original K11-A state (159-d), frozen stage14r experts/predictors, original K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)`; continuous 300-task run per checkpoint; no sharding, no online learning, no predictor/replay updates.",
         "- Deterministic modes: DDQN epsilon off; DDPG/TD3 exploration noise off; SAC original K11-A deterministic evaluate path (`updates_p9.act_p9 -> train17c.act_policy(explore=False)`).",
         "- No historical two-layer Dev-300 results were reused; all 44 candidates were newly evaluated. No Val-Seen data used for selection. SLE is auxiliary only and not a selection criterion.",
         "",
         "## C1 selection rule",
         "`J_C1(a,k) = (1/300) * sum_{i=1}^{300} G_i(a,k)`, select `argmax_k J_C1` using unrounded full precision.",
         "Tie-break order: 1) higher SR; 2) lower successful mean single-step latency (ms); 3) lower checkpoint episode; 4) fixed historical algorithm order.",
         "",
         "## Selected checkpoints (4)",
         "| Algorithm | Model | Episode | J_C1 AvgReward | SR | Success L (ms) | Success C (ms) | SLE (aux) | Checkpoint SHA256 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for s in selected_rows:
        L.append(f"| {s['algorithm']} | {s['model_name']} | {s['selected_episode']} | {s['dev300_avg_reward']:.10f} | "
                 f"{s['dev300_sr_pct']:.2f}% | {s['dev300_success_avg_single_step_latency_ms']:.4f} | "
                 f"{s['dev300_success_avg_cumulative_latency_ms']:.4f} | {s['dev300_sle']:.6f} | `{s['checkpoint_sha256']}` |")
    L += ["", "## Audit summary",
          f"- All 44 candidates raw-row audit pass: **{all(r['audit_pass'] for r in all_rows)}**",
          f"- All candidates formal complete.json vs independent recompute max abs metric diff <= 1e-7: **{all(r['recompute_vs_complete_metrics_max_abs_diff'] <= 1e-7 for r in all_rows)}**",
          f"- Max reward formula abs error across all candidates: {max(r['reward_formula_max_abs_error'] for r in all_rows):.3e}",
          f"- All 44 candidates n_tasks=300, success+failure=300, unique/no missing task IDs: **{all(r['n_tasks']==300 and r['n_success']+r['n_failure']==300 for r in all_rows)}**",
          "",
          "## All candidate results (J_C1 = Dev-300 AvgReward)",
          "| Algorithm | Episode | J_C1 AvgReward | SR | Succ L (ms) | Succ C (ms) | SLE (aux) | Selected |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in all_rows:
        L.append(f"| {r['algorithm']} | {r['episode']} | {r['dev300_avg_reward']:.8f} | {r['dev300_sr_pct']:.2f}% | "
                 f"{r['dev300_success_avg_single_step_latency_ms']:.4f} | {r['dev300_success_avg_cumulative_latency_ms']:.4f} | "
                 f"{r['dev300_sle']:.6f} | {'YES' if r['selected_flag'] else 'no'} |")
    L += ["", "## Files", "- `dev300_c1_all_candidates.csv`", "- `dev300_c1_selected_checkpoints.csv`",
          "- `checkpoint_selection_manifest.json`", "- `dev300/checkpoint_selection_manifest.json`",
          f"- Dev-300 manifest SHA256: `{dev_msha}`", f"- Dev-300 task_ids SHA256: `{dev_ids_sha}`", ""]
    bl.write_text_atomic(bl.ROOT / "DEV300_C1_SELECTION_REPORT.md", "\n".join(L))
    bl.write_text_atomic(bl.DEV300 / "DEV300_C1_SELECTION_REPORT.md", "\n".join(L))
    print(json.dumps({"n_candidates": len(all_rows), "n_tasks_total": len(all_rows) * n_tasks_expected,
                      "selected": {s["algorithm"]: {"episode": s["selected_episode"],
                                                    "dev300_avg_reward": s["dev300_avg_reward"],
                                                    "checkpoint": s["checkpoint_path"]} for s in selected_rows}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
