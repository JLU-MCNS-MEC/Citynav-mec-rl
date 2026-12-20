#!/usr/bin/env python3
"""K12-B C1 checkpoint selection (max Dev-300 mean K10-A reward) per algorithm."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12b_common as k12
from k11_metrics import read_journal, audit_journal, lcsr_curve, sha256_file
ROOT = k12.K12B_ROOT; DATA = ROOT / "data"


def job_dir(algo, ep):
    return ROOT / "dev300" / algo / f"ep{ep}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=k12.ALGOS, required=True)
    args = ap.parse_args()
    algo = args.algorithm
    tasks, _, msha = k12.load_tasks("dev300")
    entries = []; missing = []
    for ep in k12.EPS:
        d = job_dir(algo, ep); jp = d / "journal.jsonl"; cp = d / "complete.json"; dp = d / "DONE"
        if not (dp.exists() and cp.exists() and jp.exists()):
            missing.append(ep); continue
        comp = json.loads(cp.read_text())
        if not comp.get("audit_pass") or int(comp.get("n_rows", 0)) != 300:
            missing.append(ep); continue
        rows = read_journal(jp)
        ck_sha = rows[0].get("checkpoint_sha256") if rows else None
        ck_path = k12.checkpoint_path(algo, ep)
        if not ck_path.exists() or sha256_file(ck_path) != ck_sha:
            missing.append(ep); continue
        aud = audit_journal(rows, tasks, "dev300", expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            missing.append(ep); continue
        m = aud["metrics"]; diag = comp.get("diagnostics", {})
        taus, vals = lcsr_curve(rows, 0, 400, 1)
        entries.append({
            "episode": ep, "algorithm": algo, "variant": "K12-B",
            "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
            "dev300_n": len(rows), "dev300_audit_pass": aud["audit_pass"],
            "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
            "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
            "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
            "dev300_success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
            "dev300_lcsr_100": m["lcsr_100"], "dev300_lcsr_120": m["lcsr_120"],
            "dev300_lcsr_150": m["lcsr_150"], "dev300_lcsr_200": m["lcsr_200"],
            "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
            "same_expert_min_selection_rate": diag.get("same_expert", {}).get("min_selection_rate"),
            "same_expert_regret_mean_ms": diag.get("same_expert", {}).get("regret_mean_ms"),
            "same_expert_regret_p95_ms": diag.get("same_expert", {}).get("regret_p95_ms"),
            "state_latency_identity_max_error_ms": diag.get("state_latency", {}).get("identity_max_abs_error_ms"),
            "max_reward_error": aud["max_reward_error"], "max_history_before_error": aud["max_history_before_error"],
            "max_history_after_error": aud["max_history_after_error"],
        })
    if len(entries) != 9:
        print(json.dumps({"ready": False, "algorithm": algo, "missing_episodes": missing, "completed": len(entries)}))
        return 2
    best = sorted(entries, key=lambda e: (-float(e["dev300_avg_reward"]), -float(e["dev300_sr"]),
                                          float(e["dev300_success_avg_single_step_latency_ms"] or 1e18),
                                          int(e["episode"])))[0]
    ck_path = Path(best["checkpoint_path"])
    if sha256_file(ck_path) != best["checkpoint_sha256"]:
        raise SystemExit("selected checkpoint sha mismatch")
    res = {"variant": "K12-B", "algorithm": algo,
           "criterion": "C1 max full-precision Dev-300 mean K10-A reward",
           "tie_rule": "higher SR, lower successful avg single-step latency ms, lower episode",
           "selected_episode": int(best["episode"]), "selected_checkpoint": best["checkpoint_path"],
           "selected_checkpoint_sha256": best["checkpoint_sha256"],
           "selected_metrics": {k: best[k] for k in best if k.startswith("dev300_")},
           "all_candidates": entries, "ready": True, "generated_at": k12.now_bjt(),
           "dev300_manifest_sha256": msha}
    k12.atomic_json(DATA / f"selection_{algo}.json", res)
    print(json.dumps({"ready": True, "algorithm": algo, "selected_episode": int(best["episode"]),
                      "dev300_avg_reward": best["dev300_avg_reward"], "dev300_sr": best["dev300_sr"],
                      "dev300_lat_ms": best["dev300_success_avg_single_step_latency_ms"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
