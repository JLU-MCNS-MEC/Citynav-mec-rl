#!/usr/bin/env python3
"""Select C1 Dev-300 checkpoint (max mean K10-A reward) for one K11-A/B
variant+algorithm after all 9 candidate Dev-300 journals complete."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file

EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
VROOT = {"K11-A": "k11a_sr_replace", "K11-B": "k11b_sr_append"}


def job_dir(variant, algo, ep):
    return kc.K11_ROOT / VROOT[variant] / "dev300" / algo / f"ep{ep}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["K11-A", "K11-B"], required=True)
    ap.add_argument("--algorithm", choices=["dqn", "ddpg", "ppo"], required=True)
    args = ap.parse_args()
    variant, algo = args.variant, args.algorithm
    tasks, _, msha = kc.load_tasks("dev300")
    entries = []
    missing = []
    for ep in EPS:
        d = job_dir(variant, algo, ep)
        jp = d / "journal.jsonl"; cp = d / "complete.json"; dp = d / "DONE"
        if not (dp.exists() and cp.exists() and jp.exists()):
            missing.append(ep); continue
        comp = json.loads(cp.read_text())
        if not comp.get("audit_pass") or int(comp.get("n_rows", 0)) != 300:
            missing.append(ep); continue
        rows = read_journal(jp)
        ck_sha = rows[0].get("checkpoint_sha256") if rows else None
        aud = audit_journal(rows, tasks, "dev300", expect_checkpoint_episode=ep, expect_checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            missing.append(ep); continue
        m = aud["metrics"]
        taus, vals = lcsr_curve(rows, 0, 400, 1)
        entries.append({
            "episode": ep, "algorithm": algo, "variant": variant,
            "checkpoint_path": str(Path("/data/citynav_mec/runs/p9_k/k11") / variant / f"D_{algo}" / f"stage_{ep}.pt"),
            "checkpoint_sha256": ck_sha,
            "dev300_n": len(rows), "dev300_audit_pass": aud["audit_pass"],
            "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
            "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
            "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
            "dev300_success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
            "dev300_lcsr_100": m["lcsr_100"], "dev300_lcsr_120": m["lcsr_120"],
            "dev300_lcsr_150": m["lcsr_150"], "dev300_lcsr_200": m["lcsr_200"],
            "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
            "max_reward_error": aud["max_reward_error"],
            "max_history_before_error": aud["max_history_before_error"],
            "max_history_after_error": aud["max_history_after_error"],
        })
    if len(entries) != 9:
        print(json.dumps({"ready": False, "variant": variant, "algorithm": algo,
                          "missing_episodes": missing, "completed": len(entries)}))
        return 2
    # C1: max full-precision Dev-300 mean K10-A reward; deterministic tie rules.
    best = sorted(entries, key=lambda e: (-float(e["dev300_avg_reward"]), -float(e["dev300_sr"]),
                                          float(e["dev300_success_avg_single_step_latency_ms"]),
                                          int(e["episode"])))[0]
    # verify checkpoint sha
    ck_path = Path(best["checkpoint_path"])
    sha_actual = sha256_file(ck_path) if ck_path.exists() else None
    if sha_actual != best["checkpoint_sha256"]:
        raise SystemExit(f"selected checkpoint sha mismatch/not found: {ck_path} {sha_actual} vs {best['checkpoint_sha256']}")
    out_dir = kc.K11_ROOT / VROOT[variant] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "variant": variant, "algorithm": algo, "criterion": "C1 max full-precision Dev-300 mean K10-A reward",
        "tie_rule": "higher SR, lower successful avg single-step latency ms, lower episode",
        "selected_episode": int(best["episode"]), "selected_checkpoint": best["checkpoint_path"],
        "selected_checkpoint_sha256": best["checkpoint_sha256"],
        "selected_metrics": {k: best[k] for k in best if k.startswith("dev300_")},
        "all_candidates": entries, "ready": True, "generated_at": kc.now_bjt(),
        "dev300_manifest_sha256": msha,
    }
    out_p = out_dir / f"selection_{algo}.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"ready": True, "variant": variant, "algorithm": algo,
                      "selected_episode": int(best["episode"]),
                      "dev300_avg_reward": best["dev300_avg_reward"],
                      "dev300_sr": best["dev300_sr"],
                      "dev300_lat_ms": best["dev300_success_avg_single_step_latency_ms"],
                      "selection_file": str(out_p)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
