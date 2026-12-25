#!/usr/bin/env python3
"""C1 checkpoint selection for K11-A PPO improvement A/B/C from Dev-300 results.

C1 rule (identical to original K10-A/K11-A formal C1):
  maximize full-precision Dev-300 mean original K10-A reward;
  tie: higher SR -> lower L_succ -> lower episode -> fixed algorithm order.
No SLE/SR/time-only criterion, no Val-Seen information, no auxiliary loss,
no Critic-only value used for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic


def load_candidates(dev_root: Path, episodes, variant, variant_name, ckpt_root: Path):
    rows = []
    for ep in episodes:
        cdir = dev_root / f"ep{ep}"
        meta_p = cdir / "complete.json"
        if not meta_p.exists():
            return None, f"missing {meta_p}"
        comp = json.loads(meta_p.read_text())
        met = comp["metrics"]
        if not comp.get("audit_pass"):
            return None, f"audit fail ep{ep}"
        ck_path = ckpt_root / f"stage_{ep}.pt"
        if not ck_path.exists():
            return None, f"missing checkpoint {ck_path}"
        sha = ic.sha256_file(ck_path)
        if sha != comp.get("checkpoint_sha256"):
            return None, f"checkpoint SHA mismatch ep{ep}"
        rows.append({
            "experiment": variant_name, "variant_key": variant, "algorithm": "ppo",
            "candidate_index": episodes.index(ep), "episode": ep,
            "checkpoint_path": str(ck_path), "checkpoint_sha256": sha,
            "n_tasks": met.get("n"), "n_success": met.get("n_success"),
            "n_failure": met.get("n_failure"), "n_zero_service": met.get("n_zero_service"),
            "dev300_avg_reward": met.get("avg_reward"),
            "dev300_sr": met.get("sr"),
            "dev300_n_success": met.get("n_success"),
            "dev300_n_failure": met.get("n_failure"),
            "dev300_success_avg_single_step_latency_ms": met.get("success_avg_single_step_latency_ms"),
            "dev300_success_avg_cumulative_latency_ms": met.get("success_avg_cumulative_latency_ms"),
            "dev300_swse_sle": met.get("swse"),
            "dev300_lcsr_120": met.get("lcsr_120"),
            "reward_success_contrib": met.get("reward_success_contrib"),
            "reward_failure_contrib": met.get("reward_failure_contrib"),
            "audit_pass": True,
            "extra_diag": comp.get("extra_diag", {}),
        })
    return rows, None


def select_c1(rows):
    # max avg_reward; tie higher SR; lower L_succ; lower episode; fixed order
    def key(r):
        lsucc = r["dev300_success_avg_single_step_latency_ms"]
        if lsucc is None:
            lsucc = float("inf")
        return (-float(r["dev300_avg_reward"]), -float(r["dev300_sr"]), float(lsucc), int(r["episode"]))
    best = sorted(rows, key=key)[0]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B", "C"], required=True)
    ap.add_argument("--dev-root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", default=str(ic.ROOT / "dev300"))
    ap.add_argument("--episodes", default="1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000")
    args = ap.parse_args()
    variant = args.variant
    vname = ic.VARIANT_MAP[variant]
    episodes = [int(x) for x in args.episodes.split(",") if x.strip()]
    dev_root = Path(args.dev_root); ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, err = load_candidates(dev_root, episodes, variant, vname, ckpt_root)
    if err:
        raise SystemExit(f"C1 cannot proceed for {vname}: {err}")
    best = select_c1(rows)
    all_csv = out_dir / f"{vname}_dev300_all_candidates.csv"
    sel_csv = out_dir / f"{vname}_dev300_selected_checkpoint.csv"
    ic.write_csv(all_csv, rows)
    sel_row = {
        "experiment": vname, "variant_key": variant, "algorithm_key": "ppo", "algorithm": "PPO",
        "selected_episode": best["episode"],
        "checkpoint_path": best["checkpoint_path"],
        "checkpoint_sha256": best["checkpoint_sha256"],
        "dev300_avg_reward": best["dev300_avg_reward"],
        "dev300_sr": best["dev300_sr"],
        "dev300_n_success": best["dev300_n_success"],
        "dev300_n_failure": best["dev300_n_failure"],
        "dev300_success_avg_single_step_latency_ms": best["dev300_success_avg_single_step_latency_ms"],
        "dev300_success_avg_cumulative_latency_ms": best["dev300_success_avg_cumulative_latency_ms"],
        "dev300_swse_sle": best["dev300_swse_sle"],
        "dev300_lcsr_120": best["dev300_lcsr_120"],
        "selection_criterion": "C1 max full-precision Dev-300 mean original K10-A reward; tie: higher SR -> lower L_succ -> lower episode -> fixed algorithm order; no SLE/SR/latency-only/Val-Seen/aux selection",
        "selected_at": ic.now_bjt(),
    }
    ic.write_csv(sel_csv, [sel_row])
    audit = {
        "schema": "k11a_ppo_abc_closed_loop_dev300_c1_audit_v1", "generated_at": ic.now_bjt(),
        "variant": vname, "variant_key": variant, "n_candidates": len(rows),
        "candidate_episodes": episodes, "selected": sel_row,
        "dev_root": str(dev_root), "ckpt_root": str(ckpt_root),
        "all_candidates": rows,
        "rule": sel_row["selection_criterion"],
    }
    ic.write_json_atomic(out_dir / f"{vname}_dev300_checkpoint_audit.json", audit)
    selected_json = out_dir / f"{vname}_selected_checkpoint.json"
    ic.write_json_atomic(selected_json, sel_row)
    print(f"C1_DONE {vname} selected_ep={best['episode']} dev_reward={best['dev300_avg_reward']:.10f} sr={best['dev300_sr']:.6f} L_succ={best['dev300_success_avg_single_step_latency_ms']}")


if __name__ == "__main__":
    main()
