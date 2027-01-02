#!/usr/bin/env python3
"""Lightweight ops heartbeat for offline diagnostic (no training scheduling, no historical modification)."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc

def status():
    files = {"D0_audit": dc.AUDIT / "audit_summary.json", "D1_D2": dc.DIAG / "d2_same_expert_regret.json",
             "D3": dc.DIAG / "d3_critic_q_ranking.json", "D4": dc.DIAG / "d4_cross_expert_actions.json",
             "D5": dc.DIAG / "d5_counterfactual.json", "D6": dc.DIAG / "d6_ddpg_d_collapse.json",
             "final_report": dc.ROOT / "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md",
             "acceptance": dc.FINAL / "acceptance_checklist.json"}
    done = {k: p.exists() for k, p in files.items()}
    workers = {}
    for sh in range(3):
        p = dc.CACHE / "replay_experts" / f"worker_{sh}_status.json"
        if p.exists(): workers[str(sh)] = dc.read_json(p, {})
    d3p = dc.read_json(dc.OPS / "diag3_progress.json", {}) or {}
    return {"time": dc.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "stage": "diagnostic_offline", "done": done,
            "d3_progress": d3p, "replay_workers": workers}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=10); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs()
    while True:
        if (dc.OPS / "STOP_ALL").exists(): break
        try:
            st = status(); dc.write_json_atomic(dc.OPS / "heartbeat.json", st)
            dc.write_json_atomic(dc.OPS / "ops_state.json", st)
        except Exception as e:
            dc.log_line(dc.SERVER_LOG / "ops.log", f"ops error {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0

if __name__ == "__main__":
    sys.exit(main())
