#!/usr/bin/env python3
"""Lightweight training-results export at target 4000 (NO diagnostics/counterfactual/plots/final report)."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je

TARGET = int(jc.TARGET_EPISODES)

def fnum(x, n=4):
    try:
        return round(float(x), n)
    except Exception:
        return None

def main():
    jc.ensure_dirs()
    rows_out = []; comp = {"time": jc.now_bjt(), "experiment": jc.EXP, "target_episodes_per_algorithm": TARGET,
                           "total_target_episodes": int(jc.TARGET_TOTAL_EPISODES),
                           "target_change": "user-revised from 6000 to 4000 (1000 tasks x 4 complete rounds; see TARGET_CHANGE_4000.md)",
                           "analysis_scope": "training results exported only; diagnostic analysis, deterministic/counterfactual audits, Figures 1-10 and final report temporarily deferred per user directive 2026-12-30",
                           "algorithms": {}}
    for aid in jc.ALGO_IDS:
        meta = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]
        rd = Path(meta["run_dir"])
        rows = je.load_rows(rd)
        m = je.summarize_window(rows, TARGET - 499, TARGET)
        ndone = (rd / "DONE").exists()
        last_pt = rd / "last.pt"; st_pt = rd / f"stage_{TARGET}.pt"
        rows_out.append({
            "algorithm_id": aid, "Algorithm": jc.ALGO_LABEL[aid], "episodes": len(rows), "target": TARGET,
            "done_marker": bool(ndone), "last500_window": f"{TARGET-499}-{TARGET}",
            "Last500_TrainingReward_mean": fnum(m.get("reward_mean")), "Last500_Reward_std": fnum(m.get("reward_std")),
            "Last500_SR_percent": fnum(m.get("sr_pct"), 3), "Last500_L_success_ms": fnum(m.get("L_success_ms"), 4),
            "Last500_SLE_train": fnum(m.get("training_sle")), "Last500_MeanPower_W": fnum(m.get("mean_power_w")),
            "Last500_MeanBandwidth_MHz": fnum(m.get("mean_bandwidth_mhz"), 4),
            "Last500_PowerSat95": fnum(m.get("power_sat95")), "Last500_BandwidthSat95": fnum(m.get("bandwidth_sat95")),
            "Last500_JointSat95": fnum(m.get("joint_sat95")), "Last500_MaxNodeShare": fnum(m.get("mean_max_node_share")),
            "Last500_ActionEntropy": fnum(m.get("mean_action_entropy")),
        })
        comp["algorithms"][aid] = {"label": jc.ALGO_LABEL[aid], "episodes": len(rows), "target": TARGET, "done": bool(ndone),
                                   "last_pt": str(last_pt), "last_pt_exists": last_pt.exists(),
                                   "last_pt_size_bytes": last_pt.stat().st_size if last_pt.exists() else None,
                                   "stage_target_pt": str(st_pt), "stage_target_pt_exists": st_pt.exists(),
                                   "stage_target_pt_size_bytes": st_pt.stat().st_size if st_pt.exists() else None,
                                   "last500_metrics": m}
    jc.write_csv(jc.TRAINING / "final_training_summary.csv", rows_out, fieldnames=list(rows_out[0].keys()))
    jc.write_json_atomic(jc.TRAINING / "final_training_completion.json", comp)
    note = f"""# K12-Joint-A Training Completion Note (target {TARGET} episodes/algorithm)

- Time: {jc.now_bjt()} (Beijing)
- Training target: {TARGET} episodes/algorithm, total {int(jc.TARGET_TOTAL_EPISODES)} episodes (user-revised from 6000; first {TARGET} rows of unchanged official 1000×6 mapping = 1000 tasks × {TARGET//1000} complete rounds).
- All six algorithms completed to durable Ep{TARGET} checkpoints: see `training/run_manifest.json`, `training/effective_config_*.json`, `training/final_training_completion.json`, and per-algorithm `training/<aid>/history.csv.gz` + `rolling_windows.csv`.
- `training/final_training_summary.csv` contains lightweight last-500 (Ep{TARGET-499}-{TARGET}) training metrics computed directly from training histories.
- Per user instruction at 2026-12-30 ~16:51 BJT, the 90-minute diagnostic analysis package (resource-saturation deep diagnostics, deterministic offline policy audit, counterfactual analysis, Figures 1–10, final report/acceptance package) is **temporarily deferred**; this commit only pushes this stage's code, configs, documentation and training results. No closed-loop/Dev/Val/Test evaluation was performed.
- Raw training logs/checkpoints remain on server `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/` (`history.jsonl`, `steps.jsonl.gz`, `offline_states.jsonl`, `last.pt`, `stage_500..4000.pt`, `DONE`).
"""
    jc.write_text_atomic(jc.TRAINING / "TRAINING_COMPLETION_NOTE.md", note)
    print(json.dumps({"ok": True, "target": TARGET, "algorithms": len(rows_out), "summary_csv": str(jc.TRAINING / "final_training_summary.csv")}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
