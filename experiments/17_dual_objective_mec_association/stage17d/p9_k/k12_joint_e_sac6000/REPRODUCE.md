# Reproduce K12-Joint-E-SAC-Hybrid-6000

Environment: `/home/zhangty/envs/citynav-mec/bin/python -I`; branch
`exp/citynav-mec-fixed50m-topdown`; repo `/home/zhangty/workspaces/Citynav-mec-rl`.

1. Stage0 audit: `python -I scripts/s00_audit.py` → `audit/resume_audit.json/.md`,
   `audit/source_checkpoint_manifest.json`, `audit/config_diff.json`.
2. Services (own tmux session `citynav_k12_joint_e_sac6000`):
   - `scripts/s_ops.py --interval 10` schedules training (safe GPU prelaunch free ≥13400 MiB,
     sustained 3 polls), then Dev-300 C1 jobs, then C1 selection, then single-process Val-Seen.
   - `scripts/s_watchdog.py --interval 300` 5-min checks and >45-min no-progress recovery.
   - `scripts/s_reporter.py --interval 1800` 30-min progress report.
3. Train continuation: `j_train.py --algorithm sac_hybrid --episodes 6000 --seed 42 --resume
   <original Ep4000 stage_4000.pt> --out /data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/runs/K12-Joint-E-SAC-Hybrid-6000`
   (scheduler uses same command; later resumes use own `last.pt`). Prefix Ep1–4000 history copied
   byte-identical; new Ep4001–6000; checkpoints 4500/5000/5500/6000 + last.pt.
4. Dev-300: `s_eval_worker.py --split dev300 --algorithm sac_hybrid --episode <ep> --out
   /data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/dev300/sac_hybrid/ep<ep>` for ep in 3500..6000;
   `s_select.py --algorithm sac_hybrid` writes `dev300/all_6_checkpoint_metrics.csv`,
   `dev300/c1_ranking_sac_hybrid.csv`, `dev300/c1_selected_checkpoint.json`,
   `dev300/checkpoint_audit.json`, `dev300/ep<ep>/task_results.csv`.
5. Val-Seen: `s_eval_worker.py --split val_seen --algorithm sac_hybrid --episode <C1 ep> --out
   /data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/val_seen/sac_hybrid/ep<ep>` single complete process.
6. Stage2 training analysis, Stage4/5 export, Stage6 four-algorithm comparison, 9 figures and
   `K12_JOINT_E_SAC6000_FINAL_REPORT.md` via `s_analysis.py`, `s_compare.py`, `s_plots.py`,
   `s_final_report.py`. Large checkpoints/replay stay on server with paths/sizes/SHA in manifests.
