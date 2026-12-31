# K12-Joint-C Service Cleanup Record

- Time: 2026-12-31 09:33:42
- Precheck: `{"acceptance_final_passed_remote_verified": true, "github_verify_remote_verified": true, "no_active_own_trainers": true}`
- Terminated own service processes: [(625083, 'scripts/j_ops_c.py', 'SIGTERM'), (625085, 'scripts/j_ops_c.py', 'SIGTERM')]
- Own tmux session `citynav_k12_joint_c` killed: False
- Own crontab report job removal: {"before_lines": 15, "after_lines": 15, "removed_lines": [], "changed": false, "only_own_markers": true, "other_cron_intact": true, "note": "K12-C created no cron report job; no own cron expected."}
- Remaining own processes: []
- Remaining own GPU processes: []
- Logs/checkpoints retained under `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/`; SHA manifests in final_status.
- Only this experiment's own ops scheduler/tmux were stopped; no other user/experiment process touched.
- No next-stage experiment started; no additional closed-loop tests run.
