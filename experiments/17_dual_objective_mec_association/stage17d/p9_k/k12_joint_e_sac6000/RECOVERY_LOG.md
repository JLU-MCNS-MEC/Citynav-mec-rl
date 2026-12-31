# K12-Joint-E-SAC6000 Recovery Log

All incidents/recoveries for K12-Joint-E-SAC6000 only. Formal hyperparameters, reward, network
architecture, task sequence and objective are never auto-modified. Source K12-Joint-E results and
other running experiments (K12-Joint-E remaining algorithms, K12-Joint-D, other users) are never touched.

## 2026-12-31 — Stage0 launch preparation

- Independent directory `k12_joint_e_sac6000/`; source Ep4000 checkpoint preserved read-only.
- Stage0 audit all checks passed (`audit/resume_audit.json`): full state, stage_4000==last.pt state,
  strict CPU load of policy/optimizers/replay, history Ep1–4000 unique, config diff only termination.
- No training/eval incident yet at service start.


## 2026-12-31 18:45 CST — Scheduler zombie-process reconcile fix (post-training, own experiment only)

- **Symptom**: SAC-Hybrid training completed Ep6000 and wrote DONE at 18:43:34 (`stage_6000.pt` SHA256 `1cdd79ebc0f925e85e802e7c58c71a047bd961a3023df55402ad28e02001c37c`), but own `s_ops.py` left the completed job in `running` state and did not create Dev-300 jobs because the exited trainer process remained briefly as a zombie and `procs` lookup used the wrong key (`job_id` vs state key) and `pid_alive` treated `/proc/<pid>` zombie as alive.
- **Scope/impact**: Only own K12-Joint-E-SAC6000 scheduler; no training episode lost or repeated (history 6000 unique rows, prefix Ep1–4000 intact); no other experiment/user process touched; no hyperparameters/reward/network changed.
- **Evidence**: `ops/ops_state.json` showed train running pid 1537544 (zombie); `Train` log DONE; `ps` state Zs; ops heartbeat stopped at 18:45:22.
- **Before/after**: Before fix: train status running, episode=6000, stage_6000.pt complete on disk; no Dev-300 jobs. After fix: train marked completed Ep6000 (global_step=392596, updates=97650, DONE time 18:43:34); stage advanced to dev300 and launched independent evaluation jobs for Ep3500 (GPU2) and Ep4000 (GPU0) at 18:45:55; remaining checkpoints queued under memory-safe scheduler.
- **Action**: Patched own `s_ops.py` (`procs` lookup by `job_id`, zombie-state-aware `pid_alive`) and `s_watchdog.py` (`pid_alive` ignores zombie state); restarted own s_ops only (pid 1738144); no training restart; recovered from completed DONE/episode boundary.
