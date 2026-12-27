# K11-A-DDQN-DDPG-B64-LR5e5 — Stage1 Launch Report

- Report time (Beijing): 2026-12-27 20:14
- Experiment root: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr5e5`
- Server run root: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5`
- Log root: `/data/citynav_mec/logs/p9_k/k11a_ddqn_ddpg_b64_lr5e5`
- Branch: `exp/citynav-mec-fixed50m-topdown`
- Experiment accepted/started: 2026-12-27 20:02:32 CST (Beijing)
- Status: **FORMAL TRAINING RUNNING** (both groups); parallel with unfinished
  `K11-A-Baseline-Final` (no interference; Baseline remains prioritized/untouched).

## 1. New Formal Training Tasks (only two)

| Task | Algo | Server out dir | Init | Episodes | Seed | Batch | Fixed LR | Hidden | Started (CST) | Device | State |
|---|---|---|---|---|---:|---:|---|---|---|:---:|---|
| `K11-A-DDQN-B64-LR5e5` | DDQN (true Double DQN) | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDQN-B64-LR5e5` | fresh Ep0 seed42 | 5000 | 42 | 64 | 5e-5 (`opt`) | [256,256,256] ReLU | 20:07:01 | GPU1 | running |
| `K11-A-DDPG-B64-LR5e5` | DDPG (original) | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDPG-B64-LR5e5` | fresh Ep0 seed42 | 5000 | 42 | 64 | 5e-5 (`opt_q`,`opt_pi`) | [256,256,256] ReLU | 20:07:04 | GPU0 | running |

- Total new formal episodes: exactly 2×5000 = 10000. No warm-start; no historical
  weights/optimizer/replay; fresh_origin.json records independent initialization.
- No Dev-300/C1/Val-Seen/Val-Unseen/Test, no new TD3/SAC/PPO, no other hyperparam
  search; only Batch 128→64 and fixed LR 1e-4→5e-5 changed vs historical
  K11-A-NetDepth-FixedLR configuration E (DDQN/DDPG).

## 2. Code / Config / Audit Artifacts (Stage1)

- Config: `configs/config.json` (schema `k11a_ddqn_ddpg_b64_lr5e5_config_v1`).
- Training script: `scripts/bb_train.py` (adapted from historical `nd_train.py`;
  fixed LR 5e-5 all optimizer param groups, batch 64, true Double DQN via historical
  `dqn_update_p9`/`dqn_target`, original DDPG via `base.update_offpolicy("ddpg")`).
- Config consistency audit: `CONFIG_CONSISTENCY_AUDIT.md` + `audit/config_consistency_audit.json/csv`:
  **all_pass true**, DDQN source audit pass (online q argmax selects next action,
  target qt evaluates), DDPG source audit pass (opt_q/opt_pi, soft_update tau,
  no twin critic, no policy delay, masked softmax/expectation). Only changed
  config keys: batch, fixed_lr, lr_actor, lr_critic, lr_dqn, lr_alpha,
  lr_init/final_actor_critic, lr_schedule + allowed p11 metadata; all other
  keys (warmup 2000, replay 50000, gamma 1.0, tau 0.005, target_sync 200,
  update_every 4, schedule 4000, hidden dims, seed, sac_alpha keys, etc.) equal.
- Smoke test: `audit/smoke_test_results.json` + `audit/LR_BATCHSIZE_PRECHECK.md`:
  DDQN 1 ep / 27 updates / batch 64 / opt lr 5e-5; DDPG 1 ep / 28 updates /
  batch 64 / opt_q,opt_pi lr 5e-5; temporary smoke dirs cleared before formal launch.
- Helper/tooling: `scripts/bb_common.py`, `scripts/bb_nets.py`, `scripts/bb_metrics.py`,
  `scripts/bb_config_audit.py`, `scripts/bb_audit.py`, `scripts/bb_analysis.py`,
  `scripts/bb_plots.py`, `scripts/bb_git_push.py`, `scripts/bb_ops.py`,
  `scripts/bb_watchdog.py`, `scripts/bb_state.py`.

## 3. GPU Placement & Coordination

- Policy: config `gpu_scheduler` required_free_mib=12000, estimated_task_memory_mib=9000,
  reserve_mib=3000, max_per_gpu=2, max_concurrent=2; prefer GPU1 (DDQN) / GPU0 (DDPG);
  2 s prelaunch snapshot re-check to avoid racing other schedulers; own processes only;
  never kills/modifies Baseline-Final or other users; Baseline priority preserved.
- Launch context (20:06 CST): GPU1 free ~24 GB (Baseline DDPG/TD3 already completed
  6000 at 20:01/19:53; Baseline SAC completed 20:10:56); GPU0 had Baseline DDQN/SAC
  plus new DDPG; GPU2 occupied by other users (~26 GB used), not used.
- GPU snapshot 20:11 CST: GPU0 util 70% / used 16320 MiB; GPU1 util 22% / used 8160 MiB;
  GPU2 util 53% / used 25955 MiB (other users). Own training processes:
  DDQN pid 420939 GPU1, DDPG pid 420995 GPU0; ops pid 420882; watchdog pid 422869.
- First progress check 20:11 CST: DDQN 146 rows, DDPG 110 rows; first real gradient
  updates batch=64, optimizer LRs 5e-5; `audit_ep1` pass; no OOM/NaN/error.

## 4. Automation & Monitoring

- tmux session `citynav_k11a_ddqn_ddpg_b64_lr5e5` (windows ops/watchdog/autopilot;
  autopilot to be launched after Stage1 docs/push).
- 30-min report cron independent: `*/30 * * * * ... bb_state.py --report --trigger cron_30min # K11-A-DDQN-DDPG-B64-LR5e5-report`
  (Baseline-Final cron line and all others preserved unchanged).
- Initial report generated 20:07:59; `monitor/latest.md`.
- 45-min watchdog: 20 checks every few minutes; initial state 20:08:27 failed 0;
  repairs only own reporting/processes; never stops training due to reward/SR.
- Recovery: `bb_ops.py` auto-resumes own training from latest complete
  checkpoint on crash/OOM; logs to `RECOVERY_LOG.md`; hyperparameters never tuned.

## 5. Stage1 GitHub Publish

Selective commit/push via `scripts/bb_git_push.py` (shared coordination lock with
Baseline-Final `logs/git_push.lock`; exact SHA and remote content verification).
Stage1 commit result is recorded in `logs/git_push_status.json` and
`ops/push_status.json` after push; remote verification occurs before Stage2.
