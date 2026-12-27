# K11-A-Baseline-Final Stage 1 Launch Report

- Generated (Beijing): 2026-12-27 19:32:54
- Strict resume launched at 2026-12-27 19:23:28 Beijing time via independent tmux session `citynav_k11a_baseline_final` (windows ops/watchdog).
- Initial resume sources (all Episode-5000 `last.pt`, read-only; SHA256 verified in `checkpoint_resume_audit.csv`):

- **DDQN**: source `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDQN/last.pt` SHA `71030b3266f76099b0920713a66a5cd4fbfea2b94e7fdb626676c68b87093c0a`; new run dir `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-DDQN`; new history prefix 1..5000 byte-identical; new episodes 5001..6000.
- **DDPG**: source `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDPG/last.pt` SHA `6ac1f82c5fcbdd4ad5526ae4b0e020652f389b655a8d101d6963380259a6c522`; new run dir `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-DDPG`; new history prefix 1..5000 byte-identical; new episodes 5001..6000.
- **TD3**: source `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/last.pt` SHA `e26911317e6ab5145f1316f63749ba11520048745c078b275525b6fa582ccebc`; new run dir `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3`; new history prefix 1..5000 byte-identical; new episodes 5001..6000.
- **SAC**: source `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/last.pt` SHA `c18f392a4c99324c1838ad239d20dc37f1b0954503732218d32e9157b4d008dc`; new run dir `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-SAC`; new history prefix 1..5000 byte-identical; new episodes 5001..6000.

## Initial placement and resource policy

- Launch placement: GPU0 DDQN+SAC, GPU1 DDPG+TD3 (dynamic 3-card scheduler; GPU2 had insufficient free memory at launch and was left untouched).
- Scheduler updated to measured memory use (~8.15 GiB per training process) with conservative thresholds: training required free 10000 MiB, estimated 8500 MiB, reserve 2500 MiB for other users; evaluation required free 9000 MiB, estimated 6000 MiB. Never touches other users/processes; dynamic queue/resume.
- Watchdog 45-min stale-report check active; 30-min report cron active (`bl_state.py --report --trigger cron_30min`).

## Source confirmation

- Historical NetDepth config: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_netdepth_fixedlr/configs/config.json`
- Historical NetDepth trainer: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_netdepth_fixedlr/scripts/nd_train.py`
- Evaluation protocol code (read-only import): `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts/co_common.py`, `co_eval_worker.py`
- Closed-loop reference CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/data/all_strategy_val_seen_metrics.csv`
- Source file SHA256 manifest: `audit/historical_source_manifest.csv`
- Dev-300 / Val-Seen task manifests SHA256 verified against registered values in config; no historical two-layer Dev-300/Val-Seen results reused as new results.

## DDQN implementation confirmation

- Confirmed true Double DQN from original `updates_p9.dqn_target`: online q selects argmax next action; target qt evaluates the selected action; `dqn_update_p9` calls `dqn_target`. Not Standard DQN, not Dueling DQN. All checkpoints use QNetNetDepth q/qt.

## Launch status

- Four training processes reported `[resume]` with exact source episode 5000, restored global_step/updates/replay/optimizer/RNG/hist_sr, fixed LR 1e-4, epsilon constant 0.05 after original 4000-episode schedule.
- Checkpoint/resume audit: **4/4 PASS** (`CHECKPOINT_RESUME_AUDIT.md`).

