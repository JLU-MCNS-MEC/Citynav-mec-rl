# Reproduce — K12-Joint-DDPG-H2-Diagnostic

Environment: `/home/zhangty/envs/citynav-mec/bin/python -I`, repo `/home/zhangty/workspaces/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`.
All commands below are strictly offline diagnostics: no training, no resume, no gradient update, no Dev-300 C1, no Val-Seen/Val-Unseen/Test closed-loop, no reward/state/action changes, no historical result modification.

## Server-side data
Large replay caches/checkpoints stay under `/data/citynav_mec/runs/p9_k/k12_joint_ddpg_h2_diagnostic/` (see `audit/STATE_SOURCE_MANIFEST.json`, `data/cache_manifest_*.json`, `data/replay_states_manifest.json` for path/size/SHA). No large data is committed to git.

## Exact reproducible command sequence (run from this experiment directory)
1. `python -I scripts/d00_audit.py` — read-only config/provenance/reference/checkpoint/data audit; writes `audit/`.
2. `python -I scripts/d01_build_cache.py --group all` — build H2 full union cache (412435 transitions) and C/D last500 caches on server using chronological replay segmentation + episode-step signature matching with steps logs.
3. `python -I scripts/d_validate.py` — validate vectorized physics vs original scalar `JointPhysics`, H2/C historical reconstruction, C macro-vs-micro reconciliation; writes `audit/validation_physics.json`.
4. `python -I scripts/d02_eval_actors.py --group h2 --device cuda:0` (and `--group ddpg_c --device cuda:1`, `--group ddpg_d --device cuda:2` or `--group all`) — frozen deterministic Actor evaluation over all 12 checkpoints per group on common frozen H2 states; writes server actor_eval npz + `diagnostics/actor_eval_summary_*.json`.
5. `python -I scripts/d03_diag12.py` — D1/D2 same-expert selection/regret, C unified comparison, stages/bins/windows, task-level offline same-expert replacement; writes `diagnostics/d1_*`, `d2_*`.
6. `python -I scripts/d03b_fig1_supplement.py` — per-expert/per-gap breakdown for Figure 1 (needs GPU for critic online Q); writes `diagnostics/d1_fig1_supplement.*`.
7. Optional supplemental: compute C success-task macro regret from server C cache (`diagnostics/c_last500_task_success_regret.json`; source documented in file).
8. `python -I scripts/d04_diag3.py --device cuda:1` — D3 Critic Q-ranking/Actor-Critic consistency across all H2 checkpoints; writes `diagnostics/d3_critic_q_ranking.json`, `d3_checkpoint6000_last500_pairs.csv.gz`.
9. `python -I scripts/d04_prep_episodes.py` — choose 36 stratified historical episodes (6/stage, seed42); writes server `cache/selected_episodes.json`, repo `data/selected_episodes_summary.json`.
10. `python -I scripts/d04_replay_worker.py --device cuda:0 --shard 0 --nshards 3` (same for cuda:1/2 shards 1/2) — historical env replay + five frozen expert true-action forward + cloned counterfactual subset; writes server `cache/replay_experts/worker_*` and `cache/replay_experts/merged_states.npz` after analysis.
11. `python -I scripts/d04_analyze.py` — D4 cross-expert action equivalence; writes `diagnostics/d4_cross_expert_actions.json`, `d4_same_action_per_episode.csv`, `data/replay_states_manifest.json`.
12. `python -I scripts/d05_diag5.py` — D5 full-union A/B/C/D classification + clone validation + histograms/checklist; writes `diagnostics/d5_counterfactual.json` and CSVs.
13. `python -I scripts/d06_diag6.py --device cuda:2` — D6 DDPG-D collapse, output-layer freeze, Critic resource sensitivity scan, gradient projection implementation/recovery audit; writes `diagnostics/d6_ddpg_d_collapse.json` and CSVs.
14. `python -I scripts/d07_plots.py` — Figures 1-8 (PNG 320dpi + PDF + source CSV + reproducible source script) + `plots/figures_manifest.json`.
15. `python -I scripts/d_final_report.py` — final report `K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md` + `stages/STAGE1..5_REPORT.md`.
16. Stage commits/pushes via `python -I scripts/d_git_push.py --stage <StageN> --message ... --key ... --verify-key ...` (exact local commit via GitHub Git Data API, remote SHA-256/tree verification, no force push; only this experiment directory).
17. Final verification/acceptance via `python -I scripts/d_final_verify.py` (writes/checks `final_status/acceptance_checklist.json`, `completion_manifest.json`, `checkpoint_manifest.json`, `GITHUB_VERIFY.json`, `SERVICES_CLEANED.json`).

## Notes
- D2/D4 offline reference values use fixed historical P/B, historical trajectories/success/T; they are not closed-loop gains or MDP upper bounds.
- D4 same-action candidate set is a superset of same-expert pair; regret_action >= regret_expert by construction; difference is additional headroom, not worse policy. True expert actions require frozen expert forward inference and cannot be used online without oracle leakage.
- D5 only A-class (0.068%) full counterfactual next state reconstructible via original env clone; never copy original s_{t+1} as counterfactual next state.
- Own monitoring services (ops/reporter/watchdog), tmux session `citynav_k12_joint_h2_diagnostic`, and the 30-min reminder cron are stopped/deleted at completion; see `final_status/SERVICES_CLEANED.json`.
