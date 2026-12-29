# DQN-B128 Diagnostic Logging Fix & Fresh Restart Note (2026-12-29 09:46–09:50 BJT)

## Finding
Raw per-episode history of the first DQN-B128 attempt showed `epsilon=null` and `q_value_max=null` after updates, because the inherited code paths:
- excluded `dqn` from the epsilon schedule logging condition (`algo in ("ddqn","ddpg","td3")`), and
- only computed post-update Q mean/max/min/std probe diagnostics for `ddqn`, not `dqn`.
The supplemental directive explicitly requires DDQN/DQN per-episode logs to include TD loss, Q mean/max, target Q, TD error, epsilon and grad norm. DDQN-B128 already had all of these; DDPG-B128 had actor/critic loss, Q, noise, actor output and grad norms.

## Fix (logging only; no hyperparameter/network/reward/algorithm change)
Patched `scripts/b128_dqn_train.py` (and same generic guard in `scripts/b128_ddqn_ddpg_train.py` for consistency):
- epsilon logging condition now includes `dqn`;
- post-update probe branch now covers both `ddqn` and `dqn` (Q mean/max/min/std);
- added explicit per-episode `action_entropy`, `normalized_action_entropy` and `selected_node_counts` aliases (empirical MEC node selection entropy from raw counts; no extra environment/rollout).
Standard DQN target rule remains exactly `y=r+γ(1-done)max_{feasible a'}Q_target(s',a')`; n-step5 inherited from historical DQN-B64 remains unchanged; only batch64→128 remains the single behavioral change.

## Safe disposal of the partial attempt
- Old DQN-B128 process pid2838324 was paused only at a complete checkpoint boundary Ep300 via `ts_safe_pauser.py` (SIGTERM, no kill -9): `history_rows=300`, `state.episode=300`, `last.pt` episode=300, required keys present, SHA256 `98363e1db2e7d89343e483a5f9ad63d466f63a2bdf1d4705273bb19982bafda8`, process confirmed exited (`sigterm_wait_sec=0.4`).
- Old partial run archived intact at `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs_archive/K11-A-DQN-B128_pre_logfix_ep300_20261229_094655` (not used in any final report/metric/plot; preserved rather than overwritten/deleted).
- Fresh formal DQN-B128 restarted at 2026-12-29 09:50:32 BJT (pid 2853853 GPU0), from Episode 0 seed42 (no weights/optimizer/replay loaded; fresh_origin.json newly generated) with patched logging, original 1000×6 tasks/orders, batch128, hidden [256,256,256], fixed LR 1e-3, 6000 episodes. Verified from raw history Ep28/global_step2048: actual_batch_size=128, epsilon=0.993586, q_value_max=0.178215, q_loss_value=0.018590, target_q_value=0.100301, td_error_mean_abs=0.085685, gradient_norm=0.047041, action_entropy=0.962561, selected_node_counts present. DDQN-B128 and DDPG-B128 were not interrupted.
