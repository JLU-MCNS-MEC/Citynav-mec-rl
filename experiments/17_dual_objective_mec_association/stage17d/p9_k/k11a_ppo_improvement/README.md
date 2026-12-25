# K11-A-PPO-Improvement (K11-A-PPO-A / K11-A-PPO-B / K11-A-PPO-C)

First-round single-factor PPO improvement experiments based on K11-A-PPO-Diagnostic.

- Baseline: K11-A PPO Episode 6000 (historical C1 selection, training log <=6000, Val-Seen 2498 closed loop reused, SHA256 `2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`).
- **Experiment A (`K11-A-PPO-A`, PD-PPO)**: Physical-Dominance-Guided PPO. Only Actor training loss changes: add `eta_phy=0.1 * L_phy` over feasible same-expert dominance pairs `(i,j)` with `d_i < d_j - 1e-9ms` and `E_i <= E_j + 1e-12J`, weight `(d_j-d_i)/400`, `softplus(z_j-z_i)` on raw logits. No deployment SEML.
- **Experiment B (`K11-A-PPO-B`, PGRPPO)**: Prior-Guided Residual PPO. Only Actor policy parameterization changes: `z = 10.0 * U_prior(RAGA-SR) + Delta_theta(s)`, `U_prior=0.1*Q_SR+0.9*(1-d/400)`, zero-initialized residual Actor last layer; full fused policy used in rollout/PPO/eval.
- **Experiment C (`K11-A-PPO-C`, DC-PPO)**: Dual-Critic PPO. Only Critic/advantage estimation changes: shared body + two independent `Linear(256,1)` value heads `V_S,V_L`, exact reward decomposition `r_S`, `r_L`, separate GAE(`gamma=1, lambda=0.99`), combined advantage `0.1*A_S+0.9*A_L`, value loss `0.5*(MSE_VS+MSE_VL)`.

All three train from Episode 0 to 6000, seed 42, same 159-d state, 10-d MEC action space, K10-A reward, frozen experts/predictors, tasks/order, PPO hyperparameters and LR schedule. No historical DRL weights are loaded for initialization. Original K11-A PPO is reused directly. No combination of A/B/C, no other DRL algorithm, no Val-Unseen, no PPO-SEML Val-Seen test.

- Code/config/tests: `scripts/`, `configs/config.json`, `tests/`.
- Config audit: `reports/PPO_BASELINE_CONFIGURATION_AUDIT.md`, `data/controlled_variables.csv`.
- Training outputs: server `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/{A,B,C}` with lightweight snapshots in `ppo_a/`, `ppo_b/`, `ppo_c/`.
- Dev-300 C1 screening & selection: `dev300/`, `data/dev300_*`, `reports/DEV300_C1_SELECTION_REPORT.md`.
- Val-Seen 2498 closed loop & 13-strategy comparison: `val_seen/`, `data/val_seen_*`, `reports/VALSEEN_CLOSED_LOOP_REPORT.md`.
- Final analysis/plots/report: `data/`, `plots/`, `reports/`, `K11A_PPO_ABC_FINAL_REPORT.md`, `final_status/`.
- Server raw trajectories/checkpoints: `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/`. Checkpoint weights are not uploaded to GitHub; paths and SHA256 are recorded.

Status/progress: `STATUS.md`, `progress.json`, `reports/PROGRESS_LATEST.md`.
