# Stage 17-P6 plan: sparse-terminal reward design with corrected training mechanics

Status: initial implementation. P6 is independent of Stage 14, P4 and P5; it
does not modify their results and does not resume P4 closed-loop evaluation.

## 1. Fixed environment and objective

- Frozen P4 five-expert pool and deployment; Stage-17 env/constraints unchanged.
- `lambda_Q=1.0`, `lambda_D=0.5`, `T_max=200`, `D_max=400 ms`, 100 Wh,
  `gamma=1.0`; 4,000 episodes, seed 42 for screening.
- Original objective remains success rate and cumulative end-to-end service
  delay. All shaped rewards are evaluated against the **unshaped** task return
  `S - 0.5*D_sum/80000`.
- No Val-Seen labels are used for predictor training or model selection.

## 2. Task splits

The P4 training tasks are kept (`load_tasks_and_split` permutation seed
20261022, order[60:4060]) so P6-A mechanism comparisons are clean.

| Split | Tasks | Use |
|---|---|---|
| Train | order[60:4060] | DRL training (4,000 episodes) |
| Dev-60 | order[:60] | fast per-100-episode evaluation |
| Dev-300 | order[4060:4360] | independent formal per-500 evaluation |
| Predictor-train | order[4360:4860] | R2/R3/R4 data collection (no DRL/Dev use) |
| Predictor-val | order[4860:4960] | predictor calibration/validation |

Dev-300 and predictor splits are disjoint from Train/Dev-60. Predictor data
comes from closed-loop rollouts of the frozen P4 experts, Random and
Max-Quality, plus expert-random mixtures; no expert is retrained. Every
trajectory records the visible navigation features, the final success flag,
remaining steps and termination reason. Failed/truncated trajectories get
explicit remaining-length labels (no "almost done" shortcut).

## 3. P6-A mechanism fixes (freeze before reward comparison)

- Exploration: DQN/DDPG/TD3 use
  `epsilon(k)=max(0.05, 1-0.95*(k-1)/(4000-1))`, episode-based, independent
  of the actual run length; SAC/PPO keep stochastic policies.
- Learning rate: linear per episode over the fixed 4,000-episode horizon:
  DQN 1e-4→3e-5; DDPG/TD3/SAC/PPO 3e-4→1e-4. SAC temperature LR fixed.
- DQN: Double-DQN target (online argmax, target evaluate), 5-step return with
  terminal/truncation handling, Huber + gradient clipping; log pre-clip grad,
  TD error and Q/target-Q distributions.
- DDPG/TD3/SAC: audit discrete action masking, target computation, actor
  update cadence, entropy/temperature and critic clipping; no per-reward
  hyperparameter changes.
- PPO: 2,048-step cross-episode rollout, mini-batch 128, 4 epochs, clip 0.2,
  entropy 0.01, target KL 0.02 with early-stop protection, GAE 0.95;
  terminal vs truncated bootstrap handled explicitly.
- State/termination audit: 127-dim state range/normalisation; no-feasible-MEC,
  success, out-of-bounds, premature stop, step-cap, energy/deadline failures;
  Dev evaluation must not consume training RNG.

Smoke tests: 5–20 episode runs for DQN/PPO R0/R1, checkpoint→resume
consistency, replay/RNG restore, finite losses, and throughput measurement.

## 4. P6-B reward functions

Base: `r_base = 1[success terminal] - 0.5*D_coll/80000`.
Shaped: `r = r_base + beta*(Phi(s_next)-Phi(s_current))`, beta=1, terminal
Phi=0; predictors frozen; per-episode telescoping check.

- **R1 progress**: `Phi_prog = -(d_pred/500) - 0.1*|bearing_error|` from the
  belief-filtered predicted target, heading and a revisit penalty from
  history; never the true target or future trajectory.
- **R2 remaining length**: `Phi_len=-L_hat/200`, MLP predictor trained on
  predictor-train trajectories; failed/truncated labels handled separately.
- **R3 success probability**: `Phi_succ=P_hat`, calibrated MLP on the same
  trajectory data (expert/Random/Max-Quality mixtures).
- **R4 joint**: `Phi_joint=0.5*P_hat-0.5*L_hat/200`, reusing R2/R3 modules.
- Predictor validation: accuracy/MAE, calibration (Brier/ECE), parameter count
  and inference time; freeze after validation.

## 5. Staged screening (budget)

1. R1–R4 × {DQN, PPO} × 1,000 episodes = 8,000; select two candidates.
2. Two candidates × {DQN, PPO} continue 1,000→2,000 = 4,000.
3. Best candidate × {DQN, PPO} continue 2,000→4,000 = 4,000.
4. Best candidate × {DDPG, TD3, SAC} × 4,000 = 12,000.

Total 28,000 episodes. At the measured throughput, this is expected to be a
multi-day GPU workload; runs will be checkpointed and parallelised only when
throughput tests show it is beneficial.

## 6. Convergence and reporting

Every 500 episodes on Dev-300 and every 100 on Dev-60:
MA100 shaped reward, unshaped task return, SR, cumulative delay; last-500
mean/std/relative-std; fraction of MA100 within ±5% of mean; adjacent-500
mean change; Dev reward/SR/delay; LR, epsilon, entropy, loss, gradient, expert
shares, failure reasons; status (unstable / preliminarily stable / policy
stable with reward fluctuation / empirical convergence). The pre-registered
criteria (relative std ≤5%, adjacent change ≤5%, Dev reward/delay ≤5%, Dev SR
≤3 pp, two consecutive checks) are empirical, not a theorem.

## 7. Checkpoint/resume

Save/restore policy, optimizers, LR scheduler state, replay buffer (not just
network weights), RNG states (NumPy/Torch/Python), task permutation and
pointer, best score, and PPO's unconsumed rollout. Add a small
checkpoint→resume equivalence test before formal runs.

## 8. Immediate next steps

1. Implement `tasks_p6.py`, `potentials.py` (R1 first), `train_p6.py` and
   mechanism smoke tests.
2. Build the R2/R3 predictor dataset and validate predictors.
3. Freeze mechanics, run stage-1 R1–R4 screening on DQN/PPO, report per 500.
