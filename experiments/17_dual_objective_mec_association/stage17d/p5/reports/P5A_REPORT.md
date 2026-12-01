# Stage 17-P5-A final report: reward function and training-mechanism diagnosis

Date: 2026-12-01. Status: complete.
Code: `stage17d/p5/p5a/analyze_p5a.py`; configs: `p5a/configs/`.
A0 reuses P4 DQN episodes 1–1000; A1–A3 are fresh 1,000-episode DQN runs.

## 1. Reward implementation audit

Actual code (`stage17c/reward17c.py`):

- Per step: `r_t = lambda_Q * 1[success terminal] - lambda_D * D_coll_t / (T_max * D_max)`.
- Episode: `G = lambda_Q * S - lambda_D * D_sum / (T_max * D_max)`.
- `T_max = 200`, `D_max = 400 ms` → normaliser **200 × 400 = 80,000 ms**.
- P4 uses `lambda_Q = 1.0`, `lambda_D = 0.5`.

Reconstructing every P4 episode reward from `success` and `d_sum_ms`
(`success - 0.5 * d_sum_ms / 80000`) matches the logged reward to
**≤ 5e-16** for all five algorithms: code, config and report agree. There is
no hidden progress reward, failure penalty or alternative normaliser.

## 2. P4 existing-record diagnosis (no retraining)

### 2.1 Dev-60 curves

![P4 Dev-60](../p5a/results/p4_dev60_five_algorithms.png)

All five algorithms fluctuate without a stable plateau. DDPG and PPO show
step-like changes from greedy policy switches; PPO's Dev SR falls from ~0.68
to ~0.46 late; TD3 keeps a lower delay but also lower SR; DQN/SAC oscillate
around 0.50–0.62.

### 2.2 Synchrony and task order

- Same seeded task order and map sequence across the five algorithms.
- Per-episode reward correlation across algorithms: **0.45–0.54**;
  success correlation **0.42–0.51**.
- Map identity explains only **1–3%** of per-episode success variance
  (eta-squared 0.010–0.028); most difficulty variation is within-map.
- Conclusion: shared task order/difficulty contributes a moderate common
  component (visible synchronized dips), but cannot explain the
  algorithm-specific instability or late collapse.

### 2.3 Exploration, entropy, loss, gradient and Q

![P4 diagnostics](../p5a/results/p4_training_diagnostics.png)

- DQN/DDPG/TD3 epsilon reaches the 0.05 floor at episode **852 / 840 / 861**
  (of 4,000): ~79% of training is almost purely greedy.
- DQN `grad_q` grows from ~0 to **60–90** in the second half while `loss_q`
  stays tiny — a large-gradient, small-loss bootstrap regime.
- PPO policy entropy and approx-KL are highly volatile; SAC's early critic
  loss is very large.
- DDPG ends at **96.2%** Large-expert selection; PPO reaches **66.4%** late:
  expert-selection collapse, not task-driven routing.

![P4 expert shares](../p5a/results/p4_expert_shares.png)

### 2.4 Success vs failure (P4, all 4,000 episodes)

| Algo | SR | Success delay / steps | Failure delay / steps |
|---|---:|---|---|
| DQN | 52.6% | 8.82 s / 48.4 | 17.31 s / 94.9 |
| DDPG | 58.7% | 8.67 s / 49.3 | 19.31 s / 104.8 |
| TD3 | 50.3% | 7.79 s / 45.2 | 15.21 s / 86.0 |
| SAC | 54.6% | 8.51 s / 47.6 | 17.69 s / 95.1 |
| PPO | 55.5% | 8.91 s / 48.5 | 19.95 s / 103.4 |

Failures are long, high-delay episodes dominated by out-of-bounds and
step-cap; premature stops are 9–15%. At `lambda_D=0.5` the latency penalty is
only **14–16%** of the success bonus.

## 3. Latency-weight sensitivity (DQN, 1,000 episodes)

### 3.1 Design

| Group | lambda_Q | lambda_D | Source |
|---|---:|---:|---|
| A0 | 1.0 | 0.5 | P4 DQN episodes 1–1000 (reused) |
| A1 | 1.0 | 1.0 | fresh |
| A2 | 1.0 | 2.0 | fresh |
| A3 | 1.0 | 4.0 | fresh |

Same P4 pool, environment, constraints, network, seed 42, task order and
Dev-60 schedule. The task map sequence is verified identical. DQN epsilon
depends only on total steps, so A0's first 1,000 episodes are identical to a
fresh A0 run.

### 3.2 Training metrics

| Group | SR | Failure rate | Premature stop | Success delay | Failure delay | Success steps | Failure steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 (0.5) | 53.9% | 46.1% | 9.5% | 8.53 s | 16.48 s | 47.9 | 90.6 |
| A1 (1.0) | **55.7%** | 44.3% | 9.1% | 8.38 s | 18.11 s | 46.4 | 96.1 |
| A2 (2.0) | 53.3% | 46.7% | 9.3% | 8.52 s | 17.72 s | 48.0 | 95.4 |
| A3 (4.0) | 52.3% | 47.7% | 9.5% | **8.21 s** | 17.27 s | 46.5 | 94.6 |

Reward decomposition:

| Group | Success bonus | Latency penalty | Own reward | Penalty / bonus |
|---|---:|---:|---:|---:|
| A0 | 0.539 | −0.076 | 0.463 | 0.14 |
| A1 | 0.557 | −0.159 | 0.398 | 0.28 |
| A2 | 0.533 | −0.320 | 0.213 | 0.60 |
| A3 | 0.523 | −0.627 | −0.104 | 1.20 |

Own rewards are not cross-comparable; the unified-reference reward
(`lambda_D=0.5`) is used for comparison.

### 3.3 Dev-60 results

| Group | Final Dev SR | Final Dev delay | Final ref reward | Best ref reward (ep) | Best Dev SR |
|---|---:|---:|---:|---:|---:|
| A0 | 56.7% | 11.53 s | 0.495 | 0.575 (800) | 0.650 |
| A1 | **63.3%** | 13.34 s | **0.550** | 0.608 (900) | 0.683 |
| A2 | 60.0% | 11.58 s | 0.528 | **0.633 (100)** | **0.700** |
| A3 | 61.7% | 12.57 s | 0.538 | 0.538 (1000) | 0.617 |

All groups fluctuate; A1 has the best final reference reward, A2 the best
early peak, A3 recovers late. The differences are within the noise of 1,000
episodes and a 60-task Dev set.

### 3.4 Figures

- MA100 reward / reference reward / SR / delay:
  `../p5a/results/p5a_ma100_curves.png`
- Dev-60 curves: `../p5a/results/p5a_dev60_curves.png`
- Expert shares: `../p5a/results/p5a_expert_shares.png`
- Reward-term scales: `../p5a/results/p5a_reward_terms.png`
- Success vs failure: `../p5a/results/p5a_success_failure.png`
- Failure taxonomy: `../p5a/results/p5a_failure_taxonomy.png`
- Gaming check: `../p5a/results/p5a_gaming_check.png`

## 4. Does a larger latency weight buy delay by failing early?

No.

- Premature-stop rate is essentially flat: 9.5% / 9.1% / 9.3% / 9.5%.
- Failure rate does **not** fall; it rises slightly at λ_D=4 (46.1% → 47.7%).
- Failure cumulative delay does **not** fall; it is 16.48 s at A0 and
  17.3–18.1 s at A1–A3.
- The small success-delay reduction (8.53 → 8.21 s, −3.7%) is far smaller
  than the 8× weight increase and comes with a small SR loss.
- Out-of-bounds and step-cap counts remain similar; there is no evidence of
  deliberate short-failure exploitation.

## 5. Conclusion for question (1): source of instability

The latency-reward scale is **not the primary cause**:

1. An 8× increase in `lambda_D` yields no material success-delay improvement
   and no monotonic SR/Dev-reward gain; the best group changes with the metric.
2. There is no failure/early-stop gaming.
3. The stronger signals are training-mechanism problems:
   - epsilon exhaustion at ~850/4,000 episodes;
   - large Q gradients with tiny Q loss;
   - volatile PPO entropy/KL;
   - DDPG/PPO expert-selection collapse.
4. Shared task order produces moderate synchrony (r≈0.45–0.54), but map
   identity explains only 1–3% of success variance; task difficulty is a
   secondary contributor, not the dominant one.

**Primary diagnosis: DRL training mechanism (exploration schedule, off-policy
bootstrap stability, entropy/regularisation and expert routing), with task
difficulty as a secondary shared component and the latency weight as a weak
tuning knob rather than the root cause.**
