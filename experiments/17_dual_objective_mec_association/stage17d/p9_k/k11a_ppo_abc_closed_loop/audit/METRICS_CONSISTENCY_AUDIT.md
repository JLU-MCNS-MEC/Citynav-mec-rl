# K11-A-PPO-ABC-ClosedLoop — Metrics & Consistency Audit

Generated at: 2026-12-26 00:22:00

## Scope & unchanged protocol

- 7 strategies only: Original PPO, PPO-A, PPO-B, PPO-C, Min-Latency, Max-Quality-SR, RAGA-SR. No excluded algorithms, no retraining, no Val-Unseen/Test.
- State 159-d, 10 MEC actions, five frozen navigation experts, two frozen predictors, original expert closed-loop SR feature, original UAV/deployment/communication/compute/latency/energy/termination/seed/task order/history-SR initialization.
- Reward unchanged: `G_i = 0.1*S_i + 0.9*(1 - L_i/400)` for T_i>0, `L_i=D_i/T_i`; zero-service failure `G=0`; no success gating, clipping, all-fail-zero, history-SR denominator or weight changes. LCSR@120 uses task mean latency; historical diagnostic LCSR bug not fixed and not used for C1.
- Dev-300 C1 uses only full-precision mean reward (tie: higher SR -> lower L_succ -> lower episode); SLE/SR/latency-only/Val-Seen not used for C1.
- New Val-Seen closed-loop: selected checkpoint per algorithm, full 2498 tasks sequential, no sharding, independent history SR, full MEC re-selection at every decision step.
- Baselines Original PPO ep6000 and fixed policies reused from verified historical logs; fixed-policy `selected_mec_counts` recorded UNAVAILABLE historically and was not reconstructed.

## Task alignment audit (7 strategies x 2498 = 17486 rows)

| Strategy | Rows | Unique IDs | Order contiguous | IDs/order/maps match manifest | Success+Failure=n | Pass |
|---|---:|---:|---|---|---:|---|
| Original PPO | 2498 | 2498 | True | True/True/True | True | PASS |
| PPO-A | 2498 | 2498 | True | True/True/True | True | PASS |
| PPO-B | 2498 | 2498 | True | True/True/True | True | PASS |
| PPO-C | 2498 | 2498 | True | True/True/True | True | PASS |
| Min-Latency | 2498 | 2498 | True | True/True/True | True | PASS |
| Max-Quality-SR | 2498 | 2498 | True | True/True/True | True | PASS |
| RAGA-SR | 2498 | 2498 | True | True/True/True | True | PASS |

## Reward & history-SR recomputation audit

| Strategy | Rows | Max reward formula error | Max component-sum error | History before max err | History after max err | Init=0.5 | Missing fields | NaN/Inf | Pass |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| Original PPO | 2498 | 6.661e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| PPO-A | 2498 | 7.772e-16 | 7.772e-16 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| PPO-B | 2498 | 5.551e-16 | 5.551e-16 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| PPO-C | 2498 | 6.106e-16 | 6.106e-16 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| Min-Latency | 2498 | 1.110e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| Max-Quality-SR | 2498 | 1.110e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |
| RAGA-SR | 2498 | 4.441e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | True | 0 | 0 | PASS |

## Metrics consistency checks

| Strategy | n_success | SR | L_success (ms) | C_success (ms) | Avg Reward | SLE | SLE formula max err | Recompute vs original impl max diff | Historical CSV max diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 1355 | 0.54243395 | 116.762476 | 5883.610463 | 0.68909892 | 0.39992810 | 0.00e+00 | 0.00e+00 | 5.55e-17 |
| PPO-A | 1219 | 0.48799039 | 113.475735 | 5312.572708 | 0.69231089 | 0.36339649 | 5.55e-17 | 7.22e-16 | 0.00e+00 |
| PPO-B | 1189 | 0.47598078 | 96.576440 | 4458.287184 | 0.73250625 | 0.37255159 | 0.00e+00 | 1.11e-16 | 0.00e+00 |
| PPO-C | 1217 | 0.48718975 | 124.156250 | 5862.594646 | 0.66669245 | 0.35109253 | 5.55e-17 | 3.89e-16 | 0.00e+00 |
| Min-Latency | 1205 | 0.48238591 | 91.031444 | 4265.801808 | 0.74503086 | 0.38358327 | 5.55e-17 | 0.00e+00 | 3.89e-16 |
| Max-Quality-SR | 1457 | 0.58326661 | 171.989837 | 8887.206872 | 0.56721507 | 0.35755577 | 5.55e-17 | 0.00e+00 | 7.77e-16 |
| RAGA-SR | 1225 | 0.49039231 | 91.067679 | 4256.592028 | 0.74487935 | 0.38990981 | 5.55e-17 | 0.00e+00 | 2.22e-16 |

Checks: denominators 2498 exact; L_success/C_success conditional on successes only (no failures/zero-fill); SLE identity verified both direct and formula; task IDs/order/map alignment exact; no NaN/Inf; every strategy history SR independently initialized at 0.5 and updated with Beta(prior mean=0.5, weight=20) window-100 after task completion only; no sharding resets; checkpoint consistency C1-selected == Val-Seen checkpoint; fixed policies N/A checkpoint; Original PPO ep6000 historical reuse CSV matches recomputation from per-task rows.

Overall audit pass: task_alignment=True, reward_history=True, metrics_consistency=True, sle_identity=True.
