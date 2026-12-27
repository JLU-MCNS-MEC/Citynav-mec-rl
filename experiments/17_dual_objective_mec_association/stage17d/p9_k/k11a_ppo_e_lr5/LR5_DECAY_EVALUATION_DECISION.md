# PPO-LR5-Decay — Closed-loop Evaluation Decision Report

- Generated (Beijing): 2026-12-28 04:20:18
- Task: `K11-A-PPO-LR5-Decay`; full 6000-episode training completed and integrity checked (continuous rows 1..6000).
- Original PPO reference: `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl` first 6000 (Episode 4501–5000 Reward 0.671659/SR 55.80%/L 123.877 ms; Episode 5501–6000 Reward 0.672952/SR 52.60%/L 122.500 ms).
- **Decision: qualifies = True** → C1: **YES**, Val-Seen: **YES**.
- Triggered conditions: ['last500_5501_6000:D_joint_sle_train', 'F_mid_learning_potential:2501-3000+3001-3500;3001-3500+3501-4000']

## Last-500 / Last-1000 window comparison (Original PPO vs new)

| Window | Metric | Original | New | Delta | Relative |
|---|---|---:|---:|---:|---:|
| last500_5501_6000 | AvgReward | 0.6730 | 0.6736 | 0.0007 | 0.10% |
| last500_5501_6000 | SR (%) | 52.60 | 53.60 | 1.00 | 1.90% |
| last500_5501_6000 | L_success (ms) | 122.50 | 123.45 | 0.95 | 0.78% |
| last500_5501_6000 | C_success (ms) | 5757.03 | 6036.99 | 279.97 | 4.86% |
| last500_5501_6000 | SLE_train (aux) | 0.3810 | 0.3871 | 0.0061 | 1.60% |
| last500_5501_6000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=True, E_both_sync=False |
| last1000_5001_6000 | AvgReward | 0.6736 | 0.6725 | -0.0011 | -0.16% |
| last1000_5001_6000 | SR (%) | 53.00 | 52.40 | -0.60 | -1.13% |
| last1000_5001_6000 | L_success (ms) | 122.67 | 123.93 | 1.25 | 1.02% |
| last1000_5001_6000 | C_success (ms) | 5682.83 | 5891.33 | 208.50 | 3.67% |
| last1000_5001_6000 | SLE_train (aux) | 0.3837 | 0.3779 | -0.0058 | -1.52% |
| last1000_5001_6000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=False, E_both_sync=False |
| reference_last500_4501_5000 | AvgReward | 0.6717 | 0.6716 | -0.0000 | -0.00% |
| reference_last500_4501_5000 | SR (%) | 55.80 | 52.60 | -3.20 | -5.73% |
| reference_last500_4501_5000 | L_success (ms) | 123.88 | 124.16 | 0.29 | 0.23% |
| reference_last500_4501_5000 | C_success (ms) | 5902.29 | 6008.15 | 105.86 | 1.79% |
| reference_last500_4501_5000 | SLE_train (aux) | 0.4025 | 0.3791 | -0.0234 | -5.82% |
| reference_last500_4501_5000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=False, E_both_sync=False |

## Condition F mid-learning windows (1001–6000, non-overlapping 500-ep)

| Window | New Reward | Orig Reward | ΔReward | ΔSR pp | ΔL ms | ΔSLE_train | A | B | C | D | E | Qualifies |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 1001-1500 | 0.5790 | 0.5940 | -0.0150 | -3.40 | 5.83 | -0.0285 | False | False | False | False | False | False |
| 1501-2000 | 0.6059 | 0.6083 | -0.0025 | -2.40 | 1.52 | -0.0177 | False | False | False | False | False | False |
| 2001-2500 | 0.6286 | 0.6234 | 0.0052 | -3.20 | -3.04 | -0.0181 | False | False | False | False | False | False |
| 2501-3000 | 0.6432 | 0.6237 | 0.0195 | 0.60 | -7.94 | 0.0129 | True | False | True | True | True | True |
| 3001-3500 | 0.6517 | 0.6422 | 0.0095 | -0.20 | -3.32 | 0.0024 | True | False | False | False | False | True |
| 3501-4000 | 0.6580 | 0.6526 | 0.0054 | 1.60 | -0.29 | 0.0117 | True | False | False | True | True | True |
| 4001-4500 | 0.6559 | 0.6545 | 0.0014 | -2.60 | -3.65 | -0.0145 | False | False | False | False | False | False |
| 4501-5000 | 0.6716 | 0.6717 | -0.0000 | -3.20 | 0.29 | -0.0234 | False | False | False | False | False | False |
| 5001-5500 | 0.6714 | 0.6743 | -0.0028 | -2.20 | 1.58 | -0.0177 | False | False | False | False | False | False |
| 5501-6000 | 0.6736 | 0.6730 | 0.0007 | 1.00 | 0.95 | 0.0061 | False | False | False | True | False | True |

- Condition F: satisfied=True; qualifying windows=['2501-3000', '3001-3500', '3501-4000', '5501-6000']; adjacent pairs=[['2501-3000', '3001-3500'], ['3001-3500', '3501-4000']]

## Rules used (pre-registered)

- A reward: ΔAvgReward ≥ +0.005, ΔSR ≥ -2.0 pp, ΔL_succ ≤ +3.0 ms.
- B SR: ΔSR ≥ +2.0 pp, ΔAvgReward ≥ -0.010, ΔL_succ ≤ +5.0 ms.
- C latency: ΔL_succ ≤ -5.0 ms, ΔSR ≥ -1.0 pp, ΔAvgReward ≥ -0.005.
- D joint: ΔSLE_train ≥ +0.005 (auxiliary training proxy only), ΔAvgReward ≥ -0.010, ΔSR ≥ -2.0 pp.
- E both-sync: SR > Original, L_succ < Original, AvgReward ≥ Original.
- F mid-learning: at least two adjacent non-overlapping 500-ep windows in 1001–6000 each satisfy any A–E vs Original same window; no single isolated peak.

## Final judgement & basis

满足触发条件，按规则进入 Dev-300 C1 筛选与 Val-Seen 完整闭环测试。
These pre-registered rules are a resource-saving filter for closed-loop evaluation, not a statistical superiority test; all training results including non-triggered groups are fully retained and reported.
