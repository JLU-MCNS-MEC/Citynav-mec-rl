# PPO-LR5-Fixed — Closed-loop Evaluation Decision Report

- Generated (Beijing): 2026-12-28 08:11:46
- Task: `K11-A-PPO-LR5-Fixed`; full 6000-episode training completed and integrity checked (continuous rows 1..6000).
- Original PPO reference: `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl` first 6000 (Episode 4501–5000 Reward 0.671659/SR 55.80%/L 123.877 ms; Episode 5501–6000 Reward 0.672952/SR 52.60%/L 122.500 ms).
- **Decision: qualifies = False** → C1: **NO**, Val-Seen: **NO**.
- Triggered conditions: none

## Last-500 / Last-1000 window comparison (Original PPO vs new)

| Window | Metric | Original | New | Delta | Relative |
|---|---|---:|---:|---:|---:|
| last500_5501_6000 | AvgReward | 0.6730 | 0.6519 | -0.0211 | -3.13% |
| last500_5501_6000 | SR (%) | 52.60 | 42.20 | -10.40 | -19.77% |
| last500_5501_6000 | L_success (ms) | 122.50 | 129.52 | 7.02 | 5.73% |
| last500_5501_6000 | C_success (ms) | 5757.03 | 5270.43 | -486.60 | -8.45% |
| last500_5501_6000 | SLE_train (aux) | 0.3810 | 0.2990 | -0.0820 | -21.52% |
| last500_5501_6000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=False, E_both_sync=False |
| last1000_5001_6000 | AvgReward | 0.6736 | 0.6506 | -0.0230 | -3.42% |
| last1000_5001_6000 | SR (%) | 53.00 | 43.40 | -9.60 | -18.11% |
| last1000_5001_6000 | L_success (ms) | 122.67 | 131.21 | 8.54 | 6.96% |
| last1000_5001_6000 | C_success (ms) | 5682.83 | 5331.75 | -351.08 | -6.18% |
| last1000_5001_6000 | SLE_train (aux) | 0.3837 | 0.3059 | -0.0778 | -20.29% |
| last1000_5001_6000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=False, E_both_sync=False |
| reference_last500_4501_5000 | AvgReward | 0.6717 | 0.6460 | -0.0256 | -3.82% |
| reference_last500_4501_5000 | SR (%) | 55.80 | 46.20 | -9.60 | -17.20% |
| reference_last500_4501_5000 | L_success (ms) | 123.88 | 133.76 | 9.89 | 7.98% |
| reference_last500_4501_5000 | C_success (ms) | 5902.29 | 5697.17 | -205.12 | -3.48% |
| reference_last500_4501_5000 | SLE_train (aux) | 0.4025 | 0.3230 | -0.0795 | -19.76% |
| reference_last500_4501_5000 | Conditions A–E | — | — | — | A_reward=False, B_sr=False, C_latency=False, D_joint_sle_train=False, E_both_sync=False |

## Condition F mid-learning windows (1001–6000, non-overlapping 500-ep)

| Window | New Reward | Orig Reward | ΔReward | ΔSR pp | ΔL ms | ΔSLE_train | A | B | C | D | E | Qualifies |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 1001-1500 | 0.5735 | 0.5940 | -0.0205 | -5.20 | 9.55 | -0.0438 | False | False | False | False | False | False |
| 1501-2000 | 0.5937 | 0.6083 | -0.0147 | -4.40 | 7.93 | -0.0380 | False | False | False | False | False | False |
| 2001-2500 | 0.6122 | 0.6234 | -0.0112 | -4.20 | 5.27 | -0.0345 | False | False | False | False | False | False |
| 2501-3000 | 0.6150 | 0.6237 | -0.0087 | -8.40 | 2.64 | -0.0597 | False | False | False | False | False | False |
| 3001-3500 | 0.6333 | 0.6422 | -0.0089 | -5.80 | 1.63 | -0.0420 | False | False | False | False | False | False |
| 3501-4000 | 0.6344 | 0.6526 | -0.0182 | -4.20 | 10.35 | -0.0406 | False | False | False | False | False | False |
| 4001-4500 | 0.6321 | 0.6545 | -0.0224 | -5.80 | 9.76 | -0.0505 | False | False | False | False | False | False |
| 4501-5000 | 0.6460 | 0.6717 | -0.0256 | -9.60 | 9.89 | -0.0795 | False | False | False | False | False | False |
| 5001-5500 | 0.6493 | 0.6743 | -0.0250 | -8.80 | 9.98 | -0.0737 | False | False | False | False | False | False |
| 5501-6000 | 0.6519 | 0.6730 | -0.0211 | -10.40 | 7.02 | -0.0820 | False | False | False | False | False | False |

- Condition F: satisfied=False; qualifying windows=[]; adjacent pairs=[]

## Rules used (pre-registered)

- A reward: ΔAvgReward ≥ +0.005, ΔSR ≥ -2.0 pp, ΔL_succ ≤ +3.0 ms.
- B SR: ΔSR ≥ +2.0 pp, ΔAvgReward ≥ -0.010, ΔL_succ ≤ +5.0 ms.
- C latency: ΔL_succ ≤ -5.0 ms, ΔSR ≥ -1.0 pp, ΔAvgReward ≥ -0.005.
- D joint: ΔSLE_train ≥ +0.005 (auxiliary training proxy only), ΔAvgReward ≥ -0.010, ΔSR ≥ -2.0 pp.
- E both-sync: SR > Original, L_succ < Original, AvgReward ≥ Original.
- F mid-learning: at least two adjacent non-overlapping 500-ep windows in 1001–6000 each satisfy any A–E vs Original same window; no single isolated peak.

## Final judgement & basis

未满足任何触发条件，按规则不进入 C1 / Val-Seen；完整保留训练日志、checkpoint 与分析结果，不作隐藏或删除。
These pre-registered rules are a resource-saving filter for closed-loop evaluation, not a statistical superiority test; all training results including non-triggered groups are fully retained and reported.
