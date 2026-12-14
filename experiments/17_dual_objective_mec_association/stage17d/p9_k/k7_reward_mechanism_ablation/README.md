# P9-K7: reward mechanism ablation

Six fresh DQN/SAC runs (5000 episodes each) on the fixed 159-d predictor state:

- **K7-A** fixed-scale reward `0.1S + 0.9(1 − D/80000)`
- **K7-B** success-terminal reward `S − 0.9D/80000`
- **K7-C** success-gated terminal reward `S·(0.1 + 0.9·max(0, 1−D/80000))`

K6-B (historical-SR weighted reward, 0.10/0.90, 159-d) is the untrained
control. No SR constraint, `mu=0`, random initialization, no K2/K5/K6 weights
or replay.

## Layout

- `scripts/rewards_k7.py` — three reward classes (unit-tested)
- `scripts/train_p9k7.py` — trainer (K6 algorithm/config, new reward wiring)
- `scripts/queue_k7.py` — dynamic six-run queue, A/B/C pinned to GPU 0/1/2
- `scripts/monitor_k7.py`, `scripts/trend_k7.py` — 30-min and 500-episode reports
- `configs/k7_runs.json` — run definitions
- `tests/test_k7_rewards.py` — reward identities and edge cases
- `reports/` — plan, reward spec, audit, config matrix, smoke, GPU, results
- `plots/` — final figures (generated after training)

K6 frozen-policy checkpoint diagnostics live in
`../k6_reward_weight_ablation/diagnostics/`.
