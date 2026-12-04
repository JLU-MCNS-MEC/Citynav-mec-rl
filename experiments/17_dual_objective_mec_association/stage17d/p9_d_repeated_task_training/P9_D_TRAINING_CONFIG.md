# P9-D configuration

- Train: 1000 tasks selected by map x distance-quartile stratification from
  Train-4000; 4 shuffled rounds; same set per round; 4000 episodes.
- Dev-300 evaluation disabled during training; no best-on-Dev.
- State 129, actions 10, seed42, P4 experts frozen.
- DQN: 5-step Double DQN, target sync every 200 updates, update every 4 steps,
  LR 1e-4→3e-5, epsilon 1→0.05 over 4000.
- SAC: discrete double critic, alpha3e-4 clamp[1e-5,1e-3], update every4,
  LR3e-4→1e-4.
- Checkpoints every100; independent stage_500/1000/... copies; history-SR,
  replay, RNG, round/order recovered.
- DQN and SAC share the same 1000 tasks and round orders.
