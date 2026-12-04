# P9-E training configuration

- coverage_m=300, all other env fields identical to default.json.
- Train-1000 and four round orders copied from P9-D with identical SHA256.
- DQN/SAC 4000 episodes, 129-d state, seed42, no Dev during training.
- DQN: 5-step Double, update every4, target every200, LR/epsilon P9 schedule.
- SAC: entropy-fixed temperature alpha init0.01, max0.02 (the P9-D correction),
  discrete double critic, update every4; all other SAC settings unchanged.
- Checkpoints every100 and stage copies every500; history-SR window in ckpt.
