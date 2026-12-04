# P9-D progress

- C3 stopped: DQN/PPO/SAC completed; DDPG stopped at ep1800 checkpoint1800;
  TD3 stopped at ep500 checkpoint500. DDPG post-checkpoint rows trimmed to1800
  with backup; no C3 training process remains.
- C3 actual latency weight was 0.3 (confirmed from all effective_configs).
- Train-1000 selected: 24 maps, distance mean 191.29 m (Train-4000 191.5 m),
  manifest and four round orders saved with SHA256.
- DQN/SAC smokes passed at weight1.0; formal DQN and SAC started 21:34.
- Reporting: continuous MA100, round boundaries at 1000/2000/3000, 500
  trend reports and 1000 paired-task reports. Dev-300 is off during training.
