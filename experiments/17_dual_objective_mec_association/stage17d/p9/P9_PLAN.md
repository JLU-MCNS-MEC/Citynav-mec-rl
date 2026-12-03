# Stage 17D-P9 plan

P9 tests whether DQN/PPO/SAC can learn MEC service-latency differences while
preserving navigation success, after fixing inherited implementation bugs.

Stages: audit actual P8/P6/P7 code → P9 reward + baseline recalculation →
isolated update implementations → unit/mask/n-step/GAE/alpha/target-sync
tests → 40-episode smoke exercises for DQN/PPO/SAC → actual resume tests →
3×4,000 formal training (2-way parallel, third auto-scheduled) → per-500 and
per-30-minute reports → synthesis.

S0, tasks, experts, environment and constraints are unchanged. P7/P8 code and
results are not modified. No DDPG/TD3 or expert-scoring experiment is run.
