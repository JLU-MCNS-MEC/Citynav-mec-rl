# P9-C3 training configuration

DQN/PPO/SAC, 4000 episodes, seed42, same 4000 Train tasks/order and Dev-300,
same P4 experts/environment/constraints. State 129 (S0 + D/10000 + SR_hist).
DQN 5-step Double DQN, target sync every 200 gradient updates, update every 4
valid steps; PPO GAE .99, entropy .001, rollout2048/minibatch128/4 epochs/
clip.2/target KL.02; SAC alpha3e-4 range[1e-5,1e-3], dynamic target entropy,
every-4-step updates. Checkpoints every100 episodes and at500, including the
100-entry historical success queue and reward state.
