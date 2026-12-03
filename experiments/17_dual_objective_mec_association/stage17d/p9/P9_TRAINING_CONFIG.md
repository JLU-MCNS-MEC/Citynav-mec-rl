# P9 training configuration

Only DQN, PPO and SAC; DDPG/TD3 are not trained. S0 127-d, 10 discrete nodes,
same five frozen P4 experts, same 4,000 Train tasks/order and independent
Dev-300, seed 42, 4,000 episodes. Learning-rate schedules and DQN epsilon
follow the P8 4,000-episode schedule.

| Item | Value |
|---|---|
| DQN | 5-step Double DQN, Huber, batch from Stage17C, warmup then update every 4 valid env steps, target sync every 200 gradient updates |
| PPO | discrete, rollout 2048, minibatch 128, epochs 4, clip 0.2, GAE lambda 0.99, entropy 0.001, target KL 0.02 |
| SAC | discrete double critic, Huber, masked softmax, eta 0.5, alpha init 3e-4, range [1e-5, 1e-3], update every 4 steps |
| Gamma | 1.0 |
| Checkpoint | every 100 episodes; formal every 500; full RNG/replay/PPO buffer/task pointer/critic and target counters/alpha |

DQN target sync is counted by `critic_updates`, never by episode-end
`total_steps`. All updates reject non-finite loss/gradient and stop with a
diagnostic rather than masking values.
