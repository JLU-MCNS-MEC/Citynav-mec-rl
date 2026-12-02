# P8 training configuration

| Param | DQN | DDPG | TD3 | SAC | PPO |
|---|---:|---:|---:|---:|---:|
| State dim | 127 | 127 | 127 | 127 | 127 |
| Actions | 10 | 10 | 10 | 10 | 10 |
| Episodes | 4000 | 4000 | 4000 | 4000 | 4000 |
| LR initial | 1e-4 | 3e-4 | 3e-4 | 3e-4 | 3e-4 |
| LR final | 3e-5 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| Exploration | ε 1→0.05 | ε 1→0.05 | ε 1→0.05 | stochastic | stochastic |

DQN uses 5-step Double DQN; PPO uses 2,048-step rollout, GAE 0.95, minibatch
128, 4 epochs, clip 0.2, entropy 0.01, target KL 0.02. DDPG/TD3 use the
audited discrete actor adaptation (masked softmax over node logits, critic on
node values); they are not native continuous-action versions. SAC keeps
automatic temperature; target entropy = -0.5 log 10. All use γ=1, seed 42,
same 4,000 train order, Dev-300 every 500 episodes.
