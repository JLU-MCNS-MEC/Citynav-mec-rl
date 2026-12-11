# P9-G 1000-task DRL + fixed policies: 2498-task Val-Seen closed-loop evaluation

Protocol: G1-E agents (1000 tasks, 6000 episodes, gated reward
`G = S·[0.01 + 0.99·(1 − D/80000)]`, failure = 0); fixed policies use the
same expert pool (`stage14r`).  `mean_reward` = mean episode return of the
gated reward over the 2498 tasks; `SR-weighted E2E` = total cumulative delay
/ number of successful episodes.  The final checkpoint per DRL algorithm was
chosen on the held-out Dev-300 set (disjoint from the 1000 training tasks and
from Val-Seen), not simply the last one.

## Dev-300 checkpoint selection

| Algorithm | selected ckpt | dev SR | dev mean_reward | dev SR-weighted E2E (ms) |
|---|---|---:|---:|---:|
| DQN | ep5500 | 53.33% | 0.4784 | 25146 |
| SAC | ep4500 | 55.33% | 0.4894 | 26014 |
| PPO | ep4000 | 52.33% | 0.4659 | 27213 |
| TD3 | ep4000 | 50.67% | 0.4685 | 18743 |
| DDPG | ep6000 | 54.00% | 0.4818 | 24298 |

## Final results (2498 Val-Seen tasks, sorted by mean reward)

| Method | ckpt | mean_reward | SR | OSR | SPL | NE (m) | E2E all (ms) | E2E success (ms) | SR-weighted E2E (ms) | P50 (ms) | P95 (ms) | Regret (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| weighted05 | fixed | **0.5351** | 57.25% | **59.25%** | 49.59% | 76.56 | 8441 | 5277 | 14745 | 6433 | 22415 | 13.29 |
| max_quality | fixed | 0.5317 | **58.33%** | 59.09% | **50.76%** | 76.85 | 11114 | 7140 | 19055 | 8343 | 30788 | 49.79 |
| DDPG | ep6000 | 0.4891 | 55.00% | 56.65% | 48.10% | 80.49 | 13870 | 8947 | 25216 | 11238 | 37304 | 91.23 |
| SAC | ep4500 | 0.4891 | 55.24% | 56.85% | 48.30% | 79.62 | 14545 | 9271 | 26328 | 11325 | 40588 | 96.61 |
| PPO | ep4000 | 0.4776 | 53.68% | 57.89% | 47.06% | 76.15 | 14429 | 8918 | 26878 | 10779 | 40010 | 88.15 |
| DQN | ep5500 | 0.4772 | 53.64% | 55.48% | 47.30% | 82.04 | 13835 | 8926 | 25791 | 11351 | 36731 | 90.07 |
| min_latency | fixed | 0.4569 | 48.24% | 50.44% | 43.45% | 84.84 | **6429** | 4266 | **13327** | 5219 | 18374 | 0.00 |
| TD3 | ep4000 | 0.4396 | 47.56% | 49.36% | 43.47% | 85.06 | 9982 | 6111 | 20990 | 7906 | 27882 | 53.92 |

## Observations

- **Best average reward: `weighted05` (0.5351)** — 0.5·normalized quality +
  0.5·(1 − normalized latency) beats both pure policies and every DRL agent.
  It gives up 1.08pp SR versus `max_quality` but cuts cumulative delay from
  11114 ms to 8441 ms.
- **Best SR / SPL: `max_quality`** (58.33% / 50.76%), at a higher delay.
- **Lowest delay: `min_latency`** (6429 ms all; 4266 ms successful), but only
  48.24% SR and 0.4569 reward.
- **All five DRL agents are below the two best fixed policies.** DDPG and SAC
  are effectively tied (0.4891, SR 55.0–55.2%); PPO and DQN follow (0.4776 /
  0.4772); TD3 is the delay-leaning outlier (47.56% SR, 9982 ms, 0.4396).
  DRL does beat `min_latency` by 3.2–3.7pp reward.
- The reward ranking is consistent with the training objective: `max_quality`
  and `weighted05` combine high success with moderate delay, while DRL
  policies pay 3–5 s more cumulative delay for 2–5pp less SR.
