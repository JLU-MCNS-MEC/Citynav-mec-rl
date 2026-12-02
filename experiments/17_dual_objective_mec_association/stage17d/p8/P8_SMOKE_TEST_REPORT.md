# P8 smoke-test report

Each algorithm ran 40 episodes (except DQN 40, PPO 40) with the P8 reward and
S0; Dev-300 evaluation was disabled for the short smoke. All metrics below
were finite.

| Algorithm | Episodes | First update | Result |
|---|---:|---:|---|
| DQN | 40 | warmup reached | loss/grad applied, finite |
| PPO | 40 | ep33 (rollout ≥2048) | policy/value update, finite |
| DDPG | 40 | ep38 | critic/actor update, finite |
| TD3 | 40 | ep38 | twin-critic update, finite |
| SAC | 40 | ep37 | critic/actor/temperature update, finite |

Reward unit tests (`scripts/test_reward_p8.py`) PASS:
- non-terminal `r=-0.2 D_coll/10000`;
- successful terminal adds +1;
- failure terminal adds nothing;
- one-step success, no-service terminal and full-episode telescoping checked.

Full checkpoint/resume test is still required before/at the first 500 check;
last.pt is written every 100 episodes and contains policy, optimizers, replay,
RNG, task pointer and PPO rollout. No NaN/Inf/OOM observed.
