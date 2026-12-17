# K8-A 3000-Episode Milestone Report (2026-12-17 16:30 UTC+8)

Five algorithms training concurrently (GPU0 DQN; GPU1 SAC+DDPG; GPU2 TD3+PPO). DQN/SAC/TD3 completed 6 blocks / 6 eta updates (latest at ep3000); DDPG/PPO completed 3 blocks / 3 eta updates (ep1500).

## DQN/SAC/TD3: block1 (1-500) -> block6 (2501-3000)

| Algo | SR b1->b6 | D_avg ms | SR-weighted E2E ms | success D/single-step ms | failure D/single-step ms | failure mean steps | failure types (b6) | K8-A fixed ref (b6) | eta_before(ep3000) -> eta_next |
|---|---|---|---|---|---|---|---|---|---|
| DQN | 46.2% -> 49.0% | 12928 -> 12039 | 27983 -> 24569 | 7894/179.7 -> 7308/170.6 | 17251/183.9 -> 16584/176.0 | 93.8 -> 94.3 | OOB179/premat38/stepcap38 | 0.0026 | 22678.4 -> 24569.4 |
| SAC | 41.6% -> 41.2% | 11266 -> 7785 | 27081 -> 18897 | 6402/166.8 -> 4970/137.5 | 14730/176.4 -> 9758/136.8 | 83.5 -> 71.3 | OOB257/premat32/stepcap5 | 0.0314 | 16769.1 -> 18896.5 |
| TD3 | 46.6% -> 37.0% | 12292 -> 8241 | 26379 -> 22273 | 7546/178.3 -> 5168/142.6 | 16435/181.3 -> 10046/153.1 | 90.7 -> 65.6 | OOB275/premat38/stepcap2 | 0.0126 | 20960.5 -> 22272.9 |

## DDPG/PPO: first block (1-500) -> block3 (1001-1500)

| Algo | SR b1->b3 | D_avg ms | SR-weighted E2E ms | success D/single-step ms | failure D/single-step ms | failure mean steps | failure types (b3) | K8-A fixed ref (b3) | eta_before(ep1500) -> eta_next |
|---|---|---|---|---|---|---|---|---|---|
| DDPG | 47.6% -> 53.2% | 12119 -> 11153 | 25459 -> 20964 | 7820/179.8 -> 7152/163.7 | 16024/182.8 -> 15701/168.0 | 87.7 -> 93.5 | OOB155/stepcap43/premat36 | 0.0268 | 21769.3 -> 20963.7 |
| PPO | 45.2% -> 48.2% | 12245 -> 10882 | 27092 -> 22577 | 7286/179.9 -> 7175/174.9 | 16336/181.7 -> 14331/177.1 | 89.9 -> 80.9 | OOB207/premat29/stepcap23 | 0.0146 | 21678.4 -> 22576.8 |

- All eta updates exact `D_avg_k/SR_k`, no warnings/clipping.
- Fast-failure trend to block6: OOB dominates all failures; SAC/TD3 failure steps fall substantially (SAC 83.5->71.3, TD3 90.7->65.6) alongside falling failure D/single-step and success D/single-step; SAC/TD3 SR has declined from early levels (TD3 block6 SR 37.0%, SAC 41.2% vs block1 46.6%/41.6%), while DQN remains ~49-52% and DDPG/PPO ~48-53%. Full first500-vs-last500 and K7-D comparison deferred to 5000-episode completion.
