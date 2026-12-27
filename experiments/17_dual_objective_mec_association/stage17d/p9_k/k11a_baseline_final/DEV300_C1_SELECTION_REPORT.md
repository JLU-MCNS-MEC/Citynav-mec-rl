# K11-A-Baseline-Final Dev-300 C1 Selection Report

- Generated (Beijing): 2026-12-27 22:31:17
- Scope: 4 algorithms x 11 candidate episodes = 44 candidates x 300 fixed Dev-300 tasks = **13200 tasks**.
- Checkpoints: Episodes 1000–5000 from historical K11-A-NetDepth-FixedLR stage checkpoints (read-only, metadata/SHA verified); Episodes 5500 and 6000 from new strict-resume Baseline-Final stage checkpoints.
- Evaluation protocol: deterministic closed-loop, exact original K11-A state (159-d), frozen stage14r experts/predictors, original K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)`; continuous 300-task run per checkpoint; no sharding, no online learning, no predictor/replay updates.
- Deterministic modes: DDQN epsilon off; DDPG/TD3 exploration noise off; SAC original K11-A deterministic evaluate path (`updates_p9.act_p9 -> train17c.act_policy(explore=False)`).
- No historical two-layer Dev-300 results were reused; all 44 candidates were newly evaluated. No Val-Seen data used for selection. SLE is auxiliary only and not a selection criterion.

## C1 selection rule
`J_C1(a,k) = (1/300) * sum_{i=1}^{300} G_i(a,k)`, select `argmax_k J_C1` using unrounded full precision.
Tie-break order: 1) higher SR; 2) lower successful mean single-step latency (ms); 3) lower checkpoint episode; 4) fixed historical algorithm order.

## Selected checkpoints (4)
| Algorithm | Model | Episode | J_C1 AvgReward | SR | Success L (ms) | Success C (ms) | SLE (aux) | Checkpoint SHA256 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DDQN | DDQN-NetDepth-FixedLR-C1 | 5500 | 0.6914508150 | 51.33% | 112.1849 | 5067.4563 | 0.383760 | `2756957aa0b9c0e736cabed3ed0ae3213fc028f6b2c7132ad12d85e4a38e961a` |
| DDPG | DDPG-NetDepth-FixedLR-C1 | 6000 | 0.7057366887 | 48.33% | 106.0271 | 4583.6695 | 0.368029 | `e41057fa57ce4c4c7a489b13f831b9c8ecb76e018cb1adac4666ac3f05272b60` |
| TD3 | TD3-NetDepth-FixedLR-C1 | 1000 | 0.6229209587 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | `83541e9d973a58182c2daf7412c4654320685706288615fc9fa4bc2e41a57e93` |
| SAC | SAC-NetDepth-FixedLR-C1 | 3000 | 0.7006047749 | 45.00% | 106.0475 | 3843.7295 | 0.342627 | `a71fae4138f00f86debb81736f1f4ce22fd311a893244ebb69f778c54f840782` |

## Audit summary
- All 44 candidates raw-row audit pass: **True**
- All candidates formal complete.json vs independent recompute max abs metric diff <= 1e-7: **True**
- Max reward formula abs error across all candidates: 7.772e-16
- All 44 candidates n_tasks=300, success+failure=300, unique/no missing task IDs: **True**

## All candidate results (J_C1 = Dev-300 AvgReward)
| Algorithm | Episode | J_C1 AvgReward | SR | Succ L (ms) | Succ C (ms) | SLE (aux) | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| DDQN | 1000 | 0.62024802 | 48.00% | 141.7992 | 6190.6614 | 0.326857 | no |
| DDQN | 1500 | 0.60409690 | 55.00% | 155.4001 | 6923.7964 | 0.357692 | no |
| DDQN | 2000 | 0.61462894 | 37.00% | 142.0875 | 4693.2734 | 0.251712 | no |
| DDQN | 2500 | 0.66376557 | 54.00% | 126.4161 | 5980.2202 | 0.386404 | no |
| DDQN | 3000 | 0.64681498 | 53.00% | 131.5987 | 5630.9053 | 0.373069 | no |
| DDQN | 3500 | 0.68353108 | 53.33% | 117.3016 | 5247.2187 | 0.392571 | no |
| DDQN | 4000 | 0.66861635 | 50.67% | 124.6356 | 4974.7990 | 0.364582 | no |
| DDQN | 4500 | 0.67016007 | 50.00% | 121.0954 | 5254.2416 | 0.363768 | no |
| DDQN | 5000 | 0.67369201 | 52.00% | 119.7919 | 5327.4834 | 0.379843 | no |
| DDQN | 5500 | 0.69145082 | 51.33% | 112.1849 | 5067.4563 | 0.383760 | YES |
| DDQN | 6000 | 0.69100830 | 54.67% | 114.9132 | 4825.5258 | 0.405323 | no |
| DDPG | 1000 | 0.68241812 | 44.33% | 116.0564 | 4349.3693 | 0.327567 | no |
| DDPG | 1500 | 0.69127583 | 51.33% | 115.1314 | 4842.4313 | 0.380357 | no |
| DDPG | 2000 | 0.65222619 | 51.67% | 130.3155 | 5789.7988 | 0.365175 | no |
| DDPG | 2500 | 0.61524108 | 54.33% | 149.4517 | 6826.8521 | 0.360629 | no |
| DDPG | 3000 | 0.64741764 | 43.67% | 132.3962 | 5338.3420 | 0.306587 | no |
| DDPG | 3500 | 0.65203495 | 46.33% | 133.0669 | 5460.0851 | 0.324611 | no |
| DDPG | 4000 | 0.65495426 | 53.00% | 134.7203 | 5886.5806 | 0.369346 | no |
| DDPG | 4500 | 0.68216962 | 52.33% | 119.5033 | 5268.6249 | 0.382618 | no |
| DDPG | 5000 | 0.70461663 | 49.67% | 105.8208 | 4725.9567 | 0.378412 | no |
| DDPG | 5500 | 0.69720795 | 51.67% | 111.4436 | 5206.9437 | 0.387113 | no |
| DDPG | 6000 | 0.70573669 | 48.33% | 106.0271 | 4583.6695 | 0.368029 | YES |
| TD3 | 1000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | YES |
| TD3 | 1500 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 2000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 2500 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 3000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 3500 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 4000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 4500 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 5000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 5500 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| TD3 | 6000 | 0.62292096 | 46.33% | 139.3585 | 5548.8428 | 0.318052 | no |
| SAC | 1000 | 0.65511574 | 38.67% | 122.2247 | 4118.6594 | 0.280331 | no |
| SAC | 1500 | 0.68158399 | 44.33% | 112.2812 | 3794.5514 | 0.331333 | no |
| SAC | 2000 | 0.69510513 | 43.67% | 107.1429 | 3807.0034 | 0.331399 | no |
| SAC | 2500 | 0.69412744 | 46.67% | 107.6054 | 4261.2547 | 0.353681 | no |
| SAC | 3000 | 0.70060477 | 45.00% | 106.0475 | 3843.7295 | 0.342627 | YES |
| SAC | 3500 | 0.68695304 | 47.67% | 112.0109 | 4141.5009 | 0.356535 | no |
| SAC | 4000 | 0.69011687 | 49.33% | 111.6398 | 4224.6383 | 0.369413 | no |
| SAC | 4500 | 0.69386121 | 49.33% | 108.0346 | 4246.4252 | 0.373415 | no |
| SAC | 5000 | 0.68598255 | 46.33% | 112.8350 | 4665.3797 | 0.345703 | no |
| SAC | 5500 | 0.68067027 | 46.67% | 114.2801 | 4594.1328 | 0.346673 | no |
| SAC | 6000 | 0.69836766 | 49.33% | 108.2570 | 4476.0224 | 0.373168 | no |

## Files
- `dev300_c1_all_candidates.csv`
- `dev300_c1_selected_checkpoints.csv`
- `checkpoint_selection_manifest.json`
- `dev300/checkpoint_selection_manifest.json`
- Dev-300 manifest SHA256: `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`
- Dev-300 task_ids SHA256: `177618dc50923d2fce93b6e693d8fdc6eb2addff706d22c040194d6f82b9983a`
