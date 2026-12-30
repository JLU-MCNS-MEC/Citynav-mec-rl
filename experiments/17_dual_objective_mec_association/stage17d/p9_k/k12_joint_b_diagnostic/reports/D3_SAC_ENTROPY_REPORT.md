# Diagnostic-3: SAC Hybrid Action, Entropy/Temperature Mechanism and Probability-Density Audit

- Time: 2026-12-30 23:09:06 (Beijing)
- Sources: K12-B SAC-Original updates.jsonl (71,998 updates), checkpoint Ep500–4000 replay/policy/critics read-only; K12-A SAC-S3 control updates/history.

## K12-Joint-B SAC-Original temperature/entropy

- updates=71998; alpha initial=0.00029991, min=0.000296846, max=0.001, final=0.001; config bounds [1e-05,0.001].
- clamp_high=56205/71998 (78.06%), clamp_low=0 (0.00%); first high-alpha (>=0.999 max) episode=365, first clamp_high episode=365, longest consecutive high-alpha updates=50133 (ep 1330–4000), fraction high after first high=0.84716561412938, first episode after which >=95% updates high=1039.
- entropy mean=1.0291 (first=5.1276, last=0.9454); target mean=1.8427; gap mean=-0.8136; mec/power/bw entropy means=0.4554/0.4486/0.1251; |Q1-Q2| mean=0.00468; loss_pi mean=-1.33930, loss_q mean=0.00267; temp gradient positive frac=0.089, negative frac=0.911.

## K12-Joint-A SAC-S3 temperature/entropy

- updates=70555; alpha initial=0.00029997, min=0.000297587, max=0.00260114, final=0.00257559; config bounds [1e-05,0.003].
- clamp_high=0/70555 (0.00%), clamp_low=0 (0.00%); first high-alpha (>=0.999 max) episode=None, first clamp_high episode=None, longest consecutive high-alpha updates=0 (ep None–None), fraction high after first high=None, first episode after which >=95% updates high=None.
- entropy mean=0.6810 (first=5.1672, last=1.1644); target mean=1.1057; gap mean=-0.4247; mec/power/bw entropy means=0.4416/0.4369/-0.1975; |Q1-Q2| mean=0.00503; loss_pi mean=-1.43717, loss_q mean=0.00478; temp gradient positive frac=0.349, negative frac=0.651.

## Offline probability-density coordinate audit (Ep4000 real replay actions/states)

- log_prob mean: A physical W/Hz=-15.4927, B B-unit MHz=-1.6772 (Δ=13.8155 = log(1e6)=13.8155), C normalized no scale=-2.9444 (Δ mean=12.5483, std=0.9650).
- Scale terms: mean -log(sp)=2.5903, -log(sb)=-15.1386; selected-MEC total scale bias range=[-12.612,30.224], std=0.965; across feasible MECs per state mean within-state range=1.258.
- Formal proxy entropy mean=0.8304, target=1.8428, gap=-1.0123; physical coordinate entropy (with log scales) mean=13.3788; physical target with same scales gap mean=-1.0123; log-scale gap mean=12.5483.
- Actor objective on identical stored actions: A=-1.40254, B=-1.38872 (Δ=0.01382), C=-1.38999 (Δ=0.01255).
- Temperature loss formal grad mean=-1.01232 (increase_alpha); physical-consistent target grad=-1.01232 (increase_alpha); Bellman/actor value shift B vs A α·log(1e6)=0.01382; C vs A mean α(−logsp−logsb)=0.01255.

## Random vs deterministic SAC actions (offline, real replay states; no navigation rollout)

| Ep | Variant | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | Uplink ms | Service ms | Feasible rate | Mean Qmin |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | A_random_MEC_random_resource | 0.1465 | 8.291 | 0.177 | 0.328 | 94.52 | 106.91 | 1.000 | 0.8363 |
| 500 | B_deterministic_MEC_gaussian_mean_resource | 0.1502 | 8.575 | 0.073 | 0.257 | 87.55 | 99.63 | 1.000 | 0.8372 |
| 500 | C_sampled_MEC_deterministic_mean_resource | 0.1502 | 8.578 | 0.073 | 0.257 | 87.67 | 100.06 | 1.000 | 0.8368 |
| 500 | D_deterministic_MEC_random_resource | 0.1465 | 8.287 | 0.177 | 0.328 | 94.45 | 106.53 | 1.000 | 0.8367 |
| 500 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 70.09 | 82.17 | 1.000 | 0.8368 |

| 1000 | A_random_MEC_random_resource | 0.1420 | 8.149 | 0.153 | 0.282 | 87.77 | 103.42 | 1.000 | 1.2609 |
| 1000 | B_deterministic_MEC_gaussian_mean_resource | 0.1463 | 8.564 | 0.046 | 0.099 | 77.41 | 92.67 | 1.000 | 1.2618 |
| 1000 | C_sampled_MEC_deterministic_mean_resource | 0.1463 | 8.570 | 0.046 | 0.101 | 79.26 | 94.92 | 1.000 | 1.2614 |
| 1000 | D_deterministic_MEC_random_resource | 0.1420 | 8.142 | 0.153 | 0.282 | 85.79 | 101.04 | 1.000 | 1.2614 |
| 1000 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 62.46 | 77.71 | 1.000 | 1.2621 |

| 1500 | A_random_MEC_random_resource | 0.1322 | 7.226 | 0.134 | 0.176 | 113.56 | 131.83 | 1.000 | 1.4757 |
| 1500 | B_deterministic_MEC_gaussian_mean_resource | 0.1344 | 7.441 | 0.033 | 0.053 | 105.16 | 123.64 | 1.000 | 1.4768 |
| 1500 | C_sampled_MEC_deterministic_mean_resource | 0.1344 | 7.436 | 0.033 | 0.053 | 105.48 | 123.75 | 1.000 | 1.4763 |
| 1500 | D_deterministic_MEC_random_resource | 0.1322 | 7.230 | 0.134 | 0.176 | 113.20 | 131.68 | 1.000 | 1.4762 |
| 1500 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 70.83 | 89.31 | 1.000 | 1.4751 |

| 2000 | A_random_MEC_random_resource | 0.1174 | 7.017 | 0.084 | 0.192 | 126.27 | 140.14 | 1.000 | 1.5546 |
| 2000 | B_deterministic_MEC_gaussian_mean_resource | 0.1163 | 7.136 | 0.025 | 0.124 | 120.15 | 133.83 | 1.000 | 1.5556 |
| 2000 | C_sampled_MEC_deterministic_mean_resource | 0.1163 | 7.135 | 0.025 | 0.124 | 119.95 | 133.82 | 1.000 | 1.5551 |
| 2000 | D_deterministic_MEC_random_resource | 0.1174 | 7.017 | 0.084 | 0.192 | 126.46 | 140.14 | 1.000 | 1.5551 |
| 2000 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 72.74 | 86.42 | 1.000 | 1.5519 |

| 2500 | A_random_MEC_random_resource | 0.1262 | 7.703 | 0.146 | 0.319 | 108.61 | 124.72 | 1.000 | 1.5570 |
| 2500 | B_deterministic_MEC_gaussian_mean_resource | 0.1264 | 7.909 | 0.105 | 0.278 | 102.80 | 118.98 | 1.000 | 1.5579 |
| 2500 | C_sampled_MEC_deterministic_mean_resource | 0.1264 | 7.908 | 0.105 | 0.278 | 102.44 | 118.55 | 1.000 | 1.5576 |
| 2500 | D_deterministic_MEC_random_resource | 0.1262 | 7.704 | 0.146 | 0.320 | 108.98 | 125.16 | 1.000 | 1.5573 |
| 2500 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 70.58 | 86.76 | 1.000 | 1.5546 |

| 3000 | A_random_MEC_random_resource | 0.1329 | 7.393 | 0.144 | 0.256 | 113.32 | 128.16 | 1.000 | 1.4395 |
| 3000 | B_deterministic_MEC_gaussian_mean_resource | 0.1343 | 7.522 | 0.074 | 0.211 | 107.88 | 122.63 | 1.000 | 1.4403 |
| 3000 | C_sampled_MEC_deterministic_mean_resource | 0.1343 | 7.520 | 0.074 | 0.211 | 108.08 | 122.93 | 1.000 | 1.4400 |
| 3000 | D_deterministic_MEC_random_resource | 0.1329 | 7.395 | 0.144 | 0.255 | 113.12 | 127.87 | 1.000 | 1.4398 |
| 3000 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 70.36 | 85.11 | 1.000 | 1.4384 |

| 3500 | A_random_MEC_random_resource | 0.1257 | 7.557 | 0.115 | 0.312 | 118.19 | 133.00 | 1.000 | 1.4181 |
| 3500 | B_deterministic_MEC_gaussian_mean_resource | 0.1259 | 7.726 | 0.059 | 0.283 | 113.51 | 128.20 | 1.000 | 1.4190 |
| 3500 | C_sampled_MEC_deterministic_mean_resource | 0.1259 | 7.723 | 0.059 | 0.284 | 113.21 | 128.01 | 1.000 | 1.4186 |
| 3500 | D_deterministic_MEC_random_resource | 0.1257 | 7.560 | 0.115 | 0.311 | 118.50 | 133.19 | 1.000 | 1.4185 |
| 3500 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 71.83 | 86.51 | 1.000 | 1.4153 |

| 4000 | A_random_MEC_random_resource | 0.1457 | 6.760 | 0.230 | 0.227 | 119.02 | 135.26 | 1.000 | 1.3912 |
| 4000 | B_deterministic_MEC_gaussian_mean_resource | 0.1495 | 6.863 | 0.152 | 0.165 | 113.78 | 130.03 | 1.000 | 1.3922 |
| 4000 | C_sampled_MEC_deterministic_mean_resource | 0.1495 | 6.865 | 0.152 | 0.166 | 113.87 | 130.11 | 1.000 | 1.3918 |
| 4000 | D_deterministic_MEC_random_resource | 0.1457 | 6.757 | 0.230 | 0.227 | 118.91 | 135.15 | 1.000 | 1.3916 |
| 4000 | E_deterministic_MEC_min_latency_feasible_resource | 0.2000 | 10.000 | 1.000 | 1.000 | 66.33 | 82.58 | 1.000 | 1.3888 |

