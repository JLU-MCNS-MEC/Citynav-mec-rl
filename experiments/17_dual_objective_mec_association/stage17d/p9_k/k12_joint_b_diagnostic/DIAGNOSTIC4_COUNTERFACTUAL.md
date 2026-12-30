# Diagnostic-4: Six-Algorithm Same-State Resource Counterfactual and Latency Regret Decomposition

- Time: 2026-12-30 23:14:53 (Beijing)
- Source: real K12-B steps.jsonl.gz decisions (PPO/DDPG/TD3 Ep1–4000 from K12-A prefix logs; Ep4001–6000 from K12-B continuation logs); fixed original MEC/state/channel/distance/inference/payload/energy, only changing P and B. No closed-loop tests; no new SR/SLE/reward.
- Case5 equals Case4 (Pmax,Bmax) because service latency strictly decreases with P/B and feasible set is upward-closed; explicitly noted.
- Improvement/decomposition use common feasible samples; infeasible configurations excluded from feasible means; counts/coverage reported in CSV.

## DQN (Ep1-4000) n_steps=269524
- Cases: Case0_original n_feas=269524 Lmean=190.35ms improve(common n=269524)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=269524 Lmean=178.29ms improve(common n=269524)=12.06ms; Case2_max_power_only n_feas=269524 Lmean=164.45ms improve(common n=269524)=25.90ms; Case3_max_bandwidth_only n_feas=269524 Lmean=116.16ms improve(common n=269524)=74.19ms; Case4_both_max n_feas=269524 Lmean=96.59ms improve(common n=269524)=93.76ms; Case5_feasible_min_immediate_latency_same_mec n_feas=269524 Lmean=96.59ms improve(common n=269524)=93.76ms
- Decomposition (common feasible n=269524): total=93.765ms, power=22.737ms (0.242), bandwidth=71.028ms (0.758), sum_identity_max_err=5.684e-14, interaction=6.324ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## DDQN (Ep1-4000) n_steps=272010
- Cases: Case0_original n_feas=272010 Lmean=176.61ms improve(common n=272010)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=272010 Lmean=176.86ms improve(common n=272010)=-0.25ms; Case2_max_power_only n_feas=272010 Lmean=151.89ms improve(common n=272010)=24.71ms; Case3_max_bandwidth_only n_feas=272010 Lmean=115.11ms improve(common n=272010)=61.50ms; Case4_both_max n_feas=272010 Lmean=95.91ms improve(common n=272010)=80.69ms; Case5_feasible_min_immediate_latency_same_mec n_feas=272010 Lmean=95.91ms improve(common n=272010)=80.69ms
- Decomposition (common feasible n=272010): total=80.694ms, power=21.957ms (0.272), bandwidth=58.738ms (0.728), sum_identity_max_err=5.684e-14, interaction=5.516ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## SAC (Ep1-4000) n_steps=289990
- Cases: Case0_original n_feas=289990 Lmean=122.63ms improve(common n=289990)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=289990 Lmean=153.24ms improve(common n=289990)=-30.61ms; Case2_max_power_only n_feas=289990 Lmean=109.52ms improve(common n=289990)=13.11ms; Case3_max_bandwidth_only n_feas=289990 Lmean=95.09ms improve(common n=289990)=27.54ms; Case4_both_max n_feas=289990 Lmean=84.18ms improve(common n=289990)=38.45ms; Case5_feasible_min_immediate_latency_same_mec n_feas=289990 Lmean=84.18ms improve(common n=289990)=38.45ms
- Decomposition (common feasible n=289990): total=38.454ms, power=12.013ms (0.312), bandwidth=26.441ms (0.688), sum_identity_max_err=5.684e-14, interaction=2.201ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## PPO (Ep1-4000) n_steps=270108
- Cases: Case0_original n_feas=270108 Lmean=117.73ms improve(common n=270108)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=270108 Lmean=167.98ms improve(common n=270108)=-50.25ms; Case2_max_power_only n_feas=270108 Lmean=107.11ms improve(common n=270108)=10.62ms; Case3_max_bandwidth_only n_feas=270108 Lmean=100.29ms improve(common n=270108)=17.45ms; Case4_both_max n_feas=270108 Lmean=90.83ms improve(common n=270108)=26.90ms; Case5_feasible_min_immediate_latency_same_mec n_feas=270108 Lmean=90.83ms improve(common n=270108)=26.90ms
- Decomposition (common feasible n=270108): total=26.900ms, power=10.039ms (0.373), bandwidth=16.861ms (0.627), sum_identity_max_err=5.684e-14, interaction=1.170ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## PPO (Ep4001-6000) n_steps=135352
- Cases: Case0_original n_feas=135352 Lmean=92.37ms improve(common n=135352)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=135352 Lmean=151.61ms improve(common n=135352)=-59.24ms; Case2_max_power_only n_feas=135352 Lmean=88.33ms improve(common n=135352)=4.04ms; Case3_max_bandwidth_only n_feas=135352 Lmean=85.45ms improve(common n=135352)=6.92ms; Case4_both_max n_feas=135352 Lmean=81.63ms improve(common n=135352)=10.74ms; Case5_feasible_min_immediate_latency_same_mec n_feas=135352 Lmean=81.63ms improve(common n=135352)=10.74ms
- Decomposition (common feasible n=135352): total=10.743ms, power=3.932ms (0.366), bandwidth=6.811ms (0.634), sum_identity_max_err=2.842e-14, interaction=0.219ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## DDPG (Ep1-4000) n_steps=276362
- Cases: Case0_original n_feas=276362 Lmean=122.12ms improve(common n=276362)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=276362 Lmean=160.13ms improve(common n=276362)=-38.01ms; Case2_max_power_only n_feas=276362 Lmean=109.67ms improve(common n=276362)=12.45ms; Case3_max_bandwidth_only n_feas=276362 Lmean=96.46ms improve(common n=276362)=25.66ms; Case4_both_max n_feas=276362 Lmean=86.24ms improve(common n=276362)=35.87ms; Case5_feasible_min_immediate_latency_same_mec n_feas=276362 Lmean=86.24ms improve(common n=276362)=35.87ms
- Decomposition (common feasible n=276362): total=35.875ms, power=11.331ms (0.316), bandwidth=24.543ms (0.684), sum_identity_max_err=5.684e-14, interaction=2.229ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## DDPG (Ep4001-6000) n_steps=142027
- Cases: Case0_original n_feas=142027 Lmean=75.92ms improve(common n=142027)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=142027 Lmean=127.69ms improve(common n=142027)=-51.77ms; Case2_max_power_only n_feas=142027 Lmean=72.55ms improve(common n=142027)=3.37ms; Case3_max_bandwidth_only n_feas=142027 Lmean=73.22ms improve(common n=142027)=2.70ms; Case4_both_max n_feas=142027 Lmean=70.07ms improve(common n=142027)=5.85ms; Case5_feasible_min_immediate_latency_same_mec n_feas=142027 Lmean=70.07ms improve(common n=142027)=5.85ms
- Decomposition (common feasible n=142027): total=5.846ms, power=3.262ms (0.558), bandwidth=2.584ms (0.442), sum_identity_max_err=5.684e-14, interaction=0.225ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## TD3 (Ep1-4000) n_steps=231736
- Cases: Case0_original n_feas=231736 Lmean=127.42ms improve(common n=231736)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=231736 Lmean=162.02ms improve(common n=231736)=-34.61ms; Case2_max_power_only n_feas=231736 Lmean=113.27ms improve(common n=231736)=14.15ms; Case3_max_bandwidth_only n_feas=231736 Lmean=99.20ms improve(common n=231736)=28.22ms; Case4_both_max n_feas=231736 Lmean=87.54ms improve(common n=231736)=39.88ms; Case5_feasible_min_immediate_latency_same_mec n_feas=231736 Lmean=87.54ms improve(common n=231736)=39.88ms
- Decomposition (common feasible n=231736): total=39.879ms, power=12.905ms (0.324), bandwidth=26.975ms (0.676), sum_identity_max_err=5.684e-14, interaction=2.491ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## TD3 (Ep4001-6000) n_steps=101051
- Cases: Case0_original n_feas=101051 Lmean=77.56ms improve(common n=101051)=0.00ms; Case1_fixed_0.1W_5MHz n_feas=101051 Lmean=131.40ms improve(common n=101051)=-53.85ms; Case2_max_power_only n_feas=101051 Lmean=74.51ms improve(common n=101051)=3.05ms; Case3_max_bandwidth_only n_feas=101051 Lmean=73.95ms improve(common n=101051)=3.61ms; Case4_both_max n_feas=101051 Lmean=71.18ms improve(common n=101051)=6.37ms; Case5_feasible_min_immediate_latency_same_mec n_feas=101051 Lmean=71.18ms improve(common n=101051)=6.37ms
- Decomposition (common feasible n=101051): total=6.372ms, power=2.906ms (0.456), bandwidth=3.466ms (0.544), sum_identity_max_err=5.684e-14, interaction=0.285ms. Case0 recompute errors={'service_max_abs_err': 0.0, 'uplink_max_abs_err': 0.0, 'energy_max_abs_err': 0.0}.

## Same-state ResourceRegret / AssociationLatencyRegret decomposition (offline_states real states)

| Algorithm | States | Episode range | ResourceRegret mean/median ms | AssociationLatencyRegret mean/median ms | TotalLatencyRegret mean/median ms | Identity max err |
|---|---:|---|---:|---:|---:|---:|
| DQN | 150 | 500-4000 | 66.48 / 45.09 | 32.02 / 16.56 | 98.50 / 75.49 | 5.684341886080802e-14 |
| DDQN | 149 | 500-4000 | 73.81 / 43.96 | 23.62 / 21.07 | 97.43 / 76.82 | 2.842170943040401e-14 |
| SAC | 146 | 500-4000 | 29.31 / 13.72 | 26.96 / 19.62 | 56.27 / 51.02 | 1.4210854715202004e-14 |
| PPO | 70 | 4500-6000 | 5.15 / 5.20 | 39.37 / 26.12 | 44.52 / 32.09 | 1.4210854715202004e-14 |
| DDPG | 69 | 4500-6000 | 3.94 / 0.00 | 1.96 / 0.00 | 5.90 / 0.00 | 0.0 |
| TD3 | 54 | 4500-6000 | 1.23 / 0.00 | 5.65 / 0.00 | 6.88 / 0.00 | 0.0 |

- Note: offline_states store real states and masks/bounds but not historical selected actions; deterministic checkpoint policy action at the saved state/episode is used (flagged). DQN/DDQN/SAC cover Ep500–4000; PPO/DDPG/TD3 offline_states only exist for Ep4500–6000 (separate range, not mixed).

