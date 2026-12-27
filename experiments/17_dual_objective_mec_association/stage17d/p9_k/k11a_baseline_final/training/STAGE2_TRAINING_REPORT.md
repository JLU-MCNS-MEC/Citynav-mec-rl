# K11-A-Baseline-Final Stage 2 Training Results

- Generated (Beijing): 2026-12-27 20:14:04
- Scope: four algorithms strict-resumed from Episode 5000 to Episode 6000 (exactly 1000 new episodes each; 4x1000=4000 new episodes); merged real history 1..6000.
- No fresh Episode-0 training; no PPO training; fixed LR 1e-4; epsilon schedule still 4000 episodes; reward/state/action/experts/predictors unchanged.
- LR audit: `LR_CONSISTENCY_AUDIT.md` / `lr_consistency_summary.csv`; detailed per-episode LR records `training/lr_audit_per_episode.csv`; no LR/epsilon deviation.

## Episode 5500 and Episode 6000 stage results (window = latest 500 episodes ending at each checkpoint)

| Algorithm | Checkpoint Ep | Window | Reward Mean | Reward Std | SR | Succ L (ms) | Succ C (ms) | SLE Proxy | Max Node Share | High-Conc Share | Ep reward | Ep L (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 5500 | 5001-5500 | 0.670944 | 0.082788 | 52.40% | 123.5424 | 5358.02 | 0.378343 | 0.1573 | 0.1400 | 0.7423 | 114.5224 |
| DDQN | 6000 | 5501-6000 | 0.664419 | 0.084395 | 50.60% | 125.5625 | 5678.00 | 0.363047 | 0.1653 | 0.1340 | 0.6851 | 95.5089 |
| DDPG | 5500 | 5001-5500 | 0.688774 | 0.080811 | 49.40% | 115.9188 | 5356.99 | 0.365156 | 0.2229 | 0.2900 | 0.8292 | 75.9230 |
| DDPG | 6000 | 5501-6000 | 0.690045 | 0.089326 | 49.60% | 112.2375 | 5052.04 | 0.370743 | 0.2186 | 0.2960 | 0.7445 | 69.1224 |
| TD3 | 5500 | 5001-5500 | 0.604105 | 0.114323 | 41.20% | 145.8121 | 6065.97 | 0.276832 | 0.9554 | 0.9980 | 0.7493 | 111.4251 |
| TD3 | 6000 | 5501-6000 | 0.599456 | 0.114600 | 40.40% | 147.7022 | 6276.10 | 0.269739 | 0.9548 | 0.9960 | 0.7274 | 76.6921 |
| SAC | 5500 | 5001-5500 | 0.670209 | 0.093564 | 48.40% | 121.9112 | 5208.37 | 0.351239 | 0.1646 | 0.1300 | 0.7806 | 97.5047 |
| SAC | 6000 | 5501-6000 | 0.671218 | 0.096990 | 44.00% | 116.7252 | 5167.35 | 0.324442 | 0.1754 | 0.1680 | 0.7098 | 84.5541 |

## Full 1–6000 window metrics (from `data/training_window_metrics.csv`)

| Algorithm | Reward | SR | Succ L (ms) | Succ C (ms) | SLE Proxy | Max Node Share | High-Conc Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDQN | 0.614360 | 50.82% | 146.9457 | 6543.52 | 0.340153 | 0.1244 | 0.0588 |
| DDPG | 0.625709 | 50.08% | 143.5242 | 6314.58 | 0.339100 | 0.1902 | 0.1287 |
| TD3 | 0.586673 | 44.67% | 156.8568 | 6693.35 | 0.289026 | 0.6566 | 0.4672 |
| SAC | 0.657944 | 43.25% | 122.2351 | 4904.37 | 0.313550 | 0.2227 | 0.2120 |

## Loss curves / training artifacts

- `training/stage2_loss_curves.png` / `.pdf`: M100 loss/gradient curves for the four algorithms.
- `training/loss_curves_m100.csv`, `training/loss_curves_per_episode.csv.gz`: exact real loss values / M100 backward windows.
- `training/stage2_ep5500_6000_results.csv`: checkpoint Ep5500/Ep6000 stage windows and episode rows.
- `training/<algo>/history.jsonl.gz`: complete merged history Episode 1..6000 (historical 1..5000 byte-identical prefix + real new 5001..6000).
- `training/<algo>/training_audit.json`, `checkpoint_manifest.csv`, `LR_CONSISTENCY_AUDIT.md` root files: strict resume/fixed-LR audits.
- Large checkpoints remain on server under `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/`; only lightweight audit records are committed.
