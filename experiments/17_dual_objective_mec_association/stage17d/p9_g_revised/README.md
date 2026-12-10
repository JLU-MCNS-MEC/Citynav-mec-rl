# P9-G revised (2026-12): linear success + positive delay budget

Revised P9-G experiments (G1/G2/G3) built on the original
`p9_g_positive_linear_reward/` code without modifying it.  The original
P9-G used `F(D)=2*max(0,1-D/35000)` (clipped, Dref=35s); this revision uses
the 2026-12 protocol:

```
G_i = a * S_i + b * (1 - D_i / D_upper),      D_upper = 200*400 = 80000 ms
r_t^D = F(D_t) - F(D_{t-1}),   F(D) = b * (1 - D/D_upper)
r_terminal_extra = b + a * S_i
a + b = 1, gamma = 1, no clipping, no historical-SR reward, no success gate
```

With gamma=1 the episode return equals `a*S + b*(1-D/D_upper)` exactly
(unit-tested).  The historical-SR rolling window remains ONLY as the 129-d
state feature (not in the reward).

## Reward groups (G1)

| group | a (success) | b (delay) |
|---|---:|---:|
| G1-A | 0.2 | 0.8 |
| G1-B | 0.364 | 0.636 |

## Experts

Five frozen 2026-12 Stage-14 retrain best checkpoints, loaded through
`experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json`
(pool version `stage14r`), with the Stage-14 retrain normalisation
`/data/citynav_mec/features/normalization_statistics_stage14_retrain.json`.

## Layout

- `rewards/reward_p9g_linear.py` — revised reward + `g_ref`.
- `scripts/train_p9g_revised.py` — trainer (DQN/SAC/PPO), pool/norm/reward
  switched, extra logging (`delay_budget_reward`, `success_sub_reward`,
  `e2e_ms_success`), 500-ep milestones and 1000-ep backups.
- `scripts/queue_p9g_revised.py` — two-GPU lanes, DQN+SAC first, PPO next,
  20-episode smoke per run.
- `scripts/monitor_p9g_revised.py` — 30-min status + 500-ep trend reports.
- `scripts/plot_p9g_revised.py` — MA100 plots (DQN blue, SAC orange, PPO green).
- `configs/g1_A.json`, `configs/g1_B.json` — G1 reward groups.
- Train/Val task manifests are reused from
  `p9_g_positive_linear_reward/configs/` (Train-1000 × 4 orders, P9-D).
