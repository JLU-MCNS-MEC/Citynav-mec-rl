# K11-A-PPO-ABC-ClosedLoop — Dev-300 C1 Checkpoint Selection Report

Generated at: 2026-12-26 00:21:57

## Selection rule (unchanged original K10-A/K11-A C1)

For each algorithm independently, select the checkpoint maximizing full-precision Dev-300 mean K10-A reward `J = (1/300) * sum_i G_i` over all 300 tasks (same IDs/order/environment, full sequential closed-loop, independent history SR per candidate, no sharding, MEC re-selected at every decision step). Tie-breaking: higher SR -> lower L_success -> lower episode -> fixed algorithm order. SLE, LCSR, auxiliary losses, Critic values and Val-Seen were not used for selection or tie-breaking.

Only C1 was used; C2/C3/C4 were not run. Val-Seen was not consulted. No checkpoint was added, removed, replaced, or retrained; Original PPO ep6000 (and its 11-candidate Dev-300 history) was reused after baseline audit.

## Locked C1-selected checkpoint per algorithm

| Algorithm | Selected Episode | Dev-300 Avg Reward | Dev-300 SR | L_success (ms) | C_success (ms) | SLE | SHA256 (16) |
|---|---:|---:|---:|---:|---:|---:|---|
| Original PPO | 6000 | 0.690669 | 55.33% | 114.51 | 5649.35 | 0.4108 | 2a195f1a4f3db906 |
| K11-A-PPO-A | 6000 | 0.689196 | 50.67% | 111.08 | 5171.17 | 0.3800 | c4f655c155e64079 |
| K11-A-PPO-B | 1000 | 0.732240 | 47.67% | 95.82 | 4156.55 | 0.3739 | e924c384f7d5d6c0 |
| K11-A-PPO-C | 6000 | 0.664375 | 49.33% | 124.97 | 5502.79 | 0.3546 | b287861e60d88069 |

## All candidates (4 algorithms x 11 candidates = 44, 44 x 300 = 13,200 Dev-300 task records: 3 x 3300 new + 3300 historical reuse)

| Algorithm | Episode | n | n_success | n_failure | Avg Reward | SR | L_success (ms) | C_success (ms) | Reward check | Time (s) | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| Original PPO | 1000 | 300 | 146 | 154 | 0.610665 | 48.67% | 142.41 | 6461.70 | FAIL |  |  |
| Original PPO | 1500 | 300 | 149 | 151 | 0.607863 | 49.67% | 145.12 | 6591.35 | FAIL |  |  |
| Original PPO | 2000 | 300 | 147 | 153 | 0.624724 | 49.00% | 138.74 | 6172.81 | FAIL |  |  |
| Original PPO | 2500 | 300 | 149 | 151 | 0.630274 | 49.67% | 134.33 | 6111.01 | FAIL |  |  |
| Original PPO | 3000 | 300 | 152 | 148 | 0.653321 | 50.67% | 127.93 | 6082.56 | FAIL |  |  |
| Original PPO | 3500 | 300 | 157 | 143 | 0.667847 | 52.33% | 120.39 | 5562.23 | FAIL |  |  |
| Original PPO | 4000 | 300 | 154 | 146 | 0.669390 | 51.33% | 120.61 | 5555.59 | FAIL |  |  |
| Original PPO | 4500 | 300 | 157 | 143 | 0.675104 | 52.33% | 117.90 | 5462.94 | FAIL |  |  |
| Original PPO | 5000 | 300 | 160 | 140 | 0.681548 | 53.33% | 115.93 | 5270.39 | FAIL |  |  |
| Original PPO | 5500 | 300 | 163 | 137 | 0.681906 | 54.33% | 117.63 | 5488.97 | FAIL |  |  |
| Original PPO | 6000 | 300 | 166 | 134 | 0.690669 | 55.33% | 114.51 | 5649.35 | FAIL |  | YES |
| K11-A-PPO-A | 1000 | 300 | 147 | 153 | 0.638009 | 49.00% | 135.31 | 5868.57 | PASS | 478.3 |  |
| K11-A-PPO-A | 1500 | 300 | 141 | 159 | 0.631905 | 47.00% | 137.46 | 5480.31 | PASS | 554.8 |  |
| K11-A-PPO-A | 2000 | 300 | 143 | 157 | 0.634225 | 47.67% | 137.69 | 5460.03 | PASS | 562.5 |  |
| K11-A-PPO-A | 2500 | 300 | 137 | 163 | 0.652836 | 45.67% | 125.54 | 4850.64 | PASS | 603.3 |  |
| K11-A-PPO-A | 3000 | 300 | 144 | 156 | 0.668309 | 48.00% | 119.93 | 5093.19 | PASS | 624.6 |  |
| K11-A-PPO-A | 3500 | 300 | 150 | 150 | 0.681512 | 50.00% | 116.06 | 5349.56 | PASS | 702.0 |  |
| K11-A-PPO-A | 4000 | 300 | 148 | 152 | 0.676984 | 49.33% | 116.45 | 4880.08 | PASS | 653.0 |  |
| K11-A-PPO-A | 4500 | 300 | 149 | 151 | 0.676273 | 49.67% | 116.41 | 5151.60 | PASS | 632.2 |  |
| K11-A-PPO-A | 5000 | 300 | 141 | 159 | 0.668567 | 47.00% | 119.27 | 4923.03 | PASS | 653.0 |  |
| K11-A-PPO-A | 5500 | 300 | 147 | 153 | 0.680457 | 49.00% | 115.04 | 5096.42 | PASS | 644.8 |  |
| K11-A-PPO-A | 6000 | 300 | 152 | 148 | 0.689196 | 50.67% | 111.08 | 5171.17 | PASS | 700.8 | YES |
| K11-A-PPO-B | 1000 | 300 | 143 | 157 | 0.732240 | 47.67% | 95.82 | 4156.55 | PASS | 746.3 | YES |
| K11-A-PPO-B | 1500 | 300 | 154 | 146 | 0.721738 | 51.33% | 99.23 | 4402.77 | PASS | 759.9 |  |
| K11-A-PPO-B | 2000 | 300 | 143 | 157 | 0.724860 | 47.67% | 98.20 | 4307.43 | PASS | 823.6 |  |
| K11-A-PPO-B | 2500 | 300 | 152 | 148 | 0.730751 | 50.67% | 95.65 | 4093.08 | PASS | 833.5 |  |
| K11-A-PPO-B | 3000 | 300 | 151 | 149 | 0.729570 | 50.33% | 96.60 | 4113.27 | PASS | 767.3 |  |
| K11-A-PPO-B | 3500 | 300 | 147 | 153 | 0.724200 | 49.00% | 97.78 | 4266.52 | PASS | 744.4 |  |
| K11-A-PPO-B | 4000 | 300 | 150 | 150 | 0.710885 | 50.00% | 104.43 | 4452.21 | PASS | 671.4 |  |
| K11-A-PPO-B | 4500 | 300 | 154 | 146 | 0.720692 | 51.33% | 100.11 | 4435.50 | PASS | 565.1 |  |
| K11-A-PPO-B | 5000 | 300 | 147 | 153 | 0.728100 | 49.00% | 96.61 | 4209.57 | PASS | 648.7 |  |
| K11-A-PPO-B | 5500 | 300 | 154 | 146 | 0.719470 | 51.33% | 100.63 | 4431.63 | PASS | 688.0 |  |
| K11-A-PPO-B | 6000 | 300 | 151 | 149 | 0.716222 | 50.33% | 101.33 | 4373.97 | PASS | 662.1 |  |
| K11-A-PPO-C | 1000 | 300 | 151 | 149 | 0.624204 | 50.33% | 143.37 | 6136.65 | PASS | 939.0 |  |
| K11-A-PPO-C | 1500 | 300 | 144 | 156 | 0.637476 | 48.00% | 135.35 | 5521.96 | PASS | 692.0 |  |
| K11-A-PPO-C | 2000 | 300 | 149 | 151 | 0.637975 | 49.67% | 134.85 | 5601.61 | PASS | 724.4 |  |
| K11-A-PPO-C | 2500 | 300 | 156 | 144 | 0.645060 | 52.00% | 132.96 | 5599.77 | PASS | 745.3 |  |
| K11-A-PPO-C | 3000 | 300 | 144 | 156 | 0.649989 | 48.00% | 127.77 | 5180.95 | PASS | 693.7 |  |
| K11-A-PPO-C | 3500 | 300 | 148 | 152 | 0.646225 | 49.33% | 131.54 | 5501.14 | PASS | 656.3 |  |
| K11-A-PPO-C | 4000 | 300 | 150 | 150 | 0.652419 | 50.00% | 130.79 | 5583.82 | PASS | 650.9 |  |
| K11-A-PPO-C | 4500 | 300 | 150 | 150 | 0.655258 | 50.00% | 128.61 | 5424.50 | PASS | 608.7 |  |
| K11-A-PPO-C | 5000 | 300 | 144 | 156 | 0.654662 | 48.00% | 129.19 | 5385.52 | PASS | 557.3 |  |
| K11-A-PPO-C | 5500 | 300 | 145 | 155 | 0.652867 | 48.33% | 130.41 | 5277.80 | PASS | 533.0 |  |
| K11-A-PPO-C | 6000 | 300 | 148 | 152 | 0.664375 | 49.33% | 124.97 | 5502.79 | PASS | 545.6 | YES |

## Audit summary

- Candidates complete: 44/44 (Original PPO 11 historical + PPO-A/B/C 11 each new).
- New Dev-300 task records: 9900 (9900); historical reuse: 3300.
- All 44 candidates passed reward consistency check: NO
- C1 recomputation reproduced every locked selection: YES.
- Source files: `dev300/dev300_all_checkpoints.csv`, `dev300/c1_selected_checkpoints.csv`, per-variant files under `dev300/ppo_a|ppo_b|ppo_c/`.
