# K11-A-DDQN-DDPG-B64-LR-Compare-6000 — LR / Batch Size / Resume Audit

- Generated: 2026-12-28 14:09:47; all_pass=True

| Task | Algorithm | Fixed LR | Mode | Episodes | LR dev rows | Batch dev rows | Updates rows | Updates LR dev | Updates batch dev | Formula max err | Pass |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| D1 | ddqn | 5e-05 | resume_5000 | 6000 | 0 | 0 | 102758 | 0 | 0 | 8.326672684688674e-16 | True |
| D2 | ddpg | 5e-05 | resume_5000 | 6000 | 0 | 0 | 90850 | 0 | 0 | 7.771561172376096e-16 | True |
| D3 | ddqn | 0.001 | fresh_ep0 | 6000 | 0 | 0 | 98340 | 0 | 0 | 9.992007221626409e-16 | True |
| D4 | ddpg | 0.001 | fresh_ep0 | 6000 | 0 | 0 | 93162 | 0 | 0 | 8.881784197001252e-16 | True |

## Checkpoint optimizer LR audit (Episodes 1000/2000/3000/4000/5000/5500/6000 + last.pt)

| Task | Checkpoint | Episode | Optimizer param-group LRs | Replay size | Pass |
|---|---|---:|---|---:|---|
| D1 | stage_1000.pt | 1000 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_2000.pt | 2000 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_3000.pt | 3000 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_4000.pt | 4000 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_5000.pt | 5000 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_5500.pt | 5500 | {"opt": [5e-05]} | 50000 | True |
| D1 | stage_6000.pt | 6000 | {"opt": [5e-05]} | 50000 | True |
| D1 | last.pt | 6000 | {"opt": [5e-05]} | 50000 | True |
| D2 | stage_1000.pt | 1000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_2000.pt | 2000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_3000.pt | 3000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_4000.pt | 4000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_5000.pt | 5000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_5500.pt | 5500 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | stage_6000.pt | 6000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D2 | last.pt | 6000 | {"opt_q": [5e-05], "opt_pi": [5e-05]} | 50000 | True |
| D3 | stage_1000.pt | 1000 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_2000.pt | 2000 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_3000.pt | 3000 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_4000.pt | 4000 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_5000.pt | 5000 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_5500.pt | 5500 | {"opt": [0.001]} | 50000 | True |
| D3 | stage_6000.pt | 6000 | {"opt": [0.001]} | 50000 | True |
| D3 | last.pt | 6000 | {"opt": [0.001]} | 50000 | True |
| D4 | stage_1000.pt | 1000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_2000.pt | 2000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_3000.pt | 3000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_4000.pt | 4000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_5000.pt | 5000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_5500.pt | 5500 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | stage_6000.pt | 6000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |
| D4 | last.pt | 6000 | {"opt_q": [0.001], "opt_pi": [0.001]} | 50000 | True |

## Strict resume / fresh origin continuity

| Task | Mode | rows 1..6000 contiguous | inherited 1..5000 matches source history | source checkpoint | Pass |
|---|---|---|---|---|---|
| D1 | resume_5000 | True | True | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDQN-B64-LR5e5/stage_5000.pt` | True |
| D2 | resume_5000 | True | True | `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDPG-B64-LR5e5/stage_5000.pt` | True |
| D3 | fresh_ep0 | True | None | `—` | True |
| D4 | fresh_ep0 | True | None | `—` | True |
