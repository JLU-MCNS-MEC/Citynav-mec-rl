# K12-Joint-B Route A — Restored Original Hyperparameters: Basic Training Comparison

- Time: 2026-12-30 21:27:47 (Beijing)
- Scope: training-only basic statistics; no closed-loop evaluation, no full counterfactual/deterministic offline diagnostic.
- Comparison window: Ep3501–4000 (last 500 of 4000; 1000 tasks × 4 complete rounds). Old = K12-Joint-A historical Ep4000 (different K12-A hyperparams); New = K12-Joint-B restored original hyperparameters.

| Algorithm | Reward old | Reward new | Δ | SR% old | SR% new | Δ | L_succ(ms) old | L_succ(ms) new | Δ | SLE old | SLE new | Δ | JointSat95 old | JointSat95 new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 0.6508 | 0.6493 | -0.0014 | 55.4000 | 55.0000 | -0.4000 | 132.9422 | 134.9334 | 1.9911 | 0.3883 | 0.3830 | -0.0053 | 0.0453 | 0.0472 |
| DDQN-Original | 0.5576 | 0.5514 | -0.0062 | 46.0000 | 52.4000 | 6.4000 | 168.9257 | 174.4576 | 5.5319 | 0.2852 | 0.3183 | 0.0332 | 0.0316 | 0.0390 |
| DQN-Original | 0.4557 | 0.4590 | 0.0033 | 48.6000 | 45.6000 | -3.0000 | 216.9507 | 213.8397 | -3.1111 | 0.2488 | 0.2366 | -0.0122 | 0.0206 | 0.0208 |

## LR schedule audit (Route A)

- SAC-Original: all rows exact within 1e-12 = **True**; max abs error = 0.000e+00; bad rows = 0; checkpoint optimizer LRs = {'opt_q': 9.999999999999999e-05, 'opt_pi': 9.999999999999999e-05, 'opt_alpha': 0.0003}
- DDQN-Original: all rows exact within 1e-12 = **True**; max abs error = 0.000e+00; bad rows = 0; checkpoint optimizer LRs = {'opt': 2.9999999999999997e-05}
- DQN-Original: all rows exact within 1e-12 = **True**; max abs error = 0.000e+00; bad rows = 0; checkpoint optimizer LRs = {'opt': 2.9999999999999997e-05}

## Completeness / task sequence / integrity

- SAC-Original: rows=4000, contiguous=True, duplicates=0, task mapping match=True, DONE ok=True, routeA ok=True
- DDQN-Original: rows=4000, contiguous=True, duplicates=0, task mapping match=True, DONE ok=True, routeA ok=True
- DQN-Original: rows=4000, contiguous=True, duplicates=0, task mapping match=True, DONE ok=True, routeA ok=True
