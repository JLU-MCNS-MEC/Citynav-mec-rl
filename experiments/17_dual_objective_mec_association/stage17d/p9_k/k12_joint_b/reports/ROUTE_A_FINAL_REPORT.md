# K12-Joint-B Route A — Restored Original Hyperparameters: Final Report (Ep4000)

- Generated: 2026-12-30 21:28:02 (Beijing); experiment K12-Joint-B; Route A fresh Ep0→4000 (1000 tasks × 4 complete rounds; 4000 new each; 12000 new total).
- Scope: training-only basic statistics; no closed-loop evaluation, no full counterfactual/deterministic offline diagnostic. Single seed (42); not statistical significance.

## Conclusions first

- **SAC-Original**: Ep3501–4000 Reward 0.6508→0.6493 (Δ -0.0014), SR 55.40%→55.00% (Δ -0.40 pp), L_success 132.94→134.93 ms, SLE 0.3883→0.3830, JointSat95 4.53%→4.72%.
- **DDQN-Original**: Ep3501–4000 Reward 0.5576→0.5514 (Δ -0.0062), SR 46.00%→52.40% (Δ 6.40 pp), L_success 168.93→174.46 ms, SLE 0.2852→0.3183, JointSat95 3.16%→3.90%.
- **DQN-Original**: Ep3501–4000 Reward 0.4557→0.4590 (Δ 0.0033), SR 48.60%→45.60% (Δ -3.00 pp), L_success 216.95→213.84 ms, SLE 0.2488→0.2366, JointSat95 2.06%→2.08%.

## Ep3501–4000 comparison (Old K12-A vs New K12-B Route A)

| Algorithm | Reward old | Reward new | Δ | Reward std old | Reward std new | SR% old | SR% new | Δ pp | L_success old(ms) | new(ms) | Cum latency succ old(ms) | new(ms) | SLE old | SLE new | Δ | MeanP old | new (W) | MeanB old | new (MHz) | PowerSat95 old | new | BwSat95 old | new | JointSat95 old | new | MaxNodeShare old | new | Entropy old | new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAC-Original | 0.6508 | 0.6493 | -0.0014 | 0.1006 | 0.1231 | 55.40 | 55.00 | -0.40 | 132.94 | 134.93 | 6613.51 | 6485.47 | 0.3883 | 0.3830 | -0.0053 | 0.1266 | 0.1370 | 7.4726 | 6.9528 | 14.06% | 18.69% | 26.37% | 26.33% | 4.53% | 4.72% | 0.5423 | 0.5478 | 0.4843 | 0.4802 |
| DDQN-Original | 0.5576 | 0.5514 | -0.0062 | 0.1312 | 0.1184 | 46.00 | 52.40 | 6.40 | 168.93 | 174.46 | 7227.88 | 7921.68 | 0.2852 | 0.3183 | 0.0332 | 0.1219 | 0.1268 | 5.9153 | 5.7666 | 22.63% | 27.18% | 14.11% | 13.81% | 3.16% | 3.90% | 0.6280 | 0.4886 | 0.4457 | 0.5923 |
| DQN-Original | 0.4557 | 0.4590 | 0.0033 | 0.1310 | 0.1449 | 48.60 | 45.60 | -3.00 | 216.95 | 213.84 | 9714.10 | 9445.34 | 0.2488 | 0.2366 | -0.0122 | 0.1222 | 0.1327 | 4.6833 | 4.5707 | 22.41% | 29.82% | 8.25% | 7.40% | 2.06% | 2.08% | 0.5305 | 0.6328 | 0.5410 | 0.4306 |

## Audit summary

- LR schedule exactness and completeness: see `audit/LR_SCHEDULE_ROUTE_A_AUDIT.json`, `audit/ROUTE_A_POST_TRAIN_AUDIT.json`, `data/lr_audit_routeA.csv`.
- Figures: `plots/fig1_routeA_old_vs_new_reward_m100_m200.png`, `plots/fig2_routeA_restored_training_curves_m200.png`, `plots/fig8_routeA_last500_old_vs_new_bars.png` (PNG300dpi + PDF + source CSV/script).
- Caveat: Route A changes multiple hyperparameters jointly relative to K12-A (network width/depth, LR schedule/value, alpha/eta, N-step/epsilon/target choices), so attribution to any single hyperparameter is not identifiable; single seed; training-only metrics not closed-loop.

