# K11-A-DDPG-B64-LR1e3-6000 — Stage Report Episode 3000

- Generated: 2026-12-28 11:32:37
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 3000 / 6000 (stage milestone 3000); full inherited+new history rows=3018

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.287559389847462
- Reward M100={'reward': 0.5782029983462457, 'sr': 36.0, 'lat': 153.86541403100804, 'cum': 6698.222735581217}; Reward M200={'reward': 0.5905639118948414, 'sr': 38.5, 'lat': 152.95306905161056, 'cum': 6281.98120245368}
- Last500 summary: {"n": 500, "avg_reward": 0.584125033430512, "sr_pct": 42.4, "L_success_ms": 159.3194434627115, "C_success_ms": 6610.1725354592945, "sle_train": 0.27200925093657324, "q_mean": 0.9233934572935104, "td_abs_mean": 0.006442683892324567, "critic_loss_mean": 6.036270490376665e-05, "actor_loss_mean": -0.9235472201108933}

## Stability snapshot (last500)

- Q mean=0.9233934572935104, |TD| mean=0.006442683892324567, critic_loss mean=6.036270490376665e-05, actor_loss mean=-0.9235472201108933

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.584125033430512 | 0.5860548979226425 |
| SR (%) | 47.599999999999994 | 42.4 | 45.0 |
| Success single-step latency (ms) | 176.41306433238893 | 159.3194434627115 | — |
| Success cumulative latency (ms) | — | 6610.1725354592945 | — |

- Integrity preview: rows=3018, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.942679762840271, Q max=0.9599723815917969, |TD| last500 mean=0.006442683892324567, critic_loss last500 mean=6.026718300381617e-05, actor_loss last500 mean=-0.9235472201108933, grad_norm last500 mean=0.005144661183418814
- Action concentration last500: entropy mean=0.5094261762288268, max_node_share mean=0.6860102731933788

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep3000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep3000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep3000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep3000.json`
