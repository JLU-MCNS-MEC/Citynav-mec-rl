# K11-A-DDPG-B64-LR1e3-6000 — Stage Report Episode 4000

- Generated: 2026-12-28 12:15:15
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 4000 / 6000 (stage milestone 4000); full inherited+new history rows=4027

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.050000000000000044
- Reward M100={'reward': 0.6136693203100557, 'sr': 42.0, 'lat': 136.84823596314112, 'cum': 5456.369125218273}; Reward M200={'reward': 0.600484765081898, 'sr': 41.5, 'lat': 151.20843106559775, 'cum': 6453.608005633268}
- Last500 summary: {"n": 500, "avg_reward": 0.5957997821340325, "sr_pct": 40.0, "L_success_ms": 152.51376924977419, "C_success_ms": 6510.232180083907, "sle_train": 0.2627376076752032, "q_mean": 0.9197348597049713, "td_abs_mean": 0.006335387533530593, "critic_loss_mean": 6.018940637327678e-05, "actor_loss_mean": -0.919817171573639}

## Stability snapshot (last500)

- Q mean=0.9197348597049713, |TD| mean=0.006335387533530593, critic_loss mean=6.018940637327678e-05, actor_loss mean=-0.919817171573639

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.5957997821340325 | 0.5967748687791473 |
| SR (%) | 47.599999999999994 | 40.0 | 42.8 |
| Success single-step latency (ms) | 176.41306433238893 | 152.51376924977419 | — |
| Success cumulative latency (ms) | — | 6510.232180083907 | — |

- Integrity preview: rows=4027, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.90008544921875, Q max=0.9599723815917969, |TD| last500 mean=0.006335387533530593, critic_loss last500 mean=6.0130179961561226e-05, actor_loss last500 mean=-0.919817171573639, grad_norm last500 mean=0.005298848728054593
- Action concentration last500: entropy mean=0.18471703923495475, max_node_share mean=0.9030760238590299

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep4000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep4000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep4000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep4000.json`
