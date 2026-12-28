# K11-A-DDPG-B64-LR1e3-6000 — Stage Report Episode 5000

- Generated: 2026-12-28 12:54:31
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 5000 / 6000 (stage milestone 5000); full inherited+new history rows=5004

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.5945063512122952, 'sr': 36.0, 'lat': 149.9609057229069, 'cum': 5925.432273327917}; Reward M200={'reward': 0.6043428736436405, 'sr': 37.0, 'lat': 144.04540466719249, 'cum': 5363.003607249344}
- Last500 summary: {"n": 500, "avg_reward": 0.607010677243394, "sr_pct": 42.8, "L_success_ms": 146.02191658077595, "C_success_ms": 5871.276821053337, "sle_train": 0.28738089433271274, "q_mean": 0.9158880974054336, "td_abs_mean": 0.0061855188366025686, "critic_loss_mean": 6.0999258173230756e-05, "actor_loss_mean": -0.9158909776210785}

## Stability snapshot (last500)

- Q mean=0.9158880974054336, |TD| mean=0.0061855188366025686, critic_loss mean=6.0999258173230756e-05, actor_loss mean=-0.9158909776210785

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.607010677243394 | 0.6024936483124476 |
| SR (%) | 47.599999999999994 | 42.8 | 40.1 |
| Success single-step latency (ms) | 176.41306433238893 | 146.02191658077595 | — |
| Success cumulative latency (ms) | — | 5871.276821053337 | — |

- Integrity preview: rows=5004, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9141190648078918, Q max=0.9599723815917969, |TD| last500 mean=0.0061855188366025686, critic_loss last500 mean=6.121801622248312e-05, actor_loss last500 mean=-0.9158909776210785, grad_norm last500 mean=0.005224175410030295
- Action concentration last500: entropy mean=0.09198063760886083, max_node_share mean=0.9538107544386019

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep5000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep5000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep5000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep5000.json`
