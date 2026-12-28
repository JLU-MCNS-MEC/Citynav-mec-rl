# K11-A-DDQN-B64-LR5e5-6000 — FINAL Task Report Episode 6000

- Generated: 2026-12-28 10:03:12
- Note: **COMPLETED 6000-episode task snapshot**; training-only, no closed-loop evaluation; cross-task final audit/report is separate.
- Task: D1 / DDQN-5e-5 / algorithm=ddqn / fixed LR=5e-05 / Batch=64 / [256,256,256] / mode=resume_5000
- Progress: reached Episode 6000 / 6000 (stage milestone 6000); full inherited+new history rows=6000

## Last row / rolling metrics

- Last recorded LR=5e-05 (actor=5e-05, critic=5e-05), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.6793443235260821, 'sr': 55.00000000000001, 'lat': 120.63113181094964, 'cum': 5379.848719068662}; Reward M200={'reward': 0.6695708023280167, 'sr': 51.0, 'lat': 122.58484449811317, 'cum': 5830.160239726519}
- Last500 summary: {"n": 500, "avg_reward": 0.6783803192736466, "sr_pct": 53.800000000000004, "L_success_ms": 119.69990842151611, "C_success_ms": 5698.198093919603, "sle_train": 0.3931032608557547, "q_mean": 0.9441982699978736, "td_abs_mean": 0.010505798394836846, "critic_loss_mean": 0.00012366672929660597, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9441982699978736, |TD| mean=0.010505798394836846, critic_loss mean=0.00012366672929660597, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5476850302353191 | 0.6783803192736466 | 0.676499873110613 |
| SR (%) | 48.199999999999996 | 53.800000000000004 | 52.900000000000006 |
| Success single-step latency (ms) | 177.14313731253927 | 119.69990842151611 | — |
| Success cumulative latency (ms) | — | 5698.198093919603 | — |

- Integrity preview: rows=6000, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=True
- Stability full: Q last=0.9493796825408936, Q max=0.9828172922134399, |TD| last500 mean=0.010503752823919058, critic_loss last500 mean=0.000123660462013504, actor_loss last500 mean=None, grad_norm last500 mean=0.017502659548074007
- Action concentration last500: entropy mean=0.5025652949195165, max_node_share mean=0.5400550464265703

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt', 'stage_5500.pt', 'stage_6000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D1_ep6000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D1_ep6000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D1_ep6000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D1_ep6000.json`
