# K11-A-DDPG-B64-LR5e5-6000 — FINAL Task Report Episode 6000

- Generated: 2026-12-28 10:46:42
- Note: **COMPLETED 6000-episode task snapshot**; training-only, no closed-loop evaluation; cross-task final audit/report is separate.
- Task: D2 / DDPG-5e-5 / algorithm=ddpg / fixed LR=5e-05 / Batch=64 / [256,256,256] / mode=resume_5000
- Progress: reached Episode 6000 / 6000 (stage milestone 6000); full inherited+new history rows=6000

## Last row / rolling metrics

- Last recorded LR=5e-05 (actor=5e-05, critic=5e-05), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.671575476715338, 'sr': 47.0, 'lat': 119.22719564910787, 'cum': 3732.937837388924}; Reward M200={'reward': 0.6640151413257069, 'sr': 43.5, 'lat': 123.61765491680791, 'cum': 4734.423462872783}
- Last500 summary: {"n": 500, "avg_reward": 0.6636004241113039, "sr_pct": 43.2, "L_success_ms": 122.6411717256411, "C_success_ms": 4794.679155814126, "sle_train": 0.31279278108267683, "q_mean": 0.9446110619306565, "td_abs_mean": 0.004881517918780446, "critic_loss_mean": 3.479747366278092e-05, "actor_loss_mean": -0.9451326450109482}

## Stability snapshot (last500)

- Q mean=0.9446110619306565, |TD| mean=0.004881517918780446, critic_loss mean=3.479747366278092e-05, actor_loss mean=-0.9451326450109482

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5490888492619298 | 0.6636004241113039 | 0.6524298422004687 |
| SR (%) | 47.599999999999994 | 43.2 | 43.9 |
| Success single-step latency (ms) | 176.42739095755158 | 122.6411717256411 | — |
| Success cumulative latency (ms) | — | 4794.679155814126 | — |

- Integrity preview: rows=6000, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=True
- Stability full: Q last=0.934806227684021, Q max=0.9756534099578857, |TD| last500 mean=0.004881517918780446, critic_loss last500 mean=3.472739690005255e-05, actor_loss last500 mean=-0.9451326450109482, grad_norm last500 mean=0.015018662177148685
- Action concentration last500: entropy mean=0.3596809186137891, max_node_share mean=0.6554501871728969

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt', 'stage_5500.pt', 'stage_6000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D2_ep6000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D2_ep6000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D2_ep6000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D2_ep6000.json`
