# K11-A-DDPG-B64-LR1e3-6000 — FINAL Task Report Episode 6000

- Generated: 2026-12-28 13:36:07
- Note: **COMPLETED 6000-episode task snapshot**; training-only, no closed-loop evaluation; cross-task final audit/report is separate.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 6000 / 6000 (stage milestone 6000); full inherited+new history rows=6000

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.5995407305264294, 'sr': 41.0, 'lat': 147.07820117668018, 'cum': 5364.682297408828}; Reward M200={'reward': 0.5900151172777485, 'sr': 38.0, 'lat': 143.50844175577018, 'cum': 5508.125999816644}
- Last500 summary: {"n": 500, "avg_reward": 0.5994555939336617, "sr_pct": 40.400000000000006, "L_success_ms": 147.70224716636199, "C_success_ms": 6276.102022233963, "sle_train": 0.26973865732577695, "q_mean": 0.9180026080608368, "td_abs_mean": 0.006106023879721761, "critic_loss_mean": 5.8446889183062835e-05, "actor_loss_mean": -0.9180399984121322}

## Stability snapshot (last500)

- Q mean=0.9180026080608368, |TD| mean=0.006106023879721761, critic_loss mean=5.8446889183062835e-05, actor_loss mean=-0.9180399984121322

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.5994555939336617 | 0.6017801222228989 |
| SR (%) | 47.599999999999994 | 40.400000000000006 | 40.8 |
| Success single-step latency (ms) | 176.41306433238893 | 147.70224716636199 | — |
| Success cumulative latency (ms) | — | 6276.102022233963 | — |

- Integrity preview: rows=6000, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=True
- Stability full: Q last=0.913001298904419, Q max=0.9599723815917969, |TD| last500 mean=0.006106023879721761, critic_loss last500 mean=5.847462044584972e-05, actor_loss last500 mean=-0.9180399984121322, grad_norm last500 mean=0.005005077263763617
- Action concentration last500: entropy mean=0.08990118730004683, max_node_share mean=0.9545825895019493

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt', 'stage_5500.pt', 'stage_6000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep6000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep6000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep6000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep6000.json`
