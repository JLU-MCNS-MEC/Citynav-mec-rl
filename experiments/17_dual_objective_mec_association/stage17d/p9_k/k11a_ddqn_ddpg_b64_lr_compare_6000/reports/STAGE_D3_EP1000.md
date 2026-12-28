# K11-A-DDQN-B64-LR1e3-6000 — Stage Report Episode 1000

- Generated: 2026-12-28 10:00:03
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 1000 / 6000 (stage milestone 1000); full inherited+new history rows=1048

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.7626781695423857
- Reward M100={'reward': 0.562845024759272, 'sr': 47.0, 'lat': 164.46742237022448, 'cum': 7278.148537655098}; Reward M200={'reward': 0.5633617266426512, 'sr': 49.0, 'lat': 163.79701399962767, 'cum': 6877.371971713391}
- Last500 summary: {"n": 500, "avg_reward": 0.5667395354488078, "sr_pct": 55.60000000000001, "L_success_ms": 167.07377703501294, "C_success_ms": 7526.76102646447, "sle_train": 0.34699070492919887, "q_mean": 0.9320402142972599, "td_abs_mean": 0.015716240104091794, "critic_loss_mean": 0.00023930601841689518, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9320402142972599, |TD| mean=0.015716240104091794, critic_loss mean=0.00023930601841689518, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.5667395354488078 | 0.5576021995289547 |
| SR (%) | 47.8 | 55.60000000000001 | 51.7 |
| Success single-step latency (ms) | 174.79105850725662 | 167.07377703501294 | — |
| Success cumulative latency (ms) | — | 7526.76102646447 | — |

- Integrity preview: rows=1048, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9443497657775879, Q max=1.002345323562622, |TD| last500 mean=0.015723404977470636, critic_loss last500 mean=0.00023931051000545268, actor_loss last500 mean=None, grad_norm last500 mean=0.014050387259572744
- Action concentration last500: entropy mean=0.9103934002361245, max_node_share mean=0.2134182383166218

- Checkpoints present: ['stage_1000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep1000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep1000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep1000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep1000.json`
