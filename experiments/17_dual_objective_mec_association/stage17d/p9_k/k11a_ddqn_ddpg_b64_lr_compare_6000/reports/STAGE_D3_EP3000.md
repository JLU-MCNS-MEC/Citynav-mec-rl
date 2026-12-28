# K11-A-DDQN-B64-LR1e3-6000 — Stage Report Episode 3000

- Generated: 2026-12-28 11:32:00
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 3000 / 6000 (stage milestone 3000); full inherited+new history rows=3052

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.287559389847462
- Reward M100={'reward': 0.5734846008397194, 'sr': 43.0, 'lat': 158.98544041868476, 'cum': 8070.514725690378}; Reward M200={'reward': 0.5783465976470695, 'sr': 45.0, 'lat': 158.19672027164307, 'cum': 6823.4651767485775}
- Last500 summary: {"n": 500, "avg_reward": 0.5790826671480895, "sr_pct": 47.4, "L_success_ms": 159.56786365483285, "C_success_ms": 7062.000572088281, "sle_train": 0.3038208734121208, "q_mean": 0.9255155713871271, "td_abs_mean": 0.014132044819945639, "critic_loss_mean": 0.0002104241126528565, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9255155713871271, |TD| mean=0.014132044819945639, critic_loss mean=0.0002104241126528565, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.5790826671480895 | 0.5788489684520034 |
| SR (%) | 47.8 | 47.4 | 48.5 |
| Success single-step latency (ms) | 174.79105850725662 | 159.56786365483285 | — |
| Success cumulative latency (ms) | — | 7062.000572088281 | — |

- Integrity preview: rows=3052, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9369402527809143, Q max=1.002345323562622, |TD| last500 mean=0.014120799386873842, critic_loss last500 mean=0.00021004381372767967, actor_loss last500 mean=None, grad_norm last500 mean=0.007376971270423383
- Action concentration last500: entropy mean=0.7506125235222318, max_node_share mean=0.37294673554053215

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep3000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep3000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep3000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep3000.json`
