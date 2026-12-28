# K11-A-DDQN-B64-LR5e5-6000 — Stage Report Episode 5000

- Generated: 2026-12-28 09:34:20
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D1 / DDQN-5e-5 / algorithm=ddqn / fixed LR=5e-05 / Batch=64 / [256,256,256] / mode=resume_5000
- Progress: reached Episode 5000 / 6000 (stage milestone 5000); full inherited+new history rows=5308

## Last row / rolling metrics

- Last recorded LR=5e-05 (actor=5e-05, critic=5e-05), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.6597991077013714, 'sr': 43.0, 'lat': 121.26991580229542, 'cum': 5498.110856072242}; Reward M200={'reward': 0.6644284744051402, 'sr': 48.5, 'lat': 122.33215390048255, 'cum': 5328.921992797377}
- Last500 summary: {"n": 500, "avg_reward": 0.675389285003707, "sr_pct": 54.6, "L_success_ms": 119.95323956342285, "C_success_ms": 5397.313862292558, "sle_train": 0.39863744519633504, "q_mean": 0.9227903670654064, "td_abs_mean": 0.011643092609881386, "critic_loss_mean": 0.00015958311978169873, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9227903670654064, |TD| mean=0.011643092609881386, critic_loss mean=0.00015958311978169873, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5476850302353191 | 0.675389285003707 | 0.6688519553481324 |
| SR (%) | 48.199999999999996 | 54.6 | 52.900000000000006 |
| Success single-step latency (ms) | 177.14313731253927 | 119.95323956342285 | — |
| Success cumulative latency (ms) | — | 5397.313862292558 | — |

- Integrity preview: rows=5308, LR deviation rows=0, batch deviation rows=60, nonfinite=0, DONE=False
- Stability full: Q last=0.8970277309417725, Q max=0.9812885522842407, |TD| last500 mean=0.01164370291493833, critic_loss last500 mean=0.00015944255897920812, actor_loss last500 mean=None, grad_norm last500 mean=0.019882968719117343
- Action concentration last500: entropy mean=0.46887264806444373, max_node_share mean=0.5668185789265396

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D1_ep5000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D1_ep5000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D1_ep5000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D1_ep5000.json`
