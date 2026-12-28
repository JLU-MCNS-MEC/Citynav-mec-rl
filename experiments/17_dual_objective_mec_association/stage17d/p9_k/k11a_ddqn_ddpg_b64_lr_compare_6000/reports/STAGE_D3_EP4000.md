# K11-A-DDQN-B64-LR1e3-6000 — Stage Report Episode 4000

- Generated: 2026-12-28 12:17:52
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 4000 / 6000 (stage milestone 4000); full inherited+new history rows=4053

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.050000000000000044
- Reward M100={'reward': 0.6322841458824712, 'sr': 49.0, 'lat': 129.4133864848236, 'cum': 5598.480084728382}; Reward M200={'reward': 0.6260318264146691, 'sr': 51.5, 'lat': 137.28297442916946, 'cum': 6201.934208877287}
- Last500 summary: {"n": 500, "avg_reward": 0.6120372339994546, "sr_pct": 48.4, "L_success_ms": 146.3470780159363, "C_success_ms": 6723.973096699131, "sle_train": 0.3246280320406454, "q_mean": 0.9358467900442456, "td_abs_mean": 0.014023903036911884, "critic_loss_mean": 0.0001981940479969647, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9358467900442456, |TD| mean=0.014023903036911884, critic_loss mean=0.0001981940479969647, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.6120372339994546 | 0.6068492376693432 |
| SR (%) | 47.8 | 48.4 | 47.8 |
| Success single-step latency (ms) | 174.79105850725662 | 146.3470780159363 | — |
| Success cumulative latency (ms) | — | 6723.973096699131 | — |

- Integrity preview: rows=4053, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9225644469261169, Q max=1.002345323562622, |TD| last500 mean=0.014020482355728746, critic_loss last500 mean=0.00019812199653824791, actor_loss last500 mean=None, grad_norm last500 mean=0.006822740932460874
- Action concentration last500: entropy mean=0.5771701767592022, max_node_share mean=0.4852890356337785

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep4000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep4000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep4000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep4000.json`
