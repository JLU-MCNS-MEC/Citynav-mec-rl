# K11-A-DDQN-B64-LR1e3-6000 — Stage Report Episode 2000

- Generated: 2026-12-28 10:50:26
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 2000 / 6000 (stage milestone 2000); full inherited+new history rows=2086

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.5251187796949237
- Reward M100={'reward': 0.5744108846096762, 'sr': 54.0, 'lat': 164.2362527357524, 'cum': 6371.366477536563}; Reward M200={'reward': 0.5700921247886604, 'sr': 52.5, 'lat': 165.40661032167506, 'cum': 7227.065359245263}
- Last500 summary: {"n": 500, "avg_reward": 0.567969905878243, "sr_pct": 50.6, "L_success_ms": 165.73526636379717, "C_success_ms": 7575.2019030606625, "sle_train": 0.3173103992448169, "q_mean": 0.9278907735184972, "td_abs_mean": 0.013842837294062457, "critic_loss_mean": 0.00019921043564085793, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9278907735184972, |TD| mean=0.013842837294062457, critic_loss mean=0.00019921043564085793, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.567969905878243 | 0.5643550254883666 |
| SR (%) | 47.8 | 50.6 | 50.3 |
| Success single-step latency (ms) | 174.79105850725662 | 165.73526636379717 | — |
| Success cumulative latency (ms) | — | 7575.2019030606625 | — |

- Integrity preview: rows=2086, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9232450723648071, Q max=1.002345323562622, |TD| last500 mean=0.01384147402830422, critic_loss last500 mean=0.00019913348322734236, actor_loss last500 mean=None, grad_norm last500 mean=0.008383452543523162
- Action concentration last500: entropy mean=0.8542239739816336, max_node_share mean=0.28145002342004355

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep2000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep2000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep2000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep2000.json`
