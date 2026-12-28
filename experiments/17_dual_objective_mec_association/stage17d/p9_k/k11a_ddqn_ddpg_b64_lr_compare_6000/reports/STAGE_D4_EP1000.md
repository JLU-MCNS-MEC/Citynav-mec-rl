# K11-A-DDPG-B64-LR1e3-6000 — Stage Report Episode 1000

- Generated: 2026-12-28 09:57:29
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 1000 / 6000 (stage milestone 1000); full inherited+new history rows=1005

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.7626781695423857
- Reward M100={'reward': 0.5613039553805421, 'sr': 45.0, 'lat': 168.5125938691076, 'cum': 8516.627131902818}; Reward M200={'reward': 0.5684271053154683, 'sr': 47.5, 'lat': 166.35114934660314, 'cum': 7994.3363113399755}
- Last500 summary: {"n": 500, "avg_reward": 0.5709774496768434, "sr_pct": 52.400000000000006, "L_success_ms": 166.60028205801092, "C_success_ms": 7499.7433156370125, "sle_train": 0.3275782674536052, "q_mean": 0.6804052925109864, "td_abs_mean": 0.020828917352482677, "critic_loss_mean": 0.0006882782154152113, "actor_loss_mean": -0.6831672796010971}

## Stability snapshot (last500)

- Q mean=0.6804052925109864, |TD| mean=0.020828917352482677, critic_loss mean=0.0006882782154152113, actor_loss mean=-0.6831672796010971

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.5709774496768434 | 0.5600434059746205 |
| SR (%) | 47.599999999999994 | 52.400000000000006 | 50.0 |
| Success single-step latency (ms) | 176.41306433238893 | 166.60028205801092 | — |
| Success cumulative latency (ms) | — | 7499.7433156370125 | — |

- Integrity preview: rows=1005, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.8007462024688721, Q max=0.8527703881263733, |TD| last500 mean=0.020828917352482677, critic_loss last500 mean=0.0006940875547006727, actor_loss last500 mean=-0.6831672796010971, grad_norm last500 mean=0.018839325195572652
- Action concentration last500: entropy mean=0.8796349588051011, max_node_share mean=0.27941283692976515

- Checkpoints present: ['stage_1000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep1000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep1000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep1000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep1000.json`
