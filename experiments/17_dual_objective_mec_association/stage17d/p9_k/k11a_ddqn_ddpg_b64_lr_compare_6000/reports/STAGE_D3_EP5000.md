# K11-A-DDQN-B64-LR1e3-6000 — Stage Report Episode 5000

- Generated: 2026-12-28 13:01:09
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 5000 / 6000 (stage milestone 5000); full inherited+new history rows=5020

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.6441737359479797, 'sr': 50.0, 'lat': 128.184735189893, 'cum': 5561.034008355746}; Reward M200={'reward': 0.6492485072494586, 'sr': 49.0, 'lat': 126.8910190717502, 'cum': 5457.986922058743}
- Last500 summary: {"n": 500, "avg_reward": 0.6492523052146947, "sr_pct": 52.400000000000006, "L_success_ms": 132.0210325400192, "C_success_ms": 5910.810702284032, "sle_train": 0.36834720263531734, "q_mean": 0.9227870018438683, "td_abs_mean": 0.014260988106335273, "critic_loss_mean": 0.0002135665169790714, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9227870018438683, |TD| mean=0.014260988106335273, critic_loss mean=0.0002135665169790714, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.6492523052146947 | 0.6406358643248912 |
| SR (%) | 47.8 | 52.400000000000006 | 47.0 |
| Success single-step latency (ms) | 174.79105850725662 | 132.0210325400192 | — |
| Success cumulative latency (ms) | — | 5910.810702284032 | — |

- Integrity preview: rows=5020, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9345506429672241, Q max=1.002345323562622, |TD| last500 mean=0.014236378133296966, critic_loss last500 mean=0.00021307105296000374, actor_loss last500 mean=None, grad_norm last500 mean=0.006705122764687985
- Action concentration last500: entropy mean=0.4812029622091692, max_node_share mean=0.5528973634393303

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep5000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep5000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep5000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep5000.json`
