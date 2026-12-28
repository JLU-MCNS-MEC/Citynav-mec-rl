# K11-A-DDQN-B64-LR1e3-6000 — FINAL Task Report Episode 6000

- Generated: 2026-12-28 13:45:34
- Note: **COMPLETED 6000-episode task snapshot**; training-only, no closed-loop evaluation; cross-task final audit/report is separate.
- Task: D3 / DDQN-1e-3 / algorithm=ddqn / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 6000 / 6000 (stage milestone 6000); full inherited+new history rows=6000

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.05
- Reward M100={'reward': 0.630205360618486, 'sr': 50.0, 'lat': 143.50851486698235, 'cum': 4961.766140991422}; Reward M200={'reward': 0.6174027810205821, 'sr': 45.5, 'lat': 141.1333665613263, 'cum': 5702.381440679145}
- Last500 summary: {"n": 500, "avg_reward": 0.6233645158760571, "sr_pct": 45.0, "L_success_ms": 136.21469042584556, "C_success_ms": 5918.083689583611, "sle_train": 0.31208262594383135, "q_mean": 0.9358646708954748, "td_abs_mean": 0.013262110258222106, "critic_loss_mean": 0.00018729166215228506, "actor_loss_mean": null}

## Stability snapshot (last500)

- Q mean=0.9358646708954748, |TD| mean=0.013262110258222106, critic_loss mean=0.00018729166215228506, actor_loss mean=None

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5484648636091017 | 0.6233645158760571 | 0.6295045627758278 |
| SR (%) | 47.8 | 45.0 | 48.9 |
| Success single-step latency (ms) | 174.79105850725662 | 136.21469042584556 | — |
| Success cumulative latency (ms) | — | 5918.083689583611 | — |

- Integrity preview: rows=6000, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=True
- Stability full: Q last=0.9337761402130127, Q max=1.002345323562622, |TD| last500 mean=0.013261051271110774, critic_loss last500 mean=0.0001873494123283308, actor_loss last500 mean=None, grad_norm last500 mean=0.006544225798919797
- Action concentration last500: entropy mean=0.49429796484305794, max_node_share mean=0.54772908643347

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_2500.pt', 'stage_3000.pt', 'stage_3500.pt', 'stage_4000.pt', 'stage_4500.pt', 'stage_500.pt', 'stage_5000.pt', 'stage_5500.pt', 'stage_6000.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep6000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D3_ep6000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D3_ep6000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D3_ep6000.json`
