# K11-A-DDPG-B64-LR1e3-6000 — Stage Report Episode 2000

- Generated: 2026-12-28 10:51:20
- Note: **in-progress stage snapshot**; not final completion audit and not a closed-loop result.
- Task: D4 / DDPG-1e-3 / algorithm=ddpg / fixed LR=0.001 / Batch=64 / [256,256,256] / mode=fresh_ep0
- Progress: reached Episode 2000 / 6000 (stage milestone 2000); full inherited+new history rows=2066

## Last row / rolling metrics

- Last recorded LR=0.001 (actor=0.001, critic=0.001), batch=64 (actual=64), epsilon=0.5251187796949237
- Reward M100={'reward': 0.5739730281983347, 'sr': 48.0, 'lat': 161.9761415319028, 'cum': 6021.301377563629}; Reward M200={'reward': 0.5702766420223427, 'sr': 47.5, 'lat': 163.6280465684756, 'cum': 7062.1504176031185}
- Last500 summary: {"n": 500, "avg_reward": 0.5741655961190015, "sr_pct": 49.0, "L_success_ms": 163.37923589900868, "C_success_ms": 7458.389452676678, "sle_train": 0.3098743924213429, "q_mean": 0.9221739288568497, "td_abs_mean": 0.0073151790630072355, "critic_loss_mean": 7.811538909272182e-05, "actor_loss_mean": -0.9232011709213257}

## Stability snapshot (last500)

- Q mean=0.9221739288568497, |TD| mean=0.0073151790630072355, critic_loss mean=7.811538909272182e-05, actor_loss mean=-0.9232011709213257

## Full-task metrics preview (real history up to this milestone)

| Metric | First500 | Last500 | Last1000 |
|---|---:|---:|---:|
| Avg Reward | 0.5491093622723976 | 0.5741655961190015 | 0.5729042282541955 |
| SR (%) | 47.599999999999994 | 49.0 | 49.3 |
| Success single-step latency (ms) | 176.41306433238893 | 163.37923589900868 | — |
| Success cumulative latency (ms) | — | 7458.389452676678 | — |

- Integrity preview: rows=2066, LR deviation rows=0, batch deviation rows=0, nonfinite=0, DONE=False
- Stability full: Q last=0.9351742267608643, Q max=0.9599723815917969, |TD| last500 mean=0.0073151790630072355, critic_loss last500 mean=7.797399925402715e-05, actor_loss last500 mean=-0.9232011709213257, grad_norm last500 mean=0.005631651669532378
- Action concentration last500: entropy mean=0.7301569543174673, max_node_share mean=0.48113056865401754

- Checkpoints present: ['stage_1000.pt', 'stage_1500.pt', 'stage_2000.pt', 'stage_500.pt']
## Artifacts

- Curve PNG: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep2000_curves.png`
- Curve PDF: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/stage_D4_ep2000_curves.pdf`
- Source CSV: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/plots/source/stage_D4_ep2000_curves_source.csv`
- Stage JSON: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/data/stage_D4_ep2000.json`
