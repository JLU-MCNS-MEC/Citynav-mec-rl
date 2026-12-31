# K12-Joint-C Stage 2 — Formal Training Launch Record & Actual Effective Configurations

- Generated: 2026-12-31 09:15:17 (Beijing)
- Status: all three formal training jobs COMPLETED 6000/6000; no active C training process.
- Progress: PPO 6000/6000 (100%), DDPG 6000/6000 (100%), TD3 6000/6000 (100%); total new episodes 18000/18000 (100%). ETA: training finished 2026-12-31 02:42:17 BJT.
- Scheduler: `scripts/j_ops_c.py` (memory-aware multi-per-GPU, max 3 own processes; 30s same-GPU cooling); all three launched on GPU 1 as memory headroom permitted (no modification to other users/experiments; no K12-A/B training was running).
- No resume, no historical DRL weights/optimizer/replay loaded: fresh Episode 0 seed=42.

## Launch / completion records (from server ops_state.json)

| Algo | Task | Route | GPU | Start (BJT) | End (BJT) | Duration | History rows | Unique episodes | DONE episode | Final LR actor/critic | Final epsilon |
|---|---|---|---:|---|---|---|---:|---:|---:|---|---:|
| PPO-3x256 | K12-Joint-C-PPO-3x256 | C | None | 2026-12-30 21:02:54 | 2026-12-31 01:46:28 | 4h43m34s | 6000 | 6000 | 6000 | 9.999999999999999e-05/9.999999999999999e-05 | None |
| DDPG-2x256 | K12-Joint-C-DDPG-2x256 | C | None | 2026-12-30 21:25:34 | 2026-12-31 02:42:17 | 5h16m43s | 6000 | 6000 | 6000 | 5e-05/5e-05 | 0.05 |
| TD3-2x256 | K12-Joint-C-TD3-2x256 | C | None | 2026-12-30 21:03:05 | 2026-12-31 00:58:53 | 3h55m48s | 6000 | 6000 | 6000 | 0.0001/0.0001 | 0.05 |

## Exact launch commands (recorded in fresh_origin.json)

- **PPO-3x256**: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_train.py --algorithm ppo --episodes 6000 --seed 42 --device cuda --out /data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-PPO-3x256` (fresh_origin time 2026-12-30 21:03:15; initialization: independent random initialization from Episode 0 seed=42; no historical DRL weights/optimizer/replay loaded)
- **DDPG-2x256**: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_train.py --algorithm ddpg --episodes 6000 --seed 42 --device cuda --out /data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256` (fresh_origin time 2026-12-30 21:25:56; initialization: independent random initialization from Episode 0 seed=42; no historical DRL weights/optimizer/replay loaded)
- **TD3-2x256**: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_c/scripts/j_train.py --algorithm td3 --episodes 6000 --seed 42 --device cuda --out /data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256` (fresh_origin time 2026-12-30 21:03:26; initialization: independent random initialization from Episode 0 seed=42; no historical DRL weights/optimizer/replay loaded)

## Actual effective configuration highlights (run-dir effective_config.json; full copies in training/effective_config_*.json)

| Algo | hidden_dims | state_dim | action_space | action_dim | P range (W) | B range (MHz) | reward | alpha/beta/d_ref | gamma | seed | fresh start/end | tasks SHA | mapping SHA |
|---|---|---:|---|---|---|---|---|---|---|---:|---|---|---|---|
| PPO-3x256 | [256, 256, 256] | 159 | joint_3var | hybrid_10x2cont | 0.05–0.2 | 2–10 | K10-A | 0.1/0.9/400.0 | 1.0 | 42 | 0–6000 | `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af` | `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642` |
| DDPG-2x256 | [256, 256] | 159 | joint_3var | hybrid_10x2cont | 0.05–0.2 | 2–10 | K10-A | 0.1/0.9/400.0 | 1.0 | 42 | 0–6000 | `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af` | `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642` |
| TD3-2x256 | [256, 256] | 159 | joint_3var | hybrid_10x2cont | 0.05–0.2 | 2–10 | K10-A | 0.1/0.9/400.0 | 1.0 | 42 | 0–6000 | `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af` | `b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642` |

## Server logs copied (read-only snapshot)

- `reports/server_logs_snapshot/ops_log.txt` (scheduler launch/completion events); `reports/server_logs_snapshot/job_ppo_log.txt`, `job_ddpg_log.txt`, `job_td3_log.txt`; `training/ops_state_snapshot.json` (text snapshots because repository `.gitignore` excludes `logs/` directories).
- Raw server histories/checkpoints/logs remain under `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/`; large `.pt` files are server-only with SHA256 in `final_status/checkpoint_manifest.*`.
