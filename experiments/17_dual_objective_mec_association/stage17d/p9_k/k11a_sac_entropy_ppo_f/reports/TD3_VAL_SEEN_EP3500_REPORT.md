# K11-A TD3 Late C1 Re-Screen + New Full 2498 Val-Seen (Episode 3500)

- Generated: 2026-12-28 15:51:18
- **Independent new evaluation**: `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500` (no sharding; full 2498 Val-Seen). Not the old Ep1000 evaluation; old results remain untouched.
- Completion status: done=True, rows=2498/2498, audit_pass=True. If not done, values are partial real observations and not final.

## 1. Why the six Dev-300 candidate results were identical (truth, audited)

- All six checkpoints (Ep3500/4000/4500/5000/5500/6000) passed 12 consistency checks (`audit/td3_checkpoint_consistency_audit.json`): files/SHAs differ; actor-policy parameter hashes/weights differ; deterministic logits differ across checkpoints; but **argmax action agreement is 100%** across the probed states and **per-task Dev-300 values/journal rows equal**; every Dev-300 decision selected the same MEC node (max_node_share=1.0), so all six Dev-300 metrics are identical (AvgReward=0.6229209586567609, SR=46.3333333333%, success mean single-step latency=139.35846045125663 ms, SLE≈0.3180521383128984).
- Late-training action concentration was also real: episodes 5501–6000 mean max_node_share=0.9545825895019493 (audit `training_concentration`).
- Selection rule C1_LATE_3500_6000 (candidates strictly 3500..6000; exclude <=3000; max unrounded Dev-300 AvgReward; then SR, latency, earlier episode; no Val-Seen/SLE selection): all rewards tied, all SR/latency tied -> **earlier episode 3500 selected**; checkpoint `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt`; SHA256 `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`.

## 2. New full 2498 Val-Seen results (Episode 3500)

| Metric | New Ep3500 Val-Seen (real) | Old Ep1000 Val-Seen reference (read-only) |
|---|---:|---:|
| Rows | 2498/2498 | 2498 |
| AvgReward | 0.6081866908251219 | 0.6081866908251219 |
| SR% | 41.79343474779824 | 41.79343474779824 |
| success single-step latency (ms) | 144.9440854627018 | 144.9440854627018 |
| success cumulative latency (ms) | 6103.170105613283 | 6103.170105613283 |
| SLE / SWSE | 0.28163584597602614 | 0.28163584597602626 |
| audit_pass | True | True |

### Distribution diagnostics (from full per-task journal counts)

- MEC node share: {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 1.0, "6": 0.0, "7": 0.0, "8": 0.0, "9": 0.0}
- MEC global action entropy (normalized H/log10)=-0.0; global max share=1.0
- Per-task normalized action entropy mean=0.0; per-task max node share mean/max=1.0/1.0
- Expert share: {"small": 1.0, "medium": 0.0, "ts": 0.0, "tm": 0.0, "large": 0.0}; expert per-task normalized entropy mean=0.0
- Full per-task results: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500_per_task.csv.gz` (CSV gzip, 2498 rows)

## 3. Metric consistency

- Independent recomputation vs complete.json: {"avg_reward_abs_diff": 0.0, "sr_abs_diff": 0.0, "SLE_abs_diff": 1.1102230246251565e-16}
- Complete metrics snapshot: {"n": 2498, "n_success": 1044, "avg_reward": 0.6081866908251219, "sr": 0.41793434747798236, "sr_pct": 41.79343474779824, "success_avg_single_step_latency_ms": 144.9440854627018, "success_avg_cumulative_latency_ms": 6103.170105613283, "swse": 0.28163584597602626, "lcsr_120": 0.1389111289031225, "lcsr_120_pct": 13.89111289031225}
- Note: SLE/SWSE is the K10-A/K11-A success-latency-effective metric; it is not a reward or C1 selection criterion. Definitions: AvgReward over original task rewards; SR=success/n; success latency averaged over successful tasks only.
