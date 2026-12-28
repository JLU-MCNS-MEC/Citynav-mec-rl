# K11-A-SAC-Entropy-PPO-F

Independent K11-A supplement (training + authorized evaluation only). It does **not** modify, stop, restart, or overwrite prior experiments (`k11a_ddqn_ddpg_b64_lr_compare_6000`, PPO-E-LR5, Baseline-Final, NetDepth-FixedLR, PPO improvement/diagnostic, etc.) or other users' tasks.

## Scope

1. **SAC target-entropy sensitivity**: `K11-A-SAC-Entropy03` (sac_eta=0.3) and `K11-A-SAC-Entropy07` (sac_eta=0.7), 4000 episodes, seed 42, fresh Episode-0, [256,256,256], Batch 128, actor/critic/alpha-optimizer LR fixed 1e-4, alpha init 3e-4, min 1e-5, max 1e-3, auto-alpha on, tau=0.005, gamma=1. Only `sac_eta` differs from the historical 3-layer SAC baseline; baseline sac_eta=0.5 first 4000 rows are reused read-only. Checkpoints at Ep3000/3500/4000 evaluated on the same Dev-300 deterministic diagnostic. **No Val-Seen/Val-Unseen/Test/auto-6000** for SAC.
2. **TD3 late-checkpoint re-screen + new full Val-Seen**: no TD3 retraining. Candidates strictly >3000: 3500, 4000, 4500, 5000, 5500, 6000. 12-point consistency audit confirms six distinct checkpoints/actors/logits but identical deterministic Dev-300 trajectories (every decision MEC node 5 / expert small; policy saturation). C1_LATE_3500_6000 selects Episode 3500 by tie rules. Fresh full 2498 Val-Seen is stored under `td3_c1_late/val_seen_2498_ep3500` separate from old Ep1000 test.
3. **PPO-F**: `K11-A-PPO-F` dual-value success/latency decomposition + sample-level asymmetric PPO clipping, 6000 episodes, seed 42, fresh Episode-0, hidden [256,256], ActorCritic17 actor path unchanged, LR 5e-4 -> 1e-4 linear over 4000 then 1e-4, original PPO hyperparameters/env/state159/action10/K10-A reward unchanged, no PPO-E mask/SEML/RAGA prior/heuristics. Late C1 3500–6000 on Dev-300, then full 2498 Val-Seen for selected checkpoint.
4. **D1/D2 five-algorithm training plots** once prior D1 and D2 both complete 6000 episodes, using only real histories; plus PPO-F six-algorithm/PPO-family plots after training.

## Unified training metrics

Episode reward is raw training environment `episode_reward` (K10-A `G=0.1*S+0.9*(1-L/400)`); M100/M200 are arithmetic means over last 100/200 complete episodes; final training reward is last 500 episodes (6000-run 5501–6000; 4000-run 3501–4000); also last1000 reward, reward M100 std in last1000, last500 SR, last500 successful-task mean single-step latency, last500 training SLE proxy `SR*(1-0.9*L_success/400)` with SR in 0–1; last1000 reward trend. Training SLE proxy is not a closed-loop result.

## Paths and files

- Server run root: `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f`
- Server logs: `/data/citynav_mec/logs/p9_k/k11a_sac_entropy_ppo_f`
- Configs/protocol audit: `configs/config.json`, `CONFIG_AUDIT.md`, `audit/`
- PPO-F preflight tests: `audit/ppo_f_preflight_tests.json`; TD3 audit: `td3_c1_late/TD3_CHECKPOINT_CONSISTENCY_AUDIT.md`
- Active scripts: `scripts/sf_ops.py` (GPU scheduler), `sf_watchdog.py`, `sf_autopilot.py`, `sf_state.py`, `sf_sac_train.py`, `pf_train.py`, `sf_eval_worker.py`, `pf_eval_worker_ppof.py`, `sf_analysis.py`, `sf_plots.py`, `sf_report.py`, `sf_finalize.py`, `sf_git_push.py`.
- Large checkpoints remain on server only; paths and SHA-256 recorded in manifests/audits. No `.pt` committed to Git. Only this experiment's files are staged selectively (never `git add .`, no force push).

## Preflight status

- Config audit: 23/23 pass (`audit/config_audit.json`).
- PPO-F unit/preflight tests: all pass (`audit/ppo_f_preflight_tests.json`).
- TD3 12 checks: all pass (`audit/td3_checkpoint_consistency_audit.json`); selected Ep3500.
