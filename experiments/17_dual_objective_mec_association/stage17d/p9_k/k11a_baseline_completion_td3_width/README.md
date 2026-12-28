# K11-A Baseline Completion, TD3 Width & Standard DQN (independent experiment)

- Experiment: `K11-A-Baseline-Completion-TD3-Width`
- Repo dir: `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_completion_td3_width`
- Server runs: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width`
- Server logs: `/data/citynav_mec/logs/p9_k/k11a_baseline_completion_td3_width`
- Four trainings: SAC-S3 resume 4000→6000 (new task `K11-A-SAC-S3-Eta03-AlphaMax003-6000`, strict full-state resume, no reset), Standard DQN fresh Ep0 6000 (`K11-A-DQN-B64-LR1e3-6000`, aligned to DDQN-D3 except Standard DQN target), TD3-T3 128-128-128 fresh 5000, TD3-T4 128-256-128 fresh 5000 (training-only, no C1/Val-Seen for T3/T4).
- Formal DRL baselines & closed-loop: PPO = `K11-A-PPO-LR5-Decay` (reuse verified Dev-300, re-rank four candidates; new Val-Seen for newly selected Ep4000), DDQN=D3 `K11-A-DDQN-B64-LR1e3-6000`, DDPG=D2 `K11-A-DDPG-B64-LR5e5-6000`, Standard DQN new, SAC=S3 resumed-6000. Fixed strategies Min-Latency, Max-Quality-SR, RAGA-SR reused (verified 2498-task journals).
- Supplement directive applied 2026-12-28 20:40: **C1_CANDIDATES = [3500,4000,4500,5000] only**; prior >5000 or <=3000 results excluded from formal comparison; training continues to original targets; training reward curve specs x0–5000/y0.5–0.8/M100-M150-M200 1×3; final training reward stat = mean(raw episode reward 4501..5000).
- Independent automation: `scripts/bc_ops.py` (3-GPU scheduler, adopts running jobs, no duplicate launch), `bc_state.py` (monitor + 30-min report), `bc_watchdog.py` (5-min, 45-min stale report repair), `bc_autopilot.py` (C1 selection, exports/pipeline), `bc_pipeline.py` (staged selective Git pushes).
- Full C1 candidate/selection reports, Val-Seen per-task results, Figures 1–11 and final report generated after each stage; large checkpoints/replay remain on server with SHA manifest.
