# K12-Joint-C — Network Depth Ablation for Joint MEC Association, Transmit Power and Bandwidth Optimization

- **Running status**: all three fresh training jobs finished 6000/6000 each (18000/18000, 100%); no active training process; own ops scheduler still running pending final cleanup after verification. No next-stage experiment started.
- **Progress**: 18000/18000 new episodes (100%); six depth groups analyzed (complete Ep1–6000); Figures 1–8 complete (PNG300dpi + PDF + source CSV + script); final report and 21-item acceptance complete.
- **ETA**: 已全部交付，无后续自动任务。
- **Final acceptance**: final_passed_remote_verified (21/21)
- **GitHub**: repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`, final verified stage commit `3b3e4e0d7629c0db53cb2f19f39cae73e8ecf1c6`
- **Final report**: [K12_JOINT_C_FINAL_REPORT.md](K12_JOINT_C_FINAL_REPORT.md)
- **Plots**: [plots/](plots/) (+ `plots/plots_manifest.json`, source CSV/scripts under `plots/source/`)
- **Data**: [data/](data/); **audit**: [audit/](audit/); **scripts**: [scripts/](scripts/); **final status**: [final_status/](final_status/)
- **Server checkpoints/logs**: `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/` (large `.pt` files remain server-only; SHA256 in `final_status/checkpoint_manifest.csv/json`)

## Experiment design

- Only three new fresh training jobs, seed42, Episode 0→6000, no historical weights/optimizer/replay:
  - C1 **PPO-3x256**: hidden `[256,256,256]` shared ActorCritic trunk; all other PPO hyperparameters inherited from PPO-LR5-Decay.
  - C2 **DDPG-2x256**: hidden `[256,256]` Actor/Critic/Target Actor/Target Critic; all other DDPG hyperparameters inherited.
  - C3 **TD3-2x256**: hidden `[256,256]` Actor/Twin Critics/targets; all other TD3 hyperparameters inherited.
- Frozen: 159-d K11-A state, 10 MEC candidates, 5 frozen experts + 2 predictors + visual encoder + expert SR prior, deployment/channel/pathloss/400ms deadline/energy/feasibility; joint action (m,P,B) with P∈[0.05,0.2]W, B∈[2,10]MHz; K10-A reward `G=0.1*S+0.9*(1-L/400)`, gamma=1; shared 1000-task × 6-round mapping (1000 tasks × 6 rounds; identical SHA to K12-A/B).
- Historical control groups: K12-A Ep1–4000 + K12-B full-state continuation Ep4001–6000, merged 6000 each (PPO-2x256, DDPG-3x256, TD3-3x256). Historical Ep1–4000 prefix byte-identical to K12-A; K12-B full-state continuation effective configs confirm unchanged hidden dims/hyperparameters; caveat documented.
- Scope: training-only basic statistics and plots; no closed-loop/Dev-300/C1/Val-Seen/Val-Unseen/Test; no fixed-resource/new-reward/extra-seed/full-counterfactual/deterministic offline diagnostic; single seed (42); not statistical-significance or closed-loop results.

## Deliverables

- `K12_JOINT_C_FINAL_REPORT.md` — conclusions first, answers all 19 questions, per-algorithm analysis, all six groups retained, historical continuation caveat.
- `plots/fig1..fig8` — exact 8 figures + full-range reward variants where needed, PNG300dpi + PDF, source CSV + reproducible script in `plots/source/`.
- `data/` — 12×500 windows, last500 Ep5501–6000, last1000 Ep5001–6000, depth pairs, unified 2×256/3×256, resources, stability diagnostics.
- `audit/` — historical baseline audit, network architecture/parameter comparison, config consistency, gradient flow, pretrain validation 16/16, completeness/LR/reward audit.
- `training/`, `stages/`, `reports/` — full/partial histories (csv.gz), rolling windows, stage exports at 1500/3000/4500/6000, training execution record.
- `final_status/` — acceptance_checklist.json, final_audit.json, completion_manifest.json, checkpoint_manifest.csv/json, GITHUB_VERIFY.json, REPRODUCE.md.
- `REPRODUCE.md` — reproduction steps; no overwriting of server histories.
