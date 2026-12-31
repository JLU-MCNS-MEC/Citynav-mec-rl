# K12-Joint-D — Dev-300 C1 Checkpoint Screening and Val-Seen Full Closed-loop Evaluation

- **Running status**: COMPLETED; own services cleaned after remote verification; no retraining; no next-stage experiment.
- **Progress**: Dev-300 5400/5400 tasks (18×300); Val-Seen 7494/7494 tasks (3×2498); total 12894/12894 (100%); Figures1–7 and final report complete.
- **ETA**: 已全部交付；无后续自动任务。
- **Final acceptance**: final_passed_remote_verified (21/21)
- **GitHub**: repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `exp/citynav-mec-fixed50m-topdown`, final recorded stage commit `fdd733d52caf26deb32b765d68fadc10346320ed`
- **Final report**: [K12_JOINT_D_FINAL_REPORT.md](K12_JOINT_D_FINAL_REPORT.md)
- **Plots**: [plots/](plots/) + `plots/plots_manifest.json` + `plots/source/`; **data**: [data/](data/); **audit**: [audit/](audit/); **dev300**: [dev300/](dev300/); **val_seen**: [val_seen/](val_seen/); **final_status**: [final_status/](final_status/)

## Selected C1 checkpoints & Val-Seen (2498 tasks each)

| Algo | Selected Ep | Dev-300 C1 Score | Val Avg Reward | Val SR% | Val Single-step L (ms) | Val Cumulative L (ms) | Val SLE |
|---|---:|---:|---:|---:|---:|---:|---:|

| Algo | Selected Ep | Dev-300 C1 Score | Val Avg Reward | Val SR% | Val Single-step L (ms) | Val Cumulative L (ms) | Val SLE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-2x256 | 6000 | 0.7693 | 0.7684 | 53.52 | 81.711 | 3988.403 | 0.4368 |
| DDPG-2x256 | 5000 | 0.8136 | 0.8105 | 53.64 | 63.649 | 3233.139 | 0.4596 |
| TD3-2x256 | 5500 | 0.7997 | 0.7987 | 42.03 | 62.698 | 2400.977 | 0.3610 |

## Deliverables
- `K12_JOINT_D_FINAL_REPORT.md`; `plots/` (Figures1–7 PNG+PDF+source CSV+script+manifest); `data/`; `dev300/`; `val_seen/`; `audit/`; `reports/`; `final_status/`; `REPRODUCE.md`.
- Raw checkpoints remain original server training dirs; raw step logs/journal remain `/data/citynav_mec/runs/p9_k/k12_joint_d/`; SHA256 manifests in final_status/checkpoint_manifest.*.
