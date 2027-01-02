# K12-Joint-DDPG-H2-Diagnostic

Strictly offline diagnostics for DDPG-H2 (primary) with DDPG-C / DDPG-D auxiliary controls: D1 same-expert min-latency selection, D2 same-expert latency regret, D3 Critic Q ranking, D4 cross-expert action equivalence, D5 same-expert counterfactual feasibility, D6 DDPG-D collapse diagnosis.

- No training, no continuation, no gradient updates, no Dev-300 C1, no Val-Seen/Unseen/Test closed-loop testing, no reward/state/action changes, no historical file modification, no automatic next-stage training.
- Historical data read-only: H2/C/D checkpoints, replay buffers, step/history logs, frozen stage14r experts, original environment/reward/physics code.
- Large replay/state caches remain server-side under `/data/citynav_mec/runs/p9_k/k12_joint_ddpg_h2_diagnostic/cache/`; repo records paths/sizes/SHA256 in `data/cache_manifest_*.json` and `audit/STATE_SOURCE_MANIFEST.json`.
- See `audit/DATA_AVAILABILITY.md`, `audit/ENV_AND_REWARD_AUDIT.md`, `audit/MATH_DEFINITIONS.md`, `audit/validation_physics.json`, and final report `K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md`.

## Final deliverables (2027-01-02)
- Final report: `K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md` (conclusions first, H2 vs C core table, Q1-Q12, six diagnostics, limitations, recommendations, deliverables paths).
- Figures 1-8: `plots/*.png` (320dpi), `plots/*.pdf`, `plots/source/*_source.csv` and reproducible `plots/source/*_source.py` / `scripts/d07_plots.py`; manifest `plots/figures_manifest.json`.
- Stage reports: `stages/STAGE1_REPORT.md` ... `stages/STAGE5_REPORT.md`; progress log: `reports/PROGRESS_LOG.md`, `reports/PROGRESS_LATEST.md`; anomalies/fixes: `RECOVERY_LOG.md`; reproduction: `REPRODUCE.md`.
- Final acceptance/status: `final_status/acceptance_checklist.json` (14 items), `completion_manifest.json`, `checkpoint_manifest.json`, `GITHUB_VERIFY.json`, `SERVICES_CLEANED.json`.
- Own monitoring services/processes/tmux session and 30-min cron reminder are stopped/deleted; other experiments and historical files untouched.
