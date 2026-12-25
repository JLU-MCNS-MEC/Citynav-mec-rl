# K11-A-PPO-Diagnostic

Frozen diagnostic analysis of K11-A PPO (Episode 6000 main; Episodes 1000-6000 stage trend) for UAV-MEC dual-objective association. No model training, no checkpoint reselection, no parameter updates; original reward/state/action/evaluation unchanged.

- Final report: `K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md`
- Audits: `reports/PPO_IMPLEMENTATION_AUDIT.md`, `reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md`, `reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md`, `reports/PHYSICAL_PRIOR_UTILIZATION_DIAGNOSTIC.md`
- Figures: `plots/` (7 figures PNG 320dpi + PDF + `plots/source/*.csv` + `scripts/diag_plot.py`)
- Main data: `data/` (18 main CSV/JSON + branch states/rows + compressed detailed step CSV)
- Acceptance: `final_status/ACCEPTANCE_CHECKLIST.md`
- Server raw trajectory logs: `/data/citynav_mec/runs/p9_k/k11a_ppo_diagnostic/jobs/`
- Branch: `exp/citynav-mec-fixed50m-topdown`; historical experiments untouched; no SWGA directory restored.
