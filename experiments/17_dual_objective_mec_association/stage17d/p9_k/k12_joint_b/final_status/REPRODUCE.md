# K12-Joint-B Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo branch `exp/citynav-mec-fixed50m-topdown`.
- Config: `configs/config.json` (Route A fresh SAC/DDQN/DQN Ep0→4000; Route B full-state continuation PPO/DDPG/TD3 Ep4000→6000; shared tasks/mapping SHA in config).
- Validation: `python scripts/j_validate_b.py`; Route B continuation smoke: `python scripts/j_smoke_route_b.py`; Route B resume audit: `python scripts/j01_route_b_audit.py`.
- For server-only rerun (do not overwrite existing histories): per algorithm `python -I scripts/j_train.py --algorithm <aid> --episodes <end_episode> --out <new_dir> [--resume <source_checkpoint> for Route B initial]`; scheduling via `j_ops_b.py` is memory-aware, max 6 own total, and permits multiple own processes per GPU when free memory headroom suffices (per user directive 2026-12-30 ~17:52 BJT).
- Analysis/plots/reports: `python -I scripts/j_train_export_b.py --final`; `python -I scripts/j_analysis_b.py --mode all`; `python -I scripts/j_plots_b.py --scope all`; `python -I scripts/j_final_report_b.py --scope all`; post-push refresh `python -I scripts/j_final_report_b.py --scope all --post-push`.
- Expected: six algorithms (PPO/DDPG/TD3 6000 merged rows each; SAC/DDQN/DQN 4000 rows each), total new18000, merged30000, Route B prefix Ep1–4000 byte-identical to K12-A source, LR/optimizer/counters/reward/task sequence audits pass, Figures1–9 and final reports present.
- Scope: training basic statistics only; no closed-loop/Dev-300/C1/Val-Seen/Val-Unseen; no full counterfactual/deterministic offline diagnostic; no average budgets/penalties/extra rules. Raw checkpoints/logs remain server-side; large .pt files are not in Git.
