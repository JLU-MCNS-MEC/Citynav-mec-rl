# Scope Change — PPO-F Training Only (2026-12-28 12:29 CST)

User directive (verbatim): "PPO-F可以先不执行C1和闭环测试，只训练就可以了。其他任务照旧"

- PPO-F (`K11-A-PPO-F`) continues its authorized fresh Episode-0 → 6000 training unchanged (seed42, [256,256], LR 5e-4→1e-4 over 4000 then 1e-4, original PPO hyperparams/env/reward/state/action, dual-value weighted branches + sample-level asymmetric clipping).
- Cancelled / not executed for PPO-F: late Dev-300 C1 candidate screening (3500–6000), Dev-300 evaluation, Val-Seen 2498, Val-Unseen/Test and any closed-loop evaluation. No PFDEV job was ever launched (all were pending; they are removed from new scheduler/state).
- Unchanged other tasks: SAC-Entropy03/Entropy07 4000-episode training; SAC Dev-300 diagnostics at Ep3000/3500/4000 (6 new checkpoints; η=0.5 reuse); TD3 12-check consistency audit + C1_LATE_3500_6000 selection Ep3500 + new full 2498 Val-Seen; prior D1–D4 (D1/D2 final reports already pushed; D3/D4 continue independently) and all other experiments/reporting.
- Final deliverables updated accordingly: PPO-F contributes only training curves/metrics/stability/asymmetry diagnostics and comparison plots; no PPO-F C1 or closed-loop claims.
