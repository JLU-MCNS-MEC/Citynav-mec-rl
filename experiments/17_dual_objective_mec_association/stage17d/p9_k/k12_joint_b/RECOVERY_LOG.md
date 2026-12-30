# K12-Joint-B Recovery Log

- 2026-12-30 17:45:45: report stale (None) -> refreshed rc=0

- 2026-12-30 17:49-17:52: Built K12-B export/analysis/plots/final-report/pipeline/cleanup scripts; fixed route-aware checkpoint origin metadata in j_train.py for future restarts (running processes untouched); verified formal Route B Ep1–4000 prefix byte-identical to K12-A source and Route A DDQN Ep1 actual LR=1e-4, epsilon=1.0.
- 2026-12-30 17:51-17:52: Per user mid-turn directive, relaxed scheduler per-GPU own process cap to memory-aware admission (max6 total retained); restarted scheduler only (training untouched); SAC-Original launched GPU1 pid436440 17:51:00 and DQN-Original GPU0 pid436818 17:51:10; all six algorithms running; see docs/RESOURCE_POLICY_CHANGE.md.
