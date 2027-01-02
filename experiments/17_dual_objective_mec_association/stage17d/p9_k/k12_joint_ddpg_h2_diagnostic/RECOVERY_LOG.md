# K12-Joint-DDPG-H2-Diagnostic Recovery Log

- 2027-01-02 Experiment initialized; strict offline scope; read-only historical data audit and replay-union cache construction completed; no historical file modified; no training or closed-loop test started.

## 2027-01-02 10:10-10:40 K12-Joint-DDPG-H2-Diagnostic offline diagnostic script fixes (no model/training changes)
- D4 replay worker first run: sampled counterfactual branch double-called env.perceive()/build_state_joint causing predictor feature drift and nav action mismatch on ep2001/5001; fixed by reusing next_percept_ready/next_s_ready/next_meta_ready; reran 3 shards clean (36 episodes/2160 states): state/reward/latency/remaining-energy max abs diff 0, nav/expert/terminal mismatches 0, pollution events 0.
- D3b supplement: Critic highest-Q expert attribution misused pair column index (0/1) as node id; fixed to historical selected expert of the same-expert pair; reran.
- D4 analyze: same-action candidate set is a superset of same-expert pair; corrected semantics of additional optimization headroom (regret_action >= regret_expert by construction); did not alter any physics/data.
- D5: nested next_state_diff fields parsing fixed; added fine-grained field-group stats; reran; no data change.
- D6: parameter trajectory prev index bug, conditional-bound/tanh exact saturation stats, gradient nonzero-update direction split, and trajectory freeze summary added; reran; no model parameters modified (read-only checkpoint loading).
- D7 plots: syntax/KeyError fixes and layout adjustments; all figures regenerated from real diagnostic JSON/CSV.
- No retraining/resume/gradient update/closed-loop/Dev-300; no historical result modified; no data deleted.

## 2027-01-02 10:46 K12-Joint-DDPG-H2-Diagnostic 30-min reporter bug fix
- d_reporter.py first run at 10:27:57 failed with TypeError/UnboundLocalError in item 19/20 completion expression (None/loop variable) and did not write PROGRESS_LATEST; ops/watchdog remained healthy. No diagnostic data/model affected.
- Fixed reporter completion-expression, D4 same-action metric key, and D6 progress wording; ran `--once` manually to write 21-item `reports/PROGRESS_LATEST.md` and `reports/PROGRESS_LOG.md` at 10:46; acceptance report will be appended after final verification. Own services stopped at 10:46 and recorded in final_status/SERVICES_CLEANED.json.
