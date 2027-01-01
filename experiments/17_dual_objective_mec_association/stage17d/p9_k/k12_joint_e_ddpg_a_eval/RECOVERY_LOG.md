# K12-Joint-E-DDPG-A-Eval Recovery Log

- 2027-01-01 09:25 (Beijing): experiment created; initial audit passed (strict load 6/6, training reference check, 30/30 deterministic action checks, 18/18 resource-index checks, source-equivalence 64/64, real-env 2-task smoke isolated).

## 2027-01-01 10:21 (Beijing) K12-Joint-E-DDPG-A-Eval correction: candidate-resource diagnostic boundary tolerance (non-result-affecting)

- **Symptom**: after all 6 Dev-300 jobs completed, `a_select.py` rejected 5 checkpoints via in-row diagnostic counter `candidate_resource_illegal_steps` (per-task row counter 1; 17 step flags / 23 candidate-node occurrences across Ep3500/4000/4500/5000/5500).
- **Root cause**: Actor per-node candidate power is computed in the training/eval code from float32 `raw_u`/`p_lo` numpy arrays; at `u=+1` float32 rounding produces candidate `P=0.2000000179 W` (excess 1.79e-8 W), which exceeded the diagnostic check tolerance `P_MAX+1e-8`. This is numeric boundary representation only; the **executed** action is mapped by `env.phys.continuous_to_physical` in float64 and bounded, and every selected step passed the actual env feasibility/deadline/energy checks and exact resource-index check.
- **Independent audit**: scanned all six Dev-300 step logs (117,451 service steps): old tight tolerance counts 23 boundary-epsilon events (max excess 1.788e-8 W, 0 Hz); with physical tolerance 1e-6 W/1 Hz violations = 0; resource-index mismatch (executed P/B vs selected node raw output) = 0; selected action P/B out-of-bounds = 0; all reward/latency/energy identities pass.
- **Fix**: candidate legality tolerance updated to 1e-6 W / 1 Hz in `a_eval_worker.py` and `a_val_analysis.py`; `a_select.py` now performs an independent step-level candidate legality + resource-index audit (`candidate_step_audit.json`) instead of rejecting raw float32 boundary epsilon. Executed action mapping, environment, reward, checkpoint weights, task results and metrics were NOT changed; no completed task needed re-execution. Val-Seen uses the updated worker tolerance.

## 2027-01-01 12:56 K12-Joint-E-DDPG-A-Eval anomaly/recovery: a_val_analysis.py KeyError 'steps_resource_outputs_vary'
- Trigger: Val-Seen 2498/2498 raw task records completed normally; automatic analysis script failed in report formatting/alias lookup (KeyError 'steps_resource_outputs_vary'), rc=2.
- Root cause: candidate diagnostics summary key was named `steps_resource_outputs_vary_across_feasible`, while report text referenced alias `steps_resource_outputs_vary`; computation itself completed and raw worker outputs are unaffected.
- Fix: added alias key in candidate diagnostics summary and updated report reference; re-running analysis on unchanged raw Val-Seen journal/step log only. No worker restart, no re-evaluation, no modification to raw records or metrics.

## 2027-01-01 12:58 K12-Joint-E-DDPG-A-Eval report/audit field fixes after Val-Seen analysis
- Found in generated Val-Seen summary: `checkpoint_sha256` was null because c1_selected_checkpoint.json uses key `selected_checkpoint_sha256`; worker row validation had used the correct SHA (all 2498 rows verified), only summary/out metadata field lookup was wrong. Fixed to read `selected_checkpoint_sha256` with fallback and regenerated analysis outputs.
- `evaluation_audit.json` check `zero_constraint_violations` incorrectly included `step_level_projection` (11654 active projection steps) and would fail despite zero actual violations (deadline/energy/invalid/oob/candidate-illegal/index-mismatch all 0). Corrected the check to actual violation counters and made `all_passed` derived from checks; projection/active constraint counts remain truthfully recorded. Raw Val-Seen journal/step log untouched; analysis-only rerun.

## 2027-01-01 13:00 K12-Joint-E-DDPG-A-Eval a_compare7.py boolean subtraction fix
- First run failed at paired task-level CSV write with `numpy boolean subtract not supported` on success indicator diff. Fixed to integer indicator difference; rerun reads same raw records; no data or metric changes.

## 2027-01-01 13:09 K12-Joint-E-DDPG-A-Eval a_final_verify.py loop variable shadowing fix
- First final acceptance run failed after GitHub remote verification passed (85 files checked, tree match) because loop variable `f` shadowed formatting helper `f()` when building dev summary. Renamed loop variable; no data/metrics affected; rerunning acceptance.
