# K11-A-DDQN-DDPG-B64-LR-Compare-6000

Independent K11-A fixed-LR comparison experiment (**training only**; no Dev-300 / C1 / Val-Seen / Val-Unseen / Test / closed-loop / new PPO-SAC-TD3 / fixed-policy tests).

## Four tasks

| ID | Task | Algorithm | Hidden / Batch | Fixed LR | Episodes | Seed | Initialization |
|---|---|---|---|---:|---:|---:|---|
| D1 | K11-A-DDQN-B64-LR5e5-6000 | DDQN (true Double DQN) | [256,256,256] / 64 | 5e-5 | 6000 | 42 | Strict resume from prior K11-A-DDQN-DDPG-B64-LR5e5 Ep5000 checkpoint (policy/optimizer/target/replay/RNG/state preserved; history 1–5000 verbatim inherited, new 5001–6000) |
| D2 | K11-A-DDPG-B64-LR5e5-6000 | DDPG (original single critic) | [256,256,256] / 64 | 5e-5 | 6000 | 42 | Strict resume from prior K11-A-DDQN-DDPG-B64-LR5e5 Ep5000 checkpoint (same strict semantics) |
| D3 | K11-A-DDQN-B64-LR1e3-6000 | DDQN (true Double DQN) | [256,256,256] / 64 | 1e-3 | 6000 | 42 | Fresh Episode-0 random initialization, no historical weights/replay |
| D4 | K11-A-DDPG-B64-LR1e3-6000 | DDPG (original single critic) | [256,256,256] / 64 | 1e-3 | 6000 | 42 | Fresh Episode-0 random initialization, no historical weights/replay |

All other hyperparameters/reward/state/action/experts/predictors inherit K11-A-DDQN-DDPG-B64-LR5e5 (K10-A reward `G=0.1*S+0.9*(1-L/400)` via original code; gamma=1, warmup=2000, replay=50000, update_every=4, epsilon 1.0→0.05 over 4000 then 0.05, tau=0.005, target_sync=200, n-step=5, Adam, ReLU, no LR scheduler/decay/warmup; DDQN true Double DQN; DDPG original single critic; no Dueling/PPO-E mask/SEML/heuristic changes).

## Paths

- Server run root: `/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000`
- Server logs: `/data/citynav_mec/logs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000`
- Large checkpoints remain on server; SHA-256 and paths recorded in `checkpoint_manifest.csv` and `audit/training_export_summary.json`. No `.pt` weights are committed.
- Active scripts: `scripts/cmp_ops.py`, `cmp_watchdog.py`, `cmp_state.py`, `cmp_stage.py`, `cmp_autopilot.py`, `cmp_analysis.py`, `cmp_plots.py`, `cmp_audit.py`, `cmp_report.py`, `cmp_finalize.py`, `bb_train.py`, `bb_nets.py`, `bb_metrics.py`, `bb_common.py`, `bb_git_push.py`. (Other `bb_*.py` files copied from the prior experiment are inactive reference copies; only `bb_train.py`/`bb_nets.py`/`bb_metrics.py`/`bb_common.py`/`bb_git_push.py` are imported.)

## Deliverables

- Final report: `K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md`
- Completion manifest: `K11A_DDQN_DDPG_B64_LR_COMPARE_6000_COMPLETION_MANIFEST.json`
- Acceptance checklist: `ACCEPTANCE_CHECKLIST.md`
- Figures 1–6 (320 dpi PNG + vector PDF + source CSV + manifest): `plots/`, `plots/source/`
- Training window/diagnostics/action-concentration CSVs: `data/`
- LR/Batch/resume/checkpoint audits: `LR_BATCHSIZE_AUDIT.md`, `lr_batchsize_audit.csv`, `RESUME_CONTINUITY_AUDIT.md`, `audit/`, per-task gzip logs/exports `ddqn_5e5/`, `ddpg_5e5/`, `ddqn_1e3/`, `ddpg_1e3/`
- Recovery log: `RECOVERY_LOG.md`; final status: `FINAL_STATUS.md`

## Reproduce analysis (after training)

```bash
PY=/home/zhangty/envs/citynav-mec/bin/python
$PY -I scripts/cmp_audit.py --task all
$PY -I scripts/cmp_analysis.py
$PY -I scripts/cmp_plots.py
$PY -I scripts/cmp_report.py
$PY -I scripts/cmp_finalize.py --stage prepare
```
