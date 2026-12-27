# K11-A-DDQN-DDPG-B64-LR5e5 — Stage1 Fixed LR & Batch Size Precheck

- Generated (Beijing): 2026-12-27 20:14
- Scope: pre-formal-start checks; final per-update/per-episode/checkpoint audit is
  `LR_BATCHSIZE_AUDIT.md` + `lr_batchsize_audit.csv` generated after Episode 5000.

## 1. Config / Launch Checks

| Check | DDQN (`K11-A-DDQN-B64-LR5e5`) | DDPG (`K11-A-DDPG-B64-LR5e5`) |
|---|---|---|
| Fresh initialization | Ep0, seed=42, no historical weights/optimizer/replay | same |
| Hidden dims | `[256,256,256]` ReLU | same |
| State / Action | 159 / 10 | same |
| Configured batch | 64 | 64 |
| Optimizer init LR | `opt`: 5e-5 | `opt_q`: 5e-5; `opt_pi`: 5e-5 |
| LR schedule | fixed 5e-5 all episodes, no scheduler/warmup/decay | same |
| Historical 3-layer config | B128, LR1e-4 all optimizer groups | same |
| Config consistency audit | PASS (`CONFIG_CONSISTENCY_AUDIT.md`) | PASS |

## 2. Smoke Test (temporary state cleared before formal Ep0 seed42)

Both smoke runs: 1 episode, warmup 8, configured/actual sampled batch=64,
fixed LR=5e-5, device GPU; state never enters formal histories.

| Algo | Updates | First actual update batch | All update batches | Optimizer param-group LRs | `audit_ep1` | Identity error | Pass |
|---|---:|---:|---|---|---|---:|---|
| DDQN | 27 | 64 | 64 | `{"opt":[5e-5]}` | batch=64, lr=5e-5 | ≤5.6e-17 | yes |
| DDPG | 28 | 64 | 64 | `{"opt_q":[5e-5],"opt_pi":[5e-5]}` | batch=64, lr=5e-5 | ≤5.6e-17 | yes |

Smoke state removed from server `smoke/` before formal launch; formal launch
dirs were required empty with fresh seed42 initialization.

## 3. Formal Startup Log Verification (first episodes/updates)

- DDQN: `updates.jsonl` rows show `batch_size=configured=network_input=critic=64`,
  `optimizer_param_group_lrs={"opt":[5e-5]}`; history rows `batch_size=64`,
  `actual_batch_size=64`, `lr=5e-5`, `audit_ep1.json` pass.
- DDPG: `updates.jsonl` rows show `batch_size=configured=network_input=actor=critic=64`,
  `optimizer_param_group_lrs={"opt_q":[5e-5],"opt_pi":[5e-5]}`; history rows
  `batch_size=64`, `actual_batch_size=64`, `lr=5e-5`, `audit_ep1.json` pass.
- Audit episode checkpoints recorded at Episodes 1,100,500,1000,2000,3000,4000,5000.
- No LR override/scheduler or implicit batch scaling implemented in `bb_train.py`.

## 4. Pending Final Audit

`bb_audit.py` will verify all 5000 rows×2 algos, all gradient updates (batch=64,
optimizer LRs=5e-5), update-id contiguity, checkpoints last/stage_500..5000,
optimizer steps, param counts (DDQN 350228 / DDPG 700970), and export
`LR_BATCHSIZE_AUDIT.md`, `lr_batchsize_audit.csv`, `checkpoint_manifest.csv`.
