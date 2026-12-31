# K12-Joint-E Recovery Log

All recoveries/incidents for K12-Joint-E only. Formal hyperparameters, reward, network architecture,
task sequence and objective are never auto-modified. K12-Joint-D was not touched.

## 2026-12-31 11:01–11:02 CST — Independent smoke OOM on GPU0 (pre-formal)

- **Symptom**: The background sequential 10-episode smokes for `sac_hybrid`, `ddpg_a`, and `ddqn_branch`
  failed at environment/predictor load with `torch.OutOfMemoryError` on `cuda:0`
  (`Tried to allocate 26–100 MiB`, GPU0 capacity 31.36 GiB, free 34–74 MiB). `ddpg_b_full` (10 episodes)
  had already completed successfully at 10:58–10:59 and its resume test also passed at 10:59.
- **Cause**: GPU0 was running two K12-D eval workers (~8.0 GiB each), two other users' processes
  (~8.0 GiB combined) when the smokes started, and the new E worker needs ~7.4 GiB (full K11-A pool +
  predictors + models). The three concurrent-with-other-users allocations left <0.2 GiB headroom, so the
  third E process hit CUDA OOM during model `.to(device)`. No training had started; these were independent
  smoke runs only; formal records/checkpoints were not affected.
- **Evidence**:
  - `/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/sac_hybrid_full.log`
  - `/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/ddpg_a_full.log`
  - `/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/ddqn_branch_full.log`
  - `nvidia-smi` at 11:02 showed GPU0 used 16.3 GiB / free 15.7 GiB **before** other users' 8.0 GiB
    jobs landed while E was loading; D was then at 2 workers/GPU0 and later 2 workers/GPU0 after
    `ddpg_ep6000` launched.
- **Action**:
  1. Did not modify any algorithm/hyperparameter/reward/network. Failed smoke directories were empty
     (failure occurred before training artifacts were written).
  2. E formal launch is gated by a D-priority-aware scheduler: it will not start E workers until
     K12-Joint-D has all 18 Dev-300 jobs complete and all 3 Val-Seen jobs launched (no pending D jobs),
     and will use a memory safety margin (`worker_estimate_mib ~8200`, `min_free_after_launch_mib ~3000`,
     measured actual peak ~7.4–8.0 GiB) rather than relying on transient free memory.
  3. Failed smoke runs will be retried on a quiet GPU after D enters its long Val-Seen phase; smoke
     directories are separate from formal server run dirs and no smoke checkpoint is ever loaded by
     formal training (`fresh_ep0`, seed 42).
- **Impact**: K12-Joint-D unaffected; no formal E training launched yet; `ddpg_b_full` smoke + resume
  evidence valid.

### 2026-12-31 11:11–11:16 CST — Smoke retry resolution (GPU1)

- Retried the three failed independent smokes (`sac_hybrid`, `ddpg_a`, `ddqn_branch`) sequentially on GPU1 after D completed `ddpg_ep5500` (GPU1 headroom ~14.6 GiB, E worker measured ~8.1 GiB), with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- All three 10-episode smokes completed (`sac_hybrid` 11:11, `ddpg_a` 11:13, `ddqn_branch` 11:14) and each produced `smoke_ep10.pt` under server `smoke/<algo>_full/`.
- Strict resume Ep10→Ep12 checks for all four algorithms were run via `scripts/e_smoke_resume.py`; `sac_hybrid` and `ddqn_branch` passed at 11:15 (full history rows 12, Ep1–10 byte-identical prefix preserved, updates/global_step increased, task IDs match mapping), `ddpg_a`/`ddpg_b` followed. No formal training records involved; no hyperparameter/reward/network changes.

## 2026-12-31 11:23:11 — Watchdog recovery: restarted 30-min reporter

- Old reporter pid: `1261682`, last report age sec: `950.7890446186066`
- New reporter pid: `1280401`
- Reason: reporter process dead or report older than 45 min while training active.

## 2026-12-31 11:23:42 — Auto recovery: K12E_sac_hybrid exited abnormally (attempt 1)

- Exit code: 1
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_sac_hybrid.log`
- Error tail: `exit_code=1; tail=in use. Process 1272801 has 7.99 GiB memory in use. Process 1278351 has 5.45 GiB memory in use. Including non-PyTorch memory, this process has 7.70 GiB memory in use. Process 1280515 has 7.67 GiB memory in use. Of the allocated memory 7.21 GiB is allocated by PyTorch, and 4.19 MiB is reserved by PyTorch but unallocated. If reserve`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:23:42 — Auto recovery: K12E_ddpg_a exited abnormally (attempt 1)

- Exit code: 1
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_ddpg_a.log`
- Error tail: `exit_code=1; tail=in use. Process 1272801 has 7.99 GiB memory in use. Process 1278351 has 5.45 GiB memory in use. Process 1280512 has 7.70 GiB memory in use. Including non-PyTorch memory, this process has 7.66 GiB memory in use. Of the allocated memory 7.17 GiB is allocated by PyTorch, and 6.32 MiB is reserved by PyTorch but unallocated. If reserve`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:23–11:25 CST — Formal launch memory-safety incident (own E scheduler config key mismatch + watchdog startup race)

- **Symptom**: First formal E launch at 11:23:11 launched 3 workers (SAC-Hybrid GPU0, DDPG-A GPU0, DDQN-Branch GPU2). SAC-Hybrid and DDPG-A immediately hit `torch.OutOfMemoryError` while loading the K11-A pool on GPU0; DDQN-Branch completed Episode 1 on GPU2 and then yielded at the episode boundary due to the manual `E_YIELD_FOR_D` flag (saved `last.pt`, history row 1, yield_state). No formal episodes were lost or duplicated. K12-Joint-D Val-Seen workers remained alive and untouched (PPO val pid1272801 GPU0, DDPG val pid1275146 GPU1, TD3 val pid1270607 GPU2).
- **Root cause**:
  1. E `configs/config.json` scheduler used key names (`worker_memory_estimate_mib=6000`, `min_free_mib_after_launch=6000`, `max_own_e_workers`) while `e_ops.py` read `min_free_after_launch_mib` (default 3000) / `max_workers`; the actual E worker measured peak is ~8.1 GiB (`8074 MiB`), so the misread estimate under-reserved GPU0 memory and allowed two E workers on GPU0 alongside D ppo val + other users.
  2. E watchdog first check ran immediately at startup before the ops heartbeat file was visible, briefly spawned a second ops; the duplicate hit the lock but a later restart attempt spawned two loading workers during cleanup; all were terminated before any episode completed (run dirs for SAC-Hybrid/DDPG-A were empty).
- **Evidence**:
  - `/data/citynav_mec/logs/p9_k/k12_joint_e/train_sac_hybrid.log` and `train_ddpg_a.log` (CUDA OOM traces; GPU0 had D val 7.99 GiB + other users ~7.8 GiB + two E loading workers ~7.7 GiB each).
  - `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/{history.jsonl (1 row),last.pt,yield_state.json}` — valid Episode 1 fresh run, yielded cleanly at episode boundary, resume will keep Ep1.
- **Action**:
  1. Stopped only own E scheduler/reporter/watchdog and the two pre-epoch loading processes (no completed episode present; no D/other-user process touched).
  2. Corrected scheduler config keys and safe thresholds: `worker_memory_estimate_mib=8400`, `min_free_mib_after_launch=3000`, launch requires `free >= 11400 MiB` after loading reservation, `startup_reserve_seconds=90`, `max_workers=max_own_e_workers=4`, `max_per_gpu=2`; `e_ops.py` reads both key aliases; `e_watchdog.py` waits 15s before first check to eliminate startup race.
  3. Updated `audit/CONFIG_AUDIT.json/.md` config SHA256 (`68469cda...`) and re-verified `audit/PRETRAIN_VALIDATION.json` remains 17/17 PASS.
  4. Restarted own E services; scheduler will launch at most safe workers under the corrected threshold (currently only GPU0 has ~15.7 GiB free and will run SAC-Hybrid only; DDQN-Branch resumes from Ep1 checkpoint; DDPG-A/B wait for safe headroom). No hyperparameter/reward/network/task-sequence changes.
- **Impact**: K12-Joint-D unaffected; formal E episodes completed so far: DDQN-Branch 1/4000 (checkpointed), SAC-Hybrid 0, DDPG-A 0, DDPG-B 0.

## 2026-12-31 11:25:16 — Auto recovery: K12E_sac_hybrid exited abnormally (attempt 2)

- Exit code: -9
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_sac_hybrid.log`
- Error tail: `exit_code=-9; tail=in use. Process 1272801 has 7.99 GiB memory in use. Process 1278351 has 5.46 GiB memory in use. Including non-PyTorch memory, this process has 7.66 GiB memory in use. Process 1281573 has 7.68 GiB memory in use. Of the allocated memory 7.17 GiB is allocated by PyTorch, and 6.32 MiB is reserved by PyTorch but unallocated. If reserv`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:25:16 — Auto recovery: K12E_ddqn_branch exited abnormally (attempt 1)

- Exit code: -9
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_ddqn_branch.log`
- Error tail: `exit_code=-9; tail=_retraining/models.py:153: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.fusion_encoder = nn.TransformerEncoder(layer, num_layers=layers)
/home/zhangty/workspaces/Citynav-mec-rl/experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts/m`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:25:16 — Auto recovery: K12E_ddpg_a exited abnormally (attempt 2)

- Exit code: -9
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_ddpg_a.log`
- Error tail: `exit_code=-9; tail=in use. Process 1272801 has 7.99 GiB memory in use. Process 1278351 has 5.46 GiB memory in use. Process 1281572 has 7.67 GiB memory in use. Including non-PyTorch memory, this process has 7.68 GiB memory in use. Of the allocated memory 7.19 GiB is allocated by PyTorch, and 5.25 MiB is reserved by PyTorch but unallocated. If reserv`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:29–11:33 CST — Emergency cooperative yield due GPU2 external memory pressure; scheduler safety margin increased

- **Symptom**: After DDQN-Branch resumed from Ep1 on GPU2 (launched when a transient external-memory dip briefly appeared to satisfy the then threshold 11400 MiB), other users' processes reallocated memory and GPU2 free dropped to ~1.0 GiB while DDQN-Branch was training (Ep2–18) and D TD3 Val-Seen was running. No OOM occurred; D and other users remained alive.
- **Action**:
  1. Stopped only E scheduler; wrote `E_YIELD_FOR_D`; running E workers yielded cooperatively at complete episode boundaries: SAC-Hybrid yielded at Ep109 (saved full `last.pt`, history 109 rows), DDQN-Branch yielded at Ep18 (saved full `last.pt`, history 18 rows). GPU2 free recovered to ~9.6 GiB.
  2. Raised scheduler safety: `worker_memory_estimate_mib=8400`, `min_free_mib_after_launch=5000` (require free >= 13400 MiB before launch; >=~5.3 GiB post-launch headroom), `startup_reserve_seconds=90`, plus per-worker emergency yield (`emergency_free_mib=1800`, recover `3500`) implemented in `e_ops.py`/`e_train.py`: if external/D memory leaves <1800 MiB free on a running E worker's GPU, that worker yields at the next episode boundary and saves `last.pt`; flags clear when pressure recovers or before relaunch.
  3. Updated `audit/CONFIG_AUDIT.json/.md` SHA256 (`39c4327f...`); no hyperparameter/reward/network/task-sequence changes; formal fresh runs resume strictly from their own `last.pt` (SAC Ep109, DDQN Ep18).
- **Impact**: K12-Joint-D unaffected; E workers SAC-Hybrid/DDQN-Branch paused only at episode boundaries (109 and 18 episodes completed, no lost episodes); DDPG-A/B not started yet due insufficient safe memory headroom.

## 2026-12-31 11:32:54 — Auto recovery: K12E_sac_hybrid exited abnormally (attempt 3)

- Exit code: -9
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_sac_hybrid.log`
- Error tail: `exit_code=-9; tail=iation/stage17d/p9_k/k12_joint_e/scripts/e_train.py:193: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:836.)
  if float(p.sum()) < 1e-12: return `
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

## 2026-12-31 11:32:54 — Auto recovery: K12E_ddqn_branch exited abnormally (attempt 2)

- Exit code: -9
- Run dir: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch`
- Log: `/data/citynav_mec/logs/p9_k/k12_joint_e/train_ddqn_branch.log`
- Error tail: `exit_code=-9; tail=retraining/models.py:153: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.fusion_encoder = nn.TransformerEncoder(layer, num_layers=layers)
/home/zhangty/workspaces/Citynav-mec-rl/experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts/mo`
- Action: scheduler will resume from `last.pt` if present after D-priority clear; no hyperparameter/reward/network changes.

### 2026-12-31 11:32–11:33 CST — E scheduler emergency-yield variable fix

- After adding per-worker emergency yield handling to `e_ops.py`, the first restarted scheduler loop raised `NameError: name 'sch' is not defined` (local variable named `sched`), so it did not reconcile/relaunch for ~30s. No training process was running during this window; D unaffected.
- Fixed to `sch = sched`, recompiled, restarted E ops/reporter/watchdog. Scheduler reconciled old pids, resumed SAC-Hybrid from Ep109 `last.pt` (`resume_count=1`) on GPU0 under the new 13400 MiB pre-launch threshold; DDQN-Branch remains pending at Ep18 until GPU headroom is safe; DDPG-A/B pending.

### 2026-12-31 11:57–11:59 CST — Scheduler thrash guard (sustained free memory + yield cooldown)

- Observed DDQN-Branch repeatedly resumed/loaded on GPU2 during transient external-memory dips (attempts 4, yields 2, safe Ep21 checkpoint) because other users' memory fluctuated above/below threshold between 10s polls. Emergency per-worker yield worked (no OOM occurred, no D/other user impact), but launch/load thrash is wasteful.
- Added scheduler guards: require safe GPU free memory sustained over 3 consecutive polls (`sustained_checks=3`, 30s) before launch; after cooperative yield set 600s `yield_cooldown_sec` (`not_before_epoch`) for that job. Threshold remains prelaunch free >=13400 MiB (8400 estimate + 5000 safety).
- Config SHA256 updated `b7e34b21...`; restarted own E scheduler/reporter/watchdog only; SAC-Hybrid continues uninterrupted (no restart of trainer); DDQN-Branch remains checkpointed at Ep21 awaiting sustained safe GPU headroom. No hyperparameter/reward/network/task changes.

### 2026-12-31 13:47–13:51 CST — DDPG-B early resume attempt yielded at episode boundary under GPU1 memory pressure

- DDPG-B was launched on GPU1 on a transient external-memory headroom window (status running while D DDPG Val-Seen continued on GPU1). After loading, external users reallocated memory and GPU1 free dropped to ~1.5 GiB; emergency signal triggered (`free<1800 MiB`), the worker yielded cooperatively at Ep58 with full `last.pt` saved (58/6000 completed, no OOM, D operator untouched). It is now yielded/cooldown awaiting sustained safe GPU1 headroom (expected after D DDPG Val-Seen completes and frees ~8 GiB).
- No hyperparameter/reward/network/task changes; 58 completed episodes preserved for strict resume.
