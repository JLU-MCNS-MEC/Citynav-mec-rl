# K12-Joint-D RECOVERY_LOG

- Initialized: 2026-12-31 10:25:59

## 2026-12-31 10:25:59 — ops scheduler missing/dead
- Action: restarted ops pid=1219163
- Detail: old_pid=None time=2026-12-31 10:25:59

## 2026-12-31 10:25:59 — Watchdog initial startup race (own ops state not yet written)
- Action: watchdog attempted to launch `d_ops.py`; duplicate instances exited on `ANOTHER OPS HOLDS LOCK`; the single intended tmux ops process started at 10:26:00 and was healthy.
- Detail: no data/result impact; state written normally (`ops_state.json`). Watchdog false-positive startup event recorded for transparency.

## 2026-12-31 10:26:35–10:27:45 — GPU 1 OOM on TD3 ep3500/ep4000 startup due to other users' 21–25 GiB occupancy
- Issue: initial scheduler memory check used only current free memory at launch time and did not reserve for concurrently loading workers; two TD3 workers were placed on GPU1 where other users left only ~6.5–9 GiB free; both raised `torch.cuda.OutOfMemoryError` during expert-pool/predictor loading (no task results written; no other user process touched).
- Action: stopped only the two own OOM-loop TD3 worker processes (pids 1221482, 1221485; verified cmdline = own `d_eval_worker.py --algorithm td3 --device cuda:1`), updated `scripts/d_ops.py` and `configs/config.json` scheduler policy to require `memory_free_mib >= 13000` and reserve `8500 MiB` per newly launched (<75 s) own worker per GPU; max 2 own workers/GPU, max 6 own total; restarted own ops scheduler; TD3 jobs rescheduled only on GPUs with safe headroom. No other experiment/user process was terminated or modified.
- Detail: PPO ep3500/ep4000 (GPU0) and DDPG ep3500/ep4000 (GPU2) continued uninterrupted with completed tasks preserved; TD3 partial journals were empty at OOM; resume validation intact. Recovery record appended manually after verifying logs/state.
