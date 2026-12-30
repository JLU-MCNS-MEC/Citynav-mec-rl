# Resource Policy Change — 2026-12-30 ~17:52 BJT

- Original K12-Joint-B launch policy: max 2 own processes per GPU and max 6 own total; resource-aware free-memory thresholds.
- User directive (2026-12-30 ~17:52 BJT): “不用非得每卡最多两个我们的进程，有足够的资源也可以变成多个，充分利用GPU资源就可以” — per-GPU own process count is **not hard-capped**; use additional own processes on a GPU when resources suffice.
- Implemented in `scripts/j_ops_b.py`: total own processes still max 6 (one per algorithm, no duplicates); per-GPU own count removed as a hard cap; admission requires free memory ≥13000 MiB for first own process on a GPU and ≥12000 MiB before an additional own process (headroom for ~8.2 GB process + safety margin); one launch per 10s loop, 30s same-GPU cooling stagger retained.
- Action: scheduler restarted with patched script (old service PID 419313 terminated; training processes untouched/reparented); SAC-Original launched GPU1 pid436440 at 17:51:00, DQN-Original launched GPU0 pid436818 at 17:51:10; all six algorithms running; no other user/experiment process touched.
- GPU0 at 17:51: 3 own processes (PPO pid419326, TD3 pid420567, DQN pid436818), used ~18.5/32.6 GB, free ~13.7 GB; GPU1 at 17:51: 3 own processes (SAC pid436440, DDQN pid421151, DDPG pid419766), used ~20.4/32.6 GB, free ~11.8 GB; GPU2 other-user tasks untouched, free ~9.6 GB (below additional-launch headroom).
