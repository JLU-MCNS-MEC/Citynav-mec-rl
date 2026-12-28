# TD3 C1_LATE_3500_6000 Re-selection

- Generated: 2026-12-28 10:32:03
- Protocol: candidates 3500/4000/4500/5000/5500/6000; Episode 3000 and earlier excluded.
- Six checkpoint SHA256 all distinct; each was actually loaded in its own prior Dev-300 process with distinct `model_param_sha256_at_start` and separate journal; all pass audit.
- All six produce exactly identical Dev-300 rows/decisions (every service decision: MEC node 5 / expert small; max_node_share=1.0). Logits differ across checkpoints on the seeded 500-state probe (max abs diff up to 0.958455), but argmax is identically action5 everywhere (policy saturation).
- This is confirmed genuine policy concentration, not checkpoint reuse/path/cache/export/mapping bug.
- Selected checkpoint: **Episode 3500** (`/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt`, SHA256 `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`) by tie rules (all avg_reward 0.6229209586567609; SR 46.33333333333333%; latency 139.35846045125663 ms; earliest eligible episode).
- No retraining, no network/weight/reward modification; new Val-Seen output will be stored separately from old Episode 1000 test.
