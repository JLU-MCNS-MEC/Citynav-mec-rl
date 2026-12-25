# K11-A-NetSize — Original 256-256 Baseline Reuse Audit

Generated at: 2026-12-25 20:25:15

- **Audit overall: PASS**; task order aligned across 4 original algorithms (episodes 1–4000): **True**.
- Source: original K11-A decayed-learning-rate histories in `/data/citynav_mec/runs/p9_k/k11/...` (DDQN with historical key dqn, DDPG) and `/data/citynav_mec/runs/p9_k/k11a_ext/...` (TD3, SAC). Full files have 5000 rows; **only rows Episode 1–4000 are used as [256,256] baseline**; FixedLR data forbidden/not used; 5000-row final metrics not compared to 4000-episode results.
- Baseline history/effective_config file paths and SHA256 are in `audit/baseline_source_manifest.csv`; raw files were read-only and never modified.

| Algorithm | Source total rows | Cut rows | Episode 1–4000 contiguous | SHA ok | LR sched max err | Epsilon sched max err | Max reward identity err | Avg Reward (1–4000) | SR (1–4000) | L_success (ms) | C_success (ms) | Audit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DDQN | 5000 | 4000 | True | True | 0.00e+00 | 0.00e+00 | 1.28e-15 | 0.588731 | 0.5010 | 157.3372 | 7144.8448 | PASS |
| DDPG | 5000 | 4000 | True | True | 0.00e+00 | 0.00e+00 | 9.44e-16 | 0.612009 | 0.5018 | 148.7000 | 6613.0816 | PASS |
| TD3 | 5000 | 4000 | True | True | 0.00e+00 | 0.00e+00 | 1.17e-15 | 0.604600 | 0.4410 | 150.6531 | 5960.2825 | PASS |
| SAC | 5000 | 4000 | True | True | 0.00e+00 | 0.00e+00 | 6.66e-16 | 0.669381 | 0.4155 | 118.0358 | 4466.7221 | PASS |

Notes: Baseline first 4000 rows preserve exact task order, seeds, reward definition, SR/latency definitions, epsilon scheduling. M100 curves for the baseline will be computed from Episode 100–4000 only using the original per-episode data (no re-averaging of M100, no extra smoothing). Original DDQN history has algorithm key `dqn` but actual update is Double DQN (`updates_p9.dqn_target`).
