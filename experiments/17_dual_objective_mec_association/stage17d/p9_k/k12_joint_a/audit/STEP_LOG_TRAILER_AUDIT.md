# Step Log Gzip Trailer Audit (2026-12-30, target 4000)

- Background: training was stopped at durable Ep4000 checkpoints by the target watcher (SIGTERM). Raw trainer processes do not get a chance to close the append-mode `steps.jsonl.gz` gzip writer, so all six raw step logs lack the final gzip end-of-stream trailer (gzip -t reports unexpected EOF). All per-episode flushes are intact.
- Full decompression audit (tolerant reader, 2026-12-30 17:03 BJT):
  - ppo: 270,108 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON lines
  - sac: 284,217 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON
  - ddqn: 266,476 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON
  - ddpg: 276,362 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON
  - dqn: 269,483 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON
  - td3: 231,736 lines, 4,000 unique episodes, max/last episode 4000, 0 invalid JSON
- Handling: raw files are retained unchanged (SHA/size in reports/raw_step_log_manifest.csv). `j_common.tolerant_gzip_lines` yields all complete decoded lines and treats only missing-trailer EOF / BadGzipFile as clean end; j_analysis and j_plots use this tolerant reader. Other gzip/JSON errors still raise. Step feasibility audit re-verifies P/B bounds/domain/deadline/energy across all lines. No step data beyond Ep4000 was present; history/updates/offline logs were trimmed/verified at Ep4000.
