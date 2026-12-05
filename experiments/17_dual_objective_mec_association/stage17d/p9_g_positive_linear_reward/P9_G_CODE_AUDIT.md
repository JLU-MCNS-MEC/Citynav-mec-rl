# P9-G code audit

- Reward class defaults: delay weight 2.0, success weight 1.0, Dref 35000 ms.
- Trainer defaults match; launch queue passes `--delay-weight 2.0
  --delay-ref-ms 35000` explicitly.
- Effective config and checkpoint config record Dref and both weights.
- Step reward is computed from the actual cumulative delay and stored in DQN
  n-step/SAC replay; terminal compensation is emitted exactly once.
- History fields include success_reward, positive_latency_reward,
  latency_delta_sum, terminal_reward, delay_ref_ms and weights.
- 500m env uses the repaired EpisodeEnv17 coverage path; all masks and DQN/SAC
  action selection use the same candidate table.
- No initial Agent/Replay/optimizer is reused from P9-D/E/F.
