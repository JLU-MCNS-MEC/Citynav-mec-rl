# P9-D code audit

## Confirmed C3 implementation defect

All C3 `effective_config.json` files and checkpoint configs record
`delay_weight: 0.3`, not the documented 1.0. `train_c3.py` defaults
`--delay-weight` to 0.3, and the launch scripts did not override it. The
observed mean latency reward (~-2.5) matches 0.3; with weight 1.0 it should be
about -8.5. C3 results are therefore 0.3-weight results and are not directly
comparable to P9-D 1.0 results.

## Other checks

- C3 reward uses ms cumulative latency, step differences, success only at
  terminal, 100-episode history fixed at episode start, state 129, gamma1.
- Replay/PPO buffers store the actual per-step reward; terminal handling and
  masks passed the prior C3 tests.
- P9-D fixes: reward class default1.0, trainer default1.0, launch command
  explicit 1.0, effective_config and checkpoint config record it, resume
  rejects a different weight.
- P9-D disables Dev evaluation/best-on-Dev; checkpoint/MA100 use only training
  histories. No old C3 checkpoints are reused; agents start fresh.
