# P9-C inverse-delay reward experiments

Two independent reward modes with the same lambda=0.3:

- C1 (`p9_c1_inverse_success_gated/`): G = S + 0.3*S*10000/(D+1000); failed = 0.
- C2 (`p9_c2_inverse_no_success_gate/`): G = S + 0.3*10000/(D+1000); failures keep
  the inverse term.

All reward is on the terminal transition, so episode return equals the
formula. Trainer: `scripts/train_p9c.py` (isolated copy; P9-A untouched).
Each algorithm directory contains history/dev/train logs/config/checkpoints;
large checkpoints stay server-side.

**C2 early-failure risk:** the specified denominator has no stabilizer; a very
short failure receives a large reward (observed max 43.9 on P9-A data). The
formula is intentionally not modified; monitor early-failure shortening.

Execution order: C1/C2 six runs → only after all are terminal, P9-B (linear
0.4) may start. P9-B must not be launched early.
