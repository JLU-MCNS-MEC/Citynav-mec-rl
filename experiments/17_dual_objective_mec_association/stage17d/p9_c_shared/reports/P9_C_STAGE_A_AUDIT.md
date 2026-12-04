# P9-C Stage A audit

Time: 2026-12-03 19:32 (server local)

## Existing experiment state

- P9-A (`stage17d/p9`) is the only P9 experiment directory present. There are
  no `P9-7`, `P9-8` or `P9-9` directories under `stage17d`; those reports
  cannot be inspected in this checkout.
- P9-A SAC is still running and was not modified:
  `train_p9.py --algorithm sac --episodes 4000 --eval-every 500 --out runs/sac`,
  about 1,939/4000 episodes at audit time.
- P9-A DQN/PPO are complete. Their four curves and raw records are pushed in
  commit `c8a17aa4b`.
- GPU at audit: about 28.0 GB used / 4.1 GB free while P9-A SAC plus one smoke
  process run; no OOM.

## Reward implementation audit

1. P9-A emits one scalar per step: `-0.3*D_coll/10000` plus the success bonus
   on a successful terminal. P9-C deliberately changes to an episode-level
   terminal reward (see below).
2. P9-A success bonus is only on `done and env.success`; no failure bonus.
3. P9-A failure episodes still accumulate step delay cost. P9-C1 gives a
   failed episode exactly 0; P9-C2 gives the inverse-delay term to failures.
4. `D_i` is `env.cumulative_coll_latency_ms`, the full sum of actually
   executed edge–MEC services in the episode.
5. Latency Regret at each decision is
   `candidate_latency[selected] - min(candidate_latency[feasible])`.
   Episode aggregation is the mean over decisions; MA100 uses the same
   per-episode series. No new metric is introduced.
6. P9-A DQN/PPO/SAC share the same reward. P9-C1/C2 share one reward class and
   differ only in the success gate.
7. P9-A LR schedules (DQN 1e-4→3e-5; PPO/SAC 3e-4→1e-4 over 4000), DQN
   epsilon 1→0.05, and the corrected target-sync/update cadence are retained.

## P9-C reward and parameters

Chosen once for both modes:

- lambda = 0.3 (same scale as P9-A delay weight)
- D0 = 1000 ms (C1 stabilizer only; C2 keeps the specified D_i denominator)

C1: `G = S + 0.3*S*10000/(D+1000)`; failed = 0.
C2: `G = S + 0.3*10000/D`; failures keep the inverse term.

All reward is emitted on the terminal transition; intermediate rewards are 0.
Thus the episode return exactly equals the cumulative formula. DQN n-step,
PPO GAE and SAC replay therefore all see the same sparse terminal return.

## Numerical check

On P9-A raw episodes (S,D):

| Mode | mean all | success mean | failure mean | min | max | failures > 1.1 |
|---|---:|---:|---:|---:|---:|---:|
| C1 DQN | 0.827 | 1.532 | 0.000 | 0.000 | 3.804 | 0 |
| C2 DQN | 1.290 | 1.973 | 0.490 | 0.064 | **43.916** | 113 |
| C2 PPO | 1.312 | 1.939 | 0.444 | 0.059 | **43.916** | 94 |
| C2 SAC | 1.471 | 2.048 | 0.803 | 0.056 | **45.224** | 80 |

Per-D values for success (C1, C2):
6s: 1.4286 / 1.5000; 8s: 1.3333 / 1.3750; 10s: 1.2727 / 1.3000;
12s: 1.2308 / 1.2500; 15s: 1.1875 / 1.2000.

**C2 risk identified:** because the specified denominator has no stabilizer,
a rare very-short failure (D≈0.06–0.1 s) receives a reward up to 43.9, and
80–113/4000 historical failures would exceed 1.1. The formula is kept as
specified (not silently changed); C2 will be monitored for early-failure
shortening. C1 cannot receive a failure reward by construction.

## Scheduling

- P9-A SAC remains untouched and keeps one GPU slot while it runs.
- One C smoke/full run can use the other slot now.
- After P9-A SAC exits, up to two C runs run concurrently, paired by algorithm
  (C1/C2 DQN, then C1/C2 PPO, then C1/C2 SAC).
- Each run has an isolated directory and Checkpoint; no P9-A path is reused.
- P9-B is not started until all six C runs finish or are explicitly closed.

## 2026-12-04 correction after recovery review

Control-variable check found that C2 had been implemented as
`S + 0.3*10000/D` (no D0), while C1 used `D+D0`. C2 had **not started formal
training**; only its smoke records used the old formula. Before any C2 formal
episode, C2 was corrected to:

`G_C2 = S + 0.3*10000/(D+1000)`

so C1 and C2 now differ only in the success gate. C1-DQN's already-started
C1 rewards are unchanged. Old C2 smoke files are being overwritten by a
corrected smoke run; no C2 formal data is affected.

With D0=1000, the success rewards are identical in C1/C2:
6/8/10/12/15 s = 1.4286/1.3333/1.2727/1.2308/1.1875. C2 failure rewards are
0.4286/0.3333/0.2727/0.2308/0.1875. On historical P9 episodes, C2 failure
max is 2.77 (very short failures) and 49–64/4000 failures exceed 1.1; this
residual early-failure risk is documented and monitored, but is much smaller
than the previous no-D0 implementation (max 43.9).
