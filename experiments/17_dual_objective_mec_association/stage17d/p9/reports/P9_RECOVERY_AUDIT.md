# P9 recovery audit

Checked: 2026-12-03 14:12 (server local)

## Real state

- Git branch: `exp/citynav-mec-fixed50m-topdown`; P9 files are untracked/new,
  P7/P8 are not modified.
- Running P9 training/smoke/resume Python processes: **none**.
- tmux: only the unrelated `citynav_mec_hetero_rl` session; no `p9_train`.
- GPU: 656 MiB used / 31,445 MiB free, 0% utilization; no P9 process.
- Formal P9 `runs/dqn|ppo|sac` are empty; no formal `last.pt`/`best.pt`/
  `history.jsonl`/`dev.jsonl` exists. No interrupted formal training to resume.
- Light files present: P9 reward, updates, trainer, tests, smoke histories,
  task configs, reports. Checkpoints exist only under `runs/resume_test/*`.

## Exit code 144

The 144 came from the Claude background *waiting shell* being terminated at
the harness's 120 s foreground limit, not from a Python trainer crash. The
smoke histories have 40/40 episodes for DQN/SAC and 40 + final residual row
for PPO; all produced finite updates. Full evidence:

- DQN 40 rows, last `effective_updates=86`, finite loss/TD/grad.
- PPO 40 rows + residual update record, finite actor/value losses and KL.
- SAC 40 rows, last `effective_updates=148`, finite losses, alpha 2.95e-4.
- No NaN/Inf/OOM or illegal-action errors in `runs/smoke_*/train.log`.

## PPO/SAC resume results

- DQN: PASS — resumed ep20→35 matches uninterrupted ep21–35 exactly
  (`RESULT {"ok": true, "full": 15, "resume": 15}`).
- SAC: PASS after adding CUDA RNG state to checkpoints; replay, alpha,
  optimizers, task pointer and RNG all restored.
- PPO: first attempt FAILED. Root cause: the save-only test ran with
  `--episodes 20`, so the trainer treated ep20 as the end of training and
  performed a **final residual rollout update** before writing `last.pt`.
  The uninterrupted 35-episode run did not perform that update. The resumed
  run therefore started from a different policy and diverged at ep21.
  This is a test-harness artifact, not a PPO state-restoration bug.
  Fix: `--no-final-residual` for save-only checkpoints; rerun is in progress.
  CUDA RNG state is now saved/restored (needed by both PPO and SAC).

## Checkpoints present

Only `runs/resume_test/{dqn,ppo,sac}/{save,full,resume}/last.pt` exist. They
are validation artifacts and are **not** formal training checkpoints. No
`best.pt` exists. They remain on the server and are not pushed.

## Can continue vs. redo

- Continue: reward/update/trainer code, unit tests, smoke histories, baseline
  report, task configs.
- Redo: PPO resume test only (with `--no-final-residual`); then formal
  training from episode 1 (no formal run exists yet).
- No running process was killed by this audit.
