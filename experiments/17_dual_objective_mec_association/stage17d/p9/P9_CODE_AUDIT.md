# P9 code audit

Audit covered the actual P8 entry point and inherited Stage17C/P6/P7 code, not
only config files. Draft files from `exp/stage17d-p9-diagnostics` were reviewed
and reused after fixes.

## DQN

- P6/P7/P8 synced the target only when `total_steps % 200 == 0` at episode
  end; with episodes of variable length this is not 200 gradient updates.
  Fixed: `critic_updates` is incremented per update and the target is copied
  every 200 updates.
- P8 updated once per episode. Fixed: every 4 valid environment steps after
  Replay warmup.
- 5-step Replay flushes at every terminal (including step cap) and never
  carries a window across a task; terminal targets do not bootstrap.
- Action selection returns `None` on an all-zero feasible mask; the trainer
  then terminates via `env.step(None)` and never selects an illegal node.
- Huber loss, gradient clip, LR decay and epsilon 1.0→0.05 retained.
- Diagnostics: Q/Target Q/TD error/action Q range/gradient norm/update and
  target-sync counts.

## PPO

- Native discrete PPO retained. GAE λ changed 0.95→0.99; entropy
  0.01→0.001.
- Rollout 2048, minibatch 128, epochs 4, clip 0.2, target KL 0.02.
- GAE is computed per episode chunk; no advantage/return crosses a terminal.
  Terminal value is zero; a residual rollout at training end bootstraps from
  its own `s2` value once.
- Old log-prob, masked softmax, ratio, non-negative `(r−1)−log r` KL,
  advantage normalization/clip, value loss and gradient clipping are checked.
- Removed inherited `nan_to_num` masking: non-finite rollout/return/advantage
  or loss raises and writes a diagnostic.
- Diagnostics: actor/critic loss, entropy, approximate KL, clip fraction,
  gradient norm, epochs, update count.

## SAC

- P7 initialized `log_alpha=0` (alpha=1.0); P9 uses 3e-4 and clamps to
  [1e-5,1e-3].
- Target entropy is dynamic per state: `0.5*ln(K_feasible)`; states with one
  feasible action are excluded from the temperature update.
- Actor Q values are detached; alpha has an independent optimizer and step.
- Double critic, masked softmax, Huber loss, gradient clipping and every-4-step
  updates.
- Checkpoint resume now handles the `log_alpha` tensor explicitly plus
  `opt_alpha`, critic/target networks and all optimizer states.
- Diagnostics: alpha, entropy, target entropy, environment reward mean/abs,
  entropy bonus, Bellman target, Q values, TD error, max action probability,
  gradient norms.

## Tests

`tests/test_reward.py`, `tests/test_updates.py` (mask, n-step boundary, target
sync, SAC alpha range/update, PPO episode boundary and KL), plus 40-episode
smoke and actual resume tests for each algorithm before formal training.

## Resume and RNG findings

- P9 checkpoints save CPU torch RNG, CUDA RNG, NumPy and Python RNG plus
  replay/PPO rows/task pointer. Without CUDA RNG, PPO/SAC action sampling
  diverged on resume; SAC passed only after this fix.
- A save-only resume test must use `--no-final-residual`; otherwise
  `--episodes N` is interpreted as training completion and PPO consumes its
  residual rollout before saving, which is not the state an uninterrupted
  35-episode run has at episode 20.
- DQN and SAC resume tests pass exactly on episodes 21–35; PPO is being
  rerun with the corrected save-only harness.
