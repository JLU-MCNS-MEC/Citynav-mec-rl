# P8 progress

Updated: 2026-12-02 19:27

## P7 archive

- No P7 processes; GPU released (656 MiB).
- P7 final commit `613fb16dd`; all P7 reports/data pushed. Large checkpoints
  remain on the server.

## P8 setup complete

- `p8/` directory, `rewards/reward_p8.py`, `scripts/train_p8.py`,
  task files and hash, reward unit test.
- Train order[60:4060] (4000), Dev-300 order[4060:4360] (300); overlap 0;
  hash `12c765cd1f35868b255c3fef296ccc7210b6461b95b8fbd2829840b4d109784d`.
- Reward: r = −0.2·D_coll/10000 + 1[success terminal]; gamma 1.
- Reward unit test PASS.

## Smoke

- DQN 40 episodes: update fired (loss/grad finite).
- PPO 40 episodes: rollout update at ep33, finite.
- DDPG 40 episodes: updates from ep38, finite.
- TD3/SAC 40-episode smoke running.
- No NaN/Inf.

## Baselines / formal training

- Dev-300 fixed-policy baselines (new reward) not started.
- 4,000-episode five-algorithm training not started; waits for smoke and
  baselines.

## 2026-12-02 19:30 — smoke complete; baselines running

- DQN/PPO/DDPG/TD3/SAC 40-episode smoke all made at least one finite update;
  no NaN/Inf/OOM.
- Dev-300 fixed-policy baselines (new reward) started 19:30:
  max_quality + fixed_large first, then max_rate/min_latency/random.
- Formal 4,000-episode training has NOT started; it waits for the baselines
  and the checkpoint/resume test.
