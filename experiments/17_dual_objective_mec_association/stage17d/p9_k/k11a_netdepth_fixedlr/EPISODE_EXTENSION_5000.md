# K11-A-NetDepth-FixedLR — Episode Extension to 5000 (User Authorization)

- Authorized: 2026-12-26 10:10 BJT
- User instruction: "K11-A-Netdepth-fixedlr这个也是延长到5000episode。然后没30min汇报的时候汇报主要进展和预计完成时间以及GPU使用情况就可以了"
- Change: four formal algorithms (DDQN, DDPG, TD3, SAC) extended from initial **4000** to **5000 episodes each** (total 20000). All else unchanged: hidden layers `[256,256,256]` ReLU; all optimizer LR fixed 1e-4 including SAC alpha optimizer; SAC alpha auto-tuning init 3e-4 / min 1e-5 / max 1e-3 / eta 0.5 unchanged; epsilon decay schedule remains 4000 episodes (unchanged); seed 42; fresh Episode-0 initialization; all other hyperparameters/reward/state/environment unchanged; no closed-loop evaluation.
- Safe transition: each training process stopped only after its durable checkpoint was written; resumed from its own `last.pt` via updated `nd_ops` with `--episodes 5000 --schedule 4000`:
  - TD3: checkpoint ep600 -> resumed PID 2353006 (GPU2)
  - DDQN: checkpoint ep700 -> resumed PID 2355145 (GPU0)
  - DDPG: checkpoint ep600 -> resumed PID 2355146 (GPU1)
  - SAC: checkpoint ep800 -> resumed PID 2355147 (GPU1)
- History continuity: episodes remain unique contiguous from 1; no duplicates; optimizer/replay/RNG loaded from own checkpoint; `episode_extension.json` recorded per run.
- Historical comparisons A–D remain real logs truncated to first 4000 episodes per original directive (fair comparison window); final report also reports full 5000-episode E results.
- Reporting preference: every 30 min report only main progress, ETA and GPU usage (cron prompts updated).
- Expected transition anomalies: watchdog recorded `network_config_mismatch` for old `effective_config.json` (still episodes=4000) between service restart and each task's resume; resolved immediately when resumed nd_train rewrote effective_config to episodes=5000. These are transition artifacts, not training failures.
- PPO gradient diagnostic was not touched.
