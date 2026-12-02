# Stage 17-P6 reward comparison: results, convergence diagnostics and conclusions

Date: 2026-12-02. Status: Stage 1–3 complete; Stage 4 (DDPG/SAC) running;
the conclusions are preliminary and will be updated after Stage 4.

## 1. Data coverage

All per-episode records are in `runs/<stage>/<run>/history.jsonl`;
`dev.jsonl` is Dev-60 every 100 episodes; `convergence.jsonl` is Dev-300
every 500 episodes. Checkpoints are kept on the server and are not pushed.

| Reward | Algorithm | Episodes | Path | Validity |
|---|---|---:|---|---|
| R1 progress | DQN | 1000 | `runs/stage1/R1_dqn` | valid |
| R1 progress | PPO | 1000 | `runs/stage1/R1_ppo` | valid |
| R2 length | DQN | 2000 | `runs/stage2/R2_dqn` | valid |
| R2 length | PPO | 2000 | `runs/stage2/R2_ppo_fixed` | valid; first run invalid (NaN) archived |
| R3 success | DQN | 4000 | `runs/stage3/R3_dqn` | valid |
| R3 success | PPO | 4000 | `runs/stage3/R3_ppo_fixed` | valid, with rare NaN potential episodes pre-fix |
| R4 joint | DQN | 1000 | `runs/stage1/R4_dqn` | valid |
| R4 joint | PPO | 1000 | `runs/stage1/R4_ppo` | valid |
| R0 (P4 reference) | DQN | 4000 | `stage17d/p4/dqn` | historical reference |

## 2. Early-vs-late and fluctuation diagnostics

Windows: early = first 500 episodes; late = last 500 (for 1,000-episode runs)
or last 1,000 (for 2,000/4,000-episode runs). All values use the **unshaped**
original return, SR and cumulative E2E delay.
`σ decay` = std(MA100 late) / std(MA100 early); <1 means less fluctuation.

| Run | Episodes | Early return | Late return | Δ return | Early SR | Late SR | Δ SR | Early delay | Late delay | Δ delay | σ decay | Dev SR change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 DQN | 1000 | 0.484 | 0.432 | −0.052 | 56.0% | 51.2% | −4.8 pp | 12.16 s | 12.75 s | +4.9% | 1.70 | +3.3 pp |
| R1 PPO | 1000 | 0.478 | 0.475 | −0.004 | 55.6% | 56.0% | +0.4 pp | 12.44 s | 13.64 s | +9.7% | 1.00 | −9.7 pp |
| R2 DQN | 2000 | 0.497 | 0.409 | −0.089 | 57.4% | 48.8% | −8.6 pp | 12.25 s | 12.70 s | +3.7% | 1.71 | −16.3 pp |
| R2 PPO | 2000 | 0.482 | 0.478 | −0.005 | 56.2% | 56.3% | +0.1 pp | 12.77 s | 13.66 s | +7.0% | 1.52 | −15.0 pp |
| R3 DQN | 4000 | 0.474 | 0.332 | −0.142 | 55.4% | 41.9% | −13.5 pp | 12.78 s | 13.88 s | +8.6% | 0.99 | −13.3 pp |
| R3 PPO | 4000 | 0.502 | 0.491 | −0.010 | 58.0% | 57.2% | −0.8 pp | 12.55 s | 12.93 s | +3.1% | 1.08 | −12.7 pp |
| R4 DQN | 1000 | 0.483 | 0.409 | −0.074 | 55.8% | 49.2% | −6.6 pp | 12.07 s | 13.28 s | +10.0% | 1.25 | −3.7 pp |
| R4 PPO | 1000 | 0.509 | 0.503 | −0.007 | 58.6% | 58.6% | 0.0 pp | 12.27 s | 13.35 s | +8.8% | 1.40 | +4.7 pp |
| P4 DQN (R0) | 4000 | 0.480 | 0.461 | −0.019 | 55.8% | 54.3% | −1.5 pp | 12.50 s | 13.10 s | +4.7% | 0.75 | +4.0 pp |

Readings:

- **No algorithm shows a positive late-vs-early original-return gain.** The
  best cases (R1 PPO, R2 PPO, R4 PPO, R3 PPO) are essentially flat
  (−0.004 to −0.010), while the DQN branches are strongly negative.
- **Cumulative E2E delay worsens in every run** (+3% to +10%). No reward
  design improves the original two-objective trade-off over its own early
  phase.
- **MA100 fluctuation does not decay**: σ decay ≥1 in almost every run;
  only P4 DQN (0.75) and R3 DQN (0.99) are below 1, and neither shows a
  performance gain. No run approaches the “large decay” region (<0.5).
- Fixed Dev-60 changes are mostly negative; R3 PPO's Dev-300 remains the
  highest (61.7–63.3% across 1,000–4,000), but this is a level, not an
  improving trend.

## 3. Reward-specific observations

### R1 (progress potential)
- DQN and PPO have the flattest early/late original return, but no gain and
  delay worsens; Dev-60 fluctuates strongly. R1 DQN has a good Dev-300 at
  1,000 (62.7%) but the run is only 1,000 episodes and the late MA100 is lower
  than early.

### R2 (remaining length)
- Predictor: MAE 15.2 steps, R² 0.427 (successful trajectories only), already
  a weak signal.
- R2 DQN and PPO both degrade badly by 2,000 (Dev-300 43.3% / 47.7%); R2 is
  eliminated. The result does not support remaining-length shaping with this
  predictor.

### R3 (success probability)
- Predictor: accuracy 0.683, AUROC 0.744, ECE 0.042.
- R3 PPO is the best-performing run: Dev-60 65.0%, Dev-300 63.0% at 4,000;
  MA100 original return stays around 0.49–0.50 and SR ~57%.
- However, early→late return is −0.010, delay +3.1%, σ decay 1.08: **no
  convergence under the pre-registered criterion and no late gain under the
  user-proposed criterion**. R3 DQN collapses to 43.3% and is a failed branch.

### R4 (joint length+success)
- R4 PPO is nearly flat (−0.007 return, 0 pp SR) but delay +8.8%; R4 DQN
  degrades. No evidence that the joint potential is better than R3 alone.

## 4. Answers to the P6 questions (preliminary)

1. **Which reward most effectively mitigates sparse-terminal feedback?**
   R3 (success-probability potential) is the strongest candidate for PPO:
   highest stable Dev level and least-negative early/late change. It still
   does not produce a clean convergence.
2. **Does remaining-length awareness help?** No evidence in this round. The
   R2 predictor is weak (R² 0.427) and both R2 algorithms degrade.
3. **Does success-probability awareness help?** Partially: R3 PPO retains the
   best Dev level and is the only run with a plausible stable policy, but the
   original-return improvement is absent.
4. **Is joint better than either alone?** No. R4 is below R3 (and close to R2)
   on Dev and shows no late gain.
5. **Can at least 3–4 algorithms reach credible convergence?** No. Under the
   pre-registered stability criteria, **zero** algorithms converge; under the
   early/late + fluctuation-decay diagnostic, none show a positive late gain
   or a substantial fluctuation decay. DQN fails on all four rewards; PPO is
   the only algorithm with a near-stable Dev plateau.
6. **Which algorithm is the best future expert-scoring baseline?** PPO with
   R3 is the current best candidate. DDPG/TD3/SAC results are pending; TD3 is
   paused and DDPG/SAC are running with R3.

## 5. Caveats

- Early-vs-late training episodes are different task subsets (single pass over
  the 4,000-task permutation), so the comparison is confounded by task
  difficulty; fixed Dev-60/Dev-300 is the cleaner signal and is also mostly
  flat/negative.
- R2/R3/R4 potentials produced non-finite values on a few episodes (e.g.
  ep768) before sanitisation; affected PPO updates were skipped and some DQN
  replay entries could be contaminated. Stage-4 was restarted with sanitised
  potentials; R2/R3 pre-fix results carry this caveat.
- Stage-4 is incomplete (DDPG/SAC running, TD3 paused), so cross-algorithm
  conclusions are provisional.
- No Val-Seen label was used for predictor training or model selection.
