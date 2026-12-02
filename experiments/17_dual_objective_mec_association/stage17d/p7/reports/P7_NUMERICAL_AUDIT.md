# P7-A numerical and code audit

Read-only audit of P6 histories and local checkpoints. No retraining.

## A1. Findings

| Run | Episodes | First non-finite | Non-finite fields | Last checkpoint |
|---|---:|---:|---|---|
| R1 DQN | 1000 | none | none | policy/optimizer/replay finite |
| R1 PPO | 1000 | none | none | policy/optimizer finite |
| R2 DQN | 2000 | **768** | reward, loss_q, grad_q, mean_q, mean_target_q, shaping_sum | **all policy/optimizer tensors NaN; replay 18 NaN rewards** |
| R2 PPO (fixed) | 2000 | 768 | reward, shaping_sum only | policy/optimizer finite; PPO guard skipped bad updates |
| R3 DQN | 4000 | **768** | same as R2 DQN | **all policy/optimizer tensors NaN; replay 138 NaN rewards** |
| R3 PPO (fixed) | 4000 | 768 | reward, shaping_sum only | policy/optimizer finite; best ep2200 |
| R4 DQN | 1000 | none | none | finite |
| R4 PPO | 1000 | 768 | reward, shaping_sum | policy/optimizer finite |
| R2 PPO (old) | 1000 | 768 | reward, shaping_sum, loss, grad | policy/optimizer NaN after ep792 |
| DDPG/TD3 pre-fix | 328/300 | none reached | none | finite (did not reach ep768) |
| DDPG/TD3 paused | 69/62 | none | none | no checkpoint (below ep100) |

### Root cause of the R2/R3 DQN failure

1. At episode 768 the potential feature vector became non-finite in a few
   states (belief entropy/uncertainty path); the shaped reward became NaN
   while the unshaped base reward remained finite.
2. P6 DQN wrote that NaN transition into replay. The replay check found
   **18/138 NaN rewards** in R2/R3 DQN; once sampled, the Huber loss, Q values,
   target Q, gradients and finally every policy/optimizer tensor became NaN.
3. `masked_argmax` on NaN Q values returns action 0. R3 DQN's Dev action
   histogram becomes `[3660, 61, 0, ...]` from ep~1000 onward, i.e. the
   "fixed node 0" lock is a **numerical collapse**, not a learned policy.
4. R1/R4 DQN did not hit the NaN state and remained finite; this explains the
   apparent algorithm/reward-dependent failure pattern.

### PPO entropy vs deterministic concentration

- R3 PPO has high stochastic-policy entropy (`~2.14`) but a concentrated
  deterministic Dev action histogram (mostly nodes 2/9/6); R4 PPO entropy
  `~2.07` but greedy eval concentrates on node 2.
- This is **not** a NaN signature: the policy distribution is broad while the
  argmax is stable. It is consistent with a soft policy whose logits have a
  persistent ranking; it is not evidence of a broken mask.
- The old R2 PPO is the genuine PPO collapse: NaN loss/grad at ep792, after
  which every action is invalid; the guarded P6 PPO avoids this.

### DDPG/TD3/SAC

- Pre-fix DDPG/TD3 (328/300 episodes) and paused runs (69/62) are finite; they
  did not reach ep768. No evidence of a separate DDPG/TD3/SAC numeric bug.
- However, they used the same un-sanitised potential, so they would have been
  exposed at ep768; all future training uses sanitised potentials only where
  P7 explicitly permits them (P7 forbids potential rewards entirely).

## A2. Required fixes (P7 trainer)

1. 200-step exhaustion is a **failure terminal**, not truncation; no
   bootstrap. Same for success, premature stop, out-of-bounds, energy
   exhaustion, no-feasible-MEC and invalid actions.
2. Zero feasible-mask rows have next value 0.
3. DQN n-step returns flush at episode boundaries and never cross tasks.
4. PPO GAE/rollout chunks are per navigation task; no cross-task connection.
5. Replay write rejects non-finite state/reward/next-state/mask.
6. Before optimizer step, reject non-finite loss/gradient/target; save a
   diagnostic snapshot and stop the run instead of continuing.
7. Audit state normalisation, action masks and resume (policy/optimizer/
   replay/RNG/task pointer/PPO rollout).
8. Audit discrete DDPG/TD3/SAC actor/critic cadence and target calculations
   with unit tests on constructed success/failure/timeout/empty-mask
   trajectories.

Until these tests pass, P7-E/F training is not started. P7-B/C/D diagnostics
can proceed because they do not train.
