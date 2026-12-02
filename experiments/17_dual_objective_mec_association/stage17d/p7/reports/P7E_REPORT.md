# P7-E fixed-20-task learning test (500 episodes)

All five algorithms × S0/S1/S2, same fixed 20 tasks and order, seed 42, original
(no-potential) reward, 4000-episode epsilon/LR plans. Early = episodes 1–100;
late = episodes 401–500. Dev-20 is greedy evaluation on the **same 20 tasks**
used for training, so it tests fitting/learning capacity, not generalization.

## Training early→late

| Run | Return | Δ return | SR | Δ SR | Delay | Δ delay |
|---|---:|---:|---:|---:|---:|---:|
| DQN×S0 | 0.376→0.455 | **+0.080** | 47→54% | +7 pp | 15.06→13.53 s | −10.2% |
| DQN×S1 | 0.479→0.441 | −0.038 | 57→53% | −4 pp | 14.60→14.28 s | −2.2% |
| DQN×S2 | 0.479→0.443 | −0.036 | 57→54% | −3 pp | 14.60→15.55 s | +6.5% |
| PPO×S0 | 0.516→0.399 | −0.118 | 61→49% | −12 pp | 14.98→14.59 s | −2.6% |
| PPO×S1 | 0.470→0.485 | +0.015 | 56→58% | +2 pp | 14.38→15.15 s | +5.4% |
| PPO×S2 | 0.480→0.437 | −0.043 | 57→53% | −4 pp | 14.43→14.95 s | +3.6% |
| DDPG×S0 | 0.479→0.483 | +0.004 | 57→57% | 0 pp | 14.60→13.92 s | −4.7% |
| DDPG×S1 | 0.397→0.487 | **+0.090** | 49→57% | +8 pp | 14.88→13.34 s | −10.3% |
| DDPG×S2 | 0.479→0.416 | −0.062 | 57→51% | −6 pp | 14.60→14.99 s | +2.7% |
| TD3×S0 | 0.397→0.487 | **+0.090** | 49→57% | +8 pp | 14.88→13.34 s | −10.3% |
| TD3×S1 | 0.479→0.444 | −0.035 | 57→53% | −4 pp | 14.60→13.74 s | −5.9% |
| TD3×S2 | 0.452→0.416 | −0.036 | 54→51% | −3 pp | 14.09→14.98 s | +6.3% |
| SAC×S0 | 0.517→0.483 | −0.034 | 60→57% | −3 pp | 13.25→13.85 s | +4.5% |
| SAC×S1 | 0.482→0.462 | −0.020 | 58→55% | −3 pp | 15.64→14.02 s | −10.4% |
| SAC×S2 | 0.535→0.439 | −0.096 | 62→53% | −9 pp | 13.60→14.55 s | +6.9% |

## Fixed Dev-20 first→last

| Run | Dev return | Δ Dev return | Dev SR |
|---|---:|---:|---:|
| DQN×S0 | 0.308→0.438 | **+0.130** | 40→50% |
| DQN×S1 | 0.131→0.332 | +0.201 | 20→40% |
| DQN×S2 | 0.346→0.507 | +0.161 | 45→60% |
| PPO×S0 | 0.504→0.435 | −0.069 | 60→50% |
| PPO×S1 | 0.504→0.504 | 0.000 | 60→60% |
| PPO×S2 | 0.578→0.282 | −0.297 | 65→35% |
| DDPG×S0 | 0.313→0.185 | −0.128 | 40→25% |
| DDPG×S1 | 0.185→0.185 | 0.000 | 25→25% |
| DDPG×S2 | 0.504→0.504 | 0.000 | 60→60% |
| TD3×S0 | 0.185→0.185 | 0.000 | 25→25% |
| TD3×S1 | 0.504→0.185 | −0.319 | 60→25% |
| TD3×S2 | 0.185→0.453 | +0.268 | 25→55% |
| SAC×S0 | 0.551→0.558 | +0.007 | 65→65% |
| SAC×S1 | 0.417→0.549 | +0.132 | 50→65% |
| SAC×S2 | 0.566→0.504 | −0.062 | 65→60% |

## Findings

- Only **DQN×S0** shows a same-direction improvement in training and Dev:
  +0.080 training return (SR +7 pp, delay −10%) and +0.130 Dev return
  (SR +10 pp).
- DQN×S1/S2 improve Dev while training return falls; the apparent Dev gain
  cannot be called stable learning.
- DDPG×S1 and TD3×S0 improve training (+0.090) but their greedy Dev remains
  at 25%; TD3×S1 collapses from 60% to 25%.
- SAC has high Dev levels (0.549–0.558) but no training gain; PPO is flat or
  degrading. Since Dev-20 uses the same 20 training tasks, high Dev may include
  fitting/memorisation.
- At ε=0.881 at episode 500, training is still highly exploratory; this short
  test is a learning-capacity probe, not the final 4,000-episode result.
- All late Dev returns remain below the fixed Max-Quality/TS baseline (0.520).

Conclusion: S1/S2 do not show a general advantage over S0; DQN×S0 is the only
combination with a consistent early→late improvement. Do not expand training
without further mechanism evidence; P7-D counterfactual branches and P7-F are
the next decision points.
