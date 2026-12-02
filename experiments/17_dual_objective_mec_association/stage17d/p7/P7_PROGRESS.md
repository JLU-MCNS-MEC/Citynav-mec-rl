# P7 progress

Updated: 2026-12-02 10:00 (Asia/Shanghai)

## P7-A numerical audit — complete

- R2/R3 DQN last checkpoints are **entirely NaN** in policy and optimizer;
  first non-finite episode is **768**. Replay contains 18/138 NaN rewards.
  R3 DQN's node-0 lock is a consequence of NaN Q values (`argmax` → 0), not
  learned behaviour.
- R2/R3/R4 PPO have a few NaN shaped-reward episodes at 768 but finite
  policies; the guarded PPO skipped those updates. Old R2 PPO is fully NaN
  after ep792.
- R1 DQN/PPO and R4 DQN are finite; DDPG/TD3 pre-fix runs did not reach ep768
  and are finite.
- PPO high entropy + concentrated greedy eval is not a NaN signature; old R2
  PPO is the real collapse.
- Report: `reports/P7_NUMERICAL_AUDIT.md`; raw audit `audit/p7a_audit.json`.

## P7-A2 fixes — designed, tests pending

P7 trainer must treat 200-step exhaustion as terminal (no bootstrap), zero
value on empty masks, flush n-step at episode boundaries, per-task PPO GAE,
finite replay/update checks, and stop with diagnostics on non-finite values.
Unit tests on constructed success/failure/timeout/empty-mask trajectories are
still to be written before P7-E/F.

## P7-B fixed policies — running

Policies: Random, Max-Rate, Min-Latency, Max-Quality, Fixed-Small/TS/Large,
Frozen-PPO (P6 R3 PPO best). Same first 1,000 P6 tasks and order; 1,000
episodes each, two processes in parallel. Started 09:58; current progress will
be reported by the 30-min cron. ETA roughly 2.5–3 h.

## P7-C state design — complete

`P7_STATE_DESIGN.md` and `p7c/state_p7.py`:
S0 = 127-d original; S1 = 53-d compact MEC state; S2 = 60-d (S1 + 7 directly
observable navigation features). No predictor, no expert-scoring network, no
full visual token stream. Training not started.

## P7-D action effectiveness — collector implemented

`p7d/collect_action_states.py` records the percept at each decision, runs all
five frozen experts on the identical percept, stores S0/S1/S2 and expert
actions. GPU is currently occupied by the two P7-B processes; collection will
start after one slot frees.

## Next

1. Finish P7-B; compute fixed-policy MA100/statistics/correlations and ΔG.
2. Run P7-D state collection and agreement/branch analysis.
3. Write P7-A2 unit tests/small smoke, then P7-E fixed-20-task S0/S1/S2.
4. Only after demonstrated learning, consider P7-F and larger training.

## 2026-12-02 12:55 — P7-B and P7-D first pass complete

- P7-B all 8 fixed policies, 1,000 tasks each, complete.
  Max-Quality = Fixed-TS: reward 0.520, SR 58.7%, delay 10.66 s.
  Frozen-PPO: 0.511 / 58.6% / 11.96 s. Random: 0.460 / 53.9% / 12.63 s.
  Fixed-policy MA100 relative std 7.6–16.7%; mean pairwise reward
  correlation 0.543.
- ΔG (P6 R3 PPO − Max-Quality/TS): mean −0.023, last-100 −0.183.
  P6 DRL has no sustained gain over the fixed expert baseline.
- P7-D 1,000 states per trajectory policy: 92.2% all-expert agreement,
  7.7% two actions, 0.1% three; late-stage disagreement rises slightly.
  Same-action latency spread mean 110–112 ms.
- P7-A2 return utilities/unit test pass (terminal step-cap, no cross-episode
  n-step/GAE, finite replay guards). Full P7 trainer still pending.
- Next: counterfactual 5/10-step branches on divergent states; P7 trainer and
  P7-E fixed-20-task tests.

## 2026-12-02 17:20 — P7-E complete

All 15 runs (DQN/DDPG/TD3/SAC/PPO × S0/S1/S2, 500 episodes) finished.
Only DQN×S0 improved both training and Dev (return +0.080 / +0.130);
DDPG×S1 and TD3×S0 improved training but Dev stayed 25%; SAC had high Dev
without training gain; PPO mostly flat/degrading. S1/S2 did not show a general
advantage. Full table: `reports/P7E_REPORT.md`.

## 2026-12-02 19:05 — P7-D full counterfactual branches

78 divergent states × 5 experts: 37.2% of states change final success across
experts; 79.5% change length; mean 5/10-step position divergence 2.98/6.78 m.
Large has the highest branch success (55.1%) at +0.49 s delay vs TS; TS remains
delay-optimal. Oracle over these states changes 29/1,000 overall successes
(≈2.9 pp). Report: `reports/P7_COUNTERFACTUAL_REPORT.md`.
