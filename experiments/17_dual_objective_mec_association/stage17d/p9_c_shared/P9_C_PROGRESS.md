# P9-C progress

Updated 2026-12-03 19:36

- Stage A audit complete: `reports/P9_C_STAGE_A_AUDIT.md`.
- P9-A SAC remains running and untouched.
- C1/C2 reward class and isolated trainer created; reward unit test PASS.
- Smoke: C1 DQN/PPO, C2 DQN PASS (40 episodes, finite updates); C2 PPO and
  both SAC smokes running. Formal six-run queue launches automatically only
  after all six smokes have 40 rows and an update.
- C2 numerical risk: max observed reward 43.9 from rare short failure;
  formula kept as specified and will be monitored.

## 2026-12-03 19:42 — six-run launch

- All six 40-episode smokes passed with finite updates:
  C1-DQN 86, C1-PPO 1, C1-SAC 184; C2-DQN 86, C2-PPO 1, C2-SAC 159.
- C1/C2 reward ranges: C1 0–3.49; C2 0.08–15.58 (short-failure tail).
- C1-DQN formal started 19:42 in tmux `p9c_train`; P9-A SAC protected and
  still running. C2-DQN is queued behind the occupied second slot.
- C2 short-failure risk is documented; formula unchanged.
