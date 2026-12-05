# P9-G progress

- Latency distribution audited; Dref fixed at 35000 ms because >20s fraction
  was 13.96% (>5%), so P95 31.6s rounded up to 35s.
- Positive-linear reward implemented and unit tests pass.
- 500m config, same Train-1000/four orders, 129 state, no Dev.
- P9-F continues untouched (DQN/SAC); P9-G queue starts the corresponding
  algorithm when one F run completes.
- P9-G smoke/formal results pending.
