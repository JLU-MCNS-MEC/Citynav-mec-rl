# P9-G configuration

Coverage 500 m (env500.json identical to default except explicit 500), Train-1000
and four round orders copied from P9-D with unchanged hashes. 4000 episodes,
seed42, 129 state, 10 actions, no Dev. DQN 5-step Double/target200/update4;
SAC alpha init0.01/max0.02. Checkpoints every100 and stage500.
