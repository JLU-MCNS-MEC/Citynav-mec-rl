# P9-G positive linear delay + absolute success

500 m coverage, 1000 tasks x4 rounds, 129-d state. Reward uses a positive
linear delay budget F(D)=2*max(0,1-D/Dref) with Dref=35000 ms (chosen from
historical P95) and absolute success S. Dev-300 is disabled during training.
Fresh DQN/SAC agents; SAC alpha init0.01/max0.02 retained.
