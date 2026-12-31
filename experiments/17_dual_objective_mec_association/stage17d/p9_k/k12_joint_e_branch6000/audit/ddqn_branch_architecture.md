# DDQN-Branch Action Branching Architecture Audit

- Generated: 2026-12-31 19:08:18
- Input state dim: 159 (K11-A + K12 joint info)
- Shared trunk: 159 -> 256 (ReLU) -> 256 (ReLU)
- Branch heads: Value=1, MEC advantage=10, Power advantage=4, Bandwidth advantage=6; total 21 outputs
- Centered advantages per branch: Q(s,m,p,b)=V + (A_m-mean A_m)+(A_p-mean A_p)+(A_b-mean A_b); broadcast [B,10,4,6] -> [B,240]
- Joint action encoding: id = 24*m + 6*p + b; decoding m=id//24, p=(id%24)//6, b=id%6
- Power slots: [0.05, 0.1, 0.15, 0.2] W; Bandwidth slots: [2, 4, 5, 6, 8, 10] MHz; MEC nodes=10; total joint actions=240
- Feasible mask: env.discrete_joint_mask(joint_info) -> mask240; masked Q=-1e18; no feasible next action => no bootstrap (live=False)
- DDQN-Branch target: true Double DQN (online argmax next action, target evaluates); DQN-Branch target: standard DQN target-network max over feasible next actions
- Both algorithms preserve identical Value+Advantage branches, loss (smooth L1), optimizer Adam, gradient clipping 1.0, target sync every 200 updates, n-step=5, replay cap 50000, batch128, warmup2000, update_every4, epsilon 1.0->0.05 over 4000 episodes, LR 1e-4->3e-5 over 4000 episodes, seed42.
- Parameter count (single BranchQNet): 112149; Q+target pair: 224298. Detailed per-parameter table: `audit/network_parameter_count.csv`.
