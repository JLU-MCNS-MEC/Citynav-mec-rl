# K12-Joint-E-Branch-6000

Independent experiment with two Action Branching algorithms:
- **DDQN-Branch** (route A): full-state continuation from original K12-Joint-E DDQN-Branch Ep4000
  checkpoint to Ep6000 (+2000 episodes, Ep4001–6000), keeping true Double DQN target.
- **DQN-Branch** (route B): fresh Ep0→Ep6000 (6000 episodes) with identical Action Branching
  network/hyperparameters/mask/reward/environment/replay settings; only target mechanism differs:
  standard DQN target-network max over feasible next actions (`Q_target(s',a)` max), not vanilla
  single-output DQN.

Both algorithms share BranchQNet: 159→256→256 ReLU trunk, 21 heads = Value(1)+MEC advantage(10)+
Power advantage(4)+Bandwidth advantage(6), centered advantages broadcast [B,10,4,6] flattened with
action_id=24*m+6*p+b to 240 joint Q values. Feasible mask from `env.discrete_joint_mask`; invalid
MEC/energy/deadline/coverage masked; no-feasible next state has no bootstrap.

## Pipeline

Each algorithm independently: training → Dev-300 C1 screening for checkpoints 3500,4000,4500,5000,
5500,6000 (6×300 tasks, official C1 rule max Dev-300 mean K10-A reward, tie SR/latency/episode) →
single-process Val-Seen 2498 tasks → unified six-algorithm comparison (PPO/DDPG/TD3 from K12-Joint-D,
SAC-Hybrid when available from K12-Joint-E-SAC6000, DDQN-Branch, DQN-Branch), 11 figures, final report.

## Constraints

- No retraining/closed-loop re-testing of PPO/DDPG/TD3/SAC-Hybrid; no new other algorithms; no reward/
  environment/fixed-resource change; no Val-Unseen/Test; no task sharding.
- Own processes/logs/locks/tmux/services only; never kill/pause/preempt/modify other experiments/users.
- Large checkpoints/replay buffers remain server-side with path/size/SHA256 manifest in repo.
