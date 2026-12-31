# K12-Joint-E-Branch-6000 最终13项汇报摘要

- 时间：2027-01-01 04:34:42（北京时间）

1. **两组实验完整训练情况**：DDQN-Branch 从原K12-Joint-E Ep4000完整checkpoint续训Ep4001–6000（新增2000，DONE）；DQN-Branch 从Ep1–6000全新训练（6000，DONE）；两算法各6000条完整训练记录。
2. **DDQN续训前后效果对比**：3501–4000 → 5501–6000 Reward 0.688253 → 0.718274（+0.030021）；SR 53.40% → 50.60%；单步时延 112.64 → 101.43 ms；SLE_train 0.398669 → 0.390522。
3. **DQN原始结构与Action Branching效果对比**：DQN-Branch 5501–6000 Reward=0.705082、SR=53.80%、单步时延=107.01 ms；DQN-Original last500 Reward=0.458966、SR=45.60%、时延=213.84 ms。
4. **两组最后500轮训练指标**：DDQN-Branch Reward=0.718274，SR=50.60%，成功单步时延=101.43 ms，SLE_train=0.390522；DQN-Branch Reward=0.705082，SR=53.80%，成功单步时延=107.01 ms，SLE_train=0.408463。
5. **两种算法C1选中的checkpoint**：DDQN-Branch Ep4000（Dev-300 Avg Reward=0.74364212，SR=53.67%，SLE=0.429472）；DQN-Branch Ep5500（Dev-300 Avg Reward=0.73554051，SR=56.33%，SLE=0.445234）。
6. **两种算法Val-Seen完整指标**：DDQN-Branch Reward=0.7325142559，SR=51.4412%，单步时延=93.4454 ms，累积时延=4633.0329 ms，SLE=0.40625541；DQN-Branch Reward=0.7144708980，SR=53.1225%，单步时延=99.3518 ms，累积时延=5198.2227 ms，SLE=0.41247413。
7. **六算法训练和闭环表现对比**：六算法Val-Seen核心表与独立排名见 `data/six_algo_val_seen_metrics.csv`、`data/six_algo_rankings.csv`、最终报告第11章；可用算法=['ppo', 'ddpg', 'td3', 'sac_hybrid', 'ddqn_branch', 'dqn_branch']；缺失=[]。
8. **DDPG是否仍然表现最好**：Val Avg Reward排名=DDPG-2×256 > TD3-2×256 > SAC-Hybrid > PPO-2×256 > DDQN-Branch > DQN-Branch；Val SLE排名=DDPG-2×256 > PPO-2×256 > DQN-Branch > DDQN-Branch > SAC-Hybrid > TD3-2×256；数据驱动，详见第11章。
9. **主要诊断结论**：Q值/TD误差/Q loss/Epsilon/联合动作覆盖/MEC集中度/功率带宽分支分布与相关性见 `training/training_comparison.json`、`reports/STAGE1_TRAINING_ANALYSIS.md` 和最终报告第8章；主要问答见最终报告第13个问题。
10. **GitHub最终报告及图片链接**：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch6000/K12_JOINT_E_BRANCH6000_FINAL_REPORT.md`；Figure1–11位于 `plots/figures/`（PNG+PDF），源数据 `plots/source/fig*_source.csv`；基址 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/`。
11. **GitHub最终commit SHA**：`2371cce929b8fdf113e2e8ed2fe348ed7c5a86e0`（remote_verified=True，tree_match=True）。
12. **服务器checkpoint保存路径**：DDQN-Branch `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/`（stage_4500/5000/5500/6000.pt、last.pt；原Ep3500/4000保留在 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/`）；DQN-Branch `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/`（stage_500…stage_6000.pt、last.pt）；逐文件大小/SHA256见 `training/checkpoint_manifest.json`。
13. **异常恢复及验收情况**：验收 19/19 PASS，状态=final_passed_remote_verified；RECOVERY_LOG事件条目=5；详见 `RECOVERY_LOG.md`、`final_status/acceptance_checklist.json`、`final_status/GITHUB_VERIFY.json`；原始K12-Joint-E/SAC6000/D及其他实验未被停止或修改。
