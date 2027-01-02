# Stage 0 报告 — K12-Joint-DDPG-H2-Diagnostic

- 生成时间：2027-01-02 10:05（北京时间）
- 范围：严格离线诊断（不训练、不续训、不做梯度更新、不做Dev-300 C1/Val-Seen/Val-Unseen/Test闭环、不改奖励/状态/动作、不改历史结果）。
- 已完成：
  1. 分支/工作区/历史实验/GPU只读核查；
  2. H2 配置与网络核验：hidden [256,256]、Actor确定性12维输出(109,836参数)、JointCritic(110,081参数)、batch64、LR1e-4、warmup2000、update_every4、replay50000、gamma1.0、tau0.005、seed42、episodes6000，全部与H2参考一致；C/D/C参考末500轮统计复算全部匹配；
  3. 实际环境/奖励/物理源码审计：`audit/ENV_AND_REWARD_AUDIT.md`、副本 `scripts/j_env.py`/`j_action.py`/`j_nets.py`；
  4. 历史数据可用性与状态来源：`audit/DATA_AVAILABILITY.md`、`audit/STATE_SOURCE_MANIFEST.json`；
     - H2 steps.jsonl.gz 412,435步（Ep1–6000每个episode完整），探索标记149,937步(36.35%)；
     - H2 12个checkpoint replay buffer时间分段+逐episode签名100%匹配steps日志，去重union 412,435条覆盖全部6000 episodes，跨checkpoint重复170,676条全部逐位一致；
     - C/D last500 replay缓存分别35,941/40,079条；
     - C末500轮同专家诊断复算：微平均 80.84%/80.68%/regret 5.967/6.017ms 与C历史逐步诊断一致；episode宏平均 84.01%/83.94%/4.820/4.844ms 与C既有报告参考一致（口径差异已记录）。
  5. checkpoints清单与SHA：`audit/CHECKPOINT_MANIFEST.csv`（三组各12 stage+last）；
  6. 数学定义：`audit/MATH_DEFINITIONS.md`；物理/状态验证：`audit/validation_physics.json`（向量化物理模型vs原JointPhysics最大误差0.0；H2末500重算selected latency最大误差1.3e-5ms < 1e-4ms容差；全部通过）；
  7. 大型Replay/状态缓存保留服务器侧：`/data/citynav_mec/runs/p9_k/k12_joint_ddpg_h2_diagnostic/cache/`，repo仅记录manifest路径/大小/SHA256。
- 未开展/未触碰：未修改任何历史实验文件；未停止任何其他实验/用户进程；未开始任何训练/闭环测试；未使用虚构或补齐状态。
