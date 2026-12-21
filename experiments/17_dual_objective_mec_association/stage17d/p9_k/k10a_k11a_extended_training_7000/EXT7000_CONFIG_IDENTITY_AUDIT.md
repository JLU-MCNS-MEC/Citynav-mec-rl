# EXT7000 配置一致性审计（K10-A-7000 / K11-A-7000）

- 生成时间：2026-12-21 13:39:45；审计任务 10；已启动任务 actual extension effective_config 核验：10/10；尚未启动任务（队列）：无
- 结论：所有与训练/状态/动作/奖励/环境/任务顺序/随机种子有关的设置严格继承原 K10-A 与 K11-A；扩展仅将终止 Episode 从 5000 延长至 7000。已启动任务实际生成的 extension effective_config 与原始 effective_config 逐字段比较，差异**仅**为 `/config/episodes: 5000→7000` 与 `/episodes: 5000→7000`。
- 状态空间：K10-A 使用原 K10-A trainer（pool Macro-F1 quality 作为 154:159 特征）；K11-A 使用原 K11-A trainer（冻结专家闭环 SR 替换 Macro-F1，q_SR 与当前冻结先验一致）。未引入 K12-A unified latency 修改或 K12-B 5维动作空间；未引入 SEML/后处理/Attention/新特征。
- 奖励：两组均为未修改 K10-A（α=0.1, β=0.9, λ_hist=0, D_ref=400ms, γ=1.0）；checkpoint 字段与 effective_config 一致。
- 调度延续：原 lr 与 epsilon 调度分母固定为 `schedule=4000`；Episode 5000 与 5001 均处在已达非零下限的平台：DQN lr=3e-5，其余算法主优化器 lr=1e-4（SAC opt_alpha 保持 3e-4）；DQN/DDPG/TD3 epsilon=0.05；SAC 继续恢复 log_alpha 及 opt_alpha 状态；PPO 保持 clip/entropy/rollout 设置，无 warmup 重启、无学习率/探索重置。

## 逐任务配置核对

| 任务 | 原 Episodes / schedule / seed | 原 Reward α/β/λ/d_ref/γ | 超参 effective vs checkpoint 差异 | Extension actual diff | Extension diff only target? | lr 5000/5001 | epsilon 5000/5001 | SAC alpha / PPO entropy | 恢复验证 |
|---|---|---|---|---|---|---|---|---|---|
| K10-A-7000_dqn | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 2.9999999999999997e-05/2.9999999999999997e-05 | 0.05/0.05 | None/None | True |
| K10-A-7000_ddpg | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | 0.05/0.05 | None/None | True |
| K10-A-7000_td3 | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | 0.05/0.05 | None/None | True |
| K10-A-7000_sac | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | None/None | 0.0009999999310821295/None | True |
| K10-A-7000_ppo | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | None/None | None/0.001 | True |
| K11-A-7000_dqn | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 2.9999999999999997e-05/2.9999999999999997e-05 | 0.05/0.05 | None/None | True |
| K11-A-7000_ddpg | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | 0.05/0.05 | None/None | True |
| K11-A-7000_td3 | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | 0.05/0.05 | None/None | True |
| K11-A-7000_sac | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | None/None | 0.0009999999310821295/None | True |
| K11-A-7000_ppo | 5000 / 4000 / 42 | 0.1/0.9/0.0/400.0/1.0 | {} | 2 diff keys: ['/config/episodes', '/episodes'] | True | 9.999999999999999e-05/9.999999999999999e-05 | None/None | None/0.001 | True |

## 代码与原始脚本身份

- 当前仓库 HEAD：`33ed4a23b431b8df9844b283d92a8cbaf71727e2`。
- 原始 trainer 脚本及 SHA256、extension trainer 副本 SHA256、补丁 diff：见 `diagnostics/ext7000_resume_audit.json`、`diagnostics/ext7000_trainer_patch.diff`。
- 扩展副本仅包含已记录的最小兼容修改（路径定位、K10 原始 3-GPU CUDA RNG 列表到单可见 GPU 原使用设备状态的等价恢复、K11-A SAC tensor log_alpha 恢复修复）；MDP/奖励/状态/动作/网络/超参/调度均未修改。
- 任务文件与顺序文件 SHA 与原 checkpoint/effective_config 一致（tasks_sha256=651d9eabb519…，orders_sha256=83701280e8fe…）。
- 待队列任务启动后其 actual extension effective_config 将自动复核；本报告可由 `scripts/ext7000_config_audit.py` 重生成。
