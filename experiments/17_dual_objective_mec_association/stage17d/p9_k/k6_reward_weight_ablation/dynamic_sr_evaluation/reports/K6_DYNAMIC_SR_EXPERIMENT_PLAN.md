# K6 动态历史SR闭环评测与K6-D五算法补全实验计划

日期：2026-12-15。阶段：Stage 17D-P9-K6（不新建K8）。分支：`exp/citynav-mec-fixed50m-topdown`。

## 1. 目标与范围

1. 在 K6-D（0.30/0.70）下补齐 SAC、TD3、DDPG、PPO 四个从 Episode 0 随机初始化的 5000-Episode 训练 Run（已有 K6-D-DQN 不重训、不覆盖）。
2. 开展历史SR状态敏感性诊断：单步状态通道敏感性（0.3/0.4/0.5/0.6 + 原始动态值）及 K6-B 五个原选中 checkpoint 的 Dev-300 固定0.5 vs 动态SR完整闭环对照。
3. 修正闭环评测协议：同一策略/checkpoint/任务集单一连续进程、非分片、原始 manifest 顺序、空窗口初始0.5、逐任务动态更新、状态用 reward.sr_base（索引128）而奖励分母用截断 SR_est，逐任务 journal 可断点恢复，在线/离线奖励一致。
4. 在动态SR协议下重选 K6-B 五算法 checkpoint；完成 K6-D 五算法 Dev-300 选择。
5. K6-B 与 K6-D 选中 checkpoint 的 Val-Seen 2498 与 Val-Unseen 2826 完整动态SR评测（5+5 DRL × 2 任务集 = 20 个完整 Run，非分片）。
6. 审计并复用三种固定策略历史逐任务结果，按 K6-B、K6-D 奖励分别重算四指标；若不能证明等价则重跑。
7. 生成全部训练/闭环曲线、8方法四指标柱形图、新旧协议与 K6-B/K6-D 对比、CSV、Manifest 与最终报告，阶段性推送 GitHub。

统一保持：159维状态、历史SR分母奖励、D_ref=80000、窗口100、Beta先验0.5/权重20、五种冻结专家、冻结预测器、500m覆盖、Seed=42、原通信/计算/能耗/成功判定与 K6 算法超参数。不开展 164 维、K8、K6-E/F 其他算法、K7 新算法或新权重扫描。

## 2. 任务与依赖（阶段 A–P）

- 阶段A：代码/环境/奖励/状态/checkpoint/固定策略审计（已核对 SHA 与源码）。
- 阶段B：`dynamic_sr_evaluation/scripts/k6dyn_eval.py` 动态SR非分片评测器 + 逐任务 journal + 断点恢复 + 奖励一致性校验。
- 阶段C：单元测试与 smoke（已通过）：奖励恒等式、空窗口0.5、第二任务动态更新窗口、状态构建、在线/离线奖励一致、半条 journal 截断与恢复、参数冻结校验和不变、固定策略逐任务等价、非分片顺序。
- 阶段D：K6-D-SAC/TD3/DDPG/PPO 从0训练5000（GPU1/2，每卡2 Run，避免占用他人已用GPU0）；动态队列 `k6d_five_algorithm_training/scripts/queue_k6d.py`。
- 阶段E：历史SR诊断（单步敏感性 + Dev-300 固定0.5 vs 动态对照）。
- 阶段F：K6-B 动态 Dev-300 30 候选（5算法×6 ckpt）评测与 checkpoint 选择。
- 阶段G：K6-B 选中5算法 Val-Seen/Val-Unseen 10 个完整 Run。
- 阶段H：K6-D 各算法完成后 30 候选 Dev-300 动态评测与 checkpoint 选择。
- 阶段I：K6-D 选中5算法 Val-Seen/Val-Unseen 10 个完整 Run。
- 阶段J：固定策略复用审计与 K6-B/K6-D 奖励重算四指标。
- 阶段K–N：K6-D 五算法 MA100 三面板、四张8方法四指标柱形图、新旧/联合/泛化对比、报告/CSV/Manifest、GitHub 分阶段推送。
- 阶段O–P：核对全部任务完成状态与远程推送，最终汇报并停止本次专属托管。

## 3. 计算与持久化

- 训练：4 个 K6-D Run 位于 `/data/citynav_mec/runs/p9_k/k6d_ext/D_{sac,td3,ddpg,ppo}`；队列状态 `/data/citynav_mec/logs/p9_k6d/queue_state.json`，tmux `k6d_queue`。
- 评测：输出 `/data/citynav_mec/runs/p9_k/k6dyn_eval/{k6b,k6d}/{split}/{method}/`；调度器 `k6_dynamic_sr_evaluation/scripts/k6dyn_orchestrator.py`，状态 `/data/citynav_mec/logs/p9_k6dyn/queue_state.json`，tmux `k6dyn_orch`。
- 30 分钟汇报由独立 monitor 脚本 + 定时任务实现；超过 45 分钟无汇报触发异常诊断；每 500 Episode 自动趋势报告。调度器、状态、日志独立于 Claude 上下文，SSH 断开不影响。
- 大权重/Replay 保留在 `/data` 个人目录，不提交 Git；Git 只提交代码、配置、报告、小型日志、CSV、图片与 Manifest。
