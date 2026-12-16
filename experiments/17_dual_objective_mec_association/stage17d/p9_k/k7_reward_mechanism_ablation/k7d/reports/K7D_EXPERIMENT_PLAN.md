# K7-D 实验计划

日期：2026-12-16。阶段：Stage 17D-P9-K7-D。仓库分支：`exp/citynav-mec-fixed50m-topdown`。

## 1. 目标与范围

在K7-A固定分母奖励机制上采用0.30/0.70权重，完整训练五种DRL（DQN/SAC/TD3/DDPG/PPO，各5000 Episode随机初始化），修正无可用MEC终止奖励缓冲区缺陷，修正Max-Quality为纯质量随机平局（Max-Quality-Pure），完成固定策略两任务集评测与K7-D/K6-B/K6-D/K7-A奖励机制消融分析。保留所有历史K6-B/K6-D/K7-A/B/C结果不覆盖。

## 2. 阶段

- Phase 0：历史训练日志统计（K5/K6-B/K6-D/K7-A/B/C 21Run、110000 Episode）；终止奖励缓冲区修复；奖励日志字段修正；单元测试与五算法smoke → 相关报告/CSV。
- Phase 1：K7-D公式/配置矩阵/计划文档（`K7D_REWARD_SPEC.md`、`K7D_EFFECTIVE_CONFIG_MATRIX.md`、本文件）。
- Phase 2：五算法并行训练（GPU0 DQN+SAC，GPU1 TD3+DDPG，GPU2 PPO + Max-Quality-Pure评测；每100保存last.pt，每500保存stage_*.pt；500里程碑趋势分析；断点恢复保留历史SR/RNG/优化器/缓冲）。
- Phase 3：固定策略审计与Max-Quality修正（Max-Quality-Pure：最高质量可行MEC中按 `sha256(seed|task_id|decision_step)` 独立确定性均匀随机；保留Min-Latency与Weighted05原实现）；基线smoke、代码审计与修正报告。
- Phase 4：Max-Quality-Pure完整Val-Seen 2498/Val-Unseen 2826单进程闭环；Min-Latency/Weighted05旧Val日志完整性/配置等价核验后复用并重算K7-D奖励。
- Phase 5：每算法完成5000后自动Dev-300（300条，动态历史SR状态、固定分母K7-D奖励、确定性动作、非分片）6候选Checkpoint评测与选择（ep1000/2000/3000/4000/4500/5000；规则同K6：最高平均K7-D奖励，差<0.005比较SR加权E2E、SR、episode）。
- Phase 6：五种选中checkpoint的Val-Seen/Val-Unseen完整动态历史SR（状态通道）K7-D固定分母奖励闭环评测（10个非分片连续Run），逐任务在线/离线奖励一致≤1e-5。
- Phase 7：统一四指标与线性恒等式检查（Average Reward = 0.3SR + 0.7(1-E2E/80000)），任务完整性/native审计。
- Phase 8：五算法M100三面板（含50%SR参考线）、K6-B/K6-D/K7-A/K7-D 2×2消融图、Val-Seen/Val-Unseen八方法四指标柱形图、新旧Max-Quality对比、专家选择/失败类型/Seen-Unseen/K6B-K6D-K7D共同参考对比图。
- Phase 9：三卡自动动态调度、持久化tmux状态、30分钟汇报、45分钟异常检查、每500趋势报告。
- Phase 10：分阶段Git推送、最终报告与完成清单、远端核对。

## 3. 资源与调度

当前GPU0/1/2空闲（09:09检查）。K7-D训练队列：GPU0 DQN+SAC；GPU1 TD3+DDPG；GPU2 PPO；Max-Quality-Pure评测使用GPU2剩余显存（PPO约12GB+评测约12GB），若资源不足自动等待。训练完成后3卡动态调度Dev-300/Val评测（每卡最多2评测进程，显存门限+缓冲）。所有调度、进程PID、日志、时间戳、异常与重试持久化在 `/data/citynav_mec/logs/p9_k7d/`。

## 4. 交付

Phase0/1/3要求报告与CSV、K7-D训练趋势/CSV/图、Dev-300选择报告/CSV/Manifest、Val-Seen/Val-Unseen结果、固定策略与Max-Quality对比、消融报告、奖励正确性审计、GPU资源报告、`P9_K7D_FINAL_REPORT.md`、`K7D_FINAL_COMPLETION_MANIFEST.json`及全部PNG/PDF/脚本/配置/逐任务精简数据。
