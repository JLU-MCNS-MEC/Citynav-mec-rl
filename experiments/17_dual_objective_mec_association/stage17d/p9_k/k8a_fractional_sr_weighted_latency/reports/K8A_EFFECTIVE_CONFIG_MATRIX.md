# K8-A 有效配置矩阵（相对 K7-D）

生成时间：2026-12-17 14:52:33（北京时间 UTC+8）。基准：K7-D（`k7d/reports/P9_K7D_FINAL_REPORT.md`、`K7D_EFFECTIVE_CONFIG_MATRIX.md`）与 K7-D-SR。

| 配置项 | K7-D | K8-A | 是否变化 |
|---|---|---|---|
| 训练算法 | DQN/SAC/TD3/DDPG/PPO | DQN/SAC/TD3 | 仅训练 3 种（本次范围） |
| 训练任务集与采样顺序 | train1000_tasks.json + round_orders.json（SHA 651d9eab…/83701280…） | 完全相同（同 SHA） | 否 |
| 状态空间 | 159 维（127 base + cum latency + sr_base + predictor 30） | 完全相同 159 维；η 不加入状态空间 | 否 |
| 预测器/专家池 | J1A_M/J1BC_M；stage14r 五专家 | 完全相同，SHA 校验 | 否 |
| 部署/通信/计算/覆盖/能量/400ms/200步/UAV/成功判定 | K7-D 原设置 | 完全相同 | 否 |
| 网络结构/优化器/学习率衰减/探索/gamma/随机种子 | K7-D 原设置，seed=42，schedule=4000，warmup=2000，batch=128，replay_cap=50000，hidden=256，update_every=4 等 | 完全相同 | 否 |
| 奖励函数 | `G=0.3S+0.7(1-D/80000)`；`r_t=-0.7d_t/80000`，terminal `+0.7+0.3S` | `G=(eta*S-D)/80000`；`r_t=-d_t/80000`，terminal success `+eta/80000`，failure `+0` | **是** |
| η / 奖励参数 | 无 η（固定 0.3/0.7） | eta_0=25000 ms；每 500 完整 Episode 独立更新 `eta=D_avg/SR`；不截断/不平滑 | **是（新增）** |
| 经验回放 | 保存标量 reward + succ/done；`ReplayK.sample` 含旧 mu 项但 mu_eta=0 | `K8AReplay` 保存 raw delay_ms + terminal_success + eta_collected + r_collected；采样按当前 eta 重算 `r_train=-delay_ms/80000+eta_current*succ_term/80000`；DQN 使用 `K8ANStep` | **是（奖励一致性必需）** |
| 历史 SR 状态通道 | Beta prior20 window100 更新至 `reward.sr_base` | 完全相同更新/窗口/通道；奖励不使用历史 SR 作为分母 | 否 |
| 拉格朗日 SR 约束乘子 | 无（mu_eta=0） | 无（不引入） | 否 |
| 训练起始 | 随机初始化 0 Episode | 随机初始化 0 Episode；不得使用 K6/K7 任何 DRL checkpoint | 否（规则一致） |
| 正式闭环 Dev-300 / Val | Dev-300 300 条；Val-Seen 2498 / Val-Unseen 2826；动态历史 SR 状态；单进程连续非分片 | 相同 Dev-300 与 Val 集；相同动态历史 SR 状态；单进程连续非分片；评价奖励固定 η=25000 参考并报告真实 SR 加权 E2E | 评测奖励参考/选点规则按 K8-A 任务书 |
| Checkpoint 选择 | 按 K7-D 平均奖励 | 按 Dev-300 SR 加权平均累积时延最低（排除 SR=0/异常/不完整；tie 取 SR 更高）；另报告 SR≥50% 最佳候选，但不用于正式选点 | **是（按任务书）** |
| 参照 checkpoint 来源 | K7-D 5 算法 | 仅对比 K7-D 对应 DQN/SAC/TD3（原始 checkpoint/日志只读） | — |

关键哈希（启动前核对）：
- train1000 tasks SHA256: `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`
- round_orders SHA256: `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d`
- dev300 manifest SHA256: `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`
- Val manifest SHA256: `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`
- expert pool stage14r config SHA256: `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`
- normalization file SHA256: `e69d30a88319a4b138629e9af945ec21c4fca613161eaa244f4ec3ae4b919932`

GPU 启动快照（只读 nvidia-smi）：0, 12 MiB, 32100 MiB, 0 %
1, 8 MiB, 32103 MiB, 0 %
2, 642 MiB, 31470 MiB, 0 %

