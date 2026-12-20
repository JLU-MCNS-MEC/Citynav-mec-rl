# K11-A 五算法 Val-Seen 2498 闭环评估报告

**协议**：每个算法使用各自 C1 选中的 K11-A 159 维 checkpoint；Val-Seen 2498 条唯一任务连续非分片；独立环境与历史 SR 初始化（空启动 Beta 先验 0.5 weight20 window100）；确定性动作（explore=False）；K10-A 原始奖励 `ref_k10a`；所有 journal 逐任务审计通过。
**来源**：DQN/DDPG/PPO 精确复用历史 K11-A 评估；SAC/TD3 为本次新增连续评估；全部统一重算 7 类指标。

## 五算法最终指标（Val-Seen 2498）

| 算法 | Ep | Succ | Fail | Avg Reward | SR | 成功单步(ms) | 成功累积(ms) | 成功累积(s) | LCSR@100 | LCSR@120 | LCSR@150 | LCSR@200 | Audit | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 5000 | 1290 | 1208 | 0.690177 | 51.6413% | 113.92 | 5506.3 | 5.506 | 18.4948% | 35.7086% | 46.1970% | 50.5204% | PASS | 历史复用 |
| DDPG | 5000 | 1284 | 1214 | 0.700394 | 51.4011% | 111.19 | 5339.0 | 5.339 | 22.6181% | 36.9095% | 45.5564% | 50.0400% | PASS | 历史复用 |
| TD3 | 4000 | 948 | 1550 | 0.674887 | 37.9504% | 116.69 | 4064.1 | 4.064 | 13.7310% | 22.2178% | 31.5853% | 37.6301% | PASS | 本次新增 |
| SAC | 5000 | 1070 | 1428 | 0.713284 | 42.8343% | 102.10 | 4160.7 | 4.161 | 23.2986% | 34.9480% | 40.9528% | 42.7942% | PASS | 本次新增 |
| PPO | 5000 | 1349 | 1149 | 0.682687 | 54.0032% | 119.35 | 6054.0 | 6.054 | 16.6133% | 31.3050% | 45.8367% | 52.3219% | PASS | 历史复用 |

## 逐算法摘要

- DQN（Ep 5000，SHA256 `420a8e5df0360bb2…`）：Avg Reward 0.690177，SR 51.6413%，成功单步时延 113.92ms，LCSR@120 35.7086%；result_source=K11-A historical Val-Seen C1 selected (reused)。
- DDPG（Ep 5000，SHA256 `9db4920142ba140e…`）：Avg Reward 0.700394，SR 51.4011%，成功单步时延 111.19ms，LCSR@120 36.9095%；result_source=K11-A historical Val-Seen C1 selected (reused)。
- TD3（Ep 4000，SHA256 `65026c43eeb344fd…`）：Avg Reward 0.674887，SR 37.9504%，成功单步时延 116.69ms，LCSR@120 22.2178%；result_source=K11-A Extension new continuous Val-Seen C1 selected。
- SAC（Ep 5000，SHA256 `2fcb30eeeaae8aab…`）：Avg Reward 0.713284，SR 42.8343%，成功单步时延 102.10ms，LCSR@120 34.9480%；result_source=K11-A Extension new continuous Val-Seen C1 selected。
- PPO（Ep 5000，SHA256 `e06f4e95fcf23004…`）：Avg Reward 0.682687，SR 54.0032%，成功单步时延 119.35ms，LCSR@120 31.3050%；result_source=K11-A historical Val-Seen C1 selected (reused)。

- 指标定义：成功任务平均单步时延为逐任务 `L_i=D_i/T_i` 等权平均（非 sum D / sum T）；失败任务不填入 0；LCSR 分母为全部 2498。所有算法均完整 2498 条，无剔除非正常任务。
