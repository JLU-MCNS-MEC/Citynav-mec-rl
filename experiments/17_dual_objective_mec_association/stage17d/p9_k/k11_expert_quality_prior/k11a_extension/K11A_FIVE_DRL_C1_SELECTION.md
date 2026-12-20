# K11-A 五算法 Dev-300 C1 Checkpoint 筛选报告

**筛选标准**：仅使用 C1 —— Dev-300 完整 300 任务平均 K10-A 原始奖励最大；全精度比较；完全相同时依次按 SR 高、成功任务平均单步时延低、episode 低。未使用 C2/C3/C4，未使用 Val-Seen 结果参与选择。
**候选**：K11-A DQN/DDPG/PPO 复用历史 27 个候选评估；SAC/TD3 各新增 9 个候选（ep1000..5000），共 45 个候选全部逐任务审计 PASS；CSV：`K11A_C1_CHECKPOINT_SELECTION.csv`。

## 五算法 C1 选中结果

| 算法 | 选中 Ep | Dev Avg Reward | Dev SR | Dev 单步时延(ms) | Dev LCSR@120 | 来源 | Checkpoint SHA256 |
|---|---|---|---|---|---|---|---|
| DQN | 5000 | 0.694525 | 53.0000% | 113.76 | 33.3333% | 历史复用 | 420a8e5df0360bb2… |
| DDPG | 5000 | 0.705688 | 52.0000% | 107.90 | 36.3333% | 历史复用 | 9db4920142ba140e… |
| TD3 | 4000 | 0.687844 | 40.6667% | 109.68 | 28.6667% | 本次新增 | 65026c43eeb344fd… |
| SAC | 5000 | 0.716208 | 42.6667% | 98.27 | 37.3333% | 本次新增 | 2fcb30eeeaae8aab… |
| PPO | 5000 | 0.681548 | 53.3333% | 115.93 | 34.3333% | 历史复用 | e06f4e95fcf23004… |

- SAC 选中 Episode 5000；TD3 选中 Episode 4000（ep5000 的 Dev 平均奖励低于 ep4000，严格按 C1 选择 ep4000，未额外对 ep5000 做 Val-Seen 对照）。
- 每个选中 checkpoint 的完整路径与 SHA256 见 `K11A_C1_CHECKPOINT_SELECTION.csv` / `data/selection_sac.json` / `data/selection_td3.json`；大 checkpoint 仅保存在服务器，不提交 Git。

