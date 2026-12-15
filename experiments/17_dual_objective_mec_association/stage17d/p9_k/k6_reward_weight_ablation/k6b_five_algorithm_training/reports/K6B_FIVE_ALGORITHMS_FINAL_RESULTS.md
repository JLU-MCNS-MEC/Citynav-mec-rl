# K6-B 五算法训练最终结果

统一配置：159 维，0.10/0.90 历史SR加权奖励，5000 Episode，Seed=42。

| 算法 | 窗口 | Actual | Ref | SR | E2E ms | E2E_succ | Regret |
|---|---|---:|---:|---:|---:|---:|---:|
| K6-B-DQN | last100 | 0.6829 | 0.8365 | 29.0% | 8225 | 4154 | 48.9 |
| K6-B-DQN | last500 | 0.7594 | 0.8628 | 44.0% | 7216 | 4703 | 48.5 |
| K6-B-DQN | last1000 | 0.7529 | 0.8609 | 41.8% | 7192 | 4664 | 48.2 |
| K6-B-SAC | last100 | 0.7610 | 0.8686 | 29.0% | 5373 | 3906 | 20.9 |
| K6-B-SAC | last500 | 0.7803 | 0.8765 | 37.2% | 5392 | 3728 | 21.1 |
| K6-B-SAC | last1000 | 0.7729 | 0.8735 | 36.4% | 5589 | 3660 | 22.7 |
| K6-B-TD3 | last100 | 0.7381 | 0.8573 | 32.0% | 6636 | 3908 | 34.5 |
| K6-B-TD3 | last500 | 0.7490 | 0.8648 | 37.0% | 6420 | 4128 | 36.7 |
| K6-B-TD3 | last1000 | 0.7501 | 0.8640 | 37.1% | 6495 | 4102 | 38.8 |
| K6-B-DDPG | last100 | 0.6927 | 0.8437 | 29.0% | 7580 | 4199 | 44.2 |
| K6-B-DDPG | last500 | 0.7370 | 0.8590 | 38.2% | 7036 | 4463 | 39.9 |
| K6-B-DDPG | last1000 | 0.7224 | 0.8534 | 36.9% | 7422 | 4584 | 46.0 |
| K6-B-PPO | last100 | 0.7163 | 0.8516 | 33.0% | 7239 | 4929 | 60.1 |
| K6-B-PPO | last500 | 0.6996 | 0.8500 | 34.4% | 7501 | 4567 | 63.6 |
| K6-B-PPO | last1000 | 0.6889 | 0.8467 | 33.5% | 7719 | 4584 | 65.8 |

五算法均完成 5000 Episode、history 唯一、无 NaN/OOM；训练末期均出现
SR 下降与 E2E 下降并存的低SR／低时延形态（尤其 PPO/TD3/DDPG），与 K6/K7 的末段波动一致。

## MA100 汇总曲线

三种指标（Actual Reward、SR、累积 E2E）的五算法 MA100 汇总图：

![K6-B five algorithms MA100](../plots/k6b_five_algorithms_ma100_3panel.png)

- 合并三面板：`../plots/k6b_five_algorithms_ma100_3panel.png` / `.pdf`
- 单独指标图：`../plots/k6b_five_algorithms_reward_ma100.png`、`k6b_five_algorithms_sr_ma100.png`、`k6b_five_algorithms_e2e_ma100.png`
- 附加：`../plots/k6b_five_algorithms_regret_ma100.png`、`k6b_five_algorithms_ref_ma100.png`

配色沿用历史统一配色：DQN 蓝、SAC 橙、PPO 绿、TD3 紫、DDPG 棕；MA 窗口=100，X 轴 0–5000 Episodes，无额外平滑。
