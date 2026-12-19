# K10-C TD3/SAC 扩展训练报告（用户追加）

生成时间：2026-12-19 15:19:52。

- 配置：K10-C (alpha=0.2, beta=0.8, lambda_hist=0, D_ref=400ms, gamma=1)；159维状态/同一环境/任务/order/seed=42；TD3/SAC 从 Episode 0 独立训练5000 Episode，超参数沿用K10-A已验证协议；checkpoint 标记 k10_cd=True,k10_cd_ext=True。
- 审计：2/2 Run audit_pass=True；总体新增8 Run/40,000 Episode，历史10 Run/50,000，累计18 Run/90,000（基础累计16 Run/80,000 + 扩展2 Run/10,000）。

## 1. 扩展 Run 最终结果（last500 与 last1000 稳定性）

| 算法 | 审计 | last500 SR | last500 Actual | R_ref_10A | R_ref_10C | R_ref_9A | 成功单步ms | 成功累积D ms | last1000 M100均值 | M100 std | M100 CV | SR M100均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TD3 | PASS | 42.80% | 0.5871 | 0.6070 | 0.5871 | 0.3186 | 146.0 | 5871.3 | 0.5810 | 0.0129 | 0.0222 | 40.19% |
| SAC | PASS | 39.20% | 0.6548 | 0.6876 | 0.6548 | 0.3169 | 109.5 | 3821.5 | 0.6457 | 0.0132 | 0.0204 | 37.52% |

## 2. 末100局 M100 与 first500→last500

| 算法 | 审计 | last500 SR | last500 Actual | R_ref_10A | R_ref_9A | 成功单步ms | 成功累积D ms | 末100局Actual | 末100局SR |
|---|---|---|---|---|---|---|---|---|---|
| TD3 | PASS | 42.80% | 0.5871 | 0.6070 | 0.3186 | 146.0 | 5871.3 | 0.5685 | 36.00% |
| SAC | PASS | 39.20% | 0.6548 | 0.6876 | 0.3169 | 109.5 | 3821.5 | 0.6445 | 32.00% |

## 3. 说明

- 扩展 Run 数据文件：cd_data/K10_C_EXT_TD3_SAC_EPISODE_METRICS.csv、K10_C_EXT_TD3_SAC_M100_SOURCE_DATA.csv、K10_C_EXT_TD3_SAC_SUMMARY.json；五算法对比图：cd_plots/K10_C_FIVE_ALGORITHMS_M100.png/pdf/source.csv。
- 单 seed 探索性补训；扩展结果不改变基础6 Run的审计与统计；所有奖励/零服务/历史SR/Replay审计见 K10_CD_REWARD_CORRECTNESS_AUDIT.md。

