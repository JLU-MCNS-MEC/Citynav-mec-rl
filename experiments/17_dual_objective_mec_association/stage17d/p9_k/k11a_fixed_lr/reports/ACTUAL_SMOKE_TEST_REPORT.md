# K11-A-FixedLR 实际环境 Smoke Test 报告

- 时间：2026-12-25 15:41:48
- 每个算法真实环境运行 1 Episode（CPU；warmup=20,batch=8 的 smoke 覆盖，不计入正式训练），验证训练循环、日志字段、学习率、checkpoint、奖励恒等与动作分布记录。
- 全部通过：True

| 算法 | Episode | Reward | LR actor/critic/alpha | alpha | grad_norm | action_dist sum | MEC总动作数 | reward identity err | checkpoint | 字段完整 |
|---|---|---|---|---|---|---|---|---|---|---|
| ddpg | 1 | 0.479037 | 0.0001/0.0001/None | None | 0.037820595659797354 | 1.000000 | 119 | 5.55e-17 | True | True |
| td3 | 1 | 0.479037 | 0.0001/0.0001/None | None | 0.0725473807109102 | 1.000000 | 119 | 5.55e-17 | True | True |
| sac | 1 | 0.491019 | 0.0001/0.0001/0.0003 | 0.00029874133178964257 | 0.06117235902676618 | 1.000000 | 74 | 5.55e-17 | True | True |

- 单元/配置/模拟 Episode(1,1000,2000,4000,5000) LR 检查见 `reports/SMOKE_TEST_REPORT.md`（16/16 PASS）。
- 正式 DDPG 训练启动较早（旧日志缺少 4 个别名字段），已在训练完成后从已记录字段无损回填（见 fixedlr_export.py backfill_history），不改变任何已有值；TD3/SAC 使用 patched trainer 直接记录全部字段。
