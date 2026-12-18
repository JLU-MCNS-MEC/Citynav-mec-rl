# K9-C 奖励正确性审计（最终）

生成时间：2026-12-18 19:14:21。

总体：15000/15000 Episode；all_tasks_complete=True；audit_pass=True。

## 1. 逐局奖励恒等、步和、失败零、终止一次、Buffer 与参考奖励审计

| 算法 | 局数 | Episode连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | R_ref_C最大误差 | R_ref_A最大误差 | 失败奖励最大绝对值 | 失败非零数 | 负成功奖励数 | bad terminal/T/c/L/cond/fixed/buffer | Replay摘要 | 审计 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| DQN | 5000 | True | True | 2.220e-16 | 2.220e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 | 0 | 0/0/0/0/0/0/0 | pass=True id=0.00e+00 | PASS |
| DDPG | 5000 | True | True | 2.220e-16 | 2.220e-16 | 0.000e+00 | 0.000e+00 | 1.110e-16 | 0 | 0 | 0/0/0/0/0/0/0 | pass=True id=0.00e+00 | PASS |
| SAC | 5000 | True | True | 2.220e-16 | 2.220e-16 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0 | 0 | 0/0/0/0/0/0/0 | pass=True id=0.00e+00 | PASS |

## 2. Checkpoint / Replay 审计

| 算法 | last.pt 字节 | episode | k9/k9c/config/alg/weights | Buffer行数 | Replay审计 | 通过 |
|---|---:|---:|---|---:|---|---|
| DQN | 96130813 | 5000 | True/True/True/True/True | 50000 | True | PASS |
| DDPG | 98379415 | 5000 | True/True/True/True/True | 50000 | True | PASS |
| SAC | 99727881 | 5000 | True/True/True/True/True | 50000 | True | PASS |

## 3. 口径与环境约束检查
- 环境配置 `d_max_ms=400.0`（ms，单步端边服务时延约束）；训练日志 `D_i_ms` 为有效 MEC 服务累积时延（ms），`T_i=env.completed_inference_count`，`L_i=D_i/T_i`，`c_i=D_i/(T_i*400)`；未对时延或奖励做任意裁剪/平滑。
- 奖励：`R_i=S_i*(1-c_i)`（成功任务 `1-L_i/400`，失败严格 0）；步级 `r_latency,t=-(c_t-c_{t-1})`，成功终止 `+1` 一次，失败终止补偿 `+c_T` 一次；`γ=1`；无固定成功奖励项、无 SR 约束、无动态 λ/ρ、无历史 SR 分母、无累积时延直接目标。
- 失败任务训练奖励严格 0；有效服务次数与 env 实际完成 MEC 服务次数一致；初始无可用 MEC（无可用动作）不构造虚假动作、不除零，`T=0 -> c=0`；本轮初始/后续无可用 MEC 计数见逐局字段与失败分析。
- 成功单步时延主口径为任务等权平均 `mean(L_i|S=1)`；pooled `ΣD/ΣT` 另列；窗口无成功时成功指标为 NaN 不用 0 替代。
- 统一参考：`R_ref_C=S_i*(1-c_i)`（K9-C实际训练奖励，必须一致）、`R_ref_A=S_i*(1-0.7*c_i)`（仅评价）；K9-A 历史日志已按 K9-C 公式离线重算 `R_ref_C` 用于公平对比。
- 159维状态未扩充；预测器/专家冻结；未加载历史 DRL 权重/Replay/优化器；三算法均从 Episode 0 seed=42 训练 5000 局。

## 4. 阶段统计与结论

- 阶段统计文件 (1000..5000) 审计：15/15 与重算一致；全部存在=True。
- 审计结论：PASS。
