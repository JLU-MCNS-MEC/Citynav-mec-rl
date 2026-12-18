# K10 实验计划：加性单步时延奖励改进（K10-A/K10-B）

生成时间：2026-12-18 20:48:05。

## 1. 范围与目标

- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/`；不覆盖历史实验。
- 六个 Run：K10-A-Fixed-Additive-Single-Step-Latency / K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency × DQN/DDPG/SAC，各5000 Episode，从 Episode 0 随机初始化，seed=42，共 30,000 Episode。
- 研究问题：取消成功门控恢复加性奖励能否改善奖励收敛稳定性；0.1/0.9 权重能否强化时延优化；弱化历史SR分母（λ=0.5）能否提高奖励提升幅度/算法区分度；能否保持 SR（尤其≥50%）；是否出现牺牲SR换取更低单步时延/快速失败。仅开展 K10-A/K10-B，不追加 K10-C/其他权重/算法。

## 2. 阶段安排

1. Phase 1 准备：历史代码配置核查、奖励实现、单元测试（含 checkpoint 恢复）、六 Run 真实环境 smoke、Phase1 报告与配置推送。
2. Phase 2 正式训练：三卡双进程（GPU0 DQN pair、GPU1 DDPG pair、GPU2 SAC pair；动态 GPU 编号与实际可用资源校验）、每 Run 5000 Episode、每100局 last.pt、每500局 stage、每1000局 milestone+阶段统计；tmux 持久化调度/监控/watchdog/最终化守护；每30分钟自动汇报，>45分钟无汇报自动检查与修复。
3. Phase 3 分析交付：逐Episode日志与 M100 源数据、收敛/区分度/成功失败诊断/历史SR分析/快速失败/K9-A/K9-C/K10-A/K10-B 对比、8 张必需图（PNG 300dpi+PDF+CSV）、全部报告/数据/清单/GitHub 推送与远端验证。

## 3. 调度与安全

- 优先 GPU0: K10-A/B-DQN；GPU1: K10-A/B-DDPG；GPU2: K10-A/B-SAC；若实际 GPU 编号/可用显存不同，按 nvidia-smi 动态映射；每卡最多2进程、全局6；显存不足时自动排队/调整并行度，不改超参数。
- 严禁 kill 其他用户进程、抢占/重置其他用户 GPU、修改其他用户文件/环境/系统配置、提交凭据、force push、覆盖历史结果。

## 4. 预计时间

准备/测试/smoke 约 20–30 分钟；正式训练约 3–4 小时（按实测吞吐更新 ETA）；分析/绘图/报告/推送约 30–60 分钟；总计约 4–5 小时（启动后按实际速度更新）。

