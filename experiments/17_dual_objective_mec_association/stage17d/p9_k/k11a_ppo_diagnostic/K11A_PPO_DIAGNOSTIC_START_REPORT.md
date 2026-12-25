# K11-A-PPO-Diagnostic 启动首次汇报 / INITIAL START REPORT

- 生成时间：2026-12-25 10:00:06

## 1. 代码审计结果
- 实际网络：nets17.ActorCritic17，Linear(159,256)-ReLU-Linear(256,256)-ReLU，共享 body；pi: Linear(256,10)；v: Linear(256,1)；参数量 109579。
- 实际 PPO：gamma=1.0，ppo_gae_lambda=0.99（配置中另一个 gae_lambda=0.95 字段未被 PPO 使用），clip=0.2，rollout=2048 阈值，minibatch=128，epochs=4，lr_actor=3e-4，entropy=0.001，target_kl=0.02，value loss 系数 0.5，梯度裁剪 1.0；advantage 全局归一化后 clamp [-10,10]；return=raw GAE + V。
- 奖励：k10_common.K10Reward(K10-A)，alpha=0.1, beta=0.9, d_ref=400, lambda_hist=0, gamma=1；零服务 T=0 奖励 0；无可行 MEC/后动作无可行/能耗/turn 终止语义已按实际代码审计，详见 reports/PPO_IMPLEMENTATION_AUDIT.md。

## 2. Episode 6000 checkpoint 核查
- C1 CSV 选中 episode=6000；实际 episode=6000；SHA256=2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35；路径/SHA/预期 SHA 全部一致=True。
- 六个阶段 checkpoint（1000..6000）全部存在并记录 SHA：ep1000=bc867e2a4c…(buf=963), ep2000=32d5a73ee9…(buf=1414), ep3000=464a125e37…(buf=1780), ep4000=9ea90c1afb…(buf=12), ep5000=e06f4e95fc…(buf=0), ep6000=2a195f1a4f…(buf=2042)

## 3. 历史数据可复用情况
- 历史 K11-A PPO Val-Seen 2498 任务逐任务 journal 原样复用，仅做一致性核查：avg_reward=0.689098920，SR=54.2434%，L_succ=116.7625ms，SLE=0.399928；与参考值最大绝对差=0.000e+00。
- 历史 Dev-300 ep6000 任务级 journal 复用为配对 baseline 核查：avg_reward=0.690669218，SR=55.3333%，L_succ=114.5070ms；n=300。
- 历史 PPO 训练 history.jsonl（ep1..7000，本次仅用 <=6000）与各 checkpoint 保存的真实 Rollout Buffer 可用于 on-policy 奖励/GAE复算与 Critic 初检；其中 ep6000 buffer 有 2042 行（23 terminal chunk），不是凭空重采样。
- K11-E 决策行为/SEML/双时延/敏感性报告、K12-A/K12-B 报告均已核实存在并记录 SHA；K11-E ep5000 历史 SEML 结果（SR 53.33%→54.00%，L_succ 115.93→109.66ms）用于对照。

## 4. 缺失诊断字段及补充计划
- 历史任务级 journal 不含逐步 candidate/action probability/value/regret/branch 数据；历史 PPO buffer 含真实 state/action/reward/value/logp 但未保存 GAE/advantage/return，需严格按 ppo_update_p9 代码复算。
- 因此补充冻结推理：ep1000..6000 确定性 Dev-300 逐步轨迹（ep6000 存完整 159 维状态），ep6000 PPO-SEML 配对 Dev-300，ep6000 随机策略 3 个独立种子×Dev-300；另对约100个共同状态做同状态全可行动作×3次配对分支 Rollout（先10状态 smoke 估吞吐）。

## 5. 当前可用 GPU 资源
- GPU0 NVIDIA GeForce RTX 5090: util=90.0%, used=25132/32607 MiB, free=6980 MiB
- GPU1 NVIDIA GeForce RTX 5090: util=30.0%, used=22064/32607 MiB, free=10048 MiB
- GPU2 NVIDIA GeForce RTX 5090: util=45.0%, used=22732/32607 MiB, free=9380 MiB
- 其他用户占用 GPU1/GPU2 各约22GB；本实验优先使用 GPU0（31GB空闲），不触碰其他用户进程；因单 worker 需约4GB，GPU0并发上限暂设3，任务队列由 ops 自动接续。

## 6. 预计新增推理数量
- 确定性 Dev-300：6 checkpoints ×300 = 1800 任务；PPO-SEML 配对：300 任务；随机策略 ep6000：3 seeds ×300 = 900 任务；合计 3000 条 Dev-300 闭环任务（约 3000×66≈20万环境/专家推理步，逐步日志保存）。
- 同状态反事实分支：目标100状态 × 约10可行动作 × 3重复 × 约33剩余步 ≈ 10万环境/专家推理步（smoke 10状态后按实际吞吐率修订 ETA）。
- 无任何 DRL/专家/预测器参数更新；无 optimizer.step()；无 checkpoint 覆盖。

## 7. 初步预计完成时间
- 启动时间 2026-12-25 09:53:16 CST；当前轨迹阶段预计约35分钟（3 GPU0并发，动态更新），随后分支+分析绘图+FINAL核验推送预计约30-60分钟；总 ETA 约70-100分钟（待 smoke branch 后精确重估）。
