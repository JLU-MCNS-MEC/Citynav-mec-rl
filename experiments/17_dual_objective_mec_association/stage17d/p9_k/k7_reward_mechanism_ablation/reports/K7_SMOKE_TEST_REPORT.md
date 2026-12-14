# P9-K7 Smoke Test 报告

日期：2026-12-14。目的：验证三套奖励类、DQN/SAC 更新链路、159 维状态与
奖励记账，再启动 5000 Episode 正式训练。Smoke 输出在 `/tmp/k7_smoke`，
未与正式目录混用，未继承任何参数。

## 1. 配置

六次 Smoke，每次 2 Episode：A/B/C × DQN/SAC，`--warmup 100 --batch 32
--mu-eta 0 --state-mode pred --reward-a 0.1 --reward-b 0.9`，三卡各跑一个
机制（DQN 与 SAC 分两批）。

## 2. 结果

- 六次全部正常输出 `DONE`，每 Run 2 条 history，state_dim=159，mechanism
  字段正确。
- 奖励恒等式 `reward = r_lat_sum + terminal_reward`：12 条记录全部 0 误差。
- 相同失败轨迹（D=22264.3, S=0）：A=0.649527、B=−0.250473、C=0；
  与公式一致。
- 相同失败轨迹（D=17140.8, S=0）：A=0.707166、B=−0.192834、C=0。
- Fixed Reference Reward 在三种机制下对同一轨迹相同，验证参考口径独立。

## 3. SAC 结果

SAC 两次 Smoke 同样全部 `DONE`，恒等式零误差；失败轨迹 A=0.597505、
B=−0.302495、C=0。SAC actor、alpha、optimizer 正常初始化并完成前向与
（warmup 后）更新路径。

## 4. 检查项

- 状态 159；未加载 CondNet；未增加特征。
- 随机初始化；输出目录为空；无 K6 权重/Replay。
- `mu_sr_end=0`；无 SR 约束。
- 无 OOM/NaN/Inf；三进程同卡并发验证见 GPU 报告。
- 三组奖励单元测试（含 D=0/80000/120000、成功/失败/超时/截断、逐步求和）
  全部通过：`tests/test_k7_rewards.py`。

## 5. 断点恢复验证

正式训练产生 ep100 checkpoint 后，复制到 `/tmp` 并在 CPU 上从
`last.pt` 恢复运行 Episode 101（不改动正式目录）：日志打印
`[resume] ep=100 step=7056`，只新增 1 条 episode=101 记录，任务位置为
round1/pos100，Replay 7056、更新计数从 1264 续到 1275，奖励恒等式通过。
未出现重复 Episode，机制/状态维度校验通过。

## 6. 结论

Smoke 与断点恢复均通过，可进入/继续正式训练。K7-C 失败 Episode 奖励严格为 0；K7-B 不含
K7-A 的 +0.9 失败终止常数；三组均未使用历史 SR 计算奖励。
