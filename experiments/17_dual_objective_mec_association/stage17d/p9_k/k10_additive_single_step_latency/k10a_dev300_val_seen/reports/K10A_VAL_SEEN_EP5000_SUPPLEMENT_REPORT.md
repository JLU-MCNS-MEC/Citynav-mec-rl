# K10-A Val-Seen Episode 5000 补充闭环对照测试报告（用户追加授权）

生成时间：2026-12-19 21:49:15。说明：本报告为对 Dev-300 选中 checkpoint 不是 Episode 5000 的算法补充进行的 Episode 5000 checkpoint Val-Seen 完整连续非分片闭环对照测试，每种算法 2498 条任务。正式 Dev-300 checkpoint 筛选与正式 Val-Seen 八策略结果完全不变；补充结果独立存放于 val_seen_ep5000/，不用于 checkpoint 选择、不覆盖正式结果。

DQN：Dev-300 选中 Episode 4000；正式 Val-Seen（选中 checkpoint）平均奖励 0.681759，SR 50.96%，成功任务平均单步服务时延 118.23 ms，成功任务平均累积服务时延 5.531 s，成功 1273 条、失败 1225 条。补充 Episode 5000 checkpoint Val-Seen：完成 2498 条任务，成功 1185 条、失败 1313 条，平均奖励 0.660581，SR 47.44%，成功任务平均单步服务时延 124.74 ms，成功任务平均累积服务时延 5.930 s，checkpoint SHA256 30bf8ca3a5e8cb675833cd3d494d793d5a856c1e3dcb3a91944e7e9a4e3c812c，审计 PASS。补充 Episode 5000 相对选中 checkpoint：Δ平均奖励 -0.021178，ΔSR -3.52 个百分点，Δ成功单步时延 +6.51 ms，Δ成功累积时延 +0.399 s。

DDPG：Dev-300 选中 Episode 1500；正式 Val-Seen（选中 checkpoint）平均奖励 0.702846，SR 48.04%，成功任务平均单步服务时延 108.21 ms，成功任务平均累积服务时延 5.051 s，成功 1200 条、失败 1298 条。补充 Episode 5000 checkpoint Val-Seen：完成 2498 条任务，成功 1323 条、失败 1175 条，平均奖励 0.683497，SR 52.96%，成功任务平均单步服务时延 119.63 ms，成功任务平均累积服务时延 5.815 s，checkpoint SHA256 f43ec6058366d7f00df12b921ff638b0236e449f1fda40503c8666cc64462aeb，审计 PASS。补充 Episode 5000 相对选中 checkpoint：Δ平均奖励 -0.019349，ΔSR +4.92 个百分点，Δ成功单步时延 +11.42 ms，Δ成功累积时延 +0.763 s。

TD3：Dev-300 选中 Episode 3000；正式 Val-Seen（选中 checkpoint）平均奖励 0.681417，SR 39.87%，成功任务平均单步服务时延 113.99 ms，成功任务平均累积服务时延 4.175 s，成功 996 条、失败 1502 条。补充 Episode 5000 checkpoint Val-Seen：完成 2498 条任务，成功 979 条、失败 1519 条，平均奖励 0.680924，SR 39.19%，成功任务平均单步服务时延 114.64 ms，成功任务平均累积服务时延 3.988 s，checkpoint SHA256 6cdee5a2edf4a08ae26da7049547aa6d3d44b57b582359d0054ce8f716b4074d，审计 PASS。补充 Episode 5000 相对选中 checkpoint：Δ平均奖励 -0.000493，ΔSR -0.68 个百分点，Δ成功单步时延 +0.65 ms，Δ成功累积时延 -0.188 s。

SAC：Dev-300 选中 Episode 5000，已经是 Episode 5000，无需重复补充；其正式 Val-Seen 结果见主报告与 K10A_VAL_SEEN_ALL_EIGHT_POLICIES.csv。

PPO：Dev-300 选中 Episode 5000，已经是 Episode 5000，无需重复补充；其正式 Val-Seen 结果见主报告与 K10A_VAL_SEEN_ALL_EIGHT_POLICIES.csv。

补充评测运行方式与正式评测一致：独立连续非分片进程，任务顺序与 Val-Seen manifest 完全一致，每任务独立历史 SR 窗口（0.5 初始化、最近 100 条 Beta 更新、任务内固定），每步重新选择 MEC，K10-A 原始奖励逐任务核验，失败任务奖励正常保留；不重训、不改奖励、不改环境。
