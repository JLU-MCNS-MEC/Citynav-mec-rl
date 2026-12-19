# K10-A Dev-300 checkpoint 筛选结果

更新时间：2026-12-19 18:34:17。评测协议：固定 Dev-300 共 300 条唯一任务，任务顺序固定，全部成功与失败任务均计入 K10-A 原始平均奖励。唯一筛选标准：每种算法分别选择 Dev-300 全部 300 条任务 K10-A 平均奖励 `J_dev(theta)=sum_i G_i/300` 最高的候选 checkpoint；完整精度比较；若平均奖励完全相等，按候选 Episode 升序取第一个最大值，不引入其他指标。未使用 SR、时延、K9-A/K9-C 奖励或 Val-Seen 结果筛选。

DQN：9 个候选 checkpoint 已完成 9/9，选中 Episode 4000，checkpoint `/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/stage_4000.pt`，SHA256 `87a4c8379b186a419101b54ca93a87b612eb27ee7dd38a4bf8934dc56c2f1ad9`；Dev-300 平均奖励 0.700594662，SR 56.67%，成功任务平均单步服务时延 109.77 ms，成功任务平均累积服务时延 4845.719 ms（4.846 s），成功 170 条、失败 130 条。
候选比较（仅记录，不参与排名）：Episode 1000 平均奖励 0.574373187；Episode 1500 平均奖励 0.599467976；Episode 2000 平均奖励 0.620289738；Episode 2500 平均奖励 0.627316714；Episode 3000 平均奖励 0.657177330；Episode 3500 平均奖励 0.668329376；Episode 4000 平均奖励 0.700594662；Episode 4500 平均奖励 0.698310352；Episode 5000 平均奖励 0.666239834。

DDPG：9 个候选 checkpoint 已完成 9/9，选中 Episode 1500，checkpoint `/data/citynav_mec/runs/p9_k/k10/K10-A/D_ddpg/stage_1500.pt`，SHA256 `1e9bc9a3b8ffc5af9fd660d3b069223d305383645e807fcb633a8fa82d7794ef`；Dev-300 平均奖励 0.703897334，SR 46.67%，成功任务平均单步服务时延 106.79 ms，成功任务平均累积服务时延 4303.340 ms（4.303 s），成功 140 条、失败 160 条。
候选比较（仅记录，不参与排名）：Episode 1000 平均奖励 0.692201665；Episode 1500 平均奖励 0.703897334；Episode 2000 平均奖励 0.702914543；Episode 2500 平均奖励 0.688503478；Episode 3000 平均奖励 0.697859226；Episode 3500 平均奖励 0.699784806；Episode 4000 平均奖励 0.697890672；Episode 4500 平均奖励 0.699661951；Episode 5000 平均奖励 0.689871998。

TD3：9 个候选 checkpoint 已完成 9/9，选中 Episode 3000，checkpoint `/data/citynav_mec/runs/p9_k/k10/K10-A/D_td3/stage_3000.pt`，SHA256 `b03f0f87e2bb645ea8d747f9da517f5ef24ffb664e07ce69e43504ea84eba0c7`；Dev-300 平均奖励 0.685837259，SR 37.33%，成功任务平均单步服务时延 107.79 ms，成功任务平均累积服务时延 3411.777 ms（3.412 s），成功 112 条、失败 188 条。
候选比较（仅记录，不参与排名）：Episode 1000 平均奖励 0.623550816；Episode 1500 平均奖励 0.639798205；Episode 2000 平均奖励 0.680522958；Episode 2500 平均奖励 0.679322481；Episode 3000 平均奖励 0.685837259；Episode 3500 平均奖励 0.680952531；Episode 4000 平均奖励 0.678892326；Episode 4500 平均奖励 0.678107799；Episode 5000 平均奖励 0.685406525。

SAC：9 个候选 checkpoint 已完成 9/9，选中 Episode 5000，checkpoint `/data/citynav_mec/runs/p9_k/k10/K10-A/D_sac/stage_5000.pt`，SHA256 `36acde0c5d5c47bc16210ef99f7957ef94da1911cf60025e857545241bc9d94f`；Dev-300 平均奖励 0.711985817，SR 43.33%，成功任务平均单步服务时延 99.06 ms，成功任务平均累积服务时延 3448.832 ms（3.449 s），成功 130 条、失败 170 条。
候选比较（仅记录，不参与排名）：Episode 1000 平均奖励 0.625771931；Episode 1500 平均奖励 0.679886815；Episode 2000 平均奖励 0.692296049；Episode 2500 平均奖励 0.701554688；Episode 3000 平均奖励 0.707646168；Episode 3500 平均奖励 0.707671037；Episode 4000 平均奖励 0.709916047；Episode 4500 平均奖励 0.711049733；Episode 5000 平均奖励 0.711985817。

PPO：9 个候选 checkpoint 已完成 9/9，选中 Episode 5000，checkpoint `/data/citynav_mec/runs/p9_k/k10/K10-A/D_ppo/stage_5000.pt`，SHA256 `81d40075ec7e71bf5bd02ca1ce5abc822cd7337096b384d129c65e46bc8e2ae0`；Dev-300 平均奖励 0.661975313，SR 53.33%，成功任务平均单步服务时延 125.91 ms，成功任务平均累积服务时延 5520.918 ms（5.521 s），成功 160 条、失败 140 条。
候选比较（仅记录，不参与排名）：Episode 1000 平均奖励 0.620502986；Episode 1500 平均奖励 0.604604965；Episode 2000 平均奖励 0.641498310；Episode 2500 平均奖励 0.645731750；Episode 3000 平均奖励 0.651314501；Episode 3500 平均奖励 0.660703987；Episode 4000 平均奖励 0.655453683；Episode 4500 平均奖励 0.656792740；Episode 5000 平均奖励 0.661975313。

筛选严格以 Dev-300 K10-A 平均奖励最大值为唯一标准；Episode 5000 与其他候选完全相同地参与排名，不额外执行 Episode 5000 的 Val-Seen 对照实验；每种算法只使用由 Dev-300 选出的单个最佳 checkpoint 进行 Val-Seen 正式闭环评测。
