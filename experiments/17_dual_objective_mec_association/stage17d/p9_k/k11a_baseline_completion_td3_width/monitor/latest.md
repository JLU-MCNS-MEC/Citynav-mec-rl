【K11-A-Baseline-Completion-TD3-Width 实验进展】
北京时间：2026-12-29 03:00:04；触发：cron_30min

一、GPU 资源（快照 2026-12-29 03:00:01）
- GPU0：利用率 89.0%；显存 25321.0/32607.0 MiB（free 6791.0 MiB，温度41.0°C）；本实验: 无；其他用户进程5个(24957MiB，未触碰)
- GPU1：利用率 88.0%；显存 25227.0/32607.0 MiB（free 6885.0 MiB，温度43.0°C）；本实验: 无；其他用户进程5个(24862MiB，未触碰)
- GPU2：利用率 89.0%；显存 19777.0/32607.0 MiB（free 12335.0 MiB，温度45.0°C）；本实验: 无；其他用户进程4个(19500MiB，未触碰)

二、四组训练进度
sac_s3_resume（K11-A-SAC-S3-Eta03-AlphaMax003-6000 / SAC）：Episode 6000/6000（100.00%）；状态=done；pid=1962139；GPU=0
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- Reward M100=0.6739；M200=0.6689；SR M100=45%；成功单步时延M100=117.311 ms；SLE_train M100=0.3312；最大节点选择比例M100=0.5837；归一化动作熵M100=0.4469
- SAC温度：当前alpha=0.00076886429451406；alpha_max=0.003；策略熵(last)=0.7336133718490601；目标熵(last)=0.6900347471237183；alpha上限触碰比例(last)=0.0
- 当前速度=24.99 ep/min；ETA=已完成
dqn（K11-A-DQN-B64-LR1e3-6000 / DQN）：Episode 6000/6000（100.00%）；状态=done；pid=1962141；GPU=1
- 实际LR=0.001（actor=0.001, critic=0.001）；实际Batch=64
- Reward M100=0.6229；M200=0.6148；SR M100=54%；成功单步时延M100=143.653 ms；SLE_train M100=0.3655；最大节点选择比例M100=0.5452；归一化动作熵M100=—
- 当前速度=19.34 ep/min；ETA=已完成
td3_t3（K11-A-TD3-T3-128-128-128 / TD3）：Episode 5000/5000（100.00%）；状态=done；pid=1962140；GPU=0
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- Reward M100=0.5945；M200=0.6043；SR M100=36%；成功单步时延M100=149.961 ms；SLE_train M100=0.2385；最大节点选择比例M100=0.9535；归一化动作熵M100=0.095
- TD3动作集中检查：M100 max_node_share=0.9535，动作熵=0.095，风险提示=是（阈值≥0.8或≤0.3）；确定性max_prob均值=1
- 当前速度=32.41 ep/min；ETA=已完成
td3_t4（K11-A-TD3-T4-128-256-128 / TD3）：Episode 5000/5000（100.00%）；状态=done；pid=1962142；GPU=1
- 实际LR=0.0001（actor=0.0001, critic=0.0001）；实际Batch=128
- Reward M100=0.5945；M200=0.6043；SR M100=36%；成功单步时延M100=149.961 ms；SLE_train M100=0.2385；最大节点选择比例M100=0.9535；归一化动作熵M100=0.095
- TD3动作集中检查：M100 max_node_share=0.9535，动作熵=0.095，风险提示=是（阈值≥0.8或≤0.3）；确定性max_prob均值=1
- 当前速度=31.37 ep/min；ETA=已完成

三、C1 Dev-300 筛选进度
- PPO(ppo)：已完成候选 4/4；指定checkpoint完整性[Ep3500:OK, Ep4000:OK, Ep4500:OK, Ep5000:OK]；状态=verified；复用/来源=historical_PPO_LR5_Decay_reused
  - C1选中：Ep4000；checkpoint=/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/stage_4000.pt
- DDQN(ddqn)：已完成候选 4/4；指定checkpoint完整性[Ep3500:OK, Ep4000:OK, Ep4500:OK, Ep5000:OK]；状态=selected；复用/来源=new
  - 已完成候选当前最佳：Ep4500 AvgReward=0.669964317695947 SR=0.49333333333333335 L=117.21570970071514
  - C1选中：Ep4500；checkpoint=/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/stage_4500.pt
- DDPG(ddpg)：已完成候选 4/4；指定checkpoint完整性[Ep3500:OK, Ep4000:OK, Ep4500:OK, Ep5000:OK]；状态=selected；复用/来源=new
  - 已完成候选当前最佳：Ep4500 AvgReward=0.6648627145182318 SR=0.4 L=117.79749597283164
  - C1选中：Ep4500；checkpoint=/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/stage_4500.pt
- DQN(dqn)：已完成候选 4/4；指定checkpoint完整性[Ep3500:OK, Ep4000:OK, Ep4500:OK, Ep5000:OK]；状态=selected；复用/来源=new
  - 已完成候选当前最佳：Ep4000 AvgReward=0.6272124263551094 SR=0.5 L=141.16993541722172
  - C1选中：Ep4000；checkpoint=/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/stage_4000.pt
- SAC(sac)：已完成候选 4/4；指定checkpoint完整性[Ep3500:OK, Ep4000:OK, Ep4500:OK, Ep5000:OK]；状态=selected；复用/来源=new
  - 已完成候选当前最佳：Ep4000 AvgReward=0.698223684245143 SR=0.4033333333333333 L=102.21218345703785
  - C1选中：Ep4000；checkpoint=/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt

四、Val-Seen 完整2498闭环测试进度
- PPO：已完成 Ep4000；任务 2498/2498；最终 AvgReward=0.6952352170692514 SR=52.2017614091273 L=113.8633888560253 C=5508.3249249553555 SLE=0.3882805512795924
- DDQN：已完成 Ep4500；任务 2498/2498；最终 AvgReward=0.655474772727445 SR=50.08006405124099 L=125.30506750197017 C=6241.617338611156 SLE=0.3596067098674263
- DDPG：已完成 Ep4500；任务 2498/2498；最终 AvgReward=0.6534254098563644 SR=40.47237790232186 L=125.61326792243797 C=4538.790581159917 SLE=0.290336756922912
- DQN：已完成 Ep4000；任务 2498/2498；最终 AvgReward=0.607844752061901 SR=51.521216973578866 L=148.42408489770415 C=7656.413341015091 SLE=0.34315490638810003
- SAC：已完成 Ep4000；任务 2498/2498；最终 AvgReward=0.697344641718776 SR=43.67493995196157 L=106.91233173209864 C=4305.602189352545 SLE=0.3316881319778343

五、异常 / 稳定性 / 恢复
- 未发现训练Traceback/OOM/NaN；策略坍塌/低奖励作为研究结果记录，不自动调参或重启。
- ops: status=all_training_done pid=2073226 updated=2026-12-29 02:59:59；watchdog: 2026-12-29 02:56:10 n_failed=0；active=无
- 最近一次GitHub推送：val_dqn commit=975481b78f6d391dd702e4ebcc8babe48511d639 remote_verified=True time=2026-12-29 02:56:52

六、预计完成时间
- sac_s3_resume：6000/6000；速度=24.99170777162341；ETA=已完成
- dqn：6000/6000；速度=19.34350718227154；ETA=已完成
- td3_t3：5000/5000；速度=32.411284024561624；ETA=已完成
- td3_t4：5000/5000；速度=31.369498809903995；ETA=已完成
- 四组训练全部完成预计：全部训练已完成
- 说明：M100/M200为严格完整窗口（原始reward均值，无二次平滑）；SLE_train为训练代理指标非闭环SLE；未完成C1/Val-Seen临时结果已标注。
