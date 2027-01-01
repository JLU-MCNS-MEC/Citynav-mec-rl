# K12-Joint-DDPG-Hyperparam Stage1 独立报告 — H3 B128-LR1e-4

- 生成时间：2027-01-01 18:38:03（北京时间）
- 运行状态：H3 B128-LR1e-4 已完成 6000/6000 Episode；本次仅训练，不进行 Dev-300 C1 与 Val-Seen 闭环。

## 配置

- group=h3；task_name=`K12-Joint-DDPG-H3-B128-LR1e4`；batch_size=128；fixed_lr=0.0001；hidden_dims=[256, 256]；seed=42；warmup=2000；update_every=4；replay_cap=50000；tau=0.005；gamma=1.0；epsilon=1.0->0.05 over 4000；grad_clip=1.0。
- H0复用 K12-Joint-C-DDPG-2x256（batch64, LR5e-5），未重新训练。

## 末500轮核心指标（Ep5501-6000 原始 Episode Reward 算术平均）

| 指标 | H3 B128-LR1e-4 | H0 | 差值(g−H0) |
|---|---:|---:|---:|
| Average Reward | 0.785090 | 0.790536 | -0.005445 |
| SR% | 51.6000 | 51.8000 | -0.2000pp |
| 成功单步时延(ms) | 72.2170 | 70.7948 | 1.4221 |
| SLE_train | 0.432156 | 0.435489 | -0.003333 |
| Mean Power (W) | 0.181185 | 0.182216 | — |
| Mean Bandwidth (MHz) | 9.711878 | 9.812432 | — |
| JointSat95 | 0.806084 | 0.834798 | — |

## 稳定性和收敛效率

- 最优连续500轮 Reward=0.788786，best500−last500=0.003696；last500−prev500=0.002481
- 最后1000轮 M200 std=0.006197；M200斜率=0.00001235/ep；全程M200最大回撤=0.024863；AUC raw=4248.5241，归一化AUC=0.708087
- 数值发散/NaN/Inf=False；硬坍塌=False；后期持续退化=False

| 阈值 | 首次达到Ep | 首次global_step | 首次updates | 稳定200窗口起始Ep | 稳定确认Ep |
|---:|---:|---:|---:|---:|---:|
| 0.70 | 2387 | 162262 | 40066 | 3029 | 3228 |
| 0.75 | 3727 | 258919 | 64230 | 3745 | 3944 |
| 0.78 | 5220 | 364267 | 90567 | 5289 | 5488 |
| 0.79 | 5473 | 382759 | 95190 | 未达到 | 未达到 |
| 0.80 | 未达到 | — | — | 未达到 | 未达到 |

## 训练诊断（末500轮）

- Actor loss=-0.955064；Critic loss=0.000017；TD(abs)=0.003376；Mean Q=0.954633；Target Q=0.954513
- Actor grad norm=0.004370；Critic grad norm=0.006834；lr_actor=0.00010000；lr_critic=0.00010000；actual_batch=128.00
- GPU memory: {'group': 'h3', 'history_gpu_allocated_available_rows': 6000, 'history_gpu_mean_mb': 7463.616885416666, 'history_gpu_peak_mb': 7477.96484375, 'sampler_samples': 705, 'sampler_mean_mb': 8132.933333333333, 'sampler_max_mb': 8150.0, 'note': 'H3 history uses corrected device-specific torch.cuda query; sampler also recorded'}
- 训练耗时：总训练 elapsed=21166.23 s；每1000轮耗时(s)={'1-1000': 3606.4781250953674, '1001-2000': 3485.418456554413, '2001-3000': 3565.9856576919556, '3001-4000': 3699.231368780136, '4001-5000': 3167.9251325130463, '5001-6000': 3641.19526219368}
- 注意：实际耗时受同机其他GPU任务并发影响，配置间训练成本比较仅供描述性参考；H0历史未记录字段（actual_batch_size、td_error、GPU显存等）标注为不可用，不虚构。

## Checkpoint

- 12个正式checkpoint(500..6000)+last.pt：全部存在=True，完整恢复状态=True；明细见 `training/checkpoint_manifest_h3.json`。

## 输出文件

- `training/per_episode_h3.csv.gz`, `training/rolling_m100/150/200_h3.csv.gz`, `training/diagnostics_h3.json`, `training/resource_energy_h3.csv`, `training/checkpoint_manifest_h3.json`, `plots/stage1_h3_vs_h0.png/pdf`, `plots/source/stage1_h3_vs_h0_source.csv`
