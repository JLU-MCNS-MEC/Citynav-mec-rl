# K12-Joint-DDPG-Hyperparam Stage1 独立报告 — H1 B128-LR5e-5

- 生成时间：2027-01-01 16:46:29（北京时间）
- 运行状态：H1 B128-LR5e-5 已完成 6000/6000 Episode；本次仅训练，不进行 Dev-300 C1 与 Val-Seen 闭环。

## 配置

- group=h1；task_name=`K12-Joint-DDPG-H1-B128`；batch_size=128；fixed_lr=5e-05；hidden_dims=[256, 256]；seed=42；warmup=2000；update_every=4；replay_cap=50000；tau=0.005；gamma=1.0；epsilon=1.0->0.05 over 4000；grad_clip=1.0。
- H0复用 K12-Joint-C-DDPG-2x256（batch64, LR5e-5），未重新训练。

## 末500轮核心指标（Ep5501-6000 原始 Episode Reward 算术平均）

| 指标 | H1 B128-LR5e-5 | H0 | 差值(g−H0) |
|---|---:|---:|---:|
| Average Reward | 0.790045 | 0.790536 | -0.000490 |
| SR% | 51.8000 | 51.8000 | 0.0000pp |
| 成功单步时延(ms) | 70.4941 | 70.7948 | -0.3008 |
| SLE_train | 0.435839 | 0.435489 | 0.000351 |
| Mean Power (W) | 0.180161 | 0.182216 | — |
| Mean Bandwidth (MHz) | 9.812919 | 9.812432 | — |
| JointSat95 | 0.816341 | 0.834798 | — |

## 稳定性和收敛效率

- 最优连续500轮 Reward=0.795789，best500−last500=0.005744；last500−prev500=-0.001282
- 最后1000轮 M200 std=0.005874；M200斜率=0.00000179/ep；全程M200最大回撤=0.024559；AUC raw=4284.6305，归一化AUC=0.714105
- 数值发散/NaN/Inf=False；硬坍塌=False；后期持续退化=False

| 阈值 | 首次达到Ep | 首次global_step | 首次updates | 稳定200窗口起始Ep | 稳定确认Ep |
|---:|---:|---:|---:|---:|---:|
| 0.70 | 2613 | 178492 | 44124 | 2865 | 3064 |
| 0.75 | 3480 | 244224 | 60557 | 3480 | 3679 |
| 0.78 | 4523 | 319280 | 79321 | 4531 | 4730 |
| 0.79 | 4605 | 324515 | 80629 | 4605 | 4804 |
| 0.80 | 4689 | 330605 | 82152 | 未达到 | 未达到 |

## 训练诊断（末500轮）

- Actor loss=-0.953439；Critic loss=0.000019；TD(abs)=0.003130；Mean Q=0.952888；Target Q=0.952884
- Actor grad norm=0.003679；Critic grad norm=0.006824；lr_actor=0.00005000；lr_critic=0.00005000；actual_batch=128.00
- GPU memory: {'group': 'h1', 'history_gpu_allocated_available_rows': 0, 'history_gpu_mean_mb': None, 'history_gpu_peak_mb': None, 'sampler_samples': 730, 'sampler_mean_mb': 8150.0, 'sampler_max_mb': 8150.0, 'note': 'H1/H2 history field queried default cuda:0 due read-only diagnostic bug and stored 0; real process GPU memory recorded by independent nvidia-smi sampler (started 10:39); H3 history uses corrected device-specific query'}
- 训练耗时：总训练 elapsed=22234.73 s；每1000轮耗时(s)={'1-1000': 3563.382899284363, '1001-2000': 3527.653172492981, '2001-3000': 3819.424156665802, '3001-4000': 3785.7752707004547, '4001-5000': 3786.1194746494293, '5001-6000': 3752.373683452606}
- 注意：实际耗时受同机其他GPU任务并发影响，配置间训练成本比较仅供描述性参考；H0历史未记录字段（actual_batch_size、td_error、GPU显存等）标注为不可用，不虚构。

## Checkpoint

- 12个正式checkpoint(500..6000)+last.pt：全部存在=True，完整恢复状态=True；明细见 `training/checkpoint_manifest_h1.json`。

## 输出文件

- `training/per_episode_h1.csv.gz`, `training/rolling_m100/150/200_h1.csv.gz`, `training/diagnostics_h1.json`, `training/resource_energy_h1.csv`, `training/checkpoint_manifest_h1.json`, `plots/stage1_h1_vs_h0.png/pdf`, `plots/source/stage1_h1_vs_h0_source.csv`
