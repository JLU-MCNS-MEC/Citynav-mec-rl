# K12-Joint-DDPG-Hyperparam Stage1 独立报告 — H2 B64-LR1e-4

- 生成时间：2027-01-01 16:34:43（北京时间）
- 运行状态：H2 B64-LR1e-4 已完成 6000/6000 Episode；本次仅训练，不进行 Dev-300 C1 与 Val-Seen 闭环。

## 配置

- group=h2；task_name=`K12-Joint-DDPG-H2-LR1e4`；batch_size=64；fixed_lr=0.0001；hidden_dims=[256, 256]；seed=42；warmup=2000；update_every=4；replay_cap=50000；tau=0.005；gamma=1.0；epsilon=1.0->0.05 over 4000；grad_clip=1.0。
- H0复用 K12-Joint-C-DDPG-2x256（batch64, LR5e-5），未重新训练。

## 末500轮核心指标（Ep5501-6000 原始 Episode Reward 算术平均）

| 指标 | H2 B64-LR1e-4 | H0 | 差值(g−H0) |
|---|---:|---:|---:|
| Average Reward | 0.792012 | 0.790536 | 0.001476 |
| SR% | 54.8000 | 51.8000 | 3.0000pp |
| 成功单步时延(ms) | 71.7310 | 70.7948 | 0.9362 |
| SLE_train | 0.459556 | 0.435489 | 0.024067 |
| Mean Power (W) | 0.196117 | 0.182216 | — |
| Mean Bandwidth (MHz) | 9.689593 | 9.812432 | — |
| JointSat95 | 0.906032 | 0.834798 | — |

## 稳定性和收敛效率

- 最优连续500轮 Reward=0.797263，best500−last500=0.005251；last500−prev500=0.004248
- 最后1000轮 M200 std=0.003594；M200斜率=0.00000946/ep；全程M200最大回撤=0.024443；AUC raw=4312.7377，归一化AUC=0.718790
- 数值发散/NaN/Inf=False；硬坍塌=False；后期持续退化=False

| 阈值 | 首次达到Ep | 首次global_step | 首次updates | 稳定200窗口起始Ep | 稳定确认Ep |
|---:|---:|---:|---:|---:|---:|
| 0.70 | 2297 | 155840 | 38461 | 2297 | 2496 |
| 0.75 | 3219 | 219575 | 54394 | 3322 | 3521 |
| 0.78 | 4080 | 279071 | 69268 | 4082 | 4281 |
| 0.79 | 4137 | 282703 | 70176 | 4579 | 4778 |
| 0.80 | 4680 | 322055 | 80014 | 未达到 | 未达到 |

## 训练诊断（末500轮）

- Actor loss=-0.943927；Critic loss=0.000019；TD(abs)=0.003406；Mean Q=0.943679；Target Q=0.943695
- Actor grad norm=0.002434；Critic grad norm=0.007977；lr_actor=0.00010000；lr_critic=0.00010000；actual_batch=64.00
- GPU memory: {'group': 'h2', 'history_gpu_allocated_available_rows': 0, 'history_gpu_mean_mb': None, 'history_gpu_peak_mb': None, 'sampler_samples': 705, 'sampler_mean_mb': 8150.0, 'sampler_max_mb': 8150.0, 'note': 'H1/H2 history field queried default cuda:0 due read-only diagnostic bug and stored 0; real process GPU memory recorded by independent nvidia-smi sampler (started 10:39); H3 history uses corrected device-specific query'}
- 训练耗时：总训练 elapsed=21473.88 s；每1000轮耗时(s)={'1-1000': 3387.6236453056335, '1001-2000': 3528.2792575359344, '2001-3000': 3697.7731680870056, '3001-4000': 3614.721117734909, '4001-5000': 3726.4689145088196, '5001-6000': 3519.0117704868317}
- 注意：实际耗时受同机其他GPU任务并发影响，配置间训练成本比较仅供描述性参考；H0历史未记录字段（actual_batch_size、td_error、GPU显存等）标注为不可用，不虚构。

## Checkpoint

- 12个正式checkpoint(500..6000)+last.pt：全部存在=True，完整恢复状态=True；明细见 `training/checkpoint_manifest_h2.json`。

## 输出文件

- `training/per_episode_h2.csv.gz`, `training/rolling_m100/150/200_h2.csv.gz`, `training/diagnostics_h2.json`, `training/resource_energy_h2.csv`, `training/checkpoint_manifest_h2.json`, `plots/stage1_h2_vs_h0.png/pdf`, `plots/source/stage1_h2_vs_h0_source.csv`
