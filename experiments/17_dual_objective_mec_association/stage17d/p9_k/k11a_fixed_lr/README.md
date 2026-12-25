# K11-A-FixedLR 固定学习率对照实验

## 目的与唯一变量
检验把 K11-A 中 DDPG/TD3/SAC 的 Actor/Critic 学习率从原来的
`3e-4 -> 1e-4`（4000 Episode 线性衰减）改为**全程固定 1e-4**后的训练效果。
唯一改变的变量是：
- Actor learning rate = 1e-4，全程固定，无衰减/调度；
- Critic learning rate = 1e-4，全程固定，无衰减/调度（TD3 双 Critic 共用 opt_q）；
- SAC 温度优化器保持原设置：alpha optimizer LR = 3e-4；alpha init=3e-4, min=1e-5,
  max=1e-3, target_entropy_coef=0.5, auto alpha 开启；
- 每个算法从 Episode 0 随机初始化独立训练 5000 Episode（seed=42），不加载旧
  DRL 权重/旧 replay/旧 optimizer，不续训旧 5000/6000/7000 结果。

其余全部保持 K11-A 原始有效配置：159-d state、10 维 MEC 动作、K10-A 奖励
`G=0.1*S+0.9*(1-L/400)`、hidden [256,256] ReLU、Adam、gamma=1、batch=128、
replay_cap=50000、warmup=2000、update_every=4、grad_clip=1.0、tau=0.005、
DDPG/TD3 epsilon 1.0->0.05/4000 ep、TD3 policy_delay=2 与双 Critic 目标平滑、
SAC 双 Critic/自动温度、冻结专家池 stage14r 与预测器 J1A_M/J1BC_M。

## 范围（明确禁止闭环）
本次只做训练与训练结果分析。**不执行** Dev-300、C1 checkpoint 筛选、
Val-Seen、Val-Unseen、Test、固定策略重测、PPO/DQN 重训、其他学习率组合、
奖励/状态空间修改、超过 5000 Episode 续训。

## 目录结构
- `scripts/fixed_lr_train.py`：独立训练入口（基于原 K11-A ext_train 适配，支持 ddpg/td3/sac，强制固定 LR 并逐 Episode 校验）。
- `scripts/fixedlr_common.py`、`fixedlr_state.py`、`fixedlr_ops.py`、`fixedlr_watchdog.py`：独立调度/汇报/监控。
- `scripts/fixedlr_smoke.py`：单元/配置/模拟 Episode LR/更新/checkpoint 测试。
- `configs/config.json`：FixedLR 配置与原始 K11-A effective_config/history 路径及 SHA。
- `ddpg/`、`td3/`、`sac/`：各算法轻量训练历史/配置/统计快照（大 checkpoint 留在服务器）。
- `data/`：配置一致性审计、窗口统计、动作集中度、LR 一致性检查、绘图源数据。
- `plots/`：4 张要求的 PNG(300+dpi)+PDF+源 CSV；`reports/`：各阶段与最终报告。
- `monitor/`、`logs/`：30 分钟主动汇报、进度持久化、恢复记录。

## 服务器路径
- 正式训练/检查点：`/data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/{ddpg,td3,sac}`
- 日志与监控：`/data/citynav_mec/logs/p9_k/k11a_fixed_lr/`
- 独立 tmux 会话：`citynav_k11a_fixed_lr`（ops / watchdog 窗口）。

## 启动命令（正式）
```bash
CUDA_VISIBLE_DEVICES=0 S17C_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
MEC_POSITIONS_FILE=/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json \
CITYNAV_DATA=/data/citynav_mec/datasets/citynav_data \
/home/zhangty/envs/citynav-mec/bin/python -I scripts/fixed_lr_train.py \
  --variant K11-A --algorithm ddpg --episodes 5000 --seed 42 \
  --device cuda:0 --out /data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/ddpg --save-every 100
```
TD3/SAC 同理，将 `ddpg` 替换为 `td3`/`sac`，由 `fixedlr_ops.py` 根据实时空闲显存
（要求 free >= 10000 MiB）动态启动，优先级 DDPG > TD3 > SAC。

## 原始 K11-A 对照
- DDPG: `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/{history.jsonl,effective_config.json}`（前 5000 ep）
- TD3: `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/{history.jsonl,effective_config.json}`（前 5000 ep）
- SAC: `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/{history.jsonl,effective_config.json}`（前 5000 ep）

## 验证状态
- 单元/配置/模拟 Episode LR/更新/checkpoint：16/16 PASS（`reports/SMOKE_TEST_REPORT.md`）。
- 真实环境 1-episode smoke（DDPG/TD3/SAC）：全部通过（`reports/ACTUAL_SMOKE_TEST_REPORT.md`）。
- DDPG 正式训练已于 2026-12-25 15:29 在 GPU0 启动；TD3/SAC 由调度器按空闲显存自动排队启动。
- 未修改此前 PPO 改进实验或其他实验目录/脚本；独立状态/锁/日志/tmux 会话。
