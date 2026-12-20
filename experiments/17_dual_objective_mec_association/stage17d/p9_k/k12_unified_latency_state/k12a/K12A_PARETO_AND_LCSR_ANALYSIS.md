# K12-A Pareto 前沿与 LCSR 分析报告

**生成时间**：2026-12-20 20:59:37；Val-Seen 全部 2498 条任务；Pareto 使用真实指标（横轴成功任务平均单步时延越低越好，纵轴 SR 越高越好）；非支配集合由精确两两支配关系计算，未将所有权重点简单连接称为前沿。

### 非支配前沿（Val-Seen SR–Latency）

Weighted alpha=0.0, Heuristic min_latency, Heuristic raga, Weighted alpha=0.1, Heuristic weighted01_sr, Weighted alpha=0.2, Weighted alpha=0.3, Heuristic weighted03_sr, Weighted alpha=0.4, Weighted alpha=0.5, Heuristic weighted05_sr, Weighted alpha=0.6, Weighted alpha=0.7, Weighted alpha=0.8, Weighted alpha=0.9

### K12-A / K11-A 是否进入非支配前沿

| 策略 | 进入前沿 |
|---|---|
| K12-A DQN | False |
| K12-A DDPG | False |
| K12-A TD3 | False |
| K12-A SAC | False |
| K12-A PPO | False |
| K11-A DQN | False |
| K11-A DDPG | False |
| K11-A TD3 | False |
| K11-A SAC | False |
| K11-A PPO | False |

### 点集（含 K11-D 全部11个 Weighted 权重点、RAGA、Max-Quality-SR、K11-A/K12-A）

| 策略 | 来源 | 成功单步ms | SR | Reward | 非支配 |
|---|---|---|---|---|---|
| K12-A DQN | K12-A | 117.71 | 52.8022% | 0.68213 | False |
| K12-A DDPG | K12-A | 127.65 | 41.1129% | 0.65816 | False |
| K12-A TD3 | K12-A | 107.34 | 38.6309% | 0.69644 | False |
| K12-A SAC | K12-A | 144.94 | 41.7934% | 0.60819 | False |
| K12-A PPO | K12-A | 112.49 | 47.3979% | 0.69492 | False |
| K11-A DQN | K11-A | 113.92 | 51.6413% | 0.69018 | False |
| K11-A DDPG | K11-A | 111.19 | 51.4011% | 0.70039 | False |
| K11-A TD3 | K11-A | 116.69 | 37.9504% | 0.67489 | False |
| K11-A SAC | K11-A | 102.10 | 42.8343% | 0.71328 | False |
| K11-A PPO | K11-A | 119.35 | 54.0032% | 0.68269 | False |
| Weighted alpha=0.0 | K11-D | 91.03 | 48.2386% | 0.74503 | True |
| Weighted alpha=0.1 | K11-D | 91.30 | 49.5196% | 0.74458 | True |
| Weighted alpha=0.2 | K11-D | 92.71 | 51.6813% | 0.74235 | True |
| Weighted alpha=0.3 | K11-D | 95.86 | 53.4027% | 0.73621 | True |
| Weighted alpha=0.4 | K11-D | 100.34 | 54.6837% | 0.72692 | True |
| Weighted alpha=0.5 | K11-D | 107.90 | 55.7646% | 0.71114 | True |
| Weighted alpha=0.6 | K11-D | 113.97 | 56.6053% | 0.69800 | True |
| Weighted alpha=0.7 | K11-D | 119.30 | 57.0456% | 0.68519 | True |
| Weighted alpha=0.8 | K11-D | 136.61 | 58.2066% | 0.64707 | True |
| Weighted alpha=0.9 | K11-D | 138.76 | 58.3267% | 0.64288 | True |
| Weighted alpha=1.0 | K11-D | 186.82 | 58.3267% | 0.53606 | False |
| Heuristic weighted01_sr | Heuristic | 91.30 | 49.5196% | 0.74458 | True |
| Heuristic weighted03_sr | Heuristic | 95.86 | 53.4027% | 0.73621 | True |
| Heuristic weighted05_sr | Heuristic | 107.90 | 55.7646% | 0.71114 | True |
| Heuristic min_latency | Heuristic | 91.03 | 48.2386% | 0.74503 | True |
| Heuristic max_quality_sr | Heuristic | 171.99 | 58.3267% | 0.56722 | False |
| Heuristic raga | Heuristic | 91.07 | 49.0392% | 0.74488 | True |

- 完整 LCSR(τ) 曲线（τ=0..400ms, step 1）见 `K12A_LCSR_CURVES.csv`；图10/图11 与源数据见 plots/。

