# K11 Val-Seen 完整闭环验证报告

**范围**：所有正式与补充 Val-Seen 2498 条唯一任务连续非分片闭环评估；所有策略独立初始化环境与历史 SR 窗口（空启动 Beta 先验 mean0.5 weight20，window100，任务终止后更新；历史 DRL SR 与专家闭环 SR 先验相互独立）。评估关闭探索噪声（DQN/DDPG masked argmax；PPO masked softmax argmax 确定动作）。奖励统一 K10-A `ref_k10a`。

## 1. 全部 Val-Seen 指标（7 类指标统一重算）

| Experiment | Group | Strategy | Ep | N | Succ | Fail | Avg Reward | SR | Single-step L(ms) | Cum L(ms) | Cum L(s) | LCSR@100 | LCSR@120 | LCSR@150 | LCSR@200 | Audit | Reuse/Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A | k10a_fixed_val_seen | Max-Quality-SR |  | 2498 | 1457 | 1041 | 0.567215 | 58.33% | 171.99 | 8887.2 | 8.887 | 1.88% | 7.21% | 17.93% | 43.03% | PASS | historical_reused_fixed |
| K10-A | k10a_fixed_val_seen | Min-Latency |  | 2498 | 1205 | 1293 | 0.745031 | 48.24% | 91.03 | 4265.8 | 4.266 | 37.15% | 43.71% | 47.16% | 48.24% | PASS | historical_reused_fixed |
| K10-A | k10a_fixed_val_seen | Weighted05-SR |  | 2498 | 1393 | 1105 | 0.711138 | 55.76% | 107.90 | 5454.9 | 5.455 | 22.70% | 41.55% | 53.00% | 55.76% | PASS | historical_reused_fixed |
| K10-A | k10a_val_seen_formal | DQN | 4000 | 2498 | 1273 | 1225 | 0.681759 | 50.96% | 118.23 | 5531.3 | 5.531 | 12.93% | 30.50% | 44.96% | 50.40% | PASS | historical_source_k10a |
| K10-A | k10a_val_seen_formal | DDPG | 1500 | 2498 | 1200 | 1298 | 0.702846 | 48.04% | 108.21 | 5051.5 | 5.051 | 20.26% | 35.19% | 45.04% | 47.96% | PASS | historical_source_k10a |
| K10-A | k10a_val_seen_formal | PPO | 5000 | 2498 | 1258 | 1240 | 0.651945 | 50.36% | 127.80 | 6185.5 | 6.185 | 12.97% | 23.74% | 37.55% | 48.36% | PASS | historical_source_k10a |
| K10-A | k10a_val_seen_formal | TD3 | 3000 | 2498 | 996 | 1502 | 0.681417 | 39.87% | 113.99 | 4175.5 | 4.175 | 15.25% | 24.98% | 34.23% | 39.51% | PASS | historical_source_k10a |
| K10-A | k10a_val_seen_formal | SAC | 5000 | 2498 | 1051 | 1447 | 0.702471 | 42.07% | 104.44 | 4304.9 | 4.305 | 20.54% | 32.79% | 39.91% | 42.03% | PASS | historical_source_k10a |
| K10-A | k10a_val_seen_ep5000_supplement | DQN | 5000 | 2498 | 1185 | 1313 | 0.660581 | 47.44% | 124.74 | 5929.8 | 5.930 | 11.21% | 23.14% | 37.67% | 46.56% | PASS | historical_source_k10a_supplement |
| K10-A | k10a_val_seen_ep5000_supplement | DDPG | 5000 | 2498 | 1323 | 1175 | 0.683497 | 52.96% | 119.63 | 5814.6 | 5.815 | 15.69% | 30.46% | 45.04% | 51.08% | PASS | historical_source_k10a_supplement |
| K10-A | k10a_val_seen_ep5000_supplement | TD3 | 5000 | 2498 | 979 | 1519 | 0.680924 | 39.19% | 114.64 | 3987.6 | 3.988 | 14.65% | 24.50% | 33.51% | 38.71% | PASS | historical_source_k10a_supplement |
| K11-A | k11a_sr_replace_val_seen | DQN | 5000 | 2498 | 1290 | 1208 | 0.690177 | 51.64% | 113.92 | 5506.3 | 5.506 | 18.49% | 35.71% | 46.20% | 50.52% | PASS | new_continuous_k11 |
| K11-A | k11a_sr_replace_val_seen | DDPG | 5000 | 2498 | 1284 | 1214 | 0.700394 | 51.40% | 111.19 | 5339.0 | 5.339 | 22.62% | 36.91% | 45.56% | 50.04% | PASS | new_continuous_k11 |
| K11-A | k11a_sr_replace_val_seen | PPO | 5000 | 2498 | 1349 | 1149 | 0.682687 | 54.00% | 119.35 | 6054.0 | 6.054 | 16.61% | 31.31% | 45.84% | 52.32% | PASS | new_continuous_k11 |
| K11-B | k11b_sr_append_val_seen | DQN | 5000 | 2498 | 1249 | 1249 | 0.686321 | 50.00% | 113.95 | 5481.5 | 5.482 | 16.69% | 33.23% | 45.40% | 49.76% | PASS | new_continuous_k11 |
| K11-B | k11b_sr_append_val_seen | DDPG | 1000 | 2498 | 885 | 1613 | 0.517409 | 35.43% | 186.17 | 6006.2 | 6.006 | 2.76% | 4.92% | 9.61% | 20.98% | PASS | new_continuous_k11 |
| K11-B | k11b_sr_append_val_seen | PPO | 5000 | 2498 | 1191 | 1307 | 0.672234 | 47.68% | 122.68 | 5694.4 | 5.694 | 12.37% | 25.34% | 38.39% | 46.68% | PASS | new_continuous_k11 |
| K11-C | k11c_val_seen_new | DDPG | 3500 | 2498 | 1381 | 1117 | 0.691772 | 55.28% | 117.99 | 6116.0 | 6.116 | 18.90% | 35.55% | 47.60% | 53.12% | PASS | new_continuous_k11c |
| K11-D | k11d_val_seen | Weighted alpha=0.0 |  | 2498 | 1205 | 1293 | 0.745031 | 48.24% | 91.03 | 4265.8 | 4.266 | 37.15% | 43.71% | 47.16% | 48.24% | PASS | historical_reused_exact_equivalent |
| K11-D | k11d_val_seen | Weighted alpha=0.1 |  | 2498 | 1237 | 1261 | 0.744584 | 49.52% | 91.30 | 4275.9 | 4.276 | 38.11% | 44.84% | 48.48% | 49.52% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.2 |  | 2498 | 1291 | 1207 | 0.742351 | 51.68% | 92.71 | 4444.5 | 4.444 | 39.15% | 46.80% | 50.56% | 51.68% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.3 |  | 2498 | 1334 | 1164 | 0.736212 | 53.40% | 95.86 | 4704.7 | 4.705 | 36.87% | 47.24% | 52.20% | 53.40% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.4 |  | 2498 | 1366 | 1132 | 0.726918 | 54.68% | 100.34 | 4991.4 | 4.991 | 32.23% | 46.60% | 53.00% | 54.68% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.5 |  | 2498 | 1393 | 1105 | 0.711138 | 55.76% | 107.90 | 5454.9 | 5.455 | 22.70% | 41.55% | 53.00% | 55.76% | PASS | historical_reused_exact_equivalent |
| K11-D | k11d_val_seen | Weighted alpha=0.6 |  | 2498 | 1414 | 1084 | 0.697998 | 56.61% | 113.97 | 5820.1 | 5.820 | 17.01% | 35.87% | 51.80% | 56.57% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.7 |  | 2498 | 1425 | 1073 | 0.685195 | 57.05% | 119.30 | 6099.2 | 6.099 | 14.85% | 31.31% | 49.04% | 56.77% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.8 |  | 2498 | 1454 | 1044 | 0.647073 | 58.21% | 136.61 | 7009.4 | 7.009 | 12.13% | 22.26% | 36.47% | 54.56% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=0.9 |  | 2498 | 1457 | 1041 | 0.642877 | 58.33% | 138.76 | 7140.0 | 7.140 | 12.01% | 22.02% | 35.55% | 53.76% | PASS | new_continuous_k11d |
| K11-D | k11d_val_seen | Weighted alpha=1.0 |  | 2498 | 1457 | 1041 | 0.536056 | 58.33% | 186.82 | 9639.0 | 9.639 | 3.76% | 7.81% | 16.29% | 33.59% | PASS | new_continuous_k11d |

说明：成功任务平均单步时延 = 成功任务 `L_i=D_i/T_i` 的逐任务等权平均（绝非 sum D/sum T）；累积时延同时给出 ms 与 s；LCSR(tau)=sum_i[S_i*I(L_i<=tau)]/N，分母为全部 2498 条任务；零服务任务奖励 0、latency null、不参与成功时延。

## 2. 逐任务数据量与审计

| Group | 组数 | 每组 n | 总任务记录 | 全部 audit_pass |
|---|---|---|---|---|
| k10a_dev300 | 45 | 300 | 13500 | True |
| k10a_fixed_val_seen | 3 | 2498 | 7494 | True |
| k10a_val_seen_ep5000_supplement | 3 | 2498 | 7494 | True |
| k10a_val_seen_formal | 5 | 2498 | 12490 | True |
| k11a_sr_replace_dev300 | 27 | 300 | 8100 | True |
| k11a_sr_replace_val_seen | 3 | 2498 | 7494 | True |
| k11b_sr_append_dev300 | 27 | 300 | 8100 | True |
| k11b_sr_append_val_seen | 3 | 2498 | 7494 | True |
| k11c_val_seen_new | 1 | 2498 | 2498 | True |
| k11d_dev300 | 11 | 300 | 3300 | True |
| k11d_val_seen | 11 | 2498 | 27478 | True |

- K11-A/K11-B Dev-300 54 组 × 300 = 16,200 条；Val-Seen 6 组 × 2498 = 14,988 条。
- K11-C 新 Val-Seen DDPG ep3500 2498 条；K11-D Dev-300 11×300=3,300 条、Val-Seen 11×2498=27,478 条（其中 alpha 0.0/0.5 各 2498 条历史精确等价复用、其余 9×2498=22,482 条新增）。
- 所有新增/复用 journal 通过任务 ID/顺序、reward 恒等式、T/D/L、历史 SR before/after、零服务、checkpoint SHA 审计；无缺漏、重复或异常终止任务。

## 3. 共同成功任务配对分析摘要（详细 CI 见 K11_PAIRED_SUCCESS_ANALYSIS.csv）

| Group | Split | A | B | N | BothSucc | OnlyA | OnlyB | BothFail | ΔSR(A-B) | SR CI low | SR CI high | Common L_A(ms) | Common L_B(ms) | ΔL(A-B,ms) | A lower ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs_weighted05_sr | val_seen | K10-A:DQN | K10-A:Weighted05-SR | 2498 | 1105 | 168 | 288 | 937 | -0.0480 | -0.06485188150520416 | -0.03122497998398719 | 117.43 | 107.17 | 10.26 | 0.262 |
| vs_weighted05_sr | val_seen | K10-A:DDPG | K10-A:Weighted05-SR | 2498 | 1018 | 182 | 375 | 923 | -0.0773 | -0.09607686148919135 | -0.059247397918334666 | 107.33 | 107.78 | -0.45 | 0.498 |
| vs_weighted05_sr | val_seen | K10-A:TD3 | K10-A:Weighted05-SR | 2498 | 872 | 124 | 521 | 981 | -0.1589 | -0.17814251401120898 | -0.14090272217774225 | 112.53 | 105.88 | 6.65 | 0.335 |
| vs_weighted05_sr | val_seen | K10-A:SAC | K10-A:Weighted05-SR | 2498 | 911 | 140 | 482 | 965 | -0.1369 | -0.155724579663731 | -0.11849479583666933 | 103.80 | 105.87 | -2.07 | 0.499 |
| vs_weighted05_sr | val_seen | K10-A:PPO | K10-A:Weighted05-SR | 2498 | 1071 | 187 | 322 | 918 | -0.0540 | -0.07165732586068856 | -0.03641913530824665 | 127.51 | 107.39 | 20.12 | 0.272 |
| vs_weighted05_sr | val_seen | K11-A:DQN | K10-A:Weighted05-SR | 2498 | 1088 | 202 | 305 | 903 | -0.0412 | -0.059647718174539635 | -0.02401921537229784 | 112.73 | 106.39 | 6.34 | 0.358 |
| vs_weighted05_sr | val_seen | K11-B:DQN | K10-A:Weighted05-SR | 2498 | 1029 | 220 | 364 | 885 | -0.0576 | -0.07607085668534827 | -0.039621697357886364 | 113.11 | 105.93 | 7.18 | 0.346 |
| vs_weighted05_sr | val_seen | K11-A:DDPG | K10-A:Weighted05-SR | 2498 | 1067 | 217 | 326 | 888 | -0.0436 | -0.06204963971176942 | -0.025610488390712623 | 110.58 | 107.17 | 3.41 | 0.432 |
| vs_weighted05_sr | val_seen | K11-B:DDPG | K10-A:Weighted05-SR | 2498 | 729 | 156 | 664 | 949 | -0.2034 | -0.22377902321857485 | -0.1833466773418735 | 183.55 | 106.50 | 77.04 | 0.081 |
| vs_weighted05_sr | val_seen | K11-A:PPO | K10-A:Weighted05-SR | 2498 | 1121 | 228 | 272 | 877 | -0.0176 | -0.03482786228983187 | -0.00040032025620496394 | 118.15 | 106.59 | 11.56 | 0.326 |
| vs_weighted05_sr | val_seen | K11-B:PPO | K10-A:Weighted05-SR | 2498 | 1012 | 179 | 381 | 926 | -0.0809 | -0.09967974379503602 | -0.0632506004803843 | 121.70 | 107.79 | 13.91 | 0.232 |
| vs_weighted05_sr | val_seen | K11-C:K10-A DDPG ep3500 | K10-A:Weighted05-SR | 2498 | 1170 | 211 | 223 | 894 | -0.0048 | -0.02121697357886309 | 0.010808646917534028 | 116.66 | 106.88 | 9.77 | 0.324 |
| cross_variant | val_seen | K11-A:DQN | K10-A:DQN | 2498 | 1022 | 268 | 251 | 957 | 0.0068 | -0.011619295436349078 | 0.02322858286629298 | 113.04 | 117.19 | -4.15 | 0.592 |
| cross_variant | val_seen | K11-B:DQN | K10-A:DQN | 2498 | 997 | 252 | 276 | 973 | -0.0096 | -0.027622097678142513 | 0.008406725380304243 | 113.24 | 116.79 | -3.55 | 0.522 |
| cross_variant | val_seen | K11-B:DQN | K11-A:DQN | 2498 | 1010 | 239 | 280 | 969 | -0.0164 | -0.0344275420336269 | 0.0020016012810248197 | 113.59 | 112.01 | 1.59 | 0.465 |
| cross_variant | val_seen | K11-A:DDPG | K10-A:DDPG | 2498 | 1009 | 275 | 191 | 1023 | 0.0336 | 0.01721377101681345 | 0.05044035228182546 | 110.79 | 106.89 | 3.90 | 0.427 |
| cross_variant | val_seen | K11-B:DDPG | K10-A:DDPG | 2498 | 740 | 145 | 460 | 1153 | -0.1261 | -0.144515612489992 | -0.10728582866293035 | 185.43 | 106.11 | 79.33 | 0.054 |
| cross_variant | val_seen | K11-B:DDPG | K11-A:DDPG | 2498 | 781 | 104 | 503 | 1110 | -0.1597 | -0.17814251401120898 | -0.14291433146517213 | 184.77 | 109.78 | 75.00 | 0.055 |
| cross_variant | val_seen | K11-A:PPO | K10-A:PPO | 2498 | 1024 | 325 | 234 | 915 | 0.0364 | 0.018004403522818256 | 0.055244195356285025 | 117.55 | 127.38 | -9.83 | 0.608 |
| cross_variant | val_seen | K11-B:PPO | K10-A:PPO | 2498 | 940 | 251 | 318 | 989 | -0.0268 | -0.04603682946357086 | -0.007606084867894315 | 120.93 | 127.25 | -6.31 | 0.510 |
| cross_variant | val_seen | K11-B:PPO | K11-A:PPO | 2498 | 1016 | 175 | 333 | 974 | -0.0633 | -0.08086469175340272 | -0.047628102481985644 | 121.07 | 118.38 | 2.69 | 0.416 |
| vs_weighted05_sr | dev300 | K10-A:DQN (C1 per-algo) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 144 | 26 | 25 | 105 | 0.0033 | -0.043333333333333335 | 0.05 | 111.19 | 103.81 | 7.38 | 0.319 |
| vs_weighted05_sr | dev300 | K10-A:DDPG (C1 per-algo) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 127 | 13 | 42 | 118 | -0.0967 | -0.14333333333333334 | -0.05 | 106.63 | 105.30 | 1.33 | 0.457 |
| vs_weighted05_sr | dev300 | K10-A:TD3 (C1 per-algo) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 99 | 13 | 70 | 118 | -0.1900 | -0.24666666666666667 | -0.13333333333333333 | 108.56 | 103.09 | 5.47 | 0.343 |
| vs_weighted05_sr | dev300 | K10-A:SAC (C1 per-algo) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 109 | 21 | 60 | 110 | -0.1300 | -0.18666666666666668 | -0.07 | 99.42 | 103.07 | -3.65 | 0.578 |
| vs_weighted05_sr | dev300 | K10-A:PPO (C1 per-algo) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 130 | 30 | 39 | 101 | -0.0300 | -0.08333333333333333 | 0.02 | 126.56 | 104.91 | 21.65 | 0.285 |
| vs_weighted05_sr | dev300 | K11-A:DQN (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 136 | 23 | 33 | 108 | -0.0333 | -0.08333333333333333 | 0.016666666666666666 | 113.02 | 104.66 | 8.36 | 0.301 |
| vs_weighted05_sr | dev300 | K11-A:DDPG (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 128 | 28 | 41 | 103 | -0.0433 | -0.1 | 0.006666666666666667 | 106.90 | 103.75 | 3.15 | 0.461 |
| vs_weighted05_sr | dev300 | K11-A:PPO (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 131 | 29 | 38 | 102 | -0.0300 | -0.08008333333333333 | 0.023333333333333334 | 115.52 | 104.35 | 11.17 | 0.351 |
| vs_weighted05_sr | dev300 | K11-B:DQN (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 139 | 19 | 30 | 112 | -0.0367 | -0.08 | 0.01 | 113.17 | 103.86 | 9.31 | 0.381 |
| vs_weighted05_sr | dev300 | K11-B:DDPG (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 84 | 11 | 85 | 120 | -0.2467 | -0.30333333333333334 | -0.19 | 177.56 | 102.14 | 75.42 | 0.107 |
| vs_weighted05_sr | dev300 | K11-B:PPO (C1 selected) | K11-D:Weighted alpha=0.5 (Dev-300) | 300 | 128 | 29 | 41 | 102 | -0.0400 | -0.09333333333333334 | 0.013333333333333334 | 124.42 | 104.62 | 19.80 | 0.219 |
| cross_variant | dev300 | K11-A:DQN | K10-A:DQN | 300 | 134 | 25 | 36 | 105 | -0.0367 | -0.08675 | 0.016666666666666666 | 112.09 | 111.18 | 0.91 | 0.463 |
| cross_variant | dev300 | K11-B:DQN | K10-A:DQN | 300 | 136 | 22 | 34 | 108 | -0.0400 | -0.09 | 0.01 | 113.07 | 110.23 | 2.84 | 0.463 |
| cross_variant | dev300 | K11-A:DDPG | K10-A:DDPG | 300 | 113 | 43 | 27 | 117 | 0.0533 | 0.0 | 0.10666666666666667 | 107.09 | 106.24 | 0.85 | 0.434 |
| cross_variant | dev300 | K11-B:DDPG | K10-A:DDPG | 300 | 75 | 20 | 65 | 140 | -0.1500 | -0.21 | -0.09 | 182.34 | 109.30 | 73.03 | 0.120 |
| cross_variant | dev300 | K11-A:PPO | K10-A:PPO | 300 | 126 | 34 | 34 | 106 | 0.0000 | -0.05333333333333334 | 0.056666666666666664 | 115.75 | 125.03 | -9.28 | 0.595 |
| cross_variant | dev300 | K11-B:PPO | K10-A:PPO | 300 | 128 | 29 | 32 | 111 | -0.0100 | -0.06 | 0.04 | 122.29 | 125.56 | -3.26 | 0.516 |

CI 为按任务 ID 严格配对的 task-level bootstrap 与按 map 场景聚类的 cluster bootstrap 95% 区间；单 seed 的任务级区间不解释为多随机种子稳定性结论。

## 4. 关键对比与复用说明

- K10-A formal 5 算法结果直接作为历史参照；K10-A ep5000 supplement（DQN/DDPG/TD3）仅作历史补充单列，不参与选择；三种启发式策略（Min-Latency/Max-Quality-SR/Weighted05-SR）为 K10-A 历史 K7-D-SR 精确协议复用并以 K10-A 奖励重算。
- K11-A/K11-B 正式 Val-Seen 仅评估 C1 选中 checkpoint（每变体每算法 1 个）；未用 Val-Seen 反选 checkpoint，未运行替代标准 Val-Seen。
- K11-C 唯一选中 checkpoint 中 SAC ep5000 与 DQN ep4000 复用 K10-A formal；DDPG ep3500 为本次新增。
- K11-D Val-Seen 全部 11 alpha：alpha=0.0（Min-Latency）与 alpha=0.5（Weighted05-SR）严格等价复用；alpha=1.0 因与 Max-Quality-SR 随机并列规则不等价而新增执行，其余 8 个 alpha 亦新增。

图 7：`plots/fig7_val_seen_final_4metric_comparison.png/.pdf`（4 指标对比）；图 5/6 与 `K11_PARETO_AND_LCSR_ANALYSIS.md`。
