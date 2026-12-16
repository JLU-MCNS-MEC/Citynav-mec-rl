# Stage 17D-P9-K7-D 最终报告

生成时间：2026-12-16 16:11:34（北京时间 UTC+8）。仓库分支：`exp/citynav-mec-fixed50m-topdown`。
实验：K7-D = K7-A固定分母线性机制，权重0.3/0.7；`G=0.3*S+0.7*(1-D/80000)`，`D_upper=80000`，`gamma=1`，无历史SR分母；159维状态保留动态历史SR通道（索引128）；五算法DQN/SAC/TD3/DDPG/PPO均从Episode 0随机初始化训练5000 Episodes（Seed=42，mu_eta=0）。

## 一、执行完成概览

- Phase 0历史训练审计与no-feasible-MEC缓冲区修复、单元测试/真实smoke完成，历史实验未修改。
- Phase 1 K7-D奖励规范/配置矩阵/计划完成；Phase 2五算法训练完成/进行中状态以本报告各表为准；Phase 3固定策略审计与Max-Quality-Pure修正、Phase 4新Max-Quality完整Val-Seen/Val-Unseen及Min-Latency/Weighted05奖励重算完成；Phase 5 Dev-300候选选择完成；Phase 6/7正式Val-Seen/Val-Unseen五DRL+三固定策略完整非分片评测与独立奖励校验完成；Phase 8/9/12/13/14报告/图/资源/推送流水线见交付清单。

## 二、最终18问逐项回答

### 1. 历史训练中no_feasible_mec发生多少？
- 审计K5、K6-B、K6-D、K7-A/B/C共21个历史Run、110000 Episodes：`no_feasible_mec=0`、`invalid_mec_action=0`、`energy_budget_exhausted=0`；逐Run统计与完整性见 `K7D_NO_FEASIBLE_MEC_STATISTICS.csv`、`K7D_HISTORICAL_TRAINING_AUDIT.md` 与 `k7d_historical_audit_details.json`。所有历史日志完整可校验，缺失日志标记为不可验证而非0（本次无缺失）。

### 2. 被遗漏终止奖励对历史DRL的影响？
- 因历史全部110000 Episodes中no_feasible_mec事件为0，代码中无可行MEC分支在历史训练中从未触发，遗漏的终止奖励总量为0；因此不能将该代码缺陷认定为历史DRL表现不佳的原因，历史结果不受该修复的数值影响。修复仅保证未来/边界场景正确终止并合并终端奖励。

### 3. 修复后buffer奖励是否与episode日志一致？
- 单元测试8类场景全部通过（正常成功/正常失败/premature_stop/out_of_bounds/step_cap/有效动作后下一状态无可行MEC/初始无可行MEC/PPO跨Episode分块），五算法真实1-Episode smoke `buffer_reward_matches_log=True`、`reward_identity_diff≤1.1e-16`。K7-D五算法训练累计25000 Episodes：`buffer_reward_matches_log` 全为True=True，`|buffered_reward_sum-actual_reward|`最大0.000e+00；无可行MEC事件累计0次。逐算法见 `K7D_REWARD_CORRECTNESS_AUDIT.md`。

### 4. K7-D五DRL训练的奖励是否稳定提升？
- 各算法首500→末500：DQN: 首500 0.7415 → 末500 0.7734（Δ +0.0320，末500 std 0.1953）；SAC: 首500 0.7319 → 末500 0.7670（Δ +0.0350，末500 std 0.1674）；TD3: 首500 0.7411 → 末500 0.7637（Δ +0.0226，末500 std 0.1637）；DDPG: 首500 0.7333 → 末500 0.7672（Δ +0.0339，末500 std 0.2075）；PPO: 首500 0.7306 → 末500 0.7479（Δ +0.0174，末500 std 0.2017）。
- 首末比较中 5/5 算法末500平均实际奖励高于首500超过0.001；末500均保留原始波动统计（reward std）见 `K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`。是否称得上“稳定提升”需结合上表趋势/波动与末期平台，不能只看单一末点；报告不做超出数据的断言。

### 5. K7-D是否学到降低累积E2E的子目标？
- 首500→末500 E2E：DQN: E2E 12129→10534 ms（Δ -1595），SR +6.0pp；SAC: E2E 11846→6473 ms（Δ -5374），SR -4.0pp；TD3: E2E 12103→6092 ms（Δ -6011），SR -10.0pp；DDPG: E2E 12314→11389 ms（Δ -925），SR +8.6pp；PPO: E2E 13031→11801 ms（Δ -1230），SR +2.2pp。
- 有 5/5 算法末500平均累积E2E较首500降低超过100 ms；E2E变化与SR变化共存（延迟与成功率的取舍），详见各算法趋势报告与闭合评测E2E结果。

### 6. K7-D的SR相比K7-A如何？
- K7-A仅训练/评测DQN与SAC（无TD3/DDPG/PPO，且无正式Val-Seen/Val-Unseen正式评测，不伪造正式Val结果）。同条件可比的Dev-300/训练对照：
- DQN: K7-A Dev-300 ep5000 SR 46.33%、E2E 7644 ms；K7-D Dev-300 选中 ep2000 SR 54.33%、E2E 9973 ms；K7-D ep5000 SR 50.67%。 训练末500 SR：K7-A 48.6% vs K7-D 55.2%。
- SAC: K7-A Dev-300 ep5000 SR 43.67%、E2E 5589 ms；K7-D Dev-300 选中 ep5000 SR 44.00%、E2E 5810 ms；K7-D ep5000 SR 44.00%。 训练末500 SR：K7-A 39.2% vs K7-D 41.2%。
- 注意K7-D同时改变了奖励权重(0.1/0.9→0.3/0.7)与协议（K7-A Dev-300使用检查点后训练SR上下文；K7-D Dev-300使用空窗口动态SR状态），因此SR差异不是仅由分母机制单独导致的因果结论。

### 7. 同为0.3/0.7取消历史SR分母后，K7-D vs K6-D训练与闭环差异？
- 训练对照（末500，统一K7-D参考奖励/SR/E2E）：DQN: K6-D Ref 0.7774 vs K7-D 0.7734；SAC: K6-D Ref 0.7650 vs K7-D 0.7670；TD3: K6-D Ref 0.7598 vs K7-D 0.7637；DDPG: K6-D Ref 0.7858 vs K7-D 0.7672；PPO: K6-D Ref 0.7682 vs K7-D 0.7479。
- 正式闭环（动态SR状态，统一K7-D参考公式 `0.3S+0.7(1-D/80000)`）：
  - val_seen DQN: K6-D Ref(K7-D) 0.7567 / SR 49.32% / E2E 10434 ms → K7-D 0.7509 / 52.40% / 12151 ms
  - val_seen SAC: K6-D Ref(K7-D) 0.7627 / SR 44.44% / E2E 8070 ms → K7-D 0.7609 / 40.03% / 6764 ms
  - val_seen TD3: K6-D Ref(K7-D) 0.7542 / SR 38.55% / E2E 7018 ms → K7-D 0.7564 / 37.23% / 6324 ms
  - val_seen DDPG: K6-D Ref(K7-D) 0.7647 / SR 44.24% / E2E 7773 ms → K7-D 0.7618 / 43.07% / 7703 ms
  - val_seen PPO: K6-D Ref(K7-D) 0.7507 / SR 50.08% / E2E 11373 ms → K7-D 0.7512 / 50.08% / 11321 ms
  - val_unseen DQN: K6-D Ref(K7-D) 0.7329 / SR 39.84% / E2E 9903 ms → K7-D 0.7260 / 46.74% / 13051 ms
  - val_unseen SAC: K6-D Ref(K7-D) 0.7388 / SR 39.07% / E2E 8957 ms → K7-D 0.7354 / 34.54% / 7798 ms
  - val_unseen TD3: K6-D Ref(K7-D) 0.7310 / SR 32.91% / E2E 7736 ms → K7-D 0.7440 / 36.34% / 7429 ms
  - val_unseen DDPG: K6-D Ref(K7-D) 0.7386 / SR 39.28% / E2E 9058 ms → K7-D 0.7441 / 41.30% / 9122 ms
  - val_unseen PPO: K6-D Ref(K7-D) 0.7308 / SR 43.74% / E2E 11472 ms → K7-D 0.7153 / 41.30% / 12406 ms
- K6-D使用历史SR分母奖励训练，K7-D使用固定分母奖励训练；正式闭环分别使用各自动态历史SR状态协议并按统一公式比较，具体差异见上及 `K6B_K6D_K7D_VAL_COMPARISON.md`。

### 8. 历史SR分母是否有助于联合优化，还是主要放大奖励波动？
- 配对训练证据（末500）：
  - DQN: K6-D实际Reward std 0.2260 / 统一Ref std 0.1828 / SR 51.8% / E2E 8915 → K7-D实际(std) 0.1953 / 统一Ref std 0.1953 / SR 55.2% / E2E 10534
  - SAC: K6-D实际Reward std 0.1960 / 统一Ref std 0.1641 / SR 40.4% / E2E 6426 → K7-D实际(std) 0.1674 / 统一Ref std 0.1674 / SR 41.2% / E2E 6473
  - TD3: K6-D实际Reward std 0.1994 / 统一Ref std 0.1641 / SR 39.2% / E2E 6607 → K7-D实际(std) 0.1637 / 统一Ref std 0.1637 / SR 39.0% / E2E 6092
  - DDPG: K6-D实际Reward std 0.2394 / 统一Ref std 0.1921 / SR 55.6% / E2E 9257 → K7-D实际(std) 0.2075 / 统一Ref std 0.2075 / SR 55.6% / E2E 11389
  - PPO: K6-D实际Reward std 0.2455 / 统一Ref std 0.1914 / SR 53.0% / E2E 10377 → K7-D实际(std) 0.2017 / 统一Ref std 0.2017 / SR 50.4% / E2E 11801
- 动态历史SR分母使实际奖励标准差相对K7-D固定分母平均为 1.18 倍（末500，5算法），说明它显著改变/放大了不同SR估计下的奖励尺度与波动；是否带来联合优化收益需看统一SR/E2E/Ref指标是否一致占优，上表与闭环对照显示未形成一致占优（若无则结论为：主要作用是改变奖励尺度/波动，而非稳定联合优化）。K6-B vs K7-A（0.1/0.9）历史结果亦作为对照记录在 `EXPERIMENT_STATE.md`/K7报告但K7-A无正式Val。

### 9. K7-D五DRL Val-Seen四指标？
| 算法 | 选中Ckpt | 平均K7-D奖励 | SR | 成功数/2498 | 平均累积E2E ms | SR加权E2E ms |
|---|---:|---:|---:|---:|---:|---:|
| DQN | ep2000 | 0.7509 | 52.40% | 1309/2498 | 12151 | 23188 |
| SAC | ep5000 | 0.7609 | 40.03% | 1000/2498 | 6764 | 16897 |
| TD3 | ep4500 | 0.7564 | 37.23% | 930/2498 | 6324 | 16988 |
| DDPG | ep1000 | 0.7618 | 43.07% | 1076/2498 | 7703 | 17882 |
| PPO | ep3000 | 0.7512 | 50.08% | 1251/2498 | 11321 | 22606 |

### 10. K7-D五DRL Val-Unseen四指标？
| 算法 | 选中Ckpt | 平均K7-D奖励 | SR | 成功数/2826 | 平均累积E2E ms | SR加权E2E ms |
|---|---:|---:|---:|---:|---:|---:|
| DQN | ep2000 | 0.7260 | 46.74% | 1321/2826 | 13051 | 27919 |
| SAC | ep5000 | 0.7354 | 34.54% | 976/2826 | 7798 | 22578 |
| TD3 | ep4500 | 0.7440 | 36.34% | 1027/2826 | 7429 | 20442 |
| DDPG | ep1000 | 0.7441 | 41.30% | 1167/2826 | 9122 | 22090 |
| PPO | ep3000 | 0.7153 | 41.30% | 1167/2826 | 12406 | 30042 |

### 11. 新纯Max-Quality与旧Max-Quality闭环差异？
- val_seen: 旧版奖励 0.7777→新版 0.7541（Δ -0.0236）；SR 58.33%→58.33%（Δ +0.00pp）；平均累积E2E 11115→13814 ms；SR加权E2E 19056→23683 ms。新版在最高质量可行MEC内均匀随机平局，消除旧版时延次级平局偏好；详见 `K7D_MAX_QUALITY_OLD_VS_NEW.md`。
- val_unseen: 旧版奖励 0.7515→新版 0.7095（Δ -0.0421）；SR 51.59%→51.59%（Δ +0.00pp）；平均累积E2E 11798→16606 ms；SR加权E2E 22867→32188 ms。新版在最高质量可行MEC内均匀随机平局，消除旧版时延次级平局偏好；详见 `K7D_MAX_QUALITY_OLD_VS_NEW.md`。

### 12. 同一K7-D公下DRL与固定策略对比？
- val_seen: 最优DRL DDPG 奖励 0.7618、SR 43.07%、E2E 7703 ms；最优固定策略 Weighted05 奖励 0.7979、SR 57.25%、E2E 8441 ms。超过各固定策略的DRL数量：Min-Latency 0/5，Max-Quality-Pure 3/5，Weighted05 0/5。
- val_unseen: 最优DRL DDPG 奖励 0.7441、SR 41.30%、E2E 9122 ms；最优固定策略 Min-Latency 奖励 0.7709、SR 41.37%、E2E 6076 ms。超过各固定策略的DRL数量：Min-Latency 0/5，Max-Quality-Pure 5/5，Weighted05 0/5。
- 完整8方法四指标表与图见 `K7D_VAL_SEEN_RESULTS.md`、`K7D_VAL_UNSEEN_RESULTS.md`、`K7D_FIXED_STRATEGIES_COMPARISON.md` 及 `k7d_val_{seen,unseen}_8methods_4metrics.png/pdf`。

### 13. 综合最优DRL算法？
- 按Val-Seen 2498 + Val-Unseen 2826合并任务加权平均K7-D奖励排序：**DDPG** 最优（合并奖励 0.7524，合并SR 42.13%，合并平均累积E2E 8456 ms）。分split最优：Val-Seen DDPG（0.7618），Val-Unseen DDPG（0.7441）。
- 合并排序：DDPG 0.7524 (SR 42.13%, E2E 8456)；TD3 0.7498 (SR 36.76%, E2E 6911)；SAC 0.7474 (SR 37.11%, E2E 7313)；DQN 0.7377 (SR 49.40%, E2E 12629)；PPO 0.7322 (SR 45.42%, E2E 11897)。

### 14. 是否有K7-D算法在Val-Seen/Val-Unseen达到50% SR？
- val_seen: 最高DRL SR为 DQN 52.40%，达到50%。
- val_unseen: 最高DRL SR为 DQN 46.74%，未达到50%。
- 所有8方法SR最高值：val_seen Max-Quality-Pure 58.33%；val_unseen Max-Quality-Pure 51.59%。

### 15. K7-D相对K6-B/K6-D的泛化如何？
- val_seen 五DRL平均: K6-B Ref(K7-D) 0.7553 / SR 39.38% / E2E 7185 ms → K7-D 0.7562 / 44.56% / 8853 ms（ΔRef +0.0010, ΔSR +5.19pp, ΔE2E +1668 ms）。
- val_seen 五DRL平均: K6-D Ref(K7-D) 0.7578 / SR 45.32% / E2E 8933 ms → K7-D 0.7562 / 44.56% / 8853 ms（ΔRef -0.0016, ΔSR -0.76pp, ΔE2E -81 ms）。
- val_unseen 五DRL平均: K6-B Ref(K7-D) 0.7351 / SR 35.77% / E2E 8256 ms → K7-D 0.7330 / 40.04% / 9961 ms（ΔRef -0.0021, ΔSR +4.27pp, ΔE2E +1705 ms）。
- val_unseen 五DRL平均: K6-D Ref(K7-D) 0.7344 / SR 38.97% / E2E 9425 ms → K7-D 0.7330 / 40.04% / 9961 ms（ΔRef -0.0015, ΔSR +1.08pp, ΔE2E +536 ms）。
- 逐算法/逐split统一对照见 `K6B_K6D_K7D_VAL_COMPARISON.md` 与 `k6b_k6d_k7d_{val_seen,val_unseen}_comparison.png/pdf`；K7-D Seen vs Unseen泛化见 `K7D_SEEN_VS_UNSEEN_GENERALIZATION.md` 与 `k7d_drl_seen_vs_unseen_generalization.png/pdf`。K7-A无正式Val结果，未伪造其数值；训练/Dev-300消融见 `K6B_K6D_K7A_K7D_ABLATION_REPORT.md`。

### 16. 是否存在快速失败奖励利用（fast-failure reward exploitation）？
- 结构上：K7-D奖励无成功门控，失败任务仍获得 `0.7*(1-D/80000)`；若快速失败（D小）可保留正奖励，但失去0.3成功项且通常导航失败。形式证据（K7-D训练与正式Val）：
  - DQN val_seen: 正式Val premature_stop 8.41% / step_cap 7.49% / OOB 31.71% / collision 0.00%；训练全期 premature_stop 7.62%、末500 8.00%。
  - DQN val_unseen: 正式Val premature_stop 7.08% / step_cap 7.68% / OOB 38.50% / collision 0.00%；训练全期 premature_stop 7.62%、末500 8.00%。
  - SAC val_seen: 正式Val premature_stop 5.64% / step_cap 0.04% / OOB 54.28% / collision 0.00%；训练全期 premature_stop 7.14%、末500 6.80%。
  - SAC val_unseen: 正式Val premature_stop 4.39% / step_cap 0.00% / OOB 61.04% / collision 0.04%；训练全期 premature_stop 7.14%、末500 6.80%。
  - TD3 val_seen: 正式Val premature_stop 5.00% / step_cap 0.04% / OOB 57.73% / collision 0.00%；训练全期 premature_stop 6.36%、末500 5.20%。
  - TD3 val_unseen: 正式Val premature_stop 3.82% / step_cap 0.07% / OOB 59.77% / collision 0.00%；训练全期 premature_stop 6.36%、末500 5.20%。
  - DDPG val_seen: 正式Val premature_stop 4.00% / step_cap 2.32% / OOB 50.60% / collision 0.00%；训练全期 premature_stop 7.42%、末500 7.40%。
  - DDPG val_unseen: 正式Val premature_stop 3.22% / step_cap 2.65% / OOB 52.83% / collision 0.00%；训练全期 premature_stop 7.42%、末500 7.40%。
  - PPO val_seen: 正式Val premature_stop 7.53% / step_cap 6.16% / OOB 36.23% / collision 0.00%；训练全期 premature_stop 8.42%、末500 7.60%。
  - PPO val_unseen: 正式Val premature_stop 5.59% / step_cap 5.52% / OOB 47.59% / collision 0.00%；训练全期 premature_stop 8.42%、末500 7.60%。
  - 训练失败子集中，premature_stop 的平均离线奖励/D：DQN premature n=381 reward=0.627 D=8289ms；SAC premature n=357 reward=0.648 D=5905ms；TD3 premature n=318 reward=0.637 D=7143ms；DDPG premature n=371 reward=0.630 D=8032ms；PPO premature n=421 reward=0.620 D=9152ms。
  - 正式Val失败任务离线奖励（K7-D公式，仅S=0的时延项）与premature_stop证据：
    - DQN val_seen: 失败数1189，失败平均奖励 0.549、最大 0.699，奖励>0.5的失败任务 852；premature_stop n=210，平均D 8113 ms，平均奖励 0.629，最大奖励 0.699。
    - DQN val_unseen: 失败数1505，失败平均奖励 0.545、最大 0.698，奖励>0.5的失败任务 1093；premature_stop n=200，平均D 8667 ms，平均奖励 0.624，最大奖励 0.698。
    - SAC val_seen: 失败数1498，失败平均奖励 0.627、最大 0.699，奖励>0.5的失败任务 1493；premature_stop n=141，平均D 4687 ms，平均奖励 0.659，最大奖励 0.699。
    - SAC val_unseen: 失败数1850，失败平均奖励 0.617、最大 0.699，奖励>0.5的失败任务 1843；premature_stop n=124，平均D 5925 ms，平均奖励 0.648，最大奖励 0.699。
    - TD3 val_seen: 失败数1568，失败平均奖励 0.632、最大 0.699，奖励>0.5的失败任务 1562；premature_stop n=125，平均D 4650 ms，平均奖励 0.659，最大奖励 0.699。
    - TD3 val_unseen: 失败数1799，失败平均奖励 0.622、最大 0.699，奖励>0.5的失败任务 1789；premature_stop n=108，平均D 5052 ms，平均奖励 0.656，最大奖励 0.699。
    - DDPG val_seen: 失败数1422，失败平均奖励 0.615、最大 0.699，奖励>0.5的失败任务 1345；premature_stop n=100，平均D 5071 ms，平均奖励 0.656，最大奖励 0.699。
    - DDPG val_unseen: 失败数1659，失败平均奖励 0.599、最大 0.699，奖励>0.5的失败任务 1513；premature_stop n=91，平均D 6216 ms，平均奖励 0.646，最大奖励 0.699。
    - PPO val_seen: 失败数1247，失败平均奖励 0.563、最大 0.699，奖励>0.5的失败任务 963；premature_stop n=188，平均D 8940 ms，平均奖励 0.622，最大奖励 0.699。
    - PPO val_unseen: 失败数1659，失败平均奖励 0.559、最大 0.699，奖励>0.5的失败任务 1280；premature_stop n=158，平均D 8011 ms，平均奖励 0.630，最大奖励 0.699。
  - 判断：若快速失败率与末500 premature_stop 没有系统性升高，且失败任务平均D/奖励未显示出比其它失败类型更高的奖励，则不能认定发生了明显奖励利用；若某些算法末500 premature_stop 上升且其失败D较低/奖励较高，则存在该风险信号。以上表实际数值为准，推断与事实分开：“失败仍可获正奖励”是公式事实；“DRL策略主动利用快速失败”需要上述行为变化证据支持，不能仅凭公式断言。

### 17. DRL表现不佳的原因（区分证据与推测）？
- 证据1（性能差距）：在统一K7-D奖励/同一任务与部署/同一动态SR协议下，比较 `K7D_VAL_SEEN_RESULTS.md`/`K7D_VAL_UNSEEN_RESULTS.md` 中DRL最优与固定策略最优的奖励/SR/E2E差距（见第12问数值及8方法图）。
- 证据2（失败模式）：各方法失败类型分布与成功/失败E2E/步数见 `k7d_val_*_failure_type_distribution_8methods.png/pdf` 及结果表；DRL失败以哪些类型为主可与固定策略对照。
- 证据3（专家选择）：DRL与固定策略的专家选择比例及节点选择见 `k7d_val_*_expert_selection_5drl_vs_3fixed.png/pdf`；若DRL明显偏向/缺失某些专家或未充分利用专家适配性，这是可观测证据。 数值（5 DRL均值 vs 3固定均值，Δ）：val_seen small 26.2% vs 6.5%（+19.8pp）；val_seen medium 22.9% vs 5.1%（+17.8pp）；val_seen ts 16.7% vs 54.0%（-37.4pp）；val_seen tm 22.3% vs 17.8%（+4.4pp）；val_seen large 11.9% vs 16.5%（-4.6pp）；val_unseen small 25.3% vs 6.4%（+18.9pp）；val_unseen medium 30.1% vs 8.1%（+22.0pp）；val_unseen ts 15.4% vs 60.7%（-45.3pp）；val_unseen tm 23.2% vs 15.5%（+7.7pp）；val_unseen large 6.0% vs 9.2%（-3.3pp）。
- 证据4（奖励/训练）：K7-D训练曲线显示奖励提升幅度与波动、E2E与SR取舍（第4/5问）；K7-D消除历史SR分母后与K6-D闭环/训练对照（第7/8/15问）检验奖励机制因素。
- 证据5（状态/专家/学习策略）：159维状态与预测器在所有方法间一致（固定策略不读状态而DRL读159维）；若固定策略在相同专家池与部署下优于DRL，说明限制至少部分来自策略学习/泛化或状态-动作映射，而非环境/专家池不可用；DRL之间差异（第13问）说明算法学习策略影响。
- 推测（未由本实验单独识别）：奖励权重0.3/0.7对E2E/SR的偏好、状态中历史SR/预测器特征噪声、专家可行性/适配性分布、离线回放/探索不足等都可能贡献差距，但本实验没有做受控因果分离（如固定策略oracle上限/状态消融），上述只能作为待验证假设，不能当作已证实主因。

### 18. 正式闭环全部奖励是否通过逐任务独立重算与线性恒等式？
- 是。`K7D_REWARD_CORRECTNESS_AUDIT.md`/`k7d_reward_correctness_audit.csv` 审计16个正式Val Run（8方法×2任务集）：新执行Run逐任务在线奖励对独立公式最大绝对差 4.441e-16（≤1e-5），在线−日志离线字段最大差 4.441e-16；全部Run线性恒等式 `AvgReward=0.3*SR+0.7*(1-E2E/80000)` 最大误差 2.220e-16；全部通过=True。复用旧日志的Min-Latency/Weighted05为离线公式重算（旧日志无在线奖励字段），完整性/等价性已审计。
- Dev-300 30个候选Run审计全部通过=True；K7-D五算法训练日志/缓冲区审计见上表与 `K7D_REWARD_CORRECTNESS_AUDIT.md`。

## 三、交付文件索引

- 历史审计/修复/测试：`K7D_HISTORICAL_TRAINING_AUDIT.md`、`K7D_NO_FEASIBLE_MEC_STATISTICS.csv`、`K7D_REWARD_BUFFER_FIX_REPORT.md`、`K7D_UNIT_TEST_REPORT.md`。
- 规范/配置/计划/固定策略审计：`K7D_REWARD_SPEC.md`、`K7D_EFFECTIVE_CONFIG_MATRIX.md`、`K7D_EXPERIMENT_PLAN.md`、`K7D_FIXED_POLICY_CODE_AUDIT.md`、`K7D_MAX_QUALITY_CORRECTION.md`、`K7D_BASELINE_SMOKE_TEST_REPORT.md`。
- 选择/结果/对比：`K7D_DEV300_CHECKPOINT_SELECTION.md`、`K7D_DEV300_CHECKPOINT_METRICS.csv`、`K7D_SELECTED_CHECKPOINT_MANIFEST.json`、`K7D_FIVE_ALGORITHMS_TRAINING_REPORT.md`、`K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`、`K7D_VAL_SEEN_RESULTS.md`、`K7D_VAL_UNSEEN_RESULTS.md`、`K7D_FIXED_STRATEGIES_COMPARISON.md`、`K7D_MAX_QUALITY_OLD_VS_NEW.md`、`K6B_K6D_K7A_K7D_ABLATION_REPORT.md`、`K7D_FIXED_REUSE_AUDIT.md`、`K7D_SEEN_VS_UNSEEN_GENERALIZATION.md`、`K6B_K6D_K7D_VAL_COMPARISON.md`、`K7D_REWARD_CORRECTNESS_AUDIT.md`、`K7D_GPU_RESOURCE_REPORT.md`、`K7D_FINAL_COMPLETION_MANIFEST.json`。
- 图与CSV保存在 `k7d/plots/`、`k7d/reports/`；完整逐任务journal在服务器 `/data/citynav_mec/runs/p9_k/k7d_eval/`（repo含compact per-task CSV）。

