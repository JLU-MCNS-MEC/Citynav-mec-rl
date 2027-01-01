# K12-Joint-DDPG-Hyperparam 最终实验报告

- 生成时间：2027-01-01 18:39:33（北京时间）
- 运行状态：H1/H2/H3 均已完成6000 Episode训练；H0原始结果只读复用；Stage2统一分析/9图/报告已完成；进度：新增训练18000/18000 Episode；当前阶段：最终报告生成；ETA：Stage2推送/最终验收后结束。
- 范围声明：仅训练、训练行为诊断、收敛分析、2×2交互作用与结果对比；**未进行Dev-300 C1筛选与Val-Seen闭环测试**；未重新训练H0；未修改其他实验。

## 结论摘要（先结论后展开）

- **问题1**：Batch Size 64→128 对训练奖励稳定性的影响需分学习率看：在LR=5e-5下，H1−H0: 末500奖励 -0.000490, M200末1000 std +0.000315, best500−last500 -0.004581；在LR=1e-4下，H3−H2: 末500奖励 -0.006921, M200末1000 std +0.002603。H1 M200 std=0.005874, H0=0.005559；H3=0.006197, H2=0.003594。结论：两种学习率下增加Batch Size均未降低M200末1000波动；b_low_improve=False, b_high_improve=False，详见交互分析与稳定性表。
- **问题2**：否/需分指标看：固定LR5e-5时 Batch64→128 的末500奖励变化 ΔB_low=-0.000490；固定LR1e-4时 ΔB_high=-0.006921；两者同号=True。SR变化 ΔB_low=+0.0000pp vs ΔB_high=-3.2000pp；时延变化 -0.3008 ms vs +0.4859 ms；SLE_train变化 +0.000351 vs -0.027400。两学习率下Batch Size效应方向和幅度并不完全一致，存在交互作用（Interaction项见第13章及 interaction_analysis.json）。
- **问题3**：学习率提高到1e-4的加速效果是混合/有限的。收敛阈值对比：H2 vs H0：@0.70: first h2=2297/h0=2519; stable h2=2297/h0=2534；@0.75: first h2=3219/h0=3196; stable h2=3322/h0=3471；@0.78: first h2=4080/h0=3955; stable h2=4082/h0=4454；@0.79: first h2=4137/h0=4609; stable h2=4579/h0=4609；@0.80: first h2=4680/h0=4684; stable h2=未达/h0=未达；H3 vs H1：@0.70: first h3=2387/h1=2613; stable h3=3029/h1=2865；@0.75: first h3=3727/h1=3480; stable h3=3745/h1=3480；@0.78: first h3=5220/h1=4523; stable h3=5289/h1=4531；@0.79: first h3=5473/h1=4605; stable h3=未达/h1=4605；@0.80: first h3=未达/h1=4689; stable h3=未达/h1=未达。在两者都达到的首次阈值比较中，1e-4更快次数=4/9。另看末500奖励：H2−H0=+0.001476, H3−H1=-0.004955；归一化AUC变化 ΔLR_64=+0.000563, ΔLR_128=-0.006018。
- **问题4**：高学习率组数值发散/硬坍塌标记：无；后期持续退化标记：无。h2 last500: mean_q=0.943679, td_abs=0.003406, actor_grad=0.002434, critic_grad=0.007977, loss_q=0.000019, M200_std=0.003594, maxDD=0.024443, flags(div/collapse/late)=False/False/False；h3 last500: mean_q=0.954633, td_abs=0.003376, actor_grad=0.004370, critic_grad=0.006834, loss_q=0.000017, M200_std=0.006197, maxDD=0.024863, flags(div/collapse/late)=False/False/False。对比低学习率：H0 mean_q=0.942781, loss_q=0.000017, actor_grad=0.003089, critic_grad=0.007551；H1 对应值 0.952888/0.000019/0.003679/0.006824。Q值/梯度是否异常及后期退化以这些真实指标和第10–11章为准。
- **问题5**：H3（Batch128+LR1e-4）末500 Reward=0.785090，对比 H2=0.792012、H1=0.790045、H0=0.790536；H3 M200末1000 std=0.006197，对比 H1=0.005874、H2=0.003594；H3 best500−last500=0.003696。结合Q3收敛速度与Q1稳定性，H3 未同时体现两方面优势，需按指标权衡；交互作用显示两者并非简单相加。
- **问题6**：末500轮平均奖励最高：**H2 B64-LR1e-4**（0.792012）。四组末500：H0=0.790536, H1=0.790045, H2=0.792012, H3=0.785090；末1000：H0=0.794742, H1=0.790686, H2=0.789888, H3=0.783850。
- **问题7**：SR最高：**H2 B64-LR1e-4**（末500 SR=54.8000%）；成功单步时延最低：**H1 B128-LR5e-5**（70.4941 ms）。四组SR/时延：H0 51.8000%/70.7948ms；H1 51.8000%/70.4941ms；H2 54.8000%/71.7310ms；H3 51.6000%/72.2170ms。
- **问题8**：SLE_train最高：**H2 B64-LR1e-4**（末500 SLE_train=0.459556）。四组：H0=0.435489, H1=0.435839, H2=0.459556, H3=0.432156。
- **问题9**：稳定达到奖励阈值（M200连续200窗口保持阈值以上；比较稳定起始Episode）：0.75: 最快=H2 B64-LR1e-4（稳定起始Ep=3322；四组={'H0': 3471, 'H1': 3480, 'H2': 3322, 'H3': 3745}）；0.78: 最快=H2 B64-LR1e-4（稳定起始Ep=4082；四组={'H0': 4454, 'H1': 4531, 'H2': 4082, 'H3': 5289}）；0.79: 最快=H2 B64-LR1e-4（稳定起始Ep=4579；四组={'H0': 4609, 'H1': 4605, 'H2': 4579, 'H3': '未达'}）。首次达到信息见 convergence_efficiency_all_groups.csv。
- **问题10**：最能够稳定完成MEC与通信资源联合优化需同时看奖励/SR/时延/SLE/稳定性/资源合理性与饱和度，不能仅看单一指标。末500核心：H0 Reward=0.790536, SR=51.80%, L=70.79ms, SLE=0.4355, JointSat95=0.8348; H1 0.790045/51.80%/70.49ms/0.4358/0.8163; H2 0.792012/54.80%/71.73ms/0.4596/0.9060; H3 0.785090/51.60%/72.22ms/0.4322/0.8061。按SLE_train最高且奖励/时延均衡，**H2 B64-LR1e-4**在本四组中最接近稳定联合优化；但若重视SR或资源饱和度则需结合上表权衡（例如SR最高为H2 B64-LR1e-4，时延最低为H1 B128-LR5e-5）。
- **问题11**：存在/不存在过度牺牲SR来降低时延的判定（以SR比四组最高值低≥1.5pp且单步时延低于H0至少2ms为保守判据）：未检测到明显过度牺牲SR来降低时延的配置。各SR/时延：H0 51.8000%/70.7948ms；H1 51.8000%/70.4941ms；H2 54.8000%/71.7310ms；H3 51.6000%/72.2170ms。
- **问题12**：按10项指标的主效应绝对幅度相对|H0|归一化后逐项比较：Batch Size主效应更大指标数=7，学习率主效应更大指标数=3（见 interaction_analysis.json 与下表）。因此按该相对指标口径，Batch Size 对本次实验结果的影响更大；效应因指标与另一因素水平而异，单种子仅作描述性比较，不作统计显著因果结论。
- **问题13**：原始H0配置是否仍值得保留：H0末500 Reward=0.790536、SR=51.80%、时延=70.79ms、SLE=0.4355。H1/H2/H3中存在在奖励或SLE上优于H0的配置，但H0仍是必要的历史基线/对照，且单种子下应保留原始配置作为基准；H0原始配置（Batch64/LR5e-5）仍值得保留作为正式基线与C1/Val-Seen参考，不建议仅凭单种子训练结果直接替换。
- **问题14**：建议进入后续C1/Val-Seen的候选：H1 B128-LR5e-5（成功单步时延最低, SLE_train高于H0）；H2 B64-LR1e-4（末500奖励最高, SLE_train最高, SR最高, 末500奖励高于H0, SLE_train高于H0）。本次严禁且未执行C1/Val-Seen，是否真正闭环更优仍需后续验证。
- **问题15**：后续改进型DDPG建议建立在 **H2 B64-LR1e-4** 超参数基础上（以末500 SLE_train最高/奖励协调为依据；同时保留H0作为原始基线对照）。理由：H2 B64-LR1e-4末500 Reward=0.792012, SR=54.80%, L=71.73ms, SLE=0.4596, M200 std=0.003594。若后续更重视SR/时延单目标或资源饱和，则应按第16章建议设置相应起点并做多seed验证。

### 一句话结果

四组末500轮 Reward：H0 0.790536、H1 0.790045、H2 0.792012、H3 0.785090；SR：51.80%/51.80%/54.80%/51.60%；成功单步时延：70.79/70.49/71.73/72.22 ms；SLE_train：0.4355/0.4358/0.4596/0.4322。2×2交互分析表明Batch Size与学习率效应随指标而异，需按多维指标与后续闭环验证决策。

---

## 1. 实验目的

- 以 K12-Joint-C 原始 DDPG-2x256 为 H0，仅改变 Batch Size（64/128）与固定学习率（5e-5/1e-4）形成完整2×2对照：H1(B128,LR5e-5)、H2(B64,LR1e-4)、H3(B128,LR1e-4)，三组均从0全新训练6000 Episode，分析奖励提升速度、收敛、稳定性、SR、成功单步时延、SLE_train、MEC/功率/带宽行为、Q值/梯度稳定性、退化/坍塌、样本效率与交互作用。
- 除指定Batch Size/LR外所有网络结构、状态/动作/奖励/环境/Replay/warmup/update_every/tau/探索/裁剪/任务映射/种子保持一致；不进行C1/Val-Seen。

## 2. H0-H3完整配置矩阵

| 组 | 实验名 | Batch Size | Actor/Critic固定LR | Hidden | Seed | Episodes | 来源 |
|---|---|---:|---:|---|---:|---:|---|
| H0 | K12-Joint-C-DDPG-2x256 | 64 | 5e-05 | [256, 256] | 42 | 6000 | K12-Joint-C原训练复用(只读) |
| H1 | K12-Joint-DDPG-H1-B128 | 128 | 5e-05 | [256, 256] | 42 | 6000 | 本实验从0新训练 |
| H2 | K12-Joint-DDPG-H2-LR1e4 | 64 | 0.0001 | [256, 256] | 42 | 6000 | 本实验从0新训练 |
| H3 | K12-Joint-DDPG-H3-B128-LR1e4 | 128 | 0.0001 | [256, 256] | 42 | 6000 | 本实验从0新训练 |

- 全部配置：warmup=2000, update_every=4, replay_cap=50000, gamma=1.0, tau=0.005, epsilon 1.0→0.05 over4000, grad_clip=1.0, Adam fixed LR, hidden 256-256, state159, 12维Actor输出(10 MEC logits + raw_u_p + raw_u_b), K10-A奖励(0.1/0.9/d_ref400ms/gamma1), P∈[0.05,0.20]W, B∈[2,10]MHz，10 MEC节点。

## 3. 单变量控制及参数一致性审计

- `audit/config_diff.json/csv`：所有存储的训练/环境/奖励/任务映射字段一致性=True；仅允许差异出现：H1仅batch_size(64→128)；H2仅fixed_lr/actor_lr/critic_lr(5e-5→1e-4)；H3同时batch_size与LR；任务名/路径/variant等管理字段允许不同。
- `audit/network_audit.md`：Actor参数量=109836，Critic=110081，与H0 checkpoint严格结构一致；核心共享模块 j_action/j_env/j_nets/j_buffers 与K12-Joint-C字节一致；j_train仅允许的variant/身份保护/只读诊断改动，`update_ddpg`核心数学在return前字节一致。
- `audit/episode_mapping_audit.json`：训练任务1000×6轮=6000映射一致；H0历史task_id序列与mapping全部6000一致=True；tasks/mapping SHA与H0一致=True/True。
- `audit/initialization_audit.json`：H1/H2/H3 CPU seed42初始化指纹一致=True；实际运行 initial_state SHA：{'h1': '091a6551542c44e3fc306b188602d33c66ecb2e6d5ae066bec71102b5f7e1d2d', 'h2': '091a6551542c44e3fc306b188602d33c66ecb2e6d5ae066bec71102b5f7e1d2d', 'h3': '091a6551542c44e3fc306b188602d33c66ecb2e6d5ae066bec71102b5f7e1d2d'}；H1/H2/H3实际初始权重哈希一致=True；Target网络初始与Actor/Critic一致；所有组fresh启动无预训练权重加载。
- H0初始权重历史未记录（无法直接核验，明确标注不虚构；未因此重训H0）；H0历史末500重算与参考校验=True（Reward=0.790536, SR=51.80%, Latency=70.79ms, SLE=0.4355）。
- `audit/optimizer_audit.json`：源码检查无scheduler且set_lr_by_role对DDPG使用task_cfg.fixed_lr；CPU初始optimizer lr、运行时history实际lr_actor/lr_critic/actual_batch_size核验通过=True；各H1/H2/H3历史实际lr分别5e-5/5e-5、1e-4/1e-4、1e-4/1e-4，实际batch分别128/64/128。
- `audit/smoke_test.json`：合成单步更新/检查点保存加载/CLI variant支持全部通过=True；检查点包含policy/optimizers/counters/replay/rng_state等完整恢复状态。

## 4. 完整6000 Episode训练结果

| 组 | 末500 Reward | 末500 SR% | 末500成功单步L(ms) | 末500 SLE_train | 末1000 Reward | Best500 Reward | Best500起始 | Best500−last500 | M200 std(末1000) | M200 slope(末1000) | MaxDD | AUC raw | AUC norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 B64-LR5e-5 | 0.790536 | 51.8000 | 70.7948 | 0.435489 | 0.794742 | 0.800860 | 4979 | 0.010325 | 0.005559 | -0.00000189 | 0.023760 | 4309.36 | 0.718227 |
| H1 B128-LR5e-5 | 0.790045 | 51.8000 | 70.4941 | 0.435839 | 0.790686 | 0.795789 | 5236 | 0.005744 | 0.005874 | 0.00000179 | 0.024559 | 4284.63 | 0.714105 |
| H2 B64-LR1e-4 | 0.792012 | 54.8000 | 71.7310 | 0.459556 | 0.789888 | 0.797263 | 4485 | 0.005251 | 0.003594 | 0.00000946 | 0.024443 | 4312.74 | 0.718790 |
| H3 B128-LR1e-4 | 0.785090 | 51.6000 | 72.2170 | 0.432156 | 0.783850 | 0.788786 | 5246 | 0.003696 | 0.006197 | 0.00001235 | 0.024863 | 4248.52 | 0.708087 |

- 12个连续窗口(1-500 … 5501-6000)完整表见 `training/window_metrics_all_groups.csv` 与 `reports/UNIFIED_TRAINING_ANALYSIS.md`；每500轮图见 Figure 7；原始Episode Reward算术平均用于末500，不用平滑曲线最后一点。

## 5. 每500轮分阶段结果

（完整12窗口×4组表见 `training/window_metrics_all_groups.csv`；摘要展示窗口末500与部分窗口）

| 组 | 1-500 Reward/SR% | 2001-2500 Reward/SR% | 4001-4500 Reward/SR% | 5001-5500 Reward/SR% | 5501-6000 Reward/SR% |
|---|---|---|---|---|---|
| H0 B64-LR5e-5 | 0.591763/46.20 | 0.686484/50.60 | 0.781345/49.20 | 0.798947/53.60 | 0.790536/51.80 |
| H1 B128-LR5e-5 | 0.587642/48.00 | 0.689595/53.20 | 0.773762/47.80 | 0.791327/56.40 | 0.790045/51.80 |
| H2 B64-LR1e-4 | 0.587888/47.60 | 0.703595/53.60 | 0.785520/52.40 | 0.787764/53.20 | 0.792012/54.80 |
| H3 B128-LR1e-4 | 0.586369/47.60 | 0.692775/53.80 | 0.761218/50.20 | 0.782609/53.20 | 0.785090/51.60 |

## 6. 训练奖励收敛分析

- M100/M150/M200 滚动奖励曲线（无额外平滑/拟合）见 Figure 1（0.5–0.9与zoom两版）、Figure 2、Figure 3；M100/M150/M200 数据 `training/rolling_m100/150/200_{group}.csv.gz`。
- 收敛阈值首次达到与连续200窗口稳定达到的Episode/环境交互步数/更新次数/耗时见下表与 `training/convergence_efficiency_all_groups.csv`。

| 组 | 阈值 | 首次Ep | 首次global_step | 首次updates | 首次elapsed(s) | 稳定200起始Ep | 稳定确认Ep | 稳定global_step | 稳定updates | 稳定elapsed(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 0.70 | 2519 | 172504 | 42627 | 7162.3 | 2534 | 2733 | 173968 | 42993 | 7222.7 |
| H0 | 0.75 | 3196 | 221880 | 54971 | 9143.2 | 3471 | 3670 | 242336 | 60085 | 9968.8 |
| H0 | 0.78 | 3955 | 277394 | 68849 | 11415.5 | 4454 | 4653 | 313029 | 77758 | 12945.9 |
| H0 | 0.79 | 4609 | 323157 | 80290 | 13477.3 | 4609 | 4808 | 323157 | 80290 | 13477.3 |
| H0 | 0.80 | 4684 | 328104 | 81527 | 13744.8 | 未达到 | 未达到 | — | — | — |
| H1 | 0.70 | 2613 | 178492 | 44124 | 9317.0 | 2865 | 3064 | 198674 | 49169 | 10376.4 |
| H1 | 0.75 | 3480 | 244224 | 60557 | 12804.2 | 3480 | 3679 | 244224 | 60557 | 12804.2 |
| H1 | 0.78 | 4523 | 319280 | 79321 | 16701.1 | 4531 | 4730 | 319708 | 79428 | 16723.3 |
| H1 | 0.79 | 4605 | 324515 | 80629 | 16964.1 | 4605 | 4804 | 324515 | 80629 | 16964.1 |
| H1 | 0.80 | 4689 | 330605 | 82152 | 17271.8 | 未达到 | 未达到 | — | — | — |
| H2 | 0.70 | 2297 | 155840 | 38461 | 7987.4 | 2297 | 2496 | 155840 | 38461 | 7987.4 |
| H2 | 0.75 | 3219 | 219575 | 54394 | 11406.6 | 3322 | 3521 | 227910 | 56478 | 11835.5 |
| H2 | 0.78 | 4080 | 279071 | 69268 | 14526.5 | 4082 | 4281 | 279220 | 69306 | 14534.2 |
| H2 | 0.79 | 4137 | 282703 | 70176 | 14714.2 | 4579 | 4778 | 315014 | 78254 | 16406.3 |
| H2 | 0.80 | 4680 | 322055 | 80014 | 16775.1 | 未达到 | 未达到 | — | — | — |
| H3 | 0.70 | 2387 | 162262 | 40066 | 8465.6 | 3029 | 3228 | 206568 | 51143 | 10734.6 |
| H3 | 0.75 | 3727 | 258919 | 64230 | 13415.9 | 3745 | 3944 | 260336 | 64585 | 13488.5 |
| H3 | 0.78 | 5220 | 364267 | 90567 | 18324.0 | 5289 | 5488 | 369240 | 91811 | 18574.9 |
| H3 | 0.79 | 5473 | 382759 | 95190 | 19279.3 | 未达到 | 未达到 | — | — | — |
| H3 | 0.80 | 未达到 | — | — | — | 未达到 | 未达到 | — | — | — |

## 7. SR及成功任务时延分析

| 组 | 末500 Reward | 末500 SR% | 成功数/500 | 成功单步L(ms) | 成功任务累计时延口径可用项 |
|---|---:|---:|---:|---:|---|
| H0 B64-LR5e-5 | 0.790536 | 51.8000 | 259/500 | 70.7948 | 训练history按成功任务L_i等权统计；成功任务累计时延历史未单独汇总，Val-Seen阶段未进行 |
| H1 B128-LR5e-5 | 0.790045 | 51.8000 | 259/500 | 70.4941 | 训练history按成功任务L_i等权统计；成功任务累计时延历史未单独汇总，Val-Seen阶段未进行 |
| H2 B64-LR1e-4 | 0.792012 | 54.8000 | 274/500 | 71.7310 | 训练history按成功任务L_i等权统计；成功任务累计时延历史未单独汇总，Val-Seen阶段未进行 |
| H3 B128-LR1e-4 | 0.785090 | 51.6000 | 258/500 | 72.2170 | 训练history按成功任务L_i等权统计；成功任务累计时延历史未单独汇总，Val-Seen阶段未进行 |

- SR按窗口内成功任务数/全部任务数；成功单步时延只统计成功任务并先算每任务内部均值再等权平均；窗口末500与12窗口表一致。SR/时延随配置的差异详见 Figure 2/3/6/7 与 `training/window_metrics_all_groups.csv`。

## 8. SLE_train对比

- SLE_train=SR×(1−0.9×L_success/400)，仅用于训练趋势分析，不与Val-Seen闭环SLE混用。末500：H0=0.435489, H1=0.435839, H2=0.459556, H3=0.432156；最高为 **H2 B64-LR1e-4**。12窗口SLE_train见 `training/window_metrics_all_groups.csv` 与 Figure 2/6/7。

## 9. 资源使用行为分析

| 组 | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | P10/P50/P90 W | B10/B50/B90 MHz | Mean Task Energy(J) | Mean TX Energy(J) | MEC max node share | MEC entropy norm |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| H0 B64-LR5e-5 | 0.182216 | 9.812432 | 0.8378 | 0.9519 | 0.8348 | 0.1670/0.1866/0.1973 | 9.8924/10.0000/10.0000 | 19542.84 | 0.7712 | 0.6645 | 0.3627 |
| H1 B128-LR5e-5 | 0.180161 | 9.812919 | 0.8192 | 0.9534 | 0.8163 | 0.1621/0.1860/0.1960 | 9.9139/10.0000/10.0000 | 19963.55 | 0.7733 | 0.6045 | 0.4221 |
| H2 B64-LR1e-4 | 0.196117 | 9.689593 | 0.9529 | 0.9089 | 0.9060 | 0.1979/0.1997/0.1997 | 9.4952/9.9383/9.9877 | 17937.98 | 0.7777 | 0.6698 | 0.3460 |
| H3 B128-LR1e-4 | 0.181185 | 9.711878 | 0.8260 | 0.9229 | 0.8061 | 0.1597/0.1889/0.1982 | 9.5973/9.9422/9.9974 | 18202.54 | 0.7953 | 0.6927 | 0.3366 |

- 逐500轮资源/能耗数据见 `training/resource_energy_all_groups.csv`，Figure 4（M100/M200平均功率/带宽/JointSat95）与 Figure 6/7。MEC 10节点/专家5类选择轨迹已保存在每Episode history与per_episode CSV（JSON列mec_selection_counts/expert_selection_counts）。约束/越界：非零越界/时延违反/能量负值计数见下表；H0历史缺失字段如实标注不可用。

| 组 | Derived Power OOB | Derived Bandwidth OOB | Deadline violation steps | Projection steps | Resource constraint steps | Energy negative steps | NaN/Inf numeric count |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 B64-LR5e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| H1 B128-LR5e-5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| H2 B64-LR1e-4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| H3 B128-LR1e-4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 10. Q值估计及梯度稳定性分析

| 组 | 末500 Actor loss | Critic loss | TD abs error | Mean Q | Mean Target Q | Actor grad norm | Critic grad norm | lr_actor | lr_critic | actual batch | NaN/Inf | 数值发散 | 硬坍塌 | 后期持续退化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| H0 B64-LR5e-5 | -0.943138 | 0.000017 | — | 0.942781 | 0.942807 | 0.003089 | 0.007551 | 0.00005000 | 0.00005000 | — | 0 | False | False | True |
| H1 B128-LR5e-5 | -0.953439 | 0.000019 | 0.003130 | 0.952888 | 0.952884 | 0.003679 | 0.006824 | 0.00005000 | 0.00005000 | 128.00 | 0 | False | False | False |
| H2 B64-LR1e-4 | -0.943927 | 0.000019 | 0.003406 | 0.943679 | 0.943695 | 0.002434 | 0.007977 | 0.00010000 | 0.00010000 | 64.00 | 0 | False | False | False |
| H3 B128-LR1e-4 | -0.955064 | 0.000017 | 0.003376 | 0.954633 | 0.954513 | 0.004370 | 0.006834 | 0.00010000 | 0.00010000 | 128.00 | 0 | False | False | False |

- H0原始history未保存TD error字段（表中—为不可用，不虚构）；H1/H2/H3使用只读诊断字段 td_error_abs_mean/signed_mean；Figure 5 展示Actor loss/Critic loss/TD error/Q值/Actor&Critic梯度范数（仅具备可比记录配置；TD误差图缺失H0并明确标注）。
- 相邻学习率梯度/波动比较：Q值均值/方差、梯度范数、loss与NaN/Inf见Figure 5及`training/diagnostics_*.json`；Q4详细见重点问题回答。

## 11. Batch Size独立影响

- 固定LR=5e-5：ΔB_low=H1−H0；固定LR=1e-4：ΔB_high=H3−H2。核心指标：末500 Reward -0.000490/-0.006921；SR(pp) +0.0000/-3.2000；单步时延(ms) -0.3008/+0.4859；SLE_train +0.000351/-0.027400。
- Batch Size平均主效应Effect_B：Reward -0.003706，SR -1.6000pp，Latency +0.0926ms，SLE -0.013525，M200std +0.001459，AUC_norm -0.007412。

## 12. 学习率独立影响

- 固定Batch64：ΔLR_64=H2−H0；固定Batch128：ΔLR_128=H3−H1。末500 Reward +0.001476/-0.004955；SR(pp) +3.0000/-0.2000；Latency(ms) +0.9362/+1.7229；SLE_train +0.024067/-0.003683。
- 学习率平均主效应Effect_LR：Reward -0.001739，SR +1.4000pp，Latency +1.3295ms，SLE +0.010192，M200std -0.000820，AUC_norm -0.002728。

## 13. Batch Size与学习率交互作用

| 指标 | ΔB_low | ΔB_high | ΔLR_64 | ΔLR_128 | Effect_B | Effect_LR | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| last500_reward | -0.000490 | -0.006921 | +0.001476 | -0.004955 | -0.003706 | -0.001739 | -0.006431 |
| last1000_reward | -0.004055 | -0.006038 | -0.004854 | -0.006837 | -0.005047 | -0.005845 | -0.001983 |
| sr_pct | +0.000000 | -3.200000 | +3.000000 | -0.200000 | -1.600000 | +1.400000 | -3.200000 |
| success_single_step_latency_ms | -0.300773 | +0.485949 | +0.936178 | +1.722899 | +0.092588 | +1.329539 | +0.786722 |
| sle_train | +0.000351 | -0.027400 | +0.024067 | -0.003683 | -0.013525 | +0.010192 | -0.027750 |
| m200_reward_std_last1000 | +0.000315 | +0.002603 | -0.001965 | +0.000324 | +0.001459 | -0.000820 | +0.002288 |
| normalized_auc | -0.004122 | -0.010702 | +0.000563 | -0.006018 | -0.007412 | -0.002728 | -0.006580 |
| mean_power_w | -0.002055 | -0.014932 | +0.013901 | +0.001024 | -0.008493 | +0.007463 | -0.012877 |
| mean_bandwidth_mhz | +0.000488 | +0.022285 | -0.122838 | -0.101041 | +0.011386 | -0.111940 | +0.021797 |
| joint_sat95 | -0.018457 | -0.099948 | +0.071234 | -0.010257 | -0.059203 | +0.030488 | -0.081490 |

- Interaction=H3−H2−H1+H0；正/负仅表示原始指标尺度上的非可加性方向；对越小越优指标（时延/M200std/功率/带宽/JointSat95）需结合方向解释。Figure 9展示末500 Reward/SR/时延/SLE_train的2×2交互。仅单训练种子(seed42)，为描述性交互效应，不作统计显著因果结论；重叠窗口不视作独立样本。

## 14. 样本效率及计算成本

| 组 | Batch | LR | 总训练耗时(s) | 每1000轮耗时(s) | 采样GPU显存均值/峰值(MiB) | 历史GPU峰值(MiB) | 末global_step | 末updates |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| H0 B64-LR5e-5 | 64 | 5e-05 | 18972.7 | 1-1000:2791.7; 1001-2000:2876.6; 2001-3000:2948.2; 3001-4000:2918.7; 4001-5000:3362.1; 5001-6000:4075.4 | —/— | — | — | — |
| H1 B128-LR5e-5 | 128 | 5e-05 | 22234.7 | 1-1000:3563.4; 1001-2000:3527.7; 2001-3000:3819.4; 3001-4000:3785.8; 4001-5000:3786.1; 5001-6000:3752.4 | 8150/8150 | — | — | — |
| H2 B64-LR1e-4 | 64 | 0.0001 | 21473.9 | 1-1000:3387.6; 1001-2000:3528.3; 2001-3000:3697.8; 3001-4000:3614.7; 4001-5000:3726.5; 5001-6000:3519.0 | 8150/8150 | — | — | — |
| H3 B128-LR1e-4 | 128 | 0.0001 | 21166.2 | 1-1000:3606.5; 1001-2000:3485.4; 2001-3000:3566.0; 3001-4000:3699.2; 4001-5000:3167.9; 5001-6000:3641.2 | 8133/8150 | 7478 | — | — |

- 样本效率：达到M200阈值所需环境交互步数/更新次数与耗时见第6章收敛表；实际训练耗时受同机其他GPU任务并发与显存竞争影响，四组训练并非在完全独占GPU条件下运行，因此总耗时/每1000轮耗时仅作实际记录与相对参考，不能作为严格等条件算力基准。Batch128每梯度更新采样更多样本但更新次数与其他组相近（因update_every与warmup相同）；H0历史GPU显存未记录，标注不可用；H1/H2历史GPU存储字段因诊断查询默认设备为0不准确，本报告采用独立nvidia-smi采样均值/峰值（从10:39开始）并明确标注；H3使用修正后的设备查询。

## 15. 最终实验结论

- 末500轮最高平均奖励：**H2 B64-LR1e-4**；最高SLE_train：**H2 B64-LR1e-4**；最高SR：**H2 B64-LR1e-4**；最低成功单步时延：**H1 B128-LR5e-5**。
- 单变量与交互结果表明：Batch Size与学习率影响因指标和另一因素水平而异，没有在所有指标上一致占优的配置；不存在数值NaN/Inf或硬坍塌（由稳定性和数值检查表确认）；各配置存在不同幅度的SR/时延/资源使用权衡。
- 按多维指标（末500奖励/SR/时延/SLE/稳定性/资源饱和度）综合，H2 B64-LR1e-4是本次训练中最值得进一步验证的配置；H0原始Batch64/LR5e-5仍应保留作为正式历史基线与对照。

## 16. 下一步建议

- 建议对问题14中列出的优先配置进入后续Dev-300 C1筛选与Val-Seen闭环验证（本次明确禁止且未执行），以闭环Reward/SR/时延/SLE与Six/Seven算法统一口径确认训练优势是否转化为部署优势。
- 多训练随机种子重复（仅seed42为单种子描述性结果），并控制GPU独占条件比较真实算力成本；对Batch Size与LR的交互做独立重复验证。
- 若后续基于DDPG做改进：优先考虑问题15推荐超参数作为起点，同时保留H0原始基线；任何奖励/网络/资源约束改动需另立实验，不改变本次四组结论。
- 对成功率与资源饱和度的权衡：若部署目标更重视SR或通信资源饱和率，应结合本文SR/时延/资源表选择不同起点，不应仅以训练奖励单一指标决策。

## 图表清单（Figure 1–9；PNG 300dpi + PDF + 源CSV + 绘图代码）

| 图 | 文件 | 源CSV |
|---|---|---|
| Figure 1 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig1_hyperparam_reward_05_09.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig1_hyperparam_reward_05_09.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig1_hyperparam_reward_curves_source.csv` |
| Figure 1 (zoom) | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig1_hyperparam_reward_zoom.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig1_hyperparam_reward_zoom.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig1_hyperparam_reward_curves_source.csv` |
| Figure 2 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig2_hyperparam_three_metrics.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig2_hyperparam_three_metrics.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig2_hyperparam_three_metrics_source.csv` |
| Figure 3 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig3_hyperparam_single_variable_m200_reward.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig3_hyperparam_single_variable_m200_reward.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig3_hyperparam_single_variable_m200_reward_source.csv` |
| Figure 4 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig4_hyperparam_resource_convergence.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig4_hyperparam_resource_convergence.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig4_hyperparam_resource_convergence_source.csv` |
| Figure 5 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig5_hyperparam_stability_gradient_diagnostics.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig5_hyperparam_stability_gradient_diagnostics.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig5_hyperparam_stability_gradient_diagnostics_source.csv` |
| Figure 6 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig6_hyperparam_last500_core_bars.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig6_hyperparam_last500_core_bars.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig6_hyperparam_last500_core_bars_source.csv` |
| Figure 7 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig7_hyperparam_per500_windows.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig7_hyperparam_per500_windows.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig7_hyperparam_per500_windows_source.csv` |
| Figure 8 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig8_hyperparam_convergence_efficiency.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig8_hyperparam_convergence_efficiency.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig8_hyperparam_convergence_efficiency_source.csv` |
| Figure 9 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig9_hyperparam_interaction_analysis.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/fig9_hyperparam_interaction_analysis.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/plots/source/fig9_hyperparam_interaction_analysis_source.csv` |

- 绘图代码：`scripts/h_plots.py`（副本 `plots/source/h_plots.py`）；配色：H0深蓝、H1绿色、H2红色、H3紫色；实线、无拟合/二次平滑，横坐标统一0–6000；M100/M150/M200均为完整向后滑动窗口。

## 重点问题逐项回答

### 问题1

Batch Size 64→128 对训练奖励稳定性的影响需分学习率看：在LR=5e-5下，H1−H0: 末500奖励 -0.000490, M200末1000 std +0.000315, best500−last500 -0.004581；在LR=1e-4下，H3−H2: 末500奖励 -0.006921, M200末1000 std +0.002603。H1 M200 std=0.005874, H0=0.005559；H3=0.006197, H2=0.003594。结论：两种学习率下增加Batch Size均未降低M200末1000波动；b_low_improve=False, b_high_improve=False，详见交互分析与稳定性表。

### 问题2

否/需分指标看：固定LR5e-5时 Batch64→128 的末500奖励变化 ΔB_low=-0.000490；固定LR1e-4时 ΔB_high=-0.006921；两者同号=True。SR变化 ΔB_low=+0.0000pp vs ΔB_high=-3.2000pp；时延变化 -0.3008 ms vs +0.4859 ms；SLE_train变化 +0.000351 vs -0.027400。两学习率下Batch Size效应方向和幅度并不完全一致，存在交互作用（Interaction项见第13章及 interaction_analysis.json）。

### 问题3

学习率提高到1e-4的加速效果是混合/有限的。收敛阈值对比：H2 vs H0：@0.70: first h2=2297/h0=2519; stable h2=2297/h0=2534；@0.75: first h2=3219/h0=3196; stable h2=3322/h0=3471；@0.78: first h2=4080/h0=3955; stable h2=4082/h0=4454；@0.79: first h2=4137/h0=4609; stable h2=4579/h0=4609；@0.80: first h2=4680/h0=4684; stable h2=未达/h0=未达；H3 vs H1：@0.70: first h3=2387/h1=2613; stable h3=3029/h1=2865；@0.75: first h3=3727/h1=3480; stable h3=3745/h1=3480；@0.78: first h3=5220/h1=4523; stable h3=5289/h1=4531；@0.79: first h3=5473/h1=4605; stable h3=未达/h1=4605；@0.80: first h3=未达/h1=4689; stable h3=未达/h1=未达。在两者都达到的首次阈值比较中，1e-4更快次数=4/9。另看末500奖励：H2−H0=+0.001476, H3−H1=-0.004955；归一化AUC变化 ΔLR_64=+0.000563, ΔLR_128=-0.006018。

### 问题4

高学习率组数值发散/硬坍塌标记：无；后期持续退化标记：无。h2 last500: mean_q=0.943679, td_abs=0.003406, actor_grad=0.002434, critic_grad=0.007977, loss_q=0.000019, M200_std=0.003594, maxDD=0.024443, flags(div/collapse/late)=False/False/False；h3 last500: mean_q=0.954633, td_abs=0.003376, actor_grad=0.004370, critic_grad=0.006834, loss_q=0.000017, M200_std=0.006197, maxDD=0.024863, flags(div/collapse/late)=False/False/False。对比低学习率：H0 mean_q=0.942781, loss_q=0.000017, actor_grad=0.003089, critic_grad=0.007551；H1 对应值 0.952888/0.000019/0.003679/0.006824。Q值/梯度是否异常及后期退化以这些真实指标和第10–11章为准。

### 问题5

H3（Batch128+LR1e-4）末500 Reward=0.785090，对比 H2=0.792012、H1=0.790045、H0=0.790536；H3 M200末1000 std=0.006197，对比 H1=0.005874、H2=0.003594；H3 best500−last500=0.003696。结合Q3收敛速度与Q1稳定性，H3 未同时体现两方面优势，需按指标权衡；交互作用显示两者并非简单相加。

### 问题6

末500轮平均奖励最高：**H2 B64-LR1e-4**（0.792012）。四组末500：H0=0.790536, H1=0.790045, H2=0.792012, H3=0.785090；末1000：H0=0.794742, H1=0.790686, H2=0.789888, H3=0.783850。

### 问题7

SR最高：**H2 B64-LR1e-4**（末500 SR=54.8000%）；成功单步时延最低：**H1 B128-LR5e-5**（70.4941 ms）。四组SR/时延：H0 51.8000%/70.7948ms；H1 51.8000%/70.4941ms；H2 54.8000%/71.7310ms；H3 51.6000%/72.2170ms。

### 问题8

SLE_train最高：**H2 B64-LR1e-4**（末500 SLE_train=0.459556）。四组：H0=0.435489, H1=0.435839, H2=0.459556, H3=0.432156。

### 问题9

稳定达到奖励阈值（M200连续200窗口保持阈值以上；比较稳定起始Episode）：0.75: 最快=H2 B64-LR1e-4（稳定起始Ep=3322；四组={'H0': 3471, 'H1': 3480, 'H2': 3322, 'H3': 3745}）；0.78: 最快=H2 B64-LR1e-4（稳定起始Ep=4082；四组={'H0': 4454, 'H1': 4531, 'H2': 4082, 'H3': 5289}）；0.79: 最快=H2 B64-LR1e-4（稳定起始Ep=4579；四组={'H0': 4609, 'H1': 4605, 'H2': 4579, 'H3': '未达'}）。首次达到信息见 convergence_efficiency_all_groups.csv。

### 问题10

最能够稳定完成MEC与通信资源联合优化需同时看奖励/SR/时延/SLE/稳定性/资源合理性与饱和度，不能仅看单一指标。末500核心：H0 Reward=0.790536, SR=51.80%, L=70.79ms, SLE=0.4355, JointSat95=0.8348; H1 0.790045/51.80%/70.49ms/0.4358/0.8163; H2 0.792012/54.80%/71.73ms/0.4596/0.9060; H3 0.785090/51.60%/72.22ms/0.4322/0.8061。按SLE_train最高且奖励/时延均衡，**H2 B64-LR1e-4**在本四组中最接近稳定联合优化；但若重视SR或资源饱和度则需结合上表权衡（例如SR最高为H2 B64-LR1e-4，时延最低为H1 B128-LR5e-5）。

### 问题11

存在/不存在过度牺牲SR来降低时延的判定（以SR比四组最高值低≥1.5pp且单步时延低于H0至少2ms为保守判据）：未检测到明显过度牺牲SR来降低时延的配置。各SR/时延：H0 51.8000%/70.7948ms；H1 51.8000%/70.4941ms；H2 54.8000%/71.7310ms；H3 51.6000%/72.2170ms。

### 问题12

按10项指标的主效应绝对幅度相对|H0|归一化后逐项比较：Batch Size主效应更大指标数=7，学习率主效应更大指标数=3（见 interaction_analysis.json 与下表）。因此按该相对指标口径，Batch Size 对本次实验结果的影响更大；效应因指标与另一因素水平而异，单种子仅作描述性比较，不作统计显著因果结论。

### 问题13

原始H0配置是否仍值得保留：H0末500 Reward=0.790536、SR=51.80%、时延=70.79ms、SLE=0.4355。H1/H2/H3中存在在奖励或SLE上优于H0的配置，但H0仍是必要的历史基线/对照，且单种子下应保留原始配置作为基准；H0原始配置（Batch64/LR5e-5）仍值得保留作为正式基线与C1/Val-Seen参考，不建议仅凭单种子训练结果直接替换。

### 问题14

建议进入后续C1/Val-Seen的候选：H1 B128-LR5e-5（成功单步时延最低, SLE_train高于H0）；H2 B64-LR1e-4（末500奖励最高, SLE_train最高, SR最高, 末500奖励高于H0, SLE_train高于H0）。本次严禁且未执行C1/Val-Seen，是否真正闭环更优仍需后续验证。

### 问题15

后续改进型DDPG建议建立在 **H2 B64-LR1e-4** 超参数基础上（以末500 SLE_train最高/奖励协调为依据；同时保留H0作为原始基线对照）。理由：H2 B64-LR1e-4末500 Reward=0.792012, SR=54.80%, L=71.73ms, SLE=0.4596, M200 std=0.003594。若后续更重视SR/时延单目标或资源饱和，则应按第16章建议设置相应起点并做多seed验证。

## 最终验收与服务器清理

- 21项最终验收清单、13项最终汇报、GitHub远端验证及服务器清理记录见 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`、`final_status/SERVICE_CLEANUP_RECORD.json`。
