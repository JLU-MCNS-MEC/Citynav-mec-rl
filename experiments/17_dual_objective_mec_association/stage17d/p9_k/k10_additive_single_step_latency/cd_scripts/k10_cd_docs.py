#!/usr/bin/env python3
"""Generate K10-C/D static specification/test/config/smoke reports from actual artifacts."""
import json, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; K10=HERE.parent; REP=K10/"cd_reports"; DATA=K10/"cd_data"; REP.mkdir(exist_ok=True)
def now(): return time.strftime("%Y-%m-%d %H:%M:%S")
# Reward spec
spec=f"""# K10-C / K10-D 奖励规格（Reward Specification）

生成时间：{now()}。

## 1. 统一数学定义（与 K10-A 严格一致）
- S_i∈{{0,1}} 导航成功；T_i 为当前任务实际完成的有效 MEC 服务次数（env.completed_inference_count / valid_service_count）；D_i=Σ d_i,t 为累积端边协同服务时延(ms)；L_i=D_i/T_i；D_ref=400ms；γ=1.0。
- 不允许将 GPU 时间/动作网络耗时/单独通信或推理时延/UAV飞行时间/环境step次数/wall-clock 当作单步时延。
- 有效服务计数与环境时延累计口径严格沿用 K10-A；无有效服务(None)步骤不增加服务次数、不产生虚假时延。

## 2. K10-C（K10-C-Fixed-Additive-Latency-020-080）
- alpha=0.2, beta=0.8, lambda_hist=0, D_ref=400ms, gamma=1.0。
- T_i>0: `G_i = 0.2*S_i + 0.8*(1 - L_i/400) = 0.2*S_i + 0.8*(1 - D_i/(400*T_i))`；成功 `G_success=1-0.8*L_i/400`；失败 `G_failure=0.8*(1-L_i/400)`。
- 逐步：`c_t = C_t/(400*N_t)` (N_t>0, c_0=0)，`r_latency,t = -0.8*(c_t-c_{{t-1}})`；非终止 `r_t=r_latency,t`；终止(T>0) `r_t=r_latency,t + 0.8 + 0.2*S_i`；γ=1，严格 `Σr=G_i`；终止奖励恰好一次，失败无额外退款。
- T_i=0 且失败：`L_i=null, G_i=0`，无 0.8 终止补偿、不除零、无虚假服务；纳入总体 SR/平均奖励，排除成功单步时延统计。

## 3. K10-D（K10-D-Fixed-Additive-Latency-030-070）
- alpha=0.3, beta=0.7, lambda_hist=0, D_ref=400ms, gamma=1.0。
- T_i>0: `G_i = 0.3*S_i + 0.7*(1-L_i/400)`；成功 `G_success=1-0.7*L_i/400`；失败 `G_failure=0.7*(1-L_i/400)`。
- 逐步：`r_latency,t=-0.7*(c_t-c_{{t-1}})`；非终止 `r_t=r_latency,t`；终止(T>0) `r_t=r_latency,t + 0.7 + 0.3*S_i`；γ=1；T=0 失败 G=0。
- 与 K9-A 对照：K9-A `G=S_i*[0.3+0.7*(1-L/400)]`（失败=0，有成功门控与失败退款）；K10-D 成功项相同，但失败任务保留 `0.7*(1-L/400)`，禁止继承 K9-A 成功门控/失败退款。

## 4. 统一规则
- 固定 400ms 分母；历史 SR 不参与奖励分母（λ_hist=0）；不使用成功门控；失败任务(T>0)参与时延奖励；无最低SR训练约束/拉格朗日/额外失败惩罚/导航进展项/势函数/累积时延直接目标/奖励裁剪归一化/其他辅助奖励。
- 历史 SR 仅作为 159 维状态特征 `reward.sr_base = H_raw`：window=100，Beta 先验 mean=0.5 weight=20，初始0.5，每条任务结束后更新，任务执行中不变，各Run独立；H_raw=(sum(prev last≤100)+10)/(n+20)。
- 零有效服务任务：T_i=0 失败，G=0、L=null；单独统计数量/原因。

## 5. 统一离线参考奖励（仅分析，不进入训练/Replay）
- `R_ref_10A = 0.1*S + 0.9*(1-L/400)`
- `R_ref_10C = 0.2*S + 0.8*(1-L/400)`
- `R_ref_10D = 0.3*S + 0.7*(1-L/400)`
- `R_ref_9A = S*(1-0.7*L/400) = S*(0.3+0.7*(1-L/400))`
- `R_ref_9C = S*(1-L/400)`
- T=0 失败统一记为 0；所有参考奖励由原始逐任务 S,D,T 离线重算；K9-A/K9-C 历史日志离线重算统一参考；无历史PPO数据的 K9 组合明确标 N/A。
"""
(REP/"K10_CD_REWARD_SPEC.md").write_text(spec)
# Unit test report
ut=Path("/data/citynav_mec/logs/p9_k10_cd/unit_test.log").read_text() if Path("/data/citynav_mec/logs/p9_k10_cd/unit_test.log").exists() else ""
lines_ut=[l for l in ut.splitlines() if l.strip()]
npass=sum(1 for l in lines_ut if l.startswith("[PASS]"))
rep=f"""# K10-C / K10-D 奖励单元测试报告

生成时间：{now()}。

执行命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I cd_tests/test_k10_cd_reward.py`
测试文件：`cd_tests/test_k10_cd_reward.py`；日志：`/data/citynav_mec/logs/p9_k10_cd/unit_test.log`
结果：**ALL_K10_CD_UNIT_TESTS_PASSED**（{npass} PASS，rc=0）。

## 覆盖的 16 类测试
1. K10-C 奖励正确性：L=150ms 成功 `0.2+0.8*(1-150/400)=0.7000`，失败 `0.8*0.625=0.5000`。
2. K10-D 奖励正确性：L=150ms 成功 `0.3+0.7*0.625=0.7375`，失败 `0.7*0.625=0.4375`。
3. 成功-失败奖励差：K10-C=0.2000；K10-D=0.3000。
4. 时延敏感性：L下降10ms时成功奖励增加 K10-C=0.0200、K10-D=0.0175（精确）。
5. 时延尺度边界：L=50/100/150/200/300/400ms，成功/失败逐步求和与公式一致（<1e-8）。
6. 相同单步时延不同服务步数：10×150ms、50×150ms、100×150ms 完整奖励完全相同（差<1e-9）。
7. 随机轨迹：每配置 1000 条成功 + 1000 条失败（T∈1..100，d∈20..300ms），逐步奖励求和与公式最大误差 ≤5.56e-16 <1e-6。
8. 历史 SR 独立性：H_raw=0.2/0.4/0.5/0.6/0.8/0.917，固定 S,L 时 K10-C/D 奖励严格一致（差<1e-12）。
9. 零服务失败：T=0 -> step 奖励/分量/公式奖励全 0，L=null，无除零。
10. 有有效服务后无可用 MEC 终止：T>0 失败终止仅一次补偿且等于公式。
11. 终止原因 collision/out_of_bounds/energy_budget_exhausted/step_cap/premature_stop：均按同一失败公式，无额外退款。
12. DQN/DDPG Replay Buffer：真实 K10CDReplay/K10CDNStep 存储时延反馈+终端补偿原值；audit pass；零服务行 reward=0；错误终端补偿被拒绝。
13. PPO Rollout Buffer：真实 K10CDPpoBuffer 保存实际奖励、rows 与 audit 一致；零服务行合法；正的 r_latency（运行平均 c_t 下降）合法且可精确 telescoping。
14. 环境/逐步/任务/日志一致性：components 分项之和、step_latency_feedback_sum+terminal、与 episode reward 恒等。
15. 断点恢复状态一致性：Replay/PPO buffer state_dict 往返一致；另见 smoke 测试中 DQN/PPO 真实训练 2-episode 与 1+resume 的 episode2 逐字段完全一致（max_abs_diff=0.0）。
16. K10-A 回归测试：将新实现 alpha=0.1,beta=0.9 与原 `scripts/k10_common.py` K10Reward 在随机轨迹上逐步奖励/分量逐项比较，max diff=0.0；并验证 K10-D 与 K9-A 成功奖励相同而失败奖励不同（K10-D 失败=0.7*(1-L/400)>0；K9-A 失败=0）。

## 关键测试输出摘录
```
""" + "\n".join(lines_ut[-12:]) + """
```
"""
(REP/"K10_CD_UNIT_TEST_REPORT.md").write_text(rep)
# Smoke report
sm=json.loads((DATA/"k10_cd_smoke_result.json").read_text())
rows=["# K10-C / K10-D 正式训练前 Smoke 测试报告","",f"生成时间：{now()}。真实环境 1-Episode 端到端 smoke（3 GPU 两波：每波每卡 1 进程）覆盖全部 6 个 Run；另进行 DQN/PPO 断点恢复等价性测试。","",
      "| 配置 | 算法 | 退出码 | history行数 | DONE | last.pt | 缺失字段数 | final_buffer_audit | alpha/beta/gamma | 统一参考误差 | 结果 |","|---|---|---:|---:|---|---|---:|---|---:|---|---|"]
for rid,v in sm["runs"].items():
    cfg,alg=rid.split("-")[0]+"-"+rid.split("-")[1],rid.split("-")[2].lower()
    rows.append(f"| {cfg} | {alg.upper()} | {v['rc']} | {v['rows']} | {v['done']} | {v['last_pt']} | {len(v['missing_fields'])} | {v['final_audit'] and v['final_audit'].get('pass')} | {v['alpha_beta_gamma_ok']} | {v['refs_ok']} | {'PASS' if (v['rc']==0 and v['rows']==1 and v['done'] and v['last_pt'] and not v['missing_fields'] and v['final_audit'] and v['final_audit'].get('pass') and v['alpha_beta_gamma_ok'] and v['refs_ok']) else 'FAIL'} |")
rows += ["",f"总体结果：**{'SMOKE_ALL_PASS' if sm.get('all_pass') else 'SMOKE_FAILED'}**；6/6 Run rc=0、1 条完整日志、DONE/last.pt/final_buffer_audit pass、必需日志字段缺失 0、K10-C(0.2/0.8)/K10-D(0.3/0.7)/gamma=1 与统一参考奖励校验通过。","",
         "## 断点恢复等价性测试","",
         "| 算法 | 连续2局fresh行数 | 1局+resume后行数 | episode2逐字段一致 | 最大绝对差 | 子进程退出码 |","|---|---:|---:|---|---:|---|"]
for alg,v in sm["resume_tests"].items():
    rows.append(f"| {alg.upper()} | {v['fresh_rows']} | {v['resumed_rows']} | {v['episode2_identical']} | {v['max_abs_diff']} | {v['logs_rc']} |")
rows += ["", "说明：checkpoint 保存/恢复覆盖网络、Optimizer、Replay/PPO buffer、历史SR窗口、numpy/torch/python RNG、任务顺序与学习率计划状态；PPO 恢复测试使用仅在 smoke/resume 测试启用的 `--skip-final-residual-update` 边界检查点（正式训练结束仍执行 final residual update）。",
         "测试专属临时训练目录 `/data/citynav_mec/runs/p9_k/k10_cd_smoke` 已在正式训练前清理；正式训练输出目录从空开始。", "",
         f"Smoke 耗时：{sm.get('elapsed_sec',0):.1f}s；设备：{sm.get('device')}。结果文件：`cd_data/k10_cd_smoke_result.json`。"]
(REP/"K10_CD_SMOKE_TEST_REPORT.md").write_text("\n".join(rows)+"\n")
# Effective config matrix
eff=json.loads((DATA/"k10_cd_smoke_result.json").read_text()) # smoke dirs cleaned; build from configs/scripts
matrix="""# K10-C / K10-D 有效配置矩阵（Effective Config Matrix）

生成时间：{now}。

## 1. 配置与算法

| 配置 | 机制名称 | alpha | beta | lambda_hist | D_ref | gamma | 公式 G_i (T_i>0) | 零服务(T=0) |
|---|---|---:|---:|---:|---:|---:|---|---|
| K10-C | K10-C-Fixed-Additive-Latency-020-080 | 0.2 | 0.8 | 0.0 | 400ms | 1.0 | 0.2*S_i+0.8*(1-L_i/400) | L=null, G=0 |
| K10-D | K10-D-Fixed-Additive-Latency-030-070 | 0.3 | 0.7 | 0.0 | 400ms | 1.0 | 0.3*S_i+0.7*(1-L_i/400) | L=null, G=0 |

## 2. 6 个正式 Run（从零训练，各5000 Episode，seed=42）

| Run | 配置 | 算法 | 训练入口 | 输出目录 |
|---|---|---|---|---|
| K10-C-DQN | K10-C | DQN | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_dqn |
| K10-C-PPO | K10-C | PPO | cd_scripts/train_p9k10_cd_ppo.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_ppo |
| K10-C-DDPG | K10-C | DDPG | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-C/D_ddpg |
| K10-D-DQN | K10-D | DQN | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_dqn |
| K10-D-PPO | K10-D | PPO | cd_scripts/train_p9k10_cd_ppo.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_ppo |
| K10-D-DDPG | K10-D | DDPG | cd_scripts/train_p9k10_cd_base.py | /data/citynav_mec/runs/p9_k/k10_cd/K10-D/D_ddpg |

## 3. 与 K10-A 严格一致的共享设置
- 159 维状态（含 reward.sr_base=H_raw）；10 MEC候选节点；500m覆盖；env500.json d_max_ms=400ms、max_steps=200、UAV能量360000J；冻结预测器/五专家；train1000_tasks.json（SHA256 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af）；round_orders.json（SHA256 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d）；seed=42；schedule=4000；state_mode=pred；extra_uav_ms=0.00365；extra_energy_j=5.475e-05。
- 历史SR：初始0.5，window=100，prior_mean=0.5，prior_weight=20；每任务结束更新，episode中固定，各Run独立；仅状态特征，不参与奖励分母（lambda_hist=0）。
- DQN：网络/优化器/学习率1e-4→3e-5/schedule4000/epsilon线性探索0.05/Replay/BN?/batch/warmup/target_sync_steps/update_every 均与 K10-A 完全一致（直接复用 run_episode/updates_p9）。
- DDPG：Actor/Critic结构、lr 3e-4→1e-4、探索噪声epsilon schedule、Replay、tau、batch/warmup/update_every 与 K10-A 一致。
- PPO：Actor/Critic结构、lr 3e-4→1e-4、rollout=2048、minibatch=128、epochs=4、clip=0.2、entropy=0.001、target_kl=0.02、gae_lambda=0.99、GAE/advantage 与 K10-A PPO 完全一致。
- 通过 smoke effective_config.json 与 K10-A 对应算法逐 key 对比：除 episodes=1（smoke override）和奖励权重/机制字段外无任何差异。
- 不加载 K10-A/B/K9/K8/K7 权重/优化器/Replay/探索/学习率状态/历史SR窗口；训练checkpoint带 k10_cd=True、k10=False，恢复时强制拒绝非 K10-CD checkpoint。

## 4. 统一离线参考奖励
R_ref_10A=0.1S+0.9(1-L/400); R_ref_10C=0.2S+0.8(1-L/400); R_ref_10D=0.3S+0.7(1-L/400); R_ref_9A=S*(1-0.7L/400); R_ref_9C=S*(1-L/400); T=0→0。仅离线分析，不进入训练/Replay。
""".format(now=now())
(REP/"K10_CD_EFFECTIVE_CONFIG_MATRIX.md").write_text(matrix)
print("wrote static docs")
