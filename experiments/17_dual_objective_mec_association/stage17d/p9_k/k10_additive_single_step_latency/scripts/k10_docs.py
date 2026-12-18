#!/usr/bin/env python3
"""Generate K10 phase-1 documents (reward spec, unit test report, smoke report,
config matrix, historical audit, experiment plan, GPU allocation plan)."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; DATA = K10 / "data"; REP = K10 / "reports"; MAN = K10 / "manifests"
REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True); MAN.mkdir(exist_ok=True)
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def NOW(s): return s.replace("__NOW__", nowstr())

def main():
    smoke = {}
    try: smoke = json.loads((DATA / "k10_smoke_summary.json").read_text())
    except Exception: pass
    ut = {}
    try: ut = json.loads((DATA / "k10_unit_test_result.json").read_text())
    except Exception: pass
    (REP / "K10_REWARD_SPEC.md").write_text(NOW("""# K10 奖励函数规范

生成时间：__NOW__。

## 1. 统一数学定义

- `S_i∈{0,1}`：任务 i 是否导航成功。
- `T_i`：任务实际完成的有效 MEC 服务次数（`env.completed_inference_count`，与 `valid_service_count`/`completed_inference_count` 一致；无可用 MEC 的 None 终止不增加有效服务次数）。
- `d_i,t`：第 t 次有效 MEC 服务的端边协同服务时延（ms，沿用 K9 已核验口径：`d_coll_ms = d_uav_total_ms + d_up_ms + d_inf_ms + d_down_ms`）。
- `D_i=Σ_{t=1}^{T_i} d_i,t`（`env.cumulative_coll_latency_ms`，ms）；`L_i=D_i/T_i`（ms）；`D_ref=400 ms`。
- 历史 SR 窗口（六个 run 独立维护，最多最近 100 个已完成任务；先验均值 0.5、先验权重 20）：
  `H_raw = (sum(previous_success_flags) + 10) / (n + 20)`，`n=min(100, 已完成任务数)`，无历史时为 0.5。
  `H_i = clip(H_raw, 0.2, 1.0)` 仅在 K10-B 奖励分母中使用；当前 Episode 开始时确定，执行期间固定；任务终止结算后才把当前 S_i 加入窗口。
- 159 维状态中的历史 SR 特征严格沿用 K9-A 原口径：`reward.sr_base = H_raw`（未截断）；K10-B 分母单独使用截断后的 H_i，不改变状态空间。

## 2. K10-A：固定分母加性单步时延奖励

- 名称：`K10-A-Fixed-Additive-Single-Step-Latency`；`alpha=0.1, beta=0.9, lambda_hist=0, D_ref=400 ms, gamma=1.0`。
- `T_i>0`：`G_i = 0.1*S_i + 0.9*(1 - L_i/400) = 0.1*S_i + 0.9*(1 - D_i/(400*T_i))`。
  成功：`1 - 0.9*L_i/400`；失败：`0.9*(1 - L_i/400)`（失败但有有效服务也参与时延奖励，可为负/正，不裁剪）。
- `T_i=0`（任意零服务终止）：`S_i=0, L_i=null, G_i=0`，不除以零、不虚构服务、不获得 0.9 奖励。
- 无成功门控、无历史 SR 分母、无 SR 约束、无拉格朗日乘子、无额外失败惩罚/导航进展/路径奖励、无奖励裁剪或非线性变换。

## 3. K10-B：弱化历史 SR 分母加性单步时延奖励

- 名称：`K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency`；`alpha=0.1, beta=0.9, lambda_hist=0.5, D_ref=400 ms, gamma=1.0`。
- `H_eff = (1-lambda_hist) + lambda_hist*H_i = 0.5 + 0.5*H_i`；`B_i = 400*H_eff = 200*(1+H_i)`（H_i=0.2→240 ms, 0.3→260, 0.4→280, 0.5→300, 0.6→320, 0.8→360, 1.0→400 ms）。
- `T_i>0`：`G_i = 0.1*S_i + 0.9*(1 - L_i/B_i) = 0.1*S_i + 0.9*(1 - L_i/(200*(1+H_i)))`；成功 `1-0.9*L/B`，失败 `0.9*(1-L/B)`；允许自然负奖励，不 clip。
- 每任务执行期间 `B_i` 固定；不使用 400*H_i 直接分母、不动态学习 lambda_hist、不使用其他历史 SR 预测值、不设置最低 SR 约束、不加入额外历史 SR 奖励项；除奖励分母外配置与 K10-A 一致。
- `T_i=0`：同 K10-A，`G_i=0`，`L_i=null`。

## 4. 逐步奖励（γ=1，参考 K9-A/K9-C 逐步平均时延差分实现）

- 任务开始确定 `B_i`（K10-A=400，K10-B=200*(1+H_i)）；`C_t` 为截至当前累计有效服务时延，`N_t` 为截至当前有效服务次数；`c_0=0`；`N_t>0` 时 `c_t=C_t/(N_t*B_i)`。
- 每步：`r_latency,t = -0.9*(c_t - c_{t-1})`；非终止步 `r_t = r_latency,t`；具有至少一次有效服务的终止步 `r_t = r_latency,t + 0.9 + 0.1*S_i`。
- 若某步没有产生有效 MEC 服务：不更新 N_t，不增加服务时延，c_t 不变，本步时延差分 0；若是终止步，T=0 时终止奖励为 0（不发放 0.9）；T>0 时按终止规则结算。
- 恒等式（T>0）：`Σr_t = -0.9*c_T + 0.9 + 0.1*S_i = 0.1*S_i + 0.9*(1 - L_i/B_i)`。T=0：`Σr_t=0`。
- 不允许沿用 K9-A 失败退款机制、不允许失败时抵消已累计时延奖励、终止奖励仅一次、不允许用最终任务长度提前计算当前奖励、不允许用下一条更新的 H_i 重算上一条奖励、Replay Buffer 保存实际训练奖励（不重算）、不允许仅日志计算新奖励而训练用旧奖励。

## 5. 统一参考奖励（仅离线评价，不参与训练/不进 Replay）

对 T>0：`R_ref_A = 0.1*S + 0.9*(1 - L/400)`；`R_ref_9A = S*[0.3+0.7*(1-L/400)]`；`R_ref_9C = S*(1-L/400)`。对 T=0 失败任务三者均为 0。`R_ref_A` 对 T>0 的成功与失败任务同样计算（加性固定分母口径）。

## 6. 零有效服务任务规则

初始无可用 MEC、初始能量/覆盖不满足、或其他零有效服务终止：`S_i=0, L_i=null, G_i=0`；独立记录数量/比例/终止原因；纳入总体 SR 和总体平均奖励统计；不纳入有定义的平均单步时延统计（分子分母均不含）；两组实验完全相同规则；禁止把 L_i=0 代入正常公式（否则失败会得 0.9 错误高奖励）。

## 7. 日志口径

逐 Episode 原始日志记录基础/时延/奖励/训练信息与专家选择计数和比例（见 `train_p9k10.py`）：`actual_episode_reward`、`sum_step_rewards`、`formula_episode_reward`、`reward_consistency_error`、`success_reward_component`、`latency_reward_component`、`terminal_reward`、`history_sr_raw/clipped/effective`、`latency_denominator_ms`、`alpha/beta/lambda_hist`、`learning_rate/exploration_rate/critic_loss/actor_loss/entropy/temperature/replay_size/update_count/elapsed_time/gpu`、`expert_selection/expert_selection_ratio`、`communication_latency_ms/inference_latency_ms/uav_compute_latency_ms`、`zero_service_task/zero_service_reason` 等。
""" + "\n"))
    (REP / "K10_REWARD_UNIT_TEST_REPORT.md").write_text(NOW("""# K10 奖励函数单元测试报告

生成时间：__NOW__。

## 1. 执行命令与结果

- 命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I tests/test_k10_reward.py`
- 结果：`__UTPASS__`
- 记录：`data/k10_unit_test_result.json`。

## 2. 覆盖的测试项

1. K10-A 数学正确性：L=150 ms → 成功 0.6625、失败 0.5625；成功-失败差 0.1。
2. K10-B 数学正确性：H=0.5→B=300 ms、L=150 ms → 成功 0.55、失败 0.45。
3. K10-B 不同历史 SR：H=0.2/0.3/0.4/0.5/0.6/0.8/1.0（B=200*(1+H) 与奖励公式）；实际窗口 H_raw Beta 平滑与 clip 边界。
4. 成功与失败奖励差 = 0.1（相同 L、H）。
5. 相同平均单步时延、不同服务步数（10/50/100 步每步 150 ms）奖励完全相同。
6. 逐步奖励求和恒等式：随机 1000 条成功 + 1000 条失败轨迹 × K10-A/K10-B，包含高时延与随机非终止无服务步，误差 <1e-6。
7. 零服务任务 T=0：奖励=0（不允许 0.9），L=null，无除零/NaN/Inf，所有参考奖励=0，T=0 成功被拒绝。
8. 非零服务后无可用 MEC 终止：T/D/L 与终止奖励准确，终止补偿仅一次。
9. 历史 SR 无当前任务信息泄露（end_episode 后才更新，下一 Episode 生效）。
10. 历史 SR 在任务执行过程中固定；六个独立实例窗口互不共享。
11. Replay Buffer 保存实际训练奖励；DQN n-step 含真实终态转移；DDPG/SAC 实际奖励一致。
12. DQN/DDPG/SAC × 2 配置 × 8 终止场景（48 组合）全部通过。
13. Checkpoint 断点恢复见 `tests/test_k10_checkpoint_resume.py`（结果见 `data/k10_checkpoint_resume_result.json`）。
14. 极端情况：高时延负奖励（不裁剪）、一步终止成功/失败、能量耗尽、越界、碰撞、最大步数。

## 3. 单元/隔离/恢复测试结果

- 奖励与 Replay/n-step 测试：`__UTPASS__`
- checkpoint 隔离与恢复测试：`__RESPASS__`
""" + "\n").replace("__UTPASS__", "ALL_K10_REWARD_TESTS_PASSED（全部断言通过）" if ut.get("all_pass") else "未运行/失败").replace("__RESPASS__", "ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED" if ut.get("resume_pass") else "待运行/见 data/k10_checkpoint_resume_result.json"))
    rows = smoke.get("results", []) if smoke else []
    lines = ["# K10 真实环境 Smoke Test 报告", "", f"生成时间：{nowstr()}。", ""]
    if rows:
        lines += [f"- Smoke 标签：{smoke.get('created_at')}；episodes={smoke.get('episodes')}；gpu_map={smoke.get('gpu_map')}；结果 {smoke.get('n_pass')}/{smoke.get('n_runs')} 通过；all_pass={smoke.get('all_pass')}；输出根目录：`{smoke.get('root')}`（与正式训练输出根目录独立，不污染正式状态）。", "",
                  "| 配置 | 算法 | GPU | Episodes | 行数 | rc | 最大奖励恒等误差 | 最大步和误差 | Buffer一致 | 终止一次 | 公式/参考 | 历史SR | 零服务规则 | 字段 | 更新次数 | 最终Buffer审计 | 通过 | 耗时s |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---:|---:|"]
        for r in rows:
            lines.append(f"| {r.get('config')} | {r.get('algorithm','').upper()} | {r.get('gpu')} | {r.get('episodes')} | {r.get('n_rows')} | {r.get('rc')} | {r.get('max_identity_err')} | {r.get('max_step_err')} | {r.get('buffer_all')} | {r.get('terminal_all1')} | {r.get('formula_ok')}/{r.get('refs_ok')} | {r.get('history_ok')} | {r.get('zero_ok')} | {r.get('fields_ok')} | {r.get('n_updates')} | {r.get('final_buffer_audit_pass')} | {r.get('pass')} | {r.get('elapsed_sec')} |")
        lines += ["", "- 验证：所有必需日志字段存在；零服务任务处理、历史SR窗口/clip/effective/分母、R_ref_A/9A/9C 公式、expert_selection_ratio 归一、Replay 与最终审计、DONE/training_summary 全部检查。"]
    else:
        lines += ["- 尚未运行 smoke test。"]
    (REP / "K10_SMOKE_TEST_REPORT.md").write_text("\n".join(lines) + "\n")
    (REP / "K10_EFFECTIVE_CONFIG_MATRIX.md").write_text(NOW("""# K10 有效配置矩阵与历史对照审计

生成时间：__NOW__。

## 1. 历史代码/配置/奖励核查结果（只读）

- **K5**：`k5_fresh_training` / `scripts/train_p9k5.py`；SR-weighted delay reward（`reward_a=0.01, reward_b=0.99`，164维状态，`reward = a*S + b*(1 - D/(U*SR_est))`，以累积时延 D 为对象；历史 SR 分母为 `sr_est=clip(sr_base,0.2,1.0)`，`sr_base=(sum(hist)+10)/(n+20)`）。主要问题：累积时延目标 + 快速失败风险。
- **K6-B**：`k6_reward_weight_ablation/scripts/train_p9k6.py`，159维状态；沿用 `SRWeightedReward(0.01/0.99, U=80000)`，历史 SR 分母为 Beta 平滑 `sr_base=(sum(last100)+10)/(n+20)` 经 `clip(0.2,1.0)` 得 `sr_est`；奖励提升明显但目标为累积时延 D。
- **K7-A**：`k7_reward_mechanism_ablation/scripts/rewards_k7.py::FixedScaleReward`，`G=0.1*S+0.9*(1-D/80000)`，步级 `-0.9*d_t/80000`，终止 `+0.9+0.1*S`（失败也含 +0.9），固定累计时延分母 80000；无历史SR分母（但仍维护 `sr_base` 供159维状态）；相对稳定但提升幅度较小。
- **K7-D**：`G=0.1*S+0.9*(1-D/(80000*SR_est))`，`SR_est` 为历史SR估计，目标仍为累积时延；本阶段只作参考，不做动态/累积时延目标。
- **K9-A**：`k9_single_step_latency_optimization/scripts/k9_common.py::K9AReward` + `train_p9k9.py`；`R=S*(0.3+0.7*(1-L/400))`，`L=D/T`，`c=L/400`；步级 `r_latency,t=-0.7*(c_t-c_{t-1})`，成功终端 +1，失败终端补偿 +0.7*c_T（失败总回报 0）；159维状态中历史SR特征为 `reward.sr_base=H_raw=(sum+10)/(n+20)`（未截断）；K9-A 三算法末500 SR均>50%（DQN 56.0%、DDPG 53.2%、SAC 52.6%）。
- **K9-C**：同框架 `K9-C/scripts/k9_common.py::K9CReward`；`R=S*(1-L/400)`，移除0.3固定项、β=1，步级 `-(c_t-c_{t-1})`，成功+1，失败+c_T；成功门控导致失败奖励0，成功/失败奖励差距大；其实际奖励统计与绘图口径（M100 连续100局、任务等权成功单步）被 K10 沿用。K9-C 训练三算法末500 SR：DQN 55.6%、DDPG 57.8%、SAC 46.6%（SAC下降）。
- **K9-A/K9-C 共同已核验设置**：159维状态、冻结两预测器（J1A_M/J1BC_M）与五类 MEC 专家、10个MEC候选节点及异构部署、覆盖范围、单步 `d_max_ms=400.0 ms` 约束、UAV 能量 360000J、训练任务集 `train1000_tasks.json` 与顺序 `round_orders.json`、max_steps=200、K2Env 感知缓存与 extra_uav_ms/energy、DQN/DDPG/SAC 网络与更新器、seed=42。
- **核查结论**：K10 以 K9-A 框架为主要基础；状态空间 159 维与历史SR状态特征定义保持 `H_raw` 不变；K10-B 仅把奖励归一化分母改为 `B_i=400*(0.5+0.5*clip(H_raw,0.2,1.0))`；K10-A/B 均改回加性奖励（0.1/0.9）与无成功门控、无失败退款。

## 2. K10 与 K9-A/K9-C 配置对照

| 项目 | K9-A（基准） | K9-C | K10-A | K10-B | 说明 |
|---|---|---|---|---|---|
| 状态空间 | 159维 | 相同 | 相同 | 相同 | `reward.sr_base=H_raw` 未截断，历史SR特征不变 |
| 预测器/专家/节点/覆盖 | 冻结 | 相同 | 相同 | 相同 | 五专家、10节点、异构部署 |
| 单步时延约束 | d_max_ms=400ms | 相同 | 相同 | 相同 | 环境 `d_coll_ms` 每步≤400ms |
| UAV能量/最大步数 | 360000J / 200 | 相同 | 相同 | 相同 | 同 K9-A |
| 任务集与顺序/seed | train1000_tasks + round_orders / 42 | 相同 | 相同 | 相同 | SHA256 校验并记录 |
| 网络/LR/探索/Replay/batch/warmup/target_sync/τ/γ/n-step/SAC alpha | 同 K9-A | 相同 | 同 K9-A | 同 K9-A | 未做任何超参数搜索 |
| 奖励公式 | `S*(0.3+0.7*(1-L/400))` | `S*(1-L/400)` | `0.1*S+0.9*(1-L/400)` | `0.1*S+0.9*(1-L/B_i)`, `B_i=200*(1+H_i)` | 本阶段唯一改变为奖励 |
| alpha/beta/lambda_hist | 0.3/0.7/— | 0/1/— | 0.1/0.9/0 | 0.1/0.9/0.5 | 按任务指令 |
| 成功门控/失败退款 | 成功门控、失败退款0.7c_T | 成功门控、失败退款c_T | 无成功门控、无失败退款 | 同左 | 加性奖励 |
| 历史SR分母 | 无 | 无 | 无（B=400） | 有（弱化λ=0.5，clip 0.2–1.0） | 状态仍用 raw H_raw |
| 零服务 T=0 | 失败0 | 失败0 | 失败0（不代入L=0） | 失败0（不代入0） | 不除零、不虚构服务、不进单步均值 |
| 统一参考奖励 | 记录 R_ref_9A | 记录 R_ref_9C/9A | 记录 R_ref_A/9A/9C | 同左 | 仅评估，不参与训练/不进Replay |
| 训练算法 | DQN/DDPG/SAC | 相同 | 相同 | 相同 | 各5000局，从Episode0随机初始化 |

## 3. 六个 Run 实际配置

| Run | 配置 | 算法 | Episodes | Seed | 输出目录（服务器） |
|---|---|---|---:|---:|---|
| K10-A-DQN | K10-A | DQN | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn` |
| K10-B-DQN | K10-B | DQN | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_dqn` |
| K10-A-DDPG | K10-A | DDPG | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_ddpg` |
| K10-B-DDPG | K10-B | DDPG | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_ddpg` |
| K10-A-SAC | K10-A | SAC | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_sac` |
| K10-B-SAC | K10-B | SAC | 5000 | 42 | `/data/citynav_mec/runs/p9_k/k10/K10-B/D_sac` |

- 所有 Run 从 Episode 0 随机初始化，禁止加载 K9-A/K9-C/任何历史策略权重、Optimizer、Replay Buffer、探索率、历史SR窗口或学习率调度器；仅加载冻结预测器与 MEC 专家。
- K9-A 与 K9-C 配置差异：K9-C 移除0.3固定项（β=1，成功门控），K9-A 为0.3/0.7成功门控；两者状态/环境/任务顺序/网络超参数一致；K10 以 K9-A 为基准，奖励改为0.1/0.9加性，K10-B 新增弱化历史SR分母。
""" + "\n"))
    (REP / "K10_EXPERIMENT_PLAN.md").write_text(NOW("""# K10 实验计划：加性单步时延奖励改进（K10-A/K10-B）

生成时间：__NOW__。

## 1. 范围与目标

- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/`；不覆盖历史实验。
- 六个 Run：K10-A-Fixed-Additive-Single-Step-Latency / K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency × DQN/DDPG/SAC，各5000 Episode，从 Episode 0 随机初始化，seed=42，共 30,000 Episode。
- 研究问题：取消成功门控恢复加性奖励能否改善奖励收敛稳定性；0.1/0.9 权重能否强化时延优化；弱化历史SR分母（λ=0.5）能否提高奖励提升幅度/算法区分度；能否保持 SR（尤其≥50%）；是否出现牺牲SR换取更低单步时延/快速失败。仅开展 K10-A/K10-B，不追加 K10-C/其他权重/算法。

## 2. 阶段安排

1. Phase 1 准备：历史代码配置核查、奖励实现、单元测试（含 checkpoint 恢复）、六 Run 真实环境 smoke、Phase1 报告与配置推送。
2. Phase 2 正式训练：三卡双进程（GPU0 DQN pair、GPU1 DDPG pair、GPU2 SAC pair；动态 GPU 编号与实际可用资源校验）、每 Run 5000 Episode、每100局 last.pt、每500局 stage、每1000局 milestone+阶段统计；tmux 持久化调度/监控/watchdog/最终化守护；每30分钟自动汇报，>45分钟无汇报自动检查与修复。
3. Phase 3 分析交付：逐Episode日志与 M100 源数据、收敛/区分度/成功失败诊断/历史SR分析/快速失败/K9-A/K9-C/K10-A/K10-B 对比、8 张必需图（PNG 300dpi+PDF+CSV）、全部报告/数据/清单/GitHub 推送与远端验证。

## 3. 调度与安全

- 优先 GPU0: K10-A/B-DQN；GPU1: K10-A/B-DDPG；GPU2: K10-A/B-SAC；若实际 GPU 编号/可用显存不同，按 nvidia-smi 动态映射；每卡最多2进程、全局6；显存不足时自动排队/调整并行度，不改超参数。
- 严禁 kill 其他用户进程、抢占/重置其他用户 GPU、修改其他用户文件/环境/系统配置、提交凭据、force push、覆盖历史结果。

## 4. 预计时间

准备/测试/smoke 约 20–30 分钟；正式训练约 3–4 小时（按实测吞吐更新 ETA）；分析/绘图/报告/推送约 30–60 分钟；总计约 4–5 小时（启动后按实际速度更新）。
""" + "\n"))
    (REP / "K10_GPU_ALLOCATION_PLAN.md").write_text(NOW("""# K10 GPU 资源分配方案

生成时间：__NOW__。

- 目标分配：GPU0 运行 K10-A-DQN + K10-B-DQN；GPU1 运行 K10-A-DDPG + K10-B-DDPG；GPU2 运行 K10-A-SAC + K10-B-SAC（每卡同算法两奖励配置，共6进程，每卡2进程）。
- 实际 GPU 编号由 `k10_queue.py` 启动时按 nvidia-smi 可用显存动态选择（优先 pair 可用显存 ≥ 29000 MiB 的 GPU，按编号顺序映射 DQN/DDPG/SAC 对；不足时 fallback/排队并报告，不改超参数）；首次汇报记录实际 GPU 编号与进程。
- 启动前检查 nvidia-smi 进程归属、显存余量、GPU 利用率、CPU/内存、磁盘；检查单进程预计显存（约14 GB）与双进程测试。
- 每卡双进程需约 27.5 GiB 显存；若某卡无法安全容纳双进程，则自动调整调度顺序/利用其他可用 GPU/排队接续，绝不终止/改动其他用户进程或 GPU 配置。
""" + "\n"))
    if not (REP / "K10_RECOVERY_LOG.md").exists():
        (REP / "K10_RECOVERY_LOG.md").write_text("# K10 异常与恢复日志\n\n")
    print("K10_DOCS_WRITTEN", nowstr(), flush=True)

if __name__ == "__main__":
    main()
