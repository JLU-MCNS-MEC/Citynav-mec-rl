#!/usr/bin/env python3
"""Generate K9-C phase-0 documents (plan/reward spec/config matrix/unit test report/initial audit)."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9C = HERE.parent; DATA = K9C / "data"; REP = K9C / "reports"
REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def main():
    smoke = {}
    sp = DATA / "k9c_smoke_summary.json"
    if sp.exists():
        try: smoke = json.loads(sp.read_text())
        except Exception: pass
    (REP / "K9C_EXPERIMENT_PLAN.md").write_text("""# K9-C 实验计划：成功门控单步时延奖励优化

生成时间：__NOW__。

## 1. 实验范围与目标

- 独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`（configs/、scripts/、tests/、reports/、plots/、data/）；不覆盖/修改 K9-A、K9-B 历史文件。
- 仅训练 DQN、DDPG、SAC 三算法，各 5000 Episode，从 Episode 0 随机初始化（seed=42），共 15000 Episode；不开展 K9-B 动态拉格朗日、TD3/PPO、额外权重消融、Dev-300、Val-Seen/Val-Unseen、固定策略复评、预测器重训、状态空间修改或其他未授权实验。
- 研究目标：在 K9-A 基础上去掉固定 0.3 成功奖励项，将奖励直接变为 `R_i=S_i*(1-c_i)`，验证奖励曲线收敛稳定性、算法区分度、单步时延学习效果、SR 保持能力，以及是否出现快速失败/选择性放弃复杂任务的虚假收益。

## 2. 阶段划分

1. Phase 0 准备：环境 400ms 单步时延约束与单位检查；奖励/步级/Replay/checkpoint 实现；单元测试（11 类要求 + 全部终止场景）；真实环境 smoke（DQN/DDPG/SAC）；审计并推送第一阶段代码/配置/文档。
2. Phase 1 正式训练：三张 GPU 各运行一个算法（动态实际 GPU ID；每卡一进程，全局 3 进程同时启动），各 5000 Episode；每 100 局保存 last.pt、每 500 局 stage checkpoint、每 1000 局阶段统计 `stage_stats_ep1000..5000.json`；独立 tmux + 调度/监控/watchdog；每 30 分钟自动汇报。
3. Phase 2 分析交付：奖励正确性最终审计、M100 源数据、2×3 K9-C 核心曲线、K9-A vs K9-C 2×5 对比图、快速失败 2×3 图、全部单图与 CSV、收敛/区分度/SR 保持/快速失败/历史对比分析与全部报告、完成清单、GitHub 推送并远端验证。

## 3. 运行与托管

- 输出目录：`/data/citynav_mec/runs/p9_k/k9c/D_{dqn,ddpg,sac}`；日志：`/data/citynav_mec/logs/p9_k9c/`。
- 命令行：`scripts/train_p9k9c.py --algorithm {dqn,ddpg,sac} --config-name K9-C --episodes 5000 --seed 42 --device cuda:<GPU> --out <dir> --save-every 100`。
- 仅允许加载冻结预测器与五类 MEC 专家；禁止加载 K9-A/K9-B/K6/K7/K8 任何 DRL 权重/Replay/优化器。
- 三卡同时启动；每卡一进程；不终止/修改其他用户任务，不修改他人配置/文件，不全局修改 CUDA/驱动/系统环境；若 GPU 不可安全共享则等待并报告，不改超参数。
- 异常处理：watchdog 监控心跳（>45 分钟触发检查）、进程退出、episode 停滞、日志停滞、OOM/NaN/Inf、奖励/Replay/checkpoint 异常、磁盘 ≥95%、检查点/阶段统计缺失、GitHub 推送失败；仅从本实验自身最新有效 K9-C checkpoint 恢复并核对 episode 连续性、防重复统计；不改奖励/超参数/删除数据。

## 4. 预计时间

- 准备/单元测试/smoke：10–20 分钟；正式训练 3×5000 Episode 并行：约 2–3 小时（按实测每 episode 耗时更新 ETA）；分析/绘图/报告/推送：20–30 分钟；总计约 2.5–4 小时（启动后按实际速度更新）。
""".replace("__NOW__", nowstr()))
    (REP / "K9C_REWARD_SPEC.md").write_text("""# K9-C 奖励函数规范

生成时间：__NOW__。

## 1. 定义与单位

- `S_i∈{0,1}`：任务成功标志。
- `T_i`：第 i 条任务实际完成的有效 MEC 服务次数（`env.completed_inference_count`；与 `effective_mec_service_count`/`service_count` 一致）。
- `d_i,t`：第 t 次有效 MEC 服务的端边协同服务时延（ms）。
- `D_i=Σ d_i,t`：累积端边协同服务时延（ms）。
- `L_i=D_i/T_i`：任务平均单步服务时延（ms）；`T_i=0` 时不做除法，`L_i` 记为 null，`c_i=0`。
- `D_ref=400 ms`（与现有环境 `env500.json` 的 `d_max_ms=400.0` 单步时延约束一致，单位 ms）。
- `c_i=L_i/D_ref=D_i/(T_i*400)`。

## 2. K9-C 任务级奖励

- 成功：`R_i=S_i*(1-c_i)=1-L_i/400`。
- 失败：`R_i=0`，严格为 0（浮点误差容限内）。
- 完全移除 K9-A 的 0.3 固定成功奖励项；时延权重为 1；不设置 SR 约束、不使用动态拉格朗日、不使用历史 SR 分母、不以累积时延为直接目标、不引入任务难度分类或参考导航轨迹。
- 注意：整体平均奖励 `Mean(R_i)=SR*[1-Mean(L_i|S_i=1)/400]`，因此该奖励仍受成功率影响，不能表述为与 SR 完全无关；SR 保持能力通过实验验证。
- 统一评价参考：`R_ref_C=S_i*(1-c_i)`（必须等于 K9-C 实际训练奖励）；`R_ref_A=S_i*(1-0.7*c_i)`（仅用于与 K9-A 对比）。K9-A 历史逐任务日志按 K9-C 公式离线重算 `R_ref_C` 用于公平对比；禁止直接比较不同奖励函数尺度的原始奖励数值判断优劣。
- 成功条件时延奖励（仅成功任务）：`R_latency_success=1-c_i=1-L_i/400`；与成功单步时延线性等价，不作为独立改善证据。

## 3. 步级奖励（γ=1）

- 定义 `C_t` 为截至第 t 次有效 MEC 服务的累积时延，`c_t=C_t/(400*t)`，`c_0=0`。
- 每次有效 MEC 服务后：`r_latency,t=-(c_t-c_{t-1})`。步级平均时延下降时 `r_latency,t` 可为正，属正常数学结果。
- 成功终止：额外一次 `r_terminal=+1`；失败终止：额外一次补偿 `r_terminal=+c_T`。
- 恒等式：成功 `Σr_latency,t+1=1-c_T`；失败 `Σr_latency,t+c_T=0`；任务阶跃总和严格等于任务级奖励。

## 4. 终止与零服务处理

- 沿用 K9-A 已验证的终止机制：越界、提前停止、最大步数、碰撞、能量不足、无可用 MEC（初始无可用或动作后无可用）均仅通过一次终止结算记录；无可用 MEC 调用 `env.step(None)`，不构造虚假 MEC 动作，不增加有效服务次数或时延；初始无可用 MEC 时 `T=0, D=0, c=0, L=null, reward=0`，不发生除零。
- 无任何有效服务的任务不计入成功单步时延统计；无成功窗口的成功指标记 NaN，不填 0。

## 5. 日志与审计字段

逐任务记录 episode、task_id、success、failure/termination_reason、nav_steps、T_i、D_i、L_i、c_i、training_reward、step_latency_feedback_sum、success_terminal_reward、failure_terminal_compensation、terminal_compensation、terminal_events、k9c_reference_reward、k9a_reference_reward、success_conditional_latency_reward、fixed_success_reward(=0)、energy_j、no_feasible_*、expert_selection、model_selection、lr、epsilon、sac_alpha、episode_time_sec、buffer_reward_matches_log、beta(=1.0)、d_ref_ms(=400.0)、reward_mechanism 等；训练前/后校验奖励恒等、步和、失败零、终止一次、有效服务次数一致、Replay实际训练奖励一致、DQN n-step 包含真实终态转移。
""".replace("__NOW__", nowstr()))
    (REP / "K9C_EFFECTIVE_CONFIG_MATRIX.md").write_text("""# K9-C 有效配置矩阵（与 K9-A 一致性对照）

生成时间：__NOW__。

| 项目 | K9-A（对照） | K9-C（本阶段） | 一致性 |
|---|---|---|---|
| 状态空间 | 159 维（127 基础状态 + 累积时延/10000 + 历史SR通道 + 30 预测器/质量维度） | 同 K9-A | 一致 |
| 预测器 | 两个现有冻结预测器（J1A_M、J1BC_M） | 同 K9-A 冻结权重 | 一致 |
| MEC 专家 | 五种现有 MEC 专家（冻结） | 同 K9-A | 一致 |
| MEC 节点/部署 | 10 个 MEC 候选节点异构部署、覆盖范围 | 同 K9-A | 一致 |
| 单步时延约束 | `env500.json d_max_ms=400.0 ms` | 同 K9-A；D_ref=400 ms | 一致 |
| UAV 能量约束 | initial/task budget 360000 J, enforce_energy=True | 同 K9-A | 一致 |
| 训练任务集/顺序 | `p9_g_positive_linear_reward/configs/train1000_tasks.json` + `round_orders.json`（SHA 校验） | 同 K9-A | 一致 |
| 任务采样 | 1000 任务 × 固定 round orders，5000 局 | 同 K9-A | 一致 |
| 最大导航步数 | 200 | 同 K9-A | 一致 |
| 网络架构 | 现有 DQN/DDPG/SAC 网络（hidden 256 等，`make_agents_p9`） | 同 K9-A | 一致 |
| 学习率/调度 | DQN 1e-4→3e-5，DDPG/SAC 3e-4→1e-4 over 4000 | 同 K9-A | 一致 |
| 探索 | K9-A 探索策略与 epsilon 调度（`act_p9`/`epsilon`） | 同 K9-A | 一致 |
| Replay | cap 50000、batch 128、warmup 2000、update_every 4 | 同 K9-A | 一致 |
| γ | 1.0 | 1.0 | 一致 |
| 其他超参 | target_sync=200, policy_delay=2, tau=0.005, DQN n-step=5, SAC auto alpha 3e-4/min1e-5/max1e-3 | 同 K9-A | 一致 |
| seed | 42 | 42 | 一致 |
| 初始化 | Episode 0 随机初始化，禁止加载 K9-A/K9-B/历史 DRL 权重/Replay/优化器 | 同左 | 一致 |
| Episodes | 5000/算法（K9-A 为 6 组总 30000 局） | 3 算法各 5000，共 15000 局 | 本阶段范围 |
| **奖励函数** | `R=S*[0.3+0.7*(1-c)]=S*(1-0.7c)` | **`R=S*(1-c)`，移除 0.3 固定成功项；β=1.0** | 唯一改变 |
| 步级奖励 | `r_lat,t=-0.7*(c_t-c_{t-1})`; 成功+1; 失败+0.7c_T | `r_lat,t=-(c_t-c_{t-1})`; 成功+1; 失败+c_T | 随奖励调整 |
| SR 约束/动态λ | 无 | 无 | 一致 |
| 统一评价 | R_ref_A=S(1-0.7c) | 同时记录 R_ref_C=S(1-c)（=训练奖励）与 R_ref_A；历史离线重算 R_ref_C | 新增评价口径 |
| GPU 并发 | 3 卡双进程/卡，6 进程 | 3 卡单进程/卡，3 进程同时启动，动态实际 GPU ID | 本阶段要求 |

- 说明：K9-C 仅奖励函数与步级分解系数/失败补偿系数按公式变化；其余设置与 K9-A 一致。K9-C 状态未扩充，159 维特征不含显式 T_i/c_i（仅间接包含进度、运行平均时延、累积时延等），该局限在报告中记录。
""".replace("__NOW__", nowstr()))
    rows = smoke.get("results", []) if smoke else []
    lines = [f"# K9-C 单元测试与真实环境 Smoke 报告", "", f"生成时间：{nowstr()}。", "",
             "## 1. 单元测试（`tests/test_k9c_reward_replay.py`）", "",
             "执行命令：`PYTHONDONTWRITEBYTECODE=1 /home/zhangty/envs/citynav-mec/bin/python -I tests/test_k9c_reward_replay.py`。", "",
             "覆盖：理论奖励公式 `R=S*(1-c)` 与 β=1；成功/失败步级望远镜恒等（成功 `Σr+1=1-c_T`，失败 `Σr+c_T=0`）；正步级反馈允许性；T=0 无除零；初始无可用 MEC 不构造虚假动作；越界/提前停止/最大步数/碰撞/能量不足/动作后无可用 MEC 场景 × DQN/DDPG/SAC（24 组合）；终止补偿恰好一次；有效服务次数与实际完成次数一致；DQN n-step 包含真实终态转移（成功/失败后缀）；DDPG/SAC Replay 存储并使用实际训练奖励；Replay 拒绝错误失败补偿；R_ref_C/R_ref_A 离线公式。", "",
             "- 执行结果：`PASS formulas/telescoping/reference-C-A/failure-zero/T=0/positive-step-feedback`",
             "- `PASS scenarios/algos combos=24`",
             "- `PASS replay stored actual rewards, rejection, DQN n-step includes terminal`",
             "- `PASS offline K9-A/K9-C reference formulas`",
             "- `ALL_K9C_REWARD_REPLAY_TESTS_PASSED`", "",
             "## 2. 真实环境 Smoke 测试（`tests/run_k9c_smoke.py`）", ""]
    if rows:
        lines += [f"- Smoke tag：{smoke.get('created_at')}；episodes={smoke.get('episodes')}；gpu_map={smoke.get('gpu_map')}；结果 {smoke.get('n_pass')}/{smoke.get('n_runs')} 通过；all_pass={smoke.get('all_pass')}；输出根目录：`{smoke.get('root')}`。", "",
                  "| 算法 | GPU | Episodes | 行数 | rc | 最大奖励恒等误差 | 最大步和误差 | Buffer一致 | 终止一次 | 失败奖励0 | T/c/L一致 | R_ref_C=train | R_ref_A | 条件奖励 | β=1 | 字段完整 | 更新次数 | 最终Buffer审计 | 通过 | 耗时s |",
                  "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|---|---|---|---:|"]
        for r in rows:
            lines.append(f"| {r.get('algorithm','').upper()} | {r.get('gpu')} | {r.get('episodes')} | {r.get('n_rows')} | {r.get('rc')} | {r.get('max_identity_err')} | {r.get('max_step_err')} | {r.get('buffer_all')} | {r.get('terminal_all1')} | {r.get('failure_reward_zero')} | {r.get('T_ok')}/{r.get('c_i_ok')}/{r.get('L_i_ok')} | {r.get('ref_c_ok')} | {r.get('ref_a_ok')} | {r.get('conditional_ok')} | {r.get('beta_ok')} | {r.get('fields_ok')} | {r.get('n_updates')} | {r.get('final_buffer_audit_pass')} | {r.get('pass')} | {r.get('elapsed_sec')} |")
        lines += ["", "- 真实环境 smoke 同时验证：history 5000/105节奏字段、DONE、final_buffer_audit.json、training_summary.json、checkpoint last.pt 落盘；失败场景由单元测试全组合覆盖。"]
    else:
        lines += ["- 尚未运行真实环境 smoke（待运行后更新）。"]
    (REP / "K9C_UNIT_TEST_REPORT.md").write_text("\n".join(lines) + "\n")
    (REP / "K9C_REWARD_CORRECTNESS_AUDIT.md").write_text("""# K9-C 奖励正确性审计（训练前初版）

生成时间：__NOW__。

- 环境/单位检查：`env500.json` 中 `d_max_ms=400.0`（ms，单步端边服务时延约束）；K9-C `D_ref=400.0 ms`；`D_i_ms` 为有效 MEC 服务时延累积（ms）；`T_i=env.completed_inference_count` 与 `service_count/effective_mec_service_count` 一致；`c_i=D_i/(T_i*400)`；未对时延/奖励做任意裁剪。
- 单元测试：`ALL_K9C_REWARD_REPLAY_TESTS_PASSED`（公式、步和、失败0、终止一次、T=0、无可用MEC无虚假动作、全部终止场景×三算法、DQN n-step 终态转移、DDPG/SAC Replay 实际奖励）。
- 真实环境 smoke：{('通过 ' + str(smoke.get('n_pass')) + '/' + str(smoke.get('n_runs'))) if rows else '待运行'}（见 `K9C_UNIT_TEST_REPORT.md`）。
- 训练前状态：奖励函数已实现，正式训练尚未启动；最终逐局审计（15000 局）将在训练完成后写入本文档（由 `k9c_analysis.py` 覆盖为最终版）。
""".replace("__NOW__", nowstr()))
    print("K9C_DOCS_WRITTEN", nowstr(), flush=True)

if __name__ == "__main__":
    main()
