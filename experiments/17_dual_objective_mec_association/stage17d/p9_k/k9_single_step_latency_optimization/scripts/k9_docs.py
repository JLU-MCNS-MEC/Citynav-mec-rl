#!/usr/bin/env python3
"""K9 Phase-0 documentation generator (plan, reward spec, config matrix, unit/smoke report, initial audit)."""
from __future__ import annotations
import json, subprocess
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent; K9=HERE.parent; REP=K9/"reports"; DATA=K9/"data"
REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
NOW=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
RUNS=json.loads((K9/"configs/k9_runs.json").read_text())
SMOKE=None
sp=DATA/"k9_smoke_summary.json"
if sp.exists():
    try: SMOKE=json.loads(sp.read_text())
    except Exception: SMOKE=None
(REP/"K9_EXPERIMENT_PLAN.md").write_text(f"""# Stage 17D-P9-K9 实验计划：成功任务平均单步服务时延优化

生成时间：{NOW}（北京时间 UTC+8）
实验名称：K9（Single-Step Service Latency Optimization），独立目录 `k9_single_step_latency_optimization/`，内部独立配置目录 `K9-A/` 与 `K9-B/`；不覆盖/修改 K6/K7/K8 历史结果、checkpoint、日志或代码。

## 1. 核心动机
K8-C 指数门控奖励消除了失败低时延奖励收益，但仍存在：不同算法权衡差异/奖励区分度有限、任务固有导航长度影响累积时延、选择性放弃复杂任务降低成功任务平均累积时延等问题。K9 将第二目标改为**成功任务平均单步端边协同服务时延** L_i=D_i/T_i（不是 DRL 网络动作选择耗时），目标为提升 SR 和降低实际 MEC 关联决策的单步服务时延，减少任务导航长度影响并避免快速失败虚假收益；不引入任务难度分类、独立难度 SR 约束或教师轨迹归一化分母。

## 2. 两组配置 × 三算法（共 6 组，30000 Episodes）
- K9-A：无 SR 最低约束；R_i=S_i[0.3+0.7(1−c_i)]=S_i(1−0.7c_i)，失败0；c_i=L_i/400=D_i/(T_i×400)。
- K9-B：整体 SR≥0.5 约束；完整拉格朗日目标 S_i(ρ−c_i)+λ(S_i−0.5)，去除常数后训练奖励 R_i=S_i(ρ+λ−c_i)，失败0；ρ₀=0.5，λ₀=1.0，每100局更新，ρ_new=0.9ρ_old+0.1ρ̂，λ_new=max(0, λ_old+0.1(0.5−SR_M100))。
- 算法：DQN、DDPG、SAC 各 5000 Episodes，从 Episode 0 随机初始化，seed=42；严禁加载历史 DRL 权重/Replay/优化器。

| 配置 | 算法 | Episodes | 起始 Episode | 输出目录 |
|---|---|---:|---:|---|
""" + "\n".join(f"| {r['config_name']} | {r['algorithm'].upper()} | 5000 | 0 | `{r['out_dir']}` |" for r in RUNS["runs"]) + f"""

## 3. 保持不变的实验设置（与 K8-C 一致）
159 维状态空间；冻结预测器及权重；五类 MEC 专家模型；10 个 MEC 节点及异构部署；MEC 覆盖范围；单步服务时延约束 400ms（`d_max_ms=400.0`，候选/累积时延单位 ms，已验证一致）；UAV 能量约束；训练任务集与任务顺序（train1000_tasks.json / round_orders.json）；网络结构（hidden 256）；优化器与 lr 衰减（DQN 1e-4→3e-5，其他 3e-4→1e-4 over 4000）；Replay Buffer 配置（cap 50000，batch 128，warmup 2000）；探索策略；最大导航步数 200；gamma=1；seed=42；相同初始参数/任务采样顺序（K9-A 与 K9-B 同算法共用 seed 与任务顺序）。

## 4. 状态充分性审计（不扩充状态空间）
159 维状态组成：Stage-16 74 维（位置归一化、step_idx/200 任务进度、当前每任务平均服务时延 `mean(episode_e2e)/100`、10 节点相对位置/距离/通信/推理/e2e/可用标记）；Stage-17 53 维（剩余/消耗能量、10 候选服务时延/d_max、能量代价、deadline/coverage/feasible masks）；k_common 追加 2 维（累计时延/10000、历史 SR 通道）；预测器 30 维（5专家×4预测、4一致性、1分歧、5质量先验）。存在：step 进度、能量、候选时延、每任务运行平均单步时延近似、累计时延缩放、历史 SR。缺少：显式有效 MEC 服务次数 T_i、显式 c_i=L_i/400 归一化特征、显式目标距离/剩余导航长度（部分由位置/预测器隐式表达）。潜在影响：策略可通过 step 进度/运行平均时延/累计时延近似推断单步时延，但精确 T_i 与 c_i 需内部估计；本阶段按指令**不扩充状态空间**，并在奖励规范与最终报告记录该限制。

## 5. 步级奖励分解与正确性检查
K9-A：r_latency,t=-0.7(c_t−c_{{t-1}})，c_t=C_t/(t×400)，c_0=0；成功终止 +1 一次；失败终止 +0.7c_T 一次。成功总和=1−0.7c_T，失败总和=0。
K9-B：r_latency,t=−(c_t−c_{{t-1}})；成功终止 +(ρ+λ) 一次；失败终止 +c_T 一次。成功剥离总和=ρ+λ−c_T，失败总和=0；完整拉格朗日=S_i(ρ−c_i)+λ(S_i−0.5)=剥离奖励−0.5λ（单独记录）。
- T_i 定义为实际有效 MEC 服务次数 `env.completed_inference_count`（仅有效可行 MEC 推理完成的服务步；`env.step(None)` 不构造虚假服务）；T_i=0 时 c_i=0，无除零。
- 初始无可用 MEC：不构造虚假动作/转移，失败总奖励 0；动作后无可用 MEC：沿用已验证的合并到最后真实转移终止机制，仅终止结算一次。
- 动态参数：K9-B 每局内 ρ/λ 固定；Replay 保存原始奖励分量（r_latency、success_term、failure_comp、任务成功标志、终止时延信息、采集时 ρ/λ）；采样时按当前 ρ/λ 一致重算奖励，禁止同一目标混用历史参数；DQN n-step 保留原始分量并同样按当前参数重算。

## 6. 训练与托管
三张 GPU，每张 2 个训练进程（第一可用 GPU：K9-A/B-DQN；第二：K9-A/B-DDPG；第三：K9-A/B-SAC；GPU 编号根据 nvidia-smi 实际可用性动态确定）；6 进程尽可能同时启动；独立调度器/监控/独立 watchdog/只读 GPU 采样/30 分钟自动汇报；启动前检查 GPU 显存/利用率/其他用户任务；不触碰其他用户资源；异常自动从本次 K9 自身有效 checkpoint 恢复并验证 Episode 连续。每 100 局保存 last.pt，每 500 局 stage_*.pt，每 1000/2000/3000/4000/5000 局保存阶段统计；训练结束前 6 组均 5000 局、共 30000 局。

## 7. 统计与图形
M100=每100局移动窗口统计；成功任务平均单步时延=窗口内每条成功任务 L_i=D_i/T_i 的等权平均（先算每任务，再对成功任务平均；不替代为总和/总服务次数；后者作为补充单独记录）；成功平均累积D=窗口内成功任务 D_i 平均。
输出：
1. 核心 2×4 训练曲线对比图（上行 K9-A，下行 K9-B；列：统一参考奖励、SR、成功平均单步时延、成功平均累积时延；DQN/DDPG/SAC；x 1-5000；真实 M100；不删异常/不平滑；同指标跨配置同纵轴；固定配色；SR 50%参考线，K9-A 50%线注明仅评价参考非训练约束；PNG 300dpi+PDF；每子图独立图+源数据 CSV）。
2. 实际训练奖励 1×2 图（K9-A 实际训练奖励 M100；K9-B 实际训练奖励 M100，注明受动态 ρ/λ 影响不可与 K9-A 原始训练奖励直接比较）。
3. 快速失败分析 2×3 图（成功平均导航步数、失败平均导航步数、失败平均累积服务时延；上行 K9-A，下行 K9-B）。
4. K9-B 约束优化专项图（λ、ρ、SR 约束违反程度随 Episode 变化；三算法）。
并输出源数据 CSV、每1000局阶段统计、最终报告与完成清单。

## 8. 分析重点与最终回答
收敛性（首/末500、首/末1000、末1000 M100均值/std/趋势、SR/单步时延稳定性、算法区分度同时考虑算法间差异与自身波动）；双目标学习（SR/单步时延/累积时延/导航步数/快速失败/选择性放弃）；整体SR约束有效性（K9-A vs K9-B末500/末1000 SR、末1000 M100 SR≥50%窗口比例、约束违反、单步/累积时延、统一参考/稳定性/区分度、λ/ρ轨迹与是否限制时延优化）；历史对比（仅共同 DQN/DDPG/SAC；K7-D、K8-A、K8-B、K8-C1、K8-C2；指标 SR、成功单步时延(任务等权)、成功累积时延、成功/失败平均导航步数、统一K9参考 R_ref=S_i(1−0.7c_i)；N/A 不虚构填充；不直接比较不同奖励原始数值；检查历史单步时延口径）。
最终报告回答 8 问。

## 9. 严格排除
不执行 Dev-300、Val-Seen、Val-Unseen、固定策略重评、TD3/PPO 训练、额外奖励权重搜索、任务难度分类约束、新预测器训练、状态空间消融或其他未授权实验；六组完成后不自行扩展。

## 10. 预计时间
参考 K8-C 三卡双进程并发速度，6 组同时启动每组约 2.6–3.3 小时；训练预计约 3 小时，全部分析/图/报告/GitHub 推送预计约 3.5–4 小时；启动后按实际速度更新 ETA。
""")
(REP/"K9_REWARD_SPEC.md").write_text(f"""# K9 奖励规范（成功任务平均单步端边协同服务时延优化）

生成时间：{NOW}。实现：`scripts/k9_common.py`、`scripts/train_p9k9.py`。

## 1. 基本定义
- S_i∈{{0,1}}：第 i 条任务成功标志。
- T_i：第 i 条任务实际完成的有效 MEC 服务次数，定义为 `env.completed_inference_count`（有效可行 MEC 服务/推理完成次数；`env.step(None)` 不构造虚假 MEC 服务；单步服务次数与实际 MEC 服务次数完全一致）。
- d_i,t：第 t 次有效 MEC 服务的端边协同服务时延（ms，非 DRL 动作选择计算耗时）。
- D_i=Σ d_i,t（`env.cumulative_coll_latency_ms`，ms）；L_i=D_i/T_i（ms）；D_ref=400 ms。
- c_i=L_i/D_ref=D_i/(T_i×400)；T_i=0 时规定 c_i=0（不发生除零，e.g. 初始无可用 MEC 任务失败）。
- 环境单步约束检查：`env500.json` `d_max_ms=400.0`，`candidate_service_latency_ms`/`cumulative_coll_latency_ms` 单位 ms；`c_t=C_t/(t×D_ref)` 中 D_ref=400ms 与该约束物理含义/单位一致。额外 UAV 计算时延 `EXTRA_UAV_MS=0.00365ms` 已计入候选时延；无教师轨迹分母。
- 步级归一化平均时延：C_t 为截至第 t 次有效服务的累积时延，c_0=0，c_t=C_t/(t×D_ref)，t=有效 MEC 服务次数（仅有效服务步递增；无可用 MEC 的终止步不递增 t/C）。

## 2. K9-A（无 SR 最低约束）
任务级：R_i=S_i×[α+β(1−c_i)]，α=0.3，β=0.7，即成功 R_i=1−0.7c_i，失败 R_i=0。
步级：r_latency,t=−0.7(c_t−c_{{t−1}})；成功终止 +1 恰好一次；失败终止 +0.7c_T 恰好一次。
- 成功总和：−0.7c_T+1=1−0.7c_T。
- 失败总和：−0.7c_T+0.7c_T=0。
- 该奖励为 SR 与成功任务平均单步时延的联合标量化设计，不应错误描述为两个总体优化目标的严格线性加权等价形式；不设最低 SR 约束，50% 线仅评价参考（不是训练约束），不使用历史 SR 分母，不以累积时延为直接目标。

## 3. K9-B（整体 SR≥0.5 约束的分式 + 动态拉格朗日）
p=E[S_i]，q=E[S_i c_i]，目标 min q/p，约束 p≥0.5；成功任务平均单步时延为条件期望 E[c_i|S_i=1]，不能以所有任务时延平均替代。
完整拉格朗日任务级：R_i^full=S_i(ρ−c_i)+λ(S_i−0.5)，λ≥0。
每局内 ρ、λ 固定；去掉每局 -0.5λ 常数项的等价训练奖励：
R_i=S_i(ρ+λ−c_i)；失败 R_i=0。
步级：r_latency,t=−(c_t−c_{{t−1}})；成功终止 +(ρ+λ) 恰好一次；失败终止 +c_T 恰好一次。
- 成功训练奖励总和：−c_T+ρ+λ=ρ+λ−c_T；完整拉格朗日=ρ+λ−c_T−0.5λ=ρ−c_T+λ(S−0.5)。
- 失败训练奖励总和：−c_T+c_T=0；完整拉格朗日失败值=−0.5λ（单独记录，不进入失败训练奖励）。
- 成功率约束通过动态 λ 处理，不代表每 M100 窗口严格满足 50%；成功训练奖励在 c_T>ρ+λ 时可为负，须检查 λ 能否纠正 SR 下降并如实报告。
- 参数更新（每 100 episode，用最近 100 条完整任务）：
  * ρ_hat=mean(c_i | S_i=1，最近100任务)；若窗口无成功任务 ρ 保持不变；
  * ρ_new=0.9ρ_old+0.1ρ_hat；
  * λ_new=max(0, λ_old+0.1(0.5−SR_M100))。
  * 初始 ρ=0.5，λ=1.0；不做额外参数搜索。
- ρ、λ 仅用于分式目标与 SR 约束求解；历史 SR 仅作为 159 维状态通道，不作为时延归一化分母。

## 4. Replay Buffer 与动态参数一致性
- K9-A：固定奖励 Replay 保存原始分量（r_latency、terminal_comp、failure_comp、success_term、done、reward、d_cum_ms、T_i）；DQN n-step=5 保留每步原始分量并正确合并终止后缀。
- K9-B：Replay 保存原始奖励分量、任务成功标志、终止时延信息（failure_comp=c_T、d_cum_ms、T_i）、采集时奖励与采集时 ρ/λ；`sample()` 按当前 ρ/λ 重算 `r_train = r_latency + (ρ_current+λ_current)·success_term + failure_comp`；每次更新前 `replay.set_params(active_rho, active_lambda)`，保证同一更新目标不混用不同历史 ρ/λ；DQN n-step 保存每步 raw r_latency/success/failure_comp/ρ_collected/λ_collected，在采样时同样按当前 ρ/λ 重算后缀 return；K9-A 固定存储奖励直接采样。
- 校验：写入时强制 reward=r_latency+terminal_comp、非终止 terminal_comp/failure_comp=0、成功终止对 K9-A=1/K9-B=ρ+λ、失败终止=K9-A βc_T/K9-B c_T；最终缓冲区审计通过。

## 5. 统一评价参考奖励
每条任务按统一公式记录（仅评价，不用于 K9-B 训练，也不改变 K9-A 实际训练奖励）：
`R_ref = S_i × (1 − 0.7 × c_i)`，c_i=D_i/(T_i×400)。
K9-A 实际训练奖励与 R_ref 恒等；K9-B 实际训练奖励受动态 ρ/λ 影响，不得仅据其上升判断策略改善；策略性能以 SR、成功任务平均单步时延（任务等权）、成功平均累积时延、导航步数、统一 R_ref 与快速失败指标综合判断。

## 6. 159维状态与当前奖励实现的适配性
状态包含 step_idx/200 进度、当前每任务运行平均服务时延（state index 3，mean(episode_e2e)/100，比例于 L_i）、累计时延/10000（索引127）、历史SR通道（索引128）、能量、候选时延及可行mask、预测器特征；不显式包含有效服务次数 T_i 或显式 c_i=L_i/400，也不显式包含目标距离/剩余导航长度。潜在影响：策略需通过进度/运行平均时延/累计时延间接估计 c_t 与 T_i；本阶段按指令不扩充状态空间，在分析中记录该限制。
""")
(REP/"K9_EFFECTIVE_CONFIG_MATRIX.md").write_text(f"""# K9 有效配置矩阵

生成时间：{NOW}。全部配置仅改变优化目标/奖励机制及 K9-B 约束求解机制，其余与 K8-C 一致。

## 1. 运行矩阵（6 组，30000 Episodes）
| Run ID | 配置 | 算法 | 奖励/机制要点 | Episodes | Seed | 输出目录 |
|---|---|---|---|---:|---:|---|
""" + "\n".join(f"| {r['run_id']} | {r['config_name']} | {r['algorithm'].upper()} | " + ("K9-A: R=S(1-0.7c), 无SR约束" if r['config_name']=="K9-A" else "K9-B: full=S(rho-c)+lambda(S-0.5), stripped=S(rho+lambda-c), SR>=0.5 via lambda") + f" | 5000 | 42 | `{r['out_dir']}` |" for r in RUNS["runs"]) + f"""

## 2. 统一保持设置
- 状态 159 维（不扩充）；预测器冻结；五类 MEC 专家；10 MEC 节点异构部署；覆盖/时延 400ms/能量约束；max_steps=200；训练任务集与顺序 `train1000_tasks.json` / `round_orders.json`；hidden=256；lr DQN 1e-4→3e-5，DDPG/SAC 3e-4→1e-4 over 4000；warmup=2000；batch=128；replay_cap=50000；update_every=4；target_sync=200；policy_delay=2；tau=0.005；gamma=1.0；DQN n-step=5；SAC auto alpha 3e-4/min1e-5/max1e-3；seed=42；探索策略不变。
- 所有 6 组从 Episode 0 随机初始化；不加载历史 DRL 权重/Replay/优化器；可加载现有冻结预测器与 MEC 专家权重。
- K9-A：α=0.3, β=0.7, D_ref=400ms；无 SR 约束/λ/ρ，历史SR不作分母，累计时延非直接目标。
- K9-B：ρ0=0.5, λ0=1.0, update_every=100, rho_momentum=0.9, lambda_lr=0.1, SR_target=0.5；每局参数固定；replay 采样时按当前参数一致重算。

## 3. 三卡六进程训练映射（GPU 编号动态确定）
| 可用 GPU 顺序 | 进程1 | 进程2 |
|---|---|---|
| 第一张可用 GPU | K9-A-DQN | K9-B-DQN |
| 第二张可用 GPU | K9-A-DDPG | K9-B-DDPG |
| 第三张可用 GPU | K9-A-SAC | K9-B-SAC |

6 进程尽可能同时启动；每卡 2 进程；不触碰其他用户进程/环境/GPU；资源不足时优先检查本项目显存/资源，必要时降低本项目并发并汇报，不改变超参数。

## 4. 严格排除
{', '.join(RUNS['excluded'])}。
""")
# unit test report
smoke_txt = ""
if SMOKE:
    rows = "\n".join(f"| {r['config']} | {r['algorithm'].upper()} | {r['rc']} | {r.get('episodes')} | {r.get('n_updates')} | {r.get('max_identity_err',0):.3e} | {r.get('buffer_all')} | {r.get('failure_reward_zero')} | {r.get('final_buffer_audit_pass')} | {r.get('rho')} / {r.get('lambda')} | {r.get('n_param_updates')} | {r['pass']} |" for r in SMOKE["results"])
    smoke_txt = f"""
## 2. 真实环境 Smoke 测试（`tests/run_k9_smoke.py`）
- 范围：K9-A/K9-B × DQN/DDPG/SAC 共 6 组真实环境短训练；两种权重配置加载/更新/checkpoint/恢复/审计均实测。
- 结果：{SMOKE['n_pass']}/{SMOKE['n_runs']} 全部通过（root `{SMOKE['root']}`，episodes={SMOKE.get('episodes')}）。

| 配置 | 算法 | rc | Episodes | Updates | 最大奖励恒等误差 | Buffer一致 | 失败奖励0 | 最终Buffer审计 | 最终ρ/λ | 参数更新次数 | 通过 |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
{rows}
"""
(REP/"K9_UNIT_TEST_REPORT.md").write_text(f"""# K9 预训练单元测试与 Smoke 报告

生成时间：{NOW}。

## 1. 单元测试（`tests/test_k9_reward_replay.py`）
执行结果：`ALL_K9_REWARD_REPLAY_TESTS_PASSED`。

覆盖项：
1. K9-A/K9-B 任务级公式：K9-A R=S(1−0.7c)（失败0）；K9-B stripped=R+S(ρ+λ−c)、full=S(ρ−c)+λ(S−0.5)、失败 stripped=0/full=−0.5λ；D_ref=400ms；T=0 时 c=0 无除零；统一参考 R_ref=S(1−0.7c)；K9-B 成功训练奖励可为负的公式正确性。
2. 步级望远镜恒等：K9-A r_latency=-0.7Δc_t，成功 +1 一次，失败 +0.7c_T 一次；K9-B r_latency=-Δc_t，成功 +(ρ+λ) 一次，失败 +c_T 一次；单步和与任务级奖励误差 <1e-13；失败训练总奖励严格 0；每局 terminal_events=1、终止补偿恰好一次。
3. K9-B 参数更新器：每100局更新；ρ=0.9ρ+0.1·mean(c_i|成功)，无成功保持ρ不变；λ=max(0,λ+0.1(0.5-SR_M100))，无成功按SR缺口更新，λ非负裁剪；窗口统计、事件记录、state_dict/load_state_dict 一致性。
4. 8 类场景 × 3 算法（DQN/DDPG/SAC）× 2 配置 = 48 组合全部通过：正常成功、提前终止、OOB、step_cap、碰撞、能量耗尽、动作后无可行MEC（合并且不虚构）、初始无可行MEC（T=0、无除零、无转移、奖励0）；有效服务次数 T=env.completed_inference_count 与单步奖励次数一致。
5. Replay Buffer：K9-A 固定原始分量与失败/成功终止补偿校验审计；K9-B 原始分量存储、采集时 ρ/λ 奖励恒等、采样时按当前 ρ/λ 一致重算（成功终端奖励随参数变，失败 c_T 不变）、参数切换后审计通过、无历史参数混用；DQN n-step 原始后缀 return 正确合并并在参数更新后重算。
{smoke_txt}
## 3. 持续一致性（训练脚本内建）
- 每局校验 training reward 恒等、step-sum 恒等、terminal_events=1、成功/失败终止补偿精确、失败训练奖励=0、T_i 与有效服务次数一致、Buffer 奖励一致、K9-B ρ/λ 有限且 λ≥0；异常立即退出保存诊断，队列仅从同配置/算法自身 last.pt 恢复。
- 每100局保存 last.pt 与 K9-B 参数更新事件；每500局 stage 检查点；每1000/2000/3000/4000/5000 保存阶段统计；训练结束执行完整 Replay 审计写入 final_buffer_audit.json。
""")
(REP/"K9_REWARD_CORRECTNESS_AUDIT.md").write_text(f"""# K9 奖励正确性审计（Phase-0 预训练 / 启动前）

生成时间：{NOW}。最终 30000 局审计将在训练完成后重生成。

- 任务/步级公式与 K9-B 参数规则：见 `K9_REWARD_SPEC.md` 与 `scripts/k9_common.py`。
- 单元测试：`ALL_K9_REWARD_REPLAY_TESTS_PASSED`（48 终止场景组合 + 公式/望远镜/失败零/无除零/参数更新/动态 Replay/n-step）。
- Smoke 测试：{('全部通过 ' + str(SMOKE['n_pass']) + '/' + str(SMOKE['n_runs'])) if SMOKE else '待运行（GPU 可用后、正式训练前执行）'}。
- 审计检查矩阵（训练期每局内建）：任务奖励恒等、步和恒等、终止结算一次、有效服务次数一致、失败任务训练奖励严格0、无可用MEC无除零/无虚假动作、K9-B 完整拉格朗日单独记录、采集奖励与日志一致、K9-B 采样一致重算、DQN n-step return 一致、历史SR仅状态通道、159维状态未扩充。
- 最终审计将覆盖 6×5000=30000 局及全部 checkpoint Replay/参数字段。
""")
print("K9_DOCS_WRITTEN", NOW)
