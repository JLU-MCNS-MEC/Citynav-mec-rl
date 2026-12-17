#!/usr/bin/env python3
"""Phase-0 documentation generator for K8-C (plan, reward spec, config matrix,
unit/smoke report, initial reward audit, initial progress & GPU report, configs)."""
from __future__ import annotations
import csv, json, subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REP = K8C / "reports"; REP.mkdir(exist_ok=True)
DATA = K8C / "data"; DATA.mkdir(exist_ok=True)
RUNS = json.loads((K8C / "configs/k8c_runs.json").read_text())
SMOKE = json.loads((DATA / "k8c_smoke_summary.json").read_text())
RESUME = json.loads((DATA / "k8c_resume_e2e_summary.json").read_text())
NOW = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def gpu_snapshot():
    out = []
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                out.append({"index": int(p[0]), "name": p[1], "used_mib": int(float(p[2])),
                            "free_mib": int(float(p[3])), "util": int(float(p[4]))})
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        return {"gpus": out, "compute_apps_raw": apps.strip().splitlines()}
    except Exception as e:
        return {"gpus": [], "error": str(e)}

GPU0 = gpu_snapshot()
(DATA / "k8c_gpu_initial_snapshot.json").write_text(json.dumps({"at": NOW, **GPU0}, indent=2) + "\n")

(REP / "K8C_EXPERIMENT_PLAN.md").write_text(f"""# Stage 17D-P9-K8-C 实验计划：指数型成功门控奖励机制双目标联合优化

生成时间：{NOW}（北京时间 UTC+8）
实验名称：K8-C（Exponential Gated Reward），独立目录 `k8c_exponential_gated_reward/`，
内部独立配置目录 `K8-C1/` 与 `K8-C2/`。不覆盖/不修改 K6/K7/K8-A/K8-B 历史结果、配置与代码。

## 1. 研究目标
基于指数型成功门控奖励机制，开展 SR 与累积服务时延双目标联合优化，并对比两种固定奖励权重：
- K8-C1：α=0.3，β=0.7（0.3/0.7）
- K8-C2：α=0.2，β=0.8（0.2/0.8）
D_ref=10000 ms，α+β=1，gamma=1。

## 2. 奖励定义（摘要）
`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，D_ref=10000 ms。
- 成功：`G_i = α + β exp(−D_i/10000)`；
- 失败：`G_i = 0`（与步数/时延/失败类型无关，严格为 0）。
训练按每有效 MEC 服务步 r_latency,t = β[exp(−C_t/10000) − exp(−C_{{t−1}}/10000)] ≤ 0，
成功终止 +1 一次，失败终止 +β[1 − exp(−D_i/10000)] 一次。详见 `K8C_REWARD_SPEC.md`。
不使用历史 SR 分母，不使用 K8-A 动态 η，不使用拉格朗日乘子或额外辅助奖励。

## 3. 训练矩阵（10 组，全部从 Episode 0 开始，各 5000 Episodes）
| 配置 | 权重 α/β | D_ref ms | 算法 | Episodes | 起始 Episode | 输出目录 |
|---|---|---:|---|---:|---:|---|
""" + "\n".join(f"| {r['config_name']} | {r['alpha']}/{r['beta']} | {r['d_ref_ms']:.0f} | {r['algorithm'].upper()} | 5000 | 0 | `{r['out_dir']}` |" for r in RUNS["runs"]) + f"""

总计 10 组 × 5000 = 50,000 Episode 记录。所有算法随机初始化从 Episode 0 开始；严禁加载 K6/K7/K8-A/K8-B DRL 权重/Replay/优化器。

## 4. 保持不变的基线配置
159 维状态、两个冻结预测器、专家质量先验、历史 SR 状态通道及更新机制、五类 MEC 专家/权重、10 个 MEC 节点部署、通信/计算/覆盖/能耗、400ms 单步时延约束、最大 200 导航步、成功判据、网络结构、优化器/lr 调度、探索、gamma=1、训练任务与顺序、每个算法相同 seed=42。
仅改变奖励实现；DPPO/PPO rollout、DQN n-step、SAC/TD3/DDPG 更新公式沿用统一 P9 实现。

## 5. 预训练验证（已完成，见 `K8C_UNIT_TEST_REPORT.md`）
- 单元测试：双权重公式/单调性/失败零奖励/步和恒等/终止补偿一次/Replay 与 PPO Buffer 一致性/PPO 跨 episode 与跨 rollout 终止/8 类终止场景 × 5 算法 × 2 配置共 80 组合，全部通过。
- 真实环境 smoke：5 算法 × 2 配置共 10 组短训练全部通过（奖励恒等、步和、终止事件、Buffer 一致、权重字段、最终审计）。
- Checkpoint 隔离：10 个 smoke checkpoint 均通过；跨 K8-C1/K8-C2 resume 与权重/D_ref/算法不匹配全部拒绝。
- 端到端 resume：K8-C1 SAC 与 K8-C2 PPO 断点恢复 2→4 Episode 通过、history 连续、跨配置恢复被拒绝。

## 6. 托管与 GPU 调度
- 独立 tmux 会话/持久化调度器 `k8c_queue.py`（单实例 flock、动态调度、自动续跑）；监控 `k8c_monitor.py`；独立 watchdog `k8c_watchdog.py`；只读 GPU 采样 `k8c_gpu_sampler.py`；GitHub 分阶段推送 `k8c_publish.py`（仅 K8-C 目录，不 force push）。
- 3 张 GPU，每卡最多 2 个训练进程，全局最多 6 个并发。
- 初始分配建议：GPU0 = K8-C1-DQN + K8-C2-DQN；GPU1 = K8-C1-SAC + K8-C2-SAC；GPU2 = K8-C1-TD3 + K8-C2-TD3；之后队列顺序 K8-C1-DDPG、K8-C2-DDPG、K8-C1-PPO、K8-C2-PPO；任一任务完成后立即按 nvidia-smi 空闲显存与安全余量动态拉起下一任务。
- 启动第二个进程前检查实际空闲显存；如不足则不强行占用；严禁终止其他用户进程/修改其他用户环境/占用无余量的他人 GPU/重复启动已运行任务/超过 6 组正式训练。
- 断点：每 100 Episode 保存 last.pt，每 500 Episode 保存 stage_*.pt；恢复仅使用对应配置/算法自身 last.pt，校验权重/优化器/Replay 或 PPO 状态/RNG/历史 SR 窗口/Episode/权重配置。

## 7. 统计、分析与图表
- 每局日志字段：Episode/task ID、S_i、D_i、导航步数、有效 MEC 服务次数、单步均值时延、实际 K8-C 奖励、SR 子奖励、指数时延子奖励、累计时延反馈、终止奖励/补偿、恒等误差、Buffer 一致性、失败原因、历史 SR、专家/节点选择份额、lr/探索、单局耗时；并保存统一离线参考 Reference-C1/C2/K8B 及历史参考 K7-D/K8-A。
- 每 500 Episode 指标：平均奖励、SR、全任务平均累积 D、成功平均累积 D、成功平均单步 D、失败平均累积 D、失败平均步数、SR 加权成功平均累积 D（= D_success_avg/SR，无成功记 NA 不补零）、指数时延效用均值、两个子奖励实际平均贡献、失败类型计数/占比。
- 核心图：2×3 六面板综合图（上排 K8-C1：a 奖励 M100、b SR M100、c 成功平均累积时延 M100；下排 K8-C2：d/e/f），五种算法曲线，x=1..5000，同列共享 y 轴范围，SR 50% 横线，时延主曲线为成功平均累积时延（秒），另存全任务平均 D M100 到 CSV；无插值/平滑/删点。输出 300dpi PNG+PDF 综合图 + 6 张单图 + 源数据/脚本。
- 收敛与区分度、权重消融、快速失败、五算法结果、与 K7-D/K8-A/K8-B 统一参考对比、最终报告回答 13 问。

## 8. 严格排除
不开展 Dev-300、Val-Seen、Val-Unseen、固定策略复评、其他权重、其他 D_ref、其他奖励函数、状态/预测器消融；训练完成后不自动扩展。

## 9. 交付物
{chr(10).join('- ' + x for x in ['K8C_EXPERIMENT_PLAN.md','K8C_REWARD_SPEC.md','K8C_EFFECTIVE_CONFIG_MATRIX.md','K8C_UNIT_TEST_REPORT.md','K8C_REWARD_CORRECTNESS_AUDIT.md','K8C_TRAINING_PROGRESS_REPORT.md','K8C_TRAINING_STATISTICS.csv','K8C1_FIVE_ALGORITHMS_RESULTS.md','K8C2_FIVE_ALGORITHMS_RESULTS.md','K8C_WEIGHT_ABLATION_REPORT.md','K8C_FAST_FAILURE_ANALYSIS_REPORT.md','K8C_CONVERGENCE_ANALYSIS_REPORT.md','K8C_GPU_RESOURCE_REPORT.md','K8C_FINAL_REPORT.md','K8C_COMPLETION_MANIFEST.json'])}

## 10. 预计时间（预启动）
基于历史 K8-A（均值 1.75–2.00 s/ep）与 K8-B（均值 1.66–2.04 s/ep，单卡单进程）速度，考虑每卡 2 进程并发带来的减速（待实测，保守 1.3–1.5×），每组 5000 Episode 预计约 3.0–4.2 小时；6 并发槽完成 10 组（1.67 波）总 makespan 预计约 5.5–7.5 小时，将在启动后 30 分钟内用实测双进程速度更新 ETA。
""")

(REP / "K8C_REWARD_SPEC.md").write_text(f"""# K8-C 奖励规范（指数型成功门控奖励）

生成时间：{NOW}。实现文件：`scripts/k8c_common.py`；训练入口：`scripts/train_p9k8c.py`。

## 1. 任务级奖励
`G_i = S_i × [α + β × exp(−D_i / D_ref)]`，其中 α+β=1，D_ref=10000 ms，γ=1。
- 成功 S_i=1：`G_i = α + β exp(−D_i/10000)`（= SR 子奖励 α + 指数时延子奖励 β exp(−D_i/10000)）。
- 失败 S_i=0：`G_i = 0`，与步数/时延/失败类型（premature/OOB/step cap/collision/energy/no feasible MEC）无关。
- K8-C1：α=0.3，β=0.7；K8-C2：α=0.2，β=0.8。

## 2. 步级等价实现（γ=1）
记 C_t 为第 t 个有效 MEC 服务步后的累计时延，C_0=0，D_i=C_T：
`r_latency,t = β × [exp(−C_t/D_ref) − exp(−C_{{t−1}}/D_ref)] ≤ 0`
- 成功终止奖励：`r_terminal = +1`（整局恰好一次）；
- 失败终止补偿：`r_terminal = β × [1 − exp(−D_i/D_ref)]`（整局恰好一次）。
求和恒等：
- 成功：`Σ r_latency,t + 1 = β(exp(−D_i/D_ref) − 1) + 1 = α + β exp(−D_i/D_ref) = G_i`；
- 失败：`Σ r_latency,t + β(1 − exp(−D_i/D_ref)) = 0 = G_i`。
失败终止补偿仅抵消已累计的时延惩罚，不产生额外奖励。

## 3. 无可行 MEC / 合入最后真实转移（沿用 K7-D 机制）
- 若动作后下一状态无可行 MEC：终止，并将第二段步进与终止奖励/补偿合入最后一个真实有效动作的转移（不虚构 MEC 动作）。
- 若初始状态无可行 MEC：不构造任何转移，直接按终止失败记账，奖励仍严格 0（终止补偿按总 D 计算，若 D=0 补偿为 0）。
- 任何算法均不产生虚构动作或额外终止事件；每局 terminal_events=1、终止补偿作用一次。

## 4. 平均奖励正确公式（禁止错误近似）
`G_avg = mean_i G_i = SR × [α + β × E(exp(−D_i/D_ref) | S_i=1)]`。
禁止用 `SR × [α + β × exp(−D_avg_success/D_ref)]`（exp 非线性，Jensen 不等式导致偏差）；统计报告中同时给出实际每局奖励均值与上述正确公式值及差值检查。

## 5. Replay / PPO Rollout 一致性
- 固定奖励 Replay：每转移保存 s,m,a,s2,m2,done,delay_ms,r_latency,terminal_comp,success_term,reward,d_cum_ms；采样 reward 为存储的实际奖励，不做 eta 重算；DQN 使用 n-step=5 前端。
- PPO Rollout Buffer：保存每行原始奖励分量；`rows` 提供给 `ppo_update_p9`；终止行 terminal_comp 恰好一次；跨 episode/跨 rollout 边界按终止行切分 GAE，最后不足一个 rollout 的片段在更新时用 V(s2) bootstrap，终止后不 bootstrap。
- 每步写入时校验 `reward = r_latency + terminal_comp`、非终止行 terminal_comp=0、成功终止行 terminal_comp=1、失败终止行 `terminal_comp = β(1−exp(−D/d_ref))`。

## 6. 离线统一参考（每局日志均保存）
- Reference-C1 = `S_i[0.3 + 0.7 exp(−D_i/10000)]`
- Reference-C2 = `S_i[0.2 + 0.8 exp(−D_i/10000)]`
- Reference-K8B = `S_i(1 − D_i/80000)`
- 历史参考：K7-D = `0.3S + 0.7(1−D/80000)`；K8-A fixed = `(25000S − D)/80000`
用于同日志跨配置/历史统一比较，不将不同奖励量纲直接混用。
""")

(REP / "K8C_EFFECTIVE_CONFIG_MATRIX.md").write_text(f"""# K8-C 有效配置矩阵

生成时间：{NOW}。

## 1. 运行矩阵（10 组）
| Run ID | 配置 | 奖励权重 α/β | D_ref ms | 算法 | 起始 Ep | 总 Ep | Seed | 首选 GPU | 输出目录 |
|---|---|---|---:|---|---:|---:|---:|---:|---|
""" + "\n".join(f"| {r['run_id']} | {r['config_name']} | {r['alpha']}/{r['beta']} | {r['d_ref_ms']:.0f} | {r['algorithm'].upper()} | 0 | 5000 | 42 | {r['suggested_gpu']} | `{r['out_dir']}` |" for r in RUNS["runs"]) + f"""

## 2. 配置一致性（两配置除权重外一致）
- 状态维度 159，两个冻结预测器，专家质量先验，历史 SR 状态通道/更新机制不变（仅作状态，不作奖励分母）。
- 五类 MEC 专家/权重，10 MEC 节点部署，通信/计算/覆盖/能耗，400ms 单步时延约束，最大 200 导航步，成功判据不变。
- 网络结构、优化器/lr 调度（DQN 1e-4→3e-5，其他 3e-4→1e-4 over schedule 4000）、探索、gamma=1、训练任务与顺序（train1000_tasks.json / round_orders.json）、seed=42 不变。
- 统一训练参数：warmup=2000（来自共享 train_config.json），batch=128，replay_cap=50000，hidden=256，update_every=4，target_sync=200，policy_delay=2，tau=0.005，DQN n-step=5，PPO rollout=2048/minibatch128/epochs4/entropy0.001/target_kl0.02/gae_lambda0.99，SAC auto alpha init=3e-4/min=1e-5/max=1e-3。
- 奖励：K8-C1 α=0.3 β=0.7；K8-C2 α=0.2 β=0.8；D_ref=10000 ms；γ=1；无动态 η、无历史 SR 分母、无拉格朗日乘子、无额外辅助奖励。
- 所有运行 Episode 0 随机初始化，禁止加载任何历史 DRL 权重/Replay/优化器。

## 3. GPU 与并发策略
- 3 × RTX 5090；每 GPU 最多 2 个训练进程；全局最多 6 并发。
- 队列顺序：{', '.join(RUNS['queue_order'])}。
- 动态调度：nvidia-smi 只读检查 free MiB ≥ 16000（单进程需求估计 15000 + 安全余量 1000）；若某任务完成后 GPU 有余量则立即拉下一任务；他人进程/环境绝不触碰。
- 严格排除：{', '.join(RUNS['excluded'])}。
""")

# Unit/smoke report
sm_rows = "\n".join(
    f"| {r['config']} | {r['algorithm'].upper()} | {r['rc']} | {r.get('n_episodes')} | {r.get('n_updates')} | "
    f"{r.get('last_episode',{}).get('success')} / {r.get('last_episode',{}).get('failure')} | "
    f"{r.get('max_reward_identity_abs_err',0):.3e} | {r.get('all_buffer_consistent')} | {r.get('all_terminal_events_one')} | "
    f"{r.get('failure_rows_reward_zero')} | {r.get('final_buffer_audit',{}).get('pass')} | {r['elapsed_sec']} | {r['pass']} |"
    for r in SMOKE["results"])
res_rows = "\n".join(
    f"| {r['config']} | {r['algo'].upper()} | {r['rc_train']} | {r['rc_resume']} | {r['rc_cross_expect_fail']} | {r['n_rows']} | {r['contiguous_1_4']} | {r['max_id_err']:.3e} | {r['all_buffer_ok']} | {r['done']} |"
    for r in RESUME["results"])
(REP / "K8C_UNIT_TEST_REPORT.md").write_text(f"""# K8-C 预训练单元测试与 Smoke 报告

生成时间：{NOW}。

## 1. 单元测试（`tests/test_k8c_reward_replay.py`）
执行结果：`ALL_K8C_REWARD_REPLAY_TESTS_PASSED`。

覆盖项：
1. 两种权重配置任务级公式精确性：成功奖励 `α+β exp(−D/10000)`、D=0 为 1、D 增大严格单调递减；失败总奖励严格 0（任意 D 列表 0..120000ms）。
2. 步级累加恒等：r_latency,t≤0；成功 Σr_latency + 1 = 任务奖励；失败 Σr_latency + β(1−exp(−D/10000)) = 0；步和恒等误差 <1e-13。
3. 终止补偿恰好一次：每局 terminal_events=1；成功终止奖励 +1 一次；失败终止补偿 β(1−exp(−D/10000)) 一次；非零补偿事件计数与预期一致。
4. 8 类场景 × 5 算法（DQN/SAC/TD3/DDPG/PPO）× 2 配置 = 80 组合全部通过：
   - 正常成功 success；
   - 提前终止 premature_stop；
   - OOB 边界失败 oob_boundary；
   - 达到步数上限 step_cap；
   - 碰撞 collision；
   - 能量耗尽 energy_exhausted；
   - 动作后无可行 MEC（合入最后真实转移，不虚构动作）；
   - 初始无可行 MEC（无转移构造，奖励仍为 0）。
5. Replay Buffer 一致性：每次写入校验 reward=r_latency+terminal_comp、非终止 comp=0、成功 comp=1、失败 comp 精确匹配指数补偿；SAC/TD3/DDPG 每转移写入一次，轨迹奖励总和等于每局奖励；DQN n-step 合并在终止时正确弹出、n-step buffer 清空、审计通过。
6. PPO Rollout 一致性：每行奖励恒等校验；无可行场景不虚构行；非终止行 comp=0；终止行 comp 恰好一次；按终止分块 GAE 可用。
7. PPO 跨 episode/跨 rollout 终止场景：使用真实 `ppo_update_p9` 在 rollout 阈值截断（跨 episode 的终止行 + 新 episode 部分片段）更新成功，随后继续至终止；两个 episode 共 4 行中终止行恰 2 行（1 成功 + 1 失败），行奖励总和等于两局奖励之和，无重复终止补偿；末尾残余 buffer 再更新成功且清空。
8. 离线参考 Reference-C1/C2/K8B 与历史参考一致性。

## 2. 真实环境 Smoke 测试（`tests/run_k8c_smoke.py`）
- 共 10 组：K8-C1/K8-C2 × DQN/SAC/TD3/DDPG/PPO；每组 3 Episodes、save-every=1、warmup=1、batch=8、PPO rollout=32，真实 159 维状态/预测器/五专家/部署环境，分两波并发（每波 ≤6 进程、每卡 ≤2 进程）。
- 结果：{SMOKE['n_pass']}/{SMOKE['n_runs']} 全部通过（root `{SMOKE['root']}`）。
- 注：首次 smoke 启动时日志写入运行目录导致 fresh-run 空目录检查拒绝（均为启动即止，无训练数据）；将日志移至独立目录后重跑，10/10 通过并以此为准。

| 配置 | 算法 | rc | Episodes | Updates | 末局 S/failure | 最大恒等误差 | Buffer一致 | terminal_events=1 | 失败奖励0 | 最终Buffer审计 | 耗时s | 通过 |
|---|---|---:|---:|---:|---|---:|---|---|---|---|---:|---|
{sm_rows}

## 3. Checkpoint 隔离与恢复测试
- `tests/test_k8c_checkpoint_isolation.py`：对 10 个 smoke last.pt 全部通过：
  k8c=True、config_name/alpha/beta/d_ref 正确、episode 与 global_step/updates 完整、RNG/hist_sr/history 状态存在、policy/optimizer 可加载、Replay/PPO Buffer 权重匹配与审计通过；跨 K8-C1/K8-C2、错误权重、错误 D_ref、错误算法 resume 全部被拒绝。
- `tests/run_k8c_resume_e2e.py`：K8-C1 SAC 与 K8-C2 PPO 先训练 2 Episode 再恢复至 4 Episode：

| 配置 | 算法 | train rc | resume rc | 跨配置拒绝 rc | 行数 | Episodes 1..4 连续 | 最大恒等误差 | Buffer一致 | DONE |
|---|---|---:|---:|---:|---:|---|---:|---|---|
{res_rows}
- 结论：`{RESUME['all_pass']}`；恢复仅允许同配置/同算法自身 last.pt，跨配置恢复被拒绝。

## 4. 持续一致性保障（训练脚本内建）
- 每局强制校验：任务奖励恒等、步和恒等、terminal_events=1、成功/失败终止奖励及补偿精确公式、失败总奖励=0、终止补偿非零事件计数、Buffer 每步行级恒等、每局 buffered_reward_sum 与日志奖励一致；任一失败立即退出并保存诊断，队列/看门狗从自身 last.pt 恢复。
- 训练结束对完整 Replay（DQN/SAC/TD3/DDPG）或 PPO Buffer 执行 audit 并写入 `final_buffer_audit.json`。
""")

# Initial reward correctness audit
max_id_smoke = max(r.get("max_reward_identity_abs_err", 0) for r in SMOKE["results"])
(REP / "K8C_REWARD_CORRECTNESS_AUDIT.md").write_text(f"""# K8-C 奖励正确性审计（Phase-0 预训练 + 启动前）

生成时间：{NOW}。最终 50,000 Episode 审计将在全部训练完成后由分析脚本追加/重生成。

## 1. 奖励实现审计
- 任务公式：`G_i = S_i[α + β exp(−D_i/10000)]`；K8-C1 0.3/0.7，K8-C2 0.2/0.8。
- 步级公式：`r_latency,t = β[exp(−C_t/10000) − exp(−C_{{t−1}}/10000)] ≤ 0`；成功终止 +1 一次；失败终止 `β[1−exp(−D_i/10000)]` 一次。
- 失败总奖励严格 0；不涉及历史 SR 分母/动态 η/拉格朗日乘子/额外辅助奖励（代码中无 eta 更新、无 SR 分母、无额外项）。
- 平均奖励正确公式 `G_avg = SR×[α + β×E(exp(−D_i/10000)|S=1)]` 已写入分析设计；禁止 `exp(−D_success_avg/10000)` 近似。

## 2. 审计结果（预训练）
| 检查 | 结果 |
|---|---|
| 单元测试（80 场景×算法×配置组合 + 公式/单调/失败零/步和/终止一次/Replay/PPO 跨 rollout） | PASS |
| Smoke 10/10 真实环境运行 | PASS |
| Smoke 每局最大奖励恒等误差 | {max_id_smoke:.3e}（阈值 1e-5） |
| Smoke 失败局奖励为 0 | 10/10 组通过 |
| Smoke terminal_events=1 / 终止补偿一次 | 10/10 组通过 |
| Smoke Buffer/PPO rollout 每局一致性 | 10/10 组通过 |
| Smoke 最终 Replay/PPO Buffer audit | 10/10 pass |
| Checkpoint 隔离（跨配置/权重/D_ref/算法拒绝） | 10/10 PASS |
| 端到端 resume（K8-C1 SAC、K8-C2 PPO） | {RESUME['all_pass']} |

## 3. 训练期持续审计与最终审计计划
- 训练期：每局内建上述恒等与终止补偿校验；队列完成时 audit_done 检查 5000 局连续、配置/权重、恒等误差、Buffer 一致性、terminal_events=1、失败奖励0、字段齐全、final_buffer_audit、last.pt/stage_5000.pt。
- 最终：对 50,000 局逐局重算公式审计；对所有 10 个 checkpoint 的 Replay/PPO state 重放审计；审计报告最终版将写入完整统计与结论。
""")

# Initial training progress
hist_txt = """历史速度参考（各算法 5000 局单进程均值）：
- K8-A：DQN 1.829 s/ep（累计 2.54h）、SAC 1.795（2.49h）、TD3 1.745（2.42h）、DDPG 2.004（2.78h）、PPO 1.916（2.66h）。
- K8-B：DQN 1.934（2.69h）、SAC 2.036（2.83h）、TD3 1.664（2.31h）。
- 双进程同卡预计 1.3–1.5× 减速（待实测）；每组 5000 局约 3.0–4.2h；10 组 6 并发槽总 ETA 约 5.5–7.5h。"""
gpu_tbl = "\n".join(f"| GPU{g['index']} | {g['name']} | {g['used_mib']} | {g['free_mib']} | {g['util']}% |" for g in GPU0.get("gpus", []))
(REP / "K8C_TRAINING_PROGRESS_REPORT.md").write_text(f"""# K8-C 训练进展报告（启动前 Phase-0）

更新时间：{NOW}。状态：预训练验证完成，正式训练尚未启动（0/50000 Episodes）。

## 1. 预启动检查
- 配置矩阵 10 组：K8-C1（0.3/0.7）×5 算法 + K8-C2（0.2/0.8）×5 算法，各 5000 Episodes，从 Episode 0 随机开始。
- 单元测试、真实环境 smoke 10/10、checkpoint 隔离 10/10、resume 端到端（SAC/PPO）全部 PASS。
- 奖励公式与步级实现见 `K8C_REWARD_SPEC.md`；两配置仅权重不同，其余配置一致。

## 2. GPU 状态（启动前只读快照）
| GPU | 型号 | 已用 MiB | 空闲 MiB | 利用率 |
|---|---|---:|---:|---:|
{gpu_tbl}

计算进程（只读，未触碰）：`{GPU0.get('compute_apps_raw', '')}`。

## 3. 队列与资源计划
- 初始并行：GPU0 K8-C1-DQN + K8-C2-DQN；GPU1 K8-C1-SAC + K8-C2-SAC；GPU2 K8-C1-TD3 + K8-C2-TD3（每卡 2 进程，全局 6）。
- 排队：K8-C1-DDPG、K8-C2-DDPG、K8-C1-PPO、K8-C2-PPO；任一完成立即按显存安全余量动态拉起下一任务。
- 当前运行/等待：运行 0；等待 10；完成 0。

## 4. ETA（预计完成时间）
{hist_txt}
- 预计首个 500 局里程碑约启动后 15–25 分钟；全部 10 组训练完成预计启动后约 5.5–7.5 小时（将在获得首批 100 局实际双进程速度后更新并用监控/30 分钟汇报持续修正）。
- 分析与绘图/报告预计训练完成后约 30–60 分钟；GitHub 推送与远端校验约 10–20 分钟。

## 5. 监控与汇报
- tmux + 持久化调度器/监控/看门狗/GPU 采样；每 30 分钟自动进展汇报；超过 45 分钟无汇报或进展停滞自动检查并恢复；每 5000 局完成或新任务启动追加报告；GitHub 分阶段推送与远端验证。
""")

# Initial statistics CSV header
STAT_FIELDS = ["config_name","algorithm","alpha","beta","status","episodes_completed","window_episodes",
               "mean_actual_reward","sr","d_avg_all_ms","success_d_avg_ms","success_single_step_ms",
               "failure_d_avg_ms","failure_steps_avg","sr_weighted_success_d_ms","exponential_utility_mean",
               "sr_subreward_mean_contribution","exponential_delay_subreward_mean_contribution",
               "failure_type_counts","failure_type_shares","ref_c1_mean","ref_c2_mean","ref_k8b_mean",
               "reward_identity_max_abs_err","buffer_consistency_all","terminal_events_all_one","failure_reward_zero"]
with open(REP / "K8C_TRAINING_STATISTICS.csv", "w", newline="") as f:
    csv.DictWriter(f, fieldnames=STAT_FIELDS).writeheader()

(REP / "K8C_GPU_RESOURCE_REPORT.md").write_text(f"""# K8-C GPU 与资源使用报告（启动前初版）

生成时间：{NOW}。最终版将在全部训练完成后由 GPU 采样历史/训练日志重生成。

## 1. 启动前只读 nvidia-smi 快照
| GPU | 型号 | 已用 MiB | 空闲 MiB | 利用率 |
|---|---|---:|---:|---:|
{gpu_tbl}

- 只读计算进程：`{GPU0.get('compute_apps_raw', '')}`（用户已有系统进程，如 gnome-remote-desktop；本实验不触碰任何他人进程/环境）。
- 计划：3 GPU，每卡最多 2 训练进程，全局最多 6 并发；动态检查空闲显存与安全余量；只读采样写入 `/data/citynav_mec/logs/p9_k8c/gpu_history.csv`（每 45 秒）。

## 2. 资源与留存
- 训练输出：`/data/citynav_mec/runs/p9_k/k8c/K8-C{{1,2}}/D_<algo>/`；checkpoint 每 100 局 last.pt、每 500 局 stage_*.pt，保留服务器不提交 Git；Git 中记录路径/配置/SHA256。
- 日志：`/data/citynav_mec/logs/p9_k8c/`；仓库仅提交代码/配置/统计/图/报告/源数据。
""")
print("DOCS_WRITTEN", NOW)
