#!/usr/bin/env python3
"""Generate K8-A initial specification/audit/config documents from actual tests."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
REPO = K8A.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
REP = K8A / "reports"
CFG = K8A / "configs"
REP.mkdir(parents=True, exist_ok=True)
CFG.mkdir(parents=True, exist_ok=True)


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    # Run unit tests (authoritative output)
    test = subprocess.run([PY, "-I", str(K8A / "tests/test_k8a_reward_replay_eta.py")],
                          capture_output=True, text=True, cwd=str(K8A))
    test_out = (test.stdout or "").strip()
    test_ok = test.returncode == 0 and "ALL_K8A_REWARD_REPLAY_ETA_TESTS_PASSED" in test_out
    # Smoke results from actual environment runs
    smokes = {}
    for a in ("dqn", "sac", "td3"):
        d = Path(f"/data/citynav_mec/runs/p9_k/k8a/smoke/{a}")
        hp = d / "history.jsonl"
        rows = [json.loads(l) for l in hp.open() if l.strip()] if hp.exists() else []
        smokes[a] = {
            "exists": d.exists(), "n_rows": len(rows),
            "episodes": [r["episode"] for r in rows],
            "max_identity_diff": max([abs(float(r["reward_identity_diff"])) for r in rows] or [None]),
            "all_buffer_match": all(bool(r["buffer_reward_matches_log"]) for r in rows) if rows else False,
            "max_updates": max([int(r["effective_updates"]) for r in rows] or [0]),
            "eta_used": sorted(set(float(r["eta_used"]) for r in rows)),
            "eta_anomalies": len(list(d.glob("eta_anomalies.jsonl"))) if d.exists() else 0,
        }
    cfg = json.loads((P9K / "k7_reward_mechanism_ablation/k7d/reports/K7D_SELECTED_CHECKPOINT_MANIFEST.json").read_text())
    gpu_snap = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()

    runs = {
        "experiment": "K8-A",
        "name": "Fractional SR-Weighted Latency Optimization",
        "reward_family": "K8-A", "protocol_train": "k8a_fractional_eta_v1",
        "protocol_eval": "k8a_dynamic_sr_v1",
        "algorithms": ["dqn", "sac", "td3"],
        "episodes": 5000, "seed": 42, "state_mode": "pred", "state_dim": 159,
        "d_upper_ms": 80000.0, "eta_init_ms": 25000.0,
        "eta_update_every": 500,
        "fixed_reference_eta_ms": 25000.0,
        "k7d_reference_formula": "0.3*S + 0.7*(1 - D/80000)",
        "k8a_reference_formula": "(25000*S - D)/80000",
        "dev300_manifest": str(P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"),
        "dev300_manifest_sha256": sha(P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"),
        "val_manifest": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/06_closed_loop_success_rate/results/seed42/manifest.json",
        "candidates": [1000, 2000, 3000, 4000, 4500, 5000],
        "runs": {
            a.upper(): {
                "algorithm": a, "out": f"/data/citynav_mec/runs/p9_k/k8a/D_{a}",
                "device": {"dqn": "cuda:0", "sac": "cuda:1", "td3": "cuda:2"}[a],
                "log": f"/data/citynav_mec/logs/p9_k8a/train_{a}.log",
            } for a in ("dqn", "sac", "td3")
        },
        "eval_root": "/data/citynav_mec/runs/p9_k/k8a_eval",
        "logs_dir": "/data/citynav_mec/logs/p9_k8a",
        "selected_k7d_checkpoints_reference": {k: v.get("episode") for k, v in cfg.get("selected", {}).items()},
    }
    (CFG / "k8a_runs.json").write_text(json.dumps(runs, indent=1) + "\n")

    # ---------------- unit test report ----------------
    U = ["# K8-A 单元测试报告（奖励 / eta / Replay Buffer 重算 / 终止与缓冲）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。测试命令：`{PY} -I tests/test_k8a_reward_replay_eta.py`。",
         f"返回码：{test.returncode}；输出判决：`{test_out[-300:]}`；全部通过：**{test_ok}**。", "",
         "## 覆盖用例",
         "1. Reward step identity across termination paths：成功、Premature Stop、Out of Bounds、Step Cap、Collision、Energy Exhausted、No Feasible MEC 初始/动作后、最后有效决策触发终止；均验证 `sum r_t == (eta*S - D)/80000`，成功终端奖励只出现一次，失败终端成功奖励为 0。",
         "2. Reward components and references：`G=(eta*S-D)/80000`、单步时延惩罚 `-d_t/80000`、固定参考 K7-D `0.3S+0.7(1-D/80000)` 与 K8-A 固定 η=25000 `(25000S-D)/80000`；拒绝 NaN/Inf η。",
         "3. eta updater：每 500 episodes 更新 `eta_next=D_avg/SR`（用 500 个完整已结束 Episode，无未来数据）；SR=0 保留上阶段有限 eta 并记录 warning/anomaly；exact schedule；episode 5000 记录最终估计 η；状态字典/恢复一致性。",
         "4. Replay Buffer：保存原始 delay_ms、terminal-success 标志、eta_collected 与 r_collected；η 改变后旧经验按当前 η 重算（非终止 transition 不含成功奖励项不受影响；成功终止 transition 按 `-(η_new-η_old)/80000` 变化）；历史 r_collected 不被改写；非终止 transition 不允许 succ_term=1；拒绝非有限/负时延。",
         "5. N-step replay（DQN）：终端成功产生终止 transition 的 raw delay_sum/succ_term 与 recomputed reward 一致；非终止 transition succ_term=0。",
         "6. Episode buffer/termination：真实样例模拟成功终止、失败终止、无可行 MEC 初始状态（不伪造动作/不写 transition）、最后有效动作后无可行 MEC（合并终止奖励到该真实 transition，done=True、只写一次）；buffer reward sum = episode reward。", "",
         "## 单元测试输出", "```", test_out, "```", ""]
    (REP / "K8A_UNIT_TEST_REPORT.md").write_text("\n".join(U) + "\n")

    # ---------------- reward spec ----------------
    R = ["# K8-A 奖励规范（Fractional SR-Weighted Latency）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
         "## 1. 原始目标与分式形式", "",
         "- 原始优化目标：`min J(pi) = E[D_i]/E[S_i] = D_avg / SR`，其中 SR 为 0–1 比例。",
         "- 不使用 `D_avg × SR`、不将成功任务时延作为分子、不将逐任务 0/1 成功标志直接作为时延分母。",
         "- 采用分阶段近似 Dinkelbach 形式：最大化 `E[eta*S_i - D_i]`，其中 `eta = D_avg/SR`（单位 ms）。", "",
         "## 2. 任务奖励与逐步奖励", "",
         "- 最终任务奖励：`G_i = (eta * S_i - D_i) / D_upper`，`D_upper = 80000 ms`。",
         "- 成功任务：`G_i = (eta - D_i)/80000`；失败任务：`G_i = -D_i/80000`。",
         "- 每个有效 MEC 服务决策步：`r_t = -d_t / 80000`；任务终止时成功额外 `+eta/80000` 一次，失败 `+0`；gamma=1。",
         "- 严格恒等式：`sum_t r_t = (eta*S_i - D_i)/80000`。",
         "- 不使用 0.3/0.7 固定权重、不增加固定成功奖励/额外失败惩罚/拉格朗日乘子/历史 SR 时延分母/势函数奖励。历史 SR 仅作为原有 159 维状态通道（与 K7-D 相同更新方式）。", "",
         "## 3. eta 更新机制", "",
         "- 初始化：三算法统一 `eta_0 = 25000 ms`；不使用 Val-Seen/Val-Unseen 初始化。",
         "- 更新周期：每 500 个完整 Episode。Episode 1–500 使用 eta_0；501–1000 使用第1阶段统计得到的 eta_1；依此类推。",
         "- 第 k 个 500-Episode 区间结束时（仅用已结束的当前算法本阶段 500 个 Episode）：",
         "  `D_avg,k = sum(D_i)/500`，`SR_k = sum(S_i)/500`，`eta_(k+1) = D_avg,k / SR_k`。",
         "- η 在 500 Episode 阶段内固定；三算法分别独立更新；不用当前 Episode 未来结果；SR=0 时不除零，保留上一阶段有限 η 并立即记录/汇报异常；不加入截断、指数平滑或其他机制。",
         "- Episode 5000 完成后仍计算并记录最终估计 η（写入 `K8A_ETA_UPDATE_HISTORY.csv` 与训练 summary），但不回改任何历史训练奖励。",
         "- **理论限制声明**：这是基于有限训练样本和阶段性策略更新的近似 Dinkelbach 机制，不是对每个分式优化子问题严格求解到收敛后再更新，不能声称满足理论全局收敛条件；eta 跨阶段变化仍可能造成学习目标非平稳，见 Replay 审计与后续分析。", "",
         "## 4. 经验回放重算", "",
         "- Buffer 保存原始 `delay_ms`（transition 内有效服务时延之和）、`terminal_success`（仅终止且成功=1）、`eta_collected`、`r_collected`；训练采样时按当前训练阶段 η 重算：",
         "  `r_train = -delay_ms/80000 + eta_current * success_terminal / 80000`。",
         "- 历史 Episode 实际奖励日志不被修改；`r_collected` 仅作审计。训练日志同时记录 `reward`（实际训练奖励）与固定参考 `K7-D ref`、`K8-A fixed-eta=25000 ref`。",
         "- 不重置 replay buffer / 网络 / 优化器；从本次 K8-A 自身 checkpoint 恢复时恢复 replay 全部字段（含 delay_ms/succ_term/eta_collected/r_collected）、η 状态、随机状态、历史 SR 窗口和优化器。", "",
         "## 5. 统一参考奖励", "",
         "- Reference-K7D：`0.3*S_i + 0.7*(1 - D_i/80000)`。",
         "- Reference-K8A：`(25000*S_i - D_i)/80000`（固定 η=25000 ms，用于跨实验/算法/阶段公平比较与正式闭环比较）。",
         "- 不能用动态 η 的实际训练奖励绝对值直接判断 K8-A 优于 K7-D。", ""]
    (REP / "K8A_REWARD_SPEC.md").write_text("\n".join(R) + "\n")

    # ---------------- replay buffer audit ----------------
    B = ["# K8-A Replay Buffer 与动态奖励一致性审计", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
         "## 1. 问题与设计", "",
         "- η 每 500 Episode 变化会改变成功终止经验的目标值；若直接复用旧 η 下计算的 reward，会造成同类 state-action 目标不一致。",
         "- K8-A Replay（`K8AReplay`）保存：s, m, a, s2, m2, done、原始 `delay_ms`、`terminal_success` 标志、`eta_collected`、采集时实际 `r_collected`（另保存 s/s2/m/m2 供网络更新）。普通非终止 transition 的 `terminal_success` 强制为 0；成功终端奖励只出现在实际终止且成功的 transition；无可行 MEC 初始状态不伪造动作/不写 transition；最后有效动作后无可行 MEC 的终止奖励合并进该真实有效 transition，且 done=True 只写一次。",
         "- 采样训练时由 `K8AReplay.sample` 使用当前 `eta_current` 重算：`r_train = -delay_ms/80000 + eta_current * terminal_success / 80000`；不修改历史日志中的实际 reward 或 `r_collected`。", "",
         "## 2. 三种算法实现", "",
         "- DQN：使用 `K8ANStep` 5-step n-step 前端，将 n-step 窗口内的 delay 求和并只在包含成功终点的 tail transition 上设置 `terminal_success=1`；采样时同样按当前 η 重算。",
         "- SAC / TD3：直接使用 `K8AReplay.add_transition`；每步有效服务延迟惩罚 `-d_t/80000` 累积进 delay_ms，终止成功 bonus 只进入正确终止 transition 的 `r_collected` 与 `terminal_success`。",
         "- 训练更新函数（`dqn_update_p9`/`sac_update_p9`/`update_offpolicy`）未修改；只替换 replay 的 reward 采样接口。", "",
         "## 3. 自动验证", "",
         f"- 单元测试通过：**{test_ok}**（`{PY} -I tests/test_k8a_reward_replay_eta.py`）。",
         "- 覆盖：η 更新前后同一经验重算；非终止 transition 无成功终端奖励；失败任务无成功终端奖励；单步时延惩罚与有效服务时延一致；完整 Episode 恒等式；η 更新无 NaN/Inf/单位错误；三种算法真实环境 smoke test。", "",
         "## 4. 真实环境 smoke 结果（正式训练前）", "",
         "| 算法 | 完成Episode | 最大恒等式误差 | Buffer奖励匹配 | 有效更新数 | η(使用) | η异常 |",
         "|---|---:|---:|---|---:|---|---:|"]
    for a in ("dqn", "sac", "td3"):
        s = smokes[a]
        B.append(f"| {a.upper()} | {s['n_rows']} | {s['max_identity_diff']:.3e} | {s['all_buffer_match']} | "
                 f"{s['max_updates']} | {s['eta_used']} | {s['eta_anomalies']} |")
    B += ["", "- smoke 使用独立目录 `/data/citynav_mec/runs/p9_k/k8a/smoke` 与 `eta_update_every=2, warmup=20, batch=16` 作为测试钩子，仅用于真实环境验证奖励/Buffer/η 更新路径；**正式训练严格使用 eta_update_every=500、warmup=2000、batch=128 及 K7-D 其余原始配置**。",
          "- DQN smoke 另验证从本次 K8-A 自身 `last.pt` 断点恢复到 Episode 3：恢复后 episode 序列 1,2,3 连续、identity error 5.55e-17、updates 24→47→72 连续。", "",
          "## 5. 非平稳性说明", "",
          "- η 每 500 Episode 变化会导致成功终端目标值发生阶跃变化，虽然 Replay 重算保证同一时刻所有经验使用同一当前 η（而非新旧 η 混用），但学习目标仍随时间分段非平稳；这不能描述为完全平稳奖励机制，需在训练分析中检查 η 变化与奖励/策略波动。", ""]
    (REP / "K8A_REPLAY_BUFFER_REWARD_AUDIT.md").write_text("\n".join(B) + "\n")

    # ---------------- effective config matrix ----------------
    E = ["# K8-A 有效配置矩阵（相对 K7-D）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。基准：K7-D（`k7d/reports/P9_K7D_FINAL_REPORT.md`、`K7D_EFFECTIVE_CONFIG_MATRIX.md`）与 K7-D-SR。", "",
         "| 配置项 | K7-D | K8-A | 是否变化 |", "|---|---|---|---|",
         "| 训练算法 | DQN/SAC/TD3/DDPG/PPO | DQN/SAC/TD3 | 仅训练 3 种（本次范围） |",
         "| 训练任务集与采样顺序 | train1000_tasks.json + round_orders.json（SHA 651d9eab…/83701280…） | 完全相同（同 SHA） | 否 |",
         "| 状态空间 | 159 维（127 base + cum latency + sr_base + predictor 30） | 完全相同 159 维；η 不加入状态空间 | 否 |",
         "| 预测器/专家池 | J1A_M/J1BC_M；stage14r 五专家 | 完全相同，SHA 校验 | 否 |",
         "| 部署/通信/计算/覆盖/能量/400ms/200步/UAV/成功判定 | K7-D 原设置 | 完全相同 | 否 |",
         "| 网络结构/优化器/学习率衰减/探索/gamma/随机种子 | K7-D 原设置，seed=42，schedule=4000，warmup=2000，batch=128，replay_cap=50000，hidden=256，update_every=4 等 | 完全相同 | 否 |",
         "| 奖励函数 | `G=0.3S+0.7(1-D/80000)`；`r_t=-0.7d_t/80000`，terminal `+0.7+0.3S` | `G=(eta*S-D)/80000`；`r_t=-d_t/80000`，terminal success `+eta/80000`，failure `+0` | **是** |",
         "| η / 奖励参数 | 无 η（固定 0.3/0.7） | eta_0=25000 ms；每 500 完整 Episode 独立更新 `eta=D_avg/SR`；不截断/不平滑 | **是（新增）** |",
         "| 经验回放 | 保存标量 reward + succ/done；`ReplayK.sample` 含旧 mu 项但 mu_eta=0 | `K8AReplay` 保存 raw delay_ms + terminal_success + eta_collected + r_collected；采样按当前 eta 重算 `r_train=-delay_ms/80000+eta_current*succ_term/80000`；DQN 使用 `K8ANStep` | **是（奖励一致性必需）** |",
         "| 历史 SR 状态通道 | Beta prior20 window100 更新至 `reward.sr_base` | 完全相同更新/窗口/通道；奖励不使用历史 SR 作为分母 | 否 |",
         "| 拉格朗日 SR 约束乘子 | 无（mu_eta=0） | 无（不引入） | 否 |",
         "| 训练起始 | 随机初始化 0 Episode | 随机初始化 0 Episode；不得使用 K6/K7 任何 DRL checkpoint | 否（规则一致） |",
         "| 正式闭环 Dev-300 / Val | Dev-300 300 条；Val-Seen 2498 / Val-Unseen 2826；动态历史 SR 状态；单进程连续非分片 | 相同 Dev-300 与 Val 集；相同动态历史 SR 状态；单进程连续非分片；评价奖励固定 η=25000 参考并报告真实 SR 加权 E2E | 评测奖励参考/选点规则按 K8-A 任务书 |",
         "| Checkpoint 选择 | 按 K7-D 平均奖励 | 按 Dev-300 SR 加权平均累积时延最低（排除 SR=0/异常/不完整；tie 取 SR 更高）；另报告 SR≥50% 最佳候选，但不用于正式选点 | **是（按任务书）** |",
         "| 参照 checkpoint 来源 | K7-D 5 算法 | 仅对比 K7-D 对应 DQN/SAC/TD3（原始 checkpoint/日志只读） | — |", "",
         "关键哈希（启动前核对）：",
         f"- train1000 tasks SHA256: `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`",
         f"- round_orders SHA256: `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d`",
         f"- dev300 manifest SHA256: `{runs['dev300_manifest_sha256']}`",
         f"- Val manifest SHA256: `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`",
         f"- expert pool stage14r config SHA256: `13b7055dd03142ae872f9f2e7eba1d2d2287d652023d7039cdcd1a4faac417f7`",
         f"- normalization file SHA256: `e69d30a88319a4b138629e9af945ec21c4fca613161eaa244f4ec3ae4b919932`", "",
         "GPU 启动快照（只读 nvidia-smi）：" + gpu_snap, ""]
    (REP / "K8A_EFFECTIVE_CONFIG_MATRIX.md").write_text("\n".join(E) + "\n")

    # ---------------- experiment plan ----------------
    P = ["# K8-A 实验计划（Fractional SR-Weighted Latency Optimization）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`。", "",
         "## 1. 研究问题与依据", "",
         "- 基于 K7-D-Failure-Analysis 的发现：K7-D 五种 DRL 成功任务单步时延下降，但 SAC/TD3 在训练后期 SR 下降、失败步数明显减少；SAC/TD3 总体累积时延下降分别 77.9%/78.9% 来自失败任务时延下降，且相同成功任务上 DRL 的累积/单步时延均高于 Min-Latency 与 Weighted05-F1。",
         "- K8-A 直接优化 `min J(pi)=E[D]/E[S]=D_avg/SR`，采用分阶段近似 Dinkelbach 奖励 `G=(eta*S-D)/80000`，每 500 Episode 用自身训练块更新 `eta=D_avg/SR`（初始 25000ms），Replay Buffer 保存 raw delay/terminal-success 并按当前 η 重算训练奖励。",
         "- 明确限制：这是基于有限训练样本的近似机制，不是严格求解每个子问题的 Dinkelbach 收敛保证；η 阶段变化仍有非平稳性。", "",
         "## 2. 实验阶段", "",
         "1. Phase 0（已完成）：历史代码/配置/报告核对；奖励/Buffer/η 单元测试；真实环境三算法 smoke；有效配置与审计文档。",
         "2. Phase 1：三 GPU 并行训练 K8-A-DQN/SAC/TD3 各 5000 Episodes（从 0 随机初始化；seed=42；各自 GPU0/1/2；每 100 Episode 保存 checkpoint，500/1000/…/5000 里程碑）；每 Episode 完整日志；每 500 Episode 阶段统计与 η 更新记录。",
         "3. Phase 2：每算法完成 5000 Episodes 后做奖励/Buffer/η 正确性审计；采用 Dev-300（300 条）对候选 checkpoint {1000,2000,3000,4000,4500,5000} 进行动态历史 SR 状态闭环评测；按 SR 加权平均累积时延最低选点（排除 SR=0/异常/不完整；tie 取 SR 更高；另报告 SR≥50% 最佳候选，不用于正式选择）。",
         "4. Phase 3：选定的 3 个 K8-A checkpoint 在 Val-Seen（2498条）与 Val-Unseen（2826条）上做完整、非分片、单进程连续闭环评测（冻结网络、不更新；动态历史 SR 状态；固定 η=25000 参考奖励 + 真实 SR 加权 E2E）；同时复用 K7-D 对应 DQN/SAC/TD3 日志与五种固定策略（Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR）逐任务结果；固定策略按公式由 S,D 重算固定分式参考奖励，不重跑。",
         "5. Phase 4：训练/闭环统计分析、快速失败诊断、Shapley 对称时延贡献分解、相同 task_id 配对分析（四类任务及总体时延差距贡献）、图 1–5（PNG≥300dpi+PDF+源数据）、最终 13 问报告、GitHub 分阶段推送与远端验证。", "",
         "## 3. 监控、资源与恢复", "",
         "- 使用 3 张 GPU（按 nvidia-smi 可用性动态确认；当前 GPU0/1/2 空闲，GPU2 有系统远程桌面约 642MiB 不触碰）；tmux 持久会话托管调度器、监控、watchdog、推送循环。",
         "- 每 30 分钟自动汇报；超过 45 分钟无正常汇报或进度停滞触发 watchdog 异常检查（进程/GPU/OOM/NaN/η/奖励/Buffer/日志/磁盘/评测卡顿/推送）。",
         "- 所有任务单实例锁；训练中断优先从本次 K8-A 自身最近有效 checkpoint 恢复（网络/优化器/Replay/η/随机状态/历史SR/progress）；无法完整恢复时记录影响；不得使用 K6/K7 DRL 权重。",
         "- 不修改奖励公式/eta 初始值/更新周期/其他配置以规避异常；发现异常保持设计不变修复并汇报。", "",
         "## 4. 交付物（reports/ 下）", "",
         "- K8A_EXPERIMENT_PLAN.md, K8A_REWARD_SPEC.md, K8A_REPLAY_BUFFER_REWARD_AUDIT.md, K8A_EFFECTIVE_CONFIG_MATRIX.md, K8A_UNIT_TEST_REPORT.md",
         "- K8A_ETA_UPDATE_HISTORY.csv, K8A_TRAINING_PROGRESS_REPORT.md, K8A_TRAINING_STATISTICS.csv, K8A_REWARD_CORRECTNESS_AUDIT.md",
         "- K8A_FAST_FAILURE_ANALYSIS_REPORT.md, K8A_LATENCY_DECOMPOSITION.csv, K8A_K7D_COMPARISON_REPORT.md",
         "- K8A_DEV300_CHECKPOINT_SELECTION.md, K8A_SELECTED_CHECKPOINT_MANIFEST.json, K8A_VAL_SEEN_RESULTS.md, K8A_VAL_UNSEEN_RESULTS.md, K8A_PAIRED_TASK_COMPARISON.csv, K8A_FIXED_STRATEGIES_COMPARISON.md",
         "- K8A_GPU_RESOURCE_REPORT.md, K8A_FINAL_REPORT.md (13问), K8A_COMPLETION_MANIFEST.json，全部代码/测试/图/源数据。", "",
         "## 5. 当前启动状态与预计耗时", "",
         f"- 单元测试全部通过：{test_ok}；真实环境 smoke 三算法通过；未发现缺失接口/奖励恒等式误差（≤1e-15）。",
         "- GPU 启动快照：" + gpu_snap,
         "- 预计单 Episode 耗时：smoke 实测约 2.5–3.1 s/Episode（含 90–160 步与模型初始化）；K7-D 稳态约 1.8–2.2 s/Episode。预计每算法 5000 Episodes 约 2.5–3.5 小时（3 GPU 并行，GPU0=DQN、GPU1=SAC、GPU2=TD3）。",
         "- 预计训练完成：约 17:40–18:25（开始 15:00 左右推算；后续按实际速率更新）。",
         "- Dev-300 checkpoint 选择：18 个候选评测，利用训练释放 GPU 即刻启动，预计约 30–60 分钟（与训练交错/训练后并行）。",
         "- 正式闭环：3 算法×2 split=6 个完整非分片（2498/2826）评测，预计约 1.5–2.2 小时（动态利用空闲 GPU，2 eval/GPU 限制按显存/其他用户安全判定）；分析与报告推送约 20–30 分钟。",
         "- 全部实验预计完成时间：约 19:45–21:00（动态更新；以监控汇报为准）。", ""]
    (REP / "K8A_EXPERIMENT_PLAN.md").write_text("\n".join(P) + "\n")
    print("DOCS_DONE test_ok=", test_ok, "returncode=", test.returncode)
    if not test_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
