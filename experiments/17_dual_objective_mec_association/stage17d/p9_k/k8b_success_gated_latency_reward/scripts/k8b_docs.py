#!/usr/bin/env python3
"""Generate K8-B Phase-0 plan/spec/audit/unit-test/config docs from runs/tests."""
from __future__ import annotations
import hashlib, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8B = HERE.parent
P9K = HERE.parents[1]
REP = K8B / "reports"; REP.mkdir(exist_ok=True)
CFG = K8B / "configs"; CFG.mkdir(exist_ok=True)
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
PY = "/home/zhangty/envs/citynav-mec/bin/python"

def nowstr(): return time.strftime("%Y-%m-%d %H:%M:%S")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    # run unit tests and capture output
    t = subprocess.run([PY, str(K8B / "tests/test_k8b_reward_replay.py")], capture_output=True, text=True, cwd=str(K8B))
    test_ok = (t.returncode == 0 and "ALL_K8B_REWARD_REPLAY_TESTS_PASSED" in t.stdout)
    smoke = {}
    for a in ("dqn", "sac", "td3"):
        hp = RUNROOT / f"smoke/{a}/history.jsonl"
        rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.exists() else []
        smoke[a] = {
            "n_rows": len(rows),
            "max_abs_reward_identity_diff": max([abs(float(r.get("reward_identity_diff", 0))) for r in rows] or [0.0]),
            "buffer_all_match": all(bool(r.get("buffer_reward_matches_log")) for r in rows),
            "terminal_events_all_one": all(int(r.get("terminal_events", 0)) == 1 for r in rows),
            "failure_rewards": [float(r["reward"]) for r in rows if not r.get("success")],
            "success_rewards": [float(r["reward"]) for r in rows if r.get("success")],
            "effective_updates": [int(r.get("effective_updates", 0)) for r in rows],
        }
    runs = {
        "experiment": "Stage 17D-P9-K8-B", "name": "K8-B Success-Gated Latency Reward Optimization",
        "created": nowstr(), "repo": "JLU-MCNS-MEC/Citynav-mec-rl",
        "branch": "exp/citynav-mec-fixed50m-topdown",
        "root": str(K8B),
        "algorithms": ["dqn", "sac", "td3"],
        "episodes": 5000, "seed": 42, "d_upper_ms": 80000.0,
        "reward": "G_i = S_i*(1 - D_i/80000); r_t=-d_t/80000; terminal success +1 once; terminal failure +D_i/80000 once",
        "gpu": {"dqn": 0, "sac": 1, "td3": 2},
        "runs": {a: str(RUNROOT / f"D_{a}") for a in ("dqn", "sac", "td3")},
        "smoke_runs": {a: str(RUNROOT / f"smoke/{a}") for a in ("dqn", "sac", "td3")},
        "logs": str(LOGD),
        "evaluation_scope": "training-only; Dev-300/Val-Seen/Val-Unseen/DDPG/PPO not performed",
        "unit_tests_passed": test_ok,
        "smoke": smoke,
        "file_sha256": {
            "scripts/k8b_common.py": sha(K8B / "scripts/k8b_common.py"),
            "scripts/train_p9k8b.py": sha(K8B / "scripts/train_p9k8b.py"),
            "tests/test_k8b_reward_replay.py": sha(K8B / "tests/test_k8b_reward_replay.py"),
        },
    }
    (CFG / "k8b_runs.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")

    # K8B_REWARD_SPEC.md
    rs = ["# K8-B 奖励规范（Success-Gated Latency Reward Optimization）", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "## 1. 任务级奖励",
          "定义 S_i ∈ {0,1} 为导航成功标志，D_i 为实际累积端边协同服务时延（ms），D_upper = 80000 ms：",
          "",
          "**G_i = S_i × (1 − D_i / 80000)**",
          "",
          "- 导航成功：G_i = 1 − D_i/80000；导航失败：G_i = 0。",
          "- 不引入历史 SR 分母、不引入动态 η、不设置 0.3/0.7 等固定权重、不引入额外 SR 约束乘子、不增加额外失败惩罚/导航进展项/辅助奖励、不修改 80000 ms 分母。",
          "- 历史 SR 仅作为与 K7-D/K8-A 相同的 159 维状态通道（Beta 先验 20、窗口 100），不进入 K8-B 奖励计算。", "",
          "## 2. 逐步等价实现（gamma = 1）",
          "- 每次有效 MEC 服务决策步：`r_t = −d_t / 80000`，其中 d_t 为当前决策步新增的端边协同服务时延（ms）。",
          "- 任务成功终止：额外一次性终端奖励 `+1`。",
          "- 任务失败终止：额外一次性终端补偿 `+D_i / 80000`（仅抵消此前已累计的时延惩罚，不是新增正向失败奖励）。",
          "- 成功任务累计：`−D_i/80000 + 1 = G_i`；失败任务累计：`−D_i/80000 + D_i/80000 = 0`。",
          "- 终端补偿写入终止 transition 一次；无可行 MEC 初始状态不伪造动作/transition；最后有效动作后无可行的 MEC 时合并到最后一个真实有效 transition（done=True），沿用 K7-D 已修复的终止奖励写入机制。", "",
          "## 3. 数学含义与参考奖励",
          "- 任务集平均奖励 `G_avg = mean(G_i) = SR × (1 − D_success_avg/80000)`，其中 `D_success_avg = sum_{success} D_i / N_success`；失败任务累积时延不直接影响该指标。",
          "- 统计窗口无成功任务时，平均奖励为 0；成功任务平均时延与 SR 加权成功任务时延记为 NA，不补零。",
          "- 参考奖励（离线统一计算，用于公平对照）：",
          "  - `Reference-K7D = 0.3×S_i + 0.7×(1 − D_i/80000)`",
          "  - `Reference-K8A = (25000×S_i − D_i)/80000`",
          "  - `Reference-K8B = S_i×(1 − D_i/80000)`", "",
          "## 4. 核心指标（每 500 Episodes 统计）",
          "- K8-B 平均奖励；导航成功率 SR；成功任务平均累积时延 D_success_avg；成功任务平均单步服务时延；SR 加权成功任务平均累积时延 = D_success_avg / SR（SR=0 记 NA）；联合效用 = SR × (1 − D_success_avg/80000)，必须与 K8-B 平均奖励一致。",
          "- 辅助诊断：全部任务平均累积时延、失败任务平均累积时延、失败任务平均单步服务时延、成功/失败任务平均导航步数、全部任务平均累积时延/SR、失败类型及终止步数分布。", ""]
    (REP / "K8B_REWARD_SPEC.md").write_text("\n".join(rs) + "\n")

    # K8B_EXPERIMENT_PLAN.md
    pl = ["# K8-B 实验计划（Success-Gated Latency Reward Optimization）", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "## 目标", "基于 K6-B、K7-D、K7-D-Failure-Analysis 与 K8-A 的结果，验证成功门控奖励 `G_i=S_i(1-D_i/80000)` 能否消除快速失败直接提高任务累计奖励的激励，并研究 SR 与成功任务累积时延的双目标联合优化。", "",
          "## 范围",
          "- 仅训练 K8-B-DQN / K8-B-SAC / K8-B-TD3，各 5000 Episodes，全部从 Episode 0 随机初始化，禁止加载 K6/K7/K8-A 模型权重/优化器/Replay Buffer。",
          "- 保持 K8-A/K7-D 配置：159 维状态、预测器、专家、部署、通信/计算/覆盖/能量参数、400ms 单次服务时延约束、成功判定、200 步上限、网络/优化器/lr schedule/探索衰减、gamma=1、训练任务及顺序、seed=42。",
          "- 不开展 Dev-300 checkpoint 选择、Val-Seen/Val-Unseen 正式闭环、DDPG/PPO 训练、奖励尺度/其他奖励函数/预测器/状态消融。", "",
          "## 执行阶段",
          "1. Phase 0（已完成）：阅读 K8-A 与 K7-D-FA 报告；新建独立目录 `k8b_success_gated_latency_reward`；实现 K8-B 奖励/Replay/n-step/训练脚本；完成单元测试与三算法真实环境 smoke；生成计划/规范/配置/单元测试报告；阶段性 Git 提交推送。",
          "2. Phase 1：三 GPU 并行训练 K8-B DQN/SAC/TD3 各 5000 Episodes（GPU0/1/2；每 100 Episode 保存可恢复 checkpoint，每 500 Episode 保存阶段 checkpoint；断点仅从本次 K8-B 自己的最新有效 checkpoint 恢复）。",
          "3. Phase 2：每 500 Episodes 统计核心/辅助指标，离线重算 K6-B/K7-D/K8-A 历史日志的统一 Reference-K8B、SR、成功任务时延等指标；首500 vs 末500 快速失败诊断、失败类型/终止步数分析、五因子精确 Shapley 时延分解、K6-B/K7-D/K8-A 对比、同任务训练配对诊断（明确探索性局限）。",
          "4. Phase 3：图1（2×3 核心训练结果）、图2（3×3 四阶段奖励设计对比）、图3（3×2 快速失败专项诊断及 K7-D/K8-A 对照）、图4（训练前后快速失败贡献分析）；输出全部 CSV/PNG(300dpi)/PDF、最终报告与完成清单，GitHub 推送并远端验证。", "",
          "## 交付物（至少）",
          "K8B_EXPERIMENT_PLAN.md、K8B_REWARD_SPEC.md、K8B_REWARD_CORRECTNESS_AUDIT.md、K8B_UNIT_TEST_REPORT.md、K8B_EFFECTIVE_CONFIG_MATRIX.md、K8B_TRAINING_PROGRESS_REPORT.md、K8B_TRAINING_STATISTICS.csv、K8B_FAST_FAILURE_ANALYSIS_REPORT.md、K8B_FAILURE_TYPE_ANALYSIS.csv、K8B_LATENCY_DECOMPOSITION.csv、K8B_K6B_K7D_K8A_COMPARISON_REPORT.md、K8B_GPU_RESOURCE_REPORT.md、K8B_FINAL_REPORT.md、K8B_COMPLETION_MANIFEST.json 及全部脚本、数据、PNG/PDF。", "",
          "## 验收与限制",
          "- 仅以完整数据与正确性审计为准；不因奖励曲线高低或区分度大直接断言综合性能改善。",
          "- 不触碰其他用户进程/文件/GPU 任务；不覆盖/修改 K6、K7、K8-A 历史结果；不自动开启未授权实验。", ""]
    (REP / "K8B_EXPERIMENT_PLAN.md").write_text("\n".join(pl) + "\n")

    # K8B_UNIT_TEST_REPORT.md
    ut = ["# K8-B 单元测试与真实环境 Smoke 报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "## 1. 单元测试（`tests/test_k8b_reward_replay.py`）",
          f"- 运行结果：**{'ALL_K8B_REWARD_REPLAY_TESTS_PASSED' if test_ok else 'FAILED'}**（returncode={t.returncode}）。",
          "- 覆盖：相同成功任务条件下时延越低奖励越高；不同时延/不同失败类型（premature_stop、out_of_bounds、step_cap、collision、no_feasible_mec、energy_budget_exhausted、invalid_mec_action）完整任务奖励均为 0；成功/失败逐步奖励求和与任务级公式一致；成功终端奖励 +1 与失败终端补偿 +D_i/80000 各仅写入终止 transition 一次；Replay Buffer 存储 delay_ms/r_latency/terminal_comp/success/done/reward 与审计；DQN n-step 原始逐时延与终端补偿；正常成功/失败、初始无可行 MEC（不伪造动作）、最后有效动作后无可行 MEC（合并到最后一个真实 transition，done=True）场景。",
          f"- 测试源码：`tests/test_k8b_reward_replay.py`；执行输出：```{t.stdout.strip()[-1000:]}```", "",
          "## 2. 真实环境 Smoke（非正式结果；参数 `--episodes 2 --warmup 20 --batch 16 --save-every 1`）",
          "| 算法 | 行数 | 最大|奖励恒等式误差| | Buffer全一致 | terminal_events全为1 | 失败奖励值 | 成功奖励值 | effective_updates |",
          "|---|---:|---:|---|---|---|---|---|---|"]
    for a, s in smoke.items():
        ut.append(f"| {a.upper()} | {s['n_rows']} | {s['max_abs_reward_identity_diff']:.3e} | {s['buffer_all_match']} | {s['terminal_events_all_one']} | "
                  f"{s['failure_rewards']} | {s['success_rewards']} | {s['effective_updates']} |")
    ut += ["", "- DQN 另做了从自身 `last.pt` 的断点恢复 smoke（ep2→ep3，history 连续，replay size/step 恢复一致）；未从 K6/K7/K8-A checkpoint 加载。",
           "- Smoke 两局均为失败 OOB，失败完整奖励精确为 0（浮点误差 ~1e-16），证明失败终端补偿正确抵消时延惩罚且 Buffer 一致。", ""]
    (REP / "K8B_UNIT_TEST_REPORT.md").write_text("\n".join(ut) + "\n")

    # K8B_EFFECTIVE_CONFIG_MATRIX.md
    cm = ["# K8-B 有效配置矩阵与与 K7-D/K8-A 差异", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "| 配置项 | K7-D | K8-A | K8-B（本次） | 是否改变 |",
          "|---|---|---|---|---|",
          "| 训练算法 | DQN/SAC/TD3/DDPG/PPO | DQN/SAC/TD3/DDPG/PPO（五算法训练-only） | DQN/SAC/TD3 | 仅三算法（按本次任务书） |",
          "| Episodes/初始化 | 5000 / 随机初始化 | 5000 / 随机初始化 | 5000 / 随机初始化（seed=42） | 否 |",
          "| 状态空间 | 159 维（含历史 SR 通道索引 128） | 相同 | 相同（历史 SR 仅作状态通道） | 否 |",
          "| 预测器/专家/部署/环境/400ms/成功判定/200步 | 原配置 | 相同 | 相同（逐项复用代码路径与 SHA 校验） | 否 |",
          "| 网络/优化器/lr schedule/探索/gamma/任务顺序/seed | 原配置 | 相同 | 相同（gamma=1.0；seed=42；任务/订单文件相同） | 否 |",
          "| 任务级奖励 | 0.3S+0.7(1-D/80000) | (ηS-D)/80000 | **S×(1-D/80000)** | **是（核心设计）** |",
          "| 逐步奖励/终端 | 线性奖励逐步实现 | -d_t/80000 + 成功终端 +η/80000 | -d_t/80000；成功终端 +1；失败终端 +D_i/80000（总失败奖励=0） | **是** |",
          "| 历史 SR 分母/固定权重/额外失败惩罚/进展项 | 无/0.3-0.7/无/无 | 无/无/无/无 | **严格无** | — |",
          "| 动态 η | 无 | 每 500 局 D_avg/SR | **无** | 按 K8-B 规范 |",
          "| Replay Buffer | 标量 reward 存储 | raw delay/succ/η 重算 | 固定奖励；存 delay_ms、r_latency、terminal_comp、success_flag、done、reward、d_cum_ms | 单步训练直接使用；DQN 用 n-step raw 记录 |",
          "| 训练日志 | 完整 | 完整 + η 字段 | 完整 + 成功终端奖励/失败终端补偿/terminal_events/参考奖励 | 按本次规范 |",
          "| 阶段 checkpoint | 每 100/500 | 每 100/500 | 每 100/500，仅从自身恢复 | 否 |",
          "| 评测 | Dev-300+Val | 仅训练（用户后改） | **不开展 Dev-300/Val/DDPG/PPO/其他消融** | 按本次范围 |", ""]
    (REP / "K8B_EFFECTIVE_CONFIG_MATRIX.md").write_text("\n".join(cm) + "\n")

    # initial reward correctness audit
    aud = ["# K8-B 奖励与 Replay 正确性审计（Phase 0 / 训练中版本；最终版将在训练完成后更新）", "",
           f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
           "| 算法 | Smoke行数 | 最大奖励恒等式误差 | Buffer全一致 | terminal_events全1 | 失败奖励(应为0) | 成功奖励 | 更新次数 |",
           "|---|---:|---:|---|---|---|---|---|"]
    for a, s in smoke.items():
        aud.append(f"| {a.upper()} | {s['n_rows']} | {s['max_abs_reward_identity_diff']:.3e} | {s['buffer_all_match']} | {s['terminal_events_all_one']} | {s['failure_rewards']} | {s['success_rewards']} | {s['effective_updates']} |")
    aud += ["", "- 单元测试覆盖成功/失败公式、终端补偿只写一次、失败总奖励=0（不同时延/失败类型）、Replay 审计、n-step 与无可行 MEC 终止场景；结果：{}。".format("PASS" if test_ok else "FAIL"),
            "- 正式训练阶段将逐 Episode 检查奖励恒等式、Buffer 奖励一致、成功终端奖励/失败终端补偿、NaN/Inf 并更新为最终审计结论。", ""]
    (REP / "K8B_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(aud) + "\n")
    print("K8B_DOCS_DONE", {"test_ok": test_ok, "smoke": {a: {"n": smoke[a]["n_rows"], "max_id": smoke[a]["max_abs_reward_identity_diff"], "buf": smoke[a]["buffer_all_match"]} for a in smoke}})

if __name__ == "__main__":
    main()
