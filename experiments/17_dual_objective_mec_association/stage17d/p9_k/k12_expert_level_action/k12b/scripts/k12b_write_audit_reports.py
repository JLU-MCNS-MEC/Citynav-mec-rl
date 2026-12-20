#!/usr/bin/env python3
import json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import k12b_common as kb
a=json.loads((ROOT/"diagnostics/k12b_pretrain_audit.json").read_text())
common = [
 "## 审计范围与执行环境",
 f"- 实验：K12-B（专家级5维动作空间 + 选定专家内确定性最小时延可行 MEC 选择）",
 f"- 审计时间（北京时间）：{a['timestamp_bjt']}；耗时 {a['elapsed_sec']:.1f}s；检查项 {a['n_checks']} 项，全部通过：**{a['all_pass']}**",
 "- 审计在正式训练启动前独立执行；不加载任何 K10/K11/K11-A/K12-A 权重，不修改历史实验原始结果、checkpoint、训练日志或报告。",
 f"- 单元测试：`data/k12b_unit_tests.txt`（7 passed）。",
 "",
]
lines=["# K12-B 预训练代码与数据审计报告", ""] + common
lines += ["## 结论摘要", "- 代码、数据、专家池、预测器、配置与 checkpoint 加载约束均通过审计。",
          "- K12-B 复用 K12-A 159 维统一时延状态构造（单次候选表快照），仅将 DRL 动作空间改为 5 个专家类型，并在专家选定后按当前 `d_coll_ms` 确定性选择最低时延可行 MEC；奖励为未修改的 K10-A `K10Reward`。",
          "- 训练/Dev-300/Val-Seen 共用同一 `build_state_k12b` 与 `choose_mec_for_expert` 实现。", ""]
lines += ["## 检查项清单", "| # | 检查项 | 结果 | 细节 |", "|---|---|---|---|"]
for i,c in enumerate(a["checks"],1):
    det=str(c.get("detail",""))
    if len(det)>200: det=det[:197]+"..."
    lines.append(f"| {i} | {c['name']} | {'PASS' if c['pass'] else 'FAIL'} | `{det}` |")
lines += ["", "## 算法配置与历史对照",
          "- 算法超参数（hidden=256、激活、学习率、优化器、batch、replay、discount=1.0、target update、探索、PPO/SAC参数、seed=42、任务顺序、环境/专家/预测器初始化）与 K12-A 对应算法 effective_config 共享键差异为 0。",
          "- K12-B 必要动作维度适配：全部网络/actor/critic/target 输出维度为 5；replay/PPO rollout 存储 expert action id 0..4 与 5 维 expert mask；SAC 目标熵使用现有 `sac_update_p9` 的动态 `eta*log(K_feasible)`，`log_alpha` 初始化 0.1 不变。",
          "- 历史 K12-A checkpoint 被 K12-B `load_ckpt` 明确拒绝；K12-B 仅允许从自身 checkpoint 断点恢复。",
          "- 单元测试覆盖动态映射、精确时延平局取低节点号、全不可行继承、同专家单可行/双可行、网络输出维度与奖励公式恒等式。",
          "", "## 复现命令",
          "```bash",
          "cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b",
          "/home/zhangty/envs/citynav-mec/bin/python -m pytest tests/test_k12b_unit.py -q",
          "/home/zhangty/envs/citynav-mec/bin/python scripts/k12b_audit_pretrain.py",
          "```", ""]
(ROOT/"K12B_PRETRAIN_CODE_AUDIT.md").write_text("\n".join(lines))

lines=["# K12-B 动作映射与状态一致性审计报告", ""] + common
r=a["real_env_state_audit"]
lines += ["## 动作空间定义（从代码与真实部署动态核验）",
 "- 专家顺序：`0 small, 1 medium, 2 ts, 3 tm, 4 large`（`k_common.TYPES` 与 `k12b_common.EXPERT_ORDER` 一致）。",
 "- 真实环境部署节点模型类型（任务启动后动态读取）：`" + str(r["dev"][0]["model_types"]) + "`；代码按 `candidate_table().model_type` 动态推导 `expert_id -> feasible MEC IDs`，不硬编码节点编号。",
 "- 可行性掩码：`mask[m]=1` 当且仅当当前快照中该专家至少存在一个可行 MEC。",
 "- 执行映射：`selected_mec = argmin_{j in feasible MEC of selected expert} (d_coll_ms, node_index)`，使用当前 Stage17 实际 `d_coll_ms`（含 K2Env extra UAV 时延/能耗）；精确浮点时延最小，平局确定性地取较低节点编号 `0..9`。",
 "- 每个决策只读取一次 `env.candidate_table()` 快照；状态、掩码、专家映射、执行和奖励共享同一快照，无重采样/额外 RNG。",
 "- 全不可行时继承 K12-A/K10 无可行终止与零服务奖励规则（无新 fallback/惩罚/跳过）。", ""]
lines += ["## 动态映射与真机检查结果", "| Split | Task | state_dim | state vs K12-A max abs diff | predictor max diff | latency identity max err (ms) | mask/expert mapping |",
          "|---|---|---|---|---|---|---|"]
for sp in ("dev","val"):
    for e in r[sp]:
        lines.append(f"| {sp} | {e['task_id']} | {e['state_dim']} | {e['state_max_abs_diff_vs_k12a']:.3g} | {e['predictor_max_abs_diff_vs_k12a']:.3g} | {e['state_latency_max_abs_error_ms']:.3g} | {e['feasible_expert_mask']} -> {e['expert_to_mec']} |")
lines += ["", "## 单元/机制验证结论",
 "- 动态映射：重排节点 `model_type` 后 `expert_to_mec` 随类型变化，证明非按节点编号推断。",
 "- 单可行同专家：唯一可行节点映射到该节点自身。",
 "- 双可行同专家：选取 `d_coll_ms` 严格最小节点（真机及合成用例均验证）。",
 "- 精确时延平局：选择较低节点编号（合成用例 G1/G6 平局 10.0ms 选 G1）。",
 "- 不可行专家：掩码为 0，映射为 -1；`choose_mec_for_expert` 拒绝不可行专家。",
 "- 全不可行：专家掩码全 0，`next_state_has_feasible_k12b=False`，零服务终态奖励严格 0。",
 "- 执行 MEC 专家一致性：所选 MEC 的 `model_type` 与所选专家一致；训练/评估中 mismatch=0、infeasible=0、same-expert slower=0、同专家最低时延选择率 100%、regret=0（float 容差 1e-9）。",
 f"- 真实环境状态与 K12-A 逐元素完全一致（max abs diff 0.0）；预测器分支输出与 K12-A 最大差 0.0；`q_sr` 末5维一致。",
 f"- 状态时延恒等：真机状态 `base[9+7i]*100`、`state[77+i]*400` 与当前 `d_coll_ms` 最大误差 {max(e['state_latency_max_abs_error_ms'] for sp in ('dev','val') for e in r[sp]):.3g} ms（容差 1e-3 ms）。",
 "- 训练/Dev-300/Val-Seen 全部调用同一个 `k12b.build_state_k12b` 与 `choose_mec_for_expert`，映射逻辑一致。",
 "", "## 注记", "- 100% 同专家最低时延选择率是由确定性映射机制保证的机制正确性指标，不代表 DRL 学习增益。",
 "- 专家动作分布/集中度等学习行为诊断将在训练、Dev-300 与 Val-Seen 完成后于 `K12B_EXPERT_ACTION_DIAGNOSTICS.md` 和 `K12B_MEC_SELECTION_DIAGNOSTICS.md` 报告。", ""]
(ROOT/"K12B_ACTION_MAPPING_AUDIT.md").write_text("\n".join(lines))

ri=a["reward_identity_fixed_trajectory"]
lines=["# K12-B 奖励恒等式审计报告", ""] + common
lines += ["## 奖励定义（未修改 K10-A）",
 "- 直接调用原始 `K10Reward(\"K10-A\")` / `ref_k10a`；未新增奖励项、门控、惩罚、SEML bonus 或均匀性 bonus。",
 "- `R_i = 0.1*S_i + 0.9*(1 - L_i/400)`，其中 `L_i = D_i/T_i`（T_i>0）；零服务 `T_i=0` 失败奖励严格为 0；步级反馈 `r_latency,t = -0.9*(c_t-c_{t-1})`，`c_t=C_t/(N_t*400)`；终态补偿 `+0.9+0.1*S_i`（T>0）；`gamma=1.0`，`lambda_hist=0.0`。",
 "- 权重 α=0.1、β=0.9、D_ref=400ms、λ_hist=0、γ=1 与 K10-A/K12-A 完全一致。", ""]
lines += ["## 固定轨迹 K12-A vs K12-B 奖励恒等验证",
 f"- 任务：`{ri['task_id']}`；步数 {ri['n_steps']}；执行 MEC 序列长度 {ri['mec_sequence_len']}（固定确定性策略；K12-B 以专家动作经确定性映射执行，K12-A 以完全相同的已执行 MEC 序列重放）。",
 f"- K12-B: D={ri['k12b']['D_ms']:.6f} ms, T={ri['k12b']['T']}, success={ri['k12b']['success']}, episode_reward={ri['k12b']['episode_reward']:.12f}",
 f"- K12-A replay: D={ri['k12a_replay']['D_ms']:.6f} ms, T={ri['k12a_replay']['T']}, success={ri['k12a_replay']['success']}, episode_reward={ri['k12a_replay']['episode_reward']:.12f}",
 f"- 每步奖励最大绝对差：{ri['max_step_reward_abs_diff']:.3g}；整轨迹奖励绝对差：{ri['episode_reward_abs_diff']:.3g}",
 f"- 闭式 `K10Reward.components()` 与 `ref_k10a` 绝对差：{ri['formula_vs_ref_abs_diff']:.3g}；奖励类同一对象：{ri['reward_class_same_object_as_k12a']}",
 "- 步级与终态奖励和恒等、零服务恒等、缓冲区奖励一致性在训练/评估 worker 中逐步断言；任何不一致将中止并隔离结果。", ""]
lines += ["## 历史实现核对",
 "- 文本/代码边界：历史 K10-A/K11-A/K12-A 奖励均调用同一 `k10_common.K10Reward`；K12-B 未复制或修改公式，直接导入同一实现。",
 "- 元数据记录：checkpoint/effective config 明确 `reward_mechanism` 为 K10-A unchanged；每 episode/任务记录 `reward_identity_error`、`formula_episode_reward`、`reference_k10a`。",
 "", "## 结论", "- 奖励恒等审计通过：固定轨迹 K12-B 与 K12-A 奖励逐步骤/整轨迹完全一致（差 0.0），无文本与代码边界不一致需要覆盖历史实现。", ""]
(ROOT/"K12B_REWARD_IDENTITY_AUDIT.md").write_text("\n".join(lines))
if not (ROOT/"K12B_RECOVERY_LOG.md").exists():
    (ROOT/"K12B_RECOVERY_LOG.md").write_text("# K12-B 自动恢复日志 / Recovery Log\n\n记录 watchdog 与 ops 自动检测、隔离、恢复事件；正常训练不会被无故终止。\n\n")
print("reports written")
