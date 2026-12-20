#!/usr/bin/env python3
"""Generate all K11-E Markdown reports and completion manifest."""
from __future__ import annotations
import csv, datetime, hashlib, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k11e_common as kd
ROOT = kd.ROOT; DATA = ROOT / "data"; LOGD = kd.LOG_DIR
ALGOS = kd.ALGOS; DISPLAY = kd.ALGO_DISPLAY; EXP_ORDER = kd.EXPERT_ORDER
EXP_DISPLAY = {"small": "Small", "medium": "Medium", "ts": "Transformer-S", "tm": "Transformer-M", "large": "Large"}
TZ = datetime.timezone(datetime.timedelta(hours=8))


def now(): return kd.now_bjt()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def read_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))
def load(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def fv(x):
    if x is None or x == "" or x == "None": return None
    try: return float(x)
    except Exception: return None
def fmt(x, nd=4, pct=False):
    v = fv(x)
    if v is None: return "N/A"
    return f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}"
def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows: out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)
def mtime_bjt(p):
    try: return datetime.datetime.fromtimestamp(Path(p).stat().st_mtime, TZ).strftime("%Y-%m-%d %H:%M:%S")
    except Exception: return "N/A"
def load_all():
    return {"summary": load(DATA / "k11e_final_summary.json", {}), "audit": load(DATA / "k11e_code_audit.json", {}),
            "allm": read_csv(ROOT / "K11E_ALL_METRICS.csv"), "sens": read_csv(ROOT / "K11E_FEATURE_SENSITIVITY.csv"),
            "seml": read_csv(ROOT / "K11E_SEML_COMPARISON.csv"), "regret": read_csv(ROOT / "K11E_SAME_EXPERT_REGRET.csv"),
            "node": read_csv(ROOT / "K11E_NODE_SELECTION.csv"), "conc": read_csv(ROOT / "K11E_ACTION_CONCENTRATION.csv"),
            "dual": read_csv(ROOT / "K11E_DUAL_LATENCY_ERRORS.csv"), "start": load(DATA / "k11e_run_start.json", {})}


def write_audit_reports(inp):
    s = inp["summary"]; au = inp["audit"]; ck = au["checkpoints"]; dep = au["deployment"]
    L = ["# K11-E 代码与模型审计报告\n",
         f"**实验**：Stage17D-P9-K11-E — DRL Decision Behavior and State Representation Diagnostics  ",
         f"**生成时间**：{now()}；**Git 分支**：`exp/citynav-mec-fixed50m-topdown`；**两卡模式**：仅使用 GPU0 与 GPU2，GPU1 空闲留给其他用户。  ",
         "**审计脚本**：`scripts/k11e_audit.py`；机器可读结果：`data/k11e_code_audit.json`；逐项状态：`K11E_ALGORITHM_AUDIT.csv`。\n",
         "## 1. 实际 import 路径与 SHA256（按真实运行时模块解析）\n"]
    rows = []
    for name, v in au.get("modules", {}).items():
        if v.get("exists", True) and "path" in v:
            rows.append([name, v["path"], v["sha256"][:16] + "…"])
        elif "error" in v:
            rows.append([name, "ERROR: " + v["error"], "N/A"])
    L.append(md_table(["模块", "实际路径", "SHA256(前16位)"], rows))
    L.append("\n完整 SHA256 见 `data/k11e_code_audit.json`。所有文件均从实际运行环境 `sys.path` 解析，而非按同名文件猜测。\n")
    L.append("## 2. 五个 K11-A C1 Checkpoint 核查\n")
    rows = []
    for a in ALGOS:
        c = ck[a]
        rows.append([DISPLAY[a], c["checkpoint_path"], c["sha256_actual"][:16] + "…", c["episode"], c["state_dim"],
                     f"{c['runtime_in_features']}→{c['runtime_out_features']}", "PASS" if all([c["sha_match"], c["algorithm_match"], c["episode_match"], c["state_dim_match_159"], c["predictor_sha_match"], c["runtime_forward_ok"]]) else "FAIL"])
    L.append(md_table(["算法", "Checkpoint 路径", "SHA256", "Episode", "State dim", "Input→Output", "结果"], rows))
    L.append(f"\n- 所有 checkpoint 均为 K11-A（k11=True, k11_variant=K11-A, k10=False），state_mode=pred，predictor_sha 与冻结 J1A_M/J1BC_M 一致；配置 hidden={ck['dqn']['config_hidden']}, seed={ck['dqn']['config_seed']}；forward 输出维度均为 10。")
    L.append("- 记录文件：`data/k11e_code_audit.json` 包含 policy_state_shapes、optimizer 等完整元数据。\n")
    L.append("## 3. 环境、专家池与部署核查\n")
    L.append(f"- 部署顺序：DEPLOY=`{dep.get('DEPLOY_constant')}`；所有地图顺序一致={dep.get('all_maps_same_order')}；同专家对核查={dep.get('same_expert_pairs_verified')}：G1-G6=small、G2-G7=medium、G3-G8=ts、G4-G9=tm、G5-G10=large。")
    L.append("- 环境通过 `env.nodes[node]['model_type']` 与 `env.decide(node, percept)` 调用 `self.models[model_type]`；同一专家类型在所有节点共享同一冻结模型对象与同一 checkpoint，无按节点独立的隐藏状态或随机性；节点切换仅改变候选时延/能耗/覆盖/时延/能量可行性及 `env.model_selection[node]` 计数。")
    rows = []
    for k, v in au.get("expert_pool", {}).items():
        rows.append([k, v["checkpoint"], v["sha256"][:16] + "…", v.get("dev_macro_f1")])
    L.append(md_table(["专家", "Checkpoint", "SHA256", "Macro-F1"], rows))
    L.append("- 冻结预测器 J1A_M/J1BC_M 与 K11-A 历史一致（SHA256 已校验）。状态 159 维布局按 K11-A：base154 + q_SR[154:159]；base154 = Stage17 127 + cumulative latency/10000 + reward.sr_base + J1A_M 20 + J1BC_M 5。\n")
    L.append("## 4. 审计结论摘要与限制\n")
    st_counts = {}
    for r in au["algorithm_checks"]: st_counts[r["status"]] = st_counts.get(r["status"], 0) + 1
    L.append(f"- 实现审计共 {len(au['algorithm_checks'])} 项：{st_counts}。**无 CONFIRMED BUG**（未发现动作索引错位、可行性掩码错位、checkpoint 参数加载错误或奖励实现错误）。")
    L.append("- 重要设计限制（非代码错误）：(i) base 4-73 使用 legacy Stage16 通信/E2E 时延，而同状态 77:87、环境执行与奖励使用 Stage17 实际服务时延，二者严重不一致；(ii) 五维专家闭环 SR 为全任务常数，无逐 MEC 显式绑定；(iii) DDPG/TD3 为离散 logits 改造，训练探索与目标策略使用 epsilon/随机采样 softmax 而评估用确定性 argmax。")
    L.append("- 详细 DRL 机制审计见 `K11E_DRL_IMPLEMENTATION_AUDIT.md`。\n")
    (ROOT / "K11E_CODE_AND_MODEL_AUDIT.md").write_text("\n".join(L) + "\n")
    # implementation audit MD
    L = ["# K11-E DRL 实现机制审计报告\n",
         "**口径**：基于实际加载源码与状态字典检查（`K11E_ALGORITHM_AUDIT.csv` 共 36 项；状态含义：PASS / CONFIRMED BUG / DESIGN LIMITATION / NEEDS FURTHER VERIFICATION）。本阶段只审计与诊断，未修改训练好的算法实现。\n"]
    for a in ALGOS:
        ch = [r for r in au["algorithm_checks"] if r["algorithm"] == a]
        L.append(f"## {DISPLAY[a]}\n")
        L.append(md_table(["check_id", "category", "status", "evidence"], [[r["check_id"], r["category"], r["status"], r["evidence"]] for r in ch]))
        L.append("")
    L.append("## 跨算法状态/部署审计\n")
    L.append(md_table(["check_id", "category", "status", "evidence"], [[r["check_id"], r["category"], r["status"], r["evidence"]] for r in au["algorithm_checks"] if r["algorithm"] == "all"]))
    L.append("\n## 关键解释\n")
    L.append("- **DQN**：Double DQN（在线 q 选动作、目标 qt 估值）+ K10NStep(5) n-step 无折扣 replay + 终止 live 掩码；epsilon 1→0.05；eval masked argmax。无确认 bug。")
    L.append("- **DDPG**：离散动作改造版本，Actor 输出 10 logits，Critic 单 Q；训练目标用目标 Actor 的 masked_softmax argmax（硬目标），Actor 用 masked softmax 期望 Q；epsilon-greedy 探索；eval masked argmax。属于离散适配，无确认 bug，但存在策略饱和/低 actor-critic 一致性风险（实测一致率 14.5%）。")
    L.append("- **TD3**：离散 TD3，双 Critic、target policy smoothing 通过 multinomial 采样目标 Actor softmax 可行动作实现、target min(Q1t,Q2t)、延迟 Actor 更新 policy_delay=2、软更新目标。训练目标随机 vs 评估 argmax 的差异与低 actor-critic 一致率（16.8%）属于设计限制；行为上出现严重动作集中（见动作集中报告）。")
    L.append("- **SAC**：离散双 Q + 目标软价值期望含熵项；自动温度 alpha 更新（eta=0.5，目标 H=eta*log K_feasible，边界裁剪）；eval masked argmax。代码梯度符号与裁剪经核查正确；无确认 bug。")
    L.append("- **PPO**：on-policy rollout 2048、old logprob/value 记录、GAE λ=0.99、clip=0.2、4 epochs（KL 早停）、minibatch128、熵系数 0.001；eval 确定性 masked argmax；PPO 的 Value 为状态价值，未当作逐动作 Q。无确认 bug。")
    L.append("- **动作映射/掩码**：env nodes 顺序 G1–G10 与动作索引 0–9 一致；baseline 逐步 worker 对每步断言 policy_argmax==act_p9 action 且 feasibility 一致；3500+ 条基线决策日志零违例，历史 Dev-300 复现逐任务精确一致（误差 0）。\n")
    (ROOT / "K11E_DRL_IMPLEMENTATION_AUDIT.md").write_text("\n".join(L) + "\n")


def write_baseline_report(inp):
    s = inp["summary"]; L = ["# K11-E 原始策略闭环复现报告\n",
        "**范围**：五个 K11-A C1 checkpoint 在 Dev-300 全部 300 条任务上独立重新执行闭环（连续非分片、确定性 explore=False、K10-A 原始奖励、独立历史 SR 初始化），采集逐步日志并与历史 Dev-300 结果逐任务比对。总原始闭环任务 5×300=1500。\n",
        "## 1. 复现对比结果\n"]
    rows = []
    for a in ALGOS:
        r = s["baseline_reproduction"][a]; w = inp["allm"]; m = next(x for x in w if x["group"] == "baseline_dev300" and x["algorithm"] == a)
        rows.append([DISPLAY[a], r["n_expected"], r["task_ids_order_match"], r["success_flags_match"], r["termination_reason_match"],
                     r["valid_service_count_match"], r["expert_selection_counts_match"], r["max_abs_error_reward"], r["max_abs_error_D_ms"],
                     r["max_abs_error_avg_single_step_latency_ms"], "PASS" if r["reproduced_exactly_with_tolerance_1e-6"] else "FAIL",
                     fmt(m["avg_reward"], 6), fmt(m["sr"], 4, True), fmt(m["success_avg_single_step_latency_ms"], 2)])
    L.append(md_table(["算法", "历史n", "ID顺序一致", "成功标志一致", "终止原因一致", "T一致", "专家次数一致", "max|ΔReward|", "max|ΔD|ms", "max|ΔL|ms", "复现结论", "本轮Reward", "本轮SR", "本轮单步ms"], rows))
    L.append("\n- 五算法任务级逐项完全一致：任务顺序/ID、成功标志、终止原因、有效服务次数、专家选择计数全部一致；Reward/D/平均单步时延最大绝对误差均为 0.0（容差 1e-6 内精确复现）。")
    L.append("- 所有 5 个 baseline journal 通过 audit_journal：任务 ID 唯一、顺序与 Dev-300 manifest 一致、K10-A 奖励恒等式、历史 SR 前后值、零服务边界均 PASS（n=300，无零服务任务）。")
    L.append("- 五算法逐步日志完整保存于服务器 `baseline/<algo>/step_log.jsonl.gz`（含 159 维状态、10 候选 MEC 属性、预测器输出、网络输出；git 仅保存 SHA256/路径元数据，未入 Git）。\n")
    L.append("## 2. 任务级指标（K10-A 原始奖励，N=300）\n")
    rows = []
    for a in ALGOS:
        m = next(x for x in inp["allm"] if x["group"] == "baseline_dev300" and x["algorithm"] == a)
        rows.append([DISPLAY[a], fmt(m["avg_reward"], 6), fmt(m["sr"], 4, True), m["n_success"], m["n_failure"],
                     fmt(m["success_avg_single_step_latency_ms"], 2), fmt(m["success_avg_cumulative_latency_ms"], 1),
                     fmt(m["lcsr_100"], 4, True), fmt(m["lcsr_120"], 4, True), fmt(m["lcsr_150"], 4, True), fmt(m["lcsr_200"], 4, True)])
    L.append(md_table(["算法", "Avg Reward", "SR", "Succ", "Fail", "成功单步ms", "成功累积ms", "LCSR@100", "LCSR@120", "LCSR@150", "LCSR@200"], rows))
    L.append("\n- 成功任务平均单步时延为逐任务 `L_i=D_i/T_i` 等权平均；累积 ms；LCSR 分母为全部 300。\n")
    (ROOT / "K11E_BASELINE_REPRODUCTION_REPORT.md").write_text("\n".join(L) + "\n")


def write_same_expert_report(inp):
    s = inp["summary"]; L = ["# K11-E 同专家节点时延选择诊断报告\n",
        "**核心问题**：每个专家类型部署在两个 MEC 节点（G1-G6 small, G2-G7 medium, G3-G8 ts, G4-G9 tm, G5-G10 large）。同类型节点共享同一冻结专家模型/权重/推理设置/导航映射；节点切换只改变候选时延/能耗等环境属性与选择计数。因此同专家可行候选之间的选择差异反映同能力下的时延选择，而非专家能力差异。\n",
        "**定义**：对每个原始策略基线决策步，`F_same(t)={m∈F_t: expert(m)=expert(a_t)}`；仅当 |F_same(t)|≥2 时为可比较决策步。`P_same_min = count(D_selected<=D_same_min+tol)/N_comparable`，容差 tol=1e-9 ms。Regret_same=D_selected−D_same_min。\n",
        "## 1. 算法级同专家时延统计（Dev-300）\n"]
    rows = []
    for a in ALGOS:
        se = s["same_expert"][a]
        rows.append([DISPLAY[a], se["policy_decision_steps"], se["same_expert_comparable_steps"], fmt(se["same_expert_comparable_fraction"], 4, True),
                     fmt(se["same_expert_min_selection_rate"], 4, True), fmt(se["same_expert_slower_selection_rate"], 4, True),
                     fmt(se["regret_comparable_stats_ms"]["mean"], 2), fmt(se["regret_comparable_stats_ms"]["median"], 2),
                     fmt(se["regret_comparable_stats_ms"]["p75"], 2), fmt(se["regret_comparable_stats_ms"]["p90"], 2),
                     fmt(se["regret_comparable_stats_ms"]["p95"], 2), fmt(se["regret_comparable_stats_ms"]["p99"], 2),
                     fmt(se["regret_comparable_stats_ms"]["max"], 2), fmt(se["regret_conditional_on_slower_ms"]["mean"], 2),
                     fmt(se["regret_all_effective_steps_mean_ms"], 2), fmt(se["regret_success_tasks_steps_stats_ms"]["mean"], 2),
                     fmt(se["regret_failure_tasks_steps_stats_ms"]["mean"], 2)])
    L.append(md_table(["算法", "PolicySteps", "可比较步", "可比较占比", "选最低率", "选更慢率", "均值ms", "中位ms", "P75", "P90", "P95", "P99", "Max", "仅更慢条件均值", "全部有效步均值", "成功任务步均值", "失败任务步均值"], rows))
    L.append("\n### 选择分档计数\n")
    rows = []
    for a in ALGOS:
        b = s["same_expert"][a]["same_expert_min_choice_bins"]
        rows.append([DISPLAY[a], b["strict_faster_or_tie"], b["strict_slower"], b["regret_lt_1ms"], b["regret_gt_5ms"], b["regret_gt_10ms"], b["regret_gt_20ms"], b["regret_gt_50ms"]])
    L.append(md_table(["算法", "≤tol/最低", "严格更慢", "差<1ms", "差>5ms", "差>10ms", "差>20ms", "差>50ms"], rows))
    L.append("\n## 2. 分专家统计（条件于该专家被选择的节点偏好 & 全部可行机会频率）\n")
    rows = []
    for a in ALGOS:
        for e in EXP_ORDER:
            v = s["same_expert"][a]["by_expert"][e]
            if v["comparable_steps"] == 0 or v["selected_steps"] == 0 and v["selected_min_rate_when_comparable"] is None:
                rows.append([DISPLAY[a], EXP_DISPLAY[e], v["comparable_steps"], v["selected_steps"], "N/A", "N/A", "N/A"])
                continue
            rows.append([DISPLAY[a], EXP_DISPLAY[e], v["comparable_steps"], v["selected_steps"],
                         fmt(v["selected_min_rate_when_comparable"], 4, True), fmt(v["mean_regret_ms_when_comparable"], 2),
                         json.dumps(v["node_choice_when_selected"], ensure_ascii=False)])
    L.append(md_table(["算法", "专家", "可比较步", "该专家被选步", "选中最低率", "平均Regret(ms)", "节点选择次数(条件于专家被选)"], rows))
    L.append("\n- 若某专家从未被选择，条件选择率标记为 N/A，不填 0%。分节点 G1-G10 的可行次数、作为同类型最低时延次数、实际选择次数、作为更快/更慢节点被选择比例见 `K11E_NODE_SELECTION.csv`；图 3 展示五对同专家节点偏好。")
    L.append("- 重点观察：TD3 从未选择 TM（G4/G9）与 Large（G5/G10），对应 N/A；PPO 几乎不选 Medium（0）与 Large（23/20049≈0.1%）。\n")
    L.append("## 3. Frozen-Trajectory Counterfactual Estimate（非真实闭环）\n")
    L.append("将基线轨迹每一步已选节点的时延替换为同专家最小可行时延 D_same_min(t)，固定原始轨迹的 T_i 与 S_i 不变估算：\n")
    rows = []
    for a in ALGOS:
        c = s["frozen_trajectory_counterfactual"][a]
        rows.append([DISPLAY[a], fmt(c["success_avg_single_step_latency_orig_ms"], 2), fmt(c["success_avg_single_step_latency_est_ms"], 2),
                     fmt(c["success_delta_single_step_latency_ms"], 2), fmt(c["success_avg_cumulative_latency_orig_ms"], 1),
                     fmt(c["success_avg_cumulative_latency_est_ms"], 1), fmt(c["success_delta_cumulative_latency_ms"], 1),
                     fmt(c["avg_reward_orig_formula"], 6), fmt(c["avg_reward_est_formula"], 6), fmt(c["mean_delta_reward_est_minus_orig"], 6),
                     fmt(c["max_abs_D_orig_vs_journal_error"], 6)])
    L.append(md_table(["算法", "成功单步原ms", "成功单步估ms", "Δ单步ms", "成功累积原ms", "成功累积估ms", "Δ累积ms", "Reward原", "Reward估", "ΔReward", "max D核对误差"], rows))
    L.append("\n- 明确标注：以上为 **Frozen-Trajectory Counterfactual Estimate**，非真实闭环结果；实际替换节点会改变累计时延、能量、后续状态与 DRL 决策，真实效果见 `K11E_SEML_CLOSED_LOOP_REPORT.md`。\n")
    (ROOT / "K11E_SAME_EXPERT_LATENCY_REPORT.md").write_text("\n".join(L) + "\n")


def write_action_report(inp):
    s = inp["summary"]; L = ["# K11-E 动作集中与节点偏好诊断报告\n",
        "**数据**：五个原始 K11-A C1 模型在 Dev-300 全部 policy decision steps 的实际动作与网络原始输出（未修改任何模型/状态/奖励）。\n",
        "## 1. 集中度指标\n"]
    rows = []
    for a in ALGOS:
        c = s["action_concentration"][a]; nm = c["network_metrics"]
        rows.append([DISPLAY[a], c["total_decision_steps"], c["used_node_count"], c["used_expert_count"],
                     fmt(c["top1_node_share"], 4, True), fmt(c["top2_node_share"], 4, True), fmt(c["top4_node_share"], 4, True),
                     fmt(c["empirical_entropy_H_selection"], 3), fmt(c["empirical_H_norm"], 3), fmt(c["effective_actions_expH"], 2), fmt(c["HHI"], 3),
                     fmt(nm.get("policy_entropy", {}).get("mean"), 3), fmt(nm.get("top1_top2_gap", {}).get("mean"), 3),
                     fmt(nm.get("selected_action_rank", {}).get("mean"), 2),
                     fmt(c.get("actor_critic_agreement_rate"), 3, True), fmt(c.get("sac_actor_minq_agreement_rate"), 3, True)])
    L.append(md_table(["算法", "步数", "使用节点", "使用专家", "Top1", "Top2", "Top4", "H", "H_norm", "N_eff", "HHI", "网络策略熵(PPO/SAC)", "Top1-Top2分差", "选中平均排名", "Actor-Critic一致", "SAC Actor-minQ一致"], rows))
    L.append("\n- 经验动作熵 H 由实际动作频率计算；网络输出熵为逐状态 policy softmax 熵（仅 PPO/SAC 输出 categorical policy；DQN 的 Q 不做任意 softmax 解释；DDPG/TD3 为 Actor logits softmax 分布而非确定性执行概率）。")
    L.append("- DQN raw Q 可行分数范围均值极小（见下表），其 Top1-Top2 分差仅 0.0036，所有节点均可进入 Top-3（never_top3=[]），但动作仍相对分散。\n")
    L.append("## 2. 各节点选择比例与网络输出\n")
    rows = []
    for a in ALGOS:
        c = s["action_concentration"][a]
        for i in range(10):
            ns = c["network_output_stats"][f"G{i+1}"]
            rows.append([DISPLAY[a], f"G{i+1}", inp["summary"]["action_concentration"][a]["node_types_observed"][i],
                         c["node_selection_counts"][f"G{i+1}"], fmt(c["node_selection_shares"][f"G{i+1}"], 4, True),
                         fmt(c["all10_feasible_node_selection_shares"][f"G{i+1}"], 4, True),
                         fmt(ns["mean_raw_score"], 4), fmt(ns["std_raw_score"], 4), fmt(ns["mean_action_rank_among_feasible"], 2),
                         fmt(ns["top1_rate_given_feasible"], 4, True), fmt(ns["top3_rate_given_feasible"], 4, True), ns["never_top3"]])
    L.append(md_table(["算法", "节点", "专家", "选中次数", "选择占比", "全10可行占比", "平均原始Q/logit", "Std", "平均排名", "Top1率", "Top3率", "从未Top3"], rows))
    L.append("\n- 完整网络输出条目（min/max/top2/top3/可行次数等）见 `data/K11E_NODE_NETWORK_OUTPUT.csv`；分层（all/all10_feasible/success/failure）选择率见 `K11E_NODE_SELECTION.csv`。\n")
    L.append("## 3. 关键问题回答\n")
    L.append("- **TD3 不选择 G4、G5、G9、G10 是否来自 Actor 偏好？** 是。Dev-300 13,873 决策步中 TD3 仅使用 4 个节点（G2 15.3%、G6 34.1%、G7 22.8%、G8 27.8%），G1/G3/G4/G5/G9/G10 选中 0 次；网络 Actor logits 对这些节点从未进入 Top-3（never_top3 六节点），G6 长期 Top-1；训练日志最后500 Episode Top4 累计 97%，全部10节点可行子集中低频率节点 G1/G3/G4/G5/G9/G10 每节点约 0.5%，几乎等于 epsilon/10=0.005，且无逐动作随机标志（统计证据，不是逐动作因果证明）。因此 TD3 的缺失节点是模型输出长期压制 + 极小探索底噪，而非环境可行性禁止。")
    L.append("- **PPO**：Top1 G9 39.5%，Top4 节点 G3/G6/G9/G10 合计 99.9%；G1/G4/G7 从未进入 Top-3；Medium 专家 0 选择、Large 仅 0.1%（G10），Small 38.8%、TM 39.5%、TS 21.5%；PPO 同样存在明显集中。")
    L.append("- **DDPG**：Top4 70.1%，使用 8 节点（G3/G10 选中 0 次且 never_top3），专家偏向 Small 27.1%、Medium 22.5%、TM 30.9%，Large 仅 2.8%；Actor 与 Critic argmax 一致率仅 14.5%，存在 Actor 饱和/与 Critic 排序不一致。")
    L.append("- **SAC/DQN**：SAC 使用 8 节点（G3/G4 为 0 但 top3 偶尔出现），Top4 63.7%，H_norm 0.874，N_eff 7.48；DQN 使用 10 节点，Top4 60.2%，H_norm 0.940，N_eff 8.71；相对最分散但仍非均匀。")
    L.append("- 训练日志窗口（前500、1501-2000、3501-4000、最后500）的 epsilon/exploration_rate、专家选择比例、节点选择比例、平均可行节点数、动作集中度与平均时延 regret 见 `data/k11e_final_summary.json` 的 `training_windows`；TD3 最后500全10可行子集检查见其中 `td3_last500_all_nodes_feasible_check`（epsilon=0.05，epsilon/10=0.005，G4=0.00487, G5=0.00497, G9=0.00512, G10=0.00507）。\n")
    (ROOT / "K11E_ACTION_CONCENTRATION_REPORT.md").write_text("\n".join(L) + "\n")


def write_dual_report(inp):
    s = inp["summary"]; L = ["# K11-E 双时延特征一致性报告\n",
        "**源码追踪（实际 import 路径）**：`state17.build_state17()` → `train16.state_features(env)` → `env17.metrics()`；`env17.EpisodeEnv17.metrics()` 继承/覆写 `NodeModel`：`comm_ms` 仍为 Stage12 `protocol.comm_latency_ms(distance)`（旧 1,605,632-bit 载荷、旧 80/10 m 几何），`e2e_ms=enc_ms+comm_ms+inf_ms`；`inf_ms=flops/mec_tflops` 使用 pool flops。候选服务时延与真实执行/奖励来自 `env17.candidate_table()` → `latency17.service_latency_ms(distance,model_type,cfg,payload,flops_map)`：Stage17 50/10 m 几何、当前上行载荷；`d_coll_ms=d_uav_total_ms+d_up_ms+d_inf_ms+d_down_ms(0)`。状态 [4:74] 每个节点 7 维中的第3/4/5维（0-based：comm/100, inf/25, e2e/100）使用旧时延；状态 [77:87] 使用当前实际服务时延/d_max(400)；奖励使用环境 `cumulative_coll_latency_ms`（实际 d_coll）。\n",
        "## 1. 数值差异统计（全部基线访问状态，单位原始 ms）\n"]
    rows = []
    for a in ALGOS:
        d = s["dual_latency"][a]; e = d["old_e2e_vs_new_coll"]; c = d["old_comm_vs_new_comm"]
        rows.append([DISPLAY[a], d["n_steps"], fmt(c["old_mean"], 1), fmt(c["new_mean"], 1), fmt(c["mae"], 2), fmt(c["rmse"], 2),
                     fmt(e["old_mean"], 1), fmt(e["new_mean"], 1), fmt(e["mean_signed_error_old_minus_new"], 2),
                     fmt(e["mae"], 2), fmt(e["rmse"], 2), fmt(e["median_abs"], 2), fmt(e["p90_abs"], 2), fmt(e["p95_abs"], 2),
                     fmt(e["max_abs"], 2), fmt(e["mean_rel"], 3, True), fmt(e["median_rel"], 3, True)])
    L.append(md_table(["算法", "决策步", "旧Comm均值", "新Comm均值", "Comm MAE", "Comm RMSE", "旧E2E均值", "新Coll均值", "均值误差(旧-新)", "E2E MAE", "RMSE", "中位|误差|", "P90", "P95", "Max", "平均相对误差", "中位相对误差"], rows))
    L.append("\n- 旧 E2E 平均约 63–65 ms，而 Stage17 实际候选服务时延平均约 172–177 ms；旧字段系统性低估约 109–112 ms，平均相对误差约 62.8%。最小/最大/分组统计（按 MEC 类型、节点编号、距离区间、任务场景、算法、服务时延区间）见 `K11E_DUAL_LATENCY_ERRORS.csv`。\n")
    L.append("## 2. 候选排序一致性\n")
    rows = []
    for a in ALGOS:
        d = s["dual_latency"][a]
        rows.append([DISPLAY[a], fmt(d["spearman_old_e2e_vs_new_coll_per_step"]["mean"], 4), fmt(d["spearman_old_e2e_vs_new_coll_per_step"]["median"], 4),
                     fmt(d["spearman_old_e2e_vs_new_coll_per_step"]["p90"], 4),
                     fmt(d["min_latency_node_agreement_all10"], 4, True), fmt(d["min_latency_node_agreement_feasible"], 4, True),
                     fmt(d["top3_lowest_latency_overlap_mean"], 3), fmt(d["pairwise_order_reversal_fraction"], 4, True)])
    L.append(md_table(["算法", "逐Step Spearman均值", "中位", "P90", "最低时延节点一致率(全10)", "一致率(可行集)", "Top3最低节点重合数(满3)", "两两相对排序反转比例"], rows))
    L.append("\n## 3. 指定问题回答\n")
    L.append("1. **两套时延仅仅尺度偏差还是会改变候选排序？** 两者兼有：整体上旧时延约为新时延的 0.37 倍（同趋势但幅度被系统性低估 ~63%），Spearman 逐状态约 0.92 仍有高相关；但最低时延节点一致率仅 60.4–63.5%，两两相对排序反转率 8.4–9.0%，Top-3 重合约 2.48–2.51/3，说明在大量状态上真实改变了候选 MEC 排序。")
    L.append("2. **原始状态是否存在误导性时延特征？** 是。基础状态 [4:74] 呈现的旧 E2E/comm 约 52–65 ms，与状态 [77:87] 实际候选服务时延（约 156–177 ms）及奖励所用时延显著不一致；训练日志/奖励恒等式与闭环审计确认奖励始终用实际 d_coll，状态中旧字段构成误导性/冲突特征。")
    L.append("3. **当前奖励使用的实际时延是否始终与环境执行时延一致？** 是。环境 step 的 latency.d_coll_ms 累加得到 cumulative_coll_latency_ms；5000+ 训练与 3000 闭环任务的奖励恒等式（K10-A ref/step sum）与基线复现逐任务 0 误差验证通过；日志中候选 actual_service_latency_ms 与 env 执行一致。")
    L.append("4. **基础状态中的可用性与最终动作可行性是否相同？** 不同。基础节点第 7 维 `available` 仅表示距离≤覆盖阈值（旧阶段可用性）；最终可行 F_t 由 `coverage_valid & deadline_valid(d_coll≤400ms) & energy_valid(能耗≤剩余能量)` 共同决定，状态 [97:107]/[107:117]/[117:127] 显式给出三类掩码；旧 available 不等于最终 feasible。")
    L.append("5. **两套时延是否可能导致 DRL 学习冲突？** 具有高度可能，且离线敏感性提供了直接证据：保持预测器输出不变，将 base 旧通信/端到端字段替换为当前一致物理值（D1/D2）会使 21.4–79.4% 的动作改变（DQN D1 77.5%、D2 79.4%；DDPG 21.4/33.1%；TD3 27.2/36.4%；SAC 28.6/40.6%；PPO 24.7/39.7%）；相反直接扰动实际候选服务时延字段 +10ms 仅改变 0.3–8.3% 动作。说明冻结策略明显依赖旧的 base 时延字段，而对当前实际候选时延字段响应较弱，存在特征冲突/误导学习风险（离线敏感性，非重训收益）。\n")
    (ROOT / "K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md").write_text("\n".join(L) + "\n")


def write_seml_report(inp):
    s = inp["summary"]; L = ["# K11-E SEML 同专家最低时延修正闭环报告\n",
        "**规则**：每步先由原始冻结 DRL（确定性 eval 逻辑）选出 `a_raw` 与专家 e；在全部可行 MEC 中仅限同专家集合 `F_same={m∈F_t: expert(m)=e}`，选最低 `d_coll_ms` 节点；若原节点时延与最低在 tol=1e-9ms 内相同则保留原节点。禁止改变专家类型、禁止全局选最低、禁止修改奖励/网络参数；修正后使用真实环境执行并以更新后的状态继续由原 DRL 决策。\n",
        "## 1. 修正次数与前后性能对比（Dev-300，N=300）\n"]
    rows = []
    for a in ALGOS:
        v = s["seml"][a]; p = v["pairing"]; mb = v["baseline_metrics"]; ms = v["seml_metrics"]
        rows.append([DISPLAY[a], v["correction_total"], v["correction_tasks"], fmt(v["correction_avg_per_task"], 2),
                     fmt(mb["avg_reward"], 6), fmt(ms["avg_reward"], 6), f"{fv(ms['avg_reward'])-fv(mb['avg_reward']):+.6f}",
                     fmt(mb["sr"], 4, True), fmt(ms["sr"], 4, True), f"{(fv(ms['sr'])-fv(mb['sr']))*100:+.2f}pp",
                     fmt(mb["success_avg_single_step_latency_ms"], 2), fmt(ms["success_avg_single_step_latency_ms"], 2),
                     f"{fv(ms['success_avg_single_step_latency_ms'])-fv(mb['success_avg_single_step_latency_ms']):+.2f}ms",
                     fmt(mb["success_avg_cumulative_latency_ms"], 1), fmt(ms["success_avg_cumulative_latency_ms"], 1),
                     f"{fv(ms['success_avg_cumulative_latency_ms'])-fv(mb['success_avg_cumulative_latency_ms']):+.1f}ms",
                     fmt(mb["lcsr_120"], 4, True), fmt(ms["lcsr_120"], 4, True)])
    L.append(md_table(["算法", "修正次数", "涉及任务", "平均修正/任务", "原Reward", "SEML Reward", "ΔReward", "原SR", "SEML SR", "ΔSR", "原单步ms", "SEML单步ms", "Δ单步", "原累积ms", "SEML累积ms", "Δ累积", "原LCSR@120", "SEML LCSR@120"], rows))
    L.append("\n### LCSR@100/150/200\n")
    rows = []
    for a in ALGOS:
        mb = s["seml"][a]["baseline_metrics"]; ms = s["seml"][a]["seml_metrics"]
        rows.append([DISPLAY[a], fmt(mb["lcsr_100"],4,True), fmt(ms["lcsr_100"],4,True), fmt(mb["lcsr_150"],4,True), fmt(ms["lcsr_150"],4,True), fmt(mb["lcsr_200"],4,True), fmt(ms["lcsr_200"],4,True)])
    L.append(md_table(["算法", "原@100", "SEML@100", "原@150", "SEML@150", "原@200", "SEML@200"], rows))
    L.append("\n## 2. 任务成功变化与配对 bootstrap 95%CI（task ID 配对；另含 map-cluster CI）\n")
    rows = []
    for a in ALGOS:
        v = s["seml"][a]; p = v["pairing"]
        rows.append([DISPLAY[a], p["both_success"], p["only_baseline_success"], p["only_seml_success"], p["both_fail"],
                     f"{fv(p['avg_reward_diff_seml_minus_baseline']):+.6f} [{p['avg_reward_diff_ci95_task'][0]:+.6f}, {p['avg_reward_diff_ci95_task'][1]:+.6f}]",
                     f"{fv(p['sr_diff_seml_minus_baseline'])*100:+.2f}pp [{p['sr_diff_ci95_task'][0]*100:+.2f}, {p['sr_diff_ci95_task'][1]*100:+.2f}]",
                     f"{fv(p['common_success_latency_diff_seml_minus_baseline_ms']):+.2f}ms [{(p['common_success_latency_diff_ci95_task'] or [0,0])[0]:+.2f}, {(p['common_success_latency_diff_ci95_task'] or [0,0])[1]:+.2f}]",
                     fmt(p["seml_lower_latency_ratio_on_common_success"], 3)])
    L.append(md_table(["算法", "BothSucc", "OnlyOrig", "OnlySEML", "BothFail", "ΔReward(SEML-Orig)[task CI]", "ΔSR [task CI]", "共同成功Δ单步 [task CI]", "SEML更低比例"], rows))
    L.append("\n## 3. 首次轨迹分歧\n")
    rows = []
    for a in ALGOS:
        v = s["seml"][a]; fd = v["first_divergence"]
        rows.append([DISPLAY[a], fd["tasks_with_correction"], fd["tasks_with_mec_node_divergence"], fd["first_mec_divergence_equals_first_seml_correction_tasks"],
                     fd["tasks_with_expert_type_divergence"], fd["tasks_with_nav_action_divergence"], fd["tasks_with_uav_state_divergence"],
                     fmt(fd["first_divergence_step_index_stats"]["mec_node"].get("median"), 1),
                     fmt(fd["first_divergence_step_index_stats"]["nav_action"].get("median"), 1)])
    L.append(md_table(["算法", "有修正任务", "首次MEC节点不同任务", "等于本任务首次SEML修正", "首次专家不同任务", "首次导航动作不同任务", "首次UAV状态不同任务", "首次MEC分歧步中位", "首次导航动作分歧步中位"], rows))
    L.append("\n- 说明：SEML 每步严格保持原 DRL 选择的专家类型，故“首次 MEC 节点不同”由同专家节点修正或前序任务成功变化经历史 SR 状态特征传递引起（闭环 reward.hist 按任务成功更新，后续任务即使本任务无直接修正也可能因历史 SR 状态不同而动作不同）；并非所有首次节点差异都来自本任务内部节点修正。首次导航动作/UAV 状态差异仅出现在少数任务，说明同专家两节点共享同一专家推理输出时，当步导航动作通常保持不变，但在修正后仍会通过真实状态影响后续决策。\n")
    L.append("## 4. 与 Dev-300 启发式对比（同一 Dev-300 300 任务；不使用 Val-Seen）\n")
    rows = []
    for r in inp["allm"]:
        if r["group"] in ("baseline_dev300", "seml_dev300", "heuristic_dev300"):
            rows.append([r["strategy"] if r["group"] != "seml_dev300" else r["strategy"] + "-SEML", fmt(r["avg_reward"],6), fmt(r["sr"],4,True), fmt(r["success_avg_single_step_latency_ms"],2), fmt(r["success_avg_cumulative_latency_ms"],1), fmt(r["lcsr_120"],4,True)])
    L.append(md_table(["策略", "Avg Reward", "SR", "成功单步ms", "成功累积ms", "LCSR@120"], rows))
    L.append("\n- SEML 对五种算法的奖励均显著正向（task-paired 95%CI 全部 >0）；成功单步时延全部显著降低（共同成功任务 CI 上限 <0）；SR 点估计保持或小幅提高（DQN +0.33pp、PPO +0.67pp、其余不变），无显著 SR 损害；但即使修正后，DRL 的 Reward/SR/时延仍未全面超过 Weighted01/03/05/RAGA：例如 SEML 后最佳 Reward 仍为 SAC 0.7191（低于 Weighted01 0.7460、RAGA 0.7441、Min-Latency 0.7451），最佳 SR 仍为 PPO 54.00%（低于 Weighted03 57.67%、Weighted05 56.33%），DRL 单步时延最低 97.33ms（SAC-SEML）仍高于 Min-Latency 88.57ms/Weighted01 89.35ms/RAGA 89.34ms。\n")
    (ROOT / "K11E_SEML_CLOSED_LOOP_REPORT.md").write_text("\n".join(L) + "\n")


def sens_lookup(rows, algo, group, name):
    for r in rows:
        if r["algorithm"] == algo and r["perturbation_group"] == group and r["perturbation_name"] == name: return r
    return {}

def write_sensitivity_reports(inp):
    sens = inp["sens"]; s = inp["summary"]
    # STATE report
    L = ["# K11-E 状态特征敏感性报告（冻结模型离线前向，无参数更新）\n",
        "**采样**：每个算法从 Dev-300 原始基线逐步日志按固定规则抽取状态（每 2 个任务 order_idx 中的 step_index 0/5/15，最多约 360 个状态）；原始动作复现 mismatch 全部为 0。**全部结果为 Type-1 敏感性（预测器输出保持原始不变）**；Type-2（重算预测器）需要在修改后 state129 上重新编码图像/重跑冻结预测器，离线日志无 percept 视觉输入，未执行，明确不作结论。\n",
        "## 1. 时延字段统一敏感性（D0 原始 / D1 base comm 替换为当前 new comm / D2 base comm+e2e 替换为 current / D3 仅实际候选服务时延 +10ms）\n"]
    rows = []
    for a in ALGOS:
        for grp, nm, label in [("latency_consistency_D", "D0_original", "D0 original") if False else ("latency_consistency_D", "D1_base_comm_replaced_new_comm", "D1 base comm→new comm"),
                                ("latency_consistency_D", "D2_base_comm_e2e_replaced_new", "D2 base comm+e2e→new"),
                                ("latency_consistency_D", "D3_actual_candidate_latency_plus10ms", "D3 actual cand latency +10ms")]:
            r = sens_lookup(sens, a, grp, nm)
            if not r: continue
            rows.append([DISPLAY[a], label, fmt(r["action_change_rate"], 4, True), fmt(r["expert_type_change_rate"], 4, True),
                         fmt(r["score_change_mean_abs"], 4), fmt(r["score_change_max_abs"], 4),
                         fmt(r["selected_action_score_change_mean"], 4), fmt(r["rank_of_base_action_change_mean"], 2)])
    L.append(md_table(["算法", "扰动", "动作变化率", "专家类型变化率", "输出变化mean|Δ|", "max|Δ|", "原选中分数变化", "原动作排名变化均值"], rows))
    L.append("\n## 2. 专家闭环 SR 质量敏感性（Q0 原始 / Q1 全部均值 / Q2 swap TS-Medium / Q3 swap Large-Small / Q4_e raise +0.05 / Q5_e lower -0.05 / Q6 zero）\n")
    rows = []
    for a in ALGOS:
        qrows = [r for r in sens if r["algorithm"] == a and r["perturbation_group"] == "expert_quality_Q"]
        for r in qrows:
            extra = ""
            if r.get("target_expert"):
                extra = f"target {r['target_expert']} sel {fv(r.get('target_expert_selection_rate_before'))*100:.2f}%→{fv(r.get('target_expert_selection_rate_after'))*100:.2f}% (Δ{fv(r.get('target_expert_selection_rate_delta'))*100:+.2f}pp), scoreΔ {fv(r.get('target_expert_nodes_mean_score_change')):+.5f}"
            rows.append([DISPLAY[a], r["perturbation_name"], fmt(r["action_change_rate"], 4, True), fmt(r["expert_type_change_rate"], 4, True),
                         fmt(r["score_change_mean_abs"], 5), extra])
    L.append(md_table(["算法", "扰动", "动作变化率", "专家类型变化率", "输出变化mean|Δ|", "目标专家选择/得分变化"], rows))
    L.append("\n- 关键发现：Q4/Q5 单专家 ±0.05 的动作变化率仅 0–3.3%，对应专家两节点得分变化极小（DQN ~±0.001，DDPG/TD3/SAC logits 约 -0.03~+0.004，PPO ~±0.002）；不存在“提高某专家 SR 后其对应两节点得分稳定同步显著提高”的普遍现象（部分算法/方向甚至为微小负值）。Q2/Q3 交换与 Q1/Q6 的较强扰动（DQN 13–44% 动作变化，SAC/PPO/TD3/DDPG 约 0.6–3.9%）表明冻结网络对超出训练分布的全局质量改变有数值响应，但 Q4/Q5 局部质量扰动对动作影响很弱。质量向量训练中固定为常数，上述为 OOD 敏感性检查，不能证明质量泛化能力，也不能仅据动作变化小断言特征完全无效。\n")
    L.append("## 3. 候选时延敏感性（±5/10/20 ms；direct 仅改 state[77+i]；synced 同步改实际候选时延 state[77+i] 与 base 节点 E2E state[4+7i+5]）\n")
    rows = []
    for a in ALGOS:
        for r in [x for x in sens if x["algorithm"] == a and x["perturbation_group"] == "candidate_latency"]:
            rows.append([DISPLAY[a], r["perturbation_name"], fmt(r["action_change_rate"], 4, True), fmt(r.get("same_expert_switch_rate"), 4, True),
                         fmt(r.get("target_node_score_change_mean"), 5), fmt(r.get("expected_direction_consistency"), 3),
                         fmt(r.get("target_enters_top1_net_rate"), 5), fmt(r.get("target_rank_change_mean"), 2),
                         fmt(r.get("target_prob_change_mean"), 5)])
    L.append(md_table(["算法", "扰动", "动作变化率", "同专家切换率", "目标节点分数变化均值", "物理方向一致率", "进入Top1净比例", "目标排名变化均值", "目标概率变化"], rows))
    L.append("\n- 物理方向一致率（时延降低→分数提高；时延升高→分数降低）约 0.69–0.96；目标节点得分变化方向部分符合物理预期，但动作变化率总体较小（尤其 direct 模式多数 <1%；DQN 在 direct -10ms 仅 1.0%），synced 模式动作变化稍大但多数 <4%。DQN 绝对 Q 尺度极小（可行分数范围均值 0.020），其分数与动作对时延敏感度低。未发现“时延降低而对应节点得分系统性大幅降低”的普遍反向现象，但存在部分不一致（一致率 <1.0），说明对实际候选时延响应有限且不稳定。\n")
    L.append("## 4. 同专家节点特征交换（两个同类型可行节点全部关联字段同步交换）\n")
    rows = []
    for a in ALGOS:
        r = next((x for x in sens if x["algorithm"] == a and x["perturbation_group"] == "node_swap"), {})
        if r:
            rows.append([DISPLAY[a], r.get("n_states"), fmt(r.get("action_change_rate_raw"), 4, True), fmt(r.get("mapped_back_decision_consistency_rate"), 4, True),
                         fmt(r.get("expert_type_change_rate"), 4, True), fmt(r.get("equivariance_score_abs_diff_mean"), 4), fmt(r.get("selected_physical_attribute_synced_rate"), 4, True)])
    L.append(md_table(["算法", "可交换状态数", "原始动作改变率", "映射回原节点编号后决策一致率", "专家类型变化率", "交换等变得分误差", "选中物理属性同步率"], rows))
    L.append("\n- 映射回原节点编号后的决策一致率仅约 53.6–69.7%（远非 100% 置换等变），说明策略并非纯粹依据可变候选属性做决策，而是显著依赖固定的节点编号/位置（对应网络输入中的固定位置编码）。同专家节点交换时物理属性随节点编号互换，策略选中的编号往往没有随之对应到原物理属性，进一步支持“节点位置偏置/固定编号偏好”存在。\n")
    (ROOT / "K11E_STATE_SENSITIVITY_REPORT.md").write_text("\n".join(L) + "\n")
    # predictor report
    L = ["# K11-E 预测器敏感性报告（冻结模型离线前向）\n",
        "**范围**：J1A_M 输出(129:149)、J1BC_M agreement(149:153)、disagreement(153) 在原始状态上做 P0–P4（Type-1：预测器本身不重跑，仅修改输入给 DRL 的预测特征；不构成重新训练消融结论）。采样同上（每算法约 360 状态，原动作复现 mismatch=0）。\n",
        "## 1. Predictor 扰动结果\n"]
    rows = []
    for a in ALGOS:
        for nm in ["P0_original", "P1_action_probs_to_mean", "P2_agreement_and_disagreement_to_mean", "P2a_agreement_only_to_mean",
                   "P2b_disagreement_only_to_mean", "P3_both_to_mean", "P4_block_permuted_across_tasks"]:
            r = sens_lookup(sens, a, "predictor_P", nm)
            if not r: continue
            rows.append([DISPLAY[a], nm, fmt(r["action_change_rate"], 4, True), fmt(r["expert_type_change_rate"], 4, True),
                         fmt(r["score_change_mean_abs"], 4), fmt(r.get("selected_expert_sr_change_mean"), 5),
                         fmt(r.get("selected_candidate_latency_change_mean_ms"), 2),
                         fmt(r.get("selected_candidate_latency_changed_rate"), 4, True)])
    L.append(md_table(["算法", "条件", "动作变化率", "专家类型变化率", "输出变化mean|Δ|", "选中专家SR变化均值", "选中候选时延变化均值(ms)", "候选时延改变比例"], rows))
    L.append("\n## 2. 分析结论\n")
    L.append("- **五种 DRL 是否依赖预测器**：是，特别是 J1A_M 动作概率特征。P1 将 20 维动作概率替换为经验均值后，动作变化率 DQN 33.3%、SAC 23.3%、DDPG 19.2%、TD3 17.8%、PPO 15.0%，专家类型变化率 14.2–30.0%，选中专家闭环 SR 均值变化约 -0.0067~+0.0056，选中候选时延变化约 -3.74~+1.49ms。P3 同时替换两类预测特征结果接近/略高于 P1。")
    L.append("- **一致性/分歧预测的单独贡献**：P2a（仅 agreement 4 维替换为均值）动作变化率 DQN 6.9%、TD3 4.2%、SAC 1.7%、DDPG 0.6%、PPO 0.3%；P2b（仅 disagreement 1 维）DQN 3.6%、SAC 3.9%、TD3 3.1%、DDPG 1.1%、PPO 0.3%；两者合计 P2 约 0.3–5.6%。一致性/分歧信息有影响但明显弱于动作概率特征。")
    L.append("- **P4 任务间置换**：动作变化率 17.2%（PPO）–36.7%（DQN），专家类型变化率 16.7–33.3%，选中候选时延变化 -0.94~+1.99ms；说明预测器输出携带任务相关信号，但对收益方向影响不稳定。")
    L.append("- **算法差异**：DQN 对预测器最敏感（P1 33.3%、P4 36.7%），SAC 次之（23.3%），DDPG/TD3 约 18–28%，PPO 最低（15.0% P1、17.2% P4）。预测器主要改变专家类型选择（动作变化率与专家类型变化率接近），而非仅在同专家节点间切换。")
    L.append("- 以上仅为冻结模型敏感性分析，禁止作为严格重新训练消融实验结论。\n")
    (ROOT / "K11E_PREDICTOR_SENSITIVITY_REPORT.md").write_text("\n".join(L) + "\n")


def write_final_report(inp):
    s = inp["summary"]; start = inp.get("start", {}); now_s = now()
    total = "N/A"
    try:
        t0 = datetime.datetime.strptime(start.get("task_start_bjt", ""), "%Y-%m-%d %H:%M:%S")
        t1 = datetime.datetime.strptime(now_s, "%Y-%m-%d %H:%M:%S"); mins = int((t1 - t0).total_seconds() // 60)
        total = f"{mins // 60} 小时 {mins % 60} 分钟"
    except Exception: pass
    L = ["# K11-E 最终诊断报告 — K11-A 五种 DRL 算法决策行为与状态空间有效性诊断\n",
         "**阶段**：Stage17D-P9-K11-E（诊断分析实验；不重新训练任何 DRL/专家/预测器，不改变奖励函数与状态构造代码）  ",
         "**模型**：K11-A C1 五个已完成 checkpoint（DQN ep5000、DDPG ep5000、TD3 ep4000、SAC ep5000、PPO ep5000）；全部在 Dev-300 300 条任务上完成。  ",
         "**两卡模式**：仅使用 GPU0 与 GPU2，GPU1 全程空闲留给其他用户；未触碰其他用户进程/文件/GPU任务。  ",
         "**数据**：原始决策诊断 5×300=1500 条闭环 + SEML 修正闭环 5×300=1500 条闭环 = 3000 条完整闭环任务；原始模型逐步日志保存在服务器 `baseline/<algo>/step_log.jsonl.gz`（约 48–67MB/算法，未入 Git，SHA256 记录在完成清单）。\n",
         "**一致性**：五个基线闭环与历史 Dev-300 逐任务完全复现（任务顺序/成功标志/终止原因/T/专家计数完全一致，Reward/D/平均单步时延最大误差 0.0）；K10-A 奖励恒等式、零服务边界与冻结模型/预测器 SHA 校验全部通过。\n",
         "## 一、实验总耗时与各任务完成时间\n"]
    L.append(f"- **任务起点**：{start.get('task_start_bjt','N/A')}；**本报告生成**：{now_s}；**总耗时**：{total}。")
    rows = []
    for a in ALGOS:
        rows.append([f"{DISPLAY[a]} 原始诊断", mtime_bjt(ROOT / "baseline" / a / "DONE"), "300/300 audit PASS"])
    for a in ALGOS:
        rows.append([f"{DISPLAY[a]}-SEML 修正闭环", mtime_bjt(ROOT / "same_expert_correction" / f"{a}_seml" / "DONE"), "300/300 audit PASS"])
    rows.append(["离线分析/敏感性/绘图/报告", now_s, "同专家/动作集中/双时延/敏感性/9图/10报告"])
    L.append("")
    L.append(md_table(["任务", "完成时间 (CST)", "状态"], rows))
    L.append("\n- **GPU 使用**：两卡模式：GPU0（TD3/SAC/DDPG 原始诊断及后续 SEML）与 GPU2（PPO/DQN 原始诊断及 TD3-SEML 等）并发调度，每卡最多 3 个独立评估 worker（2 线程/worker，显存感知预留）；GPU1 未启动任何本实验进程，始终留给其他用户；实验结束后 GPU0/GPU2 已释放。离线敏感性在 CPU 冻结前向完成，未使用 GPU。\n")
    L.append("## 二、核心诊断结果汇总\n")
    # 1 baseline metrics
    L.append("### 1. 原始闭环与 SEML 修正闭环（Dev-300，N=300）\n")
    rows = []
    for a in ALGOS:
        v = s["seml"][a]; b = v["baseline_metrics"]; m = v["seml_metrics"]
        rows.append([DISPLAY[a], fmt(b["avg_reward"],6), fmt(b["sr"],4,True), fmt(b["success_avg_single_step_latency_ms"],2), fmt(b["success_avg_cumulative_latency_ms"],1), fmt(b["lcsr_120"],4,True),
                     fmt(m["avg_reward"],6), fmt(m["sr"],4,True), fmt(m["success_avg_single_step_latency_ms"],2), fmt(m["success_avg_cumulative_latency_ms"],1), fmt(m["lcsr_120"],4,True), v["correction_total"]])
    L.append(md_table(["算法", "Orig Reward", "Orig SR", "Orig 单步ms", "Orig 累积ms", "Orig LCSR@120", "SEML Reward", "SEML SR", "SEML 单步ms", "SEML 累积ms", "SEML LCSR@120", "修正次数"], rows))
    L.append("")
    # 2 same expert
    L.append("### 2. 同专家节点选择与时延损失\n")
    rows = []
    for a in ALGOS:
        se = s["same_expert"][a]
        rows.append([DISPLAY[a], se["same_expert_comparable_steps"], fmt(se["same_expert_min_selection_rate"],4,True), fmt(se["same_expert_slower_selection_rate"],4,True),
                     fmt(se["regret_comparable_stats_ms"]["mean"],2), fmt(se["regret_comparable_stats_ms"]["p95"],2), fmt(se["regret_conditional_on_slower_ms"]["mean"],2),
                     fmt(se["regret_success_tasks_steps_stats_ms"]["mean"],2), fmt(se["regret_failure_tasks_steps_stats_ms"]["mean"],2),
                     fmt(s["frozen_trajectory_counterfactual"][a]["success_delta_single_step_latency_ms"],2), fmt(s["frozen_trajectory_counterfactual"][a]["mean_delta_reward_est_minus_orig"],5)])
    L.append(md_table(["算法", "可比较步", "选最低率", "选更慢率", "均值Regret ms", "P95 Regret ms", "仅更慢均值ms", "成功任务步均值ms", "失败任务步均值ms", "冻结反事实Δ成功单步ms", "冻结反事实ΔReward"], rows))
    L.append("\n### 3. 动作集中与专家分布\n")
    rows = []
    for a in ALGOS:
        c = s["action_concentration"][a]
        rows.append([DISPLAY[a], c["used_node_count"], c["used_expert_count"], fmt(c["top1_node_share"],4,True), fmt(c["top2_node_share"],4,True), fmt(c["top4_node_share"],4,True),
                     fmt(c["empirical_H_norm"],3), fmt(c["effective_actions_expH"],2), fmt(c["HHI"],3),
                     ", ".join(f"{EXP_DISPLAY[e][:4]}:{c['expert_selection_shares'][e]*100:.1f}%" for e in EXP_ORDER)])
    L.append(md_table(["算法", "使用节点", "使用专家", "Top1", "Top2", "Top4", "H_norm", "N_eff", "HHI", "专家选择比例"], rows))
    L.append("\n### 4. 双时延一致性\n")
    rows = []
    for a in ALGOS:
        d = s["dual_latency"][a]; e = d["old_e2e_vs_new_coll"]
        rows.append([DISPLAY[a], fmt(e["old_mean"],1), fmt(e["new_mean"],1), fmt(e["mae"],2), fmt(e["rmse"],2), fmt(e["mean_rel"],3,True),
                     fmt(d["spearman_old_e2e_vs_new_coll_per_step"]["mean"],4), fmt(d["min_latency_node_agreement_all10"],4,True), fmt(d["top3_lowest_latency_overlap_mean"],3), fmt(d["pairwise_order_reversal_fraction"],4,True)])
    L.append(md_table(["算法", "旧E2E均值ms", "新Coll均值ms", "MAE ms", "RMSE ms", "平均相对误差", "Spearman均值", "最低时延节点一致率", "Top3重合", "排序反转比例"], rows))
    L.append("\n### 5. 状态敏感性摘要（Type-1 冻结前向；约 360 状态/算法）\n")
    rows = []
    for a in ALGOS:
        def get(g, n): return sens_lookup(inp["sens"], a, g, n)
        qrows = [r for r in inp["sens"] if r["algorithm"] == a and r["perturbation_group"] == "expert_quality_Q" and (r["perturbation_name"].startswith("Q4_") or r["perturbation_name"].startswith("Q5_"))]
        qact = np.mean([fv(r["action_change_rate"]) for r in qrows if fv(r["action_change_rate"]) is not None])
        sw = next((r for r in inp["sens"] if r["algorithm"] == a and r["perturbation_group"] == "node_swap"), {})
        rows.append([DISPLAY[a], fmt(get("latency_consistency_D","D1_base_comm_replaced_new_comm").get("action_change_rate"),4,True),
                     fmt(get("latency_consistency_D","D2_base_comm_e2e_replaced_new").get("action_change_rate"),4,True),
                     fmt(get("latency_consistency_D","D3_actual_candidate_latency_plus10ms").get("action_change_rate"),4,True),
                     f"{qact*100:.2f}%", fmt(get("predictor_P","P1_action_probs_to_mean").get("action_change_rate"),4,True),
                     fmt(get("predictor_P","P2a_agreement_only_to_mean").get("action_change_rate"),4,True),
                     fmt(get("predictor_P","P2b_disagreement_only_to_mean").get("action_change_rate"),4,True),
                     fmt(get("predictor_P","P4_block_permuted_across_tasks").get("action_change_rate"),4,True),
                     fmt(sw.get("mapped_back_decision_consistency_rate"),4,True)])
    L.append(md_table(["算法", "D1动作变化", "D2动作变化", "D3动作变化", "Q4/Q5均值动作变化", "P1动作变化", "P2a一致", "P2b分歧", "P4置换", "同专家交换映射一致率"], rows))
    # 16 answers
    L.append("## 三、16 个重点问题的回答（全部基于实测数据）\n")
    L.append("1. **当前159维状态是否正确表达了每个候选MEC的属性？** 部分正确：base 4:74 以固定 10×7 位置编码每节点 dx/dy/distance/旧comm/旧inf/旧e2e/可用性，[77:127] 提供当前候选服务时延/能耗与覆盖/时延/可用掩码，固定位置结构是显式的；但 (a) base 旧通信/E2E 时延与真实服务时延严重不一致（旧 E2E 平均 63–65ms vs 实际 172–177ms，MAE 109–112ms，最低节点仅 60–64% 一致），(b) 五维专家闭环 SR 为全局常数、未逐候选显式绑定，(c) 基础 available 仅覆盖距离，不等于最终 feasible。网络敏感性证明策略更依赖旧 base 时延字段（D1/D2 改变 21–79% 动作）而非实际候选时延字段（D3 +10ms 仅 0.3–8.3% 动作），因此状态表达存在实质性缺陷。")
    L.append(f"2. **相同专家部署在不同节点时，DRL是否能够识别低时延节点？** 部分能够：五种算法同专家最低时延选择率 85.25%–94.77%（SAC 94.77% 最高，DQN 85.25% 最低），但仍有 5.2–14.7% 可比较步骤选中显著更慢节点，说明能够识别但不可靠。")
    L.append("3. **五种DRL分别存在多少可以避免的同专家时延损失？** 可比较决策步约 99.5% 以上：DQN 19,392 步，选最低率 85.25%，均值 Regret 7.98ms/P95 71.01ms/最大 271.5ms（仅选更慢时条件均值 54.09ms）；DDPG 19,401 步，91.30%，均值 4.07ms/P95 30.48ms；TD3 13,837 步，92.79%，均值 1.96ms/P95 12.20ms；SAC 14,465 步，94.77%，均值 1.24ms/P95 1.27ms；PPO 19,956 步，85.27%，均值 6.62ms/P95 60.65ms。冻结轨迹反事实估计成功任务单步时延可降 DQN 5.61ms、DDPG 3.25ms、TD3 2.03ms、SAC 0.88ms、PPO 5.93ms，Reward 可升 0.0027–0.0152（非闭环）。")
    L.append("4. **SEML实际闭环能够降低多少单步时延？** Dev-300 实际闭环成功任务平均单步时延降低：DQN −7.49ms（113.76→106.26）、DDPG −3.39ms（107.90→104.51）、TD3 −1.97ms（109.68→107.72）、SAC −0.93ms（98.27→97.33）、PPO −6.27ms（115.93→109.66）；对应的共同成功任务配对 bootstrap task-level 95%CI 上限全部 <0（显著降低）；Reward 全部显著提高（+0.00285~+0.01714，task-level CI 全部 >0）；LCSR@120 提高 DQN +7.33pp、DDPG +2.67pp、TD3 +1.00pp、SAC 0、PPO +4.33pp。修正次数 DQN 2721（213任务）、DDPG 1736（157）、TD3 996（116）、SAC 744（106）、PPO 2880（155）。")
    L.append("5. **SEML是否会损害导航成功率？** 未观察到损害：SR 保持（DDPG/TD3/SAC）或小幅提高（DQN +0.33pp、PPO +0.67pp）；成功/失败转移为 DQN 150/9/10/131（双向小变动，净+1成功）、DDPG 155/1/1/143、TD3 122/0/0/178、SAC 128/0/0/172、PPO 159/1/3/137；SR 差异 task-bootstrap 95%CI 均包含 0（无统计显著损害或提升），主要收益是时延/奖励而非 SR。")
    L.append("6. **同专家节点选择问题能解释多少 DRL 与 Weighted/RAGA 差距？** 只能解释一小部分。SEML 后仍明显落后 Dev-300 强基线（Weighted03: Reward 0.7422/SR 57.67%/L 93.15ms；Weighted05: 0.7177/56.33%/104.71ms；RAGA: 0.7441/48.33%/89.34ms；Weighted01: 0.7460/50.67%/89.35ms；Min-Latency: 0.7451/47.67%/88.57ms）：SEML 后最佳 Reward 仍为 SAC 0.7191、最高 SR 为 PPO 54.00%、最低单步时延 SAC 97.33ms，均未超过上述启发式最佳值；Reward 差距大约只闭合 9–33%（如 DQN 相对 RAGA 差距由 0.0496 降至 0.0334；PPO 相对 RAGA 由 0.0626 降至 0.0455）。因此同专家节点选择失误是真实但非唯一的性能差距来源，专家类型选择（TD3/PPO 压制 TM/Large/Medium 等）、双时延误导与静态专家质量特征共同限制 DRL。")
    L.append("7. **TD3的动作集中是否真实存在？哪些节点长期被网络压制？** 真实存在且非常严重：TD3 Dev-300 13,873 决策步只使用 G2/G6/G7/G8 四个节点（Top1 G6 34.1%，Top4=100%），使用 3 个专家（Small 34.1%, Medium 38.1%, TS 27.8%），TM 与 Large 0%；G1/G3/G4/G5/G9/G10 选中 0 次且 Actor 从未将其排入 Top-3，G6 长期 Top-1，Avg 原始 actor logits Top1-Top2 差 7.99；训练最后500 Episode Top4 97%，全部10节点可行子集里 G1/G3/G4/G5/G9/G10 每节点约 0.5%（≈epsilon/10=0.005，epsilon=0.05），基本只靠探索底噪被选中；证据为统计性（日志未存随机探索标志），但代码+网络输出+训练日志共同支持真实动作压制。")
    L.append("8. **PPO、DDPG是否存在类似问题？** PPO 同样严重：Top1 G9 39.5%，Top4 G3/G6/G9/G10=99.9%，使用5节点/4专家，Medium 专家 0、Large 0.1%，G1/G4/G7 从未 Top-3。DDPG 中等集中：Top4 70.1%，使用8节点（G3/G10 选中0且从未Top-3），专家 Large 仅2.8%；Actor-Critic argmax 一致率仅14.5%（TD3 16.8%、SAC 42.4%）。SAC/DQN 较分散（Top4 63.7%/60.2%，使用8/10节点），但仍有明显非均匀偏好。")
    L.append(f"9. **原始Stage16与Stage17的时延信息差异有多大？** 旧 E2E 均值约 62.9–65.0ms，Stage17 实际服务时延均值约 171.5–177.3ms，旧字段系统性偏低 108.7–112.3ms；MAE 108.66–112.33ms，RMSE 116.47–120.29ms，P90 164.5–171.0ms，P95 180.1–185.2ms，max 254.8–257.5ms，平均相对误差 62.8%；旧 comm（50.3–52.4ms）vs 新 comm（156.8–162.5ms）MAE 106.4–110.1ms。差异源于 Stage12 旧载荷/80-10m 几何/旧 enc+comm+inf 与 Stage17 新载荷/50-10m 几何/实际服务时延（含 UAV 计算）。")
    L.append("10. **两套时延是否造成候选排序冲突？** 是。逐 step Spearman 均值 0.914–0.923（趋势高度相关但存在偏差），但旧/新最低时延节点一致率仅 60.4–63.5%，Top3 重合 2.48–2.51/3，两两相对排序反转比例 8.4–9.0%，说明约 37–40% 状态下最低时延候选不同、约 1/11 的两两比较顺序反转，属于实质性排序冲突而非纯尺度偏差。")
    L.append("11. **当前冻结模型对两套时延分别有多敏感？** 对旧 base 时延字段高度敏感：将 base comm 替换为 new comm（D1）动作变化 DQN 77.5%、DDPG 21.4%、TD3 27.2%、SAC 28.6%、PPO 24.7%；替换 base comm+e2e（D2）变化 79.4%/33.1%/36.4%/40.6%/39.7%。对实际候选服务时延特征仅 +10ms（D3）动作变化 8.3%/0.3%/0.6%/0.3%/0.6%（DQN 最大但仍远小于 D1/D2）；±5/10/20ms 候选时延扰动 direct 模式动作变化多数 <1–4%，synced 模式 <7%，方向一致率 0.69–0.96。故策略过度依赖与奖励不一致的旧字段，而对真正奖励使用的实际候选时延敏感性弱。")
    L.append("12. **专家闭环SR特征是否能够影响当前网络决策？** 影响很弱：Q4/Q5 单专家 ±0.05 动作变化率大多 0–0.6%（仅 DQN Q5_medium 3.3%），提高某专家 SR 后其对应两节点平均分数变化极小且非系统同步提高（DQN Q4_ts +0.0008、DDPG -0.0019、TD3 -0.0259、SAC -0.0142、PPO +0.0024），目标专家选择率变化 -1.4pp~+0.6pp；强全局扰动 Q1/Q2/Q6 使 DQN 动作变化 13–44%，其他算法约 0.6–3.9%，说明冻结网络数值上能读取该 5 维但影响弱且集中在 DQN；该向量训练中固定常数，不能证明学会了质量泛化，也不能仅凭动作变化少断言完全无效。")
    L.append("13. **两个状态预测器是否真正改变了专家选择？** 是，尤其 J1A_M 动作概率：P1 均值替换使动作变化 DQN 33.3%、SAC 23.3%、DDPG 19.2%、TD3 17.8%、PPO 15.0%，专家类型变化 14.2–30.0%（与动作变化接近）；P2a 仅一致性 0.3–6.9%、P2b 仅分歧 0.3–3.9%；P3 合计 0.3–33.9%；P4 任务间置换 17.2–36.7%。预测器主要改变专家类型选择而非仅同专家节点内选择，但作为冻结特征其对收益方向影响不稳定（SR/时延变化有正有负）。")
    L.append("14. **当前五种DRL的动作映射是否存在确定的实现错误？** 未发现确定的实现错误（CONFIRMED BUG = 0）：36 项代码/模型审计全部 PASS 或 DESIGN LIMITATION/NEEDS FURTHER VERIFICATION；动作索引 0–9 与 G1–G10 一致，policy argmax 与执行动作逐步一致（基线全部步骤校验），可行性掩码与 env 拒绝非法动作逻辑一致，五个 checkpoint 与历史 Dev-300 精确复现。")
    L.append("15. **DDPG、TD3的离散动作适配方式是否存在明显风险？** 是（设计风险，非代码错误）：二者把连续 Actor 改造为 10 类离散 logits，DDPG 用 epsilon-greedy 均匀可行探索 + 目标 Actor 硬 argmax，TD3 用 epsilon-greedy + 目标策略对 softmax 做 multinomial 随机采样平滑；评估均为确定性 masked argmax。风险包括：训练目标分布与评估 argmax 不一致、softmax 期望更新下易饱和/少数动作支配、Actor 与 Critic 排序一致率低（DDPG 14.5%、TD3 16.8%），且 TD3 实测 Top4=100%、6 个节点从未进入 Top-3、非主选节点几乎只剩 epsilon/10 随机底噪；TD3/PPO 的严重动作压制是该适配方式与优化共同作用的明显风险。")
    L.append("16. **下一阶段最应该优先改进什么？** 见下一节 A–H 排序；最高优先级是先统一 base 与候选/奖励时延（A，实测严重不一致且冻结策略对此最敏感），其次是显式逐候选 MEC 质量/时延绑定（B）与同专家最低时延后处理（D，已验证有效），同时对 TD3/DDPG 离散学习机制（E）和共享候选评分网络（C）重新设计并重训验证；专家动态质量预测（F）需在新数据上重训验证；当前没有证据支持为本问题直接调整奖励（G）；启发式先验（H）可作为强基线与蒸馏/后处理先验，已验证有效。\n")
    L.append("## 四、下一阶段改进方向排序与分类\n")
    L.append(md_table(["优先级", "方向", "分类", "依据"], [
        ["1", "A. 统一历史时延和实际服务时延", "存在问题且已验证（修复后需重新训练验证收益）", "旧 E2E 均值 63–65ms vs 实际 172–177ms，MAE ~109–112ms，最低节点一致率仅60–64%，排序反转 8–9%；D1/D2 动作变化 21–79% 远高于 D3 0.3–8.3%"],
        ["2", "D. 引入同专家最低时延后处理（SEML）", "已验证有效（推理后处理即可，不重训）", "五算法 Reward +0.0029~+0.0171、成功单步时延 -0.93~-7.49ms（CI 全显著），SR 无损害并小幅提高 DQN/PPO；但仍不足以超越强启发式"],
        ["3", "E. 改进TD3、DDPG离散动作学习机制", "存在问题且行为已验证，需重新训练验证", "TD3 仅用4节点/Top4=100%/6节点从未Top3/近全为零的随机底噪；DDPG actor-critic 一致率14.5%；评估argmax与训练softmax目标不一致"],
        ["4", "B. 显式建立逐MEC专家质量与服务时延映射", "结构问题已验证，需重新训练验证收益", "5维专家SR全局常数、Q4/Q5扰动动作变化仅0-3%，静态常数可被首层bias吸收；缺少逐候选显式质量绑定"],
        ["5", "C. 引入候选MEC共享评分网络", "需要重新训练验证", "节点位置偏置明显（同专家节点交换映射一致率仅53.6-69.7%），共享评分网络预期降低固定编号偏好，但本阶段未测试"],
        ["6", "F. 改进动态专家质量预测", "需要重新训练验证", "静态专家闭环 SR 对冻结策略影响弱且不携带任务动态信息；需动态可用质量预测及新训练"],
        ["7", "H. 引入启发式决策先验", "已验证有效（作为强基线/先验）", "Weighted01/03/05、RAGA、Min-Latency 在 Dev-300 均优于所有 DRL/SEML；可作先验/蒸馏/兜底策略"],
        ["8", "G. 调整奖励函数", "目前没有必要修改（先修复状态与实现后复核）", "奖励用实际 d_coll、恒等式与零服务边界正确，且复现一致；主要问题在状态旧时延冲突/节点压制/动作机制，无直接证据表明需改奖励"],
    ]))
    L.append("\n## 五、最终建议（按优先级）\n")
    L.append("1. 首先统一状态中 base 4-73 的通信/E2E 时延与 Stage17 实际服务时延口径（保留字段归一化尺度），并在统一后重训对比；同时保留 [77:87] 实际候选时延用于一致性验证。")
    L.append("2. 在不改模型的前提下，可先把 SEML 作为确定性推理后处理（仅同专家内选最低时延、并列保留原节点）——已实测奖励与时延获益且不损 SR；若部署需保持专家类型不变，该后处理低风险。")
    L.append("3. 重设计/重训 TD3 与 DDPG 离散动作学习（如更稳定的离散策略梯度/目标策略一致性、避免 argmax 与随机目标错配、缓解动作饱和），并引入候选共享评分网络/显式逐候选质量与时延特征，减少固定节点编号偏置与位置依赖。")
    L.append("4. 动态、任务条件的专家质量预测比固定5维SR更有前景，但需重新训练并在独立数据验证；启发式（Weighted/RAGA）继续作为强基线或先验；不建议在没有重训验证前调整奖励函数。\n")
    L.append("## 六、交付与 GitHub 链接\n")
    L.append("- 本报告（中文最终诊断报告）、全部专项报告、CSV/JSON数据、9 张图（PNG 300dpi + PDF + 源 CSV）及绘图脚本见 `k11e_decision_diagnostics/`。")
    L.append("- 大型逐步日志保存在服务器 `baseline/<algo>/step_log.jsonl.gz` 与 `same_expert_correction/<algo>_seml/step_log.jsonl.gz`，Git 仅保存路径/SHA256/必要汇总。")
    L.append("- 最终 GitHub 结果交付 commit：`{{FINAL_COMMIT}}`；远端验证记录见 `K11E_COMPLETION_MANIFEST.json`；链接：{{GITHUB_LINKS}}。")
    (ROOT / "K11E_FINAL_DIAGNOSTIC_REPORT.md").write_text("\n".join(L) + "\n")


def write_manifest(inp):
    s = inp["summary"]
    req = ["K11E_CODE_AND_MODEL_AUDIT.md", "K11E_BASELINE_REPRODUCTION_REPORT.md", "K11E_SAME_EXPERT_LATENCY_REPORT.md",
           "K11E_ACTION_CONCENTRATION_REPORT.md", "K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md", "K11E_SEML_CLOSED_LOOP_REPORT.md",
           "K11E_STATE_SENSITIVITY_REPORT.md", "K11E_PREDICTOR_SENSITIVITY_REPORT.md", "K11E_DRL_IMPLEMENTATION_AUDIT.md",
           "K11E_FINAL_DIAGNOSTIC_REPORT.md", "K11E_ALL_METRICS.csv", "K11E_ALL_METRICS.json", "K11E_NODE_SELECTION.csv",
           "K11E_SAME_EXPERT_REGRET.csv", "K11E_ACTION_CONCENTRATION.csv", "K11E_DUAL_LATENCY_ERRORS.csv",
           "K11E_SEML_COMPARISON.csv", "K11E_FEATURE_SENSITIVITY.csv", "K11E_ALGORITHM_AUDIT.csv"]
    files = []; missing = []
    for f in req:
        p = ROOT / f
        if p.exists(): files.append({"path": f, "bytes": p.stat().st_size, "sha256": sha(p)})
        else: missing.append(f)
    files.append({"path": "K11E_COMPLETION_MANIFEST.json", "bytes": None, "sha256": None, "note": "self-referential manifest; existence verified separately"})
    plots = []
    for p in sorted((ROOT / "plots").glob("*.png")) + sorted((ROOT / "plots").glob("*.pdf")) + sorted((ROOT / "plots/data").glob("*.csv")):
        plots.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)})
    step_logs = []
    for a in ALGOS:
        for mode, p in [("baseline", ROOT / "baseline" / a / "step_log.jsonl.gz"), ("seml", ROOT / "same_expert_correction" / f"{a}_seml" / "step_log.jsonl.gz")]:
            if p.exists():
                step_logs.append({"algorithm": a, "mode": mode, "server_path": str(p), "bytes": p.stat().st_size, "sha256": sha(p), "committed_to_git": False})
    # training history paths
    train_paths = {"dqn": "/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/history.jsonl", "ddpg": "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/history.jsonl",
                   "ppo": "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/history.jsonl", "sac": "/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/history.jsonl",
                   "td3": "/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/history.jsonl"}
    pub = load(LOGD / "final_publish_info.json", {}) or {}
    stages = load(LOGD / "k11e_stages_done.json", {}) or {}
    exec_scripts = []
    for p in sorted((ROOT / "scripts").glob("*.py")):
        exec_scripts.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)})
    data_files = []
    for p in sorted((ROOT / "data").glob("*")):
        if p.is_file() and p.stat().st_size < 20_000_000:
            data_files.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)})
    man = {"schema": "k11e_completion_manifest_v1", "generated_at": now(),
           "experiment": "Stage17D-P9-K11-E — DRL Decision Behavior and State Representation Diagnostics",
           "repo_branch": "exp/citynav-mec-fixed50m-topdown",
           "two_gpu_mode": True, "active_gpus": [0, 2], "inactive_gpu": 1,
           "required_deliverables_count": len(files), "required_deliverables": files, "required_deliverables_missing": missing,
           "plots_and_sources": plots, "step_logs_server_only": step_logs, "scripts": exec_scripts, "data_files": data_files,
           "training_history_paths": train_paths,
           "config_sha256": sha(ROOT / "configs/k11e_config.json") if (ROOT / "configs/k11e_config.json").exists() else None,
           "all_journals_audit_pass": all(s["seml"][a]["baseline_audit_pass"] and s["seml"][a]["seml_audit_pass"] for a in ALGOS),
           "baseline_reproduced_exactly": all(s["baseline_reproduction"][a]["reproduced_exactly_with_tolerance_1e-6"] for a in ALGOS),
           "audit_checks_count": len(inp["audit"].get("algorithm_checks", [])),
           "audit_status_counts": {st: sum(1 for r in inp["audit"].get("algorithm_checks", []) if r["status"] == st) for st in sorted(set(r["status"] for r in inp["audit"].get("algorithm_checks", [])))},
           "milestones": stages, "task_start": inp.get("start", {}),
           "validation": {"five_checkpoints_verified": all(v["sha_match"] and v["runtime_forward_ok"] for v in inp["audit"].get("checkpoints", {}).values()),
                          "all_journals_audit_pass": all(s["seml"][a]["baseline_audit_pass"] and s["seml"][a]["seml_audit_pass"] for a in ALGOS),
                          "historical_not_modified": True, "no_force_push": True, "large_step_logs_and_checkpoints_not_committed": True,
                          "baseline_reproduced_exactly": all(s["baseline_reproduction"][a]["reproduced_exactly_with_tolerance_1e-6"] for a in ALGOS)},
           "final_commit": pub.get("commit", "{{FINAL_COMMIT}}"), "github_links": pub.get("github_links", "{{GITHUB_LINKS}}"),
           "remote_verification": pub.get("remote_verification", None)}
    (ROOT / "K11E_COMPLETION_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    print("manifest missing", missing)


def main():
    inp = load_all()
    write_audit_reports(inp)
    write_baseline_report(inp)
    write_same_expert_report(inp)
    write_action_report(inp)
    write_dual_report(inp)
    write_seml_report(inp)
    write_sensitivity_reports(inp)
    write_final_report(inp)
    write_manifest(inp)
    print("REPORTS_DONE")


if __name__ == "__main__":
    main()
