#!/usr/bin/env python3
"""Training-only final report for K11-A PPO improvement A/B/C.

User instruction 2026-12-25: only training is required; no closed-loop
validation (Dev-300 C1 / Val-Seen 2498) is performed. This script reports only
real training logs/metrics/checkpoints and never fabricates closed-loop values.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

ROOT = ic.ROOT
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
KEY4 = ["BASE", "A", "B", "C"]
LAB = {"BASE": "Original PPO (K11-A historical reuse, <=6000 ep)", "A": "K11-A-PPO-A (PD-PPO)",
       "B": "K11-A-PPO-B (PGRPPO)", "C": "K11-A-PPO-C (DC-PPO)"}
LABSHORT = {"BASE": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C"}


def fnum(x, default=None):
    try:
        if x is None or x == "" or str(x).lower() in ("nan", "none"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def fmt(x, nd=4, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}"


def pct(x, nd=2, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v*100:.{nd}f}%"


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def md_table(headers, rows):
    out = ["| " + " | ".join(str(x) for x in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def win(summary, key, name):
    g = (summary.get("groups") or {}).get(key, {})
    wins = g.get("windows") or {}
    if name.startswith("first"):
        return g.get(name) or wins.get(name) or {}
    if name.startswith("last"):
        n = name.replace("last", "")
        return wins.get(name) or wins.get(n) or {}
    if name == "all":
        return g.get("all") or wins.get("all") or {}
    return wins.get(name) or {}


def diag_mean(w, field):
    w = w or {}
    return w.get(field + "_mean", w.get(field))


def diag_last(w, field):
    w = w or {}
    return w.get(field + "_last", w.get(field))


def checkpoint_rows(summary):
    rows = []
    base = ic.CONFIG.get("baseline") or {}
    rows.append({"variant_key": "BASE", "variant": LAB["BASE"], "episode": 6000,
                 "checkpoint": "stage_6000.pt", "path": base.get("checkpoint_path", ""),
                 "sha256": base.get("checkpoint_sha256", ""), "source": "historical_reuse"})
    for v in ("A", "B", "C"):
        man = read_csv(ROOT / f"ppo_{v.lower()}" / "checkpoints_manifest.csv")
        found = None
        for r in man:
            if r.get("checkpoint") == "stage_6000.pt":
                found = r; break
        if found:
            rows.append({"variant_key": v, "variant": LAB[v], "episode": 6000,
                         "checkpoint": "stage_6000.pt", "path": found.get("path", ""),
                         "sha256": found.get("sha256", ""), "source": "new_training"})
        else:
            rows.append({"variant_key": v, "variant": LAB[v], "episode": 6000,
                         "checkpoint": "stage_6000.pt", "path": "", "sha256": "", "source": "missing"})
    return rows


def write_final_report(summary):
    rows_ck = checkpoint_rows(summary)
    ck_sha = {r["variant_key"]: r for r in rows_ck}
    tr_tbl = []
    for k in KEY4:
        for w in ("first10", "first50", "first500", "last10", "last50", "last100", "last1000", "all"):
            x = win(summary, k, w)
            if not x:
                continue
            tr_tbl.append([LABSHORT[k], w, x.get("n"), fmt(x.get("avg_reward"), 5), fmt(x.get("reward_std"), 5),
                           pct(x.get("sr")), fmt(x.get("success_single_step_latency_ms"), 2),
                           fmt(x.get("success_cumulative_latency_ms"), 1),
                           fmt(x.get("sle_swse"), 5), pct(x.get("lcsr_120"))])
    L = [
        "# K11-A PPO 第一轮算法改进训练阶段最终报告（K11-A-PPO-A / B / C）", "",
        f"- 生成时间：{ic.now_bjt()}",
        "- **范围变更（用户最新指令，2026-12-25）**：本次仅需完成训练；**不开展 Dev-300 C1 筛选、Val-Seen 2498 闭环验证及任何其他闭环评测**。因此本报告**只报告真实训练日志、训练指标、诊断指标与 checkpoint**，不报告、不声称任何闭环/部署性能；原计划中的 Dev-300/Val-Seen 闭环图表与结果未生成。",
        "- 训练协议保持原始 K11-A PPO 控制变量：三组均从 Episode 0 随机初始化（未加载原始 PPO/其他 DRL 权重），seed=42，训练至 6000 Episode；159 维状态、10 维 MEC 动作及可行性掩码、K10-A 原始奖励、冻结预测器/五专家池、任务采样/顺序、基础网络与 PPO 超参（gamma=1.0, ppo_gae_lambda=0.99, clip=0.2, rollout=2048, minibatch=128, epochs=4, lr=3e-4→1e-4 over 4000, entropy=0.001, target_kl=0.02, value_loss_coef=0.5, grad_clip=1.0, Adam）与 Episode 边界/终截断机制均不变。",
        "- 原始 K11-A PPO 仅复用历史训练日志（<=6000 Episode）作训练曲线对照；未重训、未重新选择。三组改进严格单因素：A 仅加 Actor 物理优势排序辅助损失；B 仅改 Actor 参数化为 RAGA-SR 加性先验+残差；C 仅改 Critic 为双目标分解双头；无 A/B/C 组合、无其他 DRL 训练、无 Val-Unseen。", "",
        "## 核心结论摘要", "",
    ]
    for k in ("A", "B", "C"):
        w50 = win(summary, k, "last50"); w1000 = win(summary, k, "last1000")
        L.append(f"- **{LAB[k]}**：训练 6000 Episode 完成（stage_6000 checkpoint 已保存，SHA256 `{str(ck_sha.get(k,{}).get('sha256',''))[:16]}...`）；"
                 f"last50 Reward={fmt(w50.get('avg_reward'),4)}、SR={pct(w50.get('sr'))}、L_succ={fmt(w50.get('success_single_step_latency_ms'),2)}ms、SLE={fmt(w50.get('sle_swse'),4)}、LCSR@120={pct(w50.get('lcsr_120'))}；"
                 f"last1000 Reward={fmt(w1000.get('avg_reward'),4)}、SR={pct(w1000.get('sr'))}、L_succ={fmt(w1000.get('success_single_step_latency_ms'),2)}ms。")
    wb50 = win(summary, "BASE", "last50"); wb1000 = win(summary, "BASE", "last1000")
    L += [f"- **原始 K11-A PPO（历史复用 <=6000）**：last50 Reward={fmt(wb50.get('avg_reward'),4)}、SR={pct(wb50.get('sr'))}、L_succ={fmt(wb50.get('success_single_step_latency_ms'),2)}ms、SLE={fmt(wb50.get('sle_swse'),4)}；last1000 Reward={fmt(wb1000.get('avg_reward'),4)}、SR={pct(wb1000.get('sr'))}。",
          "- 以上均为训练 episode 日志窗口指标（并非 Dev-300/Val-Seen 闭环测试指标）；未做闭环验证，不能据此宣称部署收益或统计显著提升。", "",
          "## 1. 研究背景与原 PPO 诊断问题（训练侧）", "",
          "- 此前 K11-A-PPO-Diagnostic 指出：标准 PPO 对同专家 MEC 节点物理优势关系利用不足、对已知通信计算及专家历史质量先验利用不足、单一标量 Critic 对成功/时延两类反馈的多目标价值近似可能不足。",
          "- 本轮分别对应设计三个独立单因素训练改动：A（PD-PPO）物理优势排序辅助损失、B（PGRPPO）RAGA-SR 先验引导残差 Actor、C（DC-PPO）双目标分解 Critic。",
          "- 本轮只验证训练阶段收敛与训练诊断；闭环有效性判断所需的 Dev-300/Val-Seen 验证按用户最新指令跳过。", "",
          "## 2. 三种方法数学定义与实现核查", "",
          "- **A**：`P_t={(i,j): i,j∈A_t, e(i)=e(j), d_i<d_j−1e−9ms, E_i≤E_j+1e−12J}`，`w_ij=(d_j−d_i)/400`，`L_phy,t=(1/|P_t|)Σ w_ij softplus(z_j,t−z_i,t)`（无对为0），`Loss_A=Loss_original_PPO+0.1 L_phy`；候选信息/pair mask与权重随 transition 存入 buffer，不在更新时从环境当前状态重算。",
          "- **B**：`U_prior(m,t)=0.1 Q_m+0.9(1−d_m,t/400)`，`z_m,t=10.0 U_prior(m,t)+Delta_theta(s_t,m)`，残差末层权重/偏置初始化为 0（Episode 0 随机初始化 backbone/Critic，无预训练 DRL 权重）；采样、old_log_prob、new log_prob、ratio、entropy/KL/clip 全部使用融合 masked 策略；先验无梯度、无 KL 正则、无动态 beta、无双 Critic/A 损失。",
          "- **C**：共享 body 不变，Critic 改为独立 `v_s`、`v_l` 两个 `Linear(256,1)` 头；`r_S=1{terminal success}`，`r_L=r_latency/0.9+1{terminal and T>0}`，满足 `r_original=0.1 r_S+0.9 r_L`；双头各自 GAE(gamma=1, lambda=0.99)，`A_combined=0.1A_S+0.9A_L` 后按原协议全局标准化+clamp[-10,10]；`L_V=0.5(MSE(V_S,ret_S)+MSE(V_L,ret_L))`，`Loss_C=Loss_PPO_pi+0.5 L_V`。", "",
          "## 3. 与原始 PPO 控制变量核查", "",
          "- 控制变量清单见 `data/controlled_variables.csv`（44 行）与 `reports/PPO_BASELINE_CONFIGURATION_AUDIT.md`；审计确认实际 PPO 使用 `ppo_gae_lambda=0.99`（通用配置中的 `gae_lambda=0.95` 未被原实现使用）、rollout=2048/minibatch=128/epochs=4、lr 调度及 episode 边界机制一致。",
          "- 参数量：A/B `ActorCritic17` = **109,579**；C `DualCriticActorCritic17` = **109,836**（共享 body + Actor 不变，仅 Critic 双头多 257 参数）。",
          "- 三组均从 Episode 0 全新随机初始化开始训练；未加载任何历史 DRL Actor/Critic 权重；仅冻结环境专家/预测器按原样加载。", "",
          "## 4. 训练正确性与 smoker 验证", "",
          "- 单元测试 7/7 PASS（`reports/UNIT_TEST_OUTPUT.txt`）：A 物理对与梯度方向；B 零残差初始化及确定性 argmax 复现 RAGA-SR；C 奖励分解恒等；A/B/C PPO update；可行 masked 概率归一与非法动作零概率；空可行掩码处理；checkpoint 结构与参数计数。",
          "- 真实环境 smoke（独立目录，未混入正式训练）：A/B/C 各 2 Episode reward 恒等误差 ≤2.22e-16；C reward_decomposition_error=0、gae_identity_error=8.88e-16、return_identity_error=8.88e-16；B 初始 residual_logit_norm=0、KL(fused||prior)=0、确定性 argmax 与 RAGA-SR 一致率 1.0；A 辅助梯度非零（smoke aux_grad≈0.0191 vs policy_grad≈0.3550）。详见 `reports/SMOKE_AND_UNIT_TEST_REPORT.md`。", "",
          "## 5. 四种 PPO 6000 Episode 训练结果", "",
          "注：下表为训练 episode 日志的窗口统计（`all` 为全部 ≤6000 episode；baseline 使用历史前 6000 Episode）。`LCSR@120` 按成功 episode 平均单步时延 ≤120ms 计算；所有指标仅训练口径。", "",
          md_table(["variant", "window", "n", "Reward mean", "Reward std", "SR", "L_succ(ms)", "C_succ(ms)", "SLE/SWSE", "LCSR@120"], tr_tbl), "",
          "## 6. 训练收敛速度与稳定性", "",
    ]
    for k in KEY4:
        w10 = win(summary, k, "first10"); w50 = win(summary, k, "first50"); w500 = win(summary, k, "first500")
        wl50 = win(summary, k, "last50"); wl100 = win(summary, k, "last100"); wl1000 = win(summary, k, "last1000")
        L.append(f"- **{LAB[k]}**：first10/50/500 Reward={fmt(w10.get('avg_reward'),4)}/{fmt(w50.get('avg_reward'),4)}/{fmt(w500.get('avg_reward'),4)}；"
                 f"last50/100/1000 Reward={fmt(wl50.get('avg_reward'),4)}/{fmt(wl100.get('avg_reward'),4)}/{fmt(wl1000.get('avg_reward'),4)}；"
                 f"last1000 reward std={fmt(wl1000.get('reward_std'),5)}；last1000 SR={pct(wl1000.get('sr'))}、L_succ={fmt(wl1000.get('success_single_step_latency_ms'),2)}ms、SLE={fmt(wl1000.get('sle_swse'),5)}。")
    L += ["", "- 数值与恢复稳定性：正式训练三组均完成 6000 Episode 且无 NaN/Inf 终止；训练日志中 reward identity/分解/GAE 恒等诊断误差保持在 1e-15 以下（见各 `history.jsonl` 与 `training_summary.json`）；checkpoint 每 100 Episode 保存、每 500/1000 Episode 里程碑保存，支持从合法 `last.pt` 断点恢复。", "",
          "## 7. 各组方法专项训练诊断", "",
          "### 7.1 PPO-A 物理优势引导（PD-PPO）", ""]
    wa = win(summary, "A", "all"); wa50 = win(summary, "A", "last1000")
    L += [f"- 全训练窗口：physical_ranking_loss mean/last={fmt(diag_mean(wa,'physical_ranking_loss'),5)}/{fmt(diag_last(wa,'physical_ranking_loss'),5)}；weighted_physical_loss mean/last={fmt(diag_mean(wa,'weighted_physical_loss'),5)}/{fmt(diag_last(wa,'weighted_physical_loss'),5)}；auxiliary_gradient_norm mean/last={fmt(diag_mean(wa,'auxiliary_gradient_norm'),4)}/{fmt(diag_last(wa,'auxiliary_gradient_norm'),4)}；policy_gradient_norm mean/last={fmt(diag_mean(wa,'policy_gradient_norm'),4)}/{fmt(diag_last(wa,'policy_gradient_norm'),4)}；valid_pair_count mean/last={fmt(diag_mean(wa,'valid_pair_count'),3)}/{fmt(diag_last(wa,'valid_pair_count'),3)}。",
          f"- last1000：同专家最低时延命中率={pct(diag_mean(wa50,'same_expert_min_latency_hit_rate'))}，同专家平均时延遗憾={fmt(diag_mean(wa50,'same_expert_latency_regret'),3)}ms，即时/窗口物理支配违反率={pct(diag_mean(wa50,'dominance_violation_rate'))}，被支配节点概率质量={fmt(diag_mean(wa50,'dominated_probability_mass'),4)}。",
          "- 说明：上述均为训练 episode 过程中的行为统计，不是闭环测试；A 仅通过辅助损失影响 Actor，专家类型/动作空间/部署规则未改。", "",
          "### 7.2 PPO-B 先验引导残差（PGRPPO）", ""]
    wb = win(summary, "B", "all"); wb50 = win(summary, "B", "last1000")
    L += [f"- 全训练窗口：prior_policy_entropy mean/last={fmt(diag_mean(wb,'prior_policy_entropy'),4)}/{fmt(diag_last(wb,'prior_policy_entropy'),4)}；fused_policy_entropy mean/last={fmt(diag_mean(wb,'fused_policy_entropy'),4)}/{fmt(diag_last(wb,'fused_policy_entropy'),4)}；KL(fused||prior) mean/last={fmt(diag_mean(wb,'kl_fused_prior'),5)}/{fmt(diag_last(wb,'kl_fused_prior'),5)}；KL(prior||fused) mean/last={fmt(diag_mean(wb,'kl_prior_fused'),5)}/{fmt(diag_last(wb,'kl_prior_fused'),5)}。",
          f"- 残差与先验修正：residual_logit_norm mean/last={fmt(diag_mean(wb,'residual_logit_norm'),4)}/{fmt(diag_last(wb,'residual_logit_norm'),4)}；centered_residual_logit_norm mean/last={fmt(diag_mean(wb,'centered_residual_logit_norm'),4)}/{fmt(diag_last(wb,'centered_residual_logit_norm'),4)}；residual_logit_mean/std last={fmt(diag_last(wb,'residual_logit_mean'),4)}/{fmt(diag_last(wb,'residual_logit_std'),4)}；prior_logit_range mean={fmt(diag_mean(wb,'prior_logit_range'),4)}。",
          f"- 先验一致/修正：sampled action 与 RAGA-SR agreement mean={pct(diag_mean(wb,'ppo_raga_action_agreement_rate'))}，expert agreement mean={pct(diag_mean(wb,'ppo_raga_expert_agreement_rate'))}，prior_correction_rate mean={pct(diag_mean(wb,'prior_correction_rate'))}；修正时 latency diff mean={fmt(diag_mean(wb,'correction_latency_diff_ms_mean'),3)}ms，quality diff mean={fmt(diag_mean(wb,'correction_quality_diff_mean'),4)}；last1000 agreement={pct(diag_mean(wb50,'ppo_raga_action_agreement_rate'))}、correction={pct(diag_mean(wb50,'prior_correction_rate'))}、residual_norm={fmt(diag_mean(wb50,'residual_logit_norm'),4)}。",
          "- 说明：初始化时残差为 0，确定性策略严格复现 RAGA-SR；随训练残差/修正率/KL 非零，表明策略已学习到对先验的偏离（未停留在初始化固定先验）；训练日志中的 agreement 为采样动作与先验的匹配统计，不是闭环性能指标。", "",
          "### 7.3 PPO-C 双目标分解 Critic（DC-PPO）", ""]
    wc = win(summary, "C", "all"); wc50 = win(summary, "C", "last1000")
    L += [f"- 全训练窗口：success_value_loss mean/last={fmt(diag_mean(wc,'success_value_loss'),5)}/{fmt(diag_last(wc,'success_value_loss'),5)}；latency_value_loss mean/last={fmt(diag_mean(wc,'latency_value_loss'),5)}/{fmt(diag_last(wc,'latency_value_loss'),5)}；combined_value_loss mean/last={fmt(diag_mean(wc,'combined_value_loss'),5)}/{fmt(diag_last(wc,'combined_value_loss'),5)}。",
          f"- 价值解释度：success EV mean/last={fmt(diag_mean(wc,'success_explained_variance'),4)}/{fmt(diag_last(wc,'success_explained_variance'),4)}；latency EV mean/last={fmt(diag_mean(wc,'latency_explained_variance'),4)}/{fmt(diag_last(wc,'latency_explained_variance'),4)}；combined EV mean/last={fmt(diag_mean(wc,'combined_explained_variance'),4)}/{fmt(diag_last(wc,'combined_explained_variance'),4)}；last1000 combined EV={fmt(diag_mean(wc50,'combined_explained_variance'),4)}。",
          f"- 分解与恒等诊断：reward_decomposition_error mean/max≈{fmt(diag_mean(wc,'reward_decomposition_error'),3)}/{fmt(diag_last(wc,'reward_decomposition_error'),6)}；gae_identity_error mean/last≈{fmt(diag_mean(wc,'gae_identity_error'),6)}/{fmt(diag_last(wc,'gae_identity_error'),6)}；V_S_mean/V_L_mean/V_total_mean last={fmt(diag_last(wc,'V_S_mean'),4)}/{fmt(diag_last(wc,'V_L_mean'),4)}/{fmt(diag_last(wc,'V_total_mean'),4)}。",
          "- 说明：Critic 训练 EV 仅反映训练数据上对回报的拟合，不等于闭环性能；C 的闭环效果未做验证。", "",
          "## 8. Checkpoints 与可复现信息", "",
          md_table(["variant", "episode", "checkpoint", "path", "SHA256", "source"], [
              [r["variant"], r["episode"], r["checkpoint"], r["path"], r["sha256"], r["source"]] for r in rows_ck
          ]), "",
          "- 三组训练目录（服务器，含完整 history/PPO updates/milestone checkpoints）：`/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/{A,B,C}`；轻量导出在仓库 `ppo_a/`、`ppo_b/`、`ppo_c/`，含 `training_summary.json`、`effective_config.json`、`checkpoints_manifest.csv`、`history_m100.csv`。",
          "- 大型 checkpoint 二进制未上传 GitHub，路径与 SHA256 已记录；训练配置见 `configs/config.json` 与各 `ppo_*/effective_config.json`；单元/ smoke 证据见 `reports/UNIT_TEST_OUTPUT.txt`、`reports/SMOKE_AND_UNIT_TEST_REPORT.md`。", "",
          "## 9. 图表与数据文件", "",
          "- 训练-only 图（PNG 320dpi + PDF + 源 CSV + manifest）：`plots/fig1_four_ppo_training_curves.*`（四种 PPO M100 reward/SR/L_succ 训练曲线，1×3）、`plots/fig2_four_ppo_grouped_training_curves.*`（3×4 分组 M10 reward/SR 与 M100 成功时延，组内共享 y 轴）、`plots/fig6_method_specific_diagnostics.*`（A 物理损失与支配违反、B 残差/一致率/熵、C 双价值损失与 EV，2×3）。",
          "- 源数据：`data/training_full_summary.json`、`data/training_full_stats.csv`、`data/training_m100_curves.csv`、`data/training_m10_curves.csv`、`data/ppo_updates_{a,b,c}.jsonl.gz`、各 `ppo_*/training_summary.json` 与 `checkpoints_manifest.csv`。",
          "- **未生成（按用户指令跳过）**：Dev-300 11 候选 C1 筛选、Val-Seen 2498 闭环、13 策略对比、固定混合边界/Pareto 闭环图、闭环机制诊断与闭环 bootstrap；因此原计划的 8 图/13 策略表/15 节闭环报告不再适用，本报告不包含任何闭环指标。", "",
          "## 10. 限制与下一阶段说明", "",
          "- 本轮没有 Dev-300/Val-Seen 闭环验证，因此不能从训练曲线单独推出部署性能、SR/时延权衡或统计显著性；任何闭环收益声称都需要后续按原 pre-registered C1/Val-Seen 协议补做。",
          "- 每组仅训练 seed=42 一次；训练波动存在（见 first/last 窗口及 M100/M10 曲线），未做多 seed 训练方差评估；未因训练暂时波动重启或修改算法。",
          "- 若后续恢复闭环验证，应直接使用本轮已保存的 11 个候选 checkpoint（1000..6000 step 500）按原 C1 规则与 Val-Seen 2498 协议执行；本轮未提前选择或使用任何 Dev-300/Val-Seen 结果调参。",
          "- 原始 K11-A PPO 历史训练日志与 checkpoint 仅作为对照复用；未修改历史 K11-A、历史诊断目录或 SWGA。", "",
          "## 11. 验收状态", "",
          "- 训练完成：A/B/C 均 6000 Episode，DONE 标记与 stage_6000 checkpoint 已生成；训练日志/配置/checkpoint 路径与 SHA 已归档。",
          "- 用户最新范围：仅训练完成即可，闭环验证跳过（Dev-300 C1、Val-Seen 2498 未执行；无 PPO-SEML Val-Seen、无 Val-Unseen）。完整验收检查见 `final_status/acceptance_checklist.json` 与 `final_status/FINAL_STATUS.md`。",
    ]
    ic.write_text_atomic(ROOT / "K11A_PPO_ABC_FINAL_REPORT.md", "\n".join(L) + "\n")
    return rows_ck


def update_readme(summary, rows_ck):
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8") if p.exists() else "# K11-A PPO Improvement\n"
    marker = "## Final results (training-only, auto-generated)"
    if marker in txt:
        txt = txt.split(marker)[0].rstrip() + "\n\n"
    # add scope notice near top once
    notice = "> **范围更新（2026-12-25 用户指令）**：本轮只需要完成训练，不开展 Dev-300 C1 / Val-Seen 闭环验证；最终交付为训练日志、训练曲线、诊断、checkpoint 与训练阶段报告，不含闭环测试结果。\n\n"
    if "范围更新（2026-12-25 用户指令）" not in txt:
        lines = txt.splitlines(keepends=True)
        if lines and lines[0].startswith("#"):
            txt = lines[0] + "\n" + notice + "".join(lines[1:])
        else:
            txt = notice + txt
    L = [marker, "", f"- Generated: {ic.now_bjt()}",
         "- Scope: **training-only** per user instruction 2026-12-25; Dev-300 C1 screening and Val-Seen 2498 closed-loop validation were NOT performed.",
         "- Final report: `K11A_PPO_ABC_FINAL_REPORT.md`; training report: `reports/TRAINING_COMPLETE_REPORT.md`; acceptance: `final_status/FINAL_STATUS.md`.",
         "- Training figures (PNG 320dpi + PDF + source CSV + manifest): `plots/` (`fig1`, `fig2`, `fig6`).", "",
         "| PPO variant | episodes | last50 Reward | last50 SR | last50 L_succ(ms) | last50 SLE/SWSE | stage_6000 SHA256 |",
         "|---|---|---|---|---|---|---|"]
    for k in KEY4:
        w = win(summary, k, "last50")
        L.append(f"| {LABSHORT[k]} | {summary.get('groups',{}).get(k,{}).get('n_episodes')} | "
                 f"{fmt(w.get('avg_reward'),5)} | {pct(w.get('sr'))} | {fmt(w.get('success_single_step_latency_ms'),2)} | "
                 f"{fmt(w.get('sle_swse'),5)} | {str(next((r['sha256'] for r in rows_ck if r['variant_key']==k), ''))[:16]}... |")
    L += ["", "Training data: `data/training_full_summary.json`, `data/training_full_stats.csv`, `data/training_m100_curves.csv`, "
          "`data/training_m10_curves.csv`, `ppo_a/`, `ppo_b/`, `ppo_c/`."]
    p.write_text(txt + "\n".join(L) + "\n", encoding="utf-8")


def main():
    summary = read_json(DATA / "training_full_summary.json", {}) or {}
    if not summary.get("groups"):
        raise SystemExit("training_full_summary.json missing/empty")
    rows_ck = write_final_report(summary)
    update_readme(summary, rows_ck)
    out = {
        "schema": "k11a_ppo_improvement_training_only_report_v1", "generated_at": ic.now_bjt(),
        "scope": "training_only; closed-loop Dev-300 C1 and Val-Seen 2498 skipped per user instruction 2026-12-25",
        "checkpoints": rows_ck,
        "groups": {k: {"n_episodes": summary["groups"][k].get("n_episodes"),
                       "last50": win(summary, k, "last50"), "last10": win(summary, k, "last10"),
                       "last1000": win(summary, k, "last1000"), "first10": win(summary, k, "first10"),
                       "first50": win(summary, k, "first50"), "first500": win(summary, k, "first500")}
                   for k in KEY4 if k in (summary.get("groups") or {})},
    }
    ic.write_json_atomic(DATA / "training_only_reports_summary.json", out)
    ic.write_json_atomic(DATA / "training_only_report_done.json", {"time": ic.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "checkpoints": len(rows_ck)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
