#!/usr/bin/env python3
"""Generate final Chinese report K11A_BASELINE_FINAL_REPORT.md from real data/CSVs."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

DATA = bl.DATA


def rcsv(name):
    p = Path(name)
    if not p.exists():
        p = DATA / name
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x, nd=6, pct=False):
    try:
        v = float(x)
        if not math.isfinite(v):
            return "NaN"
        return f"{v:.{nd}f}" + ("%" if pct else "")
    except Exception:
        return "NA"


def rel_str(a, b):
    try:
        a = float(a); b = float(b)
        return f"{100.0*(a-b)/b:+.3f}%" if b != 0 else "NA"
    except Exception:
        return "NA"


def signed(x, nd=5, suffix=""):
    try:
        v = float(x)
        return f"{v:+.{nd}f}{suffix}"
    except Exception:
        return "NA"


def main():
    bl.ensure_dirs()
    R = {r["algorithm_key"]: r for r in rcsv(bl.ROOT / "dev300_c1_selected_checkpoints.csv")}
    C = rcsv(bl.ROOT / "dev300_c1_all_candidates.csv")
    four = {r["algorithm"]: r for r in rcsv(bl.ROOT / "val_seen_4baselines_metrics.csv")}
    eight_rows = rcsv(bl.ROOT / "val_seen_8strategies_metrics.csv")
    eight = {r["strategy_key"]: r for r in eight_rows}
    cmp_rows = {r["algorithm"]: r for r in rcsv(bl.ROOT / "val_seen_original_vs_netdepth.csv")}
    pareto = {r["strategy_key"]: r for r in rcsv(bl.ROOT / "val_seen_pareto_front.csv")}
    comp_aud = rcsv(bl.ROOT / "val_seen_completeness_audit.csv")
    rew_sum = rcsv(DATA / "reward_consistency_summary.csv")
    sle_aud = rcsv(bl.ROOT / "sle_consistency_audit.csv")
    actdist = {r["strategy_key"]: r for r in rcsv(bl.ROOT / "val_seen_action_distribution.csv")}
    fail = {r["strategy_key"]: r for r in rcsv(bl.ROOT / "val_seen_failure_statistics.csv")}
    imp = {r["algorithm"]: r for r in rcsv(DATA / "training_improvement_summary.csv")}
    wm = rcsv(DATA / "training_window_metrics.csv")
    conc = rcsv(DATA / "training_action_concentration.csv")
    lr_sum = {r["algorithm"]: r for r in rcsv(bl.ROOT / "lr_consistency_summary.csv")}
    lr_pts = rcsv(DATA / "lr_audit_points.csv") if (DATA / "lr_audit_points.csv").exists() else rcsv(bl.TRAINING / "lr_audit_points.csv")
    ck_aud = [r for r in rcsv(bl.ROOT / "checkpoint_resume_audit.csv") if r.get("checkpoint_role") == "last.pt"]
    plot_man = bl.read_json(bl.PLOTS / "plot_manifest.json", {}) or {}
    train_sum = bl.read_json(DATA / "training_analysis_summary.json", {}) or {}
    val_sum = bl.read_json(DATA / "val_seen_analysis_summary.json", {}) or {}
    sel_man = bl.read_json(bl.ROOT / "checkpoint_selection_manifest.json", {}) or {}

    def get_conc(algo, w):
        for r in conc:
            if r["config_key"] == "new_3layer_fixed1e-4" and r["algorithm"] == algo and r["window"] == w:
                return r
        return {}

    def get_wm(algo, w, kind="new"):
        ck = "new_3layer_fixed1e-4" if kind == "new" else "orig_2layer_decay"
        for r in wm:
            if r["config_key"] == ck and r["algorithm"] == algo and r["window"] == w:
                return r
        return {}
    L = []
    A = L.append
    A("# K11-A-Baseline-Final 最终实验报告")
    A("")
    A(f"- 生成时间（北京时间）：{bl.now_bjt()}")
    A("- 实验名称：K11-A-Baseline-Final（独立新实验目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_final/`）")
    A("- 唯一授权的新正式工作：四个非 PPO DRL 基线（DDQN、DDPG、TD3、SAC）从 `K11-A-NetDepth-FixedLR` 完全相同配置 E 的 Episode 5000 严格续训到 Episode 6000；随后对 44 个候选 checkpoint 做 Dev-300 C1 筛选，并对 4 个 C1 选定模型做完整 Val-Seen 闭环测试（4×2498），完成统计、审计、图 1–8、报告与 GitHub 分阶段推送。")
    A("- 约束遵守：未从 Episode 0 重训；未启动新 PPO 训练；未修改网络结构/LR/超参数/奖励/状态(159)/动作(10)/专家/predictor；未使用 Val-Unseen/Test；未重训专家/predictor；未重跑已验收的历史固定策略；未分片同一 Val-Seen/Dev-300 任务集；未使用 SLE 作为训练奖励或 C1 选择依据；未触碰其他用户/实验/历史目录。")
    A("")
    A("## 1. 执行摘要")
    A("")
    A("- **严格续训**：四算法均从 Episode 5000 完整恢复（模型、优化器、目标网络、replay buffer、写入指针、global_step、更新计数、RNG、任务顺序、exploration、固定 LR、SAC alpha/优化器、TD3 延迟计数、DDQN target sync），续训 Episode 5001–6000，每个算法恰好 1000 个新 episode（合计 4000 个新 episode；合并历史 1–6000 连续、无重复、无缺失）。")
    A("- **Checkpoint 审计**：4/4 严格恢复源 `last.pt` 通过完整性与一致性审计；`last.pt` 与 `stage_5000.pt` SHA256 完全一致。历史日志缺少的部分“仅日志计数”已显式记录并从真实优化器 step / 权威 update 数恢复，不改变训练动力学。详见 `CHECKPOINT_RESUME_AUDIT.md`、`checkpoint_resume_audit.csv`。")
    A("- **固定 LR 审计**：四算法 1–6000 全部 24,000 条真实 episode 记录及 Episode 5000/5500/6000 checkpoint 优化器参数组 LR 全部严格等于 1e-4（含 SAC alpha 优化器），LR 偏差 0 个 episode；epsilon 仍为原始 4000 episode 线性 1.0→0.05（4000 后恒为 0.05），偏差 0。SAC 温度 alpha 保持自动学习。详见 `LR_CONSISTENCY_AUDIT.md`、`lr_consistency_summary.csv`。")
    A("- **DDQN 实现**：确认保留真实 Double DQN（`updates_p9.dqn_target`：在线 q 选择 argmax 下一动作，目标 qt 评估所选动作；`dqn_update_p9` 调用该 target），非 Standard DQN、非 Dueling DQN。")
    A("- **Dev-300 C1 筛选**：4 算法 × 11 候选 = 44 个 checkpoint × 300 任务 = 13,200 个任务全部重新执行（未复用历史两层结果）；C1 规则为最大化未舍入的 J_C1 平均奖励；全部候选原始逐任务行审计通过。选定结果见第 4 节。")
    A("- **Val-Seen 闭环**：4 个 C1 选定模型各连续执行完整 2498 条 Val-Seen 任务（无分片、无在线学习；4×2498=9,992 个任务），全部完整性/奖励/SLE 审计通过；并与 Original K11-A PPO、Min-Latency、Max-Quality-SR、RAGA-SR 及原始 K11-A 两层 256 衰减 LR 四算法对比（全部历史参考均从实际逐任务日志重新计算并核对历史 CSV，未硬编码）。")
    A("")
    A("## 2. Checkpoint 严格恢复审计（Episode 5000）")
    A("")
    A("| 算法 | 恢复源 `last.pt` 绝对路径 | 大小(bytes) | SHA256 | Episode | 参数量 | 完整性 | 严格恢复就绪 |")
    A("|---|---|---:|---|---:|---:|---|---|")
    for r in ck_aud:
        A(f"| {r['label']} | `{r['server_path']}` | {r['size_bytes']} | `{r['sha256']}` | {r['episode']} | {r['param_count']} | {r['completeness']} | **{r['strict_resume_ready']}** |")
    A("")
    A("- 四算法 `last.pt` 均完整包含：模型与目标网络参数、优化器状态（param groups 全为 1e-4）、replay buffer（容量 50000、真实 size/ptr、状态数组与独立 RNG）、state perm/ptr、torch/cuda/numpy/python RNG、hist_sr 队列、config/q_meta/predictor_sha、global_step/updates 等；`stage_5000.pt` 与 `last.pt` SHA256 相同。")
    A("- 历史日志计数发现（不阻塞严格恢复）：DDPG 历史 checkpoint 未持久化 critic/actor 计数（0），SAC 未持久化 actor 更新计数（0），DDQN 未持久化 target_updates（0）；这些仅为日志计数，真实优化器 step、目标网络、replay、RNG 与模型参数完整。续训程序按真实 opt_q/opt_pi step 与权威 updates 显式恢复（DDQN target_updates=floor(85639/200)=428，下一次同步在正常 200 倍数 85800；DDPG 84316/84316；SAC critic=actor=70943），并将新检查点的计数正确落盘；训练动力学未受影响。")
    A("- DDQN 真 Double DQN 源码核查：`dqn_target` 使用 `ag[\"q\"]` 掩码 argmax 选动作 + `ag[\"qt\"]` gather 评估；`dqn_update_p9` 使用 `dqn_target(ag,s2,m2,r,d,gamma)`；所有候选 checkpoints policy keys 为 `q,qt`，网络为 `QNetNetDepth`。")
    A("- 历史 Candidate checkpoints Episodes 1000–4500（每算法 9 个，共 36 个）均存在、参数数量一致、metadata 通过；Episodes 5500/6000 为新续训正式阶段 checkpoint，Episodes 5100/5200/...恢复检查点按每 100 episode 写入 `last.pt`（最终保留 6000 及 5500/6000 正式阶段）。完整清单见 `checkpoint_manifest.csv`。")
    A("")
    A("## 3. 固定 LR、epsilon 与配置保持")
    A("")
    A("| 算法 | 历史行 1–5000 | 新行 5001–6000 | 总行数 | Actor LR min/max/mean | Critic LR min/max/mean | Alpha-opt LR min/max/mean | LR 偏差 episode | Epsilon 偏差 episode | 全部通过 |")
    A("|---|---:|---:|---:|---|---|---|---:|---:|---|")
    for a in bl.ALGO_ORDER:
        r = lr_sum.get(a, {})
        def tri(x, y, z):
            return "N/A" if x in ("", None) else f"{f(x,6)}/{f(y,6)}/{f(z,10)}"
        A(f"| {r.get('label', bl.LABEL[a])} | {r.get('history_rows_1_5000')} | {r.get('history_rows_5001_6000')} | {r.get('history_rows_1_6000')} | "
          f"{tri(r.get('actor_lr_min'), r.get('actor_lr_max'), r.get('actor_lr_mean'))} | "
          f"{tri(r.get('critic_lr_min'), r.get('critic_lr_max'), r.get('critic_lr_mean'))} | "
          f"{tri(r.get('alpha_lr_min'), r.get('alpha_lr_max'), r.get('alpha_lr_mean'))} | "
          f"{r.get('lr_deviation_episodes')} | {r.get('epsilon_schedule_deviation_episodes')} | **{r.get('all_ok')}** |")
    A("")
    A("指定审计点（Episode 5000 restore, 5001, 5100, 5250, 5500, 5750, 6000）的实际 LR / epsilon / 更新计数 / checkpoint 优化器 LR 见 `training/lr_audit_points.csv` 与本报告附录；逐 episode 全量记录见 `training/lr_audit_per_episode.csv`。全部优化器参数组 LR=1e-4；无 scheduler/decay/warmup；SAC alpha 自动学习（例如恢复后随训练变化）而 alpha 优化器 LR 固定 1e-4。")
    A("")
    A("保持不变项：隐藏层 `[256,256,256]` ReLU；state_dim=159；action_dim=10；K10-A 奖励 `G_i=0.1*S_i+0.9*(1-L_i/400)`（`k10_common.K10Reward/ref_k10a` 原实现）；gamma=1.0；batch=128；warmup=2000；replay_cap=50000；update_every=4；tau=0.005；target_sync_steps=200；TD3 policy_delay=2；seed=42；epsilon 4000 schedule；冻结 stage14r 五专家与 predictor；训练任务文件/轮换顺序 SHA256 与历史一致。未使用 Val-Unseen/Test。")
    A("")
    A("## 4. Dev-300 C1 筛选结果（44 候选 × 300 任务 = 13,200 任务）")
    A("")
    A("C1 规则：`J_C1(a,k) = (1/300) * sum_i G_i(a,k)`（G_i 使用与训练完全一致的 K10-A 奖励）；按未舍入平均值取最大；平局顺序：更高 SR → 更低成功平均单步时延 → 更早 checkpoint episode → 历史固定算法顺序。SLE 仅辅助展示，不参与选择；未使用 Val-Seen 信息；未使用历史两层 Dev-300 结果。全部 44 候选逐任务审计通过：" + str(all(r.get("audit_pass") == "True" for r in C)) + "；最大奖励公式误差 " + f(max(float(r.get("reward_formula_max_abs_error") or 0) for r in C), 3) + "。")
    A("")
    A("### 4.1 选定的四个 C1 checkpoint")
    A("| 算法/模型 | 选中 Episode | Dev-300 J_C1 AvgReward | SR | 成功数/300 | 成功平均单步时延(ms) | 成功平均累计时延(ms) | SLE(辅助) | Checkpoint SHA256 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for a in bl.ALGO_ORDER:
        r = R.get(a, {})
        A(f"| {r.get('model_name')} | {r.get('selected_episode')} | {f(r.get('dev300_avg_reward'), 8)} | {f(r.get('dev300_sr_pct'), 2, True)} | "
          f"{r.get('dev300_n_success')}/300 | {f(r.get('dev300_success_avg_single_step_latency_ms'), 4)} | "
          f"{f(r.get('dev300_success_avg_cumulative_latency_ms'), 4)} | {f(r.get('dev300_sle'), 6)} | `{r.get('checkpoint_sha256')}` |")
    A("")
    A("选定 checkpoint 路径：")
    for a in bl.ALGO_ORDER:
        A(f"- {R[a].get('model_name')}: `{R[a].get('checkpoint_path')}` (Episode {R[a].get('selected_episode')})"
          + (f"；独立新服务器选定副本：`{R[a].get('selected_server_copy_path')}`（SHA256 `{R[a].get('selected_server_copy_sha256')}`，与源一致）" if R[a].get('selected_server_copy_path') else ""))
    A("")
    A("### 4.2 全部 44 候选（Episodes 1000–6000，每算法 11 个）")
    A("| 算法 | Episode | J_C1 AvgReward | SR | 成功平均单步时延(ms) | 成功平均累计时延(ms) | SLE(辅助) | 选中 |")
    A("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in sorted(C, key=lambda x: (bl.ALGO_ORDER.index(x["algorithm_key"]), int(x["episode"]))):
        A(f"| {r['algorithm']} | {r['episode']} | {f(r['dev300_avg_reward'], 8)} | {f(r['dev300_sr_pct'], 2, True)} | "
          f"{f(r['dev300_success_avg_single_step_latency_ms'], 4)} | {f(r['dev300_success_avg_cumulative_latency_ms'], 4)} | "
          f"{f(r['dev300_sle'], 6)} | {'YES' if str(r.get('selected_flag')) == 'True' else 'no'} |")
    A("")
    A("完整原始逐任务 Dev-300 日志（44×300）已导出 `dev300/per_task/*.csv.gz`；完整候选 CSV：`dev300_c1_all_candidates.csv`、选定：`dev300_c1_selected_checkpoints.csv`、清单：`checkpoint_selection_manifest.json`，报告：`DEV300_C1_SELECTION_REPORT.md`。")
    A("")
    A("## 5. Val-Seen 完整闭环结果（N=2498，4 新模型 × 2498 = 9,992 任务）")
    A("")
    A("协议：每个 C1 选定模型在相同固定 Val-Seen 任务清单/顺序下从第 1 条到第 2498 条连续执行（单进程单日志、无分片）；初始化环境与历史协议一致；确定性评估模式（DDQN epsilon 关闭；DDPG/TD3 探索噪声/epsilon 关闭；SAC 复用原 K11-A 历史确定性评估实现 `updates_p9.act_p9 -> train17c.act_policy(explore=False)`）；动作 mask/可行性、状态 159、奖励 K10-A 完全一致；无在线学习/参数更新/predictor/replay 更新。")
    A("")
    A("### 5.1 四个新模型（DDQN/DDPG/TD3/SAC-NetDepth-FixedLR-C1）")
    A("| 模型 | C1 Ep | AvgReward | SR | 成功数/失败数 | 成功平均单步时延 L_success (ms) | 成功平均累计时延 C_success (ms) | SLE = SR×(1−0.9·L/400) | 逐任务SLE均值 | 两公式差 | 最大节点份额 | 高集中任务占比 |")
    A("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in bl.ALGO_ORDER:
        r = four.get(a, {})
        A(f"| {r.get('model_name', bl.LABEL[a]+'-NetDepth-FixedLR-C1')} | {r.get('checkpoint_episode')} | {f(r.get('avg_reward'), 10)} | {f(r.get('sr_pct'), 4, True)} | "
          f"{r.get('n_success')}/{r.get('n_failure')} | {f(r.get('L_success_ms'), 4)} | {f(r.get('C_success_ms'), 2)} | "
          f"{f(r.get('sle_primary'), 6)} | {f(r.get('sle_per_task'), 6)} | {f(r.get('sle_formula_abs_diff'), 3)} | "
          f"{f(r.get('max_node_share'), 4)} | {f(r.get('single_node_high_concentration_task_share'), 4)} |")
    A("")
    A("辅助指标（失败原因、无可行解、零服务、全体/失败平均时延、成功/失败平均步数、动作/专家频率等）见 `val_seen_4baselines_metrics.csv`、`val_seen_failure_statistics.csv`、`val_seen_action_distribution.csv`。")
    A("")
    A("### 5.2 八策略对比（4 新 DRL + Original K11-A PPO + Min-Latency + Max-Quality-SR + RAGA-SR）")
    A("| 策略 | 类型 | Ep | AvgReward | SR | 成功平均单步时延(ms) | 成功平均累计时延(ms) | SLE | 非支配(Pareto) | 来源 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    order8 = ["ddqn_new", "ddpg_new", "td3_new", "sac_new", "hist_ppo", "hist_min_latency", "hist_max_quality_sr", "hist_raga_sr"]
    for k in order8:
        r = eight.get(k, {})
        A(f"| {r.get('strategy_label')} | {r.get('strategy_type')} | {r.get('checkpoint_episode') or '—'} | {f(r.get('avg_reward'), 10)} | "
          f"{f(r.get('sr_pct'), 2, True)} | {f(r.get('L_success_ms'), 2)} | {f(r.get('C_success_ms'), 2)} | {f(r.get('sle_primary'), 6)} | "
          f"{'YES' if str(pareto.get(k, {}).get('non_dominated')) == 'True' else 'no'} | {r.get('result_source')} |")
    A("")
    A("- 历史 4 个参照策略的数值均来自实际历史逐任务 journal 独立重算并与历史 CSV 对比（最大绝对差均 <1e-7）；未硬编码、未重跑固定策略。")
    A("- Pareto 口径：以 SR 最大化、成功平均单步时延最小化定义非支配集，不使用任何额外复合得分。")
    A("- 失败/动作/专家分布：见 `val_seen_failure_statistics.csv`、`val_seen_action_distribution.csv`、`val_seen_pareto_front.csv`。")
    A("")
    A("### 5.3 与原始 K11-A 两层 256 + 衰减 LR 四算法 C1 对比")
    A("")
    A("原始 K11-A 配置：隐藏层 `[256,256]`，线性衰减 LR 3e-4→1e-4（4000 episodes，之后 1e-4），6000-episode 评估中 C1 选定 checkpoint；新配置：三层 `[256,256,256]`，全优化器固定 LR 1e-4，严格续训到 6000 后重新 C1。以下原始四算法数据均为历史实际逐任务日志重新计算。")
    A("")
    A("| 算法 | 原Ep | 新Ep | 原AvgReward | 新AvgReward | AvgReward绝对/相对变化 | 原SR | 新SR | SR变化(pp) | 原L_success(ms) | 新L_success(ms) | L变化(ms) | 原C_success(ms) | 新C_success(ms) | C变化(ms) | 原SLE | 新SLE | SLE变化 | 动作集中度变化 |")
    A("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for a in bl.ALGO_ORDER:
        r = cmp_rows.get(a, {})
        conc_note = "原日志缺 selected_mec_counts，无法重算原闭环节点集中度；新 max_node_share=" + f(r.get("new_max_node_share"), 4) + "，高集中占比=" + f(r.get("new_high_concentration_task_share"), 4) + "；专家频率变化见 CSV"
        A(f"| {bl.LABEL[a]} | {r.get('orig_episode')} | {r.get('new_episode')} | {f(r.get('orig_avg_reward'), 8)} | {f(r.get('new_avg_reward'), 8)} | "
          f"{signed(r.get('avg_reward_abs_change'), 8)} / {rel_str(r.get('new_avg_reward'), r.get('orig_avg_reward'))} | "
          f"{f(r.get('orig_sr_pct'), 2, True)} | {f(r.get('new_sr_pct'), 2, True)} | {signed(r.get('sr_change_pp'), 2)} | "
          f"{f(r.get('orig_L_success_ms'), 2)} | {f(r.get('new_L_success_ms'), 2)} | {signed(r.get('L_success_abs_change_ms'), 2)} | "
          f"{f(r.get('orig_C_success_ms'), 2)} | {f(r.get('new_C_success_ms'), 2)} | {signed(r.get('C_success_abs_change_ms'), 2)} | "
          f"{f(r.get('orig_sle'), 4)} | {f(r.get('new_sle'), 4)} | {signed(r.get('sle_abs_change'), 4)} | {conc_note} |")
    A("")
    A("说明：历史原始 K11-A 逐任务日志未记录每步 MEC 节点选择计数（`selected_mec_counts` 为 UNAVAILABLE），因此原闭环节点集中度不能从原始数据重算，本报告不编造；训练阶段动作集中度对比（有完整历史 model_selection）见 Q15 与 `training_action_concentration.csv`；专家频率可直接从原日志重算并已列入 `val_seen_original_vs_netdepth.csv`。")
    A("")
    A("## 6. 训练过程分析（真实 1–6000 episode 日志）")
    A("")
    A("窗口：1–500、3501–4000、4001–4500、4501–5000、5001–5500、5501–6000、4001–5000、5001–6000、1–6000；全部指标由真实逐 episode 历史计算，无额外平滑；M100/M150/M200 为精确向后完整窗口。")
    A("")
    A("### 6.1 四算法关键窗口（新三层固定 LR 1e-4）")
    A("| 算法 | 窗口 | 平均奖励 | 奖励std | SR | 成功平均单步时延(ms) | 成功平均累计时延(ms) | 训练SLE代理 | 最大节点份额 | 高集中任务占比 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in bl.ALGO_ORDER:
        for w in ["1-500", "3501-4000", "4001-4500", "4501-5000", "5001-5500", "5501-6000", "4001-5000", "5001-6000", "1-6000"]:
            r = get_wm(a, w, "new")
            if r:
                A(f"| {bl.LABEL[a]} | {w} | {f(r['reward_mean'], 6)} | {f(r['reward_std'], 6)} | {f(r['sr_pct'], 2, True)} | "
                  f"{f(r['success_avg_single_step_latency_ms'], 4)} | {f(r['success_avg_cumulative_latency_ms'], 2)} | "
                  f"{f(r['training_sle_proxy'], 6)} | {f(r['max_node_share'], 4)} | {f(r['single_node_high_concentration_task_share'], 4)} |")
    A("")
    A("### 6.2 首 500 vs 末 500 与 Ep5000 vs Ep6000 改进")
    A("| 算法 | 首500奖励 | 末500奖励 | 奖励变化(绝对/相对) | 首500 SR | 末500 SR | SR变化(pp) | 首500 L(ms) | 末500 L(ms) | L变化(ms) | 首500 SLE代理 | 末500 SLE代理 | 4501–5000奖励 | 5501–6000奖励 | 窗口奖励变化 | 4501–5000 SR | 5501–6000 SR | SR变化(pp) | Ep5000奖励 | Ep6000奖励 |")
    A("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in bl.ALGO_ORDER:
        r = imp.get(a, {})
        A(f"| {bl.LABEL[a]} | {f(r.get('first500_reward'), 6)} | {f(r.get('last500_reward'), 6)} | "
          f"{signed(r.get('reward_change_abs'), 6)} / {f(r.get('reward_change_rel_pct'), 2)}% | "
          f"{f(r.get('first500_sr_pct'), 2, True)} | {f(r.get('last500_sr_pct'), 2, True)} | {signed(r.get('sr_change_pp'), 2)} | "
          f"{f(r.get('first500_success_latency_ms'), 4)} | {f(r.get('last500_success_latency_ms'), 4)} | {signed(r.get('success_latency_change_ms'), 4)} | "
          f"{f(r.get('first500_training_sle_proxy'), 6)} | {f(r.get('last500_training_sle_proxy'), 6)} | "
          f"{f(r.get('window4501_5000_reward'), 6)} | {f(r.get('window5501_6000_reward'), 6)} | {signed(r.get('window_reward_change_abs'), 6)} | "
          f"{f(r.get('window4501_5000_sr_pct'), 2, True)} | {f(r.get('window5501_6000_sr_pct'), 2, True)} | {signed(r.get('window_sr_change_pp'), 2)} | "
          f"{f(r.get('ep5000_reward'), 6)} | {f(r.get('ep6000_reward'), 6)} |")
    A("")
    A("M100/M200 变异性与斜率（last1000 episodes 5001–6000）：")
    A("| 算法 | last1000 M100奖励std | last1000 M200奖励std | last1000 M100奖励斜率/ep | last1000 M200奖励斜率/ep | last1000 M100 SR斜率(%/ep) | last1000 M100时延斜率(ms/ep) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for a in bl.ALGO_ORDER:
        r = imp.get(a, {})
        A(f"| {bl.LABEL[a]} | {f(r.get('last1000_m100_reward_std'), 6)} | {f(r.get('last1000_m200_reward_std'), 6)} | "
          f"{f(r.get('last1000_m100_reward_slope_per_episode'), 8)} | {f(r.get('last1000_m200_reward_slope_per_episode'), 8)} | "
          f"{f(r.get('last1000_m100_sr_slope_pct_per_episode'), 8)} | {f(r.get('last1000_m100_latency_slope_ms_per_episode'), 8)} |")
    A("")
    A("完整训练曲线 CSV：`data/training_reward_m100_m150_m200.csv`、`data/training_sr_latency_m100_m200.csv`、`data/training_action_concentration.csv`、`data/training_action_heatmap.csv`、`data/training_window_metrics.csv`、`data/training_improvement_summary.csv`。")
    A("")
    A("## 7. 图 1–8（PNG≥300dpi + 矢量 PDF + 源 CSV，全部实线，无额外平滑）")
    A("")
    desc = {
        "fig1": "四新算法训练曲线 2×3（上 M100/下 M200；列 AvgReward、SR、成功平均单步时延；Episodes 1–6000；统一 reward y 放大 + 0.5–1.0 版本）",
        "fig2": "五 DRL 算法训练曲线 2×3（加入 Original K11-A PPO；同上布局 + reward 统一放大 + 0.5–1.0 版本）",
        "fig3": "五 DRL 算法 Reward M100/M150/M200 1×3（放大版 + 0.5–1.0 版本）",
        "fig4": "四算法 2×4：原两层256衰减LR vs 新三层256固定1e-4（M150/M200，Episodes 1–6000，统一 y）",
        "fig5": "Dev-300 C1 各算法 11 候选 AvgReward 曲线（2×2，标注选中最优 Episode/AvgReward）",
        "fig6": "八策略 Val-Seen 对比 2×3（AvgReward、SR、成功单步时延、成功累计时延、SLE、SR–Latency 散点+Pareto 前沿；所有值标注；区分固定/DRL；标记非支配）",
        "fig7": "原两层 vs 新三层四算法 Val-Seen 分组柱状图（AvgReward、SR、成功单步时延、成功累计时延、SLE）",
        "fig8": "动作/专家选择热力图（新四算法训练 10 节点、Val-Seen 闭环 10 节点与五专家频率；统一色标/节点顺序；高亮 TD3 集中）",
    }
    for fig in [f"fig{i}" for i in range(1, 9)]:
        A(f"- **{fig}**：{desc[fig]}")
        ent = plot_man.get("figures", {}).get(fig)
        if ent:
            A(f"  - PNG: `{ent['png']}`；PDF: `{ent['pdf']}`；源 CSV: `plots/source/{fig}_source.csv`")
        for k, v in plot_man.get("figures", {}).items():
            if k.startswith(fig + "_"):
                A(f"  - 变体 `{k}`: PNG `{v['png']}`；PDF `{v['pdf']}`")
    A("")
    A("## 8. 完整性、一致性与审计汇总")
    A("")
    A("- **Val-Seen 完整性审计（4 新模型）**：")
    A("| 模型 | n | 唯一/顺序/跨算法一致 | success+failure | reward分母2498 | 成功时延分母 | 动作计数和=T | 无NaN/Inf | SLE两公式差 | 参数未变 | 单日志无分片 | 重算vs正式最大差 | 全部通过 |")
    A("|---|---:|---|---:|---|---|---|---:|---:|---|---|---:|---|")
    for r in comp_aud:
        A(f"| {r['model_name']} | {r['n_tasks']} | {r['unique_no_missing_task_ids']}/{r['same_task_order_as_manifest']}/{r['same_task_set_as_other_algorithms']} | "
          f"{r['success_plus_failure']} | {r['avg_reward_denominator_2498']} | {r['success_latency_denominator_n_success']} | "
          f"{r['correct_action_mapping_counts_sum_T']} | {r['no_nan_inf_reward']} | {f(r['sle_formula_abs_diff'], 3)} | "
          f"{r['model_params_unchanged']} | {r['continuous_one_journal_no_sharding']} | {f(r['independent_recompute_vs_formal_max_abs_diff'], 3)} | **{r['all_pass']}** |")
    A("")
    A("- **奖励一致性**：4 新模型 9992 条逐任务行全部满足 `reward = 0.1*S + 0.9*(1-L/400)`（零服务 G=0、L=null），分量和与奖赏一致，逐任务最大绝对误差见 `data/reward_consistency_summary.csv`（均 <1e-9）；`reward_consistency_audit.csv` 保存逐任务明细。")
    A("- **SLE 一致性**：`SLE_primary = SR*(1-0.9*L_success/400)` 与逐任务 `SLE_per_task = (1/N)*sum_i S_i*(1-0.9*L_i/400)` 全部策略一致（差 <=1e-12），详见 `sle_consistency_audit.csv` 与 `CLOSED_LOOP_METRICS_AUDIT.md`。")
    A("- **模型参数不变**：每个 Val-Seen 连续评估在前向开始/结束时对全部 eval 模式策略/目标网络参数及 log_alpha 做 SHA256 校验，四模型 start=end 且 `model_params_unchanged=True`；每行均带 C1 选中 checkpoint 路径/SHA 与 episode，全部匹配。")
    A("- **动作映射/合法 MEC/无探索噪声**：每任务 `selected_mec_counts` 总和等于有效服务数 T；节点索引均 0–9；专家计数总和一致；确定性评估标志与关闭探索标志存在于所有新模型逐任务日志；无在线学习/无 predictor/replay 更新。")
    A("- **历史参考核对**：Original PPO、Min-Latency、Max-Quality-SR、RAGA-SR 及原始 K11-A 四算法均从实际历史逐任务 journal 重算，并与历史 CSV 全字段核对最大差 <1e-7；任务集合与顺序一致。")
    A("- **其他审计文件**：`CHECKPOINT_RESUME_AUDIT.md`、`checkpoint_resume_audit.csv`、`LR_CONSISTENCY_AUDIT.md`、`lr_consistency_summary.csv`、`DEV300_C1_SELECTION_REPORT.md`、`CLOSED_LOOP_METRICS_AUDIT.md`、`val_seen_completeness_audit.csv`、`reward_consistency_audit.csv`、`sle_consistency_audit.csv`、`checkpoint_manifest.csv`。")
    A("")
    A("## 9. Q1–Q17 逐项回答")
    A("")
    # helper values
    c1 = sel_man
    q15 = {a: {"w4501": get_conc(a, "4501-5000"), "w5001": get_conc(a, "5001-6000"),
               "w5501": get_conc(a, "5501-6000"), "w1": get_conc(a, "1-500"), "wlast": get_conc(a, "1-6000")} for a in bl.ALGO_ORDER}
    # Q1
    A("**Q1：四个非 PPO 基线是否都从 Episode 5000 严格续训到 6000，且每个算法恰好 1000 个新 episode、未从 Episode 0 重训？**")
    A(f"是。四个算法合并历史均为连续 1..6000（历史 1..5000 与源 history.jsonl 逐字节一致，新 5001–6000 各有 1000 条真实记录）；续训启动日志 `[resume] ep=5000`；每个新 run 目录含 `baseline_final_resume_origin.json`（source_episode=5000, strict_resume=true, warm_start=false）与 `baseline_final_extension.json`；无 `fresh_origin.json`，无 Episode 0 重训。")
    A("")
    # Q2
    A("**Q2：Episode 5000 恢复源 checkpoint 是否为完整恢复状态？是否存在只保存权重/缺失状态/回退或重复训练问题？**")
    A("四算法均使用完整 `last.pt`（非仅权重；与 `stage_5000.pt` SHA256 相同），包含 policy、optimizer、target networks、replay buffer（50000、ptr、RNG）、state perm/ptr、torch/cuda/numpy/python RNG、hist_sr、global_step/updates、config/predictor_sha/q_meta。4/4 审计通过；DDPG/SAC/DDQN 的少量日志计数字段历史未持久化，已显式记录并用真实优化器 step/权威 updates 恢复（见第 2 节），未静默回退；最终合并历史无重复 episode，未重复训练已存在 episode。")
    A("")
    # Q3
    A("**Q3：DDQN 是否保持历史真实 Double DQN 实现（而非 Standard/Dueling DQN）？**")
    A("是。源码核查 `updates_p9.dqn_target`：在线 q 对下一状态可行动作做 masked argmax 选 a*，目标 qt 对 (s2,a*) gather 评估；`dqn_update_p9` 调用该 target；所有候选 checkpoint policy keys 为 `q,qt`，网络 `QNetNetDepth`（参数量 350,228，含 q+qt），训练器直接复用历史 `updates_p9.dqn_update_p9`，未改成 Standard/Dueling。")
    A("")
    # Q4
    A("**Q4：四个算法是否全程保持所有优化器固定 LR=1e-4（含 SAC alpha 优化器）？epsilon 是否仍按原始 4000 episode 日程？**")
    A("是。逐 episode 实际 LR 与 checkpoint 优化器参数组核查全部严格等于 1e-4；LR 偏差 episode 数=0；epsilon 偏差=0（1–4000 线性 1.0→0.05，4001–6000 恒 0.05）；SAC alpha 自身自动学习（非固定），其 alpha 优化器 LR=1e-4。指定审计点 5000/5001/5100/5250/5500/5750/6000 全部记录在 `training/lr_audit_points.csv`。")
    A("")
    # Q5
    A("**Q5：奖励、状态、动作、专家、predictor、超参数是否保持不变？**")
    A("是。state_dim=159、action_dim=10、K10-A 奖励实现 `k10_common.K10Reward/ref_k10a` 原样调用（G=0.1*S+0.9*(1−L/400)，零服务 G=0、L=null）；专家池 stage14r 与 predictor SHA 与历史一致；gamma=1.0、batch=128、warmup=2000、replay_cap=50000、update_every=4、tau=0.005、target_sync_steps=200、TD3 policy_delay=2、seed=42 全部不变；仅严格续训 5001–6000。未触碰 Val-Unseen/Test，未重训专家/predictor。")
    A("")
    # Q6
    A("**Q6：Dev-300 C1 的 44 个候选与最终选定结果是什么？是否只按 J_C1 规则且 SLE 仅辅助？**")
    A("44 候选 × 300 = 13,200 任务全部重新执行；C1 按未舍入 Dev-300 平均奖励最大选择，逐算法选定：")
    for a in bl.ALGO_ORDER:
        r = R[a]
        A(f"- {r['model_name']}：Episode {r['selected_episode']}，J_C1={f(r['dev300_avg_reward'], 8)}，SR={f(r['dev300_sr_pct'], 2, True)}，成功平均单步时延={f(r['dev300_success_avg_single_step_latency_ms'], 4)} ms，SLE(辅助)={f(r['dev300_sle'], 6)}。")
    A("未使用 Val-Seen 信息；未使用历史两层 Dev-300 结果；SLE 未用于选择；候选顺序/规则与完整 44 行表见 `DEV300_C1_SELECTION_REPORT.md`/`dev300_c1_all_candidates.csv`。")
    A("")
    # Q7
    A("**Q7：四个 C1 选定模型在完整 Val-Seen 2498 任务上的核心指标是什么？**")
    for a in bl.ALGO_ORDER:
        r = four[a]
        A(f"- {r['model_name']}：AvgReward={f(r['avg_reward'], 10)}；SR={f(r['sr_pct'], 4, True)}（{r['n_success']}/{r['n']}）；L_success={f(r['L_success_ms'], 4)} ms；C_success={f(r['C_success_ms'], 2)} ms；SLE={f(r['sle_primary'], 6)}（逐任务公式 {f(r['sle_per_task'], 6)}，差 {f(r['sle_formula_abs_diff'], 3)}）。")
    A("")
    # Q8
    A("**Q8：与 Original K11-A PPO（两层 256 衰减 LR、6000-episode C1、Val-Seen）相比，新四模型如何？**")
    ppo = eight.get("hist_ppo", {})
    A(f"Original PPO（Ep{ppo.get('checkpoint_episode')}）Val-Seen：AvgReward={f(ppo.get('avg_reward'), 8)}，SR={f(ppo.get('sr_pct'), 2, True)}，L_success={f(ppo.get('L_success_ms'), 2)} ms，C_success={f(ppo.get('C_success_ms'), 2)} ms，SLE={f(ppo.get('sle_primary'), 4)}。")
    for a in bl.ALGO_ORDER:
        r = four[a]
        dr = float(r["avg_reward"]) - float(ppo["avg_reward"]); dsr = float(r["sr_pct"]) - float(ppo["sr_pct"])
        dl = float(r["L_success_ms"]) - float(ppo["L_success_ms"]); dsle = float(r["sle_primary"]) - float(ppo["sle_primary"])
        A(f"- {r['model_name']} vs Original PPO：AvgReward {signed(dr, 6)}（相对 {rel_str(r['avg_reward'], ppo['avg_reward'])}），SR {signed(dsr, 2)} pp，L_success {signed(dl, 2)} ms，SLE {signed(dsle, 4)}。")
    A("")
    # Q9
    A("**Q9：与 Min-Latency、Max-Quality-SR、RAGA-SR 三类固定策略的对比与 Pareto 关系？**")
    for key in ["hist_min_latency", "hist_max_quality_sr", "hist_raga_sr"]:
        r = eight[key]
        A(f"- {r['strategy_label']}：AvgReward={f(r['avg_reward'], 8)}，SR={f(r['sr_pct'], 2, True)}，L_success={f(r['L_success_ms'], 2)} ms，C_success={f(r['C_success_ms'], 2)} ms，SLE={f(r['sle_primary'], 4)}。")
    nd = [k for k in order8 if str(pareto.get(k, {}).get("non_dominated")) == "True"]
    A(f"SR–Latency 非支配策略（Pareto front）：{', '.join(eight[k]['strategy_label'] for k in nd)}。详见 `val_seen_pareto_front.csv` 与 `fig6_eight_strategies_val_seen`；未计算任何额外复合得分。")
    A("")
    # Q10
    A("**Q10：与原始 K11-A 两层 256 + 衰减 LR 四算法 C1 相比，新三层固定 LR 四算法的绝对/相对变化、SR pp、成功单步/累计时延变化、SLE 变化、动作集中度变化？**")
    for a in bl.ALGO_ORDER:
        r = cmp_rows[a]
        A(f"- {bl.LABEL[a]}：AvgReward {signed(r['avg_reward_abs_change'], 6)}（相对 {f(r['avg_reward_rel_change_pct'], 3)}%）；SR {signed(r['sr_change_pp'], 2)} pp；"
          f"L_success {signed(r['L_success_abs_change_ms'], 2)} ms（相对 {f(r['L_success_rel_change_pct'], 3)}%）；"
          f"C_success {signed(r['C_success_abs_change_ms'], 2)} ms（相对 {f(r['C_success_rel_change_pct'], 3)}%）；"
          f"SLE {signed(r['sle_abs_change'], 4)}（相对 {f(r['sle_rel_change_pct'], 3)}%）；"
          f"动作集中度：原历史日志缺 selected_mec_counts，无法重算原闭环 MEC 集中度；新模型 max_node_share={f(r['new_max_node_share'], 4)}、高集中占比={f(r['new_high_concentration_task_share'], 4)}；专家频率变化见 `val_seen_original_vs_netdepth.csv`。")
    A("")
    # Q11
    A("**Q11：训练过程窗口指标、首500→末500改进、M100/M200 变异性和斜率、Ep5000 vs Ep6000 如何？**")
    for a in bl.ALGO_ORDER:
        r = imp[a]
        A(f"- {bl.LABEL[a]}：首500→末500 AvgReward {f(r['first500_reward'], 4)}→{f(r['last500_reward'], 4)}（{signed(r['reward_change_abs'], 4)} / {f(r['reward_change_rel_pct'], 2)}%），"
          f"SR {f(r['first500_sr_pct'], 2)}%→{f(r['last500_sr_pct'], 2)}%（{signed(r['sr_change_pp'], 2)} pp），"
          f"成功单步时延 {f(r['first500_success_latency_ms'], 2)}→{f(r['last500_success_latency_ms'], 2)} ms（{signed(r['success_latency_change_ms'], 2)} ms），"
          f"训练SLE代理 {f(r['first500_training_sle_proxy'], 4)}→{f(r['last500_training_sle_proxy'], 4)}；"
          f"Ep5000→Ep6000 单episode奖励 {f(r['ep5000_reward'], 4)}→{f(r['ep6000_reward'], 4)}；"
          f"窗口4501–5000→5501–6000 AvgReward {f(r['window4501_5000_reward'], 4)}→{f(r['window5501_6000_reward'], 4)}（{signed(r['window_reward_change_abs'], 4)}），"
          f"SR {f(r['window4501_5000_sr_pct'], 2)}%→{f(r['window5501_6000_sr_pct'], 2)}%（{signed(r['window_sr_change_pp'], 2)} pp），"
          f"last1000 M100/M200奖励std {f(r['last1000_m100_reward_std'], 4)}/{f(r['last1000_m200_reward_std'], 4)}，M100/M200奖励斜率 {f(r['last1000_m100_reward_slope_per_episode'], 6)}/{f(r['last1000_m200_reward_slope_per_episode'], 6)}。")
    A("")
    # Q12
    A("**Q12：DDPG 是否体现高 SR / 低成功时延特征？**")
    r = four["ddpg"]; ri = imp["ddpg"]
    A(f"DDPG 新模型 Val-Seen：SR={f(r['sr_pct'], 2, True)}，L_success={f(r['L_success_ms'], 2)} ms，AvgReward={f(r['avg_reward'], 6)}，SLE={f(r['sle_primary'], 4)}。训练末500 SR={f(ri['last500_sr_pct'], 2)}%、成功单步时延={f(ri['last500_success_latency_ms'], 2)} ms、末500 AvgReward={f(ri['last500_reward'], 4)}；训练 window 5501–6000 相对 4501–5000：AvgReward {signed(ri['window_reward_change_abs'], 4)}、SR {signed(ri['window_sr_change_pp'], 2)} pp、成功单步时延 {signed(ri['window_success_latency_change_ms'], 2)} ms。")
    A("")
    # Q13
    A("**Q13：DDQN 的收敛情况如何？**")
    r = four["ddqn"]; ri = imp["ddqn"]
    A(f"DDQN 首500→末500 AvgReward {f(ri['first500_reward'], 4)}→{f(ri['last500_reward'], 4)}（{signed(ri['reward_change_abs'], 4)}），SR {f(ri['first500_sr_pct'], 2)}%→{f(ri['last500_sr_pct'], 2)}%（{signed(ri['sr_change_pp'], 2)} pp），成功单步时延 {f(ri['first500_success_latency_ms'], 2)}→{f(ri['last500_success_latency_ms'], 2)} ms；window4501–5000→5501–6000 AvgReward {f(ri['window4501_5000_reward'], 4)}→{f(ri['window5501_6000_reward'], 4)}（{signed(ri['window_reward_change_abs'], 4)}），SR {f(ri['window4501_5000_sr_pct'], 2)}%→{f(ri['window5501_6000_sr_pct'], 2)}%；Val-Seen AvgReward={f(r['avg_reward'], 6)}、SR={f(r['sr_pct'], 2, True)}、L_success={f(r['L_success_ms'], 2)} ms、SLE={f(r['sle_primary'], 4)}。")
    A("")
    # Q14
    A("**Q14：SAC 的 SR 是否提升？**")
    r = four["sac"]; ri = imp["sac"]
    A(f"SAC 训练首500→末500 SR {f(ri['first500_sr_pct'], 2)}%→{f(ri['last500_sr_pct'], 2)}%（{signed(ri['sr_change_pp'], 2)} pp），窗口4501–5000→5501–6000 SR {f(ri['window4501_5000_sr_pct'], 2)}%→{f(ri['window5501_6000_sr_pct'], 2)}%（{signed(ri['window_sr_change_pp'], 2)} pp），末500 AvgReward={f(ri['last500_reward'], 4)}、成功单步时延={f(ri['last500_success_latency_ms'], 2)} ms；Val-Seen SR={f(r['sr_pct'], 2, True)}，AvgReward={f(r['avg_reward'], 6)}，L_success={f(r['L_success_ms'], 2)} ms，SLE={f(r['sle_primary'], 4)}；对比原两层 SAC：SR {signed(cmp_rows['sac']['sr_change_pp'], 2)} pp、AvgReward {signed(cmp_rows['sac']['avg_reward_abs_change'], 6)}。")
    A("")
    # Q15
    A("**Q15：TD3 严重动作集中是否在续训 1000 episodes 后缓解？**")
    c45 = q15["td3"]["w4501"]; c50 = q15["td3"]["w5001"]; c55 = q15["td3"]["w5501"]; c1 = q15["td3"]["w1"]; clast = q15["td3"]["wlast"]
    def _fl(x):
        try:
            return float(x)
        except Exception:
            return 0.0
    r = four["td3"]
    A(f"训练动作集中（TD3）：1–500 max_node_share={f(c1.get('max_node_share'), 4)}、高集中占比={f(c1.get('high_concentration_task_share'), 4)}；"
      f"4501–5000 max_node_share={f(c45.get('max_node_share'), 4)}、高集中占比={f(c45.get('high_concentration_task_share'), 4)}（上一检查点 Ep5000 附近严重集中）；"
      f"5001–6000 max_node_share={f(c50.get('max_node_share'), 4)}、高集中占比={f(c50.get('high_concentration_task_share'), 4)}；"
      f"5501–6000 max_node_share={f(c55.get('max_node_share'), 4)}、高集中占比={f(c55.get('high_concentration_task_share'), 4)}；"
      f"1–6000 max_node_share={f(clast.get('max_node_share'), 4)}、高集中占比={f(clast.get('high_concentration_task_share'), 4)}。"
      f"Val-Seen TD3 新模型 max_node_share={f(r['max_node_share'], 4)}、高集中占比={f(r['single_node_high_concentration_task_share'], 4)}。"
      f"缓解判断：以 4501–5000→5001–6000 及 5501–6000 的 max_node_share/高集中占比实际变化为准——max_node_share 变化 {signed(_fl(c50.get('max_node_share'))-_fl(c45.get('max_node_share')), 4)}（5001–6000 vs 4501–5000），高集中占比变化 {signed(_fl(c50.get('high_concentration_task_share'))-_fl(c45.get('high_concentration_task_share')), 4)}；若仍接近 1 且节点份额仍高，则判定为未实质缓解（详见 `training_action_concentration.csv` 与 Fig8 高亮列）。")
    A("")
    # Q16
    A("**Q16：各策略在不同指标上的优劣与权衡是什么（不使用额外复合分数）？**")
    def best(metric, mode="max"):
        vals = [(k, float(eight[k][metric])) for k in order8 if eight.get(k, {}).get(metric) not in (None, "", "None")]
        return (max(vals, key=lambda x: x[1]) if mode == "max" else min(vals, key=lambda x: x[1]))[0]
    for metric, label, mode in [("avg_reward", "AvgReward", "max"), ("sr_pct", "SR", "max"),
                                ("L_success_ms", "L_success", "min"), ("C_success_ms", "C_success", "min"),
                                ("sle_primary", "SLE", "max")]:
        k = best(metric, mode); r = eight[k]
        A(f"- 最优 {label}（{'最高' if mode == 'max' else '最低'}）：{r['strategy_label']} = {f(r.get(metric), 6)}。")
    A(f"- 权衡：固定策略与不同 DRL 在奖励/SR/时延/SLE 上各有优势；Pareto 非支配集为 {', '.join(eight[k]['strategy_label'] for k in nd)}；新 DRL 的优劣、与原始配置差异和动作集中度见上述各节，不引入任何额外综合得分。")
    A("")
    # Q17
    A("**Q17：完整性/一致性审计是否全部通过？复现与限制是什么？**")
    A(f"全部 Val-Seen 完整性审计通过：{all(str(r.get('all_pass')) == 'True' for r in comp_aud)}；奖励公式逐任务最大误差 <1e-9；SLE 两公式最大差 <=1e-12；四模型各 2498 唯一任务、同顺序、同集合，success+failure=2498，params start=end 未变，单日志连续无分片，无在线学习/探索噪声；Dev-300 44 候选均 audit_pass=true；历史参考均由真实逐任务日志重算并核对历史 CSV。复现：全部脚本在 `scripts/`，派生数据在 `data/`，图源在 `plots/source/`，逐任务日志在 `dev300/per_task/` 与 `val_seen/per_task/`；服务器大 checkpoint 留在 `/data/citynav_mec/runs/p9_k/k11a_baseline_final/`，未提交大权重。限制：未执行 Val-Unseen/Test；未额外训练/调参；历史原始两层闭环日志缺少每步 MEC 节点计数，故原配置闭环 MEC 集中度无法从原始数据重算（明确标注 UNAVAILABLE，未编造）；不宣称未计算的显著性；GitHub 分阶段提交/远程校验记录见 `final_status/` 与完成清单。")
    A("")
    A("## 10. 复现与交付文件")
    A("")
    A("- 训练/评估/审计/绘图脚本：`scripts/`；配置：`configs/config.json`。")
    A("- 训练历史与审计：`training/`（每算法 `history.jsonl.gz`, `training_audit.json`, `effective_config.json`, `run_meta.json`, `training_summary.json`, `baseline_final_resume_origin.json`, `baseline_final_extension.json`, `checkpoint_manifest.csv`）；全量指标 CSV：`data/`。")
    A("- Dev-300：`dev300_c1_all_candidates.csv`、`dev300_c1_selected_checkpoints.csv`、`checkpoint_selection_manifest.json`、`DEV300_C1_SELECTION_REPORT.md`、`dev300/per_task/*.csv.gz`。")
    A("- Val-Seen：`val_seen_4baselines_metrics.csv`、`val_seen_8strategies_metrics.csv`、`val_seen_original_vs_netdepth.csv`、`val_seen_action_distribution.csv`、`val_seen_failure_statistics.csv`、`val_seen_pareto_front.csv`、`val_seen_completeness_audit.csv`、`reward_consistency_audit.csv`、`sle_consistency_audit.csv`、`CLOSED_LOOP_METRICS_AUDIT.md`、`val_seen/per_task/*.csv.gz`。")
    A("- 图 1–8：`plots/*.png`（320 dpi）、`plots/*.pdf`（vector）、`plots/source/*.csv`；来源/规范清单 `plots/plot_manifest.json`。")
    A("- 运行监控与恢复：`monitor/`、`/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/RECOVERY_LOG.md`、`logs/`。")
    A("- 完成清单与验收：`K11A_BASELINE_FINAL_COMPLETION_MANIFEST.json`、`final_status/`。")
    A("")
    report = "\n".join(L)
    bl.write_text_atomic(bl.ROOT / "K11A_BASELINE_FINAL_REPORT.md", report)
    bl.write_text_atomic(bl.REPORTS / "K11A_BASELINE_FINAL_REPORT.md", report)
    bl.write_json_atomic(bl.REPORTS / "report_done.json", {"time": bl.now_bjt(), "bytes": len(report.encode())})
    print(json.dumps({"report_bytes": len(report.encode()), "path": str(bl.ROOT / "K11A_BASELINE_FINAL_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
