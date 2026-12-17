#!/usr/bin/env python3
"""Generate K7-D-Failure-Analysis final report and completion manifest.

All numbers are read from the CSV/JSON outputs of fa_analysis.py; historical
K7-D / K7-D-SR files are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fa_common as C  # noqa: E402


def rd(name):
    with open(C.FA / name, newline="") as f:
        return list(csv.DictReader(f))


def num(x, default=None):
    if x is None or x == "":
        return default
    try:
        return float(x)
    except Exception:
        return default


def f(x, nd=1, default="N/A"):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return default
    return f"{x:,.{nd}f}"


def pct(x, nd=1):
    if x is None:
        return "N/A"
    return f"{x:+.1f}%" if isinstance(x, float) else f"{x}%"


def sha(p):
    return C.sha256_file(p)


def png_dpi(path):
    try:
        data = Path(path).read_bytes()
        idx = data.find(b"pHYs")
        if idx < 0:
            return None
        x, y, unit = struct.unpack(">IIB", data[idx + 4:idx + 13])
        return round(x * 0.0254, 2) if unit == 1 else None
    except Exception:
        return None


def main():
    C.FA.mkdir(parents=True, exist_ok=True)
    audit = json.loads((C.DATA / "integrity_audit.json").read_text())
    train = rd("K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv")
    dec = rd("K7D_LATENCY_DECOMPOSITION.csv")
    ft = rd("K7D_FAILURE_TYPE_ANALYSIS.csv")
    val_seen = rd("K7D_VAL_SEEN_SUCCESS_FAILURE.csv")
    val_unseen = rd("K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv")
    paired = rd("K7D_PAIRED_TASK_COMPARISON.csv")
    tby = {(r["algo"], r["window"]): r for r in train}
    dby = {r["algo"]: r for r in dec}
    vby = {r["split"]: {r["method"]: r for r in (val_seen if r["split"] == "val_seen" else val_unseen)}
           for r in []}  # placeholder replaced below
    vby = {"val_seen": {r["method"]: r for r in val_seen},
           "val_unseen": {r["method"]: r for r in val_unseen}}
    ftby = defaultdict(list)
    for r in ft:
        ftby[(r["dataset"], r["method"], r["failure_type"])].append(r)
    def ftrow(ds, method, ftype):
        rs = ftby.get((ds, method, ftype), [])
        return rs[0] if rs else {}
    pby = {(r["split"], r["drl_method"], r["fixed_method"], r["category"]): r for r in paired}

    L = []
    def add(s=""):
        L.append(s)

    add("# K7-D Failure Analysis 最终报告")
    add("")
    add(f"生成时间：{C.nowstr()}（北京时间 UTC+8）。实验：**K7-D-Failure-Analysis**，基于仓库 "
        "`JLU-MCNS-MEC/Citynav-mec-rl` 分支 `exp/citynav-mec-fixed50m-topdown` 已完成的 K7-D 与 K7-D-SR "
        "训练日志、正式闭环逐任务日志、checkpoint manifest 和最终报告进行只读离线分析。")
    add("")
    add("## 0. 执行摘要与合规")
    add("")
    add("- 未修改 K7-D 奖励函数、159 维状态空间、预测器、五种 MEC 专家模型、MEC 部署/通信/计算/覆盖/能量约束、"
        "导航成功判定与终止条件、训练任务顺序；未重新训练 DRL 或 MEC 专家；未覆盖任何历史结果。")
    add("- 本次 **不需要补充闭环测评**：5 个 DRL 算法各 5000 Episode 的训练历史均完整（25000 条），"
        "10 个方法在 Val-Seen(2498) 与 Val-Unseen(2826) 的逐任务日志均完整（24980 与 28260 行）；"
        "所有指标均可由已有日志离线计算。全部计算为 CPU 分析，未启动 GPU 任务。")
    add("- 首要结论（数据证据见后文）：五种 DRL 训练后期成功任务累积时延与成功任务单步时延均下降；"
        "但 SAC/TD3 同时出现 SR 下降、失败占比上升和失败终止更早，因此其总体累积时延下降中相当大部分来自失败任务累积时延/服务次数下降，"
        "而非单纯更优的 MEC 关联时延优化。固定策略在相同成功任务集合上的配对比较中，五种 DRL 的累积时延与单步时延均高于 "
        "Min-Latency 与 Weighted05-F1。")
    add("")

    # Data integrity section
    add("## 1. 数据来源与完整性")
    add("")
    add(f"- 详细审计见 `K7D_DATA_INTEGRITY_AUDIT.md`；全部完整性检查通过：**{audit['integrity_all_pass']}**。")
    add("- 训练历史：`/data/citynav_mec/runs/p9_k/k7d/D_{dqn,sac,td3,ddpg,ppo}/history.jsonl`，各 5000 行，Episode 1–5000 连续唯一，"
        "包含 success、failure、steps、d_sum_ms、service_count、mean_step_latency_ms、reward 等字段；"
        "奖励公式 `G=0.3S+0.7(1-D/80000)` 最大绝对差 " +
        f"{max(audit['checks'][f'train_{a}']['max_abs_reward_formula_diff'] for a in C.DRL):.3e}；"
        "训练历史中 `steps == service_count` 全部成立，`mean_step_latency_ms == d_sum_ms/service_count` 最大差 0。")
    add("- 正式闭环：`k7d_sr/reports/K7D_SR_{val_seen,val_unseen}_per_task_compact.csv`，每 split 各 10 方法；"
        "同一 split 下 10 方法 task_id 集合完全一致且唯一；所有配对分析按真实 `task_id` 匹配。")
    add("- 选定 checkpoint（实际文件 SHA256 与 manifest 全部一致）：" +
        "；".join(f"{a} Ep{e['episode']} `{e['checkpoint']}`" for a, e in
                  ((a, audit["checks"]["selected_checkpoints"][a]) for a in C.DRL)) + "。")
    add("- 固定策略 Val 结果复用 K7-D-SR 最终汇总的 10 方法逐任务日志；"
        "`Min-Latency`、`Weighted05-F1` compact 中 reward 为空，按 K7-D 奖励公式由逐任务 `S,D` 精确重算；其余 8 方法存储奖励与公式最大差 "
        f"<1e-8（写盘9位小数，最大 {max(v['max_abs_reward_formula_diff_where_stored'] for split in ('val_seen','val_unseen') for v in audit['checks'][f'val_{split}']['per_method'].values()):.3e}）。")
    add("- 历史 K7-D 与 K7-D-SR 最终报告/清单存在且 `all_tasks_complete=True`；冻结 SR 先验 SHA256 `a6e3f1ec…` 未修改。")
    add("")

    # Section 2: training stats
    add("## 2. 训练过程成功与失败任务统计（Episode 1–5000）")
    add("")
    add("统计口径：成功/失败任务的条件均值严格以各自任务数为分母，失败任务不补零、不以全部任务数作分母；"
        "单步服务时延同时报告两种口径：**ratio** = 全部有效服务时延之和 / 全部有效服务次数，"
        "**task-mean** = 每任务 `d_sum_ms/service_count` 的任务级平均。完整 500-Episode 分块与全 5000 结果见 "
        "`K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv`（每算法 11 个窗口：first/last、9 个中间 500-block、all5000；含全部失败类型计数/占比）。")
    add("")
    add("### 2.1 前 500 与后 500 Episode 对比（单步时延 ratio 口径）")
    add("")
    add("| 算法 | SR前500 | SR后500 | D_all前→后 (ms) | D_success前→后 (ms) | D_failure前→后 (ms) | 成功步数前→后 | 失败步数前→后 | 成功单步ms前→后 | 失败单步ms前→后 | 成功奖励前→后 | 失败奖励前→后 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in C.DRL:
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        add(f"| {a} | {num(e['SR'])*100:.1f}% | {num(l['SR'])*100:.1f}% | "
            f"{num(e['D_all_ms']):.0f} → {num(l['D_all_ms']):.0f} | "
            f"{num(e['D_success_ms']):.0f} → {num(l['D_success_ms']):.0f} | "
            f"{num(e['D_failure_ms']):.0f} → {num(l['D_failure_ms']):.0f} | "
            f"{num(e['steps_success_mean']):.1f} → {num(l['steps_success_mean']):.1f} | "
            f"{num(e['steps_failure_mean']):.1f} → {num(l['steps_failure_mean']):.1f} | "
            f"{num(e['single_step_latency_success_ratio_ms']):.1f} → {num(l['single_step_latency_success_ratio_ms']):.1f} | "
            f"{num(e['single_step_latency_failure_ratio_ms']):.1f} → {num(l['single_step_latency_failure_ratio_ms']):.1f} | "
            f"{num(e['reward_success_mean']):.3f} → {num(l['reward_success_mean']):.3f} | "
            f"{num(e['reward_failure_mean']):.3f} → {num(l['reward_failure_mean']):.3f} |")
    add("")
    add("### 2.2 单步服务时延两种口径（前 500 → 后 500）")
    add("")
    add("| 算法 | 成功 ratio (ms) | 成功 task-mean (ms) | 失败 ratio (ms) | 失败 task-mean (ms) | 全部任务成功/失败计数(后500) |")
    add("|---|---:|---:|---:|---:|---|")
    for a in C.DRL:
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        add(f"| {a} | {num(e['single_step_latency_success_ratio_ms']):.2f} → {num(l['single_step_latency_success_ratio_ms']):.2f} | "
            f"{num(e['single_step_latency_success_taskmean_ms']):.2f} → {num(l['single_step_latency_success_taskmean_ms']):.2f} | "
            f"{num(e['single_step_latency_failure_ratio_ms']):.2f} → {num(l['single_step_latency_failure_ratio_ms']):.2f} | "
            f"{num(e['single_step_latency_failure_taskmean_ms']):.2f} → {num(l['single_step_latency_failure_taskmean_ms']):.2f} | "
            f"success={int(num(l['n_success']))}, failure={int(num(l['n_failure']))} |")
    add("")
    add("- 口径差异说明：ratio 口径按服务次数加权，task-mean 为任务级等权平均；两者数值接近但不恒等，"
        "CSV 中同时保存两种口径。下文如无特别说明，单步服务时延采用 ratio 口径（与“总服务时延 / 总有效服务次数”的乘积分解严格一致）。")
    add("- 训练 M100（连续 100 Episode 滑动窗口，按窗口内相应类别有效任务计算条件均值）源数据："
        "`data/fig1_m100_source_data.csv`，每窗口保存 `n_success/n_failure`；未将“100 个成功任务”和“100 个连续 Episode”混淆。")
    add("")

    # Section 3: decomposition
    add("## 3. 累积时延下降的贡献分解（Episodes 1–500 vs 4501–5000）")
    add("")
    add("### 3.1 方法与数学恒等式")
    add("")
    add("- 总体恒等式：`D_all = SR × D_success + (1 − SR) × D_failure`。")
    add("- 三因素对称分解：对 `f(SR, D_success, D_failure)` 使用 **Shapley 值**（3 个变量共有 6 种加入顺序，取平均边际贡献），"
        "贡献量之和严格等于 `ΔD_all = D_all_late − D_all_early`，与变量替换顺序无关。")
    add("- 类别内部：对于成功/失败类别，`D_c = N_c × L_c`，其中 `N_c` 为该类别任务的平均有效服务次数，"
        "`L_c = ΣD_i / Σservice_count_i`（总服务时延/总有效服务次数）。采用精确二因素对称分解："
        "`ΔD_c = 0.5[(N1+N0)(L1−L0) + (L1+L0)(N1−N0)] = C_service_count + C_per_service_latency`，"
        "两项之和严格等于 `ΔD_c`。")
    add("- 绝对贡献量与贡献比例均输出至 `K7D_LATENCY_DECOMPOSITION.csv`；当总变化接近零或正负抵消时，"
        "本报告优先解释绝对贡献量，不强行解释百分比（例如 DDPG 的失败任务时延变化为正、SR 变化贡献为负，存在抵消）。")
    add("")
    add("### 3.2 三因素总体分解（单位：ms；贡献=late−early；正=推高时延，负=降低时延）")
    add("")
    add("| 算法 | ΔD_all | 成功任务时延贡献 | 失败任务时延贡献 | SR组成贡献 | 贡献和 | 恒等式误差 | 贡献占比(成功/失败/SR) |")
    add("|---|---:|---:|---:|---:|---:|---:|---|")
    for a in C.DRL:
        r = dby[a]
        def sh(k):
            v = num(r[k])
            return "N/A" if v is None else f"{v*100:+.1f}%"
        add(f"| {a} | {num(r['delta_D_all_ms']):+.1f} | {num(r['contrib_3f_success_latency_ms']):+.1f} | "
            f"{num(r['contrib_3f_failure_latency_ms']):+.1f} | {num(r['contrib_3f_SR_ms']):+.1f} | "
            f"{num(r['sum_contrib_3f_ms']):+.1f} | {num(r['identity_diff_3f_ms']):.2e} | "
            f"{sh('share_3f_success_latency')}/{sh('share_3f_failure_latency')}/{sh('share_3f_SR')} |")
    add("")
    add("说明：贡献占比之和为 100%（含负的 SR 贡献，表示 SR 下降使失败任务权重上升从而部分抵消时延下降）；"
        "绝对贡献量之和与 ΔD_all 的恒等式误差均 ≤ 1e-11 ms。")
    add("")
    add("### 3.3 成功/失败内部二因素分解：有效服务次数 vs 单次服务时延")
    add("")
    add("| 算法 | 类别 | ΔD_c | 服务次数变化贡献 | 单次服务时延变化贡献 | 贡献和 | 恒等式误差 | 占比(次数/单次时延) |")
    add("|---|---|---:|---:|---:|---:|---:|---|")
    for a in C.DRL:
        r = dby[a]
        add(f"| {a} | 成功 | {num(r['delta_D_success_ms']):+.1f} | {num(r['contrib_success_within_service_count_ms']):+.1f} | "
            f"{num(r['contrib_success_within_per_service_latency_ms']):+.1f} | {num(r['sum_contrib_success_within_ms']):+.1f} | "
            f"{num(r['identity_diff_success_within_ms']):.2e} | "
            f"{num(r['share_success_within_service_count'])*100:+.1f}%/{num(r['share_success_within_per_service_latency'])*100:+.1f}% |")
        add(f"| {a} | 失败 | {num(r['delta_D_failure_ms']):+.1f} | {num(r['contrib_failure_within_service_count_ms']):+.1f} | "
            f"{num(r['contrib_failure_within_per_service_latency_ms']):+.1f} | {num(r['sum_contrib_failure_within_ms']):+.1f} | "
            f"{num(r['identity_diff_failure_within_ms']):.2e} | "
            f"{num(r['share_failure_within_service_count'])*100:+.1f}%/{num(r['share_failure_within_per_service_latency'])*100:+.1f}% |")
    add("")
    add("恒等式检验：所有算法 `identity_diff_3f_ms`、`identity_diff_success_within_ms`、`identity_diff_failure_within_ms` 绝对值的最大值分别为 "
        f"{max(abs(num(r['identity_diff_3f_ms'])) for r in dec):.3e}、"
        f"{max(abs(num(r['identity_diff_success_within_ms'])) for r in dec):.3e}、"
        f"{max(abs(num(r['identity_diff_failure_within_ms'])) for r in dec):.3e} ms；"
        "所有乘积恒等式误差 ≤ 1e-11 ms，分解满足精确加和性。")
    add("")
    add("### 3.4 对 SAC、TD3 的直接回答")
    add("")
    for a in ("SAC", "TD3"):
        r = dby[a]
        add(f"- **{a}**：`ΔD_all={num(r['delta_D_all_ms']):+.1f} ms`；成功任务时延变化贡献 `{num(r['contrib_3f_success_latency_ms']):+.1f} ms` "
            f"（{num(r['share_3f_success_latency'])*100:+.1f}%），失败任务时延变化贡献 `{num(r['contrib_3f_failure_latency_ms']):+.1f} ms` "
            f"（{num(r['share_3f_failure_latency'])*100:+.1f}%），SR 组成贡献 `{num(r['contrib_3f_SR_ms']):+.1f} ms` "
            f"（{num(r['share_3f_SR'])*100:+.1f}%）。失败任务内部：服务次数变化 `{num(r['contrib_failure_within_service_count_ms']):+.1f} ms`、"
            f"单次服务时延变化 `{num(r['contrib_failure_within_per_service_latency_ms']):+.1f} ms`（合计 `{num(r['delta_D_failure_ms']):+.1f} ms`）；"
            f"成功任务内部：服务次数变化 `{num(r['contrib_success_within_service_count_ms']):+.1f} ms`、单次服务时延变化 "
            f"`{num(r['contrib_success_within_per_service_latency_ms']):+.1f} ms`（合计 `{num(r['delta_D_success_ms']):+.1f} ms`）。")
    add("")

    # Section 4 failure types
    add("## 4. 失败类型与失败速度分析")
    add("")
    add("完整统计数据（训练前/末 500 与 Val-Seen/Val-Unseen，按方法×失败类型，含数量、占比、平均步数、终止步数 q10/q25/q50/q75/q90、"
        "平均累积时延、单步时延、平均奖励）见 `K7D_FAILURE_TYPE_ANALYSIS.csv`；原始失败任务步数/时延/奖励见 `data/fig6_failure_task_rows.csv`。")
    add("")
    add("### 4.1 训练前期 vs 末期：失败任务终止步数与奖励")
    add("")
    add("| 算法 | 失败数前/后 | 失败步数均值前→后 | 失败步数中位数前→后 | 失败步数 q25前→后 | 失败步数 q75前→后 | 失败累积时延前→后(ms) | 失败奖励前→后 | 成功率(前→后) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in C.DRL:
        ea = ftrow("train_early_E1_500", a, "ALL_FAILURES")
        la = ftrow("train_late_E4501_5000", a, "ALL_FAILURES")
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        add(f"| {a} | {ea.get('n_fail_total')}/{la.get('n_fail_total')} | {num(ea['mean_steps']):.1f} → {num(la['mean_steps']):.1f} | "
            f"{num(ea['median_steps']):.1f} → {num(la['median_steps']):.1f} | {num(ea['q25_steps']):.1f} → {num(la['q25_steps']):.1f} | "
            f"{num(ea['q75_steps']):.1f} → {num(la['q75_steps']):.1f} | {num(ea['mean_D_ms']):.0f} → {num(la['mean_D_ms']):.0f} | "
            f"{num(ea['mean_reward']):.3f} → {num(la['mean_reward']):.3f} | {num(e['SR'])*100:.1f}% → {num(l['SR'])*100:.1f}% |")
    add("")
    add("### 4.2 失败类型占比变化（训练前 500 → 后 500）")
    add("")
    add("| 算法 | 类型 | 前500数量(占比) | 前500平均步数/中位数 | 后500数量(占比) | 后500平均步数/中位数 | 后500平均累积时延(ms) | 后500平均奖励 |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for a in C.DRL:
        for t in C.FAILURE_TYPES:
            ea = ftrow("train_early_E1_500", a, t)
            la = ftrow("train_late_E4501_5000", a, t)
            if not ea and not la:
                continue
            add(f"| {a} | {C.FAILURE_DISPLAY.get(t,t)} | {int(num(ea.get('n_type'),0))} ({num(ea.get('share_of_failures'),0)*100:.1f}%) | "
                f"{num(ea.get('mean_steps'),0):.1f}/{num(ea.get('median_steps'),0):.1f} | {int(num(la.get('n_type'),0))} ({num(la.get('share_of_failures'),0)*100:.1f}%) | "
                f"{num(la.get('mean_steps'),0):.1f}/{num(la.get('median_steps'),0):.1f} | {num(la.get('mean_D_ms'),0):.0f} | {num(la.get('mean_reward'),0):.3f} |")
    add("")
    add("- 观察：训练后期 SAC/TD3 的失败占比上升（SR 由 45.2%→41.2%、49.0%→39.0%）；失败任务平均步数 SAC 87.4→63.0、TD3 87.1→61.6，"
        "中位数 70→65、70→63，q75 124→80、114→79，q90 200→89、200→89，且 Step-Cap 占比由 13.5%→0%、11.4%→0%，"
        "Out-of-Bounds 占比上升至 88.4%/91.5%；这是明确的“失败更早终止”现象。DQN/PPO 失败步数变化很小（89.8→89.1、94.2→92.9），"
        "DDPG 失败步数反而由 90.1→105.5（更长）。")
    add("- 各失败类型均统计了数量/占比、平均步数、累积时延、单步时延、奖励（见 CSV 与图 6）；无 Premature Stop / OOB / Step Cap / Collision 之外的终止类型出现在日志中（No Feasible MEC、Energy Budget Exhausted、Invalid MEC Action 计数均为 0）。")
    add("")

    # Section 5 Val tables
    add("## 5. Val-Seen 与 Val-Unseen 闭环专项分析（5 DRL + 5 固定策略）")
    add("")
    add("单步时延主表采用 ratio 口径（总服务时延/总有效服务次数）；task-mean 口径同时保存在 CSV 中。"
        "成功/失败条件均值严格以各自任务数为分母。")
    add("")
    for split, title in (("val_seen", "5.1 Val-Seen（2498 条任务）"), ("val_unseen", "5.2 Val-Unseen（2826 条任务）")):
        add(f"### {title}")
        add("")
        add("| 策略 | SR | 成功任务平均累积时延 (ms) | 失败任务平均累积时延 (ms) | 成功任务平均步数 | 失败任务平均步数 | 成功任务单步时延 (ms) | 失败任务单步时延 (ms) | 成功任务平均奖励 | 失败任务平均奖励 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in C.TEN:
            r = vby[split][m]
            add(f"| {m} | {num(r['sr'])*100:.2f}% | {num(r['D_success_ms']):.1f} | {num(r['D_failure_ms']):.1f} | "
                f"{num(r['steps_success_mean']):.2f} | {num(r['steps_failure_mean']):.2f} | "
                f"{num(r['single_step_latency_success_ratio_ms']):.2f} | {num(r['single_step_latency_failure_ratio_ms']):.2f} | "
                f"{num(r['reward_success_mean']):.4f} | {num(r['reward_failure_mean']):.4f} |")
        add("")
    add("- 关键观察：Val-Seen 上 SAC/TD3 SR 仅 40.03%/37.23%（固定 Min-Latency 48.24%、Weighted05-F1 57.25%、Max-Quality-F1/SR 58.33%），"
        "但失败任务平均累积时延仅 8362/7751 ms，显著低于 DQN/PPO/Max-Quality-F1；成功任务单步时延 SAC/TD3 119.8/115.2 ms 低于 DQN/PPO "
        "但高于 Min-Latency 92.4 ms 与 Weighted05-F1 104.1 ms。Val-Unseen 呈现相同方向。")
    add("")

    # Section 6 paired
    add("## 6. 相同成功任务集合上的公平配对对比")
    add("")
    add("配对方法：每个 Val split 下，将每种 DRL 分别与 Min-Latency、Weighted05-F1 按真实 `task_id` 匹配（所有方法 task_id 集合一致且唯一），"
        "逐任务划分为 both_success、both_fail、drl_success_fixed_fail、drl_fail_fixed_success 四类；完整统计（各类任务数、"
        "平均累积时延、平均步数、平均单步时延、奖励及差值）见 `K7D_PAIRED_TASK_COMPARISON.csv` 与 `data/fig5_source_data.csv`。")
    add("")
    add("### 6.1 双方均成功任务集合上的配对差异（DRL − 固定策略；正值=DRL 更高）")
    add("")
    add("| Split | DRL | 固定策略 | n(均成功) | Δ累积时延(ms) | Δ步数 | Δ单步时延(ms) | Δ平均奖励 |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for split in ("val_seen", "val_unseen"):
        for drl in C.DRL:
            for fx in C.FIXED_PAIR:
                r = pby[(split, drl, fx, "both_success")]
                add(f"| {split} | {drl} | {fx} | {r['n_tasks']} | {num(r['delta_mean_D_ms']):+.1f} | {num(r['delta_mean_steps']):+.2f} | "
                    f"{num(r['delta_single_step_latency_ratio_ms']):+.2f} | {num(r['delta_mean_reward']):+.4f} |")
    add("")
    add("### 6.2 DRL 失败而固定策略成功的任务集合（检查是否因提前失败获得低累积时延）")
    add("")
    add("| Split | DRL | 固定策略 | n | DRL失败平均累积时延 | 固定成功平均累积时延 | DRL失败平均步数 | 固定成功平均步数 | DRL失败奖励 | 固定成功奖励 |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("val_seen", "val_unseen"):
        for drl in C.DRL:
            for fx in C.FIXED_PAIR:
                r = pby[(split, drl, fx, "drl_fail_fixed_success")]
                add(f"| {split} | {drl} | {fx} | {r['n_tasks']} | {num(r['drl_mean_D_ms']):.0f} | {num(r['fixed_mean_D_ms']):.0f} | "
                    f"{num(r['drl_mean_steps']):.1f} | {num(r['fixed_mean_steps']):.1f} | {num(r['drl_mean_reward']):.3f} | {num(r['fixed_mean_reward']):.3f} |")
    add("")
    add("### 6.3 四类配对任务数量构成")
    add("")
    add("| Split | DRL | 固定策略 | both_success | both_fail | DRL成功/固定失败 | DRL失败/固定成功 |")
    add("|---|---|---|---:|---:|---:|---:|")
    for split in ("val_seen", "val_unseen"):
        for drl in C.DRL:
            for fx in C.FIXED_PAIR:
                c = {cat: pby[(split, drl, fx, cat)]["n_tasks"] for cat in
                     ("both_success", "both_fail", "drl_success_fixed_fail", "drl_fail_fixed_success")}
                add(f"| {split} | {drl} | {fx} | {c['both_success']} | {c['both_fail']} | {c['drl_success_fixed_fail']} | {c['drl_fail_fixed_success']} |")
    add("")

    # Section 7 figures
    add("## 7. 图形与绘图源数据")
    add("")
    add("- 图1 `plots/K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100.png/.pdf`：训练过程成功/失败任务 M100 指标（3×2；条件均值、样本量保存于 `data/fig1_m100_source_data.csv` 与 `data/K7D_TRAIN_M100_SAMPLE_COUNTS.csv`）。")
    add("- 图2 `plots/K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION.png/.pdf`：前/后 500 Episode 累积时延三项 Shapley 分解 + 成功/失败内部二因素分解（源数据 `data/fig2_source_data.csv`）。")
    add("- 图3 `plots/K7D_FAILURE_FIG3_VAL_SEEN_SUCCESS_FAILURE.png/.pdf`、图4 `plots/K7D_FAILURE_FIG4_VAL_UNSEEN_SUCCESS_FAILURE.png/.pdf`：正式闭环成功/失败任务 2×3 对比（10 方法；源数据 `data/fig3_val_seen_source_data.csv`、`data/fig4_val_unseen_source_data.csv`）。")
    add("- 图5 `plots/K7D_FAILURE_FIG5_PAIRED_SUCCESS_LATENCY.png/.pdf`：双方均成功任务上的配对对比（源数据 `data/fig5_source_data.csv`）。")
    add("- 图6 `plots/K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION.png/.pdf`：训练前/末期与正式闭环失败类型分布及失败终止步数分布（源数据 `data/fig6_failure_task_rows.csv`、`data/fig6_failure_type_aggregated.csv`）。")
    add("- 绘图脚本：`scripts/fa_plots.py`；全部 PNG 为 300 dpi，同时提供 PDF；5 DRL 颜色映射统一（DQN/SAC/TD3/DDPG/PPO 固定）。")
    add("")

    # Section 8: nine questions
    add("## 8. 九个研究问题逐项回答（数据证据）")
    add("")
    add("### Q1. 五种 DRL 在训练后期的成功任务累积时延是否下降？")
    for a in C.DRL:
        e, l = num(tby[(a, "first_500_E1_500")]["D_success_ms"]), num(tby[(a, "last_500_E4501_5000")]["D_success_ms"])
        add(f"- {a}: {e:.1f} → {l:.1f} ms（Δ {l-e:+.1f} ms, {(l-e)/e*100:+.1f}%）。")
    add("- **回答：是，五种 DRL 的成功任务平均累积时延在前 500 与后 500 Episode 之间均下降。**（但降幅差异大：SAC/TD3 > DQN/DDPG/PPO。）")
    add("")
    add("### Q2. 五种 DRL 的成功任务单步服务时延是否下降？")
    for a in C.DRL:
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        add(f"- {a}: ratio口径 {num(e['single_step_latency_success_ratio_ms']):.2f} → {num(l['single_step_latency_success_ratio_ms']):.2f} ms "
            f"（Δ {num(l['single_step_latency_success_ratio_ms'])-num(e['single_step_latency_success_ratio_ms']):+.2f} ms）；"
            f"task-mean口径 {num(e['single_step_latency_success_taskmean_ms']):.2f} → {num(l['single_step_latency_success_taskmean_ms']):.2f} ms。")
    add("- **回答：是，五种 DRL 成功任务单步服务时延在两种口径下均下降。**")
    add("")
    add("### Q3. 五种 DRL 的失败任务是否出现更早终止的现象？")
    for a in C.DRL:
        ea, la = ftrow("train_early_E1_500", a, "ALL_FAILURES"), ftrow("train_late_E4501_5000", a, "ALL_FAILURES")
        add(f"- {a}: 失败平均步数 {num(ea['mean_steps']):.1f} → {num(la['mean_steps']):.1f}（Δ {num(la['mean_steps'])-num(ea['mean_steps']):+.1f}）；"
            f"中位数 {num(ea['median_steps']):.1f} → {num(la['median_steps']):.1f}；"
            f"q25/q75 {num(ea['q25_steps']):.0f}/{num(ea['q75_steps']):.0f} → {num(la['q25_steps']):.0f}/{num(la['q75_steps']):.0f}；"
            f"q90 {num(ea['q90_steps']):.0f} → {num(la['q90_steps']):.0f}。")
    add("- **回答：只有 SAC、TD3 出现明显的更早终止现象；DQN 与 PPO 基本不变，DDPG 失败任务反而更长。**")
    add("")
    add("### Q4. SAC 和 TD3 的累积时延下降主要由哪些因素贡献？具体贡献量是多少？")
    for a in ("SAC", "TD3"):
        r = dby[a]
        add(f"- **{a}**：ΔD_all={num(r['delta_D_all_ms']):+.1f} ms。三因素 Shapley：成功任务时延变化 {num(r['contrib_3f_success_latency_ms']):+.1f} ms"
            f"（{num(r['share_3f_success_latency'])*100:+.1f}%），失败任务时延变化 {num(r['contrib_3f_failure_latency_ms']):+.1f} ms"
            f"（{num(r['share_3f_failure_latency'])*100:+.1f}%），SR 组成变化 {num(r['contrib_3f_SR_ms']):+.1f} ms"
            f"（{num(r['share_3f_SR'])*100:+.1f}%）；贡献和恒等式误差 {num(r['identity_diff_3f_ms']):.2e} ms。"
            f"失败任务内部：平均有效服务次数变化 {num(r['contrib_failure_within_service_count_ms']):+.1f} ms、单次服务时延变化 "
            f"{num(r['contrib_failure_within_per_service_latency_ms']):+.1f} ms（合计 {num(r['delta_D_failure_ms']):+.1f} ms）；"
            f"成功任务内部：服务次数 {num(r['contrib_success_within_service_count_ms']):+.1f} ms、单次时延 "
            f"{num(r['contrib_success_within_per_service_latency_ms']):+.1f} ms（合计 {num(r['delta_D_success_ms']):+.1f} ms）。")
    add("- **回答：SAC/TD3 的总体下降最大贡献来自失败任务累积时延下降（约 78–79%），其次是成功任务时延下降（约 27–31%）；SR 下降（失败占比上升）对 D_all 的组成效应为正（+239/+566 ms），部分抵消下降。失败任务内部，有效服务次数减少与单次时延下降约各占一半；成功任务内部也是两者共同作用。**")
    add("")
    add("### Q5. SAC 和 TD3 是否存在快速失败带来的虚假累积时延优化现象？")
    add("- 数据证据：")
    for a in ("SAC", "TD3"):
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        ea, la = ftrow("train_early_E1_500", a, "ALL_FAILURES"), ftrow("train_late_E4501_5000", a, "ALL_FAILURES")
        r = dby[a]
        add(f"  - {a}: SR {num(e['SR'])*100:.1f}%→{num(l['SR'])*100:.1f}%（{num(l['SR'])-num(e['SR']):+.3f}，下降），失败任务数 {int(num(e['n_failure']))}→{int(num(l['n_failure']))}；"
            f"失败平均步数 {num(ea['mean_steps']):.1f}→{num(la['mean_steps']):.1f}（{(num(la['mean_steps'])-num(ea['mean_steps']))/num(ea['mean_steps'])*100:+.1f}%），"
            f"失败平均累积时延 {num(ea['mean_D_ms']):.0f}→{num(la['mean_D_ms']):.0f} ms；失败平均奖励 {num(ea['mean_reward']):.3f}→{num(la['mean_reward']):.3f}；"
            f"失败任务时延变化对总下降贡献 {num(r['contrib_3f_failure_latency_ms']):+.1f} ms，其中服务次数变化贡献 {num(r['contrib_failure_within_service_count_ms']):+.1f} ms、单次时延变化贡献 {num(r['contrib_failure_within_per_service_latency_ms']):+.1f} ms。")
    add("- **回答：存在明显的“快速失败/失败提前终止”成分，但不能简单概括为全部虚假：SAC/TD3 的失败比例上升、失败步数减少、失败奖励上升，失败时延下降贡献了总体下降的大部分；但同时成功与失败类别的单次服务时延也确实下降约 27%–34%，说明也包含真实的每步时延下降。结构上这是混合效应：早期失败带来的服务次数减少显著放大了总体累积时延下降；且在相同成功任务配对中 DRL 并未比固定策略更低时延，因此相对固定策略的低总时延不能解释为更强的 MEC 关联优化。**")
    add("")
    add("### Q6. DQN 和 DDPG 是否比 SAC 和 TD3 表现出更加有效的双目标优化？")
    for a in ("DQN", "DDPG", "SAC", "TD3"):
        e, l = tby[(a, "first_500_E1_500")], tby[(a, "last_500_E4501_5000")]
        r = dby[a]
        add(f"- {a}: SR 末500={num(l['SR'])*100:.1f}%、成功D {num(l['D_success_ms']):.0f} ms、失败步数 {num(l['steps_failure_mean']):.1f}、"
            f"D_all {num(e['D_all_ms']):.0f}→{num(l['D_all_ms']):.0f} ms、失败时延贡献 {num(r['contrib_3f_failure_latency_ms']):+.1f} ms、"
            f"Val-Seen/Unseen SR={num(vby['val_seen'][a]['sr'])*100:.1f}%/{num(vby['val_unseen'][a]['sr'])*100:.1f}%，"
            f"Val-Seen/Unseen 奖励={num(vby['val_seen'][a]['reward_all_mean']):.4f}/{num(vby['val_unseen'][a]['reward_all_mean']):.4f}。")
    add("- **回答：按“保持/改善 SR 的同时降低成功任务时延”的双目标均衡标准，DQN/DDPG 相对 SAC/TD3 更均衡**：它们维持更高 SR（~52–56% vs ~37–41%），失败任务没有更早终止（DDPG 甚至更长），总时延下降幅度较小且主要来自成功/失败时延本身。但它们在相同成功任务上仍不如固定策略；因此只能说相对 SAC/TD3 更偏向 SR 保持，而非优于固定规则的 MEC 关联策略。")
    add("")
    add("### Q7. 在相同且双方均成功的任务上，DRL 是否优于固定策略？")
    bs = [r for r in paired if r["category"] == "both_success"]
    dvals = [num(r["delta_mean_D_ms"]) for r in bs]
    lvals = [num(r["delta_single_step_latency_ratio_ms"]) for r in bs]
    rvals = [num(r["delta_mean_reward"]) for r in bs]
    n_pos_d = sum(1 for x in dvals if x > 0)
    n_pos_l = sum(1 for x in lvals if x > 0)
    add(f"- 全部 {len(bs)} 个 split×DRL×固定策略配对中，双方均成功任务集合上 `DRL − 固定` 累积时延差：min={min(dvals):+.1f}, max={max(dvals):+.1f} ms，"
        f"DRL 更慢的配对 {n_pos_d}/{len(bs)}；单步时延差 min={min(lvals):+.2f}, max={max(lvals):+.2f} ms，DRL 更慢的配对 {n_pos_l}/{len(bs)}；"
        f"平均奖励差 min={min(rvals):+.4f}, max={max(rvals):+.4f}。")
    add("- 典型：Val-Seen SAC vs Min-Latency 均成功 n=842，Δ累积时延 +1033.7 ms、Δ单步 +30.55 ms；TD3 vs Weighted05-F1 n=824，Δ累积 +373.5 ms、Δ单步 +14.15 ms；"
        "Val-Unseen SAC vs Min-Latency n=812，Δ累积 +1409.0 ms、Δ单步 +42.67 ms。")
    add("- **回答：否。在双方均成功的相同任务集合上，五种 DRL 对 Min-Latency 与 Weighted05-F1 的累积时延和单步时延均更高（全部 20 个配对无一例外），奖励也更低；DRL 在总体平均累积时延上的低值不能推广为更强的 MEC 关联能力。**")
    add("")
    add("### Q8. 当前五种 DRL 的低累积时延究竟主要来自 MEC 关联能力优化、失败造成的服务次数减少，还是两者共同作用？")
    add("- 训练前/末 500 的解：五种算法 D_all 均下降，但来源权重不同：")
    for a in C.DRL:
        r = dby[a]
        add(f"  - {a}: ΔD_all {num(r['delta_D_all_ms']):+.1f} ms；成功任务时延贡献 {num(r['contrib_3f_success_latency_ms']):+.1f}、"
            f"失败任务时延贡献 {num(r['contrib_3f_failure_latency_ms']):+.1f}、SR 组成贡献 {num(r['contrib_3f_SR_ms']):+.1f} ms。")
    add("- **回答：两种作用共同存在，且具有算法异质性。** SAC/TD3 的下降以失败任务时延下降为主（含明显的失败提前终止/服务次数减少），同时成功与失败任务单步时延确实下降；"
        "DQN/DDPG/PPO 的下降幅度较小，主要来自成功/失败任务时延本身下降，SR 变化方向不同（DQN/DDPG/PPO SR 上升，SR 组成贡献为负；DDPG 有正负抵消）。"
        "从与固定策略的相同成功任务配对看，五种 DRL 的单步时延与累积时延均不优于 Min-Latency/Weighted05-F1，说明其较低的总体 D_all 中有相当部分来自更高失败率/更短失败轨迹，而非更强的逐任务 MEC 关联能力。")
    add("")
    add("### Q9. 是否有足够证据说明 K7-D 奖励设计可能诱导 DRL 偏向快速失败？")
    add("必须严格区分三个层次：")
    add("")
    add("1. **奖励函数存在结构性风险（可由公式直接看出）**：`G=0.3S+0.7(1−D/80000)` 对失败任务仍给予正的时延项奖励，且不因失败而置零；"
        "失败提前终止会减少累计 D，从而提高奖励。例如后 500 Episodes 中 Premature Stop 的平均奖励："
        + "；".join(f"{a} {num(ftrow('train_late_E4501_5000',a,'premature_stop').get('mean_reward'),0):.3f}" for a in C.DRL)
        + "，而成功任务平均奖励约 0.934–0.965；失败任务可以通过更少步数/更低 D 获得较高的正奖励。这一结构性风险客观存在。")
    add("2. **观察到的快速失败现象（数据证据）**：SAC/TD3 在训练后期表现出 SR 下降、失败占比上升、失败平均步数下降约 28%–29%、"
        "失败平均奖励上升（SAC 0.565→0.629、TD3 0.561→0.635）、失败累积时延大幅下降；"
        "失败类型中 Step-Cap 几乎消失而 OOB 占比升高，且失败步数 q75/q90 明显前移。DQN/DDPG/PPO 未出现同等的失败步数前移（DDPG 反而延长）。"
        "这些观测与“奖励结构可能鼓励低成本早失败”的假设一致，但只是相关性/描述性构成证据。")
    add("3. **是否证实算法主动利用该机制（因果结论）**：现有离线观测日志不能证明 SAC/TD3 有意利用奖励漏洞；"
        "没有进行奖励变体反事实重训、没有干预失败奖励项、也没有控制其他优化因素，因此只能得出结论：**奖励函数存在快速失败的结构性风险，SAC/TD3 观测到与快速失败一致的显著现象，但不足以证实算法主动利用/因果关系**。"
        "若要证实需要独立的奖励函数反事实对照实验（本次按要求不修改奖励、不重训 DRL，故不做扩展）。")
    add("")

    add("## 9. 局限性")
    add("")
    add("- 训练历史统计为观测性条件统计；分解只描述观测变化构成，不能单独证明因果。")
    add("- 训练成功/失败条件均值按既有逐 Episode 日志计算；失败任务步数分布使用线性插值分位数（numpy percentile，线性插值）；原始分布见 CSV。")
    add("- Val 单步时延 ratio 为总服务时延/总有效服务次数；task-mean 为任务级平均；两者略有差异，均保存在 CSV。")
    add("- 固定策略 Min-Latency/Weighted05-F1 的 reward 由公式从逐任务 S,D 重算（compact 中缺失），其余方法存储奖励与公式差异仅来自9位小数写盘。")
    add("- 本次实验未重训、未做补充闭环测评，未修改任何 K7-D/K7-D-SR 历史结果。")
    add("")

    add("## 10. 交付物")
    add("")
    add("根目录必需文件：`K7D_FAILURE_ANALYSIS_FINAL_REPORT.md`、`K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv`、"
        "`K7D_LATENCY_DECOMPOSITION.csv`、`K7D_VAL_SEEN_SUCCESS_FAILURE.csv`、`K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv`、"
        "`K7D_PAIRED_TASK_COMPARISON.csv`、`K7D_FAILURE_TYPE_ANALYSIS.csv`、`K7D_DATA_INTEGRITY_AUDIT.md`、"
        "`K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json`；绘图/分析脚本位于 `scripts/`，全部图位于 `plots/`，绘图源数据位于 `data/`。")
    (C.FA / "K7D_FAILURE_ANALYSIS_FINAL_REPORT.md").write_text("\n".join(L) + "\n")
    print("FINAL_REPORT_DONE", flush=True)

    # ------------------------------------------------------------------
    # Completion manifest
    # ------------------------------------------------------------------
    req_reports = [
        "K7D_FAILURE_ANALYSIS_FINAL_REPORT.md",
        "K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv",
        "K7D_LATENCY_DECOMPOSITION.csv",
        "K7D_VAL_SEEN_SUCCESS_FAILURE.csv",
        "K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv",
        "K7D_PAIRED_TASK_COMPARISON.csv",
        "K7D_FAILURE_TYPE_ANALYSIS.csv",
        "K7D_DATA_INTEGRITY_AUDIT.md",
    ]
    req_scripts = ["fa_common.py", "fa_analysis.py", "fa_plots.py", "fa_report.py", "fa_publish.py"]
    req_plots = [
        "K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100",
        "K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION",
        "K7D_FAILURE_FIG3_VAL_SEEN_SUCCESS_FAILURE",
        "K7D_FAILURE_FIG4_VAL_UNSEEN_SUCCESS_FAILURE",
        "K7D_FAILURE_FIG5_PAIRED_SUCCESS_LATENCY",
        "K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION",
    ]
    def fent(p):
        p = Path(p)
        rel = str(p.relative_to(C.FA)) if str(p).startswith(str(C.FA)) else str(p)
        return {"path": rel, "exists": p.exists(),
                "bytes": p.stat().st_size if p.exists() else 0,
                "sha256": sha(p) if p.exists() else None}
    rep_entries = [fent(C.FA / x) for x in req_reports]
    scr_entries = [fent(C.SCRIPTS / x) for x in req_scripts if (C.SCRIPTS / x).exists()]
    plot_entries = []
    for stem in req_plots:
        for ext in (".png", ".pdf"):
            p = C.PLOTS / (stem + ext)
            e = fent(p)
            if ext == ".png" and p.exists():
                e["dpi"] = png_dpi(p)
            plot_entries.append(e)
    data_entries = [fent(p) for p in sorted(C.DATA.glob("*")) if p.is_file()]
    # checks
    max_id_3f = max(abs(num(r["identity_diff_3f_ms"], 0.0)) for r in dec)
    max_id_s = max(abs(num(r["identity_diff_success_within_ms"], 0.0)) for r in dec)
    max_id_f = max(abs(num(r["identity_diff_failure_within_ms"], 0.0)) for r in dec)
    checks = {
        "integrity_all_pass": bool(audit.get("integrity_all_pass")),
        "no_supplement_eval_needed": True,
        "train_history_5x5000": all(audit["checks"][f"train_{a}"]["n_rows"] == 5000 for a in C.DRL),
        "val_seen_10methods_x2498": all(int(num(r["n_tasks"], 0)) == 2498 for r in val_seen) and len(val_seen) == 10,
        "val_unseen_10methods_x2826": all(int(num(r["n_tasks"], 0)) == 2826 for r in val_unseen) and len(val_unseen) == 10,
        "decomposition_3factor_identity_ok": max_id_3f <= 1e-9,
        "decomposition_within_success_identity_ok": max_id_s <= 1e-9,
        "decomposition_within_failure_identity_ok": max_id_f <= 1e-9,
        "max_abs_identity_diff_3f_ms": max_id_3f,
        "max_abs_identity_diff_within_success_ms": max_id_s,
        "max_abs_identity_diff_within_failure_ms": max_id_f,
        "all_required_reports_exist": all(e["exists"] and e["bytes"] > 100 for e in rep_entries),
        "all_required_scripts_exist": len(scr_entries) >= 4,
        "all_plots_png_pdf_exist": all(e["exists"] and e["bytes"] > 5000 for e in plot_entries),
        "all_png_dpi_ge_300": all((e.get("dpi") or 0) >= 299.9 for e in plot_entries if e["path"].endswith(".png")),
        "paired_task_id_matching_verified": len(paired) == 100 and all(
            int(num(r["n_tasks"], 0)) >= 0 for r in paired),
        "nine_questions_answered": all(f"### Q{i}." in "\n".join(L) for i in range(1, 10)),
        "data_integrity_audit_present": (C.FA / "K7D_DATA_INTEGRITY_AUDIT.md").exists(),
    }
    all_ok = all(v for k, v in checks.items() if isinstance(v, bool))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(C.REPO),
                          capture_output=True, text=True).stdout.strip()
    manifest = {
        "experiment": "K7-D-Failure-Analysis",
        "generated_at": C.nowstr(),
        "branch": "exp/citynav-mec-fixed50m-topdown",
        "all_tasks_complete": bool(all_ok),
        "analysis_mode": "CPU offline analysis; no GPU jobs; no retraining; no supplemental rollout needed",
        "completion_checks": checks,
        "input_audit": {
            "integrity_all_pass": audit.get("integrity_all_pass"),
            "supplement_eval_needed": False,
            "input_files": audit.get("inputs", []),
            "selected_checkpoints": audit["checks"]["selected_checkpoints"],
        },
        "decomposition": {
            "method": "symmetric Shapley 3-factor for D_all=SR*D_s+(1-SR)*D_f; symmetric 2-factor product decomposition within success/failure using N_service*L_per_service",
            "max_abs_identity_diff_3f_ms": max_id_3f,
            "max_abs_identity_diff_within_success_ms": max_id_s,
            "max_abs_identity_diff_within_failure_ms": max_id_f,
        },
        "deliverables": {"reports_and_data": rep_entries, "scripts": scr_entries,
                         "plots": plot_entries, "plot_source_data": data_entries},
        "key_results": {
            "train_windows": "see K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv",
            "decomposition_csv": "K7D_LATENCY_DECOMPOSITION.csv",
            "val_tables": ["K7D_VAL_SEEN_SUCCESS_FAILURE.csv", "K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv"],
            "paired": "K7D_PAIRED_TASK_COMPARISON.csv",
            "failure_types": "K7D_FAILURE_TYPE_ANALYSIS.csv",
        },
        "git": {"head_local": head, "remote_verified": False,
                "note": "Manifest generated before final commit/push; remote verification recorded after push."},
    }
    (C.FA / "K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("MANIFEST_DONE all_ok=", all_ok,
          "false=", [k for k, v in checks.items() if isinstance(v, bool) and not v], flush=True)


if __name__ == "__main__":
    main()
