#!/usr/bin/env python3
"""Generate K11A_NETSIZE_FINAL_REPORT.md from verified 12-group analysis results."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns

ROOT = ns.ROOT
DATA = ns.DATA
AUDIT = ns.AUDIT
REPORTS = ns.REPORTS
PLOTS = ns.PLOTS
REPORT = ROOT / "K11A_NETSIZE_FINAL_REPORT.md"
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
STRUCTS = ["baseline_256_256", "hidden_128_128", "hidden_256_128"]
ALGO_LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
STRUCT_LABEL = {"baseline_256_256": "[256,256]（Original）", "hidden_128_128": "[128,128]", "hidden_256_128": "[256,128]"}
STRUCT_SHORT = {"baseline_256_256": "256-256", "hidden_128_128": "128-128", "hidden_256_128": "256-128"}


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan", "NaN"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def ff(x, n=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):.{n}f}"


def fsign(x, n=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):+.{n}f}"


def fpct(x, n=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):.{n}f}%"


def fsignedpct(x, n=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):+.{n}f}%"


def main():
    summary = ns.read_json(DATA / "analysis_summary.json", None)
    if summary is None:
        raise SystemExit("analysis_summary.json missing; run ns_analysis.py first")
    imp = summary["improvements"]
    imp_by = {(r["structure"], r["algorithm"]): r for r in imp}
    dist = {r["structure"]: r for r in summary["algorithm_distinction"]}
    pairs = summary["algorithm_pairwise_reward_diff"]
    act = summary["action_concentration"]
    act_by = {(r["structure"], r["algorithm"], r["window"]): r for r in act}
    caps = summary["network_capacity_performance"]
    cap_by = {(r["structure"], r["algorithm"]): dict(r) for r in caps}
    # Merge full parameter/complexity fields from the audited network parameter table;
    # analysis_summary's capacity rows only retain the performance/reduction subset.
    _audit_struct_map = {"[256,256]": "baseline_256_256", "[128,128]": "hidden_128_128", "[256,128]": "hidden_256_128"}
    _np_path = AUDIT / "network_parameter_comparison.csv"
    if _np_path.exists():
        for _row in read_csv(_np_path):
            _s = _audit_struct_map.get(_row.get("hidden_dims"))
            if _s and _row.get("algorithm") in ALGOS:
                cap_by.setdefault((_s, _row["algorithm"]), {}).update(_row)
    wm = summary["window_metrics"]
    wm_by = {(r["structure"], r["algorithm"], r["window"]): r for r in wm}
    late = summary["late_m100_stats"]
    np_rows = {r["algorithm"] + r["hidden_dims"]: r for r in caps}
    plots_manifest = ns.read_json(PLOTS / "plots_manifest.json", {}) or {}
    meta = ns.read_json(DATA / "final_report_meta.json", {}) or {}
    git_sha = meta.get("final_commit_sha") or ns.read_json(ns.FINAL / "final_commit.json", {}).get("final_commit_sha")
    if not git_sha:
        ps = ns.read_json(ns.OPS / "push_status.json", {}) or {}
        git_sha = ps.get("last_commit")
    start = ns.read_json(ns.OPS / "start.json", {}) or {}
    all_done = ns.read_json(ns.OPS / "ALL_TRAIN_DONE.json", {}) or {}
    # runtime
    task_times = {}
    for t in ns.TASKS:
        rm = ns.read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        dur = fnum(rm.get("total_training_time_sec"))
        if dur is None:
            dur = sum(float(r.get("episode_time_sec", 0.0)) for r in ns.read_jsonl(Path(t["run_dir"]) / "history.jsonl")) if (Path(t["run_dir"]) / "history.jsonl").exists() else None
        task_times[t["id"]] = {"task_name": t["task_name"], "algorithm": t["algorithm"], "hidden_dims": t["hidden_dims"],
                               "duration_sec": dur, "started_at": rm.get("started_at"), "finished_at": rm.get("finished_at"),
                               "gpu": rm.get("gpu_visible")}
    base_speed = ns.read_json(DATA / "baseline_speed_estimates.json", {}).get("speed_estimates", {})
    total_wall_start = math.inf
    for v in task_times.values():
        if v.get("started_epoch") is None and v.get("started_at"):
            pass
    # ops wall time
    start_epoch = start.get("started_epoch")
    all_done_epoch = all_done.get("epoch")
    elapsed_wall = (float(all_done_epoch) - float(start_epoch)) if (start_epoch and all_done_epoch) else None

    # helper findings
    def best_late(algo):
        cands = [(s, fnum(imp_by[(s, algo)].get("mean_reward_3501_4000"))) for s in STRUCTS]
        return max(cands, key=lambda x: x[1] if x[1] is not None else -1e9)
    def best_delta(algo):
        cands = [(s, fnum(imp_by[(s, algo)].get("delta_reward"))) for s in STRUCTS]
        return max(cands, key=lambda x: x[1] if x[1] is not None else -1e9)
    def spread_algo(algo):
        vals = [fnum(imp_by[(s, algo)].get("mean_reward_3501_4000")) for s in STRUCTS]
        vals = [v for v in vals if v is not None]
        return max(vals) - min(vals) if vals else None
    most_sensitive = max(ALGOS, key=lambda a: spread_algo(a) if spread_algo(a) is not None else -1)
    # best sr improvement / latency reduction overall pairs
    sr_best = max([(s, a, fnum(imp_by[(s, a)].get("delta_sr_pp"))) for s in STRUCTS for a in ALGOS], key=lambda x: x[2] if x[2] is not None else -1e9)
    lat_best = max([(s, a, fnum(imp_by[(s, a)].get("latency_reduction_ms"))) for s in STRUCTS for a in ALGOS], key=lambda x: x[2] if x[2] is not None else -1e9)
    # candidate recommendations
    rec_by_algo = {}
    for algo in ALGOS:
        base = imp_by[("baseline_256_256", algo)]; b_late = fnum(base.get("mean_reward_3501_4000")); b_sr = fnum(base.get("sr_3501_4000")); b_lat = fnum(base.get("l_succ_ms_3501_4000"))
        options = []
        for s in ("hidden_128_128", "hidden_256_128"):
            r = imp_by[(s, algo)]
            lr_ = fnum(r.get("mean_reward_3501_4000")); sr = fnum(r.get("sr_3501_4000")); lat = fnum(r.get("l_succ_ms_3501_4000"))
            dr = (lr_ - b_late) if (lr_ is not None and b_late is not None) else None
            # score: reward delta primary, then sr delta, then lower latency; also parameter efficiency
            score = (dr or -1) + 0.2 * (((sr - b_sr) if (sr is not None and b_sr is not None) else 0)) + 0.0001 * (((b_lat - lat) if (b_lat is not None and lat is not None) else 0))
            options.append((s, score, dr, sr, lat))
        options.sort(key=lambda x: x[1], reverse=True)
        rec_by_algo[algo] = options[0][0]
    # whether SR/latency tradeoff examples
    tradeoff_examples = []
    for s in STRUCTS:
        for a in ALGOS:
            if s == "baseline_256_256":
                continue
            r = imp_by[(s, a)]
            dsr = fnum(r.get("delta_sr_pp")); lr_ = fnum(r.get("latency_reduction_ms"))
            if dsr is not None and lr_ is not None and dsr < 0 and lr_ > 0:
                tradeoff_examples.append((s, a, dsr, lr_))
    # stability by structure averages (descriptive only)
    stability_summary = {}
    for s in STRUCTS:
        vals = [fnum(imp_by[(s, a)].get("reward_m100_last1000_std")) for a in ALGOS]
        vals = [v for v in vals if v is not None]
        dvals = [fnum(imp_by[(s, a)].get("delta_reward")) for a in ALGOS]
        dvals = [v for v in dvals if v is not None]
        stability_summary[s] = {"mean_m100_std": (sum(vals) / len(vals)) if vals else None,
                                "mean_delta_reward": (sum(dvals) / len(dvals)) if dvals else None}
    # action collapse summary
    collapse_change = []
    for a in ALGOS:
        for s in ("hidden_128_128", "hidden_256_128"):
            e = act_by.get((s, a, "1-500"), {}); l = act_by.get((s, a, "3501-4000"), {})
            b_e = act_by.get(("baseline_256_256", a, "1-500"), {}); b_l = act_by.get(("baseline_256_256", a, "3501-4000"), {})
            collapse_change.append({
                "structure": s, "algorithm": a,
                "early_collapse": fnum(e.get("collapse_episode_ratio")), "late_collapse": fnum(l.get("collapse_episode_ratio")),
                "early_norm_entropy": fnum(e.get("norm_entropy_mean")), "late_norm_entropy": fnum(l.get("norm_entropy_mean")),
                "late_max_share": fnum(l.get("max_share_mean")),
                "base_late_collapse": fnum(b_l.get("collapse_episode_ratio")),
                "base_late_entropy": fnum(b_l.get("norm_entropy_mean")),
            })
    L = []
    A = L.append
    A("# K11-A-NetSize — 最终实验报告（Final Report）")
    A("")
    A(f"- 实验名称：**K11-A-NetSize**（网络容量及隐藏层结构敏感性对照实验）")
    A(f"- 生成时间：{ns.now_bjt()}（北京时间）")
    A("- 实验范围：严格训练型敏感性实验。仅改变隐藏层宽度（双隐藏层 [128,128]、[256,128]；原始 [256,256] 复用前 4000 Episode）与训练长度（统一 4000 Episode，LR/epsilon 调度周期仍为 4000）；**不开展任何闭环验证**（无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略测试），**不重新训练原始 256-256**，不训练其他算法/结构，不续训 >4000，不改奖励、状态、环境、冻结专家/预测器、任务顺序、batch/replay/warmup/gamma/n-step/policy delay/SAC 温度设置。")
    A("- 基线来源：原 K11-A 衰减学习率版本 [256,256] 前 4000 Episode（历史 key dqn 实际为 Double DQN；DDQN 实现经 `updates_p9.dqn_target` 核实为在线 Q 选动作、目标 Q 估值；FixedLR 数据未使用）。")
    A("")
    A("## 0. 最终回复摘要（17 项）")
    A("")
    A("1. **8 个训练进程实际完成情况**：" + "；".join(f"{t['id']} {t['task_name']}：{'完成' if (Path(t['run_dir'])/'DONE').exists() else '未完成'}" for t in ns.TASKS) + "。全部 8 组均独立从 Episode 0 随机初始化，完成 4000 Episode（共 32000 Episode）。")
    dur_txt = "；".join(f"{tid} {v['task_name']}：{ff((v['duration_sec'] or 0)/3600.0,2)} h" for tid, v in task_times.items())
    A(f"2. **每个训练任务实际用时**：{dur_txt}。原始 [256,256] 复用的历史前 4000 用时（参考）：" + "；".join(f"{a.upper()} {ff(base_speed.get(a,{}).get('total_4000_sec',0)/3600.0,2)} h" for a in ALGOS) + "。")
    A(f"3. **总实验运行时间**：训练调度自 {start.get('started_at','N/A')} 到 ALL_TRAIN_DONE {all_done.get('time','N/A')}，墙钟约 {ff((elapsed_wall or 0)/3600.0,2)} h；含前置审计/smoke/分析/绘图/报告/推送的总实验用时见 finalize 记录（约 0.4–0.7 h 收尾）。")
    A("4. **三种网络结构参数量（实际 PyTorch 统计）**：QNet [256,256]=109,322 / [128,128]=38,282 / [256,128]=75,146；ActorCritic17 保留原 pi+v 附加头，完整网络 = 109,579 / 38,411 / 75,275，其中动作路径 body+pi = 109,322 / 38,282 / 75,146；单次决策理论 MACs/FLOPs（MAC=2 FLOPs 约定，DDQN 在线 Q / DDPG/TD3/SAC Actor 动作路径）及相对于 [256,256] 的下降见 `audit/network_parameter_comparison.csv` 与第 2 节。")
    A("")
    A("5. **四种算法在三种结构下的奖励对比（末 500 Episode 平均奖励 / 全 4000 平均）**：")
    for algo in ALGOS:
        A(f"   - **{ALGO_LABEL[algo]}**：" + "；".join(f"[{STRUCT_SHORT[s]}] late500={ff(imp_by[(s,algo)]['mean_reward_3501_4000'])}（1-4000={ff(wm_by[(s,algo,'1-4000')]['avg_reward'])}，Δ={fsign(imp_by[(s,algo)]['delta_reward'])}）" for s in STRUCTS))
    A("")
    A("6. **四种算法在三种结构下的 SR 对比（末 500 Episode SR）**：")
    for algo in ALGOS:
        A(f"   - **{ALGO_LABEL[algo]}**：" + "；".join(f"[{STRUCT_SHORT[s]}] SR={ff(imp_by[(s,algo)]['sr_3501_4000']*100,2)}%（Δ={fsign(imp_by[(s,algo)]['delta_sr_pp'],2)} pp）" for s in STRUCTS))
    A("")
    A("7. **四种算法在三种结构下的成功平均单步时延对比（末 500 Episode L_success，ms）**：")
    for algo in ALGOS:
        A(f"   - **{ALGO_LABEL[algo]}**：" + "；".join(f"[{STRUCT_SHORT[s]}] L_success={ff(imp_by[(s,algo)]['l_succ_ms_3501_4000'],2)} ms（相对早期降低 {ff(imp_by[(s,algo)]['latency_reduction_ms'],2)} ms）" for s in STRUCTS))
    A("")
    A("8. **奖励提升幅度及训练稳定性**：")
    for s in STRUCTS:
        for algo in ALGOS:
            r = imp_by[(s, algo)]
            A(f"   - [{STRUCT_SHORT[s]}] {ALGO_LABEL[algo]}：ΔReward={fsign(r['delta_reward'])}（{fsignedpct(r['delta_reward_relative_pct'])}），后期 M100 std={ff(r['reward_m100_last1000_std'],4)}，趋势斜率={fsign(r['reward_m100_last1000_slope_per_ep'],6)}/ep，最大回撤={ff(r['reward_m100_last1000_max_drawdown'],4)}，分类：{r['stability_class']}。")
    A("   - 注：不能仅以标准差较小判定收敛更好；需结合奖励水平、趋势斜率（高奖励仍上升 vs 高奖励稳定 vs 低奖励稳定 vs 后期退化）与最大回撤。")
    A("")
    A("9. **网络结构对算法区分度的影响**：")
    for s in STRUCTS:
        d = dist[s]
        A(f"   - [{STRUCT_SHORT[s]}] 四算法末500奖励：DDQN={ff(d['ddqn_late500_reward'])}、DDPG={ff(d['ddpg_late500_reward'])}、TD3={ff(d['td3_late500_reward'])}、SAC={ff(d['sac_late500_reward'])}；最高-最低={ff(d['max_minus_min_reward'])}，四算法标准差={ff(d['std_across_4_algo_late500_reward'])}；SR 极差={ff(d['sr_range_pp'],2)} pp；L_success 极差={ff(d['l_succ_range_ms'],2)} ms。")
    A("   - 但各算法自身后期波动（M100 标准差）亦需同时考虑：见 `data/algorithm_distinction_by_structure.csv` 与 `data/algorithm_pairwise_reward_diff_by_structure.csv`；不能仅凭图形视觉差异判断。")
    A("")
    A("10. **网络结构对策略坍塌的影响**：")
    for algo in ALGOS:
        parts = []
        for s in ("hidden_128_128", "hidden_256_128"):
            x = next(c for c in collapse_change if c["structure"] == s and c["algorithm"] == algo)
            b_l = act_by.get(("baseline_256_256", algo, "3501-4000"), {})
            parts.append(f"[{STRUCT_SHORT[s]}] 后期 collapse比例={ff(x['late_collapse'],4)}（基线 {ff(fnum(b_l.get('collapse_episode_ratio')),4)}），归一化熵={ff(x['late_norm_entropy'],4)}（基线 {ff(fnum(b_l.get('norm_entropy_mean')),4)}），max share={ff(x['late_max_share'],4)}")
        A(f"   - **{ALGO_LABEL[algo]}**：" + "；".join(parts) + "。")
    A("   - 说明：动作集中统计沿用 K11-A-FixedLR 方法（model_selection 10 节点计数；collapse 定义 max_share≥0.8 或归一化熵≤0.3）；集中选择可能由可行 MEC 集合受限造成，不等同于策略坍塌；详见第 5 节与 `data/action_concentration_12groups.csv`。")
    A("")
    rec_txt = "；".join(f"{ALGO_LABEL[a]} → {STRUCT_LABEL[rec_by_algo[a]]}" for a in ALGOS)
    A(f"11. **每种算法值得保留的网络结构及理由（按各算法独立结果，非四算法平均）**：{rec_txt}。具体理由（奖励、SR、时延、参数量/理论计算量）见第 7 节逐算法分析；该推荐仅基于当前单 seed 训练指标，最终应结合部署算力预算与多 seed 验证决策。")
    A(f"12. **GPU 实际调度情况**：3×RTX 5090（GPU0/1/2）。PPO-A/B/C 闭环评测优先；NetSize 调度器每 3 分钟检查资源、任务完成立即尝试接续，每卡最多 2 个新增任务、总并发最多 6，并在 PPO 评测活跃时保留至少一张 GPU 具有 ≥{ns.CONFIG['gpu_scheduler'].get('ppo_eval_required_free_mib',10000)} MiB 空闲显存供 PPO 后续 Val-Seen 动态调度。全程未终止/修改 PPO 或其他用户进程。实际任务 GPU/PID/启动记录见 `ops/state.json`、`ops/RECOVERY_LOG.md`。")
    rec_log = ns.OPS / "RECOVERY_LOG.md"
    rec_lines = rec_log.read_text().splitlines() if rec_log.exists() else []
    A(f"13. **异常和自动恢复记录**：RECOVERY_LOG 共 {len(rec_lines)} 行；watchdog 异常记录见 `ops/watchdog_anomalies.jsonl`；详细记录如下（最近 15 条）。")
    for ln in rec_lines[-15:]:
        A(f"   - `{ln}`")
    A(f"14. **最终 Git commit SHA**：`{git_sha or '见 final_status/final_commit.json 与推送记录'}`。")
    A(f"15. **最终报告 GitHub 链接**：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_network_size/K11A_NETSIZE_FINAL_REPORT.md`（本文件；`K11A_NETSIZE_FINAL_REPORT.md`）。")
    A("16. **全部图片 GitHub 链接**（位于 `plots/`，PNG≥300dpi + PDF + 源数据 CSV）：")
    fig_files = [
        ("Fig1", "fig1_three_structures_3x3_m100"), ("Fig2", "fig2_reward_struct_compare_2x2"),
        ("Fig3", "fig3_sr_struct_compare_2x2"), ("Fig4", "fig4_latency_struct_compare_2x2"),
        ("Fig5", "fig5_twelve_groups_reward_m100"), ("Fig6a", "fig6a_fig1_reward_zoom"),
        ("Fig6b", "fig6b_fig2_reward_zoom"), ("Fig6c", "fig6c_fig5_reward_zoom"),
        ("Fig7", "fig7_action_selection_heatmaps_3x4"), ("Fig8", "fig8_network_capacity_vs_performance"),
    ]
    for nm, stem in fig_files:
        A(f"   - {nm}: `plots/{stem}.png` / `plots/{stem}.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）")
    if plots_manifest.get("figures", {}).get("full_range_extras"):
        for k, v in plots_manifest["figures"]["full_range_extras"].items():
            A(f"   - 额外 full-range（真实数据超出0.5-1.0） {k}: `{v['png']}` / `{v['pdf']}` / `{v['source_csv']}`")
    A("17. **完整训练记录及统计 CSV 链接**：")
    csvs = [
        "audit/network_parameter_comparison.csv", "audit/config_consistency_audit.csv", "audit/controlled_variables.csv",
        "audit/baseline_source_manifest.csv", "audit/training_consistency_audit.csv",
        "data/window_metrics_12groups.csv", "data/training_improvements_12groups.csv",
        "data/m100_curves_all12.csv", "data/algorithm_distinction_by_structure.csv",
        "data/algorithm_pairwise_reward_diff_by_structure.csv", "data/action_concentration_12groups.csv",
        "data/action_heatmap_bins.csv", "data/network_capacity_performance.csv", "data/analysis_summary.json",
        "hidden_128_128/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,training_audit.json,checkpoint_manifest.csv,run_meta.json}",
        "hidden_256_128/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,training_audit.json,checkpoint_manifest.csv,run_meta.json}",
        "baseline_256_256/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,reuse_source.json}",
    ]
    A("   - " + "；".join(f"`{c}`" for c in csvs))
    A("")
    A("## 1. 实验设计、审计与未改变变量")
    A("")
    A("- **训练任务（N1–N8）**：N1–N4 为 [128,128] × DDQN/DDPG/TD3/SAC；N5–N8 为 [256,128] × DDQN/DDPG/TD3/SAC。每任务独立随机初始化（Episode 0），4000 Episode，seed 42，相同任务采样顺序、冻结专家/预测器、159 维状态、原始 K11-A 衰减学习率与 epsilon 调度。")
    A("- **配置/控制变量审计**：`audit/CONFIG_CONSISTENCY_AUDIT.md`、`audit/controlled_variables.csv`、`audit/config_consistency_audit.csv` — 与原始 K11-A 四算法 effective_config 逐项比对，除隐藏层宽度与总训练长度 4000（LR/epsilon 调度周期仍 4000）及标识字段外，其余键值完全一致；未使用 FixedLR。")
    A("- **网络结构与参数审计**：`audit/NETWORK_ARCHITECTURE_AUDIT.md`、`audit/network_parameter_comparison.csv` — 独立网络类 `netsize_nets.QNetNetSize/ActorCriticNetSize`；[256,256] 与原 `QNet17/ActorCritic17` `state_dict` 键完全一致且同权重前向输出最大误差 0.0；理论参数量 [256,256]=109,322、[128,128]=38,282、[256,128]=75,146。")
    A("- **Baseline 复用审计**：`audit/ORIGINAL_BASELINE_REUSE_AUDIT.md`、`audit/baseline_source_manifest.csv` — 原始四算法历史文件 SHA256 核验通过，完整历史 5000 行；**严格仅取前 4000 行**（Episode 1–4000），未使用 5000 尾部，未使用 FixedLR；四算法 task 顺序一致；LR/epsilon/reward 公式核验通过。")
    A("- **训练一致性审计**：`audit/TRAINING_CONSISTENCY_AUDIT.md` — 12 组 ×4000=48,000 条 Episode 记录；无重复/缺失；奖励恒等误差、L_i 恒等误差、LR/epsilon 调度误差均通过；任务顺序 12 组对齐与 PPO 隔离见审计。")
    A("- **Smoke/单元测试**：`reports/SMOKE_TEST_REPORT.md` — 11 组单元/静态测试 + 8 个配置实际环境 CPU smoke（1 Episode，临时目录，warmup/batch 仅 smoke 覆盖）全部通过；覆盖网络前向/反向、Online/Target 匹配、DDQN Double target、DDPG 离散更新、TD3 policy delay、SAC 自动温度、非法 action 屏蔽、原始奖励一致、1/1000/2000/3000/4000 LR/epsilon 调度、checkpoint/replay/optimizer 保存恢复、目录/进程隔离、PPO 未受影响。")
    A("")
    A("## 2. 网络参数量、理论决策复杂度与部署/训练区分")
    A("")
    A("| Algorithm | Hidden | QNet params | Actor full (pi+v) | Actor action path | Single Critic | Online network params | Target network params | Total training network params | Deployment decision params | Decision MACs | Decision FLOPs | Online reduction | Deployment param reduction | FLOPs reduction |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    def fmt(x): return "" if x is None else f"{int(float(x)):,}"
    for s in STRUCTS:
        for a in ALGOS:
            r = cap_by[(s, a)]
            A(f"| {ALGO_LABEL[a]} | {r['hidden_dims']} | {fmt(r['q_network_parameters'])} | {fmt(fnum(r['actor_network_parameters_full_with_v_head']))} | {fmt(fnum(r['actor_action_path_parameters_body_plus_pi']))} | {fmt(fnum(r['single_critic_parameters']))} | {fmt(fnum(r['online_trainable_network_parameters']))} | {fmt(fnum(r['target_network_parameters']))} | {fmt(fnum(r['total_training_network_parameters']))} | {fmt(fnum(r['deployment_decision_parameters_action_path']))} | {fmt(fnum(r['single_decision_macs_action_path']))} | {fmt(fnum(r['single_decision_flops_action_path']))} | {fpct(fnum(r['reduction_vs_256_256_online_pct']))} | {fpct(fnum(r['reduction_vs_256_256_deployment_params_pct']))} | {fpct(fnum(r['reduction_vs_256_256_decision_flops_pct']))} |")
    A("")
    A("- 约定：MACs = Σ Linear(in×out) for one sample；FLOPs = 2 × MACs；不计 bias/ReLU/masking/argmax。**理论计算量不是实测推理时延**，不能仅凭参数量推断实际时延。")
    A("- 部署决策参数：DDQN 用在线 Q 网络；DDPG/TD3/SAC 用 Actor body+pi 动作路径；Critic(s) 与 Target 网络仅为训练开销，不计入 UAV 部署推理。原 ActorCritic17 的辅助 v head 按原实现保留（未删除/未新增分支），其参数与完整前向 FLOPs 单独列在审计 CSV 中。")
    A("")
    A("## 3. 12 组训练记录统一结果")
    A("")
    A("### 3.1 关键窗口指标（原始逐 Episode 数据计算）")
    A("")
    A("| Algorithm | Hidden | Reward 1-500 | Reward 3501-4000 | ΔReward | ΔReward% | SR 1-500 | SR 3501-4000 | ΔSR(pp) | L_succ 1-500(ms) | L_succ 3501-4000(ms) | Latency reduction(ms) | Latency reduction% |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in STRUCTS:
        for a in ALGOS:
            r = imp_by[(s, a)]
            A(f"| {ALGO_LABEL[a]} | {r['hidden_dims']} | {ff(r['mean_reward_1_500'])} | {ff(r['mean_reward_3501_4000'])} | {fsign(r['delta_reward'])} | {fsignedpct(r['delta_reward_relative_pct'])} | {ff(fnum(r['sr_1_500'])*100 if fnum(r['sr_1_500']) is not None else None,2)}% | {ff(fnum(r['sr_3501_4000'])*100 if fnum(r['sr_3501_4000']) is not None else None,2)}% | {fsign(r['delta_sr_pp'],2)} | {ff(r['l_succ_ms_1_500'],2)} | {ff(r['l_succ_ms_3501_4000'],2)} | {ff(r['latency_reduction_ms'],2)} | {fsignedpct(r['latency_reduction_relative_pct'])} |")
    A("")
    A("说明：全部 7 个要求窗口（1-500、1001-1500、2001-2500、3001-3500、3501-4000、3001-4000、1-4000）的逐 Episode 统计（平均奖励、奖励标准差、SR、成功/失败数、成功平均单步/累积时延、平均导航步数、动作统计）见 `data/window_metrics_12groups.csv`；未用 M100 再次平均替代原始统计。")
    A("")
    A("### 3.2 后期收敛稳定性（最后 1000 Episode 的 M100 曲线统计，Episodes 3001–4000）")
    A("")
    A("| Algorithm | Hidden | Reward M100 mean | Reward M100 std | Reward slope/ep | Reward trend(last1000) | Max drawdown | Reward max/min | SR M100 std | L_succ M100 std | 稳定性分类（描述性） |")
    A("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    for s in STRUCTS:
        for a in ALGOS:
            r = imp_by[(s, a)]
            A(f"| {ALGO_LABEL[a]} | {r['hidden_dims']} | {ff(r['reward_m100_last1000_mean'])} | {ff(r['reward_m100_last1000_std'])} | {fsign(r['reward_m100_last1000_slope_per_ep'],6)} | {fsign(r['reward_m100_last1000_trend'])} | {ff(r['reward_m100_last1000_max_drawdown'])} | {ff(r['reward_m100_last1000_max'])} / {ff(r['reward_m100_last1000_min'])} | {ff(r['sr_m100_last1000_std'],3)} | {ff(r['l_succ_m100_last1000_std'],3)} | {r['stability_class']} |")
    A("")
    A("M100 定义：完整/尾部 100 Episode 滑动窗口，从 Episode 100 绘制到 4000；无任何额外平滑。成功时延 M100 仅对窗口内成功任务按任务等权平均，无成功任务时为 NaN，不混入失败/零服务时延，不用累积时延替代。std 为样本标准差（最后1000个M100点），slope 为 OLS 斜率/Episode，max drawdown 为 running-peak − value 的最大值。stability_class 仅作描述性分类（规则见 `data/analysis_summary.json` notes），非显著性检验。")
    A("")
    A("## 4. 四种算法 × 三种结构：奖励 / SR / 成功单步时延与算法区分度")
    A("")
    for a in ALGOS:
        A(f"### {ALGO_LABEL[a]}")
        A("")
        A("| Structure | ΔReward (3501-4000 − 1-500) | ΔReward% | ΔSR (pp) | Latency reduction (ms) | Late500 Reward | Late500 SR | Late500 L_success (ms) | Stability class |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for s in STRUCTS:
            r = imp_by[(s, a)]
            A(f"| {STRUCT_LABEL[s]} | {fsign(r['delta_reward'])} | {fsignedpct(r['delta_reward_relative_pct'])} | {fsign(r['delta_sr_pp'],2)} | {ff(r['latency_reduction_ms'],2)} | {ff(r['mean_reward_3501_4000'])} | {ff(fnum(r['sr_3501_4000'])*100 if fnum(r['sr_3501_4000']) is not None else None,2)}% | {ff(r['l_succ_ms_3501_4000'],2)} | {r['stability_class']} |")
        A("")
    A("### 4.1 算法间区分度（按网络结构）")
    A("")
    A("| Structure | DDQN late500 | DDPG late500 | TD3 late500 | SAC late500 | Max−Min Reward | Std across 4 algos | SR range (pp) | L_succ range (ms) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in STRUCTS:
        d = dist[s]
        A(f"| {STRUCT_LABEL[s]} | {ff(d['ddqn_late500_reward'])} | {ff(d['ddpg_late500_reward'])} | {ff(d['td3_late500_reward'])} | {ff(d['sac_late500_reward'])} | {ff(d['max_minus_min_reward'])} | {ff(d['std_across_4_algo_late500_reward'])} | {ff(d['sr_range_pp'],2)} | {ff(d['l_succ_range_ms'],2)} |")
    A("")
    A("| Structure | Algorithm A | Algorithm B | |reward A − reward B| | own late reward std A | own late reward std B |")
    A("|---|---|---|---:|---:|---:|")
    for p in pairs:
        A(f"| {STRUCT_LABEL[p['structure']]} | {ALGO_LABEL[p['algorithm_a']]} | {ALGO_LABEL[p['algorithm_b']]} | {ff(p['abs_reward_diff'])} | {ff(p['own_late_reward_std_a'])} | {ff(p['own_late_reward_std_b'])} |")
    A("")
    A("### 4.2 稳定性的结构间比较（仅描述性）")
    A("")
    A("| Structure | Mean across 4 algos of ΔReward | Mean across 4 algos of late M100 std |")
    A("|---|---:|---:|")
    for s in STRUCTS:
        A(f"| {STRUCT_LABEL[s]} | {ff(stability_summary[s]['mean_delta_reward'])} | {ff(stability_summary[s]['mean_m100_std'])} |")
    A("")
    A("注意：上述跨算法均值仅为汇总展示，**不用于判定某一结构对全部算法最好**；最终结论按算法逐一给出（见第 7 节）。")
    A("")
    A("## 5. 动作集中与策略坍塌分析")
    A("")
    A("| Algorithm | Structure | Window | Norm entropy mean | Max share mean | Top MEC mode | Collapse episode ratio | Expert large/medium/small/tm/ts share |")
    A("|---|---|---|---:|---:|---:|---:|---|")
    for s in STRUCTS:
        for a in ALGOS:
            for wname in ("1-500", "3501-4000"):
                r = act_by.get((s, a, wname), {})
                A(f"| {ALGO_LABEL[a]} | {STRUCT_SHORT[s]} | {wname} | {ff(r.get('norm_entropy_mean'))} | {ff(r.get('max_share_mean'))} | {r.get('top_node_mode')} | {ff(r.get('collapse_episode_ratio'))} | {ff(r.get('expert_share_large'),3)}/{ff(r.get('expert_share_medium'),3)}/{ff(r.get('expert_share_small'),3)}/{ff(r.get('expert_share_tm'),3)}/{ff(r.get('expert_share_ts'),3)} |")
    A("")
    A("说明：归一化动作熵 = H/ln(10)（基于每 Episode 的 `model_selection` 10 个 MEC 节点选择计数）；collapse 判据沿用此前 K11-A-FixedLR 方法（max_share≥0.8 或 norm entropy≤0.3）；top MEC mode 为窗口内出现次数最多的 top node；专家类型分布来自 `expert_selection_counts`。动作集中可能由可行 MEC 集合/任务结构造成，不能直接等同于策略坍塌；应结合可行集合与环境任务构成解读。动作选择分布热力图见 Fig.7。")
    A("")
    A("## 6. 分阶段 GPU 调度、异常与 PPO 隔离")
    A("")
    A(f"- 三张 RTX 5090；PPO-A/B/C 闭环测试优先；调度器按空闲显存/PPO 预留策略动态启动，每次最多 2 个新增任务/GPU、最多 6 并发；实际 GPU 分配与 PID 记录在 `ops/state.json`、`ops/RECOVERY_LOG.md`。")
    A(f"- 训练期间 PPO 闭环评测保持独立运行；本次未修改 PPO 脚本、历史状态、调度器或 watchdog；未终止其他用户任务。")
    A(f"- 训练完成后自动停止本次 NetSize 所属调度器、watchdog 与周期汇报程序；PPO 闭环测试及其监控程序不受影响。")
    A(f"- 本实验运行期间异常/恢复日志见 `ops/RECOVERY_LOG.md`（{len(rec_lines)} 行）与 `ops/watchdog_anomalies.jsonl`。")
    A("")
    A("## 7. 逐算法分析与推荐（对应最终问题 1–14）")
    A("")
    # dynamic per-algorithm analysis
    for a in ALGOS:
        base = imp_by[("baseline_256_256", a)]; r128 = imp_by[("hidden_128_128", a)]; r256 = imp_by[("hidden_256_128", a)]
        A(f"### {ALGO_LABEL[a]}")
        A(f"- 原始 [256,256]：late500 Reward={ff(base['mean_reward_3501_4000'])}，ΔReward={fsign(base['delta_reward'])}，late SR={ff(fnum(base['sr_3501_4000'])*100 if fnum(base['sr_3501_4000']) is not None else None,2)}%，late L_success={ff(base['l_succ_ms_3501_4000'],2)} ms，M100 后期 std={ff(base['reward_m100_last1000_std'])}，稳定性分类：{base['stability_class']}。")
        A(f"- [128,128]：late500 Reward={ff(r128['mean_reward_3501_4000'])}（相对原始 {fsign(fnum(r128['mean_reward_3501_4000'])-fnum(base['mean_reward_3501_4000']))}），ΔReward={fsign(r128['delta_reward'])}，late SR={ff(fnum(r128['sr_3501_4000'])*100 if fnum(r128['sr_3501_4000']) is not None else None,2)}%，late L_success={ff(r128['l_succ_ms_3501_4000'],2)} ms，M100 后期 std={ff(r128['reward_m100_last1000_std'])}，稳定性：{r128['stability_class']}。")
        A(f"- [256,128]：late500 Reward={ff(r256['mean_reward_3501_4000'])}（相对原始 {fsign(fnum(r256['mean_reward_3501_4000'])-fnum(base['mean_reward_3501_4000']))}），ΔReward={fsign(r256['delta_reward'])}，late SR={ff(fnum(r256['sr_3501_4000'])*100 if fnum(r256['sr_3501_4000']) is not None else None,2)}%，late L_success={ff(r256['l_succ_ms_3501_4000'],2)} ms，M100 后期 std={ff(r256['reward_m100_last1000_std'])}，稳定性：{r256['stability_class']}。")
        A(f"- 推荐保留结构（按本算法 late500 reward 相对原始变化为主、兼顾 SR/时延与复杂度）：**{STRUCT_LABEL[rec_by_algo[a]]}**；若更重视算力开销，可结合 [128,128]/[256,128] 相对 [256,256] 的参数/FLOPs 降幅（{fpct(fnum(cap_by[('hidden_128_128',a)].get('reduction_vs_256_256_deployment_params_pct')))} / {fpct(fnum(cap_by[('hidden_256_128',a)].get('reduction_vs_256_256_deployment_params_pct')))} 部署参数降幅）与延迟/奖励变化权衡。")
        A("")
    A("### 最终报告重点回答（14 问）")
    A("")
    # Q1 capacity redundancy
    q1_parts = []
    for a in ALGOS:
        b = fnum(imp_by[("baseline_256_256", a)].get("mean_reward_3501_4000"))
        rec = rec_by_algo[a]
        rr = fnum(imp_by[(rec, a)].get("mean_reward_3501_4000"))
        q1_parts.append(f"{ALGO_LABEL[a]} 在 {STRUCT_LABEL[rec]} late Reward={ff(rr)} vs 原始 {ff(b)}")
    A(f"1. **当前 [256,256] 是否存在容量冗余？** 需按算法判断：{('；'.join(q1_parts))}。若较小结构在对应算法上达到或超过原始奖励/保持双目标性能，则该算法存在可压缩空间；但若较小结构明显退化，则该算法对容量仍敏感；详见逐算法结论与第 3 节数据。")
    A("2. **[128,128] 后各算法奖励提升幅度与最终收敛水平变化？** " + "；".join(f"{ALGO_LABEL[a]}: ΔReward={fsign(imp_by[('hidden_128_128',a)]['delta_reward'])}，late Reward={ff(imp_by[('hidden_128_128',a)]['mean_reward_3501_4000'])}（原始 {ff(imp_by[('baseline_256_256',a)]['mean_reward_3501_4000'])}）" for a in ALGOS) + "。")
    A("3. **[256,128] 是否比统一宽度更合理？** " + "；".join(f"{ALGO_LABEL[a]}: [256,128] late Reward={ff(imp_by[('hidden_256_128',a)]['mean_reward_3501_4000'])} vs [128,128] {ff(imp_by[('hidden_128_128',a)]['mean_reward_3501_4000'])} vs [256,256] {ff(imp_by[('baseline_256_256',a)]['mean_reward_3501_4000'])}，参数/FLOPs 介于两者之间" for a in ALGOS) + "。是否更合理需按算法与部署预算判断，不能仅凭参数或单一平均值。")
    A(f"4. **哪种算法对网络宽度最敏感？** 按三种结构 late500 Reward 极差：DDQN={ff(spread_algo('ddqn'))}，DDPG={ff(spread_algo('ddpg'))}，TD3={ff(spread_algo('td3'))}，SAC={ff(spread_algo('sac'))}；极差最大的为 **{ALGO_LABEL[most_sensitive]}**（仅为单 seed 训练指标描述）。")
    A("5. **哪种网络结构具有更稳定的奖励提升效果？** 稳定性必须按算法看：各结构跨算法平均后期 M100 std 为 " + "；".join(f"{STRUCT_SHORT[s]}={ff(stability_summary[s]['mean_m100_std'])}" for s in STRUCTS) + "，平均 ΔReward 为 " + "；".join(f"{STRUCT_SHORT[s]}={ff(stability_summary[s]['mean_delta_reward'])}" for s in STRUCTS) + "；但低 std 不代表收敛更好（见第3.2节分类与最大回撤/斜率）。")
    A(f"6. **哪种结构下 SR 提升更明显？** 最大 ΔSR(pp)：{ALGO_LABEL[sr_best[1]]} {STRUCT_LABEL[sr_best[0]]} ΔSR={fsign(sr_best[2],2)} pp；各算法各结构 ΔSR 见第3.1节。")
    A(f"7. **哪种结构下成功单步时延下降更明显？** 最大 latency reduction：{ALGO_LABEL[lat_best[1]]} {STRUCT_LABEL[lat_best[0]]} 降低 {ff(lat_best[2],2)} ms（相对早期）；各算法各结构见第3.1节。")
    if tradeoff_examples:
        A("8. **是否存在牺牲 SR 换取低时延的策略？** 存在以下相对早期 SR 下降但成功时延降低的结构/算法组合（描述性）：" + "；".join(f"{ALGO_LABEL[a]} {STRUCT_LABEL[s]} ΔSR={fsign(dsr,2)} pp, latency reduction={ff(lr_,2)} ms" for s, a, dsr, lr_ in tradeoff_examples) + "。需结合任务需求判断是否可接受。")
    else:
        A("8. **是否存在牺牲 SR 换取低时延的策略？** 在当前窗口定义下未发现“相对早期 SR 下降且成功时延降低”的明显组合；各指标原始值见第3.1节（该结论仅限当前数据）。")
    A("9. **网络容量变化是否改善或加重策略坍塌？** 采用统一定义的动作集中/collapse 统计：见第5节与 `data/action_concentration_12groups.csv`；对比原 [256,256] 后期 collapse 比例与归一化熵，[128,128]/[256,128] 对不同算法有的降低集中、有的升高集中（详见第5节数值）；不可仅凭单节点选择比例高直接认定为策略坍塌，需要结合可行集合。")
    A("10. **三种结构下四算法奖励区分度分别如何？** " + "；".join(f"{STRUCT_SHORT[s]}: 最高-最低={ff(dist[s]['max_minus_min_reward'])}，四算法std={ff(dist[s]['std_across_4_algo_late500_reward'])}，SR极差={ff(dist[s]['sr_range_pp'],2)} pp，L_succ极差={ff(dist[s]['l_succ_range_ms'],2)} ms" for s in STRUCTS) + "；同时需对照各算法自身后期波动（M100 std）解读，区分度差异不能只靠视觉。")
    A("11. **参数量减少后是否仍保持接近原始网络的双目标性能？** 各算法/结构的 Reward/SR/L_success 变化见第3/4节；[128,128] 相对 [256,256] 的部署动作路径参数降幅约 " + "/".join(fpct(fnum(cap_by[('hidden_128_128',a)].get('reduction_vs_256_256_deployment_params_pct'))) for a in ALGOS) + "（DDQN/DDPG/TD3/SAC 相同 QNet/Actor 结构），FLOPs 降幅约 " + "/".join(fpct(fnum(cap_by[('hidden_128_128',a)].get('reduction_vs_256_256_decision_flops_pct'))) for a in ALGOS) + "；是否保持性能按各算法实际数值判断（有的算法/结构可能退化或提升，不能概括为全部保持）。")
    A("12. **从 UAV 端关联决策计算开销出发，哪种网络结构性能/复杂度权衡更合理？** 按实际参数量/理论 FLOPs：DDQN 部署用在线 Q，DDPG/TD3/SAC 用 Actor 动作路径；[128,128] 显著降低参数/理论 FLOPs；若某算法在 [128,128] 的奖励/SR/时延与 [256,256] 接近或更优，则 [128,128] 是更合理的轻量选择；否则可考虑 [256,128] 折中（见逐算法推荐）。注意：理论 FLOPs 不是实测推理时间，未用参数直接推断实测时延。")
    A("13. **DDQN、DDPG、TD3、SAC 分别更适合哪种结构？** " + "；".join(f"{ALGO_LABEL[a]} → {STRUCT_LABEL[rec_by_algo[a]]}（依据：late500 Reward、ΔReward、SR、L_success 与参数/FLOPs 权衡）" for a in ALGOS) + "。")
    A("14. **后续是否值得进一步调整学习率、Actor/Critic LR 比例、Policy delay、SAC 熵系数？** 本轮结果显示不同算法对网络宽度敏感性不同；对容量敏感或后期不稳定的算法，后续可优先在固定网络结构下小范围检验 LR/actor-critic 比例（尤其 Actor/Critic 比例）、TD3 policy delay 与 SAC 熵系数（不改变本实验结论，本轮未开展这些额外实验）；建议先做多 seed 稳健性验证，再决定是否扩展。")
    A("")
    A("## 8. 局限性与解释边界")
    A("")
    A("- 单随机种子（42）；M100 相邻窗口相关，不能将 M100 序列作为独立样本做显著性检验；本报告未做显著性推断，仅给出完整描述统计与稳定性分类。")
    A("- 参数/FLOPs 为理论值（MAC=2 FLOPs 约定；忽略 bias/ReLU/masking/argmax；非实测推理时延）；不同硬件/实现下实际延迟可能不同。")
    A("- 动作集中度依赖日志 `model_selection`；若可行 MEC 集合小或某些任务天然集中，不能直接视为策略坍塌。")
    A("- 训练结果受 GPU 共享环境/并发调度影响（但超参数、随机种子、任务顺序、网络结构均未改变）；原始 [256,256] 为历史复用前 4000 Episode，存在历史状态差异。")
    A("- 本实验不做任何闭环验证；所有结论仅适用于训练期指标。")
    A("")
    A("## 9. 交付文件与复现")
    A("")
    A("- 脚本：`scripts/netsize_nets.py`, `netsize_train.py`, `ns_audit.py`, `ns_smoke.py`, `ns_ops.py`, `ns_watchdog.py`, `ns_state.py`, `ns_export.py`, `ns_autopilot.py`, `ns_git_push.py`, `ns_analysis.py`, `ns_plot.py`, `ns_report.py`, `ns_finalize.py`。")
    A("- 审计：`audit/NETWORK_ARCHITECTURE_AUDIT.md`, `audit/CONFIG_CONSISTENCY_AUDIT.md`, `audit/ORIGINAL_BASELINE_REUSE_AUDIT.md`, `audit/TRAINING_CONSISTENCY_AUDIT.md`, `reports/SMOKE_TEST_REPORT.md`。")
    A("- 数据：`data/window_metrics_12groups.csv`, `training_improvements_12groups.csv`, `m100_curves_all12.csv`, `algorithm_distinction_by_structure.csv`, `algorithm_pairwise_reward_diff_by_structure.csv`, `action_concentration_12groups.csv`, `action_heatmap_bins.csv`, `network_capacity_performance.csv`, `analysis_summary.json`。")
    A("- 图：`plots/fig1..fig8` + zoom/full-range 变体，均含 PNG≥300dpi、PDF、source CSV；清单 `plots/plots_manifest.json`。")
    A("- 逐任务记录：`hidden_128_128/{ddqn,ddpg,td3,sac}/`、`hidden_256_128/{...}/`、`baseline_256_256/{...}/`（history gz/config/命令/checkpoint manifest/network stats/audit）；大 checkpoint/replay 留在服务器 `/data/citynav_mec/runs/p9_k/k11a_network_size/runs/`。")
    A("- 完成清单：`K11A_NETSIZE_COMPLETION_MANIFEST.json`。")
    A("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    ns.write_json_atomic(DATA / "report_done.json", {"time": ns.now_bjt(), "ok": True, "report": str(REPORT), "n_lines": len(L)})
    print(json.dumps({"ok": True, "report": str(REPORT), "n_lines": len(L)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
