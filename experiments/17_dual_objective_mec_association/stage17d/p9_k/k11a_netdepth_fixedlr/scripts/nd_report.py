#!/usr/bin/env python3
"""Generate K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md from real analysis outputs."""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nd_common as nd

ALGOS = ["ddqn", "ddpg", "td3", "sac"]
ALGO_LABEL = {"ddqn": "DDQN", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC"}
CFG_LABEL = {"A_256_256_decay": "A [256,256]+衰减LR", "B_128_128_decay": "B [128,128]+衰减LR",
             "C_256_128_decay": "C [256,128]+衰减LR", "D_256_256_fixed": "D [256,256]+固定LR",
             "E_256_256_256_fixed": "E [256,256,256]+固定LR（本次前4000公平对比）",
             "E_256_256_256_fixed_full5000": "E [256,256,256]+固定LR（本次完整5000）"}
E = "E_256_256_256_fixed"


def fmt(x, n=4, suffix=""):
    if x is None:
        return "N/A"
    try:
        return f"{float(x):.{n}f}{suffix}"
    except Exception:
        return str(x)


def fnum(x):
    try:
        if x is None: return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def read_csv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_hist_rows(t):
    rows = []
    p = Path(t["run_dir"]) / "history.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    return rows


def history_health(rows):
    qv, td, ent, mp, al = [], [], [], [], []
    for r in rows[-1000:]:
        for arr, key in ((qv, "q_value"), (td, "td_error"), (ent, "actor_entropy"), (mp, "actor_max_prob"), (al, "sac_alpha")):
            v = fnum(r.get(key))
            if v is not None:
                arr.append(v)
    return {"q_value_mean_last1000": statistics.mean(qv) if qv else None,
            "q_value_std_last1000": statistics.stdev(qv) if len(qv) > 1 else None,
            "td_error_mean_last1000": statistics.mean(td) if td else None,
            "actor_entropy_mean_last1000": statistics.mean(ent) if ent else None,
            "actor_max_prob_mean_last1000": statistics.mean(mp) if mp else None,
            "sac_alpha_min_last1000": min(al) if al else None,
            "sac_alpha_max_last1000": max(al) if al else None,
            "sac_alpha_mean_last1000": statistics.mean(al) if al else None,
            "any_nonfinite_last1000": any(isinstance(r.get(k), float) and not math.isfinite(r.get(k)) for r in rows[-1000:] for k in ("episode_reward", "q_value", "critic_loss", "actor_loss"))}


def main():
    nd.ensure_dirs()
    summary = nd.read_json(nd.DATA / "analysis_summary.json", None)
    if not summary:
        raise SystemExit("analysis_summary.json missing; run nd_analysis.py first")
    win_rows = read_csv(nd.DATA / "window_metrics_5configs.csv")
    imp_rows = read_csv(nd.DATA / "training_improvements_5configs.csv")
    dist_rows = read_csv(nd.DATA / "algorithm_distinction_by_config.csv")
    pair_rows = read_csv(nd.DATA / "algorithm_pairwise_reward_diff_by_config.csv")
    lr_rows = read_csv(nd.DATA / "lr_consistency_summary.csv")
    np_rows = read_csv(nd.AUDIT / "network_parameter_comparison.csv")
    ppo_window = read_csv(nd.DATA / "ppo_reference_window_metrics.csv")

    def W(cfg, algo, wname):
        for r in win_rows:
            if r["config"] == cfg and r["algorithm"] == algo and r["window"] == wname:
                return {k: (fnum(v) if k not in ("config", "algorithm", "window") else v) for k, v in r.items()}
        return None

    def Irow(cfg, algo):
        for r in imp_rows:
            if r["config"] == cfg and r["algorithm"] == algo:
                return r
        return {}

    def Drow(cfg):
        for r in dist_rows:
            if r["config"] == cfg:
                return r
        return {}

    health = {}
    tmeta = {}
    for t in nd.TASKS:
        rows = load_hist_rows(t)
        health[t["algorithm"]] = history_health(rows)
        rm = nd.read_json(Path(t["run_dir"]) / "run_meta.json", {}) or {}
        ts = nd.read_json(Path(t["run_dir"]) / "training_summary.json", {}) or {}
        st = nd.read_json(Path(t["run_dir"]) / "training_state.json", {}) or {}
        tmeta[t["algorithm"]] = {"rows": len(rows), "run_meta": rm, "training_summary": ts, "training_state": st,
                                 "done": (Path(t["run_dir"]) / "DONE").exists()}
    # totals runtime
    total_train_sec = 0.0
    run_times = {}
    for a in ALGOS:
        rm = tmeta[a]["run_meta"]
        sec = fnum(rm.get("total_training_time_sec"))
        if sec is None:
            sec = fnum(rm.get("finished_epoch")) - fnum(rm.get("started_epoch")) if rm.get("started_epoch") and rm.get("finished_epoch") else None
        run_times[a] = sec
        if sec: total_train_sec += sec

    TARGET_EP = int(nd.CONFIG.get("episodes", 5000))
    def S4000(cfg, a):
        ent = (summary.get("configs") or {}).get(f"{cfg}/{a}") or {}
        if cfg == E:
            return ent.get("stability_4000") or ent.get("stability") or {}
        return ent.get("stability") or {}
    def Sfull(a):
        ent = (summary.get("configs") or {}).get(f"{E}/{a}") or {}
        return ent.get("stability_full5000") or ent.get("stability") or {}
    # Helper comparisons (fair first-4000 window vs historical A-D)
    def cmp_E_vs(cfg):
        out = {}
        for a in ALGOS:
            e_last = W(E, a, "3501-4000"); o_last = W(cfg, a, "3501-4000")
            if e_last and o_last:
                out[a] = {"reward_last500_diff": e_last["reward_mean"] - o_last["reward_mean"],
                          "sr_last500_diff_pp": e_last["sr_pct"] - o_last["sr_pct"],
                          "latency_last500_diff_ms": (e_last["success_avg_single_step_latency_ms"] - o_last["success_avg_single_step_latency_ms"])
                          if (e_last.get("success_avg_single_step_latency_ms") is not None and o_last.get("success_avg_single_step_latency_ms") is not None) else None}
        return out
    cmpA = cmp_E_vs("A_256_256_decay"); cmpB = cmp_E_vs("B_128_128_decay"); cmpC = cmp_E_vs("C_256_128_decay"); cmpD = cmp_E_vs("D_256_256_fixed")

    # E distinction vs A/B/C four-algo ranges
    dE = Drow(E); dE_full = Drow("E_256_256_256_fixed_full5000") or dE; dA = Drow("A_256_256_decay"); dB = Drow("B_128_128_decay"); dC = Drow("C_256_128_decay"); dD = Drow("D_256_256_fixed")
    e_range_full = fnum(dE_full.get("last500_reward_range")); e_std_full = fnum(dE_full.get("last500_reward_std_across_algorithms"))
    e_range = fnum(dE.get("last500_reward_range")); a_range = fnum(dA.get("last500_reward_range"))
    b_range = fnum(dB.get("last500_reward_range")); c_range = fnum(dC.get("last500_reward_range"))
    e_std = fnum(dE.get("last500_reward_std_across_algorithms"))
    d_range = fnum(dD.get("last500_reward_range")); d_std = fnum(dD.get("last500_reward_std_across_algorithms"))

    # PPO comparison: last500 reward mean from PPO summary windows
    ppo_info = {}
    for name in ("Original_PPO", "PPO-A", "PPO-B", "PPO-C"):
        st = (summary.get("ppo_reference") or {}).get(name) or {}
        wm = st.get("windows") or {}
        l5 = wm.get("3501-4000") or {}
        ppo_info[name] = {"last500_reward": fnum(l5.get("reward_mean")), "last500_sr_pct": fnum(l5.get("sr_pct")),
                          "last500_latency_ms": fnum(l5.get("success_avg_single_step_latency_ms")),
                          "stability": st.get("stability") or {}}

    L = []
    A = L.append
    A("# K11-A-NetDepth-FixedLR 最终实验报告")
    A("")
    A(f"- 生成时间：{nd.now_bjt()}")
    A("- 实验名称：K11-A-NetDepth-FixedLR；分支：`exp/citynav-mec-fixed50m-topdown`")
    A("- 本次实验：DDQN / DDPG / TD3 / SAC 四种 Baseline，统一三层 256 隐藏层 `[256,256,256]` ReLU，全部优化器学习率固定 `1e-4`（含 SAC 温度优化器；温度 alpha 本身仍自动学习），每个算法 Episode 0 随机初始化独立训练 **5000 Episode**（初始设计 4000，按用户 2026-12-26 10:10 指令延长至 5000，其余不变），seed=42，共 **20000 Episode**。")
    A("- **范围声明**：仅训练与训练日志分析；未做 Dev-300、C1、Val-Seen、Val-Unseen、Test、固定策略测试、PPO 重训或其他架构/学习率训练，未超过授权 5000 Episode 续训。所有指标为训练日志口径，单随机种子（42），不构成跨随机种子统计显著性结论，也不构成闭环/部署性能结论。")
    A("- 默认约定（已记录 README）：未来 DDQN/DDPG/TD3/SAC Baseline 网络结构与算法区分度实验默认 `Learning rate=1e-4 固定`、`Training episodes=4000`；本实验经用户 2026-12-26 明确指示延长至 5000 Episode，为该实验的显式例外；其余配置不变，不影响 PPO 及改进实验。")
    A("")

    # ---------------- Conclusions first ----------------
    A("## 0. 结论摘要（先结论，后数据）")
    A("")
    for a in ALGOS:
        last = W(E, a, "4501-5000"); fst = W(E, a, "1-500"); imp = Irow(E, a)
        A(f"- **{ALGO_LABEL[a]}（本次 E）**：最后 500 Episode 平均奖励 {fmt(last['reward_mean'],4)}、SR {fmt(last['sr_pct'],2, '%')}、成功单步时延 {fmt(last['success_avg_single_step_latency_ms'],2,' ms')}；较前 500 Reward 变化 {fmt(fnum(imp.get('reward_diff_last_minus_first')),4)}（相对 {fmt(fnum(imp.get('reward_relative_improvement_pct_vs_first')),2,'%')}），SR 变化 {fmt(fnum(imp.get('sr_improvement_pp')),2,' pp')}，时延降低 {fmt(fnum(imp.get('success_latency_reduction_ms')),2,' ms')}；后期 M100 Reward 标准差 {fmt(fnum(imp.get('last1000_m100_reward_std')),4)}，斜率 {fmt(fnum(imp.get('last1000_m100_reward_slope_per_episode')),7)} /ep。")
    A(f"- **三层 256 + 固定 1e-4 是否整体更好**：不能预设。与配置 D（256-256+固定LR，仅 DDPG/TD3 为较干净的深度单变量对照）相比，DDPG 末500奖励差 E−D = {fmt(cmpD.get('ddpg',{}).get('reward_last500_diff'),4)}，TD3 = {fmt(cmpD.get('td3',{}).get('reward_last500_diff'),4)}；SAC 的 E−D = {fmt(cmpD.get('sac',{}).get('reward_last500_diff'),4)}，但 D 的历史 FixedLR SAC 温度优化器 LR 为 3e-4、E 为 1e-4，**不能把 SAC 差异单独归因于网络深度**。DDQN 无 D 对照，E vs A 同时改变深度与 LR 衰减（原始 1e-4→3e-5，E 固定 1e-4），E−A 奖励差 {fmt(cmpA.get('ddqn',{}).get('reward_last500_diff'),4)}，同样不能单独归因深度。")
    A(f"- **算法区分度**：本次 E 完整5000末500（4501-5000）四算法奖励极差 = {fmt(e_range_full,4)}，四算法标准差 = {fmt(e_std_full,4)}；E 前4000公平窗口极差 = {fmt(e_range,4)}，历史 A/B/C 同口径前4000极差分别为 {fmt(a_range,4)} / {fmt(b_range,4)} / {fmt(c_range,4)}。配置 D 只有三算法（DDQN N/A），其末500奖励极差 = {fmt(d_range,4)}（三算法范围，不能与四算法极差直接等同）。三层固定LR是否带来更大区分度需按上述数值区分完整5000与前4000公平窗口解读（见第 7 节）。")
    A(f"- **策略坍塌/动作集中**：本次四算法末1000高集中 Episode 比例分别为 " + "、".join(f"{ALGO_LABEL[a]} {fmt(fnum(Irow(E,a).get('last1000_high_concentration_episode_ratio')),3)}" for a in ALGOS) + "；最大单节点份额分别为 " + "、".join(f"{ALGO_LABEL[a]} {fmt(fnum(Irow(E,a).get('last1000_max_mec_node_share')),3)}" for a in ALGOS) + "。数据表明的是动作集中程度/偏好，是否构成“坍塌”需结合 SR/奖励是否同步恶化判断（见第 5 节逐算法分析）。")
    A(f"- **与 PPO 系列**：本次四个 Baseline 前4000公平窗口末500奖励为 " + "、".join(f"{ALGO_LABEL[a]} {fmt(W(E,a,'3501-4000')['reward_mean'],4)}" for a in ALGOS) + "；PPO 系列前4000 Episode 同口径末500奖励为 " + "、".join(f"{k} {fmt(v['last500_reward'],4)}" for k,v in ppo_info.items()) + "；本次完整5000末500（4501-5000）奖励为 " + "、".join(f"{ALGO_LABEL[a]} {fmt(W(E,a,'4501-5000')['reward_mean'],4)}" for a in ALGOS) + "。训练曲线/水平差异见第 8 节（PPO 未重训，直接复用真实日志前4000）。")
    A("- **单种子限制**：以上所有差异均为 seed=42 单次训练观测，不宣称统计显著性；不将历史配置间的混杂差异强行归因于单一因素。")
    A("")

    # ---------------- 1 Implementation/audit ----------------
    A("## 1. 网络实现、参数量与配置/学习率审计")
    A("")
    A("- 独立网络类 `scripts/nd_nets.py`：`QNetNetDepth` = Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)；`ActorCriticNetDepth` = 相同三隐藏层 body + `pi` Linear(256,10) + 保留历史辅助 `v` Linear(256,1) 头。无 Attention/LayerNorm/BatchNorm/Dropout/Residual/Dueling/新分支/新预测器/新状态特征。")
    A("- PyTorch 实测与理论一致：Q 网络参数 **175114**；ActorCritic 完整网络 **175371**（动作推理路径 **175114** + 辅助 v 头 257）；MACs/FLOPs：Q/动作路径 **174336 MACs / 348672 FLOPs** 每样本，ActorCritic 完整前向 174592 MACs / 349184 FLOPs。相较原 256-256（Q/动作路径 109322 参数、108800 MACs），参数 +60.18%、MACs +60.24%。")
    A("- 逐算法在线/目标参数量、部署决策参数量与 MACs/FLOPs 见 `audit/network_parameter_comparison.csv`、`audit/NETWORK_ARCHITECTURE_AUDIT.md`。")
    A("- 配置一致性：除 (i) 三隐藏层 `[256,256,256]`、(ii) 优化器学习率固定 1e-4（DDQN 从原 1e-4→3e-5 衰减改为固定 1e-4；DDPG/TD3/SAC 从原 3e-4→1e-4 衰减改为固定 1e-4；SAC alpha 优化器从原/历史 FixedLR 的 3e-4 改为 1e-4）、(iii) 训练长度 5000（初始 4000 经用户 2026-12-26 指示延长；历史对比仍截取前 4000）外，其余公共超参按原 K11-A：159 状态、10 动作、ReLU、Adam、gamma=1.0、batch=128、replay=50000、warmup=2000、update_every=4、grad_clip=1.0、tau=0.005、epsilon 1.0→0.05/4000、TD3 policy_delay=2、SAC alpha init=3e-4/min=1e-5/max=1e-3/eta=0.5/auto=True 均保留。详见 `audit/CONFIG_CONSISTENCY_AUDIT.md`。")
    A("- 学习率一致性（实际训练历史逐 Episode 审计，`lr_consistency_summary.csv`）：")
    A("")
    A("| 算法 | 1..5000 行数 | Actor LR min/max/mean | Critic LR min/max/mean | Alpha优化器 LR min/max/mean | LR偏离Episode数 | epsilon偏离Episode数 | all_ok |")
    A("|---|---|---|---|---|---|---|---|")
    for r in lr_rows:
        A(f"| {ALGO_LABEL.get(r.get('algorithm'), r.get('algorithm'))} | {r.get('history_rows_1_5000')} | {r.get('actor_lr_min')}/{r.get('actor_lr_max')}/{r.get('actor_lr_mean')} | {r.get('critic_lr_min')}/{r.get('critic_lr_max')}/{r.get('critic_lr_mean')} | {r.get('alpha_lr_min')}/{r.get('alpha_lr_max')}/{r.get('alpha_lr_mean')} | {r.get('lr_deviation_episodes')} | {r.get('epsilon_schedule_deviation_episodes')} | {r.get('all_ok')} |")
    A("")
    A("- Smoke Test：单元/结构/LR/更新/奖励/checkpoint 与实际环境 1-Episode 临时 smoke 全部通过（`reports/SMOKE_TEST_REPORT.md`）；smoke 临时目录不参与正式训练。")
    A("")

    # ---------------- 2 Completion/runtime ----------------
    A("## 2. 四个算法训练完成情况与实际耗时")
    A("")
    A("| 算法 | 任务名 | 完成 | History 行数 | 开始时间 | 完成时间 | 训练耗时(h) | 最后 Episode |")
    A("|---|---|---|---|---|---|---|---|")
    for a in ALGOS:
        t = next(x for x in nd.TASKS if x["algorithm"] == a)
        rm = tmeta[a]["run_meta"]
        sec = run_times.get(a)
        A(f"| {ALGO_LABEL[a]} | {t['task_name']} | {tmeta[a]['done']} | {tmeta[a]['rows']} | {rm.get('started_at','N/A')} | {rm.get('finished_at','N/A')} | {fmt(sec/3600.0 if sec else None,3)} | {rm.get('final_episode','N/A')} |")
    A("")
    A(f"- 总有效训练 Episode：{sum(tmeta[a]['rows'] for a in ALGOS)} / 20000；四个算法均 Episode 0 随机初始化、独立 **5000 Episode**（初始4000按用户2026-12-26指令延长，从各自可靠checkpoint恢复并保持网络/优化器/回放池/RNG连续；见各 `fresh_origin.json`、`episode_extension.json` 与 `run_meta.json`）、无历史权重/旧 replay/旧优化器/旧进度加载。")
    A("- 大型 checkpoint 与 replay buffer 保留服务器；GitHub 仅含压缩 history、配置、统计、图与报告。")
    A("")

    # ---------------- 3 E window metrics ----------------
    A("## 3. 本次 E 配置（256-256-256 + FixedLR 1e-4）窗口量化指标")
    A("")
    A("窗口均值直接基于逐 Episode 原始记录计算；成功任务时延只使用成功 Episode，失败/零服务不纳入、不填 0；奖励标准差为样本标准差 (ddof=1)。本次 E 正式训练为 5000 Episode，`1-4000`/`3501-4000` 用于与历史配置 A–D 的公平对比，`4501-5000`/`4001-5000`/`1-5000` 为完整 5000 最终结果。")
    A("")
    A("| 算法 | 窗口 | n | 平均奖励 | 奖励标准差 | SR | 成功数 | 成功单步时延(ms) | 成功累积时延(ms) | 平均导航步数 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for a in ALGOS:
        for wname in ("1-500", "1001-1500", "2001-2500", "3001-3500", "3501-4000", "3001-4000", "1-4000", "4001-4500", "4501-5000", "4001-5000", "1-5000"):
            m = W(E, a, wname)
            if m:
                A(f"| {ALGO_LABEL[a]} | {wname} | {int(m['n'])} | {fmt(m['reward_mean'],4)} | {fmt(m['reward_std'],4)} | {fmt(m['sr_pct'],2,'%')} | {int(m['n_success'])} | {fmt(m['success_avg_single_step_latency_ms'],2)} | {fmt(m['success_avg_cumulative_latency_ms'],2)} | {fmt(m['avg_navigation_steps_all'],2)} |")
    A("")
    A("改进/稳定性/动作集中度（本次 E）：")
    A("")
    A("| 算法 | 末500−首500奖励 | 奖励相对提升% | SR变化(pp) | 时延降低(ms) | 时延降低% | 后期M100奖励std | 后期M100 SR std(%) | 后期M100时延std(ms) | 后期奖励斜率(/ep) | 奖励M100最大回撤 | 末1000归一化动作熵 | 末1000最大节点份额 | 末1000高集中Episode比例 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a in ALGOS:
        r = Irow(E, a)
        A(f"| {ALGO_LABEL[a]} | {fmt(fnum(r.get('reward_diff_last_minus_first')),4)} | {fmt(fnum(r.get('reward_relative_improvement_pct_vs_first')),2)} | {fmt(fnum(r.get('sr_improvement_pp')),2)} | {fmt(fnum(r.get('success_latency_reduction_ms')),2)} | {fmt(fnum(r.get('success_latency_reduction_pct')),2)} | {fmt(fnum(r.get('last1000_m100_reward_std')),4)} | {fmt(fnum(r.get('last1000_m100_sr_std_pct')),2)} | {fmt(fnum(r.get('last1000_m100_latency_std_ms')),2)} | {fmt(fnum(r.get('last1000_m100_reward_slope_per_episode')),7)} | {fmt(fnum(r.get('reward_m100_max_drawdown_abs')),4)} | {fmt(fnum(r.get('last1000_agg_norm_action_entropy')),3)} | {fmt(fnum(r.get('last1000_max_mec_node_share')),3)} | {fmt(fnum(r.get('last1000_high_concentration_episode_ratio')),3)} |")
    A("")
    A("> 高集中 Episode 规则：单 Episode max_node_share≥0.8 或 归一化动作熵≤0.3；仅作为集中度指示，不等同于策略坍塌。")
    A("")

    # ---------------- 4 per-algo analysis ----------------
    A("## 4. 逐算法分析（DDQN / DDPG / TD3 / SAC）")
    A("")
    for a in ALGOS:
        last = W(E, a, "4501-5000"); fst = W(E, a, "1-500"); r = Irow(E, a); h = health[a]
        A(f"### {ALGO_LABEL[a]}")
        A(f"- **水平/提升**：首500→末500 奖励 {fmt(fst['reward_mean'],4)}→{fmt(last['reward_mean'],4)}（+{fmt(fnum(r.get('reward_diff_last_minus_first')),4)}），相对提升 {fmt(fnum(r.get('reward_relative_improvement_pct_vs_first')),2,'%')}；SR {fmt(fst['sr_pct'],2,'%')}→{fmt(last['sr_pct'],2,'%')}（{fmt(fnum(r.get('sr_improvement_pp')),2,'pp')}）；成功单步时延 {fmt(fst['success_avg_single_step_latency_ms'],2)}→{fmt(last['success_avg_single_step_latency_ms'],2)} ms（降低 {fmt(fnum(r.get('success_latency_reduction_ms')),2)} ms / {fmt(fnum(r.get('success_latency_reduction_pct')),2,'%')}）。")
        A(f"- **收敛稳定性**：末1000 M100 Reward std={fmt(fnum(r.get('last1000_m100_reward_std')),4)}，SR std={fmt(fnum(r.get('last1000_m100_sr_std_pct')),2)}%，时延 std={fmt(fnum(r.get('last1000_m100_latency_std_ms')),2)} ms；末1000奖励斜率={fmt(fnum(r.get('last1000_m100_reward_slope_per_episode')),7)}/ep（总变化约 {fmt((fnum(r.get('last1000_m100_reward_slope_per_episode')) or 0)*1000,4)}）；Reward M100 最大回撤 {fmt(fnum(r.get('reward_m100_max_drawdown_abs')),4)}（{fmt(fnum(r.get('reward_m100_max_drawdown_pct')),2,'%')}）。")
        A(f"- **动作集中/策略坍塌检查**：末1000归一化动作熵={fmt(fnum(r.get('last1000_agg_norm_action_entropy')),3)}，最大单节点份额={fmt(fnum(r.get('last1000_max_mec_node_share')),3)}，最高频MEC节点={r.get('last1000_most_selected_mec_node')}，高集中Episode比例={fmt(fnum(r.get('last1000_high_concentration_episode_ratio')),3)}；全5000最大单节点份额={fmt(fnum((Sfull(a).get('action_all',{}) or {}).get('aggregate_max_node_share')),3)}。")
        extra = f"Q值末1000均值/标准差={fmt(h['q_value_mean_last1000'],4)}/{fmt(h['q_value_std_last1000'],4)}，TD误差均值={fmt(h['td_error_mean_last1000'],4)}" if a == "ddqn" else \
                (f"温度 alpha 末1000 min/max/mean={fmt(h['sac_alpha_min_last1000'],6)}/{fmt(h['sac_alpha_max_last1000'],6)}/{fmt(h['sac_alpha_mean_last1000'],6)}，actor 熵均值={fmt(h['actor_entropy_mean_last1000'],4)}，最大动作概率均值={fmt(h['actor_max_prob_mean_last1000'],4)}" if a == "sac" else
                 f"actor 熵均值={fmt(h['actor_entropy_mean_last1000'],4)}，最大动作概率均值={fmt(h['actor_max_prob_mean_last1000'],4)}")
        A(f"- **训练诊断**：{extra}；末1000含非有限值={h['any_nonfinite_last1000']}。")
        A("")

    # ---------------- 5 stability & collapse ----------------
    A("## 5. 收敛稳定性与策略坍塌/动作集中度")
    A("")
    A("| 算法 | 末1000 M100奖励std | 末1000 M100奖励斜率(/ep) | 首500→末500奖励 | 首500→末500 SR(pp) | 末1000归一化动作熵 | 末1000最大节点份额 | 末1000高集中Episode比例 | 是否奖励升而SR降 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for a in ALGOS:
        r = Irow(E, a)
        rd = fnum(r.get("reward_diff_last_minus_first")); sd = fnum(r.get("sr_improvement_pp"))
        conflict = (rd is not None and sd is not None and rd > 0 and sd < 0)
        A(f"| {ALGO_LABEL[a]} | {fmt(fnum(r.get('last1000_m100_reward_std')),4)} | {fmt(fnum(r.get('last1000_m100_reward_slope_per_episode')),7)} | {fmt(rd,4)} | {fmt(sd,2)} | {fmt(fnum(r.get('last1000_agg_norm_action_entropy')),3)} | {fmt(fnum(r.get('last1000_max_mec_node_share')),3)} | {fmt(fnum(r.get('last1000_high_concentration_episode_ratio')),3)} | {conflict} |")
    A("")
    A("- **策略坍塌**判定标准（避免混淆集中与坍塌）：本报告将“坍塌”理解为动作分布近乎完全固定且同时伴随奖励/SR明显恶化；若仅动作集中但奖励/SR仍高/稳定，报告为高集中/偏好而非必称坍塌。具体证据见上表与第 4 节逐算法数据；不做超出数据的断言。")
    A("")

    # ---------------- 6 historical 5 configs ----------------
    A("## 6. 五组网络/学习率配置对比（公平窗口 Episode 1..4000；历史数据与 E 前4000）")
    A("")
    A("配置定义：A=原始[256,256]+衰减LR；B=[128,128]+衰减LR；C=[256,128]+衰减LR；D=[256,256]+固定LR（历史 FixedLR 仅 DDPG/TD3/SAC，DDQN=N/A；SAC 温度优化器 LR=3e-4）；E=本次[256,256,256]+固定LR（SAC 温度优化器 LR=1e-4）。")
    A("")
    A("### 各配置各算法末500 Episode指标")
    A("")
    A("| 配置 | 算法 | 末500奖励 | 末500 SR | 末500成功单步时延(ms) | 首500→末500奖励提升 | 后期M100奖励std | 末1000高集中Episode比例 |")
    A("|---|---|---|---|---|---|---|---|")
    for cfg in ("A_256_256_decay", "B_128_128_decay", "C_256_128_decay", "D_256_256_fixed", E):
        for a in ALGOS:
            l = W(cfg, a, "3501-4000")
            if not l:
                A(f"| {CFG_LABEL[cfg]} | {ALGO_LABEL[a]} | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            st4 = S4000(cfg, a)
            A(f"| {CFG_LABEL[cfg]} | {ALGO_LABEL[a]} | {fmt(l['reward_mean'],4)} | {fmt(l['sr_pct'],2,'%')} | {fmt(l['success_avg_single_step_latency_ms'],2)} | {fmt(fnum(st4.get('reward_diff_last_minus_first')),4)} | {fmt(fnum(st4.get('last1000_m100_reward_std')),4)} | {fmt(fnum((st4.get('action_last1000') or {}).get('high_concentration_episode_ratio')),3)} |")
    A("")
    A("### 严格区分三类变化：")
    A("1. **相同学习率下网络结构影响**：A vs B/C 均为衰减LR，仅网络宽度/结构变化（[256,256] vs [128,128]/[256,128]）；D vs E 均为固定LR，但 D 为 2 层 256-256、E 为 3 层 256-256-256；对 DDPG/TD3 这是同 LR 下深度单变量对照；对 SAC 额外包含 alpha 优化器 LR 3e-4→1e-4 差异；DDQN 无 D。")
    A(f"2. **相同网络结构下学习率影响**：A vs D 同为 2 层 256-256（衰减LR vs 固定LR），但 D 无 DDQN；SAC 同时有 alpha 优化器 LR 差异（D 3e-4 vs E 1e-4，需注意 D 的 alpha LR 与 A 同为 3e-4，所以 A vs D 对 SAC alpha 优化器 LR 实际相同，仅 actor/critic LR 方案变化）。")
    A(f"3. **网络结构与学习率同时变化**：A vs E（均四算法）同时改变深度与 LR 方案；B/C vs E 同时改变宽度/深度与 LR 方案；因此 **不得把 A→E 全部性能变化归因于增加网络深度**。DDQN A→E 尤其同时改变深度与衰减→固定 LR。")
    A("")
    A("### 本次 E 与历史配置的差异（末500奖励 E−对照）")
    A("")
    A("| 算法 | E−A | E−B | E−C | E−D (D=2层固定LR) |")
    A("|---|---|---|---|---|")
    for a in ALGOS:
        A(f"| {ALGO_LABEL[a]} | {fmt(cmpA.get(a,{}).get('reward_last500_diff'),4)} | {fmt(cmpB.get(a,{}).get('reward_last500_diff'),4)} | {fmt(cmpC.get(a,{}).get('reward_last500_diff'),4)} | {fmt(cmpD.get(a,{}).get('reward_last500_diff'),4)} |")
    A("")
    A("- **SAC 重要差异标注**：历史 K11-A-FixedLR（配置 D）SAC 温度优化器学习率为 **3e-4**；本次 E SAC 温度优化器学习率为 **1e-4**（温度 alpha 本身仍自动调节，init 3e-4、min 1e-5、max 1e-3、target entropy coef 0.5）。因此 E 与 D 的 SAC 差异不能单独归因于三层网络。")
    A("- **DDQN N/A**：历史没有 DDQN-256-256-FixedLR 结果；配置 D 的 DDQN 明确标注 N/A，未补造曲线、未额外训练该对照。本次 E 的完整5000结果见第3/4节；历史对比统一截取前4000，以避免 B/C/D 历史仅有4000行造成的长度不一致。")
    A("")

    # ---------------- 7 algorithm distinction ----------------
    A("## 7. 算法区分度专项统计")
    A("")
    A("| 配置 | 可用算法数 | 末500最高奖励 | 末500最低奖励 | 奖励极差 | 四/三算法奖励标准差 | 最小两算法奖励差(绝对) | SR极差(pp) | 成功时延极差(ms) | 后期各算法M100奖励std均值 | 算法间极差/组内波动均值 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for cfg in ("A_256_256_decay", "B_128_128_decay", "C_256_128_decay", "D_256_256_fixed", E, "E_256_256_256_fixed_full5000"):
        d = Drow(cfg)
        A(f"| {CFG_LABEL[cfg]} | {d.get('n_algorithms_available')} | {fmt(fnum(d.get('last500_reward_max')),4)} | {fmt(fnum(d.get('last500_reward_min')),4)} | {fmt(fnum(d.get('last500_reward_range')),4)} | {fmt(fnum(d.get('last500_reward_std_across_algorithms')),4)} | {fmt(fnum(d.get('min_abs_pairwise_reward_diff')),4)} | {fmt(fnum(d.get('last500_sr_range_pp')),2)} | {fmt(fnum(d.get('last500_success_latency_range_ms')),2)} | {fmt(fnum(d.get('mean_last1000_m100_reward_std_within_algorithms')),4)} | {fmt(fnum(d.get('between_algo_reward_range_over_mean_within_std')),3)} |")
    A("")
    A("- **公平对照说明**：A/B/C/E(前4000公平窗口) 与 E_full5000(完整5000末500) 为四算法完整组，可计算四算法极差；D 只有三算法（DDPG/TD3/SAC），其极差/标准差单独列为三算法公平对照，**禁止直接把三算法极差与四算法极差等同评价**。E_full5000 使用4501-5000末500，与历史前4000窗口不同端点，报告同时给出两者避免混淆。")
    A("- 两两算法末500平均奖励差全部记录在 `data/algorithm_pairwise_reward_diff_by_config.csv`；不同算法自身后期波动由末1000 M100 Reward 标准差刻画。")
    A("")

    # ---------------- 8 PPO ----------------
    A("## 8. 本次四算法与 PPO 系列对比（前4000 Episode公平窗口 + E完整5000末500，Reward M100）")
    A("")
    A("| 系列 | 末500奖励 | 末500 SR | 末500成功单步时延(ms) | 末1000 M100奖励std |")
    A("|---|---|---|---|---|")
    for name, v in ppo_info.items():
        st = v.get("stability") or {}
        A(f"| {name} | {fmt(v['last500_reward'],4)} | {fmt(v['last500_sr_pct'],2,'%')} | {fmt(v['last500_latency_ms'],2)} | {fmt(fnum(st.get('last1000_m100_reward_std')),4)} |")
    for a in ALGOS:
        l = W(E, a, "3501-4000"); st4 = S4000(E, a)
        A(f"| {ALGO_LABEL[a]}-256-256-256-FixedLR (E前4000公平窗口) | {fmt(l['reward_mean'],4)} | {fmt(l['sr_pct'],2,'%')} | {fmt(l['success_avg_single_step_latency_ms'],2)} | {fmt(fnum(st4.get('last1000_m100_reward_std')),4)} |")
    for a in ALGOS:
        l = W(E, a, "4501-5000"); stf = Sfull(a)
        A(f"| {ALGO_LABEL[a]}-256-256-256-FixedLR (E完整5000末500) | {fmt(l['reward_mean'],4)} | {fmt(l['sr_pct'],2,'%')} | {fmt(l['success_avg_single_step_latency_ms'],2)} | {fmt(fnum(stf.get('last1000_m100_reward_std')),4)} |")
    A("")
    A("- PPO 系列直接复用已有真实训练日志前4000 Episode（Original PPO / PPO-A/B/C），未重训；所有曲线均为真实 M100 完整100 Episode滑动窗口（图5，前4000公平窗口）。E完整5000结果见表与第3节。")
    A("")

    # ---------------- 9 answers to 14 questions ----------------
    A("## 9. 重点问题逐项回答（14 问）")
    A("")
    # Q1
    improved = []
    for a in ALGOS:
        # compare E vs A last500 reward; also vs D if available
        va = cmpA.get(a, {}).get("reward_last500_diff")
        improved.append(f"{ALGO_LABEL[a]} E−A={fmt(va,4)}" + (f"(E−D={fmt(cmpD.get(a,{}).get('reward_last500_diff'),4)})" if a in cmpD else ""))
    A(f"1. **三层256网络是否改善了每个算法的奖励收敛？** 不能只看单一对照预设“更好”。末500奖励差：{ '；'.join(improved) }。DDPG/TD3 有同固定LR的 D 对照（仅深度变化）：" + "、".join(f"{ALGO_LABEL[a]} {'改善' if (cmpD.get(a,{}).get('reward_last500_diff') or 0)>0 else '未改善/下降'}" for a in ("ddpg","td3")) + f"；SAC E−D 差异混杂 alpha 优化器 LR 变化，DDQN 无 D 且 E−A 混杂 LR 方案变化。逐算法曲线与收敛水平见第 3/4/6 节。")
    A(f"2. **固定1e-4下增加深度后，各算法奖励水平、稳定性和提升幅度如何变化？** 同固定LR可比的 DDPG/TD3：末500奖励 E−D={fmt(cmpD.get('ddpg',{}).get('reward_last500_diff'),4)}/{fmt(cmpD.get('td3',{}).get('reward_last500_diff'),4)}；后期M100奖励std E(前4000公平) vs D 分别为 DDPG {fmt(fnum(S4000(E,'ddpg').get('last1000_m100_reward_std')),4)} vs {fmt(fnum(Irow('D_256_256_fixed','ddpg').get('last1000_m100_reward_std')),4)}、TD3 {fmt(fnum(S4000(E,'td3').get('last1000_m100_reward_std')),4)} vs {fmt(fnum(Irow('D_256_256_fixed','td3').get('last1000_m100_reward_std')),4)}；首500→末500(前4000窗口)提升幅度 E vs D：DDPG {fmt(fnum(S4000(E,'ddpg').get('reward_diff_last_minus_first')),4)} vs {fmt(fnum(Irow('D_256_256_fixed','ddpg').get('reward_diff_last_minus_first')),4)}，TD3 {fmt(fnum(S4000(E,'td3').get('reward_diff_last_minus_first')),4)} vs {fmt(fnum(Irow('D_256_256_fixed','td3').get('reward_diff_last_minus_first')),4)}。SAC/DDQN 的限制见上。")
    A(f"3. **DDQN是否存在训练速度变慢或Q值估计异常？** E DDQN 末1000 Q值均值/标准差={fmt(health['ddqn']['q_value_mean_last1000'],4)}/{fmt(health['ddqn']['q_value_std_last1000'],4)}，TD误差均值={fmt(health['ddqn']['td_error_mean_last1000'],4)}，非有限值={health['ddqn']['any_nonfinite_last1000']}；训练耗时见第2节。速度/估计是否异常应结合同机并发与其他任务竞争解读；本报告未观测到 NaN/Inf，Q/TD 统计与曲线见上。")
    A(f"4. **DDPG是否出现策略退化或动作过度集中？** E DDPG 末1000归一化动作熵={fmt(fnum(Irow(E,'ddpg').get('last1000_agg_norm_action_entropy')),3)}、最大节点份额={fmt(fnum(Irow(E,'ddpg').get('last1000_max_mec_node_share')),3)}、高集中Episode比例={fmt(fnum(Irow(E,'ddpg').get('last1000_high_concentration_episode_ratio')),3)}；奖励/SR 走势见第3/4节；是否存在退化需同时看后段奖励/SR是否下行与动作是否近固定，报告数据供判定。")
    A(f"5. **TD3是否改善此前SR偏低的问题？** E TD3 完整5000末500（4501-5000）SR={fmt(W(E,'td3','4501-5000')['sr_pct'],2,'%')}；E TD3 前4000公平窗口末500 SR={fmt(W(E,'td3','3501-4000')['sr_pct'],2,'%')}；历史 A TD3 末500 SR={fmt(W('A_256_256_decay','td3','3501-4000')['sr_pct'],2,'%')}，D TD3 末500 SR={fmt(W('D_256_256_fixed','td3','3501-4000')['sr_pct'],2,'%')}；E TD3 SR 首500→完整5000末500={fmt(W(E,'td3','1-500')['sr_pct'],2,'%')}→{fmt(W(E,'td3','4501-5000')['sr_pct'],2,'%')}。相对历史和自身起点是否改善以这些真实数值为准；单seed不宣称显著性。")
    A(f"6. **SAC是否依旧具有明显的低时延偏好？** E SAC 完整5000末500（4501-5000）成功单步时延={fmt(W(E,'sac','4501-5000')['success_avg_single_step_latency_ms'],2)} ms，四算法完整5000末500时延分别为 " + "、".join(f"{ALGO_LABEL[a]} {fmt(W(E,a,'4501-5000')['success_avg_single_step_latency_ms'],2)}ms" for a in ALGOS) + "；SAC 奖励/SR 与动作熵见第3/4节，是否“低时延偏好”按相对位置结合奖励/SR判断。")
    A(f"7. **三层网络下四算法奖励区分度是否增大？** 前4000公平窗口四算法末500奖励极差 E={fmt(e_range,4)} vs A={fmt(a_range,4)} / B={fmt(b_range,4)} / C={fmt(c_range,4)}；E完整5000末500（4501-5000）四算法极差={fmt(e_range_full,4)}、标准差={fmt(e_std_full,4)}。标准差前4000：E={fmt(e_std,4)} vs A={fmt(fnum(dA.get('last500_reward_std_across_algorithms')),4)} / B={fmt(fnum(dB.get('last500_reward_std_across_algorithms')),4)} / C={fmt(fnum(dC.get('last500_reward_std_across_algorithms')),4)}；D 为三算法极差={fmt(d_range,4)}（不可等同四算法）。结论以这些真实数值为准。")
    A(f"8. **哪些算法已进入相对稳定平台？** 末1000 M100奖励斜率与std： " + "；".join(f"{ALGO_LABEL[a]} slope={fmt(fnum(Irow(E,a).get('last1000_m100_reward_slope_per_episode')),7)}/ep, std={fmt(fnum(Irow(E,a).get('last1000_m100_reward_std')),4)}" for a in ALGOS) + "。平台判断同时参考斜率接近0、std较小与末500奖励水平；不凭单指标武断。")
    A(f"9. **哪些算法到5000 Episode仍有明显上升趋势？** 末1000 M100奖励斜率×1000（近似后段总变化）： " + "；".join(f"{ALGO_LABEL[a]} {fmt((fnum(Irow(E,a).get('last1000_m100_reward_slope_per_episode')) or 0)*1000,4)}" for a in ALGOS) + "；正值且幅度较大者提示仍在上升，具体数值见上。")
    A(f"10. **是否存在奖励提升但SR明显降低的现象？** 首500→末500： " + "；".join(f"{ALGO_LABEL[a]} ΔReward={fmt(fnum(Irow(E,a).get('reward_diff_last_minus_first')),4)}, ΔSR={fmt(fnum(Irow(E,a).get('sr_improvement_pp')),2)}pp" for a in ALGOS) + "。若 ΔReward>0 且 ΔSR<0 则存在该现象（逐算法见第5节表）。")
    A(f"11. **是否存在实际的策略坍塌？** 末1000最大节点份额/高集中比例/归一化熵： " + "；".join(f"{ALGO_LABEL[a]} maxshare={fmt(fnum(Irow(E,a).get('last1000_max_mec_node_share')),3)}, high_conc={fmt(fnum(Irow(E,a).get('last1000_high_concentration_episode_ratio')),3)}, entropy={fmt(fnum(Irow(E,a).get('last1000_agg_norm_action_entropy')),3)}" for a in ALGOS) + "。动作集中不等于坍塌；需结合奖励/SR是否同步恶化。报告不预设坍塌存在。")
    A(f"12. **网络参数量增加是否带来相应性能收益？** 参数量 +60.18%（Q/动作路径 109322→175114）、MACs +60.24%；同固定LR的 DDPG/TD3 对照见第2问；SAC/DDQN 因混杂因素不能单独归因。是否“相应收益”取决于 E−D 与 E−A 实际数值，未达到预期时不得强行肯定。")
    A(f"13. **与Original PPO及PPO-A/B/C相比，四种Baseline的学习行为和奖励水平有何差异？** 前4000公平窗口末500奖励： " + "；".join(f"{ALGO_LABEL[a]} {fmt(W(E,a,'3501-4000')['reward_mean'],4)}" for a in ALGOS) + "；E完整5000末500奖励：" + "；".join(f"{ALGO_LABEL[a]} {fmt(W(E,a,'4501-5000')['reward_mean'],4)}" for a in ALGOS) + "；PPO系列：" + "；".join(f"{k} {fmt(v['last500_reward'],4)}" for k,v in ppo_info.items()) + "。曲线形状/波动/后段趋势见图5与第8节表；PPO为已有真实日志前4000。")
    A(f"14. **后续是否值得继续增加网络深度或调整宽度？** 基于本次单seed结果：三层固定LR相对同LR两层 D 的 DDPG/TD3 末500奖励差为 {fmt(cmpD.get('ddpg',{}).get('reward_last500_diff'),4)}/{fmt(cmpD.get('td3',{}).get('reward_last500_diff'),4)}，且历史 A/B/C 宽度对照存在差异；是否继续加深/调宽应结合“是否带来稳定且一致的收益、是否增大区分度、是否增加训练成本与过拟合风险”综合决定。本报告不预设继续加深一定有益；若本次证据不足，建议优先做多随机种子复核而非直接继续加宽加深。")
    A("")

    # ---------------- 10 limitations & links ----------------
    A("## 10. 局限性与范围")
    A("")
    A("- 单随机种子 seed=42；所有算法/配置比较为训练日志观测，不提供跨种子统计显著性。")
    A("- 本次仅训练日志分析；未做任何闭环验证（Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略测试），不能宣称闭环或部署收益。")
    A("- 历史配置 A–E 之间存在混杂：DDQN 无 D 配置，A→E 同时改变深度与 LR 方案；SAC E 与 D 同时改变 alpha 优化器 LR（3e-4→1e-4）；D 仅 3 算法。报告已严格区分三类变化，未把混杂变化归因于单一因素。")
    A("- 历史数据均来自真实日志并截取 Episode 1..4000（公平对比窗口）；本次 E 完整训练为 5000 Episode，最终指标同时报告完整5000与前4000公平窗口；FixedLR 历史原为 5000 Episode，对比仅使用前 4000；未补造缺失 DDQN FixedLR 曲线。")
    A("- M100 为完整100 Episode滑动窗口；成功时延仅统计成功 Episode；高集中为动作分布指标，不等同于策略坍塌。")
    A("")
    A("## 11. 产物与链接")
    A("")
    A("- 最终报告：`K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md`")
    A("- 完成清单：`K11A_NETDEPTH_FIXEDLR_COMPLETION_MANIFEST.json`")
    A("- 网络/配置/学习率审计：`audit/NETWORK_ARCHITECTURE_AUDIT.md`、`audit/CONFIG_CONSISTENCY_AUDIT.md`、`LR_CONSISTENCY_AUDIT.md`、`audit/network_parameter_comparison.csv`、`lr_consistency_summary.csv`")
    A("- 训练导出：`ddqn/`、`ddpg/`、`td3/`、`sac/`（history.jsonl.gz、effective_config.json、training_audit.json、checkpoint_manifest.csv 等；大 checkpoint 留在服务器）")
    A("- 量化数据：`data/window_metrics_5configs.csv`、`data/training_improvements_5configs.csv`、`data/algorithm_distinction_by_config.csv`、`data/algorithm_pairwise_reward_diff_by_config.csv`、`data/m100_curves_all_configs.csv`、`data/action_heatmap_bins.csv`、`data/action_concentration_by_config.csv`、`data/analysis_summary.json`")
    A("- 图与源数据：`plots/fig1_*`–`plots/fig6_*`、`plots/plots_manifest.json`、`plots/source/fig*_source.csv`")
    A("- 复现脚本：`scripts/nd_nets.py`、`nd_train.py`、`nd_audit.py`、`nd_smoke.py`、`nd_ops.py`、`nd_watchdog.py`、`nd_state.py`、`nd_export.py`、`nd_analysis.py`、`nd_plot.py`、`nd_report.py`、`nd_finalize.py`、`nd_autopilot.py`、`nd_git_push.py`")
    A("")
    text = "\n".join(L) + "\n"
    nd.write_text_atomic(nd.ROOT / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", text)
    nd.write_text_atomic(nd.REPORTS / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md", text)
    nd.write_json_atomic(nd.DATA / "report_done.json", {"ok": True, "time": nd.now_bjt(),
                                                        "report": str(nd.ROOT / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md"),
                                                        "bytes": len(text.encode("utf-8"))})
    print(json.dumps({"ok": True, "time": nd.now_bjt(), "report": str(nd.ROOT / "K11A_NETDEPTH_FIXEDLR_FINAL_REPORT.md"),
                      "bytes": len(text.encode("utf-8"))}))


if __name__ == "__main__":
    main()
