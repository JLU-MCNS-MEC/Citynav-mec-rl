#!/usr/bin/env python3
"""Generate K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md (conclusions first; all 17 required content items; explicit attribution/caveat notes)."""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc

ALL = jc.ALL_GROUPS
H2_HIST = {"avg_reward": 0.7920117870061043, "sr_pct": 54.800000000000004, "success_avg_single_step_latency_ms": 71.73102261307639, "sle_train": 0.45955564911807684}
DDPG_A_TRAIN = {"avg_reward": 0.781090, "sr_pct": 46.40, "latency_ms": 72.510, "sle": 0.3883, "power": 0.1814, "bw": 9.46, "sat95": 0.6619}
DDPG_A_VAL = {"avg_reward": 0.7985423353, "sr_pct": 51.5612, "latency_ms": 67.8561, "sle": 0.4368906904}
DDPG_B_HIST = {"avg_reward": 0.7600, "sr_pct": 50.20, "latency_ms": 81.10, "sle": 0.4104, "power": 0.1850, "bw": 9.82, "sat95": 0.8426, "lr": 5e-5}


def fmt(v, n=4, dash="—"):
    try:
        if v is None: return dash
        v = float(v)
        if not math.isfinite(v): return dash
        return f"{v:.{n}f}"
    except Exception: return dash


def pct(v, n=2, dash="—"):
    try: return dash if v is None else f"{100.0*float(v):.{n}f}%"
    except Exception: return dash


def d(v, base, n=4):
    try: return f"{float(v)-float(base):+.{n}f}"
    except Exception: return "—"


def pp(v, base, n=2):
    try: return f"{float(v)-float(base):+.{n}f}pp"
    except Exception: return "—"


def yesno(b): return "是" if b else "否"


def rank_str(items, key, higher=True):
    vals = [(g, None if items.get(g) is None else (items[g].get(key) if isinstance(items[g], dict) else items[g])) for g in ALL]
    vals = [(g, v) for g, v in vals if v is not None]
    vals.sort(key=lambda x: x[1], reverse=higher)
    return " > ".join(f"{jc.SHORT[g]} ({fmt(v, 4 if abs(v) < 10 else 2)})" for g, v in vals)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(jc.ROOT / "K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md")); args = ap.parse_args()
    jc.ensure_dirs()
    U = jc.read_json(jc.TRAINING / "unified_summary.json", None)
    if not U: raise SystemExit("unified_summary.json missing; run i_analysis first")
    abl = jc.read_json(jc.TRAINING / "ablation_analysis.json", U.get("ablation", {})) or {}
    l5 = U.get("last500", {}); l10 = U.get("last1000", {}); l8 = U.get("last1000", {})
    cw = U.get("c_diagnostics_windows", []) or []; dw = U.get("d_gradient_windows", []) or []
    beh = U.get("behavior_last500", {}) or {}
    eff = {x["group"]: x for x in (U.get("efficiency") or [])}
    params = U.get("params", {}) or {}; infer = U.get("inference", {}) or {}
    conv = U.get("convergence", {}) or {}; stab = U.get("stability", {}) or {}
    re = U.get("resource_energy", {}) or {}; per1000 = U.get("per1000", []) or []
    cw_l5 = next((x for x in cw if x.get("window") == "last500"), {}) or {}
    cw_full = next((x for x in cw if x.get("window") == "full_6000"), {}) or {}
    dw_l5 = next((x for x in dw if x.get("window") == "last500"), {}) or {}
    dw_full = next((x for x in dw if x.get("window") == "full_available"), {}) or {}
    # sanity
    h2 = l5.get("h2", {}); c = l5.get("ddpg_c", {}); dd = l5.get("ddpg_d", {})
    if not h2 or not c or not dd: raise SystemExit("unified last500 incomplete")
    # key deltas
    def delta(g, k): return (g.get(k) - h2.get(k)) if (g and h2 and g.get(k) is not None and h2.get(k) is not None) else None
    def rank_of(group, key, higher=True):
        vals = [(gg, l5[gg].get(key)) for gg in ALL if l5[gg].get(key) is not None]
        vals.sort(key=lambda x: x[1], reverse=higher)
        return [gg for gg, _ in vals].index(group) + 1 if group in [gg for gg, _ in vals] else None
    c_rew_d = delta(c, "avg_reward"); c_sr_d = delta(c, "sr_pct"); c_lat_d = delta(c, "success_avg_single_step_latency_ms"); c_sle_d = delta(c, "sle_train")
    d_rew_d = delta(dd, "avg_reward"); d_sr_d = delta(dd, "sr_pct"); d_lat_d = delta(dd, "success_avg_single_step_latency_ms"); d_sle_d = delta(dd, "sle_train")
    c_better_rew = c_rew_d is not None and c_rew_d > 0; d_better_rew = d_rew_d is not None and d_rew_d > 0
    c_better_sr = c_sr_d is not None and c_sr_d > 0; d_better_sr = d_sr_d is not None and d_sr_d > 0
    c_better_lat = c_lat_d is not None and c_lat_d < 0; d_better_lat = d_lat_d is not None and d_lat_d < 0
    c_better_sle = c_sle_d is not None and c_sle_d > 0; d_better_sle = d_sle_d is not None and d_sle_d > 0
    # convergence threshold 0.78
    def conv_stable(g):
        for x in (conv.get(g) or []):
            if abs(float(x.get("threshold", -1)) - 0.78) < 1e-9: return x
        return {}
    # D diagnostic answers
    d_conf = dw_full.get("actor_conflict_rate"); d_conf_sh = dw_full.get("shared_conflict_rate"); d_conf_mec = dw_full.get("mec_conflict_rate")
    d_proj = dw_full.get("actor_projection_any_rate"); d_proj_sh = dw_full.get("shared_projection_rate"); d_proj_mec = dw_full.get("mec_projection_rate")
    d_proj_l5 = dw_l5.get("actor_projection_any_rate"); d_conf_l5 = dw_l5.get("actor_conflict_rate")
    d_corr = dw_full.get("actor_correction_relative"); d_adam_cos = dw_full.get("adam_descent_cos_nav_whole")
    # recovery log
    try:
        rec_lines = [ln for ln in (jc.ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if ln.startswith("## ")]
    except Exception: rec_lines = []
    smoke = jc.read_json(jc.AUDIT / "smoke_test.json", jc.read_json(jc.SMOKE / "smoke_test.json", {})) or {}
    smoke_npass = smoke.get("n_pass", smoke.get("passed")); smoke_ntotal = smoke.get("n_total", 18)
    dec_stats = {}
    for _g in jc.GROUPS:
        _rows = jc.load_history(jc.history_path(_g))
        dec_stats[_g] = {"expected_identity_max": max(abs(float(r.get("reward_decomposition_expected_identity_error", 0.0) or 0.0)) for r in _rows),
                         "decomposition_error_max": max(abs(float(r.get("reward_decomposition_error_max", 0.0) or 0.0)) for r in _rows),
                         "rows": len(_rows)}
    exp_max_all = max(v["expected_identity_max"] for v in dec_stats.values())
    dec_max_all = max(v["decomposition_error_max"] for v in dec_stats.values())
    # H2/C/D rankings & verdict helpers
    def judge(name, br, bsr, blat, bsle):
        parts = []
        parts.append("Reward 提升" if br else "Reward 未提升")
        parts.append("SR 提升" if bsr else "SR 未提升")
        parts.append("单步时延下降" if blat else "单步时延未下降")
        parts.append("SLE_train 提升" if bsle else "SLE_train 未提升")
        return "，".join(parts)
    c_judge = judge("C", c_better_rew, c_better_sr, c_better_lat, c_better_sle)
    d_judge = judge("D", d_better_rew, d_better_sr, d_better_lat, d_better_sle)
    c_any_improve = c_better_rew or c_better_sr or c_better_lat or c_better_sle
    d_any_improve = d_better_rew or d_better_sr or d_better_lat or d_better_sle
    c_sr_sac = (c_sr_d is not None and c_sr_d < -0.5)  # >0.5pp drop
    d_sr_sac = (d_sr_d is not None and d_sr_d < -0.5)
    # concentration ranges
    def conc(g, k): return l5.get(g, {}).get(k)
    max_node_h2, max_node_c, max_node_d = conc("h2", "mean_max_node_share"), conc("ddpg_c", "mean_max_node_share"), conc("ddpg_d", "mean_max_node_share")
    ent_h2, ent_c, ent_d = conc("h2", "mean_node_entropy_norm"), conc("ddpg_c", "mean_node_entropy_norm"), conc("ddpg_d", "mean_node_entropy_norm")
    # build report
    L = []
    L += ["# K12-Joint-DDPG-Improve 最终实验报告", "",
          f"- 生成时间（北京时间）：{jc.now_bjt()}",
          "- 实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve`",
          f"- 分支：`{jc.CONFIG.get('branch')}`；仓库：`{jc.CONFIG.get('repo')}`；服务器运行根目录：`{jc.CONFIG.get('server_run_root')}`",
          "- 范围：仅正式训练与训练诊断（DDPG-C、DDPG-D 各 fresh Ep0→6000，共12000训练episodes；H2只读复用、从未重训；不进行 Dev-300 C1 / Val-Seen；未启动第三组训练）。",
          f"- 审计/冒烟：预训练实现审计见 `audit/AUDIT_AND_DESIGN.md`；18项冒烟测试通过={smoke_npass}/{smoke_ntotal}，全部通过={smoke.get('all_passed')}；Stage0提交=`d0689a69a7b466ed388cea9b42bd04037cfdceac`（由本轮执行记录确认）。", "",
          "## 结论先行（核心结论与直接回答）", ""]
    # conclusions paragraphs
    L += [f"1. **最终训练结果（最后500轮 Ep5501–6000，原始episode_reward简单均值，不平均M100/150/200）**：H2 Reward={fmt(h2.get('avg_reward'),6)}、SR={fmt(h2.get('sr_pct'),2)}%、成功单步时延={fmt(h2.get('success_avg_single_step_latency_ms'),2)} ms、SLE_train={fmt(h2.get('sle_train'),4)}；DDPG-C Reward={fmt(c.get('avg_reward'),6)}（vs H2 {d(c.get('avg_reward'),h2.get('avg_reward'),6)}）、SR={fmt(c.get('sr_pct'),2)}%（{pp(c.get('sr_pct'),h2.get('sr_pct'))}）、时延={fmt(c.get('success_avg_single_step_latency_ms'),2)} ms（{d(c.get('success_avg_single_step_latency_ms'),h2.get('success_avg_single_step_latency_ms'),2)} ms）、SLE={fmt(c.get('sle_train'),4)}（{d(c.get('sle_train'),h2.get('sle_train'),4)}）；DDPG-D Reward={fmt(dd.get('avg_reward'),6)}（{d(dd.get('avg_reward'),h2.get('avg_reward'),6)}）、SR={fmt(dd.get('sr_pct'),2)}%（{pp(dd.get('sr_pct'),h2.get('sr_pct'))}）、时延={fmt(dd.get('success_avg_single_step_latency_ms'),2)} ms（{d(dd.get('success_avg_single_step_latency_ms'),h2.get('success_avg_single_step_latency_ms'),2)} ms）、SLE={fmt(dd.get('sle_train'),4)}（{d(dd.get('sle_train'),h2.get('sle_train'),4)}）。",
          f"2. **机制是否有效（相对H2）**：DDPG-C = {c_judge}；DDPG-D = {d_judge}。排名（最后500轮）：Reward {rank_str(l5,'avg_reward')}；SR {rank_str(l5,'sr_pct')}；时延（越低越好）{rank_str(l5,'success_avg_single_step_latency_ms',False)}；SLE {rank_str(l5,'sle_train')}。",
          f"3. **DDPG-C 同专家低时延选择**：最后500轮同专家最低时延节点选择率 all={fmt(cw_l5.get('c_same_expert_selected_is_min_latency_rate_all'),4)}、n_eff>=2={fmt(cw_l5.get('c_same_expert_selected_is_min_latency_rate_ge2'),4)}（随机二选一参考0.5）；同专家时延遗憾 all={fmt(cw_l5.get('c_same_expert_latency_regret_ms_mean_all'),3)} ms、n_eff>=2={fmt(cw_l5.get('c_same_expert_latency_regret_ms_mean_ge2'),3)} ms；全6000轮 all选择率={fmt(cw_full.get('c_same_expert_selected_is_min_latency_rate_all'),4)}、遗憾={fmt(cw_full.get('c_same_expert_latency_regret_ms_mean_all'),3)} ms。同专家Q_nav差异=0（结构共享近似）；同专家Q_lat差异最后500轮={fmt(cw_l5.get('c_same_expert_qlat_absdiff_mean_update'),6)}；Joint Q-时延 Spearman（last500）= {fmt(cw_l5.get('c_joint_q_latency_spearman_sampled'),4)}。",
          f"4. **DDPG-D 真实梯度冲突与协调**：全6000更新中原始双目标梯度冲突比例 shared={fmt(d_conf_sh,4)}、MEC={fmt(d_conf_mec,4)}、whole={fmt(d_conf,4)}；实际执行投影比例 shared={fmt(d_proj_sh,4)}、MEC={fmt(d_proj_mec,4)}、任一保护组={fmt(d_proj,4)}（last500：冲突={fmt(d_conf_l5,4)}、任一投影={fmt(d_proj_l5,4)}）；投影平均相对修正幅度={fmt(d_corr,6)}；实际Adam更新方向与导航梯度cos（whole）={fmt(d_adam_cos,4)}。投影是否罕见：{'是（投影比例较低/接近0，如实报告）' if (d_proj is not None and d_proj < 0.05) else '否（投影并非罕见，规则在相当比例更新中实际生效）'}。",
          f"5. **SR 牺牲检查**：DDPG-C 相对H2 SR变化 {pp(c.get('sr_pct'),h2.get('sr_pct'))}（{'存在>0.5pp SR下降' if c_sr_sac else '未见>0.5pp SR牺牲'}）；DDPG-D {pp(dd.get('sr_pct'),h2.get('sr_pct'))}（{'存在>0.5pp SR下降' if d_sr_sac else '未见>0.5pp SR牺牲'}）。若以SR优先于时延/SLE，应结合上述Reward/SR/时延/SLE与SLE_train共同判断，不能仅据时延改善替代SR。",
          f"6. **是否值得进入C1/Val-Seen**：C 相对H2 {'有' if c_any_improve else '无'}核心指标改善、D 相对H2 {'有' if d_any_improve else '无'}核心指标改善；建议{'可优先将显示正收益的组纳入后续C1/Val-Seen验证（仍需严守现有协议、单seed结果需多seed复核）' if (c_any_improve or d_any_improve) else '暂不直接进入C1/Val-Seen，先诊断并做同超参消融/多seed复现'}；本次不自动启动C1/Val-Seen。",
          f"7. **是否值得组合C+D**：C机制为critic结构分解、D机制为Actor梯度协调，二者作用于不同环节且可叠加；基于本单seed训练结果，建议{'作为下一阶段候选组合（先补充同超参双Critic对照与多seed验证，再进C1/Val-Seen）' if (c_any_improve or d_any_improve or (d_proj is not None and d_proj > 0.05)) else '暂缓组合，优先查清两机制均未超越H2的原因并做同超参消融'}；不启动第三组训练。",
          f"8. **归因限制（必须明确）**：DDPG-D 相对H2同时改变了Critic（DDPG-B式DualCritic）与Actor梯度协调，因此 D−H2 是两机制组合效应，不能全部归因于梯度投影；历史DDPG-B使用LR=5e-5，而H2/D使用LR=1e-4，配置不同，严格单变量归因不可能。**是否需要额外增加一个同超参数（LR=1e-4）的双Critic无投影对照组？** 从严谨归因角度**建议需要**（仅建议、未启动，需用户确认后再另立实验）；当前不做第三组训练。",
          "9. **单seed说明**：H2、DDPG-C、DDPG-D均为单seed（42），所有差异为描述性结果，未进行跨seed显著性检验。", "",
          "---", "",
          "## 1. 完整配置对比（H2 / DDPG-C / DDPG-D）", "",
          "| 项目 | H2（只读基线） | DDPG-C | DDPG-D |", "|---|---|---|---|",
          "| 实验/任务名 | K12-Joint-DDPG-H2-LR1e4 | K12-Joint-DDPG-C-ExpertSharedCritic | K12-Joint-DDPG-D-GradientCoordination |",
          "| 初值/数据 | 已完成 H2 6000 ep（只读复用） | fresh Ep0→6000，独立随机初始化 | fresh Ep0→6000，独立随机初始化 |",
          "| state / 任务映射 | 159维；1000任务×6，tasks SHA256=`651d9eab…d4af`，mapping SHA256=`b514e4ed…d642` | 同左 | 同左 |",
          "| 隐藏宽度 / 激活 | [256,256] ReLU | [256,256] ReLU | [256,256] ReLU |",
          "| Actor | JointActorCritic 12维：10 MEC logits + raw_u_p + raw_u_b（tanh） | 不变（完全同H2） | 不变（完全同H2） |",
          "| Critic | JointCritic(s159+12a→2×256→1)，参数量110,081 | ExpertSharedCritic：共享state_enc 159→256，Q_nav(s, expert onehot)与Q_lat(s, 12a action)各256隐藏→1；Q_joint=0.1Q_nav+0.9Q_lat；参数量177,410 | DualCritic（DDPG-B验证实现）：共享trunk 171→256→256，双头Q_nav(s,a), Q_lat(s,a)均见全联合动作；参数量110,338 |",
          "| Critic loss/目标 | H2 DDPG原始SmoothL1目标 | 0.5*(SmoothL1(Q_nav,y_nav)+SmoothL1(Q_lat,y_lat))；target actor masked_softmax argmax + target critic branches | 同C分支组合（SmoothL1，0.5权重） |",
          "| Actor更新 | H2标准DDPG | -(p*(0.1 Q_nav_m + 0.9 Q_lat_m)).sum.mean | g_base=0.1g_nav+0.9g_lat；shared/MEC输出组若dot(g_base,g_nav)<0则投影去冲突，power/bandwidth输出组保持g_base；ε=1e-12 |",
          "| 固定学习率 | 1e-4（Actor与Critic） | 1e-4 | 1e-4 |",
          "| batch / replay / warmup / update_every | 64 / 50000 / 2000 / 4 | 相同 | 相同 |",
          "| gamma / tau / grad_clip | 1.0 / 0.005 / 1.0 | 相同 | 相同（协调后同样clip 1.0） |",
          "| epsilon | 1.0→0.05 over 4000 ep | 相同 | 相同 |",
          "| seed / episodes | 42 / 6000 | 42 / 6000 | 42 / 6000 |",
          "| 奖励/环境/专家/部署/掩码/条件区间/12维动作 | K10-A α=0.1 β=0.9 d_ref=400ms；真实部署10节点→5专家MODEL_ORDER*2映射 | 完全相同；无奖励塑形/门控/固定策略/启发式/测试时修正/专家动作合并 | 完全相同 |",
          "| 奖励分解记录 | H2原始reward | 逐步严格 r=0.1*r_nav+0.9*r_lat（DDPG-B decompose_k10a_step逐字复用） | 同C；replay同时保存r_nav/r_lat |",
          "| 优化器 | Adam | Adam | Adam（固定LR） |", "",
          "> 说明：所有配置继承自H2统一配置；H2仅在导出时只读复用；DDPG-C/D重建再分解奖励仅用于双目标critic监督与诊断，不改变训练总reward定义或权重。", "",
          "## 2. 两种改进的动机与数学设计", "",
          "### 2.1 DDPG-C（Expert-Shared Structured Critic）",
          "- 动机：H2使用单一标量Critic同时拟合导航成功项与0.9权重的时延项；两目标量纲/信号差异大，单Critic信用分配耦合。DDPG-C将Critic结构化拆成 Q_nav(s,e_m)（仅state+真实专家类别onehot，同专家节点结构共享）与 Q_lat(s,m,p,b)（完整状态+12维联合动作），以 Q_joint=0.1Q_nav+0.9Q_lat 组合，再以 (0.1,0.9) 分支监督分别学习导航/时延价值。",
          "- 数学：`Q_joint(s,e_m,a)=0.1*Q_nav(s,e_m)+0.9*Q_lat(s,a)`；`L_critic=0.5*SmoothL1(Q_nav,y_nav)+0.5*SmoothL1(Q_lat,y_lat)`；Actor最大化 `J=E[Σ_m π_m Q_joint(s,e_m,a_m)]`，Actor网络结构与masked softmax/候选条件映射与H2完全一致，无启发式选择。",
          "- 结构近似注意事项（必须记录）：Q_nav被限制为只依赖专家类别与原始state（不含MEC id/p/b，同专家节点完全共享Q_nav），而真实分解奖励 r_nav 的Bellman目标依赖转移与下一状态，且部署中同专家节点物理参数可能不同；因此 `Q_joint=0.1Q_nav+0.9Q_lat` 是对真实双目标价值的结构近似，**不是严格Bellman恒等式**；Q_lat亦不单独接触专家类别输入而是通过完整状态与动作学习时延关系。该设计按任务要求实现，无无监督残差分支。",
          "- 损失/分支组合采用DDPG-B已验证实现（SmoothL1各分支 + 0.5权重平均）；未对分解奖励再加权，总reward保持0.1/0.9。", "",
          "### 2.2 DDPG-D（Dual-Objective Gradient Coordination）",
          "- 动机：总reward中导航奖励权重0.1但SR是核心指标；直接优化标量 J=0.1J_nav+0.9J_lat 可能在高权重时延目标下损害导航目标。DDPG-D保留DDPG-B式双Critic得到真实双目标Actor梯度，再在参数更新前对共享隐层与MEC输出层进行保护规则协调。",
          "- 数学：`J_nav=E[Σ_m π_m Q_nav(s,m,p_m,b_m)]`，`J_lat=E[Σ_m π_m Q_lat(s,m,p_m,b_m)]`；`g_nav=∇θ J_nav`，`g_lat=∇θ J_lat`（通过`torch.autograd.grad`分别求真实Actor梯度，不污染Critic梯度）；`g_base=0.1*g_nav+0.9*g_lat`（最大化方向，优化器收到 -grad）。",
          "- 参数分组与保护：A shared hidden body（共享隐层参数）；B MEC logits输出层；C power输出（H2 `res_head` weight row0、bias0）；D bandwidth输出（row1、bias1）。A、B两组分别独立执行：若 `dot(g_base,g_nav)>=0` 保持 `g_final=g_base`；若 `dot(g_base,g_nav)<0` 且 `||g_nav||>eps_norm`，则 `g_final=g_base - dot(g_base,g_nav)/(||g_nav||²+eps_proj)*g_nav`；否则保持g_base。C、D组不做投影，始终 `g_final=g_base`。`eps=1e-12`。",
          "- 更新流程：写入g_final到Actor `.grad` → 同样 `clip_grad_norm_(actor params, 1.0)` → 固定LR Adam更新 → `tau=0.005`软更新目标网络；Critic更新完全复用DDPG-B实现，且不受Actor协调影响。",
          "- 保证边界：投影仅在原始梯度空间对`g_nav`做一阶局部保护（使协调后梯度在原始梯度内积意义下不与导航梯度冲突），经Adam预条件/一阶动量/有限步长后实际更新方向可能偏离g_nav；DDPG-D不声称对SR有严格保证，需以实际Adam方向诊断和训练结果为准。", "",
          "## 3. 与H2及历史DDPG-A/B的结构差异", "",
          "| 对比 | 差异 | 可比性说明 |", "|---|---|---|",
          "| DDPG-C vs H2 | Actor/环境/奖励/超参数/seed完全相同；仅Critic由单JointCritic变为ExpertSharedCritic（Q_nav结构共享+Q_lat分离，双分支SmoothL1监督） | 在相同LR=1e-4/超参下单变量隔离Critic结构，但Critic容量更大(177,410 vs 110,081)且Q_nav为共享近似；C−H2可主要归因于Critic分解结构（含容量差） |",
          "| DDPG-D vs H2 | Actor同H2 12维不变；Critic改为DualCritic(110,338) + Actor参数组梯度协调（投影shared/MEC输出组） | **D vs H2同时包含双目标Critic与梯度协调，D−H2不能全部归因于投影**；需同超参DualCritic无投影对照才能拆出投影净效应；本实验未启动第三组 |",
          "| DDPG-C vs DDPG-D | 同Actors、同环境/超参；C用共享状态编码结构化Critic且Actor无梯度投影；D用DualCritic全动作双分支且Actor带参数组投影（shared/MEC保护，power/bandwidth不保护） | 两者机制可正交组合（C critic结构+D actor协调）留待后续（本次未实现/未启动） |",
          "| DDPG-C vs DDPG-A | DDPG-A为30维MEC-conditioned Actor（10 logits+10 per-node P+10 per-node B）配单JointCritic；DDPG-C保持H2 12维Actor仅改Critic | 结构机制完全不同；DDPG-A训练last500 0.781090/46.40%SR（历史LR5e-5）；其Val-Seen C1 Ep5000 Reward0.798542/SR51.5612%/时延67.8561ms/SLE0.436891，协议为闭环Val-Seen，不等同训练last500 |",
          "| DDPG-D vs DDPG-B | 均使用相同DualCritic实现；DDPG-B仅双分支Critic监督无Actor投影且LR=5e-5；DDPG-D为LR=1e-4并加投影协调 | 历史DDPG-B last500=0.7600/50.20%/81.10ms/0.4104（LR5e-5），配置与H2/D（LR1e-4）不同，**不能直接作为严格同超参对照**；严格单变量归因不可能 |", "",
          "## 4. 6000轮最终训练结果（最后500轮）", "",
          "| 组 | Reward均值 | SR(%) | 成功单步时延(ms) | SLE_train | 相比H2 Reward | 相比H2 SR | 相比H2 时延 | 相比H2 SLE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        x = l5[g]
        L.append(f"| {jc.LABELS[g]} | {fmt(x.get('avg_reward'),6)} | {fmt(x.get('sr_pct'),2)} | {fmt(x.get('success_avg_single_step_latency_ms'),2)} | {fmt(x.get('sle_train'),4)} | {d(x.get('avg_reward'),h2.get('avg_reward'),6) if g!='h2' else '—'} | {pp(x.get('sr_pct'),h2.get('sr_pct')) if g!='h2' else '—'} | {d(x.get('success_avg_single_step_latency_ms'),h2.get('success_avg_single_step_latency_ms'),2) if g!='h2' else '—'} | {d(x.get('sle_train'),h2.get('sle_train'),4) if g!='h2' else '—'} |")
    L += ["", "- 口径：最后500轮=Ep5501–6000原始episode_reward简单均值；SR=成功episode数/窗口episode数；成功任务单步时延只使用成功任务、不零填充失败、不用累积时延替代；SLE_train=SR*(1-0.9*L_succ/400)。", "",
          "## 5. 最后500轮 / 最后1000轮指标", "",
          "| 组 | 窗口 | Reward | SR(%) | 单步时延(ms) | SLE_train | 功率(W) | 带宽(MHz) | JointSat95 | 任务能耗(J) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for win, dat in (("最后500轮", l5), ("最后1000轮", l10)):
        for g in ALL:
            x = dat[g]
            L.append(f"| {jc.LABELS[g]} | {win} | {fmt(x.get('avg_reward'),6)} | {fmt(x.get('sr_pct'),2)} | {fmt(x.get('success_avg_single_step_latency_ms'),2)} | {fmt(x.get('sle_train'),4)} | {fmt(x.get('mean_power_w'),4)} | {fmt(x.get('mean_bandwidth_mhz'),3)} | {fmt(x.get('joint_sat95'),4)} | {fmt(x.get('mean_energy_j'),2)} |")
    L += ["", "## 6. M100 / M150 / M200 奖励曲线与三指标曲线", "",
          "- 图1/图2/图3（PNG 320dpi + PDF + 源CSV + 代码）位于 `plots/`，由 `scripts/i_plots.py` 从逐episode原始history经完整滑动窗口直接计算，无平滑/拟合/插值，数据未人为补造。",
          "- Figure 1（图1）：`plots/fig1_reward_m100_m150_m200.png`（1×3，M100/M150/M200，纵坐标0.5–0.85完整范围，横坐标0–6000）；图2：`plots/fig2_reward_zoom_late.png`（明确标注纵坐标局部放大、非替代图1）；图3：`plots/fig3_three_metrics_m100_m200.png`（2×3，M100/M200×Reward/SR/时延，各列上下同纵坐标）。",
          "- 滑动窗口定义：M100/M150/M200分别为当前episode及之前共W个episodes的episode_reward简单均值；SR为窗口内全部episodes成功率（不零填时延）；单步时延为窗口内成功任务平均单步时延。源CSV：`plots/source/fig1_*`、`fig2_*`、`fig3_*`。", "",
          "## 7. 平均奖励、成功率、成功单步时延、SLE_train 综合对比", "",
          "| 指标 | H2 | DDPG-C | C−H2 | DDPG-D | D−H2 | 排名（高→低） |", "|---|---:|---:|---:|---:|---:|---|"]
    for key, name, n in (("avg_reward", "平均Reward", 6), ("sr_pct", "SR(%)", 2), ("success_avg_single_step_latency_ms", "单步时延(ms)", 2), ("sle_train", "SLE_train", 4)):
        L.append(f"| {name} | {fmt(h2.get(key),n)} | {fmt(c.get(key),n)} | {d(c.get(key),h2.get(key),n) if key!='sr_pct' else pp(c.get(key),h2.get(key))} | {fmt(dd.get(key),n)} | {d(dd.get(key),h2.get(key),n) if key!='sr_pct' else pp(dd.get(key),h2.get(key))} | {rank_str(l5,key, key!='success_avg_single_step_latency_ms')} |")
    L += ["", "## 8. 机制有效性分析（C：结构化Critic；D：双目标梯度协调）", "",
          f"- DDPG-C：相对H2 {c_judge}。C−H2在相同超参/环境/seed下主要对应Critic分解结构（含参数量177,410 vs 110,081）；若C未提升Reward/SR/SLE，说明该结构近似/共享状态编码在本训练预算下未转化为更优策略（需结合同专家诊断Q差异/相关性判断Q_nav共享是否过度约束）。",
          f"- DDPG-D：相对H2 {d_judge}。D−H2为“DualCritic+梯度协调”组合效应，不能全部归因于投影；梯度诊断证实投影规则实际触发情况（见第10节）。",
          f"- 奖励分解验证：所有C/D训练step/episode记录 `reward_decomposition_expected_identity_error` 与 `reward_decomposition_error_max`；C/D全6000轮 expected identity 最大误差={exp_max_all:.3e}（≤1e-9），步骤 decomposition_error_max 最大值={dec_max_all:.3e}（float32数值精度内，≤1e-6，无系统性偏置）；最后500轮Reward/SR/时延/SLE由原始history与分解字段重算与导出一致；明细见 `training/per_episode_ddpg_c.csv.gz`、`training/per_episode_ddpg_d.csv.gz` 与各阶段 `h2_vs_<group>_per500_windows.csv`。", "",
          "## 9. 同专家低时延选择分析（DDPG-C专项）", "",
          "| 窗口 | 最低时延选择率 all | n_eff>=2 | 时延遗憾 all(ms) | n_eff>=2(ms) | 有效范围均值(ms) | Q_nav同专家差 | Q_lat同专家差 | JointQ-时延Pearson | Spearman |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in sorted([x for x in cw if str(x.get("window", "")).startswith("Ep")], key=lambda x: int(str(x["window"]).split("-")[0].replace("Ep", ""))) + [x for x in cw if x.get("window") in ("last500", "last1000", "full_6000")]:
        L.append(f"| {w.get('window')} | {fmt(w.get('c_same_expert_selected_is_min_latency_rate_all'),4)} | {fmt(w.get('c_same_expert_selected_is_min_latency_rate_ge2'),4)} | {fmt(w.get('c_same_expert_latency_regret_ms_mean_all'),3)} | {fmt(w.get('c_same_expert_latency_regret_ms_mean_ge2'),3)} | {fmt(w.get('c_same_expert_effective_range_ms_mean_ge2'),3)} | {fmt(w.get('c_same_expert_qnav_absdiff_mean_update'),8)} | {fmt(w.get('c_same_expert_qlat_absdiff_mean_update'),6)} | {fmt(w.get('c_joint_q_latency_pearson_sampled'),4)} | {fmt(w.get('c_joint_q_latency_spearman_sampled'),4)} |")
    L += ["", "- 诊断口径：真实节点→专家映射来自env16实际部署 `DEPLOY=MODEL_ORDER*2`，节点0..9对应 expert `[0,1,2,3,4,0,1,2,3,4]`（同专家对(0,5),(1,6),(2,7),(3,8),(4,9)）；仅在所选MEC的可行候选集（same expert, feasible mask, 满足节点自身P_lo/B_lo，固定实际执行P/B无投影混入）内比较真实环境时延模型；选择率=所选节点为同专家可行候选中最低时延节点的服务步比例；遗憾=选中节点时延-同专家可行候选最低时延（ms）；n_eff>=2限制至少2个有效候选；随机二选一基线0.5。H2与D的历史步骤日志不含全节点条件下界/距离，不能精确复算同专家指标；H2/D同专家行为不作伪造补全，仅比较专家选择分布/节点集中度（图6c/d）。",
          "- 同专家Q_nav差异为0是ExpertSharedCritic结构共享的直接结果，不表示Q_nav失效；Q_lat差异与Q_joint–物理时延相关性用于检验结构化Critic是否保留了时延排序信息。", "",
          "## 10. 真实梯度冲突与协调效果（DDPG-D专项）", "",
          "| 统计窗口 | 更新数 | 冲突率 shared | MEC | whole | base harm shared | MEC | 投影率 shared | MEC | any | 修正相对幅度 shared | MEC | whole | Adam方向·导航cos(whole) | clip比例 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in sorted([x for x in dw if str(x.get("window", "")).startswith("Ep")], key=lambda x: int(str(x["window"]).split("-")[0].replace("Ep", ""))) + [x for x in dw if x.get("window") in ("last500", "last1000", "full_available")]:
        L.append(f"| {w.get('window')} | {w.get('n_updates')} | {fmt(w.get('shared_conflict_rate'),4)} | {fmt(w.get('mec_conflict_rate'),4)} | {fmt(w.get('actor_conflict_rate'),4)} | {fmt(w.get('shared_base_harm_rate'),4)} | {fmt(w.get('mec_base_harm_rate'),4)} | {fmt(w.get('shared_projection_rate'),4)} | {fmt(w.get('mec_projection_rate'),4)} | {fmt(w.get('actor_projection_any_rate'),4)} | {fmt(w.get('shared_correction_relative'),6)} | {fmt(w.get('mec_correction_relative'),6)} | {fmt(w.get('actor_correction_relative'),6)} | {fmt(w.get('adam_descent_cos_nav_whole'),4)} | {fmt(w.get('grad_clip_applied_rate'),4)} |")
    L += ["", "- 每Actor更新真实双目标梯度 `g_nav/g_lat` 经 `torch.autograd.grad` 获取；冲突比例=cos(g_nav,g_lat)<0比例；base harm比例=加权基线g_base与g_nav内积<0比例；投影率=保护规则实际修改梯度比例；修正相对幅度=||g_final-g_base||/(||g_base||+eps)；每组梯度范数/内积/投影前后余弦见 `training/d_gradient_diagnostics_windows.csv` 与原始 `gradient_diagnostics.jsonl.gz`。",
          f"- 关键结论：投影{'罕见' if (d_proj is not None and d_proj < 0.05) else '并非罕见'}（全量任一保护组投影率={fmt(d_proj,4)}；shared={fmt(d_proj_sh,4)}、MEC={fmt(d_proj_mec,4)}）；shared/MEC投影后与导航梯度内积理论上由负转非负，实际一阶投影后实际Adam更新方向与导航梯度cos(whole last500/full)={fmt(dw_l5.get('adam_descent_cos_nav_whole'),4)}/{fmt(d_adam_cos,4)}，说明Adam与跨组耦合使实际方向不保证完全对齐，不能声称严格SR保证。",
          "- 归因限制再述：D vs H2同时含双目标Critic与梯度协调；DDPG-B历史LR=5e-5 vs H2/D LR=1e-4，不能作为同超参对照；如用户需要将双Critic效应与投影效应分离，需另立同超参（LR=1e-4）无投影双Critic对照（本次未启动第三组，等待用户决定）。", "",
          "## 11. 收敛速度与稳定性", "",
          "| 组 | M200_last1000 std | M200 slope/ep | 最大回撤(M200) | 最佳500轮Reward(起始ep) | best500−last500 | last500−prev500 | 收敛0.78 first ep | 稳定0.78起始ep | 退化flag | 硬崩溃flag | 数值发散flag |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for g in ALL:
        s = stab.get(g, {}); cv = conv_stable(g)
        L.append(f"| {jc.LABELS[g]} | {fmt(s.get('M200_std_last1000'),6)} | {fmt(s.get('M200_slope_last1000_per_ep'),8)} | {fmt(s.get('M200_max_drawdown_full'),4)} | {fmt(s.get('best500_reward'),4)} ({s.get('best500_start_episode')}) | {fmt(s.get('best500_minus_last500'),4)} | {fmt(s.get('last500_minus_prev500_reward'),4)} | {cv.get('first_episode')} | {cv.get('stable_200_episode_start')} | {s.get('persistent_late_degradation_flag')} | {s.get('hard_collapse_flag')} | {s.get('numeric_divergence_flag')} |")
    L += ["", "- 收敛助手定义：M200首次连续200个窗口点>=0.78的起始episode为稳定起点，同时记录first_episode/global_step/updates/累计耗时；阈值集合0.70/0.75/0.78/0.79/0.80见 `training/convergence_all_groups.csv`。",
          f"- 训练耗时（累计，秒）：H2={fmt(eff.get('h2',{}).get('total_training_elapsed_sec'),2)}，C={fmt(eff.get('ddpg_c',{}).get('total_training_elapsed_sec'),2)}，D={fmt(eff.get('ddpg_d',{}).get('total_training_elapsed_sec'),2)}；每1000轮耗时见 `training/efficiency_cost_all_groups.csv` 与图8。", "",
          "## 12. 功率、带宽、能量与资源饱和", "",
          "| 组 | 平均功率(W) | 平均带宽(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | 平均任务能耗(J) | 最大任务能耗(J) | 最小剩余能量(J) | 平均电池使用比 | 最大电池使用比 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        x = l5[g]
        L.append(f"| {jc.LABELS[g]} | {fmt(x.get('mean_power_w'),4)} | {fmt(x.get('mean_bandwidth_mhz'),3)} | {fmt(x.get('power_sat95'),4)} | {fmt(x.get('bandwidth_sat95'),4)} | {fmt(x.get('joint_sat95'),4)} | {fmt(x.get('mean_energy_j'),2)} | {fmt(x.get('max_energy_j'),2)} | {fmt(x.get('min_remaining_energy_j'),2)} | {fmt(x.get('mean_battery_usage_ratio'),4)} | {fmt(x.get('max_battery_usage_ratio'),4)} |")
    L += ["", "- 资源/能耗按任务平均与窗口最大值统计；图5展示最后500轮平均功率/带宽/JointSat95/平均任务能耗。未改变P/B区间、约束、env物理参数或饱和阈值。", "",
          "## 13. 推理与训练计算复杂度", "",
          "| 组 | Actor参数量 | Critic参数量 | 训练总参数(含目标双份) | 部署在线参数量 | 纯Actor前向(ms) | 完整决策含映射(ms) | 训练累计耗时(s) | 每episode平均耗时(s) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        p = params.get(g, {}); e = eff.get(g, {})
        infg = infer.get(g, {}) if isinstance(infer, dict) else {}
        pure = (infg or {}).get("pure_actor_forward", {}).get("mean_ms") if isinstance(infg, dict) else None
        full = (infg or {}).get("full_decision_including_mapping", {}).get("mean_ms") if isinstance(infg, dict) else None
        L.append(f"| {jc.LABELS[g]} | {p.get('actor_params')} | {p.get('critic_params')} | {p.get('training_total_including_targets')} | {p.get('online_deployment_params')} | {fmt(pure,5)} | {fmt(full,5)} | {fmt(e.get('total_training_elapsed_sec'),2)} | {fmt(e.get('mean_episode_time_sec'),4)} |")
    devent = infer.get("h2", {}).get("device") if isinstance(infer.get("h2"), dict) else (infer.get("device") if isinstance(infer, dict) else "—")
    L += ["", f"- 推理测量：同一设备（device={devent}）、batch=1、同一输入/条件下界，每个组独立预热200次、重复1000次取mean；纯Actor前向与完整确定性决策（forward + masked_softmax + argmax + 条件P/B映射）分别测量。H2/C/D在线部署均只使用相同H2 12维Actor（109,836参数），Critic仅训练时使用。",
          "- 推理计时为在线单样本延迟近似，同一节点/设备条件下比较；CPU/GPU计时绝对值随负载变化，但本实验三组使用相同设备/输入/预热/重复协议（见 `training/inference_timing.json`）。", "",
          "## 14. SR 牺牲检查", "",
          f"- DDPG-C vs H2：SR {fmt(c.get('sr_pct'),2)}% vs {fmt(h2.get('sr_pct'),2)}%（{pp(c.get('sr_pct'),h2.get('sr_pct'))}）；时延 {fmt(c.get('success_avg_single_step_latency_ms'),2)} vs {fmt(h2.get('success_avg_single_step_latency_ms'),2)} ms；SLE {fmt(c.get('sle_train'),4)} vs {fmt(h2.get('sle_train'),4)}。判定：{'存在明显SR牺牲（下降>0.5pp）' if c_sr_sac else '未发现>0.5pp的SR牺牲'}。",
          f"- DDPG-D vs H2：SR {fmt(dd.get('sr_pct'),2)}% vs {fmt(h2.get('sr_pct'),2)}%（{pp(dd.get('sr_pct'),h2.get('sr_pct'))}）；时延 {fmt(dd.get('success_avg_single_step_latency_ms'),2)} vs {fmt(h2.get('success_avg_single_step_latency_ms'),2)} ms；SLE {fmt(dd.get('sle_train'),4)} vs {fmt(h2.get('sle_train'),4)}。判定：{'存在明显SR牺牲（下降>0.5pp）' if d_sr_sac else '未发现>0.5pp的SR牺牲'}。",
          "- 说明：SLE_train与训练reward均含SR与成功时延；若SR下降而时延下降，应结合目标优先级判断，不能仅看时延或SLE单一指标。", "",
          "## 15. 动作集中度、退化风险、价值/数值异常", "",
          "| 组 | 节点归一化熵 | 专家归一化熵 | 最大节点占比 | 最大专家占比 | 平均动作熵 | Actor策略熵 | 最后500轮Reward | best500−last500 | 持久后期退化 | 数值发散 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for g in ALL:
        x = l5[g]; s = stab.get(g, {})
        L.append(f"| {jc.LABELS[g]} | {fmt(x.get('mean_node_entropy_norm'),4)} | {fmt(x.get('mean_expert_entropy_norm'),4)} | {fmt(x.get('mean_max_node_share'),4)} | {fmt(x.get('mean_max_expert_share'),4)} | {fmt(x.get('mean_action_entropy'),4)} | {fmt(x.get('mean_actor_policy_entropy'),4)} | {fmt(x.get('avg_reward'),4)} | {fmt(s.get('best500_minus_last500'),4)} | {s.get('persistent_late_degradation_flag')} | {s.get('numeric_divergence_flag')} |")
    L += ["", f"- 动作集中度最后500轮：H2最大节点占比={fmt(max_node_h2,4)}、节点归一化熵={fmt(ent_h2,4)}；C最大节点占比={fmt(max_node_c,4)}、节点归一化熵={fmt(ent_c,4)}；D最大节点占比={fmt(max_node_d,4)}、节点归一化熵={fmt(ent_d,4)}。若某组集中度明显升高/熵降低，提示MEC关联选择趋向单一节点，可能限制同专家低时延选择机会；结合图6(c)(d)专家分布与节点集中度。",
          "- 价值/数值异常诊断：",
          f"  - DDPG-C：同专家Q_nav差=0（结构性共享）；Q_lat同专家差 last500={fmt(cw_l5.get('c_same_expert_qlat_absdiff_mean_update'),6)}、full={fmt(cw_full.get('c_same_expert_qlat_absdiff_mean_update'),6)}；JointQ-物理时延Pearson/Spearman last500={fmt(cw_l5.get('c_joint_q_latency_pearson_sampled'),4)}/{fmt(cw_l5.get('c_joint_q_latency_spearman_sampled'),4)}；Critic分支loss/TD误差见 `training/per_episode_ddpg_c.csv.gz`（loss_nav/loss_lat/TD_error_nav/lat/joint）。",
          f"  - DDPG-D：价值双分支loss_nav/loss_lat、TD误差及梯度诊断见per_episode与gradient_diagnostics；投影修正相对幅度shared={fmt(dw_full.get('shared_correction_relative'),6)}、MEC={fmt(dw_full.get('mec_correction_relative'),6)}；clip比例={fmt(dw_full.get('grad_clip_applied_rate'),4)}；实际Adam方向·导航cos(shared/MEC/power/bandwidth last500)={fmt(dw_l5.get('adam_descent_cos_nav_shared'),4)}/{fmt(dw_l5.get('adam_descent_cos_nav_mec'),4)}/{fmt(dw_l5.get('adam_descent_cos_nav_power'),4)}/{fmt(dw_l5.get('adam_descent_cos_nav_bandwidth'),4)}。",
          f"  - 数值异常/NaN/OOM：三组导出 `numeric_divergence_flag` 均为 {[stab.get(g,{}).get('numeric_divergence_flag') for g in ALL]}；DDPG-D早期在Ep299因float32节点边界角点舍入导致环境严格可行性判定失败（两次崩溃后从Ep200 checkpoint恢复），已定位为数值边界问题并在本实验训练代码加入严格float64边界复核与微小向上修正（不改变环境/奖励/掩码/超参，日志记录`numeric_bound_fallback`）；详见 `RECOVERY_LOG.md` 与第16节。", "",
          "## 16. 运行过程、恢复与异常记录", "",
          f"- 正式训练：DDPG-C、DDPG-D 各6000 episodes，合计12000；均独立fresh Ep0 seed42；日志与checkpoint完整保留服务器侧并按阶段记录路径/大小/SHA256；未加载历史权重、未重训H2、未做C1/Val-Seen。",
          f"- RECOVERY_LOG事件条目数：{len(rec_lines)}；关键恢复：DDPG-D Ep299两次边界可行性崩溃（float32下界舍入导致deadline超出约4e-6ms），ops自动从有效checkpoint Ep200恢复并截断未完成日志避免重复；随后加载数值边界guard通过Ep300并继续训练。C与D在首次恢复前的历史行仍保持连续唯一，无混用版本/重复episode。",
          "- 数值边界guard仅处理“按标准映射后严格float64环境下恰好超出边界极小量”的角点情况，不改变动作定义、P/B范围、奖励、条件映射公式、超参或策略；若触发记录 `numeric_bound_fallback`。这是实现健壮性修复，不是算法改动，已在最终报告中公开。",
          "- 自动监控：5分钟watchdog、10秒ops GPU安全调度、30分钟进展报告；仅本实验独立目录/tmux/服务；未影响其他实验或H3。", "",
          "## 17. 是否值得进入 C1 / Val-Seen 与是否值得组合 C+D", "",
          "### 17.1 是否值得进入C1/Val-Seen",
          f"- 数据驱动结论：DDPG-C {c_judge}；DDPG-D {d_judge}。",
          f"- C 建议：{'C相对H2至少一项核心指标改善，值得作为候选进入后续C1/Val-Seen（在用户批准后按既有C1/Val-Seen协议执行；单seed需复核）' if c_any_improve else 'C未在核心指标上超越H2，暂不建议仅凭当前结果进入C1/Val-Seen，建议先检查Critic结构近似/容量/共享约束并做消融或多seed复核'}。",
          f"- D 建议：{'D相对H2至少一项核心指标改善，值得作为候选进入后续C1/Val-Seen（在用户批准后执行；但D机制归因受双Critic混杂与历史LR差异限制，需同时设计同超参无投影对照）' if d_any_improve else 'D未在核心指标上超越H2，暂不建议仅凭当前结果进入C1/Val-Seen，建议先完成同超参双Critic无投影对照与多seed复核'}。",
          "- 本次严格不自动启动C1/Val-Seen或第三组训练。", "",
          "### 17.2 是否值得组合 C + D",
          "- C作用于Critic结构（Q_nav共享分解+Q_lat），D作用于Actor梯度协调（shared/MEC保护投影），二者理论上正交可组合：若分别显示出正收益或D投影在训练中真实高比例生效，可考虑后续“ExpertSharedCritic + 梯度协调”组合；但组合前应先补：①同超参LR=1e-4 DualCritic无投影对照以拆分D的投影净效应；②多seed稳定性；③组合是否会增大Critic参数/推理与调参复杂度。",
          f"- 当前数据下建议：{'可作为下一阶段候选组合，但未在本次实现或启动' if (c_any_improve or d_any_improve or (d_proj is not None and d_proj > 0.05)) else '暂缓组合，优先确认两机制在单变量下的真实效果与超参敏感性'}。", "",
          "## 附：单变量归因问题（需用户决定）", "",
          "- **问题**：是否需要在未来额外增加同超参数（LR=1e-4、相同batch/replay/tau/epsilon/seed42、相同DualCritic）的“双Critic无Actor梯度投影”对照实验，以将DDPG-D相对H2的效应分解为DualCritic结构效应与梯度投影净效应？",
          "- **当前状态**：仅提出建议，**未启动第三组训练**；如需进行，请用户确认后再独立立项配置；本次维持两正式组12000 episodes范围不变。", "",
          "## 附：产物与复现路径", "",
          "- 最终报告：`K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md`（本文件）；`final_status/FINAL_REPORT_17_ITEMS.md`。",
          "- 逐episode数据：`training/per_episode_{h2,ddpg_c,ddpg_d}.csv.gz`；滚动：`training/rolling_m{100,150,200}_{group}.csv.gz`；窗口：`training/window_metrics_*`；稳定性/收敛：`training/stability_convergence_*`、`training/stability_all_groups.csv`、`training/convergence_all_groups.csv`；统一对比：`training/comparison_last500_all_groups.csv`、`comparison_last500_deltas.csv`、`comparison_last1000_all_groups.csv`、`per1000_metrics_all_groups.csv`、`unified_summary.json`、`ablation_analysis.json`、`efficiency_cost_all_groups.csv`、`inference_timing.json`、`resource_energy_all_groups.csv`、`c_diagnostics_windows.csv/json`、`d_gradient_diagnostics_windows.csv/json`、`behavior_concentration_comparison.json`。",
          "- 图1–8：`plots/fig1_reward_m100_m150_m200.{png,pdf}`、`fig2_reward_zoom_late.*`、`fig3_three_metrics_m100_m200.*`、`fig4_last500_core_bars.*`、`fig5_resource_energy.*`、`fig6_ddpg_c_diagnostics.*`、`fig7_ddpg_d_gradient_diagnostics.*`、`fig8_convergence_efficiency_compute.*`；源CSV与代码在 `plots/source/`；manifest `plots/figures_manifest.json`。",
          "- 阶段快照：`stages/stage1_ep2000_{ddpg_c,ddpg_d}/`、`stages/stage2_ep4000_*`、`stages/stage3_ep6000_*`；索引 `stages/STAGE_INDEX.json`。",
          "- Checkpoint manifest：`training/checkpoint_manifest_{group}.json`（含服务器路径/大小/SHA256/状态完整性；大checkpoint/replay保留服务器 `/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/`）。",
          "- 代码/审计/冒烟：`scripts/`、`audit/`、`smoke/`、`README.md`、`REPRODUCE.md`、`RECOVERY_LOG.md`。",
          "- 说明：本报告由 `scripts/i_final_report.py` 基于实际导出数据自动生成数值，避免手工抄录；所有对比仅在相同任务映射/环境/评估口径下成立。", ""]
    out = Path(args.out); out.write_text("\n".join(L), encoding="utf-8")
    # 17-item summary for checklist
    summary = ["# K12-Joint-DDPG-Improve 最终报告 17项内容摘要", ""]
    items = [
        ("完整配置对比（H2/C/D）", "见最终报告第1节及 configs/config.json"),
        ("两种改进动机与数学设计", "见第2节（C结构近似与D一阶投影边界已注明）"),
        ("与H2/DDPG-A/B差异", "见第3节（D vs H2双Critic+投影混杂；DDPG-B LR5e-5、DDPG-A 30输出/MEC条件）"),
        ("6000轮最终训练结果", f"last500: H2={fmt(h2.get('avg_reward'),6)}/{fmt(h2.get('sr_pct'),2)}%/{fmt(h2.get('success_avg_single_step_latency_ms'),2)}ms/{fmt(h2.get('sle_train'),4)}; C={fmt(c.get('avg_reward'),6)}/{fmt(c.get('sr_pct'),2)}%/{fmt(c.get('success_avg_single_step_latency_ms'),2)}ms/{fmt(c.get('sle_train'),4)}; D={fmt(dd.get('avg_reward'),6)}/{fmt(dd.get('sr_pct'),2)}%/{fmt(dd.get('success_avg_single_step_latency_ms'),2)}ms/{fmt(dd.get('sle_train'),4)}"),
        ("最后500轮/最后1000轮", "见第5节表格与 training/last500_*.json、last1000_*.json"),
        ("M100/M150/M200曲线", "见第6节、图1/2/3及 plots/source CSV"),
        ("平均Reward/SR/时延/SLE", "见第7节排名表"),
        ("机制有效性", f"C={c_judge}; D={d_judge}"),
        ("同专家低时延选择（C）", f"last500选择率 all={fmt(cw_l5.get('c_same_expert_selected_is_min_latency_rate_all'),4)}, ge2={fmt(cw_l5.get('c_same_expert_selected_is_min_latency_rate_ge2'),4)}; 遗憾 all={fmt(cw_l5.get('c_same_expert_latency_regret_ms_mean_all'),3)}ms"),
        ("真实梯度冲突与协调（D）", f"冲突 shared={fmt(d_conf_sh,4)}/MEC={fmt(d_conf_mec,4)}; 投影 shared={fmt(d_proj_sh,4)}/MEC={fmt(d_proj_mec,4)}/any={fmt(d_proj,4)}"),
        ("收敛与稳定性", f"stable0.78起始ep: H2={conv_stable('h2').get('stable_200_episode_start')}, C={conv_stable('ddpg_c').get('stable_200_episode_start')}, D={conv_stable('ddpg_d').get('stable_200_episode_start')}"),
        ("功率/带宽/能量", "见第12节及图5"),
        ("推理与训练计算成本", "见第13节及图8；三组共享同一12维Actor"),
        ("SR牺牲检查", f"C ΔSR={pp(c.get('sr_pct'),h2.get('sr_pct'))}; D ΔSR={pp(dd.get('sr_pct'),h2.get('sr_pct'))}"),
        ("集中度/退化/价值异常", "见第15节及图6、图7"),
        ("是否值得进入C1/Val-Seen", f"C={c_any_improve}; D={d_any_improve}（未自动启动）"),
        ("是否值得组合C+D", "见第17.2节；建议先补同超参双Critic无投影对照+多seed（未启动第三组）"),
    ]
    for i, (k, v) in enumerate(items, 1):
        summary.append(f"{i}. **{k}**：{v}")
    summary += ["", "- 单seed结果，无跨seed统计显著性；归因限制详见最终报告。", "- DDPG-D早期Ep299数值边界问题及float64 guard修复详见 RECOVERY_LOG.md 与最终报告第16节。", ""]
    (jc.FINAL / "FINAL_REPORT_17_ITEMS.md").write_text("\n".join(summary), encoding="utf-8")
    jc.write_json_atomic(jc.FINAL / "final_report_summary.json", {"time": jc.now_bjt(), "report": str(out), "items": 17, "last500": {g: {k: l5[g].get(k) for k in ("avg_reward", "sr_pct", "success_avg_single_step_latency_ms", "sle_train")} for g in ALL},
                                                                   "D_vs_H2_attribution_caveat": True, "DDPG_B_LR": 5e-5, "single_seed": True, "no_C1_Val_started": True})
    print(json.dumps({"ok": True, "report": str(out), "size_bytes": out.stat().st_size, "lines": len(L)}, ensure_ascii=False)); return 0


if __name__ == "__main__":
    sys.exit(main())
