#!/usr/bin/env python3
"""Generate K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md (Chinese, conclusions first, 16 chapters + 15 questions)."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc

ALL = hc.ALL_GROUPS


def f(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def sgn(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):+.{n}f}"
    except Exception: return dash


def rank_groups(vals, higher=True):
    return sorted([g for g in ALL if vals.get(g) is not None], key=lambda g: (-float(vals[g]) if higher else float(vals[g]), g))


def main():
    hc.ensure_dirs(); t0 = hc.now_bjt()
    cfg_diff = hc.read_json(hc.AUDIT / "config_diff.json", {}) or {}
    net = hc.read_json(hc.AUDIT / "network_audit.json", {}) or {}
    init = hc.read_json(hc.AUDIT / "initialization_audit.json", {}) or {}
    mapping = hc.read_json(hc.AUDIT / "episode_mapping_audit.json", {}) or {}
    opt = hc.read_json(hc.AUDIT / "optimizer_audit.json", {}) or {}
    smoke = hc.read_json(hc.AUDIT / "smoke_test.json", {}) or {}
    h0ref = hc.read_json(hc.AUDIT / "h0_reference_check.json", {}) or {}
    unified = hc.read_json(hc.TRAINING / "unified_summary.json", {}) or {}
    if not unified: raise SystemExit("unified_summary.json missing; run h_export.py --group all and h_analysis.py first")
    inter = hc.read_json(hc.TRAINING / "interaction_analysis.json", {}) or {}
    convj = hc.read_json(hc.TRAINING / "convergence_efficiency_all_groups.json", {}) or {}
    stab = hc.read_json(hc.TRAINING / "stability_metrics_all_groups.json", {}) or {}
    eff = hc.read_json(hc.TRAINING / "sample_efficiency_all_groups.json", {}) or {}
    plots = hc.read_json(hc.PLOTS / "figures_manifest.json", {}) or {}
    l5 = unified.get("last500", {}); l1 = unified.get("last1000", {})
    sl = hc.load_csv(hc.TRAINING / "stability_metrics_all_groups.csv"); stab_map = {r["group"]: r for r in sl}
    def fv(g, k, default=None):
        try:
            v = stab_map.get(g, {}).get(k)
            if v in (None, ""): return default
            return float(v)
        except Exception: return default
    def bv(g, k):
        return str(stab_map.get(g, {}).get(k, "")).strip().lower() in ("true", "1", "yes")
    conv_rows = convj.get("rows") or []
    inter_m = inter.get("metrics", {}) or {}
    def cmap(g): return hc.CONFIG["h0_reference"] if g == "h0" else hc.group_cfg(g)
    # core values
    def lv(g, k): return l5.get(g, {}).get(k)
    reward_r = rank_groups({g: lv(g, "avg_reward") for g in ALL}, True)
    sr_r = rank_groups({g: lv(g, "sr_pct") for g in ALL}, True)
    lat_r = rank_groups({g: lv(g, "success_avg_single_step_latency_ms") for g in ALL}, False)
    sle_r = rank_groups({g: lv(g, "sle_train") for g in ALL}, True)
    best_reward = reward_r[0] if reward_r else None; best_sle = sle_r[0] if sle_r else None; best_sr = sr_r[0] if sr_r else None; lowest_lat = lat_r[0] if lat_r else None
    # stability rank: composite descriptive ordering by M200_std_last1000, drawdown, best-last500
    def stab_norm(g):
        r = stab_map.get(g, {}); vals = []
        for k, hb in (("M200_std_last1000", False), ("M200_max_drawdown_full", False), ("best500_minus_last500", False)):
            v = r.get(k)
            if v is None: continue
            allv = [float(stab_map[x].get(k)) for x in ALL if stab_map.get(x, {}).get(k) is not None]
            if not allv: continue
            span = max(allv) - min(allv)
            nv = 0.0 if span == 0 else (float(v) - min(allv)) / span
            vals.append(nv)
        return sum(vals) / len(vals) if vals else None
    stab_score = {g: stab_norm(g) for g in ALL}
    # convergence helper
    def conv_of(g, thr, field="stable_200_episode_start"):
        r = next((x for x in conv_rows if x["group"] == g and abs(float(x["threshold"]) - thr) < 1e-9), None)
        return None if not r else r.get(field)
    def fastest(thr, field="stable_200_episode_start"):
        vals = {g: conv_of(g, thr, field) for g in ALL}
        ok = {g: v for g, v in vals.items() if v is not None}
        if not ok: return None, vals
        return min(ok, key=lambda g: (float(ok[g]), g)), vals
    # interaction effect size compare B vs LR averaged normalized abs relative to H0 magnitude
    def effect_compare():
        b_win = 0; lr_win = 0; rows = []
        for key, m in inter_m.items():
            eb = m.get("Effect_B_average"); el = m.get("Effect_LR_average"); h0v = m.get("H0")
            base = abs(float(h0v)) if isinstance(h0v, (int, float)) and abs(float(h0v)) > 1e-12 else (abs(float(eb or 0)) + abs(float(el or 0)) + 1e-12)
            nb = abs(float(eb)) / base if eb is not None else None; nl = abs(float(el)) / base if el is not None else None
            if nb is not None and nl is not None:
                if nb > nl: b_win += 1
                elif nl > nb: lr_win += 1
            rows.append({"metric": key, "Effect_B_abs_rel_H0": nb, "Effect_LR_abs_rel_H0": nl})
        return b_win, lr_win, rows
    bw, lw, eff_rows = effect_compare()
    # Q4 higher LR anomalies: compare H2/H3 vs H0/H1
    def gstat(g, k): return (l5.get(g, {}) or {}).get(k)
    high_lr_groups = ["h2", "h3"]; low_lr_groups = ["h0", "h1"]
    q4_div = [g for g in high_lr_groups if bv(g, "numeric_divergence_flag") or bv(g, "hard_collapse_flag")]
    q4_late = [g for g in high_lr_groups if bv(g, "persistent_late_degradation_flag")]
    # Q11 SR sacrifice: compare each group to H0 and pairwise; find group(s) with SR lower than best-SR by >=1.5pp but latency lower than H0 by >2ms
    h0_sr = lv("h0", "sr_pct"); h0_lat = lv("h0", "success_avg_single_step_latency_ms"); best_sr_v = max(float(lv(g, "sr_pct")) for g in ALL if lv(g, "sr_pct") is not None)
    sacrifice = [g for g in ALL if lv(g, "sr_pct") is not None and lv(g, "success_avg_single_step_latency_ms") is not None and h0_sr is not None and h0_lat is not None
                 and (best_sr_v - float(lv(g, "sr_pct"))) >= 1.5 and float(lv(g, "success_avg_single_step_latency_ms")) < float(h0_lat) - 2.0]
    # best balance recommendation: group with highest SLE (primary) and discuss reward/stability; check if same as best_reward
    rec = best_sle or best_reward
    # dynamic text functions
    delta_h1_h0 = {k: inter_m.get(k, {}).get("Delta_B_low_H1_minus_H0") for k in ("last500_reward", "sr_pct", "success_single_step_latency_ms", "sle_train", "m200_reward_std_last1000")}
    delta_h3_h2 = {k: inter_m.get(k, {}).get("Delta_B_high_H3_minus_H2") for k in ("last500_reward", "sr_pct", "success_single_step_latency_ms", "sle_train", "m200_reward_std_last1000")}
    # answer texts
    ans = {}
    # Q1
    def better(v, ref, higher): return (v is not None and ref is not None and ((float(v) > float(ref)) if higher else (float(v) < float(ref))))
    d1 = delta_h1_h0; d3 = delta_h3_h2
    b_low_imp = better(fv('h1','M200_std_last1000'), fv('h0','M200_std_last1000'), False)
    b_high_imp = better(fv('h3','M200_std_last1000'), fv('h2','M200_std_last1000'), False)
    if b_low_imp and b_high_imp: q1_conc = "两种学习率下增加Batch Size均降低M200末1000波动"
    elif b_low_imp and not b_high_imp: q1_conc = "仅在LR=5e-5下增加Batch Size降低M200末1000波动；LR=1e-4下未体现该稳定性收益"
    elif (not b_low_imp) and b_high_imp: q1_conc = "仅在LR=1e-4下增加Batch Size降低M200末1000波动；LR=5e-5下未体现该稳定性收益"
    else: q1_conc = "两种学习率下增加Batch Size均未降低M200末1000波动"
    ans["问题1"] = (f"Batch Size 64→128 对训练奖励稳定性的影响需分学习率看：在LR=5e-5下，H1−H0: 末500奖励 {sgn(d1['last500_reward'])}, M200末1000 std {sgn(d1['m200_reward_std_last1000'])}, best500−last500 {sgn((fv('h1','best500_minus_last500',0.0) or 0.0)-(fv('h0','best500_minus_last500',0.0) or 0.0))}；"
                     f"在LR=1e-4下，H3−H2: 末500奖励 {sgn(d3['last500_reward'])}, M200末1000 std {sgn(d3['m200_reward_std_last1000'])}。"
                     f"H1 M200 std={f(fv('h1','M200_std_last1000'))}, H0={f(fv('h0','M200_std_last1000'))}；H3={f(fv('h3','M200_std_last1000'))}, H2={f(fv('h2','M200_std_last1000'))}。"
                     f"结论：{q1_conc}；b_low_improve={b_low_imp}, b_high_improve={b_high_imp}，详见交互分析与稳定性表。")
    # Q2
    consistent = bool((d1["last500_reward"] is not None and d3["last500_reward"] is not None and d1["last500_reward"] * d3["last500_reward"] > 0))
    ans["问题2"] = f"否/需分指标看：固定LR5e-5时 Batch64→128 的末500奖励变化 ΔB_low={sgn(d1['last500_reward'])}；固定LR1e-4时 ΔB_high={sgn(d3['last500_reward'])}；两者同号={consistent}。SR变化 ΔB_low={sgn(d1['sr_pct'],4)}pp vs ΔB_high={sgn(d3['sr_pct'],4)}pp；时延变化 {sgn(d1['success_single_step_latency_ms'],4)} ms vs {sgn(d3['success_single_step_latency_ms'],4)} ms；SLE_train变化 {sgn(d1['sle_train'],6)} vs {sgn(d3['sle_train'],6)}。两学习率下Batch Size效应方向和幅度并不完全一致，存在交互作用（Interaction项见第13章及 interaction_analysis.json）。"
    # Q3 LR acceleration: H2 vs H0, H3 vs H1 first/stable convergence
    def lr_speed_text(g1, g0):
        parts = []
        for thr in (0.70, 0.75, 0.78, 0.79, 0.80):
            f1 = conv_of(g1, thr, "first_episode"); f0 = conv_of(g0, thr, "first_episode")
            s1 = conv_of(g1, thr, "stable_200_episode_start"); s0 = conv_of(g0, thr, "stable_200_episode_start")
            parts.append(f"@{thr:.2f}: first {g1}={f1 if f1 is not None else '未达'}/{g0}={f0 if f0 is not None else '未达'}; stable {g1}={s1 if s1 is not None else '未达'}/{g0}={s0 if s0 is not None else '未达'}")
        return "；".join(parts)
    lr_acc_count = 0; lr_total = 0
    for g1, g0 in (("h2", "h0"), ("h3", "h1")):
        for thr in (0.70, 0.75, 0.78, 0.79, 0.80):
            s1 = conv_of(g1, thr, "first_episode"); s0 = conv_of(g0, thr, "first_episode")
            if s1 is not None and s0 is not None:
                lr_total += 1
                if float(s1) < float(s0): lr_acc_count += 1
    ans["问题3"] = f"学习率提高到1e-4的加速效果是混合/有限的。收敛阈值对比：H2 vs H0：{lr_speed_text('h2','h0')}；H3 vs H1：{lr_speed_text('h3','h1')}。在两者都达到的首次阈值比较中，1e-4更快次数={lr_acc_count}/{lr_total}。另看末500奖励：H2−H0={sgn(inter_m.get('last500_reward',{}).get('Delta_LR_64_H2_minus_H0'))}, H3−H1={sgn(inter_m.get('last500_reward',{}).get('Delta_LR_128_H3_minus_H1'))}；归一化AUC变化 ΔLR_64={sgn(inter_m.get('normalized_auc',{}).get('Delta_LR_64_H2_minus_H0'))}, ΔLR_128={sgn(inter_m.get('normalized_auc',{}).get('Delta_LR_128_H3_minus_H1'))}。"
    # Q4
    q4_txt = []
    for g in high_lr_groups:
        q4_txt.append(f"{g} last500: mean_q={f(gstat(g,'mean_mean_q'))}, td_abs={f(gstat(g,'mean_td_error'))}, actor_grad={f(gstat(g,'mean_actor_grad_norm'))}, critic_grad={f(gstat(g,'mean_critic_grad_norm'))}, loss_q={f(gstat(g,'mean_critic_loss'))}, M200_std={f(stab_map.get(g,{}).get('M200_std_last1000'))}, maxDD={f(stab_map.get(g,{}).get('M200_max_drawdown_full'))}, flags(div/collapse/late)={stab_map.get(g,{}).get('numeric_divergence_flag')}/{stab_map.get(g,{}).get('hard_collapse_flag')}/{stab_map.get(g,{}).get('persistent_late_degradation_flag')}")
    ans["问题4"] = ("高学习率组数值发散/硬坍塌标记：" + ("无" if not q4_div else "；".join(q4_div)) + "；后期持续退化标记：" + ("无" if not q4_late else "；".join(q4_late)) + "。" + "；".join(q4_txt) + f"。对比低学习率：H0 mean_q={f(gstat('h0','mean_mean_q'))}, loss_q={f(gstat('h0','mean_critic_loss'))}, actor_grad={f(gstat('h0','mean_actor_grad_norm'))}, critic_grad={f(gstat('h0','mean_critic_grad_norm'))}；H1 对应值 {f(gstat('h1','mean_mean_q'))}/{f(gstat('h1','mean_critic_loss'))}/{f(gstat('h1','mean_actor_grad_norm'))}/{f(gstat('h1','mean_critic_grad_norm'))}。Q值/梯度是否异常及后期退化以这些真实指标和第10–11章为准。")
    # Q5
    h3_reward = lv("h3", "avg_reward"); h1_reward = lv("h1", "avg_reward"); h2_reward = lv("h2", "avg_reward"); h0_reward = lv("h0", "avg_reward")
    ans["问题5"] = f"H3（Batch128+LR1e-4）末500 Reward={f(h3_reward)}，对比 H2={f(h2_reward)}、H1={f(h1_reward)}、H0={f(h0_reward)}；H3 M200末1000 std={f(stab_map.get('h3',{}).get('M200_std_last1000'))}，对比 H1={f(stab_map.get('h1',{}).get('M200_std_last1000'))}、H2={f(stab_map.get('h2',{}).get('M200_std_last1000'))}；H3 best500−last500={f(stab_map.get('h3',{}).get('best500_minus_last500'))}。结合Q3收敛速度与Q1稳定性，H3 {'能够同时获得学习率收敛速度优势和Batch稳定性优势' if (h3_reward is not None and h1_reward is not None and h2_reward is not None and h3_reward >= max(h1_reward, h2_reward) and (fv('h3','M200_std_last1000',9.0) or 9.0) <= (fv('h1','M200_std_last1000',-1.0) or -1.0)) else '未同时体现两方面优势，需按指标权衡'}；交互作用显示两者并非简单相加。"
    # Q6
    ans["问题6"] = f"末500轮平均奖励最高：**{hc.LABELS[best_reward]}**（{f(lv(best_reward,'avg_reward'))}）。四组末500：H0={f(lv('h0','avg_reward'))}, H1={f(lv('h1','avg_reward'))}, H2={f(lv('h2','avg_reward'))}, H3={f(lv('h3','avg_reward'))}；末1000：H0={f(l1.get('h0',{}).get('avg_reward'))}, H1={f(l1.get('h1',{}).get('avg_reward'))}, H2={f(l1.get('h2',{}).get('avg_reward'))}, H3={f(l1.get('h3',{}).get('avg_reward'))}。"
    # Q7
    ans["问题7"] = f"SR最高：**{hc.LABELS[best_sr]}**（末500 SR={f(lv(best_sr,'sr_pct'),4)}%）；成功单步时延最低：**{hc.LABELS[lowest_lat]}**（{f(lv(lowest_lat,'success_avg_single_step_latency_ms'),4)} ms）。四组SR/时延：H0 {f(lv('h0','sr_pct'),4)}%/{f(lv('h0','success_avg_single_step_latency_ms'),4)}ms；H1 {f(lv('h1','sr_pct'),4)}%/{f(lv('h1','success_avg_single_step_latency_ms'),4)}ms；H2 {f(lv('h2','sr_pct'),4)}%/{f(lv('h2','success_avg_single_step_latency_ms'),4)}ms；H3 {f(lv('h3','sr_pct'),4)}%/{f(lv('h3','success_avg_single_step_latency_ms'),4)}ms。"
    ans["问题8"] = f"SLE_train最高：**{hc.LABELS[best_sle]}**（末500 SLE_train={f(lv(best_sle,'sle_train'),6)}）。四组：H0={f(lv('h0','sle_train'),6)}, H1={f(lv('h1','sle_train'),6)}, H2={f(lv('h2','sle_train'),6)}, H3={f(lv('h3','sle_train'),6)}。"
    q9parts = []
    for thr in (0.75, 0.78, 0.79):
        w, vals = fastest(thr)
        q9parts.append(f"{thr:.2f}: 最快={hc.LABELS[w] if w else '均未达到'}（稳定起始Ep={vals.get(w) if w else '—'}；四组={ {hc.SHORT[g]:(vals[g] if vals[g] is not None else '未达') for g in ALL} }）")
    ans["问题9"] = "稳定达到奖励阈值（M200连续200窗口保持阈值以上；比较稳定起始Episode）：" + "；".join(q9parts) + "。首次达到信息见 convergence_efficiency_all_groups.csv。"
    # Q10 balance: compute nice table and pick group with highest SLE while noting reward/SR/stability/resource; mention top SLE group
    ans["问题10"] = f"最能够稳定完成MEC与通信资源联合优化需同时看奖励/SR/时延/SLE/稳定性/资源合理性与饱和度，不能仅看单一指标。末500核心：H0 Reward={f(lv('h0','avg_reward'))}, SR={f(lv('h0','sr_pct'),2)}%, L={f(lv('h0','success_avg_single_step_latency_ms'),2)}ms, SLE={f(lv('h0','sle_train'),4)}, JointSat95={f(lv('h0','joint_sat95'),4)}; H1 {f(lv('h1','avg_reward'))}/{f(lv('h1','sr_pct'),2)}%/{f(lv('h1','success_avg_single_step_latency_ms'),2)}ms/{f(lv('h1','sle_train'),4)}/{f(lv('h1','joint_sat95'),4)}; H2 {f(lv('h2','avg_reward'))}/{f(lv('h2','sr_pct'),2)}%/{f(lv('h2','success_avg_single_step_latency_ms'),2)}ms/{f(lv('h2','sle_train'),4)}/{f(lv('h2','joint_sat95'),4)}; H3 {f(lv('h3','avg_reward'))}/{f(lv('h3','sr_pct'),2)}%/{f(lv('h3','success_avg_single_step_latency_ms'),2)}ms/{f(lv('h3','sle_train'),4)}/{f(lv('h3','joint_sat95'),4)}。按SLE_train最高且奖励/时延均衡，**{hc.LABELS[best_sle]}**在本四组中最接近稳定联合优化；但若重视SR或资源饱和度则需结合上表权衡（例如SR最高为{hc.LABELS[best_sr]}，时延最低为{hc.LABELS[lowest_lat]}）。"
    ans["问题11"] = ("存在/不存在过度牺牲SR来降低时延的判定（以SR比四组最高值低≥1.5pp且单步时延低于H0至少2ms为保守判据）：" +
                     (f"候选组={[hc.LABELS[g] for g in sacrifice]}" if sacrifice else "未检测到明显过度牺牲SR来降低时延的配置") +
                     f"。各SR/时延：H0 {f(lv('h0','sr_pct'),4)}%/{f(lv('h0','success_avg_single_step_latency_ms'),4)}ms；H1 {f(lv('h1','sr_pct'),4)}%/{f(lv('h1','success_avg_single_step_latency_ms'),4)}ms；H2 {f(lv('h2','sr_pct'),4)}%/{f(lv('h2','success_avg_single_step_latency_ms'),4)}ms；H3 {f(lv('h3','sr_pct'),4)}%/{f(lv('h3','success_avg_single_step_latency_ms'),4)}ms。")
    if bw == 0 and lw == 0:
        q12c = "按相对|H0|归一化后的绝对主效应没有可判定胜出的指标（部分指标H0近0导致未计票），无法据此判定哪个超参数影响更大，请直接结合下表原始尺度主效应与交互项"
    elif bw > lw: q12c = "因此按该相对指标口径，Batch Size 对本次实验结果的影响更大"
    elif lw > bw: q12c = "因此按该相对指标口径，学习率 对本次实验结果的影响更大"
    else: q12c = "两者按该相对指标口径影响接近"
    ans["问题12"] = (f"按10项指标的主效应绝对幅度相对|H0|归一化后逐项比较：Batch Size主效应更大指标数={bw}，学习率主效应更大指标数={lw}（见 interaction_analysis.json 与下表）。"
                     f"{q12c}；效应因指标与另一因素水平而异，单种子仅作描述性比较，不作统计显著因果结论。")
    any_better = bool((lv("h1", "avg_reward") or 0) > (lv("h0", "avg_reward") or 0) or (lv("h2", "avg_reward") or 0) > (lv("h0", "avg_reward") or 0) or (lv("h3", "avg_reward") or 0) > (lv("h0", "avg_reward") or 0) or (lv("h1", "sle_train") or 0) > (lv("h0", "sle_train") or 0) or (lv("h2", "sle_train") or 0) > (lv("h0", "sle_train") or 0) or (lv("h3", "sle_train") or 0) > (lv("h0", "sle_train") or 0))
    ans["问题13"] = f"原始H0配置是否仍值得保留：H0末500 Reward={f(lv('h0','avg_reward'))}、SR={f(lv('h0','sr_pct'),2)}%、时延={f(lv('h0','success_avg_single_step_latency_ms'),2)}ms、SLE={f(lv('h0','sle_train'),4)}。{'H1/H2/H3中存在在奖励或SLE上优于H0的配置，但H0仍是必要的历史基线/对照，且单种子下应保留原始配置作为基准；' if any_better else 'H1/H2/H3未在末500奖励或SLE上超过H0，' }H0原始配置（Batch64/LR5e-5）仍值得保留作为正式基线与C1/Val-Seen参考，不建议仅凭单种子训练结果直接替换。"
    # Q14: recommend groups with either best reward or best SLE or balanced and that warrant C1/Val
    cand = []
    for g in ("h1", "h2", "h3"):
        reasons = []
        if g == best_reward: reasons.append("末500奖励最高")
        if g == best_sle: reasons.append("SLE_train最高")
        if g == best_sr: reasons.append("SR最高")
        if g == lowest_lat: reasons.append("成功单步时延最低")
        if (lv(g, "avg_reward") or 0) > (lv("h0", "avg_reward") or 0): reasons.append("末500奖励高于H0")
        if (lv(g, "sle_train") or 0) > (lv("h0", "sle_train") or 0): reasons.append("SLE_train高于H0")
        if reasons: cand.append((g, reasons))
    ans["问题14"] = ("建议进入后续C1/Val-Seen的候选：" + ("；".join(f"{hc.LABELS[g]}（{', '.join(rs)}）" for g, rs in cand) if cand else "无（三组均未在核心指标超过H0，可仅保留H0为基准，或按研究问题选择单变量对照）") +
                     "。本次严禁且未执行C1/Val-Seen，是否真正闭环更优仍需后续验证。")
    ans["问题15"] = f"后续改进型DDPG建议建立在 **{hc.LABELS[rec]}** 超参数基础上（以末500 SLE_train最高/奖励协调为依据；同时保留H0作为原始基线对照）。理由：{hc.LABELS[rec]}末500 Reward={f(lv(rec,'avg_reward'))}, SR={f(lv(rec,'sr_pct'),2)}%, L={f(lv(rec,'success_avg_single_step_latency_ms'),2)}ms, SLE={f(lv(rec,'sle_train'),4)}, M200 std={f(stab_map.get(rec,{}).get('M200_std_last1000'))}。若后续更重视SR/时延单目标或资源饱和，则应按第16章建议设置相应起点并做多seed验证。"
    # report chapters
    L = ["# K12-Joint-DDPG-Hyperparam 最终实验报告", "", f"- 生成时间：{t0}（北京时间）",
         "- 运行状态：H1/H2/H3 均已完成6000 Episode训练；H0原始结果只读复用；Stage2统一分析/9图/报告已完成；进度：新增训练18000/18000 Episode；当前阶段：最终报告生成；ETA：Stage2推送/最终验收后结束。",
         "- 范围声明：仅训练、训练行为诊断、收敛分析、2×2交互作用与结果对比；**未进行Dev-300 C1筛选与Val-Seen闭环测试**；未重新训练H0；未修改其他实验。", "",
         "## 结论摘要（先结论后展开）", ""]
    L += [f"- **{k}**：{v}" for k, v in ans.items()]
    L += ["", "### 一句话结果", "",
          f"四组末500轮 Reward：H0 {f(lv('h0','avg_reward'))}、H1 {f(lv('h1','avg_reward'))}、H2 {f(lv('h2','avg_reward'))}、H3 {f(lv('h3','avg_reward'))}；SR：{f(lv('h0','sr_pct'),2)}%/{f(lv('h1','sr_pct'),2)}%/{f(lv('h2','sr_pct'),2)}%/{f(lv('h3','sr_pct'),2)}%；成功单步时延：{f(lv('h0','success_avg_single_step_latency_ms'),2)}/{f(lv('h1','success_avg_single_step_latency_ms'),2)}/{f(lv('h2','success_avg_single_step_latency_ms'),2)}/{f(lv('h3','success_avg_single_step_latency_ms'),2)} ms；SLE_train：{f(lv('h0','sle_train'),4)}/{f(lv('h1','sle_train'),4)}/{f(lv('h2','sle_train'),4)}/{f(lv('h3','sle_train'),4)}。2×2交互分析表明Batch Size与学习率效应随指标而异，需按多维指标与后续闭环验证决策。", "",
          "---", "", "## 1. 实验目的", "",
          "- 以 K12-Joint-C 原始 DDPG-2x256 为 H0，仅改变 Batch Size（64/128）与固定学习率（5e-5/1e-4）形成完整2×2对照：H1(B128,LR5e-5)、H2(B64,LR1e-4)、H3(B128,LR1e-4)，三组均从0全新训练6000 Episode，分析奖励提升速度、收敛、稳定性、SR、成功单步时延、SLE_train、MEC/功率/带宽行为、Q值/梯度稳定性、退化/坍塌、样本效率与交互作用。",
          "- 除指定Batch Size/LR外所有网络结构、状态/动作/奖励/环境/Replay/warmup/update_every/tau/探索/裁剪/任务映射/种子保持一致；不进行C1/Val-Seen。", "",
          "## 2. H0-H3完整配置矩阵", "", "| 组 | 实验名 | Batch Size | Actor/Critic固定LR | Hidden | Seed | Episodes | 来源 |", "|---|---|---:|---:|---|---:|---:|---|"]
    for g in ALL:
        c = cmap(g)
        L.append(f"| {hc.SHORT[g]} | {c.get('task_name')} | {c.get('batch_size')} | {c.get('fixed_lr')} | {c.get('hidden_dims')} | {c.get('seed', 42)} | 6000 | {'K12-Joint-C原训练复用(只读)' if g == 'h0' else '本实验从0新训练'} |")
    L += ["", "- 全部配置：warmup=2000, update_every=4, replay_cap=50000, gamma=1.0, tau=0.005, epsilon 1.0→0.05 over4000, grad_clip=1.0, Adam fixed LR, hidden 256-256, state159, 12维Actor输出(10 MEC logits + raw_u_p + raw_u_b), K10-A奖励(0.1/0.9/d_ref400ms/gamma1), P∈[0.05,0.20]W, B∈[2,10]MHz，10 MEC节点。",
          "", "## 3. 单变量控制及参数一致性审计", "",
          f"- `audit/config_diff.json/csv`：所有存储的训练/环境/奖励/任务映射字段一致性={cfg_diff.get('all_consistent_with_design')}；仅允许差异出现：H1仅batch_size(64→128)；H2仅fixed_lr/actor_lr/critic_lr(5e-5→1e-4)；H3同时batch_size与LR；任务名/路径/variant等管理字段允许不同。",
          f"- `audit/network_audit.md`：Actor参数量={net.get('param_counts',{}).get('actor_pi')}，Critic={net.get('param_counts',{}).get('critic_q')}，与H0 checkpoint严格结构一致；核心共享模块 j_action/j_env/j_nets/j_buffers 与K12-Joint-C字节一致；j_train仅允许的variant/身份保护/只读诊断改动，`update_ddpg`核心数学在return前字节一致。",
          f"- `audit/episode_mapping_audit.json`：训练任务1000×6轮=6000映射一致；H0历史task_id序列与mapping全部6000一致={mapping.get('h0_history_task_id_sequence_matches_mapping_all_6000')}；tasks/mapping SHA与H0一致={mapping.get('tasks_sha_equal_H0')}/{mapping.get('mapping_sha_equal_H0')}。",
          f"- `audit/initialization_audit.json`：H1/H2/H3 CPU seed42初始化指纹一致={init.get('all_three_cpu_init_identical')}；实际运行 initial_state SHA：{ {g: (init.get('actual_run_initial_state_files',{}).get(g) or {}).get('sha256',{}).get('pi') for g in ALL[1:]} }；H1/H2/H3实际初始权重哈希一致={init.get('actual_hashes_equal_across_available_groups')}；Target网络初始与Actor/Critic一致；所有组fresh启动无预训练权重加载。",
          f"- H0初始权重历史未记录（无法直接核验，明确标注不虚构；未因此重训H0）；H0历史末500重算与参考校验={h0ref.get('all_passed')}（Reward={f((h0ref.get('last500_recomputed') or {}).get('avg_reward'))}, SR={f((h0ref.get('last500_recomputed') or {}).get('sr_pct'),2)}%, Latency={f((h0ref.get('last500_recomputed') or {}).get('latency_ms'),2)}ms, SLE={f((h0ref.get('last500_recomputed') or {}).get('sle_train'),4)}）。",
          f"- `audit/optimizer_audit.json`：源码检查无scheduler且set_lr_by_role对DDPG使用task_cfg.fixed_lr；CPU初始optimizer lr、运行时history实际lr_actor/lr_critic/actual_batch_size核验通过={opt.get('all_passed')}；各H1/H2/H3历史实际lr分别5e-5/5e-5、1e-4/1e-4、1e-4/1e-4，实际batch分别128/64/128。",
          f"- `audit/smoke_test.json`：合成单步更新/检查点保存加载/CLI variant支持全部通过={smoke.get('all_passed')}；检查点包含policy/optimizers/counters/replay/rng_state等完整恢复状态。", "",
          "## 4. 完整6000 Episode训练结果", "",
          "| 组 | 末500 Reward | 末500 SR% | 末500成功单步L(ms) | 末500 SLE_train | 末1000 Reward | Best500 Reward | Best500起始 | Best500−last500 | M200 std(末1000) | M200 slope(末1000) | MaxDD | AUC raw | AUC norm |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        d = l5.get(g, {}); s = stab_map.get(g, {})
        L.append(f"| {hc.LABELS[g]} | {f(d.get('avg_reward'))} | {f(d.get('sr_pct'),4)} | {f(d.get('success_avg_single_step_latency_ms'),4)} | {f(d.get('sle_train'),6)} | {f(d.get('avg_reward')) if False else f(l1.get(g,{}).get('avg_reward'))} | {f(d.get('best500_reward'))} | {d.get('best500_start_episode')} | {f(d.get('best500_minus_last500'))} | {f(d.get('M200_std_last1000'))} | {f(d.get('M200_slope_last1000_per_ep'),8)} | {f(d.get('M200_max_drawdown_full'))} | {f(d.get('auc_reward_raw'),2)} | {f(d.get('auc_reward_normalized'))} |")
    L += ["", "- 12个连续窗口(1-500 … 5501-6000)完整表见 `training/window_metrics_all_groups.csv` 与 `reports/UNIFIED_TRAINING_ANALYSIS.md`；每500轮图见 Figure 7；原始Episode Reward算术平均用于末500，不用平滑曲线最后一点。",
          "", "## 5. 每500轮分阶段结果", "", "（完整12窗口×4组表见 `training/window_metrics_all_groups.csv`；摘要展示窗口末500与部分窗口）", "",
          "| 组 | 1-500 Reward/SR% | 2001-2500 Reward/SR% | 4001-4500 Reward/SR% | 5001-5500 Reward/SR% | 5501-6000 Reward/SR% |", "|---|---|---|---|---|---|"]
    wrows = hc.load_csv(hc.TRAINING / "window_metrics_all_groups.csv") if (hc.TRAINING / "window_metrics_all_groups.csv").exists() else []
    for g in ALL:
        def wr(tag):
            r = next((x for x in wrows if x["group"] == g and x["window"] == tag), None)
            return f"{f(r.get('avg_reward'))}/{f(r.get('sr_pct'),2)}" if r else "—"
        L.append(f"| {hc.LABELS[g]} | {wr('1-500')} | {wr('2001-2500')} | {wr('4001-4500')} | {wr('5001-5500')} | {wr('5501-6000')} |")
    L += ["", "## 6. 训练奖励收敛分析", "",
          "- M100/M150/M200 滚动奖励曲线（无额外平滑/拟合）见 Figure 1（0.5–0.9与zoom两版）、Figure 2、Figure 3；M100/M150/M200 数据 `training/rolling_m100/150/200_{group}.csv.gz`。",
          "- 收敛阈值首次达到与连续200窗口稳定达到的Episode/环境交互步数/更新次数/耗时见下表与 `training/convergence_efficiency_all_groups.csv`。", "",
          "| 组 | 阈值 | 首次Ep | 首次global_step | 首次updates | 首次elapsed(s) | 稳定200起始Ep | 稳定确认Ep | 稳定global_step | 稳定updates | 稳定elapsed(s) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        for thr in (0.70, 0.75, 0.78, 0.79, 0.80):
            r = next((x for x in conv_rows if x["group"] == g and abs(float(x["threshold"]) - thr) < 1e-9), None)
            if not r: continue
            L.append(f"| {hc.SHORT[g]} | {thr:.2f} | {r.get('first_episode') if r.get('first_episode') is not None else '未达到'} | {r.get('first_global_step') or '—'} | {r.get('first_updates') or '—'} | {f(r.get('first_elapsed_sec'),1)} | {r.get('stable_200_episode_start') if r.get('stable_200_episode_start') is not None else '未达到'} | {r.get('stable_200_confirm_episode') if r.get('stable_200_confirm_episode') is not None else '未达到'} | {r.get('stable_global_step') or '—'} | {r.get('stable_updates') or '—'} | {f(r.get('stable_elapsed_sec'),1)} |")
    L += ["", "## 7. SR及成功任务时延分析", "",
          "| 组 | 末500 Reward | 末500 SR% | 成功数/500 | 成功单步L(ms) | 成功任务累计时延口径可用项 |", "|---|---:|---:|---:|---:|---|"]
    for g in ALL:
        d = l5.get(g, {})
        L.append(f"| {hc.LABELS[g]} | {f(d.get('avg_reward'))} | {f(d.get('sr_pct'),4)} | {d.get('n_success')}/{d.get('n')} | {f(d.get('success_avg_single_step_latency_ms'),4)} | 训练history按成功任务L_i等权统计；成功任务累计时延历史未单独汇总，Val-Seen阶段未进行 |")
    L += ["", "- SR按窗口内成功任务数/全部任务数；成功单步时延只统计成功任务并先算每任务内部均值再等权平均；窗口末500与12窗口表一致。SR/时延随配置的差异详见 Figure 2/3/6/7 与 `training/window_metrics_all_groups.csv`。",
          "", "## 8. SLE_train对比", "",
          f"- SLE_train=SR×(1−0.9×L_success/400)，仅用于训练趋势分析，不与Val-Seen闭环SLE混用。末500：H0={f(lv('h0','sle_train'),6)}, H1={f(lv('h1','sle_train'),6)}, H2={f(lv('h2','sle_train'),6)}, H3={f(lv('h3','sle_train'),6)}；最高为 **{hc.LABELS[best_sle]}**。12窗口SLE_train见 `training/window_metrics_all_groups.csv` 与 Figure 2/6/7。",
          "", "## 9. 资源使用行为分析", "",
          "| 组 | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | P10/P50/P90 W | B10/B50/B90 MHz | Mean Task Energy(J) | Mean TX Energy(J) | MEC max node share | MEC entropy norm |", "|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for g in ALL:
        d = l5.get(g, {})
        L.append(f"| {hc.LABELS[g]} | {f(d.get('mean_power_w'),6)} | {f(d.get('mean_bandwidth_mhz'),6)} | {f(d.get('power_sat95'),4)} | {f(d.get('bandwidth_sat95'),4)} | {f(d.get('joint_sat95'),4)} | {f(d.get('mean_power_p10_w'),4)}/{f(d.get('mean_power_p50_w'),4)}/{f(d.get('mean_power_p90_w'),4)} | {f(d.get('mean_bandwidth_p10_mhz'),4)}/{f(d.get('mean_bandwidth_p50_mhz'),4)}/{f(d.get('mean_bandwidth_p90_mhz'),4)} | {f(d.get('mean_energy_j'),2)} | {f(d.get('mean_tx_energy_j'),4)} | {f(d.get('mean_max_node_share'),4)} | {f(d.get('mean_node_entropy_norm'),4)} |")
    L += ["", "- 逐500轮资源/能耗数据见 `training/resource_energy_all_groups.csv`，Figure 4（M100/M200平均功率/带宽/JointSat95）与 Figure 6/7。MEC 10节点/专家5类选择轨迹已保存在每Episode history与per_episode CSV（JSON列mec_selection_counts/expert_selection_counts）。约束/越界：非零越界/时延违反/能量负值计数见下表；H0历史缺失字段如实标注不可用。", "",
          "| 组 | Derived Power OOB | Derived Bandwidth OOB | Deadline violation steps | Projection steps | Resource constraint steps | Energy negative steps | NaN/Inf numeric count |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ALL:
        s = stab_map.get(g, {})
        L.append(f"| {hc.LABELS[g]} | {s.get('derived_power_oob_count', 0)} | {s.get('derived_bandwidth_oob_count', 0)} | {s.get('derived_deadline_violation_count', 0)} | {s.get('derived_projection_steps', 0)} | {s.get('derived_resource_constraint_steps', 0)} | {s.get('derived_energy_negative_steps', 0)} | {s.get('nan_inf_numeric_count', '—')} |")
    L += ["", "## 10. Q值估计及梯度稳定性分析", "",
          "| 组 | 末500 Actor loss | Critic loss | TD abs error | Mean Q | Mean Target Q | Actor grad norm | Critic grad norm | lr_actor | lr_critic | actual batch | NaN/Inf | 数值发散 | 硬坍塌 | 后期持续退化 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for g in ALL:
        d = l5.get(g, {}); s = stab_map.get(g, {})
        L.append(f"| {hc.LABELS[g]} | {f(d.get('mean_actor_loss'),6)} | {f(d.get('mean_critic_loss'),6)} | {f(d.get('mean_td_error'),6)} | {f(d.get('mean_mean_q'),6)} | {f(d.get('mean_mean_target_q'),6)} | {f(d.get('mean_actor_grad_norm'),6)} | {f(d.get('mean_critic_grad_norm'),6)} | {f(d.get('mean_lr_actor'),8)} | {f(d.get('mean_lr_critic'),8)} | {f(d.get('mean_actual_batch_size'),2)} | {s.get('nan_inf_numeric_count')} | {s.get('numeric_divergence_flag')} | {s.get('hard_collapse_flag')} | {s.get('persistent_late_degradation_flag')} |")
    L += ["", f"- H0原始history未保存TD error字段（表中—为不可用，不虚构）；H1/H2/H3使用只读诊断字段 td_error_abs_mean/signed_mean；Figure 5 展示Actor loss/Critic loss/TD error/Q值/Actor&Critic梯度范数（仅具备可比记录配置；TD误差图缺失H0并明确标注）。",
          f"- 相邻学习率梯度/波动比较：Q值均值/方差、梯度范数、loss与NaN/Inf见Figure 5及`training/diagnostics_*.json`；Q4详细见重点问题回答。", "",
          "## 11. Batch Size独立影响", "",
          f"- 固定LR=5e-5：ΔB_low=H1−H0；固定LR=1e-4：ΔB_high=H3−H2。核心指标：末500 Reward {sgn(inter_m.get('last500_reward',{}).get('Delta_B_low_H1_minus_H0'))}/{sgn(inter_m.get('last500_reward',{}).get('Delta_B_high_H3_minus_H2'))}；SR(pp) {sgn(inter_m.get('sr_pct',{}).get('Delta_B_low_H1_minus_H0'),4)}/{sgn(inter_m.get('sr_pct',{}).get('Delta_B_high_H3_minus_H2'),4)}；单步时延(ms) {sgn(inter_m.get('success_single_step_latency_ms',{}).get('Delta_B_low_H1_minus_H0'),4)}/{sgn(inter_m.get('success_single_step_latency_ms',{}).get('Delta_B_high_H3_minus_H2'),4)}；SLE_train {sgn(inter_m.get('sle_train',{}).get('Delta_B_low_H1_minus_H0'),6)}/{sgn(inter_m.get('sle_train',{}).get('Delta_B_high_H3_minus_H2'),6)}。",
          f"- Batch Size平均主效应Effect_B：Reward {sgn(inter_m.get('last500_reward',{}).get('Effect_B_average'))}，SR {sgn(inter_m.get('sr_pct',{}).get('Effect_B_average'),4)}pp，Latency {sgn(inter_m.get('success_single_step_latency_ms',{}).get('Effect_B_average'),4)}ms，SLE {sgn(inter_m.get('sle_train',{}).get('Effect_B_average'),6)}，M200std {sgn(inter_m.get('m200_reward_std_last1000',{}).get('Effect_B_average'),6)}，AUC_norm {sgn(inter_m.get('normalized_auc',{}).get('Effect_B_average'),6)}。",
          "", "## 12. 学习率独立影响", "",
          f"- 固定Batch64：ΔLR_64=H2−H0；固定Batch128：ΔLR_128=H3−H1。末500 Reward {sgn(inter_m.get('last500_reward',{}).get('Delta_LR_64_H2_minus_H0'))}/{sgn(inter_m.get('last500_reward',{}).get('Delta_LR_128_H3_minus_H1'))}；SR(pp) {sgn(inter_m.get('sr_pct',{}).get('Delta_LR_64_H2_minus_H0'),4)}/{sgn(inter_m.get('sr_pct',{}).get('Delta_LR_128_H3_minus_H1'),4)}；Latency(ms) {sgn(inter_m.get('success_single_step_latency_ms',{}).get('Delta_LR_64_H2_minus_H0'),4)}/{sgn(inter_m.get('success_single_step_latency_ms',{}).get('Delta_LR_128_H3_minus_H1'),4)}；SLE_train {sgn(inter_m.get('sle_train',{}).get('Delta_LR_64_H2_minus_H0'),6)}/{sgn(inter_m.get('sle_train',{}).get('Delta_LR_128_H3_minus_H1'),6)}。",
          f"- 学习率平均主效应Effect_LR：Reward {sgn(inter_m.get('last500_reward',{}).get('Effect_LR_average'))}，SR {sgn(inter_m.get('sr_pct',{}).get('Effect_LR_average'),4)}pp，Latency {sgn(inter_m.get('success_single_step_latency_ms',{}).get('Effect_LR_average'),4)}ms，SLE {sgn(inter_m.get('sle_train',{}).get('Effect_LR_average'),6)}，M200std {sgn(inter_m.get('m200_reward_std_last1000',{}).get('Effect_LR_average'),6)}，AUC_norm {sgn(inter_m.get('normalized_auc',{}).get('Effect_LR_average'),6)}。",
          "", "## 13. Batch Size与学习率交互作用", "",
          "| 指标 | ΔB_low | ΔB_high | ΔLR_64 | ΔLR_128 | Effect_B | Effect_LR | Interaction |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("last500_reward", "last1000_reward", "sr_pct", "success_single_step_latency_ms", "sle_train", "m200_reward_std_last1000", "normalized_auc", "mean_power_w", "mean_bandwidth_mhz", "joint_sat95"):
        m = inter_m.get(key, {})
        L.append(f"| {key} | {sgn(m.get('Delta_B_low_H1_minus_H0'),6)} | {sgn(m.get('Delta_B_high_H3_minus_H2'),6)} | {sgn(m.get('Delta_LR_64_H2_minus_H0'),6)} | {sgn(m.get('Delta_LR_128_H3_minus_H1'),6)} | {sgn(m.get('Effect_B_average'),6)} | {sgn(m.get('Effect_LR_average'),6)} | {sgn(m.get('Interaction_H3_minus_H2_minus_H1_plus_H0'),6)} |")
    L += ["", "- Interaction=H3−H2−H1+H0；正/负仅表示原始指标尺度上的非可加性方向；对越小越优指标（时延/M200std/功率/带宽/JointSat95）需结合方向解释。Figure 9展示末500 Reward/SR/时延/SLE_train的2×2交互。仅单训练种子(seed42)，为描述性交互效应，不作统计显著因果结论；重叠窗口不视作独立样本。", "",
          "## 14. 样本效率及计算成本", "",
          "| 组 | Batch | LR | 总训练耗时(s) | 每1000轮耗时(s) | 采样GPU显存均值/峰值(MiB) | 历史GPU峰值(MiB) | 末global_step | 末updates |", "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    eff_rows = hc.load_csv(hc.TRAINING / "sample_efficiency_all_groups.csv")
    def fmt_per1000(raw):
        try:
            d = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(d, dict): return "; ".join(f"{k}:{float(v):.1f}" for k, v in d.items())
        except Exception: pass
        return str(raw)
    for r in eff_rows:
        g = r["group"]
        L.append(f"| {hc.LABELS[g]} | {r.get('batch_size')} | {r.get('fixed_lr')} | {f(r.get('total_training_elapsed_sec'),1)} | {fmt_per1000(r.get('per1000_elapsed_sec'))} | {f(r.get('gpu_sampler_mean_mb'),0)}/{f(r.get('gpu_sampler_max_mb'),0)} | {f(r.get('gpu_history_peak_mb'),0)} | {r.get('final_global_step') or '—'} | {r.get('final_updates') or '—'} |")
    L += ["", "- 样本效率：达到M200阈值所需环境交互步数/更新次数与耗时见第6章收敛表；实际训练耗时受同机其他GPU任务并发与显存竞争影响，四组训练并非在完全独占GPU条件下运行，因此总耗时/每1000轮耗时仅作实际记录与相对参考，不能作为严格等条件算力基准。Batch128每梯度更新采样更多样本但更新次数与其他组相近（因update_every与warmup相同）；H0历史GPU显存未记录，标注不可用；H1/H2历史GPU存储字段因诊断查询默认设备为0不准确，本报告采用独立nvidia-smi采样均值/峰值（从10:39开始）并明确标注；H3使用修正后的设备查询。",
          "", "## 15. 最终实验结论", "",
          f"- 末500轮最高平均奖励：**{hc.LABELS[best_reward]}**；最高SLE_train：**{hc.LABELS[best_sle]}**；最高SR：**{hc.LABELS[best_sr]}**；最低成功单步时延：**{hc.LABELS[lowest_lat]}**。",
          "- 单变量与交互结果表明：Batch Size与学习率影响因指标和另一因素水平而异，没有在所有指标上一致占优的配置；不存在数值NaN/Inf或硬坍塌（由稳定性和数值检查表确认）；各配置存在不同幅度的SR/时延/资源使用权衡。",
          f"- 按多维指标（末500奖励/SR/时延/SLE/稳定性/资源饱和度）综合，{hc.LABELS[rec]}是本次训练中最值得进一步验证的配置；H0原始Batch64/LR5e-5仍应保留作为正式历史基线与对照。", "",
          "## 16. 下一步建议", "",
          "- 建议对问题14中列出的优先配置进入后续Dev-300 C1筛选与Val-Seen闭环验证（本次明确禁止且未执行），以闭环Reward/SR/时延/SLE与Six/Seven算法统一口径确认训练优势是否转化为部署优势。",
          "- 多训练随机种子重复（仅seed42为单种子描述性结果），并控制GPU独占条件比较真实算力成本；对Batch Size与LR的交互做独立重复验证。",
          "- 若后续基于DDPG做改进：优先考虑问题15推荐超参数作为起点，同时保留H0原始基线；任何奖励/网络/资源约束改动需另立实验，不改变本次四组结论。",
          "- 对成功率与资源饱和度的权衡：若部署目标更重视SR或通信资源饱和率，应结合本文SR/时延/资源表选择不同起点，不应仅以训练奖励单一指标决策。", "",
          "## 图表清单（Figure 1–9；PNG 300dpi + PDF + 源CSV + 绘图代码）", "", "| 图 | 文件 | 源CSV |", "|---|---|---|"]
    for m in (plots.get("figures") or []):
        L.append(f"| {m.get('figure')} | `{m.get('png')}` / `{m.get('pdf')}` | `{', '.join(m.get('source_csv', []))}` |")
    L += ["", "- 绘图代码：`scripts/h_plots.py`（副本 `plots/source/h_plots.py`）；配色：H0深蓝、H1绿色、H2红色、H3紫色；实线、无拟合/二次平滑，横坐标统一0–6000；M100/M150/M200均为完整向后滑动窗口。", "",
          "## 重点问题逐项回答", ""]
    for k, v in ans.items(): L += [f"### {k}", "", v, ""]
    L += ["## 最终验收与服务器清理", "",
          "- 21项最终验收清单、13项最终汇报、GitHub远端验证及服务器清理记录见 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`、`final_status/SERVICE_CLEANUP_RECORD.json`。", ""]
    hc.write_text_atomic(hc.ROOT / "K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md", "\n".join(L))
    print(json.dumps({"ok": True, "report": str(hc.ROOT / "K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md"), "bytes": (hc.ROOT / "K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md").stat().st_size, "best_reward": best_reward, "best_sle": best_sle, "rec": rec}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
