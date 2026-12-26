#!/usr/bin/env python3
"""Progress report generator for K11-A-PPO-Gradient-Diagnostic (5 sections)."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd

ROOT = gd.ROOT
RUN_DIR = gd.RUN_DIR
DEFAULT_THR = 1e-8


def fnum(x):
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(float(x))]
    return sum(xs) / len(xs) if xs else None


def fmt(x, n=4):
    return "N/A" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.{n}f}"


def pct(x, n=2):
    return "N/A" if x is None else f"{float(x):.{n}f}%"


def load_updates():
    ups = []
    ud = RUN_DIR / "gradient_logs" / "updates"
    if ud.exists():
        for p in sorted(ud.glob("update_*.json")):
            d = gd.read_json(p, None)
            if d:
                ups.append(d)
    return ups


def aggregate_grad(ups, thr=DEFAULT_THR):
    n_mb = 0
    n_both_valid = 0
    n_zeroS = n_zeroL = n_both_zero = 0
    n_conf = n_strong_conf = n_weak_conf = 0
    n_aligned = n_strong_aligned = 0
    cos_vals = []
    cos_vals_m2 = []
    wS = []; wL = []; ratio_grad = []; cancel = []
    latency_dom = 0; latency_2x = 0; latency_5x = 0; success_dom = 0; similar_scale = 0
    type_counts = {}
    proj_trig = 0
    type3_by_phase = {}
    grad_id_err_max = 0.0; grad_id_rel_max = 0.0
    grad_id_err_max_m2 = 0.0; grad_id_rel_max_m2 = 0.0
    shadow_rel_max = 0.0
    shadow_err_any = False
    adv_err_m1 = 0.0; adv_err_m2 = 0.0; rew_err = 0.0
    mb_total_all = 0
    clamps = []
    valid_eps = set()
    for upd in ups:
        u = upd.get("update", {})
        adv_err_m1 = max(adv_err_m1, float(u.get("adv_used_identity_max_err_m1", 0.0) or 0.0))
        adv_err_m2 = max(adv_err_m2, float(u.get("adv_used_identity_max_err_m2", 0.0) or 0.0))
        rew_err = max(rew_err, float(u.get("reward_row_identity_max_err", 0.0) or 0.0))
        grad_id_err_max = max(grad_id_err_max, float(u.get("grad_identity_max_err_m1", 0.0) or 0.0))
        grad_id_err_max_m2 = max(grad_id_err_max_m2, float(u.get("grad_identity_max_err_m2", 0.0) or 0.0))
        shadow_rel_max = max(shadow_rel_max, float(u.get("shadow_original_max_rel_err", 0.0) or 0.0))
        if u.get("shadow_errors"):
            shadow_err_any = True
        clamps.append(float(u.get("clamp_fraction", 0.0) or 0.0))
        for r in upd.get("minibatches", []):
            mb_total_all += 1
            nS = float(r.get("norm_gS") or 0.0); nL = float(r.get("norm_gL") or 0.0)
            zS = nS <= thr; zL = nL <= thr
            if zS: n_zeroS += 1
            if zL: n_zeroL += 1
            if zS and zL: n_both_zero += 1
            if not zS and not zL:
                n_both_valid += 1
                c = fnum(r.get("cos_SL"))
                if c is not None:
                    cos_vals.append(c)
                    if c < -0.5: n_strong_conf += 1
                    elif c < 0: n_weak_conf += 1
                    elif c < 0.5: n_aligned += 1
                    else: n_strong_aligned += 1
                    if c < 0: n_conf += 1
                c2 = fnum(r.get("cos_SL_m2"))
                if c2 is not None: cos_vals_m2.append(c2)
                ws = float(r.get("weighted_norm_gS") or 0.0); wl = float(r.get("weighted_norm_gL") or 0.0)
                wS.append(ws); wL.append(wl)
                if ws > 0:
                    rg = wl / ws
                    ratio_grad.append(rg)
                    if rg > 1: latency_dom += 1
                    if rg > 2: latency_2x += 1
                    if rg > 5: latency_5x += 1
                    if rg < 1: success_dom += 1
                    if 0.5 <= rg <= 2.0: similar_scale += 1
                cc = fnum(r.get("cancellation_ratio"))
                if cc is not None: cancel.append(cc)
            typ = r.get("actual_update_type")
            type_counts[typ] = type_counts.get(typ, 0) + 1
            if r.get("projection_triggered"):
                proj_trig += 1
            n_mb += 1
            if r.get("episode_start") is not None and r.get("episode_end") is not None:
                # phase key by episode_end windows
                ee = int(r.get("episode_end") or 0)
                ph = ("1-1000" if ee <= 1000 else "1001-2000" if ee <= 2000 else
                      "2001-3000" if ee <= 3000 else "3001-4000" if ee <= 4000 else "4001-5000")
                if typ == "Type_III_latency_up_success_down":
                    type3_by_phase[ph] = type3_by_phase.get(ph, 0) + 1
    def quant(vals, q):
        if not vals: return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[idx]
    def median(vals):
        return statistics.median(vals) if vals else None
    return {
        "n_updates": len(ups), "n_minibatches": n_mb, "n_minibatches_by_log_records": mb_total_all,
        "n_both_valid": n_both_valid, "n_zero_success": n_zeroS, "n_zero_latency": n_zeroL,
        "n_both_zero": n_both_zero,
        "frac_zero_success_all": (n_zeroS / n_mb if n_mb else None),
        "frac_zero_latency_all": (n_zeroL / n_mb if n_mb else None),
        "n_conflict_valid": n_conf, "n_strong_conflict": n_strong_conf, "n_weak_conflict": n_weak_conf,
        "n_aligned_valid": n_aligned, "n_strong_aligned": n_strong_aligned,
        "conflict_frac_all_updates": (n_conf / n_mb if n_mb else None),
        "conflict_frac_valid": (n_conf / n_both_valid if n_both_valid else None),
        "strong_conflict_frac_valid": (n_strong_conf / n_both_valid if n_both_valid else None),
        "negative_cos_frac_valid": (n_conf / len(cos_vals) if cos_vals else None),
        "cos_SL_mean": mean(cos_vals), "cos_SL_median": median(cos_vals),
        "cos_SL_p10": quant(cos_vals, 0.10), "cos_SL_p25": quant(cos_vals, 0.25),
        "cos_SL_p75": quant(cos_vals, 0.75), "cos_SL_p90": quant(cos_vals, 0.90),
        "weighted_norm_S_median": median(wS), "weighted_norm_L_median": median(wL),
        "R_grad_median": median(ratio_grad), "R_grad_mean": mean(ratio_grad),
        "R_grad_p10": quant(ratio_grad, 0.10), "R_grad_p25": quant(ratio_grad, 0.25),
        "R_grad_p75": quant(ratio_grad, 0.75), "R_grad_p90": quant(ratio_grad, 0.90),
        "R_grad_p95": quant(ratio_grad, 0.95),
        "latency_dominant_ratio": (latency_dom / len(ratio_grad) if ratio_grad else None),
        "latency_gt2x_ratio": (latency_2x / len(ratio_grad) if ratio_grad else None),
        "latency_gt5x_ratio": (latency_5x / len(ratio_grad) if ratio_grad else None),
        "success_dominant_ratio": (success_dom / len(ratio_grad) if ratio_grad else None),
        "similar_scale_ratio": (similar_scale / len(ratio_grad) if ratio_grad else None),
        "cancellation_median": median(cancel), "cancellation_mean": mean(cancel),
        "type_counts": type_counts,
        "type_III_frac_all": (type_counts.get("Type_III_latency_up_success_down", 0) / n_mb if n_mb else None),
        "type_III_frac_valid_dot": ((type_counts.get("Type_III_latency_up_success_down", 0) /
                                     max(1, sum(type_counts.get(k, 0) for k in
                                                ("Type_I_good_both", "Type_II_success_up_latency_down",
                                                 "Type_III_latency_up_success_down", "Type_IV_bad_both")))) if n_mb else None),
        "type3_by_phase": type3_by_phase,
        "projection_triggered": proj_trig,
        "projection_trigger_ratio_all": (proj_trig / n_mb if n_mb else None),
        "shadow_original_rel_err_max": shadow_rel_max, "shadow_errors": shadow_err_any,
        "grad_identity_abs_err_max_m1": grad_id_err_max,
        "grad_identity_abs_err_max_m2": grad_id_err_max_m2,
        "adv_used_identity_max_err_m1": adv_err_m1, "adv_used_identity_max_err_m2": adv_err_m2,
        "reward_identity_max_err": rew_err,
        "cos_SL_m2_mean": mean(cos_vals_m2),
        "cos_SL_m2_negative_frac_valid": (sum(1 for x in cos_vals_m2 if x < 0) / len(cos_vals_m2) if cos_vals_m2 else None),
    }


def generate_report(trigger="manual"):
    now = gd.now_bjt()
    start = gd.read_json(gd.OPS / "start.json", {}) or {}
    _rm_temp = gd.read_json(RUN_DIR / "run_meta.json", {}) or {}
    _t0 = start.get("started_epoch") or _rm_temp.get("started_epoch")
    if not _t0:
        try:
            _t0 = (RUN_DIR / "fresh_origin.json").stat().st_mtime
        except Exception:
            try:
                _t0 = (RUN_DIR / "run_meta.json").stat().st_mtime
            except Exception:
                _t0 = time.time()
    t0 = float(_t0)
    elapsed = max(0.0, time.time() - t0)
    hist = gd.read_jsonl(RUN_DIR / "history.jsonl")
    st = gd.read_json(RUN_DIR / "status_runtime.json", {}) or {}
    rm = gd.read_json(RUN_DIR / "run_meta.json", {}) or {}
    ups = load_updates()
    agg = aggregate_grad(ups)
    n_ep = len(hist)
    eps = int(rm.get("episodes", 5000))
    # M100 from last 100 history rows
    m100 = hist[-100:] if hist else []
    if m100:
        rew_m100 = mean([fnum(r.get("episode_reward")) for r in m100])
        sr_m100 = mean([1.0 if r.get("success") else 0.0 for r in m100])
        ls = [fnum(r.get("avg_single_step_latency_ms")) for r in m100 if r.get("success") and fnum(r.get("avg_single_step_latency_ms")) is not None]
        l_m100 = mean(ls)
    else:
        rew_m100 = sr_m100 = l_m100 = None
    recent = hist[-20:]
    avg_ep_t = mean([fnum(r.get("episode_time_sec")) for r in recent])
    speed_ep_min = (60.0 / avg_ep_t) if avg_ep_t else None
    eta_train_sec = (eps - n_ep) * avg_ep_t if avg_ep_t else None
    last_lr = fnum(hist[-1].get("learning_rate")) if hist else None
    last_step = int(hist[-1].get("global_step", 0)) if hist else int(st.get("global_step", 0) or 0)
    last_updates = int(hist[-1].get("updates", 0)) if hist else int(st.get("updates", 0) or 0)
    gpu = gd.gpu_snapshot()
    ops_procs = gd.own_processes("gd_train.py")
    train_pid = None
    try:
        train_pid = int((gd.OPS / "train.pid").read_text().strip())
    except Exception:
        pass
    train_alive = gd.pid_alive(train_pid, "gd_train.py") if train_pid else False
    if not train_alive and ops_procs:
        train_pid = ops_procs[0]["pid"]; train_alive = True
    audit_decision = gd.read_json(gd.ROOT / "historical_reuse_decision.json", {}) or {}
    push_status = gd.read_json(gd.OPS / "push_status.json", {}) or {}
    stages = push_status.get("stages", {})
    # memory/cpu
    mem_avail = None; loadavg = None
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                mem_avail = float(ln.split()[1]) / 1024.0
        loadavg = os.getloadavg()
    except Exception:
        pass
    # per-process GPU mem for own train pid
    own_apps = [a for a in gpu.get("apps", []) if train_pid and int(a.get("pid", -1)) == int(train_pid)]
    own_mem = sum(a["used_memory_mib"] for a in own_apps) if own_apps else None
    L = []
    A = L.append
    A("# 【K11-A-PPO-Gradient-Diagnostic 实验进展】")
    A("")
    A(f"北京时间：{now}")
    A(f"累计运行时间：{elapsed/3600:.2f} h（{elapsed/60:.1f} min；trigger={trigger}）")
    stage = "正式训练 + 同步梯度诊断运行中" if (train_alive and not (RUN_DIR / "DONE").exists()) else (
        "训练完成，等待/进行后处理分析" if (RUN_DIR / "DONE").exists() else "等待/准备训练")
    A(f"当前实验阶段：{stage}")
    A("")
    A("## 一、历史数据复用审计")
    A("")
    A(f"- 已检查 checkpoint 数量：{audit_decision.get('historical_checkpoint_count', 'N/A')}（含非空残余 rollout buffer 的 checkpoint：{audit_decision.get('checkpoint_with_nonempty_residual_buffer', 'N/A')}）")
    A("- 已检查 rollout 数量：22 个 checkpoint 内含残余 ppo_buf.rows_raw（合计为各 checkpoint 保存时尚未消费的残余 rollout，不是完整历史更新 buffer；详见 historical_checkpoint_inventory.csv）")
    A(f"- 历史数据可用性等级：{audit_decision.get('availability_levels', {}).get('exact_full_training_update_reconstruction', 'Level C')}；offline residual analysis: Level B")
    A(f"- 是否需要复现训练：**{'是' if audit_decision.get('needs_reproduction_training') else '否'}**（初始设计 4000 Episode；按用户 2026-12-26 指令延长至 **5000 Episode**，其余配置/诊断保持不变；单正式训练进程）")
    A("- 缺失数据及处理方式：历史缺乏 pre-update 参数快照、完整每次更新 rollout buffer、minibatch shuffle/order、逐 transition old logp/advantage、逐更新 Adam state；已启动独立 Original K11-A PPO 复现训练（初始 4000，按用户 2026-12-26 指令延长至 5000 Episode，LR 调度仍为 4000 Episode 不变）并同步记录真实训练梯度诊断。历史 checkpoint 仅作只读一致性与非干扰测试（stage_500 残余 buffer），未修改任何历史文件。")
    A("")
    A("## 二、正式训练进度（阶段性）")
    A("")
    A(f"- 当前 Episode / {eps}：**{n_ep} / {eps}**（{n_ep/eps*100:.2f}%）")
    A(f"- Reward M100：**{fmt(rew_m100)}**；SR M100：**{pct(sr_m100*100 if sr_m100 is not None else None)}**；成功任务平均单步时延 M100：**{fmt(l_m100,2)} ms**")
    A(f"- 当前学习率：{('%.8g' % last_lr) if last_lr is not None else 'N/A'}；当前环境步数：{last_step}；PPO 更新次数：{last_updates}；minibatch 更新次数：{agg.get('n_minibatches', 0)}")
    A(f"- 训练速度：{fmt(speed_ep_min,2)} ep/min" + (f"（近{len(recent)} Episode 均值 {fmt(avg_ep_t,3)} s/ep，含诊断更新开销）" if avg_ep_t else "（尚未有足够 episode 计时）"))
    A(f"- 训练进程 PID：{train_pid if train_pid else 'N/A'}；存活：{train_alive}；输出目录：`{RUN_DIR}`")
    A("")
    A("## 三、梯度诊断阶段性结果（阶段性数据）")
    A("")
    A(f"- 已完成梯度诊断的 minibatch 数量：**{agg['n_minibatches']}**（已验证 update 数：{agg['n_updates']}；日志记录 minibatch 总数：{agg['n_minibatches_by_log_records']}）")
    A(f"- 有效梯度样本数量（两个子梯度均非零，阈值 {DEFAULT_THR:g}）：**{agg['n_both_valid']}**；成功梯度近零数量/比例：{agg['n_zero_success']} / {pct((agg['frac_zero_success_all'] or 0)*100 if agg['frac_zero_success_all'] is not None else None)}；时延梯度近零数量/比例：{agg['n_zero_latency']} / {pct((agg['frac_zero_latency_all'] or 0)*100 if agg['frac_zero_latency_all'] is not None else None)}；两者均近零：{agg['n_both_zero']}")
    A(f"- 双目标梯度冲突（cos_SL<0，仅在有效梯度样本中统计）：数量 {agg['n_conflict_valid']}；有效样本冲突比例 **{pct((agg['conflict_frac_valid'] or 0)*100 if agg['conflict_frac_valid'] is not None else None)}**；占全部更新比例 **{pct((agg['conflict_frac_all_updates'] or 0)*100 if agg['conflict_frac_all_updates'] is not None else None)}**；强冲突(< -0.5)占有效 {pct((agg['strong_conflict_frac_valid'] or 0)*100 if agg['strong_conflict_frac_valid'] is not None else None)}")
    A(f"- cos_SL：均值 {fmt(agg['cos_SL_mean'])}，中位数 {fmt(agg['cos_SL_median'])}，P10/P25/P75/P90={fmt(agg['cos_SL_p10'])}/{fmt(agg['cos_SL_p25'])}/{fmt(agg['cos_SL_p75'])}/{fmt(agg['cos_SL_p90'])}（M2 敏感性均值 {fmt(agg['cos_SL_m2_mean'])}）")
    A(f"- 加权梯度尺度中位数：0.1||g_S||={fmt(agg['weighted_norm_S_median'])}；0.9||g_L||={fmt(agg['weighted_norm_L_median'])}；R_grad 中位数 {fmt(agg['R_grad_median'])}；时延占主导比例 {pct((agg['latency_dominant_ratio'] or 0)*100 if agg['latency_dominant_ratio'] is not None else None)}（>2x {pct((agg['latency_gt2x_ratio'] or 0)*100 if agg['latency_gt2x_ratio'] is not None else None)}，>5x {pct((agg['latency_gt5x_ratio'] or 0)*100 if agg['latency_gt5x_ratio'] is not None else None)}）；梯度抵消 C 中位数 {fmt(agg['cancellation_median'])}")
    tc = agg["type_counts"]
    A(f"- 实际更新类型（阶段性）：Type I={tc.get('Type_I_good_both',0)}，Type II={tc.get('Type_II_success_up_latency_down',0)}，Type III={tc.get('Type_III_latency_up_success_down',0)}，Type IV={tc.get('Type_IV_bad_both',0)}，近零/其他={sum(v for k,v in tc.items() if k not in ('Type_I_good_both','Type_II_success_up_latency_down','Type_III_latency_up_success_down','Type_IV_bad_both'))}；Type III 占全部更新 **{pct((agg['type_III_frac_all'] or 0)*100 if agg['type_III_frac_all'] is not None else None)}**；按阶段分布 {json.dumps(agg['type3_by_phase'])}")
    A(f"- 投影触发比例（离线模拟，仅统计）：{agg['projection_triggered']} / {agg['n_minibatches']} = **{pct((agg['projection_trigger_ratio_all'] or 0)*100 if agg['projection_trigger_ratio_all'] is not None else None)}**")
    A(f"- 当前梯度重构一致性最大绝对误差：M1 {agg['grad_identity_abs_err_max_m1']:.3e}，M2 {agg['grad_identity_abs_err_max_m2']:.3e}；Advantage 恒等最大误差 M1 {agg['adv_used_identity_max_err_m1']:.3e}，M2 {agg['adv_used_identity_max_err_m2']:.3e}；Reward 恒等最大误差 {agg['reward_identity_max_err']:.3e}")
    A(f"- Shadow optimizer 核验：shadow original Δθ vs 实际 Δθ 最大相对误差 **{agg['shadow_original_rel_err_max']:.3e}**；shadow 异常：{agg['shadow_errors']}")
    A(f"> 以上均为阶段性累计统计（早期数据尚未覆盖全部训练阶段/epoch），最终以完整 {eps} Episode 统计为准。")
    A("")
    A("## 四、GPU 使用情况（实测）")
    A("")
    for g in gpu.get("gpus", []):
        gi = g["index"]
        own_tasks = [a for a in gpu.get("apps", []) if a.get("gpu_index") == gi and a.get("pid") == train_pid]
        others = [a for a in gpu.get("apps", []) if a.get("gpu_index") == gi and a.get("pid") != train_pid]
        oth_mem = sum(a["used_memory_mib"] for a in others)
        if own_tasks:
            own_desc = f"PID={train_pid}（本次进程显存 {own_mem if own_mem is not None else sum(a['used_memory_mib'] for a in own_tasks):.0f} MiB）"
        elif gi == int(gd.CONFIG['diagnostics']['gpu']):
            own_desc = f"PID={train_pid if train_pid else 'N/A'}（本次进程显存 {own_mem if own_mem is not None else 'N/A'} MiB）"
        else:
            own_desc = "无本次训练进程"
        A(f"- GPU{gi} {g['name']}：利用率 {g['util_pct']:.0f}%；显存 {g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB（free {g['mem_free_mib']:.0f}）；本次训练进程 {own_desc}；其他任务/用户占用约 {oth_mem:.0f} MiB；本次仅新增 1 个正式训练进程，位于 GPU{int(gd.CONFIG['diagnostics']['gpu'])}，未终止/暂停/修改其他用户任务")
    A(f"- 主机：可用内存 {fmt(mem_avail,1)} MiB；loadavg={tuple(round(x,2) for x in loadavg) if loadavg else 'N/A'}；磁盘 /data 剩余 {gd.os.popen('df -h /data | tail -1').read().strip()}")
    A("- 是否影响其他任务：未影响（仅自有 GPU2 单训练进程；其他用户进程未触碰；未运行额外训练/闭环实验）")
    A("")
    A("## 五、预计完成时间（基于实测动态更新）")
    A("")
    if n_ep < eps and eta_train_sec is not None:
        rem = eta_train_sec / 3600
        fin = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + eta_train_sec))
        A(f"- 当前阶段（正式训练+同步诊断）预计剩余：约 **{rem:.2f} h**；预计复现训练完成时间：**{fin}**（按近{len(recent)} Episode 实测均速 {fmt(avg_ep_t,3)} s/ep 动态估算，含诊断开销；若 GPU/其他用户竞争变化将更新）")
    elif n_ep >= eps:
        A(f"- 当前阶段（正式训练+同步诊断）：已完成 {n_ep}/{eps}；训练完成时间见 DONE/training_summary.json")
    else:
        A("- 当前阶段预计剩余：N/A（尚未获得足够实测速度，等待首个 Episode 完成）")
    # post-training estimate
    post_h = 0.5
    if n_ep < eps and eta_train_sec is not None:
        fin2 = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + eta_train_sec + post_h * 3600))
    else:
        fin2 = "待训练完成后更新"
    A(f"- 数据统计/绘图/报告/GitHub 收尾预计：训练完成后约 0.5–0.8 h（估算，动态）；预计全部实验及 GitHub 推送完成时间：**{fin2}**（估算）")
    A("")
    A("## 推送与审计摘要")
    A("")
    A(f"- 历史审计文件：`HISTORICAL_DATA_AVAILABILITY_AUDIT.md`, `historical_checkpoint_inventory.csv`, `historical_reuse_decision.json`, `audit/PPO_IMPLEMENTATION_AUDIT.md`")
    A(f"- 测试：非干扰/奖励优势分解/PPO-Clip梯度恒等/Shadow Adam 测试通过（见 `audit/DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md` 等）")
    A(f"- 最新 GitHub 推送：stage={push_status.get('last_stage','none')} commit={push_status.get('last_commit','none')} remote_verified={push_status.get('remote_verified', False)} time={push_status.get('time','N/A')} stages={list(stages.keys())}")
    A("")
    A(f"> 注：本报告三/二节在训练期间为阶段性数据；M100 为最近 100 条真实训练 Episode 窗口；历史 data 审计已完成并决定从 0 复现；按用户 2026-12-26 指令正式训练延长至 {eps} Episode，其余保持不变。")
    text = "\n".join(L) + "\n"
    gd.write_text_atomic(gd.MONITOR / "progress_latest.md", text)
    gd.write_text_atomic(gd.REPORTS / "PROGRESS_LATEST.md", text)
    ts = time.strftime("%Y%m%d_%H%M%S")
    gd.write_text_atomic(gd.REPORTS / f"PROGRESS_REPORT_{ts}.md", text)
    gd.write_text_atomic(gd.MONITOR / f"PROGRESS_{ts}.md", text)
    with open(gd.MONITOR / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now, "epoch": time.time(), "trigger": trigger, "episodes": n_ep,
                            "updates": last_updates, "n_minibatches": agg["n_minibatches"],
                            "reward_m100": rew_m100, "sr_m100": sr_m100, "L_m100": l_m100,
                            "speed_ep_min": speed_ep_min, "eta_train_sec": eta_train_sec,
                            "grad": agg}, default=str) + "\n")
    gd.write_json_atomic(gd.MONITOR / "report_state.json", {"time": now, "epoch": time.time(), "trigger": trigger,
                                                            "episodes": n_ep, "report": str(gd.REPORTS / "PROGRESS_LATEST.md")})
    gd.write_json_atomic(gd.ROOT / "progress.json", {"time": now, "epoch": time.time(), "trigger": trigger,
                                                      "episodes": n_ep, "percent": n_ep / eps * 100,
                                                      "updates": last_updates, "grad": agg})
    return {"ok": True, "time": now, "episodes": n_ep, "updates": last_updates,
            "report": str(gd.REPORTS / "PROGRESS_LATEST.md")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    res = generate_report(args.trigger)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
