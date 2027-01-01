#!/usr/bin/env python3
"""Independent 30-minute progress reporter for K12-Joint-DDPG-Improve (20 required items)."""
from __future__ import annotations
import argparse, json, math, os, sys, time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc

STATE_PATH = jc.OPS / "ops_state.json"; WD_PATH = jc.OPS / "watchdog_alerts.json"; WD_STATE = jc.OPS / "watchdog_state.json"
LATEST = jc.REPORTS / "PROGRESS_LATEST.md"; LOG = jc.REPORTS / "PROGRESS_LOG.md"; HB = jc.REPORTS / "reporter_heartbeat.json"


def fmt(v, n=4, dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def metrics_window(rows):
    if not rows: return {}
    rew = [float(r.get("actual_episode_reward", r.get("episode_reward", 0.0))) for r in rows]
    succ = [r for r in rows if bool(r.get("success"))]
    sr = len(succ) / len(rows)
    lats = [float(r["success_single_step_latency_ms"]) for r in succ if isinstance(r.get("success_single_step_latency_ms"), (int, float)) and math.isfinite(float(r["success_single_step_latency_ms"]))]
    L = sum(lats) / len(lats) if lats else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if L is not None else None
    def mv(k, scale=1.0):
        vs = [float(r[k]) * scale for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
        return sum(vs) / len(vs) if vs else None
    return {"n": len(rows), "reward": sum(rew) / len(rew), "sr": sr, "sr_pct": sr * 100.0, "latency_ms": L, "sle_train": sle,
            "mean_power_w": mv("mean_power_w"), "mean_bandwidth_mhz": mv("mean_bandwidth_hz", 1e-6),
            "joint_sat95": mv("joint_sat95"), "power_sat95": mv("power_sat95"), "bandwidth_sat95": mv("bandwidth_sat95"),
            "action_entropy": mv("action_entropy"), "actor_policy_entropy": mv("actor_policy_entropy"),
            "c_min_rate_all": mv("c_same_expert_selected_is_min_latency_rate_all"), "c_min_rate_ge2": mv("c_same_expert_selected_is_min_latency_rate_ge2"),
            "c_regret_all": mv("c_same_expert_latency_regret_ms_mean_all"), "c_regret_ge2": mv("c_same_expert_latency_regret_ms_mean_ge2"),
            "c_qnav_diff": mv("c_same_expert_qnav_absdiff_mean_update"), "c_qlat_diff": mv("c_same_expert_qlat_absdiff_mean_update"),
            "d_conf_shared": mv("d_roll_conflict_rate_shared"), "d_conf_mec": mv("d_roll_conflict_rate_mec"), "d_conf_whole": mv("d_roll_conflict_rate_whole"),
            "d_harm_shared": mv("d_roll_base_harm_rate_shared"), "d_harm_mec": mv("d_roll_base_harm_rate_mec"),
            "d_proj_shared": mv("d_roll_projection_rate_shared"), "d_proj_mec": mv("d_roll_projection_rate_mec"), "d_proj_any": mv("d_roll_projection_rate_any"),
            "d_corr_shared": mv("d_roll_correction_rel_shared"), "d_corr_mec": mv("d_roll_correction_rel_mec"), "d_corr_whole": mv("d_roll_correction_rel_whole"),
            "c_sampled_spearman": mv("c_joint_q_latency_spearman_sampled"), "c_sampled_pearson": mv("c_joint_q_latency_pearson_sampled"),
            "d_cos_nav_lat": mv("d_roll_actor_cos_nav_lat"),
            "d_adam_cos": mv("d_roll_adam_cos_nav_whole"), "d_clip_frac": mv("d_roll_clip_fraction")}


def group_block(algo, st, gpus, h2_rows):
    job = (st.get("jobs") or {}).get(algo, {}) or {}
    hp = jc.history_path(algo)
    rows = jc.tail_jsonl(hp, n=520, max_bytes=24_000_000) if hp.exists() else []
    n_hist = jc.count_lines(hp) if hp.exists() else 0
    ep = int(rows[-1].get("episode", 0)) if rows else 0
    last = rows[-1] if rows else {}
    r100 = metrics_window(rows[-100:])
    rate = jc.fnum(last.get("throughput_ep_per_min"))
    if rate is None:
        try:
            if len(rows) >= 2:
                dt = float(rows[-1].get("cumulative_elapsed_sec", 0)) - float(rows[-2].get("cumulative_elapsed_sec", 0))
                de = int(rows[-1].get("episode", 0)) - int(rows[-2].get("episode", 0))
                if dt > 0 and de > 0: rate = de * 60.0 / dt
        except Exception: pass
    status = job.get("status", "pending")
    if status == "completed" or ep >= 6000:
        eta_txt = "已完成"
        eta_min = 0.0; finish = "已完成"
    elif status == "running" and rate and rate > 0:
        eta_min = (6000 - ep) / float(rate); finish_dt = datetime.now(jc.BJ) + timedelta(minutes=eta_min)
        eta_txt = f"{eta_min:.1f} 分钟（约 {eta_min/60:.2f} 小时，按最近吞吐 {rate:.2f} ep/min）；预计完成北京时间 {finish_dt.strftime('%Y-%m-%d %H:%M')}"
        finish = finish_dt.strftime('%Y-%m-%d %H:%M')
    elif status in ("pending", "retry", "error"):
        eta_txt = "等待GPU资源/自动重试（每10s检查，空闲显存需连续满足安全阈值）"; eta_min = None; finish = "待启动/重试"
    else:
        eta_txt = "暂无足够数据准确估计（启动/加载中）"; eta_min = None; finish = "待估计"
    gpu = job.get("gpu") if status == "running" else None
    # H2 same-stage comparison (same episode-index recent100 window)
    h2c = {}
    if ep > 0 and h2_rows:
        hi = min(len(h2_rows), ep); lo = max(0, hi - 100)
        h2c = metrics_window(h2_rows[lo:hi])
    return {"job": job, "rows": rows, "n_hist": n_hist, "ep": ep, "last": last, "r100": r100, "rate": rate, "status": status,
            "gpu": gpu, "eta_txt": eta_txt, "eta_min": eta_min, "finish": finish, "h2c": h2c}


def build_report():
    st = jc.read_json(STATE_PATH, {}) or {}; wd = jc.read_json(WD_PATH, {}) or {}; ws = jc.read_json(WD_STATE, {}) or {}
    push = jc.read_json(jc.ROOT / "logs/git_push_status.json", {}) or jc.read_json(jc.OPS / "push_status.json", {}) or {}
    gpus = {int(g["index"]): g for g in jc.get_gpu_snapshot()}
    h2_rows = jc.load_history(jc.history_path("h2"))
    now = jc.now_bjt(); nowdt = datetime.now(jc.BJ)
    jobs = st.get("jobs") or {}
    own_gpu = {int(j["gpu"]): (algo, j) for algo, j in jobs.items() if j.get("status") == "running" and j.get("gpu") is not None}
    blocks = {a: group_block(a, st, gpus, h2_rows) for a in jc.GROUPS}
    total_ep = sum(min(b["ep"], 6000) for b in blocks.values())
    pct = total_ep / 12000.0 * 100.0
    L = ["【K12-Joint-DDPG-Improve进展】", "", f"时间：{now}（北京时间）", "",
         "一、当前阶段与总体进度", "",
         f"- 当前北京时间：{now}", "- 当前执行阶段：DDPG-C / DDPG-D 并行训练（仅训练与训练诊断；不进行 Dev-300 C1 / Val-Seen；H2仅只读复用，不重训）",
         f"- 完成状态：DDPG-C {blocks['ddpg_c']['ep']}/6000（{blocks['ddpg_c']['ep']/60.0:.2f}%）；DDPG-D {blocks['ddpg_d']['ep']}/6000（{blocks['ddpg_d']['ep']/60.0:.2f}%）",
         f"- 总训练进度：{total_ep}/12000（{pct:.2f}%）", "", "二、三张GPU资源", ""]
    for gi in (0, 1, 2):
        g = gpus.get(gi, {})
        if gi in own_gpu:
            algo, j = own_gpu[gi]; task = f"{jc.SHORT[algo]} {jc.LABELS[algo]} [本实验] (pid {j.get('pid')})"
        else:
            used = g.get("memory_used_mib") or 0; util = g.get("utilization_pct") or 0
            task = "其他任务（非本实验）" if (used > 800 or util > 0) else "空闲"
        L += [f"- GPU{gi}：{task}；利用率 {fmt(g.get('utilization_pct'), 0)}%；显存 {fmt(g.get('memory_used_mib'), 0)}/{fmt(g.get('memory_total_mib'), 0)} MiB（剩余 {fmt(g.get('memory_free_mib'), 0)} MiB）"]
    L += [""]
    for idx, algo in enumerate(jc.GROUPS):
        b = blocks[algo]; j = b["job"]; r = b["r100"]; last = b["last"]; h2c = b["h2c"]
        title = "三、DDPG-C（Expert-Shared Structured Critic）" if algo == "ddpg_c" else "四、DDPG-D（Dual-Objective Gradient Coordination）"
        L += [title, "",
              f"- 当前Episode/6000：{b['ep']}/6000（状态：{b['status']}{'，GPU'+str(b['gpu']) if b['gpu'] is not None else ''}；历史记录 {b['n_hist']} 条；完成百分比 {b['ep']/60.0:.2f}%）",
              f"- 当前GPU编号：{'GPU'+str(b['gpu']) if b['gpu'] is not None else '未运行/等待'}；训练速度：{fmt(b['rate'], 2)+' ep/min' if b['rate'] else '暂无（未运行/加载中/等待GPU）'}",
              f"- 最近100轮平均奖励：{fmt(r.get('reward'), 4)}；最近100轮SR：{fmt(r.get('sr_pct'), 2)}%；最近100轮成功任务平均单步时延：{fmt(r.get('latency_ms'), 2)} ms；最近100轮SLE_train：{fmt(r.get('sle_train'), 4)}",
              f"- 最近100轮平均功率：{fmt(r.get('mean_power_w'), 4)} W；平均带宽：{fmt(r.get('mean_bandwidth_mhz'), 3)} MHz；联合饱和比例（JointSat95）：{fmt(r.get('joint_sat95'), 4)}；动作熵（节点归一化熵均值）：{fmt(r.get('action_entropy'), 4)}",
              f"- 与H2相同训练阶段对比（H2同Episode索引最近100轮，n={h2c.get('n', 0)}）：Reward {fmt(r.get('reward'), 4)} vs {fmt(h2c.get('reward'), 4)}；SR {fmt(r.get('sr_pct'), 2)}% vs {fmt(h2c.get('sr_pct'), 2)}%；时延 {fmt(r.get('latency_ms'), 2)} vs {fmt(h2c.get('latency_ms'), 2)} ms；SLE {fmt(r.get('sle_train'), 4)} vs {fmt(h2c.get('sle_train'), 4)}"]
        if algo == "ddpg_c":
            L += [f"- DDPG-C同专家时延诊断（最近100轮均值）：同专家最低时延节点选择率 all={fmt(r.get('c_min_rate_all'), 4)} / n_eff>=2 {fmt(r.get('c_min_rate_ge2'), 4)}；同专家时延遗憾 all={fmt(r.get('c_regret_all'), 3)} ms / n_eff>=2 {fmt(r.get('c_regret_ge2'), 3)} ms；同专家Q_nav差异={fmt(r.get('c_qnav_diff'), 8)}；同专家Q_lat差异={fmt(r.get('c_qlat_diff'), 6)}",
                  f"- DDPG-C采样critic诊断（最近100轮均值）：Joint Q-时延 Spearman={fmt(r.get('c_sampled_spearman'), 4) if 'c_sampled_spearman' in r else fmt(last.get('c_joint_q_latency_spearman_sampled'), 4)}；同专家最低时延步骤占比（最新）n_ge2={last.get('c_n_ge2_steps', '—')}/{last.get('c_n_service_steps', '—')}"]
        else:
            L += [f"- DDPG-D梯度冲突比例（最近滚动200次Actor更新）：共享层={fmt(r.get('d_conf_shared'), 4)}；MEC输出层={fmt(r.get('d_conf_mec'), 4)}；全Actor={fmt(r.get('d_conf_whole'), 4)}；原始加权损害导航比例（共享/MEC）={fmt(r.get('d_harm_shared'), 4)} / {fmt(r.get('d_harm_mec'), 4)}",
                  f"- DDPG-D梯度投影比例（共享/MEC/任一）={fmt(r.get('d_proj_shared'), 4)} / {fmt(r.get('d_proj_mec'), 4)} / {fmt(r.get('d_proj_any'), 4)}；投影修正相对幅度（共享/MEC）={fmt(r.get('d_corr_shared'), 6)} / {fmt(r.get('d_corr_mec'), 6)}；cos(g_nav,g_lat)={fmt(r.get('d_cos_nav_lat'), 4)}；实际Adam方向与导航梯度cos={fmt(r.get('d_adam_cos'), 4)}；clip比例={fmt(r.get('d_clip_frac'), 4)}"]
        L += [f"- 剩余时间及预计完成北京时间：{b['eta_txt']}", ""]
    # overall ETA
    fin_times = []
    for a in jc.GROUPS:
        b = blocks[a]
        if b["finish"] not in ("已完成", "待启动/重试", "待估计"):
            fin_times.append((a, b["finish"]))
    if len(fin_times) == 2:
        overall = f"按当前各运行组真实速率动态估计，全部最快于 {max(x[1] for x in fin_times)} 全部完成（C: {blocks['ddpg_c']['finish']}, D: {blocks['ddpg_d']['finish']}）；训练完成后还需导出/绘图/最终报告/推送约数十分钟"
    elif len(fin_times) == 1:
        overall = f"{fin_times[0][0]} 预计 {fin_times[0][1]} 完成；另一组等待GPU/尚未启动，全部完成时间待动态更新"
    else:
        overall = "等待各组实际吞吐数据后动态更新"
    alerts = []
    for a in (st.get("alerts") or [])[-3:]:
        msg_a = str(a.get("msg", a))
        if "process not alive without DONE" in msg_a:
            recovered = all(j.get("status") in ("running", "completed") for j in jobs.values())
            if recovered: continue
        alerts.append(msg_a[:300])
    wda = wd.get("alerts") if isinstance(wd, dict) else None
    if isinstance(wda, list): alerts.extend([str(x)[:300] for x in wda[-3:]])
    elif wda: alerts.append(str(wda)[:300])
    # quick recent numeric anomaly check
    anom = []
    for a in jc.GROUPS:
        rows = blocks[a]["rows"][-5:]
        for r in rows:
            for k in ("actual_episode_reward", "loss_q", "loss_pi", "actor_grad_norm", "critic_grad_norm", "mean_q"):
                v = r.get(k)
                if isinstance(v, (int, float)) and (not math.isfinite(float(v)) or abs(float(v)) > 1e6): anom.append(f"{a} {k}={v}@ep{r.get('episode')}")
    alert_txt = "无" if (not alerts and not anom) else "；".join(alerts + anom)[-900:]
    rec_events = []
    try: rec_events = [ln.strip() for ln in (jc.ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if ln.startswith("## ")]
    except Exception: pass
    L += ["五、整体状态与汇报项", "",
          f"- 当前异常/OOM/NaN/策略退化检查：{alert_txt}",
          f"- 自动检查及恢复情况：RECOVERY_LOG事件条目={len(rec_events)}；watchdog最近心跳={ws.get('time', '—')}；ops心跳stage={(jc.read_json(jc.OPS / 'heartbeat.json', {}) or {}).get('stage', '—')}",
          f"- GitHub推送状态：{json.dumps({'last_stage': push.get('last_stage'), 'last_commit': push.get('last_commit'), 'remote_verified': push.get('remote_verified'), 'time': push.get('time')}, ensure_ascii=False)}",
          f"- 下一阶段计划：继续独立监控/自动恢复DDPG-C与DDPG-D；每组到达2000/4000阶段及6000完成时立即按阶段导出/绘图/报告并推送Stage1/2/3；两组均完成后执行Stage4完整对比与最终报告、Stage5验收与清理",
          f"- 预计全部实验完成时间：{overall}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=1800); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    jc.ensure_dirs()
    while True:
        if (jc.OPS / "STOP_OPS").exists(): break
        try:
            txt = build_report(); now = jc.now_bjt()
            jc.write_text_atomic(LATEST, txt)
            with open(LOG, "a", encoding="utf-8") as f: f.write(f"\n\n<!-- report {now} -->\n" + txt + "\n")
            jc.write_json_atomic(HB, {"pid": os.getpid(), "timestamp": time.time(), "time": now})
            print(txt, flush=True)
        except Exception as e:
            print(f"reporter error: {type(e).__name__}: {e}", flush=True)
        if args.once: break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
