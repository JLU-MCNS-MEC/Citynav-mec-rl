#!/usr/bin/env python3
"""Status and 30-minute report generator for K12-Joint-A (no restart/intervention)."""
from __future__ import annotations
import argparse, csv, json, math, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

ALGOS = jc.ALGO_IDS
LABEL = jc.ALGO_LABEL
TARGET = int(jc.TARGET_EPISODES)
TOTAL_TARGET = int(jc.TARGET_TOTAL_EPISODES)

def run_dir(aid):
    return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])

def read_hist(aid, limit=None):
    p = run_dir(aid) / "history.jsonl"
    rows = []
    if not p.exists(): return rows
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    return rows[-limit:] if limit else rows

def wmean(vals):
    vals = [float(v) for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None

def window_metrics(rows, W):
    sub = rows[-W:] if len(rows) >= 1 else []
    if not sub: return {}
    succ = [bool(r.get("success")) for r in sub]
    sr = float(np.mean(succ)) if succ else None
    lats = [float(r["success_single_step_latency_ms"]) for r in sub
            if r.get("success") and r.get("success_single_step_latency_ms") is not None]
    L = float(np.mean(lats)) if lats else None
    sle = (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None
    return {
        "n": len(sub), "avg_reward": wmean([r.get("episode_reward", r.get("reward")) for r in sub]),
        "sr": sr, "sr_pct": sr * 100.0 if sr is not None else None,
        "L_success_ms": L, "sle_train": sle,
        "mean_power_w": wmean([r.get("mean_power_w") for r in sub]),
        "mean_bandwidth_hz": wmean([r.get("mean_bandwidth_hz") for r in sub]),
        "mean_bandwidth_mhz": (wmean([r.get("mean_bandwidth_hz") for r in sub]) / 1e6) if wmean([r.get("mean_bandwidth_hz") for r in sub]) is not None else None,
        "power_sat95": wmean([r.get("power_sat95") for r in sub]),
        "bandwidth_sat95": wmean([r.get("bandwidth_sat95") for r in sub]),
        "joint_sat95": wmean([r.get("joint_sat95") for r in sub]),
        "max_node_share": wmean([r.get("max_node_share") for r in sub]),
        "action_entropy": wmean([r.get("action_entropy") for r in sub]),
        "mean_uplink_latency_ms": wmean([r.get("mean_uplink_latency_ms") for r in sub]),
        "mean_total_service_energy_j": wmean([r.get("mean_total_service_energy_j") for r in sub]),
        "resource_constraint_active_ratio": wmean([r.get("resource_constraint_active_ratio") for r in sub]),
        "projection_flag_ratio": wmean([r.get("projection_flag_ratio") for r in sub]),
    }

def speed_30min(aid, samples, rows):
    # recent snapshot-based speed over <=30min
    vals = [(float(s["time"]), int(s["episodes"].get(aid, 0))) for s in samples if "episodes" in s and aid in s["episodes"]]
    now = time.time()
    vals = [(t, e) for t, e in vals if now - t <= 1900]
    if len(vals) >= 2:
        t0, e0 = vals[0]; t1, e1 = vals[-1]
        if t1 - t0 >= 30 and e1 >= e0:
            return (e1 - e0) / ((t1 - t0) / 60.0), f"snapshot_{(t1 - t0) / 60.0:.1f}min"
    # fallback recent episode wall times
    if rows:
        sub = rows[-100:]
        ts = [float(r.get("episode_time_sec")) for r in sub if r.get("episode_time_sec") is not None and float(r["episode_time_sec"]) > 0]
        if ts:
            mean_s = float(np.mean(ts))
            if mean_s > 0:
                return 60.0 / mean_s, "estimated_from_recent_episode_time"
    return None, "warming_up"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    jc.ensure_dirs()
    now_iso = jc.now_bjt(); now_t = time.time()
    ops = jc.read_json(jc.OPS / "ops_state.json", {}) or {}
    jobs = ops.get("jobs", {}) or {}
    snap = jc.gpu_snapshot()
    # speed samples
    sp_path = jc.MONITOR / "speed_samples.jsonl"
    samples = jc.read_jsonl(sp_path)
    eps_now = {}
    hist_map = {}
    for aid in ALGOS:
        rows = read_hist(aid)
        hist_map[aid] = rows
        eps_now[aid] = len(rows)
    if not samples or now_t - float(samples[-1].get("time", 0)) >= 60:
        rec = {"time": now_t, "iso": now_iso, "episodes": eps_now}
        with open(sp_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
        samples.append(rec)
    alg_stats = {}
    for aid in ALGOS:
        rows = hist_map[aid]
        m100 = window_metrics(rows, 100); m200 = window_metrics(rows, 200)
        # last500 metrics for milestone
        m500 = window_metrics(rows, 500)
        spd, spd_src = speed_30min(aid, samples, rows)
        ep = len(rows)
        done = (run_dir(aid) / "DONE").exists() and ep >= TARGET
        if done: eta = 0.0
        elif spd and spd > 0: eta = max(0.0, (TARGET - ep) / spd)
        else: eta = None
        # saturation / collapse trend from last100 vs previous100
        prev100 = window_metrics(rows[:-100][-100:], 100) if len(rows) > 100 else {}
        sat_trend = None
        if m100.get("joint_sat95") is not None and prev100.get("joint_sat95") is not None:
            d = m100["joint_sat95"] - prev100["joint_sat95"]
            sat_trend = "increasing" if d > 0.05 else ("decreasing" if d < -0.05 else "stable")
        collapse_flag = bool((m200.get("max_node_share") is not None and m200["max_node_share"] > 0.8) or
                             (m200.get("action_entropy") is not None and m200["action_entropy"] < 0.3))
        ent = jobs.get(aid, {}) or {}
        alg_stats[aid] = {
            "label": LABEL[aid], "episode": ep, "episodes": TARGET, "progress_pct": ep / max(TARGET, 1) * 100.0,
            "status": ent.get("status", "PENDING"), "pid": ent.get("pid"), "gpu": ent.get("gpu"),
            "attempts": ent.get("attempts", 0),
            "m100": m100, "m200": m200, "m500": m500,
            "speed_ep_per_min": spd, "speed_source": spd_src,
            "eta_min": eta, "eta_time": (__import__("datetime").datetime.now(jc.BJ).strftime("%H:%M") if False else (lambda d: (d + __import__("datetime").timedelta(minutes=float(eta))).strftime("%H:%M"))(__import__("datetime").datetime.now(jc.BJ))) if eta is not None and eta > 0 else ("done" if done else None),
            "saturation_trend": sat_trend, "collapse_flag": collapse_flag,
            "recent_anomaly": None,
        }
        # scan tail of own job log for new fatal strings
        lp = Path(ent.get("log_path", "")) if ent.get("log_path") else None
        if ent.get("status") == "RUNNING" and lp and lp.exists():
            try:
                with open(lp, "rb") as f:
                    f.seek(max(0, lp.stat().st_size - 12000)); txt = f.read().decode("utf-8", "replace")
                idx = txt.rfind(" LAUNCH ")
                if idx >= 0: txt = txt[idx:]
                errs = [k for k in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "NaN detected", "nan detected") if k in txt]
                if errs: alg_stats[aid]["recent_anomaly"] = errs
            except Exception: pass
    total_ep = sum(v["episode"] for v in alg_stats.values())
    total_pct = total_ep / max(TOTAL_TARGET, 1) * 100.0
    active_total = sum(1 for v in alg_stats.values() if v["status"] == "RUNNING")
    # dynamic ETA: running from real recent throughput; pending jobs cannot start until GPU resource frees.
    running_etas = [v["eta_min"] for v in alg_stats.values() if v["status"] == "RUNNING" and v["eta_min"] is not None]
    pending_algos = [a for a in ALGOS if alg_stats[a]["status"] in ("PENDING", None)]
    train_eta = max(running_etas) if running_etas else None
    # Conservative pending estimate: earliest slot releases when the fastest currently-running own worker finishes
    # (or all remaining running finish if multiple pending). Pending job duration uses the closest sibling's measured
    # speed (ddpg for td3, ddqn for dqn); label explicitly as dynamic estimate, None if unavailable.
    pending_detail = {}
    pending_finish_est = None
    if pending_algos and running_etas:
        slot_wait = min(running_etas)
        cum = slot_wait
        # estimate each pending sequentially for a conservative total; prefer sibling measured throughput
        for pa in pending_algos:
            sib = "ddqn" if pa == "dqn" else ("ddpg" if pa == "td3" else None)
            spd_est = alg_stats.get(sib, {}).get("speed_ep_per_min") if sib else None
            src = f"estimated_from_{sib}_recent_speed" if spd_est else "unknown_until_started"
            dur = (float(TARGET) / spd_est) if spd_est and spd_est > 0 else None
            est_finish = (cum + dur) if dur is not None else None
            pending_detail[pa] = {"wait_for_slot_min_assumption": slot_wait, "est_wait_min_conservative": cum,
                                  "est_duration_min": dur, "est_finish_min_after_now": est_finish,
                                  "eta_source": src,
                                  "note": "dynamic conservative estimate assuming a slot frees when fastest running worker finishes (or earlier if other-user GPU memory frees); not a guarantee"}
            if dur is not None: cum += dur; pending_finish_est = max(pending_finish_est or 0.0, cum)
            else: pending_finish_est = None
    # if no pending, overall = train max; if pending with estimate use max(running_eta, pending finish)
    if pending_algos:
        train_eta_total = max(train_eta or 0.0, pending_finish_est or 0.0) if pending_finish_est is not None else None
    else:
        train_eta_total = train_eta
    overall_eta = (train_eta_total + 90.0) if train_eta_total is not None else None
    # GPU own processes from apps cmdline
    own_by_gpu = {0: [], 1: [], 2: []}; other_cnt = {0: 0, 1: 0, 2: 0}
    for app in snap.get("apps", []):
        gi = app.get("gpu_index"); pid = app.get("pid"); cmd = app.get("cmdline", "")
        if gi not in own_by_gpu: continue
        if str(ROOT) in cmd and "j_train.py" in cmd:
            aid = None
            for a in ALGOS:
                if f"--algorithm {a}" in cmd: aid = a; break
            own_by_gpu[gi].append({"pid": pid, "algorithm": aid, "used_memory_mib": app.get("used_memory_mib"), "cmd": cmd[:180]})
        elif app.get("uid") != __import__("os").getuid():
            other_cnt[gi] += 1
    gpus = []
    for g in snap.get("gpus", []):
        gi = g["index"]
        gpus.append({**g, "own_processes": own_by_gpu.get(gi, []), "other_user_process_count": other_cnt.get(gi, 0)})
    # watchdog / push / recovery
    wd = jc.read_json(jc.OPS / "watchdog_state.json", {}) or {}
    push = jc.read_json(jc.OPS / "push_status.json", {}) or {}
    stages = push.get("stages", {}) or {}
    latest_push = None
    if push.get("last_stage"): latest_push = {"stage": push.get("last_stage"), "commit": push.get("last_commit"), "remote_verified": push.get("remote_verified"), "time": push.get("time")}
    elif stages:
        k = max(stages, key=lambda x: stages[x].get("time", "")); latest_push = {"stage": k, **stages[k]}
    recovery = []
    rp = jc.ROOT / "RECOVERY_LOG.md"
    if rp.exists(): recovery = rp.read_text(errors="replace").splitlines()[-5:]
    # stage inference
    if all(alg_stats[a]["status"] == "COMPLETED" for a in ALGOS):
        stage = "formal_training_complete"
    elif any(alg_stats[a]["status"] == "RUNNING" for a in ALGOS):
        stage = "Stage2/3 formal training running"
    else:
        stage = "startup_pending"
    anomalies = []
    for a in ALGOS:
        if alg_stats[a].get("recent_anomaly"): anomalies.append(f"{a}:{alg_stats[a]['recent_anomaly']}")
    if wd.get("anomalies"): anomalies += [f"watchdog:{x}" for x in wd.get("anomalies", [])]
    prog = {
        "time": now_iso, "epoch": now_t, "trigger": args.trigger, "stage": stage,
        "total_episodes": total_ep, "target_episodes": TOTAL_TARGET, "overall_pct": total_pct, "target_per_algorithm": TARGET,
        "active_workers": active_total, "algorithms": alg_stats, "gpus": gpus,
        "train_eta_min": train_eta, "train_eta_total_min": train_eta_total, "overall_eta_min": overall_eta,
        "pending_algorithms": pending_algos, "pending_eta_estimation": pending_detail,
        "watchdog": wd, "latest_push": latest_push,
        "anomalies": anomalies, "recovery_tail": recovery,
        "ops_time": ops.get("time"), "ops_pid": ops.get("pid"),
    }
    jc.write_json_atomic(jc.MONITOR / "progress.json", prog)
    jc.write_json_atomic(jc.MONITOR / "report_state.json", {"time": now_iso, "epoch": now_t, "trigger": args.trigger})
    if args.report:
        L = [f"【K12-Joint-A 进展汇报】北京时间：{now_iso}；触发：{args.trigger}；当前阶段：{stage}", ""]
        L.append(f"一、总体进度：{total_ep}/{TOTAL_TARGET} episodes（{total_pct:.2f}%）；活跃worker={active_total}/6；待资源算法：{','.join(pending_algos) or '无'}；全部训练ETA≈{('%.1fmin' % train_eta_total) if train_eta_total is not None else '动态/待资源启动后估算'}（运行中按最近真实吞吐；待资源任务按同族算法实测吞吐+最快worker释放槽位假设保守估计，启动后改用实测）；含后续分析/绘图/审计/GitHub推送整体ETA≈{('%.1fmin' % overall_eta) if overall_eta is not None else '动态'}。")
        if pending_detail:
            L.append("- 待资源任务动态ETA说明：" + "；".join([f"{LABEL[pa]}: 保守等槽位≈{d['est_wait_min_conservative']:.1f}min + 预计自身≈{('%.1fmin' % d['est_duration_min']) if d['est_duration_min'] is not None else '待启动实测'}（来源：{d['eta_source']}）" for pa, d in pending_detail.items()]))
        L += ["", "二、六算法进度（M100/M200为严格最近100/200 episode窗口）", "",
              f"| 算法 | Episode/{TARGET} | 状态 | 最近30min速度(ep/min) | M100 Reward | M200 Reward | M100 SR | M100 成功单步时延(ms) | M100 SLE_train | 平均功率(W) | 平均带宽(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | 最大节点占比 | 动作熵 | 饱和趋势 | 坍塌风险 | 算法ETA |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|"]
        for a in ALGOS:
            v = alg_stats[a]; m1 = v["m100"]; m2 = v["m200"]
            def f(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
            def p(x): return "—" if x is None else f"{float(x)*100:.2f}%"
            eta = f"{v['eta_min']:.1f}min ({v['eta_time']})" if v['eta_min'] is not None and v['eta_min'] > 0 else ("done" if v['episode'] >= TARGET else "等待资源/估算中")
            L.append(f"| {v['label']} | {v['episode']}/{TARGET} | {v['status']} | {('%.2f' % v['speed_ep_per_min']) if v['speed_ep_per_min'] is not None else '—'}({v['speed_source']}) | {f(m1.get('avg_reward'))} | {f(m2.get('avg_reward'))} | {p(m1.get('sr'))} | {f(m1.get('L_success_ms'),2)} | {f(m1.get('sle_train'))} | {f(m1.get('mean_power_w'),4)} | {f(m1.get('mean_bandwidth_mhz'),3)} | {p(m1.get('power_sat95'))} | {p(m1.get('bandwidth_sat95'))} | {p(m1.get('joint_sat95'))} | {f(m1.get('max_node_share'),3)} | {f(m1.get('action_entropy'),3)} | {v['saturation_trend'] or '—'} | {'YES' if v['collapse_flag'] else 'no'} | {eta} |")
        L += ["", "各算法M200完整指标（奖励/SR/成功单步时延/SLE/平均功率/平均带宽/PowerSat95/BandwidthSat95/JointSat95/最大节点占比/动作熵）：", ""]
        for a in ALGOS:
            v = alg_stats[a]; m2 = v["m200"]
            def f2(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
            def p2(x): return "—" if x is None else f"{float(x)*100:.2f}%"
            L.append(f"- {v['label']}: Reward={f2(m2.get('avg_reward'))}, SR={p2(m2.get('sr'))}, L={f2(m2.get('L_success_ms'),2)}ms, SLE={f2(m2.get('sle_train'))}, MeanP={f2(m2.get('mean_power_w'),4)}W, MeanB={f2(m2.get('mean_bandwidth_mhz'),3)}MHz, PowerSat95={p2(m2.get('power_sat95'))}, BandwidthSat95={p2(m2.get('bandwidth_sat95'))}, JointSat95={p2(m2.get('joint_sat95'))}, MaxNodeShare={f2(m2.get('max_node_share'),3)}, ActionEntropy={f2(m2.get('action_entropy'),3)}（M200 n={m2.get('n')}）")
        L += ["", "三、资源与GPU实时状态", ""]
        for g in gpus:
            own = ", ".join([f"{p['algorithm']}(pid{p['pid']}, {p['used_memory_mib']}MiB)" if p.get('used_memory_mib') is not None else f"{p['algorithm']}(pid{p['pid']})" for p in g["own_processes"]]) or "无"
            L.append(f"- GPU{g['index']}: util={g.get('util_pct')}% mem_used={g.get('mem_used_mib')}/{g.get('mem_total_mib')}MiB free={g.get('mem_free_mib')}MiB temp={g.get('temp_c')}°C power={g.get('power_w')}W；本实验进程: {own}；其他用户进程数={g.get('other_user_process_count')}（未触碰）")
        L += ["", "四、饱和/退化趋势判断", ""]
        for a in ALGOS:
            v = alg_stats[a]; m1 = v["m100"]; m2 = v["m200"]
            sat = "资源上限饱和趋势：" + (v["saturation_trend"] or "样本不足")
            if m1.get("joint_sat95") is not None:
                sat += f"（M100 PowerSat95={m1.get('power_sat95',0)*100:.1f}%, BandwidthSat95={m1.get('bandwidth_sat95',0)*100:.1f}%, JointSat95={m1.get('joint_sat95',0)*100:.1f}%）；需结合projection_flag/可行下界压缩率区分被动约束与主动选择"
            cap = f"动作集中：M200 max_node_share={m2.get('max_node_share')}, entropy={m2.get('action_entropy')}, collapse_flag={v['collapse_flag']}"
            L.append(f"- {v['label']}: {sat}; {cap}")
        L += ["", "五、阶段与ETA", "",
              f"- 当前阶段：{stage}；总进度 {total_ep}/{TOTAL_TARGET}（{total_pct:.2f}%，目标每算法{TARGET}）。",
              f"- 预计训练完成：{('约 %.1f 分钟（动态，运行任务按近期真实吞吐；待资源任务按上述保守假设估计）' % train_eta_total) if train_eta_total is not None else '待全部/更多worker获得资源并产生稳定吞吐后估算'}。",
              f"- 整体ETA（含Stage4诊断、Figures1-10、最终报告/验收、GitHub推送远端验证）：{('约 %.1f 分钟' % overall_eta) if overall_eta is not None else '动态'}。",
              "- 资源等待说明：调度器每10秒重查GPU空闲显存/槽位；仅在本实验槽位<2/GPU且空闲显存达安全阈值时启动；不抢占/不触碰其他用户。"]
        L += ["", "六、异常、恢复、watchdog、ops、GitHub", ""]
        L.append(f"- ops: pid={prog.get('ops_pid')}, updated={prog.get('ops_time')}; watchdog: time={wd.get('time')}, n_failed={wd.get('n_failed')}, anomalies={wd.get('anomalies')}, repairs={wd.get('repairs')}")
        L.append(f"- 最新GitHub推送: {latest_push if latest_push else '暂无'}")
        if anomalies: L.append(f"- 当前异常/告警（未修复前如实列出）: {anomalies[:10]}")
        else: L.append("- 当前无新增算法/OOM/NaN异常报告。")
        if recovery: L += ["- 最近恢复记录："] + [f"  - {x}" for x in recovery[-3:]]
        jc.write_text_atomic(jc.MONITOR / "latest.md", "\n".join(L) + "\n")
    if args.report:
        print(json.dumps({"ok": True, "time": now_iso, "total_episodes": total_ep, "overall_pct": total_pct,
                          "active_workers": active_total, "pending": pending_algos,
                          "train_eta_min": train_eta, "train_eta_total_min": train_eta_total,
                          "overall_eta_min": overall_eta, "report": str(jc.MONITOR / "latest.md")}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
