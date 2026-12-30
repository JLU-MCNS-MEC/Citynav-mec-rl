#!/usr/bin/env python3
"""Status/30-min report generator for K12-Joint-B (Route A fresh4000; Route B continue4000->6000)."""
from __future__ import annotations
import argparse, datetime, json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

ALGOS = jc.ALGO_IDS; LABEL = jc.ALGO_LABEL; ROUTE = jc.ROUTE; END = jc.ENDPOINTS; START = jc.STARTS

def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])

def read_hist(aid):
    p = run_dir(aid) / "history.jsonl"; rows = []
    if p.exists():
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.strip():
                    try: rows.append(json.loads(ln))
                    except Exception: continue
    return rows

def wmean(vals):
    v = [float(x) for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None

def window_metrics(rows, W):
    sub = rows[-W:] if rows else []
    if not sub: return {}
    succ = [bool(r.get("success")) for r in sub]
    sr = float(np.mean(succ)) if succ else None
    Ls = [float(r.get("success_single_step_latency_ms")) for r in sub if r.get("success") and r.get("success_single_step_latency_ms") is not None]
    L = float(np.mean(Ls)) if Ls else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if sr is not None and L is not None else None
    latest = sub[-1]
    return {"n": len(sub), "reward_mean": wmean([r.get("episode_reward", r.get("reward")) for r in sub]),
            "reward_std": float(np.std([float(r.get("episode_reward", 0.0)) for r in sub], ddof=1)) if len(sub) > 1 else None,
            "sr": sr, "sr_pct": sr * 100.0 if sr is not None else None, "L_success_ms": L, "sle_train": sle,
            "mean_power_w": wmean([r.get("mean_power_w") for r in sub]),
            "mean_bandwidth_hz": wmean([r.get("mean_bandwidth_hz") for r in sub]),
            "mean_bandwidth_mhz": (wmean([r.get("mean_bandwidth_hz") for r in sub]) / 1e6) if wmean([r.get("mean_bandwidth_hz") for r in sub]) is not None else None,
            "power_sat95": wmean([r.get("power_sat95") for r in sub]), "bandwidth_sat95": wmean([r.get("bandwidth_sat95") for r in sub]),
            "joint_sat95": wmean([r.get("joint_sat95") for r in sub]), "max_node_share": wmean([r.get("max_node_share") for r in sub]),
            "action_entropy": wmean([r.get("action_entropy") for r in sub]),
            "learning_rate": latest.get("learning_rate"), "lr_actor": latest.get("lr_actor"), "lr_critic": latest.get("lr_critic"), "lr_alpha": latest.get("lr_alpha"),
            "epsilon": latest.get("epsilon"), "sac_alpha": latest.get("sac_alpha")}

def speed_recent(aid, rows, samples, now_t, start_ep):
    vals = [(float(s["time"]), int(s["episodes"].get(aid, 0))) for s in samples if "episodes" in s and aid in s["episodes"]]
    vals = [(t, e) for t, e in vals if now_t - t <= 1900]
    if len(vals) >= 2:
        t0, e0 = vals[0]; t1, e1 = vals[-1]
        if t1 - t0 >= 30 and e1 >= e0:
            return (e1 - e0) / ((t1 - t0) / 60.0), f"snapshot_{(t1-t0)/60.0:.1f}min"
    newrows = [r for r in rows if int(r.get("episode", 0)) > start_ep][-100:]
    if newrows:
        ts = [float(r.get("episode_time_sec")) for r in newrows if r.get("episode_time_sec") is not None and float(r["episode_time_sec"]) > 0]
        if ts:
            return 60.0 / float(np.mean(ts)), "estimated_from_recent_episode_time"
    return None, "warming_up"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--report", action="store_true"); ap.add_argument("--trigger", default="manual")
    ap.add_argument("--initial", action="store_true")
    args = ap.parse_args(); jc.ensure_dirs()
    now_iso = jc.now_bjt(); now_t = time.time()
    ops = jc.read_json(jc.OPS / "ops_state.json", {}) or {}; jobs = ops.get("jobs", {}) or {}
    snap = jc.gpu_snapshot()
    hist = {a: read_hist(a) for a in ALGOS}
    # speed samples
    sp_path = jc.MONITOR / "speed_samples.jsonl"; samples = jc.read_jsonl(sp_path)
    eps_now = {a: len(hist[a]) for a in ALGOS}
    if not samples or now_t - float(samples[-1].get("time", 0)) >= 60:
        rec = {"time": now_t, "iso": now_iso, "episodes": eps_now}
        with open(sp_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
        samples.append(rec)
    stats = {}
    for a in ALGOS:
        rows = hist[a]; start_ep = START[a]; end_ep = END[a]; ent = jobs.get(a, {}) or {}
        ep_total = len(rows); new_done = max(0, ep_total - start_ep)
        new_target = end_ep - start_ep
        done = (run_dir(a) / "DONE").exists() and ep_total >= end_ep
        status = "COMPLETED" if done else ent.get("status", "PENDING")
        spd, spd_src = speed_recent(a, rows, samples, now_t, start_ep)
        if done: eta = 0.0
        elif spd and spd > 0: eta = max(0.0, (end_ep - ep_total) / spd)
        else: eta = None
        m100 = window_metrics(rows, 100); m200 = window_metrics(rows, 200); m500 = window_metrics(rows, 500)
        prev100 = window_metrics(rows[:-100], 100) if len(rows) > 100 else {}
        trend = None
        if m100.get("joint_sat95") is not None and prev100.get("joint_sat95") is not None:
            d = m100["joint_sat95"] - prev100["joint_sat95"]
            trend = "increasing" if d > 0.05 else ("decreasing" if d < -0.05 else "stable")
        degrade = bool((m200.get("reward_mean") is not None and prev100.get("reward_mean") is not None and m200["reward_mean"] < prev100["reward_mean"] - 0.05) or
                       (m200.get("sr") is not None and prev100.get("sr") is not None and m200["sr"] < prev100["sr"] - 0.15))
        collapse = bool((m200.get("max_node_share") is not None and m200["max_node_share"] > 0.8) or (m200.get("action_entropy") is not None and m200["action_entropy"] < 0.3))
        lp = Path(ent.get("log_path", "")) if ent.get("log_path") else None
        recent_anom = None
        if status == "RUNNING" and lp and lp.exists():
            try:
                with open(lp, "rb") as f:
                    f.seek(max(0, lp.stat().st_size - 12000)); txt = f.read().decode("utf-8", "replace")
                idx = txt.rfind(" LAUNCH ")
                if idx >= 0: txt = txt[idx:]
                errs = [k for k in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "NaN detected", "nan detected") if k in txt]
                if errs: recent_anom = errs
            except Exception: pass
        eta_time = None
        if eta is not None and eta > 0:
            eta_time = (datetime.datetime.now(jc.BJ) + datetime.timedelta(minutes=float(eta))).strftime("%H:%M")
        stats[a] = {"label": LABEL[a], "route": ROUTE[a], "episode": ep_total, "start_episode": start_ep, "end_episode": end_ep,
                    "new_episodes_completed": new_done, "new_episodes_target": new_target, "progress_pct": 100.0 * new_done / max(new_target, 1),
                    "status": status, "pid": ent.get("pid"), "gpu": ent.get("gpu"), "attempts": ent.get("attempts", 0),
                    "spec_episode": f"{ep_total}/{end_ep}",
                    "m100": m100, "m200": m200, "m500": m500, "speed_ep_per_min": spd, "speed_source": spd_src,
                    "eta_min": eta, "eta_time": eta_time, "saturation_trend": trend, "degradation_flag": degrade, "collapse_flag": collapse,
                    "recent_anomaly": recent_anom,
                    "learning_rate": m200.get("learning_rate"), "lr_actor": m200.get("lr_actor"), "lr_critic": m200.get("lr_critic"), "lr_alpha": m200.get("lr_alpha"),
                    "epsilon": m200.get("epsilon"), "sac_alpha": m200.get("sac_alpha")}
    total_new = sum(v["new_episodes_completed"] for v in stats.values()); target_new = sum(v["new_episodes_target"] for v in stats.values())
    total_merged = sum(v["episode"] for v in stats.values())
    active_total = sum(1 for v in stats.values() if v["status"] == "RUNNING")
    pending = [a for a in ALGOS if stats[a]["status"] in ("PENDING", None)]
    running_etas = [v["eta_min"] for v in stats.values() if v["status"] == "RUNNING" and v["eta_min"] is not None]
    train_eta = max(running_etas) if running_etas else (0.0 if all(stats[a]["status"] == "COMPLETED" for a in ALGOS) else None)
    pending_est = None
    if pending and running_etas:
        wait = min(running_etas); speeds = [stats[a]["speed_ep_per_min"] for a in ALGOS if stats[a]["status"] == "RUNNING" and stats[a]["speed_ep_per_min"]]
        sp_est = float(np.mean(speeds)) if speeds else None
        cum = wait; okp = True
        for pa in pending:
            if sp_est and sp_est > 0: cum += (END[pa] - START[pa]) / sp_est
            else: okp = False
        pending_est = cum if okp else None
    all_train_eta = (max(train_eta or 0.0, pending_est or 0.0) if pending_est is not None else train_eta) if not pending else (pending_est if pending_est is not None else None)
    overall_eta = (all_train_eta + 60.0) if all_train_eta is not None else None
    # GPU own/other
    own_by_gpu = {0: [], 1: [], 2: []}; other_cnt = {0: 0, 1: 0, 2: 0}
    for app in snap.get("apps", []):
        gi = app.get("gpu_index"); pid = app.get("pid"); cmd = app.get("cmdline", "")
        if gi not in own_by_gpu: continue
        if str(ROOT) in cmd and "j_train.py" in cmd:
            aid = None
            for a in ALGOS:
                if f"--algorithm {a}" in cmd: aid = a; break
            own_by_gpu[gi].append({"pid": pid, "algorithm": aid, "used_memory_mib": app.get("used_memory_mib")})
        elif app.get("uid") != __import__("os").getuid():
            other_cnt[gi] += 1
    gpus = [{**g, "own_processes": own_by_gpu.get(g["index"], []), "other_user_process_count": other_cnt.get(g["index"], 0)} for g in snap.get("gpus", [])]
    wd = jc.read_json(jc.OPS / "watchdog_state.json", {}) or {}
    push = jc.read_json(jc.OPS / "push_status.json", {}) or {}
    latest_push = {"stage": push.get("last_stage"), "commit": push.get("last_commit"), "remote_verified": push.get("remote_verified"), "time": push.get("time")} if push.get("last_stage") else None
    rp = ROOT / "RECOVERY_LOG.md"; recovery = rp.read_text(errors="replace").splitlines()[-5:] if rp.exists() else []
    anomalies = [f"{a}:{stats[a]['recent_anomaly']}" for a in ALGOS if stats[a].get("recent_anomaly")] + [f"watchdog:{x}" for x in (wd.get("anomalies") or [])]
    prog = {"time": now_iso, "epoch": now_t, "trigger": args.trigger, "experiment": jc.EXP,
            "new_episodes_completed": total_new, "new_episodes_target": target_new, "new_progress_pct": 100.0 * total_new / max(target_new, 1),
            "merged_total_episodes": total_merged, "active_workers": active_total, "pending_algorithms": pending,
            "algorithms": stats, "gpus": gpus,
            "train_eta_min": all_train_eta, "pending_eta_est_min": pending_est, "overall_eta_min": overall_eta,
            "watchdog": wd, "latest_push": latest_push, "anomalies": anomalies, "recovery_tail": recovery,
            "ops_time": ops.get("time"), "ops_pid": ops.get("pid")}
    jc.write_json_atomic(jc.MONITOR / "progress.json", prog)
    jc.write_json_atomic(jc.MONITOR / "report_state.json", {"time": now_iso, "epoch": now_t, "trigger": args.trigger})
    if args.report or args.initial:
        L = [f"【K12-Joint-B 进展汇报】北京时间：{now_iso}；触发：{args.trigger}；实验：Original Hyperparameter Restoration and Extended Joint Optimization Training", ""]
        L.append(f"一、总体新增进度：{total_new}/{target_new} episodes（{100.0*total_new/max(target_new,1):.2f}%）；合并历史后记录总数={total_merged}/30000；活跃本实验worker={active_total}/6；待资源/待启动：{','.join(LABEL[a] for a in pending) or '无'}；全部训练ETA≈{('%.1fmin' % all_train_eta) if all_train_eta is not None else '动态/待启动后估算'}（按真实近期吞吐动态计算；pending时保守估计并标注）；含基础统计/9组图/报告/GitHub推送整体ETA≈{('%.1fmin' % overall_eta) if overall_eta is not None else '动态'}。")
        L += ["", "二、路线A（恢复原始超参数，fresh Ep0→4000）", "",
              "| 算法 | Episode/4000 | 新增完成 | 状态 | 速度(ep/min) | M100 Reward | M200 Reward | SR(M100%) | 成功单步时延(ms) | SL_Etrain | 当前LR | alpha | 预计完成 |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in ("sac", "ddqn", "dqn"):
            v = stats[a]; m1 = v["m100"]; m2 = v["m200"]
            def f(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
            def p(x): return "—" if x is None else f"{float(x)*100:.2f}%"
            eta = f"{v['eta_min']:.1f}min ({v['eta_time']})" if v['eta_min'] is not None and v['eta_min'] > 0 else ("done" if v['status'] == "COMPLETED" else "等待资源/估算中")
            L.append(f"| {v['label']} | {v['episode']}/4000 | {v['new_episodes_completed']}/4000 | {v['status']} | {('%.2f' % v['speed_ep_per_min']) if v['speed_ep_per_min'] is not None else '—'} | {f(m1.get('reward_mean'))} | {f(m2.get('reward_mean'))} | {p(m1.get('sr'))} | {f(m1.get('L_success_ms'),2)} | {f(m1.get('sle_train'))} | {f(m1.get('learning_rate'),6)} | {f(m1.get('sac_alpha'),6)} | {eta} |")
        L += ["", "三、路线B（K12-Joint-A Ep4000完整续训→6000；新增2000）", "",
              "| 算法 | Episode/6000 | 本次新增/2000 | 状态 | 速度(ep/min) | M100 Reward | M200 Reward | SR(M100%) | 成功单步时延(ms) | SL_Etrain | 当前LR | 预计完成 |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in ("ppo", "ddpg", "td3"):
            v = stats[a]; m1 = v["m100"]; m2 = v["m200"]
            def f(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
            def p(x): return "—" if x is None else f"{float(x)*100:.2f}%"
            eta = f"{v['eta_min']:.1f}min ({v['eta_time']})" if v['eta_min'] is not None and v['eta_min'] > 0 else ("done" if v['status'] == "COMPLETED" else "等待资源/估算中")
            L.append(f"| {v['label']} | {v['episode']}/6000 | {v['new_episodes_completed']}/2000 | {v['status']} | {('%.2f' % v['speed_ep_per_min']) if v['speed_ep_per_min'] is not None else '—'} | {f(m1.get('reward_mean'))} | {f(m2.get('reward_mean'))} | {p(m1.get('sr'))} | {f(m1.get('L_success_ms'),2)} | {f(m1.get('sle_train'))} | {f(m1.get('learning_rate'),6)} | {eta} |")
        L += ["", "四、资源使用、退化与GPU", ""]
        for a in ALGOS:
            v = stats[a]; m2 = v["m200"]
            def f(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
            def p(x): return "—" if x is None else f"{float(x)*100:.2f}%"
            L.append(f"- {v['label']}: M200 Reward={f(m2.get('reward_mean'))}, SR={p(m2.get('sr'))}, L={f(m2.get('L_success_ms'),2)}ms, SLE={f(m2.get('sle_train'))}, MeanP={f(m2.get('mean_power_w'),4)}W, MeanB={f(m2.get('mean_bandwidth_mhz'),3)}MHz, PowerSat95={p(m2.get('power_sat95'))}, BandwidthSat95={p(m2.get('bandwidth_sat95'))}, JointSat95={p(m2.get('joint_sat95'))}, MaxNodeShare={f(m2.get('max_node_share'),3)}, ActionEntropy={f(m2.get('action_entropy'),3)}, 饱和趋势={v['saturation_trend'] or '—'}, 退化告警={v['degradation_flag']}, 坍塌告警={v['collapse_flag']}")
        for g in gpus:
            own = ", ".join([f"{p['algorithm']}(pid{p['pid']},{p['used_memory_mib']}MiB)" for p in g["own_processes"]]) or "无"
            L.append(f"- GPU{g['index']}: util={g.get('util_pct')}% mem_used={g.get('mem_used_mib')}/{g.get('mem_total_mib')}MiB free={g.get('mem_free_mib')}MiB temp={g.get('temp_c')}°C power={g.get('power_w')}W；本实验进程: {own}；其他用户进程数={g.get('other_user_process_count')}（未触碰）")
        L += ["", "五、异常、恢复、watchdog与GitHub", "",
              f"- 当前异常/告警：{anomalies if anomalies else '无'}；watchdog time={wd.get('time')}, n_failed={wd.get('n_failed')}, repairs={wd.get('repairs')}；ops updated={ops.get('time')}",
              f"- 已完成算法：{', '.join(LABEL[a] for a in ALGOS if stats[a]['status']=='COMPLETED') or '无'}",
              f"- 最新GitHub提交：{latest_push if latest_push else '暂无'}",
              "- 最近恢复记录："] + ([f"  - {x}" for x in recovery[-3:]] if recovery else ["  - 无"])
        jc.write_text_atomic(jc.MONITOR / "latest.md", "\n".join(L) + "\n")
    print(json.dumps({"ok": True, "time": now_iso, "new_completed": total_new, "new_target": target_new, "new_pct": 100.0*total_new/max(target_new,1),
                      "merged_total": total_merged, "active": active_total, "pending": pending, "train_eta_min": all_train_eta, "overall_eta_min": overall_eta,
                      "algos": {a: {"ep": stats[a]["episode"], "new": stats[a]["new_episodes_completed"], "status": stats[a]["status"], "speed": stats[a]["speed_ep_per_min"], "eta": stats[a]["eta_min"], "lr": stats[a]["learning_rate"]} for a in ALGOS}}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
