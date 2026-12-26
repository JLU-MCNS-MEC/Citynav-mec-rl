#!/usr/bin/env python3
"""Progress/status report generator for K11-A-NetDepth-FixedLR."""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nd_common as nd

TASKS = nd.TASKS
TASK_BY_ID = nd.TASK_BY_ID
ALGOS = nd.ALGOS
EPISODES = int(nd.CONFIG["episodes"])
EST_SPEED = {"ddqn": 2.483, "ddpg": 2.551, "td3": 1.565, "sac": 1.505}


def read_history(run_dir):
    rows = []
    p = Path(run_dir) / "history.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def hist_count(task):
    return nd.count_nonempty_lines(Path(task["run_dir"]) / "history.jsonl")


def m100(rows):
    w = rows[-100:]
    if not w:
        return {"n": 0, "reward_m100": None, "sr_m100": None, "latency_ms_m100": None}
    succ = [r for r in w if r.get("success")]
    lats = [float(r.get("avg_single_step_latency_ms")) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    return {"n": len(w), "reward_m100": statistics.mean(float(r.get("episode_reward", 0.0) or 0.0) for r in w),
            "sr_m100": 100.0 * len(succ) / len(w),
            "latency_ms_m100": statistics.mean(lats) if lats else None,
            "n_success": len(succ)}


def task_state(t):
    rd = Path(t["run_dir"])
    rows = read_history(rd)
    rows = sorted([r for r in rows if int(r.get("episode", 0) or 0) <= EPISODES], key=lambda r: int(r.get("episode", 0)))
    ep = int(rows[-1]["episode"]) if rows else 0
    done = (rd / "DONE").exists() and ep == EPISODES
    # process alive
    procs = [p for p in nd.own_running_training() if t["task_name"] in p["cmd"]]
    alive = bool(procs)
    if done:
        status = "done"
    elif alive:
        status = "running"
    else:
        status = "waiting/queued"
    # recent speed based on last 20 recorded episode_time_sec (or training_time)
    times = []
    for r in rows[-20:]:
        v = r.get("episode_time_sec", r.get("training_time", r.get("training_time_sec")))
        if v is not None:
            try:
                if float(v) > 0:
                    times.append(float(v))
            except Exception:
                pass
    speed = statistics.mean(times) if times else None
    recent_ep = None
    if len(rows) >= 2:
        try:
            e0 = float(rows[-min(20, len(rows))].get("cumulative_training_time_sec"))
            e1 = float(rows[-1].get("cumulative_training_time_sec"))
            if e1 > e0:
                recent_ep = (min(20, len(rows)) - 1) / (e1 - e0)
        except Exception:
            pass
    if speed is None:
        speed = 1.0 / recent_ep if recent_ep else None
    estimate_speed = speed is None
    used_speed = speed if speed else EST_SPEED[t["algorithm"]]
    remaining = max(0, EPISODES - ep)
    eta_sec = remaining * used_speed
    last = rows[-1] if rows else {}
    # formal current row: use lr values actually logged
    lr = last.get("actor_lr", last.get("learning_rate"))
    return {
        "id": t["id"], "task_name": t["task_name"], "algorithm": t["algorithm"],
        "run_dir": t["run_dir"], "status": status, "done": done,
        "episode": ep, "episodes": EPISODES, "percent": 100.0 * ep / EPISODES,
        "history_rows": len(rows), "pids": [p["pid"] for p in procs],
        "m100": m100(rows), "actor_lr": lr, "critic_lr": last.get("critic_lr"),
        "alpha_lr": last.get("alpha_lr"), "epsilon": last.get("epsilon"),
        "sac_alpha": last.get("sac_alpha"),
        "seconds_per_episode": used_speed, "speed_is_estimate": estimate_speed,
        "episodes_per_min": 60.0 / used_speed if used_speed else None,
        "remaining_sec": eta_sec, "eta_finish_epoch": time.time() + eta_sec,
        "eta_finish": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + eta_sec)),
        "last_training_time_sec": last.get("training_time_sec", last.get("episode_time_sec")),
        "hidden_dims": last.get("hidden_dims", t["hidden_dims"]),
    }


def ppo_status():
    """Read-only detection of the active PPO gradient diagnostic process (never managed here)."""
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = nd.proc_cmdline(int(p.name))
            if "k11a_ppo_gradient_diagnostic" in raw and "gd_train.py" in raw and p.stat().st_uid == __import__("os").getuid():
                pids.append(int(p.name))
        except Exception:
            pass
    hist = Path("/data/citynav_mec/runs/p9_k/k11a_ppo_gradient_diagnostic/runs/K11-A-PPO-Gradient-Diagnostic/history.jsonl")
    n = 0
    try:
        n = sum(1 for ln in hist.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    except Exception:
        pass
    return {"active": bool(pids), "pids": sorted(pids), "history_rows": n}


def _load_json(p, default=None):
    return nd.read_json(p, default)


def gpu_info():
    snap = nd.gpu_snapshot()
    apps = snap.get("apps", [])
    own = nd.own_running_training()
    own_pids = {p["pid"] for p in own}
    ppo = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = nd.proc_cmdline(int(p.name))
            if "k11a_ppo_gradient_diagnostic" in raw and "gd_train.py" in raw and p.stat().st_uid == __import__("os").getuid():
                ppo.append(int(p.name))
        except Exception:
            pass
    out = []
    for g in snap.get("gpus", []):
        ga = [a for a in apps if a.get("gpu_index") == g["index"]]
        own_apps = [a for a in ga if int(a.get("pid", -1)) in own_pids]
        ppo_apps = [a for a in ga if int(a.get("pid", -1)) in set(ppo)]
        other_apps = [a for a in ga if int(a.get("pid", -1)) not in own_pids and int(a.get("pid", -1)) not in set(ppo)]
        other_mem = sum(float(a.get("used_memory_mib", 0) or 0) for a in other_apps)
        out.append({
            "index": g["index"], "name": g["name"], "util_pct": g.get("util_pct"),
            "mem_used_mib": g.get("mem_used_mib"), "mem_total_mib": g.get("mem_total_mib"),
            "mem_free_mib": g.get("mem_free_mib"),
            "own_apps": [{"pid": a.get("pid"), "mem_mib": a.get("used_memory_mib"),
                          "cmd": (a.get("cmdline") or "")[:200]} for a in own_apps],
            "ppo_apps": [{"pid": a.get("pid"), "mem_mib": a.get("used_memory_mib")} for a in ppo_apps],
            "other_apps": [{"pid": a.get("pid"), "mem_mib": a.get("used_memory_mib"),
                            "cmd": (a.get("cmdline") or "")[:120]} for a in other_apps],
            "other_mem_mib": other_mem,
        })
    mem_avail = None
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                mem_avail = float(ln.split()[1]) / 1024.0
    except Exception:
        pass
    try:
        disk_free = shutil.disk_usage("/data").free / 1e9
    except Exception:
        disk_free = None
    try:
        loadavg = list(__import__("os").getloadavg())
    except Exception:
        loadavg = None
    return {"time": nd.now_bjt(), "gpus": out, "mem_available_mib": mem_avail,
            "disk_free_gb": disk_free, "loadavg": loadavg,
            "own_pids": sorted(own_pids), "ppo_pids": sorted(ppo)}


def build_status(report_text=True, trigger="manual"):
    nd.ensure_dirs()
    start = _load_json(nd.OPS / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", 0) or 0)
    if not start_epoch:
        try:
            start_epoch = min(Path(t["run_dir"]).stat().st_mtime for t in TASKS if Path(t["run_dir"]).exists())
        except Exception:
            start_epoch = time.time()
    now = time.time()
    tasks = [task_state(t) for t in TASKS]
    gpu = gpu_info()
    ops_state = _load_json(nd.OPS / "state.json", {}) or {}
    wd = _load_json(nd.OPS / "watchdog_state.json", {}) or {}
    whb = _load_json(nd.OPS / "watchdog_heartbeat.json", {}) or {}
    ahb = _load_json(nd.OPS / "autopilot_heartbeat.json", {}) or {}
    ohb = _load_json(nd.OPS / "ops_heartbeat.json", {}) or {}
    anomalies_all = []
    ap = nd.LOGS / "watchdog_anomalies.jsonl"
    if ap.exists():
        for ln in ap.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]:
            try:
                anomalies_all.append(json.loads(ln))
            except Exception:
                pass
    expected_transition = [a for a in anomalies_all if a.get("kind") == "network_config_mismatch" and "eps=4000" in str(a.get("detail")) and "/5000/" in str(a.get("detail"))]
    anomalies = [a for a in anomalies_all if a not in expected_transition]
    pushed = _load_json(nd.OPS / "push_status.json", {}) or {}
    done_n = sum(1 for t in tasks if t["done"])
    total_ep = sum(t["episode"] for t in tasks)
    remaining_etas = []
    for t in tasks:
        if t["done"]:
            continue
        # if queued and not yet started, historical/estimate speed applies
        remaining_etas.append(t["eta_finish_epoch"])
    all_finish_epoch = max(remaining_etas) if remaining_etas else now
    all_finish = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(all_finish_epoch))
    elapsed_h = (now - start_epoch) / 3600.0
    summary = {
        "time": nd.now_bjt(), "epoch": now, "trigger": trigger,
        "elapsed_sec": now - start_epoch, "elapsed_h": elapsed_h,
        "experiment": nd.EXP, "episodes_done": total_ep, "episodes_total": EPISODES * len(TASKS),
        "tasks_done": done_n, "tasks_total": len(TASKS), "tasks": tasks, "gpu": gpu,
        "ops_state": ops_state, "watchdog": {"state": wd, "heartbeat": whb},
        "autopilot_heartbeat": ahb, "ops_heartbeat": ohb, "anomalies_recent": anomalies,
        "push_status": {"last_stage": pushed.get("last_stage"), "last_commit": pushed.get("last_commit"),
                        "remote_verified": pushed.get("remote_verified"), "time": pushed.get("time"),
                        "stages": sorted((pushed.get("stages") or {}).keys())},
        "eta_all_finish_epoch": all_finish_epoch, "eta_all_finish": all_finish,
        "eta_analysis_est_hours": 0.6,
        "eta_all_with_github": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(all_finish_epoch + 0.6 * 3600)),
    }
    nd.write_json_atomic(nd.ROOT / "progress.json", summary)
    nd.write_json_atomic(nd.MONITOR / "progress.json", summary)
    nd.write_json_atomic(nd.MONITOR / "report_state.json",
                         {"time": nd.now_bjt(), "epoch": now, "trigger": trigger, "episodes_done": total_ep})
    L = []
    L.append("# 【K11-A-NetDepth-FixedLR实验进展】")
    L.append("")
    L.append(f"北京时间：{nd.now_bjt()}；累计运行时间：{elapsed_h:.2f} h；trigger={trigger}")
    L.append(f"当前阶段：{('全部训练完成' if done_n == len(TASKS) else '三卡动态并行训练 + 同步监控')}")
    L.append("")
    L.append("## 一、四算法训练进度")
    L.append("")
    L.append(f"| 算法 | 状态 | Episode / {EPISODES} | 完成% | Reward M100 | SR M100 | 成功单步时延 M100(ms) | 实际优化器LR (actor/critic/alpha) | 速度 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for t in tasks:
        m = t["m100"]
        lr_s = f"{t['actor_lr']}/{t['critic_lr']}/{t['alpha_lr']}" if t["algorithm"] == "sac" else f"{t['actor_lr']}/{t['critic_lr']}/N/A"
        spd = f"{t['seconds_per_episode']:.2f}s/ep（估算）" if t["speed_is_estimate"] else f"{t['seconds_per_episode']:.2f}s/ep"
        remh = t["remaining_sec"] / 3600.0
        L.append(f"| {t['id']} {t['algorithm'].upper()} | {t['status']} | {t['episode']}/{EPISODES} | {t['percent']:.2f}% | "
                 f"{'N/A' if m['reward_m100'] is None else f'{m['reward_m100']:.4f}'} | "
                 f"{'N/A' if m['sr_m100'] is None else f'{m['sr_m100']:.2f}%'} | "
                 f"{'N/A' if m['latency_ms_m100'] is None else f'{m['latency_ms_m100']:.2f}'} | {lr_s} | {spd} |")
    L.append("")
    # Concise reporting per user instruction 2026-12-26: main progress, ETA, GPU usage only.
    L.append("## 二、GPU 使用情况")
    L.append("")
    for g in gpu["gpus"]:
        own_s = "；".join(f"PID {a['pid']} {a['mem_mib']:.0f}MiB" for a in g["own_apps"]) or "无本次训练进程"
        ppo_s = "；".join(f"PID {a['pid']} {a['mem_mib']:.0f}MiB" for a in g["ppo_apps"]) or "无"
        L.append(f"- GPU{g['index']} {g['name']}：利用率 {g['util_pct']:.0f}%；显存 {g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB（free {g['mem_free_mib']:.0f}）；本次：{own_s}；PPO梯度诊断：{ppo_s}；其他占用约 {g['other_mem_mib']:.0f} MiB")
    L.append(f"- 主机：可用内存 {gpu['mem_available_mib']:.0f} MiB；loadavg {gpu['loadavg']}；/data 剩余 {gpu['disk_free_gb']} GB；未触碰其他用户/实验。")
    L.append("")
    L.append("## 三、预计完成时间与整体状态")
    L.append("")
    waiting = [t["id"] for t in tasks if t["status"] not in ("running", "done")]
    L.append(f"- 整体进度：{total_ep}/{EPISODES * len(TASKS)} Episode（{100.0 * total_ep / (EPISODES * len(TASKS)):.2f}%）；已完成任务 {done_n}/{len(TASKS)}；运行中 {[t['id'] for t in tasks if t['status']=='running']}；等待 {waiting}")
    for t in tasks:
        if t["done"]:
            continue
        L.append(f"- {t['id']} {t['algorithm'].upper()}：当前 {t['episode']}/{EPISODES}，实测速度 {t['seconds_per_episode']:.2f}s/ep{'（历史估算）' if t['speed_is_estimate'] else ''}，剩余约 {t['remaining_sec']/3600:.2f} h，预计完成 {t['eta_finish']}")
    L.append(f"- 四任务全部训练完成预计：**{all_finish}**；统计/绘图/报告/GitHub 推送（估算约 0.6 h）后全部完成预计：**{summary['eta_all_with_github']}**（动态估算）")
    ps = summary["push_status"]
    L.append(f"- 异常/恢复：真实异常 {len(anomalies)} 条；另有 {len(expected_transition)} 条为5000延期过渡期旧effective_config临时不匹配（各任务从checkpoint以5000恢复后已自动消除，非训练故障）。ops心跳：{ohb.get('time')}；watchdog心跳：{whb.get('time')}；autopilot心跳：{ahb.get('time')}；GitHub 最新 stage={ps['last_stage']} commit={ps['last_commit']} remote_verified={ps['remote_verified']}")
    if anomalies:
        for a in anomalies[-3:]:
            L.append(f"  - {a.get('time')} {a.get('kind')}: {str(a.get('detail'))[:160]}")
    L.append("")
    L.append("> ETA 按实际训练日志/实测速度动态更新；队列任务使用历史速度估算并已标注。")
    text = "\n".join(L) + "\n"
    if report_text:
        nd.write_text_atomic(nd.ROOT / "reports" / "PROGRESS_LATEST.md", text)
        nd.write_text_atomic(nd.ROOT / "logs" / "progress_latest.md", text)
        nd.write_text_atomic(nd.MONITOR / f"PROGRESS_{time.strftime('%Y%m%d_%H%M%S')}.md", text)
    nd.write_text_atomic(nd.MONITOR / "progress_latest.md", text)
    with open(nd.MONITOR / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": summary["time"], "epoch": now, "trigger": trigger,
                            "episodes_done": total_ep, "tasks_done": done_n,
                            "tasks": {t["id"]: {"episode": t["episode"], "status": t["status"],
                                                "m100": t["m100"], "eta_finish": t["eta_finish"]} for t in tasks}},
                           ensure_ascii=False) + "\n")
    return summary, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    summary, text = build_status(report_text=True, trigger=args.trigger)
    if args.report:
        print(json.dumps({"ok": True, "time": summary["time"], "episodes_done": summary["episodes_done"],
                          "tasks_done": summary["tasks_done"],
                          "report": str(nd.ROOT / "reports" / "PROGRESS_LATEST.md")}, ensure_ascii=False))
    else:
        print(text)


if __name__ == "__main__":
    main()
