#!/usr/bin/env python3
"""Progress reporter for K11-A-PPO-FixedLR (30-min concise Chinese format)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fl_common as fl

TARGET = 6000
BJ = timezone(timedelta(hours=8))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def tail_rows(path, n=100):
    p = Path(path)
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        chunk = min(size, 1024 * 1024 * 4)
        with open(p, "rb") as f:
            f.seek(size - chunk)
            data = f.read().decode("utf-8", "replace")
        rows = []
        for ln in data.splitlines()[-n:]:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        return rows
    except Exception:
        return []


def fmt_time(ts):
    if ts is None:
        return "待有实际训练速度后更新"
    try:
        return datetime.fromtimestamp(float(ts), BJ).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "待有实际训练速度后更新"


def task_metrics(task):
    out = Path(task["run_dir"]); hist = out / "history.jsonl"
    rows = tail_rows(hist, 100); n_rows = fl.count_lines(hist)
    status = fl.read_json(out / "status_runtime.json", {}) or {}
    done = (out / "DONE").exists()
    m100 = None
    if rows:
        rec = rows[-100:]
        r = [fnum(x.get("episode_reward")) for x in rec]; r = [x for x in r if x is not None]
        succ = [x for x in rec if bool(x.get("success"))]
        lat = [fnum(x.get("avg_single_step_latency_ms")) for x in succ]; lat = [x for x in lat if x is not None]
        m100 = {"reward": sum(r) / len(r) if r else None, "sr": len(succ) / len(rec) if rec else None,
                "latency": sum(lat) / len(lat) if lat else None}
    ep = int(status.get("episode", 0) or 0)
    if n_rows > ep:
        ep = n_rows
    if done:
        ep = max(ep, TARGET)
    lr = fnum(status.get("learning_rate"))
    if lr is None and rows:
        lr = fnum(rows[-1].get("learning_rate"))
    if lr is None:
        lr = fnum(task["fixed_lr"])
    speed = fnum(status.get("ep_per_min"))
    if speed is None and len(rows) >= 5:
        ts = [fnum(x.get("elapsed_time")) for x in rows[-20:]]; ts = [x for x in ts if x is not None and x > 0]
        if ts:
            speed = 60.0 / (sum(ts) / len(ts))
    eta_epoch = None; rem_sec = None
    if not done and ep > 0 and speed and speed > 0:
        rem_sec = max(0, TARGET - ep) / speed * 60.0
        eta_epoch = time.time() + rem_sec
    if done:
        rem_sec = 0.0
        rm = fl.read_json(out / "run_meta.json", {}) or {}
        eta_epoch = rm.get("finished_epoch") or time.time()
    return {"task_name": task["task_name"], "variant": task["variant"], "episode": int(ep), "target": TARGET,
            "percent": 100.0 * ep / TARGET, "m100": m100 or {}, "lr": lr, "fixed_lr": task["fixed_lr"],
            "speed": speed, "remaining_sec": rem_sec, "eta_epoch": eta_epoch, "done": done}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    fl.ensure_dirs()
    metrics = [task_metrics(t) for t in fl.TASKS]
    snap = fl.gpu_snapshot()
    own = {}
    for p in fl.own_training_processes():
        cmd = p["cmd"]
        for t in fl.TASKS:
            if f"--variant {t['variant']}" in cmd:
                own[int(p["pid"])] = t["task_name"]
    apps_by_uuid = {}
    for app in snap.get("apps", []):
        apps_by_uuid.setdefault(app.get("gpu_uuid"), []).append(app)
    gpu_lines = []
    gpu_data = []
    for gi in (0, 1, 2):
        g = next((x for x in snap.get("gpus", []) if int(x["index"]) == gi), None)
        if not g:
            gpu_lines.append(f"GPU {gi}：不可用/无信息"); continue
        apps = apps_by_uuid.get(g.get("uuid"), [])
        own_apps = []; other = []
        for app in apps:
            pid = app.get("pid"); mem = app.get("used_memory_mib")
            if pid in own:
                own_apps.append(f"{own[pid]} (pid {pid}, {mem:.0f} MiB)" if mem is not None else f"{own[pid]} (pid {pid})")
            elif app.get("owner_uid") == os.getuid():
                own_apps.append(f"{app.get('process_name')} (pid {pid})")
            else:
                other.append(str(pid))
        cur = "；".join(own_apps) if own_apps else "无"
        if other:
            cur += f"；其他用户进程 {len(other)} 个（未干预）"
        util = g.get("utilization_gpu_pct"); used = g.get("memory_used_mib"); total = g.get("memory_total_mib")
        gpu_lines.append(f"GPU {gi}：利用率 {util if util is not None else 'N/A'}%，已用显存 "
                         f"{used:.0f} / {total:.0f} MiB，当前任务：{cur}" if used is not None and total is not None else
                         f"GPU {gi}：当前任务：{cur}")
        gpu_data.append({"gpu": gi, "utilization_gpu_pct": util, "memory_used_mib": used,
                         "memory_total_mib": total, "own": own_apps, "other_pids": other})
    st = fl.read_json(fl.OPS / "state.json", {}) or {}
    started_epoch = None
    for t in fl.TASKS:
        v = (st.get("tasks") or {}).get(t["variant"]) or {}
        if v.get("started_at"):
            try:
                e = datetime.strptime(v["started_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJ).timestamp()
                started_epoch = e if started_epoch is None else min(started_epoch, e)
            except Exception:
                pass
    if started_epoch is None:
        started_epoch = time.time()
    elapsed = max(0.0, time.time() - started_epoch)
    elapsed_txt = f"{int(elapsed // 3600)}小时{int((elapsed % 3600) // 60)}分钟"
    now = datetime.now(BJ)
    anomalies = []
    wd = fl.read_json(fl.OPS / "watchdog_status.json", {}) or {}
    for a in (wd.get("active_anomalies") or [])[-5:]:
        anomalies.append(str(a))
    for m in metrics:
        if m["episode"] == 0:
            anomalies.append(f"{m['task_name']} 尚未产生 Episode 记录")
    all_done = all(m["done"] for m in metrics)
    rem_list = [m["remaining_sec"] for m in metrics if m["remaining_sec"] is not None and not m["done"]]
    if all_done:
        train_finish_txt = "全部训练已完成"
        plot_txt = "约 15 分钟"
        push_txt = fmt_time(time.time() + 20 * 60)
    elif rem_list:
        overall_rem = max(rem_list)
        train_finish_txt = fmt_time(time.time() + overall_rem)
        plot_eta = time.time() + overall_rem + 15 * 60
        plot_txt = fmt_time(plot_eta) + "（训练完成后约 15 分钟）"
        push_txt = fmt_time(plot_eta + 10 * 60) + "（绘图报告后约 10 分钟）"
        if (fl.FINAL / "finalized.json").exists():
            push_txt = "已完成（已验证）"
    else:
        train_finish_txt = "待有实际训练速度后更新"
        plot_txt = "待训练速度可用后更新"
        push_txt = "待训练速度可用后更新"
    lines = ["【K11-A-PPO-FixedLR 实验进展】", "", f"北京时间：{now.strftime('%Y-%m-%d %H:%M:%S')}",
             f"累计运行时间：{elapsed_txt}", "", "一、训练进度", ""]
    for m in metrics:
        r = m["m100"].get("reward"); sr = m["m100"].get("sr"); lat = m["m100"].get("latency")
        eta = ("已完成（%s）" % fmt_time(m["eta_epoch"])) if m["done"] else (
            f"{fmt_time(m['eta_epoch'])}（近期速度 {m['speed']:.2f} ep/min）" if m["eta_epoch"] is not None else "待有实际训练速度后更新")
        lines += [f"{m['task_name']}：", f"当前Episode：{m['episode']} / {TARGET}",
                  f"完成百分比：{m['percent']:.2f}%", f"实际学习率：{m['lr']:.1e}",
                  f"Reward M100：{r:.4f}" if r is not None else "Reward M100：N/A",
                  f"SR M100：{sr * 100:.2f}%" if sr is not None else "SR M100：N/A",
                  f"成功单步时延 M100：{lat:.2f} ms" if lat is not None else "成功单步时延 M100：N/A",
                  f"预计完成时间：{eta}", ""]
    lines += ["二、GPU使用情况", ""] + gpu_lines + ["", "三、预计完成时间", "",
              f"预计全部训练完成时间：{train_finish_txt}",
              f"预计绘图及报告完成时间：{plot_txt}",
              f"预计GitHub推送完成时间：{push_txt}", "", "四、异常情况", ""]
    if anomalies:
        lines += [f"- {a}" for a in anomalies]
    else:
        lines.append("训练正常，无异常。")
    text = "\n".join(lines) + "\n"
    fl.write_text_atomic(fl.MONITOR / "latest.md", text)
    fl.write_text_atomic(fl.LOGS / f"report_{now.strftime('%Y%m%d_%H%M%S')}.md", text)
    fl.write_json_atomic(fl.MONITOR / "progress.json", {"time": fl.now_bjt(), "trigger": args.trigger, "tasks": metrics,
                                                        "gpu": gpu_data, "all_done": all_done, "anomalies": anomalies})
    fl.write_json_atomic(fl.MONITOR / "report_heartbeat.json", {"time": fl.now_bjt(), "epoch": time.time(),
                                                                 "trigger": args.trigger, "pid": os.getpid(), "status": "ok"})
    print(text, flush=True)


if __name__ == "__main__":
    main()
