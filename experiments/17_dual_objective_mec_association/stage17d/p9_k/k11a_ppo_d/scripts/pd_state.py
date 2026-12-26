#!/usr/bin/env python3
"""Progress reporter for K11-A-PPO-D (concise Chinese 30-min report format)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd

TARGET = 5000
BJ = timezone(timedelta(hours=8))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt_time(ts_epoch):
    if ts_epoch is None:
        return "待有实际训练速度后更新"
    try:
        return datetime.fromtimestamp(float(ts_epoch), BJ).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "待有实际训练速度后更新"


def read_rows(path, limit=None):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
                if limit is not None and len(rows) >= limit:
                    # need tail; caller can pass tail helper instead
                    break
    except Exception:
        pass
    return rows


def tail_rows(path, n=100):
    p = Path(path)
    if not p.exists():
        return []
    # read tail chunk safely
    try:
        size = p.stat().st_size
        chunk = min(size, 1024 * 1024 * 4)
        with open(p, "rb") as f:
            f.seek(size - chunk)
            data = f.read().decode("utf-8", "replace")
        lines = [ln for ln in data.splitlines() if ln.strip()]
        rows = []
        for ln in lines[-n:]:
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
        return rows
    except Exception:
        return []


def task_metrics(task):
    out = Path(task["run_dir"])
    hist = out / "history.jsonl"
    rows_tail = tail_rows(hist, n=100)
    n_rows = pd.count_lines(hist)
    status_runtime = pd.read_json(out / "status_runtime.json", {}) or {}
    run_meta = pd.read_json(out / "run_meta.json", {}) or {}
    done = (out / "DONE").exists()
    m100 = None
    if rows_tail:
        recent = rows_tail[-100:]
        r = [fnum(x.get("episode_reward")) for x in recent]
        r = [x for x in r if x is not None]
        succ = [x for x in recent if bool(x.get("success"))]
        lat = [fnum(x.get("avg_single_step_latency_ms")) for x in succ]
        lat = [x for x in lat if x is not None]
        m100 = {"n": len(recent),
                "reward_mean": (sum(r) / len(r)) if r else None,
                "sr": (len(succ) / len(recent)) if recent else None,
                "success_latency_ms": (sum(lat) / len(lat)) if lat else None}
    ep = int(status_runtime.get("episode", 0) or 0)
    if n_rows > ep:
        ep = n_rows
    if done:
        ep = max(ep, TARGET)
    pct = 100.0 * ep / TARGET if TARGET else 0.0
    # ETA from actual recent speed (never fabricate before real speed exists)
    speed_ep_per_min = fnum(status_runtime.get("ep_per_min"))
    if speed_ep_per_min is None and len(rows_tail) >= 5:
        times = [fnum(x.get("elapsed_time")) for x in rows_tail[-20:]]
        times = [x for x in times if x is not None and x > 0]
        if times and len(rows_tail) >= min(5, len(rows_tail)):
            avg_ep_sec = sum(times) / len(times)
            if avg_ep_sec > 0:
                speed_ep_per_min = 60.0 / avg_ep_sec
    eta_epoch = None
    remaining_sec = None
    if not done and ep > 0 and speed_ep_per_min and speed_ep_per_min > 0:
        remaining_eps = max(0, TARGET - ep)
        remaining_sec = remaining_eps / speed_ep_per_min * 60.0
        eta_epoch = time.time() + remaining_sec
    if done:
        remaining_sec = 0.0
        finished_epoch = run_meta.get("finished_epoch")
        if finished_epoch is None and run_meta.get("finished_at"):
            try:
                finished_epoch = datetime.strptime(run_meta["finished_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJ).timestamp()
            except Exception:
                finished_epoch = None
        eta_epoch = finished_epoch or time.time()
    return {"task_name": task["task_name"], "variant": task["variant"], "run_dir": str(out),
            "episode": int(ep), "target": TARGET, "percent": pct, "history_rows": int(n_rows),
            "m100": m100, "done": bool(done), "speed_ep_per_min": speed_ep_per_min,
            "remaining_sec": remaining_sec, "eta_epoch": eta_epoch,
            "status_runtime": status_runtime, "run_meta": run_meta,
            "last_history": rows_tail[-1] if rows_tail else None}


def gpu_report():
    snap = pd.gpu_snapshot()
    own = {}
    for p in pd.own_training_processes():
        cmd = p["cmd"]
        var = None
        for t in pd.TASKS:
            if f"--variant {t['variant']}" in cmd:
                var = t["task_name"]
                break
        own[int(p["pid"])] = var or "自有训练进程"
    apps_by_uuid = {}
    for app in snap.get("apps", []):
        apps_by_uuid.setdefault(app.get("gpu_uuid"), []).append(app)
    lines = []
    gpu_data = []
    for gi in (0, 1, 2):
        g = next((x for x in snap.get("gpus", []) if int(x["index"]) == gi), None)
        if not g:
            lines.append(f"GPU {gi}：不可用/无信息")
            gpu_data.append({"gpu": gi, "error": "no info"})
            continue
        util = g.get("utilization_gpu_pct")
        used = g.get("memory_used_mib"); total = g.get("memory_total_mib")
        apps = apps_by_uuid.get(g.get("uuid"), [])
        own_apps = []; other_apps = []
        for app in apps:
            pid = app.get("pid")
            mem = app.get("used_memory_mib")
            is_own_user = (app.get("owner_uid") == __import__("os").getuid())
            if pid in own:
                own_apps.append(f"{own[pid]} (pid {pid}, {mem:.0f} MiB)" if mem is not None else f"{own[pid]} (pid {pid})")
            elif is_own_user:
                own_apps.append(f"{app.get('process_name')} (pid {pid}, {mem:.0f} MiB)")
            else:
                other_apps.append(f"其他用户进程 pid {pid} {app.get('process_name')} ({mem:.0f} MiB)" if mem is not None else f"其他用户进程 pid {pid}")
        proc_txt = "；".join(own_apps) if own_apps else "无"
        if other_apps:
            proc_txt += "；" + "；".join(other_apps)
        lines.append(f"GPU {gi}：利用率 {util if util is not None else 'N/A'}%，已用显存 "
                     f"{used:.0f} / {total:.0f} MiB，当前实验进程：{proc_txt}")
        gpu_data.append({"gpu": gi, "utilization_gpu_pct": util, "memory_used_mib": used,
                         "memory_total_mib": total, "own_processes": own_apps, "other_processes": other_apps})
    return lines, gpu_data, snap


def anomalies_for(metrics):
    anomalies = []
    st = pd.read_json(pd.OPS / "state.json", {}) or {}
    for t in pd.TASKS:
        v = t["variant"]
        s = (st.get("tasks") or {}).get(v) or {}
        if s.get("status") == "failed":
            anomalies.append(f"{t['id']} 状态 failed: {s.get('last_error')}")
        elif s.get("last_error") and s.get("status") != "done":
            anomalies.append(f"{t['id']} 最近恢复原因: {str(s.get('last_error'))[:200]}")
    wd = pd.read_json(pd.OPS / "watchdog_status.json", {}) or {}
    for a in (wd.get("active_anomalies") or [])[-5:]:
        if a not in anomalies:
            anomalies.append(str(a)[:300])
    for m in metrics:
        if m["done"]:
            continue
        if m["episode"] == 0:
            anomalies.append(f"{m['task_name']} 尚未产生 Episode 记录")
    return anomalies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    pd.ensure_dirs()
    metrics = [task_metrics(t) for t in pd.TASKS]
    gpu_lines, gpu_data, snap = gpu_report()
    st = pd.read_json(pd.OPS / "state.json", {}) or {}
    started_epoch = None
    for t in pd.TASKS:
        v = (st.get("tasks") or {}).get(t["variant"]) or {}
        for k in ("started_at",):
            if v.get(k):
                try:
                    ep = datetime.strptime(v[k], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJ).timestamp()
                    started_epoch = ep if started_epoch is None else min(started_epoch, ep)
                except Exception:
                    pass
    if started_epoch is None:
        started_epoch = time.time()
    elapsed = max(0.0, time.time() - started_epoch)
    elapsed_txt = f"{int(elapsed // 3600)}小时{int((elapsed % 3600) // 60)}分钟"
    now = datetime.now(BJ)
    anomalies = anomalies_for(metrics)
    all_done = all(m["done"] for m in metrics)
    rem_list = [m["remaining_sec"] for m in metrics if m["remaining_sec"] is not None and not m["done"]]
    if all_done:
        overall_rem = 0.0
        train_rem_txt = "0（三组训练均已完成）"
    elif rem_list:
        overall_rem = max(rem_list)
        train_rem_txt = f"约 {overall_rem / 3600:.1f} 小时（按各组实际近期速度，三卡并行取最长剩余）"
    else:
        overall_rem = None
        train_rem_txt = "待有实际训练速度后更新"
    finalized = (pd.FINAL / "finalized.json").exists()
    if finalized:
        train_rem_txt = "0（三组训练均已完成）"
        final_eta_txt = "已完成（最终报告与 GitHub 推送已验证）"
        stats_txt = "已完成"
    elif all_done:
        stats_txt = "约 15 分钟"
        final_eta_txt = fmt_time(time.time() + 25 * 60)
        train_rem_txt = "0（三组训练均已完成）"
    else:
        stats_txt = "预计约 15 分钟"
        final_eta_txt = fmt_time(time.time() + (overall_rem or 0) + 25 * 60)
    # Build report text
    lines = ["【K11-A-PPO-D 实验进展】", "",
             f"北京时间：{now.strftime('%Y-%m-%d %H:%M:%S')}",
             f"已运行时间：{elapsed_txt}", "",
             "一、训练进度", ""]
    for m in metrics:
        m100 = m["m100"] or {}
        r = m100.get("reward_mean")
        sr = m100.get("sr")
        lat = m100.get("success_latency_ms")
        r_txt = f"{r:.4f}" if r is not None else "N/A"
        sr_txt = f"{sr * 100:.2f}%" if sr is not None else "N/A"
        lat_txt = f"{lat:.2f} ms" if lat is not None else "N/A（窗口内无成功任务）"
        if m["done"]:
            eta_txt = f"已完成（{fmt_time(m['eta_epoch'])}）"
        elif m["eta_epoch"] is not None:
            eta_txt = f"{fmt_time(m['eta_epoch'])}（近期速度 {m['speed_ep_per_min']:.2f} ep/min）"
        elif m["episode"] > 0:
            eta_txt = "待有实际训练速度后更新"
        else:
            eta_txt = "待启动/待产生训练记录"
        lines += [f"{m['task_name']}：",
                  f"当前Episode：{m['episode']} / {TARGET}",
                  f"完成百分比：{m['percent']:.2f}%",
                  f"Reward M100：{r_txt}",
                  f"SR M100：{sr_txt}",
                  f"成功单步时延 M100：{lat_txt}",
                  f"预计完成时间：{eta_txt}", ""]
    lines += ["二、GPU使用情况", ""] + gpu_lines + ["",
              "三、整体预计完成时间", "",
              f"剩余训练时间：{train_rem_txt}",
              f"结果统计与绘图预计耗时：{stats_txt}",
              f"最终报告及GitHub推送预计完成时间：{final_eta_txt}", "",
              "四、异常情况", ""]
    if anomalies:
        for a in anomalies:
            lines.append(f"- {a}")
    else:
        lines.append("训练正常，无异常。")
    text = "\n".join(lines) + "\n"
    pd.write_text_atomic(pd.MONITOR / "latest.md", text)
    pd.write_text_atomic(pd.LOGS / f"report_{now.strftime('%Y%m%d_%H%M%S')}.md", text)
    progress = {"time": pd.now_bjt(), "trigger": args.trigger, "started_epoch": started_epoch,
                "elapsed_sec": elapsed, "tasks": metrics, "gpu": gpu_data, "gpu_snapshot": snap,
                "all_done": all_done, "finalized": finalized, "anomalies": anomalies,
                "overall_remaining_sec": overall_rem, "final_eta_epoch": (time.time() + (overall_rem or 0) + 25 * 60) if not finalized else time.time()}
    pd.write_json_atomic(pd.MONITOR / "progress.json", progress)
    pd.write_json_atomic(pd.MONITOR / "report_heartbeat.json",
                         {"time": pd.now_bjt(), "epoch": time.time(), "trigger": args.trigger,
                          "pid": __import__("os").getpid(), "status": "ok"})
    print(text, flush=True)


if __name__ == "__main__":
    main()
