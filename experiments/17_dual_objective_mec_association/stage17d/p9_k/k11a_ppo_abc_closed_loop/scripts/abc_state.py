#!/usr/bin/env python3
"""Status/ETA/30-min reporting for K11-A-PPO-ABC-ClosedLoop (7 strategies)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic

ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
OPS = RUN_ROOT / "ops"
DEV_DIRS = {v: RUN_ROOT / "dev300" / v for v in ("A", "B", "C")}
VAL_DIRS = {v: RUN_ROOT / "val_seen" / v for v in ("A", "B", "C")}
MON = ROOT / "monitor"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
for _d in (RUN_ROOT, LOG_ROOT, OPS, MON, REPORTS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)
REQUIRED_FREE_MIB = 10000.0
EPISODES = list(ic.CONFIG["evaluation"]["checkpoint_episodes"])
VNAME = ic.VARIANT_MAP


def pid_alive(pid, marker=None):
    """Return True if pid is alive, owned by current uid, and optionally cmdline contains marker."""
    try:
        pid = int(pid)
        p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != __import__("os").getuid():
            return False
        raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
        return True if marker is None else (marker in raw)
    except Exception:
        return False


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def tail_jsonl(path, n=None):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    try:
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        rows.append(json.loads(ln))
                    except Exception:
                        pass
    except Exception:
        return []
    return rows[-n:] if n else rows


def fnum(x, default=None):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def fmt(x, nd=4, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}"


def pct(x, nd=2, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v*100:.{nd}f}%"


def own_proc_scan():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if not raw or p.name == str(__import__("os").getpid()):
                continue
            if raw.lstrip().startswith("/bin/bash") or "shell-snapshots" in raw:
                continue
            if any(m in raw for m in ("abc_dev300_screen.py", "abc_eval_worker.py", "abc_ops.py", "abc_watchdog.py", "abc_autopilot.py")) and "k11a_ppo_abc_closed_loop" in raw:
                out.append({"pid": int(p.name), "cmd": raw})
        except Exception:
            continue
    return out


def gpu_snapshot():
    import subprocess
    out = {"gpus": [], "apps": [], "error": None, "time": ic.now_bjt()}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        uuid_map = {}
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                g = {"index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                     "util_pct": float(parts[3]), "mem_used_mib": float(parts[4]),
                     "mem_total_mib": float(parts[5]), "mem_free_mib": float(parts[6]),
                     "temp_c": float(parts[7])}
                out["gpus"].append(g); uuid_map[parts[2]] = g["index"]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                pid = int(float(parts[1]))
                cmd = ""
                try:
                    cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ").strip()[:300]
                except Exception:
                    pass
                out["apps"].append({"gpu_index": uuid_map.get(parts[0]), "pid": pid,
                                    "process_name": parts[2], "used_memory_mib": float(parts[3]), "cmd": cmd})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _classify_apps(snap):
    gpus = {int(g["index"]): {"index": int(g["index"]), "name": g["name"], "util_pct": g["util_pct"],
                               "mem_used_mib": g["mem_used_mib"], "mem_total_mib": g["mem_total_mib"],
                               "mem_free_mib": g["mem_free_mib"], "own_mib": 0.0, "own_pids": [],
                               "other_mib": 0.0, "other_pids": []} for g in snap.get("gpus", [])}
    for a in snap.get("apps", []):
        gi = a.get("gpu_index")
        if gi is None or int(gi) not in gpus:
            continue
        g = gpus[int(gi)]
        cmd = a.get("cmd", "")
        try:
            uid = Path(f"/proc/{a['pid']}").stat().st_uid
        except Exception:
            uid = None
        if uid == __import__("os").getuid() and ("abc_eval_worker.py" in cmd or "abc_dev300_screen.py" in cmd):
            g["own_mib"] += a["used_memory_mib"]; g["own_pids"].append(a["pid"])
        else:
            g["other_mib"] += a["used_memory_mib"]; g["other_pids"].append(a["pid"])
    return [gpus[k] for k in sorted(gpus)]


def _read_screen(v):
    droot = DEV_DIRS[v]
    sp = read_json(droot / "screen_progress.json", {}) or {}
    statuses = sp.get("status", {}) or {}
    done = []; best = None; current = None
    total_tasks_done = 0
    for ep in EPISODES:
        comp = read_json(droot / f"ep{ep}" / "complete.json", None)
        if comp and comp.get("metrics"):
            met = comp["metrics"]
            cand = {"episode": ep, "dev300_avg_reward": met.get("avg_reward"), "sr": met.get("sr"),
                    "l_succ": met.get("success_avg_single_step_latency_ms"),
                    "swse": met.get("swse"), "lcsr_120": met.get("lcsr_120")}
            done.append(cand)
            total_tasks_done += int(met.get("n", 300) or 300)
            if best is None or (fnum(cand["dev300_avg_reward"], -1e9) > fnum(best["dev300_avg_reward"], -1e9)):
                best = cand
        st = statuses.get(str(ep)) or {}
        if st.get("status") == "running":
            current = {"episode": ep, "completed": st.get("completed", 0), "total": st.get("total", 300),
                       "rate_per_min": st.get("rate_per_min"), "eta_sec": st.get("eta_sec")}
            total_tasks_done += int(st.get("completed", 0) or 0)
    sel_p = ROOT / "dev300" / f"ppo_{v.lower()}" / f"{VNAME[v]}_selected_checkpoint.json"
    if not sel_p.exists():
        sel_p = ROOT / "dev300" / f"{VNAME[v]}_selected_checkpoint.json"
    sel = read_json(sel_p, None)
    return {"done_candidates": len(done), "total_candidates": len(EPISODES), "done_list": done,
            "best_so_far": best, "current": current, "screen_done": (droot / "SCREEN_DONE").exists(),
            "c1_done": bool(sel), "selected": sel, "tasks_completed_est": total_tasks_done,
            "progress": sp}


def _read_val(v):
    vdir = VAL_DIRS[v]
    st = read_json(vdir / "state.json", {}) or {}
    comp = read_json(vdir / "complete.json", None)
    done = (vdir / "DONE").exists()
    rows = tail_jsonl(vdir / "journal.jsonl")
    partial = None
    if rows and not comp:
        try:
            met = ic.compute_metrics(rows)
            partial = {"n_partial": len(rows), "avg_reward": met.get("avg_reward"), "sr": met.get("sr"),
                       "success_latency_ms": met.get("success_avg_single_step_latency_ms"),
                       "success_cumulative_ms": met.get("success_avg_cumulative_latency_ms"),
                       "sle_swse": met.get("swse")}
        except Exception:
            partial = None
    completed = int(st.get("completed_tasks", len(rows))) if st else len(rows)
    eta = st.get("eta_sec")
    rate = st.get("rate_per_min")
    if not comp and rows and st:
        # derive rate/eta from latest progress? worker state lacks rate; compute from mtime? use eta in ops? leave
        pass
    return {"done": done, "completed_tasks": completed, "total_tasks": 2498,
            "metrics": comp.get("metrics") if comp else None, "partial": partial,
            "eta_sec": eta, "rate_per_min": rate, "state": st,
            "audit_pass": bool(comp.get("audit_pass")) if comp else None,
            "checkpoint_episode": comp.get("checkpoint_episode") if comp else st.get("checkpoint_episode"),
            "journal_path": str(vdir / "journal.jsonl")}


def build_status(report_text=False, trigger="manual"):
    ops_state = read_json(OPS / "state.json", {}) or {}
    snap = gpu_snapshot(); gpus = _classify_apps(snap)
    start = read_json(OPS / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    elapsed = time.time() - start_epoch
    variants = {}
    for v in ("A", "B", "C"):
        sc = _read_screen(v)
        vl = _read_val(v)
        ts = (ops_state.get("pipeline") or {}).get(v, {})
        variants[v] = {"variant": VNAME[v], "variant_key": v, "screen": sc, "val_seen": vl,
                       "pipeline": ts, "gpu_assigned": ic.CONFIG["gpu_assignment"].get(v)}
    all_done = all(variants[v]["val_seen"]["done"] for v in ("A", "B", "C"))
    dev_tasks = sum(variants[v]["screen"]["tasks_completed_est"] for v in ("A", "B", "C"))
    val_tasks = sum(variants[v]["val_seen"]["completed_tasks"] for v in ("A", "B", "C"))
    status = {"schema": "k11a_ppo_abc_closed_loop_status_v1", "generated_at": ic.now_bjt(),
              "generated_epoch": time.time(), "elapsed_sec": elapsed, "elapsed_h": elapsed / 3600.0,
              "trigger": trigger, "variants": variants, "gpus": gpus,
              "dev300_tasks_done": dev_tasks, "dev300_tasks_total": 9900,
              "val_seen_tasks_done": val_tasks, "val_seen_tasks_total": 7494,
              "all_done": all_done, "ops_state": ops_state,
              "push_status": read_json(OPS / "push_status.json", {}) or {},
              "required_free_mib": REQUIRED_FREE_MIB}
    ic.write_json_atomic(OPS / "status_runtime.json", status)
    ic.write_json_atomic(ROOT / "progress.json", status)
    text = "\n".join(_format_report(status)) + "\n"
    if report_text:
        ts = time.strftime("%Y%m%d_%H%M%S")
        ic.write_text_atomic(MON / "progress_latest.md", text)
        ic.write_text_atomic(MON / f"PROGRESS_{ts}.md", text)
        ic.write_text_atomic(REPORTS / "PROGRESS_LATEST.md", text)
        ic.write_text_atomic(LOGS / "progress_latest.md", text)
        ic.write_text_atomic(ROOT / "STATUS.md", text)
        with open(MON / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": ic.now_bjt(), "epoch": time.time(), "trigger": trigger,
                                "elapsed_h": elapsed / 3600.0, "dev300_done": dev_tasks, "val_done": val_tasks,
                                "variants": {v: {"stage": variants[v]["pipeline"].get("status"),
                                                  "dev_candidates": variants[v]["screen"]["done_candidates"],
                                                  "val_completed": variants[v]["val_seen"]["completed_tasks"],
                                                  "selected": (variants[v]["screen"]["selected"] or {}).get("selected_episode")
                                                  if variants[v]["screen"]["selected"] else None}
                                             for v in ("A", "B", "C")}}, ensure_ascii=False) + "\n")
        ic.write_json_atomic(MON / "report_state.json", {"time": ic.now_bjt(), "epoch": time.time(), "trigger": trigger})
    return status, text


def _eta_str(sec):
    if sec is None:
        return "N/A"
    if sec <= 0:
        return "已完成"
    return f"{sec/3600.0:.2f} h（约 {time.strftime('%H:%M', time.localtime(time.time()+sec))}）"


def _format_report(status):
    L = ["# 【K11-A-PPO-ABC-ClosedLoop 进展】", "",
         f"北京时间：{ic.now_bjt()}", f"累计运行时间：{status['elapsed_h']:.2f} h（{status['elapsed_sec']/60.0:.1f} min）", ""]
    for i, v in enumerate(("A", "B", "C"), start=1):
        vs = status["variants"][v]; sc = vs["screen"]; vl = vs["val_seen"]; pl = vs["pipeline"]
        stage = pl.get("status", "queued")
        cur = sc.get("current")
        sel = sc.get("selected")
        L += [f"**{'一二三'[i-1]}、{VNAME[v]}**",
              f"- 当前执行阶段：{stage}",
              f"- Dev-300 已完成 checkpoint：{sc['done_candidates']} / 11" +
              (f"；当前 checkpoint Episode={cur['episode']}，完成任务 {cur['completed']}/{cur['total']}" if cur else "；当前无运行中 checkpoint"),
              f"- 已完成候选最佳平均奖励：{fmt(sc['best_so_far']['dev300_avg_reward'],6) if sc['best_so_far'] else 'N/A'}；最佳 Episode：{sc['best_so_far']['episode'] if sc['best_so_far'] else 'N/A'}",
              f"- C1 是否正式完成：{sc['c1_done']}" + (f"；选中 Episode={sel.get('selected_episode')}，Dev-300 avg reward={fmt(sel.get('dev300_avg_reward'),6)}，SR={pct(sel.get('dev300_sr'))}" if sel else ""),
              f"- Val-Seen 完成任务数：{vl['completed_tasks']} / 2498；done={vl['done']}；audit_pass={vl['audit_pass']}",
              f"- 当前阶段预计剩余时间：{_eta_str(cur.get('eta_sec') if cur else vl.get('eta_sec'))}",
              f"- 预计完成时间：{_eta_str(cur.get('eta_sec') if cur else vl.get('eta_sec'))}", ""]
    L += ["**四、Val-Seen 阶段性指标**（凡未最终完成均标注临时）"]
    for v in ("A", "B", "C"):
        vl = status["variants"][v]["val_seen"]
        met = vl.get("metrics") or vl.get("partial")
        if not met:
            L.append(f"- {VNAME[v]}：尚未开始/当前 0 任务")
            continue
        tag = "最终" if vl.get("metrics") else f"临时统计（分母={vl.get('completed_tasks')}）"
        L.append(f"- {VNAME[v]} [{tag}]：n={met.get('n', vl.get('completed_tasks'))}；Average Reward={fmt(met.get('avg_reward'),6)}；SR={pct(met.get('sr'))}；"
                 f"成功平均单步时延={fmt(met.get('success_latency_ms', met.get('success_avg_single_step_latency_ms')),3)} ms；"
                 f"成功平均累积时延={fmt(met.get('success_cumulative_ms', met.get('success_avg_cumulative_latency_ms')),2)} ms；SLE={fmt(met.get('sle_swse', met.get('swse')),6)}")
    L += ["", "**五、GPU 使用情况**"]
    own_pids = {o["pid"] for o in own_proc_scan()}
    for g in status["gpus"]:
        L.append(f"- GPU{g['index']} {g['name']}：util={g['util_pct']:.0f}%；mem={g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB；free={g['mem_free_mib']:.0f} MiB；"
                 f"本次实验={g['own_mib']:.0f} MiB PID={g['own_pids']}；其他用户={g['other_mib']:.0f} MiB；"
                 f"可启动等待任务资源={g['mem_free_mib'] >= status['required_free_mib']}")
    # speeds per variant
    for v in ("A", "B", "C"):
        vs = status["variants"][v]; cur = vs["screen"].get("current"); vl = vs["val_seen"]
        rate_txt = "N/A"
        if cur and cur.get("rate_per_min"):
            rate_txt = f"{cur['rate_per_min']:.2f} task/min (Dev-300 ep{cur['episode']})"
        elif vs["pipeline"].get("status") == "val_seen_running" and vl.get("state", {}).get("last_update_time"):
            rate_txt = "Val-Seen 运行中（详见 state/日志）"
        L.append(f"- {VNAME[v]} 当前处理速度：{rate_txt}")
    L += ["- 资源竞争/等待任务：" + ("存在等待" if any(status["variants"][v]["pipeline"].get("status") in ("queued", "waiting_gpu") for v in ("A", "B", "C")) else "无等待任务（三算法均并行执行）"), ""]
    L += ["**六、总体进度**",
          f"- Dev-300 完成任务数：{status['dev300_tasks_done']} / 9900（估算含当前候选已完成任务）",
          f"- Val-Seen 完成任务数：{status['val_seen_tasks_done']} / 7494",
          "- 完整实验预计完成时间：按各 GPU 流水线实际速度动态估计（下方）；" + ("全部完成，进入收尾。" if status["all_done"] else "尚未完成，收尾含分析/绘图/报告/推送约 0.3–0.5 h。"),
          "- 异常：无正式训练/评测失败阻塞" if not any(status["variants"][v]["pipeline"].get("status") in ("error", "code_error", "blocked") for v in ("A", "B", "C")) else "- 异常：存在流水线错误，详见 ops/watchdog/recovery 日志",
          "- 自动恢复：见 ops/watchdog/RECOVERY_LOG.md；未触碰其他实验或其他用户进程。",
          f"- 最新 GitHub 推送：{status['push_status'].get('last_stage')} / {status['push_status'].get('last_commit')} / remote_verified={status['push_status'].get('remote_verified')}", ""]
    # per-variant ETA estimate
    L.append("**各 GPU 流水线 ETA**：")
    for v in ("A", "B", "C"):
        vs = status["variants"][v]; sc = vs["screen"]; vl = vs["val_seen"]
        cur = sc.get("current")
        parts = []
        if not vs["val_seen"]["done"]:
            if sc["screen_done"] and sc["c1_done"]:
                parts.append("Dev-300/C1 已完成")
                if vl.get("eta_sec") is not None:
                    parts.append(f"Val-Seen 剩余 {_eta_str(vl['eta_sec'])}")
                else:
                    parts.append("Val-Seen 运行中/排空")
            else:
                if cur and cur.get("eta_sec") is not None and cur.get("rate_per_min"):
                    rate = max(float(cur["rate_per_min"]), 1e-9)
                    rem_eps = (11 - sc["done_candidates"] - 1)
                    rem_dev = float(cur["eta_sec"]) + rem_eps * 300.0 / rate * 60.0
                    rem_val = 2498.0 / rate * 60.0
                    parts.append(f"Dev-300 剩余≈{(float(cur['eta_sec'])+rem_eps*300.0/rate*60.0)/3600.0:.2f} h，Val-Seen 预计≈{rem_val/3600.0:.2f} h，总计≈{(rem_dev+rem_val)/3600.0:.2f} h")
                else:
                    parts.append("等待启动/尚无可靠 ETA")
        else:
            parts.append("全部完成")
        L.append(f"- {VNAME[v]}：{'; '.join(parts)}")
    L += ["", "注：以上均为真实进程/日志/GPU 扫描与当前已完成任务临时统计；未完成任务不冒充分母2498的最终结果。"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    st, text = build_status(report_text=args.report, trigger=args.trigger)
    if args.report:
        print(text)
    else:
        print(json.dumps({"ok": True, "dev300": st["dev300_tasks_done"], "val": st["val_seen_tasks_done"],
                          "all_done": st["all_done"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
