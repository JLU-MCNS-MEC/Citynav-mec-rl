#!/usr/bin/env python3
"""30-min progress report + runtime JSON for K11-A-Baseline-Final.

Report format is the user-required Chinese template:
【K11-A-Baseline-Final 实验进展】
北京时间 / 累计运行时间 / 一、四算法进度 / 二、GPU资源 / 三、整体ETA / 四、异常
All ETAs use real measured recent speeds; parallel work is not simply summed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

CFG = bl.CONFIG
OPS = bl.OPS
STATE_P = OPS / "state.json"
MONITOR = bl.MONITOR
START_P = MONITOR / "experiment_start.json"
REPORT_STATE_P = MONITOR / "report_state.json"
ANOM_P = bl.LOGS / "watchdog_anomalies.jsonl"


def fmt_epoch(ep):
    if ep is None or not math.isfinite(float(ep)):
        return "—"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ep)))


def fmt_dur(sec):
    if sec is None or not math.isfinite(float(sec)):
        return "—"
    sec = max(0.0, float(sec))
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
    return f"{h}小时{m:02d}分{s:02d}秒" if h else f"{m}分{s:02d}秒"


def read_start_state():
    now = time.time()
    if not START_P.exists():
        st = bl.read_json(STATE_P, {}) or {}
        ep = float(st.get("started_epoch") or now)
        bl.write_json_atomic(START_P, {"started_epoch": ep, "started_at": fmt_epoch(ep),
                                       "created_at": bl.now_bjt()})
        return ep
    d = bl.read_json(START_P, {}) or {}
    return float(d.get("started_epoch") or now)


def training_info(task):
    rd = Path(task["run_dir"]); hp = rd / "history.jsonl"
    rows = bl.count_lines(hp) if hp.exists() else 0
    done = (rd / "DONE").exists() and rows == 6000
    ep = min(rows, 6000)
    tail = bl.tail_lines(hp, 25, chunk=4 * 1024 * 1024)
    times = []
    for ln in tail:
        try:
            r = json.loads(ln)
            v = bl.fnum(r.get("episode_time_sec", r.get("training_time_sec", r.get("training_time"))))
            if v and v > 0:
                times.append(float(v))
        except Exception:
            continue
    mean_sec = sum(times) / len(times) if times else None
    remaining = max(0, 6000 - ep)
    eta = (remaining * mean_sec) if (mean_sec and not done) else (0.0 if done else None)
    last_row = {}
    for ln in reversed(tail):
        try:
            last_row = json.loads(ln); break
        except Exception:
            continue
    return {"algorithm": task["algorithm"], "label": task["label"], "episode": ep, "rows": rows,
            "episodes": 6000, "done": done, "seconds_per_episode_recent": mean_sec,
            "recent_window": len(times), "remaining_episodes": remaining,
            "eta_sec": eta, "eta_finish_epoch": (time.time() + eta) if eta is not None else None,
            "eta_finish": fmt_epoch((time.time() + eta) if eta is not None else None),
            "last_episode": last_row.get("episode"), "last_lr": last_row.get("learning_rate"),
            "last_epsilon": last_row.get("epsilon"), "last_global_step": last_row.get("global_step")}


def eval_jobs_info(state):
    jobs = state.get("eval_jobs") or {}
    dev = {}; vs = {}
    for key, j in jobs.items():
        out = Path(j["out_dir"])
        rows = bl.count_lines(out / "journal.jsonl") if (out / "journal.jsonl").exists() else int(j.get("completed_tasks", 0) or 0)
        exp = 300 if j["split"] == "dev300" else 2498
        comp = bl.read_json(out / "complete.json", None) or {}
        done = bool((out / "DONE").exists() and rows == exp and comp.get("audit_pass"))
        d = {"job_id": key, "split": j["split"], "algorithm": j["algorithm"], "episode": j["episode"],
             "status": "done" if done else j.get("status"), "rows": rows, "expected": exp,
             "eta_sec_job": None, "elapsed_sec": comp.get("elapsed_sec")}
        if j["split"] == "dev300":
            dev.setdefault(j["algorithm"], []).append(d)
        else:
            vs.setdefault(j["algorithm"], []).append(d)
    return dev, vs


def list_own_jobs_live():
    """Map (gpu -> [task labels]) from live own processes and ops state."""
    out = {0: [], 1: [], 2: []}
    for p in bl.own_processes(("bl_train.py", "bl_eval_worker.py")):
        cmd = p["cmd"]; gpu = None
        try:
            env = Path(f"/proc/{p['pid']}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
            for kv in env:
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    g = kv.split("=", 1)[1].strip().split(",")[0]
                    gpu = int(g) if g.isdigit() else None
        except Exception:
            pass
        label = "自有任务"
        if "bl_train.py" in cmd:
            for t in bl.TASKS:
                if f"--algorithm {t['algorithm']}" in cmd:
                    label = f"续训 {t['label']} (pid {p['pid']})"
        elif "bl_eval_worker.py" in cmd:
            pp = {}
            toks = cmd.split()
            for i, tok in enumerate(toks):
                if tok.startswith("--") and i + 1 < len(toks):
                    pp[tok[2:]] = toks[i + 1]
            sp = pp.get("split", "?"); al = pp.get("algorithm", "?"); epi = pp.get("episode", "?")
            label = f"Dev-300 {al.upper()} ep{epi} (pid {p['pid']})" if sp == "dev300" else f"Val-Seen {al.upper()} (pid {p['pid']})"
        if gpu in out:
            out[gpu].append(label)
        elif gpu is not None:
            out.setdefault(gpu, []).append(label)
    return out


def anomalies(state):
    out = []
    for tid, d in (state.get("tasks") or {}).items():
        if d.get("status") in ("blocked_error", "failed"):
            out.append(f"训练任务 {tid}: {d.get('status')} {d.get('last_error')}")
    for k, j in (state.get("eval_jobs") or {}).items():
        if j.get("status") in ("blocked_error", "failed"):
            out.append(f"评估任务 {k}: {j.get('status')} {j.get('last_error')}")
    if ANOM_P.exists():
        now = time.time()
        for ln in bl.tail_lines(ANOM_P, 40):
            try:
                rec = json.loads(ln)
                if now - float(rec.get("epoch", 0)) <= 3600:
                    out.append(f"{rec.get('kind')}: {str(rec.get('detail'))[:220]}")
            except Exception:
                continue
    # dedupe preserve order
    seen = set(); res = []
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def collect(trigger="manual"):
    now = time.time()
    start_ep = read_start_state()
    state = bl.read_json(STATE_P, {}) or {}
    snap = bl.gpu_snapshot()
    train = {t["algorithm"]: training_info(t) for t in bl.TASKS}
    dev_jobs, vs_jobs = eval_jobs_info(state)
    # Dev-300 aggregate progress / ETA from measured throughput
    dev_total_tasks = 44 * 300
    dev_done_tasks = sum(d["rows"] for arr in dev_jobs.values() for d in arr)
    dev_done_jobs = sum(1 for arr in dev_jobs.values() for d in arr if d["status"] == "done")
    dev_running = sum(1 for arr in dev_jobs.values() for d in arr if d["status"] == "running")
    dev_phase_start = state.get("dev300_first_launch_epoch")
    if not dev_phase_start:
        starts = []
        for arr in dev_jobs.values():
            for d in arr:
                j = (state.get("eval_jobs") or {}).get(d["job_id"], {})
                if j.get("last_launch_epoch"):
                    starts.append(float(j["last_launch_epoch"]))
        dev_phase_start = min(starts) if starts else None
    dev_rate = None; dev_eta = None
    if dev_done_tasks > 0 and dev_phase_start:
        elapsed = max(1.0, now - float(dev_phase_start))
        dev_rate = dev_done_tasks / elapsed
        dev_eta = max(0, dev_total_tasks - dev_done_tasks) / dev_rate if dev_rate > 0 else None
    elif dev_done_jobs == 44:
        dev_eta = 0.0
    # Val-Seen aggregate progress / ETA
    vs_total_tasks = 4 * 2498
    vs_done_tasks = sum(d["rows"] for arr in vs_jobs.values() for d in arr)
    vs_done_jobs = sum(1 for arr in vs_jobs.values() for d in arr if d["status"] == "done")
    vs_running = sum(1 for arr in vs_jobs.values() for d in arr if d["status"] == "running")
    vs_phase_start = state.get("valseen_first_launch_epoch")
    if not vs_phase_start:
        starts = []
        for arr in vs_jobs.values():
            for d in arr:
                j = (state.get("eval_jobs") or {}).get(d["job_id"], {})
                if j.get("last_launch_epoch"):
                    starts.append(float(j["last_launch_epoch"]))
        vs_phase_start = min(starts) if starts else None
    vs_rate = None; vs_eta = None
    if vs_done_tasks > 0 and vs_phase_start:
        elapsed = max(1.0, now - float(vs_phase_start))
        vs_rate = vs_done_tasks / elapsed
        vs_eta = max(0, vs_total_tasks - vs_done_tasks) / vs_rate if vs_rate > 0 else None
    elif vs_done_jobs == 4:
        vs_eta = 0.0
    train_etas = [train[a]["eta_sec"] for a in bl.ALGO_ORDER]
    train_all_done = all(train[a]["done"] for a in bl.ALGO_ORDER)
    train_eta = 0.0 if train_all_done else (max(train_etas) if all(x is not None for x in train_etas) else None)
    train_eta_finish = (now + train_eta) if train_eta is not None else None
    dev_eta_finish = (now + dev_eta) if dev_eta is not None else None
    vs_eta_finish = (now + vs_eta) if vs_eta is not None else None
    # Dev300 per-algo done candidates count
    dev_per_algo = {}
    for a in bl.ALGO_ORDER:
        arr = dev_jobs.get(a, [])
        done_cands = sum(1 for d in arr if d["status"] == "done")
        dev_per_algo[a] = {"done_candidates": done_cands, "total_candidates": 11,
                           "done_tasks": sum(d["rows"] for d in arr),
                           "running_jobs": sum(1 for d in arr if d["status"] == "running")}
    vs_per_algo = {}
    for a in bl.ALGO_ORDER:
        arr = vs_jobs.get(a, [])
        done_rows = sum(d["rows"] for d in arr)
        vs_per_algo[a] = {"done_tasks": done_rows, "total_tasks": 2498,
                          "done": any(d["status"] == "done" and d["rows"] == 2498 for d in arr),
                          "running": any(d["status"] == "running" for d in arr),
                          "episode": arr[0]["episode"] if arr else None}
    # Per algorithm current phase ETA
    algo_eta = {}
    for a in bl.ALGO_ORDER:
        if not train[a]["done"]:
            algo_eta[a] = {"phase": "续训", "eta_finish_epoch": train[a]["eta_finish_epoch"]}
        elif dev_done_jobs < 44:
            algo_eta[a] = {"phase": "Dev-300 C1", "eta_finish_epoch": dev_eta_finish}
        elif vs_done_jobs < 4:
            algo_eta[a] = {"phase": "Val-Seen", "eta_finish_epoch": vs_eta_finish}
        else:
            algo_eta[a] = {"phase": "已完成评估", "eta_finish_epoch": now}
    # GPU state
    live = list_own_jobs_live()
    own_pids = {p["pid"] for p in bl.own_processes(("bl_train.py", "bl_eval_worker.py"))}
    gpu_rows = []
    for g in snap.get("gpus", []):
        gi = int(g["index"])
        own_here = live.get(gi, [])
        others = [a for a in snap.get("apps", []) if a.get("gpu_index") == gi and a.get("pid") not in own_pids]
        other_mem = sum(float(a.get("used_memory_mib") or 0) for a in others)
        cur = "; ".join(own_here) if own_here else "无自有任务"
        if others:
            cur += f"；其他用户进程{len(others)}个(显存合计{other_mem:.0f}MiB)"
        gpu_rows.append({"index": gi, "util_pct": g.get("util_pct"),
                         "memory_used_mib": g.get("mem_used_mib"),
                         "memory_total_mib": g.get("mem_total_mib"),
                         "memory_free_mib": g.get("mem_free_mib"),
                         "own_tasks": own_here, "other_procs": len(others),
                         "other_mem_mib": other_mem, "current_task": cur})
    an = anomalies(state)
    prog = {
        "time": bl.now_bjt(), "epoch": now, "trigger": trigger,
        "experiment": bl.EXP, "started_epoch": start_ep, "elapsed_sec": now - start_ep,
        "training": train, "train_all_done": train_all_done,
        "training_eta_sec": train_eta, "training_eta_finish": fmt_epoch(train_eta_finish),
        "dev300": {"done_jobs": dev_done_jobs, "total_jobs": 44, "done_tasks": dev_done_tasks,
                   "total_tasks": dev_total_tasks, "running_jobs": dev_running,
                   "rate_tasks_per_sec": dev_rate, "eta_sec": dev_eta,
                   "eta_finish": fmt_epoch(dev_eta_finish), "per_algorithm": dev_per_algo},
        "val_seen": {"done_jobs": vs_done_jobs, "total_jobs": 4, "done_tasks": vs_done_tasks,
                     "total_tasks": vs_total_tasks, "running_jobs": vs_running,
                     "rate_tasks_per_sec": vs_rate, "eta_sec": vs_eta,
                     "eta_finish": fmt_epoch(vs_eta_finish), "per_algorithm": vs_per_algo},
        "per_algorithm_eta": {a: {"phase": algo_eta[a]["phase"],
                                  "eta_finish": fmt_epoch(algo_eta[a]["eta_finish_epoch"])} for a in bl.ALGO_ORDER},
        "ops_status": state.get("status"), "gpus": gpu_rows, "anomalies": an,
        "all_eval_done": state.get("status") == "all_eval_done" or (bl.OPS / "ALL_EVAL_DONE.json").exists(),
        "finalized": (bl.FINAL / "finalized.json").exists(),
    }
    return prog


def render(prog):
    now = prog["epoch"]; start = prog["started_epoch"]
    L = ["【K11-A-Baseline-Final 实验进展】",
         f"北京时间：{fmt_epoch(now)}；累计运行时间：{fmt_dur(now - start)}",
         "",
         "一、四算法进度"]
    for a in bl.ALGO_ORDER:
        lab = bl.LABEL[a]; tr = prog["training"][a]
        dev = prog["dev300"]["per_algorithm"][a]
        vs = prog["val_seen"]["per_algorithm"][a]
        ph = prog["per_algorithm_eta"][a]
        cur = f"- {lab}：续训 Episode {tr['episode']}/6000；Dev-300 C1 {dev['done_candidates']}/11；Val-Seen {vs['done_tasks']}/2498；当前阶段：{ph['phase']}；当前预计完成时间：{ph['eta_finish']}"
        if not tr["done"] and tr["seconds_per_episode_recent"]:
            cur += f"（近{tr['recent_window']}个episode实测{tr['seconds_per_episode_recent']:.2f}s/episode）"
        elif vs.get("episode"):
            cur += f"（C1选中Ep{vs['episode']}）"
        L.append(cur)
    L += ["", "二、GPU资源"]
    for g in prog["gpus"]:
        util = "—" if g["util_pct"] is None else f"{g['util_pct']:.0f}%"
        L.append(f"- GPU{g['index']}：利用率 {util}；显存 {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB（free {g['memory_free_mib']:.0f} MiB）；当前任务：{g['current_task']}")
    L += ["", "三、整体ETA"]
    if prog.get("train_all_done"):
        L.append("- 全部续训完成：已完成（四算法均达到 Episode 6000/6000）")
    else:
        L.append(f"- 全部续训完成：{prog['training_eta_finish']}" + (f"（剩余{fmt_dur(prog['training_eta_sec'])}）" if prog.get("training_eta_sec") is not None else "（当前速度测量中）"))
    if prog["dev300"]["done_jobs"] == 44:
        dev_txt = f"已完成（44/44，13200/13200 tasks）"
    elif prog["dev300"]["eta_sec"] is not None:
        dev_txt = f"{prog['dev300']['eta_finish']}（已完成任务{prog['dev300']['done_tasks']}/13200，实测吞吐{prog['dev300']['rate_tasks_per_sec']:.4f} tasks/s，按当前并发实测）"
    else:
        dev_txt = "待全部续训完成并启动后按实测速度更新（当前未虚构）"
    L.append(f"- 全部Dev-300 C1筛选完成：{dev_txt}")
    if prog["val_seen"]["done_jobs"] == 4:
        vs_txt = "已完成（4/4，9992/9992 tasks）"
    elif prog["val_seen"]["eta_sec"] is not None:
        vs_txt = f"{prog['val_seen']['eta_finish']}（已完成任务{prog['val_seen']['done_tasks']}/9992，实测吞吐{prog['val_seen']['rate_tasks_per_sec']:.4f} tasks/s，按当前并发实测）"
    else:
        vs_txt = "待Dev-300 C1选定并启动后按实测速度更新（当前未虚构）"
    L.append(f"- 全部Val-Seen完成：{vs_txt}")
    if prog.get("all_eval_done"):
        fin_txt = "正在执行最终统计/图表/报告/GitHub推送；按前序实验实测最终阶段约30–60分钟，完成后精确更新"
    else:
        fin_txt = "待全部Val-Seen完成后约30–60分钟（基于前序实验实测最终阶段耗时；届时按实际更新）"
    L.append(f"- 报告生成与GitHub推送：{fin_txt}")
    L += ["", "四、异常"]
    if prog["anomalies"]:
        for x in prog["anomalies"][-8:]:
            L.append(f"- {x}")
    else:
        L.append("- 无异常（自有训练/评估进程与report/watchdog心跳正常；未触碰其他用户/实验）")
    if prog["training"] and all(v["done"] for v in prog["training"].values()):
        L.append("- 备注：四算法严格续训均已完成 Episode 6000；后续仅执行授权的Dev-300 C1与Val-Seen闭环评估。")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    bl.ensure_dirs()
    prog = collect(args.trigger)
    if args.report:
        txt = render(prog)
        prog["report_path"] = str(MONITOR / "latest.md")
        prog["report_text"] = txt
        bl.write_text_atomic(MONITOR / "latest.md", txt)
        bl.write_text_atomic(MONITOR / "progress_latest.md", txt)
        bl.write_text_atomic(MONITOR / f"PROGRESS_{bl.now_bjt_compact()}.md", txt)
        bl.write_json_atomic(MONITOR / "report_state.json", {
            "time": bl.now_bjt(), "epoch": prog["epoch"], "trigger": args.trigger,
            "report_path": str(MONITOR / "latest.md"),
            "status": prog.get("ops_status"), "all_eval_done": prog.get("all_eval_done")})
        bl.write_json_atomic(MONITOR / "progress.json", prog)
        bl.write_json_atomic(bl.ROOT / "progress.json", prog)
        if not args.quiet:
            print(txt)
    else:
        bl.write_json_atomic(MONITOR / "progress.json", prog)
        if not args.quiet:
            print(json.dumps({k: prog.get(k) for k in ("time", "started_epoch", "ops_status", "training_eta_finish")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
