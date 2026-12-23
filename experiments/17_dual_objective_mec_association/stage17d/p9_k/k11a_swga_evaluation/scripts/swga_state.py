#!/usr/bin/env python3
"""Live SWGA progress, STATUS.md, progress.json and 30-min reports."""
from __future__ import annotations
import json, os, re, subprocess, time
from collections import defaultdict
from pathlib import Path
from swga_common import *  # noqa

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"; REPORTS = ROOT / "reports"
DATA.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
OPS = SERVER_RUN_ROOT / "ops"; OPS.mkdir(parents=True, exist_ok=True)
ARCHIVE = SERVER_LOG_ROOT / "archive"; ARCHIVE.mkdir(parents=True, exist_ok=True)
SWGA_OUT = SERVER_RUN_ROOT / "val_seen" / "swga"
PROGRESS_JSON = ROOT / "progress.json"
STATUS_MD = ROOT / "STATUS.md"
LATEST_REPORT = REPORTS / "PROGRESS_LATEST.md"
AUTO_REPORT = REPORTS / "AUTO_REPORT_LATEST.md"
SERVER_LATEST = SERVER_LOG_ROOT / "LATEST_REPORT.md"
LAST_REPORT_JSON = OPS / "last_report.json"
RECOVERY_LOG = OPS / "recovery_log.jsonl"
_METRIC_CACHE = {}


def log_recovery(kind, detail, cause="", fix="", recovered=None):
    rec = {"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail,
           "cause": cause, "fix": fix, "recovered": recovered}
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _read_complete_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def scan_swga_proc():
    procs = []
    for pid_s in os.listdir("/proc"):
        if not pid_s.isdigit(): continue
        pid = int(pid_s)
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
            if "swga_eval_worker.py" not in raw: continue
            args = raw.split("\x00")
            if "--out" not in args: continue
            out = args[args.index("--out") + 1] if args.index("--out") + 1 < len(args) else ""
            stat = Path(f"/proc/{pid}/stat").read_text().split()
            if stat[2] == "Z": continue
            procs.append({"pid": pid, "out": out, "state": stat[2]})
        except Exception:
            continue
    return procs


def gpu_snapshot(own_pids):
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free",
                                       "--format=csv,noheader,nounits"], text=True, timeout=15)
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                        "--format=csv,noheader,nounits"], text=True, timeout=15)
        gpus_info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=15)
    except Exception as e:
        return {"error": str(e), "gpus": []}
    uuid_to_idx = {}
    for line in gpus_info.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2: uuid_to_idx[parts[1]] = int(parts[0])
    gpus = {}
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 7: continue
        gpus[int(p[0])] = {"index": int(p[0]), "name": p[1], "uuid": p[2], "utilization_gpu_pct": float(p[3]),
                           "memory_used_mib": float(p[4]), "memory_total_mib": float(p[5]),
                           "memory_free_mib": float(p[6]), "own_procs": [], "other_procs": []}
    for line in apps.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4: continue
        uuid, pid, name, mem = p[0], int(p[1]), ",".join(p[2:-1]), float(p[-1])
        idx = uuid_to_idx.get(uuid)
        if idx is None or idx not in gpus: continue
        rec = {"pid": pid, "process_name": name, "used_memory_mib": mem}
        if pid in own_pids: gpus[idx]["own_procs"].append(rec)
        else: gpus[idx]["other_procs"].append(rec)
    return {"gpus": [gpus[k] for k in sorted(gpus)]}


def _read_journal_light(path, max_parse=None):
    p = Path(path)
    if not p.exists(): return [], None, None
    st = p.stat(); key = (str(p), st.st_size, st.st_mtime_ns)
    if key in _METRIC_CACHE: return _METRIC_CACHE[key]
    rows = []; first_ts = last_ts = None
    try:
        data = p.read_bytes()
        # ignore incomplete trailing line without modifying file
        lines = data.split(b"\n")
        for ln in lines:
            if not ln.strip(): continue
            try: r = json.loads(ln.decode("utf-8"))
            except Exception: break
            rows.append(r)
            ts = r.get("timestamp")
            if ts is not None:
                if first_ts is None: first_ts = float(ts)
                last_ts = float(ts)
    except Exception:
        pass
    out = (rows, first_ts, last_ts)
    _METRIC_CACHE[key] = out
    return out


def collect_progress():
    procs = scan_swga_proc()
    own_pids = {p["pid"] for p in procs}
    own_worker = [p for p in procs if str(Path(p["out"]).resolve()) == str(SWGA_OUT.resolve())]
    jp = SWGA_OUT / "journal.jsonl"
    rows, first_ts, last_ts = _read_journal_light(jp)
    state = _read_complete_json(SWGA_OUT / "state.json") or {}
    comp = _read_complete_json(SWGA_OUT / "complete.json")
    done_flag = (SWGA_OUT / "DONE").exists()
    n = len(rows)
    if comp and done_flag:
        status = "completed"; metrics = comp.get("metrics") or compute_extended_metrics(rows)
    elif own_worker:
        status = "running"; metrics = compute_extended_metrics(rows) if rows else {}
    elif done_flag and comp:
        status = "completed"; metrics = comp.get("metrics") or compute_extended_metrics(rows)
    elif n >= VAL_N and not comp:
        status = "needs_finalize"; metrics = compute_extended_metrics(rows)
    elif n > 0:
        status = "interrupted"; metrics = compute_extended_metrics(rows)
    else:
        status = "waiting"; metrics = {}
    rate_per_min = None; sec_per_task = None
    if n >= 2 and first_ts and last_ts and last_ts > first_ts:
        rate_per_min = (n - 1) / ((last_ts - first_ts) / 60.0)
        sec_per_task = (last_ts - first_ts) / (n - 1)
    # historical reference throughput K11-A RAGA-SR (same single continuous Val-Seen job protocol)
    hist_ref = {"job": "historical K11-A RAGA-SR Val-Seen", "elapsed_sec": 4896.8035,
                "n_tasks": 2498, "rate_per_min": 30.6077}
    rate_for_eta = rate_per_min if (rate_per_min and n >= 2) else hist_ref["rate_per_min"]
    est_source = "current_measured" if (rate_per_min and n >= 2) else "historical_K11A_RAGA_SR_reference"
    rem = max(0, VAL_N - n)
    eta_current_min = rem / rate_for_eta if rate_for_eta else None
    # all-stage ETA rough: analysis+plots+report+push ~20 min after closure
    eta_analysis_min = (eta_current_min + 25.0) if eta_current_min is not None else None
    eta_final_min = (eta_current_min + 40.0) if eta_current_min is not None else None
    start = _read_complete_json(DATA / "experiment_start.json") or {}
    prog = {
        "generated_at": now_bjt(), "generated_epoch": time.time(),
        "experiment": "k11a_swga_evaluation",
        "stage": ("全部完成" if (ROOT / "final_status/FINAL_ALL_DONE").exists() else
                  ("结果统计/绘图/GitHub推送" if (ROOT / "final_status/SWGA_RESULTS_READY").exists() or status == "completed" else
                   ("正式闭环测试" if status in ("running", "interrupted", "needs_finalize") else "准备/等待启动"))),
        "swga": {
            "status": status, "completed_tasks": n, "total_tasks": VAL_N,
            "progress_pct": 100.0 * n / VAL_N,
            "n_success": metrics.get("n_success"), "n_failure": metrics.get("n_failure"),
            "temp_sr": metrics.get("sr"), "temp_avg_reward": metrics.get("avg_reward"),
            "temp_l_succ_ms": metrics.get("success_avg_single_step_latency_ms"),
            "temp_c_succ_ms": metrics.get("success_avg_cumulative_latency_ms"),
            "temp_sle": metrics.get("sle"), "temp_sle_x100": metrics.get("sle_x100"),
            "metrics_complete": bool(status == "completed"),
            "rate_per_min": rate_per_min, "avg_sec_per_task": sec_per_task,
            "elapsed_from_first_row_sec": (last_ts - first_ts) if (first_ts and last_ts) else None,
            "last_update_time": state.get("last_update_time"),
            "last_completed_task_id": state.get("last_completed_task_id"),
            "active_pids": [p["pid"] for p in own_worker],
        },
        "gpu": gpu_snapshot(own_pids),
        "eta": {"eta_current_job_min": eta_current_min, "eta_analysis_done_min": eta_analysis_min,
                "eta_final_github_min": eta_final_min, "rate_source": est_source,
                "historical_reference": hist_ref, "note": "动态 ETA；任务完成前临时指标明确未完成"},
        "start": start,
    }
    return prog


def _fmt(x, nd=4):
    return "N/A" if x is None else f"{float(x):.{nd}f}"


def _fmtp(x, nd=2):
    return "N/A" if x is None else f"{100.0*float(x):.{nd}f}%"


def format_report(prog, trigger="scheduled"):
    now = prog["generated_at"]; s = prog["swga"]; eta = prog["eta"]
    incomplete = "" if s["metrics_complete"] else "【临时值，未完成】"
    lines = ["# K11-A SWGA 固定启发式 Val-Seen 完整闭环测试自动进展报告", "",
             f"- 当前时间（北京时间）：{now}（Asia/Shanghai）；触发：{trigger}",
             f"- 实验阶段：{prog['stage']}",
             f"- 整体进度：SWGA {s['completed_tasks']}/{s['total_tasks']}（{s['progress_pct']:.2f}%）；运行状态={s['status']}",
             "", "## SWGA 闭环进度",
             f"- 已完成任务数：{s['completed_tasks']} / {s['total_tasks']}",
             f"- 完成百分比：{s['progress_pct']:.2f}%",
             f"- 当前平均每条任务耗时：{('%.3f s/task' % s['avg_sec_per_task']) if s['avg_sec_per_task'] is not None else '测量中（需要≥2条任务）'}；实测吞吐={('%.2f tasks/min' % s['rate_per_min']) if s['rate_per_min'] is not None else '测量中'}",
             f"- 当前累计成功任务数：{s['n_success'] if s['n_success'] is not None else 'N/A'}（失败 {s['n_failure'] if s['n_failure'] is not None else 'N/A'}）",
             f"- 当前临时 SR：{_fmtp(s['temp_sr'], 2)} {incomplete}",
             f"- 当前临时平均奖励：{_fmt(s['temp_avg_reward'], 6)} {incomplete}",
             f"- 当前临时成功任务平均单步时延：{_fmt(s['temp_l_succ_ms'], 3)} ms {incomplete}",
             f"- 当前临时成功任务平均累积时延：{_fmt(s['temp_c_succ_ms'], 2)} ms {incomplete}",
             f"- 当前临时 SLE：{_fmt(s['temp_sle'], 6)}（SLE×100={_fmt(s['temp_sle_x100'], 4)}）{incomplete}",
             "", "## GPU 状态"]
    gpu = prog.get("gpu", {})
    if gpu.get("error"):
        lines.append(f"- nvidia-smi 错误：{gpu['error']}")
    for g in gpu.get("gpus", []):
        ours = "; ".join(f"PID {p['pid']} {p['process_name']} {p['used_memory_mib']:.0f}MiB" for p in g["own_procs"]) or "无"
        others = "; ".join(f"PID {p['pid']} {p['process_name']} {p['used_memory_mib']:.0f}MiB" for p in g["other_procs"]) or "无"
        lines.append(f"- GPU{g['index']} {g['name']}：利用率 {g['utilization_gpu_pct']:.0f}%，显存 已用 {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB（剩余 {g['memory_free_mib']:.0f} MiB）；本实验进程：{ours}；其他用户进程：{others}")
    lines += ["", "## 预计完成时间（动态）"]
    if eta.get("eta_current_job_min") is not None:
        lines.append(f"- 当前闭环测试预计完成：约 {eta['eta_current_job_min']:.1f} min 后（速率来源：{eta['rate_source']}；历史参考 K11-A RAGA-SR 30.61 tasks/min）")
        lines.append(f"- 全部数据分析预计完成：约 {eta['eta_analysis_done_min']:.1f} min 后（含指标重算/Bootstrap/绘图/报告）")
        lines.append(f"- 最终 GitHub 推送预计完成：约 {eta['eta_final_github_min']:.1f} min 后（含远端核验/验收/清理）")
    else:
        lines.append("- 测量中，暂不虚构精度")
    lines += ["", "## 当前异常及处理情况"]
    recs = []
    if RECOVERY_LOG.exists():
        try:
            recs = [json.loads(l) for l in RECOVERY_LOG.read_text().splitlines()[-8:] if l.strip()]
        except Exception: recs = []
    if recs:
        for r in recs[-5:]:
            lines.append(f"- [{r.get('time')}] {r.get('kind')}: {r.get('detail')}（原因：{r.get('cause')}；处理：{r.get('fix')}；恢复：{r.get('recovered')}）")
    else:
        lines.append("- 当前异常：无")
    lines += ["", "## 说明", "- 临时统计直接由当前 journal.jsonl 完整任务行计算，未完成前明确标注【临时值，未完成】；完成后切换为完整审计结果。", ""]
    return "\n".join(lines) + "\n"


def write_status_and_report(trigger="scheduled", force_report=False):
    prog = collect_progress()
    text = format_report(prog, trigger)
    tmp = PROGRESS_JSON.with_name(PROGRESS_JSON.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=2) + "\n"); os.replace(tmp, PROGRESS_JSON)
    for p in (STATUS_MD, LATEST_REPORT, SERVER_LATEST):
        t = p.with_name(p.name + f".tmp.{os.getpid()}")
        t.write_text(text); os.replace(t, p)
    now_epoch = time.time(); prev = _read_complete_json(LAST_REPORT_JSON) or {}
    if force_report or not prev.get("last_scheduled_report_epoch") or now_epoch - float(prev.get("last_scheduled_report_epoch", 0)) >= 1800:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now_epoch))
        rp = ARCHIVE / f"REPORT_{ts}.md"; rp.write_text(text)
        last = {"last_success_time": now_bjt(), "last_success_epoch": now_epoch,
                "last_scheduled_report_epoch": now_epoch, "last_trigger": trigger,
                "last_report_path": str(rp), "latest_path": str(SERVER_LATEST)}
        write_json_atomic(LAST_REPORT_JSON, last)
        try: AUTO_REPORT.write_text(text)
        except Exception: pass
    return prog, text


if __name__ == "__main__":
    p, t = write_status_and_report(trigger="manual", force_report=True)
    print(t)
