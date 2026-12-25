#!/usr/bin/env python3
"""Status, progress, dashboard, and 30-min report generation for K11-A-PPO-Diagnostic."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

OWN_MARKERS = ("k11a_ppo_diagnostic", "diag_traj_worker.py", "diag_branch_worker.py",
               "diag_perturbation.py", "diag_analysis.py", "diag_plot", "diag_finalize.py")
ACTIVE_JOB_IDS = [
    "det_ep1000_s42", "det_ep2000_s42", "det_ep3000_s42", "det_ep4000_s42", "det_ep5000_s42", "det_ep6000_s42",
    "seml_ep6000_s42", "stoch_ep6000_s101", "stoch_ep6000_s102", "stoch_ep6000_s103",
]


def gpu_snapshot():
    out = {"time": dc.now_bjt(), "gpus": [], "compute_apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        uuid_map = {}
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                g = {"index": int(parts[0]), "name": parts[1], "uuid": parts[2], "util_pct": float(parts[3]),
                     "mem_used_mib": float(parts[4]), "mem_total_mib": float(parts[5]), "mem_free_mib": float(parts[6]),
                     "temp_c": float(parts[7])}
                out["gpus"].append(g); uuid_map[parts[2]] = g["index"]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                out["compute_apps"].append({
                    "gpu_index": uuid_map.get(parts[0]), "pid": int(float(parts[1])),
                    "process_name": parts[2], "used_memory_mib": float(parts[3]),
                })
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def proc_scan():
    own = []
    # Exclude the current process and its ancestor chain (e.g. invoking shell/finalizer)
    # so self/launcher command lines containing the experiment path are never reported.
    anc = set()
    try:
        pid = os.getpid()
        while pid and pid > 1:
            anc.add(pid)
            try:
                stat_txt = Path(f"/proc/{pid}/stat").read_text()
                after = stat_txt.rsplit(")", 1)[1].split()
                pid = int(after[1])
            except Exception:
                break
    except Exception:
        pass
    try:
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            if int(p.name) in anc:
                continue
            try:
                raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
                if not raw:
                    continue
                uid = p.stat().st_uid
                if uid != os.getuid():
                    continue
                if any(m in raw for m in OWN_MARKERS) and "diag_ops.py" not in raw and "diag_state.py" not in raw:
                    own.append({"pid": int(p.name), "cmd": raw.strip()[:500]})
            except Exception:
                continue
    except Exception:
        pass
    return own


def job_status(job_id):
    d = dc.JOBS / job_id
    jp = d / "journal.jsonl"
    n = 0
    if jp.exists():
        try:
            with open(jp, encoding="utf-8") as f:
                n = sum(1 for ln in f if ln.strip())
        except Exception:
            n = 0
    total = 300
    st = dc.load_json(d / "state.json", {}) or {}
    comp = (d / "DONE").exists()
    return {
        "job_id": job_id, "dir": str(d), "completed": int(n), "total": total,
        "pct": 100.0 * n / total if total else 0.0, "done": bool(comp),
        "rate_tasks_per_min": st.get("tasks_per_min") if isinstance(st, dict) else None,
        "eta_sec": (st.get("eta_sec") if isinstance(st, dict) else None),
    }


def build_status(report_text=False, trigger=""):
    gpu = gpu_snapshot()
    own = proc_scan()
    rt = dc.load_json(dc.DATA / "progress_runtime.json", {}) or {}
    comps = rt.get("components", {})
    jobs = []
    total_tasks = 0; done_tasks = 0; rates = []
    for jid in ACTIVE_JOB_IDS:
        js = job_status(jid)
        if js["completed"] or js["dir"] and Path(js["dir"]).exists():
            jobs.append(js)
            total_tasks += js["total"]; done_tasks += js["completed"]
            if js["rate_tasks_per_min"]:
                rates.append(float(js["rate_tasks_per_min"]))
    stages = dc.load_json(dc.DATA / "stage_progress.json", {}) or {}
    branches = dc.load_json(dc.DATA / "branch_progress.json", {}) or {}
    start = dc.load_json(dc.DATA / "audit_start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    elapsed = time.time() - start_epoch
    # stage completion estimate
    traj_total = 3000
    traj_frac = min(1.0, done_tasks / traj_total) if traj_total else 0.0
    # stage list weights rough
    stage_items = {
        "S1_audit": bool((dc.DATA / "ppo_implementation_audit.json").exists()),
        "S2_trajectories": done_tasks >= traj_total,
        "S3_branch": bool((dc.DATA / "branch_analysis_done.json").exists()),
        "S4_analysis": bool((dc.DATA / "analysis_done.json").exists() or (dc.DATA / "report_done.json").exists()),
        "S5_plots": bool((dc.PLOTS / "plots_manifest.json").exists()),
        "S6_final_report_push": bool((dc.FINAL / "FINAL_ALL_DONE").exists() or (dc.FINAL / "FINAL_VERIFICATION.json").exists()),
    }
    done_stages = sum(1 for v in stage_items.values() if v)
    overall_pct = 100.0 * (done_stages / len(stage_items))
    # eta heuristic based on active jobs rate and remaining stages
    remaining_tasks = max(0, traj_total - done_tasks)
    active_jobs = len([o for o in own if "diag_traj_worker.py" in o["cmd"]])
    avg_rate = (sum(rates) / len(rates)) if rates else 15.0
    eta_traj_sec = remaining_tasks / max(avg_rate * max(active_jobs, 1), 1.0) * 60.0 if remaining_tasks > 0 else 0.0
    eta_total = eta_traj_sec + 1800.0  # rough branch+analysis+figures+report reserved
    own_pids = {o["pid"] for o in own}
    apps = []
    for a in gpu["compute_apps"]:
        a2 = dict(a); a2["is_our_experiment"] = a["pid"] in own_pids
        # map pid to job if possible
        job_map = None
        for jid in ACTIVE_JOB_IDS:
            sj = dc.load_json(dc.JOBS / jid / "state.json", {}) or {}
            if isinstance(sj, dict) and int(sj.get("pid", -1)) == a["pid"]:
                job_map = jid; break
        a2["job_id"] = job_map
        apps.append(a2)
    status = {
        "schema": "k11a_ppo_diagnostic_status_v1",
        "generated_at": dc.now_bjt(), "generated_epoch": time.time(),
        "trigger": trigger,
        "experiment_started_at": start.get("started_at"), "elapsed_sec": elapsed, "elapsed_h": elapsed / 3600.0,
        "stage_items": stage_items, "completed_stages": done_stages, "total_stages": len(stage_items),
        "overall_progress_pct": overall_pct,
        "trajectory_progress": {"completed_tasks": done_tasks, "planned_tasks": traj_total,
                                "pct": 100.0 * done_tasks / traj_total, "jobs": jobs,
                                "active_traj_workers": active_jobs},
        "branch_progress": branches,
        "components_runtime": comps,
        "own_processes": own,
        "gpu": gpu, "compute_apps": apps,
        "eta": {"trajectory_eta_min": eta_traj_sec / 60.0 if remaining_tasks > 0 else 0.0,
                "total_eta_min_rough": eta_total / 60.0},
        "anomalies": dc.load_json(dc.SLOG / "watchdog_state.json", {}) or {},
    }
    dc.write_json_atomic(dc.DATA / "status_runtime.json", status)
    # root STATUS.md / progress.json
    lines = [
        "# K11-A-PPO-Diagnostic STATUS", "",
        f"- 生成时间：{dc.now_bjt()}",
        f"- 累计运行：{elapsed/3600.0:.2f} h；总体阶段进度：{overall_pct:.1f}%（{done_stages}/{len(stage_items)}）",
        f"- 轨迹任务：{done_tasks}/{traj_total}（{100.0*done_tasks/traj_total:.1f}%）；活跃轨迹 worker：{active_jobs}",
        f"- 分支状态：{json.dumps(branches, ensure_ascii=False)}",
        f"- 异常/修复：{json.dumps(status['anomalies'], ensure_ascii=False)[:600]}", "",
        "## Stages", "",
    ]
    for k, v in stage_items.items():
        lines.append(f"- {k}: {'DONE' if v else 'PENDING/RUNNING'}")
    lines += ["", "## Jobs", ""]
    for j in jobs:
        lines.append(f"- {j['job_id']}: {j['completed']}/{j['total']} ({j['pct']:.1f}%) done={j['done']} rate={j['rate_tasks_per_min']}")
    lines += ["", "## GPU", ""]
    for g in gpu["gpus"]:
        ours = [a for a in apps if a["gpu_index"] == g["index"] and a["is_our_experiment"]]
        others = [a for a in apps if a["gpu_index"] == g["index"] and not a["is_our_experiment"]]
        lines.append(f"- GPU{g['index']} {g['name']}: util={g['util_pct']}%, mem={g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f}MiB free={g['mem_free_mib']:.0f}MiB temp={g['temp_c']}C; ours={[ (a['pid'], a['job_id'], a['used_memory_mib']) for a in ours]}; others={[(a['pid'], a['process_name'], a['used_memory_mib']) for a in others]}")
    lines += ["", "## Own processes", ""]
    for o in own:
        lines.append(f"- pid={o['pid']} cmd=`{o['cmd'][:180]}`")
    dc.write_text_atomic(dc.ROOT / "STATUS.md", "\n".join(lines) + "\n")
    dc.write_json_atomic(dc.ROOT / "progress.json", status)
    # 30min report if requested
    if report_text:
        rep_lines = [
            "# K11-A-PPO-Diagnostic 自动进展报告", "",
            f"【当前时间】{dc.now_bjt()}",
            f"【累计运行时间】{elapsed/3600.0:.2f} h（{elapsed/60.0:.1f} min）",
            "", "【总体进度】",
            f"- 已完成阶段：{', '.join(k for k,v in stage_items.items() if v) or '无'}",
            f"- 正在运行阶段：{', '.join(k for k,v in stage_items.items() if not v)[:300]}",
            f"- 总体完成百分比：{overall_pct:.1f}%（{done_stages}/{len(stage_items)}）",
            "", "【Dev-300 进度】",
        ]
        for j in jobs:
            rep_lines.append(f"- {j['job_id']}: {j['completed']}/{j['total']} ({j['pct']:.1f}%) done={j['done']} rate={j['rate_tasks_per_min']}")
        rep_lines += [
            "", "【反事实分支实验】",
            f"- {json.dumps(branches, ensure_ascii=False)}",
            "", "【当前阶段性发现】",
            f"- 运行时组件：{json.dumps(comps, ensure_ascii=False)[:1800]}",
            "（未完成统计结果不在此报告中冒充最终结果）",
            "", "【GPU 状态】",
        ]
        for g in gpu["gpus"]:
            ours = [a for a in apps if a["gpu_index"] == g["index"] and a["is_our_experiment"]]
            others = [a for a in apps if a["gpu_index"] == g["index"] and not a["is_our_experiment"]]
            rep_lines.append(f"- GPU{g['index']} {g['name']}：利用率 {g['util_pct']}%，显存 {g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB，空闲 {g['mem_free_mib']:.0f} MiB；本实验PID={[ (a['job_id'] or a['pid'] if False else a['pid'], a['job_id'], a['used_memory_mib']) for a in ours]}；其他用户={[(a['pid'], a['process_name'], a['used_memory_mib']) for a in others]}")
        rep_lines += [
            "", "【预计完成时间】",
            f"- 当前轨迹阶段 ETA：约 {eta_traj_sec/60.0:.1f} min（基于当前活跃 worker 速率，动态更新）",
            f"- 全部实验 ETA（含分支/分析/图表/报告/推送粗估）：约 {eta_total/60.0:.1f} min",
            f"- GitHub 最终推送 ETA：约 {(eta_traj_sec+1800.0)/60.0:.1f} min（粗估，完成后以实际为准）",
            "", "【异常情况及修复记录】",
            f"- {json.dumps(status['anomalies'], ensure_ascii=False)[:1200]}",
            "", "说明：本报告由持久化 ops 进程写入服务器报告目录与实验目录；聊天窗口实时推送取决于会话调度；所有数值均为真实运行状态扫描。",
        ]
        txt = "\n".join(rep_lines) + "\n"
        ts = time.strftime("%Y%m%d_%H%M%S")
        dc.write_text_atomic(dc.REPORTS / "PROGRESS_LATEST.md", txt)
        dc.write_text_atomic(dc.REPORTS / f"PROGRESS_REPORT_{ts}.md", txt)
        dc.write_text_atomic(dc.ROOT / "reports" / "PROGRESS_LATEST.md", txt)
        dc.write_text_atomic(dc.SLOG / "PROGRESS_LATEST.md", txt)
        dc.write_json_atomic(dc.SLOG / "last_report.json", {"time": dc.now_bjt(), "epoch": time.time(), "trigger": trigger})
    return status


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--report", action="store_true"); ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    st = build_status(report_text=args.report, trigger=args.trigger)
    print(json.dumps({"ok": True, "overall_pct": st["overall_progress_pct"], "traj": st["trajectory_progress"]["completed_tasks"]}, ensure_ascii=False))
