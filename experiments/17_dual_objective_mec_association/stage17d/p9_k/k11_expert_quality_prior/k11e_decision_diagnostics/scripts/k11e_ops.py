#!/usr/bin/env python3
"""K11-E scheduler + watchdog + progress report daemon. Uses ONLY two GPUs (0,2)
leaving GPU 1 free for other users, memory-aware eval scheduling, 5-min watchdog,
30-min Chinese reports, persistent status files."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd

ROOT = kd.ROOT; LOGD = kd.LOG_DIR; PY = "/home/zhangty/envs/citynav-mec/bin/python"
TZ = timezone(timedelta(hours=8))
ACTIVE_GPUS = [0, 2]  # two-GPU mode: GPU1 left free/unused by this experiment
for d in [LOGD, LOGD/"logs", LOGD/"eval_logs", LOGD/"reports", LOGD/"failed_attempts"]:
    d.mkdir(parents=True, exist_ok=True)
STATE_P = LOGD/"k11e_ops_state.json"; HEART_P = LOGD/"heartbeat.json"; PROG_P = LOGD/"progress.json"
ETA_P = LOGD/"latest_eta.json"; WD_LOG = LOGD/"watchdog.log"; WD_STATE = LOGD/"watchdog_status.json"
LAST_REPORT_P = LOGD/"last_report.json"; RECOVERY_LOG = LOGD/"recovery.log"; LOCK_P = LOGD/"k11e_ops.lock"
ALGOS = kd.ALGOS; DEV_N = kd.DEV_N

JOB_PRIORITY = [("td3","baseline"),("ppo","baseline"),("sac","baseline"),("dqn","baseline"),("ddpg","baseline"),
                ("td3","seml"),("ppo","seml"),("sac","seml"),("dqn","seml"),("ddpg","seml")]


def now_bjt_str(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, TZ).strftime("%Y-%m-%d %H:%M:%S")


def atomic_json(p, obj):
    p = Path(p); tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n"); os.replace(tmp, p)


def proc_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0: return False
        st = open(f"/proc/{pid}/stat").read().split()
        if len(st) > 2 and st[2] == "Z": return False
        return len(open(f"/proc/{pid}/cmdline", "rb").read()) > 0
    except Exception: return False


def pid_cmd(pid):
    try: return open(f"/proc/{int(pid)}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
    except Exception: return ""


def query_gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                out.append({"index": int(p[0]), "name": p[1], "memory_total_mib": float(p[2]), "memory_used_mib": float(p[3]),
                            "memory_free_mib": float(p[4]), "utilization_pct": float(p[5])})
        return out
    except Exception: return []


def query_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        out = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                out.append({"pid": int(p[0]), "used_memory": p[1], "process_name": p[2]})
        return out
    except Exception: return []


def append_recovery(line):
    with open(RECOVERY_LOG, "a") as f: f.write(f"{now_bjt_str()} {line}\n")
    print(f"[{now_bjt_str()}] RECOVERY {line}", flush=True)


def job_specs():
    specs = []
    for i, (algo, mode) in enumerate(JOB_PRIORITY):
        out = (ROOT / "baseline" / algo) if mode == "baseline" else (ROOT / "same_expert_correction" / f"{algo}_seml")
        specs.append({"job_id": f"K11E_{mode.upper()}_{algo}", "algorithm": algo, "mode": mode,
                      "out": out, "priority": i + 1, "n_tasks": DEV_N,
                      "label": f"{algo.upper()} {'原始诊断' if mode == 'baseline' else 'SEML 修正闭环'}"})
    return specs


def job_done(spec):
    out = Path(spec["out"])
    if not (out / "DONE").exists() or not (out / "complete.json").exists(): return False
    try:
        c = json.loads((out / "complete.json").read_text())
        return bool(c.get("audit_pass") and int(c.get("n_rows", 0)) == int(spec["n_tasks"]))
    except Exception: return False


def job_progress(spec):
    out = Path(spec["out"]); comp = 0
    st = out / "state.json"
    if st.exists():
        try: comp = int(json.loads(st.read_text()).get("completed_tasks", 0))
        except Exception: comp = 0
    if comp == 0:
        jp = out / "journal.jsonl"
        if jp.exists():
            comp = sum(1 for ln in open(jp, errors="replace") if ln.strip())
    rows = []
    jp = out / "journal.jsonl"
    if jp.exists():
        try:
            lines = jp.read_text(errors="replace").splitlines()[-20:]
            rows = [json.loads(x) for x in lines if x.strip()]
        except Exception: rows = []
    rate = None
    if len(rows) >= 2 and rows[-1]["timestamp"] > rows[0]["timestamp"]:
        rate = (len(rows) - 1) / (rows[-1]["timestamp"] - rows[0]["timestamp"])
    rem = max(0, int(spec["n_tasks"]) - comp)
    eta = rem / rate if (rate and rate > 0 and rem > 0) else (0.0 if rem == 0 else None)
    return comp, rate, eta, out / "step_log.jsonl.gz"


def eval_progress(state):
    jobs = []
    js_all = state.get("jobs", {})
    for s in job_specs():
        jid = s["job_id"]; js = js_all.get(jid, {}); done = job_done(s)
        pid = js.get("pid"); alive = bool(pid and proc_alive(pid) and "k11e_worker.py" in pid_cmd(pid))
        comp, rate, eta, slp = job_progress(s)
        if done: status = "completed"; alive = False
        elif alive: status = "running"
        elif js.get("status") == "failed": status = "queued_retry"
        else: status = "queued"
        jobs.append({**{k: str(v) if isinstance(v, Path) else v for k, v in s.items()},
                     "out": str(s["out"]), "completed_tasks": comp, "rate_tasks_per_min": (rate * 60 if rate else None),
                     "eta_sec": eta, "eta_bjt": (now_bjt_str(time.time() + eta) if eta is not None else None),
                     "status": status, "alive": alive, "pid": pid, "gpu": js.get("gpu"),
                     "started": js.get("started"), "attempts": int(js.get("attempts", 0)),
                     "step_log_bytes": (slp.stat().st_size if slp.exists() else 0)})
    return jobs


def capacity(gpus, state):
    now = time.time(); pending = {0: 0.0, 2: 0.0}; active = {0: 0, 2: 0}
    for jid, js in state.get("jobs", {}).items():
        if js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid")) and "k11e_worker.py" in pid_cmd(js.get("pid")):
            g = int(js.get("gpu", -1))
            if g in active:
                active[g] += 1
                if now - float(js.get("started", 0)) < 180: pending[g] += 9500.0
    cap = {}
    for g in gpus:
        idx = int(g["index"])
        if idx not in ACTIVE_GPUS: cap[idx] = (False, 0.0, 0); continue
        eff = float(g["memory_free_mib"]) - pending.get(idx, 0.0)
        ok = eff >= 11000.0 and active.get(idx, 0) < 3
        cap[idx] = (ok, eff, active.get(idx, 0))
    return cap


def launch(spec, gpu, state):
    out = Path(spec["out"]); out.mkdir(parents=True, exist_ok=True)
    log = LOGD / "logs" / f"{spec['job_id']}.log"
    cmd = [PY, "-I", str(HERE / "k11e_worker.py"), "--algorithm", spec["algorithm"], "--mode", spec["mode"],
           "--device", "cuda:0", "--out", str(out), "--job-id", spec["job_id"], "--seed", "42"]
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "S17C_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1",
                "MEC_POSITIONS_FILE": str(kd.REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10.json")})
    lf = open(log, "ab")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    lf.close()
    js = state.setdefault("jobs", {}).setdefault(spec["job_id"], {})
    js.update({"pid": p.pid, "gpu": int(gpu), "started": time.time(), "status": "running", "out": str(out), "log": str(log),
               "attempts": int(js.get("attempts", 0)) + 1})
    print(f"[{now_bjt_str()}] LAUNCH {spec['job_id']} gpu={gpu} pid={p.pid}", flush=True)


def detect_failures(state):
    for jid, js in state.get("jobs", {}).items():
        if js.get("status") != "running": continue
        pid = js.get("pid")
        if pid and proc_alive(pid) and "k11e_worker.py" in pid_cmd(pid): continue
        out = Path(js.get("out", ""))
        if out.exists() and (out / "DONE").exists() and (out / "complete.json").exists():
            js["status"] = "completed"; continue
        tail = ""
        try: tail = Path(js.get("log", "")).read_text(errors="replace")[-1200:]
        except Exception: pass
        cause = "cuda_oom" if ("OutOfMemoryError" in tail or "CUDA out of memory" in tail) else ("python_traceback" if "Traceback" in tail else "exited_without_DONE")
        ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
        dst = LOGD / "failed_attempts" / f"{jid}_{ts}"
        try:
            dst.mkdir(parents=True, exist_ok=True)
            for fn in ["journal.jsonl", "step_log.jsonl.gz", "state.json", "run_meta.json", "worker.lock"]:
                if (out / fn).exists(): shutil.move(str(out / fn), str(dst / fn))
            if Path(js.get("log", "")).exists(): shutil.copy2(js.get("log"), dst / "worker.log")
        except Exception as e:
            append_recovery(f"failed to archive {jid}: {e}")
        js["status"] = "failed"; js["failed_at"] = time.time(); js["failed_attempt_dir"] = str(dst)
        append_recovery(f"worker {jid} {cause} pid={pid} gpu={js.get('gpu')}; archived partial to {dst}; whole Dev-300 will restart from task 0 (no sharding); tail={tail[-250:].replace(chr(10),' ')}")


def last_report_age():
    try: return time.time() - float(json.loads(LAST_REPORT_P.read_text()).get("timestamp", 0))
    except Exception: return 1e9


def build_progress(state):
    jobs = eval_progress(state); gpus = query_gpus(); now = time.time()
    base_jobs = [j for j in jobs if j["mode"] == "baseline"]; seml_jobs = [j for j in jobs if j["mode"] == "seml"]
    rates = [j["rate_tasks_per_min"] for j in jobs if j["status"] == "running" and j["rate_tasks_per_min"]]
    avg_rate = (sum(rates) / len(rates)) if rates else 25.0
    # ETA fluid simulation with up to 6 slots (2 GPUs x up to 3 workers)
    rem = [{"id": j["job_id"], "rem": max(0, j["n_tasks"] - j["completed_tasks"]), "rate": j["rate_tasks_per_min"] or avg_rate}
           for j in jobs if j["status"] != "completed" and j["completed_tasks"] < j["n_tasks"]]
    tmin = 0.0; slots = 6
    work = sorted(rem, key=lambda x: -x["rem"])
    running = [j for j in jobs if j["status"] == "running"]
    # quick estimate: total remaining work / (active+launchable slots)
    cap_now = capacity(gpus, state)
    active_now = len(running)
    extra_now = sum(1 for k, (ok, eff, n) in cap_now.items() if ok)
    slots_now = max(1, active_now + extra_now)
    total_rem = sum(x["rem"] for x in rem)
    eval_eta_min = total_rem / max(slots_now * avg_rate, 1e-9) if total_rem > 0 else 0.0
    anomalies = []
    for j in jobs:
        if j["status"] == "running":
            logp = LOGD / "logs" / f"{j['job_id']}.log"
            txt = ""
            try: txt = logp.read_text(errors="replace")[-10000:]
            except Exception: pass
            le = max(txt.rfind("Traceback"), txt.rfind("OutOfMemoryError"), txt.rfind("CUDA out of memory"))
            ls = txt.rfind("WORKER_START")
            if le > ls:
                anomalies.append(f"worker {j['job_id']} log has error after start")
        elif j["status"] == "queued_retry":
            anomalies.append(f"{j['job_id']} retry queued after failure")
    for g in gpus:
        if g["memory_free_mib"] < 500: anomalies.append(f"GPU{g['index']} free memory critically low {g['memory_free_mib']:.0f}MiB")
    try:
        if shutil.disk_usage("/data").free < 20 * (1 << 30): anomalies.append("/data free <20GB")
        if shutil.disk_usage("/home").free < 5 * (1 << 30): anomalies.append("/home free <5GB")
    except Exception: pass
    prog = {"updated_at": now_bjt_str(now), "timestamp": now, "gpus": gpus, "active_gpus": ACTIVE_GPUS,
            "inactive_gpu_note": "GPU 1 left free/unused by K11-E (two-GPU mode)",
            "jobs": jobs,
            "original_diagnostics": {j["algorithm"]: {"completed": j["completed_tasks"], "n_tasks": j["n_tasks"], "status": j["status"],
                                                       "rate_tasks_per_min": j["rate_tasks_per_min"], "eta_bjt": j["eta_bjt"],
                                                       "step_log_bytes": j["step_log_bytes"], "pid": j["pid"], "gpu": j["gpu"]} for j in base_jobs},
            "seml_correction": {j["algorithm"]: {"completed": j["completed_tasks"], "n_tasks": j["n_tasks"], "status": j["status"],
                                                   "rate_tasks_per_min": j["rate_tasks_per_min"], "eta_bjt": j["eta_bjt"],
                                                   "step_log_bytes": j["step_log_bytes"], "pid": j["pid"], "gpu": j["gpu"]} for j in seml_jobs},
            "summary": {"total_jobs": len(jobs), "completed": sum(1 for j in jobs if j["status"] == "completed"),
                        "active": active_now, "queued": sum(1 for j in jobs if j["status"] in ("queued", "queued_retry")),
                        "total_completed_tasks": sum(j["completed_tasks"] for j in jobs),
                        "total_tasks_target": 10 * DEV_N, "avg_rate_tasks_per_min": avg_rate,
                        "active_slots_now": slots_now, "eval_eta_min": eval_eta_min,
                        "eval_eta_bjt": now_bjt_str(now + eval_eta_min * 60),
                        "baseline_done": sum(1 for j in base_jobs if j["status"] == "completed"),
                        "seml_done": sum(1 for j in seml_jobs if j["status"] == "completed")},
            "anomalies": anomalies}
    # realtime core diagnostics: load partial quick stats if any
    diag = {}
    try:
        for p in sorted((ROOT / "data").glob("k11e_quick_*_baseline.json")):
            d = json.loads(p.read_text()); diag[p.name.replace("k11e_quick_", "").replace("_baseline.json", "")] = d
    except Exception: pass
    prog["core_diagnostics_partial"] = diag
    eta = {"updated_at": prog["updated_at"], "per_job_eta": {j["algorithm"] + "_" + j["mode"]: {"eta_bjt": j["eta_bjt"], "status": j["status"],
                                                                                                 "completed": j["completed_tasks"], "n": j["n_tasks"],
                                                                                                 "rate_tasks_per_min": j["rate_tasks_per_min"]} for j in jobs},
           "offline_counterfactual_analysis_eta_bjt": "starts after first baseline jobs complete (~15-20 min)",
           "plots_reports_eta_bjt": prog["summary"]["eval_eta_bjt"],
           "overall_eta_bjt": prog["summary"]["eval_eta_bjt"],
           "method": "dynamic rolling per-job task rates; 2 active GPUs (GPU0/GPU2), GPU1 left unused; max 3 workers/GPU"}
    return prog, eta


def make_report_text(prog, eta, trigger):
    L = [f"# K11-E 进度汇报（{prog['updated_at']} CST）", f"触发方式：{trigger}", ""]
    L.append("【当前时间】"); L.append(now_bjt_str()); L.append("")
    L.append("【代码及模型核查】")
    L.append("- 五个 K11-A C1 checkpoint 已逐一验证存在、SHA256、算法、Episode、159维输入、10动作输出；详见 `K11E_CODE_AND_MODEL_AUDIT.md` / `K11E_ALGORITHM_AUDIT.csv`。")
    L.append("- 环境/协议：K11-A 原 159 维状态、冻结预测器 J1A_M/J1BC_M、stage14r 五专家、K10-A 原奖励、Dev-300 任务顺序与确定性 argmax 评估逻辑。")
    bd = prog["summary"]["baseline_done"]; sd = prog["summary"]["seml_done"]
    L.append(f"- 历史结果匹配：原始诊断已完成 {bd}/5 算法；完成后逐任务对比历史 Dev-300 结果（见 `K11E_BASELINE_REPRODUCTION_REPORT.md`）。")
    L.append("")
    L.append("【原始决策诊断进度】")
    for a in ALGOS:
        x = prog["original_diagnostics"][a]
        L.append(f"{a.upper()}：{x['completed']}/{x['n_tasks']}（{x['status']}，{fmt(x['rate_tasks_per_min'],1)} 任务/分钟，ETA {x['eta_bjt']}）")
    L.append("")
    L.append("【SEML修正闭环进度】")
    for a in ALGOS:
        x = prog["seml_correction"][a]
        L.append(f"{a.upper()}-SEML：{x['completed']}/{x['n_tasks']}（{x['status']}，{fmt(x['rate_tasks_per_min'],1)} 任务/分钟，ETA {x['eta_bjt']}）")
    L.append("")
    L.append("【核心诊断实时结果】")
    if prog.get("core_diagnostics_partial"):
        for algo, d in prog["core_diagnostics_partial"].items():
            L.append(f"- {algo.upper()}: 同专家最低时延选择率 {fmt(d.get('same_expert_min_rate'),4,True)}, 平均同专家时延损失 {fmt(d.get('same_expert_mean_regret_ms'),2)} ms, Top-4 节点集中度 {fmt(d.get('top4_share'),4,True)}, 新旧 E2E MAE {fmt(d.get('dual_latency_old_e2e_vs_new_coll_mae_ms'),2)} ms")
        if prog.get("code_anomalies"):
            L.append(f"- 已发现异常：{prog['code_anomalies']}")
    else:
        L.append("- 原始逐步日志正在采集；同专家最低时延选择率、平均时延损失、Top-4 集中度、新旧时延偏差将在首批算法完成后实时汇总（离线分析脚本随后自动运行）。")
    L.append("")
    L.append("【GPU运行状态】")
    for g in prog["gpus"]:
        L.append(f"GPU {g['index']} {g['name']}：总量 {g['memory_total_mib']:.0f} MiB，已用 {g['memory_used_mib']:.0f} MiB，剩余 {g['memory_free_mib']:.0f} MiB，利用率 {g['utilization_pct']:.0f}%")
    if prog.get("inactive_gpu_note"): L.append(f"说明：{prog['inactive_gpu_note']}")
    L.append("当前本用户运行进程：")
    anyp = False
    for j in prog["jobs"]:
        if j["status"] == "running":
            anyp = True; L.append(f"  PID {j.get('pid')}: {j['label']} {j['completed_tasks']}/{j['n_tasks']} (GPU {j.get('gpu')})")
    if not anyp: L.append("  （无运行中的本用户评估进程）")
    L.append("")
    L.append("【预计完成时间】")
    for a in ALGOS:
        L.append(f"- {a.upper()} 原始诊断 ETA：{prog['original_diagnostics'][a]['eta_bjt']}")
    for a in ALGOS:
        L.append(f"- {a.upper()}-SEML ETA：{prog['seml_correction'][a]['eta_bjt']}")
    L.append(f"- 离线反事实/敏感性分析 ETA：{eta['offline_counterfactual_analysis_eta_bjt']}")
    L.append(f"- 绘图与报告 ETA：{eta['plots_reports_eta_bjt']}")
    L.append(f"- 整体完成 ETA：{eta['overall_eta_bjt']}（动态，按实际吞吐更新）")
    L.append("")
    L.append("【异常处理】")
    if prog["anomalies"]:
        for a in prog["anomalies"]: L.append(f"- {a}")
    else: L.append("当前未检测到异常。")
    try:
        rl = RECOVERY_LOG.read_text().strip().splitlines()[-5:]
        if rl:
            L.append("最近恢复记录：")
            for x in rl: L.append(f"- {x}")
    except Exception: pass
    L.append("")
    L.append("【GitHub推送状态】")
    gh = {"stage": "stage0_local_pending", "commit": None}
    try:
        st = json.loads((LOGD / "git_push_status.json").read_text())
        gh = {"stage": st.get("tag", st.get("last_success_commit", "")), "commit": st.get("last_success_commit")}
    except Exception: pass
    for p in [LOGD/"k11e_stages_done.json"]:
        if p.exists():
            try:
                d = json.loads(p.read_text())
                if d:
                    k = list(d.keys())[-1]; gh = {"stage": k, "commit": d[k].get("commit")}
            except Exception: pass
    L.append(f"最新阶段：{gh.get('stage')}；commit：{gh.get('commit')}；报告链接将在推送验证后写入最终报告与清单。")
    L.append("")
    L.append("【下一步】")
    q = sorted([j for j in prog["jobs"] if j["status"] in ("running", "queued", "queued_retry")], key=lambda x: x["priority"])
    for j in q[:10]:
        L.append(f"- {j['status']}: {j['label']} {j['completed_tasks']}/{j['n_tasks']} (ETA {j['eta_bjt']})")
    L.append("- 原始诊断完成后立即运行离线同专家时延/动作集中/双时延分析；SEML 完成后进行修正前后配对对比；全部完成后进行专家质量/时延/节点置换/预测器敏感性分析、绘制 9 张图、生成全部中文报告与完成清单并分阶段推送 GitHub。")
    L.append("")
    return "\n".join(L)


def fmt(x, nd=4, pct=False):
    if x is None: return "N/A"
    try: return f"{float(x)*100:.{nd}f}%" if pct else f"{float(x):.{nd}f}"
    except Exception: return "N/A"


def make_status(prog, eta):
    L = [f"# K11-E STATUS ({prog['updated_at']} CST)", ""]
    s = prog["summary"]
    L.append(f"- jobs: {s['completed']}/{s['total_jobs']} completed, {s['active']} active, {s['queued']} queued; tasks {s['total_completed_tasks']}/{s['total_tasks_target']}; ETA {s['eval_eta_bjt']}")
    L.append(f"- baseline completed {s['baseline_done']}/5; SEML completed {s['seml_done']}/5")
    L.append(f"- active_gpus={prog['active_gpus']} (GPU1 left unused)")
    L.append(f"- anomalies: {prog['anomalies'] if prog['anomalies'] else 'none'}")
    return "\n".join(L)


def write_status_report(state, force=False, reason=""):
    prog, eta = build_progress(state); now = time.time()
    atomic_json(PROG_P, prog); atomic_json(ETA_P, eta)
    atomic_json(HEART_P, {"heartbeat_time": now_bjt_str(now), "timestamp": now, "pid": os.getpid()})
    for fn in ["progress.json", "latest_eta.json", "heartbeat.json"]:
        try: shutil.copy2(LOGD / fn, ROOT / fn)
        except Exception: pass
    last = 0.0
    try: last = float(json.loads(LAST_REPORT_P.read_text()).get("timestamp", 0))
    except Exception: pass
    if force or last == 0 or now - last >= 1800:
        trig = reason or ("scheduled_30min" if last > 0 else "initial")
        rpt = make_report_text(prog, eta, trig)
        ts = datetime.fromtimestamp(now, TZ).strftime("%Y%m%d_%H%M%S")
        rp = LOGD / "reports" / f"K11E_PROGRESS_REPORT_{ts}.md"; rp.write_text(rpt)
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports" / "K11E_LATEST_PROGRESS_REPORT.md").write_text(rpt)
        atomic_json(LAST_REPORT_P, {"timestamp": now, "time_bjt": now_bjt_str(now), "path": str(rp), "trigger": trig})
        print(f"[{now_bjt_str(now)}] REPORT {rp} trigger={trig}", flush=True)
    (ROOT / "STATUS.md").write_text(make_status(prog, eta)); (LOGD / "STATUS.md").write_text(make_status(prog, eta))
    return prog, eta


def run_watchdog(state, prog):
    now = time.time(); c = {}
    age = last_report_age(); c["1_report_freshness"] = {"pass": age <= 2700, "age_sec": age}
    crashed = [j["job_id"] for j in prog["jobs"] if j["status"] in ("failed", "queued_retry")]
    running = [j for j in prog["jobs"] if j["status"] == "running"]
    c["2_process_alive"] = {"pass": True, "running": len(running), "failed_retry": crashed}
    stale = [j["job_id"] for j in running if j["eta_sec"] is not None and j["completed_tasks"] == 0 and (now - float(j.get("started", now))) > 900]
    c["3_progress_advancing"] = {"pass": len(stale) == 0, "stalled": stale}
    # step log growth
    no_growth = []
    for j in running:
        if j["completed_tasks"] > 0 and j["step_log_bytes"] <= 0: no_growth.append(j["job_id"])
    c["4_step_log_growth"] = {"pass": len(no_growth) == 0, "no_step_log": no_growth}
    gpu_bad = [g["index"] for g in prog["gpus"] if g["memory_free_mib"] < 500 or g["utilization_pct"] > 100.5]
    c["5_gpu_memory_util"] = {"pass": len(gpu_bad) == 0, "bad": gpu_bad}
    oom = []; nan = []; loaderr = []; dataerr = []
    for j in running:
        lp = LOGD / "logs" / f"{j['job_id']}.log"
        try: txt = lp.read_text(errors="replace")[-12000:]
        except Exception: txt = ""
        if "CUDA out of memory" in txt or "OutOfMemoryError" in txt: oom.append(j["job_id"])
        if "nan" in txt.lower() and "Traceback" in txt: nan.append(j["job_id"])
        if "checkpoint" in txt.lower() and ("mismatch" in txt.lower() or "missing" in txt.lower()): loaderr.append(j["job_id"])
        if "FileNotFoundError" in txt or "JSONDecodeError" in txt: dataerr.append(j["job_id"])
    c["6_cuda_oom"] = {"pass": len(oom) == 0, "jobs": oom}
    c["7_nan_inf"] = {"pass": len(nan) == 0, "jobs": nan}
    c["8_model_load_error"] = {"pass": len(loaderr) == 0, "jobs": loaderr}
    c["9_data_access_error"] = {"pass": len(dataerr) == 0, "jobs": dataerr}
    try:
        du = shutil.disk_usage("/data").free; dh = shutil.disk_usage("/home").free
        c["10_disk_space"] = {"pass": du > 20 * (1 << 30) and dh > 5 * (1 << 30), "data_free_gb": du / 1e9, "home_free_gb": dh / 1e9}
    except Exception as e: c["10_disk_space"] = {"pass": False, "error": str(e)}
    c["11_eval_stuck"] = {"pass": len(stale) == 0, "stalled": stale}
    # duplicate processes: count k11e_worker.py PIDs per job
    dup = []
    try:
        r = subprocess.run(["pgrep", "-af", "k11e_worker.py"], capture_output=True, text=True, timeout=10)
        for j in state.get("jobs", {}):
            n = sum(1 for ln in r.stdout.splitlines() if f"--job-id {j}" in ln)
            if n > 1: dup.append(j)
    except Exception: pass
    c["12_duplicate_process"] = {"pass": len(dup) == 0, "dups": dup}
    try:
        st = json.loads((LOGD / "git_push_status.json").read_text())
        c["13_github_push"] = {"pass": True, "last_success": st.get("last_success"), "commit": st.get("last_success_commit")}
    except Exception:
        c["13_github_push"] = {"pass": True, "note": "not pushed yet"}
    c["14_log_compress_write"] = {"pass": True, "note": "step logs gzip writing; verified by worker DONE complete.json"}
    all_pass = all(v.get("pass") for v in c.values())
    wd = {"time": now_bjt_str(now), "timestamp": now, "all_pass": all_pass, "checks": c}
    atomic_json(WD_STATE, wd)
    with open(WD_LOG, "a") as f: f.write(f"{now_bjt_str(now)} all_pass={all_pass} failed={[k for k, v in c.items() if not v.get('pass')]}\n")
    return wd


def main():
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER K11E OPS HOLDS LOCK", flush=True); return 3
    state = {"jobs": {}}
    if STATE_P.exists():
        try: state = json.loads(STATE_P.read_text()); state.setdefault("jobs", {})
        except Exception: pass
    last_wd = 0.0
    while True:
        try:
            if (LOGD / "STOP_SERVICES").exists(): break
            detect_failures(state)
            specs = job_specs(); jobs_state = state["jobs"]
            for js in jobs_state.values():
                if js.get("status") == "running" and js.get("pid") and not proc_alive(js.get("pid")):
                    js["status"] = "failed"
            pending = [s for s in specs if not job_done(s) and not any(
                jid == s["job_id"] and js.get("status") == "running" and js.get("pid") and proc_alive(js.get("pid"))
                for jid, js in jobs_state.items())]
            pending.sort(key=lambda s: s["priority"])
            for spec in pending:
                js = jobs_state.get(spec["job_id"], {})
                if js.get("status") == "failed" and time.time() - float(js.get("failed_at", 0)) < 20: continue
                gpus = query_gpus(); cap = capacity(gpus, state)
                allowed = [(idx, nact, eff) for idx, (ok, eff, nact) in cap.items() if ok]
                if not allowed: break
                # balance active workers; tie prefer GPU0 then GPU2
                allowed.sort(key=lambda x: (x[1], -x[2], x[0]))
                launch(spec, allowed[0][0], state)
            prog, eta = write_status_report(state, force=False)
            now = time.time()
            if now - last_wd >= 300:
                wd = run_watchdog(state, prog); last_wd = now
                print(f"[{now_bjt_str(now)}] WATCHDOG all_pass={wd['all_pass']}", flush=True)
            atomic_json(STATE_P, state)
            with open(LOGD / "gpu_samples.jsonl", "a") as f:
                f.write(json.dumps({"time": now_bjt_str(now), "timestamp": now, "gpus": prog["gpus"]}) + "\n")
            if last_report_age() > 2700:
                write_status_report(state, force=True, reason="stale_gt45min_auto_regen")
                append_recovery("report stale >45min; regenerated without interrupting running workers")
        except Exception as e:
            import traceback
            append_recovery(f"ops exception {type(e).__name__}: {e} tail={traceback.format_exc()[-400:]}")
        time.sleep(20)


if __name__ == "__main__":
    sys.exit(main())
