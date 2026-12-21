#!/usr/bin/env python3
"""Persistent scheduler/monitor/reporter for dqn_comparison (4 tasks, GPU0/GPU1,
2 processes per GPU). Launches fresh 0->6000 training, monitors, auto-recovers
from latest complete checkpoint, writes 30-min progress reports and independent logs."""
from __future__ import annotations
import fcntl, json, math, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ROOT = dc.ROOT; LOGD = dc.LOGD; SERVER_ROOT = dc.SERVER_ROOT
LOGD.mkdir(parents=True, exist_ok=True)
(LOGD / "reports").mkdir(exist_ok=True); (LOGD / "logs").mkdir(exist_ok=True)
STATE_P = LOGD / "ops_state.json"; LOCK_P = LOGD / "ops.lock"; HEART = LOGD / "ops_heartbeat.json"
GPU_ASSIGN = {"K10-A-DQN_standard": 0, "K11-A-DQN_standard": 0,
              "K10-A-DQN_dueling": 1, "K11-A-DQN_dueling": 1}
PY = "/home/zhangty/envs/citynav-mec/bin/python"
REPORT_INTERVAL = 1800


def now_bjt(): return dc.now_bjt()
def now_epoch(): return time.time()
def fmt_ts(ep): return datetime.fromtimestamp(ep, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S") if ep else None


def load_state():
    if STATE_P.exists():
        try: return json.loads(STATE_P.read_text())
        except Exception: pass
    st = {"started_at": now_bjt(), "started_epoch": now_epoch(), "tasks": {}, "samples": {},
          "last_report_epoch": 0, "last_report_file": None, "git": {}, "recoveries": []}
    for tid in dc.TASK_ORDER:
        st["tasks"][tid] = {"task_id": tid, "experiment": tid.rsplit("_", 1)[0],
                            "kind": tid.rsplit("_", 1)[1], "status": "queued",
                            "pid": None, "gpu": GPU_ASSIGN[tid], "attempts": 0,
                            "recovered_count": 0, "last_episode": 0, "new_done": 0,
                            "started_epoch": None, "last_progress_epoch": None,
                            "completed_at": None, "resume_checkpoint": None,
                            "last_failure": None, "last_failure_epoch": None}
    return st


def save_state(st):
    dc.atomic_json(STATE_P, st)
    dc.atomic_json(HEART, {"time": now_bjt(), "epoch": now_epoch(), "pid": os.getpid()})


def log_line(msg, recovery=False):
    line = f"[{now_bjt()}] {msg}"
    with open(LOGD / "ops.log", "a", encoding="utf-8") as f: f.write(line + "\n")
    if recovery:
        with open(LOGD / "recovery.log", "a", encoding="utf-8") as f: f.write(line + "\n")
        rp = ROOT / "DQN_RECOVERY_LOG.md"
        if not rp.exists(): rp.write_text("# DQN_COMPARISON 自动恢复日志\n\n", encoding="utf-8")
        with open(rp, "a", encoding="utf-8") as f: f.write(f"- {line}\n")


def pid_alive(pid):
    if not pid: return False
    try:
        os.kill(int(pid), 0)
        # check not zombie
        p = Path(f"/proc/{int(pid)}/stat")
        if p.exists():
            parts = p.read_text().split()
            if len(parts) > 2 and parts[2] == "Z": return False
        return True
    except Exception:
        return False


def _last_checkpoint_ep(out):
    ts = out / "training_state.json"
    if ts.exists() and (out / "last.pt").exists():
        try:
            d = json.loads(ts.read_text())
            if int(d.get("episode", 0)) >= 0 and (out / "last.pt").stat().st_size > 0:
                return int(d.get("episode", 0)), out / "last.pt"
        except Exception: pass
    return None, None


def launch_task(st, tid):
    out = dc.replay_task_dir(tid)
    exp, kind = tid.rsplit("_", 1)
    variant = dc.STATE_VARIANT[exp]
    gpu = GPU_ASSIGN[tid]
    resume = ""
    if out.exists() and any(out.iterdir()):
        ep, ck = _last_checkpoint_ep(out)
        if ck is not None:
            resume = str(ck)
        else:
            arch = LOGD / "failed_attempts" / f"{tid}_fresh_{time.strftime('%Y%m%d_%H%M%S')}"
            arch.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out), str(arch))
            log_line(f"{tid} archived non-checkpoint partial output before fresh start: {arch}", recovery=True)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", "-I", str(HERE / "dqn_compare_train.py"),
           "--variant", variant, "--dqn-variant", kind,
           "--episodes", str(dc.TARGET_EP), "--seed", str(dc.SEED), "--device", "cuda:0",
           "--out", str(out), "--save-every", str(dc.SAVE_EVERY), "--schedule", str(dc.SCHEDULE)]
    if resume: cmd += ["--resume", resume]
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONDONTWRITEBYTECODE"] = "1"; env["PYTHONUNBUFFERED"] = "1"
    if variant == "K10-A": env["S17C_THREADS"] = "4"
    else: env["S17C_THREADS"] = "2"; env["OMP_NUM_THREADS"] = "2"
    logp = LOGD / "logs" / f"DQN_{tid}.log"
    lf = open(logp, "ab")
    lf.write((f"\n[{now_bjt()}] LAUNCH {tid} gpu={gpu} mode={'resume_own' if resume else 'fresh'} out={out} cmd={' '.join(cmd)}\n").encode())
    lf.flush()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True, close_fds=True)
    lf.close()
    t = st["tasks"][tid]
    t.update({"status": "running", "pid": int(proc.pid), "gpu": gpu, "started_epoch": now_epoch(),
              "last_progress_epoch": now_epoch(), "attempts": int(t.get("attempts", 0)) + 1,
              "resume_checkpoint": resume or None, "last_failure": None})
    st["samples"][tid] = [[now_epoch(), 0]]
    log_line(f"LAUNCH {tid} gpu={gpu} pid={proc.pid} mode={'resume_own' if resume else 'fresh'} attempts={t['attempts']}")
    return proc.pid


def task_progress(st, tid):
    out = dc.replay_task_dir(tid)
    t = st["tasks"][tid]
    rows = dc.tail_jsonl(out / "history.jsonl", 150)
    ep = int(rows[-1]["episode"]) if rows else int(t.get("last_episode", 0) or 0)
    last100 = rows[-100:]
    def mean(vals): return float(np.mean(vals)) if vals else None
    rewards = [float(r["actual_episode_reward"]) for r in last100 if r.get("actual_episode_reward") is not None]
    succ = [1.0 if r.get("success") else 0.0 for r in last100]
    lsucc = [float(r["L_i_ms"]) for r in last100 if r.get("success") and r.get("L_i_ms") is not None]
    lr = None; eps = None; upd = None; step = None; rb = None
    if rows:
        last = rows[-1]
        lr = last.get("learning_rate"); eps = last.get("epsilon"); upd = last.get("update_step")
        step = last.get("global_step"); rb = last.get("replay_buffer_size")
    # samples rate over recent <=300s window
    now = now_epoch(); samples = st.setdefault("samples", {}).setdefault(tid, [])
    if not samples or ep != samples[-1][1]:
        samples.append([now, ep])
    samples[:] = [x for x in samples if now - x[0] <= 600][-120:]
    rate = None
    if len(samples) >= 2 and samples[-1][1] > samples[0][1]:
        dt = samples[-1][0] - samples[0][0]
        if dt > 15: rate = (samples[-1][1] - samples[0][1]) / dt * 60.0
    if rate is None and rows:
        ep_times = [float(r.get("episode_time_sec")) for r in rows[-50:] if r.get("episode_time_sec")]
        if ep_times:
            mt = float(np.median(ep_times)); rate = 60.0 / mt if mt > 0 else None
    eta_epoch = (now + (dc.TARGET_EP - ep) / (rate / 60.0)) if (rate and rate > 0 and ep < dc.TARGET_EP) else (
        now if ep >= dc.TARGET_EP and t.get("status") == "completed" else None)
    return {"episode": ep, "target": dc.TARGET_EP, "pct": 100.0 * ep / dc.TARGET_EP,
            "new_done": ep, "last100_reward": mean(rewards), "last100_sr": mean(succ),
            "last100_success_latency_ms": mean(lsucc), "last100_n": len(last100),
            "speed_ep_per_min": rate, "learning_rate": lr, "epsilon": eps,
            "update_step": upd, "global_step": step, "replay_buffer_size": rb,
            "eta_epoch": eta_epoch, "eta_str": fmt_ts(eta_epoch) if eta_epoch else None,
            "last_episode_row_time": rows[-1].get("wall_clock_time") if rows else None}


def gpu_snapshot(st):
    cards = []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        gpus = []
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                gpus.append({"index": int(p[0]), "name": p[1], "memory_used_mib": float(p[2]),
                             "memory_total_mib": float(p[3]), "utilization_gpu_pct": float(p[4]), "temperature_c": float(p[5])})
        # compute apps mapping uuid->gpu index
        ru = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        uuid_to_idx = {}
        for ln in ru.stdout.strip().splitlines():
            q = [x.strip() for x in ln.split(",")]
            if len(q) == 2: uuid_to_idx[q[1]] = int(q[0])
        ra = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=15)
        apps = []
        for ln in ra.stdout.strip().splitlines():
            q = [x.strip() for x in ln.split(",")]
            if len(q) >= 4:
                try: apps.append({"gpu_index": uuid_to_idx.get(q[0]), "pid": int(q[1]), "used_memory_mib": float(q[2]), "process_name": q[3]})
                except Exception: pass
        own_pids = {int(t["pid"]): tid for tid, t in st["tasks"].items() if t.get("pid") and pid_alive(t.get("pid"))}
        for g in gpus:
            gi = g["index"]
            own = []; foreign = []
            for a in apps:
                if a["gpu_index"] != gi: continue
                if a["pid"] in own_pids:
                    own.append({"pid": a["pid"], "task": own_pids[a["pid"]], "used_memory_mib": a["used_memory_mib"], "process_name": a["process_name"]})
                else:
                    # ignore desktop daemon? report as foreign anyway but don't claim conflict if tiny; report truthfully
                    foreign.append(a)
            g["own_tasks"] = [{"task": tid, "pid": st["tasks"][tid].get("pid") or 0, "episode": st["tasks"][tid].get("last_episode", 0)} for tid in dc.TASK_ORDER if st["tasks"][tid].get("status") == "running" and GPU_ASSIGN[tid] == gi]
            g["own_compute_apps"] = own; g["foreign_compute_apps"] = foreign
            g["used_by_experiment"] = gi in (0, 1)
            cards.append(g)
    except Exception as e:
        cards = [{"error": f"{type(e).__name__}: {e}"}]
    return cards


def compute_progress(st):
    tprog = {}
    for tid in dc.TASK_ORDER:
        tprog[tid] = task_progress(st, tid)
    done_new = sum(min(dc.TARGET_EP, tprog[t]["new_done"]) for t in dc.TASK_ORDER)
    done_tasks = sum(1 for t in dc.TASK_ORDER if st["tasks"][t].get("status") == "completed")
    running = [t for t in dc.TASK_ORDER if st["tasks"][t].get("status") == "running"]
    queue = [t for t in dc.TASK_ORDER if st["tasks"][t].get("status") == "queued"]
    etas = [tprog[t]["eta_epoch"] for t in dc.TASK_ORDER if tprog[t]["eta_epoch"]]
    train_end = max(etas) if etas else None
    # aggregate active throughput from recent task speeds
    rates = [tprog[t]["speed_ep_per_min"] for t in running if tprog[t]["speed_ep_per_min"]]
    active_rate = sum(rates) if rates else 0.0
    rem = max(0, 24000 - done_new)
    if train_end is None and active_rate > 0:
        train_end = now_epoch() + rem / active_rate * 60.0
    plots_end = (train_end + 40 * 60) if train_end else None
    publish_end = plots_end
    anomalies = [f"{tid}:{st['tasks'][tid].get('last_failure')}" for tid in dc.TASK_ORDER if st["tasks"][tid].get("last_failure")]
    recs = {tid: st["tasks"][tid].get("recovered_count", 0) for tid in dc.TASK_ORDER if st["tasks"][tid].get("recovered_count", 0)}
    gpus = gpu_snapshot(st)
    latest_commit = None; last_push_time = None; pending = []
    try:
        gp = json.loads((LOGD / "git_push_status.json").read_text())
        latest_commit = gp.get("last_success_commit"); last_push_time = gp.get("last_success_time")
    except Exception: pass
    try:
        gs = json.loads((LOGD / "dqn_git_status.json").read_text())
        if gs.get("latest_commit"): latest_commit = gs.get("latest_commit")
        pending = gs.get("missing_stages", [])
    except Exception: pass
    if latest_commit is None: latest_commit = dc.git_head()
    prog = {
        "generated_at": now_bjt(), "now_epoch": now_epoch(),
        "started_at": st.get("started_at"), "started_epoch": st.get("started_epoch"),
        "elapsed_sec": now_epoch() - float(st.get("started_epoch", now_epoch())),
        "tasks": {tid: {**tprog[tid], "status": st["tasks"][tid].get("status"),
                        "gpu": st["tasks"][tid].get("gpu"), "pid": st["tasks"][tid].get("pid"),
                        "recovered_count": st["tasks"][tid].get("recovered_count", 0),
                        "completed_at": st["tasks"][tid].get("completed_at"),
                        "resume_checkpoint": st["tasks"][tid].get("resume_checkpoint"),
                        "attempts": st["tasks"][tid].get("attempts", 0),
                        "last_failure": st["tasks"][tid].get("last_failure")} for tid in dc.TASK_ORDER},
        "overall": {"completed_new_episodes": done_new, "total_new_episodes": 24000,
                    "completed_tasks": done_tasks, "total_tasks": 4, "running_tasks": running,
                    "queue": queue, "anomalies": anomalies, "auto_recoveries": recs,
                    "active_throughput_ep_per_min": active_rate, "remaining_episodes": rem},
        "gpus": gpus,
        "eta": {"train_end_epoch": train_end, "train_end": fmt_ts(train_end),
                "plots_analysis_end": fmt_ts(plots_end), "all_and_github_end": fmt_ts(publish_end)},
        "git": {"latest_commit": latest_commit, "last_push_time": last_push_time, "pending_stages": pending},
        "reused_ddqn": {"K10-A-DQN": "historical DDQN Episode 1-6000 reused", "K11-A-DQN": "historical DDQN Episode 1-6000 reused"},
    }
    return prog


def render_report(prog):
    p = prog["tasks"]; o = prog["overall"]; eta = prog["eta"]; git = prog["git"]
    def fnum(x, n=4, plus=False): return ("N/A" if x is None else (f"{x:+.{n}f}" if plus else f"{x:.{n}f}"))
    def fpct(x, n=2): return "N/A" if x is None else f"{x*100:.{n}f}%"
    def fms(x, n=2): return "N/A" if x is None else f"{x:.{n}f} ms"
    def fval(x): return "N/A" if x is None else f"{x:.6g}"
    L = []
    L.append("# 【K10-A-DQN / K11-A-DQN 实验进展】\n")
    L.append(f"当前北京时间：{prog['generated_at']}（Asia/Shanghai）")
    L.append(f"启动时间：{prog['started_at']}")
    el = int(prog["elapsed_sec"]); L.append(f"累计运行时间：{el//3600:02d}:{(el%3600)//60:02d}:{el%60:02d}\n")
    L.append("## 一、各任务训练进展")
    for tid in dc.TASK_ORDER:
        t = p[tid]; exp, kind = tid.rsplit("_", 1)
        label = dc.KIND_DISPLAY[kind]
        L.append(f"- **{exp} / {label}**：{t['episode']}/{dc.TARGET_EP}（{t['pct']:.2f}%），状态 {t['status']}，GPU {t['gpu']}；最近100轮平均奖励 {fnum(t['last100_reward'])}；最近100轮SR {fpct(t['last100_sr'])}；最近100轮成功任务平均单步时延 {fms(t['last100_success_latency_ms'])}；当前速度 {fnum(t['speed_ep_per_min'],2)} ep/min；最近学习率 {fval(t['learning_rate'])}，epsilon {fval(t['epsilon'])}；预计完成 {t['eta_str'] or 'N/A'}")
    L.append("- 历史 DDQN 结果复用：K10-A-DQN / DDQN 与 K11-A-DQN / DDQN 直接复用历史 Episode 1–6000 真实训练数据（已验证连续完整；不重新训练）。\n")
    L.append("## 二、GPU使用情况")
    for g in prog["gpus"]:
        if "error" in g: L.append(f"- GPU状态读取错误：{g['error']}"); continue
        own = ", ".join(f"{x['task']} (pid {x['pid']}, ep {x['episode']})" for x in g.get("own_tasks", [])) or "无"
        foreign = ", ".join(f"pid {a['pid']} {a['process_name']} ({a['used_memory_mib']:.0f} MiB)" for a in g.get("foreign_compute_apps", [])) or "无"
        L.append(f"- GPU{g['index']} {g['name']}：本实验任务：{own}；利用率 {g['utilization_gpu_pct']:.0f}%；显存 {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB；温度 {g['temperature_c']:.0f}°C；其他用户进程：{foreign}；" + ("本实验使用卡" if g.get("used_by_experiment") else "本实验不使用该卡"))
    L.append("")
    L.append("## 三、总体进度")
    L.append(f"- 已完成新增Episode：{o['completed_new_episodes']}/24000（{100.0*o['completed_new_episodes']/24000:.2f}%）")
    L.append(f"- 已完成训练任务：{o['completed_tasks']}/4")
    L.append(f"- 正在运行任务：{o['running_tasks'] or '无'}")
    L.append(f"- 等待任务：{o['queue'] or '无'}")
    L.append(f"- 异常情况：{o['anomalies'] or '无'}")
    L.append(f"- 自动恢复记录：{o['auto_recoveries'] or '无'}\n")
    L.append("## 四、预计完成时间")
    for tid in dc.TASK_ORDER:
        L.append(f"- {tid}：{p[tid]['eta_str'] or 'N/A'}")
    L.append(f"- 全部训练预计完成：{eta['train_end'] or 'N/A'}（剩余 {o['remaining_episodes']} Episode；当前活动吞吐 {o['active_throughput_ep_per_min']:.2f} ep/min）")
    L.append(f"- 绘图分析预计完成：{eta['plots_analysis_end'] or 'N/A'}")
    L.append(f"- 全部结果推送GitHub预计完成：{eta['all_and_github_end'] or 'N/A'}\n")
    L.append("## 五、GitHub同步情况")
    L.append(f"- 最新Commit SHA：{git.get('latest_commit')}")
    L.append(f"- 最近推送时间：{git.get('last_push_time') or 'N/A'}")
    L.append(f"- 待完成阶段：{git.get('pending_stages') or []}\n")
    L.append("说明：本报告由服务器持久化 ops 守护进程每30分钟自动生成并写入独立进度日志；聊天窗口定时汇报由 cron 触发，仅在会话空闲时发送。")
    return "\n".join(L) + "\n"


def write_report(st, reason="scheduled"):
    prog = compute_progress(st)
    ts = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    rp = LOGD / "reports" / f"DQN_PROGRESS_REPORT_{ts}.md"
    txt = render_report(prog)
    rp.write_text(txt, encoding="utf-8")
    (LOGD / "reports" / "DQN_LATEST_PROGRESS_REPORT.md").write_text(txt, encoding="utf-8")
    (LOGD / "reports" / "DQN_LATEST_PROGRESS_REPORT.txt").write_text(txt, encoding="utf-8")
    # independent progress log in repo root and server
    logp = ROOT / "DQN_PROGRESS_LOG.md"
    with open(logp, "a", encoding="utf-8") as f:
        f.write(f"\n\n<!-- report {ts} {reason} -->\n" + txt)
    with open(LOGD / "progress_log.md", "a", encoding="utf-8") as f: f.write(f"\n## {ts} {reason}\n" + txt)
    dc.atomic_json(LOGD / "progress.json", prog)
    dc.atomic_json(LOGD / "latest_eta.json", {"generated_at": prog["generated_at"], **prog["eta"], "overall": prog["overall"], "tasks": {k: {"episode": v["episode"], "eta": v["eta_str"], "speed_ep_per_min": v["speed_ep_per_min"]} for k, v in prog["tasks"].items()}})
    (LOGD / "STATUS.md").write_text(txt, encoding="utf-8")
    st["last_report_epoch"] = now_epoch(); st["last_report_file"] = str(rp); st["last_report_reason"] = reason
    save_state(st)
    log_line(f"REPORT written {rp.name} reason={reason}")
    return rp


def reconcile(st):
    for tid in dc.TASK_ORDER:
        t = st["tasks"][tid]
        out = dc.replay_task_dir(tid)
        if t.get("status") == "completed": continue
        # launch queued or dead tasks
        alive = pid_alive(t.get("pid")) if t.get("pid") else False
        if not alive:
            if t.get("status") == "running":
                done = (out / "DONE").exists()
                hrows = 0
                hist = out / "history_1_6000.jsonl"
                if not hist.exists(): hist = out / "history.jsonl"
                try:
                    if hist.exists():
                        with open(hist, "rb") as f: hrows = sum(1 for _ in f if _.strip())
                except Exception: pass
                if done and hrows >= dc.TARGET_EP:
                    t.update({"status": "completed", "pid": None, "completed_at": now_bjt(), "last_episode": dc.TARGET_EP, "new_done": dc.TARGET_EP})
                    log_line(f"COMPLETED {tid}")
                    continue
                tail = ""
                try:
                    lp = LOGD / "logs" / f"DQN_{tid}.log"
                    if lp.exists(): tail = lp.read_text(errors="ignore")[-4000:]
                except Exception: pass
                oom = ("out of memory" in tail.lower() or "cuda error: out of memory" in tail.lower())
                numeric = (out / "NUMERIC_FAILURE.json").exists() or ("non-finite" in tail)
                reason = "oom" if oom else ("numeric_failure" if numeric else "exited_without_DONE")
                t["last_failure"] = reason; t["last_failure_epoch"] = now_epoch()
                t["recovered_count"] = int(t.get("recovered_count", 0)) + 1
                st.setdefault("recoveries", []).append({"time": now_bjt(), "task_id": tid, "reason": reason,
                                                         "attempts": t.get("attempts"), "episode": t.get("last_episode")})
                log_line(f"RECOVERY {tid} pid={t.get('pid')} exited without DONE reason={reason} has_last={(out/'last.pt').exists()}; queued resume", recovery=True)
                t.update({"status": "queued", "pid": None})
            # launch if queued and GPU capacity allows (<=2 own per GPU)
            if t.get("status") == "queued":
                gpu = GPU_ASSIGN[tid]
                running_on_gpu = sum(1 for x in dc.TASK_ORDER if st["tasks"][x].get("status") == "running" and st["tasks"][x].get("gpu") == gpu and pid_alive(st["tasks"][x].get("pid")))
                if running_on_gpu < 2:
                    try:
                        launch_task(st, tid)
                    except Exception as e:
                        log_line(f"LAUNCH_FAIL {tid}: {type(e).__name__}: {e}", recovery=True)
                        t["last_failure"] = f"launch_error:{type(e).__name__}"
        else:
            # update progress
            rows = dc.tail_jsonl(out / "history.jsonl", 3)
            if rows:
                ep = int(rows[-1].get("episode", 0))
                prev_ep = int(t.get("last_episode", 0) or 0)
                if ep > prev_ep:
                    t["last_episode"] = ep; t["new_done"] = ep; t["last_progress_epoch"] = now_epoch()
                    t.pop("progress_stall_logged", None)
                else:
                    # stalled >900s warning only; do not kill healthy training
                    lp = float(t.get("last_progress_epoch") or now_epoch())
                    if now_epoch() - lp > 900 and not t.get("progress_stall_logged"):
                        t["progress_stall_logged"] = True
                        log_line(f"WARNING {tid} episode not advancing for >900s at ep={ep} pid={t.get('pid')}", recovery=True)


def handle_force(st):
    fp = LOGD / "FORCE_REPORT"
    if fp.exists():
        try: fp.unlink()
        except Exception: pass
        write_report(st, reason="FORCE_REPORT")


def main():
    lockf = open(LOCK_P, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dqn_ops holds lock", flush=True); return 3
    st = load_state()
    log_line(f"OPS_START pid={os.getpid()} tasks={dc.TASK_ORDER}")
    if not st.get("initial_report_done"):
        write_report(st, reason="startup")
        st["initial_report_done"] = True; save_state(st)
    last_loop = 0
    while True:
        st = load_state()
        if (LOGD / "STOP_OPS").exists():
            log_line("STOP_OPS flag present; ops exiting"); break
        try: reconcile(st); save_state(st)
        except Exception as e:
            log_line(f"OPS_ERROR {type(e).__name__}: {e}", recovery=True)
        try:
            handle_force(st)
        except Exception as e: log_line(f"FORCE_REPORT_ERROR {type(e).__name__}: {e}")
        now = now_epoch()
        if now - float(st.get("last_report_epoch") or 0) >= REPORT_INTERVAL:
            try: write_report(st, reason="scheduled_30min")
            except Exception as e: log_line(f"REPORT_ERROR {type(e).__name__}: {e}", recovery=True)
        save_state(st)
        time.sleep(8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
