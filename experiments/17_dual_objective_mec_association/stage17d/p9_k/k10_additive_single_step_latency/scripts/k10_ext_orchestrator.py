#!/usr/bin/env python3
"""K10 extension orchestrator (user追加指令: after base 6 runs DQN/DDPG/SAC finish,
train remaining two DRLs TD3 & PPO for K10-A/K10-B on 3 GPUs in parallel, from zero
5000 episodes each, then combined 5-algo analysis/plots/reports/publish/verify).
Single instance flock. Only manages this experiment's own processes/files."""
from __future__ import annotations
import fcntl, json, os, shutil, signal, subprocess, sys, time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent; K10 = HERE.parent; REPO = K10.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k10"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
REP = K10 / "reports"
FINAL = LOGD / "FINAL_K10_PUBLISHED"; STOPGPU = LOGD / "STOPGPU"
LOG = LOGD / "ext_orchestrator.log"; STATE = LOGD / "ext_state.json"; LOCK = LOGD / "ext_orchestrator.lock"
BASE_CFG = ["K10-A", "K10-B"]; BASE_ALGOS = ["dqn", "ddpg", "sac"]; EXT_ALGOS = ["td3", "ppo"]
ALG_UP = {"dqn": "DQN", "ddpg": "DDPG", "sac": "SAC", "td3": "TD3", "ppo": "PPO"}
# extension task list; actual three-GPU placement is chosen dynamically from current free memory
# (e.g., base GPU0/GPU2 may be shared by other users after base training finishes).
EXT_TASKS = [("K10-A", "td3"), ("K10-B", "td3"), ("K10-A", "ppo"), ("K10-B", "ppo")]
EXT_PAIR_NEED_MIB = 29000   # 2 x ~13750 MiB + safety margin
EXT_SINGLE_NEED_MIB = 15000 # 1 x ~13750 MiB + safety margin
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency"
REQ_FILES = (["reports/" + x for x in ["K10_FINAL_REPORT.md", "K10_REWARD_SPEC.md", "K10_TRAINING_SUMMARY.md", "K10_REWARD_CONVERGENCE_ANALYSIS.md",
                                        "K10_SUCCESS_FAILURE_ANALYSIS.md", "K10_HISTORY_SR_ANALYSIS.md", "K9_K10_COMPARISON_REPORT.md", "K10_NEXT_STAGE_RECOMMENDATION.md"]] +
             ["data/" + x for x in ["K10_EPISODE_METRICS.csv", "K10_M100_SOURCE_DATA.csv", "K10_FIRST500_LAST500_COMPARISON.csv", "K10_LAST1000_STABILITY.csv",
                                     "K10_ALGORITHM_SEPARATION.csv", "K10_SUCCESS_FAILURE_METRICS.csv", "K9_K10_COMMON_REFERENCE_METRICS.csv"]] +
             ["plots/" + s + "." + e for s in ["K10_AB_M100_2x3", "K10_AB_REWARD_ZOOM_M100", "K10_AB_LATENCY_DIAGNOSTICS_M100", "K10_SUCCESS_FAILURE_DIAGNOSTICS",
                                                "K9_K10_COMPARISON_M100", "K9_K10_COMMON_REFERENCE_REWARD_M100", "K10B_HISTORICAL_SR_ANALYSIS", "K9_K10_LAST500_COMPARISON"] for e in ("png", "pdf")] +
             ["manifests/K10_CHECKPOINT_MANIFEST.json", "manifests/K10_COMPLETION_MANIFEST.json"])

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as fh: fh.write(line + "\n")
    except Exception: pass
def append_recovery(m):
    try:
        p = REP / "K10_RECOVERY_LOG.md"
        if not p.exists(): p.write_text("# K10 异常与恢复日志\n\n")
        with open(p, "a") as fh: fh.write(f"- {nowstr()}：{m}\n")
    except Exception: pass
def run(cmd, timeout=1800, cwd=None):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        p = subprocess.run(cmd, cwd=str(cwd or K10), capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout[-4000:], p.stderr[-4000:]
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout {timeout}s"
def git(args, timeout=180):
    try:
        p = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "git timeout"
def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False)); tmp.replace(STATE)
def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []
def tail_last_json(path):
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            fh.seek(max(0, size - 131072)); data = fh.read()
        lines = [ln for ln in data.decode("utf-8", "replace").splitlines() if ln.strip()]
        if lines: return json.loads(lines[-1])
    except Exception: pass
    return None
def count_rows(path):
    try:
        with open(path, "rb") as fh: return sum(1 for ln in fh if ln.strip())
    except Exception: return 0
def gpu_snap():
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                out[int(p[0])] = {"used": int(float(p[1])), "total": int(float(p[2])), "free": int(float(p[3])), "util": int(float(p[4])), "temp": int(float(p[5]))}
    except Exception: pass
    return out
def base_done():
    cnt = {}; all_ok = True
    for cfg in BASE_CFG:
        for a in BASE_ALGOS:
            out = RUNROOT / cfg / f"D_{a}"; hp = out / "history.jsonl"
            n = count_rows(hp) if hp.exists() else 0
            cnt[f"{cfg}-{ALG_UP[a]}"] = n
            if not ((out / "DONE").exists() and n == 5000): all_ok = False
    ps = ps_lines()
    live = [ln for ln in ps if "train_p9k10.py" in ln and "--algorithm" in ln and "grep" not in ln]
    return all_ok and not live, cnt
def find_ext_live(cfg, algo):
    out = str(RUNROOT / cfg / f"D_{algo}")
    res = []
    for ln in ps_lines():
        if "train_p9k10_ext.py" in ln and f"--config-name {cfg}" in ln and f"--algorithm {algo}" in ln and out in ln and "grep" not in ln:
            try: res.append(int(ln.strip().split()[0]))
            except Exception: pass
    return res
def start_cmd(cfg, algo, gpu, out, resume=None, save_every=100, episodes=5000):
    cmd = [PY, "-I", str(HERE / "train_p9k10_ext.py"), "--algorithm", algo, "--config-name", cfg,
           "--episodes", str(episodes), "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", str(save_every)]
    if resume: cmd += ["--resume", str(resume)]
    return cmd
def launch_run(cfg, algo, gpu, resume=None, save_every=100, episodes=5000):
    out = RUNROOT / cfg / f"D_{algo}"
    rid = f"{cfg}-{algo.upper()}"
    lf_path = LOGD / f"train_{rid}.log"
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    lf = open(lf_path, "a")
    p = subprocess.Popen(start_cmd(cfg, algo, gpu, out, resume, save_every, episodes), stdout=lf, stderr=subprocess.STDOUT,
                         cwd=str(HERE), env=env, start_new_session=True)
    lf.close()
    log(f"EXT_START {rid} gpu={gpu} pid={p.pid} resume={resume} out={out}")
    return p

def wait_for_base(st):
    st["stage"] = "waiting_base_six"; st["started"] = nowstr(); save_state(st)
    log("EXT_ORCH_START waiting for base six runs DONE/5000")
    while True:
        if FINAL.exists(): log("FINAL exists unexpectedly in wait; exiting"); return False
        ok, cnt = base_done()
        st["base_episodes"] = cnt; save_state(st)
        if ok: log(f"BASE_SIX_DONE {cnt}"); return True
        time.sleep(20)

def live_ext_map():
    """Return {rid: (pid, gpu)} for currently live extension training processes."""
    out = {}
    import re as _re
    for ln in ps_lines():
        if "train_p9k10_ext.py" not in ln or "grep" in ln: continue
        m = _re.search(r"--algorithm (\w+) --config-name (K10-[AB])", ln)
        dm = _re.search(r"--device cuda:(\d+)", ln)
        if not m or not dm: continue
        try: pid = int(ln.strip().split()[0])
        except Exception: continue
        cfg = m.group(2); algo = m.group(1); rid = f"{cfg}-{algo.upper()}"
        out[rid] = (pid, int(dm.group(1)))
    return out

def choose_ext_map(snap, tasks):
    """Choose GPU placement for tasks from current free memory. Prefer placing TD3 pair
    together on a GPU with >=29000 MiB free; otherwise greedily place singles (max 2/GPU,
    each requiring >=15000 MiB free before launch). Returns (mapping, info) or (None, info)."""
    free = {int(g): int(v.get("free", 0)) for g, v in snap.items()}
    avail = dict(free); used = {g: 0 for g in free}; mapping = []
    td3_tasks = [t for t in tasks if t[1] == "td3"]
    other_tasks = [t for t in tasks if t[1] != "td3"]
    pair_done = False
    if len(td3_tasks) == 2:
        pairs = sorted([g for g in free if avail[g] >= EXT_PAIR_NEED_MIB], key=lambda g: -avail[g])
        if pairs:
            g = pairs[0]; avail[g] -= 27500; used[g] += 2
            mapping.extend([(cfg, algo, g) for cfg, algo in td3_tasks]); pair_done = True
    for cfg, algo in ([] if pair_done else td3_tasks) + other_tasks:
        cands = [g for g in free if used[g] < 2 and avail[g] >= EXT_SINGLE_NEED_MIB]
        if not cands:
            return None, {"reason": f"no GPU with free>={EXT_SINGLE_NEED_MIB} MiB and <2 procs", "free_before": free, "avail_est": avail, "used": used, "partial": mapping}
        g = max(cands, key=lambda x: (avail[x], -used[x]))
        avail[g] -= 13750; used[g] += 1; mapping.append((cfg, algo, g))
    order = {t: i for i, t in enumerate(tasks)}
    mapping.sort(key=lambda x: order.get((x[0], x[1]), 99))
    return mapping, {"free_before": free, "avail_after_estimate": avail, "used": used, "pair_gpu": (mapping[0][2] if pair_done and mapping else None)}

def run_extension(st):
    """Dynamic 3-GPU scheduler: launches as many extension runs as current free memory
    safely supports (max 2/GPU, threshold 15000 MiB/free before each launch), queues
    remaining runs until GPU capacity frees (another own run finishes or other users
    release memory); never touches other users' processes or memory."""
    st["stage"] = "extension_training"
    st.setdefault("ext_started_at", nowstr())
    runs = st.setdefault("runs", {})
    live_info = live_ext_map()
    for cfg, algo in EXT_TASKS:
        rid = f"{cfg}-{algo.upper()}"; out = RUNROOT / cfg / f"D_{algo}"
        if rid not in runs:
            runs[rid] = {"run_id": rid, "config_name": cfg, "algorithm": algo, "gpu": None, "out": str(out),
                         "status": "pending", "pid": None, "attempts": 0, "launched_at": None, "episodes": 0,
                         "milestones": [], "last_ep_change": time.time(), "resume_path": None, "_was_launched": False}
        if rid in live_info and runs[rid].get("status") != "done":
            pid, gpu = live_info[rid]
            runs[rid].update({"status": "running", "pid": pid, "gpu": gpu,
                              "attempts": max(1, int(runs[rid].get("attempts", 0))),
                              "launched_at": runs[rid].get("launched_at") or nowstr(), "_was_launched": True})
    save_state(st)
    log(f"EXT dynamic scheduler start tasks={[c+'-'+a.upper() for c,a in EXT_TASKS]} live={live_info}")
    procs = {}
    last_status_print = 0.0
    while True:
        if FINAL.exists():
            log("FINAL exists in extension loop; exiting"); return True
        g = gpu_snap(); ts = time.time()
        # ---- 1) monitor existing runs / exits ----
        for cfg, algo in EXT_TASKS:
            rid = f"{cfg}-{algo.upper()}"; out = RUNROOT / cfg / f"D_{algo}"; hp = out / "history.jsonl"; t = runs[rid]
            last = tail_last_json(hp) if hp.exists() else None
            ep = int(last.get("episode", 0)) if last else 0
            if ep > int(t.get("episodes", 0)):
                t["episodes"] = ep; t["last_ep"] = ep; t["last_ep_change"] = ts
                if last:
                    t["last_reward"] = float(last.get("actual_episode_reward", 0.0)); t["last_success"] = bool(last.get("success"))
            ms = []
            for k in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000):
                if (out / f"stage_{k}.pt").exists(): ms.append(k)
            t["milestones"] = ms
            done = (out / "DONE").exists() and (count_rows(hp) == 5000 if hp.exists() else False)
            if done:
                if t.get("status") != "done":
                    t.update({"status": "done", "pid": None, "episodes": 5000, "done_at": nowstr()})
                    log(f"EXT_DONE {rid} rows={count_rows(hp)} gpu={t.get('gpu')}"); append_recovery(f"扩展 run {rid} 完成 5000 Episode（DONE 已落盘）")
                continue
            live_pid = None
            if rid in procs and procs[rid] is not None:
                if procs[rid].poll() is None: live_pid = procs[rid].pid
            if live_pid is None:
                ll = find_ext_live(cfg, algo)
                if ll: live_pid = ll[0]
            if live_pid is not None:
                if t.get("status") != "running" or t.get("pid") != live_pid:
                    t.update({"status": "running", "pid": live_pid})
                    log(f"EXT_RUNNING {rid} pid={live_pid} ep={ep} gpu={t.get('gpu')}")
                if ts - float(t.get("last_ep_change", ts)) > 1200 and int(t.get("episodes", 0)) < 5000:
                    if not t.get("_stall_logged"):
                        msg = f"扩展 run {rid} history/episode 超过20分钟未增长 (ep={ep}, pid={live_pid})"
                        log("ISSUE " + msg); append_recovery(msg); t["_stall_logged"] = True
                else:
                    t["_stall_logged"] = False
                continue
            if t.get("status") == "blocked": continue
            # never-launched pending task: let launch step handle it
            if t.get("status") == "pending" and not t.get("_was_launched") and not (out.exists() and any(out.iterdir())):
                continue
            # abnormal exit / relaunch handling
            prev_pid = t.get("pid"); prev_gpu = t.get("gpu")
            if rid in procs: procs[rid] = None
            t["pid"] = None
            err_tail = ""
            try: err_tail = (LOGD / f"train_{rid}.log").read_text(errors="ignore")[-4000:]
            except Exception: pass
            attempts = int(t.get("attempts", 0))
            log(f"EXT_EXIT_WITHOUT_DONE {rid} attempts={attempts} ep={ep} gpu={prev_gpu} tail={err_tail[-500:]}")
            append_recovery(f"扩展 run {rid} 异常退出未 DONE（attempts={attempts}, ep={ep}, gpu={prev_gpu}）；日志尾部: {err_tail[-300:].replace(chr(10),' ')}")
            if attempts >= 6:
                t["status"] = "blocked"; t["last_error"] = err_tail[-500:]; log(f"EXT_BLOCKED {rid}"); continue
            reward_err_terms = ["reward identity mismatch", "step-sum identity mismatch", "zero-service reward nonzero",
                                "K10 reference formula", "terminal reward mismatch", "latency feedback sum mismatch",
                                "buffer reward consistency failed", "effective MEC service count mismatch", "K10 episode reward"]
            if any(x in err_tail for x in reward_err_terms):
                bak = out.with_name(out.name + f"_reward_error_bak_{time.strftime('%Y%m%d_%H%M%S')}")
                if out.exists(): shutil.move(str(out), str(bak))
                out.mkdir(parents=True, exist_ok=True)
                msg = f"扩展 run {rid} 检测到奖励/恒等校验错误，保留异常目录 {bak}，从零重新启动（不复用错误 checkpoint）"
                log(msg); append_recovery(msg); t["resume_path"] = None
            elif (out / "last.pt").exists():
                t["resume_path"] = str(out / "last.pt")
            else:
                if out.exists() and any(out.iterdir()):
                    bak = out.with_name(out.name + f"_partial_bak_{time.strftime('%Y%m%d_%H%M%S')}")
                    shutil.move(str(out), str(bak)); out.mkdir(parents=True, exist_ok=True)
                    append_recovery(f"扩展 run {rid} 无有效 checkpoint，残缺目录备份到 {bak} 后从头启动")
                t["resume_path"] = None
            t["status"] = "pending"; t["_was_launched"] = True; t["last_ep_change"] = ts
        # ---- 2) launch pending runs if GPU capacity allows ----
        live_now = live_ext_map()
        counts = {int(gi): 0 for gi in g}
        for rid, (pid, gpu) in live_now.items():
            counts[gpu] = counts.get(gpu, 0) + 1
        for rid, p in procs.items():
            if p is not None and p.poll() is None and rid not in live_now:
                gg = runs[rid].get("gpu")
                if gg is not None: counts[gg] = counts.get(gg, 0) + 1
        avail = {int(gi): int(v.get("free", 0)) for gi, v in g.items()}
        # Reserve the full expected footprint (~13750 MiB) of our live extension procs that
        # are still loading (no history.jsonl row yet); nvidia-smi free under-reports their
        # eventual usage during model load, so without this a second launch on the same GPU
        # could overcommit and OOM/affect other users. Once history rows exist, their real
        # allocation is already reflected in nvidia-smi free.
        reserved_unsettled = {int(gi): 0 for gi in g}
        for rid, (pid, gpu) in live_now.items():
            cfg0 = runs[rid]["config_name"]; algo0 = runs[rid]["algorithm"]
            hp0 = RUNROOT / cfg0 / f"D_{algo0}" / "history.jsonl"
            settled = hp0.exists() and hp0.stat().st_size > 0
            if not settled and gpu in reserved_unsettled:
                reserved_unsettled[gpu] += 13750
        for cfg, algo in EXT_TASKS:
            rid = f"{cfg}-{algo.upper()}"; t = runs[rid]; out = RUNROOT / cfg / f"D_{algo}"
            if t.get("status") != "pending": continue
            def _eff_free(gi): return avail.get(gi, 0) - reserved_unsettled.get(gi, 0)
            cands = [gi for gi in sorted(avail, key=lambda x: (-_eff_free(x), x)) if counts.get(gi, 0) < 2 and _eff_free(gi) >= EXT_SINGLE_NEED_MIB]
            if not cands:
                t["wait_reason"] = f"waiting GPU capacity (free={ {k: avail[k] for k in sorted(avail)} }, unsettled_reserve={reserved_unsettled}, single_need={EXT_SINGLE_NEED_MIB})"
                continue
            gpu = cands[0]
            if t.get("gpu") is not None and t["gpu"] in avail and counts.get(t["gpu"], 0) < 2 and _eff_free(t["gpu"]) >= EXT_SINGLE_NEED_MIB:
                gpu = t["gpu"]
            resume = Path(t["resume_path"]) if t.get("resume_path") else None
            if resume is None:
                if out.exists() and any(out.iterdir()):
                    if (out / "last.pt").exists():
                        resume = out / "last.pt"
                    else:
                        bak = out.with_name(out.name + f"_partial_bak_{time.strftime('%Y%m%d_%H%M%S')}")
                        shutil.move(str(out), str(bak)); out.mkdir(parents=True, exist_ok=True)
                        append_recovery(f"扩展 run {rid} 无有效 checkpoint，残缺目录备份到 {bak} 后从头启动")
                else:
                    out.mkdir(parents=True, exist_ok=True)
            try:
                p = launch_run(cfg, algo, gpu, resume=resume)
                procs[rid] = p
                attempts = int(t.get("attempts", 0)) + 1
                t.update({"status": "running", "pid": p.pid, "gpu": gpu, "attempts": attempts, "launched_at": nowstr(),
                          "resume_path": (str(resume) if resume else None), "_was_launched": True, "last_ep_change": ts,
                          "wait_reason": None})
                avail[gpu] -= 13750; counts[gpu] = counts.get(gpu, 0) + 1
                log(f"EXT_LAUNCH {rid} gpu={gpu} pid={p.pid} attempt={attempts} free_before={g.get(gpu, {}).get('free')} resume={resume} scheduled_avail_after={avail[gpu]}")
            except Exception as e:
                t["last_error"] = str(e); log(f"EXT_LAUNCH_ERROR {rid} {e}")
        # ---- 3) aggregate/write state ----
        total = 0; all_done = True; any_blocked = False
        for cfg, algo in EXT_TASKS:
            rid = f"{cfg}-{algo.upper()}"; t = runs[rid]; total += int(t.get("episodes", 0))
            if t.get("status") == "done": continue
            all_done = False
            if t.get("status") == "blocked": any_blocked = True
        st["total_ext_episodes"] = total; st["ext_gpu"] = g; st["stage"] = "extension_training"
        st["blocked"] = any_blocked; st["n_ext_done"] = sum(1 for v in runs.values() if v.get("status") == "done")
        st["n_ext_running"] = sum(1 for v in runs.values() if v.get("status") == "running")
        st["n_ext_pending"] = sum(1 for v in runs.values() if v.get("status") == "pending")
        st["gpu_availability"] = {str(k): {"free": v.get("free"), "used": v.get("used"), "util": v.get("util")} for k, v in g.items()}
        save_state(st)
        if ts - last_status_print > 120:
            last_status_print = ts
            log(f"EXT_STATUS ep={total} done={st['n_ext_done']} running={st['n_ext_running']} pending={st['n_ext_pending']} " +
                ", ".join(f"{rid}:{runs[rid].get('status')}/gpu{runs[rid].get('gpu')}/ep{runs[rid].get('episodes', 0)}" for rid in runs))
        if all_done and not any_blocked:
            live_any = [f"{c}-{a.upper()}" for c, a in EXT_TASKS if find_ext_live(c, a)]
            if not live_any:
                log(f"EXT_ALL_FOUR_DONE total_episodes={total}"); return True
        time.sleep(20)

def finalize(st):
    st["stage"] = "finalizing"; st["finalize_started"] = nowstr(); save_state(st)
    steps = [("analysis", [PY, "-I", str(HERE / "k10_analysis.py"), "--require-complete"], 3600),
             ("plots", [PY, "-I", str(HERE / "k10_plots.py"), "--require-all"], 1800),
             ("final_report_draft", [PY, "-I", str(HERE / "k10_final_report.py"), "--stage", "draft", "--content-commit", "PENDING", "--remote-commit", "PENDING"], 1800)]
    for name, cmd, to in steps:
        ok = False
        for attempt in range(1, 9):
            log(f"FINALIZE STEP {name} attempt={attempt}")
            rc, out, err = run(cmd, timeout=to)
            log(f"FINALIZE STEP {name} rc={rc} out={out[-800:]} err={err[-500:]}")
            st.setdefault("attempts", {})[name] = attempt; save_state(st)
            if rc == 0: ok = True; break
            time.sleep(60)
        if not ok:
            log(f"FATAL finalize step {name} failed"); (LOGD / "STAGE_FAILED").write_text(f"{name}\n"); return False
    A = None
    for attempt in range(1, 15):
        log(f"PUBLISH content A attempt={attempt}")
        rc, out, err = run([PY, "-I", str(HERE / "k10_publish.py"), "--message",
                            "K10 complete combined (5 DRL x 2 configs, 10 runs, 50000 episodes): base DQN/DDPG/SAC + extension TD3/PPO from zero; reward/Replay/PPO audit PASS; all reports/plots/CSV/manifests",
                            "--retries", "4", "--sleep", "20", "--push-timeout", "300"], timeout=2400)
        log(f"PUBLISH A rc={rc} out={out[-800:]} err={err[-400:]}")
        st["attempts"]["publish_A"] = attempt; save_state(st)
        if rc == 0:
            rc2, head, _ = git(["rev-parse", "HEAD"])
            head = head.strip()
            rc3, ls, _ = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"])
            remote_sha = ls.split()[0] if ls.strip() else ""
            if head and remote_sha == head: A = head; break
            log(f"PUBLISH A remote mismatch head={head} remote={remote_sha}")
        time.sleep(60)
    if not A:
        (LOGD / "STAGE_FAILED").write_text("publish_A\n"); return False
    log(f"CONTENT_COMMIT_A={A}"); st["content_commit"] = A; save_state(st)
    ok = False
    for attempt in range(1, 9):
        log(f"FINALIZE final_report final attempt={attempt}")
        rc, out, err = run([PY, "-I", str(HERE / "k10_final_report.py"), "--stage", "final", "--content-commit", A, "--remote-commit", A, "--remote-verified"], timeout=2400)
        log(f"FINALIZE final_report final rc={rc} out={out[-800:]} err={err[-500:]}")
        st["attempts"]["final_report_final"] = attempt; save_state(st)
        if rc == 0: ok = True; break
        time.sleep(60)
    if not ok:
        (LOGD / "STAGE_FAILED").write_text("final_report_final\n"); return False
    B = None
    for attempt in range(1, 15):
        log(f"PUBLISH report B attempt={attempt}")
        rc, out, err = run([PY, "-I", str(HERE / "k10_publish.py"), "--message",
                            f"K10 final report and manifests pinned to content commit {A[:10]} (5 DRL x 2 configs, 10 runs, 50000 episodes); remote verification",
                            "--retries", "4", "--sleep", "20", "--push-timeout", "300"], timeout=2400)
        log(f"PUBLISH B rc={rc} out={out[-800:]} err={err[-400:]}")
        st["attempts"]["publish_B"] = attempt; save_state(st)
        if rc == 0:
            rc2, head, _ = git(["rev-parse", "HEAD"]); head = head.strip()
            rc3, ls, _ = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"])
            remote_sha = ls.split()[0] if ls.strip() else ""
            if head and remote_sha == head: B = head; break
            log(f"PUBLISH B remote mismatch head={head} remote={remote_sha}")
        time.sleep(60)
    if not B:
        (LOGD / "STAGE_FAILED").write_text("publish_B\n"); return False
    log(f"REPORT_COMMIT_B={B}"); st["report_commit"] = B; save_state(st)
    git(["fetch", "origin", B], timeout=300)
    rc3, ls, _ = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"])
    remote_head = ls.split()[0] if ls.strip() else ""
    rc4, tree_out, _ = git(["ls-tree", "-r", "--name-only", B])
    tree = set(tree_out.splitlines())
    missing = [f"{PREFIX}/{rel}" for rel in REQ_FILES if f"{PREFIX}/{rel}" not in tree]
    extras = [f"{PREFIX}/scripts/{x}" for x in ["k10_common.py", "k10_ext_common.py", "train_p9k10.py", "train_p9k10_ext.py", "k10_queue.py", "k10_monitor.py",
                                                "k10_watchdog.py", "k10_analysis.py", "k10_plots.py", "k10_final_report.py", "k10_stage_daemon.py", "k10_ext_orchestrator.py"]]
    extras += [f"{PREFIX}/{cfg}/{a}/history.jsonl.gz" for cfg in BASE_CFG for a in BASE_ALGOS + EXT_ALGOS]
    extras += [f"{PREFIX}/{cfg}/{a}/training_summary.json" for cfg in BASE_CFG for a in BASE_ALGOS + EXT_ALGOS]
    missing_extra = [x for x in extras if x not in tree]
    http_checks = {}
    for rel in ["reports/K10_FINAL_REPORT.md", "plots/K10_AB_M100_2x3.png", "data/K10_EPISODE_METRICS.csv", "manifests/K10_COMPLETION_MANIFEST.json", "manifests/K10_CHECKPOINT_MANIFEST.json"]:
        url = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/{rel}"
        try:
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-L", "--max-time", "30", url], capture_output=True, text=True, timeout=40)
            http_checks[rel] = {"url": url, "http_status": r.stdout.strip()}
        except Exception as e:
            http_checks[rel] = {"url": url, "error": str(e)}
    # verify remote completion manifest content
    rc5, cm_txt, _ = git(["show", f"{B}:{PREFIX}/manifests/K10_COMPLETION_MANIFEST.json"])
    cm_ok = False; cm_info = {}
    try:
        cmd = json.loads(cm_txt); cm_info = {"all_tasks_complete": cmd.get("all_tasks_complete"), "total_episodes": cmd.get("total_episodes"),
                                             "remote_verified": cmd.get("remote_verified"), "n_runs": len(cmd.get("runs", [])),
                                             "audit_pass": cmd.get("audit_pass")}
        cm_ok = bool(cmd.get("all_tasks_complete") and int(cmd.get("total_episodes", 0)) == 50000 and len(cmd.get("runs", [])) == 10 and cmd.get("audit_pass"))
    except Exception as e: cm_info = {"error": str(e)}
    ver = {"schema": "k10_remote_verify_v2_combined", "time": nowstr(), "branch": "exp/citynav-mec-fixed50m-topdown",
           "content_commit_A": A, "report_commit_B": B, "remote_branch_sha": remote_head, "remote_matches_B": remote_head == B,
           "required_files_checked": len(REQ_FILES), "required_files_missing": missing,
           "extra_files_checked": len(extras), "extra_files_missing": missing_extra,
           "http_checks": http_checks, "remote_completion_manifest": cm_info, "remote_completion_manifest_ok": cm_ok,
           "remote_verified": bool(remote_head == B and not missing and not missing_extra and cm_ok and all(v.get("http_status") == "200" for v in http_checks.values())),
           "links": {"final_report": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/reports/K10_FINAL_REPORT.md",
                     "plots_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/plots",
                     "data_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/data",
                     "manifests_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/manifests",
                     "completion_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/manifests/K10_COMPLETION_MANIFEST.json",
                     "checkpoint_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/manifests/K10_CHECKPOINT_MANIFEST.json"},
           "required_files": REQ_FILES, "n_runs": 10, "algorithms": ["DQN", "DDPG", "SAC", "TD3", "PPO"]}
    (LOGD / "k10_remote_verify.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False) + "\n")
    st["remote_verified"] = ver["remote_verified"]; st["verify_time"] = ver["time"]; save_state(st)
    log(f"REMOTE_VERIFY verified={ver['remote_verified']} missing={len(missing)} extra_missing={len(missing_extra)} http={ {k: v.get('http_status') for k, v in http_checks.items()} } cm_ok={cm_ok}")
    if not ver["remote_verified"]:
        (LOGD / "STAGE_FAILED").write_text("remote_verify\n"); return False
    STOPGPU.write_text("k10 combined done\n")
    FINAL.write_text(f"verified_at={nowstr()}\ncontent_commit_A={A}\nreport_commit_B={B}\nruns=10_total_episodes=50000\n")
    st["stage"] = "FINAL_K10_PUBLISHED"; st["final_time"] = nowstr(); save_state(st)
    log(f"FINAL_K10_PUBLISHED A={A} B={B}")
    return True

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("another k10_ext_orchestrator running"); return 3
    if FINAL.exists(): print("FINAL already exists"); return 0
    st = {"experiment": "K10", "orchestrator_started": nowstr(), "stage": "init", "base_episodes": {}, "runs": {}, "attempts": {}}
    if STATE.exists():
        try:
            old = json.loads(STATE.read_text())
            for k in ("base_episodes", "runs", "attempts", "ext_started_at", "gpu_map"):
                if k in old: st[k] = old[k]
            st["orchestrator_restarted_at"] = nowstr()
        except Exception: pass
    save_state(st); log(f"K10_EXT_ORCHESTRATOR_START pid={os.getpid()} restored_state={STATE.exists()}")
    if not wait_for_base(st): return 0
    st["base_method_reports"] = "base six already complete; extension TD3/PPO launched automatically per user request"
    save_state(st)
    if not run_extension(st):
        log("EXTENSION LOOP returned without all done"); (LOGD / "STAGE_FAILED").write_text("extension_loop\n"); return 5
    if not finalize(st):
        log("FINALIZE FAILED"); return 6
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
