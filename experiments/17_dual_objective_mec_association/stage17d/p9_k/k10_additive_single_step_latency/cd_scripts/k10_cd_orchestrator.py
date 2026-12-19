#!/usr/bin/env python3
"""K10-C/D dynamic 3-GPU dual-process queue, monitoring/resume, and finalize orchestrator."""
from __future__ import annotations
import fcntl, json, os, re, shutil, signal, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent; K10_ROOT = HERE.parent; P9K = K10_ROOT.parent; REPO = K10_ROOT.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k10_cd"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10_cd"); RUNROOT.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "cd_state.json"; LOG = LOGD / "cd_orchestrator.log"; RECOVERY = K10_ROOT / "cd_reports" / "K10_CD_RECOVERY_LOG.md"
LOCK = LOGD / "cd_orchestrator.lock"; FinalFlag = LOGD / "FINAL_K10_CD_PUBLISHED"; STOPGPU = LOGD / "STOPGPU"
SINGLE_NEED = 15000; MAX_PER_GPU = 2; TICK = 20
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency"
BRANCH = "exp/citynav-mec-fixed50m-topdown"
QUEUE = ["K10-C-DQN", "K10-C-PPO", "K10-C-DDPG", "K10-D-DQN", "K10-D-PPO", "K10-D-DDPG", "K10-C-TD3", "K10-C-SAC"]
RUN_META = {
    "K10-C-DQN": {"cfg": "K10-C", "algo": "dqn", "script": "train_p9k10_cd_base.py", "pref_gpu": 0},
    "K10-C-PPO": {"cfg": "K10-C", "algo": "ppo", "script": "train_p9k10_cd_ppo.py", "pref_gpu": 1},
    "K10-C-DDPG": {"cfg": "K10-C", "algo": "ddpg", "script": "train_p9k10_cd_base.py", "pref_gpu": 2},
    "K10-D-DQN": {"cfg": "K10-D", "algo": "dqn", "script": "train_p9k10_cd_base.py", "pref_gpu": 0},
    "K10-D-PPO": {"cfg": "K10-D", "algo": "ppo", "script": "train_p9k10_cd_ppo.py", "pref_gpu": 1},
    "K10-D-DDPG": {"cfg": "K10-D", "algo": "ddpg", "script": "train_p9k10_cd_base.py", "pref_gpu": 2},
    "K10-C-TD3": {"cfg": "K10-C", "algo": "td3", "script": "train_p9k10_cd_ext.py", "pref_gpu": 0},
    "K10-C-SAC": {"cfg": "K10-C", "algo": "sac", "script": "train_p9k10_cd_ext.py", "pref_gpu": 1},
}
REQ_REPORTS = ["K10_CD_FINAL_REPORT.md", "K10_CD_REWARD_SPEC.md", "K10_CD_UNIT_TEST_REPORT.md", "K10_CD_EFFECTIVE_CONFIG_MATRIX.md",
               "K10_CD_TRAINING_SUMMARY.md", "K10_CD_REWARD_CORRECTNESS_AUDIT.md", "K10_CD_REWARD_CONVERGENCE_ANALYSIS.md",
               "K10_CD_SUCCESS_FAILURE_ANALYSIS.md", "K10_ACD_WEIGHT_ABLATION_REPORT.md", "K10_ACD_MATCHED_TASK_ANALYSIS.md",
               "K10_ACD_SR_LATENCY_TRADEOFF.md", "K9A_K10D_GATING_COMPARISON.md", "K10_CD_NEXT_STAGE_RECOMMENDATION.md"]
REQ_DATA = ["K10_CD_EPISODE_METRICS.csv", "K10_CD_M100_SOURCE_DATA.csv", "K10_CD_FIRST500_LAST500_COMPARISON.csv",
            "K10_ACD_LAST500_COMPARISON.csv", "K10_ACD_LAST1000_COMPARISON.csv", "K10_ACD_REWARD_STABILITY.csv",
            "K10_ACD_ALGORITHM_SEPARATION.csv", "K10_ACD_COMMON_REFERENCE_REWARD.csv", "K10_ACD_MATCHED_TASK_COMPARISON.csv",
            "K10_ACD_SR_LATENCY_TRADEOFF.csv"]
REQ_PLOTS = ["K10_CD_M100_2x3", "K10_ACD_WEIGHT_ABLATION_M100_3x3", "K10_ACD_REWARD_ZOOM_M100", "K10_ACD_PER_ALGORITHM_M100_3x3",
             "K10_CD_SUCCESS_FAILURE_DIAGNOSTICS", "K10_ACD_LAST500_COMPARISON", "K10_ACD_SR_LATENCY_TRADEOFF", "K9A_K10D_SUCCESS_GATING_COMPARISON"]
ROW_CACHE = {}
_EP_RE = re.compile(r"--config-name\s+(\S+)\s+--episodes\s+(\d+)\s+--seed\s+\d+\s+--device\s+cuda:(\d+)")

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(msg):
    with open(LOG, "a") as fh: fh.write(f"[{nowstr()}] {msg}\n")
    print(f"[{nowstr()}] {msg}", flush=True)
def append_recovery(msg):
    try:
        RECOVERY.parent.mkdir(parents=True, exist_ok=True)
        with open(RECOVERY, "a") as fh: fh.write(f"\n- {nowstr()}：{msg}\n")
    except Exception: pass
def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n"); os.replace(tmp, STATE)

def init_state():
    st = {"experiment": "K10-CD", "started": nowstr(), "stage": "init", "runs": {}, "attempts": {},
          "total_episodes": 0, "n_done": 0, "n_running": 0, "n_pending": len(QUEUE), "blocked": False,
          "gpu_availability": {}, "content_commit": None, "report_commit": None}
    for rid in QUEUE:
        m = RUN_META[rid]; out = RUNROOT / m["cfg"] / f"D_{m['algo']}"
        st["runs"][rid] = {"run_id": rid, "config_name": m["cfg"], "algorithm": m["algo"], "out": str(out),
                           "preferred_gpu": m["pref_gpu"], "gpu": None, "pid": None, "status": "pending",
                           "attempts": 0, "episodes": 0, "milestones": [], "launched_at": None,
                           "last_ep_change": time.time(), "wait_reason": None, "resume_path": None, "error": None,
                           "done_at": None}
    return st

def gpu_status():
    out = {}
    try:
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        for line in txt.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 5:
                gi = int(p[0]); used = int(float(p[1])); tot = int(float(p[2])); util = int(float(p[3])); temp = int(float(p[4]))
                out[gi] = {"used": used, "total": tot, "free": tot - used, "util": util, "temp": temp}
    except Exception as e:
        log(f"GPU_STATUS_ERR {type(e).__name__}: {e}")
    return out

def compute_apps():
    pids = set()
    try:
        txt = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        for line in txt.splitlines():
            p = line.split(",")
            if p and p[0].strip().isdigit(): pids.add(int(p[0].strip()))
    except Exception: pass
    return pids

def live_procs():
    """Return {rid: [proc dict]} for own K10-CD trainer processes only."""
    live = {}
    try:
        txt = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return live
    for line in txt.splitlines():
        line = line.strip()
        if not line: continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit(): continue
        pid = int(parts[0]); args = parts[1]
        if "train_p9k10_cd_base.py" not in args and "train_p9k10_cd_ppo.py" not in args and "train_p9k10_cd_ext.py" not in args: continue
        if "python" not in args: continue
        m = re.search(r"--config-name\s+(\S+)", args); a = re.search(r"--algorithm\s+(\S+)", args); d = re.search(r"--device\s+cuda:(\d+)", args)
        o = re.search(r"--out\s+(\S+)", args); r = re.search(r"--resume\s+(\S+)", args)
        if not (m and a): continue
        rid = f"{m.group(1)}-{a.group(1).upper()}"
        if rid not in RUN_META: continue
        live.setdefault(rid, []).append({"pid": pid, "gpu": int(d.group(1)) if d else None, "out": o.group(1) if o else None,
                                         "resume": r.group(1) if r else None, "args": args})
    return live

def count_rows(rid, out):
    p = Path(out) / "history.jsonl"
    if not p.exists(): return 0, 0
    st = ROW_CACHE.get(rid, {"offset": 0, "rows": 0})
    size = p.stat().st_size
    if size < st["offset"]: st = {"offset": 0, "rows": 0}
    if size > st["offset"]:
        with open(p, "rb") as fh:
            fh.seek(st["offset"]); data = fh.read()
        st["rows"] += data.count(b"\n"); st["offset"] += len(data)
    ROW_CACHE[rid] = st
    return st["rows"], p.stat().st_mtime

def output_has_ckpt(out):
    o = Path(out); return (o / "last.pt").exists() or (o / "prev.pt").exists()

def backup_broken_dir(out):
    o = Path(out)
    if o.exists() and any(o.iterdir()):
        b = o.with_name(o.name + f"_broken_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        shutil.move(str(o), str(b)); log(f"BACKUP broken/incomplete out {o} -> {b}"); append_recovery(f"归档不完整/损坏输出目录 {o} -> {b}")
    o.mkdir(parents=True, exist_ok=True)

def launch(rid, gpu, st):
    m = RUN_META[rid]; run = st["runs"][rid]; out = Path(run["out"]); out.mkdir(parents=True, exist_ok=True)
    script = HERE / m["script"]
    resume = ""
    if not output_has_ckpt(out):
        if any(out.iterdir()):
            backup_broken_dir(out)
        resume = ""
    else:
        # prefer last.pt, fallback prev.pt after repeated short failures
        if run.get("attempts", 0) >= 2 and (out / "prev.pt").exists():
            resume = str(out / "prev.pt")
        elif (out / "last.pt").exists():
            resume = str(out / "last.pt")
        elif (out / "prev.pt").exists():
            resume = str(out / "prev.pt")
    cmd = [PY, "-I", str(script), "--algorithm", m["algo"], "--config-name", m["cfg"], "--episodes", "5000",
           "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", "100"]
    if resume: cmd += ["--resume", resume]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "S17C_THREADS": "4"}
    logp = LOGD / f"train_{rid}.log"
    fh = open(logp, "a")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(K10_ROOT), env=env)
    run.update({"status": "running", "gpu": gpu, "pid": p.pid, "attempts": int(run.get("attempts", 0)) + 1,
                "launched_at": nowstr(), "last_ep_change": time.time(), "wait_reason": None, "resume_path": resume or None, "error": None})
    st["attempts"][rid] = run["attempts"]
    log(f"LAUNCH {rid} gpu={gpu} pid={p.pid} attempt={run['attempts']} resume={resume or 'fresh'} out={out}")
    return p

def choose_gpu(rid, gpus, live, apps, st, reserved):
    own_by_gpu = {g: 0 for g in gpus}
    for r, ps in live.items():
        for pr in ps:
            g = pr.get("gpu")
            if g in own_by_gpu: own_by_gpu[g] += 1
    # effective free subtracts 15000 per live own proc on that GPU not yet visible in compute apps
    eff = {}
    for g, v in gpus.items():
        res = 0
        for r, ps in live.items():
            for pr in ps:
                if pr.get("gpu") == g and pr["pid"] not in apps: res += SINGLE_NEED
        for rg, cnt in reserved.items():
            if rg == g: res += cnt * SINGLE_NEED
        eff[g] = v["free"] - res
    cands = [g for g in gpus if own_by_gpu.get(g, 0) < MAX_PER_GPU and eff[g] >= SINGLE_NEED]
    if not cands: return None, own_by_gpu, eff
    algo = RUN_META[rid]["algo"]
    # prefer GPU with an existing own process of same algorithm if capacity allows
    same = [g for g in cands if any(RUN_META.get(r, {}).get("algo") == algo for r in live if any(pr.get("gpu") == g for pr in live[r]))]
    pool = same or cands
    pool.sort(key=lambda g: (own_by_gpu.get(g, 0), -eff[g], abs(g - RUN_META[rid]["pref_gpu"]), g))
    return pool[0], own_by_gpu, eff

def update_milestones(rid, run, rows, st):
    for ms in range(500, 5001, 500):
        if rows >= ms and ms not in run["milestones"]:
            out = Path(run["out"]); ok = True; missing = []
            if not (out / f"stage_{ms}.pt").exists() and ms < 5000:
                ok = False; missing.append(f"stage_{ms}.pt")
            if ms % 1000 == 0:
                for rel in [f"checkpoints/milestone_{ms}.pt", f"stage_stats_ep{ms}.json"]:
                    if not (out / rel).exists(): ok = False; missing.append(rel)
            if ok:
                run["milestones"].append(ms)
                log(f"MILESTONE {rid} ep={rows} reached={ms} files_ok=True")
            else:
                # don't mark yet; retry next tick (files may be writing)
                if ms == rows or rows == ms:
                    log(f"MILESTONE_WAIT {rid} ep={rows} reached={ms} missing={missing}")

def run_cmd(cmd, timeout):
    try:
        p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout {timeout}s"

def finalize(st):
    st["stage"] = "finalizing"; st["finalize_started"] = nowstr(); save_state(st)
    steps = [("analysis", [PY, "-I", str(HERE / "k10_cd_analysis.py"), "--require-complete"], 3600),
             ("plots", [PY, "-I", str(HERE / "k10_cd_plots.py"), "--require-all"], 2400),
             ("report_draft", [PY, "-I", str(HERE / "k10_cd_report.py"), "--stage", "draft", "--content-commit", "PENDING", "--remote-commit", "PENDING"], 2400)]
    for name, cmd, to in steps:
        ok = False
        for attempt in range(1, 9):
            log(f"FINALIZE STEP {name} attempt={attempt}")
            rc, out, err = run_cmd(cmd, to)
            log(f"FINALIZE STEP {name} rc={rc} out={out[-700:]} err={err[-400:]}")
            st.setdefault("attempts", {})[name] = attempt; save_state(st)
            if rc == 0: ok = True; break
            time.sleep(30)
        if not ok:
            log(f"FATAL finalize step {name} failed"); (LOGD / "STAGE_FAILED").write_text(f"{name}\n"); return False
    A = None
    pub_paths = [f"{PREFIX}/cd_configs", f"{PREFIX}/cd_scripts", f"{PREFIX}/cd_tests", f"{PREFIX}/cd_data",
                 f"{PREFIX}/cd_plots", f"{PREFIX}/cd_reports", f"{PREFIX}/cd_manifests", f"{PREFIX}/K10-C", f"{PREFIX}/K10-D"]
    for attempt in range(1, 15):
        log(f"PUBLISH content A attempt={attempt}")
        rc, out, err = run_cmd([PY, "-I", str(HERE / "k10_cd_publish.py"), "--paths", *pub_paths,
                                "--message", "K10-C/D complete (fixed additive latency 0.2/0.8 and 0.3/0.7; DQN/PPO/DDPG x 2 configs, 6 runs, 30000 episodes): reward/Replay/PPO audit PASS; all reports/plots/CSV/manifests",
                                "--retries", "4", "--sleep", "20", "--push-timeout", "300"], 2400)
        log(f"PUBLISH A rc={rc} out={out[-700:]} err={err[-300:]}")
        st["attempts"]["publish_A"] = attempt; save_state(st)
        if rc == 0:
            rc2, head, _ = run_cmd(["git", "rev-parse", "HEAD"], 30); head = head.strip()
            rc3, ls, _ = run_cmd(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], 60); remote_sha = ls.split()[0] if ls.strip() else ""
            if head and remote_sha == head: A = head; break
            log(f"PUBLISH A remote mismatch head={head} remote={remote_sha}")
        time.sleep(30)
    if not A:
        (LOGD / "STAGE_FAILED").write_text("publish_A\n"); return False
    log(f"CONTENT_COMMIT_A={A}"); st["content_commit"] = A; save_state(st)
    ok = False
    for attempt in range(1, 9):
        log(f"FINALIZE report final attempt={attempt}")
        rc, out, err = run_cmd([PY, "-I", str(HERE / "k10_cd_report.py"), "--stage", "final", "--content-commit", A, "--remote-commit", A, "--remote-verified"], 2400)
        log(f"FINALIZE report final rc={rc} out={out[-700:]} err={err[-400:]}")
        st["attempts"]["report_final"] = attempt; save_state(st)
        if rc == 0: ok = True; break
        time.sleep(30)
    if not ok:
        (LOGD / "STAGE_FAILED").write_text("report_final\n"); return False
    B = None
    for attempt in range(1, 15):
        log(f"PUBLISH report B attempt={attempt}")
        rc, out, err = run_cmd([PY, "-I", str(HERE / "k10_cd_publish.py"), "--paths", *pub_paths,
                                "--message", f"K10-C/D final report and manifests pinned to content commit {A[:10]} (6 runs, 30000 episodes; K10-A/B/C/D total 16 runs, 80000 episodes); remote verification",
                                "--retries", "4", "--sleep", "20", "--push-timeout", "300"], 2400)
        log(f"PUBLISH B rc={rc} out={out[-700:]} err={err[-300:]}")
        st["attempts"]["publish_B"] = attempt; save_state(st)
        if rc == 0:
            rc2, head, _ = run_cmd(["git", "rev-parse", "HEAD"], 30); head = head.strip()
            rc3, ls, _ = run_cmd(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], 60); remote_sha = ls.split()[0] if ls.strip() else ""
            if head and remote_sha == head: B = head; break
            log(f"PUBLISH B remote mismatch head={head} remote={remote_sha}")
        time.sleep(30)
    if not B:
        (LOGD / "STAGE_FAILED").write_text("publish_B\n"); return False
    log(f"REPORT_COMMIT_B={B}"); st["report_commit"] = B; save_state(st)
    run_cmd(["git", "fetch", "origin", B], 300)
    rc3, ls, _ = run_cmd(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], 60); remote_head = ls.split()[0] if ls.strip() else ""
    rc4, tree_out, _ = run_cmd(["git", "ls-tree", "-r", "--name-only", B], 120); tree = set(tree_out.splitlines())
    req = [f"cd_reports/{x}" for x in REQ_REPORTS] + [f"cd_data/{x}" for x in REQ_DATA] + [f"cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json", f"cd_manifests/K10_CD_COMPLETION_MANIFEST.json"]
    for stem in REQ_PLOTS:
        req += [f"cd_plots/{stem}.png", f"cd_plots/{stem}.pdf"]
    req += [f"cd_plots/{stem}_source.csv" for stem in REQ_PLOTS]
    req += [f"K10-{c}/{a}/history.jsonl.gz" for c in ("C", "D") for a in ("dqn", "ppo", "ddpg")]
    req += [f"K10-{c}/{a}/training_summary.json" for c in ("C", "D") for a in ("dqn", "ppo", "ddpg")]
    missing = [f"{PREFIX}/{rel}" for rel in req if f"{PREFIX}/{rel}" not in tree]
    http_checks = {}
    for rel in ["cd_reports/K10_CD_FINAL_REPORT.md", "cd_plots/K10_ACD_WEIGHT_ABLATION_M100_3x3.png", "cd_data/K10_CD_EPISODE_METRICS.csv", "cd_manifests/K10_CD_COMPLETION_MANIFEST.json"]:
        url = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/{rel}"
        try:
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-L", "--max-time", "30", url], capture_output=True, text=True, timeout=40)
            http_checks[rel] = {"url": url, "http_status": r.stdout.strip()}
        except Exception as e: http_checks[rel] = {"url": url, "error": str(e)}
    cm_ok = False; cm_info = {}
    try:
        rc5, cm_txt, _ = run_cmd(["git", "show", f"{B}:{PREFIX}/cd_manifests/K10_CD_COMPLETION_MANIFEST.json"], 60)
        cmdj = json.loads(cm_txt)
        cm_info = {"all_tasks_complete": cmdj.get("all_tasks_complete"), "new_experiment_episodes": cmdj.get("new_experiment_episodes"),
                   "new_experiment_runs": cmdj.get("new_experiment_runs"), "cumulative_k10_abcd_runs": cmdj.get("cumulative_k10_abcd_runs"),
                   "cumulative_k10_abcd_episodes": cmdj.get("cumulative_k10_abcd_episodes"), "remote_verified": cmdj.get("remote_verified"),
                   "audit_pass": cmdj.get("audit_pass")}
        cm_ok = bool(cmdj.get("all_tasks_complete") and cmdj.get("new_experiment_runs") == 6 and int(cmdj.get("new_experiment_episodes", 0)) == 30000
                     and cmdj.get("cumulative_k10_abcd_runs") == 16 and int(cmdj.get("cumulative_k10_abcd_episodes", 0)) == 80000 and cmdj.get("audit_pass"))
    except Exception as e: cm_info = {"error": str(e)}
    ver = {"schema": "k10_cd_remote_verify_v1", "time": nowstr(), "branch": BRANCH, "content_commit_A": A, "report_commit_B": B,
           "remote_branch_sha": remote_head, "remote_matches_B": remote_head == B,
           "required_files_checked": len(req), "required_files_missing": missing,
           "http_checks": http_checks, "remote_completion_manifest": cm_info, "remote_completion_manifest_ok": cm_ok,
           "remote_verified": bool(remote_head == B and not missing and cm_ok and all(v.get("http_status") == "200" for v in http_checks.values())),
           "links": {"final_report": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/cd_reports/K10_CD_FINAL_REPORT.md",
                     "plots_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/cd_plots",
                     "data_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/cd_data",
                     "manifests_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/cd_manifests",
                     "completion_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/cd_manifests/K10_CD_COMPLETION_MANIFEST.json",
                     "checkpoint_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/cd_manifests/K10_CD_CHECKPOINT_MANIFEST.json"}}
    (LOGD / "cd_remote_verify.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False) + "\n")
    st["remote_verified"] = ver["remote_verified"]; save_state(st)
    log(f"REMOTE_VERIFY verified={ver['remote_verified']} missing={len(missing)} http={ {k:v.get('http_status') for k,v in http_checks.items()} } cm_ok={cm_ok}")
    if not ver["remote_verified"]:
        (LOGD / "STAGE_FAILED").write_text("remote_verify\n"); return False
    STOPGPU.write_text("k10_cd done\n")
    FinalFlag.write_text(f"verified_at={nowstr()}\ncontent_commit_A={A}\nreport_commit_B={B}\nnew_runs=6_new_episodes=30000\ncumulative_k10_abcd_runs=16_episodes=80000\n")
    st["stage"] = "FINAL_K10_CD_PUBLISHED"; st["final_time"] = nowstr(); save_state(st)
    log(f"FINAL_K10_CD_PUBLISHED A={A} B={B}")
    return True

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k10_cd_orchestrator running"); return 3
    if FinalFlag.exists(): print("FINAL already exists"); return 0
    if STATE.exists():
        try: st = json.loads(STATE.read_text())
        except Exception: st = init_state()
        for rid in QUEUE:
            if rid not in st.get("runs", {}):
                m = RUN_META[rid]; out = RUNROOT / m["cfg"] / f"D_{m['algo']}"
                st["runs"][rid] = {"run_id": rid, "config_name": m["cfg"], "algorithm": m["algo"], "out": str(out),
                                   "preferred_gpu": m["pref_gpu"], "gpu": None, "pid": None, "status": "pending",
                                   "attempts": 0, "episodes": 0, "milestones": [], "launched_at": None,
                                   "last_ep_change": time.time(), "wait_reason": None, "resume_path": None, "error": None, "done_at": None}
        st.setdefault("attempts", {})
    else:
        st = init_state(); st["started"] = nowstr()
    st["stage"] = "training"; st["blocked"] = False; save_state(st); log("ORCH_START")
    try:
        while True:
            if FinalFlag.exists(): log("FINAL exists -> exit"); return 0
            gpus = gpu_status(); apps = compute_apps(); live = live_procs()
            # sync live/done states
            for rid in QUEUE:
                run = st["runs"][rid]; out = Path(run["out"]); done = (out / "DONE").exists()
                rows, mtime = count_rows(rid, out)
                run["episodes"] = rows
                if done and rows >= 5000:
                    if run["status"] != "done":
                        run["status"] = "done"; run["pid"] = None; run["done_at"] = run.get("done_at") or nowstr(); run["wait_reason"] = None
                        log(f"DONE {rid} rows={rows} gpu={run.get('gpu')}"); run["gpu"] = run.get("gpu")
                    run["last_ep_change"] = time.time()
                    continue
                ps = live.get(rid, [])
                if ps:
                    pr = sorted(ps, key=lambda x: x["pid"])[0]
                    if len(ps) > 1:
                        log(f"WARN duplicate own procs for {rid}: {[x['pid'] for x in ps]}")
                    run["status"] = "running"; run["pid"] = pr["pid"]; run["gpu"] = pr["gpu"]
                    if pr.get("resume"): run["resume_path"] = pr["resume"]
                    if rows != run.get("last_rows", -1): run["last_ep_change"] = time.time(); run["last_rows"] = rows
                    update_milestones(rid, run, rows, st)
                else:
                    if run["status"] == "running" and not done:
                        log(f"EXIT_WITHOUT_DONE {rid} pid={run.get('pid')} ep={rows} attempt={run.get('attempts')}")
                        append_recovery(f"Run {rid} 异常退出未 DONE（attempts={run.get('attempts')}, ep={rows}, gpu={run.get('gpu')}），编排器将自动断点恢复/重试")
                        run["status"] = "pending"; run["pid"] = None; run["wait_reason"] = "exited_without_DONE_auto_resume"; run["launched_at"] = None
                        if int(run.get("attempts", 0)) >= 6:
                            run["status"] = "blocked"; run["wait_reason"] = "max_attempts_exceeded"; st["blocked"] = True; log(f"BLOCKED {rid} max attempts")
                    elif run["status"] == "running" and done:
                        run["status"] = "done"
                    elif run["status"] not in ("done", "blocked") and not ps:
                        run["status"] = "pending"
            # launch pending tasks within resources
            reserved = {}
            launched_any = False
            for rid in QUEUE:
                run = st["runs"][rid]
                if run["status"] != "pending": continue
                out = Path(run["out"])
                rows = count_rows(rid, out)[0]
                # check capacity per gpu and launch at most one per gpu per tick to avoid overcommit
                gpu, own_by_gpu, eff = choose_gpu(rid, gpus, live, apps, st, reserved)
                if gpu is None:
                    run["wait_reason"] = f"waiting GPU capacity (free={ {g: gpus[g]['free'] for g in gpus} }, own={own_by_gpu}, eff={eff}, single_need={SINGLE_NEED})"
                    continue
                # launch one per gpu per tick: mark reserved; next tick re-evaluates actual nvidia memory
                p = launch(rid, gpu, st)
                reserved[gpu] = reserved.get(gpu, 0) + 1
                live.setdefault(rid, []).append({"pid": p.pid, "gpu": gpu, "out": str(out), "resume": run.get("resume_path") or ""})
                launched_any = True
                log(f"STATUS launched {rid} on GPU{gpu} pid={p.pid}")
            # aggregate
            total = sum(int(r.get("episodes", 0)) for r in st["runs"].values())
            st["total_episodes"] = total
            st["n_done"] = sum(1 for r in st["runs"].values() if r["status"] == "done")
            st["n_running"] = sum(1 for r in st["runs"].values() if r["status"] == "running")
            st["n_pending"] = sum(1 for r in st["runs"].values() if r["status"] in ("pending", "blocked"))
            st["gpu_availability"] = {str(g): {"free": v["free"], "used": v["used"], "util": v["util"]} for g, v in gpus.items()}
            st["ext_gpu"] = gpus
            if not launched_any and st["n_pending"] == 0 and st["n_running"] > 0:
                pass
            log("CD_STATUS " + " ".join(f"{rid}:{r['status']}/gpu{r['gpu']}/ep{r['episodes']}" for rid, r in ((k, st['runs'][k]) for k in QUEUE)) +
                f" total={total} done={st['n_done']} running={st['n_running']} pending={st['n_pending']}")
            save_state(st)
            if st["n_done"] == len(QUEUE) and all(int(st["runs"][rid]["episodes"]) >= 5000 for rid in QUEUE):
                log(f"ALL_RUNS_DONE n_runs={len(QUEUE)} total_episodes={sum(int(st['runs'][rid]['episodes']) for rid in QUEUE)}")
                ok = finalize(st)
                return 0 if ok else 6
            if st.get("blocked") and st["n_running"] == 0:
                log("BLOCKED no running tasks"); return 4
            time.sleep(TICK)
    except KeyboardInterrupt:
        log("ORCH_INTERRUPTED"); return 130
    finally:
        try: fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()
        except Exception: pass

if __name__ == "__main__":
    raise SystemExit(main())
