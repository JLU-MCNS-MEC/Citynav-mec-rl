#!/usr/bin/env python3
"""K9-C finalize daemon: waits for DQN/DDPG/SAC 5000-episode DONE, copies complete
training histories into repo data/, runs analysis -> plots -> final reports,
publishes content commit A, regenerates pinned reports+manifest, publishes B,
verifies remote B, writes FINAL_K9C_PUBLISHED. Single instance."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9C = HERE.parent; REPO = K9C.parents[5]
sys.path.insert(0, str(HERE))
from k9c_final_report import FIG_STEMS, REQ_REPORTS, PREFIX
LOGD = Path("/data/citynav_mec/logs/p9_k9c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
REP = K9C / "reports"; DATA = K9C / "data"; PLOTS = K9C / "plots"
STATE = LOGD / "stage_state.json"; LOCK = LOGD / "stage_daemon.lock"; LOG = LOGD / "stage_daemon.log"
MARKER = LOGD / "FINAL_K9C_PUBLISHED"; VERIFY = LOGD / "k9c_remote_verify.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"; PUBLISH = HERE / "k9c_publish.py"
ALGOS = ["dqn", "ddpg", "sac"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(LOG, "a") as fh: fh.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def jload(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def run(cmd, timeout=1800):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    try:
        p = subprocess.run(cmd, cwd=str(K9C), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-4000:], (p.stderr or "")[-3000:]
    except subprocess.TimeoutExpired: return 124, "", f"timeout {timeout}s"
    except Exception as e: return 125, "", f"{type(e).__name__}: {e}"
def train_live():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
    except Exception: return True
    return any("train_p9k9c.py" in ln and "python" in ln and "--config-name K9-C" in ln for ln in ps.splitlines())
def all_done():
    for a in ALGOS:
        out = RUNROOT / f"D_{a}"; hp = out / "history.jsonl"
        if not (out / "DONE").exists() or not hp.exists(): return False
        try: n = sum(1 for ln in hp.read_text().splitlines() if ln.strip())
        except Exception: return False
        if n != 5000: return False
    return True
def copy_histories():
    DATA.mkdir(exist_ok=True)
    for a in ALGOS:
        src = RUNROOT / f"D_{a}/history.jsonl"; dst = DATA / f"training_history_{a}.jsonl"
        tmp = dst.with_name(dst.name + ".tmp"); shutil.copy2(src, tmp); os.replace(tmp, dst)
    log("copied complete 3 training histories into data/")
def publish(paths, msg):
    cmd = [PY, "-I", str(PUBLISH), "--retries", "6", "--sleep", "25", "--message", msg, "--paths"] + paths
    rc, out, err = run(cmd, timeout=3600)
    head = run(["git", "rev-parse", "HEAD"], timeout=30)[1].strip()
    ok = (rc == 0 and "PUSH OK" in out)
    log(f"publish rc={rc} ok={ok} head={head} out={out[-500:] if out else ''} err={err[-300:] if err else ''}")
    return ok, head
def verify_remote(commit):
    try:
        p = subprocess.run(["git", "ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"],
                           cwd=str(REPO), capture_output=True, text=True, timeout=120)
        remote_sha = p.stdout.split()[0] if (p.returncode == 0 and p.stdout.strip()) else None
    except Exception: remote_sha = None
    try:
        p = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=str(REPO),
                           capture_output=True, text=True, timeout=120)
        paths = set(p.stdout.splitlines()) if p.returncode == 0 else set()
    except Exception: paths = set()
    req = [f"reports/{r}" for r in REQ_REPORTS] + [
        "data/K9C_M100_SOURCE_DATA.csv", "data/K9C_K9A_M100_SOURCE_DATA.csv",
        "data/K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv", "data/K9C_FAST_FAILURE_SOURCE_DATA.csv",
        "data/K9C_STAGE_EPISODE_STATS.csv", "data/k9c_analysis_summary.json",
        "data/K9C_REWARD_DECOMPOSITION.csv", "data/k9c_smoke_summary.json",
        "data/training_history_dqn.jsonl", "data/training_history_ddpg.jsonl", "data/training_history_sac.jsonl",
        "configs/k9c_config.json", "configs/k9c_runs.json",
        "scripts/k9c_common.py", "scripts/train_p9k9c.py", "scripts/k9c_analysis.py", "scripts/k9c_plots.py",
        "scripts/k9c_final_report.py", "scripts/k9c_queue.py", "scripts/k9c_monitor.py", "scripts/k9c_watchdog.py"]
    for stem in FIG_STEMS: req += [f"plots/{stem}.png", f"plots/{stem}.pdf"]
    for letter in "ABCDEF":
        req.append(f"data/K9C_PANEL_{letter}_SOURCE_DATA.csv")
    for letter in "ABCDEFGHIJ":
        req.append(f"data/K9C_COMPARE_PANEL_{letter}_SOURCE_DATA.csv")
    for letter in "ABCDEF":
        req.append(f"data/K9C_FAST_FAILURE_PANEL_{letter}_SOURCE_DATA.csv")
    missing = [f"{PREFIX}/{x}" for x in req if f"{PREFIX}/{x}" not in paths]
    return {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha,
            "remote_matches_commit": bool(remote_sha == commit), "required_remote_paths_checked": len(req),
            "missing_required_paths": missing, "remote_verified": bool(remote_sha == commit and not missing)}

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k9c stage daemon already running"); return 3
    Path(LOGD / "stage_daemon.pid").write_text(str(os.getpid()) + "\n")
    st = jload(STATE, {}) or {}
    log(f"k9c stage daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists(): log("FINAL_K9C_PUBLISHED exists; daemon exiting"); return 0
        try:
            if not all_done() or train_live(): time.sleep(60); continue
            time.sleep(20)
            if not st.get("analysis_done"):
                log("all 3 K9-C training done; copying histories and running analysis")
                copy_histories()
                rc, out, err = run([PY, "-I", str(HERE / "k9c_analysis.py"), "--require-complete"], timeout=1800)
                log(f"analysis rc={rc} out={out[-600:]} err={err[-500:]}")
                summ = jload(DATA / "k9c_analysis_summary.json", {}) or {}
                if rc != 0 or not summ.get("audit_pass"):
                    log(f"analysis not PASS rc={rc} audit_pass={summ.get('audit_pass')}; retry later"); time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k9c_plots.py")], timeout=1800)
                log(f"plots rc={rc} out={out[-600:]} err={err[-500:]}")
                if rc != 0: time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k9c_final_report.py")], timeout=1800)
                log(f"report draft rc={rc} out={out[-600:]} err={err[-500:]}")
                man = jload(REP / "K9C_COMPLETION_MANIFEST.json", {}) or {}
                if rc != 0 or not man.get("all_tasks_complete"):
                    log(f"draft manifest not complete: {man.get('checks')}"); time.sleep(120); continue
                st["analysis_done"] = {"at": nowstr()}; STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("content_commit"):
                paths = [f"{PREFIX}/scripts", f"{PREFIX}/tests", f"{PREFIX}/configs", f"{PREFIX}/reports",
                         f"{PREFIX}/plots", f"{PREFIX}/data", f"{PREFIX}/.gitignore"]
                ok, A = publish(paths, "K9-C complete: DQN/DDPG/SAC 5000 episodes each (15000 episodes), direct single-step reward, reward/Replay audit PASS, 2x3 core + K9A-vs-K9C 2x5 + fast-failure 2x3 figures, full training histories, convergence/SR/fast-failure/historical analyses, final report")
                if not ok or not A: time.sleep(60); continue
                st["content_commit"] = A; STATE.write_text(json.dumps(st, indent=1)); log(f"content commit A={A}")
            A = st["content_commit"]
            if not st.get("verified_publish"):
                rc, out, err = run([PY, "-I", str(HERE / "k9c_final_report.py"), "--git-content-commit", A,
                                    "--remote-verified", "--remote-commit", A], timeout=1800)
                log(f"report pinned rc={rc} out={out[-400:]} err={err[-300:]}")
                paths = [f"{PREFIX}/reports/K9C_FINAL_REPORT.md", f"{PREFIX}/reports/K9C_COMPLETION_MANIFEST.json"]
                okB, B = publish(paths, "K9-C final report and completion manifest: pinned content-commit links, remote verification, all_tasks_complete=true")
                if not okB or not B: time.sleep(60); continue
                st["manifest_commit"] = B; STATE.write_text(json.dumps(st, indent=1))
            B = st.get("manifest_commit"); verB = verify_remote(B); log(f"remote verify B={B}: {verB}")
            if not verB.get("remote_verified"): time.sleep(60); continue
            man = jload(REP / "K9C_COMPLETION_MANIFEST.json", {}) or {}
            if not (man.get("all_tasks_complete") and man.get("remote_verified")):
                log(f"manifest fields not ready: {man.get('all_tasks_complete')}/{man.get('remote_verified')}"); time.sleep(60); continue
            VERIFY.write_text(json.dumps({"verified_at": nowstr(), "content_commit": A, "manifest_commit": B,
                                          "remote_verify_content": verify_remote(A), "remote_verify_final": verB}, indent=1) + "\n")
            MARKER.write_text(json.dumps({"experiment": "Stage 17D-P9-K9-C", "content_commit": A, "manifest_commit": B,
                                          "final_commit": B, "remote_verified": True, "all_tasks_complete": True,
                                          "at": nowstr()}, indent=1) + "\n")
            (LOGD / "STOPGPU").write_text("stop\n")
            log(f"FINAL_K9C_PUBLISHED final_commit={B} content_commit={A}")
            return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)

if __name__ == "__main__":
    raise SystemExit(main())
