#!/usr/bin/env python3
"""Wait for all five K8-C1 val_seen evaluation runs, generate report, publish
only K8-C paths to GitHub (retries, no force), verify remote files, write marker."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K8C = HERE.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k8c_val_seen"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1")
MARKER = LOGD / "FINAL_K8C1_VAL_SEEN_PUBLISHED"; VERIFY = LOGD / "remote_verify.json"
LOG = LOGD / "finalize.log"; STATE = LOGD / "finalize_state.json"; LOCK = LOGD / "finalize.lock"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
PUBLISH = HERE / "k8c_publish.py"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
REQ = ["reports/K8C1_VAL_SEEN_EVAL_REPORT.md", "reports/K8C1_VAL_SEEN_SUMMARY.csv",
       "reports/K8C1_VAL_SEEN_FAILURE_TYPES.csv", "reports/K8C1_VAL_SEEN_MANIFEST.json",
       "data/K8C1_VAL_SEEN_PER_TASK.csv", "data/K8C1_VAL_SEEN_ANALYSIS.json",
       "scripts/k8c_eval.py", "scripts/k8c_val_seen_queue.py", "scripts/k8c_val_seen_monitor.py",
       "scripts/k8c_val_seen_report.py", "scripts/k8c_val_seen_finalize.py"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as f: f.write(line + "\n")
    except Exception: pass
def run(cmd, timeout=1800):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        p = subprocess.run(cmd, cwd=str(K8C), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-3000:], (p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired: return 124, "", f"timeout {timeout}s"
    except Exception as e: return 125, "", f"{type(e).__name__}: {e}"
def all_done():
    for a in ALGOS:
        d = RUNROOT / a
        if not ((d / "DONE").exists() and (d / "complete.json").exists() and (d / "journal.jsonl").exists()): return False
        try:
            n = sum(1 for ln in (d / "journal.jsonl").read_text().splitlines() if ln.strip())
        except Exception: return False
        if n != 2498: return False
    return True
def eval_live():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
    except Exception: return True
    return any("k8c_eval.py" in ln and "k8c_val_seen/K8-C1" in ln and "python" in ln for ln in ps.splitlines())
def publish(paths, msg):
    rc, out, err = run([PY, "-I", str(PUBLISH), "--retries", "5", "--sleep", "15", "--message", msg, "--paths"] + paths, timeout=1800)
    head = run(["git", "rev-parse", "HEAD"], timeout=30)[1].strip()
    ok = (rc == 0 and "PUSH OK" in out)
    log(f"publish rc={rc} ok={ok} head={head} out={out[-300:]} err={err[-200:]}")
    return ok, head, out
def verify_remote(commit):
    try:
        p = subprocess.run(["git", "ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"], cwd=str(REPO), capture_output=True, text=True, timeout=90)
        remote_sha = p.stdout.split()[0] if (p.returncode == 0 and p.stdout.strip()) else None
    except Exception: remote_sha = None
    try:
        p = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=str(REPO), capture_output=True, text=True, timeout=60)
        paths = set(p.stdout.splitlines()) if p.returncode == 0 else set()
    except Exception: paths = set()
    missing = [f"{PREFIX}/{x}" for x in REQ if f"{PREFIX}/{x}" not in paths]
    return {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha, "remote_matches_commit": remote_sha == commit,
            "required_paths": len(REQ), "missing_required_paths": missing, "remote_verified": bool(remote_sha == commit and not missing)}
def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k8c_val_seen_finalize already running"); return 3
    log(f"K8C1_VALSEEN_FINALIZE_START pid={os.getpid()}")
    st = {}
    if STATE.exists():
        try: st = json.loads(STATE.read_text())
        except Exception: st = {}
    while True:
        if MARKER.exists(): log("marker exists; exiting"); return 0
        try:
            if not all_done():
                time.sleep(30); continue
            time.sleep(10)
            if not st.get("report_done"):
                rc, out, err = run([PY, "-I", str(HERE / "k8c_val_seen_report.py")], timeout=1800)
                log(f"report rc={rc} out={out[-500:]} err={err[-300:]}")
                man = {}
                try: man = json.loads((K8C / "reports/K8C1_VAL_SEEN_MANIFEST.json").read_text())
                except Exception: pass
                if rc != 0 or not man.get("audit_pass"):
                    log("report not PASS yet; retry later"); time.sleep(120); continue
                st["report_done"] = {"at": nowstr()}; STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("published"):
                paths = [f"{PREFIX}/scripts/k8c_eval.py", f"{PREFIX}/scripts/k8c_val_seen_queue.py",
                         f"{PREFIX}/scripts/k8c_val_seen_monitor.py", f"{PREFIX}/scripts/k8c_val_seen_report.py",
                         f"{PREFIX}/scripts/k8c_val_seen_finalize.py",
                         f"{PREFIX}/reports/K8C1_VAL_SEEN_EVAL_REPORT.md", f"{PREFIX}/reports/K8C1_VAL_SEEN_SUMMARY.csv",
                         f"{PREFIX}/reports/K8C1_VAL_SEEN_FAILURE_TYPES.csv", f"{PREFIX}/reports/K8C1_VAL_SEEN_MANIFEST.json",
                         f"{PREFIX}/data/K8C1_VAL_SEEN_PER_TASK.csv", f"{PREFIX}/data/K8C1_VAL_SEEN_ANALYSIS.json"]
                ok, head, out = publish(paths, "K8-C1 five-algorithm Val-Seen frozen-policy closed-loop evaluation complete: 5 x 2498 = 12,490 tasks, audit PASS, 3-GPU <=2 processes/GPU, report/CSV/JSON")
                if not ok:
                    time.sleep(60); continue
                st["published"] = {"at": nowstr(), "commit": head}; STATE.write_text(json.dumps(st, indent=1))
            commit = st["published"]["commit"]
            ver = verify_remote(commit)
            log(f"remote verify={ver}")
            if not ver.get("remote_verified"):
                time.sleep(60); continue
            VERIFY.write_text(json.dumps(ver, indent=1) + "\n")
            MARKER.write_text(json.dumps({"experiment": "Stage 17D-P9-K8-C1-val_seen", "commit": commit,
                                          "remote_verified": True, "audit_pass": True, "at": nowstr()}, indent=1) + "\n")
            log(f"FINAL_K8C1_VAL_SEEN_PUBLISHED commit={commit}")
            return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)

if __name__ == "__main__":
    raise SystemExit(main())
