#!/usr/bin/env python3
"""K8-B training-only finalize daemon: waits for DQN/SAC/TD3 5000-episode DONE,
runs analysis + plots + final report, publishes to GitHub with remote verify,
writes FINAL_K8B_PUBLISHED. Single instance."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
K8B = HERE.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
REP = K8B / "reports"; DATA = K8B / "data"; FIG = K8B / "figures"
STATE = LOGD / "stage_state.json"; LOCK = LOGD / "stage_daemon.lock"; LOG = LOGD / "stage_daemon.log"
MARKER = LOGD / "FINAL_K8B_PUBLISHED"; VERIFY = LOGD / "k8b_remote_verify.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ["dqn", "sac", "td3"]
PUBLISH = HERE / "k8b_publish.py"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8b_success_gated_latency_reward"
FIG_STEMS = ["K8B_FIG1_CORE_TRAINING_RESULTS", "K8B_FIG2_FOUR_STAGE_REWARD_COMPARISON",
             "K8B_FIG3_FAST_FAILURE_DIAGNOSTICS", "K8B_FIG3B_FAST_FAILURE_CONTROLS_K7D_K8A",
             "K8B_FIG4_FAST_FAILURE_CONTRIBUTION_ANALYSIS"]
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(LOG, "a") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def load_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def run(cmd, timeout=1800):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    try:
        p = subprocess.run(cmd, cwd=str(K8B), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-3000:], (p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired: return 124, "", f"timeout {timeout}s"
    except Exception as e: return 125, "", f"{type(e).__name__}: {e}"
def train_live():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
    except Exception: return True
    for ln in ps.splitlines():
        if "train_p9k8b.py" in ln and "python" in ln and any(f"--algorithm {a}" in ln for a in ALGOS): return True
    return False
def all_done():
    for a in ALGOS:
        out = RUNROOT / f"D_{a}"; hp = out / "history.jsonl"
        if not (out / "DONE").exists() or not hp.exists(): return False
        try:
            n = sum(1 for ln in hp.read_text().splitlines() if ln.strip())
        except Exception: return False
        if n != 5000: return False
    return True
def publish(paths, msg):
    cmd = [PY, "-I", str(PUBLISH), "--retries", "5", "--sleep", "15", "--message", msg]
    if paths: cmd += ["--paths"] + paths
    rc, out, err = run(cmd, timeout=1800)
    head = run(["git", "rev-parse", "HEAD"], timeout=30)[1].strip()
    ok = (rc == 0 and "PUSH OK" in out)
    log(f"publish rc={rc} ok={ok} head={head} out={out[-400:] if out else ''} err={err[-300:] if err else ''}")
    return ok, head
def verify_remote(commit):
    try:
        p = subprocess.run(["git", "ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"],
                           cwd=str(REPO), capture_output=True, text=True, timeout=90)
        remote_sha = p.stdout.split()[0] if (p.returncode == 0 and p.stdout.strip()) else None
    except Exception: remote_sha = None
    try:
        p = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=str(REPO),
                           capture_output=True, text=True, timeout=60)
        paths = set(p.stdout.splitlines()) if p.returncode == 0 else set()
    except Exception: paths = set()
    req = ["reports/K8B_FINAL_REPORT.md", "reports/K8B_COMPLETION_MANIFEST.json",
           "reports/K8B_GPU_RESOURCE_REPORT.md", "reports/K8B_TRAINING_PROGRESS_REPORT.md",
           "reports/K8B_TRAINING_STATISTICS.csv", "reports/K8B_FAST_FAILURE_ANALYSIS_REPORT.md",
           "reports/K8B_FAILURE_TYPE_ANALYSIS.csv", "reports/K8B_LATENCY_DECOMPOSITION.csv",
           "reports/K8B_K6B_K7D_K8A_COMPARISON_REPORT.md", "reports/K8B_REWARD_CORRECTNESS_AUDIT.md",
           "reports/K8B_UNIT_TEST_REPORT.md", "reports/K8B_REWARD_SPEC.md", "reports/K8B_EXPERIMENT_PLAN.md",
           "reports/K8B_EFFECTIVE_CONFIG_MATRIX.md", "data/K8B_M100_SOURCE_DATA.csv",
           "data/K8B_K6B_K7D_K8A_COMPARISON.csv", "data/K8B_TRAINING_PAIRED_DIAGNOSTICS.csv"]
    for stem in FIG_STEMS:
        req += [f"figures/{stem}.png", f"figures/{stem}.pdf"]
    missing = [f"{PREFIX}/{x}" for x in req if f"{PREFIX}/{x}" not in paths]
    return {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha,
            "remote_matches_commit": bool(remote_sha == commit), "required_remote_paths_checked": len(req),
            "missing_required_paths": missing, "remote_verified": bool(remote_sha == commit and not missing)}
def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k8b stage daemon already running"); return 3
    Path(LOGD / "stage_daemon.pid").write_text(str(os.getpid()) + "\n")
    st = load_json(STATE, {}) or {}
    log(f"k8b stage daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists():
            log("FINAL_K8B_PUBLISHED exists; daemon exiting"); return 0
        try:
            if not all_done() or train_live():
                time.sleep(60); continue
            if not st.get("analysis_done"):
                log("all 3 training done; running analysis")
                rc, out, err = run([PY, "-I", str(HERE / "k8b_analysis.py"), "--require-complete"], timeout=1800)
                log(f"analysis rc={rc} out={out[-500:]} err={err[-300:]}")
                summ = load_json(DATA / "analysis_summary.json", {})
                if rc != 0 or not summ.get("audit_pass"):
                    log(f"analysis not PASS rc={rc} audit_pass={summ.get('audit_pass')}; retry later")
                    time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k8b_plots.py")], timeout=1200)
                log(f"plots rc={rc} out={out[-500:]} err={err[-300:]}")
                if rc != 0:
                    time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k8b_final_report.py")], timeout=900)
                log(f"report draft rc={rc} out={out[-500:]} err={err[-300:]}")
                man = load_json(REP / "K8B_COMPLETION_MANIFEST.json", {})
                if rc != 0 or not man.get("all_tasks_complete"):
                    log(f"draft manifest not complete: {man.get('checks')}")
                    time.sleep(120); continue
                st["analysis_done"] = {"at": nowstr()}; STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("content_commit"):
                paths = [f"{PREFIX}/scripts", f"{PREFIX}/tests", f"{PREFIX}/configs", f"{PREFIX}/reports", f"{PREFIX}/figures", f"{PREFIX}/data", f"{PREFIX}/.gitignore"]
                ok, A = publish(paths, "K8-B complete: DQN/SAC/TD3 5000 episodes, reward/terminal-compensation/replay audit PASS, unified K6B/K7D/K8A comparison, fast-failure diagnosis, decomposition, Figures 1-4, final report")
                if not ok or not A:
                    time.sleep(60); continue
                st["content_commit"] = A; STATE.write_text(json.dumps(st, indent=1)); log(f"content commit A={A}")
            A = st["content_commit"]
            if not st.get("verified_publish"):
                rc, out, err = run([PY, "-I", str(HERE / "k8b_final_report.py"),
                                    "--git-content-commit", A, "--remote-verified", "--remote-commit", A], timeout=900)
                log(f"report verified-embed rc={rc} out={out[-300:]} err={err[-200:]}")
                paths = [f"{PREFIX}/reports/K8B_FINAL_REPORT.md", f"{PREFIX}/reports/K8B_COMPLETION_MANIFEST.json"]
                okB, B = publish(paths, "K8-B final report and completion manifest: pinned links and remote verification")
                if not okB or not B:
                    time.sleep(60); continue
                st["manifest_commit"] = B; STATE.write_text(json.dumps(st, indent=1))
            B = st.get("manifest_commit")
            verB = verify_remote(B)
            log(f"remote verify B={B}: {verB}")
            if not verB.get("remote_verified"):
                time.sleep(60); continue
            man = load_json(REP / "K8B_COMPLETION_MANIFEST.json", {})
            if not (man.get("all_tasks_complete") and man.get("remote_verified")):
                log(f"manifest fields not ready: {man.get('all_tasks_complete')}/{man.get('remote_verified')}")
                time.sleep(60); continue
            VERIFY.write_text(json.dumps({"verified_at": nowstr(), "content_commit": A, "manifest_commit": B,
                                          "remote_verify_final": verB, "remote_verify_content": verify_remote(A)}, indent=1) + "\n")
            MARKER.write_text(json.dumps({"experiment": "Stage 17D-P9-K8-B", "content_commit": A, "manifest_commit": B,
                                          "final_commit": B, "remote_verified": True, "all_tasks_complete": True,
                                          "at": nowstr()}, indent=1) + "\n")
            (LOGD / "STOPGPU").write_text("stop\n")
            log(f"FINAL_K8B_PUBLISHED final_commit={B} content_commit={A}")
            return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)
if __name__ == "__main__":
    raise SystemExit(main())
