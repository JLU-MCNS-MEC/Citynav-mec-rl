#!/usr/bin/env python3
"""K8-C finalize daemon (single instance): waits for all 10 runs DONE (5000 eps
each), runs analysis -> plots -> final reports, publishes content commit A,
regenerates reports with pinned content-commit links, publishes report+manifest
commit B, verifies remote B, writes FINAL_K8C_PUBLISHED and STOPGPU."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k8c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
REP = K8C / "reports"; DATA = K8C / "data"; FIG = K8C / "figures"
STATE = LOGD / "stage_state.json"; LOCK = LOGD / "stage_daemon.lock"; LOG = LOGD / "stage_daemon.log"
MARKER = LOGD / "FINAL_K8C_PUBLISHED"; VERIFY = LOGD / "k8c_remote_verify.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
CONFIGS = ["K8-C1", "K8-C2"]; ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
PUBLISH = HERE / "k8c_publish.py"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8c_exponential_gated_reward"
FIG_STEMS = ["K8C_TWO_CONFIGS_FIVE_ALGORITHMS_M100_6PANELS",
             "K8C_C1_REWARD_M100", "K8C_C1_SR_M100", "K8C_C1_SUCCESS_CUMULATIVE_LATENCY_M100",
             "K8C_C2_REWARD_M100", "K8C_C2_SR_M100", "K8C_C2_SUCCESS_CUMULATIVE_LATENCY_M100"]
REQ_REPORTS = ["K8C_EXPERIMENT_PLAN.md", "K8C_REWARD_SPEC.md", "K8C_EFFECTIVE_CONFIG_MATRIX.md",
               "K8C_UNIT_TEST_REPORT.md", "K8C_REWARD_CORRECTNESS_AUDIT.md",
               "K8C_TRAINING_PROGRESS_REPORT.md", "K8C_TRAINING_STATISTICS.csv",
               "K8C1_FIVE_ALGORITHMS_RESULTS.md", "K8C2_FIVE_ALGORITHMS_RESULTS.md",
               "K8C_WEIGHT_ABLATION_REPORT.md", "K8C_FAST_FAILURE_ANALYSIS_REPORT.md",
               "K8C_CONVERGENCE_ANALYSIS_REPORT.md", "K8C_GPU_RESOURCE_REPORT.md",
               "K8C_FINAL_REPORT.md", "K8C_COMPLETION_MANIFEST.json",
               "K8C_FAILURE_TYPE_ANALYSIS.csv", "K8C_LATENCY_DECOMPOSITION.csv"]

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
        p = subprocess.run(cmd, cwd=str(K8C), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-3000:], (p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout {timeout}s"
    except Exception as e:
        return 125, "", f"{type(e).__name__}: {e}"
def train_live():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
    except Exception: return True
    return any("train_p9k8c.py" in ln and "python" in ln for ln in ps.splitlines())
def all_done():
    for cfg in CONFIGS:
        for a in ALGOS:
            out = RUNROOT / cfg / f"D_{a}"; hp = out / "history.jsonl"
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
    req = [f"reports/{r}" for r in REQ_REPORTS] + [
        "data/K8C_M100_SOURCE_DATA.csv", "data/K8C_M100_ALL_TASK_AVG_D.csv", "data/k8c_smoke_summary.json",
        "data/k8c_resume_e2e_summary.json", "data/analysis_summary.json",
        "configs/k8c_runs.json", "K8-C1/configs/k8c1_config.json", "K8-C2/configs/k8c2_config.json",
        "scripts/k8c_common.py", "scripts/train_p9k8c.py", "scripts/k8c_analysis.py",
        "scripts/k8c_plots.py", "scripts/k8c_final_report.py", "tests/test_k8c_reward_replay.py",
        "tests/run_k8c_smoke.py", "tests/test_k8c_checkpoint_isolation.py"]
    for stem in FIG_STEMS:
        req += [f"figures/{stem}.png", f"figures/{stem}.pdf"]
    missing = [f"{PREFIX}/{x}" for x in req if f"{PREFIX}/{x}" not in paths]
    return {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha,
            "remote_matches_commit": bool(remote_sha == commit),
            "required_remote_paths_checked": len(req), "missing_required_paths": missing,
            "remote_verified": bool(remote_sha == commit and not missing)}
def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k8c stage daemon already running"); return 3
    Path(LOGD / "stage_daemon.pid").write_text(str(os.getpid()) + "\n")
    st = load_json(STATE, {}) or {}
    log(f"k8c stage daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists():
            log("FINAL_K8C_PUBLISHED exists; daemon exiting"); return 0
        try:
            if not all_done() or train_live():
                time.sleep(60); continue
            time.sleep(20)  # let queue/monitor record final done_at/heartbeat
            if not st.get("analysis_done"):
                log("all 10 training done; running analysis")
                rc, out, err = run([PY, "-I", str(HERE / "k8c_analysis.py"), "--require-complete"], timeout=1800)
                log(f"analysis rc={rc} out={out[-500:]} err={err[-300:]}")
                summ = load_json(DATA / "analysis_summary.json", {})
                if rc != 0 or not summ.get("audit_pass"):
                    log(f"analysis not PASS rc={rc} audit_pass={summ.get('audit_pass')}; retry later")
                    time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k8c_plots.py")], timeout=1200)
                log(f"plots rc={rc} out={out[-500:]} err={err[-300:]}")
                if rc != 0:
                    time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k8c_final_report.py")], timeout=1200)
                log(f"report draft rc={rc} out={out[-500:]} err={err[-300:]}")
                man = load_json(REP / "K8C_COMPLETION_MANIFEST.json", {})
                if rc != 0 or not man.get("all_tasks_complete"):
                    log(f"draft manifest not complete: {man.get('checks')}")
                    time.sleep(120); continue
                st["analysis_done"] = {"at": nowstr()}; STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("content_commit"):
                paths = [f"{PREFIX}/scripts", f"{PREFIX}/tests", f"{PREFIX}/configs", f"{PREFIX}/reports",
                         f"{PREFIX}/figures", f"{PREFIX}/data", f"{PREFIX}/.gitignore",
                         f"{PREFIX}/K8-C1/configs", f"{PREFIX}/K8-C2/configs"]
                ok, A = publish(paths, "K8-C complete: K8-C1 (0.3/0.7) and K8-C2 (0.2/0.8) x DQN/SAC/TD3/DDPG/PPO 5000 episodes each (50,000 episodes), reward identity/failure-zero/terminal-compensation/replay+PPO audit PASS, two-config five-algorithm results, weight ablation, convergence, fast-failure analysis, 2x3 six-panel + six standalone M100 figures, final report and manifest")
                if not ok or not A:
                    time.sleep(60); continue
                st["content_commit"] = A; STATE.write_text(json.dumps(st, indent=1)); log(f"content commit A={A}")
            A = st["content_commit"]
            if not st.get("verified_publish"):
                rc, out, err = run([PY, "-I", str(HERE / "k8c_final_report.py"),
                                    "--git-content-commit", A, "--remote-verified", "--remote-commit", A], timeout=1200)
                log(f"report verified-embed rc={rc} out={out[-300:]} err={err[-200:]}")
                paths = [f"{PREFIX}/reports/K8C_FINAL_REPORT.md", f"{PREFIX}/reports/K8C_COMPLETION_MANIFEST.json"]
                okB, B = publish(paths, "K8-C final report and completion manifest: pinned content-commit links, remote verification, all_tasks_complete=true")
                if not okB or not B:
                    time.sleep(60); continue
                st["manifest_commit"] = B; STATE.write_text(json.dumps(st, indent=1))
            B = st.get("manifest_commit")
            verB = verify_remote(B)
            log(f"remote verify B={B}: {verB}")
            if not verB.get("remote_verified"):
                time.sleep(60); continue
            man = load_json(REP / "K8C_COMPLETION_MANIFEST.json", {})
            if not (man.get("all_tasks_complete") and man.get("remote_verified")):
                log(f"manifest fields not ready: all_tasks_complete={man.get('all_tasks_complete')} remote_verified={man.get('remote_verified')}")
                time.sleep(60); continue
            VERIFY.write_text(json.dumps({"verified_at": nowstr(), "content_commit": A, "manifest_commit": B,
                                          "final_commit": B, "remote_verify_content": verify_remote(A),
                                          "remote_verify_final": verB}, indent=1) + "\n")
            MARKER.write_text(json.dumps({"experiment": "Stage 17D-P9-K8-C", "content_commit": A,
                                          "manifest_commit": B, "final_commit": B,
                                          "remote_verified": True, "all_tasks_complete": True,
                                          "at": nowstr()}, indent=1) + "\n")
            (LOGD / "STOPGPU").write_text("stop\n")
            log(f"FINAL_K8C_PUBLISHED final_commit={B} content_commit={A}")
            return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)

if __name__ == "__main__":
    raise SystemExit(main())
