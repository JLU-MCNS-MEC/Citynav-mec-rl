#!/usr/bin/env python3
"""K8-A five-algorithm training-only finalize daemon (single instance).
Waits for DQN/SAC/TD3/DDPG/PPO 5000-episode training, runs analysis + audit,
generates three M100 summary figures + report/manifest, pushes to GitHub with
remote verification, writes FINAL_K8A_PUBLISHED. No Dev-300/Val evaluation."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k8a"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
REP = K8A / "reports"; DATA = K8A / "data"; FIG = K8A / "figures"
STATE = LOGD / "train5_stage_state.json"
LOCK = LOGD / "train5_stage.lock"
LOG = LOGD / "train5_stage.log"
MARKER = LOGD / "FINAL_K8A_PUBLISHED"
VERIFY = LOGD / "k8a_remote_verify.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO"}
PUBLISH = HERE / "k8a_publish.py"
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8a_fractional_sr_weighted_latency"
FIG_STEMS = ["K8A_FIVE_M100_REWARD", "K8A_FIVE_M100_SR",
             "K8A_FIVE_M100_CUMULATIVE_LATENCY", "K8A_FIVE_M100_THREE_PANELS"]


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def run(cmd, timeout=1800):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    try:
        p = subprocess.run(cmd, cwd=str(K8A), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-3000:], (p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout {timeout}s"
    except Exception as e:
        return 125, "", f"{type(e).__name__}: {e}"


def train_live():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return True
    for ln in ps.splitlines():
        if "train_p9k8a.py" in ln and "python" in ln and any(f"--algorithm {a}" in ln for a in ALGOS):
            return True
    return False


def all_done():
    for a in ALGOS:
        out = RUNROOT / f"D_{a}"
        hp = out / "history.jsonl"
        if not (out / "DONE").exists() or not hp.exists():
            return False
        try:
            n = sum(1 for ln in hp.read_text().splitlines() if ln.strip())
        except Exception:
            return False
        if n != 5000:
            return False
    return True


def publish(paths, msg):
    cmd = [PY, "-I", str(PUBLISH), "--retries", "5", "--sleep", "15", "--message", msg]
    if paths:
        cmd += ["--paths"] + paths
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
    except Exception:
        remote_sha = None
    try:
        p = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=str(REPO),
                           capture_output=True, text=True, timeout=60)
        paths = set(p.stdout.splitlines()) if p.returncode == 0 else set()
    except Exception:
        paths = set()
    req = ["reports/K8A_FIVE_ALGORITHMS_TRAINING_REPORT.md", "reports/K8A_COMPLETION_MANIFEST.json",
           "reports/K8A_REWARD_CORRECTNESS_AUDIT.md", "reports/K8A_ETA_UPDATE_HISTORY.csv",
           "reports/K8A_TRAINING_STATISTICS.csv", "reports/K8A_TRAINING_PROGRESS_REPORT.md",
           "reports/K8A_FAST_FAILURE_ANALYSIS_REPORT.md", "reports/K8A_LATENCY_DECOMPOSITION.csv",
           "reports/K8A_K7D_COMPARISON_REPORT.md", "data/K8A_M100_FIVE_ALGOS_SOURCE_DATA.csv"]
    for stem in FIG_STEMS:
        req += [f"figures/{stem}.png", f"figures/{stem}.pdf"]
    missing = [f"{PREFIX}/{x}" for x in req if f"{PREFIX}/{x}" not in paths]
    res = {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha,
           "remote_matches_commit": bool(remote_sha == commit),
           "required_remote_paths_checked": len(req), "missing_required_paths": missing,
           "remote_verified": bool(remote_sha == commit and not missing)}
    return res


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("train5 daemon already running"); return 3
    Path(LOGD / "train5_stage.pid").write_text(str(os.getpid()) + "\n")
    st = load_json(STATE, {}) or {}
    log(f"train5 daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists():
            log("FINAL_K8A_PUBLISHED exists; daemon exiting")
            return 0
        try:
            if not all_done() or train_live():
                time.sleep(60); continue
            if not st.get("analysis_done"):
                log("all 5 training done; running analysis")
                rc, out, err = run([PY, "-I", str(HERE / "k8a_analysis.py"), "--require-complete"], timeout=1800)
                log(f"analysis rc={rc} out={out[-500:]} err={err[-300:]}")
                summ = load_json(DATA / "analysis_summary.json", {})
                if rc != 0 or not summ.get("audit_pass"):
                    log(f"analysis not PASS yet rc={rc} audit_pass={summ.get('audit_pass')}; retry later")
                    time.sleep(120); continue
                rc, out, err = run([PY, "-I", str(HERE / "k8a_m100_five_plots.py")], timeout=1200)
                log(f"m100 plots rc={rc} out={out[-500:]} err={err[-300:]}")
                if rc != 0:
                    time.sleep(120); continue
                st["analysis_done"] = {"at": nowstr()};
                STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("report_done"):
                rc, out, err = run([PY, "-I", str(HERE / "k8a_train5_report.py")], timeout=600)
                log(f"report draft rc={rc} out={out[-500:]} err={err[-300:]}")
                man = load_json(REP / "K8A_COMPLETION_MANIFEST.json", {})
                if rc != 0 or not man.get("all_tasks_complete"):
                    time.sleep(120); continue
                st["report_done"] = {"at": nowstr()}
                STATE.write_text(json.dumps(st, indent=1)); continue
            if not st.get("content_commit"):
                paths = [f"{PREFIX}/scripts", f"{PREFIX}/tests",
                         f"{PREFIX}/reports", f"{PREFIX}/configs"]
                for stem in FIG_STEMS:
                    for ext in ("png", "pdf"):
                        p = FIG / f"{stem}.{ext}"
                        if p.exists():
                            paths.append(f"{PREFIX}/figures/{stem}.{ext}")
                for fn in ("analysis_summary.json", "k8a_m100_source_data.csv",
                           "K8A_M100_FIVE_ALGOS_SOURCE_DATA.csv"):
                    p = DATA / fn
                    if p.exists():
                        paths.append(f"{PREFIX}/data/{fn}")
                ok, A = publish(paths, "K8-A five-algorithm training complete: DQN/SAC/TD3/DDPG/PPO 5000 episodes, reward/eta replay audit, three M100 summary figures (reward/SR/cumulative latency) and training reports")
                if not ok or not A:
                    time.sleep(60); continue
                st["content_commit"] = A
                STATE.write_text(json.dumps(st, indent=1))
                log(f"content commit A={A}")
            A = st["content_commit"]
            if not st.get("verified_publish"):
                rc, out, err = run([PY, "-I", str(HERE / "k8a_train5_report.py"),
                                    "--git-content-commit", A], timeout=600)
                log(f"report pinned rc={rc} out={out[-300:]}")
                paths = [f"{PREFIX}/reports/K8A_FIVE_ALGORITHMS_TRAINING_REPORT.md",
                         f"{PREFIX}/reports/K8A_COMPLETION_MANIFEST.json"]
                okB, B = publish(paths, "K8-A training-only final report and completion manifest with pinned content commit")
                if not okB or not B:
                    time.sleep(60); continue
                st["manifest_commit"] = B
                STATE.write_text(json.dumps(st, indent=1))
            B = st.get("manifest_commit", "")
            verB = verify_remote(B) if B else {"remote_verified": False}
            log(f"remote verify B={B}: {verB}")
            if not verB.get("remote_verified"):
                time.sleep(60); continue
            if not st.get("final_publish"):
                rc, out, err = run([PY, "-I", str(HERE / "k8a_train5_report.py"),
                                    "--git-content-commit", A, "--remote-verified",
                                    "--remote-commit", A], timeout=600)
                log(f"report verified rc={rc} out={out[-300:]}")
                paths = [f"{PREFIX}/reports/K8A_FIVE_ALGORITHMS_TRAINING_REPORT.md",
                         f"{PREFIX}/reports/K8A_COMPLETION_MANIFEST.json"]
                okC, C = publish(paths, "K8-A training-only completion: remote_verified=true and all_tasks_complete=true manifest")
                if not okC or not C:
                    time.sleep(60); continue
                st["final_publish"] = C
                STATE.write_text(json.dumps(st, indent=1))
            C = st.get("final_publish")
            verC = verify_remote(C)
            log(f"remote verify C={C}: {verC}")
            if not verC.get("remote_verified"):
                time.sleep(60); continue
            man = load_json(REP / "K8A_COMPLETION_MANIFEST.json", {})
            if not (man.get("all_tasks_complete") and man.get("remote_verified")):
                log(f"manifest fields not ready: all_tasks_complete={man.get('all_tasks_complete')} remote_verified={man.get('remote_verified')}")
                time.sleep(60); continue
            VERIFY.write_text(json.dumps({"verified_at": nowstr(), "content_commit": A,
                                          "manifest_commit": B, "final_commit": C,
                                          "remote_verify_content": verify_remote(A),
                                          "remote_verify_manifest": verB,
                                          "remote_verify_final": verC}, indent=1) + "\n")
            MARKER.write_text(json.dumps({"experiment": "Stage 17D-P9-K8-A",
                                          "scope": "five_algorithm_training_only_plus_three_M100_figures",
                                          "content_commit": A, "manifest_commit": B,
                                          "final_commit": C, "remote_verified": True,
                                          "all_tasks_complete": True,
                                          "eval_skipped": True, "at": nowstr()}, indent=1) + "\n")
            log(f"FINAL_K8A_PUBLISHED final_commit={C} content_commit={A} manifest_commit={B}")
            return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
