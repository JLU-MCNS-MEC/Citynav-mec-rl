#!/usr/bin/env python3
"""K10 finalization daemon: waits all six runs DONE/5000, then analysis -> plots ->
draft final report -> publish content commit A -> final report/manifest pinned to A ->
publish report/manifest commit B -> verify remote B and required paths -> FINAL marker.
Single instance flock; retries transient failures; never force pushes; only K10 publish helper."""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; REPO = K10.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k10"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
REP = K10 / "reports"; DATA = K10 / "data"; PLOTS = K10 / "plots"; MAN = K10 / "manifests"
LOG = LOGD / "stage_daemon.log"; STATE = LOGD / "stage_state.json"; FINAL = LOGD / "FINAL_K10_PUBLISHED"
CONFIGS = ["K10-A", "K10-B"]; ALGOS = ["dqn", "ddpg", "sac"]; ALG_UP = {"dqn": "DQN", "ddpg": "DDPG", "sac": "SAC"}; UPS = ["DQN", "DDPG", "SAC"]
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
def run(cmd, timeout=1800, cwd=None):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run(cmd, cwd=str(cwd or K10), capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, p.stdout[-4000:], p.stderr[-4000:]
def git(args, timeout=120):
    return subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
def save_state(st):
    st["updated"] = nowstr()
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)
def all_train_done():
    cnt = {}
    for cfg in CONFIGS:
        for a in ALGOS:
            out = RUNROOT / cfg / f"D_{a}"; hp = out / "history.jsonl"
            n = sum(1 for ln in hp.read_text().splitlines() if ln.strip()) if hp.exists() else 0
            cnt[f"{cfg}-{ALG_UP[a]}"] = n
    done = all((RUNROOT / cfg / f"D_{a}/DONE").exists() for cfg in CONFIGS for a in ALGOS)
    full = all(v == 5000 for v in cnt.values())
    return bool(done and full), cnt
def live_train():
    try:
        o = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
        return [ln for ln in o.splitlines() if "train_p9k10.py" in ln and "grep" not in ln]
    except Exception: return []
def main():
    lockf = open(LOGD / "stage_daemon.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k10_stage_daemon running"); return 3
    if FINAL.exists():
        print("FINAL_K10_PUBLISHED already exists"); return 0
    st = {"started": nowstr(), "stage": "waiting_all_done", "attempts": {}}
    save_state(st)
    log(f"K10_STAGE_DAEMON_START pid={os.getpid()}")
    while True:
        if FINAL.exists(): log("FINAL exists; stage daemon exiting"); return 0
        ok, cnt = all_train_done(); live = live_train()
        save_state({**st, "train_episodes": cnt, "live_train_count": len(live)})
        if ok and not live: break
        time.sleep(30)
    log(f"ALL_SIX_DONE {cnt}")
    steps = [
        ("analysis", [PY, "-I", str(HERE / "k10_analysis.py"), "--require-complete"], 3600),
        ("plots", [PY, "-I", str(HERE / "k10_plots.py"), "--require-all"], 1200),
        ("final_report_draft", [PY, "-I", str(HERE / "k10_final_report.py"), "--stage", "draft", "--content-commit", "PENDING", "--remote-commit", "PENDING"], 1800),
    ]
    for name, cmd, to in steps:
        for attempt in range(1, 9):
            log(f"STEP {name} attempt={attempt}")
            try: rc, out, err = run(cmd, timeout=to)
            except subprocess.TimeoutExpired: rc, out, err = 124, "", f"timeout {to}s"
            log(f"STEP {name} rc={rc} out_tail={out[-800:]} err_tail={err[-500:]}")
            st["attempts"][name] = attempt; save_state(st)
            if rc == 0: break
            time.sleep(60)
        else:
            log(f"FATAL step {name} failed after retries"); (LOGD / "STAGE_FAILED").write_text(name + "\n"); return 5
    # publish content commit A
    A = None
    for attempt in range(1, 12):
        log(f"PUBLISH content A attempt={attempt}")
        try: rc, out, err = run([PY, "-I", str(HERE / "k10_publish.py"), "--message", "K10 complete content: 6x5000 episodes, audit PASS, 8 required figures + source CSVs, 30k episode metrics, M100/K9-K10 unified sources, full reports, per-run artifacts (pinned final report generated next)", "--retries", "5", "--sleep", "20"], timeout=1500)
        except subprocess.TimeoutExpired: rc, out, err = 124, "", "timeout"
        log(f"PUBLISH A rc={rc} out_tail={out[-800:]} err_tail={err[-400:]}")
        st["attempts"]["publish_A"] = attempt; save_state(st)
        if rc == 0:
            head = git(["rev-parse", "HEAD"]).stdout.strip()
            ls = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"]).stdout.strip()
            remote_sha = ls.split()[0] if ls else ""
            if head and remote_sha == head: A = head; break
            log(f"publish A remote mismatch head={head} remote={remote_sha}")
        time.sleep(60)
    if not A:
        log("FATAL content commit A failed"); (LOGD / "STAGE_FAILED").write_text("publish_A\n"); return 6
    log(f"CONTENT_COMMIT_A={A}"); st["content_commit"] = A; st["stage"] = "content_a_pushed"; save_state(st)
    # final report/manifest pinned to A
    ok_final = False
    for attempt in range(1, 9):
        log(f"STEP final_report_final attempt={attempt}")
        try: rc, out, err = run([PY, "-I", str(HERE / "k10_final_report.py"), "--stage", "final", "--content-commit", A, "--remote-commit", A, "--remote-verified"], timeout=1800)
        except subprocess.TimeoutExpired: rc, out, err = 124, "", "timeout"
        log(f"STEP final_report_final rc={rc} out_tail={out[-800:]} err_tail={err[-500:]}")
        st["attempts"]["final_report_final"] = attempt; save_state(st)
        if rc == 0: ok_final = True; break
        time.sleep(60)
    if not ok_final:
        log("FATAL final_report_final failed"); (LOGD / "STAGE_FAILED").write_text("final_report_final\n"); return 7
    # publish report commit B
    B = None
    for attempt in range(1, 12):
        log(f"PUBLISH report B attempt={attempt}")
        try: rc, out, err = run([PY, "-I", str(HERE / "k10_publish.py"), "--message", f"K10 final report and manifests pinned to content commit {A[:10]}; remote verification", "--retries", "5", "--sleep", "20"], timeout=1500)
        except subprocess.TimeoutExpired: rc, out, err = 124, "", "timeout"
        log(f"PUBLISH B rc={rc} out_tail={out[-800:]} err_tail={err[-400:]}")
        st["attempts"]["publish_B"] = attempt; save_state(st)
        if rc == 0:
            head = git(["rev-parse", "HEAD"]).stdout.strip()
            ls = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"]).stdout.strip()
            remote_sha = ls.split()[0] if ls else ""
            if head and remote_sha == head: B = head; break
            log(f"publish B remote mismatch head={head} remote={remote_sha}")
        time.sleep(60)
    if not B:
        log("FATAL report commit B failed"); (LOGD / "STAGE_FAILED").write_text("publish_B\n"); return 8
    log(f"REPORT_COMMIT_B={B}"); st["report_commit"] = B; st["stage"] = "report_b_pushed"; save_state(st)
    # remote verification of B tree + paths
    try:
        git(["fetch", "origin", B], timeout=300)
    except Exception: pass
    ls = git(["ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"]).stdout.strip()
    remote_head = ls.split()[0] if ls else ""
    tree = git(["ls-tree", "-r", "--name-only", B]).stdout.splitlines()
    missing = [f"{PREFIX}/{rel}" for rel in REQ_FILES if f"{PREFIX}/{rel}" not in tree]
    # additional checks: scripts, per-run artifacts, raw gz histories, source CSVs, FULL figure if present
    extras = [f"{PREFIX}/scripts/{x}" for x in ["k10_common.py", "train_p9k10.py", "k10_queue.py", "k10_monitor.py", "k10_watchdog.py", "k10_analysis.py", "k10_plots.py", "k10_final_report.py", "k10_stage_daemon.py"]]
    extras += [f"{PREFIX}/{cfg}/{a}/history.jsonl.gz" for cfg in CONFIGS for a in ALGOS]
    extras += [f"{PREFIX}/{cfg}/{a}/training_summary.json" for cfg in CONFIGS for a in ALGOS]
    missing_extra = [x for x in extras if x not in tree]
    # verify key remote paths accessible through GitHub (HEAD on blob URL) for final report, plots, manifest, CSV
    http_checks = {}
    for rel in ["reports/K10_FINAL_REPORT.md", "plots/K10_AB_M100_2x3.png", "data/K10_EPISODE_METRICS.csv", "manifests/K10_COMPLETION_MANIFEST.json", "manifests/K10_CHECKPOINT_MANIFEST.json"]:
        url = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/{rel}"
        try:
            r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-L", "--max-time", "30", url], capture_output=True, text=True, timeout=40)
            http_checks[rel] = {"url": url, "http_status": r.stdout.strip()}
        except Exception as e:
            http_checks[rel] = {"url": url, "error": str(e)}
    ver = {"schema": "k10_remote_verify_v1", "time": nowstr(), "branch": "exp/citynav-mec-fixed50m-topdown",
           "content_commit_A": A, "report_commit_B": B, "remote_branch_sha": remote_head, "remote_matches_B": remote_head == B,
           "required_files_checked": len(REQ_FILES), "required_files_missing": missing,
           "extra_files_checked": len(extras), "extra_files_missing": missing_extra,
           "http_checks": http_checks, "remote_verified": (remote_head == B and not missing and not missing_extra and all(v.get("http_status") == "200" for v in http_checks.values())),
           "links": {"final_report": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/reports/K10_FINAL_REPORT.md",
                     "plots_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/plots",
                     "data_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/data",
                     "manifests_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{B}/{PREFIX}/manifests",
                     "completion_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/manifests/K10_COMPLETION_MANIFEST.json",
                     "checkpoint_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{B}/{PREFIX}/manifests/K10_CHECKPOINT_MANIFEST.json"},
           "required_files": REQ_FILES}
    (LOGD / "k10_remote_verify.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False) + "\n")
    st["remote_verified"] = ver["remote_verified"]; st["verify_time"] = ver["time"]; st["stage"] = "remote_verify_done"; save_state(st)
    log(f"REMOTE_VERIFY verified={ver['remote_verified']} missing={len(missing)} missing_extra={len(missing_extra)} http={ {k: v.get('http_status') for k, v in http_checks.items()} }")
    if not ver["remote_verified"]:
        (LOGD / "STAGE_FAILED").write_text("remote_verify\n"); return 9
    (LOGD / "STOPGPU").write_text("k10 done\n")
    FINAL.write_text(f"verified_at={nowstr()}\ncontent_commit_A={A}\nreport_commit_B={B}\n")
    st["stage"] = "FINAL_K10_PUBLISHED"; st["final_time"] = nowstr(); save_state(st)
    log(f"FINAL_K10_PUBLISHED A={A} B={B}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
