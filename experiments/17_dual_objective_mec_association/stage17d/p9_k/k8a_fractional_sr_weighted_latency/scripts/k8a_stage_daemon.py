#!/usr/bin/env python3
"""K8-A deterministic staged publish daemon (single instance).
Stages: training complete -> Dev-300 selection -> formal Val results -> final report/manifest/git verify.
Never runs K8-B/C. Uses k8a_publish.py (never force push, shared lock)."""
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
P9K = HERE.parents[1]
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD = Path("/data/citynav_mec/logs/p9_k8a")
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
REP = K8A / "reports"
DATA = K8A / "data"
FIG = K8A / "figures"
STATE = LOGD / "stage_state.json"
LOCK = LOGD / "stage_daemon.lock"
LOG = LOGD / "stage_daemon.log"
MARKER = LOGD / "FINAL_K8A_PUBLISHED"
VERIFY = LOGD / "k8a_remote_verify.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
ALGOS = ["dqn", "sac", "td3"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3"}
SPLITS = {"val_seen": 2498, "val_unseen": 2826}
PUBLISH = HERE / "k8a_publish.py"
LOGD.mkdir(parents=True, exist_ok=True)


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


def save_state(st):
    st["updated_at"] = nowstr()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(STATE)


def run_cmd(cmd, timeout=900, env_extra=None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["S17C_THREADS"] = "4"
    if env_extra:
        env.update(env_extra)
    try:
        p = subprocess.run(cmd, cwd=str(K8A), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "")[-4000:], (p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout {timeout}s"
    except Exception as e:
        return 125, "", f"{type(e).__name__}: {e}"


def publish(msg):
    rc, out, err = run_cmd([PY, "-I", str(PUBLISH), "--retries", "5", "--sleep", "15", "--message", msg], timeout=1500)
    head = run_cmd(["git", "rev-parse", "HEAD"], timeout=30)[1].strip()
    ok = rc == 0 and "PUSH OK" in out
    log(f"publish rc={rc} ok={ok} head={head} out={out[-500:] if out else ''} err={err[-300:] if err else ''}")
    return ok, head, out + "\n" + err


def all_training_complete():
    for a in ALGOS:
        hp = RUNROOT / f"D_{a}/history.jsonl"
        if not (RUNROOT / f"D_{a}/DONE").exists() or not hp.exists():
            return False
        try:
            n = sum(1 for ln in hp.read_text().splitlines() if ln.strip())
        except Exception:
            return False
        if n != 5000:
            return False
    return True


def selection_ready():
    man = load_json(REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json", {})
    if not man or not man.get("all_selected"):
        return False, "not_all_selected"
    for a in ALGOS:
        if a not in (man.get("selected") or {}):
            return False, f"missing_selected_{a}"
    for fn in ("K8A_DEV300_CHECKPOINT_SELECTION.md", "K8A_DEV300_CHECKPOINT_METRICS.csv", "K8A_SELECTED_CHECKPOINT_MANIFEST.json"):
        if not (REP / fn).exists():
            return False, f"missing_{fn}"
    return True, "ready"


def formal_eval_ready():
    man = load_json(REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json", {})
    sel = man.get("selected") or {}
    if len(sel) < 3:
        return False, "selection_incomplete"
    for sp, n_expect in SPLITS.items():
        for a in ALGOS:
            s = sel.get(a) or {}
            method = s.get("method")
            if not method:
                return False, f"no_method_{sp}_{a}"
            d = EVALROOT / sp / method
            comp = load_json(d / "complete.json", {})
            if not (d / "journal.jsonl").exists() or not comp:
                return False, f"incomplete_{sp}_{a}"
            if not (comp.get("complete") and comp.get("n_rows") == n_expect and comp.get("expected") == n_expect
                    and comp.get("params_unchanged")):
                return False, f"validation_fail_{sp}_{a}"
    return True, "ready"


def git_tree_paths(commit):
    try:
        p = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit], cwd=str(REPO),
                           capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return []
        return [x.strip() for x in p.stdout.splitlines() if x.strip()]
    except Exception:
        return []


def verify_remote(commit):
    try:
        p = subprocess.run(["git", "ls-remote", "origin", "refs/heads/exp/citynav-mec-fixed50m-topdown"],
                           cwd=str(REPO), capture_output=True, text=True, timeout=90)
        remote_sha = p.stdout.split()[0] if (p.returncode == 0 and p.stdout.strip()) else None
    except Exception:
        remote_sha = None
    paths = set(git_tree_paths(commit))
    prefix = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k8a_fractional_sr_weighted_latency"
    req = ["reports/K8A_EXPERIMENT_PLAN.md", "reports/K8A_REWARD_SPEC.md",
           "reports/K8A_REPLAY_BUFFER_REWARD_AUDIT.md", "reports/K8A_EFFECTIVE_CONFIG_MATRIX.md",
           "reports/K8A_UNIT_TEST_REPORT.md", "reports/K8A_ETA_UPDATE_HISTORY.csv",
           "reports/K8A_TRAINING_PROGRESS_REPORT.md", "reports/K8A_TRAINING_STATISTICS.csv",
           "reports/K8A_REWARD_CORRECTNESS_AUDIT.md", "reports/K8A_FAST_FAILURE_ANALYSIS_REPORT.md",
           "reports/K8A_LATENCY_DECOMPOSITION.csv", "reports/K8A_K7D_COMPARISON_REPORT.md",
           "reports/K8A_DEV300_CHECKPOINT_SELECTION.md", "reports/K8A_SELECTED_CHECKPOINT_MANIFEST.json",
           "reports/K8A_VAL_SEEN_RESULTS.md", "reports/K8A_VAL_UNSEEN_RESULTS.md",
           "reports/K8A_PAIRED_TASK_COMPARISON.csv", "reports/K8A_FIXED_STRATEGIES_COMPARISON.md",
           "reports/K8A_GPU_RESOURCE_REPORT.md", "reports/K8A_FINAL_REPORT.md",
           "reports/K8A_COMPLETION_MANIFEST.json"]
    missing = [f"{prefix}/{r}" for r in req if f"{prefix}/{r}" not in paths]
    res = {"verified_at": nowstr(), "commit": commit, "remote_sha": remote_sha,
           "remote_matches_commit": bool(remote_sha == commit),
           "required_remote_paths_checked": len(req),
           "missing_required_paths": missing,
           "remote_verified": bool(remote_sha == commit and not missing)}
    return res


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("k8a_stage_daemon already running")
        return 3
    Path(LOGD / "stage_daemon.pid").write_text(str(os.getpid()) + "\n")
    st = load_json(STATE, {}) or {}
    st.setdefault("stages", {})
    st.setdefault("attempts", {})
    st["pid"] = os.getpid()
    save_state(st)
    log(f"stage daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists():
            log("FINAL_K8A_PUBLISHED exists; stage daemon exiting")
            return 0
        try:
            stages = st["stages"]; att = st["attempts"]
            # ---------- phase 1 training complete ----------
            if not stages.get("phase1_training_pushed"):
                if all_training_complete():
                    log("phase1: all training done; running analysis/plots")
                    rc, out, err = run_cmd([PY, "-I", str(HERE / "k8a_analysis.py"), "--require-complete"], timeout=900)
                    log(f"analysis rc={rc} out={out[-600:]} err={err[-300:]}")
                    if rc == 0:
                        rc2, out2, err2 = run_cmd([PY, "-I", str(HERE / "k8a_plots.py")], timeout=600)
                        log(f"plots rc={rc2} out={out2[-500:]} err={err2[-300:]}")
                        summ = load_json(DATA / "analysis_summary.json", {})
                        if rc2 == 0 and summ.get("audit_pass"):
                            ok, head, pout = publish("K8-A training complete: DQN/SAC/TD3 5000 episodes from random init, reward/replay/eta audit, statistics, decomposition and Figures 1-5")
                            if ok:
                                stages["phase1_training_pushed"] = {"at": nowstr(), "commit": head}
                                save_state(st); continue
                            att["phase1_training_pushed"] = att.get("phase1_training_pushed", 0) + 1
                        else:
                            log(f"phase1 audit_pass={summ.get('audit_pass')} rc2={rc2}; waiting")
                            att["phase1_training_pushed"] = att.get("phase1_training_pushed", 0) + 1
                    else:
                        att["phase1_training_pushed"] = att.get("phase1_training_pushed", 0) + 1
                else:
                    if att.get("phase1_wait_logged") != nowstr()[:16]:
                        pass
            # ---------- phase 2 dev300 selection ----------
            elif not stages.get("phase2_dev300_pushed"):
                ready, why = selection_ready()
                if ready:
                    ok, head, pout = publish("K8-A Dev-300 checkpoint selection: DQN/SAC/TD3 selected by minimum SR-weighted average cumulative latency D_avg/SR (no SR>=50% post-filter; separate best SR>=50% reported)")
                    if ok:
                        stages["phase2_dev300_pushed"] = {"at": nowstr(), "commit": head}
                        save_state(st); continue
                    att["phase2_dev300_pushed"] = att.get("phase2_dev300_pushed", 0) + 1
                elif int(time.time()) % 300 < 25 and att.get("_last_wait2") != nowstr()[:16]:
                    att["_last_wait2"] = nowstr()[:16]
                    log(f"phase2 waiting: {why}")
            # ---------- phase 3 formal val results ----------
            elif not stages.get("phase3_val_pushed"):
                ready, why = formal_eval_ready()
                if ready:
                    log("phase3: formal eval complete; running val reports")
                    rc, out, err = run_cmd([PY, "-I", str(HERE / "k8a_val_reports.py")], timeout=1500)
                    log(f"val_reports rc={rc} out={out[-700:]} err={err[-400:]}")
                    if rc == 0:
                        meta = load_json(DATA / "val_reports_summary.json", {})
                        maxerr = max([float(meta.get("splits", {}).get(sp, {}).get("paired_identity_max_abs_diff_ms", 1)) for sp in SPLITS] or [1])
                        needed = ["K8A_VAL_SEEN_RESULTS.md", "K8A_VAL_UNSEEN_RESULTS.md", "K8A_PAIRED_TASK_COMPARISON.csv",
                                  "K8A_FIXED_STRATEGIES_COMPARISON.md"]
                        okfiles = all((REP / f).exists() for f in needed)
                        okplots = all((FIG / f"{sp.upper()}_4METRICS_11METHODS.{ext}").exists() for sp in SPLITS for ext in ("png", "pdf"))
                        if maxerr <= 1e-6 and okfiles and okplots:
                            ok, head, pout = publish("K8-A formal Val-Seen (2498) & Val-Unseen (2826) results: 11-method four-metric comparison, paired same-task decomposition, fixed strategy reuse and 2x2 plots")
                            if ok:
                                stages["phase3_val_pushed"] = {"at": nowstr(), "commit": head, "paired_identity_max_abs_diff_ms": maxerr}
                                save_state(st); continue
                            att["phase3_val_pushed"] = att.get("phase3_val_pushed", 0) + 1
                        else:
                            log(f"phase3 validation failed maxerr={maxerr} okfiles={okfiles} okplots={okplots}")
                            att["phase3_val_pushed"] = att.get("phase3_val_pushed", 0) + 1
                    else:
                        att["phase3_val_pushed"] = att.get("phase3_val_pushed", 0) + 1
                elif int(time.time()) % 300 < 25 and att.get("_last_wait3") != nowstr()[:16]:
                    att["_last_wait3"] = nowstr()[:16]
                    log(f"phase3 waiting: {why}")
            # ---------- phase 4 final report + manifest + git verify ----------
            elif not stages.get("phase4_final_verified"):
                # 4a draft final artifacts
                rc, out, err = run_cmd([PY, "-I", str(HERE / "k8a_final_report.py")], timeout=900)
                log(f"final draft rc={rc} out={out[-500:]} err={err[-300:]}")
                if rc != 0:
                    att["phase4_final_verified"] = att.get("phase4_final_verified", 0) + 1
                    time.sleep(30); continue
                man = load_json(REP / "K8A_COMPLETION_MANIFEST.json", {})
                if not man.get("overall_completion"):
                    log(f"final draft overall_completion false: {man.get('checks')}")
                    att["phase4_final_verified"] = att.get("phase4_final_verified", 0) + 1
                    time.sleep(30); continue
                # 4b publish content commit A (persist intermediate state)
                A = att.get("phase4_content_commit")
                if not A:
                    ok, A, pout = publish("K8-A final report, GPU resource report and completion manifest (content commit)")
                    if not ok or not A:
                        time.sleep(30); continue
                    att["phase4_content_commit"] = A
                    save_state(st)
                # 4c regenerate with pinned commit A and publish manifest commit B
                B = att.get("phase4_manifest_commit")
                if not B:
                    rc, out, err = run_cmd([PY, "-I", str(HERE / "k8a_final_report.py"),
                                            "--git-content-commit", A], timeout=900)
                    log(f"final pinned rc={rc} out={out[-400:]}")
                    okB, B2, poutB = publish("K8-A final report: pinned GitHub commit links and updated completion manifest")
                    if not okB or not B2:
                        time.sleep(30); continue
                    B = B2
                    att["phase4_manifest_commit"] = B
                    save_state(st)
                # verify remote B now
                verB = verify_remote(B)
                log(f"remote verify B={B}: {verB}")
                # 4d regenerate with verification info and publish final manifest update C
                rc, out, err = run_cmd([PY, "-I", str(HERE / "k8a_final_report.py"),
                                        "--git-content-commit", A, "--git-manifest-commit", B,
                                        "--remote-verified", "--remote-commit", B], timeout=900)
                log(f"final verified-embed rc={rc} out={out[-400:]}")
                okC, C, poutC = publish("K8-A final report and completion manifest: remote verification record and final delivery")
                if not okC or not C:
                    time.sleep(30); continue
                verC = verify_remote(C)
                log(f"remote verify C={C}: {verC}")
                if not verC.get("remote_verified"):
                    time.sleep(30); continue
                ver = {"verified_at": nowstr(), "content_commit": A, "manifest_commit": B,
                       "final_commit": C, "remote_verify_final": verC, "remote_verify_manifest": verB}
                VERIFY.write_text(json.dumps(ver, indent=1, ensure_ascii=False) + "\n")
                MARKER.write_text(json.dumps({
                    "experiment": "Stage 17D-P9-K8-A", "final_commit": C,
                    "content_commit": A, "manifest_commit": B,
                    "remote_verified": True, "verified_at": nowstr(),
                }, indent=1) + "\n")
                stages["phase4_final_verified"] = {"at": nowstr(), "content_commit": A,
                                                   "manifest_commit": B, "final_commit": C,
                                                   "remote_verified": True}
                save_state(st)
                log(f"FINAL_K8A_PUBLISHED final_commit={C} content={A} manifest={B}")
                return 0
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(45)


if __name__ == "__main__":
    raise SystemExit(main())
