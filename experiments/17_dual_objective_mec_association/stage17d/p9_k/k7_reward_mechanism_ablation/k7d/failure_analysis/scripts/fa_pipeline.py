#!/usr/bin/env python3
"""Persistent staged pipeline for K7-D-Failure-Analysis.

Runs offline analysis stages, figures and final report, and publishes each
stage to GitHub (never force push, only failure_analysis paths).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fa_common as C  # noqa: E402

PREFIX = ("experiments/17_dual_objective_mec_association/stage17d/p9_k/"
          "k7_reward_mechanism_ablation/k7d/failure_analysis")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = C.LOGD
LOGD.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "pipeline_state.json"
PIDFILE = LOGD / "pipeline.pid"
FINAL_MARK = LOGD / "FINAL_FA_PUBLISHED"
REMOTE_MARK = LOGD / "FINAL_FA_REMOTE_VERIFIED.json"
PUBLISH = HERE / "fa_publish.py"
ANALYSIS = HERE / "fa_analysis.py"
PLOTS = HERE / "fa_plots.py"
REPORT = HERE / "fa_report.py"

REQ_FILES = [
    "K7D_FAILURE_ANALYSIS_FINAL_REPORT.md",
    "K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv",
    "K7D_LATENCY_DECOMPOSITION.csv",
    "K7D_VAL_SEEN_SUCCESS_FAILURE.csv",
    "K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv",
    "K7D_PAIRED_TASK_COMPARISON.csv",
    "K7D_FAILURE_TYPE_ANALYSIS.csv",
    "K7D_DATA_INTEGRITY_AUDIT.md",
    "K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json",
    "README.md",
    "scripts/fa_common.py", "scripts/fa_analysis.py", "scripts/fa_plots.py",
    "scripts/fa_report.py", "scripts/fa_publish.py", "scripts/fa_pipeline.py",
    "plots/K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100.png",
    "plots/K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100.pdf",
    "plots/K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION.png",
    "plots/K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION.pdf",
    "plots/K7D_FAILURE_FIG3_VAL_SEEN_SUCCESS_FAILURE.png",
    "plots/K7D_FAILURE_FIG3_VAL_SEEN_SUCCESS_FAILURE.pdf",
    "plots/K7D_FAILURE_FIG4_VAL_UNSEEN_SUCCESS_FAILURE.png",
    "plots/K7D_FAILURE_FIG4_VAL_UNSEEN_SUCCESS_FAILURE.pdf",
    "plots/K7D_FAILURE_FIG5_PAIRED_SUCCESS_LATENCY.png",
    "plots/K7D_FAILURE_FIG5_PAIRED_SUCCESS_LATENCY.pdf",
    "plots/K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION.png",
    "plots/K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION.pdf",
]


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    with open(LOGD / "pipeline.log", "a") as f:
        f.write(line + "\n")


def load_state():
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {"stages": {}, "created": nowstr()}


def save_state(st):
    st["updated"] = nowstr()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(STATE)


def run(cmd, timeout=1800):
    log("RUN " + " ".join(str(x) for x in cmd))
    r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=timeout)
    tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-1500:]
    log(f"RC {r.returncode} tail={tail[-500:]}")
    return r.returncode, tail


def publish(st, key, msg, paths, retries=5, sleep=20):
    cmd = [PY, "-I", str(PUBLISH), "--message", msg, "--retries", str(retries),
           "--sleep", str(sleep), "--paths"] + paths
    rc, out = run(cmd, timeout=2400)
    if rc == 0:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(C.REPO),
                              capture_output=True, text=True).stdout.strip()
        st["stages"][key] = {"done": True, "at": nowstr(), "head": head, "msg": msg}
        save_state(st)
        log(f"PUBLISH_OK {key} head={head}")
        return True
    log(f"PUBLISH_FAILED {key} rc={rc} out={out[-500:]}")
    return False


def verify_remote_and_files():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(C.REPO),
                          capture_output=True, text=True).stdout.strip()
    try:
        ls = subprocess.run(["git", "ls-remote", "origin",
                             "refs/heads/exp/citynav-mec-fixed50m-topdown"],
                            cwd=str(C.REPO), capture_output=True, text=True, timeout=90)
        remote = ls.stdout.split()[0] if ls.returncode == 0 and ls.stdout.strip() else None
    except Exception:
        remote = None
    ok_remote = (remote == head and remote is not None)
    tree = subprocess.run(["git", "ls-tree", "-r", "--name-only", head, "--", PREFIX],
                          cwd=str(C.REPO), capture_output=True, text=True, timeout=60)
    names = set(tree.stdout.splitlines())
    files = {k: ((PREFIX + "/" + k) in names) for k in REQ_FILES}
    return head, remote, ok_remote, files


def main():
    PIDFILE.write_text(str(os.getpid()) + "\n")
    st = load_state()
    st.setdefault("stages", {})
    st["pid"] = os.getpid()
    st["started"] = st.get("started") or nowstr()
    st["total_stages"] = 4
    save_state(st)
    log("PIPELINE_START")
    # Stage 0: integrity + scripts
    if not st["stages"].get("phase0_integrity", {}).get("done"):
        rc, _ = run([PY, "-I", str(ANALYSIS), "--stage", "integrity"])
        if rc != 0:
            log("PHASE0_ANALYSIS_FAILED"); return 1
        ok = publish(st, "phase0_integrity",
                     "K7-D-Failure-Analysis Phase0: data integrity audit and analysis/plot/report scripts",
                     [f"{PREFIX}/README.md", f"{PREFIX}/scripts",
                      f"{PREFIX}/K7D_DATA_INTEGRITY_AUDIT.md", f"{PREFIX}/data/integrity_audit.json"])
        if not ok:
            log("PHASE0_PUBLISH_FAILED"); return 2
    # Stage 1: training stats + decomposition + failure types + figs 1/2/6
    if not st["stages"].get("phase1_training_decomposition", {}).get("done"):
        for cmd in ([PY, "-I", str(ANALYSIS), "--stage", "train"],
                    [PY, "-I", str(PLOTS), "--stage", "fig1"],
                    [PY, "-I", str(PLOTS), "--stage", "fig2"],
                    [PY, "-I", str(PLOTS), "--stage", "fig6"]):
            rc, _ = run(cmd)
            if rc != 0:
                log(f"PHASE1_CMD_FAILED {cmd}"); return 1
        paths = [f"{PREFIX}/scripts", f"{PREFIX}/K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv",
                 f"{PREFIX}/K7D_LATENCY_DECOMPOSITION.csv", f"{PREFIX}/K7D_FAILURE_TYPE_ANALYSIS.csv",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100.png",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG1_TRAIN_SUCCESS_FAILURE_M100.pdf",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION.png",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG2_LATENCY_DECOMPOSITION.pdf",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION.png",
                 f"{PREFIX}/plots/K7D_FAILURE_FIG6_FAILURE_TYPE_TERMINATION.pdf",
                 f"{PREFIX}/data/fig1_m100_source_data.csv",
                 f"{PREFIX}/data/K7D_TRAIN_M100_SAMPLE_COUNTS.csv",
                 f"{PREFIX}/data/fig2_source_data.csv",
                 f"{PREFIX}/data/fig6_failure_task_rows.csv",
                 f"{PREFIX}/data/fig6_failure_type_aggregated.csv"]
        if not publish(st, "phase1_training_decomposition",
                       "K7-D-Failure-Analysis Phase1: training success/failure stats, latency decomposition, failure-type analysis and figs 1/2/6",
                       paths):
            log("PHASE1_PUBLISH_FAILED"); return 2
    # Stage 2: validation tables + paired analysis + figs 3/4/5
    if not st["stages"].get("phase2_val_paired", {}).get("done"):
        for cmd in ([PY, "-I", str(ANALYSIS), "--stage", "val"],
                    [PY, "-I", str(PLOTS), "--stage", "fig3"],
                    [PY, "-I", str(PLOTS), "--stage", "fig4"],
                    [PY, "-I", str(PLOTS), "--stage", "fig5"]):
            rc, _ = run(cmd)
            if rc != 0:
                log(f"PHASE2_CMD_FAILED {cmd}"); return 1
        paths = [f"{PREFIX}/scripts", f"{PREFIX}/K7D_VAL_SEEN_SUCCESS_FAILURE.csv",
                 f"{PREFIX}/K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv",
                 f"{PREFIX}/K7D_PAIRED_TASK_COMPARISON.csv", f"{PREFIX}/plots",
                 f"{PREFIX}/data/fig3_val_seen_source_data.csv",
                 f"{PREFIX}/data/fig4_val_unseen_source_data.csv",
                 f"{PREFIX}/data/fig5_source_data.csv"]
        if not publish(st, "phase2_val_paired",
                       "K7-D-Failure-Analysis Phase2: Val-Seen/Val-Unseen success-failure tables, paired same-task comparison and figs 3/4/5",
                       paths):
            log("PHASE2_PUBLISH_FAILED"); return 2
    # Stage 3: final report + manifest + verification
    if not st["stages"].get("phase3_final", {}).get("done"):
        rc, _ = run([PY, "-I", str(REPORT)])
        if rc != 0:
            log("PHASE3_REPORT_FAILED"); return 1
        if not publish(st, "phase3_content",
                       "K7-D-Failure-Analysis final report (9 questions), completion manifest, all CSVs/plots/scripts",
                       [PREFIX], retries=8, sleep=20):
            log("PHASE3_PUBLISH_FAILED"); return 2
        head, remote, ok_remote, files = verify_remote_and_files()
        log(f"FINAL_VERIFY head={head} remote={remote} ok={ok_remote} files_all={all(files.values())}")
        if not (ok_remote and all(files.values())):
            log("FINAL_VERIFY_FAILED"); return 3
        # update manifest git verification fields
        mp = C.FA / "K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json"
        man = json.loads(mp.read_text())
        man["git"].update({
            "remote_verified": True,
            "content_commit": head,
            "remote_commit_verified": head,
            "remote_verified_at": nowstr(),
            "remote_files_verified": files,
            "verification_note": "Content commit verified via git ls-remote and git ls-tree; manifest-update commit verified after second push and recorded in server FINAL_FA_REMOTE_VERIFIED.json.",
        })
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(mp)
        if not publish(st, "phase3_manifest_verification",
                       "K7-D-Failure-Analysis completion manifest remote verification fields update",
                       [f"{PREFIX}/K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json"], retries=8, sleep=20):
            log("MANIFEST_VERIFY_PUBLISH_FAILED"); return 2
        head2, remote2, ok2, files2 = verify_remote_and_files()
        log(f"FINAL_VERIFY2 head={head2} remote={remote2} ok={ok2} files_all={all(files2.values())}")
        if not (ok2 and all(files2.values())):
            log("FINAL_VERIFY2_FAILED"); return 3
        REMOTE_MARK.write_text(json.dumps({
            "verified_at": nowstr(), "branch": "exp/citynav-mec-fixed50m-topdown",
            "content_commit": head, "final_remote_commit": remote2,
            "head": head2, "remote_matches_head": True,
            "files_verified": files2, "all_tasks_complete": True,
        }, indent=1) + "\n")
        FINAL_MARK.write_text(json.dumps({
            "finished_at": nowstr(), "final_remote_commit": remote2,
            "content_commit": head, "all_tasks_complete": True,
        }, indent=1) + "\n")
        st["stages"]["phase3_final"] = {
            "done": True, "at": nowstr(), "remote_commit": remote2,
            "content_commit": head, "head": head2,
        }
        save_state(st)
        log("PIPELINE_ALL_DONE " + json.dumps(st["stages"].get("phase3_final", {})))
        return 0
    log("PIPELINE_DONE_ALREADY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
