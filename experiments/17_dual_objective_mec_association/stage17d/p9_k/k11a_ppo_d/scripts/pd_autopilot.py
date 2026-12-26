#!/usr/bin/env python3
"""Autopilot for K11-A-PPO-D: Stage2 milestone snapshots/pushes + Stage3 final pipeline.

Only manages own K11-A-PPO-D files/processes. Never touches other experiments/users.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd
import pd_analysis as ana

LOCK_PATH = pd.OPS / "autopilot.lock"
PID_PATH = pd.OPS / "autopilot.pid"
HB_PATH = pd.OPS / "autopilot_heartbeat.json"
STATE_PATH = pd.OPS / "autopilot_state.json"
MAIN_LOG = pd.LOGS / "autopilot.log"
MILESTONES = [1000, 2000, 3000, 4000]
PY = pd.PY


def log(msg):
    line = f"{pd.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        with open(MAIN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        pd.append_text(pd.OPS / "RECOVERY_LOG.md", f"{pd.now_bjt()} AUTOPILOT {msg}\n")
    except Exception:
        pass
    log(msg)


def run_step(name, script, timeout=3600):
    logf = open(pd.LOGS / f"autopilot_step_{name}.log", "a", encoding="utf-8")
    logf.write(f"\n===== {pd.now_bjt()} run {script} =====\n"); logf.flush()
    try:
        r = subprocess.run([PY, "-I", str(HERE / script)], cwd=str(pd.ROOT),
                           capture_output=True, text=True, timeout=timeout)
        logf.write(r.stdout[-8000:] + "\nSTDERR:\n" + r.stderr[-4000:] + f"\nRC={r.returncode}\n")
        logf.close()
        return r.returncode, (r.stdout or "")[-1000:], (r.stderr or "")[-1000:]
    except Exception as e:
        logf.write(f"EXCEPTION {type(e).__name__}: {e}\n"); logf.close()
        return 124, "", f"{type(e).__name__}: {e}"


def make_stage_snapshot(milestone):
    stage_dir = pd.ROOT / "stages" / f"ep{milestone}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    groups = [("Original_PPO", "Original PPO", Path(pd.HIST["original_ppo_history"]))]
    for t in pd.TASKS:
        groups.append((t["variant"], t["task_name"], Path(t["run_dir"]) / "history.jsonl"))
    win_rows = []
    curve_rows = []
    progress_rows = []
    windows = [(f"{a}-{b}", a, b) for a, b in zip(range(1, milestone, 500), range(500, milestone + 1, 500))]
    windows = windows + [("1-%d" % milestone, 1, milestone)]
    curves = {}
    for key, label, hist in groups:
        rows = ana.load_history(hist, cut=milestone)
        curves[key] = ana.m_series(rows, 100)
        for wname, a, b in windows:
            m = ana.window_metric(rows, a, b)
            if m:
                win_rows.append({"group": key, "label": label, "window": wname, **m})
        last500 = ana.window_metric(rows, max(1, milestone - 499), milestone) or {}
        progress_rows.append({"group": key, "label": label, "rows_upto_milestone": len(rows),
                              "last500_reward": last500.get("reward_mean"), "last500_sr_pct": last500.get("sr_pct"),
                              "last500_latency_ms": last500.get("success_avg_single_step_latency_ms")})
        for c in curves[key]:
            curve_rows.append({"group": key, "label": label, "episode": c["episode"],
                               "reward_m100": c["reward_m"], "sr_pct_m100": c["sr_pct_m"],
                               "latency_ms_m100": c["latency_ms_m"]})
    pd.write_csv(stage_dir / "stage_window_metrics.csv", win_rows)
    pd.write_csv(stage_dir / "stage_curves_M100.csv", curve_rows)
    pd.write_csv(stage_dir / "stage_progress.csv", progress_rows)
    md = [f"# K11-A-PPO-D Stage 2 Milestone — Episode {milestone}", f"- Time: {pd.now_bjt()}",
          f"- Milestone: all three formal tasks reached >= {milestone} episodes (snapshot truncated to Episode {milestone}); training continues in background.",
          f"- Scope: training logs only; no closed-loop evaluation; single seed 42.",
          "",
          "| Group | Rows <= milestone | Last500 Reward | Last500 SR | Last500 latency ms |",
          "|---|---:|---:|---:|---:|"]
    for r in progress_rows:
        rw = "" if r["last500_reward"] is None else ("%.4f" % r["last500_reward"])
        sr = "" if r["last500_sr_pct"] is None else ("%.2f%%" % r["last500_sr_pct"])
        lat = "" if r["last500_latency_ms"] is None else ("%.2f" % r["last500_latency_ms"])
        md.append(f"| {r['label']} | {r['rows_upto_milestone']} | {rw} | {sr} | {lat} |")
    md += ["", "Files:", "- `stage_window_metrics.csv`", "- `stage_curves_M100.csv`", "- `stage_reward_m100.png`", ""]
    pd.write_text_atomic(stage_dir / "stage_progress.md", "\n".join(md) + "\n")
    # simple milestone curve PNG (320 dpi)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"Original_PPO": "#111111", "netdepth_fixedlr": "#E69F00", "d1": "#56B4E9", "d3": "#6A3D9A"}
        labels = {"Original_PPO": "Original PPO", "netdepth_fixedlr": "PPO-NetDepth-FixedLR", "d1": "PPO-D1", "d3": "PPO-D3"}
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        for key in ("Original_PPO", "netdepth_fixedlr", "d1", "d3"):
            c = curves.get(key, [])
            if c:
                ax.plot([x["episode"] for x in c], [x["reward_m"] for x in c], color=colors[key],
                        linewidth=1.5, linestyle="-", label=labels[key])
        ax.set_xlim(0, milestone); ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
        ax.set_title(f"K11-A-PPO-D Stage 2 Progress — Reward M100 up to Episode {milestone}")
        ax.grid(True, color="#D9D9D9", linewidth=0.6); ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(stage_dir / "stage_reward_m100.png", dpi=320, facecolor="white")
        plt.close(fig)
    except Exception as e:
        log(f"stage plot warning: {type(e).__name__}: {e}")


def push_stage(milestone):
    stage_rel = f"stages/ep{milestone}"
    cmd = [PY, "-I", str(HERE / "pd_git_push.py"), "--stage", f"2_ep{milestone}",
           "--message", f"stage2 ep{milestone}: K11-A-PPO-D milestone progress snapshot (three formal PPO tasks + Original PPO reference, training continues)",
           "--key", stage_rel, "--verify-key", f"{stage_rel}/stage_progress.md",
           "--verify-key", f"{stage_rel}/stage_window_metrics.csv",
           "--verify-key", f"{stage_rel}/stage_curves_M100.csv"]
    r = subprocess.run(cmd, cwd=str(pd.ROOT), capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0
    if not ok:
        log(f"stage2 push ep{milestone} failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}")
        return False
    try:
        res = json.loads(r.stdout[r.stdout.find("{"):])
    except Exception:
        res = {}
    return bool(res.get("remote_verified"))


def main():
    pd.ensure_dirs()
    lf = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        log("another pd_autopilot already running; exit")
        return
    PID_PATH.write_text(str(os.getpid()) + "\n")
    state = pd.read_json(STATE_PATH, {}) or {"milestones_pushed": [], "final_steps": {}, "final_done": False}
    state.setdefault("milestones_pushed", [])
    state.setdefault("final_steps", {})
    pd.write_json_atomic(STATE_PATH, state)
    log(f"START pd_autopilot pid={os.getpid()}")
    last_hb = 0.0
    while True:
        if (pd.OPS / "STOP_AUTOPILOT").exists():
            log("STOP_AUTOPILOT detected; autopilot exiting")
            break
        now = time.time()
        # read current row counts
        counts = {}
        dones = {}
        done_flag = {}
        for t in pd.TASKS:
            rd = Path(t["run_dir"])
            counts[t["variant"]] = pd.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
            done_flag[t["variant"]] = (rd / "DONE").exists()
        # milestones
        for ms in MILESTONES:
            if ms in state["milestones_pushed"]:
                continue
            if all(counts[t["variant"]] >= ms for t in pd.TASKS):
                try:
                    make_stage_snapshot(ms)
                except Exception as e:
                    log(f"stage snapshot ep{ms} error: {type(e).__name__}: {e}")
                    continue
                if push_stage(ms):
                    state["milestones_pushed"].append(ms)
                    pd.write_json_atomic(STATE_PATH, state)
                    rec(f"STAGE2 milestone ep{ms} snapshot generated and pushed/verified")
        # final pipeline
        all_done = all(done_flag[t["variant"]] and counts[t["variant"]] == 5000 for t in pd.TASKS)
        if all_done and not state.get("final_done"):
            if (pd.FINAL / "finalized.json").exists():
                state["final_done"] = True
                pd.write_json_atomic(STATE_PATH, state)
                continue
            # ensure training processes ended
            if pd.own_training_processes():
                pass
            else:
                steps = [("export", "pd_export.py", 1800), ("analysis", "pd_analysis.py", 1800),
                         ("plot", "pd_plot.py", 1800), ("report", "pd_report.py", 600),
                         ("finalize", "pd_finalize.py", 3600)]
                state.setdefault("final_attempts", {})
                for name, script, timeout in steps:
                    if state["final_steps"].get(name) == "done":
                        continue
                    if state["final_attempts"].get(name, 0) >= 5:
                        log(f"final step {name} exceeded attempts; wait")
                        break
                    state["final_attempts"][name] = state["final_attempts"].get(name, 0) + 1
                    state["final_steps"][name] = "running"
                    pd.write_json_atomic(STATE_PATH, state)
                    log(f"FINAL STEP {name} start attempt={state['final_attempts'][name]}")
                    rc, out, err = run_step(name, script, timeout)
                    if rc == 0:
                        state["final_steps"][name] = "done"
                        log(f"FINAL STEP {name} done")
                        pd.write_json_atomic(STATE_PATH, state)
                        if name == "finalize":
                            state["final_done"] = True
                            pd.write_json_atomic(STATE_PATH, state)
                    else:
                        state["final_steps"][name] = "failed"
                        pd.write_json_atomic(STATE_PATH, state)
                        log(f"FINAL STEP {name} failed rc={rc}: {(err or out)[-500:]}")
                        time.sleep(60)
                        break
        if now - last_hb > 10:
            pd.write_json_atomic(HB_PATH, {"time": pd.now_bjt(), "epoch": now, "pid": os.getpid(),
                                           "status": "done" if state.get("final_done") else "running",
                                           "counts": counts, "milestones_pushed": state["milestones_pushed"],
                                           "final_steps": state["final_steps"]})
            last_hb = now
        time.sleep(20)


if __name__ == "__main__":
    main()
