#!/usr/bin/env python3
"""Autopilot for K11-A-PPO-FixedLR: Stage2 milestone snapshots/pushes + Stage3 final pipeline.

Only manages own K11-A-PPO-FixedLR files/processes. Never touches other experiments/users.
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
import fl_common as fl
import fl_analysis as ana

LOCK_PATH = fl.OPS / "autopilot.lock"
PID_PATH = fl.OPS / "autopilot.pid"
HB_PATH = fl.OPS / "autopilot_heartbeat.json"
STATE_PATH = fl.OPS / "autopilot_state.json"
MAIN_LOG = fl.LOGS / "autopilot.log"
MILESTONES = [1000, 2000, 3000, 4000, 5000]
PY = fl.PY


def log(msg):
    line = f"{fl.now_bjt()} {msg}"
    print(line, flush=True)
    try:
        with open(MAIN_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def rec(msg):
    try:
        fl.append_text(fl.OPS / "RECOVERY_LOG.md", f"{fl.now_bjt()} AUTOPILOT {msg}\n")
    except Exception:
        pass
    log(msg)


def run_step(name, script, timeout=3600):
    logf = open(fl.LOGS / f"autopilot_step_{name}.log", "a", encoding="utf-8")
    logf.write(f"\n===== {fl.now_bjt()} run {script} =====\n"); logf.flush()
    try:
        r = subprocess.run([PY, "-I", str(HERE / script)], cwd=str(fl.ROOT),
                           capture_output=True, text=True, timeout=timeout)
        logf.write(r.stdout[-8000:] + "\nSTDERR:\n" + r.stderr[-4000:] + f"\nRC={r.returncode}\n")
        logf.close()
        return r.returncode, (r.stdout or "")[-1000:], (r.stderr or "")[-1000:]
    except Exception as e:
        logf.write(f"EXCEPTION {type(e).__name__}: {e}\n"); logf.close()
        return 124, "", f"{type(e).__name__}: {e}"


def make_stage_snapshot(milestone):
    stage_dir = fl.ROOT / "stages" / f"ep{milestone}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    groups = [("Original_PPO", "Original PPO", Path(fl.HIST["original_ppo_7000_history"]))]
    for t in fl.TASKS:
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
    fl.write_csv(stage_dir / "stage_window_metrics.csv", win_rows)
    fl.write_csv(stage_dir / "stage_curves_M100.csv", curve_rows)
    fl.write_csv(stage_dir / "stage_progress.csv", progress_rows)
    md = [f"# K11-A-PPO-FixedLR Stage 2 Milestone — Episode {milestone}", f"- Time: {fl.now_bjt()}",
          f"- Milestone: all two formal tasks reached >= {milestone} episodes (snapshot truncated to Episode {milestone}); training continues in background.",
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
    fl.write_text_atomic(stage_dir / "stage_progress.md", "\n".join(md) + "\n")
    # simple milestone curve PNG (320 dpi)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"Original_PPO": "#1F3A93", "fixedlr_2": "#009E73", "fixedlr_3": "#D55E00"}
        labels = {"Original_PPO": "Original PPO", "fixedlr_2": "PPO-FixedLR-2", "fixedlr_3": "PPO-FixedLR-3"}
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        for key in ("Original_PPO", "fixedlr_2", "fixedlr_3"):
            c = curves.get(key, [])
            if c:
                ax.plot([x["episode"] for x in c], [x["reward_m"] for x in c], color=colors[key],
                        linewidth=1.5, linestyle="-", label=labels[key])
        ax.set_xlim(0, milestone); ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
        ax.set_title(f"K11-A-PPO-FixedLR Stage 2 Progress — Reward M100 up to Episode {milestone}")
        ax.grid(True, color="#D9D9D9", linewidth=0.6); ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(stage_dir / "stage_reward_m100.png", dpi=320, facecolor="white")
        plt.close(fig)
    except Exception as e:
        log(f"stage plot warning: {type(e).__name__}: {e}")


def push_stage(milestone):
    stage_rel = f"stages/ep{milestone}"
    cmd = [PY, "-I", str(HERE / "fl_git_push.py"), "--stage", f"2_ep{milestone}",
           "--message", f"stage2 ep{milestone}: K11-A-PPO-FixedLR milestone progress snapshot (two formal PPO tasks + Original PPO reference, training continues)",
           "--key", stage_rel, "--verify-key", f"{stage_rel}/stage_progress.md",
           "--verify-key", f"{stage_rel}/stage_window_metrics.csv",
           "--verify-key", f"{stage_rel}/stage_curves_M100.csv"]
    r = subprocess.run(cmd, cwd=str(fl.ROOT), capture_output=True, text=True, timeout=900)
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
    fl.ensure_dirs()
    lf = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        log("another pd_autopilot already running; exit")
        return
    PID_PATH.write_text(str(os.getpid()) + "\n")
    state = fl.read_json(STATE_PATH, {}) or {"milestones_pushed": [], "final_steps": {}, "final_done": False}
    state.setdefault("milestones_pushed", [])
    state.setdefault("final_steps", {})
    fl.write_json_atomic(STATE_PATH, state)
    log(f"START pd_autopilot pid={os.getpid()}")
    last_hb = 0.0
    while True:
        if (fl.OPS / "STOP_AUTOPILOT").exists():
            log("STOP_AUTOPILOT detected; autopilot exiting")
            break
        now = time.time()
        # read current row counts
        counts = {}
        dones = {}
        done_flag = {}
        for t in fl.TASKS:
            rd = Path(t["run_dir"])
            counts[t["variant"]] = fl.count_lines(rd / "history.jsonl") if (rd / "history.jsonl").exists() else 0
            done_flag[t["variant"]] = (rd / "DONE").exists()
        # milestones
        for ms in MILESTONES:
            if ms in state["milestones_pushed"]:
                continue
            if all(counts[t["variant"]] >= ms for t in fl.TASKS):
                try:
                    make_stage_snapshot(ms)
                except Exception as e:
                    log(f"stage snapshot ep{ms} error: {type(e).__name__}: {e}")
                    continue
                if push_stage(ms):
                    state["milestones_pushed"].append(ms)
                    fl.write_json_atomic(STATE_PATH, state)
                    rec(f"STAGE2 milestone ep{ms} snapshot generated and pushed/verified")
        # final pipeline
        all_done = all(done_flag[t["variant"]] and counts[t["variant"]] == 6000 for t in fl.TASKS)
        if all_done and not state.get("final_done"):
            if (fl.FINAL / "finalized.json").exists():
                state["final_done"] = True
                fl.write_json_atomic(STATE_PATH, state)
                continue
            # ensure training processes ended
            if fl.own_training_processes():
                pass
            else:
                steps = [("export", "fl_export.py", 1800), ("analysis", "fl_analysis.py", 1800),
                         ("plot", "fl_plot.py", 1800), ("report", "fl_report.py", 600),
                         ("finalize", "fl_finalize.py", 3600)]
                state.setdefault("final_attempts", {})
                for name, script, timeout in steps:
                    if state["final_steps"].get(name) == "done":
                        continue
                    if state["final_attempts"].get(name, 0) >= 5:
                        log(f"final step {name} exceeded attempts; wait")
                        break
                    state["final_attempts"][name] = state["final_attempts"].get(name, 0) + 1
                    state["final_steps"][name] = "running"
                    fl.write_json_atomic(STATE_PATH, state)
                    log(f"FINAL STEP {name} start attempt={state['final_attempts'][name]}")
                    rc, out, err = run_step(name, script, timeout)
                    if rc == 0:
                        state["final_steps"][name] = "done"
                        log(f"FINAL STEP {name} done")
                        fl.write_json_atomic(STATE_PATH, state)
                        if name == "finalize":
                            state["final_done"] = True
                            fl.write_json_atomic(STATE_PATH, state)
                    else:
                        state["final_steps"][name] = "failed"
                        fl.write_json_atomic(STATE_PATH, state)
                        log(f"FINAL STEP {name} failed rc={rc}: {(err or out)[-500:]}")
                        time.sleep(60)
                        break
        if now - last_hb > 10:
            fl.write_json_atomic(HB_PATH, {"time": fl.now_bjt(), "epoch": now, "pid": os.getpid(),
                                           "status": "done" if state.get("final_done") else "running",
                                           "counts": counts, "milestones_pushed": state["milestones_pushed"],
                                           "final_steps": state["final_steps"]})
            last_hb = now
        time.sleep(20)


if __name__ == "__main__":
    main()
