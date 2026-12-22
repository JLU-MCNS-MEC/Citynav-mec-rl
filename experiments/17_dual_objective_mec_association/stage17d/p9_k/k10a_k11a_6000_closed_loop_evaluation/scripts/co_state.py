#!/usr/bin/env python3
"""Live state inspection, progress.json / STATUS.md / 30-min report generation.
Read-only for evaluation outputs; writes only progress/status/report/log files."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from co_common import *  # noqa: F401,F403

ROOT = Path(CONFIG["experiment_dir"])
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
OPS_DIR = SERVER_RUN_ROOT / "ops"
OPS_DIR.mkdir(parents=True, exist_ok=True)
SERVER_REPORTS = Path(CONFIG["reports_dir"])
SERVER_REPORTS.mkdir(parents=True, exist_ok=True)
PROGRESS_JSON = ROOT / "progress.json"
STATUS_MD = ROOT / "STATUS.md"
LATEST_REPORT_MD = REPORTS / "PROGRESS_REPORT_LATEST.md"
SERVER_LATEST_MD = SERVER_REPORTS / "LATEST_REPORT.md"
LAST_REPORT_JSON = OPS_DIR / "last_report.json"
RECOVERY_LOG = OPS_DIR / "recovery_log.jsonl"
REPORT_HISTORY_DIR = SERVER_REPORTS / "archive"

_METRIC_CACHE = {}


def _read_csv_map(path, keyfn):
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out[keyfn(r)] = r
            except Exception:
                continue
    return out


def _f(x):
    if x is None or x == "" or x == "None" or x == "UNAVAILABLE":
        return None
    try:
        return float(x)
    except Exception:
        return None


def _i(x):
    if x is None or x == "" or x == "None":
        return None
    try:
        return int(float(x))
    except Exception:
        return None


def _b(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes")
    return bool(x)


def load_historical_maps():
    hd = {}
    for k, r in _read_csv_map(DATA / "historical_dev300_metrics.csv",
                              lambda r: (r["experiment"], r["strategy_key"], int(r["episode"]))).items():
        hd[k] = r
    # historical_valseen_audit.csv unique (experiment, strategy_key); fixed rows use SHARED.
    hv = {}
    p = DATA / "historical_valseen_audit.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["strategy_key"] in FIXED:
                    hv[(r["experiment"], r["strategy_key"])] = r
                else:
                    hv[(r["experiment"], r["strategy_key"])] = r
    inv = {}
    p = DATA / "checkpoint_inventory.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                inv[(r["experiment"], r["strategy_key"], int(r["checkpoint_episode"]))] = r
    sel = {}
    p = DATA / "c1_selected_checkpoints.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            if isinstance(d, dict) and "selected" in d:
                sel = d["selected"]
            elif isinstance(d, dict):
                sel = d
        except Exception:
            sel = {}
    return hd, hv, inv, sel


def scan_worker_processes():
    procs = []
    for pid_s in os.listdir("/proc"):
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            if not raw:
                continue
            args = raw.decode("utf-8", "replace").split("\x00")
            if not any("co_eval_worker.py" in a for a in args):
                continue
            opts = {}
            i = 0
            while i < len(args):
                a = args[i]
                if a.startswith("--"):
                    key = a[2:]
                    if i + 1 < len(args) and not args[i + 1].startswith("--"):
                        opts[key] = args[i + 1]
                        i += 2
                    else:
                        opts[key] = True
                        i += 1
                else:
                    i += 1
            try:
                stat = Path(f"/proc/{pid}/stat").read_text().split()
                state = stat[2]
            except Exception:
                state = "?"
            if state == "Z":
                continue
            procs.append({
                "pid": pid, "args": opts, "state": state,
                "out": opts.get("out", ""), "split": opts.get("split", ""),
                "kind": opts.get("kind", "drl"), "experiment": opts.get("experiment", ""),
                "strategy": opts.get("strategy", ""), "episode": _i(opts.get("episode")),
                "device": opts.get("device", ""), "job_id": opts.get("job-id", ""),
                "started_etime": _proc_etime(pid),
            })
        except Exception:
            continue
    return procs


def _proc_etime(pid):
    try:
        raw = subprocess.check_output(["ps", "-o", "etimes=", "-p", str(pid)], text=True).strip()
        return int(raw) if raw else None
    except Exception:
        return None


def gpu_snapshot(procs):
    own_pids = {p["pid"] for p in procs}
    try:
        out = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits"], text=True, timeout=15)
    except Exception as e:
        return {"error": str(e), "gpus": []}
    gpus = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue
        idx = int(parts[0])
        gpus[parts[2]] = {
            "index": idx, "name": parts[1], "uuid": parts[2],
            "utilization_gpu_pct": _f(parts[3]),
            "memory_used_mib": _f(parts[4]), "memory_total_mib": _f(parts[5]),
            "memory_free_mib": _f(parts[6]),
            "own_procs": [], "other_procs": [],
        }
    try:
        out2 = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
            "--format=csv,noheader,nounits"], text=True, timeout=15)
    except Exception:
        out2 = ""
    for line in out2.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        uuid, pid, mem, name = parts[0], _i(parts[1]), _f(parts[2]), ",".join(parts[3:])
        if uuid not in gpus:
            continue
        rec = {"pid": pid, "used_memory_mib": mem, "process_name": name}
        if pid in own_pids:
            rec["job_id"] = next((p["job_id"] for p in procs if p["pid"] == pid), "")
            gpus[uuid]["own_procs"].append(rec)
        else:
            gpus[uuid]["other_procs"].append(rec)
    return {"gpus": [gpus[k] for k in sorted(gpus, key=lambda u: gpus[u]["index"])]}


def read_journal_metrics_cached(journal_path, max_rows=None, force=False):
    p = Path(journal_path)
    if not p.exists():
        return {"n_rows": 0, "metrics": {}, "first_ts": None, "last_ts": None}
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns, max_rows)
    if not force and key in _METRIC_CACHE:
        return _METRIC_CACHE[key]
    rows = []
    first_ts = last_ts = None
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    break
                rows.append(r)
                ts = r.get("timestamp")
                if ts is not None:
                    if first_ts is None:
                        first_ts = float(ts)
                    last_ts = float(ts)
                if max_rows and len(rows) >= max_rows:
                    break
    except Exception:
        pass
    out = {"n_rows": len(rows), "metrics": {}, "first_ts": first_ts, "last_ts": last_ts}
    if rows:
        try:
            out["metrics"] = compute_extended_metrics(rows)
        except Exception as e:
            out["metrics_error"] = str(e)
    _METRIC_CACHE[key] = out
    return out


def _read_complete(out_dir):
    p = Path(out_dir) / "complete.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _read_state(out_dir):
    p = Path(out_dir) / "state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def job_live_status(out_dir, expected_tasks, procs=None, journal_name="journal.jsonl"):
    out_dir = Path(out_dir)
    if procs is None:
        procs = scan_worker_processes()
    active = [p for p in procs if p.get("out") and str(Path(p["out"]).resolve()) == str(out_dir.resolve())]
    comp = _read_complete(out_dir)
    done = (out_dir / "DONE").exists()
    state = _read_state(out_dir) or {}
    jm = read_journal_metrics_cached(out_dir / journal_name)
    completed_tasks = int(state.get("completed_tasks", jm["n_rows"]) or 0)
    if comp and done:
        status = "completed"
        metrics = comp.get("metrics") or jm.get("metrics") or {}
        completed_tasks = int(comp.get("n_rows", completed_tasks))
    elif active:
        status = "running"
        metrics = jm.get("metrics") or {}
    elif completed_tasks >= expected_tasks and comp is None:
        status = "needs_finalize"
        metrics = jm.get("metrics") or {}
    elif completed_tasks > 0:
        status = "interrupted"
        metrics = jm.get("metrics") or {}
    else:
        status = "waiting"
        metrics = jm.get("metrics") or {}
    rate_per_min = None
    if jm["n_rows"] >= 2 and jm["first_ts"] and jm["last_ts"] and jm["last_ts"] > jm["first_ts"]:
        # rate over tasks with timestamps; uses actual journal span (excludes model load)
        rate_per_min = (jm["n_rows"] - 1) / ((jm["last_ts"] - jm["first_ts"]) / 60.0)
    return {
        "out_dir": str(out_dir), "status": status, "active_pids": [p["pid"] for p in active],
        "completed_tasks": completed_tasks, "expected_tasks": expected_tasks,
        "metrics": metrics, "rate_per_min": rate_per_min,
        "journal": jm, "state": state, "complete": comp,
        "done_flag": done, "last_update_time": state.get("last_update_time"),
    }


def _sel_lookup(sel, exp, strat):
    if not isinstance(sel, dict):
        return None
    v = sel.get(f"{exp}:{strat}")
    if isinstance(v, dict):
        return v
    v2 = sel.get(exp)
    if isinstance(v2, dict) and isinstance(v2.get(strat), dict):
        return v2.get(strat)
    return None


def _candidate_result(exp, strat, ep, hd, inv, procs):
    key = (exp, strat, int(ep))
    h = hd.get(key)
    if h and _b(h.get("reuse_eligible")):
        m = {
            "avg_reward": _f(h.get("dev300_avg_reward")),
            "sr": _f(h.get("dev300_sr")),
            "success_avg_single_step_latency_ms": _f(h.get("dev300_success_avg_single_step_latency_ms")),
            "success_avg_cumulative_latency_ms": _f(h.get("dev300_success_avg_cumulative_latency_ms")),
            "swse": _f(h.get("dev300_swse")),
            "lcsr_120": _f(h.get("dev300_lcsr_120")),
            "n_success": _i(h.get("dev300_n_success")),
            "n_failure": _i(h.get("dev300_n_failure")),
        }
        return {
            "episode": int(ep), "status": "historical_reuse", "source": "historical_dev300",
            "completed_tasks": 300, "expected_tasks": 300, "metrics": m,
            "checkpoint_sha256": h.get("checkpoint_sha256"),
            "checkpoint_path": h.get("checkpoint_path"),
            "rate_per_min": None, "active_pids": [],
        }
    out = drl_output_dir(exp, strat, "dev300", int(ep))
    st = job_live_status(out, 300, procs)
    det = inv.get(key, {})
    st.update({
        "episode": int(ep), "source": "new_evaluation",
        "checkpoint_sha256": det.get("sha256"),
        "checkpoint_path": det.get("checkpoint_path"),
    })
    return st


def _ensure_selection_entries(exp, strat, cand_states):
    entries = []
    for ep in CANDIDATE_EPISODES:
        cs = cand_states[(exp, strat, ep)]
        if cs["status"] not in ("historical_reuse", "completed"):
            return None
        m = cs.get("metrics") or {}
        if m.get("avg_reward") is None:
            return None
        entries.append({
            "episode": int(ep), "display": ALGO_DISPLAY[strat],
            "strategy": strat, "experiment": exp,
            "dev300_avg_reward": float(m["avg_reward"]),
            "sr": float(m.get("sr") if m.get("sr") is not None else 0.0),
            "success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
            "success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
            "n_success": m.get("n_success"), "n_failure": m.get("n_failure"),
            "swse": m.get("swse"), "lcsr_120": m.get("lcsr_120"),
            "checkpoint_sha256": cs.get("checkpoint_sha256"),
            "checkpoint_path": cs.get("checkpoint_path"),
            "result_source": cs["status"],
        })
    return entries


def collect_progress():
    hd, hv, inv, sel = load_historical_maps()
    procs = scan_worker_processes()
    # Dev300 candidate statuses
    cand = {}
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            for ep in CANDIDATE_EPISODES:
                cand[(exp, strat, ep)] = _candidate_result(exp, strat, ep, hd, inv, procs)
    dev_summary = {}
    for exp in EXPERIMENTS:
        dev_summary[exp] = {}
        for strat in ALGOS:
            cs = [cand[(exp, strat, ep)] for ep in CANDIDATE_EPISODES]
            done = [c for c in cs if c["status"] in ("historical_reuse", "completed")]
            hist_n = sum(1 for c in cs if c["status"] == "historical_reuse")
            new_done = sum(1 for c in cs if c["status"] == "completed")
            best = max(done, key=lambda c: (c["metrics"].get("avg_reward") if c["metrics"].get("avg_reward") is not None else -1e9)) if done else None
            avg_reward_mean = None
            if done:
                vals = [c["metrics"].get("avg_reward") for c in done if c["metrics"].get("avg_reward") is not None]
                avg_reward_mean = sum(vals) / len(vals) if vals else None
            running = [c for c in cs if c["status"] in ("running", "interrupted", "needs_finalize")]
            sel_rec = _sel_lookup(sel, exp, strat)
            dev_summary[exp][strat] = {
                "algorithm_display": ALGO_DISPLAY[strat],
                "completed_candidates": len(done), "total_candidates": len(CANDIDATE_EPISODES),
                "historical_reused": hist_n, "new_completed": new_done,
                "best_episode": best["episode"] if best else None,
                "best_avg_reward": best["metrics"].get("avg_reward") if best else None,
                "completed_candidates_avg_reward": avg_reward_mean,
                "running": [{
                    "episode": c["episode"], "status": c["status"],
                    "completed_tasks": c["completed_tasks"], "expected_tasks": c["expected_tasks"],
                    "active_pids": c.get("active_pids", []),
                } for c in running],
                "selected_c1_episode": sel_rec.get("selected_episode") if isinstance(sel_rec, dict) else None,
                "c1_status": ("selected" if sel_rec else
                              ("ready_for_selection" if _ensure_selection_entries(exp, strat, cand) is not None else "pending")),
            }
    # Val-Seen statuses
    val_status = {}
    for exp in EXPERIMENTS:
        val_status[exp] = {}
        for strat in ALGOS:
            sr = _sel_lookup(sel, exp, strat)
            if not sr:
                val_status[exp][strat] = {"status": "not_selected", "completed_tasks": 0,
                                          "expected_tasks": 2498, "metrics": {},
                                          "display": ALGO_DISPLAY[strat], "new_job": False}
                continue
            sep = int(sr["selected_episode"])
            sha = sr.get("checkpoint_sha256")
            h = hv.get((exp, strat))
            eligible = bool(h and _b(h.get("historical_valseen_audit_pass")))
            if eligible and int(h.get("historical_selected_episode")) == sep and h.get("checkpoint_sha256") == sha:
                m = {
                    "avg_reward": _f(h.get("avg_reward")), "sr": _f(h.get("sr")),
                    "n_success": _i(h.get("n_success")), "n_failure": _i(h.get("n_failure")),
                    "success_avg_single_step_latency_ms": _f(h.get("success_avg_single_step_latency_ms")),
                    "success_avg_cumulative_latency_ms": _f(h.get("success_avg_cumulative_latency_ms")),
                    "swse": _f(h.get("swse")), "lcsr_120": _f(h.get("lcsr_120")),
                }
                val_status[exp][strat] = {
                    "status": "historical_reuse", "completed_tasks": 2498, "expected_tasks": 2498,
                    "metrics": m, "display": ALGO_DISPLAY[strat], "selected_episode": sep,
                    "new_job": False, "journal_path": h.get("journal_path"),
                }
            else:
                out = drl_output_dir(exp, strat, "val_seen")
                st = job_live_status(out, 2498, procs)
                st.update({"display": ALGO_DISPLAY[strat], "selected_episode": sep,
                           "new_job": True, "checkpoint_sha256": sha,
                           "expected_episode": sep})
                val_status[exp][strat] = st
    # Fixed policies
    fixed_status = {}
    for strat in FIXED:
        h = hv.get(("SHARED", strat))
        if h and _b(h.get("historical_valseen_audit_pass")):
            m = {
                "avg_reward": _f(h.get("avg_reward")), "sr": _f(h.get("sr")),
                "n_success": _i(h.get("n_success")), "n_failure": _i(h.get("n_failure")),
                "success_avg_single_step_latency_ms": _f(h.get("success_avg_single_step_latency_ms")),
                "success_avg_cumulative_latency_ms": _f(h.get("success_avg_cumulative_latency_ms")),
                "swse": _f(h.get("swse")), "lcsr_120": _f(h.get("lcsr_120")),
            }
            fixed_status[strat] = {"status": "historical_reuse", "completed_tasks": 2498,
                                   "expected_tasks": 2498, "metrics": m,
                                   "display": FIXED_DISPLAY[strat], "new_job": False,
                                   "journal_path": h.get("journal_path")}
        else:
            out = fixed_output_dir(strat, "val_seen") if strat == "raga_f1" else Path(fixed_source(strat)["dir"])
            st = job_live_status(out, 2498, procs)
            st.update({"display": FIXED_DISPLAY[strat], "new_job": True})
            fixed_status[strat] = st
    # Overall unit accounting (172 fixed units: 154 Dev300 candidates + 14 DRL Val-Seen + 4 fixed)
    total_units = 154 + 14 + 4
    hist_reuse_units = 0
    completed_new_units = 0
    running_units = 0
    waiting_units = 0
    # dev
    dev_statuses = [c["status"] for c in cand.values()]
    for s in dev_statuses:
        if s == "historical_reuse":
            hist_reuse_units += 1
        elif s == "completed":
            completed_new_units += 1
        elif s in ("running", "interrupted", "needs_finalize"):
            running_units += 1
        else:
            waiting_units += 1
    # val DRL
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            s = val_status[exp][strat]["status"]
            if s == "historical_reuse":
                hist_reuse_units += 1
            elif s == "completed":
                completed_new_units += 1
            elif s in ("running", "interrupted", "needs_finalize"):
                running_units += 1
            else:
                waiting_units += 1
    # fixed
    for strat in FIXED:
        s = fixed_status[strat]["status"]
        if s == "historical_reuse":
            hist_reuse_units += 1
        elif s == "completed":
            completed_new_units += 1
        elif s in ("running", "interrupted", "needs_finalize"):
            running_units += 1
        else:
            waiting_units += 1
    completed_units = hist_reuse_units + completed_new_units
    progress = {
        "generated_at": now_bjt(), "generated_epoch": time.time(),
        "overall": {
            "total_units": total_units, "completed_units": completed_units,
            "completed_new_units": completed_new_units,
            "historical_reuse_units": hist_reuse_units,
            "running_units": running_units, "waiting_units": waiting_units,
            "progress_percent": 100.0 * completed_units / total_units,
            "unit_definition": "154 Dev300 candidate checkpoints (14 strategies x 11) + 14 DRL Val-Seen policies + 4 fixed Val-Seen policies = 172 units; reused historical results count as completed",
        },
        "dev300": dev_summary,
        "val_seen": val_status,
        "fixed": fixed_status,
        "gpu": gpu_snapshot(procs),
        "worker_processes": procs,
        "selection": sel,
    }
    return progress


def _active_job_rows(progress):
    rows = []
    procs_by_out = defaultdict(list)
    for p in progress["worker_processes"]:
        procs_by_out[str(Path(p["out"]).resolve())].append(p)
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            st = progress["val_seen"][exp][strat]
            if st.get("status") in ("running", "interrupted", "needs_finalize") and st.get("new_job"):
                rows.append({
                    "stage": "Val-Seen", "experiment": exp, "algorithm": ALGO_DISPLAY[strat],
                    "episode": st.get("selected_episode"), "out": st.get("out_dir"),
                    "status": st.get("status"), "done": st.get("completed_tasks", 0), "total": 2498,
                    "metrics": st.get("metrics") or {}, "rate_per_min": st.get("rate_per_min"),
                    "pids": st.get("active_pids", []),
                })
    for strat in FIXED:
        st = progress["fixed"][strat]
        if st.get("status") in ("running", "interrupted", "needs_finalize") and st.get("new_job"):
            rows.append({
                "stage": "Val-Seen-Fixed", "experiment": "SHARED", "algorithm": FIXED_DISPLAY[strat],
                "episode": None, "out": st.get("out_dir"), "status": st.get("status"),
                "done": st.get("completed_tasks", 0), "total": 2498,
                "metrics": st.get("metrics") or {}, "rate_per_min": st.get("rate_per_min"),
                "pids": st.get("active_pids", []),
            })
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            for r in progress["dev300"][exp][strat]["running"]:
                out = drl_output_dir(exp, strat, "dev300", r["episode"])
                st = job_live_status(out, 300, progress["worker_processes"])
                rows.append({
                    "stage": "Dev-300", "experiment": exp, "algorithm": ALGO_DISPLAY[strat],
                    "episode": r["episode"], "out": str(out), "status": st["status"],
                    "done": st["completed_tasks"], "total": 300,
                    "metrics": st.get("metrics") or {}, "rate_per_min": st.get("rate_per_min"),
                    "pids": st.get("active_pids", []),
                })
    return rows


def _eta_text(progress, active_rows):
    # observed rates per active job (tasks/min)
    rates_dev = [r["rate_per_min"] for r in active_rows if r["stage"] == "Dev-300" and r["rate_per_min"] and r["done"] >= 3]
    rates_val = [r["rate_per_min"] for r in active_rows if r["stage"].startswith("Val-Seen") and r["rate_per_min"] and r["done"] >= 3]
    # completed new jobs actual elapsed (loop)
    elapsed_dev = []
    elapsed_val = []
    for r in _completed_new_elapsed(progress):
        (elapsed_dev if r["stage"] == "Dev-300" else elapsed_val).append(r)
    rate_slot = None
    if rates_dev or rates_val:
        all_rates = rates_dev + rates_val
        rate_slot = sorted(all_rates)[len(all_rates) // 2]
    elif elapsed_dev or elapsed_val:
        # approximate: dev job ~ 300 tasks / elapsed_sec*60
        conv = [300.0 / (e["elapsed_sec"] / 60.0) for e in elapsed_dev if e.get("elapsed_sec")]
        conv += [2498.0 / (e["elapsed_sec"] / 60.0) for e in elapsed_val if e.get("elapsed_sec")]
        rate_slot = sorted(conv)[len(conv) // 2] if conv else None
    out = {}
    for r in active_rows:
        if r["rate_per_min"] and r["rate_per_min"] > 0:
            rem = max(0, r["total"] - r["done"])
            out[f"{r['stage']}:{r['experiment']}:{r['algorithm']}:ep{r['episode']}"] = {
                "done": r["done"], "total": r["total"], "rate_per_min": r["rate_per_min"],
                "remaining_tasks": rem, "eta_min": rem / r["rate_per_min"],
            }
        else:
            out[f"{r['stage']}:{r['experiment']}:{r['algorithm']}:ep{r['episode']}"] = {
                "done": r["done"], "total": r["total"], "rate_per_min": None,
                "remaining_tasks": max(0, r["total"] - r["done"]),
                "eta_min": None, "note": "measuring rate (need more completed tasks)",
            }
    # stage/remaining estimates
    rem_dev_jobs = 0
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            for ep in CANDIDATE_EPISODES:
                # count via dev summary: waiting/running candidates
                pass
    # derive from progress: count new dev jobs not completed
    # (recompute cleanly from per-candidate statuses via val dict not stored; use job dirs)
    # We will report known remaining tasks from active rows + waiting unit count approximated.
    # Count waiting dev jobs from summary completed counts:
    rem_dev_new_jobs = 0
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            ds = progress["dev300"][exp][strat]
            rem_dev_new_jobs += (11 - ds["completed_candidates"])
    # Some of those are historical missing? historical audit all eligible normally; new = 11-completed.
    rem_dev_tasks = rem_dev_new_jobs * 300
    # Val jobs known new not complete:
    rem_val_known_tasks = 0
    val_new_waiting = 0
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            vs = progress["val_seen"][exp][strat]
            if vs["status"] not in ("historical_reuse", "completed"):
                if vs["status"] in ("running", "interrupted", "needs_finalize"):
                    rem_val_known_tasks += max(0, 2498 - int(vs.get("completed_tasks", 0)))
                elif vs["status"] == "not_selected":
                    val_new_waiting += 1
                else:
                    rem_val_known_tasks += 2498
    for strat in FIXED:
        fs = progress["fixed"][strat]
        if fs["status"] not in ("historical_reuse", "completed"):
            rem_val_known_tasks += max(0, 2498 - int(fs.get("completed_tasks", 0)))
    # Pending unselected DRL policies may reuse or need new; upper bound assume all new
    upper_unknown_tasks = val_new_waiting * 2498
    active_workers = max(1, len([p for p in progress["worker_processes"]]))
    # use live active job rates for active remaining; for future tasks use median rate per slot and current total slots
    total_rem_known = rem_dev_tasks + rem_val_known_tasks
    eta_known_min = None
    eta_all_lower = None
    eta_all_upper = None
    if rate_slot and rate_slot > 0:
        # subtract tasks already counted in active? Our rem_dev_tasks includes active dev full 300 per not completed job (slightly overcounts);
        # use remaining active-specific to avoid confusion:
        active_rem = sum(v["remaining_tasks"] for v in out.values())
        future_tasks = max(0, total_rem_known - active_rem)
        eta_known_min = active_rem / rate_slot if active_rem > 0 else 0.0
        # Parallel slots = number of GPUs capacity currently available; approximate active_workers (>= active)
        n_slots = max(1, active_workers)
        eta_known_min = (active_rem + future_tasks) / (rate_slot * n_slots) if n_slots else None
        eta_all_lower = eta_known_min
        eta_all_upper = (active_rem + future_tasks + upper_unknown_tasks) / (rate_slot * n_slots)
    return {
        "rate_slot_tasks_per_min_observed": rate_slot,
        "observed_dev_rates_per_min": rates_dev,
        "observed_val_rates_per_min": rates_val,
        "active_jobs": out,
        "remaining_dev300_tasks_new": rem_dev_tasks,
        "remaining_valseen_known_tasks": rem_val_known_tasks,
        "unselected_drl_val_policies": val_new_waiting,
        "unknown_future_val_tasks_if_no_reuse": upper_unknown_tasks,
        "eta_known_remaining_min": eta_known_min,
        "eta_all_if_no_additional_reuse_min": eta_all_upper,
        "eta_note": ("dynamic estimate from measured journal task throughput; pending C1 policies may reuse historical Val-Seen and reduce work; "
                     "no fabricated precision when rate not yet measured"),
    }


def _completed_new_elapsed(progress):
    out = []
    # scan completed new jobs only
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            # dev
            for ep in CANDIDATE_EPISODES:
                pass
    # simpler scan server complete files for new dirs
    for p in (SERVER_RUN_ROOT / "dev300").glob("*/*/*/complete.json"):
        try:
            d = json.loads(p.read_text())
            out.append({"stage": "Dev-300", "elapsed_sec": d.get("elapsed_sec"), "path": str(p)})
        except Exception:
            pass
    for p in (SERVER_RUN_ROOT / "val_seen").glob("*/*/complete.json"):
        try:
            d = json.loads(p.read_text())
            out.append({"stage": "Val-Seen", "elapsed_sec": d.get("elapsed_sec"), "path": str(p)})
        except Exception:
            pass
    p = SERVER_RUN_ROOT / "val_seen/fixed/raga_f1/complete.json"
    if p.exists():
        try:
            d = json.loads(p.read_text())
            out.append({"stage": "Val-Seen-Fixed", "elapsed_sec": d.get("elapsed_sec"), "path": str(p)})
        except Exception:
            pass
    return out


def _git_sync_status():
    for p in [OPS_DIR / "git_push_status.json", ROOT / "final_status" / "git_push_status.json"]:
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
    return {}


def _recent_recovery():
    if not RECOVERY_LOG.exists():
        return []
    rows = []
    try:
        for line in RECOVERY_LOG.read_text().splitlines()[-20:]:
            if line.strip():
                rows.append(json.loads(line))
    except Exception:
        pass
    return rows


def format_report(progress, trigger="scheduled"):
    now = progress["generated_at"]
    lines = [f"# K10-A / K11-A 6000-Episode 统一闭环评估自动进展报告", "",
             f"- 生成时间（北京时间）：{now}（Asia/Shanghai）；触发：{trigger}"]
    ov = progress["overall"]
    lines += [f"- 实验整体进度：{ov['completed_units']}/{ov['total_units']} units（{ov['progress_percent']:.2f}%），"
              f"已完成={ov['completed_units']}（其中新完成={ov['completed_new_units']}，历史复用={ov['historical_reuse_units']}），"
              f"运行中={ov['running_units']}，等待中={ov['waiting_units']}；{ov['unit_definition']}"]
    lines += ["", "## 一、Dev-300 逐组逐算法进度（11候选/算法，Ep1000–6000）"]
    for exp in EXPERIMENTS:
        lines.append(f"### {exp}")
        for strat in ALGOS:
            ds = progress["dev300"][exp][strat]
            best = ds["best_avg_reward"]
            best_s = f"{best:.12f}（ep{ds['best_episode']}）" if best is not None else "N/A"
            avg_s = f"{ds['completed_candidates_avg_reward']:.6f}" if ds["completed_candidates_avg_reward"] is not None else "N/A"
            run_s = "无活动" if not ds["running"] else "; ".join(
                f"ep{r['episode']} {r['status']} {r['completed_tasks']}/{r['expected_tasks']} (pid {','.join(map(str,r['active_pids'])) or '-'})"
                for r in ds["running"])
            sel_s = (f"已选C1 ep{ds['selected_c1_episode']}" if ds["selected_c1_episode"] is not None else ds["c1_status"])
            lines.append(f"- **{ds['algorithm_display']}**：已完成候选 {ds['completed_candidates']}/11（历史复用 {ds['historical_reused']}，新完成 {ds['new_completed']}）；"
                         f"已完成最高 Dev avg_reward={best_s}，已完成平均={avg_s}；当前评估：{run_s}；C1状态：{sel_s}")
    lines += ["", "## 二、Val-Seen 闭环进度（每策略完整连续2498任务，禁止分片）"]
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            vs = progress["val_seen"][exp][strat]
            if vs["status"] == "not_selected":
                lines.append(f"- {exp} / {ALGO_DISPLAY[strat]}：尚未C1选择（等待全部11 Dev-300候选）")
            elif vs["status"] == "historical_reuse":
                m = vs["metrics"]
                lines.append(f"- {exp} / {ALGO_DISPLAY[strat]}（ep{vs.get('selected_episode')}）：历史复用完整2498；"
                             f"avg_reward={_fmt(m.get('avg_reward'),6)}, SR={_fmt_pct(m.get('sr'))}, L_succ={_fmt(m.get('success_avg_single_step_latency_ms'),2)}ms, SWSE={_fmt(m.get('swse'),6)}")
            else:
                m = vs.get("metrics") or {}
                tag = "【临时值，未完成】" if vs["status"] != "completed" else "【已完成】"
                lines.append(f"- {exp} / {ALGO_DISPLAY[strat]}（选中 ep{vs.get('selected_episode')}）：{vs.get('completed_tasks',0)}/2498，状态={vs['status']} "
                             f"{tag} SR={_fmt_pct(m.get('sr'))}, avg_reward={_fmt(m.get('avg_reward'),6)}, L_succ={_fmt(m.get('success_avg_single_step_latency_ms'),2)}ms, SWSE={_fmt(m.get('swse'),6)}, pid={','.join(map(str,vs.get('active_pids',[]))) or '-'}")
    for strat in FIXED:
        fs = progress["fixed"][strat]
        m = fs.get("metrics") or {}
        if fs["status"] == "historical_reuse":
            lines.append(f"- 固定策略 / {FIXED_DISPLAY[strat]}：历史复用完整2498（两实验组共享同一环境/任务）；"
                         f"avg_reward={_fmt(m.get('avg_reward'),6)}, SR={_fmt_pct(m.get('sr'))}, L_succ={_fmt(m.get('success_avg_single_step_latency_ms'),2)}ms, SWSE={_fmt(m.get('swse'),6)}")
        else:
            tag = "【临时值，未完成】" if fs["status"] != "completed" else "【已完成】"
            lines.append(f"- 固定策略 / {FIXED_DISPLAY[strat]}：{fs.get('completed_tasks',0)}/2498，状态={fs['status']} {tag} "
                         f"SR={_fmt_pct(m.get('sr'))}, avg_reward={_fmt(m.get('avg_reward'),6)}, L_succ={_fmt(m.get('success_avg_single_step_latency_ms'),2)}ms, SWSE={_fmt(m.get('swse'),6)}, pid={','.join(map(str,fs.get('active_pids',[]))) or '-'}")
    lines += ["", "## 三、GPU 状态与进程"]
    gpu = progress.get("gpu", {})
    if gpu.get("error"):
        lines.append(f"- nvidia-smi 错误：{gpu['error']}")
    for g in gpu.get("gpus", []):
        ours = "; ".join(f"PID {p['pid']} {p.get('job_id') or p['process_name']} {p['used_memory_mib']:.0f}MiB" for p in g["own_procs"]) or "无"
        others = "; ".join(f"PID {p['pid']} {p['process_name']} {p['used_memory_mib']:.0f}MiB" for p in g["other_procs"]) or "无"
        lines.append(f"- GPU{g['index']} {g['name']}：利用率 {g['utilization_gpu_pct']:.0f}%，显存 已用 {g['memory_used_mib']:.0f} / 总 {g['memory_total_mib']:.0f} / 剩余 {g['memory_free_mib']:.0f} MiB；"
                     f"本实验进程：{ours}；其他用户进程：{others}")
    lines += ["", "## 四、异常与自动修复记录"]
    rec = _recent_recovery()
    if rec:
        for r in rec[-5:]:
            lines.append(f"- [{r.get('time', '')}] {r.get('kind','')}: {r.get('detail','')}（原因: {r.get('cause','')}；修复: {r.get('fix','')}；恢复: {r.get('recovered','')}）")
    else:
        lines.append("- 当前异常：无。最近自动修复记录：无。")
    # progress active/recovery state from ops anomaly file
    anom = OPS_DIR / "anomaly_latest.json"
    if anom.exists():
        try:
            a = json.loads(anom.read_text())
            lines.append(f"- 最新监控摘要：{json.dumps(a, ensure_ascii=False)[:800]}")
        except Exception:
            pass
    # ETA
    eta = _eta_text(progress, _active_job_rows(progress))
    lines += ["", "## 五、动态 ETA（基于实测吞吐量）"]
    if eta["rate_slot_tasks_per_min_observed"] is None:
        lines.append("- 当前尚无足够实测吞吐量数据，ETA 暂标注为“测量中”，不虚构精度。")
    else:
        lines.append(f"- 实测单槽中位吞吐量：{eta['rate_slot_tasks_per_min_observed']:.2f} tasks/min；观测 Dev-300 速率={['%.2f'%x for x in eta['observed_dev_rates_per_min']]} tasks/min；Val-Seen 速率={['%.2f'%x for x in eta['observed_val_rates_per_min']]} tasks/min")
        if eta.get("eta_known_remaining_min") is not None:
            lines.append(f"- 已知剩余任务动态 ETA：约 {eta['eta_known_remaining_min']:.1f} min（约 {eta['eta_known_remaining_min']/60:.2f} h）；"
                         f"若尚未C1选择的 {eta['unselected_drl_val_policies']} 个DRL策略全部需新跑Val-Seen，上限约 {eta.get('eta_all_if_no_additional_reuse_min') or 0:.1f} min（约 {(eta.get('eta_all_if_no_additional_reuse_min') or 0)/60:.2f} h）；"
                         f"未选Val-Seen任务上限={eta['unknown_future_val_tasks_if_no_reuse']}。")
        lines.append(f"- 当前活动任务 ETA：")
        for k, v in eta["active_jobs"].items():
            if v.get("eta_min") is not None:
                lines.append(f"  - {k}: {v['done']}/{v['total']}，rate={v['rate_per_min']:.2f}/min，剩余 {v['remaining_tasks']} tasks，ETA≈{v['eta_min']:.1f} min")
            else:
                lines.append(f"  - {k}: {v['done']}/{v['total']}，速率测量中")
    # GitHub
    gs = _git_sync_status()
    lines += ["", "## 六、GitHub 同步状态"]
    lines.append(f"- 最近成功时间：{gs.get('last_success_time', 'N/A')}；commit：{gs.get('last_success_commit', gs.get('remote_commit', 'N/A'))}；"
                 f"已同步阶段：{gs.get('synced_stages', [])}；最近错误：{gs.get('last_error')}")
    lines += ["", "## 七、下一步自动任务", "- 调度器持续按安全GPU容量运行缺失 Dev-300；每算法11候选完成后立即统一C1选择；若新选中与历史一致且审计通过则复用历史Val-Seen，否则自动启动完整2498连续任务；RAGA-F1完整Val-Seen已优先运行；全部完成后自动指标重算、Bootstrap、7图、中文报告、验收与GitHub分阶段推送。", ""]
    text = "\n".join(lines) + "\n"
    return text, eta


def _fmt(x, nd=4):
    return "N/A" if x is None else f"{float(x):.{nd}f}"


def _fmt_pct(x):
    return "N/A" if x is None else f"{100.0*float(x):.2f}%"


def write_status_and_report(trigger="scheduled", force_report=False):
    progress = collect_progress()
    text, eta = format_report(progress, trigger=trigger)
    progress["eta"] = eta
    # Write status/progress atomically
    tmp = PROGRESS_JSON.with_name(PROGRESS_JSON.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, PROGRESS_JSON)
    tmp = STATUS_MD.with_name(STATUS_MD.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, STATUS_MD)
    # latest report in repo + server
    tmp = LATEST_REPORT_MD.with_name(LATEST_REPORT_MD.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, LATEST_REPORT_MD)
    tmp = SERVER_LATEST_MD.with_name(SERVER_LATEST_MD.name + f".tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, SERVER_LATEST_MD)
    now = time.time()
    prev = {}
    if LAST_REPORT_JSON.exists():
        try:
            prev = json.loads(LAST_REPORT_JSON.read_text())
        except Exception:
            prev = {}
    if force_report or not prev.get("last_scheduled_report_epoch") or (now - float(prev.get("last_scheduled_report_epoch", 0)) >= 1800):
        REPORT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        report_path = REPORT_HISTORY_DIR / f"REPORT_{ts}.md"
        report_path.write_text(text)
        last = {
            "last_success_time": now_bjt(), "last_success_epoch": now,
            "last_scheduled_report_epoch": now, "last_trigger": trigger,
            "last_report_path": str(report_path), "latest_path": str(SERVER_LATEST_MD),
        }
        tmp = LAST_REPORT_JSON.with_name(LAST_REPORT_JSON.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(last, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, LAST_REPORT_JSON)
        try:
            (REPORTS / "AUTO_REPORT_LATEST.md").write_text(text)
        except Exception:
            pass
    return progress, text


def log_recovery(kind, detail, cause="", fix="", recovered=None):
    OPS_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail,
           "cause": cause, "fix": fix, "recovered": recovered}
    with open(RECOVERY_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


if __name__ == "__main__":
    p, t = write_status_and_report(trigger="manual_cli", force_report=True)
    print(t)
