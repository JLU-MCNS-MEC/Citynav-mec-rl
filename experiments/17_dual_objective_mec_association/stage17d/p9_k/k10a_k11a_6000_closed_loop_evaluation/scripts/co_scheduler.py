#!/usr/bin/env python3
"""Persistent GPU-aware dynamic scheduler for 6000-Episode unified evaluation.
- Uses GPU2 first; dynamically expands to other GPUs only when free of other
  users' compute processes and enough free memory.
- Max 2 own evaluation workers per GPU.
- Runs missing Dev-300 candidates, RAGA-F1 Val-Seen, and new Val-Seen jobs
  immediately after each algorithm's 11-candidate unified C1 selection.
- Reuses historical Val-Seen only when new selected checkpoint SHA exactly
  matches the audited historical selected checkpoint.
- Writes progress.json/STATUS.md frequently and 30-minute auto reports.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403
import co_state as st  # noqa: E402

OPS = st.OPS_DIR
PIDS = OPS / "pids"
PIDS.mkdir(parents=True, exist_ok=True)
LOCK_P = OPS / "scheduler.lock"
PID_P = OPS / "scheduler.pid"
HB_P = OPS / "scheduler_heartbeat.json"
EVENTS = OPS / "scheduler_events.jsonl"
STOP_FLAG = OPS / "STOP_SCHEDULER"
PY_BIN = "/home/zhangty/envs/citynav-mec/bin/python"
MAX_PER_GPU = int(CONFIG["device_policy"].get("max_workers_per_gpu", 2))
MIN_FREE_NEW_GPU = float(CONFIG["device_policy"].get("min_free_mem_mib_for_new_gpu", 12000))
PREFERRED_GPUS = [int(x) for x in CONFIG["device_policy"].get("preferred_gpus", [2])]
_MAX_LAUNCH_CACHE = {}


def log_event(kind, detail):
    OPS.mkdir(parents=True, exist_ok=True)
    rec = {"time": now_bjt(), "epoch": time.time(), "kind": kind, "detail": detail}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def historical_ready():
    return (st.DATA / "historical_audit_summary.json").exists() and \
           (st.DATA / "historical_dev300_metrics.csv").exists() and \
           (st.DATA / "historical_valseen_audit.csv").exists()


def selection_path():
    return st.DATA / "c1_selected_checkpoints.json"


def load_selections():
    p = selection_path()
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text())
        if isinstance(d, dict) and "selected" in d:
            return d["selected"]
        if isinstance(d, dict):
            return d
    except Exception:
        pass
    return {}


def _candidate_entries(exp, strat, hd, inv, procs):
    cand_states = {}
    for ep in CANDIDATE_EPISODES:
        cand_states[(exp, strat, ep)] = st._candidate_result(exp, strat, ep, hd, inv, procs)
    return st._ensure_selection_entries(exp, strat, cand_states), cand_states


def ensure_c1_selections():
    hd, hv, inv, _ = st.load_historical_maps()
    procs = st.scan_worker_processes()
    sel = load_selections()
    changed = False
    for exp in EXPERIMENTS:
        sel.setdefault(exp, {})
        for strat in ALGOS:
            if strat in sel[exp] and isinstance(sel[exp][strat], dict) and sel[exp][strat].get("selected_episode"):
                continue
            entries, cand_states = _candidate_entries(exp, strat, hd, inv, procs)
            if entries is None:
                continue
            # unified pre-registered rule
            best = select_c1(entries)
            ep = int(best["episode"])
            cs = cand_states[(exp, strat, ep)]
            sha = cs.get("checkpoint_sha256") or (inv.get((exp, strat, ep)) or {}).get("sha256")
            ck_path = checkpoint_path(exp, strat, ep)
            # verify sha
            actual_sha = sha256_file(ck_path)
            if sha and actual_sha != sha:
                raise RuntimeError(f"checkpoint sha mismatch at selection {exp}/{strat}/{ep}")
            old_info = hv.get((exp, strat))
            old_ep = None
            old_sha = None
            old_eligible = False
            if old_info:
                old_ep = _int_or_none(old_info.get("historical_selected_episode"))
                old_sha = old_info.get("checkpoint_sha256") or None
                old_eligible = bool(old_info.get("historical_valseen_audit_pass"))
            if old_ep is None:
                changed_flag = True
                changed_note = "new_algorithm_no_historical_c1"
                hist_eligible = False
                hist_reuse = False
            else:
                changed_flag = bool(ep != old_ep or (old_sha and actual_sha != old_sha))
                changed_note = "changed_episode_or_checkpoint" if changed_flag else "same_as_historical_c1"
                hist_eligible = bool(old_eligible)
                hist_reuse = bool(hist_eligible and (not changed_flag) and old_sha == actual_sha)
            tie_info = None
            top = sorted([float(e["dev300_avg_reward"]) for e in entries], reverse=True)
            if len(top) >= 2 and abs(top[0] - top[1]) <= 1e-15:
                tie_info = "exact_avg_reward_tie_resolved_by_unified_rule"
            rec = {
                "experiment": exp, "strategy_key": strat,
                "algorithm_display": ALGO_DISPLAY[strat],
                "selected_episode": ep,
                "checkpoint_path": str(ck_path),
                "checkpoint_sha256": actual_sha,
                "dev300_avg_reward": float(best["dev300_avg_reward"]),
                "dev300_sr": float(best["sr"]),
                "dev300_success_avg_single_step_latency_ms": best.get("success_avg_single_step_latency_ms"),
                "dev300_success_avg_cumulative_latency_ms": best.get("success_avg_cumulative_latency_ms"),
                "dev300_n_success": best.get("n_success"),
                "dev300_n_failure": best.get("n_failure"),
                "historical_old_selected_episode": old_ep,
                "changed_checkpoint": changed_flag,
                "changed_checkpoint_note": changed_note,
                "historical_valseen_audit_eligible": hist_eligible,
                "historical_valseen_reuse": hist_reuse,
                "val_seen_mode": ("historical_reuse" if hist_reuse else "new_full_val_seen_required"),
                "selection_criterion": "C1 max full-precision Dev-300 mean original K10-A reward; tie: higher SR -> lower L_succ -> lower episode -> fixed algorithm order",
                "selected_at": now_bjt(),
                "all_candidates": sorted([
                    {k: e.get(k) for k in ("episode", "dev300_avg_reward", "sr",
                                            "success_avg_single_step_latency_ms",
                                            "success_avg_cumulative_latency_ms",
                                            "n_success", "n_failure", "checkpoint_sha256",
                                            "checkpoint_path", "result_source")}
                    for e in entries], key=lambda x: int(x["episode"])),
            }
            if tie_info:
                rec["tie_note"] = tie_info
            sel[exp][strat] = rec
            changed = True
            log_event("c1_selected", f"{exp}/{strat}: ep{ep}, old={old_ep}, changed={changed_flag}, val_mode={rec['val_seen_mode']}, avg_reward={rec['dev300_avg_reward']:.12f}")
    if changed:
        out = {
            "schema": "k10a_k11a_6000_c1_selected_v1",
            "updated_at": now_bjt(),
            "config": "configs/config.json",
            "criterion": "max full-precision Dev-300 mean K10-A reward; pre-registered unified tie rule",
            "selected": sel,
        }
        st.write_json_atomic(selection_path(), out)
        write_c1_csv(sel)
    return sel


def write_c1_csv(sel):
    rows = []
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            r = (sel.get(exp) or {}).get(strat)
            if not r:
                continue
            rows.append({
                "experiment": exp, "algorithm_key": strat, "algorithm": ALGO_DISPLAY[strat],
                "old_selected_episode": r.get("historical_old_selected_episode"),
                "selected_episode": r.get("selected_episode"),
                "changed_checkpoint": r.get("changed_checkpoint"),
                "changed_checkpoint_note": r.get("changed_checkpoint_note"),
                "checkpoint_path": r.get("checkpoint_path"),
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "dev300_avg_reward": r.get("dev300_avg_reward"),
                "dev300_sr": r.get("dev300_sr"),
                "dev300_n_success": r.get("dev300_n_success"),
                "dev300_n_failure": r.get("dev300_n_failure"),
                "dev300_success_avg_single_step_latency_ms": r.get("dev300_success_avg_single_step_latency_ms"),
                "dev300_success_avg_cumulative_latency_ms": r.get("dev300_success_avg_cumulative_latency_ms"),
                "historical_valseen_audit_eligible": r.get("historical_valseen_audit_eligible"),
                "historical_valseen_reuse": r.get("historical_valseen_reuse"),
                "val_seen_mode": r.get("val_seen_mode"),
                "selection_criterion": r.get("selection_criterion"),
                "selected_at": r.get("selected_at"),
            })
    cols = ["experiment", "algorithm_key", "algorithm", "old_selected_episode", "selected_episode",
            "changed_checkpoint", "changed_checkpoint_note", "checkpoint_path", "checkpoint_sha256",
            "dev300_avg_reward", "dev300_sr", "dev300_n_success", "dev300_n_failure",
            "dev300_success_avg_single_step_latency_ms", "dev300_success_avg_cumulative_latency_ms",
            "historical_valseen_audit_eligible", "historical_valseen_reuse", "val_seen_mode",
            "selection_criterion", "selected_at"]
    p = st.DATA / "c1_selected_checkpoints.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _int_or_none(x):
    if x is None or x == "" or x == "None":
        return None
    try:
        return int(float(x))
    except Exception:
        return None


def _blocking_other_procs(g):
    out = []
    for p in g.get("other_procs", []):
        mem = p.get("used_memory_mib") or 0.0
        # Ignore tiny desktop / system display processes (<2 GiB); any larger
        # foreign compute allocation blocks the GPU.
        if mem >= 2000.0:
            out.append(p)
    return out


def eligible_gpu_capacity(procs):
    """Return list of eligible GPU indices with free own-worker slots."""
    gp = st.gpu_snapshot(procs)
    own_by_gpu = {}
    for p in procs:
        dev = str(p.get("device", ""))
        idx = None
        if dev.startswith("cuda:"):
            try:
                idx = int(dev.split(":", 1)[1])
            except Exception:
                idx = None
        if idx is not None:
            own_by_gpu[idx] = own_by_gpu.get(idx, 0) + 1
    eligible = []
    info = []
    for g in gp.get("gpus", []):
        idx = int(g["index"])
        blocking = _blocking_other_procs(g)
        free = float(g.get("memory_free_mib") or 0.0)
        own = own_by_gpu.get(idx, 0)
        # GPU2 is the user-approved primary card; other cards only if free of foreign compute
        # and enough free memory.
        if idx in PREFERRED_GPUS:
            allowed = len(blocking) == 0 and free >= 4000.0
        else:
            allowed = len(blocking) == 0 and free >= MIN_FREE_NEW_GPU
        slots = max(0, MAX_PER_GPU - own) if allowed else 0
        info.append({
            "index": idx, "allowed": allowed, "blocking_other": blocking,
            "own_workers": own, "free_slots": slots, "memory_free_mib": free,
        })
        for _ in range(slots):
            eligible.append(idx)
    # prefer GPU2, then lower own count, then index order
    eligible.sort(key=lambda idx: (0 if idx in PREFERRED_GPUS else 1, own_by_gpu.get(idx, 0), idx))
    return eligible, info, gp


def build_queue(hd, hv, inv, sel, procs):
    """Return ordered pending job dicts (priority 0 = Val-Seen, 1 = Dev-300)."""
    queue = []
    # Fixed RAGA-F1 new Val-Seen
    raga_out = fixed_output_dir("raga_f1", "val_seen")
    rs = st.job_live_status(raga_out, 2498, procs)
    if rs["status"] not in ("completed",):
        if rs["status"] in ("waiting", "interrupted", "needs_finalize") and not rs["active_pids"]:
            queue.append({
                "priority": 0, "job_id": "VAL_SEEN_SHARED_raga_f1", "stage": "Val-Seen-Fixed",
                "split": "val_seen", "kind": "raga_f1", "experiment": "", "strategy": "",
                "episode": None, "out": str(raga_out),
                "cmd": [PY_BIN, "-I", str(HERE / "co_eval_worker.py"),
                        "--split", "val_seen", "--kind", "raga_f1",
                        "--out", str(raga_out), "--job-id", "VAL_SEEN_SHARED_raga_f1", "--seed", "42"],
            })
    # DRL Val-Seen ready jobs
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            rec = (sel.get(exp) or {}).get(strat)
            if not rec:
                continue
            if rec.get("val_seen_mode") == "historical_reuse":
                continue
            out = drl_output_dir(exp, strat, "val_seen")
            vs = st.job_live_status(out, 2498, procs)
            if vs["status"] == "completed":
                continue
            if vs["active_pids"]:
                continue
            # if complete/DONE invalid? worker will validate/remove DONE when rerun
            ep = int(rec["selected_episode"])
            job_id = f"VAL_SEEN_{exp}_{strat}"
            queue.append({
                "priority": 0, "job_id": job_id, "stage": "Val-Seen",
                "split": "val_seen", "kind": "drl", "experiment": exp, "strategy": strat,
                "episode": ep, "out": str(out),
                "cmd": [PY_BIN, "-I", str(HERE / "co_eval_worker.py"),
                        "--split", "val_seen", "--kind", "drl",
                        "--experiment", exp, "--strategy", strat, "--episode", str(ep),
                        "--out", str(out), "--job-id", job_id, "--seed", "42"],
            })
    # Dev-300 pending new jobs. Order groups to release C1/Val-Seen early.
    group_order = []
    # new DQN standard/dueling chains first (all new candidates, no historical)
    for exp in EXPERIMENTS:
        for strat in ("dqn", "dueling_dqn"):
            group_order.append((exp, strat))
    # old algorithms' 5500/6000 short chains next, then ensure all
    for exp in EXPERIMENTS:
        for strat in ("ddqn", "ppo", "sac", "td3", "ddpg"):
            group_order.append((exp, strat))
    seen = set()
    for exp, strat in group_order:
        if (exp, strat) in seen:
            continue
        seen.add((exp, strat))
        for ep in CANDIDATE_EPISODES:
            hist_key = (exp, strat, ep)
            h = hd.get(hist_key)
            if h and str(h.get("reuse_eligible")).lower() == "true":
                continue
            out = drl_output_dir(exp, strat, "dev300", ep)
            cs = st.job_live_status(out, 300, procs)
            if cs["status"] == "completed":
                continue
            if cs["active_pids"]:
                continue
            job_id = f"DEV300_{exp}_{strat}_ep{ep}"
            queue.append({
                "priority": 1, "job_id": job_id, "stage": "Dev-300",
                "split": "dev300", "kind": "drl", "experiment": exp, "strategy": strat,
                "episode": ep, "out": str(out),
                "cmd": [PY_BIN, "-I", str(HERE / "co_eval_worker.py"),
                        "--split", "dev300", "--kind", "drl",
                        "--experiment", exp, "--strategy", strat, "--episode", str(ep),
                        "--out", str(out), "--job-id", job_id, "--seed", "42"],
            })
    queue.sort(key=lambda j: (j["priority"], j["job_id"]))
    return queue


def launch_job(job, device_idx):
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    logp = st.SERVER_LOG_ROOT / f"{job['job_id']}.log"
    logp.parent.mkdir(parents=True, exist_ok=True)
    cmd = job["cmd"] + ["--device", f"cuda:{device_idx}"]
    env = os.environ.copy()
    env["S17C_THREADS"] = env.get("S17C_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    env["MEC_POSITIONS_FILE"] = str(DEPLOYMENT_FILE)
    with open(logp, "ab") as lf:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                             close_fds=True)
    (PIDS / f"{job['job_id']}.pid").write_text(str(p.pid) + "\n")
    _MAX_LAUNCH_CACHE[job["job_id"]] = time.time()
    log_event("launch", f"{job['job_id']} -> GPU{device_idx} pid={p.pid} out={job['out']}")
    with open(OPS / "launch_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now_bjt(), "epoch": time.time(), "job_id": job["job_id"],
                            "stage": job["stage"], "experiment": job["experiment"],
                            "strategy_key": job["strategy"], "episode": job["episode"],
                            "device_index": device_idx, "pid": p.pid, "out": str(out),
                            "cmd": cmd, "log": str(logp)}, ensure_ascii=False) + "\n")
    return p


def main():
    OPS.mkdir(parents=True, exist_ok=True)
    lockf = open(LOCK_P, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another scheduler holds lock", flush=True)
        return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    log_event("scheduler_start", f"pid={os.getpid()}")
    last_audit_wait_log = 0
    last_loop_report = 0
    while not STOP_FLAG.exists():
        t0 = time.time()
        try:
            if not historical_ready():
                if time.time() - last_audit_wait_log > 120:
                    log_event("waiting_historical_audit", "historical audit files not ready; scheduling postponed")
                    last_audit_wait_log = time.time()
                # Still write a status/report so 30-min heartbeat exists.
                st.write_status_and_report(trigger="scheduler_waiting_audit")
                st.write_json_atomic(HB_P, {"time": now_bjt(), "epoch": time.time(),
                                            "pid": os.getpid(), "state": "waiting_historical_audit"})
                time.sleep(5)
                continue
            procs = st.scan_worker_processes()
            sel = ensure_c1_selections()
            hd, hv, inv, _ = st.load_historical_maps()
            queue = build_queue(hd, hv, inv, sel, procs)
            slots, gpu_info, gp = eligible_gpu_capacity(procs)
            launched = []
            now_epoch = time.time()
            for job in queue:
                if not slots:
                    break
                if now_epoch - _MAX_LAUNCH_CACHE.get(job["job_id"], 0) < 20:
                    continue
                # Skip if an active process appeared for this out dir
                if any(str(Path(p["out"]).resolve()) == str(Path(job["out"]).resolve()) for p in procs):
                    continue
                dev_idx = slots.pop(0)
                try:
                    p = launch_job(job, dev_idx)
                    launched.append((job["job_id"], dev_idx, p.pid))
                    # update procs snapshot minimally: add fake? next loop rescans; avoid launching >slots based on stale only slots popped
                except Exception as e:
                    st.log_recovery("scheduler_launch_fail", f"{job['job_id']} on GPU{dev_idx}: {e}",
                                    cause="subprocess launch error", fix="will retry next loop", recovered=False)
            st.write_status_and_report(trigger="scheduler_loop")
            try:
                import co_prepare_results as prep
                prep_res = prep.run_pending_preparations()
            except Exception as pe:
                prep_res = {"error": f"{type(pe).__name__}: {pe}"}
            st.write_json_atomic(HB_P, {
                "time": now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                "state": "running", "queue_size": len(queue),
                "launched_this_loop": launched, "active_workers": len(procs),
                "gpu_info": gpu_info, "prep": prep_res,
            })
        except Exception as e:
            log_event("scheduler_error", f"{type(e).__name__}: {e}")
            st.log_recovery("scheduler_error", f"{type(e).__name__}: {e}",
                            cause="unexpected scheduler exception", fix="continue loop", recovered=False)
            try:
                st.write_status_and_report(trigger="scheduler_error")
            except Exception:
                pass
            time.sleep(5)
            continue
        dt = time.time() - t0
        time.sleep(max(2.0, 15.0 - dt))
    log_event("scheduler_stop", f"pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
