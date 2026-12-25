#!/usr/bin/env python3
"""Autopilot for K11-A-PPO-ABC-ClosedLoop staged exports, analysis and finalization.

Watches server outputs, pushes per-algorithm stage2 C1 and stage3 Val-Seen
artifacts selectively, then runs final analysis/plots/report/finalize once all
three Val-Seen evaluations are complete and audits pass. Only manages this
experiment's own files/stages; never force-pushes, never touches other experiments.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic
import abc_analysis as an

PY = "/home/zhangty/envs/citynav-mec/bin/python"
ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
OPS = RUN_ROOT / "ops"
STATE_P = OPS / "autopilot_state.json"
HB_P = OPS / "autopilot_heartbeat.json"
LOG_P = LOG_ROOT / "autopilot.log"
EPISODES = list(ic.CONFIG["evaluation"]["checkpoint_episodes"])
FLAT_COLS = ["strategy_key", "strategy_label", "algorithm", "checkpoint_episode", "checkpoint_sha256",
             "task_id", "task_index", "map_id", "order_idx", "success", "termination_reason",
             "navigation_steps", "valid_service_steps", "cumulative_latency_ms",
             "avg_single_step_latency_ms", "episode_reward", "reward_success_component",
             "reward_latency_component", "history_sr_before", "history_sr_after",
             "selected_mec_counts", "selected_expert_counts", "no_feasible_mec_count",
             "sle_contribution", "lcsr_120_contribution"]


def log(msg):
    line = f"[{ic.now_bjt()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_P, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def save_state(state):
    ic.write_json_atomic(STATE_P, state)


def write_rows(path, rows, cols=None):
    rows = list(rows)
    if cols is None:
        cols = list(rows[0].keys()) if rows else []
    ic.write_csv(path, [{c: r.get(c) for c in cols} for r in rows], cols)


def call_git_push(stage, message, keys, verify_keys=None):
    cmd = [PY, "-I", str(HERE / "abc_git_push.py"), "--stage", stage, "--message", message]
    for k in keys:
        cmd += ["--key", k]
    for k in (verify_keys or []):
        cmd += ["--verify-key", k]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    ok = r.returncode == 0
    res = None
    if ok:
        try:
            res = json.loads(r.stdout)
        except Exception:
            # stdout may contain logs before final JSON; try last JSON object
            idx = r.stdout.find("{")
            if idx >= 0:
                try:
                    res = json.loads(r.stdout[idx:])
                except Exception:
                    res = None
    return ok, res, (r.stdout or "")[-2000:], (r.stderr or "")[-2000:]


def stage2_ready(v):
    vname = ic.VARIANT_MAP[v]
    d = ROOT / "dev300" / f"ppo_{v.lower()}"
    files = [d / f"{vname}_dev300_all_candidates.csv", d / f"{vname}_dev300_selected_checkpoint.csv",
             d / f"{vname}_dev300_checkpoint_audit.json", d / f"{vname}_selected_checkpoint.json"]
    return all(p.exists() and p.stat().st_size > 0 for p in files), d


def try_stage2(v, state):
    key = f"stage2_{v}"
    if state.get(key, {}).get("done"):
        return True
    ready, d = stage2_ready(v)
    if not ready:
        return False
    vname = ic.VARIANT_MAP[v]
    log(f"{v} stage2 ready; pushing C1 artifacts")
    ok, res, out, err = call_git_push(
        f"2{v}", f"stage2{str(v).lower()}: K11-A-PPO-ABC-ClosedLoop {vname} Dev-300 C1 results and selected checkpoint",
        [f"dev300/ppo_{v.lower()}"],
        verify_keys=[f"dev300/ppo_{v.lower()}/{vname}_dev300_all_candidates.csv",
                     f"dev300/ppo_{v.lower()}/{vname}_selected_checkpoint.json"])
    if ok:
        state[key] = {"done": True, "time": ic.now_bjt(), "result": res}
        log(f"{v} stage2 pushed commit={res.get('commit') if res else None}")
        return True
    state[key] = {"done": False, "last_try": ic.now_bjt(), "error": err or out}
    log(f"{v} stage2 push FAILED: {(err or out)[-500:]}")
    return False


def export_val_artifacts(v):
    vname = ic.VARIANT_MAP[v]
    vdir_srv = RUN_ROOT / "val_seen" / v
    complete = read_json(vdir_srv / "complete.json", None)
    if not complete or not complete.get("audit_pass"):
        raise RuntimeError(f"{v} complete.json missing or audit_pass false")
    jp = vdir_srv / "journal.jsonl"
    raw = an.read_jsonl(jp)
    if len(raw) != 2498:
        raise RuntimeError(f"{v} val journal rows {len(raw)} != 2498")
    rows_norm = an.normalize_new_rows(v)
    baseline = an.normalize_baseline_rows("orig_ppo", ic.CONFIG["baseline_paths"]["orig_ppo_tasks"])
    if len(rows_norm) != 2498:
        raise RuntimeError(f"{v} normalized rows !=2498")
    manifest_ids = [r["task_id"] for r in baseline]
    ids = [r["task_id"] for r in rows_norm]
    order = [r["order_idx"] for r in rows_norm]
    if ids != manifest_ids or order != list(range(2498)):
        raise RuntimeError(f"{v} val task alignment mismatch")
    met = an.compute_metrics(rows_norm)
    met_orig = ic.compute_metrics(raw)
    comp = complete.get("metrics", {}) or {}
    max_diff = 0.0
    for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
              "swse", "lcsr_120", "n_success", "n_failure"):
        if met.get(k) is None and met_orig.get(k) is None:
            continue
        max_diff = max(max_diff, abs(float(met[k]) - float(met_orig[k])))
        if k in comp:
            max_diff = max(max_diff, abs(float(met[k]) - float(comp[k])))
    # selected C1 verification
    sel_p = ROOT / "dev300" / f"ppo_{v.lower()}" / f"{vname}_selected_checkpoint.json"
    sel = read_json(sel_p, {}) or {}
    sel_ep = int(sel.get("selected_episode", -1)); sel_sha = sel.get("checkpoint_sha256")
    j_eps = sorted(set(int(r.get("checkpoint_episode", -1)) for r in raw))
    j_shas = sorted(set(str(r.get("checkpoint_sha256", "")) for r in raw))
    if int(complete.get("checkpoint_episode", -1)) != sel_ep:
        raise RuntimeError(f"{v} val checkpoint episode {complete.get('checkpoint_episode')} != selected {sel_ep}")
    if str(complete.get("checkpoint_sha256", "")) != str(sel_sha):
        raise RuntimeError(f"{v} val checkpoint SHA != selected SHA")
    if j_eps != [sel_ep] or j_shas != [str(sel_sha)]:
        raise RuntimeError(f"{v} journal checkpoint fields inconsistent: eps={j_eps} shas={len(j_shas)}")
    # reward/history audit
    max_reward_err = 0.0; max_comp_err = 0.0
    max_hb = 0.0; max_ha = 0.0
    hist = []
    for r in rows_norm:
        S = 1.0 if r["success"] else 0.0
        T = int(r["valid_service_steps"]); L = r["avg_single_step_latency_ms"]
        if T > 0:
            g = 0.1 * S + 0.9 * (1.0 - float(L) / 400.0)
        else:
            if S > 0.5:
                raise RuntimeError(f"{v} success with T=0 {r['task_id']}")
            g = 0.0
        max_reward_err = max(max_reward_err, abs(g - float(r["original_reward"])))
        if r.get("formula_episode_reward") is not None:
            max_reward_err = max(max_reward_err, abs(float(r["formula_episode_reward"]) - float(r["original_reward"])))
        if r.get("reward_success_component") is not None and r.get("reward_latency_component") is not None:
            max_comp_err = max(max_comp_err, abs(float(r["reward_success_component"]) + float(r["reward_latency_component"]) - float(r["original_reward"])))
        w = hist[-100:]
        pred_b = (0.5 * 20.0 + sum(w)) / (20.0 + len(w))
        max_hb = max(max_hb, abs(pred_b - float(r["history_sr_before"])))
        hist.append(1 if r["success"] else 0)
        w = hist[-100:]
        pred_a = (0.5 * 20.0 + sum(w)) / (20.0 + len(w))
        max_ha = max(max_ha, abs(pred_a - float(r["history_sr_after"])))
    audit = {
        "schema": "k11a_ppo_abc_closed_loop_val_seen_audit_v1", "generated_at": ic.now_bjt(),
        "strategy_key": v, "variant": vname, "split": "val_seen", "n_rows": len(rows_norm),
        "n_unique_task_ids": len(set(ids)), "order_idx_contiguous_0_to_n_minus_1": (order == list(range(2498))),
        "task_ids_match_manifest": (ids == manifest_ids),
        "success_plus_failure_eq_n": (met["n_success"] + met["n_failure"] == 2498),
        "checkpoint_episode": sel_ep, "checkpoint_sha256": sel_sha,
        "checkpoint_matches_c1_selected": True, "complete_audit_pass": True,
        "max_abs_reward_formula_error": max_reward_err, "max_abs_components_sum_error": max_comp_err,
        "max_abs_history_sr_before_error": max_hb, "max_abs_history_sr_after_error": max_ha,
        "history_initialized_0p5": abs(float(rows_norm[0]["history_sr_before"]) - 0.5) <= 1e-12,
        "metrics_recompute_vs_original_impl_and_complete_max_abs_diff": max_diff,
        "sle_formula_max_abs_diff": met.get("swse_formula_max_abs_diff"),
        "metrics": met,
        "source_complete_path": str(vdir_srv / "complete.json"),
        "source_journal_path": str(jp),
        "source_journal_sha256": ic.sha256_file(jp),
    }
    audit["pass"] = bool(audit["n_rows"] == 2498 and audit["n_unique_task_ids"] == 2498
                         and audit["order_idx_contiguous_0_to_n_minus_1"] and audit["task_ids_match_manifest"]
                         and audit["success_plus_failure_eq_n"] and audit["complete_audit_pass"]
                         and audit["checkpoint_matches_c1_selected"] and audit["history_initialized_0p5"]
                         and audit["max_abs_reward_formula_error"] <= 1e-7 and audit["max_abs_components_sum_error"] <= 1e-7
                         and audit["max_abs_history_sr_before_error"] <= 1e-12 and audit["max_abs_history_sr_after_error"] <= 1e-12
                         and audit["metrics_recompute_vs_original_impl_and_complete_max_abs_diff"] <= 1e-9
                         and (audit["sle_formula_max_abs_diff"] or 0.0) <= 1e-12)
    if not audit["pass"]:
        raise RuntimeError(f"{v} val audit failed: {json.dumps(audit, ensure_ascii=False)[:1200]}")
    # build per-task rows using same schema as final analysis
    vdir_repo = ROOT / "val_seen" / f"ppo_{v.lower()}"
    vdir_repo.mkdir(parents=True, exist_ok=True)
    sub = []
    for r in rows_norm:
        suc = 1 if r["success"] else 0
        L = r["avg_single_step_latency_ms"]
        sub.append({
            "strategy_key": v, "strategy_label": vname, "algorithm": vname,
            "checkpoint_episode": sel_ep, "checkpoint_sha256": sel_sha,
            "task_id": r["task_id"], "task_index": r["task_index"], "map_id": r["map_id"],
            "order_idx": r["order_idx"], "success": suc,
            "termination_reason": r.get("termination_reason", ""),
            "navigation_steps": r["navigation_steps"], "valid_service_steps": r["valid_service_steps"],
            "cumulative_latency_ms": r["cumulative_e2e_ms"],
            "avg_single_step_latency_ms": ("" if L is None else L),
            "episode_reward": r["original_reward"],
            "reward_success_component": r.get("reward_success_component"),
            "reward_latency_component": r.get("reward_latency_component"),
            "history_sr_before": r.get("history_sr_before"),
            "history_sr_after": r.get("history_sr_after"),
            "selected_mec_counts": json.dumps(r["selected_mec_counts"], ensure_ascii=False) if r.get("selected_mec_counts") is not None else r.get("selected_mec_counts_raw", "UNAVAILABLE"),
            "selected_expert_counts": json.dumps(r["selected_expert_counts"], ensure_ascii=False),
            "no_feasible_mec_count": r["no_feasible_mec_count"],
            "sle_contribution": (r["original_reward"] if suc else 0.0),
            "lcsr_120_contribution": (1 if (suc and L is not None and float(L) <= 120.0) else 0),
        })
    with gzip.open(vdir_repo / "tasks.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FLAT_COLS); w.writeheader(); w.writerows(sub)
    # metrics row unified naming
    metrics_out = {
        "strategy_key": v, "strategy_label": vname, "algorithm": vname, "selected_episode": sel_ep,
        "checkpoint_episode": sel_ep, "checkpoint_path": sel.get("checkpoint_path"),
        "checkpoint_sha256": sel_sha,
        "n_tasks": 2498, "n_success": met["n_success"], "n_failure": met["n_failure"],
        "n_zero_service": met["n_zero_service"], "avg_reward": met["avg_reward"], "sr": met["sr"],
        "sr_pct": met["sr_pct"], "L_success_ms": met["success_avg_single_step_latency_ms"],
        "C_success_ms": met["success_avg_cumulative_latency_ms"], "SLE": met["swse"],
        "swse": met["swse"], "lcsr_120": met["lcsr_120"],
    }
    ic.write_json_atomic(vdir_repo / "metrics.json", metrics_out)
    ic.write_json_atomic(vdir_repo / "audit.json", audit)
    ic.write_json_atomic(vdir_repo / "complete.json", {
        "variant_key": v, "variant": vname, "split": "val_seen", "n_rows": 2498,
        "audit_pass": True, "checkpoint_episode": sel_ep, "checkpoint_sha256": sel_sha,
        "metrics": complete.get("metrics"), "extra_diag": complete.get("extra_diag"),
        "elapsed_sec": complete.get("elapsed_sec"), "finished_at": complete.get("finished_at"),
    })
    ic.write_json_atomic(vdir_repo / "run_meta.json", {
        "variant_key": v, "variant": vname, "selected_checkpoint": {
            "episode": sel_ep, "checkpoint_path": sel.get("checkpoint_path"), "checkpoint_sha256": sel_sha},
        "n_tasks": 2498, "split": "val_seen",
        "source_complete_path": str(vdir_srv / "complete.json"),
        "source_journal_path": str(jp), "source_journal_sha256": ic.sha256_file(jp),
        "note": "All per-task logs use required fields; full server journal retained on server; no checkpoint binary committed.",
    })
    return audit, vdir_repo


def try_stage3(v, state):
    key = f"stage3_{v}"
    if state.get(key, {}).get("done"):
        return True
    vdir_srv = RUN_ROOT / "val_seen" / v
    comp = read_json(vdir_srv / "complete.json", None)
    if not (vdir_srv / "DONE").exists() or not comp or not comp.get("audit_pass"):
        return False
    vname = ic.VARIANT_MAP[v]
    log(f"{v} stage3 ready; exporting Val-Seen artifacts and audit")
    try:
        audit, vdir_repo = export_val_artifacts(v)
    except Exception as e:
        state[key] = {"done": False, "last_try": ic.now_bjt(), "error": f"{type(e).__name__}: {e}"}
        log(f"{v} stage3 export FAILED: {type(e).__name__}: {e}")
        return False
    ok, res, out, err = call_git_push(
        f"3{v}", f"stage3{str(v).lower()}: K11-A-PPO-ABC-ClosedLoop {vname} Val-Seen full per-task logs, metrics and audit",
        [f"val_seen/ppo_{v.lower()}"],
        verify_keys=[f"val_seen/ppo_{v.lower()}/metrics.json", f"val_seen/ppo_{v.lower()}/tasks.csv.gz",
                     f"val_seen/ppo_{v.lower()}/audit.json"])
    if ok:
        state[key] = {"done": True, "time": ic.now_bjt(), "result": res, "metrics": audit["metrics"]}
        log(f"{v} stage3 pushed commit={res.get('commit') if res else None} avg_reward={audit['metrics']['avg_reward']:.6f} sr={audit['metrics']['sr']:.6f}")
        return True
    state[key] = {"done": False, "last_try": ic.now_bjt(), "error": err or out}
    log(f"{v} stage3 push FAILED: {(err or out)[-500:]}")
    return False


def run_script(name, timeout=3600):
    log(f"RUN {name}")
    r = subprocess.run([PY, "-I", str(HERE / name)], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    with open(LOG_ROOT / f"autopilot_{name}.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ic.now_bjt()} rc={r.returncode} =====\n")
        f.write(r.stdout or ""); f.write("\n--- stderr ---\n"); f.write(r.stderr or "")
    log(f"RUN {name} rc={r.returncode}")
    return r.returncode, (r.stdout or "")[-1500:], (r.stderr or "")[-1500:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args()
    for d in (RUN_ROOT, LOG_ROOT, OPS):
        d.mkdir(parents=True, exist_ok=True)
    lockf = open(OPS / "autopilot.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER ABC AUTOPILOT HOLDS LOCK", flush=True)
        return 3
    (OPS / "autopilot.pid").write_text(str(os.getpid()) + "\n")
    state = read_json(STATE_P, {}) or {}
    log(f"ABC AUTOPILOT started pid={os.getpid()}")
    # Independent heartbeat thread: long blocking git pushes / finalization runs
    # must not make the autopilot look dead to the watchdog.
    def _hb_loop():
        while True:
            try:
                ic.write_json_atomic(HB_P, {"time": ic.now_bjt(), "epoch": time.time(),
                                            "pid": os.getpid(), "stage_status": "alive"})
            except Exception:
                pass
            time.sleep(20.0)
    threading.Thread(target=_hb_loop, daemon=True).start()
    final_failures = 0
    while True:
        if (OPS / "STOP_AUTOPILOT").exists() or (ROOT / "final_status" / "finalized.json").exists():
            log("stop flag or finalized flag detected; exiting")
            break
        try:
            ic.write_json_atomic(HB_P, {"time": ic.now_bjt(), "epoch": time.time(), "pid": os.getpid(), "stage_status": "alive"})
            for v in ("A", "B", "C"):
                try_stage2(v, state)
                try_stage3(v, state)
                save_state(state)
            all_val = all((RUN_ROOT / "val_seen" / v / "DONE").exists() and
                          (read_json(RUN_ROOT / "val_seen" / v / "complete.json", {}) or {}).get("audit_pass")
                          for v in ("A", "B", "C"))
            stages_ready = all(state.get(f"stage2_{v}", {}).get("done") and state.get(f"stage3_{v}", {}).get("done")
                               for v in ("A", "B", "C"))
            if all_val and stages_ready and not state.get("final", {}).get("done"):
                if final_failures < 10:
                    state["final"] = {"status": "running", "started": ic.now_bjt()}
                    save_state(state)
                    rc1, o1, e1 = run_script("abc_analysis.py", 7200)
                    if rc1 != 0:
                        state["final"] = {"status": "analysis_failed", "time": ic.now_bjt(), "err": e1 or o1}
                        final_failures += 1; save_state(state); time.sleep(60); continue
                    rc2, o2, e2 = run_script("abc_plot.py", 3600)
                    if rc2 != 0:
                        state["final"] = {"status": "plot_failed", "time": ic.now_bjt(), "err": e2 or o2}
                        final_failures += 1; save_state(state); time.sleep(60); continue
                    rc3, o3, e3 = run_script("abc_report.py", 1800)
                    if rc3 != 0:
                        state["final"] = {"status": "report_failed", "time": ic.now_bjt(), "err": e3 or o3}
                        final_failures += 1; save_state(state); time.sleep(60); continue
                    rc4, o4, e4 = run_script("abc_finalize.py", 3600)
                    fin = read_json(ROOT / "final_status" / "finalized.json", None)
                    if rc4 == 0 and fin and fin.get("ok"):
                        state["final"] = {"status": "done", "time": ic.now_bjt(), "finalized": fin}
                        save_state(state)
                        log("FINALIZE OK; exiting autopilot")
                        break
                    state["final"] = {"status": "finalize_failed", "time": ic.now_bjt(), "err": e4 or o4, "rc": rc4}
                    final_failures += 1; save_state(state); time.sleep(60); continue
            save_state(state)
        except Exception as e:
            log(f"AUTOPILOT loop exception {type(e).__name__}: {e}")
            try:
                state["last_exception"] = {"time": ic.now_bjt(), "err": f"{type(e).__name__}: {e}"}; save_state(state)
            except Exception:
                pass
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
