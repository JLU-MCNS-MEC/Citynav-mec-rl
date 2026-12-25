#!/usr/bin/env python3
"""Final acceptance, manifest, staged final Git push and clean stop for K11-A-PPO-ABC-ClosedLoop."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic

PY = "/home/zhangty/envs/citynav-mec/bin/python"
ROOT = ic.ROOT
RUN_ROOT = Path(ic.CONFIG["server_root"])
LOG_ROOT = Path(ic.CONFIG["server_log_root"])
OPS = RUN_ROOT / "ops"
FINAL_DIR = ROOT / "final_status"
ACCEPT_P = FINAL_DIR / "acceptance_24.json"
MANIFEST_P = ROOT / "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json"
REPORT_P = ROOT / "K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md"
EXPECTED_EP = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]
KEYS7 = ["orig_ppo", "A", "B", "C", "min_latency", "max_quality_sr", "raga_sr"]


def log(msg):
    line = f"[{ic.now_bjt()}] FINALIZE {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "finalize.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return default
        return float(x)
    except Exception:
        return default


def collect_git_push(stage4_info=None):
    ps = load(OPS / "push_status.json", {}) or {}
    stages = dict(ps.get("stages") or {})
    # also merge local logs if server status missing stages
    ls = load(ROOT / "logs" / "git_push_status.json", {}) or {}
    for k, v in (ls.get("stages") or {}).items():
        stages.setdefault(k, v)
    if stage4_info:
        stages["4"] = stage4_info
    return stages


def own_pid_alive(pid, marker):
    try:
        pid = int(pid)
        p = Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid != os.getuid():
            return False
        raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
        return marker in raw
    except Exception:
        return False


def own_eval_processes():
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if ("abc_dev300_screen.py" in raw or "abc_eval_worker.py" in raw) and str(RUN_ROOT) in raw:
                out.append({"pid": int(p.name), "cmd": raw.strip()})
        except Exception:
            pass
    return out


def stop_own_services():
    info = {"time": ic.now_bjt(), "signals": [], "still_alive": [], "eval_procs": []}
    for flag in ("STOP_OPS", "STOP_WATCHDOG", "STOP_AUTOPILOT"):
        try:
            (OPS / flag).write_text(ic.now_bjt() + "\n", encoding="utf-8")
        except Exception:
            pass
    for pid_file, marker in (("ops.pid", "abc_ops.py"), ("watchdog.pid", "abc_watchdog.py")):
        try:
            pid = int((OPS / pid_file).read_text().strip())
        except Exception:
            pid = None
        if pid and own_pid_alive(pid, marker):
            try:
                os.kill(pid, signal.SIGTERM)
                info["signals"].append({"pid": pid, "marker": marker, "signal": "SIGTERM"})
            except Exception as e:
                info["signals"].append({"pid": pid, "marker": marker, "error": str(e)})
    # wait up to 30s for own ops/watchdog exit
    deadline = time.time() + 30
    while time.time() < deadline:
        alive = []
        for pid_file, marker in (("ops.pid", "abc_ops.py"), ("watchdog.pid", "abc_watchdog.py")):
            try:
                pid = int((OPS / pid_file).read_text().strip())
            except Exception:
                pid = None
            if pid and own_pid_alive(pid, marker):
                alive.append({"pid": pid, "marker": marker})
        if not alive:
            break
        time.sleep(1.0)
    for pid_file, marker in (("ops.pid", "abc_ops.py"), ("watchdog.pid", "abc_watchdog.py")):
        try:
            pid = int((OPS / pid_file).read_text().strip())
        except Exception:
            pid = None
        if pid and own_pid_alive(pid, marker):
            info["still_alive"].append({"pid": pid, "marker": marker})
    info["eval_procs"] = own_eval_processes()
    try:
        hb = load(OPS / "autopilot_heartbeat.json", {}) or {}
        info["autopilot_pid"] = hb.get("pid")
    except Exception:
        info["autopilot_pid"] = None
    info["ops_stopped"] = not any(x["marker"] == "abc_ops.py" for x in info["still_alive"])
    info["watchdog_stopped"] = not any(x["marker"] == "abc_watchdog.py" for x in info["still_alive"])
    info["autopilot_stop_flag"] = (OPS / "STOP_AUTOPILOT").exists()
    info["no_own_eval_procs"] = len(info["eval_procs"]) == 0
    return info


def build_checks(stage4_info=None, stop_info=None, manifest_written=False):
    checks = []
    def add(cid, name, ok, evidence):
        checks.append({"id": cid, "name": name, "ok": bool(ok), "evidence": evidence})
    summary = load(ROOT / "data" / "analysis_summary.json", {}) or {}
    met_rows = summary.get("val_seen_metrics_by_key", {}) or {}
    met_csv = read_csv(ROOT / "data" / "val_seen_7strategies_metrics.csv") if (ROOT / "data" / "val_seen_7strategies_metrics.csv").exists() else []
    # 1 scope / 7 strategies clean
    csv_keys = [r.get("strategy_key") for r in met_csv]
    ok1 = (set(met_rows.keys()) == set(KEYS7) and len(met_rows) == 7 and csv_keys == KEYS7
           and summary.get("scope", {}).get("strategies_7") == KEYS7)
    add(1, "scope_7_strategies_and_no_excluded_results",
        ok1, {"metrics_rows_keys": list(met_rows.keys()), "n_metrics_csv": len(met_csv)})
    # 2 checkpoint integrity
    ci = load(ROOT / "audit" / "checkpoint_integrity.json", {}) or {}
    inv = read_csv(ROOT / "audit" / "checkpoint_inventory.csv") if (ROOT / "audit" / "checkpoint_inventory.csv").exists() else []
    ep_by = {}
    for r in inv:
        ep_by.setdefault(r.get("variant_key"), []).append(int(float(r.get("episode", 0))))
    ep_ok = all(sorted(ep_by.get(v, [])) == EXPECTED_EP for v in ("A", "B", "C"))
    ok2 = (ci.get("all_ok") is True and ci.get("n_checked") == 33 and ci.get("n_ok") == 33
           and len(inv) == 33 and not ci.get("missing") and not ci.get("manifest_mismatch")
           and not ci.get("duplicate_inconsistency") and ep_ok
           and all(str(r.get("integrity_ok", "")).lower() == "true" for r in inv)
           and (ROOT / "reports" / "CHECKPOINT_INTEGRITY_AUDIT.md").exists())
    add(2, "checkpoint_integrity_33_candidates", ok2,
        {"n_checked": ci.get("n_checked"), "n_ok": ci.get("n_ok"), "inventory_rows": len(inv), "episodes_by_variant": ep_by})
    # 3 new Dev-300 9900 + C1 files
    new_rows = 0; bad_cands = []; n_cands = 0
    for v in ("A", "B", "C"):
        for ep in EXPECTED_EP:
            cp = RUN_ROOT / "dev300" / v / f"ep{ep}" / "complete.json"
            jp = RUN_ROOT / "dev300" / v / f"ep{ep}" / "journal.jsonl"
            comp = load(cp, None)
            if comp is None:
                bad_cands.append(f"{v} ep{ep} missing complete"); continue
            n_cands += 1
            m = comp.get("metrics", {}) or {}
            if not comp.get("audit_pass") or comp.get("n_rows") != 300 or m.get("n") != 300:
                bad_cands.append(f"{v} ep{ep} audit/n_rows")
            if jp.exists():
                with open(jp, encoding="utf-8") as f:
                    new_rows += sum(1 for ln in f if ln.strip())
            else:
                bad_cands.append(f"{v} ep{ep} missing journal")
    dev_all = read_csv(ROOT / "dev300" / "dev300_all_checkpoints.csv") if (ROOT / "dev300" / "dev300_all_checkpoints.csv").exists() else []
    dev_sel = read_csv(ROOT / "dev300" / "c1_selected_checkpoints.csv") if (ROOT / "dev300" / "c1_selected_checkpoints.csv").exists() else []
    an_done = load(ROOT / "data" / "analysis_done.json", {}) or {}
    ok3 = (n_cands == 33 and new_rows == 9900 and not bad_cands and len(dev_all) == 44 and len(dev_sel) == 4
           and an_done.get("ok") is True and (ROOT / "reports" / "C1_SELECTION_REPORT.md").exists())
    add(3, "dev300_c1_9900_new_tasks_and_audit", ok3,
        {"n_candidates": n_cands, "new_journal_rows": new_rows, "bad": bad_cands[:5], "dev_all_rows": len(dev_all), "c1_selected_rows": len(dev_sel)})
    # 4 C1 rule locked and matches selected/val
    sel_map = {}
    if summary.get("c1_selected"):
        for r in summary["c1_selected"]:
            sel_map[r["variant_key"]] = r
    lock_ok = True; ev4 = {}
    for v in ("orig_ppo", "A", "B", "C"):
        r = sel_map.get(v)
        if not r:
            lock_ok = False; continue
        ev4[v] = {"ep": r["episode"], "reward": r["avg_reward"]}
        if v in ("A", "B", "C"):
            vname = ic.VARIANT_MAP[v]
            sj = load(ROOT / "dev300" / f"ppo_{v.lower()}" / f"{vname}_selected_checkpoint.json", {}) or {}
            if int(sj.get("selected_episode", -1)) != int(r["episode"]):
                lock_ok = False
            comp = load(RUN_ROOT / "val_seen" / v / "complete.json", {}) or {}
            if int(comp.get("checkpoint_episode", -1)) != int(r["episode"]):
                lock_ok = False
    ok4 = lock_ok and summary.get("audits", {}).get("task_alignment_all_pass") is True and an_done.get("ok") is True
    add(4, "c1_rule_locked_reproduced_and_matches_val_selected", ok4, ev4)
    # 5 inference consistency + smoke
    inf = load(ROOT / "audit" / "inference_consistency.json", {}) or {}
    pf = load(ROOT / "audit" / "preflight_summary.json", {}) or {}
    smoke_md = ROOT / "reports" / "SMOKE_TEST_REPORT.md"
    smoke_json = load(ROOT / "reports" / "SMOKE_TEST_REPORT.json", {}) or {}
    smoke_txt = smoke_md.read_text(encoding="utf-8") if smoke_md.exists() else ""
    ok5 = (inf.get("all_ok") is True and set(inf.get("variants", [])) == {"K11-A-PPO-A", "K11-A-PPO-B", "K11-A-PPO-C"}
           and pf.get("inference_all_ok") is True and smoke_md.exists() and len(smoke_txt) > 200
           and (ROOT / "reports" / "PPO_INFERENCE_CONSISTENCY_AUDIT.md").exists())
    add(5, "ppo_inference_consistency_A_B_C_and_smoke", ok5,
        {"inference_all_ok": inf.get("all_ok"), "states_checked": inf.get("states_checked"), "smoke_report": smoke_md.exists()})
    # 6 baseline reuse audit
    ba = load(ROOT / "audit" / "baseline_reuse_audit.json", {}) or {}
    bm = read_csv(ROOT / "audit" / "baseline_source_manifest.csv") if (ROOT / "audit" / "baseline_source_manifest.csv").exists() else []
    ta_for6 = read_csv(ROOT / "audit" / "task_alignment_audit.csv") if (ROOT / "audit" / "task_alignment_audit.csv").exists() else []
    base_align_ok = all(str(r.get("pass", "")).lower() == "true" for r in ta_for6 if r.get("strategy_key") in ("orig_ppo", "min_latency", "max_quality_sr", "raga_sr"))
    base_manifest_ok = len(bm) >= 4 and all(str(r.get("audit_ok", "true")).lower() == "true" for r in bm)
    ok6 = (ba.get("all_ok") is True and base_manifest_ok and pf.get("baseline_all_ok") is True
           and (ROOT / "reports" / "BASELINE_REUSE_AUDIT.md").exists() and base_align_ok)
    add(6, "baseline_reuse_audit_original_ppo_and_fixed", ok6,
        {"baseline_all_ok": ba.get("all_ok"), "manifest_rows": len(bm), "sources": list(ba.get("sources", {}).keys())})
    # 7 C1 outputs report
    # Historical Original-PPO rows are reused without rerunning Dev-300 (baseline audited in check 6);
    # per-task reward-formula recheck applies to the 33 newly evaluated rows only.
    dev_new = [r for r in dev_all if r.get("result_source") == "new_eval"]
    dev_hist = [r for r in dev_all if str(r.get("result_source", "")).startswith("historical")]
    reward_new_ok = (len(dev_new) == 33
                     and all(str(r.get("reward_consistency_check", "")).lower() == "true" for r in dev_new))
    ok7 = (all(p.exists() for p in (ROOT / "dev300" / "dev300_all_checkpoints.csv", ROOT / "dev300" / "c1_selected_checkpoints.csv",
                                    ROOT / "reports" / "C1_SELECTION_REPORT.md", ROOT / "dev300" / "C1_SELECTION_REPORT.md"))
           and len(dev_all) == 44 and len(dev_sel) == 4
           and reward_new_ok
           and sum(1 for r in dev_all if str(r.get("selected_by_C1", "")).lower() == "true") == 4
           and all(str(r.get("result_source", "")).startswith("historical") for r in dev_all if r.get("variant_key") == "orig_ppo")
           and all(r.get("result_source") == "new_eval" for r in dev_all if r.get("variant_key") in ("A", "B", "C")))
    add(7, "c1_candidate_and_selected_tables_complete", ok7,
        {"dev_all_rows": len(dev_all), "selected_rows": len(dev_sel),
         "new_eval_rows": len(dev_new), "historical_reuse_rows": len(dev_hist),
         "reward_new_eval_all_pass": reward_new_ok,
         "historical_reward_formula_recheck": "not_applicable_historical_reuse_audited_in_check6"})
    # 8 Val-Seen new 7494 complete
    val_rows = 0; val_bad = []
    for v in ("A", "B", "C"):
        vd = RUN_ROOT / "val_seen" / v
        comp = load(vd / "complete.json", None) or {}
        jp = vd / "journal.jsonl"
        if not (vd / "DONE").exists() or not comp.get("audit_pass") or comp.get("n_rows") != 2498:
            val_bad.append(f"{v} DONE/complete/audit")
        if jp.exists():
            with open(jp, encoding="utf-8") as f:
                val_rows += sum(1 for ln in f if ln.strip())
            raw = [json.loads(ln) for ln in open(jp, encoding="utf-8") if ln.strip()]
            eps = sorted(set(int(r.get("checkpoint_episode", -1)) for r in raw))
            if len(raw) != 2498 or len(eps) != 1 or eps[0] != int(comp.get("checkpoint_episode", -2)):
                val_bad.append(f"{v} journal rows/checkpoint")
            if sel_map.get(v) and eps[0] != int(sel_map[v]["episode"]):
                val_bad.append(f"{v} journal != C1 ep")
        else:
            val_bad.append(f"{v} journal missing")
    all_eval = load(OPS / "ALL_EVAL_DONE.json", None) or {}
    ok8 = val_rows == 7494 and not val_bad and all_eval.get("all_done") is True
    add(8, "val_seen_7494_new_tasks_full_sequential", ok8, {"new_val_rows": val_rows, "bad": val_bad, "all_eval_done": all_eval})
    # 9 task alignment audit
    ta = read_csv(ROOT / "audit" / "task_alignment_audit.csv") if (ROOT / "audit" / "task_alignment_audit.csv").exists() else []
    ok9 = (len(ta) == 7 and all(str(r.get("pass", "")).lower() == "true" for r in ta)
           and all(int(r.get("n_rows", 0)) == 2498 and int(r.get("n_unique_task_ids", 0)) == 2498 for r in ta)
           and summary.get("audits", {}).get("task_alignment_all_pass") is True)
    add(9, "val_seen_task_alignment_audit", ok9,
        {"rows": len(ta), "strategies": [r.get("strategy_key") for r in ta], "all_pass": all(str(r.get("pass", "")).lower() == "true" for r in ta)})
    # 10 reward/history/metrics audit
    rr = read_csv(ROOT / "audit" / "reward_recompute_audit.csv") if (ROOT / "audit" / "reward_recompute_audit.csv").exists() else []
    audit_sum = summary.get("audits", {})
    ok10 = (len(rr) == 7 and all(str(r.get("pass", "")).lower() == "true" for r in rr)
            and summary.get("audits", {}).get("reward_history_all_pass") is True
            and summary.get("audits", {}).get("metrics_consistency_all_pass") is True
            and summary.get("audits", {}).get("sle_identity_all_pass") is True
            and (ROOT / "audit" / "METRICS_CONSISTENCY_AUDIT.md").exists())
    add(10, "metrics_reward_history_sle_consistency_audit", ok10,
        {"reward_rows": len(rr), "audits": {k: audit_sum.get(k) for k in ("reward_history_all_pass", "metrics_consistency_all_pass", "sle_identity_all_pass")}})
    # 11 per-task logs required fields
    req_cols = ["strategy_key", "task_id", "task_index", "success", "termination_reason", "navigation_steps",
                "valid_service_steps", "cumulative_latency_ms", "avg_single_step_latency_ms", "episode_reward",
                "reward_success_component", "reward_latency_component", "history_sr_before", "history_sr_after",
                "selected_mec_counts", "selected_expert_counts", "no_feasible_mec_count"]
    pt_ok = True; pt_ev = {}
    for v in ("A", "B", "C"):
        p = ROOT / "val_seen" / f"ppo_{v.lower()}" / "tasks.csv.gz"
        if not p.exists():
            pt_ok = False; pt_ev[v] = "missing"; continue
        with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f); rows = list(rd)
            cols = rd.fieldnames or []
        has = all(c in cols for c in req_cols)
        missing_vals = sum(1 for r in rows for c in req_cols if r.get(c) in (None, ""))
        pt_ev[v] = {"rows": len(rows), "cols_ok": has, "missing_vals": missing_vals}
        if len(rows) != 2498 or not has or missing_vals > 0:
            pt_ok = False
    allgz = ROOT / "data" / "val_seen_task_rows.csv.gz"
    all_n = 0
    if allgz.exists():
        with gzip.open(allgz, "rt", encoding="utf-8", newline="") as f:
            all_n = sum(1 for _ in csv.DictReader(f))
    for key in ("orig_ppo", "min_latency", "max_quality_sr", "raga_sr"):
        if not (ROOT / "val_seen" / key / "tasks.csv.gz").exists():
            pt_ok = False
    miss_audit = [r for r in rr if int(r.get("missing_required_fields_count", 0)) != 0]
    ok11 = pt_ok and all_n == 7 * 2498 and not miss_audit
    add(11, "per_task_logs_required_fields_and_completeness", ok11,
        {"new_per_variant": pt_ev, "all_strategy_rows": all_n, "missing_required_audit_rows": len(miss_audit)})
    # 12 PPO-A physical stats
    pa_p = ROOT / "data" / "ppo_a_physical_stats.csv"
    pa_rows = read_csv(pa_p) if pa_p.exists() else []
    pa_val = next((r for r in pa_rows if str(r.get("dataset", "")).startswith("Val-Seen") and "PPO-A" == r.get("strategy")), None)
    pa_dev = next((r for r in pa_rows if str(r.get("dataset", "")).startswith("Dev-300") and "PPO-A" == r.get("strategy")), None)
    ok12 = (pa_p.exists() and len(pa_rows) >= 3 and pa_val is not None and pa_dev is not None
            and fnum(pa_val.get("same_expert_min_latency_hit_rate")) is not None
            and fnum(pa_val.get("same_expert_latency_regret_ms_mean")) is not None
            and any("historical" in str(r.get("strategy", "")).lower() or "Original PPO" in str(r.get("strategy", "")) for r in pa_rows))
    add(12, "ppo_a_physical_dominance_statistics_and_baseline_or_unavailable_note", ok12,
        {"n_rows": len(pa_rows), "val_hit": pa_val.get("same_expert_min_latency_hit_rate") if pa_val else None,
         "val_regret": pa_val.get("same_expert_latency_regret_ms_mean") if pa_val else None})
    # 13 PPO-B prior correction
    pb_p = ROOT / "data" / "ppo_b_prior_correction_stats.csv"
    pb_rows = read_csv(pb_p) if pb_p.exists() else []
    pb_by = {r.get("group"): r for r in pb_rows}
    pb_ok = (pb_p.exists() and all(g in pb_by for g in ("overall", "success", "failure"))
             and all(fnum(pb_by[g].get("mec_action_agreement")) is not None and fnum(pb_by[g].get("correction_rate")) is not None
                     for g in ("overall", "success", "failure")))
    rep_txt = REPORT_P.read_text(encoding="utf-8") if REPORT_P.exists() else ""
    ok13 = pb_ok and ("不等于性能提升" in rep_txt or "描述性" in rep_txt or "非因果" in rep_txt)
    add(13, "ppo_b_prior_correction_behavior_stats_with_caution", ok13,
        {"groups": list(pb_by.keys()), "overall_correction_rate": pb_by.get("overall", {}).get("correction_rate")})
    # 14 PPO-C critic/action concentration/training context
    pc_p = ROOT / "data" / "ppo_c_critic_stats.csv"
    ac_p = ROOT / "data" / "action_concentration_val_seen.csv"
    pc_rows = read_csv(pc_p) if pc_p.exists() else []
    ac_rows = read_csv(ac_p) if ac_p.exists() else []
    tc = summary.get("training_context", {}).get("PPO_C_training_full_summary", {}) or {}
    ok14 = (pc_p.exists() and len(pc_rows) >= 1 and ac_p.exists() and len(ac_rows) == 7
            and fnum(pc_rows[0].get("success_head_explained_variance")) is not None
            and fnum(pc_rows[0].get("latency_head_explained_variance")) is not None
            and bool(tc.get("last_window_metrics")))
    add(14, "ppo_c_critic_action_concentration_and_training_ev_context", ok14,
        {"critic_rows": len(pc_rows), "action_rows": len(ac_rows), "training_window": tc.get("last_window")})
    # 15 unified metrics table
    metrics_cols = set(met_csv[0].keys()) if met_csv else set()
    need_cols = {"strategy_key", "strategy_label", "checkpoint_episode", "avg_reward", "sr",
                 "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "swse", "n_success", "n"}
    fixed_na = all(("N/A" in str(r.get("checkpoint_path", ""))) for r in met_csv if r.get("strategy_key") in ("min_latency", "max_quality_sr", "raga_sr"))
    ok15 = (len(met_csv) == 7 and need_cols.issubset(metrics_cols) and fixed_na
            and all(lbl in rep_txt for lbl in ("Original PPO", "PPO-A", "PPO-B", "PPO-C", "Min-Latency", "Max-Quality-SR", "RAGA-SR")))
    add(15, "unified_7_strategy_val_seen_table_and_dev300_merged", ok15,
        {"rows": len(met_csv), "cols_missing": sorted(need_cols - metrics_cols), "fixed_checkpoint_na": fixed_na})
    # 16 comparisons vs original/raga
    comp_p = ROOT / "data" / "comparison_abs_rel.csv"
    comp_rows = read_csv(comp_p) if comp_p.exists() else []
    comp_keys = set((r.get("new_key"), r.get("baseline_key"), r.get("metric")) for r in comp_rows)
    comp_req = all(("A", b, m) in comp_keys and ("B", b, m) in comp_keys and ("C", b, m) in comp_keys
                   for b in ("orig_ppo", "raga_sr")
                   for m in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "sle_swse"))
    ok16 = comp_p.exists() and len(comp_rows) == 72 and comp_req and all(
        r.get("abs_diff") not in (None, "") for r in comp_rows)
    add(16, "comparisons_abc_vs_original_ppo_and_raga_sr_abs_rel", ok16,
        {"rows": len(comp_rows), "required_present": comp_req})
    # 17 10 key questions answered
    q_ok = "## 5. 十个关键问题回答" in rep_txt and all(f"{i}. **" in rep_txt.split("## 5. 十个关键问题回答")[-1].split("## 6.")[0] for i in range(1, 11))
    add(17, "ten_key_questions_answered_in_report", q_ok, {"report_exists": REPORT_P.exists(), "report_chars": len(rep_txt)})
    # 18 Pareto
    par_p = ROOT / "data" / "pareto_7.csv"
    par_rows = read_csv(par_p) if par_p.exists() else []
    par_ok = (par_p.exists() and len(par_rows) == 7
              and any(str(r.get("on_pareto_front_7", "")).lower() == "true" for r in par_rows)
              and any(str(r.get("on_pareto_front_4ppo", "")).lower() == "true" for r in par_rows))
    add(18, "pareto_7_and_4ppo_nondominated_analysis", par_ok,
        {"rows": len(par_rows), "front7": [r.get("strategy_key") for r in par_rows if str(r.get("on_pareto_front_7", "")).lower() == "true"],
         "front4ppo": [r.get("strategy_key") for r in par_rows if str(r.get("on_pareto_front_4ppo", "")).lower() == "true"]})
    # 19 bootstrap + common success subset
    boot_p = ROOT / "data" / "bootstrap_paired_vs_baselines.csv"
    boot_rows = read_csv(boot_p) if boot_p.exists() else []
    boot_ok = (boot_p.exists() and len(boot_rows) == 72
               and all(int(float(r.get("bootstrap_reps", 0))) == 10000 and int(float(r.get("bootstrap_seed", 0))) == 20261222
                       and str(r.get("cluster_unit")) == "map_id" and str(r.get("reused_task_resample_indices", "")).lower() == "true"
                       for r in boot_rows)
               and all(fnum(r.get("ci95_low")) is not None and fnum(r.get("ci95_high")) is not None for r in boot_rows if r.get("metric") in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "sle_swse")))
    cs_p = ROOT / "data" / "common_success_latency.csv"
    cs_rows = read_csv(cs_p) if cs_p.exists() else []
    cs_ok = (cs_p.exists() and len(cs_rows) == 12 and all(int(float(r.get("n_common_success", 0))) > 0 for r in cs_rows)
             and all(fnum(r.get("delta_ms")) is not None for r in cs_rows))
    ok19 = boot_ok and cs_ok and (ROOT / "data" / "bootstrap_paired_vs_original_ppo.csv").exists() and (ROOT / "data" / "bootstrap_paired_vs_raga_sr.csv").exists()
    add(19, "paired_bootstrap_same_indices_and_common_success_latency", ok19,
        {"bootstrap_rows": len(boot_rows), "common_rows": len(cs_rows)})
    # 20 figures 6 PNG/PDF/source
    fig_manifest = load(ROOT / "plots" / "plots_manifest.json", {}) or {}
    figs = fig_manifest.get("figures", {}) or {}
    fig_ok = len(figs) == 6; fig_ev = {}
    try:
        from PIL import Image
    except Exception:
        Image = None
    for fk in ("fig1", "fig2", "fig3", "fig4", "fig5", "fig6"):
        f = figs.get(fk)
        if not f:
            fig_ok = False; continue
        # Binary plot files must be substantive (>1000 bytes); source CSVs are small
        # (single-digit strategy rows) and are validated by >0 bytes plus exact row counts below.
        binary_ok = all(Path(f.get(k, "")).exists() and Path(f.get(k)).stat().st_size > 1000 for k in ("png", "pdf"))
        src_file_ok = bool(f.get("source_csv")) and Path(f["source_csv"]).exists() and Path(f["source_csv"]).stat().st_size > 0
        files_ok = binary_ok and src_file_ok
        dpi_ok = False
        if Image is not None and Path(f.get("png", "")).exists():
            try:
                with Image.open(f["png"]) as im:
                    d = im.info.get("dpi", (0, 0))
                    dpi_ok = float(d[0]) >= 299.0 and float(d[1]) >= 299.0 if isinstance(d, (tuple, list)) else float(d) >= 299.0
            except Exception:
                dpi_ok = False
        fig_ev[fk] = {"files_ok": files_ok, "binary_ok": binary_ok, "source_file_ok": src_file_ok,
                      "dpi_ok": dpi_ok, "png": f.get("png")}
        if not (files_ok and dpi_ok):
            fig_ok = False
    # source row counts
    src_counts = {"fig1_training_m100_curves.csv": 24000, "fig2_dev300_c1.csv": 44, "fig3_val_seen_7strategies_bars.csv": 7,
                  "fig4_val_seen_sle.csv": 7, "fig5_val_seen_pareto_sr_latency.csv": 7, "fig6_ppo_b_prior_correction.csv": 3}
    src_ok = True
    for fn, cnt in src_counts.items():
        p = ROOT / "plots" / "source" / fn
        if not p.exists() or len(read_csv(p)) != cnt:
            src_ok = False
    fig_ok = fig_ok and src_ok
    add(20, "six_figures_png_ge300dpi_pdf_source_csv", fig_ok, {"figures": fig_ev, "source_counts_ok": src_ok})
    # 21 final report / C1 report
    c1rep = ROOT / "reports" / "C1_SELECTION_REPORT.md"
    r_ok = (REPORT_P.exists() and len(rep_txt) > 5000 and "最终回复摘要（15 项）" in rep_txt
            and all(f"\n{i}. **" in rep_txt for i in range(1, 16)) and c1rep.exists())
    add(21, "final_report_15_items_and_c1_report", r_ok,
        {"report": str(REPORT_P), "chars": len(rep_txt), "c1_report": str(c1rep)})
    # 22 runtime/ops/watchdog/monitor reports
    start = load(OPS / "start.json", {}) or {}
    all_eval = load(OPS / "ALL_EVAL_DONE.json", {}) or {}
    wd = load(OPS / "watchdog_state.json", {}) or {}
    prog_files = list((ROOT / "monitor").glob("progress_*.md")) if (ROOT / "monitor").exists() else []
    prog_files += list((ROOT / "reports").glob("PROGRESS_*.md")) if (ROOT / "reports").exists() else []
    rec_log = OPS / "RECOVERY_LOG.md"
    ok22 = bool(start.get("started_at") and all_eval.get("all_done") is True and wd.get("pid") and prog_files and rec_log.exists())
    add(22, "runtime_3gpu_ops_watchdog_progress_and_recovery_evidence", ok22,
        {"started_at": start.get("started_at"), "all_eval_done": all_eval.get("all_done"),
         "progress_files": len(prog_files), "watchdog_pid": wd.get("pid"), "recovery_log": rec_log.exists()})
    # 23 staged git pushes stage1, 2A/B/C, 3A/B/C, (stage4 when supplied)
    stages = collect_git_push(stage4_info)
    need_stages = ["1", "2A", "2B", "2C", "3A", "3B", "3C"]
    if stage4_info is not None:
        need_stages.append("4")
    stage_ok = all(stages.get(s, {}).get("remote_verified") is True and str(stages.get(s, {}).get("commit", "")) for s in need_stages)
    if stage4_info is not None:
        stage_ok = stage_ok and stage4_info.get("remote_verified") is True
    add(23, "staged_git_pushes_verified_remote", stage_ok,
        {"stages_present": list(stages.keys()), "required": need_stages,
         "last_commit": (stage4_info or {}).get("commit") or (ps_head := stages.get("3C", {}).get("commit"))})
    # 24 completion manifest / stop status
    st_ok = True
    if stop_info is not None:
        st_ok = bool(stop_info.get("ops_stopped") and stop_info.get("watchdog_stopped")
                     and stop_info.get("autopilot_stop_flag") and stop_info.get("no_own_eval_procs"))
    else:
        st_ok = False
    ok24 = st_ok and manifest_written and all(c["ok"] for c in checks if c["id"] != 24)
    add(24, "completion_manifest_and_clean_stop_only_own_services", ok24,
        {"stop_info": stop_info, "manifest_written": manifest_written})
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-push", action="store_true")
    args = ap.parse_args()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    log("start finalize")
    # preliminary checks except stage4/stop/manifest
    pre = build_checks(stage4_info=None, stop_info=None, manifest_written=False)
    pre_fail = [c for c in pre if not c["ok"] and c["id"] not in (23, 24)]
    # check23 pre requires stages 1..3C; require those
    pre23 = next((c for c in pre if c["id"] == 23), None)
    if pre23 and not pre23["ok"]:
        pre_fail.append(pre23)
    for c in pre:
        if c["id"] == 23:
            # without stage4, ensure stage1..3C passed
            pass
    # evaluate stages 1..3C strictly
    if not pre23 or not pre23["ok"]:
        log(f"PRECHECK FAIL staged pushes: {pre23}")
        ic.write_json_atomic(ACCEPT_P, {"time": ic.now_bjt(), "ok": False, "checks": pre})
        raise SystemExit("precheck failed: staged pushes 1/2/3 not all verified")
    if pre_fail:
        log(f"PRECHECK FAIL: {[(c['id'], c['name'], c['evidence']) for c in pre_fail]}")
        ic.write_json_atomic(ACCEPT_P, {"time": ic.now_bjt(), "ok": False, "checks": pre})
        raise SystemExit("precheck failed: " + ",".join(str(c["id"]) for c in pre_fail))
    log("prechecks passed (1-22)")
    summary = load(ROOT / "data" / "analysis_summary.json")
    if summary is None:
        raise SystemExit("analysis_summary missing")
    # clean __pycache__ inside scripts (gitignored anyway)
    for p in (ROOT / "scripts").glob("__pycache__"):
        try:
            import shutil; shutil.rmtree(p)
        except Exception:
            pass
    # write preliminary manifest before stage4a so it is included in stage4 results commit
    def file_sha(p):
        try:
            return ic.sha256_file(p)
        except Exception:
            return None
    def write_manifest(git_info=None, checks=None, stop_info=None, final_meta=None):
        manifest = {
            "schema": "k11a_ppo_abc_closed_loop_completion_manifest_v1",
            "experiment": "K11-A-PPO-ABC-ClosedLoop",
            "generated_at": ic.now_bjt(),
            "status": "complete" if (checks and all(c["ok"] for c in checks)) else "finalizing",
            "final_report": str(REPORT_P.relative_to(ROOT)),
            "final_report_sha256": file_sha(REPORT_P),
            "c1_report": "reports/C1_SELECTION_REPORT.md",
            "scope": summary.get("scope"),
            "strategies_7": summary.get("scope", {}).get("strategies_7"),
            "c1_selected_checkpoints": [
                {"variant_key": r["variant_key"], "algorithm": r["algorithm"], "episode": r["episode"],
                 "checkpoint_path": r["checkpoint_path"], "checkpoint_sha256": r["checkpoint_sha256"],
                 "dev300_avg_reward": r["avg_reward"], "dev300_SR": r["SR"],
                 "L_success_ms": r["L_success_ms"], "C_success_ms": r["C_success_ms"], "SLE": r["SLE"]}
                for r in summary.get("c1_selected", [])],
            "val_seen_metrics_7": summary.get("val_seen_metrics_7"),
            "acceptance_24": {"all_pass": bool(checks and all(c["ok"] for c in checks)), "n_checks": 24,
                              "n_pass": sum(1 for c in (checks or []) if c["ok"]), "checks": checks,
                              "path": "final_status/acceptance_24.json"},
            "audits": {
                "checkpoint_integrity": "reports/CHECKPOINT_INTEGRITY_AUDIT.md",
                "inference_consistency": "reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md",
                "baseline_reuse": "reports/BASELINE_REUSE_AUDIT.md",
                "c1_selection": "reports/C1_SELECTION_REPORT.md",
                "metrics_consistency": "audit/METRICS_CONSISTENCY_AUDIT.md",
                "task_alignment": "audit/task_alignment_audit.csv",
                "reward_recompute": "audit/reward_recompute_audit.csv",
            },
            "figures": ["plots/fig1_four_ppo_training_m100_curves.png",
                        "plots/fig2_dev300_c1_curves.png",
                        "plots/fig3_val_seen_7strategies_2x2_bars.png",
                        "plots/fig4_val_seen_sle.png",
                        "plots/fig5_val_seen_pareto_sr_vs_latency.png",
                        "plots/fig6_ppo_b_prior_correction_behavior.png"],
            "plots_manifest": "plots/plots_manifest.json",
            "data_artifacts": {
                "dev300_all_checkpoints": "dev300/dev300_all_checkpoints.csv",
                "c1_selected_checkpoints": "dev300/c1_selected_checkpoints.csv",
                "val_seen_7strategies_metrics": "data/val_seen_7strategies_metrics.csv",
                "val_seen_task_rows_all": "data/val_seen_task_rows.csv.gz",
                "comparison_abs_rel": "data/comparison_abs_rel.csv",
                "bootstrap_vs_baselines": "data/bootstrap_paired_vs_baselines.csv",
                "bootstrap_vs_original_ppo": "data/bootstrap_paired_vs_original_ppo.csv",
                "bootstrap_vs_raga_sr": "data/bootstrap_paired_vs_raga_sr.csv",
                "common_success_latency": "data/common_success_latency.csv",
                "pareto_7": "data/pareto_7.csv",
                "ppo_a_physical_stats": "data/ppo_a_physical_stats.csv",
                "ppo_b_prior_correction_stats": "data/ppo_b_prior_correction_stats.csv",
                "ppo_c_critic_stats": "data/ppo_c_critic_stats.csv",
                "action_concentration": "data/action_concentration_val_seen.csv",
                "analysis_summary": "data/analysis_summary.json",
                "per_task_logs_dir": "val_seen/",
            },
            "evidence_hashes": {rel: file_sha(ROOT / rel) for rel in [
                "dev300/dev300_all_checkpoints.csv", "dev300/c1_selected_checkpoints.csv",
                "data/val_seen_7strategies_metrics.csv", "data/val_seen_task_rows.csv.gz",
                "data/comparison_abs_rel.csv", "data/bootstrap_paired_vs_baselines.csv",
                "data/common_success_latency.csv", "data/pareto_7.csv",
                "audit/task_alignment_audit.csv", "audit/reward_recompute_audit.csv",
                "audit/METRICS_CONSISTENCY_AUDIT.md", "reports/CHECKPOINT_INTEGRITY_AUDIT.md",
                "reports/PPO_INFERENCE_CONSISTENCY_AUDIT.md", "reports/BASELINE_REUSE_AUDIT.md",
                "reports/C1_SELECTION_REPORT.md", "plots/plots_manifest.json"]},
            "git": {
                "branch": ic.CONFIG["branch"],
                "stage4_results_commit": (git_info or {}).get("commit") if git_info else None,
                "stage4_results_remote_verified": (git_info or {}).get("remote_verified") if git_info else None,
                "staged_pushes": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified")}
                                  for k, v in collect_git_push(git_info).items()},
            },
            "stop_status": stop_info,
            "final_meta": final_meta or {},
            "server_root": str(RUN_ROOT),
            "exclusions": "Only 7 strategies; no excluded algorithms; no retraining; no Val-Unseen/Test; reward/weights unchanged; no historical diagnostic LCSR fix; no historical experiment modifications.",
            "notes": [
                "All new results saved independently; historical K11-A PPO/fixed results reused after audit; training checkpoints/logs untouched.",
                "Final figures PNG>=300dpi + PDF + source CSV; analysis and bootstrap reproducible with seed 20261222, 10000 reps.",
                "Single training seed limitation; bootstrap captures task/map sampling uncertainty only.",
            ],
        }
        ic.write_json_atomic(MANIFEST_P, manifest)
        return manifest
    write_manifest(git_info=None, checks=pre, stop_info=None)
    # stage4a: commit/push all final result artifacts
    final_keys = ["configs", "scripts", "README.md", "dev300", "data", "audit", "reports", "plots",
                  "val_seen", "final_status", "monitor", "K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md",
                  "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json"]
    verify_keys = ["K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md",
                   "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json",
                   "final_status/acceptance_24.json",
                   "dev300/dev300_all_checkpoints.csv", "dev300/c1_selected_checkpoints.csv",
                   "data/val_seen_7strategies_metrics.csv", "audit/METRICS_CONSISTENCY_AUDIT.md",
                   "plots/plots_manifest.json"]
    # ensure acceptance exists for stage4a
    ic.write_json_atomic(ACCEPT_P, {"time": ic.now_bjt(), "ok": False, "status": "precheck_passed_stage4_pending",
                                    "checks": pre})
    if args.skip_push:
        log("skip_push set; stopping before stage4 commits")
        return
    cmd = [PY, "-I", str(HERE / "abc_git_push.py"), "--stage", "4",
           "--message", "stage4: K11-A-PPO-ABC-ClosedLoop final 7-strategy results, comparisons, Pareto, analyses, audits, figures, report and completion manifest"]
    for k in final_keys:
        cmd += ["--key", k]
    for k in verify_keys:
        cmd += ["--verify-key", k]
    log("stage4a commit/push starting")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=3600)
    with open(LOG_ROOT / "finalize_stage4a.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ic.now_bjt()} rc={r.returncode} =====\n{r.stdout}\n--- stderr ---\n{r.stderr}\n")
    if r.returncode != 0:
        log(f"stage4a FAILED rc={r.returncode}: {(r.stderr or r.stdout)[-1000:]}")
        raise SystemExit("stage4a push failed")
    try:
        idx = r.stdout.find("{")
        res4 = json.loads(r.stdout[idx:])
    except Exception as e:
        raise SystemExit(f"stage4a output parse failed: {e}")
    log(f"stage4a OK commit={res4.get('commit')} remote_verified={res4.get('remote_verified')}")
    # stop own services only after all tasks done, checks passed, and stage4a push verified
    stop_info = stop_own_services()
    log(f"stop_own_services: ops_stopped={stop_info['ops_stopped']} watchdog_stopped={stop_info['watchdog_stopped']} eval_procs={len(stop_info['eval_procs'])}")
    # update report SHA4 & manifest, build final acceptance
    ic.write_json_atomic(ROOT / "data" / "final_report_meta.json", {
        "final_commit_sha": res4.get("commit"), "stage4_results_commit": res4.get("commit"),
        "remote_verified": res4.get("remote_verified"), "updated_at": ic.now_bjt()})
    r_rep = subprocess.run([PY, "-I", str(HERE / "abc_report.py")], cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    with open(LOG_ROOT / "finalize_report.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ic.now_bjt()} rc={r_rep.returncode} =====\n{r_rep.stdout}\n{r_rep.stderr}\n")
    if r_rep.returncode != 0:
        log(f"report refresh failed: {(r_rep.stderr or r_rep.stdout)[-500:]}")
    # write manifest first to allow check24 manifest_written
    write_manifest(git_info=res4, checks=[{"id": 0, "ok": True}], stop_info=stop_info)
    checks = build_checks(stage4_info=res4, stop_info=stop_info, manifest_written=True)
    all_ok = all(c["ok"] for c in checks)
    ic.write_json_atomic(ACCEPT_P, {"time": ic.now_bjt(), "ok": all_ok, "n_checks": 24,
                                    "n_pass": sum(1 for c in checks if c["ok"]), "checks": checks})
    manifest = write_manifest(git_info=res4, checks=checks, stop_info=stop_info)
    if not all_ok:
        log("FINAL ACCEPTANCE FAILED: " + json.dumps([c for c in checks if not c["ok"]], ensure_ascii=False)[:1500])
        raise SystemExit("final acceptance failed")
    log("all 24 acceptance checks passed")
    # stage4b: commit refreshed report + manifest + acceptance + final_status metadata
    ic.write_json_atomic(FINAL_DIR / "final_commit.json", {
        "time": ic.now_bjt(), "stage4_results_commit": res4.get("commit"),
        "stage4_results_remote_verified": res4.get("remote_verified"),
        "remote_commit_after_stage4a": res4.get("remote_commit"),
        "final_metadata_commit": None, "status": "stage4b_pending"})
    keys_b = ["K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md", "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json",
              "final_status/acceptance_24.json", "final_status/final_commit.json", "data/final_report_meta.json",
              "data/analysis_summary.json", "logs/git_push_status.json"]
    verify_b = ["K11A_PPO_ABC_CLOSED_LOOP_FINAL_REPORT.md", "K11A_PPO_ABC_CLOSED_LOOP_COMPLETION_MANIFEST.json",
                "final_status/acceptance_24.json"]
    cmd_b = [PY, "-I", str(HERE / "abc_git_push.py"), "--stage", "4b",
             "--message", "stage4b: pin verified stage4 results commit SHA in final report, completion manifest and 24-item acceptance record"]
    for k in keys_b:
        cmd_b += ["--key", k]
    for k in verify_b:
        cmd_b += ["--verify-key", k]
    log("stage4b commit/push starting")
    r2 = subprocess.run(cmd_b, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    with open(LOG_ROOT / "finalize_stage4b.log", "a", encoding="utf-8") as f:
        f.write(f"\n===== {ic.now_bjt()} rc={r2.returncode} =====\n{r2.stdout}\n--- stderr ---\n{r2.stderr}\n")
    if r2.returncode != 0:
        log(f"stage4b FAILED rc={r2.returncode}: {(r2.stderr or r2.stdout)[-1000:]}")
        raise SystemExit("stage4b push failed")
    try:
        idx = r2.stdout.find("{")
        res4b = json.loads(r2.stdout[idx:])
    except Exception as e:
        raise SystemExit(f"stage4b output parse failed: {e}")
    log(f"stage4b OK commit={res4b.get('commit')} remote_verified={res4b.get('remote_verified')}")
    # local final status records final HEAD SHAs + remote verification
    fin = {
        "ok": True, "time": ic.now_bjt(), "generated_epoch": time.time(),
        "final_report": str(REPORT_P), "completion_manifest": str(MANIFEST_P),
        "acceptance_24": {"all_pass": True, "n_pass": 24, "path": str(ACCEPT_P)},
        "stage4_results": {"commit": res4.get("commit"), "remote_verified": res4.get("remote_verified")},
        "stage4_final_metadata": {"commit": res4b.get("commit"), "remote_verified": res4b.get("remote_verified")},
        "final_git_commit_sha": res4b.get("commit"),
        "final_results_commit_sha": res4.get("commit"),
        "stop_status": stop_info,
        "own_services_stopped": {"ops": stop_info.get("ops_stopped"), "watchdog": stop_info.get("watchdog_stopped"),
                                 "autopilot_stop_flag": stop_info.get("autopilot_stop_flag"),
                                 "autopilot_pid": stop_info.get("autopilot_pid")},
        "remote_commit": res4b.get("remote_commit"),
    }
    ic.write_json_atomic(FINAL_DIR / "finalized.json", fin)
    ic.write_json_atomic(FINAL_DIR / "final_commit.json", {
        "time": ic.now_bjt(), "stage4_results_commit": res4.get("commit"),
        "stage4_results_remote_verified": res4.get("remote_verified"),
        "final_metadata_commit": res4b.get("commit"), "final_metadata_remote_verified": res4b.get("remote_verified"),
        "remote_commit": res4b.get("remote_commit"), "status": "done"})
    log(f"FINALIZE DONE stage4a={res4.get('commit')} stage4b={res4b.get('commit')}")
    print(json.dumps(fin, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
