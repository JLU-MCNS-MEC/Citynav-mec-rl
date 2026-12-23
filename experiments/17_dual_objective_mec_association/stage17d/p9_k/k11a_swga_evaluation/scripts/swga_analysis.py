#!/usr/bin/env python3
"""Unified K11-A 11-policy analysis for the new SWGA Val-Seen evaluation:
- export canonical SWGA journal/CSV
- audit alignment & historical consistency against prior commit manifest
- 11-policy metrics with SLE (SWSE-compatible fields)
- SWGA decision behavior + historical expert/MEC selection comparisons
- 3-fixed vs 4-fixed random-mixture reference boundaries, exact vs at-least SR
  constraints and latency-budget max SR, Pareto relations
- map-cluster paired bootstrap 10000 reps, seed 20261222
- figure source CSV generation."""
from __future__ import annotations
import csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from swga_common import *  # noqa

DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
VALDIR = ROOT / "val_seen" / "swga"; VALDIR.mkdir(parents=True, exist_ok=True)
SRC = ROOT / "plots" / "source"; SRC.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports"; REPORTS.mkdir(exist_ok=True)
OLD_ROOT = Path(CONFIG["prior_experiment_dir"])
STRATS = ["dqn", "ddqn", "dueling_dqn", "ppo", "sac", "td3", "ddpg", "min_latency", "max_quality_sr", "raga_sr", "swga"]
DISPLAY = {"dqn": "DQN", "ddqn": "DDQN", "dueling_dqn": "Dueling DQN", "ppo": "PPO", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG",
           "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR", "swga": "SWGA"}
TYPE = {s: ("drl" if s in ["dqn", "ddqn", "dueling_dqn", "ppo", "sac", "td3", "ddpg"] else "fixed") for s in STRATS}
OLD3 = ["min_latency", "max_quality_sr", "raga_sr"]
NEW4 = ["min_latency", "max_quality_sr", "raga_sr", "swga"]
DRL = ["dqn", "ddqn", "dueling_dqn", "ppo", "sac", "td3", "ddpg"]
BOOT_REPS = 10000; BOOT_SEED = int(CONFIG["seeds"]["bootstrap"])
BOOT_METRICS = ["sr", "l_succ_ms", "sle", "lcsr_120"]


def write_csv(path, rows, cols=None):
    rows = list(rows)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols: cols.append(k)
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k))) for k in cols})
    tmp.replace(p)


def load_json_any(x):
    if isinstance(x, dict): return x
    if x is None: return None
    if isinstance(x, str):
        s = x.strip()
        if not s or s.upper() == "UNAVAILABLE": return None
        try:
            v = json.loads(s)
            return v if isinstance(v, dict) else None
        except Exception: return None
    return None


def find_row_by_task(rows, task):
    return None


def load_and_export_datasets():
    tasks, _, msha, isha = load_tasks()
    expected_ids = [str(t["episode_id"]) for t in tasks]
    raw_new_p = SERVER_RUN_ROOT / "val_seen" / "swga" / "journal.jsonl"
    if not raw_new_p.exists(): raise FileNotFoundError(raw_new_p)
    swga_raw = read_journal(raw_new_p, drop_partial=False)
    if len(swga_raw) != VAL_N: raise RuntimeError(f"SWGA raw rows {len(swga_raw)} != {VAL_N}")
    aud_new = audit_rows(swga_raw, tasks, "val_seen")
    if not aud_new["audit_pass"]: raise RuntimeError(f"SWGA audit failed: {aud_new['errors'][:5]}")
    comp_new = json.loads((SERVER_RUN_ROOT / "val_seen" / "swga" / "complete.json").read_text())
    if not comp_new.get("audit_pass"): raise RuntimeError("SWGA complete.json audit false")
    # export canonical SWGA journal.jsonl and tasks.csv (preserve full rows incl behavior fields)
    jout = VALDIR / "journal.jsonl"
    tmp = jout.with_name(jout.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in swga_raw: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(jout)
    required_cols = ["experiment", "algorithm", "checkpoint_episode", "checkpoint_path", "task_id", "map_id",
                     "success", "terminal_reason", "decision_steps", "valid_service_steps",
                     "cumulative_e2e_latency_ms", "avg_single_step_latency_ms", "original_reward",
                     "swse_contribution", "lcsr_120_contribution", "selected_mec_counts",
                     "selected_expert_counts", "no_feasible_mec_count"]
    extra_cols = ["strategy_key", "kind", "checkpoint_sha256", "task_index", "order_idx", "sle_contribution",
                  "selected_mec_counts_available", "formula_episode_reward", "reward_identity_error",
                  "history_sr_before", "history_sr_after", "zero_service_task", "mec_switch_count",
                  "swga_decisions", "swga_valid_decisions", "swga_tie_utility_decisions",
                  "swga_chosen_q_sr_sum", "swga_chosen_d_coll_ms_sum", "swga_chosen_utility_sum",
                  "swga_same_expert_comparable_steps", "swga_same_expert_min_latency_steps",
                  "candidate_feasible_count_mean", "candidate_feasible_count_min", "candidate_feasible_count_max",
                  "candidate_latency_vs_increment_max_abs_diff", "result_source", "source_journal_path",
                  "source_journal_sha256"]
    csvp = VALDIR / "tasks.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=required_cols + extra_cols, extrasaction="ignore")
        w.writeheader()
        for r in swga_raw:
            rr = {}
            for k in required_cols + extra_cols:
                v = r.get(k)
                if k == "source_journal_path": v = str(raw_new_p)
                if k == "source_journal_sha256": v = sha256_file(raw_new_p)
                if k == "algorithm": v = "SWGA"
                if k == "selected_mec_counts" and isinstance(v, (dict, list)): v = json.dumps(v, sort_keys=True)
                if k == "selected_expert_counts" and isinstance(v, (dict, list)): v = json.dumps(v, sort_keys=True)
                rr[k] = "" if v is None else v
            w.writerow(rr)
    # historical prior manifest SHA verification
    prior_man_p = OLD_ROOT / "K10A_K11A_6000_COMPLETION_MANIFEST.json"
    prior_man = json.loads(prior_man_p.read_text())
    prior_files = {f["path"]: f for f in prior_man.get("files", [])}
    ds = {}; align_rows = []; hist_audit = []
    # DRL from old k11 val_seen canonical, fixed 3 from old fixed canonical, swga new
    for s in STRATS:
        if s == "swga":
            rows = swga_raw; src_p = raw_new_p; src_rel = None; audit = aud_new
            hist_reuse = False
        elif s in DRL:
            src_p = OLD_ROOT / "val_seen" / "K11-A" / s / "journal.jsonl"
            src_rel = f"val_seen/K11-A/{s}/journal.jsonl"
            rows = read_journal(src_p, drop_partial=False)
            audit = audit_rows(rows, tasks, "val_seen")
            hist_reuse = True
        else:
            src_p = OLD_ROOT / "fixed_policies" / s / "journal.jsonl"
            src_rel = f"fixed_policies/{s}/journal.jsonl"
            rows = read_journal(src_p, drop_partial=False)
            audit = audit_rows(rows, tasks, "val_seen")
            hist_reuse = True
        if not audit["audit_pass"]: raise RuntimeError(f"audit failed for {s}: {audit['errors'][:5]}")
        ids = [str(r["task_id"]) for r in rows]
        row_ok = (len(rows) == VAL_N and len(set(ids)) == VAL_N and ids == expected_ids)
        if not row_ok: raise RuntimeError(f"task alignment failed for {s}")
        sha_ok = None
        if hist_reuse:
            pf = prior_files.get(src_rel)
            if pf is None: raise RuntimeError(f"prior manifest missing {src_rel}")
            sha_ok = (sha256_file(src_p) == pf["sha256"])
            if not sha_ok: raise RuntimeError(f"historical reused file SHA mismatch vs prior manifest: {src_rel}")
        ds[s] = {"rows": rows, "src_path": str(src_p), "sha256": sha256_file(src_p), "audit": audit,
                 "display": DISPLAY[s], "type": TYPE[s], "historical_reused": hist_reuse}
        align_rows.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                           "experiment": "K11-A" if s != "swga" else "K11-A",
                           "n_rows": len(rows), "n_unique_task_id": len(set(ids)),
                           "exact_manifest_order": row_ok, "task_set_equals_val_seen": set(ids) == set(expected_ids),
                           "manifest_sha256": msha, "task_ids_sha256": isha,
                           "source_path": str(src_p), "journal_sha256": sha256_file(src_p),
                           "historical_reused": hist_reuse, "historical_sha_matches_prior_manifest": sha_ok,
                           "reward_audit_pass": audit["audit_pass"],
                           "max_actual_formula_error": audit["max_actual_formula_error"]})
        if hist_reuse:
            hist_audit.append({"strategy_key": s, "source_path": str(src_p),
                               "prior_manifest_path": str(prior_man_p),
                               "prior_reference_commit": CONFIG["prior_reference_commit"],
                               "journal_sha256": sha256_file(src_p),
                               "prior_manifest_expected_sha256": pf["sha256"],
                               "sha_match": sha_ok, "n_rows": len(rows),
                               "audit_pass": audit["audit_pass"],
                               "task_order_exact": True, "historical_data_modified": False})
    write_csv(DATA / "task_alignment_audit.csv", align_rows)
    write_csv(DATA / "historical_reuse_audit.csv", hist_audit)
    (DATA / "swga_completed_audit.json").write_text(json.dumps({
        "generated_at": now_bjt(), "raw_journal": str(raw_new_p), "raw_sha256": sha256_file(raw_new_p),
        "canonical_journal": str(jout), "canonical_csv": str(csvp),
        "complete_json": str(SERVER_RUN_ROOT / "val_seen" / "swga" / "complete.json"),
        "audit": {k: v for k, v in aud_new.items() if k != "metrics"},
        "metrics": aud_new["metrics"],
        "n_rows": len(swga_raw), "n_unique_tasks": len({r["task_id"] for r in swga_raw}),
        "task_order_exact": True, "continuous_single_job": True,
        "sharding_used": False,
        "complete_elapsed_sec": comp_new.get("elapsed_sec"),
        "finished_at": comp_new.get("finished_at"),
    }, ensure_ascii=False, indent=2) + "\n")
    return ds, tasks, expected_ids


def build_metrics(ds):
    rows_out = []; metrics_by = {}
    for s in STRATS:
        m = compute_extended_metrics(ds[s]["rows"])
        metrics_by[s] = m
        rec = {
            "experiment": "K11-A", "strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
            "checkpoint_episode": ds[s]["rows"][0].get("checkpoint_episode") if s in DRL else None,
            "checkpoint_path": ds[s]["rows"][0].get("checkpoint_path") if s in DRL else "",
            "checkpoint_sha256": ds[s]["rows"][0].get("checkpoint_sha256") if s in DRL else None,
            "source_path": ds[s]["src_path"], "source_journal_sha256": ds[s]["sha256"],
            "historical_reused": ds[s]["historical_reused"],
        }
        rec.update(m)
        rows_out.append(rec)
    cols = ["experiment", "strategy_key", "algorithm", "strategy_type", "checkpoint_episode", "checkpoint_path",
            "checkpoint_sha256", "source_path", "source_journal_sha256", "historical_reused",
            "n", "n_success", "n_failure", "n_zero_service", "avg_reward", "sr", "sr_pct",
            "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
            "success_avg_cumulative_latency_s", "sle", "sle_x100", "swse", "swse_x100",
            "sle_sr_times_latency_formula", "swse_sr_times_latency_formula", "sle_formula_max_abs_diff",
            "swse_formula_max_abs_diff", "lcsr_primary_tau_ms", "lcsr_120", "lcsr_120_pct",
            "reward_success_contrib", "reward_failure_contrib", "reward_contrib_sum",
            "reward_contrib_sum_abs_diff_from_avg", "failure_reward_share",
            "success_conditional_avg_reward", "failure_conditional_avg_reward",
            "success_decision_steps_mean", "failure_decision_steps_mean",
            "failure_successful_service_latency_mean_ms", "n_failure_with_services",
            "failure_avg_cumulative_latency_ms_with_services"] + \
           [f"lcsr_{t}" for t in LCSR_THRESHOLDS] + [f"lcsr_{t}_pct" for t in LCSR_THRESHOLDS]
    write_csv(DATA / "K11A_11POLICY_METRICS.csv", rows_out, cols)
    # also long threshold table and reward decomposition
    dec = []
    for s in STRATS:
        m = metrics_by[s]
        dec.append({"experiment": "K11-A", "strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                    "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"],
                    "avg_reward": m["avg_reward"], "sle": m["sle"], "swse": m["swse"],
                    "reward_success_contrib": m["reward_success_contrib"],
                    "reward_failure_contrib": m["reward_failure_contrib"],
                    "reward_contrib_sum": m["reward_contrib_sum"],
                    "failure_reward_share": m["failure_reward_share"],
                    "failure_conditional_avg_reward": m["failure_conditional_avg_reward"],
                    "failure_successful_service_latency_mean_ms": m["failure_successful_service_latency_mean_ms"],
                    "success_decision_steps_mean": m["success_decision_steps_mean"],
                    "failure_decision_steps_mean": m["failure_decision_steps_mean"]})
    write_csv(DATA / "reward_contribution_decomposition.csv", dec)
    lcsr_rows = []
    for s in STRATS:
        m = metrics_by[s]
        for t in LCSR_THRESHOLDS:
            lcsr_rows.append({"experiment": "K11-A", "strategy_key": s, "algorithm": DISPLAY[s],
                              "strategy_type": TYPE[s], "tau_ms": t, "lcsr": m[f"lcsr_{t}"],
                              "lcsr_pct": m[f"lcsr_{t}_pct"]})
    write_csv(DATA / "lcsr_threshold_sensitivity.csv", lcsr_rows)
    (DATA / "K11A_11POLICY_METRICS.json").write_text(json.dumps({
        "schema": "K11A_SWGA_11POLICY_METRICS_v1", "generated_at": now_bjt(),
        "note": "All values recomputed from per-task raw journals; N=2498; SLE is the new display name and is identical to historical SWSE; RAGA-F1 excluded from this K11-A 11-policy main comparison.",
        "rows": rows_out}, ensure_ascii=False, indent=2) + "\n")
    return metrics_by, rows_out, dec


def parse_expert_order_counts(d):
    out = {k: int(d.get(k, 0)) for k in EXPERIMENT_ORDER}
    return out


def behavior_analysis(ds, metrics_by):
    # policy list for behavior comparison
    beh_policies = ["min_latency", "max_quality_sr", "raga_sr", "swga", "ppo", "dqn", "dueling_dqn"]
    expert_tot = {s: {k: 0 for k in EXPERIMENT_ORDER} for s in beh_policies}
    step_tot = {s: 0 for s in beh_policies}
    node_tot = {s: [0] * 10 for s in beh_policies}
    mec_available = {}
    for s in beh_policies:
        rows = ds[s]["rows"]
        n_steps = 0; node_ok = True; n_avail_rows = 0
        for r in rows:
            T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
            n_steps += T
            ec = load_json_any(r.get("selected_expert_counts", r.get("expert_selection_counts")))
            if ec is None: ec = {}
            if set(ec.keys()) >= set(EXPERIMENT_ORDER):
                for k in EXPERIMENT_ORDER: expert_tot[s][k] += int(ec.get(k, 0))
            mc = load_json_any(r.get("selected_mec_counts"))
            if mc is not None and str(r.get("selected_mec_counts_available", True)).lower() not in ("false",):
                n_avail_rows += 1
                for i in range(10): node_tot[s][i] += int(mc.get(str(i), mc.get(f"mec_{i}", 0)))
            else:
                pass
        step_tot[s] = n_steps
        mec_available[s] = bool(n_avail_rows == len(rows))
        if not mec_available[s]:
            node_tot[s] = None
        # validate expert sum
        esum = sum(expert_tot[s].values())
        if esum != n_steps:
            raise RuntimeError(f"expert count sum {esum} != service steps {n_steps} for {s}")
        if mec_available[s]:
            if sum(node_tot[s]) != n_steps:
                raise RuntimeError(f"mec count sum {sum(node_tot[s])} != service steps {n_steps} for {s}")
    # detailed SWGA
    rows = ds["swga"]["rows"]
    sw = {
        "total_service_steps": step_tot["swga"],
        "expert_counts": {k: int(expert_tot["swga"][k]) for k in EXPERIMENT_ORDER},
        "expert_shares": {k: expert_tot["swga"][k] / step_tot["swga"] for k in EXPERIMENT_ORDER},
        "mec_node_counts": {f"mec_{i}": int(node_tot["swga"][i]) for i in range(10)},
        "mec_node_shares": {f"mec_{i}": node_tot["swga"][i] / step_tot["swga"] for i in range(10)},
        "success_expert_counts": {k: 0 for k in EXPERIMENT_ORDER},
        "failure_expert_counts": {k: 0 for k in EXPERIMENT_ORDER},
        "success_task_expert_presence": {k: 0 for k in EXPERIMENT_ORDER},
        "failure_task_expert_presence": {k: 0 for k in EXPERIMENT_ORDER},
        "n_success": 0, "n_failure": 0,
        "decision_steps_sum": 0, "decision_steps_success_sum": 0, "decision_steps_failure_sum": 0,
        "service_steps_success_sum": 0, "service_steps_failure_sum": 0,
        "mec_switch_total": 0, "tasks_with_switch": 0, "mec_transition_pairs": 0,
        "no_feasible_mec_count_total": 0, "tasks_with_no_feasible": 0,
        "termination_reasons": Counter(),
        "candidate_feasible_hist": Counter(), "swga_decisions_total": 0,
        "same_expert_comparable_steps": 0, "same_expert_min_latency_steps": 0,
        "same_expert_regret_sum": 0.0, "chosen_q_sr_sum": 0.0, "chosen_d_coll_ms_sum": 0.0,
        "chosen_utility_sum": 0.0, "tie_utility_decisions": 0,
    }
    for r in rows:
        S = bool(r["success"])
        ex = parse_expert_order_counts(load_json_any(r.get("selected_expert_counts")) or {})
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
        nd = int(r.get("navigation_steps", r.get("decision_steps", 0)))
        sw["decision_steps_sum"] += nd
        sw["mec_transition_pairs"] += max(0, T - 1)
        sw["mec_switch_total"] += int(r.get("mec_switch_count", 0))
        if int(r.get("mec_switch_count", 0)) > 0: sw["tasks_with_switch"] += 1
        sw["no_feasible_mec_count_total"] += int(r.get("no_feasible_mec_count", 0))
        if int(r.get("no_feasible_mec_count", 0)) > 0: sw["tasks_with_no_feasible"] += 1
        sw["termination_reasons"][str(r.get("terminal_reason", r.get("termination_reason", "unknown")))] += 1
        hist = r.get("candidate_feasible_count_hist") or {}
        if isinstance(hist, str):
            try: hist = json.loads(hist)
            except Exception: hist = {}
        for k, v in hist.items():
            sw["candidate_feasible_hist"][int(k)] += int(v); sw["swga_decisions_total"] += int(v)
        for k in EXPERIMENT_ORDER:
            c = int(ex.get(k, 0))
            sw["same_expert_comparable_steps"] += 0
            if S:
                sw["success_expert_counts"][k] += c
                if c > 0: sw["success_task_expert_presence"][k] += 1
            else:
                sw["failure_expert_counts"][k] += c
                if c > 0: sw["failure_task_expert_presence"][k] += 1
        if S:
            sw["n_success"] += 1; sw["decision_steps_success_sum"] += nd; sw["service_steps_success_sum"] += T
        else:
            sw["n_failure"] += 1; sw["decision_steps_failure_sum"] += nd; sw["service_steps_failure_sum"] += T
        sw["same_expert_comparable_steps"] += int(r.get("swga_same_expert_comparable_steps", 0))
        sw["same_expert_min_latency_steps"] += int(r.get("swga_same_expert_min_latency_steps", 0))
        sw["same_expert_regret_sum"] += float(r.get("swga_same_expert_regret_sum", 0.0))
        sw["chosen_q_sr_sum"] += float(r.get("swga_chosen_q_sr_sum", 0.0))
        sw["chosen_d_coll_ms_sum"] += float(r.get("swga_chosen_d_coll_ms_sum", 0.0))
        sw["chosen_utility_sum"] += float(r.get("swga_chosen_utility_sum", 0.0))
        sw["tie_utility_decisions"] += int(r.get("swga_tie_utility_decisions", 0))
    succ_steps = sum(sw["success_expert_counts"].values()); fail_steps = sum(sw["failure_expert_counts"].values())
    sw["success_expert_shares"] = {k: (sw["success_expert_counts"][k] / succ_steps if succ_steps else None) for k in EXPERIMENT_ORDER}
    sw["failure_expert_shares"] = {k: (sw["failure_expert_counts"][k] / fail_steps if fail_steps else None) for k in EXPERIMENT_ORDER}
    sw["avg_decision_steps_overall"] = sw["decision_steps_sum"] / VAL_N
    sw["avg_decision_steps_success"] = sw["decision_steps_success_sum"] / max(1, sw["n_success"])
    sw["avg_decision_steps_failure"] = sw["decision_steps_failure_sum"] / max(1, sw["n_failure"])
    sw["avg_service_steps_overall"] = step_tot["swga"] / VAL_N
    sw["avg_service_steps_success"] = sw["service_steps_success_sum"] / max(1, sw["n_success"])
    sw["avg_service_steps_failure"] = sw["service_steps_failure_sum"] / max(1, sw["n_failure"])
    sw["mec_switch_frequency_per_transition"] = (sw["mec_switch_total"] / sw["mec_transition_pairs"]) if sw["mec_transition_pairs"] else None
    sw["mec_switch_frequency_per_task"] = sw["mec_switch_total"] / VAL_N
    sw["tasks_with_switch_share"] = sw["tasks_with_switch"] / VAL_N
    _hist_int = {int(k): int(v) for k, v in sw["candidate_feasible_hist"].items()}
    sw["candidate_feasible_hist"] = {str(k): int(v) for k, v in sorted(_hist_int.items())}
    sw["candidate_feasible_count_mean"] = (sum(k * v for k, v in _hist_int.items()) / sw["swga_decisions_total"]) if sw["swga_decisions_total"] else None
    sw["candidate_feasible_count_min"] = min(_hist_int) if _hist_int else None
    sw["candidate_feasible_count_max"] = max(_hist_int) if _hist_int else None
    sw["same_expert_min_latency_ratio"] = (sw["same_expert_min_latency_steps"] / sw["same_expert_comparable_steps"]) if sw["same_expert_comparable_steps"] else None
    sw["termination_reasons"] = dict(sw["termination_reasons"])
    # policy-level share table and concentration metrics
    share_rows = []
    for s in beh_policies:
        tot = step_tot[s]
        shares = {k: expert_tot[s][k] / tot for k in EXPERIMENT_ORDER}
        nz = [v for v in shares.values() if v > 0]
        ent = float(-sum(v * math.log(v) for v in nz)) if nz else 0.0
        hhi = float(sum(v * v for v in shares.values()))
        top = max(shares, key=shares.get)
        out = {"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
               "total_service_steps": tot, "top1_expert": top, "top1_share": shares[top],
               "expert_entropy_nat": ent, "expert_entropy_norm": ent / math.log(5.0),
               "expert_HHI": hhi, "effective_num_experts": float(math.exp(ent)),
               "mec_counts_available": mec_available[s]}
        for k in EXPERIMENT_ORDER:
            out[f"expert_share_{k}"] = shares[k]; out[f"expert_count_{k}"] = expert_tot[s][k]
        share_rows.append(out)
    write_csv(DATA / "behavior_policy_expert_shares.csv", share_rows)
    expert_long = []
    for s in beh_policies:
        for k in EXPERIMENT_ORDER:
            expert_long.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                                "expert_type": k, "count": expert_tot[s][k], "total_service_steps": step_tot[s],
                                "share": expert_tot[s][k] / step_tot[s]})
    write_csv(DATA / "expert_selection_shares.csv", expert_long)
    mec_long = []
    for s in beh_policies:
        if node_tot[s] is None:
            for i in range(10):
                mec_long.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                                 "mec_node": i, "available": False, "count": "", "share": "",
                                 "note": "historic journal lacks per-node selected_mec_counts; not fabricated"})
        else:
            for i in range(10):
                mec_long.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                                 "mec_node": i, "available": True, "count": node_tot[s][i],
                                 "share": node_tot[s][i] / step_tot[s],
                                 "note": "recomputed from raw per-task selected_mec_counts"})
    write_csv(DATA / "mec_selection_shares.csv", mec_long)
    # SWGA vs other expert share distances
    sw_shares = {k: expert_tot["swga"][k] / step_tot["swga"] for k in EXPERIMENT_ORDER}
    tv = {}
    for s in beh_policies:
        if s == "swga": continue
        sh = {k: expert_tot[s][k] / step_tot[s] for k in EXPERIMENT_ORDER}
        tv[s] = {"total_variation_distance": 0.5 * sum(abs(sw_shares[k] - sh[k]) for k in EXPERIMENT_ORDER),
                 "expert_share_diff_swga_minus_other": {k: sw_shares[k] - sh[k] for k in EXPERIMENT_ORDER}}
    out = {"schema": "K11A_SWGA_BEHAVIOR_STATS_v1", "generated_at": now_bjt(),
           "swga": sw, "policy_expert_shares": share_rows,
           "mec_counts_available_by_policy": mec_available,
           "missing_historical_behavior_note": "Min-Latency, Max-Quality-SR and RAGA-SR historical journals lack per-node selected_mec_counts (marked unavailable, not fabricated). PPO, DQN(Standard) and Dueling DQN prior new jobs include per-node counts. Expert selection counts exist for all compared policies.",
           "swga_expert_distance_to_others": tv,
           "mec_counts": {s: (node_tot[s] if node_tot[s] is not None else "UNAVAILABLE") for s in beh_policies}}
    (DATA / "behavior_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    write_csv(DATA / "swga_termination_reasons.csv",
              [{"reason": k, "count": v} for k, v in sorted(sw["termination_reasons"].items(), key=lambda x: -x[1])])
    write_csv(DATA / "swga_candidate_feasible_counts.csv",
              [{"feasible_candidate_count": int(k), "decision_steps": int(v)} for k, v in sorted(sw["candidate_feasible_hist"].items())])
    return out


def lower_hull(fixed_pts):
    pts = sorted([dict(p) for p in fixed_pts], key=lambda z: (z["sr"], z["y"]))
    uniq = []
    for p in pts:
        if uniq and abs(p["sr"] - uniq[-1]["sr"]) < 1e-15:
            if p["y"] < uniq[-1]["y"]: uniq[-1] = p
        else: uniq.append(p)
    hull = []
    for p in uniq:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (b["sr"] - a["sr"]) * (p["y"] - b["y"]) - (b["y"] - a["y"]) * (p["sr"] - b["sr"])
            if cross <= 1e-15: hull.pop()
            else: break
        hull.append(p)
    return hull


def weights_at(hull, p):
    if p < hull[0]["sr"] - 1e-12 or p > hull[-1]["sr"] + 1e-12: return None, None
    if abs(p - hull[0]["sr"]) <= 1e-12: return {hull[0]["strategy_key"]: 1.0}, hull[0]["y"]
    if abs(p - hull[-1]["sr"]) <= 1e-12: return {hull[-1]["strategy_key"]: 1.0}, hull[-1]["y"]
    for i in range(len(hull) - 1):
        a, b = hull[i], hull[i + 1]
        if a["sr"] - 1e-12 <= p <= b["sr"] + 1e-12:
            if abs(b["sr"] - a["sr"]) < 1e-15:
                best = a if a["y"] <= b["y"] else b
                return {best["strategy_key"]: 1.0}, best["y"]
            t = (p - a["sr"]) / (b["sr"] - a["sr"])
            y = a["y"] + t * (b["y"] - a["y"])
            w = {a["strategy_key"]: 1.0 - t, b["strategy_key"]: t}
            return {k: v for k, v in w.items() if v > 1e-15}, y
    return None, None


def boundary_queries(hull, target_sr, target_l):
    """Return exact-SR, at-least-SR and latency-budget (<=') fixed-mixture optima."""
    pmin, pmax = hull[0]["sr"], hull[-1]["sr"]
    res = {}
    # exact SR
    w, y = weights_at(hull, target_sr)
    if w is None:
        res["exact_sr_feasible"] = False; res["exact_sr_min_l_ms"] = None; res["exact_sr_weights"] = None
        res["exact_sr_note"] = f"out_of_range: DRL SR={target_sr:.6f} outside fixed achievable [{pmin:.6f},{pmax:.6f}]"
    else:
        res["exact_sr_feasible"] = True; res["exact_sr_min_l_ms"] = y / target_sr; res["exact_sr_weights"] = w
        res["exact_sr_note"] = "feasible_exact_equal_SR"
    # at-least target SR: minimize L(p)=Y(p)/p over p in [max(target_sr,pmin), pmax]
    if target_sr > pmax + 1e-12:
        res["at_least_sr_feasible"] = False; res["at_least_sr_min_l_ms"] = None
        res["at_least_sr_weights"] = None; res["at_least_sr_matched_sr"] = None
        res["at_least_sr_note"] = f"infeasible: target SR {target_sr:.6f} > fixed max SR {pmax:.6f}"
    else:
        lo = max(target_sr, pmin); hi = pmax; best = None
        # candidate points: interval endpoints plus all hull vertices inside [lo,hi]
        cand_ps = {lo, hi}
        for hpt in hull:
            if lo - 1e-12 <= hpt["sr"] <= hi + 1e-12:
                cand_ps.add(min(max(hpt["sr"], lo), hi))
        for p in sorted(cand_ps):
            w, y = weights_at(hull, p)
            if w is None: continue
            L = y / p
            if best is None or L < best[0] - 1e-15:
                best = (L, p, w)
        res["at_least_sr_feasible"] = True; res["at_least_sr_min_l_ms"] = best[0]
        res["at_least_sr_matched_sr"] = best[1]; res["at_least_sr_weights"] = best[2]
        res["at_least_sr_note"] = ("feasible_constraint_SR>=target" if target_sr >= pmin else
                                   "feasible_constraint_SR>=target (target below fixed min SR; exact impossible, uses optimal mixture with SR>=target)")
    # latency budget <= target_l: maximize p in [pmin,pmax] with Y(p)/p <= target_l
    best_p = None; best_w = None
    for i in range(len(hull) - 1):
        a, b = hull[i], hull[i + 1]
        x0, x1 = a["sr"], b["sr"]; slope = (b["y"] - a["y"]) / (x1 - x0) if x1 > x0 else 0.0
        intercept = a["y"] - slope * x0
        # condition: slope*p + intercept <= Lt*p  => (slope-Lt)*p + intercept <=0
        A = slope - target_l; B = intercept
        candidates = []
        for p in (x0, x1):
            if (A * p + B) <= 1e-12: candidates.append(p)
        if abs(A) > 1e-15:
            pc = -B / A
            if x0 - 1e-15 <= pc <= x1 + 1e-15 and (A * pc + B) <= 1e-9:
                candidates.append(pc)
        if A > 0:
            # condition p <= -B/A, max at min(x1, -B/A)
            lim = -B / A
            if x0 <= lim: candidates.append(min(x1, lim))
        elif A < 0:
            # condition p >= -B/A; max feasible at x1 if x1 satisfies
            if (A * x1 + B) <= 1e-12: candidates.append(x1)
        else:
            if B <= 1e-12: candidates.append(x1)
        for p in candidates:
            p = min(max(p, x0), x1)
            w, y = weights_at(hull, p)
            if w is None: continue
            if y / p <= target_l + 1e-9:
                if best_p is None or p > best_p:
                    best_p = p; best_w = w
    # also test hull vertices (in case single point / numerical)
    for hpt in hull:
        w, y = weights_at(hull, hpt["sr"])
        if y / hpt["sr"] <= target_l + 1e-12:
            if best_p is None or hpt["sr"] > best_p:
                best_p = hpt["sr"]; best_w = w
    if best_p is None:
        res["latency_budget_feasible"] = False; res["latency_budget_max_sr"] = None
        res["latency_budget_weights"] = None
        res["latency_budget_note"] = f"infeasible: DRL latency {target_l:.4f}ms below minimum fixed-mixture achievable latency for any SR in [{pmin:.6f},{pmax:.6f}]"
    else:
        res["latency_budget_feasible"] = True; res["latency_budget_max_sr"] = best_p
        res["latency_budget_weights"] = best_w
        res["latency_budget_note"] = "feasible_constraint_L_mix<=latency_budget (max SR within <= budget; not extrapolated)"
    return res


def boundary_analysis(metrics_by):
    fixed_pts_all = []
    for s in NEW4:
        m = metrics_by[s]; sr = float(m["sr"]); L = float(m["success_avg_single_step_latency_ms"])
        fixed_pts_all.append({"strategy_key": s, "algorithm": DISPLAY[s], "sr": sr, "l_succ_ms": L, "y": sr * L})
    sets = {"old3": [p for p in fixed_pts_all if p["strategy_key"] in OLD3],
            "new4": fixed_pts_all}
    hulls = {}; metas = {}
    for name, pts in sets.items():
        hull = lower_hull(pts); hulls[name] = hull
        meta = {"set": name, "fixed_policies": [p["strategy_key"] for p in pts],
                "fixed_points": pts, "lower_convex_hull": hull,
                "sr_range_fixed": [hull[0]["sr"], hull[-1]["sr"]],
                "formula": "p_mix=sum_j w_j SR_j; L_mix=sum_j(w_j SR_j L_succ,j)/p_mix; sum w=1,w>=0",
                "definition_note": "Exact SR constraint requires p_mix=SR_target within [min,max]; at-least SR minimizes L_mix over p_mix>=SR_target; latency-budget maximizes p_mix with L_mix<=L_target. No extrapolation outside feasible range.",
                "generated_at": now_bjt()}
        metas[name] = meta
        (DATA / f"fixed_mixture_boundary_{name}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        grid = np.linspace(hull[0]["sr"], hull[-1]["sr"], 401)
        brows = []
        for g in grid:
            w, y = weights_at(hull, float(g))
            brows.append({"set": name, "sr": float(g), "sr_pct": float(g) * 100.0, "y_sr_times_L": y,
                          "l_mix_ms": y / float(g), "weights": json.dumps(w, sort_keys=True)})
        write_csv(DATA / f"fixed_mixture_boundary_{name}.csv", brows)
        write_csv(SRC / f"fig2_boundary_{name}.csv", brows)
        write_csv(DATA / f"fixed_mixture_boundary_{name}_hull.csv",
                  [dict(h, y_sr_times_L=h["y"]) for h in hull])
    trade_all = []
    for name in ("old3", "new4"):
        hull = hulls[name]
        for d in DRL:
            m = metrics_by[d]; sr = float(m["sr"]); L = float(m["success_avg_single_step_latency_ms"])
            r = boundary_queries(hull, sr, L)
            row = {"boundary_set": name, "strategy_key": d, "algorithm": DISPLAY[d],
                   "drl_sr": sr, "drl_sr_pct": sr * 100.0, "drl_l_succ_ms": L}
            row.update(r)
            # savings/gains
            if r["exact_sr_feasible"]:
                row["exact_sr_latency_saving_ms"] = r["exact_sr_min_l_ms"] - L
                row["exact_sr_latency_saving_pct"] = 100.0 * (r["exact_sr_min_l_ms"] - L) / r["exact_sr_min_l_ms"]
            else:
                row["exact_sr_latency_saving_ms"] = None; row["exact_sr_latency_saving_pct"] = None
            if r["at_least_sr_feasible"]:
                row["at_least_sr_latency_saving_ms"] = r["at_least_sr_min_l_ms"] - L
                row["at_least_sr_latency_saving_pct"] = 100.0 * (r["at_least_sr_min_l_ms"] - L) / r["at_least_sr_min_l_ms"]
                row["breakthrough_at_least_sr_latency"] = bool(row["at_least_sr_latency_saving_ms"] > 0)
            else:
                row["at_least_sr_latency_saving_ms"] = None; row["at_least_sr_latency_saving_pct"] = None
                row["breakthrough_at_least_sr_latency"] = False
            row["breakthrough_exact_sr_latency"] = bool(r["exact_sr_feasible"] and row.get("exact_sr_latency_saving_ms") is not None and row["exact_sr_latency_saving_ms"] > 0)
            if r["latency_budget_feasible"]:
                row["latency_budget_max_sr_pct"] = r["latency_budget_max_sr"] * 100.0
                row["latency_budget_sr_gain_pp"] = (sr - r["latency_budget_max_sr"]) * 100.0
                row["breakthrough_latency_budget_sr"] = bool(row["latency_budget_sr_gain_pp"] > 0)
            else:
                row["latency_budget_max_sr_pct"] = None; row["latency_budget_sr_gain_pp"] = None
                row["breakthrough_latency_budget_sr"] = False
            row["breakthrough_any_definition"] = bool(row["breakthrough_exact_sr_latency"] or row["breakthrough_at_least_sr_latency"] or row["breakthrough_latency_budget_sr"])
            row["breakthrough_primary_atleast_or_budget"] = bool(row["breakthrough_at_least_sr_latency"] or row["breakthrough_latency_budget_sr"])
            trade_all.append(row)
    write_csv(DATA / "drl_vs_boundary_old3.csv", [r for r in trade_all if r["boundary_set"] == "old3"])
    write_csv(DATA / "drl_vs_boundary_new4.csv", [r for r in trade_all if r["boundary_set"] == "new4"])
    # comparison old vs new per DRL
    comp_rows = []
    by = {(r["boundary_set"], r["strategy_key"]): r for r in trade_all}
    for d in DRL:
        o = by[("old3", d)]; n = by[("new4", d)]
        def delta(k):
            if o.get(k) is None or n.get(k) is None: return None
            return n[k] - o[k]
        comp_rows.append({
            "strategy_key": d, "algorithm": DISPLAY[d],
            "old_exact_sr_feasible": o["exact_sr_feasible"], "new_exact_sr_feasible": n["exact_sr_feasible"],
            "old_at_least_sr_feasible": o["at_least_sr_feasible"], "new_at_least_sr_feasible": n["at_least_sr_feasible"],
            "old_exact_sr_latency_saving_ms": o.get("exact_sr_latency_saving_ms"),
            "new_exact_sr_latency_saving_ms": n.get("exact_sr_latency_saving_ms"),
            "delta_exact_sr_latency_saving_ms": delta("exact_sr_latency_saving_ms"),
            "old_at_least_sr_latency_saving_ms": o.get("at_least_sr_latency_saving_ms"),
            "new_at_least_sr_latency_saving_ms": n.get("at_least_sr_latency_saving_ms"),
            "delta_at_least_sr_latency_saving_ms": delta("at_least_sr_latency_saving_ms"),
            "old_exact_sr_latency_saving_pct": o.get("exact_sr_latency_saving_pct"),
            "new_exact_sr_latency_saving_pct": n.get("exact_sr_latency_saving_pct"),
            "old_at_least_sr_latency_saving_pct": o.get("at_least_sr_latency_saving_pct"),
            "new_at_least_sr_latency_saving_pct": n.get("at_least_sr_latency_saving_pct"),
            "old_latency_budget_feasible": o["latency_budget_feasible"], "new_latency_budget_feasible": n["latency_budget_feasible"],
            "old_latency_budget_max_sr_pct": o.get("latency_budget_max_sr_pct"),
            "new_latency_budget_max_sr_pct": n.get("latency_budget_max_sr_pct"),
            "old_latency_budget_sr_gain_pp": o.get("latency_budget_sr_gain_pp"),
            "new_latency_budget_sr_gain_pp": n.get("latency_budget_sr_gain_pp"),
            "delta_latency_budget_sr_gain_pp": delta("latency_budget_sr_gain_pp"),
            "old_breakthrough_exact": o["breakthrough_exact_sr_latency"], "new_breakthrough_exact": n["breakthrough_exact_sr_latency"],
            "old_breakthrough_at_least": o["breakthrough_at_least_sr_latency"], "new_breakthrough_at_least": n["breakthrough_at_least_sr_latency"],
            "old_breakthrough_budget": o["breakthrough_latency_budget_sr"], "new_breakthrough_budget": n["breakthrough_latency_budget_sr"],
            "old_breakthrough_any": o["breakthrough_any_definition"], "new_breakthrough_any": n["breakthrough_any_definition"],
            "old_breakthrough_primary": o["breakthrough_primary_atleast_or_budget"], "new_breakthrough_primary": n["breakthrough_primary_atleast_or_budget"],
        })
    write_csv(DATA / "boundary_breakthrough_comparison.csv", comp_rows)
    summary = {
        "generated_at": now_bjt(),
        "definitions": {
            "exact_sr": "fixed mixture must match DRL SR exactly (p_mix = SR_DRL); latency saving = L_fixed_min(exact) - L_DRL",
            "at_least_sr": "fixed mixture must satisfy p_mix >= SR_DRL; min L_mix over that set; latency saving = L_fixed_min(at least) - L_DRL",
            "latency_budget": "fixed mixture must satisfy L_mix <= L_DRL; max SR; SR gain pp = SR_DRL - max_fixed_SR",
            "breakthrough_exact": "exact_sr_feasible and exact_sr_latency_saving_ms > 0",
            "breakthrough_at_least": "at_least_sr_feasible and at_least_sr_latency_saving_ms > 0",
            "breakthrough_budget": "latency_budget_feasible and latency_budget_sr_gain_pp > 0",
            "breakthrough_any": "any of exact/at-least/budget breakthrough",
            "breakthrough_primary": "at-least-SR latency breakthrough OR latency-budget SR breakthrough (less extrapolative; exact-SR out_of_range is not treated as breakthrough)",
        },
        "old3_hull_vertices": [{"strategy_key": h["strategy_key"], "sr": h["sr"], "l_succ_ms": h["l_succ_ms"]} for h in hulls["old3"]],
        "new4_hull_vertices": [{"strategy_key": h["strategy_key"], "sr": h["sr"], "l_succ_ms": h["l_succ_ms"]} for h in hulls["new4"]],
        "old3_sr_range": metas["old3"]["sr_range_fixed"], "new4_sr_range": metas["new4"]["sr_range_fixed"],
        "counts_old3": {k: int(sum(1 for r in trade_all if r["boundary_set"] == "old3" and r[k])) for k in
                        ["breakthrough_exact_sr_latency", "breakthrough_at_least_sr_latency", "breakthrough_latency_budget_sr", "breakthrough_any_definition", "breakthrough_primary_atleast_or_budget"]},
        "counts_new4": {k: int(sum(1 for r in trade_all if r["boundary_set"] == "new4" and r[k])) for k in
                        ["breakthrough_exact_sr_latency", "breakthrough_at_least_sr_latency", "breakthrough_latency_budget_sr", "breakthrough_any_definition", "breakthrough_primary_atleast_or_budget"]},
        "drl_breakthrough_new4": {d: {"exact": by[("new4", d)]["breakthrough_exact_sr_latency"],
                                      "at_least": by[("new4", d)]["breakthrough_at_least_sr_latency"],
                                      "budget": by[("new4", d)]["breakthrough_latency_budget_sr"],
                                      "any": by[("new4", d)]["breakthrough_any_definition"],
                                      "primary": by[("new4", d)]["breakthrough_primary_atleast_or_budget"]} for d in DRL},
        "drl_breakthrough_old3": {d: {"exact": by[("old3", d)]["breakthrough_exact_sr_latency"],
                                      "at_least": by[("old3", d)]["breakthrough_at_least_sr_latency"],
                                      "budget": by[("old3", d)]["breakthrough_latency_budget_sr"],
                                      "any": by[("old3", d)]["breakthrough_any_definition"],
                                      "primary": by[("old3", d)]["breakthrough_primary_atleast_or_budget"]} for d in DRL},
        "boundary_meta": metas,
    }
    (DATA / "boundary_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    # Pareto per fixed-set (7 DRL + old3/new4)
    for name, fixed_keys in (("old3", OLD3), ("new4", NEW4)):
        pts = [{"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                "sr": float(metrics_by[s]["sr"]), "sr_pct": float(metrics_by[s]["sr_pct"]),
                "l_succ_ms": float(metrics_by[s]["success_avg_single_step_latency_ms"]),
                "avg_reward": float(metrics_by[s]["avg_reward"]), "sle": float(metrics_by[s]["sle"])}
               for s in DRL + fixed_keys]
        out = []
        for p in pts:
            doms = []
            for q in pts:
                if q["strategy_key"] == p["strategy_key"]: continue
                if q["sr"] >= p["sr"] - 1e-12 and q["l_succ_ms"] <= p["l_succ_ms"] + 1e-12 and \
                   (q["sr"] > p["sr"] + 1e-12 or q["l_succ_ms"] < p["l_succ_ms"] - 1e-12):
                    doms.append(q["strategy_key"])
            p2 = dict(p); p2["pareto_dominated"] = bool(doms); p2["dominated_by"] = ";".join(doms)
            p2["dominates_count"] = sum(1 for q in pts if q["strategy_key"] != p["strategy_key"] and
                                        p["sr"] >= q["sr"] - 1e-12 and p["l_succ_ms"] <= q["l_succ_ms"] + 1e-12 and
                                        (p["sr"] > q["sr"] + 1e-12 or p["l_succ_ms"] < q["l_succ_ms"] - 1e-12))
            p2["pareto_frontier"] = not p2["pareto_dominated"]
            out.append(p2)
        write_csv(DATA / f"pareto_analysis_{name}.csv", out)
    return summary, trade_all


def map_cluster_bootstrap(ds, metrics_by, tasks):
    dataset_ids = STRATS
    ref_rows = ds[dataset_ids[0]]["rows"]
    task_ids = [str(r["task_id"]) for r in ref_rows]
    map_ids = [str(r.get("map_id", r.get("map"))) for r in ref_rows]
    unique_maps = sorted(set(map_ids)); M = len(unique_maps)
    map_to_i = {m: i for i, m in enumerate(unique_maps)}
    map_idx = np.array([map_to_i[m] for m in map_ids], dtype=np.int64)
    map_n = np.bincount(map_idx, minlength=M).astype(np.float64)
    for s in dataset_ids:
        rr = ds[s]["rows"]
        if [str(r["task_id"]) for r in rr] != task_ids: raise RuntimeError(f"task align {s}")
        if [str(r.get("map_id", r.get("map"))) for r in rr] != map_ids: raise RuntimeError(f"map align {s}")
    map_sums = {k: [] for k in ["R", "S", "SLE", "LCSR120", "SL"]}
    for s in dataset_ids:
        rr = ds[s]["rows"]
        S = np.array([1.0 if bool(r["success"]) else 0.0 for r in rr])
        R = np.array([float(r.get("actual_episode_reward", r.get("original_reward", 0.0))) for r in rr])
        T = np.array([int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0))) for r in rr], dtype=float)
        D = np.array([float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0))) for r in rr])
        L = np.where(T > 0, D / np.maximum(T, 1.0), np.nan)
        validL = np.isfinite(L)
        if np.any((S > 0.5) & (~validL)): raise RuntimeError(f"success without latency {s}")
        sle_t = S * R
        lcsr_t = np.array([1.0 if (S[i] > 0.5 and validL[i] and L[i] <= 120.0) else 0.0 for i in range(len(S))])
        sl_t = np.where(S > 0.5, np.where(validL, S * L, 0.0), 0.0)
        map_sums["R"].append(np.bincount(map_idx, weights=R, minlength=M))
        map_sums["S"].append(np.bincount(map_idx, weights=S, minlength=M))
        map_sums["SLE"].append(np.bincount(map_idx, weights=sle_t, minlength=M))
        map_sums["LCSR120"].append(np.bincount(map_idx, weights=lcsr_t, minlength=M))
        map_sums["SL"].append(np.bincount(map_idx, weights=sl_t, minlength=M))
    rng = np.random.default_rng(BOOT_SEED)
    draw_idx = rng.integers(0, M, size=(BOOT_REPS, M))
    C = np.zeros((BOOT_REPS, M), dtype=np.float64)
    for b in range(BOOT_REPS): C[b] = np.bincount(draw_idx[b], minlength=M)
    N_b = C @ map_n
    mat = {k: np.stack(map_sums[k], axis=1) for k in map_sums}
    totals = {k: C @ mat[k] for k in mat}
    boot = {}
    boot["sr"] = totals["S"] / N_b[:, None]
    boot["sle"] = totals["SLE"] / N_b[:, None]
    boot["lcsr_120"] = totals["LCSR120"] / N_b[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot["l_succ_ms"] = np.where(totals["S"] > 0.5, totals["SL"] / totals["S"], np.nan)
    metric_point_key = {"sr": "sr", "sle": "sle", "lcsr_120": "lcsr_120", "l_succ_ms": "success_avg_single_step_latency_ms"}
    didx = {s: i for i, s in enumerate(dataset_ids)}
    summary_rows = []
    for i, s in enumerate(dataset_ids):
        for metric in BOOT_METRICS:
            arr = boot[metric][:, i]; arr = arr[np.isfinite(arr)]
            pt = metrics_by[s].get(metric_point_key[metric])
            lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (None, None)
            summary_rows.append({"strategy_key": s, "algorithm": DISPLAY[s], "metric": metric, "point": pt,
                                 "ci_low_95": float(lo) if lo is not None else None,
                                 "ci_high_95": float(hi) if hi is not None else None,
                                 "boot_mean": float(np.mean(arr)) if len(arr) else None,
                                 "boot_sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
                                 "n_boot": len(arr), "seed": BOOT_SEED, "replicates": BOOT_REPS})
    write_csv(DATA / "bootstrap_summary.csv", summary_rows)
    pair_rows = []
    def add_pair(scope, sA, sB, labelA=None, labelB=None):
        for metric in BOOT_METRICS:
            arrA = boot[metric][:, didx[sA]]; arrB = boot[metric][:, didx[sB]]
            good = np.isfinite(arrA) & np.isfinite(arrB); diff = arrA[good] - arrB[good]
            pA = metrics_by[sA].get(metric_point_key[metric]); pB = metrics_by[sB].get(metric_point_key[metric])
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
            pair_rows.append({"scope": scope, "strategy_key_A": sA, "strategy_key_B": sB,
                              "label_A": labelA or DISPLAY[sA], "label_B": labelB or DISPLAY[sB],
                              "metric": metric, "point_A": pA, "point_B": pB,
                              "diff_A_minus_B": float(pA - pB), "ci_low_95": float(lo), "ci_high_95": float(hi),
                              "p_boot_two_sided": p, "ci_excludes_0": bool(lo > 0 or hi < 0),
                              "direction": ("A_higher" if pA > pB else ("A_lower" if pA < pB else "equal"))})
    # full within-11 all pairs
    for i in range(len(STRATS)):
        for j in range(i + 1, len(STRATS)):
            add_pair("all_within_11", STRATS[i], STRATS[j])
    # focus 6 pairs
    focus_pairs = [("SWGA vs RAGA-SR", "swga", "raga_sr"),
                   ("SWGA vs Min-Latency", "swga", "min_latency"),
                   ("SWGA vs Max-Quality-SR", "swga", "max_quality_sr"),
                   ("PPO vs SWGA", "ppo", "swga"),
                   ("DQN vs SWGA", "dqn", "swga"),
                   ("Dueling DQN vs SWGA", "dueling_dqn", "swga")]
    focus_rows = []
    for label, a, b in focus_pairs:
        for metric in BOOT_METRICS:
            for r in pair_rows:
                if r["scope"] != "all_within_11" or r["metric"] != metric:
                    continue
                if r["strategy_key_A"] == a and r["strategy_key_B"] == b:
                    rr = dict(r); rr["focus_label"] = label; focus_rows.append(rr); break
                if r["strategy_key_A"] == b and r["strategy_key_B"] == a:
                    rr = dict(r)
                    rr["strategy_key_A"], rr["strategy_key_B"] = a, b
                    rr["label_A"], rr["label_B"] = r["label_B"], r["label_A"]
                    rr["point_A"], rr["point_B"] = r["point_B"], r["point_A"]
                    rr["diff_A_minus_B"] = -float(r["diff_A_minus_B"])
                    rr["ci_low_95"] = -float(r["ci_high_95"])
                    rr["ci_high_95"] = -float(r["ci_low_95"])
                    rr["direction"] = "A_higher" if rr["point_A"] > rr["point_B"] else ("A_lower" if rr["point_A"] < rr["point_B"] else "equal")
                    rr["focus_label"] = label
                    focus_rows.append(rr); break
    # multiple comparison correction: full family per metric (55 pairs) and focus family per metric (6 pairs)
    def correct(rows, family_cols, prefix):
        groups = defaultdict(list)
        for r in rows:
            key = tuple(r.get(c) for c in family_cols)
            groups[key].append(r)
        out = []
        for key, grp in groups.items():
            ps = np.array([r["p_boot_two_sided"] for r in grp], dtype=float); n = len(ps)
            order = np.argsort(ps, kind="mergesort")
            holm = np.empty(n); running = 0.0
            for rank, idx in enumerate(order):
                running = max(running, (n - rank) * ps[idx]); holm[idx] = min(1.0, running)
            bh = np.empty(n); running = 1.0
            for rank in range(n - 1, -1, -1):
                idx = order[rank]; running = min(running, ps[idx] * n / (rank + 1)); bh[idx] = min(1.0, running)
            for i, r in enumerate(grp):
                r[prefix + "p_holm"] = float(holm[i]); r[prefix + "p_bh"] = float(bh[i])
                r[prefix + "significant_holm_0.05"] = bool(holm[i] < 0.05 and r["ci_excludes_0"])
                r[prefix + "significant_bh_0.05"] = bool(bh[i] < 0.05 and r["ci_excludes_0"])
        return out
    correct(pair_rows, ["scope", "metric"], "")
    correct(focus_rows, ["focus_label", "metric"], "focus_")
    write_csv(DATA / "bootstrap_pairwise_all.csv", pair_rows)
    write_csv(DATA / "bootstrap_focus.csv", focus_rows)
    meta = {
        "schema": "K11A_SWGA_map_cluster_paired_bootstrap_v1", "generated_at": now_bjt(),
        "seed": BOOT_SEED, "replicates": BOOT_REPS, "cluster_unit": "map_id",
        "n_unique_maps": M, "unique_maps": unique_maps,
        "map_task_counts": {m: int(map_n[i]) for i, m in enumerate(unique_maps)},
        "method": "Paired nonparametric map-cluster bootstrap: sample 24 maps with replacement equally; identical sampled maps/tasks for all 11 policies; metrics recomputed from raw per-task rows; N_b varies per replicate.",
        "metrics": BOOT_METRICS, "confidence_interval": "95% percentile interval",
        "multiple_comparison": "Holm-Bonferroni and Benjamini-Hochberg within each (scope/metric) family (55 pairs full) and focus (focus_label/metric) family (6 pairs); significance requires adjusted p<0.05 and CI excluding 0",
        "p_value_definition": "two-sided bootstrap tail p=min(1,2*min(P(diff<=0),P(diff>=0))); resolution 1e-4",
        "limitations": [
            "DRL policies trained with a single training seed per algorithm; bootstrap quantifies task-sampling uncertainty only, not training seed variance.",
            "SWGA is a deterministic fixed heuristic with no training seed; its uncertainty here is only Val-Seen map/task sampling uncertainty.",
            "Val-Seen tasks from 24 maps; map-cluster bootstrap preserves within-map dependence but may still understate map-level generalization.",
            "Historical reused policies were evaluated previously under the same frozen env/task protocol; no reruns performed.",
        ],
    }
    (DATA / "bootstrap_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return meta, focus_rows, pair_rows


def prepare_figure_sources(ds, metrics_by, rows_out, behavior, boundary_summary, trade_all):
    # Fig1 six-panel source (11 policies)
    fig1 = []
    metric_defs = [("avg_original_reward", "avg_reward"), ("sr_pct", "sr_pct"),
                   ("success_mean_step_latency_ms", "success_avg_single_step_latency_ms"),
                   ("success_cumulative_latency_ms", "success_avg_cumulative_latency_ms"),
                   ("sle_x100", "sle_x100"), ("lcsr_120_pct", "lcsr_120_pct")]
    for s in STRATS:
        for mname, key in metric_defs:
            fig1.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                         "metric": mname, "value": metrics_by[s].get(key),
                         "checkpoint_episode": metrics_by[s].get("checkpoint_episode") if s in DRL else ""})
    # add checkpoint episode manually from ds rows (metrics_by from compute doesn't have)
    for r in fig1:
        s = r["strategy_key"]
        if s in DRL:
            r["checkpoint_episode"] = ds[s]["rows"][0].get("checkpoint_episode")
    write_csv(SRC / "fig1_source.csv", fig1)
    # Fig2 scatter source old3 and new4 (7 DRL + fixed points)
    for name, fixed_keys in (("old3", OLD3), ("new4", NEW4)):
        rows = []
        for s in DRL + fixed_keys:
            rows.append({"boundary_set": name, "strategy_key": s, "algorithm": DISPLAY[s],
                         "strategy_type": TYPE[s], "sr": float(metrics_by[s]["sr"]),
                         "sr_pct": float(metrics_by[s]["sr_pct"]),
                         "l_succ_ms": float(metrics_by[s]["success_avg_single_step_latency_ms"]),
                         "sle_x100": float(metrics_by[s]["sle_x100"])})
        write_csv(SRC / f"fig2_points_{name}.csv", rows)
    write_csv(SRC / "fig2_vs_boundary_source.csv", trade_all)
    # Fig3 SLE ranking source
    ranked = sorted(STRATS, key=lambda s: metrics_by[s]["sle"], reverse=True)
    rows = []
    for i, s in enumerate(ranked):
        rows.append({"rank": i + 1, "strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                     "sle": metrics_by[s]["sle"], "sle_x100": metrics_by[s]["sle_x100"]})
    write_csv(SRC / "fig3_sle_ranking_source.csv", rows)
    # Fig4 behavior source: expert shares + mec shares for 7 compared policies
    beh_policies = ["min_latency", "max_quality_sr", "raga_sr", "swga", "ppo", "dqn", "dueling_dqn"]
    exp_rows = []
    for s in beh_policies:
        for k in EXPERIMENT_ORDER:
            tot = behavior["policy_expert_shares"] [[x["strategy_key"] for x in behavior["policy_expert_shares"]].index(s)]
            exp_rows.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                             "expert_type": k, "count": tot[f"expert_count_{k}"],
                             "total_service_steps": tot["total_service_steps"],
                             "share": tot[f"expert_share_{k}"], "share_pct": tot[f"expert_share_{k}"] * 100.0})
    write_csv(SRC / "fig4_expert_shares_source.csv", exp_rows)
    mec_rows = []
    for s in beh_policies:
        for i in range(10):
            if behavior["mec_counts_available_by_policy"][s]:
                cnt = behavior["mec_counts"][s][i]; tot = behavior["policy_expert_shares"][[x["strategy_key"] for x in behavior["policy_expert_shares"]].index(s)]["total_service_steps"]
                mec_rows.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                                 "mec_node": i, "available": True, "count": cnt,
                                 "share": cnt / tot, "share_pct": 100.0 * cnt / tot})
            else:
                mec_rows.append({"strategy_key": s, "algorithm": DISPLAY[s], "strategy_type": TYPE[s],
                                 "mec_node": i, "available": False, "count": "", "share": "", "share_pct": ""})
    write_csv(SRC / "fig4_mec_shares_source.csv", mec_rows)
    # summary json
    best_by_sle = ranked[0]
    best_drl = max(DRL, key=lambda s: metrics_by[s]["sle"])
    best_fixed = max(NEW4, key=lambda s: metrics_by[s]["sle"])
    n_drl_beat_swga = sum(1 for s in DRL if metrics_by[s]["sle"] > metrics_by["swga"]["sle"])
    summary = {"generated_at": now_bjt(), "n_tasks": VAL_N, "strategies": STRATS,
               "best_sle_overall": {"strategy_key": best_by_sle, "algorithm": DISPLAY[best_by_sle], "sle": metrics_by[best_by_sle]["sle"]},
               "best_drl_sle": {"strategy_key": best_drl, "algorithm": DISPLAY[best_drl], "sle": metrics_by[best_drl]["sle"]},
               "best_fixed_sle": {"strategy_key": best_fixed, "algorithm": DISPLAY[best_fixed], "sle": metrics_by[best_fixed]["sle"]},
               "n_drl_sle_above_swga": int(n_drl_beat_swga),
               "sle_ranking": [{"rank": i + 1, "strategy_key": s, "algorithm": DISPLAY[s], "sle": metrics_by[s]["sle"], "sle_x100": metrics_by[s]["sle_x100"]} for i, s in enumerate(ranked)],
               "swga": {"sle": metrics_by["swga"]["sle"], "sle_x100": metrics_by["swga"]["sle_x100"],
                        "sr": metrics_by["swga"]["sr"], "avg_reward": metrics_by["swga"]["avg_reward"],
                        "success_avg_single_step_latency_ms": metrics_by["swga"]["success_avg_single_step_latency_ms"],
                        "success_avg_cumulative_latency_ms": metrics_by["swga"]["success_avg_cumulative_latency_ms"],
                        "n_success": metrics_by["swga"]["n_success"], "n_failure": metrics_by["swga"]["n_failure"]},
               "swga_sle_rank": ranked.index("swga") + 1,
               "boundary_summary_counts": {"old3": boundary_summary["counts_old3"], "new4": boundary_summary["counts_new4"]},
               "boundary_breakthrough_new4": boundary_summary["drl_breakthrough_new4"]}
    (DATA / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main():
    ds, tasks, expected_ids = load_and_export_datasets()
    metrics_by, rows_out, dec = build_metrics(ds)
    behavior = behavior_analysis(ds, metrics_by)
    boundary_summary, trade_all = boundary_analysis(metrics_by)
    bmeta, focus, pairs = map_cluster_bootstrap(ds, metrics_by, tasks)
    summary = prepare_figure_sources(ds, metrics_by, rows_out, behavior, boundary_summary, trade_all)
    # breakdown answers / key comparisons json
    m = metrics_by
    def d(a, b, k): return m[a][k] - m[b][k]
    answers = {
        "Q1_swga_vs_raga_sr_sr_gain_pp": (m["swga"]["sr"] - m["raga_sr"]["sr"]) * 100.0,
        "Q2_swga_vs_raga_sr_l_succ_delta_ms": m["swga"]["success_avg_single_step_latency_ms"] - m["raga_sr"]["success_avg_single_step_latency_ms"],
        "Q3_swga_sle": m["swga"]["sle"], "Q3_raga_sle": m["raga_sr"]["sle"],
        "Q3_swga_sle_minus_raga_sle": m["swga"]["sle"] - m["raga_sr"]["sle"],
        "Q3_swga_sle_gt_raga": bool(m["swga"]["sle"] > m["raga_sr"]["sle"]),
        "Q4_swga_expert_shares": behavior["swga"]["expert_shares"],
        "Q4_max_quality_sr_expert_shares": next(x for x in behavior["policy_expert_shares"] if x["strategy_key"] == "max_quality_sr"),
        "Q4_swga_vs_max_quality_expert_TV": behavior["swga_expert_distance_to_others"]["max_quality_sr"]["total_variation_distance"],
        "Q5_drl_vs_swga": {s: {"d_sle": m[s]["sle"] - m["swga"]["sle"], "d_sr_pp": (m[s]["sr"] - m["swga"]["sr"]) * 100.0,
                               "d_l_ms": m[s]["success_avg_single_step_latency_ms"] - m["swga"]["success_avg_single_step_latency_ms"],
                               "d_reward": m[s]["avg_reward"] - m["swga"]["avg_reward"]} for s in DRL},
        "Q6_n_drl_sle_above_swga": int(sum(1 for s in DRL if m[s]["sle"] > m["swga"]["sle"])),
        "Q6_drl_sle_above_swga_names": [DISPLAY[s] for s in DRL if m[s]["sle"] > m["swga"]["sle"]],
        "Q7_breakthrough_counts": {"old3": boundary_summary["counts_old3"], "new4": boundary_summary["counts_new4"]},
        "Q7_drl_breakthrough_new4": boundary_summary["drl_breakthrough_new4"],
        "Q7_drl_breakthrough_old3": boundary_summary["drl_breakthrough_old3"],
        "Q8_swga_metrics": {k: m["swga"][k] for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "sle", "sle_x100", "lcsr_120_pct", "n_success", "n_failure")},
        "Q9_ppo_vs_swga": {"d_sle": m["ppo"]["sle"] - m["swga"]["sle"], "d_sr_pp": (m["ppo"]["sr"] - m["swga"]["sr"]) * 100.0,
                           "d_l_ms": m["ppo"]["success_avg_single_step_latency_ms"] - m["swga"]["success_avg_single_step_latency_ms"],
                           "d_reward": m["ppo"]["avg_reward"] - m["swga"]["avg_reward"]},
        "Q10_dqn_vs_swga": {"d_sle": m["dqn"]["sle"] - m["swga"]["sle"], "d_sr_pp": (m["dqn"]["sr"] - m["swga"]["sr"]) * 100.0,
                            "d_l_ms": m["dqn"]["success_avg_single_step_latency_ms"] - m["swga"]["success_avg_single_step_latency_ms"],
                            "d_reward": m["dqn"]["avg_reward"] - m["swga"]["avg_reward"]},
        "Q10_dueling_vs_swga": {"d_sle": m["dueling_dqn"]["sle"] - m["swga"]["sle"], "d_sr_pp": (m["dueling_dqn"]["sr"] - m["swga"]["sr"]) * 100.0,
                                 "d_l_ms": m["dueling_dqn"]["success_avg_single_step_latency_ms"] - m["swga"]["success_avg_single_step_latency_ms"],
                                 "d_reward": m["dueling_dqn"]["avg_reward"] - m["swga"]["avg_reward"]},
        "bootstrap_focus": focus,
    }
    (DATA / "key_answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": True, "swga": summary["swga"], "swga_sle_rank": summary["swga_sle_rank"],
                      "best_sle": summary["best_sle_overall"], "breakthrough_counts": summary["boundary_summary_counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
