#!/usr/bin/env python3
"""DDPG-A Dev-300 C1 checkpoint screening selection (strict official C1 rule, no Val-Seen/SLE selection).

Exports each ep to repo dev300/ep{ep}/ and writes:
  dev300/all_6_checkpoint_metrics.csv
  dev300/c1_ranking_ddpg_a.csv
  dev300/c1_selected_checkpoint.json (+ c1_selected_ddpg_a.json alias)
  dev300/checkpoint_audit.json
  dev300/C1_SELECTION_REPORT.md
"""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
def R(p,d=None): return dc.read_json(p,d)

FIELDS = ["algorithm", "Algorithm", "episode", "checkpoint_sha256", "checkpoint_path", "dev300_n", "dev300_audit_pass", "dev300_c1_score",
          "avg_reward", "sr", "sr_pct", "n_success", "n_failure", "n_zero_service", "success_avg_single_step_latency_ms",
          "success_avg_cumulative_latency_ms", "sle", "sle_independent_formula", "sle_formula_error",
          "step_weighted_success_latency_ms_supplementary", "mean_power_w", "mean_bandwidth_mhz",
          "power_sat90", "power_sat95", "power_sat99", "bandwidth_sat90", "bandwidth_sat95", "bandwidth_sat99",
          "joint_sat90", "joint_sat95", "joint_sat99", "joint_exact_max", "mean_task_total_energy_j", "max_task_total_energy_j",
          "min_remaining_energy_j", "mean_transmission_energy_j", "mean_hovering_energy_j", "mean_encoding_energy_j",
          "mean_service_energy_j", "mean_motion_energy_j", "mean_forward_energy_j", "mean_turn_energy_j",
          "energy_constraint_violation_total", "deadline_violation_total", "invalid_mec_action_total", "oob_total",
          "success_mean_task_energy_j", "failure_mean_task_energy_j", "mean_battery_usage_ratio", "max_battery_usage_ratio",
          "mec_node_selection_counts", "mec_node_selection_fractions", "expert_selection_counts",
          "candidate_resource_illegal_steps", "resource_index_mismatch_steps", "termination_reasons",
          "c1_rank", "selected"]


def mean_of(rows, k, subset=None):
    vals = [float(r[k]) for r in rows if (subset is None or bool(r["success"]) == subset) and isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
    return float(np.mean(vals)) if vals else None


def validate_rows(rows, tasks, ep, ck_sha):
    errs = []
    if len(rows) != 300: errs.append(f"rows {len(rows)} != 300")
    if len(tasks) != 300: errs.append("manifest n != 300")
    ids = [str(r.get("task_id")) for r in rows]; exp = [str(t["episode_id"]) for t in tasks]
    if len(set(ids)) != len(ids): errs.append("duplicate task ids")
    if ids != exp: errs.append("task id/order mismatch vs dev300 manifest")
    for i, r in enumerate(rows):
        if int(r.get("order_idx", -1)) != i: errs.append(f"order_idx mismatch {i}"); break
        if int(r.get("task_index", -1)) != int(tasks[i]["index"]): errs.append(f"task_index mismatch {i}"); break
        if r.get("split") != "dev300" or r.get("algorithm") != "ddpg_a": errs.append(f"split/algo mismatch {i}"); break
        if int(r.get("checkpoint_episode", -1)) != int(ep) or r.get("checkpoint_sha256") != ck_sha: errs.append(f"checkpoint mismatch {i}"); break
        if bool(r["success"]) and not int(r["valid_mec_service_count"]) > 0: errs.append(f"success T=0 {i}"); break
        if not bool(r["success"]) and int(r["valid_mec_service_count"]) <= 0 and abs(float(r["actual_episode_reward"])) > 1e-10: errs.append(f"zero-service reward {i}"); break
        D = float(r["cumulative_e2e_ms"]); T = int(r["valid_mec_service_count"]); L = r.get("avg_single_step_latency_ms")
        if T > 0 and (L is None or abs(float(L) - D / T) > 1e-7): errs.append(f"latency identity {i}"); break
        S = 1.0 if r["success"] else 0.0
        formula = 0.1 * S + 0.9 * (1.0 - (D / T) / 400.0) if T > 0 else 0.0
        if abs(formula - float(r["actual_episode_reward"])) > 1e-7: errs.append(f"reward identity {i}"); break
        if abs(float(r["actual_episode_reward"]) - float(r["formula_episode_reward"])) > 1e-7: errs.append(f"formula field {i}"); break
        if abs(float(r["total_task_energy_j"]) + float(r["remaining_energy_j"]) - float(r["initial_energy_j"])) > 1e-5: errs.append(f"energy identity {i}"); break
        if abs(float(r["total_task_energy_j"]) - float(r["service_energy_j"]) - float(r["motion_energy_j"])) > 1e-5: errs.append(f"service+motion energy identity {i}"); break
        if int(r.get("deadline_violation_count", 0)) != 0 or int(r.get("energy_budget_violation_count", 0)) != 0 or int(r.get("invalid_mec_action_count", 0)) != 0: errs.append(f"constraint violation {i}"); break
        if int(r.get("power_bandwidth_oob_steps", 0)) != 0: errs.append(f"oob {i}"); break
        diag = r.get("ddpg_a_candidate_diagnostics") or {}
        # candidate_resource_illegal_steps is verified independently from step log with physical tolerance (see audit_candidate_steps);
        # immediately reject any resource-index mismatch reported by worker.
        if int(diag.get("resource_index_mismatch_steps", 0)) != 0: errs.append(f"resource index mismatch {i}"); break
    return errs


def audit_candidate_steps(ep, expected_steps):
    """Independent step-level audit of candidate resource legality with physical tolerance and selected-node resource index match."""
    import gzip
    p = dc.server_job_dir("dev300", "ddpg_a", ep) / "steps.jsonl.gz"
    n = 0; strict_bad = 0; tol_bad = 0; mismatch = 0; max_over_p = 0.0; max_over_b = 0.0; bad_tasks = set()
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            r = json.loads(ln)
            if str(r.get("kind")) != "service": continue
            n += 1
            raw = r.get("raw_policy_output") or {}; nP = raw.get("node_power_w"); nB = raw.get("node_bandwidth_hz"); mask = raw.get("feasible_mask")
            if isinstance(nP, list) and isinstance(nB, list) and isinstance(mask, list):
                for j in range(10):
                    if float(mask[j]) > 0.5:
                        pj = float(nP[j]); bj = float(nB[j])
                        if pj < 0.05 - 1e-9 or pj > 0.2 + 1e-8 or bj < 2e6 - 1 or bj > 1e7 + 1:
                            strict_bad += 1; bad_tasks.add(str(r.get("task_id"))); max_over_p = max(max_over_p, max(0.0, 0.05 - pj, pj - 0.2)); max_over_b = max(max_over_b, max(0.0, 2e6 - bj, bj - 1e7))
                        if pj < 0.05 - 1e-6 or pj > 0.2 + 1e-6 or bj < 2e6 - 1 or bj > 1e7 + 1: tol_bad += 1
                mec = int(r["selected_mec"]); P = float(r["selected_power_w"]); B = float(r["selected_bandwidth_hz"])
                if abs(float(nP[mec]) - P) > 2e-6 or abs(float(nB[mec]) - B) > 2.0: mismatch += 1
    return {"step_log": str(p), "n_service_steps": n, "service_steps_match": n == expected_steps,
            "candidate_legality_old_tight_1e-8_count": strict_bad, "candidate_legality_physical_tol_1e-6_count": tol_bad,
            "max_float32_upper_bound_exceed_power_w": max_over_p, "max_float32_upper_bound_exceed_bandwidth_hz": max_over_b,
            "affected_task_ids_tight_tolerance": sorted(bad_tasks), "resource_index_mismatch_count": mismatch,
            "all_passed": bool(n == expected_steps and tol_bad == 0 and mismatch == 0)}


def checkpoint_audit(ep):
    out = dc.server_job_dir("dev300", "ddpg_a", ep); tasks, mpath, msha, isha = dc.load_tasks("dev300")
    chk_path = dc.ckpt_path("ddpg_a", ep); chk_sha = dc.sha256_file(chk_path) if chk_path.exists() else None
    cfg_sha = dc.ckpt_entry("ddpg_a", ep)["sha256"]
    DONE = (out / "DONE").exists(); comp = dc.read_json(out / "complete.json", {}) or {}; meta = dc.read_json(out / "run_meta.json", {}) or {}
    jp = out / "journal.jsonl"; rows = dc.read_journal(jp, drop_partial=True) if jp.exists() else []
    errs = []
    if not DONE: errs.append("DONE_missing")
    if not jp.exists(): errs.append("journal_missing")
    if len(rows) != 300: errs.append(f"rows_{len(rows)}!=300")
    if comp.get("n_rows") != 300: errs.append(f"complete_n_{comp.get('n_rows')}!=300")
    if chk_sha != cfg_sha: errs.append("checkpoint_sha_mismatch_config")
    if comp.get("checkpoint_sha256") != chk_sha: errs.append("complete_checkpoint_sha_mismatch")
    if meta.get("checkpoint_sha256") != chk_sha: errs.append("run_meta_checkpoint_sha_mismatch")
    if meta.get("manifest_sha256") != msha: errs.append("manifest_sha_mismatch")
    if meta.get("max_tasks_smoke"): errs.append("smoke_not_formal")
    if rows:
        errs += validate_rows(rows, tasks, ep, chk_sha)
    metrics = {}
    if len(rows) == 300 and not [e for e in errs if e.startswith("metrics")]:
        try: metrics = dc.compute_metrics(rows)
        except Exception as e: errs.append(f"metrics_error:{e}")
    if comp.get("metrics") and metrics:
        em = comp.get("metrics") or {}
        for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "sle"):
            av = em.get(k); bv = metrics.get(k)
            if av is None or bv is None or abs(float(av) - float(bv)) > 1e-9: errs.append(f"complete_metric_mismatch_{k}")
    load_rep = (meta.get("agent_load_report") or {}) or (comp.get("agent_load_report") or {})
    strict_ok = all((load_rep.get(k) or {}).get("strict") for k in ("pi", "pit", "q", "qt"))
    if not strict_ok:
        # running workers started before run_meta extension: fall back to independent Stage0 strict-load audit record for this exact checkpoint SHA
        det=R(dc.AUDIT/"ddpg_a_deterministic_action_test.json",{}) or {}
        rec=next((x for x in (det.get("strict_load_all_six") or []) if int(x.get("episode",-1))==int(ep)),None)
        strict_ok=bool(rec and rec.get("all_strict_ok") and rec.get("sha256")==chk_sha and rec.get("metadata_ok"))
        meta_load_source="audit_strict_load_record"
    else:
        meta_load_source="run_meta_agent_load_report"
    if not strict_ok: errs.append("strict_load_report_missing_or_failed")
    steps_audit = audit_candidate_steps(ep, int(sum(int(r["valid_mec_service_count"]) for r in rows))) if len(rows) == 300 else {"all_passed": False, "error": "rows!=300"}
    if not steps_audit.get("all_passed"): errs.append("candidate_step_audit_failed")
    return {"ok": len(errs) == 0, "errors": errs, "rows": rows, "metrics": metrics, "out_dir": str(out), "checkpoint_sha256": chk_sha,
            "complete": comp, "tasks_sha": msha, "task_ids_sha": isha, "strict_load_ok": strict_ok, "candidate_step_audit": steps_audit}


def summarize_row(ep, aud):
    m = aud["metrics"]; rows = aud["rows"]
    el = [float(r["total_task_energy_j"]) for r in rows]; rem = [float(r["remaining_energy_j"]) for r in rows]
    reasons = Counter(str(r.get("termination_reason")) for r in rows)
    succ = [r for r in rows if bool(r["success"])]; fail = [r for r in rows if not bool(r["success"])]
    flags_keys = ("energy_budget_violation_count", "deadline_violation_count", "invalid_mec_action_count", "power_bandwidth_oob_steps")
    ev = sum(int(r.get("energy_budget_violation_count", 0)) for r in rows)
    dv = sum(int(r.get("deadline_violation_count", 0)) for r in rows)
    inv = sum(int(r.get("invalid_mec_action_count", 0)) for r in rows)
    oob = sum(int(r.get("power_bandwidth_oob_steps", 0)) for r in rows)
    # MEC node selection distribution: exact step-level aggregate from each row's service step counts
    mec_counts = Counter(); exp_counts = Counter()
    for r in rows:
        for k, v in (r.get("selected_mec_counts") or {}).items():
            try: mec_counts[str(int(k))] += int(v or 0)
            except Exception: pass
        for k, v in (r.get("selected_expert_counts") or {}).items(): exp_counts[str(k)] += int(v or 0)
    mec_tot = sum(mec_counts.values())
    mec_dist = {str(i): int(mec_counts.get(str(i), 0)) for i in range(10)}
    mec_frac = {str(i): (float(mec_counts.get(str(i), 0)) / mec_tot if mec_tot else None) for i in range(10)}
    diags = [r.get("ddpg_a_candidate_diagnostics") or {} for r in rows]
    cand_illegal = sum(int(d.get("candidate_resource_illegal_steps", 0)) for d in diags)
    res_mismatch = sum(int(d.get("resource_index_mismatch_steps", 0)) for d in diags)
    return {
        "algorithm": "ddpg_a", "Algorithm": "DDPG-A", "episode": int(ep), "checkpoint_sha256": aud["checkpoint_sha256"],
        "checkpoint_path": str(dc.ckpt_path("ddpg_a", ep)), "dev300_n": len(rows), "dev300_audit_pass": aud["ok"],
        "dev300_c1_score": m.get("avg_reward"), "avg_reward": m.get("avg_reward"), "sr": m.get("sr"), "sr_pct": m.get("sr_pct"),
        "n_success": m.get("n_success"), "n_failure": m.get("n_failure"), "n_zero_service": m.get("n_zero_service"),
        "success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
        "success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
        "sle": m.get("sle"), "sle_independent_formula": m.get("sle_independent_formula"), "sle_formula_error": m.get("sle_formula_error"),
        "step_weighted_success_latency_ms_supplementary": m.get("step_weighted_success_latency_ms_supplementary"),
        "mean_power_w": mean_of(rows, "mean_power_w"), "mean_bandwidth_mhz": mean_of(rows, "mean_bandwidth_mhz"),
        "power_sat90": mean_of(rows, "task_power_sat90"), "power_sat95": mean_of(rows, "task_power_sat95"), "power_sat99": mean_of(rows, "task_power_sat99"),
        "bandwidth_sat90": mean_of(rows, "task_bandwidth_sat90"), "bandwidth_sat95": mean_of(rows, "task_bandwidth_sat95"), "bandwidth_sat99": mean_of(rows, "task_bandwidth_sat99"),
        "joint_sat90": mean_of(rows, "task_joint_sat90"), "joint_sat95": mean_of(rows, "task_joint_sat95"), "joint_sat99": mean_of(rows, "task_joint_sat99"),
        "joint_exact_max": mean_of(rows, "task_joint_exact_max"),
        "mean_task_total_energy_j": float(np.mean(el)) if el else None, "max_task_total_energy_j": float(np.max(el)) if el else None,
        "min_remaining_energy_j": float(np.min(rem)) if rem else None,
        "mean_transmission_energy_j": mean_of(rows, "transmission_energy_j"), "mean_hovering_energy_j": mean_of(rows, "hovering_energy_j"),
        "mean_encoding_energy_j": mean_of(rows, "encoding_energy_j"), "mean_service_energy_j": mean_of(rows, "service_energy_j"),
        "mean_motion_energy_j": mean_of(rows, "motion_energy_j"), "mean_forward_energy_j": mean_of(rows, "forward_energy_j"),
        "mean_turn_energy_j": mean_of(rows, "turn_energy_j"),
        "energy_constraint_violation_total": int(ev), "deadline_violation_total": int(dv), "invalid_mec_action_total": int(inv), "oob_total": int(oob),
        "success_mean_task_energy_j": float(np.mean([float(r["total_task_energy_j"]) for r in succ])) if succ else None,
        "failure_mean_task_energy_j": float(np.mean([float(r["total_task_energy_j"]) for r in fail])) if fail else None,
        "mean_battery_usage_ratio": mean_of(rows, "battery_usage_ratio"), "max_battery_usage_ratio": max([float(r["battery_usage_ratio"]) for r in rows]) if rows else None,
        "mec_node_selection_counts": json.dumps(mec_dist, ensure_ascii=False), "mec_node_selection_fractions": json.dumps(mec_frac, ensure_ascii=False),
        "expert_selection_counts": json.dumps(dict(exp_counts), ensure_ascii=False),
        "candidate_resource_illegal_steps": int(cand_illegal), "resource_index_mismatch_steps": int(res_mismatch),
        "termination_reasons": json.dumps(dict(reasons), ensure_ascii=False),
    }


def export_ep_repo(ep, aud):
    d = dc.DEV / f"ep{ep}"; d.mkdir(parents=True, exist_ok=True)
    src = Path(aud["out_dir"])
    # copy journal / meta / state / complete; write task_results.csv from journal rows
    for nm in ("journal.jsonl", "run_meta.json", "state.json", "complete.json", "metrics.json"):
        p = src / nm
        if p.exists(): shutil.copy2(p, d / nm)
    comp = dc.read_json(src / "complete.json", {}) or {}
    if not (d / "complete.json").exists(): dc.write_json_atomic(d / "complete.json", comp)
    (d / "metrics.json").write_text(json.dumps({"time": dc.now_bjt(), "algorithm": "ddpg_a", "episode": int(ep), "n": len(aud["rows"]),
                                                "metrics": aud["metrics"], "checkpoint_sha256": aud["checkpoint_sha256"]}, ensure_ascii=False, indent=2) + "\n")
    rows_csv = []
    for r in aud["rows"]:
        r2 = dict(r)
        for k, v in list(r2.items()):
            if isinstance(v, (dict, list)): r2[k] = json.dumps(v, ensure_ascii=False)
        rows_csv.append(r2)
    if rows_csv:
        cols = list(rows_csv[0].keys())
        dc.write_csv(d / "task_results.csv", rows_csv, fieldnames=cols)
    dc.write_json_atomic(d / "candidate_step_audit.json", aud.get("candidate_step_audit", {}))
    return str(d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--algorithm", choices=["ddpg_a"], default="ddpg_a"); args = ap.parse_args()
    dc.ensure_dirs()
    audits = {}; entries = []; missing = []
    for ep in dc.EPS:
        aud = checkpoint_audit(ep)
        audits[ep] = {"ok": aud["ok"], "errors": aud["errors"], "checkpoint_sha256": aud["checkpoint_sha256"], "out_dir": aud["out_dir"],
                      "strict_load_ok": aud["strict_load_ok"], "rows": len(aud["rows"]), "tasks_sha": aud["tasks_sha"],
                      "candidate_step_audit": aud.get("candidate_step_audit")}
        if not aud["ok"]:
            missing.append({"episode": ep, "errors": aud["errors"]}); continue
        export_ep_repo(ep, aud)
        entries.append(summarize_row(ep, aud))
    audit_out = {"time": dc.now_bjt(), "algorithm": "ddpg_a", "candidate_episodes": dc.EPS, "completed": len(entries),
                 "all_6_ok": len(entries) == 6, "missing": missing, "checkpoints": {str(ep): audits[ep] for ep in dc.EPS},
                 "dev300_manifest_sha256": dc.CONFIG["task_manifests"]["dev300"]["sha256"], "val_seen_used_for_selection": False}
    dc.write_json_atomic(dc.DEV / "checkpoint_audit.json", audit_out)
    if len(entries) != 6:
        # write partial all metrics if any, never lock selection
        if entries: dc.write_csv(dc.DEV / "all_6_checkpoint_metrics.csv", entries, fieldnames=[k for k in FIELDS if k not in ("c1_rank", "selected")])
        print(json.dumps({"ready": False, "completed": len(entries), "missing": missing}, ensure_ascii=False)); return 2
    def key(e):
        lat = e["success_avg_single_step_latency_ms"] if e["success_avg_single_step_latency_ms"] is not None else float("inf")
        return (-float(e["dev300_c1_score"]), -float(e["sr"]), float(lat), int(e["episode"]))
    ranked = sorted(entries, key=key)
    for i, e in enumerate(ranked, 1): e["c1_rank"] = i; e["selected"] = bool(i == 1)
    best = ranked[0]
    rows_sorted = ranked
    dc.write_csv(dc.DEV / "all_6_checkpoint_metrics.csv", rows_sorted, fieldnames=FIELDS)
    dc.write_csv(dc.DEV / "c1_ranking_ddpg_a.csv", rows_sorted, fieldnames=FIELDS)
    res = {"ready": True, "experiment": dc.EXP, "algorithm": "ddpg_a", "label": "DDPG-A",
           "criterion": "C1 max full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks",
           "tie_rule": "higher SR -> lower successful-task avg single-step latency ms -> lower episode",
           "selected_episode": int(best["episode"]), "selected_checkpoint": best["checkpoint_path"],
           "selected_checkpoint_sha256": best["checkpoint_sha256"],
           "selected_checkpoint_experiment": "K12-Joint-E",
           "selected_metrics": {k: best.get(k) for k in ["dev300_c1_score", "avg_reward", "sr", "sr_pct", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "sle"]},
           "all_candidates_ranked": [{k: e.get(k) for k in FIELDS} for e in ranked],
           "generated_at": dc.now_bjt(), "val_seen_used_for_selection": False, "sle_used_for_selection": False, "sr_gate_used": False,
           "dev300_manifest_sha256": dc.CONFIG["task_manifests"]["dev300"]["sha256"]}
    res_core = dict(res)
    res["by_algorithm"] = {"ddpg_a": res_core}
    dc.write_json_atomic(dc.DEV / "c1_selected_checkpoint.json", res)
    dc.write_json_atomic(dc.DEV / "c1_selected_ddpg_a.json", res)
    dc.write_json_atomic(dc.SERVER_ROOT / "dev300" / "c1_selected_checkpoint.json", res)
    # report
    L = ["# K12-Joint-E-DDPG-A-Eval Dev-300 C1 Selection Report", "", f"- Generated: {dc.now_bjt()} (Beijing)",
         "- Official C1 rule: maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie-break: higher SR, lower successful-task avg single-step latency ms, lower episode. No SLE/SR gate/Val-Seen used.", "",
         "## Selected checkpoint", "",
         f"- **DDPG-A Ep{best['episode']}** — Dev-300 Avg Reward = {best['dev300_c1_score']:.10f}; SR = {best['sr_pct']:.4f}% ({best['n_success']}/300); success single-step latency = {best['success_avg_single_step_latency_ms']:.6f} ms; cumulative = {best['success_avg_cumulative_latency_ms']:.6f} ms; SLE = {best['sle']:.8f}; SHA256 `{best['checkpoint_sha256']}`.", "",
         "## All six candidate checkpoints (ranked)", "",
         "| Rank | Ep | Avg Reward | SR% | Single L(ms) | Cumulative L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | Mean Energy(J) | Max Energy(J) | TX Energy(J) | Selected |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in ranked:
        L.append(f"| {e['c1_rank']} | {e['episode']} | {e['dev300_c1_score']:.8f} | {e['sr_pct']:.2f} | {e['success_avg_single_step_latency_ms']:.4f} | {e['success_avg_cumulative_latency_ms']:.2f} | {e['sle']:.6f} | {e['mean_power_w']:.4f} | {e['mean_bandwidth_mhz']:.4f} | {e['joint_sat95']*100:.2f}% | {e['mean_task_total_energy_j']:.2f} | {e['max_task_total_energy_j']:.2f} | {e['mean_transmission_energy_j']:.5f} | {e['selected']} |")
    L += ["", "## Audit and integrity", "",
          f"- All 6 checkpoint audits passed: {audit_out['all_6_ok']}; each has 300 unique Dev-300 tasks in exact manifest order; reward identity, latency identity D/T, energy identities, 360000J budget, zero constraint violations, strict load report verified; candidate resource index illegal=0, mismatch=0.",
          f"- Dev-300 manifest SHA256 `{dc.CONFIG['task_manifests']['dev300']['sha256']}`; Val-Seen was not used for selection.",
          "- Files: `dev300/all_6_checkpoint_metrics.csv`, `dev300/c1_ranking_ddpg_a.csv`, `dev300/c1_selected_checkpoint.json`, `dev300/checkpoint_audit.json`, `dev300/ep{3500..6000}/`.", ""]
    dc.write_text_atomic(dc.DEV / "C1_SELECTION_REPORT.md", "\n".join(L))
    print(json.dumps({"ready": True, "selected_episode": int(best["episode"]), "selected_checkpoint_sha256": best["checkpoint_sha256"],
                      "dev300_c1_score": best["dev300_c1_score"], "sr": best["sr"], "latency": best["success_avg_single_step_latency_ms"], "sle": best["sle"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
