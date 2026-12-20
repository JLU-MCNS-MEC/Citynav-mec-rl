#!/usr/bin/env python3
"""K12-B full evaluation analysis: Dev-300 candidates/C1, Val-Seen metrics,
expert-action & MEC-selection diagnostics, paired bootstrap, historical
K11-A/K12-A/K11-D/heuristics comparisons (read-only), Pareto/LCSR."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as kb
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file
from k10_common import ref_k10a
ROOT = kb.K12B_ROOT; DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
ALGOS = kb.ALGOS; DISPLAY = kb.ALGO_DISPLAY; EPS = kb.EPS; EXPERT_ORDER = kb.EXPERT_ORDER
K11_EXT_ROOT = kb.K11_EXT_ROOT; K11E_ROOT = kb.K11E_ROOT; K12A_ROOT = kb.K12A_ROOT


def write_csv(path, rows, fieldnames=None):
    if not rows: return
    fn = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else ("{:.10g}".format(v) if isinstance(v, (float, np.floating)) else v)) for k, v in r.items() if k in fn})


def safe_audit(rows, tasks, split, ep=None, sha=None):
    try:
        return audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=sha)
    except Exception as e:
        return {"audit_pass": False, "errors": [str(e)], "max_reward_error": None,
                "max_history_before_error": None, "max_history_after_error": None,
                "metrics": compute_metrics(rows) if rows else compute_metrics([])}


def read_job(jd, tasks, split, ep=None, sha=None):
    jp = Path(jd) / "journal.jsonl"
    if not jp.exists(): return None, None, jp
    rows = read_journal(jp)
    eep = int(ep) if ep is not None else (rows[0].get("checkpoint_episode") if rows else None)
    esha = sha if sha else (rows[0].get("checkpoint_sha256") if rows else None)
    return rows, safe_audit(rows, tasks, split, eep, esha), jp


def paired_stats(rows_a, rows_b, name, resamples=2000, seed=42):
    if rows_a is None or rows_b is None or len(rows_a) != len(rows_b): return None
    a = {int(r.get("order_idx", i)): r for i, r in enumerate(rows_a)}
    b = {int(r.get("order_idx", i)): r for i, r in enumerate(rows_b)}
    if set(a) != set(b): return None
    idx = sorted(a)
    ra = np.asarray([float(a[i]["actual_episode_reward"]) for i in idx], float)
    rb = np.asarray([float(b[i]["actual_episode_reward"]) for i in idx], float)
    sa = np.asarray([1.0 if bool(a[i]["success"]) else 0.0 for i in idx], float)
    sb = np.asarray([1.0 if bool(b[i]["success"]) else 0.0 for i in idx], float)
    La = np.asarray([float(a[i]["avg_single_step_latency_ms"]) if bool(a[i]["success"]) and a[i].get("avg_single_step_latency_ms") is not None else np.nan for i in idx], float)
    Lb = np.asarray([float(b[i]["avg_single_step_latency_ms"]) if bool(b[i]["success"]) and b[i].get("avg_single_step_latency_ms") is not None else np.nan for i in idx], float)
    common = (sa > 0.5) & (sb > 0.5) & np.isfinite(La) & np.isfinite(Lb)
    rng = np.random.default_rng(seed); n = len(idx)
    boot_r = []; boot_sr = []; boot_l = []
    for _ in range(resamples):
        ii = rng.integers(0, n, n)
        boot_r.append(float(rb[ii].mean() - ra[ii].mean()))
        boot_sr.append(float(sb[ii].mean() - sa[ii].mean()))
        cc = common[ii]
        if cc.any(): boot_l.append(float((Lb[ii][cc] - La[ii][cc]).mean()))
    both = int(((sa > 0.5) & (sb > 0.5)).sum()); only_a = int(((sa > 0.5) & (sb <= 0.5)).sum())
    only_b = int(((sa <= 0.5) & (sb > 0.5)).sum()); bothfail = int(n - both - only_a - only_b)
    def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x else None
    return {"name": name, "n": n, "baseline": "rows_a", "comparison": "rows_b",
            "both_success": both, "only_baseline_success": only_a, "only_comparison_success": only_b, "both_fail": bothfail,
            "avg_reward_diff_comparison_minus_baseline": float(rb.mean() - ra.mean()),
            "avg_reward_diff_ci95_task": ci(boot_r), "sr_diff_comparison_minus_baseline": float(sb.mean() - sa.mean()),
            "sr_diff_ci95_task": ci(boot_sr), "common_success_n": int(common.sum()),
            "common_success_latency_diff_comparison_minus_baseline_ms": (float((Lb[common] - La[common]).mean()) if common.any() else None),
            "common_success_latency_diff_ci95_task": ci(boot_l)}


def base_row(exp, group, split, variant, strategy, sname, algo, ep, alpha, m, aud, jp, ck_sha, rsrc):
    return {"experiment": exp, "group": group, "split": split, "variant": variant, "strategy": strategy,
            "strategy_name": sname, "algorithm": algo, "checkpoint_episode": ep if ep is not None else "",
            "alpha": alpha if alpha is not None else "", "n": m.get("n"), "n_success": m.get("n_success"),
            "n_failure": m.get("n_failure"), "n_zero_service": m.get("n_zero_service"),
            "avg_reward": m.get("avg_reward"), "sr": m.get("sr"),
            "success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
            "success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
            "success_avg_cumulative_latency_s": m.get("success_avg_cumulative_latency_s"),
            "lcsr_100": m.get("lcsr_100"), "lcsr_120": m.get("lcsr_120"), "lcsr_150": m.get("lcsr_150"),
            "lcsr_200": m.get("lcsr_200"), "lcsr_primary": m.get("lcsr_primary"),
            "checkpoint_sha256": ck_sha or "", "audit_pass": bool(aud.get("audit_pass")),
            "max_reward_error": aud.get("max_reward_error"),
            "max_history_error": max(aud.get("max_history_before_error") or 0.0, aud.get("max_history_after_error") or 0.0),
            "source_journal": str(jp) if jp else "", "result_source": rsrc}


def ext_row(r, exp, group, variant):
    keys = ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
            "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200", "lcsr_primary"]
    m = {k: (float(r[k]) if r.get(k) not in ("", None) else None) for k in keys}
    d = base_row(exp, group, r.get("split"), variant, r.get("strategy"), r.get("strategy_name"),
                 r.get("algorithm"), r.get("checkpoint_episode") or None,
                 r.get("alpha") if r.get("alpha") not in ("", None) else None,
                 m, {"audit_pass": str(r.get("audit_pass")) in ("True", "true"), "max_reward_error": None},
                 r.get("source_journal"), r.get("checkpoint_sha256"), r.get("result_source"))
    for k, src in [("n", "n"), ("n_success", "n_success"), ("n_failure", "n_failure")]:
        d[k] = int(float(r[src])) if r.get(src) not in ("", None) else None
    d["n_zero_service"] = int(float(r.get("n_zero_service", 0))) if r.get("n_zero_service") not in ("", None) else 0
    return d


def pareto_front(points, xkey="success_avg_single_step_latency_ms", ykey="sr"):
    valid = [p for p in points if p.get(xkey) is not None and p.get(ykey) is not None]
    front = []
    for p in valid:
        dom = False
        for q in valid:
            if q is p: continue
            xp, yp, xq, yq = float(p[xkey]), float(p[ykey]), float(q[xkey]), float(q[ykey])
            if xq <= xp and yq >= yp and (xq < xp or yq > yp):
                dom = True; break
        if not dom: front.append(p)
    front.sort(key=lambda p: float(p[xkey]))
    return front


def main():
    tasks_dev, _, mdev = kb.load_tasks("dev300"); tasks_val, _, mval = kb.load_tasks("val_seen")
    all_rows = []; curves = []; selections = {}; c1_table = []; diag_dev = {}; diag_val = {}
    expert_rows = []; mec_rows = []; regret_rows = []; paired_val = {}; paired_dev = {}
    k12b_dev_rows = {}; k12b_val_rows = {}
    for a in ALGOS:
        sel_p = DATA / f"selection_{a}.json"
        if not sel_p.exists(): raise SystemExit(f"missing selection_{a}.json")
        sel = json.loads(sel_p.read_text()); selections[a] = sel
        if not sel.get("ready"): raise SystemExit(f"selection {a} not ready")
        sel_ep = int(sel["selected_episode"])
        for ep in EPS:
            jd = ROOT / "dev300" / a / f"ep{ep}"
            rows, aud, jp = read_job(jd, tasks_dev, "dev300", ep=ep)
            if rows is None or aud is None or not aud.get("audit_pass") or len(rows) != 300:
                raise SystemExit(f"K12-B dev300 invalid {a} ep{ep} rows={len(rows) if rows else 0} aud={aud.get('audit_pass') if aud else None}")
            m = aud["metrics"]; comp = json.loads((jd / "complete.json").read_text()); dg = comp.get("diagnostics", {})
            ck_path = kb.checkpoint_path(a, ep); ck_sha = rows[0].get("checkpoint_sha256")
            if not ck_path.exists() or sha256_file(ck_path) != ck_sha: raise SystemExit(f"checkpoint sha mismatch {a} ep{ep}")
            rr = base_row("K12-B", "k12b_dev300_all_candidates", "dev300", "K12-B", a, DISPLAY[a], a, ep, None, m, aud, jp, ck_sha, "K12-B continuous Dev-300 candidate")
            se = dg.get("same_expert", {}); sl = dg.get("state_latency", {})
            rr.update({"expert_top1_share": dg.get("top1_expert_share"), "expert_top2_share": dg.get("top2_expert_share"),
                       "expert_entropy_H": dg.get("expert_action_entropy_H"), "expert_entropy_norm": dg.get("expert_action_entropy_norm"),
                       "expert_effective_actions": dg.get("expert_effective_actions_N_eff"), "expert_HHI": dg.get("expert_action_HHI"),
                       "used_experts": dg.get("used_experts_at_least_once"),
                       "same_expert_min_selection_rate": se.get("min_selection_rate"),
                       "same_expert_regret_mean_ms": se.get("regret_mean_ms"), "same_expert_regret_p95_ms": se.get("regret_p95_ms"),
                       "same_expert_regret_max_ms": se.get("regret_max_ms"),
                       "mapping_mismatch_count": dg.get("mapping_mismatch_count"), "infeasible_selection_count": dg.get("infeasible_selection_count"),
                       "state_latency_identity_max_error_ms": sl.get("identity_max_abs_error_ms")})
            all_rows.append(rr)
            c1_table.append({"variant": "K12-B", "algorithm": a, "checkpoint_episode": ep,
                             "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                             "dev300_n": len(rows), "dev300_audit_pass": aud["audit_pass"],
                             "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
                             "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                             "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                             "dev300_lcsr_100": m["lcsr_100"], "dev300_lcsr_120": m["lcsr_120"],
                             "dev300_lcsr_150": m["lcsr_150"], "dev300_lcsr_200": m["lcsr_200"],
                             "same_expert_min_selection_rate": se.get("min_selection_rate"),
                             "same_expert_regret_mean_ms": se.get("regret_mean_ms"),
                             "state_latency_identity_max_error_ms": sl.get("identity_max_abs_error_ms"),
                             "selected_C1_for_algorithm": bool(ep == sel_ep)})
            if ep == sel_ep:
                rc = dict(rr); rc["group"] = "k12b_dev300_c1"; rc["result_source"] = "K12-B C1 selected Dev-300"; all_rows.append(rc)
                k12b_dev_rows[a] = rows; diag_dev[a] = dg
                taus, vals = lcsr_curve(rows, 0, 400, 1)
                for t, v in zip(taus, vals): curves.append({"dataset": "k12b_dev300_c1", "experiment": "K12-B", "split": "dev300", "algorithm": a, "strategy": a, "tau_ms": t, "lcsr": v})
        # Val-Seen
        rows_v, aud_v, jp_v = read_job(ROOT / "val_seen" / a, tasks_val, "val_seen", ep=sel_ep, sha=sel["selected_checkpoint_sha256"])
        if rows_v is None or aud_v is None or not aud_v.get("audit_pass") or len(rows_v) != 2498:
            raise SystemExit(f"K12-B val_seen invalid {a} rows={len(rows_v) if rows_v else 0} aud={aud_v.get('audit_pass') if aud_v else None}")
        k12b_val_rows[a] = rows_v
        comp_v = json.loads((ROOT / "val_seen" / a / "complete.json").read_text()); dg_v = comp_v.get("diagnostics", {}); diag_val[a] = dg_v
        rv = base_row("K12-B", "k12b_val_seen", "val_seen", "K12-B", a, DISPLAY[a], a, sel_ep, None, aud_v["metrics"], aud_v, jp_v, sel["selected_checkpoint_sha256"], "K12-B continuous Val-Seen C1")
        se = dg_v.get("same_expert", {}); sl = dg_v.get("state_latency", {})
        rv.update({"expert_top1_share": dg_v.get("top1_expert_share"), "expert_top2_share": dg_v.get("top2_expert_share"),
                   "expert_entropy_H": dg_v.get("expert_action_entropy_H"), "expert_entropy_norm": dg_v.get("expert_action_entropy_norm"),
                   "expert_effective_actions": dg_v.get("expert_effective_actions_N_eff"), "expert_HHI": dg_v.get("expert_action_HHI"),
                   "used_experts": dg_v.get("used_experts_at_least_once"),
                   "same_expert_min_selection_rate": se.get("min_selection_rate"),
                   "same_expert_regret_mean_ms": se.get("regret_mean_ms"), "same_expert_regret_p95_ms": se.get("regret_p95_ms"),
                   "same_expert_regret_max_ms": se.get("regret_max_ms"),
                   "mapping_mismatch_count": dg_v.get("mapping_mismatch_count"), "infeasible_selection_count": dg_v.get("infeasible_selection_count"),
                   "state_latency_identity_max_error_ms": sl.get("identity_max_abs_error_ms")})
        all_rows.append(rv)
        taus, vals = lcsr_curve(rows_v, 0, 400, 1)
        for t, v in zip(taus, vals): curves.append({"dataset": "k12b_val_seen", "experiment": "K12-B", "split": "val_seen", "algorithm": a, "strategy": a, "tau_ms": t, "lcsr": v})
        # diagnostics rows for split dev/val
        for split, dg, sel_flag in [("dev300", diag_dev[a], True), ("val_seen", dg_v, True)]:
            ex_row = {"variant": "K12-B", "split": split, "algorithm": a, "strategy": a,
                      "n_tasks": dg.get("n_tasks"),
                      "expert_action_counts": json.dumps(dg.get("expert_selection_counts"), ensure_ascii=False),
                      "expert_shares": json.dumps(dg.get("expert_selection_shares"), ensure_ascii=False),
                      "expert_feasible_step_counts": json.dumps(dg.get("expert_feasible_step_counts"), ensure_ascii=False),
                      "expert_conditional_selection_rate": json.dumps(dg.get("expert_conditional_selection_rate_given_feasible"), ensure_ascii=False),
                      "top1_expert_share": dg.get("top1_expert_share"), "top2_expert_share": dg.get("top2_expert_share"),
                      "top4_expert_share": dg.get("top4_expert_share"),
                      "entropy_H": dg.get("expert_action_entropy_H"), "entropy_norm": dg.get("expert_action_entropy_norm"),
                      "N_eff": dg.get("expert_effective_actions_N_eff"), "HHI": dg.get("expert_action_HHI"),
                      "used_experts": dg.get("used_experts_at_least_once"),
                      "all5_feasible_steps": dg.get("all5_experts_feasible_steps"),
                      "all5_shares": json.dumps(dg.get("all5_expert_selection_shares"), ensure_ascii=False),
                      "decision_steps": sum(dg.get("expert_selection_counts_list") or [0])}
            for e in EXPERT_ORDER:
                ex_row[f"share_{e}"] = (dg.get("expert_selection_shares") or {}).get(e)
                ex_row[f"cond_{e}"] = (dg.get("expert_conditional_selection_rate_given_feasible") or {}).get(e)
                ex_row[f"all5_{e}"] = (dg.get("all5_expert_selection_shares") or {}).get(e)
            expert_rows.append(ex_row)
            se = dg.get("same_expert", {}); sl = dg.get("state_latency", {}); sf = dg.get("success_failure", {})
            tot_steps = sum(dg.get("executed_mec_counts_list") or [0])
            mec_rows.append({"variant": "K12-B", "split": split, "algorithm": a, "strategy": a, "row_type": "summary",
                             "decision_steps": tot_steps, "n_tasks": dg.get("n_tasks"),
                             "same_expert_comparable_steps": se.get("comparable_steps"),
                             "min_selection_count": se.get("min_selections"), "same_expert_min_selection_rate": se.get("min_selection_rate"),
                             "slower_selection_count": se.get("slower_selections"),
                             "same_expert_regret_mean_ms": se.get("regret_mean_ms"),
                             "same_expert_regret_p95_ms": se.get("regret_p95_ms"), "same_expert_regret_max_ms": se.get("regret_max_ms"),
                             "conditional_slower_mean_ms": se.get("conditional_slower_mean_ms"),
                             "mapping_mismatch_count": dg.get("mapping_mismatch_count"), "infeasible_selection_count": dg.get("infeasible_selection_count"),
                             "state_latency_identity_max_error_ms": sl.get("identity_max_abs_error_ms"),
                             "state_min_node_agreement_rate": sl.get("min_node_agreement_rate"),
                             "state_pairwise_reversal_rate": sl.get("pairwise_reversal_rate"),
                             "success_avg_navigation_steps": sf.get("success_avg_navigation_steps"),
                             "failure_avg_navigation_steps": sf.get("failure_avg_navigation_steps"),
                             "success_avg_single_step_latency_ms": sf.get("success_avg_single_step_latency_ms"),
                             "failure_avg_single_step_latency_ms": sf.get("failure_avg_single_step_latency_ms"),
                             "success_avg_cumulative_latency_ms": sf.get("success_avg_cumulative_latency_ms"),
                             "failure_avg_cumulative_latency_ms": sf.get("failure_avg_cumulative_latency_ms"),
                             "success_avg_reward": sf.get("success_avg_reward"), "failure_avg_reward": sf.get("failure_avg_reward"),
                             "termination_reason_counts": json.dumps(sf.get("termination_reason_counts"), ensure_ascii=False),
                             "zero_service_task_count": sf.get("zero_service_task_count"),
                             "tasks_with_any_no_feasible_step": sf.get("tasks_with_any_no_feasible_step")})
            mc = dg.get("executed_mec_counts_list") or [0]*10; mf = dg.get("mec_feasible_step_counts_list") or [0]*10
            for ni in range(10):
                mec_rows.append({"variant": "K12-B", "split": split, "algorithm": a, "strategy": a, "row_type": "node",
                                 "node_index": ni, "gbs_id": f"G{ni+1}", "model_type": EXPERT_ORDER[ni % 5],
                                 "decision_steps": tot_steps, "feasible_count": int(mf[ni]),
                                 "feasible_rate": (float(mf[ni] / tot_steps) if tot_steps else None),
                                 "selected_count": int(mc[ni]), "selection_share": (float(mc[ni] / tot_steps) if tot_steps else None),
                                 "conditional_selection_rate": (float(mc[ni] / mf[ni]) if mf[ni] else None)})
            regret_rows.append({"variant": "K12-B", "split": split, "algorithm": a,
                                "comparable_steps": se.get("comparable_steps"), "min_selections": se.get("min_selections"),
                                "slower_selections": se.get("slower_selections"),
                                "min_selection_rate": se.get("min_selection_rate"),
                                "regret_mean_ms": se.get("regret_mean_ms"), "regret_p95_ms": se.get("regret_p95_ms"),
                                "regret_max_ms": se.get("regret_max_ms"),
                                "conditional_slower_mean_ms": se.get("conditional_slower_mean_ms"),
                                "success_comparable_steps": se.get("success_comparable_steps"),
                                "failure_comparable_steps": se.get("failure_comparable_steps"),
                                "mapping_mismatch_count": dg.get("mapping_mismatch_count"),
                                "infeasible_selection_count": dg.get("infeasible_selection_count")})
    # historical from ext CSV
    ext_rows = list(csv.DictReader(open(K11_EXT_ROOT / "K11A_EXTENSION_ALL_METRICS.csv", newline="")))
    hist_val = {}
    for r in ext_rows:
        g = r["group"]
        if g in ("k11a_five_val_seen", "k10a_five_val_seen", "k11d_val_seen", "ext_heuristic_val_seen"):
            exp = {"k11a_five_val_seen": "K11-A", "k10a_five_val_seen": "K10-A", "k11d_val_seen": "K11-D", "ext_heuristic_val_seen": "Heuristic"}[g]
            grp = {"k11a_five_val_seen": "k11a_val_seen", "k10a_five_val_seen": "k10a_val_seen", "k11d_val_seen": "k11d_val_seen", "ext_heuristic_val_seen": "heuristics_val_seen"}[g]
            rr = ext_row(r, exp, grp, exp if exp != "Heuristic" else "heuristic")
            all_rows.append(rr)
            if g == "ext_heuristic_val_seen": hist_val[r["strategy"]] = rr
            if g == "k11a_five_val_seen": hist_val[f"k11a_{r['algorithm']}"] = rr
        if g in ("k10a_c1_dev300", "ext_heuristic_dev300", "ext_raga_dev300", "k11d_dev300"):
            exp = {"k10a_c1_dev300": "K10-A", "ext_heuristic_dev300": "Heuristic", "ext_raga_dev300": "Heuristic", "k11d_dev300": "K11-D"}[g]
            all_rows.append(ext_row(r, exp, {"k10a_c1_dev300": "k10a_dev300_c1", "ext_heuristic_dev300": "heuristics_dev300", "ext_raga_dev300": "raga_dev300", "k11d_dev300": "k11d_dev300"}[g], exp))
    # K12-A val rows from its read-only CSV
    k12a_csv = K12A_ROOT / "K12A_ALL_METRICS.csv"
    k12a_val_rows_cache = {}
    if k12a_csv.exists():
        for r in csv.DictReader(open(k12a_csv, newline="")):
            if r.get("group") == "k12a_val_seen":
                all_rows.append(ext_row(r, "K12-A", "k12a_val_seen", "K12-A"))
                if r.get("algorithm"):
                    k12a_val_rows_cache[r["algorithm"]] = {k: r.get(k) for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200")}
    # K11-E dev SEML/heuristics/baseline
    k11e_rows = list(csv.DictReader(open(K11E_ROOT / "K11E_ALL_METRICS.csv", newline="")))
    k11e_heur = {}
    for r in k11e_rows:
        if r["group"] == "heuristic_dev300":
            k11e_heur[r["strategy"]] = r
            d = {"experiment": "Heuristic", "group": "k11e_heuristics_dev300", "split": "dev300", "variant": "heuristic",
                 "strategy": r["strategy"], "strategy_name": r.get("strategy_name", r["strategy"]), "algorithm": "",
                 "checkpoint_episode": "", "alpha": r.get("alpha", ""), "n": int(r["n"]), "n_success": int(r["n_success"]),
                 "n_failure": int(r["n_failure"]), "n_zero_service": int(float(r.get("n_zero_service", 0) or 0))}
            for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"):
                d[k] = float(r[k]) if r.get(k) not in ("", None) else None
            d.update({"checkpoint_sha256": "", "audit_pass": str(r.get("audit_pass")) in ("True", "true"), "max_reward_error": 0.0,
                      "max_history_error": 0.0, "source_journal": r.get("source_journal", ""), "result_source": "K11-E heuristic Dev-300 (read-only)"})
            all_rows.append(d)
        elif r["group"] == "seml_dev300":
            d = {"experiment": "K11-A-SEML", "group": "seml_dev300", "split": "dev300", "variant": "K11-A-SEML",
                 "strategy": r["strategy"], "strategy_name": r.get("strategy_name", r["strategy"] + "-SEML"), "algorithm": r.get("algorithm", r["strategy"]),
                 "checkpoint_episode": r.get("checkpoint_episode", ""), "alpha": "",
                 "n": int(r["n"]), "n_success": int(r["n_success"]), "n_failure": int(r["n_failure"]),
                 "n_zero_service": int(float(r.get("n_zero_service", 0) or 0))}
            for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"):
                d[k] = float(r[k]) if r.get(k) not in ("", None) else None
            d.update({"checkpoint_sha256": "", "audit_pass": True, "max_reward_error": 0.0, "max_history_error": 0.0,
                      "source_journal": r.get("source_journal", ""), "result_source": "K11-E SEML Dev-300 (read-only; Dev only)"})
            all_rows.append(d)
    # paired bootstrap & LCSR historical journals
    for a in ALGOS:
        # K11-A val
        base11 = kb.K11A_ROOT if a in ("dqn", "ddpg", "ppo") else kb.K11_EXT_ROOT
        j11 = base11 / "val_seen" / a / "journal.jsonl"
        if j11.exists():
            r11 = read_journal(j11)
            paired_val[f"k11a_minus_k12b_{a}"] = paired_stats(r11, k12b_val_rows[a], f"{a}: K11-A -> K12-B (Val-Seen)")
            taus, vals = lcsr_curve(r11, 0, 400, 1)
            for t, v in zip(taus, vals): curves.append({"dataset": "k11a_val_seen", "experiment": "K11-A", "split": "val_seen", "algorithm": a, "strategy": a, "tau_ms": t, "lcsr": v})
        j12a = K12A_ROOT / "val_seen" / a / "journal.jsonl"
        if j12a.exists():
            r12a = read_journal(j12a)
            paired_val[f"k12a_minus_k12b_{a}"] = paired_stats(r12a, k12b_val_rows[a], f"{a}: K12-A -> K12-B (Val-Seen)")
            taus, vals = lcsr_curve(r12a, 0, 400, 1)
            for t, v in zip(taus, vals): curves.append({"dataset": "k12a_val_seen", "experiment": "K12-A", "split": "val_seen", "algorithm": a, "strategy": a, "tau_ms": t, "lcsr": v})
        # heuristic val journals paired vs k12b val
        for strat in ("min_latency", "max_quality_sr", "weighted05_sr", "raga"):
            row = hist_val.get(strat)
            if row and row.get("source_journal"):
                jp = Path(row["source_journal"])
                if jp.exists():
                    rh = read_journal(jp)
                    paired_val[f"{strat}_minus_k12b_{a}"] = paired_stats(rh, k12b_val_rows[a], f"{strat} -> K12-B {a} (Val-Seen)")
                    if strat in ("min_latency", "max_quality_sr", "weighted05_sr", "raga"):
                        taus, vals = lcsr_curve(rh, 0, 400, 1)
                        for t, v in zip(taus, vals):
                            if not any(c["dataset"] == "heuristic_val_seen" and c["strategy"] == strat and c["tau_ms"] == t for c in curves[-401:]):
                                curves.append({"dataset": "heuristic_val_seen", "experiment": "Heuristic", "split": "val_seen", "algorithm": "", "strategy": strat, "tau_ms": t, "lcsr": v})
        # Dev SEML / baseline paired
        for key, path in [(f"seml_minus_k12b_{a}", K11E_ROOT / "same_expert_correction" / f"{a}_seml" / "journal.jsonl"),
                          (f"k11e_baseline_minus_k12b_{a}", K11E_ROOT / "baseline" / a / "journal.jsonl")]:
            if path.exists():
                paired_dev[key] = paired_stats(read_journal(path), k12b_dev_rows[a], f"{key} (Dev-300 only)")
    # group averages
    groups = ["k12b_dev300_c1", "k12b_val_seen", "k11a_val_seen", "k12a_val_seen", "k10a_val_seen", "k12b_dev300_all_candidates"]
    metric_keys = ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]
    group_avgs = {}
    for g in groups:
        rs = [r for r in all_rows if r["group"] == g]
        uniq = {r["algorithm"]: r for r in rs if r.get("algorithm") in ALGOS} if g != "k12b_dev300_all_candidates" else {}
        if g == "k12b_dev300_all_candidates":
            vals = {k: float(np.mean([float(r[k]) for r in rs if r.get(k) not in ("", None)])) for k in metric_keys}
            group_avgs[g] = {"n_rows": len(rs), "all_candidates_mean": vals}; continue
        if len(uniq) == 5:
            group_avgs[g] = {"n_algorithms": 5, "algorithms": ALGOS,
                             "equal_weight_five_algorithm_mean": {k: float(np.mean([float(uniq[a][k]) for a in ALGOS])) for k in metric_keys}}
    # Pareto Val
    pareto_points = []
    for r in all_rows:
        lab = None
        if r["group"] == "k12b_val_seen": lab = f"K12-B {DISPLAY[r['algorithm']]}"
        elif r["group"] == "k11a_val_seen": lab = f"K11-A {DISPLAY[r['algorithm']]}"
        elif r["group"] == "k12a_val_seen": lab = f"K12-A {DISPLAY[r['algorithm']]}"
        elif r["group"] == "k11d_val_seen": lab = f"K11-D alpha={r['alpha']}"
        elif r["group"] == "heuristics_val_seen": lab = f"Heuristic {r['strategy']}"
        if lab:
            pareto_points.append({"label": lab, "source": r["experiment"], "group": r["group"], "strategy": r["strategy"],
                                  "algorithm": r["algorithm"], "alpha": r["alpha"],
                                  "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                                  "sr": r["sr"], "avg_reward": r["avg_reward"]})
    front = pareto_front(pareto_points); front_labels = {p["label"] for p in front}
    for p in pareto_points: p["pareto_nondominated"] = p["label"] in front_labels
    # write CSVs
    write_csv(ROOT / "K12B_C1_CHECKPOINT_SELECTION.csv", c1_table)
    metric_cols = ["experiment", "group", "split", "variant", "strategy", "strategy_name", "algorithm", "checkpoint_episode", "alpha",
                   "n", "n_success", "n_failure", "n_zero_service", "avg_reward", "sr", "success_avg_single_step_latency_ms",
                   "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200",
                   "lcsr_primary", "checkpoint_sha256", "audit_pass", "max_reward_error", "expert_top1_share", "expert_top2_share",
                   "expert_entropy_H", "expert_entropy_norm", "expert_effective_actions", "expert_HHI", "used_experts",
                   "same_expert_min_selection_rate", "same_expert_regret_mean_ms", "same_expert_regret_p95_ms", "same_expert_regret_max_ms",
                   "mapping_mismatch_count", "infeasible_selection_count", "state_latency_identity_max_error_ms",
                   "source_journal", "result_source"]
    write_csv(ROOT / "K12B_ALL_METRICS.csv", [{k: r.get(k, "") for k in metric_cols} for r in all_rows], metric_cols)
    write_csv(ROOT / "K12B_LCSR_CURVES.csv", curves, ["dataset", "experiment", "split", "algorithm", "strategy", "tau_ms", "lcsr"])
    write_csv(ROOT / "K12B_EXPERT_ACTION_DIAGNOSTICS.csv", expert_rows)
    write_csv(ROOT / "K12B_MEC_SELECTION_DIAGNOSTICS.csv", mec_rows)
    write_csv(ROOT / "K12B_SAME_EXPERT_REGRET.csv", regret_rows)
    out = {"generated_at": kb.now_bjt(), "variant": "K12-B", "dev300_manifest_sha256": mdev, "val_seen_manifest_sha256": mval,
           "c1_selection": {a: {k: v for k, v in selections[a].items() if k != "all_candidates"} for a in ALGOS},
           "c1_candidates": c1_table,
           "metrics_k12b_dev300_c1": {a: next(r for r in all_rows if r["group"] == "k12b_dev300_c1" and r["algorithm"] == a) for a in ALGOS},
           "metrics_k12b_val_seen": {a: next(r for r in all_rows if r["group"] == "k12b_val_seen" and r["algorithm"] == a) for a in ALGOS},
           "diagnostics_k12b_dev300_c1": diag_dev, "diagnostics_k12b_val_seen": diag_val,
           "historical_val_seen": {"k11a": {a: next((r for r in all_rows if r["group"] == "k11a_val_seen" and r["algorithm"] == a), None) for a in ALGOS},
                                   "k12a": {a: next((r for r in all_rows if r["group"] == "k12a_val_seen" and r["algorithm"] == a), None) for a in ALGOS},
                                   "k10a": {a: next((r for r in all_rows if r["group"] == "k10a_val_seen" and r["algorithm"] == a), None) for a in ALGOS},
                                   "heuristics": {r["strategy"]: r for r in all_rows if r["group"] == "heuristics_val_seen"},
                                   "k11d": {str(r.get("alpha")): r for r in all_rows if r["group"] == "k11d_val_seen"}},
           "historical_dev300": {"heuristics": k11e_heur, "seml": [r for r in all_rows if r["group"] == "seml_dev300"]},
           "group_averages": group_avgs, "paired_val_seen": paired_val, "paired_dev300": paired_dev,
           "pareto_points": pareto_points, "pareto_front_labels": [p["label"] for p in front],
           "pareto_drl_enters_front": {p["label"]: p["pareto_nondominated"] for p in pareto_points if p["source"] in ("K12-B", "K12-A", "K11-A")},
           "all_metrics_rows_count": len(all_rows)}
    kb.atomic_json(DATA / "k12b_eval_analysis.json", out)
    kb.atomic_json(ROOT / "K12B_ALL_METRICS.json", {"generated_at": out["generated_at"], "variant": "K12-B",
                                                    "group_averages": group_avgs, "c1_selection": out["c1_selection"],
                                                    "metrics_k12b_dev300_c1": out["metrics_k12b_dev300_c1"],
                                                    "metrics_k12b_val_seen": out["metrics_k12b_val_seen"],
                                                    "pareto_front": out["pareto_front_labels"], "pareto_points": pareto_points,
                                                    "paired_val_seen": paired_val, "paired_dev300": paired_dev,
                                                    "all_metrics_csv": "K12B_ALL_METRICS.csv"})
    print(json.dumps({"done": True, "metric_rows": len(all_rows), "c1_episodes": {a: selections[a]["selected_episode"] for a in ALGOS},
                      "val_seen": {a: {k: next(r for r in all_rows if r["group"] == "k12b_val_seen" and r["algorithm"] == a)[k] for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms")} for a in ALGOS},
                      "pareto_front": out["pareto_front_labels"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
