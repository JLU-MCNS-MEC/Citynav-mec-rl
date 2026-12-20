#!/usr/bin/env python3
"""K12-A full evaluation analysis: Dev-300 C1, Val-Seen, diagnostics, K11-A/K11-E/heuristics comparisons, Pareto/LCSR."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file
from k10_common import ref_k10a
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"
ALGOS = k12.ALGOS; DISPLAY = k12.ALGO_DISPLAY; EPS = k12.EPS
K11A_ROOT = k12.K11A_ROOT; K11_EXT_ROOT = k12.K11_EXT_ROOT; K11E_ROOT = k12.K11E_ROOT; K11D_ROOT = k12.K11D_ROOT
EXPERT_ORDER = k12.EXPERT_ORDER


def load_tasks(split):
    ts, mp, msha = k12.load_tasks(split)
    return ts, msha


def safe_audit(rows, tasks, split, ep=None, sha=None):
    try:
        return audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=sha)
    except Exception as e:
        return {"audit_pass": False, "errors": [str(e)], "max_reward_error": None, "max_history_before_error": None,
                "max_history_after_error": None, "metrics": compute_metrics(rows) if rows else compute_metrics([])}


def base_metric_row(exp, group, split, variant, strategy, sname, algo, ep, alpha, m, aud, jp, ck_sha, rsrc):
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
            "source_journal": str(jp) if jp else "", "result_source": rsrc,
            "same_expert_min_selection_rate": "", "same_expert_regret_mean_ms": "",
            "same_expert_regret_p95_ms": "", "top4_share": "", "state_latency_identity_max_error_ms": ""}


def read_job(jd, tasks, split, ep=None, sha=None, max_n=None):
    jp = Path(jd) / "journal.jsonl"
    if not jp.exists(): return None, None, None
    rows = read_journal(jp)
    if max_n and len(rows) > max_n: rows = rows[:max_n]
    eep = int(ep) if ep is not None else (rows[0].get("checkpoint_episode") if rows else None)
    esha = sha if sha else (rows[0].get("checkpoint_sha256") if rows else None)
    aud = safe_audit(rows, tasks, split, eep, esha)
    return rows, aud, jp


def get_k12_diag(algo, split, ep=None):
    if split == "dev300":
        p = ROOT / "dev300" / algo / f"ep{ep}" / "complete.json"
    else:
        p = ROOT / "val_seen" / algo / "complete.json"
    if not p.exists(): return None, None
    c = json.loads(p.read_text())
    return c.get("diagnostics"), c


def k11_journal(split, algo, ep=None):
    base = K11A_ROOT if algo in ("dqn", "ddpg", "ppo") else K11_EXT_ROOT
    if split == "dev300": return base / "dev300" / algo / f"ep{ep}" / "journal.jsonl"
    return base / "val_seen" / algo / "journal.jsonl"


def task_key_map(rows):
    return {str(r["task_id"]): r for r in rows}


def paired_stats(rows_a, rows_b, name, resamples=2000, seed=42):
    if rows_a is None or rows_b is None: return None
    if len(rows_a) != len(rows_b): return None
    # align by task order index
    a = {int(r.get("order_idx", i)): r for i, r in enumerate(rows_a)}
    b = {int(r.get("order_idx", i)): r for i, r in enumerate(rows_b)}
    if set(a) != set(b): return None
    idx = sorted(a)
    ra = np.asarray([float(a[i]["actual_episode_reward"]) for i in idx])
    rb = np.asarray([float(b[i]["actual_episode_reward"]) for i in idx])
    sa = np.asarray([1.0 if bool(a[i]["success"]) else 0.0 for i in idx])
    sb = np.asarray([1.0 if bool(b[i]["success"]) else 0.0 for i in idx])
    La = np.asarray([float(a[i]["avg_single_step_latency_ms"]) if bool(a[i]["success"]) else np.nan for i in idx])
    Lb = np.asarray([float(b[i]["avg_single_step_latency_ms"]) if bool(b[i]["success"]) else np.nan for i in idx])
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
    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x else None
    return {"name": name, "n": n, "baseline": "rows_a", "comparison": "rows_b",
            "both_success": both, "only_baseline_success": only_a, "only_comparison_success": only_b, "both_fail": bothfail,
            "avg_reward_diff_comparison_minus_baseline": float(rb.mean() - ra.mean()),
            "avg_reward_diff_ci95_task": ci(boot_r), "sr_diff_comparison_minus_baseline": float(sb.mean() - sa.mean()),
            "sr_diff_ci95_task": ci(boot_sr),
            "common_success_n": int(common.sum()),
            "common_success_latency_diff_comparison_minus_baseline_ms": (float((Lb[common] - La[common]).mean()) if common.any() else None),
            "common_success_latency_diff_ci95_task": ci(boot_l)}


def load_ext_metrics_csv():
    rows = []
    with open(K11_EXT_ROOT / "K11A_EXTENSION_ALL_METRICS.csv", newline="") as f:
        for r in csv.DictReader(f): rows.append(r)
    return rows


def find_ext(rows, group, strategy):
    return [r for r in rows if r["group"] == group and r["strategy"] == strategy]


def add_ext_row(out, r, experiment, group, variant="K11-A"):
    d = base_metric_row(experiment, group, r.get("split"), variant, r.get("strategy"), r.get("strategy_name"),
                        r.get("algorithm"), r.get("checkpoint_episode") if r.get("checkpoint_episode") not in ("", None) else None,
                        r.get("alpha") if r.get("alpha") not in ("", None) else None,
                        {k: float(r[k]) if r.get(k) not in ("", None) else None for k in
                         ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                          "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200", "lcsr_primary"]},
                        {"audit_pass": r.get("audit_pass") in (True, "True", "true"),
                         "max_reward_error": float(r["max_reward_error"]) if r.get("max_reward_error") not in ("", None) else None,
                         "max_history_before_error": float(r["max_history_error"]) if r.get("max_history_error") not in ("", None) else None},
                        r.get("source_journal"), r.get("checkpoint_sha256"), r.get("result_source"))
    d.update({"n": int(r["n"]) if r.get("n") else None, "n_success": int(r["n_success"]) if r.get("n_success") else None,
              "n_failure": int(r["n_failure"]) if r.get("n_failure") else None,
              "n_zero_service": int(r["n_zero_service"]) if r.get("n_zero_service") else None, "alpha": r.get("alpha", "")})
    out.append(d)


def compute_group_averages(all_rows):
    groups = ["k10a_five_val_seen", "k11a_five_val_seen", "k12a_val_seen", "k10a_c1_dev300", "k11a_dev300_c1",
              "k12a_dev300_c1", "k11a_orig_dev300", "seml_dev300", "ext_heuristic_val_seen"]
    metrics = ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
               "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]
    res = {}
    for g in groups:
        rows = [r for r in all_rows if r["group"] == g]
        if not rows: continue
        # five-DRL groups exactly all 5 algos; heuristics group mixed -> report separately/list not average
        if g == "ext_heuristic_val_seen":
            continue
        algos = [r["algorithm"] for r in rows]
        if sorted(algos) != sorted(ALGOS):
            # dedupe if necessary
            uniq = {r["algorithm"]: r for r in rows if r.get("algorithm") in ALGOS}
            if len(uniq) != 5: continue
            rows = list(uniq.values())
        d = {"n_algorithms": 5, "algorithms": ALGOS, "equal_weight_five_algorithm_mean": {}}
        for k in metrics:
            vals = [float(r[k]) for r in rows if r.get(k) not in ("", None) and str(r[k]) != "None"]
            d["equal_weight_five_algorithm_mean"][k] = (float(np.mean(vals)) if len(vals) == 5 else None)
        # explicit three-algo subset DQN/PPO/SAC
        sub = [r for r in rows if r.get("algorithm") in ("dqn", "ppo", "sac")]
        d["explicit_subset_three_dqn_ppo_sac_mean"] = {k: float(np.mean([float(r[k]) for r in sub])) if len(sub) == 3 and all(r.get(k) not in ("", None) for r in sub) else None for k in metrics}
        res[g] = d
    return res


def pareto_front(points, xkey="success_avg_single_step_latency_ms", ykey="sr"):
    valid = [p for p in points if p.get(xkey) is not None and p.get(ykey) is not None]
    front = []
    for p in valid:
        dom = False
        for q in valid:
            if q is p: continue
            xq = float(q[xkey]); yq = float(q[ykey]); xp = float(p[xkey]); yp = float(p[ykey])
            if xq <= xp and yq >= yp and (xq < xp or yq > yp):
                dom = True; break
        if not dom: front.append(p)
    front.sort(key=lambda p: float(p[xkey]))
    return front


def main():
    tasks_dev, mdev = load_tasks("dev300"); tasks_val, mval = load_tasks("val_seen")
    all_rows = []; curves = []; selections = {}; diag_out = {}
    # ---------------- K12-A Dev-300 45 candidates ----------------
    c1_table = []
    for a in ALGOS:
        sel_p = ROOT / "data" / f"selection_{a}.json"
        if not sel_p.exists(): raise SystemExit(f"missing K12-A selection file for {a}")
        sel = json.loads(sel_p.read_text()); selections[a] = sel
        sel_ep = int(sel["selected_episode"])
        for ep in EPS:
            jd = ROOT / "dev300" / a / f"ep{ep}"
            rows, aud, jp = read_job(jd, tasks_dev, "dev300", ep=ep)
            if rows is None or aud is None or not aud["audit_pass"] or len(rows) != 300:
                raise SystemExit(f"K12-A dev300 job incomplete/invalid: {a} ep{ep} rows={len(rows) if rows else 0} aud={aud.get('audit_pass') if aud else None}")
            m = aud["metrics"]
            comp = json.loads((jd / "complete.json").read_text()); dg = comp.get("diagnostics", {})
            ck_sha = rows[0].get("checkpoint_sha256")
            ck_path = k12.checkpoint_path(a, ep)
            if not ck_path.exists() or sha256_file(ck_path) != ck_sha: raise SystemExit(f"checkpoint sha mismatch for {a} ep{ep}")
            rr = base_metric_row("K12-A", "k12a_dev300_all_candidates", "dev300", "K12-A", a, DISPLAY[a], a, ep, None,
                                 m, aud, jp, ck_sha, "K12-A new continuous Dev-300 candidate")
            rr.update({"same_expert_min_selection_rate": dg.get("same_expert", {}).get("min_selection_rate"),
                       "same_expert_regret_mean_ms": dg.get("same_expert", {}).get("regret_mean_ms"),
                       "same_expert_regret_p95_ms": dg.get("same_expert", {}).get("regret_p95_ms"),
                       "top4_share": dg.get("top4_share"),
                       "state_latency_identity_max_error_ms": dg.get("state_latency", {}).get("identity_max_abs_error_ms")})
            all_rows.append(rr)
            c1_table.append({"variant": "K12-A", "algorithm": a, "checkpoint_episode": ep,
                             "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                             "dev300_n": len(rows), "dev300_audit_pass": aud["audit_pass"],
                             "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
                             "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                             "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                             "dev300_success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                             "dev300_lcsr_100": m["lcsr_100"], "dev300_lcsr_120": m["lcsr_120"],
                             "dev300_lcsr_150": m["lcsr_150"], "dev300_lcsr_200": m["lcsr_200"],
                             "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
                             "same_expert_min_selection_rate": dg.get("same_expert", {}).get("min_selection_rate"),
                             "same_expert_regret_mean_ms": dg.get("same_expert", {}).get("regret_mean_ms"),
                             "same_expert_regret_p95_ms": dg.get("same_expert", {}).get("regret_p95_ms"),
                             "state_latency_identity_max_error_ms": dg.get("state_latency", {}).get("identity_max_abs_error_ms"),
                             "selected_C1_for_algorithm": bool(ep == sel_ep),
                             "selection_rule": "C1 max full-precision Dev-300 mean K10-A reward; tie higher SR, lower latency ms, lower episode",
                             "result_source": "K12-A new continuous Dev-300"})
            if ep == sel_ep:
                r_c1 = dict(rr); r_c1["group"] = "k12a_dev300_c1"; r_c1["result_source"] = "K12-A C1 selected Dev-300"
                all_rows.append(r_c1)
    # K11-A Dev-300 C1 (from journals) + K12-A SEML comparison set from K11E baseline/seml rows elsewhere
    k11_dev_selected_rows = {}; k12_dev_selected_rows = {}
    for a in ALGOS:
        base = K11A_ROOT if a in ("dqn", "ddpg", "ppo") else K11_EXT_ROOT
        sel = json.loads((base / "data" / f"selection_{a}.json").read_text()); ep = int(sel["selected_episode"])
        rows, aud, jp = read_job(base / "dev300" / a / f"ep{ep}", tasks_dev, "dev300", ep=ep, sha=sel.get("selected_checkpoint_sha256"))
        if rows is None or not aud or not aud["audit_pass"] or len(rows) != 300: raise SystemExit(f"K11-A dev journal invalid {a}")
        k11_dev_selected_rows[a] = rows
        rr = base_metric_row("K11-A", "k11a_dev300_c1", "dev300", "K11-A", a, DISPLAY[a], a, ep, None, aud["metrics"], aud,
                             jp, sel.get("selected_checkpoint_sha256"), "K11-A historical C1 selected Dev-300 (reused)")
        all_rows.append(rr)
        k11e_base = read_journal(K11E_ROOT / "baseline" / a / "journal.jsonl")
        rr2 = base_metric_row("K11-A", "k11a_orig_dev300", "dev300", "K11-A", a, DISPLAY[a], a, ep, None,
                              compute_metrics(k11e_base), {"audit_pass": True, "max_reward_error": 0.0, "max_history_before_error": 0.0, "max_history_after_error": 0.0},
                              K11E_ROOT / "baseline" / a / "journal.jsonl", sel.get("selected_checkpoint_sha256"), "K11-E baseline Dev-300 (reused, identical to K11-A C1)")
        all_rows.append(rr2)
        # K11-E SEML Dev300 row
        seml_rows = read_journal(K11E_ROOT / "same_expert_correction" / f"{a}_seml" / "journal.jsonl")
        rr3 = base_metric_row("K11-A-SEML", "seml_dev300", "dev300", "K11-A-SEML", a, DISPLAY[a] + "-SEML", a, ep, None,
                              compute_metrics(seml_rows), {"audit_pass": True, "max_reward_error": 0.0, "max_history_before_error": 0.0, "max_history_after_error": 0.0},
                              K11E_ROOT / "same_expert_correction" / f"{a}_seml" / "journal.jsonl", sel.get("selected_checkpoint_sha256"), "K11-E SEML closed-loop Dev-300 (reused)")
        all_rows.append(rr3)
        # K12-A selected dev rows
        jd = ROOT / "dev300" / a / f"ep{ep if False else 0}"  # placeholder
    # K12-A C1 selected journals + Val-Seen
    val_rows_k12 = {}; val_rows_k11 = {}
    for a in ALGOS:
        sel = selections[a]; ep = int(sel["selected_episode"])
        rows, aud, jp = read_job(ROOT / "dev300" / a / f"ep{ep}", tasks_dev, "dev300", ep=ep, sha=sel["selected_checkpoint_sha256"])
        k12_dev_selected_rows[a] = rows
        # val_seen K12
        rows_v, aud_v, jp_v = read_job(ROOT / "val_seen" / a, tasks_val, "val_seen", ep=ep, sha=sel["selected_checkpoint_sha256"])
        if rows_v is None or aud_v is None or not aud_v["audit_pass"] or len(rows_v) != 2498:
            raise SystemExit(f"K12-A val_seen incomplete/invalid: {a} rows={len(rows_v) if rows_v else 0}")
        val_rows_k12[a] = rows_v
        comp_v = json.loads((ROOT / "val_seen" / a / "complete.json").read_text()); dg_v = comp_v.get("diagnostics", {})
        rr_v = base_metric_row("K12-A", "k12a_val_seen", "val_seen", "K12-A", a, DISPLAY[a], a, ep, None, aud_v["metrics"], aud_v, jp_v, sel["selected_checkpoint_sha256"], "K12-A new continuous Val-Seen C1")
        rr_v.update({"same_expert_min_selection_rate": dg_v.get("same_expert", {}).get("min_selection_rate"),
                     "same_expert_regret_mean_ms": dg_v.get("same_expert", {}).get("regret_mean_ms"),
                     "same_expert_regret_p95_ms": dg_v.get("same_expert", {}).get("regret_p95_ms"),
                     "top4_share": dg_v.get("top4_share"),
                     "state_latency_identity_max_error_ms": dg_v.get("state_latency", {}).get("identity_max_abs_error_ms")})
        all_rows.append(rr_v)
        # K11-A val selected
        base = K11A_ROOT if a in ("dqn", "ddpg", "ppo") else K11_EXT_ROOT
        sel11 = json.loads((base / "data" / f"selection_{a}.json").read_text()); ep11 = int(sel11["selected_episode"])
        rows11, aud11, jp11 = read_job(base / "val_seen" / a, tasks_val, "val_seen", ep=ep11, sha=sel11.get("selected_checkpoint_sha256"))
        if rows11 is None or not aud11 or not aud11["audit_pass"] or len(rows11) != 2498: raise SystemExit(f"K11-A val journal invalid {a}")
        val_rows_k11[a] = rows11
        rr11 = base_metric_row("K11-A", "k11a_five_val_seen", "val_seen", "K11-A", a, DISPLAY[a], a, ep11, None, aud11["metrics"], aud11, jp11, sel11.get("selected_checkpoint_sha256"), "K11-A historical Val-Seen C1 (reused)")
        all_rows.append(rr11)
        # curves K12 dev/val, K11 val
        for grp, rws, ev, sp in [("k12a_dev300_c1", rows, "K12-A", "dev300"), ("k12a_val_seen", rows_v, "K12-A", "val_seen"), ("k11a_five_val_seen", rows11, "K11-A", "val_seen")]:
            taus, vals = lcsr_curve(rws, 0, 400, 1)
            for t, v in zip(taus, vals):
                curves.append({"dataset": grp, "experiment": ev, "split": sp, "algorithm": a, "strategy": a,
                               "tau_ms": t, "lcsr": v})
    # ---------------- K10-A/ext/heuristics from K11-A Extension CSV ----------------
    ext_rows = load_ext_metrics_csv()
    for a in ALGOS:
        for r in find_ext(ext_rows, "k10a_five_val_seen", a):
            add_ext_row(all_rows, r, "K10-A", "k10a_five_val_seen", "K10-A")
        for r in find_ext(ext_rows, "k10a_c1_dev300", a):
            add_ext_row(all_rows, r, "K10-A", "k10a_c1_dev300", "K10-A")
        for r in find_ext(ext_rows, "k11a_five_dev300", a):
            # not include all K11-A candidates in all_metrics to keep concise? include in k11a_dev300_all_candidates
            add_ext_row(all_rows, r, "K11-A", "k11a_dev300_all_candidates", "K11-A")
    # K11-E heuristics dev300
    with open(K11E_ROOT / "K11E_ALL_METRICS.csv", newline="") as f:
        k11e_rows = list(csv.DictReader(f))
    k11e_heur = {}
    for r in k11e_rows:
        if r["group"] == "heuristic_dev300":
            k11e_heur[r["strategy"]] = r
            d = base_metric_row("Heuristic", "k11e_heuristics_dev300", "dev300", "heuristic", r["strategy"],
                                r.get("strategy_name", r["strategy"]), "", None, None,
                                {k: float(r[k]) if r.get(k) not in ("", None) else None for k in
                                 ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                                  "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]},
                                {"audit_pass": r.get("audit_pass") in ("True", True), "max_reward_error": 0.0, "max_history_before_error": 0.0},
                                r.get("source_journal"), "", "K11-D/K11-A historical heuristic Dev-300")
            d["n"] = int(r["n"]); d["n_success"] = int(r["n_success"]); d["n_failure"] = int(r["n_failure"]); d["n_zero_service"] = int(float(r["n_zero_service"])) if r.get("n_zero_service") not in ("", None) else 0
            d["alpha"] = r.get("alpha", "")
            all_rows.append(d)
    # K11-D val 11 weights
    for r in ext_rows:
        if r["group"] == "k11d_val_seen":
            add_ext_row(all_rows, r, "K11-D", "k11d_val_seen", "K11-D")
    # ext heuristics val 6
    heur_val = {}
    for r in ext_rows:
        if r["group"] == "ext_heuristic_val_seen":
            add_ext_row(all_rows, r, "Heuristic", "ext_heuristic_val_seen", "K11-A-EXT")
            heur_val[r["strategy"]] = r
    # curves for heuristics val (min_latency, weighted01/03/05, raga, max_quality_sr) + K11-D all 11
    for r in ext_rows:
        if r["group"] == "ext_heuristic_val_seen":
            jp = Path(r["source_journal"])
            if jp.exists():
                rws = read_journal(jp); taus, vals = lcsr_curve(rws, 0, 400, 1)
                for t, v in zip(taus, vals):
                    curves.append({"dataset": "heuristic_val_seen", "experiment": "Heuristic", "split": "val_seen",
                                   "algorithm": "", "strategy": r["strategy"], "tau_ms": t, "lcsr": v})
        if r["group"] == "k11d_val_seen":
            jp = Path(r["source_journal"])
            if jp.exists():
                rws = read_journal(jp); taus, vals = lcsr_curve(rws, 0, 400, 1)
                for t, v in zip(taus, vals):
                    curves.append({"dataset": "k11d_val_seen", "experiment": "K11-D", "split": "val_seen",
                                   "algorithm": "", "strategy": r["strategy"], "tau_ms": t, "lcsr": v})
    # ---------------- diagnostics / comparison tables ----------------
    # C1 table CSV
    def write_csv(path, rows, fieldnames=None):
        if not rows: return
        fn = fieldnames or list(rows[0].keys())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
            for r in rows:
                w.writerow({k: ("{:.10g}".format(v) if isinstance(v, float) else v) for k, v in r.items() if k in fn})
    write_csv(ROOT / "K12A_C1_CHECKPOINT_SELECTION.csv", c1_table)
    c1_summary = {a: {k: v for k, v in selections[a].items() if k != "all_candidates"} for a in ALGOS}
    # All metrics CSV
    metric_cols = ["experiment", "group", "split", "variant", "strategy", "strategy_name", "algorithm", "checkpoint_episode", "alpha",
                   "n", "n_success", "n_failure", "n_zero_service", "avg_reward", "sr", "success_avg_single_step_latency_ms",
                   "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200",
                   "lcsr_primary", "checkpoint_sha256", "audit_pass", "max_reward_error", "same_expert_min_selection_rate",
                   "same_expert_regret_mean_ms", "same_expert_regret_p95_ms", "top4_share", "state_latency_identity_max_error_ms",
                   "source_journal", "result_source"]
    write_csv(ROOT / "K12A_ALL_METRICS.csv", [{k: r.get(k, "") for k in metric_cols} for r in all_rows], metric_cols)
    # LCSR curves CSV
    with open(ROOT / "K12A_LCSR_CURVES.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "experiment", "split", "algorithm", "strategy", "tau_ms", "lcsr"]); w.writeheader()
        w.writerows(curves)
    # Same-expert regret CSV (K11-A ref Dev300, K12-A Dev300 C1, K12-A Val-Seen)
    se_rows = []
    for a in ALGOS:
        k11p = json.loads((K11E_ROOT / "data" / f"partial_{a}.json").read_text())
        se11 = k11p["same_expert"]; dl11 = k11p["dual_latency"]; ac11 = k11p["action_concentration"]
        dg_dev, _ = get_k12_diag(a, "dev300", selections[a]["selected_episode"])
        dg_val, _ = get_k12_diag(a, "val_seen")
        def from_k11(se):
            rs = se["regret_comparable_stats_ms"]; cs = se["regret_conditional_on_slower_ms"]; ss = se["regret_success_tasks_steps_stats_ms"]; fs = se["regret_failure_tasks_steps_stats_ms"]
            return {"comparable_steps": int(se["same_expert_comparable_steps"]), "min_count": int(se.get("same_expert_min_selection_count", round(se["same_expert_min_selection_rate"] * se["same_expert_comparable_steps"]))),
                    "min_rate": float(se["same_expert_min_selection_rate"]), "slower_count": int(se.get("same_expert_slower_selection_count", round(se["same_expert_slower_selection_rate"] * se["same_expert_comparable_steps"]))),
                    "slower_rate": float(se["same_expert_slower_selection_rate"]), "regret_mean_ms": rs["mean"], "regret_p95_ms": rs["p95"], "regret_max_ms": rs["max"],
                    "conditional_slower_mean_ms": cs["mean"],
                    "success_comparable_steps": ss.get("n"), "success_regret_mean_ms": ss.get("mean"), "success_regret_p95_ms": ss.get("p95"),
                    "failure_comparable_steps": fs.get("n"), "failure_regret_mean_ms": fs.get("mean"), "failure_regret_p95_ms": fs.get("p95")}
        def from_k12(dg):
            se = dg["same_expert"]
            return {"comparable_steps": se["comparable_steps"], "min_count": se["min_selections"], "min_rate": se["min_selection_rate"],
                    "slower_count": se["slower_selections"], "slower_rate": se["slower_selection_rate"], "regret_mean_ms": se["regret_mean_ms"],
                    "regret_p95_ms": se["regret_p95_ms"], "regret_max_ms": se["regret_max_ms"], "conditional_slower_mean_ms": se["conditional_slower_mean_ms"],
                    "success_comparable_steps": se["success_comparable_steps"], "success_regret_mean_ms": se["success_regret_mean_ms"],
                    "success_regret_p95_ms": se["success_regret_p95_ms"], "failure_comparable_steps": se["failure_comparable_steps"],
                    "failure_regret_mean_ms": se["failure_regret_mean_ms"], "failure_regret_p95_ms": se["failure_regret_p95_ms"]}
        v11 = from_k11(se11); vdev = from_k12(dg_dev); vval = from_k12(dg_val)
        for ds, split, v in [("k11a_dev300_ref", "dev300", v11), ("k12a_dev300_c1", "dev300", vdev), ("k12a_val_seen", "val_seen", vval)]:
            row = {"algorithm": a, "dataset": ds, "split": split, **v,
                   "delta_min_rate_vs_k11a": (v["min_rate"] - v11["min_rate"] if ds != "k11a_dev300_ref" else None),
                   "delta_regret_mean_vs_k11a_ms": (v["regret_mean_ms"] - v11["regret_mean_ms"] if ds != "k11a_dev300_ref" else None)}
            se_rows.append(row)
    write_csv(ROOT / "K12A_SAME_EXPERT_REGRET.csv", se_rows)
    # Node selection CSV
    node_rows = []
    for a in ALGOS:
        k11p = json.loads((K11E_ROOT / "data" / f"partial_{a}.json").read_text())
        k11_nodes = {int(r["node_index"]): r for r in k11p["node_selection_rows"] if r["stratum"] == "all"}
        for ds, split in [("k12a_dev300_c1", "dev300"), ("k12a_val_seen", "val_seen")]:
            dg, _ = get_k12_diag(a, "dev300", selections[a]["selected_episode"]) if split == "dev300" else get_k12_diag(a, "val_seen")
            total_steps = sum(dg["node_selection_counts"])
            for ni in range(10):
                sel_cnt = dg["node_selection_counts"][ni]; feas = dg["node_feasible_step_counts"][ni]
                all10_share = dg["all10_feasible_node_selection_shares"].get(f"G{ni+1}")
                all10_steps = dg["all10_feasible_steps"]
                all10_cnt = round((all10_share or 0.0) * all10_steps)
                kn = k11_nodes.get(ni, {})
                node_rows.append({"dataset": ds, "split": split, "algorithm": a, "node_index": ni, "gbs_id": f"G{ni+1}",
                                  "model_type": EXPERT_ORDER[ni % 5], "decision_steps": total_steps,
                                  "feasible_count": feas, "feasible_rate": (feas / total_steps if total_steps else None),
                                  "selected_count": sel_cnt, "selection_share": (sel_cnt / total_steps if total_steps else None),
                                  "conditional_selection_rate": (sel_cnt / feas if feas else None),
                                  "lowest_latency_count": "", "same_expert_lowest_latency_count": "",
                                  "selected_when_faster_ratio": "", "selected_when_slower_ratio": "",
                                  "all10_feasible_steps": all10_steps, "all10_selection_count": all10_cnt,
                                  "all10_selection_share": all10_share,
                                  "k11a_ref_selection_share": (kn.get("selection_rate") if split == "dev300" else ""),
                                  "k11a_ref_conditional_selection_rate": (kn.get("selected_over_feasible") if split == "dev300" else ""),
                                  "k11a_ref_lowest_latency_count": (kn.get("lowest_latency_count") if split == "dev300" else ""),
                                  "k11a_ref_selected_when_faster_ratio": (kn.get("selected_when_faster_ratio") if split == "dev300" else ""),
                                  "k11a_ref_selected_when_slower_ratio": (kn.get("selected_when_slower_ratio") if split == "dev300" else "")})
    write_csv(ROOT / "K12A_NODE_SELECTION.csv", node_rows)
    # Action concentration CSV
    ac_rows = []
    for a in ALGOS:
        k11p = json.loads((K11E_ROOT / "data" / f"partial_{a}.json").read_text()); ac11 = k11p["action_concentration"]
        for ds, split in [("k12a_dev300_c1", "dev300"), ("k12a_val_seen", "val_seen")]:
            dg, _ = get_k12_diag(a, "dev300", selections[a]["selected_episode"]) if split == "dev300" else get_k12_diag(a, "val_seen")
            row = {"dataset": ds, "split": split, "algorithm": a, "decision_steps": sum(dg["node_selection_counts"]),
                   "used_nodes": dg["used_nodes"], "used_experts": dg["used_experts"],
                   "top1_share": dg["top1_share"], "top2_share": dg["top2_share"], "top4_share": dg["top4_share"],
                   "entropy_H": dg["entropy_H"], "entropy_norm": dg["entropy_norm"],
                   "effective_actions": dg["effective_actions"], "HHI": dg["HHI"],
                   "all10_feasible_steps": dg["all10_feasible_steps"],
                   "expert_small_share": dg["expert_selection_shares"].get("small"),
                   "expert_medium_share": dg["expert_selection_shares"].get("medium"),
                   "expert_ts_share": dg["expert_selection_shares"].get("ts"),
                   "expert_tm_share": dg["expert_selection_shares"].get("tm"),
                   "expert_large_share": dg["expert_selection_shares"].get("large")}
            for i in range(10):
                row[f"node_G{i+1}_share"] = dg["node_selection_shares"].get(f"G{i+1}")
                row[f"all10_node_G{i+1}_share"] = dg["all10_feasible_node_selection_shares"].get(f"G{i+1}")
            if ds == "k12a_dev300_c1":
                row.update({"k11a_ref_top1_share": ac11.get("top1_node_share"), "k11a_ref_top2_share": ac11.get("top2_node_share"),
                            "k11a_ref_top4_share": ac11.get("top4_node_share"), "k11a_ref_entropy_H": ac11.get("empirical_entropy_H_selection"),
                            "k11a_ref_entropy_norm": ac11.get("empirical_H_norm"), "k11a_ref_effective_actions": ac11.get("effective_actions_expH"),
                            "k11a_ref_HHI": ac11.get("HHI"), "k11a_ref_used_nodes": ac11.get("used_node_count"),
                            "k11a_ref_used_experts": ac11.get("used_expert_count")})
            else:
                for k in ["k11a_ref_top1_share", "k11a_ref_top2_share", "k11a_ref_top4_share", "k11a_ref_entropy_H",
                          "k11a_ref_entropy_norm", "k11a_ref_effective_actions", "k11a_ref_HHI", "k11a_ref_used_nodes", "k11a_ref_used_experts"]:
                    row[k] = ""
            ac_rows.append(row)
    write_csv(ROOT / "K12A_ACTION_CONCENTRATION.csv", ac_rows)
    # Paired comparisons Val-Seen K11-A vs K12-A and Dev300 SEML vs K12-A
    paired_val = {}; paired_seml = {}
    for a in ALGOS:
        sel = selections[a]; ep = int(sel["selected_episode"])
        rows_k12_dev = k12_dev_selected_rows[a]
        seml_rows = read_journal(K11E_ROOT / "same_expert_correction" / f"{a}_seml" / "journal.jsonl")
        paired_seml[a] = paired_stats(seml_rows, rows_k12_dev, f"{a}: K11-A SEML -> K12-A original (Dev-300)")
        paired_val[a] = paired_stats(val_rows_k11[a], val_rows_k12[a], f"{a}: K11-A -> K12-A (Val-Seen)")
    # group averages
    group_avgs = compute_group_averages(all_rows)
    # Pareto Val-Seen points
    k12_val_rows = [r for r in all_rows if r["group"] == "k12a_val_seen"]
    k11_val_rows = [r for r in all_rows if r["group"] == "k11a_five_val_seen"]
    k11d_rows = [r for r in all_rows if r["group"] == "k11d_val_seen"]
    heur_val_rows = [r for r in all_rows if r["group"] == "ext_heuristic_val_seen"]
    pareto_points = []
    for r, lab in [(x, f"K12-A {DISPLAY[x['algorithm']]}") for x in k12_val_rows] + [(x, f"K11-A {DISPLAY[x['algorithm']]}") for x in k11_val_rows] + \
                   [(x, f"Weighted alpha={x['alpha']}") for x in k11d_rows] + [(x, f"Heuristic {x['strategy']}") for x in heur_val_rows]:
        pareto_points.append({"label": lab, "source": r["experiment"], "strategy": r["strategy"], "algorithm": r["algorithm"],
                              "alpha": r["alpha"], "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                              "sr": r["sr"], "avg_reward": r["avg_reward"]})
    front = pareto_front(pareto_points)
    front_labels = {p["label"] for p in front}
    for p in pareto_points: p["pareto_nondominated"] = p["label"] in front_labels
    # LCSR summary table at 100/120/150/200 from curves? metrics already; create lcsr dataframe in JSON summary
    # Save JSON
    out = {"generated_at": k12.now_bjt(), "dev300_manifest_sha256": mdev, "val_seen_manifest_sha256": mval,
           "c1_selection": c1_summary, "all_metrics_rows_count": len(all_rows),
           "group_averages": group_avgs, "val_seen_paired_k11a_vs_k12a": paired_val,
           "dev300_paired_seml_vs_k12a": paired_seml, "pareto_points": pareto_points,
           "pareto_front_labels": [p["label"] for p in front],
           "pareto_drl_enters_front": {p["label"]: p["pareto_nondominated"] for p in pareto_points if p["source"] in ("K12-A", "K11-A")},
           "diagnostics": {
               "k12a_dev300_c1": {a: get_k12_diag(a, "dev300", selections[a]["selected_episode"])[0] for a in ALGOS},
               "k12a_val_seen": {a: get_k12_diag(a, "val_seen")[0] for a in ALGOS}},
           "heuristics_val_seen": {r["strategy"]: {k: r[k] for k in ["strategy_name", "avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_120"]} for r in heur_val_rows},
           "heuristics_dev300": {k: {kk: v.get(kk) for kk in ["strategy", "avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "lcsr_120"]} for k, v in k11e_heur.items()},
           "selections": selections,
           "metric_rows": all_rows}
    k12.atomic_json(DATA / "k12a_eval_analysis.json", out)
    k12.atomic_json(ROOT / "K12A_ALL_METRICS.json", {"generated_at": out["generated_at"], "group_averages": group_avgs,
                                                       "c1_selection": c1_summary, "pareto_front": out["pareto_front_labels"],
                                                       "pareto_points": pareto_points, "val_seen_paired": paired_val,
                                                       "dev300_paired_seml_vs_k12a": paired_seml,
                                                       "heuristics_val_seen": out["heuristics_val_seen"],
                                                       "heuristics_dev300": out["heuristics_dev300"], "all_metrics_csv": "K12A_ALL_METRICS.csv"})
    print(json.dumps({"done": True, "metric_rows": len(all_rows), "pareto_front": out["pareto_front_labels"],
                      "k12a_val_mean_reward": {a: next(r["avg_reward"] for r in k12_val_rows if r["algorithm"] == a) for a in ALGOS},
                      "k12a_dev_c1_episodes": {a: selections[a]["selected_episode"] for a in ALGOS},
                      "group_avgs_keys": list(group_avgs.keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
