#!/usr/bin/env python3
"""Comprehensive recomputation, Pareto + fixed-policy mixture boundary,
map-cluster paired bootstrap (10,000 reps, fixed seed), and figure source CSV
preparation for all 11 strategies x 2 experiment groups."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403

DATA = ROOT / "data"
PLOTS = ROOT / "plots"
SRC = PLOTS / "source"
SRC.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports"
BOOT_REPS = 10000
BOOT_SEED = int(SEEDS["bootstrap"])
BOOT_METRICS = ["swse", "sr", "lcsr_120", "l_succ_ms"]
SORTED_STRATEGIES = ALGOS + FIXED


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def write_csv(path, rows, cols=None):
    rows = list(rows)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k))) for k in cols})
    tmp.replace(p)


def load_canonical_datasets():
    """Return datasets dict id -> (meta, rows), with 14 DRL + 4 shared fixed."""
    tasks, _, msha, ids_sha = load_tasks("val_seen")
    expected_ids = [str(t["episode_id"]) for t in tasks]
    ds = {}
    align_rows = []
    # DRL
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            p = ROOT / "val_seen" / exp / strat / "journal.jsonl"
            if not p.exists():
                raise FileNotFoundError(p)
            rows = read_journal(p, drop_partial=False)
            ds[f"{exp}:{strat}"] = {"meta": {"experiment": exp, "strategy_key": strat,
                                             "algorithm": ALGO_DISPLAY[strat],
                                             "policy_type": "drl", "shared": False,
                                             "source_path": str(p)}, "rows": rows}
            ids = [str(r["task_id"]) for r in rows]
            align_rows.append({
                "dataset": f"{exp}:{strat}", "experiment": exp, "strategy_key": strat,
                "algorithm": ALGO_DISPLAY[strat], "policy_type": "drl",
                "n_rows": len(rows), "n_unique_task_ids": len(set(ids)),
                "task_set_equals_val_seen": set(ids) == set(expected_ids),
                "order_equals_val_seen": ids == expected_ids,
                "n_expected": len(expected_ids), "source_path": str(p),
                "journal_sha256": sha256_file(p),
                "selected_episode": rows[0].get("checkpoint_episode") if rows else None,
                "checkpoint_sha256": rows[0].get("checkpoint_sha256") if rows else None,
            })
    # fixed
    for strat in FIXED:
        p = ROOT / "fixed_policies" / strat / "journal.jsonl"
        if not p.exists():
            raise FileNotFoundError(p)
        rows = read_journal(p, drop_partial=False)
        ds[f"SHARED:{strat}"] = {"meta": {"experiment": "SHARED", "strategy_key": strat,
                                          "algorithm": FIXED_DISPLAY[strat],
                                          "policy_type": "fixed", "shared": True,
                                          "source_path": str(p)}, "rows": rows}
        ids = [str(r["task_id"]) for r in rows]
        align_rows.append({
            "dataset": f"SHARED:{strat}", "experiment": "SHARED", "strategy_key": strat,
            "algorithm": FIXED_DISPLAY[strat], "policy_type": "fixed",
            "n_rows": len(rows), "n_unique_task_ids": len(set(ids)),
            "task_set_equals_val_seen": set(ids) == set(expected_ids),
            "order_equals_val_seen": ids == expected_ids,
            "n_expected": len(expected_ids), "source_path": str(p),
            "journal_sha256": sha256_file(p), "selected_episode": None,
            "checkpoint_sha256": None,
        })
    # strict alignment assertion
    for r in align_rows:
        if not (r["n_rows"] == r["n_expected"] and r["n_unique_task_ids"] == r["n_expected"]
                and r["task_set_equals_val_seen"] and r["order_equals_val_seen"]):
            raise RuntimeError(f"task alignment failed {r}")
    # Also verify row-by-row task_id equality across all datasets
    ref = [str(t["episode_id"]) for t in tasks]
    for k, v in ds.items():
        if [str(r["task_id"]) for r in v["rows"]] != ref:
            raise RuntimeError(f"row-by-row task alignment failed for {k}")
    write_csv(DATA / "task_alignment_audit.csv", align_rows)
    return ds, tasks, expected_ids


def build_group_metrics(ds, tasks):
    """Only recompute from raw canonical rows; return 22 group-view rows + 18 dataset rows."""
    dataset_metrics = {}
    for did, obj in ds.items():
        m = compute_extended_metrics(obj["rows"])
        dataset_metrics[did] = m
    # ensure some prepared metrics match raw recomputation
    prep_checks = []
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            p = DATA / "prepared" / f"val_{exp}_{strat}.json"
            if p.exists():
                pr = json.loads(p.read_text())
                m = dataset_metrics[f"{exp}:{strat}"]
                prep_checks.append({
                    "dataset": f"{exp}:{strat}",
                    "max_abs_metric_diff": max(abs(float(pr.get(k, m.get(k)) or 0) - float(m.get(k) or 0))
                                               for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "swse", "lcsr_120")
                                               if pr.get(k) is not None and m.get(k) is not None),
                })
    for strat in FIXED:
        p = DATA / "prepared" / f"fixed_{strat}.json"
        if p.exists():
            pr = json.loads(p.read_text())
            m = dataset_metrics[f"SHARED:{strat}"]
            prep_checks.append({"dataset": f"SHARED:{strat}",
                                "max_abs_metric_diff": max(abs(float(pr.get(k, m.get(k)) or 0) - float(m.get(k) or 0))
                                                           for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "swse", "lcsr_120")
                                                           if pr.get(k) is not None and m.get(k) is not None)})
    if any(c["max_abs_metric_diff"] > 1e-9 for c in prep_checks):
        raise RuntimeError(f"prepared vs recomputed metric drift: {prep_checks}")
    write_csv(DATA / "recompute_consistency_check.csv", prep_checks)
    # group-view rows
    sel_all = (load_json(DATA / "c1_selected_checkpoints.json", {}) or {}).get("selected", {})
    group_rows = []
    for exp in EXPERIMENTS:
        for strat in [a for a in ALGOS] + FIXED:
            is_fixed = strat in FIXED
            did = f"SHARED:{strat}" if is_fixed else f"{exp}:{strat}"
            obj = ds[did]
            m = dataset_metrics[did]
            meta = obj["meta"]
            if is_fixed:
                reused_flag = bool(strat != "raga_f1")
            else:
                reused_flag = bool(((sel_all.get(exp) or {}).get(strat) or {}).get("val_seen_mode") == "historical_reuse")
            rec = {
                "experiment": exp, "strategy_key": strat,
                "algorithm": FIXED_DISPLAY[strat] if is_fixed else ALGO_DISPLAY[strat],
                "strategy_type": "fixed" if is_fixed else "drl",
                "shared_fixed_policy": bool(is_fixed),
                "dataset_id": did,
                "checkpoint_episode": obj["rows"][0].get("checkpoint_episode") if not is_fixed else None,
                "checkpoint_path": obj["rows"][0].get("checkpoint_path") if not is_fixed else "",
                "checkpoint_sha256": obj["rows"][0].get("checkpoint_sha256") if not is_fixed else None,
                "source_journal_path": meta["source_path"],
                "source_journal_sha256": sha256_file(meta["source_path"]),
                "reused_historical": reused_flag,
            }
            rec.update(m)
            group_rows.append(rec)
    # flatten CSV
    keys_base = [
        "experiment", "strategy_key", "algorithm", "strategy_type", "shared_fixed_policy",
        "dataset_id", "checkpoint_episode", "checkpoint_path", "checkpoint_sha256",
        "source_journal_path", "source_journal_sha256",
        "n", "n_success", "n_failure", "n_zero_service", "avg_reward", "sr", "sr_pct",
        "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
        "success_avg_cumulative_latency_s", "swse", "swse_x100",
        "swse_sr_times_latency_formula", "swse_formula_max_abs_diff",
        "lcsr_primary_tau_ms", "lcsr_120", "lcsr_120_pct",
        "reward_success_contrib", "reward_failure_contrib", "reward_contrib_sum",
        "reward_contrib_sum_abs_diff_from_avg", "swse_minus_reward_success_contrib",
        "failure_reward_share", "success_conditional_avg_reward",
        "failure_conditional_avg_reward", "success_decision_steps_mean",
        "failure_decision_steps_mean", "failure_successful_service_latency_mean_ms",
        "n_failure_with_services", "failure_avg_cumulative_latency_ms_with_services",
    ] + [f"lcsr_{t}" for t in LCSR_THRESHOLDS] + [f"lcsr_{t}_pct" for t in LCSR_THRESHOLDS] + [
        "swse_contribution_sum_check", "lcsr_120_contribution_sum_check",
    ]
    write_csv(DATA / "all_strategy_val_seen_metrics.csv", group_rows, keys_base)
    # JSON with full fields
    (DATA / "all_strategy_val_seen_metrics.json").write_text(json.dumps({
        "schema": "all_strategy_val_seen_metrics_v1",
        "generated_at": now_bjt(),
        "note": "Recomputed from per-task raw data; all denominators N=2498; fixed strategies shared across groups",
        "rows": group_rows,
    }, ensure_ascii=False, indent=2) + "\n")
    # decomposition CSV
    dec_cols = ["experiment", "strategy_key", "algorithm", "strategy_type", "n", "n_success", "n_failure",
                "avg_reward", "swse", "reward_success_contrib", "reward_failure_contrib",
                "reward_contrib_sum", "reward_contrib_sum_abs_diff_from_avg",
                "success_conditional_avg_reward", "failure_conditional_avg_reward",
                "success_avg_single_step_latency_ms", "failure_successful_service_latency_mean_ms",
                "n_failure_with_services", "success_decision_steps_mean", "failure_decision_steps_mean",
                "failure_reward_share", "max_failure_latency_under_120_share"]
    dec_rows = []
    for r in group_rows:
        # compute share of failures with avg step latency <=120 (positive raw reward contribution despite failure)
        did = r["dataset_id"]
        rows = ds[did]["rows"]
        fails = []
        for x in rows:
            if not bool(x["success"]):
                T = int(x.get("valid_mec_service_count", x.get("valid_service_steps", 0)))
                D = float(x.get("cumulative_e2e_ms", x.get("cumulative_e2e_latency_ms", 0.0)))
                if T > 0:
                    fails.append(D / T)
        low_fail = (sum(1 for l in fails if l <= 120.0) / len(fails)) if fails else None
        rr = dict(r)
        rr["max_failure_latency_under_120_share"] = low_fail
        dec_rows.append(rr)
    write_csv(DATA / "reward_contribution_decomposition.csv", dec_rows, dec_cols)
    return group_rows, dataset_metrics, dec_rows


def compute_pareto_and_mixture(group_rows):
    by = {(r["experiment"], r["strategy_key"]): r for r in group_rows}
    # Pareto per group over 11 strategies: maximize SR, minimize L_succ
    pareto_rows = []
    for exp in EXPERIMENTS:
        strs = ALGOS + FIXED
        pts = []
        for s in strs:
            r = by[(exp, s)]
            pts.append({"experiment": exp, "strategy_key": s, "algorithm": r["algorithm"],
                        "strategy_type": r["strategy_type"],
                        "sr": float(r["sr"]), "sr_pct": float(r["sr_pct"]),
                        "l_succ_ms": float(r["success_avg_single_step_latency_ms"]),
                        "avg_reward": float(r["avg_reward"]), "swse": float(r["swse"]),
                        "c_succ_ms": float(r["success_avg_cumulative_latency_ms"])})
        # dominated if exists q with SR_q >= SR_p and L_q <= L_p and at least one strict (within tolerance 1e-12)
        for p in pts:
            doms = []
            for q in pts:
                if q["strategy_key"] == p["strategy_key"]:
                    continue
                if q["sr"] >= p["sr"] - 1e-12 and q["l_succ_ms"] <= p["l_succ_ms"] + 1e-12 and \
                   (q["sr"] > p["sr"] + 1e-12 or q["l_succ_ms"] < p["l_succ_ms"] - 1e-12):
                    doms.append(q["strategy_key"])
            p["pareto_dominated"] = bool(doms)
            p["dominated_by"] = ";".join(doms)
            p["dominates_count"] = sum(1 for q in pts if q["strategy_key"] != p["strategy_key"] and
                                       p["sr"] >= q["sr"] - 1e-12 and p["l_succ_ms"] <= q["l_succ_ms"] + 1e-12 and
                                       (p["sr"] > q["sr"] + 1e-12 or p["l_succ_ms"] < q["l_succ_ms"] - 1e-12))
            p["pareto_frontier"] = not p["pareto_dominated"]
            p["strength_note"] = ("non-dominated frontier" if not p["pareto_dominated"] else
                                  f"dominated by {len(doms)}: {', '.join(doms)}")
            pareto_rows.append(p)
    write_csv(DATA / "pareto_analysis.csv", pareto_rows)

    # Fixed-policy random mixture reference boundary.
    # For mixture weights w_j (sum=1), p=sum w_j SR_j, Y=sum w_j SR_j L_j, L=Y/p.
    # The achievable (p,Y) set is convex hull of fixed points (SR_j, SR_j*L_j); lower hull minimizes Y at p.
    fixed_pts = []
    for strat in FIXED:
        r = by[("K10-A", strat)]
        sr = float(r["sr"])
        L = float(r["success_avg_single_step_latency_ms"])
        fixed_pts.append({"strategy_key": strat, "algorithm": FIXED_DISPLAY[strat],
                          "sr": sr, "l_succ_ms": L, "y": sr * L})
    # lower convex hull in (x=sr, y=sr*L): sort by x, keep min y duplicates
    pts = sorted(fixed_pts, key=lambda z: (z["sr"], z["y"]))
    uniq = []
    for p in pts:
        if uniq and abs(p["sr"] - uniq[-1]["sr"]) < 1e-15:
            if p["y"] < uniq[-1]["y"]:
                uniq[-1] = p
        else:
            uniq.append(p)
    hull = []
    for p in uniq:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # cross product of (b-a) and (p-b); lower hull keeps counter-clockwise (cross >0)
            cross = (b["sr"] - a["sr"]) * (p["y"] - b["y"]) - (b["y"] - a["y"]) * (p["sr"] - b["sr"])
            if cross <= 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)
    # If hull has points not covering extreme x due to y minimization? Lower hull endpoints include min/max x.
    # Build segment helpers
    def lower_y_at(sr):
        if sr < hull[0]["sr"] - 1e-12 or sr > hull[-1]["sr"] + 1e-12:
            return None, None
        if abs(sr - hull[0]["sr"]) <= 1e-12:
            return hull[0]["y"], {hull[0]["strategy_key"]: 1.0}
        if abs(sr - hull[-1]["sr"]) <= 1e-12:
            return hull[-1]["y"], {hull[-1]["strategy_key"]: 1.0}
        for i in range(len(hull) - 1):
            a, b = hull[i], hull[i + 1]
            if a["sr"] - 1e-12 <= sr <= b["sr"] + 1e-12:
                if abs(b["sr"] - a["sr"]) < 1e-15:
                    return min(a["y"], b["y"]), {a["strategy_key"]: 1.0}
                t = (sr - a["sr"]) / (b["sr"] - a["sr"])
                y = a["y"] + t * (b["y"] - a["y"])
                w = {a["strategy_key"]: 1.0 - t, b["strategy_key"]: t}
                return y, {k: v for k, v in w.items() if v > 1e-15}
        return None, None
    # dense boundary for same group rows / plotting (both groups share)
    boundary_rows = []
    grid = np.linspace(hull[0]["sr"], hull[-1]["sr"], 401)
    for g in grid:
        y, w = lower_y_at(float(g))
        if y is None:
            continue
        p = float(g)
        boundary_rows.append({"experiment": "SHARED", "sr": p, "sr_pct": p * 100.0,
                              "y_sr_times_L": y, "l_mix_ms": y / p,
                              "weights": json.dumps(w, sort_keys=True)})
    # also per-group copies for figure source
    all_boundary = []
    for exp in EXPERIMENTS:
        for r in boundary_rows:
            rr = dict(r); rr["experiment"] = exp
            all_boundary.append(rr)
    write_csv(DATA / "fixed_mixture_boundary.csv", all_boundary)
    # Fixture point details
    mixture_info = {
        "fixed_points": fixed_pts,
        "lower_convex_hull": hull,
        "formula": "p_mix=sum_j w_j SR_j; L_mix=sum_j(w_j SR_j L_succ,j)/p_mix; sum_j w_j=1,w_j>=0",
        "method": "Lower convex hull in (SR, SR*L_succ) over all four fixed policies; equal-SR boundary solves min Y at p; equal-latency boundary solves max p with L_boundary(p)<=L_target. No extrapolation outside [min fixed SR, max fixed SR].",
        "fixed_policy_keys": FIXED,
        "sr_range_fixed": [hull[0]["sr"], hull[-1]["sr"]],
    }
    # tradeoff per group & DRL (all 7 DRL + maybe fixed? focus DRL)
    trade_rows = []
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            r = by[(exp, strat)]
            sr_d = float(r["sr"]); L_d = float(r["success_avg_single_step_latency_ms"])
            # equal-SR: fixed min L at same SR
            y_eq, w_eq = lower_y_at(sr_d)
            if y_eq is None:
                eq_feasible = False; eq_L = None; eq_saving = None; eq_saving_pct = None; eq_w = None
                eq_note = "out_of_range: DRL SR outside fixed-mixture achievable [min SR, max SR]; no extrapolation"
            else:
                eq_feasible = True; eq_L = y_eq / sr_d; eq_saving = eq_L - L_d; eq_saving_pct = 100.0 * eq_saving / eq_L if eq_L > 0 else None
                eq_w = w_eq; eq_note = "feasible_fixed_mixture_equal_SR"
            # equal-latency: max SR of fixed mixture with L_mix <= L_d
            # evaluate hull parameter p; L(p)=Y_min(p)/p. Since lower hull convex and p>0, find max p with L(p)<=L_d.
            # use dense scan + analytic refine
            ps = np.linspace(hull[0]["sr"], hull[-1]["sr"], 50001)
            Ls = np.array([lower_y_at(float(p))[0] / p for p in ps])
            lat_feasible_pts = ps[Ls <= L_d + 1e-12]
            if len(lat_feasible_pts) == 0:
                lat_feasible = False; p_best = None; lat_w = None; lat_note = "infeasible_or_out_of_range: DRL latency below fixed-mixture achievable boundary"
            else:
                p_best = float(lat_feasible_pts.max())
                y_b, w_b = lower_y_at(p_best)
                lat_feasible = True; lat_w = w_b
                lat_note = "feasible_fixed_mixture_equal_latency_budget"
            sr_gain_pp = (sr_d - p_best) * 100.0 if lat_feasible else None
            trade_rows.append({
                "experiment": exp, "strategy_key": strat, "algorithm": ALGO_DISPLAY[strat],
                "drl_sr": sr_d, "drl_sr_pct": sr_d * 100.0, "drl_l_succ_ms": L_d,
                "fixed_equal_sr_feasible": eq_feasible,
                "fixed_equal_sr_min_l_ms": eq_L,
                "drl_latency_saving_ms_vs_fixed_equal_sr": eq_saving,
                "drl_latency_saving_pct_vs_fixed_equal_sr": eq_saving_pct,
                "fixed_equal_sr_weights": json.dumps(eq_w, sort_keys=True) if eq_w else "",
                "equal_sr_note": eq_note,
                "fixed_equal_latency_feasible": lat_feasible,
                "fixed_equal_latency_max_sr": p_best,
                "fixed_equal_latency_max_sr_pct": (p_best * 100.0) if p_best is not None else None,
                "drl_sr_gain_pp_vs_fixed_equal_latency": sr_gain_pp,
                "fixed_equal_latency_weights": json.dumps(lat_w, sort_keys=True) if lat_w else "",
                "equal_latency_note": lat_note,
            })
    write_csv(DATA / "pareto_vs_fixed_mixture.csv", trade_rows)
    mixture_info["generated_at"] = now_bjt()
    (DATA / "fixed_mixture_boundary_meta.json").write_text(json.dumps(mixture_info, ensure_ascii=False, indent=2) + "\n")
    return pareto_rows, boundary_rows, trade_rows, mixture_info


def map_cluster_bootstrap(ds, group_rows, tasks):
    """Paired map-cluster bootstrap with identical resampled maps across all policies."""
    # dataset order: 14 DRL + 4 fixed
    dataset_ids = [f"{exp}:{strat}" for exp in EXPERIMENTS for strat in ALGOS] + [f"SHARED:{s}" for s in FIXED]
    # task order reference from first dataset
    ref_rows = ds[dataset_ids[0]]["rows"]
    task_ids = [str(r["task_id"]) for r in ref_rows]
    task_by_id = {str(t["episode_id"]): t for t in tasks}
    map_ids = [str(r.get("map_id", r.get("map"))) for r in ref_rows]
    # verify each row task order & map same
    for did in dataset_ids:
        rr = ds[did]["rows"]
        if [str(r["task_id"]) for r in rr] != task_ids:
            raise RuntimeError(f"task alignment failed in bootstrap {did}")
        if [str(r.get("map_id", r.get("map"))) for r in rr] != map_ids:
            raise RuntimeError(f"map alignment failed in bootstrap {did}")
    unique_maps = sorted(set(map_ids))
    M = len(unique_maps)
    map_to_i = {m: i for i, m in enumerate(unique_maps)}
    map_idx = np.array([map_to_i[m] for m in map_ids], dtype=np.int64)
    map_n = np.bincount(map_idx, minlength=M).astype(np.float64)
    # Per-strategy task arrays and map aggregates
    map_sums = {k: {} for k in ["R", "S", "SWSE", "LCSR120", "SL"]}
    for did in dataset_ids:
        rr = ds[did]["rows"]
        S = np.array([1.0 if bool(r["success"]) else 0.0 for r in rr], dtype=np.float64)
        R = np.array([float(r.get("actual_episode_reward", r.get("original_reward", 0.0))) for r in rr], dtype=np.float64)
        T = np.array([int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0))) for r in rr], dtype=np.float64)
        D = np.array([float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0))) for r in rr], dtype=np.float64)
        L = np.where(T > 0, D / np.maximum(T, 1.0), np.nan)
        validL = np.isfinite(L)
        swse_t = S * R
        lcsr_t = np.array([1.0 if (S[i] > 0.5 and validL[i] and L[i] <= 120.0) else 0.0 for i in range(len(S))])
        sl_t = np.where(S > 0.5, np.where(validL, S * L, 0.0), 0.0)
        # success with L must all have T>0; assert
        if np.any((S > 0.5) & (~validL)):
            raise RuntimeError(f"success without valid latency in {did}")
        map_sums["R"][did] = np.bincount(map_idx, weights=R, minlength=M)
        map_sums["S"][did] = np.bincount(map_idx, weights=S, minlength=M)
        map_sums["SWSE"][did] = np.bincount(map_idx, weights=swse_t, minlength=M)
        map_sums["LCSR120"][did] = np.bincount(map_idx, weights=lcsr_t, minlength=M)
        map_sums["SL"][did] = np.bincount(map_idx, weights=sl_t, minlength=M)
    rng = np.random.default_rng(BOOT_SEED)
    draw_idx = rng.integers(0, M, size=(BOOT_REPS, M))
    C = np.zeros((BOOT_REPS, M), dtype=np.float64)
    for b in range(BOOT_REPS):
        C[b] = np.bincount(draw_idx[b], minlength=M)
    N_b = C @ map_n
    # stack matrices (M, D)
    mat = {k: np.stack([map_sums[k][did] for did in dataset_ids], axis=1) for k in map_sums}
    totals = {k: C @ mat[k] for k in mat}
    boot_arrays = {}
    boot_arrays["avg_reward"] = totals["R"] / N_b[:, None]
    boot_arrays["sr"] = totals["S"] / N_b[:, None]
    boot_arrays["swse"] = totals["SWSE"] / N_b[:, None]
    boot_arrays["lcsr_120"] = totals["LCSR120"] / N_b[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_arrays["l_succ_ms"] = np.where(totals["S"] > 0.5, totals["SL"] / totals["S"], np.nan)
    # Point estimates canonical
    point = {did: compute_extended_metrics(ds[did]["rows"]) for did in dataset_ids}
    metric_key_map = {"swse": "swse", "sr": "sr", "lcsr_120": "lcsr_120", "l_succ_ms": "success_avg_single_step_latency_ms"}
    # bootstrap summary per dataset
    summary_rows = []
    for di, did in enumerate(dataset_ids):
        meta = ds[did]["meta"]
        for metric in BOOT_METRICS:
            arr = boot_arrays[metric][:, di]
            arr = arr[np.isfinite(arr)]
            pt = point[did].get(metric_key_map[metric])
            if len(arr) == 0:
                lo = hi = bmean = bsd = None
            else:
                lo, hi = np.percentile(arr, [2.5, 97.5])
                bmean = float(np.mean(arr)); bsd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                lo = float(lo); hi = float(hi)
            summary_rows.append({
                "dataset_id": did, "experiment": meta["experiment"],
                "strategy_key": meta["strategy_key"], "algorithm": meta["algorithm"],
                "metric": metric, "point": pt, "ci_low_95": lo, "ci_high_95": hi,
                "boot_mean": bmean, "boot_sd": bsd, "n_boot": len(arr),
            })
    write_csv(DATA / "bootstrap_summary.csv", summary_rows)

    # Helpers for group-view strategy -> dataset id
    def did_for(exp, strat):
        return f"SHARED:{strat}" if strat in FIXED else f"{exp}:{strat}"
    did_index = {did: i for i, did in enumerate(dataset_ids)}
    # pair comparison sampler
    pairwise_rows = []
    def add_pair(scope, exp_label, sA, sB, A_did, B_did, labelA, labelB, focus_category=None):
        for metric in BOOT_METRICS:
            arrA = boot_arrays[metric][:, did_index[A_did]]
            arrB = boot_arrays[metric][:, did_index[B_did]]
            good = np.isfinite(arrA) & np.isfinite(arrB)
            diff = arrA[good] - arrB[good]
            pA = point[A_did].get(metric_key_map[metric])
            pB = point[B_did].get(metric_key_map[metric])
            if pA is None or pB is None or len(diff) == 0:
                pairwise_rows.append({"scope": scope, "experiment": exp_label, "strategy_key_A": sA, "strategy_key_B": sB,
                                      "label_A": labelA, "label_B": labelB, "metric": metric,
                                      "point_A": pA, "point_B": pB, "diff_A_minus_B": None,
                                      "ci_low_95": None, "ci_high_95": None, "p_boot_two_sided": None,
                                      "ci_excludes_0": False, "direction": "insufficient_data"})
                continue
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_boot = float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
            row = {
                "scope": scope, "experiment": exp_label,
                "strategy_key_A": sA, "strategy_key_B": sB,
                "label_A": labelA, "label_B": labelB, "metric": metric,
                "point_A": pA, "point_B": pB, "diff_A_minus_B": float(pA - pB),
                "ci_low_95": float(lo), "ci_high_95": float(hi),
                "p_boot_two_sided": p_boot,
                "ci_excludes_0": bool(lo > 0 or hi < 0),
                "direction": ("A_higher" if pA > pB else ("A_lower" if pA < pB else "equal")),
            }
            if focus_category:
                row["focus_category"] = focus_category
            pairwise_rows.append(row)
    # Within-group all pairs among 11 strategies
    for exp in EXPERIMENTS:
        strs = ALGOS + FIXED
        for i in range(len(strs)):
            for j in range(i + 1, len(strs)):
                sA, sB = strs[i], strs[j]
                add_pair(f"within_group_{exp}", exp, sA, sB,
                         did_for(exp, sA), did_for(exp, sB),
                         FIXED_DISPLAY[sA] if sA in FIXED else ALGO_DISPLAY[sA],
                         FIXED_DISPLAY[sB] if sB in FIXED else ALGO_DISPLAY[sB])
    # Cross-group same DRL algorithm
    for strat in ALGOS:
        add_pair("cross_group_same_algo_K10_minus_K11", "K10-A_vs_K11-A",
                 strat, strat, f"K10-A:{strat}", f"K11-A:{strat}",
                 f"K10-A/{ALGO_DISPLAY[strat]}", f"K11-A/{ALGO_DISPLAY[strat]}")
    # RAGA-F1 vs RAGA-SR shared (once; duplicate semantics for both groups)
    add_pair("fixed_policy_RAGA_F1_minus_RAGA_SR", "SHARED",
             "raga_f1", "raga_sr", "SHARED:raga_f1", "SHARED:raga_sr",
             "RAGA-F1", "RAGA-SR")
    # Multiple comparison correction per (scope, metric) family
    by_family = defaultdict(list)
    for r in pairwise_rows:
        if r.get("p_boot_two_sided") is not None:
            by_family[(r["scope"], r["metric"])].append(r)
    for fam, rows in by_family.items():
        ps = np.array([r["p_boot_two_sided"] for r in rows], dtype=np.float64)
        n = len(ps)
        order = np.argsort(ps, kind="mergesort")
        # Holm
        holm = np.empty(n)
        running = 0.0
        for rank, idx in enumerate(order):
            val = (n - rank) * ps[idx]
            running = max(running, val)
            holm[idx] = min(1.0, running)
        # BH
        bh = np.empty(n)
        running = 1.0
        for rank in range(n - 1, -1, -1):
            idx = order[rank]
            val = ps[idx] * n / (rank + 1)
            running = min(running, val)
            bh[idx] = min(1.0, running)
        for i, r in enumerate(rows):
            r["p_holm"] = float(holm[i]); r["p_bh"] = float(bh[i])
            r["significant_holm_0.05"] = bool(holm[i] < 0.05 and r["ci_excludes_0"])
            r["significant_bh_0.05"] = bool(bh[i] < 0.05 and r["ci_excludes_0"])
    write_csv(DATA / "bootstrap_pairwise_all.csv", pairwise_rows)
    # Focus tests
    # determine best SWSE DRL per group and top3 SWSE DRL per group
    by_grp = {(r["experiment"], r["strategy_key"]): r for r in group_rows}
    best_drl = {}
    top3 = {}
    for exp in EXPERIMENTS:
        ranking = sorted(ALGOS, key=lambda s: float(by_grp[(exp, s)]["swse"]), reverse=True)
        best_drl[exp] = ranking[0]
        top3[exp] = ranking[:3]
    focus = []
    def find_row(scope, metric, sA, sB):
        for r in pairwise_rows:
            if r["scope"] == scope and r["metric"] == metric and r["strategy_key_A"] == sA and r["strategy_key_B"] == sB:
                return r
        # allow reversed pair then flip
        for r in pairwise_rows:
            if r["scope"] == scope and r["metric"] == metric and r["strategy_key_A"] == sB and r["strategy_key_B"] == sA:
                rr = dict(r)
                rr["strategy_key_A"], rr["strategy_key_B"] = r["strategy_key_B"], r["strategy_key_A"]
                rr["label_A"], rr["label_B"] = r["label_B"], r["label_A"]
                rr["point_A"], rr["point_B"] = r["point_B"], r["point_A"]
                rr["diff_A_minus_B"] = -r["diff_A_minus_B"]
                rr["ci_low_95"], rr["ci_high_95"] = -r["ci_high_95"], -r["ci_low_95"]
                rr["direction"] = "A_higher" if rr["diff_A_minus_B"] > 0 else ("A_lower" if rr["diff_A_minus_B"] < 0 else "equal")
                return rr
        return None
    for exp in EXPERIMENTS:
        b = best_drl[exp]
        for f in FIXED:
            cat = f"{exp}_best_SWSE_DRL_vs_fixed"
            if b in ALGOS:
                # add_pair orientation A=DRL, B=fixed
                for metric in BOOT_METRICS:
                    arrA = boot_arrays[metric][:, did_index[did_for(exp, b)]]
                    arrB = boot_arrays[metric][:, did_index[did_for(exp, f)]]
                    diff = arrA - arrB
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    p_boot = float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
                    # get corrected p from family row if exists
                    base = find_row(f"within_group_{exp}", metric, b, f)
                    pA = point[did_for(exp, b)].get(metric_key_map[metric]); pB = point[did_for(exp, f)].get(metric_key_map[metric])
                    focus.append({
                        "focus_category": cat, "experiment": exp, "metric": metric,
                        "strategy_key_A": b, "strategy_key_B": f,
                        "label_A": ALGO_DISPLAY[b], "label_B": FIXED_DISPLAY[f],
                        "point_A": pA, "point_B": pB, "diff_A_minus_B": float(pA - pB),
                        "ci_low_95": float(lo), "ci_high_95": float(hi),
                        "p_boot_two_sided": p_boot,
                        "p_holm": base.get("p_holm") if base else None,
                        "p_bh": base.get("p_bh") if base else None,
                        "ci_excludes_0": bool(lo > 0 or hi < 0),
                        "significant_holm_0.05": base.get("significant_holm_0.05") if base else None,
                        "significant_bh_0.05": base.get("significant_bh_0.05") if base else None,
                        "direction": ("A_higher" if pA > pB else ("A_lower" if pA < pB else "equal")),
                    })
    # same algo K10 vs K11
    for strat in ALGOS:
        for metric in BOOT_METRICS:
            base = find_row("cross_group_same_algo_K10_minus_K11", metric, strat, strat)
            if base:
                rr = dict(base); rr["focus_category"] = "same_algo_K10_vs_K11"; focus.append(rr)
    # RAGA-F1 vs RAGA-SR
    for metric in BOOT_METRICS:
        base = find_row("fixed_policy_RAGA_F1_minus_RAGA_SR", metric, "raga_f1", "raga_sr")
        if base:
            rr = dict(base); rr["focus_category"] = "RAGA_F1_vs_RAGA_SR"; focus.append(rr)
    # top3 DRL pairwise per group
    for exp in EXPERIMENTS:
        t3 = top3[exp]
        for i in range(len(t3)):
            for j in range(i + 1, len(t3)):
                sA, sB = t3[i], t3[j]
                for metric in BOOT_METRICS:
                    base = find_row(f"within_group_{exp}", metric, sA, sB)
                    if base:
                        rr = dict(base)
                        rr["focus_category"] = f"{exp}_top3_DRL_pair"
                        focus.append(rr)
    write_csv(DATA / "bootstrap_focus.csv", focus)
    meta = {
        "schema": "map_cluster_paired_bootstrap_v1", "generated_at": now_bjt(),
        "seed": BOOT_SEED, "replicates": BOOT_REPS,
        "method": "Nonparametric paired map-cluster bootstrap: sample 24 maps with replacement (equal probability per unique map); all policies share identical resampled maps/tasks; metrics recomputed from raw per-task rows",
        "cluster_unit": "map_id", "n_unique_maps": M, "unique_maps": unique_maps,
        "map_task_counts": {m: int(map_n[i]) for i, m in enumerate(unique_maps)},
        "metrics": BOOT_METRICS, "primary_tau_ms": 120,
        "confidence_interval": "95% percentile interval",
        "multiple_comparison": "Holm-Bonferroni and Benjamini-Hochberg within each (comparison scope, metric) family; significance_holm_0.05 requires adjusted p<0.05 and 95% CI excluding 0",
        "p_value_definition": "two-sided bootstrap tail p=min(1,2*min(P(diff<=0),P(diff>=0))) (coarse Monte Carlo resolution 1e-4)",
        "limitations": [
            "Single training seed per algorithm/experiment; bootstrap quantifies task-sampling uncertainty only, not training-seed/random-initialization uncertainty.",
            "Val-Seen tasks are finite sample (2498) from 24 maps; map-cluster bootstrap preserves within-map task correlation but may still understate between-map generalization uncertainty.",
            "DRL policies are evaluated deterministically; no action-sampling uncertainty is included.",
            "Fixed-policy mixture boundary is a supplemental analytic reference, not a checkpoint selection scheme.",
        ],
        "best_swse_drl": best_drl, "top3_swse_drl": top3,
    }
    (DATA / "bootstrap_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    # save arrays maybe no; summary done
    return {"best_drl": best_drl, "top3": top3, "M": M, "unique_maps": unique_maps, "meta": meta}


def prepare_plot_sources(ds, group_rows, pareto_rows, trade_rows, boundary_rows, task_map):
    by = {(r["experiment"], r["strategy_key"]): r for r in group_rows}
    order = ALGOS + FIXED
    # Fig1 source
    fig1 = []
    for exp in EXPERIMENTS:
        for s in order:
            r = by[(exp, s)]
            for metric, key in [("avg_original_reward", "avg_reward"), ("sr_pct", "sr_pct"),
                                ("success_mean_step_latency_ms", "success_avg_single_step_latency_ms"),
                                ("success_cumulative_latency_ms", "success_avg_cumulative_latency_ms")]:
                fig1.append({"experiment": exp, "strategy_key": s, "algorithm": r["algorithm"],
                             "strategy_type": r["strategy_type"], "metric": metric,
                             "value": r.get(key), "checkpoint_episode": r.get("checkpoint_episode")})
    write_csv(SRC / "fig1_source.csv", fig1)
    # Fig2 source with flags
    fig2 = []
    for exp in EXPERIMENTS:
        for metric, key in [("swse_x100", "swse_x100"), ("lcsr_120_pct", "lcsr_120_pct")]:
            vals_drl = {s: float(by[(exp, s)][key]) for s in ALGOS}
            vals_fix = {s: float(by[(exp, s)][key]) for s in FIXED}
            best_d = max(vals_drl, key=lambda s: vals_drl[s])
            best_f = max(vals_fix, key=lambda s: vals_fix[s])
            vals_all = {**vals_drl, **vals_fix}
            best_all = max(vals_all, key=lambda s: vals_all[s])
            for s in order:
                r = by[(exp, s)]
                fig2.append({"experiment": exp, "strategy_key": s, "algorithm": r["algorithm"],
                             "strategy_type": r["strategy_type"], "metric": metric,
                             "value": r.get(key),
                             "is_best_drl": bool(s == best_d),
                             "is_best_fixed": bool(s == best_f),
                             "is_overall_highest": bool(s == best_all),
                             "marker": ("overall_highest" if s == best_all else
                                        ("best_drl" if s == best_d else ("best_fixed" if s == best_f else "")))})
    write_csv(SRC / "fig2_source.csv", fig2)
    # Fig3 source full curves 0..400ms
    fig3 = []
    for exp in EXPERIMENTS:
        for s in order:
            did = f"SHARED:{s}" if s in FIXED else f"{exp}:{s}"
            rows = ds[did]["rows"]
            taus, vals = lcsr_full_curve(rows, 400, 1)
            for tau, v in zip(taus, vals):
                fig3.append({"experiment": exp, "strategy_key": s, "algorithm": by[(exp, s)]["algorithm"],
                             "strategy_type": by[(exp, s)]["strategy_type"], "tau_ms": tau,
                             "lcsr": v, "lcsr_pct": None if v is None else v * 100.0})
    write_csv(SRC / "fig3_lcsr_curves.csv", fig3)
    # Fig4 source
    fig4 = []
    for p in pareto_rows:
        fig4.append(dict(p))
    write_csv(SRC / "fig4_pareto_source.csv", fig4)
    write_csv(SRC / "fig4_fixed_mixture_boundary_source.csv",
              [{"experiment": r["experiment"], "sr_pct": r["sr_pct"], "l_mix_ms": r["l_mix_ms"],
                "sr": r["sr"], "y_sr_times_L": r["y_sr_times_L"], "weights": r["weights"]}
               for r in boundary_rows])
    write_csv(SRC / "fig4_vs_fixed_mixture_source.csv", trade_rows)
    # Fig5 source
    fig5 = []
    for exp in EXPERIMENTS:
        for s in order:
            r = by[(exp, s)]
            fig5.append({"experiment": exp, "strategy_key": s, "algorithm": r["algorithm"],
                         "strategy_type": r["strategy_type"],
                         "reward_success_contrib": r["reward_success_contrib"],
                         "reward_failure_contrib": r["reward_failure_contrib"],
                         "avg_reward": r["avg_reward"], "swse": r["swse"],
                         "failure_reward_share": r["failure_reward_share"]})
    write_csv(SRC / "fig5_reward_decomposition_source.csv", fig5)
    # Fig6 source from dev300_all_candidates
    cand_p = DATA / "dev300_all_candidates.csv"
    if cand_p.exists():
        with open(cand_p, newline="", encoding="utf-8") as f:
            cr = list(csv.DictReader(f))
        fig6 = []
        for r in cr:
            fig6.append({
                "experiment": r["experiment"], "algorithm_key": r["algorithm_key"],
                "algorithm": r["algorithm"], "episode": int(r["episode"]),
                "dev300_avg_reward": float(r["dev300_avg_reward"]),
                "dev300_sr": float(r["dev300_sr"]),
                "result_source": r["result_source"],
                "is_selected_c1": str(r["is_selected_c1"]).lower() == "true",
                "selected_episode": int(float(r["selected_c1_episode"])) if r.get("selected_c1_episode") not in (None, "") else None,
            })
        write_csv(SRC / "fig6_dev300_screening_source.csv", fig6)
    # Fig7 M100 training curves from histories (episodes 1..6000 only)
    fig7 = []
    history_audit = []
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            if strat == "dqn":
                hp = Path(f"/data/citynav_mec/runs/p9_k/dqn_comparison/{exp}-DQN/standard/history_1_6000.jsonl")
            elif strat == "dueling_dqn":
                hp = Path(f"/data/citynav_mec/runs/p9_k/dqn_comparison/{exp}-DQN/dueling/history_1_6000.jsonl")
            elif strat == "ddqn":
                hp = Path(f"/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/{exp}-7000/dqn/history_1_7000.jsonl")
            else:
                hp = Path(f"/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/{exp}-7000/{strat}/history_1_7000.jsonl")
            if not hp.exists():
                raise FileNotFoundError(f"history missing {exp}/{strat}: {hp}")
            rows = []
            with open(hp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    ep = int(r.get("episode", -1))
                    if 1 <= ep <= 6000:
                        rows.append(r)
            by_ep = {}
            for r in rows:
                by_ep[int(r["episode"])] = r
            if sorted(by_ep) != list(range(1, 6001)):
                raise RuntimeError(f"history episodes 1..6000 incomplete for {exp}/{strat}: n={len(by_ep)}")
            eps = list(range(1, 6001))
            rew = np.array([float(by_ep[e].get("actual_episode_reward", by_ep[e].get("reward", np.nan))) for e in eps])
            succ = np.array([1.0 if bool(by_ep[e].get("success")) else 0.0 for e in eps])
            lat = np.array([(float(by_ep[e]["avg_single_step_latency_ms"]) if by_ep[e].get("avg_single_step_latency_ms") is not None else np.nan) for e in eps])
            # exact M100 sliding window [max(1,e-99), e]
            hsha = sha256_file(hp)
            N = len(eps)
            for j in range(N):
                ep = eps[j]
                a = max(1, ep - 99)
                i0 = a - 1
                i1 = j + 1
                rw = rew[i0:i1]
                sw = succ[i0:i1]
                sl = lat[i0:i1]
                mask_s = sw > 0.5
                ns = int(mask_s.sum())
                row = {
                    "experiment": exp, "algorithm_key": strat, "algorithm": ALGO_DISPLAY[strat],
                    "episode": ep, "window_start": a, "window_end": ep,
                    "reward_m100": float(np.nanmean(rw)) if np.any(np.isfinite(rw)) else None,
                    "sr_m100": float(np.mean(sw)), "sr_m100_pct": float(100.0 * np.mean(sw)),
                    "n_success_m100": ns,
                    "latency_m100_ms": (float(np.nanmean(sl[mask_s])) if ns > 0 and np.any(np.isfinite(sl[mask_s])) else None),
                    "history_path": str(hp), "history_sha256": hsha,
                }
                fig7.append(row)
            history_audit.append({"experiment": exp, "strategy_key": strat,
                                  "history_path": str(hp), "n_episodes_1_6000": 6000,
                                  "max_episode_used": 6000, "history_sha256": hsha,
                                  "forbidden_after_6000_used": False})
    write_csv(SRC / "fig7_training_m100_source.csv", fig7,
              ["experiment", "algorithm_key", "algorithm", "episode", "window_start", "window_end",
               "reward_m100", "sr_m100", "sr_m100_pct", "n_success_m100", "latency_m100_ms",
               "history_path", "history_sha256"])
    write_csv(DATA / "training_history_source_audit.csv", history_audit)
    # compute fig7 y bounds real data for plotting script metadata
    rw_vals = [r["reward_m100"] for r in fig7 if r["reward_m100"] is not None]
    lat_vals = [r["latency_m100_ms"] for r in fig7 if r["latency_m100_ms"] is not None]
    bounds = {
        "reward_m100_min": min(rw_vals), "reward_m100_max": max(rw_vals),
        "latency_m100_ms_min": min(lat_vals), "latency_m100_ms_max": max(lat_vals),
        "sr_m100_pct_min": min(r["sr_m100_pct"] for r in fig7),
        "sr_m100_pct_max": max(r["sr_m100_pct"] for r in fig7),
    }
    (DATA / "fig7_bounds.json").write_text(json.dumps(bounds, ensure_ascii=False, indent=2) + "\n")
    return bounds


def main():
    ds, tasks, task_ids = load_canonical_datasets()
    group_rows, dataset_metrics, dec_rows = build_group_metrics(ds, tasks)
    pareto_rows, boundary_rows, trade_rows, mixture_info = compute_pareto_and_mixture(group_rows)
    boot_info = map_cluster_bootstrap(ds, group_rows, tasks)
    bounds = prepare_plot_sources(ds, group_rows, pareto_rows, trade_rows, boundary_rows, None)
    # Summary for report
    by = {(r["experiment"], r["strategy_key"]): r for r in group_rows}
    summary = {"generated_at": now_bjt(), "n_tasks": 2498,
               "n_datasets": len(ds), "alignment_all_pass": True,
               "bootstrap": {"seed": BOOT_SEED, "reps": BOOT_REPS, "n_maps": boot_info["M"],
                             "best_drl": boot_info["best_drl"], "top3": boot_info["top3"]},
               "fig7_bounds": bounds}
    for exp in EXPERIMENTS:
        rows = [by[(exp, s)] for s in ALGOS + FIXED]
        summary[f"{exp}_swse_ranking_all"] = [{"rank": i + 1, "strategy_key": r["strategy_key"],
                                                "algorithm": r["algorithm"], "swse": r["swse"],
                                                "swse_x100": r["swse_x100"], "sr": r["sr"],
                                                "l_succ_ms": r["success_avg_single_step_latency_ms"]}
                                               for i, r in enumerate(sorted(rows, key=lambda x: x["swse"], reverse=True))]
        drl_rows = sorted([by[(exp, s)] for s in ALGOS], key=lambda x: x["swse"], reverse=True)
        fix_rows = sorted([by[(exp, s)] for s in FIXED], key=lambda x: x["swse"], reverse=True)
        summary[f"{exp}_best_swse_drl"] = drl_rows[0]["strategy_key"]
        summary[f"{exp}_best_swse_fixed"] = fix_rows[0]["strategy_key"]
        summary[f"{exp}_swse_ranking_drl"] = [r["strategy_key"] for r in drl_rows]
        summary[f"{exp}_sr_ranking_drl"] = [r["strategy_key"] for r in sorted([by[(exp, s)] for s in ALGOS], key=lambda x: x["sr"], reverse=True)]
        summary[f"{exp}_latency_ranking_drl"] = [r["strategy_key"] for r in sorted([by[(exp, s)] for s in ALGOS], key=lambda x: x["success_avg_single_step_latency_ms"])]
    (DATA / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": True, "group_rows": len(group_rows), "pareto_rows": len(pareto_rows),
                      "trade_rows": len(trade_rows), "best_drl": boot_info["best_drl"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
