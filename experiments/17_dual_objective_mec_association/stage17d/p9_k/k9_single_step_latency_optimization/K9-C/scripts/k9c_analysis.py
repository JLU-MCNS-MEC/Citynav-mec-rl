#!/usr/bin/env python3
"""K9-C complete analysis: 15,000-episode reward/Replay audit, per-algo/period
statistics, M100 source data (K9-C + offline K9-A comparison), K9-A direct
comparison, convergence/stability/discrimination, fast-failure/decomposition,
historical comparison (K7-D/K8-A/K8-B/K8-C1/K8-C2/K9-A/K9-B vs K9-C), audit report."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K9C = HERE.parent; K9_ROOT = K9C.parent; REPO = K9C.parents[5]
for p in [HERE, REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k9c_common import K9CReplay, D_REF_MS, K9C_BETA
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
K9RUN = Path("/data/citynav_mec/runs/p9_k/k9")
LOGD = Path("/data/citynav_mec/logs/p9_k9c")
REP = K9C / "reports"; DATA = K9C / "data"; PLOTS = K9C / "plots"
REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
ALGOS = ["dqn", "ddpg", "sac"]; ALG_UP = {a: a.upper() for a in ALGOS}; CONFIG_NAME = "K9-C"
DREF = D_REF_MS; BETA_REF_A = 0.7
FAILURE_TYPES = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_budget_exhausted", "no_feasible_mec", "invalid_mec_action"]
REQ_FIELDS = ["episode", "task_id", "algorithm", "config_name", "success", "failure", "termination_reason", "T_i",
 "effective_mec_service_count", "service_count", "service_attempt_count", "nav_steps", "steps", "D_i_ms", "d_sum_ms",
 "L_i_ms", "mean_step_latency_ms", "c_i", "reward", "reward_actual", "training_reward", "reward_identity_expected",
 "reward_identity_diff", "reward_identity_abs_err", "step_sum_identity_diff", "step_latency_feedback_sum",
 "success_terminal_reward", "failure_terminal_compensation", "terminal_compensation", "terminal_events",
 "k9c_reference_reward", "k9a_reference_reward", "r_ref_c", "r_ref_a", "success_conditional_latency_reward",
 "fixed_success_reward", "negative_success_training_reward", "sr_m100", "m100_window_len", "sr_base", "historical_sr",
 "buffer_reward_matches_log", "buffered_reward_sum", "n_learning_transitions", "n_buffer_terminal",
 "no_feasible_initial", "no_feasible_after_action", "no_feasible_mec_count", "energy_j", "lr", "epsilon", "sac_alpha",
 "episode_time_sec", "expert_selection", "model_selection", "beta", "d_ref_ms", "reward_mechanism"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def F(v, d=6):
    if v is None: return ""
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(float(v)): return "nan"
        return round(float(v), d)
    return v
def J(v):
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, np.ndarray): return v.tolist()
    return v
def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({k: F(r.get(k)) for k in fields})
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""): h.update(c)
    return h.hexdigest()

def parse_rows(path, source, strict=False):
    if not path.exists():
        if strict: raise RuntimeError(f"missing history {path}")
        return []
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.strip(): continue
        try: rows.append(json.loads(ln))
        except Exception: pass
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    if strict:
        eps = [int(r["episode"]) for r in rows]
        if eps != list(range(1, 5001)): raise RuntimeError(f"history incomplete {path} n={len(rows)}")
    for r in rows:
        r["_episode"] = int(r.get("episode", 0)); r["_success"] = bool(r.get("success"))
        r["_D"] = float(r.get("d_sum_ms", r.get("D_i_ms", 0.0)))
        r["_T"] = int(r.get("T_i", r.get("service_count", r.get("effective_mec_service_count", 0))))
        r["_c"] = (r["_D"] / (r["_T"] * DREF)) if r["_T"] > 0 else 0.0
        r["_L"] = (r["_D"] / r["_T"]) if r["_T"] > 0 else None
        r["_steps"] = int(r.get("steps", r.get("nav_steps", 0)))
        r["_ref_c"] = ((1.0 - r["_c"]) if r["_success"] else 0.0)
        r["_ref_a"] = ((1.0 - BETA_REF_A * r["_c"]) if r["_success"] else 0.0)
        tr = r.get("training_reward", r.get("reward", r.get("reward_actual", 0.0)))
        r["_actual"] = float(tr) if tr is not None else 0.0
        r["_failure"] = r.get("failure") or r.get("termination_reason") or ("success" if r["_success"] else "unknown")
        r["_source"] = source
    return rows

def metrics(rows):
    if not rows: return {"n": 0}
    n = len(rows); succ = [r for r in rows if r["_success"]]; fail = [r for r in rows if not r["_success"]]
    ns, nf = len(succ), len(fail); sr = ns / n
    out = {"n": n, "n_success": ns, "n_failure": nf, "sr": sr, "SR": sr}
    out["actual_reward_mean"] = float(np.mean([r["_actual"] for r in rows]))
    out["r_ref_c_mean"] = float(np.mean([r["_ref_c"] for r in rows]))
    out["r_ref_a_mean"] = float(np.mean([r["_ref_a"] for r in rows]))
    out["d_all_avg_ms"] = float(np.mean([r["_D"] for r in rows]))
    out["steps_all_mean"] = float(np.mean([r["_steps"] for r in rows]))
    out["T_all_mean"] = float(np.mean([r["_T"] for r in rows]))
    for k in ["success_single_step_avg_ms", "success_single_step_pooled_ms", "success_D_avg_ms",
              "success_conditional_latency_reward", "success_steps_mean", "success_T_mean", "success_c_mean",
              "failure_D_avg_ms", "failure_steps_mean", "failure_T_mean", "failure_steps_median",
              "failure_steps_q10", "failure_steps_q25", "failure_steps_q75", "failure_steps_q90"]:
        out[k] = None
    if succ:
        Ls = np.asarray([r["_L"] for r in succ if r["_L"] is not None], float)
        Ds = np.asarray([r["_D"] for r in succ], float)
        Ts = np.asarray([max(r["_T"], 1) for r in succ], float)
        cs = np.asarray([r["_c"] for r in succ], float)
        out.update({
            "success_single_step_avg_ms": float(Ls.mean()) if len(Ls) == ns else None,
            "success_single_step_pooled_ms": float(Ds.sum() / Ts.sum()) if Ts.sum() > 0 else None,
            "success_D_avg_ms": float(Ds.mean()),
            "success_conditional_latency_reward": float(1.0 - cs.mean()),
            "success_steps_mean": float(np.mean([r["_steps"] for r in succ])),
            "success_T_mean": float(np.mean([r["_T"] for r in succ])),
            "success_c_mean": float(cs.mean()),
        })
    if fail:
        Sf = np.asarray([r["_steps"] for r in fail], float)
        out.update({
            "failure_D_avg_ms": float(np.mean([r["_D"] for r in fail])),
            "failure_steps_mean": float(Sf.mean()), "failure_T_mean": float(np.mean([r["_T"] for r in fail])),
            "failure_steps_median": float(np.median(Sf)),
            "failure_steps_q10": float(np.percentile(Sf, 10)), "failure_steps_q25": float(np.percentile(Sf, 25)),
            "failure_steps_q75": float(np.percentile(Sf, 75)), "failure_steps_q90": float(np.percentile(Sf, 90)),
        })
    fc = Counter(r["_failure"] for r in fail)
    out["_failure_counts"] = dict(fc)
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_share_of_failures"] = (fc.get(ft, 0) / nf if nf else None)
        out[f"failure_{ft}_share_of_tasks"] = (fc.get(ft, 0) / n if n else None)
    out["failure_reward_max_abs"] = float(max([abs(r["_actual"]) for r in fail], default=0.0))
    out["failure_reward_nonzero_count"] = int(sum(1 for r in fail if abs(r["_actual"]) > 1e-12))
    out["negative_success_training_reward_count"] = int(sum(1 for r in succ if r["_actual"] < 0))
    out["no_feasible_initial_count"] = int(sum(1 for r in rows if r.get("no_feasible_initial")))
    out["no_feasible_after_action_count"] = int(sum(1 for r in rows if r.get("no_feasible_after_action")))
    out["no_feasible_mec_total"] = int(sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in rows))
    out["energy_j_mean"] = float(np.mean([float(r.get("energy_j", 0.0) or 0.0) for r in rows]))
    out["episode_time_sec_mean"] = float(np.mean([float(r.get("episode_time_sec", 0.0) or 0.0) for r in rows]))
    out["lr_mean"] = (float(np.mean([float(r["lr"]) for r in rows if r.get("lr") is not None])) if any(r.get("lr") is not None for r in rows) else None)
    out["max_identity_abs_err"] = float(max(abs(float(r.get("reward_identity_abs_err", 0.0) or 0.0)) for r in rows))
    out["max_step_sum_identity_diff"] = float(max(abs(float(r.get("step_sum_identity_diff", 0.0) or 0.0)) for r in rows))
    out["buffer_all_consistent"] = bool(all(bool(r.get("buffer_reward_matches_log", True)) for r in rows))
    out["terminal_events_all_one"] = bool(all(int(r.get("terminal_events", 0)) == 1 for r in rows))
    out["success_T_positive_all"] = bool(all(r["_T"] > 0 for r in succ))
    return out

def m100_series(rows, config_name, algo):
    out = []
    n = len(rows)
    for end in range(100, n + 1):
        sub = rows[end - 100:end]
        m = metrics(sub)
        out.append({
            "config_name": config_name, "algorithm": ALG_UP[algo],
            "window_start": end - 99, "window_end": end, "n_episodes": 100,
            "n_success": m["n_success"], "n_failure": m["n_failure"], "sr": m["sr"],
            "actual_reward_mean": m["actual_reward_mean"],
            "r_ref_c_mean": m["r_ref_c_mean"], "r_ref_a_mean": m["r_ref_a_mean"],
            "success_conditional_latency_reward": m["success_conditional_latency_reward"],
            "success_single_step_avg_ms": m["success_single_step_avg_ms"],
            "success_single_step_pooled_ms": m["success_single_step_pooled_ms"],
            "success_D_avg_ms": m["success_D_avg_ms"], "d_all_avg_ms": m["d_all_avg_ms"],
            "success_steps_mean": m["success_steps_mean"], "failure_steps_mean": m["failure_steps_mean"],
            "failure_D_avg_ms": m["failure_D_avg_ms"],
            "success_T_mean": m["success_T_mean"], "failure_T_mean": m["failure_T_mean"],
            "success_c_mean": m["success_c_mean"],
            "negative_success_reward_count": m["negative_success_training_reward_count"],
        })
    return out

def shapley(f, early, late, names):
    contrib = {k: 0.0 for k in names}
    for perm in itertools.permutations(names):
        cur = dict(early)
        for k in perm:
            nxt = dict(cur); nxt[k] = late[k]; contrib[k] += f(nxt) - f(cur); cur = nxt
    fact = math.factorial(len(names))
    return {k: v / fact for k, v in contrib.items()}

def decompose_pair(es, ls):
    vals = [es.get("sr"), es.get("success_D_avg_ms"), es.get("failure_D_avg_ms"),
            ls.get("sr"), ls.get("success_D_avg_ms"), ls.get("failure_D_avg_ms")]
    if any(v is None for v in vals): return None
    e = {"SR": es["sr"], "Ds": es["success_D_avg_ms"], "Df": es["failure_D_avg_ms"]}
    l = {"SR": ls["sr"], "Ds": ls["success_D_avg_ms"], "Df": ls["failure_D_avg_ms"]}
    def f3(v): return v["SR"] * v["Ds"] + (1.0 - v["SR"]) * v["Df"]
    c3 = shapley(f3, e, l, ["SR", "Ds", "Df"]); delta = f3(l) - f3(e)
    Ns0, Ls0 = es["success_T_mean"], es["success_single_step_pooled_ms"]
    Ns1, Ls1 = ls["success_T_mean"], ls["success_single_step_pooled_ms"]
    Nf0, Nf1 = es["failure_T_mean"], ls["failure_T_mean"]
    Lf0 = (es["failure_D_avg_ms"] / Nf0) if (Nf0 and Nf0 > 0) else None
    Lf1 = (ls["failure_D_avg_ms"] / Nf1) if (Nf1 and Nf1 > 0) else None
    if any(v is None for v in (Ns0, Ls0, Ns1, Ls1, Nf0, Lf0, Nf1, Lf1)): return None
    def prod2(n0, l0, n1, l1):
        cn = 0.5 * (l1 + l0) * (n1 - n0); cl = 0.5 * (n1 + n0) * (l1 - l0); tot = n1 * l1 - n0 * l0
        return cn, cl, tot, cn + cl - tot
    cNs, cLs, dDs, diff_s = prod2(Ns0, Ls0, Ns1, Ls1); cNf, cLf, dDf, diff_f = prod2(Nf0, Lf0, Nf1, Lf1)
    e5 = {"SR": e["SR"], "Ns": Ns0, "Ls": Ls0, "Nf": Nf0, "Lf": Lf0}
    l5 = {"SR": l["SR"], "Ns": Ns1, "Ls": Ls1, "Nf": Nf1, "Lf": Lf1}
    def f5(v): return v["SR"] * v["Ns"] * v["Ls"] + (1.0 - v["SR"]) * v["Nf"] * v["Lf"]
    c5 = shapley(f5, e5, l5, ["SR", "Ns", "Ls", "Nf", "Lf"]); delta5 = f5(l5) - f5(e5)
    return {
        "early_SR": e["SR"], "late_SR": l["SR"], "delta_SR": l["SR"] - e["SR"],
        "early_D_all_ms": f3(e), "late_D_all_ms": f3(l), "delta_D_all_ms": delta5,
        "early_D_success_ms": e["Ds"], "late_D_success_ms": l["Ds"], "delta_D_success_ms": l["Ds"] - e["Ds"],
        "early_D_failure_ms": e["Df"], "late_D_failure_ms": l["Df"], "delta_D_failure_ms": l["Df"] - e["Df"],
        "contrib_3f_SR_ms": c3["SR"], "contrib_3f_success_latency_ms": c3["Ds"],
        "contrib_3f_failure_latency_ms": c3["Df"], "sum_contrib_3f_ms": sum(c3.values()),
        "identity_diff_3f_ms": sum(c3.values()) - delta,
        "early_success_T": Ns0, "late_success_T": Ns1, "delta_success_T": Ns1 - Ns0,
        "early_success_pooled_L_ms": Ls0, "late_success_pooled_L_ms": Ls1, "delta_success_pooled_L_ms": Ls1 - Ls0,
        "early_success_taskmean_L_ms": es["success_single_step_avg_ms"],
        "late_success_taskmean_L_ms": ls["success_single_step_avg_ms"],
        "delta_success_taskmean_L_ms": (ls["success_single_step_avg_ms"] - es["success_single_step_avg_ms"])
            if (es.get("success_single_step_avg_ms") is not None and ls.get("success_single_step_avg_ms") is not None) else None,
        "early_success_steps_mean": es.get("success_steps_mean"), "late_success_steps_mean": ls.get("success_steps_mean"),
        "delta_success_steps_mean": (ls["success_steps_mean"] - es["success_steps_mean"])
            if (es.get("success_steps_mean") is not None and ls.get("success_steps_mean") is not None) else None,
        "contrib_within_success_N_ms": cNs, "contrib_within_success_L_ms": cLs,
        "sum_within_success_ms": cNs + cLs, "within_success_identity_diff_ms": cNs + cLs - dDs,
        "early_failure_T": Nf0, "late_failure_T": Nf1, "delta_failure_T": Nf1 - Nf0,
        "early_failure_L_ms": Lf0, "late_failure_L_ms": Lf1, "delta_failure_L_ms": Lf1 - Lf0,
        "early_failure_steps_mean": es.get("failure_steps_mean"), "late_failure_steps_mean": ls.get("failure_steps_mean"),
        "delta_failure_steps_mean": (ls["failure_steps_mean"] - es["failure_steps_mean"])
            if (es.get("failure_steps_mean") is not None and ls.get("failure_steps_mean") is not None) else None,
        "contrib_within_failure_N_ms": cNf, "contrib_within_failure_L_ms": cLf,
        "sum_within_failure_ms": cNf + cLf, "within_failure_identity_diff_ms": cNf + cLf - dDf,
        "contrib5_SR_composition_ms": c5["SR"], "contrib5_success_T_ms": c5["Ns"],
        "contrib5_success_per_step_latency_ms": c5["Ls"], "contrib5_failure_T_ms": c5["Nf"],
        "contrib5_failure_per_step_latency_ms": c5["Lf"], "sum_contrib5_ms": sum(c5.values()),
        "identity_diff_5f_ms": sum(c5.values()) - delta5,
        "early_share_out_of_bounds": es.get("failure_out_of_bounds_share_of_failures"),
        "late_share_out_of_bounds": ls.get("failure_out_of_bounds_share_of_failures"),
        "early_share_premature_stop": es.get("failure_premature_stop_share_of_failures"),
        "late_share_premature_stop": ls.get("failure_premature_stop_share_of_failures"),
        "early_share_step_cap": es.get("failure_step_cap_share_of_failures"),
        "late_share_step_cap": ls.get("failure_step_cap_share_of_failures"),
    }

def reward_decomp(es, ls):
    if es.get("success_c_mean") is None or ls.get("success_c_mean") is None: return None
    e = {"SR": es["sr"], "C": es["success_c_mean"]}; l = {"SR": ls["sr"], "C": ls["success_c_mean"]}
    def f(v): return v["SR"] * (1.0 - v["C"])
    c = shapley(f, e, l, ["SR", "C"]); delta = f(l) - f(e)
    return {"early_ref_c": f(e), "late_ref_c": f(l), "delta_ref_c": delta,
            "contrib_SR": c["SR"], "contrib_single_step_c": c["C"],
            "sum_contrib": c["SR"] + c["C"], "identity_diff": c["SR"] + c["C"] - delta,
            "early_SR": e["SR"], "late_SR": l["SR"], "early_c_avg_success": e["C"], "late_c_avg_success": l["C"]}

def convergence_stats(series, key):
    vals = np.asarray([float(r[key]) for r in series if r.get(key) is not None], float)
    if len(vals) == 0: return {"n": 0}
    out = {"n": int(len(vals)), "mean": float(vals.mean()), "std": float(vals.std(ddof=0)),
           "cv": float(vals.std(ddof=0) / abs(vals.mean())) if vals.mean() != 0 else None,
           "min": float(vals.min()), "max": float(vals.max())}
    if len(vals) >= 2:
        x = np.asarray([float(r["window_end"]) for r in series if r.get(key) is not None], float)
        out["linear_slope_per_ep"] = float(np.polyfit(x, vals, 1)[0])
    else: out["linear_slope_per_ep"] = None
    return out

def discrimination(last_series_by_algo, key):
    by = {}
    for a in ALGOS:
        ser = last_series_by_algo[a]
        vals = np.asarray([float(r[key]) for r in ser if r.get(key) is not None], float)
        by[ALG_UP[a]] = {"mean": float(vals.mean()) if len(vals) else None,
                         "std": float(vals.std(ddof=0)) if len(vals) else None,
                         "min": float(vals.min()) if len(vals) else None,
                         "max": float(vals.max()) if len(vals) else None, "n": int(len(vals))}
    means = [v["mean"] for v in by.values() if v["mean"] is not None]
    stds = [v["std"] for v in by.values() if v["std"] is not None and v["mean"] is not None]
    rng = float(max(means) - min(means)) if len(means) >= 2 else None
    mw = float(np.mean(stds)) if stds else None
    pooled = float(np.sqrt(np.mean(np.asarray(stds) ** 2))) if stds else None
    sep = (rng / mw) if (rng is not None and mw and mw > 0) else None
    sep_pooled = (rng / pooled) if (rng is not None and pooled and pooled > 0) else None
    pairs = []
    names = list(by.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = by[names[i]]; b = by[names[j]]
            if a["mean"] is not None and b["mean"] is not None and a["std"] is not None and b["std"] is not None:
                sd = math.sqrt(0.5 * (a["std"] ** 2 + b["std"] ** 2))
                pairs.append(abs(a["mean"] - b["mean"]) / (sd if sd > 0 else 1e-12))
    return {"by_algo": by, "range_of_algo_means": rng, "mean_within_algo_std": mw,
            "pooled_within_std": pooled, "separation_range_over_within": sep,
            "separation_range_over_pooled": sep_pooled,
            "pairwise_mean_abs_sep": float(np.mean(pairs)) if pairs else None,
            "pairwise_max_abs_sep": float(max(pairs)) if pairs else None,
            "pairwise_min_abs_sep": float(min(pairs)) if pairs else None}

def failure_buckets(rows):
    edges = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 150), (151, 200)]
    fail = [r for r in rows if not r["_success"]]
    out = {}
    for lo, hi in edges: out[f"failure_steps_{lo}_{hi}_count"] = int(sum(1 for r in fail if lo <= r["_steps"] <= hi))
    out["failure_n"] = len(fail)
    out["failure_steps_median"] = float(np.median([r["_steps"] for r in fail])) if fail else None
    out["failure_steps_q10"] = float(np.percentile([r["_steps"] for r in fail], 10)) if fail else None
    out["failure_steps_q90"] = float(np.percentile([r["_steps"] for r in fail], 90)) if fail else None
    return out

def audit_k9c_run(algo, rows):
    ra = {"config_name": CONFIG_NAME, "algorithm": algo, "algo_up": ALG_UP[algo], "n": len(rows),
          "done": (RUNROOT / f"D_{algo}/DONE").exists()}
    missing = Counter(); bad = Counter(); max_id = 0.0; max_step = 0.0; max_refc = 0.0; max_refa = 0.0
    max_comp = 0.0; fail_max = 0.0; fail_nonzero = 0; neg_succ = 0; max_term = 0.0; max_T = 0; max_c = 0; max_L = 0
    max_lat = 0; max_cond = 0; max_fixed = 0; max_beta = 0; max_dref = 0
    eps = [r["_episode"] for r in rows]
    ra["episode_contiguous_1_5000"] = (eps == list(range(1, 5001)))
    for r in rows:
        for k in REQ_FIELDS:
            if k not in r: missing[k] += 1
        if r.get("config_name") != CONFIG_NAME or r.get("algorithm") != algo: bad["config_algo"] += 1
        s = r["_success"]; T = r["_T"]; D = r["_D"]; c = r["_c"]; L = r["_L"]; rw = r["_actual"]
        si = int(r.get("effective_mec_service_count", -2)); sc = int(r.get("service_count", -3))
        if T != si or T != sc or (s and T <= 0): max_T += 1
        c_log = float(r.get("c_i", -1)); exp_c = (D / (T * DREF)) if T > 0 else 0.0
        if abs(c_log - exp_c) > 1e-9: max_c += 1
        L_log = r.get("L_i_ms")
        if T > 0:
            if L_log is None or abs(float(L_log) - D / T) > 1e-7: max_L += 1
        else:
            if L_log is not None: max_L += 1
        exp = (1.0 - exp_c) if s else 0.0
        max_id = max(max_id, abs(rw - exp))
        if abs(float(r.get("reward_identity_abs_err", 0.0) or 0.0)) > 1e-5: bad["identity_field"] += 1
        # step sum identity
        rl = float(r.get("step_latency_feedback_sum", 0.0)); st = float(r.get("success_terminal_reward", 0.0))
        fc = float(r.get("failure_terminal_compensation", 0.0)); tc = float(r.get("terminal_compensation", 0.0))
        max_step = max(max_step, abs(rl + st + fc - rw))
        if abs(float(r.get("step_sum_identity_diff", 0.0) or 0.0)) > 1e-7: bad["step_field"] += 1
        if abs(rl - (-exp_c)) > 1e-8: max_lat += 1
        if abs(st - (1.0 if s else 0.0)) > 1e-8: bad["success_term"] += 1
        if abs(fc - (0.0 if s else exp_c)) > 1e-8: bad["failure_comp"] += 1
        if abs(tc - (st + fc)) > 1e-8: max_comp += 1
        if abs(st + fc - (1.0 if s else exp_c)) > 1e-8: max_term += 1
        if int(r.get("terminal_events", 0)) != 1: bad["terminal_events"] += 1
        refc = float(r.get("k9c_reference_reward", -99)); refa = float(r.get("k9a_reference_reward", -99))
        max_refc = max(max_refc, abs(refc - exp))
        max_refa = max(max_refa, abs(refa - ((1.0 - BETA_REF_A * exp_c) if s else 0.0)))
        if abs(float(r.get("r_ref_c", -99)) - refc) > 1e-12 or abs(float(r.get("r_ref_a", -99)) - refa) > 1e-12:
            bad["ref_alias"] += 1
        if abs(float(r.get("fixed_success_reward", 1.0))) > 1e-12: max_fixed += 1
        if abs(float(r.get("beta", -1)) - 1.0) > 1e-12: max_beta += 1
        if abs(float(r.get("d_ref_ms", -1)) - DREF) > 1e-9: max_dref += 1
        cond = r.get("success_conditional_latency_reward")
        if s:
            if cond is None or abs(float(cond) - (1.0 - exp_c)) > 1e-9: max_cond += 1
        else:
            if cond is not None: max_cond += 1
        if not s:
            fail_max = max(fail_max, abs(rw))
            if abs(rw) > 1e-10: fail_nonzero += 1
        else:
            if rw < 0: neg_succ += 1
        if not bool(r.get("buffer_reward_matches_log", False)): bad["buffer"] += 1
        if r.get("reward_mechanism") != "K9-C-direct-success-gated-single-step-latency": bad["mechanism"] += 1
    ra["required_fields_missing"] = dict(missing)
    ra["fields_complete"] = not bool(missing)
    ra.update({"max_abs_reward_identity_err_recomputed": float(max_id),
               "max_abs_step_sum_identity_err": float(max_step),
               "max_abs_ref_c_err": float(max_refc), "max_abs_ref_a_err": float(max_refa),
               "bad_terminal_comp_rows": int(max_term), "bad_success_terminal_rows": int(bad["success_term"]),
               "bad_failure_comp_rows": int(bad["failure_comp"]),
               "bad_T_rows": int(max_T), "bad_c_rows": int(max_c), "bad_L_rows": int(max_L),
               "bad_latency_feedback_rows": int(max_lat), "bad_conditional_reward_rows": int(max_cond),
               "bad_fixed_success_reward_rows": int(max_fixed), "bad_beta_rows": int(max_beta),
               "bad_dref_rows": int(max_dref), "bad_ref_alias_rows": int(bad["ref_alias"]),
               "bad_buffer_rows": int(bad["buffer"]), "bad_mechanism_rows": int(bad["mechanism"]),
               "bad_terminal_events_rows": int(bad["terminal_events"]),
               "bad_config_algo_rows": int(bad["config_algo"]),
               "failure_reward_max_abs": float(fail_max), "failure_reward_nonzero_count": int(fail_nonzero),
               "negative_success_training_reward_count": int(neg_succ),
               "sr_all": metrics(rows)["sr"], "actual_reward_mean_all": metrics(rows)["actual_reward_mean"],
               "r_ref_c_mean_all": metrics(rows)["r_ref_c_mean"]})
    # stage files & summary
    for fn in ["last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json"] + \
              [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)]:
        ra[f"file_{fn}_exists"] = (RUNROOT / f"D_{algo}" / fn).exists()
    try:
        ra["final_buffer_audit"] = json.loads((RUNROOT / f"D_{algo}/final_buffer_audit.json").read_text())
    except Exception as e:
        ra["final_buffer_audit"] = {"pass": False, "error": str(e)}
    try:
        ra["training_summary"] = json.loads((RUNROOT / f"D_{algo}/training_summary.json").read_text())
    except Exception as e:
        ra["training_summary"] = {"error": str(e)}
    # checkpoint audit
    ck = {"exists": (RUNROOT / f"D_{algo}/last.pt").exists()}
    try:
        p = RUNROOT / f"D_{algo}/last.pt"
        ck["size_bytes"] = p.stat().st_size; ck["sha256"] = sha_file(p)
        import torch
        d = torch.load(p, map_location="cpu", weights_only=False)
        ck.update({"k9": bool(d.get("k9")), "k9c": bool(d.get("k9c")),
                   "k9_config": d.get("k9_config"), "config_name": d.get("config_name"),
                   "algorithm": d.get("algorithm"), "episode": d.get("episode"),
                   "beta": d.get("beta"), "d_ref_ms": d.get("d_ref_ms"),
                   "config_match": (d.get("k9_config") == CONFIG_NAME and d.get("config_name") == CONFIG_NAME),
                   "algorithm_match": d.get("algorithm") == algo,
                   "weights_match": abs(float(d.get("beta", -1)) - 1.0) < 1e-12 and abs(float(d.get("d_ref_ms", -1)) - DREF) < 1e-9})
        rp = d.get("replay", {})
        ck["buffer_rows"] = int(rp.get("size", 0))
        cap = int(d.get("config", {}).get("replay_cap", 50000))
        rr = K9CReplay(159, 10, max(cap, int(rp.get("size", 0)) + 1), 0, d_ref=DREF, beta=1.0)
        rr.load_state_dict(rp)
        ck["buffer_audit"] = rr.audit()
        ck["pass"] = bool(ck["exists"] and ck.get("k9") and ck.get("k9c") and ck.get("config_match")
                          and ck.get("algorithm_match") and ck.get("weights_match")
                          and ck.get("episode") == 5000 and ck["buffer_audit"].get("pass"))
    except Exception as e:
        ck["error"] = f"{type(e).__name__}: {e}"; ck["pass"] = False
    ra["ckpt_audit"] = ck
    ra["pass"] = bool(ra["done"] and ra["episode_contiguous_1_5000"] and ra["fields_complete"]
                      and max_id <= 1e-5 and max_step <= 1e-7 and max_refc <= 1e-8 and max_refa <= 1e-8
                      and ra["bad_terminal_comp_rows"] == 0 and ra["bad_success_terminal_rows"] == 0
                      and ra["bad_failure_comp_rows"] == 0 and ra["bad_T_rows"] == 0 and ra["bad_c_rows"] == 0
                      and ra["bad_L_rows"] == 0 and ra["bad_latency_feedback_rows"] == 0
                      and ra["bad_conditional_reward_rows"] == 0 and ra["bad_fixed_success_reward_rows"] == 0
                      and ra["bad_beta_rows"] == 0 and ra["bad_dref_rows"] == 0 and ra["bad_ref_alias_rows"] == 0
                      and ra["bad_buffer_rows"] == 0 and ra["bad_mechanism_rows"] == 0
                      and ra["bad_terminal_events_rows"] == 0 and ra["bad_config_algo_rows"] == 0
                      and fail_nonzero == 0 and ra["final_buffer_audit"].get("pass") and ck["pass"]
                      and all(ra[f"file_{fn}_exists"] for fn in ["last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json"] +
                              [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)])
                      and ra["training_summary"].get("config_name") == CONFIG_NAME
                      and ra["training_summary"].get("algorithm") == algo
                      and abs(float(ra["training_summary"].get("beta", -1)) - 1.0) < 1e-12)
    return ra

def historical_load(exp):
    if exp == "K9-C":
        return {a: parse_rows(RUNROOT / f"D_{a}/history.jsonl", exp) for a in ALGOS}
    if exp in ("K9-A", "K9-B"):
        return {a: parse_rows(K9RUN / exp / f"D_{a}/history.jsonl", exp) for a in ALGOS}
    roots = {"K7-D": Path("/data/citynav_mec/runs/p9_k/k7d"), "K8-A": Path("/data/citynav_mec/runs/p9_k/k8a"),
             "K8-B": Path("/data/citynav_mec/runs/p9_k/k8b"), "K8-C1": Path("/data/citynav_mec/runs/p9_k/k8c/K8-C1"),
             "K8-C2": Path("/data/citynav_mec/runs/p9_k/k8c/K8-C2")}
    root = roots[exp]
    out = {}
    for a in ALGOS:
        p = root / f"D_{a}/history.jsonl"
        out[a] = parse_rows(p, exp) if p.exists() else []
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--require-complete", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    histories = {}; all_complete = True
    for a in ALGOS:
        rows = parse_rows(RUNROOT / f"D_{a}/history.jsonl", "K9-C", strict=False)
        histories[a] = rows
        if not ((RUNROOT / f"D_{a}/DONE").exists() and len(rows) == 5000): all_complete = False
    if args.require_complete and not all_complete:
        print("NOT_COMPLETE", json.dumps({a: len(histories[a]) for a in ALGOS}), flush=True); return 2
    print(f"K9C_ANALYSIS start complete={all_complete}", flush=True)
    # audit
    run_audit = {}; audit_pass = True
    for a in ALGOS:
        ra = audit_k9c_run(a, histories[a]); run_audit[f"{CONFIG_NAME}-{a}"] = ra
        print(f"audit {CONFIG_NAME}-{a} n={ra['n']} pass={ra['pass']} max_id={ra.get('max_abs_reward_identity_err_recomputed', None)}", flush=True)
        if not ra["pass"]: audit_pass = False
    # K9-A raw logs for direct comparison (offline R_ref_C recompute)
    k9a_hist = {a: parse_rows(K9RUN / "K9-A" / f"D_{a}/history.jsonl", "K9-A", strict=False) for a in ALGOS}
    k9b_hist = {a: parse_rows(K9RUN / "K9-B" / f"D_{a}/history.jsonl", "K9-B", strict=False) for a in ALGOS}
    # periods + per500
    periods = [("all5000", 1, 5000), ("first500", 1, 500), ("last500", 4501, 5000),
               ("first1000", 1, 1000), ("last1000", 4001, 5000), ("last100", 4901, 5000)]
    def sub(rows, lo, hi): return [r for r in rows if lo <= r["_episode"] <= hi]
    per_run = {}; per500_rows = []
    for a in ALGOS:
        rows = histories[a]; pr = {"periods": {}}
        for pname, lo, hi in periods:
            pr["periods"][pname] = metrics(sub(rows, lo, hi))
        for k in range(1, 11):
            lo = (k - 1) * 500 + 1; hi = k * 500
            m = metrics(sub(rows, lo, hi))
            per500_rows.append({"config_name": CONFIG_NAME, "algorithm": ALG_UP[a], "window_index": k,
                                "ep_start": lo, "ep_end": hi, "period": f"ep{lo}_{hi}", **{kk: vv for kk, vv in m.items() if not kk.startswith("_")}})
        per_run[f"{CONFIG_NAME}-{a}"] = pr
    # M100 series K9-C and K9-A
    m100_c = []; m100_a = []
    series_c = {}; series_a = {}
    for a in ALGOS:
        sc = m100_series(histories[a], "K9-C", a); series_c[a] = sc; m100_c.extend(sc)
        sa = m100_series(k9a_hist[a], "K9-A", a); series_a[a] = sa; m100_a.extend(sa)
    # stage stats from server JSON + verify
    stage_rows = []; stage_audit = {}
    for a in ALGOS:
        for ep in (1000, 2000, 3000, 4000, 5000):
            p = RUNROOT / f"D_{a}/stage_stats_ep{ep}.json"
            if p.exists():
                d = json.loads(p.read_text())
                l500 = d.get("last500") or {}; l1000 = d.get("last1000") or {}
                stage_rows.append({"episode": ep, "config_name": CONFIG_NAME, "algorithm": ALG_UP[a],
                                   "last500_sr": l500.get("sr"), "last500_actual_reward": l500.get("actual_reward_mean"),
                                   "last500_r_ref_c": l500.get("k9c_reference_reward_mean"),
                                   "last500_success_conditional_latency_reward": l500.get("success_conditional_latency_reward"),
                                   "last500_success_single_step_avg_ms": l500.get("success_single_step_avg_ms"),
                                   "last500_success_D_avg_ms": l500.get("success_D_avg_ms"),
                                   "last1000_sr": l1000.get("sr"), "last1000_actual_reward": l1000.get("actual_reward_mean"),
                                   "last1000_success_single_step_avg_ms": l1000.get("success_single_step_avg_ms")})
                # verify saved last500 vs recomputed current rows subset
                recomputed = metrics(sub(histories[a], ep - 499, ep)).get("sr")
                stage_audit[f"K9-C-{a}-{ep}"] = {"exists": True, "saved_sr": l500.get("sr"), "recomputed_last500_sr": recomputed,
                                                  "match": (recomputed is not None and abs(float(l500.get("sr")) - recomputed) < 1e-12)}
            else:
                stage_audit[f"K9-C-{a}-{ep}"] = {"exists": False}
    # convergence, stability, discrimination
    conv_summary = {}; stability = {}; discrimination_c = {}; discrimination_a = {}
    for a in ALGOS:
        rows = histories[a]; pr = per_run[f"{CONFIG_NAME}-{a}"]["periods"]
        f500, l500, f1000, l1000 = pr["first500"], pr["last500"], pr["first1000"], pr["last1000"]
        last1000_series = [r for r in series_c[a] if r["window_end"] > 4000]
        stats = {k: convergence_stats(last1000_series, k) for k in
                 ["actual_reward_mean", "r_ref_c_mean", "r_ref_a_mean", "success_conditional_latency_reward",
                  "sr", "success_single_step_avg_ms", "success_single_step_pooled_ms", "success_D_avg_ms",
                  "success_steps_mean", "failure_steps_mean", "failure_D_avg_ms"]}
        sr_deltas = {"first500_actual_reward": f500["actual_reward_mean"], "last500_actual_reward": l500["actual_reward_mean"],
                     "delta500_actual_reward": l500["actual_reward_mean"] - f500["actual_reward_mean"],
                     "first500_r_ref_c": f500["r_ref_c_mean"], "last500_r_ref_c": l500["r_ref_c_mean"],
                     "delta500_r_ref_c": l500["r_ref_c_mean"] - f500["r_ref_c_mean"],
                     "first1000_actual_reward": f1000["actual_reward_mean"], "last1000_actual_reward": l1000["actual_reward_mean"],
                     "delta1000_actual_reward": l1000["actual_reward_mean"] - f1000["actual_reward_mean"],
                     "first1000_r_ref_c": f1000["r_ref_c_mean"], "last1000_r_ref_c": l1000["r_ref_c_mean"],
                     "delta1000_r_ref_c": l1000["r_ref_c_mean"] - f1000["r_ref_c_mean"],
                     "first500_sr": f500["sr"], "last500_sr": l500["sr"], "delta500_sr_pp": (l500["sr"] - f500["sr"]) * 100,
                     "first1000_sr": f1000["sr"], "last1000_sr": l1000["sr"], "delta1000_sr_pp": (l1000["sr"] - f1000["sr"]) * 100,
                     "first500_conditional": f500["success_conditional_latency_reward"], "last500_conditional": l500["success_conditional_latency_reward"],
                     "delta500_conditional": (l500["success_conditional_latency_reward"] - f500["success_conditional_latency_reward"]) if (f500.get("success_conditional_latency_reward") is not None and l500.get("success_conditional_latency_reward") is not None) else None,
                     "first500_single_step_ms": f500["success_single_step_avg_ms"], "last500_single_step_ms": l500["success_single_step_avg_ms"],
                     "delta500_single_step_ms": (l500["success_single_step_avg_ms"] - f500["success_single_step_avg_ms"]) if (f500.get("success_single_step_avg_ms") is not None and l500.get("success_single_step_avg_ms") is not None) else None,
                     "first1000_single_step_ms": f1000["success_single_step_avg_ms"], "last1000_single_step_ms": l1000["success_single_step_avg_ms"],
                     "delta1000_single_step_ms": (l1000["success_single_step_avg_ms"] - f1000["success_single_step_avg_ms"]) if (f1000.get("success_single_step_avg_ms") is not None and l1000.get("success_single_step_avg_ms") is not None) else None,
                     "first500_success_D_ms": f500["success_D_avg_ms"], "last500_success_D_ms": l500["success_D_avg_ms"],
                     "delta500_success_D_ms": (l500["success_D_avg_ms"] - f500["success_D_avg_ms"]) if (f500.get("success_D_avg_ms") is not None and l500.get("success_D_avg_ms") is not None) else None,
                     "first1000_success_D_ms": f1000["success_D_avg_ms"], "last1000_success_D_ms": l1000["success_D_avg_ms"],
                     "delta1000_success_D_ms": (l1000["success_D_avg_ms"] - f1000["success_D_avg_ms"]) if (f1000.get("success_D_avg_ms") is not None and l1000.get("success_D_avg_ms") is not None) else None,
                     "first500_success_steps": f500["success_steps_mean"], "last500_success_steps": l500["success_steps_mean"],
                     "delta500_success_steps": (l500["success_steps_mean"] - f500["success_steps_mean"]) if (f500.get("success_steps_mean") is not None and l500.get("success_steps_mean") is not None) else None,
                     "first500_failure_steps": f500["failure_steps_mean"], "last500_failure_steps": l500["failure_steps_mean"],
                     "delta500_failure_steps": (l500["failure_steps_mean"] - f500["failure_steps_mean"]) if (f500.get("failure_steps_mean") is not None and l500.get("failure_steps_mean") is not None) else None}
        # Shapley R_ref_C = SR*(1-Cbar)
        rd500 = reward_decomp(f500, l500); rd1000 = reward_decomp(f1000, l1000)
        conv_summary[ALG_UP[a]] = {"periods": {p: pr[p] for p in ["first500", "last500", "first1000", "last1000", "last100", "all5000"]},
                                   "deltas": sr_deltas, "last1000_m100_stats": stats,
                                   "ref_c_decomposition_500": rd500, "ref_c_decomposition_1000": rd1000}
    for key in ["actual_reward_mean", "r_ref_c_mean", "r_ref_a_mean", "success_conditional_latency_reward",
                "sr", "success_single_step_avg_ms", "success_single_step_pooled_ms", "success_D_avg_ms",
                "success_steps_mean"]:
        discrimination_c[key] = discrimination({a: [r for r in series_c[a] if r["window_end"] > 4000] for a in ALGOS}, key)
        discrimination_a[key] = discrimination({a: [r for r in series_a[a] if r["window_end"] > 4000] for a in ALGOS}, key)
    def avg_metric(key, field="std"):
        vs = [conv_summary[ALG_UP[a]]["last1000_m100_stats"][key].get(field) for a in ALGOS if conv_summary[ALG_UP[a]]["last1000_m100_stats"][key].get(field) is not None]
        return float(np.mean(vs)) if vs else None
    stability = {"avg_m100_actual_reward_last1000_std": avg_metric("actual_reward_mean", "std"),
                 "avg_m100_actual_reward_last1000_cv": avg_metric("actual_reward_mean", "cv"),
                 "avg_m100_r_ref_c_last1000_std": avg_metric("r_ref_c_mean", "std"),
                 "avg_m100_r_ref_c_last1000_cv": avg_metric("r_ref_c_mean", "cv"),
                 "avg_m100_sr_last1000_std": avg_metric("sr", "std"),
                 "avg_m100_single_step_last1000_std": avg_metric("success_single_step_avg_ms", "std"),
                 "avg_m100_single_step_last1000_cv": avg_metric("success_single_step_avg_ms", "cv"),
                 "avg_m100_conditional_last1000_std": avg_metric("success_conditional_latency_reward", "std"),
                 "avg_m100_success_D_last1000_std": avg_metric("success_D_avg_ms", "std")}
    # K9-A direct comparison
    k9a_runs = {}
    for a in ALGOS:
        rows = k9a_hist[a]; periods_a = {pname: metrics(sub(rows, lo, hi)) for pname, lo, hi in periods}
        last1000_ser = [r for r in series_a[a] if r["window_end"] > 4000]
        stats_a = {k: convergence_stats(last1000_ser, k) for k in
                   ["r_ref_c_mean", "r_ref_a_mean", "success_conditional_latency_reward", "sr",
                    "success_single_step_avg_ms", "success_D_avg_ms", "success_steps_mean", "failure_steps_mean"]}
        # actual training reward of K9-A is R_ref_A
        stats_a["actual_reward_mean"] = convergence_stats(last1000_ser, "r_ref_a_mean")
        k9a_runs[ALG_UP[a]] = {"periods": periods_a, "last1000_m100_stats": stats_a,
                               "n_rows": len(rows),
                               "recomputed_ref_c_mean_all": periods_a["all5000"]["r_ref_c_mean"]}
    k9a_vs_k9c = {}
    for a in ALGOS:
        au = ALG_UP[a]
        c500 = per_run[f"{CONFIG_NAME}-{a}"]["periods"]["last500"]; a500 = k9a_runs[au]["periods"]["last500"]
        c1000 = per_run[f"{CONFIG_NAME}-{a}"]["periods"]["last1000"]; a1000 = k9a_runs[au]["periods"]["last1000"]
        c_all = per_run[f"{CONFIG_NAME}-{a}"]["periods"]["all5000"]; a_all = k9a_runs[au]["periods"]["all5000"]
        k9a_vs_k9c[au] = {
            "K9A_last500_sr": a500["sr"], "K9C_last500_sr": c500["sr"], "delta_last500_sr_pp": (c500["sr"] - a500["sr"]) * 100,
            "K9A_last1000_sr": a1000["sr"], "K9C_last1000_sr": c1000["sr"], "delta_last1000_sr_pp": (c1000["sr"] - a1000["sr"]) * 100,
            "K9A_all5000_sr": a_all["sr"], "K9C_all5000_sr": c_all["sr"], "delta_all5000_sr_pp": (c_all["sr"] - a_all["sr"]) * 100,
            "K9A_last500_single_step_ms": a500["success_single_step_avg_ms"], "K9C_last500_single_step_ms": c500["success_single_step_avg_ms"],
            "delta_last500_single_step_ms": (c500["success_single_step_avg_ms"] - a500["success_single_step_avg_ms"]) if (c500.get("success_single_step_avg_ms") is not None and a500.get("success_single_step_avg_ms") is not None) else None,
            "K9A_last1000_single_step_ms": a1000["success_single_step_avg_ms"], "K9C_last1000_single_step_ms": c1000["success_single_step_avg_ms"],
            "K9A_last500_success_D_ms": a500["success_D_avg_ms"], "K9C_last500_success_D_ms": c500["success_D_avg_ms"],
            "delta_last500_success_D_ms": (c500["success_D_avg_ms"] - a500["success_D_avg_ms"]) if (c500.get("success_D_avg_ms") is not None and a500.get("success_D_avg_ms") is not None) else None,
            "K9A_last500_ref_c": a500["r_ref_c_mean"], "K9C_last500_ref_c": c500["r_ref_c_mean"],
            "delta_last500_ref_c": c500["r_ref_c_mean"] - a500["r_ref_c_mean"],
            "K9A_last1000_ref_c": a1000["r_ref_c_mean"], "K9C_last1000_ref_c": c1000["r_ref_c_mean"],
            "delta_last1000_ref_c": c1000["r_ref_c_mean"] - a1000["r_ref_c_mean"],
            "K9A_last500_conditional_reward": a500["success_conditional_latency_reward"],
            "K9C_last500_conditional_reward": c500["success_conditional_latency_reward"],
            "K9A_last500_success_steps": a500["success_steps_mean"], "K9C_last500_success_steps": c500["success_steps_mean"],
            "K9A_last500_failure_steps": a500["failure_steps_mean"], "K9C_last500_failure_steps": c500["failure_steps_mean"],
            "K9A_all5000_single_step_ms": a_all["success_single_step_avg_ms"], "K9C_all5000_single_step_ms": c_all["success_single_step_avg_ms"],
            "K9A_stability_last1000": k9a_runs[au]["last1000_m100_stats"],
            "K9C_stability_last1000": conv_summary[au]["last1000_m100_stats"],
            "K9A_periods": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in k9a_runs[au]["periods"].items()},
            "K9C_periods": {p: per_run[f"{CONFIG_NAME}-{a}"]["periods"][p] for p in ["first500", "last500", "first1000", "last1000", "all5000"]},
        }
    # fast-failure / decomposition
    decomp_rows = []; failure_rows = []; buckets = {}; failure_comp_summary = {}
    for cfg_name, hist_map in [("K9-C", histories), ("K9-A", k9a_hist)]:
        for a in ALGOS:
            rows = hist_map[a]; periods_m = {pname: metrics(sub(rows, lo, hi)) for pname, lo, hi in periods}
            for pname, lo, hi in [("first500", 1, 500), ("last500", 4501, 5000), ("first1000", 1, 1000), ("last1000", 4001, 5000), ("all5000", 1, 5000)]:
                m = periods_m[pname]
                row = {"config_name": cfg_name, "algorithm": ALG_UP[a], "period": pname, "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"], "sr": m["sr"],
                       "success_conditional_latency_reward": m["success_conditional_latency_reward"],
                       "success_single_step_avg_ms": m["success_single_step_avg_ms"],
                       "success_single_step_pooled_ms": m["success_single_step_pooled_ms"],
                       "success_D_avg_ms": m["success_D_avg_ms"], "success_steps_mean": m["success_steps_mean"],
                       "success_T_mean": m["success_T_mean"], "failure_D_avg_ms": m["failure_D_avg_ms"],
                       "failure_steps_mean": m["failure_steps_mean"], "failure_T_mean": m["failure_T_mean"],
                       "failure_steps_median": m["failure_steps_median"], "failure_steps_q10": m["failure_steps_q10"],
                       "failure_steps_q90": m["failure_steps_q90"], "no_feasible_initial_count": m["no_feasible_initial_count"],
                       "no_feasible_after_action_count": m["no_feasible_after_action_count"],
                       "no_feasible_mec_total": m["no_feasible_mec_total"],
                       "failure_reward_max_abs": m["failure_reward_max_abs"], "failure_reward_nonzero_count": m["failure_reward_nonzero_count"],
                       "negative_success_training_reward_count": m["negative_success_training_reward_count"],
                       "success_conditional_reward_equals_1_minus_c": True}
                for ft in FAILURE_TYPES:
                    row[f"failure_{ft}_count"] = m[f"failure_{ft}_count"]
                    row[f"failure_{ft}_share_of_failures"] = m[f"failure_{ft}_share_of_failures"]
                    row[f"failure_{ft}_share_of_tasks"] = m[f"failure_{ft}_share_of_tasks"]
                failure_rows.append(row)
            for pairing, lo, hi, lo2, hi2 in [("first500_to_last500", 1, 500, 4501, 5000),
                                              ("first1000_to_last1000", 1, 1000, 4001, 5000)]:
                es = periods_m[pairing.split("_to_")[0]]; ls = periods_m[pairing.split("_to_")[1]]
                dec = decompose_pair(es, ls)
                if dec:
                    decomp_rows.append({"config_name": cfg_name, "algorithm": ALG_UP[a], "pairing": pairing, **dec})
                rd = reward_decomp(es, ls)
                if rd:
                    decomp_rows[-1].update({f"refc_{k}": v for k, v in rd.items()})
            buckets[f"{cfg_name}-{ALG_UP[a]}"] = failure_buckets(sub(rows, 4501, 5000))
            failure_comp_summary[f"{cfg_name}-{ALG_UP[a]}"] = {
                "last500_failure_type_shares": {ft: periods_m["last500"][f"failure_{ft}_share_of_failures"] for ft in FAILURE_TYPES},
                "last500_failure_type_counts": {ft: periods_m["last500"][f"failure_{ft}_count"] for ft in FAILURE_TYPES},
                "last500_no_feasible_mec_total": periods_m["last500"]["no_feasible_mec_total"],
                "last500_no_feasible_initial": periods_m["last500"]["no_feasible_initial_count"],
                "last500_no_feasible_after_action": periods_m["last500"]["no_feasible_after_action_count"],
                "failure_reward_max_abs_all": periods_m["all5000"]["failure_reward_max_abs"] if cfg_name == "K9-A" else (run_audit.get(f"K9-C-{a}", {}).get("failure_reward_max_abs")),
                "failure_reward_nonzero_all": periods_m["all5000"]["failure_reward_nonzero_count"],
                "negative_success_all": periods_m["all5000"]["negative_success_training_reward_count"],
                "task_repetition": {"n_unique_task_ids": len(set(r.get("task_id") for r in rows)),
                                    "n_episodes": len(rows),
                                    "note": "auxiliary task-ID repeat summary only; independent training logs are not paired closed-loop tests"},
            }
    # historical comparison
    hist_specs = ["K7-D", "K8-A", "K8-B", "K8-C1", "K8-C2", "K9-A", "K9-B", "K9-C"]
    hist_rows = []; hist_summary = {}
    for exp in hist_specs:
        hmap = histories if exp == "K9-C" else (k9a_hist if exp == "K9-A" else (k9b_hist if exp == "K9-B" else historical_load(exp)))
        per_algo = {}; series_exp = {}
        for a in ALGOS:
            rows = hmap.get(a, [])
            if not rows:
                hist_rows.append({"experiment": exp, "algorithm": ALG_UP[a], "period": "last500", "n": 0,
                                  "available": False, "note": "N/A historical log missing"})
                hist_rows.append({"experiment": exp, "algorithm": ALG_UP[a], "period": "all5000", "n": 0,
                                  "available": False, "note": "N/A historical log missing"})
                continue
            m_all = metrics(rows); m_last = metrics(sub(rows, max(1, len(rows) - 499), len(rows)))
            # M100 trailing windows using actual episode list rolling 100 by position
            ser = []
            if len(rows) >= 100:
                for end in range(100, len(rows) + 1):
                    mm = metrics(rows[end - 100:end])
                    ser.append({"window_end": rows[end - 1]["_episode"], "sr": mm["sr"], "r_ref_c_mean": mm["r_ref_c_mean"],
                                "r_ref_a_mean": mm["r_ref_a_mean"], "actual_reward_mean": mm["actual_reward_mean"],
                                "success_conditional_latency_reward": mm["success_conditional_latency_reward"],
                                "success_single_step_avg_ms": mm["success_single_step_avg_ms"],
                                "success_D_avg_ms": mm["success_D_avg_ms"]})
            series_exp[a] = ser
            last = [r for r in ser if r["window_end"] > len(rows) - 1000]
            st = {k: convergence_stats(last, k) for k in ["r_ref_c_mean", "sr", "success_conditional_latency_reward",
                                                          "success_single_step_avg_ms", "success_D_avg_ms"]}
            per_algo[ALG_UP[a]] = {"n_rows": len(rows), "last500": m_last, "all5000": m_all, "last1000_stats": st}
            for pname, mm in [("all5000", m_all), ("last500", m_last), ("last1000", metrics(sub(rows, max(1, len(rows) - 999), len(rows))))]:
                hist_rows.append({"experiment": exp, "algorithm": ALG_UP[a], "period": pname, "n": mm["n"], "available": True,
                                  "sr": mm["sr"], "success_single_step_avg_ms": mm["success_single_step_avg_ms"],
                                  "success_single_step_pooled_ms": mm["success_single_step_pooled_ms"],
                                  "success_D_avg_ms": mm["success_D_avg_ms"],
                                  "success_conditional_latency_reward": mm["success_conditional_latency_reward"],
                                  "success_steps_mean": mm["success_steps_mean"], "failure_steps_mean": mm["failure_steps_mean"],
                                  "failure_D_avg_ms": mm["failure_D_avg_ms"], "r_ref_c_mean": mm["r_ref_c_mean"],
                                  "r_ref_a_mean": mm["r_ref_a_mean"], "success_T_mean": mm["success_T_mean"],
                                  "note": ("unified offline recomputed R_ref_C=S(1-c) and task-equal single-step from raw logs; "
                                           "historical report may use pooled single-step")})
        # stability and discrimination per experiment
        if per_algo:
            def s_avg(key, field="std"):
                vs = [v["last1000_stats"][key].get(field) for v in per_algo.values() if v["last1000_stats"][key].get(field) is not None]
                return float(np.mean(vs)) if vs else None
            hstab = {"avg_m100_r_ref_c_std": s_avg("r_ref_c_mean", "std"),
                     "avg_m100_r_ref_c_cv": s_avg("r_ref_c_mean", "cv"),
                     "avg_m100_sr_std": s_avg("sr", "std"),
                     "avg_m100_conditional_std": s_avg("success_conditional_latency_reward", "std"),
                     "avg_m100_single_step_std": s_avg("success_single_step_avg_ms", "std"),
                     "avg_m100_success_D_std": s_avg("success_D_avg_ms", "std")}
            hdisc = {}
            for key in ["r_ref_c_mean", "sr", "success_conditional_latency_reward", "success_single_step_avg_ms", "success_D_avg_ms"]:
                means = [v["last1000_stats"][key]["mean"] for v in per_algo.values() if v["last1000_stats"][key].get("mean") is not None]
                stds = [v["last1000_stats"][key]["std"] for v in per_algo.values() if v["last1000_stats"][key].get("std") is not None]
                rng = float(max(means) - min(means)) if len(means) >= 2 else None
                mw = float(np.mean(stds)) if stds else None
                sep = (rng / mw) if (rng is not None and mw and mw > 0) else None
                hdisc[key] = {"range_of_algo_means": rng, "mean_within_algo_std": mw, "separation_range_over_within": sep}
            hist_summary[exp] = {"algorithms_available": sorted(per_algo.keys()), "per_algo": {
                au: {"n_rows": v["n_rows"], "last500": {k: v["last500"].get(k) for k in
                      ["sr", "success_single_step_avg_ms", "success_D_avg_ms", "success_conditional_latency_reward",
                       "r_ref_c_mean", "r_ref_a_mean", "success_steps_mean", "failure_steps_mean"]},
                     "last1000_stats": v["last1000_stats"]} for au, v in per_algo.items()},
                "stability": hstab, "discrimination": hdisc}
    # reward decomposition rows for K9-C (and K9-A) - additional columns
    reward_decomp_rows = []
    for a in ALGOS:
        for cfg_name, rows_src in [("K9-C", histories[a]), ("K9-A", k9a_hist[a])]:
            pm = {pname: metrics(sub(rows_src, lo, hi)) for pname, lo, hi in periods}
            for pairing, ekey, lkey in [("first500_to_last500", "first500", "last500"), ("first1000_to_last1000", "first1000", "last1000")]:
                rd = reward_decomp(pm[ekey], pm[lkey])
                if rd: reward_decomp_rows.append({"config_name": cfg_name, "algorithm": ALG_UP[a], "pairing": pairing, **rd})
    summary = {
        "generated_at": nowstr(), "all_tasks_complete": all_complete, "audit_pass": audit_pass,
        "run_audit": run_audit, "per_run": per_run, "convergence": conv_summary,
        "stability_means": stability, "discrimination_last1000_m100": discrimination_c,
        "discrimination_k9a_last1000_m100": discrimination_a,
        "k9a_runs": k9a_runs, "k9a_vs_k9c": k9a_vs_k9c,
        "failure_summary": failure_comp_summary, "failure_buckets": buckets,
        "latency_decomposition": decomp_rows, "reward_decomposition": reward_decomp_rows,
        "historical_summary": hist_summary,
        "stage_audit": stage_audit,
        "definitions": {
            "reward": "K9-C R_i=S_i*(1-c_i), c_i=L_i/400, L_i=D_i/T_i; failure 0; step r=-Δc; terminal +1 success / +c_T failure",
            "unified_ref_c": "R_ref_C=S_i*(1-c_i); training reward equals this",
            "unified_ref_a": "R_ref_A=S_i*(1-0.7*c_i) for comparison only",
            "conditional_latency_reward": "successful tasks only: 1-c_i = 1 - L_i/400",
            "success_single_step_primary": "equal-weight mean over success tasks of per-task L_i=D_i/T_i; pooled sum D/sum T separate",
            "M100": "trailing 100 consecutive episodes, window ends 100..5000 (4901 windows per algo) real values no smoothing",
            "decomposition": "within-success and full-task Shapley using T and pooled L; identity verified to FP tolerance",
        },
        "analysis_elapsed_sec": time.time() - t0,
    }
    if args.dry_run:
        print("DRY_RUN_SUMMARY", json.dumps({"all_tasks_complete": all_complete, "audit_pass": audit_pass,
              "run_pass": {k: v.get("pass") for k, v in run_audit.items()}, "m100_c": len(m100_c), "m100_a": len(m100_a),
              "per500": len(per500_rows), "stage": len(stage_rows)}, indent=1))
        return 0
    # write outputs
    (DATA / "k9c_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=J) + "\n")
    m_fields = ["config_name", "algorithm", "window_start", "window_end", "n_episodes", "n_success", "n_failure",
                "sr", "actual_reward_mean", "r_ref_c_mean", "r_ref_a_mean",
                "success_conditional_latency_reward", "success_single_step_avg_ms", "success_single_step_pooled_ms",
                "success_D_avg_ms", "d_all_avg_ms", "success_steps_mean", "failure_steps_mean",
                "failure_D_avg_ms", "success_T_mean", "failure_T_mean", "success_c_mean", "negative_success_reward_count"]
    write_csv(DATA / "K9C_M100_SOURCE_DATA.csv", m100_c, m_fields)
    write_csv(DATA / "K9C_K9A_M100_SOURCE_DATA.csv", m100_a, m_fields)
    pfields = ["config_name", "algorithm", "window_index", "ep_start", "ep_end", "period", "n", "n_success", "n_failure",
               "sr", "actual_reward_mean", "r_ref_c_mean", "r_ref_a_mean", "success_conditional_latency_reward",
               "success_single_step_avg_ms", "success_single_step_pooled_ms", "success_D_avg_ms", "d_all_avg_ms",
               "success_steps_mean", "failure_steps_mean", "failure_D_avg_ms", "success_T_mean", "failure_T_mean",
               "success_c_mean", "failure_reward_max_abs", "failure_reward_nonzero_count",
               "negative_success_training_reward_count", "no_feasible_mec_total",
               "max_identity_abs_err", "max_step_sum_identity_diff", "buffer_all_consistent",
               "terminal_events_all_one", "success_T_positive_all"]
    write_csv(REP / "K9C_TRAINING_STATISTICS.csv", per500_rows, pfields)
    sfields = ["episode", "config_name", "algorithm", "last500_sr", "last500_actual_reward", "last500_r_ref_c",
               "last500_success_conditional_latency_reward", "last500_success_single_step_avg_ms",
               "last500_success_D_avg_ms", "last1000_sr", "last1000_actual_reward", "last1000_success_single_step_avg_ms"]
    write_csv(DATA / "K9C_STAGE_EPISODE_STATS.csv", stage_rows, sfields)
    write_csv(REP / "K9C_FAILURE_TYPE_ANALYSIS.csv", failure_rows, list(failure_rows[0].keys()) if failure_rows else [])
    write_csv(REP / "K9C_LATENCY_DECOMPOSITION.csv", decomp_rows, list(decomp_rows[0].keys()) if decomp_rows else [])
    write_csv(DATA / "K9C_REWARD_DECOMPOSITION.csv", reward_decomp_rows, list(reward_decomp_rows[0].keys()) if reward_decomp_rows else [])
    hfields = ["experiment", "algorithm", "period", "n", "available", "sr", "success_single_step_avg_ms",
               "success_single_step_pooled_ms", "success_D_avg_ms", "success_conditional_latency_reward",
               "success_steps_mean", "failure_steps_mean", "failure_D_avg_ms", "r_ref_c_mean", "r_ref_a_mean",
               "success_T_mean", "note"]
    write_csv(REP / "K9C_HISTORICAL_COMPARISON.csv", hist_rows, hfields)
    # save comparison M100 sources for plots
    write_csv(DATA / "K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv",
              [{**r} for r in (m100_a + m100_c)], m_fields)
    # failure source data for plots
    write_csv(DATA / "K9C_FAST_FAILURE_SOURCE_DATA.csv",
              [{"config_name": r["config_name"], "algorithm": r["algorithm"], "window_start": r["window_start"],
                "window_end": r["window_end"], "success_steps_mean": r["success_steps_mean"],
                "failure_steps_mean": r["failure_steps_mean"], "failure_D_avg_ms": r["failure_D_avg_ms"]}
               for r in (m100_a + m100_c)],
              ["config_name", "algorithm", "window_start", "window_end", "success_steps_mean", "failure_steps_mean", "failure_D_avg_ms"])
    # audit report
    lines = ["# K9-C 奖励正确性审计（最终）", "", f"生成时间：{nowstr()}。", "",
             f"总体：{sum(v['n'] for v in run_audit.values())}/15000 Episode；all_tasks_complete={all_complete}；audit_pass={audit_pass}。", "",
             "## 1. 逐局奖励恒等、步和、失败零、终止一次、Buffer 与参考奖励审计", "",
             "| 算法 | 局数 | Episode连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | R_ref_C最大误差 | R_ref_A最大误差 | 失败奖励最大绝对值 | 失败非零数 | 负成功奖励数 | bad terminal/T/c/L/cond/fixed/buffer | Replay摘要 | 审计 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for a in ALGOS:
        ra = run_audit[f"{CONFIG_NAME}-{a}"]
        bad_cell = f"{ra['bad_terminal_comp_rows']}/{ra['bad_T_rows']}/{ra['bad_c_rows']}/{ra['bad_L_rows']}/{ra['bad_conditional_reward_rows']}/{ra['bad_fixed_success_reward_rows']}/{ra['bad_buffer_rows']}"
        fba = ra.get("final_buffer_audit", {})
        lines.append(f"| {ALG_UP[a]} | {ra['n']} | {ra['episode_contiguous_1_5000']} | {ra['fields_complete']} | "
                     f"{ra.get('max_abs_reward_identity_err_recomputed',0):.3e} | {ra.get('max_abs_step_sum_identity_err',0):.3e} | "
                     f"{ra.get('max_abs_ref_c_err',0):.3e} | {ra.get('max_abs_ref_a_err',0):.3e} | {ra.get('failure_reward_max_abs',0):.3e} | "
                     f"{ra.get('failure_reward_nonzero_count')} | {ra.get('negative_success_training_reward_count')} | {bad_cell} | "
                     f"pass={fba.get('pass')} id={fba.get('max_abs_reward_identity_diff',0):.2e} | {'PASS' if ra['pass'] else 'FAIL'} |")
    lines += ["", "## 2. Checkpoint / Replay 审计", "",
              "| 算法 | last.pt 字节 | episode | k9/k9c/config/alg/weights | Buffer行数 | Replay审计 | 通过 |",
              "|---|---:|---:|---|---:|---|---|"]
    for a in ALGOS:
        ck = run_audit[f"{CONFIG_NAME}-{a}"]["ckpt_audit"]
        lines.append(f"| {ALG_UP[a]} | {ck.get('size_bytes')} | {ck.get('episode')} | {ck.get('k9')}/{ck.get('k9c')}/{ck.get('config_match')}/{ck.get('algorithm_match')}/{ck.get('weights_match')} | {ck.get('buffer_rows')} | {ck.get('buffer_audit',{}).get('pass')} | {'PASS' if ck.get('pass') else 'FAIL'} |")
    lines += ["", "## 3. 口径与环境约束检查",
              "- 环境配置 `d_max_ms=400.0`（ms，单步端边服务时延约束）；训练日志 `D_i_ms` 为有效 MEC 服务累积时延（ms），`T_i=env.completed_inference_count`，`L_i=D_i/T_i`，`c_i=D_i/(T_i*400)`；未对时延或奖励做任意裁剪/平滑。",
              "- 奖励：`R_i=S_i*(1-c_i)`（成功任务 `1-L_i/400`，失败严格 0）；步级 `r_latency,t=-(c_t-c_{t-1})`，成功终止 `+1` 一次，失败终止补偿 `+c_T` 一次；`γ=1`；无固定成功奖励项、无 SR 约束、无动态 λ/ρ、无历史 SR 分母、无累积时延直接目标。",
              "- 失败任务训练奖励严格 0；有效服务次数与 env 实际完成 MEC 服务次数一致；初始无可用 MEC（无可用动作）不构造虚假动作、不除零，`T=0 -> c=0`；本轮初始/后续无可用 MEC 计数见逐局字段与失败分析。",
              "- 成功单步时延主口径为任务等权平均 `mean(L_i|S=1)`；pooled `ΣD/ΣT` 另列；窗口无成功时成功指标为 NaN 不用 0 替代。",
              "- 统一参考：`R_ref_C=S_i*(1-c_i)`（K9-C实际训练奖励，必须一致）、`R_ref_A=S_i*(1-0.7*c_i)`（仅评价）；K9-A 历史日志已按 K9-C 公式离线重算 `R_ref_C` 用于公平对比。",
              "- 159维状态未扩充；预测器/专家冻结；未加载历史 DRL 权重/Replay/优化器；三算法均从 Episode 0 seed=42 训练 5000 局。",
              "", "## 4. 阶段统计与结论", ""]
    lines.append(f"- 阶段统计文件 (1000..5000) 审计：{sum(1 for v in stage_audit.values() if v.get('match'))}/{len(stage_audit)} 与重算一致；全部存在={all(v.get('exists') for v in stage_audit.values())}。")
    lines.append(f"- 审计结论：{'PASS' if audit_pass else 'FAIL'}。")
    (REP / "K9C_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(f"K9C_ANALYSIS_DONE audit_pass={audit_pass} m100_c={len(m100_c)} m100_a={len(m100_a)} per500={len(per500_rows)} stage={len(stage_rows)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0 if (audit_pass or not args.require_complete) else 3

if __name__ == "__main__":
    raise SystemExit(main())
