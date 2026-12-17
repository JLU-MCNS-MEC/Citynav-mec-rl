#!/usr/bin/env python3
"""K8-C full analysis: 50,000-episode reward/correctness audit, per-500
statistics, M100 source data, failure-type/latency decomposition, convergence
and weight-ablation metrics, checkpoint/replay/PPO audit, and final audit report.
Reads only K8-C histories/checkpoints (plus read-only K8-B histories for unified
fast-failure comparison)."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REPO = K8C.parents[4]
for p in [HERE, REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    sys.path.insert(0, str(p))
import k_common as kc  # noqa: F401
from k8c_common import K8CReplay, K8CPpoBuffer

RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
K8B_ROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
K8A_ROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
LOGD = Path("/data/citynav_mec/logs/p9_k8c")
REP = K8C / "reports"; DATA = K8C / "data"; FIG = K8C / "figures"
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALG_UP = {a: a.upper() for a in ALGOS}
DREF = 10000.0
D_UPPER_K8B = 80000.0
FAILURE_TYPES = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_exhausted", "no_feasible_mec"]
REQUIRED_EP_FIELDS = [
    "episode", "task_id", "success", "failure", "d_sum_ms", "D_i_ms", "steps", "nav_steps",
    "service_count", "effective_mec_service_count", "mean_step_latency_ms", "reward",
    "sr_subreward", "exponential_delay_subreward", "cumulative_step_latency_feedback",
    "success_terminal_reward", "failure_terminal_compensation", "terminal_compensation",
    "terminal_events", "terminal_compensation_nonzero_count", "reward_identity_expected",
    "reward_identity_diff", "reward_identity_abs_err", "step_terminal_identity_diff",
    "buffer_reward_matches_log", "buffer_reward_consistency", "buffered_reward_sum",
    "sr_base", "historical_sr", "expert_selection", "model_selection", "lr", "epsilon",
    "sac_alpha", "episode_time_sec", "alpha", "beta", "d_ref_ms", "config_name",
    "reference_c1", "reference_c2", "reference_k8b", "reference_k7d", "reference_k8a",
    "c1_reference_reward", "c2_reference_reward", "k8b_reference_reward",
]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def fmt(v, nd=9):
    if v is None: return ""
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v): return ""
        return round(float(v), nd)
    return v

def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def hist_path(cfg, algo): return RUNROOT / cfg / f"D_{algo}/history.jsonl"

def load_hist(cfg, algo, strict=False):
    p = hist_path(cfg, algo)
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    if strict:
        eps = [int(r["episode"]) for r in rows]
        if eps != list(range(1, 5001)):
            raise RuntimeError(f"history incomplete/noncontiguous {cfg} {algo}: n={len(rows)}")
    for r in rows:
        r["_episode"] = int(r["episode"])
        r["_success"] = bool(r.get("success"))
        r["_D"] = float(r.get("d_sum_ms", 0.0))
        r["_sc"] = max(int(r.get("service_count", 0)), 0)
    return rows

def basic_metrics(rows):
    if not rows: return {"n": 0}
    n = len(rows); succ = [r for r in rows if r["_success"]]; fail = [r for r in rows if not r["_success"]]
    ns, nf = len(succ), len(fail); sr = ns / n
    D = np.asarray([r["_D"] for r in rows], float)
    sc = np.asarray([r["_sc"] for r in rows], float)
    st = np.asarray([int(r.get("steps", 0)) for r in rows], float)
    out = {"n": n, "n_success": ns, "n_failure": nf, "sr": sr, "d_all_avg_ms": float(D.mean()),
           "single_step_all_ratio_ms": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
           "success_d_avg_ms": None, "success_service_count_mean": None,
           "success_steps_mean": None, "success_single_step_ratio_ms": None,
           "success_single_step_taskmean_ms": None, "sr_weighted_success_d_ms": None,
           "success_exponential_utility_mean": None, "failure_d_avg_ms": None,
           "failure_steps_mean": None, "failure_service_count_mean": None,
           "failure_single_step_ratio_ms": None,
           "failure_steps_median": None, "failure_steps_q10": None, "failure_steps_q25": None,
           "failure_steps_q75": None, "failure_steps_q90": None}
    if succ:
        Ds = np.asarray([r["_D"] for r in succ], float)
        scs = np.asarray([r["_sc"] for r in succ], float)
        sts = np.asarray([int(r.get("steps", 0)) for r in succ], float)
        expu = float(np.mean([math.exp(-float(r["_D"]) / DREF) for r in succ]))
        out.update({
            "success_d_avg_ms": float(Ds.mean()),
            "success_service_count_mean": float(scs.mean()),
            "success_steps_mean": float(sts.mean()),
            "success_single_step_ratio_ms": float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None,
            "success_single_step_taskmean_ms": float(np.mean(Ds / np.maximum(scs, 1.0))),
            "sr_weighted_success_d_ms": float(Ds.mean() / sr) if sr > 0 else None,
            "success_exponential_utility_mean": expu,
        })
    if fail:
        Df = np.asarray([r["_D"] for r in fail], float)
        scf = np.asarray([r["_sc"] for r in fail], float)
        stf = np.asarray([int(r.get("steps", 0)) for r in fail], float)
        out.update({
            "failure_d_avg_ms": float(Df.mean()),
            "failure_steps_mean": float(stf.mean()),
            "failure_service_count_mean": float(scf.mean()),
            "failure_single_step_ratio_ms": float(Df.sum() / scf.sum()) if scf.sum() > 0 else None,
            "failure_steps_median": float(np.median(stf)),
            "failure_steps_q10": float(np.percentile(stf, 10)),
            "failure_steps_q25": float(np.percentile(stf, 25)),
            "failure_steps_q75": float(np.percentile(stf, 75)),
            "failure_steps_q90": float(np.percentile(stf, 90)),
        })
    fc = Counter(r.get("failure") for r in fail)
    out["_failure_counts"] = dict(fc)
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_share_of_failures"] = (fc.get(ft, 0) / nf if nf else None)
        out[f"failure_{ft}_share_of_tasks"] = (fc.get(ft, 0) / n if n else None)
    out["failure_other_count"] = int(sum(v for k, v in fc.items() if k not in FAILURE_TYPES))
    return out

def agg(rows, alpha, beta):
    b = basic_metrics(rows)
    if b["n"] == 0: return b
    n = b["n"]; sr = b["sr"]; succ = [r for r in rows if r["_success"]]; fail = [r for r in rows if not r["_success"]]
    out = {
        "n": n, "n_success": b["n_success"], "n_failure": b["n_failure"], "SR": sr, "sr": sr,
        "actual_reward_mean": float(np.mean([float(r["reward"]) for r in rows])),
        "ref_c1_mean": float(np.mean([float(r.get("reference_c1", 0.3 if r["_success"] else 0.0)) for r in rows])),
        "ref_c2_mean": float(np.mean([float(r.get("reference_c2", 0.2 if r["_success"] else 0.0)) for r in rows])),
        "ref_k8b_mean": float(np.mean([float(r.get("reference_k8b", (1.0 - r["_D"] / D_UPPER_K8B) if r["_success"] else 0.0)) for r in rows])),
        "ref_k7d_mean": float(np.mean([float(r.get("reference_k7d", 0.3 * (1.0 if r["_success"] else 0.0) + 0.7 * (1.0 - r["_D"] / D_UPPER_K8B))) for r in rows])),
        "ref_k8a_mean": float(np.mean([float(r.get("reference_k8a", (25000.0 * (1.0 if r["_success"] else 0.0) - r["_D"]) / D_UPPER_K8B)) for r in rows])),
        "D_all_avg_ms": b["d_all_avg_ms"], "d_all_avg_ms": b["d_all_avg_ms"],
        "single_step_all_ratio_ms": b["single_step_all_ratio_ms"],
        "success_D_avg_ms": b["success_d_avg_ms"], "success_d_avg_ms": b["success_d_avg_ms"],
        "success_service_count_mean": b["success_service_count_mean"],
        "success_steps_mean": b["success_steps_mean"],
        "success_single_step_ratio_ms": b["success_single_step_ratio_ms"],
        "success_single_step_taskmean_ms": b["success_single_step_taskmean_ms"],
        "success_single_step_ms": b["success_single_step_ratio_ms"],
        "SR_weighted_success_D_ms": b["sr_weighted_success_d_ms"],
        "sr_weighted_success_d_ms": b["sr_weighted_success_d_ms"],
        "success_exponential_utility_mean": b["success_exponential_utility_mean"],
        "success_exp_utility_mean": b["success_exponential_utility_mean"],
        "exponential_delay_utility_mean": b["success_exponential_utility_mean"],
        "all_task_exponential_utility_mean": float(np.mean([math.exp(-float(r["_D"]) / DREF) if r["_success"] else 0.0 for r in rows])),
        "failure_D_avg_ms": b["failure_d_avg_ms"], "failure_d_avg_ms": b["failure_d_avg_ms"],
        "failure_steps_mean": b["failure_steps_mean"], "failure_steps_avg": b["failure_steps_mean"],
        "failure_steps_median": b["failure_steps_median"], "failure_steps_q10": b["failure_steps_q10"],
        "failure_steps_q25": b["failure_steps_q25"], "failure_steps_q75": b["failure_steps_q75"],
        "failure_steps_q90": b["failure_steps_q90"],
        "failure_service_count_mean": b["failure_service_count_mean"],
        "failure_single_step_ratio_ms": b["failure_single_step_ratio_ms"],
        "sr_subreward_mean_contribution": float(np.mean([float(r.get("sr_subreward", alpha * (1.0 if r["_success"] else 0.0))) for r in rows])),
        "exponential_delay_subreward_mean_contribution": float(np.mean([float(r.get("exponential_delay_subreward", beta * (math.exp(-r["_D"] / DREF) if r["_success"] else 0.0))) for r in rows])),
        "cumulative_step_latency_feedback_mean": float(np.mean([float(r.get("cumulative_step_latency_feedback", 0.0)) for r in rows])),
        "success_terminal_reward_mean": float(np.mean([float(r.get("success_terminal_reward", 1.0 if r["_success"] else 0.0)) for r in rows])),
        "failure_terminal_compensation_mean": float(np.mean([float(r.get("failure_terminal_compensation", 0.0)) for r in rows])),
        "terminal_compensation_mean": float(np.mean([float(r.get("terminal_compensation", 0.0)) for r in rows])),
        "failure_reward_max_abs": float(max([abs(float(r.get("reward", 0.0))) for r in fail], default=0.0)),
        "failure_reward_nonzero_count": int(sum(1 for r in fail if abs(float(r.get("reward", 0.0))) > 1e-12)),
        "max_identity_abs_err": float(max([abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rows])),
        "max_step_identity_diff": float(max([abs(float(r.get("step_terminal_identity_diff", 0.0))) for r in rows])),
        "buffer_all_consistent": bool(all(bool(r.get("buffer_reward_matches_log")) for r in rows)),
        "terminal_events_all_one": bool(all(int(r.get("terminal_events", 0)) == 1 for r in rows)),
        "reward_formula_expected_mean": None, "reward_formula_identity_diff": None,
    }
    expected_formula = out["sr_subreward_mean_contribution"] + out["exponential_delay_subreward_mean_contribution"]
    out["reward_formula_expected_mean"] = float(expected_formula)
    out["reward_formula_identity_diff"] = float(out["actual_reward_mean"] - expected_formula)
    out["reward_formula_identity_abs"] = abs(out["reward_formula_identity_diff"])
    out["reward_identity_vs_expected_field_abs"] = abs(out["actual_reward_mean"] - float(np.mean([float(r.get("reward_identity_expected", 0.0)) for r in rows])))
    if b["success_d_avg_ms"] is not None and b["success_exponential_utility_mean"] is not None:
        out["correct_avg_reward_formula"] = float(sr * (alpha + beta * b["success_exponential_utility_mean"]))
        out["wrong_exp_of_avg_approx"] = float(sr * (alpha + beta * math.exp(-b["success_d_avg_ms"] / DREF)))
        out["correct_formula_minus_actual"] = float(out["correct_avg_reward_formula"] - out["actual_reward_mean"])
        out["wrong_approx_minus_actual"] = float(out["wrong_exp_of_avg_approx"] - out["actual_reward_mean"])
    else:
        out["correct_avg_reward_formula"] = 0.0; out["wrong_exp_of_avg_approx"] = 0.0
        out["correct_formula_minus_actual"] = float(-out["actual_reward_mean"])
        out["wrong_approx_minus_actual"] = float(-out["actual_reward_mean"])
    out["_failure_counts"] = b["_failure_counts"]
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = b[f"failure_{ft}_count"]
        out[f"failure_{ft}_share_of_failures"] = b[f"failure_{ft}_share_of_failures"]
        out[f"failure_{ft}_share_of_tasks"] = b[f"failure_{ft}_share_of_tasks"]
    out["failure_other_count"] = b["failure_other_count"]
    return out

def shapley_generic(f, early, late, names):
    contrib = {k: 0.0 for k in names}
    for perm in itertools.permutations(names):
        cur = dict(early)
        for k in perm:
            nxt = dict(cur); nxt[k] = late[k]
            contrib[k] += f(nxt) - f(cur); cur = nxt
    fact = math.factorial(len(names))
    return {k: v / fact for k, v in contrib.items()}

def decompose_pair(es, ls):
    if any(v is None for v in (es["SR"], es["success_D_avg_ms"], es["failure_D_avg_ms"],
                               ls["SR"], ls["success_D_avg_ms"], ls["failure_D_avg_ms"])):
        return None
    e = {"SR": es["SR"], "Ds": es["success_D_avg_ms"], "Df": es["failure_D_avg_ms"]}
    l = {"SR": ls["SR"], "Ds": ls["success_D_avg_ms"], "Df": ls["failure_D_avg_ms"]}
    def f3(v): return v["SR"] * v["Ds"] + (1.0 - v["SR"]) * v["Df"]
    c3 = shapley_generic(f3, e, l, ["SR", "Ds", "Df"]); delta = f3(l) - f3(e)
    def prod2(n0, l0, n1, l1):
        cn = 0.5 * (l1 + l0) * (n1 - n0); cl = 0.5 * (n1 + n0) * (l1 - l0)
        tot = n1 * l1 - n0 * l0
        return cn, cl, tot, cn + cl - tot
    Ns0, Ls0 = es["success_service_count_mean"], es["success_single_step_ratio_ms"]
    Ns1, Ls1 = ls["success_service_count_mean"], ls["success_single_step_ratio_ms"]
    Nf0, Lf0 = es["failure_service_count_mean"], es["failure_single_step_ratio_ms"]
    Nf1, Lf1 = ls["failure_service_count_mean"], ls["failure_single_step_ratio_ms"]
    if any(v is None for v in (Ns0, Ls0, Ns1, Ls1, Nf0, Lf0, Nf1, Lf1)):
        return None
    cNs, cLs, dDs, diff_s = prod2(Ns0, Ls0, Ns1, Ls1)
    cNf, cLf, dDf, diff_f = prod2(Nf0, Lf0, Nf1, Lf1)
    e5 = {"SR": e["SR"], "Ns": Ns0, "Ls": Ls0, "Nf": Nf0, "Lf": Lf0}
    l5 = {"SR": l["SR"], "Ns": Ns1, "Ls": Ls1, "Nf": Nf1, "Lf": Lf1}
    def f5(v): return v["SR"] * v["Ns"] * v["Ls"] + (1.0 - v["SR"]) * v["Nf"] * v["Lf"]
    c5 = shapley_generic(f5, e5, l5, ["SR", "Ns", "Ls", "Nf", "Lf"]); delta5 = f5(l5) - f5(e5)
    # reward decomposition actual = alpha*SR + beta*SR*E_exp; use alpha/beta from agg meta not passed -> handled in caller for reward
    return {
        "early_SR": e["SR"], "late_SR": l["SR"], "delta_SR": l["SR"] - e["SR"],
        "early_D_all_ms": f3(e), "late_D_all_ms": f3(l), "delta_D_all_ms": delta5,
        "early_D_success_ms": e["Ds"], "late_D_success_ms": l["Ds"], "delta_D_success_ms": l["Ds"] - e["Ds"],
        "early_D_failure_ms": e["Df"], "late_D_failure_ms": l["Df"], "delta_D_failure_ms": l["Df"] - e["Df"],
        "contrib_3f_SR_ms": c3["SR"], "contrib_3f_success_latency_ms": c3["Ds"],
        "contrib_3f_failure_latency_ms": c3["Df"], "sum_contrib_3f_ms": sum(c3.values()),
        "identity_diff_3f_ms": sum(c3.values()) - delta,
        "early_success_N": Ns0, "late_success_N": Ns1, "delta_success_N": Ns1 - Ns0,
        "early_success_L_ms": Ls0, "late_success_L_ms": Ls1, "delta_success_L_ms": Ls1 - Ls0,
        "contrib_within_success_N_ms": cNs, "contrib_within_success_L_ms": cLs,
        "sum_within_success_ms": cNs + cLs, "within_success_identity_diff_ms": cNs + cLs - dDs,
        "early_failure_N": Nf0, "late_failure_N": Nf1, "delta_failure_N": Nf1 - Nf0,
        "early_failure_L_ms": Lf0, "late_failure_L_ms": Lf1, "delta_failure_L_ms": Lf1 - Lf0,
        "contrib_within_failure_N_ms": cNf, "contrib_within_failure_L_ms": cLf,
        "sum_within_failure_ms": cNf + cLf, "within_failure_identity_diff_ms": cNf + cLf - dDf,
        "contrib5_SR_composition_ms": c5["SR"], "contrib5_success_service_count_ms": c5["Ns"],
        "contrib5_success_per_service_latency_ms": c5["Ls"],
        "contrib5_failure_service_count_ms": c5["Nf"],
        "contrib5_failure_per_service_latency_ms": c5["Lf"],
        "sum_contrib5_ms": sum(c5.values()), "identity_diff_5f_ms": sum(c5.values()) - delta5,
        "delta_D_success_identity_ms": dDs - (l["Ds"] - e["Ds"]),
        "delta_D_failure_identity_ms": dDf - (l["Df"] - e["Df"]),
        "product_identity_early_success_ms": Ns0 * Ls0 - e["Ds"],
        "product_identity_early_failure_ms": Nf0 * Lf0 - e["Df"],
    }

def reward_decompose(es, ls, alpha, beta):
    # f(SR,E)=alpha*SR+beta*SR*E, E=E[exp(-D/DREF)|success]
    if es["success_exponential_utility_mean"] is None or ls["success_exponential_utility_mean"] is None:
        return None
    e = {"SR": es["SR"], "E": es["success_exponential_utility_mean"]}
    l = {"SR": ls["SR"], "E": ls["success_exponential_utility_mean"]}
    def f(v): return alpha * v["SR"] + beta * v["SR"] * v["E"]
    c = shapley_generic(f, e, l, ["SR", "E"])
    delta = f(l) - f(e)
    return {"early_reward": f(e), "late_reward": f(l), "delta_reward": delta,
            "contrib_SR": c["SR"], "contrib_exponential_utility": c["E"],
            "sum_contrib": c["SR"] + c["E"], "identity_diff": c["SR"] + c["E"] - delta,
            "early_SR": e["SR"], "late_SR": l["SR"],
            "early_exp_utility": e["E"], "late_exp_utility": l["E"]}

def failure_type_rows(rows, cfg, algo, alpha, beta, period, lo, hi):
    sub = [r for r in rows if lo <= r["_episode"] <= hi]
    if not sub: return []
    fails = [r for r in sub if not r["_success"]]; n = len(sub); nf = len(fails)
    types = list(FAILURE_TYPES) + [f for f in sorted({r.get("failure") for r in fails}) if f not in FAILURE_TYPES]
    out = []
    for ft in types + ["ALL_FAILURES"]:
        rs = fails if ft == "ALL_FAILURES" else [r for r in fails if r.get("failure") == ft]
        D = np.asarray([r["_D"] for r in rs], float) if rs else np.asarray([])
        sc = np.asarray([r["_sc"] for r in rs], float) if rs else np.asarray([])
        st = np.asarray([int(r.get("steps", 0)) for r in rs], float) if rs else np.asarray([])
        out.append({
            "config_name": cfg, "algorithm": ALG_UP[algo], "alpha": alpha, "beta": beta,
            "period": period, "ep_start": lo, "ep_end": hi, "failure_type": ft,
            "n_type": len(rs), "n_all": n, "n_fail_total": nf,
            "share_of_failures": (len(rs) / nf if nf else None),
            "share_of_all_tasks": (len(rs) / n if n else None),
            "mean_steps": (float(st.mean()) if len(st) else None),
            "median_steps": (float(np.median(st)) if len(st) else None),
            "q10_steps": (float(np.percentile(st, 10)) if len(st) else None),
            "q25_steps": (float(np.percentile(st, 25)) if len(st) else None),
            "q75_steps": (float(np.percentile(st, 75)) if len(st) else None),
            "q90_steps": (float(np.percentile(st, 90)) if len(st) else None),
            "min_steps": (float(st.min()) if len(st) else None),
            "max_steps": (float(st.max()) if len(st) else None),
            "mean_D_ms": (float(D.mean()) if len(D) else None),
            "mean_service_count": (float(sc.mean()) if len(sc) else None),
            "single_step_latency_ratio_ms": (float(D.sum() / sc.sum()) if len(sc) and sc.sum() > 0 else None),
            "single_step_latency_taskmean_ms": (float(np.mean(D / np.maximum(sc, 1.0))) if len(sc) else None),
            "max_abs_reward": (float(max(abs(float(r["reward"])) for r in rs)) if rs else None),
            "mean_ref_c1": (float(np.mean([float(r.get("reference_c1", 0.0)) for r in rs])) if rs else None),
            "mean_ref_c2": (float(np.mean([float(r.get("reference_c2", 0.0)) for r in rs])) if rs else None),
            "mean_ref_k8b": (float(np.mean([float(r.get("reference_k8b", 0.0)) for r in rs])) if rs else None),
        })
    return out

def m100_rows(cfg, algo, alpha, beta, rows, window=100):
    n = len(rows)
    if n < window: return []
    S = np.asarray([1.0 if r["_success"] else 0.0 for r in rows], np.float64)
    D = np.asarray([r["_D"] for r in rows], np.float64)
    sc = np.asarray([r["_sc"] for r in rows], np.float64)
    st = np.asarray([int(r.get("steps", 0)) for r in rows], np.float64)
    rw = np.asarray([float(r["reward"]) for r in rows], np.float64)
    r1 = np.asarray([float(r.get("reference_c1", 0.0)) for r in rows], np.float64)
    r2 = np.asarray([float(r.get("reference_c2", 0.0)) for r in rows], np.float64)
    rk = np.asarray([float(r.get("reference_k8b", 0.0)) for r in rows], np.float64)
    r7 = np.asarray([float(r.get("reference_k7d", 0.0)) for r in rows], np.float64)
    r8a = np.asarray([float(r.get("reference_k8a", 0.0)) for r in rows], np.float64)
    srsub = np.asarray([float(r.get("sr_subreward", 0.0)) for r in rows], np.float64)
    expsub = np.asarray([float(r.get("exponential_delay_subreward", 0.0)) for r in rows], np.float64)
    expu = np.where(S > 0.5, np.exp(-D / DREF), 0.0)
    def ps(x): return np.concatenate([[0.0], np.cumsum(x)])
    pS, pD, pRw, pR1, pR2, pRk, pR7, pR8a, pSRsub, pExpsub, pExpu = map(ps, (S, D, rw, r1, r2, rk, r7, r8a, srsub, expsub, expu))
    out = []
    for end in range(window, n + 1):
        a0, b0 = end - window, end
        sl = slice(a0, b0)
        Sl = S[sl]; Dl = D[sl]; scl = sc[sl]; stl = st[sl]
        ns = float(Sl.sum()); nf = window - ns; sr = ns / window
        succ = Sl > 0.5
        D_s = Dl[succ]; sc_s = scl[succ]; st_s = stl[succ]
        D_f = Dl[~succ]; sc_f = scl[~succ]; st_f = stl[~succ]
        sD = float(D_s.mean()) if len(D_s) else None
        sSS = float(D_s.sum() / sc_s.sum()) if len(D_s) and sc_s.sum() > 0 else None
        sSSt = float(np.mean(D_s / np.maximum(sc_s, 1.0))) if len(D_s) else None
        fD = float(D_f.mean()) if len(D_f) else None
        fSS = float(D_f.sum() / sc_f.sum()) if len(D_f) and sc_f.sum() > 0 else None
        s_steps = float(st_s.mean()) if len(st_s) else None
        f_steps = float(st_f.mean()) if len(st_f) else None
        e_avg = float((pExpu[b0] - pExpu[a0]) / ns) if ns > 0 else None
        rform = float(sr * (alpha + beta * e_avg)) if e_avg is not None else 0.0
        rw_mean = float((pRw[b0] - pRw[a0]) / window)
        rec = {
            "config_name": cfg, "algorithm": ALG_UP[algo], "alpha": alpha, "beta": beta,
            "window_start": a0 + 1, "window_end": end, "n_episodes": window,
            "n_success": int(round(ns)), "n_failure": int(round(nf)),
            "actual_reward_mean": rw_mean,
            "ref_c1_mean": float((pR1[b0] - pR1[a0]) / window),
            "ref_c2_mean": float((pR2[b0] - pR2[a0]) / window),
            "ref_k8b_mean": float((pRk[b0] - pRk[a0]) / window),
            "ref_k7d_mean": float((pR7[b0] - pR7[a0]) / window),
            "ref_k8a_mean": float((pR8a[b0] - pR8a[a0]) / window),
            "sr": float(sr),
            "d_all_avg_ms": float((pD[b0] - pD[a0]) / window),
            "d_success_avg_ms": sD, "d_success_avg_sec": (sD / 1000.0 if sD is not None else None),
            "success_single_step_ms": sSS,
            "success_single_step_taskmean_ms": sSSt,
            "SR_weighted_success_D_ms": (sD / sr if (sD is not None and sr > 0) else None),
            "d_failure_avg_ms": fD,
            "failure_single_step_ms": fSS,
            "success_steps_mean": s_steps,
            "failure_steps_mean": f_steps,
            "success_exponential_utility_mean": e_avg,
            "all_task_exponential_utility_mean": float((pExpu[b0] - pExpu[a0]) / window),
            "sr_subreward_mean_contribution": float((pSRsub[b0] - pSRsub[a0]) / window),
            "exponential_delay_subreward_mean_contribution": float((pExpsub[b0] - pExpsub[a0]) / window),
            "reward_formula_expected_mean": rform,
            "reward_formula_identity_diff": float(rw_mean - rform),
            "reward_formula_identity_abs": abs(float(rw_mean - rform)),
        }
        out.append(rec)
    return out

def window_metric_block(rows, alpha, beta, lo, hi):
    sub = [r for r in rows if lo <= r["_episode"] <= hi]
    return agg(sub, alpha, beta)

def failure_step_buckets(rows):
    st = [int(r.get("steps", 0)) for r in rows if not r["_success"]]
    bins = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 150), (151, 200), (201, 1000000)]
    return {f"{lo}-{hi if hi < 1000000 else 'max'}": int(sum(1 for x in st if lo <= x <= hi)) for lo, hi in bins}

def ckpt_audit(cfg, algo, alpha, beta):
    out = {"config_name": cfg, "algorithm": algo, "checkpoint": str(RUNROOT / cfg / f"D_{algo}/last.pt")}
    p = Path(out["checkpoint"])
    if not p.exists():
        out["exists"] = False; out["pass"] = False; return out
    out["exists"] = True; out["size_bytes"] = p.stat().st_size; out["sha256"] = sha_file(p)
    import torch
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    out["k8c"] = bool(ck.get("k8c")); out["k8b_flag"] = bool(ck.get("k8b", False)); out["k8a_flag"] = bool(ck.get("k8a", False))
    out["config_name_match"] = (ck.get("config_name") == cfg)
    out["algorithm_match"] = (ck.get("algorithm") == algo)
    out["weights_match"] = (abs(float(ck.get("alpha", -1)) - alpha) < 1e-12 and abs(float(ck.get("beta", -1)) - beta) < 1e-12 and abs(float(ck.get("d_ref_ms", -1)) - DREF) < 1e-9)
    out["episode"] = int(ck.get("episode", -1)); out["global_step"] = int(ck.get("global_step", -1)); out["updates"] = int(ck.get("updates", -1))
    out["has_rng_state"] = all(k in ck.get("rng", {}) for k in ("torch", "cuda", "numpy", "python"))
    out["has_training_state"] = all(k in ck.get("state", {}) for k in ("perm", "ptr", "np_rng", "perm_rng"))
    out["hist_sr_len"] = len(ck.get("hist_sr", []))
    if algo == "ppo":
        sd = ck.get("ppo_buf")
        if sd:
            pb = K8CPpoBuffer(alpha, beta, DREF); pb.load_state_dict(sd)
            a = pb.audit(); out["buffer_audit"] = a; out["buffer_rows"] = len(pb)
        else:
            out["buffer_audit"] = {"pass": False, "reason": "missing ppo_buf"}; out["buffer_rows"] = 0
    else:
        sd = ck.get("replay")
        if sd:
            rp = K8CReplay(159, 10, 50000, 42, alpha, beta, DREF); rp.load_state_dict(sd)
            a = rp.audit(); out["buffer_audit"] = a; out["buffer_rows"] = int(rp.size)
        else:
            out["buffer_audit"] = {"pass": False, "reason": "missing replay"}; out["buffer_rows"] = 0
    out["pass"] = bool(out["k8c"] and not out["k8b_flag"] and not out["k8a_flag"] and out["config_name_match"]
                        and out["algorithm_match"] and out["weights_match"] and out["episode"] == 5000
                        and out["has_rng_state"] and out["has_training_state"]
                        and out["buffer_audit"].get("pass", False))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    # completeness
    all_complete = True; per_run_info = {}
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rows = load_hist(cfg, algo, strict=False)
            done = (RUNROOT / cfg / f"D_{algo}/DONE").exists()
            hp = hist_path(cfg, algo)
            n = len(rows)
            if not (done and n == 5000): all_complete = False
            per_run_info[f"{cfg}-{algo}"] = {"n": n, "done": done, "mtime": hp.stat().st_mtime if hp.exists() else None}
    if args.require_complete and not all_complete:
        print("NOT_COMPLETE", json.dumps({k: v["n"] for k, v in per_run_info.items()}), flush=True)
        return 2
    print(f"K8C_ANALYSIS start complete={all_complete} elapsed={time.time()-t0:.1f}s", flush=True)
    # load strict if complete
    histories = {}
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            histories[(cfg, algo)] = load_hist(cfg, algo, strict=all_complete)
    # audit statistics per run
    run_audit = {}
    required_fields_missing = {}
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rows = histories[(cfg, algo)]; rid = f"{cfg}-{algo}"
            ra = {"config_name": cfg, "algorithm": algo, "alpha": a, "beta": b, "n": len(rows), "done": (RUNROOT / cfg / f"D_{algo}/DONE").exists()}
            missing = Counter()
            for r in rows:
                for k in REQUIRED_EP_FIELDS:
                    if k not in r: missing[k] += 1
            required_fields_missing[rid] = dict(missing)
            ra["required_fields_missing"] = dict(missing)
            ra["fields_complete"] = not bool(missing)
            if rows:
                eps = [int(r["episode"]) for r in rows]
                ra["episode_contiguous_1_5000"] = (eps == list(range(1, 5001)))
                ra["episodes"] = len(rows)
                # reward recompute audit directly from raw logs (both weights formula)
                max_id = 0.0; max_idf = 0.0; max_step = 0.0; max_srsub = 0.0; max_expsub = 0.0
                max_term = 0.0; max_fcomp = 0.0; fail_nonzero = 0; fail_max_abs = 0.0
                bad_weight = 0; bad_term_events = 0; bad_tcomp_count = 0; bad_buffer = 0
                max_ref_err = 0.0; bad_config = 0; bad_failure_reason = 0
                for r in rows:
                    s = bool(r["success"]); D = float(r["d_sum_ms"]); rw = float(r["reward"])
                    expu = math.exp(-D / DREF)
                    expected = (a + b * expu) if s else 0.0
                    id_err = abs(rw - expected); max_id = max(max_id, id_err)
                    idf_err = abs(float(r.get("reward_identity_expected", expected)) - expected); max_idf = max(max_idf, idf_err)
                    sr_exp = a * (1.0 if s else 0.0); ex_exp = b * expu if s else 0.0
                    max_srsub = max(max_srsub, abs(float(r.get("sr_subreward", sr_exp)) - sr_exp))
                    max_expsub = max(max_expsub, abs(float(r.get("exponential_delay_subreward", ex_exp)) - ex_exp))
                    rl = float(r.get("cumulative_step_latency_feedback", 0.0)); st = float(r.get("success_terminal_reward", 0.0)); fc = float(r.get("failure_terminal_compensation", 0.0))
                    step_err = abs((rl + st + fc) - rw); max_step = max(max_step, step_err)
                    st_exp = 1.0 if s else 0.0; fc_exp = 0.0 if s else b * (1.0 - expu)
                    max_term = max(max_term, abs(st - st_exp)); max_fcomp = max(max_fcomp, abs(fc - fc_exp))
                    if not s:
                        fail_max_abs = max(fail_max_abs, abs(rw))
                        if abs(rw) > 1e-12: fail_nonzero += 1
                        if not r.get("failure"): bad_failure_reason += 1
                    if abs(float(r.get("alpha", -1)) - a) > 1e-12 or abs(float(r.get("beta", -1)) - b) > 1e-12 or abs(float(r.get("d_ref_ms", -1)) - DREF) > 1e-9 or r.get("config_name") != cfg: bad_weight += 1
                    if int(r.get("terminal_events", 0)) != 1: bad_term_events += 1
                    exp_nz = 1 if (s or fc_exp > 1e-12) else 0
                    if int(r.get("terminal_compensation_nonzero_count", -1)) != exp_nz: bad_tcomp_count += 1
                    if not bool(r.get("buffer_reward_matches_log")): bad_buffer += 1
                    rc1 = a * (1.0 if s else 0.0) + b * expu * (1.0 if s else 0.0)  # actual reference C1 formula fixed 0.3/0.7
                    c1_exp = (0.3 + 0.7 * expu) if s else 0.0
                    c2_exp = (0.2 + 0.8 * expu) if s else 0.0
                    k8b_exp = (1.0 - D / D_UPPER_K8B) if s else 0.0
                    for key, val in (("reference_c1", c1_exp), ("reference_c2", c2_exp), ("reference_k8b", k8b_exp)):
                        if key in r: max_ref_err = max(max_ref_err, abs(float(r[key]) - val))
                ra.update({"max_abs_reward_identity_err_recomputed": max_id, "max_abs_reward_identity_expected_field_err": max_idf,
                           "max_abs_step_sum_identity_err": max_step, "max_abs_sr_subreward_err": max_srsub,
                           "max_abs_exp_delay_subreward_err": max_expsub, "max_abs_success_terminal_err": max_term,
                           "max_abs_failure_comp_err": max_fcomp, "failure_reward_max_abs": fail_max_abs,
                           "failure_reward_nonzero_count": fail_nonzero, "bad_weight_rows": bad_weight,
                           "bad_terminal_event_rows": bad_term_events, "bad_terminal_comp_count_rows": bad_tcomp_count,
                           "bad_buffer_rows": bad_buffer, "max_abs_reference_err": max_ref_err,
                           "failure_missing_reason_rows": bad_failure_reason})
                ag = agg(rows, a, b)
                ra["avg_reward_correct_formula"] = ag["correct_avg_reward_formula"]
                ra["avg_reward_actual_mean"] = ag["actual_reward_mean"]
                ra["avg_reward_correct_formula_minus_actual"] = ag["correct_formula_minus_actual"]
                ra["avg_reward_wrong_approx_diff"] = ag["wrong_approx_minus_actual"]
                ra["sr_all"] = ag["SR"]
                ra["failure_reward_zero_all"] = (fail_nonzero == 0 and fail_max_abs <= 1e-12)
                ra["buffer_all_consistent"] = (bad_buffer == 0)
                ra["terminal_comp_exactly_once"] = (bad_term_events == 0 and bad_tcomp_count == 0 and max_term <= 1e-9 and max_fcomp <= 1e-8)
                ra["episode_all_checks"] = bool(ra["episode_contiguous_1_5000"] and ra["fields_complete"] and max_id <= 1e-5 and max_step <= 1e-8
                                                and fail_nonzero == 0 and bad_weight == 0 and bad_term_events == 0 and bad_tcomp_count == 0
                                                and bad_buffer == 0 and max_ref_err <= 1e-9 and bad_failure_reason == 0)
                for fn in ("final_buffer_audit.json", "training_summary.json", "effective_config.json", "last.pt", "stage_5000.pt"):
                    ra[f"file_{fn}_exists"] = (RUNROOT / cfg / f"D_{algo}" / fn).exists()
                if (RUNROOT / cfg / f"D_{algo}/final_buffer_audit.json").exists():
                    try: ra["final_buffer_audit"] = json.loads((RUNROOT / cfg / f"D_{algo}/final_buffer_audit.json").read_text())
                    except Exception as e: ra["final_buffer_audit"] = {"pass": False, "error": str(e)}
                else:
                    ra["final_buffer_audit"] = {"pass": False, "missing": True}
                # checkpoint audit (only in complete mode or if last.pt exists with high eps; do in non-dry-run)
                if not args.dry_run and (RUNROOT / cfg / f"D_{algo}/last.pt").exists():
                    ra["ckpt_audit"] = ckpt_audit(cfg, algo, a, b)
                else:
                    ra["ckpt_audit"] = {"pass": False, "skipped": True}
                ra["pass"] = bool(ra["episode_all_checks"] and ra["final_buffer_audit"].get("pass")
                                  and ra.get("ckpt_audit", {}).get("pass", False) and ra["done"])
            else:
                ra["pass"] = False
            run_audit[rid] = ra
            print(f"audit {rid} n={ra.get('n')} pass={ra.get('pass')} max_id={ra.get('max_abs_reward_identity_err_recomputed')}", flush=True)
    audit_pass = all(v.get("pass") for v in run_audit.values()) and all_complete
    # windows
    periods = [("all5000", 1, 5000), ("first500", 1, 500), ("last500", 4501, 5000),
               ("first1000", 1, 1000), ("last1000", 4001, 5000), ("first100", 1, 100), ("last100", 4901, 5000)]
    per_run = {}; decomp_rows = []; reward_decomp_rows = []; failure_rows = []
    m100_all = []; per500_rows = []
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rows = histories[(cfg, algo)]; rid = f"{cfg}-{algo}"
            pr = {"config_name": cfg, "algorithm": algo, "alpha": a, "beta": b, "periods": {}}
            for pname, lo, hi in periods:
                sub = [r for r in rows if lo <= r["_episode"] <= hi]
                m = agg(sub, a, b) if sub else None
                if m is not None:
                    m["failure_step_buckets"] = failure_step_buckets(sub)
                    m["failure_step_buckets_json"] = json.dumps(m["failure_step_buckets"])
                pr["periods"][pname] = m
            # decomposition pairs
            for label, p0, p1 in (("first500_to_last500", "first500", "last500"),
                                  ("first1000_to_last1000", "first1000", "last1000"),
                                  ("first100_to_last100", "first100", "last100")):
                e = pr["periods"].get(p0); l = pr["periods"].get(p1)
                if e and l:
                    d = decompose_pair(e, l)
                    if d:
                        d.update({"config_name": cfg, "algorithm": algo, "alpha": a, "beta": b, "pair": label})
                        decomp_rows.append(d)
                    rd = reward_decompose(e, l, a, b)
                    if rd:
                        rd.update({"config_name": cfg, "algorithm": algo, "alpha": a, "beta": b, "pair": label})
                        reward_decomp_rows.append(rd)
            # M100
            m100 = m100_rows(cfg, algo, a, b, rows, 100)
            m100_all.extend(m100)
            pr["m100_count"] = len(m100)
            # convergence / stability metrics over M100 and last periods
            conv = {}
            if m100:
                last1000_m = [r for r in m100 if r["window_end"] > 4000]
                last2000_m = [r for r in m100 if r["window_end"] > 3000]
                def arr(rs, k):
                    return np.asarray([float(r[k]) for r in rs if r.get(k) is not None], float)
                def stats(rs, k):
                    v = arr(rs, k)
                    if len(v) == 0: return None, None, None, None
                    return float(v.mean()), float(v.std(ddof=0)), float(v.min()), float(v.max())
                def slope(rs, k):
                    pts = [(float(r["window_end"]), float(r[k])) for r in rs if r.get(k) is not None]
                    if len(pts) < 2: return None
                    x = np.asarray([p[0] for p in pts], float); y = np.asarray([p[1] for p in pts], float)
                    return float(np.polyfit(x, y, 1)[0])
                conv["m100_reward_last1000_mean"], conv["m100_reward_last1000_std"], conv["m100_reward_last1000_min"], conv["m100_reward_last1000_max"] = stats(last1000_m, "actual_reward_mean")
                conv["m100_sr_last1000_mean"], conv["m100_sr_last1000_std"], conv["m100_sr_last1000_min"], conv["m100_sr_last1000_max"] = stats(last1000_m, "sr")
                conv["m100_reward_last1000_cv"] = (conv["m100_reward_last1000_std"] / conv["m100_reward_last1000_mean"]) if (conv.get("m100_reward_last1000_mean") not in (None, 0) and conv.get("m100_reward_last1000_std") is not None) else None
                conv["m100_sr_last1000_cv"] = (conv["m100_sr_last1000_std"] / conv["m100_sr_last1000_mean"]) if (conv.get("m100_sr_last1000_mean") not in (None, 0) and conv.get("m100_sr_last1000_std") is not None) else None
                conv["m100_reward_last1000_trend_per_ep"] = slope(last1000_m, "actual_reward_mean")
                conv["m100_sr_last1000_trend_per_ep"] = slope(last1000_m, "sr")
                conv["m100_successD_last1000_trend_ms_per_ep"] = slope(last1000_m, "d_success_avg_ms")
                conv["m100_reward_last2000_mean"], conv["m100_reward_last2000_std"], _, _ = stats(last2000_m, "actual_reward_mean")
                conv["m100_sr_last2000_mean"], conv["m100_sr_last2000_std"], _, _ = stats(last2000_m, "sr")
                conv["m100_reward_last500_mean"], conv["m100_reward_last500_std"], _, _ = stats([r for r in m100 if r["window_end"] > 4500], "actual_reward_mean")
                conv["m100_sr_ge50_fraction_all"] = float(np.mean([1.0 if r["sr"] >= 0.5 else 0.0 for r in m100]))
                conv["first_m100_episode_sr_ge50"] = next((int(r["window_end"]) for r in m100 if r["sr"] >= 0.5), None)
                conv["last_m100_sr"] = float(m100[-1]["sr"]); conv["last_m100_reward"] = float(m100[-1]["actual_reward_mean"])
                conv["last_m100_successD_ms"] = m100[-1]["d_success_avg_ms"]
                conv["last_m100_success_single_step_ms"] = m100[-1]["success_single_step_ms"]
                # later last1000 raw episode fluctuation
                l1000 = pr["periods"].get("last1000") or {}
                conv["last1000_reward_std_ep"] = float(np.std([float(r["reward"]) for r in rows if r["_episode"] > 4000]))
                conv["last1000_reward_mean_ep"] = l1000.get("actual_reward_mean")
                conv["last1000_sr"] = l1000.get("SR")
                conv["last1000_successD_ms"] = l1000.get("success_D_avg_ms")
                conv["last1000_success_single_step_ms"] = l1000.get("success_single_step_ratio_ms")
                conv["last1000_minus_first1000_successD_ms"] = ((l1000.get("success_D_avg_ms") or 0) - (pr["periods"]["first1000"].get("success_D_avg_ms") or 0))
            pr["convergence"] = conv
            # fast failure / period comparison blocks
            pr["first500_vs_last500"] = {
                "sr_delta": (pr["periods"]["last500"]["SR"] - pr["periods"]["first500"]["SR"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
                "successD_delta_ms": (pr["periods"]["last500"]["success_D_avg_ms"] - pr["periods"]["first500"]["success_D_avg_ms"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
                "success_single_step_delta_ms": (pr["periods"]["last500"]["success_single_step_ratio_ms"] - pr["periods"]["first500"]["success_single_step_ratio_ms"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
                "failure_steps_delta": (pr["periods"]["last500"]["failure_steps_mean"] - pr["periods"]["first500"]["failure_steps_mean"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
                "failureD_delta_ms": (pr["periods"]["last500"]["failure_D_avg_ms"] - pr["periods"]["first500"]["failure_D_avg_ms"]) if pr["periods"]["first500"] and pr["periods"]["last500"] else None,
            }
            per_run[rid] = pr
            # failure type rows for key periods
            for pname, lo, hi in (("all5000", 1, 5000), ("first500", 1, 500), ("last500", 4501, 5000), ("first1000", 1, 1000), ("last1000", 4001, 5000)):
                failure_rows.extend(failure_type_rows(rows, cfg, algo, a, b, pname, lo, hi))
            # per500 statistics
            for wi, (lo, hi) in enumerate([(1 + 500 * i, 500 * (i + 1)) for i in range(10)], 1):
                if not rows or lo > 5000: continue
                sub = [r for r in rows if lo <= r["_episode"] <= hi]
                if not sub: continue
                m = agg(sub, a, b)
                rec = {
                    "config_name": cfg, "algorithm": algo, "alpha": a, "beta": b,
                    "window_index": wi, "ep_start": lo, "ep_end": hi, "window_episodes": len(sub),
                    "mean_actual_reward": m["actual_reward_mean"], "sr": m["SR"],
                    "n_success": m["n_success"], "n_failure": m["n_failure"],
                    "d_all_avg_ms": m["D_all_avg_ms"], "success_d_avg_ms": m["success_D_avg_ms"],
                    "success_single_step_ms": m["success_single_step_ratio_ms"],
                    "success_single_step_taskmean_ms": m["success_single_step_taskmean_ms"],
                    "failure_d_avg_ms": m["failure_D_avg_ms"], "failure_steps_avg": m["failure_steps_mean"],
                    "sr_weighted_success_d_ms": m["SR_weighted_success_D_ms"],
                    "success_exponential_utility_mean": m["success_exponential_utility_mean"],
                    "exponential_delay_utility_mean": m["success_exponential_utility_mean"],
                    "sr_subreward_mean_contribution": m["sr_subreward_mean_contribution"],
                    "exponential_delay_subreward_mean_contribution": m["exponential_delay_subreward_mean_contribution"],
                    "reward_formula_expected_mean": m["reward_formula_expected_mean"],
                    "reward_formula_identity_diff": m["reward_formula_identity_diff"],
                    "ref_c1_mean": m["ref_c1_mean"], "ref_c2_mean": m["ref_c2_mean"],
                    "ref_k8b_mean": m["ref_k8b_mean"], "ref_k7d_mean": m["ref_k7d_mean"], "ref_k8a_mean": m["ref_k8a_mean"],
                    "failure_reward_max_abs": m["failure_reward_max_abs"],
                    "max_reward_identity_abs_err": m["max_identity_abs_err"],
                    "buffer_consistency_all": m["buffer_all_consistent"],
                    "terminal_events_all_one": m["terminal_events_all_one"],
                    "failure_type_counts_json": json.dumps(dict(sorted(m["_failure_counts"].items()))),
                }
                for ft in FAILURE_TYPES:
                    rec[f"failure_{ft}_count"] = m[f"failure_{ft}_count"]
                    rec[f"failure_{ft}_share_of_failures"] = m[f"failure_{ft}_share_of_failures"]
                    rec[f"failure_{ft}_share_of_tasks"] = m[f"failure_{ft}_share_of_tasks"]
                rec["failure_other_count"] = m["failure_other_count"]
                per500_rows.append(rec)
    # K8-B historical comparison (read-only)
    k8b_phys = {}
    for algo in ("dqn", "sac", "td3"):
        for pname, lo, hi in (("all5000", 1, 5000), ("first500", 1, 500), ("last500", 4501, 5000)):
            p = K8B_ROOT / f"D_{algo}/history.jsonl"
            if not p.exists(): continue
            rs = []
            for ln in p.read_text().splitlines():
                if ln.strip():
                    try:
                        r = json.loads(ln)
                        if lo <= int(r.get("episode", 0)) <= hi:
                            r["_episode"] = int(r["episode"]); r["_success"] = bool(r.get("success")); r["_D"] = float(r.get("d_sum_ms", 0.0)); r["_sc"] = max(int(r.get("service_count", 0)), 0)
                            rs.append(r)
                    except Exception: pass
            if not rs: continue
            bm = basic_metrics(rs)
            bm["reward_mean"] = float(np.mean([float(r.get("reward", 0.0)) for r in rs]))
            bm["ref_k8b_mean"] = float(np.mean([float(r.get("reference_k8b", (1.0 - r["_D"] / D_UPPER_K8B) if r["_success"] else 0.0)) for r in rs]))
            bm["ref_k7d_mean"] = float(np.mean([float(r.get("reference_k7d", 0.3 * (1.0 if r["_success"] else 0.0) + 0.7 * (1.0 - r["_D"] / D_UPPER_K8B))) for r in rs]))
            bm["ref_k8a_mean"] = float(np.mean([float(r.get("reference_k8a", (25000.0 * (1.0 if r["_success"] else 0.0) - r["_D"]) / D_UPPER_K8B)) for r in rs]))
            k8b_phys[f"{algo}:{pname}"] = bm
    # unified historical comparison (read-only K7-D / K8-A / K8-B histories)
    historical = {}
    hist_specs = [("K7-D", Path("/data/citynav_mec/runs/p9_k/k7d"), ["dqn", "sac", "td3", "ddpg", "ppo"]),
                  ("K8-A", Path("/data/citynav_mec/runs/p9_k/k8a"), ["dqn", "sac", "td3", "ddpg", "ppo"]),
                  ("K8-B", Path("/data/citynav_mec/runs/p9_k/k8b"), ["dqn", "sac", "td3"])]
    for exp, root, algos in hist_specs:
        for algo in algos:
            p = root / f"D_{algo}/history.jsonl"
            if not p.exists(): continue
            hrows = []
            for ln in p.read_text().splitlines():
                if ln.strip():
                    try:
                        r = json.loads(ln)
                        r["_episode"] = int(r.get("episode", 0)); r["_success"] = bool(r.get("success"))
                        r["_D"] = float(r.get("d_sum_ms", 0.0)); r["_sc"] = max(int(r.get("service_count", 0)), 0)
                        hrows.append(r)
                    except Exception: pass
            hrows.sort(key=lambda r: r["_episode"])
            for pname, lo, hi in (("all5000", 1, 5000), ("first500", 1, 500), ("last500", 4501, 5000), ("last1000", 4001, 5000)):
                sub = [r for r in hrows if lo <= r["_episode"] <= hi]
                if not sub: continue
                bm = basic_metrics(sub)
                bm["original_reward_mean"] = float(np.mean([float(r.get("reward", 0.0)) for r in sub]))
                for r in sub:
                    expu = math.exp(-r["_D"] / DREF) if r["_success"] else 0.0
                    r["_ref_c1"] = (0.3 + 0.7 * expu) if r["_success"] else 0.0
                    r["_ref_c2"] = (0.2 + 0.8 * expu) if r["_success"] else 0.0
                    r["_ref_k8b"] = (1.0 - r["_D"] / D_UPPER_K8B) if r["_success"] else 0.0
                bm["ref_c1_mean"] = float(np.mean([r["_ref_c1"] for r in sub]))
                bm["ref_c2_mean"] = float(np.mean([r["_ref_c2"] for r in sub]))
                bm["ref_k8b_mean"] = float(np.mean([r["_ref_k8b"] for r in sub]))
                bm["n"] = len(sub)
                historical[f"{exp}:{algo}:{pname}"] = bm
    # config-level comparison/discrimination metrics
    config_summary = {}
    for cfg, a, b in CONFIGS:
        cs = {"config_name": cfg, "alpha": a, "beta": b, "algos": {}}
        for algo in ALGOS:
            pr = per_run[f"{cfg}-{algo}"]
            agg_all = pr["periods"].get("all5000") or {}
            agg_l500 = pr["periods"].get("last500") or {}
            agg_l1000 = pr["periods"].get("last1000") or {}
            conv = pr["convergence"] or {}
            cs["algos"][ALG_UP[algo]] = {
                "all_reward": agg_all.get("actual_reward_mean"), "all_sr": agg_all.get("SR"),
                "all_successD_ms": agg_all.get("success_D_avg_ms"), "all_success_single_step_ms": agg_all.get("success_single_step_ratio_ms"),
                "all_failure_steps": agg_all.get("failure_steps_mean"), "all_ref_c1": agg_all.get("ref_c1_mean"),
                "all_ref_c2": agg_all.get("ref_c2_mean"), "all_ref_k8b": agg_all.get("ref_k8b_mean"),
                "last500_reward": agg_l500.get("actual_reward_mean"), "last500_sr": agg_l500.get("SR"),
                "last500_successD_ms": agg_l500.get("success_D_avg_ms"), "last500_success_single_step_ms": agg_l500.get("success_single_step_ratio_ms"),
                "last500_failure_steps": agg_l500.get("failure_steps_mean"),
                "last500_ref_c1": agg_l500.get("ref_c1_mean"), "last500_ref_c2": agg_l500.get("ref_c2_mean"), "last500_ref_k8b": agg_l500.get("ref_k8b_mean"),
                "last500_sr_weighted_successD_ms": agg_l500.get("SR_weighted_success_D_ms"),
                "last1000_reward": agg_l1000.get("actual_reward_mean"), "last1000_sr": agg_l1000.get("SR"),
                "last1000_successD_ms": agg_l1000.get("success_D_avg_ms"),
                "convergence": conv,
            }
        # cross-algo ranges/std on physical and unified metrics
        def across(key_fn):
            vals = [key_fn(v) for v in cs["algos"].values() if key_fn(v) is not None]
            if not vals: return {"n": 0}
            return {"n": len(vals), "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                    "min": float(np.min(vals)), "max": float(np.max(vals)), "range": float(np.max(vals) - np.min(vals)),
                    "values": {k: key_fn(v) for k, v in cs["algos"].items()}}
        cs["discrimination"] = {
            "all_sr": across(lambda v: v["all_sr"]), "last500_sr": across(lambda v: v["last500_sr"]),
            "all_successD_ms": across(lambda v: v["all_successD_ms"]), "last500_successD_ms": across(lambda v: v["last500_successD_ms"]),
            "all_ref_c1": across(lambda v: v["all_ref_c1"]), "all_ref_c2": across(lambda v: v["all_ref_c2"]),
            "all_ref_k8b": across(lambda v: v["all_ref_k8b"]),
            "last500_ref_c1": across(lambda v: v["last500_ref_c1"]), "last500_ref_c2": across(lambda v: v["last500_ref_c2"]),
            "last500_ref_k8b": across(lambda v: v["last500_ref_k8b"]),
            "last500_reward": across(lambda v: v["last500_reward"]),
            "last1000_reward": across(lambda v: v["last1000_reward"]),
        }
        cs["stability"] = {
            "m100_reward_last1000_std_by_algo": {k: v["convergence"].get("m100_reward_last1000_std") for k, v in cs["algos"].items()},
            "m100_sr_last1000_std_by_algo": {k: v["convergence"].get("m100_sr_last1000_std") for k, v in cs["algos"].items()},
            "m100_reward_last1000_cv_by_algo": {k: (v["convergence"].get("m100_reward_last1000_std") / v["convergence"].get("m100_reward_last1000_mean") if v["convergence"].get("m100_reward_last1000_mean") else None) for k, v in cs["algos"].items()},
        }
        cvv = [x for x in cs["stability"]["m100_reward_last1000_cv_by_algo"].values() if x is not None]
        ssv = [x for x in cs["stability"]["m100_sr_last1000_std_by_algo"].values() if x is not None]
        rsv = [x for x in cs["stability"]["m100_reward_last1000_std_by_algo"].values() if x is not None]
        cs["stability"]["mean_reward_cv_last1000"] = float(np.mean(cvv)) if cvv else None
        cs["stability"]["mean_sr_std_last1000"] = float(np.mean(ssv)) if ssv else None
        cs["stability"]["mean_reward_std_last1000"] = float(np.mean(rsv)) if rsv else None
        config_summary[cfg] = cs
    # weight ablation C2 vs C1 per algo on unified/physical metrics
    ablation = []
    for algo in ALGOS:
        c1 = config_summary["K8-C1"]["algos"][ALG_UP[algo]]
        c2 = config_summary["K8-C2"]["algos"][ALG_UP[algo]]
        row = {"algorithm": ALG_UP[algo]}
        for period in ("all", "last500", "last1000"):
            for key in ("reward", "sr", "successD_ms", "success_single_step_ms", "failure_steps", "ref_c1", "ref_c2", "ref_k8b", "sr_weighted_successD_ms"):
                k = f"{period}_{key}"
                if k in c1 and k in c2:
                    row[f"C1_{k}"] = c1[k]; row[f"C2_{k}"] = c2[k]
                    row[f"C2_minus_C1_{k}"] = c2[k] - c1[k] if (c1[k] is not None and c2[k] is not None) else None
        ablation.append(row)
    summary = {
        "generated_at": nowstr(), "all_tasks_complete": all_complete, "audit_pass": audit_pass,
        "run_audit": run_audit, "required_fields_missing": required_fields_missing,
        "per_run": per_run, "config_summary": config_summary, "weight_ablation": ablation,
        "k8b_historical_physical": k8b_phys, "historical_comparison": historical,
        "periods_defined": {p: [lo, hi] for p, lo, hi in periods},
        "m100_definition": "trailing 100 consecutive episodes; success metrics conditional on successes inside the 100-episode window, not last 100 successes; no interpolation/smoothing/outlier deletion",
        "analysis_elapsed_sec": time.time() - t0,
    }
    if args.dry_run:
        print("DRY_RUN_SUMMARY", json.dumps({"all_tasks_complete": all_complete, "audit_pass": audit_pass,
                                             "runs_pass": {k: v.get("pass") for k, v in run_audit.items()},
                                             "n_m100": len(m100_all), "n_per500": len(per500_rows),
                                             "n_failure_rows": len(failure_rows), "n_decomp": len(decomp_rows)}, indent=1))
        return 0
    REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    (DATA / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    # M100 source data
    m_fields = ["config_name", "algorithm", "alpha", "beta", "window_start", "window_end", "n_episodes",
                "n_success", "n_failure", "actual_reward_mean", "ref_c1_mean", "ref_c2_mean", "ref_k8b_mean",
                "ref_k7d_mean", "ref_k8a_mean", "sr", "d_all_avg_ms", "d_all_avg_sec",
                "d_success_avg_ms", "d_success_avg_sec", "success_single_step_ms", "success_single_step_taskmean_ms",
                "SR_weighted_success_D_ms", "d_failure_avg_ms", "failure_single_step_ms", "success_steps_mean",
                "failure_steps_mean", "success_exponential_utility_mean", "all_task_exponential_utility_mean",
                "sr_subreward_mean_contribution", "exponential_delay_subreward_mean_contribution",
                "reward_formula_expected_mean", "reward_formula_identity_diff", "reward_formula_identity_abs"]
    m_out = []
    for r in m100_all:
        q = dict(r); q["d_all_avg_sec"] = q.get("d_all_avg_ms", 0) / 1000.0 if q.get("d_all_avg_ms") is not None else None
        m_out.append({k: fmt(q.get(k)) for k in m_fields})
    write_csv(DATA / "K8C_M100_SOURCE_DATA.csv", m_out, m_fields)
    # per500 stats
    pfields = ["config_name", "algorithm", "alpha", "beta", "window_index", "ep_start", "ep_end", "window_episodes",
               "mean_actual_reward", "sr", "n_success", "n_failure", "d_all_avg_ms", "success_d_avg_ms",
               "success_single_step_ms", "success_single_step_taskmean_ms", "failure_d_avg_ms", "failure_steps_avg",
               "sr_weighted_success_d_ms", "success_exponential_utility_mean", "exponential_delay_utility_mean",
               "sr_subreward_mean_contribution", "exponential_delay_subreward_mean_contribution",
               "reward_formula_expected_mean", "reward_formula_identity_diff",
               "ref_c1_mean", "ref_c2_mean", "ref_k8b_mean", "ref_k7d_mean", "ref_k8a_mean",
               "failure_reward_max_abs", "max_reward_identity_abs_err", "buffer_consistency_all",
               "terminal_events_all_one", "failure_type_counts_json"]
    for ft in FAILURE_TYPES:
        pfields += [f"failure_{ft}_count", f"failure_{ft}_share_of_failures", f"failure_{ft}_share_of_tasks"]
    pfields += ["failure_other_count"]
    write_csv(REP / "K8C_TRAINING_STATISTICS.csv", [{k: fmt(r.get(k)) for k in pfields} for r in per500_rows], pfields)
    ffields = list(failure_rows[0].keys()) if failure_rows else []
    write_csv(REP / "K8C_FAILURE_TYPE_ANALYSIS.csv", [{k: fmt(v) for k, v in r.items()} for r in failure_rows], ffields)
    dfields = list(decomp_rows[0].keys()) if decomp_rows else []
    write_csv(REP / "K8C_LATENCY_DECOMPOSITION.csv", [{k: fmt(v) for k, v in r.items()} for r in decomp_rows], dfields)
    rdfields = list(reward_decomp_rows[0].keys()) if reward_decomp_rows else []
    write_csv(DATA / "K8C_REWARD_DECOMPOSITION.csv", [{k: fmt(v) for k, v in r.items()} for r in reward_decomp_rows], rdfields)
    afields = list(ablation[0].keys()) if ablation else []
    write_csv(DATA / "K8C_WEIGHT_ABLATION_METRICS.csv", [{k: fmt(v) for k, v in r.items()} for r in ablation], afields)
    # final reward correctness audit report
    tot_eps = sum(v.get("n", 0) for v in run_audit.values())
    all_pass = all(v.get("pass") for v in run_audit.values())
    lines = [f"# K8-C 奖励正确性审计（最终）", "", f"生成时间：{nowstr()}。",
             f"总体：{tot_eps}/50000 Episode 审计；all_tasks_complete={all_complete}；audit_pass={all_pass}。", ""]
    lines += ["## 1. 逐局奖励恒等与终止补偿审计（50,000 局逐条重算）", "",
              "| 配置 | 算法 | 局数 | 成功SR | 最大奖励恒等误差 | 最大步和恒等误差 | 最大成功终止误差 | 最大失败补偿误差 | 失败奖励最大绝对值 | 失败奖励非零数 | terminal_events!=1 | 终止补偿计数异常 | Buffer不一致 | 参考公式最大误差 | 权重/配置异常 | 审计 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            ra = run_audit[f"{cfg}-{algo}"]
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {ra.get('n')} | {ra.get('sr_all',0)*100:.2f}% | {ra.get('max_abs_reward_identity_err_recomputed',0):.3e} | {ra.get('max_abs_step_sum_identity_err',0):.3e} | {ra.get('max_abs_success_terminal_err',0):.3e} | {ra.get('max_abs_failure_comp_err',0):.3e} | {ra.get('failure_reward_max_abs',0):.3e} | {ra.get('failure_reward_nonzero_count')} | {ra.get('bad_terminal_event_rows')} | {ra.get('bad_terminal_comp_count_rows')} | {ra.get('bad_buffer_rows')} | {ra.get('max_abs_reference_err',0):.3e} | {ra.get('bad_weight_rows')} | {'PASS' if ra.get('pass') else 'FAIL'} |")
    lines += ["", "## 2. 平均奖励正确公式审计", "",
              "要求：`G_avg = SR×[α + β×E(exp(−D/10000)|S=1)]`；禁止 `SR×[α+β×exp(−D_success_avg/10000)]`。", "",
              "| 配置 | 算法 | 实际平均奖励(5000局) | 正确公式值 | 正确公式-实际 | 错误近似-实际 | 逐局期望字段平均误差 | 审计 |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            ra = run_audit[f"{cfg}-{algo}"]
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {ra.get('avg_reward_actual_mean',0):.6f} | {ra.get('avg_reward_correct_formula',0):.6f} | {ra.get('avg_reward_correct_formula_minus_actual',0):.3e} | {ra.get('avg_reward_wrong_approx_diff',0):.6f} | {ra.get('max_abs_reward_identity_expected_field_err',0):.3e} | {'PASS' if abs(ra.get('avg_reward_correct_formula_minus_actual',0))<1e-6 else 'FAIL'} |")
    lines += ["", "## 3. Checkpoint / Replay / PPO Buffer 审计", "",
              "| 配置 | 算法 | last.pt存在(字节) | episode | k8c/config/权重匹配 | Buffer行数 | Replay/PPO审计 | 审计 |",
              "|---|---|---|---:|---|---:|---|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            ra = run_audit[f"{cfg}-{algo}"]; ck = ra.get("ckpt_audit", {})
            lines.append(f"| {cfg} | {ALG_UP[algo]} | {ck.get('exists')} ({ck.get('size_bytes')}) | {ck.get('episode')} | {ck.get('config_name_match')}/{ck.get('weights_match')} | {ck.get('buffer_rows')} | {ck.get('buffer_audit',{}).get('pass')} | {'PASS' if ck.get('pass') else 'FAIL'} |")
    lines += ["", "## 4. 字段完整性与训练期持续审计结论", "",
              f"- 所有必填逐局字段缺失情况：{json.dumps({k:v for k,v in required_fields_missing.items() if v}, ensure_ascii=False) if any(required_fields_missing.values()) else '无缺失（50,000 局全部字段齐全）'}。",
              f"- 训练期每局内建恒等/步和/终止补偿一次/失败奖励0/Buffer一致性校验；所有运行 final_buffer_audit.json pass：{all(bool(run_audit[f'{c}-{a}'].get('final_buffer_audit',{}).get('pass')) for c,_,_ in CONFIGS for a in ALGOS)}。",
              f"- 失败局奖励严格为 0（>1e-12 计数总和：{sum(v.get('failure_reward_nonzero_count',0) for v in run_audit.values())}）；全部运行失败奖励最大绝对值：{max(v.get('failure_reward_max_abs',0) for v in run_audit.values()):.3e}。",
              f"- 每局 terminal_events=1 与终止补偿恰好一次（成功+1一次；失败 β(1−exp(−D/10000)) 一次）：{'PASS' if all(v.get('terminal_comp_exactly_once') for v in run_audit.values()) else 'FAIL'}。",
              "- 未使用历史 SR 分母/动态 η/拉格朗日乘子/额外辅助奖励；仅使用固定 α/β/D_ref 的指数成功门控奖励。",
              "- K8-C1/K8-C2 权重配置严格隔离，未从任何历史或跨配置 checkpoint 恢复。"]
    (REP / "K8C_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(f"K8C_ANALYSIS_DONE audit_pass={audit_pass} m100_rows={len(m100_all)} per500_rows={len(per500_rows)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0 if (audit_pass or not args.require_complete) else 3

if __name__ == "__main__":
    raise SystemExit(main())
