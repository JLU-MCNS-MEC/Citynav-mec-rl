#!/usr/bin/env python3
"""K8-B training analysis: metrics, M100 source data, K6-B/K7-D/K8-A unified
comparison, fast-failure diagnostics, exact latency decomposition, paired
training diagnostics, correctness audit and training reports."""
from __future__ import annotations
import argparse, csv, itertools, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K8B = HERE.parent
P9K = HERE.parents[1]
REP = K8B / "reports"; DATA = K8B / "data"; FIG = K8B / "figures"
for d in (REP, DATA, FIG): d.mkdir(parents=True, exist_ok=True)
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
K7DROOT = Path("/data/citynav_mec/runs/p9_k/k7d")
K8AROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
K6ROOT = Path("/data/citynav_mec/runs/p9_k")
ALGOS = ["dqn", "sac", "td3"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3"}
U = 80000.0
FIXED_ETA = 25000.0
WINDOWS = [("E1_500", 1, 500), ("E501_1000", 501, 1000), ("E1001_1500", 1001, 1500),
           ("E1501_2000", 1501, 2000), ("E2001_2500", 2001, 2500),
           ("E2501_3000", 2501, 3000), ("E3001_3500", 3001, 3500),
           ("E3501_4000", 3501, 4000), ("E4001_4500", 4001, 4500),
           ("E4501_5000", 4501, 5000), ("ALL_5000", 1, 5000)]
FIRST = "E1_500"; LAST = "E4501_5000"; ALLW = "ALL_5000"
FAILURE_TYPES = ["premature_stop", "out_of_bounds", "step_cap", "collision",
                 "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action"]

def nowstr(): return time.strftime("%Y-%m-%d %H:%M:%S")
def fmt(x, nd=6):
    if x is None: return ""
    if isinstance(x, (np.integer, int)): return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd) if math.isfinite(float(x)) else ""
    return x
def write_csv(path, rows, fields=None):
    if not rows:
        Path(path).write_text(""); return
    if fields is None: fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)
def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def ref_k7d(s, d): return 0.3 * (1.0 if s else 0.0) + 0.7 * (1.0 - float(d) / U)
def ref_k8a(s, d): return (FIXED_ETA * (1.0 if s else 0.0) - float(d)) / U
def ref_k8b(s, d): return (1.0 - float(d) / U) if s else 0.0

def hist_path(exp, algo):
    if exp == "K8-B": return RUNROOT / f"D_{algo}/history.jsonl"
    if exp == "K7-D": return K7DROOT / f"D_{algo}/history.jsonl"
    if exp == "K8-A": return K8AROOT / f"D_{algo}/history.jsonl"
    if exp == "K6-B":
        if algo == "td3": return K6ROOT / "k6_ext/B_td3/history.jsonl"
        return K6ROOT / f"k6/B_{algo}/history.jsonl"
    raise ValueError(exp)

def load_hist(exp, algo):
    p = hist_path(exp, algo)
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if not ln.strip(): continue
            r = json.loads(ln); s = bool(r.get("success"))
            d = float(r["d_sum_ms"]); sc = max(int(r.get("service_count", 1)), 1)
            r["success"] = s; r["d_sum_ms"] = d; r["steps"] = int(r["steps"]); r["service_count"] = sc
            r["failure"] = str(r.get("failure", "success" if s else "unknown"))
            r["_ref_k7d"] = ref_k7d(s, d); r["_ref_k8a"] = ref_k8a(s, d); r["_ref_k8b"] = ref_k8b(s, d)
            r["_task_key"] = int(r.get("task_index", -1))
            r["_episode"] = int(r["episode"])
            rows.append(r)
    rows.sort(key=lambda x: x["_episode"])
    return rows

def agg(rows):
    if not rows: return None
    n = len(rows); succ = [r for r in rows if r["success"]]; fail = [r for r in rows if not r["success"]]
    ns, nf = len(succ), len(fail); sr = ns / n
    D = np.asarray([r["d_sum_ms"] for r in rows], float)
    sc = np.asarray([r["service_count"] for r in rows], float)
    st = np.asarray([r["steps"] for r in rows], float)
    k7 = np.mean([r["_ref_k7d"] for r in rows]); k8a = np.mean([r["_ref_k8a"] for r in rows]); k8b = np.mean([r["_ref_k8b"] for r in rows])
    out = {
        "n": n, "n_success": ns, "n_failure": nf, "SR": sr,
        "k8b_reward_mean": float(k8b), "k7d_ref_mean": float(k7),
        "k8a_ref_mean": float(k8a), "k8b_ref_mean": float(k8b),
        "D_all_avg_ms": float(D.mean()),
        "single_step_all_ratio_ms": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
        "single_step_all_taskmean_ms": float(np.mean(D / np.maximum(sc, 1.0))),
        "success_D_avg_ms": None, "success_steps_mean": None, "success_service_count_mean": None,
        "success_single_step_ratio_ms": None, "success_single_step_taskmean_ms": None,
        "SR_weighted_success_D_ms": None, "joint_utility": 0.0,
        "failure_D_avg_ms": None, "failure_steps_mean": None, "failure_steps_median": None,
        "failure_steps_q10": None, "failure_steps_q25": None, "failure_steps_q75": None,
        "failure_steps_q90": None, "failure_service_count_mean": None,
        "failure_single_step_ratio_ms": None, "failure_single_step_taskmean_ms": None,
        "D_all_over_SR_ms": (float(D.mean()) / sr if sr > 0 else None),
        "success_terminal_reward_mean": None, "failure_terminal_compensation_mean": None,
    }
    if succ:
        Ds = np.asarray([r["d_sum_ms"] for r in succ], float)
        scs = np.asarray([r["service_count"] for r in succ], float)
        sts = np.asarray([r["steps"] for r in succ], float)
        out.update({
            "success_D_avg_ms": float(Ds.mean()),
            "success_steps_mean": float(sts.mean()),
            "success_service_count_mean": float(scs.mean()),
            "success_single_step_ratio_ms": float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None,
            "success_single_step_taskmean_ms": float(np.mean(Ds / np.maximum(scs, 1.0))),
            "SR_weighted_success_D_ms": float(Ds.mean() / sr) if sr > 0 else None,
            "joint_utility": float(sr * (1.0 - Ds.mean() / U)),
            "success_terminal_reward_mean": float(np.mean([1.0 if r["success"] else 0.0 for r in succ])),
        })
    if fail:
        Df = np.asarray([r["d_sum_ms"] for r in fail], float)
        scf = np.asarray([r["service_count"] for r in fail], float)
        stf = np.asarray([r["steps"] for r in fail], float)
        out.update({
            "failure_D_avg_ms": float(Df.mean()),
            "failure_steps_mean": float(stf.mean()),
            "failure_steps_median": float(np.median(stf)),
            "failure_steps_q10": float(np.percentile(stf, 10)),
            "failure_steps_q25": float(np.percentile(stf, 25)),
            "failure_steps_q75": float(np.percentile(stf, 75)),
            "failure_steps_q90": float(np.percentile(stf, 90)),
            "failure_service_count_mean": float(scf.mean()),
            "failure_single_step_ratio_ms": float(Df.sum() / scf.sum()) if scf.sum() > 0 else None,
            "failure_single_step_taskmean_ms": float(np.mean(Df / np.maximum(scf, 1.0))),
            "failure_terminal_compensation_mean": float(np.mean([r["d_sum_ms"] / U for r in fail])),
        })
    out["joint_utility_minus_reward"] = out["joint_utility"] - out["k8b_reward_mean"] if sr > 0 else (0.0 - out["k8b_reward_mean"])
    out["joint_utility_identity_abs"] = abs(out["joint_utility"] - out["k8b_reward_mean"])
    fc = Counter(r["failure"] for r in fail)
    out["_failure_counts"] = dict(fc)
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_share_of_failures"] = (fc.get(ft, 0) / nf if nf else None)
        out[f"failure_{ft}_rate_of_tasks"] = (fc.get(ft, 0) / n if n else None)
    return out

def block_row(exp, a, wname, lo, hi, rows):
    sub = [r for r in rows if lo <= r["_episode"] <= hi]
    if not sub: return None
    s = agg(sub)
    rec = {"experiment": exp, "algo": ALG_UP[a], "window": wname,
           "ep_start": lo, "ep_end": hi}
    for k, v in s.items():
        if k == "_failure_counts": continue
        rec[k] = fmt(v, 9 if "identity" in k else 6)
    rec["failure_type_counts_json"] = json.dumps(dict(sorted(s["_failure_counts"].items())))
    return rec

def m100_rows(rows, exp, a, window=100):
    n = len(rows)
    if n < window: return []
    S = np.asarray([1.0 if r["success"] else 0.0 for r in rows], np.float64)
    D = np.asarray([r["d_sum_ms"] for r in rows], np.float64)
    sc = np.asarray([r["service_count"] for r in rows], np.float64)
    st = np.asarray([r["steps"] for r in rows], np.float64)
    rw = np.asarray([r["_ref_k8b"] for r in rows], np.float64)
    k7 = np.asarray([r["_ref_k7d"] for r in rows], np.float64)
    k8 = np.asarray([r["_ref_k8a"] for r in rows], np.float64)
    def ps(x): return np.concatenate([[0.0], np.cumsum(x)])
    pS, pD, pK7, pK8, pRW = map(ps, (S, D, k7, k8, rw))
    out = []
    for end in range(window, n + 1):
        a0, b0 = end - window, end
        sl = slice(a0, b0)
        Sl = S[sl]; Dl = D[sl]; scl = sc[sl]; stl = st[sl]
        ns = float(Sl.sum()); nf = window - ns; sr = ns / window
        sumD = float(Dl.sum()); d_avg = sumD / window
        succ = Sl > 0.5
        D_s = Dl[succ]; sc_s = scl[succ]; st_s = stl[succ]
        D_f = Dl[~succ]; sc_f = scl[~succ]; st_f = stl[~succ]
        sD = float(D_s.mean()) if len(D_s) else None
        sSS = float(D_s.sum() / sc_s.sum()) if len(D_s) and sc_s.sum() > 0 else None
        fD = float(D_f.mean()) if len(D_f) else None
        fSS = float(D_f.sum() / sc_f.sum()) if len(D_f) and sc_f.sum() > 0 else None
        s_steps = float(st_s.mean()) if len(st_s) else None
        f_steps = float(st_f.mean()) if len(st_f) else None
        rec = {
            "experiment": exp, "algo": ALG_UP[a],
            "window_start": a0 + 1, "window_end": end, "n_episodes": window,
            "n_success": int(round(ns)), "n_failure": int(round(nf)),
            "reward_k8b_mean": float((pRW[b0] - pRW[a0]) / window),
            "ref_k7d_mean": float((pK7[b0] - pK7[a0]) / window),
            "ref_k8a_mean": float((pK8[b0] - pK8[a0]) / window),
            "sr": float(sr),
            "d_success_avg_ms": sD,
            "success_single_step_ratio_ms": sSS,
            "sr_weighted_success_D_ms": (sD / sr if (sD is not None and sr > 0) else None),
            "joint_utility": (float(sr * (1.0 - sD / U)) if sD is not None else 0.0),
            "d_all_avg_ms": float(d_avg),
            "d_failure_avg_ms": fD,
            "failure_single_step_ratio_ms": fSS,
            "success_steps_mean": s_steps,
            "failure_steps_mean": f_steps,
            "d_all_over_SR_ms": (d_avg / sr if sr > 0 else None),
        }
        out.append(rec)
    return out

def shapley_generic(f, early, late, names):
    n = len(names); contrib = {k: 0.0 for k in names}
    for perm in itertools.permutations(names):
        cur = dict(early)
        for k in perm:
            nxt = dict(cur); nxt[k] = late[k]
            contrib[k] += f(nxt) - f(cur); cur = nxt
    fact = math.factorial(n)
    return {k: v / fact for k, v in contrib.items()}

def decompose_pair(es, ls):
    if any(v is None for v in (es["SR"], es["success_D_avg_ms"], es["failure_D_avg_ms"],
                               ls["SR"], ls["success_D_avg_ms"], ls["failure_D_avg_ms"])):
        return None
    e = {"SR": es["SR"], "Ds": es["success_D_avg_ms"], "Df": es["failure_D_avg_ms"]}
    l = {"SR": ls["SR"], "Ds": ls["success_D_avg_ms"], "Df": ls["failure_D_avg_ms"]}
    def f3(v): return v["SR"] * v["Ds"] + (1.0 - v["SR"]) * v["Df"]
    c3 = shapley_generic(f3, e, l, ["SR", "Ds", "Df"])
    delta = f3(l) - f3(e)
    Ns0, Ls0 = es["success_service_count_mean"], es["success_single_step_ratio_ms"]
    Ns1, Ls1 = ls["success_service_count_mean"], ls["success_single_step_ratio_ms"]
    Nf0, Lf0 = es["failure_service_count_mean"], es["failure_single_step_ratio_ms"]
    Nf1, Lf1 = ls["failure_service_count_mean"], ls["failure_single_step_ratio_ms"]
    def prod2(n0, l0, n1, l1):
        cn = 0.5 * (l1 + l0) * (n1 - n0); cl = 0.5 * (n1 + n0) * (l1 - l0)
        tot = n1 * l1 - n0 * l0
        return cn, cl, tot, cn + cl - tot, n1 * l1 - (n1 * l1)  # last unused
    cNs, cLs, dDs, diff_s, _ = prod2(Ns0, Ls0, Ns1, Ls1)
    cNf, cLf, dDf, diff_f, _ = prod2(Nf0, Lf0, Nf1, Lf1)
    e5 = {"SR": e["SR"], "Ns": Ns0, "Ls": Ls0, "Nf": Nf0, "Lf": Lf0}
    l5 = {"SR": l["SR"], "Ns": Ns1, "Ls": Ls1, "Nf": Nf1, "Lf": Lf1}
    def f5(v): return v["SR"] * v["Ns"] * v["Ls"] + (1.0 - v["SR"]) * v["Nf"] * v["Lf"]
    c5 = shapley_generic(f5, e5, l5, ["SR", "Ns", "Ls", "Nf", "Lf"])
    delta5 = f5(l5) - f5(e5)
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

def failure_type_rows(rows, exp, a, period, lo, hi):
    sub = [r for r in rows if lo <= r["_episode"] <= hi]
    if not sub: return []
    fails = [r for r in sub if not r["success"]]; n = len(sub); nf = len(fails)
    types = list(FAILURE_TYPES) + [f for f in sorted({r["failure"] for r in fails}) if f not in FAILURE_TYPES]
    out = []
    for ft in types + ["ALL_FAILURES"]:
        rs = fails if ft == "ALL_FAILURES" else [r for r in fails if r["failure"] == ft]
        D = np.asarray([r["d_sum_ms"] for r in rs], float) if rs else np.asarray([])
        sc = np.asarray([r["service_count"] for r in rs], float) if rs else np.asarray([])
        st = np.asarray([r["steps"] for r in rs], float) if rs else np.asarray([])
        out.append({
            "experiment": exp, "algo": ALG_UP[a], "period": period, "ep_start": lo, "ep_end": hi,
            "failure_type": ft, "n_type": len(rs), "n_all": n, "n_fail_total": nf,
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
            "mean_k8b_ref_reward": (float(np.mean([r["_ref_k8b"] for r in rs])) if rs else None),
            "mean_k7d_ref_reward": (float(np.mean([r["_ref_k7d"] for r in rs])) if rs else None),
            "mean_k8a_ref_reward": (float(np.mean([r["_ref_k8a"] for r in rs])) if rs else None),
        })
    return out

def paired_training(hist_all):
    """Exploratory training-time pairing by exact episode index (same task order
    and seed; verify task_index matches). Not a frozen-policy closed-loop test."""
    out = []
    for exp_ref in ("K7-D", "K8-A"):
        for a in ALGOS:
            hb = {r["_episode"]: r for r in hist_all["K8-B"][a]}
            hr = {r["_episode"]: r for r in hist_all[exp_ref][a]}
            common = sorted(set(hb) & set(hr))
            match_ok = all(hb[e]["_task_key"] == hr[e]["_task_key"] for e in common)
            for period, lo, hi in (("first_500", 1, min(500, max(common) if common else 500)),
                                   ("last_500", 4501, 5000), ("all_available", 1, 10000)):
                eps = [e for e in common if lo <= e <= hi]
                if not eps: continue
                cats = {"both_success": [], "both_fail": [],
                        "k8b_success_ref_fail": [], "k8b_fail_ref_success": []}
                for e in eps:
                    sb = hb[e]["success"]; sr = hr[e]["success"]
                    cat = "both_success" if (sb and sr) else ("both_fail" if (not sb and not sr) else
                          ("k8b_success_ref_fail" if sb else "k8b_fail_ref_success"))
                    cats[cat].append((e, hb[e], hr[e]))
                for level in ("occurrence", "task_level"):
                    if level == "task_level":
                        for cat in list(cats.keys()):
                            if cat != "both_success": continue
                            # aggregate per task_index across period occurrences
                            bt = {}
                            for e, rb, rr in cats[cat]:
                                bt.setdefault(rb["_task_key"], []).append((rb, rr))
                            cats_l = [(k, {"d_sum_ms": float(np.mean([x[0]["d_sum_ms"] for x in v])),
                                           "service_count": float(np.mean([x[0]["service_count"] for x in v])),
                                           "steps": float(np.mean([x[0]["steps"] for x in v])),
                                           "success": True, "_ref_k8b": float(np.mean([x[0]["_ref_k8b"] for x in v]))},
                                          {"d_sum_ms": float(np.mean([x[1]["d_sum_ms"] for x in v])),
                                           "service_count": float(np.mean([x[1]["service_count"] for x in v])),
                                           "steps": float(np.mean([x[1]["steps"] for x in v])),
                                           "success": True, "_ref_k8b": float(np.mean([x[1]["_ref_k8b"] for x in v]))})
                                          for k, v in bt.items()]
                            if cats_l:
                                A = [x[1] for x in cats_l]; B = [x[2] for x in cats_l]
                                def ratio(rs): return sum(r["d_sum_ms"] for r in rs) / sum(r["service_count"] for r in rs) if sum(r["service_count"] for r in rs) > 0 else None
                                out.append({
                                    "pair": f"K8-B_vs_{exp_ref}", "algo": ALG_UP[a], "period": period,
                                    "level": "task_level_unique_tasks", "category": "both_success",
                                    "n_tasks": len(A), "n_occurrences_used": len(cats[cat]),
                                    "task_index_match_verified": match_ok,
                                    "k8b_mean_D_ms": float(np.mean([r["d_sum_ms"] for r in A])),
                                    "ref_mean_D_ms": float(np.mean([r["d_sum_ms"] for r in B])),
                                    "delta_D_ms": float(np.mean([a_["d_sum_ms"] - b_["d_sum_ms"] for a_, b_ in zip(A, B)])),
                                    "k8b_single_step_ratio_ms": ratio(A), "ref_single_step_ratio_ms": ratio(B),
                                    "delta_single_step_ratio_ms": (ratio(A) - ratio(B)) if ratio(A) is not None and ratio(B) is not None else None,
                                    "k8b_steps_mean": float(np.mean([r["steps"] for r in A])),
                                    "ref_steps_mean": float(np.mean([r["steps"] for r in B])),
                                    "delta_steps": float(np.mean([a_["steps"] - b_["steps"] for a_, b_ in zip(A, B)])),
                                    "k8b_joint_utility_mean": float(np.mean([r["_ref_k8b"] for r in A])),
                                    "ref_joint_utility_mean": float(np.mean([r["_ref_k8b"] for r in B])),
                                    "delta_joint_utility": float(np.mean([a_["_ref_k8b"] - b_["_ref_k8b"] for a_, b_ in zip(A, B)])),
                                    "limitation": "training trajectories under exploration; task index matched across same task order; not frozen-policy formal closed-loop evaluation",
                                })
                        continue
                    for cat, items in cats.items():
                        if not items: continue
                        A = [x[1] for x in items]; B = [x[2] for x in items]
                        def ratio(rs): return sum(r["d_sum_ms"] for r in rs) / sum(r["service_count"] for r in rs) if sum(r["service_count"] for r in rs) > 0 else None
                        out.append({
                            "pair": f"K8-B_vs_{exp_ref}", "algo": ALG_UP[a], "period": period,
                            "level": "episode_occurrence", "category": cat,
                            "n_tasks": len(A), "n_occurrences_used": len(A),
                            "task_index_match_verified": match_ok,
                            "k8b_mean_D_ms": float(np.mean([r["d_sum_ms"] for r in A])),
                            "ref_mean_D_ms": float(np.mean([r["d_sum_ms"] for r in B])),
                            "delta_D_ms": float(np.mean([a_["d_sum_ms"] - b_["d_sum_ms"] for a_, b_ in zip(A, B)])),
                            "k8b_single_step_ratio_ms": ratio(A), "ref_single_step_ratio_ms": ratio(B),
                            "delta_single_step_ratio_ms": (ratio(A) - ratio(B)) if ratio(A) is not None and ratio(B) is not None else None,
                            "k8b_steps_mean": float(np.mean([r["steps"] for r in A])),
                            "ref_steps_mean": float(np.mean([r["steps"] for r in B])),
                            "delta_steps": float(np.mean([a_["steps"] - b_["steps"] for a_, b_ in zip(A, B)])),
                            "k8b_joint_utility_mean": float(np.mean([r["_ref_k8b"] for r in A])),
                            "ref_joint_utility_mean": float(np.mean([r["_ref_k8b"] for r in B])),
                            "delta_joint_utility": float(np.mean([a_["_ref_k8b"] - b_["_ref_k8b"] for a_, b_ in zip(A, B)])),
                            "limitation": "training trajectories under exploration; paired by exact episode index/task order; not frozen-policy formal closed-loop evaluation",
                        })
    return out

def ckpt_replay_audit(a):
    import torch
    p = RUNROOT / f"D_{a}/stage_5000.pt"
    if not p.exists(): return {"exists": False, "pass": False, "note": "missing stage_5000.pt"}
    ck = torch.load(p, map_location="cpu", weights_only=False)
    rp = ck.get("replay") or {}
    n = int(rp.get("size", 0))
    if n == 0:
        return {"exists": True, "pass": False, "sha256": sha(p), "note": "empty replay"}
    delay = np.asarray(rp["delay_ms"][:n], float); rl = np.asarray(rp["r_latency"][:n], float)
    tc = np.asarray(rp["terminal_comp"][:n], float); rw = np.asarray(rp["reward"][:n], float)
    d = np.asarray(rp["d"][:n], float); st = np.asarray(rp["success_term"][:n], float)
    dcum = np.asarray(rp["d_cum_ms"][:n], float)
    max_id = float(np.max(np.abs(rw - (rl + tc))))
    max_lat = float(np.max(np.abs(rl + delay / U)))
    nonterm_tc = int(np.sum((d < 0.5) & (tc != 0)))
    nonterm_succ = int(np.sum((d < 0.5) & (st != 0)))
    fail_mask = (d > 0.5) & (st < 0.5)
    bad_fail = int(np.sum(np.abs(tc[fail_mask] - dcum[fail_mask] / U) > 1e-6)) if fail_mask.any() else 0
    succ_mask = (d > 0.5) & (st > 0.5)
    bad_succ = int(np.sum(np.abs(tc[succ_mask] - 1.0) > 1e-7)) if succ_mask.any() else 0
    finite = bool(np.all(np.isfinite(delay)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)) and np.all(np.isfinite(rw)))
    ok = bool(ck.get("k8b") and ck.get("algorithm") == a and int(ck.get("episode", -1)) == 5000
              and abs(float(ck.get("d_upper_ms", 0)) - U) < 1e-9 and n > 0 and max_id <= 1e-6
              and max_lat <= 1e-6 and nonterm_tc == 0 and nonterm_succ == 0 and bad_fail == 0 and bad_succ == 0 and finite)
    return {"exists": True, "pass": ok, "sha256": sha(p), "size": n,
            "max_abs_reward_identity_diff": max_id, "max_abs_latency_identity_diff": max_lat,
            "nonterminal_comp_nonzero": nonterm_tc, "nonterminal_success_nonzero": nonterm_succ,
            "bad_failure_comp_vs_dcum": bad_fail, "bad_success_comp": bad_succ,
            "terminal_failure_rows": int(fail_mask.sum()), "terminal_success_rows": int(succ_mask.sum()),
            "terminal_failure_rows_with_compensation": int(np.sum(fail_mask & (tc > 0))),
            "finite": finite}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    exps = ["K6-B", "K7-D", "K8-A", "K8-B"]
    hist = {exp: {a: load_hist(exp, a) for a in ALGOS} for exp in exps}
    complete = {a: (len(hist["K8-B"][a]) == 5000 and (RUNROOT / f"D_{a}/DONE").exists()) for a in ALGOS}
    if args.require_complete and not all(complete.values()):
        print("WAIT incomplete", {a: len(hist["K8-B"][a]) for a in ALGOS}); return 2
    # stats/comparison CSV
    k8b_stats = []; all_stats = []
    for exp in exps:
        for a in ALGOS:
            rows = hist[exp][a]
            for wname, lo, hi in WINDOWS:
                r = block_row(exp, a, wname, lo, hi, rows)
                if r:
                    all_stats.append(r)
                    if exp == "K8-B": k8b_stats.append(r)
    if k8b_stats:
        write_csv(REP / "K8B_TRAINING_STATISTICS.csv", k8b_stats, list(k8b_stats[0].keys()))
    if all_stats:
        write_csv(DATA / "K8B_K6B_K7D_K8A_COMPARISON.csv", all_stats, list(all_stats[0].keys()))
    # M100 source data all experiments
    mrows = []
    for exp in exps:
        for a in ALGOS:
            mrows.extend(m100_rows(hist[exp][a], exp, a))
    if mrows: write_csv(DATA / "K8B_M100_SOURCE_DATA.csv", mrows, list(mrows[0].keys()))
    # failure type analysis rows
    ft_rows = []
    for exp in ["K7-D", "K8-A", "K8-B"]:
        for a in ALGOS:
            ft_rows.extend(failure_type_rows(hist[exp][a], exp, a, "first_500", 1, 500))
            ft_rows.extend(failure_type_rows(hist[exp][a], exp, a, "last_500", 4501, 5000))
    if ft_rows: write_csv(REP / "K8B_FAILURE_TYPE_ANALYSIS.csv", ft_rows, list(ft_rows[0].keys()))
    # decomposition rows
    dec = []
    for exp in ["K7-D", "K8-A", "K8-B"]:
        for a in ALGOS:
            er = [r for r in hist[exp][a] if 1 <= r["_episode"] <= 500]
            lr = [r for r in hist[exp][a] if 4501 <= r["_episode"] <= 5000]
            if len(er) < 500 or len(lr) < 500: continue
            es, ls = agg(er), agg(lr); d = decompose_pair(es, ls)
            if d is None: continue
            rec = {"experiment": exp, "algo": ALG_UP[a], "early_window": "E1_500", "late_window": "E4501_5000"}
            for k, v in d.items(): rec[k] = fmt(v, 9)
            dec.append(rec)
    if dec: write_csv(REP / "K8B_LATENCY_DECOMPOSITION.csv", dec, list(dec[0].keys()))
    # paired training diagnostics
    paired = paired_training(hist)
    if paired: write_csv(DATA / "K8B_TRAINING_PAIRED_DIAGNOSTICS.csv", paired, list(paired[0].keys()))
    # correctness audit final
    aud_pass = True; train_audit = {}; rec_rows = []; core_fields = ["episode","task_id","success","d_sum_ms","steps","service_count","mean_step_latency_ms","reward","reward_k8b","k7d_reference_reward","k8a_reference_reward","k8b_reference_reward","delay_penalty_sum","success_terminal_reward","failure_terminal_compensation","terminal_compensation","reward_identity_diff","buffer_reward_matches_log","failure","sr_base","sr_hist_base","sr_est_start","expert_selection","latency_regret_mean","latency_min_mean","lr","effective_updates","critic_updates"]
    aud = ["# K8-B 奖励与 Replay 正确性审计（最终版）", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
           "## 1. 逐 Episode 日志审计（三算法，各 5000 Episodes）", "",
           "| 算法 | 行数 | 连续1..5000 | max\\|reward−(S(1−D/80000))\\| | 失败max\\|reward\\| | max\\|终端补偿−(成功+失败)\\|| max\\|失败补偿−D/U\\| | Buffer不一致行 | terminal_events≠1 | 日志字段缺失 | 参考奖励公式误差 |",
           "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        rows = hist["K8-B"][a]
        if not rows:
            aud.append(f"| {ALG_UP[a]} | 0 | – | – | – | – | – | – | – | – | – |"); aud_pass = False; continue
        eps = [r["_episode"] for r in rows]
        contig = eps == list(range(1, len(rows) + 1))
        max_id = max(abs(float(r["_ref_k8b"]) - float(r.get("reward", 0.0))) for r in rows)
        fail_max = max([abs(float(r.get("reward", 0.0))) for r in rows if not r["success"]] + [0.0])
        term_err = max(abs(float(r.get("terminal_compensation", 0)) - (float(r.get("success_terminal_reward", 0)) + float(r.get("failure_terminal_compensation", 0)))) for r in rows)
        fail_comp_err = max([abs(float(r.get("failure_terminal_compensation", 0)) - float(r["d_sum_ms"]) / U) for r in rows if not r["success"]] + [0.0])
        succ_term_err = max([abs(float(r.get("success_terminal_reward", 0)) - (1.0 if r["success"] else 0.0)) for r in rows])
        buf_bad = sum(1 for r in rows if not bool(r.get("buffer_reward_matches_log")))
        te_bad = sum(1 for r in rows if int(r.get("terminal_events", 0)) != 1)
        miss = sum(1 for r in rows for k in core_fields if k not in r or r[k] is None)
        ref_err = 0.0
        for r in rows:
            for k, ref in (("k7d_reference_reward", ref_k7d(r["success"], r["d_sum_ms"])),
                           ("k8a_reference_reward", ref_k8a(r["success"], r["d_sum_ms"])),
                           ("k8b_reference_reward", ref_k8b(r["success"], r["d_sum_ms"]))):
                if r.get(k) is not None:
                    ref_err = max(ref_err, abs(float(r[k]) - ref))
        ok = bool(contig and len(rows) == 5000 and max_id <= 1e-5 and fail_max <= 1e-5 and term_err <= 1e-9
                  and fail_comp_err <= 1e-8 and succ_term_err <= 1e-9 and buf_bad == 0 and te_bad == 0
                  and miss == 0 and ref_err <= 1e-9)
        aud_pass = aud_pass and ok
        train_audit[ALG_UP[a]] = {"n": len(rows), "contiguous": contig, "max_abs_reward_identity_diff": max_id,
                                  "failure_max_abs_reward": fail_max, "terminal_comp_error": term_err,
                                  "failure_comp_vs_DU_error": fail_comp_err, "success_term_error": succ_term_err,
                                  "buffer_mismatch_rows": buf_bad, "terminal_events_bad_rows": te_bad,
                                  "missing_log_fields": miss, "max_ref_formula_error": ref_err, "pass": ok}
        aud.append(f"| {ALG_UP[a]} | {len(rows)} | {contig} | {max_id:.3e} | {fail_max:.3e} | {term_err:.3e} | {fail_comp_err:.3e} | {buf_bad} | {te_bad} | {miss} | {ref_err:.3e} |")
    aud += ["", "## 2. 最终 checkpoint Replay 原始数组审计（stage_5000.pt）", "",
            "| 算法 | 存在 | replay size | max\\|reward−r_lat−comp\\| | max\\|r_lat+delay/U\\| | 非终止comp非零 | 非终止success非零 | 失败补偿≠D/U | 成功comp≠1 | 终态失败行(含补偿) | 终态成功行 | 校验 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for a in ALGOS:
        ca = ckpt_replay_audit(a) if complete[a] else {"exists": False, "pass": False, "note": "incomplete"}
        rec_rows.append({"algo": ALG_UP[a], **ca})
        aud_pass = aud_pass and bool(ca.get("pass"))
        aud.append(f"| {ALG_UP[a]} | {ca.get('exists')} | {ca.get('size','–')} | {ca.get('max_abs_reward_identity_diff','–')} | "
                   f"{ca.get('max_abs_latency_identity_diff','–')} | {ca.get('nonterminal_comp_nonzero','–')} | {ca.get('nonterminal_success_nonzero','–')} | "
                   f"{ca.get('bad_failure_comp_vs_dcum','–')} | {ca.get('bad_success_comp','–')} | "
                   f"{ca.get('terminal_failure_rows_with_compensation','–')}/{ca.get('terminal_failure_rows','–')} | {ca.get('terminal_success_rows','–')} | {ca.get('pass')} |")
    aud += ["", "- 任务级奖励：`G_i = S_i(1−D_i/80000)`；成功完整奖励 = 1−D/U；失败完整奖励严格 0。",
            "- 逐步实现：`r_t=−d_t/80000`；成功终端 +1 一次；失败终端 +D_i/80000 一次（仅抵消此前惩罚）；终端补偿写入终止 transition 一次。",
            "- Replay：固定奖励，保存 delay_ms、r_latency、terminal_comp、success_term、done、reward、d_cum_ms；DQN 使用 n-step 原始记录；SAC/TD3 直接采样。终态失败行含补偿数量 >0 证实三算法 Replay 正确接收失败补偿。",
            "- 无动态 η、无历史 SR 奖励分母、无固定 0.3/0.7 权重、无额外失败惩罚/进展项；D_upper=80000 ms。",
            f"- 审计结论：**{'PASS' if aud_pass else 'FAIL/INCOMPLETE'}**（要求三算法均 5000 完整 Episodes、逐局日志与 checkpoint Replay 审计全部通过）。", ""]
    (REP / "K8B_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(aud) + "\n")
    # Progress report
    TP = ["# K8-B 训练进度与阶段统计报告", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "统计口径：成功任务累积时延=成功任务 D_i 均值；成功单步=成功任务 sum(D)/sum(service_count)；SR加权成功任务时延=D_success_avg/SR（SR=0 记 NA，不补零）；联合效用=SR×(1−D_success_avg/80000)，应与 K8-B 平均奖励一致；全部任务 D_avg/SR 单独列示为辅助。", ""]
    for a in ALGOS:
        au = ALG_UP[a]
        TP += [f"## {au}", "",
               "| 窗口 | N | K8-B奖励 | K7-D参考 | K8-A参考 | SR | 成功D_avg ms | 成功单步ms | SR加权成功D ms | 联合效用 | 与奖励差 | 全部D_avg ms | 失败D_avg ms | 失败单步ms | 成功/失败步数 | 失败类型最大占比 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for wname, lo, hi in WINDOWS:
            r = next((x for x in k8b_stats if x["algo"] == au and x["window"] == wname), None)
            if not r: continue
            ft = json.loads(r["failure_type_counts_json"]) if r.get("failure_type_counts_json") else {}
            nf = r["n_failure"]
            top = "N/A"
            if ft and nf:
                ktop = max(ft, key=ft.get); top = f"{ktop}({ft[ktop]/nf*100:.1f}%)"
            def g(k, nd=4):
                v = r.get(k)
                return "NA" if v in ("", None) else (f"{float(v):.{nd}f}" if k not in ("n", "n_success", "n_failure") else str(int(v)))
            TP.append(f"| {wname} | {r['n']} | {g('k8b_reward_mean',4)} | {g('k7d_ref_mean',4)} | {g('k8a_ref_mean',4)} | {float(r['SR'])*100:.1f}% | "
                      f"{g('success_D_avg_ms',0)} | {g('success_single_step_ratio_ms',1)} | {g('SR_weighted_success_D_ms',0)} | {g('joint_utility',4)} | {g('joint_utility_identity_abs',6)} | "
                      f"{g('D_all_avg_ms',0)} | {g('failure_D_avg_ms',0)} | {g('failure_single_step_ratio_ms',1)} | {g('success_steps_mean',1)}/{g('failure_steps_mean',1)} | {top} |")
        TP.append("")
    (REP / "K8B_TRAINING_PROGRESS_REPORT.md").write_text("\n".join(TP) + "\n")
    # Fast failure report
    FF = ["# K8-B 快速失败专项诊断报告", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。对比首500与末500 Episodes，并与 K7-D、K8-A 历史结果及 K7-D-FA 结论对照；采用固定 Reference-K8B 奖励（S*(1-D/U)）与物理指标，不比较动态奖励绝对值。", ""]
    for a in ALGOS:
        au = ALG_UP[a]
        def get(exp, w):
            return next((x for x in all_stats if x["experiment"] == exp and x["algo"] == au and x["window"] == w), None)
        e, l = get("K8-B", FIRST), get("K8-B", LAST)
        if not e or not l:
            FF += [f"## {au}", "", "- 末500尚未完成。", ""]; continue
        FF += [f"## {au}", "",
               f"- K8-B 首500→末500：SR {float(e['SR'])*100:.1f}%→{float(l['SR'])*100:.1f}%；K8-B参考奖励 {float(e['k8b_reward_mean']):.4f}→{float(l['k8b_reward_mean']):.4f}；"
               f"成功任务D_avg {float(e['success_D_avg_ms']):.0f}→{float(l['success_D_avg_ms']):.0f} ms；成功单步 {float(e['success_single_step_ratio_ms']):.1f}→{float(l['success_single_step_ratio_ms']):.1f} ms；"
               f"SR加权成功任务时延 {float(e['SR_weighted_success_D_ms']):.0f}→{float(l['SR_weighted_success_D_ms']):.0f} ms；"
               f"失败步数 {float(e['failure_steps_mean']):.1f}→{float(l['failure_steps_mean']):.1f}；失败D_avg {float(e['failure_D_avg_ms']):.0f}→{float(l['failure_D_avg_ms']):.0f} ms；"
               f"失败单步 {float(e['failure_single_step_ratio_ms']):.1f}→{float(l['failure_single_step_ratio_ms']):.1f} ms；失败完整奖励（K8-B）严格为0（最大|失败奖励|见审计）。"]
        for exp in ("K7-D", "K8-A"):
            ee, ll = get(exp, FIRST), get(exp, LAST)
            if ee and ll:
                FF.append(f"- {exp} 对照 首500→末500：SR {float(ee['SR'])*100:.1f}%→{float(ll['SR'])*100:.1f}%；成功D_avg {float(ee['success_D_avg_ms']):.0f}→{float(ll['success_D_avg_ms']):.0f} ms；"
                          f"成功单步 {float(ee['success_single_step_ratio_ms']):.1f}→{float(ll['success_single_step_ratio_ms']):.1f} ms；失败步数 {float(ee['failure_steps_mean']):.1f}→{float(ll['failure_steps_mean']):.1f}；失败D_avg {float(ee['failure_D_avg_ms']):.0f}→{float(ll['failure_D_avg_ms']):.0f} ms。")
        for ft in ("premature_stop", "out_of_bounds", "step_cap", "collision"):
            rl = next((x for x in ft_rows if x["experiment"] == "K8-B" and x["algo"] == au and x["period"] == "last_500" and x["failure_type"] == ft), None)
            re = next((x for x in ft_rows if x["experiment"] == "K8-B" and x["algo"] == au and x["period"] == "first_500" and x["failure_type"] == ft), None)
            if (rl and rl["n_type"] > 0) or (re and re["n_type"] > 0):
                def sl(x, tag):
                    if not x or x["n_type"] == 0: return f"{tag} n=0"
                    return f"{tag} n={x['n_type']}（占失败 {float(x['share_of_failures'])*100:.1f}%）步数均值 {float(x['mean_steps']):.1f} 中位 {float(x['median_steps']):.1f} q25/q75/q90 {float(x['q25_steps']):.0f}/{float(x['q75_steps']):.0f}/{float(x['q90_steps']):.0f} E2E {float(x['mean_D_ms']):.0f}ms"
                FF.append(f"  - {ft}: {sl(re,'前500')} → {sl(rl,'后500')}。")
        FF.append("")
    FF += ["## 快速失败 10 项重点分析（数据化结论；观测性诊断，不将奖励恒等式等同于行为消除）", ""]
    # compute per-algo summary bullets
    for a in ALGOS:
        au = ALG_UP[a]
        def get(exp, w): return next((x for x in all_stats if x["experiment"] == exp and x["algo"] == au and x["window"] == w), None)
        e, l = get("K8-B", FIRST), get("K8-B", LAST)
        if not e or not l: continue
        dr = next((x for x in dec if x["experiment"] == "K8-B" and x["algo"] == au), None)
        FF.append(f"- {au}: SR 变化 {float(e['SR'])*100:.1f}%→{float(l['SR'])*100:.1f}%；失败步数 {float(e['failure_steps_mean']):.1f}→{float(l['failure_steps_mean']):.1f}；"
                  f"OOB占失败 {float(e['failure_out_of_bounds_share_of_failures'])*100:.1f}%→{float(l['failure_out_of_bounds_share_of_failures'])*100:.1f}%；"
                  f"成功D {float(e['success_D_avg_ms']):.0f}→{float(l['success_D_avg_ms']):.0f} ms；成功单步 {float(e['success_single_step_ratio_ms']):.1f}→{float(l['success_single_step_ratio_ms']):.1f} ms；"
                  f"失败D {float(e['failure_D_avg_ms']):.0f}→{float(l['failure_D_avg_ms']):.0f} ms；"
                  + (f"失败服务次数贡献 {float(dr['contrib_within_failure_N_ms']):+.1f} ms（五因子 {float(dr['contrib5_failure_service_count_ms']):+.1f} ms），总ΔD {float(dr['delta_D_all_ms']):+.1f} ms；" if dr else "") +
                  f"K8-B失败任务奖励严格=0（日志最大|失败reward|见审计）。")
    FF.append("")
    (REP / "K8B_FAST_FAILURE_ANALYSIS_REPORT.md").write_text("\n".join(FF) + "\n")
    # Comparison report K6B/K7D/K8A/K8B
    CP = ["# K8-B 与 K6-B / K7-D / K8-A 统一指标对比报告", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "统一按同一指标定义从历史训练日志离线重算：Reference-K8B = S_i×(1−D_i/80000)；SR；成功任务平均累积时延；成功任务平均单步时延；SR加权成功任务累积时延=D_success_avg/SR；联合效用=SR×(1−D_success_avg/80000)；全部任务平均累积时延；失败任务平均步数。**不将不同奖励函数下原始奖励绝对值直接用于跨阶段排序**；历史日志仅读取不改写。", "",
          "## 全 5000 Episodes 统一指标", "",
          "| 实验 | 算法 | SR | K8-B参考奖励 | 成功D_avg ms | 成功单步ms | SR加权成功D ms | 联合效用 | 全部D_avg ms | 失败步数 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for exp in exps:
        for a in ALGOS:
            r = next((x for x in all_stats if x["experiment"] == exp and x["algo"] == ALG_UP[a] and x["window"] == ALLW), None)
            if not r:
                CP.append(f"| {exp} | {ALG_UP[a]} | 数据不足 | – | – | – | – | – | – | – |"); continue
            CP.append(f"| {exp} | {ALG_UP[a]} | {float(r['SR'])*100:.2f}% | {float(r['k8b_reward_mean']):.4f} | {float(r['success_D_avg_ms']):.0f} | "
                      f"{float(r['success_single_step_ratio_ms']):.1f} | {float(r['SR_weighted_success_D_ms']):.0f} | {float(r['joint_utility']):.4f} | {float(r['D_all_avg_ms']):.0f} | {float(r['failure_steps_mean']):.1f} |")
    CP += ["", "## 末500 Episodes 统一指标", "",
           "| 实验 | 算法 | SR | K8-B参考奖励 | 成功D_avg ms | 成功单步ms | SR加权成功D ms | 全部D_avg ms | 失败步数 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for exp in exps:
        for a in ALGOS:
            r = next((x for x in all_stats if x["experiment"] == exp and x["algo"] == ALG_UP[a] and x["window"] == LAST), None)
            if not r: CP.append(f"| {exp} | {ALG_UP[a]} | 数据不足 | – | – | – | – | – | – |"); continue
            CP.append(f"| {exp} | {ALG_UP[a]} | {float(r['SR'])*100:.2f}% | {float(r['k8b_reward_mean']):.4f} | {float(r['success_D_avg_ms']):.0f} | "
                      f"{float(r['success_single_step_ratio_ms']):.1f} | {float(r['SR_weighted_success_D_ms']):.0f} | {float(r['D_all_avg_ms']):.0f} | {float(r['failure_steps_mean']):.1f} |")
    CP += ["", "## 末500 对比差值（K8-B 减 对照；固定 Reference-K8B 与物理指标）", "",
           "| 算法 | 对照 | ΔSR | ΔK8-B奖励 | Δ成功D ms | Δ成功单步 ms | ΔSR加权成功D ms | Δ全部D ms | Δ失败步数 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        au = ALG_UP[a]; r8 = next((x for x in all_stats if x["experiment"] == "K8-B" and x["algo"] == au and x["window"] == LAST), None)
        if not r8: continue
        for exp in ("K6-B", "K7-D", "K8-A"):
            rr = next((x for x in all_stats if x["experiment"] == exp and x["algo"] == au and x["window"] == LAST), None)
            if not rr: continue
            def d(k): return float(r8[k]) - float(rr[k])
            CP.append(f"| {au} | {exp} | {d('SR')*100:+.2f}pp | {d('k8b_reward_mean'):+.4f} | {d('success_D_avg_ms'):+.0f} | {d('success_single_step_ratio_ms'):+.1f} | "
                      f"{d('SR_weighted_success_D_ms'):+.0f} | {d('D_all_avg_ms'):+.0f} | {d('failure_steps_mean'):+.1f} |")
    CP += ["", "## 精确时延变化分解（首500→末500；K7-D-FA 对称 Shapley + 类别内乘积分解）", "",
           "| 实验 | 算法 | ΔD_all ms | 3f: SR | 3f: 成功时延 | 3f: 失败时延 | 和误差 ms | 成功内: 服务次数 | 成功内: 单步时延 | 失败内: 服务次数 | 失败内: 单步时延 | 五因子和误差 ms |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in dec:
        CP.append(f"| {r['experiment']} | {r['algo']} | {float(r['delta_D_all_ms']):+.1f} | {float(r['contrib_3f_SR_ms']):+.1f} | {float(r['contrib_3f_success_latency_ms']):+.1f} | "
                  f"{float(r['contrib_3f_failure_latency_ms']):+.1f} | {float(r['identity_diff_3f_ms']):.2e} | {float(r['contrib_within_success_N_ms']):+.1f} | "
                  f"{float(r['contrib_within_success_L_ms']):+.1f} | {float(r['contrib_within_failure_N_ms']):+.1f} | {float(r['contrib_within_failure_L_ms']):+.1f} | {float(r['identity_diff_5f_ms']):.2e} |")
    CP += ["", "- 历史日志路径：K6-B DQN/SAC `/data/citynav_mec/runs/p9_k/k6/B_{dqn,sac}`，TD3 `/data/citynav_mec/runs/p9_k/k6_ext/B_td3`；K7-D `/data/citynav_mec/runs/p9_k/k7d/D_*`；K8-A `/data/citynav_mec/runs/p9_k/k8a/D_*`；K8-B `/data/citynav_mec/runs/p9_k/k8b/D_*`（只读历史）。",
           "- K6-B 历史日志缺少 task_id（仅 task_index/round 信息），只用于统一指标汇总，不用于严格 task_id 配对。", ""]
    (REP / "K8B_K6B_K7D_K8A_COMPARISON_REPORT.md").write_text("\n".join(CP) + "\n")
    summ = {"generated_at": nowstr(), "complete": complete, "audit_pass": aud_pass,
            "n_rows": {a: len(hist["K8-B"][a]) for a in ALGOS},
            "train_audit": train_audit, "ckpt_replay_audit": {r["algo"]: r for r in rec_rows},
            "n_paired_rows": len(paired), "n_dec_rows": len(dec), "n_stats_rows": len(k8b_stats),
            "n_m100_rows": len(mrows)}
    (DATA / "analysis_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print("K8B_ANALYSIS_DONE", {"audit_pass": aud_pass, "n_rows": summ["n_rows"], "dec_rows": len(dec), "paired_rows": len(paired)})

if __name__ == "__main__":
    raise SystemExit(main())
