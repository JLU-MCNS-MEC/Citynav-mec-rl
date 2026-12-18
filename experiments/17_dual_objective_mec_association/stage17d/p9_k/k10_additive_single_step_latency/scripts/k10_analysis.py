#!/usr/bin/env python3
"""K10 complete analysis: 30,000-episode reward/history-SR/Replay audit,
episode metrics CSV, M100 source data (K10 + offline K9-A/K9-C), first/last500,
last1000 stability, algorithm separation, success/failure diagnostics,
historical SR analysis, K9-A/K9-C unified reference comparison, audit report."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10_ROOT = HERE.parent; P9K = K10_ROOT.parent; REPO = K10_ROOT.parents[4]
for p in [HERE, P9K / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k10_common import K10Replay, D_REF_MS, CONFIGS, sr_estimate
from k10_ext_common import K10PpoBuffer
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
K9RUN = Path("/data/citynav_mec/runs/p9_k/k9"); K9CRUN = Path("/data/citynav_mec/runs/p9_k/k9c")
LOGD = Path("/data/citynav_mec/logs/p9_k10")
REP = K10_ROOT / "reports"; DATA = K10_ROOT / "data"; PLOTS = K10_ROOT / "plots"; MAN = K10_ROOT / "manifests"
for x in [REP, DATA, PLOTS, MAN]: x.mkdir(exist_ok=True)
CONFIG_NAMES = ["K10-A", "K10-B"]; ALGOS = ["dqn", "ddpg", "sac", "td3", "ppo"]; ALG_UP = {"dqn": "DQN", "ddpg": "DDPG", "sac": "SAC", "td3": "TD3", "ppo": "PPO"}; UPS = ["DQN", "DDPG", "SAC", "TD3", "PPO"]
HIST_ALGOS = ["dqn", "ddpg", "sac"]; HIST_UPS = ["DQN", "DDPG", "SAC"]
HIST_EXPS = ["K9-A", "K9-C", "K10-A", "K10-B"]
FAILURE_TYPES = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_budget_exhausted", "no_feasible_mec", "invalid_mec_action"]
EXPERTS = ["small", "medium", "ts", "tm", "large"]
REQ_FIELDS = ["experiment","config_name","algorithm","seed","episode","task_id","task_index","task_order","success",
 "failure","termination_reason","navigation_steps","completed_inference_count","valid_service_count","no_feasible_mec_count",
 "cumulative_e2e_ms","avg_single_step_latency_ms","communication_latency_ms","inference_latency_ms","latency_regret_mean",
 "actual_episode_reward","sum_step_rewards","formula_episode_reward","reward_consistency_error","success_reward_component",
 "latency_reward_component","terminal_reward","history_sr_raw","history_sr_clipped","history_sr_effective",
 "latency_denominator_ms","alpha","beta","lambda_hist","learning_rate","exploration_rate","critic_loss","actor_loss",
 "entropy","temperature","replay_size","update_count","elapsed_time","gpu","expert_selection","expert_selection_ratio",
 "r_ref_A","r_ref_9A","r_ref_9C","zero_service_task","buffer_reward_matches_log","terminal_events"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def dsub(a, b):
    return (a - b) if (a is not None and b is not None) else None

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
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({k: F(r.get(k)) for k in fields})
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1024 * 1024), b""): h.update(c)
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
        r["_ep"] = int(r.get("episode", 0)); r["_S"] = bool(r.get("success"))
        T = int(r.get("valid_service_count", r.get("T_i", r.get("service_count", 0))))
        D = float(r.get("cumulative_e2e_ms", r.get("d_sum_ms", r.get("D_i_ms", 0.0))))
        r["_T"] = T; r["_D"] = D
        r["_L"] = (D / T) if T > 0 else None
        r["_steps"] = int(r.get("navigation_steps", r.get("steps", 0)))
        r["_fail"] = r.get("failure") or r.get("termination_reason") or ("success" if r["_S"] else "unknown")
        if source in ("K10-A", "K10-B"):
            r["_actual"] = float(r.get("actual_episode_reward", r.get("training_reward", 0.0)))
            r["_refA"] = float(r.get("r_ref_A", 0.0)); r["_ref9A"] = float(r.get("r_ref_9A", 0.0)); r["_ref9C"] = float(r.get("r_ref_9C", 0.0))
            r["_Hraw"] = float(r.get("history_sr_raw", 0.5)); r["_Hclip"] = float(r.get("history_sr_clipped", 0.5))
            r["_Heff"] = float(r.get("history_sr_effective", 1.0)); r["_B"] = float(r.get("latency_denominator_ms", 400.0))
        else:
            L = r["_L"]
            if source == "K9-A":
                r["_actual"] = ((0.3 + 0.7 * (1.0 - L / D_REF_MS)) if (r["_S"] and T > 0) else 0.0)
            else:
                r["_actual"] = ((1.0 - L / D_REF_MS) if (r["_S"] and T > 0) else 0.0)
            r["_refA"] = ((0.1 * (1.0 if r["_S"] else 0.0) + 0.9 * (1.0 - L / D_REF_MS)) if T > 0 else 0.0)
            r["_ref9A"] = ((0.3 + 0.7 * (1.0 - L / D_REF_MS)) if (r["_S"] and T > 0) else 0.0)
            r["_ref9C"] = ((1.0 - L / D_REF_MS) if (r["_S"] and T > 0) else 0.0)
            r["_Hraw"] = r.get("history_sr_raw"); r["_Hclip"] = r.get("history_sr_clipped")
            r["_Heff"] = r.get("history_sr_effective"); r["_B"] = r.get("latency_denominator_ms")
        r["_source"] = source
    return rows

def collect_expert(rows):
    counts = {k: 0 for k in EXPERTS}; total = 0
    for r in rows:
        ex = r.get("expert_selection") or {}
        for k in EXPERTS:
            v = int(ex.get(k, 0) or 0); counts[k] += v; total += v
    shares = {k: (counts[k] / total if total > 0 else None) for k in EXPERTS}
    return counts, shares

def _empty_metric(source):
    out = {"n": 0, "n_success": 0, "n_failure": 0, "sr": None, "SR": None,
           "actual_reward_mean": None, "r_ref_A_mean": None, "r_ref_9A_mean": None, "r_ref_9C_mean": None,
           "d_all_avg_ms": None, "steps_all_mean": None, "T_all_mean": None,
           "all_task_single_step_avg_ms": None, "success_single_step_avg_ms": None, "success_single_step_pooled_ms": None,
           "failure_single_step_avg_ms": None, "success_D_avg_ms": None, "failure_D_avg_ms": None,
           "success_steps_mean": None, "failure_steps_mean": None, "success_reward_mean": None, "failure_reward_mean": None,
           "success_T_mean": None, "failure_T_mean": None, "failure_steps_median": None, "failure_steps_q10": None,
           "failure_steps_q90": None, "history_sr_raw_mean": None, "history_sr_clipped_mean": None,
           "history_sr_effective_mean": None, "denominator_mean": None,
           "zero_service_count": 0, "zero_service_ratio": None, "zero_service_reasons": {},
           "early_failure_count": 0, "early_failure_ratio_all": None, "early_failure_ratio_of_failures": None,
           "negative_reward_task_count": 0, "failure_reward_max_abs": 0.0, "expert_counts": {k: 0 for k in EXPERTS},
           "expert_shares": {k: None for k in EXPERTS}}
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = 0; out[f"failure_{ft}_share_of_failures"] = None; out[f"failure_{ft}_share_of_tasks"] = None
    for k in EXPERTS:
        out[f"expert_{k}_count"] = 0; out[f"expert_{k}_share"] = None
    return out

def metrics(rows, source):
    if not rows: return _empty_metric(source)
    n = len(rows); succ = [r for r in rows if r["_S"]]; fail = [r for r in rows if not r["_S"]]
    valid = [r for r in rows if r["_T"] > 0]
    ns, nf = len(succ), len(fail); sr = ns / n
    out = {"n": n, "n_success": ns, "n_failure": nf, "sr": sr, "SR": sr,
           "actual_reward_mean": float(np.mean([r["_actual"] for r in rows])),
           "r_ref_A_mean": float(np.mean([r["_refA"] for r in rows])),
           "r_ref_9A_mean": float(np.mean([r["_ref9A"] for r in rows])),
           "r_ref_9C_mean": float(np.mean([r["_ref9C"] for r in rows])),
           "d_all_avg_ms": float(np.mean([r["_D"] for r in rows])),
           "steps_all_mean": float(np.mean([r["_steps"] for r in rows])),
           "T_all_mean": float(np.mean([r["_T"] for r in rows]))}
    for k in ["all_task_single_step_avg_ms", "success_single_step_avg_ms", "success_single_step_pooled_ms",
              "failure_single_step_avg_ms", "success_D_avg_ms", "failure_D_avg_ms", "success_steps_mean",
              "failure_steps_mean", "success_reward_mean", "failure_reward_mean", "success_T_mean",
              "failure_T_mean", "failure_steps_median", "failure_steps_q10", "failure_steps_q90",
              "history_sr_raw_mean", "history_sr_clipped_mean", "history_sr_effective_mean", "denominator_mean"]:
        out[k] = None
    if valid:
        Ls = np.asarray([r["_L"] for r in valid], float)
        out["all_task_single_step_avg_ms"] = float(Ls.mean())
    if succ:
        Ls = np.asarray([r["_L"] for r in succ if r["_L"] is not None], float)
        Ds = np.asarray([r["_D"] for r in succ], float); Ts = np.asarray([max(r["_T"], 1) for r in succ], float)
        out.update({"success_single_step_avg_ms": float(Ls.mean()) if len(Ls) == ns else None,
                    "success_single_step_pooled_ms": float(Ds.sum() / Ts.sum()) if Ts.sum() > 0 else None,
                    "success_D_avg_ms": float(Ds.mean()),
                    "success_steps_mean": float(np.mean([r["_steps"] for r in succ])),
                    "success_reward_mean": float(np.mean([r["_actual"] for r in succ])),
                    "success_T_mean": float(np.mean([r["_T"] for r in succ]))})
    if fail:
        Lf = np.asarray([r["_L"] for r in fail if r["_L"] is not None], float)
        Sf = np.asarray([r["_steps"] for r in fail], float)
        out.update({"failure_single_step_avg_ms": float(Lf.mean()) if len(Lf) else None,
                    "failure_D_avg_ms": float(np.mean([r["_D"] for r in fail])),
                    "failure_steps_mean": float(Sf.mean()),
                    "failure_reward_mean": float(np.mean([r["_actual"] for r in fail])),
                    "failure_T_mean": float(np.mean([r["_T"] for r in fail])),
                    "failure_steps_median": float(np.median(Sf)), "failure_steps_q10": float(np.percentile(Sf, 10)),
                    "failure_steps_q90": float(np.percentile(Sf, 90))})
    if source in CONFIG_NAMES and rows and all(r.get("_Hraw") is not None for r in rows):
        out["history_sr_raw_mean"] = float(np.mean([r["_Hraw"] for r in rows]))
        out["history_sr_clipped_mean"] = float(np.mean([r["_Hclip"] for r in rows]))
        out["history_sr_effective_mean"] = float(np.mean([r["_Heff"] for r in rows]))
        out["denominator_mean"] = float(np.mean([r["_B"] for r in rows]))
    fc = Counter(r["_fail"] for r in fail); out["_failure_counts"] = dict(fc)
    for ft in FAILURE_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_share_of_failures"] = fc.get(ft, 0) / nf if nf else None
        out[f"failure_{ft}_share_of_tasks"] = fc.get(ft, 0) / n if n else None
    nzero = sum(1 for r in rows if r["_T"] == 0)
    out["zero_service_count"] = nzero; out["zero_service_ratio"] = nzero / n
    out["zero_service_reasons"] = dict(Counter(r.get("zero_service_reason") or r["_fail"] for r in rows if r["_T"] == 0))
    early_fail = [r for r in fail if r["_steps"] <= 10]
    out["early_failure_count"] = len(early_fail)
    out["early_failure_ratio_all"] = len(early_fail) / n if n else 0.0
    out["early_failure_ratio_of_failures"] = len(early_fail) / nf if nf else None
    out["negative_reward_task_count"] = int(sum(1 for r in rows if r["_actual"] < 0))
    out["failure_reward_max_abs"] = float(max([abs(r["_actual"]) for r in fail], default=0.0))
    ex_counts, ex_shares = collect_expert(rows)
    out["expert_counts"] = ex_counts; out["expert_shares"] = ex_shares
    for k in EXPERTS:
        out[f"expert_{k}_count"] = ex_counts[k]; out[f"expert_{k}_share"] = ex_shares[k]
    return out

def m100_rows(rows, source):
    out = []; n = len(rows)
    for end in range(100, n + 1):
        sub = rows[end - 100:end]; m = metrics(sub, source)
        q = {"config_name": source, "experiment": source, "algorithm": ALG_UP.get(sub[-1].get("algorithm"), sub[-1].get("algorithm", "")),
             "window_start": end - 99, "window_end": end, "n_episodes": 100,
             "n_success": m["n_success"], "n_failure": m["n_failure"], "sr": m["sr"],
             "actual_reward_mean": m["actual_reward_mean"], "r_ref_A_mean": m["r_ref_A_mean"],
             "r_ref_9A_mean": m["r_ref_9A_mean"], "r_ref_9C_mean": m["r_ref_9C_mean"],
             "success_single_step_avg_ms": m["success_single_step_avg_ms"],
             "success_single_step_pooled_ms": m["success_single_step_pooled_ms"],
             "all_task_single_step_avg_ms": m["all_task_single_step_avg_ms"],
             "failure_single_step_avg_ms": m["failure_single_step_avg_ms"],
             "success_D_avg_ms": m["success_D_avg_ms"], "failure_D_avg_ms": m["failure_D_avg_ms"],
             "d_all_avg_ms": m["d_all_avg_ms"],
             "success_steps_mean": m["success_steps_mean"], "failure_steps_mean": m["failure_steps_mean"],
             "success_reward_mean": m["success_reward_mean"], "failure_reward_mean": m["failure_reward_mean"],
             "success_T_mean": m["success_T_mean"], "failure_T_mean": m["failure_T_mean"],
             "zero_service_count": m["zero_service_count"], "zero_service_ratio": m["zero_service_ratio"],
             "early_failure_ratio_all": m["early_failure_ratio_all"],
             "history_sr_raw_mean": m.get("history_sr_raw_mean"), "history_sr_clipped_mean": m.get("history_sr_clipped_mean"),
             "history_sr_effective_mean": m.get("history_sr_effective_mean"), "denominator_mean": m.get("denominator_mean"),
             "expert_shares": m.get("expert_shares")}
        out.append(q)
    return out

def convergence_stats(series, key):
    vals = np.asarray([float(r[key]) for r in series if r.get(key) is not None], float)
    if len(vals) == 0: return {"n": 0}
    mean = float(vals.mean()); std = float(vals.std(ddof=0)); x = np.asarray([float(r["window_end"]) for r in series if r.get(key) is not None], float)
    return {"n": int(len(vals)), "mean": mean, "std": std, "cv": float(std / abs(mean)) if abs(mean) > 1e-12 else None,
            "min": float(vals.min()), "max": float(vals.max()),
            "linear_slope_per_ep": float(np.polyfit(x, vals, 1)[0]) if len(vals) >= 2 else None}

def separation_by_algo(series_by_algo, key, algo_list=None):
    if algo_list is None: algo_list = [a for a in UPS if a in series_by_algo]
    by = {}
    for au in algo_list:
        ser = series_by_algo[au]; vals = np.asarray([float(r[key]) for r in ser if r.get(key) is not None], float)
        by[au] = {"mean": float(vals.mean()) if len(vals) else None, "std": float(vals.std(ddof=0)) if len(vals) else None,
                  "min": float(vals.min()) if len(vals) else None, "max": float(vals.max()) if len(vals) else None, "n": int(len(vals))}
    means = [by[au]["mean"] for au in algo_list if by[au]["mean"] is not None]
    stds = [by[au]["std"] for au in algo_list if by[au]["std"] is not None and by[au]["mean"] is not None]
    rng = float(max(means) - min(means)) if len(means) >= 2 else None
    mw = float(np.mean(stds)) if stds else None
    pooled = float(np.sqrt(np.mean(np.asarray(stds) ** 2))) if stds else None
    sep = (rng / mw) if (rng is not None and mw and mw > 0) else None
    sep_pool = (rng / pooled) if (rng is not None and pooled and pooled > 0) else None
    pairs = []; pair_abs = []; corrs = []
    for i in range(len(algo_list)):
        for j in range(i + 1, len(algo_list)):
            a = by[algo_list[i]]; b = by[algo_list[j]]
            if a["mean"] is not None and b["mean"] is not None:
                pair_abs.append(abs(a["mean"] - b["mean"]))
            if a["std"] is not None and b["std"] is not None and a["mean"] is not None and b["mean"] is not None:
                sd = math.sqrt(0.5 * (a["std"] ** 2 + b["std"] ** 2))
                pairs.append(abs(a["mean"] - b["mean"]) / (sd if sd > 0 else 1e-12))
            # aligned series correlation
            da = {int(r["window_end"]): r.get(key) for r in series_by_algo[algo_list[i]]}
            db = {int(r["window_end"]): r.get(key) for r in series_by_algo[algo_list[j]]}
            common = sorted(set(da) & set(db))
            xa = np.asarray([float(da[t]) for t in common if da[t] is not None and db[t] is not None], float)
            xb = np.asarray([float(db[t]) for t in common if da[t] is not None and db[t] is not None], float)
            if len(xa) >= 2 and xa.std() > 0 and xb.std() > 0:
                corrs.append({"pair": f"{algo_list[i]}-{algo_list[j]}", "corr": float(np.corrcoef(xa, xb)[0, 1])})
    # rank preservation: ordering by last1000 mean, fraction of windows matching pairwise rank
    ordered = sorted([au for au in algo_list if by[au]["mean"] is not None], key=lambda au: by[au]["mean"], reverse=True)
    rank_ok = 0; rank_total = 0
    for t in range(1001):
        we = 4000 + 1 + t
        vals = {}
        for au in ordered:
            v = next((r.get(key) for r in series_by_algo[au] if int(r["window_end"]) == we), None)
            if v is not None: vals[au] = float(v)
        if len(vals) < 2: continue
        rank_total += 1
        if all(vals[ordered[i]] >= vals[ordered[j]] for i in range(len(ordered)) for j in range(i + 1, len(ordered)) if ordered[i] in vals and ordered[j] in vals):
            rank_ok += 1
    return {"by_algo": by, "range_of_algo_means": rng, "mean_within_algo_std": mw,
            "pooled_within_std": pooled, "separation_range_over_within": sep,
            "separation_range_over_pooled": sep_pool,
            "pairwise_mean_abs_diff": float(np.mean(pair_abs)) if pair_abs else None,
            "pairwise_mean_abs_sep": float(np.mean(pairs)) if pairs else None,
            "pairwise_max_abs_sep": float(max(pairs)) if pairs else None,
            "pairwise_min_abs_sep": float(min(pairs)) if pairs else None,
            "pairwise_correlations": corrs,
            "rank_order_last1000_means": ordered,
            "rank_preservation_fraction": (rank_ok / rank_total) if rank_total else None}

def task_repeat_analysis(rows):
    early = defaultdict(list); late = defaultdict(list); steps_early = defaultdict(list); steps_late = defaultdict(list)
    all_ids = defaultdict(list)
    for r in rows:
        tid = r.get("task_id")
        ep = r["_ep"]; ok = 1 if r["_S"] else 0
        all_ids[tid].append(ok)
        if ep <= 2500:
            early[tid].append(ok); steps_early[tid].append(r["_steps"])
        else:
            late[tid].append(ok); steps_late[tid].append(r["_steps"])
    n_tasks = len(all_ids)
    early_succ = [t for t in all_ids if sum(early.get(t, [])) > 0]
    late_succ = [t for t in all_ids if sum(late.get(t, [])) > 0]
    early_rate = {t: (sum(early[t]) / len(early[t])) for t in early if early[t]}
    late_rate = {t: (sum(late[t]) / len(late[t])) for t in late if late[t]}
    common = sorted(set(early_rate) & set(late_rate))
    drop_tasks = [t for t in common if early_rate[t] > 0 and late_rate[t] < early_rate[t]]
    early_ok_late_zero = [t for t in common if early_rate[t] > 0 and late_rate[t] == 0.0]
    mean_steps_early_succ = float(np.mean([np.mean(steps_early[t]) for t in early_succ])) if early_succ else None
    mean_steps_late_succ = float(np.mean([np.mean(steps_late[t]) for t in late_succ])) if late_succ else None
    corr_early_late = None
    if len(common) >= 3:
        ea = np.asarray([early_rate[t] for t in common], float); la = np.asarray([late_rate[t] for t in common], float)
        if ea.std() > 0 and la.std() > 0: corr_early_late = float(np.corrcoef(ea, la)[0, 1])
    return {"n_unique_task_ids": n_tasks, "n_episodes_per_task_mean": float(np.mean([len(v) for v in all_ids.values()])),
            "n_tasks_early_success": len(early_succ), "n_tasks_late_success": len(late_succ),
            "mean_steps_among_early_success_task_episodes": mean_steps_early_succ,
            "mean_steps_among_late_success_task_episodes": mean_steps_late_succ,
            "n_common_tasks": len(common), "n_tasks_early_success_late_drop": len(drop_tasks),
            "n_tasks_early_success_late_zero": len(early_ok_late_zero),
            "corr_task_early_late_success_rate": corr_early_late,
            "note": "auxiliary repeat-task analysis (same task IDs across rounds); not a paired closed-loop test"}

def reformat_k9a_rows(rows, source):
    # ensure algorithm field exists for historical logs
    for r in rows:
        if "algorithm" not in r: r["algorithm"] = r.get("algo", "")
    return rows

def audit_k10_run(cfg, algo, rows):
    ra = {"config_name": cfg, "algorithm": algo, "n": len(rows), "done": (RUNROOT / cfg / f"D_{algo}/DONE").exists()}
    eps = [r["_ep"] for r in rows]; ra["episode_contiguous_1_5000"] = (eps == list(range(1, 5001)))
    missing = Counter(); bad = Counter(); max_id = 0.0; max_step = 0.0; max_refA = max_ref9A = max_ref9C = 0.0
    max_comp = 0.0; fail_max = 0.0; max_fixed = 0.0; max_alpha_beta = 0.0; max_den = 0.0; max_H = 0.0
    history_leak_bad = 0; hist_window = []
    for r in rows:
        for k in REQ_FIELDS:
            if k not in r: missing[k] += 1
        if r.get("config_name") != cfg or r.get("algorithm") != algo or r.get("experiment") != cfg: bad["config_algo"] += 1
        S = r["_S"]; T = r["_T"]; D = r["_D"]; L = r["_L"]; rw = r["_actual"]
        cmeta = CONFIGS[cfg]
        if abs(float(r.get("alpha", -1)) - 0.1) > 1e-12 or abs(float(r.get("beta", -1)) - 0.9) > 1e-12 or abs(float(r.get("lambda_hist", -1)) - cmeta["lambda_hist"]) > 1e-12:
            max_alpha_beta += 1
        if abs(float(r.get("d_ref_ms", -1)) - 400.0) > 1e-9: bad["dref"] += 1
        # history SR computed only from previous completed tasks (chronological replay)
        exp_raw = (sum(hist_window[-100:]) + 0.5 * 20.0) / (len(hist_window[-100:]) + 20.0)
        Hraw = float(r.get("history_sr_raw", -99)); Hclip = float(r.get("history_sr_clipped", -99)); Heff = float(r.get("history_sr_effective", -99)); B = float(r.get("latency_denominator_ms", -99))
        if abs(Hraw - exp_raw) > 1e-12: history_leak_bad += 1
        if abs(Hclip - min(1.0, max(0.2, Hraw))) > 1e-12 or abs(Heff - ((1.0 - cmeta["lambda_hist"]) + cmeta["lambda_hist"] * Hclip)) > 1e-12:
            max_H += 1
        B_exp = 400.0 if cfg == "K10-A" else 200.0 * (1.0 + Hclip)
        if abs(B - B_exp) > 1e-9: max_den += 1
        hist_window.append(1 if S else 0)
        if T == 0:
            if S or L is not None or abs(rw) > 1e-12: return {**ra, "pass": False, "zero_rule_bad_ep": r["_ep"]}
            exp = 0.0; refA = ref9A = ref9C = 0.0; c_exp = 0.0
        else:
            if L is None or abs(float(L) - D / T) > 1e-7: bad["L"] += 1
            c_exp = D / (T * B); exp = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - c_exp)
            L_exp = D / T
            refA = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L_exp / 400.0)
            ref9A = ((0.3 + 0.7 * (1.0 - L_exp / 400.0)) if S else 0.0)
            ref9C = ((1.0 - L_exp / 400.0) if S else 0.0)
        max_id = max(max_id, abs(float(r.get("formula_episode_reward", 0.0)) - exp), abs(rw - exp))
        if abs(float(r.get("reward_consistency_error", 0.0))) > 1e-5 or abs(float(r.get("reward_identity_abs_err", 0.0))) > 1e-5: bad["identity_field"] += 1
        rl = float(r.get("step_latency_feedback_sum", 0.0)); tc = float(r.get("terminal_reward", 0.0))
        max_step = max(max_step, abs(float(r.get("sum_step_rewards", 0.0)) - rw), abs(rl + tc - rw))
        if abs(float(r.get("step_sum_identity_diff", 0.0))) > 1e-7: bad["step_field"] += 1
        if abs(float(r.get("sum_step_rewards", 0.0)) - rw) > 1e-7: bad["step_sum"] += 1
        if T > 0:
            if abs(rl - (-0.9 * c_exp)) > 1e-7: bad["step_latency"] += 1
            if abs(tc - (0.9 + 0.1 * (1.0 if S else 0.0))) > 1e-8: max_comp += 1
            if abs(float(r.get("success_reward_component", 99)) - 0.1 * (1.0 if S else 0.0)) > 1e-12: bad["success_comp"] += 1
            if abs(float(r.get("latency_reward_component", 99)) - 0.9 * (1.0 - c_exp)) > 1e-7: bad["latency_comp"] += 1
        else:
            if abs(rl) > 1e-12 or abs(tc) > 1e-12: bad["zero_service_step"] += 1
        if int(r.get("terminal_events", 0)) != 1: bad["terminal_events"] += 1
        max_refA = max(max_refA, abs(float(r.get("r_ref_A", 0.0)) - refA))
        max_ref9A = max(max_ref9A, abs(float(r.get("r_ref_9A", 0.0)) - ref9A))
        max_ref9C = max(max_ref9C, abs(float(r.get("r_ref_9C", 0.0)) - ref9C))
        if not S:
            fail_max = max(fail_max, abs(rw))
        if not bool(r.get("buffer_reward_matches_log", False)): bad["buffer"] += 1
        if bool(r.get("zero_service_task", False)) != (T == 0): bad["zero_flag"] += 1
        # expert ratio normalization
        exr = r.get("expert_selection_ratio") or {}
        if exr and abs(sum(float(v) for v in exr.values()) - 1.0) > 1e-6: bad["expert_ratio"] += 1
        if not (r.get("reward_mechanism") in ("K10-A-Fixed-Additive-Single-Step-Latency", "K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency")):
            bad["mechanism"] += 1
    ra["required_fields_missing"] = dict(missing); ra["fields_complete"] = not bool(missing)
    ra.update({"max_abs_reward_identity_err_recomputed": float(max_id), "max_abs_step_sum_identity_err": float(max_step),
               "max_abs_ref_A_err": float(max_refA), "max_abs_ref_9A_err": float(max_ref9A), "max_abs_ref_9C_err": float(max_ref9C),
               "bad_terminal_reward_rows": int(max_comp), "bad_alpha_beta_lambda_rows": int(max_alpha_beta),
               "bad_denominator_rows": int(max_den), "bad_history_sr_clip_eff_rows": int(max_H),
               "history_sr_no_leakage_bad_rows": int(history_leak_bad),
               "history_sr_no_leakage_all": bool(history_leak_bad == 0),
               "bad_rows": dict(bad), "failure_reward_max_abs": float(fail_max)})
    # summary/files
    for fn in ["last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json"] + [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)]:
        ra[f"file_{fn}_exists"] = (RUNROOT / cfg / f"D_{algo}" / fn).exists()
    try: ra["final_buffer_audit"] = json.loads((RUNROOT / cfg / f"D_{algo}/final_buffer_audit.json").read_text())
    except Exception as e: ra["final_buffer_audit"] = {"pass": False, "error": str(e)}
    try: ra["training_summary"] = json.loads((RUNROOT / cfg / f"D_{algo}/training_summary.json").read_text())
    except Exception as e: ra["training_summary"] = {"error": str(e)}
    # checkpoint audit
    ck = {"exists": (RUNROOT / cfg / f"D_{algo}/last.pt").exists()}
    try:
        p = RUNROOT / cfg / f"D_{algo}/last.pt"
        ck["size_bytes"] = p.stat().st_size; ck["sha256"] = sha_file(p)
        import torch
        d = torch.load(p, map_location="cpu", weights_only=False)
        ck.update({"k10": bool(d.get("k10")), "k10_config": d.get("k10_config"), "config_name": d.get("config_name"),
                   "algorithm": d.get("algorithm"), "episode": d.get("episode"),
                   "alpha": d.get("alpha"), "beta": d.get("beta"), "lambda_hist": d.get("lambda_hist"),
                   "d_ref_ms": d.get("d_ref_ms"), "state_dim": d.get("state_dim"),
                   "config_match": d.get("k10_config") == cfg and d.get("config_name") == cfg,
                   "algorithm_match": d.get("algorithm") == algo,
                   "weights_match": abs(float(d.get("alpha", -1)) - 0.1) < 1e-12 and abs(float(d.get("beta", -1)) - 0.9) < 1e-12 and abs(float(d.get("lambda_hist", -1)) - cmeta["lambda_hist"]) < 1e-12})
        hist_exp = [1 if x["_S"] else 0 for x in rows[-100:]]
        ck["hist_sr_window_match"] = (list(d.get("hist_sr", [])) == hist_exp)
        if algo == "ppo":
            pb = d.get("ppo_buf")
            if pb is None:
                ck["buffer_audit"] = {"pass": False, "error": "missing ppo_buf in PPO checkpoint"}
                ck["buffer_rows"] = 0
            else:
                pbuf = K10PpoBuffer(cfg, alpha=0.1, beta=0.9, lambda_hist=cmeta["lambda_hist"], d_ref=400.0)
                pbuf.load_state_dict(pb); ck["buffer_rows"] = int(len(pbuf)); ck["buffer_audit"] = pbuf.audit()
        else:
            rp = d.get("replay", {}); ck["buffer_rows"] = int(rp.get("size", 0))
            cap = max(int(d.get("config", {}).get("replay_cap", 50000)), int(rp.get("size", 0)) + 1)
            rr = K10Replay(159, 10, cap, 0, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=cmeta["lambda_hist"])
            rr.load_state_dict(rp); ck["buffer_audit"] = rr.audit()
        ck["pass"] = bool(ck["exists"] and ck.get("k10") and ck.get("config_match") and ck.get("algorithm_match")
                          and ck.get("weights_match") and ck.get("episode") == 5000 and ck.get("hist_sr_window_match")
                          and ck["buffer_audit"].get("pass"))
    except Exception as e:
        ck["error"] = f"{type(e).__name__}: {e}"; ck["pass"] = False
    ra["ckpt_audit"] = ck
    zero_bad = 0
    for r in rows:
        if r["_T"] == 0 and (r["_S"] or r["_L"] is not None or abs(r["_actual"]) > 1e-12): zero_bad += 1
    ra["zero_service_rule_bad_rows"] = zero_bad
    ra["pass"] = bool(ra["done"] and ra["episode_contiguous_1_5000"] and ra["fields_complete"]
                      and max_id <= 1e-5 and max_step <= 1e-7 and max_refA <= 1e-9 and max_ref9A <= 1e-9 and max_ref9C <= 1e-9
                      and max_comp == 0 and max_alpha_beta == 0 and max_den == 0 and max_H == 0 and history_leak_bad == 0
                      and zero_bad == 0 and all(v == 0 for v in bad.values())
                      and ra["final_buffer_audit"].get("pass") and ck["pass"]
                      and all(ra[f"file_{fn}_exists"] for fn in ["last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json"] + [f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)])
                      and ra["training_summary"].get("config_name") == cfg and ra["training_summary"].get("algorithm") == algo
                      and abs(float(ra["training_summary"].get("alpha", -1)) - 0.1) < 1e-12
                      and abs(float(ra["training_summary"].get("beta", -1)) - 0.9) < 1e-12
                      and abs(float(ra["training_summary"].get("lambda_hist", -1)) - cmeta["lambda_hist"]) < 1e-12)
    return ra

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--require-complete", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(); t0 = time.time()
    histories = {}; all_complete = True
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            rows = parse_rows(RUNROOT / cfg / f"D_{a}/history.jsonl", cfg, strict=False)
            histories[(cfg, a)] = rows
            if not ((RUNROOT / cfg / f"D_{a}/DONE").exists() and len(rows) == 5000): all_complete = False
    if args.require_complete and not all_complete:
        print("NOT_COMPLETE", json.dumps({f"{c}-{a}": len(histories[(c, a)]) for c in CONFIG_NAMES for a in ALGOS}), flush=True); return 2
    print(f"K10_ANALYSIS start complete={all_complete}", flush=True)
    run_audit = {}; audit_pass = True
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            ra = audit_k10_run(cfg, a, histories[(cfg, a)]); run_audit[f"{cfg}-{a}"] = ra
            print(f"audit {cfg}-{a} n={ra['n']} pass={ra['pass']} max_id={ra.get('max_abs_reward_identity_err_recomputed')}", flush=True)
            if not ra["pass"]: audit_pass = False
    # historical K9-A/K9-C recomputed
    hist_rows = {}
    for exp in ["K9-A", "K9-C"]:
        for a in HIST_ALGOS:
            p = (K9RUN / "K9-A" / f"D_{a}/history.jsonl") if exp == "K9-A" else (K9CRUN / f"D_{a}/history.jsonl")
            hist_rows[(exp, a)] = parse_rows(p, exp, strict=False)
    # periods and metrics
    periods = [("first500", 1, 500), ("501_1000", 501, 1000), ("1001_2000", 1001, 2000),
               ("2001_3000", 2001, 3000), ("3001_4000", 3001, 4000), ("4001_5000", 4001, 5000),
               ("last1000", 4001, 5000), ("last500", 4501, 5000), ("last100", 4901, 5000), ("all5000", 1, 5000)]
    def sub(rows, lo, hi): return [r for r in rows if lo <= r["_ep"] <= hi]
    # episode metrics CSV
    ep_fields = ["experiment","config_name","algorithm","seed","episode","task_id","task_index","task_order","round","order_round","round_pos",
                 "success","failure","termination_reason","navigation_steps","completed_inference_count","valid_service_count",
                 "no_feasible_mec_count","no_feasible_initial","no_feasible_after_action","cumulative_e2e_ms","avg_single_step_latency_ms",
                 "c_i","communication_latency_ms","inference_latency_ms","uav_compute_latency_ms","latency_regret_mean",
                 "actual_episode_reward","sum_step_rewards","formula_episode_reward","reward_consistency_error",
                 "success_reward_component","latency_reward_component","terminal_reward","step_latency_feedback_sum",
                 "history_sr_raw","history_sr_clipped","history_sr_effective","latency_denominator_ms","alpha","beta","lambda_hist","d_ref_ms",
                 "r_ref_A","r_ref_9A","r_ref_9C","zero_service_task","zero_service_reason",
                 "learning_rate","epsilon","exploration_rate","sac_alpha","temperature","critic_loss","actor_loss","entropy",
                 "replay_size","update_count","elapsed_time","gpu","expert_selection","expert_selection_ratio","model_selection",
                 "buffer_reward_matches_log","terminal_events","energy_j","extension","rollout_buffer_size",
                 "ppo_clip","ppo_entropy","ppo_target_kl","ppo_gae_lambda","policy_delay","tau","exploration_params"]
    ep_rows = []
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            for r in histories[(cfg, a)]:
                ep_rows.append({k: r.get(k) for k in ep_fields})
    # M100 series K10 and K9
    m100_k10 = []; m100_k9 = []; series_k10 = {}; series_k9 = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            ser = m100_rows(histories[(cfg, a)], cfg); series_k10[(cfg, a)] = ser; m100_k10.extend(ser)
    for exp in ["K9-A", "K9-C"]:
        for a in HIST_ALGOS:
            ser = m100_rows(hist_rows[(exp, a)], exp); series_k9[(exp, a)] = ser; m100_k9.extend(ser)
    # first500 / last500 comparison & success/failure metrics & stability
    first_last_rows = []; sf_rows = []; stability_rows = []; stab_summary = {}
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            rows = histories[(cfg, a)]; au = ALG_UP[a]
            pm = {pn: metrics(sub(rows, lo, hi), cfg) for pn, lo, hi in periods}
            f = pm["first500"]; l = pm["last500"]; l1 = pm["last1000"]
            first_last_rows.append({
                "config_name": cfg, "algorithm": au,
                "first500_actual_reward": f["actual_reward_mean"], "last500_actual_reward": l["actual_reward_mean"],
                "delta_actual_reward": dsub(l["actual_reward_mean"], f["actual_reward_mean"]),
                "first500_r_ref_A": f["r_ref_A_mean"], "last500_r_ref_A": l["r_ref_A_mean"], "delta_r_ref_A": dsub(l["r_ref_A_mean"], f["r_ref_A_mean"]),
                "first500_r_ref_9A": f["r_ref_9A_mean"], "last500_r_ref_9A": l["r_ref_9A_mean"], "delta_r_ref_9A": dsub(l["r_ref_9A_mean"], f["r_ref_9A_mean"]),
                "first500_r_ref_9C": f["r_ref_9C_mean"], "last500_r_ref_9C": l["r_ref_9C_mean"], "delta_r_ref_9C": dsub(l["r_ref_9C_mean"], f["r_ref_9C_mean"]),
                "first500_sr": f["sr"], "last500_sr": l["sr"], "delta_sr": dsub(l["sr"], f["sr"]), "delta_sr_pp": (dsub(l["sr"], f["sr"]) * 100 if dsub(l["sr"], f["sr"]) is not None else None),
                "first500_success_single_step_ms": f["success_single_step_avg_ms"], "last500_success_single_step_ms": l["success_single_step_avg_ms"],
                "delta_success_single_step_ms": (l["success_single_step_avg_ms"] - f["success_single_step_avg_ms"]) if (f["success_single_step_avg_ms"] is not None and l["success_single_step_avg_ms"] is not None) else None,
                "delta_L_drop_ms": (f["success_single_step_avg_ms"] - l["success_single_step_avg_ms"]) if (f["success_single_step_avg_ms"] is not None and l["success_single_step_avg_ms"] is not None) else None,
                "first500_all_task_single_step_ms": f["all_task_single_step_avg_ms"], "last500_all_task_single_step_ms": l["all_task_single_step_avg_ms"],
                "first500_success_D_ms": f["success_D_avg_ms"], "last500_success_D_ms": l["success_D_avg_ms"],
                "delta_success_D_ms": (l["success_D_avg_ms"] - f["success_D_avg_ms"]) if (f["success_D_avg_ms"] is not None and l["success_D_avg_ms"] is not None) else None,
                "first500_success_steps": f["success_steps_mean"], "last500_success_steps": l["success_steps_mean"],
                "first500_failure_steps": f["failure_steps_mean"], "last500_failure_steps": l["failure_steps_mean"],
                "first500_failure_reward": f["failure_reward_mean"], "last500_failure_reward": l["failure_reward_mean"],
                "first500_success_reward": f["success_reward_mean"], "last500_success_reward": l["success_reward_mean"],
                "first500_zero_service_ratio": f["zero_service_ratio"], "last500_zero_service_ratio": l["zero_service_ratio"],
                "delta_failure_reward": (l["failure_reward_mean"] - f["failure_reward_mean"]) if (f["failure_reward_mean"] is not None and l["failure_reward_mean"] is not None) else None,
            })
            for pn in ["first500", "501_1000", "1001_2000", "2001_3000", "3001_4000", "4001_5000", "last1000", "last500", "last100", "all5000"]:
                m = pm[pn]
                sfrow = {"config_name": cfg, "algorithm": au, "period": pn, "lo": dict((x[0], x[1]) for x in periods)[pn], "hi": dict((x[0], x[2]) for x in periods)[pn],
                         **{k: v for k, v in m.items() if not k.startswith("_") and k != "expert_counts"}}
                ex_counts = m.get("expert_counts", {}); ex_shares = m.get("expert_shares", {})
                sfrow["expert_counts_json"] = json.dumps(ex_counts); sfrow["expert_shares_json"] = json.dumps(ex_shares)
                sfrow["zero_service_reasons_json"] = json.dumps(m.get("zero_service_reasons", {}))
                sfrows = {k: v for k, v in sfrow.items() if isinstance(v, (str, int, float, bool)) or v is None}
                sf_rows.append(sfrows)
            # last1000 M100 stats
            last1000_ser = [r for r in series_k10[(cfg, a)] if r["window_end"] > 4000]
            st = {}
            for k in ["actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "sr",
                      "success_single_step_avg_ms", "success_single_step_pooled_ms", "all_task_single_step_avg_ms",
                      "success_D_avg_ms", "failure_D_avg_ms", "success_steps_mean", "failure_steps_mean",
                      "history_sr_raw_mean", "history_sr_clipped_mean", "denominator_mean"]:
                cs = convergence_stats(last1000_ser, k); st[k] = cs
                stability_rows.append({"config_name": cfg, "algorithm": au, "metric": k,
                                       "mean": cs.get("mean"), "std": cs.get("std"), "cv": cs.get("cv"),
                                       "linear_slope_per_ep": cs.get("linear_slope_per_ep"),
                                       "min": cs.get("min"), "max": cs.get("max"), "n": cs.get("n"),
                                       "cv_note": ("mean near zero; do not judge stability by CV alone" if (cs.get("mean") is not None and abs(cs["mean"]) < 1e-6) else "")})
            stab_summary[f"{cfg}-{au}"] = st
            # task repeat auxiliary for all5000 and last? use full rows
            # (store on summary only)
    # task repeat map
    repeat_map = {f"{cfg}-{ALG_UP[a]}": task_repeat_analysis(histories[(cfg, a)]) for cfg in CONFIG_NAMES for a in ALGOS}
    for r in sf_rows:
        if r["period"] == "all5000":
            tr = repeat_map[f"{r['config_name']}-{r['algorithm']}"]
            for k in ["n_unique_task_ids", "n_tasks_early_success", "n_tasks_late_success", "n_tasks_early_success_late_drop",
                      "n_tasks_early_success_late_zero", "corr_task_early_late_success_rate", "mean_steps_among_early_success_task_episodes",
                      "mean_steps_among_late_success_task_episodes"]:
                r[f"task_repeat_{k}"] = tr.get(k)
    # stability summary per config/algo and averages
    stability_means = {}
    for cfg in CONFIG_NAMES:
        def avgst(key, field="std"):
            vs = [stab_summary[f"{cfg}-{au}"][key].get(field) for au in UPS if stab_summary[f"{cfg}-{au}"][key].get(field) is not None]
            return float(np.mean(vs)) if vs else None
        stability_means[cfg] = {
            "avg_m100_actual_reward_last1000_std": avgst("actual_reward_mean", "std"),
            "avg_m100_actual_reward_last1000_cv": avgst("actual_reward_mean", "cv"),
            "avg_m100_r_ref_A_last1000_std": avgst("r_ref_A_mean", "std"),
            "avg_m100_r_ref_A_last1000_cv": avgst("r_ref_A_mean", "cv"),
            "avg_m100_r_ref_9A_last1000_std": avgst("r_ref_9A_mean", "std"),
            "avg_m100_r_ref_9A_last1000_cv": avgst("r_ref_9A_mean", "cv"),
            "avg_m100_sr_last1000_std": avgst("sr", "std"),
            "avg_m100_success_single_step_last1000_std": avgst("success_single_step_avg_ms", "std"),
            "avg_m100_success_D_last1000_std": avgst("success_D_avg_ms", "std"),
        }
    # algorithm separation for K10-A/K10-B (5 algos) and K9-A/K9-C (3 historical algos)
    sep_rows = []; sep_summary = {}; sep_summary_m3 = {}
    for exp in HIST_EXPS:
        alg_list = UPS if exp in CONFIG_NAMES else HIST_UPS
        series_map = {au: ([r for r in series_k10[(exp, a)] if r["window_end"] > 4000] if exp in CONFIG_NAMES else [r for r in series_k9[(exp, a)] if r["window_end"] > 4000]) for a, au in ALG_UP.items() if a in (ALGOS if exp in CONFIG_NAMES else HIST_ALGOS)}
        sep_summary[exp] = {}; sep_summary_m3[exp] = {}
        for key in ["actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean", "sr", "success_single_step_avg_ms", "all_task_single_step_avg_ms", "success_D_avg_ms"]:
            d = separation_by_algo(series_map, key, alg_list); sep_summary[exp][key] = d
            d3 = separation_by_algo(series_map, key, HIST_UPS); sep_summary_m3[exp][key] = d3
            bym = d["by_algo"]
            sep_rows.append({"experiment": exp, "metric": key, "algorithms": "-".join(alg_list),
                             "mean_DQN": bym.get("DQN",{}).get("mean"), "std_DQN": bym.get("DQN",{}).get("std"),
                             "mean_DDPG": bym.get("DDPG",{}).get("mean"), "std_DDPG": bym.get("DDPG",{}).get("std"),
                             "mean_SAC": bym.get("SAC",{}).get("mean"), "std_SAC": bym.get("SAC",{}).get("std"),
                             "mean_TD3": bym.get("TD3",{}).get("mean"), "std_TD3": bym.get("TD3",{}).get("std"),
                             "mean_PPO": bym.get("PPO",{}).get("mean"), "std_PPO": bym.get("PPO",{}).get("std"),
                             "range_of_algo_means": d["range_of_algo_means"],
                             "mean_within_algo_std": d["mean_within_algo_std"],
                             "pooled_within_std": d["pooled_within_std"],
                             "separation_range_over_within": d["separation_range_over_within"],
                             "pairwise_mean_abs_diff": d["pairwise_mean_abs_diff"],
                             "pairwise_mean_abs_sep": d["pairwise_mean_abs_sep"],
                             "pairwise_max_abs_sep": d["pairwise_max_abs_sep"],
                             "pairwise_min_abs_sep": d["pairwise_min_abs_sep"],
                             "pairwise_correlations_json": json.dumps(d["pairwise_correlations"]),
                             "rank_order": "-".join(d["rank_order_last1000_means"]),
                             "rank_preservation_fraction": d["rank_preservation_fraction"],
                             "separation_range_over_within_3algo": d3["separation_range_over_within"],
                             "pairwise_mean_abs_diff_3algo": d3["pairwise_mean_abs_diff"],
                             "pairwise_mean_abs_sep_3algo": d3["pairwise_mean_abs_sep"],
                             "rank_order_3algo": "-".join(d3["rank_order_last1000_means"]),
                             "rank_preservation_fraction_3algo": d3["rank_preservation_fraction"]})
    # history-SR analysis K10-B and decomposition K10-B vs K10-A
    k10b_sr_rows = []; k10b_sr_summary = {}
    for a in ALGOS:
        au = ALG_UP[a]; ser = series_k10[("K10-B", a)]
        for r in ser:
            k10b_sr_rows.append({"experiment": "K10-B", "algorithm": au, "window_start": r["window_start"], "window_end": r["window_end"],
                                 "history_sr_raw": r["history_sr_raw_mean"], "history_sr_clipped": r["history_sr_clipped_mean"],
                                 "history_sr_effective": r["history_sr_effective_mean"], "latency_denominator_ms": r["denominator_mean"],
                                 "actual_reward_mean": r["actual_reward_mean"], "fixed_denominator_ref_reward": r["r_ref_A_mean"],
                                 "actual_minus_fixed": (r["actual_reward_mean"] - r["r_ref_A_mean"])})
        last = [r for r in ser if r["window_end"] > 4000]
        act = convergence_stats(last, "actual_reward_mean"); fix = convergence_stats(last, "r_ref_A_mean")
        diff = np.asarray([r["actual_reward_mean"] - r["r_ref_A_mean"] for r in last], float)
        den = np.asarray([float(r["denominator_mean"]) for r in last], float)
        k10b_sr_summary[au] = {"actual_reward_last1000_mean": act.get("mean"), "actual_reward_last1000_std": act.get("std"),
                               "actual_reward_last1000_cv": act.get("cv"), "fixed_ref_last1000_mean": fix.get("mean"),
                               "fixed_ref_last1000_std": fix.get("std"), "fixed_ref_last1000_cv": fix.get("cv"),
                               "actual_minus_fixed_mean": (float(diff.mean()) if len(diff) else None),
                               "actual_minus_fixed_std": (float(diff.std(ddof=0)) if len(diff) else None),
                               "denominator_mean_last1000": (float(den.mean()) if len(den) else None),
                               "denominator_min_last1000": (float(den.min()) if len(den) else None),
                               "denominator_max_last1000": (float(den.max()) if len(den) else None),
                               "history_sr_clipped_mean_last1000": (float(np.mean([r["history_sr_clipped_mean"] for r in last])) if last else None),
                               "history_sr_raw_mean_last1000": (float(np.mean([r["history_sr_raw_mean"] for r in last])) if last else None)}
    # K10-B vs K10-A denominator/performance decomposition (first500->last500)
    k10_ab_decomp = {}
    for a in ALGOS:
        au = ALG_UP[a]
        b_f = metrics(sub(histories[("K10-B", a)], 1, 500), "K10-B"); b_l = metrics(sub(histories[("K10-B", a)], 4501, 5000), "K10-B")
        a_f = metrics(sub(histories[("K10-A", a)], 1, 500), "K10-A"); a_l = metrics(sub(histories[("K10-A", a)], 4501, 5000), "K10-A")
        # identity mean actual = mean ref_A + mean (actual-ref_A) over all tasks
        b_f_diff = dsub(b_f["actual_reward_mean"], b_f["r_ref_A_mean"]); b_l_diff = dsub(b_l["actual_reward_mean"], b_l["r_ref_A_mean"])
        a_f_diff = dsub(a_f["actual_reward_mean"], a_f["r_ref_A_mean"]); a_l_diff = dsub(a_l["actual_reward_mean"], a_l["r_ref_A_mean"])
        k10_ab_decomp[au] = {
            "K10A_first500_actual": a_f["actual_reward_mean"], "K10A_last500_actual": a_l["actual_reward_mean"],
            "K10A_delta_actual": dsub(a_l["actual_reward_mean"], a_f["actual_reward_mean"]),
            "K10A_first500_fixed_ref": a_f["r_ref_A_mean"], "K10A_last500_fixed_ref": a_l["r_ref_A_mean"],
            "K10A_fixed_ref_improvement": dsub(a_l["r_ref_A_mean"], a_f["r_ref_A_mean"]),
            "K10A_denominator_effect_change": dsub(a_l_diff, a_f_diff),
            "K10B_first500_actual": b_f["actual_reward_mean"], "K10B_last500_actual": b_l["actual_reward_mean"],
            "K10B_delta_actual": dsub(b_l["actual_reward_mean"], b_f["actual_reward_mean"]),
            "K10B_first500_fixed_ref": b_f["r_ref_A_mean"], "K10B_last500_fixed_ref": b_l["r_ref_A_mean"],
            "K10B_fixed_ref_improvement": dsub(b_l["r_ref_A_mean"], b_f["r_ref_A_mean"]),
            "K10B_first500_actual_minus_fixed": b_f_diff, "K10B_last500_actual_minus_fixed": b_l_diff,
            "K10B_denominator_effect_change": dsub(b_l_diff, b_f_diff),
            "K10B_delta_actual_check_sum": (dsub(b_l["r_ref_A_mean"], b_f["r_ref_A_mean"]) + dsub(b_l_diff, b_f_diff)) if (dsub(b_l["r_ref_A_mean"], b_f["r_ref_A_mean"]) is not None and dsub(b_l_diff, b_f_diff) is not None) else None,
            "K10B_first500_success_single_step_ms": b_f["success_single_step_avg_ms"], "K10B_last500_success_single_step_ms": b_l["success_single_step_avg_ms"],
            "K10B_delta_success_single_step_ms": (b_l["success_single_step_avg_ms"] - b_f["success_single_step_avg_ms"]) if (b_f["success_single_step_avg_ms"] is not None and b_l["success_single_step_avg_ms"] is not None) else None,
            "K10B_first500_denominator_mean": b_f["denominator_mean"], "K10B_last500_denominator_mean": b_l["denominator_mean"],
            "K10A_first500_sr": a_f["sr"], "K10A_last500_sr": a_l["sr"],
            "K10B_first500_sr": b_f["sr"], "K10B_last500_sr": b_l["sr"],
            "K10A_delta_sr_pp": (dsub(a_l["sr"], a_f["sr"]) * 100 if dsub(a_l["sr"], a_f["sr"]) is not None else None),
            "K10B_delta_sr_pp": (dsub(b_l["sr"], b_f["sr"]) * 100 if dsub(b_l["sr"], b_f["sr"]) is not None else None),
        }
    # K9-K10 unified reference metrics & M100 source data
    common_rows = []; common_m100 = []
    for exp in HIST_EXPS:
        for a in (ALGOS if exp in CONFIG_NAMES else HIST_ALGOS):
            au = ALG_UP[a]
            if exp in CONFIG_NAMES:
                rows_src = histories[(exp, a)]; ser = series_k10[(exp, a)]
            else:
                rows_src = hist_rows[(exp, a)]; ser = series_k9[(exp, a)]
            for pn, lo, hi in [("first500", 1, 500), ("last500", 4501, 5000), ("last1000", 4001, 5000), ("all5000", 1, 5000)]:
                m = metrics(sub(rows_src, lo, hi), exp)
                _subrows = sub(rows_src, lo, hi)
                ar = np.asarray([r["_actual"] for r in _subrows], float)
                refA = np.asarray([r["_refA"] for r in _subrows], float)
                ref9A = np.asarray([r["_ref9A"] for r in _subrows], float)
                ref9C = np.asarray([r["_ref9C"] for r in _subrows], float)
                _std = lambda a: (float(a.std(ddof=0)) if len(a) else None)
                common_rows.append({"experiment": exp, "algorithm": au, "period": pn, "n": m["n"],
                                    "sr": m["sr"], "actual_reward_mean": m["actual_reward_mean"],
                                    "r_ref_A_mean": m["r_ref_A_mean"], "r_ref_9A_mean": m["r_ref_9A_mean"], "r_ref_9C_mean": m["r_ref_9C_mean"],
                                    "success_single_step_avg_ms": m["success_single_step_avg_ms"],
                                    "success_single_step_pooled_ms": m["success_single_step_pooled_ms"],
                                    "all_task_single_step_avg_ms": m["all_task_single_step_avg_ms"],
                                    "success_D_avg_ms": m["success_D_avg_ms"], "failure_D_avg_ms": m["failure_D_avg_ms"],
                                    "success_steps_mean": m["success_steps_mean"], "failure_steps_mean": m["failure_steps_mean"],
                                    "success_reward_mean": m["success_reward_mean"], "failure_reward_mean": m["failure_reward_mean"],
                                    "zero_service_ratio": m["zero_service_ratio"],
                                    "actual_reward_std": _std(ar), "r_ref_A_std": _std(refA),
                                    "r_ref_9A_std": _std(ref9A), "r_ref_9C_std": _std(ref9C)})
            for r in ser:
                common_m100.append({k: r.get(k) for k in ["experiment", "config_name", "algorithm", "window_start", "window_end",
                    "n_success", "n_failure", "sr", "actual_reward_mean", "r_ref_A_mean", "r_ref_9A_mean", "r_ref_9C_mean",
                    "success_single_step_avg_ms", "success_single_step_pooled_ms", "all_task_single_step_avg_ms",
                    "success_D_avg_ms", "failure_D_avg_ms", "success_steps_mean", "failure_steps_mean",
                    "success_reward_mean", "failure_reward_mean", "zero_service_ratio",
                    "history_sr_raw_mean", "history_sr_clipped_mean", "history_sr_effective_mean", "denominator_mean"]})
    # K10-B vs K10-A comparison summaries and first/last summaries
    summary = {
        "generated_at": nowstr(), "all_tasks_complete": all_complete, "audit_pass": audit_pass,
        "run_audit": run_audit, "stability_last1000": stab_summary, "stability_means": stability_means,
        "algorithm_separation": sep_summary, "matched_3algo_separation": sep_summary_m3, "first500_last500": first_last_rows,
        "algorithms": ALGOS, "extension_algorithms": ["td3","ppo"], "historical_algorithms": HIST_ALGOS, "total_episode_target": 50000,
        "success_failure_metrics": sf_rows, "task_repeat_analysis": repeat_map,
        "k10b_history_sr": k10b_sr_summary, "k10_ab_decomposition": k10_ab_decomp,
        "k9a_k9c_recomputed_rows": {f"{e}-{a}": len(hist_rows[(e, a)]) for e in ["K9-A", "K9-C"] for a in HIST_ALGOS},
        "periods_defined": {p: [lo, hi] for p, lo, hi in periods},
        "definitions": {
            "K10-A": "G=0.1*S+0.9*(1-L/400), T>0; T=0 failure 0; step r_lat=-0.9*Δc; terminal(T>0)=+0.9+0.1S",
            "K10-B": "G=0.1*S+0.9*(1-L/B), B=200*(1+H), H=clip(H_raw,0.2,1), H_raw=(sum(last<=100)+10)/(n+20); T=0 failure 0",
            "success_single_step_primary": "task-equal mean over success tasks of L_i=D_i/T_i; pooled sumD/sumT supplementary",
            "all_task_single_step": "task-equal mean of L_i over all tasks with T_i>0 (success and failure)",
            "M100": "trailing 100 consecutive episodes, windows ending 100..5000 (4901 per run), no smoothing/outlier deletion",
            "history_sr_no_leakage": "chronological reconstruction from previous completed tasks only; fixed within episode; state uses raw H_raw",
        },
        "analysis_elapsed_sec": time.time() - t0,
    }
    if args.dry_run:
        print("DRY_RUN_SUMMARY", json.dumps({"all_tasks_complete": all_complete, "audit_pass": audit_pass,
              "run_pass": {k: v["pass"] for k, v in run_audit.items()}, "m100_k10": len(m100_k10), "m100_k9": len(m100_k9),
              "ep_rows": len(ep_rows)}, indent=1)); return 0
    (DATA / "k10_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=J) + "\n")
    write_csv(DATA / "K10_EPISODE_METRICS.csv", ep_rows, ep_fields)
    mf = ["config_name","experiment","algorithm","window_start","window_end","n_episodes","n_success","n_failure","sr",
          "actual_reward_mean","r_ref_A_mean","r_ref_9A_mean","r_ref_9C_mean","success_single_step_avg_ms",
          "success_single_step_pooled_ms","all_task_single_step_avg_ms","failure_single_step_avg_ms","success_D_avg_ms",
          "failure_D_avg_ms","d_all_avg_ms","success_steps_mean","failure_steps_mean","success_reward_mean","failure_reward_mean",
          "success_T_mean","failure_T_mean","zero_service_count","zero_service_ratio","early_failure_ratio_all",
          "history_sr_raw_mean","history_sr_clipped_mean","history_sr_effective_mean","denominator_mean"]
    write_csv(DATA / "K10_M100_SOURCE_DATA.csv", m100_k10, mf)
    write_csv(DATA / "K10_FIRST500_LAST500_COMPARISON.csv", first_last_rows, list(first_last_rows[0].keys()) if first_last_rows else [])
    stab_fields = ["config_name","algorithm","metric","mean","std","cv","linear_slope_per_ep","min","max","n","cv_note"]
    write_csv(DATA / "K10_LAST1000_STABILITY.csv", stability_rows, stab_fields)
    sep_fields = list(sep_rows[0].keys()) if sep_rows else []
    write_csv(DATA / "K10_ALGORITHM_SEPARATION.csv", sep_rows, sep_fields)
    sf_fields = list(sf_rows[0].keys()) if sf_rows else []
    write_csv(DATA / "K10_SUCCESS_FAILURE_METRICS.csv", sf_rows, sf_fields)
    write_csv(DATA / "K10B_HISTORY_SR_METRICS.csv", k10b_sr_rows, list(k10b_sr_rows[0].keys()) if k10b_sr_rows else [])
    common_fields = ["experiment","algorithm","period","n","sr","actual_reward_mean","r_ref_A_mean","r_ref_9A_mean","r_ref_9C_mean",
                     "success_single_step_avg_ms","success_single_step_pooled_ms","all_task_single_step_avg_ms","success_D_avg_ms",
                     "failure_D_avg_ms","success_steps_mean","failure_steps_mean","success_reward_mean","failure_reward_mean",
                     "zero_service_ratio","actual_reward_std","r_ref_A_std","r_ref_9A_std","r_ref_9C_std"]
    write_csv(DATA / "K9_K10_COMMON_REFERENCE_METRICS.csv", common_rows, common_fields)
    write_csv(DATA / "K9_K10_M100_SOURCE_DATA.csv", common_m100, list(common_m100[0].keys()) if common_m100 else [])
    # audit report
    expected_total_eps = len(run_audit) * 5000
    actual_total_eps = sum(v['n'] for v in run_audit.values())
    lines = ["# K10 奖励正确性审计（最终）", "", f"生成时间：{nowstr()}。", "",
             f"总体：{actual_total_eps}/{expected_total_eps} Episode（{len(run_audit)} Runs × 5000；基础 6 Run 30,000 + 扩展 TD3/PPO 4 Run 20,000）；all_tasks_complete={all_complete}；audit_pass={audit_pass}。", "",
             "## 1. 逐局审计", "",
             "| 配置 | 算法 | 局数 | 连续 | 字段完整 | 最大奖励恒等误差 | 最大步和误差 | R_ref_A误差 | R_ref_9A误差 | R_ref_9C误差 | 历史SR无泄漏/窗口 | bad terminal/alpha/den/H/zero | 失败奖励最大绝对值 | Buffer不一致 | 审计 |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|"]
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            ra = run_audit[f"{cfg}-{a}"]
            bad = ra.get("bad_rows", {})
            bad_cell = f"{ra['bad_terminal_reward_rows']}/{ra['bad_alpha_beta_lambda_rows']}/{ra['bad_denominator_rows']}/{ra['bad_history_sr_clip_eff_rows']}/{ra['zero_service_rule_bad_rows']}"
            lines.append(f"| {cfg} | {ALG_UP[a]} | {ra['n']} | {ra['episode_contiguous_1_5000']} | {ra['fields_complete']} | "
                         f"{ra.get('max_abs_reward_identity_err_recomputed',0):.3e} | {ra.get('max_abs_step_sum_identity_err',0):.3e} | "
                         f"{ra.get('max_abs_ref_A_err',0):.2e} | {ra.get('max_abs_ref_9A_err',0):.2e} | {ra.get('max_abs_ref_9C_err',0):.2e} | "
                         f"{ra['history_sr_no_leakage_all']} (bad={ra['history_sr_no_leakage_bad_rows']}) | {bad_cell} | {ra.get('failure_reward_max_abs',0):.3e} | "
                         f"{bad.get('buffer',0)} | {'PASS' if ra['pass'] else 'FAIL'} |")
    lines += ["", "## 2. Checkpoint / Replay 审计", "",
              "| 配置 | 算法 | last.pt字节 | episode | k10/config/algo/weights | hist_sr窗口一致 | Buffer行数 | Replay审计 | 通过 |",
              "|---|---|---:|---:|---|---|---:|---|---|"]
    for cfg in CONFIG_NAMES:
        for a in ALGOS:
            ck = run_audit[f"{cfg}-{a}"]["ckpt_audit"]
            lines.append(f"| {cfg} | {ALG_UP[a]} | {ck.get('size_bytes')} | {ck.get('episode')} | {ck.get('k10')}/{ck.get('config_match')}/{ck.get('algorithm_match')}/{ck.get('weights_match')} | {ck.get('hist_sr_window_match')} | {ck.get('buffer_rows')} | {ck.get('buffer_audit',{}).get('pass')} | {'PASS' if ck.get('pass') else 'FAIL'} |")
    lines += ["", "## 3. 口径检查",
              "- 环境 `env500.json d_max_ms=400.0 ms`；D_ref=400ms；D_i=env.cumulative_coll_latency_ms（有效服务 d_coll_ms 之和）；T_i=env.completed_inference_count=valid_service_count；L_i=D_i/T_i；c_i=D_i/(T_i*B_i)；未裁剪奖励/时延。",
              "- 历史 SR 窗口：每 run 独立，最多最近100个已完成任务；H_raw=(sum(prev)+10)/(n+20)；H_i=clip(H_raw,0.2,1.0)；K10-A lambda=0 B=400；K10-B lambda=0.5 B=200*(1+H_i)；每 Episode 开始确定并固定，终止结算后才更新；状态特征 reward.sr_base=H_raw 未截断。",
              "- 逐步奖励恒等式：T>0 `Σr=-0.9*c_T + (0.9+0.1*S)`，失败无退款/无抵消；T=0 失败 `Σr=0` 不发放0.9；终止补偿仅一次；Replay/PPO rollout 存实际训练奖励；DQN n-step 含真实终态；DDPG/SAC/TD3 使用实际奖励；PPO 通过 GAE 使用实际逐步奖励；TD3/PPO 扩展 run 与基础 3 算法同奖励、同状态、同环境、同超参。",
              "- 统一参考 R_ref_A/9A/9C 仅离线计算并记录日志，不参与训练/不进 Replay；K9-A/K9-C 历史逐任务日志已离线重算统一口径。", "",
              f"- 结论：奖励/步和/零服务/历史SR无泄漏/Replay/checkpoint 审计 {'PASS' if audit_pass else 'FAIL'}。"]
    (REP / "K10_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines) + "\n")
    print(f"K10_ANALYSIS_DONE audit_pass={audit_pass} m100_k10={len(m100_k10)} m100_k9={len(m100_k9)} ep={len(ep_rows)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0 if (audit_pass or not args.require_complete) else 3

if __name__ == "__main__":
    raise SystemExit(main())
