#!/usr/bin/env python3
"""Unified analysis for K10-A-DQN / K11-A-DQN comparison:
- 3 DQN algorithms per experiment: Standard DQN (DQN), DDQN (reused historical), Dueling DQN
- 7-algorithm extended comparison (adds historical DDPG/TD3/SAC/PPO, Episode 1-6000 only)
- Unified M100 exact sliding window W_e=[max(1,e-99),e], no smoothing/normalization
- Fixed windows: 1-500, 1001-2000, 3001-4000, 4001-5000, 5001-6000
Outputs: DQN_TRAINING_STATS.csv, DQN_ACTION_CONCENTRATION.csv,
diagnostics/dqn_analysis.json, plots/data/dqn_m100_series.csv, diagnostics/dqn_findings.json
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ROOT = dc.ROOT
EXPS = ["K10-A-DQN", "K11-A-DQN"]
DQN_LABELS = ["DQN", "DDQN", "Dueling DQN"]
OTHER_LABELS = ["DDPG", "TD3", "SAC", "PPO"]
ALL_LABELS = DQN_LABELS + OTHER_LABELS
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
NODE_TYPES = [EXPERT_ORDER[i % 5] for i in range(10)]
WINDOWS = [(1, 500), (1001, 2000), (3001, 4000), (4001, 5000), (5001, 6000)]
WSTR = [f"{a}-{b}" for a, b in WINDOWS]
M100_N = 100


def _f(x):
    try:
        v = float(x); return v if math.isfinite(v) else float("nan")
    except Exception: return float("nan")


def _finite(x): return not math.isnan(_f(x))
def _mean(a): return float(np.mean(a)) if len(a) else float("nan")
def _std(a): a = np.asarray(a, float); return float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")


def _slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y)
    x = x[m]; y = y[m]; n = len(x)
    if n < 3 or np.ptp(x) <= 0: return float("nan")
    xm = x.mean(); ym = y.mean(); sxx = float(np.sum((x - xm) ** 2)); sxy = float(np.sum((x - xm) * (y - ym)))
    return float(sxy / sxx * 1000.0)


def task_sources():
    src = {}
    for exp in EXPS:
        variant = dc.EXP_BASE[exp]
        for kind, label in [("standard", "DQN"), ("dueling", "Dueling DQN")]:
            tid = f"{exp}_{kind}"
            src[(exp, label)] = {"task_id": tid, "path": str(dc.replay_task_dir(tid) / "history_1_6000.jsonl"),
                                 "fallback_path": str(dc.replay_task_dir(tid) / "history.jsonl"),
                                 "reused": False, "dqn_variant": kind}
        # reused historical DDQN
        rinfo = dc.REUSE_DDQN[f"{exp}_ddqn"]
        src[(exp, "DDQN")] = {"task_id": f"{exp}_ddqn", "path": rinfo["extended_7000_history"],
                              "reused": True, "dqn_variant": "ddqn", "first6000_sha256": rinfo["first6000_sha256"],
                              "source_note": "historical K10-A/K11-A DQN (actual DDQN) Episode 1-6000 reused"}
    for exp in EXPS:
        for okey, info in dc.OTHER_DRL.items():
            if info["experiment"] != exp: continue
            label = info["algorithm"]
            src[(exp, label)] = {"task_id": f"{exp}_{label.lower()}", "path": info["history"], "reused": True,
                                 "dqn_variant": None, "source_note": "historical EXT7000 Episode 1-6000 reused"}
    return src


def load_rows(path, fallback=None, limit=6000, require_full=False):
    p = Path(path)
    if not p.exists() and fallback and Path(fallback).exists(): p = Path(fallback)
    if not p.exists(): return None, p, {"exists": False}
    rows = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: pass
            if len(rows) >= limit: break
    eps = [int(r.get("episode")) for r in rows]
    meta = {"path": str(p), "rows": len(rows), "first_episode": eps[0] if eps else None,
            "last_episode": eps[-1] if eps else None, "complete_1_6000": len(rows) == 6000 and eps == list(range(1, 6001))}
    if require_full and not meta["complete_1_6000"]:
        raise SystemExit(f"incomplete history {p}: rows={len(rows)} last={eps[-1] if eps else None}")
    return rows, p, meta


def extract_series(rows, include_q=True):
    n = len(rows)
    d = {k: np.full(n, np.nan) for k in ["reward", "cumulative", "latency", "nav_steps", "epsilon", "learning_rate",
                                          "q_loss", "mean_q", "mean_target_q", "td_error", "q_action_range", "q_std", "q_min", "q_max",
                                          "q_p50", "q_p95", "value_mean", "value_std", "value_min", "value_max",
                                          "advantage_mean", "advantage_std", "advantage_min", "advantage_max",
                                          "advantage_range_mean", "advantage_abs_mean", "replay_size", "global_step", "update_step",
                                          "wall_clock", "ep_time"]}
    ep = np.asarray([int(r["episode"]) for r in rows], dtype=int)
    success = np.zeros(n, dtype=bool); model_sel = [None] * n; expert_sel = [None] * n
    for j, r in enumerate(rows):
        d["reward"][j] = _f(r.get("actual_episode_reward", r.get("reward")))
        success[j] = bool(r.get("success", False))
        d["cumulative"][j] = _f(r.get("cumulative_e2e_ms"))
        lv = r.get("L_i_ms", r.get("avg_single_step_latency_ms", r.get("mean_step_latency_ms")))
        d["latency"][j] = _f(lv)
        d["nav_steps"][j] = _f(r.get("nav_steps", r.get("navigation_steps")))
        d["epsilon"][j] = _f(r.get("epsilon"))
        d["learning_rate"][j] = _f(r.get("learning_rate", r.get("lr")))
        if include_q:
            d["q_loss"][j] = _f(r.get("q_loss", r.get("loss_q")))
            d["mean_q"][j] = _f(r.get("mean_q"))
            d["mean_target_q"][j] = _f(r.get("mean_target_q"))
            d["td_error"][j] = _f(r.get("td_error"))
            d["q_action_range"][j] = _f(r.get("q_action_range"))
            for k, aliases in [("q_std", ["q_std"]), ("q_min", ["q_min"]), ("q_max", ["q_max"]), ("q_p50", ["q_p50"]), ("q_p95", ["q_p95"]),
                               ("value_mean", ["value_mean"]), ("value_std", ["value_std"]), ("value_min", ["value_min"]), ("value_max", ["value_max"]),
                               ("advantage_mean", ["advantage_mean"]), ("advantage_std", ["advantage_std"]), ("advantage_min", ["advantage_min"]),
                               ("advantage_max", ["advantage_max"]), ("advantage_range_mean", ["advantage_range_mean"]), ("advantage_abs_mean", ["advantage_abs_mean"])]:
                for al in aliases:
                    if al in r: d[k][j] = _f(r.get(al)); break
            d["replay_size"][j] = _f(r.get("replay_buffer_size", r.get("replay_size")))
            d["global_step"][j] = _f(r.get("global_step"))
            d["update_step"][j] = _f(r.get("update_step", r.get("updates", r.get("update_count"))))
            d["wall_clock"][j] = _f(r.get("wall_clock_time"))
            d["ep_time"][j] = _f(r.get("episode_time_sec", r.get("elapsed_time")))
        ms = r.get("mec_selection_counts", r.get("model_selection"))
        if isinstance(ms, list) and len(ms) == 10 and all(isinstance(x, (int, float, np.integer)) for x in ms):
            model_sel[j] = [int(x) for x in ms]
        elif isinstance(ms, dict):
            try: model_sel[j] = [int(ms.get(f"mec_{i}", ms.get(str(i), 0))) for i in range(10)]
            except Exception: pass
        es = r.get("expert_selection_counts", r.get("expert_selection"))
        if isinstance(es, dict) and all(k in es for k in EXPERT_ORDER):
            expert_sel[j] = {k: int(es[k]) for k in EXPERT_ORDER}
    return {"episode": ep, "reward": d["reward"], "success": success, "success_f": success.astype(float),
            "cumulative": d["cumulative"], "latency": d["latency"], "nav_steps": d["nav_steps"],
            "model_selection": model_sel, "expert_selection": expert_sel, **{k: v for k, v in d.items() if k not in ("reward", "cumulative", "latency", "nav_steps")}}


def compute_m100(ser):
    n = len(ser["episode"]); out = {"reward_m100": np.full(n, np.nan), "sr_m100": np.full(n, np.nan),
                                    "latency_m100": np.full(n, np.nan), "window_start": np.zeros(n, int),
                                    "window_end": np.zeros(n, int), "n_success_m100": np.zeros(n, int)}
    rew = ser["reward"]; succ = ser["success"]; lat = ser["latency"]; eps = ser["episode"]
    for j in range(n):
        ep = int(eps[j]); a = max(1, ep - (M100_N - 1)); i0 = int(np.where(eps == a)[0][0]); i1 = j + 1
        out["window_start"][j] = a; out["window_end"][j] = ep
        rw = rew[i0:i1]; out["reward_m100"][j] = float(np.nanmean(rw)) if np.any(np.isfinite(rw)) else float("nan")
        out["sr_m100"][j] = float(np.mean(succ[i0:i1]))
        sl = succ[i0:i1]; ns = int(np.sum(sl)); out["n_success_m100"][j] = ns
        if ns > 0:
            lw = lat[i0:i1][sl]; out["latency_m100"][j] = float(np.nanmean(lw)) if np.any(np.isfinite(lw)) else float("nan")
    return out


def action_window(ser, w):
    a, b = w; eps = ser["episode"]; idx = np.where((eps >= a) & (eps <= b))[0]
    out = {"available": False, "n_episodes": int(len(idx)), "n_episodes_action_available": 0, "n_missing_model_selection": 0,
           "n_missing_expert_selection": 0, "n_service_steps": 0, "mec_counts": {}, "mec_shares": {}, "expert_counts": {}, "expert_shares": {},
           "feasible_conditional_action_rates": "unavailable: per-step feasible MEC mask not recorded in history logs",
           "note": "training behavior-policy action distribution (includes exploration); not deterministic closed-loop policy"}
    node_counts = np.zeros(10, dtype=np.int64); exp_counts = {k: 0 for k in EXPERT_ORDER}
    navail = 0; nmis_ms = 0; nmis_es = 0; nsteps = 0; mismatch = 0
    for j in idx:
        ms = ser["model_selection"][j]; es = ser["expert_selection"][j]
        if ms is None: nmis_ms += 1
        else:
            arr = np.asarray(ms, dtype=np.int64)
            if np.any(arr < 0): raise SystemExit(f"negative action count ep={eps[j]}")
            node_counts += arr; nsteps += int(arr.sum()); navail += 1
            derived = {k: 0 for k in EXPERT_ORDER}
            for i, v in enumerate(arr): derived[NODE_TYPES[i]] += int(v)
            for k in EXPERT_ORDER: exp_counts[k] += derived[k]
            if es is not None and any(int(es.get(k, -1)) != derived[k] for k in EXPERT_ORDER): mismatch += 1
        if es is None: nmis_es += 1
    out.update({"n_episodes_action_available": navail, "n_missing_model_selection": nmis_ms,
                "n_missing_expert_selection": nmis_es, "n_service_steps": int(nsteps),
                "expert_consistency_mismatch_episodes": int(mismatch)})
    if navail == 0 or nsteps == 0:
        out["unavailable_reason"] = "model_selection missing for all episodes in window" if navail == 0 else "zero service steps"
        return out
    shares = node_counts.astype(float) / nsteps
    eshares = {k: exp_counts[k] / nsteps for k in EXPERT_ORDER}
    out["mec_counts"] = {f"mec_{i}": int(node_counts[i]) for i in range(10)}
    out["mec_shares"] = {f"mec_{i}": float(shares[i]) for i in range(10)}
    out["expert_counts"] = {k: int(exp_counts[k]) for k in EXPERT_ORDER}
    out["expert_shares"] = {k: float(eshares[k]) for k in EXPERT_ORDER}
    nz = shares[shares > 0]; ent = float(-np.sum(nz * np.log(nz))) if len(nz) else 0.0
    out["mec_entropy_nat"] = ent; out["mec_entropy_bits"] = ent / math.log(2); out["mec_action_entropy_norm"] = ent / math.log(10)
    out["mec_Neff_exp_H"] = float(math.exp(ent)); out["mec_HHI"] = float(np.sum(shares ** 2))
    order = np.argsort(-node_counts, kind="stable")
    out["top1_mec_node"] = int(order[0]); out["top1_mec_share"] = float(shares[order[0]])
    out["top4_mec_share"] = float(np.sum(shares[order[:4]])); out["top4_mec_nodes"] = [int(x) for x in order[:4]]
    out["used_mec_nodes"] = int(np.sum(node_counts > 0)); out["unused_mec_nodes"] = [int(i) for i in range(10) if node_counts[i] == 0]
    eorder = sorted(EXPERT_ORDER, key=lambda k: (-exp_counts[k], EXPERT_ORDER.index(k)))
    out["top1_expert"] = eorder[0]; out["top1_expert_share"] = float(eshares[eorder[0]])
    out["used_experts"] = int(sum(1 for k in EXPERT_ORDER if exp_counts[k] > 0))
    enz = np.asarray([eshares[k] for k in EXPERT_ORDER if eshares[k] > 0]); eent = float(-np.sum(enz * np.log(enz))) if len(enz) else 0.0
    out["expert_entropy_nat"] = eent; out["expert_action_entropy_norm"] = eent / math.log(5.0)
    out["expert_Neff_exp_H"] = float(math.exp(eent)); out["expert_HHI"] = float(sum(eshares[k] ** 2 for k in EXPERT_ORDER))
    out["available"] = True
    if nmis_ms or nmis_es: out["unavailable_reason"] = f"partial action fields: ms_missing={nmis_ms}, es_missing={nmis_es}"
    return out


def window_metrics(ser, m100, w):
    a, b = w; eps = ser["episode"]; m = (eps >= a) & (eps <= b)
    if not np.any(m): return {"available": False, "n_episodes": 0}
    rew = ser["reward"][m]; succ = ser["success"][m]; succf = ser["success_f"][m]; lat = ser["latency"][m]; cum = ser["cumulative"][m]
    mrw = m100["reward_m100"][m]; msr = m100["sr_m100"][m]; mlat = m100["latency_m100"][m]
    n = int(len(rew)); ns = int(np.sum(succ)); nf = n - ns
    d = {"available": True, "start": a, "end": b, "n_episodes": n, "n_success": ns, "n_failure": nf}
    d["avg_actual_reward"] = _mean(rew); d["raw_reward_std"] = _std(rew)
    d["m100_reward_mean"] = _mean(mrw); d["m100_reward_std"] = _std(mrw)
    d["success_rate"] = _mean(succf); d["sr_m100_mean"] = _mean(msr); d["sr_m100_std"] = _std(msr)
    d["success_single_step_latency_ms"] = _mean(lat[succ]); d["latency_m100_mean"] = _mean(mlat); d["latency_m100_std"] = _std(mlat)
    d["success_cumulative_latency_ms"] = _mean(cum[succ]); d["success_nav_steps"] = _mean(ser["nav_steps"][m][succ])
    d["failure_nav_steps"] = _mean(ser["nav_steps"][m][~succ]) if nf > 0 else float("nan")
    x = eps[m].astype(float); s1 = _slope(x, rew); s2 = _slope(x, succf)
    xs = eps[m][succ].astype(float); ys = lat[succ]; s3 = _slope(xs, ys)
    d["slope_reward_per_1000"] = s1; d["slope_sr_per_1000"] = s2; d["slope_success_single_step_latency_ms_per_1000"] = s3
    d["late_trend_note"] = "slopes are OLS per-episode trend x1000; for window 5001-6000 these are training late trend slopes"
    Ls = d["success_single_step_latency_ms"]; sr = d["success_rate"]
    d["J_SL"] = sr * (1.0 - Ls / 400.0) if (_finite(sr) and _finite(Ls)) else float("nan")
    d["J_1"] = sr * (1.0 - 0.9 * Ls / 400.0) if (_finite(sr) and _finite(Ls)) else float("nan")
    # Q / TD statistics over window non-null episodes
    qkeys = ["q_loss", "mean_q", "mean_target_q", "td_error", "q_action_range", "q_std", "q_min", "q_max", "q_p50", "q_p95",
             "value_mean", "value_std", "value_min", "value_max", "advantage_mean", "advantage_std", "advantage_min",
             "advantage_max", "advantage_range_mean", "advantage_abs_mean", "replay_size", "update_step"]
    for k in qkeys:
        arr = ser[k][m] if k in ser else np.array([])
        fin = arr[np.isfinite(arr)] if len(arr) else np.array([])
        d[k + "_mean"] = float(np.mean(fin)) if len(fin) else float("nan")
        d[k + "_std"] = float(np.std(fin, ddof=1)) if len(fin) > 1 else float("nan")
        d[k + "_n"] = int(len(fin))
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--require-full", action="store_true"); ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    src = task_sources()
    series = {}; metas = {}
    for (exp, label), info in src.items():
        rows, p, meta = load_rows(info["path"], info.get("fallback_path"), 6000, require_full=args.require_full and label in ("DQN", "Dueling DQN"))
        metas[f"{exp}::{label}"] = {**meta, "task_id": info["task_id"], "reused": info["reused"], "source_note": info.get("source_note")}
        if rows is None:
            series[(exp, label)] = None; continue
        ser = extract_series(rows, include_q=True)
        ser["m100"] = compute_m100(ser)
        series[(exp, label)] = ser
    # M100 source CSV (all 7 algorithms, Episode 1-6000)
    m100_dir = ROOT / "plots/data"; m100_dir.mkdir(parents=True, exist_ok=True)
    m100_csv = m100_dir / "dqn_m100_series.csv"
    with open(m100_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "algorithm", "task_id", "dqn_variant", "reused_history", "episode",
                     "window_start", "window_end", "reward_m100", "sr_m100", "latency_m100_ms", "n_success_m100",
                     "actual_episode_reward", "success", "L_i_ms", "cumulative_e2e_ms", "nav_steps", "epsilon", "learning_rate"])
        for exp in EXPS:
            for label in ALL_LABELS:
                ser = series.get((exp, label)); info = src.get((exp, label), {})
                if ser is None: continue
                m100 = ser["m100"]
                for j in range(len(ser["episode"])):
                    def fmt(x): return "" if not _finite(x) else f"{float(x):.10g}"
                    wr.writerow([exp, label, info.get("task_id"), info.get("dqn_variant"), int(bool(info.get("reused"))),
                                 int(ser["episode"][j]), int(m100["window_start"][j]), int(m100["window_end"][j]),
                                 fmt(m100["reward_m100"][j]), fmt(m100["sr_m100"][j]), fmt(m100["latency_m100"][j]),
                                 int(m100["n_success_m100"][j]), fmt(ser["reward"][j]), int(bool(ser["success"][j])),
                                 fmt(ser["latency"][j]), fmt(ser["cumulative"][j]), fmt(ser["nav_steps"][j]),
                                 fmt(ser["epsilon"][j]), fmt(ser["learning_rate"][j])])
    # Stats and action outputs
    stats_rows = []; action_rows = []; analysis = {"generated_at": dc.now_bjt(), "windows": WSTR,
        "m100_definition": "W_e=[max(1,e-99),e]; Reward_M100=mean actual_episode_reward; SR_M100=mean success; Latency_M100=sum_{success in W_e} L_i / count_success (NaN if no success)",
        "fixed_windows": WSTR, "sources": metas, "tasks": {}, "notes": [
            "DQN label = Standard DQN (new training); DDQN = historical DQN implementation (actual DDQN) Episode 1-6000 reused; Dueling DQN = new training.",
            "Other DRL algos DDPG/TD3/SAC/PPO used only for Fig5 7-algorithm comparison, historical EXT7000 Episode 1-6000 reused, no new training.",
            "Training action distribution includes exploration and is NOT deterministic closed-loop policy; no closed-loop validation performed.",
            "Q/TD diagnostics are descriptive training statistics; lower Q alone does not establish reduced overestimation."]}
    # first need first500 avg reward per task for improvement metrics
    first500 = {}
    for (exp, label), ser in series.items():
        if ser is None: continue
        eps = ser["episode"]; m = eps <= 500; first500[(exp, label)] = _mean(ser["reward"][m]) if np.any(m) else float("nan")
    for exp in EXPS:
        for label in ALL_LABELS:
            ser = series.get((exp, label)); info = src.get((exp, label), {})
            key = f"{exp}::{label}"
            tdict = {"experiment": exp, "algorithm": label, "dqn_variant": info.get("dqn_variant"),
                     "task_id": info.get("task_id"), "reused_history": bool(info.get("reused")),
                     "source": metas.get(key), "windows": {}, "action_windows": {}}
            if ser is None:
                analysis["tasks"][key] = tdict; continue
            for w in WINDOWS:
                wm = window_metrics(ser, ser["m100"], w)
                tdict["windows"][f"{w[0]}-{w[1]}"] = wm
                aw = action_window(ser, w)
                tdict["action_windows"][f"{w[0]}-{w[1]}"] = aw
                row = {"experiment": exp, "algorithm": label, "dqn_variant": info.get("dqn_variant"),
                       "task_id": info.get("task_id"), "reused_history": int(bool(info.get("reused"))),
                       "window": f"{w[0]}-{w[1]}", "start_episode": w[0], "end_episode": w[1]}
                for mk in ["avg_actual_reward", "raw_reward_std", "m100_reward_mean", "m100_reward_std", "success_rate",
                           "sr_m100_mean", "sr_m100_std", "success_single_step_latency_ms", "latency_m100_mean", "latency_m100_std",
                           "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps",
                           "slope_reward_per_1000", "slope_sr_per_1000", "slope_success_single_step_latency_ms_per_1000",
                           "J_SL", "J_1"]:
                    row[mk] = wm.get(mk, float("nan")) if wm.get("available") else float("nan")
                if wm.get("available"):
                    f5 = first500.get((exp, label), float("nan"))
                    row["reward_improvement_abs_vs_1_500"] = wm["avg_actual_reward"] - f5 if _finite(f5) else float("nan")
                    row["reward_improvement_rel_pct_vs_1_500"] = 100.0 * (wm["avg_actual_reward"] - f5) / abs(f5) if (_finite(f5) and f5 != 0) else float("nan")
                    row["n_episodes"] = wm["n_episodes"]; row["n_success"] = wm["n_success"]; row["n_failure"] = wm["n_failure"]
                    for k in list(row):
                        if k in ("experiment", "algorithm", "dqn_variant", "task_id", "window"): continue
                    # append Q, action columns
                    for qk in ["q_loss", "mean_q", "mean_target_q", "td_error", "q_action_range", "q_std", "q_min", "q_max",
                               "q_p50", "q_p95", "value_mean", "value_std", "value_min", "value_max", "advantage_mean",
                               "advantage_std", "advantage_min", "advantage_max", "advantage_range_mean", "advantage_abs_mean",
                               "replay_size", "update_step"]:
                        row[qk + "_mean"] = wm.get(qk + "_mean", float("nan")); row[qk + "_std"] = wm.get(qk + "_std", float("nan"))
                        row[qk + "_n"] = wm.get(qk + "_n", 0)
                    for ak in ["top1_expert", "top1_expert_share", "top1_mec_node", "top1_mec_share", "top4_mec_share",
                               "used_experts", "used_mec_nodes", "mec_action_entropy_norm", "mec_Neff_exp_H", "mec_HHI",
                               "expert_action_entropy_norm", "expert_HHI"]:
                        row[ak] = aw.get(ak, "") if aw.get("available") else ""
                else:
                    row["reward_improvement_abs_vs_1_500"] = float("nan"); row["reward_improvement_rel_pct_vs_1_500"] = float("nan")
                    row["n_episodes"] = 0; row["n_success"] = 0; row["n_failure"] = 0
                stats_rows.append(row)
                # action concentration wide row
                if label in DQN_LABELS:
                    ar = {"experiment": exp, "algorithm": label, "dqn_variant": info.get("dqn_variant"),
                          "task_id": info.get("task_id"), "reused_history": int(bool(info.get("reused"))),
                          "window": f"{w[0]}-{w[1]}", "start_episode": w[0], "end_episode": w[1],
                          "available": aw.get("available"), "n_episodes": aw.get("n_episodes", 0),
                          "n_episodes_action_available": aw.get("n_episodes_action_available", 0),
                          "n_service_steps": aw.get("n_service_steps", 0),
                          "top1_expert": aw.get("top1_expert", ""), "top1_expert_share": aw.get("top1_expert_share", float("nan")),
                          "top1_mec_node": aw.get("top1_mec_node", ""), "top1_mec_share": aw.get("top1_mec_share", float("nan")),
                          "top4_mec_share": aw.get("top4_mec_share", float("nan")),
                          "used_experts": aw.get("used_experts", 0), "used_mec_nodes": aw.get("used_mec_nodes", 0),
                          "mec_action_entropy_norm": aw.get("mec_action_entropy_norm", float("nan")),
                          "mec_entropy_bits": aw.get("mec_entropy_bits", float("nan")),
                          "mec_Neff_exp_H": aw.get("mec_Neff_exp_H", float("nan")), "mec_HHI": aw.get("mec_HHI", float("nan")),
                          "expert_action_entropy_norm": aw.get("expert_action_entropy_norm", float("nan")),
                          "expert_Neff_exp_H": aw.get("expert_Neff_exp_H", float("nan")), "expert_HHI": aw.get("expert_HHI", float("nan")),
                          "n_missing_model_selection": aw.get("n_missing_model_selection", 0),
                          "n_missing_expert_selection": aw.get("n_missing_expert_selection", 0),
                          "feasible_conditional_action_rates": aw.get("feasible_conditional_action_rates"),
                          "unavailable_reason": aw.get("unavailable_reason", ""), "note": aw.get("note")}
                    for i in range(10):
                        ar[f"mec_{i}_count"] = aw.get("mec_counts", {}).get(f"mec_{i}", 0)
                        ar[f"mec_{i}_share"] = aw.get("mec_shares", {}).get(f"mec_{i}", float("nan"))
                    for k in EXPERT_ORDER:
                        ar[f"expert_{k}_count"] = aw.get("expert_counts", {}).get(k, 0)
                        ar[f"expert_{k}_share"] = aw.get("expert_shares", {}).get(k, float("nan"))
                    action_rows.append(ar)
            analysis["tasks"][key] = tdict
    # Write stats CSV
    stat_cols = ["experiment", "algorithm", "dqn_variant", "task_id", "reused_history", "window", "start_episode", "end_episode",
                 "n_episodes", "n_success", "n_failure", "avg_actual_reward", "reward_improvement_abs_vs_1_500",
                 "reward_improvement_rel_pct_vs_1_500", "raw_reward_std", "m100_reward_mean", "m100_reward_std",
                 "success_rate", "sr_m100_mean", "sr_m100_std", "success_single_step_latency_ms", "latency_m100_mean",
                 "latency_m100_std", "success_cumulative_latency_ms", "success_nav_steps", "failure_nav_steps",
                 "slope_reward_per_1000", "slope_sr_per_1000", "slope_success_single_step_latency_ms_per_1000", "J_SL", "J_1"]
    for qk in ["q_loss", "mean_q", "mean_target_q", "td_error", "q_action_range", "q_std", "q_min", "q_max", "q_p50", "q_p95",
               "value_mean", "value_std", "value_min", "value_max", "advantage_mean", "advantage_std", "advantage_min",
               "advantage_max", "advantage_range_mean", "advantage_abs_mean", "replay_size", "update_step"]:
        stat_cols += [qk + "_mean", qk + "_std", qk + "_n"]
    stat_cols += ["top1_expert", "top1_expert_share", "top1_mec_node", "top1_mec_share", "top4_mec_share", "used_experts",
                  "used_mec_nodes", "mec_action_entropy_norm", "mec_Neff_exp_H", "mec_HHI", "expert_action_entropy_norm", "expert_HHI"]
    def write_csv(path, rows, cols):
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); wr.writeheader()
            for r in rows:
                wr.writerow({k: ("" if isinstance(r.get(k), float) and not math.isfinite(r[k]) else r.get(k, "")) for k in cols})
    write_csv(ROOT / "DQN_TRAINING_STATS.csv", stats_rows, stat_cols)
    act_cols = ["experiment", "algorithm", "dqn_variant", "task_id", "reused_history", "window", "start_episode", "end_episode",
                "available", "n_episodes", "n_episodes_action_available", "n_service_steps", "top1_expert", "top1_expert_share",
                "top1_mec_node", "top1_mec_share", "top4_mec_share", "used_experts", "used_mec_nodes", "mec_action_entropy_norm",
                "mec_entropy_bits", "mec_Neff_exp_H", "mec_HHI", "expert_action_entropy_norm", "expert_Neff_exp_H", "expert_HHI",
                "n_missing_model_selection", "n_missing_expert_selection", "feasible_conditional_action_rates", "unavailable_reason", "note"]
    act_cols += [f"mec_{i}_count" for i in range(10)] + [f"mec_{i}_share" for i in range(10)]
    act_cols += [f"expert_{k}_count" for k in EXPERT_ORDER] + [f"expert_{k}_share" for k in EXPERT_ORDER]
    write_csv(ROOT / "DQN_ACTION_CONCENTRATION.csv", action_rows, act_cols)
    dc.atomic_json(ROOT / "diagnostics/dqn_analysis.json", analysis)
    if not args.quiet:
        print("analysis tasks:", len(analysis["tasks"]), "m100 rows:", sum(1 for _ in open(m100_csv)) - 1)
        for exp in EXPS:
            for lab in DQN_LABELS:
                ser = series.get((exp, lab))
                print(f"  {exp} {lab}: {'rows=' + str(len(ser['episode'])) if ser is not None else 'MISSING'}")


if __name__ == "__main__":
    main()
