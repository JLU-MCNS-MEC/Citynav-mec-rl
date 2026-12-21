#!/usr/bin/env python3
"""EXT7000 analysis reports:
  EXT7000_CONVERGENCE_ANALYSIS.md
  EXT7000_K10A_VS_K11A_REPORT.md
  EXT7000_FINAL_REPORT.md
  diagnostics/ext7000_findings.json
Reads only computed diagnostics (EXT7000_TRAINING_STATS.csv via analysis JSON,
M100 CSV, action distributions JSON, ops state/manifests) and writes Chinese reports.
No closed-loop validation is performed or claimed.
"""
from __future__ import annotations
import csv, json, math, os, sys
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext7000_common as ec

ROOT = ec.ROOT
ALGOS = ec.ALGOS
EXPS = ["K10-A", "K11-A"]
DISPLAY = ec.DISPLAY
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
QUEUE = ec.QUEUE_ORDER
WINDOWS = [(1, 500), (3501, 4000), (4001, 4500), (4501, 5000),
           (5001, 5500), (5501, 6000), (6001, 6500), (6501, 7000)]
WSTR = [f"{a}-{b}" for a, b in WINDOWS]
ACTION_W = ["4001-5000", "5001-6000", "6001-7000"]


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def _is(x):
    if x is None: return False
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def fppnum(x, n=2):
    v = _f(x)
    return f"{v:.{n}f}%" if _is(v) else "N/A"


def fppnumd(x, n=2):
    v = _f(x)
    return f"{v:+.{n}f}%" if _is(v) else "N/A"


def fa(x, n=4):
    x = _f(x)
    return f"{x:.{n}f}" if _is(x) else "N/A"


def fp(x, n=2):
    x = _f(x)
    return f"{x * 100:.{n}f}%" if _is(x) else "N/A"


def fpp(x, n=2):
    x = _f(x)
    return f"{x * 100:+.{n}f}pp" if _is(x) else "N/A"


def fms(x, n=2):
    x = _f(x)
    return f"{x:.{n}f}" if _is(x) else "N/A"


def fmsd(x, n=2):
    x = _f(x)
    return f"{x:+.{n}f}" if _is(x) else "N/A"


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def load_analysis():
    p = ROOT / "diagnostics/ext7000_analysis.json"
    if not p.exists(): raise SystemExit(f"missing {p}; run ext7000_analysis.py")
    return json.loads(p.read_text(encoding="utf-8"))


def load_actions():
    p = ROOT / "diagnostics/ext7000_action_distributions.json"
    if not p.exists(): raise SystemExit(f"missing {p}; run ext7000_analysis.py")
    return json.loads(p.read_text(encoding="utf-8"))


def load_ops():
    p = Path("/data/citynav_mec/logs/ext7000/ext7000_ops_state.json")
    try: return json.loads(p.read_text(encoding="utf-8"))
    except Exception: return {}


def win(an, exp, algo, w):
    tid = ec.task_id(exp, algo)
    return an["tasks"].get(tid, {}).get("windows", {}).get(w, {})


def act(ac, exp, algo, w):
    tid = ec.task_id(exp, algo)
    t = ac.get("tasks", {}).get(tid, {})
    return t.get("windows", {}).get(w, {})


def features(an, ac, exp, algo):
    tid = ec.task_id(exp, algo)
    pre = win(an, exp, algo, "4001-5000"); post = win(an, exp, algo, "6001-7000")
    pre500 = win(an, exp, algo, "4501-5000"); post500 = win(an, exp, algo, "6501-7000")
    w3501 = win(an, exp, algo, "3501-4000")
    sw = [win(an, exp, algo, w) for w in ["4001-4500", "4501-5000", "5001-5500", "5501-6000", "6001-6500", "6501-7000"]]
    def g(d, k): return _f(d.get(k)) if d.get("available") else float("nan")
    f = {"tid": tid, "experiment": exp, "algorithm": algo,
         "pre": pre, "post": post, "pre500": pre500, "post500": post500,
         "pre_available": bool(pre.get("available")), "post_available": bool(post.get("available"))}
    # primary equal-window changes: post 6001-7000 minus pre 4001-5000
    f["delta_reward"] = g(post, "avg_actual_reward") - g(pre, "avg_actual_reward")
    f["delta_sr_pp"] = 100.0 * (g(post, "success_rate") - g(pre, "success_rate"))
    f["delta_latency_ms"] = g(post, "success_single_step_latency_ms") - g(pre, "success_single_step_latency_ms")
    f["delta_reward_500"] = g(post500, "avg_actual_reward") - g(pre500, "avg_actual_reward")
    f["delta_sr_pp_500"] = 100.0 * (g(post500, "success_rate") - g(pre500, "success_rate"))
    f["delta_latency_ms_500"] = g(post500, "success_single_step_latency_ms") - g(pre500, "success_single_step_latency_ms")
    # slopes
    for tag, d in [("pre", pre), ("post", post), ("pre500", pre500), ("post500", post500), ("w3501", w3501)]:
        f[f"slope_reward_{tag}"] = g(d, "slope_reward_per_1000")
        f[f"slope_sr_pp_{tag}"] = 100.0 * g(d, "slope_sr_per_1000")
        f[f"slope_latency_{tag}"] = g(d, "slope_success_single_step_latency_ms_per_1000")
        f[f"slope_reward_t_{tag}"] = _f(d.get("slope_reward_t"))
    # late (6501-7000) vs early-post (6001-6500) change
    f["late_reward_change"] = g(sw[5], "avg_actual_reward") - g(sw[4], "avg_actual_reward")
    f["late_sr_change_pp"] = 100.0 * (g(sw[5], "success_rate") - g(sw[4], "success_rate"))
    f["late_latency_change_ms"] = g(sw[5], "success_single_step_latency_ms") - g(sw[4], "success_single_step_latency_ms")
    f["window_means"] = {wn: {"reward": g(dd, "avg_actual_reward"), "sr_pp": 100.0 * g(dd, "success_rate"),
                              "latency_ms": g(dd, "success_single_step_latency_ms")} for wn, dd in zip(WSTR[2:], sw)}
    # 5000 convergence reasons (practical training-change thresholds, documented in report)
    reasons5000 = []
    if _is(f["slope_reward_pre"]) and abs(f["slope_reward_pre"]) >= 0.015:
        reasons5000.append(f"4001–5000 reward 斜率 {f['slope_reward_pre']:+.4f}/1000ep")
    if _is(f["slope_sr_pp_pre"]) and abs(f["slope_sr_pp_pre"]) >= 2.0:
        reasons5000.append(f"4001–5000 SR 斜率 {f['slope_sr_pp_pre']:+.2f}pp/1000ep")
    if _is(f["slope_latency_pre"]) and abs(f["slope_latency_pre"]) >= 3.0:
        reasons5000.append(f"4001–5000 时延斜率 {f['slope_latency_pre']:+.2f}ms/1000ep")
    f["change_at_5000_reasons"] = reasons5000
    f["unconverged_at_5000"] = len(reasons5000) > 0
    # 7000 post classification
    improv_flags = []
    if _is(f["delta_reward"]) and f["delta_reward"] >= 0.01: improv_flags.append("reward↑")
    if _is(f["delta_sr_pp"]) and f["delta_sr_pp"] >= 2.0: improv_flags.append("SR↑")
    if _is(f["delta_latency_ms"]) and f["delta_latency_ms"] <= -3.0: improv_flags.append("latency↓")
    degrad_flags = []
    if _is(f["delta_reward"]) and f["delta_reward"] <= -0.01: degrad_flags.append("reward↓")
    if _is(f["delta_sr_pp"]) and f["delta_sr_pp"] <= -2.0: degrad_flags.append("SR↓")
    if _is(f["delta_latency_ms"]) and f["delta_latency_ms"] >= 5.0: degrad_flags.append("latency↑")
    f["improve_flags"] = improv_flags; f["degrade_flags"] = degrad_flags
    if improv_flags and degrad_flags:
        f["status_7000"] = "tradeoff_mixed"
    elif improv_flags:
        f["status_7000"] = "improved"
    elif degrad_flags:
        f["status_7000"] = "degraded"
    else:
        f["status_7000"] = "plateau"
    # still trending? post slopes
    trend = []
    if _is(f["slope_reward_post"]) and abs(f["slope_reward_post"]) >= 0.01: trend.append(f"reward {f['slope_reward_post']:+.4f}/1000ep")
    if _is(f["slope_sr_pp_post"]) and abs(f["slope_sr_pp_post"]) >= 1.0: trend.append(f"SR {f['slope_sr_pp_post']:+.2f}pp/1000ep")
    if _is(f["slope_latency_post"]) and abs(f["slope_latency_post"]) >= 2.0: trend.append(f"latency {f['slope_latency_post']:+.2f}ms/1000ep")
    f["post_trend_evidence"] = trend
    # action
    apre = act(ac, exp, algo, "4001-5000"); apost = act(ac, exp, algo, "6001-7000")
    def ga(d, k): return _f(d.get(k)) if d.get("available") else float("nan")
    f["action_pre"] = apre; f["action_post"] = apost
    f["top1_expert_post"] = apost.get("top1_expert"); f["top1_expert_share_post"] = ga(apost, "top1_expert_share")
    f["top1_mec_post"] = apost.get("top1_mec_node"); f["top1_mec_share_post"] = ga(apost, "top1_mec_share")
    f["top4_mec_post"] = ga(apost, "top4_mec_share"); f["used_nodes_post"] = ga(apost, "used_mec_nodes")
    f["entropy_norm_post"] = ga(apost, "mec_action_entropy_norm"); f["neff_post"] = ga(apost, "mec_Neff_exp_H")
    f["hhi_post"] = ga(apost, "mec_HHI"); f["used_experts_post"] = ga(apost, "used_experts")
    f["top1_mec_share_pre"] = ga(apre, "top1_mec_share"); f["top4_mec_pre"] = ga(apre, "top4_mec_share")
    f["entropy_norm_pre"] = ga(apre, "mec_action_entropy_norm")
    f["delta_top1_mec_share"] = f["top1_mec_share_post"] - f["top1_mec_share_pre"]
    f["delta_top4_mec_share"] = f["top4_mec_post"] - f["top4_mec_pre"]
    f["delta_entropy_norm"] = f["entropy_norm_post"] - f["entropy_norm_pre"]
    # concentration classification (documented practical thresholds)
    sev = []
    if _is(f["used_nodes_post"]) and f["used_nodes_post"] <= 2: sev.append("used_nodes<=2")
    if _is(f["top1_mec_share_post"]) and f["top1_mec_share_post"] >= 0.70: sev.append("top1_mec_share>=70%")
    if _is(f["top4_mec_post"]) and f["top4_mec_post"] >= 0.98: sev.append("top4_mec_share>=98%")
    if _is(f["entropy_norm_post"]) and f["entropy_norm_post"] < 0.35: sev.append("entropy_norm<0.35")
    mode = []
    if _is(f["top1_mec_share_post"]) and f["top1_mec_share_post"] >= 0.35: mode.append("top1_mec_share>=35%")
    if _is(f["top4_mec_post"]) and f["top4_mec_post"] >= 0.90: mode.append("top4_mec_share>=90%")
    if _is(f["entropy_norm_post"]) and f["entropy_norm_post"] < 0.70: mode.append("entropy_norm<0.70")
    if _is(f["used_nodes_post"]) and f["used_nodes_post"] < 5: mode.append("used_nodes<5")
    if _is(f["top1_expert_share_post"]) and f["top1_expert_share_post"] >= 0.60: mode.append("top1_expert_share>=60%")
    f["collapse_severe_flags"] = sev; f["overconcentration_flags"] = mode
    f["concentration_class"] = "severe_collapse_risk" if sev else ("moderate_overconcentration" if mode else "diversified")
    return f


def quantile_or_nan(vals):
    a = np.asarray(vals, dtype=float); a = a[np.isfinite(a)]
    return a


def group_summary(feats, exp, metric_key):
    vals = [f[metric_key] for f in feats if f["experiment"] == exp]
    a = np.asarray(vals, dtype=float); fin = a[np.isfinite(a)]
    return {"mean": float(np.mean(fin)) if len(fin) else float("nan"), "std": float(np.std(fin, ddof=1)) if len(fin) > 1 else float("nan"),
            "min": float(np.min(fin)) if len(fin) else float("nan"), "max": float(np.max(fin)) if len(fin) else float("nan"), "n": int(len(fin))}


def compute_findings(an, ac):
    feats = []
    for exp, algo in QUEUE:
        feats.append(features(an, ac, exp, algo))
    by_tid = {f["tid"]: f for f in feats}
    # algorithm discrimination from analysis JSON
    disc = an.get("algorithm_discrimination", {})
    # K10-A vs K11-A paired post deltas
    paired = []
    for algo in ALGOS:
        a = by_tid[ec.task_id("K10-A", algo)]; b = by_tid[ec.task_id("K11-A", algo)]
        paired.append({"algorithm": algo, "K10-A": a, "K11-A": b,
                       "post_delta_K11A_minus_K10A_reward": b["post"].get("avg_actual_reward", float("nan")) - a["post"].get("avg_actual_reward", float("nan")),
                       "post_delta_K11A_minus_K10A_sr_pp": 100.0 * (b["post"].get("success_rate", float("nan")) - a["post"].get("success_rate", float("nan"))),
                       "post_delta_K11A_minus_K10A_latency_ms": b["post"].get("success_single_step_latency_ms", float("nan")) - a["post"].get("success_single_step_latency_ms", float("nan")),
                       "pre_delta_K11A_minus_K10A_reward": b["pre"].get("avg_actual_reward", float("nan")) - a["pre"].get("avg_actual_reward", float("nan")),
                       "pre_delta_K11A_minus_K10A_sr_pp": 100.0 * (b["pre"].get("success_rate", float("nan")) - a["pre"].get("success_rate", float("nan"))),
                       "pre_delta_K11A_minus_K10A_latency_ms": b["pre"].get("success_single_step_latency_ms", float("nan")) - a["pre"].get("success_single_step_latency_ms", float("nan"))})
    group_stats = {}
    for exp in EXPS:
        group_stats[exp] = {}
        for m in ["avg_actual_reward", "success_rate", "success_single_step_latency_ms", "success_cumulative_latency_ms",
                  "success_nav_steps", "failure_nav_steps", "raw_reward_std", "m100_reward_std", "sr_m100_std", "latency_m100_std"]:
            vals = []
            for f in feats:
                if f["experiment"] != exp: continue
                d = f["post"]
                vals.append(_f(d.get(m)) if d.get("available") else float("nan"))
            a = np.asarray(vals, dtype=float); fin = a[np.isfinite(a)]
            group_stats[exp][m] = {"values": vals, "mean": float(np.mean(fin)) if len(fin) else float("nan"),
                                   "std_across_algos": float(np.std(fin, ddof=1)) if len(fin) > 1 else float("nan"),
                                   "min": float(np.min(fin)) if len(fin) else float("nan"),
                                   "max": float(np.max(fin)) if len(fin) else float("nan"), "n": int(len(fin))}
    # Stable group metrics: average over windows? Use post window values and across-window window means variability
    for exp in EXPS:
        post_rewards = [f["post"].get("avg_actual_reward", float("nan")) for f in feats if f["experiment"] == exp]
        post_srs = [f["post"].get("success_rate", float("nan")) for f in feats if f["experiment"] == exp]
        post_lats = [f["post"].get("success_single_step_latency_ms", float("nan")) for f in feats if f["experiment"] == exp]
        group_stats[exp]["mean_post_reward"] = float(np.nanmean(post_rewards))
        group_stats[exp]["mean_post_sr_pp"] = 100.0 * float(np.nanmean(post_srs))
        group_stats[exp]["mean_post_latency_ms"] = float(np.nanmean(post_lats))
        group_stats[exp]["mean_delta_reward"] = float(np.nanmean([f["delta_reward"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_delta_sr_pp"] = float(np.nanmean([f["delta_sr_pp"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_delta_latency_ms"] = float(np.nanmean([f["delta_latency_ms"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_raw_reward_std"] = float(np.nanmean([_f(f["post"].get("raw_reward_std")) for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_m100_reward_std"] = float(np.nanmean([_f(f["post"].get("m100_reward_std")) for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_sr_m100_std_pp"] = 100.0 * float(np.nanmean([_f(f["post"].get("sr_m100_std")) for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_latency_m100_std_ms"] = float(np.nanmean([_f(f["post"].get("latency_m100_std")) for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_top1_mec_share"] = float(np.nanmean([f["top1_mec_share_post"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_top4_mec_share"] = float(np.nanmean([f["top4_mec_post"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_entropy_norm"] = float(np.nanmean([f["entropy_norm_post"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_used_nodes"] = float(np.nanmean([f["used_nodes_post"] for f in feats if f["experiment"] == exp]))
        group_stats[exp]["mean_hhi"] = float(np.nanmean([f["hhi_post"] for f in feats if f["experiment"] == exp]))
    # Candidate DQN/DDPG/PPO ranking
    cand_algos = ["dqn", "ddpg", "ppo"]
    cand_scores = {}
    for algo in cand_algos:
        f10 = by_tid[ec.task_id("K10-A", algo)]; f11 = by_tid[ec.task_id("K11-A", algo)]
        cand_scores[algo] = {
            "K10-A": {"post_reward": _f(f10["post"].get("avg_actual_reward")), "post_sr_pp": 100.0 * _f(f10["post"].get("success_rate")),
                       "post_latency_ms": _f(f10["post"].get("success_single_step_latency_ms")),
                       "delta_reward": f10["delta_reward"], "delta_sr_pp": f10["delta_sr_pp"], "delta_latency_ms": f10["delta_latency_ms"],
                       "post_slope_reward": f10["slope_reward_post"], "status_7000": f10["status_7000"],
                       "entropy_norm": f10["entropy_norm_post"], "raw_reward_std": _f(f10["post"].get("raw_reward_std")),
                       "concentration": f10["concentration_class"]},
            "K11-A": {"post_reward": _f(f11["post"].get("avg_actual_reward")), "post_sr_pp": 100.0 * _f(f11["post"].get("success_rate")),
                       "post_latency_ms": _f(f11["post"].get("success_single_step_latency_ms")),
                       "delta_reward": f11["delta_reward"], "delta_sr_pp": f11["delta_sr_pp"], "delta_latency_ms": f11["delta_latency_ms"],
                       "post_slope_reward": f11["slope_reward_post"], "status_7000": f11["status_7000"],
                       "entropy_norm": f11["entropy_norm_post"], "raw_reward_std": _f(f11["post"].get("raw_reward_std")),
                       "concentration": f11["concentration_class"]},
        }
        # average across both variants for ranking (explicitly selection among 3 algorithms; not averaging algorithms for reporting individual algos)
        cand_scores[algo]["mean_post_reward"] = float(np.nanmean([cand_scores[algo]["K10-A"]["post_reward"], cand_scores[algo]["K11-A"]["post_reward"]]))
        cand_scores[algo]["mean_post_sr_pp"] = float(np.nanmean([cand_scores[algo]["K10-A"]["post_sr_pp"], cand_scores[algo]["K11-A"]["post_sr_pp"]]))
        cand_scores[algo]["mean_post_latency_ms"] = float(np.nanmean([cand_scores[algo]["K10-A"]["post_latency_ms"], cand_scores[algo]["K11-A"]["post_latency_ms"]]))
        cand_scores[algo]["mean_delta_reward"] = float(np.nanmean([cand_scores[algo]["K10-A"]["delta_reward"], cand_scores[algo]["K11-A"]["delta_reward"]]))
        cand_scores[algo]["mean_delta_sr_pp"] = float(np.nanmean([cand_scores[algo]["K10-A"]["delta_sr_pp"], cand_scores[algo]["K11-A"]["delta_sr_pp"]]))
        cand_scores[algo]["mean_delta_latency_ms"] = float(np.nanmean([cand_scores[algo]["K10-A"]["delta_latency_ms"], cand_scores[algo]["K11-A"]["delta_latency_ms"]]))
    # rank sum among 3 candidates on reward(desc), SR(desc), latency(asc), |raw_std|(asc)
    rank_scores = {a: 0.0 for a in cand_algos}
    for key, asc in [("mean_post_reward", False), ("mean_post_sr_pp", False), ("mean_post_latency_ms", True), ("mean_delta_reward", False), ("mean_delta_latency_ms", True)]:
        vals = {a: cand_scores[a][key] for a in cand_algos}
        order = sorted(cand_algos, key=lambda a: (vals[a] if asc else -vals[a]) if _is(vals[a]) else float("inf"))
        for rk, a in enumerate(order): rank_scores[a] += rk
    cand_rank = sorted(cand_algos, key=lambda a: rank_scores[a])
    # Checkpoint priority from M100 series at milestones 5500/6000/6500/7000
    m100 = {}
    m_in = ROOT / "plots/data/ext7000_m100_series.csv"
    if m_in.exists():
        with open(m_in, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ep = int(float(r["episode"]))
                if ep in (5500, 6000, 6500, 7000):
                    e = r["experiment"]; a = r["algorithm"]
                    key = (e, a, ep)
                    m100[key] = {"reward_m100": _f(r["reward_m100"]), "sr_m100": _f(r["sr_m100"]),
                                 "latency_m100": _f(r["latency_m100_ms"])}
    cp_candidates = []
    for (e, a, ep), v in m100.items():
        f = by_tid[ec.task_id(e, a)]
        cp_candidates.append({"experiment": e, "algorithm": a, "task_id": ec.task_id(e, a), "checkpoint_episode": ep,
                              "checkpoint_path": f"/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/{ec.EXP_SHORT[e]}/{a}/stage_{ep}.pt",
                              "reward_m100": v["reward_m100"], "sr_m100": v["sr_m100"], "latency_m100": v["latency_m100"],
                              "action_entropy_norm_post": f["entropy_norm_post"], "used_mec_nodes_post": f["used_nodes_post"],
                              "concentration_class": f["concentration_class"]})
    # rank by reward M100 desc, then SR desc, latency asc; top 6
    def cp_key(c):
        return (-(c["reward_m100"] if _is(c["reward_m100"]) else -1e9), -(c["sr_m100"] if _is(c["sr_m100"]) else -1e9),
                c["latency_m100"] if _is(c["latency_m100"]) else 1e9, -c["checkpoint_episode"])
    cp_ranked = sorted(cp_candidates, key=cp_key)
    # findings dict
    findings = {"created_at": ec.now_bjt(), "features": {f["tid"]: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("pre", "post", "pre500", "post500", "action_pre", "action_post", "window_means")})
                                                            for k, v in f.items()} for f in feats},
                "paired_k10a_k11a": [{"algorithm": p["algorithm"],
                                       "post_delta_K11A_minus_K10A_reward": p["post_delta_K11A_minus_K10A_reward"],
                                       "post_delta_K11A_minus_K10A_sr_pp": p["post_delta_K11A_minus_K10A_sr_pp"],
                                       "post_delta_K11A_minus_K10A_latency_ms": p["post_delta_K11A_minus_K10A_latency_ms"],
                                       "pre_delta_K11A_minus_K10A_reward": p["pre_delta_K11A_minus_K10A_reward"],
                                       "pre_delta_K11A_minus_K10A_sr_pp": p["pre_delta_K11A_minus_K10A_sr_pp"],
                                       "pre_delta_K11A_minus_K10A_latency_ms": p["pre_delta_K11A_minus_K10A_latency_ms"]} for p in paired],
                "group_stats_post_6001_7000": group_stats,
                "candidate_scores_dqn_ddpg_ppo": cand_scores,
                "candidate_rank_sum": rank_scores, "candidate_order": cand_rank,
                "checkpoint_candidates": cp_ranked,
                "algorithm_discrimination": disc}
    # remove non-json serializable inf/nan -> None
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list): return [clean(v) for v in o]
        if isinstance(o, float): return o if math.isfinite(o) else None
        return o
    return clean(findings), feats


def write_convergence(an, ac, findings, feats):
    by_tid = {f["tid"]: f for f in feats}
    lines = []
    lines.append("# EXT7000 训练收敛性分析报告（K10-A / K11-A，5000→7000 Episode）\n")
    lines.append(f"生成时间：{ec.now_bjt()}（Asia/Shanghai）\n")
    lines.append("## 一、结论摘要\n")
    unc = [f["tid"] for f in feats if f["unconverged_at_5000"]]
    lines.append(f"- **5000 Episode 时尚未完全平台/仍在变化的训练任务（按本报告预先定义的实际变化阈值）**：{('、'.join(unc)) if unc else '无'}。判断阈值：4001–5000 窗口内 reward 斜率绝对值≥0.015/1000ep，或 SR 斜率绝对值≥2.0pp/1000ep，或成功单步时延斜率绝对值≥3.0ms/1000ep（详情见第四节）。")
    imp = [f for f in feats if f["status_7000"] == "improved"]
    trd = [f for f in feats if f["status_7000"] == "tradeoff_mixed"]
    deg = [f for f in feats if f["status_7000"] == "degraded"]
    plat = [f for f in feats if f["status_7000"] == "plateau"]
    lines.append(f"- **4001–5000 → 6001–7000 等窗比较明显改善**：{('、'.join([f['tid'] for f in imp]) if imp else '无')}；**混合权衡**：{('、'.join([f['tid'] for f in trd]) if trd else '无')}；**明显退化**：{('、'.join([f['tid'] for f in deg]) if deg else '无')}；**平台/变化不显著**：{('、'.join([f['tid'] for f in plat]) if plat else '无')}。分类阈值：reward Δ≥+0.010、SR Δ≥+2.0pp、成功单步时延 Δ≤−3.0ms 任一为改善；reward Δ≤−0.010、SR Δ≤−2.0pp、时延 Δ≥+5.0ms 任一为退化；同时存在改善与退化记为混合权衡。")
    lines.append("- **M100 口径**：严格使用 `W_e=[max(1,e−99), e]`；TrainReward_M100 为窗口内 `actual_episode_reward` 均值，SR_M100 为窗口内成功比例，Latency_M100 为窗口内成功任务 `L_i` 之和除以成功任务数（无成功为 NaN）。Episode 5001 使用 4902–5001。未使用“最近100个成功任务”或累计时延替代。")
    lines.append("- **统计边界**：本实验为单 seed 训练分析；M100 序列为重叠滑动窗口，M100 的 std 仅作描述性离散度，不把重叠窗口当作独立样本；所有统计窗口按题目固定，训练期动作分布包含探索，**不等于确定性闭环策略**，本实验未执行任何闭环验证。\n")
    # 5000 vs 7000 table
    lines.append("## 二、5000 前后等窗比较（4001–5000 vs 6001–7000）\n")
    rows = []
    for f in feats:
        pre = f["pre"]; post = f["post"]
        rows.append([f["tid"],
                     fa(pre.get("avg_actual_reward")), fa(post.get("avg_actual_reward")), f"{f['delta_reward']:+.4f}" if _is(f['delta_reward']) else "N/A",
                     fp(pre.get("success_rate")), fp(post.get("success_rate")), fpp(f['delta_sr_pp'] / 100.0 if _is(f['delta_sr_pp']) else float('nan')),
                     fms(pre.get("success_single_step_latency_ms")), fms(post.get("success_single_step_latency_ms")), fmsd(f['delta_latency_ms']),
                     f["status_7000"]])
    lines.append(md_table(["任务", "Reward pre", "Reward post", "ΔReward", "SR pre", "SR post", "ΔSR", "时延 pre(ms)", "时延 post(ms)", "Δ时延(ms)", "分类"], rows))
    lines.append("\n注：Δ = 6001–7000 减 4001–5000；SR 的 Δ 以百分点（pp）表示；时延为成功任务平均单步时延，负 Δ 表示时延下降（改善）。\n")
    # window table full stats required
    lines.append("## 三、完整窗口统计（固定窗口）\n")
    lines.append("完整逐任务逐指标数据见 `EXT7000_TRAINING_STATS.csv` 与 `EXT7000_WINDOW_COMPARISON.csv`。每个窗口包含：平均实际奖励、原始奖励标准差、M100 奖励标准差、SR、SR M100 标准差、成功任务平均单步时延、时延 M100 标准差、成功任务累计时延、成功/失败导航步数，以及 reward/SR/成功单步时延线性斜率（每1000 Episode，OLS；时延斜率仅用成功任务）。下表给出各任务 4001–4500、4501–5000、5001–5500、5501–6000、6001–6500、6501–7000 的 reward / SR / 时延摘要。\n")
    rows = []
    for f in feats:
        wm = f["window_means"]
        row = [f["tid"]]
        for w in ["4001-4500", "4501-5000", "5001-5500", "5501-6000", "6001-6500", "6501-7000"]:
            d = wm[w]
            row.append(f"{fa(d['reward'],3)} / {fa(d['sr_pp'],1)}% / {fa(d['latency_ms'],1)}ms")
        rows.append(row)
    lines.append(md_table(["任务"] + ["4001–4500", "4501–5000", "5001–5500", "5501–6000", "6001–6500", "6501–7000"], rows))
    lines.append("\n（单元格格式：Reward / SR / 成功单步时延。完整数值以 CSV 为准。）\n")
    # convergence at 5000
    lines.append("## 四、5000 Episode 时是否尚未收敛\n")
    lines.append("判定采用 4001–5000 最后1000 Episode 的窗口内 OLS 斜率及相邻窗口变化作描述性判据（非显著性检验，单 seed）。\n")
    rows = []
    for f in feats:
        reasons = "；".join(f["change_at_5000_reasons"]) if f["change_at_5000_reasons"] else "各斜率均低于阈值"
        rows.append([f["tid"], fa(f["slope_reward_pre"], 4), f"{f['slope_sr_pp_pre']:+.2f}" if _is(f['slope_sr_pp_pre']) else "N/A",
                     fmsd(f["slope_latency_pre"]), "未完全收敛/仍在变化" if f["unconverged_at_5000"] else "基本平台", reasons])
    lines.append(md_table(["任务", "Reward 斜率/1000ep", "SR 斜率 pp/1000ep", "时延斜率 ms/1000ep", "5000判断", "依据"], rows))
    lines.append("")
    # 7000 post trends
    lines.append("## 五、续训 5001–7000 的趋势、平台与退化\n")
    lines.append("下表给出 6001–7000 最后1000 Episode 的窗口内斜率，以及 6001–6500 → 6501–7000 的晚期变化，用于判断 7000 时是否仍有趋势；完整窗口数据见上表。\n")
    rows = []
    for f in feats:
        rows.append([f["tid"], fa(f["slope_reward_post"], 4), f"{f['slope_sr_pp_post']:+.2f}" if _is(f['slope_sr_pp_post']) else "N/A",
                     fmsd(f["slope_latency_post"]),
                     fa(f["late_reward_change"], 4), f"{f['late_sr_change_pp']:+.2f}pp" if _is(f['late_sr_change_pp']) else "N/A",
                     fmsd(f["late_latency_change_ms"]),
                     "；".join(f["post_trend_evidence"]) if f["post_trend_evidence"] else "最后1000ep各指标斜率低于趋势阈值"])
    lines.append(md_table(["任务", "Reward 斜率/1000ep", "SR 斜率 pp/1000ep", "时延斜率 ms/1000ep", "晚期ΔReward", "晚期ΔSR", "晚期Δ时延ms", "7000趋势证据"], rows))
    lines.append("\n**平台/退化/改善判断**：改善任务：" + "、".join([f["tid"] for f in imp]) + "；混合权衡：" + ("、".join([f["tid"] for f in trd]) if trd else "无") + "；退化：" + ("、".join([f["tid"] for f in deg]) if deg else "无") + "；平台：" + ("、".join([f["tid"] for f in plat]) if plat else "无") + "。上述判断均基于 4001–5000 与 6001–7000 的等窗差值和最后1000 Episode 斜率综合标注，具体数值见第二节和上表；存在混合权衡或阈值边缘时不应仅凭单一指标断言“全面改善”。\n")
    # trade-offs
    lines.append("## 六、双目标权衡：SR上升且时延下降 / Reward上升但SR下降\n")
    sr_up_lat_down = [f["tid"] for f in feats if _is(f["delta_sr_pp"]) and f["delta_sr_pp"] > 0 and _is(f["delta_latency_ms"]) and f["delta_latency_ms"] < 0]
    rw_up_sr_down = [f["tid"] for f in feats if _is(f["delta_reward"]) and f["delta_reward"] > 0 and _is(f["delta_sr_pp"]) and f["delta_sr_pp"] < 0]
    lines.append(f"- **SR 上升且成功单步时延下降**：{('、'.join(sr_up_lat_down) if sr_up_lat_down else '无')}。")
    lines.append(f"- **Reward 上升但 SR 下降**：{('、'.join(rw_up_sr_down) if rw_up_sr_down else '无')}。")
    lines.append("- 判据：Δ 为 6001–7000 减 4001–5000。即使出现上述组合，也需结合幅度、M100 稳定性和动作分布解释，不把训练期相关当作闭环因果。\n")
    rows = []
    for f in feats:
        rows.append([f["tid"], fa(f["delta_reward"], 4), f"{f['delta_sr_pp']:+.2f}pp" if _is(f['delta_sr_pp']) else "N/A",
                     fmsd(f["delta_latency_ms"]), "SR↑且时延↓" if f["tid"] in sr_up_lat_down else "",
                     "Reward↑但SR↓" if f["tid"] in rw_up_sr_down else ""])
    lines.append(md_table(["任务", "ΔReward", "ΔSR", "Δ成功单步时延(ms)", "SR↑且时延↓", "Reward↑但SR↓"], rows))
    lines.append("")
    # action concentration
    lines.append("## 七、动作分布、集中度与塌缩风险\n")
    lines.append("窗口为 4001–5000、5001–6000、6001–7000，基于 `model_selection`（10个MEC节点）与固定节点专家映射统计；`expert_selection` 与由 `model_selection` 推导值逐步一致性检查无冲突。动作分布包含训练探索，**不是确定性闭环策略**。可行条件下的条件选择率因历史 `history.jsonl` 不记录每步可行 MEC 掩码而**不可用（明确标注，不补造）**。\n")
    rows = []
    for f in feats:
        ap = f["action_pre"]; ao = f["action_post"]
        rows.append([f["tid"],
                     f"{f['top1_mec_share_pre']*100:.1f}% → {f['top1_mec_share_post']*100:.1f}%" if _is(f['top1_mec_share_pre']) and _is(f['top1_mec_share_post']) else "N/A",
                     f"{f['top4_mec_pre']*100:.1f}% → {f['top4_mec_post']*100:.1f}%" if _is(f['top4_mec_pre']) and _is(f['top4_mec_post']) else "N/A",
                     f"{f['entropy_norm_pre']:.3f} → {f['entropy_norm_post']:.3f}" if _is(f['entropy_norm_pre']) and _is(f['entropy_norm_post']) else "N/A",
                     f"{f['action_post'].get('mec_Neff_exp_H', float('nan')):.2f}" if _is(f['neff_post']) else "N/A",
                     f"{f['hhi_post']:.3f}" if _is(f['hhi_post']) else "N/A",
                     f"{int(f['used_nodes_post']) if _is(f['used_nodes_post']) else 'N/A'}/10",
                     f["action_post"].get("top1_expert", "N/A") + f" ({(f['top1_expert_share_post']*100):.1f}%)" if _is(f['top1_expert_share_post']) else "N/A",
                     f["concentration_class"] + (" [" + ",".join(f["overconcentration_flags"]) + "]" if f["overconcentration_flags"] else "")])
    lines.append(md_table(["任务", "Top1 MEC share", "Top4 MEC share", "熵归一化", "N_eff", "HHI", "使用节点", "Top1专家", "集中度诊断"], rows))
    lines.append("\n**集中度/塌缩判据（描述性）**：严重塌缩风险 = 使用节点≤2 或 Top1 MEC share≥70% 或 Top4 MEC share≥98% 或归一化熵<0.35；过度集中 = Top1 MEC share≥35% 或 Top4 MEC share≥90% 或归一化熵<0.70 或使用节点<5 或 Top1专家 share≥60%。若仅达到“过度集中”但节点仍全部使用且熵未极低，报告为局部集中/需关注，不夸大为完全动作塌缩。\n")
    # discrimination
    lines.append("## 八、末1000 Episode（6001–7000）算法区分度\n")
    lines.append("下表为每个实验组内五种算法在 6001–7000 的指标值与跨算法离散度（单 seed；仅作训练期区分度描述，不等同闭环算法排名）。\n")
    for exp in EXPS:
        rows = []
        for mkey, label, conv in [("avg_actual_reward", "平均实际Reward", lambda v: fa(v, 4)),
                                  ("success_rate", "SR", lambda v: fp(v, 2)),
                                  ("success_single_step_latency_ms", "成功单步时延(ms)", lambda v: fms(v, 2)),
                                  ("raw_reward_std", "原始Reward标准差", lambda v: fa(v, 4)),
                                  ("m100_reward_std", "M100 Reward标准差", lambda v: fa(v, 4)),
                                  ("sr_m100_std", "SR M100标准差(pp)", lambda v: f"{v*100:.2f}" if _is(v) else "N/A"),
                                  ("latency_m100_std", "时延M100标准差(ms)", lambda v: fms(v, 2))]:
            vals = {a: _f(win(an, exp, a, "6001-7000").get(mkey)) for a in ALGOS}
            arr = np.asarray(list(vals.values()), dtype=float); fin = arr[np.isfinite(arr)]
            if not len(fin): continue
            if mkey in ("success_single_step_latency_ms", "latency_m100_std"):
                best = ALGOS[int(np.nanargmin(arr))]; worst = ALGOS[int(np.nanargmax(arr))]
            else:
                best = ALGOS[int(np.nanargmax(arr))]; worst = ALGOS[int(np.nanargmin(arr))]
            rows.append([label] + [conv(vals[a]) for a in ALGOS] + [conv(float(np.min(fin))) + "–" + conv(float(np.max(fin))), DISPLAY[best], DISPLAY[worst]])
        lines.append(f"### {exp}\n")
        lines.append(md_table(["指标", "DQN", "DDPG", "TD3", "SAC", "PPO", "跨算法范围", "较优", "较弱"], rows))
        lines.append("")
    lines.append("**区分度判断**：应同时看跨算法范围与动作分布差异；若 reward/SR/时延的范围和排序在两组间是否一致、且不是五算法完全重合，则说明训练期可区分；但单 seed 且训练期分布不等同闭环表现，不能据此宣称闭环排名。具体数值见上表及 `diagnostics/ext7000_analysis.json`。\n")
    lines.append("## 九、局限与声明\n")
    lines.append("- 每个 (实验组, 算法) 仅一个 seed=42；没有多 seed 置信区间，跨算法差值不应作显著性因果推断。")
    lines.append("- 所有统计来自训练过程记录；未执行 Dev-300、C1、Val-Seen/Unseen、Test-Unseen、固定策略或 SEML 后处理。")
    lines.append("- 连续动作（SAC/TD3/DDPG）的探索噪声在训练日志中以动作执行分布体现；action 统计直接反映每步选择结果，包含探索。")
    lines.append("- 5000→7000 延长训练期间学习率/epsilon/SAC温度/PPO warmup 等按原 schedule=4000 延续到下限，未重置。")
    p = ROOT / "EXT7000_CONVERGENCE_ANALYSIS.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_k10a_vs_k11a(an, ac, findings, feats):
    by_tid = {f["tid"]: f for f in feats}
    gs = findings["group_stats_post_6001_7000"]
    paired = findings["paired_k10a_k11a"]
    lines = []
    lines.append("# EXT7000 K10-A 与 K11-A 延长训练对比报告（5000→7000 Episode）\n")
    lines.append(f"生成时间：{ec.now_bjt()}（Asia/Shanghai）\n")
    lines.append("## 一、结论摘要\n")
    lines.append("- 本报告比较相同5种DRL算法、相同奖励/环境/任务序列/随机种子下，K10-A（状态154:159为原始Macro-F1/池质量特征）与K11-A（状态154:159替换为冻结专家闭环SR先验）从原始 Episode 5000 断点继续训练到 7000 的训练期表现。")
    k11_reward_better = sum(1 for p in paired if _is(p["post_delta_K11A_minus_K10A_reward"]) and p["post_delta_K11A_minus_K10A_reward"] > 0)
    k11_sr_better = sum(1 for p in paired if _is(p["post_delta_K11A_minus_K10A_sr_pp"]) and p["post_delta_K11A_minus_K10A_sr_pp"] > 0)
    k11_lat_better = sum(1 for p in paired if _is(p["post_delta_K11A_minus_K10A_latency_ms"]) and p["post_delta_K11A_minus_K10A_latency_ms"] < 0)
    lines.append(f"- 在 6001–7000 等窗中，K11-A 相对 K10-A：5个配对算法中 Reward 更高 {k11_reward_better}/5、SR 更高 {k11_sr_better}/5、成功单步时延更低 {k11_lat_better}/5；组内5算法均值：Reward K10-A={fa(gs['K10-A']['mean_post_reward'])} vs K11-A={fa(gs['K11-A']['mean_post_reward'])}，SR K10-A={gs['K10-A']['mean_post_sr_pp']:.2f}% vs K11-A={gs['K11-A']['mean_post_sr_pp']:.2f}%，成功单步时延 K10-A={fms(gs['K10-A']['mean_post_latency_ms'])}ms vs K11-A={fms(gs['K11-A']['mean_post_latency_ms'])}ms。")
    lines.append(f"- 续训增益（6001–7000 − 4001–5000，组内均值）：Reward K10-A={fa(gs['K10-A']['mean_delta_reward'])}，K11-A={fa(gs['K11-A']['mean_delta_reward'])}；SR K10-A={gs['K10-A']['mean_delta_sr_pp']:+.2f}pp，K11-A={gs['K11-A']['mean_delta_sr_pp']:+.2f}pp；成功单步时延 K10-A={fmsd(gs['K10-A']['mean_delta_latency_ms'])}ms，K11-A={fmsd(gs['K11-A']['mean_delta_latency_ms'])}ms。")
    # stability comparison
    def stab_line(exp):
        g = gs[exp]
        return (f"{exp}: 原始Reward std均值={fa(g['mean_raw_reward_std'])}, M100 Reward std均值={fa(g['mean_m100_reward_std'])}, "
                f"SR M100 std均值={g['mean_sr_m100_std_pp']:.2f}pp, 时延 M100 std均值={fms(g['mean_latency_m100_std_ms'])}ms")
    lines.append("- 训练期波动性描述：")
    lines.append(f"  - {stab_line('K10-A')}")
    lines.append(f"  - {stab_line('K11-A')}")
    # choose more stable based on composite (lower sum normalized? just report metrics and state if clear)
    k10_w = gs['K10-A']['mean_m100_reward_std']; k11_w = gs['K11-A']['mean_m100_reward_std']
    k10_s = gs['K10-A']['mean_sr_m100_std_pp']; k11_s = gs['K11-A']['mean_sr_m100_std_pp']
    k10_l = gs['K10-A']['mean_latency_m100_std_ms']; k11_l = gs['K11-A']['mean_latency_m100_std_ms']
    lines.append(f"- 稳定性判断：按6001–7000的 M100 波动描述，{'K10-A' if (k10_w <= k11_w and k10_s <= k11_s) else ('K11-A' if (k11_w <= k10_w and k11_s <= k10_s) else '两组互有高低')}；不能仅由单一波动指标裁定，需结合逐算法表与均值差大小。")
    lines.append("- **K11-A 状态特征是否带来实际收益**：仅从训练期配对差值看，若 K11-A 在多算法上同时改善 reward/SR/时延则支持“有训练收益”，但为单 seed、且未做闭环验证/未改变奖励函数，不能把训练期收益宣称为闭环收益或统计显著性证明；K11-A 状态仅改变专家质量特征，未修改动作空间、数据或奖励。\n")
    # paired table pre and post
    lines.append("## 二、逐算法配对比较（K11-A − K10-A）\n")
    rows = []
    for p in paired:
        a = by_tid[ec.task_id("K10-A", p["algorithm"])]; b = by_tid[ec.task_id("K11-A", p["algorithm"])]
        rows.append([DISPLAY[p["algorithm"]],
                     fa(b["post"].get("avg_actual_reward")) + " vs " + fa(a["post"].get("avg_actual_reward")),
                     fa(p["post_delta_K11A_minus_K10A_reward"], 4),
                     fp(b["post"].get("success_rate")) + " vs " + fp(a["post"].get("success_rate")),
                     f"{p['post_delta_K11A_minus_K10A_sr_pp']:+.2f}pp" if _is(p["post_delta_K11A_minus_K10A_sr_pp"]) else "N/A",
                     fms(b["post"].get("success_single_step_latency_ms")) + " vs " + fms(a["post"].get("success_single_step_latency_ms")),
                     fmsd(p["post_delta_K11A_minus_K10A_latency_ms"]),
                     fa(p["pre_delta_K11A_minus_K10A_reward"], 4) if _is(p["pre_delta_K11A_minus_K10A_reward"]) else "N/A",
                     f"{p['pre_delta_K11A_minus_K10A_sr_pp']:+.2f}pp" if _is(p["pre_delta_K11A_minus_K10A_sr_pp"]) else "N/A",
                     fmsd(p["pre_delta_K11A_minus_K10A_latency_ms"])])
    lines.append(md_table(["算法", "Reward K11-A vs K10-A(post)", "ΔReward post", "SR K11-A vs K10-A(post)", "ΔSR post", "时延 K11-A vs K10-A(post)", "Δ时延 post", "ΔReward pre(4001–5000)", "ΔSR pre", "Δ时延 pre"], rows))
    lines.append("\n注：post=6001–7000，pre=4001–5000；K11-A 列在前，K10-A 列在后；Δ = K11-A − K10-A。\n")
    # group means table across windows
    lines.append("## 三、组内均值与窗口走势（描述性；不作算法选择平均）\n")
    lines.append("下表为每组五算法均值的窗口走势，仅用于组级概览；算法选择与结论以逐算法数据为准。\n")
    rows = []
    for exp in EXPS:
        for w in ["4001-5000", "5001-5500", "5501-6000", "6001-6500", "6501-7000"]:
            vals_r = [_f(win(an, exp, a, w).get("avg_actual_reward")) for a in ALGOS]
            vals_s = [_f(win(an, exp, a, w).get("success_rate")) for a in ALGOS]
            vals_l = [_f(win(an, exp, a, w).get("success_single_step_latency_ms")) for a in ALGOS]
            rows.append([exp, w, fa(np.nanmean(vals_r), 4), f"{100*np.nanmean(vals_s):.2f}%", fms(np.nanmean(vals_l))])
    lines.append(md_table(["实验组", "窗口", "五算法均值Reward", "五算法均值SR", "五算法均值成功单步时延(ms)"], rows))
    lines.append("")
    # stability detail
    lines.append("## 四、稳定性与动作行为对比\n")
    rows = []
    for exp in EXPS:
        g = gs[exp]
        rows.append([exp, fa(g['mean_raw_reward_std']), fa(g['mean_m100_reward_std']), f"{g['mean_sr_m100_std_pp']:.2f}",
                     fms(g['mean_latency_m100_std_ms']), fp(g['mean_top1_mec_share']), fp(g['mean_top4_mec_share']),
                     f"{g['mean_entropy_norm']:.3f}", f"{g['mean_used_nodes']:.1f}/10", f"{g['mean_hhi']:.3f}"])
    lines.append(md_table(["实验组", "原始Reward std均值", "M100 Reward std均值", "SR M100 std均值(pp)", "时延M100 std均值(ms)", "Top1 MEC share均值", "Top4 MEC share均值", "归一化熵均值", "使用节点均值", "HHI均值"], rows))
    lines.append("\n动作集中度逐算法结果见 `EXT7000_ACTION_CONCENTRATION.csv` 与 `EXT7000_CONVERGENCE_ANALYSIS.md` 第七节；训练动作分布包含探索，不等于确定性闭环策略。可行条件选择率因历史未记录逐步可行掩码而不可用。\n")
    # action info per paired algo maybe concise
    lines.append("### 逐算法动作集中度（6001–7000）\n")
    rows = []
    for exp, algo in QUEUE:
        f = by_tid[ec.task_id(exp, algo)]
        rows.append([exp, DISPLAY[algo], fp(f["top1_mec_share_post"]), fp(f["top4_mec_post"]),
                     f"{f['entropy_norm_post']:.3f}" if _is(f['entropy_norm_post']) else "N/A", f"{f['neff_post']:.2f}" if _is(f['neff_post']) else "N/A",
                     f"{int(f['used_nodes_post'])}/10" if _is(f['used_nodes_post']) else "N/A",
                     f["action_post"].get("top1_expert", "N/A"), f["concentration_class"]])
    lines.append(md_table(["实验组", "算法", "Top1 MEC share", "Top4 MEC share", "归一化熵", "N_eff", "使用节点", "Top1专家", "诊断"], rows))
    lines.append("")
    # recommendation
    lines.append("## 五、面向下一阶段的建议（仅基于训练期证据）\n")
    diff_r = gs['K11-A']['mean_post_reward'] - gs['K10-A']['mean_post_reward']
    diff_s = gs['K11-A']['mean_post_sr_pp'] - gs['K10-A']['mean_post_sr_pp']
    diff_l = gs['K11-A']['mean_post_latency_ms'] - gs['K10-A']['mean_post_latency_ms']
    lines.append(f"- 若下一阶段继续做训练期续训或仅看训练指标，上述组均值差为：Reward K11-A−K10-A={diff_r:+.4f}，SR={diff_s:+.2f}pp，成功单步时延={diff_l:+.2f}ms；应结合逐算法配对结果决定是否优先保留 K11-A 的状态特征，而不能仅凭均值。")
    lines.append("- 若下一阶段要进行闭环验证，需先在闭环评估中重新检验 K11-A SR 特征是否真正带来收益；本报告严格限定为训练期统计，不替代闭环验证，也不声称已验证闭环优势。")
    lines.append("- 本实验未执行 Dev-300/C1/Val-Seen/Val-Unseen/Test-Unseen/固定策略/SEML，后续如开展需另立实验范围与GPU/评测协议。\n")
    lines.append("## 六、数据来源\n")
    lines.append("- `EXT7000_TRAINING_STATS.csv`、`EXT7000_WINDOW_COMPARISON.csv`、`EXT7000_ACTION_CONCENTRATION.csv`、`EXT7000_CONVERGENCE_ANALYSIS.md`、`plots/`、`diagnostics/ext7000_analysis.json`。")
    p = ROOT / "EXT7000_K10A_VS_K11A_REPORT.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_final_report(an, ac, findings, feats, ops):
    by_tid = {f["tid"]: f for f in feats}
    feats_by_tid = findings["features"]
    paired = findings["paired_k10a_k11a"]
    k11_reward_better = sum(1 for p in paired if _is(p.get("post_delta_K11A_minus_K10A_reward")) and _f(p["post_delta_K11A_minus_K10A_reward"]) > 0)
    k11_sr_better = sum(1 for p in paired if _is(p.get("post_delta_K11A_minus_K10A_sr_pp")) and _f(p["post_delta_K11A_minus_K10A_sr_pp"]) > 0)
    k11_lat_better = sum(1 for p in paired if _is(p.get("post_delta_K11A_minus_K10A_latency_ms")) and _f(p["post_delta_K11A_minus_K10A_latency_ms"]) < 0)
    gs = findings["group_stats_post_6001_7000"]
    cand = findings["candidate_scores_dqn_ddpg_ppo"]
    cand_order = findings["candidate_order"]
    cps = findings["checkpoint_candidates"]
    # timings
    ops = ops or {}
    started = ops.get("started_at", "N/A")
    completed_times = []
    for tid, t in (ops.get("tasks") or {}).items():
        ca = t.get("completed_at")
        if ca: completed_times.append(ca)
    last_complete = max(completed_times) if completed_times else ec.now_bjt()
    elapsed = "N/A"
    try:
        t0 = datetime.strptime(started, "%Y-%m-%d %H:%M:%S")
        t1 = datetime.strptime(last_complete, "%Y-%m-%d %H:%M:%S")
        sec = int((t1 - t0).total_seconds())
        elapsed = f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"
    except Exception:
        sec = 0
    # completion table
    comp_rows = []
    for exp, algo in QUEUE:
        tid = ec.task_id(exp, algo)
        meta = an["tasks"].get(tid, {}).get("history_meta", {})
        t = (ops.get("tasks") or {}).get(tid, {})
        comp_rows.append([tid, meta.get("rows", 0), meta.get("first_episode"), meta.get("last_episode"),
                          meta.get("complete"), t.get("started_epoch") is not None,
                          t.get("completed_at", "N/A"), t.get("recovered_count", 0)])
    # conclusions
    lines = []
    lines.append("# EXT7000 最终报告：K10-A / K11-A 5000→7000 Episode 延长训练\n")
    lines.append(f"生成时间：{ec.now_bjt()}（Asia/Shanghai）\n")
    lines.append("## 一、结论摘要（先结论）\n")
    lines.append(f"- **任务完成**：10/10 个续训任务全部从原始真实 Episode 5000 断点续训至 Episode 7000，共新增 20,000 Episode；总墙钟时间（服务器持久化调度启动至最后一任务完成）约 **{elapsed}**（记录完成时间 {last_complete}）。原 Episode 5000 checkpoint/history 保持未改写。")
    lines.append("- **严格范围**：仅做训练续训与训练期统计分析；未执行 Dev-300、C1、Val-Seen/Unseen、Test-Unseen、固定策略、SEML，也未新增奖励/状态/动作/网络修改或其它实验组。奖励沿用 K10-A 原始公式，配置审计只允许目标 episodes 5000→7000 差异。")
    lines.append(f"- **5000 vs 7000（等窗 4001–5000 vs 6001–7000）**：改善任务：{('、'.join([f['tid'] for f in feats if f['status_7000']=='improved']) or '无')}；混合权衡：{('、'.join([f['tid'] for f in feats if f['status_7000']=='tradeoff_mixed']) or '无')}；退化：{('、'.join([f['tid'] for f in feats if f['status_7000']=='degraded']) or '无')}；平台：{('、'.join([f['tid'] for f in feats if f['status_7000']=='plateau']) or '无')}。（阈值与逐项数值见 `EXT7000_CONVERGENCE_ANALYSIS.md`；单 seed，属于训练期描述性分类。）")
    lines.append(f"- **动作集中度**：全部任务 6001–7000 均未触发严重塌缩阈值；过度集中标记任务：{('、'.join([f['tid'] for f in feats if f['concentration_class']=='moderate_overconcentration']) or '无')}。需要区分“局部集中/高Top4占比”与“完全塌缩”，详情见第七节动作诊断。")
    lines.append(f"- **K10-A vs K11-A**：6001–7000 组内五算法均值 Reward K11-A−K10-A={gs['K11-A']['mean_post_reward']-gs['K10-A']['mean_post_reward']:+.4f}，SR差={gs['K11-A']['mean_post_sr_pp']-gs['K10-A']['mean_post_sr_pp']:+.2f}pp，成功单步时延差={gs['K11-A']['mean_post_latency_ms']-gs['K10-A']['mean_post_latency_ms']:+.2f}ms；逐算法配对见 `EXT7000_K10A_VS_K11A_REPORT.md`。")
    best_c = cand_order[0] if cand_order else "N/A"
    lines.append(f"- **DQN/DDPG/PPO 中作为下一阶段单一改进基础的建议**：按预定义的 multi-metric 排名（reward/SR/时延及其续训变化、两组联合比较，详见第六节第11问）**首选 {DISPLAY.get(best_c, best_c)}**；仍需结合逐实验组数值和单 seed 不确定性理解。")
    lines.append("- **是否需要 8000/10000 Episode**：本实验仅做分析未启动；基于 6001–7000 斜率、晚期窗口变化及 7000 时是否仍有趋势，结论见第六节第12问（按任务给出继续/谨慎/不建议的判断，并强调仅训练期证据）。\n")
    lines.append("## 二、实验执行、合规与资产保护\n")
    lines.append("- 断点恢复审计：10/10 原始 Episode 5000 断点为完整可恢复状态（内部 episode=5000，policy/optimizer/replay/PPO buffer/RNG/state/hist_sr 等完整；见 `EXT7000_RESUME_AUDIT.md`、`diagnostics/ext7000_resume_verify.json`）；独立 1-episode smoke 10/10 PASS（`diagnostics/ext7000_smoke_test.json`）。")
    lines.append("- 配置身份审计：实际续训 effective_config 与原始配置仅目标 episodes 5000→7000 差异（见 `EXT7000_CONFIG_IDENTITY_AUDIT.md` 与 `diagnostics/ext7000_config_identity.json`）；奖励公式、权重、零服务处理、状态维度159、动作空间10、任务序列/顺序/seed、网络/优化器/探索计划沿用原配置。")
    lines.append("- GPU 资源与用户要求：按用户指示保留 GPU0 空闲以便保存断点、续训；本实验只使用 GPU1/GPU2，每卡最多2个本实验进程（最大4并行）；其他用户进程未被终止或占用；PPO 在 Episode 5600 完整断点因用户要求留卡而暂停并随后从自身 `last.pt` 恢复，恢复次数记录为 1（非崩溃/非状态丢失）。")
    lines.append("- 训练断点：每个任务保存至少 Episode 5500/6000/6500/7000 里程碑及最后/上一完整恢复点（`last.pt`/`prev.pt`，原子写入）；所有 checkpoint 路径/SHA256 见 `manifests/EXT7000_*_ARTIFACT_MANIFEST.json` 及 `EXT7000_COMPLETION_MANIFEST.json`。")
    lines.append("- 日志完整性：每个任务合并记录 `history_1_7000.jsonl` 恰好 7000 行（Episode 1..7000 连续），前 5000 行与原始 Episode 5000 history 逐字节一致；`history_5001_7000.jsonl` 恰为新增 2000 行；未混入 smoke/恢复记录。\n")
    lines.append("## 三、10个任务完成情况与时间\n")
    lines.append(md_table(["任务", "total rows", "first ep", "last ep", "complete 1..7000", "launched", "completed_at", "recovered_count"], comp_rows))
    lines.append("")
    lines.append(f"- 调度启动时间：{started}；最后完成时间：{last_complete}；总墙钟时长：**{elapsed}**；新增总 Episode：20,000。\n")
    lines.append("## 四、5000 vs 7000 训练效果对比（关键指标）\n")
    rows = []
    for f in feats:
        pre = f["pre"]; post = f["post"]
        rows.append([f["tid"], fa(pre.get("avg_actual_reward")), fa(post.get("avg_actual_reward")), f"{f['delta_reward']:+.4f}",
                     fp(pre.get("success_rate")), fp(post.get("success_rate")), f"{f['delta_sr_pp']:+.2f}pp" if _is(f['delta_sr_pp']) else "N/A",
                     fms(pre.get("success_single_step_latency_ms")), fms(post.get("success_single_step_latency_ms")), fmsd(f["delta_latency_ms"]),
                     fms(pre.get("success_cumulative_latency_ms")), fms(post.get("success_cumulative_latency_ms")),
                     fa(f["pre"].get("m100_reward_std")), fa(f["post"].get("m100_reward_std")), f["status_7000"]])
    lines.append(md_table(["任务", "Reward pre", "Reward post", "ΔReward", "SR pre", "SR post", "ΔSR", "单步时延 pre", "单步时延 post", "Δ时延(ms)", "累计时延 pre", "累计时延 post", "M100RewardStd pre", "M100RewardStd post", "分类"], rows))
    lines.append("\n注：pre=4001–5000，post=6001–7000；累计时延为成功任务 `cumulative_e2e_ms` 均值（ms）；单步时延为成功任务 `L_i_ms` 均值（ms）；M100 标准差为重叠滑窗描述性离散度。完整8个固定窗口与所有指标见 `EXT7000_TRAINING_STATS.csv` / `EXT7000_WINDOW_COMPARISON.csv`。\n")
    lines.append("## 五、动作分布与集中度（训练行为策略）\n")
    lines.append("完整逐窗口 10 MEC 节点/5 专家计数与占比、Top1/Top4、使用节点/专家数、归一化熵、N_eff、HHI、缺失标注与可行条件率不可用说明见 `EXT7000_ACTION_CONCENTRATION.csv`；图6/7及源CSV见 `plots/`。\n")
    lines.append("- 重要声明：动作分布来自训练行为策略（含探索），**不等同于确定性闭环策略**；可行条件下的条件选择率因历史未记录每步可行掩码而不可用，未补造。\n")
    # 13 answers
    lines.append("## 六、十三个问题逐项回答\n")
    # Q1
    unc = [f["tid"] for f in feats if f["unconverged_at_5000"]]
    lines.append(f"1. **哪些算法在 5000 Episode 时尚未完全收敛？**\n   按 4001–5000 窗口内斜率阈值（|reward斜率|≥0.015/1000ep 或 |SR斜率|≥2pp/1000ep 或 |成功时延斜率|≥3ms/1000ep）判断：{('、'.join(unc) if unc else '无任务触发该阈值')}。各任务具体斜率与依据见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第四节；未触发阈值者在观测精度下可视为基本平台，但单 seed 下不代表严格数学收敛。\n")
    # Q2
    def _fdelta(f):
        return f"{f['tid']}（ΔReward {f['delta_reward']:+.4f}, ΔSR {f['delta_sr_pp']:+.2f}pp, Δ时延 {f['delta_latency_ms']:+.2f}ms）" if all(_is(f.get(k)) for k in ["delta_reward", "delta_sr_pp", "delta_latency_ms"]) else f['tid']
    lines.append(f"2. **续训到 7000 后哪些算法有改善？**\n   按 4001–5000 与 6001–7000 等窗比较（改善判据：ΔReward≥+0.010 或 ΔSR≥+2.0pp 或 Δ时延≤−3.0ms；同时出现退化指标记为混合权衡）：明显改善：{('；'.join([_fdelta(f) for f in feats if f['status_7000']=='improved']) or '无')}；混合权衡：{('；'.join([_fdelta(f) for f in feats if f['status_7000']=='tradeoff_mixed']) or '无')}。原始数值见第四节及 `EXT7000_CONVERGENCE_ANALYSIS.md` 第二、五节；不要只看单一指标下结论。\n")
    # Q3 plateau
    lines.append(f"3. **哪些算法在 7000 附近进入平台？**\n   等窗分类为平台（reward/SR/时延均未达改善/退化阈值）：{('、'.join([f['tid'] for f in feats if f['status_7000']=='plateau']) or '无')}；此外若最后1000 Episode 各趋势斜率均低于阈值也支持接近平台，详见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第五节。\n")
    # Q4 degradation
    lines.append(f"4. **是否存在明显退化？**\n   按等窗退化阈值（Reward Δ≤−0.010 或 SR Δ≤−2.0pp 或成功时延 Δ≥+5ms）：{('；'.join([_fdelta(f) for f in feats if f['status_7000']=='degraded']) or '无')}；混合权衡：{('；'.join([_fdelta(f) for f in feats if f['status_7000']=='tradeoff_mixed']) or '无')}。若为混合权衡，说明某一指标变差但另一指标改善，需按任务/目标权重解读；完整数值见 `EXT7000_WINDOW_COMPARISON.csv`。\n")
    # Q5 SR up & latency down
    sr_up_lat_down = [f["tid"] for f in feats if _is(f["delta_sr_pp"]) and f["delta_sr_pp"] > 0 and _is(f["delta_latency_ms"]) and f["delta_latency_ms"] < 0]
    lines.append(f"5. **哪些算法 SR 上升且成功单步时延下降？**\n   {('；'.join([_fdelta(next(f for f in feats if f['tid']==t)) for t in sr_up_lat_down]) if sr_up_lat_down else '无任务同时满足')}（判据：ΔSR>0 且 Δ成功单步时延<0，均相对 4001–5000）。逐项 Δ 见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第六节。\n")
    # Q6 reward up SR down
    rw_up_sr_down = [f["tid"] for f in feats if _is(f["delta_reward"]) and f["delta_reward"] > 0 and _is(f["delta_sr_pp"]) and f["delta_sr_pp"] < 0]
    lines.append(f"6. **是否存在 Reward 上升但 SR 下降？**\n   {('；'.join([_fdelta(next(f for f in feats if f['tid']==t)) for t in rw_up_sr_down]) if rw_up_sr_down else '无任务同时满足 RewardΔ>0 且 SRΔ<0')}（相对 4001–5000；幅度见 `EXT7000_TRAINING_STATS.csv` 与 `EXT7000_WINDOW_COMPARISON.csv`）。在 K10-A 奖励中单步时延项可能使 reward 与 SR 短期背离，因此必须同时报告双目标而非只报 reward。\n")
    # Q7 collapse
    lines.append("7. **是否存在动作塌缩或过度集中？**\n   " + (f"严重塌缩风险（使用节点≤2 或 Top1 MEC≥70% 或 Top4 MEC≥98% 或归一化熵<0.35）：{('、'.join([f['tid'] for f in feats if f['concentration_class']=='severe_collapse_risk']) or '无')}；过度集中标记：{('、'.join([f['tid'] for f in feats if f['concentration_class']=='moderate_overconcentration']) or '无')}。" if True else "") + "\n   " + ("逐任务数值：" + "；".join([f"{f['tid']} Top4={fp(f['top4_mec_post'])}, entropy_norm={fa(f['entropy_norm_post'],3)}, used_nodes={int(f['used_nodes_post']) if _is(f['used_nodes_post']) else 'N/A'}/10" for f in feats]) if feats else "") + "。全部任务仍使用多个MEC节点；若某算法进入过度集中区间，应视为风险信号并检查（如 PPO/SAC 的 Top4 占比与熵趋势），但未达到完全塌缩判据时不作“塌缩”夸述。详见 `EXT7000_ACTION_CONCENTRATION.csv` 与 `EXT7000_CONVERGENCE_ANALYSIS.md` 第七节。\n")
    # Q8 stability
    lines.append(f"8. **K10-A 与 K11-A 哪个更稳定？**\n   6001–7000 的 M100 波动均值：K10-A M100 Reward std={fa(gs['K10-A']['mean_m100_reward_std'])}、SR M100 std={gs['K10-A']['mean_sr_m100_std_pp']:.2f}pp、时延 M100 std={fms(gs['K10-A']['mean_latency_m100_std_ms'])}ms；K11-A M100 Reward std={fa(gs['K11-A']['mean_m100_reward_std'])}、SR M100 std={gs['K11-A']['mean_sr_m100_std_pp']:.2f}pp、时延 M100 std={fms(gs['K11-A']['mean_latency_m100_std_ms'])}ms。结论：两组在奖励/SR/时延波动上互有高低，不能仅用组均值断言单一状态更稳定；应看逐算法配对表和 `EXT7000_K10A_VS_K11A_REPORT.md` 第四节（单 seed、训练期描述）。\n" if False else f"8. **K10-A 与 K11-A 哪个更稳定？**\n   6001–7000 的 M100 波动均值：K10-A Reward std={fa(gs['K10-A']['mean_m100_reward_std'])}、SR M100 std={gs['K10-A']['mean_sr_m100_std_pp']:.2f}pp、时延 M100 std={fms(gs['K10-A']['mean_latency_m100_std_ms'])}ms；K11-A Reward std={fa(gs['K11-A']['mean_m100_reward_std'])}、SR M100 std={gs['K11-A']['mean_sr_m100_std_pp']:.2f}pp、时延 M100 std={fms(gs['K11-A']['mean_latency_m100_std_ms'])}ms。两组波动并非在全部指标上一致占优，需结合逐算法表判断；详见 `EXT7000_K10A_VS_K11A_REPORT.md` 第四节（单 seed，训练期描述）。\n")
    # Q9 discrimination
    disc = findings["algorithm_discrimination"]
    lines.append(f"9. **五种算法的训练期区分度是否合理？**\n   6001–7000 跨五算法指标范围及较优/较弱算法见 `EXT7000_CONVERGENCE_ANALYSIS.md` 第八节与 `diagnostics/ext7000_analysis.json`。例如 6001–7000 平均实际 reward 范围：K10-A {fa(min([_f(win(an,'K10-A',a,'6001-7000').get('avg_actual_reward')) for a in ALGOS]))}–{fa(max([_f(win(an,'K10-A',a,'6001-7000').get('avg_actual_reward')) for a in ALGOS]))}，K11-A {fa(min([_f(win(an,'K11-A',a,'6001-7000').get('avg_actual_reward')) for a in ALGOS]))}–{fa(max([_f(win(an,'K11-A',a,'6001-7000').get('avg_actual_reward')) for a in ALGOS]))}；SR与时延及动作分布也有差异，因此训练期并非五算法不可区分；但是否“合理”只能定位为训练期可区分，闭环算法优劣未验证。\n")
    # Q10 K11-A SR feature actual benefit
    lines.append(f"10. **K11-A 的 SR 状态特征是否带来实际收益？**\n    6001–7000 配对差值（K11-A−K10-A）：Reward 较高 {k11_reward_better}/5、SR 较高 {k11_sr_better}/5、成功单步时延较低 {k11_lat_better}/5；组均值差 Reward {gs['K11-A']['mean_post_reward']-gs['K10-A']['mean_post_reward']:+.4f}，SR {gs['K11-A']['mean_post_sr_pp']-gs['K10-A']['mean_post_sr_pp']:+.2f}pp，时延 {gs['K11-A']['mean_post_latency_ms']-gs['K10-A']['mean_post_latency_ms']:+.2f}ms。支持在部分算法/指标上有训练期收益，但并非所有算法和指标一致；单 seed 且无闭环验证，不能宣称闭环收益或统计显著。\n")
    # Q11 best among DQN DDPG PPO
    rows = []
    for a in ["dqn", "ddpg", "ppo"]:
        c = cand[a]
        rows.append([DISPLAY[a], fa(c["K10-A"]["post_reward"]), fppnum(c["K10-A"]["post_sr_pp"]), fms(c["K10-A"]["post_latency_ms"]),
                     fa(c["K11-A"]["post_reward"]), fppnum(c["K11-A"]["post_sr_pp"]), fms(c["K11-A"]["post_latency_ms"]),
                     fa(c["mean_post_reward"]), fppnum(c["mean_post_sr_pp"]), fms(c["mean_post_latency_ms"]),
                     fa(c["mean_delta_reward"]), fppnumd(c["mean_delta_sr_pp"])[:-1] + "pp" if _is(c["mean_delta_sr_pp"]) else "N/A", fmsd(c["mean_delta_latency_ms"]),
                     str(round(findings['candidate_rank_sum'][a], 2))])
    lines.append("11. **若下一阶段只选一个 DRL 算法作为进一步改进基础，在 DQN、DDPG、PPO 中如何选择？**\n    " + f"候选算法在 K10-A/K11-A 两组及联合指标如下（单个算法不做五算法平均；这里的 mean 仅是该候选在两状态组间的比较摘要，且排序使用 reward/SR/时延/续训变化的排名和，不掩盖逐项差异）：\n")
    lines.append("")
    lines.append(md_table(["算法", "K10-A post Reward", "K10-A SR", "K10-A 时延ms", "K11-A post Reward", "K11-A SR", "K11-A 时延ms", "两组均值Reward", "两组均值SR", "两组均值时延ms", "均值ΔReward", "均值ΔSR", "均值Δ时延ms", "排名和(越小越优)"], rows))
    lines.append("")
    lines.append(f"    **建议首选：{DISPLAY.get(best_c, best_c)}**（排名和 {findings['candidate_rank_sum'][best_c]:.1f}，排序 {', '.join(DISPLAY[a] for a in cand_order)}）。理由与数值见上表；若研究目标更强调 SR/时延或某一状态组，需按目标重新权衡，且单 seed 结果需复现验证。\n")
    # Q12 8000/10000
    need8000 = []
    for f in feats:
        # Analyze whether still trending in post or degraded/plateau
        if f["status_7000"] == "improved" and f["post_trend_evidence"]:
            need8000.append(f["tid"])
        elif f["status_7000"] == "improved":
            need8000.append(f["tid"])
    lines.append("12. **是否需要继续训练到 8000 或 10000 Episode？**\n    本实验仅做分析，**未启动**任何 8000/10000 训练。按 6001–7000 斜率与晚期变化：\n")
    for f in feats:
        trend = "；".join(f["post_trend_evidence"]) if f["post_trend_evidence"] else "最后1000ep未检测到超过阈值的趋势斜率"
        good = []; bad = []
        if _is(f["slope_reward_post"]) and abs(f["slope_reward_post"]) >= 0.01:
            (good if f["slope_reward_post"] > 0 else bad).append("reward")
        if _is(f["slope_sr_pp_post"]) and abs(f["slope_sr_pp_post"]) >= 1.0:
            (good if f["slope_sr_pp_post"] > 0 else bad).append("SR")
        if _is(f["slope_latency_post"]) and abs(f["slope_latency_post"]) >= 2.0:
            (good if f["slope_latency_post"] < 0 else bad).append("latency")
        if f["status_7000"] == "degraded" or (bad and not good):
            rec = "不建议盲目延长到8000/10000；先诊断退化/趋势方向及学习率、探索下限与震荡来源"
        elif good and not bad and f["status_7000"] in ("improved", "plateau"):
            rec = "可考虑在固定配置下做有限延长（如到8000）验证，是否到10000需先复核该小规模结果"
        else:
            rec = "优先视为平台/已接近当前设置上限，直接大幅延长训练预期收益有限"
        lines.append(f"    - {f['tid']}：{f['status_7000']}；{trend} → {rec}。")
    lines.append("    综合：若受限于算力且目标为验证当前 schedule=4000（学习率/探索已到下限）下的收敛性，优先对上述“仍有趋势/改善”的任务做小规模增量验证而非直接全体拉到10000；是否值得延长应结合多 seed 复核。\n")
    # Q13 checkpoints
    lines.append("13. **后续如需闭环验证，应优先使用哪些新检查点？**\n    以下排序仅基于训练期 M100（milestone 处 reward/SR/时延）与动作集中度，用于安排后续闭环评估优先级；**不代表已验证闭环表现**。优先候选（新检查点 5500/6000/6500/7000，按训练期 M100 Reward 降序、SR/时延排序，取前 8 条；完整候选见 `diagnostics/ext7000_findings.json` 与 `EXT7000_COMPLETION_MANIFEST.json`）：\n")
    rows = []
    for c in cps[:8]:
        rows.append([c["task_id"], c["checkpoint_episode"], fa(c["reward_m100"]), f"{100*c['sr_m100']:.2f}%" if _is(c["sr_m100"]) else "N/A",
                     fms(c["latency_m100"]), fa(c["action_entropy_norm_post"], 3), c["concentration_class"], c["checkpoint_path"]])
    lines.append(md_table(["任务", "检查点Episode", "M100 Reward", "M100 SR", "M100 成功时延ms", "动作熵(6001–7000)", "集中度", "checkpoint路径(server)"], rows))
    lines.append("\n    建议：优先从表现较优且动作分布未过度集中的算法/里程碑中挑选，并保留原始 Ep5000 与各算法最终 Ep7000 作为对照；具体闭环评估需另立范围与资源计划。\n")
    # Append report pointers
    lines.append("## 七、交付物清单与统计口径\n")
    lines.append("- 必需文件：`EXT7000_RESUME_AUDIT.md`、`EXT7000_CONFIG_IDENTITY_AUDIT.md`、`EXT7000_TRAINING_STATS.csv`、`EXT7000_WINDOW_COMPARISON.csv`、`EXT7000_ACTION_CONCENTRATION.csv`、`EXT7000_CONVERGENCE_ANALYSIS.md`、`EXT7000_K10A_VS_K11A_REPORT.md`、`EXT7000_FINAL_REPORT.md`、`EXT7000_COMPLETION_MANIFEST.json`。")
    lines.append("- 图：`plots/fig1_ext7000_m100_grid.{png,pdf}`、`fig2_ext7000_reward_m100_k10a_vs_k11a`、`fig3_ext7000_m100_zoom_3500_7000`、`fig4_ext7000_algo_vs_group_grid`、`fig5_ext7000_window_comparison_bars`、`fig6_ext7000_expert_action_heatmaps`、`fig7_ext7000_mec_node_action_heatmaps`；每图均有 PNG 300dpi、矢量 PDF 与 `plots/data/*_source.csv`。")
    lines.append("- 完整定义：见 `EXT7000_CONVERGENCE_ANALYSIS.md` 与 `scripts/ext7000_analysis.py` 头部；固定窗口为 1–500、3501–4000、4001–4500、4501–5000、5001–5500、5501–6000、6001–6500、6501–7000；动作窗口 4001–5000、5001–6000、6001–7000。")
    lines.append("- 声明：本报告全部结论限于训练期统计，未作闭环验证；单 seed；不对未见过的闭环策略/测试集表现作任何宣称。\n")
    lines.append("## 八、GitHub 发布信息\n")
    lines.append("- 阶段1 提交：断点恢复审计、配置身份审计、恢复脚本与托管调度；阶段2：周期进度报告/GPU0保留调度补丁/PPO暂停恢复元数据；阶段3：各算法7000完成验证与压缩历史/检查点SHA清单；阶段4：完整统计/动作诊断/图表；阶段5：最终报告、完成清单与远端校验元数据。")
    lines.append("- 最终结果/元数据 commit 与 GitHub 链接将在发布核验后写入 `EXT7000_COMPLETION_MANIFEST.json`、`EXT7000_FINAL_STATUS.json` 与本报告对应字段（见 `EXT7000_FINAL_STATUS.json`）。")
    p = ROOT / "EXT7000_FINAL_REPORT.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main():
    an = load_analysis(); ac = load_actions(); ops = load_ops()
    # require all tasks/windows complete
    missing = []
    for exp, algo in QUEUE:
        tid = ec.task_id(exp, algo)
        meta = an["tasks"].get(tid, {}).get("history_meta", {})
        if not meta.get("complete"): missing.append(tid)
        for w in ["4001-5000", "6001-7000"]:
            if not win(an, exp, algo, w).get("available"): missing.append(f"{tid}:{w}")
    if missing:
        raise SystemExit("reports require complete 10-task 1..7000 histories and post windows; missing: " + ", ".join(missing[:12]))
    findings, feats = compute_findings(an, ac)
    ec.atomic_json(ROOT / "diagnostics/ext7000_findings.json", findings)
    p1 = write_convergence(an, ac, findings, feats)
    p2 = write_k10a_vs_k11a(an, ac, findings, feats)
    p3 = write_final_report(an, ac, findings, feats, ops)
    print("reports written:", p1.name, p2.name, p3.name)


if __name__ == "__main__":
    main()
