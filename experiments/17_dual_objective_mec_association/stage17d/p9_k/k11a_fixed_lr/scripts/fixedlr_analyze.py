#!/usr/bin/env python3
"""Quantitative training analysis for K11-A-FixedLR (no closed-loop tests)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

ROOT = fc.ROOT
DATA = fc.DATA
REPORTS = fc.REPORTS
WINDOWS = [("1-500", 1, 500), ("1501-2000", 1501, 2000),
           ("3501-4000", 3501, 4000), ("4501-5000", 4501, 5000),
           ("last1000", 4001, 5000), ("all_1-5000", 1, 5000)]
METRIC_KEYS = ["n", "n_success", "mean_reward", "sr", "sr_pct", "l_succ_ms", "c_succ_ms"]


def fnum(x, default=None):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def load_history(path, max_ep=5000):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                try:
                    r = json.loads(ln)
                    if int(r.get("episode", 0)) <= max_ep:
                        rows.append(r)
                except Exception:
                    continue
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    return rows


def validate_history(rows, label, require_5000=True):
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps):
        raise RuntimeError(f"{label}: duplicate episodes")
    if require_5000:
        if len(rows) != 5000 or eps != list(range(1, 5001)):
            raise RuntimeError(f"{label}: expected contiguous 1..5000, got n={len(rows)} first={eps[:1]} last={eps[-1:]}")


def episode_metric_row(r):
    succ = bool(r.get("success"))
    L = fnum(r.get("avg_single_step_latency_ms"))
    C = fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms")))
    return {"episode": int(r["episode"]), "reward": fnum(r.get("episode_reward", r.get("actual_episode_reward")), 0.0),
            "success": succ, "L": L, "C": C}


def window_metrics(rows, lo, hi):
    sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
    n = len(sub)
    succ = [r for r in sub if r.get("success")]
    Ls = [fnum(r.get("avg_single_step_latency_ms")) for r in succ]
    Ls = [x for x in Ls if x is not None]
    Cs = [fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms"))) for r in succ]
    Cs = [x for x in Cs if x is not None]
    rew = [fnum(r.get("episode_reward", r.get("actual_episode_reward")), 0.0) for r in sub]
    return {
        "n": n, "n_success": len(succ),
        "mean_reward": float(np.mean(rew)) if n else None,
        "sr": (len(succ) / n) if n else None,
        "sr_pct": (100.0 * len(succ) / n) if n else None,
        "l_succ_ms": float(np.mean(Ls)) if Ls else None,
        "c_succ_ms": float(np.mean(Cs)) if Cs else None,
    }


def m100_curve(rows):
    eps = {int(r["episode"]): r for r in rows}
    out = []
    max_ep = max(eps) if eps else 0
    for e in range(1, max_ep + 1):
        win = [eps[i] for i in range(max(1, e - 99), e + 1) if i in eps]
        if not win:
            continue
        rew = [fnum(r.get("episode_reward", r.get("actual_episode_reward")), 0.0) for r in win]
        succ = [1.0 if r.get("success") else 0.0 for r in win]
        ls = [fnum(r.get("avg_single_step_latency_ms")) for r in win
              if r.get("success") and fnum(r.get("avg_single_step_latency_ms")) is not None]
        out.append({
            "episode": e, "window_n": len(win),
            "reward_m100": float(np.mean(rew)),
            "sr_m100": float(np.mean(succ)),
            "sr_pct_m100": float(100.0 * np.mean(succ)),
            "l_succ_m100_ms": float(np.mean(ls)) if ls else None,
        })
    return out


def late_stats(curve, field, lo=4001, hi=5000):
    sub = [r for r in curve if lo <= int(r["episode"]) <= hi and r.get(field) is not None]
    vals = np.asarray([float(r[field]) for r in sub], float)
    xs = np.asarray([int(r["episode"]) for r in sub], float)
    if len(vals) == 0:
        return {"n": 0, "mean": None, "std": None, "slope_per_episode": None, "r2": None}
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if len(vals) > 1:
        coef = np.polyfit(xs, vals, 1)
        slope = float(coef[0]); pred = np.polyval(coef, xs)
        ss_res = float(np.sum((vals - pred) ** 2)); ss_tot = float(np.sum((vals - vals.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    else:
        slope = None; r2 = None
    return {"n": len(vals), "mean": float(vals.mean()), "std": std,
            "slope_per_episode": slope, "r2": r2}


def action_row(r):
    ms = r.get("model_selection")
    if not isinstance(ms, list) or len(ms) == 0:
        return None
    arr = np.asarray([float(x) for x in ms], float)
    tot = float(arr.sum())
    if tot <= 0:
        return None
    p = arr / tot
    nz = p[p > 0]
    ent = float(-np.sum(nz * np.log(nz)))
    norm_ent = ent / math.log(len(p)) if len(p) > 1 else 0.0
    return {"entropy": ent, "norm_entropy": norm_ent, "max_share": float(p.max()),
            "hhi": float(np.sum(p * p)), "active_nodes": int(np.sum(arr > 0)),
            "top_node": int(np.argmax(p)), "collapse": bool(p.max() >= 0.8 or norm_ent <= 0.3),
            "shares": p.tolist()}


def action_concentration(rows, lo, hi):
    vals = []
    for r in rows:
        if lo <= int(r["episode"]) <= hi:
            a = action_row(r)
            if a:
                vals.append(a)
    if not vals:
        return {"n": 0, "available": False}
    return {
        "n": len(vals), "available": True,
        "entropy_nats_mean": float(np.mean([v["entropy"] for v in vals])),
        "norm_entropy_mean": float(np.mean([v["norm_entropy"] for v in vals])),
        "max_share_mean": float(np.mean([v["max_share"] for v in vals])),
        "max_share_p95": float(np.percentile([v["max_share"] for v in vals], 95)),
        "hhi_mean": float(np.mean([v["hhi"] for v in vals])),
        "active_nodes_mean": float(np.mean([v["active_nodes"] for v in vals])),
        "collapse_episode_count": int(sum(1 for v in vals if v["collapse"])),
        "collapse_episode_ratio": float(np.mean([1.0 if v["collapse"] else 0.0 for v in vals])),
        "top_node_mode": int(np.bincount([v["top_node"] for v in vals], minlength=10).argmax()),
    }


def action_bins(rows, bin_size=100):
    out = []
    max_ep = max((int(r["episode"]) for r in rows), default=0)
    for start in range(1, max_ep + 1, bin_size):
        end = min(max_ep, start + bin_size - 1)
        shares = []
        for r in rows:
            if start <= int(r["episode"]) <= end:
                a = action_row(r)
                if a:
                    shares.append(a["shares"])
        if not shares:
            continue
        mean_shares = np.mean(np.asarray(shares, float), axis=0)
        rec = {"bin_start": start, "bin_end": end, "episode_mid": (start + end) / 2.0, "n_episodes": len(shares)}
        for i in range(10):
            rec[f"node{i}"] = float(mean_shares[i]) if i < len(mean_shares) else 0.0
        out.append(rec)
    return out


def lr_consistency(rows, algo):
    expected_a, expected_c, expected_al = 1e-4, 1e-4, 3e-4
    a = [fnum(r.get("actor_lr")) for r in rows]
    c = [fnum(r.get("critic_lr")) for r in rows]
    al = [fnum(r.get("alpha_lr")) for r in rows] if algo == "sac" else []
    bad_eps = []
    for r in rows:
        ok = (fnum(r.get("actor_lr")) is not None and abs(fnum(r.get("actor_lr")) - expected_a) <= 1e-12 and
              fnum(r.get("critic_lr")) is not None and abs(fnum(r.get("critic_lr")) - expected_c) <= 1e-12)
        if algo == "sac":
            ok = ok and fnum(r.get("alpha_lr")) is not None and abs(fnum(r.get("alpha_lr")) - expected_al) <= 1e-12
        if r.get("lr_check_ok") is False:
            ok = False
        if not ok:
            bad_eps.append(int(r["episode"]))
    def stats(v):
        vv = [x for x in v if x is not None]
        return {"min": min(vv) if vv else None, "max": max(vv) if vv else None,
                "mean": (sum(vv) / len(vv)) if vv else None, "n": len(vv)}
    return {
        "algo": algo, "expected_actor_lr": expected_a, "expected_critic_lr": expected_c,
        "expected_alpha_lr": expected_al if algo == "sac" else None,
        "actor_lr_stats": stats(a), "critic_lr_stats": stats(c),
        "alpha_lr_stats": stats(al) if algo == "sac" else None,
        "abnormal_episode_count": len(bad_eps), "abnormal_episodes_first20": bad_eps[:20],
        "all_ok": len(bad_eps) == 0 and stats(a)["n"] == len(rows) and stats(c)["n"] == len(rows) and
                  (algo != "sac" or stats(al)["n"] == len(rows)),
    }


def original_lr_summary(rows):
    out = {}
    for name, lo, hi in WINDOWS:
        vals = [fnum(r.get("learning_rate", r.get("lr"))) for r in rows if lo <= int(r["episode"]) <= hi]
        vals = [x for x in vals if x is not None]
        out[name] = {"min": min(vals) if vals else None, "max": max(vals) if vals else None,
                     "mean": (sum(vals) / len(vals)) if vals else None}
    return out


def process_algo(algo, require_5000=True):
    orig_path = Path(fc.CONFIG["original_k11a"][algo]["history_path"])
    fixed_path = fc.RUNS[algo] / "history.jsonl"
    orig = load_history(orig_path, 5000)
    fixed = load_history(fixed_path, 5000)
    validate_history(orig, f"original_{algo}", require_5000=True)
    validate_history(fixed, f"fixed_{algo}", require_5000=require_5000)
    res = {"algo": algo, "label": fc.LABEL[algo], "original_n": len(orig), "fixed_n": len(fixed),
           "original_history": str(orig_path), "fixed_history": str(fixed_path),
           "windows": {}, "curves": {}, "action_concentration": {}, "action_bins": {},
           "lr_consistency": {}, "original_lr": {}}
    for cond, rows in (("original", orig), ("fixed", fixed)):
        wm = {}
        for name, lo, hi in WINDOWS:
            wm[name] = window_metrics(rows, lo, hi)
        res["windows"][cond] = wm
        curve = m100_curve(rows)
        res["curves"][cond] = curve
        res["action_concentration"][cond] = {
            name: action_concentration(rows, lo, hi) for name, lo, hi in WINDOWS}
        res["action_bins"][cond] = action_bins(rows, 100)
        if cond == "fixed":
            res["lr_consistency"] = lr_consistency(rows, algo)
        else:
            res["original_lr"] = original_lr_summary(rows)
    # late M100 stats
    res["late_m100"] = {}
    for cond in ("original", "fixed"):
        c = res["curves"][cond]
        res["late_m100"][cond] = {
            "reward_m100": late_stats(c, "reward_m100"),
            "sr_m100": late_stats(c, "sr_m100"),
            "sr_pct_m100": late_stats(c, "sr_pct_m100"),
            "l_succ_m100_ms": late_stats(c, "l_succ_m100_ms"),
        }
    # improvements per condition
    res["improvements"] = {}
    for cond in ("original", "fixed"):
        w = res["windows"][cond]
        w_first = w["1-500"]; w_final = w["4501-5000"]
        imp = {
            "reward_gain_final500_minus_first500": (w_final["mean_reward"] - w_first["mean_reward"]) if (w_final["mean_reward"] is not None and w_first["mean_reward"] is not None) else None,
            "sr_delta_pp_final500_minus_first500": (100.0 * (w_final["sr"] - w_first["sr"])) if (w_final["sr"] is not None and w_first["sr"] is not None) else None,
            "l_succ_reduction_ms_first500_minus_final500": (w_first["l_succ_ms"] - w_final["l_succ_ms"]) if (w_first["l_succ_ms"] is not None and w_final["l_succ_ms"] is not None) else None,
        }
        for name, lo, hi in WINDOWS:
            for k in METRIC_KEYS:
                imp[f"{name}_{k}"] = w[name].get(k)
        lm = res["late_m100"][cond]
        for m in ("reward_m100", "sr_m100", "sr_pct_m100", "l_succ_m100_ms"):
            for stat in ("mean", "std", "slope_per_episode", "r2"):
                imp[f"late_m100_{m}_{stat}"] = lm[m].get(stat)
        ac = res["action_concentration"][cond]["last1000"]
        for k in ("entropy_nats_mean", "norm_entropy_mean", "max_share_mean", "max_share_p95",
                  "hhi_mean", "active_nodes_mean", "collapse_episode_count", "collapse_episode_ratio",
                  "top_node_mode", "available"):
            imp[f"action_last1000_{k}"] = ac.get(k)
        res["improvements"][cond] = imp
    res["lr_consistency"] = res["lr_consistency"]
    return res


def write_outputs(results, full=True):
    DATA.mkdir(parents=True, exist_ok=True)
    # curves long
    curve_rows = []
    for r in results:
        algo = r["algo"]
        for cond in ("original", "fixed"):
            for c in r["curves"][cond]:
                curve_rows.append({"algorithm": algo, "condition": cond, "condition_label":
                                   "Original K11-A" if cond == "original" else "K11-A-FixedLR", **c})
    if full:
        with open(DATA / "m100_curves_long.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys())); w.writeheader(); w.writerows(curve_rows)
    # window metrics long
    wrows = []
    for r in results:
        algo = r["algo"]
        for cond in ("original", "fixed"):
            for name, lo, hi in WINDOWS:
                x = r["windows"][cond][name]
                wrows.append({"algorithm": algo, "label": r["label"], "condition": cond,
                              "condition_label": "Original K11-A" if cond == "original" else "K11-A-FixedLR",
                              "window": name, "episode_start": lo, "episode_end": hi, **x})
    if full:
        with open(DATA / "window_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(wrows[0].keys())); w.writeheader(); w.writerows(wrows)
    # improvements summary wide
    imp_rows = []
    for r in results:
        for cond in ("original", "fixed"):
            imp_rows.append({"algorithm": r["algo"], "condition": cond, **r["improvements"][cond]})
    if full:
        with open(DATA / "window_improvements.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(imp_rows[0].keys())); w.writeheader(); w.writerows(imp_rows)
    # action concentration
    acrows = []
    for r in results:
        for cond in ("original", "fixed"):
            for name, lo, hi in WINDOWS:
                x = r["action_concentration"][cond][name]
                acrows.append({"algorithm": r["algo"], "condition": cond, "window": name,
                               **{k: x.get(k) for k in ("available", "n", "entropy_nats_mean", "norm_entropy_mean",
                                                        "max_share_mean", "max_share_p95", "hhi_mean",
                                                        "active_nodes_mean", "collapse_episode_count",
                                                        "collapse_episode_ratio", "top_node_mode")}})
    if full:
        with open(DATA / "action_concentration.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(acrows[0].keys())); w.writeheader(); w.writerows(acrows)
    # action bins
    binrows = []
    for r in results:
        for cond in ("original", "fixed"):
            for b in r["action_bins"][cond]:
                binrows.append({"algorithm": r["algo"], "condition": cond, **b})
    if full:
        with open(DATA / "action_distribution_by_bin.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(binrows[0].keys())); w.writeheader(); w.writerows(binrows)
    # LR consistency
    lrrows = []
    for r in results:
        x = r["lr_consistency"]; a = r["algo"]
        lrrows.append({
            "algorithm": a,
            "expected_actor_lr": x["expected_actor_lr"], "actual_actor_min": x["actor_lr_stats"]["min"],
            "actual_actor_max": x["actor_lr_stats"]["max"], "actual_actor_mean": x["actor_lr_stats"]["mean"],
            "expected_critic_lr": x["expected_critic_lr"], "actual_critic_min": x["critic_lr_stats"]["min"],
            "actual_critic_max": x["critic_lr_stats"]["max"], "actual_critic_mean": x["critic_lr_stats"]["mean"],
            "expected_alpha_lr": x["expected_alpha_lr"],
            "actual_alpha_min": (x["alpha_lr_stats"] or {}).get("min"),
            "actual_alpha_max": (x["alpha_lr_stats"] or {}).get("max"),
            "actual_alpha_mean": (x["alpha_lr_stats"] or {}).get("mean"),
            "abnormal_episode_count": x["abnormal_episode_count"],
            "all_ok": x["all_ok"],
        })
    if full:
        with open(DATA / "lr_consistency_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lrrows[0].keys())); w.writeheader(); w.writerows(lrrows)
    if full:
        summary = {"schema": "k11a_fixed_lr_analysis_v1", "generated_at": fc.now_bjt(),
                   "scope": "training-only 5000 episodes DDPG/TD3/SAC; no closed-loop tests",
                   "windows": WINDOWS, "results": results,
                   "lr_consistency_table": lrrows,
                   "notes": ["Original histories capped at first 5000 episodes.",
                             "L_succ uses only successful episodes; failures never filled with 0.",
                             "M100 uses trailing up-to-100-episode window; no other smoothing.",
                             "Late M100 std/slope computed over episodes 4001-5000 of M100 series (std ddof=1, slope OLS per episode).",
                             "Action concentration uses logged per-node selection counts (model_selection, 10 MEC nodes); original logs contain the same field.",
                             "Single seed=42; differences are descriptive, not statistical significance claims."]}
        fc.write_json_atomic(DATA / "analysis_summary.json", summary)
        fc.write_json_atomic(DATA / "analysis_done.json", {"time": fc.now_bjt(), "ok": True})
    else:
        for r in results:
            a = r["algo"]; ad = ROOT / a; ad.mkdir(exist_ok=True)
            fc.write_json_atomic(ad / "training_comparison.json", r)
            # per-algo CSVs
            sub_imp = [x for x in imp_rows if x["algorithm"] == a]
            with open(ad / "window_improvements.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sub_imp[0].keys())); w.writeheader(); w.writerows(sub_imp)
            sub_w = [x for x in wrows if x["algorithm"] == a]
            with open(ad / "window_metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sub_w[0].keys())); w.writeheader(); w.writerows(sub_w)
            sub_c = [x for x in curve_rows if x["algorithm"] == a]
            with open(ad / "m100_curves.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sub_c[0].keys())); w.writeheader(); w.writerows(sub_c)
    return {"n_algo": len(results), "lr_table": lrrows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=fc.ALGOS + ["all"], default="all")
    args = ap.parse_args()
    if args.algo == "all":
        results = [process_algo(a, require_5000=True) for a in fc.ALGOS]
        info = write_outputs(results, full=True)
    else:
        results = [process_algo(args.algo, require_5000=True)]
        info = write_outputs(results, full=False)
    print(json.dumps({"ok": True, "algo": args.algo, "n_algo": info["n_algo"],
                      "lr_all_ok": all(x["all_ok"] for x in info["lr_table"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
