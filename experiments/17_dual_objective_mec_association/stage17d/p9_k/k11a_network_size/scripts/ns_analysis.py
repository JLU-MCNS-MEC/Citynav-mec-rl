#!/usr/bin/env python3
"""Quantitative training analysis for K11-A-NetSize (12 groups x 4000 episodes).

- Baseline [256,256]: original K11-A first 4000 rows (no FixedLR, no 5000 tail).
- New [128,128]/[256,128]: 8 complete 4000-episode runs.
- Exact windows from raw episode data, M100 curves (Ep100..4000), convergence,
  algorithm distinction, action concentration/collapse, network capacity summary.
- Also supports --stage3 --structure <name> for per-group summary/curves.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns
import ns_export as ex

ROOT = ns.ROOT
DATA = ns.DATA
AUDIT = ns.AUDIT
REPORTS = ns.REPORTS
PLOTS = ns.PLOTS
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
STRUCTS_ORDER = ["baseline_256_256", "hidden_128_128", "hidden_256_128"]
STRUCT_LABEL = {"baseline_256_256": "[256,256]", "hidden_128_128": "[128,128]", "hidden_256_128": "[256,128]"}
WINDOWS = [("1-500", 1, 500), ("1001-1500", 1001, 1500), ("2001-2500", 2001, 2500),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000),
           ("3001-4000", 3001, 4000), ("1-4000", 1, 4000)]
EXPERT_TYPES = ["large", "medium", "small", "tm", "ts"]


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def group_key(structure, algo):
    return f"{structure}__{algo}"


def load_baseline_rows(algo):
    ent = ns.CONFIG["original_k11a"][algo]
    hp = Path(ent["history_path"])
    rows = []
    with open(hp, encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= 4000:
                break
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def load_new_rows(task):
    rd = Path(task["run_dir"])
    rows = ns.read_jsonl(rd / "history.jsonl")
    return rows


def load_all_groups():
    groups = {}
    for algo in ALGOS:
        rows = load_baseline_rows(algo)
        groups[group_key("baseline_256_256", algo)] = {
            "structure": "baseline_256_256", "structure_label": "[256,256]", "algorithm": algo,
            "hidden_dims": [256, 256], "is_baseline": True, "reuse": True,
            "rows": rows, "source": ns.CONFIG["original_k11a"][algo]["history_path"],
            "source_sha256": ns.CONFIG["original_k11a"][algo]["history_sha256"]}
    for t in ns.TASKS:
        rows = load_new_rows(t)
        groups[group_key(t["structure"], t["algorithm"])] = {
            "structure": t["structure"], "structure_label": ns.STRUCTURES[t["structure"]]["label"],
            "algorithm": t["algorithm"], "hidden_dims": list(t["hidden_dims"]), "is_baseline": False,
            "reuse": False, "rows": rows, "task_id": t["id"], "task_name": t["task_name"],
            "source": str(Path(t["run_dir"]) / "history.jsonl")}
    return groups


def validate_group(g):
    rows = g["rows"]; errs = []
    if len(rows) != 4000:
        errs.append(f"n={len(rows)}!=4000")
    eps = [int(r.get("episode", -1)) for r in rows]
    if eps != list(range(1, 4001)):
        errs.append("episodes not contiguous 1..4000")
    max_reward_err = 0.0; max_l_err = 0.0; max_lr_err = 0.0; max_eps_err = 0.0
    bad_hidden = 0; missing = 0; nonfinite = 0
    req = ex.REQUIRED_HISTORY_FIELDS if not g["is_baseline"] else [
        "episode", "success", "episode_reward", "navigation_steps", "valid_mec_service_count",
        "avg_single_step_latency_ms", "cumulative_e2e_ms", "learning_rate", "success", "model_selection"]
    for r in rows:
        for k in req:
            if k not in r:
                missing += 1
        ep = int(r.get("episode", 0))
        if not g["is_baseline"] and list(r.get("hidden_dims", [])) != list(g["hidden_dims"]):
            bad_hidden += 1
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("T_i", 0))) or 0)
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("D_i_ms", 0.0))) or 0.0)
        R = float(r.get("episode_reward", r.get("actual_episode_reward", 0.0)))
        L = D / T if T > 0 else None
        if L is not None and r.get("avg_single_step_latency_ms") is not None:
            max_l_err = max(max_l_err, abs(float(r["avg_single_step_latency_ms"]) - L))
        gc = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)) if T > 0 else 0.0
        max_reward_err = max(max_reward_err, abs(gc - R))
        lr_exp, eps_exp = ex.expected_lr_eps(g["algorithm"], ep, 4000)
        lr_got = fnum(r.get("learning_rate", r.get("actor_lr")))
        if lr_got is not None:
            max_lr_err = max(max_lr_err, abs(lr_got - lr_exp))
        if eps_exp is not None and r.get("epsilon") is not None:
            max_eps_err = max(max_eps_err, abs(float(r["epsilon"]) - eps_exp))
        for k in ("episode_reward", "avg_single_step_latency_ms", "cumulative_e2e_ms", "learning_rate"):
            v = r.get(k)
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                nonfinite += 1
    if missing:
        errs.append(f"missing keys {missing}")
    if bad_hidden:
        errs.append(f"bad hidden rows {bad_hidden}")
    if max_reward_err > 1e-6:
        errs.append(f"reward identity err {max_reward_err}")
    if max_l_err > 1e-5:
        errs.append(f"L identity err {max_l_err}")
    if max_lr_err > 1e-10:
        errs.append(f"lr schedule err {max_lr_err}")
    if max_eps_err > 1e-8:
        errs.append(f"epsilon err {max_eps_err}")
    if nonfinite:
        errs.append(f"nonfinite {nonfinite}")
    return {"structure": g["structure"], "algorithm": g["algorithm"], "hidden_dims": str(g["hidden_dims"]),
            "is_baseline": g["is_baseline"], "n_rows": len(rows), "max_reward_identity_err": max_reward_err,
            "max_L_identity_err": max_l_err, "max_lr_schedule_err": max_lr_err,
            "max_epsilon_schedule_err": max_eps_err, "missing_keys": missing,
            "bad_hidden_rows": bad_hidden, "nonfinite": nonfinite, "pass": len(errs) == 0,
            "errors": errs, "source": g["source"], "source_sha256": g.get("source_sha256")}


def r_reward(r):
    return float(r.get("episode_reward", r.get("actual_episode_reward", 0.0)) or 0.0)


def r_success(r):
    return bool(r.get("success"))


def r_L(r):
    if not r_success(r):
        return None
    v = fnum(r.get("avg_single_step_latency_ms"))
    if v is not None:
        return v
    T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("T_i", 0))) or 0)
    D = fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("D_i_ms"))))
    return (D / T) if (T > 0 and D is not None) else None


def r_C(r):
    if not r_success(r):
        return None
    return fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("D_i_ms"))))


def window_raw_stats(rows, lo, hi):
    sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
    n = len(sub)
    if n == 0:
        return {"n": 0}
    rew = np.asarray([r_reward(r) for r in sub], float)
    succ = np.asarray([1.0 if r_success(r) else 0.0 for r in sub], float)
    Ls = [r_L(r) for r in sub if r_L(r) is not None]
    Cs = [r_C(r) for r in sub if r_C(r) is not None]
    nav = [fnum(r.get("navigation_steps", r.get("nav_steps", r.get("steps")))) for r in sub]
    nav = [x for x in nav if x is not None]
    nav_s = [fnum(r.get("navigation_steps", r.get("nav_steps", r.get("steps")))) for r in sub if r_success(r)]
    nav_s = [x for x in nav_s if x is not None]
    n_succ = int(succ.sum())
    return {
        "n": n, "n_success": n_succ, "n_failure": n - n_succ,
        "avg_reward": float(rew.mean()), "reward_std": float(rew.std(ddof=1)) if n > 1 else 0.0,
        "sr": float(succ.mean()), "sr_pct": float(100.0 * succ.mean()),
        "l_succ_ms": float(np.mean(Ls)) if Ls else None,
        "c_succ_ms": float(np.mean(Cs)) if Cs else None,
        "mean_nav_steps": float(np.mean(nav)) if nav else None,
        "success_mean_nav_steps": float(np.mean(nav_s)) if nav_s else None,
    }


def m100_curve(rows):
    by_ep = {int(r["episode"]): r for r in rows}
    out = []
    for e in range(1, 4001):
        win = [by_ep[i] for i in range(max(1, e - 99), e + 1) if i in by_ep]
        if len(win) < 100 and e < 100:
            continue
        rew = [r_reward(r) for r in win]
        succ = [1.0 if r_success(r) else 0.0 for r in win]
        ls = [r_L(r) for r in win if r_L(r) is not None]
        out.append({
            "episode": e, "window_n": len(win),
            "reward_m100": float(np.mean(rew)),
            "sr_m100": float(np.mean(succ)),
            "sr_pct_m100": float(100.0 * np.mean(succ)),
            "l_succ_m100_ms": float(np.mean(ls)) if ls else float("nan"),
        })
    return out


def curve_late_stats(curve, field, lo=3001, hi=4000):
    sub = [r for r in curve if lo <= int(r["episode"]) <= hi and r.get(field) is not None and not (isinstance(r.get(field), float) and math.isnan(r[field]))]
    vals = np.asarray([float(r[field]) for r in sub], float)
    xs = np.asarray([int(r["episode"]) for r in sub], float)
    if len(vals) == 0:
        return {"n": 0, "mean": None, "std": None, "slope_per_episode": None, "trend_last1000": None,
                "r2": None, "max_drawdown": None, "max": None, "min": None}
    std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    if len(vals) > 1:
        coef = np.polyfit(xs, vals, 1)
        slope = float(coef[0]); pred = np.polyval(coef, xs)
        ss_res = float(np.sum((vals - pred) ** 2)); ss_tot = float(np.sum((vals - vals.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    else:
        slope = None; r2 = None
    running_max = np.maximum.accumulate(vals)
    dd = running_max - vals
    return {"n": len(vals), "mean": float(vals.mean()), "std": std,
            "slope_per_episode": slope, "trend_last1000": (slope * 1000.0) if slope is not None else None,
            "r2": r2, "max_drawdown": float(np.max(dd)), "max": float(np.max(vals)), "min": float(np.min(vals))}


def action_counts(r):
    ms = r.get("model_selection")
    if isinstance(ms, list) and len(ms) == 10:
        arr = np.asarray([float(x) for x in ms], float)
        if arr.sum() > 0:
            return arr
    smc = r.get("selected_mec_counts")
    if isinstance(smc, str):
        try:
            smc = json.loads(smc)
        except Exception:
            smc = None
    if isinstance(smc, dict) and smc:
        arr = np.zeros(10, float)
        for k, v in smc.items():
            try:
                ki = int(k)
                if 0 <= ki < 10:
                    arr[ki] = float(v)
            except Exception:
                pass
        if arr.sum() > 0:
            return arr
    return None


def action_row(r):
    arr = action_counts(r)
    if arr is None:
        return None
    tot = float(arr.sum())
    if tot <= 0:
        return None
    p = arr / tot
    nz = p[p > 0]
    H = float(-np.sum(nz * np.log(nz)))
    norm = H / math.log(10.0)
    return {"counts": arr.tolist(), "total": tot, "entropy_nats": H, "norm_entropy": norm,
            "max_share": float(p.max()), "hhi": float(np.sum(p * p)),
            "active_nodes": int(np.sum(arr > 0)), "top_node": int(np.argmax(p)),
            "collapse": bool(p.max() >= 0.8 or norm <= 0.3)}


def window_action_stats(rows, lo, hi):
    vals = []
    experts = {k: 0.0 for k in EXPERT_TYPES}
    exp_tot = 0.0
    for r in rows:
        ep = int(r.get("episode", 0))
        if not (lo <= ep <= hi):
            continue
        a = action_row(r)
        if a:
            vals.append(a)
        esc = r.get("expert_selection_counts") or {}
        if isinstance(esc, dict):
            for k in EXPERT_TYPES:
                try:
                    v = float(esc.get(k, 0.0) or 0.0)
                    experts[k] += v; exp_tot += v
                except Exception:
                    pass
    if not vals:
        return {"action_available": False, "n_action_episodes": 0}
    top_nodes = [v["top_node"] for v in vals]
    top_mode = max(range(10), key=lambda i: top_nodes.count(i)) if top_nodes else None
    return {
        "action_available": True, "n_action_episodes": len(vals),
        "entropy_nats_mean": float(np.mean([v["entropy_nats"] for v in vals])),
        "norm_entropy_mean": float(np.mean([v["norm_entropy"] for v in vals])),
        "max_share_mean": float(np.mean([v["max_share"] for v in vals])),
        "max_share_p95": float(np.percentile([v["max_share"] for v in vals], 95)),
        "hhi_mean": float(np.mean([v["hhi"] for v in vals])),
        "active_nodes_mean": float(np.mean([v["active_nodes"] for v in vals])),
        "top_node_mode": int(top_mode) if top_mode is not None else None,
        "collapse_episode_count": int(sum(1 for v in vals if v["collapse"])),
        "collapse_episode_ratio": float(np.mean([1.0 if v["collapse"] else 0.0 for v in vals])),
        "expert_share_large": (experts["large"] / exp_tot) if exp_tot > 0 else None,
        "expert_share_medium": (experts["medium"] / exp_tot) if exp_tot > 0 else None,
        "expert_share_small": (experts["small"] / exp_tot) if exp_tot > 0 else None,
        "expert_share_tm": (experts["tm"] / exp_tot) if exp_tot > 0 else None,
        "expert_share_ts": (experts["ts"] / exp_tot) if exp_tot > 0 else None,
    }


def export_baseline_repo(groups):
    for algo in ALGOS:
        g = groups[group_key("baseline_256_256", algo)]
        adir = ROOT / "baseline_256_256" / algo; adir.mkdir(parents=True, exist_ok=True)
        gp = adir / "history.jsonl.gz"
        with gzip.open(gp, "wt", encoding="utf-8", compresslevel=6) as f:
            for r in g["rows"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ent = ns.CONFIG["original_k11a"][algo]
        shutil.copy2(ent["effective_config_path"], adir / "effective_config.json")
        ns.write_json_atomic(adir / "reuse_source.json", {
            "algorithm": algo, "structure": "baseline_256_256", "hidden_dims": [256, 256],
            "source_history_path": ent["history_path"], "source_history_sha256": ent["history_sha256"],
            "source_effective_config_path": ent["effective_config_path"],
            "source_effective_config_sha256": ent["effective_config_sha256"],
            "used_episode_range": "1-4000 of original 5000-row history",
            "n_used_rows": 4000, "fixed_lr_data_used": False,
            "historical_algorithm_key": ent.get("historical_algorithm_key"),
            "actual_implementation": ent.get("actual_implementation", "DDQN verified" if algo == "ddqn" else None),
            "note": "No retraining of [256,256]; first 4000 rows only; 5000-row tail excluded from all comparisons."})
        ns.write_csv(adir / "history_export_meta.csv", [{
            "algorithm": algo, "hidden_dims": "[256,256]", "episode_start": 1, "episode_end": 4000,
            "n_rows": 4000, "source_history_path": ent["history_path"],
            "source_history_sha256": ent["history_sha256"], "repo_history_gz": str(gp),
            "repo_history_gz_sha256": ns.sha256_file(gp)}])


def run_stage3(structure):
    ns.ensure_dirs()
    groups = load_all_groups()
    rows_out = []; curve_rows = []
    for algo in ALGOS:
        g = groups[group_key(structure, algo)]
        v = validate_group(g)
        if not v["pass"]:
            raise RuntimeError(f"stage3 validation failed {structure}/{algo}: {v['errors']}")
        w_all = window_raw_stats(g["rows"], 1, 4000)
        w_last = window_raw_stats(g["rows"], 3501, 4000)
        w_early = window_raw_stats(g["rows"], 1, 500)
        rows_out.append({
            "structure": structure, "structure_label": STRUCT_LABEL[structure], "hidden_dims": str(g["hidden_dims"]),
            "algorithm": algo, "n": w_all["n"],
            "avg_reward_1_4000": w_all["avg_reward"], "sr_pct_1_4000": w_all["sr_pct"],
            "avg_reward_1_500": w_early["avg_reward"], "sr_pct_1_500": w_early["sr_pct"],
            "avg_reward_3501_4000": w_last["avg_reward"], "sr_pct_3501_4000": w_last["sr_pct"],
            "l_succ_ms_3501_4000": w_last["l_succ_ms"], "c_succ_ms_3501_4000": w_last["c_succ_ms"],
            "delta_reward": w_last["avg_reward"] - w_early["avg_reward"],
            "delta_sr_pp": (w_last["sr"] - w_early["sr"]) * 100.0,
            "latency_reduction_ms": (w_early["l_succ_ms"] - w_last["l_succ_ms"]) if (w_early["l_succ_ms"] is not None and w_last["l_succ_ms"] is not None) else None,
        })
        cur = m100_curve(g["rows"])
        for r in cur:
            curve_rows.append({"structure": structure, "structure_label": STRUCT_LABEL[structure],
                               "algorithm": algo, "hidden_dims": str(g["hidden_dims"]), **r})
    ns.write_csv(DATA / f"stage3_{structure}_summary.csv", rows_out)
    ns.write_csv(PLOTS / f"group_{structure}_m100.csv", curve_rows)
    # basic group curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"ddqn": "#9467bd", "ddpg": "#1f77b4", "td3": "#ff7f0e", "sac": "#2ca02c"}
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        for algo in ALGOS:
            sub = [r for r in curve_rows if r["algorithm"] == algo]
            xs = [r["episode"] for r in sub]
            axes[0].plot(xs, [r["reward_m100"] for r in sub], color=colors[algo], linewidth=1.5, label=algo.upper())
            axes[1].plot(xs, [r["sr_pct_m100"] for r in sub], color=colors[algo], linewidth=1.5, label=algo.upper())
            axes[2].plot(xs, [r["l_succ_m100_ms"] for r in sub], color=colors[algo], linewidth=1.5, label=algo.upper())
        axes[0].set_title("Reward M100"); axes[0].set_ylim(0.5, 1.0)
        axes[1].set_title("SR M100"); axes[1].set_ylim(0, 100)
        axes[2].set_title("L_success M100 (ms)")
        for ax in axes:
            ax.set_xlim(0, 4000); ax.set_xlabel("Episode"); ax.grid(axis="y", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"K11-A-NetSize {STRUCT_LABEL[structure]} — M100 training curves (4 algorithms)", fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(PLOTS / f"group_{structure}_m100_curves.{ext}", dpi=320 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    except Exception as e:
        print(f"[stage3 plot warning] {type(e).__name__}: {e}")
    print(json.dumps({"ok": True, "stage3": structure, "n_groups": len(rows_out), "n_curve_rows": len(curve_rows)}))
    return rows_out


def run_full():
    ns.ensure_dirs()
    groups = load_all_groups()
    # 0 validations
    val_rows = []
    all_val_ok = True
    for st_name in STRUCTS_ORDER:
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            v = validate_group(g)
            val_rows.append(v)
            all_val_ok = all_val_ok and v["pass"]
    ns.write_csv(AUDIT / "training_consistency_audit.csv", val_rows)
    if not all_val_ok:
        raise RuntimeError("training consistency validation failed: " + json.dumps([r for r in val_rows if not r["pass"]], ensure_ascii=False)[:1000])
    # task order equality across all 12 groups
    ids_ref = [r.get("task_id") for r in groups[group_key("baseline_256_256", "ddqn")]["rows"]]
    id_aligned = all([r.get("task_id") for r in g["rows"]] == ids_ref for g in groups.values())
    export_baseline_repo(groups)
    # 1 M100 curves
    curve_rows = []
    curves = {}
    for st_name in STRUCTS_ORDER:
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            cur = m100_curve(g["rows"])
            curves[group_key(st_name, algo)] = cur
            for r in cur:
                curve_rows.append({"structure": st_name, "structure_label": STRUCT_LABEL[st_name],
                                   "algorithm": algo, "hidden_dims": str(g["hidden_dims"]), **r})
    ns.write_csv(DATA / "m100_curves_all12.csv", curve_rows)
    # 2 window metrics
    w_rows = []
    for st_name in STRUCTS_ORDER:
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            for wname, lo, hi in WINDOWS:
                wm = window_raw_stats(g["rows"], lo, hi)
                ac = window_action_stats(g["rows"], lo, hi)
                w_rows.append({"structure": st_name, "structure_label": STRUCT_LABEL[st_name],
                               "algorithm": algo, "hidden_dims": str(g["hidden_dims"]),
                               "window": wname, "episode_start": lo, "episode_end": hi,
                               **wm, **ac})
    ns.write_csv(DATA / "window_metrics_12groups.csv", w_rows)
    # 3 improvements / convergence
    imp_rows = []; late_stats_all = {}
    for st_name in STRUCTS_ORDER:
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            w_e = window_raw_stats(g["rows"], 1, 500)
            w_l = window_raw_stats(g["rows"], 3501, 4000)
            w_l1000 = window_raw_stats(g["rows"], 3001, 4000)
            cur = curves[group_key(st_name, algo)]
            rs = curve_late_stats(cur, "reward_m100", 3001, 4000)
            ss = curve_late_stats(cur, "sr_pct_m100", 3001, 4000)
            ls = curve_late_stats(cur, "l_succ_m100_ms", 3001, 4000)
            delta_r = w_l["avg_reward"] - w_e["avg_reward"]
            rel_r = (delta_r / w_e["avg_reward"] * 100.0) if w_e["avg_reward"] not in (None, 0.0) else None
            delta_sr_pp = (w_l["sr"] - w_e["sr"]) * 100.0
            lat_red = (w_e["l_succ_ms"] - w_l["l_succ_ms"]) if (w_e["l_succ_ms"] is not None and w_l["l_succ_ms"] is not None) else None
            lat_rel = (lat_red / w_e["l_succ_ms"] * 100.0) if (lat_red is not None and w_e["l_succ_ms"] not in (None, 0.0)) else None
            trend = rs.get("trend_last1000")
            late_mean = rs.get("mean")
            # stability descriptive classification (explicit thresholds, no claim of significance)
            if trend is not None and trend < -0.01:
                cls = "训练后期明显退化（late degrading）"
            elif late_mean is not None and late_mean >= 0.65 and trend is not None and trend > 0.01:
                cls = "高奖励但仍持续上升（high reward, still rising）"
            elif late_mean is not None and late_mean >= 0.65:
                cls = "高奖励且相对稳定（high reward, relatively stable）"
            else:
                cls = "低奖励但曲线稳定（lower reward, relatively stable）"
            row = {
                "structure": st_name, "structure_label": STRUCT_LABEL[st_name], "algorithm": algo,
                "hidden_dims": str(g["hidden_dims"]), "is_baseline": g["is_baseline"],
                "mean_reward_1_500": w_e["avg_reward"], "mean_reward_3501_4000": w_l["avg_reward"],
                "delta_reward": delta_r, "delta_reward_relative_pct": rel_r,
                "sr_1_500": w_e["sr"], "sr_3501_4000": w_l["sr"], "delta_sr_pp": delta_sr_pp,
                "l_succ_ms_1_500": w_e["l_succ_ms"], "l_succ_ms_3501_4000": w_l["l_succ_ms"],
                "latency_reduction_ms": lat_red, "latency_reduction_relative_pct": lat_rel,
                "late1000_raw_avg_reward": w_l1000["avg_reward"], "late1000_raw_sr_pct": w_l1000["sr_pct"],
                "reward_m100_last1000_mean": rs["mean"], "reward_m100_last1000_std": rs["std"],
                "reward_m100_last1000_slope_per_ep": rs["slope_per_episode"],
                "reward_m100_last1000_trend": rs["trend_last1000"], "reward_m100_last1000_r2": rs["r2"],
                "reward_m100_last1000_max_drawdown": rs["max_drawdown"],
                "reward_m100_last1000_max": rs["max"], "reward_m100_last1000_min": rs["min"],
                "sr_m100_last1000_std": ss["std"], "sr_m100_last1000_slope_per_ep": ss["slope_per_episode"],
                "sr_m100_last1000_max_drawdown": ss["max_drawdown"],
                "l_succ_m100_last1000_mean": ls["mean"], "l_succ_m100_last1000_std": ls["std"],
                "l_succ_m100_last1000_slope_per_ep": ls["slope_per_episode"],
                "l_succ_m100_last1000_max_drawdown": ls["max_drawdown"],
                "stability_class": cls,
            }
            imp_rows.append(row)
            late_stats_all[group_key(st_name, algo)] = {"reward_m100": rs, "sr_m100": ss, "l_succ_m100": ls}
    ns.write_csv(DATA / "training_improvements_12groups.csv", imp_rows)
    # 4 algorithm distinction per structure
    dist_rows = []; pair_rows = []
    for st_name in STRUCTS_ORDER:
        per = {}
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            w = window_raw_stats(g["rows"], 3501, 4000)
            imp = next(r for r in imp_rows if r["structure"] == st_name and r["algorithm"] == algo)
            per[algo] = {"late_reward_mean": w["avg_reward"], "late_reward_std": w["reward_std"],
                         "late_sr_pct": w["sr_pct"], "late_l_succ_ms": w["l_succ_ms"],
                         "m100_std_late": imp["reward_m100_last1000_std"]}
        vals = [per[a]["late_reward_mean"] for a in ALGOS]
        srs = [per[a]["late_sr_pct"] for a in ALGOS if per[a]["late_sr_pct"] is not None]
        ls = [per[a]["late_l_succ_ms"] for a in ALGOS if per[a]["late_l_succ_ms"] is not None]
        mx = max(ALGOS, key=lambda a: per[a]["late_reward_mean"]); mn = min(ALGOS, key=lambda a: per[a]["late_reward_mean"])
        dist_rows.append({
            "structure": st_name, "structure_label": STRUCT_LABEL[st_name],
            "best_algo_late500_reward": mx, "worst_algo_late500_reward": mn,
            "max_minus_min_reward": max(vals) - min(vals),
            "std_across_4_algo_late500_reward": float(np.std(vals, ddof=0)),
            "sr_range_pp": (max(srs) - min(srs)) if srs else None,
            "l_succ_range_ms": (max(ls) - min(ls)) if ls else None,
            "ddqn_late500_reward": per["ddqn"]["late_reward_mean"], "ddpg_late500_reward": per["ddpg"]["late_reward_mean"],
            "td3_late500_reward": per["td3"]["late_reward_mean"], "sac_late500_reward": per["sac"]["late_reward_mean"],
            "ddqn_own_late_reward_std": per["ddqn"]["late_reward_std"],
            "ddpg_own_late_reward_std": per["ddpg"]["late_reward_std"],
            "td3_own_late_reward_std": per["td3"]["late_reward_std"],
            "sac_own_late_reward_std": per["sac"]["late_reward_std"],
            "ddqn_m100_std_late": per["ddqn"]["m100_std_late"], "ddpg_m100_std_late": per["ddpg"]["m100_std_late"],
            "td3_m100_std_late": per["td3"]["m100_std_late"], "sac_m100_std_late": per["sac"]["m100_std_late"],
        })
        for i in range(len(ALGOS)):
            for j in range(i + 1, len(ALGOS)):
                a, b = ALGOS[i], ALGOS[j]
                pair_rows.append({"structure": st_name, "algorithm_a": a, "algorithm_b": b,
                                  "late500_reward_a": per[a]["late_reward_mean"],
                                  "late500_reward_b": per[b]["late_reward_mean"],
                                  "abs_reward_diff": abs(per[a]["late_reward_mean"] - per[b]["late_reward_mean"]),
                                  "own_late_reward_std_a": per[a]["late_reward_std"],
                                  "own_late_reward_std_b": per[b]["late_reward_std"]})
    ns.write_csv(DATA / "algorithm_distinction_by_structure.csv", dist_rows)
    ns.write_csv(DATA / "algorithm_pairwise_reward_diff_by_structure.csv", pair_rows)
    # 5 action concentration windows + collapse
    act_rows = []; heat_rows = []
    for st_name in STRUCTS_ORDER:
        for algo in ALGOS:
            g = groups[group_key(st_name, algo)]
            for wname, lo, hi in [("1-500", 1, 500), ("3501-4000", 3501, 4000), ("1-4000", 1, 4000)]:
                a = window_action_stats(g["rows"], lo, hi)
                act_rows.append({"structure": st_name, "structure_label": STRUCT_LABEL[st_name],
                                 "algorithm": algo, "hidden_dims": str(g["hidden_dims"]),
                                 "window": wname, **a})
            # 100-episode bins
            bins = {}
            for r in g["rows"]:
                ep = int(r["episode"]); b = ((ep - 1) // 100) * 100 + 1
                ac = action_row(r)
                if ac is None:
                    continue
                d = bins.setdefault(b, {"counts": np.zeros(10, float), "episodes": 0})
                d["counts"] += np.asarray(ac["counts"], float); d["episodes"] += 1
            for b in range(1, 4001, 100):
                d = bins.get(b)
                if d and d["counts"].sum() > 0:
                    tot = d["counts"].sum()
                    for node in range(10):
                        heat_rows.append({"structure": st_name, "structure_label": STRUCT_LABEL[st_name],
                                          "algorithm": algo, "bin_start": b, "bin_end": b + 99,
                                          "mec_node": node, "count": float(d["counts"][node]),
                                          "share": float(d["counts"][node] / tot),
                                          "total_service_steps": float(tot), "episodes_in_bin": d["episodes"]})
                else:
                    for node in range(10):
                        heat_rows.append({"structure": st_name, "structure_label": STRUCT_LABEL[st_name],
                                          "algorithm": algo, "bin_start": b, "bin_end": b + 99,
                                          "mec_node": node, "count": 0.0, "share": float("nan"),
                                          "total_service_steps": 0.0, "episodes_in_bin": 0})
    ns.write_csv(DATA / "action_concentration_12groups.csv", act_rows)
    ns.write_csv(DATA / "action_heatmap_bins.csv", heat_rows)
    # 6 network capacity & performance merge
    np_rows = []
    np_map = {}
    with open(AUDIT / "network_parameter_comparison.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            np_map[(r["algorithm"], r["hidden_dims"])] = r
    cap_rows = []
    for imp in imp_rows:
        np_r = np_map.get((imp["algorithm"], imp["hidden_dims"]), {})
        cap_rows.append({**imp,
                         "online_trainable_network_parameters": np_r.get("online_trainable_network_parameters"),
                         "deployment_decision_parameters_action_path": np_r.get("deployment_decision_parameters_action_path"),
                         "single_decision_macs_action_path": np_r.get("single_decision_macs_action_path"),
                         "single_decision_flops_action_path": np_r.get("single_decision_flops_action_path"),
                         "reduction_vs_256_256_deployment_params_pct": np_r.get("reduction_vs_256_256_deployment_params_pct"),
                         "reduction_vs_256_256_decision_flops_pct": np_r.get("reduction_vs_256_256_decision_flops_pct")})
    ns.write_csv(DATA / "network_capacity_performance.csv", cap_rows)
    # save M100 curves per group maybe baseline etc already in one
    # summary json
    summary = {
        "schema": "k11a_netsize_analysis_summary_v1", "generated_at": ns.now_bjt(),
        "n_groups": 12, "groups": [group_key(s, a) for s in STRUCTS_ORDER for a in ALGOS],
        "n_new_groups": 8, "n_baseline_reused_groups": 4,
        "n_episodes_total_12groups": 48000, "task_order_aligned_12groups": bool(id_aligned),
        "baseline_source_policy": "Original K11-A first 4000 rows only; FixedLR/5000+ tails excluded",
        "training_validation": val_rows,
        "windows": [{"name": n, "start": lo, "end": hi} for n, lo, hi in WINDOWS],
        "m100_definition": "trailing up-to-100 episode window; Episode 100..4000 plotted; no extra smoothing",
        "window_metrics": w_rows,
        "improvements": imp_rows,
        "late_m100_stats": late_stats_all,
        "algorithm_distinction": dist_rows,
        "algorithm_pairwise_reward_diff": pair_rows,
        "action_concentration": act_rows,
        "network_capacity_performance": cap_rows,
        "m100_curves_rows": len(curve_rows),
        "notes": [
            "All windows computed from raw episode rows (not from M100 re-averaging).",
            "L_success window means use successful tasks only, task-equal; failures never zero-filled.",
            "Cumulative latency and navigation steps definitions unchanged original K11-A.",
            "Stability std is sample std (ddof=1) over last-1000-episode M100 curve points; slope is OLS per episode; max drawdown is running-peak minus value max over that range.",
            "stability_class is a descriptive heuristic (late M100 mean >=0.65 and trend over last1000 >0.01 -> rising; trend<-0.01 -> degrading; else stable); not a significance test.",
            "Action concentration uses trailing 100-episode bins and collision definition max_share>=0.8 or normalized entropy<=0.3 inherited from K11-A-FixedLR method; high concentration is not automatically policy collapse (feasible MEC sets matter).",
            "Single training seed; M100 adjacent windows correlated; no independent-sample significance tests.",
            "Theoretical MACs/FLOPs are not measured inference latency.",
        ],
    }
    ns.write_json_atomic(DATA / "analysis_summary.json", summary)
    # audits markdown
    L = ["# K11-A-NetSize — Training Consistency Audit", "", f"Generated at: {ns.now_bjt()}", ""]
    L.append(f"- 12 groups × 4000 episodes = 48,000 episode rows; 8 new groups + 4 original baseline first-4000 reuse.")
    L.append(f"- Task order aligned across all 12 groups: **{id_aligned}**.")
    L.append(f"- All group validation pass: **{all_val_ok}**.")
    L.append("")
    L.append("| Structure | Algorithm | Rows | Max reward identity err | Max L identity err | Max LR sched err | Max epsilon sched err | Missing keys | Pass |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in val_rows:
        L.append(f"| {r['structure']} | {r['algorithm']} | {r['n_rows']} | {r['max_reward_identity_err']:.2e} | {r['max_L_identity_err']:.2e} | {r['max_lr_schedule_err']:.2e} | {r['max_epsilon_schedule_err']:.2e} | {r['missing_keys']} | {'PASS' if r['pass'] else 'FAIL'} |")
    L.append("")
    L.append("All metrics/windows/M100 computed from raw per-episode history; baseline uses original K11-A first 4000 rows only; no FixedLR data; no closed-loop verification performed.")
    (AUDIT / "TRAINING_CONSISTENCY_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / "TRAINING_CONSISTENCY_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    ns.write_json_atomic(DATA / "analysis_done.json", {"time": ns.now_bjt(), "ok": True, "n_groups": 12,
                                                        "m100_rows": len(curve_rows), "window_rows": len(w_rows),
                                                        "task_order_aligned": bool(id_aligned), "validation_all_pass": all_val_ok})
    print(json.dumps({"ok": True, "n_groups": 12, "m100_rows": len(curve_rows), "window_rows": len(w_rows),
                      "action_rows": len(act_rows), "heat_rows": len(heat_rows), "validation_all_pass": all_val_ok},
                     ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3", action="store_true")
    ap.add_argument("--structure", default="")
    args = ap.parse_args()
    if args.stage3:
        if args.structure not in ("hidden_128_128", "hidden_256_128"):
            raise SystemExit("--stage3 requires --structure hidden_128_128|hidden_256_128")
        run_stage3(args.structure)
    else:
        run_full()


if __name__ == "__main__":
    main()
