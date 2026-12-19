#!/usr/bin/env python3
"""K11 comprehensive analysis: all-metrics tables, LCSR curves, K11-D weight
sensitivity CSV, paired common-success analysis with task/cluster bootstrap CI,
training statistics, K11-E? (K11-A/B) checkpoint tables and Pareto set.

Incrementally reads only completed audited journals; safe to re-run."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
from k11_metrics import (read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file)

ROOT = kc.K11_ROOT
K10A = kc.K10A_DIR
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
P9K = kc.P9K
K10_RUN = Path("/data/citynav_mec/runs/p9_k/k10/K10-A")
K11_RUN = kc.SERVER_RUN_ROOT
ALGOS5 = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGOS_AB = ["dqn", "ddpg", "ppo"]
AB_EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
ALPHAS = [round(i / 10.0, 1) for i in range(11)]
VAL_FIXED = {
    "min_latency": "Min-Latency",
    "max_quality_sr": "Max-Quality-SR",
    "weighted05_sr": "Weighted05-SR",
}
FIXED_SRC = {
    "min_latency": K10A / "val_seen/min_latency/journal.jsonl",
    "max_quality_sr": K10A / "val_seen/max_quality_sr/journal.jsonl",
    "weighted05_sr": K10A / "val_seen/weighted05_sr/journal.jsonl",
}
ALGO_COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "ppo": "#2ca02c", "sac": "#ff7f0e", "td3": "#9467bd"}


def now_bjt():
    return kc.now_bjt()


def safe_audit(rows, tasks, split, ep=None, sha=None):
    try:
        return audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=sha)
    except Exception as e:
        return {"audit_pass": False, "n_errors": 1, "errors": [str(e)], "max_reward_error": None,
                "max_history_before_error": None, "max_history_after_error": None,
                "metrics": compute_metrics(rows) if rows else compute_metrics([])}


def metric_row(**kwargs):
    base = {
        "experiment": "", "group": "", "split": "", "variant": "", "strategy": "",
        "strategy_name": "", "algorithm": "", "checkpoint_episode": "", "alpha": "",
        "n": 0, "n_success": 0, "n_failure": 0, "avg_reward": None, "sr": None,
        "success_avg_single_step_latency_ms": None, "success_avg_cumulative_latency_ms": None,
        "success_avg_cumulative_latency_s": None, "lcsr_100": None, "lcsr_120": None,
        "lcsr_150": None, "lcsr_200": None, "lcsr_primary": None,
        "result_source": "", "reuse_status": "", "source_journal": "", "journal_sha256": "",
        "checkpoint_sha256": "", "audit_pass": False, "max_reward_error": None,
        "max_history_error": None,
    }
    base.update(kwargs)
    return base


def load_tasks_cache():
    return {"dev300": kc.load_tasks("dev300"), "val_seen": kc.load_tasks("val_seen")}


def collect_all(tasks_cache):
    rows_out = []
    curves = []
    raw_cache = {}

    def add_journal(experiment, group, split, variant, strategy, strategy_name, algorithm,
                    ep, alpha, journal_path, result_source, reuse_status, checkpoint_sha=None):
        jp = Path(journal_path)
        if not jp.exists():
            return None
        if jp.resolve().is_relative_to(ROOT.resolve()) and experiment in ("K11-A", "K11-B", "K11-C", "K11-D") and not (jp.parent / "DONE").exists():
            return None
        rows = read_journal(jp)
        tasks, _, msha = tasks_cache[split]
        expected_ep = int(ep) if ep not in ("", None) else None
        if expected_ep is None and rows:
            expected_ep = rows[0].get("checkpoint_episode")
        exp_sha = checkpoint_sha
        if exp_sha is None and rows:
            exp_sha = rows[0].get("checkpoint_sha256")
        aud = safe_audit(rows, tasks, split, expected_ep, exp_sha)
        m = aud["metrics"]
        row = metric_row(
            experiment=experiment, group=group, split=split, variant=variant, strategy=strategy,
            strategy_name=strategy_name, algorithm=algorithm,
            checkpoint_episode=(ep if ep not in ("", None) else ""), alpha=(alpha if alpha not in ("", None) else ""),
            n=m.get("n", len(rows)), n_success=m.get("n_success", 0), n_failure=m.get("n_failure", 0),
            avg_reward=m.get("avg_reward"), sr=m.get("sr"),
            success_avg_single_step_latency_ms=m.get("success_avg_single_step_latency_ms"),
            success_avg_cumulative_latency_ms=m.get("success_avg_cumulative_latency_ms"),
            success_avg_cumulative_latency_s=m.get("success_avg_cumulative_latency_s"),
            lcsr_100=m.get("lcsr_100"), lcsr_120=m.get("lcsr_120"), lcsr_150=m.get("lcsr_150"),
            lcsr_200=m.get("lcsr_200"), lcsr_primary=m.get("lcsr_primary"),
            result_source=result_source, reuse_status=reuse_status, source_journal=str(jp),
            journal_sha256=sha256_file(jp), checkpoint_sha256=(exp_sha or ""),
            audit_pass=bool(aud.get("audit_pass") and len(rows) == len(tasks)),
            max_reward_error=aud.get("max_reward_error"),
            max_history_error=max(aud.get("max_history_before_error") or 0.0, aud.get("max_history_after_error") or 0.0),
        )
        rows_out.append(row)
        raw_cache[(experiment, group, split, strategy, str(ep), str(alpha))] = (rows, jp)
        taus, vals = lcsr_curve(rows, 0, 400, 1)
        for t, v in zip(taus, vals):
            curves.append({
                "experiment": experiment, "group": group, "split": split, "variant": variant,
                "strategy": strategy, "strategy_name": strategy_name, "algorithm": algorithm,
                "checkpoint_episode": row["checkpoint_episode"], "alpha": row["alpha"],
                "reuse_status": reuse_status, "tau_ms": t, "lcsr": v,
            })
        print(f"  loaded {experiment}/{group}/{split}/{strategy}/ep{row['checkpoint_episode']}/a{row['alpha']} n={len(rows)} pass={row['audit_pass']} rew={m.get('avg_reward')}")
        return row

    # K10-A Dev-300 45
    for algo in ALGOS5:
        for ep in AB_EPS:
            add_journal("K10-A", "k10a_dev300", "dev300", "K10-A", algo, algo.upper(), algo, ep, "",
                        K10A / f"dev300/{algo}/ep{ep}/journal.jsonl",
                        "K10-A historical Dev-300 single-step result (read-only)", "historical_source_k10a", None)
    # K10-A Val-Seen formal 5
    for algo in ALGOS5:
        p = K10A / f"val_seen/{algo}/journal.jsonl"
        if p.exists():
            mm = json.loads((K10A / f"val_seen/{algo}/metrics.json").read_text())
            ep = mm.get("checkpoint_episode")
            add_journal("K10-A", "k10a_val_seen_formal", "val_seen", "K10-A", algo, algo.upper(), algo, ep, "",
                        p, "K10-A historical formal Val-Seen (C1 per algorithm)", "historical_source_k10a",
                        mm.get("checkpoint_sha256"))
    # K10-A Val-Seen supplement ep5000 (dqn/ddpg/td3)
    for algo in ["dqn", "ddpg", "td3"]:
        p = K10A / f"val_seen_ep5000/{algo}/journal.jsonl"
        if p.exists():
            mm = json.loads((K10A / f"val_seen_ep5000/{algo}/metrics.json").read_text())
            add_journal("K10-A", "k10a_val_seen_ep5000_supplement", "val_seen", "K10-A", algo, algo.upper(),
                        algo, 5000, "", p, "K10-A historical supplement ep5000 (not used for selection)",
                        "historical_source_k10a_supplement", mm.get("checkpoint_sha256"))
    # K10-A fixed historical (Val-Seen)
    for fk, disp in VAL_FIXED.items():
        p = FIXED_SRC[fk]
        if p.exists():
            mm = json.loads((K10A / f"val_seen/{fk}/metrics.json").read_text())
            add_journal("K10-A", "k10a_fixed_val_seen", "val_seen", "K10-A", fk, disp, "", None, "",
                        p, "K10-A reused historical K7-D-SR fixed policy with K10-A reward",
                        "historical_reused_fixed", None)
    # K11-A/B Dev-300 54
    for variant, vroot in [("K11-A", "k11a_sr_replace"), ("K11-B", "k11b_sr_append")]:
        for algo in ALGOS_AB:
            for ep in AB_EPS:
                p = ROOT / vroot / "dev300" / algo / f"ep{ep}" / "journal.jsonl"
                if p.exists():
                    rows = read_journal(p)
                    sha = rows[0].get("checkpoint_sha256") if rows else None
                    add_journal(variant, f"{vroot.lower()}_dev300", "dev300", variant, algo, algo.upper(),
                                algo, ep, "", p, f"{variant} new continuous Dev-300 closed-loop",
                                "new_continuous_k11", sha)
    # K11-A/B Val-Seen selected 6
    for variant, vroot in [("K11-A", "k11a_sr_replace"), ("K11-B", "k11b_sr_append")]:
        for algo in ALGOS_AB:
            sp = ROOT / vroot / "data" / f"selection_{algo}.json"
            p = ROOT / vroot / "val_seen" / algo / "journal.jsonl"
            if not p.exists():
                continue
            ep = None; sha = None
            if sp.exists():
                try:
                    sel = json.loads(sp.read_text()); ep = int(sel["selected_episode"]); sha = sel.get("selected_checkpoint_sha256")
                except Exception:
                    pass
            if ep is None:
                rows0 = read_journal(p); ep = rows0[0].get("checkpoint_episode") if rows0 else None; sha = rows0[0].get("checkpoint_sha256") if rows0 else None
            add_journal(variant, f"{vroot.lower()}_val_seen", "val_seen", variant, algo, algo.upper(),
                        algo, ep, "", p, f"{variant} new continuous Val-Seen selected C1 checkpoint",
                        "new_continuous_k11", sha)
    # K11-C new Val-Seen DDPG ep3500
    p = ROOT / "k11c_checkpoint_reselection/val_seen_runs/ddpg_ep3500/journal.jsonl"
    if p.exists():
        add_journal("K11-C", "k11c_val_seen_new", "val_seen", "K10-A", "ddpg", "DDPG", "ddpg", 3500, "",
                    p, "K11-C new continuous Val-Seen DDPG ep3500", "new_continuous_k11c", None)
    # K11-D Dev-300 11 alphas
    for a in ALPHAS:
        tag = f"{a:.1f}"
        p = ROOT / "k11d_weight_sensitivity/dev300" / f"weighted_alpha_{tag}" / "journal.jsonl"
        if p.exists():
            add_journal("K11-D", "k11d_dev300", "dev300", "K11-D", f"weighted_alpha_{tag}",
                        f"Weighted-SR alpha={tag}", "", None, tag, p,
                        "K11-D new continuous Dev-300 weighted alpha", "new_continuous_k11d", None)
    # K11-D Val-Seen 11 (new + historical reuse)
    for a in ALPHAS:
        tag = f"{a:.1f}"
        p = ROOT / "k11d_weight_sensitivity/val_seen" / f"weighted_alpha_{tag}" / "journal.jsonl"
        comp_p = ROOT / "k11d_weight_sensitivity/val_seen" / f"weighted_alpha_{tag}" / "complete.json"
        if p.exists():
            comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
            reuse = "historical_reused_exact_equivalent" if comp.get("reused_historical") else "new_continuous_k11d"
            add_journal("K11-D", "k11d_val_seen", "val_seen", "K11-D", f"weighted_alpha_{tag}",
                        f"Weighted-SR alpha={tag}", "", None, tag, p,
                        "K11-D Val-Seen weighted alpha", reuse, None)
        elif a == 0.0 and FIXED_SRC["min_latency"].exists():
            add_journal("K11-D", "k11d_val_seen", "val_seen", "K11-D", "weighted_alpha_0.0",
                        "Weighted-SR alpha=0.0", "", None, "0.0", FIXED_SRC["min_latency"],
                        "K11-D Val-Seen alpha0.0 reused historical K10-A Min-Latency exact equivalent",
                        "historical_reused_exact_equivalent", None)
        elif a == 0.5 and FIXED_SRC["weighted05_sr"].exists():
            add_journal("K11-D", "k11d_val_seen", "val_seen", "K11-D", "weighted_alpha_0.5",
                        "Weighted-SR alpha=0.5", "", None, "0.5", FIXED_SRC["weighted05_sr"],
                        "K11-D Val-Seen alpha0.5 reused historical K10-A Weighted05-SR exact equivalent",
                        "historical_reused_exact_equivalent", None)
    return rows_out, curves, raw_cache


def write_csv(path, rows, fieldnames=None):
    if not rows:
        Path(path).write_text("")
        return
    if fieldnames is None:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_all_metrics(rows):
    write_csv(ROOT / "K11_ALL_METRICS.csv", rows)
    (ROOT / "K11_ALL_METRICS.json").write_text(json.dumps(rows, indent=2) + "\n")
    (DATA / "k11_all_metrics.json").write_text(json.dumps(rows, indent=2) + "\n")


def write_curves(curves):
    # sort deterministically
    curves = sorted(curves, key=lambda r: (r["split"], r["experiment"], r["strategy"], str(r["checkpoint_episode"]),
                                           str(r["alpha"]), r["tau_ms"]))
    write_csv(ROOT / "K11_LCSR_CURVES.csv", curves,
              ["split", "experiment", "group", "variant", "strategy", "strategy_name", "algorithm",
               "checkpoint_episode", "alpha", "reuse_status", "tau_ms", "lcsr"])
    return curves


def build_weight_sensitivity(rows):
    out = []
    for split in ["dev300", "val_seen"]:
        for a in ALPHAS:
            tag = f"{a:.1f}"
            match = [r for r in rows if r["group"] == f"k11d_{'dev300' if split=='dev300' else 'val_seen'}"
                     and r["strategy"] == f"weighted_alpha_{tag}"]
            if not match:
                continue
            r = match[0]
            comp_p = ROOT / "k11d_weight_sensitivity" / split / f"weighted_alpha_{tag}" / "complete.json"
            comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
            bt = comp.get("boundary_audit_totals", {})
            out.append({
                "split": split, "alpha": a, "strategy": r["strategy"], "n": r["n"],
                "n_success": r["n_success"], "n_failure": r["n_failure"],
                "avg_reward": r["avg_reward"], "sr": r["sr"],
                "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                "success_avg_cumulative_latency_s": r["success_avg_cumulative_latency_s"],
                "lcsr_100": r["lcsr_100"], "lcsr_120": r["lcsr_120"], "lcsr_150": r["lcsr_150"],
                "lcsr_200": r["lcsr_200"], "reuse_status": r["reuse_status"],
                "audit_pass": r["audit_pass"], "source_journal": r["source_journal"],
                "journal_sha256": r["journal_sha256"],
                "boundary_n_decisions": bt.get("n_decisions", ""),
                "boundary_no_feasible_decisions": bt.get("no_feasible_decisions", ""),
                "boundary_single_feasible_decisions": bt.get("single_feasible_decisions", ""),
                "boundary_tie_dmin_decisions": bt.get("tie_dmin_decisions", ""),
                "boundary_tie_qmax_decisions": bt.get("tie_qmax_decisions", ""),
                "boundary_mismatch_min_latency": bt.get("mismatch_min_latency", ""),
                "boundary_mismatch_weighted05_ref": bt.get("mismatch_weighted05_ref", ""),
                "boundary_mismatch_max_quality_random_tie": bt.get("mismatch_max_quality_random_tie", ""),
                "boundary_tie_qmax_random_tie_different": bt.get("tie_qmax_random_tie_different", ""),
            })
    write_csv(ROOT / "K11_WEIGHT_SENSITIVITY.csv", out)
    (DATA / "k11d_weight_sensitivity_metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def task_maps(rows):
    return {str(r["task_id"]): str(r.get("map", "")) for r in rows}


def bootstrap_diff(y_a, y_b, maps=None, n_boot=2000, seed=123, cluster=True):
    """Paired bootstrap CI for mean(y_a - y_b). If cluster, resample unique maps
    (scenario-level correlation) with replacement, keeping all tasks in each map."""
    n = len(y_a)
    if n == 0:
        return None
    d = np.asarray(y_a, float) - np.asarray(y_b, float)
    mean_d = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    task_boot = d[idx].mean(axis=1)
    out = {"mean_diff": mean_d, "ci_task_low": float(np.percentile(task_boot, 2.5)),
           "ci_task_high": float(np.percentile(task_boot, 97.5))}
    if cluster and maps is not None:
        uniq = sorted(set(maps))
        if len(uniq) > 1:
            groups = {}
            for i, m in enumerate(maps):
                groups.setdefault(m, []).append(i)
            g_vals = {m: d[groups[m]] for m in uniq}
            rng2 = np.random.default_rng(seed + 1)
            boots = []
            for _ in range(n_boot):
                pick = rng2.integers(0, len(uniq), size=len(uniq))
                pooled = np.concatenate([g_vals[uniq[j]] for j in pick])
                boots.append(float(np.mean(pooled)))
            out["ci_map_low"] = float(np.percentile(boots, 2.5))
            out["ci_map_high"] = float(np.percentile(boots, 97.5))
            out["n_map_clusters"] = len(uniq)
        else:
            out["ci_map_low"] = out["ci_task_low"]; out["ci_map_high"] = out["ci_task_high"]; out["n_map_clusters"] = len(uniq)
    else:
        out["ci_map_low"] = None; out["ci_map_high"] = None; out["n_map_clusters"] = None
    return out


def paired_comparison(name_a, rows_a, name_b, rows_b, split, experiment_group):
    if len(rows_a) != len(rows_b):
        return None
    ma = {str(r["task_id"]): r for r in rows_a}
    mb = {str(r["task_id"]): r for r in rows_b}
    ids = sorted(ma.keys())
    if len(ids) != len(rows_a) or set(ma) != set(mb):
        return None
    A = [ma[i] for i in ids]; B = [mb[i] for i in ids]
    sa = np.array([1.0 if r["success"] else 0.0 for r in A])
    sb = np.array([1.0 if r["success"] else 0.0 for r in B])
    both = (sa > 0.5) & (sb > 0.5)
    a_only = (sa > 0.5) & (sb < 0.5)
    b_only = (sa < 0.5) & (sb > 0.5)
    both_fail = (sa < 0.5) & (sb < 0.5)
    maps = [str(r.get("map", "")) for r in A]
    sr_boot = bootstrap_diff(sa, sb, maps=maps, n_boot=2000, seed=101, cluster=True)
    ra = np.array([float(r["actual_episode_reward"]) for r in A])
    rb = np.array([float(r["actual_episode_reward"]) for r in B])
    rew_boot = bootstrap_diff(ra, rb, maps=maps, n_boot=2000, seed=102, cluster=True)
    common_idx = [i for i in range(len(ids)) if both[i]]
    def lat_vals(rows):
        vals = []
        for i in common_idx:
            r = rows[i]; T = int(r["valid_mec_service_count"])
            if T <= 0: return None
            vals.append(float(r["cumulative_e2e_ms"]) / T)
        return np.asarray(vals, float)
    lat_a = lat_vals(A); lat_b = lat_vals(B)
    d_a = np.asarray([float(A[i]["cumulative_e2e_ms"]) for i in common_idx], float)
    d_b = np.asarray([float(B[i]["cumulative_e2e_ms"]) for i in common_idx], float)
    common_maps = [maps[i] for i in common_idx]
    out = {
        "analysis_group": experiment_group, "split": split, "strategy_a": name_a, "strategy_b": name_b,
        "n_tasks": len(ids), "both_success": int(both.sum()), "only_a_success": int(a_only.sum()),
        "only_b_success": int(b_only.sum()), "both_fail": int(both_fail.sum()),
        "sr_a": float(sa.mean()), "sr_b": float(sb.mean()), "sr_diff_a_minus_b": float(sr_boot["mean_diff"]),
        "sr_diff_ci95_task_low": sr_boot["ci_task_low"], "sr_diff_ci95_task_high": sr_boot["ci_task_high"],
        "sr_diff_ci95_map_low": sr_boot["ci_map_low"], "sr_diff_ci95_map_high": sr_boot["ci_map_high"],
        "n_map_clusters": sr_boot["n_map_clusters"],
        "avg_reward_a": float(ra.mean()), "avg_reward_b": float(rb.mean()),
        "avg_reward_diff_a_minus_b": float(rew_boot["mean_diff"]),
        "avg_reward_diff_ci95_task_low": rew_boot["ci_task_low"], "avg_reward_diff_ci95_task_high": rew_boot["ci_task_high"],
        "avg_reward_diff_ci95_map_low": rew_boot["ci_map_low"], "avg_reward_diff_ci95_map_high": rew_boot["ci_map_high"],
        "common_success_n": len(common_idx),
        "common_success_avg_single_step_latency_a_ms": (float(lat_a.mean()) if lat_a is not None and len(lat_a) else None),
        "common_success_avg_single_step_latency_b_ms": (float(lat_b.mean()) if lat_b is not None and len(lat_b) else None),
        "common_success_latency_diff_a_minus_b_ms": None,
        "common_success_latency_diff_ci95_task_low": None, "common_success_latency_diff_ci95_task_high": None,
        "common_success_latency_diff_ci95_map_low": None, "common_success_latency_diff_ci95_map_high": None,
        "common_success_a_lower_latency_ratio": None, "common_success_b_lower_latency_ratio": None,
        "common_success_avg_cumulative_latency_a_ms": float(d_a.mean()) if len(d_a) else None,
        "common_success_avg_cumulative_latency_b_ms": float(d_b.mean()) if len(d_b) else None,
        "common_success_cumulative_latency_diff_a_minus_b_ms": None,
        "common_success_cumulative_latency_diff_ci95_task_low": None,
        "common_success_cumulative_latency_diff_ci95_task_high": None,
        "common_success_cumulative_latency_diff_ci95_map_low": None,
        "common_success_cumulative_latency_diff_ci95_map_high": None,
        "note": "task-ID paired; CI task-level bootstrap and map-cluster bootstrap account for within-scenario correlation; single training seed task-level interval not a multi-seed stability claim",
    }
    if lat_a is not None and len(lat_a) > 0:
        lb = bootstrap_diff(lat_a, lat_b, maps=common_maps, n_boot=2000, seed=103, cluster=True)
        out["common_success_latency_diff_a_minus_b_ms"] = lb["mean_diff"]
        out["common_success_latency_diff_ci95_task_low"] = lb["ci_task_low"]
        out["common_success_latency_diff_ci95_task_high"] = lb["ci_task_high"]
        out["common_success_latency_diff_ci95_map_low"] = lb["ci_map_low"]
        out["common_success_latency_diff_ci95_map_high"] = lb["ci_map_high"]
        lower = lat_a < lat_b; equal = np.isclose(lat_a, lat_b)
        out["common_success_a_lower_latency_ratio"] = float(np.mean(lower))
        out["common_success_b_lower_latency_ratio"] = float(np.mean(lat_b < lat_a))
        out["common_success_latency_equal_ratio"] = float(np.mean(equal))
        ld = bootstrap_diff(d_a, d_b, maps=common_maps, n_boot=2000, seed=104, cluster=True)
        out["common_success_cumulative_latency_diff_a_minus_b_ms"] = ld["mean_diff"]
        out["common_success_cumulative_latency_diff_ci95_task_low"] = ld["ci_task_low"]
        out["common_success_cumulative_latency_diff_ci95_task_high"] = ld["ci_task_high"]
        out["common_success_cumulative_latency_diff_ci95_map_low"] = ld["ci_map_low"]
        out["common_success_cumulative_latency_diff_ci95_map_high"] = ld["ci_map_high"]
        out["common_success_avg_single_step_latency_a_ms"] = float(lat_a.mean())
        out["common_success_avg_single_step_latency_b_ms"] = float(lat_b.mean())
    return out


def build_paired(rows, raw_cache, tasks_cache):
    # map to get rows by group/strategy
    def get_rows(group, split, strategy):
        for k, (rows_, jp) in raw_cache.items():
            if k[1] == group and k[2] == split and k[3] == strategy:
                return rows_
        return None
    out = []
    # Val-Seen Weighted05 historical rows
    w_rows = get_rows("k10a_fixed_val_seen", "val_seen", "weighted05_sr")
    if w_rows:
        # K10-A formal 5 DRL
        for algo in ALGOS5:
            rr = get_rows("k10a_val_seen_formal", "val_seen", algo)
            if rr:
                c = paired_comparison(f"K10-A:{algo.upper()}", rr, "K10-A:Weighted05-SR", w_rows, "val_seen", "vs_weighted05_sr")
                if c: out.append(c)
        for algo in ALGOS_AB:
            rr = get_rows("k11a_sr_replace_val_seen", "val_seen", algo)
            if rr:
                c = paired_comparison(f"K11-A:{algo.upper()}", rr, "K10-A:Weighted05-SR", w_rows, "val_seen", "vs_weighted05_sr")
                if c: out.append(c)
            rr = get_rows("k11b_sr_append_val_seen", "val_seen", algo)
            if rr:
                c = paired_comparison(f"K11-B:{algo.upper()}", rr, "K10-A:Weighted05-SR", w_rows, "val_seen", "vs_weighted05_sr")
                if c: out.append(c)
        # K11-C new DDPG3500 vs Weighted05
        rr = get_rows("k11c_val_seen_new", "val_seen", "ddpg")
        if rr:
            c = paired_comparison("K11-C:K10-A DDPG ep3500", rr, "K10-A:Weighted05-SR", w_rows, "val_seen", "vs_weighted05_sr")
            if c: out.append(c)
        # Cross-variant same algorithm (Val-Seen)
        for algo in ALGOS_AB:
            k10 = get_rows("k10a_val_seen_formal", "val_seen", algo)
            k11a = get_rows("k11a_sr_replace_val_seen", "val_seen", algo)
            k11b = get_rows("k11b_sr_append_val_seen", "val_seen", algo)
            for pair_name, ra, rb, la, lb in [
                ("K11-A_vs_K10-A", k11a, k10, "K11-A", "K10-A"),
                ("K11-B_vs_K10-A", k11b, k10, "K11-B", "K10-A"),
                ("K11-B_vs_K11-A", k11b, k11a, "K11-B", "K11-A")]:
                if ra and rb:
                    c = paired_comparison(f"{la}:{algo.upper()}", ra, f"{lb}:{algo.upper()}", rb, "val_seen", "cross_variant")
                    if c: out.append(c)
        # Dev-300 fixed Weighted05 rows from K11-D alpha 0.5 (if available)
        w_dev = get_rows("k11d_dev300", "dev300", "weighted_alpha_0.5")
        if w_dev:
            for variant, rootgroup in [("K10-A", None), ("K11-A", "k11a_sr_replace_dev300"), ("K11-B", "k11b_sr_append_dev300")]:
                for algo in (ALGOS5 if variant == "K10-A" else ALGOS_AB):
                    if variant == "K10-A":
                        # use per-algo C1 selected from K10A dev300 journals
                        from k11c_select_dev300 import select_C1
                        # find rows via raw cache group
                        cand = []
                        for ep in AB_EPS:
                            rr = get_rows("k10a_dev300", "dev300", algo) if False else None
                        # retrieve from selection file C1 per algo from K10A
                        sel_info = None
                        try:
                            selj = json.loads((ROOT / "data/k11c_dev300_reselection.json").read_text())
                        except Exception:
                            selj = {}
                        # K10A per-algo C1: find from all journals
                        best = None
                        for ep in AB_EPS:
                            for k, (rows_, jp) in raw_cache.items():
                                if k[0] == "K10-A" and k[1] == "k10a_dev300" and k[2] == "dev300" and k[3] == algo and k[4] == str(ep):
                                    m = compute_metrics(rows_)
                                    if best is None or m["avg_reward"] > best[0]:
                                        best = (m["avg_reward"], rows_)
                        rr = best[1] if best else None
                        label = f"K10-A:{algo.upper()} (C1 per-algo)"
                    else:
                        # K11 A/B use C1-selected checkpoint (selection file)
                        vroot = "k11a_sr_replace" if variant == "K11-A" else "k11b_sr_append"
                        sp = ROOT / vroot / "data" / f"selection_{algo}.json"
                        rr = None; ep = None
                        if sp.exists():
                            try:
                                sel = json.loads(sp.read_text()); ep = int(sel["selected_episode"])
                            except Exception:
                                pass
                        if ep is not None:
                            for k, (rows_, jp) in raw_cache.items():
                                if k[1] == rootgroup and k[2] == "dev300" and k[3] == algo and k[4] == str(ep):
                                    rr = rows_; break
                        label = f"{variant}:{algo.upper()} (C1 selected)"
                    if rr:
                        c = paired_comparison(label, rr, "K11-D:Weighted alpha=0.5 (Dev-300)", w_dev, "dev300", "vs_weighted05_sr")
                        if c: out.append(c)
        # Cross-variant Dev300 K10-A vs K11-A/B C1 selected (per algo)
        for algo in ALGOS_AB:
            k10_best = None
            for k, (rows_, jp) in raw_cache.items():
                if k[0] == "K10-A" and k[1] == "k10a_dev300" and k[2] == "dev300" and k[3] == algo:
                    m = compute_metrics(rows_)
                    if k10_best is None or m["avg_reward"] > k10_best[0]:
                        k10_best = (m["avg_reward"], rows_)
            k10 = k10_best[1] if k10_best else None
            for variant, rootgroup in [("K11-A", "k11a_sr_replace_dev300"), ("K11-B", "k11b_sr_append_dev300")]:
                vroot = "k11a_sr_replace" if variant == "K11-A" else "k11b_sr_append"
                sp = ROOT / vroot / "data" / f"selection_{algo}.json"
                rr = None
                if sp.exists():
                    try:
                        ep = int(json.loads(sp.read_text())["selected_episode"])
                        for k, (rows_, jp) in raw_cache.items():
                            if k[1] == rootgroup and k[2] == "dev300" and k[3] == algo and k[4] == str(ep):
                                rr = rows_; break
                    except Exception:
                        pass
                if k10 and rr:
                    c = paired_comparison(f"{variant}:{algo.upper()}", rr, f"K10-A:{algo.upper()}", k10, "dev300", "cross_variant")
                    if c: out.append(c)
    # Add weighted pair vs alpha0.5? optional not required
    write_csv(ROOT / "K11_PAIRED_SUCCESS_ANALYSIS.csv", out)
    (DATA / "k11_paired_success_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def training_stats():
    stats = {"generated_at": now_bjt(), "runs": {}, "m100_curves": []}
    paths = []
    for algo in ["dqn", "ddpg", "ppo", "td3", "sac"]:
        p = K10_RUN / f"D_{algo}" / "history.jsonl"
        if p.exists():
            paths.append(("K10-A", algo, p))
    for variant in ["K11-A", "K11-B"]:
        for algo in ["dqn", "ddpg", "ppo"]:
            p = K11_RUN / variant / f"D_{algo}" / "history.jsonl"
            if p.exists():
                paths.append((variant, algo, p))
    for variant, algo, p in paths:
        rows = []
        for ln in open(p):
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        if not rows:
            continue
        rows = [r for r in rows if "episode" in r]
        rows.sort(key=lambda r: int(r["episode"]))
        def agg(sub):
            if not sub: return None
            n = len(sub); succ = [r for r in sub if r.get("success")]
            rew = [float(r["actual_episode_reward"]) for r in sub]
            ls = [float(r["cumulative_e2e_ms"]) / int(r["valid_mec_service_count"]) for r in succ if int(r.get("valid_mec_service_count", 0)) > 0]
            # prefer logged avg_single_step_latency_ms (same D/T)
            ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
            return {"n": n, "avg_reward": float(np.mean(rew)), "sr": len(succ) / n,
                    "success_avg_single_step_latency_ms": (float(np.mean(ls)) if ls else None),
                    "success_avg_cumulative_latency_ms": (float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None),
                    "reward_std": float(np.std(rew)),
                    "sr_std_episode": float(np.std([1.0 if r.get("success") else 0.0 for r in sub])),
                    "n_zero_service": sum(1 for r in sub if int(r.get("valid_mec_service_count", 0)) <= 0)}
        first500 = agg(rows[:500]); last500 = agg(rows[-500:]); last1000 = agg(rows[-1000:]); first1000 = agg(rows[:1000])
        # rolling M100 M=min(100, ep)
        m100 = []
        win = deque(maxlen=100)
        for r in rows:
            win.append(r)
            if len(win) == 0: continue
            succ = [x for x in win if x.get("success")]
            ls = [float(x["avg_single_step_latency_ms"]) for x in succ if x.get("avg_single_step_latency_ms") is not None]
            ep = int(r["episode"])
            if ep % 5 == 0 or ep == 1 or ep == 5000:
                m100.append({"episode": ep, "reward_m100": float(np.mean([float(x["actual_episode_reward"]) for x in win])),
                             "sr_m100": len(succ) / len(win),
                             "latency_m100_ms": (float(np.mean(ls)) if ls else None),
                             "m100_window_len": len(win)})
        m100_sr = [x["sr_m100"] for x in m100 if x["episode"] >= max(1, rows[-1]["episode"] - 500)]
        stats["runs"][f"{variant}:{algo}"] = {
            "variant": variant, "algorithm": algo, "history_path": str(p),
            "history_sha256": sha256_file(p), "n_episodes": len(rows),
            "first500": first500, "last500": last500, "last1000": last1000, "first1000": first1000,
            "change_last500_minus_first500_reward": last500["avg_reward"] - first500["avg_reward"],
            "change_last1000_minus_first1000_reward": last1000["avg_reward"] - first1000["avg_reward"],
            "last500_reward_mean": last500["avg_reward"], "last500_reward_std": last500["reward_std"],
            "last1000_reward_mean": last1000["avg_reward"], "last1000_reward_std": last1000["reward_std"],
            "last500_sr": last500["sr"], "last1000_sr": last1000["sr"],
            "sr_fluctuation_last500_episode_std": last500["sr_std_episode"],
            "sr_fluctuation_last1000_episode_std": last1000["sr_std_episode"],
            "m100_sr_last500_std": float(np.std(m100_sr)) if m100_sr else None,
            "m100_sr_last500_min": float(np.min(m100_sr)) if m100_sr else None,
            "m100_sr_last500_max": float(np.max(m100_sr)) if m100_sr else None,
            "change_last500_minus_first500_success_latency_ms": (
                None if (last500["success_avg_single_step_latency_ms"] is None or first500["success_avg_single_step_latency_ms"] is None)
                else last500["success_avg_single_step_latency_ms"] - first500["success_avg_single_step_latency_ms"]),
        }
        for x in m100:
            stats["m100_curves"].append({"variant": variant, "algorithm": algo, **x})
    (DATA / "k11_training_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    # CSV summary
    csv_rows = []
    for k, v in stats["runs"].items():
        csv_rows.append({"run": k, "variant": v["variant"], "algorithm": v["algorithm"],
                         "n_episodes": v["n_episodes"],
                         "first500_reward": v["first500"]["avg_reward"], "first500_sr": v["first500"]["sr"],
                         "first500_latency_ms": v["first500"]["success_avg_single_step_latency_ms"],
                         "last500_reward": v["last500_reward_mean"], "last500_sr": v["last500_sr"],
                         "last500_latency_ms": v["last500"]["success_avg_single_step_latency_ms"],
                         "last1000_reward": v["last1000_reward_mean"], "last1000_sr": v["last1000_sr"],
                         "last1000_latency_ms": v["last1000"]["success_avg_single_step_latency_ms"],
                         "change_last500_minus_first500_reward": v["change_last500_minus_first500_reward"],
                         "last500_reward_std": v["last500_reward_std"], "last1000_reward_std": v["last1000_reward_std"],
                         "sr_fluctuation_last500_episode_std": v["sr_fluctuation_last500_episode_std"],
                         "m100_sr_last500_std": v["m100_sr_last500_std"],
                         "change_last500_minus_first500_latency_ms": v["change_last500_minus_first500_success_latency_ms"]})
    write_csv(DATA / "k11_training_stats.csv", csv_rows)
    write_csv(DATA / "k11_training_m100_curves.csv", stats["m100_curves"])
    return stats


def pareto_analysis(rows):
    # Val-Seen points: 11 weighted alphas + K10-A 5 DRL + K11-A 3 + K11-B 3
    pts = []
    def add_point(pid, label, category, strategy, algo, ep, alpha, r):
        if r is None or r.get("sr") is None or r.get("success_avg_single_step_latency_ms") is None:
            return
        pts.append({"point_id": pid, "label": label, "category": category, "strategy": strategy,
                    "algorithm": algo, "checkpoint_episode": ep, "alpha": alpha,
                    "sr": r["sr"], "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "avg_reward": r["avg_reward"],
                    "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                    "lcsr_120": r["lcsr_120"], "n": r["n"]})
    for a in ALPHAS:
        tag = f"{a:.1f}"
        match = [r for r in rows if r["group"] == "k11d_val_seen" and r["strategy"] == f"weighted_alpha_{tag}"]
        if match:
            add_point(f"weighted_a{tag}", f"Weighted alpha={tag}", "weighted", f"weighted_alpha_{tag}", "", None, a, match[0])
    for algo in ALGOS5:
        match = [r for r in rows if r["group"] == "k10a_val_seen_formal" and r["strategy"] == algo]
        if match:
            add_point(f"K10A_{algo}", f"K10-A {algo.upper()} (ep{match[0]['checkpoint_episode']})", "K10-A", algo, algo, match[0]["checkpoint_episode"], None, match[0])
    for variant, group in [("K11-A", "k11a_sr_replace_val_seen"), ("K11-B", "k11b_sr_append_val_seen")]:
        for algo in ALGOS_AB:
            match = [r for r in rows if r["group"] == group and r["strategy"] == algo]
            if match:
                add_point(f"{variant}_{algo}", f"{variant} {algo.upper()} (ep{match[0]['checkpoint_episode']})", variant, algo, algo, match[0]["checkpoint_episode"], None, match[0])
    # dominance on SR (maximize) and lat (minimize)
    nondom = []
    for p in pts:
        dominated = False
        for q in pts:
            if q is p: continue
            if (q["sr"] >= p["sr"] and q["success_avg_single_step_latency_ms"] <= p["success_avg_single_step_latency_ms"] and
                (q["sr"] > p["sr"] or q["success_avg_single_step_latency_ms"] < p["success_avg_single_step_latency_ms"])):
                dominated = True; break
        p["pareto_nondominated"] = not dominated
    # mark key policies
    for p in pts:
        p["key_mark"] = ""
        if p["point_id"] == "weighted_a0.0": p["key_mark"] = "Min-Latency"
        elif p["point_id"] == "weighted_a1.0": p["key_mark"] = "Weighted alpha=1.0 (deterministic tie; not Max-Quality-SR)"
        elif p["point_id"] == "weighted_a0.5": p["key_mark"] = "Weighted05-SR"
    # best DRL per spec: highest SR among DRL? also record best reward & Pareto DRL
    drl_pts = [p for p in pts if p["category"] in ("K10-A", "K11-A", "K11-B")]
    best_drl = None
    if drl_pts:
        # define best DRL by highest SR then lower latency (spec "表现最佳的 DRL 策略")
        best_drl = sorted(drl_pts, key=lambda p: (-p["sr"], p["success_avg_single_step_latency_ms"]))[0]
        for p in pts:
            if p is best_drl: p["key_mark"] = (p["key_mark"] + "; " if p["key_mark"] else "") + "Best DRL (highest SR)"
    out = {"generated_at": now_bjt(), "points": pts,
           "nondominated_point_ids": [p["point_id"] for p in pts if p["pareto_nondominated"]],
           "nondominated_labels": [p["label"] for p in pts if p["pareto_nondominated"]],
           "best_drl_by_sr_then_latency": best_drl}
    (DATA / "k11_pareto.json").write_text(json.dumps(out, indent=2) + "\n")
    write_csv(DATA / "k11_pareto_points.csv", pts)
    return out


def build_k11ab_dev300_tables(rows):
    dev = [r for r in rows if r["split"] == "dev300" and r["group"] in ("k11a_sr_replace_dev300", "k11b_sr_append_dev300")]
    out_rows = []
    # load selections
    sel_map = {}
    for variant, vroot in [("K11-A", "k11a_sr_replace"), ("K11-B", "k11b_sr_append")]:
        for algo in ALGOS_AB:
            sp = ROOT / vroot / "data" / f"selection_{algo}.json"
            if sp.exists():
                try:
                    j = json.loads(sp.read_text())
                    sel_map[(variant, algo)] = int(j["selected_episode"])
                except Exception:
                    pass
    for r in dev:
        ep = int(r["checkpoint_episode"])
        rr = dict(r)
        rr["selected_formal_C1"] = (sel_map.get((r["variant"], r["algorithm"])) == ep)
        out_rows.append(rr)
    # compute criteria across all 54 and per variant+algo using k11c-style rules
    def pick(entries, criterion, tau=120, sr_thr=0.50):
        if not entries: return None
        if criterion == "C1":
            key = lambda e: (-float(e["avg_reward"]), -float(e["sr"]), float(e["success_avg_single_step_latency_ms"]), -float(e["lcsr_120"] or 0), int(e["checkpoint_episode"]))
            return sorted(entries, key=key)[0]
        if criterion == "C2":
            key = lambda e: (-float(e["sr"]), float(e["success_avg_single_step_latency_ms"]), -float(e["avg_reward"]), -float(e["lcsr_120"] or 0), int(e["checkpoint_episode"]))
            return sorted(entries, key=key)[0]
        if criterion == "C3":
            k = f"lcsr_{tau}"
            key = lambda e: (-float(e[k]), -float(e["sr"]), -float(e["avg_reward"]), float(e["success_avg_single_step_latency_ms"]), int(e["checkpoint_episode"]))
            return sorted(entries, key=key)[0]
        if criterion == "C4":
            feas = [e for e in entries if float(e["sr"]) >= sr_thr - 1e-15]
            if not feas: return None
            key = lambda e: (float(e["success_avg_single_step_latency_ms"]), -float(e["sr"]), -float(e["avg_reward"]), int(e["checkpoint_episode"]))
            return sorted(feas, key=key)[0]
        return None
    criteria = {}
    for crit in ["C1", "C2", "C3", "C4"]:
        g = pick(dev, crit)
        criteria[crit] = {"global": ({k: g[k] for k in ["variant", "algorithm", "checkpoint_episode", "avg_reward", "sr", "success_avg_single_step_latency_ms", "lcsr_120", "success_avg_cumulative_latency_ms"]} if g else None), "per_variant_algo": {}}
        for variant in ["K11-A", "K11-B"]:
            for algo in ALGOS_AB:
                sub = [e for e in dev if e["variant"] == variant and e["algorithm"] == algo]
                b = pick(sub, crit)
                criteria[crit]["per_variant_algo"][f"{variant}:{algo}"] = ({k: b[k] for k in ["variant", "algorithm", "checkpoint_episode", "avg_reward", "sr", "success_avg_single_step_latency_ms", "lcsr_120"]} if b else None)
        # mark global selected
        if g:
            for rr in out_rows:
                if rr["variant"] == g["variant"] and rr["algorithm"] == g["algorithm"] and int(rr["checkpoint_episode"]) == int(g["checkpoint_episode"]):
                    rr[f"selected_global_{crit}"] = True
    for rr in out_rows:
        for crit in ["C1", "C2", "C3", "C4"]:
            rr.setdefault(f"selected_global_{crit}", False)
    write_csv(ROOT / "K11_AB_DEV300_CHECKPOINT_SELECTION.csv", out_rows)
    out = {"generated_at": now_bjt(), "n_candidates": len(dev), "criteria": criteria,
           "all_candidates_csv": str(ROOT / "K11_AB_DEV300_CHECKPOINT_SELECTION.csv")}
    (DATA / "k11_ab_dev300_criteria_results.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main():
    tasks_cache = load_tasks_cache()
    rows, curves, raw_cache = collect_all(tasks_cache)
    write_all_metrics(rows)
    write_curves(curves)
    ws = build_weight_sensitivity(rows)
    paired = build_paired(rows, raw_cache, tasks_cache)
    tstats = training_stats()
    pareto = pareto_analysis(rows)
    ab_tables = build_k11ab_dev300_tables(rows)
    print(f"ANALYSIS rows={len(rows)} curves={len(curves)} weight_rows={len(ws)} paired={len(paired)} training_runs={len(tstats['runs'])} pareto_pts={len(pareto['points'])} nondom={pareto['nondominated_point_ids']}")


if __name__ == "__main__":
    main()
