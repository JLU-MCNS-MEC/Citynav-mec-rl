#!/usr/bin/env python3
"""K8-A formal Val-Seen/Val-Unseen reporting:
- 11 methods (K8-A DQN/SAC/TD3 + K7-D corresponding DRL + 5 fixed strategies reused
  from K7-D-SR compact logs), fixed-eta fractional reference reward, SR, D_avg,
  SR-weighted E2E; fast-failure diagnostics; paired same-task comparison with exact
  category decomposition; 2x2 four-metric bar charts; fixed-strategy comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
K7BASE = P9K / "k7_reward_mechanism_ablation"
REP = K8A / "reports"; REP.mkdir(parents=True, exist_ok=True)
DATA = K8A / "data"; DATA.mkdir(parents=True, exist_ok=True)
FIG = K8A / "figures"; FIG.mkdir(parents=True, exist_ok=True)
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
FIXED_ETA = 25000.0
D_UPPER = 80000.0
SPLITS = {"val_seen": 2498, "val_unseen": 2826}
ALGOS = ["dqn", "sac", "td3"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3"}
FIXED = ["Min-Latency", "Max-Quality-F1", "Max-Quality-SR", "Weighted05-F1", "Weighted05-SR"]
METHODS_ORDER = ["K8-A DQN", "K8-A SAC", "K8-A TD3",
                 "K7-D DQN", "K7-D SAC", "K7-D TD3"] + FIXED
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad"}
FAIL_TYPES = ["premature_stop", "out_of_bounds", "step_cap", "collision",
              "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action"]

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, rows, fields=None):
    if not rows:
        Path(path).write_text("")
        return
    if fields is None:
        fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fnum(v, nd=6):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(float(v)):
            return ""
        return round(float(v), nd)
    return v


def norm_row(r, method_label, source):
    raw = r["success"]
    s = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "1")
    d = float(r["d_sum_ms"])
    sc = int(r.get("service_count", r.get("steps", 0)))
    steps = int(r["steps"])
    return {
        "task_id": r["task_id"], "method": method_label, "source": source,
        "success": s, "failure": (r.get("failure") or ("success" if s else "unknown")),
        "steps": steps, "d_sum_ms": d, "service_count": max(sc, 0),
        "ref_k8a_fixed": (FIXED_ETA * (1.0 if s else 0.0) - d) / D_UPPER,
        "ref_k7d": 0.3 * (1.0 if s else 0.0) + 0.7 * (1.0 - d / D_UPPER),
    }


def load_k8a_split(split, sel_man):
    out = {}
    info = {}
    for a in ALGOS:
        sel = (sel_man.get("selected") or {}).get(a)
        if not sel:
            raise SystemExit(f"no selected checkpoint for {a}")
        method = sel["method"]
        d = EVALROOT / split / method
        jp = d / "journal.jsonl"; cp = d / "complete.json"
        if not jp.exists() or not cp.exists():
            raise SystemExit(f"incomplete eval: {split}/{method}")
        comp = json.loads(cp.read_text())
        n_expect = SPLITS[split]
        ok = (bool(comp.get("complete")) and int(comp.get("n_rows", 0)) == n_expect
              and int(comp.get("expected", 0)) == n_expect
              and bool(comp.get("params_unchanged"))
              and comp.get("protocol") == "k8a_dynamic_sr_v1"
              and abs(float(comp.get("fixed_eta_ms", 0)) - FIXED_ETA) < 1e-9)
        if not ok:
            raise SystemExit(f"completion validation failed for {split}/{method}: {comp}")
        ck_sha_expect = sel.get("checkpoint_sha256")
        if ck_sha_expect and comp.get("checkpoint_sha256") != ck_sha_expect:
            raise SystemExit(f"checkpoint sha mismatch {split}/{method}")
        if Path(sel["checkpoint"]).exists() and sha(sel["checkpoint"]) != ck_sha_expect:
            raise SystemExit(f"disk checkpoint sha mismatch {sel['checkpoint']}")
        rows = []
        max_id = 0.0
        with open(jp) as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    max_id = max(max_id, abs(float(r.get("reward_online", 0)) - float(r.get("reward_offline", 0))))
                    rows.append(r)
        if len(rows) != n_expect:
            raise SystemExit(f"journal rows {len(rows)} != {n_expect} for {split}/{method}")
        if [r.get("order_idx") for r in rows] != list(range(n_expect)):
            raise SystemExit(f"order_idx invalid {split}/{method}")
        if len({r["task_id"] for r in rows}) != n_expect:
            raise SystemExit(f"duplicate task ids {split}/{method}")
        if max_id > 1e-5:
            raise SystemExit(f"reward identity diff {max_id} > 1e-5 {split}/{method}")
        label = f"K8-A {ALG_UP[a]}"
        nr = [norm_row(r, label, str(jp)) for r in rows]
        out[label] = nr
        info[label] = {
            "algorithm": a, "method": method, "episode": sel["episode"],
            "checkpoint": sel["checkpoint"], "checkpoint_sha256": ck_sha_expect,
            "journal": str(jp), "n": len(rows), "max_abs_reward_identity_diff": max_id,
            "params_unchanged": bool(comp.get("params_unchanged")),
            "manifest_sha256": comp.get("manifest_sha256"),
        }
    return out, info


def load_k7d_split(split):
    p = K7BASE / "k7d_sr/reports" / f"K7D_SR_{split}_per_task_compact.csv"
    rows = []
    with open(p) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise SystemExit(f"empty K7D compact {p}")
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    out = {}
    info = {
        "path": str(p), "sha256": sha(p), "n_total_rows": len(rows),
        "methods_in_file": sorted(by.keys()),
        "used_methods": {},
    }
    for mk, label in (("DQN", "K7-D DQN"), ("SAC", "K7-D SAC"), ("TD3", "K7-D TD3")):
        rs = by.get(mk, [])
        if len(rs) != SPLITS[split]:
            raise SystemExit(f"K7D {split} {mk} count {len(rs)}")
        nr = []
        ep = rs[0].get("checkpoint_episode", "")
        cks = {r.get("checkpoint_sha256", "") for r in rs}
        if len(cks) != 1:
            raise SystemExit(f"K7D multiple checkpoint sha in {split} {mk}")
        # verify K7-D ref reward formula consistency where fields exist
        max_diff = 0.0
        for r in rs:
            s = str(r["success"]).strip().lower() in ("true", "1")
            d = float(r["d_sum_ms"])
            k7ref = 0.3 * (1.0 if s else 0.0) + 0.7 * (1.0 - d / D_UPPER)
            for fld in ("reward_online", "reward_offline"):
                if str(r.get(fld, "")).strip() != "":
                    max_diff = max(max_diff, abs(float(r[fld]) - k7ref))
            nr.append(norm_row(r, label, str(p)))
        out[label] = nr
        info["used_methods"][label] = {
            "n": len(nr), "checkpoint_episode": ep, "checkpoint_sha256": next(iter(cks)),
            "max_abs_reward_vs_k7d_ref": max_diff,
            "source": "reused K7-D-SR compact per-task logs (no rerun)",
        }
    # fixed strategies
    for mk in FIXED:
        rs = by.get(mk, [])
        if len(rs) != SPLITS[split]:
            raise SystemExit(f"K7D {split} fixed {mk} count {len(rs)}")
        nr = [norm_row(r, mk, str(p)) for r in rs]
        out[mk] = nr
        ck = sorted({r.get("checkpoint_episode", "") for r in rs})
        info["used_methods"][mk] = {
            "n": len(nr), "checkpoint_episode": ck, "type": "fixed strategy",
            "source": "reused K7-D-SR compact per-task logs (no rerun)",
            "recomputed_k8a_fixed_ref_from_S_D": True,
        }
    # verify task sets identical
    sets = {label: {r["task_id"] for r in rr} for label, rr in out.items()}
    uniq = {frozenset(s) for s in sets.values()}
    if len(uniq) != 1:
        raise SystemExit(f"task_id set mismatch among K7D methods {split}")
    info["task_id_set_size"] = len(next(iter(sets.values())))
    return out, info


def pooled_single_step(rows):
    if not rows:
        return None, None
    D = np.asarray([r["d_sum_ms"] for r in rows], float)
    sc = np.asarray([max(r["service_count"], 1) for r in rows], float)
    return float(D.sum() / sc.sum()), float(np.mean(D / sc))


def summarize(rows):
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    ns, nf = len(succ), len(fail)
    sr = ns / n if n else 0.0
    D = np.asarray([r["d_sum_ms"] for r in rows], float)
    d_avg = float(D.mean()) if n else None
    steps = np.asarray([r["steps"] for r in rows], float)
    sc = np.asarray([r["service_count"] for r in rows], float)
    r8 = np.asarray([r["ref_k8a_fixed"] for r in rows], float)
    r7 = np.asarray([r["ref_k7d"] for r in rows], float)
    out = {
        "n_tasks": n, "n_success": ns, "n_failure": nf, "sr": sr,
        "d_avg_ms": d_avg,
        "sr_weighted_e2e_ms": (d_avg / sr) if (sr > 0 and d_avg is not None) else None,
        "k8a_fixed_eta_ref_reward_mean": float(r8.mean()) if n else None,
        "k7d_ref_reward_mean": float(r7.mean()) if n else None,
        "steps_all_mean": float(steps.mean()) if n else None,
        "service_count_all_mean": float(sc.mean()) if n else None,
        "single_step_latency_all_ratio_ms": (float(D.sum() / sc.sum()) if n and sc.sum() > 0 else None),
        "single_step_latency_all_taskmean_ms": (float(np.mean(D / np.maximum(sc, 1.0))) if n else None),
    }
    for name, rs in (("success", succ), ("failure", fail)):
        if rs:
            d = np.asarray([r["d_sum_ms"] for r in rs], float)
            s = np.asarray([r["service_count"] for r in rs], float)
            st = np.asarray([r["steps"] for r in rs], float)
            rr8 = np.asarray([r["ref_k8a_fixed"] for r in rs], float)
            rr7 = np.asarray([r["ref_k7d"] for r in rs], float)
            out[f"{name}_mean_D_ms"] = float(d.mean())
            out[f"{name}_steps_mean"] = float(st.mean())
            out[f"{name}_steps_median"] = float(np.median(st))
            out[f"{name}_steps_q10"] = float(np.percentile(st, 10))
            out[f"{name}_steps_q25"] = float(np.percentile(st, 25))
            out[f"{name}_steps_q75"] = float(np.percentile(st, 75))
            out[f"{name}_steps_q90"] = float(np.percentile(st, 90))
            out[f"{name}_service_count_mean"] = float(s.mean())
            out[f"{name}_single_step_ratio_ms"] = (float(d.sum() / s.sum()) if s.sum() > 0 else None)
            out[f"{name}_single_step_taskmean_ms"] = float(np.mean(d / np.maximum(s, 1.0)))
            out[f"{name}_k8a_fixed_ref_reward_mean"] = float(rr8.mean())
            out[f"{name}_k7d_ref_reward_mean"] = float(rr7.mean())
        else:
            for suf in ("mean_D_ms", "steps_mean", "steps_median", "steps_q10", "steps_q25",
                        "steps_q75", "steps_q90", "service_count_mean",
                        "single_step_ratio_ms", "single_step_taskmean_ms",
                        "k8a_fixed_ref_reward_mean", "k7d_ref_reward_mean"):
                out[f"{name}_{suf}"] = None
    fc = Counter(r["failure"] for r in fail)
    out["_failure_counts"] = dict(fc)
    out["failure_type_counts_json"] = json.dumps(dict(sorted(fc.items())), ensure_ascii=False)
    for ft in FAIL_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_rate_of_tasks"] = (fc.get(ft, 0) / n if n else None)
        out[f"failure_{ft}_share_of_failures"] = (fc.get(ft, 0) / nf if nf else None)
    return out


def failure_type_table(rows):
    n = len(rows); fails = [r for r in rows if not r["success"]]; nf = len(fails)
    fc = Counter(r["failure"] for r in fails)
    out = []
    for ft in sorted(fc.keys(), key=lambda x: (-fc[x], x)):
        rs = [r for r in fails if r["failure"] == ft]
        D = np.asarray([r["d_sum_ms"] for r in rs], float)
        st = np.asarray([r["steps"] for r in rs], float)
        sc = np.asarray([max(r["service_count"], 1) for r in rs], float)
        out.append({
            "failure_type": ft, "n": len(rs), "n_all": n, "n_fail_total": nf,
            "share_of_all_tasks": len(rs) / n if n else None,
            "share_of_failures": len(rs) / nf if nf else None,
            "mean_steps": float(st.mean()) if len(st) else None,
            "median_steps": float(np.median(st)) if len(st) else None,
            "q10_steps": float(np.percentile(st, 10)) if len(st) else None,
            "q25_steps": float(np.percentile(st, 25)) if len(st) else None,
            "q75_steps": float(np.percentile(st, 75)) if len(st) else None,
            "q90_steps": float(np.percentile(st, 90)) if len(st) else None,
            "min_steps": float(st.min()) if len(st) else None,
            "max_steps": float(st.max()) if len(st) else None,
            "mean_D_ms": float(D.mean()) if len(D) else None,
            "mean_service_count": float(sc.mean()) if len(sc) else None,
            "single_step_ratio_ms": float(D.sum() / sc.sum()) if len(sc) and sc.sum() > 0 else None,
            "single_step_taskmean_ms": float(np.mean(D / sc)) if len(sc) else None,
            "mean_k8a_fixed_ref_reward": float(np.mean([r["ref_k8a_fixed"] for r in rs])) if rs else None,
            "mean_k7d_ref_reward": float(np.mean([r["ref_k7d"] for r in rs])) if rs else None,
        })
    return out


def build_pairs(split, methods, k8a_info, k7d_sel):
    pair_defs = []
    for a in ALGOS:
        au = ALG_UP[a]
        la = f"K8-A {au}"; lb = f"K7-D {au}"
        pair_defs.append((la, lb, "K8A_vs_K7D_corresponding",
                          k8a_info[la]["checkpoint_episode"], k7d_sel.get(a, {}).get("episode", "")))
        for fm in ("Min-Latency", "Weighted05-F1"):
            pair_defs.append((la, fm, f"K8A_vs_{fm.replace('-', '')}",
                              k8a_info[la]["checkpoint_episode"], ""))
    rows_out = []
    per_task_out = []
    checks = []
    N = SPLITS[split]
    for label_a, label_b, group, ep_a, ep_b in pair_defs:
        ra = {r["task_id"]: r for r in methods[label_a]}
        rb = {r["task_id"]: r for r in methods[label_b]}
        if set(ra.keys()) != set(rb.keys()):
            raise SystemExit(f"paired task set mismatch {label_a} vs {label_b} {split}")
        if len(ra) != N:
            raise SystemExit(f"paired count {len(ra)} != {N}")
        all_ids = sorted(ra.keys())
        # overall
        def pair_metrics(ids):
            if not ids:
                return None
            A = [ra[i] for i in ids]; B = [rb[i] for i in ids]
            deltaD = np.asarray([a["d_sum_ms"] - b["d_sum_ms"] for a, b in zip(A, B)], float)
            dst = np.asarray([a["steps"] - b["steps"] for a, b in zip(A, B)], float)
            ssa = np.asarray([a["d_sum_ms"] / max(a["service_count"], 1) for a in A], float)
            ssb = np.asarray([b["d_sum_ms"] / max(b["service_count"], 1) for b in B], float)
            dss = ssa - ssb
            rwa = np.asarray([a["ref_k8a_fixed"] for a in A], float)
            rwb = np.asarray([b["ref_k8a_fixed"] for b in B], float)
            r7a = np.asarray([a["ref_k7d"] for a in A], float)
            r7b = np.asarray([b["ref_k7d"] for b in B], float)
            DA = np.asarray([a["d_sum_ms"] for a in A], float)
            DB = np.asarray([b["d_sum_ms"] for b in B], float)
            sca = np.asarray([max(a["service_count"], 1) for a in A], float)
            scb = np.asarray([max(b["service_count"], 1) for b in B], float)
            sta = np.asarray([a["steps"] for a in A], float)
            stb = np.asarray([b["steps"] for b in B], float)
            rsa, ssra = pooled_single_step(A)
            rsb, ssrb = pooled_single_step(B)
            return {
                "n_tasks": len(ids),
                "drl_n_success": sum(1 for a in A if a["success"]),
                "control_n_success": sum(1 for b in B if b["success"]),
                "drl_success_rate_cat": float(np.mean([1.0 if a["success"] else 0.0 for a in A])),
                "control_success_rate_cat": float(np.mean([1.0 if b["success"] else 0.0 for b in B])),
                "delta_success_rate_cat": float(np.mean([(1.0 if a["success"] else 0.0) - (1.0 if b["success"] else 0.0) for a, b in zip(A, B)])),
                "drl_mean_D_ms": float(DA.mean()), "control_mean_D_ms": float(DB.mean()),
                "delta_mean_D_ms": float(deltaD.mean()),
                "median_paired_diff_D_ms": float(np.median(deltaD)),
                "drl_mean_steps": float(sta.mean()), "control_mean_steps": float(stb.mean()),
                "delta_mean_steps": float(dst.mean()), "median_paired_diff_steps": float(np.median(dst)),
                "drl_mean_service_count": float(sca.mean()), "control_mean_service_count": float(scb.mean()),
                "delta_mean_service_count": float(np.mean(sca - scb)),
                "drl_single_step_latency_ratio_ms": rsa, "control_single_step_latency_ratio_ms": rsb,
                "delta_single_step_latency_ratio_ms": (rsa - rsb if rsa is not None and rsb is not None else None),
                "median_paired_diff_step_latency_ratio_ms": float(np.median(dss)),
                "drl_single_step_latency_task_mean_ms": float(ssa.mean()),
                "control_single_step_latency_task_mean_ms": float(ssb.mean()),
                "delta_single_step_latency_task_mean_ms": float(dss.mean()),
                "median_paired_diff_step_latency_task_mean_ms": float(np.median(dss)),
                "drl_mean_k8a_fixed_ref_reward": float(rwa.mean()),
                "control_mean_k8a_fixed_ref_reward": float(rwb.mean()),
                "delta_mean_k8a_fixed_ref_reward": float((rwa - rwb).mean()),
                "median_paired_diff_k8a_fixed_ref_reward": float(np.median(rwa - rwb)),
                "drl_mean_k7d_ref_reward": float(r7a.mean()),
                "control_mean_k7d_ref_reward": float(r7b.mean()),
                "delta_mean_k7d_ref_reward": float((r7a - r7b).mean()),
                "median_paired_diff_k7d_ref_reward": float(np.median(r7a - r7b)),
                "drl_mean_D_success_only": float(np.mean([a["d_sum_ms"] for a in A if a["success"]])) if any(a["success"] for a in A) else None,
                "control_mean_D_success_only": float(np.mean([b["d_sum_ms"] for b in B if b["success"]])) if any(b["success"] for b in B) else None,
                "drl_mean_D_failure_only": float(np.mean([a["d_sum_ms"] for a in A if not a["success"]])) if any(not a["success"] for a in A) else None,
                "control_mean_D_failure_only": float(np.mean([b["d_sum_ms"] for b in B if not b["success"]])) if any(not b["success"] for b in B) else None,
                "drl_failure_types_in_category": json.dumps(dict(sorted(Counter(a["failure"] for a in A if not a["success"]).items())), ensure_ascii=False),
                "control_failure_types_in_category": json.dumps(dict(sorted(Counter(b["failure"] for b in B if not b["success"]).items())), ensure_ascii=False),
            }
        cats = {
            "both_success": [i for i in all_ids if ra[i]["success"] and rb[i]["success"]],
            "both_fail": [i for i in all_ids if not ra[i]["success"] and not rb[i]["success"]],
            "drl_success_fixed_fail": [i for i in all_ids if ra[i]["success"] and not rb[i]["success"]],
            "drl_fail_fixed_success": [i for i in all_ids if not ra[i]["success"] and rb[i]["success"]],
        }
        overall = pair_metrics(all_ids)
        sum_contrib = 0.0
        cat_rows = []
        for cat, ids in cats.items():
            pm = pair_metrics(ids)
            if pm is None:
                pm = {k: None for k in overall.keys()}
                pm.update({"n_tasks": 0, "drl_n_success": 0, "control_n_success": 0})
            share = len(ids) / N
            contrib = share * pm["delta_mean_D_ms"] if pm["delta_mean_D_ms"] is not None else 0.0
            sum_contrib += contrib
            rec = {
                "split": split, "drl_method": label_a, "drl_checkpoint_episode": ep_a,
                "fixed_or_control_method": label_b, "control_checkpoint_episode": ep_b,
                "pair_group": group, "category": cat,
                "task_id_matching_method": "unique task_id join; K8-A eval journal vs K7-D-SR compact per-task CSV",
                "task_share_of_split": share,
                "contrib_to_overall_D_diff_ms": contrib,
                "share_of_overall_D_diff_pct": (contrib / overall["delta_mean_D_ms"] * 100.0) if overall["delta_mean_D_ms"] not in (None, 0) else None,
                **pm,
            }
            rows_out.append(rec)
            cat_rows.append(rec)
        # overall row
        rec_all = {
            "split": split, "drl_method": label_a, "drl_checkpoint_episode": ep_a,
            "fixed_or_control_method": label_b, "control_checkpoint_episode": ep_b,
            "pair_group": group, "category": "all_tasks",
            "task_id_matching_method": "unique task_id join; K8-A eval journal vs K7-D-SR compact per-task CSV",
            "task_share_of_split": 1.0,
            "contrib_to_overall_D_diff_ms": overall["delta_mean_D_ms"],
            "share_of_overall_D_diff_pct": 100.0,
            "sum_category_contributions_ms": sum_contrib,
            "identity_diff_sum_cat_minus_overall_ms": sum_contrib - overall["delta_mean_D_ms"],
            **overall,
        }
        rows_out.append(rec_all)
        checks.append({"split": split, "pair": f"{label_a}__vs__{label_b}", "group": group,
                       "n_tasks": N, "delta_D_all_ms": overall["delta_mean_D_ms"],
                       "sum_category_contributions_ms": sum_contrib,
                       "identity_diff_ms": sum_contrib - overall["delta_mean_D_ms"],
                       "n_both_success": len(cats["both_success"]),
                       "both_success_share": len(cats["both_success"]) / N,
                       "contrib_both_fail_ms": next(r["contrib_to_overall_D_diff_ms"] for r in cat_rows if r["category"] == "both_fail"),
                       "contrib_both_success_ms": next(r["contrib_to_overall_D_diff_ms"] for r in cat_rows if r["category"] == "both_success"),
                       "contrib_drl_success_fixed_fail_ms": next(r["contrib_to_overall_D_diff_ms"] for r in cat_rows if r["category"] == "drl_success_fixed_fail"),
                       "contrib_drl_fail_fixed_success_ms": next(r["contrib_to_overall_D_diff_ms"] for r in cat_rows if r["category"] == "drl_fail_fixed_success")})
        # per-task rows
        for i in all_ids:
            a, b = ra[i], rb[i]
            if a["success"] and b["success"]:
                cat = "both_success"
            elif not a["success"] and not b["success"]:
                cat = "both_fail"
            elif a["success"]:
                cat = "drl_success_fixed_fail"
            else:
                cat = "drl_fail_fixed_success"
            per_task_out.append({
                "split": split, "pair_group": group, "drl_method": label_a,
                "control_method": label_b, "task_id": i, "category": cat,
                "drl_success": a["success"], "control_success": b["success"],
                "drl_failure": a["failure"], "control_failure": b["failure"],
                "D_a_ms": a["d_sum_ms"], "D_b_ms": b["d_sum_ms"],
                "delta_D_ms": a["d_sum_ms"] - b["d_sum_ms"],
                "steps_a": a["steps"], "steps_b": b["steps"], "delta_steps": a["steps"] - b["steps"],
                "service_count_a": a["service_count"], "service_count_b": b["service_count"],
                "single_step_a_ms": a["d_sum_ms"] / max(a["service_count"], 1),
                "single_step_b_ms": b["d_sum_ms"] / max(b["service_count"], 1),
                "delta_single_step_ms": a["d_sum_ms"] / max(a["service_count"], 1) - b["d_sum_ms"] / max(b["service_count"], 1),
                "k8a_fixed_ref_a": a["ref_k8a_fixed"], "k8a_fixed_ref_b": b["ref_k8a_fixed"],
                "k7d_ref_a": a["ref_k7d"], "k7d_ref_b": b["ref_k7d"],
            })
    return rows_out, per_task_out, checks


def plot_4metrics(split, summaries, outprefix):
    ms = METHODS_ORDER
    vals = {m: summaries[m] for m in ms}
    panels = [
        ("Fixed-eta fractional reference reward (mean, higher is better)", "k8a_fixed_eta_ref_reward_mean", 4, 1.0),
        ("Success rate SR (%, higher is better)", "sr", 1, 100.0),
        ("Average cumulative E2E latency (ms, lower is better)", "d_avg_ms", 0, 1.0),
        ("SR-weighted average cumulative E2E (ms, lower is better)", "sr_weighted_e2e_ms", 0, 1.0),
    ]
    colors = {
        "K8-A DQN": COL["DQN"], "K8-A SAC": COL["SAC"], "K8-A TD3": COL["TD3"],
        "K7-D DQN": COL["DQN"], "K7-D SAC": COL["SAC"], "K7-D TD3": COL["TD3"],
        "Min-Latency": "#555555", "Max-Quality-F1": "#1b9e77",
        "Max-Quality-SR": "#7570b3", "Weighted05-F1": "#a6761d",
        "Weighted05-SR": "#cc79a7",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    x = np.arange(len(ms))
    for ax, (title, key, nd, sc) in zip(axes.ravel(), panels):
        y = [vals[m][key] * sc if vals[m][key] is not None else np.nan for m in ms]
        cols = [colors[m] for m in ms]
        alpha = [0.95 if m.startswith("K8-A") else (0.45 if m.startswith("K7-D") else 0.85) for m in ms]
        bars = ax.bar(x, y, color=cols, edgecolor="white", linewidth=0.8)
        for b, al in zip(bars, alpha):
            b.set_alpha(al)
        for m, b in zip(ms, bars):
            if m.startswith("K7-D"):
                b.set_hatch("//")
        for b, v in zip(bars, y):
            if math.isfinite(v):
                ax.annotate(f"{v:.{nd}f}", (b.get_x() + b.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 3), ha="center",
                            fontsize=6.2, rotation=90, color="#222222")
        ax.set_xticks(x)
        ax.set_xticklabels(ms, rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("%" if key == "sr" else ("Reward" if "reward" in key else "ms"))
        finite = [v for v in y if math.isfinite(v)]
        if key == "sr":
            ax.axhline(50.0, color="#555555", ls=":", lw=1.0)
            ax.set_ylim(0, 100)
        elif key == "k8a_fixed_eta_ref_reward_mean":
            lo, hi = min(finite), max(finite)
            pad = (hi - lo) * 0.18 + 0.02
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.set_ylim(0, max(finite) * 1.18 if finite else 1)
    fig.suptitle(f"K8-A formal {split}: 11 methods, four main metrics (n={SPLITS[split]}, full non-sharded single process)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / f"{outprefix}.png", dpi=300)
    fig.savefig(FIG / f"{outprefix}.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()
    sel_man = json.loads((REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json").read_text())
    k7d_sel_man = json.loads((K7BASE / "k7d/reports/K7D_SELECTED_CHECKPOINT_MANIFEST.json").read_text())
    k7d_alg_sel = {}
    for a in ALGOS:
        s = (k7d_sel_man.get("selected") or {}).get(a, {})
        k7d_alg_sel[a] = s
    all_pairs = []
    all_per_task = []
    all_checks = []
    split_infos = {}
    for split, n_expect in SPLITS.items():
        k8_methods, k8_info = load_k8a_split(split, sel_man)
        k7_methods, k7_info = load_k7d_split(split)
        methods = {**k7_methods, **k8_methods}
        if set(methods.keys()) != set(METHODS_ORDER):
            raise SystemExit(f"method set mismatch: {set(methods.keys()) ^ set(METHODS_ORDER)}")
        # ensure aligned task_id sets across all 11 methods
        sets = {frozenset(r["task_id"] for r in methods[m]) for m in METHODS_ORDER}
        if len(sets) != 1 or len(next(iter(sets))) != n_expect:
            raise SystemExit(f"task set mismatch among 11 methods for {split}")
        summaries = {}
        metrics_rows = []
        ft_rows = []
        fail_stats_rows = []
        for m in METHODS_ORDER:
            s = summarize(methods[m])
            summaries[m] = s
            ft = failure_type_table(methods[m])
            for r in ft:
                ft_rows.append({"split": split, "method": m, **{k: fnum(v) for k, v in r.items()}})
            fails = [r for r in methods[m] if not r["success"]]
            fst = {
                "split": split, "method": m, "n_failures": len(fails),
                "failure_mean_D_ms": s.get("failure_mean_D_ms"),
                "failure_steps_mean": s.get("failure_steps_mean"),
                "failure_steps_median": s.get("failure_steps_median"),
                "failure_steps_q10": s.get("failure_steps_q10"),
                "failure_steps_q25": s.get("failure_steps_q25"),
                "failure_steps_q75": s.get("failure_steps_q75"),
                "failure_steps_q90": s.get("failure_steps_q90"),
                "failure_single_step_ratio_ms": s.get("failure_single_step_ratio_ms"),
                "failure_single_step_taskmean_ms": s.get("failure_single_step_taskmean_ms"),
                "success_mean_D_ms": s.get("success_mean_D_ms"),
                "success_steps_mean": s.get("success_steps_mean"),
                "success_single_step_ratio_ms": s.get("success_single_step_ratio_ms"),
                "success_single_step_taskmean_ms": s.get("success_single_step_taskmean_ms"),
                "failure_out_of_bounds_rate_of_tasks": s.get("failure_out_of_bounds_rate_of_tasks"),
                "failure_premature_stop_rate_of_tasks": s.get("failure_premature_stop_rate_of_tasks"),
                "failure_step_cap_rate_of_tasks": s.get("failure_step_cap_rate_of_tasks"),
            }
            fail_stats_rows.append(fst)
            row = {"split": split, "method": m, "type": ("K8-A DRL" if m.startswith("K8-A") else
                                                         ("K7-D DRL" if m.startswith("K7-D") else "fixed")),
                   "n_tasks": n_expect, **{k: fnum(v) for k, v in s.items()
                                            if not k.startswith("_")}}
            row["k8a_fixed_eta_ref_reward_mean"] = fnum(s["k8a_fixed_eta_ref_reward_mean"])
            row["k7d_ref_reward_mean"] = fnum(s["k7d_ref_reward_mean"])
            metrics_rows.append(row)
            # source for plots
            srow = {"split": split, "method": m}
            for k in ("k8a_fixed_eta_ref_reward_mean", "k7d_ref_reward_mean", "sr",
                      "d_avg_ms", "sr_weighted_e2e_ms", "n_tasks", "n_success",
                      "n_failure", "success_mean_D_ms", "success_single_step_ratio_ms",
                      "success_single_step_taskmean_ms", "failure_mean_D_ms",
                      "failure_single_step_ratio_ms", "failure_single_step_taskmean_ms",
                      "success_steps_mean", "failure_steps_mean", "failure_steps_median",
                      "failure_steps_q90"):
                srow[k] = fnum(s.get(k))
            for ft in FAIL_TYPES:
                srow[f"failure_{ft}_count"] = s.get(f"failure_{ft}_count")
                srow[f"failure_{ft}_share_of_failures"] = fnum(s.get(f"failure_{ft}_share_of_failures"))
            if not hasattr(main, "_plot_rows"):
                main._plot_rows = []
            main._plot_rows.append(srow)
        write_csv(DATA / f"K8A_{split.upper()}_11METHODS_METRICS.csv", metrics_rows,
                  list(metrics_rows[0].keys()))
        write_csv(REP / f"K8A_{split.upper()}_FAILURE_TYPE_ANALYSIS.csv", ft_rows,
                  list(ft_rows[0].keys()) if ft_rows else None)
        write_csv(REP / f"K8A_{split.upper()}_FAILURE_TERMINATION_STATS.csv",
                  [{k: fnum(v) for k, v in r.items()} for r in fail_stats_rows],
                  list(fail_stats_rows[0].keys()))
        pairs, per_task, checks = build_pairs(split, methods, k8_info, k7d_alg_sel)
        all_pairs.extend(pairs); all_per_task.extend(per_task); all_checks.extend(checks)
        if not args.skip_plot:
            plot_4metrics(split, summaries, f"K8A_{split.upper()}_4METRICS_11METHODS")
        split_infos[split] = {
            "k8a_info": k8_info, "k7d_info": k7_info, "summaries": summaries,
            "method_rows": metrics_rows, "ft_rows": ft_rows, "fail_stats": fail_stats_rows,
            "checks": checks, "pairs": pairs,
        }
        # write per-split markdown reports
        md = [f"# K8-A 正式评测结果：{split}（n={n_expect}）", "",
              f"生成时间：{nowstr()}（北京时间 UTC+8）。协议 `k8a_dynamic_sr_v1`；全量清单顺序、单进程、非分片、冻结确定性策略、无梯度更新；动态历史 SR 状态（Beta prior=20、window=100）与 K7-D 相同；η 不进入状态也不参与选点。",
              "统一跨策略对照奖励为固定 η=25000ms 分式参考奖励 `R_ref=(25000*S - D)/80000`；另列 K7-D 参考奖励 `0.3S+0.7(1-D/80000)`。**SR加权平均累积E2E = 平均累积E2E / SR**（不是逐任务比值的平均）。五个固定策略与 K7-D 三算法逐任务日志复用 K7-D-SR compact CSV，无需重跑（仅从 S/D 重算统一分式参考奖励）。", "",
              "## 1. 11 方法四主指标与快速失败诊断", "",
              "| 方法 | 类型 | 固定η参考奖励 | K7-D参考奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 成功E2E ms | 失败E2E ms | 成功单步ms | 失败单步ms | 成功步数 | 失败步数 | 失败步数中位 | 失败步数q90 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS_ORDER:
            s = summaries[m]
            def g(k, nd=4):
                v = s.get(k)
                return "N/A" if v is None else f"{v:.{nd}f}"
            md.append(f"| {m} | {('K8-A DRL' if m.startswith('K8-A') else ('K7-D DRL' if m.startswith('K7-D') else 'fixed'))} | "
                      f"{g('k8a_fixed_eta_ref_reward_mean')} | {g('k7d_ref_reward_mean')} | {s['sr']*100:.2f}% | "
                      f"{g('d_avg_ms',0)} | {g('sr_weighted_e2e_ms',0)} | {g('success_mean_D_ms',0)} | {g('failure_mean_D_ms',0)} | "
                      f"{g('success_single_step_ratio_ms',1)} | {g('failure_single_step_ratio_ms',1)} | "
                      f"{g('success_steps_mean',1)} | {g('failure_steps_mean',1)} | {g('failure_steps_median',1)} | {g('failure_steps_q90',1)} |")
        md += ["", "注：成功/失败条件均值仅在对应任务子集内；失败步数中位数/q90 为失败任务终止步数分布统计；完整终止步数 q10/q25/q75 见 `K8A_" + split.upper() + "_FAILURE_TERMINATION_STATS.csv`。", "",
               "## 2. 失败原因分布（占全部任务比例；括号为占失败比例）", "",
               "| 方法 | 失败总数 | " + " | ".join(FAIL_TYPES) + " |",
               "|---|---:|" + "---:|" * len(FAIL_TYPES)]
        for m in METHODS_ORDER:
            s = summaries[m]; nf = s["n_failure"]
            cells = []
            for ft in FAIL_TYPES:
                c = s.get(f"failure_{ft}_count", 0)
                rate = c / n_expect * 100 if n_expect else 0
                sh = c / nf * 100 if nf else 0
                cells.append(f"{c} ({rate:.2f}%/{sh:.1f}%)")
            md.append(f"| {m} | {nf} | " + " | ".join(cells) + " |")
        md += ["", "完整失败类型×终止步数分布见 `K8A_" + split.upper() + "_FAILURE_TYPE_ANALYSIS.csv`；方法级失败终止步数统计见 `K8A_" + split.upper() + "_FAILURE_TERMINATION_STATS.csv`。", "",
               "## 3. 同任务配对对比摘要（逐类别贡献精确分解）", "",
               "总体平均时延差 `ΔD_all = mean(D_drl - D_control)` 按四类任务份额加权精确分解：`Σ_c (n_c/N)·[mean(D_drl-D_control | c)] = ΔD_all`。完整逐类别与全部任务行见 `K8A_PAIRED_TASK_COMPARISON.csv`，逐任务记录见 `data/K8A_PAIRED_PER_TASK.csv`。", "",
               "| 配对 | 类别 | n | 占比 | ΔD ms (A-B) | 对总体ΔD贡献 ms | 占总体ΔD% | 中位配对ΔD ms | Δ单步ms(池化) | ΔK8-A固定参考奖励 |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in pairs:
            if r["category"] == "all_tasks":
                md.append(f"| {r['drl_method']} vs {r['fixed_or_control_method']} | all_tasks | {r['n_tasks']} | 100% | "
                          f"{r['delta_mean_D_ms']:.1f} | {r['contrib_to_overall_D_diff_ms']:.1f} | 100.0% | "
                          f"{r['median_paired_diff_D_ms']:.1f} | "
                          f"{(r['delta_single_step_latency_ratio_ms'] if r['delta_single_step_latency_ratio_ms'] is not None else float('nan')):.1f} | "
                          f"{r['delta_mean_k8a_fixed_ref_reward']:.4f} |")
            else:
                md.append(f"| {r['drl_method']} vs {r['fixed_or_control_method']} | {r['category']} | {r['n_tasks']} | "
                          f"{r['task_share_of_split']*100:.1f}% | {r['delta_mean_D_ms']:.1f} | "
                          f"{r['contrib_to_overall_D_diff_ms']:.1f} | "
                          f"{r['share_of_overall_D_diff_pct']:.1f}% | {r['median_paired_diff_D_ms']:.1f} | "
                          f"{(r['delta_single_step_latency_ratio_ms'] if r['delta_single_step_latency_ratio_ms'] is not None else float('nan')):.1f} | "
                          f"{r['delta_mean_k8a_fixed_ref_reward']:.4f} |")
        md += ["", "配对贡献恒等式误差检查：", ""]
        for c in checks:
            md.append(f"- {c['pair']}: N={c['n_tasks']}, ΔD_all={c['delta_D_all_ms']:.4f} ms, 类别贡献和={c['sum_category_contributions_ms']:.4f} ms, 误差={c['identity_diff_ms']:.2e} ms；both_success n={c['n_both_success']} ({c['both_success_share']*100:.1f}%)，both_fail贡献={c['contrib_both_fail_ms']:.1f} ms。")
        md += ["", "## 4. K8-A 选点与冻结校验", ""]
        for label, inf in k8_info.items():
            md.append(f"- {label}: {inf['method']} (ep{inf['episode']}), ckpt `{inf['checkpoint']}`, SHA256 `{inf['checkpoint_sha256']}`, n={inf['n']}, max|online-offline|={inf['max_abs_reward_identity_diff']:.2e}, params_unchanged={inf['params_unchanged']}, manifest_sha256=`{inf['manifest_sha256']}`。")
        md += ["", "## 5. K7-D / 固定策略复用校验", "",
               f"- K7-D-SR compact 数据：`{k7_info['path']}`，SHA256 `{k7_info['sha256']}`，总行数 {k7_info['n_total_rows']}；每次 split 三算法与五个固定策略各 {n_expect} 行；11方法 task_id 集合完全一致（唯一匹配 {k7_info['task_id_set_size']}）。",
               "- 固定策略（Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR）均直接重用 K7-D-SR 逐任务日志，没有重新运行；统一分式参考奖励由每条任务的 S、D 重算。",
               f"- 绘图：`figures/K8A_{split.upper()}_4METRICS_11METHODS.png`（300 dpi）与 `.pdf`；源数据 `data/K8A_{split.upper()}_11METHODS_METRICS.csv`。", ""]
        (REP / f"K8A_{split.upper()}_RESULTS.md").write_text("\n".join(md) + "\n")
        # fixed strategies comparison per split appended later globally
    # write combined pair files
    write_csv(REP / "K8A_PAIRED_TASK_COMPARISON.csv", all_pairs, list(all_pairs[0].keys()))
    write_csv(DATA / "K8A_PAIRED_PER_TASK.csv", all_per_task, list(all_per_task[0].keys()))
    write_csv(DATA / "K8A_PAIRED_CATEGORY_CHECKS.csv", all_checks, list(all_checks[0].keys()))
    # fixed strategies comparison report across splits
    FS = ["# K8-A Fixed Strategies 对比报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。固定策略 Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR 全部复用 K7-D-SR 的正式 Val 逐任务 compact 日志（未重跑），统一分式参考奖励 `R_ref=(25000*S-D)/80000` 由每任务 S、D 重算；同时计算 SR、平均累积 E2E、SR加权 E2E（D_avg/SR）与 K7-D 参考奖励。", ""]
    for split in SPLITS:
        FS += [f"## {split}（n={SPLITS[split]}）", "",
               "| 方法 | 类型 | 固定η参考奖励 | K7-D参考奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 成功E2E ms | 成功单步ms | 失败E2E ms | 失败单步ms |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS_ORDER:
            if m.startswith("K8-A") or m.startswith("K7-D") or m in FIXED:
                s = split_infos[split]["summaries"][m]
                def g(k, nd=4):
                    v = s.get(k); return "N/A" if v is None else f"{v:.{nd}f}"
                typ = "K8-A DRL" if m.startswith("K8-A") else ("K7-D DRL" if m.startswith("K7-D") else "fixed")
                FS.append(f"| {m} | {typ} | {g('k8a_fixed_eta_ref_reward_mean')} | {g('k7d_ref_reward_mean')} | {s['sr']*100:.2f}% | "
                          f"{g('d_avg_ms',0)} | {g('sr_weighted_e2e_ms',0)} | {g('success_mean_D_ms',0)} | {g('success_single_step_ratio_ms',1)} | "
                          f"{g('failure_mean_D_ms',0)} | {g('failure_single_step_ratio_ms',1)} |")
        FS += ["", f"配对对比（K8-A 各算法 vs Min-Latency / Weighted05-F1）摘要：", ""]
        for c in split_infos[split]["checks"]:
            if "Min-Latency" in c["pair"] or "Weighted05-F1" in c["pair"]:
                FS.append(f"- {c['pair']}: ΔD_all={c['delta_D_all_ms']:+.1f} ms；both_success 贡献 {c['contrib_both_success_ms']:+.1f} ms（占比 {c['n_both_success']/c['n_tasks']*100:.1f}%），both_fail 贡献 {c['contrib_both_fail_ms']:+.1f} ms；类别贡献和校验误差 {c['identity_diff_ms']:.2e} ms。")
        FS.append("")
    FS += ["完整逐任务配对数据：`data/K8A_PAIRED_PER_TASK.csv`；逐类别汇总：`K8A_PAIRED_TASK_COMPARISON.csv`。", ""]
    (REP / "K8A_FIXED_STRATEGIES_COMPARISON.md").write_text("\n".join(FS) + "\n")
    # metadata
    meta = {
        "generated_at": nowstr(),
        "splits": {sp: {"k8a_info": split_infos[sp]["k8a_info"],
                        "k7d_info": split_infos[sp]["k7d_info"],
                        "n_methods": 11,
                        "paired_identity_max_abs_diff_ms": max(abs(c["identity_diff_ms"]) for c in split_infos[sp]["checks"])}
                   for sp in SPLITS},
        "n_pair_rows": len(all_pairs), "n_per_task_rows": len(all_per_task),
        "pair_checks": all_checks,
    }
    (DATA / "val_reports_summary.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print("VAL_REPORTS_DONE", {sp: split_infos[sp]["checks"] for sp in SPLITS}.keys(), "pairs", len(all_pairs), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
