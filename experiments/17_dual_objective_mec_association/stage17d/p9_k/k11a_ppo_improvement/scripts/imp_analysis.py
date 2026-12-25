#!/usr/bin/env python3
"""Comprehensive analysis for K11-A PPO improvement A/B/C.

Produces:
  - Dev-300 C1 combined candidate/selection tables (baseline reused + A/B/C)
  - Val-Seen four-PPO and all-13-strategy metrics
  - paired map-cluster bootstrap (10000, seed 20261222): A/B/C vs baseline + pairwise
  - mechanism diagnostics (same-expert hit/regret, dominance, entropy, critic EV/MAE)
  - fixed-policy 3-policy mixture reference boundary and Pareto diagnostics
  - master analysis_summary.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

HIST_EVAL = Path(ic.CONFIG["historical_reference"]["k11a_closed_loop_dir"])
HIST_DIAG = ic.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_diagnostic"
RUN_ROOT = ic.SERVER_ROOT
BOOT_REPS = int(ic.CONFIG["evaluation"]["bootstrap_reps"])
BOOT_SEED = int(ic.CONFIG["evaluation"]["bootstrap_seed"])
METRICS = ["avg_reward", "sr", "success_avg_single_step_latency_ms",
           "success_avg_cumulative_latency_ms", "sle_swse", "lcsr_120"]
STRATEGY_ORDER = ["orig_ppo", "A", "B", "C", "dqn", "ddqn", "dueling_dqn", "sac", "td3", "ddpg",
                  "min_latency", "max_quality_sr", "raga_sr"]
LABELS = {"orig_ppo": "K11-A PPO (baseline)", "A": "K11-A-PPO-A", "B": "K11-A-PPO-B", "C": "K11-A-PPO-C",
          "dqn": "DQN", "ddqn": "DDQN", "dueling_dqn": "Dueling DQN", "sac": "SAC", "td3": "TD3",
          "ddpg": "DDPG", "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}


def fnum(x, default=None):
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def task_metric_vectors(rows):
    """Return dict metric -> np array over task order for task rows (already aligned)."""
    n = len(rows)
    S = np.asarray([1.0 if bool(r["success"]) else 0.0 for r in rows], np.float64)
    R = np.asarray([float(r["original_reward"]) for r in rows], np.float64)
    T = np.asarray([int(r["valid_service_steps"]) for r in rows], np.int64)
    D = np.asarray([float(r["cumulative_e2e_ms"]) for r in rows], np.float64)
    L = np.full(n, np.nan, np.float64)
    for i in range(n):
        if T[i] > 0:
            L[i] = D[i] / T[i]
    C = np.where(T > 0, D, np.nan)
    lcsr = np.where((S > 0.5) & (T > 0) & (np.nan_to_num(L, nan=1e18) <= 120.0), 1.0, 0.0)
    sle = S * R
    return {"S": S, "R": R, "L": L, "C": C, "lcsr": lcsr, "sle": sle, "_n": n, "_rows": rows}


def metric_from_vectors(vec, metric, idx=None):
    S = vec["S"] if idx is None else vec["S"][idx]
    R = vec["R"] if idx is None else vec["R"][idx]
    L = vec["L"] if idx is None else vec["L"][idx]
    C = vec["C"] if idx is None else vec["C"][idx]
    lcsr = vec["lcsr"] if idx is None else vec["lcsr"][idx]
    sle = vec["sle"] if idx is None else vec["sle"][idx]
    if metric == "avg_reward":
        return float(np.mean(R))
    if metric == "sr":
        return float(np.mean(S))
    if metric == "success_avg_single_step_latency_ms":
        m = (S > 0.5) & np.isfinite(L)
        return float(np.mean(L[m])) if np.any(m) else None
    if metric == "success_avg_cumulative_latency_ms":
        m = (S > 0.5) & np.isfinite(C)
        return float(np.mean(C[m])) if np.any(m) else None
    if metric == "sle_swse":
        return float(np.mean(sle))
    if metric == "lcsr_120":
        return float(np.mean(lcsr))
    raise ValueError(metric)


def maps_cluster_indices(rows):
    maps = sorted({str(r["map_id"]) for r in rows})
    idx_by_map = {m: np.asarray([i for i, r in enumerate(rows) if str(r["map_id"]) == m], dtype=np.int64) for m in maps}
    return maps, idx_by_map


def bootstrap_pair(vec_new, vec_base, maps, idx_by_map, reps=BOOT_REPS, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    M = len(maps)
    map_ids = {m: idx_by_map[m] for m in maps}
    # precompute per-map sums/counts for speed? direct resample of maps then concatenate indices
    out = {}
    draws = {m: [] for m in METRICS}
    for metric in METRICS:
        # point
        pn = metric_from_vectors(vec_new, metric)
        pb = metric_from_vectors(vec_base, metric)
        # map-cluster paired bootstrap; sample M maps with replacement
        vals_new = []; vals_base = []; diffs = []
        # Precompute per-map sufficient stats for speed
        per = []
        for m in maps:
            ix = map_ids[m]
            S_n = vec_new["S"][ix]; R_n = vec_new["R"][ix]; L_n = vec_new["L"][ix]; C_n = vec_new["C"][ix]
            sle_n = vec_new["sle"][ix]; lc_n = vec_new["lcsr"][ix]
            S_b = vec_base["S"][ix]; R_b = vec_base["R"][ix]; L_b = vec_base["L"][ix]; C_b = vec_base["C"][ix]
            sle_b = vec_base["sle"][ix]; lc_b = vec_base["lcsr"][ix]
            per.append((len(ix), S_n.sum(), R_n.sum(), np.nansum(np.where((S_n > 0.5) & np.isfinite(L_n), L_n, 0.0)),
                        (L_n[(S_n > 0.5) & np.isfinite(L_n)]).size,
                        np.nansum(np.where((S_n > 0.5) & np.isfinite(C_n), C_n, 0.0)),
                        (C_n[(S_n > 0.5) & np.isfinite(C_n)]).size, sle_n.sum(), lc_n.sum(),
                        S_b.sum(), R_b.sum(), np.nansum(np.where((S_b > 0.5) & np.isfinite(L_b), L_b, 0.0)),
                        (L_b[(S_b > 0.5) & np.isfinite(L_b)]).size,
                        np.nansum(np.where((S_b > 0.5) & np.isfinite(C_b), C_b, 0.0)),
                        (C_b[(S_b > 0.5) & np.isfinite(C_b)]).size, sle_b.sum(), lc_b.sum()))
        arr = np.asarray(per, dtype=np.float64)
        idxs = rng.integers(0, M, size=(reps, M))
        ag = arr[idxs].sum(axis=1)  # [reps, 17]
        N = ag[:, 0] + 1e-12
        if metric == "avg_reward":
            mn = ag[:, 2] / N; mb = ag[:, 10] / N
        elif metric == "sr":
            mn = ag[:, 1] / N; mb = ag[:, 9] / N
        elif metric == "success_avg_single_step_latency_ms":
            mn = np.divide(ag[:, 3], ag[:, 4], out=np.full(reps, np.nan), where=ag[:, 4] > 0)
            mb = np.divide(ag[:, 11], ag[:, 12], out=np.full(reps, np.nan), where=ag[:, 12] > 0)
        elif metric == "success_avg_cumulative_latency_ms":
            mn = np.divide(ag[:, 5], ag[:, 6], out=np.full(reps, np.nan), where=ag[:, 6] > 0)
            mb = np.divide(ag[:, 13], ag[:, 14], out=np.full(reps, np.nan), where=ag[:, 14] > 0)
        elif metric == "sle_swse":
            mn = ag[:, 7] / N; mb = ag[:, 15] / N
        else:
            mn = ag[:, 8] / N; mb = ag[:, 16] / N
        d = mn - mb
        d = d[np.isfinite(d)]
        delta = (pn - pb) if (pn is not None and pb is not None) else None
        if len(d) == 0 or delta is None:
            ci_low = ci_high = p = None
        else:
            ci_low = float(np.percentile(d, 2.5)); ci_high = float(np.percentile(d, 97.5))
            c_le = int(np.sum(d <= 0.0)); c_ge = int(np.sum(d >= 0.0))
            p = min(1.0, 2.0 * min((c_le + 1) / (len(d) + 1), (c_ge + 1) / (len(d) + 1)))
        out[metric] = {"baseline_value": pb, "new_value": pn, "delta": delta,
                       "relative_pct": ((delta / pb * 100.0) if (delta is not None and pb not in (None, 0.0)) else None),
                       "ci95_low": ci_low, "ci95_high": ci_high, "p_boot_two_sided": p,
                       "n_tasks": int(len(vec_base["S"])), "n_maps": int(M),
                       "bootstrap_reps": int(len(d)), "bootstrap_seed": BOOT_SEED,
                       "cluster_unit": "map_id", "n_new_success": int(vec_new["S"].sum()),
                       "n_base_success": int(vec_base["S"].sum())}
    return out


def adjust_pvalues(rows, pkey="p_boot_two_sided"):
    ps = [r[pkey] for r in rows]
    valid = [p for p in ps if p is not None]
    m = len(valid)
    # Holm & BH
    order = sorted(range(len(rows)), key=lambda i: (rows[i][pkey] if rows[i][pkey] is not None else 1.0))
    adj_holm = [None] * len(rows); prev = 0.0
    rank = 0
    for i in order:
        if rows[i][pkey] is None:
            continue
        rank += 1
        v = min(1.0, (m - rank + 1) * rows[i][pkey])
        prev = max(prev, v)
        adj_holm[i] = prev
    adj_bh = [None] * len(rows); prev = 1.0
    order2 = sorted([i for i in range(len(rows)) if rows[i][pkey] is not None], key=lambda i: rows[i][pkey], reverse=True)
    for k, i in enumerate(order2):
        r_rank = m - k
        v = min(1.0, rows[i][pkey] * m / r_rank)
        prev = min(prev, v)
        adj_bh[i] = prev
    for i in range(len(rows)):
        rows[i]["p_holm"] = adj_holm[i]; rows[i]["q_bh"] = adj_bh[i]
    return rows


def load_baseline_task_rows():
    p = HIST_EVAL / "val_seen/K11-A/ppo/tasks.csv"
    rows = read_csv(p)
    out = []
    for r in rows:
        out.append({
            "task_index": int(r["task_index"]), "task_id": r["task_id"], "map_id": r["map_id"],
            "order_idx": int(r.get("order_idx", int(r["task_index"]))),
            "success": bool(int(float(r["success"]))),
            "valid_service_steps": int(r.get("valid_service_steps", r.get("valid_mec_service_count", 0))),
            "cumulative_e2e_ms": float(r["cumulative_e2e_latency_ms"]),
            "avg_single_step_latency_ms": fnum(r.get("avg_single_step_latency_ms")),
            "original_reward": float(r["original_reward"]),
            "selected_expert_counts": r.get("selected_expert_counts", "{}"),
        })
    out.sort(key=lambda r: r["order_idx"])
    return out


def load_new_val_rows(v):
    jp = RUN_ROOT / "val_seen" / v / "journal.jsonl"
    rows = read_jsonl(jp)
    rows.sort(key=lambda r: int(r["order_idx"]))
    out = []
    for r in rows:
        out.append({
            "task_index": int(r["task_index"]), "task_id": r["task_id"], "map_id": r["map_id"],
            "order_idx": int(r["order_idx"]), "success": bool(r["success"]),
            "valid_service_steps": int(r["valid_mec_service_count"]),
            "cumulative_e2e_ms": float(r["cumulative_e2e_ms"]),
            "avg_single_step_latency_ms": fnum(r.get("avg_single_step_latency_ms")),
            "original_reward": float(r["actual_episode_reward"]),
            "selected_expert_counts": json.dumps(r.get("selected_expert_counts", {})),
        })
    return out


def check_alignment(base_rows, new_rows):
    if len(base_rows) != len(new_rows):
        raise RuntimeError(f"val task count mismatch {len(base_rows)} vs {len(new_rows)}")
    for i, (a, b) in enumerate(zip(base_rows, new_rows)):
        if a["task_id"] != b["task_id"] or a["map_id"] != b["map_id"] or a["order_idx"] != b["order_idx"]:
            raise RuntimeError(f"task alignment mismatch row {i}: {a['task_id']} vs {b['task_id']}")
    return True


def build_c1():
    # baseline historical C1 candidates
    hist_rows = read_csv(HIST_EVAL / "data/dev300_all_candidates.csv")
    all_rows = []
    for r in hist_rows:
        if r.get("experiment") == "K11-A" and r.get("algorithm_key") == "ppo":
            all_rows.append({
                "variant_key": "orig_ppo", "variant": "K11-A PPO (baseline)", "episode": int(r["episode"]),
                "candidate_index": int(r.get("candidate_index", 0)),
                "checkpoint_path": r["checkpoint_path"], "checkpoint_sha256": r["checkpoint_sha256"],
                "dev300_avg_reward": fnum(r["dev300_avg_reward"]),
                "dev300_sr": fnum(r["dev300_sr"]),
                "dev300_n_success": fnum(r["dev300_n_success"]),
                "dev300_n_failure": fnum(r["dev300_n_failure"]),
                "dev300_success_avg_single_step_latency_ms": fnum(r["dev300_success_avg_single_step_latency_ms"]),
                "dev300_success_avg_cumulative_latency_ms": fnum(r["dev300_success_avg_cumulative_latency_ms"]),
                "dev300_swse_sle": fnum(r.get("dev300_swse")),
                "dev300_lcsr_120": fnum(r.get("dev300_lcsr_120")),
                "is_selected_c1": str(r.get("is_selected_c1", "")).lower() == "true",
                "source": "historical_reuse_ep6000_C1",
            })
    # new groups from screen complete
    for v in ("A", "B", "C"):
        vname = ic.VARIANT_MAP[v]
        droot = RUN_ROOT / "dev300" / v
        epochs = ic.CONFIG["evaluation"]["checkpoint_episodes"]
        ckroot = RUN_ROOT / "runs" / v
        sel = read_json(ic.ROOT / "dev300" / f"{vname}_selected_checkpoint.json", None)
        if sel is None:
            # run C1 selection via imp_c1? caller should have done; try to compute here
            sel_ep = None
        else:
            sel_ep = int(sel["selected_episode"])
        for ep in epochs:
            comp = read_json(droot / f"ep{ep}" / "complete.json", None)
            if not comp:
                continue
            met = comp["metrics"]
            ckpath = ckroot / f"stage_{ep}.pt"
            all_rows.append({
                "variant_key": v, "variant": vname, "episode": ep,
                "candidate_index": epochs.index(ep),
                "checkpoint_path": str(ckpath),
                "checkpoint_sha256": comp.get("checkpoint_sha256"),
                "dev300_avg_reward": met.get("avg_reward"),
                "dev300_sr": met.get("sr"),
                "dev300_n_success": met.get("n_success"),
                "dev300_n_failure": met.get("n_failure"),
                "dev300_success_avg_single_step_latency_ms": met.get("success_avg_single_step_latency_ms"),
                "dev300_success_avg_cumulative_latency_ms": met.get("success_avg_cumulative_latency_ms"),
                "dev300_swse_sle": met.get("swse"),
                "dev300_lcsr_120": met.get("lcsr_120"),
                "is_selected_c1": (sel_ep is not None and int(ep) == sel_ep),
                "source": "new_dev300_closed_loop",
                "extra_diag": comp.get("extra_diag"),
            })
    ic.write_csv(ic.ROOT / "data" / "dev300_all_candidates.csv", all_rows)
    sel_rows = []
    for key in ("orig_ppo", "A", "B", "C"):
        rows = [r for r in all_rows if r["variant_key"] == key and r["is_selected_c1"]]
        if not rows:
            raise RuntimeError(f"missing C1 selected candidate for {key}")
        sel_rows.append(rows[0])
    ic.write_csv(ic.ROOT / "data" / "dev300_selected_checkpoints.csv", sel_rows)
    audit = {"generated_at": ic.now_bjt(), "n_candidates_total": len(all_rows),
             "c1_rule": ic.CONFIG["evaluation"]["c1_rule"],
             "variants": {k: {"n_candidates": sum(1 for r in all_rows if r["variant_key"] == k),
                              "selected": next(r for r in sel_rows if r["variant_key"] == k)}
                          for k in ("orig_ppo", "A", "B", "C")},
             "baseline_reuse_note": "Original K11-A PPO C1 result reused; not re-selected and no Val-Seen re-selection."}
    ic.write_json_atomic(ic.ROOT / "data" / "dev300_checkpoint_audit.json", audit)
    # copy per-group candidate tables into dev300/
    dd = ic.ROOT / "dev300"; dd.mkdir(parents=True, exist_ok=True)
    for key in ("A", "B", "C"):
        rows = [r for r in all_rows if r["variant_key"] == key]
        ic.write_csv(dd / f"{ic.VARIANT_MAP[key]}_dev300_candidates.csv", rows)
    ic.write_csv(dd / "K11A_PPO_baseline_dev300_candidates.csv", [r for r in all_rows if r["variant_key"] == "orig_ppo"])
    return sel_rows, all_rows


def build_val_metrics(sel_rows):
    # historical K11-A metric rows
    hist = read_csv(HIST_EVAL / "data/all_strategy_val_seen_metrics.csv")
    h_by = {(r["experiment"], r["strategy_key"]): r for r in hist}
    rows13 = []
    for key in STRATEGY_ORDER:
        if key in ("A", "B", "C"):
            v = key; vname = ic.VARIANT_MAP[v]
            comp = read_json(RUN_ROOT / "val_seen" / v / "complete.json", None)
            if not comp or not comp.get("audit_pass"):
                raise RuntimeError(f"val_seen complete missing for {v}")
            met = comp["metrics"]
            sel = next(r for r in sel_rows if r["variant_key"] == key)
            row = {
                "strategy_key": key, "display_name": LABELS[key], "category": "improved_ppo",
                "experiment": "K11-A", "algorithm": "PPO", "checkpoint_episode": int(sel["episode"]),
                "checkpoint_path": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
                "n": met.get("n"), "n_success": met.get("n_success"), "n_failure": met.get("n_failure"),
                "n_zero_service": met.get("n_zero_service"),
                "avg_reward": met.get("avg_reward"), "sr": met.get("sr"), "sr_pct": met.get("sr_pct"),
                "success_avg_single_step_latency_ms": met.get("success_avg_single_step_latency_ms"),
                "success_avg_cumulative_latency_ms": met.get("success_avg_cumulative_latency_ms"),
                "sle_swse": met.get("swse"), "sle_swse_x100": met.get("swse_x100"),
                "lcsr_120": met.get("lcsr_120"), "lcsr_120_pct": met.get("lcsr_120_pct"),
                "reward_success_contrib": met.get("reward_success_contrib"),
                "reward_failure_contrib": met.get("reward_failure_contrib"),
                "reward_contrib_sum_abs_diff_from_avg": met.get("reward_contrib_sum_abs_diff_from_avg"),
                "source": "new_val_seen_2498_closed_loop",
                "audit_pass": bool(comp.get("audit_pass")),
            }
        elif key == "orig_ppo":
            h = h_by[("K11-A", "ppo")]
            row = {
                "strategy_key": key, "display_name": LABELS[key], "category": "original_ppo",
                "experiment": "K11-A", "algorithm": "PPO", "checkpoint_episode": int(h["checkpoint_episode"]),
                "checkpoint_path": h["checkpoint_path"], "checkpoint_sha256": h["checkpoint_sha256"],
                "n": int(h["n"]), "n_success": int(h["n_success"]), "n_failure": int(h["n_failure"]),
                "n_zero_service": int(h.get("n_zero_service", 0)),
                "avg_reward": float(h["avg_reward"]), "sr": float(h["sr"]), "sr_pct": float(h["sr_pct"]),
                "success_avg_single_step_latency_ms": float(h["success_avg_single_step_latency_ms"]),
                "success_avg_cumulative_latency_ms": float(h["success_avg_cumulative_latency_ms"]),
                "sle_swse": float(h["swse"]), "sle_swse_x100": float(h["swse_x100"]),
                "lcsr_120": float(h["lcsr_120"]), "lcsr_120_pct": float(h["lcsr_120_pct"]),
                "reward_success_contrib": fnum(h.get("reward_success_contrib")),
                "reward_failure_contrib": fnum(h.get("reward_failure_contrib")),
                "reward_contrib_sum_abs_diff_from_avg": fnum(h.get("reward_contrib_sum_abs_diff_from_avg")),
                "source": "historical_K11-A_PPO_Val-Seen_reuse", "audit_pass": True,
            }
        else:
            h = h_by.get(("K11-A", key))
            if h is None:
                raise RuntimeError(f"historical strategy missing: {key}")
            cat = "fixed" if key in ("min_latency", "max_quality_sr", "raga_sr") else "other_drl"
            row = {
                "strategy_key": key, "display_name": LABELS[key], "category": cat,
                "experiment": "K11-A", "algorithm": h.get("algorithm", ""),
                "checkpoint_episode": (int(float(h["checkpoint_episode"])) if h.get("checkpoint_episode") not in (None, "") else None),
                "checkpoint_path": h.get("checkpoint_path", ""), "checkpoint_sha256": h.get("checkpoint_sha256", ""),
                "n": int(h["n"]), "n_success": int(h["n_success"]), "n_failure": int(h["n_failure"]),
                "n_zero_service": int(h.get("n_zero_service", 0)),
                "avg_reward": float(h["avg_reward"]), "sr": float(h["sr"]), "sr_pct": float(h["sr_pct"]),
                "success_avg_single_step_latency_ms": float(h["success_avg_single_step_latency_ms"]),
                "success_avg_cumulative_latency_ms": float(h["success_avg_cumulative_latency_ms"]),
                "sle_swse": float(h["swse"]), "sle_swse_x100": float(h["swse_x100"]),
                "lcsr_120": float(h["lcsr_120"]), "lcsr_120_pct": float(h["lcsr_120_pct"]),
                "reward_success_contrib": fnum(h.get("reward_success_contrib")),
                "reward_failure_contrib": fnum(h.get("reward_failure_contrib")),
                "reward_contrib_sum_abs_diff_from_avg": fnum(h.get("reward_contrib_sum_abs_diff_from_avg")),
                "source": "historical_K11-A_Val-Seen_reuse", "audit_pass": True,
            }
        rows13.append(row)
    ic.write_csv(ic.ROOT / "data" / "val_seen_all_metrics.csv", rows13)
    return rows13


def fixed_mixture_boundary(rows13):
    fixed = {r["strategy_key"]: r for r in rows13 if r["category"] == "fixed"}
    keys = ["min_latency", "max_quality_sr", "raga_sr"]
    # convex combinations of (SR, SR*L) on simplex grid 0.01
    pts = []
    Ls = {k: fixed[k]["success_avg_single_step_latency_ms"] for k in keys}
    SRs = {k: fixed[k]["sr"] for k in keys}
    step = 0.01
    for i in range(101):
        for j in range(101 - i):
            k = 100 - i - j
            w = {"min_latency": i / 100.0, "max_quality_sr": j / 100.0, "raga_sr": k / 100.0}
            p = sum(w[x] * SRs[x] for x in keys)
            if p <= 1e-12:
                continue
            L = sum(w[x] * SRs[x] * Ls[x] for x in keys) / p
            pts.append({"sr_mix": p, "l_succ_mix_ms": L,
                        "w_min_latency": w["min_latency"], "w_max_quality_sr": w["max_quality_sr"],
                        "w_raga_sr": w["raga_sr"]})
    # For plotting boundary: bin by SR and keep minimum L
    pts.sort(key=lambda x: (x["sr_mix"], x["l_succ_mix_ms"]))
    bins = {}
    for p in pts:
        b = round(p["sr_mix"], 3)
        if b not in bins or p["l_succ_mix_ms"] < bins[b]["l_succ_mix_ms"]:
            bins[b] = p
    boundary = [bins[b] for b in sorted(bins)]
    ic.write_csv(ic.ROOT / "data" / "fixed_mixture_boundary.csv", boundary)
    meta = {"policy_keys": keys, "policy_points": [
        {"strategy_key": k, "label": LABELS[k], "sr": SRs[k], "l_succ_ms": Ls[k]} for k in keys],
        "grid_step": step, "n_grid_points": len(pts), "n_boundary_bins": len(boundary),
        "note": "3-policy random mixture lower boundary in (SR,L_succ) plane; theoretical reference only, not deployed policy"}
    ic.write_json_atomic(ic.ROOT / "data" / "fixed_mixture_boundary_meta.json", meta)
    return boundary, meta


def compute_pareto(rows13, boundary):
    vecs = [(r["strategy_key"], r["display_name"], r["sr"], r["success_avg_single_step_latency_ms"],
             r["avg_reward"], r["sle_swse"], r["category"]) for r in rows13]
    nd = []
    for i, a in enumerate(vecs):
        dom = False
        for j, b in enumerate(vecs):
            if i == j:
                continue
            if (b[2] >= a[2] and b[3] <= a[3]) and (b[2] > a[2] or b[3] < a[3]):
                dom = True; break
        nd.append({"strategy_key": a[0], "display_name": a[1], "sr": a[2], "l_succ_ms": a[3],
                   "avg_reward": a[4], "sle_swse": a[5], "category": a[6], "non_dominated_sr_latency": not dom})
    ic.write_csv(ic.ROOT / "data" / "val_seen_pareto.csv", nd)
    return nd


def baseline_diag_values():
    out = {}
    reg = read_csv(HIST_DIAG / "data/same_expert_regret_summary.csv")
    rr = next(r for r in reg if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all")
    dom = read_csv(HIST_DIAG / "data/physical_dominance_violation.csv")
    dr = next(r for r in dom if r.get("job_kind") == "det_ep6000" and r.get("stratum") == "all")
    crit = read_csv(HIST_DIAG / "data/critic_error_by_checkpoint.csv")
    cr = next(r for r in crit if r.get("job_id") == "det_ep6000_s42" and r.get("outcome") == "all")
    # policy entropy from diagnostic deterministic step-level file
    ent = None
    p = HIST_DIAG / "data/step_level_ep6000_deterministic.csv.gz"
    if p.exists():
        ents = []
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for row in rd:
                try:
                    probs = json.loads(row.get("action_probabilities", "[]"))
                    arr = np.asarray([float(x) for x in probs if float(x) > 0.0], np.float64)
                    if len(arr):
                        ents.append(float(-np.sum(arr * np.log(arr))))
                except Exception:
                    pass
        if ents:
            ent = float(np.mean(ents))
    out["baseline"] = {
        "same_expert_min_latency_hit_rate": fnum(rr.get("min_hit_rate")),
        "same_expert_latency_regret_ms": fnum(rr.get("mean_regret_ms")),
        "same_expert_latency_regret_p95_ms": fnum(rr.get("p95_regret_ms")),
        "same_expert_comparable_steps": int(rr.get("n_comparable_steps", 0)),
        "dominance_violation_rate": fnum(dr.get("selected_dominated_rate")),
        "dominated_probability_mass": fnum(dr.get("mean_policy_prob_mass_on_dominated_per_state")),
        "policy_entropy_mean": ent,
        "critic_value_mae": fnum(cr.get("mae")), "critic_value_rmse": fnum(cr.get("rmse")),
        "critic_value_bias": fnum(cr.get("bias_v_minus_g")),
        "critic_explained_variance": fnum(cr.get("ev")),
        "critic_value_n": int(cr.get("n", 0)),
        "source": "K11-A-PPO-Diagnostic Dev-300 deterministic ep6000 (same tasks/checkpoint)",
    }
    return out


def mechanism_diag(sel_rows, rows13):
    diag = baseline_diag_values()
    for key in ("A", "B", "C"):
        vname = ic.VARIANT_MAP[key]
        sel = next(r for r in sel_rows if r["variant_key"] == key)
        comp = read_json(RUN_ROOT / "dev300" / key / f"ep{int(sel['episode'])}" / "complete.json", None)
        if not comp:
            raise RuntimeError(f"missing dev300 complete for selected {key}")
        d = comp.get("extra_diag", {})
        diag[key] = {
            "variant": vname, "selected_episode": int(sel["episode"]),
            "checkpoint_path": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
            "same_expert_min_latency_hit_rate": d.get("same_expert_min_latency_hit_rate"),
            "same_expert_latency_regret_ms": d.get("same_expert_latency_regret_ms_mean"),
            "dominance_violation_rate": d.get("dominance_violation_rate"),
            "dominated_probability_mass": d.get("dominated_probability_mass_mean"),
            "policy_entropy_mean": d.get("policy_entropy_mean"),
            "critic_value_mae": d.get("critic_value_mae"), "critic_value_rmse": d.get("critic_value_rmse"),
            "critic_value_bias": d.get("critic_value_bias"),
            "critic_explained_variance": d.get("critic_explained_variance"),
            "critic_value_n": d.get("critic_value_n"),
            "success_value_mae": d.get("success_value_mae"),
            "latency_value_mae": d.get("latency_value_mae"),
            "success_explained_variance": d.get("success_explained_variance"),
            "latency_explained_variance": d.get("latency_explained_variance"),
            "prior_action_agreement_rate": d.get("prior_action_agreement_rate"),
            "prior_expert_agreement_rate": d.get("prior_expert_agreement_rate"),
            "prior_correction_rate": d.get("prior_correction_rate"),
            "correction_latency_diff_ms_mean": d.get("correction_latency_diff_ms_mean"),
            "correction_quality_diff_mean": d.get("correction_quality_diff_mean"),
            "prior_policy_entropy": d.get("prior_policy_entropy"),
            "fused_policy_entropy": d.get("fused_policy_entropy"),
            "kl_fused_prior": d.get("kl_fused_prior"),
            "residual_logit_norm": d.get("residual_logit_norm"),
            "residual_logit_mean": d.get("residual_logit_mean"),
            "residual_logit_std": d.get("residual_logit_std"),
            "centered_residual_logit_norm": d.get("centered_residual_logit_norm"),
            "dominated_extra_latency_ms_sum": d.get("dominated_extra_latency_ms_sum"),
            "dominated_extra_energy_j_sum": d.get("dominated_extra_energy_j_sum"),
            "dominated_feasible_actions_total": d.get("dominated_feasible_actions_total"),
            "n_decision_steps_total": d.get("n_decision_steps_total"),
            "source": "new Dev-300 deterministic closed loop selected checkpoint",
        }
        # val-seen mechanisms for new variants
        vc = read_json(RUN_ROOT / "val_seen" / key / "complete.json", {}) or {}
        vd = vc.get("extra_diag", {})
        diag[key]["val_seen_diag"] = vd
    # also val_seen diag for baseline impossible from task csv; keep None
    ic.write_json_atomic(ic.ROOT / "data" / "mechanism_diagnostics.json", diag)
    rows = []
    for key in ("baseline", "A", "B", "C"):
        d = diag[key]
        rows.append({"variant_key": key, "variant": "K11-A PPO (baseline)" if key == "baseline" else ic.VARIANT_MAP[key],
                     **{k: d.get(k) for k in ("same_expert_min_latency_hit_rate", "same_expert_latency_regret_ms",
                                               "dominance_violation_rate", "dominated_probability_mass",
                                               "policy_entropy_mean", "critic_value_mae", "critic_value_rmse",
                                               "critic_explained_variance", "critic_value_bias",
                                               "success_value_mae", "latency_value_mae",
                                               "success_explained_variance", "latency_explained_variance",
                                               "prior_action_agreement_rate", "prior_correction_rate",
                                               "residual_logit_norm", "kl_fused_prior")}})
    ic.write_csv(ic.ROOT / "data" / "mechanism_diagnostics_dev300_selected.csv", rows)
    return diag


def expert_shares(rows13, base_rows, new_rows_by_v):
    out = []
    for r in rows13:
        key = r["strategy_key"]
        if key in ("orig_ppo", "A", "B", "C"):
            rows = base_rows if key == "orig_ppo" else new_rows_by_v[key]
            cnt = {}
            for x in rows:
                try:
                    ec = json.loads(x.get("selected_expert_counts", "{}"))
                except Exception:
                    ec = {}
                for k, v in ec.items():
                    cnt[k] = cnt.get(k, 0) + int(v)
            tot = sum(cnt.values()) or 1
            for k in ic.EXPERT_ORDER:
                out.append({"strategy_key": key, "display_name": LABELS[key], "expert": k,
                            "selected_count": cnt.get(k, 0), "share": cnt.get(k, 0) / tot})
    ic.write_csv(ic.ROOT / "data" / "val_seen_four_ppo_expert_selection.csv", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "c1"], default="full")
    args = ap.parse_args()
    if args.mode == "c1":
        sel_rows, dev_all = build_c1()
        print(json.dumps({"ok": True, "mode": "c1", "n_candidates": len(dev_all),
                          "selected": {r["variant_key"]: r["episode"] for r in sel_rows}}, ensure_ascii=False))
        return
    ic.write_json_atomic(ic.ROOT / "data" / "analysis_progress.json", {"status": "running", "started": ic.now_bjt()})
    # 1) training exports
    train_sum = read_json(ic.ROOT / "data" / "training_full_summary.json", None)
    if train_sum is None:
        raise RuntimeError("training_full_summary.json missing; run imp_export_training.py --mode full first")
    # 2) C1
    sel_rows, dev_all = build_c1()
    # 3) Val metrics & task vectors
    rows13 = build_val_metrics(sel_rows)
    base_rows = load_baseline_task_rows()
    new_rows_by_v = {}
    for v in ("A", "B", "C"):
        nr = load_new_val_rows(v)
        check_alignment(base_rows, nr)
        new_rows_by_v[v] = nr
    vec_base = task_metric_vectors(base_rows)
    vecs = {"A": task_metric_vectors(new_rows_by_v["A"]), "B": task_metric_vectors(new_rows_by_v["B"]),
            "C": task_metric_vectors(new_rows_by_v["C"])}
    maps, idx_by_map = maps_cluster_indices(base_rows)
    # save per-task CSV gz for four PPO
    task_out = []
    for key, rows, lab in (("orig_ppo", base_rows, LABELS["orig_ppo"]), ("A", new_rows_by_v["A"], LABELS["A"]),
                           ("B", new_rows_by_v["B"], LABELS["B"]), ("C", new_rows_by_v["C"], LABELS["C"])):
        for r in rows:
            L = r["avg_single_step_latency_ms"]
            suc = 1 if r["success"] else 0
            task_out.append({
                "strategy_key": key, "strategy_label": lab, "task_index": r["task_index"], "task_id": r["task_id"],
                "map_id": r["map_id"], "order_idx": r["order_idx"], "success": suc,
                "valid_service_steps": r["valid_service_steps"], "cumulative_e2e_ms": r["cumulative_e2e_ms"],
                "avg_single_step_latency_ms": ("" if L is None else L), "original_reward": r["original_reward"],
                "sle_contrib": (r["original_reward"] if suc else 0.0),
                "lcsr_120_contrib": (1 if (suc and L is not None and L <= 120.0) else 0),
                "selected_expert_counts": r["selected_expert_counts"],
            })
    gz = ic.ROOT / "data" / "val_seen_task_rows.csv.gz"
    with gzip.open(gz, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task_out[0].keys())); w.writeheader(); w.writerows(task_out)
    # lightweight per-group Val-Seen artifacts under val_seen/ (no heavy binaries)
    val_repo = ic.ROOT / "val_seen"; val_repo.mkdir(parents=True, exist_ok=True)
    for key in ("A", "B", "C"):
        vlabel = ic.VARIANT_MAP[key]
        vdir = val_repo / vlabel; vdir.mkdir(parents=True, exist_ok=True)
        row13 = next(r for r in rows13 if r["strategy_key"] == key)
        ic.write_json_atomic(vdir / "metrics.json", row13)
        comp = read_json(RUN_ROOT / "val_seen" / key / "complete.json", {}) or {}
        ic.write_json_atomic(vdir / "complete.json", {k: comp.get(k) for k in
                                                       ("metrics", "extra_diag", "audit_pass", "checkpoint_sha256",
                                                        "variant_key", "variant", "split", "n_tasks") if k in comp})
        ic.write_json_atomic(vdir / "run_meta.json", {
            "variant_key": key, "variant": vlabel, "selected_checkpoint": {
                "episode": row13.get("checkpoint_episode"), "checkpoint_path": row13.get("checkpoint_path"),
                "checkpoint_sha256": row13.get("checkpoint_sha256")},
            "n_tasks": 2498, "source_server_complete": str(RUN_ROOT / "val_seen" / key / "complete.json"),
            "note": "Lightweight repo artifacts; full journal remains on server."})
        # per-group task gz
        sub = [r for r in task_out if r["strategy_key"] == key]
        with gzip.open(vdir / "tasks.csv.gz", "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(task_out[0].keys())); w.writeheader(); w.writerows(sub)
    # combined val_seen_metrics.json (lightweight metrics for 4 PPO + 13 strategies)
    ic.write_json_atomic(ic.ROOT / "data" / "val_seen_metrics.json", {
        "schema": "k11a_ppo_improvement_val_seen_metrics_v1", "generated_at": ic.now_bjt(),
        "four_ppo": {r["strategy_key"]: r for r in rows13 if r["strategy_key"] in ("orig_ppo", "A", "B", "C")},
        "all_13": rows13, "n_tasks": 2498})
    # 4) bootstrap paired vs baseline
    boot_rows = []
    for key in ("A", "B", "C"):
        res = bootstrap_pair(vecs[key], vec_base, maps, idx_by_map)
        for m in METRICS:
            rr = {"compare": f"{key}_vs_baseline", "new_key": key, "baseline_key": "orig_ppo", "metric": m, **res[m]}
            boot_rows.append(rr)
    adjust_pvalues(boot_rows)
    ic.write_csv(ic.ROOT / "data" / "bootstrap_paired_vs_baseline.csv", boot_rows)
    # pairwise A/B/C
    pair_rows = []
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        res = bootstrap_pair(vecs[a], vecs[b], maps, idx_by_map)
        for m in METRICS:
            pair_rows.append({"compare": f"{a}_vs_{b}", "new_key": a, "baseline_key": b, "metric": m, **res[m]})
    adjust_pvalues(pair_rows)
    ic.write_csv(ic.ROOT / "data" / "bootstrap_pairwise_improved.csv", pair_rows)
    # 5) fixed mixture & pareto & expert shares & mechanism
    boundary, mix_meta = fixed_mixture_boundary(rows13)
    pareto = compute_pareto(rows13, boundary)
    exp_shares = expert_shares(rows13, base_rows, new_rows_by_v)
    mech = mechanism_diag(sel_rows, rows13)
    # 6) master summary
    summary = {
        "schema": "k11a_ppo_improvement_analysis_summary_v1", "generated_at": ic.now_bjt(),
        "sample_sizes": {"dev300_n": 300, "val_seen_n": 2498, "val_seen_n_maps": len(maps),
                         "bootstrap_reps": BOOT_REPS, "bootstrap_seed": BOOT_SEED, "cluster_unit": "map_id",
                         "c1_candidates_per_group": 11, "groups": ["A", "B", "C"], "baseline": "K11-A PPO ep6000 reused"},
        "c1_selected": sel_rows,
        "dev300_candidates": dev_all,
        "val_seen_metrics_13": rows13,
        "val_seen_four_ppo": {r["strategy_key"]: r for r in rows13 if r["strategy_key"] in ("orig_ppo", "A", "B", "C")},
        "val_seen_all_13": rows13,
        "bootstrap_paired_vs_baseline": boot_rows,
        "bootstrap_pairwise_improved": pair_rows,
        "fixed_mixture_boundary_meta": mix_meta,
        "pareto_13": pareto,
        "expert_selection_four_ppo": exp_shares,
        "mechanism_diagnostics_dev300": mech,
        "training_full_summary": train_sum,
        "notes": [
            "All metrics computed from per-task raw rows with original formal closed-loop formulas (co_common.compute_extended_metrics).",
            "LCSR@120 uses task mean step latency L_i=D_i/T_i; the historical diagnostic LCSR error was not fixed and not used here.",
            "Original K11-A PPO training/Dev-300 C1/Val-Seen results reused; no PPO-SEML Val-Seen performed.",
            "Bootstrap captures task/map sampling uncertainty only, not training-seed variance (single seed 42 per group).",
        ],
    }
    ic.write_json_atomic(ic.ROOT / "data" / "analysis_summary.json", summary)
    ic.write_json_atomic(ic.ROOT / "data" / "analysis_done.json", {"time": ic.now_bjt(), "ok": True})
    ic.write_json_atomic(ic.ROOT / "data" / "analysis_progress.json", {"status": "done", "finished": ic.now_bjt()})
    print(json.dumps({"ok": True, "n_val_rows": len(task_out), "n_candidates": len(dev_all),
                      "n_boot_rows": len(boot_rows), "selected": {r["variant_key"]: r["episode"] for r in sel_rows}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
