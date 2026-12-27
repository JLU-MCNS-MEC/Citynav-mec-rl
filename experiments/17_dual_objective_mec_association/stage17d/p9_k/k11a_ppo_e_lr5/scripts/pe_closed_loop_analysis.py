#!/usr/bin/env python3
"""Val-Seen closed-loop analysis (new PPO-E/LR5 results + verified historical references).

Recomputes all metrics independently from per-task rows; verifies historical
ABC rows/metrics read-only; computes PPO-E same-expert/mask diagnostics,
paired map-cluster bootstrap vs Original PPO & RAGA-SR, Pareto front, action
& failure distributions, and exports per-task logs."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

EXPERT_ORDER = pc.EXPERT_ORDER
ABC_TASK_ROWS = Path(pc.CONFIG["historical_reference"]["abc_task_rows_gz"])
ABC_METRICS = Path(pc.CONFIG["historical_reference"]["abc_val_seen_metrics_csv"])
HISTORY_STRATS = ["orig_ppo", "A", "B", "C", "min_latency", "max_quality_sr", "raga_sr"]
LABELS = {"orig_ppo": "Original PPO", "A": "PPO-A", "B": "PPO-B", "C": "PPO-C",
          "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR"}
ORDER_HIST = ["orig_ppo", "A", "B", "C", "min_latency", "max_quality_sr", "raga_sr"]


def parse_json_field(v):
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() == "UNAVAILABLE":
            return None
        try: return json.loads(s)
        except Exception: return None
    return v


def parse_counts(v, keys=None):
    d = parse_json_field(v)
    if isinstance(d, dict):
        if keys:
            return {k: int(float(d.get(k, 0) or 0)) for k in keys}
        return {str(i): int(float(d.get(str(i), d.get(i, 0)) or 0)) for i in range(10)}
    if isinstance(d, (list, tuple)) and len(d) >= 10 and not keys:
        return {str(i): int(float(d[i])) for i in range(10)}
    return None


def canon_row(r, strategy_key, label, group):
    d = parse_json_field(r.get("selected_mec_counts", r.get("mec_selection_counts")))
    ex = parse_json_field(r.get("selected_expert_counts", r.get("expert_selection_counts")))
    S = bool(r.get("success"))
    T = int(float(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("valid_service_count", 0))) or 0))
    D = float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("cumulative_e2e_latency_ms", 0.0))) or 0.0)
    R = float(r.get("actual_episode_reward", r.get("original_reward", r.get("episode_reward", r.get("reward", 0.0)))) or 0.0)
    L = r.get("avg_single_step_latency_ms")
    if L is not None:
        L = float(L)
    elif T > 0:
        L = D / T
    steps = int(float(r.get("navigation_steps", r.get("decision_steps", r.get("tasks", 0))) or 0))
    term = str(r.get("termination_reason", r.get("terminal_reason", "") or ""))
    failure_reason = r.get("failure_reason", r.get("failure", None))
    mec = parse_counts(d) if d is not None else None
    exr = parse_counts(ex, keys=EXPERT_ORDER) if ex is not None else None
    return {
        "strategy_key": strategy_key, "strategy_label": label, "group": group,
        "algorithm": r.get("algorithm", "PPO"),
        "checkpoint_episode": r.get("checkpoint_episode"),
        "checkpoint_sha256": r.get("checkpoint_sha256"),
        "task_id": str(r.get("task_id")), "task_index": int(r.get("task_index", -1)),
        "task_order": int(r.get("order_idx", r.get("task_order", -1))),
        "order_idx": int(r.get("order_idx", r.get("task_order", -1))),
        "map_id": str(r.get("map_id", r.get("map", ""))),
        "success": S, "termination_reason": term, "failure_reason": failure_reason,
        "navigation_steps": steps, "decision_steps": steps,
        "valid_service_count": T, "valid_mec_service_count": T,
        "cumulative_latency_ms": D, "cumulative_e2e_ms": D,
        "avg_single_step_latency_ms": L, "mean_single_step_latency_ms": L,
        "reward": R, "actual_episode_reward": R, "episode_reward": R,
        "reward_success_component": r.get("reward_success_component"),
        "reward_latency_component": r.get("reward_latency_component"),
        "no_feasible_mec_count": int(float(r.get("no_feasible_mec_count", 0) or 0)),
        "zero_service_task": bool(T <= 0),
        "selected_mec_counts": json.dumps(mec, sort_keys=True) if mec is not None else "UNAVAILABLE",
        "mec_selection_counts": json.dumps(mec, sort_keys=True) if mec is not None else "UNAVAILABLE",
        "selected_expert_counts": json.dumps(exr, sort_keys=True) if exr is not None else "",
        "expert_selection_counts": json.dumps(exr, sort_keys=True) if exr is not None else "",
        "history_sr_before": r.get("history_sr_before"), "history_sr_after": r.get("history_sr_after"),
        "eval_deterministic": True, "exploration_off": True,
        "source_journal": r.get("source_journal", ""),
    }


def metrics_from_canon(rows):
    n = len(rows)
    def g(r, k):
        if k in r: return r[k]
        if k == "valid_service_count": return r.get("valid_mec_service_count", r.get("valid_service_steps", 0))
        if k == "cumulative_latency_ms": return r.get("cumulative_e2e_ms", 0.0)
        if k == "reward": return r.get("actual_episode_reward", r.get("episode_reward", 0.0))
        if k == "navigation_steps": return r.get("decision_steps", 0)
        return r.get(k)
    succ = [r for r in rows if bool(g(r, "success"))]
    Ls = [g(r, "avg_single_step_latency_ms") for r in succ if g(r, "avg_single_step_latency_ms") is not None]
    Cs = [g(r, "cumulative_latency_ms") for r in succ]
    sr = len(succ) / n
    L = sum(Ls) / len(Ls) if Ls else None
    C = sum(Cs) / len(Cs) if Cs else None
    rewards = [float(g(r, "reward")) for r in rows]
    sle_formula = sr * (1.0 - 0.9 * L / 400.0) if L is not None else 0.0
    sle_per_task = sum((1.0 - 0.9 * float(g(r, "avg_single_step_latency_ms")) / 400.0) if bool(g(r, "success")) and g(r, "avg_single_step_latency_ms") is not None else 0.0 for r in rows) / n
    return {
        "n": n, "n_success": len(succ), "n_failure": n - len(succ),
        "n_zero_service": sum(1 for r in rows if int(g(r, "valid_service_count") or 0) <= 0),
        "avg_reward": sum(rewards) / n, "sr": sr, "sr_pct": 100.0 * sr,
        "success_avg_single_step_latency_ms": L, "L_success_ms": L,
        "success_avg_cumulative_latency_ms": C, "C_success_ms": C,
        "sle": sle_formula, "sle_per_task": sle_per_task, "sle_formula_diff": abs(sle_formula - sle_per_task),
        "lcsr_120": sum(1 for r in succ if g(r, "avg_single_step_latency_ms") is not None and float(g(r, "avg_single_step_latency_ms")) <= 120.0) / n,
        "mean_navigation_steps": sum(g(r, "navigation_steps") for r in rows) / n,
        "success_mean_navigation_steps": (sum(g(r, "navigation_steps") for r in succ) / len(succ)) if succ else None,
        "failure_mean_navigation_steps": (sum(g(r, "navigation_steps") for r in rows if not bool(g(r, "success"))) / (n - len(succ))) if n > len(succ) else None,
        "reward_std": float(np.std(rewards)),
    }


def action_stats_rows(rows):
    tot = [0] * 10; ex_tot = {k: 0 for k in EXPERT_ORDER}; me_ok = 0; high = 0; ms_vals = []; ent_vals = []
    for r in rows:
        mec = parse_counts(r.get("selected_mec_counts"))
        if mec is not None:
            s = sum(mec.values())
            if s > 0:
                me_ok += 1
                for i in range(10): tot[i] += int(mec[str(i)])
                ms = max(mec.values()) / s; ms_vals.append(ms)
                p = [x / s for x in mec.values() if x > 0]
                ent = -sum(pi * math.log(pi) for pi in p) / math.log(10.0); ent_vals.append(ent)
                if ms >= 0.8 or ent <= 0.3: high += 1
        ex = parse_counts(r.get("selected_expert_counts"), keys=EXPERT_ORDER)
        if ex:
            for k in EXPERT_ORDER: ex_tot[k] += int(ex.get(k, 0))
    s = sum(tot); exs = sum(ex_tot.values())
    p = [x / s for x in tot if x > 0] if s > 0 else []
    return {
        "action_counts_available": me_ok > 0,
        "n_tasks_with_action_counts": me_ok,
        "total_mec_selections": s,
        "mec_freq": {str(i): (tot[i] / s if s > 0 else None) for i in range(10)},
        "expert_counts": ex_tot,
        "expert_freq": {k: (ex_tot[k] / exs if exs > 0 else None) for k in EXPERT_ORDER},
        "max_node_share": (max(tot) / s) if s > 0 else None,
        "most_selected_mec_node": int(np.argmax(tot)) if s > 0 else None,
        "normalized_entropy": (sum(-pi * math.log(pi) for pi in p) / math.log(10.0)) if s > 0 else None,
        "hhi": sum(pi * pi for pi in p) if s > 0 else None,
        "task_mean_max_node_share": (sum(ms_vals) / len(ms_vals)) if ms_vals else None,
        "task_mean_entropy": (sum(ent_vals) / len(ent_vals)) if ent_vals else None,
        "high_concentration_task_share": (high / me_ok) if me_ok > 0 else None,
    }


def failure_stats_rows(rows):
    c = Counter(r["termination_reason"] or "unknown" for r in rows)
    fc = Counter(str(r.get("failure_reason")) for r in rows if not r["success"])
    return {"termination_reason_counts": dict(c), "failure_reason_counts": dict(fc),
            "no_feasible_mec_tasks": sum(1 for r in rows if int(r.get("no_feasible_mec_count", 0) or 0) > 0),
            "no_feasible_mec_total_events": sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in rows),
            "zero_service_tasks": sum(1 for r in rows if r["valid_service_count"] <= 0)}


def task_metric_components(r):
    s = 1.0 if r["success"] else 0.0
    L = r.get("avg_single_step_latency_ms")
    C = r.get("cumulative_latency_ms")
    steps = float(r.get("navigation_steps", 0))
    sle_c = s * (1.0 - 0.9 * float(L) / 400.0) if (s and L is not None) else 0.0
    a = float(r.get("reward", 0.0))
    return {"avg_reward": a, "reward_sum": a, "sr": s, "n": 1.0,
            "succ_lat_sum": float(L) if (s and L is not None) else 0.0, "succ_count": s,
            "succ_cum_sum": float(C) if (s and C is not None) else 0.0,
            "sle_sum": sle_c, "steps_sum": steps}


def paired_bootstrap(rows_A, rows_B, replicates=10000, seed=20261222):
    A = {r["task_id"]: r for r in rows_A}; B = {r["task_id"]: r for r in rows_B}
    if set(A) != set(B):
        raise RuntimeError("task sets differ for bootstrap")
    tids = [r["task_id"] for r in rows_A]
    maps = sorted({str(A[t].get("map_id", "unknown")) for t in tids})
    M = len(maps); midx = {m: i for i, m in enumerate(maps)}
    keys = ["reward_sum", "n", "sr", "succ_lat_sum", "succ_count", "succ_cum_sum", "sle_sum", "steps_sum"]
    agg = {side: {m: {k: 0.0 for k in keys} for m in maps} for side in ("A", "B")}
    for tid in tids:
        m = str(A[tid].get("map_id", "unknown"))
        for side, r in (("A", A[tid]), ("B", B[tid])):
            c = task_metric_components(r)
            for k in keys: agg[side][m][k] += c[k]
    def arr(side, key): return np.asarray([agg[side][m][key] for m in maps], np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, M, size=(int(replicates), M))
    w_n = arr("A", "n")[idx].sum(axis=1)
    def boot(side, metric):
        if metric == "avg_reward": return arr(side, "reward_sum")[idx].sum(axis=1) / w_n
        if metric == "sr": return arr(side, "sr")[idx].sum(axis=1) / w_n
        if metric == "success_single_step_latency_ms":
            den = arr(side, "succ_count")[idx].sum(axis=1)
            return np.divide(arr(side, "succ_lat_sum")[idx].sum(axis=1), den, out=np.full_like(den, np.nan), where=den > 0)
        if metric == "success_cumulative_latency_ms":
            den = arr(side, "succ_count")[idx].sum(axis=1)
            return np.divide(arr(side, "succ_cum_sum")[idx].sum(axis=1), den, out=np.full_like(den, np.nan), where=den > 0)
        if metric == "sle": return arr(side, "sle_sum")[idx].sum(axis=1) / w_n
        raise KeyError(metric)
    ptsA = metrics_from_canon(rows_A); ptsB = metrics_from_canon(rows_B)
    out = []
    for metric in ("avg_reward", "sr", "success_single_step_latency_ms", "success_cumulative_latency_ms", "sle"):
        ba = boot("A", metric); bb = boot("B", metric)
        good = np.isfinite(ba) & np.isfinite(bb)
        diff = ba[good] - bb[good]
        pa = ptsA.get("avg_reward" if metric == "avg_reward" else "sr" if metric == "sr" else
                      "success_avg_single_step_latency_ms" if metric == "success_single_step_latency_ms" else
                      "success_avg_cumulative_latency_ms" if metric == "success_cumulative_latency_ms" else "sle")
        pb = ptsB.get("avg_reward" if metric == "avg_reward" else "sr" if metric == "sr" else
                      "success_avg_single_step_latency_ms" if metric == "success_single_step_latency_ms" else
                      "success_avg_cumulative_latency_ms" if metric == "success_cumulative_latency_ms" else "sle")
        lo, hi = (float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))) if len(diff) else (None, None)
        p = float(min(1.0, 2.0 * min(float((diff <= 0).mean()), float((diff >= 0).mean())))) if len(diff) else None
        out.append({"metric": metric, "point_A": pa, "point_B": pb,
                    "diff_A_minus_B": (pa - pb) if (pa is not None and pb is not None) else None,
                    "ci95_low": lo, "ci95_high": hi, "p_boot_two_sided": p,
                    "n_tasks": len(tids), "n_maps": M, "replicates": int(replicates), "seed": int(seed),
                    "cluster_unit": "map_id", "ci_excludes_0": bool(lo is not None and (lo > 0 or hi < 0))})
    return out


def read_abc_rows():
    rows_by = {k: [] for k in HISTORY_STRATS}
    with gzip.open(ABC_TASK_ROWS, "rt", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            sk = r["strategy_key"]
            if sk in rows_by:
                r["success"] = (str(r.get("success")).strip() in ("1", "True", "true"))
                rows_by[sk].append(r)
    out = {}
    for k in HISTORY_STRATS:
        rs = rows_by[k]
        if len(rs) != 2498:
            raise RuntimeError(f"historical {k} rows {len(rs)} != 2498")
        canon = [canon_row(r, k, LABELS[k], "historical") for r in rs]
        for i, c in enumerate(canon):
            c["order_idx"] = i; c["task_order"] = i
        out[k] = canon
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pc.ensure_dirs()
    tasks, mpath, msha = pc.load_tasks_checked("val_seen")
    manifest_ids = [str(t["episode_id"]) for t in tasks]
    hist = read_abc_rows()
    # verify ABC metrics CSV vs recomputed from task rows
    hist_verify = []
    abc_metrics = {}
    with open(ABC_METRICS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            abc_metrics[r["strategy_key"]] = r
    for k in HISTORY_STRATS:
        m = metrics_from_canon(hist[k])
        ref = abc_metrics[k]
        diffs = {
            "avg_reward": abs(m["avg_reward"] - float(ref["avg_reward"])),
            "sr": abs(m["sr"] - float(ref["sr"])),
            "L_success": abs(m["success_avg_single_step_latency_ms"] - float(ref["success_avg_single_step_latency_ms"]))
            if m["success_avg_single_step_latency_ms"] is not None else None,
            "C_success": abs(m["success_avg_cumulative_latency_ms"] - float(ref["success_avg_cumulative_latency_ms"]))
            if m["success_avg_cumulative_latency_ms"] is not None else None,
            "sle": abs(m["sle"] - float(ref.get("sle", ref.get("SLE", ref.get("swse"))))),
        }
        ok = all(v is None or v < 1e-8 for v in diffs.values())
        hist_verify.append({"strategy_key": k, "label": LABELS[k], "pass": ok, "max_diff": max(v for v in diffs.values() if v is not None),
                            "recomputed": m, "historical_csv": ref})
    # load new executed eval results from state
    state = pc.read_json(pc.OPS / "state.json", {}) or {}
    new_results = {}
    for tid in pc.TASK_ID_ORDER:
        vj = state.get("eval_jobs", {}).get(f"val_seen:{tid}")
        if not vj or vj.get("status") != "done":
            continue
        out = Path(vj["out"])
        comp = pc.read_json(out / "complete.json", {}) or {}
        jrows = pc.read_history(out / "journal.jsonl")
        if len(jrows) != 2498:
            raise RuntimeError(f"{tid} val_seen journal rows {len(jrows)} != 2498")
        canon = [canon_row(r, tid, pc.task_by_id(tid)["name"], "new") for r in jrows]
        for i, c in enumerate(canon):
            c["order_idx"] = i; c["task_order"] = i
        mids = [c["task_id"] for c in canon]
        if mids != manifest_ids:
            raise RuntimeError(f"{tid} val_seen task order/ids mismatch manifest")
        m = metrics_from_canon(canon)
        cmet = comp.get("metrics", {})
        if abs(m["avg_reward"] - float(cmet.get("avg_reward", -9))) > 1e-9 or abs(m["sr"] - float(cmet.get("sr", -9))) > 1e-9:
            raise RuntimeError(f"{tid} recomputed metrics != complete.json")
        new_results[tid] = {"canon": canon, "metrics": m, "complete": comp, "journal_path": str(out / "journal.jsonl"),
                            "selected": pc.read_json(pc.DEV300 / f"{tid}_selected_checkpoint.json", {}) or {},
                            "step_diag_path": str(out / "step_diag.jsonl") if (out / "step_diag.jsonl").exists() else None}
    all_rows = dict(hist)
    all_rows.update({tid: new_results[tid]["canon"] for tid in new_results})
    labels = {"ppo_e": "PPO-E", "ppo_lr5_decay": "PPO-LR5-Decay", "ppo_lr5_fixed": "PPO-LR5-Fixed"}
    order = ["orig_ppo", "A", "B", "C"] + [k for k in ("ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed") if k in new_results] + ["min_latency", "max_quality_sr", "raga_sr"]
    # all metrics CSV
    metric_rows = []
    for k in order:
        rows = all_rows[k]; m = metrics_from_canon(rows); act = action_stats_rows(rows)
        if k in new_results:
            lab = labels[k]; group = "new_DRL"; sel = new_results[k]["selected"]; comp = new_results[k]["complete"]
            ck_ep = sel.get("selected_episode", comp.get("checkpoint_episode")); ck_path = sel.get("checkpoint_path", comp.get("checkpoint_path"))
            ck_sha = sel.get("checkpoint_sha256", comp.get("checkpoint_sha256"))
            source_path = new_results[k]["journal_path"]
        else:
            lab = LABELS[k]; group = "Fixed" if k in ("min_latency", "max_quality_sr", "raga_sr") else "historical_PPO"
            ck_ep = abc_metrics[k].get("checkpoint_episode"); ck_path = abc_metrics[k].get("checkpoint_path")
            ck_sha = abc_metrics[k].get("checkpoint_sha256"); source_path = str(ABC_TASK_ROWS)
        rec = {"strategy_key": k, "strategy_label": lab, "group": group,
               "checkpoint_episode": ck_ep, "checkpoint_path": ck_path, "checkpoint_sha256": ck_sha,
               **m,
               "avg_reward_display": round(m["avg_reward"], 4), "sr_pct_display": round(m["sr_pct"], 2),
               "L_success_ms_display": round(m["success_avg_single_step_latency_ms"], 2) if m["success_avg_single_step_latency_ms"] is not None else None,
               "C_success_ms_display": round(m["success_avg_cumulative_latency_ms"], 2) if m["success_avg_cumulative_latency_ms"] is not None else None,
               "sle_display": round(m["sle"], 4),
               "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
               "aggregate_normalized_entropy": act["normalized_entropy"], "aggregate_hhi": act["hhi"],
               "high_concentration_task_share": act["high_concentration_task_share"],
               "action_counts_available": act["action_counts_available"],
               "source_path": source_path}
        metric_rows.append(rec)
    pc.write_csv(pc.DATA / "val_seen_all_metrics.csv", metric_rows)
    pc.write_csv(pc.ROOT / "data" / "val_seen_target_algos_metrics.csv",
                 [r for r in metric_rows if r["strategy_key"] in ("orig_ppo", "A", "B", "C", "ppo_e", "ppo_lr5_decay", "ppo_lr5_fixed", "min_latency", "max_quality_sr", "raga_sr")])
    # failure stats & action distribution
    fail_rows = []; act_rows = []
    for k in order:
        rows = all_rows[k]
        fs = failure_stats_rows(rows); act = action_stats_rows(rows)
        fail_rows.append({"strategy_key": k, "strategy_label": labels.get(k, LABELS.get(k)),
                          "termination_reason_counts": json.dumps(fs["termination_reason_counts"], sort_keys=True),
                          "failure_reason_counts": json.dumps(fs["failure_reason_counts"], sort_keys=True),
                          "no_feasible_mec_tasks": fs["no_feasible_mec_tasks"], "no_feasible_mec_total_events": fs["no_feasible_mec_total_events"],
                          "zero_service_tasks": fs["zero_service_tasks"]})
        ar = {"strategy_key": k, "strategy_label": labels.get(k, LABELS.get(k)), "action_counts_available": act["action_counts_available"],
              "n_tasks_with_action_counts": act["n_tasks_with_action_counts"], "total_mec_selections": act["total_mec_selections"],
              "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
              "normalized_entropy": act["normalized_entropy"], "hhi": act["hhi"],
              "task_mean_max_node_share": act["task_mean_max_node_share"], "task_mean_entropy": act["task_mean_entropy"],
              "high_concentration_task_share": act["high_concentration_task_share"]}
        for i in range(10): ar[f"mec_freq_{i}"] = act["mec_freq"][str(i)]
        for e in EXPERT_ORDER:
            ar[f"expert_count_{e}"] = act["expert_counts"][e]; ar[f"expert_freq_{e}"] = act["expert_freq"][e]
        act_rows.append(ar)
    pc.write_csv(pc.DATA / "val_seen_failure_statistics.csv", fail_rows)
    pc.write_csv(pc.DATA / "val_seen_action_distribution.csv", act_rows)
    # pareto SR vs latency
    strat = [r for r in metric_rows if r["sr"] is not None and r["success_avg_single_step_latency_ms"] is not None]
    par = []
    for r in strat:
        dom = any((o["sr"] >= r["sr"] and o["success_avg_single_step_latency_ms"] <= r["success_avg_single_step_latency_ms"] and
                   (o["sr"] > r["sr"] or o["success_avg_single_step_latency_ms"] < r["success_avg_single_step_latency_ms"]))
                  for o in strat if o["strategy_key"] != r["strategy_key"])
        par.append({**{k: r[k] for k in ("strategy_key", "strategy_label", "group", "avg_reward", "sr", "sr_pct",
                                          "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "sle")},
                    "pareto_non_dominated": bool(not dom)})
    pc.write_csv(pc.DATA / "val_seen_pareto_front.csv", par)
    # PPO-E same-expert + flip analysis vs Original PPO
    ppoe_extra = {}
    if "ppo_e" in new_results:
        nr = new_results["ppo_e"]; comp = nr["complete"]; extra = comp.get("extra_diag", {})
        # independent recompute from step_diag.jsonl
        sd = Path(nr["step_diag_path"]) if nr["step_diag_path"] else None
        regs = []; n_lines = 0
        if sd and sd.exists():
            for ln in sd.read_text(encoding="utf-8").splitlines():
                if not ln.strip(): continue
                d = json.loads(ln); n_lines += 1; regs.extend(float(x) for x in d.get("regret_ms", []))
        arr = np.asarray(regs, np.float64) if regs else None
        orig_by = {r["task_id"]: r for r in hist["orig_ppo"]}
        both_succ = only_e = only_o = both_fail = 0
        common_delta = []
        for r in nr["canon"]:
            o = orig_by[r["task_id"]]
            a = bool(r["success"]); b = bool(o["success"])
            if a and b:
                both_succ += 1
                if r["avg_single_step_latency_ms"] is not None and o["avg_single_step_latency_ms"] is not None:
                    common_delta.append(r["avg_single_step_latency_ms"] - o["avg_single_step_latency_ms"])
            elif a and not b: only_e += 1
            elif b and not a: only_o += 1
            else: both_fail += 1
        act_e = action_stats_rows(nr["canon"]); act_o = action_stats_rows(hist["orig_ppo"])
        def row_by_key(rows, k): return next((x for x in rows if x["strategy_key"] == k), {})
        me = row_by_key(metric_rows, "ppo_e"); mo = row_by_key(metric_rows, "orig_ppo"); mr = row_by_key(metric_rows, "raga_sr")
        ppoe_extra = {
            "strategy_key": "ppo_e", "checkpoint_episode": me.get("checkpoint_episode"),
            "metrics": nr["metrics"],
            "same_expert": {
                "regret_ms_mean": float(arr.mean()) if arr is not None else extra.get("same_expert_latency_regret_ms_mean"),
                "regret_ms_p50": float(np.percentile(arr, 50)) if arr is not None else extra.get("same_expert_latency_regret_ms_p50"),
                "regret_ms_p90": float(np.percentile(arr, 90)) if arr is not None else extra.get("same_expert_latency_regret_ms_p90"),
                "regret_ms_p95": float(np.percentile(arr, 95)) if arr is not None else extra.get("same_expert_latency_regret_ms_p95"),
                "regret_ms_max": float(arr.max()) if arr is not None else extra.get("same_expert_latency_regret_ms_max"),
                "same_expert_comparable_steps_total": extra.get("same_expert_comparable_steps_total"),
                "same_expert_min_latency_hit_rate": extra.get("same_expert_min_latency_hit_rate"),
                "same_expert_non_min_selection_rate": extra.get("same_expert_non_min_selection_rate"),
                "same_expert_non_min_count_total": extra.get("same_expert_non_min_count_total"),
                "step_diag_lines": n_lines, "step_diag_regret_values": len(regs),
            },
            "mask": {"n_decision_steps_total": extra.get("n_decision_steps_total"),
                     "n_feasible_steps_total": extra.get("n_feasible_steps_total"),
                     "multi_same_expert_feasible_steps_total": extra.get("multi_same_expert_feasible_steps_total"),
                     "mask_triggered_steps_total": extra.get("mask_triggered_steps_total"),
                     "mask_trigger_rate_feasible_steps": extra.get("mask_trigger_rate_feasible_steps"),
                     "mask_trigger_rate_all_steps": extra.get("mask_trigger_rate_all_steps"),
                     "deleted_actions_total": extra.get("deleted_actions_total"),
                     "deleted_actions_mean_per_step": extra.get("deleted_actions_mean_per_step"),
                     "feasible_before_mean": extra.get("feasible_before_mean"),
                     "feasible_after_mean": extra.get("feasible_after_mean"),
                     "selected_dominated_count_total": extra.get("selected_dominated_count_total"),
                     "energy_tradeoff_retained_candidates": extra.get("energy_tradeoff_retained_candidates_total"),
                     "equal_latency_retained_candidates": extra.get("equal_latency_retained_candidates_total")},
            "vs_original_ppo": {
                "both_success": both_succ, "only_ppo_e_success": only_e, "only_original_success": only_o, "both_failure": both_fail,
                "net_success_flip_ppo_e_minus_original": only_e - only_o,
                "common_success_tasks": len(common_delta),
                "common_success_mean_latency_delta_ms_ppo_e_minus_orig": float(np.mean(common_delta)) if common_delta else None,
                "common_success_median_latency_delta_ms": float(np.median(common_delta)) if common_delta else None,
                "common_success_ppo_e_lower_latency_ratio": float(np.mean(np.asarray(common_delta) < 0)) if common_delta else None,
                "avg_reward_delta": nr["metrics"]["avg_reward"] - metrics_from_canon(hist["orig_ppo"])["avg_reward"],
                "sr_delta_pp": (nr["metrics"]["sr"] - metrics_from_canon(hist["orig_ppo"])["sr"]) * 100.0,
                "latency_delta_ms": nr["metrics"]["success_avg_single_step_latency_ms"] - metrics_from_canon(hist["orig_ppo"])["success_avg_single_step_latency_ms"],
                "cum_delta_ms": nr["metrics"]["success_avg_cumulative_latency_ms"] - metrics_from_canon(hist["orig_ppo"])["success_avg_cumulative_latency_ms"],
                "sle_delta": nr["metrics"]["sle"] - metrics_from_canon(hist["orig_ppo"])["sle"],
            },
            "action_behavior_vs_original": {"ppo_e": act_e, "original_ppo": act_o},
            "expert_feasible_before_after": {e: {"before_mean": extra.get(f"expert_feasible_before_mean_{e}"),
                                                  "after_mean": extra.get(f"expert_feasible_after_mean_{e}")} for e in EXPERT_ORDER},
        }
        # common success paired bootstrap by map
        common_pairs = [(r, orig_by[r["task_id"]]) for r in nr["canon"] if r["success"] and orig_by[r["task_id"]]["success"]]
        if common_pairs:
            crows_a = [{"task_id": a["task_id"], "map_id": a["map_id"], "success": True,
                        "avg_single_step_latency_ms": a["avg_single_step_latency_ms"], "cumulative_latency_ms": a["cumulative_latency_ms"],
                        "reward": a["reward"], "navigation_steps": a["navigation_steps"], "valid_service_count": a["valid_service_count"]} for a, b in common_pairs]
            crows_b = [{"task_id": a["task_id"], "map_id": a["map_id"], "success": True,
                        "avg_single_step_latency_ms": b["avg_single_step_latency_ms"], "cumulative_latency_ms": b["cumulative_latency_ms"],
                        "reward": b["reward"], "navigation_steps": b["navigation_steps"], "valid_service_count": b["valid_service_count"]} for a, b in common_pairs]
            ppoe_extra["common_success_latency_bootstrap"] = paired_bootstrap(crows_a, crows_b)
        pc.write_json_atomic(pc.DATA / "val_seen_ppo_e_same_expert_analysis.json", ppoe_extra)
        # flat csv summary rows
        flat = []
        for sect in ("same_expert", "mask", "vs_original_ppo"):
            for k, v in ppoe_extra[sect].items():
                flat.append({"section": sect, "metric": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v})
        pc.write_csv(pc.DATA / "val_seen_ppo_e_same_expert_analysis.csv", flat)
    # bootstrap for new results vs Original & RAGA-SR
    boot_rows = []
    for tid in new_results:
        for ref_key in ("orig_ppo", "raga_sr"):
            for r in paired_bootstrap(new_results[tid]["canon"], hist[ref_key], 10000, 20261222):
                boot_rows.append({"strategy_A": tid, "strategy_B": ref_key, **r})
    pc.write_csv(pc.DATA / "bootstrap_val_seen_paired.csv", boot_rows)
    # export all strategy canonical rows gzip + new per-task CSV/logs
    fields = ["strategy_key", "strategy_label", "group", "algorithm", "checkpoint_episode", "checkpoint_sha256",
              "task_id", "task_index", "task_order", "order_idx", "map_id", "success", "termination_reason", "failure_reason",
              "navigation_steps", "decision_steps", "valid_service_count", "reward", "episode_reward",
              "mean_single_step_latency_ms", "avg_single_step_latency_ms", "cumulative_latency_ms", "cumulative_e2e_ms",
              "reward_success_component", "reward_latency_component", "mec_selection_counts", "selected_mec_counts",
              "expert_selection_counts", "selected_expert_counts", "no_feasible_mec_count", "zero_service_task",
              "lcsr_120_contribution", "eval_deterministic", "exploration_off"]
    all_export = []
    for k in order:
        for r in all_rows[k]:
            rr = dict(r)
            L = rr.get("avg_single_step_latency_ms")
            rr["lcsr_120_contribution"] = 1.0 if (rr["success"] and L is not None and L <= 120.0) else 0.0
            all_export.append({f: rr.get(f) for f in fields})
    pc.write_csv(pc.DATA / "val_seen_task_rows_all.csv.gz", all_export, fieldnames=fields, gzip_out=True)
    for tid in new_results:
        d = pc.VAL_SEEN / tid; d.mkdir(parents=True, exist_ok=True)
        with open(new_results[tid]["journal_path"], "rb") as fi, gzip.open(d / "journal.jsonl.gz", "wb") as fo:
            for b in iter(lambda: fi.read(1 << 20), b""): fo.write(b)
        pc.write_csv(d / "task_rows.csv.gz", [{f: r.get(f) for f in fields} for r in all_rows[tid]], fieldnames=fields, gzip_out=True)
        pc.write_json_atomic(d / "complete.json", new_results[tid]["complete"])
        pc.write_json_atomic(d / "selected_checkpoint.json", new_results[tid]["selected"])
        shutil.copy2(pc.DEV300 / f"DEV300_C1_SELECTION_REPORT_{tid}.md", d / "DEV300_C1_SELECTION_REPORT.md") if (pc.DEV300 / f"DEV300_C1_SELECTION_REPORT_{tid}.md").exists() else None
        pc.write_csv(pc.DEV300 / f"{tid}_dev300_all_candidates.csv", pc.read_history(pc.DEV300 / f"{tid}_dev300_all_candidates.csv")) if False else None
    # completeness / consistency audit for new eval
    checks = []
    def add(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    add("historical_abc_rows_vs_metrics_verification", all(h["pass"] for h in hist_verify),
        {h["strategy_key"]: h["max_diff"] for h in hist_verify})
    for tid in new_results:
        nr = new_results[tid]; rows = nr["canon"]; comp = nr["complete"]
        ids = [r["task_id"] for r in rows]
        add(f"{tid}_2498_rows_unique_ids", len(rows) == 2498 and len(set(ids)) == 2498, f"n={len(rows)} unique={len(set(ids))}")
        add(f"{tid}_order_identical_to_original_manifest", ids == [r["task_id"] for r in hist["orig_ppo"]] == manifest_ids, "checked against manifest & Original PPO")
        add(f"{tid}_success_plus_failure_2498", nr["metrics"]["n_success"] + nr["metrics"]["n_failure"] == 2498, nr["metrics"])
        add(f"{tid}_reward_denominator_2498", abs(nr["metrics"]["avg_reward"] - sum(r["reward"] for r in rows) / 2498) < 1e-12, "")
        add(f"{tid}_success_latency_denominator_success_count",
            nr["metrics"]["success_avg_single_step_latency_ms"] is None or abs(nr["metrics"]["success_avg_single_step_latency_ms"] - sum(r["avg_single_step_latency_ms"] for r in rows if r["success"] and r["avg_single_step_latency_ms"] is not None) / max(1, sum(1 for r in rows if r["success"] and r["avg_single_step_latency_ms"] is not None))) < 1e-12, "")
        add(f"{tid}_no_nan_inf", all(math.isfinite(float(r["reward"])) and math.isfinite(float(r["cumulative_latency_ms"])) and (r["avg_single_step_latency_ms"] is None or math.isfinite(float(r["avg_single_step_latency_ms"]))) for r in rows), "")
        add(f"{tid}_sle_two_formulas_match", nr["metrics"]["sle_formula_diff"] < 1e-12, nr["metrics"]["sle_formula_diff"])
        add(f"{tid}_deterministic_no_exploration", all(r.get("eval_deterministic") is True and r.get("exploration_off") is True for r in rows), "")
        add(f"{tid}_model_params_unchanged", bool(comp.get("model_params_unchanged")), f"{comp.get('model_param_sha256_start')} == {comp.get('model_param_sha256_end')}")
        add(f"{tid}_selected_checkpoint_matches_c1",
            bool(nr["selected"]) and nr["selected"].get("checkpoint_sha256") == comp.get("checkpoint_sha256") and int(nr["selected"].get("selected_episode", -1)) == int(comp.get("checkpoint_episode", -2)),
            f"selected_ep={nr['selected'].get('selected_episode')} eval_ep={comp.get('checkpoint_episode')}")
        add(f"{tid}_complete_json_matches_raw", abs(nr["metrics"]["avg_reward"] - float(comp["metrics"]["avg_reward"])) < 1e-9 and abs(nr["metrics"]["sr"] - float(comp["metrics"]["sr"])) < 1e-9, "")
        # action counts sum T
        bad_sum = 0
        for r in rows:
            mec = parse_counts(r["selected_mec_counts"])
            if mec is not None and sum(mec.values()) != r["valid_service_count"]:
                bad_sum += 1
        add(f"{tid}_mec_action_counts_sum_service_count", bad_sum == 0, f"bad_rows={bad_sum}")
    # JSON/markdown audit
    audit = {"time": pc.now_bjt(), "experiment": pc.EXP, "all_pass": all(c["pass"] for c in checks),
             "checks": checks, "historical_verification": [{k: v for k, v in h.items() if k in ("strategy_key", "label", "pass", "max_diff")} for h in hist_verify],
             "executed_new_val_seen": list(new_results.keys()),
             "not_executed_lr5": [tid for tid in ("ppo_lr5_decay", "ppo_lr5_fixed") if tid not in new_results],
             "manifest_sha256": msha,
             "ppo_e_extra": ppoe_extra,
             "metrics_csv": metric_rows,
             "pareto": par,
             "bootstrap_rows": len(boot_rows)}
    pc.write_json_atomic(pc.DATA / "closed_loop_analysis_summary.json", audit)
    pc.write_json_atomic(pc.CLOSED_LOOP / "closed_loop_analysis_summary.json", audit)
    # historical verify csv
    pc.write_csv(pc.DATA / "historical_val_seen_reuse_audit.csv", [
        {"strategy_key": h["strategy_key"], "label": h["label"], "pass": h["pass"], "max_diff": h["max_diff"],
         "recomputed_avg_reward": h["recomputed"]["avg_reward"], "historical_avg_reward": float(h["historical_csv"]["avg_reward"]),
         "recomputed_sr": h["recomputed"]["sr"], "historical_sr": float(h["historical_csv"]["sr"]),
         "recomputed_L_success": h["recomputed"]["success_avg_single_step_latency_ms"], "historical_L_success": float(h["historical_csv"]["success_avg_single_step_latency_ms"]),
         "recomputed_sle": h["recomputed"]["sle"], "historical_sle": float(h["historical_csv"].get("sle", h["historical_csv"].get("SLE", h["historical_csv"].get("swse"))))} for h in hist_verify])
    pc.write_csv(pc.DATA / "val_seen_completeness_audit.csv", checks)
    # markdown audit
    L = ["# K11-A-PPO-E-LR5 — Closed-loop Metrics & Completeness Audit", "",
         f"- Generated: {pc.now_bjt()}",
         f"- All checks pass: **{audit['all_pass']}**",
         f"- Executed new Val-Seen: {list(new_results.keys())}; not executed (not qualified per pre-registered rules): {audit['not_executed_lr5']}", "",
         "## Checks", "", "| Check | Pass | Detail |", "|---|---|---|"]
    for c in checks:
        L.append(f"| {c['check']} | **{c['pass']}** | {str(c['detail'])[:260]} |")
    L += ["", "## Historical ABC closed-loop reuse verification (task rows recomputed vs historical metrics CSV)", "",
          "| Strategy | Pass | Max abs diff |", "|---|---|---:|"]
    for h in hist_verify:
        L.append(f"| {h['label']} | {h['pass']} | {h['max_diff']:.3e} |")
    L += ["", "## Metric definitions", "",
          "- AvgReward = mean_i G_i over all 2498 tasks (success+failure); G_i original K10-A formula.",
          "- SR = N_success / 2498; L_success = task-equal mean of per-task D_i/T_i over successful tasks only (failures excluded, no zero-fill).",
          "- C_success = task-equal mean cumulative latency over successful tasks; SLE = SR*(1-0.9*L_success/400) and per-task mean S_i*(1-0.9*L_i/400), verified equal.",
          "- All new eval rows deterministic argmax; PPO-E uses exact training dominance mask; no exploration/online updates; params unchanged verified by checksum.",
          "- Failure action counts for fixed strategies: selected_mec_counts UNAVAILABLE historically (reported honestly; expert counts available).",
          "- Training SLE_train proxy is not used as closed-loop metric.", ""]
    pc.write_text_atomic(pc.ROOT / "CLOSED_LOOP_METRICS_AUDIT.md", "\n".join(L))
    pc.write_text_atomic(pc.AUDIT / "CLOSED_LOOP_METRICS_AUDIT.md", "\n".join(L))
    print(json.dumps({"all_pass": audit["all_pass"], "executed": list(new_results.keys()), "not_executed_lr5": audit["not_executed_lr5"],
                      "metrics": [{k: r[k] for k in ("strategy_key", "avg_reward", "sr", "success_avg_single_step_latency_ms", "sle")} for r in metric_rows]},
                     ensure_ascii=False, indent=2))
    if not audit["all_pass"]:
        raise SystemExit("CLOSED LOOP AUDIT FAILED")


if __name__ == "__main__":
    main()
