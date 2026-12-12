#!/usr/bin/env python3
"""P9-I1 merge: shard summaries, paired reference-vs-oracle analysis, I1 report.

Reads /data/citynav_mec/runs/p9_i/<ref>/<mode>/shard*/{journal,steps}.jsonl.gz,
writes comparison JSON/Markdown into p9_i/i1_action_consistent_oracle/comparison.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
sys.path.insert(0, str(HERE))

import oracle_common as oc                             # noqa: E402
import eval_p9g_revised as ev                          # noqa: E402

RUNS = Path("/data/citynav_mec/runs/p9_i")
HIST = Path("/data/citynav_mec/runs/p9g_eval_2498/summary_table.json")
OUT = P9I / "i1_action_consistent_oracle/comparison"
REFS = ("weighted05", "max_quality")
ACTIONS = ("stop", "forward", "turn_left", "turn_right")


def load_journal(ref, mode):
    rows = []
    for shard in (0, 1, 2, 3):
        p = RUNS / ref / mode / f"shard{shard}/journal.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    ids = [r["episode_id"] for r in rows]
    dup = len(ids) - len(set(ids))
    return rows, dup


def load_steps(ref, mode):
    for shard in (0, 1, 2, 3):
        p = RUNS / ref / mode / f"shard{shard}/steps.jsonl.gz"
        if not p.exists():
            continue
        with gzip.open(p, "rt") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def oracle_aggregate(rows):
    ep = [r for r in rows if r.get("n_steps_logged")]
    n_steps = sum(int(r["n_steps_logged"]) for r in ep)
    dref = float(sum(r["d_ref_sum_ms"] for r in ep))
    dor = float(sum(r["d_or_sum_ms"] for r in ep))
    return {
        "n_episodes": len(ep), "n_steps": n_steps,
        "d_ref_sum_ms": dref, "d_or_sum_ms": dor,
        "delta_d_ms": dref - dor,
        "savings_ratio": (dref - dor) / dref if dref else None,
        "mean_saved_ms_per_step": (dref - dor) / max(n_steps, 1),
        "switched_node": int(sum(r["n_switched_node"] for r in ep)),
        "switch_node_rate": (sum(r["n_switched_node"] for r in ep)
                             / max(n_steps, 1)),
        "switched_type": int(sum(r["n_switched_type"] for r in ep)),
        "switch_type_rate": (sum(r["n_switched_type"] for r in ep)
                             / max(n_steps, 1)),
        "mean_consistent_nodes": float(np.mean(
            [r["mean_consistent_nodes"] for r in ep
             if r.get("mean_consistent_nodes") is not None])),
        "total_expert_forwards": int(sum(r["total_expert_forwards"] for r in ep)),
        "extra_expert_forwards": int(sum(r["extra_expert_forwards"] for r in ep)),
        "ref_expert_gflops": float(sum(r.get("ref_expert_gflops", 0.0)
                                       for r in ep)),
        "queried_expert_gflops": float(sum(r.get("queried_expert_gflops", 0.0)
                                           for r in ep)),
        "ref_expert_selection": {k: int(sum(
            r["ref_expert_selection"].get(k, 0) for r in ep)) for k in oc.KEYS},
        "or_expert_selection": {k: int(sum(
            r["or_expert_selection"].get(k, 0) for r in ep)) for k in oc.KEYS},
        "wall_seconds": float(sum(r.get("wall_seconds", 0.0) for r in ep)),
    }


def paired(ref_rows, or_rows):
    """Task-level pairing; ref_rows from replay, or_rows from closed."""
    a = {r["episode_id"]: r for r in ref_rows}
    b = {r["episode_id"]: r for r in or_rows}
    ids = sorted(a.keys() & b.keys())
    d_ref = np.asarray([a[i]["d_sum_ms"] for i in ids], float)
    d_or = np.asarray([b[i]["d_sum_ms"] for i in ids], float)
    s_ref = np.asarray([bool(a[i]["success"]) for i in ids])
    s_or = np.asarray([bool(b[i]["success"]) for i in ids])
    delta = d_ref - d_or
    # bootstrap 95% CI of mean per-task E2E saving
    rng = np.random.default_rng(20261212)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(ids), len(ids))
        boots.append(float(delta[idx].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # McNemar discordant pairs
    b01 = int(np.sum(s_ref & ~s_or))   # ref success, oracle fail
    b10 = int(np.sum(~s_ref & s_or))   # ref fail, oracle success
    nd = b01 + b10
    if nd == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        tail = sum(math.comb(nd, i) for i in range(0, k + 1)) / (2 ** nd)
        p = min(1.0, 2.0 * tail)
    steps_ref = np.asarray([a[i]["steps"] for i in ids], float)
    steps_or = np.asarray([b[i]["steps"] for i in ids], float)
    spl_ref = np.asarray([a[i]["spl"] for i in ids], float)
    spl_or = np.asarray([b[i]["spl"] for i in ids], float)
    traj_eq = int(sum(a[i]["traj_hash"] == b[i]["traj_hash"] for i in ids))
    return {
        "n_paired": len(ids),
        "delta_e2e_mean_ms": float(delta.mean()),
        "delta_e2e_ci95": [float(lo), float(hi)],
        "delta_e2e_pct": float(100 * delta.sum() / d_ref.sum()) if d_ref.sum() else None,
        "sr_ref": float(s_ref.mean()), "sr_oracle": float(s_or.mean()),
        "delta_sr_pp": float(100 * (s_or.mean() - s_ref.mean())),
        "mcnemar_ref_success_oracle_fail": b01,
        "mcnemar_ref_fail_oracle_success": b10,
        "mcnemar_p": p,
        "delta_steps_mean": float((steps_or - steps_ref).mean()),
        "delta_spl": float((spl_or - spl_ref).mean()),
        "traj_hash_equal": traj_eq,
        "traj_equal_rate": traj_eq / max(len(ids), 1),
    }


def step_stats(ref):
    """Step-level distributions for one reference (replay + closed merged)."""
    buckets = defaultdict(list)          # saved_ms lists
    mat = Counter()
    cons_hist = Counter()
    cons_type_hist = Counter()
    action_saved = defaultdict(list)
    phase_saved = defaultdict(list)
    ref_type_saved = defaultdict(list)
    diverge_saved = {"unanimous": [], "divergent": []}
    success_saved = {"success": [], "failure": []}
    ids_success = {}
    for r in load_journal(ref, "replay")[0]:
        ids_success[r["episode_id"]] = bool(r["success"])
    n = 0
    for ref_mode in ("replay",):        # step-level stats from replay only
        for s in load_steps(ref, ref_mode):
            if "or_node" not in s:
                continue
            n += 1
            saved = float(s["ref_d_ms"]) - float(s["or_d_ms"])
            buckets["saved"].append(saved)
            mat[(s["ref_type"], s["or_type"])] += 1
            cons_hist[int(s["n_consistent_nodes"])] += 1
            cons_type_hist[int(s["n_consistent_types"])] += 1
            action_saved[ACTIONS[int(s["ref_action"])]].append(saved)
            phase_saved[int(min(4, 5 * s["step"] / 200))].append(saved)
            ref_type_saved[s["ref_type"]].append(saved)
            acts = s.get("expert_actions") or {}
            nd = len(set(acts.values())) if acts else 1
            (diverge_saved["unanimous"] if nd == 1 else
             diverge_saved["divergent"]).append(saved)
            ok = ids_success.get(s["episode_id"])
            if ok is not None:
                (success_saved["success"] if ok else
                 success_saved["failure"]).append(saved)
    out = {"n_steps": n}
    for k, v in buckets.items():
        arr = np.asarray(v, float)
        out[k] = {"mean": float(arr.mean()), "p50": float(np.percentile(arr, 50)),
                  "p90": float(np.percentile(arr, 90)),
                  "p95": float(np.percentile(arr, 95)),
                  "max": float(arr.max()),
                  "frac_positive": float((arr > 0).mean()),
                  "frac_gt_10ms": float((arr > 10).mean()),
                  "frac_gt_50ms": float((arr > 50).mean())}
    out["replacement_matrix"] = {f"{a}|{b}": c for (a, b), c in mat.items()}
    out["consistent_nodes_hist"] = {str(k): v for k, v in sorted(cons_hist.items())}
    out["consistent_types_hist"] = {str(k): v for k, v in sorted(cons_type_hist.items())}
    out["saved_by_ref_action"] = {k: {"n": len(v), "mean": float(np.mean(v))}
                                  for k, v in action_saved.items()}
    out["saved_by_phase_quintile"] = {str(k): {"n": len(v), "mean": float(np.mean(v))}
                                      for k, v in phase_saved.items()}
    out["saved_by_ref_expert"] = {k: {"n": len(v), "mean": float(np.mean(v))}
                                  for k, v in ref_type_saved.items()}
    out["saved_unanimous_vs_divergent"] = {
        k: {"n": len(v), "mean": float(np.mean(v)) if v else None}
        for k, v in diverge_saved.items()}
    out["saved_success_vs_failure"] = {
        k: {"n": len(v), "mean": float(np.mean(v)) if v else None}
        for k, v in success_saved.items()}
    return out


def pareto_front(methods):
    front = []
    for m in methods:
        dominated = any((o["sr"] >= m["sr"] and o["d_sum_ms"] <= m["d_sum_ms"]
                         and (o["sr"] > m["sr"] or o["d_sum_ms"] < m["d_sum_ms"]))
                        for o in methods if o is not m)
        if not dominated:
            front.append(m["method"])
    return front


def fmt(v, nd=1, pct=False):
    if v is None:
        return "-"
    return f"{100*v:.{nd}f}%" if pct else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="weighted05,max_quality")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    refs = tuple(args.refs.split(","))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    hist = {r["method"]: r for r in json.loads(HIST.read_text())}
    result = {"refs": {}, "historical": hist}
    for ref in refs:
        rep, dup_r = load_journal(ref, "replay")
        clo, dup_c = load_journal(ref, "closed")
        if not rep or not clo:
            print(f"{ref}: replay={len(rep)} closed={len(clo)} (incomplete)")
            continue
        result["refs"][ref] = {
            "replay": {"n": len(rep), "dups": dup_r,
                       **oc.episode_summary(rep),
                       "oracle": oracle_aggregate(rep),
                       "max_abs_d_sum_minus_d_ref": float(max(
                           abs(r["d_sum_ms"] - r["d_ref_sum_ms"]) for r in rep))},
            "closed": {"n": len(clo), "dups": dup_c,
                       **oc.episode_summary(clo),
                       "oracle": oracle_aggregate(clo),
                       "max_abs_d_sum_minus_d_or": float(max(
                           abs(r["d_sum_ms"] - r["d_or_sum_ms"]) for r in clo))},
            "paired_closed_vs_replay": paired(rep, clo),
            "steps": step_stats(ref),
        }
        print(f"{ref}: paired {result['refs'][ref]['paired_closed_vs_replay']}")
    (out / "oracle_analysis.json").write_text(json.dumps(result, indent=1) + "\n")

    # comparison table
    methods = []
    for name in ("min_latency", "weighted05", "max_quality",
                 "DQN", "SAC", "PPO", "TD3", "DDPG"):
        key = {"DQN": "dqn", "SAC": "sac", "PPO": "ppo",
               "TD3": "td3", "DDPG": "ddpg"}.get(name, name)
        if key in hist:
            h = hist[key]
            methods.append({"method": name, "sr": h["sr"], "spl": h["spl"],
                            "d_sum_ms": h["d_sum_ms"],
                            "latency_regret_mean": h["latency_regret_mean"],
                            "mean_reward": h["mean_reward"]})
    for ref in refs:
        if ref not in result["refs"]:
            continue
        r = result["refs"][ref]
        methods.append({"method": f"{ref}-Oracle",
                        "sr": r["closed"]["sr"], "spl": r["closed"]["spl"],
                        "d_sum_ms": r["closed"]["d_sum_ms"],
                        "latency_regret_mean": r["closed"]["latency_regret_mean"],
                        "mean_reward": r["closed"]["mean_reward"]})
    front = pareto_front(methods)
    result["methods"] = methods
    result["pareto_front"] = front
    lines = ["| 策略 | SR | SPL | 累积E2E (ms) | Regret (ms) | G_eval |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in methods:
        tag = " *" if m["method"] in front else ""
        lines.append(f"| {m['method']}{tag} | {100*m['sr']:.2f}% | "
                     f"{100*m['spl']:.2f}% | {m['d_sum_ms']:.0f} | "
                     f"{m['latency_regret_mean']:.2f} | {m['mean_reward']:.4f} |")
    table = "\n".join(lines) + "\n\n* = empirical SR-E2E Pareto front\n"
    (out / "comparison_table.md").write_text(table)

    # paired table
    plines = ["| Oracle | n | SR ref→oracle | ΔSR (pp) | E2E ref→oracle | ΔE2E (95% CI) | ΔE2E% | Regret ref→oracle | 轨迹一致率 | McNemar p |",
              "|---|---:|---|---:|---|---:|---:|---|---:|---:|"]
    for ref in refs:
        if ref not in result["refs"]:
            continue
        r = result["refs"][ref]
        p = r["paired_closed_vs_replay"]
        rep, clo = r["replay"], r["closed"]
        plines.append(
            f"| {ref}-Oracle | {p['n_paired']} | {100*p['sr_ref']:.2f}%→"
            f"{100*p['sr_oracle']:.2f}% | {p['delta_sr_pp']:+.2f} | "
            f"{rep['d_sum_ms']:.0f}→{clo['d_sum_ms']:.0f} | "
            f"{p['delta_e2e_mean_ms']:.0f} ms [{p['delta_e2e_ci95'][0]:.0f}, "
            f"{p['delta_e2e_ci95'][1]:.0f}] | {p['delta_e2e_pct']:.2f}% | "
            f"{rep['latency_regret_mean']:.1f}→{clo['latency_regret_mean']:.1f} | "
            f"{p['traj_equal_rate']*100:.1f}% | {p['mcnemar_p']:.3g} |")
    (out / "paired_table.md").write_text("\n".join(plines) + "\n")
    result["table_md"] = table
    result["paired_md"] = "\n".join(plines) + "\n"
    (out / "oracle_analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    print(table)
    print(result["paired_md"])
    print("pareto:", front)


if __name__ == "__main__":
    main()
