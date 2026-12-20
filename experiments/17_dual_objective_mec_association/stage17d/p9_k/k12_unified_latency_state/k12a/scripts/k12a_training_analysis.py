#!/usr/bin/env python3
"""K12-A training analyses: M100 curves and convergence statistics for K10-A, K11-A, K12-A."""
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import Counter, deque
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"
ALGOS = k12.ALGOS
EXPERT_ORDER = k12.EXPERT_ORDER
EXP_HISTORY = {
    "K10-A": {a: Path(f"/data/citynav_mec/runs/p9_k/k10/K10-A/D_{a}/history.jsonl") for a in ALGOS},
    "K11-A": {
        "dqn": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/history.jsonl"),
        "ddpg": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/history.jsonl"),
        "ppo": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/history.jsonl"),
        "sac": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/history.jsonl"),
        "td3": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/history.jsonl"),
    },
    "K12-A": {a: k12.SERVER_RUN_ROOT / f"D_{a}" / "history.jsonl" for a in ALGOS},
}


def iter_hist(path):
    if not Path(path).exists(): return
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: yield json.loads(ln)
            except Exception: continue


def compute_curve(rows):
    rw = deque(maxlen=100); sr = deque(maxlen=100); lat = deque(maxlen=100)
    out = []
    for r in rows:
        ep = int(r["episode"])
        rew = float(r.get("actual_episode_reward", r.get("episode_reward")))
        succ = bool(r.get("success")); S = 1.0 if succ else 0.0
        L = r.get("avg_single_step_latency_ms")
        rw.append(rew); sr.append(S)
        if succ and L is not None and math.isfinite(float(L)): lat.append(float(L))
        # success-task M100 = sum(S_i*L_i)/sum(S_i) over last100; failures contribute 0/0
        lat100 = (sum(lat) / len(lat)) if lat else None
        out.append({"episode": ep, "reward_m100": float(sum(rw) / len(rw)),
                    "sr_m100": float(sum(sr) / len(sr)),
                    "latency_m100_ms": lat100, "reward": rew, "success": int(succ),
                    "avg_single_step_latency_ms": (float(L) if L is not None else None)})
    return out


def concentration_last_n(rows, n=100):
    sub = rows[-n:]
    nc = np.zeros(10, np.int64); ex = Counter()
    for r in sub:
        ms = r.get("node_selection_counts") or r.get("model_selection")
        if isinstance(ms, list) and len(ms) == 10:
            nc += np.asarray(ms, np.int64)
        es = r.get("expert_selection_counts") or r.get("expert_selection")
        if isinstance(es, dict):
            for k, v in es.items(): ex[k] += int(v)
    tot = int(nc.sum()); shares = nc / tot if tot else np.zeros(10)
    nz = shares[shares > 0]
    H = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
    Hn = H / math.log(10.0) if len(nz) else 0.0
    top = np.sort(shares)[::-1]
    ex_tot = sum(ex.values()) or 1
    return {"node_selection_counts_last100": nc.tolist(), "node_selection_shares_last100": {f"G{i+1}": float(shares[i]) for i in range(10)},
            "expert_selection_shares_last100": {k: float(v / ex_tot) for k, v in ex.items()},
            "used_nodes_last100": int((nc > 0).sum()), "used_experts_last100": int(sum(1 for v in ex.values() if v > 0)),
            "top1_share_last100": float(top[0]) if tot else None, "top2_share_last100": float(top[:2].sum()) if tot else None,
            "top4_share_last100": float(top[:4].sum()) if tot else None,
            "entropy_H_last100": H, "entropy_norm_last100": Hn,
            "effective_actions_last100": float(math.exp(H)) if len(nz) else 0.0, "HHI_last100": float((shares ** 2).sum())}


def agg_window(rows, n0, n1=None):
    sub = rows if n1 is None else rows[n0:n1]
    if not sub: return {"n": 0}
    succ = [r for r in sub if r.get("success")]
    lats = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    return {"n": len(sub),
            "avg_reward": float(np.mean([float(r.get("actual_episode_reward", r.get("episode_reward"))) for r in sub])),
            "sr": float(len(succ) / len(sub)),
            "success_avg_single_step_latency_ms": (float(np.mean(lats)) if lats else None),
            "success_count": len(succ),
            "reward_std": float(np.std([float(r.get("actual_episode_reward", r.get("episode_reward"))) for r in sub]))}


def algo_stats(exp, algo, rows, curve):
    first500 = agg_window(rows, 0, 500); last500 = agg_window(rows, -500); last1000 = agg_window(rows, -1000)
    last500_curve = curve[-500:]; last1000_curve = curve[-1000:]
    m100_500 = [c["reward_m100"] for c in last500_curve]
    sr100_500 = [c["sr_m100"] for c in last500_curve]
    m100_1000 = [c["reward_m100"] for c in last1000_curve]
    # first500 success latency
    first_succ = [r for r in rows[:500] if r.get("success")]
    f_lats = [float(r["avg_single_step_latency_ms"]) for r in first_succ if r.get("avg_single_step_latency_ms") is not None]
    # final diagnostics last100
    sub = rows[-100:]
    comp = sum(int(r.get("same_expert_comparable_steps", 0) or 0) for r in sub)
    minsel = sum(int(r.get("same_expert_min_latency_selections", 0) or 0) for r in sub)
    regsum = sum(float(r.get("same_expert_regret_sum", 0.0) or 0.0) for r in sub)
    idmax = max([float(r.get("state_latency_identity_max_error", 0.0) or 0.0) for r in sub] + [0.0])
    idmean_vals = [float(r["state_latency_identity_mean_error"]) for r in sub if r.get("state_latency_identity_mean_error") is not None]
    minexp = sum(int(r.get("state_latency_anomaly_steps", 0) or 0) for r in sub)
    conc = concentration_last_n(rows, 100)
    d = {"experiment": exp, "algorithm": algo, "episodes": len(rows),
         "first500_avg_reward": first500.get("avg_reward"), "last500_avg_reward": last500.get("avg_reward"),
         "last1000_avg_reward": last1000.get("avg_reward"),
         "reward_improvement_abs": (last500.get("avg_reward") - first500.get("avg_reward")) if first500.get("n") and last500.get("n") else None,
         "reward_improvement_rel": ((last500.get("avg_reward") - first500.get("avg_reward")) / abs(first500.get("avg_reward"))
                                    if first500.get("avg_reward") else None),
         "reward_improvement_abs_1000": ((last1000.get("avg_reward") - first500.get("avg_reward")) if last1000.get("n") and first500.get("n") else None),
         "last500_raw_reward_std": last500.get("reward_std"),
         "last500_m100_reward_std": float(np.std(m100_500)) if m100_500 else None,
         "last1000_m100_reward_std": float(np.std(m100_1000)) if m100_1000 else None,
         "first500_sr": first500.get("sr"), "last500_sr": last500.get("sr"), "last1000_sr": last1000.get("sr"),
         "sr_improvement": (last500.get("sr") - first500.get("sr")) if first500.get("n") and last500.get("n") else None,
         "last500_m100_sr_std": float(np.std(sr100_500)) if sr100_500 else None,
         "first500_success_latency_ms": (float(np.mean(f_lats)) if f_lats else None),
         "last500_success_latency_ms": last500.get("success_avg_single_step_latency_ms"),
         "last1000_success_latency_ms": last1000.get("success_avg_single_step_latency_ms"),
         "latency_improvement_ms": ((last500.get("success_avg_single_step_latency_ms") - float(np.mean(f_lats)))
                                    if f_lats and last500.get("success_avg_single_step_latency_ms") is not None else None),
         "last500_success_count": last500.get("success_count"), "last1000_success_count": last1000.get("success_count"),
         "last100_same_expert_comparable_steps": comp, "last100_same_expert_min_selections": minsel,
         "last100_same_expert_min_selection_rate": (minsel / comp if comp else None),
         "last100_same_expert_regret_sum_ms": regsum,
         "last100_same_expert_regret_mean_ms": (regsum / comp if comp else None),
         "last100_state_latency_identity_max_error_ms": idmax,
         "last100_state_latency_identity_mean_error_ms": (float(np.mean(idmean_vals)) if idmean_vals else None),
         "last100_state_latency_anomaly_steps": int(minexp),
         **conc}
    return d


def compute_all(allow_partial=False):
    curves = []; stats = []; exp_summary = {}
    for exp in ["K10-A", "K11-A", "K12-A"]:
        exp_summary[exp] = {}
        algo_rows = {}
        for a in ALGOS:
            p = EXP_HISTORY[exp][a]
            rows = list(iter_hist(p))
            if exp == "K12-A":
                if len(rows) < 5000 and not allow_partial:
                    raise RuntimeError(f"K12-A {a} history incomplete: {len(rows)}/5000")
                # dedupe episodes and sort (should be contiguous 1..N)
                rows = sorted({int(r["episode"]): r for r in rows}.values(), key=lambda r: int(r["episode"]))
            if not rows:
                if allow_partial: continue
                raise RuntimeError(f"missing history {p}")
            curve = compute_curve(rows)
            for ci, c in enumerate(curve):
                curves.append({"experiment": exp, "algorithm": a, "episode": c["episode"],
                               "reward_m100": c["reward_m100"], "sr_m100": c["sr_m100"],
                               "latency_m100_ms": ("" if c["latency_m100_ms"] is None else c["latency_m100_ms"])})
            st = algo_stats(exp, a, rows, curve)
            stats.append(st); exp_summary[exp][a] = st; algo_rows[a] = rows
        # after algorithms: distinction metrics from last1000 avg reward
        avail = [a for a in ALGOS if a in exp_summary[exp]]
        if len(avail) >= 2:
            means = {a: exp_summary[exp][a]["last1000_avg_reward"] for a in avail}
            vals = list(means.values())
            pairwise = [abs(vals[i] - vals[j]) for i in range(len(vals)) for j in range(i + 1, len(vals))]
            exp_summary[exp]["_distinction"] = {
                "algorithms": avail, "last1000_reward_means": means,
                "last1000_reward_max_minus_min": float(max(vals) - min(vals)),
                "last1000_reward_mean_pairwise_abs_diff": float(np.mean(pairwise)),
                "mean_within_algorithm_last1000_m100_std": float(np.mean([exp_summary[exp][a]["last1000_m100_reward_std"] for a in avail if exp_summary[exp][a]["last1000_m100_reward_std"] is not None])),
                "max_within_algorithm_last1000_m100_std": float(np.max([exp_summary[exp][a]["last1000_m100_reward_std"] for a in avail if exp_summary[exp][a]["last1000_m100_reward_std"] is not None])),
            }
    return curves, stats, exp_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out-prefix", default="k12a_training")
    args = ap.parse_args()
    curves, stats, exp_summary = compute_all(args.allow_partial)
    prefix = args.out_prefix
    cp = DATA / f"{prefix}_m100_curves.csv"
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "algorithm", "episode", "reward_m100", "sr_m100", "latency_m100_ms"])
        w.writeheader(); w.writerows(curves)
    sp = ROOT / ("K12A_TRAINING_STATS.csv" if prefix == "k12a_training" else f"K12A_TRAINING_SNAPSHOT.csv")
    keys = list(stats[0].keys())
    with open(sp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for s in stats:
            w.writerow({k: ("{:.10g}".format(v) if isinstance(v, float) else v) for k, v in s.items()})
    jp = DATA / f"{prefix}_stats.json"
    k12.atomic_json(jp, {"generated_at": k12.now_bjt(), "allow_partial": args.allow_partial,
                         "experiments": exp_summary, "n_stats_rows": len(stats),
                         "definitions": {"m100_reward": "mean actual_episode_reward over last <=100 episodes",
                                         "m100_sr": "success fraction over last <=100 episodes",
                                         "m100_success_latency_ms": "sum(S_i*L_i)/sum(S_i) over last <=100 episodes; empty -> NaN/None"}})
    # print compact
    for exp in ["K10-A", "K11-A", "K12-A"]:
        print("==", exp)
        for a in ALGOS:
            s = exp_summary[exp].get(a)
            if s and s.get("episodes"):
                print(a, s["episodes"], "last1000R", round(s["last1000_avg_reward"], 4) if s["last1000_avg_reward"] is not None else None,
                      "last500R", round(s["last500_avg_reward"], 4) if s["last500_avg_reward"] is not None else None,
                      "last500SR", round(s["last500_sr"], 3) if s["last500_sr"] is not None else None,
                      "last500L", round(s["last500_success_latency_ms"], 1) if s["last500_success_latency_ms"] is not None else None,
                      "m100std", round(s["last1000_m100_reward_std"], 4) if s["last1000_m100_reward_std"] is not None else None,
                      "top4", round(s["top4_share_last100"], 3) if s["top4_share_last100"] is not None else None)
        if "_distinction" in exp_summary[exp]: print("  distinction", exp_summary[exp]["_distinction"])
    print("written", cp, sp, jp)


if __name__ == "__main__":
    main()
