#!/usr/bin/env python3
"""K12-B training analyses: corrected M100 curves (episode window W_e=[max(1,e-99),e]),
correct first500/last500/last1000 slicing, per-episode required fields (all 5000 rows readable),
action/expert concentration and learning statistics."""
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import Counter, deque
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12b_common as kb
ROOT = kb.K12B_ROOT; DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
ALGOS = kb.ALGOS; EXPERT_ORDER = kb.EXPERT_ORDER


def iter_hist(path):
    if not Path(path).exists(): return
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: yield json.loads(ln)
            except Exception: continue


def load_rows(algo, allow_partial=False):
    p = kb.SERVER_RUN_ROOT / f"D_{algo}" / "history.jsonl"
    rows = list(iter_hist(p))
    if not rows: raise RuntimeError(f"missing K12-B history {p}")
    if len(rows) < 5000 and not allow_partial:
        raise RuntimeError(f"K12-B {algo} history incomplete {len(rows)}/5000")
    d = {}
    for r in rows:
        ep = int(r["episode"])
        if ep in d: raise RuntimeError(f"duplicate episode {ep} in {p}")
        d[ep] = r
    rows = [d[k] for k in sorted(d)]
    if not allow_partial and [int(r["episode"]) for r in rows] != list(range(1, 5001)):
        raise RuntimeError(f"K12-B {algo} episodes not contiguous 1..5000")
    return rows


def compute_curve(rows):
    """M100 over last <=100 EPISODES W_e=[max(1,e-99), e].
    reward_m100 = mean episode reward in W_e;
    sr_m100 = mean success in W_e;
    latency_m100_ms = sum_{i in W_e, S_i=1} L_i / sum_{i in W_e} S_i (None/NaN if no success in W_e).
    L_i = avg_single_step_latency_ms (per-task D_i/T_i), NOT total D/total T."""
    win = deque(maxlen=100)  # (reward, S, L or None)
    out = []
    for r in rows:
        ep = int(r["episode"])
        rew = float(r.get("actual_episode_reward", r.get("episode_reward")))
        succ = bool(r.get("success")); S = 1.0 if succ else 0.0
        L = r.get("avg_single_step_latency_ms")
        L = float(L) if (succ and L is not None and math.isfinite(float(L))) else None
        win.append((rew, S, L))
        w = list(win)
        n = len(w)
        rew100 = sum(x[0] for x in w) / n
        sr100 = sum(x[1] for x in w) / n
        denom = sum(x[1] for x in w)
        lat100 = (sum(x[2] for x in w if x[1] > 0.5 and x[2] is not None) / denom) if denom > 0 and all(x[2] is not None for x in w if x[1] > 0.5) else None
        out.append({"episode": ep, "reward_m100": float(rew100), "sr_m100": float(sr100),
                    "latency_m100_ms": lat100, "window_len": n,
                    "window_start": max(1, ep - 99), "window_end": ep,
                    "window_success_count": int(denom), "reward": rew, "success": int(succ),
                    "avg_single_step_latency_ms": (float(L) if L is not None else None)})
    return out


def agg_window(rows, n0=None, n1=None, label=""):
    sub = rows if n0 is None else rows[n0:n1]
    if not sub: return {"n": 0, "window": label}
    succ = [r for r in sub if bool(r.get("success"))]
    lats = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    rews = [float(r.get("actual_episode_reward", r.get("episode_reward"))) for r in sub]
    # correct success-task-weighted single-step latency: sum(S_i*L_i)/sum(S_i) = mean over success tasks of L_i
    lat_w = (float(sum(lats) / len(succ)) if succ and len(lats) == len(succ) else (float(np.mean(lats)) if lats else None))
    cum = [float(r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms"))) for r in succ if r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms")) is not None]
    return {"n": len(sub), "window": label,
            "avg_reward": float(np.mean(rews)), "reward_std": float(np.std(rews)),
            "sr": float(len(succ) / len(sub)), "success_count": len(succ), "failure_count": len(sub) - len(succ),
            "success_avg_single_step_latency_ms": lat_w,
            "success_avg_cumulative_latency_ms": (float(np.mean(cum)) if cum else None),
            "zero_service_count": int(sum(1 for r in sub if bool(r.get("zero_service_task"))))}


def summarize_concentration(rows, n=100):
    sub = rows[-n:]
    ex = np.zeros(5, np.int64); ex_feas = np.zeros(5, np.int64); mec = np.zeros(10, np.int64); mec_feas = np.zeros(10, np.int64)
    all5_steps = 0; all5_sel = np.zeros(5, np.int64)
    comp = 0; minsel = 0; slower = 0; regsum = 0.0; regret_max = 0.0
    idmax = 0.0; idmean = []; anom = 0; map_bad = 0; infeas_bad = 0
    rew_m100 = []; sr_m100 = []; exp_params = {}
    for r in sub:
        ec = r.get("expert_action_counts_list") or []
        if len(ec) == 5: ex += np.asarray(ec, np.int64)
        ef = r.get("expert_feasible_step_counts_list") or []
        if len(ef) == 5: ex_feas += np.asarray(ef, np.int64)
        ms = r.get("executed_mec_counts") or []
        if len(ms) == 10: mec += np.asarray(ms, np.int64)
        mf = r.get("mec_feasible_step_counts") or []
        if len(mf) == 10: mec_feas += np.asarray(mf, np.int64)
        a5 = int(r.get("all5_feasible_steps", 0) or 0); all5_steps += a5
        a5c = r.get("all5_expert_action_counts_list") or []
        if len(a5c) == 5: all5_sel += np.asarray(a5c, np.int64)
        comp += int(r.get("same_expert_comparable_steps", 0) or 0)
        minsel += int(r.get("same_expert_min_latency_selections", 0) or 0)
        slower += int(r.get("same_expert_slower_selections", 0) or 0)
        regsum += float(r.get("same_expert_regret_sum", 0.0) or 0.0)
        regret_max = max(regret_max, float(r.get("same_expert_regret_max", 0.0) or 0.0))
        idmax = max(idmax, float(r.get("state_latency_identity_max_error", 0.0) or 0.0))
        if r.get("state_latency_identity_mean_error") is not None: idmean.append(float(r["state_latency_identity_mean_error"]))
        anom += int(r.get("state_latency_anomaly_steps", 0) or 0)
        map_bad += int(r.get("mapping_mismatch_count", 0) or 0); infeas_bad += int(r.get("infeasible_selection_count", 0) or 0)
        if r.get("exploration_rate") is not None: exp_params.setdefault("exploration_rate", []).append(float(r["exploration_rate"]))
        if r.get("exploration_noise") is not None: exp_params.setdefault("exploration_noise", []).append(float(r["exploration_noise"]))
        if r.get("epsilon") is not None: exp_params.setdefault("epsilon", []).append(float(r["epsilon"]))
        if r.get("sac_alpha") is not None: exp_params.setdefault("sac_alpha", []).append(float(r["sac_alpha"]))
    tot = int(ex.sum()); shares = ex / tot if tot else np.zeros(5)
    nz = shares[shares > 0]
    H = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
    Hn = H / math.log(5.0) if len(nz) else 0.0
    top = np.sort(shares)[::-1]
    mtot = int(mec.sum()); mshares = mec / mtot if mtot else np.zeros(10)
    a5tot = int(all5_sel.sum()); a5shares = all5_sel / a5tot if a5tot else np.zeros(5)
    return {
        "last100_expert_action_counts": {EXPERT_ORDER[i]: int(ex[i]) for i in range(5)},
        "last100_expert_action_counts_list": ex.tolist(),
        "last100_expert_feasible_step_counts_list": ex_feas.tolist(),
        "last100_expert_shares": {EXPERT_ORDER[i]: float(shares[i]) for i in range(5)},
        "last100_expert_conditional_selection_rate": {EXPERT_ORDER[i]: (float(ex[i] / ex_feas[i]) if ex_feas[i] > 0 else None) for i in range(5)},
        "last100_used_experts": int((ex > 0).sum()),
        "last100_top1_expert_share": float(top[0]) if tot else None,
        "last100_top2_expert_share": float(top[:2].sum()) if tot else None,
        "last100_entropy_H": H, "last100_entropy_norm": Hn,
        "last100_effective_experts": float(math.exp(H)) if len(nz) else 0.0,
        "last100_HHI": float((shares ** 2).sum()) if tot else None,
        "last100_all5_feasible_steps": int(all5_steps),
        "last100_all5_expert_shares": {EXPERT_ORDER[i]: (float(a5shares[i]) if a5tot else None) for i in range(5)},
        "last100_executed_mec_counts": mec.tolist(),
        "last100_executed_mec_shares": {f"G{i+1}": float(mshares[i]) for i in range(10)},
        "last100_mec_feasible_step_counts": mec_feas.tolist(),
        "last100_same_expert_comparable_steps": int(comp), "last100_same_expert_min_selections": int(minsel),
        "last100_same_expert_min_selection_rate": (float(minsel / comp) if comp else None),
        "last100_same_expert_slower_selections": int(slower),
        "last100_same_expert_regret_mean_ms": (float(regsum / comp) if comp else None),
        "last100_same_expert_regret_max_ms": float(regret_max),
        "last100_mapping_mismatch_count": int(map_bad), "last100_infeasible_selection_count": int(infeas_bad),
        "last100_state_latency_identity_max_error_ms": float(idmax),
        "last100_state_latency_identity_mean_error_ms": (float(np.mean(idmean)) if idmean else None),
        "last100_state_latency_anomaly_steps": int(anom),
        "last100_exploration_mean": {k: float(np.mean(v)) for k, v in exp_params.items() if v},
    }


def algo_stats(algo, rows, curve):
    first500 = agg_window(rows, 0, 500, "rows[:500]")
    last500 = agg_window(rows, len(rows) - 500, len(rows), "rows[-500:]")
    last1000 = agg_window(rows, len(rows) - 1000, len(rows), "rows[-1000:]")
    # also curve M100 final values
    last_curve = curve[-100:]
    m100R = [c["reward_m100"] for c in last_curve]
    m100S = [c["sr_m100"] for c in last_curve]
    m100L = [c["latency_m100_ms"] for c in last_curve if c["latency_m100_ms"] is not None]
    last500_curve = curve[-500:]; last1000_curve = curve[-1000:]
    conc = summarize_concentration(rows, 100)
    losses = {}
    for key in ("loss_q", "loss_pi", "loss_v", "critic_loss", "actor_loss", "entropy", "alpha", "sac_alpha", "policy_entropy"):
        vals = [float(r.get(key)) for r in rows[-100:] if r.get(key) is not None and isinstance(r.get(key), (int, float)) and math.isfinite(float(r.get(key)))]
        if vals: losses[f"last100_mean_{key}"] = float(np.mean(vals))
    return {
        "variant": "K12-B", "algorithm": algo, "episodes": len(rows),
        "first500_n": first500["n"], "last500_n": last500["n"], "last1000_n": last1000["n"],
        "first500_avg_reward": first500["avg_reward"], "last500_avg_reward": last500["avg_reward"], "last1000_avg_reward": last1000["avg_reward"],
        "reward_improvement_abs_last500_vs_first500": last500["avg_reward"] - first500["avg_reward"],
        "reward_improvement_rel_last500_vs_first500": ((last500["avg_reward"] - first500["avg_reward"]) / abs(first500["avg_reward"]) if first500["avg_reward"] else None),
        "reward_improvement_abs_last1000_vs_first500": last1000["avg_reward"] - first500["avg_reward"],
        "first500_sr": first500["sr"], "last500_sr": last500["sr"], "last1000_sr": last1000["sr"],
        "sr_improvement_last500_vs_first500": last500["sr"] - first500["sr"],
        "first500_success_latency_ms": first500["success_avg_single_step_latency_ms"],
        "last500_success_latency_ms": last500["success_avg_single_step_latency_ms"],
        "last1000_success_latency_ms": last1000["success_avg_single_step_latency_ms"],
        "latency_improvement_ms_last500_vs_first500": ((last500["success_avg_single_step_latency_ms"] - first500["success_avg_single_step_latency_ms"]) if first500["success_avg_single_step_latency_ms"] is not None and last500["success_avg_single_step_latency_ms"] is not None else None),
        "first500_success_avg_cumulative_latency_ms": first500["success_avg_cumulative_latency_ms"],
        "last500_success_avg_cumulative_latency_ms": last500["success_avg_cumulative_latency_ms"],
        "last1000_success_avg_cumulative_latency_ms": last1000["success_avg_cumulative_latency_ms"],
        "last500_raw_episode_reward_std": last500["reward_std"],
        "last500_m100_reward_std": float(np.std([c["reward_m100"] for c in last500_curve])) if last500_curve else None,
        "last1000_m100_reward_std": float(np.std([c["reward_m100"] for c in last1000_curve])) if last1000_curve else None,
        "last100_m100_reward_mean": float(np.mean(m100R)) if m100R else None,
        "last100_m100_reward_std": float(np.std(m100R)) if m100R else None,
        "last100_m100_sr_mean": float(np.mean(m100S)) if m100S else None,
        "last100_m100_latency_mean_ms": float(np.mean(m100L)) if m100L else None,
        "last500_m100_sr_std": float(np.std([c["sr_m100"] for c in last500_curve])) if last500_curve else None,
        "last100_m100_latency_valid_episodes": int(len(m100L)),
        "last500_success_count": last500["success_count"], "last1000_success_count": last1000["success_count"],
        "last1000_zero_service_count": last1000["zero_service_count"],
        "m100_latency_definition": "W_e=[max(1,e-99),e]; sum_{i in W_e, S_i=1} L_i / sum_{i in W_e} S_i; NaN/None if no success in W_e",
        **conc, **losses,
    }


def write_per_episode(algo, rows):
    cols = ["algorithm", "episode", "task_id", "actual_episode_reward", "success", "valid_service_steps",
            "navigation_steps", "cumulative_latency_ms", "avg_single_step_latency_ms", "termination_reason",
            "expert_action_counts", "executed_mec_counts", "expert_action_entropy", "same_expert_regret",
            "exploration_param", "loss_q", "loss_pi", "loss_v", "alpha", "critic_loss", "actor_loss", "entropy",
            "wall_clock_time", "gpu", "checkpoint_saved_this_episode", "checkpoint_episode_if_saved",
            "checkpoint_path_if_saved", "state_latency_identity_max_error_ms", "same_expert_min_selection_rate",
            "mapping_mismatch_count", "infeasible_selection_count"]
    p = DATA / f"per_episode_{algo}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            exp_param = r.get("exploration_rate")
            if exp_param is None: exp_param = r.get("exploration_noise")
            w.writerow({
                "algorithm": algo, "episode": int(r["episode"]), "task_id": r.get("task_id"),
                "actual_episode_reward": r.get("actual_episode_reward"),
                "success": bool(r.get("success")),
                "valid_service_steps": r.get("valid_service_steps", r.get("valid_mec_service_count")),
                "navigation_steps": r.get("navigation_steps", r.get("nav_steps")),
                "cumulative_latency_ms": r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms")),
                "avg_single_step_latency_ms": r.get("avg_single_step_latency_ms"),
                "termination_reason": r.get("termination_reason"),
                "expert_action_counts": json.dumps(r.get("expert_action_counts"), ensure_ascii=False, sort_keys=True),
                "executed_mec_counts": json.dumps(r.get("executed_mec_counts") or r.get("model_selection") or []),
                "expert_action_entropy": r.get("expert_action_entropy"),
                "same_expert_regret": r.get("same_expert_regret", r.get("same_expert_regret_mean")),
                "exploration_param": exp_param,
                "loss_q": r.get("loss_q"), "loss_pi": r.get("loss_pi"), "loss_v": r.get("loss_v"),
                "alpha": r.get("alpha", r.get("sac_alpha")),
                "critic_loss": r.get("critic_loss"), "actor_loss": r.get("actor_loss"), "entropy": r.get("entropy"),
                "wall_clock_time": r.get("wall_clock_time"), "gpu": r.get("gpu"),
                "checkpoint_saved_this_episode": r.get("checkpoint_saved_this_episode"),
                "checkpoint_episode_if_saved": r.get("checkpoint_episode_if_saved"),
                "checkpoint_path_if_saved": r.get("checkpoint_path_if_saved"),
                "state_latency_identity_max_error_ms": r.get("state_latency_identity_max_error", r.get("state_latency_identity_max_error_ms")),
                "same_expert_min_selection_rate": r.get("same_expert_min_selection_rate"),
                "mapping_mismatch_count": r.get("mapping_mismatch_count"),
                "infeasible_selection_count": r.get("infeasible_selection_count"),
            })
    return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out-prefix", default="k12b_training")
    args = ap.parse_args()
    curves = []; stats = []; per_ep_files = {}; summary = {}
    for a in ALGOS:
        rows = load_rows(a, allow_partial=args.allow_partial)
        curve = compute_curve(rows)
        for c in curve:
            curves.append({"experiment": "K12-B", "algorithm": a, "episode": c["episode"],
                           "reward_m100": c["reward_m100"], "sr_m100": c["sr_m100"],
                           "latency_m100_ms": ("" if c["latency_m100_ms"] is None else c["latency_m100_ms"]),
                           "latency_m100_valid": int(c["latency_m100_ms"] is not None),
                           "window_len": c["window_len"], "window_start": c["window_start"],
                           "window_end": c["window_end"], "window_success_count": c["window_success_count"]})
        st = algo_stats(a, rows, curve); stats.append(st); summary[a] = st
        if not args.allow_partial:
            per_ep_files[a] = write_per_episode(a, rows)
        elif len(rows) > 0:
            per_ep_files[a] = write_per_episode(a, rows)
    cp = DATA / f"{args.out_prefix}_m100_curves.csv"
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "algorithm", "episode", "reward_m100", "sr_m100",
                                          "latency_m100_ms", "latency_m100_valid", "window_len",
                                          "window_start", "window_end", "window_success_count"])
        w.writeheader(); w.writerows(curves)
    sp = ROOT / ("K12B_TRAINING_STATS.csv" if args.out_prefix == "k12b_training" else "K12B_TRAINING_SNAPSHOT.csv")
    keys = []
    for st_i in stats:
        for k in st_i.keys():
            if k not in keys: keys.append(k)
    with open(sp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader()
        for s in stats:
            w.writerow({k: ("{:.10g}".format(v) if isinstance(v, float) else (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)) for k, v in s.items()})
    # distinction metrics last1000 avg reward
    avail = ALGOS
    means = {a: summary[a]["last1000_avg_reward"] for a in avail}
    vals = list(means.values())
    pairwise = [abs(vals[i] - vals[j]) for i in range(len(vals)) for j in range(i + 1, len(vals))]
    distinction = {"algorithms": avail, "last1000_reward_means": means,
                   "last1000_reward_max_minus_min": float(max(vals) - min(vals)),
                   "last1000_reward_mean_pairwise_abs_diff": float(np.mean(pairwise)),
                   "mean_within_algorithm_last1000_m100_std": float(np.mean([summary[a]["last1000_m100_reward_std"] for a in avail])),
                   "max_within_algorithm_last1000_m100_std": float(np.max([summary[a]["last1000_m100_reward_std"] for a in avail]))}
    jp = DATA / f"{args.out_prefix}_stats.json"
    kb.atomic_json(jp, {"generated_at": kb.now_bjt(), "variant": "K12-B", "allow_partial": args.allow_partial,
                        "algorithms": summary, "distinction": distinction,
                        "definitions": {
                            "m100_reward": "mean actual_episode_reward over last <=100 episodes W_e=[max(1,e-99),e]",
                            "m100_sr": "success fraction over W_e",
                            "m100_success_latency_ms": "sum_{i in W_e, S_i=1} L_i / sum_{i in W_e} S_i; None/NaN if no success in W_e; L_i is per-task D_i/T_i",
                            "first500": "rows[:500] (window length 500)",
                            "last500": "rows[-500:] (window length 500)",
                            "last1000": "rows[-1000:] (window length 1000)"},
                        "per_episode_csv": per_ep_files, "n_curve_rows": len(curves)})
    print(json.dumps({"done": True, "stats": {a: {"episodes": summary[a]["episodes"],
                                                  "last500_reward": summary[a]["last500_avg_reward"],
                                                  "last500_sr": summary[a]["last500_sr"],
                                                  "last500_latency": summary[a]["last500_success_latency_ms"],
                                                  "last500_m100_std": summary[a]["last1000_m100_reward_std"],
                                                  "top1_expert": summary[a]["last100_top1_expert_share"],
                                                  "min_rate": summary[a]["last100_same_expert_min_selection_rate"]} for a in ALGOS},
                         "distinction": distinction, "out": [str(cp), str(sp), str(jp)]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
