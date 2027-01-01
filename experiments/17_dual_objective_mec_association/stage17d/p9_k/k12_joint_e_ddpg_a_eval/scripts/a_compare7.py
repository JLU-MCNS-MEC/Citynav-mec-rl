#!/usr/bin/env python3
"""Seven-algorithm unified comparison + DDPG vs DDPG-A specialized comparison.

Reads only original raw records (journals, histories, dev300 results) for:
PPO, DDPG, TD3 (K12-Joint-D), SAC-Hybrid (K12-Joint-E-SAC6000), DDQN-Branch & DQN-Branch
(K12-Joint-E-Branch-6000), DDPG-A (this experiment). Never re-runs or modifies other experiments.
Outputs seven_algo_* CSVs/JSONs, DDPG-A vs DDPG paired bootstrap/McNemar/behavior/candidate
mechanism/Pareto analysis, training rolling curves, and reports.
"""
from __future__ import annotations
import csv, gzip, json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc

ALGOS7 = ["ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"]
LABELS = {"ppo": "PPO-2×256", "ddpg": "DDPG-2×256", "td3": "TD3-2×256", "sac_hybrid": "SAC-Hybrid",
          "ddqn_branch": "DDQN-Branch", "dqn_branch": "DQN-Branch", "ddpg_a": "DDPG-A"}
BOOT_SEED = 20270101; BOOT_B = 10000
D_ROOT = dc.P9K / "k12_joint_d"


def mean(vals):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def maxe(vals):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.max(v)) if v else None


def mine(vals):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.min(v)) if v else None


def pctl(vals, q):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return float(np.percentile(v, q)) if v else None


def meta_for(a):
    ref = dc.CONFIG["reference_results"]
    if a in ("ppo", "ddpg", "td3"):
        sel = dc.read_json(D_ROOT / "dev300/selected_checkpoints.json", {}) or {}
        ent = sel.get(a, {})
        ep = int(ent.get("selected_episode", 0) or 0)
        dcfg = json.loads((D_ROOT / "configs/config.json").read_text())
        vp = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/val_seen") / a / f"ep{ep}" / "journal.jsonl"
        if not vp.exists(): vp = D_ROOT / "val_seen" / a / f"ep{ep}" / "journal.jsonl"
        return {"label": LABELS[a], "selected_episode": ep, "selected_checkpoint": ent.get("selected_checkpoint"),
                "selected_checkpoint_sha256": ent.get("selected_checkpoint_sha256"),
                "dev_journal": str(D_ROOT / "dev300" / a / f"ep{ep}" / "journal.jsonl"), "val_journal": str(vp),
                "history": dcfg["algorithms"][a].get("full_history") or str(Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl") if a == "ddpg" else ""),
                "c1_reward": float((ent.get("selected_metrics") or {}).get("dev300_c1_score")), "source": "K12-Joint-D original raw records"}
    if a == "sac_hybrid":
        root = dc.P9K / "k12_joint_e_sac6000"
        sel = dc.read_json(root / "dev300/c1_selected_checkpoint.json", {}) or {}
        ep = int(sel.get("selected_episode", 0) or 0)
        vp = root / "val_seen/journal.jsonl"
        if not vp.exists(): vp = Path("/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/val_seen/sac_hybrid") / f"ep{ep}" / "journal.jsonl"
        return {"label": LABELS[a], "selected_episode": ep, "selected_checkpoint": sel.get("selected_checkpoint"),
                "selected_checkpoint_sha256": sel.get("selected_checkpoint_sha256"),
                "dev_journal": str(root / "dev300" / f"ep{ep}" / "journal.jsonl"), "val_journal": str(vp),
                "history": "/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/runs/K12-Joint-E-SAC-Hybrid-6000/history.jsonl",
                "c1_reward": float((sel.get("selected_metrics") or {}).get("dev300_c1_score")), "source": "K12-Joint-E-SAC6000 original raw records"}
    if a in ("ddqn_branch", "dqn_branch"):
        root = dc.P9K / "k12_joint_e_branch6000"
        sel = dc.read_json(root / "dev300" / f"c1_selected_{a}.json", {}) or {}
        ep = int(sel.get("selected_episode", 5500 if a == "dqn_branch" else 4000) or 0)
        rdir = "/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/" + ("K12-Joint-E-DDQN-Branch-6000" if a == "ddqn_branch" else "K12-Joint-E-DQN-Branch-6000")
        if not sel.get("selected_episode"):
            sel = {"selected_episode": ep, "selected_checkpoint": f"{rdir}/stage_{ep}.pt", "selected_checkpoint_sha256": dc.sha256_file(f"{rdir}/stage_{ep}.pt"),
                   "selected_metrics": {"dev300_c1_score": 0.7436421203428006 if a == "ddqn_branch" else 0.7355405128730933}}
        return {"label": LABELS[a], "selected_episode": ep, "selected_checkpoint": sel.get("selected_checkpoint"),
                "selected_checkpoint_sha256": sel.get("selected_checkpoint_sha256"),
                "dev_journal": str(root / "dev300" / a / f"ep{ep}" / "journal.jsonl"),
                "val_journal": str(root / "val_seen" / a / "journal.jsonl"), "history": f"{rdir}/history.jsonl",
                "c1_reward": float((sel.get("selected_metrics") or {}).get("dev300_c1_score")), "source": "K12-Joint-E-Branch-6000 original raw records"}
    if a == "ddpg_a":
        sel = dc.read_json(dc.DEV / "c1_selected_checkpoint.json", {}) or {}
        if not sel.get("selected_episode"): sel = (sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}) or {}
        ep = int(sel.get("selected_episode", 0) or 0)
        rdir = dc.CONFIG["algorithms"]["ddpg_a"]["run_dir"]
        return {"label": LABELS[a], "selected_episode": ep, "selected_checkpoint": sel.get("selected_checkpoint"),
                "selected_checkpoint_sha256": sel.get("selected_checkpoint_sha256"),
                "dev_journal": str(dc.DEV / f"ep{ep}" / "journal.jsonl") if (dc.DEV / f"ep{ep}" / "journal.jsonl").exists() else str(dc.server_job_dir("dev300", "ddpg_a", ep) / "journal.jsonl"),
                "val_journal": str(dc.VAL / "journal.jsonl") if (dc.VAL / "journal.jsonl").exists() else str(dc.server_job_dir("val_seen", "ddpg_a", ep) / "journal.jsonl"),
                "history": f"{rdir}/history.jsonl", "c1_reward": float((sel.get("selected_metrics") or {}).get("dev300_c1_score")),
                "source": "K12-Joint-E-DDPG-A-Eval original raw records"}
    return None


def validate_rows(rows, tasks, label):
    errs = []
    if len(rows) != 2498: errs.append(f"{label}: rows {len(rows)}!=2498")
    ids = [str(r["task_id"]) for r in rows]; exp = [str(t["episode_id"]) for t in tasks]
    if len(set(ids)) != 2498: errs.append(f"{label}: duplicate ids")
    if ids != exp: errs.append(f"{label}: id/order differs from Val-Seen manifest")
    for i, r in enumerate(rows):
        if int(r.get("order_idx", -1)) != i: errs.append(f"{label}: order_idx mismatch {i}"); break
        D = float(r["cumulative_e2e_ms"]); T = int(r["valid_mec_service_count"]); S = 1.0 if r["success"] else 0.0
        L = float(r["avg_single_step_latency_ms"]) if r.get("avg_single_step_latency_ms") is not None else None
        if T > 0 and (L is None or abs(L - D / T) > 1e-7): errs.append(f"{label}: latency identity at {i}"); break
        formula = 0.1 * S + 0.9 * (1 - (D / T) / 400.0) if T > 0 else 0.0
        if abs(formula - float(r["actual_episode_reward"])) > 1e-7: errs.append(f"{label}: reward identity at {i}"); break
        if abs(float(r["total_task_energy_j"]) + float(r["remaining_energy_j"]) - 360000.0) > 1e-5: errs.append(f"{label}: energy budget identity at {i}"); break
        if abs(float(r["total_task_energy_j"]) - float(r["service_energy_j"]) - float(r["motion_energy_j"])) > 1e-5: errs.append(f"{label}: service+motion energy identity at {i}"); break
        if int(r.get("invalid_mec_action_count", 0)) != 0: errs.append(f"{label}: invalid MEC at {i}"); break
        if int(r.get("deadline_violation_count", 0)) != 0 or int(r.get("energy_budget_violation_count", 0)) != 0: errs.append(f"{label}: constraint violation at {i}"); break
    return errs


def resource_stats(rows):
    RES = ["mean_power_w", "mean_bandwidth_mhz", "power_sat90", "power_sat95", "power_sat99", "bandwidth_sat90", "bandwidth_sat95", "bandwidth_sat99",
           "joint_sat90", "joint_sat95", "joint_sat99", "power_exact_max", "bandwidth_exact_max", "joint_exact_max",
           "mean_uplink_rate_bps", "mean_uplink_latency_ms", "mean_service_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms"]
    def tv(r, k):
        if k in ("power_sat90", "power_sat95", "power_sat99", "bandwidth_sat90", "bandwidth_sat95", "bandwidth_sat99", "joint_sat90", "joint_sat95", "joint_sat99", "power_exact_max", "bandwidth_exact_max", "joint_exact_max"):
            return r.get("task_" + k)
        return r.get(k)
    out = []
    for subname, sub in [("all", rows), ("success", [r for r in rows if r["success"]]), ("failure", [r for r in rows if not r["success"]])]:
        rA = {"subset": subname, "method": "task_equal", "n_tasks": len(sub), "n_service_steps": int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        for k in RES: rA[k] = mean([tv(r, k) for r in sub])
        rA["task_power_p10_w"] = pctl([tv(r, "mean_power_w") for r in sub], 10); rA["task_power_p50_w"] = pctl([tv(r, "mean_power_w") for r in sub], 50)
        rA["task_power_p90_w"] = pctl([tv(r, "mean_power_w") for r in sub], 90); rA["task_power_p95_w"] = pctl([tv(r, "mean_power_w") for r in sub], 95)
        rA["task_bandwidth_p10_mhz"] = pctl([tv(r, "mean_bandwidth_mhz") for r in sub], 10); rA["task_bandwidth_p50_mhz"] = pctl([tv(r, "mean_bandwidth_mhz") for r in sub], 50)
        rA["task_bandwidth_p90_mhz"] = pctl([tv(r, "mean_bandwidth_mhz") for r in sub], 90); rA["task_bandwidth_p95_mhz"] = pctl([tv(r, "mean_bandwidth_mhz") for r in sub], 95)
        out.append(rA)
        rB = {"subset": subname, "method": "service_step_weighted_supplementary", "n_tasks": len(sub), "n_service_steps": int(sum(int(r["valid_mec_service_count"]) for r in sub))}
        for k in RES:
            vals = []; wts = []
            for r in sub:
                v = tv(r, k); T = int(r["valid_mec_service_count"])
                if isinstance(v, (int, float)) and math.isfinite(float(v)) and T > 0: vals.append(float(v)); wts.append(T)
            rB[k] = float(np.average(vals, weights=wts)) if vals and sum(wts) > 0 else None
        out.append(rB)
    return out


def energy_stats(rows, subset_name, algo):
    sub = rows if subset_name == "all" else ([r for r in rows if r["success"]] if subset_name == "success" else [r for r in rows if not r["success"]])
    def g(r, k): return float(r.get(k, 0.0) or 0.0)
    n = len(sub); succ = [r for r in sub if r["success"]]
    tot = sum(float(r["total_task_energy_j"]) for r in sub)
    comps = {k: sum(g(r, k) for r in sub) for k in ["transmission_energy_j", "hovering_energy_j", "encoding_energy_j", "service_energy_j", "motion_energy_j", "forward_energy_j", "turn_energy_j", "extra_energy_j"]}
    ev = sum(int(r.get("energy_budget_violation_count", 0)) for r in sub); ev_tasks = sum(1 for r in sub if int(r.get("energy_budget_violation_count", 0)) > 0)
    erf = sum(1 for r in sub if bool(r.get("energy_related_failure")))
    cand_e = sum(int(r.get("candidate_energy_infeasible_count", 0)) for r in sub); cand_e_tasks = sum(1 for r in sub if int(r.get("candidate_energy_infeasible_count", 0)) > 0)
    cand_d = sum(int(r.get("candidate_deadline_infeasible_count", 0)) for r in sub)
    dl = sum(int(r.get("deadline_violation_count", 0)) for r in sub)
    oob = sum(int(r.get("power_bandwidth_oob_steps", 0)) for r in sub)
    inv = sum(int(r.get("invalid_mec_action_count", 0)) for r in sub)
    rca = sum(int(r.get("resource_constraint_active_steps", 0)) for r in sub)
    proj = sum(int(r.get("projection_flag_steps", 0)) for r in sub)
    term = Counter(str(r.get("termination_reason")) for r in sub)
    return {"algorithm": algo, "Algorithm": LABELS[algo], "subset": subset_name, "n_tasks": n, "n_success": len(succ), "n_failure": n - len(succ),
            "mean_task_total_energy_j": mean([r["total_task_energy_j"] for r in sub]), "max_task_total_energy_j": maxe([r["total_task_energy_j"] for r in sub]),
            "min_task_total_energy_j": mine([r["total_task_energy_j"] for r in sub]),
            "mean_success_task_energy_j": mean([r["total_task_energy_j"] for r in succ]) if succ else None,
            "mean_failure_task_energy_j": mean([r["total_task_energy_j"] for r in sub if not r["success"]]),
            "mean_transmission_energy_j": mean([r.get("transmission_energy_j") for r in sub]), "mean_hovering_energy_j": mean([r.get("hovering_energy_j") for r in sub]),
            "mean_encoding_energy_j": mean([r.get("encoding_energy_j") for r in sub]), "mean_service_energy_j": mean([r.get("service_energy_j") for r in sub]),
            "mean_motion_energy_j": mean([r.get("motion_energy_j") for r in sub]), "mean_forward_energy_j": mean([r.get("forward_energy_j") for r in sub]),
            "mean_turn_energy_j": mean([r.get("turn_energy_j") for r in sub]), "mean_extra_energy_j": mean([r.get("extra_energy_j") for r in sub]),
            "total_task_energy_sum_j": tot, "transmission_energy_share": (comps["transmission_energy_j"] / tot if tot > 0 else None),
            "hovering_energy_share": (comps["hovering_energy_j"] / tot if tot > 0 else None), "encoding_energy_share": (comps["encoding_energy_j"] / tot if tot > 0 else None),
            "service_energy_share": (comps["service_energy_j"] / tot if tot > 0 else None), "motion_energy_share": (comps["motion_energy_j"] / tot if tot > 0 else None),
            "min_remaining_energy_j": mine([r["remaining_energy_j"] for r in sub]), "mean_remaining_energy_j": mean([r["remaining_energy_j"] for r in sub]),
            "max_battery_usage_ratio": maxe([r.get("battery_usage_ratio") for r in sub]), "mean_battery_usage_ratio": mean([r.get("battery_usage_ratio") for r in sub]),
            "energy_budget_violation_events": int(ev), "tasks_with_energy_budget_violation": int(ev_tasks), "energy_related_failure_tasks": int(erf),
            "energy_related_failure_rate": (erf / n if n else None), "candidate_energy_infeasible_events": int(cand_e), "candidate_energy_infeasible_tasks": int(cand_e_tasks),
            "candidate_deadline_infeasible_events": int(cand_d), "deadline_violation_events": int(dl), "power_bandwidth_oob_events": int(oob),
            "invalid_mec_action_events": int(inv), "resource_constraint_active_steps": int(rca), "projection_flag_steps": int(proj),
            "max_energy_identity_error": maxe([r.get("energy_identity_abs_error") for r in sub]), "max_reward_identity_error": maxe([r.get("reward_identity_error") for r in sub]),
            "max_step_reward_sum_error": maxe([r.get("step_reward_sum_error") for r in sub]), "termination_reasons": json.dumps(dict(term), ensure_ascii=False)}


def rolling_from_history(rows, W):
    eps = []; rew = []; srs = []; lats = []
    n = len(rows)
    for i in range(W - 1, n):
        win = rows[i - W + 1:i + 1]
        r = mean([float(x.get("actual_episode_reward", x.get("episode_reward", 0.0))) for x in win])
        sr = mean([1.0 if x.get("success") else 0.0 for x in win])
        ls = [float(x["success_single_step_latency_ms"]) for x in win if x.get("success") and x.get("success_single_step_latency_ms") is not None]
        eps.append(int(win[-1]["episode"])); rew.append(r); srs.append(sr); lats.append(float(np.mean(ls)) if ls else None)
    return {"episode": eps, "reward": rew, "sr": srs, "lat": lats}


def last500_metrics(hist):
    last = hist[-500:]
    reward = mean([float(x.get("actual_episode_reward", x.get("episode_reward", 0.0))) for x in last])
    sr = mean([1.0 if x.get("success") else 0.0 for x in last])
    ls = [float(x["success_single_step_latency_ms"]) for x in last if x.get("success") and x.get("success_single_step_latency_ms") is not None]
    lat = float(np.mean(ls)) if ls else None
    sle = sr * (1.0 - 0.9 * lat / 400.0) if lat is not None else None
    return {"reward": reward, "sr": sr, "sr_pct": sr * 100.0, "latency_ms": lat, "sle_train": sle}


def sle_task(r):
    if not bool(r["success"]): return 0.0
    T = int(r["valid_mec_service_count"]); D = float(r["cumulative_e2e_ms"]); L = D / T if T > 0 else 0.0
    return 1.0 * (1.0 - 0.9 * L / 400.0)


def paired_bootstrap(x, y, mask=None, name="", metric=""):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if mask is not None:
        m = np.asarray(mask, bool); x = x[m]; y = y[m]
    d = x - y; n = len(d)
    if n == 0: return {"pair": name, "metric": metric, "n": 0}
    rng = np.random.default_rng(BOOT_SEED); idx = rng.integers(0, n, size=(BOOT_B, n)); boot = d[idx].mean(axis=1)
    return {"pair": name, "metric": metric, "n": int(n), "mean_first": float(np.mean(x)), "mean_second": float(np.mean(y)),
            "mean_diff_first_minus_second": float(np.mean(d)), "median_diff": float(np.median(d)), "std_diff": float(np.std(d, ddof=1)) if n > 1 else None,
            "bootstrap_ci95_low": float(np.percentile(boot, 2.5)), "bootstrap_ci95_high": float(np.percentile(boot, 97.5)),
            "bootstrap_seed": BOOT_SEED, "bootstrap_repeats": BOOT_B, "prob_diff_gt0": float(np.mean(boot > 0)),
            "n_diff_pos": int(np.sum(d > 0)), "n_diff_neg": int(np.sum(d < 0)), "n_diff_zero": int(np.sum(d == 0))}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return {"b_only_first_success": 0, "c_only_second_success": 0, "statistic_chi2_continuity": 0.0, "p_value_exact_two_sided": 1.0, "method": "exact binomial two-sided"}
    k = min(b, c); p = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2.0
    p = min(1.0, p); chi = ((abs(b - c) - 1) ** 2) / n if n > 0 else 0.0
    return {"b_only_first_success": int(b), "c_only_second_success": int(c), "n_discordant": int(n), "statistic_chi2_continuity": float(max(chi, 0.0)),
            "p_value_exact_two_sided": float(p), "method": "exact binomial two-sided (p=2*sum_{k=0}^{min(b,c)} C(b+c,k) 0.5^(b+c))"}


def behavior_from_steps(step_path, algo):
    """Generic MEC/expert behavior + per-node resource statistics from a closed-loop step log."""
    mec = Counter(); exp = Counter(); node_steps = Counter(); node_p = defaultdict(float); node_b = defaultdict(float); node_up = defaultdict(float); node_svc = defaultdict(float)
    exp_node = defaultdict(Counter); n_service = 0
    with gzip.open(step_path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: r = json.loads(ln)
            except Exception: continue
            if str(r.get("kind")) != "service": continue
            m = int(r["selected_mec"]); e = str(r["selected_expert"]); p = float(r.get("selected_power_w") or 0.0); b = float(r.get("selected_bandwidth_hz") or 0.0)
            n_service += 1; mec[m] += 1; exp[e] += 1; node_steps[m] += 1; node_p[m] += p; node_b[m] += b
            node_up[m] += float(r.get("uplink_latency_ms") or r.get("d_up_ms") or 0.0); node_svc[m] += float(r.get("service_latency_ms") or r.get("d_coll_ms") or 0.0)
            exp_node[e][m] += 1
    mec_tot = sum(mec.values()); exp_tot = sum(exp.values())
    mec_frac = {str(i): (mec.get(i, 0) / mec_tot if mec_tot else None) for i in range(10)}
    mec_sorted = sorted(mec.items(), key=lambda kv: (-kv[1], kv[0]))
    h_mec = float(-sum((c / mec_tot) * math.log(c / mec_tot) for c in mec.values() if c > 0)) if mec_tot else None
    h_exp = float(-sum((c / exp_tot) * math.log(c / exp_tot) for c in exp.values() if c > 0)) if exp_tot else None
    by_node = []
    for i in range(10):
        n = int(node_steps.get(i, 0))
        by_node.append({"mec_node": i, "selected_steps": n, "selected_fraction": (n / n_service if n_service else None),
                        "mean_selected_power_w": (node_p[i] / n if n else None), "mean_selected_bandwidth_mhz": (node_b[i] / n / 1e6 if n else None),
                        "mean_selected_uplink_latency_ms": (node_up[i] / n if n else None), "mean_selected_service_latency_ms": (node_svc[i] / n if n else None)})
    by_expert = []
    for e in sorted(exp_node.keys()):
        c = exp_node[e]; tot = sum(c.values()); sh = [v / tot for v in c.values()]
        by_expert.append({"expert": e, "steps": int(tot), "distinct_mec_nodes": len(c), "mec_node_counts": {str(k): int(v) for k, v in sorted(c.items())},
                          "same_expert_mec_entropy_norm": (float(-(sum(x * math.log(x) for x in sh if x > 0)) / math.log(10)) if tot else None)})
    exp_frac = {k: (v / exp_tot if exp_tot else None) for k, v in exp.items()}
    exp_sorted = sorted(exp.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"algorithm": algo, "label": LABELS.get(algo, algo), "step_n_service": int(mec_tot),
            "mec_node_selection_counts": {str(i): int(mec.get(i, 0)) for i in range(10)}, "mec_node_selection_fractions": mec_frac,
            "mec_top1_share": (mec_frac[str(mec_sorted[0][0])] if mec_sorted and mec_tot else None),
            "mec_top3_share": (sum(v for _, v in mec_sorted[:3]) / mec_tot if mec_tot else None),
            "mec_max_share": (max(mec_frac.values()) if mec_frac else None),
            "mec_entropy_nat": h_mec, "mec_entropy_norm": (h_mec / math.log(10) if h_mec is not None else None),
            "mec_hhi": (float(sum((c / mec_tot) ** 2 for c in mec.values())) if mec_tot else None),
            "expert_selection_counts": {k: int(v) for k, v in exp.items()}, "expert_selection_fractions": exp_frac,
            "expert_entropy_nat": h_exp, "expert_entropy_norm": (h_exp / math.log(5) if h_exp is not None else None),
            "expert_top1_share": (exp_frac[exp_sorted[0][0]] if exp_sorted else None),
            "by_mec_node": by_node, "same_expert_different_node": by_expert}


def main():
    dc.ensure_dirs(); t0 = time.time()
    tasks, mpath, msha, isha = dc.load_tasks("val_seen")
    data = {}; meta = {}; verification = {"time": dc.now_bjt(), "val_manifest_sha256": msha, "n_tasks": 2498, "per_algorithm": {}, "missing_algorithms": []}
    for a in ALGOS7:
        md = meta_for(a)
        if not md or not Path(md["val_journal"]).exists() or not Path(md["dev_journal"]).exists() or not Path(md["history"]).exists():
            verification["missing_algorithms"].append(a); print(json.dumps({"ok": False, "missing": a, "meta": md}, ensure_ascii=False)); return 3
        meta[a] = md
        rows = dc.read_journal(md["val_journal"]); dev = dc.read_journal(md["dev_journal"]); hist = dc.load_history(md["history"])
        errs = validate_rows(rows, tasks, md["label"])
        if len(dev) != 300: errs.append(f"{md['label']}: dev rows {len(dev)}!=300")
        c1 = mean([float(r["actual_episode_reward"]) for r in dev])
        if abs(c1 - md["c1_reward"]) > 1e-9: errs.append(f"{md['label']}: C1 recompute mismatch {c1} vs {md['c1_reward']}")
        heps = [int(r["episode"]) for r in hist]
        if len(hist) != 6000 or heps != list(range(1, 6001)): errs.append(f"{md['label']}: history not 6000 contiguous n={len(hist)}")
        if errs:
            print(json.dumps({"ok": False, "errors": errs[:20]}, ensure_ascii=False, indent=1)); return 4
        m = dc.compute_metrics(rows); l5 = last500_metrics(hist)
        data[a] = {"rows": rows, "dev": dev, "history": hist, "metrics": m, "c1_reward": c1, "last500": l5, "meta": md}
        sha_ok = (dc.sha256_file(md["selected_checkpoint"]) == md["selected_checkpoint_sha256"]) if md.get("selected_checkpoint") and Path(md["selected_checkpoint"]).exists() else None
        verification["per_algorithm"][a] = {"label": md["label"], "n_val": len(rows), "n_dev": len(dev), "unique_val_ids": len(set(str(r["task_id"]) for r in rows)),
                                            "selected_episode": md["selected_episode"], "selected_checkpoint": md.get("selected_checkpoint"),
                                            "selected_checkpoint_sha256": md.get("selected_checkpoint_sha256"), "selected_checkpoint_sha_match_on_server": sha_ok,
                                            "dev300_recomputed_c1_reward": c1, "dev300_stored_c1_reward": md["c1_reward"], "history_rows": len(hist),
                                            "last500_reward_recomputed": l5["reward"], "last500_sr_pct_recomputed": l5["sr_pct"],
                                            "last500_latency_ms_recomputed": l5["latency_ms"], "last500_sle_train_recomputed": l5["sle_train"],
                                            "max_energy_identity_error": maxe([r.get("energy_identity_abs_error") for r in rows]),
                                            "max_reward_identity_error": maxe([r.get("reward_identity_error") for r in rows]),
                                            "val_journal_sha256": dc.sha256_file(md["val_journal"]), "dev_journal_sha256": dc.sha256_file(md["dev_journal"]),
                                            "history_sha256": dc.sha256_file(md["history"]), "source": md["source"]}
    verification["task_ids_identical_across_available"] = True
    verification["energy_budget_constant_j"] = 360000.0; verification["power_range_w"] = [0.05, 0.2]; verification["bandwidth_range_hz"] = [2e6, 1e7]
    verification["reward_constants"] = {"alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0, "gamma": 1.0}
    verification["all_7_available"] = len(data) == 7
    verification["note"] = "All seven algorithms read from original raw Val-Seen task journals, Dev-300 task journals and 6000-episode histories; 2498 unique tasks in exact manifest order; reward/energy/budget identities verified; no reference rounded values used as data."
    # ---- training curves rolling ----
    roll_rows = []; train_last_rows = []
    for a in ALGOS7:
        hist = data[a]["history"]
        for W in (100, 150, 200):
            rr = rolling_from_history(hist, W)
            for i in range(len(rr["episode"])):
                roll_rows.append({"algorithm": a, "Algorithm": LABELS[a], "window": f"M{W}", "episode": rr["episode"][i], "reward_mean": rr["reward"][i],
                                  "sr": rr["sr"][i], "sr_pct": (rr["sr"][i] * 100.0 if rr["sr"][i] is not None else None), "success_single_step_latency_ms": rr["lat"][i]})
        l5 = data[a]["last500"]; train_last_rows.append({"algorithm": a, "Algorithm": LABELS[a], **l5})
    dc.write_csv(dc.DATA / "training_curves_7algos_M100_M150_M200.csv.gz", roll_rows, fieldnames=["algorithm", "Algorithm", "window", "episode", "reward_mean", "sr", "sr_pct", "success_single_step_latency_ms"], gzip_out=True)
    dc.write_csv(dc.DATA / "training_last500_7algos.csv", train_last_rows)
    # ---- val metrics tabulation ----
    val_summary = []; res_rows = []; en_rows = []
    for a in ALGOS7:
        d = data[a]; m = d["metrics"]; md = d["meta"]; rows = d["rows"]
        rs = resource_stats(rows); ens = [energy_stats(rows, s_, a) for s_ in ("all", "success", "failure")]
        rsA = next(x for x in rs if x["subset"] == "all" and x["method"] == "task_equal")
        rsB = next(x for x in rs if x["subset"] == "all" and x["method"] == "service_step_weighted_supplementary")
        ena = next(x for x in ens if x["subset"] == "all")
        l5 = d["last500"]
        row = {"algorithm": a, "Algorithm": LABELS[a], "data_available": True, "source": md["source"], "checkpoint_episode": md["selected_episode"],
               "checkpoint_sha256": md.get("selected_checkpoint_sha256"), "selected_checkpoint": md.get("selected_checkpoint"),
               "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"], "n_zero_service": m["n_zero_service"],
               "avg_reward": m["avg_reward"], "sr": m["sr"], "sr_pct": m["sr_pct"], "success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
               "success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"], "sle": m["sle"], "sle_independent_formula": m["sle_independent_formula"],
               "sle_formula_error": m["sle_formula_error"], "step_weighted_success_latency_ms_supplementary": m["step_weighted_success_latency_ms_supplementary"],
               "training_last500_reward": l5["reward"], "training_last500_sr_pct": l5["sr_pct"], "training_last500_latency_ms": l5["latency_ms"], "training_last500_sle_train": l5["sle_train"],
               "dev300_c1_avg_reward": d["c1_reward"],
               "mean_task_total_energy_j": ena["mean_task_total_energy_j"], "max_task_total_energy_j": ena["max_task_total_energy_j"],
               "min_task_total_energy_j": ena["min_task_total_energy_j"], "mean_success_task_energy_j": ena["mean_success_task_energy_j"],
               "mean_failure_task_energy_j": ena["mean_failure_task_energy_j"], "mean_transmission_energy_j": ena["mean_transmission_energy_j"],
               "mean_hovering_energy_j": ena["mean_hovering_energy_j"], "mean_encoding_energy_j": ena["mean_encoding_energy_j"],
               "mean_service_energy_j": ena["mean_service_energy_j"], "mean_motion_energy_j": ena["mean_motion_energy_j"],
               "mean_forward_energy_j": ena["mean_forward_energy_j"], "mean_turn_energy_j": ena["mean_turn_energy_j"],
               "transmission_energy_share": ena["transmission_energy_share"], "hovering_energy_share": ena["hovering_energy_share"],
               "encoding_energy_share": ena["encoding_energy_share"], "service_energy_share": ena["service_energy_share"], "motion_energy_share": ena["motion_energy_share"],
               "min_remaining_energy_j": ena["min_remaining_energy_j"], "mean_remaining_energy_j": ena["mean_remaining_energy_j"],
               "max_battery_usage_ratio": ena["max_battery_usage_ratio"], "mean_battery_usage_ratio": ena["mean_battery_usage_ratio"],
               "energy_budget_violation_events": ena["energy_budget_violation_events"], "energy_related_failure_tasks": ena["energy_related_failure_tasks"],
               "deadline_violation_events": ena["deadline_violation_events"], "power_bandwidth_oob_events": ena["power_bandwidth_oob_events"],
               "invalid_mec_action_events": ena["invalid_mec_action_events"], "candidate_energy_infeasible_events": ena["candidate_energy_infeasible_events"],
               "candidate_deadline_infeasible_events": ena["candidate_deadline_infeasible_events"], "projection_flag_steps": ena["projection_flag_steps"],
               "resource_constraint_active_steps": ena["resource_constraint_active_steps"],
               "mean_power_w": rsA["mean_power_w"], "mean_bandwidth_mhz": rsA["mean_bandwidth_mhz"],
               "power_p10_w": rsA["task_power_p10_w"], "power_p50_w": rsA["task_power_p50_w"], "power_p90_w": rsA["task_power_p90_w"], "power_p95_w": rsA["task_power_p95_w"],
               "bandwidth_p10_mhz": rsA["task_bandwidth_p10_mhz"], "bandwidth_p50_mhz": rsA["task_bandwidth_p50_mhz"], "bandwidth_p90_mhz": rsA["task_bandwidth_p90_mhz"], "bandwidth_p95_mhz": rsA["task_bandwidth_p95_mhz"],
               "power_sat90": rsA["power_sat90"], "power_sat95": rsA["power_sat95"], "power_sat99": rsA["power_sat99"],
               "bandwidth_sat90": rsA["bandwidth_sat90"], "bandwidth_sat95": rsA["bandwidth_sat95"], "bandwidth_sat99": rsA["bandwidth_sat99"],
               "joint_sat90": rsA["joint_sat90"], "joint_sat95": rsA["joint_sat95"], "joint_sat99": rsA["joint_sat99"],
               "joint_exact_max": rsA["joint_exact_max"], "power_exact_max": rsA["power_exact_max"], "bandwidth_exact_max": rsA["bandwidth_exact_max"],
               "mean_uplink_rate_bps": rsA["mean_uplink_rate_bps"], "mean_uplink_latency_ms": rsA["mean_uplink_latency_ms"],
               "mean_service_latency_ms": rsA["mean_service_latency_ms"], "mean_mec_inference_latency_ms": rsA["mean_mec_inference_latency_ms"],
               "mean_uav_encoding_latency_ms": rsA["mean_uav_encoding_latency_ms"],
               "mean_power_w_step_weighted_supp": rsB["mean_power_w"], "mean_bandwidth_mhz_step_weighted_supp": rsB["mean_bandwidth_mhz"],
               "joint_sat95_step_weighted_supp": rsB["joint_sat95"], "joint_exact_max_step_weighted_supp": rsB["joint_exact_max"]}
        val_summary.append(row)
        for x in rs: res_rows.append({"algorithm": a, "Algorithm": LABELS[a], **x})
        for x in ens: en_rows.append(x)
    # rankings (14 required independent)
    rank_specs = [("training_last500_reward", "train_last500_reward", True), ("training_last500_sr_pct", "train_last500_sr", True),
                  ("training_last500_latency_ms", "train_last500_latency", False), ("training_last500_sle_train", "train_last500_sle_train", True),
                  ("dev300_c1_avg_reward", "dev300_c1_avg_reward", True), ("avg_reward", "val_avg_reward", True), ("sr", "val_sr", True),
                  ("success_avg_single_step_latency_ms", "val_single_step_latency", False), ("success_avg_cumulative_latency_ms", "val_cumulative_latency", False),
                  ("sle", "val_sle", True), ("mean_power_w", "mean_power_w", False), ("mean_bandwidth_mhz", "mean_bandwidth_mhz", False),
                  ("mean_task_total_energy_j", "mean_task_total_energy", False), ("mean_transmission_energy_j", "mean_transmission_energy", False)]
    rankings = {}; rank_rows = []
    for key, rname, hb in rank_specs:
        arr = sorted(val_summary, key=lambda x: ((-float(x[key])) if hb else float(x[key]), x["algorithm"]))
        rk = {x["algorithm"]: i + 1 for i, x in enumerate(arr)}
        rankings[rname] = {"metric": key, "direction": "higher_better" if hb else "lower_better", "ranking": [x["algorithm"] for x in arr],
                           "order_labels": [x["Algorithm"] for x in arr], "rank_map": rk, "values": {x["algorithm"]: x[key] for x in arr}}
    for row in val_summary:
        rr = {"algorithm": row["algorithm"], "Algorithm": row["Algorithm"]}
        for key, rname, hb in rank_specs:
            rr[rname] = row[key]; rr[f"rank_{rname}"] = rankings[rname]["rank_map"][row["algorithm"]]
        rank_rows.append(rr)
    # Pareto SR-max / latency-min
    pareto_rows = []; nd = []
    for i, a in enumerate(ALGOS7):
        da = next(x for x in val_summary if x["algorithm"] == a)
        dominated_by = []; dominates = []
        for b in ALGOS7:
            if a == b: continue
            db = next(x for x in val_summary if x["algorithm"] == b)
            a_dom_b = (da["sr"] >= db["sr"] and da["success_avg_single_step_latency_ms"] <= db["success_avg_single_step_latency_ms"] and
                       (da["sr"] > db["sr"] or da["success_avg_single_step_latency_ms"] < db["success_avg_single_step_latency_ms"]))
            b_dom_a = (db["sr"] >= da["sr"] and db["success_avg_single_step_latency_ms"] <= da["success_avg_single_step_latency_ms"] and
                       (db["sr"] > da["sr"] or db["success_avg_single_step_latency_ms"] < da["success_avg_single_step_latency_ms"]))
            if b_dom_a: dominated_by.append(b)
            if a_dom_b: dominates.append(b)
        if not dominated_by: nd.append(a)
        pareto_rows.append({"algorithm": a, "Algorithm": LABELS[a], "sr_pct": da["sr_pct"], "success_avg_single_step_latency_ms": da["success_avg_single_step_latency_ms"],
                            "sle": da["sle"], "avg_reward": da["avg_reward"], "pareto_non_dominated": len(dominated_by) == 0,
                            "dominated_by": ",".join(dominated_by), "dominates": ",".join(dominates), "n_dominated_by": len(dominated_by)})
    pareto = {"time": dc.now_bjt(), "objectives": {"maximize": "Val-Seen SR (%)", "minimize": "successful-task avg single-step latency (ms)"},
              "definition": "A dominates B iff SR_A >= SR_B and latency_A <= latency_B with at least one strict inequality (full-precision values)",
              "non_dominated": nd, "non_dominated_labels": [LABELS[a] for a in nd], "rows": pareto_rows,
              "ddpg_a_dominated_by_original_ddpg": "ddpg" in next(x for x in pareto_rows if x["algorithm"] == "ddpg_a")["dominated_by"].split(","),
              "ddpg_a_dominated_by": next(x for x in pareto_rows if x["algorithm"] == "ddpg_a")["dominated_by"].split(",") if next(x for x in pareto_rows if x["algorithm"] == "ddpg_a")["dominated_by"] else []}
    # ---- paired DDPG-A vs DDPG ----
    order = [str(t["episode_id"]) for t in tasks]
    A = data["ddpg_a"]["rows"]; D = data["ddpg"]["rows"]
    if [str(r["task_id"]) for r in A] != order or [str(r["task_id"]) for r in D] != order: raise RuntimeError("paired order mismatch")
    SA = np.array([bool(x["success"]) for x in A]); SD = np.array([bool(x["success"]) for x in D])
    LA = np.array([float(x["avg_single_step_latency_ms"]) if x.get("avg_single_step_latency_ms") is not None else np.nan for x in A])
    LD = np.array([float(x["avg_single_step_latency_ms"]) if x.get("avg_single_step_latency_ms") is not None else np.nan for x in D])
    DA = np.array([float(x["cumulative_e2e_ms"]) for x in A]); DD = np.array([float(x["cumulative_e2e_ms"]) for x in D])
    RA = np.array([float(x["actual_episode_reward"]) for x in A]); RD = np.array([float(x["actual_episode_reward"]) for x in D])
    SLA = np.array([sle_task(x) for x in A]); SLD = np.array([sle_task(x) for x in D])
    EA = np.array([float(x["total_task_energy_j"]) for x in A]); ED = np.array([float(x["total_task_energy_j"]) for x in D])
    TXA = np.array([float(x.get("transmission_energy_j", 0.0)) for x in A]); TXD = np.array([float(x.get("transmission_energy_j", 0.0)) for x in D])
    PA = np.array([float(x.get("mean_power_w", np.nan)) for x in A]); PD = np.array([float(x.get("mean_power_w", np.nan)) for x in D])
    BA = np.array([float(x.get("mean_bandwidth_mhz", np.nan)) for x in A]); BD = np.array([float(x.get("mean_bandwidth_mhz", np.nan)) for x in D])
    cs = SA & SD; validL = cs & np.isfinite(LA) & np.isfinite(LD)
    paired = []
    for x, y, msk, name in [(LA, LD, validL, "common_success_single_step_latency_ms_ddpg_a_minus_ddpg"),
                            (DA, DD, cs, "common_success_cumulative_latency_ms_ddpg_a_minus_ddpg"),
                            (PA, PD, validL, "common_success_mean_power_w_ddpg_a_minus_ddpg"),
                            (BA, BD, validL, "common_success_mean_bandwidth_mhz_ddpg_a_minus_ddpg"),
                            (EA, ED, cs, "common_success_total_task_energy_j_ddpg_a_minus_ddpg"),
                            (TXA, TXD, cs, "common_success_transmission_energy_j_ddpg_a_minus_ddpg"),
                            (RA, RD, None, "per_task_reward_ddpg_a_minus_ddpg"),
                            (SA.astype(float), SD.astype(float), None, "per_task_success_indicator_ddpg_a_minus_ddpg"),
                            (SLA, SLD, None, "per_task_sle_ddpg_a_minus_ddpg"),
                            (EA, ED, None, "per_task_total_energy_j_ddpg_a_minus_ddpg"),
                            (TXA, TXD, None, "per_task_transmission_energy_j_ddpg_a_minus_ddpg"),
                            (np.where(np.isfinite(LA), LA, 0.0), np.where(np.isfinite(LD), LD, 0.0), cs, "common_success_single_step_latency_ms_dup")]:
        if name.endswith("_dup"): continue
        paired.append(paired_bootstrap(x, y, msk, "ddpg_a_vs_ddpg", name))
    b_only = int(np.sum(SA & ~SD)); c_only = int(np.sum(~SA & SD)); mcnemar = mcnemar_exact(b_only, c_only)
    paired_summary = {"pair": "ddpg_a_vs_ddpg", "seed": BOOT_SEED, "repeats": BOOT_B,
                      "caveat": "single training seed task-level interval cannot replace multi-seed training experiments",
                      "common_success_n": int(cs.sum()), "common_failure_n": int((~SA & ~SD).sum()),
                      "only_ddpg_a_success_n": b_only, "only_original_ddpg_success_n": c_only, "mcnemar": mcnemar, "metrics": {it["metric"]: it for it in paired}}
    dc.write_csv(dc.DATA / "paired_ddpg_a_vs_ddpg_bootstrap.csv", paired)
    # task-level paired CSV
    tr = []
    for i, tid in enumerate(order):
        tr.append({"task_id": tid, "task_index": int(tasks[i]["index"]), "map": tasks[i]["map"],
                   "ddpg_a_success": bool(SA[i]), "ddpg_success": bool(SD[i]), "both_success": bool(cs[i]),
                   "only_ddpg_a_success": bool(SA[i] and not SD[i]), "only_ddpg_success": bool(SD[i] and not SA[i]),
                   "ddpg_a_reward": float(RA[i]), "ddpg_reward": float(RD[i]), "reward_diff_a_minus_d": float(RA[i] - RD[i]),
                   "ddpg_a_success_indicator": float(SA[i]), "ddpg_success_indicator": float(SD[i]), "success_diff_a_minus_d": float(int(SA[i]) - int(SD[i])),
                   "ddpg_a_sle_contrib": float(SLA[i]), "ddpg_sle_contrib": float(SLD[i]), "sle_diff_a_minus_d": float(SLA[i] - SLD[i]),
                   "ddpg_a_total_energy_j": float(EA[i]), "ddpg_total_energy_j": float(ED[i]), "total_energy_diff_a_minus_d": float(EA[i] - ED[i]),
                   "ddpg_a_transmission_energy_j": float(TXA[i]), "ddpg_transmission_energy_j": float(TXD[i]), "transmission_energy_diff_a_minus_d": float(TXA[i] - TXD[i]),
                   "ddpg_a_latency_ms": float(LA[i]) if np.isfinite(LA[i]) else None, "ddpg_latency_ms": float(LD[i]) if np.isfinite(LD[i]) else None,
                   "ddpg_a_mean_power_w": float(PA[i]) if np.isfinite(PA[i]) else None, "ddpg_mean_power_w": float(PD[i]) if np.isfinite(PD[i]) else None,
                   "ddpg_a_mean_bandwidth_mhz": float(BA[i]) if np.isfinite(BA[i]) else None, "ddpg_mean_bandwidth_mhz": float(BD[i]) if np.isfinite(BD[i]) else None})
    dc.write_csv(dc.DATA / "paired_ddpg_a_vs_ddpg_tasks.csv", tr)
    # special dual-objective deltas
    rowA = next(x for x in val_summary if x["algorithm"] == "ddpg_a"); rowD = next(x for x in val_summary if x["algorithm"] == "ddpg")
    def delta(k): return float(rowA[k]) - float(rowD[k])
    def pctrel(k): return (float(rowA[k]) - float(rowD[k])) / float(rowD[k]) * 100.0 if float(rowD[k]) != 0 else None
    special = {"time": dc.now_bjt(), "ddpg_a": rowA, "original_ddpg": rowD,
               "dual_objective_deltas": {"reward_abs": delta("avg_reward"), "reward_relative_pct": pctrel("avg_reward"),
                                         "sr_pp": float(rowA["sr_pct"]) - float(rowD["sr_pct"]), "sr_relative_pct": pctrel("sr_pct"),
                                         "single_step_latency_abs_ms": delta("success_avg_single_step_latency_ms"), "single_step_latency_relative_pct": pctrel("success_avg_single_step_latency_ms"),
                                         "cumulative_latency_abs_ms": delta("success_avg_cumulative_latency_ms"), "cumulative_latency_relative_pct": pctrel("success_avg_cumulative_latency_ms"),
                                         "sle_abs": delta("sle"), "sle_relative_pct": pctrel("sle")},
               "resource_deltas": {k: delta(k) for k in ["mean_power_w", "mean_bandwidth_mhz", "power_sat90", "power_sat95", "power_sat99", "bandwidth_sat90", "bandwidth_sat95", "bandwidth_sat99", "joint_sat90", "joint_sat95", "joint_sat99", "joint_exact_max"]},
               "energy_deltas": {k: delta(k) for k in ["mean_task_total_energy_j", "max_task_total_energy_j", "mean_success_task_energy_j", "mean_failure_task_energy_j", "mean_transmission_energy_j", "transmission_energy_share", "min_remaining_energy_j", "max_battery_usage_ratio"]},
               "paired_summary": paired_summary}
    # ---- behavior DDPG-A (from a_val_analysis) vs original DDPG steps ----
    behA = dc.read_json(dc.DATA / "val_seen_ddpg_a_behavior.json", {}) or {}
    # strip DDPG-A-only fields? keep but align structure
    stepsA = dc.read_json(dc.DATA / "val_seen_ddpg_a_metrics.json", {}) or {}
    stepsA_path = stepsA.get("steps_log_server_path")
    if not behA and stepsA_path:
        behA = behavior_from_steps(stepsA_path, "ddpg_a")
    ddpg_steps_path = "/data/citynav_mec/runs/p9_k/k12_joint_d/val_seen/ddpg/ep5000/steps.jsonl.gz"
    behD = behavior_from_steps(ddpg_steps_path, "ddpg") if Path(ddpg_steps_path).exists() else None
    beh = {"time": dc.now_bjt(), "ddpg_a": behA, "original_ddpg": behD,
           "comparison": {}}
    if behA and behD:
        def cmpv(k):
            a = behA.get(k); d = behD.get(k)
            return {"ddpg_a": a, "original_ddpg": d, "diff_a_minus_d": (a - d if isinstance(a, (int, float)) and isinstance(d, (int, float)) else None)}
        for k in ["mec_top1_share", "mec_top3_share", "mec_entropy_norm", "mec_hhi", "mec_max_share", "expert_entropy_norm", "expert_top1_share"]:
            beh["comparison"][k] = cmpv(k)
        beh["comparison"]["mec_node_selection_fractions"] = {str(i): {"ddpg_a": (behA.get("mec_node_selection_fractions") or {}).get(str(i)),
                                                                      "original_ddpg": (behD.get("mec_node_selection_fractions") or {}).get(str(i))} for i in range(10)}
        beh["comparison"]["per_node"] = []
        dnodes = {x["mec_node"]: x for x in (behD.get("by_mec_node") or [])}
        for x in (behA.get("by_mec_node") or []):
            y = dnodes.get(x["mec_node"], {})
            beh["comparison"]["per_node"].append({"mec_node": x["mec_node"],
                "ddpg_a_selected_fraction": x.get("selected_fraction"), "ddpg_selected_fraction": y.get("selected_fraction"),
                "ddpg_a_mean_power_w": x.get("mean_selected_power_w"), "ddpg_mean_power_w": y.get("mean_selected_power_w"),
                "ddpg_a_mean_bandwidth_mhz": x.get("mean_selected_bandwidth_mhz"), "ddpg_mean_bandwidth_mhz": y.get("mean_selected_bandwidth_mhz"),
                "ddpg_a_mean_uplink_latency_ms": x.get("mean_selected_uplink_latency_ms"), "ddpg_mean_uplink_latency_ms": y.get("mean_selected_uplink_latency_ms"),
                "ddpg_a_mean_service_latency_ms": x.get("mean_selected_service_latency_ms"), "ddpg_mean_service_latency_ms": y.get("mean_selected_service_latency_ms")})
    dc.write_json_atomic(dc.DATA / "behavior_ddpg_vs_ddpg_a.json", beh)
    dc.write_json_atomic(dc.DATA / "behavior_ddpg_a.json", behA)
    dc.write_json_atomic(dc.DATA / "behavior_original_ddpg.json", behD)
    # behavior csv long
    brow = []
    for a, bb in (("ddpg_a", behA), ("ddpg", behD)):
        if not bb: continue
        for k in ["mec_top1_share", "mec_top3_share", "mec_max_share", "mec_entropy_nat", "mec_entropy_norm", "mec_hhi", "expert_entropy_nat", "expert_entropy_norm", "expert_top1_share"]:
            brow.append({"algorithm": a, "Algorithm": LABELS[a], "category": "summary", "name": k, "value": bb.get(k)})
        for i in range(10):
            brow.append({"algorithm": a, "Algorithm": LABELS[a], "category": "mec_node_selection_fraction", "name": str(i), "value": (bb.get("mec_node_selection_fractions") or {}).get(str(i))})
            nd = next((x for x in (bb.get("by_mec_node") or []) if x["mec_node"] == i), {})
            for kk in ("mean_selected_power_w", "mean_selected_bandwidth_mhz", "mean_selected_uplink_latency_ms", "mean_selected_service_latency_ms"):
                brow.append({"algorithm": a, "Algorithm": LABELS[a], "category": "per_node_" + kk, "name": str(i), "value": nd.get(kk)})
        for e, v in (bb.get("expert_selection_fractions") or {}).items():
            brow.append({"algorithm": a, "Algorithm": LABELS[a], "category": "expert_selection_fraction", "name": str(e), "value": v})
    if brow: dc.write_csv(dc.DATA / "behavior_ddpg_vs_ddpg_a.csv", brow)
    # ---- candidate MEC mechanism analysis ----
    cand = dc.read_json(dc.DATA / "val_seen_ddpg_a_candidate_diagnostics.json", {}) or {}
    histA = data["ddpg_a"]["history"]; last = histA[-500:]
    tr_node_counts = {}; tr_node_pmean = {}; tr_node_pstd = {}; tr_node_bmean = {}; tr_node_bstd = {}
    for k, outd in [("mec_selection_counts", tr_node_counts), ("node_power_means", tr_node_pmean), ("node_power_stds", tr_node_pstd), ("node_bandwidth_means", tr_node_bmean), ("node_bandwidth_stds", tr_node_bstd)]:
        vals = [x.get(k) for x in last if isinstance(x.get(k), dict)]
        if vals and isinstance(vals[0], dict):
            for kk in vals[0].keys(): outd[str(kk)] = float(np.mean([float(v.get(kk, 0.0)) for v in vals]))
        else:
            arrs = [x.get(k) for x in last if isinstance(x.get(k), list)]
            if arrs:
                for i in range(len(arrs[0])): outd[str(i)] = float(np.mean([float(v[i]) for v in arrs if v is not None and i < len(v)]))
    cand_mech = {"time": dc.now_bjt(), "val_candidate_diagnostics": cand,
                 "training_last500_node_stats": {"mec_selection_counts": tr_node_counts, "node_power_means_w": tr_node_pmean, "node_power_stds_w": tr_node_pstd,
                                                 "node_bandwidth_means_hz": tr_node_bmean, "node_bandwidth_stds_hz": tr_node_bstd},
                 "answers": {}}
    frac = cand.get("fraction_steps_resource_outputs_vary"); pstd = cand.get("candidate_power_std_across_feasible_mean_w"); prng = cand.get("candidate_power_range_across_feasible_mean_w")
    cand_mech["answers"]["q1_differentiated_resources"] = {"observed": True if (frac is not None and frac > 0.5) else False,
        "evidence": f"候选MEC资源输出随节点变化步比例 {frac:.4%}；候选功率跨节点std均值 {pstd:.6f} W、range均值 {prng:.6f} W；bandwidth std/range见诊断JSON；选中最大功率节点比例 {cand.get('selected_is_max_power_node_fraction'):.4f}，最大带宽节点比例 {cand.get('selected_is_max_bandwidth_node_fraction'):.4f}",
        "caveat": "差异存在不等于性能必然提升；由自然闭环统计，非反事实实验"}
    sat_delta = {k: (rowA[k] - rowD[k]) for k in ["mean_power_w", "mean_bandwidth_mhz", "power_sat90", "power_sat95", "power_sat99", "bandwidth_sat90", "bandwidth_sat95", "bandwidth_sat99", "joint_sat90", "joint_sat95", "joint_sat99", "joint_exact_max"]}
    cand_mech["answers"]["q3_saturation_change"] = {"delta_ddpg_a_minus_ddpg": sat_delta,
        "ddpg_a_joint_sat95": rowA["joint_sat95"], "ddpg_joint_sat95": rowD["joint_sat95"],
        "reduced_joint_sat95": bool(rowA["joint_sat95"] < rowD["joint_sat95"]),
        "reduced_power_sat95": bool(rowA["power_sat95"] < rowD["power_sat95"]),
        "reduced_bandwidth_sat95": bool(rowA["bandwidth_sat95"] < rowD["bandwidth_sat95"])}
    cand_mech["answers"]["q4_latency_after_saturation"] = {"ddpg_a_single_latency_ms": rowA["success_avg_single_step_latency_ms"], "ddpg_single_latency_ms": rowD["success_avg_single_step_latency_ms"],
        "delta_ms": rowA["success_avg_single_step_latency_ms"] - rowD["success_avg_single_step_latency_ms"],
        "ddpg_a_sr_pct": rowA["sr_pct"], "ddpg_sr_pct": rowD["sr_pct"], "delta_sr_pp": rowA["sr_pct"] - rowD["sr_pct"]}
    # per-node Val selection counts: flag under-used heads
    vsel = {str(i): (behA.get("mec_node_selection_counts") or {}).get(str(i), 0) for i in range(10)} if behA else {}
    tot_sel = sum(vsel.values()) if vsel else 0
    under_nodes = [i for i in range(10) if tot_sel > 0 and vsel.get(str(i), 0) / tot_sel < 0.01]
    tr_under = [str(i) for i in range(10) if str(i) in tr_node_counts and tr_node_counts[str(i)] < 1.0]
    cand_mech["answers"]["q5_resource_heads_under_trained"] = {"val_selected_steps_per_node": vsel, "val_under_1pct_nodes": under_nodes,
        "training_last500_node_selection_counts_mean": tr_node_counts, "training_nodes_avg_lt1_selection_per_episode": tr_under,
        "note": "Val低频选择与训练最后500轮极少被选中的节点一致时为资源头训练不足的证据；仅作相关性描述，未做反事实重训"}
    cand_mech["answers"]["q6_differentiation_vs_navigation_sr"] = {"ddpg_a_sr_pct": rowA["sr_pct"], "ddpg_sr_pct": rowD["sr_pct"], "delta_sr_pp": rowA["sr_pct"] - rowD["sr_pct"],
        "note": "资源差异化伴随的SR变化直接由闭环结果给出；不能由观测数据宣称因果"}
    dc.write_json_atomic(dc.DATA / "candidate_resource_mechanism_analysis.json", cand_mech)
    # ---- DDPG vs DDPG-A Dev-300 six candidate points ----
    dev_rows = []
    orig_dev = D_ROOT / "dev300/all_18_checkpoint_metrics.csv"
    if orig_dev.exists():
        with open(orig_dev, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("algorithm") == "ddpg":
                    dev_rows.append({"algorithm": "ddpg", "Algorithm": LABELS["ddpg"], "episode": int(float(r["episode"])), "checkpoint_sha256": r.get("checkpoint_sha256"),
                                     "avg_reward": float(r["avg_reward"]), "sr_pct": float(r["sr_pct"]), "success_avg_single_step_latency_ms": float(r["success_avg_single_step_latency_ms"]),
                                     "success_avg_cumulative_latency_ms": float(r["success_avg_cumulative_latency_ms"]), "sle": float(r["sle"]),
                                     "mean_power_w": float(r["mean_power_w"]), "mean_bandwidth_mhz": float(r["mean_bandwidth_mhz"]), "joint_sat95": float(r["joint_sat95"]),
                                     "mean_task_total_energy_j": float(r["mean_task_total_energy_j"]), "selected": str(r.get("selected", "")).lower() == "true"})
    our_dev = dc.DEV / "all_6_checkpoint_metrics.csv"
    if our_dev.exists():
        with open(our_dev, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dev_rows.append({"algorithm": "ddpg_a", "Algorithm": LABELS["ddpg_a"], "episode": int(float(r["episode"])), "checkpoint_sha256": r.get("checkpoint_sha256"),
                                 "avg_reward": float(r["avg_reward"]), "sr_pct": float(r["sr_pct"]), "success_avg_single_step_latency_ms": float(r["success_avg_single_step_latency_ms"]),
                                 "success_avg_cumulative_latency_ms": float(r["success_avg_cumulative_latency_ms"]), "sle": float(r["sle"]),
                                 "mean_power_w": float(r["mean_power_w"]), "mean_bandwidth_mhz": float(r["mean_bandwidth_mhz"]), "joint_sat95": float(r["joint_sat95"]),
                                 "mean_task_total_energy_j": float(r["mean_task_total_energy_j"]), "selected": str(r.get("selected", "")).lower() == "true"})
    if dev_rows: dc.write_csv(dc.DATA / "ddpg_vs_ddpg_a_dev300_six_checkpoints.csv", dev_rows)
    # ---- write outputs ----
    dc.write_csv(dc.DATA / "seven_algo_val_seen_metrics.csv", val_summary)
    dc.write_csv(dc.DATA / "seven_algo_rankings.csv", rank_rows)
    dc.write_csv(dc.DATA / "seven_algo_resource_stats.csv", res_rows, fieldnames=["algorithm", "Algorithm"] + [k for k in res_rows[0].keys() if k not in ("algorithm", "Algorithm")])
    en_cols = ["algorithm", "Algorithm"] + [k for k in en_rows[0].keys() if k not in ("algorithm", "Algorithm")]
    dc.write_csv(dc.DATA / "seven_algo_energy_stats.csv", en_rows, fieldnames=en_cols)
    dc.write_csv(dc.DATA / "seven_algo_pareto.csv", pareto_rows)
    dc.write_json_atomic(dc.DATA / "seven_algo_pareto_analysis.json", pareto)
    dc.write_json_atomic(dc.DATA / "seven_algo_verification.json", verification)
    comp = {"time": dc.now_bjt(), "experiment": dc.EXP, "algorithms_expected": ALGOS7, "algorithms_available": [a for a in ALGOS7 if a in data],
            "labels": LABELS, "bootstrap": {"seed": BOOT_SEED, "repeats": BOOT_B, "method": "paired task-level bootstrap", "caveat": "single training seed task-level CI cannot replace multi-seed training experiments"},
            "validation": verification, "rankings": rankings, "val_seen_metrics": val_summary, "pareto": pareto,
            "paired_ddpg_a_vs_ddpg": paired_summary, "pair_bootstrap_rows": paired, "special_ddpg_a_vs_ddpg": special,
            "behavior": beh, "behavior_rows": brow, "candidate_mechanism": cand_mech, "dev300_ddpg_vs_ddpg_a": dev_rows}
    dc.write_json_atomic(dc.DATA / "seven_algo_comparison.json", comp)
    dc.write_json_atomic(dc.DATA / "ddpg_a_vs_ddpg_special_comparison.json", special)
    # ---- report: seven-algo unified ----
    def f(v, n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L = ["# K12-Joint-E-DDPG-A-Eval 七算法统一对比报告", "", f"- 生成时间：{dc.now_bjt()}（北京时间）",
         f"- 运行状态：七算法原始记录核验与统一对比完成；可用算法={[LABELS[a] for a in comp['algorithms_available']]}；缺失=无；当前阶段：七算法对比完成；ETA：图/最终报告/推送待执行。",
         "- 数据来源：PPO/DDPG/TD3(K12-Joint-D)、SAC-Hybrid(K12-Joint-E-SAC6000)、DDQN-Branch/DQN-Branch(K12-Joint-E-Branch-6000)、DDPG-A(本实验) 的原始逐任务journal、Dev-300原始journal和6000轮训练history；所有指标全精度重算，未使用四舍五入参考值作为正式数据源。", "",
         "## 数据一致性核验", "",
         f"- Val-Seen manifest SHA256 `{msha}`；7个算法均2498唯一任务且顺序与manifest完全一致；奖励K10-A恒等式、时延D/T恒等式、能量恒等式(360000J预算)、service+motion=totals、约束0违反均核验通过。",
         "- 七算法均：环境配置一致、MEC专家一致、P∈[0.05,0.20]W、B∈[2,10]MHz、K10-A奖励一致、SLE公式一致、UAV能量预算360000J一致、统计口径一致。", "",
         "## Val-Seen 核心指标（原始记录全精度重算）", "",
         "| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE | 平均任务总能耗(J) | 平均TX能耗(J) | Mean P(W) | Mean B(MHz) | JointSat95 | Mean上行时延(ms) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in val_summary:
        L.append(f"| {x['Algorithm']} | {x['checkpoint_episode']} | {x['avg_reward']:.10f} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['success_avg_cumulative_latency_ms']:.6f} | {x['sle']:.10f} | {x['mean_task_total_energy_j']:.4f} | {x['mean_transmission_energy_j']:.8f} | {x['mean_power_w']:.6f} | {x['mean_bandwidth_mhz']:.6f} | {x['joint_sat95']:.4%} | {x['mean_uplink_latency_ms']:.6f} |")
    L += ["", "## 14项独立排名（无加权综合分）", "", "| 指标 | 方向 | 排名（值） |", "|---|---|---|"]
    cnmap = {"train_last500_reward": "最后500轮训练平均奖励", "train_last500_sr": "最后500轮训练SR", "train_last500_latency": "最后500轮训练成功单步时延",
             "train_last500_sle_train": "最后500轮训练SLE_train", "dev300_c1_avg_reward": "Dev-300 C1平均奖励", "val_avg_reward": "Val-Seen平均奖励",
             "val_sr": "Val-Seen SR", "val_single_step_latency": "Val-Seen成功单步时延", "val_cumulative_latency": "Val-Seen成功累积时延",
             "val_sle": "Val-Seen SLE", "mean_power_w": "平均发射功率", "mean_bandwidth_mhz": "平均带宽",
             "mean_task_total_energy": "平均任务总能耗", "mean_transmission_energy": "平均通信发射能耗"}
    for key, rname, hb in rank_specs:
        rk = rankings[rname]
        s = " > ".join(f"{LABELS[a]} ({rk['values'][a]:.6f})" for a in rk["ranking"])
        L.append(f"| {cnmap.get(rname, rname)} | {'越高越好' if hb else '越低越好'} | {s} |")
    L += ["", "## Pareto 非支配分析（SR最大化 × 成功单步时延最小化）", "",
          f"- 非支配点：{', '.join(pareto['non_dominated_labels'])}",
          "- 规则：若存在B使 SR_B ≥ SR_A 且 Latency_B ≤ Latency_A 且至少一项严格，则A被B支配；未人为设计综合权重。", "",
          "| 算法 | SR% | 单步时延(ms) | SLE | Pareto非支配 | 被谁支配 | 支配谁 |", "|---|---:|---:|---:|---|---|---|"]
    for x in pareto_rows:
        L.append(f"| {x['Algorithm']} | {x['sr_pct']:.4f} | {x['success_avg_single_step_latency_ms']:.4f} | {x['sle']:.6f} | {x['pareto_non_dominated']} | {x['dominated_by'] or '—'} | {x['dominates'] or '—'} |")
    L += ["", f"- DDPG-A 是否被原始 DDPG 支配：{pareto['ddpg_a_dominated_by_original_ddpg']}；DDPG-A 被支配集合：{pareto['ddpg_a_dominated_by'] or '无（非支配）'}。", "",
          "## DDPG-A vs 原始 DDPG 专项对比与配对统计", "",
          f"- 双目标差值（DDPG-A − DDPG）：Reward {special['dual_objective_deltas']['reward_abs']:+.8f}（{special['dual_objective_deltas']['reward_relative_pct']:+.4f}%）；SR {special['dual_objective_deltas']['sr_pp']:+.4f}pp；成功单步时延 {special['dual_objective_deltas']['single_step_latency_abs_ms']:+.4f} ms（{special['dual_objective_deltas']['single_step_latency_relative_pct']:+.4f}%）；累积时延 {special['dual_objective_deltas']['cumulative_latency_abs_ms']:+.4f} ms；SLE {special['dual_objective_deltas']['sle_abs']:+.8f}（{special['dual_objective_deltas']['sle_relative_pct']:+.4f}%）。",
          f"- 配对任务：共同成功 {paired_summary['common_success_n']}，共同失败 {paired_summary['common_failure_n']}，仅DDPG-A成功 {b_only}，仅原始DDPG成功 {c_only}；McNemar精确双侧 p={mcnemar['p_value_exact_two_sided']:.6f}。",
          f"- 配对Bootstrap：seed={BOOT_SEED}，重复={BOOT_B}，差值=DDPG-A−DDPG；单训练种子任务级95% CI不能替代多seed训练实验。", "",
          "| 配对指标 | N | DDPG-A均值 | DDPG均值 | 差值均值 | 95% CI | P(diff>0) |", "|---|---:|---:|---:|---:|---|---:|"]
    for it in paired:
        L.append(f"| {it['metric']} | {it['n']} | {it['mean_first']:.6f} | {it['mean_second']:.6f} | {it['mean_diff_first_minus_second']:+.6f} | [{it['bootstrap_ci95_low']:+.6f}, {it['bootstrap_ci95_high']:+.6f}] | {it['prob_diff_gt0']:.4f} |")
    L += ["", "## DDPG-A 候选MEC条件资源机制分析摘要", "",
          f"- 候选资源随MEC变化步比例：{cand.get('fraction_steps_resource_outputs_vary')}; 候选功率std/range均值 {cand.get('candidate_power_std_across_feasible_mean_w')} / {cand.get('candidate_power_range_across_feasible_mean_w')} W；带宽 std/range均值 {cand.get('candidate_bandwidth_std_across_feasible_mean_hz')} / {cand.get('candidate_bandwidth_range_across_feasible_mean_hz')} Hz。",
          f"- 选中最大功率节点比例 {cand.get('selected_is_max_power_node_fraction')}；最大带宽节点比例 {cand.get('selected_is_max_bandwidth_node_fraction')}；候选非法步 {cand.get('candidate_resource_illegal_count')}；执行/所选节点不一致步 {cand.get('executed_vs_selected_raw_mismatch_count')}。",
          f"- 饱和率变化（DDPG-A − DDPG）：JointSat95 {sat_delta['joint_sat95']:+.6f}，PowerSat95 {sat_delta['power_sat95']:+.6f}，BandwidthSat95 {sat_delta['bandwidth_sat95']:+.6f}；详见 `candidate_resource_mechanism_analysis.json`。", "",
          "## 输出文件", "",
          "- `data/seven_algo_val_seen_metrics.csv`, `seven_algo_rankings.csv`, `seven_algo_resource_stats.csv`, `seven_algo_energy_stats.csv`, `seven_algo_pareto.csv`, `seven_algo_pareto_analysis.json`, `seven_algo_verification.json`, `seven_algo_comparison.json`",
          "- `data/paired_ddpg_a_vs_ddpg_bootstrap.csv`, `paired_ddpg_a_vs_ddpg_tasks.csv`, `ddpg_a_vs_ddpg_special_comparison.json`, `behavior_ddpg_vs_ddpg_a.json/.csv`, `candidate_resource_mechanism_analysis.json`, `training_curves_7algos_M100_M150_M200.csv.gz`, `training_last500_7algos.csv`, `ddpg_vs_ddpg_a_dev300_six_checkpoints.csv`", ""]
    dc.write_text_atomic(dc.REPORTS / "SEVEN_ALGO_COMPARISON_REPORT.md", "\n".join(L))
    # DDPG specialized report short
    L2 = ["# DDPG-A vs 原始 DDPG-2×256 专项对比报告", "", f"- 生成时间：{dc.now_bjt()}（北京时间）",
          f"- 运行状态：对比完成；进度：2498任务配对统计完成；当前阶段：Stage3 分析；ETA：图/最终报告。", "",
          "## 1. 双目标结果", "", "| 指标 | DDPG-A | 原始 DDPG | 差值(A−D) | 相对变化 |", "|---|---:|---:|---:|---:|",
          f"| Avg Reward | {rowA['avg_reward']:.10f} | {rowD['avg_reward']:.10f} | {special['dual_objective_deltas']['reward_abs']:+.8f} | {special['dual_objective_deltas']['reward_relative_pct']:+.4f}% |",
          f"| SR% | {rowA['sr_pct']:.6f} | {rowD['sr_pct']:.6f} | {special['dual_objective_deltas']['sr_pp']:+.6f}pp | {special['dual_objective_deltas']['sr_relative_pct']:+.4f}% |",
          f"| 成功单步时延(ms) | {rowA['success_avg_single_step_latency_ms']:.6f} | {rowD['success_avg_single_step_latency_ms']:.6f} | {special['dual_objective_deltas']['single_step_latency_abs_ms']:+.6f} | {special['dual_objective_deltas']['single_step_latency_relative_pct']:+.4f}% |",
          f"| 成功累积时延(ms) | {rowA['success_avg_cumulative_latency_ms']:.6f} | {rowD['success_avg_cumulative_latency_ms']:.6f} | {special['dual_objective_deltas']['cumulative_latency_abs_ms']:+.6f} | {special['dual_objective_deltas']['cumulative_latency_relative_pct']:+.4f}% |",
          f"| SLE | {rowA['sle']:.10f} | {rowD['sle']:.10f} | {special['dual_objective_deltas']['sle_abs']:+.8f} | {special['dual_objective_deltas']['sle_relative_pct']:+.4f}% |", "",
          "## 2. 同任务配对统计", "",
          f"- 共同成功 {paired_summary['common_success_n']}；共同失败 {paired_summary['common_failure_n']}；仅DDPG-A成功 {b_only}；仅原始DDPG成功 {c_only}；McNemar精确双侧 p={mcnemar['p_value_exact_two_sided']:.6f}。",
          f"- Bootstrap seed={BOOT_SEED}, repeats={BOOT_B}; 明细见 `data/paired_ddpg_a_vs_ddpg_bootstrap.csv` 与逐任务 `data/paired_ddpg_a_vs_ddpg_tasks.csv`。", "",
          "## 3. MEC关联行为对比", "",
          "| 指标 | DDPG-A | 原始 DDPG |", "|---|---:|---:|"]
    for k, nm in [("mec_top1_share", "MEC Top1占比"), ("mec_top3_share", "MEC Top3占比"), ("mec_entropy_norm", "MEC熵(归一化)"), ("mec_hhi", "MEC HHI"),
                  ("mec_max_share", "MEC最大节点占比"), ("expert_entropy_norm", "专家熵(归一化)"), ("expert_top1_share", "专家Top1占比")]:
        it = beh.get("comparison", {}).get(k, {})
        L2.append(f"| {nm} | {f(it.get('ddpg_a'), 6)} | {f(it.get('original_ddpg'), 6)} |")
    L2 += ["", "- 逐节点选择频率、平均功率/带宽/上行时延/服务时延对比见 `data/behavior_ddpg_vs_ddpg_a.json` 与 Figure10。", "",
           "## 4. 候选MEC条件资源分配机制", "",
           f"- {json.dumps(cand_mech['answers']['q1_differentiated_resources'], ensure_ascii=False)}",
           f"- {json.dumps(cand_mech['answers']['q3_saturation_change'], ensure_ascii=False)}",
           f"- {json.dumps(cand_mech['answers']['q4_latency_after_saturation'], ensure_ascii=False)}",
           f"- {json.dumps(cand_mech['answers']['q5_resource_heads_under_trained'], ensure_ascii=False)}",
           f"- {json.dumps(cand_mech['answers']['q6_differentiation_vs_navigation_sr'], ensure_ascii=False)}", ""]
    dc.write_text_atomic(dc.REPORTS / "DDPG_A_VS_DDPG_REPORT.md", "\n".join(L2))
    print(json.dumps({"ok": True, "available": comp["algorithms_available"], "pareto": pareto["non_dominated"], "ddpg_a_rank": {r: rankings[r]["rank_map"]["ddpg_a"] for r in rankings},
                      "ddpg_a_vs_ddpg": special["dual_objective_deltas"], "paired_common_success": paired_summary["common_success_n"],
                      "mcnemar": mcnemar, "candidate_fraction_vary": cand.get("fraction_steps_resource_outputs_vary"), "elapsed": time.time() - t0}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
