#!/usr/bin/env python3
"""Master trajectory analysis for K11-A-PPO-Diagnostic.

Reads frozen Dev-300 trajectory logs (deterministic checkpoints, stochastic
ep6000, PPO-SEML) and historical rollout-buffer audit, and computes:
- reward decomposition/identity consistency checks
- dual-objective returns distributions by progress/checkpoint/task length
- original GAE statistics and lambda sensitivity
- critic value-error diagnostics (checkpoint/progress/groups/calibration)
- same-expert latency regret, physical dominance violation, prior agreement

No model updates; all statistics are offline diagnostics.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
from scipy import stats


def progress_bin(prog):
    if prog < 0.2: return "0-20%"
    if prog < 0.4: return "20-40%"
    if prog < 0.6: return "40-60%"
    if prog < 0.8: return "60-80%"
    return "80-100%"


PBINS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
JOB_META = [
    ("det_ep1000_s42", 1000, "deterministic", 42),
    ("det_ep2000_s42", 2000, "deterministic", 42),
    ("det_ep3000_s42", 3000, "deterministic", 42),
    ("det_ep4000_s42", 4000, "deterministic", 42),
    ("det_ep5000_s42", 5000, "deterministic", 42),
    ("det_ep6000_s42", 6000, "deterministic", 42),
    ("seml_ep6000_s42", 6000, "seml", 42),
    ("stoch_ep6000_s101", 6000, "stochastic", 101),
    ("stoch_ep6000_s102", 6000, "stochastic", 102),
    ("stoch_ep6000_s103", 6000, "stochastic", 103),
]


def iter_job_steps(job_id, ep, mode, seed):
    jd = dc.JOBS / job_id
    journal = dc.read_jsonl(jd / "journal.jsonl")
    for task in journal:
        T = int(task["decision_steps"])
        rows = []
        with gzip.open(jd / "steps" / task["step_file"], "rt", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    r["task_success"] = bool(task["success"])
                    r["task_length_T"] = T
                    r["progress"] = float(r["step_id"]) / max(T, 1)
                    r["progress_bin"] = progress_bin(r["progress"])
                    r["remaining_steps"] = T - int(r["step_id"])
                    r["success_reward_component"] = r.get("success_reward_component", r.get("r_weighted_S", 0.1 * float(r.get("r_S", 0.0))))
                    r["latency_reward_component"] = r.get("latency_reward_component", r.get("r_weighted_L", 0.9 * float(r.get("r_L", 0.0))))
                    rows.append(r)
        yield task, rows


def metrics_basic(V, G):
    V = np.asarray(V, np.float64); G = np.asarray(G, np.float64)
    n = len(V)
    if n == 0:
        return {"n": 0}
    err = V - G
    varG = float(np.var(G))
    out = {
        "n": int(n), "mae": float(np.mean(np.abs(err))), "mse": float(np.mean(err ** 2)),
        "rmse": float(np.sqrt(np.mean(err ** 2))), "bias_v_minus_g": float(np.mean(err)),
        "mean_V": float(np.mean(V)), "mean_G": float(np.mean(G)), "std_G": float(np.std(G)),
        "std_err": float(np.std(err)),
        "ev": float(1.0 - np.var(err) / varG) if varG > 1e-12 else None,
        "pearson": float(np.corrcoef(V, G)[0, 1]) if n > 1 and np.std(V) > 0 and np.std(G) > 0 else None,
        "spearman": float(stats.spearmanr(V, G).correlation) if n > 1 and np.std(V) > 0 and np.std(G) > 0 else None,
    }
    return out


def add_sample_stat(d, key, val):
    v = float(val)
    x = d.setdefault(key, {"n": 0, "sum": 0.0, "sum2": 0.0, "min": v, "max": v})
    x["n"] += 1; x["sum"] += v; x["sum2"] += v * v; x["min"] = min(x["min"], v); x["max"] = max(x["max"], v)


def finalize_sample(d):
    out = {}
    for k, x in d.items():
        n = x["n"]
        mean = x["sum"] / n if n else None
        var = max(0.0, x["sum2"] / n - mean * mean) if n else 0.0
        out[k] = {"n": n, "mean": mean, "std": math.sqrt(var) if n else None,
                  "min": x["min"] if n else None, "max": x["max"] if n else None}
    return out


def quantiles(arr, qs=(5, 25, 50, 75, 95)):
    a = np.asarray(arr, np.float64)
    if len(a) == 0:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def mean_std_quant(a):
    a = np.asarray(a, np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "p5": None, "p25": None, "p75": None, "p95": None,
                "zero_ratio": None, "positive_ratio": None, "negative_ratio": None}
    return {
        "n": int(len(a)), "mean": float(np.mean(a)), "std": float(np.std(a)),
        "median": float(np.median(a)), "p5": float(np.percentile(a, 5)), "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)), "p95": float(np.percentile(a, 95)),
        "zero_ratio": float(np.mean(np.abs(a) < 1e-15)), "positive_ratio": float(np.mean(a > 1e-15)),
        "negative_ratio": float(np.mean(a < -1e-15)),
    }


def main():
    # Verify all jobs complete
    missing = []
    journals = {}
    for jid, ep, mode, seed in JOB_META:
        jd = dc.JOBS / jid
        if not (jd / "DONE").exists():
            missing.append(jid)
        journals[jid] = dc.read_jsonl(jd / "journal.jsonl") if (jd / "journal.jsonl").exists() else []
    if missing:
        raise SystemExit(f"jobs not complete: {missing}")

    # ---------------- global task-length quartiles (ep6000 deterministic) ----------------
    lens = np.asarray([int(r["decision_steps"]) for r in journals["det_ep6000_s42"]], float)
    qcuts = [float(np.percentile(lens, 25)), float(np.percentile(lens, 50)), float(np.percentile(lens, 75))]
    def length_bin(T):
        if T <= qcuts[0]: return "Q1_short"
        if T <= qcuts[1]: return "Q2"
        if T <= qcuts[2]: return "Q3"
        return "Q4_long"

    # ---------------- storage accumulators ----------------
    reward_checks = {}
    step_identity = {"n": 0, "max_reward_err": 0.0, "sum_abs_err": 0.0, "anomalies": 0,
                     "max_decomp_err": 0.0, "max_latency_exec_err": 0.0, "decomp_anomalies": 0}
    task_identity = {"n": 0, "max_reward_identity": 0.0, "max_step_sum_identity": 0.0,
                     "max_decomp_identity": 0.0, "anomalies": 0}
    det6000_steps_for_returns = []
    step_detail_rows = []
    regret_step_rows = []
    prior_steps_rows = []
    dominance_step_server = []
    # distributions ep6000 det/stoch
    ret_dist = {"ep6000_det": [], "ep6000_stoch": []}
    rS_all = {"ep6000_det": [], "ep6000_stoch": []}
    rL_all = {"ep6000_det": [], "ep6000_stoch": []}
    GS_all = {"ep6000_det": [], "ep6000_stoch": []}
    GL_all = {"ep6000_det": [], "ep6000_stoch": []}
    GT_all = {"ep6000_det": [], "ep6000_stoch": []}
    progress_stats = {m: {b: {"r_S": [], "r_L": [], "G_S": [], "G_L": [], "G_total": [], "td": [], "gae": [], "V": [], "G": [], "task_success": []}
                          for b in PBINS} for m in ("ep6000_det", "ep6000_stoch")}
    length_stats = {q: {"G_S": [], "G_L": [], "task_len": [], "returns": [], "n_tasks": 0} for q in ("Q1_short", "Q2", "Q3", "Q4_long")}
    checkpoint_jobs = ["det_ep1000_s42", "det_ep2000_s42", "det_ep3000_s42", "det_ep4000_s42",
                       "det_ep5000_s42", "det_ep6000_s42"]
    # GAE lambda sensitivity accumulators by job/scope/progress
    LAMBDAS = [0.90, 0.95, 0.97, 0.99, 1.00]
    lam_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sum2": 0.0, "extreme10": 0, "sign_match": 0,
                                   "mc_diff_sum": 0.0, "mc_abs_sum": 0.0, "mc_sq_sum": 0.0})
    stored_gae_acc = defaultdict(lambda: {"n": 0, "sum": 0.0, "sum2": 0.0, "extreme10": 0,
                                          "td_sum": 0.0, "td_sum2": 0.0, "val_err_abs": 0.0, "val_err_sum": 0.0})
    gae_recompute_max_err = 0.0
    # critic arrays per job
    critic_arrays = {}
    # same-expert accumulators
    regret_acc = defaultdict(lambda: {"n_comp": 0, "hit_min": 0, "regret": [], "prob_min": [], "prob_sel": [], "pairs_lat": [], "pairs_prob": []})
    regret_task_extra = defaultdict(float)
    regret_task_count = defaultdict(int)
    # dominance accumulators
    dom_acc = defaultdict(lambda: {"n_steps": 0, "n_with_dom": 0, "n_selected_dom": 0,
                                   "sum_prob_mass_dom": 0.0, "n_prob_mass_dom_states": 0,
                                   "extra_lat_sum": 0.0, "extra_energy_sum": 0.0, "n_multi_same_expert": 0})
    # prior accumulators
    prior_acc = defaultdict(lambda: {"n": 0, "agree_A": 0, "agree_B": 0, "expert_agree_A": 0, "expert_agree_B": 0,
                                     "lat_diff_A": [], "lat_diff_B": [], "q_diff_A": [], "q_diff_B": [],
                                     "prior_A_latency": [], "prior_B_latency": [], "ppo_latency": [],
                                     "prior_A_qsr": [], "prior_B_qsr": [], "ppo_qsr": []})
    # feature distributions for Q1/Q2
    step_reward_counts = defaultdict(lambda: {"r_S_nonzero": 0, "r_L_nonzero": 0, "r_L_positive": 0, "r_L_negative": 0, "n": 0, "r_L_abs_sum": 0.0})
    # original gae statistics export
    original_gae_rows = []
    # historical buffer audit
    buf_summaries = dc.load_json(dc.DATA / "historical_rollout_buffer_audit.json", {}) or {}
    buf_sum = buf_summaries.get("summaries", [])

    total_steps_all = 0
    for jid, ep, mode, seed in JOB_META:
        job_kind = "seml" if mode == "seml" else ("ep6000_stoch" if (mode == "stochastic" and ep == 6000) else f"det_ep{ep}")
        V_list, G_list, prog_list, succ_list, rem_list, tlen_list, feas_list, lat_list, en_list = [], [], [], [], [], [], [], [], []
        for task, rows in iter_job_steps(jid, ep, mode, seed):
            if not rows:
                continue
            T = int(task["decision_steps"])
            task_success = bool(task["success"])
            task_lb = length_bin(T)
            # episode level checks
            task_identity["n"] += 1
            er = abs(float(task.get("reward_identity_error", 0.0)))
            es = abs(float(task.get("step_sum_identity_error", 0.0)))
            ed = abs(float(task.get("decomp_identity_error", 0.0)))
            task_identity["max_reward_identity"] = max(task_identity["max_reward_identity"], er)
            task_identity["max_step_sum_identity"] = max(task_identity["max_step_sum_identity"], es)
            task_identity["max_decomp_identity"] = max(task_identity["max_decomp_identity"], ed)
            if er > 1e-6 or es > 1e-6 or ed > 1e-6:
                task_identity["anomalies"] += 1
            if jid == "det_ep6000_s42":
                length_stats[task_lb]["n_tasks"] += 1
            # lambda arrays for this task
            R = np.asarray([float(r["original_reward"]) for r in rows], np.float64)
            Vv = np.asarray([float(r["value_prediction"]) for r in rows], np.float64)
            TERM = np.asarray([bool(r["terminal"]) for r in rows], bool)
            MCadv = np.asarray([float(r["remaining_return"]) - float(r["value_prediction"]) for r in rows], np.float64)
            lam_A = {}
            for lam in LAMBDAS:
                A = np.zeros(len(rows), np.float64)
                last = 0.0
                for t in range(len(rows) - 1, -1, -1):
                    if TERM[t]:
                        vnext = 0.0
                    elif t + 1 < len(rows):
                        vnext = Vv[t + 1]
                    else:
                        vnext = 0.0
                    delta = R[t] + (0.0 if TERM[t] else 1.0) * vnext - Vv[t]
                    last = delta + (0.0 if TERM[t] else 1.0) * lam * last
                    A[t] = last
                lam_A[lam] = A
            gae_recompute_max_err = max(gae_recompute_max_err, float(np.max(np.abs(lam_A[0.99] - np.asarray([float(r["gae"]) for r in rows])))))
            # accumulate per-step
            for t, r in enumerate(rows):
                prog = float(r["progress"]); pb = r["progress_bin"]
                orig = float(r["original_reward"])
                recon = float(r.get("reconstructed_reward", r["success_reward_component"] + r["latency_reward_component"]))
                step_identity["n"] += 1
                e = abs(recon - orig)
                step_identity["max_reward_err"] = max(step_identity["max_reward_err"], e)
                step_identity["sum_abs_err"] += e
                if e > 1e-6: step_identity["anomalies"] += 1
                de = abs((float(r.get("r_weighted_S", 0.1 * r["r_S"])) + float(r.get("r_weighted_L", 0.9 * r["r_L"]))) - orig)
                step_identity["max_decomp_err"] = max(step_identity["max_decomp_err"], de)
                if de > 1e-6: step_identity["decomp_anomalies"] += 1
                # executed service latency == candidate latency of selected MEC
                sel = r.get("selected_mec")
                if sel is not None and bool(r.get("done_env_step", False)):
                    try:
                        lat_c = float(r["candidate_latency"][int(sel)])
                        lat_env = float(r["cumulative_latency_ms_after"]) - float(r["cumulative_latency_ms"])
                        le = abs(lat_c - lat_env)
                        step_identity["max_latency_exec_err"] = max(step_identity["max_latency_exec_err"], le)
                    except Exception:
                        pass
                # feature distributions
                cnt = step_reward_counts[(job_kind, pb)]
                cnt["n"] += 1
                if abs(float(r["r_S"])) > 1e-12: cnt["r_S_nonzero"] += 1
                if abs(float(r["r_L"])) > 1e-12: cnt["r_L_nonzero"] += 1
                if float(r["r_L"]) > 1e-12: cnt["r_L_positive"] += 1
                if float(r["r_L"]) < -1e-12: cnt["r_L_negative"] += 1
                cnt["r_L_abs_sum"] += abs(float(r["r_L"]))
                # critic arrays / distribution main ep6000
                if job_kind in ("det_ep6000", "ep6000_stoch"):
                    key = "ep6000_det" if job_kind == "det_ep6000" else "ep6000_stoch"
                    ret_dist[key].append((float(r["remaining_return"]), float(r["value_prediction"])))
                    rS_all[key].append(float(r["r_S"])); rL_all[key].append(float(r["r_L"]))
                    GS_all[key].append(float(r["G_S_remaining"])); GL_all[key].append(float(r["G_L_remaining"]))
                    GT_all[key].append(float(r["remaining_return"]))
                    ps = progress_stats[key][pb]
                    ps["r_S"].append(float(r["r_S"])); ps["r_L"].append(float(r["r_L"]))
                    ps["G_S"].append(float(r["G_S_remaining"])); ps["G_L"].append(float(r["G_L_remaining"]))
                    ps["G_total"].append(float(r["remaining_return"]))
                    ps["td"].append(float(r["td_residual"])); ps["gae"].append(float(r["gae"]))
                    ps["V"].append(float(r["value_prediction"])); ps["G"].append(float(r["remaining_return"]))
                    ps["task_success"].append(bool(task_success))
                    if jid == "det_ep6000_s42":
                        ls = length_stats[task_lb]
                        ls["G_S"].append(float(r["G_S_remaining"])); ls["G_L"].append(float(r["G_L_remaining"]))
                        ls["returns"].append(float(r["remaining_return"])); ls["task_len"].append(T)
                # lambda sensitivity for ep6000 det/stoch (main) + det all? include ep6000 det and stoch, plus all deterministic as scope job
                scopes = []
                if mode == "stochastic" and ep == 6000: scopes.append(("stoch_ep6000", "all"))
                if mode == "deterministic": scopes.append((f"det_ep{ep}", "all"))
                for scope, _ in scopes:
                    for lam in LAMBDAS:
                        A_val = float(lam_A[lam][t])
                        for key in [(scope, lam, "all"), (scope, lam, pb)]:
                            acc = lam_acc[key]
                            acc["n"] += 1; acc["sum"] += A_val; acc["sum2"] += A_val * A_val
                            if abs(A_val) >= 10.0: acc["extreme10"] += 1
                            if (lam == 0.99) or (np.sign(A_val) == np.sign(lam_A[0.99][t])):
                                # sign consistency is computed against lambda=0.99: same sign (zero counts as same if both zero)
                                pass
                        # sign consistency vs 0.999 only when not lam .99
                        if lam != 0.99:
                            same = int((np.sign(A_val) == np.sign(lam_A[0.99][t])) or (abs(A_val) < 1e-15 and abs(lam_A[0.99][t]) < 1e-15))
                            lam_acc[(scope, lam, "all")]["sign_match"] += same
                            lam_acc[(scope, lam, pb)]["sign_match"] += same
                        else:
                            lam_acc[(scope, lam, "all")]["sign_match"] += 1
                            lam_acc[(scope, lam, pb)]["sign_match"] += 1
                        md = A_val - float(MCadv[t])
                        for key in [(scope, lam, "all"), (scope, lam, pb)]:
                            acc = lam_acc[key]
                            acc["mc_diff_sum"] += md; acc["mc_abs_sum"] += abs(md); acc["mc_sq_sum"] += md * md
                # stored gae stats
                for key in [(job_kind, pb, "all"), (job_kind, pb, "pbin")]:
                    acc = stored_gae_acc[key]
                    gv = float(r["gae"]); td = float(r["td_residual"])
                    acc["n"] += 1; acc["sum"] += gv; acc["sum2"] += gv * gv
                    if abs(gv) >= 10.0: acc["extreme10"] += 1
                    acc["td_sum"] += td; acc["td_sum2"] += td * td
                    ve = float(r["value_prediction"]) - float(r["remaining_return"])
                    acc["val_err_abs"] += abs(ve); acc["val_err_sum"] += ve
                # critic arrays for all deterministic and ep6000 stochastic
                if mode == "deterministic" or (mode == "stochastic" and ep == 6000):
                    V_list.append(float(r["value_prediction"])); G_list.append(float(r["remaining_return"]))
                    prog_list.append(prog); succ_list.append(bool(task_success)); rem_list.append(int(r["remaining_steps"]))
                    tlen_list.append(T)
                    feas_list.append(int(sum(r["feasible_mask"])))
                    vc = int(r.get("valid_service_count", 0))
                    lat_list.append(float(r.get("cumulative_latency_ms", 0.0)) / vc if vc > 0 else 0.0)
                    en_list.append(max(0.0, 1.0 - float(r.get("remaining_energy", 360000.0)) / 360000.0))
                # per-step main outputs
                if jid == "det_ep6000_s42":
                    det6000_steps_for_returns.append({
                        "checkpoint_episode": 6000, "task_id": r["task_id"], "map_id": r["map_id"],
                        "order_idx": r["order_idx"], "step_id": r["step_id"], "progress": float(r["progress"]),
                        "terminal": bool(r["terminal"]), "truncation": bool(r["truncation"]), "success": bool(r["success"]),
                        "task_success": bool(task_success),
                        "original_reward": float(orig),
                        "success_reward_component": float(r["success_reward_component"]),
                        "latency_reward_component": float(r["latency_reward_component"]),
                        "r_S_unweighted": float(r["r_S"]), "r_L_unweighted": float(r["r_L"]),
                        "remaining_return": float(r["remaining_return"]),
                        "G_S_remaining": float(r["G_S_remaining"]), "G_L_remaining": float(r["G_L_remaining"]),
                        "value_prediction": float(r["value_prediction"]),
                        "td_residual": float(r["td_residual"]), "gae": float(r["gae"]),
                        "gae_std_episode": float(r.get("gae_std_episode", 0.0)),
                        "gae_std_episode_clipped": float(r.get("gae_std_episode_clipped", 0.0)),
                        "ppo_value_target": float(r.get("ppo_value_target", 0.0)),
                        "action_probability": float(r["action_probability"]) if r.get("action_probability") is not None else None,
                        "selected_mec": r.get("selected_mec"), "selected_expert": r.get("selected_expert"),
                        "feasible_count": int(sum(r["feasible_mask"])),
                        "selected_latency_ms": float(r["candidate_latency"][int(r["selected_mec"])]) if r.get("selected_mec") is not None else None,
                        "selected_energy_j": float(r["candidate_energy"][int(r["selected_mec"])]) if r.get("selected_mec") is not None else None,
                        "same_expert_regret": float(r["same_expert_regret"]) if r.get("same_expert_regret") is not None else None,
                        "entropy": float(r["entropy"]), "task_length_T": T,
                    })
                    step_detail_rows.append({
                        "checkpoint_episode": 6000, "task_id": r["task_id"], "map_id": r["map_id"], "order_idx": r["order_idx"],
                        "step_id": r["step_id"], "progress": float(r["progress"]),
                        "terminal": bool(r["terminal"]), "truncation": bool(r["truncation"]), "success": bool(r["success"]),
                        "task_success": bool(task_success),
                        "original_reward": float(orig), "success_reward_component": float(r["success_reward_component"]),
                        "latency_reward_component": float(r["latency_reward_component"]),
                        "remaining_return": float(r["remaining_return"]),
                        "value_prediction": float(r["value_prediction"]),
                        "td_residual": float(r["td_residual"]), "gae": float(r["gae"]),
                        "selected_mec": r.get("selected_mec"), "selected_expert": r.get("selected_expert"),
                        "raw_action": r.get("raw_action"), "raw_selected_expert": r.get("raw_selected_expert"),
                        "feasible_mask": json.dumps(r["feasible_mask"]),
                        "candidate_latency": json.dumps([round(float(x), 6) for x in r["candidate_latency"]]),
                        "candidate_energy": json.dumps([round(float(x), 8) for x in r["candidate_energy"]]),
                        "action_probability": float(r["action_probability"]) if r.get("action_probability") is not None else None,
                        "action_probabilities": json.dumps([round(float(x), 8) for x in r["action_probabilities"]]),
                        "same_expert_regret": float(r["same_expert_regret"]) if r.get("same_expert_regret") is not None else None,
                        "same_expert_min_mec": r.get("same_expert_min_mec"),
                        "same_expert_min_latency_ms": r.get("same_expert_min_latency_ms"),
                        "same_expert_hit_min": r.get("same_expert_hit_min"),
                        "same_expert_comparable": r.get("same_expert_comparable"),
                        "dominated_feasible_count": r.get("dominated_feasible_count"),
                        "selected_is_dominated": r.get("selected_is_dominated"),
                        "dominated_extra_latency_ms": r.get("dominated_extra_latency_ms"),
                        "dominated_extra_energy_j": r.get("dominated_extra_energy_j"),
                    })
                # same-expert regret step/group accumulators (all jobs; deterministic/stochastic, skip seml for regret stats to keep raw policy)
                if mode in ("deterministic", "stochastic"):
                    rows_c = r
                    comp = bool(rows_c.get("same_expert_comparable", False))
                    mtype = rows_c.get("raw_selected_expert") or rows_c.get("selected_expert")
                    rbin = rows_c["progress_bin"]
                    lbi = length_bin(T)
                    keys = [(job_kind, "all", "all"), (job_kind, "expert", str(mtype)), (job_kind, "progress", rbin),
                            (job_kind, "length", lbi), ("ALL", "expert", str(mtype)), ("ALL", "progress", rbin), ("ALL", "length", lbi)]
                    for kk in keys:
                        ra = regret_acc[kk]
                        ra["n_comp"] += 0  # placeholder, updated below only if comparable
                    if comp:
                        reg = float(rows_c["same_expert_regret"])
                        hit = bool(rows_c["same_expert_hit_min"])
                        probs = rows_c.get("action_probabilities")
                        sel = int(rows_c.get("raw_action"))
                        mn = int(rows_c["same_expert_min_mec"])
                        pmin = float(probs[mn]) if probs is not None else None
                        psel = float(probs[sel]) if probs is not None else None
                        taskkey = (job_kind, str(r["task_id"]))
                        regret_task_extra[taskkey] += max(0.0, reg)
                        regret_task_count[taskkey] += 1
                        # pair latency-prob relation: all feasible same-expert pairs (i,j) choose i<j
                        pair_lats = []; pair_probs = []
                        if probs is not None:
                            fm = rows_c["feasible_mask"]; mts = rows_c["candidate_model_type"]
                            for i in range(10):
                                if not fm[i]: continue
                                for j in range(i + 1, 10):
                                    if fm[j] and mts[i] == mts[j]:
                                        dl = float(rows_c["candidate_latency"][j]) - float(rows_c["candidate_latency"][i])
                                        dp = float(probs[j]) - float(probs[i])
                                        pair_lats.append(dl); pair_probs.append(dp)
                        for kk in keys:
                            ra = regret_acc[kk]
                            ra["n_comp"] += 1
                            ra["hit_min"] += int(hit)
                            ra["regret"].append(reg)
                            if pmin is not None: ra["prob_min"].append(pmin)
                            if psel is not None: ra["prob_sel"].append(psel)
                            ra["pairs_lat"].extend(pair_lats); ra["pairs_prob"].extend(pair_probs)
                        if jid == "det_ep6000_s42":
                            regret_step_rows.append({
                                "checkpoint_episode": 6000, "task_id": r["task_id"], "map_id": r["map_id"],
                                "order_idx": r["order_idx"], "step_id": r["step_id"], "progress": float(r["progress"]),
                                "progress_bin": rbin, "task_length_T": T, "task_length_bin": lbi,
                                "selected_mec": r.get("raw_action"), "executed_mec": r.get("selected_mec"),
                                "selected_expert": rows_c.get("raw_selected_expert"),
                                "same_expert_comparable": True,
                                "same_expert_min_mec": r["same_expert_min_mec"],
                                "same_expert_min_latency_ms": float(r["same_expert_min_latency_ms"]),
                                "selected_latency_ms": float(r["candidate_latency"][int(r["raw_action"])]),
                                "same_expert_regret_ms": float(reg),
                                "same_expert_hit_min": int(hit),
                                "prob_selected": psel, "prob_min_node": pmin,
                                "prob_gap_selected_minus_min": (float(psel) - float(pmin)) if (psel is not None and pmin is not None) else None,
                                "entropy": float(r["entropy"]),
                                "action_probability": float(r["action_probability"]) if r.get("action_probability") is not None else None,
                            })
                    # dominance: recompute all dominated feasible actions from candidate data
                    fm = [bool(x) for x in rows_c["feasible_mask"]]
                    mts = rows_c["candidate_model_type"]
                    lats = rows_c["candidate_latency"]; ens = rows_c["candidate_energy"]
                    probs = rows_c.get("action_probabilities")
                    raw_a = rows_c.get("raw_action")
                    if raw_a is not None and fm[int(raw_a)]:
                        dominated = set(); dom_info = {}
                        for j in range(10):
                            if not fm[j]: continue
                            # find dominating feasible same-expert nodes (lower latency & <= energy)
                            best_dom = None
                            for i in range(10):
                                if i == j or not fm[i] or mts[i] != mts[j]: continue
                                if float(lats[i]) < float(lats[j]) - dc.TIE_TOL and float(ens[i]) <= float(ens[j]) + 1e-12:
                                    if best_dom is None or float(lats[i]) < float(lats[best_dom]):
                                        best_dom = i
                            if best_dom is not None:
                                dominated.add(j)
                                dom_info[j] = best_dom
                        selected_dom = int(raw_a) in dominated
                        prob_mass = float(sum(float(probs[j]) for j in dominated)) if probs is not None else None
                        extra_lat = float(lats[int(raw_a)] - lats[dom_info[int(raw_a)]]) if selected_dom else 0.0
                        extra_en = float(ens[int(raw_a)] - ens[dom_info[int(raw_a)]]) if selected_dom else 0.0
                        # multi same-expert feasible count
                        same_cnt = sum(1 for j in range(10) if fm[j] and mts[j] == mts[int(raw_a)])
                        dkeys = [(job_kind, "all", "all"), (job_kind, "expert", str(mts[int(raw_a)])),
                                 (job_kind, "progress", rbin), ("ALL", "expert", str(mts[int(raw_a)])),
                                 ("ALL", "progress", rbin)]
                        for kk in dkeys:
                            da = dom_acc[kk]
                            da["n_steps"] += 1
                            if same_cnt >= 2: da["n_multi_same_expert"] += 1
                            if dominated: da["n_with_dom"] += 1; da["n_prob_mass_dom_states"] += 1
                            if prob_mass is not None: da["sum_prob_mass_dom"] += prob_mass
                            if selected_dom:
                                da["n_selected_dom"] += 1; da["extra_lat_sum"] += extra_lat; da["extra_energy_sum"] += extra_en
                        if jid == "det_ep6000_s42":
                            dominance_step_server.append({
                                "checkpoint_episode": 6000, "task_id": r["task_id"], "map_id": r["map_id"], "step_id": r["step_id"],
                                "progress_bin": rbin, "selected_mec": int(raw_a), "selected_expert": mts[int(raw_a)],
                                "selected_latency_ms": float(lats[int(raw_a)]), "selected_energy_j": float(ens[int(raw_a)]),
                                "dominated_actions": list(sorted(dominated)), "num_dominated_actions": len(dominated),
                                "selected_is_dominated": int(selected_dom),
                                "extra_latency_ms_if_violation": extra_lat, "extra_energy_j_if_violation": extra_en,
                                "policy_prob_mass_on_dominated": prob_mass,
                            })
                    # prior agreement accumulators (all deterministic/stochastic; deterministic main detailed)
                    priA = rows_c.get("prior_A_action"); priB = rows_c.get("prior_B_action")
                    if raw_a is not None and priA is not None and priB is not None and fm[int(raw_a)]:
                        priA = int(priA); priB = int(priB); sel = int(raw_a)
                        qsr = {dc.EXPERT_ORDER[i]: float(dc.load_quality()[3][dc.EXPERT_ORDER[i]]) for i in range(5)} if False else None
                        # q_sr values cached globally from prior (faster)
                        qmap = {dc.EXPERT_ORDER[i]: float(0.0) for i in range(5)}
                        # use actual q_sr from global variable set below
                        qmap = QMAP
                        pkeys = [(job_kind, "all", "all"), (job_kind, "progress", rbin), (job_kind, "length", lbi)]
                        for kk in pkeys:
                            pa = prior_acc[kk]
                            pa["n"] += 1
                            pa["agree_A"] += int(sel == priA); pa["agree_B"] += int(sel == priB)
                            pa["expert_agree_A"] += int(mts[sel] == mts[priA]); pa["expert_agree_B"] += int(mts[sel] == mts[priB])
                            pa["lat_diff_A"].append(float(lats[sel] - lats[priA]))
                            pa["lat_diff_B"].append(float(lats[sel] - lats[priB]))
                            pa["q_diff_A"].append(float(qmap[mts[sel]] - qmap[mts[priA]]))
                            pa["q_diff_B"].append(float(qmap[mts[sel]] - qmap[mts[priB]]))
                            pa["prior_A_latency"].append(float(lats[priA])); pa["prior_B_latency"].append(float(lats[priB]))
                            pa["ppo_latency"].append(float(lats[sel]))
                            pa["prior_A_qsr"].append(qmap[mts[priA]]); pa["prior_B_qsr"].append(qmap[mts[priB]])
                            pa["ppo_qsr"].append(qmap[mts[sel]])
                        if jid == "det_ep6000_s42":
                            prior_steps_rows.append({
                                "checkpoint_episode": 6000, "task_id": r["task_id"], "map_id": r["map_id"], "step_id": r["step_id"],
                                "progress": float(r["progress"]), "progress_bin": rbin, "task_length_T": T, "task_length_bin": lbi,
                                "selected_mec": sel, "selected_expert": mts[sel],
                                "prior_A_action": priA, "prior_A_expert": mts[priA],
                                "prior_B_action": priB, "prior_B_expert": mts[priB],
                                "agree_A": int(sel == priA), "agree_B": int(sel == priB),
                                "expert_agree_A": int(mts[sel] == mts[priA]), "expert_agree_B": int(mts[sel] == mts[priB]),
                                "ppo_latency_ms": float(lats[sel]), "prior_A_latency_ms": float(lats[priA]),
                                "prior_B_latency_ms": float(lats[priB]),
                                "latency_diff_vs_A_ms": float(lats[sel] - lats[priA]),
                                "latency_diff_vs_B_ms": float(lats[sel] - lats[priB]),
                                "ppo_qsr": float(qmap[mts[sel]]), "prior_A_qsr": float(qmap[mts[priA]]),
                                "prior_B_qsr": float(qmap[mts[priB]]),
                                "entropy": float(r["entropy"]),
                            })
        total_steps_all += len(V_list)
        # job critic arrays
        if V_list:
            critic_arrays[jid] = {
                "V": np.asarray(V_list), "G": np.asarray(G_list), "progress": np.asarray(prog_list),
                "task_success": np.asarray(succ_list, bool), "remaining_steps": np.asarray(rem_list),
                "task_length": np.asarray(tlen_list), "feasible_count": np.asarray(feas_list),
                "current_latency": np.asarray(lat_list), "energy_frac": np.asarray(en_list),
            }
        print(f"[analyzed] {jid}: steps={len(V_list)}", flush=True)

    # ---------------- reward/task replication with historical ep6000 ----------------
    hist_ep = dc.read_jsonl(Path(dc.CONFIG["historical_dev300_ep6000_journal"]))
    fresh_ep = journals["det_ep6000_s42"]
    rep = {"n_hist": len(hist_ep), "n_fresh": len(fresh_ep), "task_id_order_match": True, "success_mismatch": 0,
           "termination_mismatch": 0, "steps_mismatch": 0, "expert_counts_mismatch": 0,
           "max_abs_reward_diff": 0.0, "max_abs_cum_latency_diff": 0.0, "max_abs_lsuc_diff": 0.0}
    for a, b in zip(hist_ep, fresh_ep):
        if str(a["task_id"]) != str(b["task_id"]):
            rep["task_id_order_match"] = False
        if bool(a["success"]) != bool(b["success"]): rep["success_mismatch"] += 1
        if str(a.get("termination_reason")) != str(b.get("termination_reason")): rep["termination_mismatch"] += 1
        if int(a["decision_steps"]) != int(b["decision_steps"]): rep["steps_mismatch"] += 1
        if a.get("selected_expert_counts") != b.get("executed_expert_counts"): rep["expert_counts_mismatch"] += 1
        rep["max_abs_reward_diff"] = max(rep["max_abs_reward_diff"], abs(float(a["actual_episode_reward"]) - float(b["actual_episode_reward"])))
        rep["max_abs_cum_latency_diff"] = max(rep["max_abs_cum_latency_diff"], abs(float(a["cumulative_e2e_ms"]) - float(b["cumulative_e2e_ms"])))
        if a.get("avg_single_step_latency_ms") is not None and b.get("avg_single_step_latency_ms") is not None:
            rep["max_abs_lsuc_diff"] = max(rep["max_abs_lsuc_diff"], abs(float(a["avg_single_step_latency_ms"]) - float(b["avg_single_step_latency_ms"])))
    rep["all_exact"] = bool(rep["task_id_order_match"] and rep["success_mismatch"] == 0 and rep["termination_mismatch"] == 0
                            and rep["steps_mismatch"] == 0 and rep["expert_counts_mismatch"] == 0
                            and rep["max_abs_reward_diff"] < 1e-9 and rep["max_abs_cum_latency_diff"] < 1e-6)

    # ---------------- reward_decomposition_check.csv ----------------
    rc_rows = []
    mean_abs_step = step_identity["sum_abs_err"] / max(step_identity["n"], 1)
    rc_rows.append({"check": "fresh_step_reward_identity_all_jobs", "n": step_identity["n"],
                    "max_abs_error": step_identity["max_reward_err"], "mean_abs_error": mean_abs_step,
                    "anomalies": step_identity["anomalies"], "pass": step_identity["anomalies"] == 0})
    rc_rows.append({"check": "fresh_step_decomp_weighted_identity_all_jobs", "n": step_identity["n"],
                    "max_abs_error": step_identity["max_decomp_err"],
                    "mean_abs_error": step_identity["sum_abs_err"] / max(step_identity["n"], 1),
                    "anomalies": step_identity["decomp_anomalies"], "pass": step_identity["decomp_anomalies"] == 0})
    rc_rows.append({"check": "fresh_executed_service_latency_vs_candidate_latency", "n": step_identity["n"],
                    "max_abs_error": step_identity["max_latency_exec_err"], "mean_abs_error": None,
                    "anomalies": 0, "pass": step_identity["max_latency_exec_err"] < 1e-6})
    rc_rows.append({"check": "fresh_episode_reward_identity_all_jobs", "n": task_identity["n"],
                    "max_abs_error": task_identity["max_reward_identity"], "mean_abs_error": None,
                    "anomalies": task_identity["anomalies"], "pass": task_identity["anomalies"] == 0})
    rc_rows.append({"check": "fresh_episode_step_sum_identity", "n": task_identity["n"],
                    "max_abs_error": task_identity["max_step_sum_identity"], "mean_abs_error": None,
                    "anomalies": task_identity["anomalies"], "pass": task_identity["max_step_sum_identity"] < 1e-6})
    rc_rows.append({"check": "fresh_episode_decomposition_identity", "n": task_identity["n"],
                    "max_abs_error": task_identity["max_decomp_identity"], "mean_abs_error": None,
                    "anomalies": task_identity["anomalies"], "pass": task_identity["max_decomp_identity"] < 1e-6})
    rc_rows.append({"check": "fresh_ep6000_deterministic_vs_historical_task_journal",
                    "n": rep["n_fresh"], "max_abs_error": max(rep["max_abs_reward_diff"], rep["max_abs_cum_latency_diff"]),
                    "mean_abs_error": None, "anomalies": rep["success_mismatch"] + rep["termination_mismatch"] + rep["steps_mismatch"] + rep["expert_counts_mismatch"],
                    "pass": rep["all_exact"]})
    for sm in buf_sum:
        if not sm.get("buffer_available"): continue
        rc_rows.append({"check": f"historical_buffer_step_identity_ep{sm['checkpoint_episode']}",
                        "n": sm["buffer_rows"], "max_abs_error": sm.get("max_abs_reward_identity_error"),
                        "mean_abs_error": sm.get("mean_abs_reward_identity_error"), "anomalies": 0,
                        "pass": (sm.get("max_abs_reward_identity_error") or 0) < 1e-9})
        rc_rows.append({"check": f"historical_buffer_decomp_identity_ep{sm['checkpoint_episode']}",
                        "n": sm["buffer_rows"], "max_abs_error": sm.get("max_abs_decomp_identity_error"),
                        "mean_abs_error": sm.get("mean_abs_decomp_identity_error"), "anomalies": sm.get("decomp_anomaly_count"),
                        "pass": sm.get("decomp_anomaly_count") == 0})
    dc.write_csv(dc.DATA / "reward_decomposition_check.csv", rc_rows)

    # ---------------- outputs per-step main files ----------------
    dc.write_csv(dc.DATA / "dual_objective_returns.csv", det6000_steps_for_returns)
    # detailed per-step compressed (required fields + candidate lists/masks)
    det_detail_path = dc.DATA / "step_level_ep6000_deterministic.csv.gz"
    with gzip.open(det_detail_path, "wt", encoding="utf-8", newline="") as f:
        import csv as _csv
        if step_detail_rows:
            w = _csv.DictWriter(f, fieldnames=list(step_detail_rows[0].keys()))
            w.writeheader()
            for r in step_detail_rows: w.writerow(r)
    dc.write_csv(dc.DATA / "same_expert_latency_regret.csv", regret_step_rows)
    # prior aggregate + step-level compressed server
    prior_rows = []
    for (kind, strat, val), pa in sorted(prior_acc.items(), key=lambda x: str(x[0])):
        n = pa["n"]
        if n == 0: continue
        def stats_list(x):
            a = np.asarray(x, np.float64)
            return (float(np.mean(a)) if len(a) else None, float(np.std(a)) if len(a) else None,
                    float(np.median(a)) if len(a) else None)
        m1 = stats_list(pa["lat_diff_A"]); m2 = stats_list(pa["lat_diff_B"])
        q1 = stats_list(pa["q_diff_A"]); q2 = stats_list(pa["q_diff_B"])
        prior_rows.append({
            "job_kind": kind, "stratum": strat, "stratum_value": val, "n_steps": n,
            "action_agreement_prior_A": pa["agree_A"] / n, "action_agreement_prior_B": pa["agree_B"] / n,
            "expert_agreement_prior_A": pa["expert_agree_A"] / n, "expert_agreement_prior_B": pa["expert_agree_B"] / n,
            "latency_diff_ppo_minus_A_mean_ms": m1[0], "latency_diff_ppo_minus_A_std_ms": m1[1], "latency_diff_ppo_minus_A_median_ms": m1[2],
            "latency_diff_ppo_minus_B_mean_ms": m2[0], "latency_diff_ppo_minus_B_std_ms": m2[1], "latency_diff_ppo_minus_B_median_ms": m2[2],
            "qsr_diff_ppo_minus_A_mean": q1[0], "qsr_diff_ppo_minus_B_mean": q2[0],
            "ppo_selected_latency_mean_ms": float(np.mean(pa["ppo_latency"])) if pa["ppo_latency"] else None,
            "prior_A_selected_latency_mean_ms": float(np.mean(pa["prior_A_latency"])) if pa["prior_A_latency"] else None,
            "prior_B_selected_latency_mean_ms": float(np.mean(pa["prior_B_latency"])) if pa["prior_B_latency"] else None,
            "ppo_selected_qsr_mean": float(np.mean(pa["ppo_qsr"])) if pa["ppo_qsr"] else None,
            "prior_A_selected_qsr_mean": float(np.mean(pa["prior_A_qsr"])) if pa["prior_A_qsr"] else None,
            "prior_B_selected_qsr_mean": float(np.mean(pa["prior_B_qsr"])) if pa["prior_B_qsr"] else None,
        })
    dc.write_csv(dc.DATA / "prior_policy_agreement.csv", prior_rows)
    # prior steps detailed compressed
    ppath = dc.SERVER / "prior_policy_agreement_steps.csv.gz"
    with gzip.open(ppath, "wt", encoding="utf-8", newline="") as f:
        import csv as _csv
        if prior_steps_rows:
            w = _csv.DictWriter(f, fieldnames=list(prior_steps_rows[0].keys())); w.writeheader()
            for r in prior_steps_rows: w.writerow(r)

    # ---------------- same-expert regret summary/group CSV ----------------
    regret_rows = []
    for (kind, strat, val), ra in sorted(regret_acc.items(), key=lambda x: str(x[0])):
        n = ra["n_comp"]
        if n == 0: continue
        reg = np.asarray(ra["regret"], np.float64)
        pl = np.asarray(ra["pairs_lat"], np.float64); pp = np.asarray(ra["pairs_prob"], np.float64)
        corr_p = float(stats.pearsonr(pl, pp).correlation) if len(pl) > 2 and np.std(pl) > 0 and np.std(pp) > 0 else None
        corr_s = float(stats.spearmanr(pl, pp).correlation) if len(pl) > 2 and np.std(pl) > 0 and np.std(pp) > 0 else None
        # task cumulative extra latency average over tasks in this scope (recompute from regret_task_extra by job impossible per expert; for 'all' use total)
        regret_rows.append({
            "job_kind": kind, "stratum": strat, "stratum_value": val,
            "n_comparable_steps": n, "min_hit_count": ra["hit_min"], "min_hit_rate": ra["hit_min"] / n,
            "non_min_ratio": 1.0 - ra["hit_min"] / n,
            "mean_regret_ms": float(np.mean(reg)), "std_regret_ms": float(np.std(reg)),
            "p50_regret_ms": float(np.percentile(reg, 50)), "p90_regret_ms": float(np.percentile(reg, 90)),
            "p95_regret_ms": float(np.percentile(reg, 95)), "p99_regret_ms": float(np.percentile(reg, 99)),
            "max_regret_ms": float(np.max(reg)),
            "prob_min_node_mean": float(np.mean(ra["prob_min"])) if ra["prob_min"] else None,
            "prob_selected_mean": float(np.mean(ra["prob_sel"])) if ra["prob_sel"] else None,
            "n_same_expert_node_pairs": int(len(pl)),
            "pair_delay_vs_prob_pearson": corr_p, "pair_delay_vs_prob_spearman": corr_s,
        })
    dc.write_csv(dc.DATA / "same_expert_regret_by_group.csv", regret_rows)
    # also copy key 'all' rows to same_expert_regret_summary.csv
    dc.write_csv(dc.DATA / "same_expert_regret_summary.csv", [r for r in regret_rows if r["stratum"] == "all"])

    # ---------------- per-task cumulative same-expert extra latency ----------------
    task_extra_rows = []
    task_extra_by_job = defaultdict(list)
    for (jk, tid), val in sorted(regret_task_extra.items()):
        ncomp = int(regret_task_count.get((jk, tid), 0))
        # include tasks even if zero regret? regret_task_extra lacks zero tasks; reconstruct from journals not needed; report comparable-step tasks
        row = {"job_kind": jk, "task_id": tid, "total_same_expert_extra_latency_ms": float(val),
               "n_comparable_steps": ncomp,
               "mean_extra_latency_ms_per_comparable_step": float(val / ncomp) if ncomp else None}
        task_extra_rows.append(row)
        task_extra_by_job[jk].append(float(val))
    dc.write_csv(dc.DATA / "same_expert_task_extra_latency.csv", task_extra_rows)
    task_extra_summary = {jk: {"n_tasks_with_comparable_steps": len(v),
                               "mean_task_cumulative_extra_latency_ms": float(np.mean(v)) if v else None,
                               "p50_task_cumulative_extra_latency_ms": float(np.median(v)) if v else None,
                               "p95_task_cumulative_extra_latency_ms": float(np.percentile(v, 95)) if v else None,
                               "max_task_cumulative_extra_latency_ms": float(np.max(v)) if v else None,
                               "total_extra_latency_ms": float(np.sum(v)) if v else None}
                           for jk, v in sorted(task_extra_by_job.items())}
    dc.write_json_atomic(dc.DATA / "same_expert_task_extra_latency_summary.json", task_extra_summary)
    # ---------------- dominance summary CSV ----------------
    dom_rows = []
    for (kind, strat, val), da in sorted(dom_acc.items(), key=lambda x: str(x[0])):
        if da["n_steps"] == 0: continue
        dom_rows.append({
            "job_kind": kind, "stratum": strat, "stratum_value": val, "n_steps": da["n_steps"],
            "n_multi_same_expert_steps": da["n_multi_same_expert"],
            "n_steps_with_dominated_actions": da["n_with_dom"],
            "dominated_action_state_rate": da["n_with_dom"] / da["n_steps"],
            "n_selected_dominated": da["n_selected_dom"],
            "selected_dominated_rate": da["n_selected_dom"] / da["n_steps"],
            "selected_dominated_rate_given_dominated_exists": (da["n_selected_dom"] / da["n_with_dom"]) if da["n_with_dom"] else None,
            "mean_policy_prob_mass_on_dominated_per_state": (da["sum_prob_mass_dom"] / da["n_steps"]) if da["n_steps"] else None,
            "mean_policy_prob_mass_on_dominated_given_exists": (da["sum_prob_mass_dom"] / da["n_with_dom"]) if da["n_with_dom"] else None,
            "total_extra_latency_ms_from_violations": da["extra_lat_sum"],
            "mean_extra_latency_ms_per_violation": (da["extra_lat_sum"] / da["n_selected_dom"]) if da["n_selected_dom"] else None,
            "total_extra_energy_j_from_violations": da["extra_energy_sum"],
            "mean_extra_energy_j_per_violation": (da["extra_energy_sum"] / da["n_selected_dom"]) if da["n_selected_dom"] else None,
        })
    dc.write_csv(dc.DATA / "physical_dominance_violation.csv", dom_rows)
    dc.write_csv(dc.SERVER / "physical_dominance_steps.csv.gz" if False else dc.SERVER / "physical_dominance_steps.csv", dominance_step_server)

    # ---------------- dual objective distributions / stats JSON ----------------
    def dist_block(key):
        rs = np.asarray(rS_all[key], np.float64); rl = np.asarray(rL_all[key], np.float64)
        GS = np.asarray(GS_all[key], np.float64); GL = np.asarray(GL_all[key], np.float64); GT = np.asarray(GT_all[key], np.float64)
        corr_GS_GL = float(np.corrcoef(GS, GL)[0, 1]) if len(GS) > 1 and np.std(GS) > 0 and np.std(GL) > 0 else None
        corr_s = float(stats.spearmanr(GS, GL).correlation) if len(GS) > 1 and np.std(GS) > 0 and np.std(GL) > 0 else None
        # weighted contributions
        return {
            "single_step_success_reward": mean_std_quant(rs),
            "single_step_latency_reward": mean_std_quant(rl),
            "remaining_return_G_S_unweighted": mean_std_quant(GS),
            "remaining_return_G_L_unweighted": mean_std_quant(GL),
            "remaining_return_G_total": mean_std_quant(GT),
            "remaining_return_G_S_weighted_0.1": mean_std_quant(0.1 * GS),
            "remaining_return_G_L_weighted_0.9": mean_std_quant(0.9 * GL),
            "corr_G_S_G_L_unweighted_pearson": corr_GS_GL,
            "corr_G_S_G_L_unweighted_spearman": corr_s,
            "corr_weighted_0.1GS_0.9GL_pearson": corr_GS_GL,
            "mean_abs_weighted_contribution_ratio_0.1GS_over_0.9GL": (float(np.mean(np.abs(0.1 * GS)) / max(np.mean(np.abs(0.9 * GL)), 1e-12)) if len(GS) else None),
            "mean_weighted_contributions": {"0.1*mean_G_S": float(np.mean(0.1 * GS)), "0.9*mean_G_L": float(np.mean(0.9 * GL))},
            "corr_G_total_with_G_S": float(np.corrcoef(GT, GS)[0, 1]) if len(GS) > 1 and np.std(GT) > 0 and np.std(GS) > 0 else None,
            "corr_G_total_with_G_L": float(np.corrcoef(GT, GL)[0, 1]) if len(GL) > 1 and np.std(GT) > 0 and np.std(GL) > 0 else None,
        }
    prog_out = {}
    for mode_key in ("ep6000_det", "ep6000_stoch"):
        prog_out[mode_key] = {}
        for pb in PBINS:
            ps = progress_stats[mode_key][pb]
            if not ps["G_total"]: continue
            V = np.asarray(ps["V"]); G = np.asarray(ps["G"])
            prog_out[mode_key][pb] = {
                "n_steps": len(G),
                "success_reward_nonzero_ratio": float(np.mean(np.abs(np.asarray(ps["r_S"])) > 1e-12)),
                "latency_reward_abs_mean": float(np.mean(np.abs(ps["r_L"]))),
                "latency_reward_mean": float(np.mean(ps["r_L"])),
                "latency_reward_std": float(np.std(ps["r_L"])),
                "G_S_remaining_mean": float(np.mean(ps["G_S"])), "G_S_remaining_var": float(np.var(ps["G_S"])),
                "G_L_remaining_mean": float(np.mean(ps["G_L"])), "G_L_remaining_var": float(np.var(ps["G_L"])),
                "G_total_remaining_mean": float(np.mean(ps["G_total"])), "G_total_remaining_var": float(np.var(ps["G_total"])),
                "td_residual_mean": float(np.mean(ps["td"])), "td_residual_std": float(np.std(ps["td"])),
                "gae_mean": float(np.mean(ps["gae"])), "gae_std": float(np.std(ps["gae"])),
                "critic_mae": float(np.mean(np.abs(V - G))), "critic_rmse": float(np.sqrt(np.mean((V - G) ** 2))),
                "critic_bias_v_minus_g": float(np.mean(V - G)),
                "task_success_ratio": float(np.mean(ps["task_success"])),
            }
    length_out = {}
    for lb, ls in length_stats.items():
        if not ls["returns"]: continue
        length_out[lb] = {
            "n_tasks": ls["n_tasks"], "mean_task_decision_steps": float(np.mean(ls["task_len"])),
            "mean_G_S_remaining": float(np.mean(ls["G_S"])), "mean_G_L_remaining": float(np.mean(ls["G_L"])),
            "var_G_S_remaining": float(np.var(ls["G_S"])), "var_G_L_remaining": float(np.var(ls["G_L"])),
            "mean_remaining_return": float(np.mean(ls["returns"])), "var_remaining_return": float(np.var(ls["returns"])),
        }
    prior_summary = {}
    for r in prior_rows:
        if r["stratum"] == "all" and r["job_kind"] in ("det_ep6000", "ep6000_stoch"):
            jk = "ep6000_det" if r["job_kind"] == "det_ep6000" else r["job_kind"]
            prior_summary[jk] = r
    stats_all = {
        "schema": "k11a_ppo_dual_objective_statistics_v1", "generated_at": dc.now_bjt(),
        "definitions": {
            "r_S,t": "1 if terminal success else 0", "r_L,t": "r_latency,t/0.9 + 1 if terminal and T>0 else r_latency,t/0.9",
            "G_S": "sum r_S = S_i", "G_L": "sum r_L = 1 - L_i/400 (T_i>0) else 0 for zero-service failure",
            "original_reward": "r_t = 0.1*r_S,t + 0.9*r_L,t = r_latency,t + terminal_comp",
        },
        "ep6000_deterministic": dist_block("ep6000_det"),
        "ep6000_stochastic_3seeds": dist_block("ep6000_stoch"),
        "by_progress_bin": prog_out,
        "by_task_length_quartile_ep6000_det": length_out,
        "task_length_quartile_cuts_decision_steps": {"q25": qcuts[0], "q50": qcuts[1], "q75": qcuts[2]},
        "step_reward_counts_by_progress": {f"{k[0]}|{k[1]}": v for k, v in sorted(step_reward_counts.items(), key=lambda x: str(x[0]))},
        "prior_agreement_ep6000": prior_summary,
        "fresh_det6000_vs_historical_journal": rep,
        "total_analyzed_steps": total_steps_all,
        "gae_recompute_max_abs_error_vs_stored": gae_recompute_max_err,
    }
    dc.write_json_atomic(dc.DATA / "dual_objective_statistics.json", stats_all)

    # ---------------- original_gae_statistics.csv & gae_lambda_sensitivity.csv ----------------
    og_rows = []
    for (job_kind, pb, kind), acc in sorted(stored_gae_acc.items(), key=lambda x: str(x[0])):
        n = acc["n"]
        if n == 0: continue
        mean = acc["sum"] / n; var = max(0.0, acc["sum2"] / n - mean * mean); std = math.sqrt(var)
        td_mean = acc["td_sum"] / n; td_var = max(0.0, acc["td_sum2"] / n - td_mean * td_mean)
        og_rows.append({
            "job_kind": job_kind, "progress_bin": pb, "scope": "all" if pb == "all" else "progress_bin",
            "n": n, "gae_mean": mean, "gae_std": std, "gae_extreme_abs_ge_10_ratio": acc["extreme10"] / n,
            "td_residual_mean": td_mean, "td_residual_std": math.sqrt(td_var),
            "critic_bias_v_minus_g": acc["val_err_sum"] / n, "critic_mae": acc["val_err_abs"] / n,
            "gae_lambda": 0.99, "gamma": 1.0,
        })
    dc.write_csv(dc.DATA / "original_gae_statistics.csv", og_rows)
    lam_rows = []
    for (scope, lam, pb), acc in sorted(lam_acc.items(), key=lambda x: str(x[0])):
        n = acc["n"]
        if n == 0: continue
        mean = acc["sum"] / n; var = max(0.0, acc["sum2"] / n - mean * mean)
        lam_rows.append({
            "scope": scope, "lambda": lam, "gamma": 1.0,
            "progress_bin": "all" if pb == "all" else pb,
            "n": n, "gae_mean": mean, "gae_std": math.sqrt(var),
            "extreme_abs_ge_10_ratio": acc["extreme10"] / n,
            "sign_consistency_vs_099": acc["sign_match"] / n,
            "mc_reference_bias_gae_minus_mc": acc["mc_diff_sum"] / n,
            "mc_reference_mae": acc["mc_abs_sum"] / n,
            "mc_reference_rmse": math.sqrt(acc["mc_sq_sum"] / n),
        })
    dc.write_csv(dc.DATA / "gae_lambda_sensitivity.csv", lam_rows)

    # ---------------- critic diagnostics ----------------
    # checkpoints deterministic jobs + ep6000 stochastic aggregate + per seed
    critic_ckpt_rows = []
    critic_progress_rows = []
    critic_groups_rows = []
    def add_critic_metrics_row(rows_list, job_id, ep, mode, outcome, V, G, extra=None):
        m = metrics_basic(V, G)
        row = {"job_id": job_id, "checkpoint_episode": int(ep), "mode": mode, "outcome": outcome, **m}
        if extra: row.update(extra)
        rows_list.append(row)
    for jid, ep, mode, seed in JOB_META:
        if jid not in critic_arrays:
            continue
        a = critic_arrays[jid]
        V, G, succ, prog, rem, tlen, feas, lat, en = (a[k] for k in ("V", "G", "task_success", "progress", "remaining_steps", "task_length", "feasible_count", "current_latency", "energy_frac"))
        # per job overall/outcome
        if mode == "stochastic":
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "stochastic", "all", V, G, {"n_tasks": len(journals[jid])})
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "stochastic", "success", V[succ], G[succ], {"n_tasks": sum(1 for r in journals[jid] if r["success"])})
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "stochastic", "failure", V[~succ], G[~succ], {"n_tasks": sum(1 for r in journals[jid] if not r["success"])})
        elif mode == "deterministic":
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "deterministic", "all", V, G, {"n_tasks": len(journals[jid])})
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "deterministic", "success", V[succ], G[succ], {"n_tasks": sum(1 for r in journals[jid] if r["success"])})
            add_critic_metrics_row(critic_ckpt_rows, jid, ep, "deterministic", "failure", V[~succ], G[~succ], {"n_tasks": sum(1 for r in journals[jid] if not r["success"])})
        # progress rows for deterministic and ep6000 stochastic seeds
        if mode in ("deterministic", "stochastic"):
            for pb in PBINS:
                pm = np.asarray([progress_bin(float(p)) == pb for p in prog])
                if not pm.any(): continue
                m = metrics_basic(V[pm], G[pm])
                critic_progress_rows.append({"job_id": jid, "checkpoint_episode": int(ep), "mode": mode,
                                             "seed": seed, "progress_bin": pb, **m,
                                             "mean_remaining_steps": float(np.mean(rem[pm])),
                                             "mean_task_length": float(np.mean(tlen[pm])),
                                             "mean_feasible_count": float(np.mean(feas[pm]))})
        # detailed group tables for ep6000 det + ep6000 stoch seeds
        if (mode == "deterministic" and ep == 6000) or (mode == "stochastic" and ep == 6000):
            def add_group(group_type, labels):
                uniq = sorted(set(labels))
                for u in uniq:
                    mask = np.asarray([x == u for x in labels])
                    if not mask.any(): continue
                    m = metrics_basic(V[mask], G[mask])
                    critic_groups_rows.append({"job_id": jid, "checkpoint_episode": ep, "mode": mode, "group_type": group_type,
                                               "group_value": str(u), **m,
                                               "success_rate": float(np.mean(succ[mask])),
                                               "std_G": float(np.std(G[mask]))})
            add_group("task_length_quartile", [("Q1_short" if x <= qcuts[0] else "Q2" if x <= qcuts[1] else "Q3" if x <= qcuts[2] else "Q4_long") for x in tlen])
            rq = np.percentile(rem, [25, 50, 75]) if len(rem) else [0, 0, 0]
            lq = np.percentile(lat, [25, 50, 75]) if len(lat) else [0, 0, 0]
            eq = np.percentile(en, [25, 50, 75]) if len(en) else [0, 0, 0]
            add_group("remaining_steps_quartile", [("R1_0_25" if x <= rq[0] else "R2_25_50" if x <= rq[1] else "R3_50_75" if x <= rq[2] else "R4_75_100") for x in rem])
            add_group("feasible_count", [int(x) for x in feas])
            add_group("current_latency_quartile", [("L1" if x <= lq[0] else "L2" if x <= lq[1] else "L3" if x <= lq[2] else "L4") for x in lat])
            add_group("energy_consumed_quartile", [("E1" if x <= eq[0] else "E2" if x <= eq[1] else "E3" if x <= eq[2] else "E4") for x in en])
            add_group("progress_bin", [progress_bin(float(x)) for x in prog])
    # combined ep6000 stochastic 3 seeds critic row summary + progress rows combined
    stoch_jobs = ["stoch_ep6000_s101", "stoch_ep6000_s102", "stoch_ep6000_s103"]
    if all(j in critic_arrays for j in stoch_jobs):
        Vc = np.concatenate([critic_arrays[j]["V"] for j in stoch_jobs])
        Gc = np.concatenate([critic_arrays[j]["G"] for j in stoch_jobs])
        succc = np.concatenate([critic_arrays[j]["task_success"] for j in stoch_jobs])
        progc = np.concatenate([critic_arrays[j]["progress"] for j in stoch_jobs])
        remc = np.concatenate([critic_arrays[j]["remaining_steps"] for j in stoch_jobs])
        tlenc = np.concatenate([critic_arrays[j]["task_length"] for j in stoch_jobs])
        feasc = np.concatenate([critic_arrays[j]["feasible_count"] for j in stoch_jobs])
        latc = np.concatenate([critic_arrays[j]["current_latency"] for j in stoch_jobs])
        enc = np.concatenate([critic_arrays[j]["energy_frac"] for j in stoch_jobs])
        add_critic_metrics_row(critic_ckpt_rows, "stoch_ep6000_all3seeds", 6000, "stochastic_3seeds", "all", Vc, Gc, {"n_tasks": 900})
        add_critic_metrics_row(critic_ckpt_rows, "stoch_ep6000_all3seeds", 6000, "stochastic_3seeds", "success", Vc[succc], Gc[succc], {"n_tasks": sum(1 for j in stoch_jobs for r in journals[j] if r["success"])})
        add_critic_metrics_row(critic_ckpt_rows, "stoch_ep6000_all3seeds", 6000, "stochastic_3seeds", "failure", Vc[~succc], Gc[~succc], {"n_tasks": sum(1 for j in stoch_jobs for r in journals[j] if not r["success"])})
        for pb in PBINS:
            pm = np.asarray([progress_bin(float(p)) == pb for p in progc])
            if pm.any():
                m = metrics_basic(Vc[pm], Gc[pm])
                critic_progress_rows.append({"job_id": "stoch_ep6000_all3seeds", "checkpoint_episode": 6000, "mode": "stochastic_3seeds",
                                             "seed": -1, "progress_bin": pb, **m,
                                             "mean_remaining_steps": float(np.mean(remc[pm])),
                                             "mean_task_length": float(np.mean(tlenc[pm])),
                                             "mean_feasible_count": float(np.mean(feasc[pm]))})
        # calibration on combined stochastic ep6000
        deciles = np.percentile(Vc, np.linspace(0, 100, 11))
        cal_rows = []
        for b in range(10):
            lo, hi = deciles[b], deciles[b + 1]
            if b == 9:
                mask = (Vc >= lo) & (Vc <= hi)
            else:
                mask = (Vc >= lo) & (Vc < hi)
            if not mask.any(): continue
            cal_rows.append({
                "scope": "ep6000_stochastic_3seeds", "decile": b + 1, "v_low": float(lo), "v_high": float(hi),
                "n": int(mask.sum()), "mean_V": float(np.mean(Vc[mask])), "mean_actual_return": float(np.mean(Gc[mask])),
                "std_actual_return": float(np.std(Gc[mask])),
                "bias_v_minus_return": float(np.mean(Vc[mask] - Gc[mask])),
                "mae": float(np.mean(np.abs(Vc[mask] - Gc[mask]))),
                "success_rate": float(np.mean(succc[mask])),
                "success_count": int(succc[mask].sum()), "failure_count": int((~succc[mask]).sum()),
                "mean_G_S_remaining": float(np.mean([float(r["G_S_remaining"]) for r in det6000_steps_for_returns][:0] or [0.0])) if False else None,
                "mean_current_step_latency_ms": float(np.mean(latc[mask])),
                "mean_feasible_count": float(np.mean(feasc[mask])),
                "mean_remaining_steps": float(np.mean(remc[mask])),
            })
        # fill calibration G_S/G_L by re-streaming stoch ep6000? compute directly from stored arrays collected separately
        cal_rows = []
        # collect G_S/G_L arrays by iterating stoch jobs (small extra pass)
        GS_c_list, GL_c_list = [], []
        for j in stoch_jobs:
            for task, rows in iter_job_steps(j, 6000, "stochastic", 0):
                for r in rows:
                    GS_c_list.append(float(r["G_S_remaining"])); GL_c_list.append(float(r["G_L_remaining"]))
        GS_c = np.asarray(GS_c_list); GL_c = np.asarray(GL_c_list)
        for b in range(10):
            lo, hi = deciles[b], deciles[b + 1]
            mask = ((Vc >= lo) & (Vc <= hi)) if b == 9 else ((Vc >= lo) & (Vc < hi))
            if not mask.any(): continue
            cal_rows.append({
                "scope": "ep6000_stochastic_3seeds", "decile": b + 1, "v_low": float(lo), "v_high": float(hi),
                "n": int(mask.sum()), "mean_V": float(np.mean(Vc[mask])), "mean_actual_return": float(np.mean(Gc[mask])),
                "std_actual_return": float(np.std(Gc[mask])),
                "bias_v_minus_return": float(np.mean(Vc[mask] - Gc[mask])),
                "mae": float(np.mean(np.abs(Vc[mask] - Gc[mask]))),
                "success_rate": float(np.mean(succc[mask])),
                "success_count": int(succc[mask].sum()), "failure_count": int((~succc[mask]).sum()),
                "mean_G_S_remaining": float(np.mean(GS_c[mask])), "std_G_S_remaining": float(np.std(GS_c[mask])),
                "mean_G_L_remaining": float(np.mean(GL_c[mask])), "std_G_L_remaining": float(np.std(GL_c[mask])),
                "mean_current_step_latency_ms": float(np.mean(latc[mask])),
                "mean_feasible_count": float(np.mean(feasc[mask])),
                "mean_remaining_steps": float(np.mean(remc[mask])),
            })
        dc.write_csv(dc.DATA / "critic_calibration.csv", cal_rows)
        # compact per-step summary for reproducible scatter/distribution figures (ep6000 stochastic 3 seeds)
        sc_path = dc.DATA / "critic_ep6000_stochastic_steps_summary.csv.gz"
        with gzip.open(sc_path, "wt", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.DictWriter(f, fieldnames=["V","G","progress","progress_bin","task_success","remaining_steps","task_length","feasible_count","current_latency_ms","energy_consumed_frac"])
            w.writeheader()
            for i in range(len(Vc)):
                w.writerow({"V": float(Vc[i]), "G": float(Gc[i]), "progress": float(progc[i]),
                            "progress_bin": progress_bin(float(progc[i])), "task_success": bool(succc[i]),
                            "remaining_steps": int(remc[i]), "task_length": int(tlenc[i]),
                            "feasible_count": int(feasc[i]), "current_latency_ms": float(latc[i]),
                            "energy_consumed_frac": float(enc[i])})
        # combined 3-seed grouped critic metrics
        def add_group_combined(group_type, labels):
            uniq = sorted(set(labels))
            for u in uniq:
                mask = np.asarray([x == u for x in labels])
                if not mask.any(): continue
                m = metrics_basic(Vc[mask], Gc[mask])
                critic_groups_rows.append({"job_id": "stoch_ep6000_all3seeds", "checkpoint_episode": 6000,
                                           "mode": "stochastic_3seeds", "group_type": group_type,
                                           "group_value": str(u), **m,
                                           "success_rate": float(np.mean(succc[mask])), "std_G": float(np.std(Gc[mask]))})
        add_group_combined("task_length_quartile", [("Q1_short" if x <= qcuts[0] else "Q2" if x <= qcuts[1] else "Q3" if x <= qcuts[2] else "Q4_long") for x in tlenc])
        rqc = np.percentile(remc, [25, 50, 75]); lqc = np.percentile(latc, [25, 50, 75]); eqc = np.percentile(enc, [25, 50, 75])
        add_group_combined("remaining_steps_quartile", [("R1_0_25" if x <= rqc[0] else "R2_25_50" if x <= rqc[1] else "R3_50_75" if x <= rqc[2] else "R4_75_100") for x in remc])
        add_group_combined("feasible_count", [int(x) for x in feasc])
        add_group_combined("current_latency_quartile", [("L1" if x <= lqc[0] else "L2" if x <= lqc[1] else "L3" if x <= lqc[2] else "L4") for x in latc])
        add_group_combined("energy_consumed_quartile", [("E1" if x <= eqc[0] else "E2" if x <= eqc[1] else "E3" if x <= eqc[2] else "E4") for x in enc])
        add_group_combined("progress_bin", [progress_bin(float(x)) for x in progc])
        # high-latency success vs low-latency failure value overlap diagnostics
        task_succ_lat_high = succc & (latc >= np.percentile(latc[succc], 50)) if succc.any() else np.zeros_like(succc)
        task_fail_lat_low = (~succc) & (latc <= np.percentile(latc[~succc], 50)) if (~succc).any() else np.zeros_like(succc)
        overlap_stats = {
            "high_latency_success_value_mean": float(np.mean(Vc[task_succ_lat_high])) if task_succ_lat_high.any() else None,
            "low_latency_failure_value_mean": float(np.mean(Vc[task_fail_lat_low])) if task_fail_lat_low.any() else None,
            "high_latency_success_value_p25_p75": [float(np.percentile(Vc[task_succ_lat_high], 25)), float(np.percentile(Vc[task_succ_lat_high], 75))] if task_succ_lat_high.any() else None,
            "low_latency_failure_value_p25_p75": [float(np.percentile(Vc[task_fail_lat_low], 25)), float(np.percentile(Vc[task_fail_lat_low], 75))] if task_fail_lat_low.any() else None,
        }
    else:
        overlap_stats = {}
    # historical buffer critic rows appended to critic_error_by_checkpoint.csv for reference
    for sm in buf_sum:
        if not sm.get("buffer_available") or not sm.get("mc_complete_chunk_rows"):
            continue
        critic_ckpt_rows.append({
            "job_id": f"historical_ppo_buf_ep{sm['checkpoint_episode']}", "checkpoint_episode": sm["checkpoint_episode"],
            "mode": "historical_training_rollout_buffer", "outcome": "all",
            "n": sm["mc_complete_chunk_rows"], "mae": sm.get("mc_critic_mae"), "mse": (sm.get("mc_critic_rmse") ** 2 if sm.get("mc_critic_rmse") is not None else None),
            "rmse": sm.get("mc_critic_rmse"), "bias_v_minus_g": sm.get("mc_critic_bias_v_minus_g"),
            "mean_V": None, "mean_G": None, "std_G": None, "std_err": None,
            "ev": sm.get("mc_critic_ev"), "pearson": sm.get("mc_critic_pearson"), "spearman": None,
            "n_tasks": sm.get("complete_episodes"),
        })
    dc.write_csv(dc.DATA / "critic_error_by_checkpoint.csv", critic_ckpt_rows)
    dc.write_csv(dc.DATA / "critic_error_by_progress.csv", critic_progress_rows)
    dc.write_csv(dc.DATA / "critic_error_by_groups.csv", critic_groups_rows)

    # ---------------- summary JSON ----------------
    # compute selected key summary numbers
    def find_summary(rows, **crit):
        for r in rows:
            if all(r.get(k) == v for k, v in crit.items()):
                return r
        return None
    summary = {
        "schema": "k11a_ppo_trajectory_analysis_summary_v1", "generated_at": dc.now_bjt(),
        "fresh_det6000_vs_historical": rep,
        "reward_step_identity": {k: v for k, v in step_identity.items()},
        "task_identity": task_identity,
        "dual_objective": {k: stats_all[k] for k in ("ep6000_deterministic", "ep6000_stochastic_3seeds", "by_progress_bin", "by_task_length_quartile_ep6000_det")},
        "critic_ep6000_stochastic_all3seeds": find_summary(critic_ckpt_rows, job_id="stoch_ep6000_all3seeds", outcome="all"),
        "critic_ep6000_stochastic_success": find_summary(critic_ckpt_rows, job_id="stoch_ep6000_all3seeds", outcome="success"),
        "critic_ep6000_stochastic_failure": find_summary(critic_ckpt_rows, job_id="stoch_ep6000_all3seeds", outcome="failure"),
        "critic_det6000_all": find_summary(critic_ckpt_rows, job_id="det_ep6000_s42", outcome="all"),
        "critic_historical_buffer_ep6000": find_summary(critic_ckpt_rows, job_id="historical_ppo_buf_ep6000", outcome="all"),
        "critic_value_overlap_stats": overlap_stats,
        "same_expert_ep6000_det": next((r for r in regret_rows if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"), None),
        "same_expert_ep6000_stoch": next((r for r in regret_rows if r["job_kind"] == "ep6000_stoch" and r["stratum"] == "all"), None),
        "same_expert_checkpoint_trend": [r for r in regret_rows if r["stratum"] == "all" and r["job_kind"].startswith("det_ep")],
        "same_expert_task_extra_latency_summary": task_extra_summary,
        "dominance_ep6000_det": next((r for r in dom_rows if r["job_kind"] == "det_ep6000" and r["stratum"] == "all"), None),
        "dominance_ep6000_stoch": next((r for r in dom_rows if r["job_kind"] == "ep6000_stoch" and r["stratum"] == "all"), None),
        "prior_agreement_ep6000": prior_summary,
        "gae_recompute_max_abs_error_vs_stored": gae_recompute_max_err,
        "gae_lambda_sensitivity_all": [r for r in lam_rows if r["progress_bin"] == "all" and r["scope"] in ("det_ep6000", "stoch_ep6000")],
        "n_steps_analyzed": total_steps_all,
        "n_jobs": len(JOB_META),
        "job_journals": {jid: {"n_tasks": len(journals[jid]), "n_steps": sum(int(r["decision_steps"]) for r in journals[jid])} for jid, _, _, _ in JOB_META},
    }
    dc.write_json_atomic(dc.DATA / "critic_analysis_summary.json", {
        "generated_at": dc.now_bjt(), "critic_rows": critic_ckpt_rows, "overlap": overlap_stats,
    })
    dc.write_json_atomic(dc.DATA / "trajectory_analysis_summary.json", summary)
    # copy detailed steps to server noted; small main outputs in repo
    dc.write_json_atomic(dc.DATA / "step_data_manifest.json", {
        "generated_at": dc.now_bjt(),
        "dual_objective_returns_csv": str(dc.DATA / "dual_objective_returns.csv"),
        "detailed_step_csv_gz": str(det_detail_path),
        "detailed_step_rows": len(step_detail_rows),
        "detailed_step_sha256": dc.sha256_file(det_detail_path) if det_detail_path.exists() else None,
        "historical_buffer_audit": str(dc.DATA / "historical_rollout_buffer_audit.csv"),
        "branch_states_npz": str(dc.DATA / "branch_target_states.npz"),
        "note": "Large trajectory step files for all jobs remain on server under /data/citynav_mec/runs/p9_k/k11a_ppo_diagnostic/jobs/<job_id>/steps/; ep6000 deterministic compact detailed step CSV (with masks/candidate arrays) is preserved compressed in data/.",
    })
    # stage marker
    dc.write_json_atomic(dc.DATA / "trajectory_analysis_done.json", {"time": dc.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "steps": total_steps_all, "reward_checks_pass": all(bool(r["pass"]) for r in rc_rows),
                      "critic_stoch": summary["critic_ep6000_stochastic_all3seeds"],
                      "same_expert_det": summary["same_expert_ep6000_det"]}, ensure_ascii=False, indent=2))


# q_sr map loaded after diag_common import; define before main uses
_, Q_SR, Q_F1, _ = dc.load_quality()
QMAP = {dc.EXPERT_ORDER[i]: float(Q_SR[i]) for i in range(5)}

if __name__ == "__main__":
    main()
