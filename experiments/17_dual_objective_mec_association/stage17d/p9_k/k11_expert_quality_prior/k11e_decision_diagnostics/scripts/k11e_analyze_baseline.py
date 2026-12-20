#!/usr/bin/env python3
"""Streaming baseline step-log diagnostics per algorithm:
same-expert latency selection/regret, node/action concentration + network outputs,
dual latency consistency, frozen-trajectory counterfactual, baseline reproduction,
historical training exploration-window analysis."""
from __future__ import annotations
import gzip, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
ROOT = kd.ROOT; DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
ALGOS = kd.ALGOS; EXPERT_ORDER = kd.EXPERT_ORDER; TOL = kd.SAME_EXPERT_TIE_TOL_MS
HIST = {"dqn": kd.K11A_ROOT / "dev300/dqn/ep5000/journal.jsonl",
        "ddpg": kd.K11A_ROOT / "dev300/ddpg/ep5000/journal.jsonl",
        "ppo": kd.K11A_ROOT / "dev300/ppo/ep5000/journal.jsonl",
        "sac": kd.EXT_ROOT / "dev300/sac/ep5000/journal.jsonl",
        "td3": kd.EXT_ROOT / "dev300/td3/ep4000/journal.jsonl"}
TRAIN_HIST = {"dqn": kd.kc.SERVER_RUN_ROOT / "K11-A/D_dqn/history.jsonl",
              "ddpg": kd.kc.SERVER_RUN_ROOT / "K11-A/D_ddpg/history.jsonl",
              "ppo": kd.kc.SERVER_RUN_ROOT / "K11-A/D_ppo/history.jsonl",
              "sac": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/history.jsonl"),
              "td3": Path("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/history.jsonl")}


def pct(xs, p):
    if not xs: return None
    return float(np.percentile(np.asarray(xs, float), p))


def rankdata(a):
    a = np.asarray(a, float); n = len(a)
    order = np.argsort(a, kind="mergesort"); ranks = np.empty(n, float); sa = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx = rankdata(x); ry = rankdata(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12: return None
    return float(np.corrcoef(rx, ry)[0, 1])


def qstats(vals):
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, float)
    return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std()), "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max()),
            "min": float(a.min())}


def analyze(algo):
    outdir = ROOT / "baseline" / algo
    jp = outdir / "journal.jsonl"; slp = outdir / "step_log.jsonl.gz"
    comp = json.loads((outdir / "complete.json").read_text())
    jrows = [json.loads(l) for l in open(jp) if l.strip()]
    task_succ = {str(r["task_id"]): bool(r["success"]) for r in jrows}
    # ---------- accumulators ----------
    n_policy = 0; n_no_feas = 0; n_tasks = 0
    same_total = 0; same_comp = 0; same_sel_min = 0; same_slower = 0; same_tie_exact = 0
    bin_lt1 = 0; bin_gt5 = 0; bin_gt10 = 0; bin_gt20 = 0; bin_gt50 = 0
    regrets_comp = []; regrets_all = []; regrets_succ = []; regrets_fail = []; regret_slow = []
    regret_succ_comp = []; regret_fail_comp = []
    # per expert
    exp_stats = {e: {"comparable_steps": 0, "selected_min": 0, "regret_sum": 0.0, "selected_steps": 0,
                     "node_choice_when_selected": {i: 0 for i in range(10)},
                     "node_feasible_opportunities": {i: 0 for i in range(10)},
                     "node_selected_all_opportunities": {i: 0 for i in range(10)}} for e in EXPERT_ORDER}
    # per node strata
    strata = ["all", "all10_feasible", "success", "failure"]
    node_stats = {s: {i: {"total_decisions": 0, "feasible": 0, "selected": 0, "min_latency": 0,
                           "same_expert_min": 0, "max_quality": 0, "faster_opportunity": 0, "faster_selected": 0,
                           "slower_opportunity": 0, "slower_selected": 0, "unselected_feasible": 0}
                      for i in range(10)} for s in strata}
    expert_counts = {s: {e: 0 for e in EXPERT_ORDER} for s in strata}
    expert_selected_stratum = {s: 0 for s in strata}
    node_meta = {}
    # network per-node output stats
    net_node = {i: {"score_sum": 0.0, "score_sq_sum": 0.0, "score_min": float("inf"), "score_max": float("-inf"),
                    "count": 0, "top1": 0, "top2": 0, "top3": 0, "rank_sum": 0.0, "rank_count": 0,
                    "feasible_count": 0} for i in range(10)}
    net_metrics = defaultdict(list)
    agree_actor_critic_n = 0; agree_actor_critic_k = 0
    agree_sac_minq_n = 0; agree_sac_minq_k = 0
    score_keys = {"dqn": "raw_q", "ppo": "raw_logits", "sac": "raw_logits", "ddpg": "actor_logits", "td3": "actor_logits"}
    # dual latency
    dual_overall = {"old_comm": [], "new_comm": [], "old_e2e": [], "new_coll": []}
    err_e2e = []; err_comm = []; rel_e2e = []
    group_dual = defaultdict(list)  # (dim, value) -> list of (old_c, new_c, old_e, new_e)
    rho_e2e = []; rho_comm = []
    min_agree_all_k = 0; min_agree_all_n = 0; min_agree_feas_k = 0; min_agree_feas_n = 0
    top3_overlap_sum = 0; top3_n = 0; pair_rev_k = 0; pair_total = 0
    # task counterfactual + D consistency
    task_cf = defaultdict(lambda: {"D_orig": 0.0, "D_est": 0.0, "T": 0, "steps": 0})
    # dual sample for plots
    rng = np.random.default_rng(42)
    dual_sample = []
    regrets_store = []
    step_count = 0
    with gzip.open(slp, "rt", encoding="utf-8") as f:
        for ln in f:
            try: r = json.loads(ln)
            except Exception: continue
            tid = str(r["task_id"]); task_succ_flag = task_succ.get(tid, False)
            if r.get("policy_called") is not True:
                n_no_feas += 1; continue
            if r.get("step_index", 0) == 0: n_tasks += 1
            n_policy += 1; step_count += 1
            sel = int(r["selected_node"]); sel_exp = r["selected_expert"]
            cands = r["candidates"]; fm = np.asarray(r["feasible_mec_mask"]) > 0.5
            nfeas = int(fm.sum())
            if not node_meta:
                for c in cands:
                    node_meta[c["node_index"]] = {"gbs_id": c["gbs_id"], "model_type": c["model_type"]}
            # ---------- same-expert ----------
            lat = np.asarray([float(c["actual_service_latency_ms"]) for c in cands])
            mtypes = [c["model_type"] for c in cands]
            qs = np.asarray([float(c["expert_quality_sr"]) for c in cands])
            feas_idx = np.where(fm)[0]
            if nfeas > 0:
                same_feas = [i for i in feas_idx if mtypes[i] == sel_exp]
                same_total += 1
                d_sel = float(lat[sel]); d_min_same = float(min(lat[i] for i in same_feas))
                reg = d_sel - d_min_same
                regrets_all.append(reg)
                if task_succ_flag: regrets_succ.append(reg)
                else: regrets_fail.append(reg)
                regrets_store.append((reg, task_succ_flag))
                if len(same_feas) >= 2:
                    same_comp += 1
                    regrets_comp.append(reg)
                    if task_succ_flag: regret_succ_comp.append(reg)
                    else: regret_fail_comp.append(reg)
                    if reg <= TOL: same_sel_min += 1
                    else:
                        same_slower += 1; regret_slow.append(reg)
                    if reg <= TOL and np.sum(np.abs(lat[same_feas] - d_min_same) <= TOL) > 1: same_tie_exact += 1
                    if reg < 1.0: bin_lt1 += 1
                    if reg > 5.0: bin_gt5 += 1
                    if reg > 10.0: bin_gt10 += 1
                    if reg > 20.0: bin_gt20 += 1
                    if reg > 50.0: bin_gt50 += 1
                    es = exp_stats[sel_exp]
                    es["comparable_steps"] += 1; es["regret_sum"] += reg
                    if reg <= TOL: es["selected_min"] += 1
            # expert stats
            es = exp_stats[sel_exp]; es["selected_steps"] += 1; es["node_choice_when_selected"][sel] += 1
            for i in feas_idx:
                if mtypes[i] == sel_exp: es["node_feasible_opportunities"][i] += 1
                es["node_selected_all_opportunities"][i] += int(i == sel)
            # ---------- node strata ----------
            all10 = bool(nfeas == 10)
            layers = ["all"]
            if all10: layers.append("all10_feasible")
            layers.append("success" if task_succ_flag else "failure")
            # precompute per-node indicators
            min_feas_lat = float(lat[feas_idx].min()) if nfeas else None
            max_feas_q = float(qs[feas_idx].max()) if nfeas else None
            same_min_by_exp = {}
            for e in EXPERT_ORDER:
                fe = [i for i in feas_idx if mtypes[i] == e]
                if fe: same_min_by_exp[e] = min(float(lat[i]) for i in fe)
            for s in layers:
                expert_counts[s][sel_exp] += 1; expert_selected_stratum[s] += 1
                for i in range(10):
                    st = node_stats[s][i]; st["total_decisions"] += 1
                    fi = bool(fm[i])
                    if fi:
                        st["feasible"] += 1
                        if i == sel: st["selected"] += 1
                        else: st["unselected_feasible"] += 1
                        if lat[i] <= min_feas_lat + TOL: st["min_latency"] += 1
                        if lat[i] <= same_min_by_exp[mtypes[i]] + TOL: st["same_expert_min"] += 1
                        if abs(qs[i] - max_feas_q) <= 1e-12: st["max_quality"] += 1
                        peer = [j for j in feas_idx if j != i and mtypes[j] == mtypes[i]]
                        if peer:
                            peer_min = min(float(lat[j]) for j in peer)
                            if lat[i] < peer_min - TOL:
                                st["faster_opportunity"] += 1
                                if i == sel: st["faster_selected"] += 1
                            elif lat[i] > peer_min + TOL:
                                st["slower_opportunity"] += 1
                                if i == sel: st["slower_selected"] += 1
            # ---------- network outputs ----------
            po = r.get("policy_outputs") or {}
            sk = score_keys[algo]
            scores = np.asarray(po.get(sk, [0.0]*10), float)
            masked_scores = scores.copy(); masked_scores[~fm] = -1e18
            order_feas = [int(i) for i in np.argsort(-masked_scores) if fm[i]]
            ranks = {i: pos + 1 for pos, i in enumerate(order_feas)}
            for i in range(10):
                nn = net_node[i]; nn["score_sum"] += float(scores[i]); nn["score_sq_sum"] += float(scores[i]) ** 2
                nn["score_min"] = min(nn["score_min"], float(scores[i])); nn["score_max"] = max(nn["score_max"], float(scores[i]))
                nn["count"] += 1
                if fm[i]:
                    nn["feasible_count"] += 1
                    rk = ranks.get(i, 99); nn["rank_sum"] += rk; nn["rank_count"] += 1
                    if rk == 1: nn["top1"] += 1
                    if rk <= 2: nn["top2"] += 1
                    if rk <= 3: nn["top3"] += 1
            if len(order_feas) >= 2:
                net_metrics["top1_top2_gap"].append(float(masked_scores[order_feas[0]] - masked_scores[order_feas[1]]))
            if len(order_feas) >= 1:
                net_metrics["feasible_score_range"].append(float(masked_scores[order_feas[0]] - masked_scores[order_feas[-1]]))
                net_metrics["selected_minus_best"].append(float(scores[sel] - masked_scores[order_feas[0]]))
                others = [i for i in order_feas if i != sel]
                if others:
                    net_metrics["selected_minus_mean_other"].append(float(scores[sel] - np.mean(scores[others])))
            if "entropy" in po and po["entropy"] is not None: net_metrics["policy_entropy"].append(float(po["entropy"]))
            if "value_prediction" in po and po["value_prediction"] is not None: net_metrics["value_prediction"].append(float(po["value_prediction"]))
            if "top1_prob" in po and po["top1_prob"] is not None: net_metrics["top1_prob"].append(float(po["top1_prob"]))
            if "action_rank" in po and po["action_rank"] is not None: net_metrics["selected_action_rank"].append(float(po["action_rank"]))
            if algo == "sac":
                if po.get("actor_q_agree") is not None:
                    agree_sac_minq_n += 1; agree_sac_minq_k += int(bool(po["actor_q_agree"]))
            if algo in ("ddpg", "td3"):
                if po.get("actor_critic_agree") is not None:
                    agree_actor_critic_n += 1; agree_actor_critic_k += int(bool(po["actor_critic_agree"]))
                if po.get("actor_q_gap") is not None: net_metrics["actor_q_gap"].append(float(po["actor_q_gap"]))
            # ---------- dual latency ----------
            old_c = np.asarray([float(c["legacy_communication_latency_ms"]) for c in cands])
            new_c = np.asarray([float(c["new_communication_latency_ms"]) for c in cands])
            old_e = np.asarray([float(c["legacy_e2e_latency_ms"]) for c in cands])
            new_e = np.asarray([float(c["actual_service_latency_ms"]) for c in cands])
            dual_overall["old_comm"].extend(old_c.tolist()); dual_overall["new_comm"].extend(new_c.tolist())
            dual_overall["old_e2e"].extend(old_e.tolist()); dual_overall["new_coll"].extend(new_e.tolist())
            ec = old_c - new_c; ee = old_e - new_e
            err_comm.extend(ec.tolist()); err_e2e.extend(ee.tolist())
            rel_e2e.extend((np.abs(ee) / np.maximum(np.abs(new_e), 1e-9)).tolist())
            # group dims
            for i in range(10):
                dbin = int(min(9, float(cands[i]["distance_m"]) // 50.0))
                lbin = int(min(9, max(0.0, new_e[i]) // 25.0))
                for dim, val in [("model_type", mtypes[i]), ("node_index", f"G{i+1}"), ("map", r["map"]),
                                 ("distance_bin_50m", f"{dbin*50}-{(dbin+1)*50}m"), ("new_coll_bin_25ms", f"{lbin*25}-{(lbin+1)*25}ms")]:
                    group_dual[(dim, str(val))].append((float(old_c[i]), float(new_c[i]), float(old_e[i]), float(new_e[i])))
                if len(dual_sample) < 4000 and rng.random() < 0.08:
                    dual_sample.append([float(old_e[i]), float(new_e[i]), float(old_c[i]), float(new_c[i]),
                                        float(cands[i]["distance_m"]), float(cands[i]["actual_service_latency_ms"])])
            rh = spearman(old_e, new_e)
            if rh is not None: rho_e2e.append(rh)
            rh2 = spearman(old_c, new_c)
            if rh2 is not None: rho_comm.append(rh2)
            min_old_all = int(np.argmin(old_e)); min_new_all = int(np.argmin(new_e))
            min_agree_all_n += 1; min_agree_all_k += int(min_old_all == min_new_all)
            if nfeas:
                oldf = old_e.copy(); oldf[~fm] = 1e18; newf = new_e.copy(); newf[~fm] = 1e18
                min_agree_feas_n += 1; min_agree_feas_k += int(int(np.argmin(oldf)) == int(np.argmin(newf)))
            top_old = set(np.argsort(old_e)[:3].tolist()); top_new = set(np.argsort(new_e)[:3].tolist())
            top3_overlap_sum += len(top_old & top_new); top3_n += 1
            for i in range(10):
                for j in range(i + 1, 10):
                    if old_e[i] != old_e[j] and new_e[i] != new_e[j]:
                        pair_total += 1
                        if (old_e[i] - old_e[j]) * (new_e[i] - new_e[j]) < 0: pair_rev_k += 1
            # ---------- task counterfactual sums ----------
            tcf = task_cf[tid]
            tcf["D_orig"] += d_sel if nfeas else 0.0
            # min same expert latency for selected expert (or selected latency if only one)
            if nfeas:
                min_same = float(min(lat[i] for i in feas_idx if mtypes[i] == sel_exp))
                tcf["D_est"] += min_same; tcf["T"] += 1; tcf["steps"] += 1
    # ---------- summarize ----------
    node_types_obs = [node_meta[i]["model_type"] for i in range(10)] if node_meta else []
    expected_types = ["small", "medium", "ts", "tm", "large"] * 2
    # same-expert summary
    def safe_div(a, b): return (a / b) if b else None
    same_summary = {
        "algorithm": algo, "tasks": n_tasks, "policy_decision_steps": n_policy, "no_feasible_terminal_steps": n_no_feas,
        "same_expert_total_service_steps": same_total, "same_expert_comparable_steps": same_comp,
        "same_expert_comparable_fraction": safe_div(same_comp, n_policy),
        "same_expert_min_selection_count": same_sel_min, "same_expert_min_selection_rate": safe_div(same_sel_min, same_comp),
        "same_expert_slower_selection_count": same_slower,
        "same_expert_slower_selection_rate": safe_div(same_slower, same_comp),
        "same_expert_exact_tie_steps": same_tie_exact,
        "same_expert_min_choice_bins": {"strict_faster_or_tie": same_sel_min, "strict_slower": same_slower,
                                        "regret_lt_1ms": bin_lt1, "regret_gt_5ms": bin_gt5,
                                        "regret_gt_10ms": bin_gt10, "regret_gt_20ms": bin_gt20, "regret_gt_50ms": bin_gt50},
        "regret_comparable_stats_ms": qstats(regrets_comp),
        "regret_conditional_on_slower_ms": qstats(regret_slow),
        "regret_all_effective_steps_mean_ms": float(np.mean(regrets_all)) if regrets_all else None,
        "regret_all_effective_steps_stats_ms": qstats(regrets_all),
        "regret_success_tasks_steps_stats_ms": qstats(regrets_succ),
        "regret_failure_tasks_steps_stats_ms": qstats(regrets_fail),
        "regret_success_tasks_comparable_stats_ms": qstats(regret_succ_comp),
        "regret_failure_tasks_comparable_stats_ms": qstats(regret_fail_comp),
        "by_expert": {e: {"comparable_steps": v["comparable_steps"], "selected_steps": v["selected_steps"],
                          "selected_min": v["selected_min"],
                          "selected_min_rate_when_comparable": safe_div(v["selected_min"], v["comparable_steps"]),
                          "mean_regret_ms_when_comparable": safe_div(v["regret_sum"], v["comparable_steps"]),
                          "node_choice_when_selected": {f"G{i+1}": v["node_choice_when_selected"][i] for i in range(10)},
                          "node_choice_conditional_on_expert_selected": {f"G{i+1}": safe_div(v["node_choice_when_selected"][i], v["selected_steps"]) for i in range(10) if v["node_choice_when_selected"][i] > 0},
                          "node_feasible_opportunities": {f"G{i+1}": v["node_feasible_opportunities"][i] for i in range(10)},
                          "node_selection_frequency_given_feasible": {f"G{i+1}": safe_div(v["node_selected_all_opportunities"][i], v["node_feasible_opportunities"][i]) for i in range(10) if v["node_feasible_opportunities"][i] > 0}}
                      for e, v in exp_stats.items()},
    }
    # node stats strata
    node_rows = []
    for s in strata:
        for i in range(10):
            st = node_stats[s][i]
            node_rows.append({"algorithm": algo, "stratum": s, "node_index": i, "gbs_id": node_meta.get(i, {}).get("gbs_id", f"G{i+1}"),
                              "model_type": node_meta.get(i, {}).get("model_type", ""),
                              "total_decision_steps": st["total_decisions"], "feasible_count": st["feasible"],
                              "feasible_rate": safe_div(st["feasible"], st["total_decisions"]),
                              "selected_count": st["selected"], "selection_rate": safe_div(st["selected"], st["total_decisions"]),
                              "selected_over_feasible": safe_div(st["selected"], st["feasible"]),
                              "unselected_feasible_count": st["unselected_feasible"],
                              "lowest_latency_count": st["min_latency"],
                              "same_expert_lowest_latency_count": st["same_expert_min"],
                              "highest_quality_count": st["max_quality"],
                              "faster_than_same_expert_opportunities": st["faster_opportunity"],
                              "selected_when_faster_count": st["faster_selected"],
                              "selected_when_faster_ratio": safe_div(st["faster_selected"], st["faster_opportunity"]),
                              "slower_than_same_expert_opportunities": st["slower_opportunity"],
                              "selected_when_slower_count": st["slower_selected"],
                              "selected_when_slower_ratio": safe_div(st["slower_selected"], st["slower_opportunity"])})
    # action concentration
    sel_counts = np.asarray([node_stats["all"][i]["selected"] for i in range(10)], float)
    tot = sel_counts.sum() or 1.0
    p = sel_counts / tot
    nz = p[p > 0]
    H = float(-np.sum(nz * np.log(nz))) if len(nz) else 0.0
    sorted_p = np.sort(p)[::-1]
    exp_counts_selected = {e: expert_counts["all"][e] for e in EXPERT_ORDER}
    conc = {"algorithm": algo, "total_decision_steps": n_policy, "total_selected": int(tot),
            "node_selection_counts": {f"G{i+1}": int(sel_counts[i]) for i in range(10)},
            "node_selection_shares": {f"G{i+1}": float(sel_counts[i] / tot) for i in range(10)},
            "top1_node_share": float(sorted_p[0]), "top2_node_share": float(sorted_p[:2].sum()),
            "top4_node_share": float(sorted_p[:4].sum()), "used_node_count": int(np.sum(sel_counts > 0)),
            "expert_selection_counts": exp_counts_selected,
            "used_expert_count": int(sum(1 for v in exp_counts_selected.values() if v > 0)),
            "expert_selection_shares": {e: float(exp_counts_selected[e] / tot) for e in EXPERT_ORDER},
            "empirical_entropy_H_selection": H, "empirical_H_norm": float(H / math.log(10.0)),
            "effective_actions_expH": float(math.exp(H)), "HHI": float(np.sum(p ** 2)),
            "all10_feasible_steps": sum(1 for _ in []) if False else None,
            "network_output_stats": {f"G{i+1}": {"mean_raw_score": safe_div(net_node[i]["score_sum"], net_node[i]["count"]),
                                                  "std_raw_score": (math.sqrt(max(0.0, net_node[i]["score_sq_sum"] / max(net_node[i]["count"], 1) - (net_node[i]["score_sum"] / max(net_node[i]["count"], 1)) ** 2)) if net_node[i]["count"] else None),
                                                  "min_raw_score": net_node[i]["score_min"] if net_node[i]["count"] else None,
                                                  "max_raw_score": net_node[i]["score_max"] if net_node[i]["count"] else None,
                                                  "mean_action_rank_among_feasible": safe_div(net_node[i]["rank_sum"], net_node[i]["rank_count"]),
                                                  "feasible_count": net_node[i]["feasible_count"],
                                                  "top1_count": net_node[i]["top1"], "top1_rate_given_feasible": safe_div(net_node[i]["top1"], net_node[i]["feasible_count"]),
                                                  "top2_rate_given_feasible": safe_div(net_node[i]["top2"], net_node[i]["feasible_count"]),
                                                  "top3_rate_given_feasible": safe_div(net_node[i]["top3"], net_node[i]["feasible_count"]),
                                                  "never_top3": bool(net_node[i]["top3"] == 0)}
                                              for i in range(10)},
            "network_metrics": {k: qstats(v) for k, v in net_metrics.items()},
            "actor_critic_agreement_rate": (safe_div(agree_actor_critic_k, agree_actor_critic_n) if agree_actor_critic_n else None),
            "sac_actor_minq_agreement_rate": (safe_div(agree_sac_minq_k, agree_sac_minq_n) if agree_sac_minq_n else None),
            "node_types_observed": node_types_obs, "node_types_match_expected_5x2": node_types_obs == expected_types,
            "stratum_expert_shares": {s: {e: safe_div(expert_counts[s][e], expert_selected_stratum[s]) for e in EXPERT_ORDER} for s in strata},
            "all10_feasible_step_count": sum(1 for _ in []) if False else None}
    # recompute all10 feasible count from node_stats stratum total_decisions (same for all nodes)
    conc["all10_feasible_step_count"] = node_stats["all10_feasible"][0]["total_decisions"]
    conc["all10_feasible_node_selection_shares"] = {f"G{i+1}": safe_div(node_stats["all10_feasible"][i]["selected"], node_stats["all10_feasible"][i]["total_decisions"]) for i in range(10)}
    # dual latency summary
    def err_stats(old, new):
        o = np.asarray(old, float); n = np.asarray(new, float); e = o - n; ae = np.abs(e)
        rel = ae / np.maximum(np.abs(n), 1e-9)
        return {"n": int(len(o)), "old_mean": float(o.mean()), "new_mean": float(n.mean()),
                "mean_signed_error_old_minus_new": float(e.mean()), "mae": float(ae.mean()),
                "rmse": float(math.sqrt(np.mean(e * e))), "median_abs": float(np.median(ae)),
                "p90_abs": float(np.percentile(ae, 90)), "p95_abs": float(np.percentile(ae, 95)), "max_abs": float(ae.max()),
                "median_rel": float(np.median(rel)), "mean_rel": float(rel.mean()), "p90_rel": float(np.percentile(rel, 90)),
                "p95_rel": float(np.percentile(rel, 95))}
    dual_summary = {
        "algorithm": algo, "n_steps": n_policy,
        "old_comm_vs_new_comm": err_stats(dual_overall["old_comm"], dual_overall["new_comm"]),
        "old_e2e_vs_new_coll": err_stats(dual_overall["old_e2e"], dual_overall["new_coll"]),
        "spearman_old_e2e_vs_new_coll_per_step": qstats(rho_e2e),
        "spearman_old_comm_vs_new_comm_per_step": qstats(rho_comm),
        "min_latency_node_agreement_all10": safe_div(min_agree_all_k, min_agree_all_n),
        "min_latency_node_agreement_all10_counts": [min_agree_all_k, min_agree_all_n],
        "min_latency_node_agreement_feasible": safe_div(min_agree_feas_k, min_agree_feas_n),
        "min_latency_node_agreement_feasible_counts": [min_agree_feas_k, min_agree_feas_n],
        "top3_lowest_latency_overlap_mean": safe_div(top3_overlap_sum, top3_n),
        "pairwise_order_reversal_fraction": safe_div(pair_rev_k, pair_total),
        "pairwise_order_reversal_counts": [pair_rev_k, pair_total],
    }
    dual_groups = []
    for (dim, val), vals in sorted(group_dual.items()):
        arr = np.asarray(vals, float)
        oc, nc, oe, ne = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        es_e = err_stats(oe, ne); es_c = err_stats(oc, nc)
        dual_groups.append({"algorithm": algo, "group_dim": dim, "group_value": val, "n_candidates": int(len(arr)),
                            "mae_old_comm_new_comm": es_c["mae"], "mae_old_e2e_new_coll": es_e["mae"],
                            "rmse_old_e2e_new_coll": es_e["rmse"], "median_abs_e2e": es_e["median_abs"],
                            "p90_abs_e2e": es_e["p90_abs"], "p95_abs_e2e": es_e["p95_abs"], "max_abs_e2e": es_e["max_abs"],
                            "mean_rel_e2e": es_e["mean_rel"], "median_rel_e2e": es_e["median_rel"]})
    # frozen counterfactual
    cf_tasks = []
    for r in jrows:
        tid = str(r["task_id"]); S = bool(r["success"]); T = int(r["valid_mec_service_count"])
        tcf = task_cf.get(tid, {"D_orig": 0.0, "D_est": 0.0, "T": 0})
        D_orig = tcf["D_orig"] if tcf["steps"] > 0 else float(r["cumulative_e2e_ms"])
        D_est = tcf["D_est"] if tcf["steps"] > 0 else D_orig
        T_step = tcf["T"] if tcf["T"] > 0 else T
        L_orig = D_orig / T_step if T_step > 0 else None; L_est = D_est / T_step if T_step > 0 else None
        r_orig = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L_orig / 400.0)) if T_step > 0 else 0.0
        r_est = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L_est / 400.0)) if T_step > 0 else 0.0
        cf_tasks.append({"task_id": tid, "success": S, "T": T_step, "D_orig": D_orig, "D_est": D_est,
                         "L_orig": L_orig, "L_est": L_est, "reward_actual_from_journal": float(r["actual_episode_reward"]),
                         "reward_orig_formula": r_orig, "reward_est_formula": r_est, "delta_reward": r_est - r_orig,
                         "D_orig_vs_journal_abs_err": abs(D_orig - float(r["cumulative_e2e_ms"]))})
    succ_cf = [x for x in cf_tasks if x["success"] and x["T"] > 0]
    valid_cf = [x for x in cf_tasks if x["T"] > 0]
    cf_summary = {
        "algorithm": algo, "interpretation": "Frozen-Trajectory Counterfactual Estimate (NOT closed-loop; trajectory fixed; S_i and T_i fixed)",
        "n_tasks": len(cf_tasks), "n_tasks_T_gt_0": len(valid_cf), "n_tasks_success": len(succ_cf),
        "max_abs_D_orig_vs_journal_error": max((x["D_orig_vs_journal_abs_err"] for x in cf_tasks), default=0.0),
        "all_tasks_T_gt_0_avg_single_step_latency_orig_ms": float(np.mean([x["L_orig"] for x in valid_cf])) if valid_cf else None,
        "all_tasks_T_gt_0_avg_single_step_latency_est_ms": float(np.mean([x["L_est"] for x in valid_cf])) if valid_cf else None,
        "all_tasks_T_gt_0_delta_single_step_latency_ms": (float(np.mean([x["L_est"] - x["L_orig"] for x in valid_cf])) if valid_cf else None),
        "avg_cumulative_latency_orig_ms_all_T_gt_0": float(np.mean([x["D_orig"] for x in valid_cf])) if valid_cf else None,
        "avg_cumulative_latency_est_ms_all_T_gt_0": float(np.mean([x["D_est"] for x in valid_cf])) if valid_cf else None,
        "delta_cumulative_latency_ms_all_T_gt_0": (float(np.mean([x["D_est"] - x["D_orig"] for x in valid_cf])) if valid_cf else None),
        "success_avg_single_step_latency_orig_ms": float(np.mean([x["L_orig"] for x in succ_cf])) if succ_cf else None,
        "success_avg_single_step_latency_est_ms": float(np.mean([x["L_est"] for x in succ_cf])) if succ_cf else None,
        "success_delta_single_step_latency_ms": (float(np.mean([x["L_est"] - x["L_orig"] for x in succ_cf])) if succ_cf else None),
        "success_avg_cumulative_latency_orig_ms": float(np.mean([x["D_orig"] for x in succ_cf])) if succ_cf else None,
        "success_avg_cumulative_latency_est_ms": float(np.mean([x["D_est"] for x in succ_cf])) if succ_cf else None,
        "success_delta_cumulative_latency_ms": (float(np.mean([x["D_est"] - x["D_orig"] for x in succ_cf])) if succ_cf else None),
        "avg_reward_actual_journal": float(np.mean([x["reward_actual_from_journal"] for x in cf_tasks])),
        "avg_reward_orig_formula": float(np.mean([x["reward_orig_formula"] for x in cf_tasks])),
        "avg_reward_est_formula": float(np.mean([x["reward_est_formula"] for x in cf_tasks])),
        "mean_delta_reward_est_minus_orig": float(np.mean([x["delta_reward"] for x in cf_tasks])),
        "sum_delta_D_ms": float(np.sum([x["D_est"] - x["D_orig"] for x in cf_tasks])),
    }
    # baseline reproduction
    hrows = [json.loads(l) for l in open(HIST[algo]) if l.strip()]
    repro = {"algorithm": algo, "historical_journal": str(HIST[algo]), "n_expected": len(hrows), "n_baseline": len(jrows),
             "task_ids_order_match": [str(r["task_id"]) for r in jrows] == [str(r["task_id"]) for r in hrows],
             "success_flags_match": all(bool(a["success"]) == bool(b["success"]) for a, b in zip(jrows, hrows)),
             "termination_reason_match": all(str(a["termination_reason"]) == str(b["termination_reason"]) for a, b in zip(jrows, hrows)),
             "valid_service_count_match": all(int(a["valid_mec_service_count"]) == int(b["valid_mec_service_count"]) for a, b in zip(jrows, hrows)),
             "expert_selection_counts_match": all(a["expert_selection_counts"] == b["expert_selection_counts"] for a, b in zip(jrows, hrows)),
             "max_abs_error_reward": max(abs(float(a["actual_episode_reward"]) - float(b["actual_episode_reward"])) for a, b in zip(jrows, hrows)),
             "max_abs_error_D_ms": max(abs(float(a["cumulative_e2e_ms"]) - float(b["cumulative_e2e_ms"])) for a, b in zip(jrows, hrows)),
             "max_abs_error_avg_single_step_latency_ms": max(abs(float(a["avg_single_step_latency_ms"] or 0) - float(b["avg_single_step_latency_ms"] or 0)) for a, b in zip(jrows, hrows)),
             "n_success_baseline": sum(1 for r in jrows if r["success"]), "n_success_historical": sum(1 for r in hrows if r["success"])}
    repro["reproduced_exactly_with_tolerance_1e-6"] = bool(repro["task_ids_order_match"] and repro["success_flags_match"] and repro["termination_reason_match"] and repro["valid_service_count_match"] and repro["max_abs_error_reward"] < 1e-6 and repro["max_abs_error_D_ms"] < 1e-6)
    # training windows
    train_windows = training_windows(algo)
    # save arrays for plots
    np.savez_compressed(DATA / f"partial_{algo}_arrays.npz",
                        regrets_comp=np.asarray(regrets_comp, float),
                        regrets_comp_success=np.asarray(regret_succ_comp, float),
                        regrets_comp_failure=np.asarray(regret_fail_comp, float),
                        dual_sample=np.asarray(dual_sample, float),
                        dual_err_e2e_sample=np.asarray(err_e2e[:50000], float),
                        dual_rho=np.asarray(rho_e2e, float))
    partial = {"algorithm": algo, "n_tasks": n_tasks, "n_policy_steps": n_policy, "no_feasible_steps": n_no_feas,
               "node_meta": {f"G{i+1}": node_meta.get(i, {}) for i in range(10)},
               "same_expert": same_summary, "node_selection_rows": node_rows,
               "action_concentration": conc, "dual_latency": dual_summary, "dual_group_rows": dual_groups,
               "frozen_trajectory_counterfactual": cf_summary, "baseline_reproduction": repro,
               "training_windows": train_windows, "complete_metrics": comp.get("metrics"),
               "complete_audit_pass": comp.get("audit_pass"), "step_log_sha256": comp.get("step_log_sha256")}
    (DATA / f"partial_{algo}.json").write_text(json.dumps(partial, indent=2) + "\n")
    # quick stats for live monitor
    quick = {"algorithm": algo, "decision_steps_read": n_policy, "same_expert_comparable_steps": same_comp,
             "same_expert_min_rate": same_summary["same_expert_min_selection_rate"],
             "same_expert_mean_regret_ms": same_summary["regret_comparable_stats_ms"].get("mean"),
             "top1_share": conc["top1_node_share"], "top4_share": conc["top4_node_share"],
             "dual_latency_old_e2e_vs_new_coll_mae_ms": dual_summary["old_e2e_vs_new_coll"]["mae"],
             "dual_latency_old_e2e_vs_new_coll_rmse_ms": dual_summary["old_e2e_vs_new_coll"]["rmse"],
             "partial": False}
    (DATA / f"k11e_quick_{algo}_baseline.json").write_text(json.dumps(quick, indent=2) + "\n")
    print("ANALYZED", algo, "steps", n_policy, "same_rate", quick["same_expert_min_rate"], "mean_reg", quick["same_expert_mean_regret_ms"], "top4", quick["top4_share"], "dual_mae", quick["dual_latency_old_e2e_vs_new_coll_mae_ms"])


def agg_rows(rows, key_fn=None):
    return None


def training_windows(algo):
    p = TRAIN_HIST[algo]
    if not p.exists(): return {}
    rows = []
    with open(p) as f:
        for ln in f:
            if not ln.strip(): continue
            try: rows.append(json.loads(ln))
            except Exception: pass
    rows.sort(key=lambda r: int(r["episode"]))
    windows = {"1-500": (1, 500), "1501-2000": (1501, 2000), "3501-4000": (3501, 4000), "4501-5000": (4501, 5000)}
    out = {"algorithm": algo, "history_path": str(p), "n_episodes": len(rows), "windows": {}}
    for label, (a, b) in windows.items():
        sub = [r for r in rows if a <= int(r["episode"]) <= b]
        if not sub: continue
        eps = [float(r.get("epsilon")) for r in sub if r.get("epsilon") is not None]
        er = [float(r.get("exploration_rate")) for r in sub if r.get("exploration_rate") is not None]
        experts = {e: 0 for e in EXPERT_ORDER}
        node_counts = np.zeros(10, float)
        for r in sub:
            for e, v in (r.get("expert_selection_counts") or r.get("expert_selection") or {}).items():
                if e in experts: experts[e] += int(v)
            ms = r.get("model_selection") or []
            if len(ms) == 10: node_counts += np.asarray(ms, float)
        tot = node_counts.sum() or 1.0; pnode = node_counts / tot
        nz = pnode[pnode > 0]; Hs = float(-np.sum(nz * np.log(nz))) if len(nz) else 0.0
        sp = np.sort(pnode)[::-1]
        fmean = [float(r["feasible_mean"]) for r in sub if r.get("feasible_mean") is not None]
        regs = [float(r["latency_regret_mean"]) for r in sub if r.get("latency_regret_mean") is not None]
        succ = [bool(r["success"]) for r in sub]; rew = [float(r["actual_episode_reward"]) for r in sub]
        out["windows"][label] = {
            "n_episodes": len(sub), "epsilon": {"mean": float(np.mean(eps)) if eps else None, "min": float(np.min(eps)) if eps else None, "max": float(np.max(eps)) if eps else None},
            "exploration_rate": {"mean": float(np.mean(er)) if er else None, "min": float(np.min(er)) if er else None, "max": float(np.max(er)) if er else None},
            "expert_selection_shares": {e: experts[e] / (sum(experts.values()) or 1) for e in EXPERT_ORDER},
            "node_selection_shares": {f"G{i+1}": float(pnode[i]) for i in range(10)},
            "top1_node_share": float(sp[0]), "top4_node_share": float(sp[:4].sum()),
            "empirical_H_norm": float(Hs / math.log(10.0)), "N_effective": float(math.exp(Hs)), "HHI": float(np.sum(pnode ** 2)),
            "mean_feasible_nodes": float(np.mean(fmean)) if fmean else None,
            "min_feasible_nodes": float(np.min([float(r.get("feasible_min")) for r in sub if r.get("feasible_min") is not None])) if any(r.get("feasible_min") is not None for r in sub) else None,
            "mean_latency_regret_ms": float(np.mean(regs)) if regs else None,
            "sr": float(np.mean(succ)) if succ else None, "avg_reward": float(np.mean(rew)) if rew else None}
    # TD3 special: all-nodes-feasible episodes (feasible_mean == 10) in last500
    if algo == "td3":
        sub = [r for r in rows if 4501 <= int(r["episode"]) <= 5000]
        allfeas = [r for r in sub if r.get("feasible_mean") is not None and float(r["feasible_mean"]) >= 9.9999]
        node_counts = np.zeros(10, float); eps_vals = []
        for r in allfeas:
            ms = r.get("model_selection") or []
            if len(ms) == 10: node_counts += np.asarray(ms, float)
            if r.get("epsilon") is not None: eps_vals.append(float(r["epsilon"]))
        tot = node_counts.sum() or 1.0; shares = node_counts / tot
        eps_mean = float(np.mean(eps_vals)) if eps_vals else None
        out["td3_last500_all_nodes_feasible_check"] = {
            "episodes_with_feasible_mean_10": len(allfeas), "episodes_last500": len(sub),
            "mean_epsilon": eps_mean, "epsilon_over_10": (eps_mean / 10.0 if eps_mean is not None else None),
            "node_selection_shares": {f"G{i+1}": float(shares[i]) for i in range(10)},
            "low_frequency_nodes_G4_G5_G9_G10_shares": {f"G{i}": float(shares[i-1]) for i in [4, 5, 9, 10]},
            "note": "feasible_mean==10 implies every decision step in the episode had all 10 feasible nodes; log does not store per-action random-exploration flag, so shares are statistical evidence only, not per-action causal proof"}
    return out


def main():
    algo = sys.argv[1]
    analyze(algo)


if __name__ == "__main__":
    main()
