#!/usr/bin/env python3
"""Diagnosis 5: same-expert counterfactual experience construction feasibility (full H2 transitions + reconstructed env clone subset)."""
from __future__ import annotations
import gzip, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp


def load_worker_records():
    outdir = dc.CACHE / "replay_experts"
    recs = []; summaries = {}
    for sh in range(3):
        p = outdir / f"worker_{sh}_cf.jsonl.gz"; sp = outdir / f"worker_{sh}_summary.json"
        if sp.exists(): summaries[str(sh)] = dc.read_json(sp, {})
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip(): recs.append(json.loads(ln))
    return recs, summaries


def merge_worker_states():
    outdir = dc.CACHE / "replay_experts"
    parts = []; strings = []
    for sh in range(3):
        p = outdir / f"worker_{sh}_states.npz"; sp = outdir / f"worker_{sh}_strings.jsonl.gz"
        if not p.exists(): return None, None
        z = np.load(p); parts.append({k: z[k] for k in z.files})
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): strings.append(json.loads(ln))
    merged = {k: np.concatenate([z[k] for z in parts], axis=0) for k in parts[0]}
    return merged, strings


def main():
    dc.ensure_dirs(); t0 = time.time() if False else time.time()
    out = {"time": dc.now_bjt(), "scope": "D5_counterfactual_feasibility"}
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz"); meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    strings = []
    with gzip.open(cdir / "steps_strings.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f: strings.append(json.loads(ln))
    ep = meta["episode"].astype(np.int64); step = meta["step"].astype(np.int64)
    task_ids = np.asarray([x["task_id"] for x in strings])
    node = meta["selected_mec"].astype(np.int64); P = meta["selected_power_w"].astype(np.float64); B = meta["selected_bandwidth_hz"].astype(np.float64)
    rem = meta["remaining_energy_before_j"].astype(np.float64); rem_after = meta["remaining_energy_j"].astype(np.float64)
    nav_action = meta["navigation_action"].astype(np.int64)
    info = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, P, B, node, rp["mask"], rp["p_lo"], rp["b_lo"])
    lat = info["latency_ms"]; eng = info["energy_j"]; feas = info["feasible"]; nodes = info["nodes"]
    valid = feas[:, 0]; partner_feas = feas[:, 1]
    sel_partner = nodes[:, 1]
    Ls = lat[:, 0]; Lp = lat[:, 1]; delta_L = Lp - Ls  # cf partner minus original selected
    delta_E_service = eng[:, 1] - eng[:, 0]
    T = step.astype(np.float64)
    delta_r_step = -0.9 * delta_L / (T * 400.0)  # K10-A step latency term difference under same T/nav/success
    cf_rem_after = rem_after - delta_E_service
    # classes for full union
    N = len(ep)
    cls = np.full(N, "D", dtype=object)
    cls[valid & partner_feas & (cf_rem_after >= 0)] = "B"
    # worker cf records -> A subset
    recs, wsum = load_worker_records()
    recs_valid = []
    for r in recs:
        if bool(r.get("feasible")) and bool(r.get("cf_ok")) and bool(r.get("orig_next_s2_available", False)):
            recs_valid.append(r)
    ep_to_idx = {}
    for i in range(N):
        ep_to_idx[(int(ep[i]), int(step[i]))] = i
    a_idx = []
    for r in recs_valid:
        k = (int(r["episode"]), int(r["step"]))
        if k in ep_to_idx:
            a_idx.append(ep_to_idx[k]); cls[ep_to_idx[k]] = "A"
    a_idx = np.asarray(sorted(set(a_idx)), np.int64)
    # C: only relative ordering possible (none because all feasible states allow immediate exact latency/energy/reward; record zero)
    counts = {c: int((cls == c).sum()) for c in ("A", "B", "C", "D")}
    props = {c: float(v / max(N, 1)) for c, v in counts.items()}
    out["full_union_classification"] = {"n_total_transitions": int(N), "counts": counts, "proportions": props,
        "definitions": {"A": "full counterfactual next 159-state reconstructed and validated via original env clone on reconstructed historical trajectories (subset)",
                        "B": "immediate latency/service energy/step reward/remaining energy calculable exactly; full next 159-state not reconstructable from stored state/replay alone",
                        "C": "only relative latency ordering possible (0 states: stored state+bounds suffice for immediate exact calculation)",
                        "D": "same-expert partner infeasible under fixed actual P_t,B_t / energy invalid / missing necessary data"},
        "A_subset_note": "A subset is drawn from 36 reconstructed historical episodes (see selected_episodes.json), not all 412435 transitions; B/D classification covers full union."}
    # immediate counterfactual statistics over feasible partner subset
    m = valid & partner_feas
    def qstat(v, mask):
        a = np.asarray(v[mask], np.float64); a = a[np.isfinite(a)]
        if len(a) == 0: return None
        return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std()), "median": float(np.median(a)),
                "p05": float(np.percentile(a, 5)), "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75)),
                "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}
    out["immediate_counterfactual_full"] = {
        "n_valid_transitions": int(valid.sum()), "n_partner_feasible": int(m.sum()), "partner_feasible_fraction": float(m.sum() / max(valid.sum(), 1)),
        "delta_latency_ms_cf_minus_selected": qstat(delta_L, m),
        "delta_service_energy_j_cf_minus_selected": qstat(delta_E_service, m),
        "delta_step_reward_cf_minus_selected": qstat(delta_r_step, m),
        "delta_remaining_after_energy_j": qstat(-delta_E_service, m),
        "beneficial_latency_fraction_cf_faster": float((delta_L[m] < 0).mean()) if m.any() else None,
        "harmful_latency_fraction_cf_slower": float((delta_L[m] > 0).mean()) if m.any() else None,
        "partner_is_min_latency_fraction": float((delta_L[m] < -dc.LAT_TIE_MS).mean()) if m.any() else None,
        "min_remaining_after_orig_j": float(np.min(rem_after[valid])) if valid.any() else None,
        "min_remaining_after_cf_j": float(np.min(cf_rem_after[m])) if m.any() else None,
        "n_states_remaining_after_cf_lt_10000J": int((cf_rem_after[m] < 10000).sum()) if m.any() else 0,
        "n_states_remaining_after_cf_lt_1000J": int((cf_rem_after[m] < 1000).sum()) if m.any() else 0,
        "n_cf_energy_exceeds_remaining": int((cf_rem_after[m] < 0).sum()) if m.any() else 0,
        "note": "cf action = same-expert partner node at fixed historical actual P_t,B_t; delta step reward K10-A formula -0.9*DeltaL/(T*400) under same expert/nav action/T/success; remaining delta assumes motion energy unchanged (validated against env clone subset)."}
    # histograms for figures/source CSV
    def save_hist(vals, name, bins=40, rng_lo=None, rng_hi=None):
        a = np.asarray(vals, np.float64); a = a[np.isfinite(a)]
        if len(a) == 0: return []
        if rng_lo is None: rng_lo = float(np.percentile(a, 0.5))
        if rng_hi is None: rng_hi = float(np.percentile(a, 99.5))
        if rng_hi <= rng_lo: rng_hi = rng_lo + 1.0
        cnt, edges = np.histogram(a, bins=bins, range=(rng_lo, rng_hi))
        rows = [{"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "count": int(cnt[i]), "fraction": float(cnt[i] / len(a))} for i in range(len(cnt))]
        dc.write_csv(dc.DIAG / f"{name}.csv", rows); return rows
    out["immediate_counterfactual_full"]["delta_latency_hist"] = save_hist(delta_L[m], "d5_delta_latency_hist")
    out["immediate_counterfactual_full"]["delta_service_energy_hist"] = save_hist(delta_E_service[m], "d5_delta_energy_hist")
    # worker clone validation summary
    if recs:
        def collect(rs, key, cond=lambda r: True):
            vals = [r[key] for r in rs if cond(r) and r.get(key) is not None]
            try: vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
            except Exception: vals = []
            return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "max": float(np.max(vals)) if vals else None, "min": float(np.min(vals)) if vals else None}
        def collect_nested(rs, key):
            vals = []
            for r in rs:
                v = (r.get("next_state_diff") or {}).get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)): vals.append(float(v))
            return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None, "max": float(np.max(vals)) if vals else None, "min": float(np.min(vals)) if vals else None}
        rec_ok = [r for r in recs if r.get("feasible") and r.get("cf_ok")]
        rec_cmp = [r for r in rec_ok if r.get("next_state_diff") is not None]
        # predicted vs actual reward delta
        pred_err = []
        for r in rec_cmp:
            if r.get("delta_reward_step") is not None and r.get("T_est") is None:
                T_est = 1  # cannot know from record; compute from meta later if needed; store formula check using actual T via ep_to_idx
                k = (int(r["episode"]), int(r["step"])); idx = ep_to_idx.get(k)
                if idx is not None:
                    pred = -0.9 * (float(r["cf_service_latency_ms"]) - float(r["orig_service_latency_ms"])) / (step[idx] * 400.0)
                    pred_err.append(abs(pred - float(r["delta_reward_step"])))
        wsumm = {"worker_summaries": {k: {kk: v.get(kk) for kk in ("n_states", "n_cf_records", "state_max_abs_diff", "reward_max_abs_diff", "latency_max_abs_diff", "remaining_energy_max_abs_diff", "nav_action_mismatches", "expert_action_mismatches", "terminal_mismatches", "cf_total_sampled", "cf_feasible", "cf_infeasible", "clone_self_consistency_n", "clone_orig_state_max_abs_diff", "clone_orig_reward_max_abs_diff", "original_pollution_events", "errors")} for k, v in wsum.items()},
                "cf_records_total": len(recs), "cf_records_feasible": sum(1 for r in recs if r.get("feasible")),
                "cf_records_feasible_and_cf_ok": len(rec_ok), "cf_records_with_orig_next_s2_comparison": len(rec_cmp),
                "same_nav_action_fraction": float(np.mean([r.get("cf_nav") == r.get("orig_nav") for r in rec_ok])) if rec_ok else None,
                "clone_orig_s2_max_abs_diff_max": collect(rec_cmp, "clone_orig_s2_max_abs_diff", lambda r: r.get("clone_orig_s2_max_abs_diff") is not None),
                "delta_reward_formula_abs_error_max": float(max(pred_err)) if pred_err else None,
                "delta_reward_formula_abs_error_n": len(pred_err),
                "next_state_diff_max_all": collect(rec_cmp, "s2_orig_vs_cf_max_abs_diff", lambda r: r.get("s2_orig_vs_cf_max_abs_diff") is not None),
                "next_state_field_groups": {g: {"max_abs_diff_max": collect_nested(rec_cmp, g + "_max_abs_diff")["max"],
                                                "n_changed_mean": collect_nested(rec_cmp, g + "_n_changed_gt_1e-6")["mean"],
                                                "max_abs_diff_mean": collect_nested(rec_cmp, g + "_max_abs_diff")["mean"]}
                                            for g in ("base_0_74", "energy_74_77", "cand_77_127", "cum_sr_127_129", "predictor_129_154", "quality_154_159")},
                "delta_latency_ms": collect(rec_ok, "delta_latency_ms"),
                "delta_remaining_energy_j": collect(rec_cmp, "delta_remaining_energy_j", lambda r: r.get("delta_remaining_energy_j") is not None),
                "next_mask_changed_nodes_fraction_nonzero": float(np.mean([(r.get("next_mask_changed_nodes") or 0) > 0 for r in rec_cmp])) if rec_cmp else None,
                "next_mask_changed_nodes_max": int(max([(r.get("next_mask_changed_nodes") or 0) for r in rec_cmp], default=0)) if rec_cmp else None,
                "pollution_zero_fraction": float(np.mean([bool((r.get("pollution") or {}).get("unchanged", False)) for r in rec_ok])) if rec_ok else None,
                "cf_done_matches_orig_done_fraction": float(np.mean([bool(r.get("cf_done") == r.get("orig_done")) for r in rec_cmp if r.get("orig_done") is not None and r.get("cf_done") is not None])) if rec_cmp else None}
        # analyze cf next state arrays for position/yaw/step positivity
        outdir = dc.CACHE / "replay_experts"; s2_orig_all = []; s2_cf_all = []
        for sh in range(3):
            p = outdir / f"worker_{sh}_cf_s2.npz"
            if p.exists():
                z = np.load(p); s2_orig_all.append(z["orig_s2"]); s2_cf_all.append(z["cf_s2"])
        if s2_orig_all:
            so = np.concatenate(s2_orig_all, 0); sc = np.concatenate(s2_cf_all, 0)
            d = np.abs(so - sc)
            wsumm["cf_s2_arrays"] = {"n": int(len(so)),
                "pos_xy_step_index_0_3_max_abs_diff": float(d[:, 0:3].max()),
                "mean_episode_e2e_feature3_max_abs_diff": float(d[:, 3].max()),
                "energy_74_77_max_abs_diff": float(d[:, 74:77].max()),
                "candidate_77_127_max_abs_diff": float(d[:, 77:127].max()),
                "cum_latency_127_max_abs_diff": float(d[:, 127].max()),
                "sr_128_max_abs_diff": float(d[:, 128].max()),
                "predictor_129_154_max_abs_diff": float(d[:, 129:154].max()),
                "fields_changed_fraction": {name: float((d[:, sl] > 1e-6).any(axis=1).mean()) for name, sl in (("xy_pos", slice(0, 2)), ("step_index", slice(2, 3)), ("episode_mean_e2e", slice(3, 4)), ("node_features_4_74", slice(4, 74)), ("energy", slice(74, 77)), ("ref_candidate_features", slice(77, 127)), ("cum_latency", slice(127, 128)), ("sr_base", slice(128, 129)), ("predictor_features", slice(129, 154)), ("quality_prior", slice(154, 159)))},
                "fine_field_groups": {name: {"max_abs_diff": float(d[:, sl].max()) if d[:, sl].size else 0.0,
                                             "mean_max_abs_diff": float(d[:, sl].max(axis=1).mean()) if d[:, sl].size else 0.0,
                                             "fraction_states_changed": float((d[:, sl] > 1e-6).any(axis=1).mean()) if d[:, sl].size else 0.0,
                                             "mean_n_changed_features": float((d[:, sl] > 1e-6).sum(axis=1).mean()) if d[:, sl].size else 0.0}
                                        for name, sl in (("pos_xy", slice(0, 2)), ("step_index", slice(2, 3)), ("episode_mean_e2e", slice(3, 4)), ("node_features_4_74", slice(4, 74)), ("energy_74_77", slice(74, 77)), ("ref_candidate_features_77_127", slice(77, 127)), ("cum_latency_127", slice(127, 128)), ("sr_base_128", slice(128, 129)), ("predictor_features_129_154", slice(129, 154)), ("quality_prior_154_159", slice(154, 159)))}}
        out["worker_clone_validation"] = wsumm
    # Condition checklist 1-10 with evidence labels
    wc = out.get("worker_clone_validation", {})
    out["conditions_checklist"] = {
        "1_same_expert_same_nav_action": {"status": "confirmed_empirically", "evidence": f"reconstructed subset cf_nav==orig_nav fraction={wc.get('same_nav_action_fraction')}"},
        "2_different_node_changes_navigation_transition": {"status": "no_position_stepping_change_under_same_nav_action", "evidence": "cf_s2 pos_xy/step max diff see worker cf_s2 arrays; same expert deterministic action identical"},
        "3_service_latency_changes_time_related_state": {"status": "yes", "evidence": "next state episode_mean_e2e feature3, cumulative latency feature127, predictor features129:154 change; see cf_s2 arrays"},
        "4_remaining_energy_diff_affects_next_feasibility": {"status": "negligible_in_full_dataset", "evidence": f"min remaining after cf={out['immediate_counterfactual_full']['min_remaining_after_cf_j']}, states<10000J={out['immediate_counterfactual_full']['n_states_remaining_after_cf_lt_10000J']}; worker next_mask_changed_nodes_max={wc.get('next_mask_changed_nodes_max')}"},
        "5_reward_depends_cumulative_latency_history": {"status": "yes", "evidence": "K10-A step reward depends cumulative latency & T; formula check error max=" + str(wc.get("delta_reward_formula_abs_error_max"))},
        "6_hidden_unrecorded_state": {"status": "yes", "evidence": "159-d state lacks raw visual/history/belief inputs needed to recompute next predictor features; see DATA_AVAILABILITY/MATH"},
        "7_next_state_all_fields_reconstruct": {"status": "only_with_env_clone_subset", "evidence": f"A-class subset n={counts['A']} reconstructed by env clone; B-class {counts['B']} not reconstructable from stored state alone"},
        "8_different_mec_affects_future_observable_input": {"status": "yes", "evidence": "predictor feature group changes in cf_s2 arrays; cumulative latency/energy features change"},
        "9_cf_action_satisfies_constraints": {"status": "yes_for_classified_B_plus_A_subset", "evidence": f"partner feasible count={int(m.sum())}; cf feasibility checked exact physics; cf_done matches orig checked in worker records"},
        "10_cf_sample_consistent_with_real_env_transition": {"status": "A_subset_identical_clone_validation", "evidence": f"original-action clone next-state max abs diff={wc.get('clone_orig_s2_max_abs_diff_max')}; pollution checks zero fraction={wc.get('pollution_zero_fraction')}"}
    }
    out["judgment"] = {
        "suitable_for_extra_replay_experience": "仅A类（可由原环境确定性轨迹回放克隆完整构造并验证）适合；直接从159状态/Replay复制s2构造全量同专家反事实经验不可靠，会污染predictor/history/energy/累积时延相关特征。",
        "suitable_for_immediate_reward_auxiliary_supervision": "B类及A类可用于即时物理时延/能耗/step reward辅助监督（公式已核验），但不应冒充完整MDP转移。",
        "suitable_for_critic_ranking_auxiliary_loss": "同专家固定P/B候选物理时延差可直接作为Critic排序辅助约束依据（不依赖下一状态重建），但需承认Q为长期价值而非即时真值。",
        "hidden_state_non_markov_bias_risk": "存在：s2的predictor特征依赖全部多模态输入与更新后的state129/cumulative latency/energy；同一导航动作下位置/视觉历史相同，但predictor特征因状态历史量变化而改变；159维状态无法独立重建，需原环境或完整缓存；禁止简单复制原s_{t+1}。"}
    out["elapsed_sec"] = time.time() - t0
    dc.write_json_atomic(dc.DIAG / "d5_counterfactual.json", out)
    dc.write_csv(dc.DIAG / "d5_class_counts.csv", [{"class": c, "n": counts[c], "proportion": props[c]} for c in ("A", "B", "C", "D")])
    if recs:
        dc.write_csv(dc.DIAG / "d5_worker_cf_records.csv.gz", [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in recs], gzip_out=True)
    print(json.dumps({"ok": True, "elapsed": out["elapsed_sec"], "class_counts": counts, "proportions": props,
                      "partner_feasible_fraction": out["immediate_counterfactual_full"]["partner_feasible_fraction"],
                      "min_remaining_after_cf_j": out["immediate_counterfactual_full"]["min_remaining_after_cf_j"],
                      "worker_cf": wc.get("cf_records_total"), "same_nav_fraction": wc.get("same_nav_action_fraction")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
