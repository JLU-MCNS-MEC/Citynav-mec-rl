#!/usr/bin/env python3
"""Analyze reconstructed historical states + five frozen expert true actions (Diagnosis 4)."""
from __future__ import annotations
import gzip, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp

EXPERT_NAMES = dc.CONFIG["common"]["expert_order"]
NAV_NAMES = {0: "STOP", 1: "Forward", 2: "Turn Left", 3: "Turn Right"}


def main():
    dc.ensure_dirs(); t0 = time.time(); out = {"time": dc.now_bjt(), "scope": "D4_cross_expert_action_equivalence"}
    outdir = dc.CACHE / "replay_experts"
    parts = []; strings = []; wsums = {}
    for sh in range(3):
        sp = outdir / f"worker_{sh}_summary.json"; npz = outdir / f"worker_{sh}_states.npz"; strp = outdir / f"worker_{sh}_strings.jsonl.gz"
        if not (sp.exists() and npz.exists() and strp.exists()): raise SystemExit(f"worker {sh} incomplete")
        wsums[str(sh)] = dc.read_json(sp, {}); z = np.load(npz); parts.append({k: z[k] for k in z.files})
        with gzip.open(strp, "rt", encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): strings.append(json.loads(ln))
    M = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    bad_eps = set()
    for sh, s in wsums.items():
        for ep, rec in (s.get("episodes") or {}).items():
            if rec.get("nav_mismatch", 0) or rec.get("expert_mismatch", 0) or rec.get("reward_max_abs_diff", 0) > 1e-6 or rec.get("latency_max_abs_diff", 0) > dc.TOL_MS or rec.get("remaining_energy_max_abs_diff", 0) > 1e-3:
                bad_eps.add(int(ep))
    if bad_eps:
        keep = np.asarray([int(e) not in bad_eps for e in M["episode"]], bool)
        M = {k: v[keep] for k, v in M.items()}; strings = [x for i, x in enumerate(strings) if keep[i]]
    # valid episodes and consistency summary
    episodes_all = sorted(set(int(x) for x in M["episode"]))
    hist = {int(r["episode"]): r for r in dc.load_history("h2")}
    N = len(M["episode"]); print("states", N, "episodes", len(episodes_all), "excluded_bad_eps", sorted(bad_eps), flush=True)
    task_ids = np.asarray([x["task_id"] for x in strings]); maps = np.asarray([x["map"] for x in strings]); sel_exp = np.asarray([x["selected_expert"] for x in strings])
    ep = M["episode"].astype(np.int64); step = M["step"].astype(np.int64)
    states = M["states"].astype(np.float32); mask = M["masks"]; p_lo = M["p_lo"]; b_lo = M["b_lo"]; rem = M["remaining"].astype(np.float64)
    m_sel = M["selected_mec"].astype(np.int64); P = M["selected_P"].astype(np.float64); B = M["selected_B"].astype(np.float64)
    nav = M["nav_action"].astype(np.int64); xacts = M["expert_actions"].astype(np.int64)
    # verify expert action of selected expert equals historical nav
    sel_exp_idx = np.asarray([dp.MODEL_INDEX[str(e)] for e in sel_exp])
    nav_match = xacts[np.arange(N), sel_exp_idx] == nav
    # all-node metrics at fixed actual P,B
    dists = np.stack([states[:, 4 + 7 * i + 2].astype(np.float64) * 500.0 for i in range(10)], axis=1)
    N10 = N * 10
    met = dp.vec_metrics(dists.reshape(-1), np.tile(dp.MODEL_IDX_PER_NODE, N), np.repeat(P, 10), np.repeat(B, 10))
    lat = met["service_latency_ms"].reshape(N, 10); eng = met["total_service_energy_j"].reshape(N, 10)
    cov = dists <= dp._COV
    feas_pred = cov & (lat <= dp._DMAX + 1e-7) & (eng <= rem[:, None] + 1e-7)
    in_bounds = (mask > 0.5) & (P[:, None] >= p_lo.astype(np.float64) - 2e-5) & (B[:, None] >= b_lo.astype(np.float64) - 2.0)
    feas = in_bounds & feas_pred
    node_expert = dp.MODEL_IDX_PER_NODE[None, :]  # 1,10
    L_sel = lat[np.arange(N), m_sel]; sel_feas = feas[np.arange(N), m_sel]
    # same-expert candidate set (expert of historical selected node)
    same_exp_feas = feas & (node_expert == sel_exp_idx[:, None])
    min_exp = np.where(same_exp_feas, lat, np.inf).min(axis=1)
    regret_exp = L_sel - min_exp; n_exp = same_exp_feas.sum(axis=1)
    # same navigation-action candidate set: experts whose action equals selected expert action
    exp_act_selected = xacts[np.arange(N), sel_exp_idx]
    action_same = xacts == exp_act_selected[:, None]  # N,5
    node_same_action = action_same[:, dp.MODEL_IDX_PER_NODE]  # N,10
    same_act_feas = feas & node_same_action
    min_act = np.where(same_act_feas, lat, np.inf).min(axis=1)
    regret_act = L_sel - min_act; n_act = same_act_feas.sum(axis=1)
    # cross expert action agreement matrix
    agree_mat = np.zeros((5, 5), np.float64)
    for i in range(5):
        for j in range(5):
            agree_mat[i, j] = float(np.mean(xacts[:, i] == xacts[:, j]))
    n_distinct = np.asarray([len(set(row.tolist())) for row in xacts])
    same_all5 = np.all(xacts == xacts[:, :1], axis=1)
    any_pair_agree = np.asarray([len(set(row.tolist())) < 5 for row in xacts])
    n_alt_experts_same_action = action_same.sum(axis=1)  # includes selected expert (>=1)
    # progress bins
    ep_len = {int(e): int(step[ep == e].max()) for e in np.unique(ep)}
    progress = np.asarray([step[i] / max(ep_len[int(ep[i])], 1) for i in range(N)])
    prog_bins = np.digitize(progress, [0.25, 0.5, 0.75]); prog_labels = ["0-25%", "25-50%", "50-75%", "75-100%"]
    ep_success = np.asarray([bool(hist[int(e)]["success"]) for e in ep], bool)
    # aggregate helper
    def stats(v):
        a = np.asarray(v, np.float64); a = a[np.isfinite(a)]
        if len(a) == 0: return {"n": 0}
        return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std()), "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
                "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    # compare reconstruction against diag1 A cache for same states (validation)
    z12 = np.load(dc.CACHE / "diag12_h2_A.npz"); cdir = dc.CACHE / "h2_full"; cm = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    cep = cm["episode"].astype(int); cst = cm["step"].astype(int)
    # map (ep,step)->index via sorted keys (build dict limited to these states)
    epmap = {}
    for i in range(len(cep)): epmap[(int(cep[i]), int(cst[i]))] = i
    idx12 = np.asarray([epmap.get((int(ep[i]), int(step[i])), -1) for i in range(N)], np.int64)
    okmap = idx12 >= 0
    diff_reg_exp = float(np.nanmax(np.abs(regret_exp[okmap] - z12["regret_ms"][idx12[okmap]].astype(np.float64)))) if okmap.any() else None
    # stats
    metrics = {
        "n_states": int(N), "n_episodes": len(episodes_all), "selected_expert_action_matches_historical_nav_fraction": float(nav_match.mean()),
        "reconstruction_consistency": {str(sh): {k: wsums[sh].get(k) for k in ("state_max_abs_diff", "reward_max_abs_diff", "latency_max_abs_diff", "remaining_energy_max_abs_diff",
                                                                              "nav_action_mismatches", "expert_action_mismatches", "terminal_mismatches", "original_pollution_events")} for sh in wsums},
        "reconstruction_vs_diag1_regret_exp_max_abs_diff_ms": diff_reg_exp,
        "expert_action_agreement_matrix": {"experts": EXPERT_NAMES, "matrix": agree_mat.tolist()},
        "all_five_experts_same_action_fraction": float(same_all5.mean()), "at_least_two_experts_agree_fraction": float(any_pair_agree.mean()),
        "distinct_action_count_distribution": {str(k): float((n_distinct == k).mean()) for k in range(1, 6)},
        "n_experts_matching_selected_action_distribution": {str(k): float((n_alt_experts_same_action == k).mean()) for k in range(1, 6)},
        "same_expert_regret_ms": stats(regret_exp), "same_action_regret_ms": stats(regret_act),
        "same_action_vs_same_expert_candidate_set": {
            "additional_optimization_headroom_ms": float(np.mean(regret_act - regret_exp)),
            "median_additional_headroom_ms": float(np.median(regret_act - regret_exp)),
            "fraction_states_same_action_min_strictly_lower_than_same_expert_min": float(np.mean(min_act < min_exp - dc.LAT_TIE_MS)),
            "fraction_states_same_action_candidate_set_larger": float(np.mean(n_act > n_exp)),
            "fraction_states_same_action_regret_strictly_higher": float(np.mean(regret_act > regret_exp + dc.LAT_TIE_MS)),
            "mean_n_exp": float(n_exp.mean()), "mean_n_act": float(n_act.mean()), "max_n_act": int(n_act.max()),
            "note": "同动作候选集是同专家候选集的超集（因同专家两者导航动作本就相同）；两者regret以各自候选集最小值为参考，因此regret_action >= regret_expert恒成立，差值即更大候选集带来的额外优化空间，而非策略变差。"},
        "by_nav_action": {}, "by_progress_bin": {}, "by_map": {}, "by_expert_selected": {},
        "nav_action_mapping": {str(k): v for k, v in NAV_NAMES.items()},
        "same_expert_hit_fraction": float(np.mean(regret_exp <= dc.LAT_TIE_MS)), "same_action_hit_fraction": float(np.mean(regret_act <= dc.LAT_TIE_MS)),
        "by_success": {"success": stats(regret_act[ep_success]), "failure": stats(regret_act[~ep_success])},
    }
    for a in range(4):
        sel = nav == a
        metrics["by_nav_action"][NAV_NAMES[a]] = {"n_states": int(sel.sum()), "fraction": float(sel.mean()),
            "same_regret_ms": stats(regret_act[sel]), "same_expert_regret_ms": stats(regret_exp[sel]),
            "same_action_hit_fraction": float(np.mean(regret_act[sel] <= dc.LAT_TIE_MS)) if sel.any() else None}
    for b, lab in enumerate(prog_labels):
        sel = prog_bins == b
        metrics["by_progress_bin"][lab] = {"n_states": int(sel.sum()), "same_regret_ms": stats(regret_act[sel]), "same_expert_regret_ms": stats(regret_exp[sel])}
    for mp in sorted(set(maps.tolist())):
        sel = maps == mp
        metrics["by_map"][mp] = {"n_states": int(sel.sum()), "same_regret_ms": stats(regret_act[sel])}
    for e in EXPERT_NAMES:
        sel = sel_exp == e
        metrics["by_expert_selected"][e] = {"n_states": int(sel.sum()), "same_regret_ms": stats(regret_act[sel])}
    # task-level offline same-action replacement on reconstructed episodes
    per_ep = []
    for e in episodes_all:
        ix = np.flatnonzero(ep == e); hr = hist[int(e)]; T = len(ix)
        L_act = float(np.sum(L_sel[ix])); L_new_act = float(np.sum(np.minimum(L_sel[ix], min_act[ix]))); L_new_exp = float(np.sum(np.minimum(L_sel[ix], min_exp[ix])))
        # min_act includes selected; min_exp includes selected; replacement uses min over candidate set at fixed actual P/B per step
        S = 1.0 if bool(hr.get("success")) else 0.0
        R_act = float(hr.get("actual_episode_reward", hr.get("episode_reward", 0.0)))
        def rnew(D):
            return (0.1 * S + 0.9 * (1.0 - (D / T) / 400.0)) if T > 0 else 0.0
        per_ep.append({"episode": int(e), "task_id": str(hr.get("task_id")), "map": str(hr.get("map")), "T": T, "success": bool(hr.get("success")),
                       "L_act_ms": L_act / T, "L_alt_same_action_ms": L_new_act / T, "L_alt_same_expert_ms": L_new_exp / T,
                       "delta_L_same_action_ms": (L_act - L_new_act) / T, "delta_L_same_expert_ms": (L_act - L_new_exp) / T,
                       "R_act": R_act, "R_alt_same_action": rnew(L_new_act), "R_alt_same_expert": rnew(L_new_exp),
                       "step_hit_same_action": float(np.mean(regret_act[ix] <= dc.LAT_TIE_MS))})
    succ = [x for x in per_ep if x["success"]]; sr = len(succ) / len(per_ep)
    def meanf(lst, key): return float(np.mean([x[key] for x in lst])) if lst else None
    off = {"n_episodes_reconstructed": len(per_ep), "n_success_reconstructed": len(succ), "sr_pct": sr * 100.0,
           "actual_success_task_mean_latency_ms": meanf(succ, "L_act_ms"), "offline_same_action_ref_success_latency_ms": meanf(succ, "L_alt_same_action_ms"),
           "offline_same_expert_ref_success_latency_ms": meanf(succ, "L_alt_same_expert_ms"),
           "potential_latency_reduction_same_action_ms": (meanf(succ, "L_act_ms") - meanf(succ, "L_alt_same_action_ms")) if succ else None,
           "potential_latency_reduction_same_expert_ms": (meanf(succ, "L_act_ms") - meanf(succ, "L_alt_same_expert_ms")) if succ else None,
           "actual_avg_reward": meanf(per_ep, "R_act"), "offline_ref_avg_reward_same_action": meanf(per_ep, "R_alt_same_action"),
           "offline_ref_avg_reward_same_expert": meanf(per_ep, "R_alt_same_expert"),
           "delta_avg_reward_same_action": meanf(per_ep, "R_alt_same_action") - meanf(per_ep, "R_act"),
           "delta_avg_reward_same_expert": meanf(per_ep, "R_alt_same_expert") - meanf(per_ep, "R_act"),
           "actual_sle_train": None, "offline_sle_same_action": None, "offline_sle_same_expert": None,
           "note": "Offline counterfactual reference on stratified reconstructed historical episodes (not full training distribution); fixed historical P/B; same nav action/success/T; not closed-loop gain."}
    if succ:
        La = meanf(succ, "L_act_ms"); Ls = meanf(succ, "L_alt_same_action_ms"); Le = meanf(succ, "L_alt_same_expert_ms")
        off["actual_sle_train"] = sr * (1 - 0.9 * La / 400.0); off["offline_sle_same_action"] = sr * (1 - 0.9 * Ls / 400.0); off["offline_sle_same_expert"] = sr * (1 - 0.9 * Le / 400.0)
        off["delta_sle_same_action"] = off["offline_sle_same_action"] - off["actual_sle_train"]; off["delta_sle_same_expert"] = off["offline_sle_same_expert"] - off["actual_sle_train"]
    dc.write_csv(dc.DIAG / "d4_same_action_per_episode.csv", per_ep)
    metrics["offline_counterfactual_same_action_on_reconstructed_episodes"] = off
    metrics["caveat_online_implementation"] = "五种专家真实动作需要完整多模态感知并经对应专家前向推理后才获得；事后用其构造相同导航动作候选集只能作离线诊断，在线关联决策时不可直接使用，否则导致Oracle信息泄漏。基于已有预测器的在线实现需用预测器输出而非真实专家动作（本诊断未将预测器结果当作真实动作）。"
    out["D4"] = metrics
    out["selected_episodes"] = dc.read_json(dc.CACHE / "selected_episodes.json", {})
    out["worker_summaries"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("episodes", "files")} for k, v in wsums.items()}
    out["elapsed_sec"] = time.time() - t0
    dc.write_json_atomic(dc.DIAG / "d4_cross_expert_actions.json", out)
    # save merged server cache manifest (not commit large arrays)
    merged_path = outdir / "merged_states.npz"; np.savez_compressed(merged_path, **M)
    dc.write_json_atomic(dc.DATA / "replay_states_manifest.json", {"time": dc.now_bjt(), "n_states_used": int(N), "n_episodes_used": len(episodes_all),
        "excluded_bad_episodes": sorted(bad_eps), "replay_subset_path": str(merged_path), "size_bytes": merged_path.stat().st_size, "sha256": dc.sha256_file(merged_path),
        "worker_files": {str(sh): wsums[sh].get("files") for sh in wsums}})
    print(json.dumps({"ok": True, "elapsed": out["elapsed_sec"], "n_states": int(N), "n_episodes": len(episodes_all), "bad_eps": sorted(bad_eps),
                      "all5_same": metrics["all_five_experts_same_action_fraction"], "any2_agree": metrics["at_least_two_experts_agree_fraction"],
                      "same_expert_regret": metrics["same_expert_regret_ms"], "same_action_regret": metrics["same_action_regret_ms"],
                      "same_action_vs_same_expert": metrics["same_action_vs_same_expert_candidate_set"], "offline": off}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
