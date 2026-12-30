#!/usr/bin/env python3
"""Diagnostic-1: DQN/DDQN joint discrete action exploration coverage, distribution and staged stats."""
from __future__ import annotations
import json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_action as ja

P_SET = np.array(ja.P_SET_W); B_SET = np.array(ja.B_SET_HZ); B_MHZ = np.array(ja.B_SET_MHZ)
DEC = np.array([ja.decode_joint_action(a) for a in range(240)], np.int64)

def entropy_counts(counts, n_items=None):
    c = np.asarray(counts, np.float64); tot = c.sum()
    if tot <= 0: return 0.0, 0.0, 0.0
    p = c[c > 0] / tot; H = float(-(p * np.log(p)).sum())
    n_items = n_items or len(c)
    return H, H / math.log(n_items) if n_items > 1 else 0.0, float(math.exp(H))

def analyze_run(label, run_dir, aid, history, replay_path=None):
    t0 = time.time(); hist = history; hsucc = {int(r["episode"]): (1 if r.get("success") else 0) for r in hist}
    step_ep = []; step_a = []; step_expl = []; step_rew = []; step_up = []; step_lat = []; step_eps = []; step_step = []
    step_p = []; step_b = []; step_m = []; step_viol = 0
    for r in dc.iter_steps(run_dir):
        a = r.get("action_id"); m = int(r.get("selected_mec", -1)); pi = int(round((float(r.get("selected_power_w", -1)) - 0.05) / 0.05)) if r.get("selected_power_w") is not None else -1
        if a is None or not (0 <= int(a) < 240): step_viol += 1; continue
        # determine bandwidth index from value exactly
        bw = float(r.get("selected_bandwidth_hz", 0.0)); bi = int(np.argmin(np.abs(B_SET - bw))) if np.isfinite(bw) else -1
        m2, pi2, bi2 = ja.decode_joint_action(int(a))
        step_ep.append(int(r.get("episode", 0))); step_a.append(int(a)); step_expl.append(bool(r.get("exploration_flag", (r.get("raw_policy_output") or {}).get("exploration", False))))
        step_rew.append(float(r.get("reward", 0.0) or 0.0)); step_up.append(float(r.get("uplink_latency_ms", np.nan))); step_lat.append(float(r.get("service_latency_ms", np.nan)))
        raw = r.get("raw_policy_output") or {}; step_eps.append(float(raw.get("epsilon", np.nan)) if raw.get("epsilon") is not None else np.nan)
        step_step.append(int(r.get("step", 0))); step_p.append(pi2); step_b.append(bi2); step_m.append(m2)
    ep = np.array(step_ep, np.int64); aa = np.array(step_a, np.int64); ex = np.array(step_expl, bool)
    rw = np.array(step_rew, np.float64); up = np.array(step_up, np.float64); lat = np.array(step_lat, np.float64); eps = np.array(step_eps, np.float64)
    pi = DEC[aa, 1]; bi = DEC[aa, 2]; mi = DEC[aa, 0]; n = int(len(aa))
    # feasible masks from final replay buffer and offline states / theoretical
    feas_counts_ref = np.zeros(240, np.int64); replay_sel = np.zeros(240, np.int64); replay_n = 0; mask_source = "none"
    feas_offline = np.zeros(240, np.int64)
    for r0 in dc.load_offline_states(run_dir):
        if "mask240" in r0:
            mk = np.asarray(r0["mask240"], np.float32); feas_offline += (mk > 0.5).astype(np.int64)
    if replay_path and Path(replay_path).exists():
        import torch
        ck = torch.load(replay_path, map_location="cpu", weights_only=False); rp = ck.get("replay") or {}
        if isinstance(rp, dict) and "m" in rp and "a" in rp:
            m = rp["m"]; a = rp["a"]; sz = int(rp.get("size", len(a)))
            m = m[:sz]; a = a[:sz]
            feas_counts_ref = (m > 0.5).sum(axis=0).astype(np.int64)
            for av in a: replay_sel[int(av)] += 1
            replay_n = int(sz); mask_source = "final_checkpoint_replay_buffer_masks_50000_transitions"
            del ck
    # action table
    counts_all = np.bincount(aa, minlength=240); counts_ex = np.bincount(aa[ex], minlength=240); counts_gr = np.bincount(aa[~ex], minlength=240)
    rows = []
    for a in range(240):
        m, p, b = map(int, DEC[a]); sel = counts_all[a]; sel_ex = counts_ex[a]; sel_gr = counts_gr[a]
        idx = (aa == a)
        feas_ever = bool(feas_offline[a] > 0 or (replay_n > 0 and feas_counts_ref[a] > 0))
        feas_n = int(feas_counts_ref[a]) if replay_n > 0 else None
        cond_ratio_replay = float(replay_sel[a] / feas_counts_ref[a]) if replay_n > 0 and feas_counts_ref[a] > 0 else None
        obs_succ = float(np.mean([hsucc.get(int(e), 0) for e in ep[idx]])) if sel > 0 else None
        rows.append({"algorithm": aid, "label": dc.LABEL[aid], "action_id": a, "mec": m, "power_index": p, "bandwidth_index": b, "power_w": P_SET[p], "bandwidth_mhz": B_MHZ[b],
            "selected_total": int(sel), "selected_proportion": sel / n if n else None,
            "exploration_selected": int(sel_ex), "greedy_selected": int(sel_gr),
            "exploration_proportion": sel_ex / n if n else None, "greedy_proportion": sel_gr / n if n else None,
            "feasible_in_offline_states": int(feas_offline[a]), "feasible_in_replay_transitions": feas_n,
            "ever_feasible_observed": feas_ever,
            "selected_proportion_conditional_on_replay_feasible": cond_ratio_replay,
            "replay_selected_count": int(replay_sel[a]) if replay_n > 0 else None,
            "replay_selected_proportion": float(replay_sel[a] / replay_n) if replay_n else None,
            "mean_immediate_reward_when_selected": float(np.mean(rw[idx])) if sel > 0 else None,
            "mean_uplink_latency_ms_when_selected": float(np.nanmean(up[idx])) if sel > 0 else None,
            "mean_service_latency_ms_when_selected": float(np.nanmean(lat[idx])) if sel > 0 else None,
            "mean_episode_success_rate_when_selected": obs_succ,
            "mean_power_w_when_selected": float(P_SET[p]), "mean_bandwidth_mhz_when_selected": float(B_MHZ[b])})
    # coverage/entropy metrics
    visited = counts_all > 0; feas_set = np.array([r["ever_feasible_observed"] for r in rows])
    def covmask(cnt, subset=None):
        sub = np.ones(240, bool) if subset is None else subset
        return float(np.sum((cnt > 0) & sub) / max(int(sub.sum()), 1)), int(sub.sum()), int(np.sum((cnt > 0) & sub))
    cov_all, _, nvis_all = covmask(counts_all)
    cov_feas, nfeas, nvis_feas = covmask(counts_all, feas_set) if nfeas_ok(feas_set) else (None, int(feas_set.sum()), 0)
    cov_ex, _, nvis_ex = covmask(counts_ex)
    cov_gr, _, nvis_gr = covmask(counts_gr)
    H, Hn, Neff = entropy_counts(counts_all, 240); H_ex, Hn_ex, Neff_ex = entropy_counts(counts_ex, 240); H_gr, Hn_gr, Neff_gr = entropy_counts(counts_gr, 240)
    H_mec, H_mec_n, Neff_mec = entropy_counts(np.bincount(mi, minlength=10), 10)
    H_p, H_p_n, Neff_p = entropy_counts(np.bincount(pi, minlength=4), 4)
    H_b, H_b_n, Neff_b = entropy_counts(np.bincount(bi, minlength=6), 6)
    # conditional H(P,B|MEC)
    cond_pb_H = {}
    for m in range(10):
        idxm = mi == m
        comb = pi[idxm] * 6 + bi[idxm]
        h, _, _ = entropy_counts(np.bincount(comb, minlength=24), 24)
        cond_pb_H[str(m)] = {"steps": int(idxm.sum()), "H_PB_given_M": h, "H_norm_ln24": h/math.log(24), "visited_24_combos": int(len(np.unique(comb))) if idxm.any() else 0, "coverage_24_combos": float(len(np.unique(comb))/24) if idxm.any() else None}
    sorted_counts = np.sort(counts_all)[::-1]; total_sel = max(int(sorted_counts.sum()), 1)
    top_sums = {f"top{k}_share": float(sorted_counts[:k].sum()/total_sel) for k in (1,5,10,20)}
    low_counts = {f"count_lt_{thr}": int(np.sum(counts_all < thr)) for thr in (1,10,50,100)}
    low_counts_pct = {f"count_lt_{thr}_pct": float(np.mean(counts_all < thr)) for thr in (1,10,50,100)}
    # replay entropy
    replay_entropy = None
    if replay_n > 0:
        h, hn, ne = entropy_counts(replay_sel, 240)
        replay_entropy = {"n_transitions": replay_n, "n_distinct_actions": int(np.sum(replay_sel > 0)), "H_joint": h, "H_joint_norm": hn, "N_eff": ne, "top5_share": float(np.sort(replay_sel)[::-1][:5].sum()/max(replay_n,1)),
                          "spearman_vs_full_history_action_freq": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(replay_sel, counts_all).statistic) if replay_n > 0 else None}
    # per-episode concentration
    ep_unique = []; ep_H = []; ep_n = []
    ep_arr = defaultdict(list)
    for e, a0 in zip(ep, aa): ep_arr[int(e)].append(int(a0))
    for e, arr in ep_arr.items():
        c = np.bincount(np.array(arr), minlength=240); h, _, _ = entropy_counts(c, 240)
        ep_unique.append(int(np.sum(c > 0))); ep_H.append(h); ep_n.append(len(arr))
    per_episode = {"n_episodes": len(ep_arr), "mean_unique_actions_per_episode": float(np.mean(ep_unique)) if ep_unique else None, "median_unique_actions_per_episode": float(np.median(ep_unique)) if ep_unique else None,
                   "mean_action_entropy_per_episode": float(np.mean(ep_H)) if ep_H else None, "mean_steps_per_episode": float(np.mean(ep_n)) if ep_n else None,
                   "note": "within-episode concentration uses raw action counts per episode; cross-episode metrics above use full-run counts; historical history.action_entropy is MEC-node entropy, not 240-joint entropy"}
    # windows 500 and 1000
    def win_stats(s, e):
        w = (ep >= s) & (ep <= e); cnt = np.bincount(aa[w], minlength=240); nw = int(w.sum())
        h, hn, ne = entropy_counts(cnt, 240); hm, _, _ = entropy_counts(np.bincount(mi[w], minlength=10), 10); hp, _, _ = entropy_counts(np.bincount(pi[w], minlength=4), 4); hb, _, _ = entropy_counts(np.bincount(bi[w], minlength=6), 6)
        histw = [r for r in hist if s <= int(r.get("episode", 0)) <= e]
        succ = [bool(r.get("success")) for r in histw]; sr = float(np.mean(succ)) if succ else None
        Ls = [float(r["success_single_step_latency_ms"]) for r in histw if r.get("success") and r.get("success_single_step_latency_ms") is not None]
        L = float(np.mean(Ls)) if Ls else None
        epsw = eps[w]; epsw = epsw[np.isfinite(epsw)]
        return {"window": f"{s}-{e}", "steps": nw, "episodes": len(histw), "history_mean_episode_reward": float(np.mean([float(r.get("episode_reward", 0)) for r in histw])) if histw else None,
            "history_sr": sr, "history_success_latency_ms": L,
            "steps_mean_reward": float(np.mean(rw[w])) if nw else None,
            "actual_epsilon_mean_from_steps": float(np.mean(epsw)) if len(epsw) else None,
            "theoretical_random_explore_proportion": float(np.mean(epsw)) if len(epsw) else None,
            "actual_random_exploration_proportion": float(np.mean(ex[w])) if nw else None, "actual_greedy_proportion": float(np.mean(~ex[w])) if nw else None,
            "joint_action_coverage_240": float(np.sum(cnt > 0)/240), "joint_action_visited": int(np.sum(cnt > 0)), "joint_action_entropy": h, "joint_action_entropy_norm": hn, "effective_action_count": ne,
            "mec_entropy": hm, "power_entropy": hp, "bandwidth_entropy": hb,
            "exploration_joint_coverage_240": float(np.sum(np.bincount(aa[w & ex], minlength=240) > 0)/240) if np.any(w & ex) else None,
            "greedy_joint_coverage_240": float(np.sum(np.bincount(aa[w & ~ex], minlength=240) > 0)/240) if np.any(w & ~ex) else None}
    windows = [win_stats(s, e) for s, e in [(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000)]]
    cycles = [win_stats(s, e) for s, e in [(1,1000),(1001,2000),(2001,3000),(3001,4000)]]
    # resource distributions
    def dist_stats(mask):
        nn = int(mask.sum()); pc = np.bincount(pi[mask], minlength=4) / max(nn,1); bc = np.bincount(bi[mask], minlength=6) / max(nn,1)
        return {"n": nn, "power_dist": {str(P_SET[i]): float(pc[i]) for i in range(4)}, "bandwidth_mhz_dist": {str(B_MHZ[i]): float(bc[i]) for i in range(6)},
                "max_power_rate": float(np.mean(pi[mask] == 3)) if nn else None, "max_bandwidth_rate": float(np.mean(bi[mask] == 5)) if nn else None,
                "both_max_rate": float(np.mean((pi[mask] == 3) & (bi[mask] == 5))) if nn else None,
                "min_power_rate": float(np.mean(pi[mask] == 0)) if nn else None, "min_bandwidth_rate": float(np.mean(bi[mask] == 0)) if nn else None,
                "low_bw_2MHz_rate": float(np.mean(bi[mask] == 0)) if nn else None}
    overall_mask = np.ones(n, bool); last500 = ep > 3500; first500 = ep <= 500
    res_dist = {"overall": dist_stats(overall_mask), "exploration": dist_stats(ex), "greedy": dist_stats(~ex),
        "first500": dist_stats(first500), "last500": dist_stats(last500), "first500_exploration": dist_stats(first500 & ex), "first500_greedy": dist_stats(first500 & ~ex),
        "last500_exploration": dist_stats(last500 & ex), "last500_greedy": dist_stats(last500 & ~ex)}
    per500 = {f"{s}-{e}": dist_stats((ep >= s) & (ep <= e)) for s, e in [(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000)]}
    # per-MEC x 4x6 joint freq matrix overall/explore/greedy/last500
    matrix = {}
    for tag, mask in (("overall", overall_mask), ("exploration", ex), ("greedy", ~ex), ("first500", first500), ("last500", last500), ("last500_exploration", last500 & ex), ("last500_greedy", last500 & ~ex)):
        matp = np.zeros((10,4), np.int64); matb = np.zeros((10,6), np.int64); matpb = np.zeros((10,4,6), np.int64)
        for a, c in zip(aa[mask], np.ones(int(mask.sum()), np.int64)):
            m0, p0, b0 = map(int, DEC[a]); matp[m0,p0] += 1; matb[m0,b0] += 1; matpb[m0,p0,b0] += 1
        matrix[tag] = {"power_by_mec": matp.tolist(), "bandwidth_by_mec": matb.tolist(), "joint_pb_by_mec": matpb.tolist()}
    low_bw_by_mec = {str(m): {"steps": int((mi==m).sum()), "low_bw_2MHz_count": int(((mi==m)&(bi==0)).sum()), "low_bw_2MHz_rate": float(np.mean(bi[mi==m]==0)) if (mi==m).any() else None} for m in range(10)}
    # save per-action CSV + json summary
    dc.write_csv(dc.DATA/f"d1_action_counts_{label}_{aid}.csv", rows, fields=list(rows[0].keys()))
    summary = {"experiment": label, "algorithm": aid, "label": dc.LABEL[aid], "run_dir": str(run_dir), "steps_total": n, "episodes_total": int(len(hist)),
        "action_coverage_all240": cov_all, "actions_visited": nvis_all, "feasible_actions_observed_in_offline_or_replay": nfeas, "coverage_within_observed_feasible_set": cov_feas, "feasible_actions_visited": nvis_feas,
        "exploration_coverage_all240": cov_ex, "exploration_actions_visited": nvis_ex, "greedy_coverage_all240": cov_gr, "greedy_actions_visited": nvis_gr,
        "count_distribution": low_counts, "count_distribution_pct": low_counts_pct, "joint_action_entropy": H, "joint_action_entropy_norm": Hn, "effective_action_count": Neff,
        "joint_action_entropy_exploration": H_ex, "joint_action_entropy_greedy": H_gr, "effective_action_count_exploration": Neff_ex, "effective_action_count_greedy": Neff_gr,
        "top_shares": top_sums, "mec_entropy": H_mec, "mec_entropy_norm": H_mec_n, "mec_effective_count": Neff_mec, "power_entropy": H_p, "power_entropy_norm": H_p_n, "power_effective_count": Neff_p, "bandwidth_entropy": H_b, "bandwidth_entropy_norm": H_b_n, "bandwidth_effective_count": Neff_b,
        "conditional_resource_entropy_given_mec": cond_pb_H, "replay_action_distribution": replay_entropy, "feasibility_mask_source": mask_source,
        "per_episode_concentration": per_episode, "windows_500": windows, "windows_1000": cycles, "resource_distributions": res_dist, "resource_distributions_per500": per500,
        "resource_matrices": matrix, "low_bandwidth_by_mec": low_bw_by_mec, "step_action_violations": step_viol,
        "history_action_entropy_note": "history.jsonl action_entropy / node_entropy_norm are based on 10 MEC node selection counts (resource_episode_stats), NOT 240-dim joint entropy; joint entropy computed here from action_id step logs."}
    dc.write_json(dc.DATA/f"d1_summary_{label}_{aid}.json", summary)
    print(json.dumps({"done": label, "aid": aid, "steps": n, "coverage": cov_all, "H_joint": H, "Neff": Neff, "last500_2MHz": res_dist["last500"]["low_bw_2MHz_rate"], "last500_greedy_2MHz": res_dist["last500_greedy"]["low_bw_2MHz_rate"], "elapsed": round(time.time()-t0,1)}, ensure_ascii=False), flush=True)
    return summary, rows, windows, per500, res_dist

def nfeas_ok(feas_set):
    return bool(np.any(feas_set))

def main():
    dc.ensure_dirs(); t0 = time.time()
    all_summaries = []; window_rows = []; dist_rows = []
    for aid in ("dqn", "ddqn"):
        hist = dc.load_history(dc.B_RUNS[aid]); rp_path = dc.B_RUNS[aid] / "last.pt"
        s, rows, wins, per500, res = analyze_run("K12-Joint-B", dc.B_RUNS[aid], aid, hist, str(rp_path))
        all_summaries.append(s)
        for w in s["windows_500"]: window_rows.append({"experiment": "K12-Joint-B", "algorithm": aid, **w})
        for tag, v in res.items(): dist_rows.append({"experiment": "K12-Joint-B", "algorithm": aid, "distribution": tag, **{f"power_{k}": vv for k, vv in v["power_dist"].items()}, **{f"bw_{k}MHz": vv for k, vv in v["bandwidth_mhz_dist"].items()}, "max_power_rate": v["max_power_rate"], "max_bandwidth_rate": v["max_bandwidth_rate"], "both_max_rate": v["both_max_rate"], "min_power_rate": v["min_power_rate"], "min_bandwidth_rate": v["min_bandwidth_rate"], "low_bw_2MHz_rate": v["low_bw_2MHz_rate"]})
    # K12-A controls DQN/DDQN
    for aid in ("dqn", "ddqn"):
        hist = dc.load_history(dc.A_RUNS[aid])
        s, rows, wins, per500, res = analyze_run("K12-Joint-A", dc.A_RUNS[aid], aid, hist, str(dc.A_RUNS[aid] / "last.pt"))
        all_summaries.append(s)
        for w in s["windows_500"]: window_rows.append({"experiment": "K12-Joint-A", "algorithm": aid, **w})
    # combined window csv flatten resource dist avg? keep history metrics
    dc.write_csv(dc.DATA/"d1_windows_500.csv", window_rows, fields=list(window_rows[0].keys()))
    dc.write_csv(dc.DATA/"d1_resource_distributions.csv", dist_rows, fields=list(dist_rows[0].keys()))
    dc.write_json(dc.DATA/"d1_all_summaries.json", {"time": dc.now_bjt(), "summaries": all_summaries})
    # report
    L = ["# Diagnostic-1: DQN/DDQN Joint Discrete Action Exploration Coverage and Resource Distribution", "", f"- Time: {dc.now_bjt()} (Beijing)", "- Data: real steps.jsonl.gz for K12-Joint-B DQN/DDQN (and K12-Joint-A DQN/DDQN control); feasibility masks from final_checkpoint replay buffers (50k transitions) and offline_states; no step mask for arbitrary historical steps (flagged).", ""]
    for s in all_summaries:
        L += [f"## {s['experiment']} {s['label']} ({s['algorithm']})",
              f"- Steps={s['steps_total']}, episodes={s['episodes_total']}; 240-action coverage={s['action_coverage_all240']:.4f} ({s['actions_visited']}/240); exploration coverage={s['exploration_coverage_all240']:.4f}; greedy coverage={s['greedy_coverage_all240']:.4f}.",
              f"- Joint entropy H={s['joint_action_entropy']:.4f}, norm={s['joint_action_entropy_norm']:.4f}, N_eff={s['effective_action_count']:.1f}; MEC H={s['mec_entropy']:.4f}, Power H={s['power_entropy']:.4f}, BW H={s['bandwidth_entropy']:.4f}; top5 share={s['top_shares']['top5_share']:.3f}; count<1/10/50/100={s['count_distribution']}.",
              f"- Overall Power dist={s['resource_distributions']['overall']['power_dist']}; BW MHz dist={s['resource_distributions']['overall']['bandwidth_mhz_dist']}.",
              f"- Last500: 2MHz rate={s['resource_distributions']['last500']['low_bw_2MHz_rate']:.4f} (exploration={s['resource_distributions']['last500_exploration']['low_bw_2MHz_rate']:.4f}, greedy={s['resource_distributions']['last500_greedy']['low_bw_2MHz_rate']:.4f}); maxP={s['resource_distributions']['last500']['max_power_rate']:.4f}, maxB={s['resource_distributions']['last500']['max_bandwidth_rate']:.4f}, bothMax={s['resource_distributions']['last500']['both_max_rate']:.4f}.",
              f"- Replay action distribution: {s['replay_action_distribution']}.", ""]
    dc.write_text(dc.REPORTS/"D1_EXPLORATION_REPORT.md", "\n".join(L)+"\n"); dc.write_text(dc.ROOT/"DIAGNOSTIC1_EXPLORATION.md", "\n".join(L)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage2_d1_done.json", {"time": dc.now_bjt(), "elapsed_sec": round(time.time()-t0,1)})
    print("D1_DONE", round(time.time()-t0,1))

if __name__ == "__main__":
    main()
