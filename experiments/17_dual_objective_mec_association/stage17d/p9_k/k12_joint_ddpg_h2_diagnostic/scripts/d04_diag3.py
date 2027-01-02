#!/usr/bin/env python3
"""Diagnosis 3: H2 Critic Q-value same-expert ranking accuracy, Actor-Critic consistency, quantitative Q-latency relation, long-term vs immediate note."""
from __future__ import annotations
import gzip, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats as sps

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp, d_models as dm, j_nets as jn
from d04_stats_helpers import corr_pack

LAST = (5501, 6000)


def build_action_vec(nodes, pn, bn, device="cpu"):
    """nodes (B,2) int; pn,bn (B,) floats -> onehot+pn+bn for 2 candidate nodes."""
    B = nodes.shape[0]
    n = nodes.reshape(-1).astype(np.int64)
    pn_r = np.repeat(pn.astype(np.float32), 2); bn_r = np.repeat(bn.astype(np.float32), 2)
    onehot = np.zeros((B * 2, 10), np.float32)
    onehot[np.arange(B * 2), n] = 1.0
    act = np.concatenate([onehot, pn_r[:, None], bn_r[:, None]], axis=1)
    return torch.as_tensor(act, device=device)


@torch.no_grad()
def eval_q_pair(model, states, nodes, P, B, device="cuda:1", batch=8192):
    """Evaluate Q(s, node_i, P, B) for two candidate nodes per state. Returns (N,2) float64."""
    N = len(states); dev = torch.device(device)
    model = model.to(dev).eval()
    out = np.zeros((N, 2), np.float64)
    pn = np.clip((np.asarray(P, np.float64) - dp.ja.P_MIN_W) / (dp.ja.P_MAX_W - dp.ja.P_MIN_W), 0.0, 1.0)
    bn = np.clip((np.asarray(B, np.float64) - dp.ja.B_MIN_HZ) / (dp.ja.B_MAX_HZ - dp.ja.B_MIN_HZ), 0.0, 1.0)
    for s0 in range(0, N, batch):
        s1 = min(N, s0 + batch); b = s1 - s0
        sb = torch.as_tensor(np.asarray(states[s0:s1], np.float32), device=dev)
        s_rep = sb.unsqueeze(1).expand(b, 2, 159).reshape(b * 2, 159)
        act = build_action_vec(nodes[s0:s1], pn[s0:s1], bn[s0:s1], device=dev)
        q = model(s_rep, act).reshape(b, 2).cpu().numpy().astype(np.float64)
        out[s0:s1] = q
    return out


def main():
    dc.ensure_dirs(); t0 = time.time(); out = {"time": dc.now_bjt(), "scope": "D3_H2_critic_q_ranking", "checkpoints": []}
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz")
    meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    strings = []
    with gzip.open(cdir / "steps_strings.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f: strings.append(json.loads(ln))
    ep = meta["episode"].astype(np.int64); step = meta["step"].astype(np.int64)
    task_ids = np.asarray([x["task_id"] for x in strings]); experts = np.asarray([x["selected_expert"] for x in strings])
    N = len(ep)
    P_hist = meta["selected_power_w"].astype(np.float64); B_hist = meta["selected_bandwidth_hz"].astype(np.float64)
    node_hist = meta["selected_mec"].astype(np.int64); rem = meta["remaining_energy_before_j"].astype(np.float64)
    # history anchor candidate set C_hist
    info_h = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, P_hist, B_hist, node_hist, rp["mask"], rp["p_lo"], rp["b_lo"])
    hr_h = dp.expert_hit_regret_from_pair(info_h)
    nodes_h = info_h["nodes"]; lat_h = info_h["latency_ms"]; feas_h = info_h["feasible"]
    valid_h = hr_h["valid"]; ge2_h = valid_h & (hr_h["n_eff"] >= 2)
    lat_h_diff = np.abs(lat_h[:, 0] - lat_h[:, 1]); lat_tie_h = lat_h_diff <= dc.LAT_TIE_MS
    m_lo_h = np.argmin(np.where(feas_h, lat_h, np.inf), axis=1)
    # saturation thresholds from H2 config
    h2cfg = json.loads(Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/configs/config.json").read_text())
    sat = h2cfg.get("joint_action", {}).get("sat95_thresholds", {"power_w": 0.19, "bandwidth_hz": 9500000.0})
    sat95 = (P_hist >= float(sat["power_w"])) & (B_hist >= float(sat["bandwidth_hz"]))
    out["sat95_thresholds"] = sat; out["n_states"] = N; out["n_valid_hist"] = int(valid_h.sum()); out["n_ge2_hist"] = int(ge2_h.sum())
    # state features for subsets
    rem_ok = rem > 10000.0
    mask2_ok = (rp["mask2"].sum(axis=1) > 0.5)
    # last500 mask
    last_mask = (ep >= LAST[0]) & (ep <= LAST[1])
    print('prepared base data', time.time() - t0, flush=True)
    # history actual action hit (fixed, same across checkpoints)
    hist_actual = {"hit_all": float(hr_h["hit"][valid_h].mean()), "hit_ge2": float(hr_h["hit"][ge2_h].mean()),
                   "regret_all_ms": float(np.mean(hr_h["regret_ms"][valid_h])), "regret_ge2_ms": float(np.mean(hr_h["regret_ms"][ge2_h]))}
    out["historical_actual_fixed"] = hist_actual
    # store last500 details for checkpoint 6000
    save_l500 = []
    for epc in dc.CHECKPOINTS:
        tck = time.time()
        ck = dm.load_ckpt("h2", epc)
        q = dm.make_h2_critic_from_ckpt(ck, target=False); qt = dm.make_h2_critic_from_ckpt(ck, target=True)
        # --- historical candidate set Q ---
        Q_on = eval_q_pair(q, s, nodes_h, P_hist, B_hist, device="cuda:1")
        Q_tg = eval_q_pair(qt, s, nodes_h, P_hist, B_hist, device="cuda:1")
        # --- deterministic actor cache and actor candidate pair Q ---
        acp = dc.CACHE / "actor_eval" / f"actor_h2_ep{epc}.npz"; z = np.load(acp)
        node_a = z["node"].astype(np.int64); P_a = z["P_phys"].astype(np.float64); B_a = z["B_phys"].astype(np.float64)
        info_a = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, P_a, B_a, node_a, rp["mask"], rp["p_lo"], rp["b_lo"])
        nodes_a = info_a["nodes"]; lat_a = info_a["latency_ms"]; feas_a = info_a["feasible"]
        hr_a = dp.expert_hit_regret_from_pair(info_a)
        Qa_on = eval_q_pair(q, s, nodes_a, P_a, B_a, device="cuda:1")
        Qa_tg = eval_q_pair(qt, s, nodes_a, P_a, B_a, device="cuda:1")
        del ck, q, qt
        # ===== history candidate protocol metrics =====
        rec = {"checkpoint": epc, "elapsed_sec": time.time() - tck}
        for cname, Q in (("online", Q_on), ("target", Q_tg)):
            # comparable states: ge2, latency non-tie, Q non-tie
            q1 = Q[:, 0]; q2 = Q[:, 1]; qdiff = np.abs(q1 - q2); q_tie = qdiff <= dc.Q_TIE
            comparable_lat = ge2_h & ~lat_tie_h
            comparable = comparable_lat & ~q_tie
            q_lo = np.where(m_lo_h == 0, q1, q2); q_hi = np.where(m_lo_h == 0, q2, q1)
            margin = q_lo - q_hi  # positive => low-latency node has higher Q (correct)
            correct = comparable & (margin > dc.Q_TIE); wrong = comparable & (margin < -dc.Q_TIE)
            n_comp = int(comparable.sum()); n_corr = int(correct.sum()); n_wrong = int(wrong.sum())
            # argmax tiebreak P_Qmin over all ge2
            m_Q = np.argmax(Q, axis=1)
            hit_tb = np.where(lat_tie_h, True, m_Q == m_lo_h)
            m_Q_regret = np.where(ge2_h, lat_h[np.arange(N), m_Q] - np.min(np.where(feas_h, lat_h, np.inf), axis=1), np.nan)
            c = {"n_ge2": int(ge2_h.sum()), "n_lat_tie": int((ge2_h & lat_tie_h).sum()), "n_q_tie": int((comparable_lat & q_tie).sum()),
                 "n_comparable": n_comp, "n_correct": n_corr, "n_wrong": n_wrong,
                 "pairwise_ranking_agreement": float(n_corr / n_comp) if n_comp else None,
                 "p_qmin_strict_comparable": float(n_corr / n_comp) if n_comp else None,
                 "p_qmin_all_ge2_with_lat_ties_as_hit_tiebreak": float(hit_tb[ge2_h].mean()) if ge2_h.any() else None,
                 "p_qmin_non_qtie_with_lat_ties_hit": float((correct | (ge2_h & lat_tie_h & ~q_tie)).sum() / max((ge2_h & ~q_tie).sum(), 1)),
                 "qmin_regret_mean_all_ge2_ms": float(np.nanmean(m_Q_regret[ge2_h])) if ge2_h.any() else None,
                 "qmin_regret_mean_comparable_ms": float(np.nanmean(m_Q_regret[comparable])) if n_comp else None,
                 "qmin_regret_all_ge2_bootstrap": dc.bootstrap_ci(m_Q_regret[ge2_h], task_ids[ge2_h]) if ge2_h.any() else None,
                 "comparable_correct_mean_q_margin": float(margin[correct].mean()) if n_corr else None,
                 "wrong_mean_abs_q_margin": float(np.abs(margin[wrong]).mean()) if n_wrong else None,
                 "comparable_correct_median_q_margin": float(np.median(margin[correct])) if n_corr else None,
                 "wrong_median_abs_q_margin": float(np.median(np.abs(margin[wrong]))) if n_wrong else None,
                 "correct_mean_latency_margin_ms": float(lat_h_diff[correct].mean()) if n_corr else None,
                 "wrong_mean_latency_margin_ms": float(lat_h_diff[wrong].mean()) if n_wrong else None,
                 "by_latency_margin_gt": {}, "corr": {}}
            for thr in (1, 3, 5, 10, 20):
                sel = comparable_lat & (lat_h_diff > thr)
                sel_nq = sel & ~q_tie
                c["by_latency_margin_gt"][str(thr)] = {"n_pairs": int(sel.sum()), "n_q_tie": int((sel & q_tie).sum()),
                                                      "n_comparable": int(sel_nq.sum()),
                                                      "agreement": float((correct[sel_nq]).sum() / max(sel_nq.sum(), 1)),
                                                      "q_tie_rate": float((sel & q_tie).sum() / max(sel.sum(), 1)),
                                                      "mean_abs_q_margin_among_nq": float(np.abs(margin[sel_nq]).mean()) if sel_nq.any() else None}
            # near-equal latency pairs stats
            sel_lt = ge2_h & lat_tie_h
            c["near_equal_latency_pairs"] = {"n": int(sel_lt.sum()), "q_non_tie_fraction_correct": float((correct[sel_lt]).sum() / max((comparable & sel_lt).sum(), 1)) if (comparable & sel_lt).any() else None,
                                              "q_tie_fraction": float((sel_lt & q_tie).sum() / max(sel_lt.sum(), 1))}
            # correlations on comparable_lat (not excluding q tie for continuous)
            fix = comparable_lat
            c["corr"] = corr_pack(margin[fix], lat_h_diff[fix], seed=42, kendall_max=50000)
            # subsets for 8.5
            subsets = {"all_comparable_lat": fix,
                       "energy_ample_rem_gt_10000J": fix & rem_ok,
                       "qos_both_lat_le_200ms": fix & (lat_h[:, 0] <= 200.0) & (lat_h[:, 1] <= 200.0),
                       "next_state_has_feasible_node": fix & mask2_ok,
                       "combined_energy_qos_nextfeas": fix & rem_ok & mask2_ok & (lat_h[:, 0] <= 200.0) & (lat_h[:, 1] <= 200.0)}
            c["subsets"] = {k: {"n_pairs": int(v.sum()), "agreement": float(correct[v].sum() / max((v & ~q_tie).sum(), 1)) if (v & ~q_tie).any() else None,
                                "corr": corr_pack(margin[v & ~q_tie], lat_h_diff[v & ~q_tie], seed=42, kendall_max=20000) if (v & ~q_tie).any() else None}
                            for k, v in subsets.items()}
            # saturation split
            for sname, smask in (("high_sat95", sat95), ("low_sat95_or_below", ~sat95)):
                sel = fix & smask
                c.setdefault("by_saturation", {})[sname] = {"n_pairs": int(sel.sum()), "agreement": float(correct[sel].sum() / max((sel & ~q_tie).sum(), 1)) if (sel & ~q_tie).any() else None}
            # immediate reward difference comparison (K10-A beta=0.9, d_ref=400): Delta r = 0.9 * DeltaL / 400
            delta_r = 0.9 * lat_h_diff[fix] / 400.0
            c["delta_q_vs_delta_r"] = {"mean_delta_r": float(delta_r.mean()) if len(delta_r) else None,
                                         "mean_abs_q_margin": float(np.abs(margin[fix]).mean()) if fix.any() else None,
                                         "pearson_abs_qmargin_delta_r": corr_pack(np.abs(margin[fix]), delta_r)["pearson"] if fix.any() else None,
                                         "spearman_abs_qmargin_delta_r": corr_pack(np.abs(margin[fix]), delta_r)["spearman"] if fix.any() else None,
                                         "sign_agreement_qdiff_vs_delta_r": float((correct[fix].sum() / max(((fix) & ~q_tie).sum(), 1))) if fix.any() else None,
                                         "note": "Delta_r = 0.9*DeltaL/400 is immediate K10-A latency-reward difference under same-expert swap (same navigation expert/action); Q is long-term cumulative reward."}
            rec[f"history_{cname}"] = c
        # ===== Actor-Critic consistency (protocol B actor expert/resources) =====
        valid_a = hr_a["valid"]; ge2_a = valid_a & (hr_a["n_eff"] >= 2)
        for cname, Q in (("online", Qa_on), ("target", Qa_tg)):
            q1 = Q[:, 0]; q2 = Q[:, 1]
            maxq = np.where(feas_a, Q, -np.inf).max(axis=1)
            q_actor = q1
            in_top = q_actor >= maxq - dc.Q_TIE
            q_reg = np.maximum(maxq - q_actor, 0.0)
            ac = {"n_valid_actor_states": int(valid_a.sum()), "n_ge2_actor_states": int(ge2_a.sum()),
                  "P_ActorQ_all_valid": float(in_top[valid_a].mean()) if valid_a.any() else None,
                  "P_ActorQ_ge2": float(in_top[ge2_a].mean()) if ge2_a.any() else None,
                  "P_ActorQ_ge2_bootstrap": dc.bootstrap_ci(in_top[ge2_a].astype(float), task_ids[ge2_a]) if ge2_a.any() else None,
                  "Q_regret_mean_all_valid": float(q_reg[valid_a].mean()) if valid_a.any() else None,
                  "Q_regret_mean_ge2": float(q_reg[ge2_a].mean()) if ge2_a.any() else None,
                  "Q_regret_median_ge2": float(np.median(q_reg[ge2_a])) if ge2_a.any() else None,
                  "Q_regret_ge2_bootstrap": dc.bootstrap_ci(q_reg[ge2_a], task_ids[ge2_a]) if ge2_a.any() else None}
            if cname == "online":
                # error types among ge2_a states
                lat_a_diff = np.abs(lat_a[:, 0] - lat_a[:, 1]); lat_tie_a = lat_a_diff <= dc.LAT_TIE_MS
                q_tie_a = np.abs(q1 - q2) <= dc.Q_TIE
                m_L_a = np.argmin(np.where(feas_a, lat_a, np.inf), axis=1)
                m_Q_a = np.argmax(np.where(feas_a, Q, -np.inf), axis=1)
                actor_col = np.zeros(N, np.int64)
                clean = ge2_a & ~lat_tie_a & ~q_tie_a
                A = clean & (m_Q_a == m_L_a) & (actor_col == m_L_a)
                B = clean & (m_Q_a == m_L_a) & (actor_col != m_L_a)
                C_ = clean & (m_Q_a != m_L_a) & (actor_col == m_Q_a)
                D_ = clean & (m_Q_a != m_L_a) & (actor_col == m_L_a)
                other = clean & ~(A | B | C_ | D_)
                ac["error_types_online"] = {"n_ge2": int(ge2_a.sum()), "n_lat_tie": int((ge2_a & lat_tie_a).sum()), "n_q_tie": int((ge2_a & ~lat_tie_a & q_tie_a).sum()),
                    "n_clean": int(clean.sum()), "A_critic_min_actor_min": int(A.sum()), "B_critic_min_actor_other": int(B.sum()),
                    "C_critic_nonmin_actor_follows_critic": int(C_.sum()), "D_critic_nonmin_actor_min": int(D_.sum()),
                    "other_unclassified": int(other.sum()),
                    "proportions_of_all_ge2": {k: float(v.sum() / max(ge2_a.sum(), 1)) for k, v in (("A", A), ("B", B), ("C", C_), ("D", D_), ("tie_or_ambiguous", ge2_a & ~clean))},
                    "proportions_of_clean": {k: float(v.sum() / max(clean.sum(), 1)) for k, v in (("A", A), ("B", B), ("C", C_), ("D", D_))}}
                rec["actor_critic_consistency_qa_pair_online_for_types"] = {"n_actor_valid": N, "n_ge2_actor": int(ge2_a.sum())}
            rec[f"actor_critic_{cname}"] = ac
        # ===== Critic highest-Q action curve for Figure 1 =====
        q1 = Q_on[:, 0]; q2 = Q_on[:, 1]; qdiff = np.abs(q1 - q2); q_tie = qdiff <= dc.Q_TIE
        m_Q = np.argmax(Q_on, axis=1)
        hit_q = np.where(ge2_h, (np.where(lat_tie_h, True, m_Q == m_lo_h)), False)
        reg_q = np.where(ge2_h, lat_h[np.arange(N), m_Q] - np.min(np.where(feas_h, lat_h, np.inf), axis=1), np.nan)
        rec["critic_highest_q_curve"] = {"hit_all_valid": float((ge2_h & hit_q).sum() / max(valid_h.sum(), 1)),
                                          "hit_ge2": float(hit_q[ge2_h].mean()) if ge2_h.any() else None,
                                          "regret_mean_all_valid_ms": float(np.nanmean(np.where(ge2_h, reg_q, np.nan))) if ge2_h.any() else None,
                                          "regret_mean_ge2_ms": float(np.nanmean(reg_q[ge2_h])) if ge2_h.any() else None,
                                          "n_ge2": int(ge2_h.sum())}
        # last500 detailed rows for checkpoint 6000
        if epc == 6000:
            sel = ge2_h & last_mask
            idxs = np.flatnonzero(sel)
            for i in idxs:
                save_l500.append({"episode": int(ep[i]), "step": int(step[i]), "task_id": str(task_ids[i]), "expert": str(experts[i]),
                                  "node0": int(nodes_h[i, 0]), "node1": int(nodes_h[i, 1]),
                                  "lat0_ms": float(lat_h[i, 0]), "lat1_ms": float(lat_h[i, 1]), "lat_diff_ms": float(lat_h_diff[i]),
                                  "m_low_lat_node": int(nodes_h[i, m_lo_h[i]]),
                                  "Qonline_node0": float(Q_on[i, 0]), "Qonline_node1": float(Q_on[i, 1]),
                                  "Qonline_low_minus_high": float((Q_on[i, m_lo_h[i]] - Q_on[i, 1 - m_lo_h[i]])),
                                  "Qtarget_node0": float(Q_tg[i, 0]), "Qtarget_node1": float(Q_tg[i, 1]),
                                  "Qonline_correct": bool((Q_on[i, m_lo_h[i]] - Q_on[i, 1 - m_lo_h[i]]) > dc.Q_TIE) if not lat_tie_h[i] else None,
                                  "historical_actual_node": int(node_hist[i]), "historical_actual_hit": bool(hr_h["hit"][i]),
                                  "deterministic_actor_node": int(node_a[i]), "deterministic_actor_hit_self": bool(z["hit"][i])})
        out["checkpoints"].append(rec)
        dc.write_json_atomic(dc.OPS / "diag3_progress.json", {"time": dc.now_bjt(), "n_done": len(out["checkpoints"]), "last_checkpoint": epc, "n_total": len(dc.CHECKPOINTS)})
        dc.log_line(dc.SERVER_LOG / "diag3.log", f"ep{epc} done t={rec['elapsed_sec']:.1f}s hist_on={rec['history_online']['pairwise_ranking_agreement']} P_ActorQ_ge2={rec['actor_critic_online']['P_ActorQ_ge2']} critic_hit_ge2={rec['critic_highest_q_curve']['hit_ge2']}")
        print(json.dumps({"ep": epc, "elapsed": rec["elapsed_sec"], "hist_online_agree": rec["history_online"]["pairwise_ranking_agreement"],
                          "hist_target_agree": rec["history_target"]["pairwise_ranking_agreement"], "critic_hit_ge2": rec["critic_highest_q_curve"]["hit_ge2"],
                          "actor_critic_P_ActorQ_ge2": rec["actor_critic_online"]["P_ActorQ_ge2"],
                          "error_types": rec["actor_critic_online"].get("error_types_online", {})}, ensure_ascii=False), flush=True)
    # write detailed last500 CSV gz
    dc.write_csv(dc.DIAG / "d3_checkpoint6000_last500_pairs.csv.gz", save_l500, gzip_out=True)
    # aggregate trend summary across checkpoints
    out["trend"] = [{ "checkpoint": r["checkpoint"],
                      "hist_online_agreement": r["history_online"]["pairwise_ranking_agreement"],
                      "hist_target_agreement": r["history_target"]["pairwise_ranking_agreement"],
                      "hist_online_P_Qmin": r["history_online"]["p_qmin_strict_comparable"],
                      "hist_target_P_Qmin": r["history_target"]["p_qmin_strict_comparable"],
                      "critic_hit_ge2": r["critic_highest_q_curve"]["hit_ge2"],
                      "critic_regret_ge2_ms": r["critic_highest_q_curve"]["regret_mean_ge2_ms"],
                      "P_ActorQ_ge2": r["actor_critic_online"]["P_ActorQ_ge2"],
                      "Q_regret_online_ge2": r["actor_critic_online"]["Q_regret_mean_ge2"],
                      "Q_regret_target_ge2": r["actor_critic_target"]["Q_regret_mean_ge2"]}
                     for r in out["checkpoints"]]
    out["elapsed_sec"] = time.time() - t0
    dc.write_json_atomic(dc.DIAG / "d3_critic_q_ranking.json", out)
    print(json.dumps({"ok": True, "elapsed": out["elapsed_sec"], "n_checkpoints": len(out["checkpoints"]),
                      "trend_last": out["trend"][-1]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
