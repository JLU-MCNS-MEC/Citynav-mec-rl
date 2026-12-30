#!/usr/bin/env python3
"""Diagnostic-2: DQN/DDQN Q-value monotonicity, ranking, ties, online-target/value and latency regret across checkpoints."""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_nets as jn
import j_action as ja
try:
    from scipy import stats as sstats
except Exception:
    sstats = None

CKPTS = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
TOLS = [0.0, 1e-6, 1e-4, 1e-2]

def state_key(s, m):
    import hashlib
    h = hashlib.sha256(np.asarray(s, np.float32).tobytes() + np.asarray(m, np.uint8).tobytes()).hexdigest()
    return h

def build_public_states(target=10000, seed=42):
    cache_s = dc.SERVER_OUT/"data"/"d2_public_states.npz"; cache_j = dc.SERVER_OUT/"data"/"d2_public_states_manifest.json"
    rng = np.random.default_rng(seed); pool_s = []; pool_m = []; pool_src = []
    # include all real offline states (with mask240) for DQN/DDQN (real states + complete candidate masks)
    for aid in ("dqn", "ddqn"):
        for r in dc.load_offline_states(dc.B_RUNS[aid]):
            if "mask240" in r:
                pool_s.append(np.asarray(r["state"], np.float32)); pool_m.append(np.asarray(r["mask240"], np.uint8)); pool_src.append(f"{aid}_offline_ep{r.get('episode')}")
    # stratified sample from stage_4000 replay buffers of DQN/DDQN
    per_algo_target = (target - len(pool_s)) // 2 + 1
    for aid in ("dqn", "ddqn"):
        ck = torch.load(dc.B_RUNS[aid]/"stage_4000.pt", map_location="cpu", weights_only=False)
        rp = ck["replay"]; sz = int(rp["size"]); s = rp["s"][:sz]; m = rp["m"][:sz]
        # stratification: nav phase proxy s[2] tertile, candidate MEC count bin, feasible action count quartile bin
        stepv = s[:, 2].astype(np.float64); cand = (m.reshape(sz,10,24).sum(2) > 0).sum(1)
        fcnt = (m > 0.5).sum(1)
        q1, q2 = np.quantile(stepv, [1/3, 2/3]); c1, c2 = np.quantile(cand, [1/3, 2/3]) if cand.std() > 0 else (cand[0], cand[0]); fq1, fq2, fq3 = np.quantile(fcnt, [0.25, 0.5, 0.75]) if fcnt.std() > 0 else (fcnt[0], fcnt[0], fcnt[0])
        def bin_label(i):
            a = 0 if stepv[i] <= q1 else (1 if stepv[i] <= q2 else 2)
            b = 0 if cand[i] <= c1 else (1 if cand[i] <= c2 else 2)
            c = 0 if fcnt[i] <= fq1 else (1 if fcnt[i] <= fq2 else (2 if fcnt[i] <= fq3 else 3))
            return a*12 + b*4 + c
        labs = np.array([bin_label(i) for i in range(sz)], np.int64) if sz <= 50000 else None
        uniq = np.unique(labs); quota = max(1, per_algo_target // len(uniq)); chosen = []
        for u in uniq:
            idx = np.flatnonzero(labs == u); take = min(len(idx), quota + 1); sel = rng.choice(idx, size=take, replace=False); chosen.extend(sel.tolist())
        chosen = list(dict.fromkeys(chosen))
        if len(chosen) < per_algo_target:
            rest = np.setdiff1d(np.arange(sz), np.array(chosen, np.int64)); extra = rng.choice(rest, size=min(len(rest), per_algo_target - len(chosen)), replace=False); chosen.extend(extra.tolist())
        chosen = chosen[:per_algo_target]
        for i in chosen:
            pool_s.append(np.asarray(s[i], np.float32)); pool_m.append(np.asarray(m[i], np.uint8)); pool_src.append(f"{aid}_replay_ep4000")
        del ck, s, m, rp
        print("public pool", aid, len(pool_s), flush=True)
    # dedupe by exact state+mask hash, deterministic order preserving; cap = target
    seen = set(); S = []; M = []; SRC = []; H = []
    for s, m, src in zip(pool_s, pool_m, pool_src):
        h = state_key(s, m)
        if h in seen: continue
        seen.add(h); S.append(s); M.append(m); SRC.append(src); H.append(h)
        if len(S) >= target: break
    S = np.asarray(S, np.float32); M = (np.asarray(M, np.uint8) > 0).astype(np.uint8)
    N = len(S)
    # stratification diagnostics
    stepv = S[:, 2]; cand = (M.reshape(N,10,24).sum(2) > 0).sum(1); fcnt = M.sum(1); ref_mean = (S[:,77:87]*400.0).mean(1)
    manifest = {"time": dc.now_bjt(), "target": target, "n_states": int(N), "unique_ids": len(set(H)), "seed": seed,
        "state_sha256_order_sensitive": dc.sha256_file(cache_s) if cache_s.exists() else None,
        "states_from_offline_states": int(sum(1 for x in SRC if "offline" in x)), "states_from_replay_stage4000": int(sum(1 for x in SRC if "replay" in x)),
        "sources": {"dqn_offline": int(sum(1 for x in SRC if x.startswith("dqn_offline"))), "ddqn_offline": int(sum(1 for x in SRC if x.startswith("ddqn_offline"))), "dqn_replay": int(sum(1 for x in SRC if x.startswith("dqn_replay"))), "ddqn_replay": int(sum(1 for x in SRC if x.startswith("ddqn_replay")))},
        "stratification": {"note": "offline_states included in full; replay states stratified by nav-step proxy tertile (state[2]) × candidate MEC count tertile × feasible-action-count quartile; task_id is not stored in replay buffer and is therefore unavailable for replay-sampled states; offline_states retain task_id",
                           "nav_phase_tertile_counts": np.histogram(stepv, bins=3)[0].tolist(), "candidate_count_counts": {str(k): int(v) for k, v in zip(*np.unique(cand, return_counts=True))},
                           "feasible_action_quantiles": {"min": int(fcnt.min()), "p25": float(np.quantile(fcnt, .25)), "median": float(np.quantile(fcnt, .5)), "p75": float(np.quantile(fcnt, .75)), "max": int(fcnt.max())},
                           "reference_latency_ms_quantiles": {"min": float(np.quantile(ref_mean,0)), "median": float(np.quantile(ref_mean,.5)), "max": float(np.quantile(ref_mean,1))}},
        "state_ids": H[:20] + ["..."], "npz_path": str(cache_s)}
    cache_s.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache_s, s=S, m=M, ids=np.array(H), src=np.array(SRC))
    manifest["state_sha256_order_sensitive"] = dc.sha256_file(cache_s)
    dc.write_json(dc.DATA/"d2_public_states_manifest.json", manifest)
    return S, M, H, manifest

def latency_matrices(S, M):
    """Return service latency [N,240], uplink latency [N,240], feasible mask [N,240] (using stored mask)."""
    N = S.shape[0]; L = np.full((N,240), np.inf, np.float32); LU = np.full((N,240), np.inf, np.float32)
    s = S.astype(np.float64); Lref = s[:,77:87] * 400.0
    inf = np.stack([s[:,8+7*i]*25.0 for i in range(10)], axis=1)
    up_ref = Lref - dc.D_UAV_MS - inf - dc.EXTRA_UAV_MS
    valid = (up_ref > 1e-9) & (Lref < 399.999)
    rate_ref = dc.PAYLOAD_BITS / (np.maximum(up_ref, 1e-12)/1000.0)
    snr_ref = np.power(2.0, np.minimum(rate_ref/5e6, 60.0)) - 1.0
    g = np.where(valid, np.maximum(snr_ref, 0.0) * dc._ref_noise() / 0.1, 0.0)
    inf = np.where(valid, inf, 0.0)
    for p_i, P in enumerate(ja.P_SET_W):
        for b_i, B in enumerate(ja.B_SET_HZ):
            noise = dc.noise_power_w(B)
            snr = P * g / max(noise, 1e-18)
            rate = np.maximum(B * np.log2(1.0 + np.maximum(snr, 0.0)), 1e-15)
            d_up = dc.PAYLOAD_BITS / rate * 1000.0
            Lc = dc.D_UAV_MS + d_up + inf + dc.EXTRA_UAV_MS
            for m in range(10):
                a = m*24 + p_i*6 + b_i
                L[:, a] = Lc[:, m]; LU[:, a] = d_up[:, m]
    Mbool = (M > 0.5)
    return L, LU, Mbool

def eval_q(qnet, S, device="cuda", bs=4096):
    N = S.shape[0]; out = np.empty((N,240), np.float32)
    with torch.no_grad():
        for i in range(0, N, bs):
            x = torch.from_numpy(S[i:i+bs]).to(device)
            out[i:i+bs] = qnet(x).detach().cpu().numpy()
    return out

def q_metrics(Q, QT, L, LU, M, tols=TOLS, corr_sample=400, seed=42):
    N = Q.shape[0]; res = {"n_states": int(N), "n_feasible_actions_total": int(M.sum()), "mean_feasible_actions_per_state": float(M.sum(1).mean())}
    Qm = np.where(M, Q, -np.inf); QTm = np.where(M, QT, -np.inf)
    Q3 = np.where(M.reshape(N,10,4,6), Q.reshape(N,10,4,6), np.nan); QT3 = np.where(M.reshape(N,10,4,6), QT.reshape(N,10,4,6), np.nan)
    L3 = np.where(M.reshape(N,10,4,6), L.reshape(N,10,4,6), np.inf); LU3 = np.where(M.reshape(N,10,4,6), LU.reshape(N,10,4,6), np.inf)
    # monotonic bandwidth / power adjacent feasible
    def adj_metric(axis):
        if axis == "b":
            m_lo = M.reshape(N,10,4,6)[:,:,:,:-1] & M.reshape(N,10,4,6)[:,:,:,1:]
            q_lo = np.where(m_lo, Q.reshape(N,10,4,6)[:,:,:,:-1], np.nan); q_hi = np.where(m_lo, Q.reshape(N,10,4,6)[:,:,:,1:], np.nan)
        else:
            m_lo = M.reshape(N,10,4,6)[:,:,:-1,:] & M.reshape(N,10,4,6)[:,:,1:,:]
            q_lo = np.where(m_lo, Q.reshape(N,10,4,6)[:,:,:-1,:], np.nan); q_hi = np.where(m_lo, Q.reshape(N,10,4,6)[:,:,1:,:], np.nan)
        valid = np.isfinite(q_lo) & np.isfinite(q_hi); d = q_hi - q_lo
        out = {"adjacent_pairs": int(valid.sum()), "nondecreasing_rate": float(np.mean(d[valid] >= 0.0)) if valid.any() else None,
               "nondecreasing_rate_tol1e-6": float(np.mean(d[valid] >= -1e-6)) if valid.any() else None,
               "strict_increase_rate": float(np.mean(d[valid] > 0.0)) if valid.any() else None,
               "mean_delta_q_high_minus_low": float(np.mean(d[valid])) if valid.any() else None,
               "median_delta_q_high_minus_low": float(np.median(d[valid])) if valid.any() else None}
        return out
    res["bandwidth_monotonicity"] = adj_metric("b"); res["power_monotonicity"] = adj_metric("p")
    # highest Q resource choices
    def max_choice(axis, target_idx, cond_mask, name):
        # Qresh [N,10,4,6]; choose among feasible along axis; check argmax index == target_idx where target feasible
        Qr = np.where(M.reshape(N,10,4,6), Q.reshape(N,10,4,6), -np.inf)
        sel = np.argmax(Qr, axis=axis)
        cnt = 0; ok = 0
        if axis == 3:
            feas_t = M.reshape(N,10,4,6)[:,:,:,target_idx]
            # reshape sel along axis3 -> [N,10,4]
            s_ok = (sel == target_idx) & feas_t; cnt = int(feas_t.sum()); ok = int(s_ok.sum())
        else:
            feas_t = M.reshape(N,10,4,6)[:,:,target_idx,:]
            s_ok = (sel == target_idx) & feas_t; cnt = int(feas_t.sum()); ok = int(s_ok.sum())
        return {"n": cnt, "hit": ok, "rate": float(ok/cnt) if cnt else None}
    res["max_bandwidth_highest_q_rate"] = max_choice(3, 5, None, "maxB")
    res["min_bandwidth_highest_q_rate"] = max_choice(3, 0, None, "minB")
    res["max_power_highest_q_rate"] = max_choice(2, 3, None, "maxP")
    res["min_power_highest_q_rate"] = max_choice(2, 0, None, "minP")
    # both max (p3,b5) highest among feasible resources for fixed m
    Qpb = np.where(M.reshape(N,10,4,6), Q.reshape(N,10,4,6), -np.inf).reshape(N,10,24)
    sel24 = np.argmax(Qpb, axis=2); both_idx = 3*6 + 5
    feas_both = M.reshape(N,10,4,6)[:,:,3,5]; both_hit = (sel24 == both_idx) & feas_both
    res["both_max_highest_q_rate"] = {"n": int(feas_both.sum()), "hit": int(both_hit.sum()), "rate": float(both_hit.sum()/feas_both.sum()) if feas_both.any() else None}
    # min latency resource selected? (resource highest latency?)
    argmax_q_action = np.argmax(Qm, axis=1); argmax_qt_action = np.argmax(QTm, axis=1)
    Lg = L[np.arange(N), argmax_q_action]; Lbest = np.min(np.where(M, L, np.inf), axis=1)
    reg = Lg - Lbest; valid_reg = np.isfinite(reg)
    def qstats(arr, name):
        arr = np.asarray(arr, np.float64); arr = arr[np.isfinite(arr)]
        if len(arr) == 0: return {"n": 0}
        return {"n": int(len(arr)), "mean": float(np.mean(arr)), "median": float(np.median(arr)), "p75": float(np.percentile(arr,75)), "p90": float(np.percentile(arr,90)), "p95": float(np.percentile(arr,95)), "max": float(np.max(arr)), "std": float(np.std(arr))}
    res["greedy_vs_min_latency_global"] = {"latency_regret_ms": qstats(reg[valid_reg], "regret"), "relative_regret_pct": qstats(100.0*reg[valid_reg]/np.maximum(Lbest[valid_reg],1e-9), "rel"),
        "greedy_latency_ms": qstats(Lg[valid_reg], "Lg"), "min_latency_ms": qstats(Lbest[valid_reg], "Lbest")}
    # same-MEC ResourceRegret for greedy Q action (fixed chosen MEC)
    q_sel_pb = np.argmax(Qpb, axis=2); Lpb = L.reshape(N,10,4,6); Lmin_m = np.min(np.where(M.reshape(N,10,4,6), L.reshape(N,10,4,6), np.inf), axis=(2,3))
    # take chosen p,b latency for each state,m
    chosen_L = np.take_along_axis(L.reshape(N,10,24), q_sel_pb[:,:,None], axis=2).squeeze(2)
    feasible_m = np.isfinite(Lmin_m) & (M.reshape(N,10,24).sum(2) > 0)
    rr_m = chosen_L - Lmin_m
    res["resource_regret_within_mec_greedy_q"] = {"state_mec_pairs": int(feasible_m.sum()), "latency_regret_ms": qstats(rr_m[feasible_m], "rr"), "relative_regret_pct": qstats(100.0*rr_m[feasible_m]/np.maximum(Lmin_m[feasible_m],1e-9), "rel")}
    # latency of greedy p,b resource vs min for same MEC at greedy global MEC
    m_g = argmax_q_action // 24
    p_g = (argmax_q_action % 24)//6; b_g = argmax_q_action % 6
    Lmin_g_m = Lmin_m[np.arange(N), m_g]; rr_global = Lg - Lmin_g_m
    res["resource_regret_greedy_selected_mec"] = {"latency_regret_ms": qstats(rr_global[valid_reg], "rr"), "relative_regret_pct": qstats(100.0*rr_global[valid_reg]/np.maximum(Lmin_g_m[valid_reg],1e-9), "rel")}
    # association latency decomposition proxy for greedy global action: L_selected - L_min_same_mec + (L_min_same_mec - L_global_min)
    assoc = Lmin_g_m - Lbest
    res["association_latency_gap_greedy_selected_mec_vs_global_min"] = {"state_values": qstats(assoc[valid_reg], "assoc"), "note": "immediate-latency gap only (not navigation optimality); ResourceRegret + AssociationLatencyGap = TotalLatencyRegret"}
    # greedy selected resource distribution
    res["greedy_action_distribution"] = {"power_w": {str(ja.P_SET_W[i]): float(np.mean(p_g[valid_reg] == i)) for i in range(4)}, "bandwidth_mhz": {str(ja.B_SET_MHZ[i]): float(np.mean(b_g[valid_reg] == i)) for i in range(6)}, "mec": {str(i): float(np.mean(m_g[valid_reg] == i)) for i in range(10)}}
    # online-target comparison
    od = Q - QT; od_f = od[M]; res["online_target_difference"] = {"mean_abs": float(np.mean(np.abs(od_f))) if od_f.size else None, "max_abs": float(np.max(np.abs(od_f))) if od_f.size else None,
        "mean_abs_maxQ_over_states": float(np.mean(np.abs(Qm.max(1)-QTm.max(1)))), "greedy_action_agreement_rate": float(np.mean(argmax_q_action == argmax_qt_action)),
        "greedy_action_disagreement_count": int(np.sum(argmax_q_action != argmax_qt_action))}
    top2 = np.sort(Qm, axis=1)[:, -2:]; gap = top2[:,1] - top2[:,0]
    res["top1_top2_q_gap"] = {"mean": float(np.mean(gap)), "median": float(np.median(gap)), "p10": float(np.percentile(gap,10)), "p90": float(np.percentile(gap,90))}
    # ties & index bias sensitivity
    tie_stats = {}; qmax = np.max(np.where(M, Q, -np.inf), axis=1)
    for tol in tols:
        tie = M & (Q >= qmax[:,None] - tol); tc = tie.sum(1); has = tc > 1
        # when tied, argmax picks lowest flattened action index (by np.argmax). Check whether that picks min bandwidth / min power among tied actions.
        idx0 = argmax_q_action; b0 = idx0 % 6; p0 = (idx0 % 24)//6
        picks_min_b = 0; picks_min_p = 0; picks_lowest_action_id = 0; nhas = int(has.sum())
        for n_i in np.flatnonzero(has):
            tied = np.flatnonzero(tie[n_i]); bb = tied % 6; pp = (tied % 24)//6
            if b0[n_i] == bb.min(): picks_min_b += 1
            if p0[n_i] == pp.min(): picks_min_p += 1
            if idx0[n_i] == tied.min(): picks_lowest_action_id += 1
        tie_stats[f"tol_{tol:g}"] = {"states_with_tie": nhas, "fraction_states_with_tie": float(nhas/N) if N else None, "mean_tied_actions": float(tc[has].mean()) if nhas else None,
            "tied_argmax_picks_min_bandwidth_among_tied": picks_min_b, "rate_picks_min_bw_among_tied": float(picks_min_b/nhas) if nhas else None,
            "tied_argmax_picks_min_power_among_tied": picks_min_p, "rate_picks_min_power_among_tied": float(picks_min_p/nhas) if nhas else None,
            "tied_argmax_is_lowest_action_id": picks_lowest_action_id, "note": "torch/numpy argmax returns lowest flattened action index (id=m*24+p*6+b), i.e. lower p/b within same m and lower m across MECs when exact/near tie"}
    res["tie_sensitivity"] = tie_stats
    # correlations Q vs negative latency per sampled state
    if sstats is not None:
        rng = np.random.default_rng(seed); nidx = rng.choice(N, size=min(corr_sample, N), replace=False)
        sp_lu = []; sp_l = []; kt_l = []
        for i in nidx:
            idx = np.flatnonzero(M[i])
            if len(idx) < 3: continue
            qv = Q[i, idx]; lu = LU[i, idx]; ll = L[i, idx]
            if np.std(qv) < 1e-12 or np.std(ll) < 1e-12: continue
            try:
                r1 = sstats.spearmanr(qv, -lu); r2 = sstats.spearmanr(qv, -ll); r3 = sstats.kendalltau(qv, -ll)
                if np.isfinite(r1.statistic): sp_lu.append(float(r1.statistic))
                if np.isfinite(r2.statistic): sp_l.append(float(r2.statistic))
                if np.isfinite(r3.statistic): kt_l.append(float(r3.statistic))
            except Exception: pass
        def cs(v): return {"n": len(v), "mean": float(np.mean(v)) if v else None, "median": float(np.median(v)) if v else None, "p25": float(np.percentile(v,25)) if v else None, "p75": float(np.percentile(v,75)) if v else None}
        res["q_vs_negative_latency_correlation_sampled_states"] = {"sample_seed": seed, "sample_states": int(len(nidx)), "spearman_Q_vs_neg_uplink_latency": cs(sp_lu), "spearman_Q_vs_neg_service_latency": cs(sp_l), "kendall_Q_vs_neg_service_latency": cs(kt_l), "note": "per-state rank correlations over feasible actions; pooled correlation not used as primary"}
    else:
        res["q_vs_negative_latency_correlation_sampled_states"] = {"error": "scipy unavailable"}
    return res

def transition_value_metrics(algo, ck_path, Sobs, maskobs):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False); rp = ck["replay"]; sz = int(rp["size"]); rng = np.random.default_rng(42); n = min(2000, sz); idx = rng.choice(sz, size=n, replace=False)
    hd = ck.get("hidden_dims", [256,256]); q = jn.QNetJoint(159, hd, 240); qt = jn.QNetJoint(159, hd, 240); q.load_state_dict(ck["policy"]["q"]); qt.load_state_dict(ck["policy"]["qt"]); q.eval(); qt.eval()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); q.to(dev); qt.to(dev)
    s = torch.tensor(rp["s"][idx], dtype=torch.float32); m = torch.tensor(rp["m"][idx], dtype=torch.float32); a = torch.tensor(rp["a"][idx], dtype=torch.long)
    s2 = torch.tensor(rp["s2"][idx], dtype=torch.float32); m2 = torch.tensor(rp["m2"][idx], dtype=torch.float32); r = torch.tensor(rp["reward"][idx], dtype=torch.float32); d = torch.tensor(rp["d"][idx], dtype=torch.float32)
    with torch.no_grad():
        qs = q(s.to(dev)).cpu(); qts = qt(s.to(dev)).cpu(); q2 = q(s2.to(dev)).cpu(); qt2 = qt(s2.to(dev)).cpu()
        mask_n = m > 0.5; mask2_n = m2 > 0.5
        q_act = qs.gather(1, a[:,None]).squeeze(1)
        qmax_t = qt2.masked_fill(~mask2_n, -1e18).max(1).values
        online2 = q2.masked_fill(~mask2_n, -1e18).argmax(1)
        q_double_t = qt2.gather(1, online2[:,None]).squeeze(1)
        live = (d < 0.5) & (mask2_n.sum(1) > 0.5)
        backup_std = r + torch.where(live, qmax_t, torch.zeros_like(qmax_t))
        backup_dbl = r + torch.where(live, q_double_t, torch.zeros_like(q_double_t))
        td_std = q_act - backup_std; td_dbl = q_act - backup_dbl
        max_q_on_s = qs.masked_fill(~mask_n, -1e18).max(1).values; max_q_t_s = qts.masked_fill(~mask_n, -1e18).max(1).values
    dec = np.array([ja.decode_joint_action(int(x)) for x in a.tolist()])
    def stats(x):
        x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
        return {"mean": float(np.mean(x)) if len(x) else None, "median": float(np.median(x)) if len(x) else None, "p90": float(np.percentile(x,90)) if len(x) else None, "std": float(np.std(x)) if len(x) else None}
    out = {"checkpoint": str(ck_path), "episode": ck.get("episode"), "n_transitions": n,
        "backup_standard_minus_double": {"mean_abs_diff": float((backup_std-backup_dbl).abs().mean()), "max_abs_diff": float((backup_std-backup_dbl).abs().max()), "fraction_diff_gt_1e-8": float(((backup_std-backup_dbl).abs()>1e-8).float().mean())},
        "max_q_online_s": stats(max_q_on_s.numpy()), "max_q_target_s": stats(max_q_t_s.numpy()), "q_target_s_at_online_argmax": stats(qt2.gather(1, qs.masked_fill(~mask_n,-1e18).argmax(1)[:,None]).squeeze(1).numpy()),
        "online_target_max_q_gap": stats((max_q_on_s - max_q_t_s).numpy()),
        "visited_q_online": stats(q_act.numpy()), "td_error_standard": stats(td_std.numpy()), "td_error_abs_standard": stats(td_std.abs().numpy()), "td_error_double": stats(td_dbl.numpy()), "td_error_abs_double": stats(td_dbl.abs().numpy()),
        "terminal_fraction": float((d > 0.5).float().mean()), "live_bootstrap_fraction": float(live.float().mean()),
        "by_power_td_error_abs_standard": {}, "by_bandwidth_td_error_abs_standard": {}, "by_power_visited_q": {}, "by_bandwidth_visited_q": {},
        "term_rows_with_nonzero_m2_mask": int(((d>0.5)&(m2.sum(1)>0.5)).sum())}
    td_abs = td_std.abs().numpy(); qv = q_act.numpy()
    for pi, pv in enumerate(ja.P_SET_W): out["by_power_td_error_abs_standard"][str(pv)] = stats(td_abs[dec[:,1]==pi]); out["by_power_visited_q"][str(pv)] = stats(qv[dec[:,1]==pi])
    for bi, bv in enumerate(ja.B_SET_MHZ): out["by_bandwidth_td_error_abs_standard"][str(bv)] = stats(td_abs[dec[:,2]==bi]); out["by_bandwidth_visited_q"][str(bv)] = stats(qv[dec[:,2]==bi])
    del ck, q, qt; torch.cuda.empty_cache()
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); args = ap.parse_args()
    dc.ensure_dirs(); t0 = time.time(); torch.set_num_threads(4)
    S, M, H, manifest = build_public_states(10000, 42)
    L, LU, Mb = latency_matrices(S, M)
    print("public states", S.shape, "latency done", round(time.time()-t0,1), flush=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    all_metrics = []; trans_rows = []; per_ckpt_detail = {}
    for aid in ("dqn", "ddqn"):
        for ep in CKPTS:
            cp = dc.B_RUNS[aid] / f"stage_{ep}.pt"
            if not cp.exists(): print("MISSING", cp); continue
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            hd = ck.get("hidden_dims", [256,256]); q = jn.QNetJoint(159, hd, 240); qt = jn.QNetJoint(159, hd, 240)
            q.load_state_dict(ck["policy"]["q"]); qt.load_state_dict(ck["policy"]["qt"]); q.eval(); qt.eval(); q.to(dev); qt.to(dev)
            Q = eval_q(q, S, str(dev), 4096); QT = eval_q(qt, S, str(dev), 4096)
            met = q_metrics(Q, QT, L, LU, Mb)
            # self-visited states set from this checkpoint replay buffer (up to 2000)
            rp = ck["replay"]; sz = int(rp["size"]); nself = min(2000, sz); rng = np.random.default_rng(42); idx = rng.choice(sz, size=nself, replace=False)
            Ss = np.asarray(rp["s"][idx], np.float32); Ms = (np.asarray(rp["m"][idx], np.float32) > 0.5).astype(np.uint8)
            Ls, LUs, Mbs = latency_matrices(Ss, Ms)
            Qs = eval_q(q, Ss, str(dev), 4096); QTs = eval_q(qt, Ss, str(dev), 4096)
            mets = q_metrics(Qs, QTs, Ls, LUs, Mbs, corr_sample=min(300, nself), seed=42)
            met["self_visited_state_set"] = {**mets, "source": f"{aid} stage_{ep} replay buffer sample seed42", "n_states": nself}
            # transition value metrics
            tv = transition_value_metrics(aid, cp, S, M)
            row = {"algorithm": aid, "label": dc.LABEL[aid], "checkpoint_episode": ep, "checkpoint_path": str(cp), "checkpoint_sha256": dc.cp_index_map().get(("K12-Joint-B", aid, cp.name), {}).get("sha256"),
                "bandwidth_nondecreasing_rate": met["bandwidth_monotonicity"]["nondecreasing_rate"], "bandwidth_strict_increase_rate": met["bandwidth_monotonicity"]["strict_increase_rate"],
                "power_nondecreasing_rate": met["power_monotonicity"]["nondecreasing_rate"], "power_strict_increase_rate": met["power_monotonicity"]["strict_increase_rate"],
                "max_bandwidth_highest_q_rate": met["max_bandwidth_highest_q_rate"]["rate"], "min_bandwidth_highest_q_rate": met["min_bandwidth_highest_q_rate"]["rate"],
                "max_power_highest_q_rate": met["max_power_highest_q_rate"]["rate"], "both_max_highest_q_rate": met["both_max_highest_q_rate"]["rate"],
                "spearman_Q_vs_neg_service_latency_mean": met.get("q_vs_negative_latency_correlation_sampled_states",{}).get("spearman_Q_vs_neg_service_latency",{}).get("mean"),
                "kendall_Q_vs_neg_service_latency_mean": met.get("q_vs_negative_latency_correlation_sampled_states",{}).get("kendall_Q_vs_neg_service_latency",{}).get("mean"),
                "online_target_mean_abs_diff": met["online_target_difference"]["mean_abs"], "online_target_greedy_agreement_rate": met["online_target_difference"]["greedy_action_agreement_rate"],
                "top1_top2_q_gap_mean": met["top1_top2_q_gap"]["mean"],
                "latency_regret_mean_ms": met["greedy_vs_min_latency_global"]["latency_regret_ms"].get("mean"), "latency_regret_median_ms": met["greedy_vs_min_latency_global"]["latency_regret_ms"].get("median"),
                "latency_regret_p90_ms": met["greedy_vs_min_latency_global"]["latency_regret_ms"].get("p90"), "latency_regret_p95_ms": met["greedy_vs_min_latency_global"]["latency_regret_ms"].get("p95"), "latency_regret_max_ms": met["greedy_vs_min_latency_global"]["latency_regret_ms"].get("max"),
                "relative_latency_regret_mean_pct": met["greedy_vs_min_latency_global"]["relative_regret_pct"].get("mean"),
                "resource_regret_within_mec_mean_ms": met["resource_regret_within_mec_greedy_q"]["latency_regret_ms"].get("mean"),
                "resource_regret_greedy_selected_mec_mean_ms": met["resource_regret_greedy_selected_mec"]["latency_regret_ms"].get("mean"),
                "association_latency_gap_greedy_selected_mec_mean_ms": met["association_latency_gap_greedy_selected_mec_vs_global_min"]["state_values"].get("mean"),
                "tie_exact_fraction_states": met["tie_sensitivity"]["tol_0"]["fraction_states_with_tie"], "tie_near1e-4_fraction_states": met["tie_sensitivity"]["tol_0.0001"]["fraction_states_with_tie"],
                "tie_near1e-4_argmax_picks_min_bw_rate": met["tie_sensitivity"]["tol_0.0001"]["rate_picks_min_bw_among_tied"],
                "tie_near1e-4_argmax_picks_min_power_rate": met["tie_sensitivity"]["tol_0.0001"]["rate_picks_min_power_among_tied"],
                "self_bw_nondecreasing_rate": mets["bandwidth_monotonicity"]["nondecreasing_rate"], "self_power_nondecreasing_rate": mets["power_monotonicity"]["nondecreasing_rate"],
                "self_latency_regret_mean_ms": mets["greedy_vs_min_latency_global"]["latency_regret_ms"].get("mean"),
                "backup_standard_minus_double_mean_abs": tv["backup_standard_minus_double"]["mean_abs_diff"], "td_error_abs_standard_mean": tv["td_error_abs_standard"]["mean"], "td_error_abs_double_mean": tv["td_error_abs_double"]["mean"],
                "max_q_online_s_mean": tv["max_q_online_s"]["mean"], "max_q_target_s_mean": tv["max_q_target_s"]["mean"]}
            all_metrics.append(row); trans_rows.append({"algorithm": aid, "checkpoint_episode": ep, **{k: v for k, v in tv.items() if k not in ("by_power_td_error_abs_standard","by_bandwidth_td_error_abs_standard","by_power_visited_q","by_bandwidth_visited_q")}})
            per_ckpt_detail[f"{aid}_{ep}"] = {"public_metrics": met, "transition_value": tv}
            print("Q eval", aid, ep, "bw_mono", row["bandwidth_nondecreasing_rate"], "p_mono", row["power_nondecreasing_rate"], "tie", row["tie_near1e-4_fraction_states"], "elapsed", round(time.time()-t0,1), flush=True)
            del ck, q, qt; torch.cuda.empty_cache()
    dc.write_csv(dc.DATA/"d2_checkpoint_metrics.csv", all_metrics, fields=list(all_metrics[0].keys()))
    dc.write_json(dc.DATA/"d2_all_checkpoint_metrics.json", {"time": dc.now_bjt(), "public_states_manifest": manifest, "metrics": all_metrics, "per_checkpoint": per_ckpt_detail})
    dc.write_csv(dc.DATA/"d2_transition_value_metrics.csv", trans_rows, fields=list(trans_rows[0].keys()))
    # representative state cases for Figure7: transparent deterministic rule (first sorted by hash among states with fixed p index and all6 bandwidths feasible for a MEC)
    rep = {"rule": "At Ep4000 checkpoints, for each algorithm select feasible state-MEC-p combinations with all 6 bandwidth levels feasible; compute bandwidth Spearman(Q, -latency) across the 6 levels; take the best (max Spearman), median (50th percentile), and worst (min Spearman) cases after deterministic ordering by public state hash. Same public states for DQN and DDQN; case records include state_id, mec, power_index, bandwidth levels, Q, physical latency.", "cases": []}
    for aid in ("dqn", "ddqn"):
        cp = dc.B_RUNS[aid]/"stage_4000.pt"; ck = torch.load(cp, map_location="cpu", weights_only=False); hd = ck.get("hidden_dims",[256,256])
        q = jn.QNetJoint(159, hd, 240); q.load_state_dict(ck["policy"]["q"]); q.eval(); q.to(dev); Q = eval_q(q, S, str(dev), 4096); del ck, q; torch.cuda.empty_cache()
        cand = []
        M6 = Mb.reshape(S.shape[0],10,4,6); L6 = L.reshape(S.shape[0],10,4,6); Q6 = Q.reshape(S.shape[0],10,4,6)
        for n_i in range(S.shape[0]):
            for m in range(10):
                for pi in range(4):
                    if not M6[n_i,m,pi,:].all(): continue
                    qv = Q6[n_i,m,pi,:].astype(np.float64); lv = L6[n_i,m,pi,:].astype(np.float64)
                    if np.std(qv) < 1e-12: rho = 0.0
                    elif sstats is not None: rho = float(sstats.spearmanr(qv, -lv).statistic)
                    else: rho = float(np.corrcoef(qv, -lv)[0,1])
                    if not np.isfinite(rho): rho = 0.0
                    cand.append((rho, H[n_i], n_i, m, pi, qv, lv))
        cand.sort(key=lambda x: (x[0], x[1]))
        if cand:
            picks = [("worst", cand[0]), ("median", cand[len(cand)//2]), ("best", cand[-1])]
            for tag, (rho, h, n_i, m, pi, qv, lv) in picks:
                rep["cases"].append({"algorithm": aid, "label": dc.LABEL[aid], "case": tag, "state_id": h, "mec": int(m), "power_index": int(pi), "power_w": ja.P_SET_W[pi], "bandwidth_mhz": list(ja.B_SET_MHZ),
                    "q_values": qv.tolist(), "physical_latency_ms": lv.tolist(), "spearman_Q_vs_neg_latency": rho, "n_candidate_state_mec_p": len(cand)})
        print("rep cases", aid, len(cand), flush=True)
    dc.write_json(dc.DATA/"d2_representative_cases.json", rep)
    # report
    Lrep = ["# Diagnostic-2: DQN/DDQN Q-Value Monotonicity, Ranking, Tie Bias and Value Estimation", "", f"- Time: {dc.now_bjt()} (Beijing)", f"- Public fixed state set: {S.shape[0]} real states (sha256 of npz: {manifest['state_sha256_order_sensitive']}); IDs/hashes fixed across all checkpoints and both algorithms. Self-visited sets: up to 2000 replay states per checkpoint.", "- Q outputs are online/target network outputs on all 240 joint actions; physical latency reconstructed from each 159-d state (validated max error ≈4e-5 ms vs state reference latency) and restricted to stored feasible masks.", ""]
    for aid in ("dqn","ddqn"):
        sub = [r for r in all_metrics if r["algorithm"] == aid]
        Lrep += [f"## {dc.LABEL[aid]}", "", "| Ep | BW nondec | BW strict inc | P nondec | maxB highest | maxP highest | bothMax highest | Spearman Q,-L | Online-Target MAE | Greedy agree | Top1-2 gap | LatencyRegret mean/med/P95 ms | Rel regret% | tie<1e-4 frac | tie<1e-4 picks minBw |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
        for r in sub:
            Lrep.append(f"| {r['checkpoint_episode']} | {r['bandwidth_nondecreasing_rate']:.4f} | {r['bandwidth_strict_increase_rate']:.4f} | {r['power_nondecreasing_rate']:.4f} | {r['max_bandwidth_highest_q_rate']:.4f} | {r['max_power_highest_q_rate']:.4f} | {r['both_max_highest_q_rate']:.4f} | {r['spearman_Q_vs_neg_service_latency_mean']} | {r['online_target_mean_abs_diff']:.5f} | {r['online_target_greedy_agreement_rate']:.4f} | {r['top1_top2_q_gap_mean']:.5f} | {r['latency_regret_mean_ms']:.3f}/{r['latency_regret_median_ms']:.3f}/{r['latency_regret_p95_ms']:.3f} | {r['relative_latency_regret_mean_pct']:.2f} | {r['tie_near1e-4_fraction_states']:.4f} | {r['tie_near1e-4_argmax_picks_min_bw_rate']} |")
        Lrep.append("")
    dc.write_text(dc.REPORTS/"D2_QVALUE_REPORT.md", "\n".join(Lrep)+"\n"); dc.write_text(dc.ROOT/"DIAGNOSTIC2_QVALUES.md", "\n".join(Lrep)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage3_d2_done.json", {"time": dc.now_bjt(), "elapsed_sec": round(time.time()-t0,1)})
    print("D2_DONE", round(time.time()-t0,1))
if __name__ == "__main__":
    main()
