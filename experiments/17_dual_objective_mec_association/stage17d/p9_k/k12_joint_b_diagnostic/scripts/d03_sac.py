#!/usr/bin/env python3
"""Diagnostic-3: SAC hybrid action/entropy/temperature, probability-density coordinate audit, random-vs-deterministic actions."""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_nets as jn
import j_train as jt
import j_action as ja
from comm17 import NOISE_PSD_DBM_HZ, NOISE_FIGURE_DB

CKPTS = [500,1000,1500,2000,2500,3000,3500,4000]

def lat_service_vec(g, inf, P, B):
    noise = 10.0 ** (((NOISE_PSD_DBM_HZ + 10.0*np.log10(np.maximum(B,1e-30)) + NOISE_FIGURE_DB) - 30.0) / 10.0)
    snr = P * g / np.maximum(noise, 1e-18)
    rate = np.maximum(B * np.log2(1.0 + np.maximum(snr, 0.0)), 1e-15)
    up = dc.PAYLOAD_BITS / rate * 1000.0
    L = dc.D_UAV_MS + up + inf + dc.EXTRA_UAV_MS
    energy = dc.HOVER_POWER_W*(L/1000.0) + dc.P_ENC_W*(dc.D_UAV_MS/1000.0) + P*(up/1000.0) + dc.EXTRA_ENERGY_J
    return up, L, energy

def recover_g_inf_vec(S):
    s = np.asarray(S, np.float64); Lref = s[:,77:87]*400.0
    inf = np.stack([s[:,8+7*i]*25.0 for i in range(10)], axis=1)
    up_ref = Lref - dc.D_UAV_MS - inf - dc.EXTRA_UAV_MS
    valid = (up_ref > 1e-9) & (Lref < 399.999)
    rate_ref = dc.PAYLOAD_BITS / (np.maximum(up_ref, 1e-12)/1000.0)
    snr_ref = np.power(2.0, np.minimum(rate_ref/5e6, 60.0)) - 1.0
    g = np.where(valid, np.maximum(snr_ref, 0.0)*dc._ref_noise()/0.1, 0.0)
    inf = np.where(valid, inf, 0.0)
    return g, inf, valid

def analyze_updates(run_dir, label):
    upd = dc.load_updates(run_dir); n = len(upd)
    if n == 0: return {"label": label, "n_updates": 0}
    def arr(k): return np.array([float(u.get(k)) if u.get(k) is not None else np.nan for u in upd], np.float64)
    ep_arr = np.array([int(u.get("episode", 0)) for u in upd]); alpha = arr("alpha"); ap = arr("alpha_max"); amin = arr("alpha_min"); ent = arr("entropy"); tm = arr("mec_entropy"); tp = arr("power_entropy"); tb = arr("bandwidth_entropy"); tgt = arr("sac_target_entropy"); gap = arr("entropy_gap"); bonus = arr("mean_entropy_bonus"); la = arr("loss_alpha"); lp = arr("loss_pi"); lq = arr("loss_q"); q1 = arr("mean_q1"); q2 = arr("mean_q2"); bt = arr("mean_bellman_target"); td = arr("critic_td_error"); qv = arr("q_value"); amp = arr("actor_max_prob"); clampH = np.array([bool(u.get("alpha_clamp_high")) for u in upd]); clampL = np.array([bool(u.get("alpha_clamp_low")) for u in upd]); bound = np.array([bool(u.get("alpha_bound_hit")) for u in upd])
    amax = float(np.nanmax(ap)) if np.isfinite(ap).any() else 0.001; aminv = float(np.nanmin(amin)) if np.isfinite(amin).any() else 1e-5
    high_thr = 0.999 * amax
    is_high = np.isfinite(alpha) & (alpha >= high_thr)
    first_high_idx = int(np.argmax(is_high)) if is_high.any() else None
    first_high_ep = int(ep_arr[first_high_idx]) if first_high_idx is not None else None
    first_clamp_high_idx = int(np.argmax(clampH)) if clampH.any() else None
    first_clamp_high_ep = int(ep_arr[first_clamp_high_idx]) if first_clamp_high_idx is not None else None
    # longest consecutive high run (by update index) and episode-level run
    longest = 0; cur = 0; start_idx = None; best_start = None; best_end = None
    for i, v in enumerate(is_high):
        if v:
            if cur == 0: start_idx = i
            cur += 1
            if cur > longest: longest = cur; best_start = start_idx; best_end = i
        else: cur = 0
    # fraction high after first high; and sustained last region
    frac_high_after = float(is_high[first_high_idx:].mean()) if first_high_idx is not None else None
    last_high = np.flatnonzero(is_high); last_high_ep = int(ep_arr[last_high[-1]]) if len(last_high) else None
    # first episode after which >=95% subsequent updates are high
    sustain_ep = None
    if first_high_idx is not None:
        for i in range(first_high_idx, n):
            if is_high[i:].mean() >= 0.95: sustain_ep = int(ep_arr[i]); break
    frac_clamp_high = float(clampH.mean()); frac_clamp_low = float(clampL.mean()); frac_bound_hit = float(bound.mean())
    def ms(x):
        x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
        return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else None, "std": float(np.std(x)) if len(x) else None, "min": float(np.min(x)) if len(x) else None, "max": float(np.max(x)) if len(x) else None, "median": float(np.median(x)) if len(x) else None, "first": float(x[0]) if len(x) else None, "last": float(x[-1]) if len(x) else None}
    q12diff = q1 - q2
    # by episode windows / 500 blocks
    blocks = {}
    for s in range(500, 4001, 500):
        m = (ep_arr > s-500) & (ep_arr <= s)
        if not m.any(): continue
        blocks[f"{s-500+1}-{s}"] = {"updates": int(m.sum()), "alpha_mean": float(np.nanmean(alpha[m])), "alpha_min": float(np.nanmin(alpha[m])), "alpha_max": float(np.nanmax(alpha[m])), "clamp_high_frac": float(clampH[m].mean()), "clamp_low_frac": float(clampL[m].mean()), "entropy_mean": float(np.nanmean(ent[m])), "target_entropy_mean": float(np.nanmean(tgt[m])), "entropy_gap_mean": float(np.nanmean(gap[m])), "mec_entropy_mean": float(np.nanmean(tm[m])), "power_entropy_mean": float(np.nanmean(tp[m])), "bandwidth_entropy_mean": float(np.nanmean(tb[m])), "loss_alpha_mean": float(np.nanmean(la[m])), "loss_pi_mean": float(np.nanmean(lp[m])), "loss_q_mean": float(np.nanmean(lq[m])), "mean_q1_mean": float(np.nanmean(q1[m])), "mean_q2_mean": float(np.nanmean(q2[m])), "bellman_target_mean": float(np.nanmean(bt[m])), "critic_td_error_mean": float(np.nanmean(td[m])), "q_value_mean": float(np.nanmean(qv[m])), "actor_max_prob_mean": float(np.nanmean(amp[m])), "entropy_bonus_mean": float(np.nanmean(bonus[m]))}
    res = {"label": label, "run_dir": str(run_dir), "n_updates": n, "first_episode_update": int(ep_arr[0]), "last_episode_update": int(ep_arr[-1]),
        "alpha_initial": float(alpha[0]), "alpha_min_observed": float(np.nanmin(alpha)), "alpha_max_observed": float(np.nanmax(alpha)), "alpha_final": float(alpha[-1]),
        "alpha_config_min": aminv, "alpha_config_max": amax,
        "clamp_high_count": int(clampH.sum()), "clamp_high_fraction": frac_clamp_high, "clamp_low_count": int(clampL.sum()), "clamp_low_fraction": frac_clamp_low, "bound_hit_fraction": frac_bound_hit,
        "first_high_alpha_threshold_0.999max_update_index": first_high_idx, "first_high_alpha_episode": first_high_ep,
        "first_clamp_high_update_index": first_clamp_high_idx, "first_clamp_high_episode": first_clamp_high_ep,
        "fraction_updates_high_alpha_after_first_high": frac_high_after, "last_high_alpha_episode": last_high_ep,
        "longest_consecutive_high_alpha_updates": int(longest), "longest_consecutive_high_alpha_start_update": int(best_start) if best_start is not None else None,
        "longest_consecutive_high_alpha_start_episode": int(ep_arr[best_start]) if best_start is not None else None,
        "longest_consecutive_high_alpha_end_episode": int(ep_arr[best_end]) if best_end is not None else None,
        "first_episode_after_which_ge95pct_updates_high_alpha": sustain_ep,
        "entropy": ms(ent), "mec_entropy": ms(tm), "power_entropy": ms(tp), "bandwidth_entropy": ms(tb), "target_entropy": ms(tgt), "entropy_gap": ms(gap),
        "entropy_bonus": ms(bonus), "loss_alpha": ms(la), "loss_pi": ms(lp), "loss_q": ms(lq), "mean_q1": ms(q1), "mean_q2": ms(q2), "q1_minus_q2_abs_mean": float(np.nanmean(np.abs(q12diff))), "q1_minus_q2_mean": float(np.nanmean(q12diff)), "bellman_target": ms(bt), "critic_td_error": ms(td), "q_value": ms(qv), "actor_max_prob": ms(amp),
        "temperature_gradient_sign_positive_fraction": float(np.mean(ent - tgt > 0)), "temperature_gradient_sign_negative_fraction": float(np.mean(ent - tgt < 0)),
        "blocks_500": blocks, "response_to_original_hypothesis_note": "alpha_high_start_episode and clamp fractions computed from actual updates.jsonl; hypothesis Ep1331 region checked against data only, no preset conclusion"}
    return res

def density_audit(device="cuda:0", n=2000):
    ck = torch.load(dc.B_RUNS["sac"]/"stage_4000.pt", map_location="cpu", weights_only=False); cfg = json.loads((dc.B_RUNS["sac"]/"effective_config.json").read_text())
    hd = ck.get("hidden_dims",[256,256]); ac = jn.JointActorCritic(159, hd, n_mec=10, stochastic=True, with_value=False); q1 = jn.JointCritic(159, hd, n_mec=10); q2 = jn.JointCritic(159, hd, n_mec=10)
    ac.load_state_dict(ck["policy"]["ac"]); q1.load_state_dict(ck["policy"]["q1"]); q2.load_state_dict(ck["policy"]["q2"]); ac.eval(); q1.eval(); q2.eval(); dev=torch.device(device if torch.cuda.is_available() else "cpu"); ac.to(dev); q1.to(dev); q2.to(dev)
    rp = ck["replay"]; sz = int(rp["size"]); rng = np.random.default_rng(42); idx = rng.choice(sz, size=min(n,sz), replace=False)
    S = torch.tensor(rp["s"][idx], dtype=torch.float32, device=dev); mask = torch.tensor(rp["mask"][idx], dtype=torch.float32, device=dev)
    mec = torch.tensor(rp["mec"][idx], dtype=torch.long, device=dev); up = torch.tensor(rp["up"][idx], dtype=torch.float32, device=dev); ub = torch.tensor(rp["ub"][idx], dtype=torch.float32, device=dev)
    plo = torch.tensor(rp["p_lo"][idx], dtype=torch.float32, device=dev); blo = torch.tensor(rp["b_lo"][idx], dtype=torch.float32, device=dev)
    pn = torch.tensor(rp["pn"][idx], dtype=torch.float32, device=dev); bn = torch.tensor(rp["bn"][idx], dtype=torch.float32, device=dev)
    with torch.no_grad():
        out = ac(S); p = jn.masked_softmax(out["logits"], mask); mu_p=out["mu_p"]; ls_p=out["logstd_p"]; mu_b=out["mu_b"]; ls_b=out["logstd_b"]
        lp_m = torch.log(p.gather(1, mec[:,None]).squeeze(1)+1e-12)
        upc = torch.clamp(up, -1+1e-6, 1-1e-6); ubc = torch.clamp(ub, -1+1e-6, 1-1e-6)
        zp = torch.atanh(upc); zb = torch.atanh(ubc)
        gzp = jn.gaussian_logprob(zp, mu_p, ls_p) - jn.tanh_log_det_jac(up) ; gzb = jn.gaussian_logprob(zb, mu_b, ls_b) - jn.tanh_log_det_jac(ub)
        p_lo_sel = plo.gather(1, mec[:,None]).squeeze(1); b_lo_sel = blo.gather(1, mec[:,None]).squeeze(1)
        sp = torch.clamp(0.5*(ja.P_MAX_W - p_lo_sel), min=1e-12); sb = torch.clamp(0.5*(ja.B_MAX_HZ - b_lo_sel), min=1e-12)
        # Case A formal physical W, Hz
        logq_A = gzp + gzb - torch.log(sp) - torch.log(sb); logp_A = lp_m + logq_A
        # Case B bandwidth density expressed in MHz, physical W; density transform +log(1e6)
        logq_B = logq_A + math.log(1e6); logp_B = lp_m + logq_B
        # Case C normalized [-1,1] without physical affine scale terms
        logq_C = gzp + gzb; logp_C = lp_m + logq_C
        # entropy proxies as in formal SAC update
        ent_m = -(p*torch.log(p+1e-12)).sum(1)
        ent_p = jn.continuous_entropy_proxy(torch.tanh(mu_p), ls_p); ent_b = jn.continuous_entropy_proxy(torch.tanh(mu_b), ls_b)
        ent_proxy = ent_m + ent_p + ent_b
        k = mask.sum(1); h_target = float(cfg.get("sac_eta",0.5)) * (torch.log(k.clamp(min=1.0)) + 2.0*math.log(2.0))
        # physical coordinate entropy proxy: add log affine scales (for selected MEC)
        ent_phys_sel = ent_proxy + torch.log(sp) + torch.log(sb)
        # strict physical target with matching scales
        h_target_phys_sel = h_target + torch.log(sp) + torch.log(sb)
        # scale bias across all feasible MEC per state
        sp_all = torch.clamp(0.5*(ja.P_MAX_W - plo), min=1e-12); sb_all = torch.clamp(0.5*(ja.B_MAX_HZ - blo), min=1e-12)
        scale_bias_all = -torch.log(sp_all) - torch.log(sb_all)  # [n,10]
        feas = mask > 0.5
        sb_vals = scale_bias_all[feas]
        # MEC-dependent scale bias spread per state among feasible MECs
        spread = []
        for i in range(S.shape[0]):
            vv = scale_bias_all[i][feas[i]]
            if vv.numel() > 1: spread.append(float(vv.max()-vv.min()))
        # actor objective comparison on actual replay actions using online critics q1/q2
        act_vec = jn.make_action_vector_onehot(mec, pn, bn)
        qv1 = q1(S, act_vec); qv2 = q2(S, act_vec); qmin = torch.minimum(qv1, qv2)
        alpha = math.exp(float(ck["policy"]["log_alpha"].item())); # use checkpoint alpha actual
        log_alpha_t = ck["policy"]["log_alpha"].float().to(dev)
        # formal actor loss terms: E_p[alpha log pi - Q] approximated on stored actions (behavior sample); compare coordinate cases with identical actions
        objA = (alpha*logp_A - qmin).mean(); objB = (alpha*logp_B - qmin).mean(); objC = (alpha*logp_C - qmin).mean()
        # temperature loss & gradient for formal proxy target and strict physical target
        loss_alpha_proxy = (log_alpha_t * (ent_proxy - h_target)).mean(); grad_proxy = (ent_proxy - h_target).mean()
        loss_alpha_phys = (log_alpha_t * (ent_phys_sel - h_target_phys_sel)).mean(); grad_phys = (ent_phys_sel - h_target_phys_sel).mean()
        # Bellman target effect: V = Q - alpha*logq (for selected action in target)
        v_shift_B_vs_A = float((alpha*(logq_B - logq_A)).mean()); v_shift_C_vs_A = float((alpha*(logq_C - logq_A)).mean())
        def st(x):
            x = torch.as_tensor(x, dtype=torch.float64); return {"mean": float(x.mean()), "std": float(x.std(unbiased=False)) if x.numel()>1 else 0.0, "min": float(x.min()), "max": float(x.max()), "median": float(torch.median(x))}
    outd = {"time": dc.now_bjt(), "checkpoint": str(dc.B_RUNS["sac"]/"stage_4000.pt"), "n_transitions": int(len(idx)), "alpha_checkpoint": float(alpha),
        "log_prob_cases": {"CaseA_physical_W_Hz": st(logp_A.cpu()), "CaseB_physical_W_MHz": st(logp_B.cpu()), "CaseC_normalized_no_affine_scale": st(logp_C.cpu()),
                           "delta_B_minus_A_mean": float((logp_B-logp_A).mean()), "expected_constant_log1e6": math.log(1e6),
                           "delta_C_minus_A_mean": float((logp_C-logp_A).mean()), "delta_C_minus_A_std": float((logp_C-logp_A).std(unbiased=False))},
        "continuous_density_components": {"gzp_mean": float(gzp.mean()), "gzb_mean": float(gzb.mean()), "neg_log_sp_mean": float((-torch.log(sp)).mean()), "neg_log_sb_mean": float((-torch.log(sb)).mean()), "minus_log_sp_minus_log_sb_scale_bias_selected": st((-torch.log(sp)-torch.log(sb)).cpu())},
        "scale_bias_across_all_feasible_mec": {"mean": float(sb_vals.mean()), "std": float(sb_vals.std(unbiased=False)) if sb_vals.numel()>1 else 0.0, "min": float(sb_vals.min()), "max": float(sb_vals.max()), "mean_within_state_range_max_minus_min": float(np.mean(spread)) if spread else 0.0, "note": "-log(sp_m)-log(sb_m) varies by MEC/state conditional feasible bounds; differs from constant unit shift"},
        "entropy": {"formal_proxy_entropy": st(ent_proxy.cpu()), "entropy_components": {"mec": float(ent_m.mean()), "power_proxy": float(ent_p.mean()), "bandwidth_proxy": float(ent_b.mean())},
                    "formal_target_entropy": st(h_target.cpu()), "formal_entropy_gap": st((ent_proxy-h_target).cpu()),
                    "physical_entropy_proxy_with_log_scales_selected_mec": st(ent_phys_sel.cpu()), "strict_physical_target_with_log_scales_selected_mec": st(h_target_phys_sel.cpu()), "physical_entropy_gap_selected_mec": st((ent_phys_sel-h_target_phys_sel).cpu()),
                    "log_scale_gap_physical_minus_formal_mean": float((ent_phys_sel-ent_proxy).mean())},
        "actor_objective_cases_on_stored_actions": {"objective_A_formal": float(objA), "objective_B_MHz": float(objB), "objective_C_normalized": float(objC), "diff_B_minus_A": float(objB-objA), "diff_C_minus_A": float(objC-objA)},
        "temperature_loss": {"loss_alpha_formal_proxy": float(loss_alpha_proxy), "grad_log_alpha_formal_proxy_mean": float(grad_proxy), "grad_sign_formal": ("increase_alpha" if float(grad_proxy)<0 else "decrease_alpha"),
                             "loss_alpha_physical_consistent": float(loss_alpha_phys), "grad_log_alpha_physical_consistent_mean": float(grad_phys), "grad_sign_physical": ("increase_alpha" if float(grad_phys)<0 else "decrease_alpha")},
        "bellman_target_value_shifts": {"alpha_times_log1e6_MHz_case_B": v_shift_B_vs_A, "alpha_times_neg_log_sc_Hz_case_C_vs_A_mean": v_shift_C_vs_A,
                                        "note": "Case B changes differential density by a constant log(1e6) for all actions: actor gradient unaffected but Q/V targets shift by alpha*log(1e6); Case C removes state/MEC-dependent affine scale terms; exact density transformation proof: q_PB(P,B)=q_U(u)/|dP/du dB/du| = q_U/(sp*sb), so logq_physical=logq_U-logsp-logsb."},
        "joint_entropy_vs_target_note": "formal entropy proxy = H(mec)+continuous_entropy_proxy(tanh(mu),logstd); physical coordinate entropy adds log(sp)+log(sb) per MEC; formal target eta*(log K+2log2) lacks these MEC/state-dependent scales, so coordinate definitions are not matched."}
    del ck, ac, q1, q2; torch.cuda.empty_cache(); return outd

def random_deterministic_audit(device="cuda:0", per_ckpt=2000, K=64, seed=42):
    torch.set_num_threads(4); rng = np.random.default_rng(seed); dev = torch.device(device if torch.cuda.is_available() else "cpu")
    rows=[]; detail={}
    for ep in CKPTS:
        cp = dc.B_RUNS["sac"]/f"stage_{ep}.pt"; ck = torch.load(cp, map_location="cpu", weights_only=False); hd=ck.get("hidden_dims",[256,256])
        ac=jn.JointActorCritic(159,hd,n_mec=10,stochastic=True,with_value=False); q1=jn.JointCritic(159,hd,n_mec=10); q2=jn.JointCritic(159,hd,n_mec=10)
        ac.load_state_dict(ck["policy"]["ac"]); q1.load_state_dict(ck["policy"]["q1"]); q2.load_state_dict(ck["policy"]["q2"]); ac.eval(); q1.eval(); q2.eval(); ac.to(dev); q1.to(dev); q2.to(dev)
        rp=ck["replay"]; sz=int(rp["size"]); n=min(per_ckpt,sz); idx=rng.choice(sz,size=n,replace=False)
        S_np=np.asarray(rp["s"][idx],np.float32); mask_np=np.asarray(rp["mask"][idx],np.float32); plo_np=np.asarray(rp["p_lo"][idx],np.float32); blo_np=np.asarray(rp["b_lo"][idx],np.float32)
        S=torch.tensor(S_np,dtype=torch.float32,device=dev); mask=torch.tensor(mask_np,dtype=torch.float32,device=dev); plo=torch.tensor(plo_np,dtype=torch.float32,device=dev); blo=torch.tensor(blo_np,dtype=torch.float32,device=dev)
        g_np, inf_np, valid_np = recover_g_inf_vec(S_np)
        with torch.no_grad():
            out=ac(S); p=jn.masked_softmax(out["logits"],mask); p_np=p.cpu().numpy(); mu_p=out["mu_p"].cpu().numpy(); mu_b=out["mu_b"].cpu().numpy(); ls_p=out["logstd_p"].cpu().numpy(); ls_b=out["logstd_b"].cpu().numpy()
        det_m = np.argmax(p_np,axis=1)
        # stochastic samples [n,K]
        mec_s = np.stack([rng.choice(10,size=K,p=p_np[i]/max(p_np[i].sum(),1e-12)) for i in range(n)],axis=0)
        zp = mu_p[:,None] + np.exp(ls_p)[:,None]*rng.standard_normal((n,K)); zb = mu_b[:,None] + np.exp(ls_b)[:,None]*rng.standard_normal((n,K))
        up_s = np.tanh(zp); ub_s = np.tanh(zb)
        up_det = np.tanh(mu_p); ub_det = np.tanh(mu_b)
        def phys_from_u(mec_idx, up_arr, ub_arr):
            if up_arr.ndim == 2:
                mi = np.asarray(mec_idx)
                mc = np.broadcast_to(mi[:,None], up_arr.shape).astype(np.int64) if mi.ndim == 1 else mi.astype(np.int64)
                ps = plo_np[np.arange(n)[:,None], mc]; bs = blo_np[np.arange(n)[:,None], mc]
            else:
                mc = np.asarray(mec_idx, np.int64) if not np.isscalar(mec_idx) else np.full(n, int(mec_idx), np.int64)
                ps = plo_np[np.arange(n), mc]; bs = blo_np[np.arange(n), mc]
            P = ps + 0.5*(np.clip(up_arr,-1,1)+1)*(ja.P_MAX_W-ps); B = bs + 0.5*(np.clip(ub_arr,-1,1)+1)*(ja.B_MAX_HZ-bs)
            return P,B,mc
        def eval_variant(name, P, B, mc, compute_q=True):
            Mc = np.asarray(mc); gsel = g_np[np.arange(n)[:,None] if np.ndim(P)==2 else np.arange(n), Mc]
            infsel = inf_np[np.arange(n)[:,None] if np.ndim(P)==2 else np.arange(n), Mc]
            up_ms,L,E = lat_service_vec(gsel, infsel, P, B)
            rem = np.asarray(S_np[:,76],np.float64)*1e5
            if np.ndim(rem)==1 and np.ndim(L)==2: rem = rem[:,None]
            feas = (gsel > 0) & (L <= 400.0+1e-6) & (E <= rem*(1+1e-9)+1e-9)
            satP = (P >= 0.95*ja.P_MAX_W); satB = (B >= 0.95*ja.B_MAX_HZ)
            stats={"variant":name,"n_actions":int(np.size(P)),"mean_power_w":float(np.mean(P)),"mean_bandwidth_mhz":float(np.mean(B)/1e6),
                "std_power_w":float(np.std(P)),"std_bandwidth_mhz":float(np.std(B)/1e6),
                "power_sat95_rate":float(np.mean(satP)),"bandwidth_sat95_rate":float(np.mean(satB)),"joint_sat95_rate":float(np.mean(satP & satB)),
                "mean_uplink_latency_ms":float(np.nanmean(up_ms)),"mean_service_latency_ms":float(np.nanmean(L)),"physical_feasible_rate":float(np.mean(feas)),
                "mean_total_energy_j":float(np.nanmean(E))}
            if compute_q:
                Pflat=np.asarray(P,np.float64).reshape(-1); Bflat=np.asarray(B,np.float64).reshape(-1); mflat=np.asarray(Mc).reshape(-1)
                pn=(Pflat-ja.P_MIN_W)/(ja.P_MAX_W-ja.P_MIN_W); bn=(Bflat-ja.B_MIN_HZ)/(ja.B_MAX_HZ-ja.B_MIN_HZ)
                qv_all=[]
                with torch.no_grad():
                    for i in range(0,len(Pflat),8192):
                        sl=slice(i,i+8192); act_vec=jn.make_action_vector_onehot(torch.tensor(mflat[sl],device=dev),torch.tensor(pn[sl],dtype=torch.float32,device=dev),torch.tensor(bn[sl],dtype=torch.float32,device=dev))
                        reps=len(mflat[sl])
                        st_idx=np.repeat(np.arange(n),K)[sl] if np.ndim(P)==2 else np.arange(len(Pflat))[sl]
                        qv=torch.minimum(q1(S[st_idx],act_vec),q2(S[st_idx],act_vec)).cpu().numpy(); qv_all.append(qv)
                qv_all=np.concatenate(qv_all); stats["mean_critic_qmin"]=float(np.mean(qv_all)); stats["std_critic_qmin"]=float(np.std(qv_all))
            return stats
        variants={}
        P,B,mc=phys_from_u(mec_s,up_s,ub_s); variants["A_random_MEC_random_resource"]=eval_variant("A_random_MEC_random_resource",P,B,mc)
        P,B,mc=phys_from_u(det_m,up_det,ub_det); variants["B_deterministic_MEC_gaussian_mean_resource"]=eval_variant("B_deterministic_MEC_gaussian_mean_resource",P,B,mc)
        P,B,mc=phys_from_u(mec_s,np.repeat(up_det[:,None],K,axis=1),np.repeat(ub_det[:,None],K,axis=1)); variants["C_sampled_MEC_deterministic_mean_resource"]=eval_variant("C_sampled_MEC_deterministic_mean_resource",P,B,mc)
        P,B,mc=phys_from_u(np.repeat(det_m[:,None],K,axis=1),up_s,ub_s); variants["D_deterministic_MEC_random_resource"]=eval_variant("D_deterministic_MEC_random_resource",P,B,mc)
        # E deterministic MEC with feasible lowest immediate latency resource: conditional rectangle corner Pmax,Bmax
        P,B,mc=phys_from_u(det_m,np.ones((n,K)),np.ones((n,K))); variants["E_deterministic_MEC_min_latency_feasible_resource"]=eval_variant("E_deterministic_MEC_min_latency_feasible_resource",P,B,mc)
        # resource latency loss relative to E for same MEC (A,C,D compare E per state)
        L_E = None
        detail[str(ep)] = variants; rows.append({"checkpoint_episode":ep,"checkpoint_path":str(cp),**{f"{k}__{kk}":vv for k,v in variants.items() for kk,vv in v.items() if kk!="variant"}})
        print("SAC action audit",ep,round(time.time(),1),flush=True)
        del ck,ac,q1,q2; torch.cuda.empty_cache()
    dc.write_csv(dc.DATA/"d3_random_vs_deterministic_actions.csv", rows, fields=list(rows[0].keys()))
    # reshape summary
    out={"time":dc.now_bjt(),"seed":seed,"stochastic_samples_per_state":K,"states_per_checkpoint":per_ckpt,"variants_definitions":{
      "A":"current stochastic MEC + stochastic Gaussian resource sample",
      "B":"deterministic MEC argmax + Gaussian mean resource tanh(mu)",
      "C":"stochastic sampled MEC (from A) + deterministic Gaussian mean resource",
      "D":"deterministic MEC argmax + stochastic resource Gaussian sample",
      "E":"deterministic MEC argmax + lowest-immediate-latency feasible resource in same conditional rectangle (Pmax,Bmax); since latency strictly decreases with P/B and feasible rectangle upward-closed, optimum at upper corner"},
      "by_checkpoint":detail,"rows":rows}
    dc.write_json(dc.DATA/"d3_random_vs_deterministic_actions.json", out); return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--device",default="cuda:0"); ap.add_argument("--skip-actions",action="store_true"); args=ap.parse_args()
    dc.ensure_dirs(); t0=time.time()
    upd_b=analyze_updates(dc.B_RUNS["sac"],"K12-Joint-B SAC-Original"); upd_a=analyze_updates(dc.A_RUNS["sac"],"K12-Joint-A SAC-S3")
    dens=density_audit(args.device)
    dc.write_json(dc.DATA/"d3_temperature_entropy_updates_B.json", upd_b); dc.write_json(dc.DATA/"d3_temperature_entropy_updates_A_control.json", upd_a); dc.write_json(dc.DATA/"d3_probability_density_audit.json", dens)
    act = None if args.skip_actions else random_deterministic_audit(args.device)
    # CSV of update blocks for plots
    brows=[]
    for label, upd in (("K12-Joint-B SAC-Original",upd_b),("K12-Joint-A SAC-S3",upd_a)):
        for k,v in upd.get("blocks_500",{}).items(): brows.append({"label":label,"window":k,**v})
    if brows: dc.write_csv(dc.DATA/"d3_sac_temperature_blocks500.csv", brows, fields=list(brows[0].keys()))
    L=["# Diagnostic-3: SAC Hybrid Action, Entropy/Temperature Mechanism and Probability-Density Audit", "", f"- Time: {dc.now_bjt()} (Beijing)", "- Sources: K12-B SAC-Original updates.jsonl (71,998 updates), checkpoint Ep500–4000 replay/policy/critics read-only; K12-A SAC-S3 control updates/history.", ""]
    for upd in (upd_b, upd_a):
        L += [f"## {upd['label']} temperature/entropy", "",
              f"- updates={upd['n_updates']}; alpha initial={upd['alpha_initial']:.6g}, min={upd['alpha_min_observed']:.6g}, max={upd['alpha_max_observed']:.6g}, final={upd['alpha_final']:.6g}; config bounds [{upd['alpha_config_min']:.6g},{upd['alpha_config_max']:.6g}].",
              f"- clamp_high={upd['clamp_high_count']}/{upd['n_updates']} ({upd['clamp_high_fraction']*100:.2f}%), clamp_low={upd['clamp_low_count']} ({upd['clamp_low_fraction']*100:.2f}%); first high-alpha (>=0.999 max) episode={upd['first_high_alpha_episode']}, first clamp_high episode={upd['first_clamp_high_episode']}, longest consecutive high-alpha updates={upd['longest_consecutive_high_alpha_updates']} (ep {upd['longest_consecutive_high_alpha_start_episode']}–{upd['longest_consecutive_high_alpha_end_episode']}), fraction high after first high={upd['fraction_updates_high_alpha_after_first_high']}, first episode after which >=95% updates high={upd['first_episode_after_which_ge95pct_updates_high_alpha']}.",
              f"- entropy mean={upd['entropy']['mean']:.4f} (first={upd['entropy']['first']:.4f}, last={upd['entropy']['last']:.4f}); target mean={upd['target_entropy']['mean']:.4f}; gap mean={upd['entropy_gap']['mean']:.4f}; mec/power/bw entropy means={upd['mec_entropy']['mean']:.4f}/{upd['power_entropy']['mean']:.4f}/{upd['bandwidth_entropy']['mean']:.4f}; |Q1-Q2| mean={upd['q1_minus_q2_abs_mean']:.5f}; loss_pi mean={upd['loss_pi']['mean']:.5f}, loss_q mean={upd['loss_q']['mean']:.5f}; temp gradient positive frac={upd['temperature_gradient_sign_positive_fraction']:.3f}, negative frac={upd['temperature_gradient_sign_negative_fraction']:.3f}.", ""]
    L += ["## Offline probability-density coordinate audit (Ep4000 real replay actions/states)", "",
          f"- log_prob mean: A physical W/Hz={dens['log_prob_cases']['CaseA_physical_W_Hz']['mean']:.4f}, B B-unit MHz={dens['log_prob_cases']['CaseB_physical_W_MHz']['mean']:.4f} (Δ={dens['log_prob_cases']['delta_B_minus_A_mean']:.4f} = log(1e6)={dens['log_prob_cases']['expected_constant_log1e6']:.4f}), C normalized no scale={dens['log_prob_cases']['CaseC_normalized_no_affine_scale']['mean']:.4f} (Δ mean={dens['log_prob_cases']['delta_C_minus_A_mean']:.4f}, std={dens['log_prob_cases']['delta_C_minus_A_std']:.4f}).",
          f"- Scale terms: mean -log(sp)={dens['continuous_density_components']['neg_log_sp_mean']:.4f}, -log(sb)={dens['continuous_density_components']['neg_log_sb_mean']:.4f}; selected-MEC total scale bias range=[{dens['continuous_density_components']['minus_log_sp_minus_log_sb_scale_bias_selected']['min']:.3f},{dens['continuous_density_components']['minus_log_sp_minus_log_sb_scale_bias_selected']['max']:.3f}], std={dens['continuous_density_components']['minus_log_sp_minus_log_sb_scale_bias_selected']['std']:.3f}; across feasible MECs per state mean within-state range={dens['scale_bias_across_all_feasible_mec']['mean_within_state_range_max_minus_min']:.3f}.",
          f"- Formal proxy entropy mean={dens['entropy']['formal_proxy_entropy']['mean']:.4f}, target={dens['entropy']['formal_target_entropy']['mean']:.4f}, gap={dens['entropy']['formal_entropy_gap']['mean']:.4f}; physical coordinate entropy (with log scales) mean={dens['entropy']['physical_entropy_proxy_with_log_scales_selected_mec']['mean']:.4f}; physical target with same scales gap mean={dens['entropy']['physical_entropy_gap_selected_mec']['mean']:.4f}; log-scale gap mean={dens['entropy']['log_scale_gap_physical_minus_formal_mean']:.4f}.",
          f"- Actor objective on identical stored actions: A={dens['actor_objective_cases_on_stored_actions']['objective_A_formal']:.5f}, B={dens['actor_objective_cases_on_stored_actions']['objective_B_MHz']:.5f} (Δ={dens['actor_objective_cases_on_stored_actions']['diff_B_minus_A']:.5f}), C={dens['actor_objective_cases_on_stored_actions']['objective_C_normalized']:.5f} (Δ={dens['actor_objective_cases_on_stored_actions']['diff_C_minus_A']:.5f}).",
          f"- Temperature loss formal grad mean={dens['temperature_loss']['grad_log_alpha_formal_proxy_mean']:.5f} ({dens['temperature_loss']['grad_sign_formal']}); physical-consistent target grad={dens['temperature_loss']['grad_log_alpha_physical_consistent_mean']:.5f} ({dens['temperature_loss']['grad_sign_physical']}); Bellman/actor value shift B vs A α·log(1e6)={dens['bellman_target_value_shifts']['alpha_times_log1e6_MHz_case_B']:.5f}; C vs A mean α(−logsp−logsb)={dens['bellman_target_value_shifts']['alpha_times_neg_log_sc_Hz_case_C_vs_A_mean']:.5f}.", ""]
    if act:
        L += ["## Random vs deterministic SAC actions (offline, real replay states; no navigation rollout)", "", "| Ep | Variant | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | Uplink ms | Service ms | Feasible rate | Mean Qmin |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for ep in CKPTS:
            for vname,v in act["by_checkpoint"][str(ep)].items():
                L.append(f"| {ep} | {vname} | {v['mean_power_w']:.4f} | {v['mean_bandwidth_mhz']:.3f} | {v['power_sat95_rate']:.3f} | {v['bandwidth_sat95_rate']:.3f} | {v['mean_uplink_latency_ms']:.2f} | {v['mean_service_latency_ms']:.2f} | {v['physical_feasible_rate']:.3f} | {v.get('mean_critic_qmin', float('nan')):.4f} |")
            L.append("")
    dc.write_text(dc.REPORTS/"D3_SAC_ENTROPY_REPORT.md", "\n".join(L)+"\n"); dc.write_text(dc.ROOT/"DIAGNOSTIC3_SAC.md", "\n".join(L)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage4_d3_done.json", {"time":dc.now_bjt(),"elapsed_sec":round(time.time()-t0,1)})
    print("D3_DONE", round(time.time()-t0,1))
if __name__ == "__main__": main()
