#!/usr/bin/env python3
"""Diagnostic-2b: reward credit assignment analysis for DQN/DDQN (K10-A reward, 5-step return, TD/Q scales)."""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
sys.path.insert(0, str(dc.REPO / "experiments/17_dual_objective_mec_association/src"))
sys.path.insert(0, str(dc.REPO / "experiments/17_dual_objective_mec_association/stage17c"))
from comm17 import NOISE_PSD_DBM_HZ, NOISE_FIGURE_DB
BINS = [(1,10,"1-10"),(11,20,"11-20"),(21,40,"21-40"),(41,60,"41-60"),(61,100,"61-100"),(101,150,"101-150"),(151,200,"151-200"),(201,10**9,"201+")]

def bin_of(step):
    for i,(lo,hi,name) in enumerate(BINS):
        if lo <= step <= hi: return i
    return len(BINS)-1

def lat_vec(g, inf, P, B):
    noise = 10.0 ** (((NOISE_PSD_DBM_HZ + 10.0*np.log10(np.maximum(B,1e-30)) + NOISE_FIGURE_DB) - 30.0) / 10.0)
    snr = P * g / np.maximum(noise, 1e-18)
    rate = np.maximum(B * np.log2(1.0 + np.maximum(snr, 0.0)), 1e-15)
    return dc.D_UAV_MS + dc.PAYLOAD_BITS / rate * 1000.0 + inf + dc.EXTRA_UAV_MS

def analyze(aid):
    run = dc.B_RUNS[aid]; t0=time.time()
    # first pass: stream steps, reconstruct r_lat exact per episode and collect arrays
    ep=[]; nav=[]; rw=[]; term=[]; succ=[]; Linc=[]; P=[]; B=[]; g=[]; inf=[]; rem_before=[]; rat_lat=[]; rat_term=[]; rlat_calc=[]; Tprev_arr=[]; Dprev_arr=[]; term_err=0.0; max_rlat_err=0.0
    st_prev = {}  # episode -> (T,D)
    all_steps = []
    for r in dc.iter_steps(run):
        e = int(r.get("episode",0)); ns = int(r.get("step", 0)); rw0 = float(r.get("reward",0.0)); L0 = float(r.get("service_latency_increment_ms", r.get("service_latency_ms", 0.0)) or 0.0)
        T0, D0 = st_prev.get(e, (0, 0.0)); T1 = T0 + 1; D1 = D0 + L0
        c0 = D0/(T0*400.0) if T0 > 0 else 0.0; c1 = D1/(T1*400.0)
        rl = -0.9 * (c1 - c0)
        t_comp = rw0 - rl if bool(r.get("terminal", False)) else 0.0
        # nonterminal reward should equal rl
        err = abs(rw0 - rl) if not bool(r.get("terminal", False)) else abs((rw0 - rl) - (0.9 + 0.1*(1 if r.get("success") else 0)) if bool(r.get("success")) else (rw0 - rl) - 0.9)
        max_rlat_err = max(max_rlat_err, err)
        st_prev[e] = (T1, D1)
        ep.append(e); nav.append(ns); rw.append(rw0); term.append(bool(r.get("terminal", False))); succ.append(bool(r.get("success", False)) if r.get("success") is not None else False)
        Linc.append(L0); P.append(float(r.get("selected_power_w", np.nan))); B.append(float(r.get("selected_bandwidth_hz", np.nan))); g.append(float(r.get("channel_gain_linear", np.nan))); inf.append(float(r.get("d_inf_ms", np.nan))); rem_before.append(float(r.get("remaining_energy_before_j", np.nan)))
        rlat_calc.append(rl); rat_term.append(t_comp); Tprev_arr.append(T0); Dprev_arr.append(D0)
        all_steps.append(r)
    n = len(ep); ep = np.array(ep); nav = np.array(nav); rw = np.array(rw); term = np.array(term); succ = np.array(succ); Linc=np.array(Linc); P=np.array(P); B=np.array(B); g=np.array(g); inf=np.array(inf); rl=np.array(rlat_calc); Tprev=np.array(Tprev_arr); Dprev=np.array(Dprev_arr); rat_term=np.array(rat_term)
    print(aid,"parsed",n,"rlat_err",max_rlat_err,"T",round(time.time()-t0,1),flush=True)
    # 5-step return per transition: forward sum within episode (up to 5 steps including terminal), gamma=1
    ret5 = np.zeros(n)
    # group contiguous episodes (streaming order)
    start = 0
    while start < n:
        end = start + 1
        while end < n and ep[end] == ep[start]: end += 1
        for j in range(start, end):
            k = min(j + 5, end)
            ret5[j] = rw[j:k].sum()
        start = end
    # alternative resource latencies and immediate reward differences
    noise_good = np.isfinite(g) & (g > 0) & np.isfinite(inf) & np.isfinite(P) & np.isfinite(B)
    # bandwidth 2 vs 10 at fixed selected P
    L_B2 = np.full(n, np.nan); L_B10 = np.full(n, np.nan); L_Pmin = np.full(n, np.nan); L_Pmax = np.full(n, np.nan)
    L_B2[noise_good] = lat_vec(g[noise_good], inf[noise_good], P[noise_good], np.full(int(noise_good.sum()), 2e6))
    L_B10[noise_good] = lat_vec(g[noise_good], inf[noise_good], P[noise_good], np.full(int(noise_good.sum()), 10e6))
    L_Pmin[noise_good] = lat_vec(g[noise_good], inf[noise_good], np.full(int(noise_good.sum()), 0.05), B[noise_good])
    L_Pmax[noise_good] = lat_vec(g[noise_good], inf[noise_good], np.full(int(noise_good.sum()), 0.20), B[noise_good])
    Tnew = Tprev + 1.0
    # exact immediate latency reward change from switching at same state/MEC
    dR_B = 0.9 * np.abs(L_B10 - L_B2) / (Tnew * 400.0)  # same formula magnitude
    dR_P = 0.9 * np.abs(L_Pmax - L_Pmin) / (Tnew * 400.0)
    dR_B = np.where(noise_good, dR_B, np.nan); dR_P = np.where(noise_good, dR_P, np.nan)
    # updates mapped by global_step
    upd = dc.load_updates(run); gs = np.array([int(u.get("global_step",0)) for u in upd]); td = np.array([float(u.get("td_error", np.nan)) for u in upd]); qr = np.array([float(u.get("q_action_range", np.nan)) for u in upd])
    # map update global_step to step index (global_step is 1-based transition count == steps stream index+1)
    valid_gs = (gs >= 1) & (gs <= n)
    upd_nav = np.full(len(upd), np.nan); upd_bin = np.full(len(upd), -1, np.int64)
    nav_for_gs = nav[gs[valid_gs]-1]
    upd_nav[valid_gs] = nav_for_gs
    for i,v in enumerate(upd_nav):
        if np.isfinite(v): upd_bin[i] = bin_of(int(v))
    rows = []
    nav_bin = np.full(n, -1, np.int64)
    for bi,(lo,hi,name) in enumerate(BINS): nav_bin[(nav >= lo) & (nav <= hi)] = bi
    for bi,(lo,hi,name) in enumerate(BINS):
        m = nav_bin == bi
        mu = upd_bin == bi
        def ms(x):
            x = np.asarray(x, dtype=np.float64); x = x[np.isfinite(x)]
            return {"mean": float(np.mean(x)) if len(x) else None, "std": float(np.std(x, ddof=1)) if len(x)>1 else None, "median": float(np.median(x)) if len(x) else None, "n": int(len(x))}
        row = {"algorithm": aid, "label": dc.LABEL[aid], "nav_step_bin": name, "steps": int(m.sum()),
            "abs_immediate_latency_reward": ms(np.abs(rl[m])), "immediate_latency_reward": ms(rl[m]), "terminal_reward": ms(rat_term[m]),
            "total_immediate_reward": ms(rw[m]), "five_step_return": ms(ret5[m]),
            "latency_reward_diff_B2MHz_vs_B10MHz_fixed_P": ms(dR_B[m]), "latency_reward_diff_Pmin_vs_Pmax_fixed_B": ms(dR_P[m]),
            "q_action_range_updates_mapped": ms(qr[mu]), "td_error_abs_updates_mapped": ms(np.abs(td[mu])),
            "updates_mapped": int(mu.sum()),
            "ratio_mean_dR_B_to_mean_abs_td_error": (float(np.nanmean(dR_B[m]) / (np.nanmean(np.abs(td[mu])) + 1e-12)) if m.any() and mu.any() else None),
            "ratio_mean_dR_P_to_mean_abs_td_error": (float(np.nanmean(dR_P[m]) / (np.nanmean(np.abs(td[mu])) + 1e-12)) if m.any() and mu.any() else None),
            "ratio_mean_dR_B_to_mean_q_action_range": (float(np.nanmean(dR_B[m]) / (np.nanmean(qr[mu]) + 1e-12)) if m.any() and mu.any() else None),
            "ratio_mean_dR_P_to_mean_q_action_range": (float(np.nanmean(dR_P[m]) / (np.nanmean(qr[mu]) + 1e-12)) if m.any() and mu.any() else None)}
        rows.append(row)
    # flatten metrics for CSV-friendly
    flat_rows = []
    for r in rows:
        fr = {"algorithm": aid, "label": dc.LABEL[aid], "nav_step_bin": r["nav_step_bin"], "steps": r["steps"], "updates_mapped": r["updates_mapped"]}
        for k in ["abs_immediate_latency_reward","immediate_latency_reward","terminal_reward","total_immediate_reward","five_step_return","latency_reward_diff_B2MHz_vs_B10MHz_fixed_P","latency_reward_diff_Pmin_vs_Pmax_fixed_B","q_action_range_updates_mapped","td_error_abs_updates_mapped"]:
            fr[k+"_mean"] = r[k]["mean"]; fr[k+"_std"] = r[k]["std"]; fr[k+"_median"] = r[k]["median"]
        for k in ["ratio_mean_dR_B_to_mean_abs_td_error","ratio_mean_dR_P_to_mean_abs_td_error","ratio_mean_dR_B_to_mean_q_action_range","ratio_mean_dR_P_to_mean_q_action_range"]: fr[k]=r[k]
        flat_rows.append(fr)
    print(aid,"credit done",round(time.time()-t0,1),flush=True)
    return {"algorithm": aid, "label": dc.LABEL[aid], "steps_total": n, "reconstructed_rlat_max_error": max_rlat_err,
            "reward_step_formula_check": "K10-A r_latency,t = -beta*(c_t-c_{t-1}), c_t=D_t/(T_t*400), beta=0.9; terminal_comp=beta+alpha*success for T>0; zero-service none in steps",
            "bins": rows, "flat": flat_rows}

def main():
    dc.ensure_dirs(); t0=time.time(); res = [analyze(a) for a in ("dqn","ddqn")]
    rows=[]; 
    for a in res: rows += a["flat"]
    dc.write_csv(dc.DATA/"d2b_credit_assignment.csv", rows, fields=list(rows[0].keys()))
    dc.write_json(dc.DATA/"d2b_credit_assignment.json", {"time": dc.now_bjt(), "formula": "r_lat=-0.9*(c_t-c_{t-1}), c_t=D_t/(T_t*400); 5-step return=sum of next up to5 step rewards (gamma=1); resource reward diffs computed at same real step/MEC using physical model", "results": res})
    L = ["# Diagnostic-2b: Reward Credit Assignment Analysis (K10-A Reward, 5-step Return, TD/Q Scale)", "", f"- Time: {dc.now_bjt()} (Beijing)", "- No reward change; all statistics use original K10-A step rewards and actual physical latencies.", ""]
    for a in res:
        L += [f"## {a['label']}", "", "| Nav step bin | Steps | Updates | |r_lat| mean | |r_lat| std | Terminal reward mean | Total immediate reward mean | 5-step return mean |std | Δr(B2↔B10) mean | Δr(Pmin↔Pmax) mean | |TD error| mean | Q action range mean | Δr_B/|TD| | Δr_P/|TD| |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        def fm(x, d=6): return "—" if x is None else f"{float(x):.{d}f}"
        for b in a["bins"]:
            L.append(f"| {b['nav_step_bin']} | {b['steps']} | {b['updates_mapped']} | {fm(b['abs_immediate_latency_reward']['mean'])} | {fm(b['abs_immediate_latency_reward']['std'])} | {fm(b['terminal_reward']['mean'],4)} | {fm(b['total_immediate_reward']['mean'])} | {fm(b['five_step_return']['mean'],5)} | {fm(b['five_step_return']['std'],5)} | {fm(b['latency_reward_diff_B2MHz_vs_B10MHz_fixed_P']['mean'])} | {fm(b['latency_reward_diff_Pmin_vs_Pmax_fixed_B']['mean'])} | {fm(b['td_error_abs_updates_mapped']['mean'])} | {fm(b['q_action_range_updates_mapped']['mean'],5)} | {b['ratio_mean_dR_B_to_mean_abs_td_error']} | {b['ratio_mean_dR_P_to_mean_abs_td_error']} |")
        L += ["", f"- Reconstructed r_latency max error vs logged step reward: {a['reconstructed_rlat_max_error']:.3e}.", ""]
    dc.write_text(dc.REPORTS/"D2B_CREDIT_ASSIGNMENT_REPORT.md", "\n".join(L)+"\n"); dc.write_text(dc.ROOT/"DIAGNOSTIC2B_CREDIT.md", "\n".join(L)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage3_d2b_done.json", {"time": dc.now_bjt(), "elapsed_sec": round(time.time()-t0,1)})
    print("D2B_DONE", round(time.time()-t0,1))
if __name__ == "__main__": main()
