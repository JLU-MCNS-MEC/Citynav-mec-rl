#!/usr/bin/env python3
"""Supplementary: 159-d state information sufficiency audit (reference vs actual/max/min latency and MEC ordering)."""
from __future__ import annotations
import json, math, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_action as ja
import j_nets as jn
try:
    from scipy import stats as sstats
except Exception:
    sstats = None

def step_stats(aid, run_dir=None):
    rd = Path(run_dir) if run_dir else dc.B_RUNS[aid]
    ref=[]; act=[]; mx=[]; mn=[]; P=[]; B=[]; gs=[]; infs=[]; rem=[]; eps=[]; exp_list=[]
    for r in dc.iter_steps(rd):
        g=float(r.get("channel_gain_linear",0.0) or 0.0)
        if not (g>0 and np.isfinite(g)): continue
        inf=float(r.get("d_inf_ms",0.0)); Pv=float(r.get("selected_power_w",0.1)); Bv=float(r.get("selected_bandwidth_hz",5e6)); L0=float(r.get("service_latency_ms",0.0)); rv=float(r.get("remaining_energy_before_j",1e9))
        mref=dc.metrics_from_gain(g,inf,0.1,5e6); mmax=dc.metrics_from_gain(g,inf,0.2,10e6)
        # feasible min latency: max resources if feasible else NaN
        fmax = mmax["service_latency_ms"]<=400+1e-6 and mmax["total_service_energy_j"]<=rv*(1+1e-9)+1e-9
        ref.append(mref["service_latency_ms"]); act.append(L0); mx.append(mmax["service_latency_ms"]); mn.append(mmax["service_latency_ms"] if fmax else np.nan)
        P.append(Pv); B.append(Bv); gs.append(g); infs.append(inf); rem.append(rv); eps.append(int(r.get("episode",0))); exp_list.append(r.get("selected_expert",""))
    ref=np.array(ref); act=np.array(act); mx=np.array(mx); mn=np.array(mn)
    def err(a,b):
        ok=np.isfinite(a)&np.isfinite(b); d=a[ok]-b[ok]
        return {"n":int(ok.sum()),"mae":float(np.mean(np.abs(d))) if len(d) else None,"rmse":float(np.sqrt(np.mean(d*d))) if len(d) else None,"mean_bias":float(np.mean(d)) if len(d) else None}
    def corr(a,b):
        ok=np.isfinite(a)&np.isfinite(b)
        if ok.sum()<3: return None
        if sstats is not None: return float(sstats.spearmanr(a[ok],b[ok]).statistic)
        return float(np.corrcoef(a[ok],b[ok])[0,1])
    return {"algorithm":aid,"n_steps":int(len(ref)),"reference_P0.1_B5ms":float(np.mean(ref)) if len(ref) else None,"actual_mean_ms":float(np.mean(act)) if len(act) else None,"max_resource_mean_ms":float(np.mean(mx)) if len(mx) else None,"feasible_min_mean_ms":float(np.nanmean(mn)) if np.isfinite(mn).any() else None,
            "actual_minus_reference":err(act,ref),"max_minus_reference":err(mx,ref),"actual_vs_reference_pearson":float(np.corrcoef(act,ref)[0,1]) if len(ref)>2 else None,"actual_vs_reference_spearman":corr(act,ref),
            "max_vs_reference_spearman":corr(mx,ref),"actual_vs_max_spearman":corr(act,mx),
            "reference_mae_relative_to_actual_pct":float(100*np.mean(np.abs(act-ref))/max(np.mean(act),1e-9)) if len(ref) else None,
            "variation_summary":{"ref_p5_p95":[float(np.percentile(ref,5)),float(np.percentile(ref,95))] if len(ref) else None,"actual_p5_p95":[float(np.percentile(act,5)),float(np.percentile(act,95))] if len(act) else None,"max_p5_p95":[float(np.percentile(mx,5)),float(np.percentile(mx,95))] if len(mx) else None}}

def offline_order_audit():
    # use offline_states + deterministic policy-selected resource from d4_state_regret for all six; compare 10-node reference ordering vs resource-changed ordering
    rows=[]; reg={}
    if (dc.DATA/"d4_state_regret.csv").exists():
        for r in __import__("csv").DictReader(open(dc.DATA/"d4_state_regret.csv",encoding="utf-8")): reg[(r["algorithm"], str(r["state_id_sha"]))] = r
    for aid in dc.ALGOS:
        off=dc.load_offline_states(dc.B_RUNS[aid]); n=0; rhos=[]; pair_agree=[]; min_agree=[]; ref_selected=[]; act_selected=[]; max_selected=[]; per_ep={}
        for r in off:
            s=np.asarray(r["state"],np.float64); g,inf,dist,valid,Lref=dc.recover_state_physics(s)
            sid=hashlib.sha256(s.astype(np.float32).tobytes()).hexdigest(); rr=reg.get((aid,sid))
            if rr is None: continue
            Pv=float(rr["selected_power_w"]); Bv=float(rr["selected_bandwidth_mhz"])*1e6; m_sel=int(rr["selected_mec"])
            if not valid.any(): continue
            L_act=np.full(10,np.nan); L_max=np.full(10,np.nan)
            for m in range(10):
                if valid[m]:
                    L_act[m]=dc.latency_from_gain_inf(g[m],inf[m],Pv,Bv)
                    L_max[m]=dc.latency_from_gain_inf(g[m],inf[m],0.2,10e6)
            ref_valid=Lref[valid]; act_valid=L_act[valid]; max_valid=L_max[valid]
            if sstats is not None and len(ref_valid)>=3 and np.std(ref_valid)>1e-12 and np.std(act_valid)>1e-12:
                rhos.append(float(sstats.spearmanr(ref_valid, act_valid).statistic))
            if len(ref_valid)>1:
                pr=sstats.spearmanr(ref_valid,act_valid).statistic if sstats is not None else np.corrcoef(ref_valid,act_valid)[0,1]
                if np.isfinite(pr): pass
                # pairwise order agreement
                agree=0; tot=0
                for i in range(len(ref_valid)):
                    for j in range(i+1,len(ref_valid)):
                        tot+=1
                        if (ref_valid[i]-ref_valid[j])*(act_valid[i]-act_valid[j])>=0: agree+=1
                pair_agree.append(agree/max(tot,1))
                min_agree.append(float(np.argmin(ref_valid)==np.argmin(act_valid)))
            ref_selected.append(float(Lref[m_sel]) if valid[m_sel] else np.nan); act_selected.append(float(L_act[m_sel])); max_selected.append(float(L_max[m_sel]))
            n+=1
        def mean(x):
            x=np.asarray(x,np.float64); x=x[np.isfinite(x)]; return float(np.mean(x)) if len(x) else None
        reg_out={"algorithm":aid,"label":dc.LABEL[aid],"n_states":n,"episode_range":("4500-6000" if aid in ("ppo","ddpg","td3") else "500-4000"),
            "reference_vs_resource_changed_mec_spearman_mean":mean(rhos),"reference_vs_resource_changed_mec_spearman_median":float(np.median(rhos)) if rhos else None,
            "pairwise_mec_order_agreement_rate":mean(pair_agree),"reference_min_node_equals_actual_resource_min_node_rate":mean(min_agree),
            "selected_mec_reference_latency_mean":mean(ref_selected),"selected_mec_actual_resource_latency_mean":mean(act_selected),"selected_mec_max_resource_latency_mean":mean(max_selected),
            "selected_mec_reference_minus_actual_mean":mean(np.array(ref_selected)-np.array(act_selected)) if len(ref_selected) else None,
            "note":"resource-changed ordering uses deterministic policy selected (P,B) from d4_state_regret (offline_states do not store logged action); reference latency = state[77:87]*400 at P_ref=0.1W,B_ref=5MHz; all-node latencies reconstructed from state features validated to ~4e-5ms."}
        rows.append(reg_out); print("state info",aid,n,round(time.time(),1),flush=True)
    return rows

def main():
    dc.ensure_dirs(); t0=time.time(); step_res=[]
    for aid in dc.ALGOS:
        rd = dc.A_RUNS[aid] if aid in ("ppo","ddpg","td3") else dc.B_RUNS[aid]
        step_res.append(step_stats(aid, rd))
        if aid in ("ppo","ddpg","td3"):
            r2=step_stats(aid, dc.B_RUNS[aid]); r2["tag"]="Ep4001-6000"; step_res.append(r2)
        print("step resp",aid,round(time.time()-t0,1),flush=True)
    order_res=offline_order_audit()
    dc.write_json(dc.DATA/"d5_state_info.json", {"time":dc.now_bjt(),"step_comparisons":step_res,"offline_mec_order":order_res,
        "feature_audit_summary":{"state_dim":159,"reference_resources":{"P_ref_W":0.1,"B_ref_Hz":5e6},
          "state_contains_selected_action_resource":False,"state_contains_per_node_channel_gain":False,"state_contains_feasible_P_or_B_lower_bound":False,"state_contains_resource_latency_sensitivity":False,
          "notes":"State[77:87] is candidate service latency at reference P=0.1W,B=5MHz; state[87:97] candidate energy at reference; per-node base features include distance and old-protocol comm/inf/e2e; no P/B action or conditional bounds in state. Mask is used only for feasibility filtering in discrete agents; continuous agents receive conditional p_lo/b_lo in meta outside state."}})
    dc.write_csv(dc.DATA/"d5_state_info_steps.csv", step_res, fields=list(step_res[0].keys()))
    dc.write_csv(dc.DATA/"d5_state_info_offline_order.csv", order_res, fields=list(order_res[0].keys()))
    L=["# Supplementary: 159-d State Information Sufficiency Audit", "", f"- Time: {dc.now_bjt()} (Beijing)", "- 159-d K11-A state features: [0:4] UAV pos/step/recent e2e; [4:74] 10 nodes × (dx,dy,distance/500, old comm/100, inf/25, old e2e/100, available); [74:77] energy; [77:87] candidate service latency/400 at reference P=0.1W,B=5MHz; [87:97] candidate energy at reference; [97:107] deadline valid; [107:117] coverage; [117:127] joint-feasible node mask; [127:129] cumulative latency/history SR; [129:154] frozen predictor outputs; [154:159] frozen expert SR prior.", "- Not in state: selected action P/B, per-node channel gain, feasible P_lo/B_lo lower bounds, maximum-resource minimum latency, sensitivity of latency to resource changes. Mask used only as feasibility filter; continuous agents use p_lo/b_lo in meta outside state.", "", "## Reference (0.1W,5MHz) vs actual vs max-resource latency from real steps", "", "| Algorithm | Tag | Steps | Ref mean ms | Actual mean ms | Max mean ms | MAE actual-ref | RMSE actual-ref | Spearman actual-ref | Max-ref Spearman | Ref MAE/actual % |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in step_res:
        def fm(x,d=3): return "—" if x is None else f"{float(x):.{d}f}"
        L.append(f"| {dc.LABEL[r['algorithm']]} | {r.get('tag','Ep1-4000')} | {r['n_steps']} | {fm(r['reference_P0.1_B5ms'])} | {fm(r['actual_mean_ms'])} | {fm(r['max_resource_mean_ms'])} | {fm(r['actual_minus_reference']['mae'])} | {fm(r['actual_minus_reference']['rmse'])} | {fm(r['actual_vs_reference_spearman'])} | {fm(r['max_vs_reference_spearman'])} | {fm(r['reference_mae_relative_to_actual_pct'],2)} |")
    L += ["", "## MEC latency ordering: reference vs resource-changed (offline_states real states, deterministic policy resource)", "", "| Algorithm | States | Episode range | 10-node Spearman mean | Pairwise order agreement | Ref-min node = actual-resource-min node rate | Selected MEC ref/actual/max ms |", "|---|---:|---|---:|---:|---:|---|"]
    for r in order_res:
        L.append(f"| {dc.LABEL[r['algorithm']]} | {r['n_states']} | {r['episode_range']} | {r['reference_vs_resource_changed_mec_spearman_mean']:.4f} | {r['pairwise_mec_order_agreement_rate']:.4f} | {r['reference_min_node_equals_actual_resource_min_node_rate']:.4f} | {r['selected_mec_reference_latency_mean']:.2f}/{r['selected_mec_actual_resource_latency_mean']:.2f}/{r['selected_mec_max_resource_latency_mean']:.2f} |")
    L += ["", "Interpretation is data-bound: reference-feature mismatch does not by itself prove non-Markovianity; joint action P/B is not explicitly represented, candidate latency/energy use reference resources, and resource-dependent latency sensitivity is absent from state.", ""]
    dc.write_text(dc.REPORTS/"D5_STATE_INFO_REPORT.md", "\n".join(L)+"\n"); dc.write_text(dc.ROOT/"SUPPLEMENTARY_STATE_INFORMATION.md", "\n".join(L)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage5_d5_done.json", {"time":dc.now_bjt(),"elapsed_sec":round(time.time()-t0,1)})
    print("D5_DONE",round(time.time()-t0,1))
if __name__=="__main__": main()
