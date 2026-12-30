#!/usr/bin/env python3
"""Diagnostic-4: six-algorithm same-state resource counterfactual and Resource/Association latency regret decomposition."""
from __future__ import annotations
import argparse, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_nets as jn
import j_action as ja
from comm17 import NOISE_PSD_DBM_HZ, NOISE_FIGURE_DB

ALGOS = ["dqn","ddqn","sac","ppo","ddpg","td3"]
CASES = {
 "Case0_original": None,
 "Case1_fixed_0.1W_5MHz": (0.10, 5e6),
 "Case2_max_power_only": ("Pmax", None),
 "Case3_max_bandwidth_only": (None, "Bmax"),
 "Case4_both_max": (0.20, 10e6),
 "Case5_feasible_min_immediate_latency_same_mec": (0.20, 10e6),
}

def metrics_vec(g, inf, P, B):
    g=np.asarray(g,np.float64); inf=np.asarray(inf,np.float64); P=np.asarray(P,np.float64); B=np.asarray(B,np.float64)
    noise=10.0**(((NOISE_PSD_DBM_HZ+10.0*np.log10(np.maximum(B,1e-30))+NOISE_FIGURE_DB)-30.0)/10.0)
    snr=P*g/np.maximum(noise,1e-18); rate=np.maximum(B*np.log2(1.0+np.maximum(snr,0.0)),1e-15)
    up=dc.PAYLOAD_BITS/rate*1000.0; L=dc.D_UAV_MS+up+inf+dc.EXTRA_UAV_MS
    tx=P*(up/1000.0); hover=dc.HOVER_POWER_W*(L/1000.0); enc=dc.P_ENC_W*(dc.D_UAV_MS/1000.0); E=hover+enc+tx+dc.EXTRA_ENERGY_J
    return {"uplink_rate_bps":rate,"uplink_latency_ms":up,"mec_inference_latency_ms":inf,"service_latency_ms":L,"transmission_energy_j":tx,"hovering_energy_j":hover,"total_service_energy_j":E}

def mean_stats(x):
    x=np.asarray(x,np.float64); x=x[np.isfinite(x)]
    if len(x)==0: return {"n":0,"mean":None,"median":None,"p75":None,"p90":None,"p95":None,"max":None,"std":None}
    return {"n":int(len(x)),"mean":float(np.mean(x)),"median":float(np.median(x)),"p75":float(np.percentile(x,75)),"p90":float(np.percentile(x,90)),"p95":float(np.percentile(x,95)),"max":float(np.max(x)),"std":float(np.std(x))}

def analyze_steps(aid, max_ep=None, min_ep=None, tag="all", run_dir=None):
    t0=time.time(); run=Path(run_dir) if run_dir is not None else dc.B_RUNS[aid]; hist=dc.load_history(run); hsucc={int(r['episode']):bool(r.get('success')) for r in hist}
    recs=[]
    ep_l=[]; task_l=[]; step_l=[]; mec_l=[]; exp_l=[]; P_l=[]; B_l=[]; g_l=[]; inf_l=[]; up_l=[]; lat_l=[]; tx_l=[]; hov_l=[]; te_l=[]; rem_l=[]; rew_l=[]; expl_l=[]
    for r in dc.iter_steps(run):
        ep=int(r.get("episode",0))
        if max_ep is not None and ep>max_ep: continue
        if min_ep is not None and ep<min_ep: continue
        g=float(r.get("channel_gain_linear",0.0) or 0.0)
        if not (g>0 and np.isfinite(g)): continue
        ep_l.append(ep); task_l.append(str(r.get("task_id",""))); step_l.append(int(r.get("step",0))); mec_l.append(int(r.get("selected_mec",-1))); exp_l.append(str(r.get("selected_expert","")))
        P_l.append(float(r.get("selected_power_w",np.nan))); B_l.append(float(r.get("selected_bandwidth_hz",np.nan))); g_l.append(g); inf_l.append(float(r.get("d_inf_ms",np.nan)))
        up_l.append(float(r.get("uplink_latency_ms",np.nan))); lat_l.append(float(r.get("service_latency_ms",np.nan))); tx_l.append(float(r.get("transmission_energy_j",np.nan))); hov_l.append(float(r.get("hovering_energy_j",np.nan))); te_l.append(float(r.get("total_service_energy_j",np.nan))); rem_l.append(float(r.get("remaining_energy_before_j",np.nan)))
        rew_l.append(float(r.get("reward",0.0) or 0.0)); expl_l.append(bool(r.get("exploration_flag",False)))
    n=len(P_l)
    if n==0: return {"algorithm":aid,"tag":tag,"n_steps":0,"case_rows":[],"decomp_rows":[],"groups":{}}
    ep=np.array(ep_l); task=np.array(task_l); step=np.array(step_l); mec=np.array(mec_l); exp=np.array(exp_l); P=np.array(P_l); B=np.array(B_l); g=np.array(g_l); inf=np.array(inf_l); rem=np.array(rem_l); rew=np.array(rew_l); expl=np.array(expl_l)
    succ_step=np.array([1.0 if hsucc.get(int(e),False) else 0.0 for e in ep],np.float64)
    # Case0 check
    m0=metrics_vec(g,inf,P,B)
    case0_chk={"service_max_abs_err":float(np.nanmax(np.abs(m0["service_latency_ms"]-np.array(lat_l)))) if n else None,
               "uplink_max_abs_err":float(np.nanmax(np.abs(m0["uplink_latency_ms"]-np.array(up_l)))) if n else None,
               "energy_max_abs_err":float(np.nanmax(np.abs(m0["total_service_energy_j"]-np.array(te_l)))) if n else None}
    def met_for(key, Pval=P, Bval=B):
        if key in ("Case0_original",): return m0
        if key=="Case1_fixed_0.1W_5MHz": return metrics_vec(g,inf,np.full(n,0.10),np.full(n,5e6))
        if key=="Case2_max_power_only": return metrics_vec(g,inf,np.full(n,0.20),B)
        if key=="Case3_max_bandwidth_only": return metrics_vec(g,inf,P,np.full(n,10e6))
        if key in ("Case4_both_max","Case5_feasible_min_immediate_latency_same_mec"): return metrics_vec(g,inf,np.full(n,0.20),np.full(n,10e6))
        raise KeyError(key)
    case_met={k:met_for(k) for k in CASES}
    case_feas={}
    for k,m in case_met.items():
        L=m["service_latency_ms"]; E=m["total_service_energy_j"]
        case_feas[k]=(g>0)&(L<=400.0+1e-6)&(E<=rem*(1.0+1e-9)+1e-9)
    f0=case_feas["Case0_original"]
    # group masks
    groups={"overall_Ep%d-%d"%(min_ep or 1,max_ep or 6000): np.ones(n,bool),
            "success_tasks": succ_step>0.5, "failed_tasks": succ_step<0.5}
    if max_ep is not None:
        start_stage = 1 if min_ep is None else int(min_ep)
        for s in range(start_stage, max_ep+1, 500): groups[f"stage_{s}-{min(s+499,max_ep)}"]=(ep>=s)&(ep<=min(s+499,max_ep))
    for m in range(10): groups[f"MEC_{m}"]=(mec==m)
    for ex in sorted(set(exp)): groups[f"expert_{ex}"]=(exp==ex)
    qs=np.quantile(g,[0.25,0.5,0.75])
    for qi,(lo,hi) in enumerate([(-1,qs[0]),(qs[0],qs[1]),(qs[1],qs[2]),(qs[2],1e9)]): groups[f"channel_quartile_Q{qi+1}"]=(g>=lo)&(g<=hi) if qi==0 else (g>lo)&(g<=hi) if qi<3 else (g>lo)
    group_results={}
    case_rows=[]; decomp_rows=[]
    for gname,gmask in groups.items():
        ng=int((gmask & (f0 | np.any(np.stack(list(case_feas.values())),axis=0))).sum())
        # per-case metrics on feasible own samples (and improvement on common with Case0)
        cres={}
        for k in CASES:
            fk=case_feas[k]&gmask; m=case_met[k]
            own_n=int(fk.sum())
            common=fk&f0
            imp=(m0["service_latency_ms"][common]-m["service_latency_ms"][common])
            cres[k]={"n_feasible":own_n,"feasible_rate_in_group":float(own_n/max(int(gmask.sum()),1)),
                     "service_latency_ms":mean_stats(m["service_latency_ms"][fk]),"uplink_latency_ms":mean_stats(m["uplink_latency_ms"][fk]),
                     "uplink_rate_bps":mean_stats(m["uplink_rate_bps"][fk]),"mec_inference_latency_ms":mean_stats(m["mec_inference_latency_ms"][fk]),
                     "transmission_energy_j":mean_stats(m["transmission_energy_j"][fk]),"hovering_energy_j":mean_stats(m["hovering_energy_j"][fk]),"total_service_energy_j":mean_stats(m["total_service_energy_j"][fk]),
                     "n_common_with_case0":int(common.sum()),"common_feasible_rate":float(common.sum()/max(int(gmask.sum()),1)),
                     "latency_improvement_vs_case0_ms":mean_stats(imp),
                     "latency_improvement_vs_case0_pct":mean_stats(100.0*imp/np.maximum(m0["service_latency_ms"][common],1e-9)) if common.any() else mean_stats([])}
        # decomposition on common feasible among cases 0,2,3,4
        cm=gmask&case_feas["Case0_original"]&case_feas["Case2_max_power_only"]&case_feas["Case3_max_bandwidth_only"]&case_feas["Case4_both_max"]
        L0=case_met["Case0_original"]["service_latency_ms"][cm]; L2=case_met["Case2_max_power_only"]["service_latency_ms"][cm]; L3=case_met["Case3_max_bandwidth_only"]["service_latency_ms"][cm]; L4=case_met["Case4_both_max"]["service_latency_ms"][cm]
        CP=0.5*((L0-L2)+(L3-L4)) if len(L0) else np.array([]); CB=0.5*((L0-L3)+(L2-L4)) if len(L0) else np.array([]); total=(L0-L4) if len(L0) else np.array([]); interact=(L4-L2-L3+L0) if len(L0) else np.array([]); order=(L0-L2)-(L3-L4) if len(L0) else np.array([])
        decomp={"n_common_feasible":int(cm.sum()),"common_feasible_rate":float(cm.sum()/max(int(gmask.sum()),1)),
                "total_improvement_ms":mean_stats(total),"power_contribution_ms":mean_stats(CP),"bandwidth_contribution_ms":mean_stats(CB),
                "sum_contributions_check_max_abs_err":float(np.max(np.abs((CP+CB)-total))) if len(total) else None,
                "power_contrib_fraction_of_total":float(np.sum(CP)/(np.sum(total)+1e-12)) if len(total) else None,
                "bandwidth_contrib_fraction_of_total":float(np.sum(CB)/(np.sum(total)+1e-12)) if len(total) else None,
                "interaction_latency_ms":mean_stats(interact),"replacement_order_difference_ms":mean_stats(order)}
        # task-equal weighting for key case4 improvement and latency
        task_groups={}
        if gname=="overall_Ep%d-%d"%(min_ep or 1,max_ep or 6000):
            cm4=gmask&f0&case_feas["Case4_both_max"]; uniq=np.unique(task[cm4]); per_task_L0=[]; per_task_L4=[]; per_task_imp=[]; per_task_CP=[]; per_task_CB=[]
            for tv in uniq:
                mm=cm4&(task==tv); per_task_L0.append(float(np.mean(case_met["Case0_original"]["service_latency_ms"][mm]))); per_task_L4.append(float(np.mean(case_met["Case4_both_max"]["service_latency_ms"][mm]))); per_task_imp.append(float(np.mean(case_met["Case0_original"]["service_latency_ms"][mm]-case_met["Case4_both_max"]["service_latency_ms"][mm])))
                mmc=cm&(task==tv)
                if mmc.any():
                    l0=case_met["Case0_original"]["service_latency_ms"][mmc]; l2=case_met["Case2_max_power_only"]["service_latency_ms"][mmc]; l3=case_met["Case3_max_bandwidth_only"]["service_latency_ms"][mmc]; l4=case_met["Case4_both_max"]["service_latency_ms"][mmc]
                    per_task_CP.append(float(np.mean(0.5*((l0-l2)+(l3-l4))))); per_task_CB.append(float(np.mean(0.5*((l0-l3)+(l2-l4)))))
            task_groups={"n_tasks":int(len(uniq)),"task_equal_mean_L0_ms":mean_stats(per_task_L0),"task_equal_mean_L4_ms":mean_stats(per_task_L4),"task_equal_mean_improvement_ms":mean_stats(per_task_imp),"task_equal_power_contribution_ms":mean_stats(per_task_CP),"task_equal_bandwidth_contribution_ms":mean_stats(per_task_CB)}
        cres["decomposition"]=decomp
        if task_groups: cres["task_equal_weighting"]=task_groups
        group_results[gname]=cres
        for k in CASES:
            cr=cres[k]; case_rows.append({"algorithm":aid,"tag":tag,"group":gname,"case":k,"n_group":int(gmask.sum()),"n_feasible":cr["n_feasible"],"feasible_rate":cr["feasible_rate_in_group"],
                "latency_mean_ms":cr["service_latency_ms"]["mean"],"latency_median_ms":cr["service_latency_ms"]["median"],"latency_p95_ms":cr["service_latency_ms"]["p95"],"latency_max_ms":cr["service_latency_ms"]["max"],
                "uplink_latency_mean_ms":cr["uplink_latency_ms"]["mean"],"uplink_rate_mean_bps":cr["uplink_rate_bps"]["mean"],"mec_inf_latency_mean_ms":cr["mec_inference_latency_ms"]["mean"],
                "transmission_energy_mean_j":cr["transmission_energy_j"]["mean"],"hovering_energy_mean_j":cr["hovering_energy_j"]["mean"],"total_energy_mean_j":cr["total_service_energy_j"]["mean"],
                "n_common_with_case0":cr["n_common_with_case0"],"common_feasible_rate":cr["common_feasible_rate"],
                "improvement_ms_mean":cr["latency_improvement_vs_case0_ms"]["mean"],"improvement_ms_median":cr["latency_improvement_vs_case0_ms"]["median"],"improvement_ms_p95":cr["latency_improvement_vs_case0_ms"]["p95"],
                "improvement_pct_mean":cr["latency_improvement_vs_case0_pct"]["mean"],"improvement_pct_median":cr["latency_improvement_vs_case0_pct"]["median"],
                "power_contrib_ms_mean":decomp["power_contribution_ms"]["mean"],"bandwidth_contrib_ms_mean":decomp["bandwidth_contribution_ms"]["mean"],"sum_contrib_error_max":decomp["sum_contributions_check_max_abs_err"]})
        decomp_rows.append({"algorithm":aid,"tag":tag,"group":gname,**{k:v for k,v in decomp.items() if not isinstance(v,dict)},"power_contrib_mean_ms":decomp["power_contribution_ms"]["mean"],"bandwidth_contrib_mean_ms":decomp["bandwidth_contribution_ms"]["mean"],"total_improvement_mean_ms":decomp["total_improvement_ms"]["mean"],"interaction_mean_ms":decomp["interaction_latency_ms"]["mean"],"order_diff_mean_ms":decomp["replacement_order_difference_ms"]["mean"]})
    print("counterfactual steps",aid,tag,n,round(time.time()-t0,1),flush=True)
    return {"algorithm":aid,"tag":tag,"n_steps":n,"case0_recompute_check":case0_chk,"groups":group_results,"case_rows":case_rows,"decomp_rows":decomp_rows,"step_arrays":None}

def checkpoint_for(algo, ep):
    nm={"dqn":"K12-Joint-B-DQN-Original","ddqn":"K12-Joint-B-DDQN-Original","sac":"K12-Joint-B-SAC-Original","ppo":"K12-Joint-B-PPO-Continue6000","ddpg":"K12-Joint-B-DDPG-Continue6000","td3":"K12-Joint-B-TD3-Continue6000"}[algo]
    return dc.B_RUNS[algo]/f"stage_{ep}.pt"

def state_regret(device="cuda:0"):
    dev=torch.device(device if torch.cuda.is_available() else "cpu"); rows=[]; summ={}
    for aid in ALGOS:
        rd=dc.B_RUNS[aid]; off=dc.load_offline_states(rd)
        if aid in ("ppo","ddpg","td3"): eps=sorted(set(int(r["episode"]) for r in off))
        else: eps=[500,1000,1500,2000,2500,3000,3500,4000]
        for ep in eps:
            sub=[r for r in off if int(r["episode"])==ep]
            if not sub: continue
            cp=checkpoint_for(aid,ep)
            if not cp.exists(): print("missing checkpoint for state regret",aid,ep); continue
            ck=torch.load(cp,map_location="cpu",weights_only=False); hd=ck.get("hidden_dims",[256,256])
            net=None; kind=None
            if aid in ("dqn","ddqn"):
                q=jn.QNetJoint(159,hd,240); q.load_state_dict(ck["policy"]["q"]); q.eval().to(dev); kind="q"
            elif aid=="sac":
                ac=jn.JointActorCritic(159,hd,n_mec=10,stochastic=True,with_value=False); ac.load_state_dict(ck["policy"]["ac"]); ac.eval().to(dev); kind="stoch"
            elif aid=="ppo":
                ac=jn.JointActorCritic(159,hd,n_mec=10,stochastic=True,with_value=True); ac.load_state_dict(ck["policy"]["ac"]); ac.eval().to(dev); kind="stoch"
            else:
                pi=jn.JointActorCritic(159,hd,n_mec=10,stochastic=False,with_value=False); pi.load_state_dict(ck["policy"]["pi"]); pi.eval().to(dev); kind="det"
            # latency matrix from state
            for r in sub:
                s=np.asarray(r["state"],np.float64); g,inf,dist,valid,Lref=dc.recover_state_physics(s)
                rem=float(s[76])*1e5
                Lmat=np.full((10,4,6),np.inf); Emat=np.full((10,4,6),np.inf)
                for m in range(10):
                    for pi_i,Pv in enumerate(ja.P_SET_W):
                        for bi,Bv in enumerate(ja.B_SET_HZ):
                            if not valid[m]: continue
                            met=dc.metrics_from_gain(g[m],inf[m],Pv,Bv); Lmat[m,pi_i,bi]=met["service_latency_ms"]; Emat[m,pi_i,bi]=met["total_service_energy_j"]
                feas_grid=(Lmat<=400.0+1e-6)&(Emat<=rem*(1+1e-9)+1e-9)&valid[:,None,None]
                # continuous physical feasibility per MEC at max corner
                Lmax=np.full(10,np.inf); Emax=np.full(10,np.inf)
                for m in range(10):
                    if valid[m]:
                        met=dc.metrics_from_gain(g[m],inf[m],0.20,10e6); Lmax[m]=met["service_latency_ms"]; Emax[m]=met["total_service_energy_j"]
                phys_node=(Lmax<=400.0+1e-6)&(Emax<=rem*(1+1e-9)+1e-9)&valid
                st=torch.tensor(s[None],dtype=torch.float32,device=dev); mask_np=np.asarray(r.get("node_mask",phys_node.astype(float)),np.float32)
                if aid in ("dqn","ddqn") and "mask240" in r:
                    mask240=(np.asarray(r["mask240"],np.float32)>0.5).reshape(10,4,6)
                else: mask240=feas_grid
                with torch.no_grad():
                    if kind=="q":
                        qv=q(st).cpu().numpy()[0].reshape(10,4,6); qm=np.where(mask240,qv,-1e18); flat=int(np.argmax(qm)); m_sel,p_sel,b_sel=np.unravel_index(flat,qm.shape); P_sel,B_sel=ja.P_SET_W[p_sel],ja.B_SET_HZ[b_sel]; L_sel=float(Lmat[m_sel,p_sel,b_sel]);
                    elif kind=="stoch":
                        out=ac(st)
                        if aid=="ppo":
                            out_m={"logits":out["logits"],"mu_p":out["mu_p"],"mu_b":out["mu_b"]}
                        else: out_m=out
                        p=jn.masked_softmax(out["logits"],torch.tensor(mask_np[None],dtype=torch.float32,device=dev)); m_sel=int(torch.argmax(p[0]).item())
                        u_p=float(torch.tanh(out["mu_p"][0]).item()); u_b=float(torch.tanh(out["mu_b"][0]).item())
                        plo=float(np.asarray(r["p_lo"],np.float64)[m_sel]); blo=float(np.asarray(r["b_lo"],np.float64)[m_sel])
                        P_sel=plo+0.5*(u_p+1)*(0.20-plo); B_sel=blo+0.5*(u_b+1)*(10e6-blo); met=dc.metrics_from_gain(g[m_sel],inf[m_sel],P_sel,B_sel); L_sel=met["service_latency_ms"]
                    else:
                        out=pi(st); p=jn.masked_softmax(out["logits"],torch.tensor(mask_np[None],dtype=torch.float32,device=dev)); m_sel=int(torch.argmax(p[0]).item())
                        u_p=float(out["raw_u_p"][0].item()); u_b=float(out["raw_u_b"][0].item()); plo=float(np.asarray(r["p_lo"],np.float64)[m_sel]); blo=float(np.asarray(r["b_lo"],np.float64)[m_sel])
                        P_sel=plo+0.5*(u_p+1)*(0.20-plo); B_sel=blo+0.5*(u_b+1)*(10e6-blo); met=dc.metrics_from_gain(g[m_sel],inf[m_sel],P_sel,B_sel); L_sel=met["service_latency_ms"]
                # best resource same MEC: continuous max feasible corner if feasible; else best feasible grid for that MEC
                if phys_node[m_sel]: L_same=float(Lmax[m_sel])
                elif np.isfinite(Lmat[m_sel][mask240[m_sel]]).any(): L_same=float(np.min(Lmat[m_sel][mask240[m_sel]]))
                else: continue
                # global best across feasible MEC max corner (continuous optimum), fallback grid if none feasible
                if phys_node.any(): L_glob=float(np.min(Lmax[phys_node]))
                else:
                    vals=Lmat[mask240]; vals=vals[np.isfinite(vals)]; L_glob=float(np.min(vals)) if len(vals) else float('nan')
                if not all(np.isfinite([L_sel,L_same,L_glob])): continue
                rr=L_sel-L_same; ar=L_same-L_glob; tr=L_sel-L_glob
                rows.append({"algorithm":aid,"label":dc.LABEL[aid],"episode":int(ep),"task_id":r.get("task_id"),"state_id_sha":__import__("hashlib").sha256(s.astype(np.float32).tobytes()).hexdigest(),
                    "selected_mec":m_sel,"selected_power_w":P_sel,"selected_bandwidth_mhz":B_sel/1e6,"L_selected_ms":L_sel,"L_same_mec_best_resource_ms":L_same,"L_global_best_latency_ms":L_glob,
                    "ResourceRegret_ms":rr,"AssociationLatencyRegret_ms":ar,"TotalLatencyRegret_ms":tr,"decomp_identity_max_abs_err":abs(tr-(rr+ar)),"sample_source":"K12-B offline_states","episode_range":"4500-6000" if aid in ("ppo","ddpg","td3") else "500-4000","action_method":"deterministic checkpoint policy (DQN/DDQN greedy Q; SAC/PPO Gaussian mean + argmax MEC; DDPG/TD3 deterministic actor)"})
            del ck
            if aid in ("dqn","ddqn"): del q
            elif aid in ("sac","ppo"): del ac
            else: del pi
            torch.cuda.empty_cache()
        sub=[x for x in rows if x["algorithm"]==aid]
        summ[aid]={"n_states":len(sub),"episode_range":sub[0]["episode_range"] if sub else None,"ResourceRegret_ms":mean_stats([x["ResourceRegret_ms"] for x in sub]),"AssociationLatencyRegret_ms":mean_stats([x["AssociationLatencyRegret_ms"] for x in sub]),"TotalLatencyRegret_ms":mean_stats([x["TotalLatencyRegret_ms"] for x in sub]),"decomp_identity_max_abs_err":float(max([x["decomp_identity_max_abs_err"] for x in sub])) if sub else None,"action_method_note":"offline_states do not store the historical selected action; deterministic policy action at saved state/checkpoint used for all six (DQN/DDQN greedy Q; SAC/PPO mean Gaussian; DDPG/TD3 deterministic actor); flagged as policy-state decomposition not logged behavior action"}
        print("state regret",aid,len(sub),round(time.time(),1),flush=True)
    return rows,summ

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--device",default="cuda:0"); args=ap.parse_args()
    dc.ensure_dirs(); t0=time.time()
    all_res=[]; all_case_rows=[]; all_decomp_rows=[]
    for aid in ALGOS:
        # primary fair Ep1-4000 all six: DQN/DDQN/SAC full in K12-B; PPO/DDPG/TD3 prefix from K12-A (read-only)
        base = dc.A_RUNS[aid] if aid in ("ppo","ddpg","td3") else dc.B_RUNS[aid]
        r=analyze_steps(aid, max_ep=4000, min_ep=None, tag="Ep1-4000", run_dir=base); all_res.append({k:v for k,v in r.items() if k not in ("case_rows","decomp_rows")}); all_case_rows+=r["case_rows"]; all_decomp_rows+=r["decomp_rows"]
        # extra Ep4001-6000 for PPO/DDPG/TD3 only from K12-B continuation logs
        if aid in ("ppo","ddpg","td3"):
            r2=analyze_steps(aid, min_ep=4001, max_ep=6000, tag="Ep4001-6000", run_dir=dc.B_RUNS[aid]); all_res.append({k:v for k,v in r2.items() if k not in ("case_rows","decomp_rows")}); all_case_rows+=r2["case_rows"]; all_decomp_rows+=r2["decomp_rows"]
    dc.write_csv(dc.DATA/"d4_case_metrics.csv", all_case_rows, fields=list(all_case_rows[0].keys()))
    dc.write_csv(dc.DATA/"d4_decomposition.csv", all_decomp_rows, fields=list(all_decomp_rows[0].keys()))
    dc.write_json(dc.DATA/"d4_counterfactual_summary.json", {"time":dc.now_bjt(),"results":all_res,"notes":{
        "case5_note":"Case5 feasible minimum immediate latency resource in same conditional feasible domain is the upper corner (Pmax,Bmax) because service latency strictly decreases with P and B and feasible rectangle is upward-closed; thus numerically identical to Case4 for same MEC and flagged explicitly.",
        "comparison_note":"Case metrics use each case's own feasible samples; improvement/decomposition use common feasible samples across required cases; sample counts/coverage reported. No infeasible action included in feasible means.",
        "proxy_note":"No closed-loop/new navigation tests; no new SR/SLE/reward claimed; frozen-trajectory proxy not computed."}})
    sr_rows,sr_summ=state_regret(args.device)
    dc.write_csv(dc.DATA/"d4_state_regret.csv", sr_rows, fields=list(sr_rows[0].keys()))
    dc.write_json(dc.DATA/"d4_state_regret_summary.json", {"time":dc.now_bjt(),"summary":sr_summ,"rows":sr_rows})
    # report
    L=["# Diagnostic-4: Six-Algorithm Same-State Resource Counterfactual and Latency Regret Decomposition", "", f"- Time: {dc.now_bjt()} (Beijing)", "- Source: real K12-B steps.jsonl.gz decisions; fixed original MEC/state/channel/distance/inference/payload/energy, only changing P and B. Ep1–4000 primary comparison all six; PPO/DDPG/TD3 Ep4001–6000 separately. No closed-loop tests; no new SR/SLE/reward.", "- Case5 (feasible minimum latency resource for same MEC) equals Case4 (Pmax,Bmax) due strict latency monotonicity and upward-closed feasibility; explicitly noted.", ""]
    for res in all_res:
        a=res["algorithm"]; tag=res["tag"]; g=res["groups"]["overall_Ep1-4000" if tag=="Ep1-4000" else "overall_Ep4001-6000"]
        L += [f"## {dc.LABEL[a]} ({tag}) n_steps={res['n_steps']}",
              "- Cases: " + "; ".join(f"{k} n_feas={v['n_feasible']} Lmean={v['service_latency_ms']['mean']:.2f}ms improve(common n={v['n_common_with_case0']})={v['latency_improvement_vs_case0_ms']['mean'] if v['latency_improvement_vs_case0_ms']['mean'] is not None else 'NA'}ms" for k,v in g.items() if k in CASES),
              f"- Decomposition (common feasible n={g['decomposition']['n_common_feasible']}): total={g['decomposition']['total_improvement_ms']['mean']:.3f}ms, power={g['decomposition']['power_contribution_ms']['mean']:.3f}ms ({g['decomposition']['power_contrib_fraction_of_total']:.3f}), bandwidth={g['decomposition']['bandwidth_contribution_ms']['mean']:.3f}ms ({g['decomposition']['bandwidth_contrib_fraction_of_total']:.3f}), sum_identity_max_err={g['decomposition']['sum_contributions_check_max_abs_err']:.3e}, interaction={g['decomposition']['interaction_latency_ms']['mean']:.3f}ms. Case0 recompute errors={res['case0_recompute_check']}.", ""]
    L += ["## Same-state ResourceRegret / AssociationLatencyRegret decomposition (offline_states real states)", "", "| Algorithm | States | Episode range | ResourceRegret mean/median ms | AssociationLatencyRegret mean/median ms | TotalLatencyRegret mean/median ms | Identity max err |", "|---|---:|---|---:|---:|---:|---:|"]
    for aid in ALGOS:
        s=sr_summ[aid]
        def fm(x, k="mean"): return "—" if x.get(k) is None else f"{x[k]:.2f}"
        L.append(f"| {dc.LABEL[aid]} | {s['n_states']} | {s['episode_range']} | {fm(s['ResourceRegret_ms'])} / {fm(s['ResourceRegret_ms'],'median')} | {fm(s['AssociationLatencyRegret_ms'])} / {fm(s['AssociationLatencyRegret_ms'],'median')} | {fm(s['TotalLatencyRegret_ms'])} / {fm(s['TotalLatencyRegret_ms'],'median')} | {s['decomp_identity_max_abs_err']} |")
    L += ["", "- Note: offline_states store real states and masks/bounds but not the historical selected action; for this decomposition the deterministic checkpoint policy action at the saved state/episode is used (flagged). DQN/DDQN/SAC states cover Ep500–4000; PPO/DDPG/TD3 offline_states are only saved for Ep4500–6000 (separate range, not mixed).", ""]
    dc.write_text(dc.REPORTS/"D4_COUNTERFACTUAL_REPORT.md", "\n".join(L)+"\n"); dc.write_text(dc.ROOT/"DIAGNOSTIC4_COUNTERFACTUAL.md", "\n".join(L)+"\n")
    dc.write_json(dc.ROOT/"stages"/"stage5_d4_done.json", {"time":dc.now_bjt(),"elapsed_sec":round(time.time()-t0,1)})
    print("D4_DONE", round(time.time()-t0,1))
if __name__=="__main__": main()
