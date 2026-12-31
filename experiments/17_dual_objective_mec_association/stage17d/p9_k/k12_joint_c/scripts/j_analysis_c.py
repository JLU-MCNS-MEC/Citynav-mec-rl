#!/usr/bin/env python3
"""K12-Joint-C six-group depth ablation basic analysis, stability diagnostics and audits."""
from __future__ import annotations
import argparse, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import j_common as jc, j_export as je, k10_common as k10c
ROUTE=["ppo","ddpg","td3"]
GROUPS={
 "PPO-2x256":{"algo":"ppo","depth":2,"hidden":[256,256],"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["PPO-2x256"]["history_path"]).parent,"note":"K12-A Ep1-4000 + K12-B full-state continuation Ep4001-6000 (merged6000)"},
 "DDPG-3x256":{"algo":"ddpg","depth":3,"hidden":[256,256,256],"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["DDPG-3x256"]["history_path"]).parent,"note":"K12-A Ep1-4000 + K12-B full-state continuation Ep4001-6000 (merged6000)"},
 "TD3-3x256":{"algo":"td3","depth":3,"hidden":[256,256,256],"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["TD3-3x256"]["history_path"]).parent,"note":"K12-A Ep1-4000 + K12-B full-state continuation Ep4001-6000 (merged6000)"},
 "PPO-3x256":{"algo":"ppo","depth":3,"hidden":[256,256,256],"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["ppo"]["run_dir"]),"note":"K12-C fresh continuous Ep0->6000"},
 "DDPG-2x256":{"algo":"ddpg","depth":2,"hidden":[256,256],"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["ddpg"]["run_dir"]),"note":"K12-C fresh continuous Ep0->6000"},
 "TD3-2x256":{"algo":"td3","depth":2,"hidden":[256,256],"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["td3"]["run_dir"]),"note":"K12-C fresh continuous Ep0->6000"},
}
WINDOWS=[(s,min(s+499,6000)) for s in range(1,6001,500)]
METRICS=["reward_mean","reward_std","sr_pct","L_success_ms","L_success_cum_ms","SLE_train","mean_power_w","mean_bandwidth_mhz","power_sat95","bandwidth_sat95","joint_sat95","mean_max_node_share","mean_action_entropy"]
def load_rows(name): return je.load_rows(GROUPS[name]["run_dir"])
def metric_pack(rows,s,e):
    s0=je.summarize_window(rows,s,e); sub=[r for r in rows if s<=int(r.get("episode",0))<=e]; n=s0.get("n",0)
    succ=[r for r in sub if r.get("success")]
    cum=[float(r["D_i_ms"]) for r in succ if r.get("D_i_ms") is not None]
    last=sub[-1] if sub else {}
    exp={k:float(v) for k,v in (last.get("expert_selection_counts") or {}).items()} if isinstance(last.get("expert_selection_counts"),dict) else None
    term=Counter(str(r.get("termination_reason","")) for r in sub)
    out={"n":n,"window_start":s,"window_end":e,"reward_mean":s0.get("reward_mean"),"reward_std":s0.get("reward_std"),"sr_pct":s0.get("sr_pct"),"L_success_ms":s0.get("L_success_ms"),"L_success_cum_ms":float(np.mean(cum)) if cum else None,"SLE_train":s0.get("training_sle"),
         "mean_power_w":s0.get("mean_power_w"),"mean_bandwidth_mhz":s0.get("mean_bandwidth_mhz"),"power_sat95":s0.get("power_sat95"),"bandwidth_sat95":s0.get("bandwidth_sat95"),"joint_sat95":s0.get("joint_sat95"),
         "mean_max_node_share":s0.get("mean_max_node_share"),"mean_action_entropy":s0.get("mean_action_entropy"),"node_entropy_norm":s0.get("node_entropy_norm"),"mean_max_expert_share":s0.get("max_expert_share"),"mean_expert_entropy_norm":s0.get("expert_entropy_norm"),
         "last_lr_actor":last.get("lr_actor"),"last_lr_critic":last.get("lr_critic"),"last_epsilon":last.get("epsilon"),"last_global_step":last.get("global_step"),"last_updates":last.get("updates"),"termination_reasons":json.dumps(dict(term),ensure_ascii=False)}
    try:
        eps,c=je.rolling_series(sub,windows=(200,)); rv=[v for v in c[200]["reward"] if v is not None]; out["M200_first"]=rv[0] if rv else None; out["M200_last"]=rv[-1] if rv else None; out["M200_change"]=rv[-1]-rv[0] if len(rv)>1 else None
    except Exception: out["M200_first"]=out["M200_last"]=out["M200_change"]=None
    return out
def stability(name,rows,bywin):
    last=[r for r in rows if int(r.get("episode",0))>5500]; prev=[r for r in rows if 5001<=int(r.get("episode",0))<=5500]
    m_last=metric_pack(rows,5501,6000); m_prev=metric_pack(rows,5001,5500); full=metric_pack(rows,1,6000)
    # M200 last1000 fluctuation/trend
    tail=[r for r in rows if int(r.get("episode",0))>5000]
    eps,c=je.rolling_series(tail,windows=(200,)); rv=np.array([v for v in c[200]["reward"] if v is not None],np.float64); ev=np.array([eps[i] for i,v in enumerate(c[200]["reward"]) if v is not None],np.float64)
    m200_std=float(np.std(rv)) if len(rv)>1 else None; slope=float(np.polyfit(ev,rv,1)[0]) if len(rv)>1 else None; m200_range=float(rv.max()-rv.min()) if len(rv) else None
    wins=[bywin[name][f"{a}-{b}"] for a,b in WINDOWS]; best=max(wins,key=lambda x:x["reward_mean"] if x["reward_mean"] is not None else -1e9); best_window=f"{best['window_start']}-{best['window_end']}"
    gap=float(best["reward_mean"]-m_last["reward_mean"]) if best["reward_mean"] is not None and m_last["reward_mean"] is not None else None
    # losses/grads
    def arrstat(k):
        vals=[float(r[k]) for r in rows if r.get(k) is not None and isinstance(r.get(k),(int,float)) and math.isfinite(float(r[k]))]
        return {"count":len(vals),"mean":float(np.mean(vals)) if vals else None,"max_abs":float(np.max(np.abs(vals))) if vals else None,"p99_abs":float(np.percentile(np.abs(vals),99)) if vals else None,"last":vals[-1] if vals else None}
    anomalies=sum(1 for r in rows if any(isinstance(r.get(k),(int,float)) and not math.isfinite(float(r[k])) for k in ("episode_reward","loss_pi","loss_q","loss_v","grad_pi","grad_q") if r.get(k) is not None))
    # expert distribution mean over rows
    exp_tot=Counter(); mec_tot=np.zeros(10)
    for r in rows:
        ec=r.get("expert_selection_counts")
        if isinstance(ec,dict):
            for k,v in ec.items(): exp_tot[k]+=int(v)
        ms=r.get("model_selection")
        if isinstance(ms,list) and len(ms)==10:
            for i,v in enumerate(ms): mec_tot[i]+=int(v)
    exp_share={k:exp_tot[k]/max(sum(exp_tot.values()),1) for k in sorted(exp_tot)}; mec_share=mec_tot/max(mec_tot.sum(),1) if mec_tot.sum()>0 else np.zeros(10)
    return {"group":name,"algorithm":GROUPS[name]["algo"],"depth":GROUPS[name]["depth"],"hidden_dims":"x".join(map(str,GROUPS[name]["hidden"])),"source":GROUPS[name]["source"],
        "full6000_reward":full["reward_mean"],"last500_reward":m_last["reward_mean"],"last1000_fluctuation_m200_std":m200_std,"last1000_m200_range":m200_range,"last1000_m200_trend_slope_per_ep":slope,
        "best500_reward":best["reward_mean"],"best500_window":best_window,"best500_minus_last500_reward_gap":gap,
        "last500_minus_prev500_reward":(m_last["reward_mean"]-m_prev["reward_mean"]) if m_last["reward_mean"] is not None and m_prev["reward_mean"] is not None else None,
        "last500_minus_prev500_sr_pct":(m_last["sr_pct"]-m_prev["sr_pct"]) if m_last["sr_pct"] is not None and m_prev["sr_pct"] is not None else None,
        "last500_minus_prev500_latency_ms":(m_last["L_success_ms"]-m_prev["L_success_ms"]) if m_last["L_success_ms"] is not None and m_prev["L_success_ms"] is not None else None,
        "last500_minus_prev500_sle":(m_last["SLE_train"]-m_prev["SLE_train"]) if m_last["SLE_train"] is not None and m_prev["SLE_train"] is not None else None,
        "last500_last1000_resource_stats":m_last,
        "mec_node_share":{str(i):float(mec_share[i]) for i in range(10)},"max_mec_node_share_longrun":float(mec_share.max()),"mec_entropy_norm_longrun":float(-(mec_share[mec_share>0]*np.log(mec_share[mec_share>0])).sum()/math.log(10)) if mec_share.sum()>0 else None,
        "expert_share_longrun":exp_share,"loss_stats":{"loss_pi":arrstat("loss_pi"),"loss_q":arrstat("loss_q"),"loss_v":arrstat("loss_v")},"grad_stats":{"grad_pi":arrstat("grad_pi"),"grad_q":arrstat("grad_q")},"nonfinite_records":anomalies,
        "max_power_frequency_power_exact_max":float(np.mean([1.0 if r.get("power_exact_max") is not None else 0.0 for r in []])) if False else None}
def fmt(x,d=4):
    try: return "—" if x is None or not math.isfinite(float(x)) else f"{float(x):.{d}f}"
    except Exception: return "—"
def pct(x): return "—" if x is None else f"{float(x)*100:.2f}%"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["routeC","all"],default="all"); args=ap.parse_args(); jc.ensure_dirs()
    rows={g:load_rows(g) for g in GROUPS}
    bywin={g:{} for g in GROUPS}
    win_rows=[]; last_rows=[]; last1000=[]; resource_rows=[]
    for g in GROUPS:
        for s,e in WINDOWS:
            m=metric_pack(rows[g],s,e); bywin[g][f"{s}-{e}"]=m
            win_rows.append({"group":g,**{k:v for k,v in m.items() if k!="termination_reasons"}})
        ml=metric_pack(rows[g],5501,6000); m1k=metric_pack(rows[g],5001,6000)
        last_rows.append({"group":g,**{k:v for k,v in ml.items() if k not in ("termination_reasons",)}}); last1000.append({"group":g,**{k:v for k,v in m1k.items() if k!="termination_reasons"}})
        resource_rows.append({"group":g,"mean_power_w":ml["mean_power_w"],"mean_bandwidth_mhz":ml["mean_bandwidth_mhz"],"power_sat95":ml["power_sat95"],"bandwidth_sat95":ml["bandwidth_sat95"],"joint_sat95":ml["joint_sat95"],"power_sat99":ml["power_sat95"],"max_node_share":ml["mean_max_node_share"],"action_entropy":ml["mean_action_entropy"]})
    jc.write_csv(jc.DATA/"all_six_windows_500.csv",win_rows,fieldnames=list(win_rows[0].keys()))
    jc.write_csv(jc.DATA/"all_six_last500_ep5501_6000.csv",last_rows,fieldnames=list(last_rows[0].keys()))
    jc.write_csv(jc.DATA/"all_six_last1000_ep5001_6000.csv",last1000,fieldnames=list(last1000[0].keys()))
    jc.write_csv(jc.DATA/"resource_saturation_last500.csv",resource_rows,fieldnames=list(resource_rows[0].keys()))
    # depth pairs
    pairs=[("PPO","PPO-2x256","PPO-3x256"),("DDPG","DDPG-3x256","DDPG-2x256"),("TD3","TD3-3x256","TD3-2x256")]
    dr=[]
    for a,oldg,newg in pairs:
        o=metric_pack(rows[oldg],5501,6000); n=metric_pack(rows[newg],5501,6000); o1=metric_pack(rows[oldg],5001,6000); n1=metric_pack(rows[newg],5001,6000)
        row={"algorithm":a,"historical_group":oldg,"new_group":newg,"historical_hidden":"x".join(map(str,GROUPS[oldg]["hidden"])),"new_hidden":"x".join(map(str,GROUPS[newg]["hidden"])),"window":"5501-6000"}
        for k in METRICS: row[f"old_{k}"]=o.get(k); row[f"new_{k}"]=n.get(k); row[f"delta_new_minus_old_{k}"]=(n[k]-o[k]) if n.get(k) is not None and o.get(k) is not None else None; row[f"pct_rel_{k}"]=(100*(n[k]-o[k])/abs(o[k])) if n.get(k) is not None and o.get(k) not in (None,0) else None
        for k in METRICS: row[f"old_last1000_{k}"]=o1.get(k); row[f"new_last1000_{k}"]=n1.get(k); row[f"delta_last1000_{k}"]=(n1[k]-o1[k]) if n1.get(k) is not None and o1.get(k) is not None else None
        dr.append(row); print(a,oldg,'->',newg,'dReward',fmt(row.get("delta_new_minus_old_reward_mean")),'dSR',fmt(row.get("delta_new_minus_old_sr_pct"),2),'dLat',fmt(row.get("delta_new_minus_old_L_success_ms"),2),'dSLE',fmt(row.get("delta_new_minus_old_SLE_train")),'dJointSat',fmt(row.get("delta_new_minus_old_joint_sat95"),4))
    jc.write_csv(jc.DATA/"depth_pair_last500_comparison.csv",dr,fieldnames=list(dr[0].keys()))
    # unified depth
    for tag,groups in [("unified_2x256",["PPO-2x256","DDPG-2x256","TD3-2x256"]),("unified_3x256",["PPO-3x256","DDPG-3x256","TD3-3x256"])]:
        rank=[]
        for g in groups:
            m=metric_pack(rows[g],5501,6000); m["group"]=g; m["unified"]=tag; rank.append(m)
        rank.sort(key=lambda x:x["reward_mean"] if x["reward_mean"] is not None else -1e9,reverse=True)
        for i,m in enumerate(rank,1): m["reward_rank"]=i
        jc.write_csv(jc.DATA/f"{tag}_last500.csv",rank,fieldnames=list(rank[0].keys()))
    # stability
    st=[stability(g,rows[g],bywin) for g in GROUPS]; jc.write_csv(jc.DATA/"stability_degradation_diagnostics.csv",[{k:v for k,v in s.items() if not isinstance(v,dict)} for s in st],fieldnames=[k for k,v in st[0].items() if not isinstance(v,dict)])
    jc.write_json_atomic(jc.DATA/"stability_degradation_diagnostics.json",{"time":jc.now_bjt(),"results":st})
    # audits
    mapping=jc.mapping_for_episode(jc.load_mapping()); comp={}; lr={}; rew={}
    for a in ROUTE:
        rr=je.load_rows(Path(jc.CONFIG["algorithms"][a]["run_dir"])); rd=Path(jc.CONFIG["algorithms"][a]["run_dir"]); eps=[int(r.get("episode",-1)) for r in rr]
        task_bad=[int(r.get("episode",0)) for r in rr if str(r.get("task_id"))!=str(mapping[int(r.get("episode",0))].get("task_id"))] if rr else []
        done=jc.read_json(rd/"DONE",{}) or {}; ec=jc.read_json(rd/"effective_config.json",{}) or {}
        comp[a]={"rows":len(rr),"unique":len(set(eps)),"contiguous_1_6000":eps==list(range(1,6001)),"task_mismatch":len(task_bad),"done_episode":done.get("episode"),"fresh_origin":(rd/"fresh_origin.json").exists(),"effective_route":ec.get("route"),"effective_start":ec.get("start_episode"),"effective_end":ec.get("end_episode"),"hidden_dims":ec.get("hidden_dims"),"expected_hidden":jc.CONFIG["algorithms"][a]["hidden_dims"],"history_sha256":jc.sha256_file(rd/"history.jsonl")}
        # lr audit all rows
        bad=0; maxerr=0.0; eps_bad=0
        for r in rr:
            ep=int(r["episode"]); frac=min(max((ep-1)/3999.0,0.0),1.0)
            if a=="ppo": want=5e-4+(1e-4-5e-4)*frac; ea=want; ec_=want
            elif a=="ddpg": ea=ec_=5e-5
            else: ea=ec_=1e-4
            la=r.get("lr_actor"); lc=r.get("lr_critic"); e=max(abs(float(la)-ea) if la is not None else 999, abs(float(lc)-ec_) if lc is not None else 999); maxerr=max(maxerr,e); bad+=int(e>1e-12)
            if a in ("ddpg","td3"):
                eps_want=max(0.05,1.0-0.95*(ep-1)/3999.0); e_eps=float(r.get("epsilon")); eps_bad+=int(abs(e_eps-eps_want)>1e-12)
            else:
                if r.get("epsilon") is not None: eps_bad+=1
        lr[a]={"rows_checked":len(rr),"max_abs_error":maxerr,"bad_rows":bad,"epsilon_bad_rows":eps_bad,"all_exact":bad==0 and eps_bad==0,"last_lr_actor":rr[-1].get("lr_actor"),"last_lr_critic":rr[-1].get("lr_critic"),"last_epsilon":rr[-1].get("epsilon")}
        max_r=0.0; rb=0; miss=0
        for r in rr:
            try:
                direct=k10c.ref_k10a(bool(r["success"]),float(r["D_i_ms"]),int(r["T_i"])); err=abs(float(r["episode_reward"])-direct); max_r=max(max_r,err); rb+=int(err>1e-8)
            except Exception: miss+=1
        rew[a]={"rows":len(rr),"max_abs_error":max_r,"abnormal":rb,"missing":miss,"pass":rb==0 and miss==0}
    # historical traceability
    hist={}; b_comp=jc.read_json(Path(jc.SOURCE_K12B_ROOT)/"audit"/"COMPLETENESS_AND_TASK_SEQUENCE_AUDIT.json",{}) or {}; b_res=b_comp.get("result",{})
    for a in ROUTE:
        g={"ppo":"PPO-2x256","ddpg":"DDPG-3x256","td3":"TD3-3x256"}[a]; rd=GROUPS[g]["run_dir"]; rr=je.load_rows(rd); br=b_res.get(a,{})
        hist[g]={"rows":len(rr),"unique":len(set(int(r["episode"]) for r in rr)),"first_ep":int(rr[0]["episode"]) if rr else None,"last_ep":int(rr[-1]["episode"]) if rr else None,"source_note":GROUPS[g]["note"],"run_dir":str(rd),"history_sha256_now":jc.sha256_file(rd/"history.jsonl"),"history_sha256_B_final_audit":br.get("history_sha256"),"unchanged_vs_B_audit":jc.sha256_file(rd/"history.jsonl")==br.get("history_sha256"),"B_route_b_all_checks_pass":bool(br.get("all_checks_pass")),"B_route_b_prefix_bytes":((br.get("route_b_continuation") or {}).get("prefix") or {}).get("byte_identical_prefix")}
    audits={"time":jc.now_bjt(),"completeness_K12C":comp,"lr_epsilon_K12C":lr,"reward_identity_K12C":rew,"historical_groups_traceability":hist,"all_pass":all(v["contiguous_1_6000"] and v["task_mismatch"]==0 and v["done_episode"]==6000 and v["fresh_origin"] and v["effective_route"]=="C" and v["hidden_dims"]==v["expected_hidden"] for v in comp.values()) and all(v["all_exact"] for v in lr.values()) and all(v["pass"] for v in rew.values()) and all(v["unchanged_vs_B_audit"] for v in hist.values())}
    jc.write_json_atomic(jc.AUDIT/"COMPLETENESS_LR_REWARD_AUDIT.json",audits)
    # summary report metrics
    def rank_line(tag,key,rev=True,d=4):
        lst=[]
        for g in GROUPS:
            m=metric_pack(rows[g],5501,6000); lst.append((g,m.get(key)))
        if rev: lst.sort(key=lambda x:x[1] if x[1] is not None else -1e9,reverse=True)
        else: lst.sort(key=lambda x:x[1] if x[1] is not None else 1e9)
        return " > ".join(f"{g} {fmt(v,d)}" for g,v in lst)
    L=["# K12-Joint-C Analysis Summary (Six Depth Groups, Full 6000 Episodes)", "",f"- Time: {jc.now_bjt()} (Beijing)","- Running status: completed; progress: all three new algorithms 6000/6000 each and 18000/18000 total (100%); six depth groups full Ep1–6000 analyzed; ETA: deliverable complete (no further training).","- Six groups: PPO/DDPG/TD3 × two network depths. Historical groups = K12-Joint-A Ep1–4000 + K12-Joint-B full-state continuation Ep4001–6000 (merged6000); new K12-C groups = continuous fresh Ep0→6000. Training-only basic statistics; no closed-loop.", "",
       "## Final last-500 (Ep5501–6000) ranking", "", f"- Reward: {rank_line('','reward_mean')}", f"- SR%: {rank_line('','sr_pct')}", f"- L_success(ms): {rank_line('','L_success_ms',rev=False, d=2)}", f"- SLE_train: {rank_line('','SLE_train')}", f"- JointSat95: {rank_line('','joint_sat95',d=4)}", "",
       "| Group | Depth | Source | Last500 Reward | Reward std | SR% | L(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |","|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        m=metric_pack(rows[g],5501,6000); L.append(f"| {g} | {GROUPS[g]['depth']} | {GROUPS[g]['source']} | {fmt(m['reward_mean'])} | {fmt(m['reward_std'])} | {fmt(m['sr_pct'],2)} | {fmt(m['L_success_ms'],2)} | {fmt(m['SLE_train'])} | {fmt(m['mean_power_w'])} | {fmt(m['mean_bandwidth_mhz'],3)} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {fmt(m['mean_max_node_share'],3)} | {fmt(m['mean_action_entropy'],3)} |")
    L += ["", "## Depth-pair changes (new minus historical, Ep5501–6000)", ""]
    for r in dr:
        L.append(f"- {r['algorithm']}: {r['historical_group']}→{r['new_group']}: Reward Δ{fmt(r['delta_new_minus_old_reward_mean'])}, SR Δ{fmt(r['delta_new_minus_old_sr_pct'],2)} pp, L_success Δ{fmt(r['delta_new_minus_old_L_success_ms'],2)} ms, SLE Δ{fmt(r['delta_new_minus_old_SLE_train'])}, MeanP Δ{fmt(r['delta_new_minus_old_mean_power_w'])}, MeanB Δ{fmt(r['delta_new_minus_old_mean_bandwidth_mhz'],3)}, JointSat95 Δ{fmt(r['delta_new_minus_old_joint_sat95'],4)}.")
    L += ["", "## Unified depth groups", "", "- All 2×256: "+rank_line('','reward_mean')+" (all six shown above; unified tables in data/unified_2x256_last500.csv vs unified_3x256_last500.csv)", "- All 3×256: see data/unified_3x256_last500.csv", "", "## Audits", "", f"- Completeness/LR/epsilon/reward/historical traceability all_pass={audits['all_pass']}; details `audit/COMPLETENESS_LR_REWARD_AUDIT.json`."]
    jc.write_text_atomic(jc.REPORTS/"ANALYSIS_SIX_GROUP_SUMMARY.md","\n".join(L)+"\n")
    print(json.dumps({"ok":True,"mode":args.mode,"audit_all_pass":audits["all_pass"],"stages":{a:{"lr_exact":lr[a]["all_exact"],"reward_pass":rew[a]["pass"]["pass"] if isinstance(rew[a]["pass"],dict) else rew[a]["pass"]} for a in ROUTE}},ensure_ascii=False))
if __name__=="__main__": main()
