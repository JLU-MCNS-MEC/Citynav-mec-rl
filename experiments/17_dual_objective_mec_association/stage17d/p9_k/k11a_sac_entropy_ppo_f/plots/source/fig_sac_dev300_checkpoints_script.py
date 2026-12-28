#!/usr/bin/env python3
"""Real-data analysis of SAC Dev-300 checkpoint diagnostics and TD3 full 2498 Val-Seen evaluation."""
from __future__ import annotations
import argparse, csv, gzip, json, math, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_metrics as sm

CFG=sc.CONFIG
DPI=300
COL={"eta03":"#0072B2","eta05":"#009E73","eta07":"#D55E00"}
LAB={"eta03":"SAC eta=0.3","eta05":"SAC eta=0.5 (old read-only)","eta07":"SAC eta=0.7"}
TASKS={"eta03":CFG["sac"]["tasks"][0],"eta07":CFG["sac"]["tasks"][1]}

def load_jsonl(p):
    out=[]; pp=Path(p)
    if not pp.exists(): return out
    with open(pp,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except Exception: pass
    return out

def _cum(x):
    return sm.fnum(x.get("success_cumulative_e2e_ms", x.get("cumulative_e2e_ms", x.get("cumulative_e2e_latency_ms", x.get("cumulative_latency_ms")))))

def eval_dir_for(key, ep):
    tid="sac_entropy_03" if key=="eta03" else "sac_entropy_07"
    return sc.SERVER_ROOT/"eval"/f"{tid}_dev300_ep{ep}"

def sac_dev300():
    sc.ensure_dirs()
    rows=[]; details={}
    for key in ("eta03","eta05","eta07"):
        for ep in (3000,3500,4000):
            if key=="eta05":
                p=Path(CFG["td3"]["old_dev300_complete_dir"] if False else "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_final/dev300/complete")/f"sac_ep{ep}.json"
                d=sc.read_json(p,None) or {}
                met=d.get("metrics") or {}
                ok=bool(d.get("audit_pass"))
                r={"eta_key":key,"eta":0.5,"label":LAB[key],"episode":ep,"source":"historical baseline eta=0.5 read-only (k11a_baseline_final)",
                   "status":"done_historical_readonly" if ok else "missing_or_invalid","done":ok,
                   "n":met.get("n"),"n_success":met.get("n_success"),"sr_pct":met.get("sr_pct"),
                   "avg_reward":met.get("avg_reward"),"L_success_ms":met.get("success_avg_single_step_latency_ms"),
                   "C_success_ms":met.get("success_avg_cumulative_latency_ms"),
                   "SLE_swse":met.get("swse"),"lcsr_120_pct":met.get("lcsr_120_pct"),
                   "reward_success_contrib":met.get("reward_success_contrib"),"reward_failure_contrib":met.get("reward_failure_contrib"),
                   "checkpoint_path":d.get("checkpoint_path"),"checkpoint_sha256":d.get("checkpoint_sha256"),
                   "complete_json":str(p)}
                rows.append(r); details[f"{key}_{ep}"]={"summary":r,"complete_keys":list(d.keys())}
            else:
                od=eval_dir_for(key,ep); comp=sc.read_json(od/"complete.json",None) or {}
                state=sc.read_json(od/"state.json",{}) or {}
                jp=od/"journal.jsonl"; n=sc.count_lines(jp) if jp.exists() else 0
                met=comp.get("metrics") or {}
                done=bool((od/"DONE").exists() and comp.get("audit_pass"))
                # partial computed from journal for visibility; never disguised as final
                pmet={}
                jrows=load_jsonl(jp) if not done else []
                if jrows:
                    pmet=sm.compute_metrics_simple(jrows) if hasattr(sm,"compute_metrics_simple") else {}
                r={"eta_key":key,"eta":0.3 if key=="eta03" else 0.7,"label":LAB[key],"episode":ep,
                   "source":f"new eval {od}","status":("done" if done else ("running" if state.get("completed_tasks",0)>0 else "pending")),
                   "done":done,"n_completed":n,"n_expected":300,"n":met.get("n",n if n else None),
                   "n_success":met.get("n_success"),"sr_pct":met.get("sr_pct"),
                   "avg_reward":met.get("avg_reward"),"L_success_ms":met.get("success_avg_single_step_latency_ms"),
                   "C_success_ms":met.get("success_avg_cumulative_latency_ms"),
                   "SLE_swse":met.get("swse"),"lcsr_120_pct":met.get("lcsr_120_pct"),
                   "reward_success_contrib":met.get("reward_success_contrib"),"reward_failure_contrib":met.get("reward_failure_contrib"),
                   "checkpoint_path":comp.get("checkpoint_path"),"checkpoint_sha256":comp.get("checkpoint_sha256"),
                   "complete_json":str(od/"complete.json"),"audit_pass":comp.get("audit_pass") if comp else None}
                if done and n==300:
                    # recompute from journal to verify values are real and consistent
                    jrows=load_jsonl(jp)
                    rv=[sm.fnum(x.get("reward",x.get("actual_episode_reward"))) for x in jrows]; rv=[x for x in rv if x is not None]
                    succ=[x for x in jrows if x.get("success")]; sr=len(succ)/len(jrows)
                    Ls=[sm.fnum(x.get("success_single_step_latency_ms",x.get("avg_single_step_latency_ms"))) for x in succ]; Ls=[x for x in Ls if x is not None]
                    Cs=[_cum(x) for x in succ]; Cs=[x for x in Cs if x is not None]
                    L=float(np.mean(Ls)) if Ls else None; C=float(np.mean(Cs)) if Cs else None
                    r["recomputed_from_journal"]={"n":len(jrows),"avg_reward":float(np.mean(rv)) if rv else None,"sr_pct":sr*100,
                        "L_success_ms":L,"C_success_ms":C,"SLE_swse":(sr*(1-0.9*L/400.0) if L is not None else None)}
                    r["audit_consistency"]={"avg_reward_abs_diff":abs((r["avg_reward"] or 0)-(r["recomputed_from_journal"]["avg_reward"] or 0)) if r["avg_reward"] is not None and r["recomputed_from_journal"]["avg_reward"] is not None else None,
                        "SLE_abs_diff":abs((r["SLE_swse"] or 0)-(r["recomputed_from_journal"]["SLE_swse"] or 0)) if r["SLE_swse"] is not None and r["recomputed_from_journal"]["SLE_swse"] is not None else None}
                rows.append(r); details[f"{key}_{ep}"]={"summary":r,"state":state,"dir":str(od)}
    # rankings / best
    done_rows=[r for r in rows if r.get("done")]
    best_by_eta={}
    for key in ("eta03","eta05","eta07"):
        rr=[r for r in rows if r["eta_key"]==key and r.get("done")]
        if rr:
            best_reward=max(rr,key=lambda x:x["avg_reward"])
            best_sr=max(rr,key=lambda x:x["sr_pct"])
            best_sle=max(rr,key=lambda x:x["SLE_swse"])
            best_by_eta[key]={"best_by_avg_reward_episode":best_reward["episode"],"best_by_avg_reward":best_reward["avg_reward"],
                              "best_by_sr_episode":best_sr["episode"],"best_by_sr_pct":best_sr["sr_pct"],
                              "best_by_sle_episode":best_sle["episode"],"best_by_sle":best_sle["SLE_swse"]}
    all_done=all(r.get("done") for r in rows)
    best_overall=None
    if done_rows:
        # primary ranking by unrounded Dev-300 avg reward (diagnostic only, SAC not formal C1 ranking)
        br=max(done_rows,key=lambda x:x["avg_reward"])
        best_overall={"eta_key":br["eta_key"],"eta":br["eta"],"episode":br["episode"],"avg_reward":br["avg_reward"],"sr_pct":br["sr_pct"],
                      "L_success_ms":br["L_success_ms"],"SLE_swse":br["SLE_swse"],"note":"SAC diagnostic only; SAC not in formal C1 ranking"}
    obj={"generated":sc.now_bjt(),"all_done":all_done,"rows":rows,"best_by_eta":best_by_eta,"best_overall_avg_reward":best_overall,
         "protocol":{"split":"Dev-300 deterministic diagnostic; same task set/manifest; no sharding; no Val-Seen/Val-Unseen/Test for SAC",
                     "eta05_reused_old_valid":True,"eta05_source":"k11a_baseline_final/dev300/complete/sac_ep{3000,3500,4000}.json (read-only; audit_pass verified)"}}
    sc.write_json_atomic(sc.DATA/"sac_dev300_metrics.json",obj)
    fields=["eta_key","eta","episode","label","status","done","n","n_completed","n_success","avg_reward","sr_pct","L_success_ms","C_success_ms","SLE_swse","lcsr_120_pct","reward_success_contrib","reward_failure_contrib","checkpoint_path","checkpoint_sha256","source","audit_pass"]
    sc.write_csv(sc.DATA/"sac_dev300_metrics.csv",rows,fieldnames=fields)
    # report
    L=["# K11-A SAC Target-Entropy Sensitivity — Dev-300 Checkpoint Diagnostics","",f"- Generated: {sc.now_bjt()}",
       "- Split: full Dev-300 deterministic diagnostic (300 tasks, same manifest; no sharding; NOT Val-Seen/Val-Unseen/Test).",
       "- New η=0.3/0.7 checkpoints Ep3000/3500/4000 evaluated in this supplement; η=0.5 old valid results reused read-only from k11a_baseline_final (not retrained/overwritten).",
       f"- All 9 diagnostic rows complete: **{all_done}**.","",
       "## Metrics table","",
       "| eta | checkpoint ep | source | status | AvgReward | SR% | success L(ms) | success C(ms) | SLE/SWSE | LCSR120% | audit_pass |",
       "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['eta']} | {r['episode']} | {'old read-only' if r['eta_key']=='eta05' else 'new'} | {r['status']} | {r['avg_reward']} | {r['sr_pct']} | {r['L_success_ms']} | {r['C_success_ms']} | {r['SLE_swse']} | {r['lcsr_120_pct']} | {r.get('audit_pass', r.get('done'))} |")
    L += ["","## Best checkpoint per eta (diagnostic only; SAC not in formal C1 ranking)",""]
    for k,v in best_by_eta.items():
        L.append(f"- **{k}**: {json.dumps(v,ensure_ascii=False)}")
    L += [f"- Overall max Dev-300 AvgReward row: {json.dumps(best_overall,ensure_ascii=False)}","",
          "## Metric definitions & source verification","",
          "- AvgReward = mean per-task original K10-A episode reward over 300 Dev-300 tasks; SR = success/tasks; success L = mean per-success-task single-step latency; success C = mean per-success-task cumulative latency; SLE/SWSE = SR*(1-0.9*L/400) (SR as 0–1).",
          "- New eval completion JSONs include independent audit_pass flags; recomputed-from-journal values and absolute diffs are stored in `data/sac_dev300_metrics.json`."]
    sc.write_text_atomic(sc.REPORTS/"SAC_DEV300_DIAGNOSTICS.md","\n".join(L))
    # plot only when all done
    plot_meta=None
    if all_done:
        src=[]; vals_by={}
        for key in ("eta03","eta05","eta07"):
            rr=[r for r in rows if r["eta_key"]==key and r["episode"] in (3000,3500,4000)]
            rr=sorted(rr,key=lambda x:x["episode"])
            vals_by[key]={"episode":[r["episode"] for r in rr],"avg_reward":[r["avg_reward"] for r in rr],
                          "sr_pct":[r["sr_pct"] for r in rr],"SLE_swse":[r["SLE_swse"] for r in rr],"C_success_ms":[r["C_success_ms"] for r in rr]}
            for r in rr:
                src.append({"eta_key":key,"eta":r["eta"],"episode":r["episode"],"avg_reward":r["avg_reward"],"sr_pct":r["sr_pct"],
                            "L_success_ms":r["L_success_ms"],"C_success_ms":r["C_success_ms"],"SLE_swse":r["SLE_swse"],"source":r["source"]})
        srcp=sc.SRC/"fig_sac_dev300_checkpoints_source.csv"
        sc.write_csv(srcp,src,fieldnames=["eta_key","eta","episode","avg_reward","sr_pct","L_success_ms","C_success_ms","SLE_swse","source"])
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,"axes.grid":True,"grid.color":"#D9D9D9","grid.alpha":0.8,"lines.linewidth":1.6,"figure.facecolor":"white","savefig.facecolor":"white"})
        fig,axes=plt.subplots(1,3,figsize=(16.0,4.8))
        metrics=[("avg_reward","AvgReward"),("sr_pct","SR (%)"),("SLE_swse","SLE / SWSE")]
        for ai,(mk,title) in enumerate(metrics):
            ax=axes[ai]
            for key in ("eta03","eta05","eta07"):
                v=vals_by[key]
                ax.plot(v["episode"],v[mk],color=COL[key],lw=1.6,marker="o",ms=5,linestyle="-",label=LAB[key])
            ax.set_xticks([3000,3500,4000]); ax.set_xlabel("Checkpoint episode"); ax.set_ylabel(title); ax.set_title(f"({'abc'[ai]}) {title}")
        axes[0].legend(loc="best",fontsize=8)
        fig.suptitle("K11-A SAC target-entropy sensitivity — Dev-300 checkpoint diagnostics (η=0.3/0.7 new; η=0.5 old read-only)",fontsize=10)
        fig.tight_layout()
        png=sc.PLOTS/"fig_sac_dev300_checkpoints.png"; pdf=sc.PLOTS/"fig_sac_dev300_checkpoints.pdf"
        fig.savefig(png,dpi=DPI,bbox_inches="tight",facecolor="white"); fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
        try:
            shutil.copy2(Path(__file__), sc.SRC/"fig_sac_dev300_checkpoints_script.py")
            shutil.copy2(HERE/"sf_metrics.py", sc.SRC/"sf_metrics.py")
        except Exception: pass
        plot_meta={"png":str(png),"pdf":str(pdf),"source_csv":str(srcp),"script":str(sc.SRC/"fig_sac_dev300_checkpoints_script.py"),"dpi":DPI}
        sc.write_json_atomic(sc.PLOTS/"fig_sac_dev300_checkpoints_manifest.json",plot_meta)
    return {"all_done":all_done,"n_done":sum(1 for r in rows if r.get("done")),"n_total":len(rows),"report":str(sc.REPORTS/"SAC_DEV300_DIAGNOSTICS.md"),"plot":plot_meta}

def td3_val_seen():
    out_dir=Path(CFG["td3"]["val_seen_new_dir"])
    jp=out_dir/"journal.jsonl"; comp=sc.read_json(out_dir/"complete.json",None) or {}
    rows=load_jsonl(jp)
    done=bool((out_dir/"DONE").exists() and comp.get("audit_pass") and len(rows)==2498)
    met=comp.get("metrics") or {}
    def f(x):
        v=sm.fnum(x); return v
    # distribution variables
    node_counts=Counter(); exp_counts=Counter(); node_keys=[str(i) for i in range(10)]
    expert_order=list(CFG["expert_order"])
    per=[]
    for r in rows:
        mc=r.get("selected_mec_counts") or r.get("mec_selection_counts") or r.get("mec_node_selection_counts") or {}
        ec=r.get("expert_selection_counts") or r.get("expert_selection") or {}
        cnt={str(k):int(v) for k,v in (mc.items() if isinstance(mc,dict) else [])}
        ecnt={str(k):int(v) for k,v in (ec.items() if isinstance(ec,dict) else [])}
        for k,v in cnt.items(): node_counts[k]+=v
        for k,v in ecnt.items(): exp_counts[k]+=v
        tot=sum(cnt.values()); p=np.array([cnt.get(k,0) for k in node_keys],dtype=float)
        if tot>0:
            p=p/tot; nz=p[p>0]; ent=float(-(nz*np.log(nz)).sum()/np.log(10)) if len(p)>1 else 0.0
            maxsh=float(p.max())
        else: ent=None; maxsh=None
        etot=sum(ecnt.values()); pe=np.array([ecnt.get(k,0) for k in expert_order],dtype=float)
        if etot>0:
            pe=pe/etot; nze=pe[pe>0]; eent=float(-(nze*np.log(nze)).sum()/np.log(len(expert_order))) if len(pe)>1 else 0.0; emax=float(pe.max())
        else: eent=None; emax=None
        row={"task_id":r.get("task_id"),"task_index":r.get("task_index"),"map_id":r.get("map_id"),
             "success":int(bool(r.get("success"))),"reward":f(r.get("reward",r.get("actual_episode_reward"))),
             "success_single_step_latency_ms":f(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) if r.get("success") else None,
             "success_cumulative_latency_ms":_cum(r) if r.get("success") else None,
             "decision_steps":r.get("decision_steps",r.get("navigation_steps")),
             "action_distribution_entropy_normalized":ent,"max_node_share":maxsh,
             "expert_distribution_entropy_normalized":eent,"expert_max_share":emax,
             "selected_mec_counts":json.dumps(cnt,ensure_ascii=False),"expert_selection_counts":json.dumps(ecnt,ensure_ascii=False)}
        per.append(row)
    n=len(rows)
    nsucc=sum(1 for r in rows if r.get("success"))
    def vals(key):
        v=[f(r.get(key)) for r in rows]; return [x for x in v if x is not None]
    rv=vals("reward") or vals("actual_episode_reward")
    succ=[r for r in rows if r.get("success")]
    Ls=[f(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) for r in succ]
    Ls=[x for x in Ls if x is not None]
    Cs=[_cum(r) for r in succ]
    Cs=[x for x in Cs if x is not None]
    sr=(nsucc/n) if n else None; L=float(np.mean(Ls)) if Ls else None; C=float(np.mean(Cs)) if Cs else None
    sle=sr*(1.0-0.9*L/400.0) if sr is not None and L is not None else None
    tot_nodes=sum(node_counts.values()); tot_exp=sum(exp_counts.values())
    node_share={k:(node_counts.get(k,0)/tot_nodes if tot_nodes else None) for k in node_keys}
    exp_share={k:(exp_counts.get(k,0)/tot_exp if tot_exp else None) for k in expert_order}
    pglobal=np.array([node_counts.get(k,0) for k in node_keys],dtype=float)
    if tot_nodes>0:
        pglobal=pglobal/pglobal.sum(); nz=pglobal[pglobal>0]; global_ent=float(-(nz*np.log(nz)).sum()/np.log(10)) if len(pglobal)>1 else 0.0; global_max=float(pglobal.max())
    else: global_ent=None; global_max=None
    ents=[x["action_distribution_entropy_normalized"] for x in per if x["action_distribution_entropy_normalized"] is not None]
    maxs=[x["max_node_share"] for x in per if x["max_node_share"] is not None]
    eents=[x["expert_distribution_entropy_normalized"] for x in per if x["expert_distribution_entropy_normalized"] is not None]
    summary={"generated":sc.now_bjt(),"done":done,"split":"val_seen (full 2498, no sharding, deterministic)",
             "checkpoint_episode":int(CFG["td3"]["candidate_episodes"][0]),"checkpoint_path":CFG["td3"]["checkpoints"]["3500"],
             "checkpoint_sha256":comp.get("checkpoint_sha256") or "767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433",
             "n_rows":n,"n_expected":2498,"n_success":nsucc,"n_failure":n-nsucc,
             "avg_reward":float(np.mean(rv)) if rv else None,"sr":sr,"sr_pct":(sr*100 if sr is not None else None),
             "success_avg_single_step_latency_ms":L,"success_avg_cumulative_latency_ms":C,
             "SLE_swse":sle,"complete_metrics":{k:met.get(k) for k in ("n","n_success","avg_reward","sr","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","swse","lcsr_120","lcsr_120_pct") if met},
             "audit_pass":comp.get("audit_pass") if comp else None,
             "distribution":{"mec_node_counts":{k:node_counts.get(k,0) for k in node_keys},"mec_node_share":node_share,
                             "mec_global_action_entropy_normalized":global_ent,"mec_global_max_share":global_max,
                             "mec_per_task_action_entropy_normalized_mean":float(np.mean(ents)) if ents else None,
                             "mec_per_task_max_node_share_mean":float(np.mean(maxs)) if maxs else None,
                             "mec_per_task_max_node_share_max":float(np.max(maxs)) if maxs else None,
                             "expert_counts":{k:exp_counts.get(k,0) for k in expert_order},"expert_share":exp_share,
                             "expert_per_task_entropy_normalized_mean":float(np.mean(eents)) if eents else None,
                             "entropy_definition":"normalized Shannon entropy H/log(K) over task decision counts (K=10 MEC nodes; expert K=5)"},
             "source_journal":str(jp),"complete_json":str(out_dir/"complete.json"),
             "consistency_with_complete":{"avg_reward_abs_diff":abs((float(np.mean(rv)) if rv else 0)-(met.get("avg_reward",0) or 0)) if rv and met else None,
                                           "sr_abs_diff":abs((sr or 0)-(met.get("sr",0) or 0)) if sr is not None and met else None,
                                           "SLE_abs_diff":abs((sle or 0)-(met.get("swse",0) or 0)) if sle is not None and met else None}}
    sc.write_json_atomic(sc.DATA/"td3_val_seen_ep3500_summary.json",summary)
    # old ep1000 reference read-only
    oldp=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_final/val_seen/complete/td3.json")
    old=sc.read_json(oldp,None) or {}
    old_met=old.get("metrics") or {}
    old_ref={"source":str(oldp),"job_id":old.get("job_id"),"checkpoint_episode":old.get("checkpoint_episode"),
             "checkpoint_path":old.get("checkpoint_path"),"n_rows":old.get("n_rows"),"audit_pass":old.get("audit_pass"),
             "avg_reward":old_met.get("avg_reward"),"sr_pct":old_met.get("sr_pct"),
             "success_avg_single_step_latency_ms":old_met.get("success_avg_single_step_latency_ms"),
             "success_avg_cumulative_latency_ms":old_met.get("success_avg_cumulative_latency_ms"),
             "SLE_swse":old_met.get("swse"),"note":"old Ep1000 Val-Seen read-only reference; stored separately; not overwritten"}
    sc.write_json_atomic(sc.DATA/"td3_val_seen_ep1000_old_reference.json",old_ref)
    # full per-task export
    per_path=sc.ROOT/"td3_c1_late"/"val_seen_2498_ep3500_per_task.csv.gz"
    if per and done:
        fields=list(per[0].keys())
        sc.write_csv(per_path,per,fieldnames=fields,gzip_out=True)
    # summary CSV
    sc.write_csv(sc.DATA/"td3_val_seen_ep3500_summary.csv",[{
        "checkpoint_episode":3500,"checkpoint_path":summary["checkpoint_path"],"checkpoint_sha256":summary["checkpoint_sha256"],
        "n_rows":n,"n_success":nsucc,"avg_reward":summary["avg_reward"],"sr_pct":summary["sr_pct"],
        "success_avg_single_step_latency_ms":L,"success_avg_cumulative_latency_ms":C,"SLE_swse":sle,
        "max_node_share_mean":summary["distribution"]["mec_per_task_max_node_share_mean"],
        "action_entropy_normalized_mean":summary["distribution"]["mec_per_task_action_entropy_normalized_mean"],
        "done":done,"audit_pass":summary["audit_pass"]}])
    # audit/source true reason reference
    audit=sc.read_json(sc.AUDIT/"td3_checkpoint_consistency_audit.json",{}) or {}
    sel=sc.read_json(sc.ROOT/"td3_c1_late"/"TD3_C1_LATE_SELECTION.json",{}) or {}
    L=["# K11-A TD3 Late C1 Re-Screen + New Full 2498 Val-Seen (Episode 3500)","",f"- Generated: {sc.now_bjt()}",
       "- **Independent new evaluation**: `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500` (no sharding; full 2498 Val-Seen). Not the old Ep1000 evaluation; old results remain untouched.",
       f"- Completion status: done={done}, rows={n}/2498, audit_pass={summary['audit_pass']}. If not done, values are partial real observations and not final.","",
       "## 1. Why the six Dev-300 candidate results were identical (truth, audited)","",
       "- All six checkpoints (Ep3500/4000/4500/5000/5500/6000) passed 12 consistency checks (`audit/td3_checkpoint_consistency_audit.json`): files/SHAs differ; actor-policy parameter hashes/weights differ; deterministic logits differ across checkpoints; but **argmax action agreement is 100%** across the probed states and **per-task Dev-300 values/journal rows equal**; every Dev-300 decision selected the same MEC node (max_node_share=1.0), so all six Dev-300 metrics are identical (AvgReward=0.6229209586567609, SR=46.3333333333%, success mean single-step latency=139.35846045125663 ms, SLE≈0.3180521383128984).",
       f"- Late-training action concentration was also real: episodes 5501–6000 mean max_node_share={audit.get('training_concentration',{}).get('episodes_5501_6000_max_node_share_mean')} (audit `training_concentration`).",
       f"- Selection rule C1_LATE_3500_6000 (candidates strictly 3500..6000; exclude <=3000; max unrounded Dev-300 AvgReward; then SR, latency, earlier episode; no Val-Seen/SLE selection): all rewards tied, all SR/latency tied -> **earlier episode 3500 selected**; checkpoint `{summary['checkpoint_path']}`; SHA256 `{summary['checkpoint_sha256']}`.","",
       "## 2. New full 2498 Val-Seen results (Episode 3500)","",
       "| Metric | New Ep3500 Val-Seen (real) | Old Ep1000 Val-Seen reference (read-only) |",
       "|---|---:|---:|",
       f"| Rows | {n}/2498 | {old_ref.get('n_rows')} |",
       f"| AvgReward | {summary['avg_reward']} | {old_ref.get('avg_reward')} |",
       f"| SR% | {summary['sr_pct']} | {old_ref.get('sr_pct')} |",
       f"| success single-step latency (ms) | {L} | {old_ref.get('success_avg_single_step_latency_ms')} |",
       f"| success cumulative latency (ms) | {C} | {old_ref.get('success_avg_cumulative_latency_ms')} |",
       f"| SLE / SWSE | {sle} | {old_ref.get('SLE_swse')} |",
       f"| audit_pass | {summary['audit_pass']} | {old_ref.get('audit_pass')} |","",
       "### Distribution diagnostics (from full per-task journal counts)","",
       f"- MEC node share: {json.dumps(node_share,ensure_ascii=False)}",
       f"- MEC global action entropy (normalized H/log10)={global_ent}; global max share={global_max}",
       f"- Per-task normalized action entropy mean={summary['distribution']['mec_per_task_action_entropy_normalized_mean']}; per-task max node share mean/max={summary['distribution']['mec_per_task_max_node_share_mean']}/{summary['distribution']['mec_per_task_max_node_share_max']}",
       f"- Expert share: {json.dumps(exp_share,ensure_ascii=False)}; expert per-task normalized entropy mean={summary['distribution']['expert_per_task_entropy_normalized_mean']}",
       (f"- Full per-task results: `{per_path}` (CSV gzip, {n} rows)" if done else f"- Full per-task export pending completion (currently {n}/2498 rows; not finalized in Git)."),"",
       "## 3. Metric consistency","",
       f"- Independent recomputation vs complete.json: {json.dumps(summary['consistency_with_complete'],ensure_ascii=False)}",
       f"- Complete metrics snapshot: {json.dumps(summary['complete_metrics'],ensure_ascii=False)}",
       "- Note: SLE/SWSE is the K10-A/K11-A success-latency-effective metric; it is not a reward or C1 selection criterion. Definitions: AvgReward over original task rewards; SR=success/n; success latency averaged over successful tasks only.",""]
    sc.write_text_atomic(sc.REPORTS/"TD3_VAL_SEEN_EP3500_REPORT.md","\n".join(L))
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--part",choices=["all","sac","td3"],default="all"); args=ap.parse_args()
    sc.ensure_dirs(); out={}
    if args.part in ("all","sac"): out["sac_dev300"]=sac_dev300()
    if args.part in ("all","td3"): out["td3_val_seen"]=td3_val_seen()
    print(json.dumps(out,ensure_ascii=False,default=str))

if __name__=="__main__": main()
