#!/usr/bin/env python3
"""SAC target-entropy sensitivity (eta=0.3/0.7 vs read-only eta=0.5 first 4000) analysis.
Produces real-data JSON/CSV/Markdown + 1x2 M100/M200 reward comparison figure (PNG 300dpi + PDF + CSV + script).
"""
from __future__ import annotations
import argparse, json, math, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_metrics as sm

CFG=sc.CONFIG
DPI=int(sc.CONFIG.get("figures",{}).get("dpi",300)) if isinstance(sc.CONFIG.get("figures"),dict) else 300
COL={"eta03":"#0072B2","eta05":"#009E73","eta07":"#D55E00"}
LAB={"eta03":"SAC eta=0.3 (K11-A-SAC-Entropy03)","eta05":"SAC eta=0.5 baseline (read-only first 4000)","eta07":"SAC eta=0.7 (K11-A-SAC-Entropy07)"}

def read_raw_rows(path, limit=None):
    out=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except Exception: continue
            if limit and len(out)>=limit: break
    return out

def updates_stats(path):
    """Stream updates_diag.jsonl and compute exact update-level diagnostics."""
    if not Path(path).exists(): return {"available":False}
    keys=("loss_q1","loss_q2","loss_alpha","entropy","sac_target_entropy","actor_max_prob",
          "feasible_action_count_mean","feasible_action_count_min","mean_q1","mean_q2",
          "mean_bellman_target","critic_td_error","td_error_q1","td_error_q2","q_action_range")
    sums={k:0.0 for k in keys}; cnt={k:0 for k in keys}
    n=0; lo=hi=hit=0; maxprob=0.0
    last=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            n+=1
            def b(v): return str(v).strip().lower() in ("true","1")
            lo+=1 if b(r.get("alpha_clamp_low")) else 0
            hi+=1 if b(r.get("alpha_clamp_high")) else 0
            hit+=1 if (b(r.get("alpha_clamp_low")) or b(r.get("alpha_clamp_high")) or b(r.get("alpha_bound_hit"))) else 0
            for k in keys:
                v=sm.fnum(r.get(k))
                if v is not None: sums[k]+=v; cnt[k]+=1
            # keep last 10000 updates for recent window
            last.append(r)
            if len(last)>10000: last.pop(0)
    def summarize(rows):
        out={"n_updates":len(rows)}
        for k in keys:
            vv=[sm.fnum(x.get(k)) for x in rows if sm.fnum(x.get(k)) is not None]
            if vv:
                out[k+"_mean"]=float(np.mean(vv)); out[k+"_min"]=float(np.min(vv)); out[k+"_max"]=float(np.max(vv))
        lohi=[x for x in rows if str(x.get("alpha_clamp_low")).lower()=="true" or str(x.get("alpha_clamp_high")).lower()=="true" or str(x.get("alpha_bound_hit")).lower()=="true"]
        out["alpha_bound_hit_updates"]=len(lohi); out["alpha_bound_hit_ratio"]=(len(lohi)/len(rows) if rows else None)
        out["alpha_clamp_low_updates"]=sum(1 for x in rows if str(x.get("alpha_clamp_low")).lower()=="true")
        out["alpha_clamp_high_updates"]=sum(1 for x in rows if str(x.get("alpha_clamp_high")).lower()=="true")
        return out
    allst=summarize(last)  # actually recent window; add full stats below
    full={"n_updates":n,"alpha_clamp_low_updates":lo,"alpha_clamp_high_updates":hi,"alpha_bound_hit_updates":hit,
          "alpha_clamp_low_ratio":lo/n if n else None,"alpha_clamp_high_ratio":hi/n if n else None,"alpha_bound_hit_ratio":hit/n if n else None}
    for k in keys:
        if cnt[k]: full[k+"_mean"]=sums[k]/cnt[k]; full[k+"_n"]=cnt[k]
    return {"available":True,"all_updates":full,"recent_window_updates":allst}

def expert_mec_distribution(raw_rows, a, b):
    sub=[r for r in raw_rows if a<=int(r.get("episode",0))<=b]
    experts={k:0 for k in ("small","medium","ts","tm","large")}
    mecs={str(i):0 for i in range(10)}
    etot=0; mtot=0; steps=0
    action_ent=[]; maxshare=[]; feas=[]; fmin=[]
    for r in sub:
        ec=r.get("expert_selection_counts") or r.get("expert_selection")
        if isinstance(ec,dict):
            for k,v in ec.items():
                if k not in experts: experts[k]=0
                try: experts[k]+=int(v); etot+=int(v)
                except Exception: pass
        mc=r.get("selected_mec_counts") or r.get("mec_selection_counts") or r.get("mec_node_selection_counts")
        if isinstance(mc,dict):
            for k,v in mc.items():
                if k not in mecs: mecs[k]=0
                try: mecs[k]+=int(v); mtot+=int(v)
                except Exception: pass
        ae=sm.fnum(r.get("action_distribution_entropy")); ms=sm.fnum(r.get("max_node_share"))
        if ae is None:
            d=r.get("action_distribution")
            if isinstance(d,list) and d:
                p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); s=p.sum()
                if s>0:
                    p=p/s; nz=p[p>0]
                    ae=float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0
                    if ms is None: ms=float(p.max())
        if ae is not None: action_ent.append(ae)
        if ms is not None: maxshare.append(ms)
        fm=sm.fnum(r.get("feasible_action_count_mean",r.get("feasible_count_mean",r.get("feasible_mean"))))
        if fm is not None: feas.append(fm)
        fmi=sm.fnum(r.get("feasible_action_count_min",r.get("feasible_count_min",r.get("feasible_min"))))
        if fmi is not None: fmin.append(fmi)
    return {"window":f"{a}-{b}","n_episodes":len(sub),
            "expert_counts":experts,"expert_share":({k:(v/etot if etot else None) for k,v in experts.items()}),
            "mec_counts":mecs,"mec_share":({k:(v/mtot if mtot else None) for k,v in mecs.items()}),
            "action_distribution_entropy_mean":float(np.mean(action_ent)) if action_ent else None,
            "action_distribution_entropy_min":float(np.min(action_ent)) if action_ent else None,
            "max_node_share_mean":float(np.mean(maxshare)) if maxshare else None,
            "max_node_share_max":float(np.max(maxshare)) if maxshare else None,
            "n_decisions_expert":etot,"n_decisions_mec":mtot,
            "feasible_action_count_mean":float(np.mean(feas)) if feas else None,
            "feasible_action_count_min":float(np.min(fmin)) if fmin else None,
            "feasible_action_count_max":None}

def corr(xs, ys):
    pairs=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    if len(pairs)<3: return None
    x=np.array([p[0] for p in pairs],dtype=float); y=np.array([p[1] for p in pairs],dtype=float)
    if x.std()<1e-12 or y.std()<1e-12: return None
    return float(np.corrcoef(x,y)[0,1])

def analyze_config(key, label, path, limit=None):
    rows=sm.load_history(path,limit=limit)
    raw=read_raw_rows(path,limit=limit)
    s=sm.summarize(rows)
    roll=sm.rolling_series(rows,(100,150,200))
    s["rolling_last"]={f"M{W}":{"reward":roll[W]["reward"][-1] if rows else None,"sr_pct":(roll[W]["sr"][-1]*100 if roll[W]["sr"][-1] is not None else None),
                                      "L_success_ms":roll[W]["lat"][-1],"C_success_ms":roll[W]["cum"][-1],"SLE_train":roll[W]["sle"][-1]} for W in roll}
    s["windows"]={"first500":s["first500"],"last500":s["last500"],"last1000":s["last1000"]}
    # additional diagnostics
    roll_ep=[r for r in rows]
    ent=[r.get("policy_entropy") for r in roll_ep]
    alpha=[r.get("sac_alpha") for r in roll_ep]
    rew=[r.get("reward") for r in roll_ep]
    sr=[(1.0 if r.get("success") else 0.0) for r in roll_ep]
    lat=[r.get("latency") for r in roll_ep]
    tgt=[r.get("target_entropy") for r in roll_ep]
    s["tradeoff_correlations"]={
        "policy_entropy_vs_reward":corr(ent,rew),
        "policy_entropy_vs_policy_entropy_target":None,
        "policy_entropy_vs_success":corr(ent,sr),
        "policy_entropy_vs_success_latency":corr(ent,lat),
        "alpha_vs_reward":corr(alpha,rew),
        "alpha_vs_success":corr(alpha,sr),
        "alpha_vs_success_latency":corr(alpha,lat),
        "alpha_vs_policy_entropy":corr(alpha,ent),
    }
    # target minus actual policy entropy per episode
    diffs=[(t-e) for t,e in zip(tgt,ent) if t is not None and e is not None]
    s["target_minus_actual_entropy"]={"mean":float(np.mean(diffs)) if diffs else None,"min":float(np.min(diffs)) if diffs else None,"max":float(np.max(diffs)) if diffs else None,"n":len(diffs)}
    raw_src=raw
    s["concentration"]={}
    for name,(a,b) in [("first500",(1,min(500,s["n"]))),("last500",(max(1,s["n"]-499),s["n"])),("last1000",(max(1,s["n"]-999),s["n"])),("full",(1,s["n"]))]:
        if s["n"]:
            s["concentration"][name]=expert_mec_distribution(raw_src,a,b)
    # alpha-bound history mean / windows
    for w in (100,200,500,1000):
        a=max(1,s["n"]-w+1); b=s["n"]
        sub=[r for r in rows if a<=r["episode"]<=b]
        vals=[r["alpha_bound_hit_ratio"] for r in sub if r.get("alpha_bound_hit_ratio") is not None]
        if vals:
            s.setdefault("alpha_bound_hit_ratio_windows",{})[f"last{w}"]={"mean":float(np.mean(vals)),"min":float(np.min(vals)),"max":float(np.max(vals))}
            s.setdefault("alpha_windows",{})[f"last{w}"]={"mean":float(np.mean([r["sac_alpha"] for r in sub if r.get("sac_alpha") is not None])) if any(r.get("sac_alpha") is not None for r in sub) else None}
            s.setdefault("policy_entropy_windows",{})[f"last{w}"]={"mean":float(np.mean([r["policy_entropy"] for r in sub if r.get("policy_entropy") is not None])) if any(r.get("policy_entropy") is not None for r in sub) else None}
            s.setdefault("temperature_loss_windows",{})[f"last{w}"]={"mean":float(np.mean([r["temperature_loss"] for r in sub if r.get("temperature_loss") is not None])) if any(r.get("temperature_loss") is not None for r in sub) else None}
            s.setdefault("action_distribution_entropy_windows",{})[f"last{w}"]={"mean":float(np.mean([r["action_entropy"] for r in sub if r.get("action_entropy") is not None])) if any(r.get("action_entropy") is not None for r in sub) else None}
            s.setdefault("max_node_share_windows",{})[f"last{w}"]={"mean":float(np.mean([r["max_node_share"] for r in sub if r.get("max_node_share") is not None])) if any(r.get("max_node_share") is not None for r in sub) else None}
    s["config"]={"key":key,"label":label,"history_path":str(path),"rows_used":s["n"],"limit":limit,"sac_eta":(rows[-1].get("sac_eta") if False else (raw[-1].get("sac_eta") if raw else None)),
                 "target_entropy_coef":(raw[-1].get("target_entropy_coef") if raw else None)}
    # raw history profile check
    if raw:
        s["config"]["sac_eta"]=raw[0].get("sac_eta", raw[-1].get("sac_eta"))
        if s["config"]["sac_eta"] is None:
            s["config"]["sac_eta"]={"eta03":0.3,"eta05":0.5,"eta07":0.7}.get(key)
        s["config"]["task_name"]=raw[-1].get("task_name") or raw[-1].get("experiment_name")
        s["config"]["hidden_dims"]=raw[-1].get("hidden_dims")
    return s, rows, roll, raw

def make_reward_plot(data, rows_by_key, roll_by_key):
    sc.ensure_dirs()
    # source CSV
    src=[]
    for k in ("eta03","eta05","eta07"):
        rws=rows_by_key[k]; roll=roll_by_key[k]
        for i,r in enumerate(rws):
            src.append({"config":k,"label":LAB[k],"episode":r["episode"],
                        "reward_m100":roll[100]["reward"][i],"reward_m200":roll[200]["reward"][i],
                        "reward_raw":r["reward"],"success":int(bool(r["success"]))})
    srcp=sc.SRC/"fig_sac_entropy_reward_m100_m200_source.csv"
    fields=["config","label","episode","reward_m100","reward_m200","reward_raw","success"]
    sc.write_csv(srcp,src,fieldnames=fields)
    vals=[x["reward_m100"] for x in src if x["reward_m100"] is not None]+[x["reward_m200"] for x in src if x["reward_m200"] is not None]
    if vals:
        mn=min(vals); mx=max(vals)
        if mn>=0.48 and mx<=0.75: ylim=(0.48,0.75); adjusted=False
        else:
            ylim=(min(0.48, math.floor((mn-0.02)*100)/100.0), max(0.75, math.ceil((mx+0.02)*100)/100.0)); adjusted=True
    else:
        ylim=(0.48,0.75); adjusted=False; mn=mx=None
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
        "legend.fontsize":8,"axes.grid":True,"grid.color":"#D9D9D9","grid.linewidth":0.6,"grid.alpha":0.8,
        "axes.edgecolor":"#555555","axes.linewidth":0.8,"lines.linewidth":1.6,"figure.facecolor":"white",
        "axes.facecolor":"white","savefig.facecolor":"white"})
    fig,axes=plt.subplots(1,2,figsize=(14.0,5.0),sharex=True)
    for ci,W in enumerate((100,200)):
        ax=axes[ci]
        for k in ("eta03","eta05","eta07"):
            rws=rows_by_key[k]; roll=roll_by_key[k]; vals_w=roll[W]["reward"]
            pts=[(r["episode"],v) for r,v in zip(rws,vals_w) if v is not None]
            if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color=COL[k],lw=1.6,linestyle="-",label=LAB[k])
        ax.set_xlim(0,4000); ax.set_ylim(*ylim); ax.set_xlabel("Episode"); ax.set_ylabel("Training episode reward (rolling mean)")
        ax.set_title(f"({'a' if ci==0 else 'b'}) Reward M{W} — SAC target-entropy coefficient sensitivity (x=0–4000)")
    axes[0].legend(loc="lower right",frameon=True,framealpha=0.95,edgecolor="#CCCCCC")
    title=("K11-A SAC target-entropy sensitivity: training reward M100/M200 (eta=0.3/0.5/0.7; eta=0.5 baseline first 4000 read-only)")
    if adjusted:
        title+=f"\nActual data range [{mn:.4f}, {mx:.4f}]; preferred y=0.48–0.75 adjusted to [{ylim[0]:.2f}, {ylim[1]:.2f}]"
    else:
        title+=f"\nActual data range [{mn:.4f}, {mx:.4f}]; preferred y=0.48–0.75 shown"
    fig.suptitle(title,y=1.02 if not adjusted else 1.04,fontsize=9.5); fig.tight_layout()
    png=sc.PLOTS/"fig_sac_entropy_reward_m100_m200.png"; pdf=sc.PLOTS/"fig_sac_entropy_reward_m100_m200.pdf"
    fig.savefig(png,dpi=DPI,bbox_inches="tight",facecolor="white"); fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
    # copy script next to source CSV as required
    try:
        shutil.copy2(Path(__file__), sc.SRC/"fig_sac_entropy_reward_m100_m200_script.py")
        shutil.copy2(HERE/"sf_metrics.py", sc.SRC/"sf_metrics.py")
    except Exception: pass
    meta={"time":sc.now_bjt(),"png":str(png),"pdf":str(pdf),"source_csv":str(srcp),"script":str(sc.SRC/"fig_sac_entropy_reward_m100_m200_script.py"),
          "dpi":DPI,"ylim":list(ylim),"preferred_ylim":[0.48,0.75],"y_adjusted":adjusted,"data_min":mn,"data_max":mx,
          "colors":COL,"labels":LAB,"solid_lines":True,"x_range":[0,4000],"panels":["M100","M200"]}
    sc.write_json_atomic(sc.PLOTS/"fig_sac_entropy_reward_m100_m200_manifest.json",meta)
    return meta

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--no-plot",action="store_true"); args=ap.parse_args()
    sc.ensure_dirs()
    tasks=CFG["sac"]["tasks"]
    p03=Path(tasks[0]["run_dir"])/"history.jsonl"
    p07=Path(tasks[1]["run_dir"])/"history.jsonl"
    p05=Path(CFG["sac"]["baseline_history"])
    missing=[str(p) for p in (p03,p07,p05) if not p.exists()]
    if missing: raise SystemExit(f"missing histories: {missing}")
    data={}; rows_by_key={}; roll_by_key={}; raw_by_key={}
    for key,label,path,limit,taskkey in [
        ("eta03",LAB["eta03"],p03,None,"S1"),
        ("eta07",LAB["eta07"],p07,None,"S2"),
        ("eta05",LAB["eta05"],p05,4000,"baseline_eta05_first4000"),
    ]:
        s,rows,roll,raw=analyze_config(key,label,path,limit)
        if len(rows)<4000: raise SystemExit(f"{key} only {len(rows)} rows; need 4000")
        # update diagnostics for new runs
        if key in ("eta03","eta07"):
            ddir=Path(tasks[0 if key=="eta03" else 1]["run_dir"])
            s["updates_diag"]=updates_stats(ddir/"updates_diag.jsonl")
            s["checkpoint_files"]=sorted(p.name for p in ddir.glob("stage_*.pt"))
            s["done_marker"]=(ddir/"DONE").exists()
        else:
            s["updates_diag"]={"available":False,"reason":"historical eta=0.5 baseline has no new updates_diag.jsonl; read-only history first 4000 rows used"}
        data[key]=s; rows_by_key[key]=rows; roll_by_key[key]=roll; raw_by_key[key]=raw
    # entropy/alpha/SR/latency tradeoff summary + early collapse checks
    checks={}
    for k,d in data.items():
        lr=d.get("last_row",{}); conc=d.get("concentration",{})
        prev=d.get("m100") or {}
        first=d.get("first500") or {}; last=d.get("last500") or {}
        checks[k]={"has_new_entropy_alpha_fields":bool(d.get("last_row",{}).get("policy_entropy") is not None or d.get("last_row",{}).get("sac_alpha") is not None),
                   "alpha_final":lr.get("sac_alpha"),"policy_entropy_final":lr.get("policy_entropy"),
                   "target_entropy_final":lr.get("target_entropy"),"alpha_bound_hit_ratio_final":lr.get("alpha_bound_hit_ratio"),
                   "temperature_loss_final":lr.get("temperature_loss"),
                   "first500_reward":first.get("avg_reward"),"last500_reward":last.get("avg_reward"),
                   "first500_sr_pct":first.get("sr_pct"),"last500_sr_pct":last.get("sr_pct"),
                   "first500_L_ms":first.get("L_success_ms"),"last500_L_ms":last.get("L_success_ms"),
                   "first500_SLE":first.get("SLE_train"),"last500_SLE":last.get("SLE_train"),
                   "action_concentration_last500_max_node_share_mean":(conc.get("last500") or {}).get("max_node_share_mean"),
                   "action_concentration_last500_max_node_share_max":(conc.get("last500") or {}).get("max_node_share_max"),
                   "action_entropy_last500":(conc.get("last500") or {}).get("action_distribution_entropy_mean"),
                   "early_collapse_signals": {
                       "alpha_hit_lower_bound": bool(lr.get("alpha_bound_hit_ratio") and lr.get("alpha_bound_hit_ratio")<0.02 and lr.get("sac_alpha") is not None and lr.get("sac_alpha")<2e-5),
                       "policy_entropy_below_0.1": bool(lr.get("policy_entropy") is not None and lr.get("policy_entropy")<0.1),
                       "max_node_share_last500_gt_0.95": bool(((conc.get("last500") or {}).get("max_node_share_mean") or 0)>0.95),
                       "sr_zero_or_tiny_last500": bool(last.get("sr_pct") is not None and last.get("sr_pct")<1.0),
                   }}
    # cross-config comparison
    comp={
      "per_config":data,
      "diagnostic_checks":checks,
      "comparison_notes":{
        "eta03_last500":data["eta03"].get("last500"),"eta05_last500":data["eta05"].get("last500"),"eta07_last500":data["eta07"].get("last500"),
        "eta03_m100":data["eta03"].get("m100"),"eta05_m100":data["eta05"].get("m100"),"eta07_m100":data["eta07"].get("m100"),
        "eta03_m200":data["eta03"].get("m200"),"eta05_m200":data["eta05"].get("m200"),"eta07_m200":data["eta07"].get("m200")},
      "protocol":{"only_change_sac_eta":True,"eta05_source":"historical 3-layer SAC baseline history first 4000 rows (read-only; no retrain)",
                  "new_runs":"fresh Ep0 seed42 eta=0.3/0.7, 4000 episodes, [256,256,256], Batch128, fixed LR=1e-4, alpha_init=3e-4 auto[min1e-5,max1e-3], target entropy=eta*log(10)"},
      "generated":sc.now_bjt()}
    sc.write_json_atomic(sc.DATA/"sac_entropy_analysis.json",comp)
    # CSV concise tables
    rows_csv=[]
    for key in ("eta03","eta05","eta07"):
        d=data[key]
        row={"config":key,"label":LAB[key],"nac":d["n"],"sac_eta":d["config"].get("sac_eta"),
             "m100_reward":(d.get("m100") or {}).get("avg_reward"),"m200_reward":(d.get("m200") or {}).get("avg_reward"),
             "m100_sr_pct":(d.get("m100") or {}).get("sr_pct"),"m100_L_ms":(d.get("m100") or {}).get("L_success_ms"),"m100_SLE":(d.get("m100") or {}).get("SLE_train"),
             "m200_sr_pct":(d.get("m200") or {}).get("sr_pct"),"m200_L_ms":(d.get("m200") or {}).get("L_success_ms"),"m200_SLE":(d.get("m200") or {}).get("SLE_train"),
             "first500_reward":(d.get("first500") or {}).get("avg_reward"),"last500_reward":(d.get("last500") or {}).get("avg_reward"),
             "last1000_reward":(d.get("last1000") or {}).get("avg_reward"),
             "first500_sr_pct":(d.get("first500") or {}).get("sr_pct"),"last500_sr_pct":(d.get("last500") or {}).get("sr_pct"),
             "last1000_sr_pct":(d.get("last1000") or {}).get("sr_pct"),
             "first500_L_ms":(d.get("first500") or {}).get("L_success_ms"),"last500_L_ms":(d.get("last500") or {}).get("L_success_ms"),
             "first500_SLE":(d.get("first500") or {}).get("SLE_train"),"last500_SLE":(d.get("last500") or {}).get("SLE_train"),
             "last500_action_entropy":d.get("window_summary_action_entropy") if "window_summary_action_entropy" in d else (d.get("concentration",{}).get("last500") or {}).get("action_distribution_entropy_mean"),
             "last500_max_node_share":(d.get("concentration",{}).get("last500") or {}).get("max_node_share_mean"),
             "last500_feasible_count":(d.get("concentration",{}).get("last500") or {}).get("feasible_action_count_mean"),
             "alpha_final":d.get("last_row",{}).get("sac_alpha"),"target_entropy_final":d.get("last_row",{}).get("target_entropy"),
             "policy_entropy_final":d.get("last_row",{}).get("policy_entropy"),"alpha_bound_hit_ratio_final":d.get("last_row",{}).get("alpha_bound_hit_ratio"),
             "temperature_loss_final":d.get("last_row",{}).get("temperature_loss"),
             "final_q1_mean":(d.get("last500") or {}).get("loss_q1"),"final_q2_mean":(d.get("last500") or {}).get("loss_q2"),
             "final_target_q":(d.get("last500") or {}).get("target_q"),"final_actor_loss":(d.get("last500") or {}).get("actor_loss"),
             "final_critic_loss":(d.get("last500") or {}).get("critic_loss")}
        rows_csv.append(row)
    sc.write_csv(sc.DATA/"sac_entropy_training_summary.csv",rows_csv)
    # update-level diagnostics CSV
    uprows=[]
    for k in ("eta03","eta07"):
        for scope,d in (data[k].get("updates_diag") or {}).items():
            if isinstance(d,dict) and d.get("n_updates") is not None:
                rr={"config":k,"scope":scope}; rr.update(d); uprows.append(rr)
    if uprows:
        fields=sorted({k for r in uprows for k in r})
        sc.write_csv(sc.DATA/"sac_updates_diag_summary.csv",uprows,fieldnames=fields)
    # per-window concentration CSV
    concrows=[]
    for k in ("eta03","eta05","eta07"):
        for wnm,c in (data[k].get("concentration") or {}).items():
            for e in ("small","medium","ts","tm","large"):
                concrows.append({"config":k,"window":wnm,"expert":e,"share":(c.get("expert_share") or {}).get(e),"count":(c.get("expert_counts") or {}).get(e)})
    sc.write_csv(sc.DATA/"sac_expert_shares.csv",concrows)
    # report
    L=[]
    L += ["# K11-A SAC Target-Entropy Sensitivity — Training and Entropy Diagnostics","",f"- Generated: {sc.now_bjt()}",
          "- Scope: fresh 4000-episode SAC eta=0.3 / eta=0.7 vs read-only historical eta=0.5 baseline first 4000 episodes (no retraining, no Val-Seen/Val-Unseen/Test, no 6000 auto-extension).",
          "- Reward: original K10-A; all metrics are training-episode statistics, NOT Dev-300/Val-Seen closed-loop metrics.","",
          "## 1. Training summary (real history windows)","",
          "| Config | Rows | eta | M100 Reward | M200 Reward | Last500 Reward | Last1000 Reward | Last500 SR% | Last500 L(ms) | Last500 SLE_train |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_csv:
        L.append(f"| {r['config']} | {r['nac']} | {r['sac_eta']} | {r['m100_reward']} | {r['m200_reward']} | {r['last500_reward']} | {r['last1000_reward']} | {r['last500_sr_pct']} | {r['last500_L_ms']} | {r['last500_SLE']} |")
    L += ["","## 2. Entropy / alpha / optimization diagnostics","",
          "| Config | alpha final | target entropy final | policy entropy final | temp loss final | alpha bound hit ratio final | Last500 action entropy | Last500 max node share | Last500 feasible actions |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_csv:
        L.append(f"| {r['config']} | {r['alpha_final']} | {r['target_entropy_final']} | {r['policy_entropy_final']} | {r['temperature_loss_final']} | {r['alpha_bound_hit_ratio_final']} | {r['last500_action_entropy']} | {r['last500_max_node_share']} | {r['last500_feasible_count']} |")
    L += ["","### Update-level diagnostics (updates_diag.jsonl)",""]
    for k in ("eta03","eta07"):
        ud=data[k].get("updates_diag",{})
        L.append(f"- **{k}**: available={ud.get('available')}; all_updates={json.dumps(ud.get('all_updates',{}),ensure_ascii=False)}; recent_window={json.dumps(ud.get('recent_window_updates',{}),ensure_ascii=False)}")
    L.append("- **eta05**: "+json.dumps(data["eta05"].get("updates_diag",{}),ensure_ascii=False))
    L += ["","### First500 vs last500 changes (tradeoff / early collapse / concentration checks)",""]
    for k in ("eta03","eta05","eta07"):
        c=checks[k]
        L.append(f"- **{k}**: reward {c['first500_reward']} -> {c['last500_reward']}; SR% {c['first500_sr_pct']} -> {c['last500_sr_pct']}; L ms {c['first500_L_ms']} -> {c['last500_L_ms']}; SLE_train {c['first500_SLE']} -> {c['last500_SLE']}; last500 max_node_share mean/max={c['action_concentration_last500_max_node_share_mean']}/{c['action_concentration_last500_max_node_share_max']}; last500 action entropy={c['action_entropy_last500']}; early_collapse_signals={json.dumps(c['early_collapse_signals'],ensure_ascii=False)}")
        L.append(f"  - tradeoff correlations (episode-level, NaN/None excluded): {json.dumps(data[k].get('tradeoff_correlations'),ensure_ascii=False)}; target-actual entropy diff: {json.dumps(data[k].get('target_minus_actual_entropy'),ensure_ascii=False)}")
    L += ["","## 3. Expert / MEC node share diagnostics",""]
    for k in ("eta03","eta05","eta07"):
        conc=data[k].get("concentration",{})
        for w in ("first500","last500","full"):
            c=conc.get(w,{})
            L.append(f"- **{k} / {w}** (n_episodes={c.get('n_episodes')}): expert_share={json.dumps(c.get('expert_share'),ensure_ascii=False)}; mec_share={json.dumps(c.get('mec_share'),ensure_ascii=False)}; max_node_share mean/max={c.get('max_node_share_mean')}/{c.get('max_node_share_max')}; action entropy mean/min={c.get('action_distribution_entropy_mean')}/{c.get('action_distribution_entropy_min')}; feasible mean/min={c.get('feasible_action_count_mean')}/{c.get('feasible_action_count_min')}")
    L += ["","## 4. Reward comparison figure","",
          f"- 1×2 M100/M200: `{sc.PLOTS/'fig_sac_entropy_reward_m100_m200.png'}` / `.pdf`; source CSV `{sc.SRC/'fig_sac_entropy_reward_m100_m200_source.csv'}`; embedded script `{sc.SRC/'fig_sac_entropy_reward_m100_m200_script.py'}`.",
          f"- Y-axis: preferred 0.48–0.75; actual adjusted range recorded in plot manifest.",""]
    plot_meta=None
    if not args.no_plot:
        plot_meta=make_reward_plot(data,rows_by_key,roll_by_key)
        L += [f"- Plot manifest: {json.dumps(plot_meta,ensure_ascii=False)}",""]
    L += ["## 5. Objective preliminary reading (training-only; Dev-300 diagnostics reported separately)","",
          "- See `data/sac_entropy_analysis.json` for all exact values, windows and correlations; no pre-assumed winner is declared here.",
          "- η=0.3 and η=0.7 differ in target entropy (0.3·log10≈0.6908; 0.7·log10≈1.612; final history target values shown above). Actual policy entropy, alpha, temperature loss and bound-hit ratios are recorded directly from training logs; any gap is reported as a real observation, not fabricated.",
          "- Early collapse/concentration indicators are explicit booleans above; max node share close to 1 or policy entropy near 0 would indicate concentration.",""]
    sc.write_text_atomic(sc.REPORTS/"SAC_ENTROPY_ANALYSIS.md","\n".join(L))
    print(json.dumps({"ok":True,"data":str(sc.DATA/"sac_entropy_analysis.json"),"report":str(sc.REPORTS/"SAC_ENTROPY_ANALYSIS.md"),"plot":plot_meta},ensure_ascii=False))

if __name__=="__main__": main()
