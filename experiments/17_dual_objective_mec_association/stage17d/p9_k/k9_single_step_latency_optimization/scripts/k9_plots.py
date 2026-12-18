#!/usr/bin/env python3
"""K9 figures (all real M100 windows, no smoothing/outlier deletion, PNG>=300dpi+PDF):
  1) K9_CORE_2X4_M100_TRAINING_CURVES (2x4: K9-A/K9-B x ref reward/SR/success single-step/success cumulative D)
     + 8 standalone panel figures + per-panel source CSVs
  2) K9_ACTUAL_TRAINING_REWARD_1X2
  3) K9_FAST_FAILURE_2X3
  4) K9_SR_CONSTRAINT_3X3 (K9-B lambda, rho, SR constraint violation vs episode)
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; K9=HERE.parent
DATA=K9/"data"; PLOTS=K9/"plots"; RUNROOT=Path("/data/citynav_mec/runs/p9_k/k9")
PLOTS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
COL={"DQN":"#2a78d6","DDPG":"#009e73","SAC":"#eb6834"}
ALGOS=[("DQN","dqn"),("DDPG","ddpg"),("SAC","sac")]
CONFIGS=["K9-A","K9-B"]
plt.rcParams.update({"font.size":10.0,"axes.titlesize":11.0,"axes.labelsize":9.8,"legend.fontsize":8.8,
    "xtick.labelsize":8.5,"ytick.labelsize":8.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.6,"axes.axisbelow":True,
    "figure.dpi":120,"savefig.dpi":300,"savefig.bbox":"tight","lines.linewidth":1.65})
def fnum(s):
    if s is None or s=="": return np.nan
    try:
        v=float(s); return v if np.isfinite(v) else np.nan
    except Exception: return np.nan
def load_m100():
    p=DATA/"K9_M100_SOURCE_DATA.csv"
    if not p.exists(): raise SystemExit("missing K9_M100_SOURCE_DATA.csv; run k9_analysis.py first")
    rows=list(csv.DictReader(open(p)))
    ser={(c,a):[] for c in CONFIGS for a,_ in ALGOS}
    for r in rows:
        k=(r["config_name"],r["algorithm"])
        if k in ser: ser[k].append(r)
    for k in ser: ser[k].sort(key=lambda r:int(r["window_end"]))
    return rows,ser
def xy(rs,field,scale=1.0):
    x=np.asarray([int(r["window_end"]) for r in rs],float)
    y=np.asarray([fnum(r.get(field))*scale for r in rs],float)
    return x,y
def shared_range(ser,field,scale):
    vals=[]
    for k,rs in ser.items():
        if rs:
            _,y=xy(rs,field,scale); y=y[np.isfinite(y)]
            if len(y): vals.append(y)
    if not vals: return (0.0,1.0)
    allv=np.concatenate(vals); lo=float(allv.min()); hi=float(allv.max()); span=hi-lo
    if span<=0: span=max(abs(hi),1.0)
    pad=0.05*span
    if field=="sr": return (0.0, min(100.0,max(hi+pad,55.0)))
    if field in ("success_single_step_avg_ms","success_D_avg_ms","failure_D_avg_ms","failure_steps_mean","success_steps_mean"):
        return (0.0,hi+pad)
    return (max(0.0,lo-pad) if lo>=0 else lo-pad, hi+pad)
def save(fig,stem):
    fig.savefig(PLOTS/f"{stem}.png",dpi=300); fig.savefig(PLOTS/f"{stem}.pdf"); plt.close(fig)
def plot_metric(ax,ser,cfg,field,scale,title,rng,ylabel,hline=None,legend=True,note=None,letter=None):
    for au,al in ALGOS:
        rs=ser.get((cfg,au),[])
        if not rs: continue
        x,y=xy(rs,field,scale); ax.plot(x,y,color=COL[au],label=au,lw=1.65)
    if hline is not None: ax.axhline(hline,color="#555555",ls=":",lw=1.0)
    ax.set_xlim(1,5000); ax.set_ylim(*rng); ax.set_xlabel("Episode"); ax.set_ylabel(ylabel); ax.set_title(title)
    if letter: ax.text(-0.075,1.04,letter,transform=ax.transAxes,fontsize=14,fontweight="bold",va="bottom")
    if note: ax.text(0.015,0.03,note,transform=ax.transAxes,fontsize=7.8,color="#444444",va="bottom",
                     bbox=dict(facecolor="white",alpha=0.75,edgecolor="none",pad=1.5))
    if legend: ax.legend(loc="best",frameon=False,ncol=3,fontsize=8.0)
def main():
    rows,ser=load_m100()
    metrics=[("k9_reference_reward_mean","K9_REF_REWARD","Unified K9 ref reward (M100)",1.0,"k9_reference_reward_mean","K9 unified R_ref = S(1-0.7c)"),
             ("sr","SR","SR (%)",100.0,"sr","SR (%)"),
             ("success_single_step_avg_ms","SUCCESS_SINGLE_STEP","Success avg single-step latency (ms, M100)",1.0,"success_single_step_avg_ms","Success avg single-step latency (ms)"),
             ("success_D_avg_ms","SUCCESS_CUMULATIVE_D","Success avg cumulative latency (ms, M100)",1.0,"success_D_avg_ms","Success avg cumulative latency (ms)")]
    ranges={}
    for field,_,_,scale,key,_ in metrics:
        ranges[key]=shared_range(ser,field,scale)
    # combined 2x4
    fig,axes=plt.subplots(2,4,figsize=(23.5,10.2))
    letters=[["a","b","c","d"],["e","f","g","h"]]
    for ri,cfg in enumerate(CONFIGS):
        for ci,(field,key,short,scale,key2,ylab) in enumerate(metrics):
            ttl=f"{cfg} — {short}"
            note=None
            if field=="sr":
                note=("50% line: evaluation reference only (not a training constraint)" if cfg=="K9-A" else "50% line: SR target enforced via dynamic lambda")
            plot_metric(axes[ri,ci],ser,cfg,field,scale,ttl,ranges[key2],ylab,hline=(50.0 if field=="sr" else None),
                        legend=(ci==0 or field=="sr"),note=note,letter=letters[ri][ci])
            if axes[ri,ci].get_legend() is None:
                h,l=axes[ri,ci].get_legend_handles_labels(); axes[ri,ci].legend(h,l,loc="best",frameon=False,ncol=2,fontsize=7.8)
    fig.suptitle("K9 core training curves (2x4): K9-A (no SR constraint) vs K9-B (SR>=0.5 via dynamic lambda) — real M100 trailing-100-episode windows",fontsize=13.5)
    fig.tight_layout(rect=[0,0,1,0.965]); save(fig,"K9_CORE_2X4_M100_TRAINING_CURVES")
    # standalone panels + per-panel source CSV
    panel_rows={}
    panel_letters=["A","B","C","D","E","F","G","H"]; idx=0
    for ci,(field,key,short,scale,key2,ylab) in enumerate(metrics):
        for ri,cfg in enumerate(CONFIGS):
            letter=panel_letters[idx]; idx+=1
            stem=f"K9_PANEL_{letter}_{cfg.replace('-','')}_{key}_M100"
            fig,ax=plt.subplots(figsize=(11.2,5.3))
            note=("50% line: evaluation reference only (not a training constraint)" if (field=="sr" and cfg=="K9-A") else ("50% line: SR target enforced via dynamic lambda" if field=="sr" else None))
            plot_metric(ax,ser,cfg,field,scale,f"K9 {cfg}: {short} (M100)",ranges[key2],ylab,
                        hline=(50.0 if field=="sr" else None),legend=True,note=note,letter=letter)
            fig.tight_layout(); save(fig,stem)
            # per panel CSV
            outrows=[]
            for au,al in ALGOS:
                for r in ser[(cfg,au)]:
                    outrows.append({"config_name":cfg,"algorithm":au,"window_end":int(r["window_end"]),
                                    "window_start":int(r["window_start"]),"metric":field,"value":r.get(field)})
            panel_rows[letter]=outrows
            write_fields=["config_name","algorithm","window_start","window_end","metric","value"]
            with open(DATA/f"K9_PANEL_{letter}_SOURCE_DATA.csv","w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=write_fields); w.writeheader(); w.writerows(outrows)
    # actual training reward 1x2
    fig,axes=plt.subplots(1,2,figsize=(18.0,5.2))
    for ci,cfg in enumerate(CONFIGS):
        ax=axes[ci]
        for au,al in ALGOS:
            rs=ser[(cfg,au)]; x,y=xy(rs,"actual_reward_mean",1.0)
            ax.plot(x,y,color=COL[au],label=au,lw=1.65)
        ax.set_xlim(1,5000); ax.set_xlabel("Episode"); ax.set_ylabel("Actual training reward (M100)")
        ax.set_title(f"{cfg} — actual training reward M100")
        if cfg=="K9-B":
            ax.text(0.015,0.04,"K9-B reward uses dynamic rho/lambda; not directly comparable to K9-A raw training reward",transform=ax.transAxes,fontsize=8.2,color="#444444",
                    bbox=dict(facecolor="white",alpha=0.8,edgecolor="none",pad=1.5))
        ax.legend(loc="best",frameon=False,ncol=3)
    fig.suptitle("K9 actual training reward (M100) — 1x2 comparison (dynamic K9-B parameters affect scale)",fontsize=13)
    fig.tight_layout(rect=[0,0,1,0.94]); save(fig,"K9_ACTUAL_TRAINING_REWARD_1X2")
    with open(DATA/"K9_ACTUAL_TRAINING_REWARD_SOURCE_DATA.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["config_name","algorithm","window_start","window_end","actual_reward_mean","k9_reference_reward_mean"])
        for cfg in CONFIGS:
            for au,_ in ALGOS:
                for r in ser[(cfg,au)]: w.writerow([cfg,au,r["window_start"],r["window_end"],r["actual_reward_mean"],r["k9_reference_reward_mean"]])
    # fast failure 2x3
    ff=[("success_steps_mean","SUCCESS_NAV_STEPS","Success avg navigation steps (M100)","Success avg nav steps"),
        ("failure_steps_mean","FAILURE_NAV_STEPS","Failure avg navigation steps (M100)","Failure avg nav steps"),
        ("failure_D_avg_ms","FAILURE_D","Failure avg cumulative latency (ms, M100)","Failure avg cumulative latency (ms)")]
    ff_ranges={k:shared_range(ser,fld,1.0) for fld,k,_,_ in ff}
    fig,axes=plt.subplots(2,3,figsize=(18.5,9.8))
    letters_ff=[["a","b","c"],["d","e","f"]]
    for ri,cfg in enumerate(CONFIGS):
        for ci,(fld,key,title,ylab) in enumerate(ff):
            plot_metric(axes[ri,ci],ser,cfg,fld,1.0,f"{cfg} — {title}",ff_ranges[key],ylab,legend=(ci==0 or ri==0),letter=letters_ff[ri][ci])
            if axes[ri,ci].get_legend() is None:
                h,l=axes[ri,ci].get_legend_handles_labels(); axes[ri,ci].legend(h,l,loc="best",frameon=False,ncol=3,fontsize=8.0)
    fig.suptitle("K9 fast-failure diagnostics (2x3): success/failure navigation steps and failure cumulative latency (M100)",fontsize=13.5)
    fig.tight_layout(rect=[0,0,1,0.95]); save(fig,"K9_FAST_FAILURE_2X3")
    with open(DATA/"K9_FAST_FAILURE_SOURCE_DATA.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["config_name","algorithm","window_start","window_end","success_steps_mean","failure_steps_mean","failure_D_avg_ms","sr","success_single_step_avg_ms"])
        for cfg in CONFIGS:
            for au,_ in ALGOS:
                for r in ser[(cfg,au)]: w.writerow([cfg,au,r["window_start"],r["window_end"],r["success_steps_mean"],r["failure_steps_mean"],r["failure_D_avg_ms"],r["sr"],r["success_single_step_avg_ms"]])
    # K9-B constraint 3x3 per-episode
    data_c={}
    for au,al in ALGOS:
        p=RUNROOT/"K9-B"/f"D_{al}"/"history.jsonl"; rows_h=[json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
        rows_h.sort(key=lambda r:int(r["episode"]))
        data_c[au]=rows_h
    fig,axes=plt.subplots(3,3,figsize=(18.0,12.0))
    titles=[("lambda_used","K9-B lambda vs episode","lambda"),("rho_used","K9-B rho vs episode","rho"),
            ("constraint_violation","K9-B SR constraint violation max(0,0.5-SR_M100)","violation")]
    for ci,(au,al) in enumerate(ALGOS):
        rr=data_c[au]; x=np.asarray([int(r["episode"]) for r in rr],float)
        for ri,(fld,title,ylab) in enumerate(titles):
            y=np.asarray([float(r.get(fld)) for r in rr],float)
            axes[ri,ci].plot(x,y,color=COL[au],lw=1.35)
            axes[ri,ci].set_xlim(1,5000); axes[ri,ci].set_xlabel("Episode"); axes[ri,ci].set_ylabel(ylab)
            axes[ri,ci].set_title(f"{au}: {title}")
            if ri==2: axes[ri,ci].text(0.015,0.93,"0 = SR_M100 >= 50% satisfied",transform=axes[ri,ci].transAxes,fontsize=8.0,color="#444444")
    fig.suptitle("K9-B dynamic constraint optimization: lambda, rho and SR constraint violation per episode (DQN / DDPG / SAC)",fontsize=13.5)
    fig.tight_layout(rect=[0,0,1,0.96]); save(fig,"K9_SR_CONSTRAINT_3X3")
    with open(DATA/"K9_SR_CONSTRAINT_SOURCE_DATA.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["algorithm","episode","rho_used","lambda_used","sr_m100","constraint_violation","param_update_this_episode","rho_after_update","lambda_after_update"])
        for au,al in ALGOS:
            for r in data_c[au]:
                w.writerow([au,r["episode"],r.get("rho_used"),r.get("lambda_used"),r.get("sr_m100"),r.get("constraint_violation"),r.get("param_update_this_episode"),r.get("rho_after_update"),r.get("lambda_after_update")])
    meta={"generated_at":__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"colors":COL,
          "shared_y_ranges":{"k9_reference_reward_mean":list(ranges["k9_reference_reward_mean"]),"sr":list(ranges["sr"]),
                             "success_single_step_avg_ms":list(ranges["success_single_step_avg_ms"]),"success_D_avg_ms":list(ranges["success_D_avg_ms"]),
                             "fast_failure":{k:list(v) for k,v in ff_ranges.items()}},
          "m100_points_per_series":{f"{c}-{a}":len(ser[(c,a)]) for c in CONFIGS for a,_ in ALGOS},
          "files":sorted([p.name for p in PLOTS.glob("K9_*")])}
    (DATA/"k9_plot_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("K9_PLOTS_DONE",meta["m100_points_per_series"],flush=True)
    return 0 if all(v==4901 for v in meta["m100_points_per_series"].values()) else 4
if __name__=="__main__":
    raise SystemExit(main())
