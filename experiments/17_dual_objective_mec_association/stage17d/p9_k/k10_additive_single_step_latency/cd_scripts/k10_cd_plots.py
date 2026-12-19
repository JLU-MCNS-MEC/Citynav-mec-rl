#!/usr/bin/env python3
"""K10-C/D required figures (M100 real trailing-100 windows; PNG>=300dpi + PDF + source CSV)."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent; K10=HERE.parent; DATA=K10/"cd_data"; PLOTS=K10/"cd_plots"; PLOTS.mkdir(exist_ok=True)
DPI=300
ALGOS=["DQN","PPO","DDPG"]; ALG_COLORS={"DQN":"#1f77b4","PPO":"#d62728","DDPG":"#2ca02c"}
CONFIGS=["K10-A","K10-C","K10-D"]; CFG_COLORS={"K10-A":"#1f77b4","K10-C":"#ff7f0e","K10-D":"#2ca02c"}
CFG_STYLES={"K10-A":"-","K10-C":"--","K10-D":":"}; CFG_MARKERS={"K10-A":"o","K10-C":"s","K10-D":"^"}
plt.rcParams.update({"font.size":8.5,"axes.titlesize":9.2,"axes.labelsize":8.5,"legend.fontsize":7.0,"axes.grid":True,
    "grid.alpha":0.25,"grid.linewidth":0.5,"lines.linewidth":1.4,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":DPI,"savefig.dpi":DPI})
REQ_STEMS=["K10_CD_M100_2x3","K10_ACD_WEIGHT_ABLATION_M100_3x3","K10_ACD_REWARD_ZOOM_M100","K10_ACD_PER_ALGORITHM_M100_3x3",
           "K10_CD_SUCCESS_FAILURE_DIAGNOSTICS","K10_ACD_LAST500_COMPARISON","K10_ACD_SR_LATENCY_TRADEOFF","K9A_K10D_SUCCESS_GATING_COMPARISON"]
EXT_STEM="K10_C_FIVE_ALGORITHMS_M100"

def read_csv(p):
    rows=[]
    with open(p,newline="") as fh:
        for r in csv.DictReader(fh):
            for k,v in list(r.items()):
                if v is None or v=="": r[k]=None; continue
                if k in ("experiment","config_name","algorithm","period","window_start","window_end","n_episodes","n","n_success","n_failure","n_windows","category","pair","metric","status","e1_failure_reasons","e2_failure_reasons","e1_expert_ratio","e2_expert_ratio"):
                    try:
                        if k in ("window_start","window_end","n_episodes","n","n_success","n_failure","n_windows"): r[k]=int(float(v))
                    except Exception: pass
                else:
                    try: r[k]=float(v)
                    except Exception: pass
            rows.append(r)
    return rows

def save(fig,stem):
    fig.savefig(PLOTS/f"{stem}.png",dpi=DPI,bbox_inches="tight"); fig.savefig(PLOTS/f"{stem}.pdf",bbox_inches="tight"); plt.close(fig)

def write_src(stem,rows,fields=None):
    if not rows: return
    fields=fields or list(rows[0].keys())
    with open(PLOTS/f"{stem}_source.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({k:("" if r.get(k) is None else r.get(k)) for k in fields})

def line(ax,rows,exp,alg,xkey,ykey,color,label=None,style="-",marker=None):
    sub=[r for r in rows if r["experiment"]==exp and r["algorithm"]==alg and r.get(ykey) is not None]
    sub.sort(key=lambda r:r[xkey])
    if sub: ax.plot([r[xkey] for r in sub],[r[ykey] for r in sub],color=color,linestyle=style,label=label,linewidth=1.35)

def xlim(ax): ax.set_xlim(0,5000); ax.set_xlabel("Episode"); ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True)); ax.margins(x=0)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--require-all",action="store_true"); args=ap.parse_args()
    m_cd=read_csv(DATA/"K10_CD_M100_SOURCE_DATA.csv")
    m_acd=read_csv(DATA/"K10_ACD_M100_SOURCE_DATA.csv")
    m_k9d=read_csv(DATA/"K9_K10D_M100_SOURCE_DATA.csv")
    last500=read_csv(DATA/"K10_ACD_LAST500_COMPARISON.csv")
    stab=read_csv(DATA/"K10_ACD_REWARD_STABILITY.csv")
    trade=read_csv(DATA/"K10_ACD_SR_LATENCY_TRADEOFF.csv")
    common=read_csv(DATA/"K10_ACD_COMMON_REFERENCE_REWARD.csv")
    # 1. K10_CD_M100_2x3
    fig,axes=plt.subplots(2,3,figsize=(12.2,6.6))
    lat_vals=[r["success_single_step_avg_ms"] for r in m_cd if r.get("success_single_step_avg_ms") is not None]
    ymin,ymax=(min(lat_vals),max(lat_vals)) if lat_vals else (0,1); pad=(ymax-ymin)*0.05 or 1
    for ri,exp in enumerate(["K10-C","K10-D"]):
        for ci,(key,title,yl) in enumerate([("actual_reward_mean","Episode Reward (M100)",(0,1)),("sr","Success Rate (M100)",(0,1)),("success_single_step_avg_ms","Success Avg Single-Step Latency (ms, M100)",(ymin-pad,ymax+pad))]):
            ax=axes[ri][ci]
            for alg in ALGOS: line(ax,m_cd,exp,alg,"window_end",key,ALG_COLORS[alg],alg)
            ax.set_title(f"{exp}: {title}")
            if ci==0: ax.set_ylabel("M100 Reward")
            elif ci==1: ax.set_ylabel("Success Rate"); ax.axhline(0.5,color="#444444",ls="--",lw=0.8); ax.set_ylim(0,1)
            else: ax.set_ylabel("Latency (ms)")
            if ci==0: ax.set_ylim(0,1)
            xlim(ax); ax.legend(loc="best")
    fig.suptitle("K10-C / K10-D Core Training Curves (M100, 3 DRL algorithms, 5000 episodes)",y=1.02)
    fig.tight_layout(); save(fig,"K10_CD_M100_2x3")
    write_src("K10_CD_M100_2x3",m_cd,["experiment","algorithm","window_start","window_end","actual_reward_mean","sr","success_single_step_avg_ms"])
    # 2. 3x3 weight ablation
    fig,axes=plt.subplots(3,3,figsize=(12.2,9.6))
    lat_vals=[r["success_single_step_avg_ms"] for r in m_acd if r.get("success_single_step_avg_ms") is not None]
    ymin,ymax=(min(lat_vals),max(lat_vals)) if lat_vals else (0,1); pad=(ymax-ymin)*0.05 or 1
    titles=["Actual Episode Reward (M100)","Success Rate (M100)","Success Avg Single-Step Latency (ms, M100)"]
    keys=["actual_reward_mean","sr","success_single_step_avg_ms"]
    for ri,exp in enumerate(CONFIGS):
        for ci in range(3):
            ax=axes[ri][ci]
            for alg in ALGOS: line(ax,m_acd,exp,alg,"window_end",keys[ci],ALG_COLORS[alg],alg)
            ax.set_title(f"{exp} ({'0.1/0.9' if exp=='K10-A' else '0.2/0.8' if exp=='K10-C' else '0.3/0.7'}): {titles[ci]}")
            if ri==2: ax.set_xlabel("Episode"); ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.set_xlim(0,5000); ax.margins(x=0)
            if ci==0: ax.set_ylim(0,1); ax.set_ylabel("M100 Reward")
            elif ci==1: ax.set_ylim(0,1); ax.axhline(0.5,color="#444444",ls="--",lw=0.8); ax.set_ylabel("Success Rate")
            else: ax.set_ylim(ymin-pad,ymax+pad); ax.set_ylabel("Latency (ms)")
            ax.legend(loc="best")
    fig.suptitle("K10-A / K10-C / K10-D Weight Ablation (M100, DQN/PPO/DDPG)",y=1.01); fig.tight_layout()
    save(fig,"K10_ACD_WEIGHT_ABLATION_M100_3x3"); write_src("K10_ACD_WEIGHT_ABLATION_M100_3x3",m_acd,["experiment","algorithm","window_start","window_end","actual_reward_mean","sr","success_single_step_avg_ms"])
    # 3. reward zoom
    def draw_zoom(ylim_zero,stem_suffix):
        fig,axes=plt.subplots(1,3,figsize=(12.2,3.6))
        vals=[r["actual_reward_mean"] for r in m_acd if r.get("actual_reward_mean") is not None]
        lo,hi=(0.0,1.0) if ylim_zero else (min(vals)-0.01,max(vals)+0.01)
        for i,exp in enumerate(CONFIGS):
            ax=axes[i]
            for alg in ALGOS: line(ax,m_acd,exp,alg,"window_end","actual_reward_mean",ALG_COLORS[alg],alg)
            ax.set_title(f"{exp} Episode Reward (M100)" + (" [0-1]" if ylim_zero else " [zoom]"))
            ax.set_xlabel("Episode"); ax.set_ylabel("M100 Reward"); ax.set_ylim(lo,hi); xlim(ax); ax.legend(loc="best")
        fig.suptitle("K10-A / K10-C / K10-D Reward Zoom (M100)",y=1.03); fig.tight_layout()
        save(fig,stem_suffix); write_src(stem_suffix,m_acd,["experiment","algorithm","window_start","window_end","actual_reward_mean"])
    draw_zoom(False,"K10_ACD_REWARD_ZOOM_M100")
    draw_zoom(True,"K10_ACD_REWARD_ZOOM_M100_0_1")
    # 4. per-algorithm 3x3 (unified reference reward = R_ref_9A; plus source has all refs)
    fig,axes=plt.subplots(3,3,figsize=(12.2,9.6))
    lat_vals=[r["success_single_step_avg_ms"] for r in m_acd if r.get("success_single_step_avg_ms") is not None]
    ymin,ymax=(min(lat_vals),max(lat_vals)) if lat_vals else (0,1); pad=(ymax-ymin)*0.05 or 1
    for ri,alg in enumerate(ALGOS):
        for ci,(key,title) in enumerate([("r_ref_9A_mean","Unified Reference Reward R_ref_9A (M100)"),("sr","Success Rate (M100)"),("success_single_step_avg_ms","Success Avg Single-Step Latency (ms, M100)")]):
            ax=axes[ri][ci]
            for exp in CONFIGS:
                line(ax,m_acd,exp,alg,"window_end",key,CFG_COLORS[exp],f"{exp}",CFG_STYLES[exp])
            ax.set_title(f"{alg}: {title}")
            if ci==0: ax.set_ylabel("M100 R_ref_9A"); ax.set_ylim(0,1)
            elif ci==1: ax.axhline(0.5,color="#444444",ls="--",lw=0.8); ax.set_ylim(0,1); ax.set_ylabel("Success Rate")
            else: ax.set_ylim(ymin-pad,ymax+pad); ax.set_ylabel("Latency (ms)")
            if ri==2: ax.set_xlabel("Episode"); ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.set_xlim(0,5000); ax.margins(x=0); ax.legend(loc="best")
    fig.suptitle("Per-Algorithm Weight Comparison: K10-A vs K10-C vs K10-D (M100)",y=1.01); fig.tight_layout()
    save(fig,"K10_ACD_PER_ALGORITHM_M100_3x3"); write_src("K10_ACD_PER_ALGORITHM_M100_3x3",m_acd,["experiment","algorithm","window_start","window_end","r_ref_9A_mean","sr","success_single_step_avg_ms"])
    # 5. success/failure diagnostics (last500 K10-C/D)
    runs=[(exp,alg,f"{exp}-{alg}") for exp in ["K10-C","K10-D"] for alg in ALGOS]
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.0))
    panels=[("Success vs Failure Avg Single-Step Latency (ms)","success_single_step_avg_ms","failure_single_step_avg_ms","Latency (ms)"),
            ("Success vs Failure Avg Cumulative Latency (ms)","success_D_avg_ms","failure_D_avg_ms","Cumulative D (ms)"),
            ("Success vs Failure Avg Decision Steps","success_steps_mean","failure_steps_mean","Steps"),
            ("Success vs Failure Avg Episode Reward","success_reward_mean","failure_reward_mean","Reward")]
    by={}
    for r in last500:
        if r.get("period")=="last500" and r["experiment"] in ("K10-C","K10-D") and r["algorithm"] in ALGOS:
            by[(r["experiment"],r["algorithm"])]=r
    src5=[]
    for pi,(title,sk,fk,ylab) in enumerate(panels):
        ax=axes[pi//2][pi%2]; x=np.arange(len(runs)); w=0.36; sv=[]; fv=[]
        for i,(exp,alg,lab) in enumerate(runs):
            r=by.get((exp,alg),{}); a=r.get(sk); b=r.get(fk); sv.append(a or 0); fv.append(b or 0)
            src5.append({"panel":title,"run":lab,"success":a,"failure":b})
        ax.bar(x-w/2,sv,w,label="Success",color="#4c72b0",edgecolor="white",linewidth=0.5)
        ax.bar(x+w/2,fv,w,label="Failure",color="#c44e52",edgecolor="white",linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels([r[2] for r in runs],rotation=25,ha="right",fontsize=7); ax.set_title(title); ax.set_ylabel(ylab); ax.legend(loc="best")
    fig.suptitle("K10-C / K10-D Success vs Failure Diagnostics (last 500 episodes)",y=1.01); fig.tight_layout()
    save(fig,"K10_CD_SUCCESS_FAILURE_DIAGNOSTICS"); write_src("K10_CD_SUCCESS_FAILURE_DIAGNOSTICS",src5)
    # 6. last500 comparison bars
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.2))
    first_map={(r["experiment"],r["algorithm"]):r for r in common if r.get("period")=="first500" and r.get("status")=="ok"}
    l500_map={(r["experiment"],r["algorithm"]):r for r in last500 if r.get("period")=="last500" and r["algorithm"] in ALGOS}
    stab_map={(r["experiment"],r["algorithm"]):r for r in stab}
    pdefs=[("SR","sr",lambda e,a: l500_map[(e,a)]["sr"]*100,"%"),
           ("Success Avg Single-Step Latency (ms)","success_single_step_avg_ms",lambda e,a: l500_map[(e,a)]["success_single_step_avg_ms"],"ms"),
           ("Success Avg Cumulative D (ms)","success_D_avg_ms",lambda e,a: l500_map[(e,a)]["success_D_avg_ms"],"ms"),
           ("Unified Ref R_ref_9A","r_ref_9A_mean",lambda e,a: l500_map[(e,a)]["r_ref_9A_mean"],""),
           ("Actual Reward Gain (last500 - first500)","reward_gain",lambda e,a: l500_map[(e,a)]["actual_reward_mean"]-first_map[(e,a)]["actual_reward_mean"],""),
           ("Last1000 M100 Std (actual reward)","m100_std",lambda e,a: stab_map[(e,a)]["actual_m100_std"],"")]
    src6=[]
    for pi,(title,key,fn,unit) in enumerate(pdefs):
        ax=axes[pi//3][pi%3]; x=np.arange(len(ALGOS)); w=0.26
        vals_all=[]
        for ci,exp in enumerate(CONFIGS):
            vals=[]; 
            for ai,alg in enumerate(ALGOS):
                try: v=fn(exp,alg)
                except Exception: v=None
                vals.append(v); vals_all.append(v if v is not None else 0)
                src6.append({"metric":title,"experiment":exp,"algorithm":alg,"value":v,"unit":unit})
            ax.bar(x+(ci-1)*w,[v if v is not None else 0 for v in vals],w,label=exp,color=CFG_COLORS[exp],edgecolor="white",linewidth=0.5)
            for xi,v in zip(x+(ci-1)*w,vals):
                if v is not None: ax.annotate(f"{v:.2f}" if abs(v)<10 else f"{v:.1f}",(xi,v),ha="center",va="bottom",fontsize=5.8,rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(ALGOS); ax.set_title(title); ax.set_ylabel(unit); ax.legend(loc="best",ncol=3,fontsize=6.5)
        if key=="sr": ax.set_ylim(0,100)
        if key in ("r_ref_9A_mean","reward_gain"): ax.axhline(0,color="#888888",lw=0.5)
    fig.suptitle("K10-A / K10-C / K10-D Final Last-500 Comparison (annotated values)",y=1.01); fig.tight_layout()
    save(fig,"K10_ACD_LAST500_COMPARISON"); write_src("K10_ACD_LAST500_COMPARISON",src6)
    # 7. SR-latency tradeoff scatter
    def draw_scatter(period,stem):
        rows=[r for r in trade if r.get("period")==period and r.get("success_single_step_ms") is not None and r.get("sr") is not None]
        fig,ax=plt.subplots(figsize=(6.8,5.2))
        for r in rows:
            alg=r["algorithm"]; cfg=r["experiment"]
            ax.scatter(r["success_single_step_ms"],r["sr"]*100,color=ALG_COLORS.get(alg,"#333333"),marker=CFG_MARKERS[cfg],s=80,edgecolor="white",linewidth=0.8,zorder=3)
            ax.annotate(f"{cfg.replace('K10-','')}-{alg}",(r["success_single_step_ms"],r["sr"]*100),xytext=(4,4),textcoords="offset points",fontsize=7)
        # Pareto front
        pts=sorted([(r["success_single_step_ms"],r["sr"]*100,r["experiment"]+"-"+r["algorithm"]) for r in rows])
        front=[]; best_sr=-1e9
        for x,y,l in pts:
            if y>best_sr: front.append((x,y,l)); best_sr=y
        if front: ax.plot([p[0] for p in front],[p[1] for p in front],color="#555555",ls="--",lw=1.0,label="Pareto front (SR↑, Latency↓)")
        ax.axhline(50,color="#444444",ls=":",lw=0.9); ax.set_xlabel("Success Avg Single-Step Latency (ms)"); ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"SR vs Success Single-Step Latency Tradeoff ({period})")
        # legends for alg color & config marker
        from matplotlib.lines import Line2D
        handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor=ALG_COLORS[a],markersize=8,label=a) for a in ALGOS]
        handles+=[Line2D([0],[0],marker=CFG_MARKERS[c],color='w',markerfacecolor='#777777',markersize=8,label=c) for c in CONFIGS]
        ax.legend(handles=handles,loc="best",ncol=2,fontsize=6.8)
        ax.grid(True,alpha=0.25); fig.tight_layout(); save(fig,stem)
        write_src(stem,rows)
    draw_scatter("last500","K10_ACD_SR_LATENCY_TRADEOFF")
    draw_scatter("last1000","K10_ACD_SR_LATENCY_TRADEOFF_LAST1000")
    # 8. K9-A vs K10-D gating comparison (DQN, DDPG)
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.0))
    panels8=[("Actual Episode Reward (M100)","actual_reward_mean","M100 Reward",(0,1)),
             ("Unified Reference Reward R_ref_9A (M100)","r_ref_9A_mean","M100 R_ref_9A",(0,1)),
             ("Success Rate (M100)","sr","Success Rate",(0,1)),
             ("Success Avg Single-Step Latency (ms, M100)","success_single_step_avg_ms","Latency (ms)",None)]
    latv=[r["success_single_step_avg_ms"] for r in m_k9d if r.get("success_single_step_avg_ms") is not None]
    for pi,(title,key,ylab,ylim) in enumerate(panels8):
        ax=axes[pi//2][pi%2]
        for alg in ["DQN","DDPG"]:
            for exp in ["K9-A","K10-D"]:
                line(ax,m_k9d,exp,alg,"window_end",key,ALG_COLORS[alg],f"{exp}-{alg}",("-" if exp=="K10-D" else "--"))
        ax.set_title(title); ax.set_ylabel(ylab)
        if ylim: ax.set_ylim(0,1)
        elif latv: ax.set_ylim(min(latv)*0.95,max(latv)*1.05)
        if pi==2: ax.axhline(0.5,color="#444444",ls="--",lw=0.8)
        xlim(ax); ax.legend(loc="best",ncol=2,fontsize=6.4)
    fig.suptitle("K9-A (success-gated) vs K10-D (additive, 0.3/0.7): DQN and DDPG",y=1.01); fig.tight_layout()
    save(fig,"K9A_K10D_SUCCESS_GATING_COMPARISON"); write_src("K9A_K10D_SUCCESS_GATING_COMPARISON",m_k9d,["experiment","algorithm","window_start","window_end","actual_reward_mean","r_ref_9A_mean","sr","success_single_step_avg_ms"])
    # 9. K10-C five-algorithm extension curves (DQN/PPO/DDPG/TD3/SAC, M100)
    five_p=DATA/"K10_C_FIVE_ALGORITHMS_M100_SOURCE_DATA.csv"
    if not five_p.exists():
        print("MISSING_EXT_SOURCE",five_p,flush=True); return 5
    five=read_csv(five_p)
    algs5=["DQN","PPO","DDPG","TD3","SAC"]
    col5={"DQN":"#1f77b4","PPO":"#d62728","DDPG":"#2ca02c","TD3":"#9467bd","SAC":"#ff7f0e"}
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.7))
    lat5=[r["success_single_step_avg_ms"] for r in five if r.get("success_single_step_avg_ms") is not None]
    ymin5,ymax5=(min(lat5),max(lat5)) if lat5 else (0,1); pad5=(ymax5-ymin5)*0.05 or 1
    p5=[("actual_reward_mean","Episode Reward (M100)","M100 Reward",(0,1),False),
        ("sr","Success Rate (M100)","Success Rate",(0,1),True),
        ("success_single_step_avg_ms","Success Avg Single-Step Latency (ms, M100)","Latency (ms)",(ymin5-pad5,ymax5+pad5),False)]
    for ax,(key,title,ylab,ylim,hline) in zip(axes,p5):
        for alg in algs5:
            line(ax,five,"K10-C",alg,"window_end",key,col5[alg],alg)
        ax.set_title(f"K10-C: {title}"); ax.set_ylabel(ylab); ax.set_xlabel("Episode")
        ax.set_xlim(0,5000); ax.set_ylim(*ylim); ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True)); ax.margins(x=0)
        if hline: ax.axhline(0.5,color="#444444",ls="--",lw=0.8)
        ax.legend(loc="best",ncol=2,fontsize=6.2)
    fig.suptitle("K10-C (alpha=0.2, beta=0.8) Five-Algorithm Training Curves (base 3 + TD3/SAC extension, M100, 5000 episodes)",y=1.03)
    fig.tight_layout(); save(fig,EXT_STEM)
    write_src(EXT_STEM,five,["experiment","algorithm","window_start","window_end","actual_reward_mean","r_ref_9A_mean","sr","success_single_step_avg_ms"])
    # verify required stems
    missing=[]
    for stem in REQ_STEMS+[EXT_STEM]:
        for suf in [".png",".pdf","_source.csv"]:
            if not (PLOTS/f"{stem}{suf}").exists(): missing.append(f"{stem}{suf}")
    print("K10_CD_PLOTS_DONE stems",len(REQ_STEMS)+1,"missing",missing,flush=True)
    return 0 if (not missing or not args.require_all) else 4

if __name__=="__main__": raise SystemExit(main())
