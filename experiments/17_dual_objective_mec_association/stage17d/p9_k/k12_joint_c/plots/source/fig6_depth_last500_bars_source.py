#!/usr/bin/env python3
"""K12-Joint-C Figures 1–8: exact layouts, depth/algorithm colors, PNG300dpi + PDF + source CSV + reproducible script.
No secondary smoothing: strict M100/M150/M200 rolling means from raw histories; bars/heatmaps are direct window aggregation."""
from __future__ import annotations
import argparse, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import j_common as jc, j_export as je
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ALGOS=["ppo","ddpg","td3"]
ALG_LABEL={"ppo":"PPO","ddpg":"DDPG","td3":"TD3"}
ALG_COL={"ppo":"#1F4E79","ddpg":"#C2185B","td3":"#5F7A8A"}
DEPTH_COL={2:"#1F77B4",3:"#FF7F0E"}
C6COL={"PPO-2x256":"#1F4E79","PPO-3x256":"#00A6D6","DDPG-2x256":"#C2185B","DDPG-3x256":"#E67E22","TD3-2x256":"#5F7A8A","TD3-3x256":"#2E8B57"}
GROUPS={
 "PPO-2x256":{"algo":"ppo","depth":2,"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["PPO-2x256"]["history_path"]).parent},
 "DDPG-3x256":{"algo":"ddpg","depth":3,"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["DDPG-3x256"]["history_path"]).parent},
 "TD3-3x256":{"algo":"td3","depth":3,"source":"historical","run_dir":Path(jc.CONFIG["historical_baseline_groups"]["TD3-3x256"]["history_path"]).parent},
 "PPO-3x256":{"algo":"ppo","depth":3,"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["ppo"]["run_dir"])},
 "DDPG-2x256":{"algo":"ddpg","depth":2,"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["ddpg"]["run_dir"])},
 "TD3-2x256":{"algo":"td3","depth":2,"source":"new_K12C","run_dir":Path(jc.CONFIG["algorithms"]["td3"]["run_dir"])},
}
WINDOWS12=[(s,min(s+499,6000)) for s in range(1,6001,500)]
MAN=[]
_CACHE={}
def rows(g):
    if g not in _CACHE: _CACHE[g]=je.load_rows(GROUPS[g]["run_dir"])
    return _CACHE[g]
def curves(g): return je.rolling_series(rows(g),windows=(100,150,200))
def setup():
    plt.rcParams.update({"axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.7,"font.size":10,"axes.titlesize":11.5,
                         "axes.labelsize":10.5,"legend.fontsize":8.5,"figure.titlesize":14,"savefig.bbox":"tight",
                         "figure.facecolor":"white","axes.facecolor":"white","lines.solid_capstyle":"round"})
def style(ax,title="",xlab="",ylab=""):
    ax.set_facecolor("white"); ax.grid(True,color="#dddddd",linewidth=0.7,alpha=0.9)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title,fontsize=11.5)
    if xlab: ax.set_xlabel(xlab,fontsize=10.5)
    if ylab: ax.set_ylabel(ylab,fontsize=10.5)
    ax.tick_params(labelsize=9)
def save_fig(fig,figid,stem,csvs):
    jc.PLOTS.mkdir(parents=True,exist_ok=True); jc.SRC.mkdir(parents=True,exist_ok=True)
    png=jc.PLOTS/f"{stem}.png"; pdf=jc.PLOTS/f"{stem}.pdf"; src=jc.SRC/f"{stem}_source.py"
    fig.savefig(png,dpi=300,facecolor="white"); fig.savefig(pdf,facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__,src)
    MAN.append({"figure":figid,"stem":stem,"png":str(png),"pdf":str(pdf),"source_csv":[str(x) for x in csvs],"source_script":str(src),"dpi":300,"time":jc.now_bjt()})
def wcsv(name,rows_,fields=None):
    p=jc.SRC/name; p.parent.mkdir(parents=True,exist_ok=True)
    if rows_: jc.write_csv(p,rows_,fieldnames=fields or list(rows_[0].keys()))
    else: p.write_text("",encoding="utf-8")
    return p
def out_of_range(vals,lo=0.5,hi=0.8):
    vv=[float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return bool(vv) and (min(vv)<lo-1e-12 or max(vv)>hi+1e-12)
def depth_groups(a):
    up=a.upper(); return f"{up}-2x256",f"{up}-3x256"
def maybe_full(fig_builder,should_full,figid,stem,csvs):
    save_fig(fig_builder(False),figid,stem,csvs)
    if should_full: save_fig(fig_builder(True),figid+"_fullrange",stem+"_fullrange",csvs)

# ---------------- Figure 1 ----------------
def fig1():
    data={g:curves(g) for g in GROUPS}; rs=[]
    for a in ALGOS:
        for g in depth_groups(a):
            eps,c=data[g]
            for i,ep in enumerate(eps):
                rs.append({"algorithm":a,"Algorithm":ALG_LABEL[a],"group":g,"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"episode":ep,
                           "reward_m100":c[100]["reward"][i],"reward_m200":c[200]["reward"][i]})
    csv=wcsv("fig1_depth_reward_m100_m200_source.csv",rs)
    flag=out_of_range([r[k] for r in rs for k in ("reward_m100","reward_m200")])
    def build(full):
        fig,axes=plt.subplots(2,3,figsize=(17,9.5),sharex=True)
        for ri,W in enumerate((100,200)):
            for ci,a in enumerate(ALGOS):
                ax=axes[ri,ci]
                for g in depth_groups(a):
                    eps,c=data[g]; dep=GROUPS[g]["depth"]
                    xs=[eps[i] for i,v in enumerate(c[W]["reward"]) if v is not None]; ys=[v for v in c[W]["reward"] if v is not None]
                    ax.plot(xs,ys,color=DEPTH_COL[dep],linewidth=2.2,linestyle="-",label=f"{dep}×256")
                style(ax,f"{ALG_LABEL[a]} — Reward M{W}","Episode" if ri==1 else "","Reward")
                ax.set_xlim(0,6000)
                if not full: ax.set_ylim(0.5,0.8)
                ax.legend(loc="best",frameon=False)
        fig.suptitle("Figure 1. K12-Joint-C network depth ablation — Reward M100 / M200 (2×256 vs 3×256, complete Ep1–6000)"+(" — FULL Y RANGE" if full else ""),y=0.995)
        fig.tight_layout(); return fig
    maybe_full(build,flag,"Figure1","fig1_depth_reward_m100_m200",[csv])

# ---------------- Figure 2 ----------------
def fig2():
    data={g:curves(g) for g in GROUPS}; rs=[]
    for g in GROUPS:
        eps,c=data[g]
        for i,ep in enumerate(eps):
            rs.append({"algorithm":GROUPS[g]["algo"],"Algorithm":ALG_LABEL[GROUPS[g]["algo"]],"group":g,"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"episode":ep,
                       "reward_m200":c[200]["reward"][i],"sr_pct_m200":(c[200]["sr"][i]*100.0 if c[200]["sr"][i] is not None else None),"L_success_ms_m200":c[200]["lat"][i]})
    csv=wcsv("fig2_depth_m200_reward_sr_latency_source.csv",rs)
    flag=out_of_range([r["reward_m200"] for r in rs])
    latmax=max([r["L_success_ms_m200"] for r in rs if r["L_success_ms_m200"] is not None] or [100.0])
    def build(full):
        fig,axes=plt.subplots(3,3,figsize=(17,12.5),sharex=True)
        specs=[("reward_m200","Reward M200","Reward"),("sr_pct_m200","Success Rate M200","SR (%)"),("L_success_ms_m200","Latency M200","Successful-task avg single-step latency (ms)")]
        for ri,a in enumerate(ALGOS):
            for ci,(key,title,ylab) in enumerate(specs):
                ax=axes[ri,ci]
                for g in depth_groups(a):
                    eps,c=data[g]; dep=GROUPS[g]["depth"]
                    if key=="reward_m200": xs=[eps[i] for i,v in enumerate(c[200]["reward"]) if v is not None]; ys=[v for v in c[200]["reward"] if v is not None]
                    elif key=="sr_pct_m200": xs=[eps[i] for i,v in enumerate(c[200]["sr"]) if v is not None]; ys=[v*100.0 for v in c[200]["sr"] if v is not None]
                    else: xs=[eps[i] for i,v in enumerate(c[200]["lat"]) if v is not None]; ys=[v for v in c[200]["lat"] if v is not None]
                    ax.plot(xs,ys,color=DEPTH_COL[dep],linewidth=2.2,linestyle="-",label=f"{dep}×256")
                style(ax,f"{ALG_LABEL[a]} — {title}","Episode" if ri==2 else "",ylab)
                ax.set_xlim(0,6000)
                if key=="reward_m200" and not full: ax.set_ylim(0.5,0.8)
                elif key=="sr_pct_m200": ax.set_ylim(0,100)
                elif key=="L_success_ms_m200": ax.set_ylim(0,max(50.0,latmax*1.05))
                ax.legend(loc="best",frameon=False)
        fig.suptitle("Figure 2. K12-Joint-C network depth ablation — M200 Reward / SR / Latency (complete Ep1–6000)"+(" — FULL Y RANGE" if full else ""),y=0.995)
        fig.tight_layout(); return fig
    maybe_full(build,flag,"Figure2","fig2_depth_m200_reward_sr_latency",[csv])

# ---------------- Figure 3 ----------------
def unified_rows(row_depth):
    up="2x256" if row_depth==2 else "3x256"
    return [f"{a.upper()}-{up}" for a in ALGOS]
def fig3():
    data={g:curves(g) for g in GROUPS}; rs=[]
    for dep in (2,3):
        for g in unified_rows(dep):
            eps,c=data[g]
            for i,ep in enumerate(eps):
                rs.append({"unified_depth":f"all_{dep}x256","algorithm":GROUPS[g]["algo"],"Algorithm":ALG_LABEL[GROUPS[g]["algo"]],"group":g,"source":GROUPS[g]["source"],"episode":ep,
                           "reward_m200":c[200]["reward"][i],"sr_pct_m200":(c[200]["sr"][i]*100.0 if c[200]["sr"][i] is not None else None),"L_success_ms_m200":c[200]["lat"][i]})
    csv=wcsv("fig3_unified_depth_m200_reward_sr_latency_source.csv",rs)
    flag=out_of_range([r["reward_m200"] for r in rs])
    latmax=max([r["L_success_ms_m200"] for r in rs if r["L_success_ms_m200"] is not None] or [100.0])
    specs=[("reward","Reward M200","Reward"),("sr","Success Rate M200","SR (%)"),("lat","Latency M200","Successful-task avg single-step latency (ms)")]
    def build(full):
        fig,axes=plt.subplots(2,3,figsize=(17,9.5),sharex=True)
        for ri,dep in enumerate((2,3)):
            for ci,(key,title,ylab) in enumerate(specs):
                ax=axes[ri,ci]
                for g in unified_rows(dep):
                    a=GROUPS[g]["algo"]; eps,c=data[g]
                    if key=="reward": xs=[eps[i] for i,v in enumerate(c[200]["reward"]) if v is not None]; ys=[v for v in c[200]["reward"] if v is not None]
                    elif key=="sr": xs=[eps[i] for i,v in enumerate(c[200]["sr"]) if v is not None]; ys=[v*100.0 for v in c[200]["sr"] if v is not None]
                    else: xs=[eps[i] for i,v in enumerate(c[200]["lat"]) if v is not None]; ys=[v for v in c[200]["lat"] if v is not None]
                    ax.plot(xs,ys,color=ALG_COL[a],linewidth=2.2,linestyle="-",label=ALG_LABEL[a])
                rowtag="All 2×256 (PPO hist / DDPG new / TD3 new)" if dep==2 else "All 3×256 (PPO new / DDPG hist / TD3 hist)"
                style(ax,f"{rowtag} — {title}","Episode" if ri==1 else "",ylab)
                ax.set_xlim(0,6000)
                if key=="reward" and not full: ax.set_ylim(0.5,0.8)
                elif key=="sr": ax.set_ylim(0,100)
                elif key=="lat": ax.set_ylim(0,max(50.0,latmax*1.05))
                ax.legend(loc="best",frameon=False)
        # enforce same column y-limits across the two unified rows (and full range if flagged)
        for ci,key in enumerate(("reward","sr","lat")):
            if key=="reward" and flagged[0]:
                lo=min(min([v for v in data[g][1][200]["reward"] if v is not None] for g in GROUPS), default=0.5); hi=max(max([v for v in data[g][1][200]["reward"] if v is not None] for g in GROUPS), default=0.8)
                for ri in (0,1): axes[ri,ci].set_ylim(min(lo,0.5) if lo<0.5 else 0.5, max(hi,0.8) if hi>0.8 else 0.8)
        fig.suptitle("Figure 3. Unified network-depth groups — M200 Reward / SR / Latency (same y scale per column)"+(" — FULL Y RANGE" if full else ""),y=0.995)
        fig.tight_layout(); return fig
    flagged=[flag]
    maybe_full(build,flag,"Figure3","fig3_unified_depth_m200_reward_sr_latency",[csv])

# ---------------- Figure 4 ----------------
def fig4():
    data={g:curves(g) for g in GROUPS}; rs=[]
    for g in GROUPS:
        eps,c=data[g]
        for i,ep in enumerate(eps):
            rs.append({"group":g,"algorithm":GROUPS[g]["algo"],"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"episode":ep,
                       "reward_m100":c[100]["reward"][i],"reward_m150":c[150]["reward"][i],"reward_m200":c[200]["reward"][i]})
    csv=wcsv("fig4_six_groups_reward_m100_m150_m200_source.csv",rs)
    flag=out_of_range([r[k] for r in rs for k in ("reward_m100","reward_m150","reward_m200")])
    def build(full):
        fig,axes=plt.subplots(1,3,figsize=(19,5.8),sharey=True)
        for ci,W in enumerate((100,150,200)):
            ax=axes[ci]
            for g in GROUPS:
                eps,c=data[g]
                xs=[eps[i] for i,v in enumerate(c[W]["reward"]) if v is not None]; ys=[v for v in c[W]["reward"] if v is not None]
                ax.plot(xs,ys,color=C6COL[g],linewidth=2.0,linestyle="-",label=g)
            style(ax,f"Reward M{W}","Episode","Reward" if ci==0 else "")
            ax.set_xlim(0,6000)
            if not full: ax.set_ylim(0.5,0.8)
            ax.legend(loc="best",frameon=False,fontsize=8,ncol=1)
        fig.suptitle("Figure 4. All six depth groups — Reward M100 / M150 / M200 (full Ep1–6000)"+(" — FULL Y RANGE" if full else ""),y=1.01)
        fig.tight_layout(); return fig
    maybe_full(build,flag,"Figure4","fig4_six_groups_reward_m100_m150_m200",[csv])

# ---------------- Figure 5 ----------------
def fig5():
    data={g:curves(g) for g in GROUPS}; rs=[]
    for g in GROUPS:
        eps,c=data[g]
        for i,ep in enumerate(eps):
            bw=c[200]["bandwidth_hz"][i]
            rs.append({"algorithm":GROUPS[g]["algo"],"Algorithm":ALG_LABEL[GROUPS[g]["algo"]],"group":g,"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"episode":ep,
                       "mean_power_w_m200":c[200]["power"][i],"mean_bandwidth_mhz_m200":(bw/1e6 if bw is not None else None),
                       "joint_sat95_pct_m200":(c[200]["joint_sat95"][i]*100.0 if c[200]["joint_sat95"][i] is not None else None)})
    csv=wcsv("fig5_depth_m200_resource_curves_source.csv",rs)
    specs=[("mean_power_w_m200","Mean Power M200","Mean transmit power P (W)",(0.05,0.2)),("mean_bandwidth_mhz_m200","Mean Bandwidth M200","Mean bandwidth B (MHz)",(2.0,10.0)),("joint_sat95_pct_m200","Joint Saturation@95 M200","Joint saturation@95 (%)",(0.0,100.0))]
    def build():
        fig,axes=plt.subplots(3,3,figsize=(17,12.5),sharex=True)
        for ri,a in enumerate(ALGOS):
            for ci,(key,title,ylab,ylim) in enumerate(specs):
                ax=axes[ri,ci]
                for g in depth_groups(a):
                    eps,c=data[g]; dep=GROUPS[g]["depth"]
                    if key=="mean_power_w_m200": xs=[eps[i] for i,v in enumerate(c[200]["power"]) if v is not None]; ys=[v for v in c[200]["power"] if v is not None]
                    elif key=="mean_bandwidth_mhz_m200": xs=[eps[i] for i,v in enumerate(c[200]["bandwidth_hz"]) if v is not None]; ys=[v/1e6 for v in c[200]["bandwidth_hz"] if v is not None]
                    else: xs=[eps[i] for i,v in enumerate(c[200]["joint_sat95"]) if v is not None]; ys=[v*100.0 for v in c[200]["joint_sat95"] if v is not None]
                    ax.plot(xs,ys,color=DEPTH_COL[dep],linewidth=2.2,linestyle="-",label=f"{dep}×256")
                style(ax,f"{ALG_LABEL[a]} — {title}","Episode" if ri==2 else "",ylab)
                ax.set_xlim(0,6000); ax.set_ylim(*ylim)
                ax.legend(loc="best",frameon=False)
        fig.suptitle("Figure 5. Resource utilization under network depth ablation — Mean P / Mean B / Joint saturation@95 (M200, Ep1–6000)",y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure5","fig5_depth_m200_resource_curves",[csv])

# ---------------- Figure 6 ----------------
def last500_metrics(g):
    m=je.summarize_window(rows(g),5501,6000)
    return {"Reward":m.get("reward_mean"),"SR":m.get("sr_pct"),"Latency":m.get("L_success_ms"),"SLE":m.get("training_sle")}
def fig6():
    data={g:last500_metrics(g) for g in GROUPS}; metrics=["Reward","SR","Latency","SLE"]; rs=[]
    for a in ALGOS:
        for g in depth_groups(a):
            for m in metrics:
                rs.append({"algorithm":a,"Algorithm":ALG_LABEL[a],"group":g,"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"metric":m,"window":"5501-6000","value":data[g][m]})
    csv=wcsv("fig6_depth_last500_bars_source.csv",rs,fields=["algorithm","Algorithm","group","depth_label","source","metric","window","value"])
    flag=out_of_range([r["value"] for r in rs if r["metric"]=="Reward"])
    ylabels={"Reward":"Reward mean","SR":"SR (%)","Latency":"Successful-task avg single-step latency (ms)","SLE":"SLE_train"}
    def build(full):
        fig,axes=plt.subplots(2,2,figsize=(13,9.5)); x=np.arange(len(ALGOS)); width=0.36
        for ax,metric in zip(axes.ravel(),metrics):
            for si,dep in enumerate((2,3)):
                ys=[data[f"{a.upper()}-{dep}x256"][metric] for a in ALGOS]; xs=x+(si-0.5)*width
                bars=ax.bar(xs,[0 if v is None else v for v in ys],width=width*0.94,color=DEPTH_COL[dep],edgecolor="white",linewidth=0.8,label=f"{dep}×256")
                for b,v in zip(bars,ys):
                    if v is None: continue
                    txt=f"{v:.3f}" if metric in ("Reward","SLE") else f"{v:.2f}"
                    ax.text(b.get_x()+b.get_width()/2,b.get_height(),txt,ha="center",va="bottom",fontsize=7.5,color="#222222")
            style(ax,metric,"",ylabels[metric]); ax.set_xticks(x); ax.set_xticklabels([ALG_LABEL[a] for a in ALGOS],fontsize=9)
            ax.set_xlim(-0.6,len(ALGOS)-0.4)
            if metric=="Reward":
                if not full: ax.set_ylim(0.5,0.8)
            elif metric=="SR": ax.set_ylim(0,105)
            else:
                mx=max([r["value"] for r in rs if r["metric"]==metric and r["value"] is not None] or [1.0]); ax.set_ylim(0,mx*1.15 if mx>0 else 1.0)
            ax.legend(loc="best",frameon=False,fontsize=8.5)
        fig.suptitle("Figure 6. Final last-500 (Ep5501–6000) bars — Reward / SR / Latency / SLE by algorithm and depth"+(" — FULL Y RANGE" if full else ""),y=0.995)
        fig.tight_layout(); return fig
    maybe_full(build,flag,"Figure6","fig6_depth_last500_bars",[csv])

# ---------------- Figure 7 ----------------
def last500_resource(g):
    m=je.summarize_window(rows(g),5501,6000); bw=m.get("mean_bandwidth_hz"); js=m.get("joint_sat95")
    return {"Mean Power":m.get("mean_power_w"),"Mean Bandwidth":(bw/1e6 if bw is not None else None),"JointSat95":(js*100.0 if js is not None else None)}
def fig7():
    data={g:last500_resource(g) for g in GROUPS}; metrics=["Mean Power","Mean Bandwidth","JointSat95"]; rs=[]
    for a in ALGOS:
        for g in depth_groups(a):
            for m in metrics:
                rs.append({"algorithm":a,"Algorithm":ALG_LABEL[a],"group":g,"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"metric":m,"window":"5501-6000","value":data[g][m]})
    csv=wcsv("fig7_depth_last500_resource_bars_source.csv",rs,fields=["algorithm","Algorithm","group","depth_label","source","metric","window","value"])
    specs=[("Mean Power","Mean Power (W)",(0,0.2)),("Mean Bandwidth","Mean Bandwidth (MHz)",(0,10.0)),("JointSat95","Joint saturation@95 (%)",(0,100.0))]
    def build():
        fig,axes=plt.subplots(1,3,figsize=(17,5.8)); x=np.arange(len(ALGOS)); width=0.36
        for ax,(metric,ylab,ylim) in zip(axes,specs):
            for si,dep in enumerate((2,3)):
                ys=[data[f"{a.upper()}-{dep}x256"][metric] for a in ALGOS]; xs=x+(si-0.5)*width
                bars=ax.bar(xs,[0 if v is None else v for v in ys],width=width*0.94,color=DEPTH_COL[dep],edgecolor="white",linewidth=0.8,label=f"{dep}×256")
                for b,v in zip(bars,ys):
                    if v is None: continue
                    txt=f"{v:.3f}" if metric=="Mean Power" else (f"{v:.2f}" if metric=="Mean Bandwidth" else f"{v:.1f}")
                    ax.text(b.get_x()+b.get_width()/2,b.get_height(),txt,ha="center",va="bottom",fontsize=7.5,color="#222222")
            style(ax,metric,"",ylab); ax.set_xticks(x); ax.set_xticklabels([ALG_LABEL[a] for a in ALGOS],fontsize=9)
            ax.set_xlim(-0.6,len(ALGOS)-0.4); ax.set_ylim(*ylim); ax.legend(loc="best",frameon=False,fontsize=8.5)
        fig.suptitle("Figure 7. Resource utilization in final last-500 (Ep5501–6000) — Mean Power / Mean Bandwidth / Joint saturation@95",y=1.01)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure7","fig7_depth_last500_resource_bars",[csv])

# ---------------- Figure 8 ----------------
def node_window_matrix(g):
    rr=rows(g); M=np.zeros((len(WINDOWS12),10),np.float64); cnts=np.zeros((len(WINDOWS12),10),np.float64)
    for wi,(s,e) in enumerate(WINDOWS12):
        c=np.zeros(10,np.float64)
        for r in rr:
            ep=int(r.get("episode",0))
            if ep<s or ep>e: continue
            mc=r.get("mec_selection_counts")
            if isinstance(mc,dict):
                for k,v in mc.items():
                    try: c[int(k)]+=float(v)
                    except Exception: pass
            elif isinstance(mc,list) and len(mc)==10:
                c+=np.asarray(mc,np.float64)
            elif isinstance(r.get("model_selection"),list) and len(r["model_selection"])==10:
                c+=np.asarray(r["model_selection"],np.float64)
        tot=c.sum(); cnts[wi]=c; M[wi]=c/tot if tot>0 else 0.0
    return M,cnts
def fig8():
    mats={g:node_window_matrix(g) for g in GROUPS}; rs=[]
    for g in GROUPS:
        M,cnts=mats[g]
        for wi,(s,e) in enumerate(WINDOWS12):
            tot=cnts[wi].sum()
            for node in range(10):
                rs.append({"group":g,"algorithm":GROUPS[g]["algo"],"depth_label":f"{GROUPS[g]['depth']}x256","source":GROUPS[g]["source"],"episode_start":s,"episode_end":e,"window":f"{s}-{e}","node":node,"selection_count":float(cnts[wi,node]),"total_selections":float(tot),"frequency":float(M[wi,node])})
    csv=wcsv("fig8_node_selection_heatmaps_source.csv",rs,fields=["group","algorithm","depth_label","source","episode_start","episode_end","window","node","selection_count","total_selections","frequency"])
    vmax=max(float(mats[g][0].max()) for g in GROUPS) or 1.0
    def build():
        fig,axes=plt.subplots(2,3,figsize=(19,9.0)); norm=Normalize(vmin=0.0,vmax=vmax); im=None
        for ri,dep in enumerate((2,3)):
            for ci,a in enumerate(ALGOS):
                ax=axes[ri,ci]; g=f"{a.upper()}-{dep}x256"; M=mats[g][0]
                im=ax.imshow(M,aspect="auto",origin="upper",cmap="viridis",norm=norm,interpolation="nearest")
                ax.set_title(f"{ALG_LABEL[a]} — {dep}×256",fontsize=11.5)
                ax.set_xticks(np.arange(len(WINDOWS12))); ax.set_xticklabels([f"{s}-{e}" for s,e in WINDOWS12],rotation=45,ha="right",fontsize=7.5)
                ax.set_yticks(np.arange(10)); ax.set_yticklabels([f"MEC {i}" for i in range(10)],fontsize=8.5)
                ax.set_xlabel("Episode window (500)" if ri==1 else ""); ax.set_ylabel("MEC node" if ci==0 else "")
                ax.grid(False)
                for spine in ax.spines.values(): spine.set_visible(True); spine.set_color("#999999")
        fig.suptitle("Figure 8. MEC node selection frequency heatmaps across 12×500 training windows (2×256 vs 3×256; consistent color scale)",y=0.995)
        fig.tight_layout(rect=[0,0,0.93,1])
        cax=fig.add_axes([0.945,0.15,0.012,0.70]); cb=fig.colorbar(im,cax=cax); cb.set_label("Node selection frequency",fontsize=10)
        return fig
    save_fig(build(),"Figure8","fig8_node_selection_heatmaps",[csv])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--figures",default="all"); args=ap.parse_args(); setup(); jc.ensure_dirs(); MAN.clear()
    fns={"1":fig1,"2":fig2,"3":fig3,"4":fig4,"5":fig5,"6":fig6,"7":fig7,"8":fig8}
    todo=list(fns) if args.figures=="all" else [x.strip() for x in args.figures.split(",") if x.strip()]
    for k in todo: fns[k]()
    jc.write_json_atomic(jc.PLOTS/"plots_manifest.json",{"time":jc.now_bjt(),"plots":MAN})
    print(json.dumps({"ok":True,"n_files":len(MAN),"figures":[m["figure"] for m in MAN],"stems":[m["stem"] for m in MAN]},ensure_ascii=False)); return 0
if __name__=="__main__": sys.exit(main())
