#!/usr/bin/env python3
"""K12-Joint-D Figures 1–7: exact layouts, real data, PNG300dpi + PDF + source CSV + reproducible script."""
from __future__ import annotations
import csv, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import j_export as je
ALGOS=dc.ALGOS; LAB=dc.LABELS
COL={"ppo":"#1F4E79","ddpg":"#C2185B","td3":"#5F7A8A"}
MAN=[]
def setup():
    plt.rcParams.update({"axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.7,"font.size":10,"axes.titlesize":11.5,"axes.labelsize":10.5,
        "legend.fontsize":8.5,"figure.titlesize":14,"savefig.bbox":"tight","figure.facecolor":"white","axes.facecolor":"white","lines.solid_capstyle":"round"})
def style(ax,title="",xlab="",ylab=""):
    ax.set_facecolor("white"); ax.grid(True,color="#dddddd",linewidth=0.7,alpha=0.9)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title,fontsize=11.5)
    if xlab: ax.set_xlabel(xlab,fontsize=10.5)
    if ylab: ax.set_ylabel(ylab,fontsize=10.5)
    ax.tick_params(labelsize=9)
def save_fig(fig,figid,stem,csvs):
    dc.PLOTS.mkdir(parents=True,exist_ok=True); dc.SRC.mkdir(parents=True,exist_ok=True)
    png=dc.PLOTS/f"{stem}.png"; pdf=dc.PLOTS/f"{stem}.pdf"; py=dc.SRC/f"{stem}_source.py"
    fig.savefig(png,dpi=300,facecolor="white"); fig.savefig(pdf,facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__,py)
    MAN.append({"figure":figid,"stem":stem,"png":str(png),"pdf":str(pdf),"source_csv":[str(x) for x in csvs],"source_script":str(py),"dpi":300,"time":dc.now_bjt()})
def wcsv(name,rows,fields=None):
    p=dc.SRC/name; p.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        with open(p,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields or list(rows[0].keys()),extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
    else: p.write_text("",encoding="utf-8")
    return p
def rcsv(p):
    with open(p,newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
def fv(r,k,default=None):
    try:
        v=r.get(k)
        if v is None or v=="": return default
        x=float(v); return x if math.isfinite(x) else default
    except Exception: return default

def fig1(sel,trrows):
    # M200 curves from raw histories
    data={}; rows_csv=[]
    for a in ALGOS:
        histp=Path(dc.CONFIG["algorithms"][a]["full_history"]); rr=je.load_rows(histp.parent)
        eps,c=je.rolling_series(rr,windows=(200,)); data[a]=(eps,c)
        sel_ep=int(sel[a]["selected_episode"]); sel_i=None
        for i,e in enumerate(eps):
            if int(e)==sel_ep: sel_i=i; break
        for i,e in enumerate(eps):
            rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"episode":int(e),"reward_m200":c[200]["reward"][i],
                "sr_pct_m200":(c[200]["sr"][i]*100.0 if c[200]["sr"][i] is not None else None),
                "latency_m200":c[200]["lat"][i],"c1_selected_episode":sel_ep,
                "c1_selected_reward_m200":(c[200]["reward"][sel_i] if sel_i is not None else None)})
    csvp=wcsv("fig1_training_curves_m200_source.csv",rows_csv)
    latmax=max([r["latency_m200"] for r in rows_csv if r["latency_m200"] is not None] or [150.0])
    def build():
        fig,axes=plt.subplots(1,3,figsize=(19,5.8))
        specs=[("reward_m200","Episode Reward M200","Reward"),("sr_pct_m200","Success Rate M200","SR (%)"),("latency_m200","Success Avg Single-Step Latency M200","Latency (ms)")]
        for ci,(key,title,ylab) in enumerate(specs):
            ax=axes[ci]
            for a in ALGOS:
                eps,c=data[a]; W=200
                if key=="reward_m200": vals=c[W]["reward"]; ys=vals
                elif key=="sr_pct_m200": ys=[(v*100.0 if v is not None else None) for v in c[W]["sr"]]
                else: ys=c[W]["lat"]
                xs=[int(eps[i]) for i,v in enumerate(ys) if v is not None]; yy=[v for v in ys if v is not None]
                ax.plot(xs,yy,color=COL[a],linewidth=2.2,linestyle="-",label=LAB[a])
                sel_ep=int(sel[a]["selected_episode"])
                # find value nearest selected episode with non-None
                val=None
                for e,v in zip(xs,yy):
                    if e==sel_ep: val=v; break
                if val is None:
                    # M200 at selected ep always available since ep>=3500; fallback nearest
                    pass
                else:
                    ax.scatter([sel_ep],[val],marker="*",s=190,color=COL[a],edgecolor="black",linewidth=0.8,zorder=6,label=f"{LAB[a]} C1 selected Ep{sel_ep}")
                    ax.annotate(f"Ep{sel_ep}",xy=(sel_ep,val),xytext=(6,8),textcoords="offset points",fontsize=7.5,color="#222222")
            style(ax,title,"Episode",ylab); ax.set_xlim(0,6000)
            if key=="reward_m200": ax.set_ylim(0.5,0.82)
            elif key=="sr_pct_m200": ax.set_ylim(0,100)
            else: ax.set_ylim(0,max(150.0,math.ceil(latmax*1.05)))
            ax.legend(loc="best",frameon=False,fontsize=7.8)
        fig.suptitle("Figure 1. K12-Joint-D three formal 2×256 algorithms — Training curves M200 (Ep1–6000) with C1-selected checkpoints marked",y=1.01)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure1","fig1_training_curves_m200",[csvp])

def fig2(devrows):
    csvp=wcsv("fig2_dev300_candidate_comparison_source.csv",devrows,fields=["algorithm","Algorithm","episode","selected","avg_reward","sr_pct","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle","checkpoint_sha256"])
    epsl=dc.EPS
    def build():
        fig,axes=plt.subplots(2,2,figsize=(13,9.2))
        specs=[("avg_reward","(a) C1 Score / Average Reward","Reward"),("avg_reward","(b) Average Reward","Reward"),("sr_pct","(c) SR","SR (%)"),("success_avg_single_step_latency_ms","(d) Success Avg Single-Step Latency","Latency (ms)")]
        for ax,(key,title,ylab) in zip(axes.ravel(),specs):
            for a in ALGOS:
                ar=[r for r in devrows if r["algorithm"]==a]
                ar=sorted(ar,key=lambda r:int(r["episode"]))
                xs=[int(r["episode"]) for r in ar]; ys=[fv(r,key) for r in ar]
                ax.plot(xs,ys,color=COL[a],linewidth=2.0,marker="o",markersize=6,linestyle="-",label=LAB[a])
                sel=[r for r in ar if str(r.get("selected")).lower() in ("true","1")]
                if sel:
                    sr=sel[0]; se=int(sr["episode"]); sv=fv(sr,key)
                    if sv is not None:
                        ax.scatter([se],[sv],marker="*",s=190,color=COL[a],edgecolor="black",linewidth=0.8,zorder=6)
                        ax.annotate(f"sel Ep{se}",xy=(se,sv),xytext=(5,7),textcoords="offset points",fontsize=7.5,color="#222222")
            style(ax,title,"Checkpoint Episode",ylab)
            ax.set_xticks(epsl); ax.set_xticklabels([str(e) for e in epsl])
            if key=="sr_pct": ax.set_ylim(0,100)
            if key=="success_avg_single_step_latency_ms": ax.set_ylim(0,max(150.0,math.ceil(max([fv(r,key,0) for r in devrows])*1.15)))
            if key=="avg_reward":
                mx=max([fv(r,key,0) for r in devrows]); mn=min([fv(r,key,1) for r in devrows]); ax.set_ylim(max(0.0,mn-0.03),min(1.0,mx+0.03))
            ax.legend(loc="best",frameon=False,fontsize=8)
        fig.suptitle("Figure 2. Dev-300 C1 screening across 6 candidate checkpoints (Ep3500–6000) for PPO-2×256 / DDPG-2×256 / TD3-2×256 (300 tasks each; stars = C1 selected)",y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure2","fig2_dev300_candidate_comparison",[csvp])

def val_dict(valrows): return {r["algorithm"]:r for r in valrows}
def fig3(valrows):
    v=val_dict(valrows); csvp=wcsv("fig3_val_seen_closed_loop_source.csv",[{"algorithm":a,"Algorithm":LAB[a],"avg_reward":fv(v[a],"avg_reward"),"sle":fv(v[a],"sle"),"sr_pct":fv(v[a],"sr_pct"),"sr":fv(v[a],"sr"),"success_avg_single_step_latency_ms":fv(v[a],"success_avg_single_step_latency_ms")} for a in ALGOS])
    def build():
        fig,axes=plt.subplots(2,2,figsize=(13,9.0)); x=np.arange(len(ALGOS))
        specs=[("avg_reward","(a) Average Reward","Average Reward",lambda v_:f"{v_:.4f}"),("sle","(b) SLE","SLE",lambda v_:f"{v_:.4f}"),
               ("sr_pct","(c) SR","SR (%)",lambda v_:f"{v_:.2f}"),("success_avg_single_step_latency_ms","(d) Success Avg Single-Step Latency","Latency (ms)",lambda v_:f"{v_:.2f}")]
        for ax,(key,title,ylab,fmt) in zip(axes.ravel(),specs):
            ys=[fv(v[a],key) for a in ALGOS]
            bars=ax.bar(x,ys,width=0.56,color=[COL[a] for a in ALGOS],edgecolor="white",linewidth=0.8)
            for b,yy in zip(bars,ys):
                if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),fmt(yy),ha="center",va="bottom",fontsize=8.5,color="#222222")
            style(ax,title,"","")
            ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS],fontsize=10)
            ax.set_ylabel(ylab,fontsize=10.5)
            if key=="sr_pct": ax.set_ylim(0,100)
            elif key=="avg_reward": ax.set_ylim(0,1.0)
            elif key=="sle": ax.set_ylim(0,max(0.6,max([y for y in ys if y is not None] or [0.5])*1.25))
            else: ax.set_ylim(0,max([y for y in ys if y is not None] or [1.0])*1.25)
        fig.suptitle("Figure 3. Val-Seen full closed-loop results (2498 tasks each) — PPO-2×256 / DDPG-2×256 / TD3-2×256",y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure3","fig3_val_seen_closed_loop",[csvp])

def fig4(valrows):
    v=val_dict(valrows); csvp=wcsv("fig4_val_seen_comprehensive_source.csv",[{"algorithm":a,"Algorithm":LAB[a],"metric":"SLE","value":fv(v[a],"sle"),"unit":"0-1"} for a in ALGOS]+[{"algorithm":a,"Algorithm":LAB[a],"metric":"Average Reward","value":fv(v[a],"avg_reward"),"unit":"0-1"} for a in ALGOS]+[{"algorithm":a,"Algorithm":LAB[a],"metric":"SR","value":fv(v[a],"sr"),"unit":"0-1"} for a in ALGOS]+[{"algorithm":a,"Algorithm":LAB[a],"metric":"Success Avg Single-Step Latency","value":fv(v[a],"success_avg_single_step_latency_ms"),"unit":"ms"} for a in ALGOS])
    def build():
        fig,axes=plt.subplots(1,2,figsize=(15,5.9)); x=np.arange(len(ALGOS))
        ax=axes[0]
        sle=[fv(v[a],"sle") for a in ALGOS]; rw=[fv(v[a],"avg_reward") for a in ALGOS]; sr=[fv(v[a],"sr") for a in ALGOS]
        bars=ax.bar(x-0.22,sle,width=0.30,color="#AED6F1",edgecolor="#5D6D7E",linewidth=0.8,label="SLE")
        for b,yy in zip(bars,sle):
            if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{yy:.4f}",ha="center",va="bottom",fontsize=8)
        ax.plot(x+0.12,rw,color="#E67E22",marker="o",markersize=8,linewidth=2.2,label="Average Reward")
        for xi,yy in zip(x+0.12,rw):
            ax.text(xi,yy+0.035,f"{yy:.4f}",ha="center",va="bottom",fontsize=8,color="#A04000")
        ax.plot(x+0.22,sr,color="#1F4E79",marker="s",markersize=8,linewidth=2.2,label="SR")
        for xi,yy in zip(x+0.22,sr):
            ax.text(xi,yy+0.035,f"{yy:.4f}",ha="center",va="bottom",fontsize=8,color="#1F4E79")
        style(ax,"(a) SLE / Average Reward / SR (unified 0–1)","","Value [0–1]")
        ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,1.05); ax.legend(loc="best",frameon=False)
        ax=axes[1]; lat=[fv(v[a],"success_avg_single_step_latency_ms") for a in ALGOS]
        ax.plot(x,lat,color="#1F4E79",marker="o",markersize=9,linewidth=2.2,linestyle="-")
        for xi,yy in zip(x,lat):
            if yy is not None: ax.text(xi,yy+max(lat)*0.02,f"{yy:.2f} ms",ha="center",va="bottom",fontsize=9,color="#222222")
        style(ax,"(b) Success Avg Single-Step Latency","","Latency (ms)")
        ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,max(lat)*1.18 if lat else 1)
        fig.suptitle("Figure 4. Val-Seen comprehensive comparison (2498 tasks each)",y=1.01); fig.tight_layout(); return fig
    save_fig(build(),"Figure4","fig4_val_seen_comprehensive",[csvp])

def fig5(valrows,resrows):
    v=val_dict(valrows)
    def get(a,key):
        for r in resrows:
            if r["algorithm"]==a and r["subset"]=="all" and r["method"]=="task_equal": return fv(r,key)
        return None
    src=[]
    for a in ALGOS:
        for k in ["mean_power_w","mean_bandwidth_mhz","power_sat95","bandwidth_sat95","joint_sat95","joint_exact_max","power_sat90","power_sat99","bandwidth_sat90","bandwidth_sat99","joint_sat90","joint_sat99"]:
            src.append({"algorithm":a,"Algorithm":LAB[a],"metric":k,"value":get(a,k),"method":"task_equal"})
    csvp=wcsv("fig5_val_seen_resource_usage_source.csv",src)
    def build():
        fig,axes=plt.subplots(2,2,figsize=(13,9.2)); x=np.arange(len(ALGOS))
        # a mean power
        ax=axes[0,0]; ys=[get(a,"mean_power_w") for a in ALGOS]; bars=ax.bar(x,ys,width=0.56,color=[COL[a] for a in ALGOS],edgecolor="white")
        for b,yy in zip(bars,ys):
            if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{yy:.4f}",ha="center",va="bottom",fontsize=8.5)
        style(ax,"(a) Average Transmit Power","","Power (W)"); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,0.25)
        ax=axes[0,1]; ys=[get(a,"mean_bandwidth_mhz") for a in ALGOS]; bars=ax.bar(x,ys,width=0.56,color=[COL[a] for a in ALGOS],edgecolor="white")
        for b,yy in zip(bars,ys):
            if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{yy:.2f}",ha="center",va="bottom",fontsize=8.5)
        style(ax,"(b) Average Bandwidth","","Bandwidth (MHz)"); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,12)
        ax=axes[1,0]; w=0.36
        for si,(key,lab,c) in enumerate([("power_sat95","Power Sat@95","#E67E22"),("bandwidth_sat95","Bandwidth Sat@95","#2E86C1")]):
            ys=[100*get(a,key) for a in ALGOS]; xs=x+(si-0.5)*w
            bars=ax.bar(xs,ys,width=w*0.94,color=c,edgecolor="white",label=lab)
            for b,yy in zip(bars,ys):
                if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{yy:.1f}",ha="center",va="bottom",fontsize=7.5)
        style(ax,"(c) Power / Bandwidth Saturation @95","","Saturation (%)"); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,110); ax.legend(loc="best",frameon=False,fontsize=8.5)
        ax=axes[1,1]; w=0.36
        for si,(key,lab,c) in enumerate([("joint_sat95","Joint Sat@95","#C2185B"),("joint_exact_max","Joint exact max","#7F8C8D")]):
            ys=[100*get(a,key) for a in ALGOS]; xs=x+(si-0.5)*w
            bars=ax.bar(xs,ys,width=w*0.94,color=c,edgecolor="white",label=lab)
            for b,yy in zip(bars,ys):
                if yy is not None: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{yy:.1f}",ha="center",va="bottom",fontsize=7.5)
        style(ax,"(d) Joint Resource Saturation","","Saturation (%)"); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS]); ax.set_ylim(0,110); ax.legend(loc="best",frameon=False,fontsize=8.5)
        fig.suptitle("Figure 5. Val-Seen resource usage (task-equal mean over 2498 tasks)",y=0.995); fig.tight_layout(); return fig
    save_fig(build(),"Figure5","fig5_val_seen_resource_usage",[csvp])

def fig6(energy_rows):
    def get(a,key,subset="all"):
        for r in energy_rows:
            if r["algorithm"]==a and r["subset"]==subset: return fv(r,key)
        return None
    metrics=[("mean_task_total_energy_j","(a) Mean Task Total Energy","Energy (J)",lambda v:f"{v:.1f}"),
             ("max_task_total_energy_j","(b) Max Task Total Energy","Energy (J)",lambda v:f"{v:.1f}"),
             ("mean_transmission_energy_j","(c) Mean Communication Energy (TX)","Energy (J)",lambda v:f"{v:.4f}"),
             ("mean_hovering_energy_j","(d) Mean Service Hovering Energy","Energy (J)",lambda v:f"{v:.1f}"),
             ("min_remaining_energy_j","(e) Min Remaining Energy","Energy (J)",lambda v:f"{v:.0f}"),
             ("max_battery_usage_ratio","(f) Max Battery Usage Ratio","Usage ratio",lambda v:f"{100*v:.2f}%")]
    src=[]
    for a in ALGOS:
        for key,title,ylab,fmt in metrics:
            src.append({"algorithm":a,"Algorithm":LAB[a],"metric":key,"metric_title":title,"value":get(a,key)})
    csvp=wcsv("fig6_val_seen_energy_source.csv",src)
    def build():
        fig,axes=plt.subplots(2,3,figsize=(18,9.4)); x=np.arange(len(ALGOS))
        for ax,(key,title,ylab,fmt) in zip(axes.ravel(),metrics):
            ys=[get(a,key) for a in ALGOS]
            if key=="max_battery_usage_ratio": ys=[(100*y if y is not None else None) for y in ys]
            bars=ax.bar(x,ys,width=0.56,color=[COL[a] for a in ALGOS],edgecolor="white")
            for b,yy in zip(bars,ys):
                if yy is not None:
                    txt=f"{yy:.2f}%" if key=="max_battery_usage_ratio" else fmt(yy)
                    ax.text(b.get_x()+b.get_width()/2,b.get_height(),txt,ha="center",va="bottom",fontsize=8.2)
            style(ax,title,"",ylab); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS])
            ax.set_ylim(0,max([y for y in ys if y is not None] or [1.0])*1.18)
        fig.suptitle("Figure 6. Val-Seen energy profile (2498 tasks each; panel c has independent scale so TX energy is visible)",y=0.995); fig.tight_layout(); return fig
    save_fig(build(),"Figure6","fig6_val_seen_energy",[csvp])

def fig7(valrows,devrows,trrows,sel):
    v=val_dict(valrows)
    def devsel(a):
        for r in devrows:
            if r["algorithm"]==a and str(r.get("selected")).lower() in ("true","1"): return r
        return None
    def trrow(a,seg):
        for r in trrows:
            if r["algorithm"]==a and r["segment"]==seg: return r
        return {}
    stages=[("training_last500","Training last500 (Ep5501–6000)","#7F8C8D"),("training_c1_window","Training C1-window","#AED6F1"),("dev300_selected","Dev-300 selected","#E67E22"),("val_seen","Val-Seen","#1F4E79")]
    metrics=[("avg_reward","Reward","Reward"),("sr_pct","SR","SR (%)"),("success_avg_single_step_latency_ms","Success Avg Single-Step Latency","Latency (ms)"),("sle","SLE","SLE")]
    src=[]
    for a in ALGOS:
        d=devsel(a) or {}; vv=v[a]
        for stage,slab,col in stages:
            if stage=="training_last500": tr=trrow(a,"last500_ep5501_6000")
            elif stage=="training_c1_window": tr=trrow(a,"c1_selected_500window")
            else: tr={}
            for key,mlab,ylab in metrics:
                if stage.startswith("training"): val=fv(tr,key)
                elif stage=="dev300_selected": val=fv(d,key)
                else: val=fv(vv,key)
                src.append({"algorithm":a,"Algorithm":LAB[a],"stage":stage,"stage_label":slab,"metric":key,"metric_label":mlab,"value":val})
    csvp=wcsv("fig7_training_dev_val_comparison_source.csv",src)
    def build():
        fig,axes=plt.subplots(2,2,figsize=(15,10)); x=np.arange(len(ALGOS)); w=0.20
        for ax,(key,mlab,ylab) in zip(axes.ravel(),metrics):
            for si,(stage,slab,col) in enumerate(stages):
                ys=[]
                for a in ALGOS:
                    matches=[r["value"] for r in src if r["algorithm"]==a and r["stage"]==stage and r["metric"]==key]
                    ys.append(matches[0] if matches else None)
                xs=x+(si-1.5)*w
                bars=ax.bar(xs,[0 if yy is None else yy for yy in ys],width=w*0.92,color=col,edgecolor="white",linewidth=0.6,label=slab)
                for b,yy in zip(bars,ys):
                    if yy is not None:
                        txt=f"{yy:.3f}" if key in ("avg_reward","sle") else f"{yy:.2f}"
                        ax.text(b.get_x()+b.get_width()/2,b.get_height(),txt,ha="center",va="bottom",fontsize=5.8,rotation=90)
            style(ax,mlab,"","")
            ax.set_ylabel(ylab,fontsize=10.5); ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ALGOS])
            allv=[r["value"] for r in src if r["metric"]==key and r["value"] is not None]
            if key=="sr_pct": ax.set_ylim(0,100)
            elif key=="sle": ax.set_ylim(0,max(allv or [1])*1.22)
            else: ax.set_ylim(0,max(allv or [1])*1.25)
            ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.12),ncol=2,frameon=False,fontsize=7.5)
        fig.suptitle("Figure 7. Training (last500 & C1-window) vs Dev-300 selected vs Val-Seen closed-loop — Reward / SR / Latency / SLE",y=0.995)
        fig.tight_layout(); return fig
    save_fig(build(),"Figure7","fig7_training_dev_val_comparison",[csvp])

def main():
    dc.ensure_dirs(); setup(); MAN.clear()
    sel=dc.read_json(dc.DEV/"selected_checkpoints.json",{}) or {}
    devrows=rcsv(dc.DATA/"dev300_candidate_metrics_full.csv"); valrows=rcsv(dc.DATA/"val_seen_metrics_summary.csv")
    resrows=rcsv(dc.DATA/"val_seen_resource_stats.csv"); energy_rows=rcsv(dc.DATA/"val_seen_energy_stats.csv"); trrows=rcsv(dc.DATA/"training_reference_metrics.csv")
    fig1(sel,trrows); fig2(devrows); fig3(valrows); fig4(valrows); fig5(valrows,resrows); fig6(energy_rows); fig7(valrows,devrows,trrows,sel)
    dc.write_json_atomic(dc.PLOTS/"plots_manifest.json",{"time":dc.now_bjt(),"plots":MAN})
    print(json.dumps({"ok":True,"n":len(MAN),"stems":[m["stem"] for m in MAN]},ensure_ascii=False)); return 0
if __name__=="__main__": sys.exit(main())
