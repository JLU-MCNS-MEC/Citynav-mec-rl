#!/usr/bin/env python3
"""Figures 1-6 for K11-A-DDQN-DDPG-B64-LR-Compare-6000 (PNG 300dpi + PDF + source CSV)."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc
import cmp_analysis as ca

PLOTS=bc.PLOTS; SRC=bc.SRC; DATA=bc.DATA; DPI=int(bc.CONFIG["figures"]["dpi"])
COL={"orig_ddqn":"#56B4E9","orig_ddpg":"#E69F00","b128_lr1e4_ddqn":"#1F77B4","b128_lr1e4_ddpg":"#FF7F0E",
     "b64_lr5e5_ddqn":"#0072B2","b64_lr5e5_ddpg":"#D55E00","b64_lr1e3_ddqn":"#9467BD","b64_lr1e3_ddpg":"#8C564B",
     "b128_lr1e4_td3":"#009E73","b128_lr1e4_sac":"#CC79A7","original_ppo":"#000000"}
LAB={"orig_ddqn":"Original DDQN [256,256] decayed LR","orig_ddpg":"Original DDPG [256,256] decayed LR",
     "b128_lr1e4_ddqn":"DDQN 3x256 B128 fixed LR1e-4","b128_lr1e4_ddpg":"DDPG 3x256 B128 fixed LR1e-4",
     "b64_lr5e5_ddqn":"DDQN 3x256 B64 fixed LR5e-5","b64_lr5e5_ddpg":"DDPG 3x256 B64 fixed LR5e-5",
     "b64_lr1e3_ddqn":"DDQN 3x256 B64 fixed LR1e-3","b64_lr1e3_ddpg":"DDPG 3x256 B64 fixed LR1e-3",
     "b128_lr1e4_td3":"TD3 3x256 fixed LR1e-4","b128_lr1e4_sac":"SAC 3x256 fixed LR1e-4","original_ppo":"Original PPO"}

def fnum(x):
    try:
        if x is None or str(x).strip() in ("","None","nan","NaN"): return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None

def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
        "legend.fontsize":7.6,"xtick.labelsize":8,"ytick.labelsize":8,"axes.grid":True,"grid.color":"#D9D9D9",
        "grid.linewidth":0.6,"grid.alpha":0.8,"axes.edgecolor":"#555555","axes.linewidth":0.8,
        "lines.linewidth":1.5,"lines.linestyle":"-","legend.frameon":True,"legend.framealpha":0.95,
        "legend.edgecolor":"#CCCCCC","figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})

def save(fig,base):
    png=PLOTS/f"{base}.png"; pdf=PLOTS/f"{base}.pdf"
    fig.savefig(png,dpi=DPI,bbox_inches="tight",facecolor="white"); fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
    return {"png":str(png),"pdf":str(pdf),"png_bytes":png.stat().st_size,"pdf_bytes":pdf.stat().st_size,"dpi":DPI}

def load_all():
    out={}
    for d in ca.series_defs():
        s=ca.enrich(ca.load_series(d)); out[s["key"]]=s
    return out

def pts(s,key):
    return [(r["episode"],r[key]) for r in s["rows"] if r.get(key) is not None]

def plot(ax,s,key,color,label,lw=1.5):
    p=pts(s,key)
    if p: ax.plot([x[0] for x in p],[x[1] for x in p],color=color,lw=lw,linestyle="-",label=label)

def yrange_vals(vals,lo_default=None,pad=0.05):
    v=[x for x in vals if x is not None and math.isfinite(float(x))]
    if not v: return (0.0,1.0)
    lo,hi=min(v),max(v)
    if hi-lo<1e-9: lo-=0.01; hi+=0.01
    span=hi-lo
    return max(0.0,lo-pad*span),hi+pad*span

def main():
    style(); bc.ensure_dirs(); S=load_all(); manifest={"time":bc.now_bjt(),"experiment":bc.EXP,"dpi":DPI,"colors":COL,"figures":{}}
    # ---------- Fig1: 2x3 DDQN/DDPG 4 configs reward M100/M150/M200 ----------
    fig1_keys={"ddqn":["orig_ddqn","b128_lr1e4_ddqn","b64_lr5e5_ddqn","b64_lr1e3_ddqn"],
               "ddpg":["orig_ddpg","b128_lr1e4_ddpg","b64_lr5e5_ddpg","b64_lr1e3_ddpg"]}
    all1=[]; src1=[]
    for algo in ("ddqn","ddpg"):
        for k in fig1_keys[algo]:
            for r in S[k]["rows"]:
                all1 += [r["reward_m100"],r["reward_m150"],r["reward_m200"]]
                src1.append({"series_key":k,"series_label":LAB[k],"algorithm":algo,"episode":r["episode"],
                             "reward_m100":r["reward_m100"],"reward_m150":r["reward_m150"],"reward_m200":r["reward_m200"]})
    bc.write_csv(SRC/"fig1_source.csv",src1)
    if all1:
        mn,mx=min([x for x in all1 if x is not None]),max([x for x in all1 if x is not None])
        y1=(0.45,0.75) if mn>=0.45 and mx<=0.75 else (min(0.45,mn-0.02),max(0.75,mx+0.02))
    else: y1=(0.45,0.75)
    def draw_fig1(ylim,suffix,note=None):
        fig,axes=plt.subplots(2,3,figsize=(18.0,9.0),sharex=True)
        for ri,algo in enumerate(("ddqn","ddpg")):
            for ci,wk in enumerate(("reward_m100","reward_m150","reward_m200")):
                ax=axes[ri,ci]
                for k in fig1_keys[algo]:
                    plot(ax,S[k],wk,COL[k],LAB[k])
                ax.set_xlim(0,6000); ax.set_ylim(*ylim)
                ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Reward {wk.replace('reward_','').upper()}")
                ax.set_xlabel("Episode"); ax.set_ylabel("Reward" if ci==0 else "")
        axes[0,0].legend(loc="lower right",fontsize=7.5); axes[1,0].legend(loc="lower right",fontsize=7.5)
        title=f"K11-A DDQN/DDPG Learning-Rate Comparison — Reward Convergence (M100/M150/M200; y={ylim[0]:.3f}–{ylim[1]:.3f})"
        if note: title += "\n" + note
        fig.suptitle(title,y=1.01 if not note else 1.03); fig.tight_layout()
        return save(fig,"fig1_ddqn_ddpg_lr_comparison_reward"+suffix)
    manifest["figures"]["fig1"]=draw_fig1(y1,"",f"Unified zoom range; actual range [{min([x for x in all1 if x is not None]):.4f}, {max([x for x in all1 if x is not None]):.4f}]")
    # extra 0.5-1.0 y version (all curves may be within; note outliers if any)
    out_lo=[x for x in all1 if x is not None and x<0.5]; out_hi=[x for x in all1 if x is not None and x>1.0]
    note=f"Fixed y=0.5-1.0; actual data range [{min([x for x in all1 if x is not None]):.4f}, {max([x for x in all1 if x is not None]):.4f}]"
    if out_lo or out_hi: note += f"; points outside y-range are NOT interpolated (below0.5: {len(out_lo)}, above1.0: {len(out_hi)})"
    manifest["figures"]["fig1_reward_ylim_0.5_1.0"]=draw_fig1((0.5,1.0),"_reward_ylim_0.5_1.0",note)
    # ---------- Fig2/3: per-algo 2x3 (M100/M200 x Reward/SR/Latency) 4 configs ----------
    def make_algo(algo,base,title):
        keys=fig1_keys[algo]; src=[]
        rvals=[]; lvals=[]
        for k in keys:
            for r in S[k]["rows"]:
                src.append({"series_key":k,"series_label":LAB[k],"algorithm":algo,"episode":r["episode"],
                            "reward_m100":r["reward_m100"],"reward_m200":r["reward_m200"],"sr_m100_pct":(r["sr100"]*100 if r["sr100"] is not None else None),
                            "sr_m200_pct":(r["sr200"]*100 if r["sr200"] is not None else None),
                            "success_latency_m100_ms":r["lat100"],"success_latency_m200_ms":r["lat200"]})
                rvals += [r["reward_m100"],r["reward_m200"]]; lvals += [r["lat100"],r["lat200"]]
        bc.write_csv(SRC/f"{base}_source.csv",src)
        ry=yrange_vals(rvals); lmax=max([x for x in lvals if x is not None],default=200.0); lhi=math.ceil(lmax/25.0)*25.0
        fig,axes=plt.subplots(2,3,figsize=(18.0,8.6),sharex=True)
        for ri,wk in enumerate(("100","200")):
            for ci,metric in enumerate(("reward","sr","lat")):
                ax=axes[ri,ci]
                for k in keys:
                    if metric=="reward": plot(ax,S[k],f"reward_m{wk}",COL[k],LAB[k])
                    elif metric=="sr": plot(ax,S[k],f"sr{wk}",COL[k],LAB[k])
                    else: plot(ax,S[k],f"lat{wk}",COL[k],LAB[k])
                ax.set_xlim(0,6000)
                if metric=="reward": ax.set_ylim(*ry); ax.set_ylabel("Reward"); ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Reward M{wk}")
                elif metric=="sr": ax.set_ylim(0,100); ax.set_ylabel("SR (%)"); ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} SR M{wk} (%)")
                else: ax.set_ylim(0,lhi); ax.set_ylabel("Success Mean Step Latency (ms)"); ax.set_title(f"({chr(97+ri*3+ci)}) {algo.upper()} Success Latency M{wk} (ms)")
                ax.set_xlabel("Episode")
        axes[0,0].legend(loc="lower right",fontsize=7.5); axes[1,0].legend(loc="lower right",fontsize=7.5)
        fig.suptitle(title,y=0.995); fig.tight_layout()
        return save(fig,base)
    manifest["figures"]["fig2"]=make_algo("ddqn","fig2_ddqn_three_metrics","K11-A DDQN Learning-Rate Comparison — Reward / SR / Success Latency (M100 & M200)")
    manifest["figures"]["fig3"]=make_algo("ddpg","fig3_ddpg_three_metrics","K11-A DDPG Learning-Rate Comparison — Reward / SR / Success Latency (M100 & M200)")
    # ---------- Fig4/5: five algorithms fixed 5e-5 / fixed 1e-3 ----------
    common_ref=["b128_lr1e4_sac","b128_lr1e4_td3","original_ppo"]
    fig4_keys=["b64_lr5e5_ddqn","b64_lr5e5_ddpg"]+common_ref
    fig5_keys=["b64_lr1e3_ddqn","b64_lr1e3_ddpg"]+common_ref
    def collect(keys,name):
        src=[]; rv=[]; lv=[]
        for k in keys:
            for r in S[k]["rows"]:
                src.append({"series_key":k,"series_label":LAB[k],"episode":r["episode"],
                            "reward_m100":r["reward_m100"],"reward_m200":r["reward_m200"],
                            "sr_m100_pct":(r["sr100"]*100 if r["sr100"] is not None else None),"sr_m200_pct":(r["sr200"]*100 if r["sr200"] is not None else None),
                            "success_latency_m100_ms":r["lat100"],"success_latency_m200_ms":r["lat200"]})
                rv += [r["reward_m100"],r["reward_m200"]]; lv += [r["lat100"],r["lat200"]]
        bc.write_csv(SRC/f"{name}_source.csv",src)
        return rv,lv
    rv4,lv4=collect(fig4_keys,"fig4"); rv5,lv5=collect(fig5_keys,"fig5")
    rv_all=[x for x in rv4+rv5 if x is not None]; lv_all=[x for x in lv4+lv5 if x is not None]
    r_all=(min(rv_all)-0.05*(max(rv_all)-min(rv_all)),max(rv_all)+0.05*(max(rv_all)-min(rv_all))) if rv_all else (0.45,0.75)
    lhi_all=math.ceil(max(lv_all,default=200.0)/25.0)*25.0
    def draw5(keys,base,title,note):
        fig,axes=plt.subplots(2,3,figsize=(18.0,8.8),sharex=True)
        for ri,wk in enumerate(("100","200")):
            for ci,metric in enumerate(("reward","sr","lat")):
                ax=axes[ri,ci]
                for k in keys: 
                    if metric=="reward": plot(ax,S[k],f"reward_m{wk}",COL[k],LAB[k])
                    elif metric=="sr": plot(ax,S[k],f"sr{wk}",COL[k],LAB[k])
                    else: plot(ax,S[k],f"lat{wk}",COL[k],LAB[k])
                ax.set_xlim(0,6000)
                if metric=="reward": ax.set_ylim(*r_all); ax.set_ylabel("Reward"); ax.set_title(f"({chr(97+ri*3+ci)}) Reward M{wk}")
                elif metric=="sr": ax.set_ylim(0,100); ax.set_ylabel("SR (%)"); ax.set_title(f"({chr(97+ri*3+ci)}) SR M{wk} (%)")
                else: ax.set_ylim(0,lhi_all); ax.set_ylabel("Success Mean Step Latency (ms)"); ax.set_title(f"({chr(97+ri*3+ci)}) Success Latency M{wk} (ms)")
                ax.set_xlabel("Episode")
        axes[0,0].legend(loc="lower right",fontsize=7.3); axes[1,0].legend(loc="lower right",fontsize=7.3)
        fig.suptitle(title+"\n"+note,y=1.01); fig.tight_layout()
        return save(fig,base)
    note=f"Unified y across Fig4 & Fig5: Reward [{r_all[0]:.3f},{r_all[1]:.3f}], SR [0,100], Latency [0,{lhi_all:.0f}] ms. Historical series stop at their actual last episode (no extrapolation)."
    manifest["figures"]["fig4"]=draw5(fig4_keys,"fig4_five_algorithms_fixed5e5","K11-A Fixed LR 5e-5 (B64) — Five-Algorithm Comparison (M100 & M200)",note)
    manifest["figures"]["fig5"]=draw5(fig5_keys,"fig5_five_algorithms_fixed1e3","K11-A Fixed LR 1e-3 (B64) — Five-Algorithm Comparison (M100 & M200)",note)
    # ---------- Fig6: stability diagnostics (LR comparison) ----------
    keys6=["b128_lr1e4_ddqn","b128_lr1e4_ddpg","b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg"]
    colors6={"b128_lr1e4_ddqn":"#7F7F7F","b128_lr1e4_ddpg":"#BDBDBD","b64_lr5e5_ddqn":"#0072B2","b64_lr5e5_ddpg":"#D55E00","b64_lr1e3_ddqn":"#9467BD","b64_lr1e3_ddpg":"#8C564B"}
    metrics6=[("q_value","Q Value (M100)"),("target_q","Target Q (M100)"),("td_error","|TD Error| (M100)"),("critic_loss","Critic Loss (M100)"),
              ("actor_loss","Actor Loss (M100)"),("gradient_norm","Gradient Norm (M100)"),("max_node_share","Max Node Share (M100)"),("entropy","Action Entropy (M100)")]
    # compute rolling 100 for each series/metric and source
    def roll_metric(s,key,W=100):
        vals=[r.get(key) for r in s["rows"]]; out=[None]*len(vals); acc=[]
        for i,v in enumerate(vals):
            acc.append(v)
            if i+1>=W:
                vv=[x for x in acc[i+1-W:i+1] if x is not None]
                if vv: out[i]=float(np.mean([abs(x) for x in vv])) if key=="td_error" else float(np.mean(vv))
        return out
    fig6={}; src6=[]
    for k in keys6:
        s=S[k]; rec={}
        for key,_ in metrics6:
            rec[key]=roll_metric(s,key)
            for i,r in enumerate(s["rows"]):
                src6.append({"series_key":k,"series_label":LAB[k],"episode":r["episode"],"metric":key,"rolling100_value":rec[key][i]})
        fig6[k]=rec
    bc.write_csv(SRC/"fig6_source.csv",src6)
    fig,axes=plt.subplots(2,4,figsize=(24.0,9.5),sharex=True)
    for idx,(key,title) in enumerate(metrics6):
        ax=axes[idx//4,idx%4]
        for k in keys6:
            vals=fig6[k][key]; x=[r["episode"] for r in S[k]["rows"]]; y=vals
            if any(v is not None for v in y): ax.plot(x,y,color=colors6[k],lw=1.35,linestyle="-",label=LAB[k])
        ax.set_title(title); ax.set_xlim(0,6000); ax.set_xlabel("Episode"); ax.set_ylabel(key)
    axes[0,0].legend(loc="best",fontsize=7.0); axes[0,1].legend(loc="best",fontsize=7.0)
    fig.suptitle("K11-A DDQN/DDPG Training Stability Diagnostics by Learning Rate (rolling 100; unavailable historical fields are gaps, not fabricated)",y=1.01)
    fig.tight_layout(); manifest["figures"]["fig6"]=save(fig,"fig6_training_stability_diagnostics")
    # extra: fig1/2/4/5 y-range? done fig1 extra.
    bc.write_json_atomic(PLOTS/"plot_manifest.json",manifest)
    bc.write_json_atomic(DATA/"plots_done.json",{"time":bc.now_bjt(),"figures":list(manifest["figures"].keys())})
    print(json.dumps({"figures":list(manifest["figures"].keys()),"dpi":DPI},ensure_ascii=False))
if __name__=="__main__": main()
