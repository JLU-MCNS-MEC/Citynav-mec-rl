#!/usr/bin/env python3
"""Stage7: 9 figures exact layouts, real data, PNG>=300dpi + PDF + source CSV + scripts.
No smoothing/fitting/interpolation; complete backward M100/M150/M200 windows starting at 100/150/200;
unified colors: PPO deep blue, DDPG red, TD3 orange, SAC-Hybrid green, SAC-Original gray-purple."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COL={"ppo":"#1F4E79","ddpg":"#C62828","td3":"#E67E22","sac_hybrid":"#2E7D32","sac_original":"#7E6A8E"}
LAB={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid","sac_original":"SAC-Original"}
ALGOS4=["ppo","ddpg","td3","sac_hybrid"]
FIG_DIR=ROOT/"plots"/"figures"; SRC_DIR=ROOT/"plots"/"source"
FIG_DIR.mkdir(parents=True,exist_ok=True); SRC_DIR.mkdir(parents=True,exist_ok=True)
MAN=[]
SAC_ORIG_HIST="/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original/history.jsonl"

def setup():
    plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei","DejaVu Sans"],
        "font.family":"sans-serif","axes.unicode_minus":False,"axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.7,
        "font.size":10,"axes.titlesize":11.5,"axes.labelsize":10.5,"legend.fontsize":8.5,"figure.titlesize":14,
        "savefig.bbox":"tight","figure.facecolor":"white","axes.facecolor":"white","lines.solid_capstyle":"round"})
def style(ax,title="",xlab="",ylab=""):
    ax.set_facecolor("white"); ax.grid(True,color="#dddddd",linewidth=0.7,alpha=0.9)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title,fontsize=11.5)
    if xlab: ax.set_xlabel(xlab,fontsize=10.5)
    if ylab: ax.set_ylabel(ylab,fontsize=10.5)
    ax.tick_params(labelsize=9)
def wcsv(name,rows,fields=None):
    p=SRC_DIR/name
    if rows:
        fields=fields or list(rows[0].keys())
        with open(p,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
    else: p.write_text("",encoding="utf-8")
    return p
def save_fig(fig,figid,stem,csvs):
    png=FIG_DIR/f"{stem}.png"; pdf=FIG_DIR/f"{stem}.pdf"; py=SRC_DIR/"s_plots.py"
    fig.savefig(png,dpi=300,facecolor="white"); fig.savefig(pdf,facecolor="white"); plt.close(fig)
    shutil.copyfile(__file__,py)
    MAN.append({"figure":figid,"stem":stem,"png":str(png.relative_to(ROOT)),"pdf":str(pdf.relative_to(ROOT)),
                "source_csv":[str(Path(x).relative_to(ROOT)) if str(x).startswith(str(ROOT)) else str(x) for x in csvs],
                "source_script":str(py.relative_to(ROOT)),"dpi":300,"time":dc.now_bjt()})

def load_rows(path):
    rows=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r:int(r.get("episode",0)))
    # dedupe episode keep last
    dd={int(r.get("episode",0)):r for r in rows}
    return [dd[e] for e in sorted(dd)]

def rew_of(r):
    for k in ("episode_reward","actual_episode_reward","reward"):
        v=r.get(k)
        if isinstance(v,(int,float)) and math.isfinite(float(v)): return float(v)
    return None
def lat_of(r):
    if not r.get("success"): return None
    for k in ("success_single_step_latency_ms","avg_single_step_latency_ms"):
        v=r.get(k)
        if isinstance(v,(int,float)) and math.isfinite(float(v)): return float(v)
    D=r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms",r.get("D_i_ms"))); T=r.get("valid_mec_service_count",r.get("completed_inference_count",r.get("T_i")))
    if D is not None and T and int(T)>0: return float(D)/int(T)
    return None

def rolling(rows,W):
    n=len(rows); out={"reward":[None]*n,"sr":[None]*n,"lat":[None]*n}
    rew=np.array([np.nan if rew_of(r) is None else rew_of(r) for r in rows],float)
    suc=np.array([1.0 if r.get("success") else 0.0 for r in rows],float)
    lat=np.array([np.nan if lat_of(r) is None else lat_of(r) for r in rows],float)
    for i in range(n):
        if i+1<W: continue
        sl=slice(i+1-W,i+1)
        rw=rew[sl]; rw=rw[np.isfinite(rw)]; out["reward"][i]=float(np.mean(rw)) if len(rw) else None
        out["sr"][i]=float(np.mean(suc[sl]))
        la=lat[sl]; la=la[np.isfinite(la)]; out["lat"][i]=float(np.mean(la)) if len(la) else None
    return out

def training_data():
    hist_paths={"ppo":"/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/history.jsonl",
                "ddpg":"/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl",
                "td3":"/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/history.jsonl",
                "sac_hybrid":str(Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"history.jsonl"),
                "sac_original":SAC_ORIG_HIST}
    out={}
    for a,p in hist_paths.items():
        rows=load_rows(p); out[a]={"rows":rows,"hist_path":p,"n":len(rows),"max_ep":int(rows[-1]["episode"]) if rows else 0,
            "roll":{W:rolling(rows,W) for W in (100,150,200)}}
    return out

def plot_train_panel(ax,td,algos,W,metric,title,ylab,ylim=None,mark4000=False):
    for a in algos:
        rows=td[a]["rows"]; r=td[a]["roll"][W]; vals=r[metric]
        xs=[int(rows[i]["episode"]) for i,v in enumerate(vals) if v is not None]
        ys=[v for v in vals if v is not None]
        ax.plot(xs,ys,color=COL[a],linewidth=2.0,linestyle="-",label=LAB[a])
    if mark4000:
        ax.axvline(4000,color="#888888",linewidth=1.2,linestyle="-",alpha=0.8)
        ax.text(4030,0.98,"Ep4000 续训分界",transform=ax.get_xaxis_transform(),fontsize=8,color="#555555",va="top")
    style(ax,title,"Episode","%s"%ylab)
    ax.set_xlim(0,6000)
    if ylim: ax.set_ylim(*ylim)
    ax.legend(frameon=False,loc="best")
    return ax

def fig1(td):
    rows_csv=[]
    for a in ("sac_original","sac_hybrid"):
        for W in (100,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),
                  "reward":rr["reward"][i],"sr_pct":(rr["sr"][i]*100 if rr["sr"][i] is not None else None),"latency_ms":rr["lat"][i]})
    csvp=wcsv("fig1_sac_original_vs_hybrid_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(19,10.5))
    for ri,W in enumerate((100,200)):
        for ci,(met,cn,ylab) in enumerate([("reward","平均奖励","Reward"),("sr","成功率","SR (%)"),("lat","成功任务平均单步时延","Latency (ms)")]):
            ax=axes[ri,ci]
            # plot sac_original first then sac_hybrid
            for a in ("sac_original","sac_hybrid"):
                rows=td[a]["rows"]; vals=td[a]["roll"][W][met]
                xs=[int(rows[i]["episode"]) for i,v in enumerate(vals) if v is not None]
                ys=[(v*100.0 if met=="sr" else v) for v in vals if v is not None]
                ax.plot(xs,ys,color=COL[a],linewidth=2.0,linestyle="-",label=LAB[a])
            ax.axvline(4000,color="#888888",linewidth=1.2,linestyle="-",alpha=0.8,label="Ep4000 续训分界")
            style(ax,f"M{W} {cn}",f"Episode","SR (%)" if met=="sr" else ("Reward" if met=="reward" else "Latency (ms)"))
            ax.set_xlim(0,6000)
            if met=="reward": ax.set_ylim(0.5,0.9)
            if met=="sr": ax.set_ylim(0,100)
            ax.legend(frameon=False,fontsize=7.5,loc="best")
    fig.suptitle("Figure 1. SAC-Original（仅实际4000轮）与 SAC-Hybrid（完整6000轮）续训效果对比（M100 / M200）")
    fig.tight_layout(rect=[0,0,1,0.96])
    save_fig(fig,"Figure 1","fig1_sac_original_vs_hybrid_m100_m200",[csvp])

def fig2(td):
    rows_csv=[]
    for a in ALGOS4:
        for W in (100,150,200):
            r=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward_m":r["reward"][i]})
    csvp=wcsv("fig2_four_algo_reward_m100_m150_m200_source.csv",rows_csv)
    allvals=[x["reward_m"] for x in rows_csv if x["reward_m"] is not None]
    zmin=float(np.floor((min(allvals)-0.005)*100)/100); zmax=float(np.ceil((max(allvals)+0.005)*100)/100)
    def build(zoom=False):
        fig,axes=plt.subplots(1,3,figsize=(19,5.8))
        for ci,W in enumerate((100,150,200)):
            ax=axes[ci]
            for a in ALGOS4:
                rows=td[a]["rows"]; vals=td[a]["roll"][W]["reward"]
                xs=[int(rows[i]["episode"]) for i,v in enumerate(vals) if v is not None]
                ys=[v for v in vals if v is not None]
                ax.plot(xs,ys,color=COL[a],linewidth=2.0,linestyle="-",label=LAB[a])
            style(ax,f"({chr(97+ci)}) Reward M{W}","Episode","Reward")
            ax.set_xlim(0,6000)
            if zoom: ax.set_ylim(zmin,zmax)
            else: ax.set_ylim(0.5,0.9)
            ax.legend(frameon=False,loc="best")
        fig.suptitle("Figure 2. 四算法奖励收敛对比（M100 / M150 / M200%s）"%("，纵坐标按真实数据放大" if zoom else "，统一0.5–0.9"))
        fig.tight_layout(rect=[0,0,1,0.93])
        return fig
    save_fig(build(False),"Figure 2","fig2_four_algo_reward_m100_m150_m200",[csvp])
    save_fig(build(True),"Figure 2 zoom","fig2_four_algo_reward_zoom",[csvp])

def fig3(td):
    rows_csv=[]
    for a in ALGOS4:
        for W in (100,200):
            r=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),
                  "reward":r["reward"][i],"sr_pct":(r["sr"][i]*100 if r["sr"][i] is not None else None),"latency_ms":r["lat"][i]})
    csvp=wcsv("fig3_four_algo_m100_m200_reward_sr_latency_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(19,10.5))
    specs=[("reward","平均奖励","Reward",(0.5,0.9)),("sr","成功率","SR (%)",(0,100)),("lat","成功任务平均单步时延","Latency (ms)",None)]
    for ri,W in enumerate((100,200)):
        for ci,(met,cn,ylab,ylim) in enumerate(specs):
            ax=axes[ri,ci]
            for a in ALGOS4:
                rows=td[a]["rows"]; vals=td[a]["roll"][W][met]
                xs=[int(rows[i]["episode"]) for i,v in enumerate(vals) if v is not None]
                ys=[(v*100.0 if met=="sr" else v) for v in vals if v is not None]
                ax.plot(xs,ys,color=COL[a],linewidth=2.0,linestyle="-",label=LAB[a])
            style(ax,f"M{W} {cn}","Episode",ylab)
            ax.set_xlim(0,6000)
            if ylim: ax.set_ylim(*ylim)
            ax.legend(frameon=False,fontsize=7.5,loc="best")
    fig.suptitle("Figure 3. 四算法三指标训练对比（第一行M100，第二行M200；统一6000 Episode）")
    fig.tight_layout(rect=[0,0,1,0.96])
    save_fig(fig,"Figure 3","fig3_four_algo_m100_m200_three_metrics",[csvp])

def load_dev_metrics():
    eps=[3500,4000,4500,5000,5500,6000]; out=[]
    for ep in eps:
        jp=dc.DEV/f"ep{ep}"/"journal.jsonl"
        if not jp.exists(): raise RuntimeError(f"missing dev journal {jp}")
        rows=dc.read_journal(jp); m=dc.compute_metrics(rows)
        out.append({"episode":ep,"reward":m["avg_reward"],"sr_pct":m["sr_pct"],"latency_ms":m["success_avg_single_step_latency_ms"],
                    "cumulative_ms":m["success_avg_cumulative_latency_ms"],"sle":m["sle"],"n":m["n"]})
    return out

def fig4():
    dev=load_dev_metrics(); sel=dc.read_json(dc.DEV/"c1_selected_checkpoint.json",{}) or {}
    selected_ep=int(sel["selected_episode"])
    csvp=wcsv("fig4_sac_hybrid_dev300_c1_source.csv",dev)
    fig,axes=plt.subplots(2,2,figsize=(12.5,9.5))
    specs=[("reward","(a) Dev-300 Average Reward","Average Reward",4),("sr_pct","(b) Dev-300 SR","SR (%)",2),
           ("latency_ms","(c) Dev-300 Success Single-step Latency","Latency (ms)",2),("sle","(d) Dev-300 SLE","SLE",4)]
    xs=[d["episode"] for d in dev]
    for ax,(k,title,ylab,nd) in zip(axes.flat,specs):
        ys=[d[k] for d in dev]
        ax.plot(xs,ys,color=COL["sac_hybrid"],linewidth=2.0,linestyle="-",marker="o",markersize=7,label="SAC-Hybrid Dev-300")
        # mark selected
        sd=next(d for d in dev if d["episode"]==selected_ep)
        ax.scatter([selected_ep],[sd[k]],s=140,marker="*",color="#C62828",zorder=6,label=f"C1入选 Ep{selected_ep}")
        # annotate all values lightly? mark selected value + others optional
        for d in dev:
            off=8 if k!="latency_ms" else 8
            ax.annotate(f"{d[k]:.{nd}f}",(d["episode"],d[k]),textcoords="offset points",xytext=(0,off),ha="center",fontsize=7.5,color="#333333")
        style(ax,title,"Checkpoint Episode",ylab)
        ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
        ax.legend(frameon=False,loc="best")
    fig.suptitle(f"Figure 4. SAC-Hybrid 6个候选checkpoint Dev-300 C1筛选结果（★ C1最终入选 Ep{selected_ep}）")
    fig.tight_layout(rect=[0,0,1,0.95])
    save_fig(fig,"Figure 4","fig4_sac_hybrid_dev300_c1",[csvp])

def load_compare():
    p=dc.DATA/"four_algo_comparison.json"
    if not p.exists(): raise RuntimeError("missing data/four_algo_comparison.json; run s_compare.py first")
    d=dc.read_json(p,{}) or {}
    return {x["algorithm"]:x for x in d["val_seen_metrics"]},d

def bar_annot(ax,vals,xs,color_map,algo_keys,nd=4,pct=False):
    for i,(a,v) in enumerate(zip(algo_keys,vals)):
        ax.bar(i,float(v),color=color_map[a],width=0.62)
        txt=(f"{float(v)*100:.2f}%" if pct else f"{float(v):.{nd}f}")
        ax.text(i,float(v),txt,ha="center",va="bottom",fontsize=8.5)
    ax.set_xticks(range(len(algo_keys))); ax.set_xticklabels([LAB[a] for a in algo_keys]); ax.set_ylim(bottom=0)

def fig5(vm):
    keys=ALGOS4
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"avg_reward":vm[a]["avg_reward"],"sr_pct":vm[a]["sr_pct"],
               "single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"],"sle":vm[a]["sle"]} for a in keys]
    csvp=wcsv("fig5_four_algo_val_seen_bars_source.csv",rows_csv)
    fig,axes=plt.subplots(2,2,figsize=(13,9.5))
    specs=[("avg_reward","(a) Average Reward","Average Reward",4,False),("sr_pct","(b) SR (%)","SR (%)",2,True),
           ("success_avg_single_step_latency_ms","(c) Success Single-step Latency","Latency (ms)",2,False),("sle","(d) SLE","SLE",4,False)]
    for ax,(k,title,ylab,nd,pct) in zip(axes.flat,specs):
        vals=[vm[a][k] for a in keys]
        bar_annot(ax,vals,range(len(keys)),COL,keys,nd=nd,pct=pct)
        style(ax,title,"","%s"%ylab)
        ax.set_ylim(bottom=0)
        ax.grid(True,axis="y",color="#dddddd",linewidth=0.7)
    fig.suptitle("Figure 5. 四算法 Val-Seen 核心指标对比（柱形由0开始，数值真实标注）")
    fig.tight_layout(rect=[0,0,1,0.95])
    save_fig(fig,"Figure 5","fig5_four_algo_val_seen_bars",[csvp])

def fig6(vm):
    keys=ALGOS4
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"avg_reward":vm[a]["avg_reward"],"sr":vm[a]["sr"],"sle":vm[a]["sle"],
               "single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"]} for a in keys]
    csvp=wcsv("fig6_four_algo_joint_eval_source.csv",rows_csv)
    fig,axes=plt.subplots(1,2,figsize=(18,7.2))
    ax=axes[0]
    xs=np.arange(len(keys))
    sles=[vm[a]["sle"] for a in keys]; rews=[vm[a]["avg_reward"] for a in keys]; srs=[vm[a]["sr"] for a in keys]
    bars=ax.bar(xs,sles,width=0.55,color=[COL[a] for a in keys],label="SLE (柱形)")
    for i,(a,v) in enumerate(zip(keys,sles)): ax.text(i,v,f"{v:.4f}",ha="center",va="bottom",fontsize=8.5)
    ax.plot(xs,rews,color="#222222",marker="o",linewidth=2.0,linestyle="-",label="Average Reward (折线)")
    ax.plot(xs,srs,color="#8E44AD",marker="s",linewidth=2.0,linestyle="-",label="SR (折线)")
    for i,a in enumerate(keys):
        ax.annotate(f"{rews[i]:.4f}",(i,rews[i]),textcoords="offset points",xytext=(0,8),ha="center",fontsize=8.5,color="#222222")
        ax.annotate(f"{srs[i]:.2%}",(i,srs[i]),textcoords="offset points",xytext=(0,-14),ha="center",fontsize=8.5,color="#8E44AD")
    style(ax,"联合评价：SLE（柱）、Average Reward 与 SR（折线），统一纵坐标0–1","","Score (0–1)")
    ax.set_xticks(xs); ax.set_xticklabels([LAB[a] for a in keys]); ax.set_ylim(0,1.0); ax.legend(frameon=False,loc="upper right")
    ax2=axes[1]
    lats=[vm[a]["success_avg_single_step_latency_ms"] for a in keys]
    ax2.plot(xs,lats,color="#1F4E79",marker="o",linewidth=2.0,linestyle="-")
    for i,a in enumerate(keys): ax2.annotate(f"{lats[i]:.2f} ms",(i,lats[i]),textcoords="offset points",xytext=(0,9),ha="center",fontsize=9)
    style(ax2,"成功任务平均单步时延","","Latency (ms)")
    ax2.set_xticks(xs); ax2.set_xticklabels([LAB[a] for a in keys]); ax2.set_ylim(0,max(lats)*1.18)
    fig.suptitle("Figure 6. 四算法联合评价图（左：SLE/Reward/SR统一0–1；右：成功单步时延）")
    fig.tight_layout(rect=[0,0,1,0.94])
    save_fig(fig,"Figure 6","fig6_four_algo_joint_eval",[csvp])

def fig7(vm):
    keys=ALGOS4
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"mean_power_w":vm[a]["mean_power_w"],"mean_bandwidth_mhz":vm[a]["mean_bandwidth_mhz"],
               "joint_sat95":vm[a]["joint_sat95"],"mean_uplink_latency_ms":vm[a]["mean_uplink_latency_ms"]} for a in keys]
    csvp=wcsv("fig7_four_algo_resource_source.csv",rows_csv)
    fig,axes=plt.subplots(2,2,figsize=(13,9.5))
    specs=[("mean_power_w","(a) 平均发射功率","Mean Power (W)",4,False),("mean_bandwidth_mhz","(b) 平均分配带宽","Mean Bandwidth (MHz)",4,False),
           ("joint_sat95","(c) JointSat95","JointSat95",4,True),("mean_uplink_latency_ms","(d) 平均上行通信时延","Mean Uplink Latency (ms)",4,False)]
    for ax,(k,title,ylab,nd,pct) in zip(axes.flat,specs):
        vals=[vm[a][k] for a in keys]
        bar_annot(ax,vals,range(len(keys)),COL,keys,nd=nd,pct=pct)
        style(ax,title,"","%s"%ylab); ax.set_ylim(bottom=0); ax.grid(True,axis="y",color="#dddddd",linewidth=0.7)
    fig.suptitle("Figure 7. 四算法通信资源分配对比（任务等权）")
    fig.tight_layout(rect=[0,0,1,0.95])
    save_fig(fig,"Figure 7","fig7_four_algo_resource",[csvp])

def fig8(vm):
    keys=ALGOS4
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"mean_task_total_energy_j":vm[a]["mean_task_total_energy_j"],
               "mean_success_task_energy_j":vm[a]["mean_success_task_energy_j"],"mean_transmission_energy_j":vm[a]["mean_transmission_energy_j"],
               "transmission_energy_share":vm[a]["transmission_energy_share"],"max_battery_usage_ratio":vm[a]["max_battery_usage_ratio"],
               "min_remaining_energy_j":vm[a]["min_remaining_energy_j"]} for a in keys]
    csvp=wcsv("fig8_four_algo_energy_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(19,10))
    specs=[("mean_task_total_energy_j","(a) 平均任务总能耗","Mean Total Energy (J)",2,False),
           ("mean_success_task_energy_j","(b) 平均成功任务能耗","Mean Success Energy (J)",2,False),
           ("mean_transmission_energy_j","(c) 平均通信发射能耗","Mean TX Energy (J)",4,False),
           ("transmission_energy_share","(d) 通信能耗占比","TX Energy Share",4,True),
           ("max_battery_usage_ratio","(e) 最大电池使用比例","Max Battery Usage Ratio",4,True),
           ("min_remaining_energy_j","(f) 最低剩余能量","Min Remaining Energy (J)",2,False)]
    for ax,(k,title,ylab,nd,pct) in zip(axes.flat,specs):
        vals=[vm[a][k] for a in keys]
        bar_annot(ax,vals,range(len(keys)),COL,keys,nd=nd,pct=pct)
        style(ax,title,"","%s"%ylab); ax.set_ylim(bottom=0); ax.grid(True,axis="y",color="#dddddd",linewidth=0.7)
    fig.suptitle("Figure 8. 四算法 UAV 能耗对比（任务等权）")
    fig.tight_layout(rect=[0,0,1,0.95])
    save_fig(fig,"Figure 8","fig8_four_algo_energy",[csvp])

def fig9(vm):
    keys=ALGOS4
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"],
               "sr_pct":vm[a]["sr_pct"],"sle":vm[a]["sle"],"avg_reward":vm[a]["avg_reward"]} for a in keys]
    csvp=wcsv("fig9_four_algo_double_objective_scatter_source.csv",rows_csv)
    fig,ax=plt.subplots(figsize=(11.5,8.2))
    xs=[vm[a]["success_avg_single_step_latency_ms"] for a in keys]; ys=[vm[a]["sr_pct"] for a in keys]
    xmin,xmax=min(xs),max(xs); ymin,ymax=min(ys),max(ys)
    xpad=max((xmax-xmin)*0.25,3.0); ypad=max((ymax-ymin)*0.25,1.5)
    xl, xr = xmin-xpad, xmax+xpad; yl, yr = max(0,ymin-ypad), min(100,ymax+ypad)
    # shade top-left better region (lower latency, higher SR)
    ax.add_patch(Rectangle((xl, (yl+yr)/2), (xl+xr)/2-xl, yr-(yl+yr)/2, facecolor="#E8F5E9",alpha=0.55,edgecolor="none",zorder=0))
    ax.text(xl+(xr-xl)*0.02,yr-(yr-yl)*0.04,"左上角更优区域\n（更低单步时延 × 更高SR）",fontsize=10,color="#2E7D32",va="top")
    for i,a in enumerate(keys):
        ax.scatter(xs[i],ys[i],s=150,color=COL[a],zorder=5,edgecolor="white",linewidth=1.2)
        ax.annotate(f"{LAB[a]}\nSR={ys[i]:.2f}%  时延={xs[i]:.2f} ms\nSLE={vm[a]['sle']:.4f}",
                    (xs[i],ys[i]),textcoords="offset points",xytext=(12,10 if i%2==0 else -38),fontsize=9,color="#222222",
                    bbox=dict(boxstyle="round,pad=0.25",fc="white",ec=COL[a],alpha=0.85,lw=1.0))
    style(ax,"Figure 9. 双目标权衡散点图（成功单步时延 ms × SR %；标注SLE）","成功任务平均单步时延 (ms)","SR (%)")
    ax.set_xlim(xl,xr); ax.set_ylim(yl,yr)
    fig.tight_layout()
    save_fig(fig,"Figure 9","fig9_four_algo_double_objective_scatter",[csvp])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage1-only",action="store_true"); args=ap.parse_args()
    setup(); td=training_data()
    fig1(td); fig2(td); fig3(td)
    if not args.stage1_only:
        fig4(); vm,cmp=load_compare(); fig5(vm); fig6(vm); fig7(vm); fig8(vm); fig9(vm)
        dc.write_json_atomic(ROOT/"plots"/"figures_manifest.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":MAN,"dpi":300,
          "colors":COL,"note":"No smoothing/fitting/interpolation; M100/M150/M200 complete backward windows start at 100/150/200; training x 0-6000; SR 0-100%; latency ms; main reward y 0.5-0.9 plus zoom."})
    else:
        dc.write_json_atomic(ROOT/"plots"/"figures_manifest_stage1.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":MAN})
    print(json.dumps({"ok":True,"figures":[m["figure"] for m in MAN],"dir":str(FIG_DIR)},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
