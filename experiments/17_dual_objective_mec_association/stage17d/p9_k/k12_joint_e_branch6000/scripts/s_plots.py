#!/usr/bin/env python3
"""Stage7: 11 figures for K12-Joint-E-Branch-6000 (PNG>=300dpi + PDF + source CSV + plot script).
No smoothing/fitting/interpolation; M100/M150/M200 complete backward windows start at 100/150/200;
colors: PPO deep blue, DDPG red, TD3 orange, SAC-Hybrid green, DDQN-Branch purple, DQN-Branch gold."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
FIG_DIR=ROOT/"plots"/"figures"; SRC_DIR=ROOT/"plots"/"source"; FIG_DIR.mkdir(parents=True,exist_ok=True); SRC_DIR.mkdir(parents=True,exist_ok=True)
COL={"ppo":"#1F4E79","ddpg":"#C62828","td3":"#E67E22","sac_hybrid":"#2E7D32","ddqn_branch":"#6A3D9A","dqn_branch":"#D4A017","ddqn_original":"#9E9E9E","dqn_original":"#BDBDBD"}
LAB={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid","ddqn_branch":"DDQN-Branch","dqn_branch":"DQN-Branch","ddqn_original":"DDQN-Original","dqn_original":"DQN-Original"}
ALGOS6=["ppo","ddpg","td3","sac_hybrid","ddqn_branch","dqn_branch"]
BR=["ddqn_branch","dqn_branch"]
HIST={"ppo":"/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/history.jsonl",
      "ddpg":"/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl",
      "td3":"/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-TD3-2x256/history.jsonl",
      "sac_hybrid":"/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/runs/K12-Joint-E-SAC-Hybrid-6000/history.jsonl",
      "ddqn_branch":"/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/history.jsonl",
      "dqn_branch":"/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/history.jsonl",
      "ddqn_original":dc.CONFIG["reference_results"]["K12-Joint-B-DDQN-Original"]["path"],
      "dqn_original":dc.CONFIG["reference_results"]["K12-Joint-B-DQN-Original"]["path"]}
MAN=[]
def setup():
    plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei","DejaVu Sans"],"font.family":"sans-serif",
      "axes.unicode_minus":False,"axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.7,"font.size":10,"axes.titlesize":11.5,
      "axes.labelsize":10.5,"legend.fontsize":8.5,"figure.titlesize":14,"savefig.bbox":"tight","figure.facecolor":"white","axes.facecolor":"white","lines.solid_capstyle":"round"})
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
def load_td():
    td={}
    for a,p in HIST.items():
        if not Path(p).exists(): td[a]={"rows":[],"roll":{100:rolling([],100),150:rolling([],150),200:rolling([],200)}}; continue
        rows=load_rows(p); td[a]={"rows":rows,"roll":{W:rolling(rows,W) for W in (100,150,200)}}
    return td
def draw_train(ax,a,td,W,metric,lab_override=None):
    rows=td[a]["rows"]; vals=td[a]["roll"][W][metric]
    xs=[int(rows[i]["episode"]) for i,v in enumerate(vals) if v is not None]
    ys=[(v*100.0 if metric=="sr" else v) for v in vals if v is not None]
    if not xs: return
    ax.plot(xs,ys,color=COL[a],linewidth=2.2,linestyle="-",label=lab_override or LAB[a])

def fig1(td):
    rows_csv=[]
    for a in ("ddqn_original","ddqn_branch"):
        for W in (100,150,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward_m":rr["reward"][i]})
    csvp=wcsv("fig1_ddqn_branch_continuation_source.csv",rows_csv)
    fig,axes=plt.subplots(1,3,figsize=(19,5.8))
    for ci,W in enumerate((100,150,200)):
        ax=axes[ci]
        for a in ("ddqn_original","ddqn_branch"): draw_train(ax,a,td,W,"reward")
        ax.axvline(4000,color="#888888",linewidth=1.2,linestyle="-",alpha=0.8)
        ax.text(4020,0.98,"Ep4000 续训分界",transform=ax.get_xaxis_transform(),fontsize=8,color="#555555",va="top")
        style(ax,f"({chr(97+ci)}) Reward M{W}","Episode","Reward"); ax.set_xlim(0,6000); ax.set_ylim(0.5,0.9); ax.legend(frameon=False,loc="best")
    fig.suptitle("Figure 1. DDQN-Branch 续训效果 vs DDQN-Original（M100/M150/M200；原始DDQN仅绘制实际已有轮数）")
    fig.tight_layout(rect=[0,0,1,0.93]); save_fig(fig,"Figure 1","fig1_ddqn_branch_continuation",[csvp])

def fig2(td):
    rows_csv=[]
    for a in ("dqn_original","dqn_branch"):
        for W in (100,150,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward_m":rr["reward"][i]})
    csvp=wcsv("fig2_dqn_branch_improvement_source.csv",rows_csv)
    fig,axes=plt.subplots(1,3,figsize=(19,5.8))
    for ci,W in enumerate((100,150,200)):
        ax=axes[ci]
        for a in ("dqn_original","dqn_branch"): draw_train(ax,a,td,W,"reward")
        style(ax,f"({chr(97+ci)}) Reward M{W}","Episode","Reward"); ax.set_xlim(0,6000); ax.set_ylim(0.5,0.9); ax.legend(frameon=False,loc="best")
    fig.suptitle("Figure 2. DQN-Branch（Action Branching fresh）vs DQN-Original（M100/M150/M200）")
    fig.tight_layout(rect=[0,0,1,0.93]); save_fig(fig,"Figure 2","fig2_dqn_branch_improvement",[csvp])

def fig3(td):
    rows_csv=[]
    for a in BR:
        for W in (100,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward":rr["reward"][i],
                  "sr_pct":(rr["sr"][i]*100 if rr["sr"][i] is not None else None),"latency_ms":rr["lat"][i]})
    csvp=wcsv("fig3_ddqn_vs_dqn_three_metrics_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(19,10.5))
    specs=[("reward","平均奖励","Reward",(0.5,0.9)),("sr","成功率","SR (%)",(0,100)),("lat","成功任务平均单步时延","Latency (ms)",None)]
    for ri,W in enumerate((100,200)):
        for ci,(met,cn,ylab,ylim) in enumerate(specs):
            ax=axes[ri,ci]
            for a in BR: draw_train(ax,a,td,W,met)
            style(ax,f"M{W} {cn}","Episode",ylab); ax.set_xlim(0,6000)
            if ylim: ax.set_ylim(*ylim)
            ax.legend(frameon=False,loc="best")
    fig.suptitle("Figure 3. DDQN-Branch 与 DQN-Branch 分支网络训练对比（第一行M100，第二行M200）")
    fig.tight_layout(rect=[0,0,1,0.96]); save_fig(fig,"Figure 3","fig3_ddqn_vs_dqn_three_metrics",[csvp])

def fig4(td):
    rows_csv=[]
    for a in ALGOS6:
        for W in (100,150,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward_m":rr["reward"][i]})
    csvp=wcsv("fig4_six_algo_reward_source.csv",rows_csv)
    vals=[r["reward_m"] for r in rows_csv if r["reward_m"] is not None]
    zmin=float(np.floor((min(vals)-0.005)*100)/100); zmax=float(np.ceil((max(vals)+0.005)*100)/100)
    def build(zoom=False):
        fig,axes=plt.subplots(1,3,figsize=(20,6.2))
        for ci,W in enumerate((100,150,200)):
            ax=axes[ci]
            for a in ALGOS6: draw_train(ax,a,td,W,"reward")
            style(ax,f"({chr(97+ci)}) Reward M{W}","Episode","Reward"); ax.set_xlim(0,6000)
            if zoom: ax.set_ylim(zmin,zmax)
            else: ax.set_ylim(0.5,0.9)
            ax.legend(frameon=False,loc="best",ncol=2,fontsize=8)
        fig.suptitle("Figure 4. 六算法训练奖励对比（M100/M150/M200%s）"%("，统一放大纵坐标（真实数据完整范围，不裁剪）" if zoom else "，主图纵坐标0.5–0.9"))
        fig.tight_layout(rect=[0,0,1,0.93]); return fig
    save_fig(build(False),"Figure 4","fig4_six_algo_reward",[csvp])
    save_fig(build(True),"Figure 4 zoom","fig4_six_algo_reward_zoom",[csvp])

def fig5(td):
    rows_csv=[]
    for a in ALGOS6:
        for W in (100,200):
            rr=td[a]["roll"][W]; rows=td[a]["rows"]
            for i,row in enumerate(rows):
                rows_csv.append({"algorithm":a,"Algorithm":LAB[a],"window":f"M{W}","episode":int(row["episode"]),"reward":rr["reward"][i],
                  "sr_pct":(rr["sr"][i]*100 if rr["sr"][i] is not None else None),"latency_ms":rr["lat"][i]})
    csvp=wcsv("fig5_six_algo_m100_m200_three_metrics_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(20,10.5))
    specs=[("reward","平均奖励","Reward",(0.5,0.9)),("sr","成功率","SR (%)",(0,100)),("lat","成功任务平均单步时延","Latency (ms)",None)]
    for ri,W in enumerate((100,200)):
        for ci,(met,cn,ylab,ylim) in enumerate(specs):
            ax=axes[ri,ci]
            for a in ALGOS6: draw_train(ax,a,td,W,met)
            style(ax,f"M{W} {cn}","Episode",ylab); ax.set_xlim(0,6000)
            if ylim: ax.set_ylim(*ylim)
            ax.legend(frameon=False,loc="best",ncol=2,fontsize=7.5)
    fig.suptitle("Figure 5. 六算法训练收敛效果（第一行M100，第二行M200；统一6000 Episode）")
    fig.tight_layout(rect=[0,0,1,0.96]); save_fig(fig,"Figure 5","fig5_six_algo_m100_m200_three_metrics",[csvp])

def m200_series(rows,key):
    vals=[]
    for r in rows:
        v=r.get(key)
        if v is None and key=="joint_action_coverage_episode" and isinstance(r.get("joint_action_count_episode"),(int,float)):
            v=float(r["joint_action_count_episode"])/240.0
        vals.append(v)
    out=[None]*len(rows); buf=[]
    for i,v in enumerate(vals):
        x=float(v) if isinstance(v,(int,float)) and math.isfinite(float(v)) else None
        buf.append(x)
        if len(buf)>200: buf.pop(0)
        if len(buf)<200: continue
        vv=[z for z in buf if z is not None]; out[i]=float(np.mean(vv)) if vv else None
    return out

def fig6(td):
    rows_csv=[]
    panels=[("q_mean","Q mean (M200)","Q mean"),("td_error","TD error abs mean (M200)","TD error"),("loss_q","Q loss (M200)","Loss Q"),("epsilon","Epsilon (M200)","Epsilon"),
            ("joint_action_coverage_episode","Joint action coverage (M200)","Coverage"),("max_node_share","MEC max node share (M200)","Max node share")]
    series={}
    for a in BR:
        rows=td[a]["rows"]
        for key,title,ylab in panels:
            ys=m200_series(rows,key); series[(a,key)]=ys
            for i,row in enumerate(rows):
                rows_csv.append({"panel":key,"algorithm":a,"Algorithm":LAB[a],"episode":int(row["episode"]),"window":"M200","value":ys[i]})
    # last500 slot distributions
    p_rows=[]; b_rows=[]
    p_slots=[0.05,0.10,0.15,0.20]; b_slots=[2,4,5,6,8,10]
    for a in BR:
        rows=td[a]["rows"][-500:]
        pc=np.zeros(4); bc=np.zeros(6)
        for r in rows:
            d=r.get("power_selection_counts")
            if isinstance(d,dict):
                for k,v in d.items():
                    try: pc[[str(x) for x in p_slots].index(str(float(k)))]+=float(v)
                    except Exception: pass
            d=r.get("bandwidth_selection_counts")
            if isinstance(d,dict):
                for k,v in d.items():
                    try: bc[[str(x) for x in b_slots].index(str(int(float(k))))]+=float(v)
                    except Exception: pass
        pt=pc.sum(); bt=bc.sum()
        for i,s in enumerate(p_slots):
            val=float(pc[i]/pt) if pt>0 else None; p_rows.append({"algorithm":a,"Algorithm":LAB[a],"power_slot_w":s,"share":val}); rows_csv.append({"panel":"power_slot_distribution","algorithm":a,"Algorithm":LAB[a],"episode":f"last500_slot_{s}","window":"last500","value":val})
        for i,s in enumerate(b_slots):
            val=float(bc[i]/bt) if bt>0 else None; b_rows.append({"algorithm":a,"Algorithm":LAB[a],"bandwidth_slot_mhz":s,"share":val}); rows_csv.append({"panel":"bandwidth_slot_distribution","algorithm":a,"Algorithm":LAB[a],"episode":f"last500_slot_{s}","window":"last500","value":val})
    csvp=wcsv("fig6_dqn_series_diagnostics_source.csv",rows_csv)
    fig,axes=plt.subplots(2,4,figsize=(22,10))
    for ax,(key,title,ylab) in zip(axes.flatten()[:6],panels):
        for a in BR:
            rows=td[a]["rows"]; ys=series[(a,key)]
            xs=[int(rows[i]["episode"]) for i,v in enumerate(ys) if v is not None]; yy=[v for v in ys if v is not None]
            if xs: ax.plot(xs,yy,color=COL[a],linewidth=2.0,linestyle="-",label=LAB[a])
        style(ax,title,"Episode",ylab); ax.set_xlim(0,6000); ax.legend(frameon=False,loc="best")
    ax=axes.flatten()[6]
    x=np.arange(4); w=0.38
    for k,a in enumerate(BR):
        vals=[next((r["share"] for r in p_rows if r["algorithm"]==a and r["power_slot_w"]==s),0.0) for s in p_slots]
        ax.bar(x+(k-0.5)*w,[v or 0 for v in vals],width=w,color=COL[a],label=LAB[a])
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in p_slots]); style(ax,"(g) Power选择分布 (last500)","Power slot (W)","Share"); ax.legend(frameon=False,fontsize=8)
    ax=axes.flatten()[7]
    x=np.arange(6)
    for k,a in enumerate(BR):
        vals=[next((r["share"] for r in b_rows if r["algorithm"]==a and r["bandwidth_slot_mhz"]==s),0.0) for s in b_slots]
        ax.bar(x+(k-0.5)*w,[v or 0 for v in vals],width=w,color=COL[a],label=LAB[a])
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in b_slots]); style(ax,"(h) Bandwidth选择分布 (last500)","Bandwidth slot (MHz)","Share"); ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Figure 6. DQN系列专项诊断：DDQN-Branch vs DQN-Branch（Q值、TD误差、Q loss、Epsilon、联合动作覆盖率、MEC集中度、功率/带宽分布）")
    fig.tight_layout(rect=[0,0,1,0.95]); save_fig(fig,"Figure 6","fig6_dqn_series_diagnostics",[csvp])

def fig7():
    rows_csv=[]; metrics={}
    for a in BR:
        sel=dc.read_json(dc.DEV/f"c1_selected_{a}.json",{}) or {}; sel_ep=int(sel.get("selected_episode",0) or 0)
        for ep in dc.EPS:
            jp=dc.DEV/a/f"ep{ep}"/"journal.jsonl"
            if not jp.exists(): raise RuntimeError(f"missing dev journal {jp}")
            m=dc.compute_metrics(dc.read_journal(jp))
            r={"algorithm":a,"Algorithm":LAB[a],"episode":ep,"selected":bool(ep==sel_ep),"reward":m["avg_reward"],"sr_pct":m["sr_pct"],
               "latency_ms":m["success_avg_single_step_latency_ms"],"cumulative_ms":m["success_avg_cumulative_latency_ms"],"sle":m["sle"],"n":m["n"]}
            rows_csv.append(r); metrics[(a,ep)]=r
    csvp=wcsv("fig7_c1_checkpoint_screening_source.csv",rows_csv)
    fig,axes=plt.subplots(2,4,figsize=(20,9.5))
    specs=[("reward","(a) Dev-300 Average Reward","Average Reward",4),("sr_pct","(b) Dev-300 SR (%)","SR (%)",2),
           ("latency_ms","(c) Dev-300 Success Single-step Latency","Latency (ms)",2),("sle","(d) Dev-300 SLE","SLE",4)]
    for ri,a in enumerate(BR):
        sel=dc.read_json(dc.DEV/f"c1_selected_{a}.json",{}) or {}; sel_ep=int(sel.get("selected_episode",0) or 0)
        for ci,(k,title,ylab,nd) in enumerate(specs):
            ax=axes[ri,ci]; xs=dc.EPS; ys=[metrics[(a,ep)][k] for ep in xs]
            ax.plot(xs,ys,color=COL[a],linewidth=2.2,linestyle="-",marker="o",markersize=7,label=LAB[a])
            sd=metrics[(a,sel_ep)]
            ax.scatter([sel_ep],[sd[k]],s=160,marker="*",color="#C62828",zorder=6,label=f"C1入选 Ep{sel_ep}")
            for ep in xs:
                d=metrics[(a,ep)]
                ax.annotate(f"{d[k]:.{nd}f}",(ep,d[k]),textcoords="offset points",xytext=(0,9),ha="center",fontsize=7.5,color="#333333")
            style(ax,title if ri==0 else f"{title} — {LAB[a]}","Checkpoint Episode",ylab)
            ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.legend(frameon=False,fontsize=7.5,loc="best")
    fig.suptitle("Figure 7. C1 Checkpoint筛选对比（第一行DDQN-Branch，第二行DQN-Branch；★为最终C1入选checkpoint）")
    fig.tight_layout(rect=[0,0,1,0.95]); save_fig(fig,"Figure 7","fig7_c1_checkpoint_screening",[csvp])

def load_cmp():
    comp=dc.read_json(dc.DATA/"six_algo_comparison.json",{}) or {}
    vm={x["algorithm"]:x for x in comp.get("val_seen_metrics",[]) if x.get("data_available")}
    return vm,comp

def fig8_9_10_11():
    vm,comp=load_cmp()
    if not vm: raise RuntimeError("no available Val-Seen metrics")
    keys=[a for a in ALGOS6 if a in vm]
    # Fig8 bars 2x2
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"avg_reward":vm[a]["avg_reward"],"sr_pct":vm[a]["sr_pct"],
               "success_avg_single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"],"sle":vm[a]["sle"]} for a in keys]
    csvp=wcsv("fig8_six_algo_val_seen_bars_source.csv",rows_csv)
    fig,axes=plt.subplots(2,2,figsize=(14,9.5))
    specs=[("avg_reward","(a) Average Reward","Average Reward",4,False),("sr_pct","(b) SR (%)","SR (%)",2,True),
           ("success_avg_single_step_latency_ms","(c) Success Single-step Latency","Latency (ms)",2,False),("sle","(d) SLE","SLE",4,False)]
    for ax,(k,title,ylab,nd,pctf) in zip(axes.flat,specs):
        vals=[float(vm[a][k]) for a in keys]
        for i,(a,v) in enumerate(zip(keys,vals)):
            ax.bar(i,v,color=COL[a],width=0.62)
            ax.text(i,v,(f"{v*100:.2f}%" if pctf else f"{v:.{nd}f}"),ha="center",va="bottom",fontsize=8.5)
        style(ax,title,"","%s"%ylab); ax.set_xticks(range(len(keys))); ax.set_xticklabels([LAB[a] for a in keys],rotation=20,ha="right"); ax.set_ylim(bottom=0)
    fig.suptitle("Figure 8. 六算法 Val-Seen 闭环结果（柱形由0开始，数值标注）"); fig.tight_layout(rect=[0,0,1,0.95]); save_fig(fig,"Figure 8","fig8_six_algo_val_seen_bars",[csvp])
    # Fig9 joint eval 1x2
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"avg_reward":vm[a]["avg_reward"],"sr":vm[a]["sr"],"sle":vm[a]["sle"],"single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"]} for a in keys]
    csvp=wcsv("fig9_six_algo_joint_eval_source.csv",rows_csv)
    fig,axes=plt.subplots(1,2,figsize=(20,7.8)); ax=axes[0]; xs=np.arange(len(keys))
    sles=[vm[a]["sle"] for a in keys]; rews=[vm[a]["avg_reward"] for a in keys]; srs=[vm[a]["sr"] for a in keys]
    ax.bar(xs,sles,width=0.55,color=[COL[a] for a in keys],label="SLE (bar)")
    for i,v in enumerate(sles): ax.text(i,v,f"{v:.4f}",ha="center",va="bottom",fontsize=8)
    ax.plot(xs,rews,color="#222222",marker="o",linewidth=2.0,linestyle="-",label="Average Reward (line)")
    ax.plot(xs,srs,color="#8E44AD",marker="s",linewidth=2.0,linestyle="-",label="SR (line)")
    for i in range(len(keys)):
        ax.annotate(f"{rews[i]:.4f}",(i,rews[i]),textcoords="offset points",xytext=(0,8),ha="center",fontsize=8,color="#222222")
        ax.annotate(f"{srs[i]:.2%}",(i,srs[i]),textcoords="offset points",xytext=(0,-14),ha="center",fontsize=8,color="#8E44AD")
    style(ax,"联合评价：SLE（柱）| Average Reward（折线）| SR（折线），纵坐标0–1","","Score (0–1)"); ax.set_xticks(xs); ax.set_xticklabels([LAB[a] for a in keys],rotation=20,ha="right"); ax.set_ylim(0,1.0); ax.legend(frameon=False,loc="upper right")
    ax2=axes[1]; lats=[vm[a]["success_avg_single_step_latency_ms"] for a in keys]
    ax2.plot(xs,lats,color="#1F4E79",marker="o",linewidth=2.0,linestyle="-")
    for i,v in enumerate(lats): ax2.annotate(f"{v:.2f} ms",(i,v),textcoords="offset points",xytext=(0,9),ha="center",fontsize=8.5)
    style(ax2,"成功任务平均单步时延","","Latency (ms)"); ax2.set_xticks(xs); ax2.set_xticklabels([LAB[a] for a in keys],rotation=20,ha="right"); ax2.set_ylim(0,max(lats)*1.18)
    fig.suptitle("Figure 9. 六算法综合评价图（左：SLE/Reward/SR统一0–1；右：成功单步时延）"); fig.tight_layout(rect=[0,0,1,0.94]); save_fig(fig,"Figure 9","fig9_six_algo_joint_eval",[csvp])
    # Fig10 resource/energy 2x3
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"mean_power_w":vm[a]["mean_power_w"],"mean_bandwidth_mhz":vm[a]["mean_bandwidth_mhz"],
               "joint_sat95":vm[a]["joint_sat95"],"mean_task_total_energy_j":vm[a]["mean_task_total_energy_j"],
               "mean_transmission_energy_j":vm[a]["mean_transmission_energy_j"],"max_battery_usage_ratio":vm[a]["max_battery_usage_ratio"]} for a in keys]
    csvp=wcsv("fig10_six_algo_resource_energy_source.csv",rows_csv)
    fig,axes=plt.subplots(2,3,figsize=(20,10))
    specs=[("mean_power_w","(a) 平均功率","Mean Power (W)",4,False),("mean_bandwidth_mhz","(b) 平均带宽","Mean Bandwidth (MHz)",4,False),
           ("joint_sat95","(c) JointSat95","JointSat95",4,True),("mean_task_total_energy_j","(d) 平均任务总能耗","Mean Total Energy (J)",2,False),
           ("mean_transmission_energy_j","(e) 通信发射能耗","Mean TX Energy (J)",5,False),("max_battery_usage_ratio","(f) 最大电池使用比例","Max Battery Usage Ratio",4,True)]
    for ax,(k,title,ylab,nd,pctf) in zip(axes.flat,specs):
        vals=[float(vm[a][k]) for a in keys]
        for i,(a,v) in enumerate(zip(keys,vals)):
            ax.bar(i,v,color=COL[a],width=0.62)
            ax.text(i,v,(f"{v*100:.2f}%" if pctf else f"{v:.{nd}f}"),ha="center",va="bottom",fontsize=7.8)
        style(ax,title,"","%s"%ylab); ax.set_xticks(range(len(keys))); ax.set_xticklabels([LAB[a] for a in keys],rotation=20,ha="right"); ax.set_ylim(bottom=0)
    fig.suptitle("Figure 10. 六算法通信资源及UAV能耗对比（任务等权）"); fig.tight_layout(rect=[0,0,1,0.95]); save_fig(fig,"Figure 10","fig10_six_algo_resource_energy",[csvp])
    # Fig11 scatter
    rows_csv=[{"algorithm":a,"Algorithm":LAB[a],"single_step_latency_ms":vm[a]["success_avg_single_step_latency_ms"],"sr_pct":vm[a]["sr_pct"],"sle":vm[a]["sle"],"avg_reward":vm[a]["avg_reward"]} for a in keys]
    csvp=wcsv("fig11_six_algo_double_objective_scatter_source.csv",rows_csv)
    fig,ax=plt.subplots(figsize=(12.5,8.8))
    xs=[vm[a]["success_avg_single_step_latency_ms"] for a in keys]; ys=[vm[a]["sr_pct"] for a in keys]
    xmin,xmax=min(xs),max(xs); ymin,ymax=min(ys),max(ys); xpad=max((xmax-xmin)*0.30,4.0); ypad=max((ymax-ymin)*0.30,2.0)
    xl,xr=xmin-xpad,xmax+xpad; yl,yr=max(0,ymin-ypad),min(100,ymax+ypad)
    ax.add_patch(Rectangle((xl,(yl+yr)/2),(xl+xr)/2-xl,yr-(yl+yr)/2,facecolor="#E8F5E9",alpha=0.55,edgecolor="none",zorder=0))
    ax.text(xl+(xr-xl)*0.02,yr-(yr-yl)*0.04,"左上角更优区域\n（更低成功单步时延 × 更高SR）",fontsize=10,color="#2E7D32",va="top")
    offs={"ppo":(12,10),"ddpg":(12,-42),"td3":(12,10),"sac_hybrid":(12,-42),"ddqn_branch":(-255,-55),"dqn_branch":(12,-42)}
    for i,a in enumerate(keys):
        ax.scatter(xs[i],ys[i],s=170,color=COL[a],zorder=5,edgecolor="white",linewidth=1.2)
        ax.annotate(f"{LAB[a]}\nSR={ys[i]:.2f}%  时延={xs[i]:.2f} ms\nSLE={vm[a]['sle']:.4f}",
                    (xs[i],ys[i]),textcoords="offset points",xytext=offs.get(a,(12,10)),fontsize=8.5,color="#222222",
                    bbox=dict(boxstyle="round,pad=0.25",fc="white",ec=COL[a],alpha=0.88,lw=1.0))
    style(ax,"Figure 11. 六算法 SR–时延双目标权衡散点图（标注SLE）","成功任务平均单步时延 (ms)","SR (%)"); ax.set_xlim(xl,xr); ax.set_ylim(yl,yr)
    fig.tight_layout(); save_fig(fig,"Figure 11","fig11_six_algo_double_objective_scatter",[csvp])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage1-only",action="store_true"); args=ap.parse_args()
    setup(); td=load_td(); fig1(td); fig2(td); fig3(td)
    if args.stage1_only:
        dc.write_json_atomic(ROOT/"plots"/"figures_manifest_stage1.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":MAN}); print(json.dumps({"ok":True,"figures":[m["figure"] for m in MAN]})); return 0
    fig4(td); fig5(td); fig6(td); fig7(); fig8_9_10_11()
    dc.write_json_atomic(ROOT/"plots"/"figures_manifest.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":MAN,"dpi":300,"colors":COL,
      "note":"No smoothing/fitting/interpolation; complete backward M100/M150/M200 start 100/150/200; x0-6000; SR0-100%; latency ms; reward main y0.5-0.9 plus zoom/full-range based actual data."})
    print(json.dumps({"ok":True,"figures":[m["figure"] for m in MAN],"dir":str(FIG_DIR)},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
