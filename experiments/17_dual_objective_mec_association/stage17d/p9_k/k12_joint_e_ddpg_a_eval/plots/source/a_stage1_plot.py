#!/usr/bin/env python3
"""Stage1 C1 comparison export/Figure 4 (DDPG vs DDPG-A six Dev-300 checkpoints), available immediately after C1 selection."""
from __future__ import annotations
import csv, json, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import a_common as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL={"ddpg":"#C62828","ddpg_a":"#00A6D6"}; LAB={"ddpg":"DDPG-2×256","ddpg_a":"DDPG-A"}
def main():
    dc.ensure_dirs()
    rows=[]
    orig=dc.P9K/"k12_joint_d/dev300/all_18_checkpoint_metrics.csv"
    if not orig.exists(): raise SystemExit(f"missing original DDPG dev300 table {orig}")
    with open(orig,newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("algorithm")!="ddpg": continue
            rows.append({"algorithm":"ddpg","Algorithm":LAB["ddpg"],"episode":int(float(r["episode"])),"checkpoint_sha256":r.get("checkpoint_sha256"),
                "avg_reward":float(r["avg_reward"]),"sr_pct":float(r["sr_pct"]),"success_avg_single_step_latency_ms":float(r["success_avg_single_step_latency_ms"]),
                "success_avg_cumulative_latency_ms":float(r["success_avg_cumulative_latency_ms"]),"sle":float(r["sle"]),
                "mean_power_w":float(r["mean_power_w"]),"mean_bandwidth_mhz":float(r["mean_bandwidth_mhz"]),"joint_sat95":float(r["joint_sat95"]),
                "mean_task_total_energy_j":float(r["mean_task_total_energy_j"]),"selected":str(r.get("selected","")).lower()=="true"})
    ours=dc.DEV/"all_6_checkpoint_metrics.csv"
    if not ours.exists(): raise SystemExit(f"missing DDPG-A dev300 table {ours}")
    with open(ours,newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"algorithm":"ddpg_a","Algorithm":LAB["ddpg_a"],"episode":int(float(r["episode"])),"checkpoint_sha256":r.get("checkpoint_sha256"),
                "avg_reward":float(r["avg_reward"]),"sr_pct":float(r["sr_pct"]),"success_avg_single_step_latency_ms":float(r["success_avg_single_step_latency_ms"]),
                "success_avg_cumulative_latency_ms":float(r["success_avg_cumulative_latency_ms"]),"sle":float(r["sle"]),
                "mean_power_w":float(r["mean_power_w"]),"mean_bandwidth_mhz":float(r["mean_bandwidth_mhz"]),"joint_sat95":float(r["joint_sat95"]),
                "mean_task_total_energy_j":float(r["mean_task_total_energy_j"]),"selected":str(r.get("selected","")).lower()=="true"})
    dc.write_csv(dc.DATA/"ddpg_vs_ddpg_a_dev300_six_checkpoints.csv",rows)
    dc.SRC.mkdir(parents=True,exist_ok=True); dc.PLOTS.mkdir(parents=True,exist_ok=True)
    csvp=dc.SRC/"fig4_ddpg_vs_ddpg_a_c1_screening_source.csv"
    with open(csvp,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)
    plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei","DejaVu Sans"],"font.family":"sans-serif",
        "axes.unicode_minus":False,"axes.grid":True,"grid.color":"#dddddd","grid.linewidth":0.7,"font.size":10,"axes.titlesize":11.5,
        "axes.labelsize":10.5,"legend.fontsize":8.3,"figure.titlesize":14,"savefig.bbox":"tight"})
    def style(ax,title,ylab):
        ax.set_facecolor("white"); ax.grid(True,color="#dddddd",linewidth=0.7)
        for sp in ("top","right"): ax.spines[sp].set_visible(False)
        ax.set_title(title,fontsize=11.5); ax.set_xlabel("Checkpoint Episode",fontsize=10.5); ax.set_ylabel(ylab,fontsize=10.5); ax.tick_params(labelsize=9)
    fig,axes=plt.subplots(2,2,figsize=(15,10.5))
    specs=[("avg_reward","(a) Average Reward","Average Reward",6),("sr_pct","(b) SR (%)","SR (%)",2),
           ("success_avg_single_step_latency_ms","(c) Success Single-step Latency","Latency (ms)",2),("sle","(d) SLE","SLE",4)]
    for ax,(k,title,ylab,nd) in zip(axes.flat,specs):
        for a in ("ddpg","ddpg_a"):
            rr=sorted([r for r in rows if r["algorithm"]==a],key=lambda x:x["episode"])
            xs=[r["episode"] for r in rr]; ys=[r[k] for r in rr]
            ax.plot(xs,ys,color=COL[a],linewidth=2.2,linestyle="-",marker="o",markersize=6,label=LAB[a])
            sel=next((r for r in rr if r["selected"]),None)
            if sel:
                ep=sel["episode"]; val=sel[k]
                ax.scatter([ep],[val],marker="*",s=230,color=COL[a],edgecolor="black",linewidth=0.8,zorder=6,label=f"{LAB[a]} C1入选 Ep{ep}")
                ax.annotate(f"Ep{ep}: {val:.{nd}f}",(ep,val),textcoords="offset points",xytext=(0,12),ha="center",fontsize=8.5,color=COL[a])
        style(ax,title,ylab); ax.set_xticks([3500,4000,4500,5000,5500,6000]); ax.legend(frameon=False,fontsize=8,loc="best")
    fig.suptitle("Figure 4. DDPG 与 DDPG-A 的 Dev-300 C1 六候选 checkpoint 筛选对比")
    fig.tight_layout(rect=[0,0,1,0.95])
    png=dc.PLOTS/"fig4_ddpg_vs_ddpg_a_c1_screening.png"; pdf=dc.PLOTS/"fig4_ddpg_vs_ddpg_a_c1_screening.pdf"
    fig.savefig(png,dpi=300,facecolor="white"); fig.savefig(pdf,facecolor="white"); plt.close(fig)
    srcpy=dc.SRC/"fig4_ddpg_vs_ddpg_a_c1_screening_source.py"; shutil.copyfile(__file__,srcpy); shutil.copyfile(__file__,dc.SRC/"a_stage1_plot.py")
    dc.write_json_atomic(dc.PLOTS/"figures_manifest_stage1.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":[{"figure":"Figure 4","stem":"fig4_ddpg_vs_ddpg_a_c1_screening","png":str(png),"pdf":str(pdf),"source_csv":[str(csvp)],"source_script":str(srcpy),"dpi":300,"time":dc.now_bjt()}]})
    print(json.dumps({"ok":True,"rows":len(rows),"png":str(png),"source_csv":str(csvp)},ensure_ascii=False))
    return 0
if __name__=="__main__": sys.exit(main())
