#!/usr/bin/env python3
"""Final Figures 1-7 for K11-A-TD3-SAC-Hyperparam.

All curves are solid lines with distinct colours; strict complete rolling
windows are used (M100 from episode 100, M150 from 150, M200 from 200), no
secondary smoothing and no extrapolation of historical curves past their true
history endpoint. Every figure is written as 300 dpi PNG + PDF + source CSV,
with its generating script copied under plots/source/.
"""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
import hp_export as hx

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DPI=300
plt.rcParams.update({"axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.6,"font.size":9,
                     "axes.titlesize":10,"axes.labelsize":9,"legend.fontsize":7,
                     "figure.titlesize":12,"savefig.bbox":"tight","lines.linewidth":2.0,
                     "lines.solid_capstyle":"round"})

TASKS=hc.TASK_BY_ID; REFS=hc.CONFIG["references"]
FIG_MANIFEST=[]
BASE_SCRIPT=Path(__file__).resolve()

# Color-blind-friendly categorical subset (Okabe-Ito-like), plus black/purple
# only in the two 7-series historical panels where 7 series are required.
COL_TASKS={"T0":"#0072B2","T1":"#009E73","T2":"#D55E00"}
COL_TASKS_TD3={"T0":"#0072B2","T1":"#D55E00","T2":"#009E73"}
COL_SAC={"S1":"#0072B2","S3":"#009E73","S4":"#D55E00"}

SERIES={
 "T0":{"id":"T0","name":"T0 TD3 3x256 fixed1e-4 B128 (Ep1-5000)","short":"T0: 3x256, LR 1e-4, B128","path":REFS["T0"]["history"],"limit":5000,"color":COL_TASKS_TD3["T0"],"algo":"td3"},
 "T1":{"id":"T1","name":TASKS["T1"]["task_name"],"short":"T1: 3x256, LR 5e-5, B128","path":str(Path(TASKS["T1"]["run_dir"])/"history.jsonl"),"limit":5000,"color":COL_TASKS_TD3["T1"],"algo":"td3"},
 "T2":{"id":"T2","name":TASKS["T2"]["task_name"],"short":"T2: 3x256, LR 1e-4, B64","path":str(Path(TASKS["T2"]["run_dir"])/"history.jsonl"),"limit":5000,"color":COL_TASKS_TD3["T2"],"algo":"td3"},
 "S1":{"id":"S1","name":"S1 SAC eta=0.3 alpha in [1e-5,1e-3] (Ep1-4000)","short":"S1: eta=0.3, alpha_max=0.001","path":REFS["S1"]["history"],"limit":4000,"color":COL_SAC["S1"],"algo":"sac"},
 "S3":{"id":"S3","name":TASKS["S3"]["task_name"],"short":"S3: eta=0.3, alpha_max=0.003","path":str(Path(TASKS["S3"]["run_dir"])/"history.jsonl"),"limit":4000,"color":COL_SAC["S3"],"algo":"sac"},
 "S4":{"id":"S4","name":TASKS["S4"]["task_name"],"short":"S4: eta=0.3, alpha_max=0.010","path":str(Path(TASKS["S4"]["run_dir"])/"history.jsonl"),"limit":4000,"color":COL_SAC["S4"],"algo":"sac"},
}

_CACHE={}

def load_series(sid):
    if sid in _CACHE: return _CACHE[sid]
    m=SERIES[sid]
    rows=hx.load_jsonl_prefix(m["path"], max_ep=m["limit"])
    # If the history contains extra episodes beyond the intended evaluation prefix, slice it.
    rows=[r for r in rows if int(r.get("episode",0))<=int(m["limit"])]
    # Unique episodes (preserve first occurrence; histories are append-only)
    seen=set(); uniq=[]
    for r in rows:
        ep=int(r.get("episode",0))
        if ep in seen: continue
        seen.add(ep); uniq.append(r)
    rows=uniq
    curves=hx.rolling_curves(rows)
    out={"meta":m,"rows":rows,"curves":curves,"n":len(rows)}
    _CACHE[sid]=out
    return out

def require_complete(sid, expected):
    d=load_series(sid)
    if d["n"]<expected:
        raise RuntimeError(f"{sid} history incomplete: {d['n']}/{expected} rows at {SERIES[sid]['path']}")
    return d

def _record_and_save(fig,fig_id,stem,csv_paths,notes=""):
    png=hc.SRC.parent/f"{stem}.png"; pdf=hc.SRC.parent/f"{stem}.pdf"
    fig.savefig(png,dpi=DPI); fig.savefig(pdf); plt.close(fig)
    src=hc.SRC/f"{stem}_source.py"
    shutil.copyfile(BASE_SCRIPT,src)
    rec={"figure":fig_id,"stem":stem,"png":str(png),"pdf":str(pdf),"source_csv":[str(p) for p in csv_paths],
         "source_script":str(src),"dpi":DPI,"time":hc.now_bjt(),"notes":notes}
    FIG_MANIFEST.append(rec)
    return rec

def apply_axes_style(ax,title=None,xlabel=None,ylabel=None):
    if title: ax.set_title(title)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.tick_params(labelsize=8)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)

def reward_ylim(series_ids, windows=(100,150,200), prefer=(0.48,0.75)):
    vals=[]
    for sid in series_ids:
        d=load_series(sid)
        for W in windows:
            vals += [v for v in d["curves"][W]["reward"] if v is not None]
    if not vals: return prefer
    lo=min(vals); hi=max(vals)
    if lo>=prefer[0] and hi<=prefer[1]: return prefer
    if prefer[0]<=hi and prefer[1]>=lo and (lo<prefer[0] or hi>prefer[1]):
        return (min(prefer[0],lo-0.01*max(1e-9,hi-lo)), max(prefer[1],hi+0.01*max(1e-9,hi-lo)))
    pad=0.12*(hi-lo if hi>lo else 0.05)
    return (lo-pad,hi+pad)

def lat_ylim(series_ids, windows=(100,200)):
    vals=[]
    for sid in series_ids:
        d=load_series(sid)
        for W in windows:
            vals += [v for v in d["curves"][W]["lat"] if v is not None]
    if not vals: return (0,200)
    hi=max(vals); return (0,math.ceil(hi/25.0)*25.0)

def export_source_csv(path, fieldnames, rows):
    rows=list(rows)
    if not rows:
        hc.write_csv(path,[{k:"" for k in fieldnames}],fieldnames=fieldnames); return path
    hc.write_csv(path,rows,fieldnames=fieldnames)
    return path

def source_rows_common(sid, windows=(100,150,200)):
    d=load_series(sid); rows=d["rows"]; c=d["curves"]; out=[]
    for i,r in enumerate(rows):
        rec={"task_id":sid,"task_name":SERIES[sid]["name"],"algorithm":SERIES[sid]["algo"],
             "episode":int(r["episode"]),
             "reward_raw":hx.fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))),
             "success":int(bool(r.get("success")))}
        for W in windows:
            rec[f"reward_m{W}"]=c[W]["reward"][i]
            rec[f"sr_m{W}"]=c[W]["sr"][i]
            rec[f"latency_m{W}"]=c[W]["lat"][i]
            rec[f"sle_train_m{W}"]=c[W]["sle"][i]
        out.append(rec)
    return out

def make_training_figure(fig_id,stem,series_ids,title,prefer_ylim,reward_windows=(100,200)):
    # Figure 1 (2x3): rows M100/M200, cols reward/SR/latency
    # Figure 4 (2x3): same layout for SAC
    do_require=[(sid, SERIES[sid]["limit"]) for sid in series_ids]
    for sid,exp in do_require: require_complete(sid,exp)
    fig,axes=plt.subplots(2,3,figsize=(17,8.2),sharex=True)
    rylim=reward_ylim(series_ids,windows=reward_windows,prefer=prefer_ylim)
    lylim=lat_ylim(series_ids,windows=reward_windows)
    xmax=max(SERIES[s]["limit"] for s in series_ids)
    csv_rows=[]
    for j,sid in enumerate(series_ids):
        d=load_series(sid); rows=d["rows"]; c=d["curves"]; col=SERIES[sid]["color"]; lab=SERIES[sid]["short"]
        ep=[int(r["episode"]) for r in rows]
        csv_rows += source_rows_common(sid,windows=tuple(reward_windows))
        for ri,W in enumerate(reward_windows):
            # reward
            xs=[ep[i] for i,v in enumerate(c[W]["reward"]) if v is not None]
            ys=[v for v in c[W]["reward"] if v is not None]
            axes[ri,0].plot(xs,ys,color=col,linestyle="-",label=lab)
            # SR %
            xs=[ep[i] for i,v in enumerate(c[W]["sr"]) if v is not None]
            ys=[v*100.0 for v in c[W]["sr"] if v is not None]
            axes[ri,1].plot(xs,ys,color=col,linestyle="-",label=lab)
            # latency
            xs=[ep[i] for i,v in enumerate(c[W]["lat"]) if v is not None]
            ys=[v for v in c[W]["lat"] if v is not None]
            axes[ri,2].plot(xs,ys,color=col,linestyle="-",label=lab)
    for ri,W in enumerate(reward_windows):
        apply_axes_style(axes[ri,0],f"Reward M{W} (raw episode reward mean, strict complete window)",None,"Reward (M%d)"%W)
        axes[ri,0].set_ylim(*rylim); axes[ri,0].grid(True,alpha=0.25)
        apply_axes_style(axes[ri,1],f"Success rate M{W} (%)",None,"Success rate (%)")
        axes[ri,1].set_ylim(0,100)
        apply_axes_style(axes[ri,2],f"Success single-step latency M{W} (ms)",None,"Latency (ms)")
        axes[ri,2].set_ylim(*lylim)
        for j in range(3):
            axes[ri,j].set_xlim(0,xmax); axes[ri,j].set_xticks(list(range(0,xmax+1,1000)))
            axes[ri,j].legend(loc="best",frameon=False)
    for j in range(3): axes[1,j].set_xlabel("Episode")
    fig.suptitle(title,fontsize=12,y=1.01)
    fig.tight_layout()
    csv_name=f"{stem}_source.csv"
    csv_path=export_source_csv(hc.SRC/csv_name,
        ["task_id","task_name","algorithm","episode","reward_raw","success"]+sum([[f"reward_m{W}",f"sr_m{W}",f"latency_m{W}",f"sle_train_m{W}"] for W in reward_windows],[]),csv_rows)
    return _record_and_save(fig,fig_id,stem,[csv_path],
        notes=f"Solid lines; colours {[(s,SERIES[s]['color']) for s in series_ids]}; strict complete rolling windows {reward_windows}; reward ylim={rylim}; x=0..{xmax}; NO smoothing/extrapolation.")

def make_fig2():
    series_ids=["T0","T1","T2"]
    for sid in series_ids: require_complete(sid,5000)
    fig,axes=plt.subplots(1,3,figsize=(17,4.6),sharex=True)
    rylim=reward_ylim(series_ids,windows=(100,150,200),prefer=(0.48,0.75))
    csv_rows=[]
    for sid in series_ids:
        d=load_series(sid); ep=[int(r["episode"]) for r in d["rows"]]; col=SERIES[sid]["color"]; lab=SERIES[sid]["short"]
        csv_rows+=source_rows_common(sid,windows=(100,150,200))
        for ax,W in zip(axes,(100,150,200)):
            xs=[ep[i] for i,v in enumerate(d["curves"][W]["reward"]) if v is not None]
            ys=[v for v in d["curves"][W]["reward"] if v is not None]
            ax.plot(xs,ys,color=col,linestyle="-",label=lab)
            ax.set_title(f"Reward M{W} (strict complete window)")
            ax.set_xlim(0,5000); ax.set_xticks([0,1000,2000,3000,4000,5000]); ax.set_ylim(*rylim)
            ax.legend(loc="best",frameon=False)
    for ax in axes: ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
    fig.suptitle("TD3 training reward comparison: T0 vs T1 (LR 5e-5) vs T2 (Batch 64) — M100/M150/M200 (x 0-5000, y zoom)",y=1.02)
    fig.tight_layout()
    csv_path=export_source_csv(hc.SRC/"fig2_td3_reward_m100_m150_m200_source.csv",
        ["task_id","task_name","algorithm","episode","reward_raw","success"]+sum([[f"reward_m{W}",f"sr_m{W}",f"latency_m{W}",f"sle_train_m{W}"] for W in (100,150,200)],[]),csv_rows)
    return _record_and_save(fig,"Figure2","fig2_td3_reward_m100_m150_m200",[csv_path],
        notes=f"1x3 reward M100/M150/M200, solid lines, x=0..5000, ylim={rylim}; strict complete windows.")

def make_fig1():
    return make_training_figure("Figure1","fig1_td3_training_comparison",["T0","T1","T2"],
        "TD3 training curves: T0 (3x256 fixed1e-4 B128) vs T1 (LR 5e-5) vs T2 (Batch 64) — 2x3 M100/M200 x Reward/SR/Latency (x 0-5000)",
        prefer_ylim=(0.48,0.75),reward_windows=(100,200))

def make_fig4():
    return make_training_figure("Figure4","fig4_sac_training_comparison",["S1","S3","S4"],
        "SAC training curves: S1 (alpha_max=0.001) vs S3 (0.003) vs S4 (0.010) — 2x3 M100/M200 x Reward/SR/Latency (x 0-4000)",
        prefer_ylim=(0.48,0.75),reward_windows=(100,200))

def make_fig5():
    series_ids=["S1","S3","S4"]
    for sid in series_ids: require_complete(sid,4000)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharex=True)
    rylim=reward_ylim(series_ids,windows=(100,200),prefer=(0.48,0.75))
    csv_rows=[]
    for sid in series_ids:
        d=load_series(sid); ep=[int(r["episode"]) for r in d["rows"]]; col=SERIES[sid]["color"]; lab=SERIES[sid]["short"]
        csv_rows+=source_rows_common(sid,windows=(100,200))
        for ax,W in zip(axes,(100,200)):
            xs=[ep[i] for i,v in enumerate(d["curves"][W]["reward"]) if v is not None]
            ys=[v for v in d["curves"][W]["reward"] if v is not None]
            ax.plot(xs,ys,color=col,linestyle="-",label=lab)
            ax.set_title(f"Reward M{W} (strict complete window)")
            ax.set_xlim(0,4000); ax.set_xticks([0,1000,2000,3000,4000]); ax.set_ylim(*rylim)
            ax.legend(loc="best",frameon=False)
    for ax in axes: ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
    fig.suptitle("SAC reward comparison: S1 vs S3 vs S4 — M100/M200 (x 0-4000, y zoom)",y=1.02)
    fig.tight_layout()
    csv_path=export_source_csv(hc.SRC/"fig5_sac_reward_m100_m200_source.csv",
        ["task_id","task_name","algorithm","episode","reward_raw","success"]+sum([[f"reward_m{W}",f"sr_m{W}",f"latency_m{W}",f"sle_train_m{W}"] for W in (100,200)],[]),csv_rows)
    return _record_and_save(fig,"Figure5","fig5_sac_reward_m100_m200",[csv_path],
        notes=f"1x2 reward M100/M200, x=0..4000, ylim={rylim}; solid lines; strict complete windows.")

def _action_share_vec(r):
    d=r.get("action_distribution")
    if isinstance(d,list) and len(d)==10:
        try:
            p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); s=p.sum()
            return p/s if s>0 else p
        except Exception: pass
    # fallback using action_distribution_entropy/max_node_share unavailable per-node; return uniform zeros
    return np.zeros(10,dtype=float)

def _segments(rows, seg_len=500):
    out=[]
    n=len(rows)
    for s in range(0,n,seg_len):
        sub=rows[s:s+seg_len]
        if not sub: continue
        msh=[hx.row_max_share(r) for r in sub]; msh=[x for x in msh if x is not None]
        ent=[hx.row_action_entropy(r) for r in sub]; ent=[x for x in ent if x is not None]
        shares=np.mean([_action_share_vec(r) for r in sub],axis=0) if sub else np.zeros(10)
        # actually mean of episode share vectors
        # expert ratios: aggregate expert_selection_counts
        ex={e:0.0 for e in ("small","medium","ts","tm","large")}
        for r in sub:
            ec=r.get("expert_selection_counts") or r.get("selected_expert_counts")
            if isinstance(ec,dict):
                for k in ex:
                    try: ex[k]+=float(ec.get(k,0))
                    except Exception: pass
        tot=sum(ex.values())
        ex_ratio={k:(v/tot if tot>0 else None) for k,v in ex.items()}
        out.append({"seg_start":int(sub[0]["episode"]),"seg_end":int(sub[-1]["episode"]),"n":len(sub),
                    "max_node_share_mean":float(np.mean(msh)) if msh else None,
                    "max_node_share_min":float(np.min(msh)) if msh else None,
                    "max_node_share_max":float(np.max(msh)) if msh else None,
                    "action_entropy_mean":float(np.mean(ent)) if ent else None,
                    "action_entropy_min":float(np.min(ent)) if ent else None,
                    "action_entropy_max":float(np.max(ent)) if ent else None,
                    "node_shares":shares,"expert_ratios":ex_ratio})
    return out

def make_fig3():
    series_ids=["T0","T1","T2"]
    for sid in series_ids: require_complete(sid,5000)
    probe=hc.read_json(hc.DATA/"td3_offline_probe.json",{}) or {}
    if int(probe.get("available_count",0))<15:
        raise RuntimeError(f"offline TD3 probe incomplete: {probe.get('available_count')}/15; run hp_td3_probe.py after all checkpoints exist")
    segs={sid:_segments(load_series(sid)["rows"],500) for sid in series_ids}
    rolling_rows=[]
    fig,axes=plt.subplots(3,3,figsize=(19,14.5))
    # (a)(b) rolling100 strict complete windows; 500-ep segments marked by light vertical guides (heatmaps/expert stats use 500-ep segments)
    for sid in series_ids:
        d=load_series(sid); rows=d["rows"]; ep=[int(r["episode"]) for r in rows]
        col=COL_TASKS_TD3[sid]; lab=SERIES[sid]["short"]
        msh=[hx.row_max_share(r) for r in rows]; ent=[hx.row_action_entropy(r) for r in rows]
        msh_r=_rolling_mean_strict(msh,100); ent_r=_rolling_mean_strict(ent,100)
        xs=[ep[i] for i,v in enumerate(msh_r) if v is not None]; ys=[v for v in msh_r if v is not None]
        axes[0,0].plot(xs,ys,linestyle="-",color=col,label=lab)
        xs=[ep[i] for i,v in enumerate(ent_r) if v is not None]; ys=[v for v in ent_r if v is not None]
        axes[0,1].plot(xs,ys,linestyle="-",color=col,label=lab)
        for i in range(len(rows)):
            rolling_rows.append({"task_id":sid,"task_name":SERIES[sid]["name"],"episode":ep[i],
                "max_node_share_raw":msh[i],"max_node_share_roll100_strict":msh_r[i],
                "normalized_action_entropy_raw":ent[i],"normalized_action_entropy_roll100_strict":ent_r[i]})
        for vx in range(500,5000,500):
            for ax in (axes[0,0],axes[0,1]): ax.axvline(vx,color="#dddddd",linewidth=0.5,linestyle="-",alpha=0.6)
    axes[0,0].axhline(0.80,color="#666666",linewidth=1.0,linestyle="-",alpha=0.7)
    axes[0,0].set_ylim(0,1); axes[0,0].set_xlim(0,5000)
    apply_axes_style(axes[0,0],"(a) Rolling100 max MEC node share (strict complete 100-ep windows)","Episode","Max node share")
    axes[0,0].legend(loc="best",frameon=False)
    axes[0,1].axhline(0.30,color="#666666",linewidth=1.0,linestyle="-",alpha=0.7)
    axes[0,1].set_ylim(0,1); axes[0,1].set_xlim(0,5000)
    apply_axes_style(axes[0,1],"(b) Rolling100 normalized action entropy (strict complete 100-ep windows)","Episode","Normalized action entropy")
    axes[0,1].legend(loc="best",frameon=False)
    # (c) offline max share vs ep
    for sid in series_ids:
        eps=[]; vals=[]
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get(str(ep))
            if rec and rec.get("available"):
                eps.append(ep); vals.append(rec["max_node_share"])
        axes[0,2].plot(eps,vals,linestyle="-",marker="o",markersize=6,color=COL_TASKS_TD3[sid],label=SERIES[sid]["short"])
    axes[0,2].axhline(0.80,color="#666666",linewidth=1.0,linestyle="-",alpha=0.7)
    axes[0,2].set_ylim(0,1.02); axes[0,2].set_xlim(2900,5100)
    apply_axes_style(axes[0,2],"(c) Offline deterministic max node share (fixed probe 500x159)","Checkpoint episode","Max node share")
    axes[0,2].legend(loc="best",frameon=False)
    # (d-f) heatmaps 10 nodes x 10 segments per task
    seg_labels=[f"{q['seg_start']}-{q['seg_end']}" for q in segs[series_ids[0]]]
    for ax,sid in zip(axes[1,:],series_ids):
        mat=np.array([q["node_shares"] for q in segs[sid]]).T  # 10 x nseg
        im=ax.imshow(mat,aspect="auto",origin="upper",cmap="Blues",vmin=0,vmax=max(0.2,float(mat.max())))
        ax.set_xticks(range(len(seg_labels))); ax.set_xticklabels(seg_labels,rotation=45,ha="right",fontsize=7)
        ax.set_yticks(range(10)); ax.set_yticklabels([f"node{i}" for i in range(10)],fontsize=7)
        ax.set_title(f"({'def'[0] if sid=='T0' else 'e' if sid=='T1' else 'f'}) {sid} MEC node selection share heatmap (500-ep segments)")
        ax.set_xlabel("Episode segment"); ax.set_ylabel("MEC node (action index)")
        for i in range(10):
            for j in range(mat.shape[1]):
                v=mat[i,j]
                if v>=0.08: ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=5,color="white" if v>0.5*mat.max() else "black")
        fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03,label="Mean share")
        ax.grid(False)
    # (g) expert selection proportions in last 500 episodes
    experts=["small","medium","ts","tm","large"]; width=0.25; xs=np.arange(len(experts))
    for k,sid in enumerate(series_ids):
        last=segs[sid][-1]  # 4501-5000
        vals=[(last["expert_ratios"].get(e) or 0.0)*100 for e in experts]
        axes[2,0].bar(xs+(k-1)*width,vals,width=width-0.02,color=COL_TASKS_TD3[sid],label=SERIES[sid]["short"])
    axes[2,0].set_xticks(xs); axes[2,0].set_xticklabels(experts)
    axes[2,0].set_ylim(0,100); apply_axes_style(axes[2,0],"(g) Expert selection proportions, Ep4501-5000 (%)","Expert type","Share (%)")
    axes[2,0].legend(loc="best",frameon=False)
    # (h) offline deterministic expert proportions at Ep5000
    for k,sid in enumerate(series_ids):
        rec=(probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get("5000") or {}
        es=rec.get("expert_shares",{})
        vals=[(es.get(e) or 0.0)*100 for e in experts]
        axes[2,1].bar(xs+(k-1)*width,vals,width=width-0.02,color=COL_TASKS_TD3[sid],label=SERIES[sid]["short"])
    axes[2,1].set_xticks(xs); axes[2,1].set_xticklabels(experts)
    axes[2,1].set_ylim(0,100); apply_axes_style(axes[2,1],"(h) Offline deterministic expert proportions at Ep5000 (%)","Expert type","Share (%)")
    axes[2,1].legend(loc="best",frameon=False)
    # (i) offline deterministic action distribution heatmap (aggregated ep3000..5000)
    mat=[]; rowlabels=[]
    for sid in series_ids:
        counts=np.zeros(10,dtype=float)
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get(str(ep)) or {}
            if rec.get("available"):
                counts+=np.asarray(rec["action_counts"],dtype=float)
        s=counts.sum(); shares=counts/s if s>0 else counts
        mat.append(shares); rowlabels.append(f"{sid} (Ep3000-5000)")
    mat=np.asarray(mat)
    im=axes[2,2].imshow(mat,aspect="auto",origin="upper",cmap="Blues",vmin=0,vmax=1.0)
    axes[2,2].set_xticks(range(10)); axes[2,2].set_xticklabels([f"n{i}" for i in range(10)],fontsize=7)
    axes[2,2].set_yticks(range(3)); axes[2,2].set_yticklabels(rowlabels,fontsize=8)
    for i in range(3):
        for j in range(10):
            v=mat[i,j]
            if v>=0.005: axes[2,2].text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=6,color="white" if v>0.55 else "black")
    axes[2,2].set_title("(i) Offline deterministic action share (fixed probe, Ep3000-5000)")
    axes[2,2].set_xlabel("MEC node index"); axes[2,2].set_ylabel("Task")
    fig.colorbar(im,ax=axes[2,2],fraction=0.046,pad=0.03,label="Share")
    axes[2,2].grid(False)
    fig.suptitle("TD3 policy-collapse / action-concentration diagnostics (training behavior, 500-episode segments; offline probe is not a closed-loop test)",fontsize=12,y=0.995)
    fig.tight_layout(rect=[0,0,1,0.985])
    # source CSVs
    rows=[]
    for sid in series_ids:
        for q in segs[sid]:
            rec={"task_id":sid,"task_name":SERIES[sid]["name"],"seg_start":q["seg_start"],"seg_end":q["seg_end"],"n_episodes":q["n"],
                 "max_node_share_mean":q["max_node_share_mean"],"max_node_share_min":q["max_node_share_min"],"max_node_share_max":q["max_node_share_max"],
                 "action_entropy_mean":q["action_entropy_mean"],"action_entropy_min":q["action_entropy_min"],"action_entropy_max":q["action_entropy_max"]}
            for i,v in enumerate(q["node_shares"]): rec[f"node{i}_share"]=float(v)
            for e in experts: rec[f"expert_{e}_share"]=q["expert_ratios"].get(e)
            rows.append(rec)
    fields=["task_id","task_name","seg_start","seg_end","n_episodes","max_node_share_mean","max_node_share_min","max_node_share_max",
            "action_entropy_mean","action_entropy_min","action_entropy_max"]+[f"node{i}_share" for i in range(10)]+[f"expert_{e}_share" for e in experts]
    csv1=export_source_csv(hc.SRC/"fig3_td3_segment_stats_source.csv",fields,rows)
    rfields=["task_id","task_name","episode","max_node_share_raw","max_node_share_roll100_strict","normalized_action_entropy_raw","normalized_action_entropy_roll100_strict"]
    csv3=export_source_csv(hc.SRC/"fig3_td3_rolling_source.csv",rfields,rolling_rows)
    # offline source CSV (flatten all checkpoints/actions)
    orows=[]
    for sid in series_ids:
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get(str(ep)) or {}
            if not rec.get("available"): continue
            rr={"task_id":sid,"task_name":SERIES[sid]["name"],"episode":ep,"checkpoint_path":rec["checkpoint"]["path"],"checkpoint_sha256":rec["checkpoint"]["sha256"],
                "probe_seed":probe["probe_set"]["seed"],"probe_n_states":rec["n_states"],
                "max_node_share":rec["max_node_share"],"normalized_action_entropy":rec["normalized_action_entropy"],
                "unique_actions":rec["unique_actions"],"collapse_risk_flag":rec["collapse_risk_flag"]}
            for i,c in enumerate(rec["action_counts"]): rr[f"action_{i}_count"]=c
            for e in experts: rr[f"expert_{e}_share"]=rec["expert_shares"].get(e)
            orows.append(rr)
    ofields=["task_id","task_name","episode","checkpoint_path","checkpoint_sha256","probe_seed","probe_n_states","max_node_share",
             "normalized_action_entropy","unique_actions","collapse_risk_flag"]+[f"action_{i}_count" for i in range(10)]+[f"expert_{e}_share" for e in experts]
    csv2=export_source_csv(hc.SRC/"fig3_td3_offline_probe_source.csv",ofields,orows)
    return _record_and_save(fig,"Figure3","fig3_td3_policy_collapse_diagnostics",[csv1,csv2,csv3],
        notes="3x3 layout: (a)(b) rolling100 strict complete windows max_node_share/entropy with 500-ep guides; (c) offline deterministic probe; (d-f) MEC heatmaps 10 nodes x 10 segments of 500 episodes; (g)(h) expert proportions (last500 training / offline Ep5000); (i) offline deterministic action share heatmap Ep3000-5000; fixed probe seed=20261228 X=randn(500,159); solid lines.")

def _rolling_mean_strict(vals,W=100):
    out=[None]*len(vals); buf=[]
    # strict: last W episodes all finite
    for i,v in enumerate(vals):
        if v is None or (isinstance(v,float) and not math.isfinite(v)):
            # a missing value invalidates any window containing it; keep ring of raw values
            pass
        buf.append(v)
        if len(buf)>W: buf.pop(0)
        if len(buf)==W and all(x is not None and math.isfinite(float(x)) for x in buf):
            out[i]=float(np.mean([float(x) for x in buf]))
    return out

def _rolling_mean_valid_lastW(vals,W=100):
    # rolling mean over finite values within the last W episodes, requires >=1 finite
    out=[None]*len(vals)
    for i in range(len(vals)):
        a=max(0,i-W+1); sub=[x for x in vals[a:i+1] if x is not None and math.isfinite(float(x))]
        if len(sub)>=1: out[i]=float(np.mean([float(x) for x in sub]))
    return out

def make_fig6():
    sids=["S1","S3","S4"]
    for sid in sids: require_complete(sid,4000)
    fig,axes=plt.subplots(2,3,figsize=(18,8.6),sharex=True)
    src_rows=[]; alpha_min_all=[]; alpha_max_all=[]
    for sid in sids:
        d=load_series(sid); rows=d["rows"]; ep=[int(r["episode"]) for r in rows]
        col=COL_SAC[sid]; lab=SERIES[sid]["short"]
        alpha=[hx.fnum(r.get("sac_alpha")) if hx.fnum(r.get("sac_alpha")) is not None else hx.fnum(r.get("actual_alpha")) for r in rows]
        pent=[hx.fnum(r.get("actual_policy_entropy_mean_updates")) for r in rows]
        tent=[hx.fnum(r.get("target_entropy")) if hx.fnum(r.get("target_entropy")) is not None else hx.fnum(r.get("sac_target_entropy")) for r in rows]
        hit=[hx.fnum(r.get("alpha_clamp_high_ratio")) for r in rows]
        hit=[hx.fnum(r.get("alpha_bound_hit_ratio")) if h is None else h for r,h in zip(rows,hit)]
        mshare=[hx.row_max_share(r) for r in rows]
        cent=[hx.row_action_entropy(r) for r in rows]
        sle=d["curves"][200]["sle"]
        # rolling diagnostics
        alpha_fit=[v for v in alpha if v is not None]; alpha_min_all+=alpha_fit; alpha_max_all+=alpha_fit
        pent_r=_rolling_mean_strict(pent,100)
        tent_r=_rolling_mean_strict(tent,100)
        hit_r=_rolling_mean_strict(hit,100)
        mshare_r=_rolling_mean_strict(mshare,100)
        cent_r=_rolling_mean_strict(cent,100)
        # plots
        xs=[ep[i] for i,v in enumerate(alpha) if v is not None]; ys=[v for v in alpha if v is not None]
        axes[0,0].plot(xs,ys,color=col,linestyle="-",label=lab)
        xs=[ep[i] for i,v in enumerate(pent_r) if v is not None]; ys=[v for v in pent_r if v is not None]
        axes[0,1].plot(xs,ys,color=col,linestyle="-",label=f"{sid} policy entropy (roll100)")
        # target entropy line (solid)
        tt=[(ep[i],tent_r[i]) for i in range(len(ep)) if tent_r[i] is not None]
        # target entropy is constant; plot once per config to avoid clutter; same value across configs
        if tt:
            axes[0,1].plot([tt[0][0],tt[-1][0]],[tt[0][1],tt[-1][1]],color=col,linestyle="-",linewidth=1.0,alpha=0.7,label=f"{sid} target entropy")
        xs=[ep[i] for i,v in enumerate(hit_r) if v is not None]; ys=[v for v in hit_r if v is not None]
        if xs:
            axes[0,2].plot(xs,ys,color=col,linestyle="-",label=f"{sid} high-clamp ratio (roll100)")
        else:
            axes[0,2].plot([100,4000],[0,0],color=col,linestyle="-",label=f"{sid} high-clamp ratio (no updates/0)")
        xs=[ep[i] for i,v in enumerate(mshare_r) if v is not None]; ys=[v for v in mshare_r if v is not None]
        axes[1,0].plot(xs,ys,color=col,linestyle="-",label=lab)
        xs=[ep[i] for i,v in enumerate(cent_r) if v is not None]; ys=[v for v in cent_r if v is not None]
        axes[1,1].plot(xs,ys,color=col,linestyle="-",label=lab)
        xs=[ep[i] for i,v in enumerate(sle) if v is not None]; ys=[v for v in sle if v is not None]
        axes[1,2].plot(xs,ys,color=col,linestyle="-",label=lab)
        for i in range(len(rows)):
            src_rows.append({"task_id":sid,"task_name":SERIES[sid]["name"],"episode":ep[i],
                "alpha":alpha[i],"rho_policy_entropy_raw":pent[i],"rho_policy_entropy_roll100":pent_r[i],
                "target_entropy_raw":tent[i],"target_entropy_roll100":tent_r[i],
                "entropy_gap_raw":(pent[i]-tent[i] if (pent[i] is not None and tent[i] is not None) else None),
                "alpha_upper_hit_ratio_raw":hit[i],"alpha_upper_hit_ratio_roll100":hit_r[i],
                "max_node_share_raw":mshare[i],"max_node_share_roll100":mshare_r[i],
                "causal_action_entropy_raw":cent[i],"causal_action_entropy_roll100":cent_r[i],
                "sle_train_m200":sle[i],"alpha_max_config":TASKS[sid].get("sac_alpha_max") if sid in TASKS else 0.001})
    axes[0,0].set_title("(a) Actual alpha trajectory (per-episode history)"); axes[0,0].set_ylabel("Alpha (temperature)")
    axes[0,1].set_title("(b) Actual policy entropy vs target entropy (rolling100)"); axes[0,1].set_ylabel("Entropy")
    axes[0,2].set_title("(c) Alpha upper-bound hit ratio (rolling100)"); axes[0,2].set_ylabel("High clamp ratio")
    hmax=max([v for r in src_rows if r["alpha_upper_hit_ratio_roll100"] is not None for v in [r["alpha_upper_hit_ratio_roll100"]]] or [0])
    axes[0,2].set_ylim(0,max(0.05,1.2*hmax) if hmax>0 else 0.05)
    axes[1,0].set_title("(d) Max MEC node share (rolling100)"); axes[1,0].set_ylabel("Max node share")
    axes[1,1].set_title("(e) Causal action entropy (rolling100)"); axes[1,1].set_ylabel("Normalized action entropy")
    axes[1,2].set_title("(f) SLE_train M200 (training proxy)"); axes[1,2].set_ylabel("SLE_train")
    for ax in axes.flat:
        ax.set_xlim(0,4000); ax.set_xticks([0,1000,2000,3000,4000]); ax.legend(loc="best",frameon=False,fontsize=6.5)
    for ax in axes[1,:]: ax.set_xlabel("Episode")
    axes[1,0].set_ylim(0,1); axes[1,1].set_ylim(0,1)
    fig.suptitle("SAC automatic-temperature diagnostics: alpha, entropy/target, upper-bound hit ratio, action concentration, causal entropy, SLE_train (x 0-4000; solid lines)",y=1.01)
    fig.tight_layout()
    fields=["task_id","task_name","episode","alpha","rho_policy_entropy_raw","rho_policy_entropy_roll100","target_entropy_raw","target_entropy_roll100",
            "entropy_gap_raw","alpha_upper_hit_ratio_raw","alpha_upper_hit_ratio_roll100","max_node_share_raw","max_node_share_roll100",
            "causal_action_entropy_raw","causal_action_entropy_roll100","sle_train_m200","alpha_max_config"]
    csv_path=export_source_csv(hc.SRC/"fig6_sac_temperature_diagnostics_source.csv",fields,src_rows)
    recs=[_record_and_save(fig,"Figure6","fig6_sac_temperature_diagnostics",[csv_path],
        notes="2x3: alpha raw trajectory; policy entropy vs target (rolling100 strict); upper-bound hit ratio (rolling100 strict); max_node_share (roll100); causal action entropy (roll100); SLE_train M200 exact. Solid lines.")]
    # optional log-alpha extra if dynamic range is large
    if alpha_min_all and alpha_max_all and max(alpha_max_all)/max(min(alpha_min_all),1e-12)>=3.0:
        fig2,ax=plt.subplots(figsize=(9,4.2))
        for sid in sids:
            d=load_series(sid); ep=[int(r["episode"]) for r in d["rows"]]
            alpha=[hx.fnum(r.get("sac_alpha")) if hx.fnum(r.get("sac_alpha")) is not None else hx.fnum(r.get("actual_alpha")) for r in d["rows"]]
            xs=[ep[i] for i,v in enumerate(alpha) if v is not None and v>0]; ys=[v for v in alpha if v is not None and v>0]
            ax.plot(xs,ys,color=COL_SAC[sid],linestyle="-",label=SERIES[sid]["short"])
        ax.set_yscale("log"); ax.set_xlim(0,4000); ax.set_xlabel("Episode"); ax.set_ylabel("Alpha (log scale)")
        ax.set_title("Optional: log-scale alpha trajectories (S1 vs S3 vs S4)")
        ax.legend(loc="best",frameon=False); fig2.tight_layout()
        recs.append(_record_and_save(fig2,"Figure6b","fig6b_sac_log_alpha",[csv_path],
            notes="Optional log-scale alpha panel when alpha dynamic range >=3x; same source CSV."))
    return recs

FIG7_SERIES={
 "DDPG":[
  {"id":"ddpg_orig","label":"DDPG orig [256,256] decay (5000 ep)","path":"/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/history.jsonl","limit":5000,"color":"#E69F00"},
  {"id":"ddpg_fixedlr","label":"DDPG FixedLR [256,256] 1e-4 B128 (5000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/ddpg/history.jsonl","limit":5000,"color":"#56B4E9"},
  {"id":"ddpg_net128","label":"DDPG NetSize 128-128 (4000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_network_size/runs/K11-A-NetSize-128-128-DDPG/history.jsonl","limit":4000,"color":"#CC79A7"},
  {"id":"ddpg_net256","label":"DDPG NetSize 256-128 (4000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_network_size/runs/K11-A-NetSize-256-128-DDPG/history.jsonl","limit":4000,"color":"#0072B2"},
  {"id":"ddpg_netdepth6000","label":"DDPG NetDepth 3x256 fixed1e-4 B128 (6000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-DDPG/history.jsonl","limit":6000,"color":"#009E73"},
  {"id":"ddpg_b64_lr5e5","label":"DDPG 3x256 B64 LR5e-5 (6000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl","limit":6000,"color":"#D55E00"},
  {"id":"ddpg_b64_lr1e3","label":"DDPG 3x256 B64 LR1e-3 (6000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR1e3-6000/history.jsonl","limit":6000,"color":"#000000"},
 ],
 "TD3":[
  {"id":"td3_orig","label":"TD3 orig [256,256] decay (5000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/history.jsonl","limit":5000,"color":"#E69F00"},
  {"id":"td3_fixedlr","label":"TD3 FixedLR [256,256] 1e-4 B128 (5000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_fixed_lr/runs/td3/history.jsonl","limit":5000,"color":"#56B4E9"},
  {"id":"td3_net128","label":"TD3 NetSize 128-128 (4000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_network_size/runs/K11-A-NetSize-128-128-TD3/history.jsonl","limit":4000,"color":"#CC79A7"},
  {"id":"td3_net256","label":"TD3 NetSize 256-128 (4000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_network_size/runs/K11-A-NetSize-256-128-TD3/history.jsonl","limit":4000,"color":"#0072B2"},
  {"id":"td3_netdepth6000","label":"TD3 NetDepth 3x256 fixed1e-4 B128 (6000 ep)","path":"/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl","limit":6000,"color":"#009E73"},
  {"id":"td3_T1","label":"TD3 T1 3x256 LR5e-5 B128 (6000 ep)","path":str(Path(TASKS["T1"]["run_dir"])/"history.jsonl"),"limit":5000,"color":"#D55E00"},
  {"id":"td3_T2","label":"TD3 T2 3x256 LR1e-4 B64 (5000 ep)","path":str(Path(TASKS["T2"]["run_dir"])/"history.jsonl"),"limit":5000,"color":"#6A3D9A"},
 ],
}
# Labels above mention 6000 ep for T1 by mistake; corrected dynamically below.
for _s in FIG7_SERIES["TD3"]:
    if _s["id"]=="td3_T1": _s["label"]="TD3 T1 3x256 LR5e-5 B128 (5000 ep)"

def make_fig7():
    # require all new T1/T2 complete; historical files are verified at true endpoints
    for sid in ("T1","T2"): require_complete(sid,5000)
    data={}
    for panel in ("DDPG","TD3"):
        for s in FIG7_SERIES[panel]:
            p=Path(s["path"])
            if not p.exists(): raise RuntimeError(f"missing historical history: {p}")
            rows=hx.load_jsonl_prefix(p,max_ep=s["limit"])
            seen=set(); uniq=[]
            for r in rows:
                ep=int(r.get("episode",0))
                if ep in seen: continue
                seen.add(ep); uniq.append(r)
            rows=uniq
            end=int(rows[-1]["episode"]) if rows else 0
            if end<=0: raise RuntimeError(f"empty history: {p}")
            curves=hx.rolling_curves(rows)
            data[(panel,s["id"])]={"meta":s,"rows":rows,"curves":curves,"end":end}
    # y limits shared across rows per window (using all actual values)
    ylims={}
    for W in (100,200):
        vals=[]
        for k,d in data.items():
            vals += [v for v in d["curves"][W]["reward"] if v is not None]
        lo=min(vals); hi=max(vals); pad=0.08*(hi-lo if hi>lo else 0.05)
        ylims[W]=(max(0.0,lo-pad),hi+pad)
    fig,axes=plt.subplots(2,2,figsize=(15,9.2),sharex=True)
    csv_rows=[]
    for ri,panel in enumerate(("DDPG","TD3")):
        for ci,W in enumerate((100,200)):
            ax=axes[ri,ci]
            for s in FIG7_SERIES[panel]:
                d=data[(panel,s["id"])]; rows=d["rows"]; ep=[int(r["episode"]) for r in rows]
                xs=[ep[i] for i,v in enumerate(d["curves"][W]["reward"]) if v is not None]
                ys=[v for v in d["curves"][W]["reward"] if v is not None]
                ax.plot(xs,ys,color=s["color"],linestyle="-",label=s["label"])
            ax.set_xlim(0,6000); ax.set_xticks([0,1000,2000,3000,4000,5000,6000]); ax.set_ylim(*ylims[W])
            ax.set_title(f"{panel} reward M{W} (x 0-6000; endpoints not extrapolated)")
            ax.set_ylabel("Reward (M%d)"%W); ax.legend(loc="best",frameon=False,fontsize=6.2,ncol=1)
        axes[ri,0].set_xlabel("Episode"); axes[ri,1].set_xlabel("Episode")
    fig.suptitle("Historical hyperparameter sensitivity summary: DDPG 7 runs vs TD3 5 historical runs + T1/T2 (M100/M200 reward, raw strict rolling windows; true history endpoints)",y=1.01)
    fig.tight_layout()
    for panel in ("DDPG","TD3"):
        for s in FIG7_SERIES[panel]:
            d=data[(panel,s["id"])]; rows=d["rows"]; ep=[int(r["episode"]) for r in rows]; c=d["curves"]
            for i,r in enumerate(rows):
                csv_rows.append({"algorithm":panel,"series_id":s["id"],"label":s["label"],"source_history":s["path"],
                    "configured_limit":s["limit"],"actual_endpoint_episode":d["end"],"episode":ep[i],
                    "reward_raw":hx.fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward")))),
                    "reward_m100":c[100]["reward"][i],"reward_m200":c[200]["reward"][i],
                    "sr_m100":c[100]["sr"][i],"sr_m200":c[200]["sr"][i],
                    "latency_m100":c[100]["lat"][i],"latency_m200":c[200]["lat"][i]})
    fields=["algorithm","series_id","label","source_history","configured_limit","actual_endpoint_episode","episode","reward_raw","reward_m100","reward_m200","sr_m100","sr_m200","latency_m100","latency_m200"]
    csv_path=export_source_csv(hc.SRC/"fig7_ddpg_td3_historical_hyperparam_source.csv",fields,csv_rows)
    return _record_and_save(fig,"Figure7","fig7_ddpg_td3_historical_hyperparam",[csv_path],
        notes="2x2: rows DDPG (7 historical runs) / TD3 (5 historical + T1/T2); cols reward M100/M200; x 0-6000; curves stop at true history endpoint (4000/5000/6000) with no extrapolation; solid lines.")

def write_manifest():
    hc.write_json_atomic(hc.PLOTS/"plots_manifest.json",{"schema":"k11a_td3_sac_hyperparam_plots_v1","time":hc.now_bjt(),
        "dpi":DPI,"figures":FIG_MANIFEST,"n_figures":len(FIG_MANIFEST)})
    lines=["# Figures 1–7 source manifest (K11-A-TD3-SAC-Hyperparam)","",
           f"Generated: {hc.now_bjt()}",
           "", "All figures are 300 dpi PNG + vector PDF with source CSV and the generating Python script (`*_source.py`) in this folder.",
           "All plotted curves use solid lines with distinct colours; reward windows are strict complete rolling means of raw episode reward with no secondary smoothing.",
           "Historical Figure 7 curves are drawn only up to their true recorded history endpoint (4000/5000/6000) and are never extrapolated.","",
           "| Figure | PNG | PDF | Source CSV | Script |","|---|---|---|---|---|"]
    for r in FIG_MANIFEST:
        lines.append(f"| {r['figure']} | `{Path(r['png']).name}` | `{Path(r['pdf']).name}` | {', '.join('`'+Path(p).name+'`' for p in r['source_csv'])} | `{Path(r['source_script']).name}` |")
    hc.write_text_atomic(hc.SRC/"README.md","\n".join(lines)+"\n")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--all",action="store_true"); ap.add_argument("--figure",default=None); args=ap.parse_args()
    hc.ensure_dirs(); hc.SRC.mkdir(parents=True,exist_ok=True)
    # reset manifest entries for figures generated in this run; full final run generates all.
    FIG_MANIFEST.clear()
    todo=[("1",make_fig1),("2",make_fig2),("3",make_fig3),("4",make_fig4),("5",make_fig5),("6",make_fig6),("7",make_fig7)]
    if not args.figure or args.all:
        for _,fn in todo: fn()
    else:
        for fid,fn in todo:
            if fid==args.figure: fn()
    write_manifest()
    print(json.dumps({"ok":True,"figures":len(FIG_MANIFEST),"manifest":str(hc.PLOTS/"plots_manifest.json")},ensure_ascii=False))
    return 0

if __name__=="__main__":
    sys.exit(main())
