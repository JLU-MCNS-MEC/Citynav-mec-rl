#!/usr/bin/env python3
"""Generate P8 per-500 metrics, plots and a markdown snapshot."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P8=Path(__file__).resolve().parents[1]; RUNS=P8/"runs"
ALGOS=["dqn","ppo","sac","td3","ddpg"]
COL={"dqn":"#257de0","ppo":"#f47230","sac":"#00b894","td3":"#6a4ce2","ddpg":"#ee7fac"}
OUT=P8/"figures"; OUT.mkdir(exist_ok=True)

def load(a):
    hp=RUNS/a/"history.jsonl"; dp=RUNS/a/"dev.jsonl"
    if not hp.exists(): return None,None
    rows=pd.DataFrame([json.loads(x) for x in hp.read_text().splitlines() if x.strip()])
    dev=pd.DataFrame([json.loads(x) for x in dp.read_text().splitlines() if x.strip()]) if dp.exists() else pd.DataFrame()
    if rows.empty: return None,None
    return rows.sort_values("episode").reset_index(drop=True),dev

def block_stats(rows):
    means=[]
    for k in range(1,9):
        d=rows[(rows.episode>500*(k-1))&(rows.episode<=500*k)]
        if len(d): means.append({"block":k,"episodes":len(d),"mean":float(d.reward.mean()),
                                 "sr":float(d.success.mean()),"delay":float(d.d_sum_ms.mean())})
    return means

def main():
    data={a:load(a) for a in ALGOS}
    summary={"algorithm":{}}
    # baselines
    base={}
    for p in ["max_quality","fixed_large","max_rate","min_latency","random"]:
        f=P8/"runs/baselines"/p/"summary.json"
        if f.exists(): base[p]=json.loads(f.read_text())
    for a,(rows,dev) in data.items():
        if rows is None: continue
        n=len(rows); last=rows.tail(500); ma=rows.reward.rolling(100,min_periods=100).mean()
        blocks=block_stats(rows)
        rec={"episodes":n,"blocks":blocks,
             "last500":{"mean":float(last.reward.mean()),"std":float(last.reward.std()),
                        "p5":float(last.reward.quantile(.05)),"p50":float(last.reward.median()),
                        "p95":float(last.reward.quantile(.95)),"min":float(last.reward.min()),
                        "max":float(last.reward.max()),
                        "sr":float(last.success.mean()),"delay":float(last.d_sum_ms.mean())},
             "ma100":{"mean":float(ma.mean()),"std":float(ma.std()),
                      "min":float(ma.min()),"max":float(ma.max()),
                      "p5":float(ma.quantile(.05)),"p95":float(ma.quantile(.95))},
             "history_block_means":[b["mean"] for b in blocks],
             "first_block":blocks[0] if blocks else None,
             "last_block":blocks[-1] if blocks else None,
             "delta_vs_first":(blocks[-1]["mean"]-blocks[0]["mean"]) if len(blocks)>1 else None,
             "delta_vs_prev":(blocks[-1]["mean"]-blocks[-2]["mean"]) if len(blocks)>1 else None,
             "dev":(dev.iloc[-1].to_dict() if dev is not None and len(dev) else None),
             "dev_prev":(dev.iloc[-2].to_dict() if dev is not None and len(dev)>1 else None),
             "node_share":None}
        try:
            shares=np.zeros(10)
            for _,r in last.iterrows():
                for k,v in (r.get("expert_selection") or {}).items(): pass
        except Exception: pass
        summary["algorithm"][a]=rec
    summary["baselines"]=base
    (P8/"reports"/"P8_SNAPSHOT.json").write_text(json.dumps(summary,indent=2,default=float))
    # plots
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    for a,(rows,dev) in data.items():
        if rows is None: continue
        for ax,col,title in zip(axes,["reward","success","d_sum_ms"],
                                ["Reward MA100","SR MA100","Cumulative delay MA100 (ms)"]):
            ax.plot(rows.episode,rows[col].rolling(100,min_periods=100).mean(),
                    color=COL[a],lw=1.5,label=a)
        axes[0].legend(frameon=False,ncol=5)
    for ax in axes:
        ax.grid(axis="y",color="#e6e6e6"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlim(0,4000)
    axes[-1].set_xlabel("Episode")
    fig.tight_layout(); fig.savefig(OUT/"p8_ma100.png",dpi=200); plt.close(fig)
    # block means
    fig,ax=plt.subplots(figsize=(9,3.6))
    for a,(rows,dev) in data.items():
        if rows is None: continue
        bs=block_stats(rows); x=[b["block"] for b in bs]; y=[b["mean"] for b in bs]
        ax.plot(x,y,marker="o",color=COL[a],label=a)
    ax.set_xlabel("500-episode block"); ax.set_ylabel("mean original return")
    ax.grid(axis="y",color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False,ncol=5)
    fig.tight_layout(); fig.savefig(OUT/"p8_block_returns.png",dpi=200); plt.close(fig)
    print(json.dumps({a:{"ep":v["episodes"],"last500":v["last500"]["mean"],
                          "delta_first":v["delta_vs_first"],"delta_prev":v["delta_vs_prev"],
                          "dev":v["dev"]} for a,v in summary["algorithm"].items()},indent=2)[:5000])

if __name__=="__main__": main()
