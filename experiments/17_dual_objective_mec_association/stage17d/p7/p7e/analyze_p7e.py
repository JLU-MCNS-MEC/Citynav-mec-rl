#!/usr/bin/env python3
"""Early-vs-late analysis for P7-E fixed-20-task runs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
RUNS = ["dqn_S0","dqn_S1","dqn_S2","ppo_S0","ppo_S1","ppo_S2",
        "ddpg_S0","ddpg_S1","ddpg_S2","td3_S0","td3_S1","td3_S2",
        "sac_S0","sac_S1","sac_S2"]

def load(p):
    hp=HERE.parent/"runs/p7e"/p/"history.jsonl"; dp=HERE.parent/"runs/p7e"/p/"dev.jsonl"
    if not hp.exists() or len(hp.read_text().splitlines())<50: return None,None
    rows=pd.DataFrame([json.loads(x) for x in hp.read_text().splitlines() if x.strip()])
    dev=pd.DataFrame([json.loads(x) for x in dp.read_text().splitlines() if x.strip()]) if dp.exists() else pd.DataFrame()
    return rows,dev

def win(df,a,b):
    d=df[(df.episode>a)&(df.episode<=b)]
    return {"n":len(d),"reward":float(d.reward.mean()),"sr":float(d.success.mean()),
            "delay_ms":float(d.d_sum_ms.mean())}

def main():
    out={}
    for name in RUNS:
        rows,dev=load(name)
        if rows is None: continue
        n=len(rows)
        if n<100: continue
        early=win(rows,0,100); late=win(rows,n-100,n)
        # MA100 series for stability
        ma=rows.reward.rolling(100,min_periods=100).mean()
        out[name]={"episodes":n,"early100":early,"late100":late,
                   "delta_reward":late["reward"]-early["reward"],
                   "delta_sr_pp":100*(late["sr"]-early["sr"]),
                   "delta_delay_pct":100*(late["delay_ms"]/early["delay_ms"]-1) if early["delay_ms"] else None,
                   "ma100_std":float(ma.std()),
                   "dev_last":(dev.iloc[-1].to_dict() if len(dev) else None),
                   "dev_first":(dev.iloc[0].to_dict() if len(dev) else None)}
    (OUT/"early_late.json").write_text(json.dumps(out,indent=2))
    for k,v in out.items():
        e,l=v["early100"],v["late100"]
        print(f"{k:9s} n={v['episodes']:3d} R {e['reward']:.3f}->{l['reward']:.3f} ({v['delta_reward']:+.3f}) "
              f"SR {e['sr']*100:.0f}->{l['sr']*100:.0f} ({v['delta_sr_pp']:+.1f}pp) "
              f"delay {e['delay_ms']:.0f}->{l['delay_ms']:.0f} ({v['delta_delay_pct']:+.1f}%)")
    print("wrote",OUT)

if __name__=="__main__": main()
