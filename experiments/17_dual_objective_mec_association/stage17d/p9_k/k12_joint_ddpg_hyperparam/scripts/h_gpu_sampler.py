#!/usr/bin/env python3
"""Read-only GPU memory sampler for own hyperparam training PIDs (used for per-group GPU memory diagnostics)."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import h_common as hc
OUT=hc.OPS/"gpu_mem_samples.jsonl"
def apps():
    q=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory,gpu_uuid","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout
    gpu=subprocess.run(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],capture_output=True,text=True).stdout
    u2i={}
    for ln in gpu.splitlines():
        p=[x.strip() for x in ln.split(",")]
        if len(p)>=2: u2i[p[1]]=int(p[0])
    out={}
    for ln in q.splitlines():
        p=[x.strip() for x in ln.split(",")]
        if len(p)>=3 and p[0].isdigit():
            try: out[int(p[0])]={"used_memory_mib":float(p[1]),"gpu":u2i.get(p[2])}
            except Exception: pass
    return out
def main():
    hc.ensure_dirs()
    while True:
        if (hc.OPS/"STOP_OPS").exists(): break
        try:
            st=hc.read_json(hc.OPS/"ops_state.json",{}) or {}; A=apps(); t=time.time()
            recs=[]
            for g in hc.GROUPS:
                j=(st.get("jobs") or {}).get(f"train_{g}",{}) or {}; pid=j.get("pid")
                if j.get("status")=="running" and pid in A:
                    recs.append({"time":hc.now_bjt(),"epoch":t,"group":g,"pid":pid,"gpu":A[pid]["gpu"],"used_memory_mib":A[pid]["used_memory_mib"]})
                elif j.get("status")=="running":
                    recs.append({"time":hc.now_bjt(),"epoch":t,"group":g,"pid":pid,"gpu":None,"used_memory_mib":None})
            if recs:
                with open(OUT,"a",encoding="utf-8") as f:
                    for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        except Exception: pass
        if "--once" in sys.argv: break
        time.sleep(30)
    return 0
if __name__=="__main__": sys.exit(main())
