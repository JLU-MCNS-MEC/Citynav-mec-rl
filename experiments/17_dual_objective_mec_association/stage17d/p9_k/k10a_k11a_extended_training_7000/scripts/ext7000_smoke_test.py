#!/usr/bin/env python3
"""Independent 1-episode resume smoke test for all 10 tasks in /tmp (never formal dirs).
Uses original checkpoints read-only; validates episode 5001 written + checkpoint state."""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import ext7000_common as ec
PY="/home/zhangty/envs/citynav-mec/bin/python"
SMOKE=Path("/tmp/ext7000_smoke")

def run_one(exp, algo, gpu):
    tid=ec.task_id(exp,algo); out=SMOKE/tid
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    orig_ck=ec.original_checkpoint(exp,algo); sha0=ec.sha256_file(orig_ck)
    shutil.copy2(ec.original_history(exp,algo), out/"history.jsonl")
    args=ec.trainer_args(exp,algo,out,orig_ck)
    # override episodes to 5001 for smoke only (target remains 7000 in formal)
    i=args.index("--episodes"); args[i+1]="5001"
    env=ec.trainer_env(exp,gpu,ec.ORIG_GPU_INDEX[(exp,algo)])
    logp=SMOKE/f"{tid}.log"; t0=time.time()
    with open(logp,"w") as lf:
        p=subprocess.run([PY,"-I"]+args,stdout=lf,stderr=subprocess.STDOUT,env=env,cwd=str(ec.ROOT),timeout=1800)
    el=time.time()-t0; sha1=ec.sha256_file(orig_ck)
    res={"task_id":tid,"exp":exp,"algo":algo,"gpu":gpu,"returncode":p.returncode,"elapsed_sec":el,
         "original_sha_unchanged":sha0==sha1,"log":str(logp)}
    hist=ec.read_jsonl(out/"history.jsonl")
    res["history_rows"]=len(hist); res["last_episode"]=hist[-1].get("episode") if hist else None
    ck=out/"last.pt"
    if ck.exists():
        c=torch.load(str(ck),map_location="cpu",weights_only=False)
        res["last_pt_episode"]=int(c.get("episode",-1)); res["last_pt_global_step"]=int(c.get("global_step",-1))
        res["last_pt_updates"]=int(c.get("updates",-1)); res["last_pt_has_replay"]=bool(c.get("replay") is not None)
        res["last_pt_has_ppo_buf"]=("ppo_buf" in c)
    else: res["last_pt_episode"]=None
    res["pass"]=bool(p.returncode==0 and res["original_sha_unchanged"] and res["history_rows"]==5001 and res["last_episode"]==5001 and res.get("last_pt_episode")==5001)
    res["log_tail"]=logp.read_text(errors="replace")[-1500:]
    return res

def main():
    SMOKE.mkdir(parents=True,exist_ok=True)
    tasks=list(ec.QUEUE_ORDER)
    # batches of 4: 2 on GPU1, 2 on GPU2
    results=[]; t0=time.time()
    for bi in range(0,len(tasks),4):
        batch=tasks[bi:bi+4]
        gpus=[1,1,2,2]
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs=[ex.submit(run_one,exp,algo,gpus[j]) for j,(exp,algo) in enumerate(batch)]
            for f in futs:
                try: r=f.result(); results.append(r)
                except Exception as e: results.append({"task_id":"ERR","pass":False,"error":repr(e)})
        print("batch",bi//4,"done",[(r.get('task_id'),r.get('pass')) for r in results[-len(batch):]],flush=True)
    out={"generated_at":ec.now_bjt(),"elapsed_sec":time.time()-t0,"tasks":results,"all_pass":all(r.get("pass") for r in results)}
    ec.atomic_json(ec.ROOT/"diagnostics/ext7000_smoke_test.json",out)
    for r in results:
        print(r.get("task_id"),r.get("pass"),r.get("returncode"),r.get("history_rows"),r.get("last_episode"),r.get("last_pt_episode"),r.get("original_sha_unchanged"))
        if not r.get("pass"): print(r.get("log_tail","")[-1200:])
    return 0 if out["all_pass"] else 1
if __name__=="__main__": raise SystemExit(main())
