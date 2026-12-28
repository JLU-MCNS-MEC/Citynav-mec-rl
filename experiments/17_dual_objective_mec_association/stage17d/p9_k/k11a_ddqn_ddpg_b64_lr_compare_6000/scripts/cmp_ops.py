#!/usr/bin/env python3
"""Independent dynamic GPU scheduler/ops for K11-A-DDQN-DDPG-B64-LR-Compare-6000.

Owns ONLY this experiment's pe-style bb_train.py processes (four tasks: D1/D2 resume
B64-LR5e-5 5000->6000; D3/D4 fresh B64-LR1e-3 0->6000). Never touches other users or
other own experiments. Launches at most 1 own task per GPU, max 3 concurrent, only
when fresh free memory has margin; auto-recovers from valid own checkpoints.
"""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

CFG=bc.CONFIG; EXP=bc.EXP; OPS=bc.OPS; LOGS=bc.LOGS; SERVER=bc.SERVER_ROOT
STATE_P=OPS/"state.json"; HB_P=OPS/"ops_heartbeat.json"; PID_P=OPS/"ops.pid"; LOCK_P=OPS/"ops.lock"
OPS_LOG=LOGS/"ops.log"; REC_LOG=LOGS/"RECOVERY_LOG.md"
SCHED=CFG["gpu_scheduler"]; MAX_CONC=int(SCHED.get("max_concurrent",3)); MAX_PER_GPU=int(SCHED.get("max_per_gpu",1))
EST=int(SCHED.get("estimated_task_memory_mib",9000)); RESERVE=int(SCHED.get("reserve_for_other_users_mib",3000)); REQ=int(SCHED.get("required_free_mib",13500))
TASKS=bc.TASKS; TASK_BY_ID=bc.TASK_BY_ID; PRIORITY=CFG.get("launch_priority",["D3","D4","D1","D2"])

def log(msg):
    line=f"{bc.now_bjt()} {msg}"
    try:
        with open(OPS_LOG,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def rec(msg):
    try:
        with open(REC_LOG,"a",encoding="utf-8") as f: f.write(f"- {bc.now_bjt()} {msg}\n")
    except Exception: pass
    log(msg)

def load_state():
    s=bc.read_json(STATE_P,{}) or {}
    s.setdefault("tasks",{}); s.setdefault("recovered_tasks",[]); s.setdefault("started",bc.now_bjt())
    for t in TASKS:
        d=s["tasks"].setdefault(t["id"],{"status":"waiting_gpu","attempts":0,"resume_count":0,"pid":None,"gpu":None,"mode":t["mode"],"task_name":t["task_name"],"algorithm":t["algorithm"]})
    return s

def save_state(s):
    s["updated_at"]=bc.now_bjt(); s["epoch"]=time.time()
    bc.write_json_atomic(STATE_P,s)
    bc.write_json_atomic(HB_P,{"time":bc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":s.get("status"),"heartbeat":True})

def gpu_snapshot():
    out={"time":bc.now_bjt(),"epoch":time.time(),"gpus":[],"apps":[],"error":None}
    try:
        q=subprocess.run(["nvidia-smi","--query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        for ln in q.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=6:
                def fl(x):
                    try: return float(x)
                    except Exception: return None
                out["gpus"].append({"index":int(p[0]),"name":p[1],"util_pct":fl(p[2]),"mem_used_mib":fl(p[3]),"mem_total_mib":fl(p[4]),"mem_free_mib":fl(p[5])})
        q2=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory,gpu_uuid","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        q3=subprocess.run(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],capture_output=True,text=True,timeout=20)
        umap={x.split(",")[1].strip():int(x.split(",")[0]) for x in q3.stdout.splitlines() if "," in x}
        for ln in q2.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=3:
                try: used=float(p[1])
                except Exception: used=None
                out["apps"].append({"pid":int(p[0]) if p[0].isdigit() else None,"used_memory_mib":used,"gpu_index":umap.get(p[2]),"cmdline":bc.proc_cmdline(p[0]) if p[0].isdigit() else ""})
    except Exception as e:
        out["error"]=f"{type(e).__name__}: {e}"
    return out

def free_map(snap):
    return {int(g["index"]):float(g.get("mem_free_mib") or 0) for g in snap.get("gpus",[])}

def own_train_procs():
    out=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ")
            if str(bc.ROOT/"scripts"/"bb_train.py") in raw or ("bb_train.py" in raw and str(bc.SERVER_ROOT) in raw):
                out.append({"pid":int(p.name),"cmd":raw})
        except Exception: pass
    return out

def _tid_from_cmd(cmd):
    toks=cmd.split()
    for i,t in enumerate(toks):
        if t=="--task-id" and i+1<len(toks): return toks[i+1]
    return None

def _gpu_for_pid(snap,pid):
    for a in snap.get("apps",[]):
        if a.get("pid")==pid: return a.get("gpu_index")
    return None

def pid_alive(pid):
    try:
        p=Path(f"/proc/{int(pid)}")
        return p.exists() and p.stat().st_uid==os.getuid()
    except Exception: return False

def check_gpu_safe(snap,gpu):
    free=free_map(snap)
    if gpu not in free: return False,f"gpu{gpu} missing"
    # count recognized competing/own tasks that could start; simply require margin for current free
    if free[gpu] < REQ: return False,f"free={free[gpu]:.0f}<{REQ}"
    return True,f"free={free[gpu]:.0f}MiB baselines_ok"

def own_counts(state,snap):
    c={}
    for tid,d in state["tasks"].items():
        if d.get("status")=="running" and d.get("gpu") is not None and pid_alive(d.get("pid")):
            c[int(d["gpu"])]=c.get(int(d["gpu"]),0)+1
    return c

def choose_gpu(state):
    for attempt in range(2):
        snap=gpu_snapshot(); free=free_map(snap); own_gpu=own_counts(state,snap)
        cands=[]
        for g in sorted(free):
            if own_gpu.get(g,0)>=MAX_PER_GPU: continue
            ok,why=check_gpu_safe(snap,g)
            if ok: cands.append((free[g],g,why))
        if not cands: return None,None,snap
        cands.sort(reverse=True)
        # stability recheck after 4s
        if attempt==0: time.sleep(4); continue
        free,g,why=cands[0]
        return g,why,snap
    return None,None,snap

def validate_ckpt(path, task):
    try:
        ck=torch.load(path,map_location="cpu",weights_only=False)
        if not isinstance(ck,dict): return False,None
        alg=task["algorithm"]
        need=["policy","optimizers","state","rng","replay"] if alg in ("ddqn","ddpg") else ["policy"]
        if not all(k in ck and ck[k] is not None for k in need): return False,None
        if ck.get("algorithm")!=alg: return False,None
        if ck.get("hidden_dims")!=[256,256,256]: return False,None
        if int(ck.get("episode",-1))<500: return False,None
        return True,int(ck.get("episode"))
    except Exception:
        return False,None

def choose_resume_checkpoint(task,run_dir):
    cands=[]
    for p in sorted(run_dir.glob("stage_*.pt")):
        ok,ep=validate_ckpt(p,task)
        if ok: cands.append((ep,p))
    for nm in ("last.pt","prev.pt"):
        p=run_dir/nm
        if p.exists():
            ok,ep=validate_ckpt(p,task)
            if ok: cands.append((ep,p))
    if not cands: return None,None
    cands.sort(key=lambda x:(x[0],x[1].stat().st_mtime),reverse=True)
    return str(cands[0][1]),cands[0][0]

def spawn_task(task,state,gpu,resume_ckpt=None):
    tid=task["id"]; out=Path(task["run_dir"]); out.mkdir(parents=True,exist_ok=True)
    cmd=[bc.PY,"-I",str(bc.ROOT/"scripts"/"bb_train.py"),"--task-id",tid,"--variant","K11-A","--algorithm",task["algorithm"],
         "--hidden-dims","256,256,256","--episodes","6000","--seed","42","--device","cuda","--out",str(out),
         "--save-every","100","--schedule","4000","--batch","64"]
    if resume_ckpt: cmd += ["--resume",str(resume_ckpt)]
    env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]=str(gpu); env["S17C_THREADS"]="4"
    env.setdefault("CITYNAV_DATA","/data/citynav_mec/datasets/citynav_data")
    lp=LOGS/f"{tid}_{task['label'].replace('-','_')}_train.log"; lp.parent.mkdir(parents=True,exist_ok=True)
    with open(lp,"a",encoding="utf-8") as lf:
        lf.write(f"\n===== [{bc.now_bjt()}] LAUNCH {tid} {task['task_name']} gpu={gpu} resume={resume_ckpt} =====\n"); lf.flush()
        p=subprocess.Popen(cmd,cwd=str(bc.ROOT),env=env,stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    return int(p.pid),str(lp)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=int,default=45); args=ap.parse_args()
    bc.ensure_dirs() if hasattr(bc,"ensure_dirs") else None
    OPS.mkdir(parents=True,exist_ok=True); LOGS.mkdir(parents=True,exist_ok=True)
    lf=open(LOCK_P,"w"); fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    PID_P.write_text(str(os.getpid())+"\n")
    state=load_state(); state["ops_pid"]=os.getpid(); state["ops_started_at"]=bc.now_bjt(); state["status"]="training"
    save_state(state); log(f"CMP OPS START pid={os.getpid()} experiment={EXP} tasks={[t['id'] for t in TASKS]} priority={PRIORITY}")
    while True:
        try:
            if (OPS/"STOP_OPS").exists():
                log("STOP_OPS flag detected; exiting scheduler loop")
                state["status"]="stopped"; state["stopped_at"]=bc.now_bjt(); save_state(state); break
            snap=gpu_snapshot(); state["gpu_snapshot"]=snap
            # adopt / refresh running tasks
            procs=own_train_procs(); pmap={}
            for p in procs:
                tid=_tid_from_cmd(p["cmd"])
                if tid: pmap[tid]=p
            for t in TASKS:
                tid=t["id"]; d=state["tasks"][tid]; out=Path(t["run_dir"])
                # done detection
                h=out/"history.jsonl"; rows=bc.count_lines(h) if h.exists() else 0
                if d.get("status")=="running":
                    alive=pid_alive(d.get("pid"))
                    if not alive:
                        # check completion
                        done_file=(out/"DONE").exists()
                        if done_file and rows==6000:
                            d.update({"status":"done","pid":None,"done_at":bc.now_bjt(),"history_rows":rows})
                            rec(f"TRAIN_DONE {tid} {t['task_name']} rows={rows}")
                        else:
                            okck,ckep=choose_resume_checkpoint(t,out)
                            d.update({"status":"recover","pid":None,"last_error":f"exit before DONE rows={rows}","resume_checkpoint":okck,"resume_episode":ckep,"recover_at":bc.now_bjt()})
                            rec(f"TRAIN_EXIT_UNDONE {tid} rows={rows} latest_valid_ckpt={okck} ep={ckep} -> auto recovery")
                    else:
                        d["history_rows"]=rows; d["last_heartbeat_check"]=bc.now_bjt()
                elif tid in pmap and d.get("status") not in ("done",):
                    pid=pmap[tid]["pid"]
                    gpu=_gpu_for_pid(snap,pid)
                    d.update({"status":"running","pid":pid,"gpu":gpu,"adopted_at":bc.now_bjt()}); log(f"ADOPT {tid} pid={pid} gpu={gpu}")
            # launch scheduling
            running=[tid for tid,d in state["tasks"].items() if d.get("status")=="running" and pid_alive(d.get("pid"))]
            slots=max(0,MAX_CONC-len(running))
            if slots>0:
                for tid in PRIORITY:
                    if slots<=0: break
                    t=TASK_BY_ID[tid]; d=state["tasks"][tid]; out=Path(t["run_dir"])
                    if d.get("status") not in ("waiting_gpu","recover"): continue
                    # ensure preconditions
                    if t["mode"]=="resume_5000":
                        if bc.count_lines(out/"history.jsonl")<5000 and d.get("status")=="waiting_gpu":
                            d.update({"status":"blocked_error","waiting_reason":"resume history/checkpoint pre-seed missing"}); rec(f"BLOCKED {tid} resume seed missing"); continue
                        rckpt=d.get("resume_checkpoint") if d.get("status")=="recover" else (t.get("resume_source_checkpoint") if d.get("status")=="waiting_gpu" else d.get("resume_checkpoint"))
                        if d.get("status")=="recover" and not rckpt:
                            rckpt=t.get("resume_source_checkpoint")
                        if d.get("status")=="waiting_gpu": rckpt=t.get("resume_source_checkpoint")
                    else:
                        rckpt=d.get("resume_checkpoint") if d.get("status")=="recover" else None
                    if d.get("status")=="recover" and not rckpt:
                        rc,ep=choose_resume_checkpoint(t,out); rckpt=rc
                    if d.get("status")=="recover" and not rckpt:
                        d.update({"status":"blocked_error","waiting_reason":"no valid own recovery checkpoint found"}); rec(f"BLOCKED {tid} no recovery checkpoint"); continue
                    gpu,why,snap=choose_gpu(state)
                    if gpu is None:
                        d["waiting_reason"]="insufficient safe GPU memory"; continue
                    try:
                        pid,lp=spawn_task(t,state,gpu,rckpt)
                        d.update({"status":"running","pid":pid,"gpu":gpu,"last_launch_at":bc.now_bjt(),"last_launch_epoch":time.time(),"waiting_reason":None,"log":lp})
                        d["attempts"]=int(d.get("attempts",0))+1
                        if d.get("status")=="recover" or d.get("resume_checkpoint"): d["resume_count"]=int(d.get("resume_count",0))+1
                        rec(f"LAUNCH_TRAIN {tid} {t['task_name']} gpu={gpu} pid={pid} mode={t['mode']} resume={rckpt} ({why})")
                        running.append(tid); slots-=1
                    except Exception as e:
                        d.update({"status":"recover","last_error":f"launch error {type(e).__name__}: {e}"}); rec(f"LAUNCH_FAIL {tid} {type(e).__name__}: {e}")
            # overall status
            stats=[d.get("status") for d in state["tasks"].values()]
            state["status"]="all_train_done" if all(s=="done" for s in stats) else ("blocked_error" if any(s=="blocked_error" for s in stats) and not any(s in ("running","waiting_gpu","recover") for s in stats) else "training")
            state["updated_epoch"]=time.time(); save_state(state)
            log(f"LOOP status={state['status']} tasks="+str({k:(v.get('status'),v.get('pid'),v.get('gpu')) for k,v in state['tasks'].items()})+" gpus="+str({g['index']:g.get('mem_free_mib') for g in snap.get('gpus',[])}))
            time.sleep(args.interval)
        except Exception as e:
            log(f"OPS LOOP ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
            time.sleep(10)

if __name__=="__main__":
    main()
