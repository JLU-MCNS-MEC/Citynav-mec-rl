#!/usr/bin/env python3
"""Independent GPU scheduler/ops for K11-A-SAC-Entropy-PPO-F (new supplement only).
Owns ONLY this experiment's processes. Never touches previous D1-D4, other own experiments, or other users.
"""
from __future__ import annotations
import argparse, fcntl, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
STATE_P=sc.OPS/"state.json"; HB_P=sc.OPS/"ops_heartbeat.json"; PID_P=sc.OPS/"ops.pid"; LOCK_P=sc.OPS/"ops.lock"
LOG_P=sc.SERVER_LOG/"ops.log"; REC_P=sc.SERVER_LOG/"RECOVERY_LOG.md"
CFG=sc.CONFIG; GS=CFG["gpu_scheduler"]
MAX_CONC=int(GS.get("max_concurrent",3)); MAX_PER_GPU=int(GS.get("max_per_gpu",2))
EST_TRAIN=int(GS.get("estimated_train_memory_mib",9000)); EST_EVAL=int(GS.get("estimated_eval_memory_mib",5000))
RESERVE=int(GS.get("reserve_for_other_users_mib",3000)); REQ=int(GS.get("required_free_mib",12000))
INTERVAL=int(GS.get("check_interval_sec",45))
COLLOC_EXTRA=int(GS.get("collocation_extra_reserve_mib",6000))
def log(msg):
    line=f"{sc.now_bjt()} {msg}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)
def rec(msg):
    try:
        with open(REC_P,"a",encoding="utf-8") as f: f.write(f"- {sc.now_bjt()} SF_OPS {msg}\n")
    except Exception: pass
    log(msg)

def job_specs():
    sac_cfg=CFG["sac"]; pf=CFG["ppo_f"]; td3=CFG["td3"]
    jobs=[]
    # trainings
    jobs.append({"id":"S1","kind":"train","script":"sf_sac_train.py","task_name":"K11-A-SAC-Entropy03","key":"sac_entropy_03","eta":0.3,
                 "out":sac_cfg["tasks"][0]["run_dir"],"expected_ep":4000,"priority":2,"est_mem":EST_TRAIN,
                 "args":["--variant","K11-A","--algorithm","sac","--hidden-dims","256,256,256","--episodes","4000","--seed","42","--device","cuda",
                         "--out",sac_cfg["tasks"][0]["run_dir"],"--save-every","100","--schedule","4000","--task-name","K11-A-SAC-Entropy03","--sac-eta","0.3"]})
    jobs.append({"id":"S2","kind":"train","script":"sf_sac_train.py","task_name":"K11-A-SAC-Entropy07","key":"sac_entropy_07","eta":0.7,
                 "out":sac_cfg["tasks"][1]["run_dir"],"expected_ep":4000,"priority":3,"est_mem":EST_TRAIN,
                 "args":["--variant","K11-A","--algorithm","sac","--hidden-dims","256,256,256","--episodes","4000","--seed","42","--device","cuda",
                         "--out",sac_cfg["tasks"][1]["run_dir"],"--save-every","100","--schedule","4000","--task-name","K11-A-SAC-Entropy07","--sac-eta","0.7"]})
    jobs.append({"id":"PF","kind":"train","script":"pf_train.py","task_name":"K11-A-PPO-F","key":"ppo_f",
                 "out":pf["run_dir"],"expected_ep":6000,"priority":4,"est_mem":EST_TRAIN,
                 "args":["--episodes","6000","--seed","42","--device","cuda","--out",pf["run_dir"],"--save-every","100","--schedule","4000","--ppo-rollout","2048"]})
    # TD3 new full Val-Seen for selected ep3500
    sel=sc.read_json(sc.ROOT/"td3_c1_late/TD3_C1_LATE_SELECTION.json",{}) or {}
    ep=int(sel.get("selected_episode",3500) or 3500)
    ck=sel.get("selected_checkpoint",td3["checkpoints"].get(str(ep)))
    sha=sel.get("selected_sha256")
    if ck and sha:
        out=str(Path(sc.SERVER_ROOT)/"td3_c1_late"/"val_seen_2498_ep3500")
        jobs.append({"id":"TD3VAL","kind":"eval","script":"sf_eval_worker.py","out":out,"priority":5,"est_mem":EST_EVAL,
                     "args":["--split","val_seen","--algorithm","td3","--episode",str(ep),"--checkpoint",ck,"--checkpoint-sha256",sha,
                             "--out",out,"--device","cuda","--seed","42"],"eval_kind":"td3_val_seen_full_2498","expected_rows":2498})
    # SAC Dev-300 diagnostics at 3000/3500/4000 for eta=0.3 and 0.7 (independent; no Val-Seen for SAC)
    for tid,key,eta in (("S1","sac_entropy_03",0.3),("S2","sac_entropy_07",0.7)):
        run=Path(sac_cfg["tasks"][0 if tid=="S1" else 1]["run_dir"])
        for ep in (3000,3500,4000):
            out=str(Path(sc.SERVER_ROOT)/"eval"/f"{key}_dev300_ep{ep}")
            jobs.append({"id":f"SACDEV_{tid}_{ep}","kind":"eval","script":"sf_eval_worker.py","out":out,"priority":6,"est_mem":EST_EVAL,
                         "checkpoint":str(run/f"stage_{ep}.pt"),"eval_kind":"sac_dev300_diag","expected_rows":300,"dev_episode":ep,
                         "args":["--split","dev300","--algorithm","sac","--episode",str(ep),"--checkpoint",str(run/f"stage_{ep}.pt"),"--checkpoint-sha256","__SHA__",
                                 "--out",out,"--device","cuda","--seed","42"],
                         "preconditions":[str(run/f"stage_{ep}.pt")]})
    # PPO-F late C1 Dev-300 candidates (only after PF training DONE)
    for ep in (3500,4000,4500,5000,5500,6000):
        out=str(Path(sc.SERVER_ROOT)/"eval"/f"ppo_f_dev300_ep{ep}")
        ckpath=str(Path(pf["run_dir"])/f"stage_{ep}.pt")
        jobs.append({"id":f"PFDEV_{ep}","kind":"eval","script":"sf_eval_worker_ppof.py","out":out,"priority":7,"est_mem":EST_EVAL,
                     "checkpoint":ckpath,"eval_kind":"ppo_f_dev300_c1_late","expected_rows":300,"dev_episode":ep,
                     "args":["--split","dev300","--episode",str(ep),"--checkpoint",ckpath,"--checkpoint-sha256","__SHA__","--out",out,"--device","cuda","--seed","42"],
                     "preconditions":[ckpath,str(Path(pf["run_dir"])/"DONE")]})
    return jobs

def load_state():
    s=sc.read_json(STATE_P,{}) or {}
    s.setdefault("jobs",{}); s.setdefault("started",sc.now_bjt())
    for j in job_specs():
        d=s["jobs"].setdefault(j["id"],{"status":"pending","pid":None,"gpu":None,"attempts":0,"resume_count":0,"job":j["id"]})
        d.update({"out":j["out"],"script":j["script"],"kind":j["kind"],"task_name":j.get("task_name"),"key":j.get("key"),"priority":j.get("priority")})
    return s
def save_state(s):
    s["updated_at"]=sc.now_bjt(); s["epoch"]=time.time(); s["ops_pid"]=os.getpid()
    sc.write_json_atomic(STATE_P,s)
    sc.write_json_atomic(HB_P,{"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":s.get("status"),"heartbeat":True})

def own_new_procs():
    out=[]
    markers=("sf_sac_train.py","pf_train.py","sf_eval_worker.py","sf_eval_worker_ppof.py")
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ")
            if str(sc.ROOT/"scripts") in raw and any(m in raw for m in markers): out.append({"pid":int(p.name),"cmd":raw})
        except Exception: pass
    return out
def pid_alive(pid):
    if not pid: return False
    try:
        p=Path(f"/proc/{int(pid)}"); 
        if not p.exists() or p.stat().st_uid!=os.getuid(): return False
        try:
            st=(p/"stat").read_text().split()
            if len(st)>2 and st[2]=="Z": return False
        except Exception: pass
        return True
    except Exception: return False
def proc_for_job(job):
    script=str(sc.ROOT/"scripts"/job["script"]).replace(" ","")
    for p in own_new_procs():
        cmd=p["cmd"]
        if job["script"] in cmd and str(job["out"]) in cmd:
            if "__SHA__" in cmd or True:
                return p
    return None
def gpu_map():
    snap=sc.gpu_snapshot(); free={}
    for g in snap.get("gpus",[]):
        try: free[int(g["index"])]=float(g.get("mem_free_mib") or 0)
        except Exception: pass
    pid_gpu={}
    for a in snap.get("apps",[]):
        if a.get("pid") is not None and a.get("gpu_index") is not None: pid_gpu[int(a["pid"])]=int(a["gpu_index"])
    return snap,free,pid_gpu

def checkpoint_sha(path):
    try: return sc.sha256_file(path)
    except Exception: return None

def resolve_args(job):
    args=list(job["args"])
    if "__SHA__" in args:
        sha=checkpoint_sha(job["checkpoint"])
        if not sha: return None,"checkpoint missing or unreadable"
        args[args.index("__SHA__")]=sha
    return args,""

def launch(job,gpu,args,resume_ckpt=None):
    cmd=[sc.PY,"-I",str(sc.ROOT/"scripts"/job["script"])]+args
    if resume_ckpt: cmd+=["--resume",str(resume_ckpt)]
    env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]=str(gpu); env["S17C_THREADS"]="4"
    env.setdefault("CITYNAV_DATA","/data/citynav_mec/datasets/citynav_data")
    logp=sc.SERVER_LOG/f"{job['id']}_{job.get('key',job['id'])}.log"
    with open(logp,"a",encoding="utf-8") as lf:
        lf.write(f"\n===== [{sc.now_bjt()}] SF LAUNCH {job['id']} script={job['script']} gpu={gpu} resume={resume_ckpt} =====\n"); lf.flush()
        p=subprocess.Popen(cmd,cwd=str(sc.ROOT),env=env,stdout=lf,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    return int(p.pid),str(logp)

def job_done(job):
    out=Path(job["out"])
    if job["kind"]=="train":
        exp=int(job["expected_ep"]); rows=sc.count_lines(out/"history.jsonl") if (out/"history.jsonl").exists() else 0
        return bool((out/"DONE").exists() and rows==exp),f"rows={rows}"
    else:
        comp=sc.read_json(out/"complete.json",None)
        return bool((out/"DONE").exists() and comp and comp.get("audit_pass") is True and int(comp.get("n_rows",0))==int(job.get("expected_rows",0))),f"complete={bool(comp)}"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=int,default=INTERVAL); args=ap.parse_args()
    sc.ensure_dirs(); lf=open(LOCK_P,"w"); fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    PID_P.write_text(str(os.getpid())+"\n")
    st=load_state(); st["status"]="running"; save_state(st)
    log(f"SF_OPS START pid={os.getpid()} exp={sc.EXP} max_conc={MAX_CONC} max_per_gpu={MAX_PER_GPU} req_free={REQ}")
    while True:
        try:
            if (sc.OPS/"STOP_OPS").exists():
                log("STOP_OPS detected; exiting"); st["status"]="stopped"; save_state(st); break
            jobs=job_specs(); jmap={j["id"]:j for j in jobs}; state_exist=set(st["jobs"].keys())
            # add any new jobs
            for j in jobs:
                if j["id"] not in st["jobs"]:
                    st["jobs"][j["id"]]={"status":"pending","pid":None,"gpu":None,"attempts":0,"resume_count":0}
                st["jobs"][j["id"]].update({"out":j["out"],"script":j["script"],"kind":j["kind"],"task_name":j.get("task_name"),"key":j.get("key"),"priority":j.get("priority")})
                if j.get("eval_kind")=="ppo_f_dev300_c1_late":
                    # remains blocked until PF done and checkpoint exists
                    pass
            snap,free,pid_gpu=gpu_map()
            # adopt/check running
            for jid,d in st["jobs"].items():
                if jid not in jmap: continue
                job=jmap[jid]
                p=proc_for_job(job)
                if d.get("status")=="running":
                    if not pid_alive(d.get("pid")):
                        done,detail=job_done(job)
                        if done:
                            d.update({"status":"done","pid":None,"done_at":sc.now_bjt(),"detail":detail})
                            rec(f"DONE {jid} {detail}")
                        else:
                            # recover
                            out=Path(job["out"])
                            rc=None
                            if job["kind"]=="train":
                                for cand in ("last.pt","prev.pt"):
                                    if (out/cand).exists(): rc=out/cand; break
                            d.update({"status":"recover","pid":None,"last_error":f"exit before done {detail}","recover_checkpoint":str(rc) if rc else None})
                            rec(f"EXIT_UNDONE {jid} {detail} recover_ckpt={rc}")
                    else:
                        d["last_check"]=sc.now_bjt()
                elif p and d.get("status") not in ("done",):
                    gpu=pid_gpu.get(p["pid"])
                    d.update({"status":"running","pid":p["pid"],"gpu":gpu,"adopted_at":sc.now_bjt()})
                    log(f"ADOPT {jid} pid={p['pid']} gpu={gpu}")
            # launch pending/recover
            running=[jid for jid,d in st["jobs"].items() if d.get("status")=="running" and pid_alive(d.get("pid"))]
            slots=max(0,MAX_CONC-len(running))
            # compute own counts per gpu from running
            own_gpu={}
            for jid in running:
                g=st["jobs"][jid].get("gpu")
                if g is not None: own_gpu[int(g)]=own_gpu.get(int(g),0)+1
            free_sim=dict(free)
            def eligible_gpu(job):
                cands=[]
                for g,f in free_sim.items():
                    cnt=own_gpu.get(g,0)
                    if cnt>=MAX_PER_GPU: continue
                    if cnt==0: need=REQ
                    else: need=int(job.get("est_mem",EST_TRAIN))+COLLOC_EXTRA
                    if f>=need: cands.append((f,g))
                if not cands: return None
                cands.sort(reverse=True); return cands[0][1]
            # prepare order priority
            pending=[(jmap[jid]["priority"],jid) for jid,d in st["jobs"].items() if jid in jmap and d.get("status") in ("pending","recover")]
            pending.sort()
            for pr,jid in pending:
                if slots<=0: break
                job=jmap[jid]; d=st["jobs"][jid]; out=Path(job["out"])
                # precedence checks
                pre=job.get("preconditions",[])
                if job["kind"]=="eval" and job.get("eval_kind")=="ppo_f_dev300_c1_late":
                    pf_done=(sc.read_json(sc.OPS/"state.json",{}) or {}).get("jobs",{}).get("PF",{}).get("status")=="done"
                    if not pf_done or not (Path(CFG["ppo_f"]["run_dir"])/"DONE").exists():
                        d["waiting_reason"]="waiting PPO-F training DONE"; continue
                missing=[p for p in pre if not Path(p).exists()]
                if missing: d["waiting_reason"]=f"missing {missing[:2]}"; continue
                if job["kind"]=="train" and job["id"]=="PF":
                    preflight=sc.read_json(sc.ROOT/"audit/ppo_f_preflight_tests.json",{})
                    smoke=sc.read_json(sc.ROOT/"audit/ppo_f_smoke.json",{}) or sc.read_json(sc.ROOT/"audit/ppo_f_preflight_tests.json",{})
                    if not (preflight.get("all_pass") and (smoke.get("smoke_pass",False) or preflight.get("smoke_pass",False))):
                        # allow formal only after pf_train smoke recorded; we record smoke via pf smoke json
                        if not (sc.read_json(sc.ROOT/"audit/ppo_f_smoke.json",{}) or {}).get("smoke_pass"):
                            d["waiting_reason"]="PPO-F formal waiting for smoke test pass"; continue
                rargs,err=resolve_args(job)
                if rargs is None: d["waiting_reason"]=err; continue
                gpu=eligible_gpu(job)
                if gpu is None:
                    d["waiting_reason"]=f"insufficient safe free GPU mem free_sim={free_sim} own_gpu={own_gpu}"; continue
                rck=None
                if d.get("status")=="recover":
                    if job["kind"]=="train":
                        rck=d.get("recover_checkpoint")
                        if not rck or not Path(rck).exists():
                            for cand in ("last.pt","prev.pt"):
                                candp=out/cand
                                if candp.exists(): rck=str(candp); break
                        if not rck: d["waiting_reason"]="no valid own checkpoint for recovery"; continue
                    else:
                        rck=None  # eval worker resumes its own journal
                try:
                    pid,logp=launch(job,gpu,rargs,resume_ckpt=rck)
                    d.update({"status":"running","pid":pid,"gpu":gpu,"last_launch_at":sc.now_bjt(),"last_launch_epoch":time.time(),
                              "waiting_reason":None,"log":logp,"attempts":int(d.get("attempts",0))+1})
                    if d.get("recover_checkpoint") or rck:
                        d["resume_count"]=int(d.get("resume_count",0))+1
                    rec(f"LAUNCH {jid} script={job['script']} gpu={gpu} pid={pid} resume={rck} free={free.get(gpu)}")
                    running.append(jid); slots-=1; own_gpu[gpu]=own_gpu.get(gpu,0)+1
                    free_sim[gpu]=max(0.0,float(free_sim.get(gpu,0.0))-float(job.get("est_mem",EST_TRAIN)))
                except Exception as e:
                    d["last_error"]=f"launch error {type(e).__name__}: {e}"; rec(f"LAUNCH_FAIL {jid} {e}")
            # status
            statuses=[d.get("status") for jid,d in st["jobs"].items()]
            all_done=all(s=="done" for s in statuses) if statuses else False
            st["status"]="all_done" if all_done else "running"
            st["gpu_snapshot"]=snap; st["running"]=running
            save_state(st)
            log(f"LOOP status={st['status']} running={running} pending={[jid for jid,d in st['jobs'].items() if d.get('status')!='done' and d.get('status')!='running'][:12]} free={free}")
            time.sleep(args.interval)
        except Exception as e:
            log(f"LOOP ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}"); time.sleep(10)
if __name__=="__main__": main()
