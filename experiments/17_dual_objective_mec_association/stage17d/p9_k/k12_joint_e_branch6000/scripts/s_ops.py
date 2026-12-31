#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 independent scheduler: DDQN-Branch continuation (4001-6000) and
DQN-Branch fresh (1-6000), each independently followed by Dev-300 C1 screening, C1 selection,
and Val-Seen single-process 2498-task closed-loop evaluation. Own processes/logs/locks only;
never touches SAC6000 / DDPG / other experiments or users."""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
STATE_PATH=dc.OPS/"ops_state.json"; HEARTBEAT=dc.OPS/"heartbeat.json"; LOCK_PATH=dc.OPS/"ops.lock"; LOG_PATH=dc.SERVER_LOG/"ops.log"
ALGOS=dc.ALGOS
SAC_OPS_STATE=Path("/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/ops/ops_state.json")
SAC_OPS_HB=Path("/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/ops/heartbeat.json")
SCHED=dc.CONFIG.get("GPU_priority_and_safety",{})
EST=float(SCHED.get("worker_memory_estimate_mib",8400))
PRELAUNCH=float(SCHED.get("prelaunch_free_mib_required",13400))
GUARD=float(SCHED.get("concurrent_launch_guard_free_mib_when_sac6000_pending",22000))
SUST=int(SCHED.get("sustained_checks",3)); START_RESERVE=float(SCHED.get("startup_reserve_seconds",90))
COOLDOWN=float(SCHED.get("yield_cooldown_sec",600)); INTERVAL=float(SCHED.get("own_scheduler_interval_sec",10))
MAX_WORKERS=int(SCHED.get("max_workers",2)); MAX_PER_GPU=int(SCHED.get("max_per_gpu",1))
DEFER=bool(SCHED.get("defer_to_existing_sac6000_when_pending",True))

def now(): return dc.now_bjt()
def log(msg):
    line=f"{now()} {msg}"
    try:
        with open(LOG_PATH,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)
def append_recovery(text):
    try:
        with open(ROOT/"RECOVERY_LOG.md","a",encoding="utf-8") as f: f.write("\n"+text.rstrip()+"\n")
    except Exception: pass
def pid_alive(pid):
    try:
        if pid is None or int(pid)<=0: return False
        sp=Path(f"/proc/{int(pid)}/stat")
        if not sp.exists(): return False
        st=sp.read_text().split(")",1)[1].strip().split()[0]
        return st not in ("Z","X")
    except Exception: return False
def tail_log(path,n=30):
    try:
        with open(path,"rb") as f:
            f.seek(max(0,os.path.getsize(path)-16000)); lines=f.read().decode("utf-8","replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception: return ""
def read_tail_jsonl(path,max_bytes=300000):
    try:
        p=Path(path)
        if not p.exists(): return None
        with open(p,"rb") as f:
            f.seek(max(0,p.stat().st_size-max_bytes)); data=f.read().decode("utf-8","replace").splitlines()
        for ln in reversed(data):
            ln=ln.strip()
            if not ln: continue
            try: return json.loads(ln)
            except Exception: continue
    except Exception: return None
    return None

def pretrain_ok():
    v=dc.read_json(ROOT/"audit"/"pretrain_validation.json",{}) or {}
    return bool(v.get("all_passed") and int(v.get("n_failed",1))==0)

def sac6000_pending_active():
    if not DEFER: return False
    hb=dc.read_json(SAC_OPS_HB,{}) or {}
    if not hb.get("timestamp") or time.time()-float(hb["timestamp"])>700: return False
    if not pid_alive(hb.get("pid")): return False
    st=dc.read_json(SAC_OPS_STATE,{}) or {}
    if st.get("pipeline_done"): return False
    for j in (st.get("jobs") or {}).values():
        if j.get("status") in ("pending","retry","yielded"): return True
    return False

def init_state():
    st=dc.read_json(STATE_PATH,None)
    if isinstance(st,dict) and isinstance(st.get("jobs"),dict):
        for jid,j in st["jobs"].items():
            if (Path(j["run_dir"])/"DONE").exists() and j.get("status")!="completed":
                j["status"]="completed"; j["completed_at"]=j.get("completed_at") or now(); j["pid"]=None; j["gpu"]=None
        return st
    st={"experiment":dc.EXP,"time":now(),"started":now(),"jobs":{},"events":[],"pipeline_done":False,"stages":{a:"pending_train" for a in ALGOS}}
    for a in ALGOS:
        cfg=dc.CONFIG["algorithms"][a]
        jid=f"train_{a}"
        st["jobs"][jid]={"job_id":f"K12EB6_train_{a}","algorithm":a,"label":dc.LABELS[a],"kind":"train",
            "run_dir":str(cfg["run_dir"]),"episodes":int(cfg["episodes"]),"start_episode":int(cfg.get("start_episode",0)),
            "log_path":str(dc.SERVER_LOG/f"train_{a}.log"),"status":"pending","pid":None,"gpu":None,"device":None,
            "attempts":0,"resume_count":0,"yield_count":0,"started":None,"started_epoch":None,"completed_at":None,
            "last_update":now(),"last_error":None,"progress":{}}
        if (Path(cfg["run_dir"])/"DONE").exists(): st["jobs"][jid]["status"]="completed"
    return st

def add_event(st,msg):
    st.setdefault("events",[]).append({"time":now(),"msg":msg}); st["events"]=st["events"][-1500:]; log(msg)

def algo_jobs(st,algo):
    return [j for j in st["jobs"].values() if j.get("algorithm")==algo]

def job_progress(job):
    rd=Path(job["run_dir"]); out={}
    if job["kind"]=="train":
        done_p=rd/"DONE"; yp=rd/"yield_state.json"
        if done_p.exists():
            d=dc.read_json(done_p,{}) or {}; out["done_file"]=d; out["episode"]=int(d.get("episode",0) or 0); out["updates"]=int(d.get("updates",0) or 0)
            out["global_step"]=int(d.get("global_step",0) or 0)
        if yp.exists():
            y=dc.read_json(yp,{}) or {}; out["yield_state"]=y
            if y.get("episode") is not None: out["episode"]=int(y["episode"])
        row=read_tail_jsonl(rd/"history.jsonl")
        if row:
            out["episode_latest"]=int(row.get("episode",0) or 0)
            if out.get("episode") is None or out["episode_latest"]>int(out.get("episode",0)): out["episode"]=out["episode_latest"]
            if row.get("updates") is not None: out["updates"]=int(row["updates"])
            if row.get("global_step") is not None: out["global_step"]=int(row["global_step"])
            out["last_history_time"]=row.get("time") or row.get("timestamp")
            out["last_episode_reward"]=row.get("episode_reward")
            out["last_success"]=row.get("success")
            out["last_avg_single_step_latency_ms"]=row.get("avg_single_step_latency_ms")
            out["cumulative_elapsed_sec"]=row.get("cumulative_elapsed_sec")
        start_ep=int(job.get("start_episode",0))
        if job.get("started_epoch") and out.get("episode") is not None:
            el=max(time.time()-float(job["started_epoch"]),1.0)
            out["avg_ep_per_min"]=float(max(0,int(out["episode"])-start_ep))/el*60.0
    else:
        stp=rd/"state.json"; comp=rd/"complete.json"
        if stp.exists():
            s=dc.read_json(stp,{}) or {}; out["completed_tasks"]=int(s.get("completed_tasks",0)); out["last_update_time"]=s.get("last_update_time")
            out["last_completed_task_id"]=s.get("last_completed_task_id"); out["done"]=bool(s.get("done"))
        if comp.exists():
            c=dc.read_json(comp,{}) or {}; out["complete"]=c; out["completed_tasks"]=int(c.get("n_rows",out.get("completed_tasks",0)) or 0)
            out["metrics"]=c.get("metrics") or {}
        if job.get("started_epoch") and out.get("completed_tasks") is not None:
            el=max(time.time()-float(job["started_epoch"]),1.0)
            out["tasks_per_min"]=float(out["completed_tasks"])/el*60.0
    return out

def choose_launch(st,gpus):
    fhist=st.get("gpu_free_history",{}) or {}; nowt=time.time()
    running=[j for j in st["jobs"].values() if j.get("status")=="running" and pid_alive(j.get("pid"))]
    if len(running)>=MAX_WORKERS: return None
    own=Counter(int(j["gpu"]) for j in running if j.get("gpu") is not None)
    loading=Counter()
    for j in running:
        if j.get("gpu") is not None and j.get("started_epoch") and (nowt-float(j["started_epoch"]))<START_RESERVE: loading[int(j["gpu"])]+=1
    pend=[j for j in st["jobs"].values() if j.get("status") in ("pending","yielded","retry") and nowt>=float(j.get("not_before_epoch",0) or 0)]
    if not pend: return None
    # priority: train ddqn, train dqn, then dev/val jobs sorted by algo priority and episode
    def prio(j):
        kind=j["kind"]; a=0 if j["algorithm"]=="ddqn_branch" else 1
        if kind=="train": return (0,a,0)
        if kind=="dev300": return (1,a,int(j.get("episode") or 0))
        return (2,a,int(j.get("episode") or 0))
    pend.sort(key=prio); job=pend[0]
    need=PRELAUNCH
    sac_pend=sac6000_pending_active()
    if sac_pend and need<GUARD: need=GUARD
    st["sac6000_pending_at_check"]=sac_pend; st["prelaunch_required_now"]=need
    cands=[]
    for g in gpus:
        gi=int(g["index"])
        if own.get(gi,0)>=MAX_PER_GPU: continue
        cur=float(g.get("memory_free_mib",0)); hg=fhist.get(str(gi),[]) or []
        sf=min(float(x) for x in hg[-SUST:]) if len(hg)>=SUST else (min([float(x) for x in hg]+[cur]) if hg else cur)
        eff=sf-float(loading.get(gi,0)*EST)
        if eff<need: continue
        cands.append((own.get(gi,0),-eff,float(g.get("utilization_pct",0)),gi,g))
    if not cands: return None
    cands.sort(key=lambda x:(x[0],x[1],x[2],x[3]))
    return job,cands[0][3],need

def archive_partial(rd,job):
    tag=f".failed_partial_attempt{job.get('attempts',0)}_{int(time.time())}"
    for fn in ("history.jsonl","steps.jsonl.gz","updates.jsonl.gz","offline_states.jsonl","effective_config.json","fresh_origin.json","resume_origin.json","resume_load_report.json","yield_state.json"):
        src=rd/fn
        if src.exists():
            try: os.replace(src,rd/(fn+tag))
            except Exception: pass
    log(f"ARCHIVED_PARTIAL {job['job_id']} tag={tag}")

def launch_job(st,job,device,need):
    aid=job["algorithm"]; rd=Path(job["run_dir"]); rd.mkdir(parents=True,exist_ok=True)
    logp=Path(job["log_path"]); logp.parent.mkdir(parents=True,exist_ok=True)
    resumed=False; resume_from=None; env=os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True"); env.setdefault("S17C_THREADS","4")
    if job["kind"]=="train":
        last_pt=rd/"last.pt"; hist=rd/"history.jsonl"
        if last_pt.exists() and hist.exists():
            resumed=True; resume_from=str(last_pt)
        else:
            if aid=="ddqn_branch":
                if hist.exists() or (rd/"steps.jsonl.gz").exists() or (rd/"updates.jsonl.gz").exists(): archive_partial(rd,job)
                resume_from=str(dc.CONFIG["algorithms"][aid]["source_checkpoint"])
            else:
                if hist.exists() or (rd/"steps.jsonl.gz").exists() or (rd/"updates.jsonl.gz").exists() or (rd/"last.pt").exists():
                    archive_partial(rd,job)
                resume_from=None
        cmd=[dc.REPO_PY,"-I",str(HERE/"j_train.py"),"--algorithm",aid,"--episodes","6000","--seed","42",
             "--device",f"cuda:{int(device)}","--out",str(rd),"--save-every","100"]
        if resume_from: cmd+=["--resume",resume_from]
        try:
            yf=dc.OPS/f"YIELD_{aid}"
            if yf.exists(): yf.unlink()
        except Exception: pass
    elif job["kind"]=="dev300":
        cmd=[dc.REPO_PY,"-I",str(HERE/"s_eval_worker.py"),"--split","dev300","--algorithm",aid,
             "--episode",str(int(job["episode"])),"--device",f"cuda:{int(device)}","--out",str(rd),"--seed","42","--threads","4"]
    else:
        cmd=[dc.REPO_PY,"-I",str(HERE/"s_eval_worker.py"),"--split","val_seen","--algorithm",aid,
             "--episode",str(int(job["episode"])),"--device",f"cuda:{int(device)}","--out",str(rd),"--seed","42","--threads","4"]
    job["attempts"]=int(job.get("attempts",0))+1
    if resumed: job["resume_count"]=int(job.get("resume_count",0))+1
    f=open(logp,"ab")
    p=subprocess.Popen(cmd,cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True)
    f.close()
    job.update({"pid":p.pid,"gpu":int(device),"device":f"cuda:{int(device)}","status":"running","started":now(),
                "started_epoch":time.time(),"last_update":now(),"last_error":None,"cmd":cmd,"last_resume_from":resume_from,
                "prelaunch_required_mib_at_launch":need})
    add_event(st,f"LAUNCH {job['job_id']} pid={p.pid} gpu={device} kind={job['kind']} algo={aid} ep={job.get('episode')} attempt={job['attempts']} resumed={resumed} need_free>={need:.0f}MiB out={rd}")
    return p

def handle_exit(st,job,code,logp):
    job["pid"]=None; job["gpu"]=None; job["last_update"]=now()
    if code==77:
        job["status"]="yielded"; job["yield_count"]=int(job.get("yield_count",0))+1; job["yielded_at"]=now(); job["last_error"]=None
        job["not_before_epoch"]=time.time()+COOLDOWN
        try:
            yf=dc.OPS/f"YIELD_{job['algorithm']}"
            if yf.exists(): yf.unlink()
        except Exception: pass
        add_event(st,f"YIELDED {job['job_id']} code=77 at episode boundary; last.pt saved")
        return
    rd=Path(job["run_dir"]); DONE=rd/"DONE"
    if DONE.exists():
        d=dc.read_json(DONE,{}) or {}
        job["status"]="completed"; job["completed_at"]=now(); job["last_error"]=None
        job["episode"]=d.get("episode"); job["updates"]=d.get("updates")
        add_event(st,f"JOB_COMPLETED {job['job_id']} episode={d.get('episode')} updates={d.get('updates')} gpu={job.get('gpu')}")
        return
    job["status"]="retry"; job["failed_at"]=now()
    job["last_error"]=f"exit_code={code}; tail={tail_log(logp,8)[-600:]}"
    add_event(st,f"JOB_FAILED_RETRY {job['job_id']} code={code} attempt={job['attempts']} err={job['last_error'][:200]}")
    resume_desc="resume from last.pt / full-state checkpoint" if job["kind"]=="train" else "resume from journal/state (completed tasks never repeated)"
    append_recovery(f"## {now()} — Auto recovery: {job['job_id']} exited abnormally (attempt {job['attempts']})\n\n"
                    f"- Exit code: {code}\n- Kind: {job['kind']}\n- Algorithm: {job['algorithm']}\n- Run dir: `{job['run_dir']}`\n- Log: `{job['log_path']}`\n"
                    f"- Error tail: `{job['last_error'][:350]}`\n- Action: scheduler will {resume_desc}; no hyperparameter/reward/network/checkpoint changes.\n")

def update_algo_pipelines(st):
    for a in ALGOS:
        jobs=algo_jobs(st,a)
        train=[j for j in jobs if j["kind"]=="train"]
        if not train or train[0].get("status")!="completed": continue
        dev=[j for j in jobs if j["kind"]=="dev300"]
        if not dev:
            # create dev300 jobs
            for ep in dc.EPS:
                jid=f"dev300_{a}_ep{ep}"; outdir=dc.server_job_dir("dev300",a,ep)
                st["jobs"][jid]={"job_id":f"K12EB6_dev300_{a}_ep{ep}","algorithm":a,"label":dc.LABELS[a],"kind":"dev300",
                    "episode":int(ep),"run_dir":str(outdir),"log_path":str(dc.SERVER_LOG/f"dev300_{a}_ep{ep}.log"),
                    "status":"pending","pid":None,"gpu":None,"device":None,"attempts":0,"yield_count":0,
                    "started":None,"started_epoch":None,"completed_at":None,"last_update":now(),"last_error":None,"progress":{}}
                if (outdir/"DONE").exists(): st["jobs"][jid]["status"]="completed"
            add_event(st,f"STAGE {a} dev300 jobs created for checkpoints "+",".join(str(e) for e in dc.EPS))
            if st.get("stages",{}).get(a)=="pending_train": st.setdefault("stages",{})[a]="dev300"
        else:
            sel_file=dc.DEV/f"c1_selected_{a}.json"
            sel=dc.read_json(sel_file,{}) or {}
            if dev and all(j.get("status")=="completed" for j in dev) and not sel.get("ready"):
                try:
                    r=subprocess.run([dc.REPO_PY,"-I",str(HERE/"s_select.py"),"--algorithm",a],capture_output=True,text=True,timeout=600)
                    log(f"SELECT_RUN {a} rc={r.returncode} out={r.stdout[-500:]} err={r.stderr[-300:]}")
                    if r.returncode==0:
                        add_event(st,f"C1 selection completed for {a}")
                    else:
                        add_event(st,f"C1 selection failed for {a} rc={r.returncode}; will retry")
                except Exception as e:
                    add_event(st,f"C1 selection exception {a} {type(e).__name__}: {e}")
            if sel.get("ready") and sel.get("selected_episode"):
                ep=int(sel["selected_episode"]); jid=f"val_seen_{a}_ep{ep}"
                if jid not in st["jobs"]:
                    outdir=dc.server_job_dir("val_seen",a,ep)
                    st["jobs"][jid]={"job_id":f"K12EB6_val_seen_{a}_ep{ep}","algorithm":a,"label":dc.LABELS[a],"kind":"val_seen",
                        "episode":ep,"run_dir":str(outdir),"log_path":str(dc.SERVER_LOG/f"val_seen_{a}.log"),
                        "status":"pending","pid":None,"gpu":None,"device":None,"attempts":0,"yield_count":0,
                        "started":None,"started_epoch":None,"completed_at":None,"last_update":now(),"last_error":None,"progress":{}}
                    if (outdir/"DONE").exists(): st["jobs"][jid]["status"]="completed"
                    add_event(st,f"STAGE {a} val_seen job created ep={ep} single unsharded 2498 tasks out={outdir}")
                    st.setdefault("stages",{})[a]="val_seen"
                else:
                    st["jobs"][jid]["episode"]=ep
    done_all=True
    for a in ALGOS:
        vj=[j for j in algo_jobs(st,a) if j["kind"]=="val_seen"]
        if not (vj and all(j.get("status")=="completed" for j in vj)): done_all=False
        else: st.setdefault("stages",{})[a]="completed"
    return done_all

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=INTERVAL); ap.add_argument("--once",action="store_true"); ap.add_argument("--max-attempts",type=int,default=20)
    args=ap.parse_args(); dc.ensure_dirs()
    for p in (dc.OPS,dc.SERVER_LOG,dc.SERVER_ROOT/"runs",dc.SERVER_ROOT/"dev300",dc.SERVER_ROOT/"val_seen"): p.mkdir(parents=True,exist_ok=True)
    lockf=open(LOCK_PATH,"w")
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except Exception: print("another s_ops holds lock",flush=True); return 2
    st=init_state(); st["pid"]=os.getpid(); st["interval"]=args.interval
    procs={}
    def wb(): dc.write_json_atomic(HEARTBEAT,{"time":now(),"pid":os.getpid(),"timestamp":time.time()})
    wb(); log(f"OPS_START pid={os.getpid()} interval={args.interval} exp={dc.EXP} algos={ALGOS} est={EST} prelaunch={PRELAUNCH} sac_guard={GUARD}")
    while True:
        try:
            st["time"]=now(); st["pid"]=os.getpid(); gpus=dc.get_gpu_snapshot(); st["gpus"]=gpus
            fh=st.setdefault("gpu_free_history",{})
            for g in gpus:
                arr=fh.setdefault(str(int(g["index"])),[]); arr.append(round(float(g.get("memory_free_mib",0)),1)); fh[str(int(g["index"]))]=arr[-6:]
            em_free=float(SCHED.get("emergency_free_mib",1800)); em_rec=float(SCHED.get("emergency_recover_free_mib",3500))
            gfree={int(g["index"]):float(g.get("memory_free_mib",0)) for g in gpus}
            for j in st["jobs"].values():
                if j.get("status")=="running" and j.get("kind")=="train" and j.get("gpu") is not None and pid_alive(j.get("pid")):
                    aid=j["algorithm"]; fr=gfree.get(int(j["gpu"]),0.0); yf=dc.OPS/f"YIELD_{aid}"
                    if fr<em_free and not yf.exists():
                        dc.write_text_atomic(yf,json.dumps({"time":now(),"reason":f"GPU{j['gpu']} free {fr:.0f}MiB < {em_free:.0f}MiB"},ensure_ascii=False)+"\n")
                        add_event(st,f"EMERGENCY_YIELD_SIGNAL {aid} gpu={j['gpu']} free={fr:.0f}MiB pid={j.get('pid')}")
                    elif yf.exists() and fr>=em_rec and j.get("status")=="running":
                        try: yf.unlink(); add_event(st,f"EMERGENCY_YIELD_CLEAR {aid} gpu={j['gpu']} free={fr:.0f}MiB")
                        except Exception: pass
            for jid,j in list(st["jobs"].items()):
                if j.get("status")=="running":
                    p=procs.get(j.get("job_id")) or procs.get(jid); logp=Path(j.get("log_path",""))
                    if p is not None:
                        rc=p.poll()
                        if rc is not None:
                            procs.pop(j.get("job_id"),None); procs.pop(jid,None); handle_exit(st,j,rc,logp)
                    else:
                        if not pid_alive(j.get("pid")):
                            rd=Path(j["run_dir"])
                            if (rd/"DONE").exists(): handle_exit(st,j,0,logp)
                            elif (rd/"yield_state.json").exists() and j.get("kind")=="train" and (dc.OPS/f"YIELD_{j['algorithm']}").exists(): handle_exit(st,j,77,logp)
                            else: handle_exit(st,j,-9,logp)
                if j.get("status")=="retry" and int(j.get("attempts",0))>=args.max_attempts:
                    j["status"]="failed"
                j["progress"]=job_progress(j)
                if j["progress"].get("episode") is not None: j["episode"]=j["progress"]["episode"]
                if j["progress"].get("updates") is not None: j["updates"]=j["progress"]["updates"]
            done_all=update_algo_pipelines(st)
            if pretrain_ok():
                for jid,j in st["jobs"].items():
                    if j.get("status") in ("yielded","retry") and time.time()>=float(j.get("not_before_epoch",0) or 0):
                        j["status"]="pending"
                while True:
                    running_n=sum(1 for j in st["jobs"].values() if j.get("status")=="running" and pid_alive(j.get("pid")))
                    if running_n>=MAX_WORKERS: break
                    sel=choose_launch(st,gpus)
                    if sel is None: break
                    job,dev,need=sel; p=launch_job(st,job,dev,need); procs[job["job_id"]]=p
            else:
                st["pretrain_gate_passed"]=False
            if done_all and not st.get("pipeline_done"):
                st["pipeline_done"]=True; st["pipeline_done_time"]=now()
                dc.write_json_atomic(dc.OPS/"PIPELINE_DONE.json",{"time":now(),"experiment":dc.EXP,"stage":"all_training_dev300_val_seen_completed",
                    "jobs":{k:{"status":v.get("status"),"kind":v.get("kind"),"algorithm":v.get("algorithm"),"episode":v.get("episode"),"updates":v.get("updates"),"run_dir":v.get("run_dir")} for k,v in st["jobs"].items()}})
                add_event(st,"PIPELINE_DONE both DDQN-Branch and DQN-Branch training+Dev300+C1+Val-Seen completed; reporting steps remain")
            st["pipeline_done"]=bool(done_all) or bool(st.get("pipeline_done"))
            dc.write_json_atomic(STATE_PATH,st); wb()
            if args.once: break
            time.sleep(max(1.0,args.interval))
        except Exception as e:
            log(f"OPS_LOOP_ERROR {type(e).__name__}: {e}")
            try: dc.write_json_atomic(STATE_PATH,st); wb()
            except Exception: pass
            if args.once: raise
            time.sleep(min(max(args.interval,5.0),30.0))
    return 0
if __name__=="__main__": sys.exit(main())
