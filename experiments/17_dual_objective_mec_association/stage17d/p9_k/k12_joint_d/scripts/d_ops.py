#!/usr/bin/env python3
"""K12-Joint-D GPU memory-aware scheduler: 18 Dev-300 checkpoint workers + per-algorithm C1 selection + Val-Seen workers.
Runs detached in tmux; persists state; strict no-sharding (one worker process per checkpoint/Val run); resumes partial jobs from validated journal."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, signal
from pathlib import Path
from datetime import datetime
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc
PYEXE="/home/zhangty/envs/citynav-mec/bin/python"
OPS_DIR=dc.SERVER_ROOT/"ops"; LOG_DIR=dc.SERVER_LOG
STATE_PATH=OPS_DIR/"ops_state.json"; HEARTBEAT=OPS_DIR/"heartbeat.json"; STOP=OPS_DIR/"STOP_OPS"; DONE_P=OPS_DIR/"PIPELINE_DONE.json"
ALGO_GPU={"ppo":0,"ddpg":1,"td3":2}
def log(msg):
    line=f"{dc.now_bjt()} {msg}\n"
    try:
        LOG_DIR.mkdir(parents=True,exist_ok=True)
        with open(LOG_DIR/"ops.log","a",encoding="utf-8") as f: f.write(line)
    except Exception: pass
    print(line,end="",flush=True)
def pid_alive(pid):
    if not pid: return False
    try:
        return Path(f"/proc/{int(pid)}").exists()
    except Exception: return False
def proc_cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00",b" ").decode("utf-8","replace")
    except Exception: return ""
def worker_alive(job):
    pid=job.get("pid")
    if not pid or not pid_alive(pid): return False
    cmd=proc_cmdline(pid)
    return ("d_eval_worker.py" in cmd and str(job["out_dir"]) in cmd and job["algorithm"] in cmd and f"ep{job['episode']}" not in "" ) or ("d_eval_worker.py" in cmd and str(job["out_dir"]) in cmd)
def gpu_snapshot(): return dc.get_gpu_snapshot()
def init_state(args):
    st={"time":dc.now_bjt(),"pid":os.getpid(),"interval":args.interval,"started":dc.now_bjt(),"jobs":{},"selected":{},"pipeline_done":False,"events":[]}
    order=[]
    # interleave algorithms per episode wave for fairness: ppo,ddpg,td3 for each ep
    for ep in dc.EPS:
        for a in dc.ALGOS: order.append((a,ep))
    for a,ep in order:
        jid=f"K12D_dev300_{a}_ep{ep}"
        ckp=dc.ckpt_path(a,ep); csha=dc.sha256_file(ckp) if ckp.exists() else None
        st["jobs"][jid]={"job_id":jid,"kind":"dev300","split":"dev300","algorithm":a,"episode":int(ep),"out_dir":str(dc.server_job_dir("dev300",a,ep)),
                         "checkpoint_sha256":csha,"log_path":str(LOG_DIR/f"worker_{jid}.log"),"status":"pending","pid":None,"gpu":None,"attempts":0,"started":None,"completed_at":None,
                         "n_tasks":300,"last_update":None,"last_error":None,"selection_report":None}
    return st
def load_state(args):
    st=dc.read_json(STATE_PATH,{}) or {}
    if not st or "jobs" not in st:
        st=init_state(args); st["order"]=[f"K12D_dev300_{a}_ep{ep}" for ep in dc.EPS for a in dc.ALGOS]
    if "order" not in st: st["order"]=list(st["jobs"].keys())
    return st
def save_state(st):
    st["time"]=dc.now_bjt(); st["pid"]=os.getpid()
    dc.write_json_atomic(STATE_PATH,st)
    dc.write_json_atomic(OPS_DIR/"heartbeat.json",{"time":dc.now_bjt(),"pid":os.getpid(),"timestamp":time.time()})
def add_event(st,msg):
    ev={"time":dc.now_bjt(),"msg":msg}; st.setdefault("events",[]).append(ev); st["events"]=st["events"][-200:]; log(msg)
def job_tasks_done(job):
    if job["status"]=="completed": return int(job["n_tasks"])
    sp=Path(job["out_dir"])/"state.json"
    s=dc.read_json(sp,{}) or {}
    try: return int(s.get("completed_tasks",0))
    except Exception: return 0
def check_completion(job):
    out=Path(job["out_dir"]); done=(out/"DONE").exists(); comp=dc.read_json(out/"complete.json",{}) or {}
    expected=int(dc.CONFIG["task_manifests"][job["split"]]["n"])
    if done and comp.get("audit_pass") and int(comp.get("n_rows",0))==expected and comp.get("checkpoint_sha256")==job.get("checkpoint_sha256"):
        return True,comp
    return False,comp
def launch_worker(st,job,gpu,attempts):
    out=Path(job["out_dir"]); out.mkdir(parents=True,exist_ok=True)
    logp=Path(job["log_path"]); logp.parent.mkdir(parents=True,exist_ok=True)
    cmd=[PYEXE,"-I",str(dc.HERE/"d_eval_worker.py"),"--split",job["split"],"--algorithm",job["algorithm"],"--episode",str(job["episode"]),
         "--device",f"cuda:{gpu}","--out",str(out),"--seed","42","--threads","4"]
    lf=open(logp,"a",encoding="utf-8")
    lf.write(f"\n=== LAUNCH {dc.now_bjt()} attempt={attempts} gpu={gpu} cmd={' '.join(cmd)} ===\n"); lf.flush()
    proc=subprocess.Popen(cmd,cwd=str(dc.ROOT),stdout=lf,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
    lf.close()
    job["pid"]=proc.pid; job["gpu"]=int(gpu); job["attempts"]=int(attempts); job["started"]=dc.now_bjt(); job["started_epoch"]=time.time(); job["status"]="running"; job["last_update"]=dc.now_bjt(); job["last_error"]=None
    cmdline=proc_cmdline(proc.pid); log(f"LAUNCH {job['job_id']} pid={proc.pid} gpu={gpu} attempt={attempts} out={out}")
    return proc
def choose_gpu(st,job):
    gpus=gpu_snapshot()
    if not gpus: return None
    sched=dc.CONFIG["evaluation"]["scheduler"]
    max_per_gpu=int(sched.get("max_per_gpu",2)); max_total=int(sched.get("max_workers",6)); min_free=float(sched.get("min_free_mib",13000)); est_mib=float(sched.get("worker_memory_estimate_mib",8500)); startup_s=float(sched.get("startup_reserve_seconds",75))
    # count own running jobs on each gpu and check total
    running=[j for j in st["jobs"].values() if j.get("status")=="running" and worker_alive(j)]
    if len(running)>=max_total: return None
    own={i:0 for i in range(8)}; loading={i:0.0 for i in range(8)}; now=time.time()
    for j in running:
        g=j.get("gpu")
        if g is not None:
            gi=int(g); own[gi]=own.get(gi,0)+1
            # reserve memory for workers launched within startup window (memory may not yet appear in nvidia-smi snapshot)
            try:
                stt=j.get("started_epoch") or 0.0
            except Exception: stt=0.0
            if stt and now-float(stt)<startup_s: loading[gi]=loading.get(gi,0.0)+est_mib
    allowed=set(int(x) for x in dc.CONFIG["evaluation"]["gpu_planned"])
    cands=[]
    for g in gpus:
        gi=int(g["index"])
        if gi not in allowed: continue
        if own.get(gi,0)>=max_per_gpu: continue
        free=float(g.get("memory_free_mib",0))-loading.get(gi,0.0)
        if free<min_free: continue
        # prefer preferred GPU for Val if it is not more loaded; otherwise least own then most free then lowest util
        pref=(job["kind"]=="val_seen" and gi==ALGO_GPU.get(job["algorithm"]))
        cands.append((own.get(gi,0), 0 if pref else 1, -free, float(g.get("utilization_pct",0)), gi, g))
    if not cands: return None
    cands.sort(key=lambda x:(x[0],x[1],x[2],x[3]))
    return cands[0][4]
def run_selection(st,algo):
    selp=dc.DEV/"selected_checkpoints.json"; allsel=dc.read_json(selp,{}) or {}
    r=allsel.get(algo,{})
    if not r.get("ready"):
        env=os.environ.copy(); env["PYTHONPATH"]=str(dc.HERE)+os.pathsep+env.get("PYTHONPATH","")
        cp=subprocess.run([PYEXE,"-I",str(dc.HERE/"d_select.py"),"--algorithm",algo],cwd=str(dc.ROOT),capture_output=True,text=True,timeout=120)
        log(f"SELECTION_RUN {algo} rc={cp.returncode} out={ (cp.stdout or '')[-300:]} err={(cp.stderr or '')[-300:]}")
        allsel=dc.read_json(selp,{}) or {}; r=allsel.get(algo,{})
    if r.get("ready"):
        st["selected"][algo]={"selected_episode":int(r["selected_episode"]),"selected_checkpoint_sha256":r["selected_checkpoint_sha256"],
                              "dev300_c1_score":r["selected_metrics"]["dev300_c1_score"],"sr":r["selected_metrics"]["sr"],"latency":r["selected_metrics"]["success_avg_single_step_latency_ms"],"sle":r["selected_metrics"].get("sle"),"time":dc.now_bjt()}
        return int(r["selected_episode"])
    return None
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=10.0); args=ap.parse_args()
    dc.ensure_dirs(); OPS_DIR.mkdir(parents=True,exist_ok=True); LOG_DIR.mkdir(parents=True,exist_ok=True)
    if STOP.exists() and not DONE_P.exists():
        log("STOP_OPS present; refusing start"); return 3
    # single scheduler lock
    import fcntl
    lockf=open(OPS_DIR/"ops.lock","w")
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        log("ANOTHER OPS HOLDS LOCK"); return 3
    st=load_state(args); log(f"OPS_START pid={os.getpid()} interval={args.interval} jobs={len(st['jobs'])}")
    last_state_write=0
    while True:
        if DONE_P.exists():
            log("PIPELINE_DONE already present; exiting"); break
        changed=False
        # 1) update statuses for running jobs
        for jid,job in st["jobs"].items():
            if job["status"]=="completed": continue
            if job["status"]=="running":
                done,comp=check_completion(job)
                if done:
                    job["status"]="completed"; job["completed_at"]=dc.now_bjt(); job["pid"]=None; job["gpu"]=None
                    job["completed_tasks"]=int(comp.get("n_rows",0)); job["last_update"]=dc.now_bjt()
                    add_event(st,f"JOB_COMPLETED {jid} n={comp.get('n_rows')} metrics={json.dumps({k:comp.get('metrics',{}).get(k) for k in ['avg_reward','sr','success_avg_single_step_latency_ms','sle']})}"); changed=True; continue
                if not worker_alive(job):
                    # process ended without valid DONE
                    err=f"worker_exited_without_DONE rc_unknown"
                    job["last_error"]=err; job["pid"]=None; job["gpu"]=None; job["status"]="pending"; job["last_update"]=dc.now_bjt()
                    add_event(st,f"JOB_RESTART_PENDING {jid} attempt={job.get('attempts')} err={err}"); changed=True
            if job["status"]=="pending" and job.get("attempts",0)>=6 and job.get("last_error"):
                job["status"]="failed"
        # 2) selection + create Val-Seen jobs when algorithm's 6 Dev-300 complete
        for algo in dc.ALGOS:
            dev_jobs=[j for j in st["jobs"].values() if j["kind"]=="dev300" and j["algorithm"]==algo]
            if len(dev_jobs)==6 and all(j["status"]=="completed" for j in dev_jobs):
                if algo not in st["selected"] or not st["selected"].get(algo):
                    ep=run_selection(st,algo)
                    if ep is not None:
                        add_event(st,f"C1_SELECTED {algo} ep={ep} sha={st['selected'][algo]['selected_checkpoint_sha256']}")
                        changed=True
                if st["selected"].get(algo):
                    ep=int(st["selected"][algo]["selected_episode"])
                    vid=f"K12D_val_seen_{algo}_ep{ep}"
                    if vid not in st["jobs"]:
                        out=dc.server_job_dir("val_seen",algo,ep)
                        st["jobs"][vid]={"job_id":vid,"kind":"val_seen","split":"val_seen","algorithm":algo,"episode":ep,"out_dir":str(out),
                                         "checkpoint_sha256":st["selected"][algo]["selected_checkpoint_sha256"],"log_path":str(LOG_DIR/f"worker_{vid}.log"),
                                         "status":"pending","pid":None,"gpu":None,"attempts":0,"started":None,"completed_at":None,"n_tasks":2498,"last_update":None,"last_error":None}
                        st["order"].append(vid); changed=True
                        add_event(st,f"VAL_JOB_ADDED {vid}")
        # 3) launch pending jobs: val priority, then dev in order
        pending_val=[jid for jid,j in st["jobs"].items() if j["kind"]=="val_seen" and j["status"]=="pending"]
        pending_dev=[jid for jid in st.get("order",[]) if jid in st["jobs"] and st["jobs"][jid]["kind"]=="dev300" and st["jobs"][jid]["status"]=="pending"]
        # preserve fairness order: dev order interleaved; val first
        for jid in pending_val+pending_dev:
            job=st["jobs"][jid]
            if job.get("attempts",0)>=6: continue
            gpu=choose_gpu(st,job)
            if gpu is None: continue
            # refresh worker_alive counts after each launch through st running statuses
            try:
                att=int(job.get("attempts",0))+1
                launch_worker(st,job,gpu,att)
            except Exception as e:
                job["last_error"]=str(e); add_event(st,f"LAUNCH_FAILED {jid} {type(e).__name__}: {e}"); continue
            # determine attempt count: if previous attempts >0, launch with previous+1? We set attempts=1 here; fix below
            changed=True
        # 4) update tasks/running progress from worker state files
        for jid,job in st["jobs"].items():
            if job["status"]=="running":
                sp=Path(job["out_dir"])/"state.json"; s=dc.read_json(sp,{}) or {}
                if s: job["last_update"]=s.get("updated_at") or job["last_update"]; job["completed_tasks"]=int(s.get("completed_tasks",job.get("completed_tasks",0)))
                job["device"]=s.get("device") if s else job.get("device")
        # 5) pipeline done check
        dev_done=sum(1 for j in st["jobs"].values() if j["kind"]=="dev300" and j["status"]=="completed")
        val_done=sum(1 for j in st["jobs"].values() if j["kind"]=="val_seen" and j["status"]=="completed")
        all_dev=dev_done==18; all_val=val_done==3
        st["progress"]={"dev300_completed_jobs":dev_done,"dev300_total_jobs":18,"val_seen_completed_jobs":val_done,"val_seen_total_jobs":3,
                        "dev300_tasks_completed":sum(job_tasks_done(j) for j in st["jobs"].values() if j["kind"]=="dev300"),
                        "val_seen_tasks_completed":sum(job_tasks_done(j) for j in st["jobs"].values() if j["kind"]=="val_seen"),
                        "dev300_tasks_total":5400,"val_seen_tasks_total":7494,"total_tasks_completed":sum(job_tasks_done(j) for j in st["jobs"].values()),
                        "total_tasks":12894,"n_running":sum(1 for j in st["jobs"].values() if j["status"]=="running"),"n_failed":sum(1 for j in st["jobs"].values() if j["status"]=="failed")}
        save_state(st)
        if all_dev and all_val:
            pd={"time":dc.now_bjt(),"all_done":True,"dev300_completed":dev_done,"val_seen_completed":val_done,"selected":st["selected"],"progress":st["progress"]}
            dc.write_json_atomic(DONE_P,pd); log("PIPELINE_DONE written"); break
        time.sleep(args.interval)
    return 0
if __name__=="__main__": sys.exit(main())
