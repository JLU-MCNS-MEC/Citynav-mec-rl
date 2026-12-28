#!/usr/bin/env python3
"""Independent dynamic 3-GPU scheduler for K11-A-TD3-SAC-Hyperparam.
Never kills/modifies other users' or other experiments' processes. Only launches/adopts own four tasks.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc

CFG=hc.CONFIG; SCHED=CFG["gpu_scheduler"]
STATE_P=hc.OPS/"state.json"; LOCK_P=hc.OPS/"ops.lock"; PID_P=hc.OPS/"ops.pid"
HB_P=hc.OPS/"heartbeat.json"; LOG_P=hc.SERVER_LOG/"ops.log"
REC_P=hc.SERVER_LOG/"RECOVERY_LOG.md"

def log(msg):
    line=f"{hc.now_bjt()} {msg}"
    try:
        hc.SERVER_LOG.mkdir(parents=True,exist_ok=True)
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def rec(msg):
    try:
        hc.SERVER_LOG.mkdir(parents=True,exist_ok=True)
        with open(REC_P,"a",encoding="utf-8") as f: f.write(f"- {hc.now_bjt()} {msg}\n")
    except Exception: pass

def cmd_for(tid, resume_path=None):
    t=hc.TASK_BY_ID[tid]; rd=Path(t["run_dir"]); out=str(rd)
    if t["algorithm"]=="td3":
        cmd=[hc.PY,"-I",str(hc.ROOT/"scripts/hp_td3_train.py"),
             "--variant","K11-A","--algorithm","td3","--hidden-dims","256,256,256",
             "--task-name",t["task_name"],"--episodes",str(t["episodes"]),"--seed",str(t["seed"]),
             "--device","cuda","--out",out,"--save-every",str(hc.CONFIG["common"]["save_every"]),
             "--schedule",str(hc.CONFIG["common"]["schedule"]),
             "--batch",str(t["batch_size"]),"--actor-lr",str(t["actor_lr"]),"--critic-lr",str(t["critic_lr"])]
    else:
        cmd=[hc.PY,"-I",str(hc.ROOT/"scripts/hp_sac_train.py"),
             "--variant","K11-A","--algorithm","sac","--hidden-dims","256,256,256",
             "--task-name",t["task_name"],"--episodes",str(t["episodes"]),"--seed",str(t["seed"]),
             "--device","cuda","--out",out,"--save-every",str(hc.CONFIG["common"]["save_every"]),
             "--schedule",str(hc.CONFIG["common"]["schedule"]),
             "--batch",str(t["batch_size"]),"--sac-eta",str(t["sac_eta"]),"--alpha-max",str(t["sac_alpha_max"])]
    if resume_path: cmd += ["--resume",str(resume_path)]
    return cmd

def latest_checkpoint(rd):
    rd=Path(rd)
    if (rd/"last.pt").exists(): return rd/"last.pt"
    cks=sorted(rd.glob("stage_*.pt"), key=lambda p:int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1)
    return cks[-1] if cks else None

def task_done(tid):
    t=hc.TASK_BY_ID[tid]; rd=Path(t["run_dir"])
    return bool((rd/"DONE").exists() and hc.count_lines(rd/"history.jsonl")>=int(t["episodes"]))

def rows_done(tid):
    t=hc.TASK_BY_ID[tid]; return hc.count_lines(Path(t["run_dir"])/"history.jsonl")

def find_own_procs():
    out={}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid!=os.getuid(): continue
            raw=(p/"cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ")
        except Exception: continue
        if "k11a_td3_sac_hyperparam" in raw and ("scripts/hp_td3_train.py" in raw or "scripts/hp_sac_train.py" in raw):
            for tid,t in hc.TASK_BY_ID.items():
                if t["task_name"] in raw:
                    out.setdefault(tid,[]).append({"pid":int(p.name),"cmdline":raw[:500]})
    return out

def foreign_own_on_gpu(snap):
    out={}
    for a in snap.get("apps",[]):
        if a.get("uid")!=os.getuid(): continue
        gi=a.get("gpu_index")
        cmd=a.get("cmdline") or ""
        if gi is None: continue
        if "k11a_td3_sac_hyperparam" not in cmd and "k11a_" in cmd and "/p9_k/" in cmd:
            out[gi]=out.get(gi,0)+1
    return out

def load_state():
    st=hc.read_json(STATE_P,None) or {}
    st.setdefault("jobs",{}); st.setdefault("events",[])
    for tid in hc.TASK_BY_ID:
        st["jobs"].setdefault(tid,{"id":tid,"status":"pending","pid":None,"gpu":None,"resume_count":0,"launches":0,"errors":[]})
    return st

def save_state(st):
    st["updated_at"]=hc.now_bjt(); st["updated_epoch"]=time.time()
    hc.write_json_atomic(STATE_P,st)
    hc.write_json_atomic(HB_P,{"time":hc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":st.get("status"),"jobs":{k:{"status":v.get("status"),"pid":v.get("pid"),"gpu":v.get("gpu")} for k,v in st["jobs"].items()}})

def sync_recovery_repo():
    try:
        hc.write_text_atomic(hc.ROOT/"RECOVERY_LOG.md",REC_P.read_text(encoding="utf-8"))
    except Exception: pass

def terminate_own_ops():
    return (hc.OPS/"STOP_OPS").exists()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=int,default=int(SCHED.get("check_interval_sec",45))); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    hc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER OPS HOLDS LOCK",flush=True); return 3
    PID_P.write_text(str(os.getpid())+"\n")
    log(f"HP_OPS START pid={os.getpid()} exp={hc.EXP} max_conc={SCHED['max_concurrent']} max_per_gpu={SCHED['max_per_gpu']} first_req={SCHED['first_required_free_mib']} colloc_req={SCHED['collocation_required_free_mib']}")
    st=load_state(); sync_recovery_repo()
    loop=0
    while True:
        try:
            if terminate_own_ops(): log("STOP_OPS detected; exiting"); break
            loop+=1
            st["status"]="running"; st["pid"]=os.getpid(); st["loop"]=loop
            # adopt running own processes & detect done
            procs=find_own_procs()
            snap=hc.gpu_snapshot()
            app_gpu={a.get("pid"):a.get("gpu_index") for a in snap.get("apps",[])}
            active_jobs=0
            for tid in SCHED["priority"]:
                if tid not in hc.TASK_BY_ID: continue
                t=hc.TASK_BY_ID[tid]; j=st["jobs"][tid]
                if task_done(tid):
                    if j.get("status")!="done":
                        j.update({"status":"done","pid":None,"finished_at":hc.now_bjt(),"rows":rows_done(tid)})
                        log(f"DONE {tid} rows={rows_done(tid)}")
                        st["events"].append({"time":hc.now_bjt(),"event":"done","task":tid})
                    continue
                own=procs.get(tid,[])
                if own:
                    pid=own[0]["pid"]
                    # if state has old dead pid, adopt alive pid
                    if j.get("status")!="running" or j.get("pid")!=pid:
                        log(f"ADOPT {tid} pid={pid} gpu={app_gpu.get(pid)}")
                        j.update({"status":"running","pid":pid,"gpu":app_gpu.get(pid,j.get("gpu"))})
                    j["rows"]=rows_done(tid)
                    active_jobs+=1
                else:
                    if j.get("status")=="running":
                        # previous process disappeared without DONE
                        oldpid=j.get("pid"); oldgpu=j.get("gpu")
                        log(f"CRASH_DETECTED {tid} old_pid={oldpid} rows={rows_done(tid)}")
                        j.setdefault("errors",[]).append({"time":hc.now_bjt(),"old_pid":oldpid,"rows":rows_done(tid),"event":"process_exited_without_DONE"})
                        rec(f"{tid} training process pid={oldpid} exited before DONE at rows={rows_done(tid)}; will recover from own latest complete checkpoint; no hyperparameter change")
                        j.update({"status":"failed","pid":None,"last_crash_at":hc.now_bjt()})
                        snap=hc.gpu_snapshot()
                    if j.get("status") in ("pending","failed"):
                        # decide if launchable under resources
                        if active_jobs>=int(SCHED["max_concurrent"]): continue
                        gpu_sel=None; free_sim={g["index"]:(g.get("mem_free_mib") or 0.0) for g in snap.get("gpus",[])}
                        foreign=foreign_own_on_gpu(snap)
                        cnt={}
                        for jj in st["jobs"].values():
                            if jj.get("status")=="running" and jj.get("gpu") is not None:
                                cnt[int(jj["gpu"])]=cnt.get(int(jj["gpu"]),0)+1
                        cands=[]
                        for g in snap.get("gpus",[]):
                            gi=int(g["index"]); c=cnt.get(gi,0); free=free_sim.get(gi,0.0)
                            if c>=int(SCHED["max_per_gpu"]): continue
                            if c==0:
                                need=float(SCHED["first_required_free_mib"])
                                if free>=need: cands.append((1 if foreign.get(gi,0)>0 else 0, c, -free, gi, "first"))
                            else:
                                need=float(SCHED["collocation_required_free_mib"])
                                if free>=need: cands.append((1 if foreign.get(gi,0)>0 else 0, c, -free, gi, "collocation"))
                        if not cands: continue
                        cands.sort(); score,cntsel,negfree,gi,mode=cands[0]
                        # launch (recover from own latest checkpoint if failed/resume exists)
                        rd=Path(t["run_dir"]); ck=latest_checkpoint(rd) if (j.get("status")=="failed" or j.get("resume_count",0)>0) else None
                        resume_path=None
                        if j.get("status")=="failed":
                            if ck and ck.exists(): resume_path=str(ck)
                            else:
                                # no checkpoint: archive partial history/run metadata and restart only if zero history; otherwise log blocked
                                if rows_done(tid)>0:
                                    log(f"NO_CHECKPOINT_BLOCK {tid} rows={rows_done(tid)}; manual check required; will not delete data")
                                    j["error"]="process failed with history rows but no checkpoint; refusing destructive restart"
                                    save_state(st); continue
                        cmd=cmd_for(tid,resume_path)
                        env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=str(gi); env["PYTHONUNBUFFERED"]="1"; env["S17C_THREADS"]="4"
                        log_path=hc.SERVER_LOG/f"{tid}_{t['task_name']}.log"
                        try:
                            lf_out=open(log_path,"a",encoding="utf-8")
                            p=subprocess.Popen(cmd,stdout=lf_out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=str(hc.ROOT),env=env,start_new_session=True)
                            lf_out.close()
                        except Exception as e:
                            log(f"LAUNCH_FAIL {tid}: {type(e).__name__}: {e}")
                            j.setdefault("errors",[]).append({"time":hc.now_bjt(),"launch_error":str(e)})
                            j["status"]="failed"; continue
                        j.update({"status":"running","pid":p.pid,"gpu":gi,"task_name":t["task_name"],"run_dir":str(rd),"log":str(log_path),
                                  "last_launch_at":hc.now_bjt(),"launches":int(j.get("launches",0))+1,
                                  "rows":rows_done(tid),"cmd":cmd})
                        if resume_path:
                            j["resume_count"]=int(j.get("resume_count",0))+1
                            j["last_resume_checkpoint"]=resume_path
                            j["last_resume_from_episode"]=int((hc.read_json(str(rd/"training_state.json"),{}) or {}).get("episode",0) or 0)
                            rec(f"{tid} launched resume from own checkpoint {resume_path} on GPU{gi} pid={p.pid}")
                        else:
                            j["started_at"]=hc.now_bjt()
                            rec(f"{tid} launched FRESH Ep0 on GPU{gi} pid={p.pid} (no historical weights/optimizer/replay loaded)")
                        log(f"LAUNCH {tid} gpu={gi} pid={p.pid} mode={mode} free={-negfree:.0f}MiB cmd={' '.join(cmd)}")
                        st["events"].append({"time":hc.now_bjt(),"event":"launch","task":tid,"gpu":gi,"pid":p.pid,"resume":resume_path})
                        active_jobs+=1
                        # deduct simulated memory for subsequent launches in same loop
                        free_sim[gi]=free_sim.get(gi,0)-float(SCHED.get("estimated_train_memory_mib",8200))
                        # update cnt not strictly needed for next job? maintain to respect max_per_gpu per pass
                        # recompute cnt next iteration from st jobs
            # mark pending tasks not yet launched etc; status overall
            statuses={k:v.get("status") for k,v in st["jobs"].items()}
            if all(s=="done" for s in statuses.values()): st["status"]="all_done"
            elif any(s in ("running","pending") for s in statuses.values()): st["status"]="running"
            else: st["status"]="error"
            save_state(st); sync_recovery_repo()
            log("LOOP "+json.dumps({"status":st["status"],"jobs":{k:(v.get("status"),v.get("pid"),v.get("gpu"),v.get("rows")) for k,v in st["jobs"].items()},"free":{g["index"]:round(g.get("mem_free_mib") or 0) for g in snap.get("gpus",[])}},ensure_ascii=False))
        except Exception as e:
            log(f"OPS EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
            try: st.setdefault("events",[]).append({"time":hc.now_bjt(),"event":"exception","error":str(e)[:500]}); save_state(st)
            except Exception: pass
        if args.once: break
        time.sleep(args.interval)
    save_state(st)
    return 0

if __name__=="__main__":
    sys.exit(main())
