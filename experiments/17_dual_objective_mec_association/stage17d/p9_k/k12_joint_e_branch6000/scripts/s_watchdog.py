#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 watchdog: every 5 min health checks; >45 min no-progress diagnostics and safe recovery.
Never restarts training from zero when valid checkpoints exist, never repeats completed eval tasks, never changes
hyperparameters/reward/network, never kills/pauses/modifies other experiments or other users' processes."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
STATE_P=dc.OPS/"ops_state.json"; WATCH_P=dc.OPS/"watchdog_state.json"; OPS_HB=dc.OPS/"heartbeat.json"
REP_HB=ROOT/"reports"/"reporter_heartbeat.json"; ALERT_P=dc.OPS/"watchdog_alerts.json"
TRAIN_HIST={a:Path(dc.CONFIG["algorithms"][a]["run_dir"])/"history.jsonl" for a in dc.ALGOS}
NO_PROGRESS_SEC=45*60
HB=dc.OPS/"watchdog_heartbeat.json"
def now(): return dc.now_bjt()
def pid_alive(pid):
    try:
        if pid is None or int(pid)<=0: return False
        sp=Path(f"/proc/{int(pid)}/stat")
        if not sp.exists(): return False
        st=sp.read_text().split(")",1)[1].strip().split()[0]
        return st not in ("Z","X")
    except Exception: return False
def tail(path,n=40):
    try:
        with open(path,"rb") as f:
            f.seek(max(0,os.path.getsize(path)-16000)); return "\n".join(f.read().decode("utf-8","replace").splitlines()[-n:])
    except Exception: return ""
def append_recovery(t):
    try:
        with open(ROOT/"RECOVERY_LOG.md","a",encoding="utf-8") as f: f.write("\n"+t.rstrip()+"\n")
    except Exception: pass
def log(msg):
    try:
        with open(dc.SERVER_LOG/"watchdog.log","a",encoding="utf-8") as f: f.write(f"{now()} {msg}\n")
    except Exception: pass
def spawn_ops():
    rd=open(dc.SERVER_LOG/"ops.log","ab")
    p=subprocess.Popen([dc.REPO_PY,"-I",str(HERE/"s_ops.py"),"--interval","10"],cwd=str(ROOT),stdout=rd,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    rd.close(); return p.pid
def spawn_reporter():
    rd=open(dc.SERVER_LOG/"reporter.log","ab")
    p=subprocess.Popen([dc.REPO_PY,"-I",str(HERE/"s_reporter.py"),"--interval","1800"],cwd=str(ROOT),stdout=rd,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    rd.close(); return p.pid
def last_train_row(a):
    p=TRAIN_HIST[a]; row=None; ep=-1
    try:
        if p.exists():
            with open(p,"rb") as f:
                f.seek(max(0,os.path.getsize(p)-40000)); lines=f.read().decode("utf-8","replace").splitlines()
            for ln in reversed(lines):
                try:
                    r=json.loads(ln); row=r; ep=int(r.get("episode",0)); break
                except Exception: continue
    except Exception: pass
    return ep,row
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=300.0); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    dc.ensure_dirs(); time.sleep(15)
    wd=dc.read_json(WATCH_P,{}) or {"incidents":[],"alerts":[],"last_actions":[],"first_seen":{}}
    while True:
        try:
            st=dc.read_json(STATE_P,{}) or {}; jobs=st.get("jobs",{}) or {}
            tnow=time.time(); gpus=dc.get_gpu_snapshot()
            obs={"time":now(),"timestamp":tnow,"gpus":gpus,"ops_pid":st.get("pid")}
            ops_hb=dc.read_json(OPS_HB,{}) or {}
            if ops_hb.get("timestamp"): obs["ops_heartbeat_age"]=tnow-float(ops_hb["timestamp"])
            ops_alive=pid_alive(st.get("pid"))
            if not ops_alive and not st.get("pipeline_done"):
                newpid=spawn_ops(); msg=f"watchdog restarted own s_ops pid={newpid}"
                wd["incidents"].append({"time":now(),"type":"ops_restart","msg":msg}); append_recovery(f"## {now()} — Watchdog recovery: restarted own scheduler\n\n- {msg}\n")
                log(msg); wd["last_actions"]=[msg]
            rhb=dc.read_json(REP_HB,{}) or {}
            rage=(tnow-float(rhb["timestamp"])) if rhb.get("timestamp") else None
            obs["reporter_age"]=rage
            if (rage is None or rage>2400) and not (ROOT/"final_status"/"SERVICES_STOPPED.json").exists():
                newpid=spawn_reporter(); msg=f"watchdog restarted own reporter pid={newpid} (age={rage})"
                wd["incidents"].append({"time":now(),"type":"reporter_restart","msg":msg}); append_recovery(f"## {now()} — Watchdog recovery: restarted 30-min reporter\n\n- {msg}\n")
                log(msg); wd["last_actions"]=[msg]
            alerts=[]
            for jid,j in jobs.items():
                kind=j.get("kind"); status=j.get("status"); rd=Path(j.get("run_dir",""))
                if status in ("pending","retry","yielded") and not j.get("failed"):
                    obs.setdefault("pending_jobs",[]).append(jid)
                if status!="running": continue
                alive=pid_alive(j.get("pid")); a=j.get("algorithm"); logp=Path(j.get("log_path",""))
                if kind=="train":
                    ep,row=last_train_row(a)
                    obs[f"train_{a}_ep"]=ep; obs[f"train_{a}_pid"]=j.get("pid"); obs[f"train_{a}_alive"]=alive
                    key=f"train_{a}"; prev=wd["first_seen"].get(key,{})
                    if prev.get("episode")!=ep or prev.get("pid")!=j.get("pid"):
                        wd["first_seen"][key]={"episode":ep,"pid":j.get("pid"),"timestamp":tnow}; prev=wd["first_seen"][key]
                    age=tnow-float(prev.get("timestamp",tnow)); tl=tail(logp,60)
                    if any(s in tl for s in ("OutOfMemoryError","CUDA out of memory","RuntimeError","Traceback","nan detected","NaN detected","inf detected","FloatingPointError","nonfinite")):
                        alerts.append(f"{a} train log anomaly detected (see {logp})")
                    if row:
                        for k in ("q_mean","q_max","q_min","mean_q","td_error","loss_q","epsilon","sac_alpha"):
                            v=row.get(k)
                            if isinstance(v,(int,float)) and not (v==v and abs(v)!=float("inf")): alerts.append(f"{a} non-finite {k} at ep{ep}")
                        if isinstance(row.get("q_abs_max"),(int,float)) and abs(float(row["q_abs_max"]))>1e4:
                            alerts.append(f"{a} Q divergence suspected q_abs_max={row['q_abs_max']} at ep{ep}")
                    if age>NO_PROGRESS_SEC:
                        last_ck=(rd/"last.pt"); ck_age=(tnow-last_ck.stat().st_mtime) if last_ck.exists() else None
                        inc={"time":now(),"type":"no_progress_45min","job":jid,"algorithm":a,"episode":ep,"pid":j.get("pid"),"alive":alive,
                             "checkpoint_last_age_sec":ck_age,"gpu_free":[g.get("memory_free_mib") for g in gpus],"log_tail":tl[-1200:]}
                        wd["incidents"].append(inc)
                        msg=f"{a} train no progress >45min at ep={ep} alive={alive}; checked process/global_step/updates/history/last.pt/GPU OOM/CUDA/Q NaN/disk/logs"
                        append_recovery(f"## {now()} — Watchdog >45min no-progress check\n\n- Job: {jid} episode={ep} pid={j.get('pid')} alive={alive}\n- last.pt age(s): {ck_age}\n- Action: ops auto-recovery resumes from latest full last.pt if dead; if alive, no mid-epoch kill (epoch-boundary policy); no hyperparameter/reward/network changes.\n- Log tail: `{tl[-500:]}`\n")
                        log(msg); wd["last_actions"]=[msg]; alerts.append(f"{a} train no progress >45min ep={ep} alive={alive}"); wd["first_seen"][key]["timestamp"]=tnow
                else:
                    p=j.get("progress",{}) or {}; ct=int(p.get("completed_tasks",0) or 0); pid=j.get("pid")
                    key=jid; prev=wd["first_seen"].get(key,{})
                    if prev.get("completed_tasks")!=ct or prev.get("pid")!=pid:
                        wd["first_seen"][key]={"completed_tasks":ct,"pid":pid,"timestamp":tnow}; prev=wd["first_seen"][key]
                    age=tnow-float(prev.get("timestamp",tnow)); tl=tail(logp,40)
                    if any(s in tl for s in ("OutOfMemoryError","CUDA out of memory","RuntimeError","Traceback","FloatingPointError")):
                        alerts.append(f"{jid} log anomaly detected (see {logp})")
                    if not alive: alerts.append(f"{jid} process not alive (ops will resume without repeating completed tasks)")
                    if age>NO_PROGRESS_SEC:
                        inc={"time":now(),"type":"no_progress_45min","job":jid,"algorithm":a,"completed_tasks":ct,"pid":pid,"alive":alive,"log_tail":tl[-1000:]}
                        wd["incidents"].append(inc)
                        append_recovery(f"## {now()} — Watchdog >45min no-progress check (eval)\n\n- Job: {jid} algorithm={a} completed_tasks={ct} alive={alive}\n- Action: ops resumes from journal/state, completed tasks never repeated; no hyperparameter changes.\n")
                        log(f"eval no progress {jid} ct={ct} alive={alive}")
                        wd["last_actions"]=[f"eval no-progress check {jid} ct={ct} alive={alive}"]; alerts.append(f"{jid} no progress >45min ct={ct}"); wd["first_seen"][key]["timestamp"]=tnow
            try:
                du=subprocess.run(["df","-Pm",str(ROOT)],capture_output=True,text=True,timeout=10).stdout.splitlines()
                if len(du)>1: obs["disk_free_mb"]=int(du[1].split()[3])
                if obs.get("disk_free_mb",999999)<20000: alerts.append(f"low disk free {obs.get('disk_free_mb')}MB")
            except Exception: pass
            # reporter heartbeat staleness while training active -> alert (restart handled above)
            if rage is not None and rage>2400: alerts.append(f"reporter heartbeat stale age={rage:.0f}s")
            wd["alerts"]=alerts[-20:]; wd["time"]=now(); wd["last_check"]=now()
            dc.write_json_atomic(WATCH_P,wd); dc.write_json_atomic(ALERT_P,{"time":now(),"alerts":alerts})
            dc.write_json_atomic(HB,{"time":now(),"timestamp":time.time(),"pid":os.getpid()})
            if args.once: break
            time.sleep(args.interval)
        except Exception as e:
            log(f"WATCHDOG_ERROR {type(e).__name__}: {e}")
            try: dc.write_json_atomic(WATCH_P,wd)
            except Exception: pass
            if args.once: raise
            time.sleep(60)
    return 0
if __name__=="__main__": sys.exit(main())
