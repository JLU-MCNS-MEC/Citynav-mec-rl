#!/usr/bin/env python3
"""K9 independent watchdog: monitor heartbeat/45min, queue liveness/restart,
history staleness, NUMERIC_FAILURE, param anomalies, checkpoint/disk checks.
Never kills training or foreign processes; restarts only own queue if dead."""
from __future__ import annotations
import fcntl, json, math, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9 = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k9"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9")
MON = LOGD / "monitor_state.json"; QSTATE = LOGD / "queue_state.json"; FINAL = LOGD / "FINAL_K9_PUBLISHED"
WLOG = LOGD / "watchdog.log"; WSTATE = LOGD / "watchdog_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"; QUEUE = HERE / "k9_queue.py"
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line=f"[{nowstr()}] {m}"
    try:
        with open(WLOG,"a") as f: f.write(line+"\n")
    except Exception: pass
    print(line, flush=True)
def ps_lines():
    try: return subprocess.run(["ps","-eo","pid,args"],capture_output=True,text=True,timeout=15).stdout.splitlines()
    except Exception: return []
def find_proc(pat, ps):
    out=[]
    for ln in ps:
        if pat in ln and "python" in ln:
            try: out.append(int(ln.strip().split()[0]))
            except Exception: pass
    return out
def main():
    lockf=open(LOGD/"watchdog.lock","w")
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("k9 watchdog already running"); return 3
    st={"last_restart": time.time(), "restarts": 0, "events": []}
    if WSTATE.exists():
        try:
            old=json.loads(WSTATE.read_text()); st["restarts"]=int(old.get("restarts",0)); st["events"]=list(old.get("events",[]))[-200:]; st["last_restart"]=float(old.get("last_restart",time.time()))
        except Exception: pass
    log(f"k9 watchdog started pid={os.getpid()}")
    while True:
        if FINAL.exists(): log("FINAL_K9_PUBLISHED exists; watchdog exiting"); return 0
        issues=[]
        try:
            ms=json.loads(MON.read_text()); age=time.time()-float(ms.get("heartbeat",0))
            if age>2700: issues.append(f"monitor heartbeat age {age/60:.1f} min >45min")
        except Exception as e: issues.append(f"monitor state unavailable: {e}")
        ps=ps_lines(); qpids=find_proc("k9_queue.py",ps)
        if not qpids:
            issues.append("k9_queue.py not running")
            if time.time()-float(st.get("last_restart",0))>120 and st.get("restarts",0)<10:
                lf=open(LOGD/"queue_stdout.log","a"); env=dict(os.environ); env["PYTHONDONTWRITEBYTECODE"]="1"
                p=subprocess.Popen([PY,"-I",str(QUEUE)],stdout=lf,stderr=lf,start_new_session=True,env=env,cwd=str(K9))
                st["restarts"]=st.get("restarts",0)+1; st["last_restart"]=time.time(); log(f"restart queue pid={p.pid} attempt={st['restarts']}")
        try:
            qs=json.loads(QSTATE.read_text())
            if qs.get("heartbeat") and time.time()-float(qs["heartbeat"])>900:
                issues.append(f"queue_state heartbeat age {(time.time()-float(qs['heartbeat']))/60:.1f} min >15min")
            for rid,t in qs.get("train",{}).items():
                if t.get("status")=="blocked": issues.append(f"{rid}: queue status BLOCKED ({t.get('last_error')})")
                if t.get("status")=="done" and not (Path(t.get("out",""))/"DONE").exists(): issues.append(f"{rid}: state done without DONE file")
        except Exception as e: issues.append(f"queue_state unavailable: {e}")
        for cfg in ["K9-A","K9-B"]:
            for a in ["dqn","ddpg","sac"]:
                out=RUNROOT/cfg/f"D_{a}"; hp=out/"history.jsonl"
                live=[ln for ln in ps if "train_p9k9.py" in ln and f"--config-name {cfg}" in ln and f"--algorithm {a}" in ln]
                if live and hp.exists():
                    age=time.time()-hp.stat().st_mtime
                    if age>1200: issues.append(f"{cfg}-{a} history stale {age/60:.1f} min despite live process")
                if (out/"NUMERIC_FAILURE.json").exists(): issues.append(f"{cfg}-{a} NUMERIC_FAILURE present")
                # param anomaly check on last 5 rows for K9-B
                if cfg=="K9-B" and hp.exists():
                    try:
                        lines=hp.read_text().splitlines()[-5:]
                        for ln in lines:
                            r=json.loads(ln); rho=r.get("rho_used"); lam=r.get("lambda_used")
                            if rho is None or lam is None or not math.isfinite(float(rho)) or not math.isfinite(float(lam)) or float(lam)<0:
                                issues.append(f"K9-B-{a} nonfinite/negative rho/lambda at ep {r.get('episode')}"); break
                            if abs(float(r.get("reward_identity_abs_err",0)))>1e-5: issues.append(f"K9-B-{a} reward identity error ep {r.get('episode')}"); break
                    except Exception as e: issues.append(f"K9-B-{a} history parse issue {e}")
                if cfg=="K9-A" and hp.exists():
                    try:
                        for ln in hp.read_text().splitlines()[-5:]:
                            r=json.loads(ln)
                            if abs(float(r.get("reward_identity_abs_err",0)))>1e-5: issues.append(f"K9-A-{a} reward identity error ep {r.get('episode')}"); break
                    except Exception: pass
        try:
            o=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=15).stdout.strip()
            for ln in o.splitlines():
                p=[x.strip() for x in ln.split(",")]
                if len(p)>=3 and int(float(p[1]))<500: issues.append(f"GPU{p[0]} free memory very low {p[1]}MiB")
        except Exception: pass
        try:
            u=subprocess.run(["df","-P","/data"],capture_output=True,text=True,timeout=10).stdout.splitlines()
            if len(u)>=2:
                pct=int(u[1].split()[4].rstrip("%"))
                if pct>=95: issues.append(f"/data disk {pct}% >=95%")
        except Exception: pass
        if issues:
            log("ISSUES: "+"; ".join(issues)); st["events"].append({"time":nowstr(),"issues":issues})
            (LOGD/f"anomaly_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text("# K9 watchdog anomaly diagnosis\n\n"+"\n".join(f"- {x}" for x in issues)+"\n")
        st["last_check"]=nowstr(); st["queue_pids"]=qpids
        tmp=WSTATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st,indent=1)); tmp.replace(WSTATE)
        time.sleep(120)
if __name__=="__main__":
    raise SystemExit(main())
