#!/usr/bin/env python3
"""Watchdog for K10-CD orchestrator: 5-min checks, exclusive lock, exact own-process match, auto-restart orchestrator if dead."""
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent; K10_ROOT=HERE.parent
LOGD=Path('/data/citynav_mec/logs/p9_k10_cd'); LOGD.mkdir(parents=True, exist_ok=True)
STATE=LOGD/'cd_watchdog_state.json'; LOCK=LOGD/'watchdog.lock'; STOP=LOGD/'FINAL_K10_CD_PUBLISHED'
PY='/home/zhangty/envs/citynav-mec/bin/python'; ORCH=HERE/'k10_cd_orchestrator.py'; ORCH_LOG=LOGD/'cd_orchestrator_stdout.log'; RECOVERY=K10_ROOT/'cd_reports'/'K10_CD_RECOVERY_LOG.md'
def now(): return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
def find_orch():
    txt=subprocess.run(['ps','-eo','pid=,args='],capture_output=True,text=True).stdout
    out=[]
    for l in txt.splitlines():
        if 'k10_cd_orchestrator.py' in l and 'python' in l and 'bash -c' not in l:
            p=l.strip().split(None,1)[0]
            if p.isdigit(): out.append(int(p))
    return out
def load(): 
    try: return json.loads(STATE.read_text())
    except Exception: return {}
f=open(LOCK,'w')
try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: raise SystemExit(0)
st=load(); st.setdefault('events',[]); st.setdefault('restarts',0)
if not STATE.exists(): st.update({'last_check':None,'last_restart':None,'restarts':0,'events':[]})
while True:
    if STOP.exists(): time.sleep(2); break
    try:
        pids=find_orch(); ev=None
        if not pids and not STOP.exists():
            # check STAGE_FAILED? still restart only if no lock; orchestrator acquisition lock ensures no duplicate
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'}
            fh=open(ORCH_LOG,'a')
            p=subprocess.Popen([PY,'-I',str(ORCH)],stdout=fh,stderr=subprocess.STDOUT,cwd=str(K10_ROOT),env=env)
            st['restarts']+=1; st['last_restart']=now()
            ev={'time':now(),'event':'restarted_orchestrator','pid':p.pid}
            try:
                with open(RECOVERY,'a') as rf: rf.write(f"\n- {now()}：Watchdog 检测到 k10_cd_orchestrator 未运行，已自动重启（pid={p.pid}，restarts={st['restarts']}）。\n")
            except Exception: pass
        elif len(pids)>1:
            ev={'time':now(),'event':'duplicate_orchestrator_detected','pids':pids}
        st['last_check']=now(); st['orchestrator_pids']=pids; st['final_exists']=STOP.exists()
        if ev: st['events'].append(ev); st['events']=st['events'][-50:]
        tmp=STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(st,indent=1,ensure_ascii=False)+'\n'); os.replace(tmp,STATE)
    except Exception as e:
        try:
            with open(LOGD/'watchdog_errors.log','a') as fh: fh.write(f"{now()} {type(e).__name__}: {e}\n")
        except Exception: pass
    time.sleep(180)
