#!/usr/bin/env python3
"""Persistent K10-CD progress monitor: writes cd_monitor_state.json every 60s,
tail-reads histories for M100 metrics, never overwrites cron report."""
import fcntl, json, math, os, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
LOGD=Path('/data/citynav_mec/logs/p9_k10_cd'); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT=Path('/data/citynav_mec/runs/p9_k/k10_cd')
STATE=LOGD/'cd_state.json'; MON=LOGD/'cd_monitor_state.json'; STOP=LOGD/'FINAL_K10_CD_PUBLISHED'; LOCK=LOGD/'monitor.lock'
QUEUE=['K10-C-DQN','K10-C-PPO','K10-C-DDPG','K10-D-DQN','K10-D-PPO','K10-D-DDPG','K10-C-TD3','K10-C-SAC']
META={r: (r.split('-')[1], r.split('-')[2].lower()) for r in QUEUE}
def now(): return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
def tail_rows(path, max_lines=120):
    try:
        with open(path,'rb') as fh:
            fh.seek(0,2); size=fh.tell(); fh.seek(max(0,size-2_000_000)); data=fh.read().decode('utf-8','ignore')
        lines=[l for l in data.splitlines() if l.strip()]
        return [json.loads(l) for l in lines[-max_lines:]]
    except Exception: return []
def count_lines(path):
    try:
        with open(path,'rb') as fh: return sum(1 for _ in fh)
    except Exception: return 0
def metrics(rows):
    if not rows: return None
    d=rows[-100:]; n=len(d)
    succ=[r for r in d if r.get('success')]
    lat=[float(r['avg_single_step_latency_ms']) for r in succ if r.get('avg_single_step_latency_ms') is not None]
    return {"n": n, "actual_reward_mean": float(np.mean([r['actual_episode_reward'] for r in d])),
            "r_ref_10A_mean": float(np.mean([r.get('r_ref_10A', r.get('r_ref_A', 0)) for r in d])),
            "r_ref_10C_mean": float(np.mean([r.get('r_ref_10C', 0) for r in d])),
            "r_ref_10D_mean": float(np.mean([r.get('r_ref_10D', 0) for r in d])),
            "r_ref_9A_mean": float(np.mean([r.get('r_ref_9A', 0) for r in d])),
            "sr": len(succ)/n, "success_single_step_ms": (sum(lat)/len(lat) if lat else None),
            "zero_service_count": sum(1 for r in d if r.get('zero_service_task')),
            "mean_episode_sec": float(np.mean([float(r.get('episode_time_sec', 0)) for r in d]))}
def gpu():
    out={}
    try:
        txt=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=15).stdout
        for l in txt.splitlines():
            p=[x.strip() for x in l.split(',')]
            if len(p)>=6: out[int(p[0])]={"name":p[1],"used":int(p[2].split()[0]),"total":int(p[3].split()[0]),"util":int(p[4].replace('%','').strip()),"temp":int(p[5].replace('C','').strip())}
    except Exception: pass
    return out
f=open(LOCK,'w')
try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: raise SystemExit(0)
start=time.time()
while True:
    if STOP.exists(): time.sleep(2); break
    try:
        st={}
        try: st=json.loads(STATE.read_text())
        except Exception: st={}
        summary={}; total=0
        for rid in QUEUE:
            cfg='K10-'+rid.split('-')[1]; algo=rid.split('-')[2].lower()
            out=RUNROOT/cfg/f'D_{algo}'; hp=out/'history.jsonl'
            n=count_lines(hp); total+=n
            rows=tail_rows(hp) if hp.exists() else []
            last=rows[-1] if rows else None
            done=(out/'DONE').exists()
            summary[rid]={"run_id":rid,"config":cfg,"algo":algo.upper(),"episodes":n,"done":done,
                          "status":("done" if done and n>=5000 else (st.get('runs',{}).get(rid,{}).get('status') or 'unknown')),
                          "gpu":st.get('runs',{}).get(rid,{}).get('gpu'),"pid":st.get('runs',{}).get(rid,{}).get('pid'),
                          "last_episode":last.get('episode') if last else None,
                          "last_reward":float(last['actual_episode_reward']) if last else None,
                          "last_success":bool(last.get('success')) if last else None,
                          "m100":metrics(rows)}
        obj={"heartbeat":time.time(),"heartbeat_iso":now(),"last_report_iso":now(),"orchestrator_stage":st.get('stage'),
             "total_episodes":total,"summary":summary,"gpu":gpu(),"state_updated":st.get('updated')}
        tmp=MON.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n'); os.replace(tmp,MON)
    except Exception as e:
        try:
            with open(LOGD/'monitor_errors.log','a') as fh: fh.write(f"{now()} {type(e).__name__}: {e}\n")
        except Exception: pass
    time.sleep(60)
