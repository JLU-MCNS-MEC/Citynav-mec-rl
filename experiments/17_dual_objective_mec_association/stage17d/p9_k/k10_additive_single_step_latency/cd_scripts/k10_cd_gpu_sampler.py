#!/usr/bin/env python3
import subprocess, time, fcntl, os
from datetime import datetime
from pathlib import Path
LOGD=Path('/data/citynav_mec/logs/p9_k10_cd'); LOGD.mkdir(parents=True, exist_ok=True)
OUT=LOGD/'gpu_history.csv'; LOCK=LOGD/'gpu_sampler.lock'; STOP=LOGD/'FINAL_K10_CD_PUBLISHED'
def now(): return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
f=open(LOCK,'w')
try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: raise SystemExit(0)
if not OUT.exists(): OUT.write_text('time,gpu,mem_used,mem_total,util,temp,own_procs\n')
while True:
    if STOP.exists(): time.sleep(1); break
    try:
        g=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout
        a=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout
        ours=[]
        for line in a.splitlines():
            p=[x.strip() for x in line.split(',')]
            if len(p)>=2 and p[0].isdigit():
                try:
                    cmd=subprocess.run(['ps','-o','cmd=','-p',p[0]],capture_output=True,text=True,timeout=5).stdout.strip()
                except Exception: cmd=''
                if 'train_p9k10_cd_' in cmd: ours.append(p[0])
        with open(OUT,'a') as fh:
            for line in g.splitlines():
                p=[x.strip() for x in line.split(',')]
                if len(p)>=5:
                    fh.write(f"{now()},{p[0]},{p[1]},{p[2]},{p[3]},{p[4]},{'|'.join(ours)}\n")
    except Exception as e:
        try:
            with open(LOGD/'gpu_sampler_errors.log','a') as fh: fh.write(f"{now()} {type(e).__name__}: {e}\n")
        except Exception: pass
    time.sleep(30)
