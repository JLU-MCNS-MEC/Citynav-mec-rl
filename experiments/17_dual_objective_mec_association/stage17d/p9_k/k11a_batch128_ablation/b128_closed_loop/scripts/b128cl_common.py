#!/usr/bin/env python3
"""Shared constants/utilities for K11-A B128 DDQN/DQN closed-loop C1+Val-Seen supplemental experiment."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
REPO=Path('/home/zhangty/workspaces/Citynav-mec-rl')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT.parent.parent.parent / 'k11a_task_scale_1500_and_c1_6000'  # resolved unless symlink; fallback below
if not (PARENT/'configs/config.json').exists():
    PARENT=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_task_scale_1500_and_c1_6000')
CONFIG_PATH=ROOT/'configs/config.json'; CONFIG=json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
SERVER_ROOT=Path(CONFIG['server_run_root']); SERVER_LOG=Path(CONFIG['server_log_root'])
OPS=SERVER_ROOT/'ops'; OPS.mkdir(parents=True,exist_ok=True)
DEV300=ROOT/'dev300'; VAL_SEEN=ROOT/'val_seen'; PLOTS=ROOT/'plots'; SRC=PLOTS/'source'; REPORTS=ROOT/'reports'; AUDIT=ROOT/'audit'; DATA=ROOT/'data'; FINAL=ROOT/'final_status'; MONITOR=ROOT/'monitor'
SERVER_DEV300=SERVER_ROOT/'dev300'; SERVER_VAL_SEEN=SERVER_ROOT/'val_seen'; SERVER_SELECTED=SERVER_ROOT/'selected_checkpoints'
PARENT_SERVER=Path('/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000'); PARENT_OPS=PARENT_SERVER/'ops'
PY='/home/zhangty/envs/citynav-mec/bin/python'
TS_SCRIPTS=PARENT/'scripts'
if str(TS_SCRIPTS) not in sys.path: sys.path.insert(0,str(TS_SCRIPTS))
EXP=CONFIG['experiment_name']; CANDIDATES=[int(x) for x in CONFIG['eval_protocol']['candidate_episodes']]
ALG_IDS=['ddqn_b128','dqn_b128']; ALG_BY={a['id']:a for a in CONFIG['algorithms']}
BJ=timezone(timedelta(hours=8))
def now_bjt(): return datetime.now(BJ).strftime('%Y-%m-%d %H:%M:%S')
def now_bjt_compact(): return datetime.now(BJ).strftime('%Y%m%d_%H%M%S')
def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def write_json_atomic(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8'); os.replace(tmp,p)
def write_text_atomic(path,text):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f'.tmp.{os.getpid()}'); tmp.write_text(text,encoding='utf-8'); os.replace(tmp,p)
def write_csv(path,rows,fieldnames=None,gzip_out=False):
    rows=list(rows); p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    if fieldnames is None: fieldnames=list(rows[0].keys()) if rows else []
    tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    if gzip_out or str(p).endswith('.gz'):
        with gzip.open(tmp,'wt',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in rows]
    else:
        with open(tmp,'w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in rows]
    os.replace(tmp,p)
def read_json(path,default=None):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception: return default
def read_jsonl(path,limit=None):
    out=[]; p=Path(path)
    if not p.exists(): return out
    op=gzip.open if str(p).endswith('.gz') else open
    with op(p,'rt',encoding='utf-8',errors='replace') as f:
        for ln in f:
            ln=ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except Exception: continue
            if limit and len(out)>=limit: break
    return out
def count_lines(path):
    try: return sum(1 for ln in open(path,encoding='utf-8',errors='replace') if ln.strip())
    except Exception: return 0
def fnum(x,default=None):
    try:
        if x is None or str(x).strip() in ('','None','nan','NaN'): return default
        v=float(x); return v if math.isfinite(v) else default
    except Exception: return default
def ensure_dirs():
    for d in [ROOT,SERVER_ROOT,SERVER_LOG,OPS,DEV300,VAL_SEEN,PLOTS,SRC,REPORTS,AUDIT,DATA,FINAL,MONITOR,SERVER_DEV300,SERVER_VAL_SEEN,SERVER_SELECTED]:
        d.mkdir(parents=True,exist_ok=True)
def pid_alive(pid):
    try: return pid and Path(f'/proc/{int(pid)}').exists()
    except Exception: return False
