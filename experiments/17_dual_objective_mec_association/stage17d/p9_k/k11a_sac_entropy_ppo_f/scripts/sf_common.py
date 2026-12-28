#!/usr/bin/env python3
"""Shared utilities for independent K11-A-SAC-Entropy-PPO-F supplement."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")
os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; REPO=ROOT.parents[4]
CONFIG_PATH=ROOT/"configs"/"config.json"; CONFIG=json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SERVER_ROOT=Path(CONFIG["server_run_root"]); SERVER_LOG=Path(CONFIG["server_log_root"])
RUNS_ROOT=SERVER_ROOT/"runs"; OPS=SERVER_ROOT/"ops"; SMOKE_ROOT=SERVER_ROOT/"smoke"
DATA=ROOT/"data"; PLOTS=ROOT/"plots"; SRC=PLOTS/"source"; REPORTS=ROOT/"reports"; AUDIT=ROOT/"audit"; TESTS=ROOT/"tests"; FINAL=ROOT/"final_status"; MONITOR=ROOT/"monitor"
PY="/home/zhangty/envs/citynav-mec/bin/python"; EXP=CONFIG["experiment_name"]
STATE_DIM=int(CONFIG["state_dim"]); N_ACT=int(CONFIG["action_dim"]); ALPHA=float(CONFIG["reward"]["alpha"]); BETA=float(CONFIG["reward"]["beta"]); D_REF=float(CONFIG["reward"]["d_ref_ms"]); GAMMA=float(CONFIG["reward"]["gamma"])
EXPERT_ORDER=list(CONFIG["expert_order"]); EXPERT_IDX={k:i for i,k in enumerate(EXPERT_ORDER)}
BJ=timezone(timedelta(hours=8))
for _p in [
 str(HERE),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p6"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d/p7"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17c"),
 str(REPO/"experiments/17_dual_objective_mec_association/stage17d"),
 str(REPO/"experiments/17_dual_objective_mec_association/src"),
]:
    if _p not in sys.path: sys.path.insert(0,_p)

def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
def now_bjt_compact(): return datetime.now(BJ).strftime("%Y%m%d_%H%M%S")
def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def _default(x):
    import numpy as np, torch
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,)): return float(x)
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,Path): return str(x)
    if isinstance(x,torch.Tensor): return x.detach().cpu().tolist()
    raise TypeError(type(x))
def write_json_atomic(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=_default)+"\n",encoding="utf-8"); os.replace(tmp,p)
def write_text_atomic(path,text):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f".tmp.{os.getpid()}")
    tmp.write_text(text,encoding="utf-8"); os.replace(tmp,p)
def write_csv(path,rows,fieldnames=None,gzip_out=False):
    rows=list(rows); p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    if fieldnames is None: fieldnames=list(rows[0].keys()) if rows else []
    tmp=p.with_name(p.name+f".tmp.{os.getpid()}")
    if gzip_out or str(p).endswith(".gz"):
        with gzip.open(tmp,"wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    else:
        with open(tmp,"w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction="ignore"); w.writeheader()
            for r in rows: w.writerow(r)
    os.replace(tmp,p)
def read_json(path,default=None):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception: return default
def read_jsonl(path,limit=None):
    out=[]; p=Path(path)
    if not p.exists(): return out
    op=gzip.open if str(p).endswith(".gz") else open
    with op(p,"rt",encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except Exception: continue
            if limit and len(out)>=limit: break
    return out
def count_lines(path):
    try: return sum(1 for ln in open(path,encoding="utf-8",errors="replace") if ln.strip())
    except Exception: return 0
def fnum(x,default=None):
    try:
        if x is None or str(x).strip() in ("","None","nan","NaN"): return default
        v=float(x); return v if math.isfinite(v) else default
    except Exception: return default
def ensure_dirs():
    for d in (ROOT,SERVER_ROOT,SERVER_LOG,RUNS_ROOT,OPS,SMOKE_ROOT,DATA,PLOTS,SRC,REPORTS,AUDIT,TESTS,FINAL,MONITOR,ROOT/"logs",SERVER_ROOT/"td3_c1_late",SERVER_ROOT/"eval"):
        d.mkdir(parents=True,exist_ok=True)
    for tk in ("sac_entropy_03","sac_entropy_07","ppo_f"):
        (ROOT/tk).mkdir(exist_ok=True)
    Path(CONFIG["sac"]["tasks"][0]["run_dir"]).mkdir(parents=True,exist_ok=True)
    Path(CONFIG["sac"]["tasks"][1]["run_dir"]).mkdir(parents=True,exist_ok=True)
    Path(CONFIG["ppo_f"]["run_dir"]).mkdir(parents=True,exist_ok=True)
def proc_cmdline(pid):
    try: return Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8","replace").replace("\x00"," ").strip()
    except Exception: return ""
def pid_alive(pid,marker=None):
    if not pid: return False
    try:
        pid=int(pid); p=Path(f"/proc/{pid}")
        if not p.exists() or p.stat().st_uid!=os.getuid(): return False
        try:
            st=Path(f"/proc/{pid}/stat").read_text().split()
            if len(st)>2 and st[2]=="Z": return False
        except Exception: pass
        raw=proc_cmdline(pid); return True if marker is None else (marker in raw)
    except Exception: return False
def gpu_snapshot():
    out={"time":now_bjt(),"epoch":time.time(),"gpus":[],"apps":[],"error":None}
    try:
        q=subprocess.run(["nvidia-smi","--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        for ln in q.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=8:
                def fl(x):
                    try: return float(x)
                    except Exception: return None
                out["gpus"].append({"index":int(p[0]),"name":p[1],"uuid":p[2],"util_pct":fl(p[3]),"mem_used_mib":fl(p[4]),"mem_total_mib":fl(p[5]),"mem_free_mib":fl(p[6]),"temp_c":fl(p[7])})
        q2=subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory,gpu_uuid","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        u2i={g["uuid"]:g["index"] for g in out["gpus"]}
        for ln in q2.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=3:
                pid=int(p[0]) if p[0].isdigit() else None
                try: used=float(p[2])
                except Exception: used=None
                out["apps"].append({"pid":pid,"process_name":p[1],"used_memory_mib":used,"gpu_uuid":p[3] if len(p)>3 else "","gpu_index":u2i.get(p[3] if len(p)>3 else ""),"cmdline":proc_cmdline(pid) if pid else "","uid":(Path(f"/proc/{pid}").stat().st_uid if pid and Path(f"/proc/{pid}").exists() else None)})
    except Exception as e: out["error"]=f"{type(e).__name__}: {e}"
    return out

def historical():
    import k11_common as k11c, k10_common as k10c, k_common as kc, train17c as base
    from nets17 import masked_softmax, mask_logits
    import co_common as coc
    return k11c,k10c,kc,base,masked_softmax,mask_logits,coc
def load_quality_tables():
    k11c,*_=historical(); qt=k11c.load_expert_quality_tables()
    import numpy as np
    q_sr=np.asarray(qt["q_sr"],np.float32); q_f1=np.asarray(qt["q_f1"],np.float32)
    return qt,q_sr,q_f1
def load_norm_file(path):
    import numpy as np
    raw=json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k:(np.asarray(raw[k]["mean"],np.float32),np.asarray(raw[k]["std"],np.float32)) for k in ("belief","match","history_pose")}
def make_env(device):
    k11c,k10c,kc,base,masked_softmax,mask_logits,coc=historical()
    td=CONFIG["training_data"]
    pool=k11c.load_pool_k11(td["pool_version"],device)
    env_cfg=base.load_config(str(td["env_config"]))
    norm=load_norm_file(td["norm_file"])
    env=kc.K2Env(base.build_deployment_by_map(),device,pool.models,norm,env_cfg,flops_map=pool.flops,state_e2e_from_pool=True,step_cap=env_cfg.max_steps)
    env.expert_quality=dict(pool.quality)
    ctx=kc.PredictorCtx(device,pool)
    for name,want in td["predictor_sha"].items():
        if ctx.sha.get(name)!=want: raise RuntimeError(f"predictor SHA mismatch {name}")
    return pool,env_cfg,env,ctx
def make_reward():
    k11c,*_=historical(); return k11c.make_k11_reward()
def build_state(env,env_cfg,reward,percept,ctx,q_sr,q_f1):
    k11c,*_=historical(); return k11c.build_state_k11(env,env_cfg,reward,percept,ctx,"K11-A",q_sr,q_f1=q_f1)
def load_train_data():
    td=CONFIG["training_data"]; tp=Path(td["train_tasks"]); op=Path(td["round_orders"])
    if sha256_file(tp)!=td["train_tasks_sha256"]: raise RuntimeError("train tasks SHA mismatch")
    if sha256_file(op)!=td["round_orders_sha256"]: raise RuntimeError("round orders SHA mismatch")
    return json.loads(tp.read_text()), json.loads(op.read_text())["orders"], tp, op
def load_tasks_checked(split):
    ev=CONFIG["evaluation"]; mp=Path(ev[f"{split}_manifest"])
    if sha256_file(mp)!=ev[f"{split}_sha256"]: raise RuntimeError(f"{split} manifest SHA mismatch")
    raw=json.loads(mp.read_text())
    if split=="dev300": tasks=list(raw["tasks"])
    elif split=="val_seen": tasks=[t for t in raw["tasks"] if t.get("split")=="val_seen"]
    else: raise ValueError(split)
    if len(tasks)!=int(ev[f"{split}_n"]): raise RuntimeError(f"{split} count mismatch {len(tasks)}")
    # task ids SHA (match historical co_common convention: list of episode_id/index json)
    ids=[(str(t.get("episode_id", t.get("task_id",""))),int(t.get("index",-1))) for t in tasks]
    # verify against known historical hash via co_common loader if available
    k11c,k10c,kc,base,masked_softmax,mask_logits,coc=historical()
    try:
        t2,mp2,msha2,sha2=coc.load_tasks(split)
        return tasks,mp,sha256_file(mp),sha2
    except Exception:
        return tasks,mp,sha256_file(mp),""
def audit_common_rows(rows,tasks,split,ep,ck_sha):
    """Independent common audit of per-task rows (order, identity, history SR, reward identity)."""
    import numpy as np
    from collections import deque
    from k10_common import sr_estimate, HIST_WINDOW
    errs=[]
    if len(rows)!=len(tasks): errs.append(f"rows {len(rows)} != tasks {len(tasks)}")
    hist=deque(maxlen=HIST_WINDOW)
    for i,r in enumerate(rows):
        if i<len(tasks):
            t=tasks[i]
            if int(r.get("order_idx",-1))!=i: errs.append(f"row{i} order_idx")
            if str(r.get("task_id"))!=str(t.get("episode_id",t.get("task_id",""))) or int(r.get("task_index",-1))!=int(t.get("index",-1)): errs.append(f"row{i} task id")
        if int(r.get("checkpoint_episode",-1))!=int(ep): errs.append(f"row{i} episode")
        if str(r.get("checkpoint_sha256",""))!=str(ck_sha): errs.append(f"row{i} sha")
        R=fnum(r.get("reward",r.get("actual_episode_reward"))); T=int(r.get("valid_mec_service_count",r.get("valid_service_count",0)) or 0)
        S=bool(r.get("success")); D=fnum(r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms",r.get("cumulative_e2e_latency_ms"))))
        from k10_common import ref_k10a
        G=ref_k10a(S,D if D is not None else 0.0,T)
        if R is None or abs(R-float(G))>1e-7: errs.append(f"row{i} reward formula")
        exp_before=float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before",exp_before))-exp_before)>1e-9: errs.append(f"row{i} hist before")
        hist.append(1 if S else 0)
        exp_after=float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after",exp_after))-exp_after)>1e-9: errs.append(f"row{i} hist after")
    return {"audit_pass":len(errs)==0,"errors":errs[:20],"n":len(rows)}
def compute_metrics(rows):
    import numpy as np
    n=len(rows); succ=[r for r in rows if r.get("success")]
    def g(r,*ks):
        for k in ks:
            v=fnum(r.get(k))
            if v is not None: return v
        return None
    Ls=[g(r,"success_single_step_latency_ms","avg_single_step_latency_ms") for r in succ]
    Ls=[x for x in Ls if x is not None]
    Cs=[g(r,"success_cumulative_e2e_ms","cumulative_e2e_ms","cumulative_latency_ms","cumulative_e2e_latency_ms") for r in succ]
    Cs=[x for x in Cs if x is not None]
    rewards=[fnum(r.get("reward",r.get("actual_episode_reward",r.get("episode_reward")))) for r in rows]
    rewards=[x for x in rewards if x is not None]
    avg=float(np.mean(rewards)) if rewards else None
    sr=len(succ)/n if n else None
    L=float(np.mean(Ls)) if Ls else None
    C=float(np.mean(Cs)) if Cs else None
    sle=(sr*(1.0-0.9*L/400.0)) if sr is not None and L is not None else None
    # per-task SLE mean
    per=[]
    for r in rows:
        s=1 if r.get("success") else 0; l=g(r,"success_single_step_latency_ms","avg_single_step_latency_ms")
        if s and l is not None: per.append(1.0*(1.0-0.9*l/400.0))
        elif not s: per.append(0.0)
    return {"n":n,"n_success":len(succ),"n_failure":n-len(succ),"avg_reward":avg,"sr":sr,"sr_pct":(sr*100 if sr is not None else None),
            "success_mean_step_latency_ms":L,"success_avg_single_step_latency_ms":L,"success_mean_cumulative_latency_ms":C,"success_avg_cumulative_latency_ms":C,
            "sle":sle,"sle_formula":sle,"sle_per_task":(float(np.mean(per)) if per else None)}
