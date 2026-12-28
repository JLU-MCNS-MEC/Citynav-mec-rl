#!/usr/bin/env python3
"""Autonomous staged GitHub push and progression manager for K11-A-SAC-Entropy-PPO-F."""
from __future__ import annotations
import fcntl, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_git_push as gp
STATE_P=sc.OPS/"autopilot_state.json"; HB_P=sc.OPS/"autopilot_heartbeat.json"; LOCK_P=sc.OPS/"autopilot.lock"; PID_P=sc.OPS/"autopilot.pid"
LOG_P=sc.SERVER_LOG/"autopilot.log"; REC_P=sc.SERVER_LOG/"RECOVERY_LOG.md"
MIL={"S1":[1000,2000,3000],"S2":[1000,2000,3000],"PF":[1000,2000,3000,4000,5000]}
TRAIN_DIRS={"S1":sc.CONFIG["sac"]["tasks"][0]["run_dir"],"S2":sc.CONFIG["sac"]["tasks"][1]["run_dir"],"PF":sc.CONFIG["ppo_f"]["run_dir"]}
def log(m):
    line=f"{sc.now_bjt()} {m}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)
def save(st):
    st["updated_at"]=sc.now_bjt(); st["updated_epoch"]=time.time()
    sc.write_json_atomic(STATE_P,st); sc.write_json_atomic(HB_P,{"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":st.get("status"),"phase":st.get("phase"),"last_push":st.get("last_push")})
def sync_rec():
    if REC_P.exists(): sc.write_text_atomic(sc.ROOT/"RECOVERY_LOG.md",REC_P.read_text(encoding="utf-8"))
def refresh(trig):
    import subprocess
    r=subprocess.run([sc.PY,"-I",str(sc.ROOT/"scripts/sf_state.py"),"--report","--trigger",trig],cwd=str(sc.ROOT),capture_output=True,text=True,timeout=120)
    return r.returncode==0
def record_push(stage,res):
    sp=sc.OPS/"push_status.json"; prev=sc.read_json(sp,{}) or {}
    stages=dict(prev.get("stages") or {}); stages[stage]=res
    obj={"last_stage":stage,"last_commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"time":sc.now_bjt(),"stages":stages}
    sc.write_json_atomic(sp,obj); sc.write_json_atomic(sc.MONITOR/"git_push_status.json",obj)
def _prefix(k):
    k=str(k).lstrip("/")
    rel=str(sc.ROOT.relative_to(sc.REPO))
    return k if k.startswith(rel+"/") else f"{rel}/{k}"
def push(stage,message,keys,verify=None):
    keys=[_prefix(k) for k in keys]
    verify=[_prefix(k) for k in verify] if verify else None
    rel=str(sc.ROOT.relative_to(sc.REPO))
    miss=[k for k in keys if not (sc.REPO/k).exists()]
    if miss: raise RuntimeError(f"missing keys {miss[:5]}")
    res=gp.commit_and_push(message,keys,verify_files=verify)
    record_push(stage,res); log(f"PUSH_OK stage={stage} commit={res.get('commit')} remote_verified={res.get('remote_verified')} files={res.get('files_count')}")
    return res
def rows(tid):
    p=Path(TRAIN_DIRS[tid])/"history.jsonl"; return sc.count_lines(p)
def stage_stats(tid,ms):
    rd=Path(TRAIN_DIRS[tid]); hist=sc.read_jsonl(rd/"history.jsonl")
    sub=[r for r in hist if int(r.get("episode",0))<=ms]
    if len(sub)<ms: return None
    def w(a,b):
        ss=[r for r in sub if a<=int(r.get("episode",0))<=b]; n=len(ss)
        if not n: return {}
        rv=[sc.fnum(r.get("episode_reward",r.get("reward"))) for r in ss]; rv=[x for x in rv if x is not None]
        succ=[r for r in ss if r.get("success")]; Ls=[sc.fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) for r in succ]; Ls=[x for x in Ls if x is not None]
        sr=len(succ)/n; L=float(np.mean(Ls)) if Ls else None
        return {"n":n,"avg_reward":float(np.mean(rv)) if rv else None,"sr_pct":sr*100,"L_success_ms":L,"SLE_train":(sr*(1-0.9*L/400.0) if L is not None else None)}
    last=sub[-1] if sub else {}
    rec={"time":sc.now_bjt(),"task_id":tid,"task_name":last.get("task_name"),"milestone":ms,"reached":len(sub),
         "last500":w(ms-499,ms),"m100":w(ms-99,ms),"m200":w(ms-199,ms),"last":{k:last.get(k) for k in
         ("learning_rate","batch_size","actual_batch_size","sac_eta","sac_alpha","target_entropy","actual_policy_entropy_mean_updates","temperature_loss_mean","alpha_bound_hit_ratio","loss_q1_mean_updates","loss_q2_mean_updates","target_q_mean_updates","asym_clip_actual_trigger_frac","typeI_frac","typeII_frac","policy_grad_diff_norm","approx_kl","clip_frac","policy_entropy","rollout_buffer_size","update_count")}}
    out=sc.ROOT/"stages"; out.mkdir(exist_ok=True)
    sc.write_json_atomic(out/f"STAGE_{tid}_EP{ms}.json",rec)
    L=[f"# {last.get('task_name')} — Stage Ep{ms}","",f"- Generated: {sc.now_bjt()}",
       f"- Milestone {ms}, reached {len(sub)} rows; interval sum over original environment reward (training-only, no closed-loop).",
       f"- Last500: {json.dumps(rec['last500'],ensure_ascii=False)}",
       f"- M100: {json.dumps(rec['m100'],ensure_ascii=False)}",
       f"- M200: {json.dumps(rec['m200'],ensure_ascii=False)}",
       f"- Last row diagnostics: {json.dumps(rec['last'],ensure_ascii=False)}"]
    sc.write_text_atomic(out/f"STAGE_{tid}_EP{ms}.md","\n".join(L)+"\n")
    return rec

def main():
    sc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER SF AUTOPILOT",flush=True); return 3
    PID_P.write_text(str(os.getpid())+"\n"); sync_rec()
    st=sc.read_json(STATE_P,{}) or {}; st.setdefault("pushed_milestones",{}); st.setdefault("done_pushed",{}); st.setdefault("errors",[])
    st.setdefault("status","running"); st.setdefault("phase","init"); st["pid"]=os.getpid(); save(st)
    log(f"SF_AUTOPILOT START pid={os.getpid()}")
    while True:
        try:
            if (sc.OPS/"STOP_AUTOPILOT").exists(): log("STOP_AUTOPILOT; exiting"); break
            refresh("autopilot_loop"); sync_rec()
            for tid,mss in MIL.items():
                ps=st["pushed_milestones"].setdefault(tid,[])
                if str(sc.read_json(sc.OPS/"state.json",{}).get("jobs",{}).get(tid,{}).get("status"))=="done": continue
                for ms in mss:
                    if str(ms) in [str(x) for x in ps]: continue
                    if rows(tid)<ms: continue
                    rec=stage_stats(tid,ms); refresh(f"autopilot_stage_{tid}_{ms}"); sync_rec()
                    keys=["stages",f"stages/STAGE_{tid}_EP{ms}.json",f"stages/STAGE_{tid}_EP{ms}.md","monitor/latest.md","monitor/progress.json","monitor/report_state.json","progress.json","RECOVERY_LOG.md"]
                    res=push(f"stage_{tid}_ep{ms}",f"K11-A-SAC-Entropy-PPO-F Stage2 {tid} Ep{ms}: stage statistics (training-only)",keys,
                             verify=[f"stages/STAGE_{tid}_EP{ms}.md",f"stages/STAGE_{tid}_EP{ms}.json"])
                    ps.append(str(ms)); st["last_push"]={"stage":f"stage_{tid}_ep{ms}","commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"time":sc.now_bjt()}; save(st)
            # task training done basic push
            ops=sc.read_json(sc.OPS/"state.json",{}) or {}; jobs=ops.get("jobs",{}) or {}
            for tid in ("S1","S2","PF"):
                if tid in st["done_pushed"]: continue
                d=jobs.get(tid,{}) or {}; rd=Path(TRAIN_DIRS[tid])
                if d.get("status")=="done" and (rd/"DONE").exists():
                    hist=sc.read_jsonl(rd/"history.jsonl")
                    if len(hist)<(4000 if tid in ("S1","S2") else 6000): continue
                    refresh(f"autopilot_done_{tid}"); sync_rec()
                    res=push(f"task_{tid}_training_done",f"K11-A-SAC-Entropy-PPO-F {tid} training complete ({len(hist)} episodes): training logs summary and latest report",["monitor/latest.md","progress.json","RECOVERY_LOG.md","reports","stages"],
                             verify=["monitor/latest.md","progress.json"])
                    st["done_pushed"][tid]={"commit":res.get("commit"),"time":sc.now_bjt()}; st["last_push"]={"stage":f"task_{tid}_training_done","commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"time":sc.now_bjt()}; save(st)
            # staged deliverables/analysis/plots/final report pipeline (own lock, selective pushes; may take minutes on final stage)
            try:
                import subprocess
                pr=subprocess.run([sc.PY,"-I",str(sc.ROOT/"scripts/sf_pipeline.py"),"--once"],cwd=str(sc.ROOT),capture_output=True,text=True,timeout=3600)
                if pr.returncode!=0:
                    log(f"PIPELINE_RC={pr.returncode} out={(pr.stdout or '')[-400:]} err={(pr.stderr or '')[-400:]}")
            except Exception as pe:
                log(f"PIPELINE_INVOKE_EXC {type(pe).__name__}: {pe}")
            st["status"]="running"; save(st)
        except Exception as e:
            log(f"AUTOPILOT EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
            st.setdefault("errors",[]).append({"time":sc.now_bjt(),"error":str(e)[-500:]})
            try: save(st)
            except Exception: pass
        time.sleep(120)
    return 0
if __name__=="__main__": sys.exit(main())
