#!/usr/bin/env python3
"""Staged export/report/push pipeline for K11-A-TD3-SAC-Hyperparam.
Called repeatedly by hp_autopilot.py; safe idempotent with own lock; selective pushes only own files; never force-push.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
import hp_git_push as gp

STATE_P=hc.OPS/"pipeline_state.json"; LOCK_P=hc.OPS/"pipeline.lock"; LOG_P=hc.SERVER_LOG/"pipeline.log"
REL=str(hc.ROOT.relative_to(hc.REPO))

def log(m):
    line=f"{hc.now_bjt()} {m}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def load_state():
    st=hc.read_json(STATE_P,{}) or {}
    st.setdefault("stages",{}); st.setdefault("errors",[]); st.setdefault("updated_at",hc.now_bjt())
    return st
def save_state(st):
    st["updated_at"]=hc.now_bjt(); st["updated_epoch"]=time.time()
    hc.write_json_atomic(STATE_P,st)
    hc.write_json_atomic(hc.OPS/"pipeline_heartbeat.json",{"time":hc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"stages":{k:(v.get("status") if isinstance(v,dict) else v) for k,v in st.get("stages",{}).items()}})

def record_push(stage,res):
    sp=hc.OPS/"push_status.json"; prev=hc.read_json(sp,{}) or {}
    stages=dict(prev.get("stages") or {}); stages[stage]=res
    obj={"last_stage":stage,"last_commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"time":hc.now_bjt(),"stages":stages}
    hc.write_json_atomic(sp,obj); hc.write_json_atomic(hc.MONITOR/"git_push_status.json",obj)
    stp=hc.read_json(STATE_P,{}) or {}
    stp["last_push"]={"stage":stage,"commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"time":hc.now_bjt()}

def push(stage,message,keys,verify=None):
    keys=[k if k.startswith(REL+"/") else f"{REL}/{k}" for k in keys]
    verify=[k if k.startswith(REL+"/") else f"{REL}/{k}" for k in verify] if verify else None
    miss=[k for k in keys if not (hc.REPO/k).exists()]
    if miss: raise RuntimeError(f"missing keys {stage}: {miss[:8]}")
    res=gp.commit_and_push(message,keys,verify_files=verify)
    record_push(stage,res)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} remote_verified={res.get('remote_verified')} files={res.get('files_count')}")
    return res

def run(cmd,timeout=1800):
    log("RUN "+" ".join(str(x) for x in cmd))
    r=subprocess.run(cmd,cwd=str(hc.ROOT),capture_output=True,text=True,timeout=timeout)
    log(f"RUN_DONE rc={r.returncode} out={(r.stdout or '')[-400:]} err={(r.stderr or '')[-400:]}")
    if r.returncode!=0: raise RuntimeError(f"cmd failed: {cmd} out={(r.stdout or '')[-500:]} err={(r.stderr or '')[-500:]}")
    return r

def task_rows(t): return hc.count_lines(Path(t["run_dir"])/"history.jsonl")
def task_done(t): return bool((Path(t["run_dir"])/"DONE").exists() and task_rows(t)>=int(t["episodes"]))

def export_and_push_stage(tid,ms,st):
    name=f"stage_{tid}_ep{ms}"
    if st["stages"].get(name,{}).get("status")=="done": return
    log(f"STAGE_START {name}")
    try:
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_export.py"),"--task",tid,"--milestone",str(ms)])
        keys=[f"{tid}/training_reward_raw.csv",f"{tid}/training_curves_source.csv",f"{tid}/training_metrics.csv",
              f"{tid}/history.jsonl.gz",f"{tid}/config.json",f"{tid}/checkpoint_manifest.csv",f"{tid}/stage_report.md",
              f"plots/stages/{tid}_ep{ms}_stage_curves.png",f"plots/stages/{tid}_ep{ms}_stage_curves.pdf",
              "scripts/hp_export.py","scripts/hp_common.py","RECOVERY_LOG.md"]
        res=push(name,f"K11-A-TD3-SAC-Hyperparam Stage2 {tid} Ep{ms}: stage report, full episode data (csv/gz), curve source, config, checkpoint manifest and stage curve plot",
                 keys,verify=[f"{tid}/training_reward_raw.csv",f"{tid}/training_curves_source.csv",f"{tid}/history.jsonl.gz",f"{tid}/stage_report.md",f"plots/stages/{tid}_ep{ms}_stage_curves.png"])
        st["stages"][name]={"status":"done","time":hc.now_bjt(),"commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"milestone":ms}
        save_state(st); log(f"STAGE_DONE {name}")
    except Exception as e:
        st["stages"][name]={"status":"failed","time":hc.now_bjt(),"error":str(e)[:1000]}
        st["errors"].append({"time":hc.now_bjt(),"stage":name,"error":str(e)[:1000]})
        save_state(st); log(f"STAGE_FAIL {name} {type(e).__name__}: {e}"); raise

def export_and_push_final(tid,st):
    name=f"task_{tid}_final"
    if st["stages"].get(name,{}).get("status")=="done": return
    t=hc.TASK_BY_ID[tid]; ep=int(t["episodes"]); log(f"TASK_FINAL_START {name}")
    try:
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_export.py"),"--task",tid,"--milestone",str(ep),"--final"])
        keys=[f"{tid}/training_reward_raw.csv",f"{tid}/training_curves_source.csv",f"{tid}/training_metrics.csv",
              f"{tid}/history.jsonl.gz",f"{tid}/config.json",f"{tid}/checkpoint_manifest.csv",f"{tid}/stage_report.md",f"{tid}/final_report.md",
              f"plots/stages/{tid}_ep{ep}_stage_curves.png",f"plots/stages/{tid}_ep{ep}_stage_curves.pdf",
              "scripts/hp_export.py","scripts/hp_common.py","RECOVERY_LOG.md"]
        res=push(name,f"K11-A-TD3-SAC-Hyperparam Task {tid} FINAL: complete {ep}-episode training data, curve source, full metrics, checkpoint manifest, final task report and curves (training-only)",
                 keys,verify=[f"{tid}/training_reward_raw.csv",f"{tid}/training_curves_source.csv",f"{tid}/history.jsonl.gz",f"{tid}/final_report.md",f"{tid}/checkpoint_manifest.csv",f"plots/stages/{tid}_ep{ep}_stage_curves.png"])
        st["stages"][name]={"status":"done","time":hc.now_bjt(),"commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified"))}
        save_state(st); log(f"TASK_FINAL_DONE {name}")
    except Exception as e:
        st["stages"][name]={"status":"failed","time":hc.now_bjt(),"error":str(e)[:1000]}
        st["errors"].append({"time":hc.now_bjt(),"stage":name,"error":str(e)[:1000]})
        save_state(st); log(f"TASK_FINAL_FAIL {name} {type(e).__name__}: {e}"); raise

def _td3_probe_expected():
    refs=hc.CONFIG["references"]
    t0=Path(refs["T0"]["run_dir"])
    t1=Path(hc.TASK_BY_ID["T1"]["run_dir"]); t2=Path(hc.TASK_BY_ID["T2"]["run_dir"])
    n=0
    for ep in (3000,3500,4000,4500,5000):
        for rd in (t0,t1,t2):
            p=rd/f"stage_{ep}.pt"
            if not p.exists() and (rd/"checkpoints"/f"milestone_{ep}.pt").exists(): p=rd/"checkpoints"/f"milestone_{ep}.pt"
            if p.exists(): n+=1
    return n

def refresh_td3_probe(st):
    exp=_td3_probe_expected()
    if exp<=int(st.get("probe_expected_seen",0)) and (hc.DATA/"td3_offline_probe.json").exists(): return
    if exp<=0: return
    try:
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_td3_probe.py"),"--once"],timeout=600)
        st["probe_expected_seen"]=exp; st["probe_available_count"]=exp; save_state(st)
    except Exception as e:
        log(f"PROBE_REFRESH_FAIL {type(e).__name__}: {e}")

def final_stage(st):
    if st["stages"].get("stage5_final_delivery",{}).get("status")=="done": return
    log("FINAL_PIPELINE_START")
    try:
        if not (hc.ROOT/"scripts/hp_plots.py").exists() or not (hc.ROOT/"scripts/hp_final_report.py").exists() or not (hc.ROOT/"scripts/hp_td3_probe.py").exists():
            log("FINAL_SCRIPTS_NOT_READY (hp_plots.py/hp_final_report.py/hp_td3_probe.py missing)"); return
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_td3_probe.py"),"--once"],timeout=600)
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_plots.py"),"--all"],timeout=1800)
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_final_report.py")],timeout=1800)
        keys=["K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","final_status","reports","data","plots","scripts","configs/config.json","audit","stages",
              "T1","T2","S3","S4","BASELINE_REGISTRY.md","CONFIG_AUDIT.md","README.md","REPRODUCE.md","EXPERIMENT_STATE.md","RECOVERY_LOG.md","monitor/latest.md","progress.json"]
        keys=[k for k in keys if (hc.ROOT/k).exists()]
        res=push("stage5_final_delivery","K11-A-TD3-SAC-Hyperparam Stage5 FINAL: final report (conclusions+analyses+baseline recommendations), Figures1-7 (PNG300dpi+PDF+source CSV+scripts), TD3 offline collapse diagnostics, SAC temperature diagnostics, config audit, checkpoint manifest, acceptance checklist (training-only)",keys,
                 verify=["K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","final_status/acceptance_checklist.json","final_status/checkpoint_manifest.json","final_status/final_audit.json"])
        ver={"time":hc.now_bjt(),"stage":"stage5_final_delivery","commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified"))}
        hc.write_json_atomic(hc.FINAL/"GITHUB_VERIFY.json",ver)
        hc.write_json_atomic(hc.FINAL/"FINAL_PUSHED.json",{"time":hc.now_bjt(),"stage":"stage5_final_delivery","all_done":True,"commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified"))})
        run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_final_report.py"),"--post-push"],timeout=600)
        keys2=["final_status/GITHUB_VERIFY.json","final_status/FINAL_PUSHED.json","final_status/acceptance_checklist.json","final_status/ACCEPTANCE_CHECKLIST.md","final_status/final_audit.json","final_status/FINAL_AUDIT.md","final_status/completion_manifest.json"]
        res2=push("stage5b_final_verification_record","K11-A-TD3-SAC-Hyperparam Stage5b: record remote-verified final delivery commit and final post-push acceptance/audit",keys2,verify=["final_status/GITHUB_VERIFY.json","final_status/acceptance_checklist.json"])
        ver["stage5b_commit"]=res2.get("commit"); ver["stage5b_remote_verified"]=bool(res2.get("remote_verified"))
        hc.write_json_atomic(hc.FINAL/"GITHUB_VERIFY.json",ver)
        st["stages"]["stage5_final_delivery"]={"status":"done","time":hc.now_bjt(),"commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified"))}
        st["stages"]["stage5b_final_verification_record"]={"status":"done","time":hc.now_bjt(),"commit":res2.get("commit")}
        save_state(st)
        hc.write_json_atomic(hc.OPS/"PIPELINE_DONE.json",{"time":hc.now_bjt(),"all_done":True,"results_commit":res.get("commit"),"verify_commit":res2.get("commit")})
        log("FINAL_DELIVERY_PUSHED "+json.dumps({"commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"verify_commit":res2.get("commit")}))
    except Exception as e:
        st["stages"]["stage5_final_delivery"]={"status":"failed","time":hc.now_bjt(),"error":str(e)[:1000]}
        st["errors"].append({"time":hc.now_bjt(),"stage":"stage5_final_delivery","error":str(e)[:1000]}); save_state(st)
        log(f"FINAL_FAIL {type(e).__name__}: {e}"); raise

def run_once():
    hc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: log("ANOTHER PIPELINE HOLDS LOCK"); return 3
    st=load_state(); st["pid"]=os.getpid()
    try:
        for t in hc.CONFIG["tasks"]:
            tid=t["id"]; rows=task_rows(t)
            for ms in t["milestones"]:
                if rows>=int(ms):
                    try: export_and_push_stage(tid,int(ms),st)
                    except Exception: pass
            if task_done(t):
                try: export_and_push_final(tid,st)
                except Exception: pass
        try: refresh_td3_probe(st)
        except Exception as e: log(f"PROBE_REFRESH_EXC {type(e).__name__}: {e}")
        st["readiness"]={t["id"]:{"rows":task_rows(t),"done":task_done(t)} for t in hc.CONFIG["tasks"]}
        prereq=[f"task_{t['id']}_final" for t in hc.CONFIG["tasks"]]
        if all(st["stages"].get(x,{}).get("status")=="done" for x in prereq):
            try: final_stage(st)
            except Exception: pass
        save_state(st)
        return 0
    finally:
        save_state(st)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--once",action="store_true"); ap.add_argument("--interval",type=int,default=120); args=ap.parse_args()
    if args.once: return run_once()
    while True:
        if (hc.OPS/"STOP_PIPELINE").exists(): log("STOP_PIPELINE detected; exiting"); break
        try: run_once()
        except Exception as e: log(f"PIPELINE EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
        time.sleep(args.interval)
    return 0
if __name__=="__main__": sys.exit(main())
