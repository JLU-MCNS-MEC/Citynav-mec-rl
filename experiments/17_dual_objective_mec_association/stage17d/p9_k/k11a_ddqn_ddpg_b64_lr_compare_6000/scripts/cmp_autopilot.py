#!/usr/bin/env python3
"""Independent autopilot for K11-A-DDQN-DDPG-B64-LR-Compare-6000.
Handles per-milestone/per-task/final analysis, audit, plots, report, selective GitHub pushes with remote verification, and own-service cleanup.
Never touches other experiments/users; never force-pushes; never adds '.'.
"""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc
import bb_git_push as gp

ROOT=bc.ROOT; OPS=bc.OPS; LOGS=bc.LOGS; PY=bc.PY
STATE_P=OPS/"autopilot_state.json"; HB_P=OPS/"autopilot_heartbeat.json"; LOCK_P=OPS/"autopilot.lock"; PID_P=OPS/"autopilot.pid"
STOP_P=OPS/"STOP_AUTOPILOT"; LOG_P=LOGS/"autopilot.log"
FINAL=bc.FINAL; REPORT_NAME="K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md"
MANIFEST_NAME="K11A_DDQN_DDPG_B64_LR_COMPARE_6000_COMPLETION_MANIFEST.json"
REPO_URL="https://github.com/JLU-MCNS-MEC/Citynav-mec-rl"
BRANCH=bc.CONFIG["branch"]
REPO=bc.REPO; REL=str(ROOT.relative_to(REPO))
TASK_KEYS=["D1","D2","D3","D4"]
LOCAL_DIR={"D1":"ddqn_5e5","D2":"ddpg_5e5","D3":"ddqn_1e3","D4":"ddpg_1e3"}
STAGE_MILESTONES={"D1":[],"D2":[],"D3":[1000,2000,3000,4000,5000],"D4":[1000,2000,3000,4000,5000]}

def log(msg):
    line=f"{bc.now_bjt()} {msg}"
    try:
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)

def rec(msg):
    try:
        with open(LOGS/"RECOVERY_LOG.md","a",encoding="utf-8") as f: f.write(f"- {bc.now_bjt()} AUTOPILOT {msg}\n")
    except Exception: pass
    log(msg)

def save_state(st):
    st["updated_at"]=bc.now_bjt(); st["updated_epoch"]=time.time()
    bc.write_json_atomic(STATE_P,st)
    bc.write_json_atomic(HB_P,{"time":bc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":st.get("status"),"phase":st.get("phase"),"last_push":st.get("last_push")})

def run(args,timeout=1800):
    r=subprocess.run([PY,"-I"]+args,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    return r.returncode,r.stdout,r.stderr

def run_json(args,timeout=1800):
    rc,out,err=run(args,timeout)
    parsed=None
    for ln in reversed((out or "").strip().splitlines()):
        ln=ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try: parsed=json.loads(ln); break
            except Exception: pass
    return rc,parsed,(out or "")[-2000:],(err or "")[-2000:]

def sync_recovery_log():
    src=LOGS/"RECOVERY_LOG.md"
    if not src.exists():
        bc.write_text_atomic(src,"# K11-A-DDQN-DDPG-B64-LR-Compare-6000 Recovery Log\n")
    bc.write_text_atomic(ROOT/"RECOVERY_LOG.md",src.read_text(encoding="utf-8"))

def refresh_report(trigger):
    rc,out,err=run([str(ROOT/"scripts/cmp_state.py"),"--report","--trigger",trigger],timeout=180)
    if rc!=0: log(f"state report rc={rc} err={err[-500:]}")
    return rc==0

def record_push(stage,res):
    sp=OPS/"push_status.json"; prev={}
    if sp.exists():
        try: prev=json.loads(sp.read_text())
        except Exception: prev={}
    stages=dict(prev.get("stages") or {}); stages[stage]=res
    obj={"last_stage":stage,"last_commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"time":bc.now_bjt(),"stages":stages}
    bc.write_json_atomic(sp,obj)
    bc.write_json_atomic(ROOT/"monitor/git_push_status.json",obj)

def _prefix_key(k):
    k=str(k).lstrip("/")
    return k if (k==REL or k.startswith(REL+"/")) else f"{REL}/{k}"

def push(stage,message,keys,verify_keys=None,max_attempts=5):
    keys=[_prefix_key(k) for k in keys]
    verify_keys=[_prefix_key(k) for k in verify_keys] if verify_keys else None
    missing=[k for k in keys if not (REPO/k).exists()]
    if missing:
        raise RuntimeError(f"push {stage}: missing keys {missing}")
    res=gp.commit_and_push(message,keys,max_attempts=max_attempts,verify_files=verify_keys)
    record_push(stage,res)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} remote_verified={res.get('remote_verified')} files={res.get('files_count')} method={res.get('push_method')}")
    return res

def rows(tid):
    t=bc.TASK_BY_ID[tid]; p=Path(t["run_dir"])/"history.jsonl"
    return bc.count_lines(p) if p.exists() else 0

def task_done(tid,state):
    t=bc.TASK_BY_ID[tid]; rd=Path(t["run_dir"])
    if not ((rd/"DONE").exists() and rows(tid)==6000): return False
    d=(state.get("tasks") or {}).get(tid,{}) or {}
    if d.get("status")=="done": return True
    # DONE file + 6000 rows and process not alive => finished
    return not bc.pid_alive(d.get("pid"),"bb_train.py")

def base_monitor_keys():
    return ["monitor/latest.md","monitor/progress.json","monitor/report_state.json","monitor/git_push_status.json","progress.json","RECOVERY_LOG.md"]

def handle_milestones(st,state):
    for tid in ["D3","D4"]:
        done_set=st["milestones_done"].setdefault(tid,[])
        for ms in STAGE_MILESTONES[tid]:
            ks=str(ms)
            if ks in [str(x) for x in done_set]: continue
            n=rows(tid)
            if n<ms: continue
            st["phase"]=f"stage_{tid}_{ms}"; save_state(st)
            rc,out,err=run([str(ROOT/"scripts/cmp_stage.py"),"--task",tid,"--milestone",str(ms)],timeout=600)
            if rc!=0:
                log(f"stage {tid} {ms} FAILED rc={rc} err={err[-800:]}"); st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":f"stage_{tid}_{ms}","error":err[-800:]}); save_state(st); return
            refresh_report(f"autopilot_stage_{tid}_{ms}"); sync_recovery_log()
            t=bc.TASK_BY_ID[tid]
            keys=[f"reports/STAGE_{tid}_EP{ms}.md",f"data/stage_{tid}_ep{ms}.json","data/stage_milestones.csv",
                  f"plots/stage_{tid}_ep{ms}_curves.png",f"plots/stage_{tid}_ep{ms}_curves.pdf",f"plots/source/stage_{tid}_ep{ms}_curves_source.csv"]+base_monitor_keys()
            try:
                res=push(f"stage_{tid}_ep{ms}",f"K11-A-DDQN-DDPG-B64-LR-Compare-6000 Stage {tid} Ep{ms}: stage report, metrics and curves (training-only)",keys,
                         verify_keys=[f"reports/STAGE_{tid}_EP{ms}.md",f"data/stage_{tid}_ep{ms}.json",f"plots/stage_{tid}_ep{ms}_curves.png"])
            except Exception as e:
                log(f"stage push {tid} {ms} exception {type(e).__name__}: {e}"); st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":f"stage_{tid}_{ms}_push","error":str(e)[-800:]}); save_state(st); return
            done_set.append(ms)
            st["last_push"]={"stage":f"stage_{tid}_ep{ms}","commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"time":bc.now_bjt()}
            rec(f"Stage push {tid} Ep{ms} commit={res.get('commit')} remote_verified={res.get('remote_verified')}")
            save_state(st)

def handle_task_finals(st,state):
    for tid in TASK_KEYS:
        if tid in st["tasks_final_done"]: continue
        if not task_done(tid,state): continue
        t=bc.TASK_BY_ID[tid]; ldir=LOCAL_DIR[tid]
        st["phase"]=f"task_final_{tid}"; save_state(st)
        log(f"TASK_FINAL start {tid}")
        rc,parsed,out,err=run_json([str(ROOT/"scripts/cmp_audit.py"),"--task",tid],timeout=1800)
        if rc!=0 or not parsed or not (parsed.get("tasks",{}).get(tid,{}) or {}).get("pass"):
            log(f"TASK_FINAL audit {tid} failed rc={rc} parsed={parsed} err={err[-800:]}")
            st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":f"task_final_audit_{tid}","error":(err or str(parsed))[-800:]}); save_state(st); return
        rc,parsed2,out,err=run_json([str(ROOT/"scripts/cmp_stage.py"),"--task",tid,"--milestone","6000"],timeout=600)
        if rc!=0:
            log(f"TASK_FINAL stage {tid} failed rc={rc} err={err[-800:]}"); st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":f"task_final_stage_{tid}","error":err[-800:]}); save_state(st); return
        refresh_report(f"autopilot_task_final_{tid}"); sync_recovery_log()
        keys=[ldir, f"reports/TASK_{tid}_EP6000_FINAL.md", f"reports/STAGE_{tid}_EP6000.md",
              f"data/stage_{tid}_ep6000.json","data/stage_milestones.csv",
              f"plots/stage_{tid}_ep6000_curves.png",f"plots/stage_{tid}_ep6000_curves.pdf",
              f"plots/source/stage_{tid}_ep6000_curves_source.csv"]+base_monitor_keys()
        try:
            res=push(f"task_{tid}_final",f"K11-A-DDQN-DDPG-B64-LR-Compare-6000 Task {tid} FINAL: complete logs/export, metrics, curves and task report (6000/6000, training-only)",keys,
                     verify_keys=[f"reports/TASK_{tid}_EP6000_FINAL.md",f"{ldir}/training_audit.json",f"{ldir}/history.jsonl.gz",f"{ldir}/checkpoint_manifest.csv"])
        except Exception as e:
            log(f"task final push {tid} exception {type(e).__name__}: {e}"); st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":f"task_final_push_{tid}","error":str(e)[-800:]}); save_state(st); return
        st["tasks_final_done"][tid]={"time":bc.now_bjt(),"commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"rows":6000}
        st["last_push"]={"stage":f"task_{tid}_final","commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"time":bc.now_bjt()}
        rec(f"Task final push {tid} commit={res.get('commit')} remote_verified={res.get('remote_verified')}")
        save_state(st)

def own_training_procs():
    out=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            cmd=(p/"cmdline").read_bytes().replace(b"\0",b" ").decode("utf-8","replace")
        except Exception: continue
        if str(ROOT/"scripts/bb_train.py") in cmd and "cmp_autopilot.py" not in cmd: out.append({"pid":int(p.name),"cmd":cmd.strip()[:220]})
    return out

def remove_own_cron():
    marker="K11-A-DDQN-DDPG-LR-Compare-6000-report"
    r=subprocess.run(["crontab","-l"],capture_output=True,text=True)
    if r.returncode!=0: return {"ok":False,"error":r.stderr[-300:],"removed":[]}
    lines=r.stdout.splitlines(); kept=[]; removed=[]
    for ln in lines:
        if marker in ln: removed.append(ln)
        else: kept.append(ln)
    if removed:
        newtxt="\n".join(kept)+("\n" if kept else "")
        w=subprocess.run(["crontab","-"],input=newtxt,text=True,capture_output=True)
        return {"ok":w.returncode==0,"removed":removed,"kept_count":len(kept),"error":w.stderr[-300:]}
    return {"ok":True,"removed":[],"kept_count":len(kept),"note":"no matching cron line"}

def cleanup_services():
    # Never kill training; all must be finished/absent.
    alive_train=own_training_procs()
    if alive_train: return {"ok":False,"reason":"own training still alive; refuse cleanup","own_training_alive":alive_train}
    bc.write_text_atomic(OPS/"STOP_OPS","stop requested at "+bc.now_bjt()+"\n")
    bc.write_text_atomic(OPS/"STOP_WATCHDOG","stop requested at "+bc.now_bjt()+"\n")
    pids={}
    for name in ("ops","watchdog"):
        try: pids[name]=int((OPS/f"{name}.pid").read_text().strip())
        except Exception: pids[name]=None
    deadline=time.time()+75
    while time.time()<deadline:
        if not any(bc.pid_alive(pids.get(n),"cmp_") for n in ("ops","watchdog")): break
        time.sleep(3)
    term=[]
    for name,script in [("ops","cmp_ops.py"),("watchdog","cmp_watchdog.py")]:
        pid=pids.get(name)
        if bc.pid_alive(pid,script):
            try:
                cmd=Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0",b" ").decode("utf-8","replace")
                if str(ROOT/"scripts"/script) in cmd:
                    os.kill(pid,15); term.append(pid); time.sleep(2)
            except Exception: pass
    time.sleep(2)
    alive={n:bc.pid_alive(pids.get(n),"cmp_") for n in ("ops","watchdog")}
    cron=remove_own_cron()
    obj={"time":bc.now_bjt(),"ok":(not any(alive.values())) and bool(cron.get("ok")),
         "stop_flags":["STOP_OPS","STOP_WATCHDOG"],"pids_at_request":pids,"alive_after":alive,"sigterm_after_stop_flag":term,
         "own_training_alive":own_training_procs(),"crontab_cleanup":cron,
         "note":"Own services only stopped after all 4 trainings complete; no other users/experiments touched; training processes never killed."}
    bc.write_json_atomic(FINAL/"services_cleaned.json",obj)
    rec(f"SERVICES_CLEANUP ok={obj['ok']} alive={alive} crontab_removed={len(cron.get('removed',[]))} sigterm={term}")
    return obj

def final_pipeline(st):
    st["phase"]="final_pipeline"; save_state(st)
    log("FINAL_PIPELINE start")
    def fail(stage,msg):
        log(f"FINAL_PIPELINE FAIL stage={stage}: {msg}")
        st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":stage,"error":msg[-1500:]}); st["phase"]="final_error"; save_state(st)
    rc,parsed,out,err=run_json([str(ROOT/"scripts/cmp_audit.py"),"--task","all"],timeout=3600)
    if rc!=0 or not parsed or not all((parsed.get("tasks",{}).get(t,{}) or {}).get("pass") for t in TASK_KEYS):
        fail("final_audit_all",f"rc={rc} parsed={parsed} err={err[-800:]}"); return False
    for script,timeout in [("cmp_analysis.py",1800),("cmp_plots.py",1800),("cmp_report.py",600)]:
        st["phase"]=f"final_{script}"; save_state(st)
        rc,out,err=run([str(ROOT/"scripts"/script)],timeout=timeout)
        if rc!=0: fail(script,f"rc={rc} err={err[-1200:]}"); return False
        log(f"FINAL step {script} OK")
    st["phase"]="final_prepare"; save_state(st)
    rc,parsed,out,err=run_json([str(ROOT/"scripts/cmp_finalize.py"),"--stage","prepare"],timeout=600)
    if rc!=0 or not parsed:
        fail("finalize_prepare",f"rc={rc} out={out[-800:]} err={err[-800:]}"); return False
    failed=set(parsed.get("failed") or [])
    log(f"FINAL_PREPARE passed={parsed.get('passed')}/{parsed.get('total')} failed={sorted(failed)}")
    if failed - {"A20"}:
        fail("finalize_prepare_checks",f"unexpected failed checks: {sorted(failed)}"); return False
    refresh_report("autopilot_final_prepare"); sync_recovery_log()
    keys=[ "configs","scripts","data","plots","reports","audit", LOCAL_DIR["D1"], LOCAL_DIR["D2"], LOCAL_DIR["D3"], LOCAL_DIR["D4"],
           "README.md","CONFIG_AUDIT.md","LR_BATCHSIZE_AUDIT.md","lr_batchsize_audit.csv","RESUME_CONTINUITY_AUDIT.md","checkpoint_manifest.csv",
           REPORT_NAME,MANIFEST_NAME,"ACCEPTANCE_CHECKLIST.md","RECOVERY_LOG.md"]+base_monitor_keys()
    st["phase"]="final_push"; save_state(st)
    try:
        res=push("final",f"K11-A-DDQN-DDPG-B64-LR-Compare-6000 Stage4 FINAL: 4 trainings (6000/6000), strict-resume & LR/Batch audits, window stats, stability diagnostics, Figures1-6, final report, manifest, acceptance",keys,
                 verify_keys=[REPORT_NAME,MANIFEST_NAME,"ACCEPTANCE_CHECKLIST.md","LR_BATCHSIZE_AUDIT.md","RESUME_CONTINUITY_AUDIT.md","data/training_window_metrics.csv","data/training_improvement_summary.csv","plots/fig1_ddqn_ddpg_lr_comparison_reward.png","plots/fig6_training_stability_diagnostics.pdf"])
    except Exception as e:
        fail("final_push",f"{type(e).__name__}: {e}"); return False
    # write final remote verification evidence
    urls={"repo":f"{REPO_URL}/tree/{BRANCH}/{REL}","report":f"{REPO_URL}/blob/{BRANCH}/{REL}/{REPORT_NAME}",
          "manifest":f"{REPO_URL}/blob/{BRANCH}/{REL}/{MANIFEST_NAME}","acceptance":f"{REPO_URL}/blob/{BRANCH}/{REL}/ACCEPTANCE_CHECKLIST.md",
          "plots":f"{REPO_URL}/tree/{BRANCH}/{REL}/plots","data":f"{REPO_URL}/tree/{BRANCH}/{REL}/data",
          "audit":f"{REPO_URL}/tree/{BRANCH}/{REL}/audit","results_commit_compare":f"{REPO_URL}/commit/{res.get('commit')}"}
    gh={"remote_verified":bool(res.get("remote_verified")),"results_commit":res.get("commit"),"branch":BRANCH,"verified_at":bc.now_bjt(),
        "push_method":res.get("push_method"),"files_count":res.get("files_count"),"tree_match":res.get("tree_match"),
        "checked_files":[{"path":c.get("path"),"bytes":c.get("bytes"),"match":c.get("match")} for c in (res.get("checked_files") or [])],
        "urls":urls,"message":"Stage4 FINAL results commit pushed and remote-verified against local tree/content SHA."}
    bc.write_json_atomic(FINAL/"final_remote_verified.json",gh)
    st["phase"]="final_confirm"; save_state(st)
    rc,parsed,out,err=run_json([str(ROOT/"scripts/cmp_finalize.py"),"--stage","confirm","--commit",str(res.get("commit"))],timeout=600)
    if rc!=0 or not parsed or not parsed.get("all_pass"):
        fail("finalize_confirm",f"rc={rc} parsed={parsed} err={err[-800:]}"); return False
    log(f"FINAL_CONFIRM all_pass passed={parsed.get('passed')}/{parsed.get('total')}")
    refresh_report("autopilot_final_confirm"); sync_recovery_log()
    mkeys=[MANIFEST_NAME,"ACCEPTANCE_CHECKLIST.md","reports/acceptance_checklist.json","final_status/final_remote_verified.json"]+base_monitor_keys()
    st["phase"]="final_manifest_push"; save_state(st)
    try:
        res2=push("final_manifest","K11-A-DDQN-DDPG-B64-LR-Compare-6000 Stage4 final manifest & acceptance checklist: record remote-verified final results commit",mkeys,
                  verify_keys=[MANIFEST_NAME,"ACCEPTANCE_CHECKLIST.md","final_status/final_remote_verified.json"])
    except Exception as e:
        fail("final_manifest_push",f"{type(e).__name__}: {e}"); return False
    mverify={"remote_verified":bool(res2.get("remote_verified")),"manifest_commit":res2.get("commit"),"results_commit":res.get("commit"),
             "branch":BRANCH,"verified_at":bc.now_bjt(),"urls":urls}
    bc.write_json_atomic(FINAL/"final_manifest_remote_verified.json",mverify)
    # finalize actual status docs
    st["phase"]="final_cleanup"; save_state(st)
    cleanup=cleanup_services()
    st["services_cleaned"]=cleanup
    refresh_report("autopilot_final_complete")
    sync_recovery_log()
    fs=["# FINAL STATUS — K11-A-DDQN-DDPG-B64-LR-Compare-6000","",f"- Finalized (Beijing): {bc.now_bjt()}",
        "- Training: D1/D2/D3/D4 all 6000/6000 completed; audits all pass; fixed LR 5e-5 (D1/D2) and 1e-3 (D3/D4), Batch64.",
        f"- Results commit (remote-verified): `{res.get('commit')}`",
        f"- Final manifest commit (remote-verified): `{res2.get('commit')}`",
        f"- Report: {urls['report']}",f"- Manifest: {urls['manifest']}",f"- Acceptance checklist: {urls['acceptance']}",
        f"- Plots: {urls['plots']}",f"- Data: {urls['data']}",f"- Audit: {urls['audit']}",
        f"- Own services cleanup: ok={cleanup.get('ok')}; alive_after={cleanup.get('alive_after')}; crontab_removed={len((cleanup.get('crontab_cleanup') or {}).get('removed',[]))}",
        "- Scope: training only; no closed-loop/Val-Seen/Dev-300/C1/Test evaluation performed. Prior experiments/users untouched.",""]
    bc.write_text_atomic(ROOT/"FINAL_STATUS.md","\n".join(fs))
    ckeys=["FINAL_STATUS.md","final_status/services_cleaned.json","final_status/final_manifest_remote_verified.json","final_status/final_remote_verified.json"]+base_monitor_keys()
    try:
        res3=push("final_cleanup","K11-A-DDQN-DDPG-B64-LR-Compare-6000 Stage4 final status: remote verification, acceptance completion, own services cleanup",ckeys,
                  verify_keys=["FINAL_STATUS.md","final_status/services_cleaned.json","final_status/final_manifest_remote_verified.json"])
    except Exception as e:
        fail("final_cleanup_push",f"{type(e).__name__}: {e}"); return False
    st["final_done"]=True; st["status"]="completed"; st["phase"]="completed"
    st["final"]={"results_commit":res.get("commit"),"manifest_commit":res2.get("commit"),"cleanup_commit":res3.get("commit"),
                 "urls":urls,"completed_at":bc.now_bjt(),"services_cleaned":cleanup}
    st["last_push"]={"stage":"final_cleanup","commit":res3.get("commit"),"remote_verified":res3.get("remote_verified"),"time":bc.now_bjt()}
    rec(f"FINAL_COMPLETE results_commit={res.get('commit')} manifest_commit={res2.get('commit')} cleanup_commit={res3.get('commit')} cleanup_ok={cleanup.get('ok')}")
    save_state(st)
    return True

def main():
    OPS.mkdir(parents=True,exist_ok=True); LOGS.mkdir(parents=True,exist_ok=True)
    lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER AUTOPILOT HOLDS LOCK",flush=True); return 3
    PID_P.write_text(str(os.getpid())+"\n")
    sync_recovery_log()
    if not (ROOT/"monitor/git_push_status.json").exists():
        sp=OPS/"push_status.json"
        if sp.exists():
            try: bc.write_json_atomic(ROOT/"monitor/git_push_status.json",json.loads(sp.read_text()))
            except Exception: pass
    st={}
    if STATE_P.exists():
        try: st=json.loads(STATE_P.read_text())
        except Exception: st={}
    st.setdefault("started_at",bc.now_bjt()); st.setdefault("milestones_done",{}); st.setdefault("tasks_final_done",{})
    st.setdefault("errors",[]); st.setdefault("status","running"); st.setdefault("phase","init")
    if st.get("final_done"):
        log("FINAL already done; exiting"); return 0
    st["pid"]=os.getpid(); save_state(st)
    log(f"AUTOPILOT START pid={os.getpid()}")
    interval=120
    while True:
        try:
            if STOP_P.exists():
                log("STOP_AUTOPILOT detected; exiting"); break
            state=bc.read_json(OPS/"state.json",{}) or {}
            st["status"]="running"; save_state(st)
            handle_milestones(st,state)
            handle_task_finals(st,state)
            if all(tid in st["tasks_final_done"] for tid in TASK_KEYS) and not st.get("final_done"):
                ok=final_pipeline(st)
                if ok: log("AUTOPILOT COMPLETE"); break
            save_state(st)
        except Exception as e:
            log(f"AUTOPILOT LOOP EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            st.setdefault("errors",[]).append({"time":bc.now_bjt(),"stage":"loop_exception","error":f"{type(e).__name__}: {e}"})
            try: save_state(st)
            except Exception: pass
        time.sleep(interval)
    return 0

if __name__=="__main__": sys.exit(main())
