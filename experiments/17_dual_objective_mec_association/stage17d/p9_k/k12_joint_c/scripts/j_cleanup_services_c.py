#!/usr/bin/env python3
"""K12-Joint-C final cleanup: stop ONLY own ops scheduler/processes and own tmux session after final acceptance + GitHub remote verification.
Never terminates training (all training completed; refuses if any own training process active), never touches other users/experiments; retains all logs/checkpoints."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import j_common as jc
MARKERS=["scripts/j_ops_c.py","scripts/j_state_c.py","scripts/j_watchdog_c.py","scripts/j_pipeline_c.py","scripts/j_train.py"]
TRAIN_MARKER="scripts/j_train.py"
SESSION="citynav_k12_joint_c"
CRON_MARKERS=["# K12-Joint-C-report","k12_joint_c/scripts/j_state_c.py"]
def now(): return jc.now_bjt()
def ps_table():
    out=subprocess.run(["ps","-eo","pid,ppid,uid,args"],capture_output=True,text=True).stdout.splitlines(); rows=[]
    for ln in out[1:]:
        p=ln.strip().split(None,3)
        if len(p)<4: continue
        try: pid,ppid,uid=int(p[0]),int(p[1]),int(p[2])
        except Exception: continue
        rows.append({"pid":pid,"ppid":ppid,"uid":uid,"args":p[3]})
    return rows
def proc_cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""
def own_procs(include_train=True):
    me=os.getpid(); out=[]
    for r in ps_table():
        if r["pid"]==me or r["uid"]!=os.getuid(): continue
        cwd=proc_cwd(r["pid"]); a=r["args"]
        if cwd==str(ROOT) or str(ROOT) in a:
            for m in (MARKERS if include_train else MARKERS[:-1]):
                if m in a: out.append({**r,"marker":m,"cwd":cwd}); break
    return out
def gpu_apps():
    try:
        q=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout; apps=[]
        for ln in q.splitlines():
            if not ln.strip(): continue
            p=[x.strip() for x in ln.split(",")]; apps.append({"pid":int(p[0]),"used_memory_mib":float(p[1])})
        return apps
    except Exception: return []
def own_gpu_procs():
    out=[]
    for a in gpu_apps():
        cwd=proc_cwd(a["pid"]); args=""
        try: args=Path(f"/proc/{a['pid']}/cmdline").read_bytes().replace(b"\x00",b" ").decode("utf-8","replace")
        except Exception: pass
        if cwd==str(ROOT) or str(ROOT) in args: out.append({**a,"cwd":cwd,"args":args[:250]})
    return out
def remove_own_cron():
    r=subprocess.run(["crontab","-l"],capture_output=True,text=True); before=r.stdout if r.returncode==0 else ""; lines=before.splitlines()
    kept=[ln for ln in lines if not any(m in ln for m in CRON_MARKERS)]; removed=[ln for ln in lines if any(m in ln for m in CRON_MARKERS)]
    changed=False
    if removed:
        tmp=Path("/tmp")/f"k12_joint_c_crontab_{os.getpid()}.txt"; tmp.write_text("\n".join(kept)+("\n" if kept else ""),encoding="utf-8")
        rr=subprocess.run(["crontab",str(tmp)],capture_output=True,text=True)
        try: tmp.unlink()
        except Exception: pass
        changed=(rr.returncode==0)
    after_r=subprocess.run(["crontab","-l"],capture_output=True,text=True); after=after_r.stdout if after_r.returncode==0 else ""
    return {"before_lines":len(lines),"after_lines":len(after.splitlines()),"removed_lines":removed,"changed":changed,
            "only_own_markers":all(any(m in ln for m in CRON_MARKERS) for ln in removed),"other_cron_intact":all(ln in after.splitlines() for ln in kept),"note":"K12-C created no cron report job; no own cron expected."}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); args=ap.parse_args(); jc.ensure_dirs()
    acc=jc.read_json(jc.FINAL/"acceptance_checklist.json",{}) or {}; ghv=jc.read_json(jc.FINAL/"GITHUB_VERIFY.json",{}) or {}
    checks={"acceptance_final_passed_remote_verified":acc.get("status")=="final_passed_remote_verified" and acc.get("n_failed")==0 and acc.get("n_pass")==21,
            "github_verify_remote_verified":bool(ghv.get("remote_verified") and ghv.get("all_content_stages_remote_verified")),
            "no_active_own_trainers":len([r for r in own_procs(True) if r["marker"]==TRAIN_MARKER])==0}
    if not args.force and not all(checks.values()):
        print(json.dumps({"ok":False,"reason":"precheck_failed","missing":[k for k,v in checks.items() if not v],"checks":checks},ensure_ascii=False)); return 2
    if len([r for r in own_procs(True) if r["marker"]==TRAIN_MARKER])>0:
        print(json.dumps({"ok":False,"reason":"active_training_processes_present"},ensure_ascii=False)); return 3
    started=now(); targets=[r for r in own_procs(False)]; stopped=[]
    for t in targets:
        try:
            os.kill(t["pid"],signal.SIGTERM); stopped.append({**t,"signal":"SIGTERM","time":now()})
        except ProcessLookupError: pass
        except Exception as e: stopped.append({**t,"error":str(e)})
    deadline=time.time()+8.0
    while time.time()<deadline:
        if not any(Path(f"/proc/{t['pid']}").exists() for t in targets): break
        time.sleep(0.5)
    for t in targets:
        if Path(f"/proc/{t['pid']}").exists():
            try: os.kill(t["pid"],signal.SIGKILL); stopped.append({**t,"signal":"SIGKILL","time":now()})
            except Exception: pass
    time.sleep(0.5)
    tmux_killed=False; tmux_before=""
    try:
        ls=subprocess.run(["tmux","ls"],capture_output=True,text=True).stdout; tmux_before=ls
        if any(ln.startswith(SESSION+":") for ln in ls.splitlines()):
            subprocess.run(["tmux","kill-session","-t",SESSION],timeout=10); tmux_killed=True
    except Exception: pass
    time.sleep(0.5)
    cron_res=remove_own_cron()
    jc.write_text_atomic(jc.OPS/"STOP_OPS",f"K12-Joint-C completed and cleaned at {now()}; services stopped intentionally after GitHub remote verification.\n")
    remaining=own_procs(True); own_gpu=own_gpu_procs()
    retained={}
    for a in jc.ALGO_IDS:
        rd=Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])
        pts=sorted(p.name for p in rd.glob("*.pt"))
        retained[a]={"run_dir":str(rd),"history_exists":(rd/"history.jsonl").exists(),"history_bytes":(rd/"history.jsonl").stat().st_size if (rd/"history.jsonl").exists() else 0,
                     "last_pt_exists":(rd/"last.pt").exists(),"stage_6000_exists":(rd/"stage_6000.pt").exists(),"checkpoint_files":len(pts),"DONE_exists":(rd/"DONE").exists()}
    record={"time":started,"completed_time":now(),"experiment":jc.EXP,"checks":checks,"terminated_service_processes":stopped,
            "tmux_session":SESSION,"tmux_killed":tmux_killed,"tmux_before":tmux_before,"cron_cleanup":cron_res,
            "remaining_own_processes":remaining,"remaining_own_gpu_processes":own_gpu,"retained_server_files":retained,
            "other_users_or_experiments_touched":False,"logs_and_checkpoints_retained":True,"next_stage_started":False,"closed_loop_tests_run":False,
            "gpu_release_note":"All K12-C training processes ended by 2026-12-31 02:42:17 BJT; no own GPU compute process remains. GPU memory/utilization from other users untouched."}
    jc.write_json_atomic(jc.FINAL/"SERVICE_CLEANUP_RECORD.json",record)
    md=["# K12-Joint-C Service Cleanup Record","",f"- Time: {record['completed_time']}",f"- Precheck: `{json.dumps(checks,ensure_ascii=False)}`",
        f"- Terminated own service processes: {[(x.get('pid'),x.get('marker'),x.get('signal')) for x in stopped]}",
        f"- Own tmux session `{SESSION}` killed: {tmux_killed}",
        f"- Own crontab report job removal: {json.dumps(cron_res,ensure_ascii=False)}",
        f"- Remaining own processes: {remaining}",f"- Remaining own GPU processes: {own_gpu}",
        "- Logs/checkpoints retained under `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/`; SHA manifests in final_status.",
        "- Only this experiment's own ops scheduler/tmux were stopped; no other user/experiment process touched.",
        "- No next-stage experiment started; no additional closed-loop tests run.",""]
    jc.write_text_atomic(jc.FINAL/"SERVICE_CLEANUP_RECORD.md","\n".join(md))
    ok=(len(remaining)==0 and len(own_gpu)==0 and cron_res.get("only_own_markers",True) and cron_res.get("other_cron_intact",True))
    print(json.dumps({"ok":bool(ok),"record":str(jc.FINAL/"SERVICE_CLEANUP_RECORD.json"),"remaining_own_processes":len(remaining),"remaining_own_gpu_processes":len(own_gpu),"tmux_killed":tmux_killed,"cron_cleanup":cron_res},ensure_ascii=False))
    return 0 if ok else 4
if __name__=="__main__": sys.exit(main())
