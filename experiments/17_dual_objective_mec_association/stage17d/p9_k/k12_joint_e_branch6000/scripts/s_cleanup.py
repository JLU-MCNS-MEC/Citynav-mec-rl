#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 cleanup: stop ONLY own ops/reporter/watchdog/tmux/temp after final acceptance + GitHub remote verification. Never touch other users/experiments; retain all results/logs/checkpoints."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
MARKERS=["scripts/s_ops.py","scripts/s_reporter.py","scripts/s_watchdog.py"]
WORKER_MARKERS=["scripts/s_eval_worker.py","scripts/j_train.py"]
SESSION="citynav_k12_joint_e_branch6000"
CRON_MARKERS=["# K12-Joint-E-Branch-6000-report","k12_joint_e_branch6000/scripts/s_"]
def now(): return dc.now_bjt()
def ps():
    out=subprocess.run(["ps","-eo","pid,ppid,uid,args"],capture_output=True,text=True).stdout.splitlines(); rows=[]
    for ln in out[1:]:
        p=ln.strip().split(None,3)
        if len(p)<4: continue
        try: pid,ppid,uid=int(p[0]),int(p[1]),int(p[2])
        except Exception: continue
        rows.append({"pid":pid,"ppid":ppid,"uid":uid,"args":p[3]})
    return rows
def cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""
def own_procs(include_worker=True):
    me=os.getpid(); out=[]
    for r in ps():
        if r["pid"]==me or r["uid"]!=os.getuid(): continue
        a=r["args"]; c=cwd(r["pid"])
        if c!=str(dc.ROOT) and str(dc.ROOT) not in a: continue
        mats=MARKERS+WORKER_MARKERS if include_worker else MARKERS
        for m in mats:
            if m in a: out.append({**r,"marker":m,"cwd":c}); break
    return out
def gpu_apps():
    try:
        q=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout; apps=[]
        for ln in q.splitlines():
            if not ln.strip(): continue
            p=[x.strip() for x in ln.split(",")]; apps.append({"pid":int(p[0]),"used_memory_mib":float(p[1])})
        return apps
    except Exception: return []
def own_gpu():
    out=[]
    for a in gpu_apps():
        c=cwd(a["pid"]); args=""
        try: args=Path(f"/proc/{a['pid']}/cmdline").read_bytes().replace(b"\x00",b" ").decode("utf-8","replace")
        except Exception: pass
        if c==str(dc.ROOT) or str(dc.ROOT) in args: out.append({**a,"cwd":c,"args":args[:200]})
    return out
def remove_cron():
    r=subprocess.run(["crontab","-l"],capture_output=True,text=True); before=r.stdout if r.returncode==0 else ""; lines=before.splitlines()
    kept=[ln for ln in lines if not any(m in ln for m in CRON_MARKERS)]; removed=[ln for ln in lines if any(m in ln for m in CRON_MARKERS)]; changed=False
    if removed:
        tmp=Path("/tmp")/f"k12_joint_e_branch6000_crontab_{os.getpid()}.txt"; tmp.write_text("\n".join(kept)+("\n" if kept else ""),encoding="utf-8")
        rr=subprocess.run(["crontab",str(tmp)],capture_output=True,text=True); changed=(rr.returncode==0)
        try: tmp.unlink()
        except Exception: pass
    after_r=subprocess.run(["crontab","-l"],capture_output=True,text=True); after=after_r.stdout if after_r.returncode==0 else ""
    return {"before_lines":len(lines),"after_lines":len(after.splitlines()),"removed_lines":removed,"changed":changed,"only_own_markers":all(any(m in ln for m in CRON_MARKERS) for ln in removed),"other_cron_intact":all(ln in after.splitlines() for ln in kept),"note":"K12-Joint-E-Branch-6000 created no cron job."}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--force",action="store_true"); args=ap.parse_args(); dc.ensure_dirs()
    acc=dc.read_json(dc.FINAL/"acceptance_checklist.json",{}) or {}; ghv=dc.read_json(dc.FINAL/"GITHUB_VERIFY.json",{}) or {}
    workers=[r for r in own_procs(True) if r["marker"] in WORKER_MARKERS]
    checks={"acceptance_final_passed_remote_verified":str(acc.get("status","")).startswith("final_passed") and acc.get("n_failed")==0 and int(acc.get("n_pass",0))>=15,
            "github_verify_remote_verified":bool(ghv.get("remote_verified") and ghv.get("all_content_stages_remote_verified")),
            "no_active_own_eval_workers":len(workers)==0}
    if not args.force and not all(checks.values()):
        print(json.dumps({"ok":False,"reason":"precheck_failed","missing":[k for k,v in checks.items() if not v],"checks":checks,"active_workers":workers},ensure_ascii=False)); return 2
    if workers and not args.force:
        print(json.dumps({"ok":False,"reason":"active_eval_workers_present","workers":workers},ensure_ascii=False)); return 3
    started=now(); targets=[r for r in own_procs(False)]; stopped=[]
    for t in targets:
        try: os.kill(t["pid"],signal.SIGTERM); stopped.append({**t,"signal":"SIGTERM","time":now()})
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
    cron=remove_cron()
    dc.write_text_atomic(dc.OPS/"STOP_OPS",f"K12-Joint-E-Branch-6000 completed and cleaned at {now()}; own services stopped after GitHub remote verification.\n")
    remaining=own_procs(True); og=own_gpu()
    sel=dc.read_json(dc.DEV/"c1_selected_checkpoint.json",{}) or {}
    retained={"algorithms":list(dc.ALGOS),"train_run_dirs":{a:str(dc.CONFIG["algorithms"][a]["run_dir"]) for a in dc.ALGOS},
      "dev300_root":str(dc.SERVER_ROOT/"dev300"),"dev300_jobs_completed":{a:sum(1 for ep in dc.EPS if (dc.server_job_dir("dev300",a,ep)/"DONE").exists()) for a in dc.ALGOS},
      "val_seen_root":str(dc.SERVER_ROOT/"val_seen"),
      "selected_episodes":{a:((sel.get(a) or {}).get("selected_episode") if isinstance(sel.get(a),dict) else None) for a in dc.ALGOS},
      "source_original_k12_joint_e_ddqn_branch_run_dir":"/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch"}
    for a in dc.ALGOS:
        sa=sel.get(a) or ((sel.get("by_algorithm") or {}).get(a) or {})
        ep=sa.get("selected_episode")
        if ep: retained[f"val_seen_done_{a}"]=(dc.server_job_dir("val_seen",a,int(ep))/"DONE").exists()
    rec={"time":started,"completed_time":now(),"experiment":dc.EXP,"checks":checks,"terminated_service_processes":stopped,
         "tmux_session":SESSION,"tmux_killed":tmux_killed,"cron_cleanup":cron,"remaining_own_processes":remaining,
         "remaining_own_gpu_processes":og,"retained_server_files":retained,"other_users_or_experiments_touched":False,
         "logs_and_checkpoints_retained":True,"source_k12_joint_e_untouched":True}
    dc.write_json_atomic(dc.FINAL/"SERVICE_CLEANUP_RECORD.json",rec)
    md=["# K12-Joint-E-Branch-6000 Service Cleanup Record","",f"- Time: {rec['completed_time']}",f"- Precheck: `{json.dumps(checks,ensure_ascii=False)}`",
        f"- Terminated own service processes: {[(x.get('pid'),x.get('marker'),x.get('signal')) for x in stopped]}",
        f"- Own tmux session `{SESSION}` killed: {tmux_killed}",f"- Own crontab removal: {json.dumps(cron,ensure_ascii=False)}",
        f"- Remaining own processes: {remaining}",f"- Remaining own GPU processes: {og}",
        "- All results/step logs/journals/server logs and training checkpoints retained; original K12-Joint-E results untouched; only own ops/reporter/watchdog/tmux stopped; no other user/experiment touched.",""]
    dc.write_text_atomic(dc.FINAL/"SERVICE_CLEANUP_RECORD.md","\n".join(md))
    ok=(len(remaining)==0 and len(og)==0 and cron.get("only_own_markers",True) and cron.get("other_cron_intact",True))
    print(json.dumps({"ok":bool(ok),"record":str(dc.FINAL/"SERVICE_CLEANUP_RECORD.json"),"remaining_own_processes":len(remaining),"remaining_own_gpu_processes":len(og),"tmux_killed":tmux_killed,"cron":cron},ensure_ascii=False)); return 0 if ok else 4
if __name__=="__main__": sys.exit(main())
