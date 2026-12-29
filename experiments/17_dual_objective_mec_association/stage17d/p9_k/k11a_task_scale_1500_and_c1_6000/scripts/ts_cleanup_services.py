#!/usr/bin/env python3
"""Stop ONLY this experiment's own scheduler/watchdog/autopilot/tmux/crontab report line
after final remote verification; never touches other users/experiments."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
SESSION='citynav_k11a_task_scale_1500_and_c1_6000'
CRON_MARK='# K11-A-Task-Scale-1500x4-And-C1-6000-report'
OWN_SCRIPTS=['ts_ops.py','ts_watchdog.py','ts_autopilot.py','ts_pipeline.py']
WORKER_SCRIPTS=['ts_eval_worker.py','ts_ppo_train.py','ts_sac_train.py','ts_td3_train.py','ts_ddqn_ddpg_train.py','ts_dqn_train.py','b128cl_eval_worker.py']
def ps_lines(): return subprocess.run(['ps','-eo','pid,ppid,args'],capture_output=True,text=True).stdout.splitlines()
def own_pids(scripts):
    out=[]; me=os.getpid()
    for ln in ps_lines()[1:]:
        p=ln.strip().split(None,2)
        if len(p)<3: continue
        try: pid=int(p[0])
        except Exception: continue
        if pid==me: continue
        args=p[2]
        if not any(s in args for s in scripts): continue
        if 'python' in args:
            try: cwd=os.readlink(f'/proc/{pid}/cwd')
            except Exception: cwd=''
            if cwd==str(ROOT) or str(ROOT) in args or any(s in args for s in scripts): out.append((pid,args))
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--execute',action='store_true'); args=ap.parse_args()
    done=hc.read_json(hc.OPS/'PIPELINE_DONE.json',{}) or {}; gv=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}; fp=hc.read_json(hc.FINAL/'FINAL_PUSHED.json',{}) or {}; acc=hc.read_json(hc.FINAL/'acceptance_checklist.json',{}) or {}
    svc=own_pids(OWN_SCRIPTS); workers=own_pids(WORKER_SCRIPTS)
    tmux_exists=False; wins=[]
    r=subprocess.run(['tmux','list-windows','-t',SESSION,'-F','#{window_index}:#{window_name}'],capture_output=True,text=True)
    if r.returncode==0: tmux_exists=True; wins=r.stdout.strip().splitlines()
    plan={'time':hc.now_bjt(),'session':SESSION,'pipeline_done':done,'github_verify':gv,'final_pushed':fp,'acceptance_status':acc.get('status'),'own_services':[{'pid':p,'cmd':c[:160]} for p,c in svc],'active_workers':[{'pid':p,'cmd':c[:160]} for p,c in workers],'tmux_windows':wins}
    if not args.execute:
        print(json.dumps({'dry_run':True,'plan':plan},ensure_ascii=False,indent=1)); return 0
    if not done.get('all_done') or gv.get('remote_verified') is not True or fp.get('remote_verified') is not True:
        print(json.dumps({'ok':False,'error':'refuse cleanup: remote verification not complete','plan':plan},ensure_ascii=False)); return 2
    if workers:
        print(json.dumps({'ok':False,'error':'refuse cleanup: own workers still active','workers':len(workers)},ensure_ascii=False)); return 3
    stopped=[]
    if tmux_exists:
        subprocess.run(['tmux','kill-session','-t',SESSION],capture_output=True,text=True); stopped.append('tmux_session_killed')
    for pid,args in svc:
        try: os.kill(pid,15); stopped.append(f'SIGTERM:{pid}')
        except Exception: pass
    time.sleep(1)
    for pid,args in svc:
        try: os.kill(pid,0); os.kill(pid,9); stopped.append(f'SIGKILL:{pid}')
        except Exception: pass
    cron_removed=[]; cron_err=None; before=[]
    try:
        r=subprocess.run(['crontab','-l'],capture_output=True,text=True)
        if r.returncode==0:
            lines=r.stdout.splitlines(); before=lines; keep=[]
            for ln in lines:
                if CRON_MARK in ln: cron_removed.append(ln)
                else: keep.append(ln)
            if cron_removed:
                pr=subprocess.run(['crontab','-'],input='\n'.join(keep)+('\n' if keep else ''),capture_output=True,text=True)
                if pr.returncode!=0: cron_err=pr.stderr.strip()
        else: cron_err='crontab -l failed or empty'
    except Exception as e: cron_err=f'{type(e).__name__}:{e}'
    rec={'time':hc.now_bjt(),'executed':True,'stopped':stopped,'own_services':plan['own_services'],'tmux_windows_before':wins,'crontab_removed_lines':cron_removed,'crontab_error':cron_err,'other_crontab_lines_preserved':True,
         'note':'Session CronCreate job must be cancelled separately; all other crontab lines/experiments/users untouched.'}
    hc.write_json_atomic(hc.FINAL/'SERVICES_CLEANED.json',rec); hc.write_json_atomic(hc.ROOT/'SERVICES_CLEANED.json',rec)
    print(json.dumps({'ok':True,'stopped':stopped,'cron_removed':len(cron_removed),'cron_error':cron_err},ensure_ascii=False)); return 0
if __name__=='__main__': sys.exit(main())
