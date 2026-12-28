#!/usr/bin/env python3
"""Stop ONLY this experiment's self-owned monitoring/report/scheduler services after full completion.
Never touches other users' processes or other experiments' crontab/watchdog/tmux.
Verifies (a) Stage5b remote verified record present, (b) no active own eval/training worker.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import bc_common as hc
SESSION='citynav_k11a_baseline_completion_td3_width'
CRON_MARK='# K11-A-Baseline-Completion-TD3-Width-report'
OWN_SCRIPTS=['bc_ops.py','bc_watchdog.py','bc_autopilot.py']

def ps_lines():
    out=subprocess.run(['ps','-eo','pid,ppid,args'],capture_output=True,text=True).stdout.splitlines()
    return out

def own_service_pids():
    pids=[]; me=os.getpid()
    for ln in ps_lines():
        parts=ln.strip().split(None,2)
        if len(parts)<3: continue
        try: pid=int(parts[0])
        except Exception: continue
        if pid==me: continue
        args=parts[2]
        if 'python' not in args and '/bin/sh' not in args and 'zsh' not in args and 'bash' not in args: continue
        if not any(s in args for s in OWN_SCRIPTS): continue
        if '/bin/sh' in args or 'zsh' in args or 'bash' in args:
            # wrapper shell must explicitly reference this experiment root
            if str(ROOT) in args: pids.append(pid)
            continue
        try: cwd=os.readlink(f'/proc/{pid}/cwd')
        except Exception: cwd=''
        if cwd==str(ROOT) or str(ROOT) in args: pids.append(pid)
    return sorted(set(pids))

def own_worker_pids():
    out=[]
    for ln in ps_lines():
        if 'bc_eval_worker.py' in ln and str(ROOT) in ln:
            try: out.append(int(ln.split()[0]))
            except Exception: pass
    return sorted(set(out))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--execute',action='store_true'); args=ap.parse_args()
    state=rj=lambda p,d=None: (json.load(open(p)) if Path(p).exists() else d)
    done=state(hc.OPS/'PIPELINE_DONE.json',{}) or {}
    gv=state(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    fp=state(hc.FINAL/'FINAL_PUSHED.json',{}) or {}
    acc=state(hc.FINAL/'acceptance_checklist.json',{}) or {}
    remote_ok=bool(done.get('all_done') and gv.get('remote_verified') is True and fp.get('remote_verified') is True and acc.get('all_mandatory_checks_pass_final') is True)
    workers=own_worker_pids()
    pids=own_service_pids()
    tmux_windows=[]; tmux_exists=False
    try:
        r=subprocess.run(['tmux','list-windows','-t',SESSION,'-F','#{window_index}:#{window_name}:#{window_pid}'],capture_output=True,text=True)
        if r.returncode==0:
            tmux_exists=True; tmux_windows=[x for x in r.stdout.strip().splitlines() if x]
    except Exception: pass
    plan={'time':hc.now_bjt(),'session':SESSION,'remote_ok':remote_ok,'pipeline_done':done,'github_verify':gv,
          'pids_own_services':pids,'active_own_eval_workers':workers,'tmux_exists':tmux_exists,'tmux_windows':tmux_windows,'execute':args.execute}
    if not args.execute:
        print(json.dumps({'dry_run':True,'plan':plan},ensure_ascii=False,indent=1)); return 0
    if not done.get('all_done') or gv.get('remote_verified') is not True or fp.get('remote_verified') is not True:
        print(json.dumps({'ok':False,'error':'refuse cleanup: final remote verification not complete','plan':plan},ensure_ascii=False)); return 2
    if workers:
        print(json.dumps({'ok':False,'error':'refuse cleanup: own eval workers still active','workers':workers},ensure_ascii=False)); return 3
    stopped=[]
    # stop tmux windows by sending Ctrl-C then kill pids; only our session
    if tmux_exists:
        subprocess.run(['tmux','kill-session','-t',SESSION],capture_output=True,text=True)
        stopped.append('tmux_session_killed')
    for p in pids:
        try: os.kill(p,15); stopped.append(f'SIGTERM:{p}')
        except ProcessLookupError: pass
        except Exception as e: stopped.append(f'kill_error:{p}:{type(e).__name__}')
    time.sleep(1)
    for p in pids:
        try: os.kill(p,0); os.kill(p,9); stopped.append(f'SIGKILL:{p}')
        except Exception: pass
    # remove only own report line from crontab; preserve all other lines exactly
    cron_removed=[]; cron_err=None
    try:
        r=subprocess.run(['crontab','-l'],capture_output=True,text=True)
        if r.returncode==0:
            lines=r.stdout.splitlines(); keep=[]
            for ln in lines:
                if CRON_MARK in ln:
                    cron_removed.append(ln)
                else: keep.append(ln)
            if cron_removed:
                proc=subprocess.run(['crontab','-'],input='\n'.join(keep)+('\n' if keep else ''),capture_output=True,text=True)
                if proc.returncode!=0: cron_err=proc.stderr.strip()
        else: cron_err='no crontab or crontab -l failed'
    except Exception as e: cron_err=f'{type(e).__name__}:{e}'
    rec={'time':hc.now_bjt(),'executed':True,'remote_ok_at_start':remote_ok,'stopped':stopped,'pids':pids,'tmux_windows_before':tmux_windows,
         'crontab_removed_lines':cron_removed,'crontab_error':cron_err,'other_lines_preserved':True,
         'note':'Session-level CronCreate job must be cancelled separately by the assistant (edaf7dc4); other experiments/users untouched.'}
    hc.write_json_atomic(hc.FINAL/'SERVICES_CLEANED.json',rec)
    hc.write_json_atomic(hc.ROOT/'SERVICES_CLEANED.json',rec)
    print(json.dumps({'ok':True,'stopped':stopped,'cron_removed':len(cron_removed),'cron_error':cron_err},ensure_ascii=False)); return 0
if __name__=='__main__': sys.exit(main())
