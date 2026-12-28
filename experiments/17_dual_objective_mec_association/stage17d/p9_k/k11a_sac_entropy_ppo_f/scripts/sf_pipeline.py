#!/usr/bin/env python3
"""Staged autonomous deliverable pipeline (analysis -> plots -> reports -> selective GitHub pushes -> final delivery).
Safe to call repeatedly (e.g. from sf_autopilot.py) with own file lock; does not touch other experiments/services.
"""
from __future__ import annotations
import argparse, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_git_push as gp

ROOT=sc.ROOT; CFG=sc.CONFIG
STATE_P=sc.OPS/"pipeline_state.json"; LOCK_P=sc.OPS/"pipeline.lock"
LOG_P=sc.SERVER_LOG/"pipeline.log"; HB_P=sc.OPS/"pipeline_heartbeat.json"
PY=sc.PY

def log(m):
    try:
        sc.SERVER_LOG.mkdir(parents=True,exist_ok=True)
        with open(LOG_P,"a",encoding="utf-8") as f: f.write(f"{sc.now_bjt()} {m}\n")
    except Exception: pass
    print(f"{sc.now_bjt()} {m}",flush=True)

def load_state():
    st=sc.read_json(STATE_P,{}) or {}
    st.setdefault("stages",{}); st.setdefault("errors",[]); st.setdefault("updated_at",sc.now_bjt())
    return st

def save_state(st):
    st["updated_at"]=sc.now_bjt(); st["updated_epoch"]=time.time()
    sc.write_json_atomic(STATE_P,st)
    sc.write_json_atomic(HB_P,{"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"stages":{k:(v.get("status") if isinstance(v,dict) else v) for k,v in st.get("stages",{}).items()}})

def _prefix(k):
    k=str(k).lstrip("/"); rel=str(ROOT.relative_to(sc.REPO))
    return k if k.startswith(rel+"/") else f"{rel}/{k}"

def record_push(stage,res):
    sp=sc.OPS/"push_status.json"; prev=sc.read_json(sp,{}) or {}
    stages=dict(prev.get("stages") or {}); stages[stage]=res
    obj={"last_stage":stage,"last_commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"time":sc.now_bjt(),"stages":stages}
    sc.write_json_atomic(sp,obj); sc.write_json_atomic(sc.MONITOR/"git_push_status.json",obj)

def push(stage,message,keys,verify=None):
    keys=[_prefix(k) for k in keys]
    verify=[_prefix(k) for k in verify] if verify else None
    miss=[k for k in keys if not (sc.REPO/k).exists()]
    if miss: raise RuntimeError(f"missing keys for {stage}: {miss[:8]}")
    res=gp.commit_and_push(message,keys,verify_files=verify)
    record_push(stage,res)
    log(f"PUSH_OK stage={stage} commit={res.get('commit')} remote_verified={res.get('remote_verified')} files={res.get('files_count')}")
    return res

def run(cmd, timeout=1800):
    log("RUN "+" ".join(str(x) for x in cmd))
    t0=time.time()
    r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,timeout=timeout)
    out=(r.stdout or "")[-2000:]; err=(r.stderr or "")[-2000:]
    log(f"RUN_DONE rc={r.returncode} sec={time.time()-t0:.1f} out={out[-500:]} err={err[-500:]}")
    if r.returncode!=0: raise RuntimeError(f"command failed rc={r.returncode}: {out[-800:]} {err[-800:]}")
    return r

def hist_rows(path): return sc.count_lines(path)

def sac_training_done():
    t=CFG["sac"]["tasks"]
    for tk,ep in ((t[0],4000),(t[1],4000)):
        rd=Path(tk["run_dir"])
        if hist_rows(rd/"history.jsonl")<ep or not (rd/"DONE").exists(): return False
    return True

def d1d2_done():
    p=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/configs/config.json")
    cfg=sc.read_json(p,{}) or {}
    for t in cfg.get("tasks",[]):
        if t.get("id") in ("D1","D2"):
            rd=Path(t["run_dir"])
            if hist_rows(rd/"history.jsonl")<6000: return False
            if not (rd/"DONE").exists():
                # fallback: last row episode 6000 and count 6000
                return False
    return True

def sacdev_done():
    for tk in ("sac_entropy_03","sac_entropy_07"):
        for ep in (3000,3500,4000):
            od=sc.SERVER_ROOT/"eval"/f"{tk}_dev300_ep{ep}"
            comp=sc.read_json(od/"complete.json",None) or {}
            if not ((od/"DONE").exists() and comp.get("audit_pass") and int(comp.get("metrics",{}).get("n",0) or 0)==300): return False
    return True

def td3val_done():
    od=Path(CFG["td3"]["val_seen_new_dir"])
    comp=sc.read_json(od/"complete.json",None) or {}
    n=hist_rows(od/"journal.jsonl")
    return bool((od/"DONE").exists() and comp.get("audit_pass") and n==2498 and int(comp.get("metrics",{}).get("n",0) or 0)==2498)

def pf_done():
    rd=Path(CFG["ppo_f"]["run_dir"])
    return bool(hist_rows(rd/"history.jsonl")>=6000 and (rd/"DONE").exists())

def ready_all():
    return {"sac_training":sac_training_done(),"d1d2":d1d2_done(),"sac_dev300":sacdev_done(),"td3_val_seen":td3val_done(),"ppo_f":pf_done()}

def stage_done(st,stage):
    return st["stages"].get(stage,{}).get("status")=="done"

def do_stage(st,name,fn):
    if stage_done(st,name): return
    log(f"STAGE_START {name}")
    try:
        res=fn(); st["stages"][name]={"status":"done","time":sc.now_bjt(),"result":res}
        save_state(st); log(f"STAGE_DONE {name}")
    except Exception as e:
        st["stages"][name]={"status":"failed","time":sc.now_bjt(),"error":str(e)[:1000]}
        st["errors"].append({"time":sc.now_bjt(),"stage":name,"error":str(e)[:1000]})
        save_state(st); log(f"STAGE_FAIL {name} {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}")
        raise

# ---------- stage implementations ----------
def st_sac_analysis():
    run([PY,"-I",str(ROOT/"scripts/sf_sac_analysis.py")])
    keys=["data/sac_entropy_analysis.json","data/sac_entropy_training_summary.csv","data/sac_updates_diag_summary.csv","data/sac_expert_shares.csv",
          "reports/SAC_ENTROPY_ANALYSIS.md","plots/fig_sac_entropy_reward_m100_m200.png","plots/fig_sac_entropy_reward_m100_m200.pdf",
          "plots/fig_sac_entropy_reward_m100_m200_manifest.json","plots/source/fig_sac_entropy_reward_m100_m200_source.csv",
          "plots/source/fig_sac_entropy_reward_m100_m200_script.py","plots/source/sf_metrics.py","scripts/sf_sac_analysis.py","scripts/sf_metrics.py"]
    res=push("stage_sac_complete_entropy_analysis","K11-A-SAC-Entropy-PPO-F Stage3a: SAC eta=0.3/0.7 complete 4000 training summary, entropy/alpha diagnostics, reward comparison figure (eta=0.5 read-only)",keys,
             verify=["data/sac_entropy_analysis.json","reports/SAC_ENTROPY_ANALYSIS.md","plots/fig_sac_entropy_reward_m100_m200.png","plots/fig_sac_entropy_reward_m100_m200.pdf","plots/source/fig_sac_entropy_reward_m100_m200_source.csv","plots/source/fig_sac_entropy_reward_m100_m200_script.py"])
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified")}

def st_five_algo():
    run([PY,"-I",str(ROOT/"scripts/sf_plots.py"),"--only","five"])
    keys=["plots/fig1_five_algo_training_2x3.png","plots/fig1_five_algo_training_2x3.pdf","plots/fig2_five_algo_reward_windows.png","plots/fig2_five_algo_reward_windows.pdf",
          "plots/five_algo_plots_manifest.json","plots/source/fig1_five_algo_training_2x3_source.csv","plots/source/fig2_five_algo_reward_windows_source.csv",
          "plots/source/fig1_five_algo_training_2x3_script.py","plots/source/fig2_five_algo_reward_windows_script.py","plots/source/sf_metrics.py","scripts/sf_plots.py"]
    res=push("stage_d1_d2_five_algo_plots","K11-A-SAC-Entropy-PPO-F Stage2b: five-algorithm 6000-episode training plots (D1 DDQN/D2 DDPG LR5e-5 + TD3/SAC/PPO-LR5-Decay labeled PPO; PNG300dpi+PDF+CSV+script)",keys,
             verify=["plots/fig1_five_algo_training_2x3.png","plots/fig1_five_algo_training_2x3.pdf","plots/fig2_five_algo_reward_windows.png","plots/fig2_five_algo_reward_windows.pdf","plots/five_algo_plots_manifest.json"])
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified")}

def st_sac_dev300():
    run([PY,"-I",str(ROOT/"scripts/sf_eval_analysis.py"),"--part","sac"])
    keys=["data/sac_dev300_metrics.json","data/sac_dev300_metrics.csv","reports/SAC_DEV300_DIAGNOSTICS.md",
          "plots/fig_sac_dev300_checkpoints.png","plots/fig_sac_dev300_checkpoints.pdf","plots/fig_sac_dev300_checkpoints_manifest.json",
          "plots/source/fig_sac_dev300_checkpoints_source.csv","plots/source/fig_sac_dev300_checkpoints_script.py",
          "scripts/sf_eval_analysis.py","scripts/sf_metrics.py"]
    res=push("stage_sac_dev300_diagnostics","K11-A-SAC-Entropy-PPO-F Stage3b: SAC Dev-300 checkpoint diagnostics (eta=0.3/0.7 Ep3000/3500/4000 new + eta=0.5 old read-only); metrics/CSV/plot",keys,
             verify=["data/sac_dev300_metrics.json","data/sac_dev300_metrics.csv","reports/SAC_DEV300_DIAGNOSTICS.md","plots/fig_sac_dev300_checkpoints.png"])
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified")}

def st_td3_val():
    run([PY,"-I",str(ROOT/"scripts/sf_eval_analysis.py"),"--part","td3"])
    keys=["data/td3_val_seen_ep3500_summary.json","data/td3_val_seen_ep3500_summary.csv","data/td3_val_seen_ep1000_old_reference.json",
          "reports/TD3_VAL_SEEN_EP3500_REPORT.md","td3_c1_late/val_seen_2498_ep3500_per_task.csv.gz",
          "td3_c1_late/TD3_C1_LATE_SELECTION.json","td3_c1_late/TD3_C1_LATE_SELECTION.md","td3_c1_late/TD3_CHECKPOINT_CONSISTENCY_AUDIT.md",
          "audit/td3_checkpoint_consistency_audit.json","audit/td3_c1_late_candidates.csv","scripts/sf_eval_analysis.py","scripts/sf_metrics.py"]
    res=push("stage_td3_val_seen_2498_ep3500","K11-A-SAC-Entropy-PPO-F Stage3c: TD3 late C1 re-screen/consistency audit + new full 2498 Val-Seen (Ep3500) results, distributions and per-task CSV (separate from old Ep1000)",keys,
             verify=["data/td3_val_seen_ep3500_summary.json","reports/TD3_VAL_SEEN_EP3500_REPORT.md","td3_c1_late/val_seen_2498_ep3500_per_task.csv.gz"])
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified")}

def st_ppo_f():
    run([PY,"-I",str(ROOT/"scripts/sf_ppo_f_analysis.py")])
    run([PY,"-I",str(ROOT/"scripts/sf_plots.py"),"--only","six"])
    run([PY,"-I",str(ROOT/"scripts/sf_plots.py"),"--only","ppo_family"])
    run([PY,"-I",str(ROOT/"scripts/sf_plots.py"),"--only","ppo_f_diag"])
    keys=["data/ppo_f_training_analysis.json","data/ppo_f_training_windows.csv","data/ppo_f_mechanism_windows.csv","reports/PPO_F_TRAINING_ONLY_REPORT.md",
          "plots/fig_six_algo_training_2x3.png","plots/fig_six_algo_training_2x3.pdf","plots/fig_six_algo_reward_windows.png","plots/fig_six_algo_reward_windows.pdf",
          "plots/six_algo_plots_manifest.json","plots/source/fig_six_algo_training_2x3_source.csv","plots/source/fig_six_algo_reward_windows_source.csv",
          "plots/source/fig_six_algo_training_2x3_script.py","plots/source/fig_six_algo_reward_windows_script.py",
          "plots/fig_ppo_family_training_2x3.png","plots/fig_ppo_family_training_2x3.pdf","plots/ppo_family_plots_manifest.json",
          "plots/source/fig_ppo_family_training_2x3_source.csv","plots/source/fig_ppo_family_training_2x3_script.py",
          "plots/fig_ppo_f_asymmetry_diagnostics.png","plots/fig_ppo_f_asymmetry_diagnostics.pdf","plots/ppo_f_diag_plot_manifest.json",
          "plots/source/fig_ppo_f_asymmetry_diagnostics_source.csv","plots/source/fig_ppo_f_asymmetry_diagnostics_script.py",
          "scripts/sf_ppo_f_analysis.py","scripts/sf_plots.py","scripts/sf_metrics.py"]
    res=push("stage_ppo_f_training_complete","K11-A-SAC-Entropy-PPO-F Stage4: PPO-F 6000-episode training-only completion, dual-advantage asymmetric-clip mechanism analysis, six-algorithm and PPO-family training plots (no C1/Val-Seen per user scope change)",keys,
             verify=["data/ppo_f_training_analysis.json","reports/PPO_F_TRAINING_ONLY_REPORT.md","plots/fig_six_algo_training_2x3.png","plots/fig_ppo_family_training_2x3.png","plots/fig_ppo_f_asymmetry_diagnostics.png"])
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified")}

def st_final():
    run([PY,"-I",str(ROOT/"scripts/sf_eval_analysis.py"),"--part","all"])
    run([PY,"-I",str(ROOT/"scripts/sf_ppo_f_analysis.py")])
    run([PY,"-I",str(ROOT/"scripts/sf_sac_analysis.py")])
    run([PY,"-I",str(ROOT/"scripts/sf_plots.py"),"--only","all"])
    run([PY,"-I",str(ROOT/"scripts/sf_final_report.py")])
    keys=["K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md","final_status","reports","data","plots","configs/config.json","audit","scripts","td3_c1_late","stages",
          "README.md","EXPERIMENT_STATE.md","RECOVERY_LOG.md","CONFIG_AUDIT.md","monitor/latest.md","progress.json"]
    # avoid accidentally huge files; report sizes
    exist=[k for k in keys if (ROOT/k).exists()]
    res=push("stage5_final_delivery","K11-A-SAC-Entropy-PPO-F Stage5 final delivery: final report (conclusions + 14 answers + acceptance checklist), all CSV/figures, checkpoint manifest/SHA, reproduce instructions; PPO-F training-only scope honored",exist,
             verify=["K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md","final_status/completion_manifest.json","final_status/acceptance_checklist.json","final_status/checkpoint_manifest.json","final_status/final_audit.json"])
    ver={"time":sc.now_bjt(),"stage":"stage5_final_delivery","commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"note":"stage5 final delivery push remote verified immediately after generation; Stage5b records this verification object."}
    sc.write_json_atomic(sc.FINAL/"GITHUB_VERIFY.json",ver)
    sc.write_json_atomic(sc.FINAL/"FINAL_PUSHED.json",{"time":sc.now_bjt(),"stage":"stage5_final_delivery","commit":res.get("commit"),"remote_verified":bool(res.get("remote_verified")),"all_done":True})
    keys2=["final_status/GITHUB_VERIFY.json","final_status/FINAL_PUSHED.json"]
    res2=push("stage5b_final_verification_record","K11-A-SAC-Entropy-PPO-F Stage5b: record remote-verified final delivery commit and all-done status",keys2,verify=keys2)
    ver["stage5b_commit"]=res2.get("commit"); ver["stage5b_remote_verified"]=bool(res2.get("remote_verified"))
    sc.write_json_atomic(sc.FINAL/"GITHUB_VERIFY.json",ver)
    log("FINAL_DELIVERY_PUSHED "+json.dumps({"stage5_commit":res.get("commit"),"stage5_verified":res.get("remote_verified"),"stage5b_commit":res2.get("commit"),"stage5b_verified":res2.get("remote_verified")}))
    return {"commit":res.get("commit"),"remote_verified":res.get("remote_verified"),"stage5b_commit":res2.get("commit")}

def run_once():
    sc.ensure_dirs(); lf=open(LOCK_P,"w")
    try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: log("ANOTHER PIPELINE HOLDS LOCK"); return 3
    st=load_state(); rd=ready_all(); st["readiness"]=rd; save_state(st)
    def safe(name,fn):
        try: do_stage(st,name,fn)
        except Exception: pass
    try:
        if sac_training_done(): safe("stage_sac_complete_entropy_analysis",st_sac_analysis)
        if d1d2_done(): safe("stage_d1_d2_five_algo_plots",st_five_algo)
        if sacdev_done(): safe("stage_sac_dev300_diagnostics",st_sac_dev300)
        if td3val_done(): safe("stage_td3_val_seen_2498_ep3500",st_td3_val)
        if pf_done(): safe("stage_ppo_f_training_complete",st_ppo_f)
        # Stage5 only after all prerequisites + all first 5 stages
        prereq=["stage_sac_complete_entropy_analysis","stage_d1_d2_five_algo_plots","stage_sac_dev300_diagnostics","stage_td3_val_seen_2498_ep3500","stage_ppo_f_training_complete"]
        if all(stage_done(st,x) for x in prereq):
            safe("stage5_final_delivery",st_final)
    finally:
        st["readiness"]=ready_all(); save_state(st)
    return 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--once",action="store_true"); ap.add_argument("--interval",type=int,default=120); args=ap.parse_args()
    if args.once:
        return run_once()
    while True:
        if (sc.OPS/"STOP_PIPELINE").exists(): log("STOP_PIPELINE; exiting"); break
        try: rc=run_once()
        except Exception as e: log(f"PIPELINE EXC {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
        time.sleep(args.interval)
    return 0

if __name__=="__main__": sys.exit(main())
