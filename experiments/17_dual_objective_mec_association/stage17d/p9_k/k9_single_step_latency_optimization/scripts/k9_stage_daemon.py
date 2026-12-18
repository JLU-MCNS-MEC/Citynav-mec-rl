#!/usr/bin/env python3
"""K9 finalize daemon: waits for all 6 runs DONE (5000 eps each), runs analysis
-> plots -> final reports, publishes content commit A, regenerates reports with
pinned content-commit links, publishes report+manifest commit B, verifies remote B,
writes FINAL_K9_PUBLISHED and STOPGPU. Single instance."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent; K9=HERE.parent; REPO=Path("/home/zhangty/workspaces/Citynav-mec-rl")
LOGD=Path("/data/citynav_mec/logs/p9_k9"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT=Path("/data/citynav_mec/runs/p9_k/k9"); REP=K9/"reports"; DATA=K9/"data"; PLOTS=K9/"plots"
STATE=LOGD/"stage_state.json"; LOCK=LOGD/"stage_daemon.lock"; LOG=LOGD/"stage_daemon.log"
MARKER=LOGD/"FINAL_K9_PUBLISHED"; VERIFY=LOGD/"k9_remote_verify.json"
PY="/home/zhangty/envs/citynav-mec/bin/python"; PUBLISH=HERE/"k9_publish.py"
PREFIX="experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization"
CONFIGS=["K9-A","K9-B"]; ALGOS=["dqn","ddpg","sac"]
FIG_STEMS=["K9_CORE_2X4_M100_TRAINING_CURVES","K9_ACTUAL_TRAINING_REWARD_1X2","K9_FAST_FAILURE_2X3","K9_SR_CONSTRAINT_3X3",
           "K9_PANEL_A_K9A_K9_REF_REWARD_M100","K9_PANEL_B_K9B_K9_REF_REWARD_M100","K9_PANEL_C_K9A_SR_M100","K9_PANEL_D_K9B_SR_M100",
           "K9_PANEL_E_K9A_SUCCESS_SINGLE_STEP_M100","K9_PANEL_F_K9B_SUCCESS_SINGLE_STEP_M100","K9_PANEL_G_K9A_SUCCESS_CUMULATIVE_D_M100","K9_PANEL_H_K9B_SUCCESS_CUMULATIVE_D_M100"]
REQ_REPORTS=["K9_EXPERIMENT_PLAN.md","K9_REWARD_SPEC.md","K9_REWARD_CORRECTNESS_AUDIT.md","K9_EFFECTIVE_CONFIG_MATRIX.md",
             "K9_UNIT_TEST_REPORT.md","K9A_RESULTS_REPORT.md","K9B_RESULTS_REPORT.md","K9_CONVERGENCE_ANALYSIS_REPORT.md",
             "K9_SR_CONSTRAINT_ANALYSIS_REPORT.md","K9_FAST_FAILURE_ANALYSIS_REPORT.md","K9_HISTORICAL_COMPARISON_REPORT.md",
             "K9_GPU_RESOURCE_REPORT.md","K9_FINAL_REPORT.md","K9_COMPLETION_MANIFEST.json",
             "K9_TRAINING_STATISTICS.csv","K9_HISTORICAL_COMPARISON.csv","K9_FAILURE_TYPE_ANALYSIS.csv","K9_LATENCY_DECOMPOSITION.csv"]
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line=f"[{nowstr()}] {m}"
    try:
        with open(LOG,"a") as f: f.write(line+"\n")
    except Exception: pass
    print(line,flush=True)
def load_json(p,default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def run(cmd,timeout=1800):
    env=dict(os.environ); env["PYTHONDONTWRITEBYTECODE"]="1"; env["S17C_THREADS"]="4"
    try:
        p=subprocess.run(cmd,cwd=str(K9),env=env,capture_output=True,text=True,timeout=timeout)
        return p.returncode,(p.stdout or "")[-3000:],(p.stderr or "")[-2000:]
    except subprocess.TimeoutExpired: return 124,"",f"timeout {timeout}s"
    except Exception as e: return 125,"",f"{type(e).__name__}: {e}"
def train_live():
    try: ps=subprocess.run(["ps","-eo","pid,args"],capture_output=True,text=True,timeout=15).stdout
    except Exception: return True
    return any("train_p9k9.py" in ln and "python" in ln for ln in ps.splitlines())
def all_done():
    for cfg in CONFIGS:
        for a in ALGOS:
            out=RUNROOT/cfg/f"D_{a}"; hp=out/"history.jsonl"
            if not (out/"DONE").exists() or not hp.exists(): return False
            try: n=sum(1 for ln in hp.read_text().splitlines() if ln.strip())
            except Exception: return False
            if n!=5000: return False
    return True
def publish(paths,msg):
    cmd=[PY,"-I",str(PUBLISH),"--retries","5","--sleep","15","--message",msg,"--paths"]+paths
    rc,out,err=run(cmd,timeout=1800)
    head=run(["git","rev-parse","HEAD"],timeout=30)[1].strip()
    ok=(rc==0 and "PUSH OK" in out)
    log(f"publish rc={rc} ok={ok} head={head} out={out[-300:]} err={err[-200:]}")
    return ok,head
def verify_remote(commit):
    try:
        p=subprocess.run(["git","ls-remote","origin","refs/heads/exp/citynav-mec-fixed50m-topdown"],cwd=str(REPO),capture_output=True,text=True,timeout=90)
        remote_sha=p.stdout.split()[0] if (p.returncode==0 and p.stdout.strip()) else None
    except Exception: remote_sha=None
    try:
        p=subprocess.run(["git","ls-tree","-r","--name-only",commit],cwd=str(REPO),capture_output=True,text=True,timeout=60)
        paths=set(p.stdout.splitlines()) if p.returncode==0 else set()
    except Exception: paths=set()
    req=[f"reports/{r}" for r in REQ_REPORTS]+["data/K9_M100_SOURCE_DATA.csv","data/K9_STAGE_1000_EPISODE_STATS.csv","data/analysis_summary.json",
         "data/K9_HISTORICAL_COMPARISON.csv" if False else "reports/K9_HISTORICAL_COMPARISON.csv","data/K9_SR_CONSTRAINT_SOURCE_DATA.csv",
         "data/K9_ACTUAL_TRAINING_REWARD_SOURCE_DATA.csv","data/K9_FAST_FAILURE_SOURCE_DATA.csv","data/K9_LATENCY_DECOMPOSITION.csv" if False else "reports/K9_LATENCY_DECOMPOSITION.csv",
         "configs/k9_runs.json","K9-A/configs/k9a_config.json","K9-B/configs/k9b_config.json","scripts/k9_common.py","scripts/train_p9k9.py","scripts/k9_analysis.py","scripts/k9_plots.py","scripts/k9_final_report.py"]
    for stem in FIG_STEMS: req += [f"plots/{stem}.png",f"plots/{stem}.pdf"]
    missing=[f"{PREFIX}/{x}" for x in req if f"{PREFIX}/{x}" not in paths]
    return {"verified_at":nowstr(),"commit":commit,"remote_sha":remote_sha,"remote_matches_commit":bool(remote_sha==commit),"required_paths":len(req),"missing_required_paths":missing,"remote_verified":bool(remote_sha==commit and not missing)}
def main():
    lockf=open(LOCK,"w")
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print("k9 stage daemon already running"); return 3
    Path(LOGD/"stage_daemon.pid").write_text(str(os.getpid())+"\n")
    st=load_json(STATE,{}) or {}; log(f"k9 stage daemon started pid={os.getpid()}")
    while True:
        if MARKER.exists(): log("FINAL_K9_PUBLISHED exists; daemon exiting"); return 0
        try:
            if not all_done() or train_live(): time.sleep(60); continue
            time.sleep(20)
            if not st.get("analysis_done"):
                log("all 6 K9 training done; running analysis")
                rc,out,err=run([PY,"-I",str(HERE/"k9_analysis.py"),"--require-complete"],timeout=1800)
                log(f"analysis rc={rc} out={out[-500:]} err={err[-300:]}")
                summ=load_json(DATA/"analysis_summary.json",{})
                if rc!=0 or not summ.get("audit_pass"): log(f"analysis not PASS rc={rc} audit_pass={summ.get('audit_pass')}; retry later"); time.sleep(120); continue
                rc,out,err=run([PY,"-I",str(HERE/"k9_plots.py")],timeout=1200)
                log(f"plots rc={rc} out={out[-500:]} err={err[-300:]}")
                if rc!=0: time.sleep(120); continue
                rc,out,err=run([PY,"-I",str(HERE/"k9_final_report.py")],timeout=1200)
                log(f"report draft rc={rc} out={out[-500:]} err={err[-300:]}")
                man=load_json(REP/"K9_COMPLETION_MANIFEST.json",{})
                if rc!=0 or not man.get("all_tasks_complete"): log(f"draft manifest not complete: {man.get('checks')}"); time.sleep(120); continue
                st["analysis_done"]={"at":nowstr()}; STATE.write_text(json.dumps(st,indent=1)); continue
            if not st.get("content_commit"):
                paths=[f"{PREFIX}/scripts",f"{PREFIX}/tests",f"{PREFIX}/configs",f"{PREFIX}/reports",f"{PREFIX}/plots",f"{PREFIX}/data",f"{PREFIX}/.gitignore",f"{PREFIX}/K9-A/configs",f"{PREFIX}/K9-B/configs"]
                ok,A=publish(paths,"K9 complete: K9-A/K9-B x DQN/DDPG/SAC 5000 episodes each (30,000 episodes), reward/param-update/replay audit PASS, 2x4 core curves + actual-reward + fast-failure + SR-constraint figures, convergence/SR-constraint/historical analyses and final report")
                if not ok or not A: time.sleep(60); continue
                st["content_commit"]=A; STATE.write_text(json.dumps(st,indent=1)); log(f"content commit A={A}")
            A=st["content_commit"]
            if not st.get("verified_publish"):
                rc,out,err=run([PY,"-I",str(HERE/"k9_final_report.py"),"--git-content-commit",A,"--remote-verified","--remote-commit",A],timeout=1200)
                log(f"report pinned rc={rc} out={out[-300:]} err={err[-200:]}")
                paths=[f"{PREFIX}/reports/K9_FINAL_REPORT.md",f"{PREFIX}/reports/K9_COMPLETION_MANIFEST.json"]
                okB,B=publish(paths,"K9 final report and completion manifest: pinned content-commit links, remote verification, all_tasks_complete=true")
                if not okB or not B: time.sleep(60); continue
                st["manifest_commit"]=B; STATE.write_text(json.dumps(st,indent=1))
            B=st.get("manifest_commit"); verB=verify_remote(B); log(f"remote verify B={B}: {verB}")
            if not verB.get("remote_verified"): time.sleep(60); continue
            man=load_json(REP/"K9_COMPLETION_MANIFEST.json",{})
            if not (man.get("all_tasks_complete") and man.get("remote_verified")): log(f"manifest fields not ready: {man.get('all_tasks_complete')}/{man.get('remote_verified')}"); time.sleep(60); continue
            VERIFY.write_text(json.dumps({"verified_at":nowstr(),"content_commit":A,"manifest_commit":B,"final_commit":B,
                                          "remote_verify_content":verify_remote(A),"remote_verify_final":verB},indent=1)+"\n")
            MARKER.write_text(json.dumps({"experiment":"Stage 17D-P9-K9","content_commit":A,"manifest_commit":B,"final_commit":B,
                                          "remote_verified":True,"all_tasks_complete":True,"at":nowstr()},indent=1)+"\n")
            (LOGD/"STOPGPU").write_text("stop\n"); log(f"FINAL_K9_PUBLISHED final_commit={B} content_commit={A}"); return 0
        except Exception as e: log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(30)
if __name__=="__main__":
    raise SystemExit(main())
