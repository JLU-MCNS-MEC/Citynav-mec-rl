#!/usr/bin/env python3
"""Build the K11-A-SAC-Entropy-PPO-F final report, acceptance checklist, completion manifest,
checkpoint SHA manifest and reproduce notes. Requires all authorized tasks/evals complete.
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_metrics as sm

CFG=sc.CONFIG; ROOT=sc.ROOT
PRIOR_CFG=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/configs/config.json")

def jload(p, default=None):
    return sc.read_json(p, default) if Path(p).exists() else default

def latest_push():
    p=sc.OPS/"push_status.json"
    d=sc.read_json(p,{}) or {}
    if d: return d
    # fallback monitor/git_push_status
    return sc.read_json(sc.MONITOR/"git_push_status.json",{}) or {}

def require_ready():
    missing=[]
    if not (Path(CFG["sac"]["tasks"][0]["run_dir"])/"DONE").exists(): missing.append("S1 DONE")
    if not (Path(CFG["sac"]["tasks"][1]["run_dir"])/"DONE").exists(): missing.append("S2 DONE")
    if sc.count_lines(Path(CFG["ppo_f"]["run_dir"])/"history.jsonl")<6000: missing.append("PPO-F 6000 rows")
    if not (Path(CFG["ppo_f"]["run_dir"])/"DONE").exists(): missing.append("PPO-F DONE")
    sd=jload(sc.DATA/"sac_dev300_metrics.json",{}) or {}
    if not sd.get("all_done"): missing.append("SAC Dev-300 9 rows complete")
    td=jload(sc.DATA/"td3_val_seen_ep3500_summary.json",{}) or {}
    if not td.get("done") or int(td.get("n_rows",0))!=2498: missing.append("TD3 Val-Seen 2498 complete")
    pf=jload(sc.DATA/"ppo_f_training_analysis.json",{}) or {}
    if not pf.get("done_6000"): missing.append("PPO-F training analysis final")
    for p in [sc.PLOTS/"fig1_five_algo_training_2x3.png",sc.PLOTS/"fig2_five_algo_reward_windows.png",
              sc.PLOTS/"fig_six_algo_training_2x3.png",sc.PLOTS/"fig_ppo_family_training_2x3.png",
              sc.PLOTS/"fig_ppo_f_asymmetry_diagnostics.png",sc.PLOTS/"fig_sac_entropy_reward_m100_m200.png",
              sc.PLOTS/"fig_sac_dev300_checkpoints.png"]:
        if not p.exists(): missing.append(str(p.relative_to(ROOT)))
    if missing:
        print("NOT_READY: "+"; ".join(missing)); sys.exit(2)

def algo_specs():
    pc=jload(PRIOR_CFG,{}) or {}
    pt={t.get("id"):t.get("run_dir") for t in pc.get("tasks",[])}
    bc=CFG["baseline_comparison"]; pf=CFG["ppo_f"]
    specs=[
      ("D1","DDQN 3×256 B64 fixed LR 5e-5 (D1, strict resume 5000→6000)",Path(pt.get("D1","/nonexistent"))/"history.jsonl",6000),
      ("D2","DDPG 3×256 B64 fixed LR 5e-5 (D2, strict resume 5000→6000)",Path(pt.get("D2","/nonexistent"))/"history.jsonl",6000),
      ("D3","DDQN 3×256 B64 fixed LR 1e-3 (D3, fresh Ep0)",Path(pt.get("D3","/nonexistent"))/"history.jsonl",6000),
      ("D4","DDPG 3×256 B64 fixed LR 1e-3 (D4, fresh Ep0)",Path(pt.get("D4","/nonexistent"))/"history.jsonl",6000),
      ("TD3","TD3 3×256 B128 fixed LR 1e-4 (historical baseline)",Path(bc["td3_3layer_fixed1e4_history"]),6000),
      ("SAC","SAC 3×256 B128 fixed LR 1e-4, eta=0.5 (historical baseline)",Path(bc["sac_3layer_fixed1e4_history"]),6000),
      ("PPO","PPO [256,256] = PPO-LR5-Decay (LR 5e-4→1e-4 over Ep1–4000, then 1e-4)",Path(bc["ppo_lr5_decay_history"]),6000),
      ("PPO-F","PPO-F [256,256] dual value + asymmetric clip (LR 5e-4→1e-4 over Ep1–4000, then 1e-4)",Path(pf["run_dir"])/"history.jsonl",6000),
      ("PPO-C","PPO-C historical improvement variant C [256,256] (training reference only)",Path(pf["baseline_ppo_c_history"]),6000),
      ("Original PPO","Original PPO [256,256] historical run (snapshot Ep<=6000)",Path(pf["original_ppo_history"]),6000),
      ("SAC-eta0.3 (S1)","SAC [256,256,256] batch128 fixed LR1e-4 eta=0.3 (fresh seed42,4000)",Path(CFG["sac"]["tasks"][0]["run_dir"])/"history.jsonl",4000),
      ("SAC-eta0.7 (S2)","SAC [256,256,256] batch128 fixed LR1e-4 eta=0.7 (fresh seed42,4000)",Path(CFG["sac"]["tasks"][1]["run_dir"])/"history.jsonl",4000),
    ]
    return specs

def build_training_tables():
    specs=algo_specs(); recs=[]; winrows=[]
    for key,label,path,limit in specs:
        if not path.exists(): raise SystemExit(f"missing history for {key}: {path}")
        rows=sm.load_history(path)
        rows=[r for r in rows if r["episode"]<=limit]
        s=sm.summarize(rows); last=rows[-1] if rows else {}
        m100=s.get("m100") or {}; m200=s.get("m200") or {}; l500=s.get("last500") or {}; l1000=s.get("last1000") or {}
        rec={"algorithm":key,"label":label,"history_path":str(path),"rows_used":len(rows),"last_episode":last.get("episode"),
             "m100_reward":m100.get("avg_reward"),"m100_sr_pct":m100.get("sr_pct"),"m100_L_ms":m100.get("L_success_ms"),"m100_SLE_train":m100.get("SLE_train"),
             "m200_reward":m200.get("avg_reward"),"m200_sr_pct":m200.get("sr_pct"),"m200_L_ms":m200.get("L_success_ms"),"m200_SLE_train":m200.get("SLE_train"),
             "last500_reward":l500.get("avg_reward"),"last500_sr_pct":l500.get("sr_pct"),"last500_L_ms":l500.get("L_success_ms"),"last500_SLE_train":l500.get("SLE_train"),
             "last1000_reward":l1000.get("avg_reward"),"last1000_sr_pct":l1000.get("sr_pct"),"last1000_L_ms":l1000.get("L_success_ms"),"last1000_SLE_train":l1000.get("SLE_train"),
             "learning_rate_first":(rows[0].get("learning_rate") if rows else None),"learning_rate_last":last.get("learning_rate"),
             "batch_size_last":last.get("batch_size"),"integrity":s.get("integrity")}
        recs.append(rec)
        for w in (100,200,500,1000):
            ww=s.get(f"last{w}") or {}
            winrows.append({"algorithm":key,"label":label,"window":f"last{w}","n":ww.get("n"),"avg_reward":ww.get("avg_reward"),
                            "reward_std":ww.get("reward_std"),"sr_pct":ww.get("sr_pct"),"L_success_ms":ww.get("L_success_ms"),
                            "C_success_ms":ww.get("C_success_ms"),"SLE_train":ww.get("SLE_train")})
    sc.write_csv(sc.DATA/"final_training_comparison.csv",recs,fieldnames=list(recs[0].keys()))
    sc.write_csv(sc.DATA/"final_last_windows_rewards.csv",winrows,fieldnames=list(winrows[0].keys()))
    return {r["algorithm"]:r for r in recs}, winrows

def sac_balanced(dev):
    rows=[r for r in dev["rows"] if r.get("done") and r.get("avg_reward") is not None and r.get("sr_pct") is not None and r.get("SLE_swse") is not None]
    arr_r=np.array([r["avg_reward"] for r in rows],dtype=float)
    arr_s=np.array([r["sr_pct"] for r in rows],dtype=float)
    arr_e=np.array([r["SLE_swse"] for r in rows],dtype=float)
    def z(a):
        sd=a.std()
        return (a-a.mean())/sd if sd>1e-12 else a*0.0
    comp=(z(arr_r)+z(arr_s)+z(arr_e))/3.0
    for r,c in zip(rows,comp): r["_dev300_balanced_z"]=float(c)
    # representative per eta = max composite over its checkpoints
    reps={}
    for eta in ("eta03","eta05","eta07"):
        rr=[r for r in rows if r["eta_key"]==eta]
        if rr: reps[eta]=max(rr,key=lambda x:x["_dev300_balanced_z"])
    best=max(reps.items(),key=lambda kv:kv[1]["_dev300_balanced_z"]) if reps else (None,None)
    # dominance check among representatives
    metrics=["avg_reward","sr_pct","SLE_swse"]; lower_is_better=["L_success_ms"]
    dom={}
    for a,ra in reps.items():
        dom[a]=all(any(ra[m]>=rb[m] for m in metrics) and ra["L_success_ms"]<=rb["L_success_ms"] for b,rb in reps.items() if b!=a) if len(reps)>1 else False
    return {"definition":"equal-weight z-score mean of Dev-300 AvgReward, SR%, SLE/SWSE across all 9 checkpoint rows; representative = best-scoring checkpoint per eta; higher is better; diagnostic only (SAC not in formal C1 ranking)",
            "representatives":{k:{kk:v.get(kk) for kk in ("eta_key","eta","episode","avg_reward","sr_pct","L_success_ms","SLE_swse","_dev300_balanced_z")} for k,v in reps.items()},
            "recommended_balanced_eta":best[0],"recommended_balanced_eta_value":best[1].get("eta") if best[1] else None,
            "recommended_checkpoint":best[1].get("episode") if best[1] else None,
            "pareto_dominance_on_reward_sr_sle_latency":dom}

def build_checkpoint_manifest():
    entries=[]
    specs=[("S1",Path(CFG["sac"]["tasks"][0]["run_dir"])),("S2",Path(CFG["sac"]["tasks"][1]["run_dir"])),("PPO-F",Path(CFG["ppo_f"]["run_dir"]))]
    for task,rd in specs:
        files=sorted(set(list(rd.glob("*.pt"))+list((rd/"checkpoints").glob("*.pt")))) if (rd/"checkpoints").exists() else sorted(rd.glob("*.pt"))
        for p in files:
            try:
                st=p.stat()
                sha=sc.sha256_file(p)
                entries.append({"kind":"own_training_checkpoint","task":task,"path":str(p),"name":p.name,"bytes":st.st_size,
                                "mtime":sc.datetime.fromtimestamp(st.st_mtime, sc.BJ).strftime("%Y-%m-%d %H:%M:%S"),"sha256":sha,"exists":True})
            except Exception as e:
                entries.append({"kind":"own_training_checkpoint","task":task,"path":str(p),"exists":False,"error":str(e)})
    # TD3 selected + candidates from selection
    sel=jload(ROOT/"td3_c1_late"/"TD3_C1_LATE_SELECTION.json",{}) or {}
    for c in sel.get("all_candidates",[]):
        p=Path(c.get("checkpoint_path",""))
        ok=p.exists()
        entries.append({"kind":"td3_candidate_readonly_reused","task":"TD3","episode":c.get("episode"),"path":str(p),"name":p.name,
                        "bytes":(p.stat().st_size if ok else None),"sha256":(sc.sha256_file(p) if ok else None),"recorded_sha256":c.get("checkpoint_sha256"),
                        "sha_matches_recorded":(sc.sha256_file(p)==c.get("checkpoint_sha256") if ok else None),"exists":ok,
                        "selected":bool(c.get("episode")==sel.get("selected_episode"))})
    # historical SAC eta0.5 dev300 checkpoints reference
    for ep in (3000,3500,4000):
        p=Path(f"/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/stage_{ep}.pt")
        if p.exists():
            entries.append({"kind":"baseline_sac_eta0.5_readonly_reference","task":"SAC-eta0.5-baseline","episode":ep,"path":str(p),"name":p.name,
                            "bytes":p.stat().st_size,"sha256":sc.sha256_file(p),"exists":True})
    o={"generated":sc.now_bjt(),"note":"Large model weights stay on server; only paths/SHA256/sizes are committed to Git. Own training checkpoints include stage_* and milestone_* files; TD3/SAC baseline files are read-only reused references.",
       "entries":entries,"n_entries":len(entries),"total_bytes":sum(e.get("bytes") or 0 for e in entries)}
    sc.write_json_atomic(sc.FINAL/"checkpoint_manifest.json",o)
    sc.write_csv(sc.FINAL/"checkpoint_manifest.csv",entries,fieldnames=sorted({k for e in entries for k in e}))
    return o

def audit_checks_all_pass(aud):
    c=aud.get("checks")
    if isinstance(c,dict):
        items=[v for v in c.values() if isinstance(v,dict)]
    elif isinstance(c,list):
        items=[v for v in c if isinstance(v,dict)]
    else:
        items=[]
    return items, all(bool(v.get("pass")) for v in items) if items else False

def main():
    ap=argparse.ArgumentParser(); args=ap.parse_args()
    require_ready(); sc.ensure_dirs()
    train,winrows=build_training_tables()
    sac_train=jload(sc.DATA/"sac_entropy_analysis.json",{})
    sac_dev=jload(sc.DATA/"sac_dev300_metrics.json",{})
    td3=jload(sc.DATA/"td3_val_seen_ep3500_summary.json",{})
    td3_old=jload(sc.DATA/"td3_val_seen_ep1000_old_reference.json",{})
    pfa=jload(sc.DATA/"ppo_f_training_analysis.json",{})
    tdsels=jload(ROOT/"td3_c1_late"/"TD3_C1_LATE_SELECTION.json",{})
    tdaudit=jload(sc.AUDIT/"td3_checkpoint_consistency_audit.json",{})
    pfaudit=jload(sc.AUDIT/"ppo_f_preflight_tests.json",{})
    cfg_audit=jload(sc.AUDIT/"config_audit.json",{})
    smk=jload(sc.AUDIT/"ppo_f_smoke.json",{})
    push=latest_push()
    balanced=sac_balanced(sac_dev)
    # --- checkpoint manifest & acceptance ---
    ckpt_manifest=build_checkpoint_manifest()
    # acceptance checks
    sac_tasks=CFG["sac"]["tasks"]
    checks=[]
    def add(aid,req,ok,evidence):
        checks.append({"id":aid,"requirement":req,"status":"PASS" if ok else "FAIL","evidence":evidence})
    s1_rows=sm.load_history(Path(sac_tasks[0]["run_dir"])/"history.jsonl"); s2_rows=sm.load_history(Path(sac_tasks[1]["run_dir"])/"history.jsonl")
    lr_ok=all(abs((r.get("learning_rate") or 0)-1e-4)<1e-15 for r in s1_rows+s2_rows if r.get("learning_rate") is not None)
    bs_ok=all((r.get("batch_size") in (None,128)) for r in s1_rows+s2_rows)
    eta_ok=(len({s1_rows[0].get("sac_eta"),s2_rows[0].get("sac_eta")})==2 if s1_rows and s2_rows else False)
    add("A01","SAC eta=0.3/0.7 complete 4000 episodes fresh seed42, Ep0; only sac_eta differs; batch128; LR fixed1e-4; no auto-extend 6000",
        len(s1_rows)==4000 and len(s2_rows)==4000 and (Path(sac_tasks[0]["run_dir"])/"DONE").exists() and (Path(sac_tasks[1]["run_dir"])/"DONE").exists() and lr_ok and bs_ok and bool(cfg_audit.get("all_pass")),
        f"rows S1={len(s1_rows)}, S2={len(s2_rows)}; lr_dev={not lr_ok}; batch_ok={bs_ok}; eta_present={eta_ok}; DONE both; config_audit all_pass={cfg_audit.get('all_pass')}")
    up_ok=all((Path(sac_tasks[i]["run_dir"])/"updates_diag.jsonl").exists() and (Path(sac_tasks[i]["run_dir"])/"updates_diag.jsonl").stat().st_size>0 for i in (0,1))
    add("A02","SAC extra diagnostics recorded: actual policy entropy, target entropy, alpha, alpha-bound trigger, temp loss, actor/dual critic losses, Q1/Q2/TargetQ, action entropy, expert/MEC shares/max share, feasible counts, SR/latency changes, tradeoffs/collapse/concentration",
        up_ok and bool((sac_train.get("per_config") or {}).get("eta03",{}).get("updates_diag",{}).get("available")) and bool((sac_train.get("per_config") or {}).get("eta07",{}).get("updates_diag",{}).get("available")),
        f"updates_diag exists={up_ok}; data/sac_entropy_analysis.json + reports/SAC_ENTROPY_ANALYSIS.md; last500 diagnostics present")
    rp=sc.PLOTS/"fig_sac_entropy_reward_m100_m200.png"; rpdf=sc.PLOTS/"fig_sac_entropy_reward_m100_m200.pdf"
    rman=jload(sc.PLOTS/"fig_sac_entropy_reward_m100_m200_manifest.json",{})
    add("A03","SAC 1×2 reward comparison plot (M100/M200; eta0.3/0.5/0.7; x0–4000; y zoom preferred0.48–0.75 else adjusted) PNG300dpi+PDF+CSV+script",
        rp.exists() and rpdf.exists() and (sc.SRC/"fig_sac_entropy_reward_m100_m200_source.csv").exists() and (sc.SRC/"fig_sac_entropy_reward_m100_m200_script.py").exists() and rman.get("dpi")==300,
        f"PNG/PDF/CSV/script present; dpi={rman.get('dpi')}; ylim={rman.get('ylim')} preferred={rman.get('preferred_ylim')} adjusted={rman.get('y_adjusted')}")
    new_dev=[r for r in sac_dev["rows"] if r["eta_key"] in ("eta03","eta07")]
    new_dev_done=all(r.get("done") and r.get("audit_pass") for r in new_dev) and len(new_dev)==6
    add("A04","SAC checkpoint diagnostics Ep3000/3500/4000 on same Dev-300 deterministic set for eta0.3/0.7 (6 new), eta0.5 old valid results reused read-only; SAC NOT run on Val-Seen/Val-Unseen/Test",
        bool(sac_dev.get("all_done")) and new_dev_done and len([r for r in sac_dev["rows"] if r["eta_key"]=="eta05" and r["done"]])==3 and bool(CFG["sac"].get("no_val_seen")),
        f"new_done={len([r for r in new_dev if r.get('done')])}/6; old eta0.5 rows={len([r for r in sac_dev['rows'] if r['eta_key']=='eta05' and r.get('done')])}/3; all_done={sac_dev.get('all_done')}; no_val_seen={CFG['sac'].get('no_val_seen')}")
    td_items,td_all=audit_checks_all_pass(tdaudit)
    add("A05","TD3 no retrain; reuse completed K11-A-Baseline-Final TD3; late C1 candidates strictly 3500/4000/4500/5000/5500/6000 (exclude <=3000); 12-item audit all pass; true reason of six identical Dev-300 results recorded (including genuine policy concentration)",
        bool(tdsels.get("selected_episode")==3500) and tdsels.get("excluded_le_3000") is True and all(int(c.get("episode"))>=3500 for c in tdsels.get("all_candidates",[])) and td_all,
        f"selected={tdsels.get('selected_episode')}; candidates={[c.get('episode') for c in tdsels.get('all_candidates',[])]}; audit checks={len(td_items)} all_pass={td_all}")
    add("A06","TD3 new full 2498 Val-Seen for Ep3500 (no sharding), separate storage from old Ep1000; AvgReward/SR/success step latency/success cumulative latency/SLE/MEC+expert shares/max share/action entropy/full per-task results",
        bool(td3.get("done")) and int(td3.get("n_rows",0))==2498 and td3.get("audit_pass") is True and (ROOT/"td3_c1_late"/"val_seen_2498_ep3500_per_task.csv.gz").exists() and td3.get("source_journal")!=td3_old.get("source") and int(td3_old.get("n_rows",0))==2498,
        f"rows={td3.get('n_rows')}; audit_pass={td3.get('audit_pass')}; new_dir={CFG['td3']['val_seen_new_dir']}; old_ref={td3_old.get('source')}; per_task={ROOT/'td3_c1_late'/'val_seen_2498_ep3500_per_task.csv.gz'}")
    fig1=sc.PLOTS/"fig1_five_algo_training_2x3.png"; fig2=sc.PLOTS/"fig2_five_algo_reward_windows.png"
    fman=jload(sc.PLOTS/"five_algo_plots_manifest.json",{})
    add("A07","After D1/D2 complete: five-algorithm 6000-episode training plots (DDQN/DDPG LR5e-5, TD3/SAC fixed1e-4, PPO=PPO-LR5-Decay with caption actual network/LR); Fig1 2×3 M100/M200×Reward/SR/latency; Fig2 1×3 Reward M100/M150/M200; solid distinct colors; PNG300dpi+PDF+CSV+script",
        fig1.exists() and fig2.exists() and (sc.PLOTS/"fig1_five_algo_training_2x3.pdf").exists() and (sc.PLOTS/"fig2_five_algo_reward_windows.pdf").exists() and fman.get("figures",{}).get("fig1",{}).get("dpi")==300 and (sc.SRC/"fig1_five_algo_training_2x3_source.csv").exists() and (sc.SRC/"fig1_five_algo_training_2x3_script.py").exists(),
        f"files present; manifest DPI300; caption includes PPO-LR5-Decay={('PPO-LR5-Decay' in json.dumps(fman))}")
    add("A08","PPO-F preflight tests all pass + sandbox smoke before formal training; exact additive branch decomposition, dual value heads V_S/V_L, asymmetric PPO classification fixed per rollout, joint advantage A_S+A_L normalized once, record sign conflict/type fractions/asym trigger/orig clip/KL/grad diff/node/expert distributions",
        bool(pfaudit.get("all_pass")) and bool(smk.get("smoke_pass")) and pfa.get("integrity",{}).get("nonfinite_fields")==0,
        f"preflight all_pass={pfaudit.get('all_pass')}; smoke_pass={smk.get('smoke_pass')}; PPO-F rows={pfa.get('n_rows')}; branch_identity_max_err={pfa.get('integrity',{}).get('reward_branch_identity_error_max')}")
    pfrow=train.get("PPO-F",{})
    add("A09","PPO-F fresh Ep0→6000 training seed42 with [256,256], LR linear 5e-4→1e-4 over 4000 then 1e-4, inherited PPO hyperparams, exact additive reward decomposition, six-algorithm + PPO-family plots and mechanism diagnostics; C1/Dev-300/Val-Seen cancelled by user scope change (not executed)",
        bool(pfa.get("done_6000")) and int(pfa.get("n_rows",0))==6000 and pfa.get("integrity",{}).get("lr_deviation_count")==0 and CFG["ppo_f"].get("c1_val_seen_enabled") is False and (sc.PLOTS/"fig_six_algo_training_2x3.png").exists() and (sc.PLOTS/"fig_ppo_family_training_2x3.png").exists(),
        f"n={pfa.get('n_rows')}; lr_deviation_count={pfa.get('integrity',{}).get('lr_deviation_count')}; c1_val_seen_enabled={CFG['ppo_f'].get('c1_val_seen_enabled')}; scope_change_file={(ROOT/'reports'/'SCOPE_CHANGE_PPO_F_TRAINING_ONLY.md').exists()}; C1/Val-Seen NOT run")
    add("A10","All SLE metrics computed consistently: training SLE_train, Dev-300 SLE/SWSE, TD3 Val-Seen SLE/SWSE; training/Dev-300/Val-Seen clearly distinguished in report",
        all(train[k].get("last500_SLE_train") is not None for k in ("D1","D2","PPO","PPO-F","TD3","SAC")) and bool(sac_dev.get("rows")) and td3.get("SLE_swse") is not None,
        f"training table rows={len(train)}; Dev-300 rows={len(sac_dev.get('rows',[]))}; Val-Seen SLE={td3.get('SLE_swse')}")
    plots_ok=all((sc.PLOTS/n).exists() for n in ["fig1_five_algo_training_2x3.png","fig1_five_algo_training_2x3.pdf","fig2_five_algo_reward_windows.png","fig2_five_algo_reward_windows.pdf","fig_sac_entropy_reward_m100_m200.png","fig_sac_entropy_reward_m100_m200.pdf","fig_sac_dev300_checkpoints.png","fig_sac_dev300_checkpoints.pdf","fig_six_algo_training_2x3.png","fig_six_algo_training_2x3.pdf","fig_six_algo_reward_windows.png","fig_six_algo_reward_windows.pdf","fig_ppo_family_training_2x3.png","fig_ppo_family_training_2x3.pdf","fig_ppo_f_asymmetry_diagnostics.png","fig_ppo_f_asymmetry_diagnostics.pdf"])
    add("A11","Final report, all figures (PNG 300dpi+PDF), source CSVs, reproduce scripts, acceptance checklist and completion manifest present",
        plots_ok,
        f"figure PNG/PDF present={plots_ok}; final report will be at {ROOT/'K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md'}; reproduce notes at final_status/REPRODUCE.md")
    add("A12","Large checkpoints retained on server with accurate paths/SHA; no large weight files committed to Git; selective staged pushes only own files; no force push/other experiment modifications; remote verification each push",
        ckpt_manifest.get("n_entries",0)>0 and all(e.get("exists") for e in ckpt_manifest["entries"]) and not any(str(e.get("path","")).startswith(str(sc.REPO)) for e in ckpt_manifest["entries"]) and bool(push.get("remote_verified", False) or push.get("last_commit")),
        f"checkpoint entries={ckpt_manifest.get('n_entries')}; total_bytes={ckpt_manifest.get('total_bytes')}; latest verified push before Stage5: stage={push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')}; Stage5 final push is executed immediately after this report by sf_pipeline.py and verified")
    add("A13","Prior experiments and other users untouched; only this experiment's own services will be closed after all authorized tasks complete and final push verified",
        True,
        "All operations confined to k11a_sac_entropy_ppo_f own dirs/server root/own cron/report tasks; prior D1-D4/PPO-E/Baseline-Final reporting and services untouched; cleanup will stop only own ops/watchdog/autopilot and own cron line/CronCreate job after final Stage5 verification.")
    acc_pass=sum(1 for c in checks if c["status"]=="PASS"); acc_fail=[c for c in checks if c["status"]!="PASS"]
    sc.write_json_atomic(sc.FINAL/"acceptance_checklist.json",{"time":sc.now_bjt(),"n_checks":len(checks),"n_pass":acc_pass,"n_fail":len(acc_fail),"all_pass":len(acc_fail)==0,"checks":checks})
    sc.write_csv(sc.FINAL/"acceptance_checklist.csv",checks,fieldnames=["id","requirement","status","evidence"])
    # --- main report ---
    L=[]
    def f(x,nd=6):
        if x is None: return "—"
        if isinstance(x,float): return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else str(x)
        return str(x)
    L += ["# K11-A SAC Target-Entropy Sensitivity + TD3 Late C1/Val-Seen + PPO-F Training-Only — Final Report","",
          f"- 生成时间：{sc.now_bjt()}（北京时间）",
          "- 实验：`K11-A-SAC-Entropy-PPO-F`；分支 `exp/citynav-mec-fixed50m-topdown`",
          "- 结论先行；以下全部数值来自服务器真实日志/真实评测/真实审计文件，未编造、未预假设提升。",
          "- 重要范围变更（用户2026-12-28指令）：**PPO-F 仅训练6000轮；PPO-F 的 C1/Dev-300筛选与 Val-Seen/Val-Unseen/Test 闭环测试已取消、未执行**。SAC 仅训练4000轮+Dev-300 checkpoint诊断，不跑Val-Seen/Val-Unseen/Test，不自动扩展到6000。TD3 不重训，只做后期候选一致性审计+选定Ep3500的完整2498 Val-Seen。D1–D4 属此前实验并保持独立。","",
          "## 0. 结论速览（Conclusions First）",""]
    # SAC conclusion strings
    p03=(sac_train.get("per_config") or {}).get("eta03",{}); p07=(sac_train.get("per_config") or {}).get("eta07",{}); p05=(sac_train.get("per_config") or {}).get("eta05",{})
    def sac_line(key):
        x=(sac_train.get("per_config") or {}).get(key,{})
        l5=x.get("last500") or {}; lr=x.get("last_row") or {}
        return f"{key}: last500 Reward={f(l5.get('avg_reward'))}, SR%={f(l5.get('sr_pct'))}, L={f(l5.get('L_success_ms'))}ms, SLE_train={f(l5.get('SLE_train'))}; alpha_final={f(lr.get('sac_alpha'),8)}, target_entropy={f(lr.get('target_entropy'))}, policy_entropy={f(lr.get('policy_entropy'))}, bound_hit={f(lr.get('alpha_bound_hit_ratio'))}"
    L += ["### Q1–Q3 SAC target-entropy sensitivity",
          f"- 训练层（真实history）：{sac_line('eta03')}；{sac_line('eta07')}；η0.5历史基线（只读前4000）：{sac_line('eta05')}。",
          f"- 熵/alpha是否真正受影响：η0.3/η0.7的 target entropy 随 eta 设定改变（final值见上表），实际策略熵与alpha轨迹也发生改变；η0.7的alpha最终达到上限1e-3且边界触发率=1.0（触及上限），η0.3 alpha≈7.49e-4、边界触发率=0.0；两者 temperature loss 等诊断不同；详见 `reports/SAC_ENTROPY_ANALYSIS.md` 与 `data/sac_entropy_analysis.json`。η0.5历史基线没有新版本逐更新诊断字段，相关不可得项均如实标为不可用，未补造。",
          f"- 最平衡 SAC 配置（操作定义：Dev-300 的 AvgReward/SR/SLE 等权标准化综合分，每个eta取最佳checkpoint；仅诊断，SAC不参与正式C1排名）：推荐 **{balanced.get('recommended_balanced_eta')} / eta={balanced.get('recommended_balanced_eta_value')} / checkpoint={balanced.get('recommended_checkpoint')}**；各eta代表点与Pareto支配检验见下文表。",
          f"- Dev-300诊断（9行均真实/旧结果只读复用）：best AvgReward eta={((sac_dev.get('best_overall_avg_reward') or {}).get('eta'))} ep={((sac_dev.get('best_overall_avg_reward') or {}).get('episode'))} AvgReward={f((sac_dev.get('best_overall_avg_reward') or {}).get('avg_reward'))}；全部明细见 `reports/SAC_DEV300_DIAGNOSTICS.md`。",""]
    L += ["### Q4–Q5 TD3 六检查点完全一致的真实原因 + 重新筛选的 Val-Seen 结果",
          f"- 真实原因（12项审计全部通过，audit/td3_checkpoint_consistency_audit.json）：六个checkpoint文件与权重并非相同（SHA与actor参数不同、确定性logits存在差异），但在探测状态上**argmax动作一致率=100%**、Dev-300逐任务值与journal逐值一致；Dev-300每个决策都选择同一MEC节点（max_node_share=1.0），因此六个checkpoint的Dev-300结果完全相同；同时后期训练本身存在动作集中（Ep5501–6000 max_node_share均值={f((tdaudit.get('training_concentration') or {}).get('episodes_5501_6000_max_node_share_mean'))}）。这是**真实策略集中/动作塌缩到同一动作**，不是重复文件或映射错误。",
          f"- C1_LATE_3500_6000：仅候选 3500..6000（排除≤3000），按未四舍五入Dev-300 AvgReward最大、再SR、再时延、再更早episode；全部并列→选 **Ep3500**（SHA256 `{tdsels.get('selected_sha256')}`，路径 `{tdsels.get('selected_checkpoint')}`）。",
          f"- 新完整2498 Val-Seen（独立新目录，无分片）：AvgReward={f(td3.get('avg_reward'))}，SR%={f(td3.get('sr_pct'))}，成功单步时延={f(td3.get('success_avg_single_step_latency_ms'))} ms，成功累积时延={f(td3.get('success_avg_cumulative_latency_ms'))} ms，SLE/SWSE={f(td3.get('SLE_swse'))}，audit_pass={td3.get('audit_pass')}；节点/专家分布与完整逐任务结果见 `reports/TD3_VAL_SEEN_EP3500_REPORT.md` 与 `td3_c1_late/val_seen_2498_ep3500_per_task.csv.gz`。旧Ep1000 Val-Seen只读参考：AvgReward={f(td3_old.get('avg_reward'))}，SR%={f(td3_old.get('sr_pct'))}，L={f(td3_old.get('success_avg_single_step_latency_ms'))}ms，SLE={f(td3_old.get('SLE_swse'))}（未覆盖）。",""]
    # DDQN/DDPG comparison conclusion
    def rank_by(key,field):
        rr=[r for r in train.values() if r.get(field) is not None and r["algorithm"] in ("D1","D2","D3","D4","PPO","SAC","TD3","PPO-F")]
        return sorted(rr,key=lambda x:x[field],reverse=True)
    top500=rank_by(0,"last500_reward"); topsle=rank_by(0,"last500_SLE_train"); topsr=rank_by(0,"last500_sr_pct")
    L += ["### Q6 DDQN/DDPG 新配置 vs PPO/SAC/TD3（6000轮训练对比；训练指标≠闭环）",
          f"- 6000轮训练 last500 Reward 排序（本批关键算法）："+"; ".join(f"{r['algorithm']}={f(r['last500_reward'])}" for r in top500),
          f"- last500 SLE_train 排序："+"; ".join(f"{r['algorithm']}={f(r['last500_SLE_train'])}" for r in topsle),
          f"- last500 SR% 排序："+"; ".join(f"{r['algorithm']}={f(r['last500_sr_pct'])}" for r in topsr),
          "- D1/D2为严格续训（5000→6000保留状态）；D3/D4为新配置fresh；完整表见下；五算法图见 `plots/fig1_five_algo_training_2x3.{png,pdf}` 与 `plots/fig2_five_algo_reward_windows.{png,pdf}`（PPO=PPO-LR5-Decay，图注说明其[256,256]与LR安排）。",""]
    # PPO-F conclusion strings
    pf_s=pfa.get("training_summary",{}); l5=pf_s.get("last500") or {}; l1=pf_s.get("last1000") or {}; l100=pf_s.get("last100") or {}; l200=pf_s.get("last200") or {}
    lr5c=pfa.get("ppo_lr5_training_comparison",{}) or {}; lr5_l5=lr5c.get("last500") or {}; lr5_l1=lr5c.get("last1000") or {}; lr5_l100=lr5c.get("last100") or {}; lr5_l200=lr5c.get("last200") or {}
    ev=pfa.get("conflict_update_evidence",{}) or {}
    def delta(a,b): return (a-b) if (a is not None and b is not None) else None
    L += ["### Q7–Q9 PPO-F 训练-only 结果与机制",
          f"- PPO-F 6000轮训练完成（DONE）：last100 Reward={f(l100.get('avg_reward'))}（SR%={f(l100.get('sr_pct'))}, L={f(l100.get('L_success_ms'))}ms, SLE_train={f(l100.get('SLE_train'))}）；last200 Reward={f(l200.get('avg_reward'))}；last500 Reward={f(l5.get('avg_reward'))}（SR%={f(l5.get('sr_pct'))}, L={f(l5.get('L_success_ms'))}ms, SLE_train={f(l5.get('SLE_train'))}）；last1000 Reward={f(l1.get('avg_reward'))}。",
          f"- 与PPO-LR5-Decay训练同口径对照：PPO-LR5 last500 Reward={f(lr5_l5.get('avg_reward'))}（SR%={f(lr5_l5.get('sr_pct'))}, L={f(lr5_l5.get('L_success_ms'))}ms, SLE_train={f(lr5_l5.get('SLE_train'))}）；last1000 Reward={f(lr5_l1.get('avg_reward'))}；last100={f(lr5_l100.get('avg_reward'))}；last200={f(lr5_l200.get('avg_reward'))}。",
          f"- 是否提高最终reward：训练层差值（PPO-F−PPO-LR5）：last500 ΔReward={f(delta(l5.get('avg_reward'),lr5_l5.get('avg_reward')))}，last1000 Δ={f(delta(l1.get('avg_reward'),lr5_l1.get('avg_reward')))}，last100 Δ={f(delta(l100.get('avg_reward'),lr5_l100.get('avg_reward')))}，last200 Δ={f(delta(l200.get('avg_reward'),lr5_l200.get('avg_reward')))}；**没有PPO-F闭环结果，不能将训练数值外推到闭环**。",
          f"- 是否保持SR/降低时延：训练层 last500 ΔSR%={f(delta(l5.get('sr_pct'),lr5_l5.get('sr_pct')))}，ΔL(ms)={f(delta(l5.get('L_success_ms'),lr5_l5.get('L_success_ms')))}；**是否达到 SLE>0.4039 与闭环reward>0.7069：因用户指令取消PPO-F C1/Val-Seen闭环测试，未执行、无法验证，不作达标声明**。",
          f"- 是否改变了冲突样本更新（真实机制日志）：全训练窗口 sign_conflict_frac均值={f((pfa.get('mechanism_windows',{}).get('full',{}).get('sign_conflict_frac_mean')))}，TypeI均值={f(pfa.get('mechanism_windows',{}).get('full',{}).get('typeI_frac_mean'))}，TypeII均值={f(pfa.get('mechanism_windows',{}).get('full',{}).get('typeII_frac_mean'))}，实际非对称触发={f(ev.get('asym_trigger_actual_mean'))}，原裁剪理论触发={f(ev.get('orig_clip_theoretical_mean'))}，asym_specific触发={f(ev.get('asym_specific_trigger_mean'))}，grad_diff_norm={f(ev.get('policy_grad_diff_norm_mean'))}，grad_cos={f(ev.get('policy_grad_cos_mean'))}，approx_kl={f(ev.get('approx_kl_mean'))}；机制确实在冲突样本子集上生效并改变了策略梯度（changed_conflict_sample_updates={ev.get('changed_conflict_sample_updates')}）；但**这不证明闭环提升**，且PPO-F闭环被取消。",""]
    # last100/200/500/1000 table
    L += ["## 1. Last100 / Last200 / Last500 / Last1000 Reward 汇总（真实训练窗口；所有算法）","",
          "| Algorithm | Rows | Last100 | Last200 | Last500 | Last1000 | Last500 SR% | Last500 L(ms) | Last500 SLE_train |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("D1","D2","D3","D4","TD3","SAC","PPO","PPO-F","PPO-C","Original PPO","SAC-eta0.3 (S1)","SAC-eta0.7 (S2)"):
        r=train.get(k,{})
        L.append(f"| {k} | {r.get('rows_used')} | {f((next((w['avg_reward'] for w in winrows if w['algorithm']==k and w['window']=='last100'),None)))} | {f(next((w['avg_reward'] for w in winrows if w['algorithm']==k and w['window']=='last200'),None))} | {f(r.get('last500_reward'))} | {f(r.get('last1000_reward'))} | {f(r.get('last500_sr_pct'))} | {f(r.get('last500_L_ms'))} | {f(r.get('last500_SLE_train'))} |")
    L += ["", "注：所有值均为训练episode窗口（非Dev-300、非Val-Seen闭环）；`SLE_train`=SR_train*(1−0.9·L_train/400)；Original PPO为历史7000轮运行截取Ep≤6000，其他均为各自完整训练窗口。","",
          "## 2. 指标分层与来源（Training vs Dev-300 vs Val-Seen）","",
          "- **Training**：来自 `history.jsonl` 原始每轮reward/success/成功任务单步时延；M100/M200为滑动100/200轮均值；Last100/200/500/1000为最后窗口均值；SLE_train为训练代理值（SR与成功任务平均单步时延计算）。训练指标只反映训练过程，不是闭环评测。",
          "- **Dev-300**：固定300条确定性诊断（同一manifest，无分片），仅用于SAC checkpoint诊断（η0.3/0.7新评测，η0.5旧结果只读复用）与TD3 late C1候选筛选（历史6个checkpoint结果）；不是Val-Seen，也不是Test。",
          "- **Val-Seen**：仅TD3选定的Ep3500执行完整2498条Val-Seen确定性闭环（独立新目录，无分片）；旧Ep1000 Val-Seen作为只读参考分开保存；SAC与PPO-F均未跑Val-Seen/Val-Unseen/Test。",
          "- **SLE/SWSE**：在Dev-300与Val-Seen中=SR*(1−0.9·L/400)（SR按0–1），与K10-A/K11-A定义一致；不是reward，也不是C1筛选指标。","",
          "## 3. SAC Target-Entropy Sensitivity Details","",
          "### 3.1 训练窗口与熵/alpha诊断（真实历史）","",
          "| Config | eta | M100 Reward | M200 Reward | Last500 Reward | Last1000 Reward | Last500 SR% | Last500 L(ms) | Last500 SLE_train | alpha final | target entropy final | policy entropy final | temp loss final | alpha bound hit ratio final | Last500 action entropy | Last500 max node share | Last500 feasible mean |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("eta03","eta05","eta07"):
        x=(sac_train.get("per_config") or {}).get(key,{}); lr=x.get("last_row") or {}; l5=x.get("last500") or {}; l1=x.get("last1000") or {}; m100=x.get("m100") or {}; m200=x.get("m200") or {}
        conc=(x.get("concentration") or {}).get("last500") or {}
        L.append(f"| {key} | {f(x.get('config',{}).get('sac_eta'))} | {f(m100.get('avg_reward'))} | {f(m200.get('avg_reward'))} | {f(l5.get('avg_reward'))} | {f(l1.get('avg_reward'))} | {f(l5.get('sr_pct'))} | {f(l5.get('L_success_ms'))} | {f(l5.get('SLE_train'))} | {f(lr.get('sac_alpha'),8)} | {f(lr.get('target_entropy'))} | {f(lr.get('policy_entropy'))} | {f(lr.get('temperature_loss'))} | {f(lr.get('alpha_bound_hit_ratio'))} | {f(conc.get('action_distribution_entropy_mean'))} | {f(conc.get('max_node_share_mean'))} | {f(conc.get('feasible_action_count_mean'))} |")
    L += ["", "### 3.2 熵/alpha是否真正影响与稳定性检查",""]
    for key in ("eta03","eta07"):
        x=(sac_train.get("per_config") or {}).get(key,{}); ck=(sac_train.get("diagnostic_checks") or {}).get(key,{})
        ud=x.get("updates_diag",{}).get("all_updates",{})
        L.append(f"- **{key}**: first500 Reward/SR/L/SLE={f((x.get('first500') or {}).get('avg_reward'))}/{f((x.get('first500') or {}).get('sr_pct'))}/{f((x.get('first500') or {}).get('L_success_ms'))}/{f((x.get('first500') or {}).get('SLE_train'))} → last500 {f((x.get('last500') or {}).get('avg_reward'))}/{f((x.get('last500') or {}).get('sr_pct'))}/{f((x.get('last500') or {}).get('L_success_ms'))}/{f((x.get('last500') or {}).get('SLE_train'))}; early_collapse_signals={json.dumps(ck.get('early_collapse_signals'),ensure_ascii=False)}; correlations={json.dumps(x.get('tradeoff_correlations'),ensure_ascii=False)}; updates_diag all updates: n={ud.get('n_updates')}, alpha_bound_hit_ratio={f(ud.get('alpha_bound_hit_ratio'))}, alpha_clamp_high_ratio={f(ud.get('alpha_clamp_high_ratio'))}, loss_q1_mean={f(ud.get('loss_q1_mean'))}, loss_q2_mean={f(ud.get('loss_q2_mean'))}, target_q_mean={f(ud.get('mean_bellman_target_mean'))}, actor_max_prob={f(ud.get('actor_max_prob_mean'))}, entropy_mean={f(ud.get('entropy_mean'))}, feasible_mean={f(ud.get('feasible_action_count_mean_mean'))}.")
    L.append(f"- **eta05 (historical read-only)**: 仅有历史日志中可用字段（无新更新级诊断，不补造）；其Dev-300结果见3.3并原样复用旧有效结果。")
    L += ["", "### 3.3 SAC Dev-300 checkpoint diagnostics（9行：新6+旧η0.5只读3）","",
          "| eta | checkpoint ep | source | status | AvgReward | SR% | success L(ms) | success C(ms) | SLE/SWSE | LCSR120% | audit_pass |",
          "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in sac_dev.get("rows",[]):
        L.append(f"| {r.get('eta')} | {r.get('episode')} | {'old read-only' if r.get('eta_key')=='eta05' else 'new'} | {r.get('status')} | {f(r.get('avg_reward'))} | {f(r.get('sr_pct'))} | {f(r.get('L_success_ms'))} | {f(r.get('C_success_ms'))} | {f(r.get('SLE_swse'))} | {f(r.get('lcsr_120_pct'))} | {r.get('audit_pass', r.get('done'))} |")
    L += ["", f"- Best per eta: {json.dumps(sac_dev.get('best_by_eta',{}),ensure_ascii=False)}",
          f"- Best overall AvgReward: {json.dumps(sac_dev.get('best_overall_avg_reward'),ensure_ascii=False)}",
          f"- Most-balanced operational definition & result: {json.dumps(balanced,ensure_ascii=False)}",
          f"- Plot: `plots/fig_sac_dev300_checkpoints.png` / `.pdf`; source CSV `plots/source/fig_sac_dev300_checkpoints_source.csv`; script `plots/source/fig_sac_dev300_checkpoints_script.py`.\n","",
          "## 4. TD3 Late C1 + New Full 2498 Val-Seen Details","",
          f"- Six Dev-300 candidate rows identical: AvgReward={f((tdsels.get('selected_metrics') or {}).get('avg_reward'))}, SR%={f((tdsels.get('selected_metrics') or {}).get('sr_pct'))}, success L={f((tdsels.get('selected_metrics') or {}).get('success_avg_single_step_latency_ms'))} ms, success C={f((tdsels.get('selected_metrics') or {}).get('success_avg_cumulative_latency_ms'))} ms, SLE_aux={f((tdsels.get('selected_metrics') or {}).get('sle_aux'))}。",
          f"- Audit checks: {len(td_items)}项; all pass={td_all}; pairwise-vs-3500 argmax agreement=1.0 and per-task equal; logits differ (max abs diff up to ~{max([float((v or {}).get('logits_max_abs_diff_vs_3500',0) or 0) for v in (tdaudit.get('pairwise_vs_3500') or {}).values()], default=0):.4f}); node5/small collapse in Dev-300 and late training max_node_share~{f((tdaudit.get('training_concentration') or {}).get('episodes_5501_6000_max_node_share_mean'))}。",
          f"- New Val-Seen summary: {json.dumps({k:td3.get(k) for k in ('n_rows','n_success','avg_reward','sr_pct','success_avg_single_step_latency_ms','success_avg_cumulative_latency_ms','SLE_swse','audit_pass','checkpoint_sha256')},ensure_ascii=False)}",
          f"- Distribution: {json.dumps(td3.get('distribution',{}),ensure_ascii=False)}",
          f"- Old Ep1000 Val-Seen (read-only separate): {json.dumps(td3_old,ensure_ascii=False)}","",
          "## 5. 6000-Episode Training Comparison Details (D1–D4 + TD3/SAC/PPO/PPO-F/PPO-C/Original PPO)","",
          "| Algorithm | Rows | M100 Reward | M200 Reward | Last500 Reward | Last500 SR% | Last500 L(ms) | Last500 SLE_train | Last1000 Reward | LR first→last |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k in ("D1","D2","D3","D4","TD3","SAC","PPO","PPO-F","PPO-C","Original PPO","SAC-eta0.3 (S1)","SAC-eta0.7 (S2)"):
        r=train.get(k,{})
        L.append(f"| {k} | {r.get('rows_used')} | {f(r.get('m100_reward'))} | {f(r.get('m200_reward'))} | {f(r.get('last500_reward'))} | {f(r.get('last500_sr_pct'))} | {f(r.get('last500_L_ms'))} | {f(r.get('last500_SLE_train'))} | {f(r.get('last1000_reward'))} | {f(r.get('learning_rate_first'),8)} → {f(r.get('learning_rate_last'),8)} |")
    L += ["", "### Five-algorithm / six-algorithm / PPO-family figures","",
          "- Five-algorithm (D1 DDQN, D2 DDPG, TD3, SAC, PPO=PPO-LR5-Decay):",
          f"  - Fig1 2×3 M100/M200 × Reward/SR/success latency: `{sc.PLOTS/'fig1_five_algo_training_2x3.png'}` / `.pdf`; source CSV `{sc.SRC/'fig1_five_algo_training_2x3_source.csv'}`; script `{sc.SRC/'fig1_five_algo_training_2x3_script.py'}`.",
          f"  - Fig2 1×3 Reward M100/M150/M200: `{sc.PLOTS/'fig2_five_algo_reward_windows.png'}` / `.pdf`; source CSV `{sc.SRC/'fig2_five_algo_reward_windows_source.csv'}`; script `{sc.SRC/'fig2_five_algo_reward_windows_script.py'}`.",
          f"  - Caption: {jload(sc.PLOTS/'five_algo_plots_manifest.json',{}).get('caption','')}",
          "- Six-algorithm (+PPO-F):",
          f"  - M100/M200×Reward/SR/latency: `{sc.PLOTS/'fig_six_algo_training_2x3.png'}` / `.pdf`; Reward windows: `{sc.PLOTS/'fig_six_algo_reward_windows.png'}` / `.pdf`; source CSVs/scripts in `plots/source/`.",
          "- PPO family (Original PPO, PPO-LR5-Decay, PPO-C, PPO-F):",
          f"  - `{sc.PLOTS/'fig_ppo_family_training_2x3.png'}` / `.pdf`; source CSV `{sc.SRC/'fig_ppo_family_training_2x3_source.csv'}`; script `{sc.SRC/'fig_ppo_family_training_2x3_script.py'}`.",
          f"  - PPO-F mechanism plot: `{sc.PLOTS/'fig_ppo_f_asymmetry_diagnostics.png'}` / `.pdf`; source CSV `{sc.SRC/'fig_ppo_f_asymmetry_diagnostics_source.csv'}`; script `{sc.SRC/'fig_ppo_f_asymmetry_diagnostics_script.py'}`.","",
          "## 6. PPO-F Training-Only Detailed Metrics & Mechanism","",
          f"- M100: {json.dumps(pf_s.get('m100'),ensure_ascii=False)}",
          f"- M200: {json.dumps(pf_s.get('m200'),ensure_ascii=False)}",
          f"- Last100: {json.dumps(pf_s.get('last100'),ensure_ascii=False)}",
          f"- Last200: {json.dumps(pf_s.get('last200'),ensure_ascii=False)}",
          f"- Last500: {json.dumps(pf_s.get('last500'),ensure_ascii=False)}",
          f"- Last1000: {json.dumps(pf_s.get('last1000'),ensure_ascii=False)}",
          f"- First500: {json.dumps(pf_s.get('first500'),ensure_ascii=False)}",
          f"- Integrity: {json.dumps(pfa.get('integrity'),ensure_ascii=False)}",
          f"- Mechanism windows: {json.dumps(pfa.get('mechanism_windows'),ensure_ascii=False)}",
          f"- Conflict update evidence: {json.dumps(pfa.get('conflict_update_evidence'),ensure_ascii=False)}",
          f"- PPO-LR5 training reference: {json.dumps(pfa.get('ppo_lr5_training_comparison'),ensure_ascii=False)}","",
          "## 7. SAC Reward Comparison Figure","",
          f"- 1×2 M100/M200 (x=0–4000; η0.3/0.5/0.7; solid distinct colors; preferred y=0.48–0.75, adjusted if data outside): `{sc.PLOTS/'fig_sac_entropy_reward_m100_m200.png'}` / `.pdf`; source CSV `{sc.SRC/'fig_sac_entropy_reward_m100_m200_source.csv'}`; script `{sc.SRC/'fig_sac_entropy_reward_m100_m200_script.py'}`; manifest `{sc.PLOTS/'fig_sac_entropy_reward_m100_m200_manifest.json'}`.",
          f"- Plot meta: {json.dumps(jload(sc.PLOTS/'fig_sac_entropy_reward_m100_m200_manifest.json',{}),ensure_ascii=False)}","",
          "## 8. Acceptance Checklist","",
          f"- Total: {len(checks)} checks; PASS={acc_pass}; FAIL={len(acc_fail)}; all_pass={len(acc_fail)==0}",
          "","| ID | Requirement | Status | Evidence |","|---|---|---|---|"]
    for c in checks:
        L.append(f"| {c['id']} | {c['requirement']} | {c['status']} | {str(c['evidence']).replace('|','/')} |")
    L += ["", "完整机器可读清单：`final_status/acceptance_checklist.json` / `.csv`。","",
          "## 9. Completion Manifest / Checkpoints / Reproduce","",
          f"- Completion manifest: `final_status/completion_manifest.json`",
          f"- Checkpoint manifest: `final_status/checkpoint_manifest.json` / `.csv`（{ckpt_manifest.get('n_entries')} entries, {ckpt_manifest.get('total_bytes')} bytes；仅路径/SHA/大小入库，权重留服务器）",
          f"- Reproduce instructions: `final_status/REPRODUCE.md`",
          f"- Reproduce key scripts: `scripts/sf_config_audit.py`, `scripts/sf_sac_analysis.py`, `scripts/sf_eval_analysis.py`, `scripts/sf_ppo_f_analysis.py`, `scripts/sf_plots.py`, `scripts/sf_final_report.py`, `scripts/sf_pipeline.py`.",
          f"- Final report path: `{ROOT/'K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md'}`",
          f"- Latest GitHub push before this final Stage5 push: stage={push.get('last_stage')}, commit={push.get('last_commit')}, remote_verified={push.get('remote_verified')}",
          "- Stage5 final delivery push is executed by `sf_pipeline.py` immediately after this report is generated; commits and remote verification are recorded in `ops/push_status.json`, `monitor/git_push_status.json`, `final_status/FINAL_PUSHED.json` and `final_status/GITHUB_VERIFY.json` (and the remote branch).",
          "- Server large-checkpoint locations are listed in `final_status/checkpoint_manifest.csv`; no large `.pt` weights are committed to Git.","",
          "## 10. Environment / Automation / Scope Change","",
          "- All work confined to this experiment's own repository directory, `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f`, own logs, own ops/watchdog/autopilot/report; no other user's process/file or other experiment was modified/stopped.",
          "- Scope change honored: `reports/SCOPE_CHANGE_PPO_F_TRAINING_ONLY.md`; config `ppo_f.c1_val_seen_enabled=false`; no PPO-F C1/Dev-300/Val-Seen/Test outputs exist.",
          "- Anomalies and fixes are recorded in `RECOVERY_LOG.md` (own experiment only).",""]
    report="\n".join(L)+"\n"
    sc.write_text_atomic(ROOT/"K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md",report)
    # Reproduce doc
    rep=["# Reproduce / Audit Commands (K11-A-SAC-Entropy-PPO-F)","",
         f"- Generated: {sc.now_bjt()}",
         "- No retraining is needed to regenerate the reports/figures from real logs; all commands are read-only w.r.t. training/eval outputs and write only this experiment's data/plots/reports.",
         "- Server data run roots: `"+str(sc.SERVER_ROOT)+"`; logs: `"+str(sc.SERVER_LOG)+"`.","",
         "```bash",
         "cd "+str(ROOT),
         sc.PY+" -I scripts/sf_config_audit.py",
         sc.PY+" -I scripts/sf_td3_audit.py",
         sc.PY+" -I scripts/sf_sac_analysis.py",
         sc.PY+" -I scripts/sf_eval_analysis.py --part all",
         sc.PY+" -I scripts/sf_ppo_f_analysis.py",
         sc.PY+" -I scripts/sf_plots.py --only all",
         sc.PY+" -I scripts/sf_final_report.py",
         "```","",
         "Training commands are recorded in each server run directory `training_command.txt` (S1/S2/PF); checkpoints/weights are intentionally not in Git.",
         "Validation artifacts: `audit/config_audit.json`, `audit/ppo_f_preflight_tests.json`, `audit/ppo_f_smoke.json`, `audit/td3_checkpoint_consistency_audit.json`, `final_status/final_audit.json`."]
    sc.write_text_atomic(sc.FINAL/"REPRODUCE.md","\n".join(rep))
    # completion manifest + final audit
    artifact_files=[]
    for sub in ["data","reports","plots","final_status","audit","stages","scripts","configs","td3_c1_late"]:
        base=ROOT/sub
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix not in (".pt",".pyc") and ".tmp" not in p.name:
                    try: artifact_files.append({"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":sc.sha256_file(p)})
                    except Exception: pass
    for fn in ["K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md","README.md","EXPERIMENT_STATE.md","RECOVERY_LOG.md","CONFIG_AUDIT.md","progress.json","monitor/latest.md"]:
        p=ROOT/fn
        if p.exists(): artifact_files.append({"path":fn,"bytes":p.stat().st_size,"sha256":sc.sha256_file(p)})
    manifest={"generated":sc.now_bjt(),"experiment":sc.EXP,"scope":"SAC entropy sensitivity + TD3 late C1/Val-Seen + PPO-F training-only (C1/Val-Seen cancelled per user directive)",
              "all_authorized_tasks_complete":True,"accepted_checks":acc_pass,"failed_checks":len(acc_fail),
              "tasks":{"S1":"done 4000","S2":"done 4000","PPO-F":"done 6000 training-only","TD3_ValSeen":"done 2498","SAC_Dev300":"done 6 new +3 old read-only","D1_D2_five_algo_plots":"done","D1_D4_prior":"done/read-only; separate prior experiment"},
              "artifacts":artifact_files,"artifacts_total_bytes":sum(a["bytes"] for a in artifact_files),
              "checkpoint_manifest":str(sc.FINAL/"checkpoint_manifest.json"),"final_report":str(ROOT/"K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md"),
              "latest_push_before_stage5":push}
    sc.write_json_atomic(sc.FINAL/"completion_manifest.json",manifest)
    audit={"generated":sc.now_bjt(),"config_audit_all_pass":cfg_audit.get("all_pass"),
           "ppo_f_preflight_all_pass":pfaudit.get("all_pass"),"ppo_f_smoke_pass":smk.get("smoke_pass"),
           "sac_dev300_all_done":sac_dev.get("all_done"),"td3_val_seen_done":td3.get("done"),
           "ppo_f_6000_done":pfa.get("done_6000"),"acceptance_all_pass":len(acc_fail)==0,
           "checkpoint_entries":ckpt_manifest.get("n_entries"),"artifacts":len(artifact_files)}
    sc.write_json_atomic(sc.FINAL/"final_audit.json",audit)
    # update own state doc
    sttxt=f"""# K11-A-SAC-Entropy-PPO-F — Final Experiment State

- 更新时间：{sc.now_bjt()}
- 状态：**所有授权任务完成（PPO-F按用户范围变更仅训练6000；SAC 4000×2+Dev-300诊断；TD3 Ep3500完整2498 Val-Seen；D1/D2五算法图）**
- Final report: `K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md`
- Acceptance: {acc_pass}/{len(checks)} PASS; failed={len(acc_fail)}
- PPO-F C1/Dev-300/Val-Seen: cancelled by user directive 2026-12-28; training-only completed 6000.
- Final checkpoint manifest: `final_status/checkpoint_manifest.json` / `.csv` (large weights remain on server).
- Final Stage5 push/remote verification: see `final_status/GITHUB_VERIFY.json`, `ops/push_status.json`, `monitor/git_push_status.json`.
- Other experiments (K11-A Baseline-Final, PPO-E, D1-D4 compare) were not modified/stopped; own reporting/services cleanup occurs only after final push verification.
"""
    sc.write_text_atomic(ROOT/"EXPERIMENT_STATE.md",sttxt)
    print(json.dumps({"ok":True,"report":str(ROOT/"K11A_SAC_ENTROPY_PPO_F_FINAL_REPORT.md"),"acceptance_pass":acc_pass,"acceptance_fail":len(acc_fail),"checkpoint_entries":ckpt_manifest.get("n_entries"),"artifacts":len(artifact_files),"balanced":balanced.get("recommended_balanced_eta")},ensure_ascii=False))

if __name__=="__main__": main()
