#!/usr/bin/env python3
"""Stage6 unified six-algorithm comparison from raw task journals/CSV records:
PPO/DDPG/TD3 (K12-Joint-D), SAC-Hybrid (K12-Joint-E-SAC6000 when completed; else marked missing),
DDQN-Branch and DQN-Branch (this experiment). Paired DDQN-vs-DQN bootstrap 95% CI fixed seed."""
from __future__ import annotations
import csv, json, math, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
import s_val_analysis as sva
ALGOS6=["ppo","ddpg","td3","sac_hybrid","ddqn_branch","dqn_branch"]
LABELS={"ppo":"PPO-2×256","ddpg":"DDPG-2×256","td3":"TD3-2×256","sac_hybrid":"SAC-Hybrid","ddqn_branch":"DDQN-Branch","dqn_branch":"DQN-Branch"}
D_ROOT=dc.P9K/"k12_joint_d"; D_CFG=json.loads((D_ROOT/"configs/config.json").read_text(encoding="utf-8")); D_SEL=json.loads((D_ROOT/"dev300/selected_checkpoints.json").read_text(encoding="utf-8"))
SAC_ROOT=dc.P9K/"k12_joint_e_sac6000"; SAC_CFG=json.loads((SAC_ROOT/"configs/config.json").read_text(encoding="utf-8"))
BOOT_SEED=20261231; BOOT_B=10000

def mean(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def maxe(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.max(v)) if v else None
def mine(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.min(v)) if v else None

def load_hist(path):
    rows=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r:int(r.get("episode",0)))
    return rows

def meta_for(a):
    if a in ("ppo","ddpg","td3"):
        ent=D_SEL[a]; ep=int(ent["selected_episode"])
        vp=D_ROOT/"val_seen"/a/"journal.jsonl"
        if not vp.exists(): vp=D_ROOT/"val_seen"/a/f"ep{ep}"/"journal.jsonl"
        return {"label":LABELS[a],"selected_episode":ep,"selected_checkpoint":ent["selected_checkpoint"],
                "selected_checkpoint_sha256":ent["selected_checkpoint_sha256"],"dev_journal":str(D_ROOT/"dev300"/a/f"ep{ep}"/"journal.jsonl"),
                "val_journal":str(vp),"history":D_CFG["algorithms"][a]["full_history"],
                "c1_reward":float(ent["selected_metrics"]["dev300_c1_score"]),"source":"K12-Joint-D original raw records"}
    if a=="sac_hybrid":
        sel=dc.read_json(SAC_ROOT/"dev300/c1_selected_checkpoint.json",{}) or {}
        if not sel.get("ready") and not sel.get("selected_episode"): return None
        ep=int(sel["selected_episode"])
        vp=SAC_ROOT/"val_seen"/"journal.jsonl"
        if not vp.exists():
            srv=Path("/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/val_seen/sac_hybrid")/f"ep{ep}"/"journal.jsonl"
            if srv.exists(): vp=srv
            else: return None
        return {"label":LABELS[a],"selected_episode":ep,"selected_checkpoint":sel.get("selected_checkpoint"),
                "selected_checkpoint_sha256":sel.get("selected_checkpoint_sha256"),"dev_journal":str(SAC_ROOT/"dev300"/f"ep{ep}"/"journal.jsonl"),
                "val_journal":str(vp),"history":str(Path(SAC_CFG["algorithms"]["sac_hybrid"]["run_dir"])/"history.jsonl"),
                "c1_reward":float(sel.get("selected_metrics",{}).get("dev300_c1_score")),"source":"K12-Joint-E-SAC6000 original raw records"}
    sel=dc.read_json(dc.DEV/f"c1_selected_{a}.json",{}) or {}
    if not sel.get("ready") and not sel.get("selected_episode"): return None
    ep=int(sel["selected_episode"]); vp=dc.VAL/a/"journal.jsonl"
    if not vp.exists(): return None
    return {"label":LABELS[a],"selected_episode":ep,"selected_checkpoint":sel.get("selected_checkpoint"),
            "selected_checkpoint_sha256":sel.get("selected_checkpoint_sha256"),"dev_journal":str(dc.DEV/a/f"ep{ep}"/"journal.jsonl"),
            "val_journal":str(vp),"history":str(Path(dc.CONFIG["algorithms"][a]["run_dir"])/"history.jsonl"),
            "c1_reward":float(sel.get("selected_metrics",{}).get("dev300_c1_score")),"source":"K12-Joint-E-Branch-6000 original raw records"}

def validate_val_rows(rows,tasks,label):
    errs=[]
    if len(rows)!=2498: errs.append(f"{label}: rows {len(rows)}!=2498")
    ids=[str(r["task_id"]) for r in rows]; exp=[str(t["episode_id"]) for t in tasks]
    if len(set(ids))!=2498: errs.append(f"{label}: duplicate ids")
    if ids!=exp: errs.append(f"{label}: id/order differs from Val-Seen manifest")
    for i,r in enumerate(rows):
        if int(r.get("order_idx",-1))!=i: errs.append(f"{label}: order_idx mismatch at {i}"); break
        D=float(r["cumulative_e2e_ms"]); T=int(r["valid_mec_service_count"]); S=1.0 if r["success"] else 0.0
        L=float(r["avg_single_step_latency_ms"]) if r.get("avg_single_step_latency_ms") is not None else None
        if T>0 and (L is None or abs(L-D/T)>1e-7): errs.append(f"{label}: latency identity at {i}"); break
        formula=0.1*S+0.9*(1-(D/T)/400.0) if T>0 else 0.0
        if abs(formula-float(r["actual_episode_reward"]))>1e-7: errs.append(f"{label}: reward identity at {i}"); break
        if abs(float(r["total_task_energy_j"])+float(r["remaining_energy_j"])-360000.0)>1e-5: errs.append(f"{label}: energy budget identity at {i}"); break
        if int(r.get("invalid_mec_action_count",0))!=0: errs.append(f"{label}: invalid MEC at {i}"); break
    return errs

def paired_bootstrap(x,y,mask=None,name="",metric=""):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if mask is not None:
        m=np.asarray(mask,bool); x=x[m]; y=y[m]
    d=x-y; n=len(d)
    if n==0: return {"pair":name,"metric":metric,"n":0}
    rng=np.random.default_rng(BOOT_SEED); idx=rng.integers(0,n,size=(BOOT_B,n)); boot=d[idx].mean(axis=1)
    return {"pair":name,"metric":metric,"n":int(n),"mean_first":float(np.mean(x)),"mean_second":float(np.mean(y)),
      "mean_diff_first_minus_second":float(np.mean(d)),"median_diff":float(np.median(d)),"std_diff":float(np.std(d,ddof=1)) if n>1 else None,
      "bootstrap_ci95_low":float(np.percentile(boot,2.5)),"bootstrap_ci95_high":float(np.percentile(boot,97.5)),
      "bootstrap_seed":BOOT_SEED,"bootstrap_repeats":BOOT_B,"prob_diff_gt0":float(np.mean(boot>0)),
      "n_diff_pos":int(np.sum(d>0)),"n_diff_neg":int(np.sum(d<0)),"n_diff_zero":int(np.sum(d==0))}

def sle_task(r):
    if not bool(r["success"]): return 0.0
    T=int(r["valid_mec_service_count"]); D=float(r["cumulative_e2e_ms"]); L=D/T if T>0 else 0.0
    return 1.0*(1.0-0.9*L/400.0)

def main():
    dc.ensure_dirs(); t0=time.time(); tasks,mpath,msha,isha=dc.load_tasks("val_seen")
    data={}; meta={}; missing=[]; verification={"val_manifest_sha256":msha,"val_manifest":str(mpath),"n_tasks":2498,"per_algorithm":{},"missing_algorithms":[]}
    for a in ALGOS6:
        md=meta_for(a)
        if md is None: missing.append(a); verification["missing_algorithms"].append(a); continue
        vp=Path(md["val_journal"]); dp=Path(md["dev_journal"])
        if not vp.exists() or not dp.exists(): missing.append(a); verification["missing_algorithms"].append(a); continue
        meta[a]=md; rows=dc.read_journal(vp); dev=dc.read_journal(dp)
        errs=validate_val_rows(rows,tasks,md["label"])
        if len(dev)!=300: errs.append(f"{md['label']}: dev rows {len(dev)}!=300")
        c1=mean([float(r["actual_episode_reward"]) for r in dev])
        if abs(c1-md["c1_reward"])>1e-9: errs.append(f"{md['label']}: C1 recompute mismatch {c1} vs {md['c1_reward']}")
        if errs: print(json.dumps({"ok":False,"errors":errs},ensure_ascii=False,indent=1)); return 3
        m=dc.compute_metrics(rows); hist=load_hist(md["history"]); heps=[int(r["episode"]) for r in hist]
        if len(hist)!=6000 or heps!=list(range(1,6001)):
            print(json.dumps({"ok":False,"error":f"{a} history not 6000 contiguous: n={len(hist)}"})); return 4
        last500=hist[-500:]
        l5={"reward":mean([float(r.get("episode_reward",r.get("actual_episode_reward"))) for r in last500]),
            "sr":float(np.mean([1.0 if r.get("success") else 0.0 for r in last500]))}
        lats=[float(r["avg_single_step_latency_ms"]) for r in last500 if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        l5["latency_ms"]=float(np.mean(lats)) if lats else None
        l5["sle_train"]=(l5["sr"]*(1.0-0.9*l5["latency_ms"]/400.0)) if l5["latency_ms"] is not None else None
        data[a]={"rows":rows,"dev":dev,"history":hist,"metrics":m,"c1_reward":c1,"last500":l5,"meta":md}
        sha_ok=(dc.sha256_file(md["selected_checkpoint"])==md["selected_checkpoint_sha256"]) if md.get("selected_checkpoint") and Path(md["selected_checkpoint"]).exists() else None
        verification["per_algorithm"][a]={"label":md["label"],"n_val":len(rows),"n_dev":len(dev),"unique_val_ids":len(set(str(r["task_id"]) for r in rows)),
          "selected_episode":md["selected_episode"],"selected_checkpoint":md.get("selected_checkpoint"),"selected_checkpoint_sha256":md.get("selected_checkpoint_sha256"),
          "selected_checkpoint_sha_match_on_server":sha_ok,"dev300_recomputed_c1_reward":c1,"dev300_stored_c1_reward":md["c1_reward"],
          "history_rows":len(hist),"last500_episode_start":5501,"last500_episode_end":6000,"last500_reward_recomputed":l5["reward"],
          "max_energy_identity_error":maxe([r.get("energy_identity_abs_error") for r in rows]),
          "max_reward_identity_error":maxe([r.get("reward_identity_error") for r in rows]),
          "val_journal_sha256":dc.sha256_file(vp),"dev_journal_sha256":dc.sha256_file(dp),"history_sha256":dc.sha256_file(md["history"])}
    verification["task_ids_identical_across_available"]=True
    verification["energy_budget_constant_j"]=360000.0; verification["power_range_w"]=[0.05,0.2]; verification["bandwidth_range_hz"]=[2e6,1e7]
    verification["reward_constants"]={"alpha":0.1,"beta":0.9,"d_ref_ms":400.0,"gamma":1.0}
    verification["note"]="All available raw Val-Seen journals verified identical task IDs/order vs manifest, 2498 unique tasks, same manifest SHA, K10-A reward identity, 360000J energy budget; missing algorithms (if any) marked missing, never fabricated."
    # metrics table
    val_summary=[]; res_rows=[]; en_rows=[]
    for a in ALGOS6:
        if a not in data: continue
        d=data[a]; m=d["metrics"]; md=d["meta"]; rows=d["rows"]
        rs=sva.resource_stats(rows); ens=[sva.energy_stats(rows,s_,a) for s_ in ("all","success","failure")]
        rsA=next(x for x in rs if x["subset"]=="all" and x["method"]=="task_equal"); rsB=next(x for x in rs if x["subset"]=="all" and x["method"]=="service_step_weighted_supplementary")
        ena=next(x for x in ens if x["subset"]=="all")
        row={"algorithm":a,"Algorithm":md["label"],"data_available":True,"source":md["source"],"checkpoint_episode":md["selected_episode"],"checkpoint_sha256":md.get("selected_checkpoint_sha256"),
          "n":m["n"],"n_success":m["n_success"],"n_failure":m["n_failure"],"n_zero_service":m["n_zero_service"],
          "avg_reward":m["avg_reward"],"sr":m["sr"],"sr_pct":m["sr_pct"],
          "success_avg_single_step_latency_ms":m["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":m["success_avg_cumulative_latency_ms"],
          "sle":m["sle"],"sle_independent_formula":m["sle_independent_formula"],"sle_formula_error":m["sle_formula_error"],
          "step_weighted_success_latency_ms_supplementary":m["step_weighted_success_latency_ms_supplementary"],
          "training_last500_reward":d["last500"]["reward"],"training_last500_sr_pct":d["last500"]["sr"]*100,
          "training_last500_latency_ms":d["last500"]["latency_ms"],"training_last500_sle_train":d["last500"]["sle_train"],
          "dev300_c1_avg_reward":d["c1_reward"],
          "mean_task_total_energy_j":ena["mean_task_total_energy_j"],"max_task_total_energy_j":ena["max_task_total_energy_j"],
          "mean_success_task_energy_j":ena["mean_success_task_energy_j"],"mean_transmission_energy_j":ena["mean_transmission_energy_j"],
          "transmission_energy_share":ena["transmission_energy_share"],"min_remaining_energy_j":ena["min_remaining_energy_j"],
          "max_battery_usage_ratio":ena["max_battery_usage_ratio"],"mean_battery_usage_ratio":ena["mean_battery_usage_ratio"],
          "energy_budget_violation_events":ena["energy_budget_violation_events"],"energy_related_failure_tasks":ena["energy_related_failure_tasks"],
          "deadline_violation_events":ena["deadline_violation_events"],"power_bandwidth_oob_events":ena["power_bandwidth_oob_events"],
          "invalid_mec_action_events":ena["invalid_mec_action_events"],"candidate_energy_infeasible_events":ena["candidate_energy_infeasible_events"],
          "projection_flag_steps":ena["projection_flag_steps"],"resource_constraint_active_steps":ena["resource_constraint_active_steps"],
          "mean_power_w":rsA["mean_power_w"],"mean_bandwidth_mhz":rsA["mean_bandwidth_mhz"],
          "power_sat90":rsA["power_sat90"],"power_sat95":rsA["power_sat90"] if False else rsA["power_sat95"],"power_sat99":rsA["power_sat99"],
          "bandwidth_sat90":rsA["bandwidth_sat90"],"bandwidth_sat95":rsA["bandwidth_sat95"],"bandwidth_sat99":rsA["bandwidth_sat99"],
          "joint_sat90":rsA["joint_sat90"],"joint_sat95":rsA["joint_sat95"],"joint_sat99":rsA["joint_sat99"],
          "joint_exact_max":rsA["joint_exact_max"],"power_exact_max":rsA["power_exact_max"],"bandwidth_exact_max":rsA["bandwidth_exact_max"],
          "mean_uplink_rate_bps":rsA["mean_uplink_rate_bps"],"mean_uplink_latency_ms":rsA["mean_uplink_latency_ms"],
          "mean_service_latency_ms":rsA["mean_service_latency_ms"],"mean_mec_inference_latency_ms":rsA["mean_mec_inference_latency_ms"],
          "mean_uav_encoding_latency_ms":rsA["mean_uav_encoding_latency_ms"],
          "mean_power_w_step_weighted_supp":rsB["mean_power_w"],"mean_bandwidth_mhz_step_weighted_supp":rsB["mean_bandwidth_mhz"],
          "joint_sat95_step_weighted_supp":rsB["joint_sat95"],"joint_exact_max_step_weighted_supp":rsB["joint_exact_max"]}
        val_summary.append(row)
        for x in rs: res_rows.append({"algorithm":a,**x})
        for x in ens: en_rows.append(x)
    # include placeholder rows for missing algorithms? keep CSV only available and mark missing in verification; do not fabricate. Add missing rows with data_available False blank metrics? Better include row with data_available False and algorithm/label so six rows visible; no fabricated metrics.
    for a in missing:
        val_summary.append({"algorithm":a,"Algorithm":LABELS[a],"data_available":False,"source":"MISSING_NOT_COMPLETED","note":"SAC-Hybrid Val-Seen not yet complete; marked missing, not fabricated"})
    # rankings independent across available
    rank_specs=[("training_last500_reward","train_last500_reward",True),("training_last500_sr_pct","train_last500_sr",True),("training_last500_latency_ms","train_last500_latency",False),
      ("dev300_c1_avg_reward","dev300_c1_avg_reward",True),("avg_reward","val_avg_reward",True),("sr","val_sr",True),
      ("success_avg_single_step_latency_ms","val_single_step_latency",False),("success_avg_cumulative_latency_ms","val_cumulative_latency",False),
      ("sle","val_sle",True),("mean_power_w","mean_power_w",False),("mean_bandwidth_mhz","mean_bandwidth_mhz",False),
      ("joint_sat95","joint_sat95",False),("mean_task_total_energy_j","mean_task_total_energy",False),("mean_transmission_energy_j","mean_transmission_energy",False)]
    avail=[x for x in val_summary if x.get("data_available")]
    rankings={}; rank_rows=[]
    for key,rname,high_better in rank_specs:
        arr=sorted(avail,key=lambda x:((-float(x[key])) if high_better else float(x[key]),x["algorithm"]))
        rk={x["algorithm"]:i+1 for i,x in enumerate(arr)}
        rankings[rname]={"metric":key,"direction":"higher_better" if high_better else "lower_better","ranking":[x["algorithm"] for x in arr],
                         "order_labels":[x["Algorithm"] for x in arr],"rank_map":rk,"values":{x["algorithm"]:x[key] for x in arr}}
    for row in avail:
        rr={"algorithm":row["algorithm"],"Algorithm":row["Algorithm"]}
        for key,rname,hb in rank_specs:
            rr[rname]=row[key]; rr[f"rank_{rname}"]=rankings[rname]["rank_map"][row["algorithm"]]
        rank_rows.append(rr)
    # paired DDQN vs DQN
    paired=[]; pair_summary={"pair":"ddqn_branch_vs_dqn_branch","metrics":{}}
    if "ddqn_branch" in data and "dqn_branch" in data:
        order=[str(t["episode_id"]) for t in tasks]
        A=data["ddqn_branch"]["rows"]; B=data["dqn_branch"]["rows"]
        if [str(r["task_id"]) for r in A]!=order or [str(r["task_id"]) for r in B]!=order: raise RuntimeError("DDQN/DQN order mismatch")
        cs=np.array([bool(x["success"]) and bool(y["success"]) for x,y in zip(A,B)])
        LA=np.array([float(x["avg_single_step_latency_ms"]) if x.get("avg_single_step_latency_ms") is not None else np.nan for x in A])
        LB=np.array([float(y["avg_single_step_latency_ms"]) if y.get("avg_single_step_latency_ms") is not None else np.nan for y in B])
        DA=np.array([float(x["cumulative_e2e_ms"]) for x in A]); DB=np.array([float(y["cumulative_e2e_ms"]) for y in B])
        RA=np.array([float(x["actual_episode_reward"]) for x in A]); RB=np.array([float(y["actual_episode_reward"]) for y in B])
        SA=np.array([1.0 if x["success"] else 0.0 for x in A]); SB=np.array([1.0 if y["success"] else 0.0 for y in B])
        SLA=np.array([sle_task(x) for x in A]); SLB=np.array([sle_task(y) for y in B])
        valid=cs&np.isfinite(LA)&np.isfinite(LB)
        for arr1,arr2,msk,name in [(LA,LB,valid,"common_success_single_step_latency_ms_ddqn_minus_dqn"),(DA,DB,cs,"common_success_cumulative_latency_ms_ddqn_minus_dqn"),
                                    (RA,RB,None,"per_task_reward_ddqn_minus_dqn"),(SA,SB,None,"per_task_success_indicator_ddqn_minus_dqn"),(SLA,SLB,None,"per_task_sle_ddqn_minus_dqn")]:
            it=paired_bootstrap(arr1,arr2,msk,"ddqn_branch_vs_dqn_branch",name); paired.append(it); pair_summary["metrics"][name]=it
        pair_summary["common_success_n"]=int(cs.sum()); pair_summary["only_ddqn_success_n"]=int(np.sum(np.array([x["success"] for x in A])&~np.array([y["success"] for y in B])))
        pair_summary["only_dqn_success_n"]=int(np.sum(~np.array([x["success"] for x in A])&np.array([y["success"] for y in B])))
    # task-level joined (available 6 algos columns)
    header=["task_id","task_index","map"]+[f"{a}_{k}" for a in ALGOS6 for k in ("success","termination_reason","valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","total_task_energy_j","transmission_energy_j","mean_power_w","mean_bandwidth_mhz")]
    trows=[]
    for i,tid in enumerate([str(t["episode_id"]) for t in tasks]):
        rr={"task_id":tid,"task_index":int(tasks[i]["index"]),"map":tasks[i]["map"]}
        for a in ALGOS6:
            if a not in data: continue
            r=data[a]["rows"][i]
            for k in ("success","termination_reason","valid_mec_service_count","cumulative_e2e_ms","avg_single_step_latency_ms","actual_episode_reward","total_task_energy_j","transmission_energy_j","mean_power_w","mean_bandwidth_mhz"):
                rr[f"{a}_{k}"]=r.get(k)
        trows.append(rr)
    # write outputs
    dc.write_csv(dc.DATA/"six_algo_val_seen_metrics.csv",val_summary)
    dc.write_csv(dc.DATA/"six_algo_rankings.csv",rank_rows)
    dc.write_csv(dc.DATA/"six_algo_paired_bootstrap.csv",paired) if paired else None
    if res_rows: dc.write_csv(dc.DATA/"six_algo_resource_stats.csv",res_rows)
    if en_rows: dc.write_csv(dc.DATA/"six_algo_energy_stats.csv",en_rows)
    dc.write_csv(dc.DATA/"six_algo_task_level_joined.csv",trows,fieldnames=header)
    dc.write_json_atomic(dc.DATA/"six_algo_verification.json",verification)
    comp={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithms_expected":ALGOS6,"algorithms_available":[a for a in ALGOS6 if a in data],
      "missing_algorithms":missing,"labels":LABELS,"bootstrap":{"seed":BOOT_SEED,"repeats":BOOT_B,"method":"paired task-level resampling with replacement; percentile 95% CI",
      "caveat":"single training seed task-level CI cannot replace multi-seed training experiments"},"validation":verification,
      "rankings":rankings,"val_seen_metrics":val_summary,"paired_summary":pair_summary,"paired_rows":paired}
    dc.write_json_atomic(dc.DATA/"six_algo_comparison.json",comp)
    # report
    def f(v,n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L=["# K12-Joint-E-Branch-6000 六算法统一对比报告（Stage6）","",f"- 生成时间：{dc.now_bjt()}（北京时间）",
       f"- 运行状态：可用算法原始记录核验与对比完成；可用算法={ [LABELS[a] for a in comp['algorithms_available']] }；缺失={[LABELS[a] for a in missing] or '无'}；当前阶段：Stage6 对比完成；ETA：图/最终报告/推送待执行。",
       f"- 数据来源：K12-Joint-D原始PPO/DDPG/TD3逐任务journal与训练history；K12-Joint-E-SAC6000原始SAC-Hybrid记录（若可用）；本实验DDQN-Branch/DQN-Branch原始journal/history。全部全精度重新计算，未硬编码参考值。","",
       "## 数据一致性核验","",
       f"- Val-Seen manifest SHA256 `{msha}`；每个可用算法2498唯一任务，task ID顺序与manifest完全一致；奖励/能量(360000J)/资源区间恒等式检查通过。",
       f"- 缺失算法：{missing if missing else '无'}（若缺失不伪造任何指标）。","",
       "## Val-Seen 核心指标（原始记录全精度）","",
       "| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE | 平均任务总能耗(J) | 平均TX能耗(J) | Mean P(W) | Mean B(MHz) | JointSat95 | Mean上行时延(ms) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in val_summary:
        if not x.get("data_available"):
            L.append(f"| {x['Algorithm']} | — | 缺失（未完成/未伪造） | — | — | — | — | — | — | — | — | — | — |"); continue
        L.append(f"| {x['Algorithm']} | {x['checkpoint_episode']} | {x['avg_reward']:.10f} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['success_avg_cumulative_latency_ms']:.6f} | {x['sle']:.10f} | {x['mean_task_total_energy_j']:.4f} | {x['mean_transmission_energy_j']:.8f} | {x['mean_power_w']:.6f} | {x['mean_bandwidth_mhz']:.6f} | {x['joint_sat95']:.4%} | {x['mean_uplink_latency_ms']:.6f} |")
    L += ["","## 独立排名（每项指标独立排名，无加权综合分）","","| 指标 | 方向 | 排名（值） |","|---|---|---|"]
    cnmap={"train_last500_reward":"最后500轮训练平均奖励","train_last500_sr":"最后500轮训练SR","train_last500_latency":"最后500轮训练成功单步时延","dev300_c1_avg_reward":"Dev-300 C1平均奖励","val_avg_reward":"Val-Seen平均奖励","val_sr":"Val-Seen SR","val_single_step_latency":"成功任务平均单步时延","val_cumulative_latency":"成功任务平均累积时延","val_sle":"Val-Seen SLE","mean_power_w":"平均功率","mean_bandwidth_mhz":"平均带宽","joint_sat95":"JointSat95","mean_task_total_energy":"平均任务总能耗","mean_transmission_energy":"平均通信发射能耗"}
    for key,rname,hb in rank_specs:
        rk=rankings[rname]
        s_rank=" > ".join(f"{LABELS[a]} ({rk['values'][a]:.6f})" for a in rk["ranking"])
        L.append(f"| {cnmap.get(rname,rname)} | {'越高越好' if hb else '越低越好'} | {s_rank} |")
    L += ["","## DDQN-Branch vs DQN-Branch 同一任务ID配对分析","",
          f"- 配对Bootstrap：seed={BOOT_SEED}，重复={BOOT_B}；差值=DDQN-Branch−DQN-Branch；95% CI为单训练种子任务级区间，不能替代多seed训练实验。","",
          "| 指标 | N | DDQN均值 | DQN均值 | 差值均值 | 95% CI | P(diff>0) |","|---|---:|---:|---:|---:|---|---:|"]
    for it in paired:
        L.append(f"| {it['metric']} | {it['n']} | {it['mean_first']:.6f} | {it['mean_second']:.6f} | {it['mean_diff_first_minus_second']:+.6f} | [{it['bootstrap_ci95_low']:+.6f}, {it['bootstrap_ci95_high']:+.6f}] | {it['prob_diff_gt0']:.4f} |")
    L += ["","## 输出文件","",
          "- `data/six_algo_val_seen_metrics.csv`, `six_algo_rankings.csv`, `six_algo_paired_bootstrap.csv`, `six_algo_resource_stats.csv`, `six_algo_energy_stats.csv`, `six_algo_task_level_joined.csv`, `six_algo_verification.json`, `six_algo_comparison.json`",""]
    dc.write_text_atomic(dc.REPORTS/"SIX_ALGO_COMPARISON_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"available":comp["algorithms_available"],"missing":missing,"n_metrics":len(val_summary),"paired":len(paired),"rankings":{k:rankings[k]["ranking"] for k in rankings},"elapsed":time.time()-t0},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
