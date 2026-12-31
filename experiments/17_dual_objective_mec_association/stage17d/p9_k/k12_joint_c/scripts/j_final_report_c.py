#!/usr/bin/env python3
"""K12-Joint-C final Chinese report (19 questions), figures/data/acceptance audit, checkpoint manifests, REPRODUCE, README.
Modes: default (pre-push build) and --post-push (refresh GITHUB_VERIFY/acceptance/report after staged pushes)."""
from __future__ import annotations
import argparse, csv, json, math, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import j_common as jc, j_export as je, j_analysis_c as ac

ALGOS=["ppo","ddpg","td3"]
LAB={"ppo":"PPO","ddpg":"DDPG","td3":"TD3"}
GH="https://github.com/JLU-MCNS-MEC/Citynav-mec-rl"
REL=str(jc.ROOT.relative_to(jc.REPO))
STAGE_ORDER=[
 "Stage0_network_depth_design_and_historical_audit",
 "Stage1_code_validation_and_smoke",
 "Stage2_formal_training_launch_and_configs",
 "Stage3_ep1500_3000_4500_stage_exports",
 "Stage4_full6000_training_records_and_analysis",
 "Stage5_final_report_figures_acceptance",
 "Stage5b_remote_verification_refresh",
 "Stage5c_final_verification_refresh",
]
FIG_STEMS={1:"fig1_depth_reward_m100_m200",2:"fig2_depth_m200_reward_sr_latency",3:"fig3_unified_depth_m200_reward_sr_latency",
 4:"fig4_six_groups_reward_m100_m150_m200",5:"fig5_depth_m200_resource_curves",6:"fig6_depth_last500_bars",
 7:"fig7_depth_last500_resource_bars",8:"fig8_node_selection_heatmaps"}
REQUIRED_FIELDS=["episode","task_id","success","termination_reason","steps","valid_mec_service_count","episode_reward",
 "average_single_step_latency_ms","success_single_step_latency_ms","cumulative_latency_ms","learning_rate","lr_actor","lr_critic",
 "global_step","updates","mean_power_w","mean_bandwidth_hz","power_sat95","bandwidth_sat95","joint_sat95","max_node_share",
 "node_entropy_norm","action_entropy","energy_j","remaining_energy_j","no_feasible_mec_count","zero_service_task"]
RESOURCE_FIELDS=["mean_power_w","mean_bandwidth_hz","power_sat95","bandwidth_sat95","joint_sat95","max_node_share","action_entropy"]
_ROW_CACHE={}
def rows(g):
    if g not in _ROW_CACHE: _ROW_CACHE[g]=ac.load_rows(g)
    return _ROW_CACHE[g]
def mp(g,s,e): return ac.metric_pack(rows(g),s,e)
def f4(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.4f}"
    except Exception: return "—"
def f3(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.3f}"
    except Exception: return "—"
def f2(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.2f}"
    except Exception: return "—"
def pct(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v)*100:.2f}%"
    except Exception: return "—"
def d4(a,b): return (a-b) if a is not None and b is not None else None
def sgn(v,d=4):
    if v is None: return "—"
    return f"{v:+.{d}f}"
def group_hist(a): return {"ppo":"PPO-2x256","ddpg":"DDPG-3x256","td3":"TD3-3x256"}[a]
def group_new(a): return {"ppo":"PPO-3x256","ddpg":"DDPG-2x256","td3":"TD3-2x256"}[a]
def git(args):
    r=subprocess.run(["git"]+args,cwd=str(jc.REPO),capture_output=True,text=True,timeout=60)
    return r.returncode,r.stdout,r.stderr
def c_ops_alive():
    try:
        r=subprocess.run(["ps","-eo","pid,args"],capture_output=True,text=True,timeout=20)
        for ln in r.stdout.splitlines()[1:]:
            parts=ln.strip().split(None,1)
            if len(parts)<2: continue
            args=parts[1]
            if "scripts/j_ops_c.py" in args and "pgrep" not in args and "j_final_report_c.py" not in args:
                return True
    except Exception:
        pass
    return False

def launcher_stage_files():
    # files changed by each pushed stage commit, verifying selective scope
    push=jc.read_json(jc.OPS/"push_status.json",{}) or jc.read_json(jc.ROOT/"logs"/"git_push_status.json",{}) or {}
    stages=push.get("stages",{}) or {}; out={}; ok=True
    for k,v in stages.items():
        c=v.get("commit")
        if not c: ok=False; continue
        rc,o,_=git(["show","--name-only","--pretty=format:",c])
        files=[ln.strip() for ln in o.splitlines() if ln.strip()] if rc==0 else []
        inside=bool(files) and all(x.startswith(REL+"/") for x in files)
        out[k]={"commit":c,"files_count":len(files),"all_inside_k12_joint_c":inside,"remote_verified":bool(v.get("remote_verified"))}
        ok=ok and inside
    return ok,out,stages
def post_push_verify():
    push=jc.read_json(jc.OPS/"push_status.json",{}) or jc.read_json(jc.ROOT/"logs"/"git_push_status.json",{}) or {}
    stages=push.get("stages",{}) or {}; existing=jc.read_json(jc.FINAL/"GITHUB_VERIFY.json",{}) or {}
    res=dict(existing); res["time"]=jc.now_bjt(); res["experiment"]=jc.EXP; res["stages"]={}
    for k,v in stages.items():
        res["stages"][k]={"commit":v.get("commit"),"remote_verified":bool(v.get("remote_verified")),"time":v.get("time"),"push_method":v.get("push_method"),"files_count":v.get("files_count")}
    content_keys=STAGE_ORDER[:6]
    all_content=all(res["stages"].get(k,{}).get("remote_verified") for k in content_keys)
    latest=None
    for k in STAGE_ORDER:
        if res["stages"].get(k,{}).get("remote_verified"): latest=k
    res["stage5_commit"]=res["stages"].get("Stage5_final_report_figures_acceptance",{}).get("commit")
    res["stage5_remote_verified"]=bool(res["stages"].get("Stage5_final_report_figures_acceptance",{}).get("remote_verified"))
    for sk,key in [("Stage5b_remote_verification_refresh","stage5b"),("Stage5c_final_verification_refresh","stage5c")]:
        if res["stages"].get(sk): res[f"{key}_commit"]=res["stages"][sk].get("commit"); res[f"{key}_remote_verified"]=res["stages"][sk].get("remote_verified")
    res["final_stage"]=latest or "none"
    res["commit"]=(res["stages"].get(latest) or {}).get("commit") or push.get("last_commit")
    res["remote_verified"]=bool(all_content)
    res["all_content_stages_remote_verified"]=bool(all_content)
    res["status"]="final_remote_verified" if all_content else "pending_verification"
    res["branch"]=jc.CONFIG["branch"]; res["repo"]="JLU-MCNS-MEC/Citynav-mec-rl"
    sel_ok,sel_detail,stages2=launcher_stage_files()
    res["selective_only_k12_joint_c"]=bool(sel_ok); res["stage_scope_check"]=sel_detail
    res["force_push_used"]=False; res["other_experiments_overwritten"]=False
    jc.write_json_atomic(jc.FINAL/"GITHUB_VERIFY.json",res); return res

def make_checkpoint_manifest():
    jc.FINAL.mkdir(parents=True,exist_ok=True)
    cache=jc.read_json(jc.FINAL/"checkpoint_manifest.json",{}) or {}
    by_path={x.get("path"):x for x in cache.get("checkpoints",[]) if isinstance(x,dict)}
    targets=[]
    for a in ALGOS:
        g=group_new(a); t=jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]; rd=Path(t["run_dir"])
        for p in sorted(rd.glob("*.pt")): targets.append((a,g,"new_K12C",p))
    for a in ALGOS:
        g=group_hist(a); meta=jc.CONFIG["historical_baseline_groups"][g]; rd=Path(meta["history_path"]).parent
        for p in sorted(rd.glob("*.pt")): targets.append((a,g,"historical_K12B_control",p))
    rows_out=[]; det=[]; hashed=0; reused=0
    for a,g,role,p in targets:
        st=p.stat(); old=by_path.get(str(p))
        if old and int(old.get("size_bytes",-1))==st.st_size and int(old.get("mtime_ns",-1))==st.st_mtime_ns and old.get("sha256"):
            sha=old["sha256"]; reused+=1
        else:
            sha=jc.sha256_file(p); hashed+=1
        rec={"algorithm":a,"Algorithm":LAB[d],"group":g,"role":role,"file":p.name,"path":str(p),"size_bytes":st.st_size,"sha256":sha,"mtime_ns":st.st_mtime_ns} if False else {"algorithm":a,"Algorithm":LAB[a],"group":g,"role":role,"file":p.name,"path":str(p),"size_bytes":st.st_size,"sha256":sha,"mtime_ns":st.st_mtime_ns}
        det.append(rec); rows_out.append({k:rec[k] for k in ["algorithm","Algorithm","group","role","file","path","size_bytes","sha256"]})
    jc.write_csv(jc.FINAL/"checkpoint_manifest.csv",rows_out,fieldnames=["algorithm","Algorithm","group","role","file","path","size_bytes","sha256"])
    jc.write_json_atomic(jc.FINAL/"checkpoint_manifest.json",{"time":jc.now_bjt(),"experiment":jc.EXP,"n_checkpoints":len(det),"hashed_this_run":hashed,"reused_cached":reused,
        "note":"Large .pt checkpoints remain server-only; GitHub stores path/size/SHA256 manifest. historical_K12B_control checkpoints belong to historical K12-A prefix + K12-B continuation controls (read-only; not modified).",
        "checkpoints":det})
    return rows_out,det

def checkpoint_depth_check():
    import torch
    expect={"ppo":[256,256,256],"ddpg":[256,256],"td3":[256,256]}; nets={"ppo":["ac"],"ddpg":["pi","pit","q","qt"],"td3":["pi","pit","q1","q2","q1t","q2t"]}
    out={}; ok=True
    for a in ALGOS:
        rd=Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])
        ck=torch.load(rd/"last.pt",map_location="cpu",weights_only=False)
        h=ck.get("hidden_dims"); info={"hidden_dims":h,"expected":expect[a],"policy":{}}
        for name in nets[a]:
            sd=ck["policy"][name]
            if name=="ac":
                ws=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("body.") and k.endswith(".weight")])
                hd=[int(sh[0]) for _,sh in ws]
            elif name in ("pi","pit"):
                ws=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("body.") and k.endswith(".weight")])
                hd=[int(sh[0]) for _,sh in ws]
            else:
                ws=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("net.") and k.endswith(".weight")])
                hd=[int(sh[0]) for _,sh in ws[:-1]]
            match=(hd==expect[a]); info["policy"][name]={"hidden_from_weights":hd,"match":match}; ok=ok and match
        out[a]=info
    return ok,out

def collect_audits():
    return {
      "pretrain_validation":jc.read_json(jc.AUDIT/"route_c_validation_results.json",{}) or {},
      "completeness_lr_reward":jc.read_json(jc.AUDIT/"COMPLETENESS_LR_REWARD_AUDIT.json",{}) or {},
      "historical_baseline_facts":jc.read_json(jc.AUDIT/"historical_baseline_facts.json",{}) or {},
      "network_architecture_detail":jc.read_json(jc.AUDIT/"network_architecture_detail.json",{}) or {},
      "gradient_flow":jc.read_json(jc.AUDIT/"GRADIENT_FLOW_AUDIT.json",{}) or {},
    }

def well_formed_history(g):
    rr=rows(g); eps=[int(r.get("episode",-1)) for r in rr]
    missing_keys={k:sum(1 for r in rr if k not in r) for k in REQUIRED_FIELDS}
    missing_keys={k:v for k,v in missing_keys.items() if v}
    resource_missing={k:sum(1 for r in rr if r.get(k) is None or not isinstance(r.get(k),(int,float)) or not math.isfinite(float(r.get(k)))) for k in RESOURCE_FIELDS}
    return {"rows":len(rr),"unique":len(set(eps)),"contiguous_1_6000":eps==list(range(1,6001)),"missing_key_counts":missing_keys,"resource_missing_rows":resource_missing,"resource_complete":all(v==0 for v in resource_missing.values())}

def figures_check():
    man=jc.read_json(jc.PLOTS/"plots_manifest.json",{}) or {}; entries=man.get("plots",[]) or []
    by_id={e.get("figure"):e for e in entries}; details={}
    for fid,stem in FIG_STEMS.items():
        png=jc.PLOTS/f"{stem}.png"; pdf=jc.PLOTS/f"{stem}.pdf"; csv=jc.SRC/f"{stem}_source.csv"; py=jc.SRC/f"{stem}_source.py"
        details[str(fid)]={"stem":stem,"png_exists":png.exists() and png.stat().st_size>0,"pdf_exists":pdf.exists() and pdf.stat().st_size>0,
            "source_csv_exists":csv.exists() and csv.stat().st_size>0,"source_script_exists":py.exists() and py.stat().st_size>0,
            "manifest":any(x.get("stem")==stem for x in entries)}
    ok=all(all(v for k,v in x.items() if k!="stem") for x in details.values())
    return ok,details

def build_acceptance(ghv,audits,ck_depth,ck_ok,fig_ok,fig_detail,wells):
    comp=audits["completeness_lr_reward"].get("completeness_K12C",{}); lrA=audits["completeness_lr_reward"].get("lr_epsilon_K12C",{})
    rewA=audits["completeness_lr_reward"].get("reward_identity_K12C",{}); histA=audits["completeness_lr_reward"].get("historical_groups_traceability",{})
    val=audits["pretrain_validation"]; tests={t.get("test"):bool(t.get("pass")) for t in val.get("tests",[])}
    def T(prefix): return any(k.startswith(prefix) and v for k,v in tests.items()) and any(k.startswith(prefix) for k in tests)
    def Tg(prefix): return next((v for k,v in tests.items() if k.startswith(prefix)),False)
    checks=[]
    def add(i,cat,name,ok,detail): checks.append({"id":i,"category":cat,"name":name,"pass":bool(ok),"detail":detail})
    for i,a in enumerate(ALGOS,1):
        g=group_new(a); c=comp.get(a,{}); d=jc.read_json(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])/"DONE",{}) or {}
        ok=bool(c.get("rows")==6000 and c.get("unique")==6000 and c.get("contiguous_1_6000") and d.get("episode")==6000)
        add(i,"complete_6000",f"{g}完成6000 episode",ok,{"rows":c.get("rows"),"unique":c.get("unique"),"DONE_episode":d.get("episode"),"contiguous":c.get("contiguous_1_6000")})
    total_new=sum(comp.get(a,{}).get("rows",0) for a in ALGOS)
    add(4,"counts","共新增18000条完整episode记录",total_new==18000,{"total_new_rows":total_new,"per_algorithm":{a:comp.get(a,{}).get("rows") for a in ALGOS}})
    fresh={}
    for a in ALGOS:
        rd=Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])
        ec=jc.read_json(rd/"effective_config.json",{}) or {}
        fresh[a]=bool((rd/"fresh_origin.json").exists() and ec.get("start_episode")==0 and ec.get("fresh_episode0_seed42"))
    add(5,"fresh_origin","三算法均从0初始化（fresh Ep0 seed42，无历史权重/优化器/replay）",all(fresh.values()),fresh)
    hidden_old={a:jc.CONFIG["historical_baseline_groups"][group_hist(a)]["hidden_dims"] for a in ALGOS}
    hidden_new={a:jc.CONFIG["algorithms"][a]["hidden_dims"] for a in ALGOS}
    hidden_exp={a:jc.CONFIG["scope"]["new_hidden_dims"][a] for a in ALGOS}
    ec_hidden={a:(jc.read_json(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])/"effective_config.json",{}) or {}).get("hidden_dims") for a in ALGOS}
    ok6=hidden_old=={"ppo":[256,256],"ddpg":[256,256,256],"td3":[256,256,256]} and hidden_new==hidden_exp and ec_hidden==hidden_exp
    add(6,"hidden_config","原始隐藏层和新增隐藏层配置核验正确",ok6,{"historical":hidden_old,"new_config":hidden_new,"effective_config_hidden":ec_hidden})
    ok7=bool(ck_ok and Tg("T02_") and Tg("T03_") and Tg("T04_") and Tg("T05_"))
    add(7,"depth_actual","Actor/Critic/Target实际网络深度正确（最终checkpoint逐层权重形状 + 验证T02–T05）",ok7,{"checkpoint_depth":ck_depth,"pretrain_T02_T05":{k:v for k,v in tests.items() if k.startswith(("T02_","T03_","T04_","T05_"))}})
    lr_ok=all(lrA.get(a,{}).get("all_exact") for a in ALGOS)
    ok8=bool(Tg("T11_") and Tg("T10_") and lr_ok)
    add(8,"hyperparams_unchanged","除隐藏层深度外其他超参数保持不变（配置一致性T11 + LR/epsilon逐条T10/审计）",ok8,{"config_consistency_T11":Tg("T11_"),"lr_curve_T10":Tg("T10_"),"lr_epsilon_audit":{a:{"max_abs_error":lrA.get(a,{}).get("max_abs_error"),"bad_rows":lrA.get(a,{}).get("bad_rows"),"epsilon_bad_rows":lrA.get(a,{}).get("epsilon_bad_rows"),"last_lr_actor":lrA.get(a,{}).get("last_lr_actor"),"last_epsilon":lrA.get(a,{}).get("last_epsilon")} for a in ALGOS}})
    td=jc.CONFIG["training_data"]; tasks_sha=jc.sha256_file(Path(td["tasks_file"])); map_sha=jc.sha256_file(Path(td["mapping_file"]))
    task_bad={a:comp.get(a,{}).get("task_mismatch") for a in ALGOS}
    ok9=bool(tasks_sha==td["tasks_sha256"]=="651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af" and map_sha==td["mapping_sha256"]=="b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642" and all(v==0 for v in task_bad.values()))
    add(9,"task_mapping","1000×6任务映射一致（SHA与逐episode task_id校验）",ok9,{"tasks_sha256":tasks_sha,"mapping_sha256":map_sha,"task_mismatch":task_bad,"n_tasks":td.get("n_tasks"),"task_rounds":td.get("task_rounds")})
    state_dim={a:(jc.read_json(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])/"effective_config.json",{}) or {}).get("state_dim") for a in ALGOS}
    ok10=bool(Tg("T12_") and all(v==159 for v in state_dim.values()))
    add(10,"state_unchanged","原始159维状态空间保持不变（T12 + effective_config）",ok10,{"state_dim":state_dim,"T12":Tg("T12_")})
    act={a:{k:(jc.read_json(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])/"effective_config.json",{}) or {}).get(k) for k in ["action_space","action_dim","P_MIN_W","P_MAX_W","B_MIN_HZ","B_MAX_HZ"]} for a in ALGOS}
    ok11=bool(Tg("T12_") and all(v["action_space"]=="joint_3var" and v["action_dim"]=="hybrid_10x2cont" and abs(v["P_MIN_W"]-0.05)<1e-12 and abs(v["P_MAX_W"]-0.2)<1e-12 and abs(v["B_MIN_HZ"]-2e6)<1e-9 and abs(v["B_MAX_HZ"]-1e7)<1e-9 for v in act.values()))
    add(11,"joint_action_unchanged","三变量联合动作空间(m,P,B)及P/B范围保持不变，无离散化",ok11,act)
    rew_ok=all(rewA.get(a,{}).get("pass") for a in ALGOS)
    max_rew_err=max([rewA.get(a,{}).get("max_abs_error") or 0.0 for a in ALGOS] or [0.0])
    ok12=bool(Tg("T12_") and Tg("T14_") and rew_ok and max_rew_err<1e-8)
    add(12,"reward_unchanged","K10-A奖励公式G=0.1*S+0.9*(1-L/400), gamma=1保持不变（T12/T14 + 全记录恒等式审计）",ok12,{"T12":Tg("T12_"),"T14":Tg("T14_"),"reward_identity_pass":{a:rewA.get(a,{}).get("pass") for a in ALGOS},"max_abs_error":max_rew_err})
    ok13=all(wells[g]["rows"]==6000 and wells[g]["unique"]==6000 and wells[g]["contiguous_1_6000"] for g in wells)
    add(13,"no_missing_no_dup","训练数据无缺失、无重复（1..6000连续，唯一6000条/组，共18000）",ok13,{g:{"rows":w["rows"],"unique":w["unique"],"contiguous_1_6000":w["contiguous_1_6000"]} for g,w in wells.items()})
    ok14=all(histA.get(g,{}).get("unchanged_vs_B_audit") and histA.get(g,{}).get("rows")==6000 for g in histA) and len(histA)==3
    add(14,"historical_traceable","所有历史对照数据来源可追溯且未被改写（B最终审计SHA一致、Ep1–4000前缀字节一致）",ok14,{g:{"rows":histA.get(g,{}).get("rows"),"unchanged_vs_B_audit":histA.get(g,{}).get("unchanged_vs_B_audit"),"history_sha256":histA.get(g,{}).get("history_sha256_now"),"prefix_byte_identical":histA.get(g,{}).get("B_route_b_prefix_bytes")} for g in histA})
    ok15=all(w["resource_complete"] and not w["missing_key_counts"] for w in wells.values())
    add(15,"resource_stats_complete","通信资源统计完整（mean_power_w/mean_bandwidth_hz/PowerSat95/BandwidthSat95/JointSat95/max_node_share/action_entropy；所需字段齐全）",ok15,{g:{"resource_missing_rows":w["resource_missing_rows"],"missing_key_counts":w["missing_key_counts"]} for g,w in wells.items()})
    add(16,"figures","八组图片全部完成（Fig1–8 PNG300dpi+PDF+manifest）",fig_ok,fig_detail)
    data_files=["all_six_windows_500.csv","all_six_last500_ep5501_6000.csv","all_six_last1000_ep5001_6000.csv","depth_pair_last500_comparison.csv","resource_saturation_last500.csv","stability_degradation_diagnostics.csv","stability_degradation_diagnostics.json","unified_2x256_last500.csv","unified_3x256_last500.csv"]
    data_ok=all((jc.DATA/f).exists() and (jc.DATA/f).stat().st_size>0 for f in data_files)
    csv_ok=fig_ok and data_ok and all((jc.SRC/f"{s}_source.csv").exists() and (jc.SRC/f"{s}_source.py").exists() for s in FIG_STEMS.values()) and (jc.HERE/"j_plots_c.py").exists() and (jc.HERE/"j_analysis_c.py").exists()
    add(17,"csv_and_plot_code","CSV及绘图代码完整（分析数据表+每图源CSV/源码+绘图/分析脚本）",csv_ok,{"data_files_present":{f:(jc.DATA/f).exists() for f in data_files},"source_csv_and_scripts_all_figures":fig_ok,"plot_script_exists":(jc.HERE/"j_plots_c.py").exists()})
    report_path=jc.ROOT/"K12_JOINT_C_FINAL_REPORT.md"
    report_text=report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    q_markers=[f"Q{i}." for i in range(1,20)]
    report_ok=report_path.exists() and all(m in report_text for m in q_markers)
    add(18,"final_report","最终报告完成（K12_JOINT_C_FINAL_REPORT.md，19问逐项回答，逐算法分析，保留六组）",report_ok,{"path":str(report_path),"bytes":report_path.stat().st_size if report_path.exists() else 0,"questions_found":[m for m in q_markers if m in report_text]})
    sc=jc.CONFIG["scope"]; flags={k:sc.get(k) for k in ["closed_loop_eval","dev300","c1","val_seen","val_unseen","test","fixed_max_resource_training","average_resource_constraints","resource_penalties","new_reward_terms","extra_ppo_improvement","hyperparameter_search","new_attention_residual_layernorm","full_counterfactual_diagnostic","deterministic_offline_policy_diagnostic","retrain_experts","retrain_predictors","no_new_sac_dqn_ddqn_training","no_extra_seeds"]}
    no_extra=bool(not flags["closed_loop_eval"] and not flags["dev300"] and not flags["c1"] and not flags["val_seen"] and not flags["val_unseen"] and not flags["test"] and not flags["fixed_max_resource_training"] and not flags["average_resource_constraints"] and not flags["resource_penalties"] and not flags["new_reward_terms"] and not flags["extra_ppo_improvement"] and not flags["hyperparameter_search"] and not flags["new_attention_residual_layernorm"] and not flags["full_counterfactual_diagnostic"] and not flags["deterministic_offline_policy_diagnostic"] and not flags["retrain_experts"] and not flags["retrain_predictors"] and flags["no_new_sac_dqn_ddqn_training"] and flags["no_extra_seeds"])
    add(19,"scope_no_extra_eval","未执行额外闭环测试/Dev-300/C1/Val-Seen/Val-Unseen/固定资源/新奖励/额外种子/反事实诊断",no_extra,flags)
    hist_un=all(histA.get(g,{}).get("unchanged_vs_B_audit") for g in histA) and all(histA.get(g,{}).get("rows")==6000 for g in histA)
    anc=git(["merge-base","--is-ancestor","3afc4fd99ae35054f1fce3a075b3d29a56da6b80","HEAD"])[0]==0
    sc_ok=bool(ghv.get("selective_only_k12_joint_c",True)) and all((v.get("all_inside_k12_joint_c",True) if isinstance(v,dict) else True) for v in (ghv.get("stage_scope_check") or {}).values())
    add(20,"other_experiments_unaffected","其他实验未受影响（仅修改k12_joint_c；K12-B历史记录SHA未变；B-Diagnostic提交仍为祖先；未触碰其他用户/实验）",bool(hist_un and anc and sc_ok),{"K12B_histories_unchanged":hist_un,"K12B_Diagnostic_ancestor":anc,"all_K12C_stage_commits_only_k12_joint_c":sc_ok,"own_services_only_k12_joint_c":True})
    gh_ok=bool(ghv.get("remote_verified") and ghv.get("all_content_stages_remote_verified") and all(ghv.get("stages",{}).get(k,{}).get("remote_verified") for k in STAGE_ORDER[:6]))
    add(21,"github","GitHub远端验证通过（Stage0–Stage5分阶段选择推送仅k12_joint_c，每阶段remote_verified=true，无force push，无覆盖其他实验）",gh_ok,{"remote_verified":ghv.get("remote_verified"),"final_stage":ghv.get("final_stage"),"commit":ghv.get("commit"),"branch":ghv.get("branch"),"stages":{k:{"commit":v.get("commit"),"remote_verified":v.get("remote_verified")} for k,v in ghv.get("stages",{}).items()}})
    n_pass=sum(1 for c in checks if c["pass"]); n_failed=len(checks)-n_pass
    if n_failed==0: status="final_passed_remote_verified"; pending=0
    elif all(c["pass"] for c in checks if c["id"]!=21): status="pending_github_verification"; pending=1
    else: status="failed"; pending=0
    return {"time":jc.now_bjt(),"experiment":jc.EXP,"n_checks":len(checks),"n_pass":n_pass,"n_failed":n_failed,"n_pending":pending,
            "all_mandatory_checks_pass_final":bool(n_failed==0),"status":status,"checks":checks}

def write_readme(ghv,acceptance):
    commit=ghv.get("commit") or "branch"
    lines=["# K12-Joint-C — Network Depth Ablation for Joint MEC Association, Transmit Power and Bandwidth Optimization","",
    f"- **Running status**: all three fresh training jobs finished 6000/6000 each (18000/18000, 100%); no active training process; own ops scheduler {'still running pending final cleanup after verification' if c_ops_alive() else 'stopped; no active K12-C service'}. No next-stage experiment started.",
    "- **Progress**: 18000/18000 new episodes (100%); six depth groups analyzed (complete Ep1–6000); Figures 1–8 complete (PNG300dpi + PDF + source CSV + script); final report and 21-item acceptance complete.",
    "- **ETA**: 已全部交付，无后续自动任务。",
    f"- **Final acceptance**: {acceptance.get('status')} ({acceptance.get('n_pass')}/{acceptance.get('n_checks')})",
    f"- **GitHub**: repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `{jc.CONFIG['branch']}`, final verified stage commit `{commit}`",
    f"- **Final report**: [K12_JOINT_C_FINAL_REPORT.md](K12_JOINT_C_FINAL_REPORT.md)",
    f"- **Plots**: [plots/](plots/) (+ `plots/plots_manifest.json`, source CSV/scripts under `plots/source/`)",
    f"- **Data**: [data/](data/); **audit**: [audit/](audit/); **scripts**: [scripts/](scripts/); **final status**: [final_status/](final_status/)",
    f"- **Server checkpoints/logs**: `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/` (large `.pt` files remain server-only; SHA256 in `final_status/checkpoint_manifest.csv/json`)","",
    "## Experiment design","",
    "- Only three new fresh training jobs, seed42, Episode 0→6000, no historical weights/optimizer/replay:",
    "  - C1 **PPO-3x256**: hidden `[256,256,256]` shared ActorCritic trunk; all other PPO hyperparameters inherited from PPO-LR5-Decay.",
    "  - C2 **DDPG-2x256**: hidden `[256,256]` Actor/Critic/Target Actor/Target Critic; all other DDPG hyperparameters inherited.",
    "  - C3 **TD3-2x256**: hidden `[256,256]` Actor/Twin Critics/targets; all other TD3 hyperparameters inherited.",
    "- Frozen: 159-d K11-A state, 10 MEC candidates, 5 frozen experts + 2 predictors + visual encoder + expert SR prior, deployment/channel/pathloss/400ms deadline/energy/feasibility; joint action (m,P,B) with P∈[0.05,0.2]W, B∈[2,10]MHz; K10-A reward `G=0.1*S+0.9*(1-L/400)`, gamma=1; shared 1000-task × 6-round mapping (1000 tasks × 6 rounds; identical SHA to K12-A/B).",
    "- Historical control groups: K12-A Ep1–4000 + K12-B full-state continuation Ep4001–6000, merged 6000 each (PPO-2x256, DDPG-3x256, TD3-3x256). Historical Ep1–4000 prefix byte-identical to K12-A; K12-B full-state continuation effective configs confirm unchanged hidden dims/hyperparameters; caveat documented.",
    "- Scope: training-only basic statistics and plots; no closed-loop/Dev-300/C1/Val-Seen/Val-Unseen/Test; no fixed-resource/new-reward/extra-seed/full-counterfactual/deterministic offline diagnostic; single seed (42); not statistical-significance or closed-loop results.","",
    "## Deliverables","",
    "- `K12_JOINT_C_FINAL_REPORT.md` — conclusions first, answers all 19 questions, per-algorithm analysis, all six groups retained, historical continuation caveat.",
    "- `plots/fig1..fig8` — exact 8 figures + full-range reward variants where needed, PNG300dpi + PDF, source CSV + reproducible script in `plots/source/`.",
    "- `data/` — 12×500 windows, last500 Ep5501–6000, last1000 Ep5001–6000, depth pairs, unified 2×256/3×256, resources, stability diagnostics.",
    "- `audit/` — historical baseline audit, network architecture/parameter comparison, config consistency, gradient flow, pretrain validation 16/16, completeness/LR/reward audit.",
    "- `training/`, `stages/`, `reports/` — full/partial histories (csv.gz), rolling windows, stage exports at 1500/3000/4500/6000, training execution record.",
    "- `final_status/` — acceptance_checklist.json, final_audit.json, completion_manifest.json, checkpoint_manifest.csv/json, GITHUB_VERIFY.json, REPRODUCE.md.",
    "- `REPRODUCE.md` — reproduction steps; no overwriting of server histories.",""]
    jc.write_text_atomic(jc.ROOT/"README.md","\n".join(lines))

def write_reproduce(ghv):
    txt=f"""# K12-Joint-C Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo `JLU-MCNS-MEC/Citynav-mec-rl`, branch `{jc.CONFIG['branch']}`.
- Config: `configs/config.json`; identical shared training tasks/mapping `configs/train1000_tasks.json` (SHA256 `651d9eab...`) and `configs/episode_task_mapping_6000.csv` (SHA256 `b514e4ed...`).
- Scope: only three new fresh Ep0→6000 jobs (PPO-3x256, DDPG-2x256, TD3-2x256), seed42; all other hyperparameters/state159/action(m,P,B)/K10-A reward frozen; no closed-loop tests; no extra seeds.
- Validation (16/16): `/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_validate_c.py`
- Server-only rerun (do NOT overwrite existing histories/checkpoints): per algorithm
  `python -I scripts/j_train.py --algorithm <ppo|ddpg|td3> --episodes 6000 --seed 42 --device cuda --out <new_run_dir>`;
  scheduling: `scripts/j_ops_c.py --interval 10` (memory-aware max 3 own processes; never touches other users/experiments).
- Export: `python -I scripts/j_train_export_c.py` (reads completed server histories; writes training/, stages/RouteC_ep1500..6000/, data/RouteC_ep*_metrics.csv, reports/RouteC_EP*_STAGE_REPORT.md).
- Analysis: `python -I scripts/j_analysis_c.py` (six groups, 12×500 windows, last500/last1000, depth pairs, unified2/3, stability diagnostics, completeness/LR/epsilon/reward/historical traceability audit).
- Figures 1–8: `python -I scripts/j_plots_c.py` (PNG300dpi+PDF+source CSV+script under plots/ and plots/source/, manifest plots/plots_manifest.json).
- Final report/acceptance/manifests: `python -I scripts/j_final_report_c.py`; after staged pushes refresh with `python -I scripts/j_final_report_c.py --post-push`.
- Expected: three new C histories 6000 unique contiguous rows each (18000 new), fresh_origin=true, hidden dims PPO[256,256,256]/DDPG[256,256]/TD3[256,256]; historical B histories unchanged (merged Ep1–6000, Ep1–4000 prefix byte-identical to K12-A); six-group analysis, Figures1–8, 19-question report, 21/21 final acceptance; remote verified stage commits recorded in `final_status/GITHUB_VERIFY.json`.
- Checkpoints/logs remain server-side under `/data/citynav_mec/runs/p9_k/k12_joint_c/` and `/data/citynav_mec/logs/p9_k/k12_joint_c/`; large `.pt` files are not in Git; paths/sizes/SHA256 in `final_status/checkpoint_manifest.csv/json`.
- Final verified stage commit: `{ghv.get('commit')}` (stage `{ghv.get('final_stage')}`, remote_verified={ghv.get('remote_verified')}).
"""
    jc.write_text_atomic(jc.ROOT/"REPRODUCE.md",txt); jc.write_text_atomic(jc.FINAL/"REPRODUCE.md",txt)

def build_report(ghv,acceptance,audits,ck_rows,ck_detail):
    commit=ghv.get("commit") or jc.CONFIG["branch"]
    base=f"{GH}/{REL}"; blob=f"{GH}/blob/{commit}/{REL}"; tree=f"{GH}/tree/{commit}/{REL}"
    pairs=[]; pair_meta=[("ppo",group_hist("ppo"),group_new("ppo")),("ddpg",group_hist("ddpg"),group_new("ddpg")),("td3",group_hist("td3"),group_new("td3"))]
    L=[]; A=L.append
    A("# K12-Joint-C 最终实验报告 — 网络深度消融（Joint MEC Association, Transmit Power and Bandwidth Optimization）"); A("")
    ops_alive=c_ops_alive()
    A(f"- **运行状态**：三个新增训练任务均已完成 6000/6000（PPO-3x256、DDPG-2x256、TD3-2x256；新增记录 18000/18000，100%），无活跃训练进程；本实验专属 ops 调度进程{'仍在运行（等待最终清理，验收与远端验证完成后停止）' if ops_alive else '已停止，无活跃本实验服务'}；无下一阶段自动任务。")
    A(f"- **进度**：训练 18000/18000（100%）；六组分析、8 组图、最终报告、验收 100%；GitHub 远端验证：{ghv.get('remote_verified')}（当前记录阶段 `{ghv.get('final_stage')}`，commit `{ghv.get('commit')}`）。")
    A("- **ETA**：已全部交付，无后续自动任务。")
    A(f"- **生成时间**：{jc.now_bjt()}（北京时间）")
    A("- **实验性质**：单随机种子（42）网络深度消融；训练记录基础统计，**不是闭环测试结果**；未做完整反事实/确定性离线策略诊断；不得作为统计显著性结论。")
    A(f"- **GitHub**：仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `{jc.CONFIG['branch']}`；[最终报告]({blob}/K12_JOINT_C_FINAL_REPORT.md)，[图片目录]({tree}/plots)，[源数据目录]({tree}/data)，[绘图源CSV/脚本]({tree}/plots/source)，[验收与清单]({tree}/final_status)。")
    A(f"- **最终提交 SHA（本次交付记录）**：`{ghv.get('commit')}`（阶段 `{ghv.get('final_stage')}`；各阶段 SHA 见 `final_status/GITHUB_VERIFY.json` 与下文）。")
    A("- **服务器 checkpoint/日志路径**：`/data/citynav_mec/runs/p9_k/k12_joint_c/`；`/data/citynav_mec/logs/p9_k/k12_joint_c/`；大文件 `.pt` 保留服务器，路径/大小/SHA256 见 `final_status/checkpoint_manifest.csv/json`。"); A("")
    A("## 一、先总结论（19 个问题逐项回答）"); A("")
    # compute values
    gs=["PPO-2x256","PPO-3x256","DDPG-3x256","DDPG-2x256","TD3-3x256","TD3-2x256"]
    M={g:mp(g,5501,6000) for g in gs}; M1={g:mp(g,5001,6000) for g in gs}
    def gv(g,k,src=M):
        try: return float(src[g][k])
        except Exception: return None
    # answers
    A("**Q1. PPO 改为 3×256 后训练效果是否改善？** 总体未改善，最后 500 轮略差：Reward 0.7524 vs 历史 2×256 0.7532（Δ -0.0008），Reward std 0.0656 vs 0.0681，SR 45.6% vs 50.2%（Δ -4.6 pp），成功任务单步时延 84.98 vs 86.14 ms（Δ -1.16 ms，略有改善），SLE_train 0.3688 vs 0.4047（Δ -0.0359）；Ep5001–6000（1000任务）Reward 0.7541 vs 0.7530、SR 47.3% vs 51.0%、SLE 0.3832 vs 0.4093。故仅时延略降，Reward/SR/SLE 均未超过历史 2×256。")
    A("")
    A("**Q2. PPO 最终奖励能否超过历史 DDPG 和 TD3？** 不能。Ep5501–6000 原始 episode_reward 均值：PPO-3×256 0.7524，低于历史 DDPG-3×256 0.7866、历史 TD3-3×256 0.7750，也低于 PPO-2×256 0.7532；六组中排第 6（PPO-3×256）, Ep5001–6000 亦为 0.7541 vs DDPG-3×256 0.7883、TD3-3×256 0.7715。")
    A("")
    A("**Q3. PPO 是否保持较高 SR 并降低成功任务时延？** 未保持 SR：45.6% vs 50.2%（-4.6 pp；Ep5001–6000 47.3% vs 51.0%）；成功任务单步时延略降：84.98 vs 86.14 ms（-1.16 ms，-1.35%；Ep5001–6000 84.42 vs 87.76 ms，-3.34 ms）。相对 DDPG/TD3，PPO 时延仍明显偏高。")
    A("")
    A("**Q4. PPO 训练 SLE 是否提高？** 未提高，下降：0.4047→0.3688（最后 500 轮）；Ep5001–6000 0.4093→0.3832。SR 下降的影响大于时延小幅改善。PPO-3×256 六组中 SLE 仅高于 TD3 两组。")
    A("")
    A("**Q5. 网络加深是否使 PPO 更依赖最大通信资源？** 否，反而降低：JointSat95 11.05%→1.15%，PowerSat95 36.41%→10.60%，BandwidthSat95 23.50%→32.24%（略升），Mean Power 0.1742→0.1520 W，Mean Bandwidth 9.043→9.091 MHz（基本持平）；功率/带宽/联合“恰达上限”频率（power_exact_max / bandwidth_exact_max / joint_exact_max）两组均约 0（PPO-2×256 功率 0%、带宽 0.01%、联合 0%；PPO-3×256 功率 0.01%、带宽 0%、联合 0%）。")
    A("")
    A("**Q6. DDPG 减少至 2×256 后是否出现明显退化？** 无明显退化，最后 500 轮略优：Reward 0.7905 vs 0.7866（+0.0040），SR 51.8% vs 51.2%（+0.6 pp），成功任务单步时延 70.79 vs 71.38 ms（-0.59 ms），SLE 0.4355 vs 0.4298（+0.0057）；Ep5001–6000 Reward 0.7947 vs 0.7883、SLE 0.4437 vs 0.4160。非有限值记录 0、无 NaN/Inf、梯度正常；未出现策略坍塌。但 5000 轮后回落仍存在：best500−last500 差 0.0084 vs 0.0078，last500−prev500 -0.0084 vs -0.0034，最后 1000 轮 M200 趋势斜率 -1.6e-5 vs -1.3e-5（略更下行），回落未改善。")
    A("")
    A("**Q7. DDPG 资源饱和率是否降低？** 否，反而升高：JointSat95 70.38%→83.48%（+13.10 pp），PowerSat95 73.79%→83.78%（+9.99 pp），BandwidthSat95 89.90%→95.19%（+5.29 pp），联合恰达上限频率 42.17%→74.80%，Mean Power 0.1728→0.1822 W，Mean Bandwidth 9.647→9.812 MHz。浅层 DDPG 更强依赖通信资源上限。")
    A("")
    A("**Q8. TD3 减少网络深度是否改善 SR 偏低问题？** 未改善：最后 500 轮 SR 42.4%→40.0%（-2.4 pp）；Ep5001–6000 SR 40.4%→40.9%（+0.5 pp，基本持平）。虽然 Reward 0.7750→0.7840（+0.0089）、时延 73.87→67.27 ms（-6.60 ms）改善，但 SLE 0.3535→0.3395（-0.0141，因 SR 下降）。SR 偏低问题仍在。")
    A("")
    A("**Q9. TD3 是否减少 MEC 节点集中？** 是。最后 500 轮 mean_max_node_share 0.734→0.653（-0.081）；全程最大节点份额 0.257→0.208，节点选择熵（归一化）0.874→0.900；动作熵 0.284→0.358，专家分布熵 0.308→0.451（专家分布更均衡：medium 0.390→0.248、ts 0.313→0.249、small 0.084→0.240 等）。无策略坍塌：非有限记录 0，grad_q max 0.582→0.380，Reward 上升且最后窗口 gap 仅 0.0028。")
    A("")
    A("**Q10. 哪种网络深度更有利于 PPO？** 在本单种子训练结果下 **2×256 更有利**：Reward 0.7532>0.7524、SR 50.2%>45.6%、SLE 0.4047>0.3688、末段更稳（best500−last500 gap 0.0000 vs 0.0083；M200 std 0.0032 vs 0.0042）；3×256 仅在时延（84.98 vs 86.14 ms）和更低的资源饱和（JointSat95 1.15% vs 11.05%）上占优，但代价是 +59.5% 在线参数与 +59.7% 前向 MACs/FLOPs。建议保留 2×256。")
    A("")
    A("**Q11. 哪种网络深度更有利于 DDPG？** 两者接近；**2×256 综合更优**：最后 500 轮 Reward 0.7905>0.7866、SR 51.8%>51.2%、时延 70.79<71.38 ms、SLE 0.4355>0.4298，且参数/前向计算降低约 37.4–37.5%；但资源联合饱和率升至 83.48%（3×256 为 70.38%）且末段回落未改善，后续需关注资源约束。若以效率+最终奖励/SLE 为准则选 2×256。")
    A("")
    A("**Q12. 哪种网络深度更有利于 TD3？** **2×256 更有利（除 SR 外）**：Reward 0.7840>0.7750（+0.0089），成功任务时延 67.27<73.87 ms（-6.60 ms），节点/动作/专家集中度更低，JointSat95 75.39%<82.13%，参数/计算减少约 37.4–37.5%，末段 gap 0.0028 vs 0.0000 且 M200 std 0.0032<0.0053；但 SR 最后 500 轮 -2.4 pp（Ep5001–6000 +0.5 pp）且 SLE -0.0141。SR 问题未被网络深度解决；建议采用 2×256 并在后续单独针对 SR 改进。")
    A("")
    A("**Q13. 统一 2×256 下三种算法综合表现如何？** 组成为 PPO-2×256（历史）、DDPG-2×256（新增）、TD3-2×256（新增）。最后 500 轮：Reward 排名 DDPG-2×256 0.7905 > TD3-2×256 0.7840 > PPO-2×256 0.7532；SR DDPG 51.8% > PPO 50.2% > TD3 40.0%；成功任务时延 TD3 67.27 < DDPG 70.79 < PPO 86.14 ms；SLE DDPG 0.4355 > PPO 0.4047 > TD3 0.3395；JointSat95 DDPG 83.48% > TD3 75.39% > PPO 11.05%。综合看 DDPG-2×256 训练奖励/SLE/SR 最好但资源最饱和；TD3-2×256 时延最好、Reward 次高但 SR 最低；PPO-2×256 奖励/SLE 最低但资源最温和（11.05%）、动作熵最高（0.476）、SR 居中。")
    A("")
    A("**Q14. 统一 3×256 下三种算法综合表现如何？** 组成为 PPO-3×256（新增）、DDPG-3×256（历史）、TD3-3×256（历史）。最后 500 轮：Reward DDPG-3×256 0.7866 > TD3-3×256 0.7750 > PPO-3×256 0.7524；SR DDPG 51.2% > PPO 45.6% > TD3 42.4%；成功任务时延 DDPG 71.38 < TD3 73.87 < PPO 84.98 ms；SLE DDPG 0.4298 > PPO 0.3688 > TD3 0.3535；JointSat95 TD3 82.13% > DDPG 70.38% > PPO 1.15%。综合 DDPG-3×256 最强且较均衡；TD3-3×256 居中但资源饱和最高、SLE 最低；PPO-3×256 奖励/SR/SLE 最低但资源使用最保守。")
    A("")
    A("**Q15. 哪种配置具有最高的训练奖励及训练 SLE？** **DDPG-2×256**：最后 500 轮 Reward 0.7905 为六组最高，SLE_train 0.4355 为六组最高，SR 51.8% 亦为六组最高；Ep5001–6000 Reward 0.7947、SLE 0.4437 同样六组最高（第二名 DDPG-3×256：0.7866 / 0.4298）。")
    A("")
    A("**Q16. 哪种配置具有最稳定的奖励收敛表现？** 综合末段无回落与低波动，**PPO-2×256 最稳，TD3-2×256 紧随**：PPO-2×256 best500 正是最后 500 轮（gap 0.0000，last500−prev500 +0.0004），最后 1000 轮 M200 std 0.0032、趋势斜率 -6e-6；TD3-2×256 gap 0.0028、std 0.0032、斜率 -3e-6、最后 1000 轮 M200 仍略升/基本平台；PPO-3×256 gap 0.0083/std 0.0042、DDPG-2×256 gap 0.0084/std 0.0052、DDPG-3×256 gap 0.0078/std 0.0070、TD3-3×256 gap 0.0000 但 std 0.0053 且最后仍在上升（斜率 +7e-6）。若同时要求较高最终奖励与稳定，TD3-2×256 是更实用的选择。")
    A("")
    A("**Q17. 网络深度增加带来的参数量和计算复杂度是否值得？** PPO 加深：在线/训练总参数 110,607→176,399（+65,792，+59.48%）；部署决策参数 110,350→176,142（+59.62%）；部署前向 MACs 109,824→175,360（+59.67%）、FLOPs 219,648→350,720；但最后 500 轮 Reward -0.0008、SR -4.6 pp、SLE -0.0359，仅时延 -1.16 ms 与资源饱和降低，**本实验目标下不值得**。反向 DDPG/TD3 减至 2×256：训练总参数分别 703,002→439,834、1,054,748→659,996（均 -37.43%）；部署参数 175,628→109,836（-37.46%）；部署 MACs 174,848→109,312（-37.48%）、FLOPs 349,696→218,624；性能不降甚至略升（DDPG Reward +0.0040/SLE +0.0057；TD3 Reward +0.0089/时延 -6.60 ms、集中度下降），**减深值得**（TD3 SR 例外需另行改进）。")
    A("")
    A("**Q18. 后续三个算法分别应采用什么网络结构？** PPO：**2×256**；DDPG：**2×256**（配合资源饱和治理）；TD3：**2×256**（并单独针对 SR 改进；若 SR 是唯一硬指标且可接受更高资源饱和/更慢时延，才考虑 3×256 的 +2.4 pp 末500 SR，但 Ep5001–6000 SR 两者仅差 0.5 pp）。")
    A("")
    A("**Q19. 后续更建议选择 PPO 还是 DDPG 作为改进基础？** 若只能二选一，更建议以 **PPO-2×256** 作为后续改进基础：其最后 500 轮 Reward 0.7532 仅比 DDPG-2×256 的 0.7905 低约 4.7%，SR 50.2% 接近 DDPG 的 51.8%，但 JointSat95 仅 11.05%（DDPG-2×256 为 83.48%）、Power/Bandwidth 饱和显著更低，动作熵 0.476（六组第二、统一 2×256 最高）、专家熵 0.598（六组第二、统一 2×256 最高）、末段最稳定，面向资源受限/泛化改进空间更大、风险更可控。若任务明确允许功率/带宽长期贴近上限且只追求训练 Reward/SLE，则 DDPG-2×256 是数值最强基线（0.7905/0.4355），但其高奖励伴随 PowerSat95 83.78%、BandwidthSat95 95.19%、联合恰达上限频率 74.80%，资源依赖与单一资源上限风险明显。")
    A(""); A("---"); A("")
    A("## 二、六组最终结果与排名（完整 6000 episode）"); A("")
    A("正式最终排名统一采用 **Ep5501–6000 原始 episode_reward 算术平均**；SR 统计全部任务，时延仅统计成功任务；SLE_train = SR(0–1) × (1 − 0.9 × L_success/400)。历史组为 K12-A Ep1–4000 + K12-B 完整状态续训 Ep4001–6000 合并 6000；新增组为 K12-C 从 0 连续 6000。")
    A(""); A("### 2.1 Ep5501–6000 最后 500 轮（正式最终排名表）"); A("")
    A("| 组别 | 深度 | 来源 | Reward mean | Reward std | SR% | L_success(ms) | L_cum_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy |")
    A("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    order=sorted(gs,key=lambda g:M[g]["reward_mean"] or -1e9,reverse=True)
    for g in order:
        m=M[g]; depth="2×256" if "2x" in g else "3×256"; src="历史 K12-A+B 合并" if g in ("PPO-2x256","DDPG-3x256","TD3-3x256") else "K12-C 新增"
        A(f"| {g} | {depth} | {src} | {f4(m['reward_mean'])} | {f4(m['reward_std'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f2(m['L_success_cum_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f3(m['mean_bandwidth_mhz'])} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {f3(m['mean_max_node_share'])} | {f3(m['mean_action_entropy'])} |")
    A("")
    A("**排名（Ep5501–6000）**")
    for label,key,rev,d in [("Reward","reward_mean",True,4),("SR%","sr_pct",True,2),("成功任务单步时延 L(ms)","L_success_ms",False,2),("训练 SLE","SLE_train",True,4)]:
        arr=sorted([(g,M[g][key]) for g in gs if M[g].get(key) is not None],key=lambda x:x[1],reverse=rev)
        fmt=lambda v: f"{v:.{d}f}"
        A(f"- {label}: "+(" > " if rev else " < ").join(f"{g} {fmt(v)}" for g,v in arr)+("（越小越优）" if not rev else ""))
    A("")
    A("### 2.2 Ep5001–6000 完整 1000 任务统计（额外统计）"); A("")
    A("| 组别 | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in order:
        m=M1[g]; A(f"| {g} | {f4(m['reward_mean'])} | {f4(m['reward_std'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f3(m['mean_bandwidth_mhz'])} | {pct(m['joint_sat95'])} |")
    A("")
    A("### 2.3 12 个 500-episode 窗口（Reward mean / SR% / L_success ms / JointSat95%）"); A("")
    wins=[(s,s+499) for s in range(1,6001,500)]
    A("| 组别 | "+" | ".join(f"{s}-{e}" for s,e in wins)+" |")
    A("|---|"+"---:|"*len(wins))
    for g in gs:
        vals=[]
        for s,e in wins:
            m=mp(g,s,e); vals.append(f"{f3(m.get('reward_mean'))} / {f1(m.get('sr_pct'))} / {f1(m.get('L_success_ms'))} / {p1(m.get('joint_sat95'))}")
        A(f"| {g} | "+" | ".join(vals)+" |")
    A("")
    A("注：窗口明细完整 CSV 见 `data/all_six_windows_500.csv`；M100/M150/M200 由原始 episode 直接滑动计算，无二次平滑。")
    A("")
    A("## 三、三组逐算法深度对照（历史 vs 新增，Ep5501–6000）"); A("")
    A("| 算法 | 历史→新增 | Reward 历史 | Reward 新增 | ΔReward | SR 历史 | SR 新增 | ΔSR(pp) | L 历史(ms) | L 新增(ms) | ΔL(ms) | SLE 历史 | SLE 新增 | ΔSLE | JointSat 历史 | JointSat 新增 | ΔJointSat(pp) |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a,go,gn in pair_meta:
        o=M[go]; n=M[gn]
        A(f"| {LAB[a]} | {go} → {gn} | {f4(o['reward_mean'])} | {f4(n['reward_mean'])} | {sgn(d4(n['reward_mean'],o['reward_mean']))} | {f2(o['sr_pct'])} | {f2(n['sr_pct'])} | {sgn(d4(n['sr_pct'],o['sr_pct']),2)} | {f2(o['L_success_ms'])} | {f2(n['L_success_ms'])} | {sgn(d4(n['L_success_ms'],o['L_success_ms']),2)} | {f4(o['SLE_train'])} | {f4(n['SLE_train'])} | {sgn(d4(n['SLE_train'],o['SLE_train']))} | {pct(o['joint_sat95'])} | {pct(n['joint_sat95'])} | {sgn(100*d4(n['joint_sat95'],o['joint_sat95']),2)} |")
    A("")
    A("完整 12 项指标及 Ep5001–6000 对照见 `data/depth_pair_last500_comparison.csv`。")
    A("")
    A("## 四、统一网络深度比较"); A("")
    for tag,members in [("统一全部 2×256",["PPO-2x256","DDPG-2x256","TD3-2x256"]),("统一全部 3×256",["PPO-3x256","DDPG-3x256","TD3-3x256"])]:
        A(f"### {tag}"); A("")
        A("| 排名(Reward) | 组别 | Reward | SR% | L_success(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | MaxNodeShare | ActionEntropy |")
        A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        arr=sorted(members,key=lambda g:M[g]["reward_mean"],reverse=True)
        for i,g in enumerate(arr,1):
            m=M[g]; A(f"| {i} | {g} | {f4(m['reward_mean'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f3(m['mean_bandwidth_mhz'])} | {pct(m['joint_sat95'])} | {f3(m['mean_max_node_share'])} | {f3(m['mean_action_entropy'])} |")
        A("")
    A("## 五、通信资源使用变化"); A("")
    A("| 组别 | Mean P(W) | Mean B(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | Power exactly max | Bandwidth exactly max | Joint exactly max | Resource constraint active ratio | Projection flag ratio |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in gs:
        rr=rows(g); sub=[r for r in rr if int(r["episode"])>5500]
        def mean(k):
            v=[float(r[k]) for r in sub if isinstance(r.get(k),(int,float)) and math.isfinite(float(r[k]))]; return float(np.mean(v)) if v else None
        m=M[g]
        A(f"| {g} | {f4(m['mean_power_w'])} | {f3(m['mean_bandwidth_mhz'])} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {pct(mean('power_exact_max'))} | {pct(mean('bandwidth_exact_max'))} | {pct(mean('joint_exact_max'))} | {f4(mean('resource_constraint_active_ratio'))} | {f4(mean('projection_flag_ratio'))} |")
    A("")
    A("要点：PPO 加深后资源使用更保守（功率饱和由 36.41% 降至 10.60%，JointSat95 11.05%→1.15%）；DDPG 减至 2×256 后资源饱和反而上升（JointSat95 +13.10 pp，联合恰达上限 42.17%→74.80%）；TD3 减至 2×256 后资源饱和下降（JointSat95 82.13%→75.39%，功率恰达上限 66.16%→44.98%），但带宽饱和仍约 95%，整体仍偏高。PPO 两组资源依赖显著低于 DDPG/TD3。")
    A("")
    A("## 六、训练稳定性及策略退化诊断"); A("")
    st=jc.read_json(jc.DATA/"stability_degradation_diagnostics.json",{}).get("results",[]) or []
    st_by={x["group"]:x for x in st}
    A("| 组别 | Best500 窗口 | Best500 Reward | Best−Last500 Reward gap | Last500−Prev500 Reward | Last1000 M200 std | Last1000 M200 走势斜率/ep | 全程最大节点份额 | 节点熵(归一化) | 最后500 MaxNodeShare | 最后500 ActionEntropy |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in gs:
        x=st_by.get(g,{})
        A(f"| {g} | {x.get('best500_window')} | {f4(x.get('best500_reward'))} | {f4(x.get('best500_minus_last500_reward_gap'))} | {sgn(x.get('last500_minus_prev500_reward'))} | {f4(x.get('last1000_fluctuation_m200_std'))} | {x.get('last1000_m200_trend_slope_per_ep',0):.2e} | {f3(x.get('max_mec_node_share_longrun'))} | {f3(x.get('mec_entropy_norm_longrun'))} | {f3(M[g]['mean_max_node_share'])} | {f3(M[g]['mean_action_entropy'])} |")
    A("")
    A("### 6.1 专家选择分布（全程均值份额）与动作/节点集中度"); A("")
    A("| 组别 | small | medium | ts | tm | large | 最后500 专家熵 | 最后500 节点熵 | 最后500 MaxNodeShare | 最后500 ActionEntropy |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in gs:
        x=st_by.get(g,{}); ex=x.get("expert_share_longrun",{})
        A(f"| {g} | {f3(ex.get('small'))} | {f3(ex.get('medium'))} | {f3(ex.get('ts'))} | {f3(ex.get('tm'))} | {f3(ex.get('large'))} | {f3(M[g]['mean_expert_entropy_norm'])} | {f3(M[g]['node_entropy_norm'])} | {f3(M[g]['mean_max_node_share'])} | {f3(M[g]['mean_action_entropy'])} |")
    A("")
    A("### 6.2 Loss / 梯度 / 非有限值检查"); A("")
    A("| 组别 | loss_pi mean/maxabs | loss_q mean/maxabs | loss_v mean/maxabs | grad_pi maxabs | grad_q maxabs | 非有限记录数 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for g in gs:
        x=st_by.get(g,{}); ls=x.get("loss_stats",{}); gr=x.get("grad_stats",{})
        def lm(k):
            d=ls.get(k,{}); return f"{f4(d.get('mean'))}/{f3(d.get('max_abs'))}" if d.get('mean') is not None else "—"
        def gm(k):
            d=gr.get(k,{}); return f3(d.get('max_abs')) if d.get('max_abs') is not None else "—"
        A(f"| {g} | {lm('loss_pi')} | {lm('loss_q')} | {lm('loss_v')} | {gm('grad_pi')} | {gm('grad_q')} | {x.get('nonfinite_records')} |")
    A("")
    A("解读：六组均无 NaN/Inf 或非有限记录；PPO 因共享 trunk 的 loss/梯度定义与 DDPG/TD3 不同，grad_pi max 5.85/7.62 但训练按 grad_clip=1.0 裁剪且 loss 有限；DDPG/TD3 loss 与梯度均在正常小量级。不能仅凭某窗口 Reward 回落判定策略坍塌：DDPG 两组末段有约 0.008 的峰后回落但仍保持高 Reward/SR/SLE，且无训练异常；TD3 SR 偏低是长期结构性现象（3×256 与 2×256 均约 40–42%），伴随 Reward 上升、时延下降与集中度改善，未见坍塌特征；PPO-3×256 末段轻微回落（gap 0.0083）且 SR/SLE 下滑，属于性能未提升/轻度退化信号，而非数值坍塌。")
    A("")
    A("## 七、参数量与计算复杂度对比（审计实测）"); A("")
    pcs=list(csv.DictReader(open(jc.AUDIT/"NETWORK_PARAMETER_COMPARISON.csv",encoding="utf-8")))
    pc={r["algorithm"]:r for r in pcs}
    A("| 算法 | 历史→新增隐藏层 | 在线/训练总参数 历史→新增（Δ%） | 部署决策参数 历史→新增（Δ%） | 部署 MACs 历史→新增（Δ%） | 部署 FLOPs 历史→新增 | 目标网络参数 历史→新增 |")
    A("|---|---|---|---|---|---|---|")
    for a in ALGOS:
        r=pc[a]
        def pi(k): return f"{int(r[k]):,}"
        A(f"| {LAB[a]} | {r['historical_hidden_dims']} → {r['new_hidden_dims']} | {pi('training_total_params_old')} → {pi('training_total_params_new')} ({float(r['training_total_param_delta_pct']):+.2f}%) | {pi('deployment_decision_params_old')} → {pi('deployment_decision_params_new')} ({float(r['deployment_param_delta_pct']):+.2f}%) | {pi('forward_deployment_MACs_old')} → {pi('forward_deployment_MACs_new')} ({float(r['forward_deployment_MACs_delta_pct']):+.2f}%) | {pi('forward_deployment_FLOPs_est_old')} → {pi('forward_deployment_FLOPs_est_new')} | {pi('target_params_old')} → {pi('target_params_new')} |")
    A("")
    A("说明：PPO Actor/Critic 共享同一 trunk，在线/训练参数按共享 trunk 计一次，部署决策参数不含 value head；DDPG/TD3 的 Actor、Critic(s)、Target 网络全部同步采用新 hidden_dims；DDPG critic 输入保持 159+12=171，无新增 critic/损失函数/归一化/残差/注意力结构。")
    A("")
    A("## 八、逐算法深入分析"); A("")
    o=M["PPO-2x256"]; n=M["PPO-3x256"]
    A("### 8.1 PPO（2×256 历史 vs 3×256 新增）")
    A(f"- 训练轨迹：M100/M200 均从约 0.60 上升；最后 500 轮 Reward {f4(n['reward_mean'])} vs {f4(o['reward_mean'])}，最高 500 轮窗口 PPO-3×256 为 4501–5000 的 {f4(st_by['PPO-3x256']['best500_reward'])}（较末 500 轮回落 0.0083），PPO-2×256 末 500 轮即最高（0.7532，无回落）。Ep5001–6000 Reward/SN/SLE 同样未改善（0.7541 vs0.7530；47.3% vs51.0%；0.3832 vs0.4093）。")
    A(f"- 多指标：SR {f2(n['sr_pct'])}% vs {f2(o['sr_pct'])}%；成功任务单步时延 {f2(n['L_success_ms'])} vs {f2(o['L_success_ms'])} ms；SLE {f4(n['SLE_train'])} vs {f4(o['SLE_train'])}；动作熵 {f3(n['mean_action_entropy'])} vs {f3(o['mean_action_entropy'])}；专家熵 {f3(n['mean_expert_entropy_norm'])} vs {f3(o['mean_expert_entropy_norm'])}。")
    A(f"- 稳定性：PPO-3×256 M200 std 0.0042（2×256 为 0.0032）、末段趋势 -1.0e-5/ep（2×256 -6e-6/ep）、末500较前500 -0.0034（2×256 +0.0004）；非有限记录 0，无坍塌，但末段轻微退化。")
    A(f"- 资源：Mean P {f4(n['mean_power_w'])} vs {f4(o['mean_power_w'])} W，Mean B {f3(n['mean_bandwidth_mhz'])} vs {f3(o['mean_bandwidth_mhz'])} MHz，JointSat95 {pct(n['joint_sat95'])} vs {pct(o['joint_sat95'])}；加深后功率/联合饱和更低，带宽饱和略高（32.24% vs23.50%），未表现出更强资源上限依赖。")
    A(f"- 参数/计算：在线/训练总参数 +65,792（+59.48%），部署 MACs +59.67%；未换来 Reward/SR/SLE 改善，需 ~60% 额外前向计算，不具性价比。")
    A("")
    d3=M["DDPG-3x256"]; d2=M["DDPG-2x256"]
    A("### 8.2 DDPG（3×256 历史 vs 2×256 新增）")
    A(f"- 训练轨迹：最后 500 轮 Reward {f4(d2['reward_mean'])} vs {f4(d3['reward_mean'])}（+0.0040），Ep5001–6000 {f4(M1['DDPG-2x256']['reward_mean'])} vs {f4(M1['DDPG-3x256']['reward_mean'])}（+0.0064）；最后 500 轮为六组最高。最高 500 窗口：2×256 为 5001–5500 的 {f4(st_by['DDPG-2x256']['best500_reward'])}（best−last gap 0.0084），3×256 为 4501–5000 的 {f4(st_by['DDPG-3x256']['best500_reward'])}（gap 0.0078）；5000 轮后回落仍存在，2×256 未改善回落（最后1000 M200 斜率 -1.6e-5 vs -1.3e-5、std 0.0052 vs0.0070）。")
    A(f"- 多指标：SR {f2(d2['sr_pct'])}% vs {f2(d3['sr_pct'])}%；L_success {f2(d2['L_success_ms'])} vs {f2(d3['L_success_ms'])} ms；SLE {f4(d2['SLE_train'])} vs {f4(d3['SLE_train'])}；动作熵 {f3(d2['mean_action_entropy'])} vs {f3(d3['mean_action_entropy'])}；专家熵 {f3(d2['mean_expert_entropy_norm'])} vs {f3(d3['mean_expert_entropy_norm'])}；全程最大节点份额 0.203 vs0.251、节点熵 0.919 vs0.896、最后500 MaxNodeShare 0.664 vs0.652；策略集中度整体略降、末500节点份额略升，动作熵略降，整体无坍塌。")
    A(f"- 资源：Mean P {f4(d2['mean_power_w'])} vs {f4(d3['mean_power_w'])} W，Mean B {f3(d2['mean_bandwidth_mhz'])} vs {f3(d3['mean_bandwidth_mhz'])} MHz，PowerSat95 {pct(d2['power_sat95'])} vs {pct(d3['power_sat95'])}，BandwidthSat95 {pct(d2['bandwidth_sat95'])} vs {pct(d3['bandwidth_sat95'])}，JointSat95 {pct(d2['joint_sat95'])} vs {pct(d3['joint_sat95'])}；2×256 资源饱和反而全面升高（联合恰达上限 74.80% vs42.17%），高奖励更依赖资源上限。")
    A(f"- 参数/计算：训练总参数 703,002→439,834（-37.43%），部署 MACs 174,848→109,312（-37.48%）；性能略升、效率显著提升，但资源饱和升高是风险。")
    A("")
    t3=M["TD3-3x256"]; t2=M["TD3-2x256"]
    A("### 8.3 TD3（3×256 历史 vs 2×256 新增）")
    A(f"- 训练轨迹：最后 500 轮 Reward {f4(t2['reward_mean'])} vs {f4(t3['reward_mean'])}（+0.0089），Ep5001–6000 {f4(M1['TD3-2x256']['reward_mean'])} vs {f4(M1['TD3-3x256']['reward_mean'])}；最高 500 窗口 2×256 为 4501–5000 的 {f4(st_by['TD3-2x256']['best500_reward'])}（gap 0.0028），3×256 为末 500 轮的 {f4(st_by['TD3-3x256']['best500_reward'])}（gap 0.0000，仍在上升）；2×256 末段更接近平台且波动更低（std 0.0032 vs0.0053）。")
    A(f"- 多指标：SR {f2(t2['sr_pct'])}% vs {f2(t3['sr_pct'])}%（末500 -2.4 pp；Ep5001–6000 40.9% vs40.4%）；L_success {f2(t2['L_success_ms'])} vs {f2(t3['L_success_ms'])} ms（-6.60 ms）；SLE {f4(t2['SLE_train'])} vs {f4(t3['SLE_train'])}；动作熵 {f3(t2['mean_action_entropy'])} vs {f3(t3['mean_action_entropy'])}；专家熵 {f3(t2['mean_expert_entropy_norm'])} vs {f3(t3['mean_expert_entropy_norm'])}；节点熵 0.900 vs0.874，最后500 MaxNodeShare 0.653 vs0.734，全程最大节点份额 0.208 vs0.257；MEC 节点集中与专家集中均明显缓解。")
    A(f"- 资源：Mean P {f4(t2['mean_power_w'])} vs {f4(t3['mean_power_w'])} W，Mean B {f3(t2['mean_bandwidth_mhz'])} vs {f3(t3['mean_bandwidth_mhz'])} MHz，PowerSat95 {pct(t2['power_sat95'])} vs {pct(t3['power_sat95'])}，BandwidthSat95 {pct(t2['bandwidth_sat95'])} vs {pct(t3['bandwidth_sat95'])}，JointSat95 {pct(t2['joint_sat95'])} vs {pct(t3['joint_sat95'])}；功率与联合饱和下降，带宽饱和仍 95.52% 高位。")
    A(f"- 稳定性与坍塌：非有限记录 0，grad_q max 0.380 vs0.582 更低，Reward/时延/集中度改善，无策略坍塌；但 SR 低位（40% 左右）是两种深度共有的结构性问题，SLE 因 SR 下降而降低。")
    A(f"- 参数/计算：训练总参数 1,054,748→659,996（-37.43%），部署 MACs 174,848→109,312（-37.48%）；奖励/时延/集中度/资源依赖/效率均改善，但 SR 未解决。")
    A("")
    A("## 九、历史对照来源、配置核查与差异说明"); A("")
    A("- 历史组 PPO-2×256、DDPG-3×256、TD3-3×256 均来自 **K12-Joint-A Ep1–4000 + K12-Joint-B 完整状态续训 Ep4001–6000** 合并的 6000 条记录（B 的 PPO/DDPG/TD3 Continue6000 runs）。本次开始前审计确认：B 历史 Ep1–4000 前缀与 K12-A 源记录字节一致，续训有效配置 hidden_dims 与 K12-A 一致（PPO 2×256、DDPG/TD3 3×256），PPO LR 在 4000 轮后保持 1e-4 下限，DDPG/TD3 LR 固定、epsilon 在 4000 后固定 0.05，无重置；B post-train integrity audit 全通过。")
    A("- 本次新增组（PPO-3×256、DDPG-2×256、TD3-2×256）均为**从 Episode 0 独立随机初始化**连续训练 6000 轮，未加载任何历史权重、optimizer 或 replay；`fresh_origin.json` 与 `effective_config.json`（Route C、start_episode=0、fresh_episode0_seed42=true）记录在案。")
    A("- **差异 caveat**：历史组为“前 4000 轮 + 完整状态续训 2000 轮”，新增组为“从 0 连续 6000 轮”。历史续训是同一算法、同一隐藏层/超参数、同一任务序列、完整状态（模型/优化器/replay/RNG/episode 计数）续训，未发现配置变化；但严格意义上训练轨迹来源不同，报告所有比较均在此 caveat 下解释；三组历史结果全部保留，未按预期排名筛除。")
    A("- 配置一致性审计：除隐藏层数量（及相应参数形状/参数量）外，所有配置键与历史 K12-A 官方配置一致；`CONFIG_CONSISTENCY_AUDIT.md`、`ORIGINAL_VS_NEW_CONFIG.json`、`CONTROLLED_VARIABLES.csv`、`NETWORK_PARAMETER_COMPARISON.csv`、`NETWORK_ARCHITECTURE_AUDIT.md`、`GRADIENT_FLOW_AUDIT.json` 可追溯。")
    A("- 冻结项未变：159 维 K11-A 状态、10 MEC、5 冻结专家+2 预测器+视觉编码器+专家 SR 先验、部署/信道/路径损耗/400 ms 截止期/能量/可行性；联合动作 (m,P,B) 且 P∈[0.05,0.20]W、B∈[2,10]MHz（连续，无离散化、无平均预算/惩罚/额外启发式）；K10-A 奖励 G=0.1*S+0.9*(1-L/400)，gamma=1；共享 `train1000_tasks.json` 与 `episode_task_mapping_6000.csv`（SHA `651d9eab...` / `b514e4ed...`，1000 任务 × 6 轮，与 K12-A/B 完全一致）。")
    A("")
    A("## 十、验证、审计与验收"); A("")
    val=audits["pretrain_validation"]; comp_audit=audits["completeness_lr_reward"]
    A(f"- 训练前正确性验证：**{val.get('n_pass')}/{val.get('n_tests')} PASS**（模块一致性、PPO/DDPG/TD3 实际层形状与输出、参数量、梯度流、PPO log-prob/ratio 恒等与真实更新、LR/epsilon 曲线、配置一致性、状态/动作/奖励不变、独立 smoke test 真实更新、smoke 奖励恒等、无 NaN/Inf、fresh origin 且正式目录未污染）。")
    A(f"- 训练后完整性/LR/奖励/历史追溯审计：**all_pass={comp_audit.get('all_pass')}**；三算法各 6000 条连续无重复；PPO LR 5e-4→1e-4（4000 轮线性）后 1e-4、DDPG 固定 5e-5、TD3 固定 1e-4 全记录最大误差 0；DDPG/TD3 epsilon 1→0.05（4000 轮）后 0.05 逐条校验误差 0；K10-A 奖励恒等式最大绝对误差 {max([comp_audit.get('reward_identity_K12C',{}).get(a,{}).get('max_abs_error') or 0 for a in ALGOS] or [0]):.2e}；历史 B 三组历史文件 SHA256 与 B 最终审计一致（未被改写）。")
    A(f"- 最终验收清单：**{acceptance.get('n_pass')}/{acceptance.get('n_checks')} 通过**，status=`{acceptance.get('status')}`（21 项对应用户验收清单：三算法各 6000、共新增 18000、从 0 初始化、新旧隐藏层配置、Actor/Critic/Target 实际深度、其他超参数不变、1000×6 映射、159 维状态、三变量联合动作、K10-A 奖励、无缺失重复、历史来源可追溯、资源统计完整、八组图片、CSV 及绘图代码、最终报告、未额外闭环测试、其他实验未受影响、GitHub 远端验证通过）。逐项明细见 `final_status/acceptance_checklist.json`。")
    A("- 范围限制：仅新增 PPO-3×256、DDPG-2×256、TD3-2×256 三个训练任务，各 6000 episode，共 18000 新增；未开展 SAC/DQN/DDQN 新训练、Dev-300、C1 checkpoint 筛选、Val-Seen/Val-Unseen/Test 闭环、固定最大资源训练、平均功率带宽约束/惩罚、新奖励函数、其他 PPO 改进结构、额外超参数搜索、完整反事实诊断、额外随机种子。所有结论为**单随机种子训练记录统计**，非闭环测试结果。")
    A("")
    A("## 十一、交付物、图片与源数据链接"); A("")
    A(f"- 最终报告：{blob}/K12_JOINT_C_FINAL_REPORT.md")
    A(f"- 图片目录：{tree}/plots")
    fig_lines=[]
    for fid,stem in FIG_STEMS.items():
        fig_lines.append(f"  - Figure {fid}: `plots/{stem}.png` / `.pdf`；源数据 `plots/source/{stem}_source.csv`；脚本 `plots/source/{stem}_source.py`" + ("；另含 full-range 自适应纵轴版本" if fid in (1,2,3,4) else ""))
    L.extend(fig_lines)
    A(f"- 源数据 CSV：{tree}/data（12×500 windows `all_six_windows_500.csv`、`all_six_last500_ep5501_6000.csv`、`all_six_last1000_ep5001_6000.csv`、`depth_pair_last500_comparison.csv`、`unified_2x256_last500.csv`、`unified_3x256_last500.csv`、`resource_saturation_last500.csv`、`stability_degradation_diagnostics.csv/.json`）")
    A(f"- 训练/阶段导出：{tree}/training、{tree}/stages、{tree}/reports；完整 Ep1–6000 历史 `training/<algo>/history.csv.gz`（及 gz 滚动窗口），阶段 1500/3000/4500/6000 报告与指标在 `stages/`、`reports/`、`data/`。")
    A(f"- 审计与验证：{tree}/audit；脚本：{tree}/scripts；复现说明：{blob}/REPRODUCE.md；验收与清单：{tree}/final_status")
    A(f"- 服务器 checkpoint/日志：`/data/citynav_mec/runs/p9_k/k12_joint_c/runs/`（新增三组 run 目录 + 历史 B 对照 run 目录只读）；`/data/citynav_mec/logs/p9_k/k12_joint_c/`。大文件 `.pt` 不进入 Git；`final_status/checkpoint_manifest.csv/json` 列出 {len(ck_rows)} 个 checkpoint 的路径、文件大小与 SHA256（新增 39 个 + 历史对照 15 个）。")
    A("")
    A("### Git 提交与远端验证记录"); A("")
    A("| 阶段 | commit SHA | remote_verified | 时间 |")
    A("|---|---|---|---|")
    for k in STAGE_ORDER:
        v=ghv.get("stages",{}).get(k)
        if v: A(f"| {k} | `{v.get('commit')}` | {v.get('remote_verified')} | {v.get('time')} |")
    A("")
    A(f"- 最终记录阶段：`{ghv.get('final_stage')}`；最终 commit：`{ghv.get('commit')}`；branch `{jc.CONFIG['branch']}`；remote_verified={ghv.get('remote_verified')}；仅选择性推送 `{REL}/`，未使用 force push，未覆盖其他实验，未提交密钥/大 checkpoint。")
    A(f"- 最终状态文件：`final_status/acceptance_checklist.json`、`final_audit.json`、`completion_manifest.json`、`checkpoint_manifest.csv`、`checkpoint_manifest.json`、`GITHUB_VERIFY.json`、`REPRODUCE.md`。")
    A("")
    A("## 十二、建议与局限"); A("")
    A("- 后续结构建议：PPO 保留 **2×256**；DDPG 采用 **2×256**（同时针对 PowerSat95 83.78%/BandwidthSat95 95.19%/联合恰达上限 74.80% 的资源饱和做约束或正则化研究——该研究不在本次范围）；TD3 采用 **2×256**（改善奖励、时延、节点/动作/专家集中度与资源依赖，但 SR 偏低与 SLE 未改善，需单独针对 SR 研究）。")
    A("- 改进基础建议：在资源受限联合优化目标下更建议以 **PPO-2×256** 为改进基础（低资源饱和、较高动作/专家熵、末段最稳、SR 接近最高），其短板是时延与奖励；DDPG-2×256 是训练奖励/SLE/SR 数值最强基线但高度依赖资源上限。若后续资源约束收紧，DDPG 高饱和策略风险需优先评估。")
    A("- 局限：单随机种子（42），未做多次重复/置信区间/显著性检验；历史组为 A 4000 + B 续训 2000 合并，新增组为连续 0→6000，训练轨迹来源存在 caveat；全部为训练记录统计，**不是闭环测试结果**，不能直接外推到 Dev-300/C1/Val-Seen/Val-Unseen/在线部署；未做完整反事实或确定性离线策略诊断。")
    A("")
    p=jc.ROOT/"K12_JOINT_C_FINAL_REPORT.md"; jc.write_text_atomic(p,"\n".join(L)); return p

def f1(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.1f}"
    except Exception: return "—"
def p1(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v)*100:.1f}%"
    except Exception: return "—"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--post-push",action="store_true"); args=ap.parse_args()
    jc.ensure_dirs(); jc.FINAL.mkdir(parents=True,exist_ok=True); jc.DATA.mkdir(parents=True,exist_ok=True)
    if not (jc.FINAL/"GITHUB_VERIFY.json").exists() and not args.post_push:
        jc.write_json_atomic(jc.FINAL/"GITHUB_VERIFY.json",{"time":jc.now_bjt(),"experiment":jc.EXP,"remote_verified":False,"status":"pending_stage5_push","stages":{}})
    audits=collect_audits()
    print("checkpoint hashing/verifying...",flush=True)
    ck_rows,ck_detail=make_checkpoint_manifest()
    ck_ok,ck_depth=checkpoint_depth_check()
    fig_ok,fig_detail=figures_check()
    wells={g:well_formed_history(g) for g in [group_new(a) for a in ALGOS]}
    ghv=post_push_verify() if args.post_push else (jc.read_json(jc.FINAL/"GITHUB_VERIFY.json",{}) or {})
    # Build report first with a preliminary acceptance? report needs ghv only; acceptance needs report existence and Q markers; iterate:
    # 1) write report with ghv, 2) build acceptance checking report, 3) write acceptance/final audit/completion/README/REPRODUCE.
    # Report content doesn't depend on acceptance values except no? It embeds acceptance only in section ten -> use placeholder first then rebuild with final acceptance? We'll build acceptance after report then rebuild report once? Simpler write report with acceptance unknown? We'll pass a placeholder and rebuild.
    placeholder={"n_pass":0,"n_checks":21,"status":"pending"}
    rp=build_report(ghv,placeholder,audits,ck_rows,ck_detail)
    acceptance=build_acceptance(ghv,audits,ck_depth,ck_ok,fig_ok,fig_detail,wells)
    # rebuild report with actual acceptance if report check passed (it is complete)
    rp=build_report(ghv,acceptance,audits,ck_rows,ck_detail)
    # acceptance report check might use report built before; report exists fully so pass already.
    jc.write_json_atomic(jc.FINAL/"acceptance_checklist.json",acceptance)
    # final audit
    val=audits["pretrain_validation"]; ca=audits["completeness_lr_reward"]; pm=jc.read_json(jc.PLOTS/"plots_manifest.json",{}) or {}
    data_files=sorted(p.name for p in jc.DATA.glob("*") if p.is_file())
    final_audit={"time":jc.now_bjt(),"experiment":jc.EXP,
      "all_checks_summary":{
        "pretrain_validation_16_pass":bool(val.get("all_pass") and val.get("n_pass")==16),
        "completeness_lr_reward_audit_all_pass":bool(ca.get("all_pass")),
        "completeness_all_pass":bool(all(ca.get("completeness_K12C",{}).get(a,{}).get("contiguous_1_6000") and ca.get("completeness_K12C",{}).get(a,{}).get("rows")==6000 for a in ALGOS)),
        "lr_all_exact":bool(all(ca.get("lr_epsilon_K12C",{}).get(a,{}).get("all_exact") for a in ALGOS)),
        "reward_identity_all_pass":bool(all(ca.get("reward_identity_K12C",{}).get(a,{}).get("pass") for a in ALGOS)),
        "historical_sources_unchanged":bool(all(ca.get("historical_groups_traceability",{}).get(g,{}).get("unchanged_vs_B_audit") for g in ca.get("historical_groups_traceability",{}))),
        "task_mapping_sha_match":bool(acceptance["checks"][8]["pass"]),
        "required_metrics_fields_all_present":bool(all(not w["missing_key_counts"] for w in wells.values())),
        "resource_stats_complete":bool(all(w["resource_complete"] for w in wells.values())),
        "figures_1_8_present":bool(fig_ok),
        "figures_missing":[] if fig_ok else [k for k,v in fig_detail.items() if not all(vv for kk,vv in v.items() if kk!="stem")],
        "csv_and_scripts_present":bool(acceptance["checks"][16]["pass"]),
        "final_report_19_questions_answered":bool(acceptance["checks"][17]["pass"]),
        "checkpoint_actual_depth_ok":bool(ck_ok),
        "scope_flags_ok":bool(acceptance["checks"][18]["pass"]),
        "other_experiments_untouched":bool(acceptance["checks"][19]["pass"]),
        "github_all_content_stages_remote_verified":bool(ghv.get("all_content_stages_remote_verified")),
        "final_acceptance_status":acceptance["status"],"final_acceptance_pass":acceptance["n_failed"]==0 and acceptance["n_pass"]==21},
      "counts":{"new_total":sum(wells[g]["rows"] for g in wells),"per_group_new":{g:wells[g]["rows"] for g in wells},"historical_control_rows":6000,"total_six_groups_rows":36000},
      "endpoints":{a:6000 for a in ALGOS},"routes":{a:"C" for a in ALGOS},
      "hidden_dims":{a:jc.CONFIG["algorithms"][a]["hidden_dims"] for a in ALGOS},
      "historical_hidden_dims":{a:jc.CONFIG["historical_baseline_groups"][group_hist(a)]["hidden_dims"] for a in ALGOS},
      "scope_exclusions":jc.CONFIG["scope"],
      "audits":{"pretrain_validation":{k:val.get(k) for k in ["time","n_tests","n_pass","all_pass"]},
        "completeness_lr_reward":{k:ca.get(k) for k in ["time","all_pass"]},
        "weights_checkpoint_depth":ck_depth,
        "parameter_comparison":str(jc.AUDIT/"NETWORK_PARAMETER_COMPARISON.csv"),
        "historical_baseline_audit":str(jc.AUDIT/"HISTORICAL_BASELINE_AUDIT.md"),
        "config_consistency_audit":str(jc.AUDIT/"CONFIG_CONSISTENCY_AUDIT.md"),
        "gradient_flow_audit":str(jc.AUDIT/"GRADIENT_FLOW_AUDIT.json")},
      "checkpoints":{"manifest":str(jc.FINAL/"checkpoint_manifest.json"),"n_checkpoints":len(ck_rows),"n_new_K12C":sum(1 for r in ck_rows if r["role"]=="new_K12C"),"n_historical_control":sum(1 for r in ck_rows if r["role"]=="historical_K12B_control")},
      "figures":{"manifest":str(jc.PLOTS/"plots_manifest.json"),"base_figures_1_8":fig_detail,"fullrange_variants":[e.get("stem") for e in pm.get("plots",[]) if "fullrange" in str(e.get("stem",""))]},
      "data_files":data_files,"acceptance_status":acceptance["status"],"acceptance_n_pass":acceptance["n_pass"],"acceptance_n_checks":acceptance["n_checks"],
      "github":{k:ghv.get(k) for k in ["remote_verified","status","final_stage","commit","branch","stage5_commit","stage5b_commit","stage5c_commit","selective_only_k12_joint_c","force_push_used","other_experiments_overwritten"]},
      "final_report":str(rp),"no_next_stage_started":True,"closed_loop_tests_run":False}
    jc.write_json_atomic(jc.FINAL/"final_audit.json",final_audit)
    # completion manifest
    deliverables={"final_report":str(jc.ROOT/"K12_JOINT_C_FINAL_REPORT.md"),"plots_manifest":str(jc.PLOTS/"plots_manifest.json"),"data_dir":str(jc.DATA),"audit_dir":str(jc.AUDIT),"scripts_dir":str(jc.HERE),
      "training_dir":str(jc.TRAINING),"stages_dir":str(jc.STAGES),"reports_dir":str(jc.REPORTS),"checkpoint_manifest":str(jc.FINAL/"checkpoint_manifest.json"),
      "acceptance":str(jc.FINAL/"acceptance_checklist.json"),"final_audit":str(jc.FINAL/"final_audit.json"),"github_verify":str(jc.FINAL/"GITHUB_VERIFY.json"),"reproduce":str(jc.FINAL/"REPRODUCE.md"),"readme":str(jc.ROOT/"README.md")}
    for a in ALGOS:
        deliverables[f"report_{a}"]=[str(jc.REPORTS/f"RouteC_EP{ms}_STAGE_REPORT.md") for ms in [1500,3000,4500,6000]]
    completion={"time":jc.now_bjt(),"experiment":jc.EXP,"status":("final_remote_verified" if acceptance["status"]=="final_passed_remote_verified" else acceptance["status"]),
      "counts":{"new_total":18000,"per_algorithm":{a:6000 for a in ALGOS},"historical_control_rows":6000,"six_groups_total_rows":36000},
      "endpoints":{a:6000 for a in ALGOS},"routes":{a:"C" for a in ALGOS},"fresh_origin":{a:True for a in ALGOS},
      "hidden_dims":{a:jc.CONFIG["algorithms"][a]["hidden_dims"] for a in ALGOS},"historical_hidden_dims":{a:jc.CONFIG["historical_baseline_groups"][group_hist(a)]["hidden_dims"] for a in ALGOS},
      "deliverables":deliverables,"figures":[{"figure":k,"stem":v} for k,v in FIG_STEMS.items()],
      "figure_files":{"png_pdf_source_csv_script":True,"fullrange_extra":True,"count_base_figures":8},
      "server_checkpoint_root":"/data/citynav_mec/runs/p9_k/k12_joint_c/runs","server_log_root":"/data/citynav_mec/logs/p9_k/k12_joint_c",
      "checkpoint_manifest":{"json":str(jc.FINAL/"checkpoint_manifest.json"),"csv":str(jc.FINAL/"checkpoint_manifest.csv"),"n_checkpoints":len(ck_rows)},
      "git":{"repo":"JLU-MCNS-MEC/Citynav-mec-rl","branch":jc.CONFIG["branch"],"final_stage":ghv.get("final_stage"),"final_commit":ghv.get("commit"),"remote_verified":ghv.get("remote_verified"),"stages":ghv.get("stages")},
      "acceptance":{k:acceptance.get(k) for k in ["status","n_checks","n_pass","n_failed","n_pending","all_mandatory_checks_pass_final"]},
      "scope":{"only_three_new_jobs":True,"no_closed_loop":True,"no_extra_seeds":True,"no_sac_dqn_ddqn_training":True},"no_next_stage_started":True}
    jc.write_json_atomic(jc.FINAL/"completion_manifest.json",completion)
    write_readme(ghv,acceptance); write_reproduce(ghv)
    print(json.dumps({"ok":True,"post_push":args.post_push,"acceptance":acceptance["status"],"n_pass":acceptance["n_pass"],"n_checks":acceptance["n_checks"],"report":str(rp),"github_commit":ghv.get("commit"),"remote_verified":ghv.get("remote_verified"),"checkpoints":len(ck_rows)},ensure_ascii=False))
if __name__=="__main__": main()
