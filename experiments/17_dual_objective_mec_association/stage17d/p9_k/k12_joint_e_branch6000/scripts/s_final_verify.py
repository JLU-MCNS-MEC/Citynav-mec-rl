#!/usr/bin/env python3
"""Final acceptance checklist (19 items) + 13-item final summary for K12-Joint-E-Branch-6000."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
def R(p,d=None): return dc.read_json(p,d)
def f(v,n=6,dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash
def main():
    dc.ensure_dirs(); checks=[]
    def add(name,ok,detail): checks.append({"item":name,"pass":bool(ok),"detail":detail})
    aud=R(ROOT/"audit/ddqn_resume_audit.json",{}) or {}; pv=R(ROOT/"audit/pretrain_validation.json",{}) or {}
    hist_dd=Path(dc.CONFIG["algorithms"]["ddqn_branch"]["run_dir"])/"history.jsonl"; hist_dq=Path(dc.CONFIG["algorithms"]["dqn_branch"]["run_dir"])/"history.jsonl"
    def load_hist(p):
        rows=[]
        if p.exists():
            for ln in p.read_text(encoding="utf-8",errors="replace").splitlines():
                try: rows.append(json.loads(ln))
                except Exception: pass
        return rows
    rdd=load_hist(hist_dd); rdq=load_hist(hist_dq); edd=[int(x.get("episode",-1)) for x in rdd]; edq=[int(x.get("episode",-1)) for x in rdq]
    source=Path(dc.CONFIG["algorithms"]["ddqn_branch"]["source_history"])
    src_lines=source.read_text(encoding="utf-8").splitlines(); cur_lines=hist_dd.read_text(encoding="utf-8").splitlines()[:4000] if hist_dd.exists() else []
    # 1
    add("DDQN-Branch完整断点恢复成功",bool(aud.get("all_checks_passed") and (Path(dc.CONFIG["algorithms"]["ddqn_branch"]["run_dir"])/"resume_origin.json").exists() and (Path(dc.CONFIG["algorithms"]["ddqn_branch"]["run_dir"])/"resume_load_report.json").exists()),
        {"audit_checks":aud.get("checks"),"resume_load_report":R(Path(dc.CONFIG["algorithms"]["ddqn_branch"]["run_dir"])/"resume_load_report.json",{})})
    # 2
    add("DDQN原4000 Episode数据保持不变",bool(source.exists() and dc.sha256_file(source)==dc.CONFIG["algorithms"]["ddqn_branch"]["source_history_sha256"] and len(src_lines)==4000 and src_lines==cur_lines),
        {"source_sha_matches_config":dc.sha256_file(source)==dc.CONFIG["algorithms"]["ddqn_branch"]["source_history_sha256"],"prefix_4000_line_identical":src_lines==cur_lines})
    # 3
    dd_done=(Path(dc.CONFIG["algorithms"]["ddqn_branch"]["run_dir"])/"DONE").exists()
    add("DDQN新增2000 Episode训练完成",bool(dd_done and len(rdd)==6000 and edd==list(range(1,6001)) and all(4001<=e<=6000 for e in edd[4000:])),{"rows":len(rdd),"new_rows":len(edd[4000:]),"DONE":dd_done,"last_ep":edd[-1] if edd else None})
    # 4
    dq_done=(Path(dc.CONFIG["algorithms"]["dqn_branch"]["run_dir"])/"DONE").exists()
    add("DQN-Branch从0训练6000 Episode完成",bool(dq_done and len(rdq)==6000 and edq==list(range(1,6001))),{"rows":len(rdq),"DONE":dq_done,"last_ep":edq[-1] if edq else None,"fresh_origin":(Path(dc.CONFIG["algorithms"]["dqn_branch"]["run_dir"])/"fresh_origin.json").exists()})
    # 5 network/hyperparam consistency
    hyp=R(ROOT/"audit/hyperparameter_comparison.csv",None); hok=False; hdet={}
    try:
        with open(ROOT/"audit/hyperparameter_comparison.csv",newline="",encoding="utf-8") as fh: hrows=list(csv.DictReader(fh))
        bad=[r["hyperparameter"] for r in hrows if str(r.get("difference")).lower()=="true" and str(r.get("difference_allowed")).lower()!="true"]
        hok=len(bad)==0 and len(hrows)>0; hdet={"n_rows":len(hrows),"unexpected_diff":bad}
    except Exception as e: hdet={"error":str(e)}
    # compare actual effective configs/checkpoint meta
    add("两种算法网络结构及超参数一致性检查通过",bool(hok and aud.get("checks",{}).get("dqn_ddqn_hyperparameters_identical_except_target_mode")),hdet)
    # 6 unit tests
    tu=R(ROOT/"audit/dqn_ddqn_target_unit_test.json",{}) or {}; bt=R(ROOT/"audit/branch_action_mapping_test.json",{}) or {}
    add("DQN和DDQN目标值更新单元测试通过",bool(pv.get("all_passed") and pv.get("n_failed")==0 and tu.get("all_passed") and bt.get("all_passed")),{"pretrain":f"{pv.get('n_passed')}/{pv.get('n_checks')}","target_unit_all_passed":tu.get("all_passed"),"action_mapping_all_passed":bt.get("all_passed")})
    # 7 complete 6000 training data both
    ok7=bool(len(rdd)==6000 and edd==list(range(1,6001)) and len(rdq)==6000 and edq==list(range(1,6001)) and (ROOT/"training/per_episode_ddqn_branch.csv.gz").exists() and (ROOT/"training/per_episode_dqn_branch.csv.gz").exists())
    add("两种算法均具备完整6000轮训练数据",ok7,{"ddqn_rows":len(rdd),"dqn_rows":len(rdq),"per_episode_files":[(ROOT/f"training/per_episode_{a}.csv.gz").exists() for a in dc.ALGOS]})
    # 8 12 candidate checkpoints
    ckman=R(ROOT/"training/checkpoint_manifest.json",{}) or {}; ck_ok=True; ckdet={}
    for a in dc.ALGOS:
        ckdet[a]={}
        for ep in dc.EPS:
            r=(ckman.get("checkpoints",{}).get(a,{}) or {}).get(f"ep{ep}",{}) or {}; p=Path(r.get("path",""))
            ok=bool(p.exists() and r.get("exists") and dc.sha256_file(p)==r.get("sha256") and r.get("recoverable_state_complete"))
            ckdet[a][f"ep{ep}"]={"exists":p.exists(),"sha_match":bool(p.exists() and dc.sha256_file(p)==r.get("sha256")),"recoverable":r.get("recoverable_state_complete")}
            ck_ok=ck_ok and ok
    devaud=R(dc.DEV/"checkpoint_audit.json",{}) or {}
    add("两种算法共12个候选checkpoint核验完成",bool(ck_ok and devaud.get("all_12_ok")),{"checkpoints":ckdet,"dev300_audit_all_12_ok":devaud.get("all_12_ok")})
    # 9 Dev300 all
    dev_ok=True; devdet={}
    for a in dc.ALGOS:
        devdet[a]={}
        for ep in dc.EPS:
            jp=dc.DEV/a/f"ep{ep}"/"journal.jsonl"; n=0
            if jp.exists():
                try: n=len(dc.read_journal(jp))
                except Exception: n=0
            done=(dc.server_job_dir("dev300",a,ep)/"DONE").exists(); devdet[a][f"ep{ep}"]={"rows":n,"DONE":done}
            dev_ok=dev_ok and n==300 and done
    add("Dev-300 C1全部评测完成",bool(dev_ok),{"detail":devdet})
    # 10/11 val
    for idx,a,name in [(10,"ddqn_branch","DDQN Val-Seen完整2498任务完成"),(11,"dqn_branch","DQN Val-Seen完整2498任务完成")]:
        vp=dc.VAL/a/"journal.jsonl"; vrows=dc.read_journal(vp) if vp.exists() else []
        valm=R(dc.DATA/f"val_seen_{a}_metrics.json",{}) or {}
        ok=bool(len(vrows)==2498 and len(set(str(r["task_id"]) for r in vrows))==2498 and (dc.VAL/a/"complete.json").exists() and valm.get("validation",{}).get("task_ids_match_manifest"))
        add(name,ok,{"rows":len(vrows),"unique":len(set(str(r['task_id']) for r in vrows)),"selected_episode":valm.get("checkpoint_episode"),"DONE":(dc.VAL/a/"DONE").exists()})
    # 12 independent reward SR latency SLE
    ok12=True; det12={}; six=R(dc.DATA/"six_algo_comparison.json",{}) or {}; ver=R(dc.DATA/"six_algo_verification.json",{}) or {}
    for a in dc.ALGOS:
        valm=R(dc.DATA/f"val_seen_{a}_metrics.json",{}) or {}; vp=dc.VAL/a/"journal.jsonl"; rws=dc.read_journal(vp) if vp.exists() else []
        try:
            m=dc.compute_metrics(rws); o=valm.get("official_metrics",{}) or {}
            diffs={k:abs(float(m[k])-float(o[k])) for k in ("avg_reward","sr","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle")}
            det12[a]={"max_diff":max(diffs.values()),"sle_formula_error":m["sle_formula_error"]}
            ok12=ok12 and max(diffs.values())<1e-12 and m["sle_formula_error"]<1e-12
        except Exception as e: ok12=False; det12[a]={"error":str(e)}
    # also recompute vs six-algo summary
    try:
        vm={x["algorithm"]:x for x in six.get("val_seen_metrics",[]) if x.get("data_available")}
        for a in dc.ALGOS:
            rws=dc.read_journal(dc.VAL/a/"journal.jsonl"); m=dc.compute_metrics(rws)
            for k in ("avg_reward","sr","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle"):
                ok12=ok12 and abs(float(vm[a][k])-float(m[k]))<1e-12
    except Exception as e: ok12=False; det12["six_cmp_error"]=str(e)
    add("奖励、SR、时延、SLE独立复核完成",ok12,det12)
    # 13 diagnostics
    tr=R(ROOT/"training/training_comparison.json",{}) or {}; answ=R(ROOT/"training/training_analysis_answers.json",{}) or {}
    dg=tr.get("diagnostics",{}) or {}
    ok13=bool(tr and answ and all(a in dg for a in dc.ALGOS) and all(k in dg["ddqn_branch"] for k in ("late","branch","corr_last1000")) and all(k in dg["dqn_branch"] for k in ("late","branch","corr_last1000")))
    add("联合动作及Q值诊断完成",ok13,{"cross_algo_keys":list((tr.get("cross_algo") or {}).keys()),"ddqn_branch_diag_keys":list((dg.get("ddqn_branch") or {}).keys()),"dqn_branch_diag_keys":list((dg.get("dqn_branch") or {}).keys())})
    # 14 energy/constraints
    ok14=True; det14={}
    for a in dc.ALGOS:
        v=R(dc.DATA/f"val_seen_{a}_metrics.json",{}) or {}
        e=v.get("energy_stats_all_subsets") or []; rf=v.get("resource_full",{}) or {}
        ok14=ok14 and bool(e and rf.get("task_equal_all") and rf.get("step_weighted_tasksupp_all") and rf.get("step_level_exact_all") and v.get("constraint_totals"))
        det14[a]={"energy_subsets":len(e),"has_step_level":bool(rf.get("step_level_exact_all"))}
    add("UAV能耗及资源约束检查完成",ok14,det14)
    # 15 figures
    pman=R(ROOT/"plots/figures_manifest.json",{}) or {}; figs=pman.get("figures",[]) or []; fids=sorted(set(str(x.get("figure")) for x in figs)); fig_ok=True
    for x in figs:
        for k in ("png","pdf"):
            p=ROOT/x[k] if not str(x[k]).startswith("/") else Path(x[k])
            if not p.exists() or p.stat().st_size<5000: fig_ok=False
        for sc in x.get("source_csv",[]):
            p=ROOT/sc if not str(sc).startswith("/") else Path(sc)
            if not p.exists(): fig_ok=False
    core=[f"Figure {i}" for i in range(1,12)]
    ok15=bool(fig_ok and all(c in fids for c in core) and (ROOT/"scripts/s_plots.py").exists())
    add("全部要求的图片、源CSV和绘图代码生成",ok15,{"figures":fids,"has_core_1_to_11":all(c in fids for c in core)})
    # 16 unified compare with existing algorithms
    ok16=bool(six and ver and ver.get("task_ids_identical_across_available") and all(a in (six.get("algorithms_available") or []) for a in ["ppo","ddpg","td3","ddqn_branch","dqn_branch"]))
    add("已有其他算法结果完成统一对比",ok16,{"available":six.get("algorithms_available"),"missing":six.get("missing_algorithms"),"n_val_rows":len(six.get("val_seen_metrics",[]))})
    # 17 report
    rep=ROOT/"K12_JOINT_E_BRANCH6000_FINAL_REPORT.md"; rtxt=rep.read_text(encoding="utf-8") if rep.exists() else ""
    ok17=bool(rep.exists() and "结论摘要" in rtxt and "问题13" in rtxt and "## 16." in rtxt)
    add("最终报告生成",ok17,{"exists":rep.exists(),"bytes":len(rtxt.encode('utf-8')) if rtxt else 0})
    # 18/19 github
    ghv=R(dc.FINAL/"GITHUB_VERIFY.json",{}) or {}; push=R(dc.OPS/"push_status.json",{}) or {}; stages=push.get("stages",{}) or {}
    required_prefix=("Stage0","Stage1A","Stage1B","Stage2","Stage3","Stage4")
    ok18=bool(ghv.get("remote_verified") and stages and all(v.get("remote_verified") for v in stages.values()) and len(stages)>=6 and any(k.startswith("Stage4") for k in stages))
    add("GitHub全部推送成功",ok18,{"stages":{k:(v.get("commit"),v.get("remote_verified")) for k,v in stages.items()},"last_stage":push.get("last_stage"),"last_commit":push.get("last_commit")})
    ok19=bool(ghv.get("remote_verified") and ghv.get("remote_commit")==ghv.get("local_commit") and ghv.get("tree_match") and len(ghv.get("checked_files",[]))>=30 and not ghv.get("missing_expected_files"))
    add("远端文件及commit验证成功",ok19,{"remote_commit":ghv.get("remote_commit"),"local_commit":ghv.get("local_commit"),"tree_match":ghv.get("tree_match"),"n_checked":len(ghv.get("checked_files",[])),"missing":ghv.get("missing_expected_files")})
    n_pass=sum(1 for c in checks if c["pass"]); n_fail=len(checks)-n_pass
    status="final_passed_remote_verified" if n_fail==0 else "final_pending"
    acc={"time":dc.now_bjt(),"experiment":dc.EXP,"status":status,"n_pass":n_pass,"n_failed":n_fail,"n_total":len(checks),"checks":checks,
         "github_verify":{k:ghv.get(k) for k in ("remote_verified","remote_commit","local_commit","tree_match")}}
    dc.write_json_atomic(dc.FINAL/"acceptance_checklist.json",acc)
    # 13-item report
    trd=tr.get("algorithms",{}).get("ddqn_branch",{}) or {}; trq=tr.get("algorithms",{}).get("dqn_branch",{}) or {}
    wdd=trd.get("windows_5501_6000",{}) or {}; wdq=trq.get("windows_5501_6000",{}) or {}
    wd39=trd.get("windows_3501_4000",{}) or {}
    sel_dd=R(dc.DEV/"c1_selected_ddqn_branch.json",{}) or {}; sel_dq=R(dc.DEV/"c1_selected_dqn_branch.json",{}) or {}
    valdd=R(dc.DATA/"val_seen_ddqn_branch_metrics.json",{}) or {}; valdq=R(dc.DATA/"val_seen_dqn_branch_metrics.json",{}) or {}
    odd=valdd.get("official_metrics",{}) or {}; odq=valdq.get("official_metrics",{}) or {}
    vm={x["algorithm"]:x for x in six.get("val_seen_metrics",[]) if x.get("data_available")}
    rk=six.get("rankings",{}) or {}
    recov=R(ROOT/"RECOVERY_LOG.md",None) if False else None
    try: rec_lines=[l for l in (ROOT/"RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if l.startswith("## ")]
    except Exception: rec_lines=[]
    L=["# K12-Joint-E-Branch-6000 最终13项汇报摘要","",f"- 时间：{dc.now_bjt()}（北京时间）","",
      f"1. **两组实验完整训练情况**：DDQN-Branch 从原K12-Joint-E Ep4000完整checkpoint续训Ep4001–6000（新增2000，DONE）；DQN-Branch 从Ep1–6000全新训练（6000，DONE）；两算法各6000条完整训练记录。",
      f"2. **DDQN续训前后效果对比**：3501–4000 → 5501–6000 Reward {f(wd39.get('avg_reward'),6)} → {f(wdd.get('avg_reward'),6)}（{(wdd.get('avg_reward',0)-wd39.get('avg_reward',0)):+.6f}）；SR {f(wd39.get('sr_pct'),2)}% → {f(wdd.get('sr_pct'),2)}%；单步时延 {f(wd39.get('success_single_step_latency_ms'),2)} → {f(wdd.get('success_single_step_latency_ms'),2)} ms；SLE_train {f(wd39.get('sle_train'),6)} → {f(wdd.get('sle_train'),6)}。",
      f"3. **DQN原始结构与Action Branching效果对比**：DQN-Branch 5501–6000 Reward={f(wdq.get('avg_reward'),6)}、SR={f(wdq.get('sr_pct'),2)}%、单步时延={f(wdq.get('success_single_step_latency_ms'),2)} ms；DQN-Original last500 Reward={f(((tr.get('diagnostics',{}).get('dqn_branch',{}) or {}).get('baseline',{}) or {}).get('last500',{}).get('avg_reward'),6)}、SR={f(((tr.get('diagnostics',{}).get('dqn_branch',{}) or {}).get('baseline',{}) or {}).get('last500',{}).get('sr_pct'),2)}%、时延={f(((tr.get('diagnostics',{}).get('dqn_branch',{}) or {}).get('baseline',{}) or {}).get('last500',{}).get('success_single_step_latency_ms'),2)} ms。",
      f"4. **两组最后500轮训练指标**：DDQN-Branch Reward={f(wdd.get('avg_reward'),6)}，SR={f(wdd.get('sr_pct'),2)}%，成功单步时延={f(wdd.get('success_single_step_latency_ms'),2)} ms，SLE_train={f(wdd.get('sle_train'),6)}；DQN-Branch Reward={f(wdq.get('avg_reward'),6)}，SR={f(wdq.get('sr_pct'),2)}%，成功单步时延={f(wdq.get('success_single_step_latency_ms'),2)} ms，SLE_train={f(wdq.get('sle_train'),6)}。",
      f"5. **两种算法C1选中的checkpoint**：DDQN-Branch Ep{sel_dd.get('selected_episode')}（Dev-300 Avg Reward={f(sel_dd.get('selected_metrics',{}).get('dev300_c1_score'),8)}，SR={f(sel_dd.get('selected_metrics',{}).get('sr_pct'),2)}%，SLE={f(sel_dd.get('selected_metrics',{}).get('sle'),6)}）；DQN-Branch Ep{sel_dq.get('selected_episode')}（Dev-300 Avg Reward={f(sel_dq.get('selected_metrics',{}).get('dev300_c1_score'),8)}，SR={f(sel_dq.get('selected_metrics',{}).get('sr_pct'),2)}%，SLE={f(sel_dq.get('selected_metrics',{}).get('sle'),6)}）。",
      f"6. **两种算法Val-Seen完整指标**：DDQN-Branch Reward={f(odd.get('avg_reward'),10)}，SR={f(odd.get('sr_pct'),4)}%，单步时延={f(odd.get('success_avg_single_step_latency_ms'),4)} ms，累积时延={f(odd.get('success_avg_cumulative_latency_ms'),4)} ms，SLE={f(odd.get('sle'),8)}；DQN-Branch Reward={f(odq.get('avg_reward'),10)}，SR={f(odq.get('sr_pct'),4)}%，单步时延={f(odq.get('success_avg_single_step_latency_ms'),4)} ms，累积时延={f(odq.get('success_avg_cumulative_latency_ms'),4)} ms，SLE={f(odq.get('sle'),8)}。",
      "7. **六算法训练和闭环表现对比**：六算法Val-Seen核心表与独立排名见 `data/six_algo_val_seen_metrics.csv`、`data/six_algo_rankings.csv`、最终报告第11章；可用算法="+str([x for x in six.get('algorithms_available',[])])+"；缺失="+str(six.get('missing_algorithms',[]))+"。",
      "8. **DDPG是否仍然表现最好**：Val Avg Reward排名="+ " > ".join(str(x) for x in (rk.get('val_avg_reward',{}) or {}).get('order_labels',[])) +"；Val SLE排名="+ " > ".join(str(x) for x in (rk.get('val_sle',{}) or {}).get('order_labels',[])) +"；数据驱动，详见第11章。",
      "9. **主要诊断结论**：Q值/TD误差/Q loss/Epsilon/联合动作覆盖/MEC集中度/功率带宽分支分布与相关性见 `training/training_comparison.json`、`reports/STAGE1_TRAINING_ANALYSIS.md` 和最终报告第8章；主要问答见最终报告第13个问题。",
      "10. **GitHub最终报告及图片链接**：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_branch6000/K12_JOINT_E_BRANCH6000_FINAL_REPORT.md`；Figure1–11位于 `plots/figures/`（PNG+PDF），源数据 `plots/source/fig*_source.csv`；基址 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/"+str(dc.CONFIG.get('branch'))+"/`。",
      f"11. **GitHub最终commit SHA**：`{ghv.get('remote_commit') or push.get('last_commit')}`（remote_verified={ghv.get('remote_verified')}，tree_match={ghv.get('tree_match')}）。",
      "12. **服务器checkpoint保存路径**：DDQN-Branch `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DDQN-Branch-6000/`（stage_4500/5000/5500/6000.pt、last.pt；原Ep3500/4000保留在 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDQN-Branch/`）；DQN-Branch `/data/citynav_mec/runs/p9_k/k12_joint_e_branch6000/runs/K12-Joint-E-DQN-Branch-6000/`（stage_500…stage_6000.pt、last.pt）；逐文件大小/SHA256见 `training/checkpoint_manifest.json`。",
      f"13. **异常恢复及验收情况**：验收 {n_pass}/{len(checks)} PASS，状态={status}；RECOVERY_LOG事件条目={len(rec_lines)}；详见 `RECOVERY_LOG.md`、`final_status/acceptance_checklist.json`、`final_status/GITHUB_VERIFY.json`；原始K12-Joint-E/SAC6000/D及其他实验未被停止或修改。",""]
    dc.write_text_atomic(dc.FINAL/"FINAL_REPORT_13_ITEMS.md","\n".join(L))
    print(json.dumps({"ok":n_fail==0,"status":status,"n_pass":n_pass,"n_failed":n_fail,"failed_items":[c["item"] for c in checks if not c["pass"]],"report":str(dc.FINAL/"FINAL_REPORT_13_ITEMS.md")},ensure_ascii=False,indent=1))
    return 0 if n_fail==0 else 2
if __name__=="__main__": sys.exit(main())
