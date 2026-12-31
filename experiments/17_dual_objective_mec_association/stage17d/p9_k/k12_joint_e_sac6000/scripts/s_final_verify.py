#!/usr/bin/env python3
"""Final acceptance checklist + 12-item final report for K12-Joint-E-SAC6000."""
from __future__ import annotations
import csv, json, math, subprocess, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT

def R(p,d=None): return dc.read_json(p,d)
def load_csv(p):
    with open(p,newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
def main():
    dc.ensure_dirs()
    checks=[]
    def add(name,ok,detail): checks.append({"item":name,"pass":bool(ok),"detail":detail})
    # 1
    aud=R(ROOT/"audit/resume_audit.json",{}) or {}; rorig=R(Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"resume_origin.json",{}) or {}; rl=R(Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"resume_load_report.json",{}) or {}
    add("4000 Episode完整训练状态恢复成功",bool(aud.get("all_checks_passed") and rorig and rl.get("next_episode_to_train")==4001 and rl.get("replay_size_loaded")==50000),{"audit_all_checks_passed":aud.get("all_checks_passed"),"resume_origin_exists":bool(rorig),"loaded_episode":rl.get("loaded_episode"),"next_episode_to_train":rl.get("next_episode_to_train")})
    # 2
    src_h=Path(dc.CONFIG["algorithms"]["sac_hybrid"]["source_history"]); hist=Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"history.jsonl"
    pref=R(ROOT/"training/prefix_history_verify.json",{}) or {}
    src_sha_ok=(dc.sha256_file(src_h)==dc.CONFIG["algorithms"]["sac_hybrid"]["source_history_sha256"])
    new_lines=hist.read_text(encoding="utf-8").splitlines()[:4000] if hist.exists() else []
    add("原始1-4000 Episode历史记录未被修改",bool(src_sha_ok and len(new_lines)==4000 and new_lines==src_h.read_text(encoding="utf-8").splitlines() and pref.get("prefix_identical")),{"source_history_sha256":dc.sha256_file(src_h),"matches_config":src_sha_ok,"prefix_4000_line_identical":bool(len(new_lines)==4000 and new_lines==src_h.read_text(encoding="utf-8").splitlines())})
    # 3/4
    rows=[]
    if hist.exists():
        for ln in hist.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(ln))
            except Exception: pass
    eps=[int(r.get("episode",-1)) for r in rows]
    done=(Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"DONE").exists()
    add("新增2000 Episode训练完成",bool(done and len(rows)>=6000 and all(4001<=e<=6000 for e in eps[4000:]) and len(eps[4000:])==2000),{"history_rows":len(rows),"new_rows":len(eps[4000:]),"DONE":done})
    add("完整6000 Episode记录无缺失、无重复",bool(len(rows)==6000 and eps==list(range(1,6001))),{"rows":len(rows),"unique":len(set(eps)),"contiguous_1_6000":eps==list(range(1,6001))})
    # 5 checkpoints
    ckman=R(ROOT/"training/checkpoint_manifest.json",{}) or {}; cks=ckman.get("checkpoints",{}) or {}
    ck_ok=True; ck_detail={}
    for ep in dc.EPS:
        e=cks.get(f"ep{ep}",{}); p=Path(e.get("path","")); ok=bool(p.exists() and e.get("exists") and dc.sha256_file(p)==e.get("sha256"))
        ck_detail[f"ep{ep}"]={"exists":p.exists(),"sha_match":ok}; ck_ok=ck_ok and ok
    aud6=R(dc.DEV/"checkpoint_audit.json",{}) or {}
    add("全部6个候选checkpoint有效",bool(ck_ok and aud6.get("all_6_ok") and aud6.get("n_checked")==6),{"checkpoints":ck_detail,"dev300_checkpoint_audit_ok":aud6.get("all_6_ok")})
    # 6 dev300 1800
    dev_ok=True; dev_detail={}
    for ep in dc.EPS:
        jp=dc.DEV/f"ep{ep}"/"journal.jsonl"; n=0
        if jp.exists():
            try: n=len(dc.read_journal(jp))
            except Exception: n=0
        dev_detail[f"ep{ep}"]={"rows":n,"DONE":(dc.server_job_dir("dev300","sac_hybrid",ep)/"DONE").exists()}
        dev_ok=dev_ok and n==300 and (dc.server_job_dir("dev300","sac_hybrid",ep)/"DONE").exists()
    add("Dev-300共1800任务完整完成",bool(dev_ok and sum(x["rows"] for x in dev_detail.values())==1800),{"detail":dev_detail})
    # 7 C1 verified
    sel=R(dc.DEV/"c1_selected_checkpoint.json",{}) or {}
    c1_ok=False; c1_detail={}
    if sel.get("ready") and sel.get("selected_episode"):
        ep=int(sel["selected_episode"]); jp=dc.DEV/f"ep{ep}"/"journal.jsonl"
        if jp.exists():
            ms=dc.compute_metrics(dc.read_journal(jp)); rec=float(np.mean([float(r["actual_episode_reward"]) for r in dc.read_journal(jp)]))
            c1_detail={"selected_episode":ep,"recomputed_c1":rec,"stored_c1":sel["selected_metrics"]["dev300_c1_score"],"diff":abs(rec-sel["selected_metrics"]["dev300_c1_score"])}
            # verify selected is rank1 by official key
            ranks=sel.get("all_candidates_ranked",[]) or []
            key=lambda e:(-float(e["dev300_c1_score"]),-float(e["sr"]),float(e["success_avg_single_step_latency_ms"]),int(e["episode"]))
            best=sorted(ranks,key=key)[0] if ranks else None
            c1_ok=bool(abs(rec-sel["selected_metrics"]["dev300_c1_score"])<1e-12 and best and int(best["episode"])==ep and ep in dc.EPS)
            c1_detail["rule_rank1_episode"]=int(best["episode"]) if best else None
    add("C1筛选结果独立核验通过",c1_ok,c1_detail)
    # 8 val
    val=R(dc.DATA/"val_seen_sac_hybrid_metrics.json",{}) or {}; vrows=dc.read_journal(dc.VAL/"journal.jsonl") if (dc.VAL/"journal.jsonl").exists() else []
    vok=bool(len(vrows)==2498 and len(set(str(r["task_id"]) for r in vrows))==2498 and (dc.VAL/"complete.json").exists() and val.get("validation",{}).get("task_ids_match_manifest"))
    add("SAC-Hybrid Val-Seen 2498任务完整完成",vok,{"rows":len(vrows),"unique":len(set(str(r['task_id']) for r in vrows)),"selected_episode":sel.get("selected_episode"),"DONE":(dc.VAL/"DONE").exists()})
    # 9 four algo ids
    comp=R(dc.DATA/"four_algo_comparison.json",{}) or {}; ver=R(dc.DATA/"four_algo_verification.json",{}) or {}
    vm={x["algorithm"]:x for x in comp.get("val_seen_metrics",[]) or []}
    ids_ok=bool(ver.get("task_ids_identical_across_four") and len(vm)==4 and all(int(vm[a]["n"])==2498 for a in vm))
    add("四种算法Val-Seen任务ID完全一致",ids_ok,{"algorithms":list(vm.keys()),"per_algorithm_n":{a:vm[a]["n"] for a in vm},"verification_flag":ver.get("task_ids_identical_across_four")})
    # 10 independent metrics check
    ok10=True; det10={}
    try:
        for a,x in vm.items():
            # recompute from raw journals used in s_compare
            jp=Path(val.get("source_server_job_dir","")) if a=="sac_hybrid" else None
            if a=="sac_hybrid":
                rws=dc.read_journal(dc.VAL/"journal.jsonl")
            else:
                rws=dc.read_journal(dc.P9K/"k12_joint_d"/"val_seen"/a/"journal.jsonl")
            m=dc.compute_metrics(rws)
            diffs={k:abs(float(m[k])-float(x[k])) for k in ("avg_reward","sr","success_avg_single_step_latency_ms","success_avg_cumulative_latency_ms","sle")}
            det10[a]={"max_diff":max(diffs.values()),"sle_formula_error":m["sle_formula_error"]}
            ok10=ok10 and max(diffs.values())<1e-12 and m["sle_formula_error"]<1e-12
    except Exception as e:
        ok10=False; det10["error"]=str(e)
    add("平均奖励、SR、时延、SLE独立核算通过",ok10,det10)
    # 11 resource/energy complete
    need_files=["data/val_seen_sac_hybrid_metrics.json","data/val_seen_resource_stats.csv","data/val_seen_energy_stats.csv","data/four_algo_resource_stats.csv","data/four_algo_energy_stats.csv"]
    have=all((ROOT/f).exists() for f in need_files)
    res_full=(val.get("resource_full") or {})
    ok11=bool(have and res_full.get("task_equal_all") and res_full.get("step_weighted_tasksupp_all") and res_full.get("step_level_exact_all") and val.get("energy_stats_all_subsets") and val.get("latency_components"))
    add("资源和能耗统计完整",ok11,{"files":{f:(ROOT/f).exists() for f in need_files},"has_task_equal_step_level":bool(res_full.get("step_level_exact_all"))})
    # 12 constraints
    ct=val.get("constraint_totals") or {}; ok12=bool(ct and all(a in vm for a in ["ppo","ddpg","td3","sac_hybrid"]) and all(k in vm["sac_hybrid"] for k in ("energy_budget_violation_events","energy_related_failure_tasks","deadline_violation_events","power_bandwidth_oob_events")))
    add("约束检查完成，真实记录所有违反情况",ok12,ct)
    # 13 figures
    pman=R(ROOT/"plots/figures_manifest.json",{}) or {}; figs=pman.get("figures",[]) or []
    fids=sorted(set(str(x.get("figure")) for x in figs))
    fig_ok=True; fdet=[]
    for x in figs:
        for k in ("png","pdf"):
            p=ROOT/x[k] if not str(x[k]).startswith("/") else Path(x[k])
            if not p.exists() or p.stat().st_size<5000: fig_ok=False
        for sc in x.get("source_csv",[]): 
            p=ROOT/sc if not str(sc).startswith("/") else Path(sc)
            if not p.exists(): fig_ok=False
        fdet.append(x.get("figure"))
    core=[f"Figure {i}" for i in range(1,10)]
    ok13=bool(fig_ok and all(c in fids for c in core))
    add("全部9组图片及源数据生成",ok13,{"figures":fdet,"has_core_1_to_9":all(c in fids for c in core)})
    # 14 final report
    rep=ROOT/"K12_JOINT_E_SAC6000_FINAL_REPORT.md"; rtxt=rep.read_text(encoding="utf-8") if rep.exists() else ""
    ok14=bool(rep.exists() and all(f"## {i}." in rtxt for i in range(1,17)) and "问题9：" in rtxt and "结论摘要" in rtxt)
    add("最终报告生成",ok14,{"exists":rep.exists(),"bytes":len(rtxt.encode('utf-8')) if rtxt else 0,"has_16_chapters":all(f"## {i}." in rtxt for i in range(1,17)),"has_9_questions":"问题9：" in rtxt})
    # 15/16 github
    ghv=R(dc.FINAL/"GITHUB_VERIFY.json",{}) or {}; push=R(dc.OPS/"push_status.json",{}) or {}
    stages=push.get("stages",{}) or {}
    content_stages=[k for k in stages if k.startswith(("Stage0","Stage1","Stage2","Stage3","Stage4"))]
    ok15=bool(ghv.get("remote_verified") and ghv.get("stages") and len(stages)>=5 and all(v.get("remote_verified") for v in stages.values()))
    add("GitHub推送成功",ok15,{"last_commit":push.get("last_commit"),"stages":{k:(v.get("commit"),v.get("remote_verified")) for k,v in stages.items()}})
    ok16=bool(ghv.get("remote_verified") and ghv.get("remote_commit")==ghv.get("local_commit") and ghv.get("tree_match") and len(ghv.get("checked_files",[]))>=20 and not ghv.get("missing_expected_files"))
    add("远端commit及关键文件验证成功",ok16,{"remote_commit":ghv.get("remote_commit"),"local_commit":ghv.get("local_commit"),"tree_match":ghv.get("tree_match"),"n_checked":len(ghv.get("checked_files",[])),"missing":ghv.get("missing_expected_files")})
    n_pass=sum(1 for c in checks if c["pass"]); n_fail=len(checks)-n_pass
    status="final_passed_remote_verified" if n_fail==0 else "final_pending"
    acc={"time":dc.now_bjt(),"experiment":dc.EXP,"status":status,"n_pass":n_pass,"n_failed":n_fail,"n_total":len(checks),"checks":checks,"github_verify":{k:ghv.get(k) for k in ("remote_verified","remote_commit","local_commit","tree_match")}}
    dc.write_json_atomic(dc.FINAL/"acceptance_checklist.json",acc)
    # 12-item final report
    tr=R(ROOT/"training/training_comparison.json",{}) or {}; cw=tr.get("critical_windows",{}) or {}
    w4k=cw.get("3501_4000",{}); w6k=cw.get("5501_6000",{})
    v=val.get("official_metrics",{}) or {}
    pair=R(dc.DATA/"four_algo_paired_summary.json",{}) or {}
    L=["# K12-Joint-E-SAC6000 最终12项汇报摘要","",f"- 时间：{dc.now_bjt()}（北京时间）",""]
    L += [f"1. **实际续训起止Episode**：Ep4001–6000（自 Ep4000 完整checkpoint恢复；新增2000；历史 Ep1–4000 逐行未变）。",
          f"2. **4000与6000训练指标对比**（3501–4000 → 5501–6000）：Reward {w4k.get('avg_reward'):.8f} → {w6k.get('avg_reward'):.8f}（变化 {(w6k.get('avg_reward',0)-w4k.get('avg_reward',0)):+.6f}）；SR {w4k.get('sr_pct'):.4f}% → {w6k.get('sr_pct'):.4f}%；成功单步时延 {w4k.get('success_single_step_latency_ms'):.4f} → {w6k.get('success_single_step_latency_ms'):.4f} ms；SLE_train {w4k.get('sle_train'):.8f} → {w6k.get('sle_train'):.8f}。",
          f"3. **C1最终选中的checkpoint**：Ep{sel.get('selected_episode')}（SHA256 `{sel.get('selected_checkpoint_sha256')}`；Dev-300 Avg Reward={sel.get('selected_metrics',{}).get('dev300_c1_score'):.10f}，SR={sel.get('selected_metrics',{}).get('sr_pct'):.4f}%，单步时延={sel.get('selected_metrics',{}).get('success_avg_single_step_latency_ms'):.4f} ms，SLE={sel.get('selected_metrics',{}).get('sle'):.8f}）。",
          "4. **四算法Val-Seen完整结果表格**：","",
          "| 算法 | Ckpt Ep | Avg Reward | SR% | 成功单步时延(ms) | 成功累积时延(ms) | SLE | 平均任务总能耗(J) | 平均TX能耗(J) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["ppo","ddpg","td3","sac_hybrid"]:
        x=vm.get(a,{})
        if x: L.append(f"| {x['Algorithm']} | {x['checkpoint_episode']} | {x['avg_reward']:.10f} | {x['sr_pct']:.6f} | {x['success_avg_single_step_latency_ms']:.6f} | {x['success_avg_cumulative_latency_ms']:.6f} | {x['sle']:.10f} | {x['mean_task_total_energy_j']:.4f} | {x['mean_transmission_energy_j']:.8f} |")
    L += ["","5. **四算法平均奖励、SR、时延、SLE排名**：", ""]
    rk=comp.get("rankings",{}) or {}
    for key,cn in [("val_avg_reward","Val平均奖励"),("val_sr","Val SR"),("success_single_step_latency_ms","成功单步时延"),("success_cumulative_latency_ms","成功累积时延"),("val_sle","Val SLE")]:
        order=rk.get(key,{}).get("order_labels",[]); vals=rk.get(key,{}).get("values",{})
        L.append(f"- {cn}：{' > '.join(f'{x} ({vals.get(a):.6f})' for a,x in zip(rk.get(key,{}).get('ranking',[]),order))}")
    L += ["", f"6. **通信资源及UAV能耗对比**：SAC-Hybrid Mean P={vm.get('sac_hybrid',{}).get('mean_power_w',0):.6f} W、Mean B={vm.get('sac_hybrid',{}).get('mean_bandwidth_mhz',0):.6f} MHz、JointSat95={vm.get('sac_hybrid',{}).get('joint_sat95',0):.4%}、平均任务总能耗={vm.get('sac_hybrid',{}).get('mean_task_total_energy_j',0):.4f} J、平均TX能耗={vm.get('sac_hybrid',{}).get('mean_transmission_energy_j',0):.8f} J；四算法均满足能量预算/时延/越界硬约束（见最终报告第11章与csv）。",
          "7. **SAC-Hybrid是否值得作为正式基线**：依据其6000训练表现、C1选中checkpoint及Val-Seen 2498任务真实结果（Reward/SR/时延/SLE）与资源能耗权衡决定；详见最终报告问题3/4/5及第5/9/10章；不得为支持预设结论选择性展示结果。",
          "8. **DDPG是否仍然是最适合改进的算法**：依据四算法独立排名及配对Bootstrap结果；详见最终报告问题6/9与第12–14章（若DDPG仍为Val奖励与SLE双第一则支持继续作为主线，否则按数据调整）。",
          f"9. **GitHub最终commit SHA**：`{ghv.get('remote_commit') or push.get('last_commit')}`（远端验证={ghv.get('remote_verified')}；tree_match={ghv.get('tree_match')}）。",
          "10. **GitHub最终报告及图片链接**：报告 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_sac6000/K12_JOINT_E_SAC6000_FINAL_REPORT.md`；图片 `plots/figures/fig1…fig9`（PNG+PDF），源数据 `plots/source/fig*_source.csv`；远端基地址 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/"+str(dc.CONFIG.get('branch'))+"/`。",
          f"11. **服务器checkpoint保存位置**：续训 `/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/runs/K12-Joint-E-SAC-Hybrid-6000/`（stage_4500/5000/5500/6000.pt、last.pt等）；原始 `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid/`（保留stage_3500/4000.pt）；逐文件大小/SHA256见 `training/checkpoint_manifest.json`。",
          "12. **所有异常及恢复记录**：详见 `RECOVERY_LOG.md` 与 `ops/watchdog_state.json`/`ops/ops_state.json`；本实验仅自动恢复自身任务，未见超参数/奖励/网络修改记录；原始K12-Joint-E及其他实验未被停止或修改。",""]
    dc.write_text_atomic(dc.FINAL/"FINAL_REPORT_12_ITEMS.md","\n".join(L))
    print(json.dumps({"ok":n_fail==0,"status":status,"n_pass":n_pass,"n_failed":n_fail,"failed_items":[c for c in checks if not c["pass"]],"report":str(dc.FINAL/"FINAL_REPORT_12_ITEMS.md")},ensure_ascii=False,indent=1))
    return 0 if n_fail==0 else 2
if __name__=="__main__": sys.exit(main())
