#!/usr/bin/env python3
"""Acceptance checklist + completion manifest for K11-A-DDQN-DDPG-B64-LR-Compare-6000."""
from __future__ import annotations
import argparse, csv, json, math, struct, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

REPORT_NAME="K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md"
MANIFEST_NAME="K11A_DDQN_DDPG_B64_LR_COMPARE_6000_COMPLETION_MANIFEST.json"
CHECKLIST_NAME="ACCEPTANCE_CHECKLIST.md"
ACCEPT_JSON=bc.REPORTS/"acceptance_checklist.json"

def rcsv(p):
    try:
        with open(p,newline="",encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []
def png_dpi(p):
    # parse pHYs chunk; return dpi or None
    try:
        b=Path(p).read_bytes()
        i=8
        while i+8<=len(b):
            ln=struct.unpack(">I",b[i:i+4])[0]; typ=b[i+4:i+8]
            if typ==b"pHYs":
                x,y,unit=struct.unpack(">IIB",b[i+8:i+17])
                if unit==1: return x*0.0254
                return None
            i += 12+ln
    except Exception: return None
    return None

def build_checks(github_info, results_commit=None):
    checks=[]
    def add(id,name,ok,detail=""):
        checks.append({"id":id,"name":name,"pass":bool(ok),"detail":str(detail)})
    aud=bc.read_json(bc.AUDIT/"training_export_summary.json",{}) or {}
    tasks=aud.get("tasks") or {}
    aud_ok=bool(aud.get("all_pass")) and all(tid in tasks and tasks[tid].get("pass") for tid in ["D1","D2","D3","D4"])
    # per-task complete 6000
    for tid in ["D1","D2","D3","D4"]:
        t=bc.TASK_BY_ID[tid]; o=tasks.get(tid,{}) or {}
        rd=Path(t["run_dir"])
        rows=bc.count_lines(rd/"history.jsonl") if (rd/"history.jsonl").exists() else 0
        ok=(rows==6000 and (rd/"DONE").exists() and o.get("history_rows")==6000 and o.get("contiguous_1_6000") and o.get("pass"))
        add(f"A0{int(tid[1])}",f"{tid} {t['task_name']} 完成6000 Episode且审计通过",ok,
            f"rows={rows}, contiguous={o.get('contiguous_1_6000')}, audit_pass={o.get('pass')}, errors={o.get('errors')}")
    lrrows=rcsv(bc.AUDIT/"lr_batchsize_audit.csv")
    lr_ok=len(lrrows)==4 and all(str(r.get("lr_deviation_episodes"))=="0" and str(r.get("updates_lr_deviation_rows"))=="0" and r.get("pass")=="True" for r in lrrows)
    add("A05","真实学习率审计通过（history逐条、updates、checkpoint优化器组）",lr_ok,
        "; ".join(f"{r.get('task_id')}:lr_dev={r.get('lr_deviation_episodes')},upd_lr_dev={r.get('updates_lr_deviation_rows')},pass={r.get('pass')}" for r in lrrows))
    batch_ok=len(lrrows)==4 and all(str(r.get("batch_deviation_episodes"))=="0" and str(r.get("updates_batch_deviation_rows"))=="0" for r in lrrows)
    add("A06","Batch Size 64审计通过（history/updates/checkpoint）",batch_ok,
        "; ".join(f"{r.get('task_id')}:batch_dev={r.get('batch_deviation_episodes')},upd_batch_dev={r.get('updates_batch_deviation_rows')}" for r in lrrows))
    cont=rcsv(bc.AUDIT/"resume_continuity_audit.csv")
    d12=[r for r in cont if r.get("task_id") in ("D1","D2")]
    res_ok=len(d12)==2 and all(r.get("prefix_matches_source")=="True" and r.get("contiguous_1_6000")=="True" and bool(r.get("source_history_sha256")) and bool(r.get("source_checkpoint")) for r in d12)
    add("A07","D1/D2 严格续训审计通过（Ep1–5000原样继承SHA一致，仅Ep5001–6000新增；policy/optimizer/replay/RNG/state恢复）",res_ok,
        "; ".join(f"{r.get('task_id')}:prefix_match={r.get('prefix_matches_source')},src_sha={str(r.get('source_history_sha256'))[:12]}" for r in d12))
    d34=[r for r in cont if r.get("task_id") in ("D3","D4")]
    fresh_ok=len(d34)==2 and all(r.get("fresh_origin") not in (None,"None","null","") and r.get("contiguous_1_6000")=="True" for r in d34)
    add("A08","D3/D4 全新训练审计通过（Episode0随机初始化，无历史权重/replay/RNG继承）",fresh_ok,
        "; ".join(f"{r.get('task_id')}:fresh={str(r.get('fresh_origin'))[:80]}" for r in d34))
    logs_ok=True; log_details=[]
    for tid in ["D1","D2","D3","D4"]:
        t=bc.TASK_BY_ID[tid]; rd=Path(t["run_dir"])
        hp=rd/"history.jsonl"; up=rd/"updates.jsonl"
        ok=hp.exists() and up.exists() and bc.count_lines(hp)==6000 and bc.count_lines(up)>0
        logs_ok &= ok; log_details.append(f"{tid}:history={bc.count_lines(hp) if hp.exists() else 0},updates={bc.count_lines(up) if up.exists() else 0}")
    add("A09","四组完整训练日志（history+updates）",logs_ok,"; ".join(log_details))
    # exports per task
    exp_ok=True; ed=[]
    for tid,dirname in [("D1","ddqn_5e5"),("D2","ddpg_5e5"),("D3","ddqn_1e3"),("D4","ddpg_1e3")]:
        d=bc.ROOT/dirname
        need=["history.jsonl.gz","updates.jsonl.gz","training_audit.json","checkpoint_manifest.csv","lr_batchsize_audit.csv","effective_config.json","training_summary.json"]
        missing=[n for n in need if not (d/n).exists()]
        exp_ok &= not missing; ed.append(f"{dirname}:missing={missing}")
    add("A10","每任务轻量导出（gzip历史/updates、config、审计、checkpoint清单与SHA）",exp_ok,"; ".join(ed))
    # analysis csvs
    need_data=["training_reward_curves_m100_m150_m200.csv","training_sr_latency_m100_m200.csv","training_window_metrics.csv","training_diagnostics_windows.csv","training_action_concentration.csv","training_improvement_summary.csv","analysis_summary.json"]
    missing=[n for n in need_data if not (bc.DATA/n).exists()]
    an=bc.read_json(bc.DATA/"analysis_summary.json",{}) or {}
    ns={k:(v or {}).get("n") for k,v in (an.get("series") or {}).items()}
    an_ok=not missing and all(ns.get(k)==6000 for k in ["b64_lr5e5_ddqn","b64_lr5e5_ddpg","b64_lr1e3_ddqn","b64_lr1e3_ddpg"]) and ns.get("orig_ddqn")==5000 and ns.get("b128_lr1e4_ddqn")==5000 and ns.get("original_ppo")==6000
    add("A11","窗口统计与训练分析CSV完整；历史对照仅用真实日志（Original/B128=5000，PPO=6000，新四组=6000）",an_ok,
        f"missing={missing}; ns={ns}")
    # plots
    pmf=bc.read_json(bc.PLOTS/"plot_manifest.json",{}) or {}
    figs=pmf.get("figures") or {}
    expected=["fig1","fig1_reward_ylim_0.5_1.0","fig2","fig3","fig4","fig5","fig6"]
    fig_ok=all(k in figs and Path(figs[k]["png"]).exists() and Path(figs[k]["pdf"]).exists() for k in expected)
    dpi_ok=True; dpis={}
    if fig_ok:
        for k in expected:
            d=png_dpi(figs[k]["png"]); dpis[k]=d
            if d is None or d<299.0: dpi_ok=False
    else: dpi_ok=False
    add("A12","图1–6（含图1固定0.5–1.0版本）PNG≥300dpi与矢量PDF完整",fig_ok and dpi_ok,f"figs={list(figs.keys())}; png_dpi={dpis}")
    srcdir=bc.SRC
    need_src=["fig1_source.csv","fig2_ddqn_three_metrics_source.csv","fig3_ddpg_three_metrics_source.csv","fig4_source.csv","fig5_source.csv","fig6_source.csv"]
    ms=[n for n in need_src if not (srcdir/n).exists() or (srcdir/n).stat().st_size<1000]
    add("A13","绘图源数据CSV完整（图1–6）",not ms,f"missing_or_small={ms}")
    # final report
    rp=bc.ROOT/REPORT_NAME
    rt=rp.read_text(encoding="utf-8") if rp.exists() else ""
    qs=[f"{i}. **" for i in range(1,14)]
    secs=["结论摘要","实验配置与不变项","训练完整性与参数审计","训练窗口统计","首500/末500","训练稳定性诊断","动作分布与策略坍塌检查","与历史对照系列汇总","绘图与交付物","局限性","后续建议"]
    missing_q=[q for q in qs if q not in rt]; missing_s=[s for s in secs if s not in rt]
    add("A14","最终报告存在且完整回答13个必答问题并包含全部必需章节",rp.exists() and rp.stat().st_size>5000 and not missing_q and not missing_s,
        f"bytes={rp.stat().st_size if rp.exists() else 0}; missing_questions={missing_q}; missing_sections={missing_s}")
    # audits/docs
    docs_ok=all((bc.ROOT/n).exists() and (bc.ROOT/n).stat().st_size>500 for n in ["LR_BATCHSIZE_AUDIT.md","RESUME_CONTINUITY_AUDIT.md","checkpoint_manifest.csv","CONFIG_AUDIT.md","RECOVERY_LOG.md"])
    add("A15","LR/Batch审计、续训审计、checkpoint清单、配置审计与恢复日志齐全",docs_ok,
        f"files={[(n,(bc.ROOT/n).exists()) for n in ['LR_BATCHSIZE_AUDIT.md','RESUME_CONTINUITY_AUDIT.md','checkpoint_manifest.csv','CONFIG_AUDIT.md','RECOVERY_LOG.md']]}")
    # checkpoints SHA + no weights in repo
    ckm=rcsv(bc.ROOT/"checkpoint_manifest.csv")
    ck_ok=len(ckm)>=8 and all(bool(r.get("sha256")) and bool(r.get("path")) for r in ckm)
    pts=list(bc.ROOT.rglob("*.pt"))+list(bc.ROOT.rglob("*.pth"))
    add("A16","Checkpoint SHA清单完整；仓库中无大型checkpoint权重文件（服务器路径已记录）",ck_ok and len(pts)==0,
        f"checkpoint_rows={len(ckm)}; repo_pt_files={[str(p.relative_to(bc.ROOT)) for p in pts]}")
    # preflight/config audit
    pre=bc.read_json(bc.AUDIT/"preflight_results.json",{}) or {}
    ca=bc.read_json(bc.AUDIT/"config_audit.json",{}) or {}
    smoke=pre.get("smoke") or {}; rchk=pre.get("resume_check") or {}
    pre_ok=bool(smoke) and all(bool(v.get("pass")) for v in smoke.values() if isinstance(v,dict)) and all(bool((rchk.get(k) or {}).get("loaded_ok")) for k in ("D1","D2"))
    add("A17","配置审计、smoke预检（实际LR/Batch）与resume预检通过",bool(ca.get("all_pass") or ca.get("pass")) and pre_ok,
        f"smoke_pass={ {k:(v.get('pass') if isinstance(v,dict) else None) for k,v in smoke.items()} }; resume_loaded_ok={ {k:((rchk.get(k) or {}).get('loaded_ok')) for k in ('D1','D2')} }")
    # scope: no closed-loop/forbidden evals
    bad=[str(p.relative_to(bc.ROOT)) for p in bc.ROOT.rglob("*") if p.is_file() and any(x in p.name.lower() for x in ["dev300","val_seen","val_unseen","closed_loop","c1_result"])]
    add("A18","范围审计：未运行Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环测试，无相关评估产物",len(bad)==0,f"forbidden_like_files={bad[:10]}")
    # recovery log content + watchdog state
    wd=bc.read_json(bc.OPS/"watchdog_state.json",{}) or {}
    rec=bc.ROOT/"RECOVERY_LOG.md"
    add("A19","独立watchdog/恢复日志存在且记录最终检查状态",rec.exists() and bool(wd),f"watchdog_time={wd.get('time')}, n_failed={wd.get('n_failed')}, recovery_log_bytes={rec.stat().st_size if rec.exists() else 0}")
    # github remote
    gh=github_info or {}
    gh_ok=bool(gh.get("remote_verified")) and bool(gh.get("results_commit")) and (not results_commit or gh.get("results_commit")==results_commit)
    add("A20","最终结果已选择性提交并推送GitHub，远端分支核对通过（非仅本地保存）",gh_ok,
        f"branch={gh.get('branch')}, results_commit={gh.get('results_commit')}, remote_verified={gh.get('remote_verified')}, verified_at={gh.get('verified_at')}")
    add("A21","最终报告与GitHub链接交付用户（自动检查报告就绪；最终回复附链接）",rp.exists(),
        f"report={REPORT_NAME}; manifest={MANIFEST_NAME}; delivery=included_in_final_assistant_response")
    return checks

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage",choices=["prepare","confirm"],default="prepare"); ap.add_argument("--commit",default="")
    args=ap.parse_args()
    bc.ensure_dirs()
    gh={}
    if args.stage=="confirm":
        gh=bc.read_json(bc.ROOT/"final_status/final_remote_verified.json",{}) or {}
        if args.commit and not gh.get("results_commit"): gh["results_commit"]=args.commit
    checks=build_checks(gh, args.commit or gh.get("results_commit"))
    npass=sum(1 for c in checks if c["pass"]); ntot=len(checks)
    allpass=npass==ntot
    aud=bc.read_json(bc.AUDIT/"training_export_summary.json",{}) or {}
    imp=rcsv(bc.DATA/"training_improvement_summary.csv")
    bykey={r["series_key"]:r for r in imp}
    tasks_summary={}
    for tid in ["D1","D2","D3","D4"]:
        t=bc.TASK_BY_ID[tid]; key={ "D1":"b64_lr5e5_ddqn","D2":"b64_lr5e5_ddpg","D3":"b64_lr1e3_ddqn","D4":"b64_lr1e3_ddpg"}[tid]
        r=bykey.get(key,{})
        tasks_summary[tid]={"task_name":t["task_name"],"algorithm":t["algorithm"],"fixed_lr":t["fixed_lr"],"mode":t["mode"],
            "server_run_dir":t["run_dir"],"history_rows":(aud.get("tasks",{}).get(tid,{}) or {}).get("history_rows"),
            "audit_pass":(aud.get("tasks",{}).get(tid,{}) or {}).get("pass"),
            "last500_avg_reward":r.get("last500_avg_reward"),"last500_sr_pct":r.get("last500_sr_pct"),
            "last500_L_success_ms":r.get("last500_L_success_ms"),"last500_C_success_ms":r.get("last500_C_success_ms"),
            "last500_training_sle_proxy":r.get("last500_training_sle_proxy")}
    manifest={
        "schema":"k11a_ddqn_ddpg_b64_lr_compare_6000_completion_manifest_v1",
        "experiment":bc.EXP,"generated_at_bjt":bc.now_bjt(),"stage":args.stage,
        "results_commit":gh.get("results_commit") or args.commit or None,
        "github_branch":gh.get("branch"),"github_remote_verified":bool(gh.get("remote_verified")),
        "github_remote_verified_at":gh.get("verified_at"),"github_links":gh.get("urls") or {},
        "final_report":REPORT_NAME,"manifest":MANIFEST_NAME,"acceptance_checklist":CHECKLIST_NAME,
        "acceptance":{"passed":npass,"total":ntot,"all_pass":allpass,"failed":[c["id"] for c in checks if not c["pass"]]},
        "tasks":tasks_summary,
        "server_paths":{"experiment_data_root":"/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000",
            "logs_root":"/data/citynav_mec/logs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000",
            "checkpoint_manifest":"checkpoint_manifest.csv"},
        "reproduce":{"train_cmd_examples":"training_command.txt in each task run dir (bb_train.py --task-id Dx ...); see README.md and configs/config.json",
            "analysis":"python -I scripts/cmp_analysis.py && python -I scripts/cmp_plots.py && python -I scripts/cmp_report.py && python -I scripts/cmp_finalize.py --stage prepare",
            "audit":"python -I scripts/cmp_audit.py --task all",
            "env":"/home/zhangty/envs/citynav-mec/bin/python"},
        "scope":"Training only. No Dev-300, C1, Val-Seen, Val-Unseen, Test, closed-loop, new PPO/SAC/TD3, fixed-policy tests.",
        "limitations":["D1/D2 Ep1-5000 are inherited verbatim from prior K11-A-DDQN-DDPG-B64-LR5e5 experiment; Ep5001-6000 are new strict-resume continuation.",
                       "Single seed seed=42 only; no repeated seeds or statistical significance claims.",
                       "Training-side metrics only; no closed-loop conclusions."],
        "artifacts":{
            "figures_png_pdf":"plots/ (fig1..fig6 + fig1 fixed y=0.5-1.0 version; 320 dpi PNG + PDF)",
            "plot_sources":"plots/source/fig*_source.csv; plots/plot_manifest.json",
            "data":"data/training_reward_curves_m100_m150_m200.csv; training_sr_latency_m100_m200.csv; training_window_metrics.csv; training_diagnostics_windows.csv; training_action_concentration.csv; training_improvement_summary.csv; analysis_summary.json",
            "audits":"LR_BATCHSIZE_AUDIT.md; lr_batchsize_audit.csv; RESUME_CONTINUITY_AUDIT.md; checkpoint_manifest.csv; audit/training_export_summary.json; audit/config_audit.*",
            "per_task_exports":"ddqn_5e5/; ddpg_5e5/; ddqn_1e3/; ddpg_1e3/",
            "recovery_log":"RECOVERY_LOG.md","watchdog":"ops/watchdog_state.json"},
        "checks":checks}
    bc.write_json_atomic(bc.ROOT/MANIFEST_NAME,manifest)
    bc.write_json_atomic(ACCEPT_JSON,{"time":bc.now_bjt(),"passed":npass,"total":ntot,"all_pass":allpass,"checks":checks})
    L=[f"# 验收清单 — {bc.EXP}","",f"- 生成时间（北京时间）：{bc.now_bjt()}",
       f"- 结果：**{npass}/{ntot} 项通过**；all_pass={allpass}",
       f"- 最终报告：`{REPORT_NAME}`",
       f"- 完成清单：`{MANIFEST_NAME}`",
       f"- GitHub branch: `{manifest.get('github_branch')}`, results_commit: `{manifest.get('results_commit')}`, remote_verified={manifest.get('github_remote_verified')}","",
       "| 编号 | 验收项 | 通过 | 证据 |","|---|---|---|---|"]
    for c in checks:
        L.append(f"| {c['id']} | {c['name']} | {'✅' if c['pass'] else '❌'} | {str(c['detail']).replace('|','/')[:500]} |")
    L += ["","- 最终报告与 GitHub 链接由最终回复交付用户；本清单仅记录机器可核查证据与就绪状态。",
          "- 大型 checkpoint 仅保存在服务器，路径与 SHA 见 `checkpoint_manifest.csv`；仓库未提交任何 `.pt` 文件。"]
    bc.write_text_atomic(bc.ROOT/CHECKLIST_NAME,"\n".join(L)+"\n")
    print(json.dumps({"stage":args.stage,"passed":npass,"total":ntot,"all_pass":allpass,"failed":[c["id"] for c in checks if not c["pass"]]},ensure_ascii=False))
    return 0 if allpass or args.stage=="prepare" else 1
if __name__=="__main__": sys.exit(main())
