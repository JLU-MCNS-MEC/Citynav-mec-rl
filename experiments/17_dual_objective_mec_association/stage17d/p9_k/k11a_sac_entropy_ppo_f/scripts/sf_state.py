#!/usr/bin/env python3
"""Progress/report generator for K11-A-SAC-Entropy-PPO-F (read-only except own monitor/progress files)."""
from __future__ import annotations
import argparse, gzip, json, math, os, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
CFG=sc.CONFIG
def rjsonl(p,limit=None):
    out=[]; p=Path(p)
    if not p.exists(): return out
    try:
        with open(p,encoding="utf-8",errors="replace") as f:
            for ln in f:
                ln=ln.strip()
                if ln:
                    try: out.append(json.loads(ln))
                    except Exception: pass
                if limit and len(out)>=limit: break
    except Exception: pass
    return out
def fnum(x):
    try:
        if x is None: return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None
def rew(r): return fnum(r.get("episode_reward",r.get("reward",r.get("actual_episode_reward"))))
def succ(r): return bool(r.get("success"))
def lat(r):
    if not succ(r): return None
    return fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms")))
def cum(r):
    if not succ(r): return None
    return fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms"))))
def win(rows,a,b):
    sub=[r for r in rows if a<=int(r.get("episode",0))<=b]; n=len(sub)
    if not n: return None
    rv=[rew(r) for r in sub if rew(r) is not None]
    sv=[succ(r) for r in sub]; lv=[lat(r) for r in sub if lat(r) is not None]; cv=[cum(r) for r in sub if cum(r) is not None]
    sr=sum(sv)/n; L=float(np.mean(lv)) if lv else None
    return {"n":n,"avg_reward":float(np.mean(rv)) if rv else None,"sr_pct":sr*100,"n_success":int(sum(sv)),
            "L_success_ms":L,"C_success_ms":float(np.mean(cv)) if cv else None,
            "SLE_train":(sr*(1.0-0.9*L/400.0)) if L is not None else None}
def roll_metrics(rows):
    n=len(rows)
    m100=win(rows,n-99,n) if n>=100 else win(rows,1,n)
    m200=win(rows,n-199,n) if n>=200 else win(rows,1,n)
    return m100,m200
def eta_from(rows,expected,meta):
    n=len(rows); rem=expected-n
    if rem<=0: return "已完成"
    ets=[fnum(r.get("episode_time_sec")) for r in rows[-100:] if fnum(r.get("episode_time_sec"))]
    if not ets or n==0: return "待实测"
    sec=float(np.mean(ets))
    if sec<=0: return "待实测"
    finish=time.time()+rem*sec
    return time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(finish))
def eval_summary(out_dir,expected):
    out=Path(out_dir); rows=rjsonl(out/"journal.jsonl"); n=len(rows)
    if n==0: return {"n":0,"expected":expected,"done":False}
    rv=[fnum(r.get("reward",r.get("actual_episode_reward"))) for r in rows]; rv=[x for x in rv if x is not None]
    sv=[bool(r.get("success")) for r in rows]; sr=sum(sv)/n
    Ls=[fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) for r in rows if r.get("success")]
    Ls=[x for x in Ls if x is not None]; Cs=[fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) for r in rows if r.get("success")]
    Cs=[x for x in Cs if x is not None]
    L=float(np.mean(Ls)) if Ls else None
    comp=sc.read_json(out/"complete.json",None)
    met=(comp or {}).get("metrics")
    return {"n":n,"expected":expected,"percent":n/expected*100 if expected else None,"done":bool((out/"DONE").exists() and comp and comp.get("audit_pass")),
            "avg_reward":(met or {}).get("avg_reward",float(np.mean(rv)) if rv else None),"sr_pct":((met or {}).get("sr_pct",sr*100)),
            "L_success_ms":(met or {}).get("success_avg_single_step_latency_ms",L),
            "C_success_ms":(met or {}).get("success_avg_cumulative_latency_ms",float(np.mean(Cs)) if Cs else None),
            "SLE":(met or {}).get("sle",(met or {}).get("swse")),"n_success":(int(sum(sv)) if not met else met.get("n_success"))}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--report",action="store_true"); ap.add_argument("--trigger",default="manual"); args=ap.parse_args()
    sc.ensure_dirs()
    ops=sc.read_json(sc.OPS/"state.json",{}) or {}; wd=sc.read_json(sc.OPS/"watchdog_state.json",{}) or {}; aut=sc.read_json(sc.OPS/"autopilot_state.json",{}) or {}
    snap=sc.gpu_snapshot(); tnow=time.time()
    jobs=ops.get("jobs",{}) or {}
    # histories
    hist_paths={"S1":Path(CFG["sac"]["tasks"][0]["run_dir"])/"history.jsonl","S2":Path(CFG["sac"]["tasks"][1]["run_dir"])/"history.jsonl","PF":Path(CFG["ppo_f"]["run_dir"])/"history.jsonl"}
    hist={k:rjsonl(p) for k,p in hist_paths.items()}
    prev=sc.read_json(Path("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/ops/state.json"),{}) or {}
    prev_rows={}
    for tid,out in [("D1","K11-A-DDQN-B64-LR5e5-6000"),("D2","K11-A-DDPG-B64-LR5e5-6000"),("D3","K11-A-DDQN-B64-LR1e3-6000"),("D4","K11-A-DDPG-B64-LR1e3-6000")]:
        p=Path("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs")/out/"history.jsonl"
        prev_rows[tid]=sc.count_lines(p)
    report_txt=[]; prog={"time":sc.now_bjt(),"epoch":time.time(),"trigger":args.trigger,"experiment":sc.EXP,"gpu":snap,"jobs":jobs,"histories":{}}
    L=[]
    L.append(f"【K11-A-SAC-Entropy-PPO-F 实验进展】\n北京时间：{sc.now_bjt()}；触发：{args.trigger}\n")
    L.append("一、GPU资源（快照 %s）"%snap.get("time"))
    for g in snap.get("gpus",[]):
        gi=int(g["index"]); own=[a for a in snap.get("apps",[]) if a.get("gpu_index")==gi and a.get("uid")==os.getuid() and str(sc.ROOT) in (a.get("cmdline") or "")]
        oth=[a for a in snap.get("apps",[]) if a.get("gpu_index")==gi and a.get("uid")!=os.getuid()]
        L.append(f"- GPU{gi}：利用率 {g.get('util_pct')}%；显存 {g.get('mem_used_mib')}/{g.get('mem_total_mib')} MiB（free {g.get('mem_free_mib')} MiB）；本实验: {[(a['pid'],a.get('process_name','').split('/')[-1],a.get('used_memory_mib')) for a in own] or '无'}；其他用户进程{len(oth)}个({round(sum(a.get('used_memory_mib') or 0 for a in oth))}MiB，未触碰)")
    L.append("\n二、新增三组训练进度")
    task_labels=[("S1","SAC-Entropy03","sac_entropy_03",4000,"eta=0.3"),("S2","SAC-Entropy07","sac_entropy_07",4000,"eta=0.7"),("PF","PPO-F","ppo_f",6000,"dual-value + asym clip")]
    prog_tasks={}
    for tid,label,key,exp_ep,desc in task_labels:
        rows=hist[tid]; n=len(rows); d=jobs.get(tid,{}) or {}; st=d.get("status","pending")
        m100,m200=roll_metrics(rows); last=rows[-1] if rows else {}
        eta=eta_from(rows,exp_ep,last) if n>0 else "待启动"
        line=f"{tid}（{label} / {desc}）：Episode {n}/{exp_ep}（{n/exp_ep*100:.2f}%）；状态={st}；pid={d.get('pid')}；GPU={d.get('gpu')}"
        if m100: line+=f"；Reward M100={m100['avg_reward']}；M200={m200['avg_reward'] if m200 else None}；SR M100={m100['sr_pct']}%；成功单步时延 M100={m100['L_success_ms']} ms；SLE_train M100={m100['SLE_train']}"
        if last:
            if tid in ("S1","S2"):
                line+=f"；sac_eta={last.get('sac_eta')}；alpha={last.get('sac_alpha')}；target_entropy={last.get('target_entropy')}；policy_entropy_mean_updates={last.get('actual_policy_entropy_mean_updates')}；temp_loss_mean={last.get('temperature_loss_mean')}；alpha_bound_hit_ratio={last.get('alpha_bound_hit_ratio')}；LR={last.get('learning_rate')}；Batch={last.get('batch_size')}"
            if tid=="PF":
                line+=f"；asym_clip_trigger={last.get('epu_mean_asym_clip_actual_trigger_frac',last.get('asym_clip_actual_trigger_frac'))}；typeI={last.get('epu_mean_typeI_frac',last.get('typeI_frac'))}；typeII={last.get('epu_mean_typeII_frac',last.get('typeII_frac'))}；grad_diff={last.get('epu_mean_policy_grad_diff_norm',last.get('policy_grad_diff_norm'))}；LR={last.get('learning_rate')}；rollout={last.get('rollout_buffer_size')}"
            if last.get("success"):
                line+=f"；last_SR={last.get('success')}；last_L={last.get('avg_single_step_latency_ms')}"
        line+=f"；速度={ (1.0/float(last.get('episode_time_sec'))*60.0 if last.get('episode_time_sec') else None) } ep/min；ETA={eta}"
        L.append("- "+line)
        prog_tasks[tid]={"label":label,"episode":n,"expected":exp_ep,"status":st,"pid":d.get("pid"),"gpu":d.get("gpu"),"M100":m100,"M200":m200,"eta":eta,"last_keys":{k:last.get(k) for k in ("sac_eta","sac_alpha","target_entropy","actual_policy_entropy_mean_updates","temperature_loss_mean","alpha_bound_hit_ratio","asym_clip_actual_trigger_frac","typeI_frac","typeII_frac","policy_grad_diff_norm","learning_rate","rollout_buffer_size") if last}}
    L.append("\n三、此前 D1–D4 任务进度（只读观察，未修改）")
    for tid in ["D1","D2","D3","D4"]:
        pd=(prev.get("tasks",{}) or {}).get(tid,{}) or {}
        L.append(f"- {tid}：status={pd.get('status')}；gpu={pd.get('gpu')}；rows={prev_rows[tid]}/6000")
    # TD3
    L.append("\n四、TD3 重新筛选与 Val-Seen 完整闭环进度")
    sel=sc.read_json(sc.ROOT/"td3_c1_late/TD3_C1_LATE_SELECTION.json",{}) or {}
    td3_ev=eval_summary(Path(sc.SERVER_ROOT)/"td3_c1_late"/"val_seen_2498_ep3500",2498)
    jd=jobs.get("TD3VAL",{}) or {}
    L.append(f"- 12项一致性核查：all_pass={ (sc.read_json(sc.AUDIT/'td3_checkpoint_consistency_audit.json',{}) or {}).get('checks') and all(v.get('pass') for v in (sc.read_json(sc.AUDIT/'td3_checkpoint_consistency_audit.json',{}) or {}).get('checks',{}).values()) }；选点={sel.get('selected_episode')}（C1_LATE_3500_6000，排除<=3000）；checkpoint={sel.get('selected_checkpoint')}")
    L.append(f"- 新 Val-Seen（2498条，独立于旧Ep1000）：{td3_ev['n']}/2498 ({td3_ev.get('percent',0):.2f}%)；状态={jd.get('status')}；GPU={jd.get('gpu')}；临时AvgReward={td3_ev.get('avg_reward')}；SR={td3_ev.get('sr_pct')}%；成功单步时延={td3_ev.get('L_success_ms')} ms；SLE={td3_ev.get('SLE')}")
    # SAC dev300 progress
    L.append("\n五、SAC checkpoint 诊断（Dev-300）进度")
    dev_summary={}
    for tid,key in [("S1","sac_entropy_03"),("S2","sac_entropy_07")]:
        parts=[]
        for ep in (3000,3500,4000):
            ev=eval_summary(Path(sc.SERVER_ROOT)/"eval"/f"{key}_dev300_ep{ep}",300)
            jid=f"SACDEV_{tid}_{ep}"; jj=jobs.get(jid,{}) or {}
            parts.append({"ep":ep,"n":ev["n"],"done":ev["done"],"avg_reward":ev.get("avg_reward"),"sr_pct":ev.get("sr_pct"),"L_success_ms":ev.get("L_success_ms"),"SLE":ev.get("SLE"),"status":jj.get("status")})
            L.append(f"- {tid} ep{ep}: {ev['n']}/300；status={jj.get('status')}；AvgReward={ev.get('avg_reward')}；SR={ev.get('sr_pct')}%；L={ev.get('L_success_ms')}；SLE={ev.get('SLE')}")
        dev_summary[tid]=parts
    # PPO-F evals
    L.append("\n六、PPO-F C1/Val-Seen 进度")
    ppo_f_eval_enabled=bool(CFG.get("ppo_f",{}).get("c1_val_seen_enabled",False))
    pfdev=[]
    if not ppo_f_eval_enabled:
        L.append("- **已按用户2026-12-28指令取消/不执行**：PPO-F 仅训练6000轮，不执行Dev-300 C1筛选、不执行Val-Seen/Val-Unseen/Test闭环测试；当前无C1/Val-Seen结果。")
    else:
        for ep in (3500,4000,4500,5000,5500,6000):
            ev=eval_summary(Path(sc.SERVER_ROOT)/"eval"/f"ppo_f_dev300_ep{ep}",300); jj=jobs.get(f"PFDEV_{ep}",{}) or {}
            pfdev.append({"ep":ep,"n":ev["n"],"done":ev["done"],"avg_reward":ev.get("avg_reward"),"sr_pct":ev.get("sr_pct"),"status":jj.get("status")})
            if ev["n"] or jj.get("status"): L.append(f"- PF ep{ep} Dev300: {ev['n']}/300；status={jj.get('status')}；AvgReward={ev.get('avg_reward')}；SR={ev.get('sr_pct')}%；L={ev.get('L_success_ms')}；SLE={ev.get('SLE')}")
        if not any(x["n"] for x in pfdev): L.append("- 尚未开始（等待 PPO-F 6000轮训练完成）")
    # GitHub
    ps=sc.read_json(sc.MONITOR/"git_push_status.json",{}) or sc.read_json(sc.OPS/"push_status.json",{}) or sc.read_json(sc.ROOT/"logs"/"git_push_status.json",{}) or {}
    L.append("\n七、GitHub 推送状态")
    L.append(f"- 本实验最后成功推送：stage={aut.get('last_push',{}).get('stage') if aut.get('last_push') else ps.get('last_stage')}；commit={aut.get('last_push',{}).get('commit') if aut.get('last_push') else ps.get('last_commit')}；remote_verified={aut.get('last_push',{}).get('remote_verified') if aut.get('last_push') else ps.get('remote_verified')}")
    L.append("\n八、自动化/异常")
    L.append(f"- ops: status={ops.get('status')} pid={ops.get('ops_pid')} updated={ops.get('updated_at')}；watchdog: {wd.get('time')} failed={wd.get('n_failed')}；autopilot: {aut.get('updated_at')} {aut.get('phase')} status={aut.get('status')} errors={len(aut.get('errors',[]))}")
    L.append("- 运行中 jobs: "+str([(jid,j.get('status'),j.get('gpu'),j.get('pid')) for jid,j in jobs.items() if j.get('status')=='running']))
    errs=[jid for jid,d in jobs.items() if d.get('last_error')]
    L.append("- 作业错误: "+str({jid:jobs[jid].get('last_error') for jid in errs}) if errs else "- 无作业级错误记录")
    prog.update({"tasks":prog_tasks,"previous_d1_d4":{tid:{"status":(prev.get('tasks',{}) or {}).get(tid,{}).get('status'),"rows":prev_rows[tid]} for tid in ("D1","D2","D3","D4")},
                 "td3_eval":td3_ev,"td3_selection":sel,"sac_dev300":dev_summary,"ppo_f_dev300":pfdev,
                 "push":{"last":aut.get("last_push") or ps.get("stages",{}).get(ps.get("last_stage"),{})},
                 "health":{"ops_status":ops.get("status"),"ops_updated":ops.get("updated_at"),"watchdog":wd.get("time"),"watchdog_failed":wd.get("n_failed"),"autopilot":aut.get("updated_at"),"autopilot_phase":aut.get("phase"),"autopilot_errors":len(aut.get("errors",[]))}})
    text="\n".join(L)+"\n"
    sc.write_text_atomic(sc.MONITOR/"latest.md",text)
    sc.write_text_atomic(sc.MONITOR/f"PROGRESS_{sc.now_bjt_compact()}.md",text)
    sc.write_json_atomic(sc.MONITOR/"report_state.json",{"time":sc.now_bjt(),"epoch":time.time(),"trigger":args.trigger,"report_path":str(sc.MONITOR/"latest.md")})
    sc.write_json_atomic(sc.MONITOR/"progress.json",prog); sc.write_json_atomic(sc.ROOT/"progress.json",prog)
    if args.report: print(text)
if __name__=="__main__": main()
