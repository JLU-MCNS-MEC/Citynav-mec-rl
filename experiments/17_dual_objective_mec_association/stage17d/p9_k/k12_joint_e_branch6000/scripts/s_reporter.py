#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 30-minute progress reporter (Beijing time, required template)."""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
REP=ROOT/"reports"; REP.mkdir(parents=True,exist_ok=True)
LATEST=REP/"PROGRESS_LATEST.md"; LOG=REP/"PROGRESS_LOG.md"; HB=REP/"reporter_heartbeat.json"
STATE_P=dc.OPS/"ops_state.json"; WATCH_P=dc.OPS/"watchdog_state.json"
ALGOS=["ddqn_branch","dqn_branch"]
LAB={"ddqn_branch":"DDQN-Branch","dqn_branch":"DQN-Branch"}
HIST={a:Path(dc.CONFIG["algorithms"][a]["run_dir"])/"history.jsonl" for a in ALGOS}

def load_last_rows(a,n=500):
    rows=[]
    try:
        with open(HIST[a],encoding="utf-8",errors="replace") as f:
            for ln in f:
                ln=ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
                if len(rows)>n: rows.pop(0)
    except Exception: pass
    return rows

def stats(rows):
    if not rows: return {}
    rew=[float(r.get("episode_reward",r.get("actual_episode_reward",float("nan")))) for r in rows]
    succ=[1.0 if r.get("success") else 0.0 for r in rows]
    lats=[float(r["avg_single_step_latency_ms"]) for r in rows if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    td=[float(r.get("td_error")) for r in rows if isinstance(r.get("td_error"),(int,float)) and math.isfinite(float(r.get("td_error")))]
    eps=[float(r.get("epsilon")) for r in rows if isinstance(r.get("epsilon"),(int,float))]
    return {"n":len(rows),"reward":float(np.nanmean(rew)),"sr":float(np.mean(succ)),
            "latency_ms":(float(np.mean(lats)) if lats else None),
            "td_error":(float(np.mean(td)) if td else None),"td_error_last":(td[-1] if td else None),
            "epsilon":(eps[-1] if eps else None)}

def speed_and_eta(a,rows,ep,start_ep,target=6000):
    sp=None; eta=None
    recent=rows[-100:]
    ce=[(int(r.get("episode",0)),float(r.get("cumulative_elapsed_sec"))) for r in recent if isinstance(r.get("cumulative_elapsed_sec"),(int,float))]
    if len(ce)>=2 and ce[-1][1]>ce[0][1] and ce[-1][0]>ce[0][0]:
        sp=float(ce[-1][0]-ce[0][0])/(float(ce[-1][1])-float(ce[0][1]))*60.0
    elif rows:
        et=[float(r.get("episode_time_sec")) for r in recent if isinstance(r.get("episode_time_sec"),(int,float)) and float(r.get("episode_time_sec"))>0]
        if et: sp=60.0/float(np.mean(et))
    if ep>=target: return sp,0.0
    if sp and sp>0 and ep>start_ep: eta=(target-ep)/sp
    return sp,eta

def fmt_eta(mins):
    if mins is None: return "未知（尚无有效速度）"
    if mins<=0: return "已完成"
    if mins<90: return f"{mins:.0f} 分钟"
    if mins<2880: return f"{mins/60:.2f} 小时"
    return f"{mins/1440:.2f} 天"

def task_labels_by_gpu():
    """Read-only map of known own/SAC6000/original-E jobs to GPU labels (never modifies other state)."""
    out={0:[],1:[],2:[]}
    st=dc.read_json(STATE_P,{}) or {}
    for j in (st.get("jobs") or {}).values():
        if j.get("status")=="running" and j.get("gpu") is not None:
            lbl=f"{LAB.get(j['algorithm'],j['algorithm'])} {j['kind']}"
            if j.get("episode") is not None: lbl+=f" ep{j['episode']}"
            out.setdefault(int(j["gpu"]),[]).append(lbl+" [本实验]")
    for path,tag in [("/data/citynav_mec/runs/p9_k/k12_joint_e_sac6000/ops/ops_state.json","SAC6000"),("/data/citynav_mec/runs/p9_k/k12_joint_e/ops/ops_state.json","E-original")]:
        try:
            x=dc.read_json(path,{}) or {}
            for j in (x.get("jobs") or {}).values():
                if j.get("status")=="running" and j.get("gpu") is not None:
                    lbl=f"{tag} {j.get('label',j.get('algorithm',''))} {j.get('kind','')}"
                    if j.get("episode") is not None: lbl+=f" ep{j['episode']}"
                    out.setdefault(int(j["gpu"]),[]).append(lbl)
        except Exception: pass
    return out

def build_report():
    now=datetime.now(dc.BJ).strftime("%Y-%m-%d %H:%M:%S")
    st=dc.read_json(STATE_P,{}) or {}; wd=dc.read_json(WATCH_P,{}) or {}
    jobs=st.get("jobs",{}) or {}; gpus=dc.get_gpu_snapshot() or []
    # algo state
    A={}
    for a in ALGOS:
        tr_jobs=[j for j in jobs.values() if j.get("algorithm")==a and j.get("kind")=="train"]
        tr=tr_jobs[0] if tr_jobs else {}
        rows=load_last_rows(a,500); last=rows[-1] if rows else {}
        ep=int(last.get("episode",tr.get("episode",0) or 0)) if last else int(tr.get("episode",0) or 0)
        start_ep=0 if a=="dqn_branch" else 4000
        new_ep=max(0,ep-start_ep) if ep else 0
        t100=stats(rows[-100:]); t500=stats(rows[-500:])
        sp,eta=speed_and_eta(a,rows,ep,start_ep,6000)
        status=tr.get("status","pending")
        if (Path(dc.CONFIG["algorithms"][a]["run_dir"])/"DONE").exists(): status="completed"
        A[a]={"job":tr,"status":status,"ep":ep,"new_ep":new_ep,"speed":sp,"eta":eta,"last100":t100,"last500":t500,
              "last_eps":(last.get("epsilon") if last else None),"last_td":(last.get("td_error") if last else None),
              "gpu":tr.get("gpu"),"pid":tr.get("pid")}
    # C1 stats
    dev_by={a:[j for j in jobs.values() if j.get("algorithm")==a and j.get("kind")=="dev300"] for a in ALGOS}
    dev_done={a:sum(1 for j in dev_by[a] if j.get("status")=="completed") for a in ALGOS}
    dev_tasks_done=0; dev_tasks_total_completed=0; rates=[]; etas=[]
    for a in ALGOS:
        for j in dev_by[a]:
            ct=int((j.get("progress") or {}).get("completed_tasks",0) or 0)
            if j.get("status")=="completed": ct=300
            dev_tasks_total_completed+=ct
            if j.get("status")=="completed": dev_tasks_done+=300
        rj=[j for j in dev_by[a] if j.get("status")=="running"]
        for j in rj:
            p=j.get("progress") or {}; ct=int(p.get("completed_tasks",0) or 0); rate=float(p.get("tasks_per_min",0) or 0)
            if rate>0: rates.append(rate); etas.append((300-ct)/rate)
    c1_eta=(min(etas) if etas else None)
    # Val stats
    val={}
    for a in ALGOS:
        vj=[j for j in jobs.values() if j.get("algorithm")==a and j.get("kind")=="val_seen"]
        j=vj[0] if vj else None
        if j is None: val[a]={"ct":0,"status":"pending","rate":None,"eta":None,"ep":None}
        else:
            ct=2498 if j.get("status")=="completed" else int((j.get("progress") or {}).get("completed_tasks",0) or 0)
            p=j.get("progress") or {}; rate=float(p.get("tasks_per_min",0) or 0) if j.get("status")=="running" else None
            val[a]={"ct":ct,"status":j.get("status"),"rate":rate,"eta":((2498-ct)/rate if (rate and rate>0 and ct<2498) else (0 if ct>=2498 else None)),"ep":j.get("episode")}
    # GPU section
    gl=task_labels_by_gpu()
    gpu_lines=[]
    for g in gpus:
        gi=int(g["index"]); tasks=gl.get(gi,[])
        gpu_lines.append(f"GPU{gi}：")
        gpu_lines.append(f"- 当前任务：{'; '.join(tasks) if tasks else '其他任务/空闲（无本实验或已知实验任务）'}")
        gpu_lines.append(f"- 显存使用/总显存：{g.get('memory_used_mib',0):.0f}/{g.get('memory_total_mib',0):.0f} MiB（剩余 {g.get('memory_free_mib',0):.0f} MiB）")
        gpu_lines.append(f"- GPU利用率：{g.get('utilization_pct',0):.0f}%")
    # overall
    total_new=min(2000,A["ddqn_branch"]["new_ep"])+min(6000,A["dqn_branch"]["new_ep"])
    # latest push
    push=dc.read_json(dc.OPS/"push_status.json",None) or {}
    push_txt=json.dumps({k:push.get(k) for k in ("last_stage","last_commit","remote_verified","time") if push.get(k) is not None},ensure_ascii=False) if push else "尚无推送"
    # anomalies
    alerts=wd.get("alerts",[]) or [] ; actions=wd.get("last_actions") or []
    try: rec_count=len([l for l in open(ROOT/"RECOVERY_LOG.md",encoding="utf-8").read().splitlines() if l.startswith("## ")])
    except Exception: rec_count=0
    anom=[]
    for a in ALGOS:
        for k in ("last500",):
            s=A[a][k]
            for key in ("reward","sr","latency_ms","td_error"):
                v=s.get(key)
                if v is not None and not math.isfinite(float(v)): anom.append(f"{a} {key} non-finite")
    if alerts: anom.extend([str(x)[:160] for x in alerts[-3:]])
    if not anom: anom=["无"]
    def algo_block(a,newflag):
        x=A[a]; l100=x["last100"]; l500=x["last500"]
        sp=(f"{x['speed']:.2f} ep/min" if x.get("speed") else "暂无")
        r100=(f"{l100['reward']:.6f}" if l100 else "暂无")
        r500=(f"{l500['reward']:.6f}" if l500 else "暂无")
        sr500=(f"{l500['sr']*100:.2f}%" if l500 else "暂无")
        lat500=(f"{l500['latency_ms']:.2f} ms" if l500 and l500.get("latency_ms") is not None else "暂无")
        eps=(f"{x['last_eps']:.6f}" if x.get("last_eps") is not None else "暂无")
        td500=(f"{l500['td_error']:.6f}" if l500 and l500.get("td_error") is not None else "暂无")
        tdl=(f"{x['last_td']:.6f}" if x.get("last_td") is not None else "暂无")
        out=[f"- 当前状态：{x['status']}",f"- 当前Episode/6000：{x['ep']}/6000"]
        if newflag: out.append(f"- 新增Episode/2000：{x['new_ep']}/2000")
        out += [f"- 训练速度：{sp}",f"- 最近100轮平均奖励：{r100}",f"- 最近500轮平均奖励：{r500}",
                f"- SR（最近500轮）：{sr500}",f"- 成功单步时延（最近500轮）：{lat500}",
                f"- Epsilon：{eps}",f"- TD error（最近500轮均值/最新）：{td500} / {tdl}",
                f"- 预计训练完成时间：{fmt_eta(x['eta'])}"]
        return out
    val_speed=", ".join(f"{LAB[a]}={val[a]['rate']:.2f} tasks/min" for a in ALGOS if val[a]["rate"]) or "暂无"
    val_eta=max([v["eta"] for v in val.values() if v["eta"] is not None], default=None)
    train_eta_vals=[A[a]["eta"] for a in ALGOS if A[a]["eta"] is not None]
    train_eta=max(train_eta_vals) if train_eta_vals else None
    lines=[f"【K12-Joint-E-Branch-6000进展】","",f"时间：{now}（北京时间）","",
           "一、GPU资源"]+gpu_lines+["",
           "二、DDQN-Branch"]+algo_block("ddqn_branch",True)+["",
           "三、DQN-Branch"]+algo_block("dqn_branch",False)+["",
           "四、C1筛选",
           f"- DDQN完成checkpoint数量/6：{dev_done['ddqn_branch']}/6",
           f"- DQN完成checkpoint数量/6：{dev_done['dqn_branch']}/6",
           f"- 当前完成任务数/3600：{dev_tasks_total_completed}/3600",
           f"- 预计完成时间：{fmt_eta(c1_eta) if etas else ('已全部完成' if dev_done['ddqn_branch']==6 and dev_done['dqn_branch']==6 else '未知/尚未开始')}","",
           "五、Val-Seen",
           f"- DDQN当前任务数/2498：{val['ddqn_branch']['ct']}/2498（状态 {val['ddqn_branch']['status']}）",
           f"- DQN当前任务数/2498：{val['dqn_branch']['ct']}/2498（状态 {val['dqn_branch']['status']}）",
           f"- 当前速度：{val_speed}",
           f"- 预计完成时间：{fmt_eta(val_eta)}","",
           "六、整体情况",
           f"- 新增训练总进度/8000：{total_new}/8000",
           f"- 异常及修正情况：{'；'.join(anom)}；RECOVERY_LOG事件条目={rec_count}",
           f"- GitHub最新推送状态：{push_txt}",
           f"- 下一阶段计划：{'等待/执行自动调度（DDQN优先，DQN有资源即启动）' if not st.get('pipeline_done') else '进入汇总分析/绘图/报告/Stage4推送'}",
           f"- 全部实验预计结束时间：{('训练剩余 ' + fmt_eta(train_eta) + ' + Dev300/Val-Seen后续（动态更新）') if not st.get('pipeline_done') else '主流程已完成，剩余汇总/推送'}",
           ""]
    return "\n".join(lines)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=1800.0); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    dc.ensure_dirs(); REP.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            txt=build_report(); dc.write_text_atomic(LATEST,txt)
            with open(LOG,"a",encoding="utf-8") as f: f.write("\n"+"="*72+"\n"+txt)
            dc.write_json_atomic(HB,{"time":dc.now_bjt(),"timestamp":time.time(),"pid":os.getpid()})
        except Exception as e:
            try:
                with open(REP/"reporter_errors.log","a",encoding="utf-8") as f: f.write(f"{dc.now_bjt()} {type(e).__name__}: {e}\n")
            except Exception: pass
        if args.once: break
        time.sleep(args.interval)
    return 0
if __name__=="__main__": sys.exit(main())
