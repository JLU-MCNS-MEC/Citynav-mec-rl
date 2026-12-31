#!/usr/bin/env python3
"""K12-Joint-D progress reporter every 30 min (plus on-demand --once)."""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc
OPS_DIR=dc.SERVER_ROOT/"ops"; STATE_PATH=OPS_DIR/"ops_state.json"; DONE_P=OPS_DIR/"PIPELINE_DONE.json"
ARCH=dc.REPORTS/"progress"; ARCH.mkdir(parents=True,exist_ok=True)
def f4(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.4f}"
    except Exception: return "—"
def f2(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.2f}"
    except Exception: return "—"
def pct(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v)*100:.2f}%"
    except Exception: return "—"
def worker_tail_metrics(job):
    rows=dc.read_journal(Path(job["out_dir"])/"journal.jsonl") if (Path(job["out_dir"])/"journal.jsonl").exists() else []
    if not rows: return None
    try: m=dc.compute_metrics(rows)
    except Exception: return {"n":len(rows)}
    m["n"]=len(rows); return m
def job_rows(job):
    jp=Path(job["out_dir"])/"journal.jsonl"
    if not jp.exists(): return []
    try: return dc.read_journal(jp)
    except Exception: return []
def recent_rate(jobs,window_s=900,start_epoch=None):
    now=time.time(); n=0; tsmin=None
    for j in jobs:
        rows=job_rows(j)
        for r in rows:
            t=r.get("timestamp")
            if isinstance(t,(int,float)) and now-float(t)<=window_s:
                n+=1; tsmin=t if tsmin is None else min(tsmin,t)
    if n==0: return 0.0
    base=start_epoch if start_epoch is not None else tsmin
    eff=min(window_s,max(now-float(base),60.0))
    return n/max(eff/60.0,1e-9)
def make_report():
    st=dc.read_json(STATE_PATH,{}) or {}
    ops_start_epoch=None
    try:
        from datetime import datetime
        if st.get("started"): ops_start_epoch=datetime.strptime(st["started"],"%Y-%m-%d %H:%M:%S").replace(tzinfo=dc.BJ).timestamp()
    except Exception: ops_start_epoch=None
    jobs=st.get("jobs",{}) or {}; now=dc.now_bjt(); sel=st.get("selected",{}) or {}
    prog=st.get("progress",{}) or {}
    dev_done=[j for j in jobs.values() if j["kind"]=="dev300" and j.get("status")=="completed"]
    val_jobs=[j for j in jobs.values() if j["kind"]=="val_seen"]
    val_done=[j for j in val_jobs if j.get("status")=="completed"]
    def jdone_tasks(j):
        if j.get("status")=="completed": return int(j["n_tasks"])
        s=dc.read_json(Path(j["out_dir"])/"state.json",{}) or {}
        return int(s.get("completed_tasks",0))
    dev_tasks=sum(jdone_tasks(j) for j in jobs.values() if j["kind"]=="dev300")
    val_tasks=sum(jdone_tasks(j) for j in jobs.values() if j["kind"]=="val_seen")
    total_tasks=dev_tasks+val_tasks; total_all=12894
    phase="completed" if (len(dev_done)==18 and len(val_done)==3) else ("Val-Seen full closed-loop running" if any(j["status"]=="running" for j in val_jobs) and len(dev_done)>=6 else ("Val-Seen started + Dev-300 remaining" if val_jobs and len(dev_done)<18 else "Dev-300 C1 checkpoint screening"))
    lines=["# K12-Joint-D 进度汇报","",f"- 北京时间: {now}",f"- 总体完成比例: {total_tasks}/{total_all} = {100.0*total_tasks/total_all:.2f}%（Dev-300完成 {dev_tasks}/5400，Val-Seen完成 {val_tasks}/7494）",f"- 当前实验阶段: {phase}"]
    per_algo={}
    for a in dc.ALGOS:
        aj=[j for j in jobs.values() if j["kind"]=="dev300" and j["algorithm"]==a]
        done=[j for j in aj if j["status"]=="completed"]; run=[j for j in aj if j["status"]=="running"]
        pend=[j for j in aj if j["status"]=="pending"]
        vj=[j for j in val_jobs if j["algorithm"]==a]
        cur=[]
        for j in run: cur.append(f"dev ep{j['episode']} {jdone_tasks(j)}/300(gpu{j.get('gpu')})")
        for j in vj:
            if j["status"]=="running": cur.append(f"VAL ep{j['episode']} {jdone_tasks(j)}/2498(gpu{j.get('gpu')})")
        # available metrics
        avail=[]
        if sel.get(a):
            avail.append(f"C1选中 ep{sel[a]['selected_episode']}: Dev-C1={f4(sel[a].get('dev300_c1_score'))}, SR={f4(sel[a].get('sr'))}, L={f2(sel[a].get('latency'))}ms, SLE={f4(sel[a].get('sle'))}")
        if vj:
            for j in vj:
                if j["status"]=="completed":
                    comp=dc.read_json(Path(j["out_dir"])/"complete.json",{}) or {}; m=comp.get("metrics",{})
                    avail.append(f"Val-Seen完成 ep{j['episode']}: Reward={f4(m.get('avg_reward'))}, SR={f4(m.get('sr'))}, L={f2(m.get('success_avg_single_step_latency_ms'))}ms, SLE={f4(m.get('sle'))}")
                elif j["status"]=="running":
                    m=worker_tail_metrics(j) or {}
                    avail.append(f"Val-Seen进行中 ep{j['episode']} {m.get('n',0)}/2498: Reward={f4(m.get('avg_reward'))}, SR={f4(m.get('sr'))}, L={f2(m.get('success_avg_single_step_latency_ms'))}ms, SLE={f4(m.get('sle'))}")
        if not avail and done:
            # best completed dev candidate by C1
            ds=[]
            for j in done:
                comp=dc.read_json(Path(j["out_dir"])/"complete.json",{}) or {}; m=comp.get("metrics",{})
                ds.append((m.get("avg_reward",-9),m,j["episode"]))
            ds.sort(reverse=True)
            if ds:
                m=ds[0][1]; avail.append(f"当前最佳 Dev ep{ds[0][2]}: Reward={f4(m.get('avg_reward'))}, SR={f4(m.get('sr'))}, L={f2(m.get('success_avg_single_step_latency_ms'))}ms, SLE={f4(m.get('sle'))}")
        rate=recent_rate(run+vj,start_epoch=ops_start_epoch)
        per_algo[a]={"dev_completed":len(done),"running":cur,"pending":len(pend),"val_jobs":vj,"available":avail,"recent_rate_tasks_min":rate}
        lines.append(f"\n## {dc.LABELS[a]}")
        lines.append(f"- Dev-300 已完成checkpoint: {len(done)}/6；当前任务: {', '.join(cur) if cur else '无运行中任务'}；待运行Dev-300: {len(pend)}")
        lines.append(f"- Val-Seen状态: "+", ".join(f"ep{j['episode']} {j['status']} {jdone_tasks(j)}/2498" for j in vj) if vj else "- Val-Seen状态: 尚未启动（等待该算法6个Dev-300 checkpoint完成并完成C1选择）")
        lines.append(f"- 当前可用指标: {'; '.join(avail) if avail else '尚无完成结果'}")
        lines.append(f"- 近15分钟吞吐: {rate:.2f} tasks/min")
    # GPU/CPU/disk
    gpus=dc.get_gpu_snapshot(); running=[j for j in jobs.values() if j.get("status")=="running"]
    own_by_gpu=defaultdict(list)
    for j in running: own_by_gpu[j.get("gpu")].append(j["job_id"])
    lines += ["\n## GPU / 系统状态",""]
    for g in gpus:
        gi=int(g["index"]); own=own_by_gpu.get(gi,[])
        lines.append(f"- GPU {gi} {g['name']}: 利用率 {g['utilization_pct']:.0f}%, 显存 {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB (free {g['memory_free_mib']:.0f}), 温度 {g['temperature_c']:.0f}C; 本实验任务: {own if own else '无'}")
    try:
        mem={}
        for ln in open('/proc/meminfo'):
            if ':' in ln: k,v=ln.split(':',1); mem[k]=v.strip()
        dup=shutil.disk_usage(str(dc.SERVER_ROOT)) if dc.SERVER_ROOT.exists() else shutil.disk_usage('/data')
        lines += [f"- CPU load average: {os.getloadavg()} (cores={os.cpu_count()})",f"- 内存: {mem.get('MemAvailable','?')} available / {mem.get('MemTotal','?')} total; /data 磁盘: {dup.used/1e12:.2f}TB used / {dup.total/1e12:.2f}TB ({100*dup.used/dup.total:.1f}%), free {dup.free/1e9:.1f}GB"]
    except Exception as e: lines.append(f"- 系统状态读取异常: {e}")
    # overall throughput & ETA
    all_running=running
    rate_all=recent_rate(all_running,start_epoch=ops_start_epoch)
    rem_total=max(0,total_all-total_tasks)
    eta_total=(rem_total/rate_all) if rate_all>0 else None
    eta_str=(datetime.now(dc.BJ)+timedelta(minutes=eta_total)).strftime("%Y-%m-%d %H:%M:%S") if eta_total is not None else "待有吞吐后动态估计"
    lines.append(f"\n- 当前总吞吐: {rate_all:.2f} tasks/min（基于近15分钟实际完成任务）")
    lines.append(f"- 整体剩余任务: {rem_total}; 预计整体完成时间(动态): {eta_str}")
    # per-algo ETA
    for a in dc.ALGOS:
        aj=[j for j in jobs.values() if j["kind"]=="dev300" and j["algorithm"]==a]
        remaining_dev=sum((300-jdone_tasks(j)) for j in aj if j["status"]!="completed")
        vjs=[j for j in val_jobs if j["algorithm"]==a]
        remaining_val=sum((2498-jdone_tasks(j)) for j in vjs if j["status"]!="completed")
        if not vjs and len([j for j in aj if j["status"]=="completed"])<6:
            remaining_val=2498  # not started; lower bound after selection
        rate_a=recent_rate([j for j in running if j["algorithm"]==a],start_epoch=ops_start_epoch)
        rem_a=remaining_dev+remaining_val
        eta_a=(datetime.now(dc.BJ)+timedelta(minutes=rem_a/rate_a)).strftime("%Y-%m-%d %H:%M:%S") if rate_a>0 and rem_a>0 else ("已完成" if rem_a==0 else "待有吞吐后动态估计")
        lines.append(f"- {dc.LABELS[a]} 预计剩余任务 {rem_a}（Dev {remaining_dev} + Val {remaining_val if vjs else '待选checkpoint后2498'}），近15min吞吐 {rate_a:.2f}/min，预计完成时间(动态): {eta_a}")
    # selected
    lines += ["\n## 已确定 C1 最佳 checkpoint",""]
    if sel:
        for a in dc.ALGOS:
            if sel.get(a):
                s=sel[a]; lines.append(f"- {dc.LABELS[a]}: Ep{s['selected_episode']} (Dev-300 C1 score={f4(s.get('dev300_c1_score'))}, SR={f4(s.get('sr'))}, L={f2(s.get('latency'))}ms, SHA `{s.get('selected_checkpoint_sha256')}`)")
    else: lines.append("- 尚无算法完成全部6个候选筛选")
    # exceptions & github
    ev=[e for e in (st.get("events") or []) if any(k in str(e.get("msg","")) for k in ["RESTART","FAILED","ERROR","SELECTED","COMPLETED"])]
    lines += ["\n## 异常、自动恢复及GitHub推送",""]
    lines.append("- 近期事件: "+("; ".join(f"{e['time']} {e['msg']}" for e in ev[-8:]) if ev else "无异常事件"))
    rl=dc.ROOT/"RECOVERY_LOG.md"
    if rl.exists(): lines.append("- RECOVERY_LOG.md 已记录恢复操作（见文件）")
    ps=dc.ROOT/"logs"/"git_push_status.json"; push=dc.read_json(ps,{}) or {}
    stages=push.get("stages",{}) or {}
    lines.append("- 已完成GitHub推送阶段: "+(", ".join(f"{k} ({v.get('commit','')[:8]} verified={v.get('remote_verified')})" for k,v in stages.items()) if stages else "尚未推送/本地暂无记录"))
    txt="\n".join(lines)+"\n"
    dc.write_text_atomic(dc.REPORTS/"PROGRESS_LATEST.md",txt)
    p=ARCH/f"PROGRESS_{dc.now_bjt_compact()}.md"; dc.write_text_atomic(p,txt)
    dc.write_json_atomic(dc.DATA/"progress.json",{"time":now,"dev300_tasks":dev_tasks,"val_seen_tasks":val_tasks,"total_tasks":total_tasks,"total_tasks_all":total_all,"pct":100.0*total_tasks/total_all,"dev300_completed_jobs":len(dev_done),"val_seen_completed_jobs":len(val_done),"selected":sel,"recent_rate_tasks_min":rate_all,"phase":phase})
    return p
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--once",action="store_true"); ap.add_argument("--interval",type=float,default=1800.0); args=ap.parse_args()
    dc.ensure_dirs(); ARCH.mkdir(parents=True,exist_ok=True)
    if args.once:
        p=make_report(); print(p); return 0
    dc.write_json_atomic(OPS_DIR/"reporter_pid.json",{"pid":os.getpid(),"started":dc.now_bjt()})
    last=0.0
    while True:
        if DONE_P.exists() and time.time()-last>60:
            try: make_report()
            except Exception: pass
            break
        if time.time()-last>=args.interval:
            try: make_report(); last=time.time()
            except Exception as e:
                with open(dc.REPORTS/"reporter.log","a") as f: f.write(f"{dc.now_bjt()} ERROR {type(e).__name__}: {e}\n")
        time.sleep(5)
    return 0
if __name__=="__main__": sys.exit(main())
