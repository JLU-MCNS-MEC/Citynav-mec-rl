#!/usr/bin/env python3
"""K12-Joint-E-SAC6000 30-minute progress reporter (Beijing time, required 18-item format)."""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT

REP=ROOT/"reports"; REP.mkdir(parents=True,exist_ok=True)
LATEST=REP/"PROGRESS_LATEST.md"; LOG=REP/"PROGRESS_LOG.md"; HB=REP/"reporter_heartbeat.json"
STATE_P=dc.OPS/"ops_state.json"; WATCH_P=dc.OPS/"watchdog_state.json"
TRAIN_HIST=Path(dc.CONFIG["algorithms"]["sac_hybrid"]["run_dir"])/"history.jsonl"

def load_last_rows(n=500):
    rows=[]
    try:
        with open(TRAIN_HIST,encoding="utf-8",errors="replace") as f:
            for ln in f:
                ln=ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
                if len(rows)>n: rows.pop(0)
    except Exception: pass
    return rows

def hist_stats(rows):
    if not rows: return {}
    rew=[float(r.get("episode_reward",r.get("actual_episode_reward",float("nan")))) for r in rows]
    succ=[1.0 if r.get("success") else 0.0 for r in rows]
    lats=[float(r["avg_single_step_latency_ms"]) for r in rows if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    return {"n":len(rows),"reward":float(np.nanmean(rew)),"sr":float(np.mean(succ)),
            "latency_ms":(float(np.mean(lats)) if lats else None)}

def gpu_lines(gpus):
    out=[]
    for g in gpus or []:
        out.append(f"GPU{g.get('index')}: util {g.get('utilization_pct',0):.0f}% | mem used {g.get('memory_used_mib',0):.0f} MiB / free {g.get('memory_free_mib',0):.0f} MiB")
    return out

def build_report():
    now=datetime.now(dc.BJ).strftime("%Y-%m-%d %H:%M:%S")
    st=dc.read_json(STATE_P,{}) or {}; wd=dc.read_json(WATCH_P,{}) or {}
    jobs=st.get("jobs",{}) or {}
    train=jobs.get("train",{}) or {}
    rows=load_last_rows(500)
    cur_ep=0; last_upd=0; speed=None; alpha=None; anom=[]
    if rows:
        cur_ep=int(rows[-1].get("episode",0) or 0)
        last_upd=int(rows[-1].get("updates",0) or 0)
        alpha=rows[-1].get("sac_alpha")
        # speed from last up to 50 rows over wall timestamps unavailable in hist? use recent episode_time_sec
        # accurate wall speed from cumulative_elapsed_sec over recent rows (last up to 100 rows)
        recent=rows[-100:]
        ce=[(int(r.get("episode",0)),float(r.get("cumulative_elapsed_sec"))) for r in recent if isinstance(r.get("cumulative_elapsed_sec"),(int,float))]
        if len(ce)>=2 and ce[-1][1]>ce[0][1] and ce[-1][0]>ce[0][0]:
            speed=float(ce[-1][0]-ce[0][0])/(float(ce[-1][1])-float(ce[0][1]))*60.0
        else:
            et=[float(r.get("episode_time_sec")) for r in recent if isinstance(r.get("episode_time_sec"),(int,float)) and float(r.get("episode_time_sec"))>0]
            if et: speed=60.0/float(np.mean(et))
        if alpha is None: alpha=rows[-1].get("alpha")
        for r in rows[-100:]:
            for k in ("episode_reward","avg_single_step_latency_ms","sac_alpha","loss_q","loss_pi"):
                v=r.get(k)
                if isinstance(v,(int,float)) and not math.isfinite(float(v)): anom.append(f"non-finite {k} ep{r.get('episode')}")
        clamp=[r for r in rows[-100:] if r.get("alpha_clamp_high") or r.get("alpha_clamp_low")]
        if clamp: anom.append(f"alpha clamp events in last100: {len(clamp)}")
    s100=hist_stats(rows[-100:]); s500=hist_stats(rows[-500:])
    new_eps=max(0,cur_ep-4000)
    # stage
    stage=st.get("stage","train")
    if stage=="train": stage_zh="Stage1 续训（Ep4001→6000）"
    elif stage=="dev300": stage_zh="Stage3 Dev-300 C1筛选（6 checkpoints × 300）"
    elif stage=="val_seen": stage_zh="Stage4 Val-Seen 全量闭环（单进程2498）"
    else: stage_zh=str(stage)
    if st.get("pipeline_done"): stage_zh="主流程完成（训练+Dev300+C1+Val-Seen）；分析与报告阶段"
    # dev/val progress
    dev_jobs=[j for j in jobs.values() if j.get("kind")=="dev300"]
    dev_done_eps=[int(j.get("episode")) for j in dev_jobs if j.get("status")=="completed"]
    dev_tasks=sum(300 for _ in dev_done_eps)
    dev_running=[j for j in dev_jobs if j.get("status") in ("running","pending","retry")]
    for j in dev_jobs:
        if j.get("status")=="running":
            c=int((j.get("progress") or {}).get("completed_tasks",0) or 0); dev_tasks+=c
    val_jobs=[j for j in jobs.values() if j.get("kind")=="val_seen"]
    val_tasks=0
    for j in val_jobs:
        if j.get("status")=="completed": val_tasks=2498
        else: val_tasks=int((j.get("progress") or {}).get("completed_tasks",0) or 0)
    expected_val=val_tasks if val_jobs else 0
    # ETAs
    stage_eta="未知"; overall_eta="未知"
    if stage=="train" and cur_ep>0 and speed and speed>0:
        rem=6000-cur_ep; mins=rem/speed
        stage_eta=f"{mins:.0f} 分钟" if mins<180 else f"{mins/60:.2f} 小时"
        # estimate downstream: dev300 1800 tasks, val2498 tasks; report separately
        overall_eta=f"训练约{stage_eta} + Dev300/ValSeen 后续"
    elif stage=="dev300":
        running=[j for j in dev_jobs if j.get("status")=="running"]
        rem_eta=[]
        for j in running:
            p=j.get("progress",{}) or {}; c=int(p.get("completed_tasks",0) or 0); rat=float(p.get("tasks_per_min",0) or 0)
            if rat>0: rem_eta.append((300-c)/rat)
        if rem_eta: stage_eta=f"当前Dev任务约{max(rem_eta):.0f}分钟（余下checkpoint另计）"
    elif stage=="val_seen":
        for j in val_jobs:
            if j.get("status")=="running":
                p=j.get("progress",{}) or {}; c=int(p.get("completed_tasks",0) or 0); rat=float(p.get("tasks_per_min",0) or 0)
                if rat>0:
                    mins=(2498-c)/rat; stage_eta=f"{mins:.0f} 分钟" if mins<180 else f"{mins/60:.2f} 小时"
    # GPU
    gpus=dc.get_gpu_snapshot()
    used_idx=[str(j.get("gpu")) for j in jobs.values() if j.get("status")=="running" and j.get("gpu") is not None]
    if used_idx: used_idx=sorted(set(used_idx))
    # latest push
    push=dc.read_json(dc.OPS/"push_status.json",None) or dc.read_json(ROOT/"logs"/"git_push_status.json",None) or {}
    if not push:
        p=ROOT/"final_status"/"GITHUB_VERIFY.json"
        if p.exists(): push=dc.read_json(p,{}) or {}
    push_txt=json.dumps({k:push.get(k) for k in ("last_stage","stage","last_commit","commit","remote_verified","time") if push.get(k) is not None},ensure_ascii=False) if push else "尚无推送"
    alerts=wd.get("alerts",[]) or []
    if alerts: anom.extend([str(a)[:160] for a in alerts[-3:]])
    if not anom: anom=["无"]
    actions=wd.get("last_actions") or ["无异常，持续监控"]
    lines=["【K12-Joint-E-SAC6000 进度汇报】",""]
    lines.append(f"1. 时间：{now}（北京时间）")
    lines.append(f"2. 当前阶段：{stage_zh}")
    lines.append(f"3. 当前Episode：{cur_ep}/6000")
    lines.append(f"4. 新增Episode：{new_eps}/2000")
    lines.append(f"5. 训练速度：{f'{speed:.2f} ep/min' if speed else '暂无（尚未产生新episode）'}")
    r100=f"{s100['reward']:.6f}" if s100 else "暂无"
    r500=f"{s500['reward']:.6f}" if s500 else "暂无"
    sr500=f"{s500['sr']*100:.2f}%" if s500 else "暂无"
    lat500=(f"{s500['latency_ms']:.2f} ms" if s500 and s500.get('latency_ms') is not None else "暂无")
    lines.append(f"6. 最近100 Episode平均Reward：{r100}")
    lines.append(f"7. 最近500 Episode平均Reward：{r500}")
    lines.append(f"8. 最近500 Episode成功率SR：{sr500}")
    lines.append(f"9. 最近500 Episode成功任务单步时延：{lat500}")
    lines.append(f"10. alpha与异常指标：alpha={f'{alpha:.6f}' if isinstance(alpha,(int,float)) else '暂无'}；数值/训练异常={'; '.join(anom)}")
    lines.append("11. 三卡GPU利用率/显存：")
    for l in gpu_lines(gpus): lines.append(f"    - {l}")
    lines.append(f"12. 本实验当前使用的GPU编号：{','.join(used_idx) if used_idx else '无运行中进程'}")
    lines.append(f"13. Dev-300已完成checkpoint：{sorted(dev_done_eps)}（{len(dev_done_eps)}/6）；已完成任务数：{dev_tasks}/1800")
    lines.append(f"14. Val-Seen已完成任务数：{val_tasks}/2498")
    lines.append(f"15. 当前阶段预计剩余时间：{stage_eta}")
    lines.append(f"16. 总体预计剩余时间：{overall_eta}")
    lines.append(f"17. 异常与处置：{'; '.join(str(a) for a in anom[-3:])}")
    lines.append(f"18. 最新GitHub推送状态：{push_txt}")
    lines.append("")
    return "\n".join(lines)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--interval",type=float,default=1800.0); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    dc.ensure_dirs(); REP.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            txt=build_report()
            dc.write_text_atomic(LATEST,txt)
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
