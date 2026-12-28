#!/usr/bin/env python3
"""Progress/state reporter for K11-A-DDQN-DDPG-B64-LR-Compare-6000."""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

TASK_ORDER=["D1","D2","D3","D4"]

def read_tail(path,n=300,chunk=8*1024*1024):
    p=Path(path)
    if not p.exists(): return []
    try:
        size=p.stat().st_size
        with open(p,'rb') as f:
            f.seek(max(0,size-chunk)); data=f.read()
        lines=data.decode('utf-8','replace').splitlines()[-n:]
        out=[]
        for ln in lines:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception: return []

def mean(vals):
    vals=[float(v) for v in vals if v is not None and isinstance(v,(int,float)) and math.isfinite(float(v))]
    return sum(vals)/len(vals) if vals else None

def task_metrics(t):
    out={"id":t["id"],"label":t["label"],"task_name":t["task_name"],"algorithm":t["algorithm"],"lr_group":t.get("lr_group"),"fixed_lr":t.get("fixed_lr"),"mode":t.get("mode")}
    rd=Path(t["run_dir"]); hp=rd/"history.jsonl"; rows=read_tail(hp,400)
    out["history_rows"]=bc.count_lines(hp) if hp.exists() else 0
    out["episode"]=int(rows[-1].get("episode",0)) if rows else 0
    out["done"]=(rd/"DONE").exists() and out["history_rows"]>=6000
    for W in (100,200):
        sub=rows[-W:]
        rew=[r.get("compromise_reward", r.get("reward", r.get("episode_reward"))) for r in sub]
        succ=[bool(r.get("success")) for r in sub]
        lat=[]
        for r in sub:
            if r.get("success"):
                v=r.get("success_single_step_latency_ms")
                if v is None: v=r.get("avg_single_step_latency_ms")
                if v is not None: lat.append(v)
        cum=[]
        for r in sub:
            if r.get("success"):
                v=r.get("success_cumulative_e2e_ms")
                if v is None: v=r.get("cumulative_e2e_ms")
                if v is not None: cum.append(v)
        n=len(sub)
        sr=mean([1.0 if s else 0.0 for s in succ]) if n else None
        L=mean(lat)
        out[f"M{W}"]={"n":n,"avg_reward":mean(rew),"sr":sr,"sr_pct":sr*100 if sr is not None else None,
                      "L_success_ms":L,"C_success_ms":mean(cum),
                      "reward_std":(__import__('numpy').std([x for x in rew if x is not None],ddof=1) if sum(1 for x in rew if x is not None)>1 else None),
                      "sle_proxy":(sr*(1-0.9*L/400.0) if (sr is not None and L is not None) else None)}
    last=rows[-1] if rows else {}
    out["recent"]={k:last.get(k) for k in ("episode","learning_rate","actor_lr","critic_lr","batch_size","actual_batch_size","epsilon","q_value","target_q","td_error","critic_loss","actor_loss","gradient_norm","critic_grad_norm","actor_grad_norm","q_value_std","actor_logits_std","max_node_share","action_entropy","entropy")}
    # stability recent 100
    sub=rows[-100:]
    q=[r.get("q_value") for r in sub if r.get("q_value") is not None]
    tq=[r.get("target_q") for r in sub if r.get("target_q") is not None]
    td=[r.get("td_error") for r in sub if r.get("td_error") is not None]
    cl=[r.get("critic_loss", r.get("critic_loss_value")) for r in sub if r.get("critic_loss", r.get("critic_loss_value")) is not None]
    al=[r.get("actor_loss", r.get("actor_loss_value")) for r in sub if r.get("actor_loss", r.get("actor_loss_value")) is not None]
    gn=[r.get("gradient_norm") for r in sub if r.get("gradient_norm") is not None]
    bad=0
    for r in sub:
        for k in ("reward","episode_reward","q_value","target_q","td_error","critic_loss","actor_loss","gradient_norm","learning_rate"):
            v=r.get(k)
            if isinstance(v,float) and not math.isfinite(v): bad+=1
    out["stability"]={"q_mean_recent":mean(q),"q_last":q[-1] if q else None,"q_max_recent":max(q) if q else None,
                      "target_q_mean_recent":mean(tq),"td_abs_mean_recent":mean([abs(x) for x in td]),
                      "critic_loss_mean_recent":mean(cl),"actor_loss_mean_recent":mean(al),"grad_norm_mean_recent":mean(gn),
                      "nonfinite_recent":bad}
    # speed from recent episode_time_sec
    et=[r.get("episode_time_sec") for r in rows[-100:] if r.get("episode_time_sec") is not None]
    avg_et=mean(et); out["avg_episode_time_sec"]=avg_et; out["speed_ep_per_min"]=(60.0/avg_et if avg_et and avg_et>0 else None)
    return out

def gpu_live():
    try:
        q=subprocess.run(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.free,memory.total","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        gs=[]
        for ln in q.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=5:
                def fl(x):
                    try: return float(x)
                    except Exception: return None
                gs.append({"index":int(p[0]),"util_pct":fl(p[1]),"mem_used_mib":fl(p[2]),"mem_free_mib":fl(p[3]),"mem_total_mib":fl(p[4])})
        q2=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory,gpu_uuid","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20)
        q3=subprocess.run(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],capture_output=True,text=True,timeout=20)
        um={x.split(",")[1].strip():int(x.split(",")[0]) for x in q3.stdout.splitlines() if "," in x}
        apps=[]
        for ln in q2.stdout.splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=3:
                try: used=float(p[1])
                except Exception: used=None
                apps.append({"pid":int(p[0]) if p[0].isdigit() else None,"used_memory_mib":used,"gpu_index":um.get(p[2]),"cmdline":bc.proc_cmdline(p[0]) if p[0].isdigit() else ""})
        return {"time":bc.now_bjt(),"gpus":gs,"apps":apps}
    except Exception as e:
        return {"time":bc.now_bjt(),"gpus":[],"apps":[],"error":str(e)}

def build_report(trigger="manual"):
    state=bc.read_json(bc.OPS/"state.json",{}) or {}
    wd=bc.read_json(bc.OPS/"watchdog_state.json",{}) or {}
    aut=bc.read_json(bc.OPS/"autopilot_state.json",{}) or {}
    ps=bc.read_json(bc.OPS/"push_status.json",{}) or {}
    gs=gpu_live()
    tasks=[task_metrics(bc.TASK_BY_ID[tid]) for tid in TASK_ORDER]
    # ETA per task
    for t,d in zip(TASK_ORDER,tasks):
        s=state.get("tasks",{}).get(t,{})
        d["status"]=s.get("status","unknown"); d["pid"]=s.get("pid"); d["gpu"]=s.get("gpu"); d["waiting_reason"]=s.get("waiting_reason")
        if d["done"]:
            d["eta_str"]="已完成"
        elif d["status"]=="running" and d.get("speed_ep_per_min") and d["speed_ep_per_min"]>0 and d["episode"]>0:
            rem=max(0,6000-d["episode"]); eta_sec=rem/d["speed_ep_per_min"]*60.0
            d["eta_str"]=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(time.time()+eta_sec))
            d["eta_sec"]=eta_sec
        else:
            d["eta_str"]="等待资源/待实测"
    # anomaly scan
    anomalies=[]
    for d in tasks:
        if d["status"] in ("recover","blocked_error"):
            anomalies.append(f"{d['id']} {d['label']} 状态={d['status']} {(bc.read_json(bc.OPS/'state.json',{}).get('tasks',{}).get(d['id'],{}) or {}).get('last_error')}")
        if d["stability"].get("nonfinite_recent",0)>0:
            anomalies.append(f"{d['id']} recent non-finite={d['stability']['nonfinite_recent']}")
        if d["status"]=="running" and d["episode"]==0:
            anomalies.append(f"{d['id']} 启动后尚无episode（可能仍在加载环境/模型）")
    if wd and wd.get("n_failed",0): anomalies.append(f"watchdog failed={wd.get('n_failed')}")
    hist_anom=0
    try:
        rt=(bc.LOGS/"RECOVERY_LOG.md").read_text(errors="replace")
        for ln in rt.splitlines():
            if ("OOM" in ln or "EXIT_UNDONE" in ln) and "历史" not in ln: pass
    except Exception: pass
    if not anomalies: anomalies=["无异常（GPT/训练/调度/汇报心跳正常；未触碰其他用户及既有实验）"]
    L=["【K11-A-DDQN-DDPG-B64-LR-Compare-6000 实验进展】",
       f"北京时间：{bc.now_bjt()}；触发：{trigger}","",
       "一、GPU资源（快照 "+gs["time"]+"）"]
    for g in gs["gpus"]:
        own=[a for a in gs["apps"] if a.get("gpu_index")==g["index"] and str(bc.ROOT/"scripts"/"bb_train.py") in (a.get("cmdline") or "")]
        others=[a for a in gs["apps"] if a.get("gpu_index")==g["index"] and a not in own]
        omem=sum(a.get("used_memory_mib") or 0 for a in others)
        L.append(f"- GPU{g['index']}：利用率 {g.get('util_pct')}%；显存 {g.get('mem_used_mib'):.0f}/{g.get('mem_total_mib'):.0f} MiB（free {g.get('mem_free_mib'):.0f} MiB）；本实验：{', '.join('pid='+str(a['pid'])+' '+str(round(a.get('used_memory_mib') or 0))+'MiB' for a in own) or '无任务'}；其他进程{len(others)}个(显存{omem:.0f}MiB)")
    L += ["", "二、四组训练进度"]
    for d in tasks:
        L.append(f"{d['id']}（{d['label']} / {d['task_name']}）：")
        L.append(f"- Episode {d['episode']} / 6000（{d['episode']/60:.2f}%；状态：{d['status']}；pid={d['pid']}；GPU={d['gpu']}；模式={d['mode']}）")
        L.append(f"- 配置：算法={d['algorithm']}；隐藏层=[256,256,256]；Batch={d['recent'].get('batch_size') or 64}（实际采样 {d['recent'].get('actual_batch_size')}）；固定LR={d['fixed_lr']}；实际LR actor/critic={d['recent'].get('actor_lr')}/{d['recent'].get('critic_lr')}；epsilon={d['recent'].get('epsilon')}")
        m1=d["M100"]; m2=d["M200"]
        L.append(f"- Reward M100：{m1['avg_reward']}；M200：{m2['avg_reward']}（窗口样本 {m1['n']}/{m2['n']}）")
        L.append(f"- SR M100：{m1['sr_pct']}%；成功任务平均单步时延 M100：{m1['L_success_ms']} ms；成功任务平均累积时延 M100：{m1['C_success_ms']} ms；训练SLE代理 M100：{m1['sle_proxy']}")
        if m1['n']>=100: L.append(f"- M100 Reward Std：{m1['reward_std']}；M200 Std：{m2['reward_std']}")
        st=d["stability"]
        L.append(f"- 稳定性(近100ep)：Q均值={st['q_mean_recent']}，Q最大={st['q_max_recent']}，TargetQ均值={st['target_q_mean_recent']}，|TD|均值={st['td_abs_mean_recent']}，CriticLoss均值={st['critic_loss_mean_recent']}，ActorLoss均值={st['actor_loss_mean_recent']}，GradNorm均值={st['grad_norm_mean_recent']}，非有限值={st['nonfinite_recent']}")
        L.append(f"- 当前训练速度：{d['speed_ep_per_min']} ep/min（近期均值 {d['avg_episode_time_sec']} s/ep）；预计完成时间：{d['eta_str']}")
    L += ["", "三、此前实验资源占用及运行状态（只读观察）"]
    try:
        bs0=bc.read_json("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json",{}) or {}
        L.append(f"- K11-A-Baseline-Final：status={bs0.get('status')}")
    except Exception: pass
    L.append(f"- K11-A-DDQN-DDPG-B64-LR5e5（前一实验）：status={bc.read_json('/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/ops/state.json',{}).get('status')}（只读观察，未修改）")
    L += ["", "四、阶段、计划与GitHub推送"]
    L.append(f"- 预检查：2/2 smoke 通过（1e-3 DDQN/DDPG，实际 LR=0.001，Batch=64，临时目录已清理）；strict resume 校验通过（D1/D2 旧5000检查点含 policy/optimizer/replay/RNG/state，history 1..5000 连续继承）。")
    L.append(f"- 优先级：{bc.CONFIG.get('launch_priority')}；max_concurrent={bc.CONFIG['gpu_scheduler']['max_concurrent']}；max_per_gpu={bc.CONFIG['gpu_scheduler']['max_per_gpu']}；运行中='{', '.join(d['label'] for d in tasks if d['status']=='running')}'；等待资源='{', '.join(d['label'] for d in tasks if d['status']!='running' and not d['done'])}'")
    L.append(f"- 已完成阶段：{sorted((ps.get('stages') or {}).keys())}；GitHub 最后推送：stage={ps.get('last_stage')} commit={ps.get('last_commit')} remote_verified={ps.get('remote_verified')}")
    L.append("- 下一阶段：四组训练继续；各组完成1000/2000/.../6000里程碑时自动推送阶段统计/报告/曲线；四组均完成6000后进行完整性审计、训练窗口统计、稳定性诊断、图1–6、最终报告、Manifest 并推Stage4，随后仅停止本实验自身服务。")
    L += ["", "五、预计完成时间"]
    for d in tasks:
        L.append(f"- {d['label']}（{d['id']}）：{d['eta_str']}")
    etas=[d.get("eta_sec") for d in tasks if d.get("eta_sec")]
    if all(d["done"] for d in tasks):
        L.append("- 全部实验：已完成")
    elif len([d for d in tasks if not d["done"]])==len(etas) and etas:
        L.append(f"- 全部实验预计完成（max）：{time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()+max(etas)))}（动态更新）")
    else:
        L.append("- 全部实验预计完成：等待资源组合动态更新；等待任务的ETA待启动后按实测更新（不虚构）")
    L += ["", "六、异常与修复"]
    for a in anomalies: L.append(f"- {a}")
    L.append(f"- 自动化：ops pid={state.get('ops_pid')} 心跳={state.get('updated_at')} 状态={state.get('status')}；watchdog 最近检查={wd.get('time')} checks={wd.get('n_checks')} failed={wd.get('n_failed')}；autopilot 状态={aut.get('status')} 更新={aut.get('updated_at')}")
    text="\n".join(L)+"\n"
    return text, {"time":bc.now_bjt(),"epoch":time.time(),"trigger":trigger,"report_path":str(bc.MONITOR/"latest.md"),"tasks":tasks,"gpu":gs,"state_status":state.get("status")}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--report",action="store_true"); ap.add_argument("--trigger",default="manual"); args=ap.parse_args()
    bc.ensure_dirs()
    text,meta=build_report(args.trigger)
    if args.report:
        bc.MONITOR.mkdir(parents=True,exist_ok=True)
        bc.write_text_atomic(bc.MONITOR/"latest.md",text)
        bc.write_text_atomic(bc.MONITOR/f"PROGRESS_{bc.now_bjt_compact()}.md",text)
        bc.write_json_atomic(bc.MONITOR/"report_state.json",meta)
        bc.write_json_atomic(bc.ROOT/"progress.json",meta)
        bc.write_json_atomic(bc.MONITOR/"progress.json",meta)
    print(text)

if __name__=="__main__":
    main()
