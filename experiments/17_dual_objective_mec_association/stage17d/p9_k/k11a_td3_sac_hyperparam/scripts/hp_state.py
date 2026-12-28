#!/usr/bin/env python3
"""Progress/report generator for K11-A-TD3-SAC-Hyperparam (read-only except own monitor/progress files)."""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
import sys; sys.path.insert(0,str(HERE))
import hp_common as hc

TASKS=hc.CONFIG["tasks"]; TASK_BY_ID=hc.TASK_BY_ID

def tail_rows(path, max_rows=1000, bytes_cap=24_000_000):
    p=Path(path)
    if not p.exists(): return []
    try:
        sz=p.stat().st_size
        with open(p,"rb") as f:
            if sz>bytes_cap:
                f.seek(sz-bytes_cap); data=f.read()
                lines=data.split(b"\n")
                if len(lines)>1: lines=lines[1:]
            else:
                data=f.read(); lines=data.split(b"\n")
        out=[]
        for ln in lines[-max_rows:]:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception: return []

def fnum(x,default=None):
    try:
        if x is None: return default
        v=float(x); return v if math.isfinite(v) else default
    except Exception: return default

def win_metrics(rows, W):
    if len(rows)<W: return None
    sub=rows[-W:]; n=len(sub)
    rv=[fnum(r.get("episode_reward",r.get("reward",r.get("actual_episode_reward")))) for r in sub]
    rv=[x for x in rv if x is not None]
    succ=[r for r in sub if r.get("success")]
    L=[fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) for r in succ]
    L=[x for x in L if x is not None]
    C=[fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) for r in succ]
    C=[x for x in C if x is not None]
    def avg(key):
        vv=[fnum(r.get(key)) for r in sub]
        vv=[x for x in vv if x is not None]
        return float(np.mean(vv)) if vv else None
    sr=len(succ)/n if n else None
    Lm=float(np.mean(L)) if L else None
    Cm=float(np.mean(C)) if C else None
    sle=(sr*(1.0-0.9*Lm/400.0)) if (sr is not None and Lm is not None) else None
    return {"n":n,"avg_reward":float(np.mean(rv)) if rv else None,"reward_std":float(np.std(rv,ddof=1)) if len(rv)>1 else None,
            "sr":sr,"sr_pct":(sr*100 if sr is not None else None),"L_success_ms":Lm,"C_success_ms":Cm,
            "SLE_train":sle,"last_raw_reward":fnum(sub[-1].get("episode_reward")),
            "max_node_share":avg("max_node_share"),"action_entropy":avg("normalized_action_entropy") if avg("normalized_action_entropy") is not None else avg("action_distribution_entropy"),
            "alpha":avg("sac_alpha") if avg("sac_alpha") is not None else avg("actual_alpha"),
            "target_entropy":avg("target_entropy"),"actual_policy_entropy":avg("actual_policy_entropy_mean_updates"),
            "alpha_upper_hit_ratio":avg("alpha_clamp_high_ratio") if avg("alpha_clamp_high_ratio") is not None else avg("alpha_bound_hit_ratio"),
            "alpha_lower_hit_ratio":avg("alpha_clamp_low_ratio") if avg("alpha_clamp_low_ratio") is not None else None,
            "q_value":avg("q_value"),"critic_loss":avg("critic_loss"),"actor_loss":avg("actor_loss")}

def task_status(t):
    tid=t["id"]; rd=Path(t["run_dir"]); hist_p=rd/"history.jsonl"
    rows_total=hc.count_lines(hist_p) if hist_p.exists() else 0
    rows=tail_rows(hist_p,1000)
    last=rows[-1] if rows else {}
    done=bool((rd/"DONE").exists() and rows_total>=int(t["episodes"]))
    m100=win_metrics(rows,100); m200=win_metrics(rows,200)
    # speed/eta from last 100 episode_time_sec
    ets=[fnum(r.get("episode_time_sec")) for r in rows[-100:]]
    ets=[x for x in ets if x is not None and x>0]
    speed_ep_min=(60.0/float(np.mean(ets))) if ets else None
    eta="待实测"
    if done: eta="已完成"
    elif speed_ep_min and speed_ep_min>0:
        rem=max(0,int(t["episodes"])-rows_total)
        finish=time.time()+ (rem / speed_ep_min)*60.0
        eta=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(finish))
    return {"task_id":tid,"task_name":t["task_name"],"algorithm":t["algorithm"],
            "episodes_target":int(t["episodes"]),"rows":rows_total,"percent":(rows_total/int(t["episodes"])*100.0),
            "done":done,"m100":m100,"m200":m200,"last_row":{k:last.get(k) for k in ("episode","learning_rate","actor_lr","critic_lr","batch_size","actual_batch_size","sac_alpha","actual_alpha","alpha_max","alpha_min","actual_alpha_lr","target_entropy","actual_policy_entropy_mean_updates","alpha_bound_hit_ratio","alpha_clamp_high_ratio","alpha_clamp_low_ratio","max_node_share","normalized_action_entropy","action_distribution_entropy","q_value","Q_mean","Q1_mean","Q2_mean","Target_Q_mean","TD_error","critic_loss","actor_loss","gradient_norm","feasible_action_count_mean","deterministic_max_prob_mean","exploration_noise","episode_time_sec") if last.get(k) is not None},
            "speed_ep_per_min":speed_ep_min,"eta":eta,
            "total_training_time_sec":last.get("cumulative_training_time_sec"),"last_episode_time_sec":last.get("episode_time_sec")}

def build_report(trigger="manual"):
    hc.ensure_dirs()
    snap=hc.gpu_snapshot()
    ops=hc.read_json(hc.OPS/"state.json",{}) or {}
    wd=hc.read_json(hc.OPS/"watchdog_state.json",{}) or {}
    aut=hc.read_json(hc.OPS/"autopilot_state.json",{}) or {}
    push=hc.read_json(hc.OPS/"push_status.json",{}) or hc.read_json(hc.MONITOR/"git_push_status.json",{}) or {}
    jobs=ops.get("jobs",{}) or {}
    tasks=[]; L=[]; prog={"time":hc.now_bjt(),"epoch":time.time(),"trigger":trigger,"experiment":hc.EXP,"gpu":snap,"jobs":jobs,"tasks":{},"push":push}
    L.append(f"【{hc.EXP} 实验进展】")
    L.append(f"北京时间：{hc.now_bjt()}；触发：{trigger}\n")
    L.append(f"一、GPU 资源（快照 {snap.get('time')}）")
    for g in snap.get("gpus",[]):
        gi=int(g["index"])
        own=[a for a in snap.get("apps",[]) if a.get("gpu_index")==gi and a.get("uid")==os.getuid() and "k11a_td3_sac_hyperparam" in (a.get("cmdline") or "")]
        oth=[a for a in snap.get("apps",[]) if a.get("gpu_index")==gi and a.get("uid")!=os.getuid()]
        L.append(f"- GPU{gi}：利用率 {g.get('util_pct')}%；显存 {g.get('mem_used_mib')}/{g.get('mem_total_mib')} MiB（free {g.get('mem_free_mib')} MiB，温度{g.get('temp_c')}°C）；本实验: {[(a['pid'],a.get('used_memory_mib')) for a in own] or '无'}；其他用户进程{len(oth)}个({round(sum(a.get('used_memory_mib') or 0 for a in oth))}MiB，未触碰)")
    L.append("\n二、四组新增训练进度")
    for t in TASKS:
        tid=t["id"]; s=task_status(t); tasks.append(s); prog["tasks"][tid]=s
        j=jobs.get(tid,{}) or {}
        m100=s.get("m100"); m200=s.get("m200"); lr=s["last_row"]; rows=s["rows"]; ep=int(t["episodes"])
        def f(x,nd=4):
            if x is None: return "—"
            return f"{float(x):.{nd}f}".rstrip("0").rstrip(".") if nd else str(x)
        L.append(f"{tid}（{t['task_name']} / {t['algorithm'].upper()}）：Episode {rows}/{ep}（{s['percent']:.2f}%）；状态={j.get('status', 'pending')}；pid={j.get('pid')}；GPU={j.get('gpu')}")
        L.append(f"- 实际LR={lr.get('actor_lr', lr.get('learning_rate')) if lr else '—'}（actor={lr.get('actor_lr') if lr else '—'}, critic={lr.get('critic_lr') if lr else '—'}）；实际Batch={lr.get('actual_batch_size', lr.get('batch_size')) if lr else '—'}")
        if m100:
            L.append(f"- Reward M100={f(m100.get('avg_reward'))}；M200={f(m200.get('avg_reward')) if m200 else '—'}；SR M100={f(m100.get('sr_pct'),2)}%；成功单步时延 M100={f(m100.get('L_success_ms'),3)} ms；SLE_train M100={f(m100.get('SLE_train'))}；最大节点选择比例 M100={f(m100.get('max_node_share'))}；归一化动作熵 M100={f(m100.get('action_entropy'))}")
        else:
            L.append(f"- 窗口未满（<100轮），M100/M200 统计待满窗口后按严格定义给出；当前已记录{rows}条原始训练记录。")
        if t["algorithm"]=="sac" and lr:
            L.append(f"- SAC温度/熵：当前alpha={lr.get('sac_alpha', lr.get('actual_alpha'))}；alpha_max={t['sac_alpha_max']}；实际策略熵(last row)={lr.get('actual_policy_entropy_mean_updates')}；目标熵(last)={lr.get('target_entropy')}；alpha上限触碰比例(last)={lr.get('alpha_clamp_high_ratio', lr.get('alpha_bound_hit_ratio'))}；alpha_min={lr.get('alpha_min')}；alpha_lr={lr.get('actual_alpha_lr')}")
        L.append(f"- 当前速度={f(s.get('speed_ep_per_min'),2) if s.get('speed_ep_per_min') else '正在估计'} ep/min；ETA={s.get('eta')}")
        if t["algorithm"]=="td3" and lr:
            L.append(f"- TD3诊断(last)：Q均值={lr.get('Q_mean', lr.get('q_value'))}；Q1={lr.get('Q1_mean')}；Q2={lr.get('Q2_mean')}；TargetQ={lr.get('Target_Q_mean')}；critic_loss={lr.get('critic_loss')}；actor_loss={lr.get('actor_loss')}；确定性max_prob均值={lr.get('deterministic_max_prob_mean')}；exploration_noise={lr.get('exploration_noise')}")
    # overall ETA
    etas=[s for s in tasks if s["eta"] not in ("已完成","待实测") and s.get("speed_ep_per_min")]
    overall="待实测"
    if all(s["done"] for s in tasks): overall="全部训练已完成"
    elif etas:
        # max time string (yyyy-mm-dd HH:MM:SS) parse
        try:
            import datetime
            ts=[datetime.datetime.strptime(s["eta"],"%Y-%m-%d %H:%M:%S").timestamp() for s in etas]
            overall=time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(max(ts)+600))
        except Exception: overall=max(s["eta"] for s in etas)
    L.append("\n三、异常 / 稳定性")
    errs=[]
    for tid,t in TASK_BY_ID.items():
        j=jobs.get(tid,{}) or {}
        if j.get("errors"): errs.append(f"{tid} history errors={len(j['errors'])} last={j['errors'][-1]}")
        rd=Path(t["run_dir"]); logp=hc.SERVER_LOG/f"{tid}_{t['task_name']}.log"
        if logp.exists():
            try:
                txt=logp.read_text(errors="replace")[-20000:]
                for pat in ("Traceback (most recent call last)","CUDA out of memory","non-finite update; diagnostic saved"):
                    if pat in txt: errs.append(f"{tid} log contains {pat}")
            except Exception: pass
    L.append("- "+("；".join(errs) if errs else "无训练异常（未发现Traceback/CUDA OOM/NaN）；策略集中等学习现象作为真实结果记录，不触发自动调参或重训。"))
    L.append(f"- ops: status={ops.get('status')} pid={ops.get('pid')} updated={ops.get('updated_at')}；watchdog: {wd.get('time')} n_failed={wd.get('n_failed')}；autopilot: phase={aut.get('phase')} status={aut.get('status')} updated={aut.get('updated_at')} errors={len(aut.get('errors',[]))}")
    L.append(f"- 运行中任务：{[(k,v.get('pid'),v.get('gpu'),v.get('rows')) for k,v in jobs.items() if v.get('status')=='running']}")
    L.append("\n四、阶段与GitHub推送")
    if push:
        L.append(f"- 最新成功推送：stage={push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')} time={push.get('time')}")
    else:
        L.append("- 尚无阶段推送（将在1000轮里程碑或最终完成时自动推送）。")
    done_stages=aut.get("stages",{}) if isinstance(aut.get("stages"),dict) else {}
    if done_stages:
        L.append("- 已完成阶段/推送键："+json.dumps(done_stages,ensure_ascii=False)[:1500])
    L.append("\n五、预计完成时间")
    for s in tasks:
        L.append(f"- {s['task_id']} {s['task_name']}：{s['rows']}/{s['episodes_target']}；速度={f(s.get('speed_ep_per_min'),2) if s.get('speed_ep_per_min') else '正在估计'} ep/min；ETA={s['eta']}")
    L.append(f"- 四组训练全部完成预计：{overall}")
    L.append("- 说明：M100自第100轮起、M150自第150轮、M200自第200轮使用严格完整窗口；所有奖励为原始episode reward的窗口均值，未用末轮/历史最大/多个重叠平滑均值的均值替代；SLE_train为训练代理指标，不是闭环SLE。")
    txt="\n".join(L)+"\n"
    hc.write_text_atomic(hc.MONITOR/"latest.md",txt)
    hc.write_json_atomic(hc.MONITOR/"latest.json",prog)
    hc.write_json_atomic(hc.ROOT/"progress.json",prog)
    histp=hc.MONITOR/"progress_history.jsonl"
    hist_rec={"time":prog["time"],"trigger":trigger,"tasks":{k:{"rows":v["rows"],"done":v["done"],"m100":v.get("m100"),"eta":v["eta"]} for k,v in prog["tasks"].items()}}
    with open(histp,"a",encoding="utf-8") as f: f.write(json.dumps(hist_rec,ensure_ascii=False)+"\n")
    hc.write_json_atomic(hc.MONITOR/"report_state.json",{"time":hc.now_bjt(),"epoch":time.time(),"trigger":trigger,"report_path":str(hc.MONITOR/"latest.md"),"overall_eta":overall,"tasks":{k:{"rows":v["rows"],"done":v["done"],"eta":v["eta"],"speed_ep_per_min":v.get("speed_ep_per_min")} for k,v in prog["tasks"].items()}})
    return txt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--report",action="store_true"); ap.add_argument("--trigger",default="manual"); ap.add_argument("--json",action="store_true"); args=ap.parse_args()
    if args.report or args.json:
        txt=build_report(args.trigger)
        if args.json: print(json.dumps({"ok":True,"report":str(hc.MONITOR/"latest.md")},ensure_ascii=False))
        else: print(txt)
    else:
        print(build_report(args.trigger))
if __name__=="__main__": main()
