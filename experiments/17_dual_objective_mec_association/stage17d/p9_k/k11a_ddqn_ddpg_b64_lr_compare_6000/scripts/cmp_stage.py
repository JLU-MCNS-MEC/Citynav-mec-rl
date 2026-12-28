#!/usr/bin/env python3
"""Per-task milestone report + latest progression curve for 1000-episode staging."""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

def read_rows(p):
    out=[]
    if not Path(p).exists(): return out
    with open(p,encoding='utf-8',errors='replace') as f:
        for ln in f:
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
    return out
def fnum(x):
    try:
        if x is None: return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None
def rew(r): return fnum(r.get("reward",r.get("episode_reward")))
def succ(r): return bool(r.get("success"))
def lat(r):
    if not succ(r): return None
    return fnum(r.get("success_single_step_latency_ms") or r.get("avg_single_step_latency_ms"))
def cum(r):
    if not succ(r): return None
    return fnum(r.get("success_cumulative_e2e_ms") or r.get("cumulative_e2e_ms"))

def rolling_vals(rows,W):
    out=[]
    for i in range(len(rows)):
        if i+1<W: out.append({"reward":None,"sr":None,"lat":None,"cum":None}); continue
        sub=rows[i+1-W:i+1]
        rv=[rew(r) for r in sub if rew(r) is not None]
        sv=[1.0 if succ(r) else 0.0 for r in sub]
        lv=[lat(r) for r in sub if lat(r) is not None]
        cv=[cum(r) for r in sub if cum(r) is not None]
        out.append({"reward":float(np.mean(rv)) if rv else None,"sr":float(np.mean(sv))*100 if sv else None,
                    "lat":float(np.mean(lv)) if lv else None,"cum":float(np.mean(cv)) if cv else None})
    return out
def window(rows,a,b):
    sub=[r for r in rows if a<=int(r.get("episode",0))<=b]; n=len(sub)
    if not n: return None
    succs=[r for r in sub if succ(r)]
    latv=[lat(r) for r in succs if lat(r) is not None]
    cumv=[cum(r) for r in succs if cum(r) is not None]
    qv=[fnum(r.get("q_value")) for r in sub if fnum(r.get("q_value")) is not None]
    tdv=[abs(fnum(r.get("td_error"))) for r in sub if fnum(r.get("td_error")) is not None]
    cl=[fnum(r.get("critic_loss_value",r.get("critic_loss"))) for r in sub if fnum(r.get("critic_loss_value",r.get("critic_loss"))) is not None]
    al=[fnum(r.get("actor_loss_value",r.get("actor_loss"))) for r in sub if fnum(r.get("actor_loss_value",r.get("actor_loss"))) is not None]
    return {"n":n,"avg_reward":float(np.mean([rew(r) for r in sub if rew(r) is not None])),"sr_pct":len(succs)/n*100,
            "L_success_ms":float(np.mean(latv)) if latv else None,"C_success_ms":float(np.mean(cumv)) if cumv else None,
            "sle_train":(len(succs)/n*(1-0.9*(float(np.mean(latv)) if latv else 0)/400.0) if latv else None),
            "q_mean":float(np.mean(qv)) if qv else None,"td_abs_mean":float(np.mean(tdv)) if tdv else None,
            "critic_loss_mean":float(np.mean(cl)) if cl else None,"actor_loss_mean":float(np.mean(al)) if al else None}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--task",required=True); ap.add_argument("--milestone",type=int,required=True); args=ap.parse_args()
    t=bc.TASK_BY_ID[args.task]; ms=args.milestone; rd=Path(t["run_dir"]); rows_all=read_rows(rd/"history.jsonl")
    completed=bool(ms==6000 and len(rows_all)==6000 and (rd/"DONE").exists())
    rows=[r for r in rows_all if int(r.get("episode",0))<=ms]
    bc.ensure_dirs(); out=bc.DATA/f"stage_{t['id']}_ep{ms}.json"
    roll=rolling_vals(rows,100); roll200=rolling_vals(rows,200)
    eps=[int(r["episode"]) for r in rows]
    src=[]
    for i,r in enumerate(rows):
        src.append({"task_id":t["id"],"task_name":t["task_name"],"episode":eps[i],"reward":rew(r),"reward_m100":roll[i]["reward"],"reward_m200":roll200[i]["reward"],
                    "sr_m100_pct":roll[i]["sr"],"success_latency_m100_ms":roll[i]["lat"],"success_cumulative_m100_ms":roll[i]["cum"]})
    srcp=bc.SRC/f"stage_{t['id']}_ep{ms}_curves_source.csv"; bc.write_csv(srcp,src)
    fig,axes=plt.subplots(2,2,figsize=(14,8),sharex=True)
    def pl(ax,key,title,ylab):
        pts=[(x["episode"],x[key]) for x in src if x[key] is not None]
        if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color="#0072B2" if t["algorithm"]=="ddqn" else "#D55E00",lw=1.5,linestyle="-")
        ax.set_title(title); ax.set_ylabel(ylab); ax.grid(True,color="#D9D9D9")
    pl(axes[0,0],"reward_m100","Reward M100","Reward"); pl(axes[0,1],"reward_m200","Reward M200","Reward")
    pl(axes[1,0],"sr_m100_pct","SR M100 (%)","SR (%)"); pl(axes[1,1],"success_latency_m100_ms","Success Mean Step Latency M100 (ms)","Latency (ms)")
    for ax in axes[1]: ax.set_xlabel("Episode"); ax.set_xlim(0,6000)
    fig.suptitle(f"{t['task_name']} — {'COMPLETED' if completed else 'progress'} to Episode {min(ms,len(rows))}/{ms} (training-only)")
    fig.tight_layout(); png=bc.PLOTS/f"stage_{t['id']}_ep{ms}_curves.png"; pdf=bc.PLOTS/f"stage_{t['id']}_ep{ms}_curves.pdf"
    fig.savefig(png,dpi=int(bc.CONFIG["figures"]["dpi"]),bbox_inches="tight",facecolor="white"); fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
    last=rows[-1] if rows else {}
    w500=window(rows,max(1,int(last.get('episode',ms))-499),int(last.get('episode',ms))) if rows else None
    def avgw(a,b,key):
        vv=[]
        for r in rows:
            if a<=int(r.get("episode",0))<=b:
                v=fnum(r.get(key))
                if v is not None: vv.append(v)
        return float(np.mean(vv)) if vv else None
    def srw(a,b):
        sub=[r for r in rows if a<=int(r.get("episode",0))<=b]
        return sum(1 for r in sub if r.get("success"))/len(sub) if sub else None
    def succ_avg(a,b,keys):
        vv=[]
        for r in rows:
            if a<=int(r.get("episode",0))<=b and r.get("success"):
                for k in keys:
                    v=fnum(r.get(k))
                    if v is not None: vv.append(v); break
        return float(np.mean(vv)) if vv else None
    n=len(rows); a1,b1=1,min(500,n); a2,b2=max(1,n-499),n; a3,b3=max(1,n-999),n
    nonfinite=0; lrdev=0; batchdev=0
    for r in rows:
        if fnum(r.get("learning_rate")) is None or abs(fnum(r.get("learning_rate"))-float(t["fixed_lr"]))>1e-15: lrdev+=1
        bs=fnum(r.get("batch_size")); abs_=fnum(r.get("actual_batch_size"))
        if bs!=64 or (abs_ is not None and abs_!=64): batchdev+=1
        for k in ("episode_reward","compromise_reward","reward","avg_single_step_latency_ms","learning_rate","q_value","target_q","td_error","critic_loss_value","actor_loss_value","gradient_norm"):
            v=r.get(k)
            if isinstance(v,float) and not math.isfinite(v): nonfinite+=1
    qs=[fnum(r.get("q_value")) for r in rows if fnum(r.get("q_value")) is not None]
    tds=[abs(fnum(r.get("td_error"))) for r in rows if fnum(r.get("td_error")) is not None]
    cl=[fnum(r.get("critic_loss_value",r.get("critic_loss"))) for r in rows if fnum(r.get("critic_loss_value",r.get("critic_loss"))) is not None]
    al=[fnum(r.get("actor_loss_value",r.get("actor_loss"))) for r in rows if fnum(r.get("actor_loss_value",r.get("actor_loss"))) is not None]
    gn=[fnum(r.get("gradient_norm")) for r in rows if fnum(r.get("gradient_norm")) is not None]
    ents=[]; msh=[]
    for r in rows[-500:]:
        d=r.get("action_distribution")
        if isinstance(d,list) and d:
            p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); sm=p.sum()
            if sm>0:
                p=p/sm; nz=p[p>0]; ents.append(float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0); msh.append(float(p.max()))
    extra={"completed":completed,"first500_avg_reward":avgw(a1,b1,"episode_reward"),"last500_avg_reward":avgw(a2,b2,"episode_reward"),
           "last1000_avg_reward":avgw(a3,b3,"episode_reward"),
           "first500_sr_pct":(srw(a1,b1)*100 if srw(a1,b1) is not None else None),"last500_sr_pct":(srw(a2,b2)*100 if srw(a2,b2) is not None else None),
           "last1000_sr_pct":(srw(a3,b3)*100 if srw(a3,b3) is not None else None),
           "first500_L_success_ms":succ_avg(a1,b1,["success_single_step_latency_ms","avg_single_step_latency_ms"]),
           "last500_L_success_ms":succ_avg(a2,b2,["success_single_step_latency_ms","avg_single_step_latency_ms"]),
           "last500_C_success_ms":succ_avg(a2,b2,["success_cumulative_e2e_ms","cumulative_e2e_ms","cumulative_latency_ms"]),
           "lr_deviation_rows":lrdev,"batch_deviation_rows":batchdev,"nonfinite_count":nonfinite,
           "q_last":qs[-1] if qs else None,"q_max":max(qs) if qs else None,"q_last500_mean":float(np.mean(qs[-500:])) if qs else None,
           "td_abs_last500_mean":float(np.mean(tds[-500:])) if tds else None,"critic_loss_last500_mean":float(np.mean(cl[-500:])) if cl else None,
           "actor_loss_last500_mean":float(np.mean(al[-500:])) if al else None,"grad_norm_last500_mean":float(np.mean(gn[-500:])) if gn else None,
           "last500_entropy_mean":float(np.mean(ents)) if ents else None,"last500_max_node_share_mean":float(np.mean(msh)) if msh else None,
           "checkpoints_present":sorted(p.name for p in rd.glob("stage_*.pt")),"done_marker":(rd/"DONE").exists()}
    note=("COMPLETED 6000-episode task snapshot (training only; no closed-loop evaluation; cross-task final audit is separate)" if completed else "in-progress stage snapshot; not end-of-training final audit")
    summary={"time":bc.now_bjt(),"task_id":t["id"],"task_name":t["task_name"],"algorithm":t["algorithm"],"label":t["label"],"lr_group":t.get("lr_group"),
             "milestone_episode":ms,"reached_episode":int(last.get("episode",0)) if rows else 0,"history_rows_total":len(rows_all),
             "completed":completed,"mode":t["mode"],"fixed_lr":t["fixed_lr"],"batch_size":64,"hidden_dims":[256,256,256],
             "last_row":{k:last.get(k) for k in ("episode","learning_rate","actor_lr","critic_lr","batch_size","actual_batch_size","epsilon","q_value","target_q","td_error","critic_loss_value","actor_loss_value","gradient_norm","max_node_share","episode_time_sec")},
             "first500_last500_last1000":extra,"last500_summary":w500,"m100":roll[-1] if roll else None,"m200":roll200[-1] if roll200 else None,
             "curve_png":str(png),"curve_pdf":str(pdf),"curve_source":str(srcp),"note":note}
    bc.write_json_atomic(out,summary)
    mp=bc.DATA/"stage_milestones.csv"; prev=[]
    if mp.exists():
        try:
            with open(mp,newline='',encoding='utf-8') as f: prev=list(__import__('csv').DictReader(f))
        except Exception: prev=[]
    prev=[x for x in prev if not (x.get("task_id")==t["id"] and int(float(x.get("milestone_episode",-1)))==ms)]
    prev.append({"task_id":t["id"],"task_name":t["task_name"],"algorithm":t["algorithm"],"label":t["label"],"milestone_episode":ms,"reached_episode":summary["reached_episode"],
                 "m100_reward":(roll[-1]["reward"] if roll else None),"m200_reward":(roll200[-1]["reward"] if roll200 else None),
                 "m100_sr_pct":(roll[-1]["sr"] if roll else None),"m100_latency_ms":(roll[-1]["lat"] if roll else None),
                 "last500_avg_reward":(w500 or {}).get("avg_reward"),"last500_sr_pct":(w500 or {}).get("sr_pct"),
                 "q_mean":(w500 or {}).get("q_mean"),"td_abs_mean":(w500 or {}).get("td_abs_mean"),"critic_loss_mean":(w500 or {}).get("critic_loss_mean"),
                 "actual_lr":last.get("learning_rate"),"batch_size":last.get("batch_size"),"time":bc.now_bjt()})
    fields=["task_id","task_name","algorithm","label","milestone_episode","reached_episode","m100_reward","m200_reward","m100_sr_pct","m100_latency_ms","last500_avg_reward","last500_sr_pct","q_mean","td_abs_mean","critic_loss_mean","actual_lr","batch_size","time"]
    bc.write_csv(mp,prev,fieldnames=fields)
    L=[f"# {t['task_name']} — {'FINAL Task Report' if completed else 'Stage Report'} Episode {ms}","",f"- Generated: {bc.now_bjt()}",
       "- Note: "+("**COMPLETED 6000-episode task snapshot**; training-only, no closed-loop evaluation; cross-task final audit/report is separate." if completed else "**in-progress stage snapshot**; not final completion audit and not a closed-loop result."),
       f"- Task: {t['id']} / {t['label']} / algorithm={t['algorithm']} / fixed LR={t['fixed_lr']} / Batch=64 / [256,256,256] / mode={t['mode']}",
       f"- Progress: reached Episode {summary['reached_episode']} / 6000 (stage milestone {ms}); full inherited+new history rows={summary['history_rows_total']}","",
       "## Last row / rolling metrics","",
       f"- Last recorded LR={last.get('learning_rate')} (actor={last.get('actor_lr')}, critic={last.get('critic_lr')}), batch={last.get('batch_size')} (actual={last.get('actual_batch_size')}), epsilon={last.get('epsilon')}",
       f"- Reward M100={summary['m100']}; Reward M200={summary['m200']}",
       f"- Last500 summary: {json.dumps(w500,ensure_ascii=False)}","",
       "## Stability snapshot (last500)","",
       f"- Q mean={(w500 or {}).get('q_mean')}, |TD| mean={(w500 or {}).get('td_abs_mean')}, critic_loss mean={(w500 or {}).get('critic_loss_mean')}, actor_loss mean={(w500 or {}).get('actor_loss_mean')}","",
       "## Full-task metrics preview (real history up to this milestone)","",
       "| Metric | First500 | Last500 | Last1000 |","|---|---:|---:|---:|",
       f"| Avg Reward | {extra['first500_avg_reward']} | {extra['last500_avg_reward']} | {extra['last1000_avg_reward']} |",
       f"| SR (%) | {extra['first500_sr_pct']} | {extra['last500_sr_pct']} | {extra['last1000_sr_pct']} |",
       f"| Success single-step latency (ms) | {extra['first500_L_success_ms']} | {extra['last500_L_success_ms']} | — |",
       f"| Success cumulative latency (ms) | — | {extra['last500_C_success_ms']} | — |","",
       f"- Integrity preview: rows={len(rows_all)}, LR deviation rows={lrdev}, batch deviation rows={batchdev}, nonfinite={nonfinite}, DONE={extra['done_marker']}",
       f"- Stability full: Q last={extra['q_last']}, Q max={extra['q_max']}, |TD| last500 mean={extra['td_abs_last500_mean']}, critic_loss last500 mean={extra['critic_loss_last500_mean']}, actor_loss last500 mean={extra['actor_loss_last500_mean']}, grad_norm last500 mean={extra['grad_norm_last500_mean']}",
       f"- Action concentration last500: entropy mean={extra['last500_entropy_mean']}, max_node_share mean={extra['last500_max_node_share_mean']}","",
       f"- Checkpoints present: {extra['checkpoints_present']}",
       "## Artifacts","",f"- Curve PNG: `{png}`",f"- Curve PDF: `{pdf}`",f"- Source CSV: `{srcp}`",f"- Stage JSON: `{out}`"]
    rp=bc.REPORTS/f"STAGE_{t['id']}_EP{ms}.md"; bc.write_text_atomic(rp,"\n".join(L)+"\n")
    rp_final=None
    if completed:
        rp_final=bc.REPORTS/f"TASK_{t['id']}_EP6000_FINAL.md"; bc.write_text_atomic(rp_final,"\n".join(L)+"\n")
    print(json.dumps({"stage_report":str(rp),"task_final_report":(str(rp_final) if rp_final else None),"json":str(out),"png":str(png)},ensure_ascii=False))
if __name__=="__main__": main()
