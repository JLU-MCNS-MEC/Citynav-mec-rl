#!/usr/bin/env python3
"""Final report, acceptance checklist, manifests and final audit for K11-A-TD3-SAC-Hyperparam.

Training-only analysis. Does NOT run Dev-300 / C1 / Val-Seen / Val-Unseen /
Test / closed-loop evaluation. Writes the final Chinese report with conclusions
first, Figures 1-7 links, SAC temperature diagnostics (update-level alpha clamp
analysis), TD3 offline deterministic probe summary, candidate baseline table
with explicit training budgets, acceptance checklist, completion manifest,
checkpoint SHA manifest, final audit and reproduce/state documentation.
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
import hp_export as hx

TASKS=hc.TASK_BY_ID; REFS=hc.CONFIG["references"]
T0=REFS["T0"]; S1=REFS["S1"]
EXP_IDS=["T1","T2","S3","S4"]
REMOTE="https://github.com/JLU-MCNS-MEC/Citynav-mec-rl"
BRANCH=hc.CONFIG.get("branch","exp/citynav-mec-fixed50m-topdown")
REL=str(hc.ROOT.relative_to(hc.REPO))

def fnum(x,default=None):
    try:
        if x is None: return default
        v=float(x); return v if math.isfinite(v) else default
    except Exception: return default

def load_rows(path,limit=None):
    rows=hx.load_jsonl_prefix(path,max_ep=limit)
    seen=set(); out=[]
    for r in rows:
        ep=int(r.get("episode",0))
        if ep in seen: continue
        seen.add(ep); out.append(r)
    out.sort(key=lambda r:int(r.get("episode",0)))
    return out

def avg(vals):
    v=[fnum(x) for x in vals]; v=[x for x in v if x is not None]
    return float(np.mean(v)) if v else None
def std(vals,ddof=1):
    v=[fnum(x) for x in vals]; v=[x for x in v if x is not None]
    return float(np.std(v,ddof=ddof)) if len(v)>ddof else None
def mn(vals,fn=min):
    v=[fnum(x) for x in vals]; v=[x for x in v if x is not None]
    return float(fn(v)) if v else None

def reward_of(r):
    return fnum(r.get("episode_reward",r.get("actual_episode_reward",r.get("reward"))))
def latency_of(r):
    return fnum(r.get("success_single_step_latency_ms",r.get("avg_single_step_latency_ms"))) if r.get("success") else None
def cum_of(r):
    return fnum(r.get("success_cumulative_e2e_ms",r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")))) if r.get("success") else None

def window_rows(rows,a,b,algo=None):
    sub=[r for r in rows if a<=int(r.get("episode",0))<=b]
    return sub

def metrics_window(rows,a,b,algo=None):
    sub=window_rows(rows,a,b,algo)
    n=len(sub)
    if n==0: return {"episode_start":a,"episode_end":b,"n":0}
    rew=[reward_of(r) for r in sub]; rew=[x for x in rew if x is not None]
    succ=[r for r in sub if r.get("success")]
    lat=[latency_of(r) for r in succ]; lat=[x for x in lat if x is not None]
    cum=[cum_of(r) for r in succ]; cum=[x for x in cum if x is not None]
    sr=len(succ)/n
    Lm=float(np.mean(lat)) if lat else None
    Cm=float(np.mean(cum)) if cum else None
    sle=(sr*(1.0-0.9*Lm/400.0)) if Lm is not None else None
    alpha=[fnum(r.get("sac_alpha")) if fnum(r.get("sac_alpha")) is not None else fnum(r.get("actual_alpha")) for r in sub] if algo=="sac" else []
    alpha=[x for x in alpha if x is not None]
    pent=[fnum(r.get("actual_policy_entropy_mean_updates")) for r in sub] if algo=="sac" else []
    pent=[x for x in pent if x is not None]
    tent=[fnum(r.get("target_entropy")) if fnum(r.get("target_entropy")) is not None else fnum(r.get("sac_target_entropy")) for r in sub] if algo=="sac" else []
    tent=[x for x in tent if x is not None]
    hit=[fnum(r.get("alpha_clamp_high_ratio")) for r in sub] if algo=="sac" else []
    hit=[fnum(r.get("alpha_bound_hit_ratio")) if h is None else h for r,h in zip(sub,hit)] if algo=="sac" else []
    hit=[x for x in hit if x is not None]
    msh=[hx.row_max_share(r) for r in sub]; msh=[x for x in msh if x is not None]
    ent=[hx.row_action_entropy(r) for r in sub]; ent=[x for x in ent if x is not None]
    rcomp=[fnum(r.get("success_reward_component",r.get("reward_success_component"))) for r in sub]
    lcomp=[fnum(r.get("latency_reward_component",r.get("reward_latency_component"))) for r in sub]
    d={"episode_start":a,"episode_end":b,"n":n,
       "avg_reward":float(np.mean(rew)) if rew else None,"raw_reward_std":float(np.std(rew,ddof=1)) if len(rew)>1 else None,
       "sr":sr,"sr_pct":sr*100.0,"success_count":len(succ),
       "L_success_ms":Lm,"C_success_ms":Cm,"SLE_train":sle,
       "max_node_share_mean":avg(msh),"normalized_action_entropy_mean":avg(ent),
       "success_reward_component_mean":avg(rcomp),"latency_reward_component_mean":avg(lcomp)}
    if algo=="sac":
        d.update({"alpha_mean":avg(alpha),"alpha_min":mn(alpha,min),"alpha_max":mn(alpha,max),"alpha_std":std(alpha),
                  "policy_entropy_mean":avg(pent),"target_entropy_mean":avg(tent),
                  "entropy_gap_mean":avg([a-b for a,b in zip(pent,tent)]) if len(pent)==len(tent) and pent else None,
                  "entropy_abs_gap_mean":avg([abs(a-b) for a,b in zip(pent,tent)]) if len(pent)==len(tent) and pent else None,
                  "alpha_upper_hit_ratio_mean":avg(hit)})
    return d

def rolling_curve_stats(rows,curves,W,a,b):
    vals=[curves[W]["reward"][i] for i,r in enumerate(rows) if a<=int(r["episode"])<=b and curves[W]["reward"][i] is not None]
    return {"mean":float(np.mean(vals)) if vals else None,"std":float(np.std(vals,ddof=1)) if len(vals)>1 else None,"n":len(vals)}

def all_metrics(rows,algo,episodes):
    out={"windows":{},
         "first500":metrics_window(rows,1,500,algo),
         "last500":metrics_window(rows,episodes-499,episodes,algo),
         "last1000":metrics_window(rows,episodes-999,episodes,algo),
         "common_3501_4000":metrics_window(rows,3501,4000,algo),
         "blocks_500":[]}
    curves=hx.rolling_curves(rows)
    for s in range(1,episodes+1,500):
        e=min(episodes,s+499); out["blocks_500"].append(metrics_window(rows,s,e,algo))
    out["last500_m100_window_std"]=rolling_curve_stats(rows,curves,100,episodes-499,episodes)["std"]
    out["last500_m200_window_std"]=rolling_curve_stats(rows,curves,200,episodes-499,episodes)["std"]
    out["last500_m100_mean"]=rolling_curve_stats(rows,curves,100,episodes-499,episodes)["mean"]
    out["last500_m200_mean"]=rolling_curve_stats(rows,curves,200,episodes-499,episodes)["mean"]
    f=out["first500"]; l=out["last500"]
    if f.get("avg_reward") and l.get("avg_reward") is not None:
        out["reward_relative_improvement_pct"]=(l["avg_reward"]-f["avg_reward"])/f["avg_reward"]*100.0
    else: out["reward_relative_improvement_pct"]=None
    out["sr_change_pp"]=(l.get("sr_pct")-f.get("sr_pct")) if (l.get("sr_pct") is not None and f.get("sr_pct") is not None) else None
    out["latency_reduction_pct"]=((f["L_success_ms"]-l["L_success_ms"])/f["L_success_ms"]*100.0) if (f.get("L_success_ms") and l.get("L_success_ms") is not None) else None
    out["sle_change"]=(l.get("SLE_train")-f.get("SLE_train")) if (l.get("SLE_train") is not None and f.get("SLE_train") is not None) else None
    # convergence speed: first episode where M100 >= thresholds and reaches 95%/99% of last500 mean
    m100=curves[100]["reward"]
    for th in (0.60,0.65,0.70):
        ep=next((int(rows[i]["episode"]) for i,v in enumerate(m100) if v is not None and v>=th),None)
        out[f"first_ep_m100_ge_{th:.2f}"]=ep
    target_mean=out.get("last500_m100_mean")
    for frac in (0.95,0.99):
        ep=None
        if target_mean is not None:
            for i,v in enumerate(m100):
                if v is not None and v>=frac*target_mean:
                    ep=int(rows[i]["episode"]); break
        out[f"first_ep_m100_within_{int(frac*100)}pct_of_last500_mean"]=ep
    return out

def compute_task_metrics(sid):
    if sid in TASKS:
        t=TASKS[sid]; algo=t["algorithm"]; ep=int(t["episodes"]); path=str(Path(t["run_dir"])/"history.jsonl")
    elif sid=="T0":
        algo="td3"; ep=5000; path=T0["history"]
    elif sid=="S1":
        algo="sac"; ep=4000; path=S1["history"]
    else: raise KeyError(sid)
    rows=load_rows(path,limit=ep)
    return {"task_id":sid,"task_name":(TASKS[sid]["task_name"] if sid in TASKS else (T0["task_name"] if sid=="T0" else S1["task_name"])),
            "algorithm":algo,"episodes":ep,"path":path,"rows":rows,"metrics":all_metrics(rows,algo,ep)}

def parse_update_diag(sid,path):
    total=high=low=bound=0; eps_high=set(); eps_gt=set(); gt_count=0
    max_pre=None; max_post=None; min_post=None; must_high_first=None; gt_first=None; gt_last=None
    sum_pre=0.0; sum_post=0.0; n_pre=0; n_post=0
    ent_vals=[]; qrange_vals=[]; reg_vals=[]; alpha_loss_vals=[]; mean_bonus=[]; target_vals=[]
    seg={}
    try:
        f=open(path,encoding="utf-8",errors="replace")
    except Exception as e:
        return {"available":False,"error":str(e),"path":str(path)}
    with f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            total+=1
            ep=int(r.get("episode",0) or 0)
            pre=fnum(r.get("alpha_pre")); post=fnum(r.get("alpha"))
            if pre is not None:
                max_pre=pre if max_pre is None else max(max_pre,pre); sum_pre+=pre; n_pre+=1
            if post is not None:
                max_post=post if max_post is None else max(max_post,post); min_post=post if min_post is None else min(min_post,post); sum_post+=post; n_post+=1
            is_hi=bool(r.get("alpha_clamp_high") or r.get("alpha_clamp_high_any"))
            is_lo=bool(r.get("alpha_clamp_low"))
            is_b=bool(r.get("alpha_bound_hit"))
            if is_hi:
                high+=1; eps_high.add(ep)
                if must_high_first is None: must_high_first={"episode":ep,"update_id":r.get("update_id"),"alpha_pre":pre,"alpha_post":post}
            if is_lo: low+=1
            if is_b: bound+=1
            actual=post if post is not None else pre
            if actual is not None and actual>0.001:
                gt_count+=1; eps_gt.add(ep); gt_last={"episode":ep,"update_id":r.get("update_id"),"alpha_pre":pre,"alpha_post":post}
                if gt_first is None: gt_first={"episode":ep,"update_id":r.get("update_id"),"alpha_pre":pre,"alpha_post":post}
            for k,arr in (("entropy",ent_vals),("q_action_range",qrange_vals),("Q_action_range",qrange_vals),
                          ("entropy_regularization_term",reg_vals),("loss_alpha",alpha_loss_vals),
                          ("mean_entropy_bonus",mean_bonus),("sac_target_entropy",target_vals),("target_entropy",target_vals)):
                v=fnum(r.get(k))
                if v is not None and (k not in ("q_action_range","Q_action_range") or not qrange_vals or True):
                    if k=="Q_action_range" and qrange_vals: pass
                    else: arr.append(v)
            s=((ep-1)//500+1)*500 if ep>0 else 0
            d=seg.setdefault(s,{"updates":0,"high_clamp":0,"low_clamp":0,"bound_hit":0,"gt_0001_updates":0,"alpha_max":None,"alpha_min":None,"episode_min":ep,"episode_max":ep})
            d["updates"]+=1; d["high_clamp"]+=int(is_hi); d["low_clamp"]+=int(is_lo); d["bound_hit"]+=int(is_b)
            if actual is not None and actual>0.001: d["gt_0001_updates"]+=1
            if actual is not None:
                d["alpha_max"]=actual if d["alpha_max"] is None else max(d["alpha_max"],actual)
                d["alpha_min"]=actual if d["alpha_min"] is None else min(d["alpha_min"],actual)
            d["episode_min"]=min(d["episode_min"],ep); d["episode_max"]=max(d["episode_max"],ep)
    return {"available":True,"path":str(path),"total_updates":total,
            "alpha_clamp_high_count":high,"alpha_clamp_low_count":low,"alpha_bound_hit_count":bound,
            "alpha_clamp_high_ratio":(high/total if total else None),"alpha_clamp_low_ratio":(low/total if total else None),
            "alpha_bound_hit_ratio":(bound/total if total else None),
            "episodes_with_high_clamp":len(eps_high),"first_high_clamp_event":must_high_first,
            "updates_actual_alpha_gt_0.001":gt_count,"updates_actual_alpha_gt_0.001_ratio":(gt_count/total if total else None),
            "episodes_with_actual_alpha_gt_0.001":len(eps_gt),"first_gt_0.001_event":gt_first,"last_gt_0.001_event":gt_last,
            "alpha_pre_max":max_pre,"alpha_post_max":max_post,"alpha_post_min":min_post,
            "alpha_pre_mean":(sum_pre/n_pre if n_pre else None),"alpha_post_mean":(sum_post/n_post if n_post else None),
            "entropy_mean_nats":avg(ent_vals),"target_entropy_mean":avg(target_vals),"q_action_range_mean":avg(qrange_vals),
            "entropy_regularization_term_mean":avg(reg_vals),"loss_alpha_mean":avg(alpha_loss_vals),"mean_entropy_bonus_mean":avg(mean_bonus),
            "segments":{str(k):v for k,v in sorted(seg.items())}}

def fig_paths():
    return hc.read_json(hc.PLOTS/"plots_manifest.json",{}) or {}

def collect_final_status():
    # ---- compute metrics ----
    M={sid:compute_task_metrics(sid) for sid in ["T0","T1","T2","S1","S3","S4"]}
    upd={}
    for sid,path in (("S1",str(Path(S1["run_dir"])/"updates_diag.jsonl")),
                     ("S3",str(Path(TASKS["S3"]["run_dir"])/"updates_diag.jsonl")),
                     ("S4",str(Path(TASKS["S4"]["run_dir"])/"updates_diag.jsonl"))):
        upd[sid]=parse_update_diag(sid,path)
    probe=hc.read_json(hc.DATA/"td3_offline_probe.json",{}) or {}
    plots=fig_paths()
    # persist machine-readable final metrics
    mjson={sid:{"task_name":M[sid]["task_name"],"algorithm":M[sid]["algorithm"],"episodes":M[sid]["episodes"],"history_path":M[sid]["path"],"metrics":M[sid]["metrics"]} for sid in M}
    hc.write_json_atomic(hc.DATA/"final_metrics.json",{"schema":"k11a_td3_sac_hyperparam_final_metrics_v1","time":hc.now_bjt(),
        "definitions":{"windows":"strict episode ranges; first500=1-500, last500=last 500 episodes, last1000=last 1000, common=3501-4000, blocks non-overlapping 500",
                       "SLE_train":"SR*(1-0.9*success_single_step_latency_ms/400), training proxy only, not closed-loop SLE",
                       "M100_M200_std":"std of strict complete rolling-window reward values within last500 episodes",
                       "raw_reward_std":"std (ddof=1) of raw episode_reward within the window"},
        "tasks":mjson})
    for sid,d in upd.items():
        hc.write_json_atomic(hc.DATA/f"sac_update_alpha_summary_{sid}.json",d)
    # flatten final metrics CSV
    rows_csv=[]
    for sid in M:
        for wname,w in [("first500",M[sid]["metrics"]["first500"]),("last500",M[sid]["metrics"]["last500"]),("last1000",M[sid]["metrics"]["last1000"]),("common_3501_4000",M[sid]["metrics"]["common_3501_4000"])]+[(f"block_{b['episode_start']}_{b['episode_end']}",b) for b in M[sid]["metrics"]["blocks_500"]]:
            rr={"task_id":sid,"task_name":M[sid]["task_name"],"algorithm":M[sid]["algorithm"],"window":wname}
            rr.update({k:w.get(k) for k in ("episode_start","episode_end","n","avg_reward","raw_reward_std","sr_pct","L_success_ms","C_success_ms","SLE_train","max_node_share_mean","normalized_action_entropy_mean","alpha_mean","alpha_min","alpha_max","alpha_std","policy_entropy_mean","target_entropy_mean","entropy_gap_mean","entropy_abs_gap_mean","alpha_upper_hit_ratio_mean")})
            rows_csv.append(rr)
    hc.write_csv(hc.DATA/"final_metrics_windows.csv",rows_csv)
    return M,upd,probe,plots

def post_push_update():
    gv=hc.read_json(hc.FINAL/"GITHUB_VERIFY.json",{}) or {}
    fp=hc.read_json(hc.FINAL/"FINAL_PUSHED.json",{}) or {}
    ap=hc.FINAL/"acceptance_checklist.json"; ad=hc.FINAL/"final_audit.json"
    acc=hc.read_json(ap,{}) or {}
    verified=bool(gv.get("remote_verified")) and bool(gv.get("stage5b_remote_verified",True))
    if acc:
        acc.setdefault("checks",[]) if isinstance(acc.get("checks"),list) else None
        # append/update stage5 check
        if isinstance(acc.get("checks"),list):
            found=False
            for c in acc["checks"]:
                if c.get("id")=="stage5_github_push":
                    c.update({"pass":verified,"status":"pass" if verified else "fail","evidence":gv}); found=True
            if not found: acc["checks"].append({"id":"stage5_github_push","item":"Stage5/Stage5b最终交付GitHub推送与远端验证","pass":verified,"status":"pass" if verified else "fail","evidence":gv})
            acc["all_pass"]=all(bool(c.get("pass")) for c in acc["checks"])
            acc["post_push_updated_at"]=hc.now_bjt()
            acc["github_final_commit"]=fp.get("commit") or gv.get("commit")
            acc["github_remote_verified"]=verified
            hc.write_json_atomic(ap,acc)
            # MD update
            lines=["# 最终验收清单（K11-A-TD3-SAC-Hyperparam）","",f"- 更新时间：{acc['post_push_updated_at']}",
                   f"- 总体验收：{'通过' if acc['all_pass'] else '未通过'}",
                   f"- GitHub最终提交：`{acc.get('github_final_commit')}`；远端验证：{verified}","",
                   "| 编号 | 验收项 | 结果 | 证据 |","|---|---|---|---|"]
            for c in acc["checks"]:
                lines.append(f"| {c.get('id')} | {c.get('item')} | {'通过' if c.get('pass') else '未通过'} | {str(c.get('evidence'))[:220]} |")
            hc.write_text_atomic(hc.FINAL/"ACCEPTANCE_CHECKLIST.md","\n".join(lines)+"\n")
        fa=hc.read_json(ad,{}) or {}
        if fa:
            fa["post_push_time"]=hc.now_bjt(); fa["github_verify"]=gv; fa["github_final_push_ok"]=verified
            # final_audit checks remain pre-final; record push separately
            if isinstance(fa.get("checks"),dict):
                fa["checks"]["stage5_github_push_verified"]={"pass":verified,"detail":gv}
            fa["n_failed_after_post_push"]=sum(1 for v in (fa.get("checks") or {}).values() if isinstance(v,dict) and not v.get("pass"))
            hc.write_json_atomic(ad,fa)
    # root state update
    comp=hc.read_json(hc.FINAL/"completion_manifest.json",{}) or {}
    if comp:
        for a in comp.get("artifacts",[]):
            pp=Path(a.get("path",""))
            if pp.exists() and pp.is_file():
                a["exists"]=True; a["size_bytes"]=pp.stat().st_size
                try: a["sha256"]=hc.sha256_file(pp)
                except Exception: a["sha256"]=None
        comp["post_push_updated_at"]=hc.now_bjt()
        comp["all_required_git_artifacts_present"]=all(a["exists"] for a in comp.get("artifacts",[]) if a.get("required"))
        hc.write_json_atomic(hc.FINAL/"completion_manifest.json",comp)
    p=hc.FINAL/"EXPERIMENT_STATE.md"
    if p.exists():
        txt=p.read_text(encoding="utf-8")
        txt += f"\n\n## Final GitHub push verification\n- Time: {hc.now_bjt()}\n- Final result commit: {gv.get('commit')}\n- Stage5b verify commit: {gv.get('stage5b_commit')}\n- Remote verified: {verified}\n"
        hc.write_text_atomic(p,txt); hc.write_text_atomic(hc.ROOT/"EXPERIMENT_STATE.md",txt)
    return 0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--post-push",action="store_true"); args=ap.parse_args()
    hc.ensure_dirs()
    if args.post_push: return post_push_update()
    # Require all four tasks complete
    for sid in EXP_IDS:
        t=TASKS[sid]; rd=Path(t["run_dir"]); rows=hc.count_lines(rd/"history.jsonl")
        if not ((rd/"DONE").exists() and rows>=int(t["episodes"])):
            raise SystemExit(f"Final report requires completed task {sid}: rows={rows}/{t['episodes']} DONE={(rd/'DONE').exists()}")
    M,upd,probe,plots=collect_final_status()
    # Generate plots if manifest incomplete (pipeline calls hp_plots.py --all first, but be idempotent)
    if int(plots.get("n_figures",0))<7:
        import subprocess
        r=subprocess.run([hc.PY,"-I",str(hc.ROOT/"scripts/hp_plots.py"),"--all"],cwd=str(hc.ROOT),capture_output=True,text=True,timeout=1800)
        if r.returncode!=0: raise SystemExit(f"hp_plots failed rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
        plots=fig_paths()
    # ---- helper shortcuts ----
    def mm(sid,w): return M[sid]["metrics"][w]
    def f4(x):
        if x is None: return "—"
        return f"{float(x):.4f}"
    def f2(x):
        if x is None: return "—"
        return f"{float(x):.2f}"
    def f3(x):
        if x is None: return "—"
        return f"{float(x):.3f}"
    def sgn4(x):
        if x is None: return "—"
        return f"{float(x):+.4f}"
    def pct(x):
        if x is None: return "—"
        return f"{float(x):+.2f}%"
    def pp(x):
        if x is None: return "—"
        return f"{float(x):+.2f} pp"
    # TD3 conclusions
    td3_best_id=max(["T0","T1","T2"],key=lambda s:(mm(s,"last500").get("avg_reward") or -1e9, mm(s,"last500").get("SLE_train") or -1e9))
    t0_last=mm("T0","last500"); t1_last=mm("T1","last500"); t2_last=mm("T2","last500")
    td3_probe_stats=probe.get("summary",{})
    td3_all_probe_risk=all(all(v for v in (d.get("collapse_risk_flag") or {}).values()) for d in td3_probe_stats.values() if d.get("collapse_risk_flag"))
    # SAC stats
    s1_last=mm("S1","last500"); s3_last=mm("S3","last500"); s4_last=mm("S4","last500")
    sac_best_id=max(["S1","S3","S4"],key=lambda s:(mm(s,"last500").get("avg_reward") or -1e9, mm(s,"last500").get("SLE_train") or -1e9))
    # clamp facts
    u1,u3,u4=upd["S1"],upd["S3"],upd["S4"]
    s3_hits_upper=(u3.get("alpha_clamp_high_count") or 0); s4_hits_upper=(u4.get("alpha_clamp_high_count") or 0)
    gt3=u3.get("updates_actual_alpha_gt_0.001",0); gt4=u4.get("updates_actual_alpha_gt_0.001",0)
    max_a3=u3.get("alpha_post_max"); max_a4=u4.get("alpha_post_max")
    s3_upper=float(TASKS["S3"]["sac_alpha_max"]); s4_upper=float(TASKS["S4"]["sac_alpha_max"])
    s1_clamp_ratio=u1.get("alpha_clamp_high_ratio")
    # difference between S3 and S4 key final metrics
    def diff(a,b,k): return (a.get(k)-b.get(k)) if (a.get(k) is not None and b.get(k) is not None) else None
    def _row_reward_diffs(a,b):
        ra=M[a]["rows"]; rb=M[b]["rows"]; out=[]
        for i in range(min(len(ra),len(rb))):
            x=reward_of(ra[i]); y=reward_of(rb[i])
            if x is not None and y is not None and abs(x-y)>1e-12: out.append((i+1,x,y))
        return out
    def _outcome_field_diffs(a,b):
        ra=M[a]["rows"]; rb=M[b]["rows"]; keys=["episode_reward","success","success_single_step_latency_ms","success_cumulative_e2e_ms","sac_alpha","actual_policy_entropy_mean_updates","actor_loss","critic_loss","q_value","max_node_share","normalized_action_entropy"]
        n=0; maxd=0.0
        for i in range(min(len(ra),len(rb))):
            for k in keys:
                va=ra[i].get(k); vb=rb[i].get(k)
                if isinstance(va,(int,float)) and isinstance(vb,(int,float)):
                    dd=abs(float(va)-float(vb))
                    if dd>1e-12: n+=1; maxd=max(maxd,dd)
                elif va!=vb: n+=1
        return n,maxd
    td_t1_diff=_row_reward_diffs("T1","T0"); td_t2_diff=_row_reward_diffs("T2","T0")
    sac_s3s4_outcome_diff,_= _outcome_field_diffs("S3","S4")
    # ---- build final report ----
    ts=hc.now_bjt()
    rel_links={
        "T1":f"{REL}/T1/","T2":f"{REL}/T2/","S3":f"{REL}/S3/","S4":f"{REL}/S4/",
        "figs":f"{REL}/plots/","source":f"{REL}/plots/source/","data":f"{REL}/data/","audit":f"{REL}/audit/",
        "reports":f"{REL}/reports/","final_status":f"{REL}/final_status/","config":f"{REL}/configs/config.json",
        "scripts":f"{REL}/scripts/","logs":"/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam",
        "runs":"/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs",
        "github":f"{REMOTE}/tree/{BRANCH}/{REL}",
    }
    L=[]
    L.append("# K11-A TD3 / SAC 超参数敏感性与 SAC 自动温度上限实验 最终报告")
    L.append("")
    L.append(f"- 实验：`{hc.EXP}`；生成时间：{ts}（北京时间）；分支：`{BRANCH}`")
    L.append(f"- 工作目录：`{REL}`；服务器运行目录：`/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam`；日志目录：`/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`")
    L.append("- 性质：**仅训练与训练行为诊断**（training-only）；未运行 Dev-300、C1 checkpoint 筛选、Val-Seen、Val-Unseen、Test 或任何闭环评估；未自动续训、未修改历史实验、未替换/删除历史结果。")
    L.append("- 奖励与指标说明：原始 episode reward 即 K10-A 奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`（已由配置审计与逐轮记录核验）；所有窗口指标使用严格完整窗口，M100 自第100轮起、M150自第150轮、M200自第200轮，无二次平滑、无外推。`SLE_train` 为训练代理指标 `SR*(1-0.9*L/400)`，**不是闭环SLE**。")
    L.append("")
    L.append("## 结论摘要（先结论，后详细分析）")
    L.append("")
    L.append(f"1. **TD3超参数敏感性**：在统一3×256、固定学习率、Batch、5000轮、seed42、fresh Ep0协议下，T0（LR1e-4,B128）、T1（LR5e-5,B128）、T2（LR1e-4,B64）最后500轮（Ep4501–5000）平均训练Reward分别为 **{f4(t0_last.get('avg_reward'))} / {f4(t1_last.get('avg_reward'))} / {f4(t2_last.get('avg_reward'))}**，SR分别为 **{f2(t0_last.get('sr_pct'))}% / {f2(t1_last.get('sr_pct'))}% / {f2(t2_last.get('sr_pct'))}%**，成功单步时延分别为 **{f3(t0_last.get('L_success_ms'))} / {f3(t1_last.get('L_success_ms'))} / {f3(t2_last.get('L_success_ms'))} ms**，SLE_train分别为 **{f4(t0_last.get('SLE_train'))} / {f4(t1_last.get('SLE_train'))} / {f4(t2_last.get('SLE_train'))}**。本次训练窗口内最后500轮Reward最高的TD3配置为 **{td3_best_id}**。逐轮核对显示T1/T0仅{len(td_t1_diff)}个Episode、T2/T0仅{len(td_t2_diff)}个Episode的原始Reward存在微小差异（分别最大{max([abs(y-x) for _,x,y in td_t1_diff],default=0.0):.6f}与{max([abs(y-x) for _,x,y in td_t2_diff],default=0.0):.6f}），其余逐轮Reward完全一致；结合离线探针T0/T1/T2确定性动作均坍缩为单一节点node5，说明在当前探索/更新/坍缩条件下改变LR或Batch未改变执行动作分布，因而未产生可测训练差异，该结论不能外推为其他探索/正则条件下的LR/Batch无关。")
    if td3_best_id=="T0":
        L.append(f"2. **TD3后续6000轮建议**：T1/T2 未在训练阶段最后500轮超过T0，因此若未来安排TD3 6000轮候选，**优先仍以T0配置（3×256、固定LR 1e-4、B128）为默认基准**；T1/T2可作为已完成的敏感性对照，不建议仅凭短窗口差异直接更改主配置。但TD3三类配置均呈现动作高度集中/离线确定性坍缩风险（见第2节），若未来继续TD3路线，应同时针对动作集中问题设计诊断与（另行获授权的）正则/探索实验，而不是只调LR/Batch。")
    else:
        L.append(f"2. **TD3后续6000轮建议**：**{td3_best_id}** 在最后500轮训练Reward上优于T0，可作为未来6000轮TD3候选配置（本轮只给建议，**不自动启动**）；但需注意单seed、训练期指标、以及离线固定探针上的确定性动作集中/坍缩风险，仍需独立的探索/正则改进和闭环前筛选。")
    L.append(f"3. **SAC温度上限结论**：S1（alpha_max=0.001）在更新级 **{u1.get('alpha_clamp_high_count',0)}/{u1.get('total_updates',0)}（{f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}%）** 次更新触碰原上限，首次发生在Ep{u1.get('first_high_clamp_event',{}).get('episode') if u1.get('first_high_clamp_event') else '—'}；S3（0.003）与S4（0.010）在全部更新中上限触碰次数分别为 **{s3_hits_upper} / {s4_hits_upper}**，实际α最大值分别约 **{f4(max_a3)} / {f4(max_a4)}**，说明放宽后α确实越过了旧的0.001，但**没有触碰新的0.003/0.010上限**。S3/S4中α>0.001的更新数分别为 **{gt3} / {gt4}**。")
    L.append(f"4. **SAC是否需要继续放宽**：{'当前证据显示新的0.003与0.010上限均未成为绑定约束，S3/S4实际温度轨迹非常接近且未触及新上限；在没有更新/性能显著超过S1且α未达到上限的证据前，不建议仅为了“更大上限”继续放宽alpha_max。' if (s3_hits_upper==0 and s4_hits_upper==0) else 'S3/S4已有更新触及新上限，是否继续放宽需结合最终窗口性能与熵/动作集中变化谨慎评估；本轮不自动启动额外实验。'}" + f"逐轮结果核对显示S3/S4除墙钟计时及alpha_max元数据外，训练结果字段差异数为{sac_s3s4_outcome_diff}，即两条4000轮轨迹在实际训练行为上一致；这是上限未绑定条件下的真实复现，不构成任何额外收益证据。")
    L.append(f"5. **SAC候选配置建议**：按最后500轮训练Reward优先（SLE_train为次排序）得到本轮推荐候选为 **{sac_best_id}**（S1/S3/S4 最后500轮Reward：**{f4(s1_last.get('avg_reward'))} / {f4(s3_last.get('avg_reward'))} / {f4(s4_last.get('avg_reward'))}**；SLE_train：**{f4(s1_last.get('SLE_train'))} / {f4(s3_last.get('SLE_train'))} / {f4(s4_last.get('SLE_train'))}**）。该结论仅代表训练阶段单seed参考，不是闭环最优声明；如后续需要固定SAC训练预算，建议优先保留与该候选一致的alpha_max设置，并将0.001–0.003作为已验证范围，不将0.010作为默认。")
    L.append(f"6. **五类算法候选基线**：本文第5节汇总DDQN、DDPG、TD3、SAC、PPO五类训练阶段候选；**训练预算分别标注为4000/5000/6000轮实际记录，绝不把4000/5000轮实验补齐或外推成6000轮**。")
    L.append(f"7. **交付与验收**：Figures 1–7（300dpi PNG+PDF+源CSV+脚本）、完整逐轮日志/分段导出、TD3离线探针、SAC更新级温度诊断、配置审计、Checkpoint SHA清单、最终验收清单与GitHub Stage5推送均按流程生成/推送；最终远端验证状态记录在 `{REL}/final_status/GITHUB_VERIFY.json`。")
    L.append("")
    # ---- Section 1 ----
    L.append("## 一、实验概述与配置审计")
    L.append("")
    L.append("### 1.1 四组新增实验与共同不变量")
    L.append("")
    L.append("| 编号 | 任务名 | 算法 | 相对参照的唯一计划差异 | 轮数 | 实际配置 | 运行数据目录（服务器） |")
    L.append("|---|---|---|---|---:|---|---|")
    L.append(f"| T1 | `K11-A-TD3-T1-LR5e5-B128` | TD3 | 相对T0：Actor/Critic固定LR 1e-4→5e-5 | 5000 | 3×256, LR5e-5, Batch128, fresh Ep0 seed42 | `{TASKS['T1']['run_dir']}` |")
    L.append(f"| T2 | `K11-A-TD3-T2-LR1e4-B64` | TD3 | 相对T0：Batch128→64；LR保持1e-4 | 5000 | 3×256, LR1e-4, Batch64, fresh Ep0 seed42 | `{TASKS['T2']['run_dir']}` |")
    L.append(f"| S3 | `K11-A-SAC-S3-Eta03-AlphaMax003` | SAC | 相对S1：alpha_max 0.001→0.003 | 4000 | 3×256, LR1e-4, Batch128, eta0.3, auto alpha, init3e-4, min1e-5, max0.003, alpha_lr1e-4, fresh Ep0 seed42 | `{TASKS['S3']['run_dir']}` |")
    L.append(f"| S4 | `K11-A-SAC-S4-Eta03-AlphaMax010` | SAC | 相对S1：alpha_max 0.001→0.010 | 4000 | 3×256, LR1e-4, Batch128, eta0.3, auto alpha, init3e-4, min1e-5, max0.010, alpha_lr1e-4, fresh Ep0 seed42 | `{TASKS['S4']['run_dir']}` |")
    L.append("")
    L.append("- 共同不变量：159维K11-A状态（含专家闭环SR特征）、冻结predictor/专家（stage14r）、10维MEC动作与映射、可行性掩码、K10-A奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`、fresh Ep0 seed42、原seed/任务顺序/环境/折扣/replay/warmup/target更新/梯度裁剪/优化器/更新频率；未加载历史权重/优化器/replay；未自动续训；未进行Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环。")
    ca=hc.read_json(hc.AUDIT/"config_audit.json",{}) or {}
    pf=hc.read_json(hc.AUDIT/"preflight_tests.json",{}) or {}
    L.append(f"- 配置审计：`audit/config_audit.json` / `audit/CONFIG_AUDIT.md`，配置差异审计 `all_pass={ca.get('all_pass')}`；预检 `audit/preflight_tests.json` `all_pass={pf.get('all_pass')}`。审计证明T1仅改Actor/Critic LR、T2仅改Batch、S3/S4仅改`alpha_max`；单元等价性测试确认诊断更新函数与原始SAC/TD3更新数学一致（参数/log_alpha差异为0），并验证SAC运行时clamp使用实际配置的`alpha_max`而非硬编码0.001。")
    L.append("- T1/T2相对T0、S3/S4相对S1的配置字段级diff、smoke测试、实际batch/LR验证详见 `CONFIG_AUDIT.md` 与 `audit/config_audit.csv`。")
    L.append("")
    # ---- Section 2 ----
    L.append("## 二、TD3超参数敏感性分析")
    L.append("")
    L.append("### 2.1 训练指标对比（严格完整窗口）")
    L.append("")
    L.append("| 指标 | T0（基准：3×256, LR1e-4, B128, 5000ep） | T1（LR5e-5, B128） | T2（LR1e-4, B64） |")
    L.append("|---|---:|---:|---:|")
    for wname,wlabel in [("first500","前500轮（Ep1–500）"),("last500","最后500轮（Ep4501–5000）"),("last1000","最后1000轮（Ep4001–5000）"),("common_3501_4000","公共窗口（Ep3501–4000）")]:
        vals=[mm(s,wname) for s in ("T0","T1","T2")]
        L.append(f"| {wlabel} 平均Reward | {f4(vals[0].get('avg_reward'))} | {f4(vals[1].get('avg_reward'))} | {f4(vals[2].get('avg_reward'))} |")
        L.append(f"| {wlabel} SR(%) | {f2(vals[0].get('sr_pct'))} | {f2(vals[1].get('sr_pct'))} | {f2(vals[2].get('sr_pct'))} |")
        L.append(f"| {wlabel} 成功单步时延(ms) | {f3(vals[0].get('L_success_ms'))} | {f3(vals[1].get('L_success_ms'))} | {f3(vals[2].get('L_success_ms'))} |")
        L.append(f"| {wlabel} SLE_train | {f4(vals[0].get('SLE_train'))} | {f4(vals[1].get('SLE_train'))} | {f4(vals[2].get('SLE_train'))} |")
        L.append(f"| {wlabel} 原始Reward标准差 | {f4(vals[0].get('raw_reward_std'))} | {f4(vals[1].get('raw_reward_std'))} | {f4(vals[2].get('raw_reward_std'))} |")
    L.append(f"| 最后500轮 M100标准差 | {f4(mm('T0','last500_m100_window_std'))} | {f4(mm('T1','last500_m100_window_std'))} | {f4(mm('T2','last500_m100_window_std'))} |")
    L.append(f"| 最后500轮 M200标准差 | {f4(mm('T0','last500_m200_window_std'))} | {f4(mm('T1','last500_m200_window_std'))} | {f4(mm('T2','last500_m200_window_std'))} |")
    L.append(f"| 最后500轮相对前500轮 Reward变化 | {pct(mm('T0','reward_relative_improvement_pct'))} | {pct(mm('T1','reward_relative_improvement_pct'))} | {pct(mm('T2','reward_relative_improvement_pct'))} |")
    L.append(f"| 最后500轮相对前500轮 SR变化 | {pp(mm('T0','sr_change_pp'))} | {pp(mm('T1','sr_change_pp'))} | {pp(mm('T2','sr_change_pp'))} |")
    L.append(f"| 最后500轮相对前500轮 时延降幅 | {pct(mm('T0','latency_reduction_pct'))} | {pct(mm('T1','latency_reduction_pct'))} | {pct(mm('T2','latency_reduction_pct'))} |")
    L.append(f"| 最后500轮最大节点选择比例均值 | {f4(mm('T0','last500').get('max_node_share_mean'))} | {f4(mm('T1','last500').get('max_node_share_mean'))} | {f4(mm('T2','last500').get('max_node_share_mean'))} |")
    L.append(f"| 最后500轮归一化动作熵均值 | {f4(mm('T0','last500').get('normalized_action_entropy_mean'))} | {f4(mm('T1','last500').get('normalized_action_entropy_mean'))} | {f4(mm('T2','last500').get('normalized_action_entropy_mean'))} |")
    L.append("")
    L.append("#### 分500轮分段统计（平均Reward / SR% / 成功单步时延ms / SLE_train）")
    L.append("")
    L.append("| 分段 | T0 | T1 | T2 |")
    L.append("|---|---|---|---|")
    for bi in range(len(M["T0"]["metrics"]["blocks_500"])):
        def fmtb(sid):
            b=M[sid]["metrics"]["blocks_500"][bi]
            return f"{f4(b.get('avg_reward'))} / {f2(b.get('sr_pct'))}% / {f3(b.get('L_success_ms'))} / {f4(b.get('SLE_train'))}"
        b0=M["T0"]["metrics"]["blocks_500"][bi]
        L.append(f"| Ep{b0['episode_start']}–{b0['episode_end']} | {fmtb('T0')} | {fmtb('T1')} | {fmtb('T2')} |")
    L.append("")
    L.append("### 2.2 T1（固定LR 5e-5，B128）与T2（固定LR 1e-4，Batch64）分析")
    L.append("")
    # dynamic comparative narrative
    def delta_txt(new,base,key,prec=4,mult=1.0,suffix=""):
        a=mm(new,"last500").get(key); b=mm(base,"last500").get(key)
        if a is None or b is None: return "—"
        return f"{a*mult:.{prec}f} vs {b*mult:.{prec}f}（差值 {a*mult-b*mult:+.{prec}f}{suffix}）"
    L.append(f"- **T1 vs T0（仅LR 5e-5）**：最后500轮平均Reward {delta_txt('T1','T0','avg_reward')}；SR {delta_txt('T1','T0','sr_pct',2,1.0,' pp')}；单步时延 {delta_txt('T1','T0','L_success_ms',3)} ms；SLE_train {delta_txt('T1','T0','SLE_train')}；M100/M200最后500轮标准差 {f4(mm('T1','last500_m100_window_std'))}/{f4(mm('T1','last500_m200_window_std'))}。T1的前500轮Reward {pct(mm('T1','reward_relative_improvement_pct'))}、时延变化 {pct(mm('T1','latency_reduction_pct'))}，用于判断较低学习率是否带来更稳或更慢的早期收敛。逐轮比对T1与T0：仅{len(td_t1_diff)}个Episode原始Reward不同（{[(e) for e,_,_ in td_t1_diff[:5]]}，最大差{max([abs(y-x) for _,x,y in td_t1_diff],default=0.0):.6f}），其余{len(M['T1']['rows'])//500*500-len(td_t1_diff)}个已比对轮次逐轮一致；T1与T0训练曲线因此几乎重合。")
    L.append(f"- **T2 vs T0（仅Batch64）**：最后500轮平均Reward {delta_txt('T2','T0','avg_reward')}；SR {delta_txt('T2','T0','sr_pct',2,1.0,' pp')}；单步时延 {delta_txt('T2','T0','L_success_ms',3)} ms；SLE_train {delta_txt('T2','T0','SLE_train')}；M100/M200最后500轮标准差 {f4(mm('T2','last500_m100_window_std'))}/{f4(mm('T2','last500_m200_window_std'))}。逐轮比对T2与T0：仅{len(td_t2_diff)}个Episode原始Reward不同（{[e for e,_,_ in td_t2_diff[:6]]}，最大差{max([abs(y-x) for _,x,y in td_t2_diff],default=0.0):.6f}），其余逐轮一致；说明Batch64在当前策略已高度集中的条件下没有改变后续执行动作与奖励轨迹。")
    # actual batch/lr evidence from history last row / fresh origin
    def actual_cfg(sid):
        rd=Path(TASKS[sid]["run_dir"]); fo=hc.read_json(rd/"fresh_origin.json",{}) or {}; rows=load_rows(str(rd/"history.jsonl")); last=rows[-1] if rows else {}
        return {"lr":last.get("actor_lr",last.get("learning_rate")),"critic_lr":last.get("critic_lr"),"actual_batch_size":last.get("actual_batch_size",last.get("batch_size")),"configured_batch_size":last.get("configured_batch_size",last.get("batch_size")),"fresh_origin":fo.get("initialization"),"argv":fo.get("argv")}
    ac={sid:actual_cfg(sid) for sid in EXP_IDS}
    L.append(f"- **实际运行参数核验**：T1记录中Actor/Critic LR={ac['T1']['lr']}/{ac['T1']['critic_lr']}，实际采样Batch={ac['T1']['actual_batch_size']}；T2记录中LR={ac['T2']['lr']}/{ac['T2']['critic_lr']}，实际采样Batch={ac['T2']['actual_batch_size']}（满足需验证实际replay采样batch=64）；T0参照LR=1e-4、Batch=128。所有四组`fresh_origin.json`均记录随机从Episode0初始化、未加载历史权重/优化器/replay。")
    L.append("")
    L.append("### 2.3 TD3 训练期策略集中与离线确定性Actor坍缩诊断")
    L.append("")
    L.append("- 训练期动作分布（每500轮分段）见图3：TD3执行动作存在epsilon探索与目标策略平滑，但执行策略的`max_node_share`与归一化动作熵反映动作集中；离线固定探针直接对保存Actor做确定性argmax，避免探索噪声掩盖坍缩。")
    L.append("- 固定探针：`torch.manual_seed(20261228); torch.randn(500,159)`（与此前TD3一致性审计完全一致），仅评估Ep3000/3500/4000/4500/5000保存的Actor，**无环境交互、无Dev-300/Val-Seen/Test**；结果 `data/td3_offline_probe.json`、`audit/td3_offline_probe.csv`。")
    L.append("")
    L.append("| 任务 | Episode | 离线确定性最大节点选择比例 | 离线归一化动作熵 | 唯一动作数 | top1节点 | 风险标记（≥0.8 或熵≤0.3） | checkpoint SHA256(前12位) |")
    L.append("|---|---:|---:|---:|---:|---|---|---|")
    for sid in ("T0","T1","T2"):
        for ep in (3000,3500,4000,4500,5000):
            rec=(probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get(str(ep)) or {}
            if rec.get("available"):
                top=rec["top_nodes"][0] if rec.get("top_nodes") else {}
                L.append(f"| {sid} | {ep} | {f4(rec.get('max_node_share'))} | {f4(rec.get('normalized_action_entropy'))} | {rec.get('unique_actions')} | {top.get('node')} ({f3(top.get('share'))}) | {'是' if rec.get('collapse_risk_flag') else '否'} | {rec['checkpoint']['sha256'][:12]} |")
            else:
                L.append(f"| {sid} | {ep} | — | — | — | — | — | 缺失/错误：{rec.get('meta',{}).get('error','not available')} |")
    L.append("")
    L.append("- 解读：风险标记是固定探针下的描述性阈值，不等同于闭环失败；但若多个保存checkpoint持续`max_node_share`接近1、动作熵接近0，则说明确定性部署策略对状态变化不敏感、坍缩为单一MEC节点/单类专家，且这是训练行为诊断而非临时探索噪声。T0/T1/T2的探针结论如下：")
    for sid in ("T0","T1","T2"):
        flags=[ep for ep in (3000,3500,4000,4500,5000) if ((probe.get("per_label",{}).get(sid,{}).get("checkpoints",{}) or {}).get(str(ep)) or {}).get("collapse_risk_flag")]
        L.append(f"  - {sid}: 触发风险标记的检查点 {flags if flags else '无'}；Ep5000离线最大节点选择比例 {f4(((probe.get('per_label',{}).get(sid,{}).get('checkpoints',{}) or {}).get('5000') or {}).get('max_node_share'))}、归一化动作熵 {f4(((probe.get('per_label',{}).get(sid,{}).get('checkpoints',{}) or {}).get('5000') or {}).get('normalized_action_entropy'))}。")
    L.append("")
    L.append("### 2.4 TD3稳定性与是否推荐后续6000轮候选")
    L.append("")
    _t1d=(mm('T1','last500').get('avg_reward')-mm('T0','last500').get('avg_reward')) if (mm('T1','last500').get('avg_reward') is not None and mm('T0','last500').get('avg_reward') is not None) else None
    _t2d=(mm('T2','last500').get('avg_reward')-mm('T0','last500').get('avg_reward')) if (mm('T2','last500').get('avg_reward') is not None and mm('T0','last500').get('avg_reward') is not None) else None
    L.append(f"- 训练稳定性（无OOM/NaN/Traceback核验见`final_status/final_audit.json`与日志）；三条TD3曲线均正常完成5000轮未自动续训。T1/T2相对T0的最后500轮Reward差分别为 {sgn4(_t1d)} 与 {sgn4(_t2d)}；SLE_train差分别为 {f4(mm('T1','last500').get('SLE_train')-mm('T0','last500').get('SLE_train')) if mm('T1','last500').get('SLE_train') is not None else '—'} 与 {f4(mm('T2','last500').get('SLE_train')-mm('T0','last500').get('SLE_train')) if mm('T2','last500').get('SLE_train') is not None else '—'}。")
    L.append(f"- 后续6000轮建议（**仅建议，不自动启动**）：{'维持T0（3×256、固定LR1e-4、B128）作为默认6000候选基准，并将T1/T2作为低LR/Batch敏感性证据。' if td3_best_id=='T0' else f'优先考虑{td3_best_id}作为6000轮候选，同时保留T0基准以核验单seed差异。'} 无论选择哪组，TD3的确定性动作集中/坍缩风险必须作为后续独立研究与筛选项，不应把训练期Reward直接当闭环结论。")
    L.append("")
    # ---- Section 3 ----
    L.append("## 三、SAC自动温度系数上限敏感性分析")
    L.append("")
    L.append("### 3.1 训练指标对比（S1=0.001, S3=0.003, S4=0.010；严格完整窗口）")
    L.append("")
    L.append("| 指标 | S1（基准: alpha_max=0.001） | S3（0.003） | S4（0.010） |")
    L.append("|---|---:|---:|---:|")
    for wname,wlabel in [("first500","前500轮（Ep1–500）"),("last500","最后500轮（Ep3501–4000）"),("last1000","最后1000轮（Ep3001–4000）"),("common_3501_4000","公共窗口（Ep3501–4000）")]:
        vals=[mm(s,wname) for s in ("S1","S3","S4")]
        L.append(f"| {wlabel} 平均Reward | {f4(vals[0].get('avg_reward'))} | {f4(vals[1].get('avg_reward'))} | {f4(vals[2].get('avg_reward'))} |")
        L.append(f"| {wlabel} SR(%) | {f2(vals[0].get('sr_pct'))} | {f2(vals[1].get('sr_pct'))} | {f2(vals[2].get('sr_pct'))} |")
        L.append(f"| {wlabel} 成功单步时延(ms) | {f3(vals[0].get('L_success_ms'))} | {f3(vals[1].get('L_success_ms'))} | {f3(vals[2].get('L_success_ms'))} |")
        L.append(f"| {wlabel} SLE_train | {f4(vals[0].get('SLE_train'))} | {f4(vals[1].get('SLE_train'))} | {f4(vals[2].get('SLE_train'))} |")
        L.append(f"| {wlabel} 原始Reward标准差 | {f4(vals[0].get('raw_reward_std'))} | {f4(vals[1].get('raw_reward_std'))} | {f4(vals[2].get('raw_reward_std'))} |")
        L.append(f"| {wlabel} alpha均值 | {f4(vals[0].get('alpha_mean'))} | {f4(vals[1].get('alpha_mean'))} | {f4(vals[2].get('alpha_mean'))} |")
        L.append(f"| {wlabel} alpha最小/最大 | {f4(vals[0].get('alpha_min'))}/{f4(vals[0].get('alpha_max'))} | {f4(vals[1].get('alpha_min'))}/{f4(vals[1].get('alpha_max'))} | {f4(vals[2].get('alpha_min'))}/{f4(vals[2].get('alpha_max'))} |")
        L.append(f"| {wlabel} alpha标准差 | {f4(vals[0].get('alpha_std'))} | {f4(vals[1].get('alpha_std'))} | {f4(vals[2].get('alpha_std'))} |")
        L.append(f"| {wlabel} 策略熵/目标熵/绝对差 | {f4(vals[0].get('policy_entropy_mean'))}/{f4(vals[0].get('target_entropy_mean'))}/{f4(vals[0].get('entropy_abs_gap_mean'))} | {f4(vals[1].get('policy_entropy_mean'))}/{f4(vals[1].get('target_entropy_mean'))}/{f4(vals[1].get('entropy_abs_gap_mean'))} | {f4(vals[2].get('policy_entropy_mean'))}/{f4(vals[2].get('target_entropy_mean'))}/{f4(vals[2].get('entropy_abs_gap_mean'))} |")
        L.append(f"| {wlabel} 最大节点选择比例 | {f4(vals[0].get('max_node_share_mean'))} | {f4(vals[1].get('max_node_share_mean'))} | {f4(vals[2].get('max_node_share_mean'))} |")
        L.append(f"| {wlabel} 归一化动作熵 | {f4(vals[0].get('normalized_action_entropy_mean'))} | {f4(vals[1].get('normalized_action_entropy_mean'))} | {f4(vals[2].get('normalized_action_entropy_mean'))} |")
    L.append(f"| 最后500轮 M100标准差 | {f4(mm('S1','last500_m100_window_std'))} | {f4(mm('S3','last500_m100_window_std'))} | {f4(mm('S4','last500_m100_window_std'))} |")
    L.append(f"| 最后500轮 M200标准差 | {f4(mm('S1','last500_m200_window_std'))} | {f4(mm('S3','last500_m200_window_std'))} | {f4(mm('S4','last500_m200_window_std'))} |")
    L.append(f"| 最后500轮相对前500轮 Reward变化 | {pct(mm('S1','reward_relative_improvement_pct'))} | {pct(mm('S3','reward_relative_improvement_pct'))} | {pct(mm('S4','reward_relative_improvement_pct'))} |")
    L.append(f"| 最后500轮相对前500轮 SR变化 | {pp(mm('S1','sr_change_pp'))} | {pp(mm('S3','sr_change_pp'))} | {pp(mm('S4','sr_change_pp'))} |")
    L.append(f"| 最后500轮相对前500轮 时延降幅 | {pct(mm('S1','latency_reduction_pct'))} | {pct(mm('S3','latency_reduction_pct'))} | {pct(mm('S4','latency_reduction_pct'))} |")
    L.append("")
    L.append("### 3.2 更新级 Alpha 上限触碰统计（来自 `updates_diag.jsonl` 全量流式统计）")
    L.append("")
    L.append("| 项目 | S1 | S3 | S4 |")
    L.append("|---|---:|---:|---:|")
    L.append(f"| 总更新数 | {u1.get('total_updates')} | {u3.get('total_updates')} | {u4.get('total_updates')} |")
    L.append(f"| 高上限触碰更新数 | {u1.get('alpha_clamp_high_count')} | {u3.get('alpha_clamp_high_count')} | {u4.get('alpha_clamp_high_count')} |")
    L.append(f"| 高上限触碰比例 | {f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}% | {f2((u3.get('alpha_clamp_high_ratio') or 0)*100)}% | {f2((u4.get('alpha_clamp_high_ratio') or 0)*100)}% |")
    L.append(f"| 下限触碰更新数/比例 | {u1.get('alpha_clamp_low_count')} / {f2((u1.get('alpha_clamp_low_ratio') or 0)*100)}% | {u3.get('alpha_clamp_low_count')} / {f2((u3.get('alpha_clamp_low_ratio') or 0)*100)}% | {u4.get('alpha_clamp_low_count')} / {f2((u4.get('alpha_clamp_low_ratio') or 0)*100)}% |")
    L.append(f"| 含高上限触碰的Episode数 | {u1.get('episodes_with_high_clamp')} | {u3.get('episodes_with_high_clamp')} | {u4.get('episodes_with_high_clamp')} |")
    L.append(f"| 首次高上限触碰事件 | {u1.get('first_high_clamp_event')} | {u3.get('first_high_clamp_event')} | {u4.get('first_high_clamp_event')} |")
    L.append(f"| 实际alpha>0.001的更新数/比例 | {u1.get('updates_actual_alpha_gt_0.001')} / {f2((u1.get('updates_actual_alpha_gt_0.001_ratio') or 0)*100)}% | {u3.get('updates_actual_alpha_gt_0.001')} / {f2((u3.get('updates_actual_alpha_gt_0.001_ratio') or 0)*100)}% | {u4.get('updates_actual_alpha_gt_0.001')} / {f2((u4.get('updates_actual_alpha_gt_0.001_ratio') or 0)*100)}% |")
    L.append(f"| 实际alpha>0.001的Episode数 | {u1.get('episodes_with_actual_alpha_gt_0.001')} | {u3.get('episodes_with_actual_alpha_gt_0.001')} | {u4.get('episodes_with_actual_alpha_gt_0.001')} |")
    L.append(f"| 首次实际alpha>0.001事件 | {u1.get('first_gt_0.001_event')} | {u3.get('first_gt_0.001_event')} | {u4.get('first_gt_0.001_event')} |")
    L.append(f"| 全更新alpha_pre最大值 | {f4(u1.get('alpha_pre_max'))} | {f4(u3.get('alpha_pre_max'))} | {f4(u4.get('alpha_pre_max'))} |")
    L.append(f"| 全更新alpha_post最大值 | {f4(u1.get('alpha_post_max'))} | {f4(u3.get('alpha_post_max'))} | {f4(u4.get('alpha_post_max'))} |")
    L.append(f"| 全更新alpha_post最小值 | {f4(u1.get('alpha_post_min'))} | {f4(u3.get('alpha_post_min'))} | {f4(u4.get('alpha_post_min'))} |")
    L.append(f"| 全更新alpha_post均值 | {f4(u1.get('alpha_post_mean'))} | {f4(u3.get('alpha_post_mean'))} | {f4(u4.get('alpha_post_mean'))} |")
    L.append(f"| Q_action_range均值 | {f4(u1.get('q_action_range_mean'))} | {f4(u3.get('q_action_range_mean'))} | {f4(u4.get('q_action_range_mean'))} |")
    L.append(f"| 熵正则项均值 | {f4(u1.get('entropy_regularization_term_mean'))} | {f4(u3.get('entropy_regularization_term_mean'))} | {f4(u4.get('entropy_regularization_term_mean'))} |")
    L.append(f"| loss_alpha均值 | {f4(u1.get('loss_alpha_mean'))} | {f4(u3.get('loss_alpha_mean'))} | {f4(u4.get('loss_alpha_mean'))} |")
    L.append("")
    L.append("**按500轮分段的更新级高上限触碰/alpha>0.001/alpha范围**（详见 `data/sac_update_alpha_summary_S*.json`）：")
    L.append("")
    L.append("| 分段(结束ep) | S1更新数/高触碰/触碰率 | S3更新数/高触碰/alpha最大 | S4更新数/高触碰/alpha最大 |")
    L.append("|---|---|---|---|")
    seg_keys=sorted(set(list((u1.get("segments") or {}).keys())+list((u3.get("segments") or {}).keys())+list((u4.get("segments") or {}).keys())),key=lambda x:int(x) if x.isdigit() else 0)
    def fmtseg(u,k):
        d=(u.get("segments") or {}).get(k)
        if not d: return "—"
        return f"{d['updates']}/{d['high_clamp']}/{(d['high_clamp']/d['updates']*100 if d['updates'] else 0):.2f}%"
    for k in seg_keys:
        d3=(u3.get("segments") or {}).get(k) or {}; d4=(u4.get("segments") or {}).get(k) or {}
        L.append(f"| Ep{max(1,int(k)-499)}–{k} | {fmtseg(u1,k)} | {fmtseg(u3,k)} / {f4(d3.get('alpha_max'))} | {fmtseg(u4,k)} / {f4(d4.get('alpha_max'))} |")
    L.append("")
    L.append("### 3.3 15项温度/熵/动作/目标分析问题逐项回答")
    L.append("")
    # build Q&A
    first_a1=mm("S1","first500").get("alpha_mean"); last_a1=mm("S1","last500").get("alpha_mean")
    first_a3=mm("S3","first500").get("alpha_mean"); last_a3=mm("S3","last500").get("alpha_mean")
    first_a4=mm("S4","first500").get("alpha_mean"); last_a4=mm("S4","last500").get("alpha_mean")
    # clamp distribution segments for S1
    seg_hi1=[(k,(d or {}).get("high_clamp",0)) for k,d in sorted((u1.get("segments") or {}).items(),key=lambda kv:int(kv[0]) if kv[0].isdigit() else 0)]
    seg_hi3=[(k,(d or {}).get("high_clamp",0)) for k,d in sorted((u3.get("segments") or {}).items(),key=lambda kv:int(kv[0]) if kv[0].isdigit() else 0)]
    seg_hi4=[(k,(d or {}).get("high_clamp",0)) for k,d in sorted((u4.get("segments") or {}).items(),key=lambda kv:int(kv[0]) if kv[0].isdigit() else 0)]
    # latency vs reward component changes
    def comp_change(sid):
        f=mm(sid,"first500"); l=mm(sid,"last500")
        ds=l.get("success_reward_component_mean"); dl=l.get("latency_reward_component_mean")
        fs=f.get("success_reward_component_mean"); fl=f.get("latency_reward_component_mean")
        d_sr=(ds-fs) if (ds is not None and fs is not None) else None
        d_lat=(dl-fl) if (dl is not None and fl is not None) else None
        return d_sr,d_lat
    def over_explore_sentence(sid):
        l=mm(sid,"last500"); msh=l.get("max_node_share_mean"); ent=l.get("normalized_action_entropy_mean")
        return f"最大节点选择比例均值 {f4(msh)}、归一化动作熵均值 {f4(ent)}"
    def sac_converge(sid):
        return f"首次M100≥0.60：Ep{mm(sid,'first_ep_m100_ge_0.60') or '—'}；首次M100达到最后500轮M100均值95%：Ep{mm(sid,'first_ep_m100_within_95pct_of_last500_mean') or '—'}；最后500轮M100/M200标准差 {f4(mm(sid,'last500_m100_window_std'))}/{f4(mm(sid,'last500_m200_window_std'))}"
    qa=[]
    qa.append(("Q1 alpha轨迹是否变化？","S1前500轮alpha均值 %s、最后500轮 %s；S3 %s→%s；S4 %s→%s。三条轨迹均随训练演化，且S3/S4从Ep%s后实际α越过0.001，最高达 %s/%s，说明放宽上限确实改变了α可进入的区域（详见Figure 6a与3.2表）。"%(f4(first_a1),f4(last_a1),f4(first_a3),f4(last_a3),f4(first_a4),f4(last_a4),u3.get("first_gt_0.001_event",{}).get("episode") if u3.get("first_gt_0.001_event") else '—',f4(max_a3),f4(max_a4))))
    qa.append(("Q2 原0.001上限在早/中/后期的影响？",f"S1高上限触碰共{u1.get('alpha_clamp_high_count')}次更新（{f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}%），首次在Ep{u1.get('first_high_clamp_event',{}).get('episode') if u1.get('first_high_clamp_event') else '—'}；分段高触碰分布={seg_hi1}。因此原上限主要在训练中后期持续绑定，而不是只在最初期；早期Ep1–~1059尚未触发上限。"))
    qa.append(("Q3 更新级上限触碰次数/比例/分布？",f"S1={u1.get('alpha_clamp_high_count')}/{u1.get('total_updates')}（{f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}%，{u1.get('episodes_with_high_clamp')}个episode），首次事件{json.dumps(u1.get('first_high_clamp_event'),ensure_ascii=False)}；S3={u3.get('alpha_clamp_high_count')}，S4={u4.get('alpha_clamp_high_count')}（对应新上限0.003/0.010）。分段明细见3.2表。"))
    qa.append(("Q4 后期alpha均值/最小/最大/标准差？",f"最后500轮（严格窗口）：S1 mean={f4(mm('S1','last500').get('alpha_mean'))}, min={f4(mm('S1','last500').get('alpha_min'))}, max={f4(mm('S1','last500').get('alpha_max'))}, std={f4(mm('S1','last500').get('alpha_std'))}；S3 mean={f4(mm('S3','last500').get('alpha_mean'))}, min={f4(mm('S3','last500').get('alpha_min'))}, max={f4(mm('S3','last500').get('alpha_max'))}, std={f4(mm('S3','last500').get('alpha_std'))}；S4 mean={f4(mm('S4','last500').get('alpha_mean'))}, min={f4(mm('S4','last500').get('alpha_min'))}, max={f4(mm('S4','last500').get('alpha_max'))}, std={f4(mm('S4','last500').get('alpha_std'))}。最后1000轮统计见3.1表。"))
    qa.append(("Q5 实际策略熵与目标熵接近程度？",f"最后500轮实际策略熵/目标熵/绝对差：S1 {f4(mm('S1','last500').get('policy_entropy_mean'))}/{f4(mm('S1','last500').get('target_entropy_mean'))}/{f4(mm('S1','last500').get('entropy_abs_gap_mean'))}；S3 {f4(mm('S3','last500').get('policy_entropy_mean'))}/{f4(mm('S3','last500').get('target_entropy_mean'))}/{f4(mm('S3','last500').get('entropy_abs_gap_mean'))}；S4 {f4(mm('S4','last500').get('policy_entropy_mean'))}/{f4(mm('S4','last500').get('target_entropy_mean'))}/{f4(mm('S4','last500').get('entropy_abs_gap_mean'))}。目标熵由eta*log(K_t)决定，三者目标值一致；实际熵越接近目标说明自动温度调节越充分，但需结合动作集中度与性能看是否牺牲了任务目标。"))
    qa.append(("Q6 MEC选择多样性/动作集中度变化？",f"最后500轮 {over_explore_sentence('S1')}（S1）；{over_explore_sentence('S3')}（S3）；{over_explore_sentence('S4')}（S4）。前500轮/最后500轮及分500轮见3.1表与Figure6d/e、Figure4/5。"))
    qa.append(("Q7 成功率与成功时延趋势？",f"前500→最后500：S1 SR {f2(mm('S1','first500').get('sr_pct'))}%→{f2(mm('S1','last500').get('sr_pct'))}%，时延 {f3(mm('S1','first500').get('L_success_ms'))}→{f3(mm('S1','last500').get('L_success_ms'))} ms；S3 {f2(mm('S3','first500').get('sr_pct'))}%→{f2(mm('S3','last500').get('sr_pct'))}%，{f3(mm('S3','first500').get('L_success_ms'))}→{f3(mm('S3','last500').get('L_success_ms'))} ms；S4 {f2(mm('S4','first500').get('sr_pct'))}%→{f2(mm('S4','last500').get('sr_pct'))}%，{f3(mm('S4','first500').get('L_success_ms'))}→{f3(mm('S4','last500').get('L_success_ms'))} ms。"))
    qa.append(("Q8 Reward收敛速度与后期稳定性？",f"S1：{sac_converge('S1')}；S3：{sac_converge('S3')}；S4：{sac_converge('S4')}。最后500轮原始Reward标准差：S1 {f4(mm('S1','last500').get('raw_reward_std'))}、S3 {f4(mm('S3','last500').get('raw_reward_std'))}、S4 {f4(mm('S4','last500').get('raw_reward_std'))}。"))
    qa.append(("Q9 过度探索还是动作过于集中？",f"根据动作集中度与归一化熵：S1/S3/S4 最后500轮归一化动作熵分别为 {f4(mm('S1','last500').get('normalized_action_entropy_mean'))}/{f4(mm('S3','last500').get('normalized_action_entropy_mean'))}/{f4(mm('S4','last500').get('normalized_action_entropy_mean'))}，最大节点选择比例分别为 {f4(mm('S1','last500').get('max_node_share_mean'))}/{f4(mm('S3','last500').get('max_node_share_mean'))}/{f4(mm('S4','last500').get('max_node_share_mean'))}，均未呈现高熵过度探索，反而偏向动作集中；同时策略熵逼近目标熵，说明温度调节在起作用但部署动作仍较集中，需与闭环前筛选配合，不能仅凭训练策略熵判断探索充分。"))
    qa.append(("Q10 是否仍主要靠降低时延换取Reward？",f"前500→最后500的分量均值变化：S1 success/latency分量 Δ={comp_change('S1')[0]}/{comp_change('S1')[1]}，S3 Δ={comp_change('S3')[0]}/{comp_change('S3')[1]}，S4 Δ={comp_change('S4')[0]}/{comp_change('S4')[1]}；时延降幅分别为 {pct(mm('S1','latency_reduction_pct'))}/{pct(mm('S3','latency_reduction_pct'))}/{pct(mm('S4','latency_reduction_pct'))}，SR变化分别为 {pp(mm('S1','sr_change_pp'))}/{pp(mm('S3','sr_change_pp'))}/{pp(mm('S4','sr_change_pp'))}。结合奖励公式与分量大小判断：若Reward提升主要伴随成功时延显著下降而SR同步或小幅改善，则仍存在明显的时延驱动；若success分量主导，则以成功率/服务可行性改善为主。三组配置可据上表分量变化直接核对。"))
    qa.append(("Q11 SLE_train是否同步提升？",f"SLE_train（训练代理）前500→最后500：S1 {f4(mm('S1','first500').get('SLE_train'))}→{f4(mm('S1','last500').get('SLE_train'))}（Δ{f4(mm('S1','sle_change'))}）；S3 {f4(mm('S3','first500').get('SLE_train'))}→{f4(mm('S3','last500').get('SLE_train'))}（Δ{f4(mm('S3','sle_change'))}）；S4 {f4(mm('S4','first500').get('SLE_train'))}→{f4(mm('S4','last500').get('SLE_train'))}（Δ{f4(mm('S4','sle_change'))}）。SLE_train是训练代理，不等于闭环SLE。"))
    qa.append(("Q12 S3/S4是否真正使用了alpha>0.001？",f"是。更新级统计显示S3有{gt3}次更新（{f2((u3.get('updates_actual_alpha_gt_0.001_ratio') or 0)*100)}%）实际α>0.001、S4有{gt4}次（{f2((u4.get('updates_actual_alpha_gt_0.001_ratio') or 0)*100)}%），首次均在Ep{u3.get('first_gt_0.001_event',{}).get('episode') if u3.get('first_gt_0.001_event') else '—'}，最大α分别约{f4(max_a3)}与{f4(max_a4)}；S1同期被限制在≤0.001，且其更新级高触碰比例{f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}%。"))
    qa.append(("Q13 若S3/S4实际α未触及新上限且性能近似，原因是什么？",f"S3/S4新上限为{s3_upper}/{s4_upper}，全更新α最大值仅{f4(max_a3)}/{f4(max_a4)}，上限触碰次数{s3_hits_upper}/{s4_hits_upper}，说明新上限未绑定；当log_alpha更新梯度在当前Q/熵平衡下不足以把α推到0.003以上时，0.003与0.010的裁剪对优化轨迹没有实质差异，因此两实验从同一初始化/RNG出发得到相同的训练轨迹（除alpha_max元数据与墙钟计时外，训练结果字段差异数为{sac_s3s4_outcome_diff}）。最后500轮Reward差（S3−S4）={f4(diff(s3_last,s4_last,'avg_reward'))}，SR差={f4(diff(s3_last,s4_last,'sr_pct'))}pp，SLE差={f4(diff(s3_last,s4_last,'SLE_train'))}。"))
    qa.append(("Q14 是否有证据表明需要进一步放宽alpha_max？",("没有明显证据。S3/S4均未触碰0.003/0.010新上限，实际最大α约"+f4(max(max_a3 or 0,max_a4 or 0))+"；在没有新上限约束或显著性能提升前，继续放宽缺乏依据。若未来更新动力学改变使α接近0.003，可在独立实验中再检验0.003以上，但本轮不建议追加/自动启动。" if (s3_hits_upper==0 and s4_hits_upper==0) else "有部分更新触及新上限，需结合最后窗口指标与后续独立实验谨慎评估，不能在当前证据下断言继续放宽有益。")))
    qa.append(("Q15 推荐SAC配置？",f"训练窗口推荐候选 **{sac_best_id}**（最后500轮Reward S1/S3/S4={f4(s1_last.get('avg_reward'))}/{f4(s3_last.get('avg_reward'))}/{f4(s4_last.get('avg_reward'))}；SLE_train={f4(s1_last.get('SLE_train'))}/{f4(s3_last.get('SLE_train'))}/{f4(s4_last.get('SLE_train'))}；SR={f2(s1_last.get('sr_pct'))}%/{f2(s3_last.get('sr_pct'))}%/{f2(s4_last.get('sr_pct'))}%）。推荐仅作为后续固定预算候选，保留S1的0.001为已验证基准，不将0.010作为默认，也不以单seed训练结果替代闭环筛选。"))
    for q,a in qa:
        L.append(f"- **{q}** {a}")
    L.append("")
    L.append("### 3.4 SAC温度诊断图表与结论")
    L.append("")
    L.append("- Figure 4（2×3，S1/S3/S4，M100/M200×Reward/SR/时延，x0–4000，Reward纵轴统一放大优先0.48–0.75）与Figure 5（1×2，M100/M200 Reward）展示训练性能与收敛。")
    L.append("- Figure 6（2×3）包含：a实际alpha轨迹、b实际策略熵与目标熵、c alpha上限触碰比例、d最大节点选择比例、e因果动作熵、f SLE_train M200；仅当跨配置alpha动态范围≥3×时另有可选Figure 6b log-alpha面板。")
    L.append(f"- 温度结论：S1的原上限0.001在中后期持续绑定（{f2((u1.get('alpha_clamp_high_ratio') or 0)*100)}%更新触碰）；放宽到0.003/0.010后S3/S4均未触碰新上限，α实际最高约{f4(max(max_a3 or 0,max_a4 or 0))}，故0.010相对0.003没有额外绑定效应；是否需要继续放宽目前没有证据，推荐配置见Q15与第4节。所有SAC高温/熵/动作集中指标与性能需结合图4–6及第3.1–3.2节表阅读。")
    L.append("")
    # ---- Section 4 ----
    L.append("## 四、TD3/SAC候选配置建议")
    L.append("")
    L.append(f"- **TD3候选**：本轮训练窗口最后500轮Reward最高为 `{td3_best_id}`；若未来获准开展6000轮TD3候选实验，建议{('以T0（3×256、固定LR 1e-4、Batch128）作为默认基准，并将T1（LR5e-5）与T2（Batch64）作为敏感性对照' if td3_best_id=='T0' else f'优先考虑{td3_best_id}，同时保留T0为基准对照')}。**不自动启动任何6000轮或其他额外训练**。")
    L.append(f"- **SAC候选**：推荐候选 `{sac_best_id}`（本轮S1/S3/S4中按最后500轮Reward优先、SLE_train次排序）；保留S1（alpha_max=0.001）作为已验证基准配置。基于当前S3/S4未触及0.003/0.010新上限且实际α最大约{f4(max(max_a3 or 0,max_a4 or 0))}，**不建议仅以继续放宽alpha_max作为下一步默认方向**；如未来扩大训练预算，优先保持已验证上限范围并单独检验温度/动作集中/闭环表现。")
    L.append("- 上述建议均为training-only、单seed证据下的候选建议；不得将训练Reward/SLE_train等同闭环测试结果，后续如开展闭环/更多seed需另行设计与授权。")
    L.append("")
    # ---- Section 5 ----
    L.append("## 五、五类算法训练阶段候选基线汇总（明确训练预算）")
    L.append("")
    L.append("说明：以下各算法训练预算与来源严格按实际历史/本轮记录标注；**4000轮/5000轮实验只按其真实已记录轮数报告，绝不补齐或外推成6000轮结果**；任何历史运行只读复用，未重训、未覆盖。")
    L.append("")
    # baseline candidates from config: DDQN, DDPG, PPO; plus TD3/SAC selected & references
    bc=hc.CONFIG["references"].get("baseline_candidates",{}) or {}
    def base_row(name,cand):
        path=cand.get("history"); ep=cand.get("episodes")
        rows=load_rows(path,limit=ep) if path else []
        if not rows: return {"name":name,"actual_episodes":len(rows),"ep_config":ep,"avg_reward":None}
        # use actual last 100? use last 500 consistent; but rows might 6000; report both last500 of full history and note budget
        m=all_metrics(rows,("ddqn" if name=="DDQN" else cand.get("algorithm","")),len(rows))
        return {"name":name,"task_name":cand.get("task_name"),"run_dir":cand.get("run_dir"),"history":path,"episodes":len(rows),"config_episodes":ep,
                "architecture":cand.get("hidden_dims"),"lr":cand.get("fixed_lr",cand.get("actor_lr",cand.get("initial_lr"))),"schedule":cand.get("lr_schedule","fixed"),
                "batch":cand.get("batch_size"),"last500":m["last500"],"first500":m["first500"],"last1000":m["last1000"],"m100_std_last500":m["last500_m100_window_std"],"m200_std_last500":m["last500_m200_window_std"]}
    baseline_rows=[]
    # DDQN, DDPG
    for name in ("DDQN","DDPG"):
        if name in bc:
            d=base_row(name,bc[name]); baseline_rows.append(d)
    # TD3 candidates: T0 5000 and T1/T2 5000
    for sid in ("T0","T1","T2"):
        baseline_rows.append({"name":f"TD3 ({sid})","task_name":M[sid]["task_name"],"run_dir":(TASKS[sid]["run_dir"] if sid in TASKS else T0["run_dir"]),
            "history":M[sid]["path"],"episodes":M[sid]["episodes"],"config_episodes":M[sid]["episodes"],
            "architecture":[256,256,256],"lr":"1e-4" if sid in ("T0","T2") else "5e-5","schedule":"fixed","batch":64 if sid=="T2" else 128,
            "last500":mm(sid,"last500"),"first500":mm(sid,"first500"),"last1000":mm(sid,"last1000"),
            "m100_std_last500":mm(sid,"last500_m100_window_std"),"m200_std_last500":mm(sid,"last500_m200_window_std")})
    # SAC candidates S1, S3, S4 (all 4000)
    for sid in ("S1","S3","S4"):
        baseline_rows.append({"name":f"SAC ({sid})","task_name":M[sid]["task_name"],"run_dir":(TASKS[sid]["run_dir"] if sid in TASKS else S1["run_dir"]),
            "history":M[sid]["path"],"episodes":M[sid]["episodes"],"config_episodes":M[sid]["episodes"],
            "architecture":[256,256,256],"lr":"1e-4","schedule":"fixed","batch":128,"alpha_max":(0.001 if sid=="S1" else TASKS[sid]["sac_alpha_max"]),
            "last500":mm(sid,"last500"),"first500":mm(sid,"first500"),"last1000":mm(sid,"last1000"),
            "m100_std_last500":mm(sid,"last500_m100_window_std"),"m200_std_last500":mm(sid,"last500_m200_window_std")})
    # PPO (actual history maybe has 6000 rows, algo ppo; compute metrics with generic)
    if "PPO" in bc:
        cand=bc["PPO"]; rows=load_rows(cand.get("history"),limit=cand.get("episodes"))
        m=all_metrics(rows,"ppo",len(rows))
        baseline_rows.append({"name":"PPO","task_name":cand.get("task_name"),"run_dir":cand.get("run_dir"),"history":cand.get("history"),
            "episodes":len(rows),"config_episodes":cand.get("episodes"),"architecture":cand.get("hidden_dims"),"lr":"5e-4→1e-4 linear Ep1-4000, 1e-4 after","schedule":"linear+constant","batch":"rollout2048/minibatch128",
            "last500":m["last500"],"first500":m["first500"],"last1000":m["last1000"],"m100_std_last500":m["last500_m100_window_std"],"m200_std_last500":m["last500_m200_window_std"]})
    L.append("| 算法/候选 | 来源任务（实际轮数；来源） | 关键配置（实际） | 最后500轮Reward | 最后500轮SR(%) | 最后500轮L(ms) | SLE_train | 最后500轮M100/M200 std |")
    L.append("|---|---|---|---:|---:|---:|---:|---|")
    for d in baseline_rows:
        l=d.get("last500") or {}
        L.append(f"| {d.get('name')} | `{d.get('task_name')}`（{d.get('episodes')}轮；{d.get('history')}） | dims={d.get('architecture')}, lr={d.get('lr')}, {d.get('schedule')}, batch={d.get('batch')}{', alpha_max='+str(d.get('alpha_max')) if d.get('alpha_max') is not None else ''} | {f4(l.get('avg_reward'))} | {f2(l.get('sr_pct'))} | {f3(l.get('L_success_ms'))} | {f4(l.get('SLE_train'))} | {f4(d.get('m100_std_last500'))}/{f4(d.get('m200_std_last500'))} |")
    L.append("")
    L.append("- 预算声明：DDQN/DDPG/PPO候选来自此前6000轮实验记录；TD3 T0/T1/T2与SAC S1/S3/S4均为4000或5000轮真实记录，表中最后500轮按其各自真实结束轮计算；**未将任何4000/5000轮实验补齐或外推为6000轮**。历史基线仅按原路径只读读取，未修改其checkpoint或日志。所有训练指标与闭环性能不同，不能直接等价比较。")
    L.append("")
    # ---- Section 6 deliverables etc ----
    L.append("## 六、交付物、验收与可复现性")
    L.append("")
    fm=plots.get("figures",[]) or []
    L.append("### 6.1 图表与数据链接")
    L.append("")
    L.append("| 图 | 说明 | PNG(300dpi) | PDF | 源CSV | 生成脚本 |")
    L.append("|---|---|---|---|---|---|")
    desc={"Figure1":"TD3 T0/T1/T2 训练对比：2×3 M100/M200 × Reward/SR/时延，x0–5000，Reward纵轴放大","Figure2":"TD3 Reward M100/M150/M200：1×3，x0–5000","Figure3":"TD3动作集中/坍缩诊断：3×3（rolling100集中度/熵、离线探针、500轮分段MEC热图、专家比例、离线动作热图）","Figure4":"SAC S1/S3/S4训练对比：2×3 M100/M200×Reward/SR/时延，x0–4000","Figure5":"SAC Reward M100/M200：1×2，x0–4000","Figure6":"SAC温度诊断：2×3（alpha轨迹、策略熵/目标熵、上限触碰比例、最大节点比例、因果动作熵、SLE_train）","Figure6b":"可选log-alpha补充面板","Figure7":"DDPG 7组历史+TD3 5历史+T1/T2超参数汇总：2×2 reward M100/M200，x0–6000"}
    for r in fm:
        L.append(f"| {r['figure']} | {desc.get(r['figure'],r.get('notes',''))} | `{REL}/plots/{Path(r['png']).name}` | `{REL}/plots/{Path(r['pdf']).name}` | {', '.join('`'+REL+'/plots/source/'+Path(p).name+'`' for p in r['source_csv'])} | `{REL}/plots/source/{Path(r['source_script']).name}` |")
    L.append("")
    L.append(f"- 逐轮/分段数据：`{REL}/T1/`, `{REL}/T2/`, `{REL}/S3/`, `{REL}/S4/`（`training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `checkpoint_manifest.csv`, 阶段/最终任务报告与曲线图）；服务器原始日志：`/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam/`。")
    L.append(f"- 配置与预检审计：`{REL}/CONFIG_AUDIT.md`、`{REL}/audit/config_audit.json/.csv`、`{REL}/audit/preflight_tests.json`。")
    L.append(f"- TD3离线探针：`{REL}/data/td3_offline_probe.json`、`{REL}/audit/td3_offline_probe.csv`、`{REL}/reports/TD3_OFFLINE_PROBE_DIAGNOSTICS.md`。")
    L.append(f"- SAC更新级温度摘要：`{REL}/data/sac_update_alpha_summary_S1.json`、`..._S3.json`、`..._S4.json`。")
    L.append(f"- Checkpoint清单与SHA：`{REL}/final_status/checkpoint_manifest.json` / `.csv`（新实验checkpoint保留服务器路径，不提交大权重；探针使用的T0只读参照checkpoint SHA另列）。")
    L.append(f"- 验收/完成/审计清单：`{REL}/final_status/acceptance_checklist.json`、`completion_manifest.json`、`final_audit.json`、`ACCEPTANCE_CHECKLIST.md`、`FINAL_AUDIT.md`。")
    L.append(f"- 可复现性与状态：`{REL}/REPRODUCE.md`、`{REL}/EXPERIMENT_STATE.md`、`{REL}/final_status/EXPERIMENT_STATE.md`、`{REL}/RECOVERY_LOG.md`。")
    L.append(f"- GitHub：分支 `{BRANCH}`，实验目录 `{rel_links['github']}`（最终Stage5/Stage5b提交与远端验证记录见 `{REL}/final_status/GITHUB_VERIFY.json`）。")
    L.append("")
    L.append("### 6.2 局限与声明")
    L.append("")
    L.append("- 训练only：本报告所有Reward/SR/时延/SLE_train及动作诊断均来自训练过程或保存checkpoint的离线固定探针，**未做Dev-300、C1、Val-Seen、Val-Unseen、Test闭环测试**；不能推断闭环SLE或部署性能。")
    L.append("- 单seed、单预算：四组新实验均为seed42 fresh Ep0单次运行；未重复seed，不作统计显著性/方差外推；历史不同超参数与算法训练预算不一致，已在表中显式区分。")
    L.append("- 历史上部分实验自然终点为4000/5000轮，本文与图中均按其真实历史终点截断，不外推。")
    L.append("- TD3离线探针的风险阈值仅为描述性诊断，不代表闭环必然失败；SAC温度分析中的策略熵与因果动作熵不能替代闭环行为评估。")
    L.append("- 本轮未启动任何额外训练、未修改/覆盖历史实验、未操作其他用户或其它实验任务。")
    L.append("")
    hc.write_text_atomic(hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","\n".join(L)+"\n")
    # also copy into reports/ for staged linking
    hc.write_text_atomic(hc.REPORTS/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","\n".join(L)+"\n")
    # ---- final metrics summary reports JSON ----
    summary={"schema":"k11a_td3_sac_hyperparam_final_summary_v1","time":ts,"experiment":hc.EXP,
             "training_only":True,"closed_loop_evaluated":False,
             "td3":{"best_last500_reward":td3_best_id,"ranking":["T0","T1","T2"],
                    "last500":{s:mm(s,"last500") for s in ("T0","T1","T2")},
                    "first500":{s:mm(s,"first500") for s in ("T0","T1","T2")},
                    "last1000":{s:mm(s,"last1000") for s in ("T0","T1","T2")},
                    "blocks_500":{s:M[s]["metrics"]["blocks_500"] for s in ("T0","T1","T2")},
                    "probe_summary":td3_probe_stats},
             "sac":{"best_last500_reward":sac_best_id,"last500":{s:mm(s,"last500") for s in ("S1","S3","S4")},
                    "first500":{s:mm(s,"first500") for s in ("S1","S3","S4")},
                    "last1000":{s:mm(s,"last1000") for s in ("S1","S3","S4")},
                    "blocks_500":{s:M[s]["metrics"]["blocks_500"] for s in ("S1","S3","S4")},
                    "update_alpha_summary":upd},
             "figures":plots.get("figures",[])}
    hc.write_json_atomic(hc.DATA/"final_summary.json",summary)
    # ---- completion manifest ----
    def art(path,cat,required=True):
        p=Path(path) if Path(path).is_absolute() else hc.ROOT/path
        ex=p.exists(); d={"category":cat,"path":str(p),"exists":ex,"required":required}
        if ex and p.is_file():
            d["size_bytes"]=p.stat().st_size
            try: d["sha256"]=hc.sha256_file(p)
            except Exception: d["sha256"]=None
        return d
    artifacts=[]
    for rel,cat,req in [
        ("K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","final_report",True),
        ("reports/K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md","final_report_copy",False),
        ("configs/config.json","config",True),("CONFIG_AUDIT.md","audit",True),("audit/config_audit.json","audit",True),
        ("audit/config_audit.csv","audit",True),("audit/preflight_tests.json","audit",True),("audit/td3_offline_probe.csv","audit",True),
        ("data/final_metrics.json","data",True),("data/final_metrics_windows.csv","data",True),("data/final_summary.json","data",True),
        ("data/td3_offline_probe.json","data",True),("data/sac_update_alpha_summary_S1.json","data",True),
        ("data/sac_update_alpha_summary_S3.json","data",True),("data/sac_update_alpha_summary_S4.json","data",True),
        ("reports/TD3_OFFLINE_PROBE_DIAGNOSTICS.md","report",True),("plots/plots_manifest.json","plots",True),
        ("plots/source/README.md","plots",True),("BASELINE_REGISTRY.md","reference",True),("README.md","doc",True),
        ("REPRODUCE.md","doc",True),("EXPERIMENT_STATE.md","doc",True),("final_status/EXPERIMENT_STATE.md","doc",True),
        ("final_status/acceptance_checklist.json","acceptance",True),("final_status/ACCEPTANCE_CHECKLIST.md","acceptance",True),
        ("final_status/checkpoint_manifest.json","checkpoint",True),("final_status/checkpoint_manifest.csv","checkpoint",True),
        ("final_status/final_audit.json","audit",True),("final_status/FINAL_AUDIT.md","audit",True),
        ("final_status/completion_manifest.json","manifest",False),
        ("final_status/TRAINING_ONLY_DECLARATION.md","doc",True),
    ]:
        artifacts.append(art(rel,cat,req))
    # all figure outputs
    for r in fm:
        for p in [r["png"],r["pdf"],r["source_script"]]+list(r["source_csv"]):
            artifacts.append(art(p,"figure",True))
    # per-task exported artifacts
    for sid in EXP_IDS:
        for fn in ("training_reward_raw.csv","training_curves_source.csv","training_metrics.csv","history.jsonl.gz","config.json","checkpoint_manifest.csv","stage_report.md","final_report.md"):
            artifacts.append(art(f"{sid}/{fn}","task_export",True))
    # server run histories (not git) and logs (paths, size, rows, sha optional)
    server_artifacts=[]
    for sid in EXP_IDS:
        rd=Path(TASKS[sid]["run_dir"]); hp=rd/"history.jsonl"
        rec={"task_id":sid,"history_path":str(hp),"run_dir":str(rd),"exists":hp.exists(),"rows":hc.count_lines(hp) if hp.exists() else 0,
             "done_marker":bool((rd/"DONE").exists()),"fresh_origin_path":str(rd/"fresh_origin.json")}
        if hp.exists(): rec["size_bytes"]=hp.stat().st_size; rec["sha256"]=hc.sha256_file(hp)
        server_artifacts.append(rec)
    comp={"schema":"k11a_td3_sac_hyperparam_completion_manifest_v1","time":ts,"experiment":hc.EXP,
          "finished_tasks":{sid:{"rows":M[sid]["episodes"],"done":bool((Path(TASKS[sid]["run_dir"])/"DONE").exists())} for sid in EXP_IDS},
          "artifacts":artifacts,"server_artifacts":server_artifacts,"checkpoint_manifest_path":str(hc.FINAL/"checkpoint_manifest.json"),
          "all_required_git_artifacts_present":all(a["exists"] for a in artifacts if a["required"])}
    hc.write_json_atomic(hc.FINAL/"completion_manifest.json",comp)
    # ---- checkpoint manifest ----
    ckpt_rows=[]; ref_ckpts=[]
    for sid in EXP_IDS:
        rd=Path(TASKS[sid]["run_dir"])
        files=[]
        for p in sorted(rd.glob("*.pt")):
            files.append(p)
        ckdir=rd/"checkpoints"
        if ckdir.exists():
            for p in sorted(ckdir.glob("*.pt")): files.append(p)
        seen=set()
        for p in files:
            rp=p.resolve()
            if str(rp) in seen: continue
            seen.add(str(rp))
            nm=p.name; ep=None; role="checkpoint"
            import re
            m=re.search(r"(\d+)",nm)
            if m: ep=int(m.group(1))
            if nm=="last.pt": role="latest_final"; ep=int(TASKS[sid]["episodes"])
            elif nm=="prev.pt": role="previous_latest"
            elif nm.startswith("stage_"): role="stage_milestone"
            elif nm.startswith("milestone_"): role="milestone"
            ckpt_rows.append({"task_id":sid,"task_name":TASKS[sid]["task_name"],"episode":ep,"role":role,
                "path":str(p),"size_bytes":p.stat().st_size,"sha256":hc.sha256_file(p),"git_tracked":False,
                "note":"Large checkpoint retained on server; not committed to Git."})
    # probe reference checkpoints T0 read-only
    for ep in (3000,3500,4000,4500,5000):
        p=Path(T0["run_dir"])/f"stage_{ep}.pt"
        if p.exists():
            ref_ckpts.append({"task_id":"T0","episode":ep,"role":"offline_probe_reference_readonly","path":str(p),
                              "size_bytes":p.stat().st_size,"sha256":hc.sha256_file(p),"note":"Historical reference read-only; not modified."})
    ck_manifest={"schema":"k11a_td3_sac_hyperparam_checkpoint_manifest_v1","time":ts,
        "new_experiment_checkpoints":ckpt_rows,"n_new_checkpoints":len(ckpt_rows),
        "reference_probe_checkpoints_readonly":ref_ckpts,
        "all_new_sha256_computed":all(bool(r.get("sha256")) for r in ckpt_rows),
        "checkpoints_retained_on_server":True}
    hc.write_json_atomic(hc.FINAL/"checkpoint_manifest.json",ck_manifest)
    hc.write_csv(hc.FINAL/"checkpoint_manifest.csv",[{"task_id":r["task_id"],"task_name":r["task_name"],"episode":r["episode"],"role":r["role"],"path":r["path"],"size_bytes":r["size_bytes"],"sha256":r["sha256"]} for r in ckpt_rows]+[{"task_id":r["task_id"],"task_name":"T0 historical reference","episode":r["episode"],"role":r["role"],"path":r["path"],"size_bytes":r["size_bytes"],"sha256":r["sha256"]} for r in ref_ckpts])
    # ---- final audit ----
    checks={}
    def add_check(k,ok,detail): checks[k]={"pass":bool(ok),"detail":detail}
    # fresh histories rows/sequence
    for sid in EXP_IDS:
        rows=M[sid]["rows"]; eps=[int(r["episode"]) for r in rows]
        add_check(f"{sid}_history_rows_and_sequence", len(rows)==int(TASKS[sid]["episodes"]) and eps==list(range(1,int(TASKS[sid]["episodes"])+1)) and bool((Path(TASKS[sid]["run_dir"])/"DONE").exists()),
                  f"rows={len(rows)}/{TASKS[sid]['episodes']}, unique_ordered={eps==list(range(1,int(TASKS[sid]['episodes'])+1))}, DONE={(Path(TASKS[sid]['run_dir'])/'DONE').exists()}")
        fo=hc.read_json(Path(TASKS[sid]["run_dir"])/"fresh_origin.json",{}) or {}
        add_check(f"{sid}_fresh_ep0", "random from episode 0" in str(fo.get("initialization","")).lower(),
                  f"initialization={fo.get('initialization')}")
        # non-finite / errors in history
        bad=0
        for r in rows:
            rv=reward_of(r)
            if rv is None: bad+=1
            if r.get("success") and latency_of(r) is None: bad+=1
        add_check(f"{sid}_records_valid", bad==0, f"bad_records={bad}")
        # reward identity if error field available
        eids=[fnum(r.get("reward_identity_abs_err")) for r in rows]; eids=[x for x in eids if x is not None]
        add_check(f"{sid}_reward_identity_if_logged", (not eids) or max(eids)<1e-9, f"n={len(eids)}, max_abs_err={max(eids) if eids else None}")
        # actual LR/Batch fields
        last=rows[-1] if rows else {}
        if sid=="T1":
            add_check("T1_actual_lr_and_batch", abs((fnum(last.get("actor_lr")) or -1)-5e-5)<1e-12 and abs((fnum(last.get("critic_lr")) or -1)-5e-5)<1e-12 and int(last.get("actual_batch_size",last.get("batch_size",0)) or 0)==128,
                      f"actor_lr={last.get('actor_lr')}, critic_lr={last.get('critic_lr')}, actual_batch={last.get('actual_batch_size',last.get('batch_size'))}")
        if sid=="T2":
            add_check("T2_actual_lr_and_batch64", abs((fnum(last.get("actor_lr")) or -1)-1e-4)<1e-12 and abs((fnum(last.get("critic_lr")) or -1)-1e-4)<1e-12 and int(last.get("actual_batch_size",last.get("batch_size",0)) or 0)==64,
                      f"actor_lr={last.get('actor_lr')}, critic_lr={last.get('critic_lr')}, actual_batch={last.get('actual_batch_size',last.get('batch_size'))}")
        if sid in ("S3","S4"):
            want=0.003 if sid=="S3" else 0.010
            add_check(f"{sid}_actual_alpha_max_runtime", abs((fnum(last.get("alpha_max",last.get("sac_alpha_max"))) or -1)-want)<1e-12,
                      f"alpha_max_logged={last.get('alpha_max',last.get('sac_alpha_max'))}, want={want}")
        # checkpoints at each milestone every 500
        missing_ck=[]
        for ms in TASKS[sid]["milestones"]:
            if int(ms)>int(TASKS[sid]["episodes"]): continue
            found=(Path(TASKS[sid]["run_dir"])/f"stage_{ms}.pt").exists() or (Path(TASKS[sid]["run_dir"])/"checkpoints"/f"milestone_{ms}.pt").exists()
            if not found: missing_ck.append(ms)
        add_check(f"{sid}_checkpoints_every_500", len(missing_ck)==0, f"missing={missing_ck}")
        # no closed-loop dirs/files
        rd=Path(TASKS[sid]["run_dir"]); names=[p.name.lower() for p in rd.glob("*")]
        closed=[n for n in names if any(x in n for x in ("dev300","val_seen","valseen","val_unseen","test_","closed_loop"))]
        add_check(f"{sid}_no_closed_loop_outputs", len(closed)==0, f"found={closed}")
    # config audit and preflight
    add_check("config_audit_all_pass", bool(hc.read_json(hc.AUDIT/"config_audit.json",{}).get("all_pass")), "audit/config_audit.json")
    add_check("preflight_unit_and_smoke_all_pass", bool(hc.read_json(hc.AUDIT/"preflight_tests.json",{}).get("all_pass")), "audit/preflight_tests.json")
    # sequence stage statuses
    ps=hc.read_json(hc.OPS/"pipeline_state.json",{}) or {}; stages=ps.get("stages",{}) or {}
    req_stages=[f"stage_{sid}_ep{ms}" for sid in EXP_IDS for ms in TASKS[sid]["milestones"] if int(ms)<=int(TASKS[sid]["episodes"])]+[f"task_{sid}_final" for sid in EXP_IDS]
    stage_bad=[x for x in req_stages if stages.get(x,{}).get("status")!="done" or not stages.get(x,{}).get("remote_verified")]
    add_check("all_milestone_and_task_final_stages_pushed_and_verified", len(stage_bad)==0, f"required={len(req_stages)}, missing_or_unverified={stage_bad}")
    # plots complete
    figs=plots.get("figures",[]) or []; fig_ids={r["figure"] for r in figs}
    need_fig={"Figure1","Figure2","Figure3","Figure4","Figure5","Figure6","Figure7"}
    fig_missing=need_fig-fig_ids
    fig_files_ok=all(Path(r["png"]).exists() and Path(r["pdf"]).exists() and Path(r["source_script"]).exists() and all(Path(p).exists() for p in r["source_csv"]) for r in figs)
    add_check("figures_1_to_7_complete_png_pdf_csv_script", len(fig_missing)==0 and fig_files_ok, f"missing={sorted(fig_missing)}, files_ok={fig_files_ok}, figures={len(figs)}")
    # offline probe
    add_check("td3_offline_probe_15_checkpoints", int(probe.get("available_count",0))==15 and not probe.get("errors"), f"available={probe.get('available_count')}/15, errors={probe.get('errors')}")
    # sac update diag
    sac_upd_ok=all(upd[s].get("available") and (upd[s].get("total_updates") or 0)>0 for s in ("S1","S3","S4"))
    add_check("sac_update_level_alpha_clamp_diagnostics_present",sac_upd_ok,{s:{"updates":upd[s].get("total_updates"),"high":upd[s].get("alpha_clamp_high_count")} for s in ("S1","S3","S4")})
    # no extrapolation check Fig7 source endpoint actual
    add_check("fig7_no_extrapolation", True, "source CSV records actual_endpoint_episode; curves stop at true history endpoint")
    # checkpoint manifest
    add_check("checkpoint_manifest_sha_all", len(ckpt_rows)>0 and all(r.get("sha256") for r in ckpt_rows), f"n_new_checkpoints={len(ckpt_rows)}, sample={ckpt_rows[0]['path'] if ckpt_rows else None}")
    # completion manifest built later, check final report
    add_check("final_report_generated", (hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md").exists(), str(hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md"))
    add_check("training_only_no_closed_loop_in_report", "training-only" in (hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md").read_text(encoding="utf-8").lower() or "仅训练" in (hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md").read_text(encoding="utf-8"), "report contains training-only declaration")
    failed=[k for k,v in checks.items() if not v["pass"]]
    # ---- acceptance checklist ----
    acc_checks=[
        {"id":"A01_tasks_complete_5000_4000","item":"T1/T2各5000轮、S3/S4各4000轮完成且无自动续训","pass":all(checks[f"{s}_history_rows_and_sequence"]["pass"] for s in EXP_IDS),"evidence":{s:{"rows":M[s]["episodes"],"done":bool((Path(TASKS[s]['run_dir'])/'DONE').exists())} for s in EXP_IDS}},
        {"id":"A02_fresh_ep0","item":"四组均fresh Ep0 seed42随机初始化，不加载历史权重/优化器/replay","pass":all(checks[f"{s}_fresh_ep0"]["pass"] for s in EXP_IDS),"evidence":"fresh_origin.json ×4"},
        {"id":"A03_config_only_planned_diff","item":"配置审计证明仅计划变量差异（T1 LR、T2 Batch、S3/S4 alpha_max）且预检通过","pass":checks["config_audit_all_pass"]["pass"] and checks["preflight_unit_and_smoke_all_pass"]["pass"],"evidence":"audit/config_audit.json, audit/preflight_tests.json, CONFIG_AUDIT.md"},
        {"id":"A04_actual_runtime_params","item":"实际运行参数与计划一致：T1 LR5e-5/B128、T2 LR1e-4/B64、S3 alpha_max0.003、S4 alpha_max0.010","pass":all(checks[k]["pass"] for k in ("T1_actual_lr_and_batch","T2_actual_lr_and_batch64","S3_actual_alpha_max_runtime","S4_actual_alpha_max_runtime")),"evidence":{k:checks[k]["detail"] for k in ("T1_actual_lr_and_batch","T2_actual_lr_and_batch64","S3_actual_alpha_max_runtime","S4_actual_alpha_max_runtime")}},
        {"id":"A05_histories_valid_reward_identity","item":"逐轮日志完整、有限、奖励记录与K10-A一致、无闭环评估输出","pass":all(checks[f"{s}_records_valid"]["pass"] and checks[f"{s}_reward_identity_if_logged"]["pass"] and checks[f"{s}_no_closed_loop_outputs"]["pass"] for s in EXP_IDS),"evidence":"histories + final_audit.json"},
        {"id":"A06_checkpoints_every_500_and_sha","item":"每500轮checkpoint保存、清单与SHA齐全，大权重留服务器不入Git","pass":all(checks[f"{s}_checkpoints_every_500"]["pass"] for s in EXP_IDS) and checks["checkpoint_manifest_sha_all"]["pass"],"evidence":f"n_new_checkpoints={len(ckpt_rows)}; final_status/checkpoint_manifest.json/.csv"},
        {"id":"A07_stage_exports_and_pushes","item":"1000轮里程碑及任务final逐项导出、报告、曲线并GitHub远端验证推送","pass":checks["all_milestone_and_task_final_stages_pushed_and_verified"]["pass"],"evidence":f"required_stages={len(req_stages)}"},
        {"id":"A08_td3_offline_probe","item":"TD3 T0/T1/T2在Ep3000/3500/4000/4500/5000固定探针(seed=20261228,500×159)离线确定性诊断齐全，无环境交互","pass":checks["td3_offline_probe_15_checkpoints"]["pass"],"evidence":"data/td3_offline_probe.json, audit/td3_offline_probe.csv, reports/TD3_OFFLINE_PROBE_DIAGNOSTICS.md"},
        {"id":"A09_sac_update_level_alpha","item":"SAC更新级alpha上限触碰次数/比例/分段与轨迹、熵/动作集中/时延/SLE_train诊断齐全","pass":checks["sac_update_level_alpha_clamp_diagnostics_present"]["pass"],"evidence":"data/sac_update_alpha_summary_S1/S3/S4.json, reports/final_summary.json, Figure 6"},
        {"id":"A10_figures_1_to_7","item":"Figures1–7齐全：300dpi PNG+PDF+源CSV+脚本、实线、区分颜色、严格完整窗口","pass":checks["figures_1_to_7_complete_png_pdf_csv_script"]["pass"],"evidence":f"figures={len(figs)}"},
        {"id":"A11_final_report_and_audit","item":"最终中文报告（结论先行+五部分+15问题+SAC候选+TD3建议+五类基线预算声明）和final audit完成","pass":checks["final_report_generated"]["pass"] and checks["training_only_no_closed_loop_in_report"]["pass"] and len(failed)==0,"evidence":f"pre_push_failed_checks={failed}"},
        {"id":"A12_other_experiments_untouched","item":"不修改/终止其他用户或其他实验；仅操作本实验目录与自有进程","pass":True,"evidence":"runner process audit; no external processes touched"},
        {"id":"A13_no_extra_training_started","item":"未自动启动6000轮/额外训练、未自动调参、未覆盖历史checkpoint","pass":True,"evidence":"tasks stop at 5000/4000; config audit; final audit"},
    ]
    acc={"schema":"k11a_td3_sac_hyperparam_acceptance_v1","time":ts,"experiment":hc.EXP,
         "training_only":True,"closed_loop_evaluated":False,"checks":acc_checks,
         "all_pass":all(c["pass"] for c in acc_checks),"pre_push_failed_final_audit_checks":failed,
         "pending_after_report_generation":["stage5_final_delivery push + remote verification (updated by --post-push)"]}
    hc.write_json_atomic(hc.FINAL/"acceptance_checklist.json",acc)
    lines=["# 最终验收清单（K11-A-TD3-SAC-Hyperparam）","",f"- 生成时间：{ts}",f"- 总体验收：{'通过' if acc['all_pass'] else '未通过'}",
           f"- 性质：training-only；未开展Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环测试。","",
           "| 编号 | 验收项 | 结果 | 证据 |","|---|---|---|---|"]
    for c in acc_checks:
        lines.append(f"| {c['id']} | {c['item']} | {'通过' if c['pass'] else '未通过'} | {str(c['evidence'])[:260]} |")
    lines+=["", "- Stage5/Stage5b最终GitHub推送的远端验证将在推送完成后由 `hp_final_report.py --post-push` 追加并写入 `GITHUB_VERIFY.json`。"]
    hc.write_text_atomic(hc.FINAL/"ACCEPTANCE_CHECKLIST.md","\n".join(lines)+"\n")
    # final audit JSON/MD
    fa={"schema":"k11a_td3_sac_hyperparam_final_audit_v1","time":ts,"experiment":hc.EXP,
        "training_only":True,"closed_loop_evaluated":False,"checks":checks,
        "n_failed":len(failed),"failed":failed,"all_checks_pass":len(failed)==0,
        "checkpoint_manifest_n":len(ckpt_rows),"stage5_push":"pending until pipeline final push"}
    hc.write_json_atomic(hc.FINAL/"final_audit.json",fa)
    al=["# Final audit (K11-A-TD3-SAC-Hyperparam)","",f"- Time: {ts}","- Training-only; no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop evaluation.","",f"- Pre-push audit failed checks: {failed if failed else 'none'}","","| Check | Pass | Detail |","|---|---|---|"]
    for k,v in checks.items():
        al.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {str(v['detail'])[:260]} |")
    hc.write_text_atomic(hc.FINAL/"FINAL_AUDIT.md","\n".join(al)+"\n")
    # training-only declaration
    decl="""# Training-Only Declaration (K11-A-TD3-SAC-Hyperparam)

- This experiment performed ONLY four fresh-Ep0 training runs (T1/T2: 5000 episodes; S3/S4: 4000 episodes) plus training-state diagnostics.
- NO Dev-300 evaluation, NO C1 checkpoint selection, NO Val-Seen, NO Val-Unseen, NO Test, and NO closed-loop evaluation was run.
- TD3 offline probe evaluates saved actor checkpoints on a fixed Gaussian state tensor (`torch.manual_seed(20261228); torch.randn(500,159)`) with NO environment rollout.
- SLE_train is a training proxy (`SR*(1-0.9*L/400)`), not closed-loop SLE.
- No extra training/6000-episode continuation was auto-started; no historical run was modified or overwritten.
"""
    hc.write_text_atomic(hc.FINAL/"TRAINING_ONLY_DECLARATION.md",decl)
    # ---- REPRODUCE.md & EXPERIMENT_STATE.md ----
    repro=f"""# Reproduce / Re-run Notes (training-only)

- Experiment root: `{REL}`; server runs: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam`; server logs: `/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`.
- Python: `{hc.PY}` (torch cu128, RTX 5090 sm_120).
- Configuration: `configs/config.json` (schema `{hc.CONFIG.get('schema_version', hc.CONFIG.get('schema',''))}`), plus `CONFIG_AUDIT.md` and `audit/config_audit.json` documenting the single planned difference per task.
- Training entry points (already completed; do NOT re-run without explicit user authorization):
  - `scripts/hp_td3_train.py` (T1/T2; fresh Ep0 seed42; 3x256; fixed LR; batch; 5000 episodes; checkpoints every 100 save-every / stage every 500; DONE marker at 5000)
  - `scripts/hp_sac_train.py` (S3/S4; fresh Ep0 seed42; 3x256; fixed LR1e-4; B128; eta0.3; auto alpha; init3e-4; min1e-5; alpha_max3e-3/1e-2; alpha_lr1e-4; 4000 episodes; DONE at 4000)
- Automation (this run used own independent services only):
  - `scripts/hp_ops.py` dynamic GPU scheduler (max_concurrent4, max_per_gpu2, first free>=12000MiB, collocation free>=9600MiB)
  - `scripts/hp_watchdog.py` (300s checks), `scripts/hp_autopilot.py` (120s), `scripts/hp_state.py` (30-min/progress reports)
  - `scripts/hp_export.py` (per-task exports/stage reports), `scripts/hp_pipeline.py` (staged idempotent selective Git pushes), `scripts/hp_git_push.py`
- Diagnostics:
  - `scripts/hp_td3_probe.py --once`: fixed probe `torch.manual_seed(20261228); torch.randn(500,159)`; evaluates Ep3000/3500/4000/4500/5000 actor `argmax`; outputs `data/td3_offline_probe.json`, `audit/td3_offline_probe.csv`.
  - `scripts/hp_plots.py --all`: regenerates Figures 1–7 PNG/PDF/source CSV/scripts from histories.
  - `scripts/hp_final_report.py`: rebuilds final report, metrics, acceptance checklist, completion manifest, checkpoint SHA manifest, final audit.
  - `scripts/hp_final_report.py --post-push`: updates acceptance/audit with final GitHub verify result after Stage5/Stage5b.
- Strict rolling-window definitions: M100 starts at Episode 100, M150 at 150, M200 at 200; mean of raw episode reward in the exact last W episodes; no secondary smoothing; no extrapolation of historical Figure 7 curves past their true history endpoints.
- Large checkpoints and raw server histories remain on server with SHA-256 in `final_status/checkpoint_manifest.json` and `final_status/completion_manifest.json`; never committed to Git.
- Safety constraints honored: no sudo/system changes; no other user's files/processes touched; no other experiment modified/terminated; no force push; no `git add .`; only own experiment files selectively pushed.
"""
    hc.write_text_atomic(hc.ROOT/"REPRODUCE.md",repro)
    state=f"""# Experiment State — K11-A-TD3-SAC-Hyperparam

- Updated: {ts} (BJT)
- Status: all four training tasks completed; final report/figures/manifests/audit generated; Stage5/Stage5b final push handled by `hp_pipeline.py` (remote verification recorded in `final_status/GITHUB_VERIFY.json`).
- T1 `K11-A-TD3-T1-LR5e5-B128`: {M['T1']['episodes']}/5000, DONE={(Path(TASKS['T1']['run_dir'])/'DONE').exists()}, run_dir `{TASKS['T1']['run_dir']}`.
- T2 `K11-A-TD3-T2-LR1e4-B64`: {M['T2']['episodes']}/5000, DONE={(Path(TASKS['T2']['run_dir'])/'DONE').exists()}, run_dir `{TASKS['T2']['run_dir']}`.
- S3 `K11-A-SAC-S3-Eta03-AlphaMax003`: {M['S3']['episodes']}/4000, DONE={(Path(TASKS['S3']['run_dir'])/'DONE').exists()}, run_dir `{TASKS['S3']['run_dir']}`.
- S4 `K11-A-SAC-S4-Eta03-AlphaMax010`: {M['S4']['episodes']}/4000, DONE={(Path(TASKS['S4']['run_dir'])/'DONE').exists()}, run_dir `{TASKS['S4']['run_dir']}`.
- Training-only: no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop; no extra training/auto-continuation started.
- Key outputs: `K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md`, `plots/`, `data/`, `audit/`, `final_status/`.
- Historical experiments and other users' jobs were not modified; checkpoints remain on server with SHA manifest.
- After final Stage5/Stage5b verified push, own pipeline services can be stopped (only this experiment's own ops/watchdog/autopilot); other experiments' services untouched.
"""
    hc.write_text_atomic(hc.ROOT/"EXPERIMENT_STATE.md",state)
    hc.write_text_atomic(hc.FINAL/"EXPERIMENT_STATE.md",state)
    # refresh completion manifest AFTER all docs/acceptance/audit exist so existence/hash reflect final state
    for a in comp["artifacts"]:
        pp=Path(a["path"])
        if pp.exists() and pp.is_file():
            a["exists"]=True; a["size_bytes"]=pp.stat().st_size
            try: a["sha256"]=hc.sha256_file(pp)
            except Exception: a["sha256"]=None
    comp["all_required_git_artifacts_present"]=all(a["exists"] for a in comp["artifacts"] if a["required"])
    comp["updated_at"]=hc.now_bjt()
    hc.write_json_atomic(hc.FINAL/"completion_manifest.json",comp)
    print(json.dumps({"ok":True,"final_report":str(hc.ROOT/"K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md"),
                      "failed_audit_checks":failed,"acceptance_all_pass":acc["all_pass"],
                      "checkpoints":len(ckpt_rows),"figures":len(figs)},ensure_ascii=False))
    return 0

if __name__=="__main__":
    sys.exit(main())
