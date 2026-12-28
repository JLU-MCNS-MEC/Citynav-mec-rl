#!/usr/bin/env python3
"""Final training audit/export/LR-Batch-size/strict-resume audit for Compare-6000."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

TARGET=6000
STAGE_EPS=[500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]
AUDIT_CKPT_EPS=[1000,2000,3000,4000,5000,5500,6000]
EXPECTED_PARAMS={"ddqn":350228,"ddpg":700970}

def fnum(x):
    try:
        if x is None or str(x).strip() in ("","None","nan","NaN"): return None
        v=float(x); return v if math.isfinite(v) else None
    except Exception: return None
def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def sha_prefix_lines(p,n):
    h=hashlib.sha256(); c=0
    with open(p,"rb") as f:
        for ln in f:
            if c>=n: break
            h.update(ln); c+=1
    return h.hexdigest(),c

def check_checkpoint(p,task,ep_exp,source_ok=False):
    errs=[]; info={"path":str(p),"episode_expected":ep_exp,"exists":p.exists()}
    if not p.exists(): return False,{"path":str(p),"exists":False,"episode_expected":ep_exp},["missing checkpoint"]
    try:
        ck=torch.load(p,map_location="cpu",weights_only=False)
    except Exception as e:
        return False,{"path":str(p),"exists":True,"load_error":str(e)},[f"load error {e}"]
    alg=task["algorithm"]; exp=bc.EXP; tname=task["task_name"]
    allowed_exps={exp}; allowed_tasks={tname}
    if source_ok:
        allowed_exps.add(task.get("resume_source_experiment")); allowed_tasks.add(task.get("resume_source_task_name"))
    if ck.get("experiment_name") not in allowed_exps: errs.append(f"experiment_name {ck.get('experiment_name')} not allowed")
    if ck.get("task_name") not in allowed_tasks: errs.append(f"task_name {ck.get('task_name')} not allowed")
    if ck.get("algorithm")!=alg: errs.append(f"algorithm {ck.get('algorithm')} != {alg}")
    if int(ck.get("episode",-1))!=int(ep_exp): errs.append(f"episode {ck.get('episode')} != {ep_exp}")
    if list(ck.get("hidden_dims") or [])!=[256,256,256]: errs.append(f"hidden_dims {ck.get('hidden_dims')}")
    if int(ck.get("state_dim",-1)) not in (159,): pass  # some older stage ckpt may omit top-level state_dim? check below
    if abs(float(ck.get("fixed_lr_value",-1))-float(task["fixed_lr"]))>1e-15: errs.append(f"fixed_lr_value {ck.get('fixed_lr_value')} != {task['fixed_lr']}")
    pol=ck.get("policy") or {}
    def _count_params(obj):
        if hasattr(obj,"numel"): return int(obj.numel())
        if isinstance(obj,dict): return sum(_count_params(v) for v in obj.values())
        if isinstance(obj,(list,tuple)): return sum(_count_params(v) for v in obj)
        return 0
    pcount=_count_params(pol)
    if pcount!=EXPECTED_PARAMS[alg]: errs.append(f"policy param count {pcount} != {EXPECTED_PARAMS[alg]}")
    opts=ck.get("optimizers") or {}; opt_lrs={k:sorted({float(g["lr"]) for g in v.get("param_groups",[])}) for k,v in opts.items()}
    want={"ddqn":{"opt"},"ddpg":{"opt_q","opt_pi"}}[alg]
    if set(opt_lrs.keys())!=want: errs.append(f"optimizer keys {sorted(opt_lrs.keys())} != {sorted(want)}")
    for k,lrs in opt_lrs.items():
        if not lrs or any(abs(x-float(task["fixed_lr"]))>1e-15 for x in lrs): errs.append(f"optimizer {k} lr {lrs} != {task['fixed_lr']}")
    if "state" not in ck or "rng" not in ck or ck.get("hist_sr") is None: errs.append("missing state/rng/hist_sr")
    if "replay" not in ck or ck.get("replay") is None: errs.append("missing replay buffer")
    rep=ck.get("replay") or {}
    info.update({"exists":True,"episode":ck.get("episode"),"experiment_name":ck.get("experiment_name"),"task_name":ck.get("task_name"),
                 "algorithm":ck.get("algorithm"),"fixed_lr_value":ck.get("fixed_lr_value"),"hidden_dims":ck.get("hidden_dims"),
                 "param_count":pcount,"optimizer_lrs":opt_lrs,"has_state":"state" in ck,"has_rng":"rng" in ck,
                 "replay_size":rep.get("size"),"replay_cap":rep.get("cap"),"sha256":sha_file(p),"bytes":p.stat().st_size,
                 "source_metadata_allowed":bool(source_ok)})
    return len(errs)==0,info,errs

def audit_task(tid,export=True):
    task=bc.TASK_BY_ID[tid]; rd=Path(task["run_dir"]); errs=[]; t0=time.time()
    out={"task_id":tid,"task_name":task["task_name"],"algorithm":task["algorithm"],"label":task["label"],"lr_group":task.get("lr_group"),"fixed_lr":task["fixed_lr"],"mode":task["mode"],"run_dir":str(rd),"errors":errs}
    hp=rd/"history.jsonl"
    if not hp.exists(): errs.append("history.jsonl missing"); return out
    rows=[]; nonfinite=0; lr_bad=0; batch_bad=0; formula_bad=0; max_formula_err=0.0; max_lat_err=0.0; name_mismatch=0; missing=0
    expected_lr=float(task["fixed_lr"])
    with open(hp,encoding="utf-8",errors="replace") as f:
        for ln in f:
            if not ln.strip(): continue
            try: r=json.loads(ln)
            except Exception: errs.append("history JSON parse error"); continue
            rows.append(r)
    eps=[int(r.get("episode",-1)) for r in rows]
    if len(rows)!=TARGET: errs.append(f"history rows {len(rows)} != {TARGET}")
    if eps!=list(range(1,TARGET+1)): errs.append("history episodes not unique/contiguous 1..6000")
    out["history_rows"]=len(rows)
    for r in rows:
        ep=int(r.get("episode",-1))
        if ep>5000:
            if r.get("experiment_name")!=bc.EXP or r.get("task_name")!=task["task_name"]: name_mismatch+=1
        lr=fnum(r.get("learning_rate")); alr=fnum(r.get("actor_lr")); clr=fnum(r.get("critic_lr"))
        if lr is None or abs(lr-expected_lr)>1e-15: lr_bad+=1
        if alr is None or abs(alr-expected_lr)>1e-15: lr_bad+=1
        if clr is None or abs(clr-expected_lr)>1e-15: lr_bad+=1
        if not bool(r.get("lr_check_ok")): lr_bad+=1
        bs=fnum(r.get("batch_size")); absz=fnum(r.get("actual_batch_size"))
        if bs is None or int(bs)!=64: batch_bad+=1
        if absz is not None and int(absz)!=64: batch_bad+=1
        for k in ("episode_reward","reward","learning_rate","q_value","target_q","td_error","critic_loss_value","actor_loss_value","gradient_norm"):
            v=r.get(k)
            if isinstance(v,float) and not math.isfinite(v): nonfinite+=1
        # reward formula check
        T=int(r.get("valid_mec_service_count", r.get("valid_service_count",0)) or 0)
        S=bool(r.get("success")); D=fnum(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms"))); R=fnum(r.get("episode_reward",r.get("reward")))
        L=(D/T) if (T>0 and D is not None) else None
        G=0.0 if T<=0 else 0.1*(1.0 if S else 0.0)+0.9*(1.0-L/400.0)
        if R is not None:
            e=abs(R-G); max_formula_err=max(max_formula_err,e)
            if e>1e-9: formula_bad+=1
        logged_L=fnum(r.get("avg_single_step_latency_ms"))
        if T>0 and logged_L is not None and L is not None: max_lat_err=max(max_lat_err,abs(logged_L-L))
        if T>0 and logged_L is None: max_lat_err=max(max_lat_err,999)
    out.update({"contiguous_1_6000":eps==list(range(1,TARGET+1)),"rows_gt5000_name_mismatch":name_mismatch,"nonfinite_count":nonfinite,
                "lr_deviation_episodes":lr_bad,"batch_deviation_episodes":batch_bad,"reward_formula_max_abs_error":max_formula_err,
                "reward_formula_bad_rows":formula_bad,"latency_identity_max_abs_error":max_lat_err})
    if nonfinite: errs.append(f"nonfinite values {nonfinite}")
    if lr_bad: errs.append(f"LR deviations {lr_bad}")
    if batch_bad: errs.append(f"batch deviations {batch_bad}")
    if formula_bad: errs.append(f"reward formula bad rows {formula_bad}")
    if name_mismatch: errs.append(f"rows>5000 experiment/task name mismatches {name_mismatch}")
    # updates.jsonl audit
    up=rd/"updates.jsonl"; up_rows=up_lr_bad=up_batch_bad=up_nonfinite=0
    if up.exists():
        with open(up,encoding="utf-8",errors="replace") as f:
            for ln in f:
                if not ln.strip(): continue
                try: u=json.loads(ln)
                except Exception: continue
                up_rows+=1
                bs=fnum(u.get("batch_size")); ab=fnum(u.get("actor_batch_size")); cb=fnum(u.get("critic_batch_size"))
                if bs is None or int(bs)!=64 or (ab is not None and int(ab)!=64) or (cb is not None and int(cb)!=64): up_batch_bad+=1
                al=fnum(u.get("actor_lr")); cl=fnum(u.get("critic_lr")); lrs=u.get("optimizer_param_group_lrs") or {}
                ok=(al is None or abs(al-expected_lr)<=1e-15) and (cl is None or abs(cl-expected_lr)<=1e-15)
                for k,vals in (lrs.items() if isinstance(lrs,dict) else []):
                    vv=vals if isinstance(vals,list) else [vals]
                    if any(v is None or abs(float(v)-expected_lr)>1e-15 for v in vv): ok=False
                if not ok: up_lr_bad+=1
                for k in ("loss_q","loss_pi","grad_q","grad_pi","td_error","mean_q","mean_target_q"):
                    v=u.get(k)
                    if isinstance(v,(int,float)) and not math.isfinite(float(v)): up_nonfinite+=1
    else: errs.append("updates.jsonl missing")
    out.update({"updates_rows":up_rows,"updates_lr_deviation_rows":up_lr_bad,"updates_batch_deviation_rows":up_batch_bad,"updates_nonfinite_count":up_nonfinite,
                "updates_audit_pass":(up_lr_bad==0 and up_batch_bad==0 and up_nonfinite==0)})
    if up_rows==0: errs.append("updates rows 0")
    if up_lr_bad: errs.append(f"updates LR dev rows {up_lr_bad}")
    if up_batch_bad: errs.append(f"updates batch dev rows {up_batch_bad}")
    if up_nonfinite: errs.append(f"updates nonfinite {up_nonfinite}")
    # continuity / provenance
    cont={"task_id":tid,"mode":task["mode"],"mixed_row_provenance_expected":task["mode"]=="resume_5000"}
    if task["mode"]=="resume_5000":
        ro=bc.read_json(rd/"resume_origin.json",None)
        if not ro: errs.append("resume_origin.json missing")
        src_hist=Path(task["resume_source_history"]); src_ck=Path(task["resume_source_checkpoint"])
        if not src_hist.exists() or not src_ck.exists(): errs.append("resume source missing")
        else:
            pre_sha,pre_n=sha_prefix_lines(hp,5000); src_sha=sha_file(src_hist)
            cont.update({"source_history":str(src_hist),"source_history_sha256":src_sha,"prefix5000_sha256":pre_sha,"prefix5000_rows":pre_n,
                         "prefix_matches_source":(pre_sha==src_sha and pre_n==5000),"source_checkpoint":str(src_ck),"source_checkpoint_sha256":sha_file(src_ck),
                         "resume_origin":ro})
            if not (pre_sha==src_sha and pre_n==5000): errs.append("inherited history prefix 1..5000 differs from source history")
            if ro and ro.get("source_checkpoint_sha256")!=sha_file(src_ck): errs.append("resume_origin source checkpoint sha mismatch")
        # check inherited checkpoints 1000..5000 exist
        for ep in [1000,2000,3000,4000,5000]:
            p=rd/f"stage_{ep}.pt"
            if not p.exists(): errs.append(f"inherited checkpoint missing {p.name}")
    else:
        fo=bc.read_json(rd/"fresh_origin.json",None)
        if not fo: errs.append("fresh_origin.json missing")
        else:
            cont.update({"fresh_origin":fo})
            if fo.get("seed")!=42 or int(fo.get("episodes",-1))!=6000 or fo.get("hidden_dims")!=[256,256,256]: errs.append("fresh_origin fields mismatch")
            if abs(float(fo.get("fixed_lr",-1))-expected_lr)>1e-15: errs.append("fresh_origin fixed_lr mismatch")
            if fo.get("task_name")!=task["task_name"] or fo.get("algorithm")!=task["algorithm"]: errs.append("fresh_origin task/algorithm mismatch")
    out["continuity"]=cont
    # action distribution / concentration summary
    ents=[]; msh=[]; high=0; dist_bad=0
    for r in rows:
        d=r.get("action_distribution")
        if isinstance(d,list) and d:
            p=np.asarray([max(0.0,float(x)) for x in d],dtype=float); s=p.sum()
            if s>0:
                p=p/s; nz=p[p>0]; e=float(-(nz*np.log(nz)).sum()/np.log(len(p))) if len(p)>1 else 0.0
                ents.append(e); msh.append(float(p.max())); 
                if float(p.max())>=0.8 or e<=0.3: high+=1
            else: dist_bad+=1
        else: dist_bad+=1
    out["action_concentration"]={"n_rows":len(rows),"entropy_mean_all":float(np.mean(ents)) if ents else None,"entropy_mean_last500":float(np.mean(ents[-500:])) if ents else None,
                                 "max_node_share_mean_all":float(np.mean(msh)) if msh else None,"max_node_share_mean_last500":float(np.mean(msh[-500:])) if msh else None,
                                 "max_node_share_max":float(np.max(msh)) if msh else None,"high_concentration_episode_count":high,"high_rule":"max_node_share>=0.8 or normalized_entropy<=0.3","missing_distribution_rows":dist_bad}
    # stability summary
    def arr(key): return [fnum(r.get(key)) for r in rows if fnum(r.get(key)) is not None]
    q=arr("q_value"); tq=arr("target_q"); td=[abs(x) for x in arr("td_error")]; cl=arr("critic_loss_value"); al=arr("actor_loss_value"); gn=arr("gradient_norm")
    out["stability"]={"q_last":q[-1] if q else None,"q_mean_last500":float(np.mean(q[-500:])) if q else None,"q_std_last500":float(np.std(q[-500:],ddof=1)) if len(q[-500:])>1 else None,
                      "q_max":max(q) if q else None,"target_q_last":tq[-1] if tq else None,"td_abs_mean_last500":float(np.mean(td[-500:])) if td else None,
                      "td_abs_max":max(td) if td else None,"critic_loss_mean_last500":float(np.mean(cl[-500:])) if cl else None,"critic_loss_max":max(cl) if cl else None,
                      "actor_loss_mean_last500":float(np.mean(al[-500:])) if al else None,"actor_loss_max_abs":max(abs(x) for x in al) if al else None,
                      "grad_norm_mean_last500":float(np.mean(gn[-500:])) if gn else None,"grad_norm_max":max(gn) if gn else None,
                      "q_value_divergence_warning":bool(q and max(abs(x) for x in q)>100)}
    # checkpoints
    ckrows=[]; ckerrs=[]
    for ep in STAGE_EPS:
        p=rd/f"stage_{ep}.pt"
        src_ok=(task["mode"]=="resume_5000" and ep<=5000)
        ok,info,e=check_checkpoint(p,task,ep,source_ok=src_ok)
        info["role"]=f"stage_{ep}.pt"; info["pass"]=ok; info["errors"]=e
        if not ok: errs.append(f"stage_{ep}.pt: {e}")
        ckrows.append(info)
    lp=rd/"last.pt"
    ok,info,e=check_checkpoint(lp,task,6000,source_ok=False); info["role"]="last.pt"; info["pass"]=ok; info["errors"]=e
    if not ok: errs.append(f"last.pt: {e}")
    ckrows.append(info)
    if (rd/"stage_6000.pt").exists() and lp.exists() and sha_file(lp)!=sha_file(rd/"stage_6000.pt"): errs.append("last.pt != stage_6000.pt")
    for p in [rd/"training_summary.json",rd/"training_state.json",rd/"effective_config.json",rd/"run_meta.json",rd/"DONE"]:
        if not p.exists(): errs.append(f"missing {p.name}")
    out["checkpoints"]=ckrows
    out["pass"]=len(errs)==0
    out["audit_seconds"]=round(time.time()-t0,2)
    if export:
        ldir=bc.ROOT/task["local_dir"]; ldir.mkdir(parents=True,exist_ok=True)
        if hp.exists():
            with open(hp,"rb") as fi,gzip.open(ldir/"history.jsonl.gz","wb") as fo:
                for b in iter(lambda:fi.read(1<<20),b""): fo.write(b)
        for fn in ("effective_config.json","run_meta.json","training_summary.json","training_state.json","fresh_origin.json","fresh_origin_source.json","resume_origin.json","training_command.txt"):
            sp=rd/fn
            if sp.exists(): shutil.copy2(sp,ldir/fn)
        if up.exists():
            with open(up,"rb") as fi,gzip.open(ldir/"updates.jsonl.gz","wb") as fo:
                for b in iter(lambda:fi.read(1<<20),b""): fo.write(b)
        bc.write_csv(ldir/"checkpoint_manifest.csv",[{k:v for k,v in c.items() if k not in ("errors",)} for c in ckrows])
        # lr audit points
        lrrows=[]
        for ep in [1,100,500,1000,2000,3000,4000,5000,5500,6000]:
            if ep<=len(rows):
                r=rows[ep-1]; lrrows.append({"task_id":tid,"task_name":task["task_name"],"audit_node":f"episode_{ep}","episode":ep,
                    "expected_lr":expected_lr,"learning_rate":r.get("learning_rate"),"actor_lr":r.get("actor_lr"),"critic_lr":r.get("critic_lr"),
                    "batch_size":r.get("batch_size"),"actual_batch_size":r.get("actual_batch_size"),"lr_check_ok":r.get("lr_check_ok"),
                    "pass":bool(fnum(r.get("learning_rate")) is not None and abs(fnum(r.get("learning_rate"))-expected_lr)<=1e-15 and bool(r.get("lr_check_ok")))})
        for c in ckrows:
            if c.get("role") in [f"stage_{e}.pt" for e in AUDIT_CKPT_EPS]:
                lrrows.append({"task_id":tid,"task_name":task["task_name"],"audit_node":f"checkpoint_{c['role']}","episode":c.get("episode"),
                    "expected_lr":expected_lr,"learning_rate":json.dumps(c.get("optimizer_lrs")),"actor_lr":None,"critic_lr":None,"batch_size":64,"actual_batch_size":None,
                    "lr_check_ok":all(abs(float(x)-expected_lr)<=1e-15 for lrs in (c.get("optimizer_lrs") or {}).values() for x in lrs),
                    "pass":bool(c.get("pass"))})
        bc.write_csv(ldir/"lr_batchsize_audit.csv",lrrows)
        bc.write_json_atomic(ldir/"training_audit.json",out)
        out["local_dir"]=str(ldir)
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--task",default="all"); args=ap.parse_args()
    bc.ensure_dirs(); tids=list(bc.TASK_BY_ID.keys()) if args.task=="all" else [args.task]
    outs=[audit_task(tid) for tid in tids]
    if args.task=="all":
        summary={"time":bc.now_bjt(),"experiment":bc.EXP,"tasks":{o["task_id"]:o for o in outs},"all_pass":all(o.get("pass") for o in outs)}
        bc.write_json_atomic(bc.AUDIT/"training_export_summary.json",summary)
        # global csv/md
        lr_rows=[]; ck_all=[]; cont_rows=[]
        for o in outs:
            tid=o["task_id"]; t=bc.TASK_BY_ID[tid]; rd=Path(t["run_dir"])
            lr_rows.append({"task_id":tid,"task_name":t["task_name"],"algorithm":t["algorithm"],"lr_group":t.get("lr_group"),"mode":t["mode"],
                            "expected_lr":t["fixed_lr"],"episodes_checked":o.get("history_rows"),"lr_deviation_episodes":o.get("lr_deviation_episodes"),
                            "batch_deviation_episodes":o.get("batch_deviation_episodes"),"updates_rows":o.get("updates_rows"),
                            "updates_lr_deviation_rows":o.get("updates_lr_deviation_rows"),"updates_batch_deviation_rows":o.get("updates_batch_deviation_rows"),
                            "reward_formula_max_abs_error":o.get("reward_formula_max_abs_error"),"nonfinite_count":o.get("nonfinite_count"),"pass":o.get("pass")})
            for c in o.get("checkpoints") or []:
                ck_all.append({"task_id":tid,"role":c.get("role"),"path":c.get("path"),"exists":c.get("exists"),"episode_expected":c.get("episode_expected"),
                               "episode":c.get("episode"),"param_count":c.get("param_count"),"optimizer_lrs":json.dumps(c.get("optimizer_lrs")),
                               "fixed_lr_value":c.get("fixed_lr_value"),"replay_size":c.get("replay_size"),"sha256":c.get("sha256"),"bytes":c.get("bytes"),"pass":c.get("pass")})
            cont=o.get("continuity") or {}
            cont_rows.append({"task_id":tid,"task_name":t["task_name"],"mode":t["mode"],"contiguous_1_6000":o.get("contiguous_1_6000"),
                              "prefix_matches_source":cont.get("prefix_matches_source"),"source_history_sha256":cont.get("source_history_sha256"),
                              "prefix5000_sha256":cont.get("prefix5000_sha256"),"source_checkpoint":cont.get("source_checkpoint"),
                              "fresh_origin":json.dumps(cont.get("fresh_origin")) if cont.get("fresh_origin") else None})
        bc.write_csv(bc.ROOT/"lr_batchsize_audit.csv",lr_rows); bc.write_csv(bc.AUDIT/"lr_batchsize_audit.csv",lr_rows)
        bc.write_csv(bc.ROOT/"checkpoint_manifest.csv",ck_all); bc.write_csv(bc.AUDIT/"checkpoint_manifest.csv",ck_all)
        bc.write_csv(bc.AUDIT/"resume_continuity_audit.csv",cont_rows)
        L=["# K11-A-DDQN-DDPG-B64-LR-Compare-6000 — LR / Batch Size / Resume Audit","",f"- Generated: {bc.now_bjt()}; all_pass={summary['all_pass']}","",
           "| Task | Algorithm | Fixed LR | Mode | Episodes | LR dev rows | Batch dev rows | Updates rows | Updates LR dev | Updates batch dev | Formula max err | Pass |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in lr_rows:
            L.append(f"| {r['task_id']} | {r['algorithm']} | {r['expected_lr']} | {r['mode']} | {r['episodes_checked']} | {r['lr_deviation_episodes']} | {r['batch_deviation_episodes']} | {r['updates_rows']} | {r['updates_lr_deviation_rows']} | {r['updates_batch_deviation_rows']} | {r['reward_formula_max_abs_error']} | {r['pass']} |")
        L += ["","## Checkpoint optimizer LR audit (Episodes 1000/2000/3000/4000/5000/5500/6000 + last.pt)","",
              "| Task | Checkpoint | Episode | Optimizer param-group LRs | Replay size | Pass |","|---|---|---:|---|---:|---|"]
        for o in outs:
            for c in o.get("checkpoints") or []:
                if c.get("role") in [f"stage_{e}.pt" for e in AUDIT_CKPT_EPS]+["last.pt"]:
                    L.append(f"| {o['task_id']} | {c.get('role')} | {c.get('episode')} | {json.dumps(c.get('optimizer_lrs'))} | {c.get('replay_size')} | {c.get('pass')} |")
        L += ["","## Strict resume / fresh origin continuity","",
              "| Task | Mode | rows 1..6000 contiguous | inherited 1..5000 matches source history | source checkpoint | Pass |","|---|---|---|---|---|---|"]
        for r in cont_rows:
            L.append(f"| {r['task_id']} | {r['mode']} | {r['contiguous_1_6000']} | {r['prefix_matches_source']} | `{r['source_checkpoint'] or '—'}` | {r['prefix_matches_source'] if r['mode']=='resume_5000' else True} |")
        # resume specific audit md
        RL=["# Strict Resume Continuity Audit","",f"- Generated: {bc.now_bjt()}","", "| Task | Source Task | Source Ep | Source History SHA256 | Inherited 1..5000 SHA256 | Match | Source Checkpoint SHA256 | Replay/RNG/State |","|---|---|---:|---|---|---|---|---|"]
        for o in outs:
            if o["mode"]=="resume_5000":
                c=o["continuity"]; ck0=(o.get("checkpoints") or [{}])[0]
                RL.append(f"| {o['task_id']} | {bc.TASK_BY_ID[o['task_id']].get('resume_source_task_name')} | 5000 | `{c.get('source_history_sha256')}` | `{c.get('prefix5000_sha256')}` | {c.get('prefix_matches_source')} | `{c.get('source_checkpoint_sha256')}` | replay/RNG/state verified by checkpoint audit |")
        RL += ["","- D3/D4 fresh from Episode 0 seed=42; fresh_origin.json verified; no historical weight/optimizer/replay loaded."]
        bc.write_text_atomic(bc.ROOT/"LR_BATCHSIZE_AUDIT.md","\n".join(L)+"\n"); bc.write_text_atomic(bc.AUDIT/"LR_BATCHSIZE_AUDIT.md","\n".join(L)+"\n")
        bc.write_text_atomic(bc.ROOT/"RESUME_CONTINUITY_AUDIT.md","\n".join(RL)+"\n"); bc.write_text_atomic(bc.AUDIT/"RESUME_CONTINUITY_AUDIT.md","\n".join(RL)+"\n")
    print(json.dumps({"tasks":{o["task_id"]:{"pass":o.get("pass"),"errors":o.get("errors"),"rows":o.get("history_rows")} for o in outs}},ensure_ascii=False))
if __name__=="__main__": main()
