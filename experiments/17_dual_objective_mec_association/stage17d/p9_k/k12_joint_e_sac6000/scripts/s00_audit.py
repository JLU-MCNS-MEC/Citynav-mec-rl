#!/usr/bin/env python3
"""Stage0 audit for K12-Joint-E-SAC-Hybrid-6000 continuation.
Verifies source Ep4000 checkpoint full state, source run completeness, prefix metrics,
and configuration diff vs original K12-Joint-E SAC-Hybrid. Read-only on source."""
from __future__ import annotations
import copy, json, math, shutil, sys, time
from pathlib import Path
import numpy as np, torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE)); import j_common as jc
import j_train as jt, j_nets as jn, j_buffers as jb

AUD=ROOT/"audit"; AUD.mkdir(exist_ok=True)
CFG=jc.CONFIG; TASK=CFG["algorithms"]["sac_hybrid"]
SRC=TASK["source_checkpoint"]; SRC_RUN=Path(SRC).parent
ORIG_CFG_PATH=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/configs/config.json")

def metrics_from_rows(rows):
    n=len(rows)
    rew=np.array([float(r["episode_reward"]) for r in rows],float)
    succ=np.array([1.0 if r.get("success") else 0.0 for r in rows])
    lats=[float(r["avg_single_step_latency_ms"]) for r in rows if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    L=float(np.mean(lats)) if lats else None
    sr=float(np.mean(succ))
    return {"n":n,"reward_mean":float(np.mean(rew)),"sr":sr,"success_single_step_latency_ms":L,
            "cumulative_latency_ms_mean":float(np.mean([float(r["cumulative_latency_ms"]) for r in rows])),
            "sle_train":(sr*(1-0.9*L/400.0)) if L is not None else 0.0}

def main():
    t0=time.time(); checks={}
    # 1 source files & hashes
    src_info={"source_checkpoint":SRC,"exists":Path(SRC).exists()}
    for p in [SRC, str(SRC_RUN/"last.pt"), TASK["source_history"], str(SRC_RUN/"effective_config.json"), str(SRC_RUN/"DONE")]:
        pp=Path(p)
        src_info[pp.name]={"path":str(pp),"exists":pp.exists(),"size":pp.stat().st_size if pp.exists() else None,
                           "sha256":jc.sha256_file(pp) if pp.exists() else None}
    src_info["stage_4000_sha_matches_config"]=(src_info["stage_4000.pt"]["sha256"]==TASK["source_checkpoint_sha256"])
    src_info["source_history_sha_matches_config"]=(src_info["history.jsonl"]["sha256"]==TASK["source_history_sha256"])
    checks["source_files_and_shas"]=bool(src_info["exists"] and src_info["stage_4000_sha_matches_config"] and src_info["source_history_sha_matches_config"])
    ck=torch.load(SRC,map_location="cpu",weights_only=False)
    ckl=torch.load(SRC_RUN/"last.pt",map_location="cpu",weights_only=False)
    # 2 checkpoint full state audit
    pol=ck.get("policy") or {}; opt=ck.get("optimizers") or {}; rep=ck.get("replay") or {}
    counters=ck.get("counters") or {}; rs=ck.get("rng_state") or {}; hs=ck.get("hist_sr") or []
    ck_state={
      "schema":ck.get("schema"),"experiment":ck.get("experiment"),"algorithm":ck.get("algorithm"),"variant":ck.get("variant"),
      "task_id":ck.get("task_id"),"episode":int(ck.get("episode",-1)),"global_step":int(ck.get("global_step",-1)),
      "updates":int(ck.get("updates",-1)),"hidden_dims":ck.get("hidden_dims"),"state_dim":ck.get("state_dim"),
      "action_space":ck.get("action_space"),"action_dim":ck.get("action_dim"),"seed":ck.get("seed"),
      "policy_keys":sorted(pol.keys()),"optimizer_keys":sorted(opt.keys()),
      "log_alpha":float(pol["log_alpha"].detach().float().view(-1)[0].item()) if "log_alpha" in pol else None,
      "counters":counters,"replay_size":int(rep.get("size",-1)),"replay_ptr":int(rep.get("ptr",-1)),
      "replay_keys":sorted(rep.keys()),"replay_has_rng":("rng" in rep),"hist_sr_len":len(hs),
      "hist_sr_last5":hs[-5:],"rng_state_keys":sorted(rs.keys()),
      "task_position":ck.get("task_position"),"lr_at_episode":ck.get("lr_at_episode"),
      "metrics_last_present":ck.get("metrics_last") is not None,
      "all_finite":True}
    # tensor finiteness
    finite=True
    for mod in pol.values():
        if isinstance(mod,dict):
            for v in mod.values():
                if torch.is_tensor(v) and not torch.isfinite(v.float()).all(): finite=False
    ck_state["all_finite"]=bool(finite)
    src_ok=(ck_state["schema"]=="k12_joint_e_checkpoint_v1" and ck_state["experiment"]=="K12-Joint-E"
            and ck_state["algorithm"]=="sac_hybrid" and ck_state["episode"]==4000
            and ck_state["global_step"]==258157 and ck_state["updates"]==64040
            and all(k in pol for k in ("ac","q1","q2","q1t","q2t","log_alpha"))
            and all(k in opt for k in ("opt_q","opt_pi","opt_alpha"))
            and ck_state["replay_size"]==50000 and ck_state["replay_ptr"]==8157
            and ck_state["hist_sr_len"]==100 and all(k in rs for k in ("rng","torch","cuda","numpy","python"))
            and finite and ck_state["task_position"] and int(ck_state["task_position"].get("last_episode",-1))==4000
            and int(ck_state["task_position"].get("next_episode",-1))==4001)
    checks["source_checkpoint_complete_full_state"]=bool(src_ok)
    # 3 stage_4000 vs last.pt identical state
    diffs=[]
    for k in ("episode","global_step","updates","exit","algorithm","experiment","task_id","hidden_dims","state_dim","action_space","action_dim","counters","hist_sr","rng_state","replay","policy","optimizers","task_position","lr_at_episode"):
        a=ck.get(k); b=ckl.get(k)
        def eq(x,y):
            if isinstance(x,dict) and isinstance(y,dict):
                if set(x.keys())!=set(y.keys()): return False
                return all(eq(x[kk],y[kk]) for kk in x)
            if isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):
                return len(x)==len(y) and all(eq(xx,yy) for xx,yy in zip(x,y))
            if torch.is_tensor(x) and torch.is_tensor(y): return x.shape==y.shape and torch.equal(x,y)
            if isinstance(x,np.ndarray) and isinstance(y,np.ndarray): return x.shape==y.shape and np.array_equal(x,y)
            return x==y
        if not eq(a,b): diffs.append(k)
    checks["stage4000_equals_last_pt_state"]= (len(diffs)==0)
    # 4 strict load simulation on CPU
    dev=torch.device("cpu")
    ag=jt.make_agents("sac_hybrid",dev,TASK)
    jn.load_policy_state_dicts(ag,pol)
    for k,sd in opt.items():
        if k in ag and isinstance(ag[k],torch.optim.Optimizer): ag[k].load_state_dict(copy.deepcopy(sd))
    replay=jb.JointReplay(159,10,int(TASK["replay_cap"]),42); replay.load_state_dict(rep)
    load_report={"log_alpha_match":(abs(float(ag["log_alpha"].detach().item())-ck_state["log_alpha"])<1e-12),
                 "optimizer_states":{"opt_q":len(ag["opt_q"].state),"opt_pi":len(ag["opt_pi"].state),"opt_alpha":len(ag["opt_alpha"].state)},
                 "replay_size":int(replay.size),"replay_ptr":int(replay.ptr),
                 "target_q1_max_diff":float(max((p.detach()-q.detach()).abs().max().item() for p,q in zip(ag["q1t"].parameters(),ag["q1"].parameters()))),
                 "critic_updates_loaded":int(ag.get("critic_updates",0)),"actor_updates_loaded":int(ag.get("actor_updates",0)),"target_updates_loaded":int(ag.get("target_updates",0)),
                 "lr_after_load":jt.read_opt_lrs(ag,"sac_hybrid"),"lr_at_ep4001_scheduled":None}
    jt.set_lr_by_role(ag,"sac_hybrid",TASK,4001); load_report["lr_at_ep4001_scheduled"]=jt.read_opt_lrs(ag,"sac_hybrid")
    checks["strict_load_cpu_policy_opt_replay"]=bool(load_report["log_alpha_match"] and replay.size==50000 and replay.ptr==8157 and all(load_report["optimizer_states"].values()))
    # 5 history metrics
    hist_path=Path(TASK["source_history"]); rows=jc.read_jsonl(hist_path)
    hist_eps=[int(r["episode"]) for r in rows]
    hist_ok=(len(rows)==4000 and hist_eps==list(range(1,4001)) and all(int(r.get("seed",42))==42 for r in rows))
    last500=metrics_from_rows([r for r in rows if 3501<=int(r["episode"])<=4000])
    last1000=metrics_from_rows([r for r in rows if 3001<=int(r["episode"])<=4000])
    last100=metrics_from_rows([r for r in rows if 3901<=int(r["episode"])<=4000])
    ref_report=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/reports/SAC_HYBRID_REPORT.md")
    checks["source_history_4000_unique_1_to_4000"]=bool(hist_ok)
    # mapping continuity
    mapping=jc.load_mapping()
    m4001=mapping.get(4001) if isinstance(mapping,dict) else None
    if m4001 is None and isinstance(mapping,list): m4001=mapping[4000]
    checks["mapping_has_ep4001_to_6000"]=bool(isinstance(mapping,(dict,list)) and len(mapping)>=6000)
    # 6 config diff original E vs new
    oc=json.load(open(ORIG_CFG_PATH)); oa=oc["algorithms"]["sac_hybrid"]; na=TASK
    ignored={"route","mode","task_name","run_dir","episodes","start_episode","end_episode","new_episodes_target","checkpoints","origin","source_checkpoint","source_checkpoint_sha256","source_history","source_history_sha256","source_effective_config","source_experiment","source_task_id","source_episode","source_global_step","source_updates","checkpoint_sources","id","baseline_comparison"}
    param_keys=[k for k in sorted(set(oa)|set(na)) if k not in ignored]
    param_diffs={k:{"original_E":oa.get(k),"new":na.get(k)} for k in param_keys if oa.get(k)!=na.get(k)}
    termination_diffs={k:{"original_E":oa.get(k),"new":na.get(k)} for k in ("route","mode","episodes","start_episode","end_episode","new_episodes_target","checkpoints","task_name") if oa.get(k)!=na.get(k)}
    cfg_diff={"source_config":str(ORIG_CFG_PATH),"new_config":str(ROOT/"configs/config.json"),
              "algorithm":"sac_hybrid","termination_and_identity_changes":termination_diffs,
              "algorithm_hyperparameter_diffs":param_diffs,
              "restricted_params_audited":param_keys,
              "unchanged_hyperparameters":{k:oa.get(k) for k in param_keys if oa.get(k)==na.get(k)},
              "verdict":"only termination episode/start/checkpoint-list/identity metadata changed" if not param_diffs else "UNEXPECTED PARAM DIFF"}
    checks["config_diff_only_termination_changed"]=bool(len(param_diffs)==0 and na["start_episode"]==4000 and na["end_episode"]==6000 and na["episodes"]==6000 and na["new_episodes_target"]==2000)
    # orig effective config
    oe=json.load(open(SRC_RUN/"effective_config.json"))
    src_info["source_effective_config_summary"]={k:oe.get(k) for k in ("algorithm","experiment","route","episode_start","episode_end","seed","hidden_dims","lr_start","lr_end","alpha_lr","sac_alpha_min","sac_alpha_max","sac_eta","sac_auto_alpha","batch_size","warmup","update_every","replay_cap","gamma","tau")}
    all_ok=all(checks.values())
    audit={"time":jc.now_bjt(),"experiment":jc.EXP,"source_experiment":"K12-Joint-E","source_task":"K12-Joint-E-SAC-Hybrid",
           "checks":checks,"all_checks_passed":all_ok,"source_checkpoint_state":ck_state,
           "stage4000_lastpt_diffs":diffs,"strict_load_cpu_report":load_report,
           "source_history":{"rows":len(rows),"first_episode":hist_eps[0] if hist_eps else None,"last_episode":hist_eps[-1] if hist_eps else None,
                             "sha256":src_info["history.jsonl"]["sha256"],"seed_all_42":all(int(r.get("seed",42))==42 for r in rows),
                             "last100":last100,"last500_3501_4000":last500,"last1000_3001_4000":last1000,
                             "reference_report_path":str(ref_report),"reference_report_exists":ref_report.exists()},
           "source_checkpoint_manifest":src_info,
           "config_diff":cfg_diff,
           "continuation_plan":{"start_episode":4001,"end_episode":6000,"new_episodes":2000,"seed":42,
                                "prefix_history":"Ep1-4000 byte-identical read-only copy","checkpoint_outputs":["stage_4500.pt","stage_5000.pt","stage_5500.pt","stage_6000.pt","last.pt"],
                                "preserved_original_checkpoints":["stage_3500.pt","stage_4000.pt"]},
           "scope_guarantees":{"new_algorithm":False,"reward_change":False,"env_change":False,"hyperparameter_change":False,
                               "retrain_ppo_ddpg_td3":False,"val_unseen_or_test":False,"fixed_resource_ablation":False,
                               "source_run_modified":False,"existing_E_results_untouched":True}}
    jc.write_json_atomic(AUD/"resume_audit.json",audit)
    jc.write_json_atomic(AUD/"source_checkpoint_manifest.json",src_info)
    jc.write_json_atomic(AUD/"config_diff.json",cfg_diff)
    # markdown
    L=["# K12-Joint-E-SAC-Hybrid-6000 Stage0 Resume Audit","",f"- Time: {audit['time']}",f"- All checks passed: **{all_ok}**",""]
    L+=["## Checks",""]+[f"- {'PASS' if v else 'FAIL'} `{k}`" for k,v in checks.items()]+[""]
    L+=["## Source checkpoint (K12-Joint-E-SAC-Hybrid Ep4000)","",
        f"- Path: `{SRC}`",f"- SHA256: `{src_info['stage_4000.pt']['sha256']}`",f"- Size: {src_info['stage_4000.pt']['size']} bytes",
        f"- Schema: `{ck_state['schema']}`; experiment `{ck_state['experiment']}`; algorithm `{ck_state['algorithm']}`",
        f"- Episode {ck_state['episode']}; global_step {ck_state['global_step']}; updates {ck_state['updates']}; hidden {ck_state['hidden_dims']}",
        f"- Policy keys: `{','.join(ck_state['policy_keys'])}`",f"- Optimizer keys: `{','.join(ck_state['optimizer_keys'])}`",
        f"- log_alpha={ck_state['log_alpha']:.10f} (alpha={math.exp(ck_state['log_alpha']):.8f})",
        f"- Replay size={ck_state['replay_size']}, ptr={ck_state['replay_ptr']}, keys={','.join(ck_state['replay_keys'])}",
        f"- hist_sr len={ck_state['hist_sr_len']}; RNG state keys={','.join(ck_state['rng_state_keys'])}",
        f"- stage_4000.pt vs last.pt state diffs: {diffs}",f"- Counters: {counters}","",
        "## Source history metrics (reference)","",
        f"- Ep3501–4000: reward {last500['reward_mean']:.10f}, SR {last500['sr']*100:.4f}%, success single-step latency {last500['success_single_step_latency_ms']:.6f} ms, SLE_train {last500['sle_train']:.8f}",
        f"- Ep1–4000 unique contiguous: {hist_ok}","",
        "## Config diff (original K12-Joint-E SAC-Hybrid vs new)","",
        f"- Verdict: **{cfg_diff['verdict']}**",
        f"- Termination/identity changes: `{json.dumps(termination_diffs,ensure_ascii=False)}`",
        f"- Algorithm hyperparameter diffs: `{json.dumps(param_diffs,ensure_ascii=False)}`","",
        "## Continuation plan","",
        f"- Train Episodes 4001–6000 (+2000) from full state; start_episode=4000; prefix Ep1–4000 copied byte-identical",
        "- Checkpoints: existing 3500/4000 preserved; new 4500/5000/5500/6000 + last.pt",
        "- No reward/env/network/hyperparameter change; no retraining of PPO/DDPG/TD3; no Val-Unseen/Test."]
    jc.write_text_atomic(AUD/"resume_audit.md","\n".join(L)+"\n")
    print(json.dumps({"ok":all_ok,"checks":checks,"last500":last500,"diffs":diffs},ensure_ascii=False,indent=2))
    return 0 if all_ok else 1

if __name__=="__main__": sys.exit(main())
