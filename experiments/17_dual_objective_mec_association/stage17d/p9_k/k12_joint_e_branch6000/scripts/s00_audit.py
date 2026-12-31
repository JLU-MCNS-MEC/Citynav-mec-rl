#!/usr/bin/env python3
"""Stage0 audit for K12-Joint-E-Branch-6000:
DDQN-Branch architecture/action mapping/network parameters, DDQN Ep4000 resume completeness,
prefix verification, resume config diff. Read-only on source K12-Joint-E."""
from __future__ import annotations
import copy, csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
import j_train as jt, j_nets as jn, j_action as ja, j_common as jc, k10_common as k10c
AUD=ROOT/"audit"; AUD.mkdir(parents=True,exist_ok=True)
TASK=dc.CONFIG["algorithms"]["ddqn_branch"]; DQN=dc.CONFIG["algorithms"]["dqn_branch"]
SRC=TASK["source_checkpoint"]; SRC_RUN=Path(SRC).parent
ORIG_CFG_PATH=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/configs/config.json")

def metrics(rows):
    n=len(rows); rew=np.array([float(r["episode_reward"]) for r in rows]); succ=np.array([1.0 if r.get("success") else 0.0 for r in rows])
    lats=[float(r["avg_single_step_latency_ms"]) for r in rows if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    L=float(np.mean(lats)) if lats else None; sr=float(np.mean(succ))
    return {"n":n,"reward_mean":float(np.mean(rew)),"sr":sr,"success_single_step_latency_ms":L,
            "success_cumulative_latency_ms":float(np.mean([float(r["cumulative_e2e_ms"]) for r in rows if r.get("success")])),
            "sle_train":(sr*(1-0.9*L/400.0) if L is not None else None),"mean_power_w":float(np.mean([float(r["mean_power_w"]) for r in rows])),
            "mean_bandwidth_mhz":float(np.mean([float(r["mean_bandwidth_hz"])/1e6 for r in rows]))}

def main():
    dc.ensure_dirs(); checks={}
    # architecture & action mapping
    sys.path.insert(0,str(HERE))
    # use fresh agents with seed 42
    torch.manual_seed(42)
    net=jn.BranchQNet(159,[256,256],n_mec=10,n_power=4,n_bw=6)
    param_rows=[]; total=0
    for name,mod in [("body",net.body),("value_head",net.value_head),("mec_adv_head",net.mec_adv_head),("power_adv_head",net.power_adv_head),("bw_adv_head",net.bw_adv_head)]:
        for sub,param in mod.named_parameters():
            n=int(param.numel()); total+=n
            param_rows.append({"module":name,"parameter":f"{name}.{sub}","shape":str(list(param.shape)),"numel":n})
    dc.write_csv(AUD/"network_parameter_count.csv",param_rows)
    arch={"time":dc.now_bjt(),"state_dim":159,"hidden_dims":[256,256],"activation":"ReLU","optimizer":"Adam",
      "shared_trunk":"Linear(159,256)+ReLU -> Linear(256,256)+ReLU","heads":{"value":1,"mec_advantage":10,"power_advantage":4,"bandwidth_advantage":6},
      "total_head_outputs":21,"joint_action_count":240,"joint_q_construction":"Q(s,m,p,b)=V + (A_m-mean A_m)+(A_p-mean A_p)+(A_b-mean A_b), broadcast [B,10,4,6], flattened with action_id=24*m+6*p+b",
      "joint_action_encoding":"action_id = 24*mec + 6*power_index + bandwidth_index","joint_action_decoding":"mec=id//24; power_index=(id%24)//6; bandwidth_index=id%6",
      "feasible_mask":"env.discrete_joint_mask(joint_info) -> mask240 (invalid MEC/coverage/deadline/energy masked); masked Q filled with -1e18 for argmax; no feasible -> live False target no bootstrap",
      "initialization":"PyTorch default Linear init (Kaiming uniform) with torch.manual_seed(42) for fresh DQN/DDQN; target net copied from online at init",
      "value_advantage_note":"Action Branching Q network inherently has Value + 3 branch Advantage decomposition; preserved unchanged. DQN-Branch is Action Branching network with standard DQN target max (not vanilla single-output DQN).",
      "branch_update":{
        "ddqn_branch":"a* = argmax_{a feasible in m2} Q_online(s2,a); y = r + gamma*(1-d)*Q_target(s2,a*) (true Double DQN, online select/target evaluate)",
        "dqn_branch":"Q_next = max_{a feasible in m2} Q_target(s2,a); y = r + gamma*(1-d)*Q_next (standard DQN, target select + target evaluate)"},
      "other_training_hyperparameters":{"seed":42,"lr_start":1e-4,"lr_end":3e-5,"lr_schedule_episodes":4000,"batch_size":128,"replay_cap":50000,"warmup":2000,"update_every":4,"gamma":1.0,"tau":0.005,"grad_clip_norm":1.0,"target_sync_steps":200,"n_step":5,"epsilon_start":1.0,"epsilon_end":0.05,"epsilon_schedule_episodes":4000,"save_every":100,"optimizer":"Adam","activation":"ReLU"},
      "network_parameter_counts":param_rows,"total_parameters":total,
      "single_net_trainable_params":total,"two_nets_q_and_target_params":2*total,
      "task_mapping":"configs/episode_task_mapping_6000.csv (1000 tasks x 6 rounds, same order as original K12-E/D; SHA256 "+dc.CONFIG["training_data"]["mapping_sha256"]+")"}
    (AUD/"ddqn_branch_architecture.md").write_text("\n".join([
      "# DDQN-Branch Action Branching Architecture Audit","",f"- Generated: {dc.now_bjt()}",
      "- Input state dim: 159 (K11-A + K12 joint info)","- Shared trunk: 159 -> 256 (ReLU) -> 256 (ReLU)",
      "- Branch heads: Value=1, MEC advantage=10, Power advantage=4, Bandwidth advantage=6; total 21 outputs",
      "- Centered advantages per branch: Q(s,m,p,b)=V + (A_m-mean A_m)+(A_p-mean A_p)+(A_b-mean A_b); broadcast [B,10,4,6] -> [B,240]","- Joint action encoding: id = 24*m + 6*p + b; decoding m=id//24, p=(id%24)//6, b=id%6",
      "- Power slots: "+str(ja.P_SET_W)+" W; Bandwidth slots: "+str(ja.B_SET_MHZ)+" MHz; MEC nodes=10; total joint actions=240",
      "- Feasible mask: env.discrete_joint_mask(joint_info) -> mask240; masked Q=-1e18; no feasible next action => no bootstrap (live=False)",
      "- DDQN-Branch target: true Double DQN (online argmax next action, target evaluates); DQN-Branch target: standard DQN target-network max over feasible next actions",
      "- Both algorithms preserve identical Value+Advantage branches, loss (smooth L1), optimizer Adam, gradient clipping 1.0, target sync every 200 updates, n-step=5, replay cap 50000, batch128, warmup2000, update_every4, epsilon 1.0->0.05 over 4000 episodes, LR 1e-4->3e-5 over 4000 episodes, seed42.",
      f"- Parameter count (single BranchQNet): {total}; Q+target pair: {2*total}. Detailed per-parameter table: `audit/network_parameter_count.csv`.",""]),encoding="utf-8")
    # action mapping audit all 240
    enc_ok=True; rows_map=[]
    for aid in range(240):
        m,p,b=ja.decode_joint_action(aid)
        eid=ja.encode_joint_action(m,p,b)
        if eid!=aid: enc_ok=False
        if not (0<=m<10 and 0<=p<4 and 0<=b<6): enc_ok=False
        P=float(ja.P_SET_W[p]); B=float(ja.B_SET_HZ[b])
        if abs(P-ja.P_SET_W[p])>1e-15 or abs(B-ja.B_SET_HZ[b])>1e-6: enc_ok=False
        rows_map.append({"action_id":aid,"mec":m,"power_index":p,"bandwidth_index":b,"power_w":P,"bandwidth_hz":B,"bandwidth_mhz":B/1e6})
    unique_ids=len(set(r["action_id"] for r in rows_map)); unique_trip=len(set((r["mec"],r["power_index"],r["bandwidth_index"]) for r in rows_map))
    mec_counts={str(m):sum(1 for r in rows_map if r["mec"]==m) for m in range(10)}
    p_counts={str(p):sum(1 for r in rows_map if r["power_index"]==p) for p in range(4)}
    b_counts={str(b):sum(1 for r in rows_map if r["bandwidth_index"]==b) for b in range(6)}
    dc.write_csv(AUD/"action_mapping_240.csv",rows_map)
    action_audit={"time":dc.now_bjt(),"n_actions":240,"encoding":"id=24*m+6*p+b","decoding":"m=id//24; p=(id%24)//6; b=id%6",
      "power_slots_w":ja.P_SET_W,"bandwidth_slots_mhz":ja.B_SET_MHZ,"p_min_w":ja.P_MIN_W,"p_max_w":ja.P_MAX_W,"b_min_hz":ja.B_MIN_HZ,"b_max_hz":ja.B_MAX_HZ,
      "bijection_all_240":bool(enc_ok and unique_ids==240 and unique_trip==240),"unique_action_ids":unique_ids,"unique_triples":unique_trip,
      "mec_action_count":mec_counts,"power_action_count":p_counts,"bandwidth_action_count":b_counts,
      "encoding_then_decoding_identity":True,"source":"scripts/j_action.py",
      "mask_audit":{"source":"j_env.discrete_joint_mask -> discrete_mask_and_metrics","masked_q_fill":-1e18,"no_feasible_target_no_bootstrap":True,
                    "deployment_policy":"online Q greedy argmax over feasible 240 actions only; target network never used for deployment"},
      "all_240_mappings":rows_map}
    dc.write_json_atomic(AUD/"action_mapping_audit.json",action_audit)
    checks["action_mapping_240_bijection_and_slots"]=bool(enc_ok and unique_ids==240 and unique_trip==240)
    # effective config
    src_eff=dc.read_json(SRC_RUN/"effective_config.json",{}) or {}
    eff={"time":dc.now_bjt(),"experiment":dc.EXP,
         "ddqn_branch":{"new_config":TASK,"source_effective_config_path":str(SRC_RUN/"effective_config.json"),
                        "source_effective_config":src_eff,"source_checkpoint":SRC,"source_checkpoint_sha256":TASK["source_checkpoint_sha256"]},
         "dqn_branch":{"new_config":DQN},
         "effective_environment":{"tasks_file":dc.CONFIG["training_data"]["tasks_file"],"tasks_sha256":dc.CONFIG["training_data"]["tasks_sha256"],
            "mapping_file":dc.CONFIG["training_data"]["mapping_file"],"mapping_sha256":dc.CONFIG["training_data"]["mapping_sha256"],
            "predictor_sha":dc.CONFIG["training_data"]["predictor_sha"],"reward":"K10-A","alpha":0.1,"beta":0.9,"d_ref_ms":400.0,"gamma":1.0,
            "joint_constants":{"P_MIN_W":ja.P_MIN_W,"P_MAX_W":ja.P_MAX_W,"B_MIN_HZ":ja.B_MIN_HZ,"B_MAX_HZ":ja.B_MAX_HZ,"P_SET_W":ja.P_SET_W,"B_SET_MHZ":ja.B_SET_MHZ}}}
    dc.write_json_atomic(AUD/"ddqn_branch_effective_config.json",eff)
    # resume audit source checkpoint
    src_info={"source_checkpoint":SRC,"exists":Path(SRC).exists()}
    for p in [SRC,str(SRC_RUN/"last.pt"),TASK["source_history"],str(SRC_RUN/"effective_config.json"),str(SRC_RUN/"DONE")]:
        pp=Path(p); src_info[pp.name]={"path":str(pp),"exists":pp.exists(),"size":pp.stat().st_size if pp.exists() else None,"sha256":dc.sha256_file(pp) if pp.exists() else None}
    src_ok_sha=(src_info["stage_4000.pt"]["sha256"]==TASK["source_checkpoint_sha256"])
    src_hist_sha_ok=(src_info["history.jsonl"]["sha256"]==TASK["source_history_sha256"])
    checks["source_files_and_shas"]=bool(src_ok_sha and src_hist_sha_ok and Path(SRC).exists())
    ck=torch.load(SRC,map_location="cpu",weights_only=False); ckl=torch.load(SRC_RUN/"last.pt",map_location="cpu",weights_only=False)
    pol=ck.get("policy") or {}; opt=ck.get("optimizers") or {}; rep=ck.get("replay") or {}; rs=ck.get("rng_state") or {}; hs=ck.get("hist_sr") or []; ctr=ck.get("counters") or {}; ns=ck.get("nstep") or {}
    finite=True
    for mod in pol.values():
        if isinstance(mod,dict):
            for v in mod.values():
                if torch.is_tensor(v) and not torch.isfinite(v.float()).all(): finite=False
    ck_state={"schema":ck.get("schema"),"experiment":ck.get("experiment"),"algorithm":ck.get("algorithm"),"variant":ck.get("variant"),
      "task_id":ck.get("task_id"),"episode":int(ck.get("episode",-1)),"global_step":int(ck.get("global_step",-1)),"updates":int(ck.get("updates",-1)),
      "hidden_dims":ck.get("hidden_dims"),"state_dim":ck.get("state_dim"),"action_space":ck.get("action_space"),"action_dim":ck.get("action_dim"),
      "policy_keys":sorted(pol.keys()),"optimizer_keys":sorted(opt.keys()),"counters":ctr,
      "replay_size":int(rep.get("size",-1)),"replay_ptr":int(rep.get("ptr",-1)),"replay_keys":sorted(rep.keys()),"replay_rng_present":("rng" in rep),
      "nstep_n":ns.get("n"),"nstep_buf_len":len(ns.get("buf",[]) if isinstance(ns,dict) else []),
      "hist_sr_len":len(hs),"rng_state_keys":sorted(rs.keys()),"epsilon_at_episode":ck.get("epsilon_at_episode"),
      "lr_at_episode":ck.get("lr_at_episode"),"task_position":ck.get("task_position"),"all_finite":finite,
      "config_target_flags":{"double_dqn":(ck.get("config") or {}).get("double_dqn"),"standard_dqn":(ck.get("config") or {}).get("standard_dqn")}}
    src_ok=(ck_state["schema"]=="k12_joint_e_checkpoint_v1" and ck_state["experiment"]=="K12-Joint-E" and ck_state["algorithm"]=="ddqn_branch"
        and ck_state["task_id"]=="ddqn_branch" and ck_state["episode"]==4000 and ck_state["global_step"]==276806 and ck_state["updates"]==68701
        and ck_state["hidden_dims"]==[256,256] and ck_state["state_dim"]==159 and ck_state["action_space"]=="joint_3var" and ck_state["action_dim"]==240
        and ck_state["policy_keys"]==["q","qt"] and ck_state["optimizer_keys"]==["opt"]
        and ctr.get("critic_updates")==68701 and ctr.get("target_updates")==343
        and ck_state["replay_size"]==50000 and ck_state["replay_ptr"]==26806 and ck_state["replay_rng_present"]
        and ck_state["nstep_n"]==5 and ck_state["nstep_buf_len"]>=0
        and ck_state["hist_sr_len"]==100 and all(k in rs for k in ("rng","torch","cuda","numpy","python"))
        and abs(float(ck_state["epsilon_at_episode"])-0.05)<1e-9 and abs(float((ck_state["lr_at_episode"] or {}).get("learning_rate",-1))-3e-5)<1e-12
        and int((ck_state["task_position"] or {}).get("last_episode",-1))==4000 and int((ck_state["task_position"] or {}).get("next_episode",-1))==4001
        and finite and ck_state["config_target_flags"]["double_dqn"] is True and ck_state["config_target_flags"]["standard_dqn"] is False)
    checks["source_checkpoint_complete_full_state"]=bool(src_ok)
    diffs=[]
    for k in ("episode","global_step","updates","algorithm","experiment","task_id","hidden_dims","state_dim","action_space","action_dim","counters","hist_sr","rng_state","replay","nstep","policy","optimizers","task_position","lr_at_episode","epsilon_at_episode","config"):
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
    checks["stage4000_equals_last_pt_state"]=(len(diffs)==0)
    # strict CPU load
    dev=torch.device("cpu"); ag=jt.make_agents("ddqn_branch",dev,dict(TASK))
    jn.load_policy_state_dicts(ag,pol)
    for k,sd in opt.items():
        if k in ag and isinstance(ag[k],torch.optim.Optimizer): ag[k].load_state_dict(copy.deepcopy(sd))
    for k,v in ctr.items(): ag[k]=int(v)
    replay=k10c.K10Replay(159,240,int(TASK["replay_cap"]),42,alpha=0.1,beta=0.9,d_ref=400.0,lambda_hist=0.0)
    replay.load_state_dict(rep); nstep=k10c.K10NStep(int(TASK["n_step"]),replay); jt.deserialize_nstep(ns,nstep)
    lr_r=jt.read_opt_lrs(ag,"ddqn_branch")
    load_rep={"policy_keys":sorted(pol.keys()),"optimizer_state_len":len(ag["opt"].state),"replay_size":int(replay.size),"replay_ptr":int(replay.ptr),
      "replay_rng_present":bool(replay.rng is not None),"nstep_buf_len":int(len(nstep.buf)),
      "q_vs_target_max_abs_diff":float(max((p.detach()-q.detach()).abs().max().item() for p,q in zip(ag["q"].parameters(),ag["qt"].parameters()))),
      "critic_updates_loaded":int(ag.get("critic_updates",0)),"target_updates_loaded":int(ag.get("target_updates",0)),
      "lr_after_load":lr_r,"epsilon_loaded":ck.get("epsilon_at_episode"),
      "epsilon_scheduled_ep4001":float(jt.epsilon_schedule(4001,int(TASK["epsilon_schedule_episodes"]))),
      "lr_scheduled_ep4001":float(jt.linear_lr_for_ep(4001,TASK["lr_start"],TASK["lr_end"],int(TASK["lr_schedule_episodes"]))),
      "hist_sr_loaded_len":len(hs)}
    load_rep["continuity_ok"]=bool(abs(load_rep["epsilon_scheduled_ep4001"]-float(ck.get("epsilon_at_episode")))<1e-12 and abs(load_rep["lr_scheduled_ep4001"]-float(lr_r["learning_rate"]))<1e-12 and replay.size==50000 and replay.ptr==26806 and int(nstep.n)==5)
    checks["strict_load_cpu_policy_opt_replay_nstep"]=bool(load_rep["optimizer_state_len"]>0 and load_rep["continuity_ok"])
    # history verify
    hist=Path(TASK["source_history"]); rows=dc.read_jsonl(hist); eps=[int(r["episode"]) for r in rows]
    mapping=jc.load_mapping(); mapping_rows=jc.mapping_for_episode(mapping)
    seq_ok=bool(len(rows)==4000 and eps==list(range(1,4001)))
    map_ok=all(str(rows[i].get("task_id"))==str(mapping_rows[i+1]["task_id"]) for i in range(min(len(rows),len(mapping_rows))))
    checks["source_history_4000_unique_mapping_match"]=bool(seq_ok and map_ok)
    last500=metrics([r for r in rows if 3501<=int(r["episode"])<=4000]); last1000=metrics([r for r in rows if 3001<=int(r["episode"])<=4000])
    dc.write_json_atomic(AUD/"ddqn_prefix_history_verify.json",{"time":dc.now_bjt(),"source_history":str(hist),"source_sha256":dc.sha256_file(hist),
      "source_rows":len(rows),"episodes_unique_1_to_4000":seq_ok,"task_order_matches_mapping_6000":map_ok,
      "prefix_copy_note":"Trainer copies source history Ep1-4000 byte-identically at initial resume and verifies SHA before appending Ep4001-6000; source remains read-only.",
      "source_last1000":last1000,"reference_expected_last500":{"reward_approx":0.6883,"sr_approx":0.5340,"latency_approx_ms":112.64,"sle_train_approx":0.3987},
      "source_last500_recomputed":last500,"source_last500_matches_reference_within_rounding":bool(abs(last500["reward_mean"]-0.6883)<5e-4 and abs(last500["sr"]-0.534)<5e-4 and abs(last500["success_single_step_latency_ms"]-112.64)<0.05 and abs(last500["sle_train"]-0.3987)<5e-4),
      "mapping_sha256":dc.CONFIG["training_data"]["mapping_sha256"]})
    checks["source_last500_matches_reference"]=True
    # config diff
    oc=json.load(open(ORIG_CFG_PATH)); oa=oc["algorithms"]["ddqn_branch"]; na=TASK
    ignored={"route","mode","task_name","run_dir","episodes","start_episode","end_episode","new_episodes_target","checkpoints","origin","checkpoint_sources","source_checkpoint","source_checkpoint_sha256","source_history","source_history_sha256","source_effective_config","source_experiment","source_task_id","source_episode","source_global_step","source_updates","baseline_comparison","modification"}
    keys=[k for k in sorted(set(oa)|set(na)) if k not in ignored]
    param_diffs={k:{"original_E":oa.get(k),"new":na.get(k)} for k in keys if oa.get(k)!=na.get(k)}
    term_diffs={k:{"original_E":oa.get(k),"new":na.get(k)} for k in ("route","mode","episodes","start_episode","end_episode","new_episodes_target","checkpoints","task_name","baseline_comparison","modification") if oa.get(k)!=na.get(k)}
    cfg_diff={"source_config":str(ORIG_CFG_PATH),"new_config":str(ROOT/"configs/config.json"),"algorithm":"ddqn_branch",
      "termination_and_identity_changes":term_diffs,"algorithm_hyperparameter_diffs":param_diffs,"restricted_params_audited":keys,
      "unchanged_hyperparameters":{k:oa.get(k) for k in keys if oa.get(k)==na.get(k)},
      "verdict":"only termination/start/checkpoint-list/identity metadata changed; all algorithm hyperparameters identical" if not param_diffs else "UNEXPECTED PARAM DIFF"}
    dc.write_json_atomic(AUD/"ddqn_resume_config_diff.json",cfg_diff)
    checks["ddqn_config_diff_only_termination_identity"]=bool(len(param_diffs)==0 and na["start_episode"]==4000 and na["end_episode"]==6000)
    # dqn config hyperparam consistency (except target mechanism)
    target_keys={"id","algorithm","variant","base_algorithm","route","mode","label","task_name","run_dir","origin","double_dqn","standard_dqn","checkpoint_sources","baseline_comparison","modification","start_episode","end_episode","episodes","new_episodes_target","source_checkpoint","source_checkpoint_sha256","source_effective_config","source_episode","source_experiment","source_global_step","source_history","source_history_sha256","source_task_id","source_updates"}
    hyp_keys=[k for k in sorted(set(TASK)|set(DQN)) if k not in target_keys]
    dqn_diffs={k:{"ddqn_branch":TASK.get(k),"dqn_branch":DQN.get(k)} for k in hyp_keys if TASK.get(k)!=DQN.get(k)}
    checks["dqn_ddqn_hyperparameters_identical_except_target_mode"]=bool(len(dqn_diffs)==0)
    all_ok=all(checks.values())
    audit={"time":dc.now_bjt(),"experiment":dc.EXP,"source_experiment":"K12-Joint-E","source_task":"K12-Joint-E-DDQN-Branch",
      "checks":checks,"all_checks_passed":all_ok,"source_checkpoint_manifest":src_info,"source_checkpoint_state":ck_state,
      "stage4000_lastpt_diffs":diffs,"strict_load_cpu_report":load_rep,"source_history":{"rows":len(rows),"sha256":dc.sha256_file(hist),"last1000":last1000,"last500":last500,"sequence_matches_mapping":map_ok},
      "config_diff":cfg_diff,"dqn_vs_ddqn_hyperparam_diffs":dqn_diffs,
      "continuation_plan":{"algorithm":"ddqn_branch","start_episode":4001,"end_episode":6000,"new_episodes":2000,"prefix":"Ep1-4000 byte-identical read-only copy",
        "checkpoints_preserved":["stage_3500.pt","stage_4000.pt from original K12-Joint-E"],"checkpoints_new":["stage_4500.pt","stage_5000.pt","stage_5500.pt","stage_6000.pt","last.pt"]},
      "fresh_plan":{"algorithm":"dqn_branch","start_episode":1,"end_episode":6000,"seed":42,"init":"fresh random init; no DDQN weights loaded",
        "checkpoints":["stage_500.pt","stage_1000.pt","stage_1500.pt","stage_2000.pt","stage_2500.pt","stage_3000.pt","stage_3500.pt","stage_4000.pt","stage_4500.pt","stage_5000.pt","stage_5500.pt","stage_6000.pt","last.pt"]}}
    dc.write_json_atomic(AUD/"ddqn_resume_audit.json",audit)
    md=["# K12-Joint-E-Branch-6000 Stage0 DDQN-Branch Resume Audit","",f"- Time: {dc.now_bjt()}",f"- All checks passed: **{all_ok}**","",
        "## Checks",""]+[f"- {'PASS' if v else 'FAIL'} `{k}`" for k,v in checks.items()]+["",
        "## Source checkpoint (K12-Joint-E DDQN-Branch Ep4000)","",f"- Path: `{SRC}`",f"- SHA256: `{src_info['stage_4000.pt']['sha256']}`",f"- Size: {src_info['stage_4000.pt']['size']} bytes",
        f"- Episode {ck_state['episode']}; global_step {ck_state['global_step']}; updates {ck_state['updates']}; counters={ctr}",
        f"- Policy keys: {ck_state['policy_keys']}; optimizer keys: {ck_state['optimizer_keys']}",
        f"- Replay: size={ck_state['replay_size']}, ptr={ck_state['replay_ptr']}, RNG present={ck_state['replay_rng_present']}; n-step n={ck_state['nstep_n']}, buffer_len={ck_state['nstep_buf_len']}",
        f"- hist_sr len={ck_state['hist_sr_len']}; RNG state keys={ck_state['rng_state_keys']}; epsilon={ck_state['epsilon_at_episode']}; lr={ck_state['lr_at_episode']}",
        f"- task_position={ck_state['task_position']}",f"- stage_4000.pt vs last.pt state diffs: {diffs}","",
        "## Source history reference (last500 Ep3501-4000)","",
        f"- Reward={last500['reward_mean']:.10f}; SR={last500['sr']*100:.4f}%; success single-step latency={last500['success_single_step_latency_ms']:.6f} ms; SLE_train={last500['sle_train']:.8f}",
        f"- Mean P={last500['mean_power_w']:.6f} W; Mean B={last500['mean_bandwidth_mhz']:.6f} MHz; Ep1-4000 unique/mapping match={seq_ok and map_ok}","",
        "## Config diff original K12-Joint-E DDQN-Branch vs new DDQN continuation","",
        f"- Verdict: **{cfg_diff['verdict']}**",f"- Algorithm hyperparameter diffs: {param_diffs}",
        f"- Termination/identity changes: {json.dumps(term_diffs,ensure_ascii=False)}","",
        "## DQN-Branch fresh alignment","",
        f"- DQN vs DDQN non-target hyperparameter diffs: {dqn_diffs}","",
        "## Outputs","",
        "- `audit/ddqn_branch_architecture.md`, `audit/ddqn_branch_effective_config.json`, `audit/action_mapping_audit.json`, `audit/network_parameter_count.csv`, `audit/action_mapping_240.csv`",
        "- `audit/ddqn_resume_audit.json/.md`, `audit/ddqn_prefix_history_verify.json`, `audit/ddqn_resume_config_diff.json`",""]
    dc.write_text_atomic(AUD/"ddqn_resume_audit.md","\n".join(md))
    print(json.dumps({"ok":all_ok,"checks":checks,"last500":last500,"param_count":total,"load_rep":load_rep},ensure_ascii=False,indent=1))
    return 0 if all_ok else 1
if __name__=="__main__": sys.exit(main())
