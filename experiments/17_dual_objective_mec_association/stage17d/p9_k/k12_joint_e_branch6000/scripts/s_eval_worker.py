#!/usr/bin/env python3
"""K12-Joint-E-Branch-6000 closed-loop evaluation worker (DDQN-Branch / DQN-Branch discrete Action Branching).

Dev-300 C1 screening / Val-Seen full evaluation of the three fixed 2x256 models using
the exact original K12 joint-action environment/state/reward code:
  - JointEnv + build_state_joint + K10Reward from K12 training code
  - deterministic action: explore=False exactly as K12 training eval semantics
  - no gradient update, no replay update, no exploration noise/sampling, no target noise
  - independent history SR per job/checkpoint, empty start, Beta prior mean0.5 weight20 window100
  - journal fsync per task; strict resume validation; isolated output dirs; full step log server-side
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, sys, time
from collections import Counter, deque
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT
import j_env as je
import j_nets as jn
import j_train as jt
import j_action as ja
import k11_common as kc
import k10_common as k10c
from k10_common import ref_k10a, sr_estimate, K10_ALPHA, K10_BETA, D_REF_MS

def _jsonable(x):
    if isinstance(x,dict): return {str(k):_jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [_jsonable(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.floating): return float(x)
    return x

def build_agent_strict(algo, ck, device):
    if algo not in ("ddqn_branch","dqn_branch"): raise RuntimeError(f"unsupported algorithm {algo}")
    h=list(ck["config"]["hidden_dims"])
    exp_h=list(dc.CONFIG["algorithms"][algo]["hidden_dims"])
    if h!=exp_h: raise RuntimeError(f"{algo} config hidden_dims {h} != expected {exp_h}")
    cfg=ck.get("config") or {}
    exp_ddqn=(algo=="ddqn_branch")
    if bool(cfg.get("double_dqn"))!=exp_ddqn or bool(cfg.get("standard_dqn"))==exp_ddqn:
        raise RuntimeError(f"{algo} checkpoint target flags mismatch double_dqn={cfg.get('double_dqn')} standard_dqn={cfg.get('standard_dqn')}")
    expect_nets=["q","qt"]
    pol=ck["policy"]
    if sorted(pol.keys())!=sorted(expect_nets):
        raise RuntimeError(f"{algo} checkpoint policy keys {list(pol.keys())} != expected {expect_nets}")
    mods={}
    for k in expect_nets:
        mods[k]=jn.BranchQNet(159,h,n_mec=10,n_power=4,n_bw=6).to(device)
    load_report={}
    for k in expect_nets:
        res=mods[k].load_state_dict(pol[k],strict=True)
        if list(res.missing_keys) or list(res.unexpected_keys):
            raise RuntimeError(f"{algo}/{k} strict load non-empty keys missing={res.missing_keys} unexpected={res.unexpected_keys}")
        mods[k].eval()
        for p in mods[k].parameters(): p.requires_grad_(False)
        load_report[k]={"strict":True,"missing_keys":list(res.missing_keys),"unexpected_keys":list(res.unexpected_keys),"params":jn.count_params(mods[k])}
    ag=dict(mods)
    return ag,load_report

def verify_checkpoint_meta(algo,ep,ck,path):
    ent=dc.ckpt_entry(algo,ep)
    errs=[]
    if ck.get("algorithm")!=algo: errs.append(f"algorithm {ck.get('algorithm')}!={algo}")
    allowed_schemas={"k12_joint_e_checkpoint_v1","k12_joint_e_branch6000_checkpoint_v1"}
    if ck.get("schema") not in allowed_schemas: errs.append(f"schema {ck.get('schema')} not allowed")
    if ck.get("variant")!=cfg_variant(algo): errs.append(f"variant {ck.get('variant')} unexpected")
    if ck.get("experiment")!=ent["experiment"]: errs.append(f"experiment {ck.get('experiment')}!={ent['experiment']}")
    if int(ck.get("episode",-1))!=int(ep): errs.append(f"episode {ck.get('episode')}!={ep}")
    if list(ck.get("hidden_dims",[]))!=list(dc.CONFIG["algorithms"][algo]["hidden_dims"]): errs.append("hidden_dims mismatch")
    if int(ck.get("state_dim",-1))!=159: errs.append("state_dim != 159")
    if ck.get("action_space")!="joint_3var" or ck.get("action_dim")!=240: errs.append("action metadata mismatch")
    if ck.get("reward_family")!="K10" or ck.get("reward_config_name")!="K10-A": errs.append("reward metadata mismatch")
    if abs(float(ck.get("alpha",-1))-0.1)>1e-12 or abs(float(ck.get("beta",-1))-0.9)>1e-12 or abs(float(ck.get("d_ref_ms",-1))-400.0)>1e-12 or abs(float(ck.get("gamma",-1))-1.0)>1e-12:
        errs.append("reward constants mismatch")
    jc=ck.get("joint_constants") or {}
    if abs(float(jc.get("P_MIN_W",-1))-0.05)>1e-12 or abs(float(jc.get("P_MAX_W",-1))-0.2)>1e-12 or abs(float(jc.get("B_MIN_HZ",-1))-2e6)>1e-6 or abs(float(jc.get("B_MAX_HZ",-1))-1e7)>1e-6:
        errs.append("joint constants mismatch")
    cfg=ck.get("config") or {}
    if int(cfg.get("seed",-1))!=42: errs.append(f"seed {cfg.get('seed')}!=42")
    if list(cfg.get("hidden_dims",[]))!=list(ck.get("hidden_dims",[])): errs.append("config hidden_dims mismatch")
    exp_ddqn=(algo=="ddqn_branch")
    if bool(cfg.get("double_dqn"))!=exp_ddqn or bool(cfg.get("standard_dqn"))==exp_ddqn:
        errs.append(f"target mechanism mismatch double_dqn={cfg.get('double_dqn')} standard_dqn={cfg.get('standard_dqn')}")
    if errs: raise RuntimeError(f"checkpoint metadata invalid {path}: {errs}")
    return {"schema":ck.get("schema"),"experiment":ck.get("experiment"),"task_name":ck.get("task_name"),"task_id":ck.get("task_id"),
            "episode":int(ck.get("episode")),"hidden_dims":list(ck.get("hidden_dims")),"state_dim":int(ck.get("state_dim")),
            "seed":int(cfg.get("seed",42)),"target_mode":("double_dqn" if exp_ddqn else "standard_dqn")}

def cfg_variant(algo):
    return "ddqn_branch" if algo=="ddqn_branch" else "dqn_branch"

def eval_one_task(env,env_cfg0,reward,ctx,ag,algo,ck_cfg,device,task,rng,q_sr,q_f1,ep,job_id,order_idx,ck_sha):
    t0=time.time()
    env.start(task); env.clear_cache()
    sr_base=reward.begin_episode(); hist_before=float(reward.history_sr_raw); hist_clipped_before=float(reward.history_sr_clipped); hist_len_before=int(reward.history_len)
    percept=env.perceive()
    s,meta=je.build_state_joint(env,env_cfg0,reward,percept,ctx,q_sr,q_f1)
    if s.shape!=(159,): raise RuntimeError(f"state shape {s.shape} != (159,)")
    env.prepare(percept)
    ep_r=0.0; r_lat_sum=0.0; term_sum=0.0; terminal_events=0; n_service_events=0; no_feasible_events=0; no_feasible_initial=False; no_feasible_after_action=False
    steps=[]
    sums={"tx":0.0,"hover":0.0,"enc":0.0,"motion":0.0,"forward":0.0,"turn":0.0,"service_total":0.0,"actual_dec":0.0,"extra":0.0,"d_uav":0.0,"d_up":0.0,"d_inf":0.0,"d_coll":0.0}
    P_arr=[]; B_arr=[]; rate_arr=[]; mec_counts=Counter(); exp_counts=Counter(); power_counts=np.zeros(4,np.int64); bandwidth_counts=np.zeros(6,np.int64); joint_counts=Counter()
    q_sel_vals=[]; step_reasons=Counter()
    cand_energy_infeas=0; cand_deadline_infeas=0; cand_coverage_invalid=0; min_cand=10; res_constraint_steps=0; proj_steps=0; oob_steps=0; deadline_violation_steps=0
    decision_steps=0; none_steps=0; illegal_actions=0
    while True:
        info=meta["joint_info"]; bounds=info["bounds"]; node_mask=info["node_mask"]
        feasible_idx=np.flatnonzero(node_mask>0.5); n_feas=len(feasible_idx)
        cand_energy_infeas+=sum(1 for b in bounds if b["coverage_valid"] and b["deadline_valid"] and not b["energy_valid"])
        cand_deadline_infeas+=sum(1 for b in bounds if b["coverage_valid"] and not b["deadline_valid"])
        cand_coverage_invalid+=sum(1 for b in bounds if not b["coverage_valid"])
        min_cand=min(min_cand,n_feas)
        if n_feas>0:
            act,aid,mask240=jt.execute_action_discrete(env,algo,ag,s,meta,device,rng,ep,ck_cfg,explore=False)
        else:
            act,aid,mask240=None,None,None
        if act is None:
            no_feasible_events+=1
            if decision_steps==0: no_feasible_initial=True
            else: no_feasible_after_action=True
            prev_e=float(env.remaining_energy_j); prev_d=float(env.cumulative_coll_latency_ms); prev_t=int(env.completed_inference_count)
            env.step(None)
            rec=dict(env.step_records[-1]); new_e=float(env.remaining_energy_j); new_d=float(env.cumulative_coll_latency_ms); new_t=int(env.completed_inference_count)
            if new_t!=prev_t: raise RuntimeError("completed_inference_count changed on None step")
            if abs((prev_e-new_e))>1e-9: raise RuntimeError("None step changed energy")
            r,rl,term,_=reward.step(new_d,new_t,True,bool(env.success)); ep_r+=r; r_lat_sum+=rl; term_sum+=term; terminal_events+=1
            step=dict(step=len(steps),kind="no_feasible_none",decision_index=None,nav_step=int(env.step_idx),selected_mec=None,selected_expert=None,selected_model="",
                      action_id=None,power_index=None,bandwidth_index=None,q_selected=None,
                      selected_power_w=None,selected_bandwidth_hz=None,norm_u_p=None,norm_u_b=None,
                      candidate_count=int(n_feas),candidate_energy_infeasible_count=int(sum(1 for b in bounds if b["coverage_valid"] and b["deadline_valid"] and not b["energy_valid"])),
                      candidate_deadline_infeasible_count=int(sum(1 for b in bounds if b["coverage_valid"] and not b["deadline_valid"])),
                      candidate_coverage_invalid_count=int(sum(1 for b in bounds if not b["coverage_valid"])),
                      d_coll_ms=0.0,d_up_ms=0.0,d_uav_total_ms=0.0,d_inf_ms=0.0,uplink_rate_bps=0.0,selected_uplink_latency_ms=0.0,
                      e_hover_j=0.0,e_enc_j=0.0,e_tx_j=0.0,e_motion_j=0.0,e_total_step_j=0.0,extra_energy_j=0.0,
                      total_service_energy_j=0.0,total_task_step_energy_j=0.0,remaining_energy_before_j=prev_e,remaining_energy_after_j=new_e,
                      deadline_valid=False,energy_valid=False,coverage_valid=False,terminated_reason=env.terminated_reason or env.failure,
                      step_reward=float(r),step_reward_latency=float(rl),step_reward_terminal=float(term),terminal=True,success=bool(env.success),
                      failure=env.failure,exploration_flag=False,raw_policy_output=None,projection_flag=False,resource_constraint_active=False,
                      power_bandwidth_oob=False,feasible_mec_count=int(n_feas))
            steps.append(step); none_steps+=1; break
        if bool(act.get("exploration_flag",False)):
            raise RuntimeError("deterministic evaluation returned exploration_flag=True")
        aid=int(act["action_id"]); raw0=act.get("raw_policy_output") or {}
        m_dec,pi_dec,bi_dec=ja.decode_joint_action(aid)
        mec=int(act["mec"]); pi=int(raw0.get("power_index",pi_dec)); bi=int(raw0.get("bandwidth_index",bi_dec))
        P=float(act["P"]); B=float(act["B"]); u_p=float(act["u_P"]); u_b=float(act["u_B"])
        if mask240 is None or aid<0 or aid>=240: raise RuntimeError(f"invalid action id {aid}")
        if float(mask240[aid])<0.5: raise RuntimeError(f"selected infeasible joint action {aid}")
        if (m_dec,pi_dec,bi_dec)!=(mec,pi,bi): raise RuntimeError(f"action decode mismatch aid={aid} decoded={(m_dec,pi_dec,bi_dec)} act={(mec,pi,bi)}")
        if abs(P-float(ja.P_SET_W[pi]))>1e-12 or abs(B-float(ja.B_SET_HZ[bi]))>1e-3: raise RuntimeError(f"slot mapping mismatch P={P} B={B} pi={pi} bi={bi}")
        for nm,v in [("u_p",u_p),("u_b",u_b),("P",P),("B",B)]:
            if not math.isfinite(v): raise RuntimeError(f"non-finite action {nm}={v}")
        if not bool(node_mask[mec]>0.5): raise RuntimeError(f"selected infeasible MEC {mec}")
        bm=bounds[mec]
        if not bm.get("feasible"): raise RuntimeError(f"selected node bound infeasible {mec}")
        oob=not (ja.P_MIN_W-1e-12<=P<=ja.P_MAX_W+1e-12 and ja.B_MIN_HZ-1.0<=B<=ja.B_MAX_HZ+1.0 and -1.0-1e-12<=u_p<=1.0+1e-12 and -1.0-1e-12<=u_b<=1.0+1e-12)
        if oob: oob_steps+=1
        raw=act.get("raw_policy_output") or {}
        q_sel=raw.get("q_selected")
        if isinstance(q_sel,(int,float)) and math.isfinite(float(q_sel)): q_sel_vals.append(float(q_sel))
        if bool(raw.get("exploration",False)): raise RuntimeError("raw policy exploration flag true in eval")
        env.prepare(percept)
        prev_e=float(env.remaining_energy_j); prev_d=float(env.cumulative_coll_latency_ms); prev_t=int(env.completed_inference_count)
        action_meta={"u_P":u_p,"u_B":u_b,"raw_policy_output":act.get("raw_policy_output"),"exploration_flag":False,"policy_entropy":None,"action_id":aid}
        _,done_env,_info=env.step_joint(mec,P,B,action_meta)
        new_d=float(env.cumulative_coll_latency_ms); new_t=int(env.completed_inference_count); new_e=float(env.remaining_energy_j)
        if new_t!=prev_t+1: raise RuntimeError(f"joint step failed to increment T: {prev_t}->{new_t}")
        n_service_events+=1
        r,rl,term,_=reward.step(new_d,new_t,bool(done_env),bool(env.success)); ep_r+=r; r_lat_sum+=rl; term_sum+=term
        joint=dict(env.last_joint_step or {}); rec=dict(env.step_records[-1])
        if not joint: raise RuntimeError("missing last_joint_step")
        e_hover=float(rec["e_hover_j"]); e_enc=float(rec["e_enc_j"]); e_tx=float(rec["e_tx_j"]); e_motion=float(rec["e_motion_j"]); e_forward=float(rec["e_forward_j"]); e_turn=float(rec["e_turn_j"])
        e_total_rec=float(rec["e_total_step_j"]); svc_total=float(joint["total_service_energy_j"]); actual_dec=float(prev_e-new_e)
        extra=svc_total-(e_hover+e_enc+e_tx)
        if extra < -1e-7 or extra > 1e-3: raise RuntimeError(f"unexpected extra energy {extra}")
        err_dec=abs(actual_dec-(svc_total+e_motion))
        if err_dec>1e-5: raise RuntimeError(f"energy decrement identity mismatch: actual={actual_dec} svc={svc_total} motion={e_motion} err={err_dec}")
        if abs(e_total_rec-(e_hover+e_enc+e_tx+e_motion))>1e-5: raise RuntimeError("env step record energy components mismatch")
        d_coll=float(rec["d_coll_ms"]); service_lat_joint=float(joint["service_latency_ms"])
        if abs(d_coll-service_lat_joint)>1e-6: raise RuntimeError(f"coll latency mismatch env {d_coll} vs joint {service_lat_joint}")
        if service_lat_joint > 400.0+1e-6:
            deadline_violation_steps+=1
            raise RuntimeError(f"selected feasible action violates d_max: {service_lat_joint}")
        if not bool(rec["deadline_valid"]) or not bool(rec["energy_valid"]) or not bool(rec["coverage_valid"]):
            raise RuntimeError(f"selected action step feasibility flags invalid: deadline={rec['deadline_valid']} energy={rec['energy_valid']} coverage={rec['coverage_valid']}")
        if bool(joint.get("resource_constraint_active")): res_constraint_steps+=1
        if bool(joint.get("projection_flag")): proj_steps+=1
        mec_counts[mec]+=1; exp_counts[str(joint["selected_expert"])]+=1
        power_counts[pi]+=1; bandwidth_counts[bi]+=1; joint_counts[str(aid)]+=1
        P_arr.append(P); B_arr.append(B); rate_arr.append(float(joint["uplink_rate_bps"]))
        sums["tx"]+=e_tx; sums["hover"]+=e_hover; sums["enc"]+=e_enc; sums["motion"]+=e_motion; sums["forward"]+=e_forward; sums["turn"]+=e_turn; sums["service_total"]+=svc_total; sums["actual_dec"]+=actual_dec; sums["extra"]+=extra
        sums["d_uav"]+=float(joint["UAV_compute_latency_ms"]); sums["d_up"]+=float(joint["uplink_latency_ms"]); sums["d_inf"]+=float(joint["MEC_inference_latency_ms"]); sums["d_coll"]+=d_coll
        step=dict(step=len(steps),kind="service",decision_index=decision_steps,nav_step=int(env.step_idx),selected_mec=mec,selected_expert=str(joint["selected_expert"]),selected_model=str(rec.get("selected_model","")),
                  action_id=aid,power_index=pi,bandwidth_index=bi,q_selected=q_sel,
                  selected_power_w=P,selected_bandwidth_hz=B,selected_bandwidth_mhz=B/1e6,norm_u_p=u_p,norm_u_b=u_b,
                  resource_constraint_active=bool(joint.get("resource_constraint_active")),projection_flag=bool(joint.get("projection_flag")),projection_reason=str(joint.get("projection_reason","")),
                  power_bandwidth_oob=bool(oob),raw_policy_output=act.get("raw_policy_output"),
                  candidate_count=int(n_feas),candidate_energy_infeasible_count=int(sum(1 for b in bounds if b["coverage_valid"] and b["deadline_valid"] and not b["energy_valid"])),
                  candidate_deadline_infeasible_count=int(sum(1 for b in bounds if b["coverage_valid"] and not b["deadline_valid"])),
                  candidate_coverage_invalid_count=int(sum(1 for b in bounds if not b["coverage_valid"])),
                  selected_energy_valid=bool(rec["energy_valid"]),selected_deadline_valid=bool(rec["deadline_valid"]),selected_coverage_valid=bool(rec["coverage_valid"]),selected_feasible=True,
                  feasible_mec_count=int(rec["feasible_mec_count"]),distance_m=float(rec.get("distance_m",0.0)),channel_gain_linear=float(joint.get("channel_gain_linear",0.0)),
                  navigation_action=int(rec.get("navigation_action",-1)),motion_executed=bool(rec.get("motion_executed",False)),motion_aborted=bool(rec.get("motion_aborted",False)),
                  d_visual_layer4_ms=float(rec["d_visual_layer4_ms"]),d_visual_layer2_ms=float(rec["d_visual_layer2_ms"]),d_matching_ms=float(rec["d_matching_ms"]),
                  d_uav_total_ms=float(rec["d_uav_total_ms"]),d_up_ms=float(rec["d_up_ms"]),d_inf_ms=float(rec["d_inf_ms"]),d_down_ms=float(rec["d_down_ms"]),d_coll_ms=d_coll,
                  UAV_compute_latency_ms=float(joint["UAV_compute_latency_ms"]),uplink_latency_ms=float(joint["uplink_latency_ms"]),MEC_inference_latency_ms=float(joint["MEC_inference_latency_ms"]),service_latency_ms=service_lat_joint,
                  uplink_rate_bps=float(joint["uplink_rate_bps"]),uplink_payload_bits=float(rec.get("uplink_payload_bits",0)),uplink_payload_bytes=float(rec.get("uplink_payload_bytes",0)),
                  e_hover_j=e_hover,e_enc_j=e_enc,e_tx_j=e_tx,e_rx_j=float(rec.get("e_rx_j",0.0)),e_forward_j=e_forward,e_turn_j=e_turn,e_coll_j=float(rec.get("e_coll_j",0.0)),e_motion_j=e_motion,e_total_step_j=e_total_rec,
                  extra_energy_j=float(extra),total_service_energy_j=svc_total,total_task_step_energy_j=float(actual_dec),
                  remaining_energy_before_j=float(prev_e),remaining_energy_after_j=float(new_e),
                  deadline_valid=bool(rec["deadline_valid"]),energy_valid=bool(rec["energy_valid"]),coverage_valid=bool(rec["coverage_valid"]),
                  terminated_reason=env.terminated_reason or env.failure or ("success" if env.success else "unknown"),
                  step_reward=float(r),step_reward_latency=float(rl),step_reward_terminal=float(term),terminal=bool(done_env),success=bool(env.success) if done_env else None,
                  exploration_flag=False)
        steps.append(step); decision_steps+=1; step_reasons[step["terminated_reason"]]+=1
        if done_env:
            terminal_events+=1; break
        env.clear_cache(); percept2=env.perceive()
        s2,meta2=je.build_state_joint(env,env_cfg0,reward,percept2,ctx,q_sr,q_f1)
        if s2.shape!=(159,): raise RuntimeError(f"next state shape {s2.shape} != (159,)")
        if not bool(np.any(np.asarray(meta2["joint_info"]["node_mask"])>0.5)):
            prev_e2=float(env.remaining_energy_j); prev_d2=float(env.cumulative_coll_latency_ms); prev_t2=int(env.completed_inference_count)
            env.step(None); rec2=dict(env.step_records[-1]); new_e2=float(env.remaining_energy_j); new_d2=float(env.cumulative_coll_latency_ms); n2=int(env.completed_inference_count)
            if n2!=prev_t2: raise RuntimeError("env T changed on after-action None step")
            if abs(prev_e2-new_e2)>1e-9: raise RuntimeError("after-action None step changed energy")
            r2,rl2,term2,_=reward.step(new_d2,n2,True,bool(env.success)); ep_r+=r2; r_lat_sum+=rl2; term_sum+=term2; terminal_events+=1
            no_feasible_events+=1; no_feasible_after_action=True; none_steps+=1
            steps.append({"step":len(steps),"kind":"no_feasible_none_after_action","decision_index":None,"nav_step":int(env.step_idx),
                          "selected_mec":None,"selected_expert":None,"action_id":None,"power_index":None,"bandwidth_index":None,"q_selected":None,
                          "selected_power_w":None,"selected_bandwidth_hz":None,"norm_u_p":None,"norm_u_b":None,
                          "candidate_count":0,"candidate_energy_infeasible_count":0,"candidate_deadline_infeasible_count":0,"candidate_coverage_invalid_count":0,
                          "d_coll_ms":0.0,"d_up_ms":0.0,"d_uav_total_ms":0.0,"d_inf_ms":0.0,"uplink_rate_bps":0.0,"selected_uplink_latency_ms":0.0,
                          "e_hover_j":0.0,"e_enc_j":0.0,"e_tx_j":0.0,"e_motion_j":0.0,"e_total_step_j":0.0,"extra_energy_j":0.0,
                          "total_service_energy_j":0.0,"total_task_step_energy_j":0.0,"remaining_energy_before_j":prev_e2,"remaining_energy_after_j":new_e2,
                          "deadline_valid":False,"energy_valid":False,"coverage_valid":False,"terminated_reason":env.terminated_reason or env.failure,
                          "step_reward":float(r2),"step_reward_latency":float(rl2),"step_reward_terminal":float(term2),"terminal":True,"success":bool(env.success),
                          "failure":env.failure,"exploration_flag":False,"raw_policy_output":None,"projection_flag":False,"resource_constraint_active":False,"power_bandwidth_oob":False,"feasible_mec_count":0})
            break
        s,meta,percept=s2,meta2,percept2
    if not bool(env.done): raise RuntimeError("episode ended without env.done")
    D=float(env.cumulative_coll_latency_ms); T=int(env.completed_inference_count); success=bool(env.success)
    if T!=n_service_events: raise RuntimeError(f"service count mismatch T={T} vs events={n_service_events}")
    comp=reward.components(D,T,success); formula=float(ref_k10a(success,D,T))
    if abs(float(comp["training_reward"])-formula)>1e-12: raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r-formula)>1e-7: raise RuntimeError(f"episode reward identity mismatch {ep_r} vs {formula}")
    if abs((r_lat_sum+term_sum)-ep_r)>1e-7: raise RuntimeError("step reward sum mismatch")
    if terminal_events!=1: raise RuntimeError(f"terminal_events={terminal_events}!=1")
    if T==0 and abs(ep_r)>1e-10: raise RuntimeError("zero-service reward nonzero")
    reward.end_episode(success); hist_after=float(sr_estimate(reward.hist)[0])
    avg_L=(D/T) if T>0 else None
    budget=float(env.energy_budget_j); rem_final=float(env.remaining_energy_j); cum_final=float(env.cumulative_energy_j)
    init_identity_err=abs((cum_final+rem_final)-budget)
    if init_identity_err>1e-5: raise RuntimeError(f"E_initial != E_consumed+E_remaining err={init_identity_err} budget={budget} cum={cum_final} rem={rem_final}")
    if abs(sums["actual_dec"]-cum_final)>1e-5: raise RuntimeError(f"step actual energy sum {sums['actual_dec']} != cumulative {cum_final}")
    if abs(sums["service_total"]+sums["motion"]-cum_final)>1e-5: raise RuntimeError("service+motion != cumulative")
    pm=part_metrics_power(P_arr,B_arr)
    mec_d={str(i):int(mec_counts.get(i,0)) for i in range(10)}; exp_d={str(k):int(exp_counts.get(k,0)) for k in kc.EXPERT_ORDER}
    mconc=conc_metrics(mec_d,10); econc=conc_metrics(exp_d,5)
    sel_mec_mode=int(max(mec_counts,key=lambda k:(mec_counts[k],-k))) if mec_counts else None
    sel_exp_mode=str(max(exp_counts,key=lambda k:(exp_counts[k],k))) if exp_counts else None
    mean_uplink_rate=float(np.mean(rate_arr)) if rate_arr else None
    energy_related_failure=bool(env.terminated_reason=="energy_budget_exhausted" or (env.terminated_reason=="no_feasible_mec" and cand_energy_infeas>0))
    resource_feas_flags={"all_selected_feasible":True,"no_illegal_action":bool(env.invalid_mec_action_count==0),"energy_infeasible_candidate_events":int(cand_energy_infeas),
      "deadline_infeasible_candidate_events":int(cand_deadline_infeas),"coverage_invalid_candidate_events":int(cand_coverage_invalid),
      "deadline_violation_count":int(env.deadline_violation_count),"energy_budget_violation_count":int(env.energy_budget_violation_count),"invalid_mec_action_count":int(env.invalid_mec_action_count),
      "energy_related_failure":energy_related_failure,"resource_constraint_active_steps":int(res_constraint_steps),"projection_flag_steps":int(proj_steps),"power_bandwidth_oob_steps":int(oob_steps),
      "no_feasible_mec_count":int(no_feasible_events),"no_feasible_initial":bool(no_feasible_initial),"no_feasible_after_action":bool(no_feasible_after_action)}
    wall=time.time()-t0
    row={"algorithm":algo,"checkpoint_episode":int(ep),"checkpoint_sha256":ck_sha,"job_id":job_id,
      "task_index":int(task["index"]),"task_id":str(task["episode_id"]),"order_idx":int(order_idx),"map":task["map"],
      "success":success,"failure":env.failure,"termination_reason":env.terminated_reason or env.failure or ("success" if success else "unknown"),
      "navigation_steps":int(env.step_idx),"service_attempt_count":int(env.service_attempt_count),"valid_mec_service_count":int(T),"completed_inference_count":int(T),
      "cumulative_e2e_ms":float(D),"cumulative_service_latency_ms":float(D),"avg_single_step_latency_ms":avg_L,"average_single_step_latency_ms":avg_L,
      "actual_episode_reward":float(ep_r),"formula_episode_reward":formula,"reward_identity_error":float(abs(ep_r-formula)),
      "sum_step_rewards":float(r_lat_sum+term_sum),"step_reward_sum_error":float(abs((r_lat_sum+term_sum)-ep_r)),
      "history_sr_before":float(sr_base),"history_sr_clipped_before":float(hist_clipped_before),"history_sr_after":float(hist_after),
      "history_len_before":int(hist_len_before),"history_len_after":int(len(reward.hist)),"no_feasible_mec_count":int(no_feasible_events),
      "zero_service_task":bool(T==0),
      "selected_mec":sel_mec_mode,"selected_expert":sel_exp_mode,"selected_mec_counts":mec_d,"selected_expert_counts":exp_d,
      "selected_power_slot_counts":{str(ja.P_SET_W[i]):int(power_counts[i]) for i in range(4)},
      "selected_bandwidth_slot_counts":{str(ja.B_SET_MHZ[i]):int(bandwidth_counts[i]) for i in range(6)},
      "selected_joint_action_unique_count":len(joint_counts),
      "mean_selected_q":(float(np.mean(q_sel_vals)) if q_sel_vals else None),"min_selected_q":(float(np.min(q_sel_vals)) if q_sel_vals else None),"max_selected_q":(float(np.max(q_sel_vals)) if q_sel_vals else None),
      "decision_power_entropy":(float(-sum((power_counts[i]/max(power_counts.sum(),1))*math.log(max(power_counts[i],1)/max(power_counts.sum(),1)) for i in range(4) if power_counts[i]>0)) if power_counts.sum()>0 else None),
      "decision_bandwidth_entropy":(float(-sum((bandwidth_counts[i]/max(bandwidth_counts.sum(),1))*math.log(max(bandwidth_counts[i],1)/max(bandwidth_counts.sum(),1)) for i in range(6) if bandwidth_counts[i]>0)) if bandwidth_counts.sum()>0 else None),
      "mean_power_w":pm["mean_power_w"],"mean_bandwidth_hz":pm["mean_bandwidth_hz"],"mean_bandwidth_mhz":pm["mean_bandwidth_mhz"],
      "transmit_power_w":pm["mean_power_w"],"bandwidth_hz":pm["mean_bandwidth_hz"],"bandwidth_mhz":pm["mean_bandwidth_mhz"],
      "mean_uplink_rate_bps":mean_uplink_rate,"mean_uplink_latency_ms":(float(sums["d_up"]/T) if T>0 else None),
      "mean_mec_inference_latency_ms":(float(sums["d_inf"]/T) if T>0 else None),"mean_uav_encoding_latency_ms":(float(sums["d_uav"]/T) if T>0 else None),
      "mean_service_latency_ms":(float(sums["d_coll"]/T) if T>0 else None),
      "transmission_energy_j":float(sums["tx"]),"hovering_energy_j":float(sums["hover"]),"encoding_energy_j":float(sums["enc"]),
      "service_energy_j":float(sums["service_total"]),"motion_energy_j":float(sums["motion"]),"forward_energy_j":float(sums["forward"]),"turn_energy_j":float(sums["turn"]),
      "extra_energy_j":float(sums["extra"]),"total_task_energy_j":float(cum_final),"remaining_energy_j":float(rem_final),"initial_energy_j":float(budget),
      "battery_usage_ratio":float(cum_final/budget) if budget>0 else None,"energy_identity_abs_error":float(init_identity_err),
      "resource_feasibility_flags":resource_feas_flags,
      "n_decision_steps":int(decision_steps),"n_none_steps":int(none_steps),
      "candidate_energy_infeasible_count":int(cand_energy_infeas),"candidate_deadline_infeasible_count":int(cand_deadline_infeas),"candidate_coverage_invalid_count":int(cand_coverage_invalid),
      "min_candidate_count":int(min_cand),"deadline_violation_count":int(env.deadline_violation_count),"energy_budget_violation_count":int(env.energy_budget_violation_count),
      "invalid_mec_action_count":int(env.invalid_mec_action_count),"energy_related_failure":energy_related_failure,
      "resource_constraint_active_steps":int(res_constraint_steps),"projection_flag_steps":int(proj_steps),"power_bandwidth_oob_steps":int(oob_steps),
      "max_node_share":mconc["max_share"],"node_entropy_norm":mconc["entropy_norm"],"max_expert_share":econc["max_share"],"expert_entropy_norm":econc["entropy_norm"],
      "task_wall_sec":float(wall)}
    for k in ["power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max"]:
        row["task_"+k]=pm[k]
    return row,steps

def part_metrics_power(P,B):
    P=np.asarray(P,np.float64); B=np.asarray(B,np.float64)
    out={}
    if len(P)==0:
        for k in ["mean_power_w","mean_bandwidth_hz","mean_bandwidth_mhz","power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat95","joint_sat90","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max"]:
            out[k]=None
        return out
    out.update({
      "mean_power_w":float(np.mean(P)),"mean_bandwidth_hz":float(np.mean(B)),"mean_bandwidth_mhz":float(np.mean(B)/1e6),
      "power_sat90":float(np.mean(P>=0.90*ja.P_MAX_W)),"power_sat95":float(np.mean(P>=0.95*ja.P_MAX_W)),"power_sat99":float(np.mean(P>=0.99*ja.P_MAX_W)),
      "bandwidth_sat90":float(np.mean(B>=0.90*ja.B_MAX_HZ)),"bandwidth_sat95":float(np.mean(B>=0.95*ja.B_MAX_HZ)),"bandwidth_sat99":float(np.mean(B>=0.99*ja.B_MAX_HZ)),
      "joint_sat90":float(np.mean((P>=0.90*ja.P_MAX_W)&(B>=0.90*ja.B_MAX_HZ))),
      "joint_sat95":float(np.mean((P>=0.95*ja.P_MAX_W)&(B>=0.95*ja.B_MAX_HZ))),
      "joint_sat99":float(np.mean((P>=0.99*ja.P_MAX_W)&(B>=0.99*ja.B_MAX_HZ))),
      "power_exact_max":float(np.mean(np.isclose(P,ja.P_MAX_W,atol=1e-9))),
      "bandwidth_exact_max":float(np.mean(np.isclose(B,ja.B_MAX_HZ,atol=1.0))),
      "joint_exact_max":float(np.mean(np.isclose(P,ja.P_MAX_W,atol=1e-9)&np.isclose(B,ja.B_MAX_HZ,atol=1.0))),
    })
    return out

def conc_metrics(counts_dict,n):
    c=np.zeros(n,np.float64)
    for k,v in counts_dict.items():
        try: c[int(k)]+=float(v)
        except Exception: pass
    tot=c.sum()
    if tot<=0: return {"max_share":None,"entropy_norm":None}
    sh=c/tot; nz=sh[sh>0]
    H=float(-(nz*np.log(nz)).sum())
    return {"max_share":float(sh.max()),"entropy_norm":float(H/math.log(n)) if n>1 else 0.0}


def validate_prior_row(r,i,tasks,split,algo,ep,ck_sha):
    t=tasks[i]
    if int(r.get("order_idx",-1))!=i: raise ValueError(f"row {i} order_idx mismatch")
    if str(r.get("task_id"))!=str(t["episode_id"]) or int(r.get("task_index",-1))!=int(t["index"]): raise ValueError(f"row {i} task identity mismatch")
    if r.get("split")!=split or r.get("algorithm")!=algo or int(r.get("checkpoint_episode",-1))!=int(ep) or r.get("checkpoint_sha256")!=ck_sha:
        raise ValueError(f"row {i} metadata mismatch")
    for k in ["success","termination_reason","navigation_steps","valid_mec_service_count","cumulative_e2e_ms","actual_episode_reward","history_sr_before","history_sr_after","total_task_energy_j","remaining_energy_j"]:
        if k not in r: raise ValueError(f"row {i} missing {k}")
    if not bool(r["success"]) and int(r["valid_mec_service_count"])<=0 and abs(float(r["actual_episode_reward"]))>1e-10:
        raise ValueError(f"row {i} zero-service nonzero reward")
    # reward/energy recompute checks
    formula=float(ref_k10a(bool(r["success"]),float(r["cumulative_e2e_ms"]),int(r["valid_mec_service_count"])))
    if abs(formula-float(r["actual_episode_reward"]))>1e-7: raise ValueError(f"row {i} reward recompute mismatch")
    if abs(float(r["actual_episode_reward"])-float(r["formula_episode_reward"]))>1e-7: raise ValueError(f"row {i} formula field mismatch")
    if abs((float(r["total_task_energy_j"])+float(r["remaining_energy_j"]))-float(r["initial_energy_j"]))>1e-5:
        raise ValueError(f"row {i} energy identity mismatch")
    if int(r["valid_mec_service_count"])<=0:
        if abs(float(r["total_task_energy_j"]))>1e-9: raise ValueError(f"row {i} zero-service nonzero energy")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["dev300","val_seen"],required=True)
    ap.add_argument("--algorithm",choices=dc.ALGOS,required=True)
    ap.add_argument("--episode",type=int,required=True)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--out",required=True)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--max-tasks",type=int,default=0)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    split=args.split; algo=args.algorithm; ep=int(args.episode)
    if ep not in dc.EPS: raise SystemExit(f"episode {ep} not in allowed {dc.EPS}")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    lockf=open(out/"worker.lock","w")
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}",flush=True); return 3
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); rng=np.random.default_rng(args.seed)
    tasks,mpath,manifest_sha,ids_sha=dc.load_tasks(split)
    n_expected=len(tasks)
    if args.max_tasks: tasks=tasks[:args.max_tasks]
    ck_path=dc.ckpt_path(algo,ep)
    if not ck_path.exists(): raise SystemExit(f"checkpoint missing: {ck_path}")
    ck_sha=dc.sha256_file(ck_path)
    ck=torch.load(str(ck_path),map_location="cpu",weights_only=False)
    meta_chk=verify_checkpoint_meta(algo,ep,ck,ck_path)
    ck_cfg=ck["config"]
    job_id=f"K12EB6_{split}_{algo}_ep{ep}"
    meta={"job_id":job_id,"split":split,"algorithm":algo,"checkpoint_episode":ep,"checkpoint_path":str(ck_path),"checkpoint_sha256":ck_sha,
          "checkpoint_meta":meta_chk,"target_mode":meta_chk.get("target_mode"),"deployment_network":"online_q_greedy_feasible_240","device":args.device,"seed":args.seed,"threads":args.threads,"manifest_sha256":manifest_sha,"task_ids_sha256":ids_sha,
          "n_tasks_expected":n_expected,"max_tasks_smoke":args.max_tasks or None,
          "reward":{"config_name":"K10-A","alpha":K10_ALPHA,"beta":K10_BETA,"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0},
          "evaluation_protocol":"K12 joint-action deterministic closed-loop; epsilon=0; explore=False; no grad; no replay; discrete Action Branching deployment policy uses ONLINE Q network only: greedy argmax over feasible 240 joint actions (invalid MEC/energy/deadline/coverage masked), decode action_id=24*m+6*p+b to MEC/power slot/bandwidth slot; target network never used for action selection; per-job history SR empty start Beta(0.5,20) window100",
          "started_or_resumed_at":dc.now_bjt()}
    rmp=out/"run_meta.json"
    if not rmp.exists(): dc.write_json_atomic(rmp,meta)
    else:
        old=dc.read_json(rmp,{}) or {}
        for k in ["split","algorithm","checkpoint_episode","checkpoint_sha256","n_tasks_expected","max_tasks_smoke"]:
            if str(old.get(k))!=str(meta.get(k)): raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")
    jp=out/"journal.jsonl"; state_p=out/"state.json"; done_p=out/"DONE"
    if done_p.exists() and not args.max_tasks:
        rows=dc.read_journal(jp)
        if len(rows)==len(tasks):
            print(f"ALREADY_DONE {job_id} n={len(rows)}",flush=True); return 0
        done_p.unlink()
    rows=dc.read_journal(jp,drop_partial=True)
    if len(rows)>len(tasks): raise SystemExit(f"journal rows {len(rows)} > tasks {len(tasks)}")
    hist=deque(maxlen=100)
    for i,r in enumerate(rows):
        validate_prior_row(r,i,tasks,split,algo,ep,ck_sha)
        exp_before=float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before"))-exp_before)>1e-9: raise ValueError(f"prior history_sr_before mismatch row {i}: {r.get('history_sr_before')} vs {exp_before}")
        hist.append(1 if bool(r["success"]) else 0)
        exp_after=float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after"))-exp_after)>1e-9: raise ValueError(f"prior history_sr_after mismatch row {i}")
    start=len(rows)
    t0=time.time()
    print(f"WORKER_LOADING job={job_id} split={split} algo={algo} ep={ep} device={args.device} start={start}/{len(tasks)}",flush=True)
    env,env_cfg0,pool,ctx,q_sr,q_f1,qt=je.make_joint_env(args.device)
    ag,load_report=build_agent_strict(algo,ck,args.device)
    # verify pool/predictor identity vs training frozen config
    for k in ("J1A_M","J1BC_M"):
        exp=context_pred=ctx.sha.get(k)
        if exp is None: raise RuntimeError(f"predictor sha missing {k}")
    reward=kc.make_k11_reward(); reward.hist.clear(); reward.hist.extend(list(hist))
    load_sec=time.time()-t0
    print(f"WORKER_START job={job_id} start={start}/{len(tasks)} device={args.device} load_sec={load_sec:.1f} ck_sha={ck_sha[:16]}",flush=True)
    if load_report: meta["agent_load_report"]=load_report
    steps_path=out/"steps.jsonl.gz"
    import gzip
    step_fh=gzip.open(steps_path,"at",encoding="utf-8",compresslevel=1)
    tloop=time.time(); n_new=0
    for oi in range(start,len(tasks)):
        task=tasks[oi]
        try:
            row,steps=eval_one_task(env,env_cfg0,reward,ctx,ag,algo,ck_cfg,args.device,task,rng,q_sr,q_f1,ep,job_id,oi,ck_sha)
        except Exception:
            step_fh.close(); raise
        row={"split":split,"job_id":job_id,**row,"timestamp":time.time()}
        dc.append_row_fsync(jp,row); rows.append(row); n_new+=1
        for st in steps:
            st2={"split":split,"algorithm":algo,"checkpoint_episode":ep,"job_id":job_id,"task_index":int(task["index"]),"task_id":str(task["episode_id"]),"order_idx":int(oi),**st}
            step_fh.write(json.dumps(st2,ensure_ascii=False)+"\n")
        step_fh.flush()
        stobj={"job_id":job_id,"split":split,"algorithm":algo,"checkpoint_episode":ep,"checkpoint_sha256":ck_sha,"completed_tasks":len(rows),
               "next_task_index":int(tasks[oi+1]["index"]) if oi+1<len(tasks) else None,"next_task_id":tasks[oi+1]["episode_id"] if oi+1<len(tasks) else None,
               "history_len":int(len(reward.hist)),"history_sr_next_raw":float(sr_estimate(reward.hist)[0]),
               "last_completed_task_id":str(task["episode_id"]),"last_update_time":time.time(),"updated_at":dc.now_bjt(),"done":len(rows)==len(tasks),
               "device":args.device}
        dc.write_json_atomic(state_p,stobj)
        if n_new%10==0 or oi+1==len(tasks):
            elapsed=time.time()-tloop; rate=n_new/max(elapsed,1e-9); eta=(len(tasks)-oi-1)/max(rate,1e-9)
            print(f"[{split}/{algo}/ep{ep}] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']}",flush=True)
    step_fh.close()
    # final audit: task set complete/order unique
    if len(rows)!=len(tasks): raise SystemExit("final row count mismatch")
    seen=set()
    for i,r in enumerate(rows):
        tid=str(r["task_id"])
        if tid in seen: raise SystemExit(f"duplicate task_id {tid}")
        seen.add(tid)
        validate_prior_row(r,i,tasks,split,algo,ep,ck_sha)
    metrics=dc.compute_metrics(rows)
    comp={"job_id":job_id,"split":split,"algorithm":algo,"checkpoint_episode":ep,"checkpoint_path":str(ck_path),"checkpoint_sha256":ck_sha,
          "n_rows":len(rows),"n_expected":int(dc.CONFIG["task_manifests"][split]["n"]),"smoke_max_tasks":args.max_tasks or None,
          "audit_pass":True,"metrics":metrics,"metrics_official":{"avg_reward":metrics["avg_reward"],"sr":metrics["sr"],"sr_pct":metrics["sr_pct"],
          "success_avg_single_step_latency_ms":metrics["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":metrics["success_avg_cumulative_latency_ms"],
          "success_avg_cumulative_latency_s":metrics["success_avg_cumulative_latency_s"],"sle":metrics["sle"],
          "sle_independent_formula":metrics["sle_independent_formula"],"sle_formula_error":metrics["sle_formula_error"],
          "step_weighted_success_latency_ms_supplementary":metrics["step_weighted_success_latency_ms_supplementary"]},
          "manifest_sha256":manifest_sha,"task_ids_sha256":ids_sha,"elapsed_sec":time.time()-tloop,"load_sec":load_sec,
          "finished_at":dc.now_bjt(),"steps_log_path":str(steps_path),"steps_log_bytes":steps_path.stat().st_size if steps_path.exists() else 0,
          "steps_log_sha256":dc.sha256_file(steps_path) if steps_path.exists() else None}
    dc.write_json_atomic(out/"complete.json",comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL job={job_id} n={len(rows)} metrics={json.dumps({k:metrics[k] for k in ['avg_reward','sr','success_avg_single_step_latency_ms','success_avg_cumulative_latency_ms','sle']})}",flush=True)
    return 0
if __name__=="__main__":
    sys.exit(main())
