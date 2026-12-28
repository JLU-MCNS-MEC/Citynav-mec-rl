#!/usr/bin/env python3
"""K11-A-PPO-F trainer: dual-value success/latency advantage + sample-level asymmetric PPO clipping.

Base protocol: K11-A-PPO-LR5-Decay (hidden [256,256], actor/critic 5e-4 -> 1e-4 linear
over 4000 eps then 1e-4, 6000 eps, seed42, fresh Ep0, original PPO hyperparams/env/state/
action/reward/pool/tasks). Only changes: dual value heads with exact weighted additive
reward decomposition and sample-level asymmetric clip for two conflict sign patterns.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import pf_nets as pn
import pf_ppo as pp
import k11_common as kc
import train17c as base
import train_p9k11 as tp
from k10_common import K10_ALPHA,K10_BETA,D_REF_MS
from k10_ext_common import K10PpoBuffer
TARGET_EP=6000; FORMAL_EPOCHS=6000; TASK_KEY="ppo_f"; TASK_NAME="K11-A-PPO-F"
LR_START=5e-4; LR_END=1e-4; LR_SCHEDULE_EPISODES=4000

def lr_for_ep(ep):
    frac=min((int(ep)-1)/max(LR_SCHEDULE_EPISODES-1,1),1.0)
    return float(LR_START+(LR_END-LR_START)*frac)
def num_or_none(x):
    return float(x) if isinstance(x,(int,float,np.floating)) and math.isfinite(float(x)) else None
def shares(env):
    k11c,*_=sc.historical(); k10c,kcmod,*_=sc.historical()[1:]
    # expert order from sf_common
    ex={k:0 for k in sc.EXPERT_ORDER}
    for i,v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]]+=int(v)
    return ex,env.model_selection.astype(int).tolist()

def save_ckpt(path,ag,cfg,ep,global_step,updates,perm,ptr,rng,perm_rng,ppo_buf,hist_sr,state_dim,pred_sha,q_meta):
    d={"p9":True,"p9k":True,"k11":True,"k11_variant":"K11-A","k10":False,"k10_ext":False,
       "experiment":sc.EXP,"experiment_name":sc.EXP,"task_name":TASK_NAME,"task_key":TASK_KEY,"variant_key":"F",
       "config_name":"K11-A","variant":"K11-A","algorithm":"ppo","k11a_sac_entropy_ppo_f":True,"ppo_f":True,
       "reward_family":"K10","reward_config_name":"K10-A","reward_mechanism":"K10-A-Fixed-Additive-Single-Step-Latency (unchanged in K11)",
       "k10_config":"K10-A","alpha":float(K10_ALPHA),"beta":float(K10_BETA),"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0,
       "episode":int(ep),"global_step":int(global_step),"updates":int(updates),"config":cfg,
       "policy":{"ac":ag["ac"].state_dict()},"optimizers":{k:v.state_dict() for k,v in ag.items() if k.startswith("opt")},
       "state":{"perm":np.asarray(perm).tolist(),"ptr":int(ptr),"np_rng":rng.bit_generator.state,"perm_rng":perm_rng.bit_generator.state},
       "rng":{"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
              "numpy":np.random.get_state(),"python":random.getstate()},
       "hist_sr":list(hist_sr),"state_mode":"pred","state_dim":int(state_dim),"action_dim":sc.N_ACT,
       "predictor_sha":pred_sha,"q_meta":q_meta,"replay":None,
       "ppo_buf":(ppo_buf.state_dict() if ppo_buf is not None else None),
       "hidden_dims":[256,256],"hidden":256,"seed":42,"fresh_episode0_seed42":True,
       "lr_mode":"linear_decay_5e-4_to_1e-4_over_4000_then_1e-4","lr_start":LR_START,"lr_end":LR_END,
       "lr_schedule_episodes":LR_SCHEDULE_EPISODES,"ppo_f_metadata":cfg.get("ppo_f_meta",{}),
       "batch_size_unchanged_ppo":True}
    path=Path(path); tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    torch.save(d,tmp); os.replace(tmp,path)

def load_ckpt(path,ag,state_dim,ppo_buf,args):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    if not ck.get("k11a_sac_entropy_ppo_f") or not ck.get("ppo_f") or ck.get("task_key")!="ppo_f":
        raise SystemExit("resume requires own K11-A-PPO-F checkpoint")
    if ck.get("algorithm")!="ppo" or ck.get("k11_variant")!="K11-A": raise SystemExit("algorithm/variant mismatch")
    if int(ck.get("state_dim",-1))!=int(state_dim): raise SystemExit("state_dim mismatch")
    if list(ck.get("hidden_dims",[]))!=[256,256]: raise SystemExit("hidden_dims mismatch")
    if ck.get("lr_mode")!="linear_decay_5e-4_to_1e-4_over_4000_then_1e-4": raise SystemExit("lr_mode mismatch")
    if ck.get("seed")!=42: raise SystemExit("seed mismatch")
    if ck.get("ppo_buf") is None: raise SystemExit("resume missing ppo_buf")
    pol=ck["policy"]["ac"]
    ag["ac"].load_state_dict(pol)
    for k,v in ck.get("optimizers",{}).items():
        if k in ag: ag[k].load_state_dict(v)
    ppo_buf.load_state_dict(ck["ppo_buf"])
    return ck

def run_episode_pf(env,reward,ag,s,meta,percept,device,ep,next_state_fn,on_transition,ppo_buf):
    diag={"ep_r":0.0,"r_lat_sum":0.0,"term_sum":0.0,"terminal_events":0,"terminal_nonzero_events":0,
          "regret":[],"mins":[],"feas_counts":[],"cov_counts":[],"buffered_reward_sum":0.0,
          "n_transitions":0,"n_buffer_terminal":0,"no_feasible_initial":False,"no_feasible_after_action":False,
          "no_feasible_events":0,"per_step_latency_sum":0.0,"n_service_events":0,
          "r_S_sum":0.0,"r_L_sum":0.0,"branch_identity_max_step_error":0.0,"mask_checks_passed":0,"mask_checks_failed":0}
    denom=float(reward.latency_denominator_ms)
    ep_r=0.0; r_lat_sum=0.0; term_sum=0.0
    while True:
        fm=np.asarray(meta["feasible_mec_mask"])>0.5
        diag["feas_counts"].append(int(fm.sum()))
        diag["cov_counts"].append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        mask_final=fm
        a,logp,val_s,val_l=pp.sample_action_pf(ag["ac"],s,mask_final.astype(np.float32),device,explore=True)
        if a is None:
            if fm.any(): raise RuntimeError("PPO-F policy returned None with nonempty feasible mask")
            t_before=int(env.completed_inference_count); d_before=float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d=float(env.cumulative_coll_latency_ms); n_svc=int(env.completed_inference_count)
            if n_svc!=t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r,rl,term,_c=reward.step(new_d,n_svc,True,bool(env.success))
            ep_r+=r; r_lat_sum+=rl; term_sum+=term; diag["terminal_events"]+=1
            if term>0: diag["terminal_nonzero_events"]+=1
            d_step=max(new_d-d_before,0.0); diag["per_step_latency_sum"]+=d_step
            if diag["n_transitions"]==0: diag["no_feasible_initial"]=True
            else: diag["no_feasible_after_action"]=True
            diag["no_feasible_events"]+=1; break
        a=int(a)
        if not bool(fm[a]) or not bool(mask_final[a]):
            diag["mask_checks_failed"]+=1; raise RuntimeError(f"sampled action {a} not in feasible mask")
        diag["mask_checks_passed"]+=1
        if fm.any():
            lat=np.asarray(meta["candidate_service_latency_ms"],np.float64)
            mn=float(lat[fm].min()); diag["mins"].append(mn); diag["regret"].append(float(lat[a]-mn))
        env.prepare(percept)
        prev_d=float(env.cumulative_coll_latency_ms); prev_t=int(env.completed_inference_count)
        _,done_env,_=env.step(a)
        new_d=float(env.cumulative_coll_latency_ms); new_t=int(env.completed_inference_count)
        if new_t!=prev_t+1: raise RuntimeError(f"service count did not increment {prev_t}->{new_t}")
        d_step=max(new_d-prev_d,0.0); diag["per_step_latency_sum"]+=d_step; diag["n_service_events"]+=1
        r,rl,term,_c=reward.step(new_d,new_t,bool(done_env),bool(env.success))
        ep_r+=r; r_lat_sum+=rl; term_sum+=term
        if done_env:
            diag["terminal_events"]+=1
            if term>0: diag["terminal_nonzero_events"]+=1
            success=bool(env.success); succ_term=1 if success else 0
            s2=np.zeros_like(s); m2=np.zeros(10,np.float32)
            ppo_buf.add_pf(s,mask_final.astype(np.float32),a,d_step,rl,term,succ_term,True,r,logp,val_s,val_l,s2,m2,d_cum_ms=new_d,n_service=new_t,denominator=denom)
            rS=0.1 if (success and new_t>0) else 0.0; rL=float(r)-rS
            diag["r_S_sum"]+=rS; diag["r_L_sum"]+=rL; diag["branch_identity_max_step_error"]=max(diag["branch_identity_max_step_error"],abs(r-(rS+rL)))
            diag["buffered_reward_sum"]+=r; diag["n_transitions"]+=1; diag["n_buffer_terminal"]+=1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2=env.perceive(); s2,meta2=next_state_fn(env,percept2)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"])>0.5)):
            prev_d2=float(env.cumulative_coll_latency_ms); prev_t2=int(env.completed_inference_count)
            env.step(None)
            new_d2=float(env.cumulative_coll_latency_ms); n2=int(env.completed_inference_count)
            if n2!=prev_t2: raise RuntimeError("completed_inference_count changed on after-action None")
            r2,rl2,term2,_c2=reward.step(new_d2,n2,True,bool(env.success))
            ep_r+=r2; r_lat_sum+=rl2; term_sum+=term2; diag["terminal_events"]+=1
            if term2>0: diag["terminal_nonzero_events"]+=1
            d_step2=max(new_d2-prev_d2,0.0); diag["per_step_latency_sum"]+=d_step2
            success=bool(env.success); succ_term=1 if success else 0
            r_trans=r+r2; rl_trans=rl+rl2; term_trans=term+term2
            s2_t=np.zeros_like(s); m2_t=np.zeros(10,np.float32)
            ppo_buf.add_pf(s,mask_final.astype(np.float32),a,d_step+d_step2,rl_trans,term_trans,succ_term,True,r_trans,logp,val_s,val_l,s2_t,m2_t,d_cum_ms=new_d2,n_service=n2,denominator=denom)
            rS=0.1 if (success and n2>0) else 0.0; rL=float(r_trans)-rS
            diag["r_S_sum"]+=rS; diag["r_L_sum"]+=rL; diag["branch_identity_max_step_error"]=max(diag["branch_identity_max_step_error"],abs(r_trans-(rS+rL)))
            diag["buffered_reward_sum"]+=r_trans; diag["n_transitions"]+=1; diag["n_buffer_terminal"]+=1
            diag["no_feasible_after_action"]=True; diag["no_feasible_events"]+=1
            if on_transition is not None: on_transition()
            break
        mf2=np.asarray(meta2["feasible_mec_mask"])>0.5
        ppo_buf.add_pf(s,mask_final.astype(np.float32),a,d_step,rl,0.0,0,False,r,logp,val_s,val_l,s2,mf2.astype(np.float32),d_cum_ms=new_d,n_service=new_t,denominator=denom)
        rS=0.0; rL=float(r)
        diag["r_S_sum"]+=rS; diag["r_L_sum"]+=rL; diag["branch_identity_max_step_error"]=max(diag["branch_identity_max_step_error"],abs(r-(rS+rL)))
        diag["buffered_reward_sum"]+=r; diag["n_transitions"]+=1
        if on_transition is not None: on_transition()
        s,meta,percept=s2,meta2,percept2
    diag.update({"ep_r":float(ep_r),"r_lat_sum":float(r_lat_sum),"terminal_reward_sum":float(term_sum),
                 "reward_episode_branch_identity_error":abs(ep_r-(diag["r_S_sum"]+diag["r_L_sum"]))})
    return diag

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--episodes",type=int,default=6000); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--device",default="cuda"); ap.add_argument("--gpu-idx",type=int,default=-1)
    ap.add_argument("--out",required=True); ap.add_argument("--save-every",type=int,default=100)
    ap.add_argument("--resume",default=""); ap.add_argument("--state-mode",choices=["pred"],default="pred")
    ap.add_argument("--pool-version",default="stage14r"); ap.add_argument("--norm-file",default=str(kc.NORM_FILE))
    ap.add_argument("--schedule",type=int,default=4000); ap.add_argument("--ppo-rollout",type=int,default=2048)
    ap.add_argument("--tasks-file",default=""); ap.add_argument("--orders-file",default="")
    ap.add_argument("--run-tag",default="formal"); ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    if args.smoke:
        args.run_tag="smoke"
        if not str(Path(args.out).resolve()).startswith(str(sc.SMOKE_ROOT.resolve())): raise SystemExit("smoke out under server smoke root")
        if args.episodes>5: raise SystemExit("smoke episodes <=5")
    else:
        if args.episodes!=FORMAL_EPOCHS: raise SystemExit("formal episodes must be 6000")
        if args.schedule!=4000: raise SystemExit("formal schedule must be 4000")
        if args.ppo_rollout!=2048: raise SystemExit("formal ppo_rollout must be 2048")
        if args.seed!=42: raise SystemExit("formal seed must be 42")
        if str(Path(args.out).resolve()).startswith(str(sc.SMOKE_ROOT.resolve())): raise SystemExit("formal out cannot be smoke root")
    state_dim=sc.STATE_DIM
    if state_dim!=159: raise SystemExit("state_dim !=159")
    cfg=base.resolve_config({"episodes":args.episodes,"seed":args.seed,"eval_every":500},kc.TRAIN_CONFIG)
    cfg.update({"ppo_minibatch":128,"ppo_entropy":0.001,"ppo_target_kl":0.02,"ppo_gae_lambda":0.99,
                "ppo_clip":0.2,"ppo_epochs":4,"value_loss_coef":0.5,"grad_clip_norm":1.0,
                "target_kl_early_stop_multiplier":1.5,"sac_alpha_init":3e-4,"sac_alpha_min":1e-5,"sac_alpha_max":1e-3,
                "sac_eta":0.5,"sac_auto_alpha":True,"target_sync_steps":200,"update_every":4,"policy_delay":2,
                "hidden_dims":[256,256],"hidden":256,"lr_mode":"linear_decay_5e-4_to_1e-4_over_4000_then_1e-4",
                "lr_actor":LR_START,"lr_critic":LR_START,"lr_start":LR_START,"lr_end":LR_END,
                "lr_schedule":"linear_decay_5e-4_to_1e-4_over_4000_then_1e-4","lr_schedule_episodes":LR_SCHEDULE_EPISODES,
                "dominance_mask":False,"task_key":TASK_KEY,"task_name":TASK_NAME,
                "ppo_f":True,"dual_value":True,"asymmetric_clip":True})
    if not args.smoke:
        if abs(float(cfg.get("batch",128))-128)!=0: raise SystemExit(f"batch unexpected {cfg.get('batch')}")
        if abs(float(cfg.get("gamma",-1))-1.0)>1e-12: raise SystemExit("gamma !=1")
        if abs(float(cfg.get("tau",-1))-0.005)>1e-12: raise SystemExit("tau !=0.005")
        if int(cfg.get("warmup",-1))!=2000: raise SystemExit("warmup !=2000")
    ppo_f_meta={
      "experiment_name":sc.EXP,"task_name":TASK_NAME,"base_protocol":"K11-A-PPO-LR5-Decay",
      "hidden_dims":[256,256],"actor_path_unchanged":True,"duplicated_weighting_prevented":True,
      "reward_decomposition":"weighted additive: r_S=0.1*1{terminal and success}; r_L=r_S-less part=r_latency+0.9*1{terminal and T>0}; r_S+r_L==r_t; zero-service T=0 failure r_S=r_L=0",
      "branch_advantage":"A_S,A_L computed by separate dual GAE(gamma=1, lambda=0.99) on weighted branch rewards; A_joint_raw=A_S+A_L (no reweighting); joint standardized once exactly original PPO",
      "asymmetric_clip":{"typeI":{"condition":"A_S<0 and A_L>0 and A_joint_norm>0","lower":0.8,"upper":1.1},
                         "typeII":{"condition":"A_S>0 and A_L<0 and A_joint_norm<0","lower":0.9,"upper":1.2},
                         "other":{"lower":0.8,"upper":1.2},"classification_fixed_per_rollout":True},
      "value_loss":"0.5*(MSE_VS+MSE_VL) with total value_loss_coef=0.5",
      "entropy_coef":0.001,"clip_original":0.2,"ppo_rollout":2048,"ppo_minibatch":128,"ppo_epochs":4,
      "goals_unchanged":"original K10-A reward, state159, action10, no PPO-E mask, no SEML, no heuristics, no RAGA prior",
      "network_params":pn.actor_path_params(pn.ActorCriticDualValue17())}
    cfg["ppo_f_meta"]=ppo_f_meta
    torch.set_num_threads(int(os.environ.get("S17C_THREADS","4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out=Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()): raise SystemExit(f"fresh PPO-F requires empty out dir; {out} non-empty")
    out.mkdir(parents=True,exist_ok=True)
    qt,q_sr,q_f1=sc.load_quality_tables()
    pool,env_cfg,env,ctxenv=sc.make_env(args.device)
    if str(args.device).startswith("cuda"): torch.cuda.empty_cache()
    pool_q=np.asarray([pool.quality[k] for k in sc.EXPERT_ORDER],np.float32)
    if not np.allclose(pool_q,q_f1,atol=1e-7,rtol=0): raise SystemExit("pool quality vs q_f1 mismatch")
    import k11_common as k11c
    for k in sc.EXPERT_ORDER:
        if getattr(pool,"sha256",{}).get(k) and pool.sha256[k]!=qt["expert_checks"][k]["checkpoint_sha256"]: raise SystemExit(f"expert SHA mismatch {k}")
    for name,want in sc.CONFIG["training_data"]["predictor_sha"].items():
        if ctxenv.sha.get(name)!=want: raise SystemExit(f"predictor SHA mismatch {name}")
    pred_sha=dict(ctxenv.sha)
    train_tasks,orders,tasks_path,orders_path=sc.load_train_data()
    round_size=len(orders[0]); assert len(train_tasks)==round_size
    tasks_sha=sc.sha256_file(tasks_path); orders_sha=sc.sha256_file(orders_path)
    ag=pn.make_agent_ppof(args.device,LR_START)
    reward=sc.make_reward()
    ppo_buf=pp.PpoFBuffer("K10-A",K10_ALPHA,K10_BETA,0.0,D_REF_MS)
    rng=np.random.default_rng(args.seed); perm_rng=np.random.default_rng(args.seed)
    perm=np.zeros(round_size,dtype=np.int64); ptr=0; global_step=0; updates=0; start_ep=0; ppo_transition_episodes=[]
    formula=("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; zero-service T_i=0 failure -> G_i=0; "
             "c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged")
    p11={"variant":"K11-A","algorithm":"ppo","state_mechanism":"K11-A closed-loop SR replaces Macro-F1 at indices 154:159",
         "base_experiment":"K10-A","reward_formula":formula,"reward_family":"K10","k10_config":"K10-A",
         "k10_reward_unchanged":True,"alpha":K10_ALPHA,"beta":K10_BETA,"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0,
         "state_dim":state_dim,"action_dim":10,"state_mode":args.state_mode,"predictor_sha":pred_sha,"expert_pool":"stage14r",
         "expert_order":sc.EXPERT_ORDER,
         "expert_closed_loop_sr_prior":{"path":qt["prior_path"],"sha256":qt["prior_sha256"],"frozen":True,"no_val_seen_or_val_unseen_used":True,"values":{k:float(v) for k,v in zip(sc.EXPERT_ORDER,q_sr)}},
         "expert_macro_f1_values":{k:float(v) for k,v in zip(sc.EXPERT_ORDER,q_f1)},"expert_checks":qt["expert_checks"],
         "history_sr_feature_in_state":"reward.sr_base=H_raw unclipped state idx128; independent of expert SR",
         "history_sr_window":100,"history_sr_prior_mean":0.5,"history_sr_prior_weight":20.0,
         "zero_service_rule":"T_i=0 failure -> G_i=0, L_i=null; included in mean reward/SR; excluded from avg single-step latency",
         "schedule":args.schedule,"extra_uav_ms":sc.historical()[2].EXTRA_UAV_MS,"extra_energy_j":sc.historical()[2].EXTRA_ENERGY_J,
         "initialization":"fresh random initialization Episode 0; no historical weights/optimizer/rollout loaded",
         "save_frequency":{"last_every":args.save_every,"stage_every":500,"milestone_every":1000},"seed":args.seed,
         "lr_mode":cfg["lr_mode"],"lr_start":LR_START,"lr_end":LR_END,"lr_schedule_episodes":LR_SCHEDULE_EPISODES,
         "ppo_architecture":"PPO-F ActorCriticDualValue17 hidden[256,256] ReLU shared trunk; pi10; v_s1; v_l1",
         "dominance_mask":False,"research_task":"PPO-F","experiment_name":sc.EXP,"ppo_f":ppo_f_meta}
    cfg["p11"]=p11; cfg["p9d"]={"state_dim":state_dim,"train_tasks":len(train_tasks),"rounds":len(orders),"round_size":round_size,"tasks_file":str(tasks_path),"orders_file":str(orders_path),"tasks_sha256":tasks_sha,"orders_sha256":orders_sha}
    resume_events=[]
    if args.resume:
        ck=load_ckpt(args.resume,ag,state_dim,ppo_buf,args)
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"]!=pred_sha: raise SystemExit("predictor SHA mismatch")
        if ck.get("config",{}).get("seed")!=args.seed: raise SystemExit("seed mismatch")
        if ck.get("config",{}).get("p9d",{}).get("tasks_sha256") not in (None,tasks_sha): raise SystemExit("tasks SHA mismatch")
        if ck.get("config",{}).get("p9d",{}).get("orders_sha256") not in (None,orders_sha): raise SystemExit("orders SHA mismatch")
        st=ck["state"]; perm=np.asarray(st["perm"],np.int64); ptr=int(st["ptr"])
        rng.bit_generator.state=st["np_rng"]; perm_rng.bit_generator.state=st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"): torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step=int(ck.get("global_step",0)); start_ep=int(ck.get("episode",0)); updates=int(ck.get("updates",0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr",[]))
        ppo_transition_episodes=[int(start_ep)]*len(ppo_buf)
        resume_events.append({"time":sc.now_bjt(),"from_episode":int(start_ep),"updates":int(updates)})
        print(f"[resume] PPO-F ep={start_ep} step={global_step} updates={updates}",flush=True)
    else:
        sc.write_json_atomic(out/"fresh_origin.json",{"time":sc.now_bjt(),"task_key":TASK_KEY,"task_name":TASK_NAME,"algorithm":"ppo","episodes":args.episodes,"seed":args.seed,
            "initialization":"fresh random initialization Episode 0; no historical weights/optimizer/rollout loaded","torch_seed":args.seed,"numpy_seed":args.seed,"python_seed":args.seed,
            "hidden_dims":[256,256],"lr_mode":cfg["lr_mode"],"lr_start":LR_START,"lr_end":LR_END,"smoke":bool(args.smoke),"argv":sys.argv})
        sc.write_json_atomic(out/"run_meta.json",{"time":sc.now_bjt(),"pid":os.getpid(),"status":"running","run_tag":args.run_tag,"experiment":sc.EXP,"task_key":TASK_KEY,"task_name":TASK_NAME,
            "episodes":args.episodes,"schedule":args.schedule,"algorithm":"ppo","seed":args.seed,"device":args.device,"gpu_idx":args.gpu_idx,"gpu_visible":os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hidden_dims":[256,256],"lr_mode":cfg["lr_mode"],"state_dim":state_dim,"out":str(out),"resume":False,"smoke":bool(args.smoke)})
    rows_prev,hist_p=tp.prepare_history_resume(out,start_ep,args.resume=="")
    eff={"experiment":sc.EXP,"experiment_name":sc.EXP,"task_key":TASK_KEY,"task_name":TASK_NAME,"variant_key":"F","config_name":"K11-A","algorithm":"ppo",
         "state_mode":args.state_mode,"state_dim":state_dim,"action_dim":10,"episodes":args.episodes,"schedule":args.schedule,"seed":args.seed,
         "reward_family":"K10","k10_config":"K10-A","alpha":K10_ALPHA,"beta":K10_BETA,"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0,"reward_formula":formula,
         "state_mechanism":p11["state_mechanism"],"expert_sr_prior":p11["expert_closed_loop_sr_prior"],"expert_macro_f1":p11["expert_macro_f1_values"],
         "predictor_sha":pred_sha,"tasks_file":str(tasks_path),"orders_file":str(orders_path),"tasks_sha256":tasks_sha,"orders_sha256":orders_sha,
         "extra_uav_ms":sc.historical()[2].EXTRA_UAV_MS,"extra_energy_j":sc.historical()[2].EXTRA_ENERGY_J,"env_d_max_ms":env_cfg.d_max_ms,"config":cfg,"ppo_rollout":args.ppo_rollout,
         "hidden_dims":[256,256],"hidden":256,"lr_mode":cfg["lr_mode"],"lr_start":LR_START,"lr_end":LR_END,"fixed_lr":None,"dominance_mask":False,
         "q_meta":{"order":sc.EXPERT_ORDER,"q_sr":q_sr.tolist(),"q_f1":q_f1.tolist(),"prior_path":qt["prior_path"],"prior_sha256":qt["prior_sha256"]},
         "fresh_episode0_random_init":True,"scope":sc.CONFIG.get("scope"),"resume_history":resume_events,"smoke":bool(args.smoke),"ppo_f":ppo_f_meta}
    (out/"effective_config.json").write_text(json.dumps(eff,indent=2,default=str)); (out/"training_command.txt").write_text(" ".join(sys.argv)+"\n")
    hist=hist_p.open("a"); upd_f=open(out/"updates.jsonl","a",encoding="utf-8")
    max_identity_err=0.0; max_step_identity_err=0.0; zero_service_count=0; run_start_epoch=time.time(); lr_anomalies=[]
    cum_before=0.0
    if args.resume:
        try: cum_before=float((sc.read_json(out/"training_summary.json",{}) or {}).get("elapsed_sec",0.0) or 0.0)
        except Exception: cum_before=0.0
    device=args.device; last_update_persist={}; last_update_ep=None
    for ep in range(start_ep+1,args.episodes+1):
        expected_lr=lr_for_ep(ep)
        for key,opt in ag.items():
            if key.startswith("opt") and key!="opt_alpha":
                for g in opt.param_groups: g["lr"]=expected_lr
        lr_now=float(ag["opt"].param_groups[0]["lr"]); actual_lrs=[float(g["lr"]) for g in ag["opt"].param_groups]
        if any(abs(x-expected_lr)>1e-15 for x in actual_lrs) or abs(lr_now-expected_lr)>1e-15:
            lr_anomalies.append({"episode":ep,"actual":actual_lrs,"expected":expected_lr}); raise SystemExit(f"LR violation ep{ep}: {actual_lrs} vs {expected_lr}")
        round_cycle=(ep-1)//round_size; round_idx=round_cycle%len(orders); round_pos=(ep-1)%round_size
        order_pos=int(orders[round_idx][round_pos]); t_item=train_tasks[order_pos]; ptr=round_pos+1
        env.start(t_item); sr_base=reward.begin_episode()
        hist_raw=float(reward.history_sr_raw); hist_clipped=float(reward.history_sr_clipped); hist_eff=float(reward.history_sr_effective); B_i=float(reward.latency_denominator_ms)
        percept=env.perceive(); s,meta=sc.build_state(env,env_cfg,reward,percept,ctxenv,q_sr,q_f1)
        if s.shape[0]!=state_dim: raise RuntimeError(f"state shape {s.shape}")
        env.prepare(percept); task_id=f"{t_item.get('map','unknown')}:{int(t_item['index'])}"; ep_t0=time.time(); last={}; ep_update_metrics=[]
        def _next_state(env_,percept_): return sc.build_state(env_,env_cfg,reward,percept_,ctxenv,q_sr,q_f1)
        def _on_transition():
            nonlocal global_step,updates,last
            global_step+=1; ppo_transition_episodes.append(int(ep))
            if len(ppo_buf)>=args.ppo_rollout:
                uid=updates+1; eps_m=ppo_transition_episodes[-len(ppo_buf):] if ppo_transition_episodes else [ep]
                ctxd={"update_id":uid,"rollout_id":uid,"global_env_step":global_step,"episode_start":min(eps_m) if eps_m else -1,"episode_end":max(eps_m) if eps_m else -1,"ep":int(ep)}
                last=pp.ppo_update_ppof(ag,ppo_buf,device,cfg,ctxd); updates+=1; ppo_transition_episodes.clear()
                ep_update_metrics.append(dict(last)); upd_f.write(json.dumps(last,default=str)+"\n"); upd_f.flush()
            if last and any(isinstance(v,(int,float,np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out/"NUMERIC_FAILURE.json").write_text(json.dumps({"episode":ep,"step":global_step,"metrics":{k:str(v) for k,v in last.items()}},indent=2))
                raise SystemExit("non-finite PPO-F update; failure saved")
        stats=run_episode_pf(env,reward,ag,s,meta,percept,device,ep,_next_state,_on_transition,ppo_buf)
        ep_elapsed=time.time()-ep_t0
        if last: last_update_persist=dict(last); last_update_ep=int(ep)
        last_for_rec=last if last else last_update_persist
        ep_r=stats["ep_r"]; r_lat_sum=stats["r_lat_sum"]; term_sum=stats["terminal_reward_sum"]
        D_now=float(env.cumulative_coll_latency_ms); T_now=int(env.completed_inference_count); success_now=bool(env.success); failure_now=env.failure
        L_now=(D_now/T_now) if T_now>0 else None; c_now=(D_now/(T_now*B_i)) if T_now>0 else 0.0
        if T_now==0 and success_now: raise SystemExit("success with T=0 invalid")
        if T_now!=stats["n_service_events"]: raise SystemExit(f"MEC service count mismatch ep={ep}")
        comp=reward.components(D_now,T_now,success_now); expected=comp["training_reward"]
        if abs(ep_r-expected)>1e-6: raise SystemExit(f"K10 episode reward identity mismatch ep={ep}")
        if T_now==0 and abs(ep_r)>1e-12: raise SystemExit(f"K10 zero-service reward nonzero ep={ep}")
        if abs((r_lat_sum+term_sum)-ep_r)>1e-8: raise SystemExit(f"K10 step-sum identity mismatch ep={ep}")
        if stats["terminal_events"]!=1: raise SystemExit(f"K10 terminal events !=1 ep={ep}")
        if abs(term_sum-comp["terminal_reward_component"])>1e-8: raise SystemExit("K10 terminal reward mismatch")
        if abs(r_lat_sum-comp["step_latency_feedback_sum"])>1e-8: raise SystemExit("K10 latency feedback sum mismatch")
        buf_ok=(abs(stats["buffered_reward_sum"]-ep_r)<1e-6) if stats["n_transitions"]>0 else bool(stats["no_feasible_initial"] and abs(ep_r)<1e-10)
        if not buf_ok: raise SystemExit(f"K10 buffer reward consistency failed ep={ep}")
        if stats["reward_episode_branch_identity_error"]>1e-8 or stats["branch_identity_max_step_error"]>1e-8:
            raise SystemExit(f"PPO-F branch reward decomposition identity failed ep={ep}: step={stats['branch_identity_max_step_error']} ep={stats['reward_episode_branch_identity_error']}")
        id_err=abs(ep_r-expected); max_identity_err=max(max_identity_err,id_err); step_id_err=abs((r_lat_sum+term_sum)-ep_r); max_step_identity_err=max(max_step_identity_err,step_id_err)
        if T_now==0: zero_service_count+=1
        reward.end_episode(success_now); sr_m100=float(np.mean(reward.hist)) if len(reward.hist) else None
        ex,node_counts_list=shares(env); tot_ex=sum(ex.values()) or 1; ex_ratio={k:(v/tot_ex) for k,v in ex.items()}
        node_counts={str(i):int(v) for i,v in enumerate(node_counts_list)}; node_total=sum(node_counts_list); max_node_share=(max(node_counts_list)/node_total) if node_total>0 else None
        # Avoid overwriting scheduled current-episode learning_rate with last PPO update's average LR
        last_stats={("update_"+k if k in ("alpha","learning_rate") else k):v for k,v in last_for_rec.items()}
        critic_loss=last_for_rec.get("loss_v") if last_for_rec else None; actor_loss=last_for_rec.get("loss_pi") if last_for_rec else None
        entropy_v=last_for_rec.get("policy_entropy") if last_for_rec else None; approx_kl=last_for_rec.get("approx_kl") if last_for_rec else None
        clip_frac=last_for_rec.get("clip_frac") if last_for_rec else None; grad_norm=(last_for_rec.get("grad_norm_before_clip") if last_for_rec.get("grad_norm_before_clip") is not None else last_for_rec.get("grad_pi")) if last_for_rec else None
        success_single_latency=float(L_now) if success_now and L_now is not None else None; success_cum_latency=float(D_now) if success_now else None
        wall=time.time()-run_start_epoch; eps_done_total=ep-start_ep; speed=eps_done_total/wall*60.0 if wall>0 else None
        if node_total>0:
            p=np.asarray(node_counts_list,np.float64)/node_total; pnz=p[p>0]; action_entropy_norm=float(-(pnz*np.log(pnz)).sum()/math.log(10.0)); action_entropy_raw=float(-(pnz*np.log(pnz)).sum()); hhi=float((p**2).sum())
        else: action_entropy_norm=None; action_entropy_raw=None; hhi=None
        rec={"experiment":sc.EXP,"experiment_name":sc.EXP,"task_key":TASK_KEY,"task_name":TASK_NAME,"variant_key":"F","episode":ep,"algorithm":"ppo","config_name":"K11-A","variant":"K11-A","seed":args.seed,
             "task_id":task_id,"task_index":int(t_item["index"]),"task_order":order_pos,"round":int(round_cycle+1),"order_round":int(round_idx+1),"round_pos":int(round_pos),
             "success":success_now,"failure":failure_now,"failure_reason":(env.terminated_reason or "failure") if failure_now else None,"termination_reason":env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
             "episode_reward":float(ep_r),"reward":float(ep_r),"actual_episode_reward":float(ep_r),"success_reward_component":float(comp["success_reward_component"]),"latency_reward_component":float(comp["latency_reward_component"]),
             "episode_branch_success_reward_sum":float(stats["r_S_sum"]),"episode_branch_latency_reward_sum":float(stats["r_L_sum"]),
             "reward_branch_identity_error":float(stats["reward_episode_branch_identity_error"]),"reward_branch_max_step_error":float(stats["branch_identity_max_step_error"]),
             "branch_success_reward_sum":float(stats["r_S_sum"]),"branch_latency_reward_sum":float(stats["r_L_sum"]),
             "navigation_steps":int(env.step_idx),"nav_steps":int(env.step_idx),"steps":int(env.step_idx),
             "completed_inference_count":int(T_now),"valid_service_count":int(T_now),"T_i":int(T_now),"effective_mec_service_count":int(T_now),"service_count":int(T_now),"valid_mec_service_count":int(T_now),"service_attempt_count":int(env.service_attempt_count),
             "no_feasible_mec_count":int(stats["no_feasible_events"]),"no_feasible_initial":bool(stats["no_feasible_initial"]),"no_feasible_after_action":bool(stats["no_feasible_after_action"]),
             "cumulative_e2e_ms":float(D_now),"D_i_ms":float(D_now),"d_sum_ms":float(D_now),"avg_single_step_latency_ms":L_now,"L_i_ms":L_now,"mean_step_latency_ms":L_now,
             "success_single_step_latency_ms":success_single_latency,"success_cumulative_e2e_ms":success_cum_latency,"remaining_energy":float(env.remaining_energy_j),"c_i":float(c_now),
             "latency_regret_mean":float(np.mean(stats["regret"])) if stats["regret"] else None,"latency_min_mean":float(np.mean(stats["mins"])) if stats["mins"] else None,
             "training_reward":float(ep_r),"sum_step_rewards":float(r_lat_sum+term_sum),"step_reward_sum":float(r_lat_sum+term_sum),"formula_episode_reward":float(expected),
             "reward_consistency_error":float(ep_r-expected),"reward_identity_error":float(ep_r-expected),"reward_identity_expected":float(expected),"reward_identity_diff":float(ep_r-expected),"reward_identity_abs_err":float(id_err),"step_sum_identity_diff":float(step_id_err),
             "terminal_reward":float(term_sum),"terminal_reward_component":float(comp["terminal_reward_component"]),"step_latency_feedback_sum":float(r_lat_sum),"terminal_events":int(stats["terminal_events"]),"terminal_compensation_nonzero_count":int(stats["terminal_nonzero_events"]),
             "history_sr_raw":hist_raw,"history_sr_clipped":hist_clipped,"history_sr_effective":hist_eff,"latency_denominator_ms":float(B_i),"sr_base":float(sr_base),"sr_est_start":float(reward.sr_est),"historical_sr":float(sr_base),"history_len_before":int(reward.history_len),
             "alpha":float(K10_ALPHA),"beta":float(K10_BETA),"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0,"r_ref_A":float(comp["r_ref_A"]),"r_ref_9A":float(comp["r_ref_9A"]),"r_ref_9C":float(comp["r_ref_9C"]),
             "zero_service_task":bool(T_now==0),"zero_service_reason":(env.terminated_reason or failure_now) if T_now==0 else None,"zero_service_latency_excluded":bool(T_now==0),
             "learning_rate":lr_now,"actual_lr":lr_now,"lr":lr_now,"expected_learning_rate":float(expected_lr),"lr_mode":cfg["lr_mode"],"lr_param_groups":actual_lrs,"lr_check_ok":True,"lr_start":LR_START,"lr_end":LR_END,
             "epsilon":None,"exploration_rate":None,"sac_alpha":None,"temperature":None,
             "actor_loss":num_or_none(actor_loss),"critic_loss":num_or_none(critic_loss),"policy_loss":num_or_none(actor_loss),"value_loss":num_or_none(critic_loss),
             "entropy":num_or_none(entropy_v),"entropy_alpha":None,"approx_kl":num_or_none(approx_kl),"clip_fraction":num_or_none(clip_frac),"gradient_norm":num_or_none(grad_norm),
             "gradient_norm_before_clip":num_or_none(last_for_rec.get("grad_norm_before_clip") if last_for_rec else None),"gradient_clipping_triggered":bool(last_for_rec.get("gradient_clipping_triggered")) if last_for_rec else None,
             "ppo_epochs_done":last_for_rec.get("ppo_epochs_done") if last_for_rec else None,"target_kl_early_stop":bool(last_for_rec.get("target_kl_early_stop")) if last_for_rec else None,
             "per_episode_ppo_updates":len(ep_update_metrics),"ppo_update_this_episode":bool(last),"last_ppo_update_episode":last_update_ep,"diagnostics_are_last_available_ppo_update":bool(not last and last_for_rec),
             "replay_size":0,"rollout_buffer_size":int(len(ppo_buf)),"update_count":int(updates),"updates":int(updates),
             "elapsed_time":float(ep_elapsed),"episode_time_sec":float(ep_elapsed),"cumulative_elapsed_sec":float(cum_before+wall),"global_step":int(global_step),
             "gpu":str(args.gpu_idx if args.gpu_idx>=0 else os.environ.get("CUDA_VISIBLE_DEVICES",args.device)),"gpu_idx":int(args.gpu_idx),"gpu_visible":os.environ.get("CUDA_VISIBLE_DEVICES"),
             "expert_selection":ex,"expert_selection_counts":ex,"expert_selection_ratio":ex_ratio,"mec_node_selection_counts":node_counts,"model_selection":node_counts_list,
             "max_node_share":max_node_share,"action_entropy":action_entropy_norm,"action_entropy_raw":action_entropy_raw,"action_hhi":hhi,
             "feasible_mean":float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,"feasible_min":int(min(stats["feas_counts"])) if stats["feas_counts"] else None,"coverage_mean":float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
             "energy_j":float(env.cumulative_energy_j),"buffered_reward_sum":float(stats["buffered_reward_sum"]),"n_learning_transitions":int(stats["n_transitions"]),"n_buffer_terminal":int(stats["n_buffer_terminal"]),
             "buffer_reward_matches_log":bool(buf_ok),"buffer_reward_consistency":bool(buf_ok),"buffer_reward_diff":float(stats["buffered_reward_sum"]-ep_r),"sr_m100":sr_m100,"m100_window_len":int(len(reward.hist)),
             "reward_mechanism":p11["reward_formula"],"state_mechanism":p11["state_mechanism"],"state_dim":state_dim,"variant":"K11-A","expert_quality_vector":q_sr.tolist(),
             "ppo_clip":0.2,"ppo_entropy":0.001,"ppo_target_kl":0.02,"ppo_gae_lambda":0.99,"tau":float(cfg.get("tau",0.005)),"hidden_dims":[256,256],"dominance_mask":False,
             "mask_checks_passed":int(stats["mask_checks_passed"]),"mask_checks_failed":int(stats["mask_checks_failed"]),
             "ppo_f":True,"dual_value":True,"asymmetric_clip":True,
             "throughput_ep_per_min":float(speed) if speed else None,
             **{k:(float(v) if isinstance(v,(int,float,np.floating)) else v) for k,v in last_stats.items()}}
        # per-episode average of key update fields across updates triggered in this episode
        if ep_update_metrics:
            for k in ("asym_clip_actual_trigger_frac","asym_specific_trigger_frac","standard_clip_trigger_frac","original_clip_theoretical_trigger_frac",
                      "typeI_frac","typeII_frac","policy_grad_diff_norm","loss_pi_delta_vs_original_clip","approx_kl","clip_frac","policy_entropy",
                      "success_value_loss","latency_value_loss","success_explained_variance","latency_explained_variance","joint_raw_vs_normalized_sign_mismatch_frac"):
                vals=[float(m[k]) for m in ep_update_metrics if isinstance(m.get(k),(int,float,np.floating)) and math.isfinite(float(m[k]))]
                rec["epu_mean_"+k]=float(np.mean(vals)) if vals else None
        hist.write(json.dumps(rec,default=str)+"\n"); hist.flush()
        status={"time":sc.now_bjt(),"epoch":time.time(),"pid":os.getpid(),"status":"running","experiment":sc.EXP,"task_key":TASK_KEY,"task_name":TASK_NAME,
                "episode":int(ep),"episodes":int(args.episodes),"percent":float(ep/args.episodes*100),"updates":int(updates),"global_step":int(global_step),
                "rollout_buffer_size":int(len(ppo_buf)),"last_reward":float(ep_r),"last_success":bool(success_now),"last_L_ms":float(L_now) if L_now is not None else None,
                "learning_rate":float(lr_now),"expected_learning_rate":float(expected_lr),"lr_param_groups":actual_lrs,"last_episode_time_sec":float(ep_elapsed),
                "recent_elapsed":float(wall),"ep_per_min":float(speed) if speed else None,"episodes_since_resume":int(eps_done_total),
                "eta_sec":float((args.episodes-ep)*(wall/max(1,eps_done_total))) if eps_done_total>0 else None,"gpu_idx":int(args.gpu_idx),"gpu_visible":os.environ.get("CUDA_VISIBLE_DEVICES")}
        sc.write_json_atomic(out/"status_runtime.json",status); sc.write_json_atomic(sc.OPS/f"status_runtime_{TASK_KEY}.json",status)
        if ep%args.save_every==0 or ep==args.episodes:
            save_ckpt(out/"last.pt",ag,cfg,ep,global_step,updates,perm,ptr,rng,perm_rng,ppo_buf,reward.hist,state_dim,pred_sha,{"order":sc.EXPERT_ORDER,"q_sr":q_sr.tolist(),"q_f1":q_f1.tolist(),"prior_path":qt["prior_path"],"prior_sha256":qt["prior_sha256"]})
            tmp=out/"training_state.json.tmp"
            tmp.write_text(json.dumps({"task_key":TASK_KEY,"task_name":TASK_NAME,"algorithm":"ppo","episode":ep,"global_step":global_step,"updates":updates,
                "sr_window":float(np.mean(reward.hist)) if len(reward.hist) else None,"max_reward_identity_diff":float(max_identity_err),
                "max_step_sum_identity_diff":float(max_step_identity_err),"zero_service_count":int(zero_service_count),"learning_rate":float(lr_now),
                "expected_learning_rate":float(expected_lr),"lr_param_groups":actual_lrs,"ppo_f":True},indent=2)); os.replace(tmp,out/"training_state.json")
            def _acopy(srcp,dstp):
                dstp=Path(dstp); tmp=dstp.with_name(dstp.name+f".tmp.{os.getpid()}"); shutil.copy2(srcp,tmp); os.replace(tmp,dstp)
            if ep%500==0:
                prev=out/"prev.pt"
                if prev.exists(): prev.unlink()
                _acopy(out/"last.pt",prev); _acopy(out/"last.pt",out/f"stage_{ep}.pt")
            if ep%1000==0:
                mdir=out/"checkpoints"; mdir.mkdir(exist_ok=True); _acopy(out/"last.pt",mdir/f"milestone_{ep}.pt")
                try:
                    all_rows=[json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out/f"stage_stats_ep{ep}.json").write_text(json.dumps(tp.stage_stats(all_rows,"K11-A","ppo"),indent=2))
                except Exception as e: print(f"[stage_stats warning] {type(e).__name__}: {e}",flush=True)
    if len(ppo_buf)>0:
        uid=updates+1; eps_m=ppo_transition_episodes[-len(ppo_buf):] if ppo_transition_episodes else [args.episodes]
        ctxd={"update_id":uid,"rollout_id":uid,"global_env_step":global_step,"episode_start":min(eps_m) if eps_m else -1,"episode_end":max(eps_m) if eps_m else -1,"ep":int(args.episodes),"done_flag":True}
        last=pp.ppo_update_ppof(ag,ppo_buf,device,cfg,ctxd); updates+=1; upd_f.write(json.dumps(last,default=str)+"\n"); upd_f.flush()
        (out/"final_residual_update.json").write_text(json.dumps({"episode":args.episodes,**{k:str(v) for k,v in last.items()}},indent=2,default=str))
        lr_now=float(ag["opt"].param_groups[0]["lr"])
        save_ckpt(out/"last.pt",ag,cfg,args.episodes,global_step,updates,perm,ptr,rng,perm_rng,ppo_buf,reward.hist,state_dim,pred_sha,{"order":sc.EXPERT_ORDER,"q_sr":q_sr.tolist(),"q_f1":q_f1.tolist(),"prior_path":qt["prior_path"],"prior_sha256":qt["prior_sha256"]})
        for pth in [out/f"stage_{args.episodes}.pt",out/"checkpoints"/f"milestone_{args.episodes}.pt"]:
            if pth.exists(): shutil.copy2(out/"last.pt",pth)
        tmp=out/"training_state.json.tmp"; tmp.write_text(json.dumps({"task_key":TASK_KEY,"task_name":TASK_NAME,"algorithm":"ppo","episode":args.episodes,"global_step":global_step,"updates":updates,"final_residual_update":True,"lr":lr_now},indent=2)); os.replace(tmp,out/"training_state.json")
    hist.close(); upd_f.close(); final_audit=ppo_buf.audit(); (out/"final_buffer_audit.json").write_text(json.dumps(final_audit,indent=2))
    wall=time.time()-run_start_epoch
    summary={"experiment":sc.EXP,"task_key":TASK_KEY,"task_name":TASK_NAME,"variant_key":"F","algorithm":"ppo","episodes":args.episodes,"final_episode":args.episodes,
             "state_dim":state_dim,"hidden_dims":[256,256],"lr_mode":cfg["lr_mode"],"lr_start":LR_START,"lr_end":LR_END,"fixed_lr":None,"dominance_mask":False,
             "reward_family":"K10","alpha":K10_ALPHA,"beta":K10_BETA,"lambda_hist":0.0,"d_ref_ms":D_REF_MS,"gamma":1.0,"seed":args.seed,
             "max_reward_identity_diff":float(max_identity_err),"max_step_sum_identity_diff":float(max_step_identity_err),"zero_service_count":int(zero_service_count),
             "n_updates":int(updates),"final_buffer_audit":final_audit,"elapsed_sec":float(wall+cum_before),"elapsed_this_process_sec":float(wall),
             "ep_per_min":float((args.episodes-start_ep)/wall*60.0) if wall>0 else None,"lr_anomalies":lr_anomalies,"lr_consistency_ok":len(lr_anomalies)==0,"smoke":bool(args.smoke),"ppo_f":ppo_f_meta}
    (out/"training_summary.json").write_text(json.dumps(summary,indent=2))
    rm=sc.read_json(out/"run_meta.json",{}) or {}; rm.update({"status":"done","finished_at":sc.now_bjt(),"finished_epoch":time.time(),"updates":int(updates),"global_step":int(global_step),"elapsed_sec":float(wall+cum_before)}); sc.write_json_atomic(out/"run_meta.json",rm)
    st=sc.read_json(out/"status_runtime.json",{}) or {}; st.update({"time":sc.now_bjt(),"epoch":time.time(),"status":"done","percent":100.0,"eta_sec":0.0,"episode":int(args.episodes),"learning_rate":lr_for_ep(args.episodes)}); sc.write_json_atomic(out/"status_runtime.json",st); sc.write_json_atomic(sc.OPS/f"status_runtime_{TASK_KEY}.json",st)
    (out/"DONE").write_text("ok\n")
    print(f"DONE {TASK_NAME} eps={args.episodes} updates={updates} elapsed={wall:.1f}s",flush=True)
if __name__=="__main__": main()
