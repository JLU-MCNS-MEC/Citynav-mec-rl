#!/usr/bin/env python3
"""Stage1A/1B/2 export for K12-Joint-E-Branch-6000: full 6000-episode per-algorithm CSV.GZ,
M100/M150/M200 rolling data, update stats/sample, per-500 resource/energy stats, prefix verification,
12-candidate checkpoint manifest with full state metadata."""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
JCO=__import__('j_common')
HIST={a:Path(dc.CONFIG["algorithms"][a]["run_dir"])/"history.jsonl" for a in dc.ALGOS}

def load_rows(path):
    rows=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r:int(r.get("episode",0)))
    return rows

def roll(rows,W):
    n=len(rows); out=[]
    for i in range(n):
        if i+1<W: out.append((None,None,None,None)); continue
        sl=rows[i+1-W:i+1]
        rew=[float(r.get("episode_reward",r.get("actual_episode_reward"))) for r in sl]
        sr=float(np.mean([1.0 if r.get("success") else 0.0 for r in sl]))
        lats=[float(r["avg_single_step_latency_ms"]) for r in sl if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
        L=float(np.mean(lats)) if lats else None
        sle=(sr*(1.0-0.9*L/400.0)) if L is not None else None
        out.append((float(np.mean(rew)),sr,L,sle))
    return out

FIELDS=["episode","task_id","task_index","task_order","round","round_pos","map","seed","success","failure","termination_reason",
 "navigation_steps","nav_steps","steps","service_attempt_count","completed_inference_count","valid_mec_service_count","T_i",
 "cumulative_e2e_ms","cumulative_latency_ms","avg_single_step_latency_ms","success_single_step_latency_ms","success_cumulative_e2e_ms",
 "episode_reward","actual_episode_reward","training_reward","formula_episode_reward","reward","reward_identity_error","step_reward_sum",
 "history_sr_raw","history_sr_clipped","history_sr_effective","zero_service_task","no_feasible_mec_count","no_feasible_initial","no_feasible_after_action",
 "mean_power_w","std_power_w","min_power_w","max_power_w","power_p10_w","power_p25_w","power_p50_w","power_p75_w","power_p90_w","power_p95_w",
 "mean_bandwidth_hz","mean_bandwidth_mhz","std_bandwidth_hz","min_bandwidth_hz","max_bandwidth_hz","bandwidth_p10_hz","bandwidth_p25_hz","bandwidth_p50_hz","bandwidth_p75_hz","bandwidth_p90_hz","bandwidth_p95_hz",
 "power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max",
 "mean_uplink_rate_bps","mean_uplink_latency_ms","mean_service_latency_ms","mean_mec_inference_latency_ms","mean_uav_encoding_latency_ms",
 "resource_n_steps","resource_constraint_active_ratio","projection_flag_ratio","resource_constraint_active_steps","projection_flag_steps",
 "mean_transmission_energy_j","mean_hovering_energy_j","mean_encoding_energy_j","mean_total_service_energy_j","mean_motion_energy_j",
 "total_energy_j","energy_j","remaining_energy_j","battery_usage_ratio","energy_budget_violation_count","deadline_violation_count","invalid_mec_action_count",
 "max_node_share","max_expert_share","node_entropy_norm","expert_entropy_norm","action_entropy","model_selection","expert_selection_counts","mec_selection_counts",
 "epsilon","exploration_flag_step_count","greedy_flag_step_count","exploration_flag_rate",
 "power_selection_counts","bandwidth_selection_counts","power_selection_entropy","bandwidth_selection_entropy","joint_action_count_episode","joint_action_entropy_episode",
 "joint_action_coverage_episode","feasible_action_coverage_episode","feasible_action_union_count_episode",
 "q_mean","q_std","q_min","q_max","q_abs_max","q_action_range","mean_q","mean_target_q","td_error","td_error_signed","td_error_abs_mean","td_error_p95",
 "online_target_action_agreement_rate","online_target_mae_feasible","online_target_selected_mae","online_target_mae_all","online_target_max_action_gap_mean",
 "q_target_mean_feasible","q_target_min_feasible","q_target_max_feasible","q_online_mean_feasible_next","q_online_min_feasible_next","q_online_max_feasible_next",
 "loss_q","grad_q","grad_body","grad_value_head","grad_mec_adv_head","grad_power_adv_head","grad_bw_adv_head",
 "value_head_mean","value_head_std","value_head_min","value_head_max","mec_adv_mean","mec_adv_std","mec_adv_abs_max",
 "power_adv_mean","power_adv_std","power_adv_abs_max","bandwidth_adv_mean","bandwidth_adv_std","bandwidth_adv_abs_max",
 "critic_updates","target_updates","global_step","updates","update_count","replay_size","learning_rate","lr","lr_actor","lr_critic",
 "route","episode_segment","episode_time_sec","cumulative_elapsed_sec","elapsed_sec","throughput_ep_per_min","smoke"]
# make order deterministic unique
seen=set(); FIELDS=[x for x in FIELDS if not (x in seen or seen.add(x))]

def export_algo(a):
    outd=ROOT/"training"; outd.mkdir(parents=True,exist_ok=True)
    rows=load_rows(HIST[a]); eps=[int(r.get("episode",0)) for r in rows]
    cfg=dc.CONFIG["algorithms"][a]; start_ep=int(cfg.get("start_episode",0))
    if len(rows)!=6000 or eps!=list(range(1,6001)):
        raise RuntimeError(f"{a}: history must be 6000 contiguous unique rows, got n={len(rows)} first={eps[:1]} last={eps[-1:]}")
    # prefix / mapping verify
    mapping=JCO.load_mapping(); map_by=JCO.mapping_for_episode(mapping)
    seq_map_ok=all(str(rows[i].get("task_id"))==str(map_by[i+1]["task_id"]) for i in range(6000))
    prefix_info={}
    if a=="ddqn_branch":
        src=Path(cfg["source_history"]); src_lines=src.read_text(encoding="utf-8").splitlines(); cur_lines=HIST[a].read_text(encoding="utf-8").splitlines()[:4000]
        prefix_info={"source_history":str(src),"source_history_sha256":dc.sha256_file(src),"source_rows":len(src_lines),
          "new_prefix_rows":len(cur_lines),"prefix_identical":bool(src_lines==cur_lines),"source_sha_matches_config":dc.sha256_file(src)==cfg["source_history_sha256"]}
        if not prefix_info["prefix_identical"]: raise RuntimeError("ddqn prefix history not identical to source")
    else:
        prefix_info={"fresh_from_ep0":True,"history_episodes_1_to_6000_unique":True,"seq_map_ok":seq_map_ok}
    dc.write_json_atomic(outd/f"prefix_history_verify_{a}.json",{"time":dc.now_bjt(),"algorithm":a,"history":str(HIST[a]),"rows":len(rows),
       "episodes_unique_contiguous_1_6000":True,"task_order_matches_mapping_6000":seq_map_ok,**prefix_info})
    # per-episode
    pe=outd/f"per_episode_{a}.csv.gz"
    with gzip.open(pe,"wt",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore"); w.writeheader()
        for r in rows:
            rr=dict(r); rr["mean_bandwidth_mhz"]=(float(r["mean_bandwidth_hz"])/1e6 if r.get("mean_bandwidth_hz") is not None else None)
            rr["mec_selection_counts"]=json.dumps(r.get("model_selection",[]))
            w.writerow({k:rr.get(k) for k in FIELDS})
    # rolling
    roll_meta={}
    for W in (100,150,200):
        data=roll(rows,W); rw=outd/f"rolling_m{W}_{a}.csv.gz"
        with gzip.open(rw,"wt",encoding="utf-8",newline="") as f:
            w=csv.writer(f); w.writerow(["episode","window","reward_mean","sr","sr_pct","success_single_step_latency_ms","sle_train","valid"])
            for r,(rv,sr,L,sle) in zip(rows,data):
                w.writerow([int(r["episode"]),W,rv,sr,(sr*100 if sr is not None else None),L,sle,(1 if rv is not None else 0)])
        roll_meta[W]={"path":str(rw.relative_to(ROOT)),"sha256":dc.sha256_file(rw),"rows":len(rows),"first_valid_episode":W}
    # update stats/sample
    upd_path=Path(cfg["run_dir"])/"updates.jsonl.gz"
    key_stats=["loss_q","td_error","td_error_signed","td_error_abs_mean","td_error_p95","mean_q","mean_target_q","grad_q","q_action_range","q_mean","q_std","q_abs_max","q_min","q_max",
               "online_target_action_agreement_rate","online_target_mae_feasible","online_target_selected_mae","online_target_max_action_gap_mean","grad_body","grad_value_head","grad_mec_adv_head","grad_power_adv_head","grad_bw_adv_head"]
    sums={k:[] for k in key_stats}; n_upd=0; sampled=[]; target_sync_count=0
    upd_fields=["update_id","episode","global_step","loss_q","grad_q","td_error","td_error_signed","td_error_abs_mean","td_error_p95","mean_q","mean_target_q","q_action_range","q_mean","q_std","q_abs_max","q_min","q_max",
                "online_target_action_agreement_rate","online_target_mae_feasible","online_target_selected_mae","online_target_mae_all","online_target_max_action_gap_mean",
                "q_target_mean_feasible","q_target_min_feasible","q_target_max_feasible","batch_joint_action_unique_count","batch_joint_action_coverage","batch_feasible_action_coverage",
                "target_mode_ddqn","target_synced_this_update","critic_updates","target_updates","grad_body","grad_value_head","grad_mec_adv_head","grad_power_adv_head","grad_bw_adv_head"]
    if upd_path.exists():
        with gzip.open(upd_path,"rt",encoding="utf-8",errors="replace") as f:
            for ln in f:
                ln=ln.strip()
                if not ln: continue
                try: r=json.loads(ln)
                except Exception: continue
                n_upd+=1
                for k in key_stats:
                    v=r.get(k)
                    if isinstance(v,(int,float)) and math.isfinite(float(v)): sums[k].append(float(v))
                if r.get("target_synced_this_update"): target_sync_count+=1
                if n_upd==1 or n_upd%100==0: sampled.append({k:r.get(k) for k in upd_fields})
    us={"algo":a,"label":dc.LABELS[a],"source":str(upd_path),"source_exists":upd_path.exists(),"n_updates_available":n_upd,"cutoff":6000,
        "summary":{k:({"n":len(v),"mean":float(np.mean(v)),"min":float(np.min(v)),"max":float(np.max(v))} if v else None) for k,v in sums.items()},
        "target_sync_count_new_run":target_sync_count,"time":dc.now_bjt()}
    dc.write_json_atomic(outd/f"update_stats_{a}.json",us)
    usamp=outd/f"update_sample_{a}.csv.gz"
    if sampled:
        with gzip.open(usamp,"wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=upd_fields,extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in sampled]
    # per500 resource/energy
    res_rows=[]
    for start in range(1,6001,500):
        br=[r for r in rows if start<=int(r["episode"])<start+500]
        def avg(key,pred=None):
            vals=[float(r[key]) for r in br if (pred is None or pred(r)) and isinstance(r.get(key),(int,float)) and math.isfinite(float(r[key]))]
            return float(np.mean(vals)) if vals else None
        sr=float(np.mean([1.0 if r.get("success") else 0.0 for r in br]))
        L=avg("avg_single_step_latency_ms",lambda r: r.get("success"))
        res_rows.append({"algorithm":a,"Algorithm":dc.LABELS[a],"block_start":start,"block_end":start+len(br)-1,"n":len(br),
            "reward_mean":avg("episode_reward"),"sr":sr,"sr_pct":sr*100,"success_single_step_latency_ms":L,
            "sle_train":(sr*(1-0.9*L/400.0)) if L is not None else None,
            "mean_power_w":avg("mean_power_w"),"mean_bandwidth_mhz":(avg("mean_bandwidth_hz")/1e6 if avg("mean_bandwidth_hz") else None),
            "power_sat95":avg("power_sat95"),"bandwidth_sat95":avg("bandwidth_sat95"),"joint_sat95":avg("joint_sat95"),
            "joint_exact_max":avg("joint_exact_max"),"max_node_share":avg("max_node_share"),"expert_entropy_norm":avg("expert_entropy_norm"),
            "mean_total_service_energy_j":avg("mean_total_service_energy_j"),"mean_transmission_energy_j":avg("mean_transmission_energy_j"),
            "total_energy_j":avg("total_energy_j"),"remaining_energy_j":avg("remaining_energy_j"),"td_error":avg("td_error"),"mean_q":avg("q_mean"),
            "epsilon":avg("epsilon"),"loss_q":avg("loss_q")})
    dc.write_csv(outd/f"resource_energy_stats_{a}.csv",res_rows)
    return {"algorithm":a,"rows":len(rows),"prefix":prefix_info,"seq_map_ok":seq_map_ok,"updates":n_upd,"target_sync_new":target_sync_count,
            "files":{"per_episode_csv_gz":{"path":str(pe.relative_to(ROOT)),"sha256":dc.sha256_file(pe),"bytes":pe.stat().st_size},
                     "rolling_csv_gz":roll_meta,"update_stats_json":str((outd/f"update_stats_{a}.json").relative_to(ROOT)),
                     "update_sample_csv_gz":(str(usamp.relative_to(ROOT)) if sampled else None),
                     "resource_energy_stats_csv":str((outd/f"resource_energy_stats_{a}.csv").relative_to(ROOT))}}

def checkpoint_manifest(algos=None):
    algos=list(algos or dc.ALGOS)
    outd=ROOT/"training"; ckm={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithms":algos,
      "candidates_episodes":dc.EPS,"note":"Large checkpoints/replay buffers remain server-side only; repo records path/size/SHA256/state metadata.","checkpoints":{}}
    for a in algos:
        ckm["checkpoints"][a]={}
        for ep in dc.EPS:
            ent=dc.ckpt_entry(a,ep); p=Path(ent["path"])
            rec={"algorithm":a,"Algorithm":dc.LABELS[a],"episode":int(ep),"experiment":ent.get("experiment"),"path":str(p),
                 "exists":p.exists(),"size_bytes":p.stat().st_size if p.exists() else None,"sha256":dc.sha256_file(p) if p.exists() else None,
                 "chain_note":ent.get("chain_note"),"effective_config":ent.get("effective_config"),
                 "effective_config_sha256":dc.sha256_file(ent.get("effective_config")) if ent.get("effective_config") and Path(ent.get("effective_config")).exists() else None}
            if p.exists():
                try:
                    ck=torch.load(str(p),map_location="cpu",weights_only=False)
                    pol=ck.get("policy") or {}; opt=ck.get("optimizers") or {}; rep=ck.get("replay") or {}; ns=ck.get("nstep") or {}
                    rec["state"]={"schema":ck.get("schema"),"experiment":ck.get("experiment"),"algorithm":ck.get("algorithm"),"task_id":ck.get("task_id"),
                      "episode":int(ck.get("episode",-1)),"global_step":int(ck.get("global_step",-1)),"updates":int(ck.get("updates",-1)),
                      "policy_keys":sorted(pol.keys()),"optimizer_keys":sorted(opt.keys()),"counters":ck.get("counters"),
                      "replay_size":int(rep.get("size",-1)),"replay_ptr":int(rep.get("ptr",-1)),"nstep_n":(ns.get("n") if isinstance(ns,dict) else None),
                      "hist_sr_len":len(ck.get("hist_sr") or []),"rng_state_keys":sorted((ck.get("rng_state") or {}).keys()),
                      "epsilon_at_episode":ck.get("epsilon_at_episode"),"lr_at_episode":ck.get("lr_at_episode"),
                      "double_dqn":(ck.get("config") or {}).get("double_dqn"),"standard_dqn":(ck.get("config") or {}).get("standard_dqn"),
                      "recoverable_state_complete":bool(pol and opt and rep and ns and ck.get("rng_state") and ck.get("hist_sr") is not None)}
                    rec["recoverable_state_complete"]=rec["state"]["recoverable_state_complete"]
                except Exception as e:
                    rec["load_error"]=str(e); rec["recoverable_state_complete"]=False
            ckm["checkpoints"][a][f"ep{ep}"]=rec
        # last + metadata files
        ckm[a]={"run_dir":str(dc.CONFIG["algorithms"][a]["run_dir"]),"files":{}}
        for nm in ("last.pt","DONE","effective_config.json","resume_origin.json","resume_load_report.json","fresh_origin.json"):
            p=Path(dc.CONFIG["algorithms"][a]["run_dir"])/nm
            ckm[a]["files"][nm]={"path":str(p),"exists":p.exists(),"size_bytes":p.stat().st_size if p.exists() else None,"sha256":dc.sha256_file(p) if p.exists() else None}
    dc.write_json_atomic(outd/"checkpoint_manifest.json",ckm)
    for a in algos:
        dc.write_json_atomic(outd/f"checkpoint_manifest_{a}.json",{"time":ckm["time"],"experiment":dc.EXP,"algorithms":[a],"candidates_episodes":dc.EPS,
          "note":ckm["note"],"checkpoints":{a:ckm["checkpoints"][a]},a:ckm[a]})
    return ckm

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm",choices=dc.ALGOS+["all"],default="all"); args=ap.parse_args()
    dc.ensure_dirs(); algos=dc.ALGOS if args.algorithm=="all" else [args.algorithm]
    rs={a:export_algo(a) for a in algos}; ckm=checkpoint_manifest(algos)
    prev=dc.read_json(ROOT/"training/export_manifest.json",{}) or {}
    all_rs=dict(prev.get("algorithms") or {}); all_rs.update(rs)
    man={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithms":all_rs,"last_exported_algorithms":algos,"checkpoint_manifest":str((ROOT/"training/checkpoint_manifest.json").relative_to(ROOT)),
         "missing_training_fields_note":"Training history does not contain per-episode mean MEC inference latency or UAV encoding latency fields (not saved historically); not fabricated/interpolated. Val-Seen step logs contain exact latency components."}
    dc.write_json_atomic(ROOT/"training/export_manifest.json",man)
    print(json.dumps({"ok":True,"rows":{a:rs[a]["rows"] for a in rs},"updates":{a:rs[a]["updates"] for a in rs},"checkpoints":{a:{e:(ckm['checkpoints'][a][e].get('exists'),ckm['checkpoints'][a][e].get('sha256','')[:12]) for e in [f'ep{x}' for x in dc.EPS]} for a in algos}},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
