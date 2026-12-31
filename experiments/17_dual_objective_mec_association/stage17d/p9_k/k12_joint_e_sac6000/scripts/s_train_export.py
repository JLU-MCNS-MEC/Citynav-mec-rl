#!/usr/bin/env python3
"""Stage1/2 export for K12-Joint-E-SAC6000: full 6000-episode per-episode CSV.GZ, M100/M150/M200 rolling
data, update stats/sample, per-500 resource/energy stats, checkpoint manifest and prefix verification."""
from __future__ import annotations
import csv, gzip, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT

ALGO="sac_hybrid"; LABEL="SAC-Hybrid"
HIST=Path(dc.CONFIG["algorithms"][ALGO]["run_dir"])/"history.jsonl"

def load_rows(path=None,cutoff=None):
    rows=[]
    with open(path or HIST,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: r=json.loads(ln)
            except Exception: continue
            if cutoff is not None and int(r.get("episode",0))>cutoff: continue
            rows.append(r)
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

def main():
    dc.ensure_dirs(); outd=ROOT/"training"; outd.mkdir(parents=True,exist_ok=True)
    rows=load_rows()
    eps=[int(r.get("episode",0)) for r in rows]
    if eps!=list(range(1,6001)):
        # allow partial export before completion only if flag? formal requires 6000
        print(json.dumps({"ok":False,"error":f"history episodes incomplete/duplicated: n={len(eps)} first={eps[:1]} last={eps[-1:]}","unique":len(set(eps))},ensure_ascii=False)); return 2
    # prefix verification vs source read-only history
    src_hist=Path(dc.CONFIG["algorithms"][ALGO]["source_history"])
    src_lines=src_hist.read_text(encoding="utf-8").splitlines()
    new_hist_lines=HIST.read_text(encoding="utf-8").splitlines()[:4000]
    prefix_ok=(src_lines==new_hist_lines and len(src_lines)==4000)
    import hashlib as _hl
    new_prefix_sha=_hl.sha256(("\n".join(new_hist_lines)+"\n").encode("utf-8")).hexdigest()
    dc.write_json_atomic(outd/"prefix_history_verify.json",{"time":dc.now_bjt(),"source_history":str(src_hist),
        "source_history_sha256":dc.sha256_file(src_hist),"new_prefix_lines_sha256":new_prefix_sha,"new_effective_prefix_lines_sha256":new_prefix_sha,
        "source_rows":len(src_lines),"new_prefix_rows":len(new_hist_lines),"prefix_identical":bool(prefix_ok),
        "source_sha_matches_config":dc.sha256_file(src_hist)==dc.CONFIG["algorithms"][ALGO]["source_history_sha256"],
        "new_episodes_rows":len(rows)-4000,"episodes_1_to_6000_unique_contiguous":True})
    if not prefix_ok: print("PREFIX_MISMATCH",flush=True); return 3
    # per-episode full CSV.GZ
    fields=["episode","task_id","task_index","task_order","round","round_pos","map","seed","success","failure","termination_reason",
      "navigation_steps","nav_steps","steps","service_attempt_count","completed_inference_count","valid_mec_service_count","T_i",
      "cumulative_e2e_ms","cumulative_latency_ms","avg_single_step_latency_ms","success_single_step_latency_ms","success_cumulative_e2e_ms",
      "episode_reward","actual_episode_reward","training_reward","formula_episode_reward","reward",
      "episode_reward_error","reward_identity_error","step_reward_sum","r_latency_sum","reward_components_terminal_sum",
      "history_sr_raw","history_sr_clipped","history_sr_effective","zero_service_task","no_feasible_mec_count","no_feasible_initial","no_feasible_after_action",
      "mean_power_w","std_power_w","min_power_w","max_power_w","power_p10_w","power_p25_w","power_p50_w","power_p75_w","power_p90_w","power_p95_w",
      "mean_bandwidth_hz","mean_bandwidth_mhz","std_bandwidth_hz","min_bandwidth_hz","max_bandwidth_hz","bandwidth_p10_hz","bandwidth_p25_hz","bandwidth_p50_hz","bandwidth_p75_hz","bandwidth_p90_hz","bandwidth_p95_hz",
      "power_sat90","power_sat95","power_sat99","bandwidth_sat90","bandwidth_sat95","bandwidth_sat99","joint_sat90","joint_sat95","joint_sat99","power_exact_max","bandwidth_exact_max","joint_exact_max",
      "mean_uplink_rate_bps","mean_uplink_latency_ms","mean_total_service_latency_ms","mean_service_latency_ms","mean_mec_inference_latency_ms","mean_uav_encoding_latency_ms",
      "resource_n_steps","resource_constraint_active_ratio","projection_flag_ratio","resource_constraint_active_steps","projection_flag_steps",
      "mean_transmission_energy_j","mean_hovering_energy_j","mean_encoding_energy_j","mean_total_service_energy_j","mean_motion_energy_j",
      "total_energy_j","energy_j","remaining_energy_j","battery_usage_ratio","energy_budget_violation_count","deadline_violation_count","invalid_mec_action_count",
      "max_node_share","max_expert_share","node_entropy_norm","expert_entropy_norm","action_entropy","model_selection","expert_selection_counts",
      "sac_alpha","alpha","alpha_pre","alpha_clamp_high","alpha_clamp_low","alpha_bound_hit","alpha_reward",
      "mec_entropy","power_entropy","bandwidth_entropy","entropy","total_entropy","entropy_after_update","entropy_gap","sac_target_entropy","entropy_regularization_term",
      "loss_q","loss_q1","loss_q2","loss_pi","loss_actor","loss_critic","loss_alpha","grad_q","grad_pi","td_error","td_error_q2","td_error_signed","critic_td_error",
      "mean_q","mean_q1","mean_q2","q_value","mean_target_q","mean_bellman_target","mean_q_nav","mean_q_lat","mean_q_joint","mean_r_nav","mean_r_lat",
      "target_updates","critic_updates","actor_updates","global_step","updates","update_count","replay_size","learning_rate","lr","lr_actor","lr_critic","lr_alpha",
      "history_sr_raw","action_entropy","exploration_flag_step_count","greedy_flag_step_count","exploration_flag_rate","epsilon",
      "route","episode_segment","episode_time_sec","cumulative_elapsed_sec","elapsed_sec","throughput_ep_per_min","smoke"]
    # dedupe preserve order
    seen=set(); fields=[x for x in fields if not (x in seen or seen.add(x))]
    pe=outd/"per_episode_sac_hybrid.csv.gz"; pe_csv=outd/"per_episode_sac_hybrid.csv"
    # write gz plus uncompressed CSV? GitHub requirement full history CSV or CSV.GZ; gz sufficient, also make plain CSV maybe ~10MB; fine keep gz only and maybe plain excluded? keep gz.
    with gzip.open(pe,"wt",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader()
        for r in rows:
            rr=dict(r); rr["mean_bandwidth_mhz"]=(float(r["mean_bandwidth_hz"])/1e6 if r.get("mean_bandwidth_hz") is not None else None)
            w.writerow({k:rr.get(k) for k in fields})
    # rolling CSVs for M100/M150/M200
    roll_meta={}
    for W in (100,150,200):
        data=roll(rows,W); rw=outd/f"rolling_m{W}_sac_hybrid.csv.gz"
        with gzip.open(rw,"wt",encoding="utf-8",newline="") as f:
            w=csv.writer(f); w.writerow(["episode","window","reward_mean","sr","sr_pct","success_single_step_latency_ms","sle_train","valid"])
            for r,(rv,sr,L,sle) in zip(rows,data):
                w.writerow([int(r["episode"]),W,rv,sr,(sr*100 if sr is not None else None),L,sle,(1 if rv is not None else 0)])
        roll_meta[W]={"path":str(rw.relative_to(ROOT)),"sha256":dc.sha256_file(rw),"rows":len(rows),"first_valid_episode":W}
    # update stats/sample
    upd_path=Path(dc.CONFIG["algorithms"][ALGO]["run_dir"])/"updates.jsonl.gz"
    key_stats=["loss_q","loss_q1","loss_q2","loss_pi","loss_alpha","td_error","critic_td_error","mean_q","mean_q1","mean_q2","alpha","entropy","entropy_gap","mec_entropy","power_entropy","bandwidth_entropy","grad_q","grad_pi","q_value"]
    sums={k:[] for k in key_stats}; clamp_hi=0; clamp_lo=0; n_clamp=0; n_upd=0; sampled=[]
    upd_fields=["update_id","episode","global_step","loss_q","loss_q1","loss_q2","loss_pi","loss_alpha","grad_q","grad_pi","td_error","td_error_q2","critic_td_error","mean_q","mean_q1","mean_q2","q_value","mean_target_q","alpha","alpha_pre","alpha_clamp_high","alpha_clamp_low","mec_entropy","power_entropy","bandwidth_entropy","entropy","entropy_gap","sac_target_entropy","entropy_regularization_term"]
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
                if r.get("alpha_clamp_high") is not None:
                    n_clamp+=1; clamp_hi+=1 if r["alpha_clamp_high"] else 0; clamp_lo+=1 if r.get("alpha_clamp_low") else 0
                if n_upd==1 or n_upd%100==0: sampled.append({k:r.get(k) for k in upd_fields})
    us={"algo":ALGO,"source":str(upd_path),"source_exists":upd_path.exists(),"n_updates_available":n_upd,"cutoff":6000,
        "summary":{k:({"n":len(v),"mean":float(np.mean(v)),"min":float(np.min(v)),"max":float(np.max(v))} if v else None) for k,v in sums.items()},
        "alpha_clamp_high_rate":(clamp_hi/n_clamp if n_clamp else None),"alpha_clamp_low_rate":(clamp_lo/n_clamp if n_clamp else None),
        "alpha_clamp_steps_observed":n_clamp,"time":dc.now_bjt()}
    dc.write_json_atomic(outd/"update_stats_sac_hybrid.json",us)
    usamp=outd/"update_sample_sac_hybrid.csv.gz"
    if sampled:
        with gzip.open(usamp,"wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=upd_fields,extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in sampled]
    # resource/energy per500 blocks raw means
    res_rows=[]
    for start in range(1,6001,500):
        br=[r for r in rows if start<=int(r["episode"])<start+500]
        def avg(key,pred=None):
            vals=[float(r[key]) for r in br if (pred is None or pred(r)) and isinstance(r.get(key),(int,float)) and math.isfinite(float(r[key]))]
            return float(np.mean(vals)) if vals else None
        sr=float(np.mean([1.0 if r.get("success") else 0.0 for r in br]))
        L=avg("avg_single_step_latency_ms",lambda r: r.get("success"))
        res_rows.append({"algorithm":ALGO,"block_start":start,"block_end":start+len(br)-1,"n":len(br),
            "reward_mean":avg("episode_reward"),"sr":sr,"success_single_step_latency_ms":L,
            "sle_train":(sr*(1-0.9*L/400.0)) if L is not None else None,
            "mean_power_w":avg("mean_power_w"),"mean_bandwidth_mhz":(avg("mean_bandwidth_hz")/1e6 if avg("mean_bandwidth_hz") else None),
            "power_sat95":avg("power_sat95"),"bandwidth_sat95":avg("bandwidth_sat95"),"joint_sat95":avg("joint_sat95"),
            "joint_exact_max":avg("joint_exact_max"),"max_node_share":avg("max_node_share"),"expert_entropy_norm":avg("expert_entropy_norm"),
            "mean_total_service_energy_j":avg("mean_total_service_energy_j"),"mean_transmission_energy_j":avg("mean_transmission_energy_j"),
            "total_energy_j":avg("total_energy_j"),"remaining_energy_j":avg("remaining_energy_j"),"sac_alpha":avg("sac_alpha"),"td_error":avg("td_error")})
    dc.write_csv(outd/"resource_energy_stats_sac_hybrid.csv",res_rows)
    # checkpoint manifest (server-side full checkpoints + source)
    ck_manifest={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":ALGO,"source_original":dc.CONFIG["algorithms"][ALGO]["source_checkpoint"],
                 "source_original_sha256":dc.CONFIG["algorithms"][ALGO]["source_checkpoint_sha256"],
                 "note":"Large checkpoints/replay buffers remain server-side only; repository records path/size/SHA256.","checkpoints":{}}
    for ep in [3500,4000,4500,5000,5500,6000]:
        ent=dc.ckpt_entry(ALGO,ep); p=Path(ent["path"])
        ck_manifest["checkpoints"][f"ep{ep}"]={"episode":ep,"experiment":ent.get("experiment"),"path":str(p),"exists":p.exists(),
            "size_bytes":p.stat().st_size if p.exists() else None,"sha256":dc.sha256_file(p) if p.exists() else None,
            "chain_note":ent.get("chain_note"),"in_original_source_run":ent.get("experiment")=="K12-Joint-E"}
    for nm in ("last.pt","resume_origin.json","resume_load_report.json","effective_config.json","DONE"):
        p=Path(dc.CONFIG["algorithms"][ALGO]["run_dir"])/nm
        ck_manifest[nm]={"path":str(p),"exists":p.exists(),"size_bytes":p.stat().st_size if p.exists() else None,"sha256":dc.sha256_file(p) if p.exists() else None}
    dc.write_json_atomic(outd/"checkpoint_manifest.json",ck_manifest)
    man={"time":dc.now_bjt(),"experiment":dc.EXP,"algo":ALGO,"label":LABEL,"history_rows":len(rows),"episodes":"1..6000 contiguous unique",
         "prefix_4000_identical_to_source":True,"source_history":str(src_hist),"source_history_sha256":dc.sha256_file(src_hist),
         "files":{"per_episode_csv_gz":{"path":str(pe.relative_to(ROOT)),"sha256":dc.sha256_file(pe),"bytes":pe.stat().st_size},
                  "rolling_csv_gz":roll_meta,"update_stats_json":str((outd/"update_stats_sac_hybrid.json").relative_to(ROOT)),
                  "update_sample_csv_gz":(str(usamp.relative_to(ROOT)) if sampled else None),
                  "resource_energy_stats_csv":str((outd/"resource_energy_stats_sac_hybrid.csv").relative_to(ROOT)),
                  "checkpoint_manifest":str((outd/"checkpoint_manifest.json").relative_to(ROOT))},
         "missing_training_fields_note":"Training history does not contain per-episode mean MEC inference latency or UAV encoding latency fields (not saved historically); not fabricated/interpolated. Val-Seen step logs contain exact latency components."}
    dc.write_json_atomic(outd/"export_manifest.json",man)
    print(json.dumps({"ok":True,"rows":len(rows),"updates":n_upd,"prefix_identical":prefix_ok,"files":man["files"]},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
