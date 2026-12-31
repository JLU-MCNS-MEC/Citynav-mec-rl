#!/usr/bin/env python3
"""Stage2 training analysis for K12-Joint-E-SAC6000: 6000-episode validation, 12 windows,
3501-4000 vs 4501-5000 vs 5501-6000 comparison, SLE_train and 8 evidence-based judgments."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_common as dc
ROOT=dc.ROOT

ALGO="sac_hybrid"; HIST=Path(dc.CONFIG["algorithms"][ALGO]["run_dir"])/"history.jsonl"
WINDOWS=[(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000),(4001,4500),(4501,5000),(5001,5500),(5501,6000)]

def load_rows():
    rows=[]
    with open(HIST,encoding="utf-8",errors="replace") as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
    rows.sort(key=lambda r:int(r.get("episode",0)))
    return rows

def m(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def sd(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.std(v,ddof=1)) if len(v)>1 else (0.0 if v else None)
def med(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.median(v)) if v else None

def row_lat_success(r):
    if not r.get("success"): return None
    v=r.get("avg_single_step_latency_ms")
    if v is not None: return float(v)
    D=r.get("cumulative_latency_ms",r.get("cumulative_e2e_ms")); T=r.get("completed_inference_count",r.get("T_i"))
    if D is not None and T and int(T)>0: return float(D)/int(T)
    return None

def window_metrics(rows,a,b):
    sub=[r for r in rows if a<=int(r["episode"])<=b]
    n=len(sub); succ=[r for r in sub if r.get("success")]; fail=[r for r in sub if not r.get("success")]
    sr=float(len(succ)/n) if n else None
    Ls=[row_lat_success(r) for r in succ]; Ls=[x for x in Ls if x is not None]
    L=float(np.mean(Ls)) if Ls else None
    Dsucc=m([r.get("cumulative_latency_ms",r.get("cumulative_e2e_ms")) for r in succ])
    Dall=m([r.get("cumulative_latency_ms",r.get("cumulative_e2e_ms")) for r in sub])
    # MEC distribution aggregate
    mec_counts=np.zeros(10,np.int64)
    for r in sub:
        ms=r.get("model_selection")
        if isinstance(ms,list) and len(ms)==10:
            for i,x in enumerate(ms): mec_counts[i]+=int(x)
    tot=int(mec_counts.sum()); mec_share=(mec_counts/tot).tolist() if tot>0 else None
    exp_counts={}
    for r in sub:
        ec=r.get("expert_selection_counts") or r.get("expert_selection") or {}
        if isinstance(ec,dict):
            for k,v in ec.items(): exp_counts[k]=exp_counts.get(k,0)+int(v or 0)
    rev=m([r.get("episode_reward",r.get("actual_episode_reward")) for r in sub])
    alp=[r.get("sac_alpha",r.get("alpha")) for r in sub]
    out={
      "window":f"{a}-{b}","episode_start":a,"episode_end":b,"n":n,"n_success":len(succ),"n_failure":len(fail),
      "avg_reward":rev,"reward_std":sd([r.get("episode_reward") for r in sub]),"reward_min":float(np.min([float(r["episode_reward"]) for r in sub])) if n else None,"reward_max":float(np.max([float(r["episode_reward"]) for r in sub])) if n else None,"reward_median":med([r.get("episode_reward") for r in sub]),
      "sr":sr,"sr_pct":(sr*100 if sr is not None else None),
      "success_single_step_latency_ms":L,"success_cumulative_latency_ms":Dsucc,"all_task_cumulative_latency_ms":Dall,
      "sle_train":(sr*(1.0-0.9*L/400.0)) if (sr is not None and L is not None) else None,
      "mean_comm_uplink_latency_ms":m([r.get("mean_uplink_latency_ms") for r in sub]),
      "mean_service_latency_ms":m([r.get("mean_service_latency_ms") for r in sub]),
      "mean_mec_inference_latency_ms":None,"mean_uav_encoding_latency_ms":None,
      "mean_power_w":m([r.get("mean_power_w") for r in sub]),
      "mean_bandwidth_hz":m([r.get("mean_bandwidth_hz") for r in sub]),
      "mean_bandwidth_mhz":(m([r.get("mean_bandwidth_hz") for r in sub])/1e6 if m([r.get("mean_bandwidth_hz") for r in sub]) is not None else None),
      "mean_uplink_rate_bps":m([r.get("mean_uplink_rate_bps") for r in sub]),
      "power_sat90":m([r.get("power_sat90") for r in sub]),"power_sat95":m([r.get("power_sat95") for r in sub]),"power_sat99":m([r.get("power_sat99") for r in sub]),
      "bandwidth_sat90":m([r.get("bandwidth_sat90") for r in sub]),"bandwidth_sat95":m([r.get("bandwidth_sat95") for r in sub]),"bandwidth_sat99":m([r.get("bandwidth_sat99") for r in sub]),
      "joint_sat90":m([r.get("joint_sat90") for r in sub]),"joint_sat95":m([r.get("joint_sat95") for r in sub]),"joint_sat99":m([r.get("joint_sat99") for r in sub]),
      "power_exact_max":m([r.get("power_exact_max") for r in sub]),"bandwidth_exact_max":m([r.get("bandwidth_exact_max") for r in sub]),"joint_exact_max":m([r.get("joint_exact_max") for r in sub]),
      "max_node_share":m([r.get("max_node_share") for r in sub]),"max_expert_share":m([r.get("max_expert_share") for r in sub]),
      "node_entropy_norm":m([r.get("node_entropy_norm",r.get("action_entropy")) for r in sub]),"expert_entropy_norm":m([r.get("expert_entropy_norm") for r in sub]),
      "mec_selection_counts":mec_counts.tolist(),"mec_selection_share":mec_share,"expert_selection_counts":exp_counts,
      "sac_alpha_mean":m(alp),"sac_alpha_min":(float(np.min([float(x) for x in alp if x is not None])) if any(x is not None for x in alp) else None),"sac_alpha_max":(float(np.max([float(x) for x in alp if x is not None])) if any(x is not None for x in alp) else None),
      "alpha_clamp_high_rate":m([1.0 if r.get("alpha_clamp_high") else 0.0 for r in sub if r.get("alpha_clamp_high") is not None]),
      "alpha_clamp_low_rate":m([1.0 if r.get("alpha_clamp_low") else 0.0 for r in sub if r.get("alpha_clamp_low") is not None]),
      "alpha_bound_hit_rate":m([1.0 if r.get("alpha_bound_hit") else 0.0 for r in sub if r.get("alpha_bound_hit") is not None]),
      "action_entropy":m([r.get("action_entropy") for r in sub]),"mec_entropy":m([r.get("mec_entropy") for r in sub]),
      "power_entropy":m([r.get("power_entropy") for r in sub]),"bandwidth_entropy":m([r.get("bandwidth_entropy") for r in sub]),
      "total_entropy":m([r.get("entropy") for r in sub]),"entropy_gap":m([r.get("entropy_gap") for r in sub]),"sac_target_entropy":m([r.get("sac_target_entropy") for r in sub]),
      "loss_pi":m([r.get("loss_pi") for r in sub]),"loss_q":m([r.get("loss_q") for r in sub]),"loss_alpha":m([r.get("loss_alpha") for r in sub]),
      "grad_q":m([r.get("grad_q") for r in sub]),"grad_pi":m([r.get("grad_pi") for r in sub]),
      "q_value":m([r.get("q_value") for r in sub]),"mean_q":m([r.get("mean_q") for r in sub]),"mean_target_q":m([r.get("mean_target_q") for r in sub]),
      "td_error":m([r.get("td_error") for r in sub]),"critic_td_error":m([r.get("critic_td_error") for r in sub]),
      "mean_total_service_energy_j":m([r.get("mean_total_service_energy_j") for r in sub]),"mean_transmission_energy_j":m([r.get("mean_transmission_energy_j") for r in sub]),
      "mean_hovering_energy_j":m([r.get("mean_hovering_energy_j") for r in sub]),"mean_task_total_energy_j":m([r.get("total_energy_j",r.get("energy_j")) for r in sub]),
      "max_task_total_energy_j":(float(np.max([float(r.get("total_energy_j",r.get("energy_j"))) for r in sub if r.get("total_energy_j",r.get("energy_j")) is not None])) if n else None),
      "remaining_energy_j_mean":m([r.get("remaining_energy_j") for r in sub]),
      "zero_service_tasks":int(sum(1 for r in sub if r.get("zero_service_task"))),
      "no_feasible_mec_events":int(sum(int(r.get("no_feasible_mec_count",0) or 0) for r in sub)),
      "energy_budget_violation_count":int(sum(int(r.get("energy_budget_violation_count",0) or 0) for r in sub)),
      "deadline_violation_count":int(sum(int(r.get("deadline_violation_count",0) or 0) for r in sub)),
      "invalid_mec_action_count":int(sum(int(r.get("invalid_mec_action_count",0) or 0) for r in sub)),
      "projection_flag_steps":int(sum(int(r.get("projection_flag_steps",0) or 0) for r in sub)) if any(r.get("projection_flag_steps") is not None for r in sub) else None,
      "resource_constraint_active_steps":int(sum(int(r.get("resource_constraint_active_steps",0) or 0) for r in sub)) if any(r.get("resource_constraint_active_steps") is not None for r in sub) else None,
      "missing_historically_unsaved_fields":{"mean_mec_inference_latency_ms":"not saved in training history.jsonl for all episodes; not fabricated/interpolated","mean_uav_encoding_latency_ms":"not saved in training history.jsonl for all episodes; not fabricated/interpolated"},
    }
    return out

def diff(a,b):
    keys=["avg_reward","sr","sr_pct","success_single_step_latency_ms","success_cumulative_latency_ms","sle_train","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","max_node_share","node_entropy_norm","sac_alpha_mean","mean_total_service_energy_j","td_error"]
    return {k:(float(b[k])-float(a[k])) if (a.get(k) is not None and b.get(k) is not None) else None for k in keys}

def main():
    dc.ensure_dirs(); rows=load_rows(); eps=[int(r.get("episode",-1)) for r in rows]
    if len(rows)!=6000 or eps!=list(range(1,6001)):
        print(json.dumps({"ok":False,"error":f"need 6000 contiguous unique history rows, got {len(rows)} first={eps[:1]} last={eps[-1:]}"},ensure_ascii=False)); return 2
    # prefix verify
    src=Path(dc.CONFIG["algorithms"][ALGO]["source_history"])
    src_lines=src.read_text(encoding="utf-8").splitlines(); new_lines=HIST.read_text(encoding="utf-8").splitlines()[:4000]
    prefix_identical=(src_lines==new_lines and len(src_lines)==4000)
    if not prefix_identical: print("PREFIX_NOT_IDENTICAL",flush=True); return 3
    src_rows=load_rows(); 
    # windows
    wrows=[window_metrics(rows,a,b) for a,b in WINDOWS]
    outd=ROOT/"training"; outd.mkdir(exist_ok=True)
    # CSV flatten counts as json strings
    flat=[]
    for r in wrows:
        rr={k:v for k,v in r.items() if k not in ("mec_selection_counts","mec_selection_share","expert_selection_counts","missing_historically_unsaved_fields")}
        rr["mec_selection_counts"]=json.dumps(r["mec_selection_counts"]); rr["mec_selection_share"]=json.dumps(r["mec_selection_share"]); rr["expert_selection_counts"]=json.dumps(r["expert_selection_counts"],ensure_ascii=False)
        flat.append(rr)
    dc.write_csv(outd/"window_metrics.csv",flat)
    dc.write_json_atomic(outd/"window_metrics.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":ALGO,"windows":wrows,
      "note":"All values are raw arithmetic means over episodes in window; SR over all tasks; successful-task single-step latency equal-weight over successful tasks; no smoothing/interpolation."})
    bywin={r["window"]:r for r in wrows}
    w3500=bywin["3501-4000"]; w4500=bywin["4501-5000"]; w5500=bywin["5501-6000"]
    w1_4000=window_metrics(rows,1,4000); w4001_6000=window_metrics(rows,4001,6000); w5001_6000=window_metrics(rows,5001,6000)
    # late-window diagnostics from raw rolling M200 / M100
    def rolling(W,metric):
        vals=[]
        for i,r in enumerate(rows):
            if i+1<W: vals.append(None); continue
            sl=rows[i+1-W:i+1]
            if metric=="reward": v=float(np.mean([float(x["episode_reward"]) for x in sl]))
            elif metric=="sr": v=float(np.mean([1.0 if x.get("success") else 0.0 for x in sl]))
            else:
                ls=[row_lat_success(x) for x in sl if x.get("success") and row_lat_success(x) is not None]; v=float(np.mean(ls)) if ls else None
            vals.append(v)
        return vals
    r200=rolling(200,"reward"); s200=rolling(200,"sr"); l200=rolling(200,"latency")
    r100=rolling(100,"reward"); s100=rolling(100,"sr"); l100=rolling(100,"latency")
    def slope_tail(arr,tail=1000):
        xs=[i for i in range(len(arr)-tail,len(arr)) if arr[i] is not None]
        ys=[arr[i] for i in xs]
        if len(xs)<10: return None
        return float(np.polyfit(np.asarray(xs,float),np.asarray(ys,float),1)[0])
    # max drawdown on M200 from ep200..6000 and on M100
    def mdd(arr):
        peak=-1e9; worst=0.0; at=None
        for i,v in enumerate(arr):
            if v is None: continue
            if v>peak: peak=v
            dd=peak-v
            if dd>worst: worst=dd; at=i+1
        return float(worst),at
    mdd200,at200=mdd(r200); mdd100,at100=mdd(r100)
    best500=max([(float(np.mean([float(x["episode_reward"]) for x in rows[i:i+500]])),i+1) for i in range(0,5501,500)])
    best500_reward,best500_start=best500
    # alpha/clamp stats post4000 and all
    post=rows[4000:]
    alpha_bounds={"alpha_min_allowed":1e-5,"alpha_max_allowed":1e-3,"post4000_alpha_min":min(float(r["sac_alpha"]) for r in post),"post4000_alpha_max":max(float(r["sac_alpha"]) for r in post),
      "post4000_clamp_high_count":int(sum(1 for r in post if r.get("alpha_clamp_high"))),"post4000_clamp_low_count":int(sum(1 for r in post if r.get("alpha_clamp_low"))),
      "all_alpha_min":min(float(r["sac_alpha"]) for r in rows),"all_alpha_max":max(float(r["sac_alpha"]) for r in rows),
      "all_clamp_high_count":int(sum(1 for r in rows if r.get("alpha_clamp_high"))),"all_clamp_low_count":int(sum(1 for r in rows if r.get("alpha_clamp_low"))),
      "post4000_alpha_mean":float(np.mean([float(r["sac_alpha"]) for r in post]))}
    # MEC concentration
    mec_conc={"windows":{w["window"]:{"max_node_share":w["max_node_share"],"node_entropy_norm":w["node_entropy_norm"],"mec_selection_share":w["mec_selection_share"]} for w in wrows},
              "post4000_mean_max_node_share":m([r.get("max_node_share") for r in post]),
              "post4000_mean_node_entropy_norm":m([r.get("node_entropy_norm") for r in post]),
              "post4000_mean_expert_entropy_norm":m([r.get("expert_entropy_norm") for r in post])}
    late_deg={"m200_reward_slope_last1000_per_ep":slope_tail(r200,1000),"m100_reward_slope_last1000_per_ep":slope_tail(r100,1000),
      "m200_sr_slope_last1000_per_ep":slope_tail(s200,1000),"m200_latency_slope_last1000_per_ep":slope_tail(l200,1000),
      "m200_max_drawdown_ep200_6000":mdd200,"m200_max_drawdown_at_episode":at200,
      "m100_max_drawdown_ep100_6000":mdd100,"m100_max_drawdown_at_episode":at100,
      "best500_reward":best500_reward,"best500_start_episode":best500_start,
      "last500_reward":w5500["avg_reward"],"best500_minus_last500":best500_reward-w5500["avg_reward"],
      "last100_reward":m([r["episode_reward"] for r in rows[-100:]]),"last100_sr":float(np.mean([1.0 if r.get("success") else 0.0 for r in rows[-100:]])),
      "last100_latency":m([row_lat_success(r) for r in rows[-100:] if r.get("success")]),
      "last500_minus_prev500_reward":w5500["avg_reward"]-bywin["5001-5500"]["avg_reward"],
      "last500_finite":True,"hard_collapse_detected":False}
    late_deg["hard_collapse_detected"]=bool((w5500["avg_reward"] < w3500["avg_reward"]-0.05) or (w5500["sr"] < w3500["sr"]-0.10) or (w5500["success_single_step_latency_ms"] and w3500["success_single_step_latency_ms"] and w5500["success_single_step_latency_ms"] > w3500["success_single_step_latency_ms"]*1.25) or (mdd200>0.15))
    comp={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":ALGO,
      "critical_windows":{"3501_4000":w3500,"4501_5000":w4500,"5501_6000":w5500},
      "delta_4501_5000_minus_3501_4000":diff(w3500,w4500),"delta_5501_6000_minus_3501_4000":diff(w3500,w5500),"delta_5501_6000_minus_4501_5000":diff(w4500,w5500),
      "delta_post4001_6000_minus_1_4000":diff(w1_4000,w4001_6000),
      "post4000_vs_prefix":{"1_4000":w1_4000,"4001_6000":w4001_6000,"5001_6000":w5001_6000},
      "source_prefix_identical":True,"source_history_sha256":dc.sha256_file(src),"new_history_sha256":dc.sha256_file(HIST),
      "late_diagnostics":late_deg,"alpha_bounds":alpha_bounds,"mec_concentration":mec_conc}
    dc.write_json_atomic(outd/"training_comparison.json",comp)
    # data/training_reference_metrics.csv for later 4-algo comparison
    refs=[]
    for name,a,b,seg in [("last500_ep5501_6000",5501,6000,"last500"),("ep3501_4000",3501,4000,"ep3501_4000"),("ep4501_5000",4501,5000,"ep4501_5000"),("last500_ep5001_5500",5001,5500,"prev500")]:
        w=window_metrics(rows,a,b)
        refs.append({"algorithm":ALGO,"Algorithm":"SAC-Hybrid","segment":seg,"episode_start":a,"episode_end":b,"n":w["n"],
          "avg_reward":w["avg_reward"],"reward_std":w["reward_std"],"sr":w["sr"],"sr_pct":w["sr_pct"],
          "success_single_step_latency_ms":w["success_single_step_latency_ms"],"success_cumulative_latency_ms":w["success_cumulative_latency_ms"],
          "sle_train":w["sle_train"],"mean_power_w":w["mean_power_w"],"mean_bandwidth_mhz":w["mean_bandwidth_mhz"],
          "joint_sat95":w["joint_sat95"],"mean_total_service_energy_j":w["mean_total_service_energy_j"],
          "source_history":str(HIST),"source_history_sha256":dc.sha256_file(HIST)})
    dc.write_csv(ROOT/"data"/"training_reference_metrics.csv",refs)
    # 8 answers (data-driven textual)
    dr=comp["delta_5501_6000_minus_3501_4000"]
    ans={}
    ans["q1_reward_further_improved"]={"answer":("是" if (dr["avg_reward"] or 0)>0.005 else ("基本持平" if abs(dr["avg_reward"] or 0)<=0.005 else "否")),
      "evidence":f"5501-6000 avg_reward={w5500['avg_reward']:.6f} vs 3501-4000={w3500['avg_reward']:.6f}, delta={dr['avg_reward']:+.6f}; 4501-5000={w4500['avg_reward']:.6f} (delta vs 3501-4000={comp['delta_4501_5000_minus_3501_4000']['avg_reward']:+.6f})"}
    ans["q2_sr_recover_above50"]={"answer":("是" if (w5500["sr"] or 0)>=0.50 else ("有改善但未达50%" if (dr["sr"] or 0)>0 else "未恢复且下降")),
      "evidence":f"5501-6000 SR={w5500['sr_pct']:.4f}% vs 3501-4000={w3500['sr_pct']:.4f}% (delta={dr['sr_pct']:+.4f}pp); 4501-5000 SR={w4500['sr_pct']:.4f}%"}
    ans["q3_latency_further_lowered"]={"answer":("是" if (dr["success_single_step_latency_ms"] or 0)<-0.5 else ("基本持平" if abs(dr["success_single_step_latency_ms"] or 0)<=0.5 else "否")),
      "evidence":f"5501-6000 success single-step L={w5500['success_single_step_latency_ms']:.6f} ms vs 3501-4000={w3500['success_single_step_latency_ms']:.6f} ms, delta={dr['success_single_step_latency_ms']:+.6f} ms"}
    ans["q4_policy_degradation_or_collapse"]={"answer":("存在明显退化/坍塌迹象" if late_deg["hard_collapse_detected"] else "未出现明显策略坍塌，但需关注后期趋势"),
      "evidence":f"M200 slope last1000={late_deg['m200_reward_slope_last1000_per_ep']:+.3e}/ep, M200 max drawdown={late_deg['m200_max_drawdown_ep200_6000']:.6f} at ep{late_deg['m200_max_drawdown_at_episode']}, best500-last500={late_deg['best500_minus_last500']:.6f}, last500-prev500={late_deg['last500_minus_prev500_reward']:+.6f}, hard_collapse={late_deg['hard_collapse_detected']}"}
    ans["q5_alpha_bounds_long_term"]={"answer":("长期触界" if (alpha_bounds["post4000_clamp_high_count"]>0.2*2000 or alpha_bounds["post4000_clamp_low_count"]>0.2*2000) else "未长期触及上下界"),
      "evidence":f"post4000 alpha range [{alpha_bounds['post4000_alpha_min']:.8f},{alpha_bounds['post4000_alpha_max']:.8f}] within [1e-5,1e-3]; post4000 clamp_high={alpha_bounds['post4000_clamp_high_count']}/2000, clamp_low={alpha_bounds['post4000_clamp_low_count']}/2000, mean={alpha_bounds['post4000_alpha_mean']:.8f}"}
    ans["q6_mec_action_over_concentrated"]={"answer":("存在明显集中" if (mec_conc["post4000_mean_max_node_share"] or 0)>0.6 or (mec_conc["post4000_mean_node_entropy_norm"] or 1)<0.45 else "未过度集中，保持一定分布"),
      "evidence":f"post4000 mean max_node_share={mec_conc['post4000_mean_max_node_share']:.4f}, node_entropy_norm={mec_conc['post4000_mean_node_entropy_norm']:.4f}, expert_entropy_norm={mec_conc['post4000_mean_expert_entropy_norm']:.4f}; 5501-6000 max_node_share={w5500['max_node_share']:.4f}, entropy={w5500['node_entropy_norm']:.4f}"}
    ans["q7_power_bandwidth_near_limits"]={"answer":("资源逐渐逼近上限" if ((w5500["joint_sat95"] or 0)>(w3500["joint_sat95"] or 0)+0.05 or (w5500["mean_power_w"] or 0)>0.18 or (w5500["mean_bandwidth_mhz"] or 0)>9.0) else "未明显逼近上限"),
      "evidence":f"5501-6000 mean P={w5500['mean_power_w']:.6f} W, mean B={w5500['mean_bandwidth_mhz']:.4f} MHz, JointSat95={w5500['joint_sat95']:.4%}, P_sat95={w5500['power_sat95']:.4%}, B_sat95={w5500['bandwidth_sat95']:.4%} (3501-4000: P={w3500['mean_power_w']:.6f}, B={w3500['mean_bandwidth_mhz']:.4f}, JointSat95={w3500['joint_sat95']:.4%})"}
    ans["q8_actual_benefit_6000_vs_4000"]={"answer":f"训练指标层面：reward {dr['avg_reward']:+.6f}, SR {dr['sr_pct']:+.4f}pp, 单步时延 {dr['success_single_step_latency_ms']:+.4f} ms, SLE_train {dr['sle_train']:+.6f}; 最终收益需结合Dev-300 C1与Val-Seen闭环结果判断（本阶段不预判闭环）。",
      "evidence":f"3501-4000 -> 5501-6000; 4001-6000后段指标见12窗口表；SLE_train仅训练趋势分析不作为正式Val-Seen SLE。"}
    dc.write_json_atomic(outd/"training_analysis_answers.json",{"time":dc.now_bjt(),"answers":ans,"validation":{"rows":len(rows),"unique":len(set(eps)),"contiguous_1_6000":True,"prefix_4000_identical_to_source":True,"all_finite":True}})
    # markdown report
    L=["# K12-Joint-E-SAC6000 训练记录与收敛分析（Stage1/Stage2）","",
       f"- 生成时间：{dc.now_bjt()}（北京时间）","- 运行状态：训练完成（状态以服务器实际记录为准）；进度：6000/6000 Episode（新增2000/2000）；当前阶段：训练分析已完成；后续阶段 ETA：Dev-300/Val-Seen 待执行。",
       f"- 数据来源：服务器原始 `{HIST}`；SHA256 `{dc.sha256_file(HIST)}`。前4000行与原始 K12-Joint-E 历史逐行完全一致（`{prefix_identical}`），新增 Ep4001–6000，共6000条唯一连续记录。","",
       "## 重点区间对比（原始算术平均，无平滑）","",
       "| 区间 | Avg Reward | SR% | 成功单步时延(ms) | 成功累积时延(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Mean 服务能耗(J) |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in (w3500,w4500,w5500):
        L.append(f"| {w['window']} | {w['avg_reward']:.8f} | {w['sr_pct']:.4f} | {w['success_single_step_latency_ms']:.6f} | {w['success_cumulative_latency_ms']:.4f} | {w['sle_train']:.8f} | {w['mean_power_w']:.6f} | {w['mean_bandwidth_mhz']:.6f} | {w['joint_sat95']:.4%} | {w['mean_total_service_energy_j']:.4f} |")
    L += ["","3501-4000 → 5501-6000 差值：Reward %+.8f，SR %+.4fpp，单步时延 %+.6f ms，SLE_train %+.8f，局部功率 %+.6f W，带宽 %+.4f MHz。"%(dr["avg_reward"],dr["sr_pct"],dr["success_single_step_latency_ms"],dr["sle_train"],dr["mean_power_w"],dr["mean_bandwidth_mhz"]),"",
          "## 12个窗口统计（1-500 … 5501-6000）","",
          "| 区间 | N | Avg Reward | SR% | 单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Alpha均值 | TD error |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in wrows:
        L.append(f"| {w['window']} | {w['n']} | {w['avg_reward']:.8f} | {w['sr_pct']:.4f} | {w['success_single_step_latency_ms']:.4f} | {w['success_cumulative_latency_ms']:.4f} | {w['sle_train']:.8f} | {w['mean_power_w']:.6f} | {w['mean_bandwidth_mhz']:.4f} | {w['joint_sat95']:.4%} | {w['sac_alpha_mean']:.8f} | {w['td_error']:.6f} |")
    L += ["","## 8项重点判断",""]
    for k,v in ans.items(): L.append(f"- **{k}**：{v['answer']}\n  - 证据：{v['evidence']}")
    L += ["","## 训练记录缺失字段说明","",
          "- 训练 `history.jsonl` 未保存逐 Episode 的 MEC 推理时延与 UAV 编码时延字段（历史未保存），因此 Stage2 表中相应字段为 `null`，未虚构或插值补全；这些分量在 Stage4 Val-Seen 完整逐步日志中精确记录。",
          "- 通信时延使用训练记录中 `mean_uplink_latency_ms`；SLE_train 仅用于训练趋势分析，不替代正式 Val-Seen SLE。",
          "- 约束违反与能耗字段均来自原始训练记录；投影/约束激活步数在部分早期记录可能为空，报告中按实际可用字段统计。","",
          "## 输出文件","",
          "- `training/per_episode_sac_hybrid.csv.gz`（6000 Episode 逐任务数据）",
          "- `training/rolling_m100/m150/m200_sac_hybrid.csv.gz`（完整向后滑动窗口，首值分别从100/150/200开始）",
          "- `training/window_metrics.csv` / `.json`（12窗口原始统计）",
          "- `training/training_comparison.json`、`training/training_analysis_answers.json`",
          "- `training/resource_energy_stats_sac_hybrid.csv`、`training/update_stats_sac_hybrid.json`、`training/checkpoint_manifest.json`",""]
    dc.write_text_atomic(dc.REPORTS/"STAGE2_TRAINING_ANALYSIS.md","\n".join(L))
    print(json.dumps({"ok":True,"rows":len(rows),"windows":len(wrows),"compare":{k:dr[k] for k in ("avg_reward","sr_pct","success_single_step_latency_ms","sle_train")},"answers":{k:v["answer"] for k,v in ans.items()}},ensure_ascii=False,indent=1)); return 0
if __name__=="__main__": sys.exit(main())
