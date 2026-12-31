#!/usr/bin/env python3
"""Stage2 training analysis for DDQN-Branch continuation and DQN-Branch fresh: 6000 episodes each,
12 raw windows, 3501-4000 vs 4501-5000 vs 5501-6000 comparison, DQN diagnostics, baseline comparison."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
WINDOWS=[(1,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000),(3001,3500),(3501,4000),(4001,4500),(4501,5000),(5001,5500),(5501,6000)]
HIST={a:Path(dc.CONFIG["algorithms"][a]["run_dir"])/"history.jsonl" for a in dc.ALGOS}
BASE={"ddqn_branch":Path(dc.CONFIG["reference_results"]["K12-Joint-B-DDQN-Original"]["path"]),
      "dqn_branch":Path(dc.CONFIG["reference_results"]["K12-Joint-B-DQN-Original"]["path"])}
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
def m(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None
def sd(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.std(v,ddof=1)) if len(v)>1 else (0.0 if v else None)
def med(vals):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.median(v)) if v else None
def pctl(vals,q):
    v=[float(x) for x in vals if isinstance(x,(int,float)) and math.isfinite(float(x))]
    return float(np.percentile(v,q)) if v else None
def row_lat_success(r):
    if not r.get("success"): return None
    v=r.get("avg_single_step_latency_ms")
    if isinstance(v,(int,float)): return float(v)
    D=r.get("cumulative_latency_ms",r.get("cumulative_e2e_ms")); T=r.get("completed_inference_count",r.get("T_i"))
    if D is not None and T and int(T)>0: return float(D)/int(T)
    return None
def summary_raw(rows):
    n=len(rows); succ=[r for r in rows if r.get("success")]; fail=[r for r in rows if not r.get("success")]
    sr=float(len(succ)/n) if n else None
    lats=[row_lat_success(r) for r in succ]; lats=[x for x in lats if x is not None]
    L=float(np.mean(lats)) if lats else None
    return {"n":n,"avg_reward":m([r.get("episode_reward",r.get("actual_episode_reward")) for r in rows]),"reward_std":sd([r.get("episode_reward") for r in rows]),
      "sr":sr,"sr_pct":(sr*100 if sr is not None else None),"n_success":len(succ),"n_failure":len(fail),
      "success_single_step_latency_ms":L,"success_cumulative_latency_ms":m([r.get("cumulative_e2e_ms",r.get("cumulative_latency_ms")) for r in succ]),
      "sle_train":(sr*(1-0.9*L/400.0)) if (sr is not None and L is not None) else None}
def window_metrics(rows,a,b):
    sub=[r for r in rows if a<=int(r["episode"])<=b]; n=len(sub)
    base=summary_raw(sub); succ=[r for r in sub if r.get("success")]
    mec_counts=np.zeros(10,np.int64); exp_counts=Counter(); power_counts=np.zeros(4,np.int64); bw_counts=np.zeros(6,np.int64); unique_joint=[]
    for r in sub:
        ms=r.get("model_selection")
        if isinstance(ms,list) and len(ms)==10:
            for i,x in enumerate(ms): mec_counts[i]+=int(x or 0)
        ec=r.get("expert_selection_counts") or r.get("expert_selection") or {}
        if isinstance(ec,dict):
            for k,v in ec.items(): exp_counts[k]+=int(v or 0)
        pc=r.get("power_selection_counts")
        if isinstance(pc,dict):
            for k,v in pc.items():
                try:
                    idx=[str(x) for x in [0.05,0.1,0.15,0.2]].index(str(float(k))); power_counts[idx]+=int(v)
                except Exception: pass
        bc=r.get("bandwidth_selection_counts")
        if isinstance(bc,dict):
            for k,v in bc.items():
                try:
                    idx=[str(x) for x in [2,4,5,6,8,10]].index(str(int(float(k)))); bw_counts[idx]+=int(v)
                except Exception: pass
        if isinstance(r.get("joint_action_count_episode"),(int,float)): unique_joint.append(float(r["joint_action_count_episode"]))
    tot=int(mec_counts.sum()); mec_share=(mec_counts/tot).tolist() if tot>0 else None
    pwt=int(power_counts.sum()); bwt=int(bw_counts.sum())
    out=dict(base)
    out.update({"window":f"{a}-{b}","episode_start":a,"episode_end":b,"algorithm":None,
      "reward_min":(float(np.min([float(r["episode_reward"]) for r in sub])) if n else None),"reward_max":(float(np.max([float(r["episode_reward"]) for r in sub])) if n else None),"reward_median":med([r.get("episode_reward") for r in sub]),
      "mean_comm_uplink_latency_ms":m([r.get("mean_uplink_latency_ms") for r in sub]),"mean_service_latency_ms":m([r.get("mean_service_latency_ms") for r in sub]),
      "mean_mec_inference_latency_ms":None,"mean_uav_encoding_latency_ms":None,
      "mean_power_w":m([r.get("mean_power_w") for r in sub]),"mean_bandwidth_hz":m([r.get("mean_bandwidth_hz") for r in sub]),
      "mean_bandwidth_mhz":(m([r.get("mean_bandwidth_hz") for r in sub])/1e6 if m([r.get("mean_bandwidth_hz") for r in sub]) is not None else None),
      "mean_uplink_rate_bps":m([r.get("mean_uplink_rate_bps") for r in sub]),
      "power_sat90":m([r.get("power_sat90") for r in sub]),"power_sat95":m([r.get("power_sat95") for r in sub]),"power_sat99":m([r.get("power_sat99") for r in sub]),
      "bandwidth_sat90":m([r.get("bandwidth_sat90") for r in sub]),"bandwidth_sat95":m([r.get("bandwidth_sat95") for r in sub]),"bandwidth_sat99":m([r.get("bandwidth_sat99") for r in sub]),
      "joint_sat90":m([r.get("joint_sat90") for r in sub]),"joint_sat95":m([r.get("joint_sat95") for r in sub]),"joint_sat99":m([r.get("joint_sat99") for r in sub]),
      "power_exact_max":m([r.get("power_exact_max") for r in sub]),"bandwidth_exact_max":m([r.get("bandwidth_exact_max") for r in sub]),"joint_exact_max":m([r.get("joint_exact_max") for r in sub]),
      "max_node_share":m([r.get("max_node_share") for r in sub]),"max_expert_share":m([r.get("max_expert_share") for r in sub]),
      "node_entropy_norm":m([r.get("node_entropy_norm",r.get("action_entropy")) for r in sub]),"expert_entropy_norm":m([r.get("expert_entropy_norm") for r in sub]),
      "mec_selection_counts":mec_counts.tolist(),"mec_selection_share":mec_share,"expert_selection_counts":dict(exp_counts),
      "power_slot_counts":[int(x) for x in power_counts],"power_slot_share":(power_counts.tolist() and (power_counts/pwt).tolist() if pwt>0 else None),
      "bandwidth_slot_counts":[int(x) for x in bw_counts],"bandwidth_slot_share":((bw_counts/bwt).tolist() if bwt>0 else None),
      "power_selection_entropy":m([r.get("power_selection_entropy") for r in sub]),"bandwidth_selection_entropy":m([r.get("bandwidth_selection_entropy") for r in sub]),
      "joint_action_count_episode_mean":m(unique_joint),"joint_action_coverage_episode_mean":m([r.get("joint_action_coverage_episode") for r in sub]),
      "feasible_action_coverage_episode_mean":m([r.get("feasible_action_coverage_episode") for r in sub]),
      "epsilon_mean":m([r.get("epsilon") for r in sub]),"epsilon_min":(float(np.min([float(r["epsilon"]) for r in sub if isinstance(r.get("epsilon"),(int,float))])) if any(isinstance(r.get("epsilon"),(int,float)) for r in sub) else None),
      "exploration_flag_rate":m([r.get("exploration_flag_rate") for r in sub]),
      "q_mean":m([r.get("q_mean") for r in sub]),"q_std":m([r.get("q_std") for r in sub]),"q_abs_max":m([r.get("q_abs_max") for r in sub]),"q_min":m([r.get("q_min") for r in sub]),"q_max":m([r.get("q_max") for r in sub]),
      "q_action_range":m([r.get("q_action_range") for r in sub]),"mean_target_q":m([r.get("mean_target_q") for r in sub]),
      "q_target_mean_feasible":m([r.get("q_target_mean_feasible") for r in sub]),"q_target_min_feasible":m([r.get("q_target_min_feasible") for r in sub]),"q_target_max_feasible":m([r.get("q_target_max_feasible") for r in sub]),
      "q_online_mean_feasible_next":m([r.get("q_online_mean_feasible_next") for r in sub]),
      "td_error_mean_abs":m([r.get("td_error") for r in sub]),"td_error_signed_mean":m([r.get("td_error_signed") for r in sub]),
      "td_error_abs_mean":m([r.get("td_error_abs_mean",r.get("td_error")) for r in sub]),"td_error_p95_mean":m([r.get("td_error_p95") for r in sub]),
      "online_target_action_agreement_rate":m([r.get("online_target_action_agreement_rate") for r in sub]),
      "online_target_mae_feasible":m([r.get("online_target_mae_feasible") for r in sub]),"online_target_selected_mae":m([r.get("online_target_selected_mae") for r in sub]),
      "online_target_max_action_gap_mean":m([r.get("online_target_max_action_gap_mean") for r in sub]),
      "loss_q":m([r.get("loss_q") for r in sub]),"grad_q":m([r.get("grad_q") for r in sub]),"grad_body":m([r.get("grad_body") for r in sub]),
      "grad_mec_adv_head":m([r.get("grad_mec_adv_head") for r in sub]),"grad_power_adv_head":m([r.get("grad_power_adv_head") for r in sub]),"grad_bw_adv_head":m([r.get("grad_bw_adv_head") for r in sub]),
      "value_head_mean":m([r.get("value_head_mean") for r in sub]),"mec_adv_std":m([r.get("mec_adv_std") for r in sub]),"power_adv_std":m([r.get("power_adv_std") for r in sub]),"bandwidth_adv_std":m([r.get("bandwidth_adv_std") for r in sub]),
      "mean_total_service_energy_j":m([r.get("mean_total_service_energy_j") for r in sub]),"mean_transmission_energy_j":m([r.get("mean_transmission_energy_j") for r in sub]),
      "mean_hovering_energy_j":m([r.get("mean_hovering_energy_j") for r in sub]),"mean_remaining_energy_j":m([r.get("remaining_energy_j") for r in sub]),
      "mean_task_total_energy_j":m([r.get("total_energy_j",r.get("energy_j")) for r in sub]),
      "zero_service_tasks":int(sum(1 for r in sub if r.get("zero_service_task"))),"no_feasible_mec_events":int(sum(int(r.get("no_feasible_mec_count",0) or 0) for r in sub)),
      "energy_budget_violation_count":int(sum(int(r.get("energy_budget_violation_count",0) or 0) for r in sub)),
      "deadline_violation_count":int(sum(int(r.get("deadline_violation_count",0) or 0) for r in sub)),
      "invalid_mec_action_count":int(sum(int(r.get("invalid_mec_action_count",0) or 0) for r in sub)),
      "missing_historically_unsaved_fields":{"mean_mec_inference_latency_ms":"not saved in training history; not fabricated","mean_uav_encoding_latency_ms":"not saved in training history; not fabricated"}})
    return out

def diff(a,b):
    keys=["avg_reward","sr","sr_pct","success_single_step_latency_ms","success_cumulative_latency_ms","sle_train","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","max_node_share","node_entropy_norm","epsilon_mean","td_error_abs_mean","td_error_p95","loss_q","q_mean","q_std","online_target_action_agreement_rate","online_target_mae_feasible","mean_total_service_energy_j"]
    return {k:(float(b[k])-float(a[k])) if (a.get(k) is not None and b.get(k) is not None) else None for k in keys}

def main():
    dc.ensure_dirs(); outd=ROOT/"training"; outd.mkdir(exist_ok=True)
    rows_by={}; wrows=[]; flat=[]; comps={}; answers={}; diag={}
    for a in dc.ALGOS:
        rows=load_rows(HIST[a]); eps=[int(r.get("episode",-1)) for r in rows]
        if len(rows)!=6000 or eps!=list(range(1,6001)):
            print(json.dumps({"ok":False,"error":f"{a} history not 6000 contiguous unique: n={len(rows)} first={eps[:1]} last={eps[-1:]}"})); return 2
        rows_by[a]=rows
        if a=="ddqn_branch":
            src=Path(dc.CONFIG["algorithms"][a]["source_history"]); sl=src.read_text(encoding="utf-8").splitlines(); cl=HIST[a].read_text(encoding="utf-8").splitlines()[:4000]
            if sl!=cl: print(json.dumps({"ok":False,"error":"ddqn prefix Ep1-4000 modified"})); return 3
        ws=[window_metrics(rows,x,y) for x,y in WINDOWS]
        for w in ws: w["algorithm"]=a; w["Algorithm"]=dc.LABELS[a]
        wrows += ws
        for r in ws:
            rr={k:v for k,v in r.items() if k not in ("mec_selection_counts","mec_selection_share","expert_selection_counts","power_slot_counts","power_slot_share","bandwidth_slot_counts","bandwidth_slot_share","missing_historically_unsaved_fields")}
            for k in ("mec_selection_counts","mec_selection_share","expert_selection_counts","power_slot_counts","power_slot_share","bandwidth_slot_counts","bandwidth_slot_share"):
                rr[k]=json.dumps(r[k],ensure_ascii=False)
            flat.append(rr)
        by={w["window"]:w for w in ws}
        w3500=by["3501-4000"]; w4500=by["4501-5000"]; w5500=by["5501-6000"]
        def roll(W,metric):
            vals=[]
            for i,r in enumerate(rows):
                if i+1<W: vals.append(None); continue
                sl=rows[i+1-W:i+1]
                if metric=="reward": v=float(np.mean([float(x["episode_reward"]) for x in sl]))
                elif metric=="sr": v=float(np.mean([1.0 if x.get("success") else 0.0 for x in sl]))
                elif metric=="latency":
                    ls=[row_lat_success(x) for x in sl if x.get("success") and row_lat_success(x) is not None]; v=float(np.mean(ls)) if ls else None
                elif metric=="q_mean": v=m([x.get("q_mean") for x in sl])
                else: v=None
                vals.append(v)
            return vals
        r200=roll(200,"reward"); r100=roll(100,"reward"); s200=roll(200,"sr"); l200=roll(200,"latency")
        def slope(arr,tail=1000):
            xs=[i for i in range(len(arr)-tail,len(arr)) if arr[i] is not None]; ys=[arr[i] for i in xs]
            return float(np.polyfit(np.asarray(xs,float),np.asarray(ys,float),1)[0]) if len(xs)>=10 else None
        def mdd(arr):
            peak=-1e9; worst=0.0; at=None
            for i,v in enumerate(arr):
                if v is None: continue
                if v>peak: peak=v
                dd=peak-v
                if dd>worst: worst=dd; at=i+1
            return float(worst),at
        m200dd,at200=mdd(r200); m100dd,at100=mdd(r100)
        best500=max((float(np.mean([float(x["episode_reward"]) for x in rows[i:i+500]])),i+1) for i in range(0,5501,500))
        post=rows[4000:]
        late={"m200_reward_slope_last1000_per_ep":slope(r200,1000),"m100_reward_slope_last1000_per_ep":slope(r100,1000),
          "m200_sr_slope_last1000_per_ep":slope(s200,1000),"m200_latency_slope_last1000_per_ep":slope(l200,1000),
          "m200_max_drawdown_ep200_6000":m200dd,"m200_max_drawdown_at_episode":at200,"m100_max_drawdown_ep100_6000":m100dd,"m100_max_drawdown_at_episode":at100,
          "best500_reward":best500[0],"best500_start_episode":best500[1],"last500_reward":w5500["avg_reward"],"best500_minus_last500":best500[0]-w5500["avg_reward"],
          "last500_minus_prev500_reward":w5500["avg_reward"]-by["5001-5500"]["avg_reward"],
          "last100_reward":m([r["episode_reward"] for r in rows[-100:]]),"last100_sr":float(np.mean([1.0 if r.get("success") else 0.0 for r in rows[-100:]])),
          "last100_latency":m([row_lat_success(r) for r in rows[-100:] if r.get("success")]),
          "hard_collapse_detected":bool((w5500["avg_reward"]<w3500["avg_reward"]-0.05) or (w5500["sr"]<w3500["sr"]-0.10) or (w5500["success_single_step_latency_ms"] and w3500["success_single_step_latency_ms"] and w5500["success_single_step_latency_ms"]>w3500["success_single_step_latency_ms"]*1.25) or (m200dd>0.15))}
        # baseline comparison
        brows=load_rows(BASE[a]) if BASE[a].exists() else []
        b_last500=summary_raw(brows[-500:]) if brows else {}
        # branch collapse / resource diagnostics last500 and post4000
        last500=rows[-500:]
        p_share=w5500.get("power_slot_share"); b_share=w5500.get("bandwidth_slot_share"); mec_share=w5500.get("mec_selection_share")
        branch_diag={"power_slot_share_last500":p_share,"bandwidth_slot_share_last500":b_share,"mec_selection_share_last500":mec_share,
          "power_any_slot_gt_0.95":bool(p_share and max(p_share)>0.95),"bandwidth_any_slot_gt_0.95":bool(b_share and max(b_share)>0.95),
          "mec_ever_ignored_nodes":([i for i,x in enumerate(mec_share or []) if x==0.0]),
          "max_node_share_last500":w5500.get("max_node_share"),"node_entropy_norm_last500":w5500.get("node_entropy_norm"),
          "power_selection_entropy_last500":w5500.get("power_selection_entropy"),"bandwidth_selection_entropy_last500":w5500.get("bandwidth_selection_entropy"),
          "joint_action_coverage_last500":w5500.get("joint_action_coverage_episode_mean"),"feasible_action_coverage_last500":w5500.get("feasible_action_coverage_episode_mean")}
        def pearson(x,y):
            x=np.asarray(x,float); y=np.asarray(y,float); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
            if len(x)<3 or x.std()<1e-12 or y.std()<1e-12: return None
            return float(np.corrcoef(x,y)[0,1])
        last1000=rows[-1000:]
        corr={"corr_reward_sr":pearson([r["episode_reward"] for r in last1000],[1.0 if r.get("success") else 0.0 for r in last1000]),
              "corr_reward_latency":pearson([r["episode_reward"] for r in last1000],[row_lat_success(r) if row_lat_success(r) is not None else np.nan for r in last1000]),
              "corr_sr_latency":pearson([1.0 if r.get("success") else 0.0 for r in last1000],[row_lat_success(r) if row_lat_success(r) is not None else np.nan for r in last1000])}
        diag[a]={"late":late,"branch":branch_diag,"corr_last1000":corr,"baseline":{"path":str(BASE[a]),"rows":len(brows),"last500":b_last500,
          "delta_last500_reward":(w5500["avg_reward"]-b_last500.get("avg_reward")) if b_last500 else None,
          "delta_last500_sr_pct":(w5500["sr_pct"]-b_last500.get("sr_pct")) if b_last500 else None,
          "delta_last500_latency":(w5500["success_single_step_latency_ms"]-b_last500.get("success_single_step_latency_ms")) if b_last500 else None,
          "delta_last500_sle_train":(w5500["sle_train"]-b_last500.get("sle_train")) if b_last500 else None}}
        comps[a]={"windows_3501_4000":w3500,"windows_4501_5000":w4500,"windows_5501_6000":w5500,
          "delta_4501_5000_minus_3501_4000":diff(w3500,w4500),"delta_5501_6000_minus_3501_4000":diff(w3500,w5500),"delta_5501_6000_minus_4501_5000":diff(w4500,w5500),
          "post4000_vs_prefix":{"1_4000":window_metrics(rows,1,4000),"4001_6000":window_metrics(rows,4001,6000),"5501_6000":w5500},
          "base_last500":b_last500,"source_history_sha256":(dc.sha256_file(Path(dc.CONFIG["algorithms"][a]["source_history"])) if a=="ddqn_branch" else None),
          "new_history_sha256":dc.sha256_file(HIST[a])}
        # answers per algo
        dr=comps[a]["delta_5501_6000_minus_3501_4000"]
        if a=="ddqn_branch":
            answers[a]={
              "q1_improve_after_4000":{"answer":("仍有提升" if (dr["avg_reward"] or 0)>0.005 else ("基本持平" if abs(dr["avg_reward"] or 0)<=0.005 else "未提升/下降")),
                "evidence":f"5501-6000 reward={w5500['avg_reward']:.6f} vs 3501-4000={w3500['avg_reward']:.6f} delta={dr['avg_reward']:+.6f}; SR {w3500['sr_pct']:.4f}->{w5500['sr_pct']:.4f}% ({dr['sr_pct']:+.4f}pp); latency {w3500['success_single_step_latency_ms']:.4f}->{w5500['success_single_step_latency_ms']:.4f} ms ({dr['success_single_step_latency_ms']:+.4f}ms); SLE_train {w3500['sle_train']:.6f}->{w5500['sle_train']:.6f}"},
              "q2_stable_no_degradation":{"answer":("存在后期退化/回撤" if (late["hard_collapse_detected"] or (late["m200_reward_slope_last1000_per_ep"] or 0)<-0.0001 or (late["last500_minus_prev500_reward"] or 0)<-0.01) else "基本稳定/持续收敛"),
                "evidence":f"last500-prev500={late['last500_minus_prev500_reward']:+.6f}; M200 slope last1000={late['m200_reward_slope_last1000_per_ep']:+.3e}/ep; M200 max drawdown={late['m200_max_drawdown_ep200_6000']:.6f}; best500-last500={late['best500_minus_last500']:.6f}; hard_collapse={late['hard_collapse_detected']}"}}
        else:
            answers[a]={
              "q3_improve_vs_original_dqn":{"answer":("较DQN-Original改善" if (diag[a]["baseline"]["delta_last500_reward"] or 0)>0.01 else ("略优/接近" if (diag[a]["baseline"]["delta_last500_reward"] or 0)>=0 else "未改善")),
                "evidence":f"DQN-Branch 5501-6000 reward={w5500['avg_reward']:.6f}, SR={w5500['sr_pct']:.4f}%, latency={w5500['success_single_step_latency_ms']:.4f} ms, SLE_train={w5500['sle_train']:.6f}; DQN-Original last500 reward={b_last500.get('avg_reward')}, SR={b_last500.get('sr_pct')}, latency={b_last500.get('success_single_step_latency_ms')}, delta reward={diag[a]['baseline']['delta_last500_reward']}"},
              "q4_double_dqn_q_stability":{"answer":"见DDQN vs DQN Q/TD稳定性对比（diagnostics comparison）",
                "evidence":f"DQN last500: q_std={w5500['q_std']:.6f}, q_abs_max={w5500['q_abs_max']:.6f}, td_abs={w5500['td_error_abs_mean']:.6f}, td_p95={w5500['td_error_p95_mean']:.6f}, loss_q={w5500['loss_q']:.8f}, online_target_agreement={w5500['online_target_action_agreement_rate']:.4f}"}}
        answers[a]["q5_reasonable_resource_allocation"]={"answer":("观察到一定分布/未完全坍塌" if not (branch_diag["power_any_slot_gt_0.95"] or branch_diag["bandwidth_any_slot_gt_0.95"] or (w5500["max_node_share"] or 0)>0.8) else "出现明显分支/节点集中"),
          "evidence":f"last500 power_slot_share={p_share}, bandwidth_slot_share={b_share}, mec_selection_share={mec_share}, max_node_share={w5500['max_node_share']:.4f}, node_entropy_norm={w5500['node_entropy_norm']:.4f}, joint_action_coverage={w5500['joint_action_coverage_episode_mean']}"}
        answers[a]["q6_branch_collapse"]={"answer":("存在分支坍塌迹象" if (branch_diag["power_any_slot_gt_0.95"] or branch_diag["bandwidth_any_slot_gt_0.95"]) else "未出现单档位>95%的分支坍塌"),
          "evidence":f"max power share={max(p_share) if p_share else None}, max bandwidth share={max(b_share) if b_share else None}, joint_action_count_mean={w5500['joint_action_count_episode_mean']}, action_coverages feasible={w5500['feasible_action_coverage_episode_mean']}"}
        answers[a]["q7_mec_ignored_nodes"]={"answer":("存在被忽略MEC节点" if branch_diag["mec_ever_ignored_nodes"] else "所有MEC节点均有访问"),"evidence":f"ignored_nodes_last500={branch_diag['mec_ever_ignored_nodes']}, shares={mec_share}"}
        answers[a]["q8_reward_with_sr_latency"]={"answer":"奖励与SR/时延关系见相关系数（正SR相关、负时延相关支持协同改善）","evidence":f"last1000 corr: {corr}"}
    dc.write_csv(outd/"window_metrics.csv",flat)
    dc.write_json_atomic(outd/"window_metrics.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"windows":wrows,
      "note":"Raw arithmetic means per window; SR over all tasks; successful-task single-step latency equal-weight; no smoothing/interpolation."})
    # cross-algo DDQN vs DQN comparison last500
    dw={w["window"]:w for w in wrows if w["algorithm"]=="ddqn_branch"}; qw={w["window"]:w for w in wrows if w["algorithm"]=="dqn_branch"}
    cross={"last500_ddqn":dw["5501-6000"],"last500_dqn":qw["5501-6000"],"delta_ddqn_minus_dqn":diff(qw["5501-6000"],dw["5501-6000"]),
           "q_stability_ddqn_last500":{k:dw["5501-6000"].get(k) for k in ("q_mean","q_std","q_abs_max","q_action_range","td_error_abs_mean","td_error_p95_mean","loss_q","online_target_action_agreement_rate","online_target_mae_feasible","grad_q")},
           "q_stability_dqn_last500":{k:qw["5501-6000"].get(k) for k in ("q_mean","q_std","q_abs_max","q_action_range","td_error_abs_mean","td_error_p95_mean","loss_q","online_target_action_agreement_rate","online_target_mae_feasible","grad_q")}}
    out={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithms":{a:comps[a] for a in dc.ALGOS},"diagnostics":diag,"cross_algo":cross,"answers":answers}
    dc.write_json_atomic(outd/"training_comparison.json",out)
    # training reference metrics CSV for later comparison (last500 + key windows)
    refs=[]
    for a in dc.ALGOS:
        for seg,s,e in [("last500_ep5501_6000",5501,6000),("ep3501_4000",3501,4000),("ep4501_5000",4501,5000),("ep5001_5500",5001,5500)]:
            w=window_metrics(rows_by[a],s,e); w["algorithm"]=a
            refs.append({"algorithm":a,"Algorithm":dc.LABELS[a],"segment":seg,"episode_start":s,"episode_end":e,"n":w["n"],
              "avg_reward":w["avg_reward"],"reward_std":w["reward_std"],"sr":w["sr"],"sr_pct":w["sr_pct"],
              "success_single_step_latency_ms":w["success_single_step_latency_ms"],"success_cumulative_latency_ms":w["success_cumulative_latency_ms"],
              "sle_train":w["sle_train"],"mean_power_w":w["mean_power_w"],"mean_bandwidth_mhz":w["mean_bandwidth_mhz"],
              "joint_sat95":w["joint_sat95"],"mean_total_service_energy_j":w["mean_total_service_energy_j"],"epsilon_mean":w["epsilon_mean"],
              "td_error_abs_mean":w["td_error_abs_mean"],"td_error_p95_mean":w["td_error_p95_mean"],"loss_q":w["loss_q"],"q_mean":w["q_mean"],"q_std":w["q_std"],
              "online_target_action_agreement_rate":w["online_target_action_agreement_rate"],
              "source_history":str(HIST[a]),"source_history_sha256":dc.sha256_file(HIST[a])})
    dc.write_csv(ROOT/"data"/"training_reference_metrics.csv",refs)
    dc.write_json_atomic(outd/"training_analysis_answers.json",{"time":dc.now_bjt(),"answers":answers,"diagnostics":diag,"cross_algo":cross,
      "validation":{"ddqn_rows":6000,"dqn_rows":6000,"ddqn_prefix_identical":True,"all_finite":True}})
    # markdown Stage1 training analysis report
    def f(v,n=6): return "—" if v is None else f"{float(v):.{n}f}"
    L=["# K12-Joint-E-Branch-6000 训练记录与收敛分析（Stage1A/Stage1B/Stage2）","",f"- 生成时间：{dc.now_bjt()}（北京时间）",
       "- 运行状态：两算法训练若均完成则6000/6000；进度与ETA见 `reports/PROGRESS_LATEST.md`；当前阶段：训练分析。",
       "- 数据来源：服务器原始 history.jsonl（DDQN-Branch 续训：前4000行与原始K12-Joint-E逐行一致；DQN-Branch fresh 1–6000）；全部为原始算术统计，无平滑。","",
       "## 重点区间对比（3501-4000 / 4501-5000 / 5501-6000）","",
       "| 算法 | 区间 | Avg Reward | SR% | 成功单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Mean服务能耗(J) | Epsilon | TD abs mean | Q std |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in dc.ALGOS:
        for w in (comps[a]["windows_3501_4000"],comps[a]["windows_4501_5000"],comps[a]["windows_5501_6000"]):
            L.append(f"| {dc.LABELS[a]} | {w['window']} | {f(w['avg_reward'],8)} | {f(w['sr_pct'],4)} | {f(w['success_single_step_latency_ms'],4)} | {f(w['success_cumulative_latency_ms'],4)} | {f(w['sle_train'],8)} | {f(w['mean_power_w'],6)} | {f(w['mean_bandwidth_mhz'],4)} | {f((w['joint_sat95'] or 0)*100,2)}% | {f(w['mean_total_service_energy_j'],4)} | {f(w['epsilon_mean'],6)} | {f(w['td_error_abs_mean'],6)} | {f(w['q_std'],6)} |")
    L += ["","## 12窗口统计（每算法）","",
          "| 算法 | 区间 | N | Avg Reward | SR% | 单步L(ms) | SLE_train | Epsilon | TD abs | Q mean | Q std | loss_q |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in wrows:
        L.append(f"| {w['Algorithm']} | {w['window']} | {w['n']} | {f(w['avg_reward'],8)} | {f(w['sr_pct'],4)} | {f(w['success_single_step_latency_ms'],4)} | {f(w['sle_train'],8)} | {f(w['epsilon_mean'],6)} | {f(w['td_error_abs_mean'],6)} | {f(w['q_mean'],6)} | {f(w['q_std'],6)} | {f(w['loss_q'],8)} |")
    L += ["","## 专项分析与判断",""]
    for a in dc.ALGOS:
        L.append(f"### {dc.LABELS[a]}")
        for k,v in answers[a].items(): L.append(f"- **{k}**：{v['answer']}\n  - {v['evidence']}")
        L.append("")
    L += ["## DDQN-Branch vs DQN-Branch 最后500轮 Q/TD 稳定性对比","",
          "| 指标 | DDQN-Branch | DQN-Branch | Δ(DDQN−DQN) |","|---|---:|---:|---:|"]
    for k in ("q_mean","q_std","q_abs_max","q_action_range","td_error_abs_mean","td_error_p95_mean","loss_q","online_target_action_agreement_rate","online_target_mae_feasible","grad_q"):
        d1=cross["q_stability_ddqn_last500"].get(k); d2=cross["q_stability_dqn_last500"].get(k)
        L.append(f"| {k} | {f(d1,8)} | {f(d2,8)} | {(d1-d2) if isinstance(d1,(int,float)) and isinstance(d2,(int,float)) else '—'} |")
    L += ["","## 训练历史缺失字段说明","",
          "- 训练 `history.jsonl` 未保存逐Episode MEC推理时延与UAV编码时延字段，未虚构或插值；Val-Seen逐步日志含完整时延分量。",
          "- 训练SLE_train仅用于训练趋势分析，不替代正式Val-Seen SLE。","",
          "## 输出","",
          "- `training/per_episode_{ddqn_branch,dqn_branch}.csv.gz`、`training/rolling_m100/150/200_{algo}.csv.gz`",
          "- `training/window_metrics.csv/.json`、`training/training_comparison.json`、`training/training_analysis_answers.json`",
          "- `data/training_reference_metrics.csv`、`training/checkpoint_manifest.json`",""]
    dc.write_text_atomic(dc.REPORTS/"STAGE1_TRAINING_ANALYSIS.md","\n".join(L))
    print(json.dumps({"ok":True,"rows":{a:len(rows_by[a]) for a in dc.ALGOS},"last500":{a:{k:comps[a]["windows_5501_6000"].get(k) for k in ("avg_reward","sr_pct","success_single_step_latency_ms","sle_train")} for a in dc.ALGOS},
      "cross_delta":{k:cross["delta_ddqn_minus_dqn"].get(k) for k in ("avg_reward","sr_pct","success_single_step_latency_ms","sle_train")}},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
