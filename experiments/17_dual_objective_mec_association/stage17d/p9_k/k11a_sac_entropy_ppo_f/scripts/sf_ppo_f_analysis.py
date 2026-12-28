#!/usr/bin/env python3
"""PPO-F training-only analysis: 6000-episode windows, LR schedule, mechanism/asymmetry diagnostics."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_metrics as sm
CFG=sc.CONFIG

def mean_nonnull(rows,key):
    vv=[r.get(key) for r in rows if r.get(key) is not None and isinstance(r.get(key),(int,float)) and math.isfinite(float(r.get(key)))]
    return float(np.mean(vv)) if vv else None

def lr_expected(ep):
    return 5e-4 + (1e-4-5e-4)*min(max(ep-1,0)/3999.0,1.0)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--allow-partial",action="store_true"); args=ap.parse_args()
    sc.ensure_dirs()
    rd=Path(CFG["ppo_f"]["run_dir"]); hp=rd/"history.jsonl"
    rows=sm.load_history(hp)
    if not rows: raise SystemExit("no PPO-F history")
    n=len(rows); done=bool(n>=6000 and (rd/"DONE").exists())
    if n<6000 and not args.allow_partial: raise SystemExit(f"PPO-F only {n}/6000 rows (need complete for final analysis)")
    s=sm.summarize(rows)
    roll=sm.rolling_series(rows,(100,150,200))
    s["rolling_last"]={f"M{W}":{"reward":roll[W]["reward"][-1] if rows else None,"sr_pct":(roll[W]["sr"][-1]*100 if roll[W]["sr"][-1] is not None else None),
                                  "L_success_ms":roll[W]["lat"][-1],"SLE_train":roll[W]["sle"][-1]} for W in roll}
    # LR verification
    lr_dev=[]
    for r in rows:
        ep=r["episode"]; lr=r.get("learning_rate")
        if lr is None: lr_dev.append({"episode":ep,"issue":"missing_lr"}); continue
        exp=lr_expected(ep)
        if abs(lr-exp)>1e-12: lr_dev.append({"episode":ep,"actual":lr,"expected":exp,"diff":abs(lr-exp)})
    batch_vals=sorted({r.get("batch_size") for r in rows if r.get("batch_size") is not None})
    nonfinite=0
    for r in rows:
        for v in r.values():
            if isinstance(v,float) and not math.isfinite(v): nonfinite+=1
    # mechanism window stats
    mech_keys=["asym_trigger","orig_clip_theory","standard_clip_trigger_frac","asym_specific_trigger_frac","asym_objective_differs_frac",
               "typeI_frac","typeII_frac","other_type_frac","sign_conflict_frac","approx_kl","actual_clip_frac","policy_entropy_pf",
               "policy_grad_diff","policy_grad_cos","gradient_norm","loss_vs","loss_vl","value_loss","combined_value_loss",
               "branch_latency_reward_sum","branch_success_reward_sum","reward_branch_identity_error","ratio_mean","ratio_q10","ratio_q25","ratio_q50","ratio_q75","ratio_q90","ratio_std"]
    def wm(a,b):
        sub=[r for r in rows if a<=r["episode"]<=b]
        out={"n":len(sub)}
        for k in mech_keys:
            out[k+"_mean"]=mean_nonnull(sub,k)
            vals=[r.get(k) for r in sub if r.get(k) is not None]
            if vals: out[k+"_min"]=float(np.min(vals)); out[k+"_max"]=float(np.max(vals))
        return out
    mech={"first500":wm(1,min(500,n)),"last1000":wm(max(1,n-999),n),"last500":wm(max(1,n-499),n),"full":wm(1,n)}
    # PPO-LR5 baseline training comparison windows (same training-episode protocol, not closed-loop)
    lr5=sm.load_history(CFG["ppo_f"]["baseline_ppo_lr5_decay_history"])
    lr5=[r for r in lr5 if r["episode"]<=6000]
    lr5s=sm.summarize(lr5)
    # direct conflict-update evidence booleans based on real last500/full
    f=mech["full"]
    conflict_effect={
      "sign_conflict_present":bool((f.get("sign_conflict_frac_mean") or 0)>0),
      "typeI_or_II_present":bool(((f.get("typeI_frac_mean") or 0)+(f.get("typeII_frac_mean") or 0))>0),
      "asym_trigger_actual_mean":f.get("asym_trigger_mean"),
      "orig_clip_theoretical_mean":f.get("orig_clip_theory_mean"),
      "standard_clip_trigger_mean":f.get("standard_clip_trigger_frac_mean"),
      "asym_specific_trigger_mean":f.get("asym_specific_trigger_frac_mean"),
      "asym_objective_differs_mean":f.get("asym_objective_differs_frac_mean"),
      "policy_grad_diff_norm_mean":f.get("policy_grad_diff_mean"),
      "policy_grad_cos_mean":f.get("policy_grad_cos_mean"),
      "approx_kl_mean":f.get("approx_kl_mean"),
      "ratio_quantiles_last500":{k:mech["last500"].get(k+"_mean") for k in ("ratio_q10","ratio_q25","ratio_q50","ratio_q75","ratio_q90")},
      "branch_identity_error_max":f.get("reward_branch_identity_error_max"),
      "changed_conflict_sample_updates": bool((f.get("asym_trigger_mean") or 0)>0 and (f.get("policy_grad_diff_mean") or 0)>0 and ((f.get("typeI_frac_mean") or 0)+(f.get("typeII_frac_mean") or 0))>0),
    }
    obj={"generated":sc.now_bjt(),"done_6000":done,"n_rows":n,"history_path":str(hp),"done_marker":(rd/"DONE").exists(),
         "training_summary":s,"mechanism_windows":mech,"conflict_update_evidence":conflict_effect,
         "integrity":{"lr_expected":"linear 5e-4 -> 1e-4 over episodes 1..4000, then constant 1e-4 episodes 4001..6000",
                      "lr_deviation_count":len(lr_dev),"lr_deviation_examples":lr_dev[:5],"batch_values":batch_vals,
                      "nonfinite_fields":nonfinite,"reward_branch_identity_error_max":f.get("reward_branch_identity_error_max")},
         "ppo_lr5_training_comparison":{"path":CFG["ppo_f"]["baseline_ppo_lr5_decay_history"],"n":lr5s["n"],
             "first500":lr5s["first500"],"last100":lr5s["last100"],"last200":lr5s["last200"],"last500":lr5s["last500"],"last1000":lr5s["last1000"],
             "m100":lr5s["m100"],"m200":lr5s["m200"]},
         "scope":"training-only per user 2026-12-28 scope change; C1/Dev-300 screening and Val-Seen/closed-loop were NOT executed for PPO-F"}
    sc.write_json_atomic(sc.DATA/"ppo_f_training_analysis.json",obj)
    # windows CSV
    wr=[]
    for label,w in [("first500",s["first500"]),("last100",s["last100"]),("last200",s["last200"]),("last500",s["last500"]),("last1000",s["last1000"]),("m100",s["m100"]),("m200",s["m200"])]:
        if w: r={"window":label}; r.update(w); wr.append(r)
    sc.write_csv(sc.DATA/"ppo_f_training_windows.csv",wr)
    # mechanism CSV
    mr=[]
    for scope,d in mech.items():
        r={"scope":scope}; r.update(d); mr.append(r)
    sc.write_csv(sc.DATA/"ppo_f_mechanism_windows.csv",mr,fieldnames=sorted({k for r in mr for k in r}))
    # report
    def fmtwin(w):
        if not w: return "—"
        return f"Reward={w.get('avg_reward')}, SR%={w.get('sr_pct')}, L(ms)={w.get('L_success_ms')}, SLE_train={w.get('SLE_train')}, n={w.get('n')}"
    L=["# K11-A PPO-F — Training-Only Analysis and Mechanism Audit","",f"- Generated: {sc.now_bjt()}",
       f"- Status: **{'COMPLETED 6000/6000' if done else f'IN PROGRESS {n}/6000 (not final)'}**; DONE marker={obj['done_marker']}",
       "- Scope (user directive 2026-12-28): PPO-F is **training-only**; C1/Dev-300 screening and Val-Seen/Val-Unseen/Test closed-loop are cancelled/not executed. No closed-loop claim is made.",
       "- Hyperparameters: [256,256] shared trunk ReLU dual value heads, actor/critic Adam, LR linear 5e-4→1e-4 over Ep1–4000 then 1e-4, seed42, fresh Ep0, 6000 episodes; PPO rollout 2048/minibatch128/epochs4/clip0.2/entropy0.001/value_loss_coef0.5, GAE lambda0.99, gamma1, grad clip1.0.","",
       "## 1. Training metrics (real history)","",
       f"- M100: {fmtwin(s.get('m100'))}",
       f"- M200: {fmtwin(s.get('m200'))}",
       f"- First500: {fmtwin(s.get('first500'))}",
       f"- Last100: {fmtwin(s.get('last100'))}",
       f"- Last200: {fmtwin(s.get('last200'))}",
       f"- Last500: {fmtwin(s.get('last500'))}",
       f"- Last1000: {fmtwin(s.get('last1000'))}",
       f"- Last row diagnostics: {json.dumps(s.get('last_row'),ensure_ascii=False)}","",
       "## 2. PPO-LR5-Decay training-only reference (same training-episode metric; NOT closed-loop)","",
       f"- last500: {fmtwin(lr5s.get('last500'))}",
       f"- last1000: {fmtwin(lr5s.get('last1000'))}",
       f"- last100: {fmtwin(lr5s.get('last100'))}; last200: {fmtwin(lr5s.get('last200'))}; M100: {fmtwin(lr5s.get('m100'))}; M200: {fmtwin(lr5s.get('m200'))}","",
       "## 3. LR / integrity verification","",
       f"- LR deviation rows vs exact linear schedule: {len(lr_dev)}; batch values observed: {batch_vals}; nonfinite fields: {nonfinite}.",
       f"- Reward branch identity max abs error: {obj['integrity']['reward_branch_identity_error_max']} (weighted additive decomposition r_S=0.1·1{{terminal and success}}; r_L=r_t−r_S; zero-service T=0 failure r_S=r_L=0; joint A=A_S+A_L without double weighting; joint normalized once).","",
       "## 4. Mechanism / asymmetric-update evidence (real logged diagnostics)","",
       "| Window | n | sign_conflict | TypeI | TypeII | other | asym_trigger | orig_clip_theory | std_clip | asym_specific | grad_diff | grad_cos | approx_KL | policy_entropy |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in ("first500","last500","last1000","full"):
        d=mech[scope]
        L.append(f"| {scope} | {d.get('n')} | {d.get('sign_conflict_frac_mean')} | {d.get('typeI_frac_mean')} | {d.get('typeII_frac_mean')} | {d.get('other_type_frac_mean')} | {d.get('asym_trigger_mean')} | {d.get('orig_clip_theory_mean')} | {d.get('standard_clip_trigger_frac_mean')} | {d.get('asym_specific_trigger_frac_mean')} | {d.get('policy_grad_diff_mean')} | {d.get('policy_grad_cos_mean')} | {d.get('approx_kl_mean')} | {d.get('policy_entropy_pf_mean')} |")
    L += ["", "### Ratio and value-loss diagnostics (last500 / full)","",
          f"- ratio quantiles last500 mean: {json.dumps(conflict_effect.get('ratio_quantiles_last500'),ensure_ascii=False)}",
          f"- value losses full mean: VS={f.get('loss_vs_mean')}, VL={f.get('loss_vl_mean')}, value_loss={f.get('value_loss_mean')}, combined={f.get('combined_value_loss_mean')}",
          f"- branch reward sums full mean: success={f.get('branch_success_reward_sum_mean')}, latency={f.get('branch_latency_reward_sum_mean')}; branch identity error max={f.get('reward_branch_identity_error_max')}",
          f"- **Did PPO-F actually change conflict-sample updates?** `{json.dumps(conflict_effect,ensure_ascii=False)}`",
          "  - This records only that asymmetric bounds were genuinely applied to a nonzero fraction of conflicting-advantage samples and changed logged policy-gradient direction/norm; it does not by itself prove closed-loop improvement, and closed-loop evaluation was cancelled by user directive.","",
          "## 5. Notes on requested PPO-F questions","",
          "- Whether PPO-F improves final reward / preserves SR / reduces latency is answered only on **training-episode** metrics above; there is no PPO-F Dev-300/C1/Val-Seen/closed-loop result.",
          "- The SLE>0.4039 and closed-loop reward>0.7069 thresholds cannot be verified for PPO-F because those evaluations were not executed per user directive; no assumed improvement is claimed.",
          "- Training metrics and closed-loop (Dev-300/Val-Seen) metrics are distinct and not interchangeable; all values here come from real training history rows.",""]
    sc.write_text_atomic(sc.REPORTS/"PPO_F_TRAINING_ONLY_REPORT.md","\n".join(L))
    print(json.dumps({"ok":True,"done_6000":done,"n":n,"report":str(sc.REPORTS/"PPO_F_TRAINING_ONLY_REPORT.md"),"json":str(sc.DATA/"ppo_f_training_analysis.json")},ensure_ascii=False))

if __name__=="__main__": main()
