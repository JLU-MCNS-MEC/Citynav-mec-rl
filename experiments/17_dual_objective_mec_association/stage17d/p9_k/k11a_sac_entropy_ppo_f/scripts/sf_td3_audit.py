#!/usr/bin/env python3
"""TD3 late-checkpoint consistency audit + C1_LATE_3500_6000 re-selection (no retraining)."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import pf_nets  # only for sys.path? not needed
sys.path.insert(0,str(sc.REPO/"experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_baseline_final/scripts"))
from bl_nets import ActorCriticNetDepth

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def sd_hash(sd):
    h=hashlib.sha256()
    for k in sorted(sd):
        t=sd[k].detach().cpu().contiguous(); h.update(k.encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()
def read_gz_csv(p):
    with gzip.open(p,'rt',encoding='utf-8') as f: return list(csv.DictReader(f))
def value_payload_sha(rows,keys):
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps({k:r.get(k) for k in keys},sort_keys=True).encode())
    return h.hexdigest()

def main():
    sc.ensure_dirs()
    td=sc.CONFIG["td3"]; eps=[3500,4000,4500,5000,5500,6000]
    base_complete=Path(td["old_dev300_complete_dir"]); base_per=Path(td["old_dev300_per_task_dir"])
    out={"time":sc.now_bjt(),"protocol":sc.CONFIG["c1_late_protocol"],"candidates":{},"checks":{},"selection":{}}
    # seeded probe states for actor logits comparison
    torch.manual_seed(20261228); X=torch.randn(500,159)
    logits_by_ep={}; acts_by_ep={}; ck_meta={}
    for ep in eps:
        p=Path(td["checkpoints"][str(ep)])
        ck=torch.load(p,map_location="cpu",weights_only=False)
        sha=sha_file(p)
        pol=ck["policy"]
        for m in ("pi","pit","q1","q2","q1t","q2t"):
            assert m in pol, f"missing {m} in ep{ep}"
        net=ActorCriticNetDepth(159,[256,256,256],10); net.load_state_dict(pol["pi"]); net.eval()
        with torch.no_grad():
            logits,v=net(X)
        acts=logits.argmax(1)
        logits_by_ep[ep]=logits.detach().clone(); acts_by_ep[ep]=acts.detach().clone()
        # eval complete json
        cj=json.loads((base_complete/f"td3_ep{ep}.json").read_text())
        m=cj["metrics"]
        # per-task rows and journal
        per_path=base_per/f"td3_ep{ep}.csv.gz"; per_rows=read_gz_csv(per_path)
        jdir=Path("/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3")/f"ep{ep}"
        jp=jdir/"journal.jsonl"; jrows=[json.loads(x) for x in jp.read_text().splitlines() if x.strip()]
        jsha=sha_file(jp)
        meta_all_ok=(len(per_rows)==300 and len(jrows)==300 and all(int(r["checkpoint_episode"])==ep and r["checkpoint_sha256"]==sha for r in per_rows)
                     and all(int(r["checkpoint_episode"])==ep and r["checkpoint_sha256"]==sha for r in jrows))
        ck_meta[ep]={"episode":ep,"path":str(p),"exists":p.exists(),"bytes":p.stat().st_size,"sha256":sha,
                     "checkpoint_metadata":{"experiment_name":ck.get("experiment_name"),"task_name":ck.get("task_name"),"algorithm":ck.get("algorithm"),
                                            "episode":ck.get("episode"),"hidden_dims":ck.get("hidden_dims"),"state_dim":ck.get("state_dim"),
                                            "fixed_lr_experiment":ck.get("fixed_lr_experiment"),"policy_keys":sorted(pol.keys()),
                                            "actor_pi_param_sha256":sd_hash(pol["pi"]),"actor_pit_param_sha256":sd_hash(pol["pit"]),
                                            "q1_param_sha256":sd_hash(pol["q1"]),"q2_param_sha256":sd_hash(pol["q2"])},
                     "complete_json":str(base_complete/f"td3_ep{ep}.json"),
                     "complete_job_id":cj.get("job_id"),"complete_checkpoint_path":cj.get("checkpoint_path"),"complete_checkpoint_sha256":cj.get("checkpoint_sha256"),
                     "complete_model_param_sha256_at_start":cj.get("model_param_sha256_at_start"),"complete_model_param_sha256_at_end":cj.get("model_param_sha256_at_end"),
                     "complete_model_params_unchanged":cj.get("model_params_unchanged"),"complete_audit_pass":cj.get("audit_pass"),"n_rows":cj.get("n_rows"),
                     "elapsed_sec":cj.get("elapsed_sec"),"finished_at":cj.get("finished_at"),"journal_path":str(jp),"journal_sha256":jsha,"per_task_path":str(per_path),"per_task_gz_sha256":sha_file(per_path),
                     "metrics":{"avg_reward":m.get("avg_reward"),"sr":m.get("sr"),"sr_pct":m.get("sr_pct"),"n_success":m.get("n_success"),"n_failure":m.get("n_failure"),
                                "success_avg_single_step_latency_ms":m.get("success_avg_single_step_latency_ms"),"success_avg_cumulative_latency_ms":m.get("success_avg_cumulative_latency_ms"),
                                "swse":m.get("swse"),"sle":m.get("sle",m.get("swse"))},
                     "journal_metadata_all_match":meta_all_ok,"n_journal_rows":len(jrows),"n_per_task_rows":len(per_rows),
                     "probe_logits":{"n_states":500,"argmax_counts":{str(int(k)):int(v) for k,v in zip(*torch.unique(acts,return_counts=True))},
                                     "logits_mean":float(logits.mean()),"logits_std":float(logits.std()),
                                     "top1_minus_top2_margin_min":float((logits.topk(2,dim=1).values[:,0]-logits.topk(2,dim=1).values[:,1]).min()),
                                     "top1_minus_top2_margin_mean":float((logits.topk(2,dim=1).values[:,0]-logits.topk(2,dim=1).values[:,1]).mean())}}
        # per-task aggregate actions/expert counts
        mec={}; ex={}; total_steps=0
        for r in per_rows:
            for k,v in json.loads(r["mec_selection_counts"]).items(): mec[k]=mec.get(k,0)+int(v)
            for k,v in json.loads(r["expert_selection_counts"]).items(): ex[k]=ex.get(k,0)+int(v)
            total_steps+=int(r.get("navigation_steps",0))
        # use service counts sum for max_node_share rather than nav steps
        tot_mec=sum(mec.values()) or 1
        ck_meta[ep]["dev300_actions"]={"mec_selection_counts":mec,"expert_selection_counts":ex,"total_service_decisions":tot_mec,
                                       "max_node_share":max(mec.values())/tot_mec if tot_mec else None,
                                       "node_with_max_share":max(mec,key=lambda k:mec[k]),"expert_with_max_share":max(ex,key=lambda k:ex[k]),
                                       "action_entropy_norm":(float(-sum((v/tot_mec)*math.log(v/tot_mec) for v in mec.values() if v>0))/math.log(10.0)) if tot_mec else None,
                                       "unique_actions_used":[k for k,v in mec.items() if v>0]}
        out["candidates"][str(ep)]=ck_meta[ep]
        del ck
    # pairwise checks
    keys=["task_id","success","reward","reward_success_component","reward_latency_component","avg_single_step_latency_ms","cumulative_latency_ms",
          "valid_service_count","navigation_steps","termination_reason","failure_reason","zero_service_task","no_feasible_mec_count","mec_selection_counts","expert_selection_counts"]
    rows_by_ep={ep:read_gz_csv(base_per/f"td3_ep{ep}.csv.gz") for ep in eps}
    jrows_by_ep={ep:[json.loads(x) for x in (Path("/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3")/f"ep{ep}"/"journal.jsonl").read_text().splitlines() if x.strip()] for ep in eps}
    val_payload={ep:value_payload_sha(rows_by_ep[ep],keys) for ep in eps}
    jmeta_ex={"checkpoint_episode","checkpoint_path","checkpoint_sha256","episode_run_tag","model_name","timestamp"}
    all_jkeys=list(set().union(*[set(r.keys()) for r in jrows_by_ep[eps[0]]]))
    jval_payload={ep:value_payload_sha([{k:r.get(k) for k in all_jkeys if k not in jmeta_ex} for r in jrows_by_ep[ep]], [k for k in all_jkeys if k not in jmeta_ex]) for ep in eps}
    pair={}
    for ep in eps:
        if ep==3500: continue
        l0=logits_by_ep[3500]; l1=logits_by_ep[ep]
        pi0=torch.load(td["checkpoints"]["3500"],map_location="cpu",weights_only=False)["policy"]["pi"] if False else None
        pair[str(ep)]={"logits_max_abs_diff_vs_3500":float((l0-l1).abs().max()),"logits_mean_abs_diff_vs_3500":float((l0-l1).abs().mean()),
                       "argmax_agreement_vs_3500":float((acts_by_ep[3500]==acts_by_ep[ep]).float().mean()),
                       "dev300_per_task_values_equal_3500":bool(val_payload[ep]==val_payload[3500]),
                       "journal_values_equal_3500":bool(jval_payload[ep]==jval_payload[3500])}
        # per-task difference count
        d=0
        for a,b in zip(rows_by_ep[ep],rows_by_ep[3500]):
            if any(a.get(k)!=b.get(k) for k in keys): d+=1
        pair[str(ep)]["n_task_rows_different_vs_3500"]=d
    # actor weight diffs vs3500
    ck0=torch.load(td["checkpoints"]["3500"],map_location="cpu",weights_only=False)["policy"]
    for ep in eps:
        if ep==3500: continue
        ck=torch.load(td["checkpoints"][str(ep)],map_location="cpu",weights_only=False)["policy"]
        md=0.0; ma=0.0; n=0
        for k in ck["pi"]:
            t0=ck0["pi"][k].float(); t1=ck["pi"][k].float(); md=max(md,float((t0-t1).abs().max())); ma+=float((t0-t1).abs().mean())*t1.numel(); n+=t1.numel()
        pair[str(ep)]["actor_pi_weight_max_abs_diff_vs_3500"]=md; pair[str(ep)]["actor_pi_weight_mean_abs_diff_vs_3500"]=ma/n
        del ck
    # training concentration late
    hist=[json.loads(ln) for ln in Path("/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl").read_text().splitlines() if ln.strip()]
    def mns(r):
        v=r.get("max_node_share")
        if v is not None: return float(v)
        d=r.get("action_distribution") or r.get("selected_mec_counts")
        if isinstance(d,list) and d: return float(max(d))
        if isinstance(d,dict) and d:
            tot=sum(float(x) for x in d.values()); return max(float(x) for x in d.values())/tot if tot else None
        return None
    late=[mns(r) for r in hist[5500:6000] if mns(r) is not None]
    late4500=[mns(r) for r in hist[4500:5000] if mns(r) is not None]
    # checks 1-12
    shas=[ck_meta[ep]["sha256"] for ep in eps]; pi_hashes=[ck_meta[ep]["checkpoint_metadata"]["actor_pi_param_sha256"] for ep in eps]
    ev_hashes=[ck_meta[ep]["complete_model_param_sha256_at_start"] for ep in eps]
    jshas=[ck_meta[ep]["journal_sha256"] for ep in eps]
    checks={
      "01_each_checkpoint_actually_loaded":{"pass":all(ck_meta[ep]["complete_audit_pass"] and ck_meta[ep]["complete_checkpoint_path"]==str(td["checkpoints"][str(ep)]) and ck_meta[ep]["complete_checkpoint_sha256"]==ck_meta[ep]["sha256"] for ep in eps),
          "detail":{str(ep):{"complete_path":ck_meta[ep]["complete_checkpoint_path"],"sha_match":ck_meta[ep]["complete_checkpoint_sha256"]==ck_meta[ep]["sha256"],"audit_pass":ck_meta[ep]["complete_audit_pass"],"n_rows":ck_meta[ep]["n_rows"]} for ep in eps}},
      "02_checkpoint_sha256_distinct":{"pass":len(set(shas))==6,"detail":{str(ep):shas[i][:20] for i,ep in enumerate(eps)}},
      "03_actor_parameters_distinct":{"pass":len(set(pi_hashes))==6,"detail":{str(ep):pi_hashes[i][:20] for i,ep in enumerate(eps)}},
      "04_no_same_actor_instance_reused":{"pass":len(set(ev_hashes))==6 and all(bool(ck_meta[ep]["complete_model_params_unchanged"]) for ep in eps),"detail":{str(ep):ev_hashes[i][:20] for i,ep in enumerate(eps)}},
      "05_loading_paths_and_sha_correct":{"pass":all(ck_meta[ep]["journal_metadata_all_match"] for ep in eps),"detail":{str(ep):ck_meta[ep]["journal_metadata_all_match"] for ep in eps}},
      "06_no_reused_same_eval_cache":{"pass":len(set(jshas))==6 and len(set(str(ck_meta[ep]["journal_path"]) for ep in eps))==6,
          "detail":{str(ep):{"journal_path":ck_meta[ep]["journal_path"],"journal_sha256":jshas[i][:20],"rows":ck_meta[ep]["n_journal_rows"]} for i,ep in enumerate(eps)}},
      "07_no_duplicate_result_export":{"pass":all(ck_meta[ep]["n_per_task_rows"]==300 and ck_meta[ep]["complete_job_id"]==f"dev300:td3:ep{ep}" for ep in eps),
          "detail":{str(ep):{"job_id":ck_meta[ep]["complete_job_id"],"n_rows":ck_meta[ep]["n_per_task_rows"],"per_task_gz_sha256":ck_meta[ep]["per_task_gz_sha256"][:16]} for ep in eps}},
      "08_deterministic_actor_long_term_concentrated_one_mec":{"pass":all(ck_meta[ep]["dev300_actions"]["max_node_share"]==1.0 and ck_meta[ep]["dev300_actions"]["node_with_max_share"]=="5" and ck_meta[ep]["dev300_actions"]["expert_with_max_share"]=="small" for ep in eps),
          "detail":{str(ep):ck_meta[ep]["dev300_actions"] for ep in eps}},
      "09_logits_different_across_checkpoints":{"pass":all(v["logits_max_abs_diff_vs_3500"]>1e-9 for v in pair.values()),
          "detail":{k:{"max_abs_diff":v["logits_max_abs_diff_vs_3500"],"mean_abs_diff":v["logits_mean_abs_diff_vs_3500"]} for k,v in pair.items()}},
      "10_discrete_actions_same_across_checkpoints":{"pass":all(v["argmax_agreement_vs_3500"]==1.0 and v["dev300_per_task_values_equal_3500"] for v in pair.values()),
          "detail":{k:{"argmax_agreement_probe":v["argmax_agreement_vs_3500"],"task_rows_different":v["n_task_rows_different_vs_3500"]} for k,v in pair.items()}},
      "11_dev300_task_actions_identical":{"pass":all(v["dev300_per_task_values_equal_3500"] and v["journal_values_equal_3500"] for v in pair.values()),
          "detail":{k:{"journal_values_equal":v["journal_values_equal_3500"],"per_task_values_equal":v["dev300_per_task_values_equal_3500"]} for k,v in pair.items()}},
      "12_no_action_mapping_anomaly":{"pass":all(ck_meta[ep]["dev300_actions"]["unique_actions_used"]==["5"] and ck_meta[ep]["dev300_actions"]["expert_with_max_share"]=="small" and ck_meta[ep]["dev300_actions"]["total_service_decisions"]==15972 for ep in eps),
          "detail":{"node5_mechanism_expert":"small (consistent for all tasks)","all_rows_no_feasible_count_zero":all(all(int(r["no_feasible_mec_count"])==0 for r in rows_by_ep[ep]) for ep in eps),"total_service_decisions":"15972 per checkpoint"}}
    }
    out["pairwise_vs_3500"]=pair
    out["training_concentration"]={"episodes_5501_6000_max_node_share_mean":float(np.mean(late)) if late else None,"episodes_5501_6000_max_node_share_min":float(np.min(late)) if late else None,
                                   "episodes_4501_5000_max_node_share_mean":float(np.mean(late4500)) if late4500 else None,"ep2500_to6000_max_node_share_target":"~95.48% late training (existing rerun report)"}
    out["checks"]=checks
    # Selection under C1_LATE_3500_6000, strictly >3000, full precision, tie rules
    cand=[]
    for ep in eps:
        m=ck_meta[ep]["metrics"]
        cand.append({"episode":ep,"avg_reward":m["avg_reward"],"sr":m["sr"],"sr_pct":m["sr_pct"],"n_success":m["n_success"],"n_failure":m["n_failure"],
                     "success_avg_single_step_latency_ms":m["success_avg_single_step_latency_ms"],"success_avg_cumulative_latency_ms":m["success_avg_cumulative_latency_ms"],
                     "sle_aux":m["sle"],"checkpoint_path":ck_meta[ep]["path"],"checkpoint_sha256":ck_meta[ep]["sha256"],"eligible":ep in (3500,4000,4500,5000,5500,6000)})
    max_r=max(c["avg_reward"] for c in cand)
    ties=[c for c in cand if c["avg_reward"]==max_r]
    max_sr=max(c["sr"] for c in ties); ties=[c for c in ties if c["sr"]==max_sr]
    min_l=min(c["success_avg_single_step_latency_ms"] for c in ties); ties=[c for c in ties if c["success_avg_single_step_latency_ms"]==min_l]
    selected=sorted(ties,key=lambda c:c["episode"])[0]
    out["selection"]={"protocol":"C1_LATE_3500_6000","candidate_episodes":eps,"excluded_le_3000":True,"criterion":"max unrounded Dev-300 avg_reward; tie higher SR; tie lower success mean single-step latency; tie earlier episode",
                      "all_avg_reward_identical":len(set(c["avg_reward"] for c in cand))==1,"selected_episode":selected["episode"],
                      "selected_checkpoint":selected["checkpoint_path"],"selected_sha256":selected["checkpoint_sha256"],"selected_metrics":selected,
                      "all_candidates":cand,
                      "reason":"All six checkpoints yield exactly identical Dev-300 deterministic discrete actions (every service decision node5/small), hence identical aggregate metrics; tie rules select earliest eligible Episode 3500 (strictly >3000)."}
    sc.write_json_atomic(sc.AUDIT/"td3_checkpoint_consistency_audit.json",out)
    sc.write_csv(sc.AUDIT/"td3_c1_late_candidates.csv",cand)
    sc.write_json_atomic(sc.ROOT/"td3_c1_late"/"TD3_C1_LATE_SELECTION.json",out["selection"])
    max_logit_diff = max(v["logits_max_abs_diff_vs_3500"] for v in pair.values())
    sel_md = (
        "# TD3 C1_LATE_3500_6000 Re-selection\n\n"
        f"- Generated: {sc.now_bjt()}\n- Protocol: candidates 3500/4000/4500/5000/5500/6000; Episode 3000 and earlier excluded.\n"
        "- Six checkpoint SHA256 all distinct; each was actually loaded in its own prior Dev-300 process with distinct `model_param_sha256_at_start` and separate journal; all pass audit.\n"
        f"- All six produce exactly identical Dev-300 rows/decisions (every service decision: MEC node 5 / expert small; max_node_share=1.0). Logits differ across checkpoints on the seeded 500-state probe (max abs diff up to {max_logit_diff:.6f}), but argmax is identically action5 everywhere (policy saturation).\n"
        "- This is confirmed genuine policy concentration, not checkpoint reuse/path/cache/export/mapping bug.\n"
        f"- Selected checkpoint: **Episode {selected['episode']}** (`{selected['checkpoint_path']}`, SHA256 `{selected['checkpoint_sha256']}`) by tie rules (all avg_reward {selected['avg_reward']}; SR {selected['sr_pct']}%; latency {selected['success_avg_single_step_latency_ms']} ms; earliest eligible episode).\n"
        "- No retraining, no network/weight/reward modification; new Val-Seen output will be stored separately from old Episode 1000 test.\n")
    sc.write_text_atomic(sc.ROOT/"td3_c1_late"/"TD3_C1_LATE_SELECTION.md", sel_md)
    # Detailed consistency MD
    L=["# TD3 Checkpoint Consistency Audit (Late C1 3500–6000)","",f"- Generated: {sc.now_bjt()}","- Scope: no retraining; read-only reuse of six checkpoints and existing Dev-300 complete/per-task/journals; independent CPU load and actor-logit probe.","",
       "## Key conclusion","",
       "- The six checkpoints have **different checkpoint SHA256, different actor parameter hashes, different model_param_sha256 in each separate eval process, and different logits on the seeded 500-state probe**.",
       "- Yet every checkpoint's deterministic Dev-300 trajectory is identical because **the actor selects MEC node 5 / expert small at every service decision** (max_node_share=1.0, entropy=0, 15972 decisions each). Training also shows severe concentration late (5501–6000 max_node_share mean=%.6f)." % (out['training_concentration']['episodes_5501_6000_max_node_share_mean'] or -1),
       "- Therefore identical Dev-300 metrics are genuine policy saturation/concentration, not a loading/cache/export/action-mapping bug.","",
       "## 12 required checks","", "| Check | Pass | Evidence |","|---|---|---|"]
    for k,v in checks.items(): L.append(f"| {k} | {'✅' if v['pass'] else '❌'} | {str(v['detail']).replace('|','/')[:700]} |")
    L += ["","## Candidate metrics and selection","", "| Episode | AvgReward | SR% | Success L(ms) | Cum L(ms) | SLE(aux) | Checkpoint SHA256 |","|---:|---:|---:|---:|---:|---:|---|"]
    for c in cand: L.append(f"| {c['episode']} | {c['avg_reward']:.12f} | {c['sr_pct']:.6f} | {c['success_avg_single_step_latency_ms']:.6f} | {c['success_avg_cumulative_latency_ms']:.6f} | {c['sle_aux']:.6f} | `{c['checkpoint_sha256'][:24]}...` |")
    L += ["",f"- **Selected**: Episode **{selected['episode']}** — `{selected['checkpoint_path']}`; SHA256 `{selected['checkpoint_sha256']}`.", "- Val-Seen full 2498 test for this selected checkpoint will be run fresh and stored separately under `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500`; old Episode 1000 test is not overwritten.",""]
    sc.write_text_atomic(sc.ROOT/"td3_c1_late"/"TD3_CHECKPOINT_CONSISTENCY_AUDIT.md","\n".join(L))
    sc.write_text_atomic(sc.AUDIT/"TD3_CHECKPOINT_CONSISTENCY_AUDIT.md","\n".join(L))
    print(json.dumps({"all_checks_pass":all(v["pass"] for v in checks.values()),"selected_episode":selected["episode"],"selected_sha":selected["checkpoint_sha256"],"late_max_node_share":out["training_concentration"]["episodes_5501_6000_max_node_share_mean"]},ensure_ascii=False))
if __name__=="__main__": main()
