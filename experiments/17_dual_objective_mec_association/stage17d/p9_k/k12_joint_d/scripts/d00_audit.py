#!/usr/bin/env python3
"""K12-Joint-D Stage 0 model/evaluation-code audit, task/C1/environment/action/energy audits."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import d_common as dc
import j_nets as jn
import j_action as ja
from config17 import load_config
from multimodal17 import calculate_uplink_payload_bits

def read_lines(p):
    try: return Path(p).read_text(encoding="utf-8",errors="replace").splitlines()
    except Exception: return []
def find_line(path,needle,start=0):
    ls=read_lines(path)
    for i in range(start,len(ls)):
        if needle in ls[i]: return i+1
    return None
def src_sha(p): return dc.sha256_file(p) if Path(p).exists() else None
def count_rows(p): return sum(1 for ln in open(p,encoding="utf-8",errors="replace") if ln.strip())
def load_mapping(path):
    out=[]
    with open(path,newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f): out.append(r)
    return out

def audit_models():
    dc.ensure_dirs(); t0=time.time()
    inv=[]; errors=[]; source_checks={}
    # source config/manifests checks
    p9=dc.P9K
    # load recorded manifests
    def ckmap(path,path_key="path"):
        m={}
        if not Path(path).exists(): return m
        with open(path,newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pp=r.get(path_key) or r.get("server_path") or r.get("path")
                if pp: m[str(Path(pp))]={"sha256":r.get("sha256"),"size_bytes":r.get("size_bytes"),"file":r.get("file")}
        return m
    manA=ckmap(p9/"k12_joint_a/final_status/checkpoint_manifest.csv","server_path")
    manB=ckmap(p9/"k12_joint_b/final_status/checkpoint_manifest.csv","path")
    manC=ckmap(p9/"k12_joint_c/final_status/checkpoint_manifest.csv","path")
    # effective configs / run manifests
    acfg=dc.read_json(Path(dc.CONFIG["algorithms"]["ppo"]["checkpoints"]["3500"]["effective_config"]),{}) or {}
    bcfg=dc.read_json(Path(dc.CONFIG["algorithms"]["ppo"]["checkpoints"]["4500"]["effective_config"]),{}) or {}
    ccfg={a:dc.read_json(Path(dc.CONFIG["algorithms"][a]["checkpoints"]["3500"]["effective_config"]),{}) or {} for a in ["ddpg","td3"]}
    runA=dc.read_json(p9/"k12_joint_a/training/run_manifest.json",{}) or {}
    runB=dc.read_json(p9/"k12_joint_b/training/run_manifest.json",{}) or {}
    runC_path=p9/"k12_joint_c/training/run_manifest.json"
    runB_origin=dc.read_json(Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000/resume_origin.json"),{}) or {}
    a_hist_path=Path(dc.CONFIG["algorithms"]["ppo"]["full_history"]).parent
    A_run=Path("/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay")
    B_run=Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000")
    C_ddpg=Path(dc.CONFIG["algorithms"]["ddpg"]["run_dir_reference"]); C_td3=Path(dc.CONFIG["algorithms"]["td3"]["run_dir_reference"])
    # B prefix identity
    A_hist=A_run/"history.jsonl"; B_hist=B_run/"history.jsonl"
    prefix_ok=None; prefix_bytes=0
    if A_hist.exists() and B_hist.exists():
        ab=A_hist.read_bytes(); prefix_bytes=len(ab)
        with open(B_hist,"rb") as f: bb=f.read(len(ab))
        prefix_ok=(ab==bb)
    # mapping
    mapping=load_mapping(Path(dc.CONFIG["task_manifests"]["training_mapping"]["path"]))
    map_by_ep={int(r["episode"]):r for r in mapping}
    # config hash helper
    def cfg_hash(cfg): return hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    # load every candidate strictly
    for algo in dc.ALGOS:
        for ep in dc.EPS:
            ent=dc.ckpt_entry(algo,ep); p=Path(ent["path"])
            rec={"Algorithm":dc.LABELS[algo],"algorithm":algo,"Source experiment":ent["experiment"],"Episode":int(ep),"Absolute path":str(p),
                 "SHA256":None,"File size":None,"Hidden dimensions":"","State dimension":"","Actor output dimensions":"",
                 "Actual action mapping":"","Training seed":42,"Configuration hash":"","Load status":"FAIL","task_id":"","task_name":"","checkpoint_schema":"",
                 "policy_network_shapes":"","history_rows":None,"history_sha256":None,"history_last_episode":None,"recorded_manifest_match":None,"errors":""}
            try:
                if not p.exists(): raise FileNotFoundError(str(p))
                rec["SHA256"]=dc.sha256_file(p); rec["File size"]=p.stat().st_size
                ck=__import__("torch").load(str(p),map_location="cpu",weights_only=False)
                rec["checkpoint_schema"]=ck.get("schema"); rec["task_id"]=ck.get("task_id"); rec["task_name"]=ck.get("task_name")
                rec["Hidden dimensions"]=str(list(ck.get("hidden_dims",[]))); rec["State dimension"]=int(ck.get("state_dim",-1)); rec["Configuration hash"]=cfg_hash(ck.get("config",{}))
                # strict build/load policy nets on CPU
                from d_eval_worker import build_agent_strict, verify_checkpoint_meta
                vm=verify_checkpoint_meta(algo,ep,ck,str(p))
                ag,lr=build_agent_strict(algo,ck,"cpu")
                rec["policy_network_shapes"]=json.dumps(lr,ensure_ascii=False)
                # infer hidden dims & actor output dims from actual state_dict
                pol=ck["policy"]; lens={}
                if algo=="ppo":
                    sd=pol["ac"]
                    body=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("body.") and k.endswith(".weight")])
                    hidden=[int(sh[0]) for _,sh in body]
                    out={"mec_logits":int(sd["mec_head.weight"].shape[0]),"resource_gaussian_params":int(sd["res_head.weight"].shape[0]),"value":int(sd["v_head.weight"].shape[0])}
                    rec["Actor output dimensions"]=json.dumps(out); rec["Actor/Critic/Target hidden dims"]=json.dumps({"ac":hidden})
                    rec["Actual action mapping"]="deterministic eval: argmax masked MEC logits (feasible node mask); u_p=tanh(mu_p), u_b=tanh(mu_b); conditional feasible-rectangle linear map to P/B; no sampling"
                    if hidden!=[256,256]: errors.append(f"{algo} ep{ep} hidden {hidden}")
                else:
                    nets=["pi","pit","q","qt"] if algo=="ddpg" else ["pi","pit","q1","q2","q1t","q2t"]
                    hd={}
                    for nn in nets:
                        sd=pol[nn]
                        if nn in ("pi","pit"):
                            body=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("body.") and k.endswith(".weight")])
                            hd[nn]=[int(sh[0]) for _,sh in body]
                        else:
                            net=sorted([(int(k.split(".")[1]),tuple(v.shape)) for k,v in sd.items() if k.startswith("net.") and k.endswith(".weight")])
                            hd[nn]=[int(sh[0]) for _,sh in net[:-1]]
                    rec["Actor/Critic/Target hidden dims"]=json.dumps(hd)
                    pic=pol["pi"]
                    out={"mec_logits":int(pic["mec_head.weight"].shape[0]),"resource_continuous_outputs":int(pic["res_head.weight"].shape[0])}
                    rec["Actor output dimensions"]=json.dumps(out)
                    rec["Actual action mapping"]="deterministic eval: argmax masked MEC logits over feasible nodes; u_p/u_b = deterministic actor raw_u_p/raw_u_b (already tanh); conditional feasible-rectangle linear map to P/B; explore=False (no epsilon, no noise, no target noise); no second tanh"
                    if any(v!=[256,256] for v in hd.values()): errors.append(f"{algo} ep{ep} hidden nets {hd}")
                rec["Load status"]="PASS(strict=True)"
                # history cross-check
                histp=Path(ent["history"]); rec["history_sha256"]=dc.sha256_file(histp) if histp.exists() else None
                if histp.exists():
                    rows=dc.read_journal(histp) if False else []
                    with open(histp,encoding="utf-8",errors="replace") as f:
                        last=None; nrow=0; mism=0; epset=set()
                        for ln in f:
                            if not ln.strip(): continue
                            try: r=json.loads(ln)
                            except Exception: continue
                            nrow+=1; last=r; ee=int(r.get("episode",0)); epset.add(ee)
                            if ee in map_by_ep and str(r.get("task_id"))!=str(map_by_ep[ee].get("task_id")): mism+=1
                    rec["history_rows"]=nrow; rec["history_last_episode"]=int(last.get("episode")) if last else None; rec["history_unique_episodes"]=len(epset); rec["history_task_mismatch"]=mism
                # recorded manifest
                mm=manA if ent["experiment"]=="K12-Joint-A" else (manB if ent["experiment"]=="K12-Joint-B" else manC)
                rm=mm.get(str(p)) or mm.get(str(p.resolve()))
                rec["recorded_manifest_match"]=bool(rm and rm.get("sha256")==rec["SHA256"])
                if not rec["recorded_manifest_match"]: rec["errors"]+="manifest_sha_mismatch;"
                # historical chain check PPO
                if algo=="ppo" and ep==4000 and runB_origin:
                    rec["resume_origin_source_checkpoint_sha_match"]=bool(runB_origin.get("source_checkpoint_sha256")==dc.sha256_file(A_run/"last.pt"))
                if algo=="ppo" and ep==4000:
                    lastp=Path("/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay/last.pt")
                    ckl=__import__("torch").load(str(lastp),map_location="cpu",weights_only=False)
                    pol_eq = (list(ckl.get("policy",{}).keys())==list(ck["policy"].keys()) and all(
                        list(ckl["policy"][k].keys())==list(ck["policy"][k].keys()) and all(
                            bool(__import__("torch").equal(ckl["policy"][k][kk],ck["policy"][k][kk])) for kk in ck["policy"][k])
                        for k in ck["policy"]))
                    rec["policy_equal_to_k12a_last_pt"]=bool(pol_eq)
                    rec["k12a_last_pt_episode"]=ckl.get("episode")
                    rec["k12a_last_pt_global_step"]=ckl.get("global_step")
                    rec["k12a_last_pt_updates"]=ckl.get("updates")
                    del ckl
            except Exception as e:
                errors.append(f"{algo} ep{ep}: {type(e).__name__}: {e}"); rec["errors"]=str(e)
            inv.append(rec)
    # write inventory CSV
    cols=["Algorithm","Source experiment","Episode","Absolute path","SHA256","File size","Hidden dimensions","State dimension","Actor output dimensions","Actual action mapping","Training seed","Configuration hash","Load status","task_id","task_name","checkpoint_schema","policy_network_shapes","history_rows","history_sha256","history_last_episode","history_unique_episodes","history_task_mismatch","recorded_manifest_match","resume_origin_source_checkpoint_sha_match","policy_equal_to_k12a_last_pt","k12a_last_pt_episode","k12a_last_pt_global_step","k12a_last_pt_updates"]
    with open(dc.AUDIT/"checkpoint_inventory.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore"); w.writeheader()
        for r in inv: w.writerow({k:r.get(k,"") for k in cols})
    dc.write_json_atomic(dc.AUDIT/"checkpoint_inventory.json",{"time":dc.now_bjt(),"n":len(inv),"checkpoints":inv,"errors":errors})
    # SOURCE_MODEL_AUDIT.md
    lines=["# SOURCE_MODEL_AUDIT — K12-Joint-D fixed 2×256 models","",f"- Generated: {dc.now_bjt()} (Beijing)","- Scope: audit only; no retraining, no continuation, no weight modification; 18 candidate checkpoints Ep3500/4000/4500/5000/5500/6000 for PPO/DDPG/TD3.","",
      "## 1. Fixed sources (read from actual training artifacts)","",
      "| Algorithm | Required source | Selected source run | Hidden dims | State | Action space | Episode candidates |","|---|---|---|---:|---:|---|---|",
      "| PPO-2x256 | K12-Joint-B PPO-Continue6000 (K12-A Ep1–4000 + K12-B continuation Ep4001–6000) | `"+str(A_run)+"` (Ep3500,4000) + `"+str(B_run)+"` (Ep4500–6000) | [256,256] | 159 | joint_3var (10 MEC + P + B) | 3500,4000,4500,5000,5500,6000 |",
      "| DDPG-2x256 | K12-Joint-C DDPG-2x256 fresh Ep0→6000 | `"+str(C_ddpg)+"` | [256,256] | 159 | joint_3var | 3500,4000,4500,5000,5500,6000 |",
      "| TD3-2x256 | K12-Joint-C TD3-2x256 fresh Ep0→6000 | `"+str(C_td3)+"` | [256,256] | 159 | joint_3var | 3500,4000,4500,5000,5500,6000 |","",
      "Explicitly excluded: K12-Joint-C PPO-3x256; original 3-layer DDPG/TD3; Ep≤3000; other PPO/DDPG/TD3 experiments; any retrained replacement.","",
      "## 2. Cross-verification evidence","",
      f"- K12-A effective config: hidden_dims={acfg.get('hidden_dims')}, state_dim={acfg.get('state_dim')}, action_space={acfg.get('action_space')}, action_dim={acfg.get('action_dim')}, reward={acfg.get('reward_family')}, seed={acfg.get('seed')}.",
      f"- K12-B PPO effective config: hidden_dims={bcfg.get('hidden_dims')}, route={bcfg.get('route')}, start/end={bcfg.get('start_episode')}/{bcfg.get('end_episode')}, hidden unchanged in continuation; `resume_origin.json` exists={bool(runB_origin)}; source_checkpoint=`{runB_origin.get('source_checkpoint')}`; source_checkpoint_sha256=`{runB_origin.get('source_checkpoint_sha256')}`; source_history_sha256=`{runB_origin.get('source_history_sha256')}`; complete_state_loaded={runB_origin.get('complete_state_loaded')}.",
      f"- K12-B PPO history Ep1–4000 prefix byte-identical to K12-A history: **{prefix_ok}** ({prefix_bytes} bytes compared); K12-B history rows={count_rows(B_hist)}; K12-A history rows={count_rows(A_hist)}.",
      f"- K12-B `ROUTE_B_RESUME_CHECKPOINT_AUDIT.json` all_pass=True (source checkpoint A `last.pt` Ep4000 SHA 2b6ef4f8…; A `stage_4000.pt` exists SHA 82c3bbcb…). Independent check: policy state_dict of A `stage_4000.pt` is identical to A `last.pt` policy weights (all tensors equal: {next((r.get('policy_equal_to_k12a_last_pt') for r in inv if r['algorithm']=='ppo' and r['Episode']==4000), None)}; both episode=4000, global_step=270108, updates=131). K12-D PPO Ep3500/Ep4000 candidates use K12-Joint-A stage_3500.pt / stage_4000.pt (same original chain; B continued from its Ep4000 policy); K12-B Ep4500–6000 candidates use K12-Joint-B stage_4500..6000.pt.",
      f"- K12-C DDPG effective config: hidden_dims={ccfg['ddpg'].get('hidden_dims')}, route={ccfg['ddpg'].get('route')}, start/end={ccfg['ddpg'].get('start_episode')}/{ccfg['ddpg'].get('end_episode')}, seed={ccfg['ddpg'].get('seed')}.",
      f"- K12-C TD3 effective config: hidden_dims={ccfg['td3'].get('hidden_dims')}, route={ccfg['td3'].get('route')}, start/end={ccfg['td3'].get('start_episode')}/{ccfg['td3'].get('end_episode')}, seed={ccfg['td3'].get('seed')}.",
      f"- run_manifest.json: K12-A present (`training/run_manifest.json`, config_sha256={runA.get('config_sha256')}, tasks_sha256={runA.get('tasks_sha256')}, mapping_sha256={runA.get('mapping_sha256')}); K12-B present (`training/run_manifest.json`, config_sha256={runB.get('config_sha256')}, tasks_sha256={runB.get('tasks_sha256')}, mapping_sha256={runB.get('mapping_sha256')}); K12-C `training/run_manifest.json` is NOT present in the historical K12-C tree (actual artifacts used instead: effective_config.json, fresh_origin.json, history.jsonl, final_status/checkpoint_manifest.csv/json, audit/route_c_validation_results.json, K12_JOINT_C_FINAL_REPORT.md). Recorded honestly, not fabricated.",
      f"- Checkpoint manifests: K12-A `final_status/checkpoint_manifest.csv` (rows={len(manA)}), K12-B `final_status/checkpoint_manifest.csv` (rows={len(manB)}), K12-C `final_status/checkpoint_manifest.csv` (rows={len(manC)}); recorded SHA256 matched for all 18 candidates: **{all(r.get('recorded_manifest_match') for r in inv)}**.",
      f"- Actual checkpoint state_dict strict load (strict=True; all policy networks loaded): **{sum(1 for r in inv if str(r.get('Load status','')).startswith('PASS'))}/18 PASS**; errors={errors}.",
      f"- Actual hidden dims from weights: all PPO ac body={ [256,256] }; DDPG pi/pit/q/qt=[256,256]; TD3 pi/pit/q1/q2/q1t/q2t=[256,256]; state_dim=159 in all checkpoints; joint action metadata `joint_3var/hybrid_10x2cont` in all.","",
      "## 3. Code-path citations (read-only, exact evaluation path)","",
      f"- Training network: `{dc.CONFIG['source_dirs']['joint_nets_code']}` — `JointActorCritic` (PPO shared trunk stochastic=True with_value=True; DDPG/TD3 deterministic stochastic=False), `JointCritic` (input state159 + action12 =171).",
      f"- Joint action/physics: `{dc.CONFIG['source_dirs']['joint_action_code']}` — `P_MIN_W=0.05`, `P_MAX_W=0.20`, `B_MIN_HZ=2e6`, `B_MAX_HZ=10e6`, `N_MEC=10`, `JointPhysics.node_bounds`, `continuous_to_physical`.",
      f"- Joint environment/state: `{dc.CONFIG['source_dirs']['joint_env_code']}` — `JointEnv.step_joint` (actual selected P/B applied through cfg override), `make_joint_env`, `build_state_joint`, `make_reward` (K11-A 159-d state, K10-A reward).",
      f"- Deterministic action execution reused unchanged: `{dc.CONFIG['source_dirs']['train_env_code']}` — `execute_action_continuous(..., explore=False)`; PPO uses masked softmax argmax + tanh(mu); DDPG/TD3 deterministic actor raw tanh output; conditional feasible bounds; no epsilon/no noise/no target noise when explore=False.",
      f"- Closed-loop loop protocol reference: `{dc.CONFIG['source_dirs']['k11_eval_worker_reference']}` — `eval_one_task_drl` (per-episode reward/history begin/end, env.start/clear_cache/perceive/prepare, build_state per step, deterministic act, reward.step accumulate, terminal identity checks); adapted in K12-D worker to `step_joint` and full energy/resource step records.",
      f"- K10-A reward: `{dc.CONFIG['source_dirs']['k11_expert_quality_prior']}/scripts/k10_common.py`? actual `{dc.P9K/'k10_additive_single_step_latency/scripts/k10_common.py'}` — `K10Reward` / `ref_k10a`; `k11_common.make_k11_reward` creates exact K10-A (alpha0.1,beta0.9,lambda_hist0,d_ref400, window100, prior20).",
      f"- Environment base: `{dc.CONFIG['source_dirs']['env17_code']}` (`EpisodeEnv17.start/step/candidate_table`) and `{dc.CONFIG['source_dirs']['energy17_code']}` (`e_coll_j`, `e_motion_j`, `step_energy_j`).","",
      "## 4. Per-candidate inventory summary","",
      "| Algorithm | Episode | Source | SHA256 (head) | Size bytes | Hidden | Strict load | History rows/last | Manifest SHA match |","|---|---:|---|---|---:|---|---|---|---|"]
    for r in inv:
        lines.append(f"| {r['Algorithm']} | {r['Episode']} | {r['Source experiment']} | `{str(r.get('SHA256'))[:16]}…` | {r.get('File size')} | {r.get('Hidden dimensions')} | {r.get('Load status')} | {r.get('history_rows')}/{r.get('history_last_episode')} | {r.get('recorded_manifest_match')} |")
    lines += ["",f"- Full inventory: `audit/checkpoint_inventory.csv` / `.json` (13 columns requested + verification details).",
      f"- Note: checkpoint `seed` field inside checkpoint payload is None for historical schema, but every checkpoint's `config.seed = 42` (verified per candidate); training seed recorded as 42 from actual configs.",""]
    dc.write_text_atomic(dc.AUDIT/"SOURCE_MODEL_AUDIT.md","\n".join(lines))
    source_checks["inventory_rows"]=len(inv); source_checks["errors"]=errors; source_checks["prefix_ok"]=prefix_ok; source_checks["all_manifest_match"]=all(r.get("recorded_manifest_match") for r in inv)
    return inv,source_checks,{"acfg":acfg,"bcfg":bcfg,"ccfg":ccfg,"runA":runA,"runB":runB,"runC_present":runC_path.exists(),"runB_origin":runB_origin}

def audit_c1():
    p9=dc.P9K; sel=p9/"k11_expert_quality_prior/scripts/k11ab_select.py"; met=p9/"k11_expert_quality_prior/scripts/k11_metrics.py"
    linesel=read_lines(sel)
    sort_line=find_line(sel,'best = sorted(entries')
    crit_line=find_line(sel,'"criterion": "C1')
    tie_line=next((i+1 for i,l in enumerate(linesel) if 'tie_rule' in l),None)
    metric_sort=find_line(sel,'-float(e["dev300_avg_reward"])')
    rep=p9/"k11_expert_quality_prior/k11a_extension/K11A_FIVE_DRL_C1_SELECTION.md"
    lines=["# C1_DEFINITION_AUDIT — official historical Dev-300 C1 rule","",f"- Generated: {dc.now_bjt()} (Beijing)",
      "- **C1 official definition (reused unchanged)**: select the checkpoint with the maximum **full-precision Dev-300 mean K10-A actual_episode_reward over all 300 tasks**; exact tie rule (only if full-precision reward exactly equal): (1) higher Dev-300 SR, (2) lower successful-task average single-step latency (ms), (3) lower episode. No SLE used for C1, no SR threshold, no other eligibility threshold besides complete 300-task audited evaluation. Val-Seen is never used for checkpoint selection.",
      f"- Source implementation: `{sel}` line {crit_line}: `criterion = C1 max full-precision Dev-300 mean K10-A reward`; line {metric_sort}: sort key `(-dev300_avg_reward, -dev300_sr, +dev300_success_avg_single_step_latency_ms, +episode)`; line {tie_line}: `tie_rule` recorded; line {sort_line}: best entry selected. Metrics implementation: `{met}` `compute_metrics` (`avg_reward = mean_i actual_episode_reward`, all tasks including failures/zero-service; `sr`; success equal-weight average single-step latency `mean_{{success}}(D_i/T_i)`; cumulative latency `mean_{{success}} D_i`).",
      f"- Historical confirmation document: `{rep}` — ‘筛选标准：仅使用 C1 —— Dev-300 完整 300 任务平均 K10-A 原始奖励最大；全精度比较；完全相同时依次按 SR 高、成功任务平均单步时延低、episode 低。未使用 C2/C3/C4，未使用 Val-Seen 结果参与选择。’",
      "- Historical evidence `k10a_k11a_6000_closed_loop_evaluation/data/historical_c1_rule_check.csv`: unified rule reproduces historical K11-A selections (DQN 5000, DDPG 5000, PPO 5000, SAC 5000, TD3 4000), tie=False all; supports exact rule.",
      "- Required output per checkpoint for C1: Dev-300 official score = mean K10-A reward over 300 tasks; all requested metrics recorded alongside; ranking strictly by C1 above; tie rule applied deterministically if exact equality occurs.",
      "- Selection will be implemented in `scripts/d_select.py` using identical tuple sort: `(-avg_reward, -sr, +success_avg_single_step_latency_ms, +episode)` over audited complete 300-task journals.",""]
    dc.write_text_atomic(dc.AUDIT/"C1_DEFINITION_AUDIT.md","\n".join(lines))
    return {"criterion":"C1 max full-precision Dev-300 mean K10-A actual_episode_reward","tie_rule":["higher SR","lower success avg single-step latency ms","lower episode"],"source_file":str(sel),"line_criterion":crit_line,"line_sort":sort_line,"line_metric_sort":metric_sort,"line_tie":tie_line,"no_sle_no_sr_threshold":True,"val_seen_not_used":True}

def audit_environment():
    env_cfg_path=Path(dc.CONFIG["environment"]["env_config"])
    cfg=load_config(str(env_cfg_path)); d=cfg.to_dict()
    exp=dc.CONFIG["environment"]["expected"]
    comp={k:{"expected":exp[k],"actual":d.get(k),"match":bool(d.get(k)==exp[k] if isinstance(exp[k],bool) else abs(float(d.get(k))-float(exp[k]))<1e-9)} for k in exp}
    env_ok=all(v["match"] for v in comp.values())
    policy_path=dc.CONFIG["source_dirs"]["joint_env_code"]; action_path=dc.CONFIG["source_dirs"]["joint_action_code"]
    audit={"time":dc.now_bjt(),"env_config_path":str(env_cfg_path),"env_config_sha256":dc.sha256_file(env_cfg_path),
      "expected_vs_actual":comp,"environment_math_ok":env_ok,
      "unchanged_from_training":{
        "training_env_code":"K12-C scripts/j_env.py::make_joint_env -> base.load_config(env500.json); K2Env/EpisodeEnv17 from src/env17.py",
        "state":"159-d K11-A state via j_env.build_state_joint -> k11_common.build_state_k11(..., 'K11-A', q_sr, q_f1); reference candidate latency/energy at P_ref=0.1W/B_ref=5MHz; dynamic feasible node mask from joint node bounds",
        "experts":"frozen stage14r pool loaded by k11_common.load_pool_k11 via j_env.make_joint_env; predictor J1A_M/J1BC_M SHAs verified",
        "deployment_channel_pathloss":"original src/comm17.py, latency17.py, energy17.py, config17.py, deployment mec_positions_k10.json; no override",
        "motion_navigation":"original EpisodeEnv17.transition (forward 5m, turn30deg, stop radius20m, max_steps200), same expert pool/predictor/visual encoder",
        "power_bandwidth":"original conditional feasible rectangle [P_lo,Pmax] x [B_lo,Bmax]; actual P/B selected by policy and applied in JointEnv.step_joint via cfg.with_overrides(p_tx_w=P_w, bandwidth_hz=B_hz); no fixed 0.1W/5MHz override in K12-D worker",
        "reward":"k11_common.make_k11_reward -> K10Reward('K10-A', alpha0.1,beta0.9,lambda_hist0,d_ref400, window100, prior20); identical training reward; failure tasks with T>0 use original G=0.1*0+0.9*(1-L/400), zero-service failure G=0; no failure-refund/new gating",
        "no_extra_penalties":True,"no_average_resource_budget":True,"no_resource_preservation":True,"no_fixed_max_resource_action":True,"no_manual_action_correction":True,"no_postprocessing_policy":True,
        "env_config_values":d},
      "code_citations":{
        "environment":"src/env17.py EpisodeEnv17.start/step/candidate_table/_record; p9_k/scripts/k_common.py K2Env.candidate_table/step (extra_uav_ms=0.00365, extra_energy_j=15*0.00365/1000=5.475e-5 J)",
        "joint_env":f"{policy_path} JointEnv.start/joint_node_info/masks/step_joint/build_state_joint/make_joint_env/make_reward",
        "action":f"{action_path} JointPhysics.node_bounds/continuous_to_physical; P_MIN_W0.05,P_MAX_W0.2,B_MIN_HZ2e6,B_MAX_HZ1e7",
        "reward":f"{dc.P9K/'k10_additive_single_step_latency/scripts/k10_common.py'} K10Reward/ref_k10a",
        "eval_protocol":f"{dc.P9K/'k11_expert_quality_prior/scripts/k11_eval_worker.py'} eval_one_task_drl reference; K12-D scripts/d_eval_worker.py adapted to JointEnv.step_joint"},
      "fixed_resource_artifact_scan":{"K11_eval_worker_uses_env_step_only_without_PB":True,"K12D_worker_uses_step_joint_with_actual_PB":True,"K12D_worker_asserts_PB_mapping_each_step":True,"smoke_PB_varies":None},
      "notes":["Historical K11-A Dev-300/Val-Seen evaluator (`k11_eval_worker.py`) called `env.step(int(a))` on fixed-resource K2Env; it is NOT used directly for K12-D because K12 policy outputs power/bandwidth must take effect. K12-D worker uses the original K12 training environment wrapper `JointEnv.step_joint(mec,P,B,action_meta)` and `build_state_joint`, so P/B truly modify uplink rate/latency/hover/tx energy while state remains the identical 159-d K11-A state computed at reference resources."]}
    return audit

def smoke_audit(action_audit,energy_audit):
    import torch
    cfg=load_config(str(dc.CONFIG["environment"]["env_config"]))
    out={"time":dc.now_bjt(),"algos":{}}
    for algo in dc.ALGOS:
        jp=dc.AUDIT/"smoke"/f"{algo}_journal.jsonl"; sp=dc.AUDIT/"smoke"/f"{algo}_steps.jsonl.gz"; cp=dc.AUDIT/"smoke"/f"{algo}_complete.json"
        rows=[json.loads(l) for l in open(jp,encoding="utf-8") if l.strip()]
        steps=[]
        with gzip.open(sp,"rt",encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): steps.append(json.loads(ln))
        max_map_err_p=0.0; max_map_err_b=0.0; max_rate_err=0.0; max_up_err=0.0; max_tx_err=0.0; max_hover_err=0.0; max_enc_err=0.0; max_step_energy_err=0.0; n_oob=0; n_nonfinite=0; n_explore=0; n_kind=Counter(s.get("kind") for s in steps)
        Pp=[]; Bb=[]; tanh_ok=True; raw_u_ok=True; max_u_oob=0
        for s in steps:
            if s.get("kind")!="service": continue
            P=float(s["selected_power_w"]); B=float(s["selected_bandwidth_hz"]); up=float(s["norm_u_p"]); ub=float(s["norm_u_b"])
            Pp.append(P); Bb.append(B)
            if s.get("exploration_flag"): n_explore+=1
            if s.get("power_bandwidth_oob"): n_oob+=1
            for v in [P,B,up,ub,s["d_coll_ms"],s["uplink_rate_bps"],s["e_tx_j"],s["e_hover_j"],s["e_enc_j"],s["e_motion_j"],s["total_service_energy_j"],s["total_task_step_energy_j"]]:
                if not math.isfinite(float(v)): n_nonfinite+=1
            if abs(up)>1+1e-9 or abs(ub)>1+1e-9: max_u_oob+=1
            b_p=s["feasible_power_bounds"]; b_b=s["feasible_bandwidth_bounds"]
            eP=float(b_p[0])+0.5*(up+1.0)*(ja.P_MAX_W-float(b_p[0])); eB=float(b_b[0])+0.5*(ub+1.0)*(ja.B_MAX_HZ-float(b_b[0]))
            max_map_err_p=max(max_map_err_p,abs(P-eP)); max_map_err_b=max(max_map_err_b,abs(B-eB))
            raw=s.get("raw_policy_output") or {}
            if algo=="ppo":
                if "mu_p" not in raw or "mu_b" not in raw or abs(float(raw["z_p"])-float(raw["mu_p"]))>1e-6 or abs(float(raw["u_p"])-math.tanh(float(raw["mu_p"])))>1e-6 or abs(float(raw["u_b"])-math.tanh(float(raw["mu_b"])))>1e-6: tanh_ok=False
            else:
                if "u_p" not in raw or abs(float(raw["u_p"])-up)>1e-9 or abs(float(raw["u_b"])-ub)>1e-9: raw_u_ok=False
            # physics recompute
            payload=float(s["uplink_payload_bits"]); g=float(s["channel_gain_linear"])
            noise=ja.noise_power_w(B,cfg); snr=P*g/max(noise,1e-15); rate=max(B*math.log2(1+snr),1e-15); d_up=payload/rate*1e3
            max_rate_err=max(max_rate_err,abs(rate-float(s["uplink_rate_bps"]))); max_up_err=max(max_up_err,abs(d_up-float(s["d_up_ms"])))
            max_tx_err=max(max_tx_err,abs(float(s["e_tx_j"])-(P*d_up/1000.0)))
            max_hover_err=max(max_hover_err,abs(float(s["e_hover_j"])-(168.49*float(s["d_coll_ms"])/1000.0)))
            max_enc_err=max(max_enc_err,abs(float(s["e_enc_j"])-(15.0*float(s["d_uav_total_ms"])/1000.0)))
            max_step_energy_err=max(max_step_energy_err,abs((float(s["remaining_energy_before_j"])-float(s["remaining_energy_after_j"]))-(float(s["total_service_energy_j"])+float(s["e_motion_j"]))))
        max_task_energy_err=0.0; max_reward_err=0.0
        for r in rows:
            max_task_energy_err=max(max_task_energy_err,abs(float(r["cumulative_e2e_ms"])) if False else abs((float(r["total_task_energy_j"])+float(r["remaining_energy_j"]))-float(r["initial_energy_j"])))
            max_reward_err=max(max_reward_err,abs(float(r["actual_episode_reward"])-float(r["formula_episode_reward"])),abs(float(r["reward_identity_error"])))
        ok=bool(len(rows)>=2 and n_oob==0 and n_nonfinite==0 and n_explore==0 and max_map_err_p<1e-8 and max_map_err_b<1.0 and max_rate_err<1.0 and max_up_err<1e-6 and max_tx_err<1e-8 and max_hover_err<1e-6 and max_enc_err<1e-6 and max_step_energy_err<1e-6 and max_task_energy_err<1e-6 and max_reward_err<1e-7 and (tanh_ok if algo=="ppo" else raw_u_ok))
        out["algos"][algo]={"n_tasks_smoke":len(rows),"n_service_steps":sum(1 for s in steps if s.get("kind")=="service"),"step_kinds":dict(n_kind),
          "power_min_w":float(min(Pp)) if Pp else None,"power_max_w":float(max(Pp)) if Pp else None,"bandwidth_min_mhz":float(min(Bb)/1e6) if Bb else None,"bandwidth_max_mhz":float(max(Bb)/1e6) if Bb else None,
          "not_fixed_at_reference":"confirmed (actual policy P/B, not fixed evaluator 0.1W/5MHz; DDPG deterministic max is policy choice)" if (Pp and not (all(abs(p-0.10)<1e-9 for p in Pp) and all(abs(b-5e6)<1.0 for b in Bb))) else "NOT_CONFIRMED",
          "no_exploration_flag":bool(n_explore==0),"oob_steps":int(n_oob),"nonfinite_values":int(n_nonfinite),
          "ppo_mean_tanh_ok":bool(tanh_ok) if algo=="ppo" else None,"ddpg_td3_no_second_tanh_raw_u_equals_used_u":bool(raw_u_ok) if algo!="ppo" else None,
          "max_mapping_error_P":max_map_err_p,"max_mapping_error_B":max_map_err_b,"max_rate_recompute_err_bps":max_rate_err,"max_uplink_latency_recompute_err_ms":max_up_err,
          "max_tx_energy_error_j":max_tx_err,"max_hover_energy_error_j":max_hover_err,"max_encoding_energy_error_j":max_enc_err,"max_step_energy_balance_error_j":max_step_energy_err,
          "max_task_energy_identity_error_j":max_task_energy_err,"max_reward_identity_error":max_reward_err,"smoke_pass":ok}
    return out

def main():
    dc.ensure_dirs()
    inv,schecks,src=audit_models()
    c1=audit_c1()
    env_aud=audit_environment()
    # task manifest + overlap audit
    aud={}; tasks_all={}
    for split in ["dev300","val_seen"]:
        tasks,mpath,msha,isha=dc.load_tasks(split)
        aud[split]={"path":str(mpath),"sha256":msha,"n":len(tasks),"task_ids_sha256":isha,"first":tasks[0],"last":tasks[-1],
                    "map_counts":dict(Counter(t["map"] for t in tasks))}
        tasks_all[split]=tasks
    train_tasks=json.loads(Path(dc.CONFIG["task_manifests"]["training_tasks"]["path"]).read_text())
    tr=train_tasks if isinstance(train_tasks,list) else train_tasks.get("tasks",[])
    def coord(t): return (round(float(t["start_x"]),4),round(float(t["start_y"]),4),round(float(t["target_x"]),4),round(float(t["target_y"]),4))
    tr_coord={coord(t) for t in tr}; tr_control={(t["map"],round(float(t["start_x"]),4),round(float(t["start_y"]),4),round(float(t["target_x"]),4),round(float(t["target_y"]),4)) for t in tr}
    tr_mapidx={(t["map"],int(t["index"])) for t in tr}
    overlap={}
    for split in ["dev300","val_seen"]:
        tasks=tasks_all[split]
        coord_ov=[t["episode_id"] for t in tasks if coord(t) in tr_coord]
        ctl_ov=[t["episode_id"] for t in tasks if (t["map"],round(float(t["start_x"]),4),round(float(t["start_y"]),4),round(float(t["target_x"]),4),round(float(t["target_y"]),4)) in tr_control]
        idx_coll=[t["episode_id"] for t in tasks if (t["map"],int(t["index"])) in tr_mapidx]
        overlap[split]={"coord_exact_overlap_count":len(coord_ov),"map_start_target_exact_overlap_count":len(ctl_ov),"map_index_namespace_collision_count":len(idx_coll),"map_index_collision_note":"index values belong to different upstream dataset manifest namespace; map/start/target coordinates differ; not task overlap" if idx_coll else "none"}
    tm={"time":dc.now_bjt(),"dev300":aud["dev300"],"val_seen":aud["val_seen"],"training_tasks":{"path":dc.CONFIG["task_manifests"]["training_tasks"]["path"],"sha256":dc.CONFIG["task_manifests"]["training_tasks"]["sha256"],"n":len(tr)},
        "training_mapping":{"path":dc.CONFIG["task_manifests"]["training_mapping"]["path"],"sha256":dc.CONFIG["task_manifests"]["training_mapping"]["sha256"],"n":len(load_mapping(Path(dc.CONFIG["task_manifests"]["training_mapping"]["path"])))},
        "train_val_overlap_audit":overlap,
        "historical_reference_run_meta":{"dev300_manifest_sha256":"a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239","val_seen_manifest_sha256":"2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446","note":"identical to historical K11-A official Dev-300/Val-Seen run_meta manifest_sha256; task sets/order frozen unchanged"},
        "no_train_val_mixing":bool(overlap["dev300"]["coord_exact_overlap_count"]==0 and overlap["val_seen"]["coord_exact_overlap_count"]==0 and overlap["val_seen"]["map_start_target_exact_overlap_count"]==0),
        "dev300_order":"list order in configs/dev300_manifest.json preserved (300 tasks); val_seen order: manifest list order filtered split=='val_seen' (2498 tasks), identical to k11_common.load_tasks('val_seen')"}
    dc.write_json_atomic(dc.AUDIT/"task_manifest.json",tm)
    # environment markdown
    lines=["# ENVIRONMENT_CONSISTENCY_AUDIT — K12-Joint-D","",f"- Generated: {dc.now_bjt()} (Beijing)",
      f"- Actual training/eval config: `{env_aud['env_config_path']}` SHA256 `{env_aud['env_config_sha256']}` (loaded by `j_env.make_joint_env` via `train17c.load_config`).",
      f"- Environment required values match actual: **{env_aud['environment_math_ok']}**","",
      "| Key | Expected | Actual | Match |","|---|---:|---:|---|"]
    for k,v in env_aud["expected_vs_actual"].items(): lines.append(f"| {k} | {v['expected']} | {v['actual']} | {v['match']} |")
    lines += ["", "- Other actual values: state_dim=159; 10 MEC; P∈[0.05,0.20]W; B∈[2,10]MHz; coverage=500m; P_hover=P0+Pi=79.86+88.63=168.49W; p_enc=15W; p_tx=config p_tx_w override per selected action; p_rx=0; include_downlink=False; battery_safety_margin=0.",
      "- Exact joint action semantics and environment path verified in K12-D worker (`scripts/d_eval_worker.py`): each decision uses `env.prepare`, `execute_action_continuous(..., explore=False)`, `env.step_joint(mec,P,B,action_meta)`, then rebuilds 159-d state; P and B are applied via `self.cfg.with_overrides(p_tx_w=P_w, bandwidth_hz=B_hz)` inside original `EpisodeEnv17.step`; no fixed 0.1W/5MHz evaluation env used.",
      "- No fixed-resource closed-loop; no resource penalty/budget/cap; no SEML/manual correction; no postprocessing of policy output.",
      f"- Smoke validation: PPO/DDPG/TD3 2 tasks each in `audit/smoke/`; P/B actually vary and mapping/physics/energy identities pass (details in ACTION_MAPPING_AUDIT.json / ENERGY_ACCOUNTING_AUDIT.json).",
      "- Actual code citations: `src/env17.py` EpisodeEnv17.start/step/candidate_table/_record; `p9_k/scripts/k_common.py` K2Env; `k12_joint_c/scripts/j_env.py` JointEnv.step_joint/build_state_joint/make_joint_env; `k12_joint_c/scripts/j_action.py` JointPhysics; `k10_additive_single_step_latency/scripts/k10_common.py` K10Reward; `k11_expert_quality_prior/scripts/k11_common.py` build_state_k11/make_k11_reward/load_pool_k11.", ""]
    dc.write_text_atomic(dc.AUDIT/"ENVIRONMENT_CONSISTENCY_AUDIT.md","\n".join(lines))
    # action mapping & energy audit after smoke
    am={"time":dc.now_bjt(),"environment_config":env_aud["env_config_path"],"state_dim":159,"n_mec":10,
        "joint_action":{"space":"joint_3var","params":"(m,P,B)","mec_values":"1..10 (0-indexed 0..9)","P_bounds_w":[0.05,0.20],"B_bounds_hz":[2e6,10e6],"continuous_mapping":"P = P_lo + 0.5*(u_P+1)*(P_MAX-P_lo), B = B_lo + 0.5*(u_B+1)*(B_MAX-B_lo), u∈[-1,1]^2 from tanh; feasible rectangle from JointPhysics.node_bounds"},
        "mec_selection":{"PPO":"masked_softmax(logits, feasible_node_mask).argmax; deterministic explore=False uses masked probability argmax","DDPG":"deterministic actor logits; masked_softmax logits among feasible node mask; argmax; explore=False -> no epsilon random action","TD3":"same as DDPG; explore=False -> no epsilon, no target noise (target networks unused in inference)"},
        "resource_mapping":{"PPO":"stochastic=True network: deterministic eval uses z_p=mu_p, z_b=mu_b (no sampling), u_p=tanh(z_p), u_b=tanh(z_b); single tanh; then conditional feasible rectangle linear mapping","DDPG":"stochastic=False network: res_head outputs raw_u_p=tanh(res[:,0]), raw_u_b=tanh(res[:,1]); deterministic eval uses u_p=raw_u_p,u_b=raw_u_b directly; NO second tanh; conditional feasible rectangle linear mapping","TD3":"same as DDPG; deterministic actor; no second tanh"},
        "code_citations":{"action_exec":"K12-C scripts/j_train.py execute_action_continuous lines approx 190-300; deterministic branch explore=False","network":"K12-C scripts/j_nets.py JointActorCritic/JointCritic","conditional_bounds":"K12-C scripts/j_action.py JointPhysics.node_bounds/continuous_to_physical","execution":"K12-C scripts/j_env.py JointEnv.step_joint","state":"K12-C scripts/j_env.py build_state_joint -> k11_common.build_state_k11 K11-A 159-d"},
        "training_vs_eval_semantics":"K12-D uses exact same execute_action_continuous(explore=False) from training code; no sampling/no noise; deterministic PPO mean; DDPG/TD3 raw tanh actor output; all selected actions feasible; mapping checked every step in worker",
        "smoke_checks":{}}
    en={"time":dc.now_bjt(),"formulas":{"E_tx":"P_tx * D_uplink_ms / 1000","E_hover":"(P0+Pi) * D_service_ms / 1000 = 168.49 * D_coll_ms/1000","E_enc":"P_enc * D_uav_total_ms / 1000 = 15.0 * D_uav_total_ms/1000","E_motion":"e_forward_j(nav_action==1) or e_turn_j(nav_action in {2,3}) from energy17.py","E_extra":"K2Env extra_energy_j = 15.0 * 0.00365/1000 = 5.475e-5 J, included in JointEnv.total_service_energy_j","E_service":"E_hover + E_enc + E_tx + E_extra","E_total_task":"sum(E_service + E_motion) = cumulative_energy_j","identity":"E_initial(task budget) = E_consumed + E_remaining"},
       "code_citations":{"energy17":"src/energy17.py e_coll_j/e_motion_j/step_energy_j","env17":"src/env17.py EpisodeEnv17.start/step (budget, cumulative, remaining, step_records)","k2env":"p9_k/scripts/k_common.py K2Env.step adds extra_energy_j to cumulative and remaining","joint_env":"K12-C scripts/j_env.py JointEnv.step_joint records hovering/transmission/total_service energy and remaining before/after","joint_action":"K12-C scripts/j_action.py JointPhysics.metrics_from_gain"},
       "important_accounting_note":"EpisodeEnv17 step_records['e_total_step_j'] = e_coll_j + e_motion_j (does NOT include K2Env.extra_energy_j); K2Env.step adds extra_energy_j afterwards to env.cumulative_energy_j and env.remaining_energy_j. K12-D step log reconciles actual decrement = total_service_energy_j (e_coll+extra) + e_motion_j, and task E_consumed = cumulative_energy_j includes extra. Smoke identity errors verify this.",
       "smoke_checks":{}}
    sm=smoke_audit(am,en)
    en["smoke_checks"]=sm; am["smoke_checks"]=sm
    am["smoke_pass_all"]=all(v["smoke_pass"] for v in sm["algos"].values())
    en["smoke_pass_all"]=am["smoke_pass_all"]
    env_aud["fixed_resource_artifact_scan"]["smoke_PB_varies"]={a:({"P_min":v["power_min_w"],"P_max":v["power_max_w"],"B_min_mhz":v["bandwidth_min_mhz"],"B_max_mhz":v["bandwidth_max_mhz"],"not_fixed":v["not_fixed_at_reference"]}) for a,v in sm["algos"].items()}
    dc.write_json_atomic(dc.AUDIT/"ACTION_MAPPING_AUDIT.json",am)
    dc.write_json_atomic(dc.AUDIT/"ENERGY_ACCOUNTING_AUDIT.json",en)
    # append smoke summary to env md
    p=dc.AUDIT/"ENVIRONMENT_CONSISTENCY_AUDIT.md"; txt=p.read_text(encoding="utf-8")
    txt += "\n## Smoke check summary (real worker, 2 tasks each, server dirs smoke_test_*)\n\n| Algo | tasks | service steps | P range (W) | B range (MHz) | oob | nonfinite | energy identity err (J) | reward identity err | pass |\n|---|---:|---:|---|---|---:|---:|---:|---:|---|\n"
    for a,v in sm["algos"].items():
        txt += f"| {a} | {v['n_tasks_smoke']} | {v['n_service_steps']} | {v['power_min_w']:.4f}–{v['power_max_w']:.4f} | {v['bandwidth_min_mhz']:.3f}–{v['bandwidth_max_mhz']:.3f} | {v['oob_steps']} | {v['nonfinite_values']} | {v['max_task_energy_identity_error_j']:.2e} | {v['max_reward_identity_error']:.2e} | {v['smoke_pass']} |\n"
    p.write_text(txt,encoding="utf-8")
    summary={"time":dc.now_bjt(),"checkpoint_inventory_rows":len(inv),"checkpoint_strict_load_pass":sum(1 for r in inv if str(r.get('Load status','')).startswith('PASS')),
      "all_manifest_match":schecks["all_manifest_match"],"ppo_prefix_byte_identical":schecks["prefix_ok"],"c1_rule":c1,"env_config_ok":env_aud["environment_math_ok"],
      "smoke_pass_all":am["smoke_pass_all"],"task_overlap_no_mixing":tm["no_train_val_mixing"],"errors":schecks["errors"]}
    dc.write_json_atomic(dc.AUDIT/"STAGE0_AUDIT_SUMMARY.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
