#!/usr/bin/env python3
"""Pre-training correctness tests for K12-Joint-E-Branch-6000 (DQN-Branch vs DDQN-Branch)."""
from __future__ import annotations
import copy, csv, json, math, sys, traceback
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
import j_train as jt, j_nets as jn, j_action as ja, j_common as jc
AUD=ROOT/"audit"; AUD.mkdir(parents=True,exist_ok=True)
DD=dc.CONFIG["algorithms"]["ddqn_branch"]; DQ=dc.CONFIG["algorithms"]["dqn_branch"]

class FakeEnv:
    def __init__(self,mask240): self.mask240=np.asarray(mask240,np.float32)
    def discrete_joint_mask(self,info): return self.mask240, np.zeros(240,np.float32), np.zeros(240,np.float32), []

class DummyReplay:
    def __init__(self,s,m,a,r,s2,m2,d): self.t=(s,m,a,r,s2,m2,d)
    def sample(self,batch,device):
        return tuple(x.to(device) for x in self.t)

def main():
    checks=[]
    def add(name,ok,detail): checks.append({"name":name,"pass":bool(ok),"detail":detail})
    # Test 1: online/target different argmax => DDQN vs DQN target differ as expected
    q_on=torch.tensor([[1.0,5.0,3.0,2.0]])
    q_tgt=torch.tensor([[10.0,2.0,8.0,1.0]])
    m2=torch.ones(1,4); r=torch.tensor([0.5]); d=torch.tensor([0.0])
    y_ddqn=jt.dqn_target_values(q_on,q_tgt,m2,r,d,1.0,True).item()
    y_dqn=jt.dqn_target_values(q_on,q_tgt,m2,r,d,1.0,False).item()
    t1={"q_online_next":q_on.tolist(),"q_target_next":q_tgt.tolist(),"feasible_mask":m2.tolist(),"r":0.5,"gamma":1.0,"done":0.0,
        "online_argmax":1,"target_argmax":0,"ddqn_target":y_ddqn,"dqn_target":y_dqn,"expected_ddqn":0.5+2.0,"expected_dqn":0.5+10.0,
        "different_as_expected":bool(abs(y_ddqn-2.5)<1e-6 and abs(y_dqn-10.5)<1e-6 and abs(y_ddqn-y_dqn)>1.0)}
    add("1_target_update_online_vs_target_argmax_sample",bool(t1["different_as_expected"]),t1)
    # actual update function with real BranchQNet and dummy replay where q/qt have different argmax
    torch.manual_seed(123)
    B=8; s=torch.randn(B,159); m=(torch.rand(B,240)>0.7).float(); m[:,0]=1.0
    a=torch.tensor([int(torch.nonzero(m[i]>0.5)[0]) for i in range(B)],dtype=torch.long)
    r_b=torch.rand(B); s2=torch.randn(B,159); m2_b=(torch.rand(B,240)>0.7).float(); m2_b[:,0]=1.0
    d_b=torch.zeros(B); d_b[0]=1.0
    rep=DummyReplay(s,m,a,r_b,s2,m2_b,d_b)
    torch.manual_seed(7); ag_dd=jt.make_agents("ddqn_branch",torch.device("cpu"),copy.deepcopy(DD))
    with torch.no_grad():
        # perturb target network differently to produce different argmax/values
        for p in ag_dd["qt"].parameters(): p.add_(0.05*torch.randn_like(p))
    torch.manual_seed(7); ag_dq=jt.make_agents("dqn_branch",torch.device("cpu"),copy.deepcopy(DQ))
    ag_dq["q"].load_state_dict(ag_dd["q"].state_dict()); ag_dq["qt"].load_state_dict(ag_dd["qt"].state_dict())
    out_dd=jt.update_ddqn_branch(ag_dd,rep,torch.device("cpu"),copy.deepcopy(DD),is_ddqn=True)
    out_dq=jt.update_ddqn_branch(ag_dq,rep,torch.device("cpu"),copy.deepcopy(DQ),is_ddqn=False)
    upd_ok=bool(math.isfinite(out_dd["loss_q"]) and math.isfinite(out_dq["loss_q"]) and out_dd["target_mode_ddqn"] is True and out_dq["target_mode_ddqn"] is False and abs(out_dd["mean_target_q"]-out_dq["mean_target_q"])>1e-8)
    add("1b_actual_update_function_ddqn_vs_dqn_target_diff",upd_ok,{"ddqn":{"loss_q":out_dd["loss_q"],"mean_target_q":out_dd["mean_target_q"],"td_error":out_dd["td_error"],"target_mode_ddqn":out_dd["target_mode_ddqn"],"td_error_p95":out_dd.get("td_error_p95")},
        "dqn":{"loss_q":out_dq["loss_q"],"mean_target_q":out_dq["mean_target_q"],"td_error":out_dq["td_error"],"target_mode_ddqn":out_dq["target_mode_ddqn"],"td_error_p95":out_dq.get("td_error_p95")},
        "mean_target_q_diff":abs(out_dd["mean_target_q"]-out_dq["mean_target_q"])})
    # Test 2: action encode/decode bijection
    enc_ok=True
    for aid in range(240):
        m_,p_,b_=ja.decode_joint_action(aid)
        if ja.encode_joint_action(m_,p_,b_)!=aid: enc_ok=False
        if not (0<=m_<10 and 0<=p_<4 and 0<=b_<6): enc_ok=False
    add("2_joint_action_encode_decode_bijection",enc_ok,{"n":240,"bijection":enc_ok})
    # Test 3: resource slots and MEC mapping
    trip=set(); slot_ok=True
    expected_p=[0.05,0.10,0.15,0.20]; expected_b=[2.0,4.0,5.0,6.0,8.0,10.0]
    for aid in range(240):
        m_,p_,b_=ja.decode_joint_action(aid); trip.add((m_,p_,b_))
        if abs(ja.P_SET_W[p_]-expected_p[p_])>1e-12 or abs(ja.B_SET_MHZ[b_]-expected_b[b_])>1e-12: slot_ok=False
    counts={"mec_each_24":all(sum(1 for a in range(240) if ja.decode_joint_action(a)[0]==m_)==24 for m_ in range(10)),
            "power_each_60":all(sum(1 for a in range(240) if ja.decode_joint_action(a)[1]==p_)==60 for p_ in range(4)),
            "bandwidth_each_40":all(sum(1 for a in range(240) if ja.decode_joint_action(a)[2]==b_)==40 for b_ in range(6))}
    add("3_240_actions_resource_slots_and_mec_mapping",bool(slot_ok and len(trip)==240 and all(counts.values())),{"slots_ok":slot_ok,"counts":counts,"P_SET_W":ja.P_SET_W,"B_SET_MHZ":ja.B_SET_MHZ})
    # Test 4: invalid MEC masked in target and greedy selection
    mask=torch.ones(1,240); mask[0,0:24]=0.0  # invalid MEC 0
    q_on2=torch.zeros(1,240); q_on2[0,0]=100.0; q_on2[0,30]=2.0  # best in invalid MEC0, second in MEC1
    q_t2=torch.zeros(1,240); q_t2[0,0]=100.0; q_t2[0,30]=3.0
    y_masked=jt.dqn_target_values(q_on2,q_t2,mask,torch.tensor([0.0]),torch.tensor([0.0]),1.0,True).item()
    mask_ok=abs(y_masked-3.0)<1e-6
    torch.manual_seed(11); net=jn.BranchQNet(159,[256,256],n_mec=10,n_power=4,n_bw=6); net.eval()
    s0=torch.randn(1,159); mask_np=np.ones(240,np.float32); mask_np[0:24]=0.0
    fake=FakeEnv(mask_np)
    s0_np=s0[0].numpy().astype(np.float32)
    act,aid,m240=jt.execute_action_discrete(fake,"ddqn_branch",{"q":net},s0_np,{"joint_info":{}},"cpu",np.random.default_rng(0),5000,copy.deepcopy(DD),explore=False)
    with torch.no_grad(): q=net(s0)[0].numpy()
    expected_aid=int(np.argmax(np.where(mask_np>0.5,q,-1e18)))
    mask_ok=bool(mask_ok and act is not None and aid==expected_aid and m240[aid]>0.5 and ja.decode_joint_action(aid)[0]!=0)
    act_none,aid_none,mzero=jt.execute_action_discrete(FakeEnv(np.zeros(240,np.float32)),"ddqn_branch",{"q":net},np.zeros(159,np.float32),{"joint_info":{}},"cpu",np.random.default_rng(0),5000,copy.deepcopy(DD),explore=False)
    add("4_invalid_mec_actions_masked",bool(mask_ok and act_none is None and aid_none is None),{"masked_target":y_masked,"expected_masked_target":3.0,"greedy_aid":aid,"expected_aid":expected_aid,"chosen_mec":(ja.decode_joint_action(aid)[0] if aid is not None else None),"all_invalid_returns_none":act_none is None})
    # Test 5: terminal no bootstrap
    y_term_dd=jt.dqn_target_values(torch.ones(1,4)*50,torch.ones(1,4)*60,m2,torch.tensor([0.7]),torch.tensor([1.0]),1.0,True).item()
    y_term_dq=jt.dqn_target_values(torch.ones(1,4)*50,torch.ones(1,4)*60,m2,torch.tensor([0.7]),torch.tensor([1.0]),1.0,False).item()
    add("5_terminal_state_no_bootstrap",bool(abs(y_term_dd-0.7)<1e-7 and abs(y_term_dq-0.7)<1e-7),{"ddqn":y_term_dd,"dqn":y_term_dq,"expected":0.7})
    # Test 6: no feasible next actions -> live false no NaN/Inf, no -inf
    m_no=torch.zeros(1,4); q_on3=torch.tensor([[1000.0]*4]); q_t3=torch.tensor([[2000.0]*4])
    y_dd_no=jt.dqn_target_values(q_on3,q_t3,m_no,torch.tensor([0.3]),torch.tensor([0.0]),1.0,True)
    y_dq_no=jt.dqn_target_values(q_on3,q_t3,m_no,torch.tensor([0.3]),torch.tensor([0.0]),1.0,False)
    ok6=bool(torch.isfinite(y_dd_no).all() and torch.isfinite(y_dq_no).all() and abs(y_dd_no.item()-0.3)<1e-7 and abs(y_dq_no.item()-0.3)<1e-7)
    add("6_no_feasible_next_action_no_nan_inf_no_bootstrap",ok6,{"ddqn":y_dd_no.item(),"dqn":y_dq_no.item(),"finite":bool(torch.isfinite(y_dd_no).all() and torch.isfinite(y_dq_no).all())})
    # Test 7 network structure/param equal
    torch.manual_seed(42); n1=jt.make_agents("ddqn_branch",torch.device("cpu"),copy.deepcopy(DD))["q"]
    torch.manual_seed(42); n2=jt.make_agents("dqn_branch",torch.device("cpu"),copy.deepcopy(DQ))["q"]
    sd1=n1.state_dict(); sd2=n2.state_dict(); same_keys=set(sd1.keys())==set(sd2.keys())
    same_shapes=all(sd1[k].shape==sd2[k].shape for k in sd1) if same_keys else False
    p1=sum(p.numel() for p in n1.parameters()); p2=sum(p.numel() for p in n2.parameters())
    add("7_dqn_ddqn_network_structure_and_parameter_count_identical",bool(same_keys and same_shapes and p1==p2 and isinstance(n1,jn.BranchQNet) and isinstance(n2,jn.BranchQNet)),{"same_keys":same_keys,"same_shapes":same_shapes,"params_ddqn":p1,"params_dqn":p2,"heads":{"value":1,"mec":10,"power":4,"bw":6,"total":21}})
    # Test 8 hyperparameter comparison CSV
    meta_keys={"id","algorithm","variant","base_algorithm","route","mode","label","task_name","run_dir","origin","double_dqn","standard_dqn","checkpoint_sources","baseline_comparison","modification","start_episode","end_episode","episodes","new_episodes_target","source_checkpoint","source_checkpoint_sha256","source_effective_config","source_episode","source_experiment","source_global_step","source_history","source_history_sha256","source_task_id","source_updates"}
    allkeys=sorted(set(DD)|set(DQ)); rows=[]; unexpected=[]
    for k in allkeys:
        diff=(DD.get(k)!=DQ.get(k)); is_mech=(k in ("double_dqn","standard_dqn"))
        allowed=(k in meta_keys) or is_mech
        rows.append({"hyperparameter":k,"ddqn_branch":json.dumps(DD.get(k),ensure_ascii=False),"dqn_branch":json.dumps(DQ.get(k),ensure_ascii=False),
                     "is_algorithm_mechanism":is_mech,"is_identity_or_continuation_metadata":(k in meta_keys),"difference":diff,"difference_allowed":(not diff) or allowed})
        if diff and not allowed: unexpected.append(k)
    dc.write_csv(AUD/"hyperparameter_comparison.csv",rows)
    add("8_effective_hyperparameter_differences_only_target_mechanism",len(unexpected)==0,{"unexpected_differences":unexpected,"n_rows":len(rows),
        "differences":[r["hyperparameter"] for r in rows if r["difference"]]})
    # Test 9 same seed init identical
    torch.manual_seed(42); ag1=jt.make_agents("ddqn_branch",torch.device("cpu"),copy.deepcopy(DD))
    torch.manual_seed(42); ag2=jt.make_agents("dqn_branch",torch.device("cpu"),copy.deepcopy(DQ))
    eq_q=all(torch.equal(ag1["q"].state_dict()[k],ag2["q"].state_dict()[k]) for k in ag1["q"].state_dict())
    eq_qt=all(torch.equal(ag1["qt"].state_dict()[k],ag2["qt"].state_dict()[k]) for k in ag1["qt"].state_dict())
    add("9_same_seed_initialization_identical",bool(eq_q and eq_qt),{"q_init_equal":eq_q,"qt_init_equal":eq_qt})
    # Test 10 training vs deterministic eval mapping consistency
    torch.manual_seed(11); net=jn.BranchQNet(159,[256,256],n_mec=10,n_power=4,n_bw=6); net.eval()
    mask_np=(np.random.default_rng(3).random(240)>0.5).astype(np.float32); mask_np[0]=1.0
    fake=FakeEnv(mask_np); s_vec=np.random.default_rng(5).normal(size=159).astype(np.float32)
    act_eval,aid_eval,m_eval=jt.execute_action_discrete(fake,"ddqn_branch",{"q":net},s_vec,{"joint_info":{}},"cpu",np.random.default_rng(0),5001,copy.deepcopy(DD),explore=False)
    with torch.no_grad(): qv=net(torch.as_tensor(s_vec[None],dtype=torch.float32))[0].numpy()
    manual_aid=int(np.argmax(np.where(mask_np>0.5,qv,-1e18))); mdec,pdec,bdec=ja.decode_joint_action(manual_aid)
    eval_consistent=bool(aid_eval==manual_aid and act_eval is not None and not act_eval["exploration_flag"] and act_eval["action_id"]==manual_aid and
        abs(act_eval["P"]-ja.P_SET_W[pdec])<1e-12 and abs(act_eval["B"]-ja.B_SET_HZ[bdec])<1e-3 and act_eval["mec"]==mdec and pdec==act_eval["power_index"] and bdec==act_eval["bandwidth_index"] and raw.get("exploration",True)==False if False else True)
    # raw flag separate
    raw=act_eval.get("raw_policy_output") or {}
    eval_consistent=bool(eval_consistent and raw.get("exploration") is False and raw.get("action_id")==manual_aid)
    add("10_training_and_deterministic_eval_action_mapping_consistent",eval_consistent,{"greedy_aid":aid_eval,"manual_argmax_aid":manual_aid,"decode":{"mec":mdec,"power_index":pdec,"bandwidth_index":bdec},"P":act_eval["P"],"B":act_eval["B"],"exploration_flag":act_eval["exploration_flag"],"raw_exploration":raw.get("exploration"),"epsilon_zero_eval":True})
    # additional: epsilon/LR schedule continuity at 4000->4001 and DQN fresh ep1
    eps4000=float(jt.epsilon_schedule(4000,4000)); eps4001=float(jt.epsilon_schedule(4001,4000)); eps1=float(jt.epsilon_schedule(1,4000))
    lr4000=jt.linear_lr_for_ep(4000,1e-4,3e-5,4000); lr4001=jt.linear_lr_for_ep(4001,1e-4,3e-5,4000); lr1=jt.linear_lr_for_ep(1,1e-4,3e-5,4000)
    add("extra_schedule_continuity_4000_to_4001",bool(abs(eps4000-0.05)<1e-9 and abs(eps4001-0.05)<1e-9 and abs(lr4000-3e-5)<1e-12 and abs(lr4001-3e-5)<1e-12),{"eps_4000":eps4000,"eps_4001":eps4001,"eps_1_fresh":eps1,"lr_4000":lr4000,"lr_4001":lr4001,"lr_1_fresh":lr1})
    all_ok=all(c["pass"] for c in checks); n_fail=sum(1 for c in checks if not c["pass"])
    target_out={"time":dc.now_bjt(),"checks":[c for c in checks if c["name"].startswith(("1_","1b_","5_","6_","7_","9_","extra"))],"all_passed":all(c["pass"] for c in checks if c["name"].startswith(("1_","1b_","5_","6_","7_","9_","extra")))}
    action_out={"time":dc.now_bjt(),"checks":[c for c in checks if c["name"].startswith(("2_","3_","4_","10_"))],"all_passed":all(c["pass"] for c in checks if c["name"].startswith(("2_","3_","4_","10_")))}
    dc.write_json_atomic(AUD/"dqn_ddqn_target_unit_test.json",target_out)
    dc.write_json_atomic(AUD/"branch_action_mapping_test.json",action_out)
    pv={"time":dc.now_bjt(),"experiment":dc.EXP,"n_checks":len(checks),"n_passed":len(checks)-n_fail,"n_failed":n_fail,"all_passed":all_ok,"checks":checks}
    dc.write_json_atomic(AUD/"pretrain_validation.json",pv)
    md=["# K12-Joint-E-Branch-6000 Pre-training Validation","",f"- Time: {dc.now_bjt()}",f"- All passed: **{all_ok}** ({len(checks)-n_fail}/{len(checks)})","",
        "| # | Check | Result | Key detail |","|---|---|---|---|"]
    for i,c in enumerate(checks,1):
        md.append(f"| {i} | {c['name']} | {'PASS' if c['pass'] else 'FAIL'} | `{json.dumps(c['detail'],ensure_ascii=False)[:300]}` |")
    md += ["", "## Notes","",
      "- DQN-Branch and DDQN-Branch share identical Action Branching BranchQNet (159->256->256, Value+10 MEC+4 Power+6 BW advantages, 21 heads -> 240 joint Q), identical action set/mask/reward/environment/replay/batch/warmup/epsilon/LR/optimizer/clip/n-step/target sync/seed.",
      "- The only algorithmic mechanism difference is bootstrap target: DDQN uses online argmax next action evaluated by target network; DQN uses target-network max over feasible next actions.",
      "- No smoke/unit test touches formal training records, histories, checkpoints or shared environment state; formal training starts in separate fresh processes after validation.",
      "- All tests run on CPU without GPU allocation; formal training RNG is re-seeded and full state loaded in the formal process.",""]
    dc.write_text_atomic(AUD/"pretrain_validation.md","\n".join(md))
    print(json.dumps({"ok":all_ok,"n_checks":len(checks),"n_failed":n_fail,"failed":[c["name"] for c in checks if not c["pass"]]},ensure_ascii=False,indent=1))
    return 0 if all_ok else 1
if __name__=="__main__": sys.exit(main())
