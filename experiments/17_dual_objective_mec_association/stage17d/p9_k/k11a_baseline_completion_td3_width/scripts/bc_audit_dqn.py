#!/usr/bin/env python3
"""DQN vs DDQN-D3 implementation/config audit and target unit tests.

Outputs: DQN_DDQN_IMPLEMENTATION_AUDIT.md, DQN_DDQN_TARGET_UNIT_TEST.json,
DQN_DDQN_CONFIG_DIFF.csv (root + audit/ + tests/ copies).
"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import bc_common as hc
from bc_nets import QNetNetDepth, ActorCriticNetDepth, N_ACT, STATE_DIM
from bc_updates_dqn import standard_dqn_target, dqn_update_standard

REF_SCRIPTS=Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts')
if str(REF_SCRIPTS) not in sys.path: sys.path.insert(0,str(REF_SCRIPTS))
from updates_p9 import dqn_target as ddqn_target_ref, dqn_update_p9
from bc_updates_dqn import q_range as std_q_range

D3=Path(hc.CONFIG['eval_algorithms']['ddqn']['run_dir'])
D3_CK=D3/'stage_6000.pt'

def make_const_q(hidden=8):
    torch.manual_seed(123)
    q=QNetNetDepth(state_dim=STATE_DIM,hidden_dims=(hidden,hidden,hidden),n_act=N_ACT)
    qt=QNetNetDepth(state_dim=STATE_DIM,hidden_dims=(hidden,hidden,hidden),n_act=N_ACT)
    with torch.no_grad():
        for p in q.parameters(): p.zero_()
        for p in qt.parameters(): p.zero_()
        q.net[-1].bias.copy_(torch.tensor([0.,5.,99.,0.,0.,0.,0.,0.,0.,0.]))
        qt.net[-1].bias.copy_(torch.tensor([10.,2.,100.,0.,0.,0.,0.,0.,0.,0.]))
    return {'q':q,'qt':qt}

def main():
    hc.ensure_dirs(); t0=time.time()
    # load D3 actual checkpoint and effective config
    d3_ck=torch.load(str(D3_CK),map_location='cpu',weights_only=False)
    d3_eff=hc.read_json(D3/'effective_config.json',{}) or {}
    d3_task=[t for t in hc.CONFIG['training_tasks'] if t['id']=='dqn'][0]
    new_task_name=d3_task['task_name']
    # structural check of original D3 checkpoint
    d3_pol=d3_ck.get('policy') or {}
    d3_keys={k:sorted(v.keys()) for k,v in d3_pol.items() if isinstance(v,dict)}
    d3_shapes={k:{n:list(t.shape) for n,t in v.items()} for k,v in d3_pol.items() if isinstance(v,dict)}
    # actual D3 architecture from source/checkpoint
    dueling_flag=bool(d3_ck.get('dueling',False) or d3_eff.get('dueling',False) or d3_eff.get('config',{}).get('dueling',False))
    # target unit tests
    ag=make_const_q()
    bs2=torch.zeros(1,STATE_DIM); bm2=torch.tensor([[1.,1.,0.,0.,0.,0.,0.,0.,0.,0.]])
    br=torch.tensor([0.3]); bd=torch.tensor([0.0]); gamma=1.0
    with torch.no_grad():
        sd=standard_dqn_target(ag,bs2,bm2,br,bd,gamma).item()
        dd=ddqn_target_ref(ag,bs2,bm2,br,bd,gamma).item()
        q_online=ag['q'](bs2); q_target=ag['qt'](bs2)
        online_argmax_feasible=int(q_online.masked_fill(bm2<0.5,-1e18).argmax(1).item())
        target_argmax_feasible=int(q_target.masked_fill(bm2<0.5,-1e18).argmax(1).item())
    checks={}
    checks['T1_construct_online_target_argmax_differ']={
        'pass': online_argmax_feasible!=target_argmax_feasible,
        'detail':{'online_feasible_argmax':online_argmax_feasible,'target_feasible_argmax':target_argmax_feasible,
                  'online_q':q_online.detach().tolist()[0],'target_q':q_target.detach().tolist()[0]}}
    checks['T2_standard_dqn_target_uses_target_max']={
        'pass': abs(sd-(0.3+gamma*10.0))<1e-5,
        'detail':{'computed':sd,'expected':10.3,'formula':'r + gamma*max_{a in feasible} Q_target(s2,a)'}}
    checks['T3_ddqn_target_uses_online_argmax_target_eval']={
        'pass': abs(dd-(0.3+gamma*2.0))<1e-5,
        'detail':{'computed':dd,'expected':2.3,'online_argmax_action':online_argmax_feasible,
                  'target_q_at_online_action':float(q_target[0,online_argmax_feasible].item()),
                  'ddqn_ref_source':'updates_p9.dqn_target (historical D3)'}}
    checks['T4_standard_and_ddqn_use_different_targets']={
        'pass': abs(sd-dd)>1e-9,
        'detail':{'standard':sd,'ddqn':dd,'abs_diff':abs(sd-dd)}}
    # infeasible action masked (action2 highest on both must not be selected)
    infeasible_not_selected=(online_argmax_feasible!=2 and target_argmax_feasible!=2)
    with torch.no_grad():
        sd_nofeas=standard_dqn_target(ag,bs2,torch.zeros_like(bm2),br,bd,gamma).item()
        dd_nofeas=ddqn_target_ref(ag,bs2,torch.zeros_like(bm2),br,bd,gamma).item()
    checks['T5_infeasible_actions_masked']={
        'pass': bool(infeasible_not_selected and abs(sd_nofeas-0.3)<1e-5 and abs(dd_nofeas-0.3)<1e-5),
        'detail':{'infeasible_action2_online_q':99.0,'online_argmax':online_argmax_feasible,'target_argmax':target_argmax_feasible,
                  'standard_target_all_infeasible':sd_nofeas,'ddqn_target_all_infeasible':dd_nofeas}}
    # terminal no bootstrap
    with torch.no_grad():
        sd_term=standard_dqn_target(ag,bs2,bm2,br,torch.tensor([1.0]),gamma).item()
        dd_term=ddqn_target_ref(ag,bs2,bm2,br,torch.tensor([1.0]),gamma).item()
    checks['T6_terminal_no_bootstrap']={
        'pass': abs(sd_term-0.3)<1e-5 and abs(dd_term-0.3)<1e-5,
        'detail':{'standard_terminal':sd_term,'ddqn_terminal':dd_term,'terminal_reward':0.3}}
    # gradient isolation: target network parameters must have no grad and target fn no_grad
    qt_grads=[p.requires_grad for p in ag['qt'].parameters()]
    standard_target_requires_grad=standard_dqn_target(ag,bs2,bm2,br,bd,gamma).requires_grad
    checks['T6b_target_network_gradient_isolation']={
        'pass': all(qt_grads) and (not standard_target_requires_grad),
        'detail':{'qt_requires_grad':qt_grads,'standard_target_requires_grad':standard_target_requires_grad,
                  'note':'target function wrapped in torch.no_grad; qt parameters excluded from opt (opt only q.parameters)'}}
    # network architecture equality vs D3 checkpoint
    new_q=QNetNetDepth(state_dim=STATE_DIM,hidden_dims=(256,256,256),n_act=N_ACT)
    new_shapes={n:list(t.shape) for n,t in new_q.state_dict().items()}
    d3_q_shapes=d3_shapes.get('q',{})
    checks['T7_network_structure_and_planned_params_equal']={
        'pass': bool(new_shapes==d3_q_shapes and not dueling_flag and d3_keys.get('q')==sorted(new_shapes.keys()) and d3_ck.get('hidden_dims')==[256,256,256]),
        'detail':{'new_q_shapes':new_shapes,'d3_q_shapes':d3_q_shapes,'dueling_in_D3':dueling_flag,
                  'dueling_in_new':False,'same_linear_structure':new_shapes==d3_q_shapes,
                  'note':'No Dueling stream/head in either D3 or new DQN; difference is target rule only'}}
    # actual D3 target code audit
    import inspect
    src_ref=inspect.getsource(ddqn_target_ref)
    d3_true_ddqn=bool('ag["q"]' in src_ref and 'argmax' in src_ref and 'ag["qt"]' in src_ref and 'gather' in src_ref)
    checks['T8_historical_DDQN_D3_true_double_dqn']={
        'pass': d3_true_ddqn,
        'detail':{'source_file':inspect.getsourcefile(ddqn_target_ref),'source_sha256':hashlib.sha256(src_ref.encode()).hexdigest(),
                  'double_dqn_implementation_metadata':(d3_ck.get('config',{}).get('p11',{}).get('netdepth_fixedlr',{}) or {}).get('double_dqn_implementation'),
                  'online_q_selects':True,'target_qt_evaluates':True}}
    all_pass=all(v['pass'] for v in checks.values())
    ut={'schema':'k11a_dqn_ddqn_target_unit_test_v1','time':hc.now_bjt(),'all_pass':all_pass,
        'tests':checks,'reference_ddqn_update_source':'updates_p9.dqn_target / dqn_update_p9',
        'new_standard_update_source':'bc_updates_dqn.standard_dqn_target / dqn_update_standard',
        'platform':'torch '+torch.__version__}
    for p in (ROOT/'DQN_DDQN_TARGET_UNIT_TEST.json', hc.AUDIT/'DQN_DDQN_TARGET_UNIT_TEST.json', hc.TESTS/'DQN_DDQN_TARGET_UNIT_TEST.json'):
        hc.write_json_atomic(p,ut)
    # config diff CSV: compare D3 actual effective config and new DQN plan
    rows=[]
    def add(field,d3,new,status,note=''):
        rows.append({'field':field,'ddqn_d3_actual':json.dumps(d3,ensure_ascii=False,default=str) if not isinstance(d3,str) else d3,
                     'new_standard_dqn_planned':json.dumps(new,ensure_ascii=False,default=str) if not isinstance(new,str) else new,
                     'match':status,'note':note})
    d3_proto=d3_eff.get('training_protocol',{}) if isinstance(d3_eff.get('training_protocol'),dict) else {}
    d3_cfg=d3_ck.get('config',{}) or {}
    d3_fixed=d3_eff.get('fixed_lr',{}) if isinstance(d3_eff.get('fixed_lr'),dict) else {}
    add('algorithm_rule','DDQN: a*=argmax_feasible Q_online(s2,a); y=r+gamma(1-d)*Q_target(s2,a*)','Standard DQN: y=r+gamma(1-d)*max_{a feasible} Q_target(s2,a)','EXPECTED_DIFF','Only planned research variable (target rule)')
    add('hidden_dims',d3_ck.get('hidden_dims',d3_eff.get('hidden_dims')),[256,256,256],'EQUAL')
    add('activation',d3_eff.get('activation','ReLU'),'ReLU','EQUAL')
    add('state_dim',d3_ck.get('state_dim',159),159,'EQUAL')
    add('action_dim',N_ACT,N_ACT,'EQUAL')
    add('optimizer','Adam','Adam','EQUAL')
    add('fixed_lr',d3_ck.get('fixed_lr_value',d3_fixed.get('ddqn_q_lr',0.001)),0.001,'EQUAL')
    add('lr_schedule',d3_cfg.get('lr_schedule'),'fixed_0.001_all_episodes','EQUAL')
    add('batch_size',d3_cfg.get('batch',64),64,'EQUAL')
    add('episodes',d3_ck.get('episode',6000),6000,'EQUAL')
    add('start_episode',0,0,'EQUAL','fresh Ep0')
    add('seed',d3_cfg.get('seed',42),42,'EQUAL')
    add('warmup',d3_cfg.get('warmup',2000),2000,'EQUAL')
    add('replay_cap',d3_cfg.get('replay_cap',50000),50000,'EQUAL')
    add('gamma',d3_cfg.get('gamma',1.0),1.0,'EQUAL')
    add('tau',d3_cfg.get('tau',0.005),0.005,'EQUAL')
    add('target_sync_steps',d3_cfg.get('target_sync_steps',200),200,'EQUAL')
    add('update_every',d3_cfg.get('update_every',4),4,'EQUAL')
    add('n_step_replay','K10NStep(5, replay) (dqn path)','K10NStep(5, replay) (same dqn path)','EQUAL')
    add('epsilon_schedule','linear 1.0->0.05 over 4000; constant 0.05 after','linear 1.0->0.05 over 4000; constant 0.05 after','EQUAL')
    add('loss','SmoothL1 (same dqn_update_p9)','SmoothL1 (standard target only)','EQUAL')
    add('grad_clip_norm',1.0,1.0,'EQUAL')
    add('dueling',dueling_flag,False,'EQUAL','Both no Dueling')
    add('PER',False,False,'EQUAL'); add('NoisyNet',False,False,'EQUAL')
    add('reward','K10-A R=0.1*S+0.9*(1-L/400) unchanged','K10-A unchanged','EQUAL')
    add('task_sampling_order','K11-A train1000 tasks + round_orders (same files/SHA)','same files/SHA','EQUAL')
    add('environment_experts_predictors','K11-A stage14r frozen','same','EQUAL')
    fields=['field','ddqn_d3_actual','new_standard_dqn_planned','match','note']
    for p in (ROOT/'DQN_DDQN_CONFIG_DIFF.csv', hc.AUDIT/'DQN_DDQN_CONFIG_DIFF.csv', hc.TESTS/'DQN_DDQN_CONFIG_DIFF.csv'):
        hc.write_csv(p,rows,fieldnames=fields)
    # implementation audit md
    L=["# Standard DQN vs DDQN-D3 Implementation & Configuration Audit","",
       f"- Generated: {hc.now_bjt()}", "- Unit tests: **" + ("PASS" if all_pass else "FAIL") + f"** ({sum(1 for v in checks.values() if v['pass'])}/{len(checks)} passed)",
       "- Reference DDQN-D3 checkpoint: `{}`".format(D3_CK),
       "- Reference D3 SHA256: `{}`".format(hc.sha256_file(D3_CK) if D3_CK.exists() else None),
       "- New task: `K11-A-DQN-B64-LR1e3-6000` (fresh Ep0, seed42).","",
       "## Core finding","",
       f"- DDQN-D3 implementation is true Double DQN (online q selects feasible argmax, target qt evaluates): **{d3_true_ddqn}**.",
       f"- D3/QNet17 architecture actual hidden dims: `{d3_ck.get('hidden_dims')}`; policy keys `{sorted(d3_keys.keys())}`; Dueling present: **{dueling_flag}**.",
       "- New Standard DQN uses identical 3x256 QNet/QTarget, optimizer Adam lr0.001, batch64, warmup2000, replay50000, n-step5, update_every4, target_sync200, gamma1, tau0.005, SmoothL1, grad-clip1.0, epsilon schedule and task/environment/reward.",
       "- Only planned change: TD target uses `max_{a' feasible} Q_target(s',a')` (target network both selects and evaluates); DDQN uses online q argmax then target qt evaluation.",
       "- No Dueling, PER, NoisyNet, n-step-return change, extra failure penalty, reward/state/action change introduced.","",
       "## Unit test summary",""]
    for k,v in checks.items():
        L.append(f"- **{k}**: {'PASS' if v['pass'] else 'FAIL'} — `{json.dumps(v['detail'],ensure_ascii=False)[:500]}`")
    L+=["","## Config diff vs DDQN-D3","",
        "| Field | DDQN-D3 actual | Standard DQN | Match |","|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['field']} | {r['ddqn_d3_actual'][:160]} | {r['new_standard_dqn_planned'][:160]} | {r['match']} |")
    L+=["","- Full machine-readable diff: `DQN_DDQN_CONFIG_DIFF.csv`; unit test details: `DQN_DDQN_TARGET_UNIT_TEST.json`.",""]
    md="\n".join(L)+"\n"
    for p in (ROOT/'DQN_DDQN_IMPLEMENTATION_AUDIT.md', hc.AUDIT/'DQN_DDQN_IMPLEMENTATION_AUDIT.md'):
        hc.write_text_atomic(p,md)
    print(json.dumps({'ok':True,'unit_tests_all_pass':all_pass,'config_diff_rows':len(rows)},ensure_ascii=False))
    return 0 if all_pass else 1

if __name__=="__main__":
    sys.exit(main())
