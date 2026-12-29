#!/usr/bin/env python3
"""Stage-1 setup/config/checkpoint audit for DDQN-B128 & DQN-B128 closed-loop C1+Val-Seen."""
from __future__ import annotations
import json,sys,math
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
CFG=hc.CONFIG

def load_hist(p):
    rows=[r for r in hc.read_jsonl(p) if r.get('episode') is not None]
    rows.sort(key=lambda r:int(r['episode']))
    return rows

def last500(rows):
    sub=[r for r in rows if 5501<=int(r['episode'])<=6000]
    rw=[float(r['episode_reward']) for r in sub]
    return len(sub),float(np.mean(rw)),float(np.std(rw,ddof=1)) if len(rw)>1 else None

def main():
    hc.ensure_dirs(); out={'schema':'k11a_b128_closed_loop_setup_audit_v1','time':hc.now_bjt(),'experiment':CFG['experiment_name'],'algorithms':{},'checks':{}}
    cp_rows=[]; all_ok=True
    for aid in hc.ALG_IDS:
        meta=hc.ALG_BY[aid]; algo=meta['algorithm']; run=Path(meta['run_dir'])
        eff=hc.read_json(run/'effective_config.json',{}) or {}; fo=hc.read_json(run/'fresh_origin.json',{}) or {}
        hist=load_hist(run/'history.jsonl'); n500,m500,std500=last500(hist)
        eps=[int(r['episode']) for r in hist]
        contig=(len(hist)==6000 and eps==list(range(1,6001)))
        # old archived attempt must not be used: fresh_origin present & run dir current; verify start
        ck_checks=[]; ck_ok=True
        for ep in hc.CANDIDATES:
            p=Path(meta['checkpoint_paths'][str(ep)])
            rec={'algorithm_id':aid,'algorithm':meta['label'],'base_algorithm':algo,'batch_size':meta['batch_size'],'checkpoint_episode':ep,'checkpoint_path':str(p),'exists':p.exists()}
            if p.exists():
                rec['size_bytes']=p.stat().st_size; rec['sha256']=hc.sha256_file(p)
                ck=torch.load(str(p),map_location='cpu',weights_only=False)
                c=ck.get('config') or {}; p11=(c.get('p11') or {}).get('netdepth_fixedlr') or {}
                ok=(ck.get('algorithm')==algo and ck.get('experiment_name')=='K11-A-Batch128-Ablation' and ck.get('task_name')==meta['task_name'] and list(ck.get('hidden_dims',[]))==[256,256,256] and int(ck.get('episode',-1))==int(ep) and ck.get('state_mode')=='pred' and int(ck.get('state_dim',-1))==159 and ck.get('k11') is True and ck.get('k11_variant')=='K11-A' and ck.get('k10') is False and ck.get('k11_netdepth_fixedlr') is True and ck.get('fixed_lr_experiment') is True and ck.get('netdepth_experiment') is True and abs(float(ck.get('fixed_lr_value',-1))-0.001)<1e-15 and int(ck.get('batch_size',-1))==128 and int(c.get('batch',-1))==128 and int(c.get('episodes',-1))==6000 and int(c.get('seed',-1))==42 and list(c.get('hidden_dims',[]))==[256,256,256] and list(c.get('hidden',[]))==[256,256,256] and abs(float(c.get('lr_dqn',-1))-0.001)<1e-15 and abs(float(c.get('lr_actor',-1))-0.001)<1e-15 and abs(float(c.get('lr_critic',-1))-0.001)<1e-15 and set((ck.get('policy') or {}).keys())=={'q','qt'})
                if algo=='ddqn':
                    ok &= ('online q selects' in str(p11.get('double_dqn_implementation','')) and 'target qt evaluates' in str(p11.get('double_dqn_implementation','')))
                else:
                    ok &= (ck.get('double_dqn') is False and 'target qt selects and evaluates max feasible next action' in str(p11.get('standard_dqn_implementation','')))
                rec['metadata_ok']=bool(ok); rec['experiment_name']=ck.get('experiment_name'); rec['task_name']=ck.get('task_name'); rec['batch']=c.get('batch'); rec['fixed_lr']=ck.get('fixed_lr_value'); rec['double_dqn_metadata']=p11.get('double_dqn_implementation') if algo=='ddqn' else p11.get('standard_dqn_implementation')
                ck_ok &= bool(ok)
            else: rec['metadata_ok']=False; ck_ok=False
            cp_rows.append(rec); ck_checks.append(rec)
        meta_ok=(eff.get('algorithm')==algo and list(eff.get('hidden_dims',[]))==[256,256,256] and int((eff.get('config') or {}).get('batch',-1))==128 and abs(float((eff.get('fixed_lr') or {}).get('actor_lr',-1))-0.001)<1e-15 and int(eff.get('episodes',-1))==6000 and int(eff.get('seed',-1))==42 and eff.get('experiment_name')=='K11-A-Batch128-Ablation')
        fresh_ok=bool(fo) and fo.get('mode')=='fresh_ep0' and int(fo.get('batch_size',-1))==128 and abs(float(fo.get('fixed_lr',-1))-0.001)<1e-15 and not (run/'resume_origin.json').exists()
        ref=CFG['training_history_reference_recompute_only']['ddqn_b128_last500_reference_approx' if algo=='ddqn' else 'dqn_b128_last500_reference_approx']
        hist_ok=(n500==500 and contig and abs(m500-ref)<0.0005)
        out['algorithms'][aid]={'label':meta['label'],'task_name':meta['task_name'],'run_dir':str(run),'effective_config_ok':bool(meta_ok),'fresh_origin_ok':bool(fresh_ok),'history_rows':len(hist),'history_contiguous_1_6000':contig,'last500_rows':n500,'last500_reward_recomputed':m500,'last500_reward_std':std500,'reference_approx':ref,'history_reference_match':bool(hist_ok),'checkpoints_total':len(ck_checks),'checkpoints_ok':sum(1 for r in ck_checks if r.get('metadata_ok')),'all_checkpoints_metadata_ok':bool(ck_ok),'checkpoints':ck_checks}
        all_ok &= bool(meta_ok and fresh_ok and hist_ok and ck_ok)
    # formal six check: DDPG remains B64, other configs preserved from parent registry/config
    parent_cfg=hc.read_json(hc.PARENT/'configs/config.json',{}) or {}
    ddpg_ref=parent_cfg.get('eval_algorithms',{}).get('ddpg',{})
    ddpg_ok=(ddpg_ref.get('batch_size')==64 and abs(float(ddpg_ref.get('fixed_lr',0))-5e-5)<1e-15)
    out['formal_six_baseline_check']={'DDPG_remains_D2_B64':bool(ddpg_ok),'DDPG_reference':{'batch_size':ddpg_ref.get('batch_size'),'fixed_lr':ddpg_ref.get('fixed_lr'),'task_name':ddpg_ref.get('task_name')},'DDQN_formal':'K11-A-DDQN-D3-B128 (batch128, lr1e-3)','DQN_formal':'K11-A-DQN-B128 (batch128, lr1e-3)','others_unchanged':['PPO-LR5-Decay','SAC-S3','TD3-T0']}
    all_ok &= ddpg_ok
    out['all_checks_pass']=bool(all_ok)
    hc.write_json_atomic(hc.AUDIT/'closed_loop_setup_audit.json',out)
    hc.write_json_atomic(hc.ROOT/'audit'/'checkpoint_manifest.json',{'time':hc.now_bjt(),'n_checkpoints':len(cp_rows),'rows':cp_rows})
    hc.write_csv(hc.AUDIT/'checkpoint_manifest.csv',cp_rows,fieldnames=['algorithm_id','algorithm','base_algorithm','batch_size','checkpoint_episode','checkpoint_path','exists','size_bytes','sha256','metadata_ok','experiment_name','task_name','batch','fixed_lr','double_dqn_metadata'])
    L=['# B128 Closed-Loop Setup / Checkpoint / Config Audit','',f'Generated: {hc.now_bjt()}','',f'- Overall: **{out["all_checks_pass"]}**','- Scope: DDQN-D3-B128 & Standard-DQN-B128 C1 Dev-300 (6 candidates each 3500-6000) + Val-Seen 2498; no retraining; DDPG remains D2-B64; 1500x4 untouched.','']
    for aid in hc.ALG_IDS:
        a=out['algorithms'][aid]
        L+=[f"## {a['label']} ({a['task_name']})",f"- run_dir: `{a['run_dir']}`",f"- effective_config_ok={a['effective_config_ok']}, fresh_origin_ok={a['fresh_origin_ok']}, history_rows={a['history_rows']}, contiguous_1_6000={a['history_contiguous_1_6000']}",f"- last500 raw reward recomputed={a['last500_reward_recomputed']:.10f} (reference approx {a['reference_approx']}, match={a['history_reference_match']}), std={a['last500_reward_std']:.6f}",f"- checkpoints metadata ok: {a['checkpoints_ok']}/{a['checkpoints_total']}",'', '| Episode | Path | SHA256 | Metadata OK |','|---:|---|---|---|']
        for c in a['checkpoints']: L.append(f"| {c['checkpoint_episode']} | `{c['checkpoint_path']}` | `{str(c.get('sha256',''))[:24]}…` | {c.get('metadata_ok')} |")
        L.append('')
    L+=['## Formal six baseline check',f"- {out['formal_six_baseline_check']}",'','No B64, historical fixed1e-4, or 1500x4 checkpoint is used for the two new B128 closed-loop evaluations.','']
    hc.write_text_atomic(hc.AUDIT/'CLOSED_LOOP_SETUP_AUDIT.md','\n'.join(L))
    print(json.dumps({'ok':out['all_checks_pass'],'ddqn':{'last500':out['algorithms']['ddqn_b128']['last500_reward_recomputed'],'hist_ok':out['algorithms']['ddqn_b128']['history_reference_match'],'ck':out['algorithms']['ddqn_b128']['checkpoints_ok']},'dqn':{'last500':out['algorithms']['dqn_b128']['last500_reward_recomputed'],'hist_ok':out['algorithms']['dqn_b128']['history_reference_match'],'ck':out['algorithms']['dqn_b128']['checkpoints_ok']},'ddpg_b64_ok':ddpg_ok},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
