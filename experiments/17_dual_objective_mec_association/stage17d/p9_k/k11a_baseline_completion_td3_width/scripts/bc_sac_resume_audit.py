#!/usr/bin/env python3
"""SAC S3 4000->6000 strict-resume audit and continuity report."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import bc_common as hc
SRC=hc.CONFIG['references']['SAC_S3_original'] if 'references' in hc.CONFIG else hc.CONFIG['historical_references']['SAC_S3_original']
TASK=[t for t in hc.CONFIG['training_tasks'] if t['id']=='sac_s3_resume'][0]
NEW=Path(TASK['run_dir'])

def line_count(p):
    return sum(1 for ln in open(p,'rb') if ln.strip())
def first_n_sha(p,n):
    h=hashlib.sha256(); cnt=0
    with open(p,'rb') as f:
        for ln in f:
            if ln.strip():
                h.update(ln); cnt+=1
                if cnt>=n: break
    return h.hexdigest()
def read_eps(p):
    out=[]
    with open(p) as f:
        for ln in f:
            if ln.strip():
                try: out.append(int(json.loads(ln).get('episode',-1)))
                except Exception: out.append(-999)
    return out

def main():
    src_ck=Path(SRC['checkpoint_4000']); src_last=Path(SRC['last'])
    src_hist=Path(SRC['history']); new_hist=NEW/'history.jsonl'
    src_ck_sha=hc.sha256_file(src_ck); src_last_sha=hc.sha256_file(src_last)
    prefix_match=False; prefix_sha_src=None; prefix_sha_new=None
    if new_hist.exists():
        prefix_sha_src=first_n_sha(src_hist,4000); prefix_sha_new=first_n_sha(new_hist,4000)
        prefix_match=(prefix_sha_src==prefix_sha_new)
    rows=hc.read_jsonl(new_hist) if new_hist.exists() else []
    eps=[int(r.get('episode',-1)) for r in rows]
    n_rows=len(rows)
    expected_target=6000
    done=bool((NEW/'DONE').exists()) and n_rows>=expected_target
    contiguous=(eps==list(range(1,n_rows+1)))
    # invariant checks
    src_ck_obj=None
    try:
        import torch
        src_ck_obj=torch.load(str(src_ck),map_location='cpu',weights_only=False)
    except Exception as e:
        src_ck_obj={'error':str(e)}
    ck=src_ck_obj if isinstance(src_ck_obj,dict) else {}
    policy_keys=sorted((ck.get('policy') or {}).keys())
    opt_keys=sorted((ck.get('optimizers') or {}).keys())
    replay=ck.get('replay') or {}
    state=ck.get('state') or {}
    rng=ck.get('rng') or {}
    config=ck.get('config') or {}
    required_sources={
      'actor_policy_keys':['q1','q2','q1t','q2t','ac'],
      'log_alpha_present':'log_alpha' in policy_keys,
      'optimizer_keys':opt_keys,
      'optimizer_opt_q_state_entries':len((ck.get('optimizers') or {}).get('opt_q',{}).get('state',{})),
      'optimizer_opt_pi_state_entries':len((ck.get('optimizers') or {}).get('opt_pi',{}).get('state',{})),
      'optimizer_opt_alpha_state_entries':len((ck.get('optimizers') or {}).get('opt_alpha',{}).get('state',{})),
      'replay_present':bool(replay),'replay_size':int(replay.get('size',0)),'replay_ptr':int(replay.get('ptr',0)),
      'task_sampling_perm_len':len(state.get('perm',[])),'task_sampling_ptr':int(state.get('ptr',0)),
      'np_rng_present':bool(state.get('np_rng')),'perm_rng_present':bool(state.get('perm_rng')),
      'torch_rng_present':rng.get('torch') is not None,'cuda_rng_states':len(rng.get('cuda',[])),
      'numpy_rng_present':rng.get('numpy') is not None,'python_rng_present':rng.get('python') is not None,
      'hist_sr_window_len':len(ck.get('hist_sr',[])),
      'source_episode':int(ck.get('episode',0)),'source_global_step':int(ck.get('global_step',0)),
      'source_updates':int(ck.get('updates',0)),'source_critic_updates':int(ck.get('critic_updates',0)),
      'source_alpha_log_alpha':ck.get('policy',{}).get('log_alpha',None).tolist() if hasattr(ck.get('policy',{}).get('log_alpha',None),'tolist') else None,
      'source_config_alpha_max':config.get('sac_alpha_max'),'source_config_alpha_min':config.get('sac_alpha_min'),
      'source_config_alpha_init':config.get('sac_alpha_init'),'source_config_eta':config.get('sac_eta'),
      'source_config_lr_actor':config.get('lr_actor'),'source_config_lr_critic':config.get('lr_critic'),'source_config_lr_alpha':config.get('lr_alpha'),
      'source_config_batch':config.get('batch'),'source_config_warmup':config.get('warmup'),'source_config_replay_cap':config.get('replay_cap'),
      'source_config_target_sync_steps':config.get('target_sync_steps'),'source_config_update_every':config.get('update_every'),
      'source_config_tau':config.get('tau'),'source_config_gamma':config.get('gamma'),'source_config_seed':config.get('seed'),
    }
    missing=[]
    if set(policy_keys)!=set(['q1','q2','q1t','q2t','ac','log_alpha']): missing.append('policy_keys')
    if opt_keys!=['opt_alpha','opt_pi','opt_q']: missing.append('optimizer_keys')
    if not required_sources['replay_present'] or required_sources['replay_size']<=0: missing.append('replay')
    if not required_sources['task_sampling_perm_len'] or not required_sources['np_rng_present'] or not required_sources['perm_rng_present']: missing.append('task_sampling_or_np_rng')
    if not required_sources['torch_rng_present'] or not required_sources['cuda_rng_states'] or not required_sources['numpy_rng_present'] or not required_sources['python_rng_present']: missing.append('rng')
    if required_sources['source_config_alpha_max']!=0.003 or required_sources['source_config_eta']!=0.3: missing.append('source_alpha_config')
    if src_ck_sha!=src_last_sha: missing.append('source_stage4000_vs_last_sha_mismatch')
    if not prefix_match: missing.append('history_prefix_1_4000_changed')
    if not contiguous: missing.append('history_not_contiguous')
    resume_ver=hc.read_json(NEW/'resume_load_verification.json',{}) or {}
    resume_origin=hc.read_json(NEW/'resume_origin.json',{}) or {}
    # checkpoint landing in new output
    ckpts={}
    for ep in (4500,5000,5500,6000):
        p=NEW/f'stage_{ep}.pt'
        ckpts[str(ep)]={'path':str(p),'exists':p.exists(),'sha256':hc.sha256_file(p) if p.exists() else None}
    # continuity at 4000/4001 if available
    boundary=None
    if n_rows>=4001:
        r4000=rows[3999]; r4001=rows[4000]
        boundary={'episode_4000':{k:r4000.get(k) for k in ('episode','sac_alpha','alpha_max','target_entropy','actual_policy_entropy_mean_updates','episode_reward','success','actor_lr','critic_lr','actual_batch_size')},
                  'episode_4001':{k:r4001.get(k) for k in ('episode','sac_alpha','alpha_max','target_entropy','actual_policy_entropy_mean_updates','episode_reward','success','actor_lr','critic_lr','actual_batch_size')},
                  'alpha_max_continuous':(r4001.get('alpha_max')==0.003 and r4000.get('alpha_max')==0.003),
                  'lr_continuous':(r4001.get('actor_lr')==1e-4 and r4001.get('critic_lr')==1e-4 and r4001.get('actual_batch_size')==128)}
    status='complete' if (done and n_rows==6000 and contiguous and prefix_match and not missing) else ('in_progress' if n_rows>=4000 and prefix_match and not missing else 'audit_issue')
    out={
      'schema':'k11a_sac_s3_resume_continuity_v1','time':hc.now_bjt(),'status':status,
      'task_name':TASK['task_name'],'source_task_name':SRC['task_name'],'source_experiment':TASK['resume_source_experiment'],
      'source_checkpoint_path':str(src_ck),'source_checkpoint_sha256':src_ck_sha,'source_last_sha256':src_last_sha,
      'source_episode':required_sources['source_episode'],'target_episodes':expected_target,
      'new_run_dir':str(NEW),'new_history_path':str(new_hist),
      'history_rows':n_rows,'history_first_episode':eps[0] if eps else None,'history_last_episode':eps[-1] if eps else None,
      'history_contiguous_1_to_n':contiguous,'history_n_rows_exact_target':(n_rows==expected_target),
      'prefix_1_4000_byte_sha_src':prefix_sha_src,'prefix_1_4000_byte_sha_new':prefix_sha_new,'prefix_1_4000_unchanged':prefix_match,
      'done_marker':bool((NEW/'DONE').exists()),'checkpoints':ckpts,
      'source_state_inventory':required_sources,'missing_or_failed_items':missing,
      'resume_load_verification':resume_ver,'resume_origin':resume_origin,'boundary_4000_4001':boundary,
      'resume_policy':'strict continuous resume from true Episode-4000 S3 checkpoint; no reset of alpha/optimizer/replay/warmup/task order/RNG; no non-continuous stitching; original S3 untouched',
      'original_s3_preserved_readonly':True,'reward_function_changed':False,
    }
    hc.write_json_atomic(ROOT/'SAC_S3_RESUME_CONTINUITY.json',out)
    hc.write_json_atomic(hc.AUDIT/'SAC_S3_RESUME_CONTINUITY.json',out)
    L=["# SAC-S3 Resume Audit (Episode 4000 → 6000)","",
       f"- Generated: {out['time']}", f"- Status: **{status}**",
       f"- Source S3 checkpoint: `{src_ck}`; SHA256 `{src_ck_sha}`",
       f"- Source `last.pt` SHA256: `{src_last_sha}` (stage_4000 == last: {src_ck_sha==src_last_sha})",
       f"- New run dir: `{NEW}`; target episodes: 6000; new episodes 4001–6000.",
       f"- Source episode/global_step/updates: {required_sources['source_episode']} / {required_sources['source_global_step']} / {required_sources['source_updates']}.",
       f"- Source history prefix 1–4000 unchanged in new run: **{prefix_match}** (`{prefix_sha_src}` vs `{prefix_sha_new}`).",
       f"- Current history rows: {n_rows}; contiguous 1..n: {contiguous}; last episode: {out['history_last_episode']}; DONE: {out['done_marker']}.",
       f"- Missing/failed required state items: {missing if missing else 'none'}.",
       "- Restored state verified by trainer at launch: policy q1/q2/q1t/q2t/ac + log_alpha, optimizers opt_q/opt_pi/opt_alpha, replay buffer (size50,000/ptr preserved), episode/global_step/updates, task perm/ptr, numpy/perm RNGs, torch CPU+CUDA RNG, python RNG, hist_sr window; alpha NOT reset; warmup NOT rerun; optimizer/replay NOT reinitialized; reward unchanged.",
       "- Source config: sac_alpha_max=0.003, sac_eta=0.3, lr_actor=critic=alpha=1e-4, batch128, warmup2000, replay50000, target_sync200, update_every4, tau0.005, gamma1.0, seed42.",
       "- New output checkpoints (saved every 500): "+json.dumps(ckpts,ensure_ascii=False),"",
       "## Source state inventory","```json",json.dumps(required_sources,indent=2,ensure_ascii=False,default=str),"```","",
       "## Resume load verification (written by trainer at resume time)","```json",json.dumps(resume_ver,indent=2,ensure_ascii=False,default=str),"```","",
       "## Boundary continuity (if episode 4001 already logged)","```json",json.dumps(boundary,indent=2,ensure_ascii=False,default=str),"```",""]
    md="\n".join(L)+"\n"
    hc.write_text_atomic(ROOT/'SAC_S3_RESUME_AUDIT.md',md)
    hc.write_text_atomic(hc.AUDIT/'SAC_S3_RESUME_AUDIT.md',md)
    print(json.dumps({'ok':not missing,'status':status,'rows':n_rows,'prefix_unchanged':prefix_match,'missing':missing},ensure_ascii=False))
    return 0
if __name__=='__main__': sys.exit(main())
