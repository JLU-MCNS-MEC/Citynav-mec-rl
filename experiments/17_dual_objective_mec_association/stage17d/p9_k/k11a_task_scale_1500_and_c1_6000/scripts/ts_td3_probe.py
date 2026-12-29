#!/usr/bin/env python3
"""Fixed-state offline deterministic-actor probe for TD3-T0 1000x6 vs 1500x4 checkpoints.
Fixed probe set identical to prior audit: torch.manual_seed(20261228); torch.randn(500,159).
Forward-only; no environment rollout, no Dev-300/Val-Seen/Test, not used for checkpoint selection."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import ts_common as hc
from nd_nets import ActorCriticNetDepth
EPS=[3000,3500,4000,4500,5000,5500,6000]
T0_ORIG='/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3'
T0_LATE='/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3'
TASKS={'T0_1000x6':{'label':'TD3-T0 1000x6 (original 3500-5000 + baseline-final continuation 5500-6000)','paths':{str(e):(f'{T0_ORIG}/stage_{e}.pt' if e<=5000 else f'{T0_LATE}/stage_{e}.pt') for e in EPS},'hidden_dims':[256,256,256]},
       'TD3_1500x4':{'label':'TD3-T0 1500x4 (fresh 0->6000)','paths':{str(e):f'{hc.TASK_BY_ID["td3_1500x4"]["run_dir"]}/stage_{e}.pt' for e in EPS},'hidden_dims':[256,256,256]}}
DEPLOY=['small','medium','ts','tm','large']*2; EXPERTS=['small','medium','ts','tm','large']
def norm_ent(c):
    c=np.asarray(c,float); s=c.sum()
    if s<=0 or len(c)<=1: return 0.0
    p=c[c>0]/s; return float(-(p*np.log(p)).sum()/np.log(len(c)))
def analyze(actions):
    n=len(actions); cnt=np.bincount(actions,minlength=10).astype(int); shares=cnt/float(n); ex={e:0 for e in EXPERTS}
    for i,c in enumerate(cnt): ex[DEPLOY[i]]+=int(c)
    return {'n_states':n,'action_counts':[int(x) for x in cnt],'node_shares':{f'node{i}':float(shares[i]) for i in range(10)},'expert_counts':ex,'expert_shares':{e:ex[e]/float(n) for e in EXPERTS},
            'unique_actions':int((cnt>0).sum()),'max_node_share':float(shares.max()),'normalized_action_entropy':norm_ent(cnt),
            'top_nodes':sorted([{'node':f'node{i}','count':int(cnt[i]),'share':float(shares[i]),'expert':DEPLOY[i]} for i in range(10)],key=lambda x:-x['count'])[:3],
            'collapse_risk_flag':bool(shares.max()>=0.8 or norm_ent(cnt)<=0.3),'risk_thresholds':{'max_node_share_ge':0.8,'normalized_action_entropy_le':0.3}}
def main():
    hc.ensure_dirs(); torch.manual_seed(20261228); X=torch.randn(500,159,dtype=torch.float32)
    recs=[]; per={}; missing=[]; errors=[]
    for tid,m in TASKS.items():
        per[tid]={'label':m['label'],'hidden_dims':m['hidden_dims'],'checkpoints':{}}
        for ep in EPS:
            p=Path(m['paths'][str(ep)]); rec={'task_id':tid,'label':m['label'],'episode':ep,'available':False,'checkpoint_path':str(p)}
            if not p.exists(): missing.append((tid,ep)); per[tid]['checkpoints'][str(ep)]=rec; continue
            try:
                ck=torch.load(str(p),map_location='cpu',weights_only=False)
                if int(ck.get('episode',-1))!=ep: raise RuntimeError(f"episode {ck.get('episode')}!={ep}")
                sd=(ck.get('policy') or {}).get('pi')
                if sd is None: raise RuntimeError('policy.pi missing')
                hd=[int(x) for x in (ck.get('hidden_dims') or m['hidden_dims'])]
                if hd!=m['hidden_dims']: raise RuntimeError(f'hidden_dims {hd}!={m["hidden_dims"]}')
                net=ActorCriticNetDepth(state_dim=159,hidden_dims=tuple(hd),n_act=10); net.load_state_dict(sd); net.eval()
                with torch.no_grad():
                    logits,v=net(X); probs=torch.softmax(logits,-1); actions=logits.argmax(-1).numpy().astype(int)
                    mp=probs.max(-1).values.numpy(); srt=torch.sort(logits,-1,descending=True).values; margin=(srt[:,0]-srt[:,1]).numpy(); lstd=logits.std(-1).numpy(); vv=v.numpy()
                an=analyze(actions); ck_sha=hc.sha256_file(p); ph=hashlib.sha256()
                for k in sorted(sd): ph.update(k.encode()); ph.update(sd[k].cpu().numpy().tobytes())
                rec.update({'available':True,'checkpoint_sha256':ck_sha,'checkpoint_param_sha256':ph.hexdigest(),'checkpoint_episode':int(ck.get('episode')),'hidden_dims_actual':hd,
                            'linear_shapes':{n:list(mm.weight.shape) for n,mm in net.named_modules() if isinstance(mm,torch.nn.Linear)},'deterministic_actions':actions.tolist(),
                            'deterministic_probs_summary':{'max_prob_mean':float(mp.mean()),'max_prob_min':float(mp.min()),'top1_top2_logit_margin_mean':float(margin.mean()),'logits_std_mean':float(lstd.mean())},
                            'value_summary':{'value_mean':float(vv.mean()),'value_std':float(vv.std())},**an})
                recs.append(rec); per[tid]['checkpoints'][str(ep)]=rec
            except Exception as e:
                rec['error']=f'{type(e).__name__}: {e}'; errors.append((tid,ep,rec['error'])); per[tid]['checkpoints'][str(ep)]=rec
    out={'schema':'k11a_task_scale_td3_offline_probe_v1','time':hc.now_bjt(),'experiment':hc.EXP,'probe_set':{'seed':20261228,'shape':[500,159],'construction':'torch.manual_seed(20261228); torch.randn(500,159)','environment_rollouts':False,'mask':'fixed random states, raw logits argmax over 10 action indices'},
         'checkpoints':EPS,'available_count':len(recs),'expected_count':len(TASKS)*len(EPS),'missing':missing,'errors':errors,'per_label':per,'records':recs,
         'summary':{tid:{'available_episodes':[e for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')],
                         'max_node_share':{str(e):per[tid]['checkpoints'][str(e)].get('max_node_share') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')},
                         'normalized_action_entropy':{str(e):per[tid]['checkpoints'][str(e)].get('normalized_action_entropy') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')},
                         'collapse_risk_flag':{str(e):per[tid]['checkpoints'][str(e)].get('collapse_risk_flag') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')},
                         'top1_node':{str(e):(per[tid]['checkpoints'][str(e)].get('top_nodes') or [{}])[0].get('node') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')}} for tid in TASKS}}
    hc.write_json_atomic(hc.DATA/'td3_offline_probe_1500x4.json',out)
    hc.write_json_atomic(hc.DATA/'td3_offline_probe_1500x4_summary.json',{'time':hc.now_bjt(),'available':len(recs),'expected':len(TASKS)*len(EPS),'summary':out['summary'],'errors':errors,'missing':missing})
    rows=[]
    for r in recs:
        rows.append({'task_id':r['task_id'],'label':r['label'],'episode':r['episode'],'checkpoint_path':r['checkpoint_path'],'checkpoint_sha256':r.get('checkpoint_sha256'),'hidden_dims':r.get('hidden_dims_actual'),
                     'max_node_share':r.get('max_node_share'),'normalized_action_entropy':r.get('normalized_action_entropy'),'unique_actions':r.get('unique_actions'),
                     'top1_node':(r.get('top_nodes') or [{}])[0].get('node'),'top1_share':(r.get('top_nodes') or [{}])[0].get('share'),'collapse_risk_flag':r.get('collapse_risk_flag'),
                     'max_prob_mean':(r.get('deterministic_probs_summary') or {}).get('max_prob_mean')})
    hc.write_csv(hc.AUDIT/'td3_offline_probe_1500x4.csv',rows,fieldnames=['task_id','label','episode','checkpoint_path','checkpoint_sha256','hidden_dims','max_node_share','normalized_action_entropy','unique_actions','top1_node','top1_share','collapse_risk_flag','max_prob_mean'])
    ok=(len(recs)==len(TASKS)*len(EPS) and not errors and not missing)
    print(json.dumps({'ok':ok,'available':len(recs),'expected':len(TASKS)*len(EPS),'errors':errors[:3],'missing':missing[:5],
                      'summary':{tid:{'maxshare':sorted(set(out['summary'][tid]['max_node_share'].values())),'entropy':sorted(set(out['summary'][tid]['normalized_action_entropy'].values())),'top1':sorted(set(out['summary'][tid]['top1_node'].values()))} for tid in TASKS}},ensure_ascii=False)); return 0 if ok else 1
if __name__=='__main__': sys.exit(main())
