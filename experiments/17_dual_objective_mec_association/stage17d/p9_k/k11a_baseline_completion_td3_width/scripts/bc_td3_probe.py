#!/usr/bin/env python3
"""TD3 offline deterministic-actor probe (T0,T1,T2 historical read-only; T3,T4 new).
Fixed probe set identical to prior audit: torch.manual_seed(20261228); torch.randn(500,159).
No environment rollout, no Dev-300/Val-Seen/Test/closed-loop."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bc_common as hc
from bc_nets_netdepth import ActorCriticNetDepth
EPS=[3000,3500,4000,4500,5000]
REF=hc.CONFIG['historical_references']
TASKS={
 'T0':{'label':'T0 256-256-256 fixed1e-4 B128','dir':REF['T0']['checkpoint_dir'],'hidden_dims':[256,256,256]},
 'T1':{'label':'T1 256-256-256 LR5e-5 B128','dir':REF['T1']['checkpoint_dir'],'hidden_dims':[256,256,256]},
 'T2':{'label':'T2 256-256-256 LR1e-4 B64','dir':REF['T2']['checkpoint_dir'],'hidden_dims':[256,256,256]},
 'T3':{'label':'T3 128-128-128 fixed1e-4 B128','dir':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-TD3-T3-128-128-128','hidden_dims':[128,128,128]},
 'T4':{'label':'T4 128-256-128 fixed1e-4 B128','dir':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-TD3-T4-128-256-128','hidden_dims':[128,256,128]},
}
DEPLOY=['small','medium','ts','tm','large']*2
EXPERTS=['small','medium','ts','tm','large']

def norm_ent(c):
    c=np.asarray(c,float); s=c.sum()
    if s<=0 or len(c)<=1: return 0.0
    p=c[c>0]/s; return float(-(p*np.log(p)).sum()/np.log(len(c)))
def analyze(actions):
    n=len(actions); cnt=np.bincount(actions,minlength=10).astype(int); shares=cnt/float(n)
    ex={e:0 for e in EXPERTS}
    for i,c in enumerate(cnt): ex[DEPLOY[i]]+=int(c)
    exsh={e:ex[e]/float(n) for e in EXPERTS}
    return {'n_states':n,'action_counts':[int(x) for x in cnt],'node_shares':{f'node{i}':float(shares[i]) for i in range(10)},
            'expert_counts':ex,'expert_shares':exsh,'unique_actions':int((cnt>0).sum()),
            'max_node_share':float(shares.max()),'normalized_action_entropy':norm_ent(cnt),
            'top_nodes':sorted([{'node':f'node{i}','count':int(cnt[i]),'share':float(shares[i]),'expert':DEPLOY[i]} for i in range(10)],key=lambda x:-x['count'])[:3],
            'collapse_risk_flag':bool(shares.max()>=0.8 or norm_ent(cnt)<=0.3),
            'risk_thresholds':{'max_node_share_ge':0.8,'normalized_action_entropy_le':0.3}}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); args=ap.parse_args(); hc.ensure_dirs()
    torch.manual_seed(20261228); X=torch.randn(500,159,dtype=torch.float32)
    recs=[]; per={}; missing=[]; errors=[]
    for tid,m in TASKS.items():
        per[tid]={'label':m['label'],'hidden_dims':m['hidden_dims'],'checkpoints':{}}
        for ep in EPS:
            p=Path(m['dir'])/f'stage_{ep}.pt'; rec={'task_id':tid,'label':m['label'],'episode':ep,'available':False,'checkpoint_path':str(p)}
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
                an=analyze(actions); ck_sha=hc.sha256_file(p)
                ph=hashlib.sha256()
                for k in sorted(sd): ph.update(k.encode()); ph.update(sd[k].cpu().numpy().tobytes())
                rec.update({'available':True,'checkpoint_sha256':ck_sha,'checkpoint_param_sha256':ph.hexdigest(),'checkpoint_episode':int(ck.get('episode')),
                            'hidden_dims_actual':hd,'linear_shapes':{n:list(mm.weight.shape) for n,mm in net.named_modules() if isinstance(mm,torch.nn.Linear)},
                            'deterministic_actions':actions.tolist(),
                            'deterministic_probs_summary':{'max_prob_mean':float(mp.mean()),'max_prob_min':float(mp.min()),'top1_top2_logit_margin_mean':float(margin.mean()),'logits_std_mean':float(lstd.mean())},
                            'value_summary':{'value_mean':float(vv.mean()),'value_std':float(vv.std())},**an})
                recs.append(rec); per[tid]['checkpoints'][str(ep)]=rec
            except Exception as e:
                rec['error']=f'{type(e).__name__}: {e}'; errors.append((tid,ep,rec['error'])); per[tid]['checkpoints'][str(ep)]=rec
    # agreements adjacent within task and vs T0 same episode
    adj={}; vs_t0={}
    for tid in TASKS:
        eps=[e for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')]
        for a,b in zip(eps,eps[1:]):
            aa=np.array(per[tid]['checkpoints'][str(a)]['deterministic_actions']); bb=np.array(per[tid]['checkpoints'][str(b)]['deterministic_actions'])
            adj[f'{tid}_{a}_vs_{b}']=float((aa==bb).mean())
        if tid!='T0':
            for e in eps:
                r0=per['T0']['checkpoints'].get(str(e),{}); r=per[tid]['checkpoints'][str(e)]
                if r0.get('available') and r.get('available'):
                    vs_t0[f'{tid}_vs_T0_ep{e}']=float((np.array(r['deterministic_actions'])==np.array(r0['deterministic_actions'])).mean())
    out={'schema':'k11a_bc_td3_offline_probe_v1','time':hc.now_bjt(),'experiment':hc.EXP,
         'probe_set':{'seed':20261228,'shape':[500,159],'construction':'torch.manual_seed(20261228); torch.randn(500,159)','environment_rollouts':False,'mask':'no environment available; same fixed-state preprocessing as prior TD3 probe, raw logits argmax over 10 action indices'},
         'checkpoints':EPS,'available_count':len(recs),'expected_count':25,'missing':missing,'errors':errors,
         'summary':{tid:{'available_episodes':[e for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')],
                         'max_node_share':{str(e):per[tid]['checkpoints'][str(e)].get('max_node_share') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')},
                         'normalized_action_entropy':{str(e):per[tid]['checkpoints'][str(e)].get('normalized_action_entropy') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')},
                         'collapse_risk_flag':{str(e):per[tid]['checkpoints'][str(e)].get('collapse_risk_flag') for e in EPS if per[tid]['checkpoints'].get(str(e),{}).get('available')}} for tid in TASKS},
         'adjacent_checkpoint_action_agreement':adj,'vs_T0_action_agreement':vs_t0,'per_label':per,'records':recs}
    hc.write_json_atomic(hc.DATA/'td3_offline_probe.json',out)
    hc.write_csv(hc.AUDIT/'td3_offline_probe.csv',[{'task_id':r['task_id'],'label':r['label'],'episode':r['episode'],'checkpoint_path':r['checkpoint_path'],'checkpoint_sha256':r.get('checkpoint_sha256'),'checkpoint_param_sha256':r.get('checkpoint_param_sha256'),'hidden_dims':r.get('hidden_dims_actual'),'max_node_share':r.get('max_node_share'),'normalized_action_entropy':r.get('normalized_action_entropy'),'unique_actions':r.get('unique_actions'),'top1_node':r.get('top_nodes',[{}])[0].get('node'),'top1_share':r.get('top_nodes',[{}])[0].get('share'),'collapse_risk_flag':r.get('collapse_risk_flag'),'max_prob_mean':(r.get('deterministic_probs_summary') or {}).get('max_prob_mean'),'logits_std_mean':(r.get('deterministic_probs_summary') or {}).get('logits_std_mean')} for r in recs],fieldnames=['task_id','label','episode','checkpoint_path','checkpoint_sha256','checkpoint_param_sha256','hidden_dims','max_node_share','normalized_action_entropy','unique_actions','top1_node','top1_share','collapse_risk_flag','max_prob_mean','logits_std_mean'])
    hc.write_json_atomic(hc.DATA/'td3_offline_probe_summary.json',{'time':hc.now_bjt(),'available':len(recs),'expected':25,'summary':out['summary'],'adjacent':adj,'vs_T0':vs_t0,'errors':errors,'missing':missing})
    print(json.dumps({'ok':len(recs)==25 and not errors,'available':len(recs),'errors':errors[:3],'missing':missing[:5]},ensure_ascii=False))
    return 0
if __name__=='__main__': import hashlib; sys.exit(main())
