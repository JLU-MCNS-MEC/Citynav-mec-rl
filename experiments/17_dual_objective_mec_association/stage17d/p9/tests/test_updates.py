import sys, math
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[3]
for p in [ROOT/'scripts',ROOT/'rewards',REPO/'experiments/17_dual_objective_mec_association/stage17c',REPO/'experiments/17_dual_objective_mec_association/src',REPO/'experiments/17_dual_objective_mec_association/stage17d/p6',REPO/'experiments/17_dual_objective_mec_association/stage17d/p7']:
    sys.path.insert(0,str(p))
import train17c as base
from train_p6 import NStepReplay, PPOBuffer
from updates_p9 import (make_agents_p9, act_p9, dqn_update_p9, sac_update_p9,
                        ppo_update_p9)

torch.manual_seed(0); np.random.seed(0)
dev='cpu'; dim=8; cfg={'hidden':32,'lr_actor':1e-3,'lr_dqn':1e-3,'batch':4,
 'warmup':0,'target_sync_steps':2,'replay_cap':1000,'sac_alpha_init':3e-4,
 'sac_alpha_min':1e-5,'sac_alpha_max':1e-3,'sac_eta':0.5,'sac_auto_alpha':True,'tau':0.005,
 'ppo_minibatch':2,'ppo_epochs':1,'ppo_clip':0.2,'ppo_entropy':0.001,
 'ppo_target_kl':0.02,'gamma':1.0}
# action mask
ag=make_agents_p9('dqn',dev,cfg,dim)
a,_,_=act_p9('dqn',ag,np.zeros(dim,np.float32),np.zeros(10,np.float32),dev,np.random.default_rng(0),1,False)
assert a is None
# n-step boundary
rep=base.Replay17(dim,10,1000,0); ns=NStepReplay(5,rep)
for i in range(3): ns.add(np.zeros(dim),np.ones(10),i,0.1,i==2,np.zeros(dim),np.ones(10))
assert len(ns.buf)==0 and rep.size>0
assert all(rep.d[:rep.size]==1.0)
# dqn target sync every 2 updates
rep=base.Replay17(dim,10,1000,1)
for i in range(32):
    rep.add(np.random.randn(dim).astype(np.float32),np.ones(10,np.float32),i%10,0.1,
            np.random.randn(dim).astype(np.float32),np.ones(10,np.float32),0.0)
ag=make_agents_p9('dqn',dev,cfg,dim)
for _ in range(2): out=dqn_update_p9(ag,rep,dev,1.0,cfg)
assert out['critic_updates']==2 and out['target_updates']==1
for (k,v),(k2,v2) in zip(ag['q'].state_dict().items(),ag['qt'].state_dict().items()):
    assert torch.allclose(v,v2), k
# SAC alpha finite/in range and update independent
ag=make_agents_p9('sac',dev,cfg,dim)
rep=base.Replay17(dim,10,1000,2)
for i in range(32):
    rep.add(np.random.randn(dim).astype(np.float32),np.ones(10,np.float32),i%10,0.1,
            np.random.randn(dim).astype(np.float32),np.ones(10,np.float32),0.0)
out=sac_update_p9(ag,rep,dev,1.0,cfg)
assert all(math.isfinite(float(v)) for v in out.values() if isinstance(v,(int,float)))
assert 1e-5 <= out['alpha'] <= 1e-3
# PPO episode boundaries + residual buffer
ag=make_agents_p9('ppo',dev,cfg,dim); buf=PPOBuffer()
for ep in range(2):
    for t in range(3):
        s=np.random.randn(dim).astype(np.float32); m=np.ones(10,np.float32)
        a=t%10; logp=math.log(0.1); val=0.0; s2=np.random.randn(dim).astype(np.float32)
        buf.add(s,m,a,0.1,t==2,False,logp,val,s2,m)
out=ppo_update_p9(ag,buf,dev,cfg,1.0,0.99)
assert len(buf)==0 and math.isfinite(out['loss_pi']) and math.isfinite(out['approx_kl'])
assert out['approx_kl'] >= -1e-12
print('P9 update tests PASS')
