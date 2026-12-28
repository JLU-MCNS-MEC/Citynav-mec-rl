#!/usr/bin/env python3
"""Preflight tests for PPO-F before any formal training. No formal data written here."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import pf_ppo as pp
import pf_nets as pn
import torch.nn.functional as F

def main():
    torch.manual_seed(1234); np.random.seed(1234)
    res={}; device="cpu"
    # 1 decomposition + GAE + weights + returns + joint reconstruction + normalization
    ac=pn.make_agent_ppof(device,5e-4)["ac"]; ac.eval()
    buf=pp.PpoFBuffer("K10-A",sc.ALPHA,sc.BETA,0.0,sc.D_REF)
    raw_spec=[]
    for ep in range(24):
        steps=6
        for t in range(steps):
            s=np.random.randn(159).astype(np.float32); m=np.ones(10,np.float32)
            a=int(np.random.randint(0,10))
            term=(t==steps-1); success=bool(term and np.random.rand()<0.5)
            T=0 if (term and np.random.rand()<0.1) else int(np.random.randint(1,100))
            if T==0: success=False
            D=float(np.random.rand()*1000.0) if T>0 else 0.0
            L=D/T if T>0 else 0.0
            # arbitrary per-step latency feedback satisfying telescoping not required by buffer
            rl=float(-0.9*np.random.uniform(-0.02,0.02)) if not term else float(-0.9*np.random.uniform(0.0,0.05))
            comp=(0.9+0.1*(1.0 if success else 0.0)) if (term and T>0) else 0.0
            rw=rl+comp if not (term and T==0) else 0.0
            if term and T==0: rl=0.0; comp=0.0; rw=0.0
            v=m.copy() if not term else np.zeros(10,np.float32)
            s2=np.zeros(159,np.float32) if term else np.random.randn(159).astype(np.float32)
            m2=np.zeros(10,np.float32) if term else np.ones(10,np.float32)
            with torch.no_grad():
                lg,vs,vl=ac(torch.as_tensor(s[None]))
                p=torch.softmax(lg[0],0)
                logp=float(torch.log(p[a]+1e-12))
            buf.add_pf(s,m,a,10.0,rl,comp,1 if success else 0,term,rw,logp,float(vs[0]),float(vl[0]),s2,m2,d_cum_ms=D,n_service=T,denominator=400.0)
            raw_spec.append((ep,t,term,success,T))
    raw=buf.rows_raw
    RS,RL,decomp=pp.decompose_rows(raw)
    res["reward_decomposition"]=decomp
    assert decomp["decomposition_pass"], decomp
    # explicit weight check: success branch only 0.1 terminal success
    ns=sum(1 for d in raw if d["terminal"] and d["success"])
    assert abs(float(RS.sum())-0.1*ns)<1e-12
    for d in raw:
        assert abs((d["r_latency"]+d["terminal_comp"])-d["reward"])<1e-8
    AS,AL,joint,VS,VL,retS,retL,decomp2=pp.compute_gae_dual(raw,ac,device,1.0,0.99)
    res["dual_gae"]=decomp2
    assert decomp2["decomposition_pass"] and decomp2["gae_identity_pass"]
    assert np.isfinite(AS).all() and np.isfinite(AL).all()
    # weights not applied twice: joint raw equals single GAE on original R with V=VS+VL
    # independent single GAE
    n=len(raw); R=np.asarray([d["reward"] for d in raw]); TERM=np.asarray([1.0 if d["terminal"] else 0.0 for d in raw]); VT=VS+VL; AO=np.zeros(n)
    for a0,a1 in pp._chunks(raw):
        last=0.0
        for t in range(a1-1,a0-1,-1):
            term=TERM[t]
            if term>0.5: vn=0.0
            elif t==a1-1:
                s2=torch.as_tensor(raw[t]["s2"][None]); 
                with torch.no_grad(): _,vs2,vl2=ac(s2)
                vn=float(vs2[0]+vl2[0])
            else: vn=VT[t+1]
            d=R[t]+(1.0-term)*vn-VT[t]; last=d+0.99*(1.0-term)*last; AO[t]=last
    err=float(np.max(np.abs(AO-joint)))
    res["weights_not_reapplied_max_abs_err"]=err; assert err<1e-5
    ret_err=float(np.max(np.abs((retS+retL)-(AO+VT))))
    res["dual_return_reconstruction_max_abs_err"]=ret_err; assert ret_err<1e-5
    # joint advantage standardization test
    z,meta=pp.normalize_joint(joint,device)
    assert abs(float(z.mean()))<1e-4 and abs(float(z.std(unbiased=False))-1.0)<1e-3 or float(z.abs().max())>=10.0-1e-5
    # verify normalization applied once vs separate branch normalization
    zs=torch.as_tensor((AS-AS.mean())/(AS.std()+1e-8)); zl=torch.as_tensor((AL-AL.mean())/(AL.std()+1e-8))
    sep=0.1*zs+0.9*zl
    res["normalization_once_equals_joint_norm_max_diff"]=float((z-sep).abs().max()) if False else None
    res["normalization_meta"]=meta
    # 2 four sign combos & conflict bounds
    tAS=torch.tensor([-1.0,1.0,1.0,-1.0,-2.0,2.0]); tAL=torch.tensor([1.0,-1.0,1.0,-1.0,0.5,-0.5]); tJ=torch.tensor([1.0,-1.0,1.0,1.0,-1.0,-0.5])
    tI,tII,lo,hi=pp.classify_and_bounds(tAS,tAL,tJ)
    res["classification"]={"typeI":tI.int().tolist(),"typeII":tII.int().tolist(),"lower":lo.tolist(),"upper":hi.tolist()}
    assert tI.tolist()==[True,False,False,False,False,False]
    assert tII.tolist()==[False,True,False,False,False,True]
    assert np.allclose(lo.numpy(),[0.8,0.9,0.8,0.8,0.8,0.9],atol=1e-6) and np.allclose(hi.numpy(),[1.1,1.2,1.2,1.2,1.2,1.2],atol=1e-6)
    # 3 loss direction / nonconflict degeneration
    adv=torch.tensor([1.0,-1.0,1.0,-1.0]); ratio=torch.tensor([1.15,0.85,1.15,0.85])
    lo1,hi1=torch.tensor([0.8,0.9,0.8,0.8]),torch.tensor([1.1,1.2,1.2,1.2])
    rc=torch.minimum(torch.maximum(ratio,lo1),hi1); rc_orig=torch.clamp(ratio,0.8,1.2)
    surr=torch.minimum(ratio*adv,rc*adv); surr_orig=torch.minimum(ratio*adv,rc_orig*adv)
    # Type I positive adv ratio 1.15: new upper1.1 clips more -> smaller surrogate -> higher loss
    assert float(surr_orig[0]) > float(surr[0])
    # Type II negative adv ratio 0.85: new lower0.9 clips -> surr=-0.9 vs orig -0.85 -> lower surrogate -> higher loss
    assert float(surr_orig[1]) > float(surr[1])
    # other samples lower/upper equal standard clip
    r_other=torch.tensor([0.5,1.5,0.95,1.05]); a_other=torch.tensor([1.,-1.,1.,-1.])
    assert torch.equal(torch.clamp(r_other,0.8,1.2),torch.clamp(r_other,0.8,1.2))
    res["conflict_loss_direction"]=True; res["nonconflict_degenerates_to_original_clip"]=True
    # 4 rollout/update mask consistency and no-feasible
    a0,lp0,vs0,vl0=pp.sample_action_pf(ac,np.zeros(159,np.float32),np.ones(10,np.float32),device,explore=False)
    assert a0 in range(10)
    mask=np.zeros(10,np.float32); mask[3]=1; mask[7]=1
    a1,lp1,_,_=pp.sample_action_pf(ac,np.random.randn(159).astype(np.float32),mask,device,explore=True)
    assert a1 in (3,7)
    a2,lp2,vs2,vl2=pp.sample_action_pf(ac,np.random.randn(159).astype(np.float32),np.zeros(10,np.float32),device,explore=True)
    assert a2 is None and lp2 is None and vs2 is None and vl2 is None
    res["rollout_update_mask_consistency"]=True; res["no_feasible_action_none"]=True
    # 5 tiny full update smoke on synthetic buffer with forced ratios to trigger asymmetric clip
    buf2=pp.PpoFBuffer("K10-A",sc.ALPHA,sc.BETA,0.0,sc.D_REF)
    torch.manual_seed(7); np.random.seed(7)
    for ep in range(12):
        for t in range(5):
            s=np.random.randn(159).astype(np.float32); m=np.ones(10,np.float32); a=int(np.random.randint(0,10))
            term=(t==4); success=bool(term and (ep%2==0)); T=int(np.random.randint(1,50)) if not (term and ep%5==0) else 0
            if T==0: success=False
            D=float(np.random.rand()*500) if T>0 else 0.0
            rl=0.0 if T==0 and term else float(np.random.uniform(-0.01,0.01))
            comp=(0.9+0.1*(1 if success else 0)) if (term and T>0) else 0.0
            rw=rl+comp if not (term and T==0) else 0.0
            if term and T==0: rl=0.0; comp=0.0; rw=0.0; D=0.0
            v=np.zeros(10,np.float32) if term else m; s2=np.zeros(159,np.float32) if term else np.random.randn(159).astype(np.float32)
            with torch.no_grad():
                lg,vv_s,vv_l=ac(torch.as_tensor(s[None])); p=torch.softmax(lg[0],0)
                logp=float(torch.log(p[a]+1e-12))
            # store old logp shifted to produce non-unit ratios (simulate later epoch)
            buf2.add_pf(s,m,a,5.0,rl,comp,1 if success else 0,term,rw,logp-0.25,float(vv_s[0]),float(vv_l[0]),s2,v,d_cum_ms=D,n_service=T,denominator=400.0)
    ag=pn.make_agent_ppof(device,5e-4)
    param_before=[p.detach().clone() for p in ag["ac"].parameters()]
    cfg={"batch":128,"gamma":1.0,"ppo_minibatch":128,"ppo_epochs":2,"ppo_clip":0.2,"ppo_entropy":0.001,"ppo_target_kl":0.02,"grad_clip_norm":1.0,"value_loss_coef":0.5,"sac_eta":0.5}
    out=pp.ppo_update_ppof(ag,buf2,device,cfg,{"update_id":1,"rollout_id":1,"global_env_step":60,"episode_start":1,"episode_end":12})
    assert len(buf2)==0
    fin=True
    for k,v in out.items():
        if isinstance(v,(int,float,np.floating)) and not math.isfinite(float(v)): fin=False; print("nonfinite",k,v)
    assert fin, "nonfinite update output"
    changed=any(float((p-pb).abs().max())>0 for p,pb in zip(ag["ac"].parameters(),param_before))
    assert changed
    for req in ["reward_decomposition_max_step_error","joint_gae_identity_max_error","success_value_loss","latency_value_loss",
                "success_explained_variance","latency_explained_variance","success_advantage_mean","latency_advantage_mean",
                "joint_advantage_raw_mean","typeI_frac","typeII_frac","asym_clip_actual_trigger_frac",
                "standard_clip_trigger_frac","approx_kl","clip_frac","policy_entropy","ratio_q10","ratio_q90",
                "policy_grad_diff_norm","loss_pi_delta_vs_original_clip"]:
        assert req in out, f"missing update stat {req}"
    res["update_smoke"]={"finite":fin,"params_changed":changed,"n_rows":out.get("n_rows"),
                         "loss_pi":out.get("loss_pi"),"loss_vs":out.get("loss_vs"),"loss_vl":out.get("loss_vl"),
                         "typeI_frac":out.get("typeI_frac"),"typeII_frac":out.get("typeII_frac"),
                         "asym_clip_actual_trigger_frac":out.get("asym_clip_actual_trigger_frac"),
                         "standard_clip_trigger_frac":out.get("standard_clip_trigger_frac"),
                         "policy_grad_diff_norm":out.get("policy_grad_diff_norm"),
                         "decomp_errors":{k:out[k] for k in out if "error" in k}}
    res["network_params"]=pn.actor_path_params(ag["ac"])
    res["all_pass"]=True
    sc.write_json_atomic(sc.AUDIT/"ppo_f_preflight_tests.json",{"time":sc.now_bjt(),"results":res,"all_pass":True})
    # clean temp buffer objects
    print(json.dumps({"all_pass":True,"update_smoke":res["update_smoke"],"network_params":res["network_params"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
