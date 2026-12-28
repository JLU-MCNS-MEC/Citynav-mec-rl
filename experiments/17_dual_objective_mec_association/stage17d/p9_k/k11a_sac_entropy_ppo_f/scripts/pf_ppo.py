#!/usr/bin/env python3
"""PPO-F dual-branch advantage decomposition and success-aware asymmetric clipping.

Reward decomposition (weighted additive; strictly exact per transition):
  r_S,t = 0.1 * 1{terminal and success}            (T>0 success; zero-service success impossible)
  r_L,t = r_t - r_S,t = r_latency,t + 0.9*1{terminal and T>0}
  r_S,t + r_L,t == r_t  (checked row-wise and episode-sum)
Branches already carry original 0.1/0.9 weights, so A_joint_raw = A_S + A_L
(no second weighting). Joint advantage is normalized ONCE exactly as original
PPO: (A_joint_raw - mean)/ (std(unbiased=False)+1e-8), clamp [-10,10].
Branch advantages used for conflict classification are unstandardized weighted
A_S, A_L. Type I: A_S<0 & A_L>0 & A_joint_norm>0 -> lower=0.8 upper=1.1.
Type II: A_S>0 & A_L<0 & A_joint_norm<0 -> lower=0.9 upper=1.2.
Other: 0.8/1.2. Classification is computed once per rollout and fixed across
all PPO epochs/minibatches.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F
import train17c as base
from k10_ext_common import K10PpoBuffer
from k10_common import K10_ALPHA,K10_BETA,D_REF_MS
from pf_nets import ActorCriticDualValue17


class PpoFBuffer(K10PpoBuffer):
    def add_pf(self,s,m,a,delay_ms,r_latency,terminal_comp,success_term,done,reward,logp,val_s,val_l,
               s2,m2,d_cum_ms=0.0,n_service=0,denominator=None):
        vs=float(val_s); vl=float(val_l)
        super().add(s,m,a,delay_ms,r_latency,terminal_comp,success_term,done,reward,logp,vs+vl,s2,m2,
                    d_cum_ms=d_cum_ms,n_service=n_service,denominator=denominator)
        self.rows_raw[-1]["val_s"]=vs; self.rows_raw[-1]["val_l"]=vl


def sample_action_pf(ac,s,mask,device,explore=True):
    st=torch.as_tensor(np.asarray(s,np.float32)[None],dtype=torch.float32,device=device)
    mk=torch.as_tensor(np.asarray(mask,np.float32)[None],dtype=torch.float32,device=device)
    with torch.no_grad():
        logits,vs,vl=ac(st)
        p=base.masked_softmax(logits,mk)
        if float(p.sum())<1e-12: return None,None,None,None
        if not explore:
            a=int(p[0].argmax())
            return a,float(torch.log(p[0,a]+1e-12)),float(vs[0]),float(vl[0])
        a=int(torch.multinomial(p[0],1).item())
        return a,float(torch.log(p[0,a]+1e-12)),float(vs[0]),float(vl[0])


def decompose_rows(raw_rows):
    n=len(raw_rows)
    R=np.asarray([d["reward"] for d in raw_rows],np.float64)
    rl=np.asarray([d["r_latency"] for d in raw_rows],np.float64)
    tc=np.asarray([d["terminal_comp"] for d in raw_rows],np.float64)
    term=np.asarray([1.0 if d["terminal"] else 0.0 for d in raw_rows],np.float64)
    succ=np.asarray([1.0 if d["success"] else 0.0 for d in raw_rows],np.float64)
    T=np.asarray([int(d["n_service"]) for d in raw_rows],np.float64)
    RS=np.where((term>0.5)&(succ>0.5),0.1,0.0)
    RL=R-RS
    RL_expected=rl+np.where((term>0.5)&(T>0),0.9,0.0)
    step_sum_err=float(np.max(np.abs(R-(RS+RL)))) if n else 0.0
    rl_formula_err=float(np.max(np.abs(RL-RL_expected))) if n else 0.0
    # episode sums via terminal chunks
    ep_err=0.0; start=0
    for i in range(n):
        if term[i]>0.5:
            ep_err=max(ep_err,abs(float(np.sum(R[start:i+1])-np.sum(RS[start:i+1])-np.sum(RL[start:i+1]))))
            start=i+1
    if start<n:
        ep_err=max(ep_err,abs(float(np.sum(R[start:])-np.sum(RS[start:])-np.sum(RL[start:]))))
    bad_zero=int(np.sum((T<=0)&((np.abs(RS)>1e-15)|(np.abs(RL)>1e-12))))
    bad_nonterm=int(np.sum((term<0.5)&((np.abs(RS)>1e-15)|(np.abs(RL-rl)>1e-12))))
    return RS,RL,{"reward_decomposition_max_step_error":step_sum_err,
                  "reward_decomposition_max_episode_error":ep_err,
                  "r_l_formula_max_error":rl_formula_err,
                  "zero_service_bad_rows":bad_zero,"nonterminal_branch_bad_rows":bad_nonterm,
                  "decomposition_pass":bool(step_sum_err<=1e-9 and ep_err<=1e-8 and rl_formula_err<=1e-9 and bad_zero==0 and bad_nonterm==0)}


def _chunks(raw_rows):
    n=len(raw_rows); out=[]; start=0
    for i in range(1,n+1):
        if i==n or raw_rows[i-1]["terminal"]: out.append((start,i)); start=i
    return out



def classify_and_bounds(AS,AL,joint_norm,normal_lower=0.8,normal_upper=1.2,
                       typeI_lower=0.8,typeI_upper=1.1,typeII_lower=0.9,typeII_upper=1.2):
    """Sign-based sample classification and per-sample bounds (tensors or arrays)."""
    tAS=torch.as_tensor(AS,dtype=torch.float32); tAL=torch.as_tensor(AL,dtype=torch.float32); tJ=torch.as_tensor(joint_norm,dtype=torch.float32)
    typeI=(tAS<0)&(tAL>0)&(tJ>0)
    typeII=(tAS>0)&(tAL<0)&(tJ<0)
    ones=torch.ones_like(tAS)
    lower=torch.where(typeI,typeI_lower*ones,torch.where(typeII,typeII_lower*ones,normal_lower*ones))
    upper=torch.where(typeI,typeI_upper*ones,torch.where(typeII,typeII_upper*ones,normal_upper*ones))
    return typeI,typeII,lower,upper

def compute_gae_dual(raw_rows,ac,device,gamma=1.0,gae_lambda=0.99):
    n=len(raw_rows); RS,RL,decomp=decompose_rows(raw_rows)
    R=np.asarray([d["reward"] for d in raw_rows],np.float64)
    TERM=np.asarray([1.0 if d["terminal"] else 0.0 for d in raw_rows],np.float64)
    VS=np.asarray([d["val_s"] for d in raw_rows],np.float64)
    VL=np.asarray([d["val_l"] for d in raw_rows],np.float64)
    VT=VS+VL
    chunks=_chunks(raw_rows)
    bootS=np.zeros(n,np.float64); bootL=np.zeros(n,np.float64)
    ends=[a1-1 for a0,a1 in chunks if not raw_rows[a1-1]["terminal"]]
    if ends:
        S2=torch.as_tensor(np.stack([raw_rows[i]["s2"] for i in ends]),dtype=torch.float32,device=device)
        with torch.no_grad():
            _,vs2,vl2=ac(S2)
        vs2=vs2.detach().cpu().numpy().astype(np.float64); vl2=vl2.detach().cpu().numpy().astype(np.float64)
        for k,i in enumerate(ends): bootS[i]=vs2[k]; bootL[i]=vl2[k]
    AS=np.zeros(n,np.float64); AL=np.zeros(n,np.float64); AO=np.zeros(n,np.float64)
    for a0,a1 in chunks:
        lastS=lastL=lastO=0.0
        for t in range(a1-1,a0-1,-1):
            term=TERM[t]
            if term>0.5: vnS=vnL=vnO=0.0
            elif t==a1-1: vnS=bootS[t]; vnL=bootL[t]; vnO=vnS+vnL
            else: vnS=VS[t+1]; vnL=VL[t+1]; vnO=VT[t+1]
            dS=RS[t]+gamma*(1.0-term)*vnS-VS[t]
            dL=RL[t]+gamma*(1.0-term)*vnL-VL[t]
            dO=R[t]+gamma*(1.0-term)*vnO-VT[t]
            lastS=dS+gamma*gae_lambda*(1.0-term)*lastS
            lastL=dL+gamma*gae_lambda*(1.0-term)*lastL
            lastO=dO+gamma*gae_lambda*(1.0-term)*lastO
            AS[t]=lastS; AL[t]=lastL; AO[t]=lastO
    joint=AS+AL
    retS=AS+VS; retL=AL+VL; retJ=joint+VT
    gae_identity_err=float(np.max(np.abs(AO-joint))) if n else 0.0
    ret_identity_err=float(np.max(np.abs((AO+VT)-retJ))) if n else 0.0
    decomp["joint_gae_identity_max_error"]=gae_identity_err
    decomp["joint_return_identity_max_error"]=ret_identity_err
    decomp["gae_identity_pass"]=bool(gae_identity_err<=1e-9)
    return AS,AL,joint,VS,VL,retS,retL,decomp


def normalize_joint(joint_raw,device):
    a=torch.as_tensor(joint_raw,dtype=torch.float32,device=device)
    raw_mean=float(a.mean()); raw_std=float(a.std(unbiased=False))
    z=(a-a.mean())/(a.std(unbiased=False)+1e-8)
    sign_mismatch=float(((torch.sign(a)!=torch.sign(z)) & (a.abs()>1e-12)).float().mean())
    z=torch.clamp(z,-10.0,10.0)
    z_mean=float(z.mean()); z_std=float(z.std(unbiased=False))
    return z,{"joint_advantage_raw_mean":raw_mean,"joint_advantage_raw_std":raw_std,
              "joint_advantage_norm_mean":z_mean,"joint_advantage_norm_std":z_std,
              "joint_raw_vs_normalized_sign_mismatch_frac":sign_mismatch}


def _ev(pred,target):
    pred=np.asarray(pred,np.float64); target=np.asarray(target,np.float64)
    var=float(np.var(target))
    if var<=1e-15: return None
    return float(1.0-np.mean((pred-target)**2)/var)


def _stats_from_mb_records(records):
    keys=set()
    for r in records: keys.update(r.keys())
    out={}
    for k in sorted(keys):
        vals=[]
        for r in records:
            v=r.get(k)
            if isinstance(v,(int,float,np.floating)):
                fv=float(v)
                if math.isfinite(fv): vals.append(fv)
        if vals: out[k]=float(np.mean(vals))
    out["n_minibatches"]=len(records)
    return out


def ppo_update_ppof(ag,buf,device,cfg,update_ctx=None):
    """Exact PPO-F update. Returns last update aggregate metrics (all finite)."""
    update_ctx=update_ctx or {}
    raw=buf.rows_raw; n=len(raw)
    if n==0: return {}
    S=torch.as_tensor(np.stack([r["s"] for r in raw]),dtype=torch.float32,device=device)
    M=torch.as_tensor(np.stack([r["m"] for r in raw]),dtype=torch.float32,device=device)
    A=torch.as_tensor(np.asarray([r["a"] for r in raw]),dtype=torch.long,device=device)
    LOGP=torch.as_tensor(np.asarray([r["logp"] for r in raw]),dtype=torch.float32,device=device)
    ac=ag["ac"]
    AS,AL,joint_raw,VS,VL,retS,retL,decomp=compute_gae_dual(raw,ac,device,float(cfg.get("gamma",1.0)),float(cfg.get("ppo_gae_lambda",0.99)))
    if not (np.isfinite(AS).all() and np.isfinite(AL).all() and np.isfinite(joint_raw).all()):
        raise FloatingPointError("nonfinite PPO-F dual GAE")
    adv_t,norm_meta=normalize_joint(joint_raw,device)
    tAS=torch.as_tensor(AS,dtype=torch.float32,device=device)
    tAL=torch.as_tensor(AL,dtype=torch.float32,device=device)
    typeI,typeII,lower_all,upper_all=classify_and_bounds(tAS,tAL,adv_t)
    type_other=~(typeI|typeII)
    retS_t=torch.as_tensor(retS,dtype=torch.float32,device=device)
    retL_t=torch.as_tensor(retL,dtype=torch.float32,device=device)
    # rollout-level pre-update value losses / explained variance
    with torch.no_grad():
        _,vs_pre,vl_pre=ac(S)
        vs_pre_np=vs_pre.detach().cpu().numpy(); vl_pre_np=vl_pre.detach().cpu().numpy()
    rollout_vs_loss=float(np.mean((vs_pre_np-retS)**2)); rollout_vl_loss=float(np.mean((vl_pre_np-retL)**2))
    rollout_ev_s=_ev(vs_pre_np,retS); rollout_ev_l=_ev(vl_pre_np,retL)
    sign_adv_conflict=float(np.mean(np.sign(AS)!=np.sign(AL)))
    base_metrics={
        **decomp,**norm_meta,
        "success_advantage_mean":float(np.mean(AS)),"success_advantage_std":float(np.std(AS)),
        "latency_advantage_mean":float(np.mean(AL)),"latency_advantage_std":float(np.std(AL)),
        "joint_advantage_raw_mean":float(np.mean(joint_raw)),"joint_advantage_raw_std":float(np.std(joint_raw)),
        "success_adv_neg_latency_adv_pos_frac":float(np.mean((AS<0)&(AL>0))),
        "success_adv_pos_latency_adv_neg_frac":float(np.mean((AS>0)&(AL<0))),
        "branch_sign_conflict_frac":sign_adv_conflict,
        "typeI_frac":float(typeI.float().mean()),"typeII_frac":float(typeII.float().mean()),
        "type_other_frac":float(type_other.float().mean()),
        "success_explained_variance":rollout_ev_s,"latency_explained_variance":rollout_ev_l,
        "success_value_loss_rollout":rollout_vs_loss,"latency_value_loss_rollout":rollout_vl_loss,
        "combined_value_loss_rollout":0.5*(rollout_vs_loss+rollout_vl_loss),
        "v_s_mean":float(np.mean(vs_pre_np)),"v_l_mean":float(np.mean(vl_pre_np)),
        "v_s_std":float(np.std(vs_pre_np)),"v_l_std":float(np.std(vl_pre_np)),
        "success_return_mean":float(np.mean(retS)),"latency_return_mean":float(np.mean(retL)),
    }
    mb=int(cfg.get("ppo_minibatch",128)); epochs=int(cfg.get("ppo_epochs",4))
    clip=float(cfg.get("ppo_clip",0.2)); ent_coef=float(cfg.get("ppo_entropy",0.001))
    target_kl=float(cfg.get("ppo_target_kl",0.02)); grad_clip=float(cfg.get("grad_clip_norm",1.0)); c_v=float(cfg.get("value_loss_coef",0.5))
    params=[p for p in ac.parameters() if p.requires_grad]
    mb_records=[]; last={}; ppo_epochs_done=0; early_stopped=False
    for epoch in range(epochs):
        perm=torch.randperm(n,device=device); kls=[]
        for i in range(0,n,mb):
            idx=perm[i:i+mb]; mbn=int(idx.numel())
            logits,vs,vl=ac(S[idx])
            p=base.masked_softmax(logits,M[idx])
            logp=torch.log(p.gather(1,A[idx,None]).squeeze(1)+1e-12)
            ratio=torch.exp(torch.clamp(logp-LOGP[idx],-20.0,20.0))
            adv_n=adv_t[idx]; aS=tAS[idx]; aL=tAL[idx]; tI=typeI[idx]; tII=typeII[idx]
            lower=lower_all[idx]; upper=upper_all[idx]
            surr1=ratio*adv_n
            ratio_clip=torch.minimum(torch.maximum(ratio,lower),upper)
            surr2=ratio_clip*adv_n
            ent=-(p*torch.log(p+1e-12)).sum(1).mean()
            loss_pi=-torch.min(surr1,surr2).mean()-ent_coef*ent
            ratio_clip_orig=torch.clamp(ratio,1.0-clip,1.0+clip)
            surr2_orig=ratio_clip_orig*adv_n
            loss_pi_orig=-torch.min(surr1,surr2_orig).mean()-ent_coef*ent
            loss_vs=F.mse_loss(vs,retS_t[idx]); loss_vl=F.mse_loss(vl,retL_t[idx]); loss_v=0.5*(loss_vs+loss_vl)
            loss=loss_pi+c_v*loss_v
            if not torch.isfinite(loss): raise FloatingPointError("nonfinite PPO-F loss")
            # policy gradient difference actual vs original clipped objective on same minibatch
            ga=[g if g is not None else torch.zeros_like(pp) for g,pp in zip(torch.autograd.grad(loss_pi,params,retain_graph=True,allow_unused=True),params)]
            go=[g if g is not None else torch.zeros_like(pp) for g,pp in zip(torch.autograd.grad(loss_pi_orig,params,retain_graph=True,allow_unused=True),params)]
            gna=float(torch.sqrt(sum((g*g).sum() for g in ga))); gno=float(torch.sqrt(sum((g*g).sum() for g in go)))
            gd=float(torch.sqrt(sum(((a-b)*(a-b)).sum() for a,b in zip(ga,go))))
            dot=float(sum((a*b).sum() for a,b in zip(ga,go))); cos=float(dot/(gna*gno+1e-12))
            h={}
            with torch.no_grad():
                kl=((ratio-1.0)-torch.log(ratio)).mean()
                clip_frac=((ratio-1.0).abs()>clip).float().mean()
                clip_trig=torch.where(adv_n>0,ratio>upper,ratio<lower)
                std_trig=torch.where(adv_n>0,ratio>(1.0+clip),ratio<(1.0-clip))
                asym_specific=torch.where(adv_n>0,(tI&(ratio>upper)),(tII&(ratio<lower)))
                ratio_diff=(ratio_clip-ratio_clip_orig).abs()>1e-12
                qs=torch.quantile(ratio.detach(),torch.tensor([0.1,0.25,0.5,0.75,0.9],device=device))
                ent_val=float(ent.detach()); lp_val=float(loss_pi.detach()); lp_orig_val=float(loss_pi_orig.detach())
                lvs_val=float(loss_vs.detach()); lvl_val=float(loss_vl.detach()); lv_val=float(loss_v.detach())
                ev_s=float(1.0-torch.var(retS_t[idx]-vs.detach(),unbiased=False)/(torch.var(retS_t[idx],unbiased=False)+1e-12))
                ev_l=float(1.0-torch.var(retL_t[idx]-vl.detach(),unbiased=False)/(torch.var(retL_t[idx],unbiased=False)+1e-12))
                h={"loss_pi":lp_val,"loss_pi_original_clip":lp_orig_val,
                   "loss_pi_delta_vs_original_clip":lp_val-lp_orig_val,
                   "loss_vs":lvs_val,"loss_vl":lvl_val,"loss_v":lv_val,
                   "loss_v_contribution":float((c_v*lv_val)),
                   "approx_kl":float(kl),"clip_frac_original":float(clip_frac),
                   "clip_frac":float(clip_frac),"policy_entropy":ent_val,
                   "success_explained_variance_minibatch":ev_s,"latency_explained_variance_minibatch":ev_l,
                   "typeI_frac":float(tI.float().mean()),"typeII_frac":float(tII.float().mean()),
                   "asym_clip_actual_trigger_frac":float(clip_trig.float().mean()),
                   "asym_specific_trigger_frac":float(asym_specific.float().mean()),
                   "standard_clip_trigger_frac":float(std_trig.float().mean()),
                   "original_clip_theoretical_trigger_frac":float(clip_frac),
                   "asym_objective_differs_round_to_orig_frac":float(ratio_diff.float().mean()),
                   "policy_grad_norm_actual":gna,"policy_grad_norm_original_clip":gno,
                   "policy_grad_diff_norm":gd,"policy_grad_cosine_vs_original_clip":cos,
                   "ratio_mean":float(ratio.mean()),"ratio_std":float(ratio.std(unbiased=False)),
                   "ratio_q10":float(qs[0]),"ratio_q25":float(qs[1]),"ratio_q50":float(qs[2]),"ratio_q75":float(qs[3]),"ratio_q90":float(qs[4]),
                   "adv_norm_mean_mb":float(adv_n.mean()),"adv_norm_std_mb":float(adv_n.std(unbiased=False)),
                   "success_adv_mean_mb":float(aS.mean()),"success_adv_std_mb":float(aS.std(unbiased=False)),
                   "latency_adv_mean_mb":float(aL.mean()),"latency_adv_std_mb":float(aL.std(unbiased=False)),
                   "minibatch_size":mbn}
            lr_now=float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            loss.backward()
            gn=float(base.grad_norm(ac.parameters()))
            if not math.isfinite(gn):
                ag["opt"].zero_grad(); h["update_skipped_nonfinite_grad"]=1.0
            else:
                torch.nn.utils.clip_grad_norm_(ac.parameters(),grad_clip)
                ag["opt"].step(); h["update_skipped_nonfinite_grad"]=0.0
            h.update({"update_id":int(update_ctx.get("update_id",-1)),"rollout_id":int(update_ctx.get("rollout_id",-1)),
                      "global_env_step":int(update_ctx.get("global_env_step",-1)),"ppo_epoch":epoch+1,
                      "minibatch_in_epoch":i//mb,"learning_rate":lr_now,
                      "gradient_norm_before_clip":gn,
                      "gradient_clipping_triggered":float(bool(gn>grad_clip))})
            mb_records.append(h); kls.append(float(h["approx_kl"]))
            last={"loss_pi":h["loss_pi"],"loss_pi_original_clip":h["loss_pi_original_clip"],
                  "loss_vs":h["loss_vs"],"loss_vl":h["loss_vl"],"loss_v":h["loss_v"],
                  "grad_pi":gn,"grad_norm_before_clip":gn,
                  "approx_kl":h["approx_kl"],"clip_frac":h["clip_frac"],
                  "policy_entropy":h["policy_entropy"],
                  "success_value_loss":h["loss_vs"],"latency_value_loss":h["loss_vl"],
                  "combined_value_loss":h["loss_v"],"value_loss":h["loss_v"],
                  "ppo_epochs_done":epoch+1,"target_kl_early_stop":False}
        ppo_epochs_done=epoch+1
        if kls and float(np.mean(kls))>1.5*target_kl:
            early_stopped=True; last["target_kl_early_stop"]=True; break
        last["target_kl_early_stop"]=False; last["ppo_epochs_done"]=ppo_epochs_done
    agg=_stats_from_mb_records(mb_records)
    out=dict(base_metrics); out.update(agg)
    out.update({"n_rows":int(n),"minibatch_count":int(agg.get("n_minibatches",0)*1),
                "actual_ppo_epochs":int(ppo_epochs_done),"ppo_epochs_done":int(ppo_epochs_done),
                "target_kl_early_stop":bool(early_stopped),
                "update_id":int(update_ctx.get("update_id",-1)),"rollout_id":int(update_ctx.get("rollout_id",-1)),
                "global_env_step":int(update_ctx.get("global_env_step",-1)),
                "episode_start":int(update_ctx.get("episode_start",-1)),"episode_end":int(update_ctx.get("episode_end",-1)),
                "post_update_loss_pi":last.get("loss_pi"),"post_update_loss_v":last.get("loss_v"),
                "asymmetric_clip_mechanism_changed_policy_grad":bool(float(agg.get("policy_grad_diff_norm",0.0))>0),
                "update_skipped_nonfinite_grad_count":int(sum(r.get("update_skipped_nonfinite_grad",0) for r in mb_records))})
    # ensure conservative numeric copy of last values
    for k,v in last.items():
        if k not in out and isinstance(v,(int,float,np.floating)) and math.isfinite(float(v)): out[k]=float(v)
    buf.clear()
    return out
