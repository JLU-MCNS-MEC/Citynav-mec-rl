#!/usr/bin/env python3
"""PPO-F dual-value ActorCritic architecture.

Actor path (body + pi) is identical to original PPO ActorCritic17 with
hidden_dims=[256,256] ReLU: Linear(159,256)-ReLU-Linear(256,256)-ReLU;
pi Linear(256,10). The single original v head is replaced by two independent
value heads v_s and v_l Linear(256,1) over the same shared trunk.
"""
from __future__ import annotations
import torch
import torch.nn as nn
STATE_DIM=159; N_ACT=10

class ActorCriticDualValue17(nn.Module):
    def __init__(self,state_dim:int=STATE_DIM,hidden:int=256,n_act:int=N_ACT):
        super().__init__()
        self.state_dim=int(state_dim); self.hidden=int(hidden); self.n_act=int(n_act)
        self.body=nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.pi=nn.Linear(hidden,n_act)
        self.v_s=nn.Linear(hidden,1)
        self.v_l=nn.Linear(hidden,1)
    def forward(self,x):
        h=self.body(x)
        return self.pi(h), self.v_s(h).squeeze(-1), self.v_l(h).squeeze(-1)

def make_agent_ppof(device,lr):
    ac=ActorCriticDualValue17().to(device)
    opt=torch.optim.Adam(ac.parameters(),lr=float(lr))
    return {"ac":ac,"opt":opt}

def count_params(ac):
    return int(sum(p.numel() for p in ac.parameters()))

def actor_path_params(ac):
    # body + pi parameters (actor path) count and MACs
    body_p=sum(p.numel() for p in ac.body.parameters()); pi_p=sum(p.numel() for p in ac.pi.parameters())
    v_p=sum(p.numel() for p in ac.v_s.parameters())+sum(p.numel() for p in ac.v_l.parameters())
    orig_v_p=256*1+1
    orig_total=body_p+pi_p+orig_v_p
    macs_orig=159*256+256*256+256*10+256*1
    macs_dual=159*256+256*256+256*10+256*1+256*1
    return {"total_params":count_params(ac),"original_equivalent_total_params":orig_total,
            "body_params":int(body_p),"pi_params":int(pi_p),"dual_value_head_params":int(v_p),
            "original_single_value_head_params":orig_v_p,"extra_params_vs_original":count_params(ac)-orig_total,
            "extra_params_pct":(count_params(ac)-orig_total)/orig_total*100.0,
            "actor_path_body_plus_pi_params":int(body_p+pi_p),
            "forward_linear_macs_original":int(macs_orig),"forward_linear_macs_ppo_f":int(macs_dual),
            "forward_linear_flops_original":int(2*macs_orig),"forward_linear_flops_ppo_f":int(2*macs_dual),
            "extra_forward_linear_macs":int(macs_dual-macs_orig),"extra_forward_flops":int(2*(macs_dual-macs_orig)),
            "extra_forward_macs_pct":(macs_dual-macs_orig)/macs_orig*100.0,
            "actor_pi_forward_macs_unchanged":int(256*10)}
