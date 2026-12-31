#!/usr/bin/env python3
"""Joint-action networks for K12-Joint-A (single shared Actor trunk; 240-dim Q option)."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e18
STATE_DIM = 159
N_MEC = 10
N_JOINT = 240
N_POWER = 4
N_BW = 6
P_MIN_W = 0.05; P_MAX_W = 0.2
B_MIN_HZ = 2e6; B_MAX_HZ = 10e6
LOG_STD_MIN = -5.0; LOG_STD_MAX = 0.5


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(logits.device, torch.float32)
    if m.dim() == 1: m = m.unsqueeze(0)
    x = logits.masked_fill(m < 0.5, NEG_INF)
    p = torch.softmax(x, -1)
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    total = p.sum(-1, keepdim=True)
    feasible = (m.sum(-1, keepdim=True) > 0.5)
    return torch.where(feasible, p / (total + 1e-12), torch.zeros_like(p))


def masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(values.device, torch.float32)
    if m.dim() == 1: m = m.unsqueeze(0)
    feasible = (m.sum(-1) > 0.5)
    best = values.masked_fill(m < 0.5, NEG_INF).max(-1).values
    return torch.where(feasible, best, torch.zeros_like(best))


def masked_argmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(logits.device, torch.float32)
    x = torch.as_tensor(logits, device=m.device).masked_fill(m < 0.5, NEG_INF)
    return x.argmax(-1)


def expert_entropy(p: torch.Tensor, eps=1e-12) -> torch.Tensor:
    return -(p * torch.log(p + eps)).sum(-1)


def gaussian_logprob(z, mu, logstd):
    std = torch.exp(logstd)
    return -0.5 * (((z - mu) / (std + 1e-12)) ** 2 + 2.0 * logstd + math.log(2.0 * math.pi))


def tanh_u_from_z(z):
    return torch.tanh(z)


def tanh_log_det_jac(u, eps=1e-7):
    return torch.log(torch.clamp(1.0 - u * u, min=eps))


def continuous_logprob_bounded(z, mu, logstd, scale):
    """log q(z) - log|du/dz| - log(scale) for u=tanh(z), P=a+scale*u."""
    u = tanh_u_from_z(z)
    return gaussian_logprob(z, mu, logstd) - tanh_log_det_jac(u) - torch.log(torch.clamp(scale, min=1e-12))


def continuous_entropy_proxy(u, logstd):
    """Analytic Gaussian entropy in z-space plus tanh Jacobian estimate at sample u."""
    h_z = 0.5 * (1.0 + math.log(2.0 * math.pi)) + logstd
    return h_z + tanh_log_det_jac(u)


def make_action_vector_onehot(mec, p_norm, b_norm, n_mec=10):
    """mec [B] long, p_norm/b_norm [B] in [0,1] (global physical normalization)."""
    B = mec.shape[0]
    v = torch.zeros(B, n_mec + 2, device=mec.device, dtype=torch.float32)
    v.scatter_(1, mec[:, None], 1.0)
    v[:, n_mec] = p_norm
    v[:, n_mec + 1] = b_norm
    return v


class QNetJoint(nn.Module):
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256, 256, 256), n_act=N_JOINT):
        super().__init__()
        self.state_dim = int(state_dim); self.hidden_dims = list(hidden_dims); self.n_act = int(n_act)
        layers = []
        inp = self.state_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(inp, int(h)), nn.ReLU()]
            inp = int(h)
        layers.append(nn.Linear(inp, self.n_act))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


class JointActorCritic(nn.Module):
    """Shared trunk ActorCritic for PPO (2 hidden) or Actor for SAC/DDPG/TD3 (3 hidden).

    Outputs:
      - 10 MEC logits (masked categorical preference / deterministic selection)
      - continuous Gaussian heads (mu_P, logstd_P, mu_B, logstd_B) when stochastic=True
      - continuous deterministic raw tanh inputs (raw_u_P, raw_u_B) when stochastic=False
      - scalar value head v when with_value=True
    """
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256, 256, 256), n_mec=N_MEC,
                 stochastic=True, with_value=False):
        super().__init__()
        self.state_dim = int(state_dim); self.hidden_dims = list(hidden_dims)
        self.n_mec = int(n_mec); self.stochastic = bool(stochastic); self.with_value = bool(with_value)
        layers = []
        inp = self.state_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(inp, int(h)), nn.ReLU()]
            inp = int(h)
        self.body = nn.Sequential(*layers)
        self.mec_head = nn.Linear(inp, self.n_mec)
        self.res_head = nn.Linear(inp, 4 if self.stochastic else 2)
        self.v_head = nn.Linear(inp, 1) if self.with_value else None
        # small initialization for resource heads keeps initial actions near center / moderate std
        nn.init.uniform_(self.res_head.weight, -0.02, 0.02)
        nn.init.zeros_(self.res_head.bias)
    def forward(self, x):
        h = self.body(x)
        logits = self.mec_head(h)
        res = self.res_head(h)
        val = self.v_head(h).squeeze(-1) if self.v_head is not None else None
        if self.stochastic:
            mu_p = res[:, 0]; raw_ls_p = res[:, 1]
            mu_b = res[:, 2]; raw_ls_b = res[:, 3]
            ls_p = torch.clamp(raw_ls_p, LOG_STD_MIN, LOG_STD_MAX)
            ls_b = torch.clamp(raw_ls_b, LOG_STD_MIN, LOG_STD_MAX)
            out = {"logits": logits, "mu_p": mu_p, "logstd_p": ls_p,
                   "mu_b": mu_b, "logstd_b": ls_b}
        else:
            out = {"logits": logits, "raw_u_p": torch.tanh(res[:, 0]),
                   "raw_u_b": torch.tanh(res[:, 1])}
        if self.with_value:
            out["value"] = val
        return out


class JointCritic(nn.Module):
    """Q(s, m, p_norm, b_norm): state encoder input concatenated with 12-d action vector,
    three hidden layers of configured widths, scalar output (twin critics instantiate two)."""
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256, 256, 256), n_mec=N_MEC):
        super().__init__()
        self.state_dim = int(state_dim); self.hidden_dims = list(hidden_dims); self.n_mec = int(n_mec)
        self.action_dim = self.n_mec + 2
        layers = []
        inp = self.state_dim + self.action_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(inp, int(h)), nn.ReLU()]
            inp = int(h)
        layers.append(nn.Linear(inp, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, s, action_vec):
        if s.dim() == 1: s = s.unsqueeze(0)
        if action_vec.dim() == 1: action_vec = action_vec.unsqueeze(0)
        return self.net(torch.cat([s, action_vec], dim=-1)).squeeze(-1)


def count_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def policy_state_dicts(ag):
    out = {}
    for k, v in ag.items():
        if isinstance(v, nn.Module):
            out[k] = v.state_dict()
        elif k == "log_alpha":
            out[k] = v.detach().cpu()
    return out


def optimizer_state_dicts(ag):
    return {k: v.state_dict() for k, v in ag.items() if isinstance(v, torch.optim.Optimizer)}


def load_policy_state_dicts(ag, sd):
    for k, v in sd.items():
        if k in ag and isinstance(ag[k], nn.Module):
            ag[k].load_state_dict(v)
        elif k in ag and k == "log_alpha":
            with torch.no_grad():
                ag[k].copy_(v.to(ag[k].device))


def soft_update(target, source, tau):
    for t_, s_ in zip(target.parameters(), source.parameters()):
        t_.data.mul_(1.0 - float(tau)).add_(float(tau) * s_.data)


def grad_norm(params):
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.detach().pow(2).sum())
    return math.sqrt(tot)


def tanh_log_det_jac_stable(z):
    """Stable log(1 - tanh(z)^2) = 2*(log(2) - z - softplus(-2z))."""
    return 2.0 * (math.log(2.0) - z - torch.nn.functional.softplus(-2.0 * z))


def normalized_continuous_logprob(z, mu, logstd):
    """log Normal(z; mu, sigma) - log(1 - tanh(z)^2), normalized [-1,1] resource space (no affine scale)."""
    return gaussian_logprob(z, mu, logstd) - tanh_log_det_jac_stable(z)


class BranchQNet(nn.Module):
    """Action-branching structured joint Q network for DDQN-Branch.

    Shared trunk: 159 -> 256 -> 256 ReLU. Outputs 21 values:
      Value(1) + MEC advantage(10) + Power advantage(4) + Bandwidth advantage(6).
    Q(s,m,p,b) = V + (A_m - mean A_m) + (A_p - mean A_p) + (A_b - mean A_b),
    broadcast to [B,10,4,6] and flattened in original action order id = 24*m + 6*p + b -> [B,240].
    forward(x) returns the 240 joint Q values; raw_parts(x) returns 21-output parts and expanded Q.
    """
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256,256), n_mec=N_MEC, n_power=N_POWER, n_bw=N_BW):
        super().__init__()
        self.state_dim=int(state_dim); self.hidden_dims=list(hidden_dims)
        self.n_mec=int(n_mec); self.n_power=int(n_power); self.n_bw=int(n_bw)
        layers=[]; inp=self.state_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(inp,int(h)), nn.ReLU()]; inp=int(h)
        self.body=nn.Sequential(*layers)
        self.value_head=nn.Linear(inp,1)
        self.mec_adv_head=nn.Linear(inp,self.n_mec)
        self.power_adv_head=nn.Linear(inp,self.n_power)
        self.bw_adv_head=nn.Linear(inp,self.n_bw)

    def raw_parts(self,x):
        h=self.body(x)
        v=self.value_head(h).squeeze(-1)
        am_raw=self.mec_adv_head(h); ap_raw=self.power_adv_head(h); ab_raw=self.bw_adv_head(h)
        am=am_raw-am_raw.mean(dim=-1,keepdim=True)
        ap=ap_raw-ap_raw.mean(dim=-1,keepdim=True)
        ab=ab_raw-ab_raw.mean(dim=-1,keepdim=True)
        q4d=v[:,None,None,None]+am[:,:,None,None]+ap[:,None,:,None]+ab[:,None,None,:]
        q=q4d.reshape(x.shape[0],self.n_mec*self.n_power*self.n_bw)
        return {"v":v,"a_m_raw":am_raw,"a_p_raw":ap_raw,"a_b_raw":ab_raw,
                "a_m":am,"a_p":ap,"a_b":ab,"q240":q,"q4d":q4d}

    def forward(self,x):
        return self.raw_parts(x)["q240"]


class JointActorConditional(nn.Module):
    """DDPG-A MEC-conditioned joint resource actor (deterministic).

    Shared trunk 159 -> 256 -> 256 ReLU; outputs 30 values:
      10 MEC logits + 10 per-MEC power raw_u (tanh) + 10 per-MEC bandwidth raw_u (tanh).
    """
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256,256), n_mec=N_MEC):
        super().__init__()
        self.state_dim=int(state_dim); self.hidden_dims=list(hidden_dims); self.n_mec=int(n_mec)
        layers=[]; inp=self.state_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(inp,int(h)), nn.ReLU()]; inp=int(h)
        self.body=nn.Sequential(*layers)
        self.mec_head=nn.Linear(inp,self.n_mec)
        self.power_head=nn.Linear(inp,self.n_mec)
        self.bw_head=nn.Linear(inp,self.n_mec)
        nn.init.uniform_(self.power_head.weight,-0.02,0.02); nn.init.zeros_(self.power_head.bias)
        nn.init.uniform_(self.bw_head.weight,-0.02,0.02); nn.init.zeros_(self.bw_head.bias)

    def forward(self,x):
        h=self.body(x)
        return {"logits":self.mec_head(h),"raw_u_p_nodes":torch.tanh(self.power_head(h)),
                "raw_u_b_nodes":torch.tanh(self.bw_head(h))}


class DualCritic(nn.Module):
    """DDPG-B dual-objective critic: shared trunk 256->256, two scalar heads Q_nav/Q_lat.

    Input: state159 + 12-d action vector (10 MEC one-hot + 2 normalized resource), same as original JointCritic.
    """
    def __init__(self, state_dim=STATE_DIM, hidden_dims=(256,256), n_mec=N_MEC):
        super().__init__()
        if list(hidden_dims)!=[256,256]:
            raise ValueError("DualCritic expects hidden_dims [256,256]")
        self.state_dim=int(state_dim); self.hidden_dims=list(hidden_dims); self.n_mec=int(n_mec)
        self.action_dim=self.n_mec+2
        inp=self.state_dim+self.action_dim
        self.body=nn.Sequential(nn.Linear(inp,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU())
        self.q_nav_head=nn.Linear(256,1)
        self.q_lat_head=nn.Linear(256,1)

    def forward(self,s,action_vec):
        if s.dim()==1: s=s.unsqueeze(0)
        if action_vec.dim()==1: action_vec=action_vec.unsqueeze(0)
        h=self.body(torch.cat([s,action_vec],dim=-1))
        return {"q_nav":self.q_nav_head(h).squeeze(-1),"q_lat":self.q_lat_head(h).squeeze(-1)}
