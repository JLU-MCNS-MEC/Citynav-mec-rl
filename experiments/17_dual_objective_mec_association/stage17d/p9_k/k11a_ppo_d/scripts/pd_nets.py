#!/usr/bin/env python3
"""PPO networks for K11-A-PPO-D.

- PPO-NetDepth-FixedLR: independent three-hidden-layer shared Actor-Critic
  (Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,256)-ReLU; pi(256,10); v(256,1)).
- PPO-D1 / PPO-D3: exact historical nets17.ActorCritic17 two-hidden-layer network
  (Linear(159,256)-ReLU-Linear(256,256)-ReLU; pi(256,10); v(256,1)), imported
  read-only from stage17c/nets17.py so architecture/initialization are identical.

No LayerNorm/BatchNorm/Dropout/Attention/Residual/extra heads/branches.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from nets17 import ActorCritic17, masked_softmax  # historical exact 2-hidden network

STATE_DIM = 159
N_ACT = 10


def validate_hidden_dims(hidden_dims):
    if isinstance(hidden_dims, (tuple, list)):
        h = [int(x) for x in hidden_dims]
    else:
        raise ValueError(f"hidden_dims must be a list, got {hidden_dims!r}")
    if len(h) != 3 or any(x <= 0 for x in h):
        raise ValueError(f"NetDepth hidden_dims must contain exactly three positive ints, got {h}")
    return h


class ActorCriticPPONetDepth(nn.Module):
    """Three-hidden-layer shared PPO Actor-Critic, preserving historical heads/init."""

    def __init__(self, state_dim: int = STATE_DIM, hidden_dims=(256, 256, 256), n_act: int = N_ACT):
        super().__init__()
        h1, h2, h3 = validate_hidden_dims(hidden_dims)
        self.state_dim = int(state_dim)
        self.hidden_dims = [h1, h2, h3]
        self.n_act = int(n_act)
        self.body = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, h3), nn.ReLU(),
        )
        self.pi = nn.Linear(h3, n_act)
        self.v = nn.Linear(h3, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def make_ppo_agent(variant, device, state_dim, cfg):
    hidden_dims = [int(x) for x in cfg["hidden_dims"]] if "hidden_dims" in cfg else None
    if variant == "netdepth_fixedlr":
        ac = ActorCriticPPONetDepth(state_dim=state_dim, hidden_dims=hidden_dims or (256, 256, 256), n_act=N_ACT).to(device)
        lr = float(cfg.get("fixed_lr", 1e-4))
        opt = torch.optim.Adam(ac.parameters(), lr=lr)
        return {"ac": ac, "opt": opt}
    if variant in ("d1", "d3"):
        if hidden_dims is not None and hidden_dims != [256, 256]:
            raise ValueError(f"{variant} requires original [256,256] hidden layers, got {hidden_dims}")
        ac = ActorCritic17(state_dim=state_dim, hidden=int(cfg.get("hidden", 256)), n_act=N_ACT).to(device)
        lr = float(cfg["lr_actor"])
        opt = torch.optim.Adam(ac.parameters(), lr=lr)
        return {"ac": ac, "opt": opt}
    raise ValueError(f"unknown PPO-D variant {variant}")


def hidden_dims_of(model):
    if isinstance(model, ActorCriticPPONetDepth):
        return list(model.hidden_dims)
    if isinstance(model, ActorCritic17):
        return [int(model.body[0].out_features), int(model.body[2].out_features)]
    return []


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def linear_shapes(model):
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            rows.append({"name": name or "linear", "in_features": m.in_features,
                         "out_features": m.out_features, "bias": m.bias is not None,
                         "parameters": int(sum(p.numel() for p in m.parameters()))})
    return rows


def theoretical_linear_macs(in_features, out_features):
    return int(in_features) * int(out_features)


def forward_macs(model, state_dim=STATE_DIM):
    """Linear-layer MACs of the shared actor-critic forward (body + pi + v)."""
    rows = linear_shapes(model)
    return int(sum(theoretical_linear_macs(r["in_features"], r["out_features"]) for r in rows if r["name"] != "v"))
