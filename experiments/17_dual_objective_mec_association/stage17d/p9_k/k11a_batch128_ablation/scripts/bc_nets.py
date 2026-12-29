#!/usr/bin/env python3
"""Independent three-hidden-layer network classes for K11-A-NetDepth-FixedLR.

All models use exactly three hidden layers [256, 256, 256] with ReLU. No
LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra branches.
Historical auxiliary heads (ActorCritic pi + v) are preserved; the v head is
attached after the third hidden layer exactly as in the historical two-layer
ActorCritic17/ActorCriticNetSize design.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

STATE_DIM = 159
N_ACT = 10
NEG_INF = -1e18


def validate_hidden_dims(hidden_dims):
    if isinstance(hidden_dims, str):
        hidden_dims = [int(x.strip()) for x in hidden_dims.replace("x", ",").split(",") if x.strip()]
    elif isinstance(hidden_dims, (tuple, list)):
        hidden_dims = [int(x) for x in hidden_dims]
    else:
        raise ValueError(f"hidden_dims must be three ints, got {hidden_dims!r}")
    if len(hidden_dims) != 3 or any(h <= 0 for h in hidden_dims):
        raise ValueError(f"hidden_dims must contain exactly three positive ints, got {hidden_dims}")
    return hidden_dims


class QNetNetDepth(nn.Module):
    """159 -> h1 -> ReLU -> h2 -> ReLU -> h3 -> ReLU -> n_act."""

    def __init__(self, state_dim: int = STATE_DIM, hidden_dims=(256, 256, 256), n_act: int = N_ACT):
        super().__init__()
        h1, h2, h3 = validate_hidden_dims(hidden_dims)
        self.state_dim = int(state_dim)
        self.hidden_dims = [h1, h2, h3]
        self.n_act = int(n_act)
        self.net = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, h3), nn.ReLU(),
            nn.Linear(h3, n_act),
        )

    def forward(self, x):
        return self.net(x)


class ActorCriticNetDepth(nn.Module):
    """Historical ActorCritic structure with three hidden layers.

    body: Linear(159,h1)-ReLU-Linear(h1,h2)-ReLU-Linear(h2,h3)-ReLU
    pi:   Linear(h3,n_act)  (action logits; deployment action path)
    v:    Linear(h3,1)      (historical auxiliary head, preserved)
    """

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


def mask_logits(logits, mask):
    mask = mask.to(logits.device, torch.float32)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    return logits.masked_fill(mask < 0.5, NEG_INF)


def masked_softmax(logits, mask):
    m = mask_logits(logits, mask)
    p = torch.softmax(m, -1)
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    total = p.sum(-1, keepdim=True)
    feasible = (mask.to(p.device, torch.float32).sum(-1, keepdim=True) > 0.5)
    return torch.where(feasible, p / (total + 1e-12), torch.zeros_like(p))


def make_agents_netdepth(algo, device, cfg, state_dim, hidden_dims):
    """Construct exact K11-A agent dict with three hidden layers.

    All optimizers use the configured fixed LR values (K11-A-NetDepth-FixedLR:
    actor/critic/ddqn/alpha optimizer all 1e-4). DDQN is true Double DQN:
    online q selects next action, target qt evaluates selected action.
    """
    h = validate_hidden_dims(hidden_dims)
    lr_actor = float(cfg["lr_actor"])
    lr_critic = float(cfg.get("lr_critic", lr_actor))
    lr_dqn = float(cfg.get("lr_dqn", lr_critic))
    lr_alpha = float(cfg.get("lr_alpha", lr_actor))
    if algo in ("ddqn", "dqn"):
        q = QNetNetDepth(state_dim=state_dim, hidden_dims=h, n_act=N_ACT).to(device)
        qt = QNetNetDepth(state_dim=state_dim, hidden_dims=h, n_act=N_ACT).to(device)
        qt.load_state_dict(q.state_dict())
        return {"q": q, "qt": qt,
                "opt": torch.optim.Adam(q.parameters(), lr=lr_dqn),
                "critic_updates": 0}
    if algo == "td3":
        q1 = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q2 = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q1t = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q2t = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        pi = ActorCriticNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        pit = ActorCriticNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr_critic),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr_actor),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    if algo == "ddpg":
        q = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        qt = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        qt.load_state_dict(q.state_dict())
        pi = ActorCriticNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        pit = ActorCriticNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q": q, "qt": qt, "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(q.parameters(), lr=lr_critic),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr_actor),
                "critic_updates": 0, "actor_updates": 0}
    if algo == "sac":
        q1 = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q2 = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q1t = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q2t = QNetNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        ac = ActorCriticNetDepth(state_dim=state_dim, hidden_dims=h).to(device)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        with torch.no_grad():
            log_alpha.fill_(math.log(float(cfg["sac_alpha_init"])))
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "ac": ac,
                "log_alpha": log_alpha,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr_critic),
                "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr_actor),
                "opt_alpha": torch.optim.Adam([log_alpha], lr=lr_alpha),
                "critic_updates": 0, "actor_updates": 0}
    raise ValueError(f"unsupported algorithm for NetDepth: {algo}")


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def linear_shapes(model):
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            rows.append({"name": name or "linear", "in_features": m.in_features,
                         "out_features": m.out_features, "bias": m.bias is not None,
                         "parameters": int(sum(p.numel() for p in m.parameters()))})
    return rows


def hidden_dims_of(model):
    return list(getattr(model, "hidden_dims", []))


def theoretical_linear_macs(in_features, out_features):
    """Multiply-accumulate operations of one Linear layer for one sample."""
    return int(in_features) * int(out_features)


def theoretical_linear_flops(in_features, out_features):
    """Approximate FLOPs for one Linear layer (multiply + add), excluding bias add."""
    return 2 * theoretical_linear_macs(in_features, out_features)
