#!/usr/bin/env python3
"""Independent network classes for K11-A-NetSize.

Only the two hidden layer widths are configurable via hidden_dims=[h1,h2].
Layer order/activation/heads exactly match historical K11-A QNet17 and
ActorCritic17 when hidden_dims=[256,256] (same state_dict keys, same forward).
No LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra branches.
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
        raise ValueError(f"hidden_dims must be two ints, got {hidden_dims!r}")
    if len(hidden_dims) != 2 or any(h <= 0 for h in hidden_dims):
        raise ValueError(f"hidden_dims must contain exactly two positive ints, got {hidden_dims}")
    return hidden_dims


class QNetNetSize(nn.Module):
    """159 -> h1 -> ReLU -> h2 -> ReLU -> n_act; [256,256] identical to QNet17."""

    def __init__(self, state_dim: int = STATE_DIM, hidden_dims=(256, 256), n_act: int = N_ACT):
        super().__init__()
        h1, h2 = validate_hidden_dims(hidden_dims)
        self.state_dim = int(state_dim)
        self.hidden_dims = [h1, h2]
        self.n_act = int(n_act)
        self.net = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, n_act),
        )

    def forward(self, x):
        return self.net(x)


class ActorCriticNetSize(nn.Module):
    """Historical ActorCritic17 structure with configurable two hidden widths.

    body: Linear(159,h1)-ReLU-Linear(h1,h2)-ReLU
    pi:   Linear(h2,n_act)       (action logits; only action-selection path)
    v:    Linear(h2,1)           (kept auxiliary head; NOT an Actor target/critic)
    When hidden_dims=[256,256], state_dict keys and forward outputs are identical
    to historical ActorCritic17.
    """

    def __init__(self, state_dim: int = STATE_DIM, hidden_dims=(256, 256), n_act: int = N_ACT):
        super().__init__()
        h1, h2 = validate_hidden_dims(hidden_dims)
        self.state_dim = int(state_dim)
        self.hidden_dims = [h1, h2]
        self.n_act = int(n_act)
        self.body = nn.Sequential(
            nn.Linear(state_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        self.pi = nn.Linear(h2, n_act)
        self.v = nn.Linear(h2, 1)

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


def make_agents_netsize(algo, device, cfg, state_dim, hidden_dims):
    """Construct exact K11-A agent dict with independent two-layer hidden dims.

    algo in {'ddqn','ddpg','td3','sac'}; 'ddqn' uses q/qt and updates via the
    original Double-DQN target (online q selects next action, target qt evals).
    """
    h = validate_hidden_dims(hidden_dims)
    lr_actor = float(cfg["lr_actor"])
    if algo == "ddqn":
        q = QNetNetSize(state_dim=state_dim, hidden_dims=h, n_act=N_ACT).to(device)
        qt = QNetNetSize(state_dim=state_dim, hidden_dims=h, n_act=N_ACT).to(device)
        qt.load_state_dict(q.state_dict())
        ag = {"q": q, "qt": qt,
              "opt": torch.optim.Adam(q.parameters(), lr=float(cfg["lr_dqn"])),
              "critic_updates": 0}
        return ag
    if algo == "td3":
        q1 = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q2 = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q1t = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q2t = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        pi = ActorCriticNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        pit = ActorCriticNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr_actor),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr_actor),
                "critic_updates": 0, "actor_updates": 0, "target_updates": 0}
    if algo == "ddpg":
        q = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        qt = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        qt.load_state_dict(q.state_dict())
        pi = ActorCriticNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        pit = ActorCriticNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        pit.load_state_dict(pi.state_dict())
        return {"q": q, "qt": qt, "pi": pi, "pit": pit,
                "opt_q": torch.optim.Adam(q.parameters(), lr=lr_actor),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=lr_actor),
                "critic_updates": 0, "actor_updates": 0}
    if algo == "sac":
        q1 = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q2 = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q1t = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q2t = QNetNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
        ac = ActorCriticNetSize(state_dim=state_dim, hidden_dims=h).to(device)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        with torch.no_grad():
            log_alpha.fill_(math.log(float(cfg["sac_alpha_init"])))
        return {"q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t, "ac": ac,
                "log_alpha": log_alpha,
                "opt_q": torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr_actor),
                "opt_pi": torch.optim.Adam(ac.parameters(), lr=lr_actor),
                "opt_alpha": torch.optim.Adam([log_alpha], lr=lr_actor),
                "critic_updates": 0, "actor_updates": 0}
    raise ValueError(f"unsupported algorithm for NetSize: {algo}")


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
