#!/usr/bin/env python3
"""DQN networks for K10-A-DQN / K11-A-DQN comparison.
Standard DQN / historical DDQN reuse original nets17.QNet17 unchanged.
DuelingQNet17 keeps the exact original shared feature stack and adds independent
value and advantage heads with Q = V + A - mean(A)."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc
for _p in dc.EXTRA_PATHS:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
try:
    from nets17 import QNet17
except Exception:
    from experiments_placeholder import QNet17  # pragma: no cover

N_ACT = 10
STATE_DIM = 159


class DuelingQNet17(nn.Module):
    """Dueling Q network with the same shared hidden layers as nets17.QNet17.

    Initialization order matches QNet17's three linear layers for body+advantage,
    then adds the value head (so with same seed, shared body and advantage layer
    have same initialization as Standard QNet17; value head consumes extra RNG).
    """
    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 256, n_act: int = N_ACT):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        # initialization order aligned with QNet17 net.0 / net.2 / net.4
        self.advantage_head = nn.Linear(hidden, n_act)
        self.value_head = nn.Linear(hidden, 1)

    def forward_components(self, x):
        h = self.body(x)
        v = self.value_head(h)          # [B, 1]
        a = self.advantage_head(h)      # [B, n_act]
        return v, a

    def forward(self, x):
        v, a = self.forward_components(x)
        q = v + a - a.mean(dim=-1, keepdim=True)
        return q


def make_agent(dqn_variant: str, device, cfg: dict, state_dim: int = STATE_DIM):
    """Fresh randomly initialized DQN agent (online q + target qt + Adam)."""
    hidden = int(cfg["hidden"])
    if dqn_variant == "standard":
        q = QNet17(state_dim=state_dim, hidden=hidden, n_act=N_ACT).to(device)
        qt = QNet17(state_dim=state_dim, hidden=hidden, n_act=N_ACT).to(device)
        net_name = "QNet17"
    elif dqn_variant == "dueling":
        q = DuelingQNet17(state_dim=state_dim, hidden=hidden, n_act=N_ACT).to(device)
        qt = DuelingQNet17(state_dim=state_dim, hidden=hidden, n_act=N_ACT).to(device)
        net_name = "DuelingQNet17"
    else:
        raise ValueError(f"unknown dqn_variant {dqn_variant}")
    qt.load_state_dict(q.state_dict())
    ag = {"q": q, "qt": qt,
          "opt": torch.optim.Adam(q.parameters(), lr=float(cfg["lr_dqn"])),
          "critic_updates": 0, "network_name": net_name, "dqn_variant": dqn_variant}
    return ag


def num_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def param_breakdown(dqn_variant: str, state_dim: int = STATE_DIM, hidden: int = 256, n_act: int = N_ACT):
    if dqn_variant == "standard":
        m = QNet17(state_dim=state_dim, hidden=hidden, n_act=n_act)
        return {"network": "QNet17", "total": num_params(m),
                "layers": {n: {"shape": list(p.shape), "params": int(p.numel())} for n, p in m.named_parameters()}}
    m = DuelingQNet17(state_dim=state_dim, hidden=hidden, n_act=n_act)
    return {"network": "DuelingQNet17", "total": num_params(m),
            "shared_body": int(sum(p.numel() for p in m.body.parameters())),
            "value_head": int(sum(p.numel() for p in m.value_head.parameters())),
            "advantage_head": int(sum(p.numel() for p in m.advantage_head.parameters())),
            "layers": {n: {"shape": list(p.shape), "params": int(p.numel())} for n, p in m.named_parameters()}}
