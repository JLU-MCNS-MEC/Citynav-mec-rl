#!/usr/bin/env python3
"""P7 return utilities with explicit terminal semantics.

Every episode end in P7 is terminal: success, premature stop, out-of-bounds,
collision, energy exhaustion, no-feasible-MEC, invalid action and the 200-step
cap.  No bootstrap is performed across an episode boundary.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def nstep_transitions(rewards, terminals, n: int):
    """Return (R, next_index, done) for each transition of one episode.

    `terminal[t]` must be True at the final step (including step_cap).
    Multi-step windows are truncated at the terminal and never cross it.
    """
    T = len(rewards)
    if T == 0:
        return []
    if len(terminals) != T:
        raise ValueError("terminals length mismatch")
    out = []
    for t in range(T):
        R = 0.0
        end = min(t + n, T)
        done = 0.0
        next_idx = min(t + n, T - 1)
        for k in range(t, end):
            R += float(rewards[k])
            if terminals[k]:
                done = 1.0
                next_idx = k
                break
        out.append((R, next_idx, done))
    return out


def gae(rewards, values, terminals, gamma: float, lam: float):
    """GAE for one navigation task; terminal rows bootstrap with 0."""
    T = len(rewards)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in range(T - 1, -1, -1):
        if terminals[t]:
            v_next = 0.0
        else:
            v_next = float(values[t + 1]) if t + 1 < T else 0.0
        delta = float(rewards[t]) + gamma * (1.0 - float(terminals[t])) * v_next \
            - float(values[t])
        last = delta + gamma * lam * (1.0 - float(terminals[t])) * last
        adv[t] = last
    return adv


def finite_replay_row(s, m, a, r, s2, m2, d) -> bool:
    return all(np.isfinite(x).all() for x in (np.asarray(s), np.asarray(m),
                                              np.asarray(s2), np.asarray(m2))) \
        and math.isfinite(float(r)) and math.isfinite(float(d))


def finite_update(loss, grads: Iterable) -> bool:
    if not math.isfinite(float(loss)):
        return False
    for g in grads:
        if g is not None and not np.isfinite(g).all():
            return False
    return True
