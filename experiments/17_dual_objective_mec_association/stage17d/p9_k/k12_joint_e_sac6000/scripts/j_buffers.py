#!/usr/bin/env python3
"""Replay buffers and PPO rollout buffer for K12-Joint-A joint actions."""
from __future__ import annotations
import copy, math
import numpy as np
import torch


class JointReplay:
    """Off-policy replay for continuous/conditional joint actions (PPO excluded).

    Stores state + joint node mask + conditional lower bounds (per node), executed
    discrete MEC index and globally-normalized physical P/B used by critics, plus
    next-state equivalents. All bounds are deterministic functions of state/energy.
    """
    def __init__(self, state_dim=159, n_mec=10, cap=50000, seed=42):
        self.state_dim = int(state_dim); self.n_mec = int(n_mec); self.cap = int(cap)
        self.rng = np.random.default_rng(int(seed))
        def z(*shape): return np.zeros(shape, np.float32)
        self.s = z(cap, self.state_dim); self.mask = z(cap, self.n_mec)
        self.mec = np.zeros(cap, np.int64)
        self.pn = z(cap); self.bn = z(cap); self.up = z(cap); self.ub = z(cap)
        self.p_lo = z(cap, self.n_mec); self.b_lo = z(cap, self.n_mec)
        self.s2 = z(cap, self.state_dim); self.mask2 = z(cap, self.n_mec)
        self.p_lo2 = z(cap, self.n_mec); self.b_lo2 = z(cap, self.n_mec)
        self.r = z(cap); self.d = z(cap)
        self.r_nav = z(cap); self.r_lat = z(cap); self.nav_step = z(cap)
        self.size = 0; self.ptr = 0

    def __len__(self): return self.size

    def add(self, s, mask, mec, pn, bn, p_lo, b_lo, s2, mask2, p_lo2, b_lo2, reward, done,
            u_p=0.0, u_b=0.0, r_nav=0.0, r_lat=0.0, nav_step=0):
        for name, v in (("s", s), ("mask", mask), ("s2", s2), ("mask2", mask2),
                        ("p_lo", p_lo), ("b_lo", b_lo), ("p_lo2", p_lo2), ("b_lo2", b_lo2)):
            if not np.all(np.isfinite(v)):
                raise ValueError(f"non-finite replay field {name}")
        if not all(math.isfinite(float(x)) for x in (pn, bn, reward, done, u_p, u_b, r_nav, r_lat, nav_step)):
            raise ValueError("non-finite scalar replay field")
        i = self.ptr
        self.s[i] = s; self.mask[i] = mask; self.mec[i] = int(mec); self.pn[i] = pn; self.bn[i] = bn
        self.up[i] = u_p; self.ub[i] = u_b
        self.p_lo[i] = p_lo; self.b_lo[i] = b_lo
        self.s2[i] = s2; self.mask2[i] = mask2; self.p_lo2[i] = p_lo2; self.b_lo2[i] = b_lo2
        self.r[i] = float(reward); self.d[i] = float(done)
        self.r_nav[i] = float(r_nav); self.r_lat[i] = float(r_lat); self.nav_step[i] = float(nav_step)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs, device):
        idx = self.rng.integers(0, self.size, size=int(bs))
        def t(name, dtype=torch.float32):
            return torch.as_tensor(getattr(self, name)[idx], dtype=dtype, device=device)
        return {
            "s": t("s"), "mask": t("mask"), "mec": torch.as_tensor(self.mec[idx], dtype=torch.long, device=device),
            "pn": t("pn"), "bn": t("bn"), "u_p": t("up"), "u_b": t("ub"),
            "p_lo": t("p_lo"), "b_lo": t("b_lo"),
            "s2": t("s2"), "mask2": t("mask2"), "p_lo2": t("p_lo2"), "b_lo2": t("b_lo2"),
            "r": t("r"), "d": t("d"), "r_nav": t("r_nav"), "r_lat": t("r_lat"), "nav_step": t("nav_step"),
        }

    def state_dict(self):
        keys = ("s", "mask", "mec", "pn", "bn", "up", "ub", "p_lo", "b_lo", "s2", "mask2",
                "p_lo2", "b_lo2", "r", "d", "r_nav", "r_lat", "nav_step")
        return {**{k: getattr(self, k)[:self.size].copy() for k in keys},
                "size": self.size, "ptr": self.ptr, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, sd):
        n = int(sd["size"])
        if n > self.cap: raise ValueError("replay checkpoint larger than cap")
        for k in ("s", "mask", "mec", "pn", "bn", "up", "ub", "p_lo", "b_lo", "s2", "mask2",
                  "p_lo2", "b_lo2", "r", "d", "r_nav", "r_lat", "nav_step"):
            getattr(self, k)[:n] = sd.get(k, np.zeros(n,np.float32)) if k in ("r_nav","r_lat","nav_step") else sd[k]
        self.size = n; self.ptr = int(sd.get("ptr", 0)); self.rng.bit_generator.state = sd["rng"]


class JointPPOBuffer:
    """Rollout buffer storing actual sampled joint actions, old logprob, value and masks."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.s = []; self.mask = []; self.mec = []
        self.z_p = []; self.z_b = []; self.u_p = []; self.u_b = []
        self.log_scale_p = []; self.log_scale_b = []
        self.logp = []; self.val = []; self.r = []; self.done = []
        self.s2 = []

    def __len__(self): return len(self.s)

    def add(self, s, mask, mec, z_p, z_b, u_p, u_b, log_scale_p, log_scale_b,
            logp, val, reward, done, s2):
        vals = (list(s) + list(mask) + [z_p, z_b, u_p, u_b, log_scale_p, log_scale_b,
                                        logp, val, reward, float(done)] + list(s2))
        if not np.all(np.isfinite(np.asarray(vals, np.float64))):
            raise ValueError("non-finite PPO rollout transition")
        self.s.append(np.asarray(s, np.float32).copy())
        self.mask.append(np.asarray(mask, np.float32).copy())
        self.mec.append(int(mec))
        self.z_p.append(float(z_p)); self.z_b.append(float(z_b))
        self.u_p.append(float(u_p)); self.u_b.append(float(u_b))
        self.log_scale_p.append(float(log_scale_p)); self.log_scale_b.append(float(log_scale_b))
        self.logp.append(float(logp)); self.val.append(float(val))
        self.r.append(float(reward)); self.done.append(bool(done))
        self.s2.append(np.asarray(s2, np.float32).copy())

    def state_dict(self):
        return {"s": [x.copy() for x in self.s], "mask": [x.copy() for x in self.mask],
                "mec": list(self.mec), "z_p": list(self.z_p), "z_b": list(self.z_b),
                "u_p": list(self.u_p), "u_b": list(self.u_b),
                "log_scale_p": list(self.log_scale_p), "log_scale_b": list(self.log_scale_b),
                "logp": list(self.logp), "val": list(self.val), "r": list(self.r),
                "done": list(self.done), "s2": [x.copy() for x in self.s2]}

    def load_state_dict(self, sd):
        self.s = [np.asarray(x, np.float32) for x in sd["s"]]
        self.mask = [np.asarray(x, np.float32) for x in sd["mask"]]
        self.mec = [int(x) for x in sd["mec"]]
        for k in ("z_p", "z_b", "u_p", "u_b", "log_scale_p", "log_scale_b", "logp", "val", "r", "done"):
            setattr(self, k, list(sd[k]))
        self.s2 = [np.asarray(x, np.float32) for x in sd["s2"]]
