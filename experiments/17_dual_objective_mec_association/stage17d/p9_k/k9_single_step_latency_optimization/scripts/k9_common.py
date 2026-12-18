#!/usr/bin/env python3
"""K9 core: single-step service latency optimization rewards, K9-B fractional +
SR-constraint parameter updater, and raw-component replay buffers.

Definitions per task i:
  S_i in {0,1}; T_i = effective MEC service count (completed MEC inference steps);
  D_i = cumulative end-edge service latency (ms); L_i = D_i / T_i (ms);
  D_ref = 400 ms; c_i = L_i / D_ref = D_i / (T_i * D_ref)  (T_i = 0 -> c_i = 0 by convention, no division).

K9-A (no SR constraint):
  R_i = S_i * [0.3 + 0.7 * (1 - c_i)] = S_i * (1 - 0.7*c_i); failure R_i = 0.
  c_0 = 0; c_t = C_t / (t * D_ref) for t >= 1 effective MEC services.
  r_latency,t = -0.7 * (c_t - c_{t-1})
  success terminal: +1 exactly once; failure terminal: +0.7 * c_T exactly once.
  Success sum = 1 - 0.7*c_T; failure sum = 0.

K9-B (overall SR >= 0.5 constraint, fractional objective min E[c_i | S_i=1]):
  Full Lagrangian task reward: S_i*(rho - c_i) + lambda*(S_i - 0.5), lambda >= 0.
  Constant-removed training reward (equivalent since -0.5*lambda is action-independent
  within a gamma=1 episode with fixed parameters): S_i*(rho + lambda - c_i); failure 0.
  Step: r_latency,t = -(c_t - c_{t-1}); success terminal +(rho + lambda); failure terminal +c_T.
  Stripped success sum = rho + lambda - c_T; failure sum = 0; full = stripped - 0.5*lambda.
  Param updates every 100 episodes using last 100 tasks:
    rho <- 0.9*rho + 0.1*rho_hat (rho_hat = mean c_i over successful tasks; keep rho if none)
    lambda <- max(0, lambda + 0.1*(0.5 - SR_M100))
  Initial rho=0.5, lambda=1.0. Historical SR window remains 159-d state channel only.
"""
from __future__ import annotations
import math, sys
from collections import deque
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
K9_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K9_ROOT.parents[4]
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
if str(P9K / "scripts") not in sys.path: sys.path.insert(0, str(P9K / "scripts"))
for extra in [K9_ROOT, REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(extra) not in sys.path: sys.path.insert(0, str(extra))

D_REF_MS = 400.0
K9A_ALPHA = 0.3
K9A_BETA = 0.7
K9B_RHO_INIT = 0.5
K9B_LAMBDA_INIT = 1.0
K9B_UPDATE_EVERY = 100
K9B_RHO_MOMENTUM = 0.9
K9B_LAMBDA_LR = 0.1
K9B_SR_TARGET = 0.5
CONFIGS = {"K9-A": {"alpha": K9A_ALPHA, "beta": K9A_BETA},
           "K9-B": {"rho_init": K9B_RHO_INIT, "lambda_init": K9B_LAMBDA_INIT,
                    "update_every": K9B_UPDATE_EVERY, "sr_target": K9B_SR_TARGET}}

def ref_k9(success, d_ms, n_service):
    """Unified K9 evaluation reference reward R_ref = S*(1 - 0.7*c), c=D/(T*400)."""
    if not success: return 0.0
    T = int(n_service)
    c = (float(d_ms) / (T * D_REF_MS)) if T > 0 else 0.0
    return 1.0 - K9A_BETA * c

class K9AReward:
    name = "K9-A"
    def __init__(self, alpha=K9A_ALPHA, beta=K9A_BETA, d_ref=D_REF_MS, window=100, prior=20.0):
        self.alpha = float(alpha); self.beta = float(beta); self.d_ref = float(d_ref)
        if abs(self.alpha - K9A_ALPHA) > 1e-12 or abs(self.beta - K9A_BETA) > 1e-12: raise ValueError("K9-A requires alpha=0.3, beta=0.7")
        if abs(self.alpha + self.beta - 1.0) > 1e-12: raise ValueError("alpha+beta must equal 1")
        if not math.isfinite(self.d_ref) or self.d_ref <= 0: raise ValueError("bad d_ref")
        self.window = int(window); self.prior = float(prior); self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5; self.sr_est = 0.5; self.reset_episode_state()
    def reset_episode_state(self):
        self.d_prev = 0.0; self.t_prev = 0; self.c_prev = 0.0
    def begin_episode(self):
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior) / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.reset_episode_state(); return self.sr_base
    def end_episode(self, success): self.hist.append(1 if success else 0)
    def step(self, cum_latency, n_service, done, success):
        D = float(cum_latency); T = int(n_service)
        if not math.isfinite(D): raise ValueError("non-finite cumulative latency")
        if T < self.t_prev: raise ValueError(f"effective service count decreased {self.t_prev}->{T}")
        if D < self.d_prev - 1e-7: raise ValueError(f"cumulative latency decreased {self.d_prev}->{D}")
        if T == self.t_prev and D > self.d_prev + 1e-6: raise ValueError("latency increased without effective service step")
        if T > self.t_prev + 1: raise ValueError(f"effective service count jumped {self.t_prev}->{T}")
        if (not done) and T != self.t_prev + 1: raise ValueError("nonterminal step must be exactly one effective MEC service")
        D = max(D, self.d_prev)
        c_new = (D / (T * self.d_ref)) if T > 0 else 0.0
        r_lat = -self.beta * (c_new - self.c_prev)
        st = 1.0 if (done and success) else 0.0
        fc = self.beta * c_new if (done and not success) else 0.0
        tc = st + fc
        self.d_prev = D; self.t_prev = T; self.c_prev = c_new
        return r_lat + tc, r_lat, st, fc, tc, c_new
    def components(self, d_total, n_service, success):
        D = float(d_total); T = int(n_service); S = 1.0 if success else 0.0
        c = (D / (T * self.d_ref)) if T > 0 else 0.0
        training = S * (1.0 - self.beta * c)
        return {"c_T": c, "L_T_ms": (D / T if T > 0 else None), "training_reward": training,
                "k9_reference_reward": training,
                "sr_subreward": self.alpha * S, "delay_subreward": self.beta * S * (1.0 - c),
                "step_latency_feedback_sum": -self.beta * c,
                "success_terminal_reward": 1.0 if success else 0.0,
                "failure_terminal_compensation": (self.beta * c if not success else 0.0),
                "terminal_compensation": (1.0 if success else self.beta * c),
                "full_lagrangian_reward": training, "constant_removed": 0.0}

class K9BReward:
    name = "K9-B"
    def __init__(self, rho=K9B_RHO_INIT, lam=K9B_LAMBDA_INIT, d_ref=D_REF_MS, window=100, prior=20.0):
        self.rho = float(rho); self.lam = float(lam); self.d_ref = float(d_ref)
        if not (math.isfinite(self.rho) and math.isfinite(self.lam) and self.lam >= 0.0): raise ValueError("bad rho/lambda")
        if not math.isfinite(self.d_ref) or self.d_ref <= 0: raise ValueError("bad d_ref")
        self.window = int(window); self.prior = float(prior); self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5; self.sr_est = 0.5; self.reset_episode_state()
    def set_params(self, rho, lam):
        rho = float(rho); lam = float(lam)
        if not math.isfinite(rho) or not math.isfinite(lam) or lam < 0.0: raise ValueError(f"bad params rho={rho} lambda={lam}")
        self.rho = rho; self.lam = lam; return self.rho, self.lam
    def reset_episode_state(self):
        self.d_prev = 0.0; self.t_prev = 0; self.c_prev = 0.0
    def begin_episode(self):
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior) / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.reset_episode_state(); return self.sr_base
    def end_episode(self, success): self.hist.append(1 if success else 0)
    def step(self, cum_latency, n_service, done, success):
        D = float(cum_latency); T = int(n_service)
        if not math.isfinite(D): raise ValueError("non-finite cumulative latency")
        if T < self.t_prev: raise ValueError(f"effective service count decreased {self.t_prev}->{T}")
        if D < self.d_prev - 1e-7: raise ValueError(f"cumulative latency decreased {self.d_prev}->{D}")
        if T == self.t_prev and D > self.d_prev + 1e-6: raise ValueError("latency increased without effective service step")
        if T > self.t_prev + 1: raise ValueError(f"effective service count jumped {self.t_prev}->{T}")
        if (not done) and T != self.t_prev + 1: raise ValueError("nonterminal step must be exactly one effective MEC service")
        D = max(D, self.d_prev)
        c_new = (D / (T * self.d_ref)) if T > 0 else 0.0
        r_lat = -(c_new - self.c_prev)
        st = (self.rho + self.lam) if (done and success) else 0.0
        fc = c_new if (done and not success) else 0.0
        tc = st + fc
        self.d_prev = D; self.t_prev = T; self.c_prev = c_new
        return r_lat + tc, r_lat, st, fc, tc, c_new
    def components(self, d_total, n_service, success, rho=None, lam=None):
        rho = self.rho if rho is None else float(rho); lam = self.lam if lam is None else float(lam)
        D = float(d_total); T = int(n_service); S = 1.0 if success else 0.0
        c = (D / (T * self.d_ref)) if T > 0 else 0.0
        stripped = S * (rho + lam - c)
        full = S * (rho - c) + lam * (S - 0.5)
        return {"c_T": c, "L_T_ms": (D / T if T > 0 else None),
                "training_reward": stripped, "full_lagrangian_reward": full,
                "k9_reference_reward": S * (1.0 - K9A_BETA * c),
                "sr_subreward": lam * S, "delay_subreward": S * (rho - c),
                "fractional_term": S * (rho - c),
                "lambda_full_term": lam * (S - 0.5), "constant_removed": -0.5 * lam,
                "step_latency_feedback_sum": -c,
                "success_terminal_reward": (rho + lam) if success else 0.0,
                "failure_terminal_compensation": (c if not success else 0.0),
                "terminal_compensation": ((rho + lam) if success else c),
                "rho_used": rho, "lambda_used": lam}

class K9BParamUpdater:
    """Every 100 complete episodes update rho (success-only mean normalized single-step latency)
    and nonnegative lambda (SR target 0.5), using only the last 100 completed episodes."""
    def __init__(self, rho_init=K9B_RHO_INIT, lam_init=K9B_LAMBDA_INIT, update_every=K9B_UPDATE_EVERY,
                 rho_momentum=K9B_RHO_MOMENTUM, lam_lr=K9B_LAMBDA_LR, sr_target=K9B_SR_TARGET):
        self.rho = float(rho_init); self.lam = float(lam_init)
        self.rho_init = float(rho_init); self.lam_init = float(lam_init)
        self.update_every = int(update_every)
        self.rho_momentum = float(rho_momentum); self.lam_lr = float(lam_lr); self.sr_target = float(sr_target)
        if self.update_every <= 0: raise ValueError("update_every must be positive")
        self.window = deque(maxlen=self.update_every)
        self.last_episode = 0; self.events = []
    def observe_episode(self, episode, success, c_i):
        ep = int(episode)
        if ep != self.last_episode + 1: raise ValueError(f"non-contiguous episode {ep} after {self.last_episode}")
        if not math.isfinite(float(c_i)) or float(c_i) < 0: raise ValueError(f"non-finite/negative c_i={c_i}")
        self.window.append({"episode": ep, "success": bool(success), "c_i": float(c_i)})
        self.last_episode = ep
        if ep % self.update_every != 0: return None
        win = list(self.window)
        n = len(win); succ = [x for x in win if x["success"]]
        sr = len(succ) / n if n else 0.0
        c_hat = float(np.mean([x["c_i"] for x in succ])) if succ else None
        rho_before = self.rho; lam_before = self.lam
        rho_after = self.rho_momentum * rho_before + (1.0 - self.rho_momentum) * c_hat if c_hat is not None else rho_before
        lam_after = max(0.0, lam_before + self.lam_lr * (self.sr_target - sr))
        if not (math.isfinite(rho_after) and math.isfinite(lam_after) and lam_after >= 0.0):
            raise ValueError(f"bad updated params rho={rho_after} lambda={lam_after}")
        rec = {"episode": ep, "phase_index": int(ep // self.update_every),
               "window_start": int(win[0]["episode"]), "window_end": int(win[-1]["episode"]),
               "n_window": n, "n_success": len(succ), "sr_m100": float(sr),
               "rho_hat": c_hat, "rho_before": float(rho_before), "rho_after": float(rho_after),
               "lambda_before": float(lam_before), "lambda_after": float(lam_after),
               "constraint_violation_before": float(max(0.0, self.sr_target - sr)),
               "warning": (None if succ else "no_success_in_window: rho unchanged, lambda updated by SR gap")}
        self.events.append(rec); self.rho = float(rho_after); self.lam = float(lam_after)
        return rec
    def window_sr(self):
        win = list(self.window)
        return (sum(1 for x in win if x["success"]) / len(win)) if win else None
    def state_dict(self):
        return {"rho": self.rho, "lam": self.lam, "lambda": self.lam, "rho_init": self.rho_init, "lam_init": self.lam_init,
                "update_every": self.update_every, "rho_momentum": self.rho_momentum, "lam_lr": self.lam_lr,
                "sr_target": self.sr_target, "window": list(self.window), "last_episode": self.last_episode,
                "events": list(self.events)}
    def load_state_dict(self, d):
        self.rho = float(d["rho"]); self.lam = float(d.get("lambda", d["lam"]))
        if not (math.isfinite(self.rho) and math.isfinite(self.lam) and self.lam >= 0.0): raise ValueError("bad loaded params")
        self.rho_init = float(d.get("rho_init", self.rho_init)); self.lam_init = float(d.get("lam_init", self.lam_init))
        self.update_every = int(d.get("update_every", self.update_every))
        self.rho_momentum = float(d.get("rho_momentum", self.rho_momentum)); self.lam_lr = float(d.get("lam_lr", self.lam_lr))
        self.sr_target = float(d.get("sr_target", self.sr_target))
        self.window = deque(d.get("window", []), maxlen=self.update_every)
        self.last_episode = int(d.get("last_episode", 0)); self.events = list(d.get("events", []))

def _failure_c(d_cum_ms, n_service, d_ref):
    T = int(n_service)
    if T <= 0: return 0.0
    return float(d_cum_ms) / (T * d_ref)

class K9AReplay:
    mode = "A"
    def __init__(self, state_dim, n_act, cap, seed, d_ref=D_REF_MS, beta=K9A_BETA):
        self.state_dim = int(state_dim); self.n_act = int(n_act); self.cap = int(cap)
        self.d_ref = float(d_ref); self.beta = float(beta); self.rng = np.random.default_rng(seed)
        self.s = np.zeros((cap, state_dim), np.float32); self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64); self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32); self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64)  # sum of per-step delays over transition window (diagnostic)
        self.r_latency = np.zeros(cap, np.float64); self.terminal_comp = np.zeros(cap, np.float64)
        self.failure_comp = np.zeros(cap, np.float64); self.success_term = np.zeros(cap, np.float32)
        self.reward = np.zeros(cap, np.float64); self.d_cum_ms = np.zeros(cap, np.float64)
        self.n_service = np.zeros(cap, np.int64); self.size = 0; self.ptr = 0
    def __len__(self): return self.size
    def add_transition(self, s, m, a, s2, m2, done, delay_ms, r_latency, terminal_comp,
                       failure_comp, success_term, reward, d_cum_ms, n_service,
                       rho_collected=None, lambda_collected=None):
        dm = float(delay_ms); rl = float(r_latency); tc = float(terminal_comp); fc = float(failure_comp)
        rw = float(reward); done_b = bool(done); succ = bool(success_term) and done_b
        T = int(n_service); dref = self.d_ref
        if not (math.isfinite(dm) and math.isfinite(rl) and math.isfinite(tc) and math.isfinite(fc) and math.isfinite(rw)): raise ValueError("non-finite replay fields")
        if dm < 0: raise ValueError("negative delay_ms")
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError(f"K9-A reward != r_latency+terminal_comp: {rw} vs {rl+tc}")
        if not done_b:
            if tc != 0.0 or fc != 0.0 or succ: raise ValueError("K9-A nonterminal transition has terminal fields")
        else:
            c_T = _failure_c(d_cum_ms, T, dref)
            if succ:
                if abs(tc - 1.0) > 1e-9 or fc != 0.0: raise ValueError(f"K9-A success terminal comp must be 1, got {tc}/{fc}")
            else:
                if abs(fc - self.beta * c_T) > 1e-8 or abs(tc - fc) > 1e-9: raise ValueError(f"K9-A failure comp {fc}/{tc} != beta*c_T {self.beta*c_T}")
        i = self.ptr
        self.s[i] = s; self.m[i] = m; self.a[i] = int(a); self.s2[i] = s2; self.m2[i] = m2
        self.d[i] = 1.0 if done_b else 0.0; self.delay_ms[i] = dm; self.r_latency[i] = rl
        self.terminal_comp[i] = tc; self.failure_comp[i] = fc; self.success_term[i] = 1.0 if succ else 0.0
        self.reward[i] = rw; self.d_cum_ms[i] = float(d_cum_ms); self.n_service[i] = T
        self.ptr = (self.ptr + 1) % self.cap; self.size = min(self.size + 1, self.cap)
    def sample(self, bs, device=None):
        import torch
        idx = self.rng.integers(0, self.size, size=int(bs))
        return (torch.as_tensor(self.s[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.m[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.a[idx], dtype=torch.long, device=device),
                torch.as_tensor(self.reward[idx].astype(np.float32), dtype=torch.float32, device=device),
                torch.as_tensor(self.s2[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.m2[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.d[idx], dtype=torch.float32, device=device))
    def audit(self):
        n = self.size
        if n == 0: return {"size": 0, "pass": True, "max_abs_reward_identity_diff": 0.0}
        rl = self.r_latency[:n]; tc = self.terminal_comp[:n]; fc = self.failure_comp[:n]; rw = self.reward[:n]
        d = self.d[:n]; st = self.success_term[:n]; dc = self.d_cum_ms[:n]; T = self.n_service[:n]
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm_bad = int(np.sum((d < 0.5) & ((tc != 0) | (fc != 0) | (st != 0))))
        succ_m = (d > 0.5) & (st > 0.5); fail_m = (d > 0.5) & (st < 0.5)
        bad_succ = int(np.sum(np.abs(tc[succ_m] - 1.0) > 1e-7)) if succ_m.any() else 0
        expect_fc = np.array([self.beta * _failure_c(dc[i], T[i], self.d_ref) for i in np.where(fail_m)[0]], float) if fail_m.any() else np.array([], float)
        bad_fail = int(np.sum(np.abs(fc[fail_m] - expect_fc) > 1e-7)) if fail_m.any() else 0
        bad_fail_tc = int(np.sum(np.abs(tc[fail_m] - fc[fail_m]) > 1e-9)) if fail_m.any() else 0
        fin = bool(np.all(np.isfinite(rw)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)))
        ok = bool(max_id <= 1e-6 and nonterm_bad == 0 and bad_succ == 0 and bad_fail == 0 and bad_fail_tc == 0 and fin)
        return {"size": n, "max_abs_reward_identity_diff": max_id, "nonterminal_terminal_bad": nonterm_bad,
                "bad_success_comp": bad_succ, "bad_failure_comp": bad_fail, "bad_failure_tc": bad_fail_tc,
                "finite": fin, "pass": ok}
    def state_dict(self):
        keys = ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp", "failure_comp",
                "success_term", "reward", "d_cum_ms", "n_service")
        return {**{k: getattr(self, k)[:self.size].copy() for k in keys},
                "size": self.size, "ptr": self.ptr, "d_ref": self.d_ref, "beta": self.beta, "rng": self.rng.bit_generator.state}
    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap: raise ValueError("replay checkpoint larger than cap")
        if abs(float(rp.get("d_ref", self.d_ref)) - self.d_ref) > 1e-12 or abs(float(rp.get("beta", self.beta)) - self.beta) > 1e-12: raise ValueError("replay config mismatch")
        for k in ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp", "failure_comp",
                  "success_term", "reward", "d_cum_ms", "n_service"): getattr(self, k)[:n] = rp[k]
        self.size = n; self.ptr = int(rp.get("ptr", 0)); self.rng.bit_generator.state = rp["rng"]

class K9BReplay:
    mode = "B"
    def __init__(self, state_dim, n_act, cap, seed, d_ref=D_REF_MS, rho=K9B_RHO_INIT, lam=K9B_LAMBDA_INIT):
        self.state_dim = int(state_dim); self.n_act = int(n_act); self.cap = int(cap)
        self.d_ref = float(d_ref); self.rng = np.random.default_rng(seed); self.rho = float(rho); self.lam = float(lam)
        self.s = np.zeros((cap, state_dim), np.float32); self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64); self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32); self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64); self.r_latency = np.zeros(cap, np.float64)
        self.terminal_comp_collected = np.zeros(cap, np.float64); self.failure_comp = np.zeros(cap, np.float64)
        self.success_term = np.zeros(cap, np.float32); self.reward_collected = np.zeros(cap, np.float64)
        self.rho_collected = np.zeros(cap, np.float64); self.lambda_collected = np.zeros(cap, np.float64)
        self.d_cum_ms = np.zeros(cap, np.float64); self.n_service = np.zeros(cap, np.int64)
        self.size = 0; self.ptr = 0
    def __len__(self): return self.size
    def set_params(self, rho, lam):
        rho = float(rho); lam = float(lam)
        if not math.isfinite(rho) or not math.isfinite(lam) or lam < 0: raise ValueError("bad replay params")
        self.rho = rho; self.lam = lam; return rho, lam
    def add_transition(self, s, m, a, s2, m2, done, delay_ms, r_latency, terminal_comp,
                       failure_comp, success_term, reward, d_cum_ms, n_service,
                       rho_collected, lambda_collected):
        dm = float(delay_ms); rl = float(r_latency); tc = float(terminal_comp); fc = float(failure_comp)
        rw = float(reward); done_b = bool(done); succ = bool(success_term) and done_b
        rc = float(rho_collected); lc = float(lambda_collected); T = int(n_service)
        if not all(math.isfinite(x) for x in (dm, rl, tc, fc, rw, rc, lc)): raise ValueError("non-finite K9-B replay fields")
        if dm < 0: raise ValueError("negative delay_ms")
        if not math.isfinite(lc) or lc < 0: raise ValueError("bad lambda_collected")
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError(f"K9-B collected reward != rl+tc: {rw} vs {rl+tc}")
        if not done_b:
            if tc != 0.0 or fc != 0.0 or succ: raise ValueError("K9-B nonterminal transition has terminal fields")
        else:
            c_T = _failure_c(d_cum_ms, T, self.d_ref)
            if succ:
                if abs(tc - (rc + lc)) > 1e-8 or fc != 0.0: raise ValueError(f"K9-B success comp {tc} != rho+lambda {rc+lc}")
            else:
                if abs(fc - c_T) > 1e-8 or abs(tc - fc) > 1e-9: raise ValueError(f"K9-B failure comp {fc}/{tc} != c_T {c_T}")
        i = self.ptr
        self.s[i] = s; self.m[i] = m; self.a[i] = int(a); self.s2[i] = s2; self.m2[i] = m2
        self.d[i] = 1.0 if done_b else 0.0; self.delay_ms[i] = dm; self.r_latency[i] = rl
        self.terminal_comp_collected[i] = tc; self.failure_comp[i] = fc
        self.success_term[i] = 1.0 if succ else 0.0; self.reward_collected[i] = rw
        self.rho_collected[i] = rc; self.lambda_collected[i] = lc
        self.d_cum_ms[i] = float(d_cum_ms); self.n_service[i] = T
        self.ptr = (self.ptr + 1) % self.cap; self.size = min(self.size + 1, self.cap)
    def _rewards_current(self, idx=None):
        sl = slice(0, self.size) if idx is None else idx
        return self.r_latency[sl] + (self.rho + self.lam) * self.success_term[sl] + self.failure_comp[sl]
    def sample(self, bs, device=None):
        import torch
        idx = self.rng.integers(0, self.size, size=int(bs))
        r = self.r_latency[idx] + (self.rho + self.lam) * self.success_term[idx] + self.failure_comp[idx]
        return (torch.as_tensor(self.s[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.m[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.a[idx], dtype=torch.long, device=device),
                torch.as_tensor(r.astype(np.float32), dtype=torch.float32, device=device),
                torch.as_tensor(self.s2[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.m2[idx], dtype=torch.float32, device=device),
                torch.as_tensor(self.d[idx], dtype=torch.float32, device=device))
    def audit(self):
        n = self.size
        if n == 0: return {"size": 0, "pass": True, "max_abs_collected_identity_diff": 0.0}
        rl = self.r_latency[:n]; tc = self.terminal_comp_collected[:n]; fc = self.failure_comp[:n]
        rwc = self.reward_collected[:n]; d = self.d[:n]; st = self.success_term[:n]
        rc = self.rho_collected[:n]; lc = self.lambda_collected[:n]; dc = self.d_cum_ms[:n]; T = self.n_service[:n]
        max_col = float(np.max(np.abs(rwc - (rl + tc))))
        nonterm_bad = int(np.sum((d < 0.5) & ((tc != 0) | (fc != 0) | (st != 0))))
        succ_m = (d > 0.5) & (st > 0.5); fail_m = (d > 0.5) & (st < 0.5)
        bad_succ = int(np.sum(np.abs(tc[succ_m] - (rc[succ_m] + lc[succ_m])) > 1e-7)) if succ_m.any() else 0
        expect_fc = np.array([_failure_c(dc[i], T[i], self.d_ref) for i in np.where(fail_m)[0]], float) if fail_m.any() else np.array([], float)
        bad_fail = int(np.sum(np.abs(fc[fail_m] - expect_fc) > 1e-7)) if fail_m.any() else 0
        bad_fail_tc = int(np.sum(np.abs(tc[fail_m] - fc[fail_m]) > 1e-9)) if fail_m.any() else 0
        # current recomputation consistency (with self.rho/self.lam)
        rcur = rl + (self.rho + self.lam) * st + fc
        # also verify formula equals raw components formula
        fin = bool(np.all(np.isfinite(rwc)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)) and np.all(np.isfinite(rcur)))
        ok = bool(max_col <= 1e-6 and nonterm_bad == 0 and bad_succ == 0 and bad_fail == 0 and bad_fail_tc == 0 and fin)
        return {"size": n, "max_abs_collected_identity_diff": max_col, "nonterminal_terminal_bad": nonterm_bad,
                "bad_success_comp_collected": bad_succ, "bad_failure_comp": bad_fail, "bad_failure_tc": bad_fail_tc,
                "current_rho": self.rho, "current_lambda": self.lam, "finite": fin, "pass": ok}
    def state_dict(self):
        keys = ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp_collected",
                "failure_comp", "success_term", "reward_collected", "rho_collected", "lambda_collected",
                "d_cum_ms", "n_service")
        return {**{k: getattr(self, k)[:self.size].copy() for k in keys},
                "size": self.size, "ptr": self.ptr, "d_ref": self.d_ref, "rho": self.rho, "lam": self.lam,
                "rng": self.rng.bit_generator.state}
    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap: raise ValueError("replay checkpoint larger than cap")
        if abs(float(rp.get("d_ref", self.d_ref)) - self.d_ref) > 1e-12: raise ValueError("replay d_ref mismatch")
        for k in ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp_collected",
                  "failure_comp", "success_term", "reward_collected", "rho_collected", "lambda_collected",
                  "d_cum_ms", "n_service"): getattr(self, k)[:n] = rp[k]
        self.size = n; self.ptr = int(rp.get("ptr", 0))
        self.rho = float(rp.get("rho", self.rho)); self.lam = float(rp.get("lam", self.lam))
        self.rng.bit_generator.state = rp["rng"]

class K9ANStep:
    def __init__(self, n, replay):
        self.n = int(n); self.replay = replay; self.buf = deque()
    def add(self, s, m, a, delay_step_ms, r_latency, terminal_comp, failure_comp, success_term,
            terminal, s2, m2, reward, d_cum_ms, n_service, rho_collected=None, lambda_collected=None):
        rw = float(reward); rl = float(r_latency); tc = float(terminal_comp)
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError("K9-A nstep per-step reward != rl+tc")
        self.buf.append((s, m, a, float(delay_step_ms), rl, tc, float(failure_comp), bool(success_term), bool(terminal), s2, m2, rw, float(d_cum_ms), int(n_service)))
        if terminal:
            while self.buf:
                win = list(self.buf)
                delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
                first, last = win[0], win[-1]
                tc_last = float(last[5]); fc_last = float(last[6]) if not bool(last[7]) else 0.0
                succ = bool(last[7]); rw_sum = r_lat_sum + tc_last
                self.replay.add_transition(first[0], first[1], first[2], last[9], last[10], True,
                                           delay_sum, r_lat_sum, tc_last, fc_last, succ, rw_sum,
                                           last[12], last[13])
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]; first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
            self.replay.add_transition(first[0], first[1], first[2], last[9], last[10], False,
                                       delay_sum, r_lat_sum, 0.0, 0.0, False, r_lat_sum,
                                       last[12], last[13])
            self.buf.popleft()

class K9BNStep:
    def __init__(self, n, replay):
        self.n = int(n); self.replay = replay; self.buf = deque()
    def add(self, s, m, a, delay_step_ms, r_latency, terminal_comp_collected, failure_comp, success_term,
            terminal, s2, m2, reward_collected, d_cum_ms, n_service, rho_collected, lambda_collected):
        rw = float(reward_collected); rl = float(r_latency); tc = float(terminal_comp_collected)
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError("K9-B nstep per-step collected reward != rl+tc")
        self.buf.append((s, m, a, float(delay_step_ms), rl, tc, float(failure_comp), bool(success_term), bool(terminal),
                         s2, m2, rw, float(d_cum_ms), int(n_service), float(rho_collected), float(lambda_collected)))
        if terminal:
            while self.buf:
                win = list(self.buf); delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
                first, last = win[0], win[-1]
                tc_last = float(last[5]); fc_last = float(last[6]) if not bool(last[7]) else 0.0
                succ = bool(last[7]); rw_sum = r_lat_sum + tc_last
                self.replay.add_transition(first[0], first[1], first[2], last[9], last[10], True,
                                           delay_sum, r_lat_sum, tc_last, fc_last, succ, rw_sum,
                                           last[12], last[13], last[14], last[15])
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]; first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
            self.replay.add_transition(first[0], first[1], first[2], last[9], last[10], False,
                                       delay_sum, r_lat_sum, 0.0, 0.0, False, r_lat_sum,
                                       last[12], last[13], last[14], last[15])
            self.buf.popleft()

def next_state_has_feasible(meta):
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))

def buffer_add_transition(algo, s, m, a, delay_ms, r_latency, terminal_comp, failure_comp,
                          success_term, terminal, success, s2, m2, reward, d_cum_ms, n_service,
                          nstep=None, replay=None, rho_collected=None, lambda_collected=None):
    if algo == "dqn":
        if nstep is None: raise ValueError("DQN requires nstep")
        if replay.mode == "A":
            nstep.add(s, m, a, delay_ms, r_latency, terminal_comp, failure_comp, success_term,
                      terminal, s2, m2, reward, d_cum_ms, n_service)
        else:
            nstep.add(s, m, a, delay_ms, r_latency, terminal_comp, failure_comp, success_term,
                      terminal, s2, m2, reward, d_cum_ms, n_service, rho_collected, lambda_collected)
    elif algo in ("ddpg", "sac"):
        if replay is None: raise ValueError("offpolicy requires replay")
        replay.add_transition(s, m, a, s2, m2, terminal, delay_ms, r_latency, terminal_comp,
                              failure_comp, success_term, reward, d_cum_ms, n_service,
                              rho_collected=rho_collected, lambda_collected=lambda_collected)
    else:
        raise ValueError(f"K9 supports only dqn/ddpg/sac, got {algo}")

def run_episode_k9(env, reward, config_name, algo, s, meta, percept, agent_fn, next_state_fn,
                   on_transition=None, nstep=None, replay=None, rho_used=None, lambda_used=None):
    """One episode under K9 rules; returns detailed sums/stats and raw per-step transition info."""
    ep_r = 0.0; r_lat_sum = 0.0; st_sum = 0.0; fc_sum = 0.0; tc_sum = 0.0
    terminal_events = 0; terminal_comp_nonzero_events = 0
    regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False; no_feasible_events = 0
    per_step_latency_sum = 0.0; n_service_events = 0
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, st, fc, tc, c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; st_sum += st; fc_sum += fc; terminal_events += 1
            if tc > 0: terminal_comp_nonzero_events += 1
            d_step = max(new_d - d_before, 0.0); per_step_latency_sum += d_step
            if n_transitions == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            no_feasible_events += 1
            break
        lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
        if fm.any():
            mn = float(lat[fm].min()); mins.append(mn); regret.append(float(lat[a] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done_env, _ = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1: raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, st, fc, tc, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; st_sum += st; fc_sum += fc; tc_sum += tc
        if done_env:
            terminal_events += 1
            if tc > 0: terminal_comp_nonzero_events += 1
            success = bool(env.success); succ_term = 1 if success else 0
            s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, d_step, rl, tc, fc, succ_term, True, success,
                                  s2, m2, r, new_d, new_t, nstep=nstep, replay=replay,
                                  rho_collected=rho_used, lambda_collected=lambda_used)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on no-feasible None step")
            r2, rl2, st2, fc2, tc2, c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; st_sum += st2; fc_sum += fc2; tc_sum += tc2; terminal_events += 1
            if tc2 > 0: terminal_comp_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            success = bool(env.success); succ_term = 1 if success else 0
            r_trans = r + r2; rl_trans = rl + rl2; tc_trans = tc + tc2; fc_trans = fc + fc2
            s2_t = np.zeros_like(s); m2_t = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, d_step + d_step2, rl_trans, tc_trans, fc_trans,
                                  succ_term, True, success, s2_t, m2_t, r_trans, new_d2, n2,
                                  nstep=nstep, replay=replay, rho_collected=rho_used, lambda_collected=lambda_used)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True; no_feasible_events += 1
            if on_transition is not None: on_transition()
            break
        buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, d_step, rl, 0.0, 0.0, 0, False, False,
                              s2, meta2["feasible_mec_mask"], r, new_d, new_t,
                              nstep=nstep, replay=replay, rho_collected=rho_used, lambda_collected=lambda_used)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "success_terminal_reward_sum": float(st_sum),
            "failure_terminal_compensation_sum": float(fc_sum), "terminal_compensation_sum": float(tc_sum),
            "terminal_events": int(terminal_events), "terminal_comp_nonzero_events": int(terminal_comp_nonzero_events),
            "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
            "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
            "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
            "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
            "no_feasible_after_action": bool(no_feasible_after_action), "no_feasible_events": int(no_feasible_events)}
