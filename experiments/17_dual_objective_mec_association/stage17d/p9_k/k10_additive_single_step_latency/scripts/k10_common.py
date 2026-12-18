#!/usr/bin/env python3
"""K10 core: additive single-step service latency rewards (K10-A fixed denominator,
K10-B moderated historical-SR denominator), raw reward replay and n-step buffer.

Definitions per task i:
  S_i in {0,1}; T_i = effective MEC service count (completed_inference_count);
  D_i = cumulative collaborative end-edge service latency (ms);
  L_i = D_i / T_i (ms); D_ref = 400 ms; c_i = D_i / (T_i * B_i).

K10-A (alpha=0.1, beta=0.9, lambda_hist=0):
  B_i = 400; G_i = 0.1*S_i + 0.9*(1 - L_i/400) for T_i>0; G_i=0 for T_i=0 failure.
  Step: r_latency,t = -0.9*(c_t-c_{t-1}); nonterminal +0; terminal(T>0) +0.9+0.1*S_i.
K10-B (alpha=0.1, beta=0.9, lambda_hist=0.5):
  H_raw = (sum(last<=100 previous success flags)+10)/(n+20); H_i=clip(H_raw,0.2,1.0);
  H_eff = 0.5+0.5*H_i; B_i = 400*H_eff = 200*(1+H_i) fixed during episode.
  G_i = 0.1*S_i + 0.9*(1 - L_i/B_i) for T_i>0; G_i=0 for T_i=0 failure.
  Step: r_latency,t = -0.9*(c_t-c_{t-1}); terminal(T>0) +0.9+0.1*S_i; T=0 terminal 0.
No success gating, no failure refund, no clipping; history SR window is independent per run.
"""
from __future__ import annotations
import math, sys
from collections import deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10_ROOT = HERE.parent; P9K = K10_ROOT.parent; REPO = K10_ROOT.parents[4]
for p in [HERE, P9K / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))

D_REF_MS = 400.0
K10_ALPHA = 0.1
K10_BETA = 0.9
HIST_WINDOW = 100; HIST_PRIOR_MEAN = 0.5; HIST_PRIOR_WEIGHT = 20.0
HIST_CLIP_MIN = 0.2; HIST_CLIP_MAX = 1.0
CONFIGS = {
    "K10-A": {"name": "K10-A-Fixed-Additive-Single-Step-Latency", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0, "d_ref_ms": 400.0},
    "K10-B": {"name": "K10-B-Moderated-Historical-SR-Additive-Single-Step-Latency", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.5, "d_ref_ms": 400.0},
}
CONFIG_NAME_LIST = ["K10-A", "K10-B"]

def k10_history_effective(h_clipped, lambda_hist):
    return float((1.0 - float(lambda_hist)) + float(lambda_hist) * float(h_clipped))

def k10_denominator_ms(h_clipped, lambda_hist, d_ref=D_REF_MS):
    if abs(float(lambda_hist)) < 1e-15: return float(d_ref)
    return float(d_ref * k10_history_effective(h_clipped, lambda_hist))

def sr_estimate(hist):
    """Beta-smoothed historical SR from previously completed tasks only."""
    n = len(hist)
    raw = (float(sum(hist)) + HIST_PRIOR_MEAN * HIST_PRIOR_WEIGHT) / (n + HIST_PRIOR_WEIGHT)
    clipped = float(np.clip(raw, HIST_CLIP_MIN, HIST_CLIP_MAX))
    return raw, clipped, n

def ref_k10a(success, d_ms, n_service):
    """Unified fixed-denominator reference R_ref_A = 0.1*S+0.9*(1-L/400), T>0 else 0
    (applies to both success and T>0 failure tasks; T=0 failure -> 0)."""
    T = int(n_service)
    if T <= 0: return 0.0
    L = float(d_ms) / T
    S = 1.0 if success else 0.0
    return K10_ALPHA * S + K10_BETA * (1.0 - L / D_REF_MS)

def ref_k9a(success, d_ms, n_service):
    """K9-A original reference R_ref_9A = S*(0.3+0.7*(1-L/400)), T>0 else 0."""
    T = int(n_service)
    if not success or T <= 0: return 0.0
    L = float(d_ms) / T
    return 1.0 * (0.3 + 0.7 * (1.0 - L / D_REF_MS))

def ref_k9c(success, d_ms, n_service):
    """K9-C original reference R_ref_9C = S*(1-L/400), T>0 else 0."""
    T = int(n_service)
    if not success or T <= 0: return 0.0
    L = float(d_ms) / T
    return 1.0 * (1.0 - L / D_REF_MS)

class K10Reward:
    def __init__(self, config_name="K10-A", alpha=K10_ALPHA, beta=K10_BETA,
                 lambda_hist=None, d_ref=D_REF_MS, window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT):
        if config_name not in CONFIGS: raise ValueError(f"unknown K10 config {config_name}")
        c = CONFIGS[config_name]
        expected_lambda = c["lambda_hist"]
        if lambda_hist is None: lambda_hist = expected_lambda
        if abs(float(alpha) - c["alpha"]) > 1e-12 or abs(float(beta) - c["beta"]) > 1e-12:
            raise ValueError(f"{config_name} requires alpha=0.1 beta=0.9")
        if abs(float(lambda_hist) - expected_lambda) > 1e-12:
            raise ValueError(f"{config_name} requires lambda_hist={expected_lambda}")
        if abs(float(d_ref) - D_REF_MS) > 1e-12: raise ValueError("K10 requires d_ref=400 ms")
        self.config_name = config_name; self.alpha = float(alpha); self.beta = float(beta)
        self.lambda_hist = float(lambda_hist); self.d_ref = float(d_ref)
        self.window = int(window); self.prior = float(prior)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5; self.sr_est = 0.5
        self.history_sr_raw = 0.5; self.history_sr_clipped = 0.5
        self.history_sr_effective = 1.0 if self.lambda_hist == 0 else 0.5 + 0.5 * 0.5
        self.B_i = float(self.d_ref); self.latency_denominator_ms = float(self.d_ref)
        self.history_len = 0
        self.reset_episode_state()
    def reset_episode_state(self):
        self.d_prev = 0.0; self.t_prev = 0; self.c_prev = 0.0; self.done_seen = False
    def begin_episode(self):
        raw, clipped, n = sr_estimate(self.hist)
        self.sr_base = float(raw)   # kept identical to K9-A state feature (unclipped H_raw)
        self.sr_est = float(clipped)
        self.history_sr_raw = float(raw); self.history_sr_clipped = float(clipped)
        self.history_sr_effective = float((1.0 - self.lambda_hist) + self.lambda_hist * clipped)
        if self.lambda_hist == 0.0:
            self.B_i = float(self.d_ref)  # fixed 400 ms
        else:
            self.B_i = float(self.d_ref * self.history_sr_effective)  # 400*(0.5+0.5*H) = 200*(1+H)
        self.latency_denominator_ms = float(self.B_i)
        self.history_len = int(n)
        self.reset_episode_state()
        return self.sr_base
    def end_episode(self, success):
        self.hist.append(1 if success else 0)
    def step(self, cum_latency, n_service, done, success):
        D = float(cum_latency); T = int(n_service); done_b = bool(done); succ = bool(success)
        if self.done_seen: raise ValueError("reward.step called after terminal; terminal already settled")
        if not math.isfinite(D): raise ValueError("non-finite cumulative latency")
        if T < self.t_prev: raise ValueError(f"effective service count decreased {self.t_prev}->{T}")
        if D < self.d_prev - 1e-7: raise ValueError(f"cumulative latency decreased {self.d_prev}->{D}")
        if T == self.t_prev and D > self.d_prev + 1e-6:
            raise ValueError("latency increased without effective service step")
        if T > self.t_prev + 1:
            raise ValueError(f"effective service count jumped {self.t_prev}->{T}")
        if done_b and succ and T <= 0:
            raise ValueError("success task with T=0 is invalid")
        D = max(D, self.d_prev)
        if done_b and T == 0:
            # zero-service failure: strictly 0 reward, no 0.9 terminal reward, no division
            self.d_prev = D; self.t_prev = T; self.c_prev = 0.0; self.done_seen = True
            return 0.0, 0.0, 0.0, 0.0
        c_new = (D / (T * self.B_i)) if T > 0 else 0.0
        r_lat = -self.beta * (c_new - self.c_prev)
        term = (self.beta + self.alpha * (1.0 if succ else 0.0)) if (done_b and T > 0) else 0.0
        r = r_lat + term
        self.d_prev = D; self.t_prev = T; self.c_prev = c_new
        if done_b: self.done_seen = True
        return r, r_lat, term, c_new
    def components(self, d_total, n_service, success):
        D = float(d_total); T = int(n_service); S = 1.0 if success else 0.0
        if T > 0:
            c = D / (T * self.B_i)
            L = D / T
            training = self.alpha * S + self.beta * (1.0 - c)
            success_comp = self.alpha * S
            latency_comp = self.beta * (1.0 - c)
            terminal_comp = self.beta + self.alpha * S
            step_lat_sum = -self.beta * c
            ref_A = K10_ALPHA * S + K10_BETA * (1.0 - L / D_REF_MS)
            ref_9A = ref_k9a(success, D, T)
            ref_9C = ref_k9c(success, D, T)
        else:
            c = 0.0; L = None; training = 0.0; success_comp = 0.0; latency_comp = 0.0
            terminal_comp = 0.0; step_lat_sum = 0.0; ref_A = 0.0; ref_9A = 0.0; ref_9C = 0.0
        return {
            "c_T": float(c), "L_T_ms": L, "training_reward": float(training),
            "formula_episode_reward": float(training),
            "success_reward_component": float(success_comp),
            "latency_reward_component": float(latency_comp),
            "terminal_reward_component": float(terminal_comp),
            "step_latency_feedback_sum": float(step_lat_sum),
            "r_ref_A": float(ref_A), "r_ref_9A": float(ref_9A), "r_ref_9C": float(ref_9C),
            "k10_reference_reward": float(ref_A),
            "history_sr_raw": float(self.history_sr_raw), "history_sr_clipped": float(self.history_sr_clipped),
            "history_sr_effective": float(self.history_sr_effective),
            "latency_denominator_ms": float(self.B_i),
            "alpha": float(self.alpha), "beta": float(self.beta), "lambda_hist": float(self.lambda_hist),
        }

def _c_of(d_ms, n_service, denom):
    T = int(n_service)
    return (float(d_ms) / (T * float(denom))) if T > 0 else 0.0

class K10Replay:
    """Replay buffer storing the actual episode/transition reward used for training."""
    def __init__(self, state_dim, n_act, cap, seed, alpha=K10_ALPHA, beta=K10_BETA,
                 d_ref=D_REF_MS, lambda_hist=0.0):
        self.state_dim = int(state_dim); self.n_act = int(n_act); self.cap = int(cap)
        self.alpha = float(alpha); self.beta = float(beta); self.d_ref = float(d_ref)
        self.lambda_hist = float(lambda_hist)
        if abs(self.alpha - K10_ALPHA) > 1e-12 or abs(self.beta - K10_BETA) > 1e-12:
            raise ValueError("K10 replay requires alpha=0.1 beta=0.9")
        if abs(self.d_ref - D_REF_MS) > 1e-12: raise ValueError("K10 replay requires d_ref=400")
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros((cap, state_dim), np.float32); self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64); self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32); self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64); self.r_latency = np.zeros(cap, np.float64)
        self.terminal_comp = np.zeros(cap, np.float64); self.success_term = np.zeros(cap, np.float32)
        self.reward = np.zeros(cap, np.float64); self.d_cum_ms = np.zeros(cap, np.float64)
        self.n_service = np.zeros(cap, np.int64); self.denominator = np.zeros(cap, np.float64)
        self.size = 0; self.ptr = 0
    def __len__(self): return self.size
    def add_transition(self, s, m, a, s2, m2, done, delay_ms, r_latency, terminal_comp,
                       success_term, reward, d_cum_ms, n_service, denominator=None):
        dm = float(delay_ms); rl = float(r_latency); tc = float(terminal_comp); rw = float(reward)
        done_b = bool(done); succ = bool(success_term) and done_b; T = int(n_service)
        if not all(math.isfinite(x) for x in (dm, rl, tc, rw)): raise ValueError("non-finite K10 replay fields")
        if dm < 0: raise ValueError("negative delay_ms")
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError(f"K10 collected reward != rl+tc: {rw} vs {rl+tc}")
        if not done_b:
            if tc != 0.0 or succ: raise ValueError("K10 nonterminal transition has terminal fields")
        else:
            if T <= 0 and succ: raise ValueError("K10 success terminal with T=0")
            if T > 0:
                exp_tc = self.beta + self.alpha * (1.0 if succ else 0.0)
            else:
                exp_tc = 0.0
            if abs(tc - exp_tc) > 1e-7:
                raise ValueError(f"K10 terminal comp {tc} != expected {exp_tc} (T={T}, succ={succ})")
        i = self.ptr
        self.s[i] = s; self.m[i] = m; self.a[i] = int(a); self.s2[i] = s2; self.m2[i] = m2
        self.d[i] = 1.0 if done_b else 0.0; self.delay_ms[i] = dm; self.r_latency[i] = rl
        self.terminal_comp[i] = tc; self.success_term[i] = 1.0 if succ else 0.0
        self.reward[i] = rw; self.d_cum_ms[i] = float(d_cum_ms); self.n_service[i] = T
        self.denominator[i] = float(denominator) if denominator is not None else self.d_ref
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
        if n == 0: return {"size": 0, "max_abs_reward_identity_diff": 0.0, "nonterminal_terminal_bad": 0,
                           "bad_terminal_comp": 0, "finite": True, "pass": True}
        rl = self.r_latency[:n]; tc = self.terminal_comp[:n]; rw = self.reward[:n]
        d = self.d[:n]; st = self.success_term[:n]; T = self.n_service[:n]
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm_bad = int(np.sum((d < 0.5) & (tc != 0)))
        succ_m = (d > 0.5) & (st > 0.5); fail_m = (d > 0.5) & (st < 0.5)
        exp_tc = np.zeros(n, np.float64)
        exp_tc[d > 0.5] = self.beta
        exp_tc[succ_m] = self.beta + self.alpha
        exp_tc[(d > 0.5) & (T <= 0)] = 0.0
        bad_tc = int(np.sum(np.abs(tc[d > 0.5] - exp_tc[d > 0.5]) > 1e-7)) if np.any(d > 0.5) else 0
        bad_zero = int(np.sum((T <= 0) & (st > 0.5))) + int(np.sum((T <= 0) & (d > 0.5) & (np.abs(rw) > 1e-9)))
        fin = bool(np.all(np.isfinite(rw)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)))
        ok = bool(max_id <= 1e-6 and nonterm_bad == 0 and bad_tc == 0 and bad_zero == 0 and fin)
        return {"size": n, "max_abs_reward_identity_diff": max_id,
                "nonterminal_terminal_bad": nonterm_bad, "bad_terminal_comp": bad_tc,
                "bad_zero_service_rows": bad_zero, "finite": fin, "pass": ok}
    def state_dict(self):
        keys = ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp",
                "success_term", "reward", "d_cum_ms", "n_service", "denominator")
        return {**{k: getattr(self, k)[:self.size].copy() for k in keys},
                "size": self.size, "ptr": self.ptr, "d_ref": self.d_ref,
                "alpha": self.alpha, "beta": self.beta, "lambda_hist": self.lambda_hist,
                "rng": self.rng.bit_generator.state}
    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap: raise ValueError("replay checkpoint larger than cap")
        if abs(float(rp.get("d_ref", self.d_ref)) - self.d_ref) > 1e-12: raise ValueError("replay d_ref mismatch")
        if abs(float(rp.get("alpha", self.alpha)) - self.alpha) > 1e-12 or abs(float(rp.get("beta", self.beta)) - self.beta) > 1e-12:
            raise ValueError("replay alpha/beta mismatch")
        if "lambda_hist" in rp and abs(float(rp["lambda_hist"]) - self.lambda_hist) > 1e-12:
            raise ValueError("replay lambda_hist mismatch")
        for k in ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp",
                  "success_term", "reward", "d_cum_ms", "n_service", "denominator"):
            getattr(self, k)[:n] = rp[k]
        self.size = n; self.ptr = int(rp.get("ptr", 0)); self.rng.bit_generator.state = rp["rng"]

class K10NStep:
    """DQN n-step raw suffix buffer; terminal transition always included in all emitted suffixes."""
    def __init__(self, n, replay):
        self.n = int(n); self.replay = replay; self.buf = deque()
    def add(self, s, m, a, delay_step_ms, r_latency, terminal_comp, success_term,
            terminal, s2, m2, reward, d_cum_ms, n_service):
        rw = float(reward); rl = float(r_latency); tc = float(terminal_comp)
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError("K10 nstep per-step reward != rl+tc")
        self.buf.append((s, m, a, float(delay_step_ms), rl, tc, bool(success_term), bool(terminal),
                         s2, m2, rw, float(d_cum_ms), int(n_service)))
        if terminal:
            while self.buf:
                win = list(self.buf)
                delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
                first, last = win[0], win[-1]
                tc_last = float(last[5]); succ = bool(last[6]); rw_sum = r_lat_sum + tc_last
                self.replay.add_transition(first[0], first[1], first[2], last[8], last[9], True,
                                           delay_sum, r_lat_sum, tc_last, succ, rw_sum,
                                           last[11], last[12])
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]; first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
            self.replay.add_transition(first[0], first[1], first[2], last[8], last[9], False,
                                       delay_sum, r_lat_sum, 0.0, False, r_lat_sum,
                                       last[11], last[12])
            self.buf.popleft()

def next_state_has_feasible(meta):
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))

def buffer_add_transition_k10(algo, s, m, a, delay_ms, r_latency, terminal_comp, success_term,
                              terminal, s2, m2, reward, d_cum_ms, n_service, denominator,
                              nstep=None, replay=None):
    if algo == "dqn":
        if nstep is None: raise ValueError("DQN requires nstep")
        nstep.add(s, m, a, delay_ms, r_latency, terminal_comp, success_term, terminal,
                  s2, m2, reward, d_cum_ms, n_service)
    elif algo in ("ddpg", "sac"):
        if replay is None: raise ValueError("offpolicy requires replay")
        replay.add_transition(s, m, a, s2, m2, terminal, delay_ms, r_latency, terminal_comp,
                              success_term, reward, d_cum_ms, n_service, denominator=denominator)
    else:
        raise ValueError(f"K10 supports only dqn/ddpg/sac, got {algo}")

def run_episode_k10(env, reward, algo, s, meta, percept, agent_fn, next_state_fn,
                    on_transition=None, nstep=None, replay=None):
    """One episode under K10 rules; returns sums/stats; no fabricated service on None steps."""
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; term_nonzero_events = 0
    regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False; no_feasible_events = 0
    per_step_latency_sum = 0.0; n_service_events = 0
    denom = float(reward.latency_denominator_ms)
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, term, c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if term > 0: term_nonzero_events += 1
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
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            if term > 0: term_nonzero_events += 1
            success = bool(env.success); succ_term = 1 if success else 0
            s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32)
            buffer_add_transition_k10(algo, s, meta["feasible_mec_mask"], a, d_step, rl, term,
                                      succ_term, True, s2, m2, r, new_d, new_t, denom,
                                      nstep=nstep, replay=replay)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on no-feasible None step")
            r2, rl2, term2, c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            if term2 > 0: term_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            success = bool(env.success); succ_term = 1 if success else 0
            r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2
            s2_t = np.zeros_like(s); m2_t = np.zeros(10, np.float32)
            buffer_add_transition_k10(algo, s, meta["feasible_mec_mask"], a, d_step + d_step2,
                                      rl_trans, term_trans, succ_term, True, s2_t, m2_t,
                                      r_trans, new_d2, n2, denom, nstep=nstep, replay=replay)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True; no_feasible_events += 1
            if on_transition is not None: on_transition()
            break
        buffer_add_transition_k10(algo, s, meta["feasible_mec_mask"], a, d_step, rl, 0.0, 0,
                                  False, s2, meta2["feasible_mec_mask"], r, new_d, new_t, denom,
                                  nstep=nstep, replay=replay)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "terminal_reward_sum": float(term_sum),
            "terminal_events": int(terminal_events), "terminal_nonzero_events": int(term_nonzero_events),
            "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
            "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
            "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
            "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
            "no_feasible_after_action": bool(no_feasible_after_action),
            "no_feasible_events": int(no_feasible_events)}
