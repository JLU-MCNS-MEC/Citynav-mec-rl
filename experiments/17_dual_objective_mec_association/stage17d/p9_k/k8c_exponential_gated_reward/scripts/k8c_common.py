#!/usr/bin/env python3
"""K8-C core: Exponential success-gated reward G_i = S_i*[alpha + beta*exp(-D_i/D_ref)].

alpha+beta=1, D_ref=10000 ms. Failure complete reward strictly 0.
Step-equivalent (gamma=1):
  r_latency,t = beta*[exp(-C_t/D_ref) - exp(-C_{t-1}/D_ref)] <= 0
  success terminal: +1 once
  failure terminal: +beta*[1 - exp(-D_i/D_ref)] once (compensates latency penalties)
Task identities:
  success: sum = alpha + beta*exp(-D/D_ref) = 1 + beta*(exp(-D/D_ref)-1)
  failure: sum = beta*(exp(-D/D_ref)-1) + beta*(1-exp(-D/D_ref)) = 0
No dynamic eta, no historical-SR denominator, no Lagrangian, no extra auxiliary reward.
"""
from __future__ import annotations
import math, sys
from collections import deque
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
K8C_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K8C_ROOT.parents[4]
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
if str(P9K / "scripts") not in sys.path: sys.path.insert(0, str(P9K / "scripts"))
for extra in [K8C_ROOT, REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(extra) not in sys.path: sys.path.insert(0, str(extra))
D_REF_MS = 10000.0
D_UPPER_K8B = 80000.0
WEIGHTS = {"K8-C1": (0.3, 0.7), "K8-C2": (0.2, 0.8)}

def ref_c1(success, d_ms):
    return (0.3 + 0.7 * math.exp(-float(d_ms) / D_REF_MS)) if success else 0.0
def ref_c2(success, d_ms):
    return (0.2 + 0.8 * math.exp(-float(d_ms) / D_REF_MS)) if success else 0.0
def ref_k8b(success, d_ms):
    return (1.0 - float(d_ms) / D_UPPER_K8B) if success else 0.0

class K8CReward:
    name = "K8-C"
    def __init__(self, alpha, beta, d_ref=D_REF_MS, window=100, prior=20.0):
        self.alpha = float(alpha); self.beta = float(beta); self.d_ref = float(d_ref)
        if not (math.isfinite(self.alpha) and math.isfinite(self.beta) and math.isfinite(self.d_ref)):
            raise ValueError("non-finite reward parameters")
        if abs(self.alpha + self.beta - 1.0) > 1e-12:
            raise ValueError(f"alpha+beta must equal 1: {alpha}+{beta}")
        if self.d_ref <= 0: raise ValueError("d_ref must be positive")
        self.window = int(window); self.prior = float(prior)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5; self.sr_est = 0.5; self.d_prev = 0.0

    def begin_episode(self):
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior) / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def components(self, d_total, success):
        d = float(d_total); s = 1.0 if success else 0.0
        expu = math.exp(-d / self.d_ref)
        sr_sub = self.alpha * s
        exp_sub = self.beta * s * expu
        actual = sr_sub + exp_sub
        step_lat = self.beta * (expu - 1.0)
        sterm = 1.0 if success else 0.0
        fcomp = 0.0 if success else self.beta * (1.0 - expu)
        return {
            "actual_reward": float(actual), "sr_subreward": float(sr_sub),
            "exponential_delay_subreward": float(exp_sub),
            "exponential_utility": float(expu),
            "step_latency_feedback_sum": float(step_lat),
            "success_terminal_reward": float(sterm),
            "failure_terminal_compensation": float(fcomp),
            "terminal_compensation": float(sterm + fcomp),
            "episode_return": float(actual),
            "reward_identity_expected": float(actual),
            "step_terminal_identity_diff": float((step_lat + sterm + fcomp) - actual),
        }

    def step(self, d_cum, done, success):
        d = float(d_cum)
        if not math.isfinite(d): raise ValueError(f"non-finite cumulative latency {d}")
        if d < self.d_prev - 1e-7:
            raise ValueError(f"cumulative latency decreased: {self.d_prev} -> {d}")
        d = max(d, self.d_prev)
        exp_cur = math.exp(-d / self.d_ref)
        exp_prev = math.exp(-self.d_prev / self.d_ref)
        r_lat = self.beta * (exp_cur - exp_prev)
        if r_lat > 1e-12: raise ValueError(f"latency reward positive: {r_lat}")
        r_lat = min(r_lat, 0.0)
        self.d_prev = d
        sterm = 0.0; fcomp = 0.0
        if done:
            if success: sterm = 1.0
            else: fcomp = self.beta * (1.0 - exp_cur)
        tcomp = sterm + fcomp
        return r_lat + tcomp, r_lat, sterm, fcomp, tcomp

class K8CReplay:
    """Fixed exponential reward replay. Stores s,m,a,s2,m2,done,delay_ms,
    r_latency, terminal_comp, success_term, reward, d_cum_ms."""
    def __init__(self, state_dim, n_act, cap, seed, alpha, beta, d_ref=D_REF_MS):
        self.state_dim = int(state_dim); self.n_act = int(n_act); self.cap = int(cap)
        self.alpha = float(alpha); self.beta = float(beta); self.d_ref = float(d_ref)
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros((cap, state_dim), np.float32); self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64); self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32); self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64); self.r_latency = np.zeros(cap, np.float64)
        self.terminal_comp = np.zeros(cap, np.float64); self.success_term = np.zeros(cap, np.float32)
        self.reward = np.zeros(cap, np.float64); self.d_cum_ms = np.zeros(cap, np.float64)
        self.size = 0; self.ptr = 0
    def __len__(self): return self.size
    def add_transition(self, s, m, a, s2, m2, done, delay_ms, r_latency,
                       terminal_comp, success, reward, d_cum_ms=None):
        dm = float(delay_ms); rl = float(r_latency); tc = float(terminal_comp)
        rw = float(reward); done_b = bool(done); succ_b = bool(success)
        if not math.isfinite(dm) or dm < 0.0: raise ValueError(f"bad delay_ms {delay_ms}")
        if not (math.isfinite(rl) and math.isfinite(tc) and math.isfinite(rw)):
            raise ValueError("non-finite reward components")
        if rl > 1e-9: raise ValueError(f"r_latency must be nonpositive, got {rl}")
        if abs(rw - (rl + tc)) > 1e-8:
            raise ValueError(f"reward != r_latency+terminal_comp: {rw} vs {rl+tc}")
        if not done_b:
            if tc != 0.0 or succ_b: raise ValueError("nonterminal transition cannot have terminal comp/success")
        else:
            if succ_b:
                if abs(tc - 1.0) > 1e-9: raise ValueError(f"success terminal comp must be 1, got {tc}")
            else:
                if tc < -1e-12: raise ValueError("negative failure terminal comp")
                if d_cum_ms is not None:
                    expect = self.beta * (1.0 - math.exp(-float(d_cum_ms) / self.d_ref))
                    if abs(tc - expect) > 1e-7:
                        raise ValueError(f"failure terminal comp {tc} != beta*(1-exp(-D/dref)) {expect}")
        i = self.ptr
        self.s[i] = s; self.m[i] = m; self.a[i] = int(a); self.s2[i] = s2; self.m2[i] = m2
        self.d[i] = 1.0 if done_b else 0.0; self.delay_ms[i] = dm; self.r_latency[i] = rl
        self.terminal_comp[i] = tc; self.success_term[i] = 1.0 if (done_b and succ_b) else 0.0
        self.reward[i] = rw; self.d_cum_ms[i] = float(d_cum_ms) if d_cum_ms is not None else 0.0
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
        if n == 0:
            return {"size": 0, "max_abs_reward_identity_diff": 0.0, "nonterminal_comp_nonzero": 0,
                    "nonterminal_success_nonzero": 0, "bad_done_values": 0, "bad_success_values": 0,
                    "bad_failure_comp_vs_exp": 0, "bad_success_comp": 0, "positive_r_latency": 0,
                    "finite": True, "pass": True}
        rl = self.r_latency[:n]; tc = self.terminal_comp[:n]; rw = self.reward[:n]
        d = self.d[:n]; st = self.success_term[:n]; dcum = self.d_cum_ms[:n]; dm = self.delay_ms[:n]
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm_tc = int(np.sum((d < 0.5) & (tc != 0))); nonterm_succ = int(np.sum((d < 0.5) & (st != 0)))
        bad_done = int(np.sum(~np.isin(d, [0.0, 1.0]))); bad_succ = int(np.sum(~np.isin(st, [0.0, 1.0])))
        fail_mask = (d > 0.5) & (st < 0.5); succ_mask = (d > 0.5) & (st > 0.5)
        expect_fail = self.beta * (1.0 - np.exp(-dcum[fail_mask] / self.d_ref))
        bad_fail = int(np.sum(np.abs(tc[fail_mask] - expect_fail) > 1e-6)) if fail_mask.any() else 0
        bad_succ = int(np.sum(np.abs(tc[succ_mask] - 1.0) > 1e-7)) if succ_mask.any() else 0
        pos_r = int(np.sum(rl > 1e-9)); bad_delay = int(np.sum(~np.isfinite(dm) | (dm < 0)))
        finite = bool(np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)) and np.all(np.isfinite(rw)) and np.all(np.isfinite(dcum)))
        ok = bool(max_id <= 1e-6 and nonterm_tc == 0 and nonterm_succ == 0 and bad_done == 0 and bad_succ == 0
                  and bad_fail == 0 and bad_succ == 0 and pos_r == 0 and bad_delay == 0 and finite)
        return {"size": n, "max_abs_reward_identity_diff": max_id, "nonterminal_comp_nonzero": nonterm_tc,
                "nonterminal_success_nonzero": nonterm_succ, "bad_done_values": bad_done,
                "bad_success_values": bad_succ, "bad_failure_comp_vs_exp": bad_fail,
                "bad_success_comp": bad_succ, "positive_r_latency": pos_r, "finite": finite, "pass": ok}
    def state_dict(self):
        return {"s": self.s[:self.size].copy(), "m": self.m[:self.size].copy(), "a": self.a[:self.size].copy(),
                "s2": self.s2[:self.size].copy(), "m2": self.m2[:self.size].copy(), "d": self.d[:self.size].copy(),
                "delay_ms": self.delay_ms[:self.size].copy(), "r_latency": self.r_latency[:self.size].copy(),
                "terminal_comp": self.terminal_comp[:self.size].copy(), "success_term": self.success_term[:self.size].copy(),
                "reward": self.reward[:self.size].copy(), "d_cum_ms": self.d_cum_ms[:self.size].copy(),
                "size": self.size, "ptr": self.ptr, "alpha": self.alpha, "beta": self.beta, "d_ref": self.d_ref,
                "rng": self.rng.bit_generator.state}
    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap: raise ValueError("replay checkpoint larger than cap")
        if abs(float(rp.get("alpha", self.alpha)) - self.alpha) > 1e-12 or abs(float(rp.get("beta", self.beta)) - self.beta) > 1e-12:
            raise ValueError("replay reward weight mismatch")
        for k in ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency", "terminal_comp", "success_term", "reward", "d_cum_ms"):
            getattr(self, k)[:n] = rp[k]
        self.size = n; self.ptr = int(rp.get("ptr", 0)); self.d_ref = float(rp.get("d_ref", self.d_ref))
        self.rng.bit_generator.state = rp["rng"]

class K8CNStep:
    def __init__(self, n, replay): self.n = int(n); self.replay = replay; self.buf = deque()
    def add(self, s, m, a, d_step, r_lat, terminal_comp, terminal, success, s2, m2, reward, d_cum_ms=None):
        r = float(reward); rl = float(r_lat); tc = float(terminal_comp)
        if abs(r - (rl + tc)) > 1e-8: raise ValueError("nstep per-step reward != r_lat+terminal_comp")
        self.buf.append((s, m, a, float(d_step), rl, tc, bool(terminal), bool(success), s2, m2, r, d_cum_ms))
        if terminal:
            while self.buf:
                delay_sum = sum(x[3] for x in self.buf); r_lat_sum = sum(x[4] for x in self.buf)
                first, last = self.buf[0], self.buf[-1]
                tc_last = float(last[5]) if terminal else 0.0
                succ = bool(last[7]) if terminal else False
                reward_sum = r_lat_sum + tc_last
                self.replay.add_transition(first[0], first[1], first[2], last[8], last[9], 1.0,
                                           delay_sum, r_lat_sum, tc_last, succ, reward_sum,
                                           d_cum_ms=(last[11] if last[11] is not None else 0.0))
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]; first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win); r_lat_sum = sum(x[4] for x in win)
            self.replay.add_transition(first[0], first[1], first[2], last[8], last[9], 0.0,
                                       delay_sum, r_lat_sum, 0.0, False, r_lat_sum, d_cum_ms=0.0)
            self.buf.popleft()
    def flush(self, terminal=False):
        while self.buf:
            delay_sum = sum(x[3] for x in self.buf); r_lat_sum = sum(x[4] for x in self.buf)
            first, last = self.buf[0], self.buf[-1]
            tc_last = float(last[5]) if terminal else 0.0
            succ = bool(last[7]) if terminal else False
            reward_sum = r_lat_sum + tc_last
            self.replay.add_transition(first[0], first[1], first[2], last[8], last[9],
                                       1.0 if terminal else 0.0, delay_sum, r_lat_sum, tc_last,
                                       succ, reward_sum, d_cum_ms=(last[11] if last[11] is not None else 0.0))
            self.buf.popleft()

class K8CPpoBuffer:
    """On-policy PPO rollout buffer for fixed K8-C reward; raw components stored
    for audit; rows property returns the tuple format expected by ppo_update_p9."""
    def __init__(self, alpha, beta, d_ref=D_REF_MS):
        self.alpha = float(alpha); self.beta = float(beta); self.d_ref = float(d_ref)
        self.rows_raw = []
    def __len__(self): return len(self.rows_raw)
    def clear(self): self.rows_raw = []
    def add(self, s, m, a, delay_ms, r_latency, terminal_comp, done, success,
            reward, logp, val, s2, m2, d_cum_ms=None):
        rl = float(r_latency); tc = float(terminal_comp); rw = float(reward); dm = float(delay_ms)
        if not (math.isfinite(rw) and math.isfinite(rl) and math.isfinite(tc) and math.isfinite(dm)):
            raise ValueError("non-finite PPO row")
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError("PPO row reward != r_lat+comp")
        if rl > 1e-9: raise ValueError("PPO row r_latency positive")
        if not done and (tc != 0.0 or success): raise ValueError("PPO nonterminal comp/success")
        if done and success and abs(tc - 1.0) > 1e-9: raise ValueError("PPO success comp must be 1")
        if done and not success and d_cum_ms is not None:
            expect = self.beta * (1.0 - math.exp(-float(d_cum_ms) / self.d_ref))
            if abs(tc - expect) > 1e-7: raise ValueError("PPO failure comp mismatch")
        self.rows_raw.append({"s": np.asarray(s, np.float32).copy(), "m": np.asarray(m, np.float32).copy(),
                              "a": int(a), "reward": rw, "terminal": bool(done),
                              "success": bool(done and success), "r_latency": rl,
                              "terminal_comp": tc, "delay_ms": dm, "d_cum_ms": float(d_cum_ms) if d_cum_ms is not None else 0.0,
                              "logp": float(logp), "val": float(val),
                              "s2": np.asarray(s2, np.float32).copy(), "m2": np.asarray(m2, np.float32).copy()})
    @property
    def rows(self):
        return [(d["s"], d["m"], d["a"], float(d["reward"]), bool(d["terminal"]), False,
                 float(d["logp"]), float(d["val"]), d["s2"], d["m2"]) for d in self.rows_raw]
    def state_dict(self):
        return {"alpha": self.alpha, "beta": self.beta, "d_ref": self.d_ref,
                "rows_raw": [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()} for d in self.rows_raw]}
    def load_state_dict(self, sd):
        if abs(float(sd.get("alpha", self.alpha)) - self.alpha) > 1e-12 or abs(float(sd.get("beta", self.beta)) - self.beta) > 1e-12:
            raise ValueError("PPO buffer weight mismatch")
        self.d_ref = float(sd.get("d_ref", self.d_ref)); self.rows_raw = []
        for d in sd.get("rows_raw", []):
            q = {k: (np.asarray(v, np.float32).copy() if k in ("s", "m", "s2", "m2") else v) for k, v in d.items()}
            self.rows_raw.append(q)
    def audit(self):
        n = len(self.rows_raw)
        if n == 0: return {"n": 0, "pass": True, "max_abs_reward_identity_diff": 0.0, "bad_failure_comp_vs_exp": 0, "nonterminal_comp_nonzero": 0, "positive_r_latency": 0, "finite": True}
        rw = np.asarray([d["reward"] for d in self.rows_raw]); rl = np.asarray([d["r_latency"] for d in self.rows_raw])
        tc = np.asarray([d["terminal_comp"] for d in self.rows_raw]); done = np.asarray([1.0 if d["terminal"] else 0.0 for d in self.rows_raw])
        succ = np.asarray([1.0 if d["success"] else 0.0 for d in self.rows_raw]); dc = np.asarray([d["d_cum_ms"] for d in self.rows_raw])
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm = done < 0.5; nonterm_tc = int(np.sum(nonterm & (tc != 0)))
        failm = (done > 0.5) & (succ < 0.5)
        exp = self.beta * (1.0 - np.exp(-dc[failm] / self.d_ref))
        bad_fail = int(np.sum(np.abs(tc[failm] - exp) > 1e-6)) if failm.any() else 0
        pos = int(np.sum(rl > 1e-9)); finite = bool(np.all(np.isfinite(rw)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)))
        ok = bool(max_id <= 1e-6 and nonterm_tc == 0 and bad_fail == 0 and pos == 0 and finite)
        return {"n": n, "max_abs_reward_identity_diff": max_id, "nonterminal_comp_nonzero": nonterm_tc,
                "bad_failure_comp_vs_exp": bad_fail, "positive_r_latency": pos, "finite": finite, "pass": ok}

def next_state_has_feasible(meta):
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))

def buffer_add_transition(algo, s, m, a, delay_ms, r_latency, terminal_comp,
                          terminal, success, s2, m2, reward, nstep=None, replay=None,
                          ppo_buf=None, logp=None, val=None, d_cum_ms=None):
    if algo == "dqn":
        if nstep is None: raise ValueError("DQN requires nstep")
        nstep.add(s, m, a, delay_ms, r_latency, terminal_comp, bool(terminal), bool(success),
                  s2, m2, reward, d_cum_ms=d_cum_ms)
    elif algo in ("sac", "td3", "ddpg"):
        if replay is None: raise ValueError("off-policy requires replay")
        replay.add_transition(s, m, a, s2, m2, bool(terminal), float(delay_ms), float(r_latency),
                              float(terminal_comp), bool(success), float(reward), d_cum_ms=d_cum_ms)
    elif algo == "ppo":
        if ppo_buf is None: raise ValueError("PPO requires ppo_buf")
        ppo_buf.add(s, m, a, float(delay_ms), float(r_latency), float(terminal_comp),
                    bool(terminal), bool(success), float(reward), logp, val, s2, m2, d_cum_ms=d_cum_ms)
    else:
        raise ValueError(f"unsupported algo {algo}")

def run_episode_k8c(env, reward, algo, s, meta, percept, agent_fn, next_state_fn,
                    on_transition=None, nstep=None, replay=None, ppo_buf=None):
    ep_r = 0.0; r_lat_sum = 0.0; success_term_sum = 0.0; failure_comp_sum = 0.0
    terminal_comp_sum = 0.0; per_step_latency_sum = 0.0; terminal_events = 0
    terminal_comp_nonzero_events = 0; regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            prev_d = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            d_step = max(new_d - prev_d, 0.0)
            r, rl, sterm, fcomp, tcomp = reward.step(new_d, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; success_term_sum += sterm; failure_comp_sum += fcomp
            terminal_comp_sum += tcomp; per_step_latency_sum += d_step; terminal_events += 1
            if tcomp > 0: terminal_comp_nonzero_events += 1
            if n_transitions == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            break
        lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
        mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if mask.any():
            mn = float(lat[mask].min()); mins.append(mn); regret.append(float(lat[a] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms)
        _, done_env, _ = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms)
        d_step = max(new_d - prev_d, 0.0)
        r, rl, sterm, fcomp, tcomp = reward.step(new_d, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; success_term_sum += sterm; failure_comp_sum += fcomp
        terminal_comp_sum += tcomp; per_step_latency_sum += d_step
        if done_env:
            terminal_events += 1
            if tcomp > 0: terminal_comp_nonzero_events += 1
            s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32); success = bool(env.success)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, d_step, rl, tcomp,
                                  True, success, s2, m2, r, nstep=nstep, replay=replay,
                                  ppo_buf=ppo_buf, logp=logp, val=val, d_cum_ms=new_d)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms)
            d_step2 = max(new_d2 - prev_d2, 0.0)
            r2, rl2, sterm2, fcomp2, tcomp2 = reward.step(new_d2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; success_term_sum += sterm2; failure_comp_sum += fcomp2
            terminal_comp_sum += tcomp2; per_step_latency_sum += d_step2; terminal_events += 1
            if tcomp2 > 0: terminal_comp_nonzero_events += 1
            r_trans = r + r2; delay_sum = d_step + d_step2; r_lat_trans = rl + rl2
            success = bool(env.success); s2_t = np.zeros_like(s); m2_t = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, delay_sum, r_lat_trans,
                                  tcomp2, True, success, s2_t, m2_t, r_trans, nstep=nstep,
                                  replay=replay, ppo_buf=ppo_buf, logp=logp, val=val, d_cum_ms=new_d2)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True
            if on_transition is not None: on_transition()
            break
        buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, d_step, rl, 0.0, False, False,
                              s2, meta2["feasible_mec_mask"], r, nstep=nstep, replay=replay,
                              ppo_buf=ppo_buf, logp=logp, val=val, d_cum_ms=new_d)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum),
            "success_terminal_reward_sum": float(success_term_sum),
            "failure_terminal_compensation_sum": float(failure_comp_sum),
            "terminal_compensation_sum": float(terminal_comp_sum),
            "per_step_latency_sum": float(per_step_latency_sum), "terminal_events": int(terminal_events),
            "terminal_comp_nonzero_events": int(terminal_comp_nonzero_events),
            "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
            "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
            "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
            "no_feasible_after_action": bool(no_feasible_after_action)}
