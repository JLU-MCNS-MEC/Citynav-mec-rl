#!/usr/bin/env python3
"""K8-B core modules: Success-Gated Latency Reward.

Task-level reward:
    G_i = S_i * (1 - D_i / D_upper), D_upper = 80000 ms
Success: G_i = 1 - D_i/80000; failure: G_i = 0.
Step-equivalent implementation (gamma=1):
    each valid MEC service step: r_t = -d_t/80000
    terminal success: +1 exactly once
    terminal failure: +D_i/80000 once (compensates accumulated delay penalties)
Failure episode total = -D_i/80000 + D_i/80000 = 0.
No dynamic eta, no historical-SR denominator, no fixed 0.3/0.7 weights, no extra
failure penalty, no navigation progress/auxiliary reward.
Historical SR is only kept as the 159-d state channel, identical to K7-D/K8-A.
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8B_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K8B_ROOT.parents[4]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(P9K / "scripts") not in sys.path:
    sys.path.insert(0, str(P9K / "scripts"))
for extra in [K8B_ROOT, REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

D_UPPER_MS = 80000.0
FIXED_REF_ETA_MS = 25000.0
K7D_A = 0.3
K7D_B = 0.7


def ref_k7d(success, d_sum_ms):
    s = 1.0 if success else 0.0
    return K7D_A * s + K7D_B * (1.0 - float(d_sum_ms) / D_UPPER_MS)


def ref_k8a_fixed(success, d_sum_ms, eta=FIXED_REF_ETA_MS):
    s = 1.0 if success else 0.0
    return (float(eta) * s - float(d_sum_ms)) / D_UPPER_MS


def ref_k8b(success, d_sum_ms):
    s = 1.0 if success else 0.0
    return s * (1.0 - float(d_sum_ms) / D_UPPER_MS)


class K8BReward:
    """Success-gated latency reward with K7-D-compatible historical-SR state channel."""

    name = "K8-B"

    def __init__(self, d_upper_ms=D_UPPER_MS, window=100, prior=20.0):
        self.d_upper = float(d_upper_ms)
        if not math.isfinite(self.d_upper) or self.d_upper <= 0:
            raise ValueError("d_upper must be finite positive")
        self.window = int(window)
        self.prior = float(prior)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5
        self.sr_est = 0.5
        self.d_prev = 0.0

    def begin_episode(self):
        # identical historical-SR state channel to K7-D/K8-A; NOT used by K8-B reward
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior)
                             / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def components(self, d_total, success):
        d = float(d_total)
        s = 1.0 if success else 0.0
        delay_pen = -d / self.d_upper
        if success:
            actual = 1.0 - d / self.d_upper
            success_term = 1.0
            fail_comp = 0.0
        else:
            actual = 0.0
            success_term = 0.0
            fail_comp = d / self.d_upper
        return {
            "actual_reward": float(actual),
            "success_terminal_reward": float(success_term),
            "failure_terminal_compensation": float(fail_comp),
            "terminal_compensation": float(success_term + fail_comp),
            "delay_penalty_sum": float(delay_pen),
            "episode_return": float(actual),
            "reward_identity_expected": float(actual),
        }

    def step(self, d_cum, done, success):
        """Return (r_total, r_latency, success_terminal_reward, failure_terminal_comp,
        terminal_comp).

        Nonterminal: r_t = -delta_D / D_upper, all terminal components 0.
        Terminal success: +1 once.
        Terminal failure: +D_i / D_upper once (D_i = d_cum at termination).
        """
        d = float(d_cum)
        if not math.isfinite(d):
            raise ValueError(f"non-finite cumulative latency {d}")
        delta = d - self.d_prev
        if delta < -1e-9:
            raise ValueError(f"cumulative latency decreased: {self.d_prev} -> {d}")
        delta = max(delta, 0.0)
        self.d_prev = d
        r_lat = -delta / self.d_upper
        success_term = 0.0
        fail_comp = 0.0
        if done:
            if success:
                success_term = 1.0
            else:
                fail_comp = d / self.d_upper
        term_comp = success_term + fail_comp
        return r_lat + term_comp, r_lat, success_term, fail_comp, term_comp

    def F(self, d_ms):
        # linear step reward convention for generic tooling; not used as task reward
        return -float(d_ms) / self.d_upper


class K8BReplay:
    """Fixed-reward replay buffer for K8-B.

    Stored per transition: s, m, a, s2, m2, done, success_terminal_flag,
    delay_ms (effective service latency of the transition), r_latency
    (-delay_ms/D_upper), terminal_comp (1 success, D_i/D_upper failure, 0
    nonterminal), reward (= r_latency + terminal_comp), and d_cum_ms snapshot.
    """

    def __init__(self, state_dim, n_act, cap, seed, d_upper=D_UPPER_MS):
        self.state_dim = int(state_dim)
        self.n_act = int(n_act)
        self.cap = int(cap)
        self.d_upper = float(d_upper)
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros((cap, state_dim), np.float32)
        self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32)
        self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64)
        self.r_latency = np.zeros(cap, np.float64)
        self.terminal_comp = np.zeros(cap, np.float64)
        self.success_term = np.zeros(cap, np.float32)
        self.reward = np.zeros(cap, np.float64)
        self.d_cum_ms = np.zeros(cap, np.float64)
        self.size = 0
        self.ptr = 0

    def __len__(self):
        return self.size

    def add_transition(self, s, m, a, s2, m2, done, delay_ms, r_latency,
                       terminal_comp, success, reward, d_cum_ms=None):
        dm = float(delay_ms)
        rl = float(r_latency)
        tc = float(terminal_comp)
        rw = float(reward)
        done_b = bool(done)
        succ_b = bool(success)
        if not (math.isfinite(dm) and dm >= 0.0):
            raise ValueError(f"bad delay_ms {delay_ms}")
        if not (math.isfinite(rl) and math.isfinite(tc) and math.isfinite(rw)):
            raise ValueError("non-finite reward components")
        if abs(rl - (-dm / self.d_upper)) > 1e-8:
            raise ValueError(f"r_latency != -delay/D_upper: {rl} vs {-dm/self.d_upper}")
        if abs(rw - (rl + tc)) > 1e-8:
            raise ValueError(f"reward != r_latency+terminal_comp: {rw} vs {rl+tc}")
        if not done_b:
            if tc != 0.0 or succ_b:
                raise ValueError("nonterminal transition cannot have terminal comp/success")
        else:
            if succ_b:
                if abs(tc - 1.0) > 1e-9:
                    raise ValueError(f"success terminal comp must be 1, got {tc}")
            else:
                if tc < 0.0:
                    raise ValueError("negative failure terminal comp")
                if d_cum_ms is not None:
                    expect = float(d_cum_ms) / self.d_upper
                    if abs(tc - expect) > 1e-7:
                        raise ValueError(f"failure terminal comp {tc} != D_i/U {expect}")
        i = self.ptr
        self.s[i] = s; self.m[i] = m; self.a[i] = int(a)
        self.s2[i] = s2; self.m2[i] = m2
        self.d[i] = 1.0 if done_b else 0.0
        self.delay_ms[i] = dm
        self.r_latency[i] = rl
        self.terminal_comp[i] = tc
        self.success_term[i] = 1.0 if (done_b and succ_b) else 0.0
        self.reward[i] = rw
        self.d_cum_ms[i] = float(d_cum_ms) if d_cum_ms is not None else 0.0
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs, device=None):
        import torch
        idx = self.rng.integers(0, self.size, size=int(bs))
        s = torch.as_tensor(self.s[idx], dtype=torch.float32, device=device)
        m = torch.as_tensor(self.m[idx], dtype=torch.float32, device=device)
        a = torch.as_tensor(self.a[idx], dtype=torch.long, device=device)
        r = torch.as_tensor(self.reward[idx].astype(np.float32), dtype=torch.float32, device=device)
        s2 = torch.as_tensor(self.s2[idx], dtype=torch.float32, device=device)
        m2 = torch.as_tensor(self.m2[idx], dtype=torch.float32, device=device)
        d = torch.as_tensor(self.d[idx], dtype=torch.float32, device=device)
        return s, m, a, r, s2, m2, d

    def audit(self):
        n = self.size
        if n == 0:
            return {"size": 0, "max_abs_reward_identity_diff": 0.0,
                    "max_abs_latency_identity_diff": 0.0,
                    "nonterminal_terminal_comp_nonzero": 0,
                    "nonterminal_success_nonzero": 0,
                    "bad_done_values": 0, "bad_success_values": 0,
                    "bad_failure_comp_vs_dcum": 0, "finite": True, "pass": True}
        delay = self.delay_ms[:n]; rl = self.r_latency[:n]
        tc = self.terminal_comp[:n]; rw = self.reward[:n]
        d = self.d[:n]; st = self.success_term[:n]
        dcum = self.d_cum_ms[:n]
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        max_lat = float(np.max(np.abs(rl + delay / self.d_upper)))
        nonterm_tc = int(np.sum((d < 0.5) & (tc != 0)))
        nonterm_succ = int(np.sum((d < 0.5) & (st != 0)))
        bad_done = int(np.sum(~np.isin(d, [0.0, 1.0])))
        bad_succ = int(np.sum(~np.isin(st, [0.0, 1.0])))
        # failure terminal comp should be D_cum/U when d_cum snapshot recorded
        fail_mask = (d > 0.5) & (st < 0.5)
        bad_fail_comp = int(np.sum(np.abs(tc[fail_mask] - dcum[fail_mask] / self.d_upper) > 1e-6)) if fail_mask.any() else 0
        succ_mask = (d > 0.5) & (st > 0.5)
        bad_succ_comp = int(np.sum(np.abs(tc[succ_mask] - 1.0) > 1e-7)) if succ_mask.any() else 0
        finite = bool(np.all(np.isfinite(self.s[:n])) and np.all(np.isfinite(self.s2[:n]))
                      and np.all(np.isfinite(self.m[:n])) and np.all(np.isfinite(self.m2[:n]))
                      and np.all(np.isfinite(delay)) and np.all(np.isfinite(rl))
                      and np.all(np.isfinite(tc)) and np.all(np.isfinite(rw)))
        ok = (max_id <= 1e-6 and max_lat <= 1e-6 and nonterm_tc == 0 and nonterm_succ == 0
              and bad_done == 0 and bad_succ == 0 and bad_fail_comp == 0 and bad_succ_comp == 0 and finite)
        return {"size": n, "max_abs_reward_identity_diff": max_id,
                "max_abs_latency_identity_diff": max_lat,
                "nonterminal_terminal_comp_nonzero": nonterm_tc,
                "nonterminal_success_nonzero": nonterm_succ,
                "bad_done_values": bad_done, "bad_success_values": bad_succ,
                "bad_failure_comp_vs_dcum": bad_fail_comp, "bad_success_comp": bad_succ_comp,
                "finite": finite, "pass": ok}

    def state_dict(self):
        return {
            "s": self.s[:self.size].copy(), "m": self.m[:self.size].copy(),
            "a": self.a[:self.size].copy(), "s2": self.s2[:self.size].copy(),
            "m2": self.m2[:self.size].copy(), "d": self.d[:self.size].copy(),
            "delay_ms": self.delay_ms[:self.size].copy(),
            "r_latency": self.r_latency[:self.size].copy(),
            "terminal_comp": self.terminal_comp[:self.size].copy(),
            "success_term": self.success_term[:self.size].copy(),
            "reward": self.reward[:self.size].copy(),
            "d_cum_ms": self.d_cum_ms[:self.size].copy(),
            "size": self.size, "ptr": self.ptr, "d_upper": self.d_upper,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap:
            raise ValueError("replay checkpoint larger than cap")
        for k in ("s", "m", "a", "s2", "m2", "d", "delay_ms", "r_latency",
                  "terminal_comp", "success_term", "reward", "d_cum_ms"):
            arr = rp[k]
            getattr(self, k)[:n] = arr
        self.size = n
        self.ptr = int(rp.get("ptr", 0))
        self.d_upper = float(rp.get("d_upper", self.d_upper))
        self.rng.bit_generator.state = rp["rng"]


class K8BNStep:
    """N-step replay front-end (DQN) for fixed K8-B rewards (raw delays kept)."""

    def __init__(self, n, replay):
        self.n = int(n)
        self.replay = replay
        self.buf = deque()

    def add(self, s, m, a, d_step, r_lat, terminal_comp, terminal, success,
            s2, m2, reward, d_cum_ms=None):
        r = float(reward)
        rl = float(r_lat); tc = float(terminal_comp)
        if abs(r - (rl + tc)) > 1e-8:
            raise ValueError("nstep per-step reward != r_lat+terminal_comp")
        self.buf.append((s, m, a, float(d_step), rl, tc, bool(terminal),
                         bool(success), s2, m2, r, d_cum_ms))
        if terminal:
            while self.buf:
                delay_sum = sum(x[3] for x in self.buf)
                r_lat_sum = sum(x[4] for x in self.buf)
                first, last = self.buf[0], self.buf[-1]
                tc_last = float(last[5]) if terminal else 0.0
                succ = bool(last[7]) if terminal else False
                reward_sum = r_lat_sum + tc_last
                self.replay.add_transition(
                    first[0], first[1], first[2], last[8], last[9], 1.0,
                    delay_sum, r_lat_sum, tc_last, succ, reward_sum,
                    d_cum_ms=(last[11] if last[11] is not None else 0.0))
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]
            first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win)
            r_lat_sum = sum(x[4] for x in win)
            self.replay.add_transition(
                first[0], first[1], first[2], last[8], last[9], 0.0,
                delay_sum, r_lat_sum, 0.0, False, r_lat_sum, d_cum_ms=0.0)
            self.buf.popleft()

    def flush(self, terminal=False):
        while self.buf:
            delay_sum = sum(x[3] for x in self.buf)
            r_lat_sum = sum(x[4] for x in self.buf)
            first, last = self.buf[0], self.buf[-1]
            tc_last = float(last[5]) if terminal else 0.0
            succ = bool(last[7]) if terminal else False
            reward_sum = r_lat_sum + tc_last
            self.replay.add_transition(
                first[0], first[1], first[2], last[8], last[9],
                1.0 if terminal else 0.0, delay_sum, r_lat_sum, tc_last,
                succ, reward_sum,
                d_cum_ms=(last[11] if last[11] is not None else 0.0))
            self.buf.popleft()


def next_state_has_feasible(meta) -> bool:
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))


def buffer_add_transition(algo, s, m, a, delay_ms, r_latency, terminal_comp,
                          terminal, success, s2, m2, reward, nstep=None,
                          replay=None, d_cum_ms=None):
    if algo == "dqn":
        if nstep is None:
            raise ValueError("DQN requires nstep wrapper")
        nstep.add(s, m, a, delay_ms, r_latency, terminal_comp, bool(terminal),
                  bool(success), s2, m2, reward, d_cum_ms=d_cum_ms)
    elif algo in ("sac", "td3"):
        if replay is None:
            raise ValueError("off-policy algo requires replay")
        replay.add_transition(s, m, a, s2, m2, bool(terminal), float(delay_ms),
                              float(r_latency), float(terminal_comp),
                              bool(success), float(reward), d_cum_ms=d_cum_ms)
    else:
        raise ValueError(f"K8-B supports dqn/sac/td3 only; got {algo}")


def run_episode_k8b(env, reward, algo, s, meta, percept, agent_fn,
                    next_state_fn, on_transition=None, nstep=None, replay=None):
    """One episode with K8-B success-gated reward and terminal compensation.

    Mirrors K7-D/K8-A fixed no-feasible-MEC termination and buffer accounting:
      * terminal compensation is written exactly once into the terminal transition;
      * valid action leading to no-feasible next state terminates immediately and
        merges the terminal step's latency penalty + terminal compensation into
        that last real valid transition (done=True), no fabricated MEC action;
      * no-feasible initial state creates no transition; episode reward identity
        still holds (failure total reward = 0).
    """
    ep_r = 0.0
    r_lat_sum = 0.0
    success_term_sum = 0.0
    failure_comp_sum = 0.0
    terminal_comp_sum = 0.0
    per_step_latency_sum = 0.0
    terminal_events = 0
    terminal_comp_nonzero_events = 0
    regret, mins, feas_counts, cov_counts = [], [], [], []
    buf_reward_sum = 0.0
    n_transitions = 0
    n_buffer_terminal = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum()))
        cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, _, _ = agent_fn(s, meta)
        if a is None:
            prev_d = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            d_step = max(new_d - prev_d, 0.0)
            r, rl, sterm, fcomp, tcomp = reward.step(new_d, True, bool(env.success))
            if abs(rl - (-d_step / reward.d_upper)) > 1e-8:
                raise RuntimeError(f"latency reward mismatch no-feasible branch: {rl}")
            ep_r += r; r_lat_sum += rl; success_term_sum += sterm
            failure_comp_sum += fcomp; terminal_comp_sum += tcomp
            per_step_latency_sum += d_step
            terminal_events += 1
            if tcomp > 0:
                terminal_comp_nonzero_events += 1
            if n_transitions == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            break
        lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
        mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if mask.any():
            mn = float(lat[mask].min())
            mins.append(mn)
            regret.append(float(lat[a] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms)
        _, done_env, _ = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms)
        d_step = max(new_d - prev_d, 0.0)
        r, rl, sterm, fcomp, tcomp = reward.step(new_d, bool(done_env), bool(env.success))
        if abs(rl - (-d_step / reward.d_upper)) > 1e-8:
            raise RuntimeError(f"latency reward mismatch: {rl} vs {-d_step/reward.d_upper}")
        ep_r += r; r_lat_sum += rl; success_term_sum += sterm
        failure_comp_sum += fcomp; terminal_comp_sum += tcomp
        per_step_latency_sum += d_step
        if done_env:
            terminal_events += 1
            if tcomp > 0:
                terminal_comp_nonzero_events += 1
            s2 = np.zeros_like(s)
            m2 = np.zeros(10, np.float32)
            success = bool(env.success)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                                  d_step, rl, tcomp, True, success, s2, m2, r,
                                  nstep=nstep, replay=replay, d_cum_ms=new_d)
            buf_reward_sum += r
            n_transitions += 1
            n_buffer_terminal += 1
            if on_transition is not None:
                on_transition()
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms)
            d_step2 = max(new_d2 - prev_d2, 0.0)
            r2, rl2, sterm2, fcomp2, tcomp2 = reward.step(new_d2, True, bool(env.success))
            if abs(rl2 - (-d_step2 / reward.d_upper)) > 1e-8:
                raise RuntimeError(f"latency reward mismatch no-feasible-after-action: {rl2}")
            ep_r += r2; r_lat_sum += rl2; success_term_sum += sterm2
            failure_comp_sum += fcomp2; terminal_comp_sum += tcomp2
            per_step_latency_sum += d_step2
            terminal_events += 1
            if tcomp2 > 0:
                terminal_comp_nonzero_events += 1
            r_trans = r + r2
            delay_sum = d_step + d_step2
            r_lat_trans = rl + rl2
            success = bool(env.success)
            s2_t = np.zeros_like(s)
            m2_t = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                                  delay_sum, r_lat_trans, tcomp2, True, success,
                                  s2_t, m2_t, r_trans, nstep=nstep, replay=replay,
                                  d_cum_ms=new_d2)
            buf_reward_sum += r_trans
            n_transitions += 1
            n_buffer_terminal += 1
            no_feasible_after_action = True
            if on_transition is not None:
                on_transition()
            break
        buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                              d_step, rl, 0.0, False, False, s2,
                              meta2["feasible_mec_mask"], r, nstep=nstep,
                              replay=replay, d_cum_ms=new_d)
        buf_reward_sum += r
        n_transitions += 1
        if on_transition is not None:
            on_transition()
        s, meta, percept = s2, meta2, percept2
    return {
        "ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum),
        "success_terminal_reward_sum": float(success_term_sum),
        "failure_terminal_compensation_sum": float(failure_comp_sum),
        "terminal_compensation_sum": float(terminal_comp_sum),
        "per_step_latency_sum": float(per_step_latency_sum),
        "terminal_events": int(terminal_events),
        "terminal_comp_nonzero_events": int(terminal_comp_nonzero_events),
        "regret": regret, "mins": mins,
        "feas_counts": feas_counts, "cov_counts": cov_counts,
        "buffered_reward_sum": float(buf_reward_sum),
        "n_transitions": int(n_transitions),
        "n_buffer_terminal": int(n_buffer_terminal),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
    }
