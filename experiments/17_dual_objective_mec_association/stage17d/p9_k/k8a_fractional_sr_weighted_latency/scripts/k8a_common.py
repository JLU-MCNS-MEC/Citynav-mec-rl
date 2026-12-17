#!/usr/bin/env python3
"""K8-A core modules: fractional SR-weighted latency reward, eta updater,
eta-aware replay buffer (raw delay + terminal-success recompute), n-step
wrapper, and episode execution under the K7-D termination/accounting rules.

Reward (fractional optimization, fixed D_upper=80000 ms):
    G_i = (eta * S_i - D_i) / 80000
    each effective service step: r_t = -d_t / 80000
    terminal success: + eta / 80000 exactly once; terminal failure: +0
    sum_t r_t = (eta * S_i - D_i) / 80000

eta is initialized at 25000 ms and updated every 500 complete episodes from
that algorithm's own completed episodes only:
    eta_(k+1) = (sum D_i / 500) / (sum S_i / 500) = D_avg,k / SR_k
No clipping / smoothing / validation-set initialization.
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8A_ROOT = HERE.parent
P9K = HERE.parents[1]
REPO = K8A_ROOT.parents[4]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(P9K / "scripts") not in sys.path:
    sys.path.insert(0, str(P9K / "scripts"))
for extra in [K8A_ROOT, REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

D_UPPER_MS = 80000.0
ETA_INIT_MS = 25000.0
ETA_UPDATE_EVERY = 500
FIXED_REF_ETA_MS = 25000.0
K7D_A = 0.3
K7D_B = 0.7


def ref_k7d(success, d_sum_ms):
    s = 1.0 if success else 0.0
    return K7D_A * s + K7D_B * (1.0 - float(d_sum_ms) / D_UPPER_MS)


def ref_k8a_fixed(success, d_sum_ms, eta=FIXED_REF_ETA_MS):
    s = 1.0 if success else 0.0
    return (float(eta) * s - float(d_sum_ms)) / D_UPPER_MS


class K8AReward:
    """K8-A fractional reward with dynamic eta and K7-D-compatible history state."""

    name = "K8-A"

    def __init__(self, d_upper_ms=D_UPPER_MS, eta_init=ETA_INIT_MS,
                 window=100, prior=20.0):
        self.d_upper = float(d_upper_ms)
        if not math.isfinite(self.d_upper) or self.d_upper <= 0:
            raise ValueError("d_upper must be finite positive")
        self.eta = float(eta_init)
        if not math.isfinite(self.eta):
            raise ValueError("eta must be finite")
        self.initial_eta = float(eta_init)
        self.window = int(window)
        self.prior = float(prior)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5
        self.sr_est = 0.5
        self.d_prev = 0.0

    def begin_episode(self):
        # identical historical-SR state channel to K7-D; NOT used by reward
        self.sr_base = float((sum(self.hist) + 0.5 * self.prior)
                             / (len(self.hist) + self.prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def set_eta(self, eta):
        val = float(eta)
        if not math.isfinite(val):
            raise ValueError(f"non-finite eta: {eta}")
        self.eta = val
        return val

    def components(self, d_total, success, eta=None):
        e = self.eta if eta is None else float(eta)
        d = float(d_total)
        s = 1.0 if success else 0.0
        delay_sub = -d / self.d_upper
        success_sub = e * s / self.d_upper
        total = success_sub + delay_sub
        return {
            "actual_reward": float(total),
            "success_sub_reward": float(success_sub),
            "delay_sub_reward": float(delay_sub),
            "terminal_reward_expected": float(success_sub),
            "episode_return": float(total),
            "reward_identity_expected": float((e * s - d) / self.d_upper),
        }

    def step(self, d_cum, done, success):
        """Return (r_total, r_latency, r_success_terminal, terminal_reward).

        r_latency = -delta_D / D_upper for this step; terminal success adds
        eta / D_upper once when done=True and success=True; failure adds 0.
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
        term = (self.eta / self.d_upper) if (done and success) else 0.0
        r_succ = term
        return r_lat + term, r_lat, r_succ, term

    def F(self, d_ms):
        # legacy interface if imported by generic code; not used by K8-A
        return -float(d_ms) / self.d_upper


class EtaUpdater:
    """Per-algorithm block eta updates every `update_every` complete episodes.

    Each update uses only completed episodes in the block (no future data).
    When a block SR == 0, keep the previous finite eta and record a warning.
    No clipping, smoothing, or other parameter mechanisms.
    """

    def __init__(self, eta_init=ETA_INIT_MS, update_every=ETA_UPDATE_EVERY):
        self.eta = float(eta_init)
        self.eta_init = float(eta_init)
        self.update_every = int(update_every)
        self.block_episodes = 0
        self.block_d_sum_ms = 0.0
        self.block_success_sum = 0.0
        self.block_start_ep = None
        self.last_episode = 0
        self.history = []
        self.anomalies = []

    def observe_episode(self, episode, d_ms, success):
        """Record one completed episode; if block complete compute next eta."""
        ep = int(episode)
        if ep != self.last_episode + 1:
            if self.last_episode != 0:
                raise ValueError(f"non-contiguous episode {ep} after {self.last_episode}")
        if self.block_start_ep is None:
            self.block_start_ep = ep
        if not math.isfinite(float(d_ms)):
            raise ValueError(f"non-finite d_ms at ep {ep}")
        self.block_episodes += 1
        self.block_d_sum_ms += float(d_ms)
        self.block_success_sum += 1.0 if success else 0.0
        self.last_episode = ep
        if self.block_episodes < self.update_every:
            return None
        if ep % self.update_every != 0:
            raise ValueError(f"eta block ended at non-multiple episode {ep}")
        eta_before = self.eta
        d_avg = self.block_d_sum_ms / self.update_every
        sr_k = self.block_success_sum / self.update_every
        warning = None
        if sr_k <= 0.0:
            eta_next = eta_before
            warning = "SR_k==0: keep previous finite eta"
            self.anomalies.append({
                "episode": ep, "phase_end_ep": ep, "eta_before": eta_before,
                "D_avg_ms": d_avg, "SR_k": sr_k, "eta_next": eta_next,
                "warning": warning,
            })
        else:
            eta_next = d_avg / sr_k
        if not math.isfinite(eta_next):
            raise ValueError(f"non-finite eta_next at ep {ep}: {eta_next}")
        rec = {
            "episode": ep, "phase_start_ep": int(self.block_start_ep),
            "phase_end_ep": ep, "phase_index": int(ep // self.update_every),
            "update_every": self.update_every,
            "eta_before": float(eta_before),
            "block_episodes": int(self.block_episodes),
            "block_d_sum_ms": float(self.block_d_sum_ms),
            "D_avg_k_ms": float(d_avg),
            "success_count": float(self.block_success_sum),
            "SR_k": float(sr_k),
            "eta_next": float(eta_next),
            "warning": warning,
        }
        self.history.append(rec)
        self.eta = float(eta_next)
        self.block_episodes = 0
        self.block_d_sum_ms = 0.0
        self.block_success_sum = 0.0
        self.block_start_ep = None
        return rec

    def state_dict(self):
        return {
            "eta": self.eta, "eta_init": self.eta_init,
            "update_every": self.update_every,
            "block_episodes": self.block_episodes,
            "block_d_sum_ms": self.block_d_sum_ms,
            "block_success_sum": self.block_success_sum,
            "block_start_ep": self.block_start_ep,
            "last_episode": self.last_episode,
            "history": list(self.history),
            "anomalies": list(self.anomalies),
        }

    def load_state_dict(self, d):
        self.eta = float(d["eta"])
        self.eta_init = float(d.get("eta_init", self.eta_init))
        self.update_every = int(d.get("update_every", self.update_every))
        if self.update_every != ETA_UPDATE_EVERY and self.update_every <= 0:
            raise ValueError("bad update_every")
        self.block_episodes = int(d.get("block_episodes", 0))
        self.block_d_sum_ms = float(d.get("block_d_sum_ms", 0.0))
        self.block_success_sum = float(d.get("block_success_sum", 0.0))
        self.block_start_ep = d.get("block_start_ep")
        self.last_episode = int(d.get("last_episode", 0))
        self.history = list(d.get("history", []))
        self.anomalies = list(d.get("anomalies", []))


class K8AReplay:
    """Replay storing raw delay and terminal-success for current-eta recompute.

    Stored per transition:
      s, m, a, s2, m2, d (done)
      delay_ms       : sum of effective service latencies in this transition
      succ_term      : 1 iff this transition is terminal AND ends successfully
      eta_collected  : eta active when the experience was collected
      r_collected    : actual reward logged/collected at collection time
    Training sample uses current eta_current:
      r_train = -delay_ms / D_upper + eta_current * succ_term / D_upper
    Nonterminal transitions always have succ_term = 0.
    """

    def __init__(self, state_dim, n_act, cap, seed, d_upper=D_UPPER_MS):
        self.state_dim = int(state_dim)
        self.n_act = int(n_act)
        self.cap = int(cap)
        self.rng = np.random.default_rng(seed)
        self.d_upper = float(d_upper)
        self.s = np.zeros((cap, state_dim), np.float32)
        self.m = np.zeros((cap, n_act), np.float32)
        self.a = np.zeros(cap, np.int64)
        # r_collected stores actual reward at collection (for audit only)
        self.r_collected = np.zeros(cap, np.float64)
        self.s2 = np.zeros((cap, state_dim), np.float32)
        self.m2 = np.zeros((cap, n_act), np.float32)
        self.d = np.zeros(cap, np.float32)
        self.delay_ms = np.zeros(cap, np.float64)
        self.succ_term = np.zeros(cap, np.float32)
        self.eta_collected = np.zeros(cap, np.float64)
        self.ptr = 0
        self.size = 0
        self.eta_current = ETA_INIT_MS

    def set_eta(self, eta):
        val = float(eta)
        if not math.isfinite(val):
            raise ValueError(f"non-finite replay eta_current {eta}")
        self.eta_current = val
        return val

    def recompute_reward(self, delay_ms, succ_term, eta=None, done=None):
        e = np.asarray(self.eta_current if eta is None else eta, np.float64)
        d = np.asarray(delay_ms, np.float64)
        s = np.asarray(succ_term, np.float64)
        if done is not None:
            s = s * (np.asarray(done) > 0.5)
        return (-d / self.d_upper + e * s / self.d_upper).astype(np.float32)

    def add_transition(self, s, m, a, s2, m2, done, delay_ms, succ_term,
                       eta_collected, r_collected):
        done_f = 1.0 if done else 0.0
        succ_f = 1.0 if succ_term else 0.0
        if done_f < 0.5 and succ_f != 0.0:
            raise ValueError("nonterminal transition must have succ_terminal=0")
        if succ_f not in (0.0, 1.0):
            raise ValueError("succ_term must be 0/1")
        if not all(math.isfinite(float(x)) for x in (delay_ms, eta_collected, r_collected)):
            raise ValueError("non-finite transition scalar")
        if float(delay_ms) < -1e-12:
            raise ValueError("negative transition delay")
        i = self.ptr
        self.s[i] = s
        self.m[i] = m
        self.a[i] = a
        self.s2[i] = s2
        self.m2[i] = m2
        self.d[i] = done_f
        self.delay_ms[i] = float(delay_ms)
        self.succ_term[i] = succ_f
        self.eta_collected[i] = float(eta_collected)
        self.r_collected[i] = float(r_collected)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def resampled_rewards(self, idx=None, eta=None):
        if idx is None:
            idx = np.arange(self.size)
        return self.recompute_reward(self.delay_ms[idx], self.succ_term[idx],
                                     eta=eta, done=self.d[idx])

    def sample(self, bs, device):
        import torch
        if self.size <= 0:
            raise ValueError("replay empty")
        idx = self.rng.integers(0, self.size, size=bs)
        r = self.resampled_rewards(idx)
        t = lambda v: torch.as_tensor(v[idx], device=device)  # noqa: E731
        return (t(self.s), t(self.m), t(self.a), torch.as_tensor(r, device=device),
                t(self.s2), t(self.m2), t(self.d))

    def audit(self, tol=1e-5):
        n = self.size
        if n == 0:
            return {"n": 0, "ok": True}
        rec_old = self.recompute_reward(self.delay_ms[:n], self.succ_term[:n],
                                        eta=self.eta_collected[:n], done=self.d[:n])
        diff_old = float(np.max(np.abs(rec_old - self.r_collected[:n])))
        nonterm_succ = int(np.sum((self.d[:n] < 0.5) & (self.succ_term[:n] > 0.5)))
        finite = bool(np.isfinite(self.delay_ms[:n]).all()
                      and np.isfinite(self.succ_term[:n]).all()
                      and np.isfinite(self.eta_collected[:n]).all()
                      and np.isfinite(self.r_collected[:n]).all())
        return {
            "n": n, "max_abs_recomputed_at_collected_eta_minus_rcollected": diff_old,
            "nonterminal_with_success_terminal_flag": nonterm_succ,
            "all_finite": finite,
            "ok": bool(diff_old <= tol and nonterm_succ == 0 and finite),
        }

    def state_dict(self):
        return {
            "s": self.s[:self.size].copy(), "m": self.m[:self.size].copy(),
            "a": self.a[:self.size].copy(),
            "r_collected": self.r_collected[:self.size].copy(),
            "s2": self.s2[:self.size].copy(), "m2": self.m2[:self.size].copy(),
            "d": self.d[:self.size].copy(),
            "delay_ms": self.delay_ms[:self.size].copy(),
            "succ_term": self.succ_term[:self.size].copy(),
            "eta_collected": self.eta_collected[:self.size].copy(),
            "size": self.size, "ptr": self.ptr,
            "eta_current": self.eta_current,
            "d_upper": self.d_upper,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, rp):
        n = int(rp["size"])
        if n > self.cap:
            raise ValueError("replay checkpoint larger than cap")
        for k, src in (("s", "s"), ("m", "m"), ("a", "a"),
                       ("r_collected", "r_collected"), ("s2", "s2"),
                       ("m2", "m2"), ("d", "d"), ("delay_ms", "delay_ms"),
                       ("succ_term", "succ_term"), ("eta_collected", "eta_collected")):
            arr = rp[src]
            if k in ("s", "s2"):
                self.s[:n] = arr if k == "s" else self.s[:n]
                if k == "s2":
                    self.s2[:n] = arr
            elif k in ("m", "m2"):
                if k == "m":
                    self.m[:n] = arr
                else:
                    self.m2[:n] = arr
            elif k == "a":
                self.a[:n] = arr
            elif k == "r_collected":
                self.r_collected[:n] = arr
            elif k == "d":
                self.d[:n] = arr
            elif k == "delay_ms":
                self.delay_ms[:n] = arr
            elif k == "succ_term":
                self.succ_term[:n] = arr
            elif k == "eta_collected":
                self.eta_collected[:n] = arr
        self.size = n
        self.ptr = int(rp.get("ptr", 0))
        self.eta_current = float(rp.get("eta_current", self.eta_current))
        self.rng.bit_generator.state = rp["rng"]


class K8APpoBuffer:
    """On-policy PPO rollout buffer with K8-A raw reward components.

    Stores raw delay_ms, terminal-success flag, eta_collected, r_collected,
    logp/value/state/mask/action/next-state (same accounting as K8AReplay).
    The `rows` property returns tuple rows in the format expected by
    updates_p9.ppo_update_p9: (s, m, a, r, terminal, trunc, logp, value, s2, m2)
    with reward recomputed under the current eta:
        r = -delay_ms/D_upper + eta_current * succ_term / D_upper.
    Terminal success bonus is therefore applied exactly once on the success
    terminal transition; nonterminal rows always have succ_term = 0.
    """

    def __init__(self, d_upper=D_UPPER_MS):
        self.d_upper = float(d_upper)
        self.eta_current = float(ETA_INIT_MS)
        self.rows_raw = []

    def __len__(self):
        return len(self.rows_raw)

    def clear(self):
        self.rows_raw = []

    def set_eta(self, eta):
        e = float(eta)
        if not math.isfinite(e) or e <= 0.0:
            raise ValueError(f"invalid eta for PPO buffer: {eta}")
        self.eta_current = e

    def add(self, s, m, a, delay_ms, succ_term, done, logp, val, s2, m2,
            eta_collected, r_collected):
        if logp is None or val is None:
            raise ValueError("K8APpoBuffer requires logp and value for PPO rows")
        st = 1.0 if succ_term else 0.0
        if (not bool(done)) and st != 0.0:
            raise ValueError("nonterminal PPO transition cannot have succ_term")
        if st not in (0.0, 1.0):
            raise ValueError("succ_term must be 0/1")
        dm = float(delay_ms); ec = float(eta_collected); rc = float(r_collected)
        if not math.isfinite(dm) or dm < 0.0:
            raise ValueError("bad delay_ms")
        if not math.isfinite(ec) or ec <= 0.0 or not math.isfinite(rc):
            raise ValueError("bad eta_collected/r_collected")
        self.rows_raw.append({
            "s": np.asarray(s, np.float32).copy(),
            "m": np.asarray(m, np.float32).copy(),
            "a": int(a),
            "delay_ms": dm, "succ_term": st, "done": bool(done),
            "logp": float(logp), "val": float(val),
            "s2": np.asarray(s2, np.float32).copy(),
            "m2": np.asarray(m2, np.float32).copy(),
            "eta_collected": ec, "r_collected": rc,
        })

    @property
    def rows(self):
        e = float(self.eta_current); U = self.d_upper
        out = []
        for d in self.rows_raw:
            r = -float(d["delay_ms"]) / U + e * float(d["succ_term"]) / U
            out.append((d["s"], d["m"], d["a"], float(r), bool(d["done"]), False,
                        float(d["logp"]), float(d["val"]), d["s2"], d["m2"]))
        return out

    def state_dict(self):
        return {"eta_current": float(self.eta_current), "d_upper": float(self.d_upper),
                "rows_raw": [{k: (v.copy() if isinstance(v, np.ndarray) else v)
                              for k, v in d.items()} for d in self.rows_raw]}

    def load_state_dict(self, sd):
        self.eta_current = float(sd.get("eta_current", self.eta_current))
        self.d_upper = float(sd.get("d_upper", self.d_upper))
        self.rows_raw = []
        for d in sd.get("rows_raw", []):
            q = {k: (np.asarray(v, np.float32).copy() if k in ("s", "m", "s2", "m2") else v)
                 for k, v in d.items()}
            self.rows_raw.append(q)

    def audit(self):
        if not self.rows_raw:
            return {"n": 0, "max_abs_recompute_at_collected_eta": 0.0,
                    "nonterminal_succ_term_nonzero": 0}
        delay = np.asarray([d["delay_ms"] for d in self.rows_raw], np.float64)
        succ = np.asarray([d["succ_term"] for d in self.rows_raw], np.float64)
        ec = np.asarray([d["eta_collected"] for d in self.rows_raw], np.float64)
        rc = np.asarray([d["r_collected"] for d in self.rows_raw], np.float64)
        done = np.asarray([1.0 if d["done"] else 0.0 for d in self.rows_raw], np.float64)
        rec = -delay / self.d_upper + ec * succ / self.d_upper
        return {"n": len(self.rows_raw),
                "max_abs_recompute_at_collected_eta": float(np.max(np.abs(rec - rc))),
                "nonterminal_succ_term_nonzero": int(np.sum((done == 0) & (succ != 0))),
                "finite": bool(np.all(np.isfinite(delay)) and np.all(np.isfinite(succ))
                               and np.all(np.isfinite(ec)) and np.all(np.isfinite(rc)))}


class K8ANStep:
    """N-step replay front-end (DQN) preserving raw delay and terminal success."""

    def __init__(self, n, replay):
        self.n = int(n)
        self.replay = replay
        self.buf = deque()

    def add(self, s, m, a, d_step, r_step, terminal, success, s2, m2, eta_collected):
        self.buf.append((s, m, a, float(d_step), float(r_step), s2, m2,
                         1.0 if (terminal and success) else 0.0,
                         float(eta_collected)))
        if terminal:
            while self.buf:
                delay_sum = sum(x[3] for x in self.buf)
                rsum = sum(x[4] for x in self.buf)
                first, last = self.buf[0], self.buf[-1]
                succ = last[7] if terminal else 0.0
                self.replay.add_transition(
                    first[0], first[1], first[2], last[5], last[6], 1.0,
                    delay_sum, succ, last[8], rsum)
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            win = list(self.buf)[:self.n]
            first, last = win[0], win[-1]
            delay_sum = sum(x[3] for x in win)
            rsum = sum(x[4] for x in win)
            self.replay.add_transition(
                first[0], first[1], first[2], last[5], last[6], 0.0,
                delay_sum, 0.0, last[8], rsum)
            self.buf.popleft()

    def flush(self, terminal=False):
        while self.buf:
            delay_sum = sum(x[3] for x in self.buf)
            rsum = sum(x[4] for x in self.buf)
            first, last = self.buf[0], self.buf[-1]
            succ = last[7] if terminal else 0.0
            self.replay.add_transition(
                first[0], first[1], first[2], last[5], last[6],
                1.0 if terminal else 0.0, delay_sum, succ, last[8], rsum)
            self.buf.popleft()


def next_state_has_feasible(meta) -> bool:
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))


def buffer_add_transition(algo, s, m, a, d_step, r_step, terminal, success,
                          s2, m2, eta_collected, nstep=None, replay=None,
                          ppo_buf=None, logp=None, val=None):
    if algo == "dqn":
        nstep.add(s, m, a, d_step, r_step, bool(terminal), bool(success),
                  s2, m2, eta_collected)
    elif algo in ("sac", "td3", "ddpg"):
        replay.add_transition(
            s, m, a, s2, m2, bool(terminal),
            float(d_step), 1.0 if (terminal and success) else 0.0,
            float(eta_collected), float(r_step))
    elif algo == "ppo":
        if ppo_buf is None:
            raise ValueError("PPO transition requires ppo_buf")
        ppo_buf.add(s, m, a, float(d_step),
                    1.0 if (terminal and success) else 0.0,
                    bool(terminal), logp, val, s2, m2,
                    float(eta_collected), float(r_step))
    else:
        raise ValueError(f"K8-A unsupported algorithm for buffering: {algo}")


def run_episode_k8a(env, reward, algo, s, meta, percept, agent_fn,
                    next_state_fn, on_transition=None, nstep=None, replay=None,
                    ppo_buf=None):
    """One episode with K8-A step reward and raw-delay buffer accounting.

    Mirrors K7-D's fixed no-feasible-MEC termination/buffering semantics:
      * valid action leads to next state with no feasible MEC -> terminate,
        merge terminal reward into that last real valid transition (done=True),
        never fabricate an MEC action.
      * no feasible MEC at initial state -> no transition fabricated; reward
        still follows (terminal success bonus only if env.success, which is
        expected failure in this branch) and identity checked by caller.
    """
    ep_r = r_lat_sum = r_succ_sum = terminal_sum = 0.0
    regret, mins, feas_counts, cov_counts = [], [], [], []
    buf_reward_sum = 0.0
    n_transitions = 0
    n_buffer_terminal = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    per_step_latency_sum = 0.0
    terminal_bonus_count = 0
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum()))
        cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            prev_d = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms)
            d_step = max(new_d - prev_d, 0.0)
            r, rl, rs, term = reward.step(new_d, True, bool(env.success))
            if abs(rl - (-d_step / reward.d_upper)) > 1e-8:
                raise RuntimeError(f"latency reward mismatch at no-feasible branch: {rl} vs {-d_step/reward.d_upper}")
            ep_r += r; r_lat_sum += rl; r_succ_sum += rs; terminal_sum += term
            per_step_latency_sum += d_step
            if term > 0:
                terminal_bonus_count += 1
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
        _, done_env, info = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms)
        d_step = max(new_d - prev_d, 0.0)
        r, rl, rs, term = reward.step(new_d, bool(done_env), bool(env.success))
        if abs(rl - (-d_step / reward.d_upper)) > 1e-8:
            raise RuntimeError(f"latency reward mismatch: {rl} vs {-d_step/reward.d_upper}")
        ep_r += r; r_lat_sum += rl; r_succ_sum += rs; terminal_sum += term
        per_step_latency_sum += d_step
        if done_env:
            if term > 0:
                terminal_bonus_count += 1
            s2 = np.zeros_like(s)
            m2 = np.zeros(10, np.float32)
            success = bool(env.success)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                                  d_step, r, True, success, s2, m2,
                                  reward.eta, nstep=nstep, replay=replay,
                                  ppo_buf=ppo_buf, logp=logp, val=val)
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
            r2, rl2, rs2, term2 = reward.step(new_d2, True, bool(env.success))
            if abs(rl2 - (-d_step2 / reward.d_upper)) > 1e-8:
                raise RuntimeError(f"latency reward mismatch no-feasible-after-action: {rl2}")
            ep_r += r2; r_lat_sum += rl2; r_succ_sum += rs2; terminal_sum += term2
            per_step_latency_sum += d_step2
            if term2 > 0:
                terminal_bonus_count += 1
            r_trans = r + r2
            delay_sum = d_step + d_step2
            success = bool(env.success)
            s2_t = np.zeros_like(s)
            m2_t = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                                  delay_sum, r_trans, True, success,
                                  s2_t, m2_t, reward.eta, nstep=nstep,
                                  replay=replay, ppo_buf=ppo_buf,
                                  logp=logp, val=val)
            buf_reward_sum += r_trans
            n_transitions += 1
            n_buffer_terminal += 1
            no_feasible_after_action = True
            if on_transition is not None:
                on_transition()
            break
        buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                              d_step, r, False, False, s2,
                              meta2["feasible_mec_mask"],
                              reward.eta, nstep=nstep, replay=replay,
                              ppo_buf=ppo_buf, logp=logp, val=val)
        buf_reward_sum += r
        n_transitions += 1
        if on_transition is not None:
            on_transition()
        s, meta, percept = s2, meta2, percept2
    return {
        "ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum),
        "r_sr_sum": float(r_succ_sum), "terminal_sum": float(terminal_sum),
        "per_step_latency_sum": float(per_step_latency_sum),
        "terminal_bonus_count": int(terminal_bonus_count),
        "regret": regret, "mins": mins,
        "feas_counts": feas_counts, "cov_counts": cov_counts,
        "buffered_reward_sum": float(buf_reward_sum),
        "n_transitions": int(n_transitions),
        "n_buffer_terminal": int(n_buffer_terminal),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
    }
