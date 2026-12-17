#!/usr/bin/env python3
"""K8-B unit tests: success-gated reward, terminal compensation, replay, n-step,
termination scenarios (incl. no-feasible MEC initial/after-action)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from k8b_common import (K8BReward, K8BReplay, K8BNStep, run_episode_k8b,
                        ref_k7d, ref_k8a_fixed, ref_k8b, D_UPPER_MS,
                        FIXED_REF_ETA_MS)


def sim_episode(d_steps, success, failure="success"):
    r = K8BReward(D_UPPER_MS)
    r.begin_episode()
    cum = 0.0
    total = 0.0
    rows = []
    for i, d in enumerate(d_steps):
        cum += float(d)
        last = (i == len(d_steps) - 1)
        rr, rl, st, fc, tc = r.step(cum, last, bool(success) if last else False)
        total += rr
        rows.append((rr, rl, st, fc, tc))
    r.end_episode(success)
    return total, rows, cum


def test_reward_monotonic_and_failure_zero():
    # success: lower latency gives higher reward; exact G = 1-D/80000
    for slist in ([1000.0], [500.0, 1500.0], [10000.0, 20000.0, 5000.0]):
        D = sum(slist)
        tot, rows, _ = sim_episode(slist, True)
        assert abs(tot - (1.0 - D / D_UPPER_MS)) < 1e-12
        assert abs(rows[-1][2] - 1.0) < 1e-12 and rows[-1][3] == 0.0 and rows[-1][4] == 1.0
        assert all(x[2] == 0.0 and x[3] == 0.0 and x[4] == 0.0 for x in rows[:-1])
    t1, _, _ = sim_episode([1000.0], True)
    t2, _, _ = sim_episode([5000.0], True)
    assert t1 > t2
    # failure: any latency and any termination type gives complete reward exactly 0
    for ft in ("premature_stop", "out_of_bounds", "step_cap", "collision",
               "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action"):
        for slist in ([0.0], [500.0], [1000.0, 2000.0], [5000.0, 25000.0], [30000.0]):
            tot, rows, D = sim_episode(slist, False, ft)
            assert abs(tot) < 1e-12, (ft, slist, tot)
            assert abs(sum(x[0] for x in rows)) < 1e-12
            assert abs(sum(x[1] for x in rows) + D / D_UPPER_MS) < 1e-12
            assert abs(rows[-1][3] - D / D_UPPER_MS) < 1e-12
            assert rows[-1][2] == 0.0 and rows[-1][4] == D / D_UPPER_MS
            assert all(x[3] == 0.0 and x[4] == 0.0 for x in rows[:-1])
    # components and references
    r = K8BReward()
    c = r.components(8000.0, True)
    assert abs(c["actual_reward"] - 0.9) < 1e-12
    assert abs(c["success_terminal_reward"] - 1.0) < 1e-12
    assert abs(c["delay_penalty_sum"] + 0.1) < 1e-12
    cf = r.components(8000.0, False)
    assert cf["actual_reward"] == 0.0 and abs(cf["failure_terminal_compensation"] - 0.1) < 1e-12
    assert abs(ref_k8b(True, 8000.0) - 0.9) < 1e-12 and ref_k8b(False, 8000.0) == 0.0
    assert abs(ref_k7d(True, 8000.0) - (0.3 + 0.7 * 0.9)) < 1e-12
    assert abs(ref_k8a_fixed(True, 8000.0) - (25000.0 - 8000.0) / 80000.0) < 1e-12
    # history SR state channel
    rb = K8BReward()
    assert abs(rb.begin_episode() - 0.5) < 1e-12
    rb.end_episode(True); rb.end_episode(False)
    assert abs(rb.begin_episode() - (1.0 + 0.5 * 20.0) / (2.0 + 20.0)) < 1e-12


def test_replay_fixed_reward_and_audit():
    U = D_UPPER_MS
    rep = K8BReplay(state_dim=4, n_act=3, cap=20, seed=7, d_upper=U)
    s = np.arange(4, dtype=np.float32); s2 = s + 1.0
    m = np.ones(3, np.float32); m2 = np.ones(3, np.float32)
    # success episode two steps d=1000,2000 -> total reward 1-3000/U
    rep.add_transition(s, m, 0, s2, m2, False, 1000.0, -1000.0/U, 0.0, False, -1000.0/U, d_cum_ms=1000.0)
    rep.add_transition(s2, m2, 1, np.zeros(4, np.float32), np.zeros(3, np.float32), True,
                       2000.0, -2000.0/U, 1.0, True, -2000.0/U + 1.0, d_cum_ms=3000.0)
    # failure episode two steps d=500,2500 -> total reward 0; terminal comp 3000/U
    rep.add_transition(s, m, 0, s2, m2, False, 500.0, -500.0/U, 0.0, False, -500.0/U, d_cum_ms=500.0)
    rep.add_transition(s2, m2, 1, np.zeros(4, np.float32), np.zeros(3, np.float32), True,
                       2500.0, -2500.0/U, 3000.0/U, False, 3000.0/U - 2500.0/U, d_cum_ms=3000.0)
    assert len(rep) == 4
    aud = rep.audit()
    assert aud["pass"], aud
    assert aud["nonterminal_terminal_comp_nonzero"] == 0
    assert aud["bad_failure_comp_vs_dcum"] == 0
    # sample returns stored rewards; success episode sum=G; failure sum=0
    s_t, m_t, a_t, r_t, s2_t, m2_t, d_t = rep.sample(4)
    assert r_t.dtype == __import__("torch").float32
    assert abs(float(rep.reward[:4].sum()) - (1.0 - 3000.0/U)) < 1e-9
    allowed = np.array([-1000.0/U, -2000.0/U + 1.0, -500.0/U, 3000.0/U - 2500.0/U])
    for rv in r_t.numpy():
        assert np.min(np.abs(allowed - float(rv))) < 1e-5
    assert int((d_t > 0.5).sum()) >= 1
    # state roundtrip
    sd = rep.state_dict()
    rep2 = K8BReplay(4, 3, 20, 99, U)
    rep2.load_state_dict(sd)
    assert len(rep2) == 4 and rep2.audit()["pass"]
    # invalid transitions rejected
    for kw in (
        dict(done=False, delay_ms=100.0, r_latency=-100.0/U, terminal_comp=0.1, success=False, reward=-100.0/U + 0.1),
        dict(done=False, delay_ms=100.0, r_latency=-100.0/U, terminal_comp=0.0, success=True, reward=-100.0/U),
        dict(done=True, delay_ms=100.0, r_latency=-100.0/U, terminal_comp=1.0, success=True, reward=2.0),
        dict(done=True, delay_ms=100.0, r_latency=+100.0/U, terminal_comp=0.0, success=False, reward=+100.0/U),
    ):
        try:
            rep2.add_transition(s, m, 0, s2, m2, **kw)
            raise AssertionError(f"expected reject {kw}")
        except (ValueError, AssertionError) as e:
            if isinstance(e, AssertionError):
                raise


def test_nstep_terminal_compensation():
    U = D_UPPER_MS
    rep = K8BReplay(4, 3, 100, 11, U)
    ns = K8BNStep(5, rep)
    s = np.zeros(4, np.float32); m = np.ones(3, np.float32)
    # failure episode 3 steps d=1000,2000,3000 (total D=6000, terminal comp 6000/U)
    steps = [1000.0, 2000.0, 3000.0]
    cum = 0.0
    for i, d in enumerate(steps):
        cum += d
        last = i == len(steps) - 1
        rl = -d / U
        tc = (cum / U) if last else 0.0
        r = rl + tc
        ns.add(s, m, 0, d, rl, tc, last, False, s + 1, m, r, d_cum_ms=cum)
    assert len(ns.buf) == 0
    aud = rep.audit()
    assert aud["pass"], aud
    assert len(rep) >= 3
    # terminal transitions all have done=1 and terminal_comp = 6000/U (once per tail)
    n = len(rep)
    done = rep.d[:n]; tc = rep.terminal_comp[:n]
    term_rows = np.where(done > 0.5)[0]
    assert len(term_rows) == len(steps)
    assert np.allclose(tc[term_rows], cum / U)
    assert np.all(rep.success_term[:n] == 0.0)
    # success episode 2 steps d=1000,2000 -> terminal comp 1 in tails
    rep2 = K8BReplay(4, 3, 100, 12, U)
    ns2 = K8BNStep(5, rep2)
    cum = 0.0
    for i, d in enumerate([1000.0, 2000.0]):
        cum += d
        last = i == 1
        rl = -d / U
        tc = 1.0 if last else 0.0
        ns2.add(s, m, 0, d, rl, tc, last, last, s + 1, m, rl + tc, d_cum_ms=cum)
    aud2 = rep2.audit()
    assert aud2["pass"], aud2
    n2 = len(rep2); tr = np.where(rep2.d[:n2] > 0.5)[0]
    assert len(tr) == 2 and np.allclose(rep2.terminal_comp[tr], 1.0)
    assert np.all(rep2.success_term[tr] == 1.0)
    # per-tail terminal reward identity: terminal transition reward = -tail delay/U + comp
    for i in tr:
        assert abs(rep2.reward[i] - (rep2.r_latency[i] + rep2.terminal_comp[i])) < 1e-9


class FakeEnv:
    def __init__(self, d_steps, success, failure="success", no_feasible_after=False):
        self.d_steps = list(d_steps)
        self.success = bool(success) if not no_feasible_after else (bool(success) and False)
        self.failure = failure if not self.success else "success"
        if no_feasible_after and self.success is False and failure == "success":
            self.failure = "no_feasible_mec"
        self.no_feasible_after = bool(no_feasible_after)
        self.idx = 0
        self.cumulative_coll_latency_ms = 0.0
        self.step_idx = 0
        self.service_attempt_count = 0
        self.cumulative_energy_j = 0.0
        self.model_selection = np.zeros(10, dtype=int)
        self.nodes = [{"model_type": "small"} for _ in range(10)]

    def step(self, a):
        if a is None:
            # no-feasible terminal extra latency step
            d = self.d_steps[min(self.idx, len(self.d_steps) - 1)] if self.idx < len(self.d_steps) else 0.0
            self.idx += 1
            self.cumulative_coll_latency_ms += d
            self.success = False
            self.failure = "no_feasible_mec"
            return None, True, {}
        d = self.d_steps[self.idx] if self.idx < len(self.d_steps) else 0.0
        self.idx += 1
        self.step_idx += 1
        self.service_attempt_count += 1
        self.cumulative_coll_latency_ms += d
        done = (self.idx >= len(self.d_steps)) and not self.no_feasible_after
        return None, done, {}

    def prepare(self, percept):
        pass
    def clear_cache(self):
        pass
    def perceive(self):
        return {}


def run_fake(d_steps, success, failure="success", algo="sac", no_feasible_initial=False,
             no_feasible_after=False, nstep=False):
    U = D_UPPER_MS
    env = FakeEnv(d_steps, success, failure, no_feasible_after=no_feasible_after)
    # if no_feasible_after: last d step is consumed by env.step(None) after a valid step
    reward = K8BReward(U)
    replay = K8BReplay(4, 10, 100, 1, U)
    ns = K8BNStep(5, replay) if nstep else None
    calls = {"n": 0, "actions_none_at_decision": 0}

    def agent_fn(s, meta):
        calls["n"] += 1
        if no_feasible_initial:
            calls["actions_none_at_decision"] += 1
            return None, None, None
        return 0, None, None

    def next_state_fn(e, p):
        lat = np.array([100.0, 200.0, 300.0] + [500.0] * 7)
        if no_feasible_after:
            return np.ones(4, np.float32), {"feasible_mec_mask": np.zeros(10, np.float32), "coverage_valid_mask": np.ones(10, np.float32), "candidate_service_latency_ms": lat}
        return np.ones(4, np.float32), {"feasible_mec_mask": np.ones(10, np.float32), "coverage_valid_mask": np.ones(10, np.float32), "candidate_service_latency_ms": lat}

    meta = {"feasible_mec_mask": np.zeros(10, np.float32) if no_feasible_initial else np.ones(10, np.float32),
            "coverage_valid_mask": np.ones(10, np.float32),
            "candidate_service_latency_ms": np.array([100.0, 200.0, 300.0] + [500.0]*7)}
    reward.begin_episode()
    stats = run_episode_k8b(env, reward, algo, np.zeros(4, np.float32), meta, {},
                            agent_fn, next_state_fn, nstep=ns, replay=replay)
    reward.end_episode(env.success)
    return env, reward, replay, stats, calls


def test_run_episode_scenarios():
    U = D_UPPER_MS
    # normal success / failure scenarios
    for success in (True, False):
        for d_steps in ([1000.0], [500.0, 1500.0], [1000.0, 2000.0, 3000.0]):
            for algo in ("sac", "td3"):
                env, rw, rep, st, _ = run_fake(d_steps, success, "step_cap" if not success else "success", algo=algo)
                D = sum(d_steps)
                exp = (1.0 - D / U) if success else 0.0
                assert abs(st["ep_r"] - exp) < 1e-10
                assert st["terminal_events"] == 1 and st["terminal_comp_nonzero_events"] == 1
                assert abs(st["success_terminal_reward_sum"] - (1.0 if success else 0.0)) < 1e-10
                assert abs(st["failure_terminal_compensation_sum"] - (0.0 if success else D / U)) < 1e-10
                assert abs(st["buffered_reward_sum"] - exp) < 1e-10
                assert rep.audit()["pass"]
                assert len(rep) >= 1
                assert abs(sum(rep.reward[:len(rep)]) - exp) < 1e-8, (success, d_steps, sum(rep.reward[:len(rep)]), exp)
                assert abs(st["per_step_latency_sum"] - D) < 1e-9
    # no feasible initial: no fabricated transition, failure total reward 0
    for algo, nstep in (("sac", False), ("dqn", True)):
        env, rw, rep, st, calls = run_fake([1000.0], False, "no_feasible_mec", algo=algo,
                                           no_feasible_initial=True, nstep=nstep)
        assert st["no_feasible_initial"] and st["n_transitions"] == 0
        assert len(rep) == 0 and abs(st["ep_r"]) < 1e-10
        assert abs(st["failure_terminal_compensation_sum"] - 1000.0 / U) < 1e-10
        assert calls["actions_none_at_decision"] == 1
    # last valid action leads to no feasible MEC: merge into last transition; no fabricated action
    for algo, nstep in (("sac", False), ("td3", False), ("dqn", True)):
        env, rw, rep, st, calls = run_fake([1000.0, 2000.0], False, "no_feasible_mec", algo=algo,
                                           no_feasible_after=True, nstep=nstep)
        assert st["no_feasible_after_action"] and st["no_feasible_initial"] is False
        assert env.idx == 2  # 1 valid action step + 1 no-feasible terminal step
        assert st["n_transitions"] == 1 and st["n_buffer_terminal"] == 1
        assert abs(st["ep_r"]) < 1e-10
        assert abs(st["buffered_reward_sum"]) < 1e-10
        n = len(rep); assert n >= 1 and rep.audit()["pass"]
        done_rows = np.where(rep.d[:n] > 0.5)[0]
        assert len(done_rows) >= 1
        # terminal tail reward contains compensation once (D_total=3000 -> 3000/U; tail starts at valid action; full episode has one transition due merge)
        assert abs(rep.terminal_comp[done_rows[-1]] - 3000.0 / U) < 1e-9
        assert rep.delay_ms[done_rows[-1]] > 0
        assert abs(rep.reward[done_rows[-1]] - (rep.r_latency[done_rows[-1]] + rep.terminal_comp[done_rows[-1]])) < 1e-9
    # success with no-feasible-after-action branch if env marks success (hypothetical): G=1-D/U
    # (kept simple: verify reward identity directly)
    r = K8BReward(U); r.begin_episode()
    r.step(1000.0, False, False)
    rr, rl, sterm, fcomp, tc = r.step(3000.0, True, True)
    assert abs((rr + (-1000.0 / U)) - (1.0 - 3000.0 / U)) < 1e-12 and sterm == 1.0 and fcomp == 0.0


def main():
    test_reward_monotonic_and_failure_zero()
    test_replay_fixed_reward_and_audit()
    test_nstep_terminal_compensation()
    test_run_episode_scenarios()
    print("ALL_K8B_REWARD_REPLAY_TESTS_PASSED")


if __name__ == "__main__":
    main()
