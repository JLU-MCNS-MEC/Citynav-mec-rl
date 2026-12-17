#!/usr/bin/env python3
"""Unit tests for K8-A reward, eta update, replay raw-delay recompute, and
termination/buffer accounting (section 5.3 + reward checks)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from k8a_common import (  # noqa: E402
    K8AReward, EtaUpdater, K8AReplay, K8ANStep, run_episode_k8a,
    ref_k7d, ref_k8a_fixed, D_UPPER_MS, ETA_INIT_MS, ETA_UPDATE_EVERY,
)

TOL = 1e-9


def close(a, b, tol=1e-7):
    return abs(float(a) - float(b)) <= tol


def test_reward_step_identities():
    U = D_UPPER_MS
    eta = ETA_INIT_MS
    cases = [
        ("success", [120.0, 280.0], True, True, -1),
        ("premature_stop", [90.0, 90.0], False, True, -1),
        ("out_of_bounds", [150.0, 250.0, 310.0], False, True, -1),
        ("step_cap", [100.0] * 20, False, True, -1),
        ("collision", [240.0], False, True, -1),
        ("energy_exhausted", [180.0, 220.0], False, True, -1),
        ("no_feasible_initial", [], False, True, 0),
    ]
    for name, latencies, success, done, _ in cases:
        r = K8AReward(U, eta)
        r.begin_episode()
        cum = 0.0
        total = 0.0
        term_events = 0
        for i, d in enumerate(latencies):
            cum += d
            last = (i == len(latencies) - 1)
            rt, rl, rs, term = r.step(cum, done and last, success if last else False)
            total += rt
            if term > 0:
                term_events += 1
            assert close(rl, -d / U, 1e-12)
            assert close(rt, rl + term, 1e-12)
        if not latencies:
            rt, rl, rs, term = r.step(cum, done, success)
            total += rt
            if term > 0:
                term_events += 1
        S = 1.0 if success else 0.0
        expected = (eta * S - cum) / U
        assert close(total, expected, 1e-12), (name, total, expected)
        assert term_events == (1 if success else 0), (name, term_events)
        comp = r.components(cum, success, eta=eta)
        assert close(comp["episode_return"], expected, 1e-12)
    # last valid decision leads to terminal: term appears exactly once in last step
    r = K8AReward(U, eta); r.begin_episode()
    r1 = r.step(100.0, False, False)
    r2 = r.step(220.0, True, True)
    assert close(r1[0] + r2[0], (eta - 220.0) / U, 1e-12)
    assert r2[3] == eta / U and r1[3] == 0.0
    # failure terminal adds no success reward
    r = K8AReward(U, eta); r.begin_episode()
    t = r.step(400.0, True, False)
    assert t[3] == 0.0 and close(t[0], -400.0 / U, 1e-12)
    # no-feasible-after-action two-step accounting: service step then terminal (no extra latency)
    r = K8AReward(U, eta); r.begin_episode()
    a = r.step(170.0, False, False)
    b = r.step(170.0, True, False)
    assert close(a[0] + b[0], -170.0 / U, 1e-12)
    assert b[3] == 0.0
    print("PASS test_reward_step_identities")


def test_reward_components_and_references():
    r = K8AReward(D_UPPER_MS, 25000.0)
    c = r.components(12000.0, True, eta=25000.0)
    assert close(c["actual_reward"], (25000.0 - 12000.0) / 80000.0, 1e-12)
    assert close(c["delay_sub_reward"], -12000.0 / 80000.0, 1e-12)
    assert close(c["success_sub_reward"], 25000.0 / 80000.0, 1e-12)
    cf = r.components(9000.0, False, eta=25000.0)
    assert close(cf["actual_reward"], -9000.0 / 80000.0, 1e-12)
    assert close(ref_k7d(True, 12000.0), 0.3 + 0.7 * (1 - 12000.0 / 80000.0), 1e-12)
    assert close(ref_k7d(False, 9000.0), 0.7 * (1 - 9000.0 / 80000.0), 1e-12)
    assert close(ref_k8a_fixed(True, 12000.0), (25000.0 - 12000.0) / 80000.0, 1e-12)
    assert close(ref_k8a_fixed(False, 9000.0), -9000.0 / 80000.0, 1e-12)
    # eta finiteness / NaN rejection
    for bad in (float("nan"), float("inf")):
        try:
            r.set_eta(bad)
            raise AssertionError("non-finite eta accepted")
        except ValueError:
            pass
    print("PASS test_reward_components_and_references")


def test_eta_update_schedule_and_zero_sr():
    up = EtaUpdater(25000.0, 500)
    assert up.eta == 25000.0
    events = []
    # block 1: D=30000 each, SR=0.5 -> eta1=60000
    for ep in range(1, 501):
        ev = up.observe_episode(ep, 30000.0, ep % 2 == 0)
        if ev:
            events.append((ep, ev))
    assert len(events) == 1 and events[0][0] == 500
    ev = events[0][1]
    assert close(ev["D_avg_k_ms"], 30000.0, 1e-9)
    assert close(ev["SR_k"], 0.5, 1e-9)
    assert close(ev["eta_before"], 25000.0, 1e-9)
    assert close(ev["eta_next"], 60000.0, 1e-9)
    assert close(up.eta, 60000.0, 1e-9)
    # block 2 uses 60000, D=24000, SR=0.6 -> eta2=40000
    for ep in range(501, 1001):
        ev2 = up.observe_episode(ep, 24000.0, (ep - 500) % 10 < 6)
    assert len(up.history) == 2
    assert close(up.history[-1]["eta_before"], 60000.0, 1e-9)
    assert close(up.history[-1]["SR_k"], 0.6, 1e-9)
    assert close(up.history[-1]["eta_next"], 40000.0, 1e-9)
    assert close(up.eta, 40000.0, 1e-9)
    # block 3 SR=0 must keep previous finite eta and record warning
    for ep in range(1001, 1501):
        ev3 = up.observe_episode(ep, 10000.0, False)
    assert len(up.history) == 3
    assert up.history[-1]["SR_k"] == 0.0
    assert up.history[-1]["eta_next"] == 40000.0
    assert up.history[-1]["warning"] is not None
    assert math.isfinite(up.eta) and up.eta == 40000.0
    assert len(up.anomalies) == 1
    # state roundtrip mid-block
    up2 = EtaUpdater(25000.0, 500)
    for ep in range(1, 801):
        up2.observe_episode(ep, 20000.0, (ep % 3) != 0)
    sd = up2.state_dict()
    up3 = EtaUpdater(20000.0, 500)
    up3.load_state_dict(sd)
    assert up3.eta == up2.eta and up3.block_episodes == 300 and up3.last_episode == 800
    for ep in range(801, 1001):
        eva = up2.observe_episode(ep, 20000.0, (ep % 3) != 0)
        evb = up3.observe_episode(ep, 20000.0, (ep % 3) != 0)
        assert (eva is None) == (evb is None)
        if eva:
            assert close(eva["eta_next"], evb["eta_next"], 1e-12)
    # final block computation recorded
    up4 = EtaUpdater(25000.0, 500)
    for ep in range(1, 5001):
        up4.observe_episode(ep, 25000.0, True)
    assert len(up4.history) == 10 and up4.history[-1]["episode"] == 5000
    assert close(up4.history[-1]["D_avg_k_ms"], 25000.0, 1e-9)
    assert close(up4.history[-1]["eta_next"], 25000.0, 1e-9)
    assert all(math.isfinite(r["eta_next"]) for r in up4.history)
    print("PASS test_eta_update_schedule_and_zero_sr")


def test_replay_recompute_and_audit():
    U = D_UPPER_MS
    rep = K8AReplay(4, 3, 16, 123, d_upper=U)
    # 1: nonterminal, delay 200, eta 25000
    rep.add_transition(np.ones(4, np.float32), np.ones(3, np.float32), 0,
                       np.zeros(4, np.float32), np.zeros(3, np.float32), False,
                       200.0, 0.0, 25000.0, -200.0 / U)
    # 2: terminal failure, delay 100
    rep.add_transition(np.ones(4, np.float32), np.ones(3, np.float32), 1,
                       np.zeros(4, np.float32), np.zeros(3, np.float32), True,
                       100.0, 0.0, 25000.0, -100.0 / U)
    # 3: terminal success, delay 300, eta 25000
    rep.add_transition(np.ones(4, np.float32), np.ones(3, np.float32), 2,
                       np.zeros(4, np.float32), np.zeros(3, np.float32), True,
                       300.0, 1.0, 25000.0, (-300.0 + 25000.0) / U)
    assert rep.succ_term[0] == 0 and rep.succ_term[1] == 0 and rep.succ_term[2] == 1
    assert rep.audit()["ok"]
    rep.set_eta(40000.0)
    r_new = rep.resampled_rewards(np.array([0, 1, 2], dtype=int))
    assert close(r_new[0], -200.0 / U, 1e-8)  # nonterminal independent of eta
    assert close(r_new[1], -100.0 / U, 1e-8)
    assert close(r_new[2], (-300.0 + 40000.0) / U, 1e-8)
    # historical collected reward unchanged
    assert close(rep.r_collected[2], (-300.0 + 25000.0) / U, 1e-9)
    # change eta back -> same as collection
    rep.set_eta(25000.0)
    r_back = rep.resampled_rewards(np.array([0, 1, 2], dtype=int))
    assert close(r_back[2], rep.r_collected[2], 1e-8)
    # sample returns tensors and recomputed reward
    rep.set_eta(30000.0)
    s, m, a, r, s2, m2, d = rep.sample(64, "cpu")
    assert r.numpy().dtype == np.float32
    vals = [float(x) for x in r.numpy()]
    expected_vals = [-200.0 / U, -100.0 / U, (-300.0 + 30000.0) / U]
    assert all(any(abs(v - e) < 1e-6 for e in expected_vals) for v in vals)
    assert all(any(abs(v - e) < 1e-6 for v in vals) for e in expected_vals)
    # invalid transitions rejected
    try:
        rep.add_transition(np.ones(4, np.float32), np.ones(3, np.float32), 0,
                           np.zeros(4, np.float32), np.zeros(3, np.float32),
                           False, 50.0, 1.0, 25000.0, 0.0)
        raise AssertionError("nonterminal success_term accepted")
    except ValueError:
        pass
    # state dict save/load roundtrip
    sd = rep.state_dict()
    rep2 = K8AReplay(4, 3, 16, 999, d_upper=U)
    rep2.load_state_dict(sd)
    assert rep2.size == rep.size and rep2.eta_current == rep.eta_current
    assert np.allclose(rep2.delay_ms[:rep.size], rep.delay_ms[:rep.size])
    assert np.allclose(rep2.resampled_rewards(), rep.resampled_rewards())
    print("PASS test_replay_recompute_and_audit")


def test_nstep_replay_raw_delay():
    U = D_UPPER_MS
    rep = K8AReplay(4, 3, 64, 7, d_upper=U)
    ns = K8ANStep(2, rep)
    eta = 25000.0
    # 3-step episode ending success: steps delays 10, 20, 30; rewards -d/U
    s = np.zeros(4, np.float32); m = np.ones(3, np.float32)
    eta_col = eta

    def rstep(d):
        return -d / U

    ns.add(s, m, 0, 10.0, rstep(10.0), False, False, s, m, eta_col)
    assert rep.size == 0 and len(ns.buf) == 1
    ns.add(s, m, 0, 20.0, rstep(20.0), False, False, s, m, eta_col)
    # len(buf)>=2 -> one 2-step nonterminal transition
    assert rep.size == 1
    assert rep.d[0] == 0.0 and rep.succ_term[0] == 0.0
    assert close(rep.delay_ms[0], 30.0, 1e-12)
    assert close(rep.r_collected[0], -30.0 / U, 1e-12)
    # terminal success step with bonus
    ns.add(s, m, 0, 30.0, -30.0 / U + eta / U, True, True, s, m, eta_col)
    # terminal flush emits tails starting at step2 and step3 (2 transitions)
    assert rep.size == 3
    for i in range(1, 3):
        assert rep.d[i] == 1.0 and rep.succ_term[i] == 1.0
    assert close(rep.delay_ms[1], 50.0, 1e-12)  # 20+30
    assert close(rep.delay_ms[2], 30.0, 1e-12)
    assert close(rep.r_collected[1], (-50.0 + eta) / U, 1e-8)
    assert close(rep.r_collected[2], (-30.0 + eta) / U, 1e-8)
    assert rep.audit()["ok"]
    # recompute at new eta changes only terminal success tails
    rep.set_eta(40000.0)
    rr = rep.resampled_rewards()
    assert close(rr[0], -30.0 / U, 1e-6)
    assert close(rr[1], (-50.0 + 40000.0) / U, 1e-6)
    assert close(rr[2], (-30.0 + 40000.0) / U, 1e-6)
    assert len(ns.buf) == 0
    print("PASS test_nstep_replay_raw_delay")


class FakeEnv:
    def __init__(self, actions):
        # actions: list of dicts for each env.step(a) call:
        #  {"delta": d_ms, "done": bool, "success": bool, "failure": str}
        self.actions = list(actions)
        self.cumulative_coll_latency_ms = 0.0
        self.cumulative_energy_j = 0.0
        self.step_idx = 0
        self.success = False
        self.failure = None
        self.done = False
        self.service_attempt_count = 0
        self.min_dist = 1.0
        self.call = 0

    def prepare(self, p):
        pass

    def clear_cache(self):
        pass

    def perceive(self):
        return {"dummy": True}

    def step(self, a):
        if a is None:
            self.done = True
            self.success = False
            self.failure = "no_feasible_mec"
            return None, True, {}
        spec = self.actions[self.call]
        self.call += 1
        self.cumulative_coll_latency_ms += spec["delta"]
        self.step_idx += 1
        self.service_attempt_count += 1
        self.done = bool(spec.get("done", False))
        self.success = bool(spec.get("success", False))
        self.failure = spec.get("failure", "success" if self.success else "out_of_bounds")
        return None, self.done, {}


def _meta(feasible=True):
    return {"feasible_mec_mask": np.ones(10, np.float32) * (1.0 if feasible else 0.0),
            "coverage_valid_mask": np.ones(10, np.float32),
            "candidate_service_latency_ms": np.ones(10, np.float64) * 100.0}


def test_episode_buffer_termination_cases():
    U = D_UPPER_MS; eta = 25000.0
    # normal success terminal
    env = FakeEnv([{"delta": 100.0, "done": False},
                   {"delta": 200.0, "done": True, "success": True, "failure": "success"}])
    reward = K8AReward(U, eta); reward.begin_episode()
    rep = K8AReplay(4, 10, 16, 1, d_upper=U)
    steps = [{"s": 0}, {"s": 1}]

    def agent(s, meta):
        return (0, None, None)

    def next_state(e, p):
        return np.ones(4, np.float32), _meta(True)

    stats = run_episode_k8a(env, reward, "sac", np.zeros(4, np.float32),
                            _meta(True), {"dummy": 1}, agent, next_state,
                            replay=rep)
    expected = (eta - 300.0) / U
    assert close(stats["ep_r"], expected, 1e-12)
    assert stats["n_transitions"] == 2 and stats["n_buffer_terminal"] == 1
    assert stats["terminal_bonus_count"] == 1
    assert close(stats["buffered_reward_sum"], stats["ep_r"], 1e-12)
    assert rep.size == 2
    assert rep.d[0] == 0 and rep.succ_term[0] == 0
    assert rep.d[1] == 1 and rep.succ_term[1] == 1
    assert close(rep.delay_ms[0], 100.0) and close(rep.delay_ms[1], 200.0)
    assert rep.audit()["ok"]
    # failure termination (premature stop) -> no success bonus and no success flag
    env = FakeEnv([{"delta": 120.0, "done": False},
                   {"delta": 80.0, "done": True, "success": False, "failure": "premature_stop"}])
    reward = K8AReward(U, eta); reward.begin_episode()
    rep = K8AReplay(4, 10, 16, 2, d_upper=U)
    def next_state2(e, p):
        return np.ones(4, np.float32), _meta(True)
    stats = run_episode_k8a(env, reward, "sac", np.zeros(4, np.float32),
                            _meta(True), {"dummy": 1}, agent, next_state2, replay=rep)
    assert close(stats["ep_r"], -200.0 / U, 1e-12)
    assert stats["terminal_bonus_count"] == 0
    assert rep.size == 2 and rep.d[1] == 1 and rep.succ_term[1] == 0
    assert close(rep.r_collected[1], -80.0 / U, 1e-12)
    # no feasible initial: no fabricated transition
    class NoFeasEnv(FakeEnv):
        def step(self, a):
            self.done = True; self.success = False; self.failure = "no_feasible_mec"
            return None, True, {}
    env = NoFeasEnv([])
    reward = K8AReward(U, eta); reward.begin_episode()
    rep = K8AReplay(4, 10, 16, 3, d_upper=U)
    def agent_none(s, meta):
        return (None, None, None)
    def next_state3(e, p):
        return np.ones(4, np.float32), _meta(True)
    stats = run_episode_k8a(env, reward, "sac", np.zeros(4, np.float32),
                            _meta(False), {"dummy": 1}, agent_none, next_state3, replay=rep)
    assert stats["no_feasible_initial"] and rep.size == 0
    assert close(stats["ep_r"], 0.0, 1e-12)
    assert stats["n_transitions"] == 0
    # no feasible after action: merge terminal into last real valid transition
    env = FakeEnv([{"delta": 150.0, "done": False}])
    reward = K8AReward(U, eta); reward.begin_episode()
    rep = K8AReplay(4, 10, 16, 4, d_upper=U)
    state_calls = {"n": 0}
    def next_state4(e, p):
        state_calls["n"] += 1
        return np.ones(4, np.float32), _meta(False)
    stats = run_episode_k8a(env, reward, "sac", np.zeros(4, np.float32),
                            _meta(True), {"dummy": 1}, agent, next_state4, replay=rep)
    assert stats["no_feasible_after_action"] and rep.size == 1
    assert rep.d[0] == 1 and rep.succ_term[0] == 0
    assert close(rep.delay_ms[0], 150.0, 1e-12)
    assert close(stats["ep_r"], -150.0 / U, 1e-12)
    assert close(stats["buffered_reward_sum"], stats["ep_r"], 1e-12)
    assert rep.audit()["ok"]
    print("PASS test_episode_buffer_termination_cases")


def main():
    tests = [test_reward_step_identities, test_reward_components_and_references,
             test_eta_update_schedule_and_zero_sr, test_replay_recompute_and_audit,
             test_nstep_replay_raw_delay, test_episode_buffer_termination_cases]
    for t in tests:
        t()
    print("ALL_K8A_REWARD_REPLAY_ETA_TESTS_PASSED")


if __name__ == "__main__":
    main()
