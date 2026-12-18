#!/usr/bin/env python3
"""K9-C unit tests: direct single-step reward identity, step telescoping, failure zero,
terminal once, T=0/no-feasible handling, all termination scenarios x DQN/DDPG/SAC,
DQN n-step terminal inclusion, DDPG/SAC replay actual reward, refs A/C."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K9C = HERE.parent
REPO = K9C.parents[5]
for p in [K9C / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k9c_common import (K9CReward, K9CReplay, K9CNStep, run_episode_k9c,
                        ref_k9c, ref_k9a, D_REF_MS, K9C_BETA)
ALGOS = ["dqn", "ddpg", "sac"]

def meta(feasible=True, lat=100.0):
    m = [1.0]*10 if feasible else [0.0]*10
    return {"feasible_mec_mask": np.asarray(m, np.float32),
            "coverage_valid_mask": np.asarray([1.0]*10, np.float32),
            "candidate_service_latency_ms": np.asarray([lat + i for i in range(10)], np.float64)}

class FakeEnv:
    def __init__(self, scenario, delays=(100.0, 200.0, 300.0, 400.0, 500.0, 600.0), none_delay=0.0):
        self.scenario = scenario; self.delays = list(delays); self.none_delay = float(none_delay)
        self.cumulative_coll_latency_ms = 0.0; self.success = False; self.failure = None
        self.terminated_reason = ""; self.step_idx = 0; self.action_count = 0
        self.service_attempt_count = 0; self.completed_inference_count = 0
        self.cumulative_energy_j = 0.0; self.model_selection = np.zeros(10, np.int64)
        self.nodes = [{"model_type": "small"} for _ in range(10)]
        self.done = False; self.none_called = 0
    def start(self, task): pass
    def perceive(self): return {"k": self.action_count}
    def prepare(self, p): pass
    def clear_cache(self): pass
    def step(self, a):
        if a is None:
            self.none_called += 1; self.service_attempt_count += 1
            self.cumulative_coll_latency_ms += self.none_delay
            self.success = False
            self.failure = "no_feasible_mec" if self.scenario in ("no_feasible_initial", "no_feasible_after_action") else "invalid"
            self.terminated_reason = self.failure; self.done = True
            return None, True, {}
        i = self.action_count; self.action_count += 1; self.step_idx = self.action_count
        self.service_attempt_count += 1; self.completed_inference_count += 1
        self.cumulative_coll_latency_ms += float(self.delays[min(i, len(self.delays)-1)])
        self.cumulative_energy_j += 1.0
        if self.scenario == "success":
            if self.action_count >= 3: self.success = True; self.failure = "success"; self.terminated_reason = "success"; self.done = True
        elif self.scenario == "failure_premature":
            if self.action_count >= 2: self.success = False; self.failure = "premature_stop"; self.terminated_reason = self.failure; self.done = True
        elif self.scenario == "failure_oob":
            if self.action_count >= 1: self.success = False; self.failure = "out_of_bounds"; self.terminated_reason = self.failure; self.done = True
        elif self.scenario == "failure_step_cap":
            if self.action_count >= 5: self.success = False; self.failure = "step_cap"; self.terminated_reason = self.failure; self.done = True
        elif self.scenario == "failure_collision":
            if self.action_count >= 2: self.success = False; self.failure = "collision"; self.terminated_reason = self.failure; self.done = True
        elif self.scenario == "failure_energy":
            if self.action_count >= 2: self.success = False; self.failure = "energy_budget_exhausted"; self.terminated_reason = self.failure; self.done = True
        elif self.scenario in ("no_feasible_after_action", "no_feasible_initial"):
            self.done = False
        else: raise ValueError(self.scenario)
        return a, self.done, {}

def make_agent_fn():
    def _fn(s_cur, m_cur):
        if not np.any(np.asarray(m_cur["feasible_mec_mask"]) > 0.5): return None, None, None
        return 1, -0.5, 0.25
    return _fn

def make_next_state_fn(scenario, state_dim):
    def _fn(env_, p):
        if scenario == "no_feasible_after_action" and env_.action_count >= 1:
            return np.ones(state_dim, np.float32), meta(False)
        return np.ones(state_dim, np.float32), meta(True)
    return _fn

def test_task_and_step_formulas():
    rw = K9CReward()
    for D in [0.0, 40.0, 120.0, 400.0, 800.0, 1600.0]:
        for T in [0, 1, 2, 5, 10]:
            c = D/(T*D_REF_MS) if T > 0 else 0.0
            for S in (False, True):
                comp = rw.components(D, T, S)
                exp = (1.0 - c) if S else 0.0
                assert abs(comp["training_reward"] - exp) < 1e-14
                assert abs(comp["k9c_reference_reward"] - exp) < 1e-14
                assert abs(comp["r_ref_c"] - exp) < 1e-14
                assert abs(comp["k9a_reference_reward"] - ((1.0-0.7*c) if S else 0.0)) < 1e-14
                assert abs(ref_k9c(S,D,T) - exp) < 1e-14
                assert abs(ref_k9a(S,D,T) - comp["k9a_reference_reward"]) < 1e-14
                assert comp["fixed_success_reward"] == 0.0
                assert abs(comp["step_latency_feedback_sum"] + comp["success_terminal_reward"] + comp["failure_terminal_compensation"] - exp) < 1e-14
                if S:
                    assert abs(comp["success_terminal_reward"] - 1.0) < 1e-14 and comp["failure_terminal_compensation"] == 0.0
                    assert abs(comp["success_conditional_latency_reward"] - (1.0-c)) < 1e-14
                else:
                    assert comp["success_terminal_reward"] == 0.0
                    assert abs(comp["failure_terminal_compensation"] - c) < 1e-14
                    assert exp == 0.0 and comp["success_conditional_latency_reward"] is None
    # success telescope
    rw.begin_episode(); D = 0.0; total = rl_sum = st_sum = fc_sum = 0.0
    for t, d in enumerate([100.0, 250.0, 150.0], 1):
        D += d; done = (t == 3)
        r, rl, st, fc, tc, cnew = rw.step(D, t, done, done)
        total += r; rl_sum += rl; st_sum += st; fc_sum += fc
        assert abs(cnew - D/(t*D_REF_MS)) < 1e-14
    cT = D/(3*D_REF_MS)
    assert abs(total - (1.0 - cT)) < 1e-13
    assert abs((rl_sum + st_sum + fc_sum) - total) < 1e-13
    assert abs(st_sum - 1.0) < 1e-13 and fc_sum == 0.0
    # failure telescope
    rw.begin_episode(); D = 0.0; total = rl_sum = st_sum = fc_sum = 0.0
    for t, d in enumerate([90.0, 410.0], 1):
        D += d; done = (t == 2)
        r, rl, st, fc, tc, c = rw.step(D, t, done, False); total += r; rl_sum += rl; st_sum += st; fc_sum += fc
    assert abs(total) < 1e-13 and abs(rl_sum + fc_sum) < 1e-13 and st_sum == 0.0
    assert abs(fc_sum - (500.0/(2*400.0))) < 1e-13
    # T=0 initial no feasible no division
    rw.begin_episode(); r, rl, st, fc, tc, c = rw.step(0.0, 0, True, False)
    assert r == rl == st == fc == tc == c == 0.0
    # decreasing average latency positive step feedback is allowed
    rw.begin_episode()
    r1, rl1, *_ = rw.step(400.0, 1, False, False)  # c1=1.0 -> rl=-1
    r2, rl2, *_ = rw.step(450.0, 2, False, False)  # c2=0.5625 -> rl=+0.4375
    assert rl1 < 0 and rl2 > 0
    print("PASS formulas/telescoping/reference-C-A/failure-zero/T=0/positive-step-feedback", flush=True)

def run_fake(scenario, algo, state_dim=16):
    reward = K9CReward(); reward.begin_episode()
    replay = K9CReplay(state_dim, 10, 5000, 7, D_REF_MS, 1.0)
    nstep = K9CNStep(5, replay) if algo == "dqn" else None
    env = FakeEnv(scenario)
    meta0 = meta(False if scenario == "no_feasible_initial" else True)
    s = np.zeros(state_dim, np.float32)
    stats = run_episode_k9c(env, reward, algo, s, meta0, env.perceive(),
                            make_agent_fn(), make_next_state_fn(scenario, state_dim),
                            nstep=nstep, replay=replay)
    return env, reward, stats, replay, nstep

def test_all_scenarios_all_algos():
    scenarios = ["success", "failure_premature", "failure_oob", "failure_step_cap", "failure_collision",
                 "failure_energy", "no_feasible_after_action", "no_feasible_initial"]
    total = 0
    for scenario in scenarios:
        for algo in ALGOS:
            env, reward, stats, replay, nstep = run_fake(scenario, algo)
            D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); S = bool(env.success)
            c = (D/(T*D_REF_MS)) if T > 0 else 0.0
            comp = reward.components(D, T, S)
            ep_r = stats["ep_r"]; expected = comp["training_reward"]
            assert abs(ep_r - expected) < 1e-9, (scenario, algo, ep_r, expected)
            assert abs(ref_k9c(S,D,T) - comp["k9c_reference_reward"]) < 1e-12
            assert abs(ref_k9a(S,D,T) - comp["k9a_reference_reward"]) < 1e-12
            assert abs((stats["r_lat_sum"] + stats["success_terminal_reward_sum"] + stats["failure_terminal_compensation_sum"]) - ep_r) < 1e-10
            assert stats["terminal_events"] == 1
            assert T == stats["n_service_events"] == env.completed_inference_count
            assert abs(stats["r_lat_sum"] - comp["step_latency_feedback_sum"]) < 1e-9
            if S:
                assert abs(stats["success_terminal_reward_sum"] - 1.0) < 1e-9
                assert stats["failure_terminal_compensation_sum"] == 0.0
                assert ep_r >= 0 or abs(D/(T*D_REF_MS)) > 1.0  # c can exceed 1 if latency >400*T? allow negative reward formula but success expected >=0 if c<=1
            else:
                assert abs(ep_r) < 1e-12, (scenario, algo, ep_r)
                assert stats["success_terminal_reward_sum"] == 0.0
                assert abs(stats["failure_terminal_compensation_sum"] - c) < 1e-9
            if scenario == "no_feasible_initial":
                assert stats["no_feasible_initial"] and stats["n_transitions"] == 0 and not S and T == 0
                assert abs(ep_r) < 1e-12 and env.none_called == 1
            elif scenario == "no_feasible_after_action":
                assert stats["no_feasible_after_action"] and env.action_count == 1 and stats["n_transitions"] == 1
                assert not S and T == 1 and abs(ep_r) < 1e-12 and env.none_called == 1
            else:
                assert abs(stats["buffered_reward_sum"] - ep_r) < 1e-9
                assert stats["n_transitions"] == T == env.action_count
            audit = replay.audit(); assert audit["pass"], (scenario, algo, audit)
            if algo == "dqn":
                assert len(nstep.buf) == 0
            else:
                assert replay.size == (0 if scenario == "no_feasible_initial" else env.action_count)
                if replay.size > 0:
                    assert int(np.sum(replay.d[:replay.size] > 0.5)) == 1
                    assert abs(float(np.sum(replay.reward[:replay.size])) - ep_r) < 1e-9
            total += 1
    print(f"PASS scenarios/algos combos={total}", flush=True)

def test_replay_and_nstep():
    rp = K9CReplay(8, 10, 100, 3, D_REF_MS, 1.0)
    s = np.zeros(8, np.float32); m = meta(True)["feasible_mec_mask"]
    # nonterminal
    rp.add_transition(s, m, 1, s, m, False, 100.0, -0.1, 0.0, 0.0, False, -0.1, 150.0, 1)
    # success terminal: rl=0.05, tc=1.0
    rp.add_transition(s, m, 1, s, m, True, 100.0, 0.05, 1.0, 0.0, True, 1.05, 250.0, 2)
    # failure terminal: c_T=300/(2*400)=0.375, rl=-0.2, fc=0.375, tc=0.375, reward=0.175? wait sum of that transition alone isn't 0 because earlier rl
    rp.add_transition(s, m, 1, s, m, True, 100.0, -0.2, 0.375, 0.375, False, 0.175, 300.0, 2)
    a = rp.audit(); assert a["pass"], a
    # sample returns stored reward unchanged
    rp.rng = np.random.default_rng(1)
    sb, mb, ab, rb, s2, m2, db = rp.sample(3, device="cpu")
    # Note rng may not pick all rows; check reward identity directly
    assert np.allclose(rp.reward[:3], [rp.r_latency[i] + rp.terminal_comp[i] for i in range(3)])
    # reject bad terminal
    try:
        rp.add_transition(s, m, 1, s, m, True, 100.0, -0.2, 0.5, 0.5, False, 0.3, 300.0, 2)
        raise AssertionError("should reject wrong failure comp")
    except ValueError: pass
    # DQN n-step terminal inclusion: terminal appended to all suffixes, exhausted buffer
    replay = K9CReplay(8, 10, 100, 4, D_REF_MS, 1.0); ns = K9CNStep(5, replay)
    ns.add(s, m, 1, 100.0, -0.2, 0.0, 0.0, False, False, s, m, -0.2, 150.0, 1)
    ns.add(s, m, 1, 100.0, -0.1, 0.0, 0.0, False, False, s, m, -0.1, 250.0, 2)
    ns.add(s, m, 1, 100.0, 0.15, 1.0, 0.0, True, True, s, m, 1.15, 350.0, 3)
    assert len(ns.buf) == 0 and replay.size == 3
    assert replay.audit()["pass"]
    # 3 suffix transitions all terminal; reward sums: row0 -0.2-0.1+0.15+1 = .85; row1 -.1+.15+1=1.05; row2 .15+1=1.15
    assert np.allclose(replay.reward[:3], [0.85, 1.05, 1.15], atol=1e-12), replay.reward[:3]
    assert np.all(replay.d[:3] > 0.5)
    # failure suffix terminal: total c_T = 350/(2*400)=0.4375
    replay2 = K9CReplay(8, 10, 100, 4, D_REF_MS, 1.0); ns2 = K9CNStep(5, replay2)
    ns2.add(s, m, 1, 100.0, -0.1, 0.0, 0.0, False, False, s, m, -0.1, 150.0, 1)
    ns2.add(s, m, 1, 200.0, -0.3, 0.4375, 0.4375, False, True, s, m, 0.1375, 350.0, 2)
    assert replay2.audit()["pass"]
    rc = replay2.r_latency[:2] + replay2.terminal_comp[:2]
    assert np.allclose(rc, [0.0375, 0.1375], atol=1e-12), rc
    print("PASS replay stored actual rewards, rejection, DQN n-step includes terminal", flush=True)

def test_k9a_offline_reference():
    # K9-A reference offline recomputation check from sample raw values
    for S in (0, 1):
        assert ref_k9c(S, 300.0, 2) == (1.0 - 300.0/(2*400.0) if S else 0.0)
        assert ref_k9a(S, 300.0, 2) == (1.0 - 0.7*300.0/(2*400.0) if S else 0.0)
    print("PASS offline K9-A/K9-C reference formulas", flush=True)

def main():
    test_task_and_step_formulas()
    test_all_scenarios_all_algos()
    test_replay_and_nstep()
    test_k9a_offline_reference()
    print("ALL_K9C_REWARD_REPLAY_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
