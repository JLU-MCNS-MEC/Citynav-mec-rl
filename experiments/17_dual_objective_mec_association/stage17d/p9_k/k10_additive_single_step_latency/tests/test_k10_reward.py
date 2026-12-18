#!/usr/bin/env python3
"""K10 unit tests: K10-A/B additive rewards, history SR, zero-service rules,
step-sum identities, all termination scenarios x DQN/DDPG/SAC, replay/n-step,
unified references, no leakage, extreme cases."""
from __future__ import annotations
import math, sys
from collections import deque
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; REPO = K10.parents[4]
for p in [K10 / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k10_common import (K10Reward, K10Replay, K10NStep, run_episode_k10,
                        ref_k10a, ref_k9a, ref_k9c, sr_estimate,
                        k10_history_effective, k10_denominator_ms,
                        D_REF_MS, K10_ALPHA, K10_BETA, CONFIGS)
ALGOS = ["dqn", "ddpg", "sac"]; CONFIG_NAMES = ["K10-A", "K10-B"]

def hit(k, n, maxlen=100):
    # construct a deque of length n with k successes; extra zeros to maxlen if n=100 handled by caller
    return deque([1] * k + [0] * (n - k), maxlen=maxlen)

def test_math_examples_and_denominators():
    # K10-A explicit: L=150ms, T=10 D=1500
    rw = K10Reward("K10-A"); rw.begin_episode()
    cS = rw.components(1500.0, 10, True); cF = rw.components(1500.0, 10, False)
    assert abs(cS["training_reward"] - 0.6625) < 1e-12, cS
    assert abs(cF["training_reward"] - 0.5625) < 1e-12, cF
    assert abs(cS["training_reward"] - cF["training_reward"] - 0.1) < 1e-12
    assert abs(cS["success_reward_component"] - 0.1) < 1e-12 and cS["success_reward_component"] == cS["success_reward_component"]
    assert cF["success_reward_component"] == 0.0
    assert abs(cS["latency_reward_component"] - 0.5625) < 1e-12
    assert abs(cS["step_latency_feedback_sum"] + cS["terminal_reward_component"] - cS["training_reward"]) < 1e-12
    # K10-B explicit H=0.5: history 50 ones / 100 tasks -> raw=(50+10)/(100+20)=0.5; B=300; L=150
    rwB = K10Reward("K10-B"); rwB.hist = hit(50, 100); raw = rwB.begin_episode()
    assert abs(raw - 0.5) < 1e-12 and abs(rwB.history_sr_clipped - 0.5) < 1e-12
    assert abs(rwB.latency_denominator_ms - 300.0) < 1e-12
    bS = rwB.components(150.0, 1, True); bF = rwB.components(150.0, 1, False)
    assert abs(bS["training_reward"] - 0.55) < 1e-12, bS
    assert abs(bF["training_reward"] - 0.45) < 1e-12, bF
    assert abs(bS["training_reward"] - bF["training_reward"] - 0.1) < 1e-12
    # H sweep 0.2..1.0 via helper and via reachable clipped histories
    for H in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        B = k10_denominator_ms(H, 0.5)
        assert abs(B - 200.0 * (1.0 + H)) < 1e-12, (H, B)
        Heff = k10_history_effective(H, 0.5); assert abs(Heff - (0.5 + 0.5 * H)) < 1e-12
        # direct formula check for L=150
        Gs = 0.1 + 0.9 * (1.0 - 150.0 / B); Gf = 0.9 * (1.0 - 150.0 / B)
        assert abs((Gs - Gf) - 0.1) < 1e-12
        if H <= 0.9:
            # choose n=100, sum = H*120 - 10 -> integer when H multiples of .1 as listed
            k = int(round(H * 120 - 10)); assert 0 <= k <= 100
            r = K10Reward("K10-B"); r.hist = hit(k, 100); r.begin_episode()
            assert abs(r.history_sr_raw - H) < 1e-9, (H, r.history_sr_raw)
            assert abs(r.latency_denominator_ms - B) < 1e-9
            cs = r.components(150.0, 1, True); cf = r.components(150.0, 1, False)
            assert abs(cs["training_reward"] - Gs) < 1e-9 and abs(cf["training_reward"] - Gf) < 1e-9
    # clip behavior
    r0 = K10Reward("K10-B"); r0.begin_episode()
    assert abs(r0.history_sr_raw - 0.5) < 1e-12 and abs(r0.history_sr_clipped - 0.5) < 1e-12 and abs(r0.latency_denominator_ms - 300.0) < 1e-12
    rmin = K10Reward("K10-B"); rmin.hist = hit(0, 100); raw = rmin.begin_episode()
    assert abs(raw - (10.0 / 120.0)) < 1e-12 and abs(rmin.history_sr_clipped - 0.2) < 1e-12 and abs(rmin.latency_denominator_ms - 240.0) < 1e-12
    rmax = K10Reward("K10-B"); rmax.hist = hit(100, 100); raw = rmax.begin_episode()
    assert abs(raw - (110.0 / 120.0)) < 1e-12 and abs(rmax.history_sr_clipped - 110.0 / 120.0) < 1e-12
    assert abs(rmax.latency_denominator_ms - 200.0 * (1.0 + 110.0 / 120.0)) < 1e-12
    # different service steps same L same reward (T=10/50/100 each d_step=150)
    for cfg in CONFIG_NAMES:
        for S in (False, True):
            vals = []
            for T in (10, 50, 100):
                r = K10Reward(cfg)
                if cfg == "K10-B": r.hist = hit(50, 100)
                r.begin_episode(); D = 150.0 * T
                for t in range(1, T + 1):
                    rr, rl, term, c = r.step(150.0 * t, t, t == T, S)
                comp = r.components(D, T, S)
                vals.append((rr, comp["training_reward"]))
            assert max(abs(v - vals[0][0]) for v, _ in vals) < 1e-12
            assert max(abs(v - vals[0][1]) for _, v in vals) < 1e-12
    print("PASS math examples / H sweep / different steps same L / diff .1", flush=True)

def test_step_identities_random():
    rng = np.random.default_rng(20261218)
    for cfg in CONFIG_NAMES:
        for S in (True, False):
            for i in range(1000):
                r = K10Reward(cfg)
                if cfg == "K10-B" and i % 2 == 0:
                    n = int(rng.integers(0, 101)); k = int(rng.integers(0, n + 1)) if n else 0
                    r.hist = hit(k, n)
                r.begin_episode(); T = int(rng.integers(1, 80))
                delays = rng.uniform(1.0, 900.0, size=T)  # includes extreme high latency -> negative rewards allowed
                D = 0.0; rl_sum = 0.0; term_sum = 0.0; ep_sum = 0.0
                for t in range(1, T + 1):
                    # randomly insert a nonterminal no-service step (same D/T)
                    if rng.random() < 0.15:
                        rr, rl, term, c = r.step(D, t - 1, False, False)
                        assert rr == rl == term == 0.0
                    D += float(delays[t - 1])
                    rr, rl, term, c = r.step(D, t, t == T, S)
                    ep_sum += rr; rl_sum += rl; term_sum += term; last_rr = rr
                comp = r.components(D, T, S)
                assert abs(ep_sum - comp["training_reward"]) < 1e-6
                assert abs(rl_sum + term_sum - ep_sum) < 1e-6
                assert abs(rl_sum - comp["step_latency_feedback_sum"]) < 1e-6
                assert abs(ref_k10a(S, D, T) - comp["r_ref_A"]) < 1e-12
                assert abs(ref_k9a(S, D, T) - comp["r_ref_9A"]) < 1e-12
                assert abs(ref_k9c(S, D, T) - comp["r_ref_9C"]) < 1e-12
    print("PASS 1000 random trajectories x success/failure x K10-A/B step-sum identity", flush=True)

def test_zero_service_and_history_rules():
    for cfg in CONFIG_NAMES:
        r = K10Reward(cfg); r.begin_episode()
        if cfg == "K10-B":
            H0 = r.history_sr_raw; B0 = r.latency_denominator_ms
        rr, rl, term, c = r.step(0.0, 0, True, False)
        assert rr == rl == term == c == 0.0
        comp = r.components(0.0, 0, False)
        assert comp["training_reward"] == 0.0 and comp["L_T_ms"] is None
        assert comp["r_ref_A"] == comp["r_ref_9A"] == comp["r_ref_9C"] == 0.0
        assert comp["success_reward_component"] == comp["latency_reward_component"] == comp["terminal_reward_component"] == 0.0
        # step after terminal rejected
        try:
            r.step(0.0, 0, True, False); raise AssertionError("terminal second call accepted")
        except ValueError: pass
        # success with T=0 invalid
        r2 = K10Reward(cfg); r2.begin_episode()
        try:
            r2.step(0.0, 0, True, True); raise AssertionError("T=0 success accepted")
        except ValueError: pass
        # nonterminal no-service steps before terminal no service
        r3 = K10Reward(cfg); r3.begin_episode()
        a = r3.step(0.0, 0, False, False); b = r3.step(0.0, 0, False, False); d = r3.step(0.0, 0, True, False)
        assert a[0] == b[0] == d[0] == 0.0
    # history no leakage and fixed during episode + separate windows
    rA = K10Reward("K10-B"); rA.hist = hit(40, 100); H_start = rA.begin_episode()
    raw0, clip0, B0 = rA.history_sr_raw, rA.history_sr_clipped, rA.latency_denominator_ms
    rB = K10Reward("K10-B"); rB.hist = hit(80, 100); HB = rB.begin_episode()
    assert abs(H_start - 50.0/120.0) < 1e-12 and abs(HB - 0.75) < 1e-12
    for t in range(1, 5):
        rA.step(100.0 * t, t, t == 4, True)
        assert rA.history_sr_raw == raw0 and rA.history_sr_clipped == clip0 and rA.latency_denominator_ms == B0
    assert rB.history_sr_raw == HB  # other instance untouched
    rA.end_episode(True)
    assert len(rA.hist) == 100 and rA.hist[-1] == 1
    # next episode sees updated window, current task not used before end_episode
    H_next = rA.begin_episode()
    old_sum = sum(hit(40, 100)); new_sum = old_sum - 1 + 1  # drop oldest? hit list oldest=1 -> appended success -> same sum!
    # build clear case: hist all 0s -> success -> next H raw changes
    rC = K10Reward("K10-B"); rC.hist = hit(0, 100); h1 = rC.begin_episode(); assert abs(h1 - 10/120) < 1e-12
    rC.step(150.0, 1, True, True); assert rC.history_sr_raw == h1
    rC.end_episode(True); h2 = rC.begin_episode(); assert abs(h2 - 11/120) < 1e-12
    # K10-A lambda=0 denominator fixed 400 regardless of history
    rAf = K10Reward("K10-A"); rAf.hist = hit(0, 100); rAf.begin_episode()
    assert rAf.latency_denominator_ms == 400.0 and rAf.history_sr_effective == 1.0
    print("PASS zero-service / no-leak / fixed within episode / independent windows", flush=True)

def meta(feasible=True, lat=100.0):
    return {"feasible_mec_mask": np.asarray([1.0] * 10 if feasible else [0.0] * 10, np.float32),
            "coverage_valid_mask": np.asarray([1.0] * 10, np.float32),
            "candidate_service_latency_ms": np.asarray([lat + i for i in range(10)], np.float64)}

class FakeEnv:
    def __init__(self, scenario, delays=(100.0, 200.0, 300.0, 400.0, 500.0, 600.0)):
        self.scenario = scenario; self.delays = list(delays)
        self.cumulative_coll_latency_ms = 0.0; self.success = False; self.failure = None
        self.terminated_reason = ""; self.step_idx = 0; self.action_count = 0; self.none_called = 0
        self.service_attempt_count = 0; self.completed_inference_count = 0
        self.cumulative_energy_j = 0.0; self.model_selection = np.zeros(10, np.int64)
        self.nodes = [{"model_type": "small"} for _ in range(10)]; self.done = False; self.step_records = []
    def start(self, task): pass
    def perceive(self): return {"k": self.action_count}
    def prepare(self, p): pass
    def clear_cache(self): pass
    def step(self, a):
        if a is None:
            self.none_called += 1; self.service_attempt_count += 1
            self.success = False; self.failure = "no_feasible_mec"; self.terminated_reason = self.failure; self.done = True
            return None, True, {}
        i = self.action_count; self.action_count += 1; self.step_idx = self.action_count
        self.service_attempt_count += 1; self.completed_inference_count += 1
        self.cumulative_coll_latency_ms += float(self.delays[min(i, len(self.delays) - 1)])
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

def agent_fn(s, m):
    if not np.any(np.asarray(m["feasible_mec_mask"]) > 0.5): return None, None, None
    return 0, -0.5, 0.2
def next_state_fn(scenario, state_dim):
    def _fn(env_, p):
        if scenario == "no_feasible_after_action" and env_.action_count >= 1:
            return np.ones(state_dim, np.float32), meta(False)
        return np.ones(state_dim, np.float32), meta(True)
    return _fn

def test_scenarios_all_algos_configs():
    scenarios = ["success", "failure_premature", "failure_oob", "failure_step_cap", "failure_collision",
                 "failure_energy", "no_feasible_after_action", "no_feasible_initial"]
    total = 0
    for cfg in CONFIG_NAMES:
        for scenario in scenarios:
            for algo in ALGOS:
                reward = K10Reward(cfg)
                if cfg == "K10-B": reward.hist = hit(50, 100)
                reward.begin_episode(); Hraw = reward.history_sr_raw; B = reward.latency_denominator_ms
                replay = K10Replay(16, 10, 5000, 7, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=CONFIGS[cfg]["lambda_hist"])
                nstep = K10NStep(5, replay) if algo == "dqn" else None
                env = FakeEnv(scenario); state = np.zeros(16, np.float32)
                stats = run_episode_k10(env, reward, algo, state, meta(False if scenario == "no_feasible_initial" else True),
                                        env.perceive(), agent_fn, next_state_fn(scenario, 16), nstep=nstep, replay=replay)
                D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); S = bool(env.success)
                comp = reward.components(D, T, S)
                ep_r = stats["ep_r"]; expected = comp["training_reward"]
                assert abs(ep_r - expected) < 1e-9, (cfg, scenario, algo, ep_r, expected)
                assert abs(stats["r_lat_sum"] + stats["terminal_reward_sum"] - ep_r) < 1e-10
                assert stats["terminal_events"] == 1 and T == stats["n_service_events"] == env.completed_inference_count
                assert abs(stats["r_lat_sum"] - comp["step_latency_feedback_sum"]) < 1e-9
                assert abs(stats["terminal_reward_sum"] - comp["terminal_reward_component"]) < 1e-9
                if T == 0:
                    assert not S and ep_r == 0.0 and comp["L_T_ms"] is None and comp["training_reward"] == 0.0
                    assert abs(stats["terminal_reward_sum"]) < 1e-12
                else:
                    exp_term = 0.9 + 0.1 * (1.0 if S else 0.0)
                    assert abs(stats["terminal_reward_sum"] - exp_term) < 1e-9
                    # failure reward can be positive/negative; exact formula only
                if scenario == "no_feasible_initial":
                    assert stats["no_feasible_initial"] and stats["n_transitions"] == 0 and T == 0
                    assert env.none_called == 1 and ep_r == 0.0
                elif scenario == "no_feasible_after_action":
                    assert stats["no_feasible_after_action"] and env.action_count == 1 and stats["n_transitions"] == 1
                    assert T == 1 and not S and abs(ep_r - expected) < 1e-9
                else:
                    assert stats["n_transitions"] == T == env.action_count
                    assert abs(stats["buffered_reward_sum"] - ep_r) < 1e-9
                aud = replay.audit(); assert aud["pass"], (cfg, scenario, algo, aud)
                if algo == "dqn": assert len(nstep.buf) == 0
                else:
                    if replay.size > 0:
                        assert abs(float(np.sum(replay.reward[:replay.size])) - ep_r) < 1e-9
                assert reward.history_sr_raw == Hraw and reward.latency_denominator_ms == B
                total += 1
    print(f"PASS scenarios/configs/algos combos={total}", flush=True)

def test_extreme_and_nstep_replay():
    # explicit extreme examples high latency negative reward no clip
    for cfg in CONFIG_NAMES:
        r = K10Reward(cfg)
        if cfg == "K10-B": r.hist = hit(50, 100)
        r.begin_episode(); B = r.latency_denominator_ms
        L = 800.0; T = 2; D = L * T
        cS = r.components(D, T, True); cF = r.components(D, T, False)
        assert abs(cS["training_reward"] - (0.1 + 0.9 * (1.0 - L / B))) < 1e-12 and cS["training_reward"] < 0
        assert abs(cF["training_reward"] - (0.9 * (1.0 - L / B))) < 1e-12 and cF["training_reward"] < 0
        # one-step termination success and failure
        for S in (True, False):
            rr = K10Reward(cfg)
            if cfg == "K10-B": rr.hist = hit(50, 100)
            rr.begin_episode(); r1, rl1, term1, c1 = rr.step(200.0, 1, True, S)
            comp = rr.components(200.0, 1, S)
            assert abs(r1 - comp["training_reward"]) < 1e-12 and abs(term1 - (0.9 + 0.1 * S)) < 1e-12
    # DQN n-step terminal inclusion and raw suffix rewards
    rp = K10Replay(8, 10, 100, 4, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
    ns = K10NStep(5, rp); s = np.zeros(8, np.float32); m = meta(True)["feasible_mec_mask"]
    ns.add(s, m, 1, 100.0, -0.2, 0.0, 0, False, s, m, -0.2, 150.0, 1)
    ns.add(s, m, 1, 100.0, -0.1, 0.0, 0, False, s, m, -0.1, 250.0, 2)
    ns.add(s, m, 1, 100.0, 0.15, 1.0, 1, True, s, m, 1.15, 350.0, 3)  # success tc=.9+.1=1.0
    assert len(ns.buf) == 0 and rp.size == 3 and rp.audit()["pass"]
    # suffix rewards: [-.2-.1+.15+1=.85, -.1+.15+1=1.05, .15+1=1.15]
    assert np.allclose(rp.reward[:3], [0.85, 1.05, 1.15], atol=1e-12), rp.reward[:3]
    # failure terminal suffix T>0: tc=0.9 at final; earlier suffix includes rl_sum+0.9
    rp2 = K10Replay(8, 10, 100, 4, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.5)
    ns2 = K10NStep(5, rp2)
    ns2.add(s, m, 1, 100.0, -0.1, 0.0, 0, False, s, m, -0.1, 150.0, 1)
    ns2.add(s, m, 1, 100.0, -0.3, 0.9, 0, True, s, m, 0.6, 350.0, 2)
    assert rp2.audit()["pass"]
    assert np.allclose(rp2.reward[:2], [0.5, 0.6], atol=1e-12), rp2.reward[:2]
    # T=0 failure transition terminal comp must be 0 and reward 0
    rp3 = K10Replay(8, 10, 10, 1, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
    rp3.add_transition(s, m, 1, s, m, True, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0)
    assert rp3.audit()["pass"]
    try:
        rp3.add_transition(s, m, 1, s, m, True, 0.0, 0.0, 0.9, False, 0.9, 0.0, 0)
        raise AssertionError("T=0 terminal .9 accepted")
    except ValueError: pass
    print("PASS extreme high-latency negative reward / one-step / DQN n-step / replay audit", flush=True)

def main():
    test_math_examples_and_denominators()
    test_step_identities_random()
    test_zero_service_and_history_rules()
    test_scenarios_all_algos_configs()
    test_extreme_and_nstep_replay()
    print("ALL_K10_REWARD_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
