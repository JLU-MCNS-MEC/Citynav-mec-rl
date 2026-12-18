#!/usr/bin/env python3
"""K9 unit tests: K9-A/K9-B task/step reward identities, failure zero, terminal
compensation once, no-feasible/T=0 no-division, parameter updater rules, raw
component replay + dynamic rho/lambda resampling, DQN n-step returns, and all
termination scenarios x DQN/DDPG/SAC x K9-A/K9-B."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K9 = HERE.parent
REPO = K9.parents[4]
for p in [K9 / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    sys.path.insert(0, str(p))
import k_common as kc  # noqa: F401
from k9_common import (K9AReward, K9BReward, K9BParamUpdater, K9AReplay, K9BReplay,
                       K9ANStep, K9BNStep, run_episode_k9, ref_k9, D_REF_MS,
                       K9A_ALPHA, K9A_BETA, K9B_RHO_INIT, K9B_LAMBDA_INIT,
                       K9B_UPDATE_EVERY, K9B_SR_TARGET)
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
            self.none_called += 1; self.service_attempt_count += 1; self.cumulative_coll_latency_ms += self.none_delay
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
    # K9-A
    rw = K9AReward()
    for D in [0.0, 40.0, 120.0, 400.0, 800.0]:
        for T in [0, 1, 2, 5, 10]:
            c = D/(T*D_REF_MS) if T > 0 else 0.0
            for S in (False, True):
                comp = rw.components(D, T, S)
                exp = (1.0 - 0.7*c) if S else 0.0
                assert abs(comp["training_reward"] - exp) < 1e-14
                assert abs(comp["k9_reference_reward"] - exp) < 1e-14
                assert abs(comp["sr_subreward"] - 0.3*(1.0 if S else 0.0)) < 1e-14
                assert abs(comp["delay_subreward"] - (0.7*(1.0-c) if S else 0.0)) < 1e-14
                assert abs(comp["step_latency_feedback_sum"] + comp["success_terminal_reward"] + comp["failure_terminal_compensation"] - exp) < 1e-14
                if S:
                    assert abs(comp["success_terminal_reward"] - 1.0) < 1e-14 and comp["failure_terminal_compensation"] == 0.0
                else:
                    assert comp["success_terminal_reward"] == 0.0 and abs(comp["failure_terminal_compensation"] - 0.7*c) < 1e-14
                    assert exp == 0.0
                assert abs(ref_k9(S, D, T) - exp) < 1e-14
    # K9-A step-by-step successful telescope
    rw.begin_episode(); D = 0.0; total = 0.0; rl_sum = 0.0; st_sum = 0.0; fc_sum = 0.0
    for t, d in enumerate([100.0, 250.0, 150.0], 1):
        D += d
        r, rl, st, fc, tc, cnew = rw.step(D, t, False, False)
        assert abs(cnew - D/(t*D_REF_MS)) < 1e-14 and st == 0 and fc == 0 and tc == 0
        total += r; rl_sum += rl
    r, rl, st, fc, tc, cnew = rw.step(D, 3, True, True)
    total += r; rl_sum += rl; st_sum += st; fc_sum += fc
    cT = D/(3*D_REF_MS)
    assert abs(total - (1.0 - 0.7*cT)) < 1e-13
    assert abs((rl_sum + st_sum + fc_sum) - total) < 1e-13
    assert st == 1.0 and fc == 0.0 and st_sum == 1.0
    # K9-A failure telescope and T=0 no division
    rw.begin_episode(); D = 0.0; total = rl_sum = st_sum = fc_sum = 0.0
    for t, d in enumerate([90.0, 410.0], 1):
        D += d; r, rl, st, fc, tc, c = rw.step(D, t, False, False); total += r; rl_sum += rl
    r, rl, st, fc, tc, c = rw.step(D, 2, True, False); total += r; rl_sum += rl; fc_sum += fc
    assert abs(total) < 1e-13 and abs(rl_sum + fc_sum) < 1e-13
    rw.begin_episode(); r, rl, st, fc, tc, c = rw.step(0.0, 0, True, False)
    assert r == rl == st == fc == tc == c == 0.0
    # K9-B
    for rho, lam in [(0.5, 1.0), (0.8, 0.0), (0.1, 2.0)]:
        rb = K9BReward(rho, lam)
        for D in [0.0, 80.0, 440.0, 1200.0]:
            for T in [0, 1, 3, 10]:
                c = D/(T*D_REF_MS) if T > 0 else 0.0
                for S in (False, True):
                    comp = rb.components(D, T, S, rho=rho, lam=lam)
                    stripped = (rho + lam - c) if S else 0.0
                    full = (rho - c + lam*(1.0-0.5)) if S else -0.5*lam
                    assert abs(comp["training_reward"] - stripped) < 1e-13
                    assert abs(comp["full_lagrangian_reward"] - full) < 1e-13
                    assert abs(comp["full_lagrangian_reward"] - (stripped - 0.5*lam)) < 1e-13
                    assert abs(comp["k9_reference_reward"] - ((1.0-0.7*c) if S else 0.0)) < 1e-13
                    if S:
                        assert abs(comp["sr_subreward"] - lam) < 1e-14
                        assert abs(comp["delay_subreward"] - (rho - c)) < 1e-13
                        assert abs(comp["sr_subreward"] + comp["delay_subreward"] - stripped) < 1e-13
                        assert abs(comp["success_terminal_reward"] - (rho+lam)) < 1e-13 and comp["failure_terminal_compensation"] == 0.0
                    else:
                        assert comp["training_reward"] == 0.0
                        assert comp["failure_terminal_compensation"] == c and comp["success_terminal_reward"] == 0.0
                    assert abs(comp["step_latency_feedback_sum"] + comp["success_terminal_reward"] + comp["failure_terminal_compensation"] - stripped) < 1e-13
    # K9-B failure total zero & negative success training reward check
    rb = K9BReward(0.1, 0.0); comp = rb.components(1200.0, 1, True); c = 1200.0/400.0
    assert comp["training_reward"] == 0.1 - 0.0 - c and comp["training_reward"] < 0.0
    # K9-B step telescope both success and failure
    for success in (True, False):
        rb = K9BReward(0.5, 1.0); rb.begin_episode(); D = 0.0; total = rl_sum = st_sum = fc_sum = 0.0
        for t, d in enumerate([120.0, 300.0, 180.0], 1):
            D += d; done = (t == 3)
            r, rl, st, fc, tc, c = rb.step(D, t, done, success); total += r; rl_sum += rl; st_sum += st; fc_sum += fc
        cT = D/(3*D_REF_MS)
        exp = (0.5+1.0-cT) if success else 0.0
        assert abs(total - exp) < 1e-13 and abs(rl_sum + st_sum + fc_sum - total) < 1e-13
    print("PASS formulas/telescoping/reference/failure-zero/T=0", flush=True)

def test_param_updater():
    up = K9BParamUpdater()
    assert up.rho == 0.5 and up.lam == 1.0
    # 59 successes in first 100 with varied c_i
    cs = []
    for ep in range(1, 101):
        ok = ep <= 59
        c = 0.3 + 0.001 * ep
        ev = up.observe_episode(ep, ok, c)
        if ok: cs.append(c)
        if ep % 100 != 0: assert ev is None
    ev = up.events[-1]
    rho_hat = float(np.mean(cs)); sr = 0.59
    assert abs(ev["rho_hat"] - rho_hat) < 1e-12 and abs(ev["sr_m100"] - sr) < 1e-12
    assert abs(ev["rho_after"] - (0.9*0.5 + 0.1*rho_hat)) < 1e-12
    assert abs(ev["lambda_after"] - (1.0 + 0.1*(0.5-sr))) < 1e-12
    assert abs(up.rho - ev["rho_after"]) < 1e-12 and abs(up.lam - ev["lambda_after"]) < 1e-12
    # no-success window: rho unchanged, lambda increases by 0.05
    rho0, lam0 = up.rho, up.lam
    for ep in range(101, 201):
        ev = up.observe_episode(ep, False, 0.4)
        if ep % 100 == 0:
            assert abs(ev["rho_after"] - rho0) < 1e-12
            assert abs(ev["lambda_after"] - (lam0 + 0.1*(0.5-0.0))) < 1e-12
            assert ev["rho_hat"] is None and "no_success" in ev["warning"]
    # high SR decreases lambda and clips at 0
    up2 = K9BParamUpdater(lam_init=0.005)
    for ep in range(1, 101): ev = up2.observe_episode(ep, True, 0.25) if ep % 2 == 0 else up2.observe_episode(ep, False, 0.25)
    # 50% SR -> lambda unchanged (0.005)
    assert abs(ev["sr_m100"] - 0.5) < 1e-12 and abs(ev["lambda_after"] - 0.005) < 1e-12
    for ep in range(101, 201): ev = up2.observe_episode(ep, True, 0.25)
    assert ev["sr_m100"] == 1.0 and ev["lambda_after"] == 0.0  # clipped nonnegative
    # state save/load
    st = up.state_dict(); up3 = K9BParamUpdater(); up3.load_state_dict(st)
    assert abs(up3.rho - up.rho) < 1e-14 and abs(up3.lam - up.lam) < 1e-14 and up3.last_episode == up.last_episode
    assert len(up3.events) == len(up.events)
    print("PASS K9-B param updater", flush=True)

def run_fake(scenario, algo, config_name, state_dim=16):
    if config_name == "K9-A":
        reward = K9AReward(); rho_used = lam_used = None
        replay = K9AReplay(state_dim, 10, 5000, 7, D_REF_MS, K9A_BETA)
        nstep = K9ANStep(5, replay) if algo == "dqn" else None
    else:
        rho_used, lam_used = 0.5, 1.0
        reward = K9BReward(rho_used, lam_used)
        replay = K9BReplay(state_dim, 10, 5000, 7, D_REF_MS, rho_used, lam_used)
        nstep = K9BNStep(5, replay) if algo == "dqn" else None
    reward.begin_episode(); env = FakeEnv(scenario)
    meta0 = meta(False if scenario == "no_feasible_initial" else True)
    s = np.zeros(state_dim, np.float32)
    stats = run_episode_k9(env, reward, config_name, algo, s, meta0, env.perceive(),
                           make_agent_fn(), make_next_state_fn(scenario, state_dim),
                           nstep=nstep, replay=replay, rho_used=rho_used, lambda_used=lam_used)
    return env, reward, stats, replay, nstep, rho_used, lam_used

def test_all_scenarios_all_algos_both_configs():
    scenarios = ["success", "failure_premature", "failure_oob", "failure_step_cap", "failure_collision",
                 "failure_energy", "no_feasible_after_action", "no_feasible_initial"]
    total = 0
    for config_name in ("K9-A", "K9-B"):
        for scenario in scenarios:
            for algo in ALGOS:
                env, reward, stats, replay, nstep, rho_used, lam_used = run_fake(scenario, algo, config_name)
                D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); S = bool(env.success)
                c = (D/(T*D_REF_MS)) if T > 0 else 0.0
                comp = (reward.components(D, T, S) if config_name == "K9-A" else reward.components(D, T, S, rho=rho_used, lam=lam_used))
                ep_r = stats["ep_r"]; expected = comp["training_reward"]; ref = ref_k9(S, D, T)
                assert abs(ep_r - expected) < 1e-9, (config_name, scenario, algo, ep_r, expected)
                assert abs(ref - comp["k9_reference_reward"]) < 1e-12
                assert abs((stats["r_lat_sum"] + stats["success_terminal_reward_sum"] + stats["failure_terminal_compensation_sum"]) - ep_r) < 1e-10
                assert stats["terminal_events"] == 1
                assert T == stats["n_service_events"] == env.completed_inference_count
                assert abs(stats["r_lat_sum"] - comp["step_latency_feedback_sum"]) < 1e-9
                if S:
                    assert abs(stats["success_terminal_reward_sum"] - comp["success_terminal_reward"]) < 1e-9
                    assert stats["failure_terminal_compensation_sum"] == 0.0
                    assert ep_r > 0 or (config_name == "K9-B" and ep_r <= 0)  # K9-B success reward may be negative
                else:
                    assert abs(ep_r) < 1e-12, (config_name, scenario, algo, ep_r)
                    assert stats["success_terminal_reward_sum"] == 0.0
                    assert abs(stats["failure_terminal_compensation_sum"] - comp["failure_terminal_compensation"]) < 1e-9
                if scenario == "no_feasible_initial":
                    assert stats["no_feasible_initial"] and stats["n_transitions"] == 0 and not S and T == 0
                    assert abs(ep_r) < 1e-12
                elif scenario == "no_feasible_after_action":
                    assert stats["no_feasible_after_action"] and env.action_count == 1 and stats["n_transitions"] == 1
                    assert not S and T == 1 and abs(ep_r) < 1e-12
                else:
                    assert abs(stats["buffered_reward_sum"] - ep_r) < 1e-9
                    assert stats["n_transitions"] == T == env.action_count
                if algo == "dqn":
                    assert len(nstep.buf) == 0
                    audit = replay.audit(); assert audit["pass"], (config_name, scenario, algo, audit)
                else:
                    audit = replay.audit(); assert audit["pass"], (config_name, scenario, algo, audit)
                    # every service step = one transition; terminal rows count1 for non-initial
                    assert replay.size == (0 if scenario == "no_feasible_initial" else env.action_count)
                    if replay.size > 0:
                        assert int(np.sum(replay.d[:replay.size] > 0.5)) == 1
                        if config_name == "K9-A":
                            assert abs(float(np.sum(replay.reward[:replay.size])) - ep_r) < 1e-9
                        else:
                            # collected rewards sum to episode collected reward (fixed params this episode)
                            assert abs(float(np.sum(replay.reward_collected[:replay.size])) - ep_r) < 1e-9
                total += 1
    print(f"PASS scenarios/configs/algos combos={total}", flush=True)

def test_k9b_replay_dynamic_recompute_and_nstep():
    # collected under rho=0.5, lambda=1.0; resample under new params rho=0.7, lambda=0.3 must recompute success terminal reward
    rp = K9BReplay(8, 10, 100, 3, D_REF_MS, rho=0.5, lam=1.0)
    s = np.zeros(8, np.float32); m = meta(True)["feasible_mec_mask"]
    # nonterminal step: r_lat=-0.1, failure_comp0, comp0
    rp.add_transition(s, m, 1, s, m, False, 100.0, -0.1, 0.0, 0.0, False, -0.1, 150.0, 1, rho_collected=0.5, lambda_collected=1.0)
    # success terminal step: r_lat=+0.05? c can decrease; comp=rho+lam=1.5; failure_comp0
    rp.add_transition(s, m, 1, s, m, True, 100.0, 0.05, 1.5, 0.0, True, 1.55, 250.0, 2, rho_collected=0.5, lambda_collected=1.0)
    # failure terminal step: r_lat=-0.2, failure_comp=c_T=300/(2*400)=0.375, comp=0.375
    rp.add_transition(s, m, 1, s, m, True, 100.0, -0.2, 0.375, 0.375, False, 0.175, 300.0, 2, rho_collected=0.5, lambda_collected=1.0)
    a = rp.audit(); assert a["pass"], a
    # old sample rewards
    rp.set_params(0.5, 1.0)
    idx = np.arange(3)
    old_r = rp._rewards_current(idx)
    assert abs(old_r[0] - (-0.1)) < 1e-12 and abs(old_r[1] - 1.55) < 1e-12 and abs(old_r[2] - 0.175) < 1e-12
    # new params
    rp.set_params(0.7, 0.3)
    new_r = rp._rewards_current(idx)
    assert abs(new_r[0] - (-0.1)) < 1e-12
    assert abs(new_r[1] - (0.05 + 1.0)) < 1e-12  # r_lat + (0.7+0.3)
    assert abs(new_r[2] - 0.175) < 1e-12  # failure unchanged c_T
    # sample() returns recomputed current reward; check all rows by sample all indices via rng seed? directly compute torch from _rewards_current formula
    # DQN n-step dynamic raw components: 2-step success with params old, then resample new
    replay = K9BReplay(8, 10, 100, 4, D_REF_MS, 0.5, 1.0); ns = K9BNStep(5, replay)
    ns.add(s, m, 1, 100.0, -0.2, 0.0, 0.0, False, False, s, m, -0.2, 150.0, 1, 0.5, 1.0)
    ns.add(s, m, 1, 100.0, -0.1, 0.0, 0.0, False, False, s, m, -0.1, 250.0, 2, 0.5, 1.0)
    ns.add(s, m, 1, 100.0, 0.15, 1.5, 0.0, True, True, s, m, 1.65, 350.0, 3, 0.5, 1.0)
    assert len(ns.buf) == 0 and replay.size == 3
    assert replay.audit()["pass"]
    replay.set_params(0.7, 0.3)
    rcur = replay._rewards_current(np.arange(3))
    # suffix rows starting at step1,2,3: r_lat sums -0.15, -0.1+0.15=0.05, 0.15; + new comp 1.0
    exp_suffix = [-0.2-0.1+0.15 + (0.7+0.3), 0.05 + (0.7+0.3), 0.15 + (0.7+0.3)]
    assert np.allclose(rcur, exp_suffix, atol=1e-12), (rcur, exp_suffix)
    # new failure nstep suffix comp c_T fixed at total D/T
    replay2 = K9BReplay(8, 10, 100, 4, D_REF_MS, 0.5, 1.0); ns2 = K9BNStep(5, replay2)
    ns2.add(s, m, 1, 100.0, -0.1, 0.0, 0.0, False, False, s, m, -0.1, 150.0, 1, 0.5, 1.0)
    ns2.add(s, m, 1, 200.0, -0.3, 0.4375, 0.4375, False, True, s, m, 0.1375, 350.0, 2, 0.5, 1.0)
    assert replay2.audit()["pass"]
    replay2.set_params(0.7, 0.3)
    rc = replay2._rewards_current(np.arange(2))
    # suffix1: rl=-0.4 + failure_comp c_T=350/(2*400)=0.4375 -> 0.0375; suffix2: -0.3+0.4375=0.1375
    assert np.allclose(rc, [0.0375, 0.1375], atol=1e-12), rc
    print("PASS K9-B dynamic replay recompute & DQN n-step raw components", flush=True)

def main():
    test_task_and_step_formulas()
    test_param_updater()
    test_all_scenarios_all_algos_both_configs()
    test_k9b_replay_dynamic_recompute_and_nstep()
    print("ALL_K9_REWARD_REPLAY_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
