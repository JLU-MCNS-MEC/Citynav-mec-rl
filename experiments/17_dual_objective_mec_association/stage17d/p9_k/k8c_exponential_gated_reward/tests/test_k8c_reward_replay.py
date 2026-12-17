#!/usr/bin/env python3
"""K8-C unit tests: exponential gated reward (both weight configs), step-sum/task
identity, failure-zero, latency monotonicity, terminal compensation once,
Replay/PPO buffer consistency, PPO cross-episode/cross-rollout termination,
and termination scenarios (success/premature/OOB/step-cap/collision/
no-feasible-MEC/energy-exhausted)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
SCRIPTS = K8C / "scripts"
REPO = K8C.parents[4]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"))
sys.path.insert(0, str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"))
sys.path.insert(0, str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"))
sys.path.insert(0, str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"))
sys.path.insert(0, str(REPO / "experiments/17_dual_objective_mec_association/stage17c"))
import k_common as kc  # noqa: E402,F401  (bootstraps shared module paths)

from k8c_common import (K8CReward, K8CReplay, K8CNStep, K8CPpoBuffer,
                        run_episode_k8c, ref_c1, ref_c2, ref_k8b,
                        D_REF_MS, WEIGHTS)

ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
DREFS = [0.0, 1.0, 100.0, 1000.0, 5000.0, 10000.0, 20000.0, 50000.0, 120000.0]


def meta(feasible=True, lat=100.0):
    m = [1.0] * 10 if feasible else [0.0] * 10
    return {"feasible_mec_mask": np.asarray(m, np.float32),
            "coverage_valid_mask": np.asarray([1.0] * 10, np.float32),
            "candidate_service_latency_ms": np.asarray([lat + i for i in range(10)], np.float64)}


class FakeEnv:
    def __init__(self, scenario, delays=(100.0, 200.0, 300.0, 400.0, 500.0, 600.0),
                 none_delay=300.0):
        self.scenario = scenario
        self.delays = list(delays)
        self.none_delay = float(none_delay)
        self.cumulative_coll_latency_ms = 0.0
        self.success = False
        self.failure = None
        self.step_idx = 0
        self.action_count = 0
        self.service_attempt_count = 0
        self.cumulative_energy_j = 0.0
        self.model_selection = np.zeros(10, np.int64)
        self.nodes = [{"model_type": "small"} for _ in range(10)]
        self.done = False
        self.none_called = 0
        self.energy_fail = False

    def start(self, task):
        pass

    def perceive(self):
        return {"k": self.action_count}

    def prepare(self, p):
        pass

    def clear_cache(self):
        pass

    def step(self, a):
        if a is None:
            self.none_called += 1
            if self.scenario == "no_feasible_initial":
                self.cumulative_coll_latency_ms += 0.0
                self.success = False
                self.failure = "no_feasible_mec"
                self.done = True
                return None, True, {}
            # no-feasible-after-action: fixed K7-D merge into last real transition
            self.cumulative_coll_latency_ms += self.none_delay
            self.success = False
            self.failure = "no_feasible_mec"
            self.done = True
            return None, True, {}
        i = self.action_count
        self.action_count += 1
        self.step_idx = self.action_count
        self.service_attempt_count += 1
        self.cumulative_coll_latency_ms += float(self.delays[min(i, len(self.delays) - 1)])
        self.cumulative_energy_j += 1.0
        if self.scenario == "success":
            if self.action_count >= 3:
                self.success = True; self.failure = None; self.done = True
        elif self.scenario == "failure_premature":
            if self.action_count >= 2:
                self.success = False; self.failure = "premature_stop"; self.done = True
        elif self.scenario == "failure_oob":
            if self.action_count >= 1:
                self.success = False; self.failure = "oob_boundary"; self.done = True
        elif self.scenario == "failure_step_cap":
            if self.action_count >= 5:
                self.success = False; self.failure = "step_cap"; self.done = True
        elif self.scenario == "failure_collision":
            if self.action_count >= 2:
                self.success = False; self.failure = "collision"; self.done = True
        elif self.scenario == "failure_energy":
            if self.action_count >= 2:
                self.success = False; self.failure = "energy_exhausted"; self.done = True
        elif self.scenario == "no_feasible_after_action":
            self.done = False
        elif self.scenario == "no_feasible_initial":
            self.done = False
        else:
            raise ValueError(self.scenario)
        return a, self.done, {}


def make_agent_fn(feasible_check=True):
    def _fn(s_cur, m_cur):
        if feasible_check and not np.any(np.asarray(m_cur["feasible_mec_mask"]) > 0.5):
            return None, None, None
        return 1, -0.5, 0.25
    return _fn


def make_next_state_fn(scenario, state_dim):
    def _fn(env_, percept_):
        if scenario == "no_feasible_after_action" and env_.action_count >= 1:
            return np.ones(state_dim, np.float32), meta(False)
        return np.ones(state_dim, np.float32), meta(True)
    return _fn


def run_fake(scenario, algo, name, alpha, beta, state_dim=16, replay_cap=5000,
             on_transition=None, reward=None):
    rw = reward if reward is not None else K8CReward(alpha, beta, D_REF_MS)
    rw.begin_episode()
    replay = K8CReplay(state_dim, 10, replay_cap, 7, alpha, beta, D_REF_MS)
    nstep = K8CNStep(5, replay) if algo == "dqn" else None
    ppo_buf = K8CPpoBuffer(alpha, beta, D_REF_MS) if algo == "ppo" else None
    env = FakeEnv(scenario)
    meta0 = meta(False if scenario == "no_feasible_initial" else True)
    s = np.zeros(state_dim, np.float32)
    stats = run_episode_k8c(env, rw, algo, s, meta0, env.perceive(),
                            make_agent_fn(), make_next_state_fn(scenario, state_dim),
                            on_transition=on_transition, nstep=nstep, replay=replay,
                            ppo_buf=ppo_buf)
    return env, rw, stats, replay, nstep, ppo_buf


def test_reward_formula_and_weights():
    for name, (a, b) in WEIGHTS.items():
        assert abs(a + b - 1.0) < 1e-12
        rw = K8CReward(a, b, D_REF_MS)
        # success exact per-task formula and monotonic decrease with D
        vals = []
        for d in DREFS:
            c = rw.components(d, True)
            expected = a + b * math.exp(-d / D_REF_MS)
            assert abs(c["actual_reward"] - expected) < 1e-14, (name, d)
            assert abs(c["sr_subreward"] - a) < 1e-14
            assert abs(c["exponential_delay_subreward"] - b * math.exp(-d / D_REF_MS)) < 1e-14
            assert abs(c["step_latency_feedback_sum"] + c["success_terminal_reward"]
                       + c["failure_terminal_compensation"] - expected) < 1e-14
            assert abs(c["terminal_compensation"] - 1.0) < 1e-14
            assert abs(c["step_terminal_identity_diff"]) < 1e-14
            vals.append(c["actual_reward"])
        assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)), vals
        assert abs(vals[0] - 1.0) < 1e-14  # D=0 success -> alpha+beta=1
        # all failure total rewards strictly zero for any latency
        for d in DREFS:
            c = rw.components(d, False)
            assert c["actual_reward"] == 0.0
            assert c["step_latency_feedback_sum"] + c["success_terminal_reward"] \
                + c["failure_terminal_compensation"] == 0.0 or \
                abs(c["step_terminal_identity_diff"]) < 1e-15
            assert abs(c["step_terminal_identity_diff"]) < 1e-14
            assert abs(c["failure_terminal_compensation"]
                       - b * (1.0 - math.exp(-d / D_REF_MS))) < 1e-14
            assert c["success_terminal_reward"] == 0.0
        # step-by-step accumulation with gamma=1
        rw.begin_episode()
        cum = 0.0; lat_sum = 0.0; st_sum = 0.0; fc_sum = 0.0
        for d in [120.0, 500.0, 1300.0, 4000.0]:
            r, rl, st, fc, tc = rw.step(d, False, False)
            assert rl <= 1e-12 and r == rl and tc == 0.0 and st == 0.0 and fc == 0.0
            cum += r; lat_sum += rl; st_sum += st; fc_sum += fc
        D = 4000.0
        r, rl, st, fc, tc = rw.step(D, True, True)
        cum += r; lat_sum += rl; st_sum += st; fc_sum += fc
        target = a + b * math.exp(-D / D_REF_MS)
        assert abs(cum - target) < 1e-13
        assert abs((lat_sum + st_sum + fc_sum) - target) < 1e-13
        assert abs(st - 1.0) < 1e-14 and fc == 0.0 and st_sum == 1.0
        assert abs(lat_sum - b * (math.exp(-D / D_REF_MS) - 1.0)) < 1e-13
        # failure accumulation total strictly 0
        rw.begin_episode()
        cum = lat_sum = st_sum = fc_sum = 0.0
        for idx, d in enumerate([200.0, 700.0, 1900.0, 6000.0]):
            done = idx == 3
            r, rl, st, fc, tc = rw.step(d, done, False)
            assert rl <= 1e-12
            cum += r; lat_sum += rl; st_sum += st; fc_sum += fc
        assert abs(cum) < 1e-13
        assert abs((lat_sum + st_sum + fc_sum)) < 1e-13
        assert st_sum == 0.0
        assert abs(fc_sum - b * (1.0 - math.exp(-6000.0 / D_REF_MS))) < 1e-13
    # C2 vs C1: same reward at D=0; lower for D>0 (delay weight higher)
    for d in DREFS[1:]:
        r1 = ref_c1(True, d); r2 = ref_c2(True, d)
        assert r1 > r2 > 0.0
    # references: failure always 0
    for f in (ref_c1, ref_c2, ref_k8b):
        assert f(False, 1234.0) == 0.0


def test_all_scenarios_all_algos_both_configs():
    scenarios = ["success", "failure_premature", "failure_oob", "failure_step_cap",
                 "failure_collision", "failure_energy", "no_feasible_after_action",
                 "no_feasible_initial"]
    total = 0
    for name, (a, b) in WEIGHTS.items():
        for scenario in scenarios:
            for algo in ALGOS:
                env, rw, stats, replay, nstep, ppo_buf = run_fake(scenario, algo, name, a, b)
                D = float(env.cumulative_coll_latency_ms)
                S = bool(env.success)
                comp = rw.components(D, S)
                expected = comp["actual_reward"]
                ep_r = stats["ep_r"]
                assert abs(ep_r - expected) < 1e-9, (name, scenario, algo, ep_r, expected)
                assert abs((stats["r_lat_sum"] + stats["success_terminal_reward_sum"]
                            + stats["failure_terminal_compensation_sum"]) - ep_r) < 1e-10
                assert stats["terminal_events"] == 1, (name, scenario, algo)
                assert stats["n_buffer_terminal"] <= 1
                if S:
                    assert env.failure is None
                    assert abs(stats["success_terminal_reward_sum"] - 1.0) < 1e-12
                    assert stats["failure_terminal_compensation_sum"] == 0.0
                    assert stats["terminal_comp_nonzero_events"] == 1
                    assert abs(ep_r - (a + b * math.exp(-D / D_REF_MS))) < 1e-9
                    assert ep_r > a and ep_r <= 1.0
                else:
                    assert env.failure is not None
                    assert abs(ep_r) < 1e-12, (name, scenario, algo, ep_r)
                    assert stats["success_terminal_reward_sum"] == 0.0
                    exp_fc = b * (1.0 - math.exp(-D / D_REF_MS))
                    assert abs(stats["failure_terminal_compensation_sum"] - exp_fc) < 1e-9
                    exp_nz = 1 if exp_fc > 1e-12 else 0
                    assert stats["terminal_comp_nonzero_events"] == exp_nz
                    # latency feedback must exactly offset failure compensation
                    assert abs(stats["r_lat_sum"] + exp_fc) < 1e-9
                if scenario == "no_feasible_initial":
                    assert stats["no_feasible_initial"] is True
                    assert stats["n_transitions"] == 0
                    assert env.none_called == 1
                    assert not S
                    assert stats["buffered_reward_sum"] == 0.0
                elif scenario == "no_feasible_after_action":
                    assert stats["no_feasible_after_action"] is True
                    assert env.action_count == 1 and env.none_called == 1
                    assert stats["n_transitions"] == 1
                    assert env.service_attempt_count == 1  # no fabricated MEC service action
                    assert not S
                    assert abs(stats["buffered_reward_sum"] - ep_r) < 1e-12
                else:
                    assert stats["n_transitions"] == env.action_count >= 1
                    assert abs(stats["buffered_reward_sum"] - ep_r) < 1e-10
                    assert stats["no_feasible_initial"] is False
                    assert stats["no_feasible_after_action"] is False
                if algo == "dqn":
                    assert len(nstep.buf) == 0
                    audit = replay.audit()
                    assert audit["pass"], audit
                    assert replay.size == env.action_count if scenario in ("success", "failure_premature", "failure_oob", "failure_step_cap", "failure_collision", "failure_energy", "no_feasible_after_action") else replay.size == 0
                    rows = replay.reward[:replay.size]
                    assert np.all(np.isfinite(rows))
                elif algo in ("sac", "td3", "ddpg"):
                    audit = replay.audit()
                    assert audit["pass"], audit
                    expected_rows = 0 if scenario == "no_feasible_initial" else env.action_count
                    assert replay.size == expected_rows, (scenario, algo, replay.size, expected_rows)
                    if replay.size > 0:
                        n_term = int(np.sum(replay.d[:replay.size] > 0.5))
                        assert n_term == 1, (scenario, algo, n_term)
                        # SAC/TD3/DDPG replay each valid transition once: sum = episode reward
                        assert abs(float(np.sum(replay.reward[:replay.size])) - ep_r) < 1e-9
                        assert abs(float(np.sum(replay.terminal_comp[:replay.size]))
                                   - stats["terminal_compensation_sum"]) < 1e-10
                        assert int(np.sum(replay.terminal_comp[:replay.size] > 0)) == exp_nz if not S else \
                            int(np.sum(replay.terminal_comp[:replay.size] > 0)) == 1
                else:  # ppo
                    audit = ppo_buf.audit()
                    assert audit["pass"], audit
                    expected_rows = 0 if scenario == "no_feasible_initial" else env.action_count
                    assert len(ppo_buf) == expected_rows
                    if len(ppo_buf) > 0:
                        assert abs(float(sum(d["reward"] for d in ppo_buf.rows_raw)) - ep_r) < 1e-9
                        n_term = sum(1 for d in ppo_buf.rows_raw if d["terminal"])
                        assert n_term == 1
                        assert abs(sum(d["terminal_comp"] for d in ppo_buf.rows_raw)
                                   - stats["terminal_compensation_sum"]) < 1e-10
                total += 1
    print(f"PASS scenarios/configs/algos combos={total}", flush=True)
    return total


def test_nstep_merging_and_terminal_comp():
    # DQN n-step merge at terminal / no-feasible-after-action: verify suffix
    # returns and buffer audit, both configs.
    for name, (a, b) in WEIGHTS.items():
        env, rw, stats, replay, nstep, _ = run_fake("no_feasible_after_action", "dqn", name, a, b)
        assert len(nstep.buf) == 0
        assert replay.size == 1
        assert replay.d[0] == 1.0
        # merged delay includes both action service step and terminal no-feasible step
        assert abs(replay.delay_ms[0] - (100.0 + 300.0)) < 1e-9
        assert abs(replay.terminal_comp[0] - stats["terminal_compensation_sum"]) < 1e-12
        assert abs(replay.reward[0] - stats["ep_r"]) < 1e-12
        assert replay.audit()["pass"]
        # 2-step success: two terminal suffix returns, each anchored at a real state,
        # both with terminal comp included once per anchored return; audit passes.
        env2, rw2, stats2, replay2, nstep2, _ = run_fake("success", "dqn", name, a, b,
                                                         reward=K8CReward(a, b))
        # success here is 3 steps
        assert len(nstep2.buf) == 0 and replay2.size == 3
        assert int(np.sum(replay2.d[:replay2.size] > 0.5)) == 3
        assert replay2.audit()["pass"]
        # last suffix row (last transition alone) reward = r_lat(step3)+1
        assert abs(replay2.reward[2] - (stats2["r_lat_sum"] - (b * (math.exp(-300/10000) - 1.0)) + 1.0)) < 1e-9
    print("PASS n-step merging/terminal comp", flush=True)


def _load_ppo_cfg():
    import train17c as base
    cfg = base.resolve_config({"episodes": 1, "seed": 42, "eval_every": 500},
                              Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg.update({"ppo_minibatch": 16, "ppo_epochs": 1, "ppo_entropy": 0.001,
                "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99})
    return cfg


def test_ppo_cross_episode_and_cross_rollout():
    import torch
    from updates_p9 import make_agents_p9, ppo_update_p9
    torch.manual_seed(42)
    cfg = _load_ppo_cfg()
    state_dim = 159
    a, b = WEIGHTS["K8-C1"]
    ag = make_agents_p9("ppo", "cpu", cfg, state_dim)
    # ---- cross-rollout boundary mid-episode + terminal, using runner + real ppo_update
    for name, (alpha, beta) in WEIGHTS.items():
        replay = None
        ppo_buf = K8CPpoBuffer(alpha, beta, D_REF_MS)
        rw = K8CReward(alpha, beta, D_REF_MS)
        collected = {"rows": [], "updates": 0, "last_metrics": {}}
        THRESH = 3

        def on_tr():
            if len(ppo_buf) >= THRESH:
                rows_raw = [{k: (v.copy() if isinstance(v, np.ndarray) else v)
                             for k, v in d.items()} for d in ppo_buf.rows_raw]
                collected["rows"].extend(rows_raw)
                metrics = ppo_update_p9(ag, ppo_buf, "cpu", cfg, 1.0, 0.99)
                assert len(ppo_buf) == 0
                assert all(np.isfinite(float(v)) for v in metrics.values())
                collected["updates"] += 1
                collected["last_metrics"] = metrics

        # Two episodes: 2-step success then 2-step failure; threshold 3 triggers
        # mid-episode-2 rollout update spanning ep1 terminal + ep2 partial chunk.
        env1 = FakeEnv("success", delays=(100.0, 200.0))
        # use 2-step success by setting delays and custom success steps? FakeEnv success needs 3; use 2-step failure instead then success 3? Use custom subclass override count.
        class E2(FakeEnv):
            def step(self, act):
                if act is None:
                    return super().step(None)
                i = self.action_count
                self.action_count += 1; self.step_idx = self.action_count
                self.service_attempt_count += 1
                self.cumulative_coll_latency_ms += float(self.delays[min(i, len(self.delays) - 1)])
                if self.scenario == "ep1":
                    if self.action_count >= 2:
                        self.success = True; self.done = True
                elif self.scenario == "ep2":
                    if self.action_count >= 2:
                        self.success = False; self.failure = "premature_stop"; self.done = True
                return act, self.done, {}

        e1 = E2("ep1", delays=(120.0, 240.0))
        rw.begin_episode()
        s = np.zeros(state_dim, np.float32)
        meta1 = meta(True)
        st1 = run_episode_k8c(e1, rw, "ppo", s, meta1, e1.perceive(), make_agent_fn(),
                              lambda env_, p: (np.zeros(state_dim, np.float32), meta(True)),
                              on_transition=on_tr, ppo_buf=ppo_buf)
        assert len(ppo_buf) == 2  # ep1 rows pending (2 < threshold 3)
        e2 = E2("ep2", delays=(150.0, 250.0))
        rw.begin_episode()
        st2 = run_episode_k8c(e2, rw, "ppo", s, meta1, e2.perceive(), make_agent_fn(),
                              lambda env_, p: (np.zeros(state_dim, np.float32), meta(True)),
                              on_transition=on_tr, ppo_buf=ppo_buf)
        # During ep2 first transition len=3 -> update cleared; after ep2 step2 terminal len=1 pending.
        assert collected["updates"] == 1
        assert len(ppo_buf) == 1
        # Collect all rows (already-updated + pending) and verify termination accounting
        pending = [{k: (v.copy() if isinstance(v, np.ndarray) else v)
                    for k, v in d.items()} for d in ppo_buf.rows_raw]
        all_rows = collected["rows"] + pending
        assert len(all_rows) == 4
        term_rows = [d for d in all_rows if d["terminal"]]
        assert len(term_rows) == 2  # exactly one terminal row per episode
        assert sum(1 for d in term_rows if d["success"]) == 1
        assert sum(1 for d in term_rows if not d["success"]) == 1
        # every row identity
        for d in all_rows:
            assert abs(d["reward"] - (d["r_latency"] + d["terminal_comp"])) < 1e-9
            if not d["terminal"]:
                assert d["terminal_comp"] == 0.0
        # rewards collected across both episodes sum to ep1_r + ep2_r
        assert abs(sum(d["reward"] for d in all_rows) - (st1["ep_r"] + st2["ep_r"])) < 1e-9
        # ep1 success total = alpha + beta*exp(-D/10000); ep2 failure total 0
        D1 = e1.cumulative_coll_latency_ms
        assert abs(st1["ep_r"] - (alpha + beta * math.exp(-D1 / D_REF_MS))) < 1e-9
        assert abs(st2["ep_r"]) < 1e-12
        # pending buffer audit and final residual update
        assert ppo_buf.audit()["pass"]
        m2 = ppo_update_p9(ag, ppo_buf, "cpu", cfg, 1.0, 0.99)
        assert len(ppo_buf) == 0
        assert all(np.isfinite(float(v)) for v in m2.values())
    print("PASS PPO cross-episode/cross-rollout termination", flush=True)


def test_reference_consistency():
    # offline references formulas saved in both logs
    D = 1234.0
    c1 = ref_c1(True, D); c2 = ref_c2(True, D); k8b = ref_k8b(True, D)
    assert abs(c1 - (0.3 + 0.7 * math.exp(-D / 10000.0))) < 1e-14
    assert abs(c2 - (0.2 + 0.8 * math.exp(-D / 10000.0))) < 1e-14
    assert abs(k8b - (1.0 - D / 80000.0)) < 1e-14
    assert ref_c1(False, D) == ref_c2(False, D) == ref_k8b(False, D) == 0.0
    print("PASS references", flush=True)


def main():
    test_reward_formula_and_weights()
    print("PASS reward formula/both weights/monotonicity/failure-zero/step-sum", flush=True)
    test_all_scenarios_all_algos_both_configs()
    test_nstep_merging_and_terminal_comp()
    test_ppo_cross_episode_and_cross_rollout()
    test_reference_consistency()
    print("ALL_K8C_REWARD_REPLAY_TESTS_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
