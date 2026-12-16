#!/usr/bin/env python3
"""Unit tests for K7-D reward, no-feasible-MEC terminal merge and buffers."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K7D = HERE.parent
sys.path.insert(0, str(K7D / "scripts"))
sys.path.insert(0, str(K7D.parents[1] / "scripts"))  # p9_k/scripts
sys.path.insert(0, str(K7D.parents[0] / "scripts"))  # k7 scripts

import k7d_utils as U          # noqa: E402
import k_common as kc          # noqa: E402
from train_p6 import PPOBuffer  # noqa: E402

A, B, UPPER = 0.3, 0.7, 80000.0


def make_meta(feasible=True, lat=100.0):
    mask = np.zeros(10, np.float32)
    if feasible:
        mask[0:10] = 1.0
    latv = np.ones(10, np.float32) * lat
    return {"feasible_mec_mask": mask,
            "candidate_service_latency_ms": latv,
            "coverage_valid_mask": np.ones(10, np.float32)}


class FakeEnv:
    """Deterministic minimal env supporting normal/terminal/no-feasible cases."""
    def __init__(self, scenarios, latencies):
        # scenarios list of dicts per state: action results
        # each step spec: {"next_latency":..., "done":..., "success":...,
        #                  "failure":..., "next_feasible":...}
        self.scenarios = scenarios
        self._step_lat = latencies  # latency charged at each valid step
        self.idx = 0
        self.cumulative_coll_latency_ms = 0.0
        self.success = False
        self.failure = ""
        self.done = False
        self.step_idx = 0
        self.service_attempt_count = 0
        self._cache = None

    def start(self):
        self.idx = 0
        self.cumulative_coll_latency_ms = 0.0
        self.success = False
        self.failure = ""
        self.done = False
        self.step_idx = 0
        self.service_attempt_count = 0

    def prepare(self, p):
        self._cache = p

    def clear_cache(self):
        self._cache = None

    def perceive(self):
        return {"idx": self.idx, "cache": self._cache}

    def _meta_at(self, idx):
        if idx >= len(self.scenarios):
            return make_meta(False)
        sc = self.scenarios[idx]
        return make_meta(sc.get("feasible", True), sc.get("lat", 100.0))

    def step(self, a):
        self.service_attempt_count += 1
        # current state feasibility
        cur = self.scenarios[self.idx] if self.idx < len(self.scenarios) else {"feasible": False}
        if a is None:
            if not cur.get("feasible", True):
                self.done = True; self.success = False; self.failure = "no_feasible_mec"
            else:
                self.done = True; self.success = False; self.failure = "invalid_mec_action"
            return 0.0, True, {}
        if self.idx >= len(self.scenarios):
            raise RuntimeError("no state")
        # valid action: accumulate latency
        lat = self._step_lat.get(self.idx, 0.0)
        self.cumulative_coll_latency_ms += lat
        if cur.get("done", False):
            self.done = True
            self.success = bool(cur.get("success", False))
            self.failure = cur.get("failure", "success" if self.success else "premature_stop")
        else:
            self.idx += 1
            self.step_idx += 1
        return 0.0, self.done, {}


def run_scenario(scenario_name, scenarios, lats, algo="sac", n_eps=1):
    """Run one or more episodes with fresh reward and algorithm buffer."""
    reward = U.K7DReward(A, B, UPPER, 100)
    reward.begin_episode()
    if algo == "dqn":
        replay = kc.ReplayK(4, 10, 100, 0)
        nstep = kc.NStepK(5, replay)
        ppo_buf = None
    elif algo == "ppo":
        replay = None; nstep = None; ppo_buf = PPOBuffer()
    else:
        replay = kc.ReplayK(4, 10, 100, 0); nstep = None; ppo_buf = None
    env = FakeEnv(scenarios, lats)
    env.start()
    s = np.zeros(4, np.float32)
    meta = env._meta_at(0)
    percept = env.perceive()

    def agent_fn(s_cur, meta_cur):
        if not U.next_state_has_feasible(meta_cur):
            return None, None, None
        return 0, -0.1, 0.2

    def next_state_fn(env_, percept_):
        idx = env_.idx
        return np.ones(4, np.float32) * idx, env_._meta_at(idx)

    stats = U.run_episode(env, reward, algo, s, meta, percept,
                          agent_fn, next_state_fn, on_transition=None,
                          nstep=nstep, replay=replay, ppo_buf=ppo_buf, mu_val=0.0)
    reward.end_episode(env.success)
    if algo == "dqn":
        nstep.flush(terminal=True)
    return env, reward, stats, replay, nstep, ppo_buf


def theoretical_reward(success, d):
    return 0.3 * (1.0 if success else 0.0) + 0.7 * (1.0 - d / 80000.0)


def check_common(name, env, reward, stats, replay, nstep, ppo_buf, algo, success, d):
    G = theoretical_reward(success, d)
    assert abs(stats["ep_r"] - G) < 1e-9, (name, stats["ep_r"], G)
    assert abs(env.cumulative_coll_latency_ms - d) < 1e-9, (name, env.cumulative_coll_latency_ms, d)
    comp = reward.components(d, success)
    assert abs(comp["episode_return"] - G) < 1e-9
    # all reward step-wise sum equals theoretical and terminal component is b+a*S
    assert abs(stats["terminal_sum"] - (0.7 + 0.3 * (1.0 if success else 0.0))) < 1e-9, (
        name, stats["terminal_sum"])
    if stats["n_transitions"] > 0:
        assert abs(stats["buffered_reward_sum"] - G) < 1e-6, (
            name, stats["buffered_reward_sum"], G)
    if algo == "dqn":
        rows = [(float(replay.r[i]), float(replay.d[i]), float(replay.succ[i]))
                for i in range(replay.size)]
        if stats["n_transitions"] > 0:
            # NStepK terminal flush stores suffix n-step returns: first row = full G
            assert abs(rows[0][0] - G) < 1e-6, (name, rows, G)
            assert all(x[1] == 1.0 for x in rows), (name, rows)
            assert all(x[2] == (1.0 if success else 0.0) for x in rows), (name, rows)
    elif algo == "ppo":
        rows = ppo_buf.rows
        if stats["n_transitions"] > 0:
            assert len(rows) == stats["n_transitions"], (name, len(rows), stats["n_transitions"])
            assert abs(sum(r[3] for r in rows) - G) < 1e-6, (name, rows, G)
            assert bool(rows[-1][4]) is True, (name, rows[-1])
            # no extra None-action row
            assert abs(rows[-1][3] - (G - sum(r[3] for r in rows[:-1]))) < 1e-6
        else:
            assert len(rows) == 0, (name, rows)
    else:
        rows = [(replay.r[i], replay.d[i], replay.succ[i]) for i in range(replay.size)]
        if stats["n_transitions"] > 0:
            assert len(rows) == stats["n_transitions"], (name, len(rows))
            assert abs(sum(x[0] for x in rows) - G) < 1e-6, (name, rows, G)
            assert rows[-1][1] == 1.0, (name, rows[-1])
            assert rows[-1][2] == (1.0 if success else 0.0), (name, rows[-1])
    return G


def test_all():
    # 1 normal success: 2 valid steps (100,200) then success on step 3 (300)
    sc = [{"done": False, "lat": 100}, {"done": False, "lat": 100},
          {"done": True, "success": True, "failure": "success", "lat": 100}]
    lats = {0: 100.0, 1: 200.0, 2: 300.0}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("success", sc, lats, algo)
        assert st["n_transitions"] == 3 and st["n_buffer_terminal"] == 1
        check_common("normal_success/" + algo, env, rew, st, rp, ns, pb, algo, True, 600.0)
    # 2 normal failure (premature stop)
    sc = [{"done": False, "lat": 100}, {"done": True, "success": False,
                                        "failure": "premature_stop", "lat": 100}]
    lats = {0: 100.0, 1: 200.0}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("premature_stop", sc, lats, algo)
        check_common("premature_stop/" + algo, env, rew, st, rp, ns, pb, algo, False, 300.0)
    # 3 out_of_bounds
    sc = [{"done": True, "success": False, "failure": "out_of_bounds", "lat": 100}]
    lats = {0: 250.0}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("oob", sc, lats, algo)
        check_common("out_of_bounds/" + algo, env, rew, st, rp, ns, pb, algo, False, 250.0)
    # 4 step_cap
    sc = [{"done": True, "success": False, "failure": "step_cap", "lat": 100}]
    lats = {0: 400.0}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("step_cap", sc, lats, algo)
        check_common("step_cap/" + algo, env, rew, st, rp, ns, pb, algo, False, 400.0)
    # 5 valid action -> next state no feasible MEC (must merge terminal into last valid transition)
    sc = [{"done": False, "lat": 100, "feasible": True}, {"feasible": False}]
    lats = {0: 500.0}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("post_valid_no_feasible", sc, lats, algo)
        assert env.failure == "no_feasible_mec", env.failure
        assert st["no_feasible_after_action"] and not st["no_feasible_initial"]
        assert st["n_transitions"] == 1 and st["n_buffer_terminal"] == 1
        # single real transition row only, no fabricated None action row
        check_common("post_valid_no_feasible/" + algo, env, rew, st, rp, ns, pb,
                     algo, False, 500.0)
        if algo == "ppo":
            # last row done=True so GAE chunk cannot cross into next episode
            assert bool(pb.rows[-1][4]) is True
            assert abs(pb.rows[-1][3] - (0.7 * (1 - 500.0 / 80000.0))) < 1e-9
    # 6 initial state no feasible MEC: record termination + full reward, no buffer row
    sc = [{"feasible": False}]
    lats = {}
    for algo in ("dqn", "sac", "ppo"):
        env, rew, st, rp, ns, pb = run_scenario("initial_no_feasible", sc, lats, algo)
        assert env.failure == "no_feasible_mec"
        assert st["no_feasible_initial"] and not st["no_feasible_after_action"]
        assert st["n_transitions"] == 0 and st["n_buffer_terminal"] == 0
        assert abs(st["ep_r"] - 0.7) < 1e-9, st["ep_r"]
        assert abs(st["terminal_sum"] - 0.7) < 1e-9
        if algo == "dqn":
            assert rp.size == 0
        elif algo == "ppo":
            assert len(pb.rows) == 0
        else:
            assert rp.size == 0
    # 7 K7-D reward history SR dynamics (kept in state, not reward)
    rew = U.K7DReward(A, B, UPPER, 100)
    assert abs(rew.sr_base - 0.5) < 1e-12
    rew.begin_episode()
    assert abs(rew.sr_base - 0.5) < 1e-12
    r, rl, rs, term = rew.step(800.0, True, True)
    assert abs(r - theoretical_reward(True, 800.0)) < 1e-9
    assert abs(r - (rl + term)) < 1e-9
    assert abs(term - (0.7 + 0.3)) < 1e-9 and abs(rs - 0.3) < 1e-9
    rew.end_episode(True)
    rew.begin_episode()
    assert abs(rew.sr_base - (1 + 10) / (1 + 20)) < 1e-12  # history updated, reward independent
    # 8 PPO chunks: post-valid-no-feasible episode then normal episode -> terminal boundary preserved
    reward = U.K7DReward(A, B, UPPER, 100)
    ppo_buf = PPOBuffer()
    sc = [{"done": False, "lat": 100, "feasible": True}, {"feasible": False}]
    lats = {0: 500.0}
    env1 = FakeEnv(sc, lats); env1.start(); reward.begin_episode()
    st1 = U.run_episode(env1, reward, "ppo", np.zeros(4, np.float32), env1._meta_at(0),
                        env1.perceive(), lambda s, m: (0 if U.next_state_has_feasible(m) else None, -0.1, 0.2),
                        lambda e, p: (np.ones(4, np.float32) * e.idx, e._meta_at(e.idx)),
                        ppo_buf=ppo_buf, mu_val=0.0)
    reward.end_episode(env1.success)
    sc2 = [{"done": True, "success": True, "failure": "success", "lat": 100}]
    env2 = FakeEnv(sc2, {0: 100.0}); env2.start(); reward.begin_episode()
    st2 = U.run_episode(env2, reward, "ppo", np.zeros(4, np.float32), env2._meta_at(0),
                        env2.perceive(), lambda s, m: (0, -0.1, 0.2),
                        lambda e, p: (np.ones(4, np.float32) * e.idx, e._meta_at(e.idx)),
                        ppo_buf=ppo_buf, mu_val=0.0)
    reward.end_episode(env2.success)
    assert len(ppo_buf.rows) == 2
    assert bool(ppo_buf.rows[0][4]) is True and bool(ppo_buf.rows[1][4]) is True
    # chunk boundary at index 1; no chunk contains rows from both episodes
    chunks, start = [], 0
    for i in range(1, len(ppo_buf.rows) + 1):
        if i == len(ppo_buf.rows) or ppo_buf.rows[i - 1][4] or ppo_buf.rows[i - 1][5]:
            chunks.append((start, i)); start = i
    assert chunks == [(0, 1), (1, 2)], chunks
    print("ALL_K7D_BUFFER_FIX_TESTS_PASSED")


if __name__ == "__main__":
    test_all()
