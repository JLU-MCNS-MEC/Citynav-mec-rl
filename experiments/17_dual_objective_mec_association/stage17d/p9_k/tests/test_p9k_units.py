#!/usr/bin/env python3
"""P9-K0 unit tests: base reward, SR constraint, replay resampling, mu."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import k_common as kc                                  # noqa: E402
from reward_p9g_linear import P9GLinearBudgetReward    # noqa: E402


def test_base_reward_identity():
    U = 80000.0
    for success in (False, True):
        for D in (0.0, 1234.5, 40000.0, 80000.0):
            r = P9GLinearBudgetReward(0.01, 0.99, U, 100)
            r.begin_episode()
            # simulate 3 steps whose final cumulative delay is D
            total = 0.0
            for k, d in enumerate((D / 3, 2 * D / 3, D)):
                done = k == 2
                rr, _, _, _ = r.step(d, done, success)
                total += rr
            g = 0.01 * (1.0 if success else 0.0) + 0.99 * (1 - D / U)
            assert abs(total - g) < 1e-9, (success, D, total, g)


def test_mu_identity_and_replay_resampling():
    U = 80000.0
    D = 20000.0
    mu = 0.3
    g_base = 0.01 + 0.99 * (1 - D / U)
    # one terminal transition carrying the full episode return
    rep = kc.ReplayK(1, 1, 8, 0)
    rep.add_k(np.zeros(1, np.float32), np.ones(1, np.float32), 0,
              g_base, np.zeros(1, np.float32), np.ones(1, np.float32), 1.0, 1.0)
    rep.mu = mu
    _, _, _, r_s, _, _, _ = rep.sample(1, "cpu")
    assert abs(float(r_s[0]) - (g_base + mu * 0.5)) < 1e-6
    # failed terminal: S=0
    rep2 = kc.ReplayK(1, 1, 8, 0)
    rep2.add_k(np.zeros(1, np.float32), np.ones(1, np.float32), 0,
               g_base, np.zeros(1, np.float32), np.ones(1, np.float32), 1.0, 0.0)
    rep2.mu = mu
    _, _, _, r_s, _, _, _ = rep2.sample(1, "cpu")
    assert abs(float(r_s[0]) - (g_base - mu * 0.5)) < 1e-6


def test_nstep_succ_once():
    rep = kc.ReplayK(1, 1, 32, 0)
    ns = kc.NStepK(3, rep)
    for k in range(5):
        ns.add(np.zeros(1, np.float32), np.ones(1, np.float32), 0,
               1.0, k == 4, np.zeros(1, np.float32), np.ones(1, np.float32),
               k == 4)
    mu = 0.2
    # rows 0-1: non-terminal n-step (d=0); rows 2-4: terminal flush
    assert list(rep.d[:5]) == [0.0, 0.0, 1.0, 1.0, 1.0], rep.d[:5]
    assert list(rep.succ[:5]) == [0.0, 0.0, 1.0, 1.0, 1.0], rep.succ[:5]
    r_opt = rep.r[:5] + mu * (rep.succ[:5] - 0.5) * rep.d[:5]
    assert np.allclose(r_opt, [3.0, 3.0, 3.1, 2.1, 1.1]), r_opt


def test_mu_controller():
    m = kc.MuController(init=0.0, eta=0.05, window=10)
    for _ in range(10):
        m.observe(False)
    out = m.maybe_update(10, True)
    assert out is not None and abs(m.mu - 0.025) < 1e-12
    for _ in range(10):
        m.observe(True)
    m.maybe_update(20, True)
    assert m.mu < 0.025 and m.mu >= 0.0
    # projection: many successes cannot drive mu below 0
    for _ in range(10):
        m.observe(True)
    m.maybe_update(30, True)
    assert m.mu == 0.0
    # window not full -> no update
    m2 = kc.MuController(0.0, 0.05, 100)
    for _ in range(50):
        m2.observe(False)
    assert m2.maybe_update(50, True) is None


def test_k2env_start_clears_percept_cache():
    """The one-step percept cache must not leak across episodes."""
    env = kc.K2Env.__new__(kc.K2Env)
    env._percept_cache = object()
    orig = kc.base.EpisodeEnv17.start
    calls = []
    kc.base.EpisodeEnv17.start = lambda self, task: calls.append(task)
    try:
        env.start("task0")
    finally:
        kc.base.EpisodeEnv17.start = orig
    assert env._percept_cache is None
    assert calls == ["task0"]


def main():
    test_base_reward_identity()
    test_mu_identity_and_replay_resampling()
    test_nstep_succ_once()
    test_mu_controller()
    test_k2env_start_clears_percept_cache()
    print("P9-K unit tests passed")


if __name__ == "__main__":
    main()
