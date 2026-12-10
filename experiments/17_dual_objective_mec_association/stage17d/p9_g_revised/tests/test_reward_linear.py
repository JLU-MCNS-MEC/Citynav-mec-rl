"""Unit tests for the P9-G revised linear delay-budget reward."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rewards"))

from reward_p9g_linear import P9GLinearBudgetReward, g_ref  # noqa: E402

A = (0.2, 0.8)
B = (0.364, 0.636)
U = 80000.0


def run_episode(weights, delays, success):
    r = P9GLinearBudgetReward(weights[0], weights[1], U, 100)
    total = 0.0
    for i, d in enumerate(delays):
        done = i == len(delays) - 1
        rw, _, _, _ = r.step(d, done, success if done else False)
        total += rw
    return total


def test_success_zero_delay():
    assert abs(run_episode(A, [0.0], True) - 1.0) < 1e-9
    assert abs(run_episode(B, [0.0], True) - 1.0) < 1e-9


def test_failure_max_delay_is_zero():
    assert abs(run_episode(A, [U], False)) < 1e-9
    assert abs(run_episode(B, [U], False)) < 1e-9


def test_failure_below_upper_is_positive():
    d = 10000.0
    got = run_episode(A, [d], False)
    assert abs(got - 0.8 * (1.0 - d / U)) < 1e-9
    assert got > 0.0


def test_no_clip_beyond_upper():
    d = 90000.0
    got = run_episode(A, [d], False)
    assert abs(got - 0.8 * (1.0 - d / U)) < 1e-9
    assert got < 0.0


def test_sum_identity_random_paths():
    rng = random.Random(7)
    for weights in (A, B):
        for success in (False, True):
            for _ in range(50):
                n = rng.randint(1, 200)
                ds = sorted(rng.uniform(0, 400) * (i + 1)
                            for i in range(n))
                total = run_episode(weights, ds, success)
                expect = (weights[0] * (1.0 if success else 0.0)
                          + weights[1] * (1.0 - ds[-1] / U))
                assert abs(total - expect) < 1e-7


def test_stepwise_difference_matches_budget():
    r = P9GLinearBudgetReward(0.2, 0.8, U, 100)
    total, rl, rs, term = r.step(400.0, False, False)
    assert abs(rl - (-0.8 * 400.0 / U)) < 1e-12
    assert rs == 0.0 and term == 0.0
    total2, rl2, rs2, term2 = r.step(1200.0, True, True)
    assert abs(rl2 - (-0.8 * 800.0 / U)) < 1e-12
    assert abs(rs2 - 0.2) < 1e-12
    assert abs(term2 - 1.0) < 1e-12
    assert abs(total2 - (rl2 + term2)) < 1e-12


def test_g_ref_uses_fixed_A_weights():
    assert abs(g_ref(True, 0.0) - 1.0) < 1e-12
    assert abs(g_ref(False, U) - 0.0) < 1e-12
    assert abs(g_ref(False, 10000.0) - 0.8 * (1.0 - 10000.0 / U)) < 1e-12


def test_gated_success_identity():
    from reward_p9g_linear import P9GGatedLinearBudgetReward
    for weights in (A, B, (0.01, 0.99), (0.1, 0.9)):
        for d in (0.0, 10000.0, 80000.0):
            r = P9GGatedLinearBudgetReward(weights[0], weights[1], U, 100)
            total = 0.0
            total += r.step(d, True, True)[0]
            expect = weights[0] + weights[1] * (1.0 - d / U)
            assert abs(total - expect) < 1e-9


def test_gated_failure_is_zero_for_any_delay():
    from reward_p9g_linear import P9GGatedLinearBudgetReward
    for d in (0.0, 400.0, 10000.0, 80000.0, 90000.0):
        r = P9GGatedLinearBudgetReward(0.01, 0.99, U, 100)
        total = 0.0
        for i, dd in enumerate([d * 0.5, d]):
            done = i == 1
            total += r.step(dd, done, False)[0]
        assert abs(total) < 1e-9


def test_gated_stepwise_plus_refund():
    from reward_p9g_linear import P9GGatedLinearBudgetReward
    r = P9GGatedLinearBudgetReward(0.1, 0.9, U, 100)
    total = r.step(400.0, False, False)[0]
    step2, rl, rs, term = r.step(1200.0, True, False)
    total += step2
    assert abs(total) < 1e-12
    assert abs(term - 0.9 * 1200.0 / U) < 1e-12
