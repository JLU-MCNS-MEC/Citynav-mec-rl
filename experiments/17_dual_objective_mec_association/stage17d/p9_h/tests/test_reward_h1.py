import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rewards"))
from reward_h1 import P9HPartialGateReward  # noqa: E402


def run(ds, success, lam, U=80000.0, a=0.01, b=0.99):
    r = P9HPartialGateReward(a, b, U, lam)
    r.begin_episode()
    total = 0.0
    cum = 0.0
    for i, d in enumerate(ds):
        cum += d
        done = i == len(ds) - 1
        rt, _, _, _ = r.step(cum, done, success if done else False)
        total += rt
    return total, r.episode_return(success, cum), cum


@pytest.mark.parametrize("lam", [0.0, 0.95, 0.90, 1.0])
def test_success_identity(lam):
    ds = [120.0, 80.0, 300.0, 50.0, 210.0, 40.0]
    total, target, _ = run(ds, True, lam)
    assert abs(total - target) < 1e-6
    # success objective is independent of lambda
    t0, _, _ = run(ds, True, 0.0)
    assert abs(total - t0) < 1e-6


@pytest.mark.parametrize("lam", [0.0, 0.95, 0.90, 1.0])
def test_failure_identity(lam):
    ds = [200.0, 150.0, 90.0]
    total, target, _ = run(ds, False, lam)
    assert abs(total - target) < 1e-6
    if lam == 0.0:
        assert abs(total) < 1e-6


def test_failure_early_stop():
    total, target, _ = run([50.0], False, 0.95)
    assert abs(total - target) < 1e-9


def test_max_steps_boundary():
    U = 80000.0
    total, target, D = run([U / 200.0] * 200, False, 0.90, U=U)
    assert abs(D - U) < 1e-6
    assert abs(total - target) < 1e-6


def test_success_at_boundary():
    total, target, D = run([80000.0], True, 0.95)
    assert abs(D - 80000.0) < 1e-9
    assert abs(total - (0.01 + 0.99 * 0.0)) < 1e-6
    assert abs(total - target) < 1e-6


def test_over_bound_no_clip():
    total, target, D = run([100000.0], False, 0.95)
    assert abs(total - target) < 1e-6
    assert total < 0


def test_lambda_0_equals_full_gate_failure_zero():
    for ds in ([10.0], [1000.0, 500.0], [40000.0]):
        total, _, _ = run(ds, False, 0.0)
        assert abs(total) < 1e-9


def test_lambda_1_equals_no_gate():
    ds = [300.0, 700.0]
    total, target, D = run(ds, False, 1.0)
    assert abs(total - 0.99 * (1 - D / 80000.0)) < 1e-6
    assert abs(total - target) < 1e-6


def test_weights_validation():
    with pytest.raises(ValueError):
        P9HPartialGateReward(0.2, 0.7)
    with pytest.raises(ValueError):
        P9HPartialGateReward(0.01, 0.99, lambda_fail=1.2)


def test_sr_base_state_feature():
    r = P9HPartialGateReward(0.01, 0.99, 80000.0, 0.95, hist=[1, 0, 1, 1])
    assert abs(r.begin_episode() - 0.75) < 1e-12
