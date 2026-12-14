#!/usr/bin/env python3
"""Unit tests for the three K7 reward mechanisms."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rewards_k7 as rk  # noqa: E402


def rollout(mech, d_parts, success, final_done=True):
    r = rk.make_reward(mech)
    r.begin_episode()
    total = 0.0
    d = 0.0
    for i, part in enumerate(d_parts):
        d += part
        done = final_done and i == len(d_parts) - 1
        step, _, _, _ = r.step(d, done, success and done)
        total += step
    return total


def test_named_values():
    cases = {  # success D=8000, failure D=4000
        "A": (0.91, 0.855),
        "B": (0.91, -0.045),
        "C": (0.91, 0.0),
    }
    for m, (succ, fail) in cases.items():
        r = rk.make_reward(m)
        assert abs(r.components(8000.0, True)["episode_return"] - succ) < 1e-9, m
        assert abs(r.components(4000.0, False)["episode_return"] - fail) < 1e-9, m


def test_edges():
    for m in ("A", "B", "C"):
        r = rk.make_reward(m)
        g0 = r.components(0.0, False)["episode_return"]
        gu = r.components(80000.0, True)["episode_return"]
        gx = r.components(120000.0, True)["episode_return"]
        assert math.isfinite(g0) and math.isfinite(gu) and math.isfinite(gx)
        if m == "A":
            assert abs(g0 - 0.9) < 1e-9 and abs(gu - 0.1) < 1e-9
            assert abs(gx + 0.35) < 1e-9
        elif m == "B":
            assert abs(g0) < 1e-9 and abs(gu - 0.1) < 1e-9
            assert abs(gx + 0.35) < 1e-9
        else:
            assert abs(g0) < 1e-9 and abs(gu - 0.1) < 1e-9
            assert abs(gx - 0.1) < 1e-9


def test_telescope_and_failure_zero():
    parts = [1200.0, 900.0, 2500.0, 400.0]
    for m in ("A", "B", "C"):
        succ = rollout(m, parts, True)
        ref = rk.make_reward(m).components(sum(parts), True)["episode_return"]
        assert abs(succ - ref) < 1e-9, (m, succ, ref)
        fail = rollout(m, parts, False)
        fref = rk.make_reward(m).components(sum(parts), False)["episode_return"]
        assert abs(fail - fref) < 1e-9, (m, fail, fref)
    assert abs(rollout("C", [999.0, 1.0], False)) < 1e-12


def test_timeout_and_truncation():
    for m in ("A", "B", "C"):
        # timeout: terminal step, success False
        r = rk.make_reward(m)
        r.begin_episode()
        r.step(1000.0, False, False)
        total = r.step(2000.0, True, False)[0]
        tsum, _, _, _ = r.step(2000.0, True, False)  # not used
        ref = r.components(2000.0, False)["episode_return"]
        # only the first terminal call counts in trainer; recompute directly
        r2 = rk.make_reward(m)
        r2.begin_episode()
        tot = 0.0
        for d, done in ((1000.0, False), (2000.0, True)):
            tot += r2.step(d, done, False)[0]
        assert abs(tot - ref) < 1e-9, (m, tot, ref)
        # truncation at cap followed by finalize
        r3 = rk.make_reward(m)
        r3.begin_episode()
        tot = r3.step(500.0, False, False)[0]
        tot += r3.step(1500.0, True, False)[0]
        assert abs(tot - r3.components(1500.0, False)["episode_return"]) < 1e-9


def test_no_sr_in_reward():
    # Reward values must not change when the historical-SR tracker changes.
    for m in ("A", "B", "C"):
        r1 = rk.make_reward(m)
        r2 = rk.make_reward(m)
        for _ in range(100):
            r1.end_episode(True)
            r2.end_episode(False)
        r1.begin_episode(); r2.begin_episode()
        assert r1.sr_base != r2.sr_base
        for d in (0.0, 8000.0, 80000.0, 120000.0):
            for s in (True, False):
                assert abs(r1.components(d, s)["episode_return"]
                           - r2.components(d, s)["episode_return"]) < 1e-12


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("PASS", name)
    print("ALL PASS")
