#!/usr/bin/env python3
"""Unit tests for K6 extension weights using the real K6 SRWeightedReward."""
import sys
from pathlib import Path

import numpy as np

P9K = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(P9K / "scripts"))
import k_common as kc  # noqa: E402

NEW = [(0.30, 0.70), (0.40, 0.60), (0.50, 0.50)]


def make(a, b, hist=None):
    r = kc.SRWeightedReward(a, b, 80000.0, 100)
    if hist is not None:
        r.hist.extend(hist)
    return r


def test_sr_est_and_formula():
    # 50 successes / 100 -> sr_base=(50+10)/120=0.5, clip 0.5
    hist = [1] * 50 + [0] * 50
    for a, b in NEW:
        r = make(a, b, hist)
        sb = r.begin_episode()
        assert abs(sb - 0.5) < 1e-12
        assert abs(r.sr_est - 0.5) < 1e-12
        scale = 80000.0 * 0.5
        for s in (True, False):
            for d in (0.0, 8000.0, 40000.0, 80000.0, 120000.0):
                g = a * (1 if s else 0) + b * (1 - d / scale)
                assert abs(g - (a * (1 if s else 0) + b * (1 - d / r.scale))) < 1e-12
    # specific values for 0.3/0.7: D=8000 -> 0.3+0.7*0.8=0.86 / 0.56
    r = make(0.3, 0.7, hist); r.begin_episode()
    gs = 0.3 + 0.7 * (1 - 8000 / r.scale)
    gf = 0.7 * (1 - 8000 / r.scale)
    assert abs(gs - 0.86) < 1e-12 and abs(gf - 0.56) < 1e-12


def test_clip_and_hist_window():
    for a, b in NEW:
        r = make(a, b, [0] * 100)
        r.begin_episode()
        assert abs(r.sr_base - 10.0 / 120.0) < 1e-12
        assert abs(r.sr_est - 0.2) < 1e-12
        assert abs(r.scale - 16000.0) < 1e-12
        r2 = make(a, b, [1] * 100)
        r2.begin_episode()
        assert abs(r2.sr_base - 110.0 / 120.0) < 1e-12
        assert abs(r2.sr_est - 110.0 / 120.0) < 1e-12
        # window updates only after episode; 105 successes -> last 100 kept
        r3 = make(a, b, [1] * 100)
        r3.end_episode(False)
        assert len(r3.hist) == 100 and sum(r3.hist) == 99


def test_step_telescope_all_mechanisms():
    for a, b in NEW:
        for success in (True, False):
            for parts in ([1000.0, 2000.0, 500.0], [0.0, 50000.0, 0.0],
                          [8000.0]):
                r = make(a, b, [1] * 50 + [0] * 50)
                sb = r.begin_episode()
                sr_est = r.sr_est
                assert abs(sr_est - 0.5) < 1e-12
                total = 0.0
                d = 0.0
                for i, p in enumerate(parts):
                    d += p
                    done = i == len(parts) - 1
                    step, rl, rs, term = r.step(d, done, success and done)
                    total += step
                g = a * (1 if success else 0) + b * (1 - d / (80000.0 * sr_est))
                assert abs(total - g) < 1e-9, (a, b, success, total, g)
                # non-terminal steps have no terminal constant
                r2 = make(a, b, [1] * 50 + [0] * 50); r2.begin_episode()
                st, _, _, tm = r2.step(100.0, False, False)
                assert abs(tm) < 1e-12
                assert abs(st + b * 100.0 / (80000.0 * 0.5)) < 1e-9


def test_sr_base_fixed_within_episode():
    for a, b in NEW:
        r = make(a, b, [0] * 100)
        r.begin_episode()
        before = r.sr_base
        for d in (100.0, 500.0, 2000.0):
            r.step(d, False, False)
        assert r.sr_base == before
        r.end_episode(True)
        assert r.sr_base == before  # updated only at next begin_episode
        r.begin_episode()
        assert r.sr_base != before


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("PASS", name)
    print("ALL PASS")
