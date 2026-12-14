#!/usr/bin/env python3
"""K6 reward unit tests: three weight pairs, telescope identity."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np
import k_common as kc

WEIGHTS = ((0.01, 0.99), (0.10, 0.90), (0.20, 0.80))
D_REF = 80000.0


def run(a, b, success, Ds, hist=None):
    r = kc.SRWeightedReward(a, b, D_REF, 100)
    if hist:
        r.hist.extend(hist)
    r.begin_episode()
    sr = r.sr_est
    tot = 0.0
    for i, d in enumerate(Ds):
        done = i == len(Ds) - 1
        rr, _, _, _ = r.step(d, done, success)
        tot += rr
    return tot, sr


def main():
    for a, b in WEIGHTS:
        assert abs(a + b - 1.0) < 1e-12
        for success in (False, True):
            for D in (0.0, 1234.5, 20000.0, 40000.0):
                Ds = [D / 3, 2 * D / 3, D]
                tot, sr = run(a, b, success, Ds)
                want = a * (1.0 if success else 0.0) + b * (1 - D / (D_REF * sr))
                assert abs(tot - want) < 1e-6, (a, b, success, D, tot, want)
    # hist smoothing: one failure -> (0+10)/(1+20)
    r = kc.SRWeightedReward(0.1, 0.9, D_REF, 100)
    r.hist.append(0)
    r.begin_episode()
    assert abs(r.sr_est - 10 / 21) < 1e-6
    # mu is absent: reward must not depend on any multiplier state
    assert not hasattr(kc.SRWeightedReward(0.2, 0.8), "mu")
    print("K6 reward tests passed")


if __name__ == "__main__":
    main()
