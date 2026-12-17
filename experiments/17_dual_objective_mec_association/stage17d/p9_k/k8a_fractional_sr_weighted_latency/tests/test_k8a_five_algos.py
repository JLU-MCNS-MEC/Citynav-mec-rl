#!/usr/bin/env python3
"""Unit test for K8-A PPO raw-reward buffer (five-algorithm extension)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from k8a_common import K8APpoBuffer, D_UPPER_MS


def main():
    b = K8APpoBuffer(D_UPPER_MS)
    b.set_eta(25000.0)
    s = np.zeros(159, np.float32); m = np.ones(10, np.float32)
    s2 = np.ones(159, np.float32); m2 = np.ones(10, np.float32)
    # nonterminal: delay 1000, no success
    b.add(s, m, 1, 1000.0, 0.0, False, -1.0, 0.5, s2, m2, 25000.0, -1000.0 / D_UPPER_MS)
    # terminal success: delay 2000, success term
    b.add(s, m, 2, 2000.0, 1.0, True, -1.5, 0.7, s2, m2, 25000.0, (-2000.0 + 25000.0) / D_UPPER_MS)
    # terminal failure: delay 500, no success
    b.add(s, m, 3, 500.0, 0.0, True, -2.0, 0.1, s2, m2, 25000.0, -500.0 / D_UPPER_MS)
    assert len(b) == 3
    rows = b.rows
    assert len(rows) == 3 and all(len(r) == 10 for r in rows)
    r0 = rows[0][3]
    r1 = rows[1][3]
    r2 = rows[2][3]
    assert abs(r0 - (-1000.0 / D_UPPER_MS)) < 1e-9
    assert abs(r1 - ((25000.0 - 2000.0) / D_UPPER_MS)) < 1e-9
    assert abs(r2 - (-500.0 / D_UPPER_MS)) < 1e-9
    # eta change: only terminal-success reward changes when recomputed at current eta
    b.set_eta(40000.0)
    rows2 = b.rows
    assert abs(rows2[0][3] - r0) < 1e-12
    assert abs(rows2[2][3] - r2) < 1e-12
    assert abs(rows2[1][3] - ((40000.0 - 2000.0) / D_UPPER_MS)) < 1e-9
    assert abs((rows2[1][3] - r1) - 15000.0 / D_UPPER_MS) < 1e-9
    # collected-eta audit exact on raw rows
    aud = b.audit()
    assert aud["n"] == 3 and aud["max_abs_recompute_at_collected_eta"] <= 1e-9
    assert aud["nonterminal_succ_term_nonzero"] == 0 and aud["finite"]
    # nonterminal succ_term is rejected
    try:
        b.add(s, m, 1, 1.0, 1.0, False, -1.0, 0.5, s2, m2, 25000.0, 0.0)
        raise AssertionError("expected reject")
    except ValueError:
        pass
    # state roundtrip
    sd = b.state_dict()
    b2 = K8APpoBuffer(D_UPPER_MS)
    b2.load_state_dict(sd)
    assert abs(b2.eta_current - 40000.0) < 1e-12 and len(b2) == 3
    rr = b2.rows
    for x, y in zip(rows2, rr):
        assert abs(float(x[3]) - float(y[3])) < 1e-12
    b2.clear(); assert len(b2) == 0
    print("K8A_FIVE_ALGOS_PPO_BUFFER_TEST_PASSED")


if __name__ == "__main__":
    main()
