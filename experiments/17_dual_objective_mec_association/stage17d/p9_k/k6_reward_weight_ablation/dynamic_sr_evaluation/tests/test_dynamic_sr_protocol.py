#!/usr/bin/env python3
"""Unit tests for dynamic-SR reward / journal resume semantics."""
import json, sys, tempfile
from collections import deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import k6dyn_eval as de
import k_common as kc


def test_expected_sr_empty_and_window():
    assert de.expected_sr([]) == (0.5, 0.5)
    h = [1, 0, 1]
    sb, se = de.expected_sr(h)
    assert abs(sb - (2 + 10) / (3 + 20)) < 1e-12
    assert abs(se - np.clip(sb, 0.2, 1.0)) < 1e-12
    # clipped low
    sb, se = de.expected_sr([0] * 100)
    assert abs(sb - (0 + 10) / 120) < 1e-12 and se == 0.2


def test_online_step_telescopes_to_offline():
    a, b, d_upper = 0.3, 0.7, 80000.0
    for success, d_sum in [(True, 12345.0), (False, 80000.0), (False, 0.0)]:
        h = [1, 1, 0, 1, 0]
        sb, se = de.expected_sr(h)
        reward = kc.SRWeightedReward(a, b, d_upper, 100)
        reward.hist.extend(h)
        assert abs(reward.begin_episode() - sb) < 1e-12
        assert abs(reward.sr_est - se) < 1e-12
        # emulate per-step cumulative latency
        total = 0.0
        for frac in [0.25, 0.5, 0.75, 1.0]:
            done = frac == 1.0
            r, _, _, _ = reward.step(d_sum * frac, done, success and done)
            total += r
        off = de.reward_offline_value(a, b, d_upper, se, success, d_sum)
        assert abs(total - off) < 1e-9, (total, off)


def test_journal_validation_and_truncation_resume():
    tasks = [{"episode_id": f"e{i}", "index": i, "map": "m"} for i in range(4)]
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "journal.jsonl"
        a, b, du = 0.1, 0.9, 80000.0
        h = deque(maxlen=100)
        rows = []
        for i in range(3):
            sb, se = de.expected_sr(h)
            succ = (i != 1)
            d = 1000.0 + 100 * i
            off = de.reward_offline_value(a, b, du, se, succ, d)
            rows.append({"order_idx": i, "episode_id": f"e{i}", "index": i,
                         "sr_base_start": sb, "sr_est_start": se,
                         "success": succ, "d_sum_ms": d,
                         "reward_online": off, "reward_offline": off})
            h.append(1 if succ else 0)
        with jp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        # append partial line -> should truncate and still resume at 3
        with jp.open("ab") as f:
            f.write(b'{"order_idx": 3, "episode_id": "e3"')
        got, hist = de.read_and_validate_journal(jp, tasks, a, b, du)
        assert len(got) == 3 and list(hist) == [1, 0, 1]
        # wrong online reward must fail
        bad = dict(rows[2]); bad["reward_online"] += 10.0
        with jp.open("w") as f:
            for r in rows[:2] + [bad]:
                f.write(json.dumps(r) + "\n")
        try:
            de.read_and_validate_journal(jp, tasks, a, b, du)
            raise AssertionError("expected mismatch failure")
        except SystemExit:
            pass


if __name__ == "__main__":
    test_expected_sr_empty_and_window()
    test_online_step_telescopes_to_offline()
    test_journal_validation_and_truncation_resume()
    print("ALL_DYNAMIC_SR_TESTS_PASSED")
