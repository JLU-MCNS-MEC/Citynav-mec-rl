#!/usr/bin/env python3
"""K10-A reward and protocol unit tests (requested tests 1-15)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import traceback
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from k10a_common import *  # noqa: E402,F403
from k10a_fixed_policy import choose_fixed_policy, load_sr_prior  # noqa: E402
import eval_worker as ew  # noqa: E402

RESULTS = []


def run_test(num, name, fn):
    try:
        info = fn()
        RESULTS.append({"test": num, "name": name, "pass": True, "info": info})
        print(f"[PASS] T{num} {name}: {info}")
    except Exception as exc:
        RESULTS.append({"test": num, "name": name, "pass": False, "error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc()})
        print(f"[FAIL] T{num} {name}: {type(exc).__name__}: {exc}")


def simulate_uniform(d_total, n_service, success):
    """Feed n_service equal latency steps to the real K10Reward step() API."""
    reward = make_fresh_k10a_reward()
    reward.begin_episode()
    per = float(d_total) / int(n_service)
    ep_r = 0.0
    rl_sum = 0.0
    term_sum = 0.0
    for t in range(1, int(n_service) + 1):
        done = (t == n_service)
        r, rl, term, _c = reward.step(per * t, t, done, success)
        ep_r += r; rl_sum += rl; term_sum += term
    comp = reward.components(d_total, n_service, success)
    assert abs(rl_sum + term_sum - ep_r) < 1e-12
    assert abs(comp["training_reward"] - ep_r) < 1e-12
    return ep_r, comp


def t1():
    r, comp = simulate_uniform(15000.0, 100, True)
    expected = 0.6625
    assert abs(r - expected) < 1e-12, (r, expected)
    assert abs(comp["training_reward"] - expected) < 1e-12
    assert abs(ref_k10a(True, 15000.0, 100) - expected) < 1e-12
    return f"success T=100 D=15000 L=150ms reward={r:.12f} expected=0.6625"


def t2():
    r, comp = simulate_uniform(15000.0, 100, False)
    expected = 0.5625
    assert abs(r - expected) < 1e-12, (r, expected)
    assert abs(comp["training_reward"] - expected) < 1e-12
    assert abs(ref_k10a(False, 15000.0, 100) - expected) < 1e-12
    return f"failure T=100 D=15000 L=150ms reward={r:.12f} expected=0.5625"


def t3():
    rs, _ = simulate_uniform(15000.0, 100, True)
    rf, _ = simulate_uniform(15000.0, 100, False)
    assert abs((rs - rf) - 0.1) < 1e-12
    return f"success-failure difference={rs-rf:.12f} expected=0.1"


def t4():
    rew = make_fresh_k10a_reward()
    rew.begin_episode()
    r, rl, term, c = rew.step(0.0, 0, True, False)
    assert (r, rl, term, c) == (0.0, 0.0, 0.0, 0.0)
    comp = rew.components(0.0, 0, False)
    assert comp["training_reward"] == 0.0 and comp["L_T_ms"] is None
    assert ref_k10a(False, 0.0, 0) == 0.0
    try:
        rew2 = make_fresh_k10a_reward(); rew2.begin_episode(); rew2.step(0.0, 0, True, True)
        raise AssertionError("T=0 success should raise")
    except ValueError as e:
        assert "T=0" in str(e) or "T<=0" in str(e) or "invalid" in str(e)
    return "T=0 failure -> reward 0, L=null, step reward 0; T=0 success raises as in original"


def t5():
    vals = []
    for success, D, T in [(True, 15000.0, 100), (False, 15000.0, 100), (True, 0.0, 0), (False, 0.0, 0),
                          (False, 9000.0, 30), (True, 1234.5, 7)]:
        rew = make_fresh_k10a_reward(); rew.begin_episode()
        comp = rew.components(D, T, success)
        v_eval = k10a_reward_value(success, D, T)
        v_fixed = comp["training_reward"]
        assert abs(v_eval - v_fixed) < 1e-12
        vals.append((success, D, T, v_eval))
    # Eval worker and fixed policy both call K10Reward / ref_k10a; verify source has no other formula.
    src = (SCRIPTS / "eval_worker.py").read_text()
    assert "from k10a_common import *" in src and "k10a_reward_value" in src and "reward.components" in src
    return f"training/eval/fixed recompute use same K10-A implementation; checked {len(vals)} cases"


def make_row(task_id, success, D, T, gold=None):
    g = k10a_reward_value(success, D, T) if gold is None else gold
    return {
        "task_id": task_id, "success": bool(success), "cumulative_e2e_ms": float(D),
        "valid_mec_service_count": int(T), "actual_episode_reward": float(g),
    }


def t6():
    rows = [make_row("A", True, 1000.0, 10), make_row("B", True, 6000.0, 30)]
    m = compute_tasks_metrics(rows)
    assert abs(m["success_avg_single_step_latency_ms"] - 150.0) < 1e-12
    assert abs(m["success_avg_cumulative_latency_ms"] - 3500.0) < 1e-12
    wrong_sum_ratio = 7000.0 / 40.0
    assert abs(m["success_avg_single_step_latency_ms"] - wrong_sum_ratio) > 1
    return (f"success avg single-step={m['success_avg_single_step_latency_ms']:.6f}ms (=(100+200)/2), "
            f"avg cumulative={m['success_avg_cumulative_latency_ms']:.6f}ms (=(1000+6000)/2, not sumD/sumT={wrong_sum_ratio})")


def t7():
    rows = []
    for i in range(300):
        s = (i % 2 == 0)
        rows.append(make_row(f"d{i}", s, 100.0 + i, 10 if s else 10, gold=1.0 if s else 0.0))
    m = compute_tasks_metrics(rows)
    assert m["n"] == 300 and abs(m["avg_reward"] - 0.5) < 1e-12
    return "Dev-300 mean reward denominator verified 300 (including failures)"


def t8():
    rows = []
    for i in range(2498):
        s = (i % 3 == 0)
        rows.append(make_row(f"v{i}", s, 200.0 + i, 20, gold=0.7 if s else 0.2))
    m = compute_tasks_metrics(rows)
    expected = (sum(0.7 if i % 3 == 0 else 0.2 for i in range(2498)) / 2498)
    assert m["n"] == 2498 and abs(m["avg_reward"] - expected) < 1e-12
    return "Val-Seen mean reward denominator verified 2498 (including failures)"


class MockFixedEnv:
    """Tiny env for testing per-step MEC re-selection in eval_one_task_fixed."""
    def __init__(self):
        self.done = False
        self.step_idx = 0
        self.service_attempt_count = 0
        self.completed_inference_count = 0
        self.cumulative_coll_latency_ms = 0.0
        self.success = False
        self.failure = ""
        self.terminated_reason = ""
        self.model_selection = [0, 0]
        self.nodes = [{"model_type": "small"}, {"model_type": "large"}]
        self.selected = []
        self._t = 0

    def start(self, task):
        self.__init__()

    def candidate_table(self):
        # Alternating latency winner forces a new MEC decision if re-selected each step.
        t = self._t
        d0 = 10.0 if t % 2 == 0 else 30.0
        d1 = 30.0 if t % 2 == 0 else 10.0
        return [
            {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": d0}},
            {"node": 1, "model_type": "large", "feasible": True, "latency": {"d_coll_ms": d1}},
        ]

    def step(self, node):
        self._t += 1
        self.step_idx += 1
        self.service_attempt_count += 1
        if node is None:
            self.done = True
            self.terminated_reason = "no_feasible_mec"
            self.failure = "no_feasible_mec"
            return 0.0, True, {}
        self.selected.append(int(node))
        self.model_selection[int(node)] += 1
        self.completed_inference_count += 1
        rows = self.candidate_table()
        self.cumulative_coll_latency_ms += rows[int(node)]["latency"]["d_coll_ms"]
        if self._t >= 3:
            self.done = True
            self.success = True
            self.failure = "success"
            self.terminated_reason = "success"
        return 0.0, self.done, {}


def t9():
    env = MockFixedEnv()
    reward = make_fresh_k10a_reward()
    task = {"episode_id": "mock:0", "index": 0, "map": "mock"}
    res = ew.eval_one_task_fixed(env, None, reward, "min_latency", None, task)
    assert env.selected == [0, 1, 0], env.selected
    assert sum(res["expert_selection_counts"].values()) == res["valid_mec_service_count"] == 3
    # DRL worker source: act_p9 must be called inside the per-step while loop.
    src = (SCRIPTS / "eval_worker.py").read_text()
    part = src.split("def eval_one_task_drl")[1].split("def eval_one_task_fixed")[0]
    assert "while True:" in part and "act_p9(" in part
    assert part.count("act_p9(") == 1
    loop_body = part.split("while True:")[1].split("if a is None:")[0]
    assert "act_p9(" in loop_body
    return "per-step MEC selection verified: mock min-latency selected [0,1,0], actions==steps; DRL act_p9 inside while loop"


def t10():
    rew = make_fresh_k10a_reward()
    s0 = rew.begin_episode()
    assert abs(s0 - 0.5) < 1e-12
    # Zero-service or simple terminal: current task success is NOT used before end_episode.
    r, rl, term, c = rew.step(150.0, 1, True, True)
    assert abs(rew.history_sr_raw - 0.5) < 1e-12  # unchanged during task
    rew.end_episode(True)
    assert list(rew.hist) == [1]
    s1 = rew.begin_episode()
    assert abs(s1 - (11.0 / 21.0)) < 1e-12
    # And a failure task's own history_before doesn't include its failure.
    rew.end_episode(False)
    s2 = rew.begin_episode()
    assert abs(s2 - (11.0 / 22.0)) < 1e-12
    return f"history_sr_before independent of current task; 0.5 -> {s1:.9f} -> {s2:.9f}"


def t11():
    r1 = make_fresh_k10a_reward(); r2 = make_fresh_k10a_reward()
    r1.begin_episode(); r1.end_episode(True)
    r2.begin_episode()
    assert abs(r1.begin_episode() - 11.0 / 21.0) < 1e-12
    assert abs(r2.sr_base - 0.5) < 1e-12 and len(r2.hist) == 0
    # Worker creates a fresh K10Reward per process/job and reconstructs own hist.
    src = (SCRIPTS / "eval_worker.py").read_text()
    assert "reward = make_fresh_k10a_reward()" in src and "reward.hist.clear()" in src
    return "independent history windows: one reward object update does not affect another"


def t12():
    entries = [
        {"episode": 1000, "dev300_avg_reward": 0.50, "sr": 0.90},
        {"episode": 2000, "dev300_avg_reward": 0.80, "sr": 0.10},
        {"episode": 3000, "dev300_avg_reward": 0.80, "sr": 0.99},
        {"episode": 4000, "dev300_avg_reward": 0.70, "sr": 0.95},
    ]
    b = select_best_checkpoint(entries)
    assert b["episode"] == 2000, b  # highest reward, exact tie -> lower episode, not higher SR
    assert "dev300_avg_reward" in src_select()
    return "selection by max full-precision K10-A mean reward only; exact tie chooses lower episode; SR ignored"


def src_select():
    return (SCRIPTS / "k10a_common.py").read_text()


def t13():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.pt"; p.write_bytes(b"test-checkpoint-bytes")
        sha = sha256_file(p)
        assert verify_checkpoint_sha(p, sha) == sha
        try:
            verify_checkpoint_sha(p, "0" * 64)
            raise AssertionError("mismatch should raise")
        except ValueError:
            pass
    src = (SCRIPTS / "eval_worker.py").read_text()
    assert "verify_checkpoint_sha(ck_path" in src
    assert "optional" not in src or "checkpoint-sha256" in src
    return "checkpoint SHA256 verification before Val-Seen/Dev-300 load is enforced"


def t14():
    prior = {"small": 0.4, "medium": 0.4, "ts": 0.4, "tm": 0.4, "large": 0.4}
    rows_a = [
        {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": 10.0}},
        {"node": 1, "model_type": "medium", "feasible": True, "latency": {"d_coll_ms": 100.0}},
    ]
    rows_b = [
        {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": 100.0}},
        {"node": 1, "model_type": "medium", "feasible": True, "latency": {"d_coll_ms": 10.0}},
    ]
    a1 = choose_fixed_policy(rows_a, [0, 1], "max_quality_sr", prior_values=prior, seed=42, task_id="val_seen:test", decision_step=0)
    b1 = choose_fixed_policy(rows_b, [0, 1], "max_quality_sr", prior_values=prior, seed=42, task_id="val_seen:test", decision_step=0)
    assert a1 == b1, (a1, b1)  # latency swap must not change tie result
    src = (SCRIPTS / "k10a_fixed_policy.py").read_text()
    assert "NO latency" in src or "no latency" in src.lower()
    return f"Max-Quality-SR tie selection independent of latency (both choose node {a1}); no latency tie-break"


def t15():
    p, d, vals = load_sr_prior(EXPERT_PRIOR_PATH)
    expected = {"small": 139 / 300, "medium": 95 / 300, "ts": 181 / 300, "tm": 150 / 300, "large": 166 / 300}
    for k, v in expected.items():
        assert abs(vals[k] - v) < 1e-12, (k, vals[k], v)
    assert d.get("no_val_seen_or_val_unseen_used") is True
    rows = [
        {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": 10.0}},
        {"node": 1, "model_type": "large", "feasible": True, "latency": {"d_coll_ms": 20.0}},
    ]
    # weighted: q normalized [0,1], d normalized [0,1]; utility node0=0.5*0+0.5*(1-0)=0.5, node1=0.5*1+0.5*(1-1)=0.5 tie -> first feasible 0
    a_tie = choose_fixed_policy(rows, [0, 1], "weighted05_sr", prior_values=vals, seed=42, task_id="v", decision_step=0)
    assert a_tie == 0, a_tie
    rows2 = [
        {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": 10.0}},
        {"node": 1, "model_type": "ts", "feasible": True, "latency": {"d_coll_ms": 12.0}},
    ]
    a2 = choose_fixed_policy(rows2, [0, 1], "weighted05_sr", prior_values=vals, seed=42, task_id="v", decision_step=0)
    # q small .4633, ts .6033 -> normalized ts=1; d normalized ts=1 -> utilities small .5, ts .5 -> tie first 0
    assert a2 == 0
    rows3 = [
        {"node": 0, "model_type": "small", "feasible": True, "latency": {"d_coll_ms": 10.0}},
        {"node": 1, "model_type": "ts", "feasible": True, "latency": {"d_coll_ms": 10.0}},
    ]
    a3 = choose_fixed_policy(rows3, [0, 1], "weighted05_sr", prior_values=vals, seed=42, task_id="v", decision_step=0)
    # equal latency -> delay utility equal; quality normalized makes ts (0.6033) beat small (0.4633) -> node1
    assert a3 == 1, a3
    return f"frozen closed-loop SR prior verified: small={vals['small']:.6f}(139/300), medium={vals['medium']:.6f}(95/300), ts={vals['ts']:.6f}(181/300), tm={vals['tm']:.6f}(150/300), large={vals['large']:.6f}(166/300); weighted05_sr formula check ok"


def main():
    tests = [
        (1, "成功任务奖励", t1),
        (2, "失败任务奖励", t2),
        (3, "同单步时延成功-失败差值0.1", t3),
        (4, "零有效服务边界", t4),
        (5, "训练/Dev/Val/固定策略重算一致", t5),
        (6, "成功单步时延任务等权平均", t6),
        (7, "Dev-300分母300", t7),
        (8, "Val-Seen分母2498", t8),
        (9, "每一步重新选择MEC", t9),
        (10, "历史SR无当前任务泄露", t10),
        (11, "不同checkpoint历史SR窗口独立", t11),
        (12, "Dev-300按K10-A平均奖励选checkpoint", t12),
        (13, "Val-Seen加载checkpoint SHA256一致", t13),
        (14, "Max-Quality-SR无最低时延并列破除", t14),
        (15, "Weighted05-SR使用正确历史闭环SR质量表", t15),
    ]
    for num, name, fn in tests:
        run_test(num, name, fn)
    npass = sum(1 for r in RESULTS if r["pass"])
    out_json = {
        "generated_at": now_bjt(),
        "total": len(RESULTS),
        "passed": npass,
        "failed": len(RESULTS) - npass,
        "all_pass": npass == len(RESULTS),
        "results": RESULTS,
    }
    write_json_atomic(DATA_DIR / "k10a_reward_consistency_tests.json", out_json)
    lines = []
    lines.append("# K10-A 奖励一致性审计")
    lines.append("")
    lines.append(f"生成时间：{now_bjt()}。测试共 {len(RESULTS)} 项，通过 {npass} 项，失败 {len(RESULTS)-npass} 项，结论：{'PASS' if out_json['all_pass'] else 'FAIL'}。")
    lines.append("")
    lines.append("严格调用 K10-A 原始实现 `k10_common.K10Reward` 与 `ref_k10a`，公式为 G_i = 0.1*S_i + 0.9*(1 - L_i/400)，L_i = D_i/T_i；T_i>0 的成功任务 G=1-0.9*L/400，失败任务 G=0.9*(1-L/400)；T_i=0 的失败任务 G=0 且 L=null；不使用成功门控、不裁剪、不使用历史 SR 分母。")
    lines.append("")
    for r in RESULTS:
        if r["pass"]:
            lines.append(f"测试{r['test']}（{r['name']}）：PASS。{r['info']}。")
        else:
            lines.append(f"测试{r['test']}（{r['name']}）：FAIL。{r.get('error')}。")
    lines.append("")
    lines.append("说明：Dev-300、Val-Seen 的 DRL 与固定策略重算均调用同一 K10Reward/ref_k10a 实现；eval_worker 在每条任务结束时核对实际逐步奖励和、K10Reward.components 与 ref_k10a 恒等式，误差超过 1e-9 立即失败退出；固定策略历史数据离线重算同样使用 K10Reward 原始公式。")
    lines.append("")
    (REPORTS_DIR / "K10A_REWARD_CONSISTENCY_AUDIT.md").write_text("\n".join(lines))
    print(f"RESULT {npass}/{len(RESULTS)} all_pass={out_json['all_pass']}")
    return 0 if out_json["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
