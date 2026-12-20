#!/usr/bin/env python3
"""Pre-training / reuse audit for K11-A Extension."""
from __future__ import annotations
import json, sys, subprocess
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec
import ext_metrics as em
from k10_common import K10Reward, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA
from k11_common import load_expert_quality_tables, state_layout, assemble_state_k11, make_k11_reward, sha256_file, build_state_k11

EXT = ec.EXT_ROOT
out = {"audit_pass": True, "checks": {}, "errors": []}
def chk(name, cond, detail=None):
    out["checks"][name] = {"pass": bool(cond), "detail": detail}
    if not cond:
        out["audit_pass"] = False; out["errors"].append(name)

qt, q_sr, prior_values = ec.load_q_sr()
chk("q_sr_order", qt["order"] == ["small", "medium", "ts", "tm", "large"], qt["order"])
exp_counts = {"small": 139, "medium": 95, "ts": 181, "tm": 150, "large": 166}
cnt_ok = all(abs(float(qt["expert_checks"][k]["closed_loop_success_count"]) - exp_counts[k]) == 0 and
             abs(float(qt["expert_checks"][k]["Q_SR"]) - exp_counts[k] / 300.0) < 1e-7 for k in exp_counts)
chk("q_sr_expected_counts", cnt_ok, {k: qt["expert_checks"][k]["closed_loop_success_count"] for k in exp_counts})
chk("q_sr_prior_frozen", bool(qt["prior_raw"].get("frozen")) and bool(qt["prior_raw"].get("no_val_seen_or_val_unseen_used")),
    {"prior_sha256": qt["prior_sha256"], "prior_path": qt["prior_path"]})
chk("q_sr_raw_values", [float(x) for x in q_sr] == [v for v in q_sr.tolist()], [float(x) for x in q_sr])

# state layout/assembly
layout = state_layout("K11-A")
groups = {g["name"]: g for g in layout}
chk("state_dim_159", sum(g["dim"] for g in layout) == 159, sum(g["dim"] for g in layout))
chk("state_layout_indices_154_159", groups.get("expert_closed_loop_sr_5", {}).get("start") == 154 and groups["expert_closed_loop_sr_5"]["end"] == 159 and groups["expert_closed_loop_sr_5"]["dim"] == 5)
base = np.linspace(0, 1, 154, dtype=np.float32)
s_k11a = assemble_state_k11(base, q_sr, qt["q_f1"], "K11-A")
s_k10a = assemble_state_k11(base, q_sr, qt["q_f1"], "K10-A")
chk("assemble_dim159", s_k11a.shape == (159,))
chk("base154_exact_match", np.array_equal(s_k11a[:154], base))
chk("indices_154_159_equal_q_sr", np.allclose(s_k11a[154:159], q_sr, atol=0, rtol=0), s_k11a[154:159].tolist())
chk("no_macro_f1_in_k11a_quality", not np.allclose(s_k11a[154:159], qt["q_f1"]), {"q_f1": qt["q_f1"].tolist(), "q_sr": q_sr.tolist()})
chk("k10a_same_base_diff_quality", np.array_equal(s_k11a[:154], s_k10a[:154]) and np.allclose(s_k10a[154:159], qt["q_f1"]))

# predictor and expert sha
cfg = json.loads((ec.K11_ROOT / "configs/k11_config.json").read_text())
pred_ok = {}
for name, pinfo in cfg["state"]["predictors"].items():
    p = ec.REPO / pinfo["path"]
    got = sha256_file(p)
    pred_ok[name] = {"sha256": got, "expected": pinfo["sha256_expected"], "pass": got == pinfo["sha256_expected"], "path": str(p)}
chk("predictor_sha_J1A_M_J1BC_M", all(v["pass"] for v in pred_ok.values()), pred_ok)
expert_sha_ok = {}
for k, e in qt["expert_checks"].items():
    got = sha256_file(e["checkpoint"])
    expert_sha_ok[k] = {"sha256": got, "expected": e["checkpoint_sha256"], "pass": got == e["checkpoint_sha256"]}
chk("expert_pool_sha_all5", all(v["pass"] for v in expert_sha_ok.values()), expert_sha_ok)

# reward identity
rw = make_k11_reward(); rw2 = K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS, window=100, prior=20.0)
chk("reward_params_identical",
    (rw.config_name, rw.alpha, rw.beta, rw.lambda_hist, rw.d_ref, rw.window, rw.prior) ==
    (rw2.config_name, rw2.alpha, rw2.beta, rw2.lambda_hist, rw2.d_ref, rw2.window, rw2.prior) ==
    ("K10-A", 0.1, 0.9, 0.0, 400.0, 100, 20.0))
traj_checks = []
max_err = 0.0
for (S, D, T) in [(True, 1200.0, 12), (False, 1800.0, 15), (False, 0.0, 0), (False, 0.0, 0), (True, 333.0, 1)]:
    for inst in [rw, rw2]:
        inst.hist.clear(); inst.begin_episode()
        ep = 0.0; rl_sum = 0.0; term_sum = 0.0
        # simulate incremental service steps: D growth split over T; for zero-service direct done None
        if T > 0:
            for tt in range(1, T + 1):
                d_t = D * tt / T
                done = (tt == T)
                r, rl, term, c = inst.step(d_t, tt, done, S if done else False)
                ep += r; rl_sum += rl; term_sum += term
        else:
            r, rl, term, c = inst.step(0.0, 0, True, S)
            ep += r; rl_sum += rl; term_sum += term
        comp = inst.components(D, T, S)
        formula = float(ref_k10a(S, D, T)) if T > 0 else 0.0
        manual = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - (D / T) / 400.0)) if T > 0 else 0.0
        err = max(abs(ep - comp["training_reward"]), abs(ep - formula), abs(ep - manual), abs((rl_sum + term_sum) - ep))
        max_err = max(max_err, err)
        traj_checks.append({"S": S, "D": D, "T": T, "episode_reward": ep, "formula": formula, "err": err,
                            "zero_service_zero": (T == 0 and abs(ep) < 1e-15)})
        inst.end_episode(S)
chk("reward_identity_k10a_manual_ref_zero_service", max_err < 1e-12 and all(x["zero_service_zero"] for x in traj_checks if x["T"] == 0), {"max_err": max_err, "traj": traj_checks})

# K11-A historical QMETA/state in three saved checkpoints
hist_cfg_ok = {}; hist_train = {}; hist_sel = {}; hist_val = {}
expected_hist_val = {"dqn": (5000, 0.690177, 0.5164, 113.92, 5.506), "ddpg": (5000, 0.700394, 0.5140, 111.19, 5.339), "ppo": (5000, 0.682687, 0.5400, 119.35, 6.054)}
import torch
for algo in ["dqn", "ddpg", "ppo"]:
    d = ec.K11_RUN_ROOT / "K11-A" / f"D_{algo}"
    h = [json.loads(ln) for ln in (d / "history.jsonl").read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in h]
    max_id = max(abs(float(r.get("reward_identity_error", 0.0))) for r in h)
    max_step = max(abs(float(r.get("sum_step_rewards", 0.0)) - float(r.get("actual_episode_reward", 0.0))) for r in h)
    qv_ok = all(np.allclose(r["expert_quality_vector"], q_sr, atol=1e-7) for r in h)
    fail_null = all((r.get("success_single_step_latency_ms") is None) == (not bool(r["success"])) for r in h)
    hist_train[algo] = {"rows": len(h), "contiguous_1_5000": eps == list(range(1, 5001)),
                        "state_dim_159": all(int(r.get("state_dim", -1)) == 159 for r in h),
                        "expert_quality_vector_matches_q_sr": qv_ok,
                        "max_reward_identity_error": max_id, "max_step_sum_error": max_step,
                        "success_latency_null_iff_failure": fail_null,
                        "has_required_log_fields": all(all(k in r for k in ["episode", "algorithm", "experiment_id", "task_id", "success", "termination_reason", "episode_reward", "actual_episode_reward", "sum_step_rewards", "reward_identity_error", "navigation_steps", "valid_mec_service_count", "cumulative_e2e_ms", "avg_single_step_latency_ms", "success_single_step_latency_ms", "success_cumulative_e2e_ms", "no_feasible_mec_count", "remaining_energy", "expert_selection_counts"]) for r in h)}
    # selection + dev300 9 candidates + val_seen journal audit
    sp = ec.K11A_ROOT / "data" / f"selection_{algo}.json"
    sel = json.loads(sp.read_text())
    dev = ec.K11A_ROOT / "dev300" / algo
    dev_ok = True; dev_n = 0
    for ep in ec.EPS:
        p = dev / f"ep{ep}" / "journal.jsonl"
        if not (dev / f"ep{ep}" / "DONE").exists(): dev_ok = False; continue
        rows = em.read_journal(p); tasks, _, _ = kc_load = ec.k11c.load_tasks("dev300")
        aud = em.audit_journal(rows, tasks, "dev300", expect_checkpoint_episode=ep)
        dev_ok = dev_ok and aud["audit_pass"] and len(rows) == 300; dev_n += 1
    ck_sel = Path(sel["selected_checkpoint"])
    sha_ok = ec.sha256_file(ck_sel) == sel["selected_checkpoint_sha256"]
    dev_ok = dev_ok and dev_n == 9 and int(sel["selected_episode"]) == 5000 and sha_ok
    hist_sel[algo] = {"selected_episode": sel["selected_episode"], "selected_checkpoint": str(ck_sel),
                      "sha_ok": sha_ok, "dev300_candidates_ok": dev_n, "dev_audit_pass": dev_ok,
                      "dev300_selected_reward": sel["selected_metrics"]["dev300_avg_reward"]}
    vp = ec.K11A_ROOT / "val_seen" / algo
    vrows = em.read_journal(vp / "journal.jsonl"); tasks, _, _ = ec.k11c.load_tasks("val_seen")
    aud = em.audit_journal(vrows, tasks, "val_seen", expect_checkpoint_episode=int(sel["selected_episode"]), expect_checkpoint_sha256=sel["selected_checkpoint_sha256"])
    m = aud["metrics"]
    exp_ep, exp_rew, exp_sr, exp_lat, exp_cum = expected_hist_val[algo]
    match_exp = (int(sel["selected_episode"]) == exp_ep and abs(m["avg_reward"] - exp_rew) < 1e-6 and
                 abs(m["sr"] - exp_sr) < 1e-4 and abs(m["success_avg_single_step_latency_ms"] - exp_lat) < 1e-2 and
                 abs(m["success_avg_cumulative_latency_s"] - exp_cum) < 1e-3)
    hist_val[algo] = {"audit_pass": aud["audit_pass"] and len(vrows) == 2498, "n": len(vrows),
                      "metrics": {k: m[k] for k in ["avg_reward", "sr", "n_success", "n_failure", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]},
                      "matches_directive_reference_numbers": match_exp,
                      "journal_sha256": em.sha256_file(vp / "journal.jsonl")}
chk("historical_k11a_training_5000_complete", all(v["contiguous_1_5000"] and v["rows"] == 5000 and v["state_dim_159"] and v["expert_quality_vector_matches_q_sr"] and v["max_reward_identity_error"] < 1e-8 and v["success_latency_null_iff_failure"] and v["has_required_log_fields"] for v in hist_train.values()), hist_train)
chk("historical_k11a_dev300_c1_selection", all(v["dev_audit_pass"] and v["selected_episode"] == 5000 and v["sha_ok"] for v in hist_sel.values()), hist_sel)
chk("historical_k11a_val_seen_reuse_audit", all(v["audit_pass"] and v["matches_directive_reference_numbers"] for v in hist_val.values()), hist_val)

# K10-A SAC/TD3 config parity with extension formal effective configs (if present) and K10-A config saved values
cfg_parity = {}
for algo in ["sac", "td3"]:
    k10p = Path(f"/data/citynav_mec/runs/p9_k/k10/K10-A/D_{algo}/effective_config.json")
    extp = Path(f"/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_{algo}/effective_config.json")
    smp = Path(f"/data/citynav_mec/runs/p9_k/k11a_ext_smoke/D_{algo}/effective_config.json")
    k10 = json.loads(k10p.read_text())["config"]
    use = extp if extp.exists() else smp
    extc = json.loads(use.read_text())["config"]
    kc = dict(k10); ecp = dict(extc)
    for dd in (kc, ecp):
        for kk in ["_pool", "p9k", "p9d", "p11"]: dd.pop(kk, None)
    diffs = {k: [kc.get(k), ecp.get(k)] for k in set(kc) | set(ecp) if kc.get(k) != ecp.get(k)}
    if extp.exists() and "episodes" in diffs and diffs["episodes"] == [5000, 5000]: pass
    cfg_parity[algo] = {"source_config": str(use), "k10_config": str(k10p), "diffs": diffs,
                        "match": len(diffs) == 0, "k10_state_dim": json.loads(k10p.read_text()).get("state_dim")}
chk("k10a_sac_td3_hyperparameter_config_parity", all(v["match"] and v["k10_state_dim"] == 159 for v in cfg_parity.values()), cfg_parity)

# RAGA unit tests result
ut = json.loads((EXT / "data/raga_unit_tests_result.json").read_text())
chk("raga_unit_tests_pass", bool(ut.get("passed")), {"passed": ut.get("passed"), "n_tests": len(ut.get("tests", []))})
# git state
r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ec.REPO), capture_output=True, text=True)
r2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ec.REPO), capture_output=True, text=True)
out["git"] = {"branch": r.stdout.strip(), "head": r2.stdout.strip()}
out["generated_at"] = ec.now_bjt()
(EXT / "data" / "k11a_ext_pretrain_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"audit_pass": out["audit_pass"], "errors": out["errors"], "checks": {k: v["pass"] for k, v in out["checks"].items()}}, ensure_ascii=False, indent=1))
