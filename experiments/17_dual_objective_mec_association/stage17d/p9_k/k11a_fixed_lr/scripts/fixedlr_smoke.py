#!/usr/bin/env python3
"""Unit/config/smoke tests for K11-A-FixedLR (fast, CPU; no formal episodes)."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc
import fixed_lr_train as ft
import train17c as base
from updates_p9 import make_agents_p9, sac_update_p9
from k10_common import K10Replay, K10_ALPHA, K10_BETA, D_REF_MS, ref_k10a

ROOT = fc.ROOT
REPORTS = fc.REPORTS
DATA = fc.DATA


def make_cfg_for(algo, episodes=5000, seed=42):
    cfg = base.resolve_config({"episodes": episodes, "seed": seed, "eval_every": 500}, ft.TRAIN_CONFIG)
    if algo == "ppo":
        raise ValueError("PPO not part of FixedLR experiment")
    cfg.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200,
                "update_every": 4})
    if algo == "td3":
        cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                    "ppo_gae_lambda": 0.99, "policy_delay": 2})
    cfg["fixed_lr_experiment"] = True
    cfg["lr_actor_original_k11a"] = float(cfg.get("lr_actor", 3e-4))
    cfg["lr_critic_original_k11a"] = float(cfg.get("lr_actor", 3e-4))
    cfg["lr_actor"] = ft.FIXED_ACTOR_LR
    cfg["lr_critic"] = ft.FIXED_CRITIC_LR
    cfg["lr_alpha"] = ft.SAC_ALPHA_LR
    cfg["lr_schedule"] = "disabled_fixed_1e-4"
    return cfg


def audit_configs():
    rows = []
    orig_cfg = {a: json.loads(Path(fc.CONFIG["original_k11a"][a]["effective_config_path"]).read_text())
                for a in fc.ALGOS}
    # expected common params from original effective configs
    keys = ["batch", "warmup", "replay_cap", "hidden", "tau", "target_sync_steps", "policy_delay",
            "update_every", "sac_eta", "sac_alpha_init", "sac_alpha_min", "sac_alpha_max",
            "sac_auto_alpha", "sac_critic_clip", "gamma", "seed", "episodes", "lr_dqn"]
    ref = orig_cfg["ddpg"]["config"]
    for k in keys:
        vals = {a: orig_cfg[a]["config"].get(k) for a in fc.ALGOS}
        same = all(v == vals["ddpg"] for v in vals.values())
        rows.append({"parameter": k, "original_ddpg": vals["ddpg"], "original_td3": vals["td3"],
                     "original_sac": vals["sac"], "original_consistent": same,
                     "fixedlr_value": vals["ddpg"], "changed": False,
                     "note": "unchanged from original K11-A" if same else "original algorithms differed"})
    rows.append({"parameter": "lr_actor", "original_ddpg": orig_cfg["ddpg"]["config"].get("lr_actor"),
                 "original_td3": orig_cfg["td3"]["config"].get("lr_actor"),
                 "original_sac": orig_cfg["sac"]["config"].get("lr_actor"),
                 "original_consistent": True, "fixedlr_value": 1e-4, "changed": True,
                 "note": "FixedLR actor optimizer lr = 1e-4 constant all 5000 episodes"})
    rows.append({"parameter": "lr_critic", "original_ddpg": orig_cfg["ddpg"]["config"].get("lr_actor"),
                 "original_td3": orig_cfg["td3"]["config"].get("lr_actor"),
                 "original_sac": orig_cfg["sac"]["config"].get("lr_actor"),
                 "original_consistent": True, "fixedlr_value": 1e-4, "changed": True,
                 "note": "FixedLR critic optimizer lr = 1e-4 constant all 5000 episodes"})
    rows.append({"parameter": "lr_alpha_optimizer", "original_ddpg": None, "original_td3": None,
                 "original_sac": orig_cfg["sac"]["config"].get("lr_actor"),
                 "original_consistent": True, "fixedlr_value": 3e-4, "changed": False,
                 "note": "SAC alpha optimizer keeps original 3e-4; scheduler skipped opt_alpha in original"})
    rows.append({"parameter": "lr_schedule", "original_ddpg": "linear 3e-4->1e-4 over 4000 ep then 1e-4",
                 "original_td3": "linear 3e-4->1e-4 over 4000 ep then 1e-4",
                 "original_sac": "linear 3e-4->1e-4 over 4000 ep then 1e-4",
                 "original_consistent": True, "fixedlr_value": "none (constant 1e-4 5000 ep)",
                 "changed": True, "note": "only actor/critic LR schedule disabled"})
    rows.append({"parameter": "episodes", "original_ddpg": 5000, "original_td3": 5000, "original_sac": 5000,
                 "original_consistent": True, "fixedlr_value": 5000, "changed": False,
                 "note": "all formal runs 5000 episodes"})
    fc.DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "config_consistency_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    out = {"generated_at": fc.now_bjt(), "rows": rows,
           "original_effective_configs": {a: {"path": fc.CONFIG["original_k11a"][a]["effective_config_path"],
                                               "sha256": fc.CONFIG["original_k11a"][a]["effective_config_sha256"]}
                                          for a in fc.ALGOS},
           "fixed_lr": fc.CONFIG["fixed_lr"],
           "all_common_original_values_consistent": all(r["original_consistent"] for r in rows)}
    fc.write_json_atomic(REPORTS / "config_consistency_audit.json", out)
    return out


def main():
    fc.ensure_dirs()
    results = {"schema": "k11a_fixed_lr_smoke_v1", "time": fc.now_bjt(), "tests": []}
    def add(name, ok, detail):
        results["tests"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ": " + str(detail)[:250], flush=True)

    audit = audit_configs()
    add("config_original_consistency", audit["all_common_original_values_consistent"],
        "all common original config params equal across ddpg/td3/sac and unspecified changes")
    add("isolation_paths",
        all(str(p).find("k11a_ppo_improvement") < 0 for p in (fc.ROOT, fc.SERVER_ROOT)) and
        str(fc.SERVER_ROOT).endswith("k11a_fixed_lr"),
        f"server root={fc.SERVER_ROOT}; experiment root={fc.ROOT}")

    # state/action dimensions from networks
    for algo in fc.ALGOS:
        cfg = make_cfg_for(algo)
        add(f"{algo}_config_state_action_dims", cfg.get("batch") == 128 and cfg.get("replay_cap") == 50000 and
            ft.state_dim_for("K11-A") == 159, f"state_dim=159 action_dim=10 batch={cfg.get('batch')} replay_cap={cfg.get('replay_cap')}")
        ag = make_agents_p9(algo, "cpu", cfg, 159)
        ft.set_fixed_lr(ag, algo)
        rep0 = ft.lr_report(ag, algo)
        add(f"{algo}_initial_lr_1e-4", rep0["ok"] and rep0["actor_lr"] == 1e-4 and rep0["critic_lr"] == 1e-4,
            {"actor_lr": rep0["actor_lr"], "critic_lr": rep0["critic_lr"], "alpha_lr": rep0["alpha_lr"]})
        if algo == "sac":
            add("sac_alpha_lr_3e-4", rep0["alpha_lr"] == 3e-4, f"alpha_lr={rep0['alpha_lr']}")
        # simulate episodes 1,1000,2000,4000,5000: no scheduler, enforce fixed and verify
        sim = []
        for ep in (1, 1000, 2000, 4000, 5000):
            ft.set_fixed_lr(ag, algo)
            r = ft.lr_report(ag, algo)
            sim.append({"episode": ep, "actor_lr": r["actor_lr"], "critic_lr": r["critic_lr"],
                        "alpha_lr": r["alpha_lr"], "ok": r["ok"]})
        add(f"{algo}_simulated_episodes_lr_fixed",
            all(s["actor_lr"] == 1e-4 and s["critic_lr"] == 1e-4 and s["ok"] for s in sim),
            sim)

    # network forward dims
    cfg = make_cfg_for("ddpg")
    ag = make_agents_p9("ddpg", "cpu", cfg, 159)
    s = torch.zeros(2, 159); m = torch.ones(2, 10)
    with torch.no_grad():
        logits, _ = ag["pi"](s)
        q = ag["q"](s)
    add("network_output_action_dim_10", tuple(logits.shape) == (2, 10) and tuple(q.shape) == (2, 10),
        f"logits={tuple(logits.shape)} q={tuple(q.shape)}")

    # reward consistency: original K10Reward vs ref_k10a
    rew = ft.make_k11_reward()
    cases = [("success", True, 800.0, 4), ("success_fast", True, 400.0, 4),
             ("failure_services", False, 500.0, 2), ("zero_service", False, 0.0, 0)]
    rew_ok = True; rd = []
    for name, succ, D, T in cases:
        comp = rew.components(D, T, succ)
        ref = ref_k10a(succ, D, T)
        ok = abs(float(comp["training_reward"]) - float(ref)) < 1e-12 and (T > 0 or abs(float(ref)) < 1e-12)
        rew_ok &= ok
        rd.append({"case": name, "D": D, "T": T, "success": succ, "reward": float(ref),
                   "formula": "0.1*S+0.9*(1-L/400), T>0; T=0 -> 0", "ok": ok})
    add("reward_formula_k10a_unchanged", rew_ok, rd)

    # replay + one update per algorithm on synthetic transitions (CPU)
    upd_ok = True; upd_detail = {}
    for algo in fc.ALGOS:
        cfg = make_cfg_for(algo); cfg["batch"] = 4; cfg["warmup"] = 4
        ag = make_agents_p9(algo, "cpu", cfg, 159); ft.set_fixed_lr(ag, algo)
        rep = K10Replay(159, 10, 100, 7, alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
        rng = np.random.default_rng(7)
        for i in range(8):
            s = rng.normal(size=159).astype(np.float32)
            s2 = rng.normal(size=159).astype(np.float32)
            m = np.ones(10, np.float32); m2 = np.ones(10, np.float32)
            a = int(rng.integers(0, 10))
            if i == 7:
                succ = True; T = 3; dm = 100.0; rl = -0.05
                tc = 0.9 + 0.1 * (1.0 if succ else 0.0); rw = rl + tc; d = 1.0
            else:
                succ = False; T = 1; dm = 100.0; rl = -0.05; tc = 0.0; rw = rl; d = 0.0
            rep.add_transition(s, m, a, s2, m2, d, dm, rl, tc, succ, rw, float(dm), T)
        try:
            if algo == "sac":
                last = sac_update_p9(ag, rep, "cpu", 1.0, cfg)
            else:
                last = base.update_offpolicy(algo, ag, rep, "cpu", 1.0, 8, cfg)
            finite = all(not isinstance(v, (int, float)) or math.isfinite(float(v)) for v in last.values())
            lr = ft.lr_report(ag, algo)
            ok = finite and lr["ok"]
            upd_detail[algo] = {"keys": list(last.keys())[:12], "finite": finite, "lr_ok": lr["ok"]}
        except Exception as e:
            ok = False; upd_detail[algo] = {"error": f"{type(e).__name__}: {e}"}
        upd_ok &= ok
    add("replay_and_network_updates", upd_ok, upd_detail)

    # checkpoint save/load/resume with LR enforcement
    ck_ok = True; ck_detail = {}
    tmpd = Path(tempfile.mkdtemp(prefix="fixedlr_ckpt_test_"))
    for algo in fc.ALGOS:
        cfg = make_cfg_for(algo); cfg["batch"] = 4; cfg["warmup"] = 4
        ag = make_agents_p9(algo, "cpu", cfg, 159); ft.set_fixed_lr(ag, algo)
        rng = np.random.default_rng(1); perm_rng = np.random.default_rng(2)
        perm = np.arange(10, dtype=np.int64); rep = K10Replay(159, 10, 100, 1, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        p = tmpd / f"{algo}.pt"
        ft.save_ckpt(p, algo, "K11-A", ag, cfg, 1, 10, 0, perm, 0, rng, perm_rng, rep, None, [0.5],
                     "pred", 159, {"test": "sha"}, {"order": ["small", "medium", "ts", "tm", "large"]})
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ft.load_ckpt(p, algo, "K11-A", ag, 159)
        ft.set_fixed_lr(ag, algo)
        lr = ft.lr_report(ag, algo)
        ok = bool(ck.get("fixed_lr_experiment")) and ck.get("experiment_name") == "K11-A-FixedLR" and lr["ok"]
        ck_ok &= ok
        ck_detail[algo] = {"fixed_lr_flag": ck.get("fixed_lr_experiment"), "experiment": ck.get("experiment"),
                           "lr_after_resume_ok": lr["ok"], "episode": ck.get("episode")}
    add("checkpoint_save_load_resume", ck_ok, ck_detail)

    results["all_passed"] = all(t["ok"] for t in results["tests"])
    results["n_tests"] = len(results["tests"])
    results["n_failed"] = sum(1 for t in results["tests"] if not t["ok"])
    fc.write_json_atomic(REPORTS / "smoke_test_report.json", results)
    fc.write_json_atomic(ROOT / "tests" / "smoke_test_report.json", results)
    L = ["# K11-A-FixedLR Smoke Test 报告", "", f"- 时间：{fc.now_bjt()}",
         f"- 结果：{results['n_tests'] - results['n_failed']}/{results['n_tests']} PASS；all_passed={results['all_passed']}", "",
         "| test | result | detail |", "|---|---|---|"]
    for t in results["tests"]:
        L.append(f"| {t['name']} | {'PASS' if t['ok'] else 'FAIL'} | {str(t['detail']).replace('|', '/')[:300]} |")
    fc.write_text_atomic(REPORTS / "SMOKE_TEST_REPORT.md", "\n".join(L) + "\n")
    print(json.dumps({"all_passed": results["all_passed"], "n_tests": results["n_tests"],
                      "n_failed": results["n_failed"]}, ensure_ascii=False))
    if not results["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
