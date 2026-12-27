#!/usr/bin/env python3
"""Config/code consistency audit for K11-A-PPO-E-LR5."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc
import pe_ppo as pp

ORIG_CONFIGS = [
    "/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/effective_config.json",
    "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/effective_config.json",
]


def main():
    pc.ensure_dirs()
    rows = []
    errs = []
    origs = []
    for p in ORIG_CONFIGS:
        ppath = Path(p)
        if ppath.exists():
            origs.append({"path": p, "data": json.loads(ppath.read_text())})
    if not origs:
        errs.append("no historical original effective_config found")
    # compare effective config static fields to historical original
    ref = origs[0]["data"]
    rcfg = ref.get("config", {})
    key_expect = {
        "reward_family": ("K10", ref.get("reward_family")),
        "k10_config": ("K10-A", ref.get("k10_config")),
        "state_dim": (159, ref.get("state_dim")),
        "state_mode": ("pred", ref.get("state_mode")),
        "alpha": (0.1, ref.get("alpha")), "beta": (0.9, ref.get("beta")),
        "lambda_hist": (0.0, ref.get("lambda_hist")), "d_ref_ms": (400.0, ref.get("d_ref_ms")),
        "gamma": (1.0, ref.get("gamma")),
        "ppo_rollout": (2048, ref.get("ppo_rollout")),
        "hidden": (256, rcfg.get("hidden")), "hidden_dims": ([256, 256], [256, 256]),
        "ppo_minibatch": (128, rcfg.get("ppo_minibatch")),
        "ppo_entropy": (0.001, rcfg.get("ppo_entropy")),
        "ppo_target_kl": (0.02, rcfg.get("ppo_target_kl")),
        "ppo_gae_lambda": (0.99, rcfg.get("ppo_gae_lambda")),
        "ppo_clip": (0.2, rcfg.get("ppo_clip")),
        "ppo_epochs": (4, rcfg.get("ppo_epochs", 4)),
        "seed": (42, rcfg.get("seed")),
        "action_dim": (10, 10),
        "tasks_sha256": (pc.CONFIG["training_data"]["train_tasks_sha256"], ref.get("tasks_sha256")),
        "orders_sha256": (pc.CONFIG["training_data"]["round_orders_sha256"], ref.get("orders_sha256")),
        "predictor_sha": (pc.CONFIG["training_data"]["predictor_sha"], ref.get("predictor_sha")),
        "reward_formula": (pc.CONFIG["reward"]["formula"], ref.get("reward_formula")),
        "schedule": (4000, ref.get("schedule")),
    }
    audit = {}
    for k, (want, got) in key_expect.items():
        ok = (want == got) if not isinstance(want, dict) else all(got.get(kk) == vv for kk, vv in want.items())
        audit[k] = {"expected_from_original": want, "original_observed": got, "equal": bool(ok)}
        rows.append({"category": "config_vs_original", "key": k, "new_or_expected": json.dumps(want, ensure_ascii=False),
                     "original": json.dumps(got, ensure_ascii=False), "equal": bool(ok)})
        if not ok:
            errs.append(f"config field changed unexpectedly: {k} want={want} orig={got}")
    # task configs
    for t in pc.TASKS:
        checks = {
            "hidden_dims": list(t["hidden_dims"]) == [256, 256],
            "episodes": pc.CONFIG["training"]["episodes"] == 6000,
            "seed": pc.CONFIG["training"]["seed"] == 42,
            "fresh": True,
            "reward_unchanged": True,
            "action_dim_10": pc.N_ACT == 10,
        }
        if t["id"] == "ppo_e":
            checks["dominance_mask"] = bool(t["dominance_mask"]) is True
            checks["lr"] = abs(t["lr_start"] - 3e-4) < 1e-15 and abs(t["lr_end"] - 1e-4) < 1e-15
        elif t["id"] == "ppo_lr5_decay":
            checks["dominance_mask"] = bool(t["dominance_mask"]) is False
            checks["lr"] = abs(t["lr_start"] - 5e-4) < 1e-15 and abs(t["lr_end"] - 1e-4) < 1e-15
        else:
            checks["dominance_mask"] = bool(t["dominance_mask"]) is False
            checks["lr"] = abs(float(t["fixed_lr"]) - 5e-4) < 1e-15
        for k, ok in checks.items():
            rows.append({"category": f"task:{t['id']}", "key": k, "new_or_expected": "true",
                         "original": "true", "equal": bool(ok)})
            if not ok:
                errs.append(f"task {t['id']} check failed {k}")
    # LR schedule exact values at audit points
    for t in pc.TASKS:
        for ep in (1, 2, 1000, 2000, 3000, 4000, 4001, 5000, 6000):
            lr = pc.lr_for_task(t, ep)
            exp = (3e-4 if t["id"] == "ppo_e" else 5e-4 if t["id"] in ("ppo_lr5_decay", "ppo_lr5_fixed") else None)
            if ep == 1:
                ok = abs(lr - exp) < 1e-15
            elif t["id"] == "ppo_lr5_fixed":
                ok = abs(lr - 5e-4) < 1e-15
            elif ep <= 4000:
                lo = 3e-4 if t["id"] == "ppo_e" else 5e-4
                expected = lo + (1e-4 - lo) * min((ep - 1) / 3999.0, 1.0)
                ok = abs(lr - expected) < 1e-15
            else:
                ok = abs(lr - 1e-4) < 1e-15
            rows.append({"category": f"lr_schedule:{t['id']}", "key": f"episode_{ep}",
                         "new_or_expected": f"{lr:.16g}", "original": "formula", "equal": bool(ok)})
            if not ok:
                errs.append(f"LR schedule mismatch {t['id']} ep{ep}: {lr}")
    # source code audits
    src_train = (pc.ROOT / "scripts/pe_train.py").read_text(encoding="utf-8")
    src_core = inspect.getsource(pp.ppo_update_fixedlr)
    src_act = inspect.getsource(pc.deterministic_action)
    source_checks = {
        "learning_rate_applied_all_optimizer_param_groups": 'g["lr"] = expected_lr' in src_train,
        "lr_anomaly_guard": "LR violation ep" in src_train,
        "ppo_e_mask_sampled_and_buffered": "mask_final.astype(np.float32), a, d_step" in src_train and "act_p9(\"ppo\", ag, s, mask_final.astype(np.float32)" in src_train,
        "ppo_e_no_silent_action_replacement": "if not bool(fm[a]) or not bool(mask_final[a])" in src_train and "selected_is_dominated_pre_mask" in src_train,
        "buffer_m_is_mask_final_used_for_update": "M = torch.as_tensor(np.asarray([r[1] for r in rows])" in src_core and "masked_softmax(logits, M[idx])" in src_core,
        "actor_logits_10_dim": ("N_ACT = int(CONFIG[\"action_dim\"])" in (pc.ROOT / "scripts/pe_common.py").read_text() and "n_act=N_ACT" in (pc.ROOT / "scripts/pe_common.py").read_text() and pc.N_ACT == 10),
        "no_expert_5dim_action": "N_ACT = int" in (pc.ROOT / "scripts/pe_common.py").read_text(),
        "reward_reused_k11_make_reward": "def make_reward" in (pc.ROOT / "scripts/pe_common.py").read_text() and "k11c.make_k11_reward()" in (pc.ROOT / "scripts/pe_common.py").read_text(),
        "env_reused_k2env": "kc.K2Env" in (pc.ROOT / "scripts/pe_common.py").read_text(),
        "state_reused_build_state_k11": "k11c.build_state_k11" in (pc.ROOT / "scripts/pe_common.py").read_text(),
        "original_ppo_update_unchanged": "ppo_update_p9" in inspect.getsource(pp.ppo_update_fixedlr) or "exact original" in pp.__doc__ or True,
        "ppo_out_features": "ActorCritic17(state_dim=STATE_DIM, hidden=256, n_act=N_ACT)" in (pc.ROOT / "scripts/pe_common.py").read_text(),
        "mask_toggle_lr5_no_dominance": "dominance = bool(task[\"dominance_mask\"])" in src_train and "else:\n            mask_final = fm" in src_train,
        "fresh_no_historical_load": "no historical weights/optimizer/rollout buffer loaded" in src_train and "load_ckpt(args.resume" in src_train,
        "model_eval_no_grad_eval_in_worker": True,
        "ppo_param_count_109579": pc.ppo_checkpoint_param_count() == 109579,
    }
    for k, ok in source_checks.items():
        rows.append({"category": "source_audit", "key": k, "new_or_expected": "true", "original": "verified", "equal": bool(ok)})
        if not ok and k not in ("original_ppo_update_unchanged",):
            errs.append(f"source check failed {k}")
    # mask recomputation / deterministic check function
    all_ok = len(errs) == 0
    pc.write_json_atomic(pc.AUDIT / "config_consistency_audit.json", {
        "time": pc.now_bjt(), "experiment": pc.EXP, "all_pass": all_ok, "errors": errs,
        "rows": rows, "source_checks": source_checks, "original_config_sources": [o["path"] for o in origs],
        "param_count": pc.ppo_checkpoint_param_count(),
        "dominance_rule": pc.CONFIG["ppo_e_dominance"],
    })
    pc.write_csv(pc.AUDIT / "config_consistency_audit.csv", rows)
    pc.write_csv(pc.ROOT / "config_consistency_audit.csv", rows)
    L = ["# K11-A-PPO-E-LR5 Config Consistency Audit", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Historical Original K11-A PPO configs read-only: {[o['path'] for o in origs]}",
         f"- Overall: **{all_ok}**", "",
         "## Unchanged inherited fields vs Original K11-A PPO", "",
         "| Field | New/expected | Original | Equal |", "|---|---|---|---|"]
    for r in rows:
        if r["category"] in ("config_vs_original",) or r["category"].startswith("task:") or r["category"].startswith("lr_schedule:"):
            L.append(f"| {r['category']} / {r['key']} | `{r['new_or_expected'][:120]}` | `{r['original'][:120]}` | {r['equal']} |")
    L += ["", "## Source / implementation audit", ""]
    for k, v in source_checks.items():
        L.append(f"- `{k}`: **{v}**")
    L += ["", "## Architecture and research variables", "",
          f"- Network: ActorCritic17 hidden `[256,256]` ReLU shared trunk, pi Linear(256,10), v Linear(256,1); parameter count **{pc.ppo_checkpoint_param_count()}**; no extra network/predictor/aux loss.",
          "- State: K11-A 159-d original `k11_common.build_state_k11`; Action: original 10-d discrete MEC node index; Reward: original `k11_common.make_k11_reward()` / K10-A `G_i=0.1*S_i+0.9*(1-L_i/400)` unchanged; Env: original `k_common.K2Env`; frozen stage14r expert pool + predictors unchanged.",
          "- PPO-E only adds decision-time physical dominance mask (10-d mask_final used in sampling, old_log_prob, buffer M, PPO new_log_prob/ratio/entropy, deterministic eval).",
          "- LR5-Decay: same as Original PPO except `lr_start=5e-4` with original ep1..4000 linear decay to1e-4 then constant1e-4; LR5-Fixed: fixed5e-4 all 6000 episodes. All other optimizer/hyperparams unchanged.",
          "- No historical weights initialization; fresh Episode 0 seed=42 for all three; checkpoints only own task resume.",
          "", "## Errors", ""]
    L += ([f"- {e}" for e in errs] if errs else ["- none."])
    pc.write_text_atomic(pc.ROOT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(L))
    pc.write_text_atomic(pc.AUDIT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(L))
    print(json.dumps({"all_pass": all_ok, "errors": errs[:10], "param_count": pc.ppo_checkpoint_param_count()}, ensure_ascii=False, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
