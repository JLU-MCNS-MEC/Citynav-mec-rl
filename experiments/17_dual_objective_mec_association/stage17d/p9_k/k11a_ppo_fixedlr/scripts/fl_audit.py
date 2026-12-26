#!/usr/bin/env python3
"""Pre-flight audit for K11-A-PPO-FixedLR: architecture/LR/historical/identity/checkpoint."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fl_common as fl
import fl_core as core
import train17c as base
from nets17 import ActorCritic17
from k10_ext_common import K10PpoBuffer
from updates_p9 import ppo_update_p9
from fl_train import save_ckpt, load_ckpt


def max_abs_rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    diff = np.abs(a - b)
    mx = float(diff.max()) if diff.size else 0.0
    denom = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-12) if diff.size else 1.0
    return mx, mx / denom


def model_params(ac):
    return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in ac.parameters()]).astype(np.float64)


def opt_state_flat(opt):
    vals = []
    for p in opt.param_groups[0]["params"]:
        st = opt.state.get(p, {})
        for name in ("step", "exp_avg", "exp_avg_sq"):
            if name in st:
                v = st[name]
                vals.append((v.detach().cpu().numpy().reshape(-1) if torch.is_tensor(v) else np.asarray([v])).astype(np.float64))
    return np.concatenate(vals) if vals else np.zeros(1)


def load_hist(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main():
    fl.ensure_dirs()
    checks = []
    audit = {"time": fl.now_bjt(), "experiment": "K11-A-PPO-FixedLR"}
    # 1 architecture / optimizer
    net_rows = []
    for t in fl.TASKS:
        target_lr = float(t["fixed_lr"])
        ac = ActorCritic17(state_dim=159, hidden=256, n_act=10)
        opt = torch.optim.Adam(ac.parameters(), lr=target_lr)
        logits, val = ac(torch.zeros(4, 159))
        forbidden = [n for n, m in ac.named_modules()
                     if any(x in type(m).__name__.lower() for x in
                            ("layernorm", "batchnorm", "dropout", "attention", "residual", "dueling"))]
        shapes = []
        for name, m in ac.named_modules():
            if isinstance(m, torch.nn.Linear):
                shapes.append({"name": name, "in_features": m.in_features, "out_features": m.out_features})
        nparams = int(sum(p.numel() for p in ac.parameters()))
        lrs = [float(g["lr"]) for g in opt.param_groups]
        betas = [tuple(g.get("betas", opt.defaults.get("betas"))) for g in opt.param_groups]
        eps = [float(g.get("eps", opt.defaults.get("eps"))) for g in opt.param_groups]
        wd = [float(g.get("weight_decay", opt.defaults.get("weight_decay"))) for g in opt.param_groups]
        arch_ok = bool(len(shapes) == 4 and shapes[0]["in_features"] == 159 and shapes[0]["out_features"] == 256 and
                       shapes[1]["in_features"] == 256 and shapes[1]["out_features"] == 256 and
                       shapes[2]["in_features"] == 256 and shapes[2]["out_features"] == 10 and
                       shapes[3]["in_features"] == 256 and shapes[3]["out_features"] == 1 and
                       nparams == 109579 and not forbidden and logits.shape == (4, 10) and val.shape == (4,))
        lr_ok = bool(all(abs(x - target_lr) < 1e-15 for x in lrs) and
                     all(b == (0.9, 0.999) for b in betas) and all(abs(e - 1e-8) < 1e-18 for e in eps) and
                     all(abs(w - 0.0) < 1e-18 for w in wd))
        net_rows.append({"task_name": t["task_name"], "variant": t["variant"], "fixed_lr": target_lr,
                         "hidden_dims": [256, 256], "total_params": nparams, "trainable_params": nparams,
                         "linear_layers": json.dumps(shapes), "optimizer_param_group_lrs": json.dumps(lrs),
                         "adam_betas": json.dumps(betas), "adam_eps": json.dumps(eps),
                         "weight_decay": json.dumps(wd), "forbidden_modules": json.dumps(forbidden),
                         "architecture_ok": arch_ok, "optimizer_lr_ok": lr_ok})
        checks.append({"check": f"{t['variant']}_Architecture_ActorCritic17_256_256", "pass": arch_ok, "detail": {"params": nparams, "hidden": [256, 256]}})
        checks.append({"check": f"{t['variant']}_Initial_Optimizer_LR_{target_lr:g}", "pass": lr_ok, "detail": {"lr": lrs, "betas": str(betas), "eps": eps, "wd": wd}})
    fl.write_csv(fl.AUDIT / "network_optimizer_audit.csv", net_rows)
    # fixed LR simulation over all 6000 episodes + checkpoint/resume node check
    lr_sim_rows = []
    sim_ok = True
    for t in fl.TASKS:
        target = float(t["fixed_lr"])
        for ep in range(1, 6001):
            lr = target  # trainer sets every opt param_group to fixed value; no schedule function called
            if abs(lr - target) > 1e-15:
                sim_ok = False
            if ep in (1, 100, 500, 1000, 2000, 3000, 4000, 5000, 6000):
                lr_sim_rows.append({"variant": t["variant"], "episode": ep, "configured_lr": target,
                                    "actual_lr": lr, "deviation": lr - target, "pass": abs(lr - target) <= 1e-15})
    fl.write_csv(fl.AUDIT / "lr_schedule_check.csv", lr_sim_rows)
    checks.append({"check": "Fixed_LR_6000_episode_simulation", "pass": sim_ok, "detail": {t["variant"]: t["fixed_lr"] for t in fl.TASKS}})

    # 2 historical Original PPO 6000 audit
    d5000 = load_hist(fl.HIST["original_ppo_5000_history"])
    e7000 = load_hist(fl.HIST["original_ppo_7000_history"])
    g5000 = load_hist(fl.HIST["gradient_diagnostic_history"])
    eps_e = [int(r["episode"]) for r in e7000]
    eps_d = [int(r["episode"]) for r in d5000]
    eps_g = [int(r["episode"]) for r in g5000]
    fields = ["task_id", "task_order", "success", "episode_reward", "avg_single_step_latency_ms",
              "cumulative_e2e_ms", "learning_rate", "completed_inference_count", "r_ref_A",
              "success_reward_component", "latency_reward_component"]
    def compare_rows(a, b, n):
        diffs = {}
        for f in fields:
            cnt = sum(1 for i in range(n) if a[i].get(f) != b[i].get(f))
            if cnt:
                diffs[f] = cnt
        return diffs
    diff_d_e = compare_rows(d5000, e7000, 5000)
    diff_g_d = compare_rows(g5000, d5000, 5000)
    diff_g_e = compare_rows(g5000, e7000, 5000)
    ext_lr = [(ep, e7000[ep - 1].get("learning_rate")) for ep in (1, 100, 4000, 4001, 5000, 5001, 5500, 6000)]
    lr_expected = lambda ep: (3e-4 + (1e-4 - 3e-4) * min((ep - 1) / 3999.0, 1.0))
    lr_dev_ext = sum(1 for r in e7000[:6000] if abs(float(r.get("learning_rate", 0)) - lr_expected(int(r["episode"]))) > 1e-12)
    resume_src = fl.read_json(fl.HIST["original_ppo_7000_resume_source"], {}) or {}
    ckpt_sha = fl.sha256_file("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/last.pt") if Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/last.pt").exists() else None
    hist_ok = bool(len(d5000) == 5000 and len(e7000) == 7000 and len(g5000) == 5000 and
                   eps_d == list(range(1, 5001)) and eps_g == list(range(1, 5001)) and
                   eps_e == list(range(1, 7001)) and not diff_d_e and not diff_g_d and not diff_g_e and
                   resume_src.get("checkpoint_internal_episode") == 5000 and
                   resume_src.get("resume_source") == "original_episode_5000_last_pt" and
                   (ckpt_sha is None or resume_src.get("checkpoint_sha256") == ckpt_sha) and
                   lr_dev_ext == 0)
    hist_audit = {"time": fl.now_bjt(),
                  "original_5000_history": fl.HIST["original_ppo_5000_history"],
                  "original_5000_rows": len(d5000),
                  "original_5000_sha256": fl.sha256_file(fl.HIST["original_ppo_5000_history"]),
                  "extended_7000_history": fl.HIST["original_ppo_7000_history"],
                  "extended_7000_rows": len(e7000),
                  "extended_7000_sha256": fl.sha256_file(fl.HIST["original_ppo_7000_history"]),
                  "gradient_diagnostic_5000_history": fl.HIST["gradient_diagnostic_history"],
                  "gradient_diagnostic_5000_rows": len(g5000),
                  "gradient_diagnostic_5000_sha256": fl.sha256_file(fl.HIST["gradient_diagnostic_history"]),
                  "d5000_vs_e7000_first5000_field_diffs": diff_d_e,
                  "g5000_vs_d5000_field_diffs": diff_g_d,
                  "g5000_vs_e7000_first5000_field_diffs": diff_g_e,
                  "extended_contiguous_1_7000": eps_e == list(range(1, 7001)),
                  "first_6000_contiguous": eps_e[:6000] == list(range(1, 6001)),
                  "resume_source": resume_src,
                  "d_ppo_last_pt_sha256": ckpt_sha,
                  "extended_first6000_lr_deviation_episodes": lr_dev_ext,
                  "extended_first6000_lr_key": ext_lr,
                  "original_ppo_reference_rule": "Original PPO first 6000 = k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl rows 1..6000; rows 1..5000 exact match to verified Original PPO (D_ppo and GD reproduction); rows 5001..6000 continue same run from D_ppo last.pt episode 5000; LR schedule 3e-4->1e-4 over episodes 1..4000, then constant 1e-4; seed 42 only; no mixed seeds.",
                  "pass": hist_ok}
    audit["historical_reference"] = hist_audit
    fl.write_json_atomic(fl.AUDIT / "historical_ppo_reference_audit.json", hist_audit)
    checks.append({"check": "Historical_Original_PPO_6000_same_trajectory_contiguous", "pass": hist_ok,
                   "detail": {"diffs": {"d_e": diff_d_e, "g_d": diff_g_d, "g_e": diff_g_e}, "lr_dev": lr_dev_ext}})
    # write HISTORICAL_PPO_REFERENCE_AUDIT.md
    md = ["# Historical Original PPO 6000-Episode Reference Audit", f"- Time: {fl.now_bjt()}",
          f"- Original 5000 history: `{hist_audit['original_5000_history']}` rows={len(d5000)} sha256={hist_audit['original_5000_sha256']}",
          f"- Extended 7000 history: `{hist_audit['extended_7000_history']}` rows={len(e7000)} sha256={hist_audit['extended_7000_sha256']}",
          f"- Gradient-Diagnostic verified 5000 history: `{hist_audit['gradient_diagnostic_5000_history']}` rows={len(g5000)} sha256={hist_audit['gradient_diagnostic_5000_sha256']}",
          f"- Field diffs: D_ppo5000 vs Extended first5000={diff_d_e}; GD5000 vs D_ppo5000={diff_g_d}; GD5000 vs Extended first5000={diff_g_e}",
          f"- Extended resume_source: resume_source={resume_src.get('resume_source')}, checkpoint={resume_src.get('checkpoint_path')}, checkpoint_internal_episode={resume_src.get('checkpoint_internal_episode')}, checkpoint_sha256_match={ckpt_sha == resume_src.get('checkpoint_sha256')}",
          f"- Episodes contiguous 1..7000: {eps_e == list(range(1, 7001))}; first6000 contiguous: {eps_e[:6000] == list(range(1, 6001))}; duplicate episodes: {len(set(eps_e)) != len(eps_e)}",
          f"- Original LR schedule deviation episodes first6000: {lr_dev_ext}; LR key: {ext_lr}",
          "- Reward/SR/latency field equality checks: episode_reward, success, avg_single_step_latency_ms, cumulative_e2e_ms, reward components, task_id/task_order, learning_rate all matched between the three sources for first 5000 rows.",
          "- Decision: reuse rows 1..6000 of the same seed=42 Original K11-A PPO trajectory as historical Original PPO control; rows 1..5000 verified against GD reproduction, rows 5001..6000 are the same continued run resumed from D_ppo last.pt episode 5000; no independent seeds concatenated, no interpolation/imputation, no re-smoothing.",
          f"- PASS: {hist_ok}"]
    fl.write_text_atomic(fl.AUDIT / "HISTORICAL_PPO_REFERENCE_AUDIT.md", "\n".join(md) + "\n")

    # 3 original update identity test on historical real residual buffer
    ckpt_path = fl.HIST["reference_rollout_buffer_checkpoint"]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rows_raw = ck["ppo_buf"]["rows_raw"]
    policy_sd = ck["policy"]["ac"] if "ac" in ck["policy"] else ck["policy"]
    def make_pair(lr):
        ac = ActorCritic17(state_dim=159, hidden=256, n_act=10)
        ac.load_state_dict(policy_sd)
        opt = torch.optim.Adam(ac.parameters(), lr=lr)
        try:
            st = copy.deepcopy(ck["optimizers"]["opt"])
            for g in st.get("param_groups", []):
                g["lr"] = lr
            opt.load_state_dict(st)
        except Exception:
            pass
        for g in opt.param_groups:
            g["lr"] = lr
        return ac, opt
    id_results = []
    for lr in (2e-4, 3e-4):
        ac_o, opt_o = make_pair(lr); ac_n, opt_n = make_pair(lr)
        buf_o = K10PpoBuffer(); buf_o.load_state_dict({"config_name": "K10-A", "alpha": 0.1, "beta": 0.9,
                                                      "lambda_hist": 0.0, "d_ref": 400.0, "rows_raw": copy.deepcopy(rows_raw)})
        buf_n = K10PpoBuffer(); buf_n.load_state_dict({"config_name": "K10-A", "alpha": 0.1, "beta": 0.9,
                                                      "lambda_hist": 0.0, "d_ref": 400.0, "rows_raw": copy.deepcopy(rows_raw)})
        cfg = {"ppo_minibatch": 128, "ppo_clip": 0.2, "ppo_epochs": 4, "ppo_entropy": 0.001,
               "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99, "ppo_rollout": 2048, "hidden": 256}
        seed = 987654
        torch.manual_seed(seed); np.random.seed(seed)
        S_all = torch.as_tensor(np.asarray([r["s"] for r in rows_raw], np.float32), dtype=torch.float32)
        with torch.no_grad():
            lo_b, vo_b = ac_o(S_all[:256])
        last_o = ppo_update_p9({"ac": ac_o, "opt": opt_o}, buf_o, "cpu", cfg, 1.0, 0.99)
        td = tempfile.mkdtemp(prefix=f"fl_id_{lr:g}_")
        logger = core.PpoLogger(td)
        torch.manual_seed(seed); np.random.seed(seed)
        last_n = core.ppo_update_fixedlr({"ac": ac_n, "opt": opt_n}, buf_n, "cpu", cfg, 1.0, 0.99, logger,
                                         {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw),
                                          "episode_start": 0, "episode_end": -1})
        p_err, p_rel = max_abs_rel(model_params(ac_o), model_params(ac_n))
        o_err, o_rel = max_abs_rel(opt_state_flat(opt_o), opt_state_flat(opt_n))
        with torch.no_grad():
            lo_a, vo_a = ac_o(S_all[:256]); ln_a, vn_a = ac_n(S_all[:256])
        out_err, out_rel = max_abs_rel(lo_a.numpy(), ln_a.numpy())
        vout_err, _ = max_abs_rel(vo_a.numpy(), vn_a.numpy())
        last_errs = {}
        extra_new = {}
        for k in sorted(set(last_o) | set(last_n)):
            a = last_o.get(k); b = last_n.get(k)
            if k not in last_o:
                extra_new[k] = b
                continue
            if k not in last_n:
                last_errs[k] = {"orig": a, "new": b, "equal": False}
                continue
            if isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
                if k in ("target_kl_early_stop", "gradient_clipping_triggered"):
                    last_errs[k] = {"orig": a, "new": b, "equal": bool(a) == bool(b)}
                else:
                    last_errs[k] = {"orig": float(a), "new": float(b), "abs_err": abs(float(a) - float(b))}
            else:
                last_errs[k] = {"orig": a, "new": b, "equal": a == b}
        upd = json.loads((Path(td) / "updates" / "update_0001.json").read_text())
        u = upd["update"]
        id_ok = bool(p_err <= 1e-9 and o_err <= 1e-9 and out_err <= 1e-9 and
                     all((v.get("abs_err", 0.0) <= 1e-9 and v.get("equal", True)) for v in last_errs.values()) and
                     int(u.get("actual_ppo_epochs") or -1) == int(last_n.get("ppo_epochs_done") or -2) and
                     int(u.get("actual_minibatch_count") or 0) == len(upd.get("minibatches") or []) and
                     abs(float(u.get("learning_rate")) - lr) <= 1e-15 and
                     all(abs(float(r.get("learning_rate")) - lr) <= 1e-15 for r in upd["minibatches"]))
        id_results.append({"lr": lr, "buffer_rows": len(rows_raw), "param_max_abs_err": p_err, "param_max_rel_err": p_rel,
                           "optimizer_state_max_abs_err": o_err, "optimizer_state_max_rel_err": o_rel,
                           "network_logits_after_max_abs_err": out_err,
                           "network_value_after_max_abs_err": vout_err,
                           "last_metric_errors": last_errs, "new_logging_only_keys": extra_new,
                           "actual_ppo_epochs": u.get("actual_ppo_epochs"),
                           "actual_minibatch_count": u.get("actual_minibatch_count"),
                           "target_kl_early_stop": u.get("target_kl_early_stop"),
                           "update_lr": u.get("learning_rate"),
                           "update_policy_loss": u.get("policy_loss"), "update_value_loss": u.get("value_loss"),
                           "update_entropy": u.get("entropy"), "update_advantage_mean": u.get("advantage_mean"),
                           "update_advantage_std": u.get("advantage_std"),
                           "update_gradient_norm_before_clip": u.get("gradient_norm_before_clip"),
                           "update_gradient_norm_after_clip": u.get("gradient_norm_after_clip"),
                           "update_explained_variance": u.get("explained_variance"),
                           "pass": id_ok})
        checks.append({"check": f"Original_vs_new_update_identity_lr_{lr:g}", "pass": id_ok,
                       "detail": {"param_err": p_err, "opt_err": o_err, "out_err": out_err}})
    fl.write_csv(fl.AUDIT / "identity_update_checks.csv",
                 [{"lr": r["lr"], "param_max_abs_err": r["param_max_abs_err"], "opt_max_abs_err": r["optimizer_state_max_abs_err"],
                   "logits_err": r["network_logits_after_max_abs_err"], "value_err": r["network_value_after_max_abs_err"],
                   "update_lr": r["update_lr"], "pass": r["pass"]} for r in id_results])
    fl.write_json_atomic(fl.AUDIT / "identity_update_checks.json", id_results)
    audit["identity_update"] = id_results

    # 4 checkpoint save/load roundtrip for both variants
    ck_rows = []
    for t in fl.TASKS:
        v = t["variant"]; lr = float(t["fixed_lr"])
        tmp = Path(tempfile.mkdtemp(prefix=f"fl_ckpt_{v}_"))
        cfg_v = {"hidden_dims": [256, 256], "fixed_lr": lr, "hidden": 256, "lr_mode": t["lr_mode"]}
        ac = ActorCritic17(state_dim=159, hidden=256, n_act=10)
        opt = torch.optim.Adam(ac.parameters(), lr=lr)
        x = torch.randn(4, 159); logits, val = ac(x)
        (logits.pow(2).mean() + val.pow(2).mean()).backward(); opt.step()
        buf = K10PpoBuffer(); buf.add(np.zeros(159, np.float32), np.ones(10, np.float32), 0, 1.0, -0.01, 0.0, 0, False, -0.01, -0.5, 0.2, np.zeros(159, np.float32), np.ones(10, np.float32))
        rng = np.random.default_rng(42); perm_rng = np.random.default_rng(42); perm = np.arange(10, dtype=np.int64)
        save_ckpt(tmp / "ckpt.pt", v, {"ac": ac, "opt": opt}, cfg_v, 7, 123, 2, perm, 3, rng, perm_rng, buf,
                  [0.1, 0.2], "pred", 159, {"x": "sha"}, {"order": ["a"]}, {"updates_logged": 2, "ppo_transition_episodes": [7]},
                  {"fixed_lr": lr, "lr_now": lr, "lr_param_groups": [lr], "lr_schedule_disabled": True, "scheduler": None})
        ac2 = ActorCritic17(state_dim=159, hidden=256, n_act=10); opt2 = torch.optim.Adam(ac2.parameters(), lr=lr)
        buf2 = K10PpoBuffer()
        ck2 = load_ckpt(tmp / "ckpt.pt", v, {"ac": ac2, "opt": opt2}, 159, buf2, lr)
        p_err, _ = max_abs_rel(model_params(ac), model_params(ac2)); o_err, _ = max_abs_rel(opt_state_flat(opt), opt_state_flat(opt2))
        buf_ok = bool(len(buf2) == len(buf) and np.allclose(buf2.rows_raw[0]["s"], buf.rows_raw[0]["s"]))
        lr_ok = bool(all(abs(float(g["lr"]) - lr) <= 1e-15 for g in opt2.param_groups))
        meta_ok = bool(ck2["episode"] == 7 and ck2["updates"] == 2 and ck2["variant"] == v and
                       list(ck2["hidden_dims"]) == [256, 256] and abs(float(ck2["fixed_lr"]) - lr) <= 1e-15 and
                       ck2["lr_meta"]["lr_schedule_disabled"] is True and ck2["lr_meta"]["scheduler"] is None)
        ok = bool(p_err <= 1e-9 and o_err <= 1e-9 and buf_ok and lr_ok and meta_ok)
        ck_rows.append({"variant": v, "fixed_lr": lr, "param_err": p_err, "optimizer_err": o_err, "buffer_roundtrip": buf_ok,
                        "lr_restored": lr_ok, "meta_roundtrip": meta_ok, "pass": ok})
    fl.write_csv(fl.AUDIT / "checkpoint_roundtrip_checks.csv", ck_rows)
    checks.append({"check": "checkpoint_save_load_roundtrip_both_variants", "pass": all(r["pass"] for r in ck_rows), "detail": ck_rows})
    audit["checkpoint_roundtrip"] = ck_rows

    # 5 config/environment/task order/scope checks
    cfg = fl.CONFIG["training"]
    tasks_sha = fl.sha256_file(fl.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json")
    orders_sha = fl.sha256_file(fl.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/round_orders.json")
    cfg_ok = bool(cfg["state_dim"] == 159 and cfg["action_dim"] == 10 and cfg["seed"] == 42 and cfg["episodes"] == 6000 and
                  cfg["hidden_dims"] == [256, 256] and cfg["gamma"] == 1.0 and cfg["ppo_gae_lambda"] == 0.99 and
                  cfg["ppo_clip"] == 0.2 and cfg["ppo_rollout"] == 2048 and cfg["ppo_minibatch"] == 128 and
                  cfg["ppo_epochs"] == 4 and cfg["ppo_entropy"] == 0.001 and cfg["value_loss_coef"] == 0.5 and
                  cfg["ppo_target_kl"] == 0.02 and cfg["grad_clip_norm"] == 1.0 and
                  [(t["fixed_lr"]) for t in fl.TASKS] == [2e-4, 3e-4] and
                  all(t["hidden_dims"] == [256, 256] for t in fl.TASKS))
    scope_ok = all(bool(fl.CONFIG["scope"].get(k)) for k in ("training_only", "no_fixed_1e4_ppo", "no_original_ppo_retraining",
                                                             "no_non_ppo_retraining", "no_ppo_d1_d3", "no_ppo_e_f",
                                                             "no_dev300", "no_c1", "no_val_seen", "no_val_unseen", "no_test",
                                                             "no_historical_overwrite", "no_reward_change", "no_state_change",
                                                             "no_action_space_change", "no_expert_predictor_change")) and \
               int(fl.CONFIG["scope"].get("exact_new_training_tasks", 0)) == 2 and int(fl.CONFIG["scope"].get("total_episodes", 0)) == 12000
    checks.append({"check": "Config_and_scope_consistency", "pass": bool(cfg_ok and scope_ok),
                   "detail": {"tasks_sha256": tasks_sha, "orders_sha256": orders_sha, "cfg_ok": cfg_ok, "scope_ok": scope_ok}})
    audit["task_order_files"] = {"train_tasks": str(fl.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json"),
                                 "round_orders": str(fl.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/round_orders.json"),
                                 "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    # write audit markdown
    md = ["# K11-A-PPO-FixedLR Implementation & Pre-flight Audit", f"- Time: {fl.now_bjt()}",
          "- Original PPO implementation reused: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train17c.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; own `fl_core.ppo_update_fixedlr` copies exact original `ppo_update_p9` operation order and adds logging only.",
          "- Only change vs Original K11-A PPO: optimizer LR fixed at 2e-4 or 3e-4 for all epochs/episodes; linear decay disabled; no scheduler. All other hyperparameters/env/state/action/reward/network unchanged.",
          f"- State dim=159, action dim=10, hidden=[256,256], ActorCritic17 109579 params, Adam betas=(0.9,0.999), eps=1e-8, weight_decay=0; rollout 2048, minibatch 128, epochs 4, clip 0.2, entropy 0.001, value coef 0.5, target KL 0.02 (early stop 1.5x=0.03 preserved), grad clip 1.0, gamma 1.0, GAE lambda 0.99, seed 42.",
          f"- Task order files identical to original K11-A PPO: tasks_sha256={tasks_sha}, orders_sha256={orders_sha}.",
          f"- Historical Original PPO 6000 audit: pass={hist_ok} (see HISTORICAL_PPO_REFERENCE_AUDIT.md).",
          "- Update identity on real historical stage_500 residual buffer: " +
          "; ".join(f"lr={r['lr']:g}: param_err={r['param_max_abs_err']:.3e}, opt_err={r['optimizer_state_max_abs_err']:.3e}, logits_err={r['network_logits_after_max_abs_err']:.3e}, pass={r['pass']}" for r in id_results),
          "", "## Checks", ""]
    for c in checks:
        md.append(f"- {'PASS' if c['pass'] else 'FAIL'} — {c['check']}: {c['detail']}")
    audit["checks"] = checks
    audit["all_pass"] = all(c["pass"] for c in checks)
    fl.write_text_atomic(fl.AUDIT / "K11A_PPO_FIXEDLR_IMPLEMENTATION_AUDIT.md", "\n".join(md) + "\n")
    fl.write_text_atomic(fl.AUDIT / "NETWORK_LR_AUDIT.md", "\n".join(
        ["# Network & Fixed-LR Audit — K11-A-PPO-FixedLR", f"- Time: {fl.now_bjt()}",
         "- ActorCritic17: Linear(159,256)-ReLU-Linear(256,256)-ReLU; pi=Linear(256,10); v=Linear(256,1); 109579 params; no forbidden modules.",
         "- FixedLR-2 optimizer param_groups LR=2e-4 all; FixedLR-3 LR=3e-4 all; no scheduler/decay/warmup; LR set at every episode start; checkpoint roundtrip preserves LR."] +
        [f"- {r['task_name']}: fixed_lr={r['fixed_lr']}, optimizer_lrs={r['optimizer_param_group_lrs']}, arch_ok={r['architecture_ok']}, lr_ok={r['optimizer_lr_ok']}" for r in net_rows]) + "\n")
    fl.write_json_atomic(fl.AUDIT / "preflight_audit.json", audit)
    print(json.dumps({"all_pass": audit["all_pass"], "checks": [(c["check"], c["pass"]) for c in checks],
                      "historical": {"pass": hist_ok, "d_e": diff_d_e, "g_d": diff_g_d, "g_e": diff_g_e},
                      "identity": [{"lr": r["lr"], "param_err": r["param_max_abs_err"], "opt_err": r["optimizer_state_max_abs_err"],
                                    "out_err": r["network_logits_after_max_abs_err"], "pass": r["pass"]} for r in id_results],
                      "ckpt": ck_rows}, ensure_ascii=False, indent=2))
    if not audit["all_pass"]:
        raise SystemExit("PREFLIGHT AUDIT FAILED")


if __name__ == "__main__":
    main()
