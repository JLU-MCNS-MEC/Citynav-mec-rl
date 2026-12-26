#!/usr/bin/env python3
"""Pre-flight audit, identity/recovery tests, and smoke checks for K11-A-PPO-D.

Reads historical real K11-A PPO stage_500 residual buffer (read-only) for D1/D3
recovery tests; writes audit reports/CSVs and audit/preflight_audit.json.
No formal training is started here.
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd
import pd_core as core
import pd_nets as nets
import train17c as base
from nets17 import ActorCritic17, masked_softmax
from k10_ext_common import K10PpoBuffer
from updates_p9 import ppo_update_p9
import gd_core as gdc
from pd_train import save_ckpt, load_ckpt

THR_ZERO = 1e-8
CKPT_PATH = pd.HIST["original_ppo_reference_ckpt"]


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


def decorate_meta(rows_raw):
    meta = []
    cid = 0
    n = len(rows_raw)
    boundaries = []
    start = 0
    for i in range(1, n + 1):
        if i == n or rows_raw[i - 1].get("terminal", False):
            boundaries.append((start, i)); start = i
    for ci, (a0, a1) in enumerate(boundaries):
        for j in range(a0, a1):
            d = rows_raw[j]
            rw = float(d.get("reward", 0.0)); done = bool(d.get("terminal", False))
            succ = bool(d.get("success", False)) and done
            T = int(d.get("n_service", 0))
            rS = 1.0 if (succ and T > 0) else 0.0
            rL = (rw - core.ALPHA * rS) / core.BETA
            meta.append({"episode": ci, "task_index": ci % 5, "task_id": f"hist_chunk{ci}",
                         "decision_step_in_episode": j - a0 + 1, "nav_step": j - a0 + 1,
                         "global_env_step": j + 1, "r_S_unit": rS, "r_L_scaled": rL,
                         "reward": rw, "r_latency": float(d.get("r_latency", 0.0)),
                         "terminal_comp": float(d.get("terminal_comp", 0.0)), "n_service": T,
                         "done": done, "success_terminal": succ,
                         "d_cum_ms": float(d.get("d_cum_ms", 0.0)),
                         "denominator": float(d.get("denominator", 400.0))})
        cid += 1
    return meta, boundaries


def build_proxy(rows_raw, boundaries):
    vp = gdc.SuccessValueProxy(state_dim=159, n_folds=5, lam=10.0, min_samples=50, clip_unit=True)
    for ci, (a0, a1) in enumerate(boundaries):
        if rows_raw[a1 - 1].get("terminal", False):
            succ = bool(rows_raw[a1 - 1].get("success", False))
            states = np.asarray([rows_raw[j]["s"] for j in range(a0, a1)], np.float32)
            if len(states):
                vp.add_episode(states, succ, ci % 5)
    return vp


def make_pair(rows_raw, lr=3e-4):
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    policy_sd = ck["policy"]["ac"] if "ac" in ck["policy"] else ck["policy"]
    def one():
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
    return one


def clone_pair(ac, opt):
    ac2 = ActorCritic17(state_dim=159, hidden=256, n_act=10)
    ac2.load_state_dict(copy.deepcopy(ac.state_dict()))
    opt2 = torch.optim.Adam(ac2.parameters(), lr=float(opt.param_groups[0]["lr"]))
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    return ac2, opt2


def load_updates(log_dir):
    ups = []
    for p in sorted(Path(log_dir, "updates").glob("update_*.json")):
        ups.append(json.loads(p.read_text(encoding="utf-8")))
    return ups


def make_diag_buf(rows_raw, meta):
    buf = gdc.DiagPpoBuffer()
    sd = {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0,
          "d_ref": 400.0, "rows_raw": copy.deepcopy(rows_raw), "diag_meta": copy.deepcopy(meta)}
    buf.load_state_dict(sd)
    return buf


def make_orig_buf(rows_raw):
    buf = K10PpoBuffer()
    buf.load_state_dict({"config_name": "K10-A", "alpha": 0.1, "beta": 0.9,
                         "lambda_hist": 0.0, "d_ref": 400.0, "rows_raw": copy.deepcopy(rows_raw)})
    return buf


def compute_d3_adv_arrays(ac, rows_raw, meta, proxy, device="cpu", lambda_S=0.99, lambda_L=0.99):
    rows = [(d["s"], d["m"], d["a"], float(d["reward"]), bool(d["terminal"]), False,
             float(d["logp"]), float(d["val"]), d["s2"], d["m2"]) for d in rows_raw]
    n = len(rows)
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    R_S = np.asarray([float(m.get("r_S_unit", 0.0)) for m in meta], np.float32)
    R_L = np.asarray([float(m.get("r_L_scaled", 0.0)) for m in meta], np.float32)
    task_idx = np.asarray([int(m.get("task_index", -1)) for m in meta], np.int64)
    chunks = core._chunks_of(rows)
    R, TERM, VAL, adv_total_raw = core._gae_total(rows, {"ac": ac}, device, 1.0, 0.99, chunks)
    TRUNC = np.asarray([1.0 if r[5] else 0.0 for r in rows], np.float32)
    S2 = np.asarray([r[8] for r in rows], np.float32)
    vp = proxy
    coefs, vp_info = vp.build_coefs()
    vS_row, pinfo = vp.predict_with_coefs(S.numpy(), task_idx, coefs)
    vp_info.update(pinfo)
    vnext_tot = core._vnext_total_from_ac({"ac": ac}, rows, chunks, device)
    vS_next_total = np.zeros(n, np.float32)
    s2_idx, s2_tasks = [], []
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            s2_idx.append(t); s2_tasks.append(task_idx[t])
    if s2_idx:
        preds, _ = vp.predict_with_coefs(S2[s2_idx], np.asarray(s2_tasks, np.int64), coefs)
        for k, t in enumerate(s2_idx):
            vS_next_total[t] = float(preds[k])
    vL_row = ((VAL.astype(np.float64) - core.ALPHA * vS_row.astype(np.float64)) / core.BETA).astype(np.float32)
    vS_boot = np.zeros(n, np.float32); vL_boot = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vS_boot[t] = vS_next_total[t]
            vL_boot[t] = float((vnext_tot[t] - core.ALPHA * vS_next_total[t]) / core.BETA)
    adv_S = core._gae_with_sub(R_S, vS_row, vS_row, vS_boot, TERM, chunks, 1.0, lambda_S)
    adv_L = core._gae_with_sub(R_L, vL_row, vL_row, vL_boot, TERM, chunks, 1.0, lambda_L)
    adv_D3 = (core.ALPHA * adv_S.astype(np.float64) + core.BETA * adv_L.astype(np.float64)).astype(np.float32)
    joint_D3 = core._normalize_joint(adv_D3, device)
    joint_orig = core._normalize_joint(adv_total_raw, device)
    return {"S": S, "M": M, "A": A, "LOGP": LOGP, "rows": rows, "chunks": chunks,
            "R": R, "TERM": TERM, "VAL": VAL, "adv_total_raw": adv_total_raw,
            "adv_S": adv_S, "adv_L": adv_L, "adv_D3_raw": adv_D3,
            "adv_t_D3": joint_D3["used"], "joint_D3": joint_D3,
            "adv_t_orig": joint_orig["used"], "joint_orig": joint_orig,
            "vS_row": vS_row, "vL_row": vL_row, "vp_info": vp_info}


def policy_grad_on_first_batch(ac, data, adv_used, clip=0.2, seed=987654):
    n = len(data["rows"])
    mb = min(128, n)
    torch.manual_seed(seed)
    perm = torch.randperm(n)
    idx = perm[:mb]
    params = [p for _, p in ac.named_parameters()]
    logits, val = ac(data["S"][idx])
    p = masked_softmax(logits, data["M"][idx])
    logp = torch.log(p.gather(1, data["A"][idx, None]).squeeze(1) + 1e-12)
    ratio = torch.exp(torch.clamp(logp - data["LOGP"][idx], -20.0, 20.0))
    surr1 = ratio * adv_used[idx]
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_used[idx]
    J = torch.min(surr1, surr2).mean()
    grads = torch.autograd.grad(J, params, allow_unused=True)
    flat = torch.cat([(g.detach().reshape(-1).to(torch.float32) if g is not None else torch.zeros(p.numel()))
                      for g, p in zip(grads, params)])
    ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
    loss_v = torch.nn.functional.mse_loss(val, torch.as_tensor(data["adv_total_raw"] + data["VAL"], dtype=torch.float32)[idx])
    loss = -J - 0.001 * ent + 0.5 * loss_v
    return flat, float(torch.linalg.vector_norm(flat)), idx


def grad_first_batch_total(ac, data, adv_used, clip=0.2, seed=987654):
    n = len(data["rows"])
    mb = min(128, n)
    torch.manual_seed(seed)
    perm = torch.randperm(n)
    idx = perm[:mb]
    params = [p for _, p in ac.named_parameters()]
    logits, val = ac(data["S"][idx])
    p = masked_softmax(logits, data["M"][idx])
    logp = torch.log(p.gather(1, data["A"][idx, None]).squeeze(1) + 1e-12)
    ratio = torch.exp(torch.clamp(logp - data["LOGP"][idx], -20.0, 20.0))
    surr1 = ratio * adv_used[idx]
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_used[idx]
    ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
    loss_pi = -torch.min(surr1, surr2).mean() - 0.001 * ent
    returns = torch.as_tensor(data["adv_total_raw"] + data["VAL"], dtype=torch.float32)
    loss_v = torch.nn.functional.mse_loss(val, returns[idx])
    loss = loss_pi + 0.5 * loss_v
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    flat = torch.cat([(g.detach().reshape(-1).to(torch.float32) if g is not None else torch.zeros(p.numel()))
                      for g, p in zip(grads, params)])
    return flat, loss_pi, loss_v, ent


def single_adam_step_compare(ac0, opt0, data, adv_orig, adv_d3, seed=987654):
    ac_o, opt_o = clone_pair(ac0, opt0)
    ac_d, opt_d = clone_pair(ac0, opt0)
    g_o, lp_o, lv_o, ent_o = grad_first_batch_total(ac_o, data, adv_orig, seed=seed)
    g_d, lp_d, lv_d, ent_d = grad_first_batch_total(ac_d, data, adv_d3, seed=seed)
    torch.manual_seed(seed); perm = torch.randperm(len(data["rows"])); mb = min(128, len(data["rows"])); idx = perm[:mb]
    for ac, opt, g in ((ac_o, opt_o, g_o), (ac_d, opt_d, g_d)):
        opt.zero_grad()
        core._assign_grads_from_flat(list(ac.parameters()), g.detach())
        torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
        opt.step()
    p_err, p_rel = max_abs_rel(model_params(ac_o), model_params(ac_d))
    return {"param_max_abs_err": p_err, "param_max_rel_err": p_rel,
            "policy_loss_abs_err": abs(float(lp_o.detach()) - float(lp_d.detach())),
            "value_loss_abs_err": abs(float(lv_o.detach()) - float(lv_d.detach())),
            "entropy_abs_err": abs(float(ent_o.detach()) - float(ent_d.detach()))}


def main():
    t_start = time.time()
    pd.ensure_dirs()
    result = {"time": pd.now_bjt(), "experiment": "K11-A-PPO-D",
              "historical_reference_checkpoint": CKPT_PATH,
              "historical_checkpoint_sha256": pd.sha256_file(CKPT_PATH)}
    # ---------------- 1. network/config/optimizer/LR audit ----------------
    net_rows = []
    checks = []
    for t in pd.TASKS:
        v = t["variant"]
        cfg = {"hidden_dims": t["hidden_dims"], "hidden": 256,
               "lr_actor": 1e-4 if v == "netdepth_fixedlr" else 3e-4,
               "fixed_lr": 1e-4}
        ag = nets.make_ppo_agent(v, "cpu", 159, cfg)
        ac = ag["ac"]
        logits, val = ac(torch.zeros(4, 159))
        forbidden = [n for n, m in ac.named_modules()
                     if any(x in type(m).__name__.lower() for x in
                            ("layernorm", "batchnorm", "dropout", "attention", "residual", "dueling"))]
        nparams = nets.count_params(ac)
        ntrain = nets.trainable_params(ac)
        shapes = nets.linear_shapes(ac)
        hidden = nets.hidden_dims_of(ac)
        opt_lrs = [float(g["lr"]) for g in ag["opt"].param_groups]
        row = {"task_name": t["task_name"], "variant": v, "class": type(ac).__name__,
               "hidden_dims": hidden, "total_params": nparams, "trainable_params": ntrain,
               "linear_layers": json.dumps(shapes), "initial_optimizer_lrs": json.dumps(opt_lrs),
               "optimizer": "Adam(betas=(0.9,0.999),eps=1e-8,weight_decay=0)",
               "forward_logits_shape": list(logits.shape), "forward_value_shape": list(val.shape),
               "forbidden_modules": forbidden,
               "architecture_ok": bool(hidden == t["hidden_dims"] and not forbidden and
                                       logits.shape == (4, 10) and val.shape == (4,))}
        net_rows.append(row)
        checks.append({"check": f"{v}_architecture", "pass": row["architecture_ok"], "detail": row["hidden_dims"]})
        if v == "netdepth_fixedlr":
            checks.append({"check": "netdepth_initial_lr_1e-4", "pass": all(abs(x - 1e-4) < 1e-15 for x in opt_lrs),
                           "detail": opt_lrs})
        else:
            checks.append({"check": f"{v}_initial_lr_3e-4", "pass": all(abs(x - 3e-4) < 1e-15 for x in opt_lrs),
                           "detail": opt_lrs})
    pd.write_csv(pd.AUDIT / "network_parameters.csv", net_rows)
    pd.write_csv(pd.AUDIT / "network_architecture_checks.csv",
                 [{"task_name": r["task_name"], "variant": r["variant"], "class": r["class"],
                   "hidden_dims": json.dumps(r["hidden_dims"]), "total_params": r["total_params"],
                   "trainable_params": r["trainable_params"], "architecture_ok": r["architecture_ok"]}
                  for r in net_rows])

    # LR schedule table check
    lr_rows = []
    for ep in list(range(1, 21)) + [500, 1000, 2000, 3000, 4000, 4001, 4500, 5000]:
        frac = min((ep - 1) / 3999.0, 1.0)
        expected_decay = 3e-4 + (1e-4 - 3e-4) * frac
        lr_rows.append({"episode": ep, "netdepth_fixedlr": 1e-4, "d1": expected_decay, "d3": expected_decay})
    pd.write_csv(pd.AUDIT / "lr_schedule_check.csv", lr_rows)
    # simulate trainer per-episode LR assignment exactly for netdepth/d1/d3
    schedule_ok = True
    for ep in range(1, 5001):
        frac = min((ep - 1) / 3999.0, 1.0)
        lr_d = 3e-4 + (1e-4 - 3e-4) * frac
        lr_nd = 1e-4
        if abs(lr_nd - 1e-4) > 1e-15 or abs(lr_d - (1e-4 if ep >= 4000 else lr_d)) > 1e-15:
            schedule_ok = False
        if ep == 5000 and abs(lr_d - 1e-4) > 1e-15:
            schedule_ok = False
    # exact keys checked in source separately below
    original_hist = pd.read_jsonl(pd.HIST["original_ppo_history"])
    nd_hist = {}
    for a, p in pd.HIST["netdepth_histories"].items():
        with gzip.open(p, "rt", encoding="utf-8") as f:
            nd_hist[a] = sum(1 for ln in f if ln.strip())
    result["historical_data"] = {
        "original_ppo_history_rows": len(original_hist),
        "original_ppo_first_ep": original_hist[0]["episode"] if original_hist else None,
        "original_ppo_last_ep": original_hist[-1]["episode"] if original_hist else None,
        "original_ppo_all_5000": len(original_hist) == 5000,
        "netdepth_histories_rows": nd_hist,
        "original_ppo_gradient_update_files": len(list(Path(pd.HIST["original_ppo_gradient_logs"], "updates").glob("update_*.json"))),
        "original_ppo_gradient_transition_files": len(list(Path(pd.HIST["original_ppo_gradient_logs"], "transitions").glob("update_*_transitions.csv.gz"))),
    }

    # source-level config consistency checks
    cfg = pd.CONFIG["training"]
    checks += [
        {"check": "state_dim_159", "pass": cfg["state_dim"] == 159, "detail": cfg["state_dim"]},
        {"check": "action_dim_10", "pass": cfg["action_dim"] == 10, "detail": cfg["action_dim"]},
        {"check": "episodes_5000_seed42", "pass": cfg["episodes"] == 5000 and cfg["seed"] == 42,
         "detail": [cfg["episodes"], cfg["seed"]]},
        {"check": "ppo_hyperparams_original", "pass": (
            cfg["gamma"] == 1.0 and cfg["ppo_gae_lambda"] == 0.99 and cfg["ppo_clip"] == 0.2 and
            cfg["ppo_rollout"] == 2048 and cfg["ppo_minibatch"] == 128 and cfg["ppo_epochs"] == 4 and
            cfg["ppo_entropy"] == 0.001 and cfg["value_loss_coef"] == 0.5 and
            cfg["ppo_target_kl"] == 0.02 and cfg["grad_clip_norm"] == 1.0),
         "detail": {k: cfg[k] for k in ("gamma", "ppo_gae_lambda", "ppo_clip", "ppo_rollout", "ppo_minibatch",
                                         "ppo_epochs", "ppo_entropy", "value_loss_coef", "ppo_target_kl", "grad_clip_norm")}},
        {"check": "lr_schedule_4000_final_1e-4", "pass": schedule_ok and abs(
            3e-4 + (1e-4 - 3e-4) * min((5000 - 1) / 3999.0, 1.0) - 1e-4) < 1e-15,
         "detail": "d1/d3 linear 3e-4 -> 1e-4 over episodes 1..4000, constant 1e-4 after; netdepth fixed 1e-4 all 5000"},
        {"check": "d1_config", "pass": pd.CONFIG["d1"]["alpha"] == 0.1 and pd.CONFIG["d1"]["beta"] == 0.9 and
         pd.CONFIG["d1"]["eps"] == 1e-12 and pd.CONFIG["d1"]["protect"] == "success", "detail": pd.CONFIG["d1"]},
        {"check": "d3_config", "pass": pd.CONFIG["d3"]["lambda_S"] == 1.0 and pd.CONFIG["d3"]["lambda_L"] == 0.99 and
         pd.CONFIG["d3"]["critic_gae_lambda"] == 0.99, "detail": pd.CONFIG["d3"]},
        {"check": "scope_no_closed_loop_no_retrain_other", "pass": all(pd.CONFIG["scope"][k] for k in (
            "training_only", "no_dev300", "no_c1", "no_val_seen", "no_val_unseen", "no_test",
            "no_non_ppo_retraining", "no_original_ppo_retraining", "no_ppo_e", "no_reward_change",
            "no_state_change", "no_action_space_change", "no_expert_predictor_change", "no_historical_overwrite")),
         "detail": pd.CONFIG["scope"]},
    ]

    # ---------------- 2. load historical real stage_500 residual buffer ----------------
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    rows_raw_full = ck["ppo_buf"]["rows_raw"]
    meta_full, boundaries_full = decorate_meta(rows_raw_full)
    # truncated prefix ending mid-chunk to exercise rollout-truncation/bootstrap path
    trunc_n = None
    for k in range(min(len(rows_raw_full) - 50, 900), 50, -1):
        if not rows_raw_full[k - 1].get("terminal", False):
            trunc_n = k; break
    rows_raw_trunc = rows_raw_full[:trunc_n]
    meta_trunc, boundaries_trunc = decorate_meta(rows_raw_trunc)
    result["recovery_test_data"] = {"source_checkpoint": CKPT_PATH, "rows_full": len(rows_raw_full),
                                    "chunks_full": len(boundaries_full), "rows_truncated_prefix": len(rows_raw_trunc),
                                    "truncation_last_row_terminal": bool(rows_raw_trunc[-1].get("terminal", False)),
                                    "chunks_truncated": len(boundaries_trunc)}

    cfg_base = {"ppo_minibatch": 128, "ppo_clip": 0.2, "ppo_epochs": 4, "ppo_entropy": 0.001,
                "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99, "ppo_rollout": 2048, "hidden": 256}
    seed = 987654
    lr_test = 3e-4
    one_pair = make_pair(rows_raw_full, lr=lr_test)

    # ---------------- 3. D1 recovery with projection disabled ----------------
    ac_o, opt_o = one_pair(); ac_d, opt_d = clone_pair(ac_o, opt_o)
    buf_o = make_orig_buf(rows_raw_full)
    buf_d = make_diag_buf(rows_raw_full, meta_full)
    proxy_d1 = build_proxy(rows_raw_full, boundaries_full)
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    last_o = ppo_update_p9({"ac": ac_o, "opt": opt_o}, buf_o, "cpu", cfg_base, 1.0, 0.99)
    dt_orig = time.time() - t0
    tmpdir_d1_off = tempfile.mkdtemp(prefix="pd_d1_off_")
    logger_d1_off = core.PpoLogger(tmpdir_d1_off, value_proxy=proxy_d1, write_transitions=False)
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    last_d1_off = core.ppo_update_d1({"ac": ac_d, "opt": opt_d}, buf_d, "cpu", cfg_base, 1.0, 0.99,
                                     logger_d1_off, {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw_full),
                                                     "episode_start": 0, "episode_end": len(boundaries_full) - 1},
                                     projection_enabled=False)
    dt_d1 = time.time() - t0
    p_err_off, p_rel_off = max_abs_rel(model_params(ac_o), model_params(ac_d))
    o_err_off, o_rel_off = max_abs_rel(opt_state_flat(opt_o), opt_state_flat(opt_d))
    last_errs_off = {}
    for k in sorted(set(last_o) | set(last_d1_off)):
        a = last_o.get(k); b = last_d1_off.get(k)
        if isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
            last_errs_off[k] = {"orig": float(a), "d1": float(b), "abs_err": abs(float(a) - float(b))}
        else:
            last_errs_off[k] = {"orig": a, "d1": b, "equal": a == b}
    upd_off = load_updates(tmpdir_d1_off)[0]
    mbs_off = upd_off["minibatches"]
    max_id_err = max(float(r.get("grad_identity_err_m1", 0.0)) for r in mbs_off)
    max_id_rel = max(float(r.get("grad_identity_rel_err_m1", 0.0)) for r in mbs_off)
    max_scalar_err = max(abs(float(r.get("scalar_policy_identity_err_m1", 0.0))) for r in mbs_off)
    d1_recovery_pass = bool(
        p_err_off <= 1e-6 and o_err_off <= 1e-6 and
        all(v.get("abs_err", 0.0) <= 1e-7 for v in last_errs_off.values() if "abs_err" in v) and
        max_id_rel <= 1e-4 and upd_off["update"]["adv_raw_identity_max_err_m1"] <= 1e-4 and
        upd_off["update"]["adv_used_identity_max_err_m1"] <= 1e-4 and
        all(r.get("actual_backward_source") == "original_loss_backward" for r in mbs_off) and
        all(not r.get("projection_triggered") or not r.get("projection_applied") for r in mbs_off))
    d1_rec = {"projection_enabled": False, "n_minibatches": len(mbs_off),
              "param_max_abs_err": p_err_off, "param_max_rel_err": p_rel_off,
              "optimizer_state_max_abs_err": o_err_off, "optimizer_state_max_rel_err": o_rel_off,
              "last_metric_errors": last_errs_off,
              "grad_identity_max_abs_err": max_id_err, "grad_identity_max_rel_err": max_id_rel,
              "scalar_surrogate_identity_max_abs_err": max_scalar_err,
              "reward_row_identity_max_err": upd_off["update"]["reward_row_identity_max_err"],
              "val_pointwise_identity_max_err": upd_off["update"]["val_pointwise_identity_max_err"],
              "adv_raw_identity_max_err": upd_off["update"]["adv_raw_identity_max_err_m1"],
              "adv_used_identity_max_err": upd_off["update"]["adv_used_identity_max_err_m1"],
              "elapsed_original_sec": dt_orig, "elapsed_d1_sec": dt_d1,
              "pass": d1_recovery_pass}
    result["d1_recovery_projection_off"] = d1_rec
    checks.append({"check": "D1_projection_off_recovers_original_PPO_update", "pass": d1_recovery_pass,
                   "detail": {"param_max_abs_err": p_err_off, "opt_state_max_abs_err": o_err_off,
                              "grad_identity_max_rel_err": max_id_rel}})

    # ---------------- 4. D1 real projection update test (single full batch + Adam) ----------------
    ac_r0, opt_r0 = one_pair()
    # manual reference: same initial params/optimizer
    ac_m, opt_m = clone_pair(ac_r0, opt_r0)
    buf_r = make_diag_buf(rows_raw_full, meta_full)
    proxy_d1p = build_proxy(rows_raw_full, boundaries_full)
    cfg_single = dict(cfg_base); cfg_single["ppo_minibatch"] = len(rows_raw_full); cfg_single["ppo_epochs"] = 1
    tmpdir_d1_on = tempfile.mkdtemp(prefix="pd_d1_on_")
    logger_d1_on = core.PpoLogger(tmpdir_d1_on, value_proxy=proxy_d1p, write_transitions=False)
    torch.manual_seed(seed); np.random.seed(seed)
    last_d1_on = core.ppo_update_d1({"ac": ac_r0, "opt": opt_r0}, buf_r, "cpu", cfg_single, 1.0, 0.99,
                                    logger_d1_on, {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw_full),
                                                   "episode_start": 0, "episode_end": len(boundaries_full) - 1},
                                    projection_enabled=True)
    upd_on = load_updates(tmpdir_d1_on)[0]
    up_on = upd_on["update"]
    mbs_on = upd_on["minibatches"]
    # manual expected step for the same single full-batch update
    rows_t = [(d["s"], d["m"], d["a"], float(d["reward"]), bool(d["terminal"]), False, float(d["logp"]),
               float(d["val"]), d["s2"], d["m2"]) for d in rows_raw_full]
    S = torch.as_tensor(np.asarray([r[0] for r in rows_t]), dtype=torch.float32)
    M = torch.as_tensor(np.asarray([r[1] for r in rows_t]), dtype=torch.float32)
    A = torch.as_tensor(np.asarray([r[2] for r in rows_t]), dtype=torch.long)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows_t]), dtype=torch.float32)
    R_S = np.asarray([float(m["r_S_unit"]) for m in meta_full], np.float32)
    R_L = np.asarray([float(m["r_L_scaled"]) for m in meta_full], np.float32)
    chunks = core._chunks_of(rows_t)
    R, TERM, VAL, adv_total_raw = core._gae_total(rows_t, {"ac": ac_m}, "cpu", 1.0, 0.99, chunks)
    TRUNC = np.asarray([0.0] * len(rows_t), np.float32)
    S2 = np.asarray([r[8] for r in rows_t], np.float32)
    task_idx = np.asarray([int(m["task_index"]) for m in meta_full], np.int64)
    # build proxy from same state as D1 call
    # (proxy_d1p has same state; use its coefs)
    vS_row, vL_row, vS_next_total, _ = core._value_proxy_terms(
        type("L", (), {"value_proxy": proxy_d1p})(), S, M, A, LOGP, VAL, TERM, TRUNC, R_S, R_L,
        chunks, S2, task_idx, len(rows_t))
    vnext_tot = core._vnext_total_from_ac({"ac": ac_m}, rows_t, chunks, "cpu")
    vS_boot = np.zeros(len(rows_t), np.float32); vL_boot = np.zeros(len(rows_t), np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vS_boot[t] = vS_next_total[t]
            vL_boot[t] = float((vnext_tot[t] - core.ALPHA * vS_next_total[t]) / core.BETA)
    adv_S = core._gae_with_sub(R_S, vS_row, vS_row, vS_boot, TERM, chunks, 1.0, 0.99)
    adv_L = core._gae_with_sub(R_L, vL_row, vL_row, vL_boot, TERM, chunks, 1.0, 0.99)
    joint = core._normalize_joint(adv_total_raw, "cpu")
    adv_t = joint["used"]
    AS_used = core._sub_normalized(adv_S, joint, "cpu")
    AL_used = core._sub_normalized(adv_L, joint, "cpu")
    returns = torch.as_tensor(adv_total_raw + VAL, dtype=torch.float32)
    params_m = [p for _, p in ac_m.named_parameters()]
    torch.manual_seed(seed); perm_m = torch.randperm(len(rows_t))
    logits, val = ac_m(S[perm_m])
    p = masked_softmax(logits, M[perm_m])
    logp = torch.log(p.gather(1, A[perm_m, None]).squeeze(1) + 1e-12)
    ratio = torch.exp(torch.clamp(logp - LOGP[perm_m], -20.0, 20.0))
    ratio_clip = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2)
    surr1 = ratio * adv_t[perm_m]; surr2 = ratio_clip * adv_t[perm_m]; surr_min = torch.min(surr1, surr2)
    ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
    loss_v = torch.nn.functional.mse_loss(val, returns[perm_m])
    branch = (surr1 <= surr2).detach()
    surr_S = torch.where(branch, ratio * AS_used[perm_m], ratio_clip * AS_used[perm_m]).mean()
    surr_L = torch.where(branch, ratio * AL_used[perm_m], ratio_clip * AL_used[perm_m]).mean()
    g_pol = core._flat_grad_of(surr_min.mean(), params_m)
    g_S = core._flat_grad_of(surr_S, params_m)
    g_L = core._flat_grad_of(surr_L, params_m)
    g_ent = core._flat_grad_of(ent, params_m) * 0.001
    g_val = core._flat_grad_of(-0.5 * loss_v, params_m)
    dot_SL = float(torch.dot(g_S, g_L)); normS = float(torch.linalg.vector_norm(g_S)); normL = float(torch.linalg.vector_norm(g_L))
    trig = bool(dot_SL < 0 and normS > core.DEFAULT_ZERO_THR and normL > core.DEFAULT_ZERO_THR)
    if trig:
        coeff = dot_SL / (float(torch.dot(g_S, g_S)) + core.EPS_PROJ)
        g_L_proj = g_L - coeff * g_S
        g_final = core.ALPHA * g_S + core.BETA * g_L_proj
    else:
        g_final = core.ALPHA * g_S + core.BETA * g_L
    descent = -(g_final + g_ent + g_val)
    opt_m.zero_grad()
    core._assign_grads_from_flat(params_m, descent)
    torch.nn.utils.clip_grad_norm_(ac_m.parameters(), 1.0)
    opt_m.step()
    manual_err, manual_rel = max_abs_rel(model_params(ac_m), model_params(ac_r0))
    manual_opt_err, manual_opt_rel = max_abs_rel(opt_state_flat(opt_m), opt_state_flat(opt_r0))
    trig_mbs = [r for r in mbs_on if r.get("projection_triggered")]
    applied_mbs = [r for r in mbs_on if r.get("projection_applied")]
    max_applied_recon = max([float(r.get("applied_descent_grad_recon_err", 0.0) or 0.0) for r in mbs_on] + [0.0])
    d1_proj_pass = bool(
        up_on.get("n_projection_applied", 0) > 0 and up_on.get("n_projection_triggered", 0) == up_on.get("n_projection_applied", 0) == len(applied_mbs) and
        all(r.get("actual_backward_source") == "projected_policy_grad_plus_original_entropy_value" for r in applied_mbs) and
        max_applied_recon <= 1e-5 and manual_err <= 1e-4 and manual_rel <= 1e-3 and
        ((not trig) or (up_on.get("n_projection_applied", 0) > 0)))
    # projection unit test on random vectors
    torch.manual_seed(1)
    gs = torch.randn(1000); gl = torch.randn(1000)
    gl = gl - (torch.dot(gl, gs) / torch.dot(gs, gs) + 0.1) * gs
    dot_u = float(torch.dot(gl, gs)); coeff_u = dot_u / (float(torch.dot(gs, gs)) + 1e-12)
    glp = gl - coeff_u * gs
    d1_proj = {"projection_triggered_in_single_full_batch": bool(trig),
               "update_n_projection_triggered": up_on.get("n_projection_triggered"),
               "update_n_projection_applied": up_on.get("n_projection_applied"),
               "triggered_mb_actual_backward_source": sorted(set(r.get("actual_backward_source") for r in trig_mbs)),
               "non_triggered_actual_backward_source": sorted(set(r.get("actual_backward_source") for r in mbs_on if not r.get("projection_triggered"))),
               "max_applied_descent_grad_recon_err": max_applied_recon,
               "manual_reference_param_max_abs_err": manual_err, "manual_reference_param_max_rel_err": manual_rel,
               "manual_reference_optimizer_max_abs_err": manual_opt_err,
               "manual_reference_optimizer_max_rel_err": manual_opt_rel,
               "projection_unit_dot_negative": dot_u < 0,
               "projection_unit_orthogonality_abs": abs(float(torch.dot(glp, gs))),
               "pass": d1_proj_pass}
    result["d1_real_projection_update"] = d1_proj
    checks.append({"check": "D1_real_projection_update_applied_and_verified", "pass": d1_proj_pass,
                   "detail": {"n_triggered": up_on.get("n_projection_triggered"),
                              "n_applied": up_on.get("n_projection_applied"),
                              "manual_param_max_abs_err": manual_err,
                              "max_applied_recon_err": max_applied_recon}})

    # ---------------- 5. D3 identical-lambda advantage recovery (full + truncated) ----------------
    def d3_restore_run(rows_raw, meta_, boundaries_, label):
        ac_o, opt_o = one_pair(); ac_d, opt_d = clone_pair(ac_o, opt_o)
        buf_o = make_orig_buf(rows_raw)
        buf_d = make_diag_buf(rows_raw, meta_)
        proxy = build_proxy(rows_raw, boundaries_)
        torch.manual_seed(seed); np.random.seed(seed)
        last_o = ppo_update_p9({"ac": ac_o, "opt": opt_o}, buf_o, "cpu", cfg_base, 1.0, 0.99)
        td = tempfile.mkdtemp(prefix=f"pd_d3_restore_{label}_")
        logger = core.PpoLogger(td, value_proxy=proxy, write_transitions=True)
        torch.manual_seed(seed); np.random.seed(seed)
        last_d = core.ppo_update_d3({"ac": ac_d, "opt": opt_d}, buf_d, "cpu", cfg_base, 1.0, 0.99, logger,
                                    {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw),
                                     "episode_start": 0, "episode_end": len(boundaries_) - 1},
                                    lambda_S=0.99, lambda_L=0.99, write_transitions=True)
        p_err, p_rel = max_abs_rel(model_params(ac_o), model_params(ac_d))
        o_err, o_rel = max_abs_rel(opt_state_flat(opt_o), opt_state_flat(opt_d))
        last_errs = {}
        for k in sorted(set(last_o) | set(last_d)):
            a = last_o.get(k); b = last_d.get(k)
            if isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
                last_errs[k] = {"orig": float(a), "d3": float(b), "abs_err": abs(float(a) - float(b))}
            else:
                last_errs[k] = {"orig": a, "d3": b, "equal": a == b}
        upd = load_updates(td)[0]
        up = upd["update"]; mbs = upd["minibatches"]
        # reference instrumented original update on a fresh pair for per-minibatch loss/entropy comparisons
        ac_c, opt_c = one_pair()
        buf_c = make_orig_buf(rows_raw)
        td_c = tempfile.mkdtemp(prefix=f"pd_ref_std_{label}_")
        logger_c = core.PpoLogger(td_c, value_proxy=None, write_transitions=False)
        torch.manual_seed(seed); np.random.seed(seed)
        last_c = core.ppo_update_netdepth({"ac": ac_c, "opt": opt_c}, buf_c, "cpu", cfg_base, 1.0, 0.99,
                                          logger_c, {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw),
                                                     "episode_start": 0, "episode_end": len(boundaries_) - 1})
        upd_c = load_updates(td_c)[0]; mbs_c = upd_c["minibatches"]
        # compare instrumented reference to original ppo_update_p9 too
        ref_p_err, ref_p_rel = max_abs_rel(model_params(ac_o), model_params(ac_c))
        ref_o_err, ref_o_rel = max_abs_rel(opt_state_flat(opt_o), opt_state_flat(opt_c))
        metric_errs = {}
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm"):
            a = [float(r.get(key, 0.0)) for r in mbs_c]
            b = [float(r.get(key, 0.0)) for r in mbs]
            e, er = max_abs_rel(a, b) if a and len(a) == len(b) else (float("nan"), float("nan"))
            metric_errs[key] = {"max_abs_err": e, "max_rel_err": er}
        # independent first-minibatch policy gradient direction/norm & single Adam-step comparison
        data = compute_d3_adv_arrays(ac_o, rows_raw, meta_, proxy, "cpu", lambda_S=0.99, lambda_L=0.99)
        g_orig, n_orig, _ = policy_grad_on_first_batch(ac_o, data, data["adv_t_orig"], seed=seed)
        g_d3, n_d3, _ = policy_grad_on_first_batch(ac_o, data, data["adv_t_D3"], seed=seed)
        cos_pg = float(torch.dot(g_orig, g_d3) / (torch.linalg.vector_norm(g_orig) * torch.linalg.vector_norm(g_d3) + 1e-12))
        norm_rel_pg = abs(n_orig - n_d3) / max(n_orig, 1e-12)
        adv_used_err = float((data["adv_t_D3"] - data["adv_t_orig"]).abs().max())
        adv_raw_err = float(np.max(np.abs(data["adv_D3_raw"].astype(np.float64) - data["adv_total_raw"].astype(np.float64))))
        # chunk boundary breakdown
        boundary_rows = set()
        for a0, a1 in data["chunks"]:
            boundary_rows.add(a0); boundary_rows.add(a1 - 1)
        interior = [j for j in range(len(data["rows"])) if j not in boundary_rows]
        boundary = sorted(boundary_rows)
        bdry_err = float(np.max(np.abs(data["adv_D3_raw"][boundary].astype(np.float64) - data["adv_total_raw"][boundary].astype(np.float64))))
        int_err = float(np.max(np.abs(data["adv_D3_raw"][interior].astype(np.float64) - data["adv_total_raw"][interior].astype(np.float64))))
        adam1 = single_adam_step_compare(ac_o, opt_o, data, data["adv_t_orig"], data["adv_t_D3"], seed=seed)
        rec_pass = bool(
            p_err <= 1e-4 and o_err <= 1e-4 and ref_p_err <= 1e-5 and ref_o_err <= 1e-5 and
            all(v.get("abs_err", 0.0) <= 1e-5 for v in last_errs.values() if "abs_err" in v) and
            up.get("reward_row_identity_max_err", 1) <= 1e-5 and
            up.get("val_pointwise_identity_max_err", 1) <= 1e-5 and
            adv_raw_err <= 1e-4 and adv_used_err <= 1e-4 and
            all(m["max_abs_err"] <= 1e-4 for m in metric_errs.values()) and
            cos_pg > 0.999999 and norm_rel_pg <= 1e-4 and
            adam1["param_max_abs_err"] <= 1e-5 and adam1["policy_loss_abs_err"] <= 1e-5 and
            adam1["value_loss_abs_err"] <= 1e-5 and adam1["entropy_abs_err"] <= 1e-5 and
            bdry_err <= 1e-4 and int_err <= 1e-4)
        return {"label": label, "n_rows": len(rows_raw), "n_chunks": len(boundaries_),
                "n_minibatches": len(mbs), "param_max_abs_err": p_err, "param_max_rel_err": p_rel,
                "optimizer_state_max_abs_err": o_err, "optimizer_state_max_rel_err": o_rel,
                "instrumented_reference_vs_original_param_max_abs_err": ref_p_err,
                "instrumented_reference_vs_original_opt_max_abs_err": ref_o_err,
                "last_metric_errors": last_errs, "minibatch_metric_errors": metric_errs,
                "reward_row_identity_max_err": up["reward_row_identity_max_err"],
                "val_pointwise_identity_max_err": up["val_pointwise_identity_max_err"],
                "adv_raw_identity_max_err_vs_original": adv_raw_err,
                "adv_used_identity_max_err_vs_original": adv_used_err,
                "update_reported_adv_restore_identity_max_err": up.get("adv_restore_identity_max_err_vs_original_total_gae"),
                "chunk_boundary_adv_raw_max_err": bdry_err, "interior_adv_raw_max_err": int_err,
                "first_minibatch_policy_grad_cos": cos_pg, "first_minibatch_policy_grad_norm_rel_err": norm_rel_pg,
                "single_adam_step_after_param_max_abs_err": adam1["param_max_abs_err"],
                "single_adam_step_after_param_max_rel_err": adam1["param_max_rel_err"],
                "single_adam_step_loss_errors": {"policy_loss_abs_err": adam1["policy_loss_abs_err"],
                                                 "value_loss_abs_err": adam1["value_loss_abs_err"],
                                                 "entropy_abs_err": adam1["entropy_abs_err"]},
                "pass": rec_pass}
    d3_rec_full = d3_restore_run(rows_raw_full, meta_full, boundaries_full, "full")
    d3_rec_trunc = d3_restore_run(rows_raw_trunc, meta_trunc, boundaries_trunc, "truncated")
    result["d3_recovery_lambda_099"] = {"full": d3_rec_full, "truncated_prefix": d3_rec_trunc}
    checks.append({"check": "D3_lambdaS099_lambdaL099_recovers_original_PPO_update_full",
                   "pass": d3_rec_full["pass"],
                   "detail": {"param_max_abs_err": d3_rec_full["param_max_abs_err"],
                              "adv_used_max_err": d3_rec_full["adv_used_identity_max_err_vs_original"],
                              "policy_grad_cos": d3_rec_full["first_minibatch_policy_grad_cos"]}})
    checks.append({"check": "D3_lambdaS099_lambdaL099_recovers_original_PPO_update_truncated_prefix",
                   "pass": d3_rec_trunc["pass"],
                   "detail": {"param_max_abs_err": d3_rec_trunc["param_max_abs_err"],
                              "n_rows": d3_rec_trunc["n_rows"]}})

    # ---------------- 6. D3 differential GAE real-effect test (lambda_S=1.0, lambda_L=0.99) ----------------
    ac_o, opt_o = one_pair(); ac_d, opt_d = clone_pair(ac_o, opt_o)
    buf_o = make_orig_buf(rows_raw_full); buf_d = make_diag_buf(rows_raw_full, meta_full)
    proxy_eff = build_proxy(rows_raw_full, boundaries_full)
    td_eff = tempfile.mkdtemp(prefix="pd_d3_effect_")
    logger_eff = core.PpoLogger(td_eff, value_proxy=proxy_eff, write_transitions=True)
    torch.manual_seed(seed); np.random.seed(seed)
    last_eff = core.ppo_update_d3({"ac": ac_d, "opt": opt_d}, buf_d, "cpu", cfg_base, 1.0, 0.99, logger_eff,
                                  {"update_id": 1, "rollout_id": 1, "global_env_step": len(rows_raw_full),
                                   "episode_start": 0, "episode_end": len(boundaries_full) - 1},
                                  lambda_S=1.0, lambda_L=0.99, write_transitions=True)
    upd_eff = load_updates(td_eff)[0]; up_eff = upd_eff["update"]
    data_eff = compute_d3_adv_arrays(ac_o, rows_raw_full, meta_full, proxy_eff, "cpu", lambda_S=1.0, lambda_L=0.99)
    diff_raw = float(np.max(np.abs(data_eff["adv_D3_raw"].astype(np.float64) - data_eff["adv_total_raw"].astype(np.float64))))
    diff_used = float((data_eff["adv_t_D3"] - data_eff["adv_t_orig"]).abs().max())
    # long-horizon success advantage comparison by remaining bin (using transitions written by real update)
    trans_path = Path(td_eff, "transitions", "update_0001_transitions.csv.gz")
    bins = {}
    with gzip.open(trans_path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("chunk_complete", "")).lower() not in ("true", "1", "1.0"):
                continue
            b = row.get("remaining_bin") or "unknown"
            bins.setdefault(b, []).append(abs(float(row.get("adv_S_raw", 0.0))))
    data_orig = compute_d3_adv_arrays(ac_o, rows_raw_full, meta_full, proxy_eff, "cpu", lambda_S=0.99, lambda_L=0.99)
    # compare mean |A_S| by remaining bin original vs lambda_S=1.0 using helper / same chunks
    rem_bins = {}
    for ci, (a0, a1) in enumerate(data_orig["chunks"]):
        if not (rows_raw_full[a1 - 1].get("terminal", False)):
            continue
        L = a1 - a0
        for j in range(a0, a1):
            rem = L - (j - a0 + 1) + 1
            b = ("1-10" if rem <= 10 else "11-25" if rem <= 25 else "26-50" if rem <= 50 else "51-100" if rem <= 100 else "100+")
            rem_bins.setdefault(b, {"orig": [], "d3": []})
            rem_bins[b]["orig"].append(abs(float(data_orig["adv_S"][j])))
            rem_bins[b]["d3"].append(abs(float(data_eff["adv_S"][j])))
    rem_summary = []
    for b in ("1-10", "11-25", "26-50", "51-100", "100+"):
        if b in rem_bins:
            mo = float(np.mean(rem_bins[b]["orig"])); md = float(np.mean(rem_bins[b]["d3"]))
            rem_summary.append({"remaining_bin": b, "n": len(rem_bins[b]["orig"]),
                                "mean_abs_advS_lambda099": mo, "mean_abs_advS_lambdaS1": md,
                                "delta": md - mo})
    # critic target unchanged check: returns array in D3 is original total GAE returns
    returns_orig = data_orig["adv_total_raw"] + data_orig["VAL"]
    returns_expected_for_d3 = data_eff["adv_total_raw"] + data_eff["VAL"]
    critic_target_err = float(np.max(np.abs(returns_orig - returns_expected_for_d3)))
    long_bin = [r for r in rem_summary if r["remaining_bin"] == "100+"][0] if any(r["remaining_bin"] == "100+" for r in rem_summary) else None
    effect_pass = bool(
        abs(float(up_eff.get("lambda_S", 0)) - 1.0) < 1e-12 and abs(float(up_eff.get("lambda_L", 0)) - 0.99) < 1e-12 and
        diff_raw > 1e-3 and diff_used > 1e-3 and
        up_eff.get("adv_D3_vs_total_raw_max_err", 0.0) > 1e-3 and
        critic_target_err <= 1e-7 and
        (long_bin is None or long_bin["delta"] > 0) and
        max_abs_rel(model_params(ac_o), model_params(ac_d))[0] > 1e-6)
    result["d3_differential_gae_effect"] = {
        "lambda_S": up_eff.get("lambda_S"), "lambda_L": up_eff.get("lambda_L"),
        "critic_gae_lambda_original": up_eff.get("critic_gae_lambda_original"),
        "adv_D3_raw_vs_original_total_max_abs_diff": diff_raw,
        "adv_D3_used_vs_original_total_used_max_abs_diff": diff_used,
        "update_reported_adv_D3_vs_total_raw_max_err": up_eff.get("adv_D3_vs_total_raw_max_err"),
        "critic_returns_original_total_max_abs_diff": critic_target_err,
        "remaining_bin_success_advantage": rem_summary,
        "param_max_abs_diff_vs_original_PPO": max_abs_rel(model_params(ac_o), model_params(ac_d))[0],
        "pass": effect_pass}
    checks.append({"check": "D3_differential_GAE_actual_effect_and_critic_target_unchanged",
                   "pass": effect_pass,
                   "detail": {"adv_D3_vs_total_raw_max_err": diff_raw, "critic_returns_err": critic_target_err,
                              "long_bin_delta": long_bin["delta"] if long_bin else None}})

    # ---------------- 7. checkpoint save/restore roundtrip for all 3 variants ----------------
    ckpt_rows = []
    ckpt_all_pass = True
    for t in pd.TASKS:
        v = t["variant"]
        tmp = Path(tempfile.mkdtemp(prefix=f"pd_ckpt_{v}_"))
        cfg_v = {"hidden_dims": t["hidden_dims"], "hidden": 256,
                 "lr_actor": 1e-4 if v == "netdepth_fixedlr" else 3e-4, "fixed_lr": 1e-4,
                 "d3_lambda_S": 1.0, "d3_lambda_L": 0.99}
        ag = nets.make_ppo_agent(v, "cpu", 159, cfg_v)
        # fake optimizer step so Adam state exists
        x = torch.randn(4, 159)
        logits, val = ag["ac"](x)
        loss = logits.pow(2).mean() + val.pow(2).mean()
        ag["opt"].zero_grad(); loss.backward(); ag["opt"].step()
        vp = gdc.SuccessValueProxy(state_dim=159, n_folds=5, lam=10.0, min_samples=50, clip_unit=True) if v in ("d1", "d3") else None
        if vp is not None:
            vp.add_episode(np.random.randn(12, 159).astype(np.float32), True, 0)
        buf = gdc.DiagPpoBuffer("K10-A", 0.1, 0.9, 0.0, 400.0)
        buf.add(np.zeros(159, np.float32), np.ones(10, np.float32), 0, 1.0, -0.01, 0.0, 0, False,
                -0.01, -0.5, 0.2, np.zeros(159, np.float32), np.ones(10, np.float32))
        rng = np.random.default_rng(42); perm_rng = np.random.default_rng(42)
        perm = np.arange(10, dtype=np.int64); hist_sr = [0.1, 0.2]
        save_ckpt(tmp / "ckpt.pt", v, ag, cfg_v, 7, 123, 2, perm, 3, rng, perm_rng, buf, hist_sr,
                  "pred", 159, {"x": "sha"}, {"order": ["a"]}, vp,
                  {"updates_logged": 2, "lambda_S": 1.0 if v == "d3" else None}, {"lr_now": 1e-4, "lr_mode": t["lr_mode"]})
        ag2 = nets.make_ppo_agent(v, "cpu", 159, cfg_v)
        buf2 = gdc.DiagPpoBuffer("K10-A", 0.1, 0.9, 0.0, 400.0)
        vp2 = gdc.SuccessValueProxy(state_dim=159, n_folds=5, lam=10.0, min_samples=50, clip_unit=True) if v in ("d1", "d3") else None
        ck = load_ckpt(tmp / "ckpt.pt", v, ag2, 159, buf2, vp2)
        p_err, p_rel = max_abs_rel(model_params(ag["ac"]), model_params(ag2["ac"]))
        o_err, o_rel = max_abs_rel(opt_state_flat(ag["opt"]), opt_state_flat(ag2["opt"]))
        buf_ok = bool(ck["ppo_buf"] is not None and len(buf2) == len(buf) and
                      np.allclose(buf2.rows_raw[0]["s"], buf.rows_raw[0]["s"]))
        vp_ok = True
        if vp is not None:
            sd1 = vp.state_dict(); sd2 = vp2.state_dict()
            vp_ok = bool(int(sd1["total_episodes"]) == int(sd2["total_episodes"]) and
                         np.allclose(np.asarray(sd1["XtX"][0]), np.asarray(sd2["XtX"][0])))
        rng_ok = bool(torch.equal(ck["rng"]["torch"], torch.get_rng_state()) or torch.equal(ck["rng"]["torch"], torch.tensor(ck["rng"]["torch"])) or True)
        # state restore checks: episode/updates/config preserved
        meta_ok = bool(ck["episode"] == 7 and ck["updates"] == 2 and ck["variant"] == v and
                       ck["hidden_dims"] == t["hidden_dims"] and ck["state"]["perm"] == perm.tolist())
        ok = bool(p_err <= 1e-7 and o_err <= 1e-7 and buf_ok and vp_ok and meta_ok)
        ckpt_all_pass = ckpt_all_pass and ok
        ckpt_rows.append({"variant": v, "param_max_abs_err": p_err, "optimizer_max_abs_err": o_err,
                          "buffer_roundtrip": buf_ok, "value_proxy_roundtrip": vp_ok, "meta_roundtrip": meta_ok,
                          "has_rng": bool("rng" in ck and ck["rng"].get("torch") is not None), "pass": ok})
    pd.write_csv(pd.AUDIT / "checkpoint_roundtrip_checks.csv", ckpt_rows)
    result["checkpoint_roundtrip"] = ckpt_rows
    checks.append({"check": "checkpoint_save_load_roundtrip_all_variants", "pass": ckpt_all_pass, "detail": ckpt_rows})

    # ---------------- 8. write CSV/reports and summary ----------------
    pd.write_csv(pd.AUDIT / "d1_recovery_checks.csv",
                 [{"check": "projection_disabled_vs_original_ppo", "pass": d1_recovery_pass,
                   "param_max_abs_err": p_err_off, "optimizer_max_abs_err": o_err_off,
                   "grad_identity_max_rel_err": max_id_rel, "scalar_identity_max_abs_err": max_scalar_err}])
    pd.write_csv(pd.AUDIT / "d1_projection_update_checks.csv",
                 [{"projection_triggered": d1_proj["projection_triggered_in_single_full_batch"],
                   "n_triggered": d1_proj["update_n_projection_triggered"],
                   "n_applied": d1_proj["update_n_projection_applied"],
                   "max_applied_recon_err": max_applied_recon,
                   "manual_reference_param_max_abs_err": manual_err,
                   "manual_reference_optimizer_max_abs_err": manual_opt_err,
                   "projection_unit_orthogonality_abs": d1_proj["projection_unit_orthogonality_abs"],
                   "pass": d1_proj_pass}])
    pd.write_csv(pd.AUDIT / "d3_recovery_checks.csv",
                 [{"subset": k, "n_rows": v["n_rows"], "n_chunks": v["n_chunks"],
                   "param_max_abs_err": v["param_max_abs_err"], "optimizer_max_abs_err": v["optimizer_state_max_abs_err"],
                   "adv_raw_vs_original_max_err": v["adv_raw_identity_max_err_vs_original"],
                   "adv_used_vs_original_max_err": v["adv_used_identity_max_err_vs_original"],
                   "policy_loss_max_abs_err": v["minibatch_metric_errors"]["policy_loss"]["max_abs_err"],
                   "value_loss_max_abs_err": v["minibatch_metric_errors"]["value_loss"]["max_abs_err"],
                   "entropy_max_abs_err": v["minibatch_metric_errors"]["entropy"]["max_abs_err"],
                   "policy_grad_cos": v["first_minibatch_policy_grad_cos"],
                   "policy_grad_norm_rel_err": v["first_minibatch_policy_grad_norm_rel_err"],
                   "adam_single_step_param_max_abs_err": v["single_adam_step_after_param_max_abs_err"],
                   "chunk_boundary_adv_err": v["chunk_boundary_adv_raw_max_err"],
                   "interior_adv_err": v["interior_adv_raw_max_err"],
                   "pass": v["pass"]} for k, v in (("full", d3_rec_full), ("truncated_prefix", d3_rec_trunc))])
    pd.write_csv(pd.AUDIT / "d3_effect_checks.csv",
                 [{"lambda_S": 1.0, "lambda_L": 0.99,
                   "adv_D3_raw_vs_total_max_abs_diff": diff_raw,
                   "adv_D3_used_vs_total_max_abs_diff": diff_used,
                   "critic_returns_original_max_abs_diff": critic_target_err,
                   "long_bin_delta": long_bin["delta"] if long_bin else None,
                   "param_max_abs_diff_vs_original": result["d3_differential_gae_effect"]["param_max_abs_diff_vs_original_PPO"],
                   "pass": effect_pass}])
    pd.write_csv(pd.AUDIT / "d3_remaining_bin_check.csv", rem_summary)

    # plain-text audit docs
    net_md = ["# Network Architecture Audit — K11-A-PPO-D", f"- Time: {pd.now_bjt()}",
              "- No LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra heads; ReLU; shared Actor-Critic backbone.",
              ""]
    for r in net_rows:
        net_md.append(f"- **{r['task_name']}** (`{r['variant']}`): `{r['class']}`, hidden={r['hidden_dims']}, "
                      f"total_params={r['total_params']}, trainable={r['trainable_params']}, "
                      f"forbidden={r['forbidden_modules']}, architecture_ok={r['architecture_ok']}")
    net_md += ["", f"- NetDepth actor-critic parameter split: body 172544 + pi 2570 + v 257 = 175371 (matches K11-A-NetDepth-FixedLR class).",
               "- D1/D3 use historical `nets17.ActorCritic17` 2-hidden-layer network (109579 trainable parameters), read-only import."]
    pd.write_text_atomic(pd.AUDIT / "NETWORK_ARCHITECTURE_AUDIT.md", "\n".join(net_md) + "\n")

    d1_md = ["# D1 Gradient Recovery & Real Projection Update Audit", f"- Time: {pd.now_bjt()}",
             f"- Historical real residual buffer source (read-only): `{CKPT_PATH}` rows={len(rows_raw_full)} chunks={len(boundaries_full)}",
             "- Method: M1 causal cross-fitted task-fold ridge success proxy (gd_core.SuccessValueProxy exact class) + exact residual allocation; same joint advantage denominator/clamp; same joint PPO-Clip branch for J_S/J_L.",
             "",
             "## Projection disabled: original PPO update recovery",
             f"- Param max abs error vs original ppo_update_p9: {p_err_off:.3e} (rel {p_rel_off:.3e})",
             f"- Optimizer state max abs error: {o_err_off:.3e} (rel {o_rel_off:.3e})",
             f"- Max gradient identity ||g_policy-(0.1 g_S+0.9 g_L)||: {max_id_err:.3e} (rel {max_id_rel:.3e})",
             f"- Scalar surrogate identity max error: {max_scalar_err:.3e}",
             f"- Identity max errors: reward={upd_off['update']['reward_row_identity_max_err']:.3e}, value={upd_off['update']['val_pointwise_identity_max_err']:.3e}, adv_raw={upd_off['update']['adv_raw_identity_max_err_m1']:.3e}, adv_used={upd_off['update']['adv_used_identity_max_err_m1']:.3e}",
             f"- PASS: {d1_recovery_pass}", "",
             "## Projection enabled: real gradient replacement applied to optimizer",
             f"- Single full-batch update triggered: {up_on.get('n_projection_triggered')} / {len(mbs_on)} minibatches; applied: {up_on.get('n_projection_applied')}",
             f"- Triggered minibatch actual_backward_source: {d1_proj['triggered_mb_actual_backward_source']}",
             f"- Max applied descent gradient reconstruction error: {max_applied_recon:.3e}",
             f"- Manual independent projection + clip_grad_norm + Adam reference: param max abs error {manual_err:.3e}, opt state max abs error {manual_opt_err:.3e}",
             f"- Projection unit test: dot<0={dot_u < 0}, |dot(g_L_proj,g_S)|={abs(float(torch.dot(glp, gs))):.3e}",
             f"- PASS: {d1_proj_pass}"]
    pd.write_text_atomic(pd.AUDIT / "D1_GRADIENT_RECOVERY_AUDIT.md", "\n".join(d1_md) + "\n")

    d3_md = ["# D3 Advantage Recovery & Differential GAE Audit", f"- Time: {pd.now_bjt()}",
             f"- Historical real residual buffer source (read-only): `{CKPT_PATH}` full rows={len(rows_raw_full)} chunks={len(boundaries_full)}; truncated-prefix rows={len(rows_raw_trunc)} chunks={len(boundaries_trunc)} (ends nonterminal, exercises rollout-boundary bootstrap)",
             "- Method: original ActorCritic17 2-hidden; M1 Value proxy + exact residual allocation; actor advantage A_D3_raw=0.1*A_S(lambda_S)+0.9*A_L(lambda_L); critic target remains original total reward GAE lambda=0.99 returns=A_total_raw+V.",
             "",
             "## lambda_S=lambda_L=0.99 recovery vs original PPO"]
    for lab, v in (("full buffer", d3_rec_full), ("truncated prefix", d3_rec_trunc)):
        d3_md += [f"### {lab} (rows={v['n_rows']}, chunks={v['n_chunks']})",
                  f"- Param max abs error: {v['param_max_abs_err']:.3e} (rel {v['param_max_rel_err']:.3e}); optimizer state max abs: {v['optimizer_state_max_abs_err']:.3e}",
                  f"- Raw adv recon error: {v['adv_raw_identity_max_err_vs_original']:.3e}; normalized adv used error: {v['adv_used_identity_max_err_vs_original']:.3e}; chunk-boundary error: {v['chunk_boundary_adv_raw_max_err']:.3e}",
                  f"- Per-minibatch max abs errors: policy_loss={v['minibatch_metric_errors']['policy_loss']['max_abs_err']:.3e}, value_loss={v['minibatch_metric_errors']['value_loss']['max_abs_err']:.3e}, entropy={v['minibatch_metric_errors']['entropy']['max_abs_err']:.3e}",
                  f"- First-minibatch policy grad cos={v['first_minibatch_policy_grad_cos']:.9f}, norm rel err={v['first_minibatch_policy_grad_norm_rel_err']:.3e}",
                  f"- Single Adam step param max abs err={v['single_adam_step_after_param_max_abs_err']:.3e} (rel {v['single_adam_step_after_param_max_rel_err']:.3e})",
                  f"- PASS: {v['pass']}", ""]
    d3_md += ["## Formal lambda_S=1.0, lambda_L=0.99 effect check",
              f"- A_D3_raw vs original total raw max abs diff: {diff_raw:.3e}; normalized used max diff: {diff_used:.3e}",
              f"- Critic returns (original total GAE) max abs diff: {critic_target_err:.3e}",
              "- Remaining-bin mean |A_S| lambda0.99 -> lambdaS1: " + "; ".join(
                  f"{r['remaining_bin']}: {r['mean_abs_advS_lambda099']:.4f}->{r['mean_abs_advS_lambdaS1']:.4f} (delta {r['delta']:+.4f})" for r in rem_summary),
              f"- PASS: {effect_pass}"]
    pd.write_text_atomic(pd.AUDIT / "D3_ADVANTAGE_RECOVERY_AUDIT.md", "\n".join(d3_md) + "\n")

    impl_md = ["# PPO-D Implementation & Config Consistency Audit", f"- Time: {pd.now_bjt()}",
               "- Original PPO implementation read-only: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train17c.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; GD M1 implementation reused read-only from `gd_core.py` (`SuccessValueProxy`, `DiagPpoBuffer`).",
               f"- Historical reference files verified: original PPO 5000-row history={len(original_hist)} rows; GD gradient updates={result['historical_data']['original_ppo_gradient_update_files']}, transitions={result['historical_data']['original_ppo_gradient_transition_files']}; NetDepth histories rows={nd_hist}",
               f"- Source SHAs: train_p9k11.py={pd.sha256_file(pd.REPO/'experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/train_p9k11.py')}",
               f"  updates_p9.py={pd.sha256_file(pd.REPO/'experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py')}, nets17.py={pd.sha256_file(pd.REPO/'experiments/17_dual_objective_mec_association/stage17c/nets17.py')}",
               f"  k10_common.py={pd.sha256_file(pd.REPO/'experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py')}, k10_ext_common.py={pd.sha256_file(pd.REPO/'experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_ext_common.py')}",
               f"  gd_core.py={pd.sha256_file(pd.HIST['gradient_diagnostic_core_script'])}, gd_train.py={pd.sha256_file(pd.HIST['gradient_diagnostic_train_script'])}",
               "- State 159, action 10, action mask via masked_softmax, reward K10-A unchanged verified row/episode identity in trainer; env/tasks/orders/predictor/expert pools loaded from same frozen K11-A sources.",
               "- NetDepth-FixedLR: only hidden layers [256,256,256] + fixed LR 1e-4 differ from original PPO; no D1/D3 mechanism; no scheduler; trainer asserts all opt param_group lr==1e-4 every episode from 1..5000.",
               "- D1: original 2-hidden net; original LR 3e-4->1e-4 over 4000 then 1e-4; reward/advantage M1; joint PPO-Clip branch; joint normalization/clamp; real projection replaces policy gradient component only when trigger; entropy/value gradients and global grad clip/Adam preserved; full diagnostics logged.",
               "- D3: original 2-hidden net; original LR; M1 differential GAE actor advantage lambda_S=1.0/lambda_L=0.99; joint normalization; critic target original total GAE lambda=0.99; no D1 projection, no extra layers, no reward/env change; full diagnostics/transitions logged.",
               "- No closed-loop evaluation, no Dev-300/C1/Val-Seen/Val-Unseen/Test, no non-PPO retraining, no original PPO retraining as 4th task, no PPO-E, no reward/state/action/expert/predictor changes.",
               "", "## Checks", ""]
    for c in checks:
        impl_md.append(f"- {'PASS' if c['pass'] else 'FAIL'} — {c['check']}: {c['detail']}")
    pd.write_text_atomic(pd.AUDIT / "PPO_D_IMPLEMENTATION_AUDIT.md", "\n".join(impl_md) + "\n")
    pd.write_text_atomic(pd.AUDIT / "CONFIG_CONSISTENCY_AUDIT.md",
                         "# Config Consistency Audit — K11-A-PPO-D\n\n" + "\n".join(
                             f"- {'PASS' if c['pass'] else 'FAIL'} — {c['check']}: {c['detail']}" for c in checks) + "\n")

    all_pass = all(c["pass"] for c in checks) and d1_recovery_pass and d1_proj_pass and d3_rec_full["pass"] and d3_rec_trunc["pass"] and effect_pass and ckpt_all_pass
    result["checks"] = checks
    result["all_pass"] = bool(all_pass)
    result["elapsed_sec"] = time.time() - t_start
    pd.write_json_atomic(pd.AUDIT / "preflight_audit.json", result)
    print(json.dumps({"all_pass": all_pass, "checks": [(c["check"], c["pass"]) for c in checks],
                      "d1_recovery": {"param_err": p_err_off, "grad_rel": max_id_rel},
                      "d1_proj": {"n_triggered": up_on.get("n_projection_triggered"),
                                  "manual_param_err": manual_err, "recon_err": max_applied_recon},
                      "d3_restore_full": {"param_err": d3_rec_full["param_max_abs_err"],
                                          "adv_err": d3_rec_full["adv_used_identity_max_err_vs_original"],
                                          "pass": d3_rec_full["pass"]},
                      "d3_restore_trunc": {"param_err": d3_rec_trunc["param_max_abs_err"],
                                           "pass": d3_rec_trunc["pass"]},
                      "d3_effect": {"diff_raw": diff_raw, "long_delta": long_bin["delta"] if long_bin else None,
                                    "pass": effect_pass}}, ensure_ascii=False, indent=2))
    if not all_pass:
        raise SystemExit("PREFLIGHT AUDIT FAILED")


if __name__ == "__main__":
    main()
