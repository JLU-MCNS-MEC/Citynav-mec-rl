#!/usr/bin/env python3
"""Pre-flight consistency / non-interference / identity tests using the real
historical K11-A PPO stage_500 checkpoint rollout buffer (read-only).

No environment/training is started here and no historical file is modified.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd
import gd_core as core

REPO = gd.REPO
for _p in [
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
from nets17 import ActorCritic17, masked_softmax  # noqa: E402
from k10_ext_common import K10PpoBuffer  # noqa: E402
from updates_p9 import ppo_update_p9  # noqa: E402
import train17c as base  # noqa: E402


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


def build_meta_for_buffer(rows):
    """Synthesize diagnostic metadata for the historical residual buffer test only."""
    n = len(rows)
    meta = []
    chunk_starts = []
    start = 0
    for i in range(1, n + 1):
        if i == n or rows[i - 1][4] or rows[i - 1][5]:
            chunk_starts.append((start, i))
            start = i
    cid = 0
    for a0, a1 in chunk_starts:
        for j in range(a0, a1):
            rw = float(rows[j][3]); done = bool(rows[j][4])
            succ = bool(done and (rows[j][3] > 0))
            # use actual success field unavailable in tuple; recover from raw dict separately below
            meta.append({"episode": cid, "task_index": cid % 5, "task_id": f"smoke_chunk{cid}",
                         "decision_step_in_episode": j - a0 + 1, "nav_step": j - a0 + 1,
                         "global_env_step": j + 1, "r_S_unit": 0.0, "r_L_scaled": 0.0,
                         "reward": rw, "r_latency": 0.0, "terminal_comp": 0.0, "n_service": 0,
                         "done": done, "success_terminal": succ, "d_cum_ms": 0.0, "denominator": 400.0})
        cid += 1
    return meta, chunk_starts


def decorate_buffer(buf, rows_raw):
    """Fill correct r_S/r_L and terminal/success from original rows_raw dicts."""
    # rows_raw dicts have exact fields success/terminal/n_service/reward/r_latency/terminal_comp
    meta = []
    cid = 0
    chunk_of = {}
    start = 0
    n = len(rows_raw)
    boundaries = []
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
            meta.append({"episode": ci, "task_index": ci % 5, "task_id": f"smoke_chunk{ci}",
                         "decision_step_in_episode": j - a0 + 1, "nav_step": j - a0 + 1,
                         "global_env_step": j + 1, "r_S_unit": rS, "r_L_scaled": rL,
                         "reward": rw, "r_latency": float(d.get("r_latency", 0.0)),
                         "terminal_comp": float(d.get("terminal_comp", 0.0)), "n_service": T,
                         "done": done, "success_terminal": succ,
                         "d_cum_ms": float(d.get("d_cum_ms", 0.0)),
                         "denominator": float(d.get("denominator", 400.0))})
        chunk_of[ci] = (a0, a1)
    assert len(meta) == n
    return meta, boundaries


def main():
    gd.ensure_dirs()
    ckpt_path = "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_500.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rows_raw = ck["ppo_buf"]["rows_raw"]
    n_rows = len(rows_raw)
    print(f"[smoke] historical stage500 residual buffer rows={n_rows}", flush=True)
    policy_sd = ck["policy"]["ac"] if "ac" in ck["policy"] else ck["policy"]
    lr0 = 3e-4  # stage500 lr original ~2.75e-4; use ckpt config-independent fixed test lr
    cfg = {"ppo_minibatch": 128, "ppo_clip": 0.2, "ppo_epochs": 4, "ppo_entropy": 0.001,
           "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99, "ppo_rollout": 2048, "hidden": 256}

    # Build two identical models/optimizers/buffers
    def make_pair():
        ac = ActorCritic17(state_dim=159, hidden=256, n_act=10)
        ac.load_state_dict(policy_sd)
        opt = torch.optim.Adam(ac.parameters(), lr=lr0)
        try:
            opt.load_state_dict(copy.deepcopy(ck["optimizers"]["opt"]))
        except Exception as e:
            print("[smoke] optimizer state load note:", e, flush=True)
        # ensure lr consistent and step state exists
        for g in opt.param_groups:
            g["lr"] = lr0
        return ac, opt
    ac_o, opt_o = make_pair()
    ac_d, opt_d = make_pair()
    sd_orig = {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0,
               "d_ref": 400.0, "rows_raw": copy.deepcopy(rows_raw)}
    buf_o = K10PpoBuffer()
    buf_o.load_state_dict(sd_orig)
    buf_d = core.DiagPpoBuffer()
    meta_use, boundaries = decorate_buffer(buf_d, rows_raw)
    sd_d = copy.deepcopy(sd_orig)
    sd_d["diag_meta"] = meta_use
    buf_d.load_state_dict(sd_d)
    # synthetic causal value proxy populated from completed chunks' own states/success (test path only)
    vp = core.SuccessValueProxy(state_dim=159, n_folds=5, lam=10.0, min_samples=50, clip_unit=True)
    for ci, (a0, a1) in enumerate(boundaries):
        succ = bool(rows_raw[a1 - 1].get("success", False)) if rows_raw[a1 - 1].get("terminal", False) else False
        states = np.asarray([rows_raw[j]["s"] for j in range(a0, a1)], np.float32)
        if len(states):
            vp.add_episode(states, succ, ci % 5)
    # fixed probe inputs
    S_all = torch.as_tensor(np.asarray([r["s"] for r in rows_raw], np.float32), dtype=torch.float32)
    M_all = torch.as_tensor(np.asarray([r["m"] for r in rows_raw], np.float32), dtype=torch.float32)
    with torch.no_grad():
        lo_b, vo_b = ac_o(S_all[:256]); ld_b, vd_b = ac_d(S_all[:256])
        logit_before_err, _ = max_abs_rel(lo_b.numpy(), ld_b.numpy())
        p_before_err, _ = max_abs_rel(masked_softmax(lo_b, M_all[:256]).numpy(),
                                      masked_softmax(ld_b, M_all[:256]).numpy())
    # ---- run original update ----
    torch.manual_seed(987654); np.random.seed(987654)
    t0 = time.time()
    last_o = ppo_update_p9({"ac": ac_o, "opt": opt_o}, buf_o, "cpu", cfg, 1.0, 0.99)
    dt_o = time.time() - t0
    # ---- run diagnostic update (same RNG seed) ----
    torch.manual_seed(987654); np.random.seed(987654)
    tmpd = tempfile.mkdtemp(prefix="gd_smoke_")
    logger = core.DiagLogger(tmpd, value_proxy=vp)
    t1 = time.time()
    last_d = core.ppo_update_diag({"ac": ac_d, "opt": opt_d}, buf_d, "cpu", cfg, 1.0, 0.99, logger,
                                  {"update_id": 1, "rollout_id": 1, "global_env_step": n_rows,
                                   "episode_start": 0, "episode_end": len(boundaries) - 1})
    dt_d = time.time() - t1
    with torch.no_grad():
        lo_a, vo_a = ac_o(S_all[:256]); ld_a, vd_a = ac_d(S_all[:256])
        logit_after_err, logit_after_rel = max_abs_rel(lo_a.numpy(), ld_a.numpy())
        p_after_err, p_after_rel = max_abs_rel(masked_softmax(lo_a, M_all[:256]).numpy(),
                                               masked_softmax(ld_a, M_all[:256]).numpy())
    param_o = opt_state_o = None
    param_err, param_rel = max_abs_rel(model_params(ac_o), model_params(ac_d))
    os_o = opt_state_flat(opt_o); os_d = opt_state_flat(opt_d)
    opt_err, opt_rel = max_abs_rel(os_o, os_d)
    last_errs = {}
    for k in sorted(set(last_o) | set(last_d)):
        a = last_o.get(k); b = last_d.get(k)
        if isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
            last_errs[k] = {"orig": float(a), "diag": float(b), "abs_err": float(abs(float(a) - float(b)))}
        else:
            last_errs[k] = {"orig": a, "diag": b, "equal": a == b}
    # load written update diagnostics
    upd = json.loads(Path(tmpd, "updates", "update_0001.json").read_text())
    mbs = upd["minibatches"]
    layers = upd["layers"]
    def maxf(key, filt=None):
        vals = []
        for r in mbs:
            if filt and not filt(r):
                continue
            v = r.get(key)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return max(vals) if vals else None
    max_grad_id_1 = maxf("grad_identity_rel_err_m1")
    max_grad_id_2 = maxf("grad_identity_rel_err_m2")
    max_shadow_rel = maxf("shadow_original_rel_err")
    max_grad_recon = maxf("grad_recon_total_err")
    max_adv_used_1 = maxf("scalar_policy_identity_err_m1")
    # check identity from update metadata
    up_meta = upd["update"]
    # projection unit test on random vectors
    torch.manual_seed(1)
    gs = torch.randn(1000); gl = torch.randn(1000)
    # make conflict
    gl = gl - (torch.dot(gl, gs) / torch.dot(gs, gs) + 0.1) * gs
    dot = float(torch.dot(gl, gs)); coeff = dot / (float(torch.dot(gs, gs)) + 1e-12)
    glp = gl - coeff * gs
    proj_unit = {"dot_negative": dot < 0, "orthogonality_abs": abs(float(torch.dot(glp, gs))),
                 "g_proj_norm": float(torch.linalg.vector_norm(0.1 * gs + 0.9 * glp))}
    # assemble results
    res = {
        "time": gd.now_bjt(), "source_checkpoint": ckpt_path, "buffer_rows": n_rows,
        "chunks": len(boundaries), "n_minibatches": len(mbs), "n_layer_records": len(layers),
        "elapsed_original_sec": dt_o, "elapsed_diag_sec": dt_d,
        "overhead_ratio": (dt_d / dt_o if dt_o > 0 else None),
        "non_interference": {
            "logit_before_max_abs_err": logit_before_err,
            "prob_before_max_abs_err": p_before_err,
            "logit_after_max_abs_err": logit_after_err,
            "logit_after_max_rel_err": logit_after_rel,
            "prob_after_max_abs_err": p_after_err,
            "prob_after_max_rel_err": p_after_rel,
            "param_max_abs_err": param_err, "param_max_rel_err": param_rel,
            "optimizer_state_max_abs_err": opt_err, "optimizer_state_max_rel_err": opt_rel,
            "last_metrics": last_errs,
        },
        "decomposition": {
            "reward_row_identity_max_err": up_meta["reward_row_identity_max_err"],
            "reward_transition_identity_max_err": up_meta["reward_transition_identity_max_err"],
            "val_pointwise_identity_max_err": up_meta["val_pointwise_identity_max_err"],
            "adv_raw_identity_max_err_m1": up_meta["adv_raw_identity_max_err_m1"],
            "adv_raw_identity_max_err_m2": up_meta["adv_raw_identity_max_err_m2"],
            "adv_used_identity_max_err_m1": up_meta["adv_used_identity_max_err_m1"],
            "adv_used_identity_max_err_m2": up_meta["adv_used_identity_max_err_m2"],
            "clamp_fraction": up_meta["clamp_fraction"],
            "value_proxy_info": up_meta["value_proxy_info"],
        },
        "clip_gradient_identity": {
            "max_grad_identity_rel_err_m1": max_grad_id_1,
            "max_grad_identity_rel_err_m2": max_grad_id_2,
            "max_scalar_policy_identity_err_m1": max_adv_used_1,
            "max_grad_recon_total_err": max_grad_recon,
            "max_grad_identity_abs_err_m1": up_meta["grad_identity_max_err_m1"],
            "max_grad_identity_abs_err_m2": up_meta["grad_identity_max_err_m2"],
            "grad_total_reconstruction_max_err": up_meta["grad_total_reconstruction_max_err"],
            "projection_unit": proj_unit,
        },
        "shadow": {
            "max_shadow_original_rel_err": max_shadow_rel,
            "n_conflict_mb": sum(1 for r in mbs if r.get("conflict_flag")),
            "n_projection_triggered": sum(1 for r in mbs if r.get("projection_triggered")),
            "shadow_errors": up_meta.get("shadow_errors", []),
        },
        "tail": {"orig": last_o, "diag": last_d},
    }
    gd.write_json_atomic(gd.AUDIT / "smoke_test_results.json", res)
    gd.write_json_atomic(gd.TESTS / "smoke_test_results.json", res)
    # CSV logs
    rows_grad = [{"metric": "max_grad_identity_abs_err_m1", "value": up_meta["grad_identity_max_err_m1"]},
                 {"metric": "max_grad_identity_rel_err_m1", "value": max_grad_id_1},
                 {"metric": "max_grad_identity_abs_err_m2", "value": up_meta["grad_identity_max_err_m2"]},
                 {"metric": "max_grad_identity_rel_err_m2", "value": max_grad_id_2},
                 {"metric": "grad_total_reconstruction_max_err", "value": up_meta["grad_total_reconstruction_max_err"]},
                 {"metric": "adv_raw_identity_max_err_m1", "value": up_meta["adv_raw_identity_max_err_m1"]},
                 {"metric": "adv_used_identity_max_err_m1", "value": up_meta["adv_used_identity_max_err_m1"]},
                 {"metric": "adv_raw_identity_max_err_m2", "value": up_meta["adv_raw_identity_max_err_m2"]},
                 {"metric": "adv_used_identity_max_err_m2", "value": up_meta["adv_used_identity_max_err_m2"]},
                 {"metric": "param_max_abs_err", "value": param_err},
                 {"metric": "optimizer_state_max_abs_err", "value": opt_err},
                 {"metric": "logit_after_max_abs_err", "value": logit_after_err}]
    gd.write_csv(gd.AUDIT / "gradient_reconstruction_checks.csv", rows_grad)
    rows_sh = [{"minibatch_id": r["minibatch_id"], "ppo_epoch": r["ppo_epoch"],
                "shadow_original_max_abs_err": r.get("shadow_original_max_abs_err"),
                "shadow_original_rel_err": r.get("shadow_original_rel_err"),
                "shadow_original_cos": r.get("shadow_original_cos"),
                "param_actual_change_max_abs_err": param_err} for r in mbs]
    gd.write_csv(gd.AUDIT / "shadow_optimizer_identity_checks.csv", rows_sh)
    # audit markdowns
    def ok(cond): return "PASS" if cond else "FAIL"
    grad_ok = (max_grad_id_1 is not None and max_grad_id_1 < 1e-5 and max_grad_id_2 is not None and max_grad_id_2 < 1e-5)
    adv_ok = (up_meta["adv_raw_identity_max_err_m1"] < 1e-5 and up_meta["adv_used_identity_max_err_m1"] < 1e-5
              and up_meta["adv_raw_identity_max_err_m2"] < 1e-5 and up_meta["adv_used_identity_max_err_m2"] < 1e-5)
    rew_ok = (up_meta["reward_row_identity_max_err"] < 1e-6 and up_meta["reward_transition_identity_max_err"] < 1e-6
              and up_meta["val_pointwise_identity_max_err"] < 1e-5)
    nonint_ok = (logit_after_err < 2e-5 and param_err < 2e-5 and opt_err < 2e-5
                 and all((v.get("abs_err", 0.0) < 1e-4) for v in last_errs.values() if "abs_err" in v))
    shadow_ok = (max_shadow_rel is not None and max_shadow_rel < 1e-4 and not res["shadow"]["shadow_errors"])
    md_rew = ["# Reward and Advantage Decomposition Audit", "",
              f"- Time: {gd.now_bjt()}",
              f"- Test source: real historical K11-A PPO stage_500 residual buffer (read-only), rows={n_rows}, chunks={len(boundaries)}, minibatches={len(mbs)}",
              "- Main decomposition M1: V_total=0.1*V_S_proxy+0.9*V_L_proxy pointwise; V_S_proxy from causal cross-fitted task-fold ridge model on previously completed episodes (fold=task_index%5); V_L_proxy=(V_total-0.1*V_S_proxy)/0.9.",
              "- Alternative decomposition M2: V_S=0, V_L=V_total/0.9 (strict algebraic reference; not interpreted as a unique true sub-value).",
              "- Reward decomposition: r_total=0.1*r_S+0.9*r_L; r_S=unit success terminal only (T>0); r_L=(r_total-0.1*r_S)/0.9. Exact on every transition/episode (zero-service failure r_S=r_L=0).",
              "- Advantage normalization/clamp: same global mean/std (unbiased=False +1e-8) as original joint advantage; sub advantages centered/scaled by the joint std denominator and multiplied by the same common clamp factor c=10/|a_joint_preclamp| when |a_joint_pre|>10; never separately clamped.",
              "",
              "| Check | Max Abs Error | Status |", "|---|---:|---|",
              f"| Reward row identity max error | {up_meta['reward_row_identity_max_err']:.3e} | {ok(up_meta['reward_row_identity_max_err'] < 1e-6)} |",
              f"| Reward transition identity max error | {up_meta['reward_transition_identity_max_err']:.3e} | {ok(up_meta['reward_transition_identity_max_err'] < 1e-6)} |",
              f"| Pointwise V identity max error | {up_meta['val_pointwise_identity_max_err']:.3e} | {ok(up_meta['val_pointwise_identity_max_err'] < 1e-5)} |",
              f"| Adv raw identity max error (M1) | {up_meta['adv_raw_identity_max_err_m1']:.3e} | {ok(up_meta['adv_raw_identity_max_err_m1'] < 1e-5)} |",
              f"| Adv used identity max error (M1) | {up_meta['adv_used_identity_max_err_m1']:.3e} | {ok(up_meta['adv_used_identity_max_err_m1'] < 1e-5)} |",
              f"| Adv raw identity max error (M2) | {up_meta['adv_raw_identity_max_err_m2']:.3e} | {ok(up_meta['adv_raw_identity_max_err_m2'] < 1e-5)} |",
              f"| Adv used identity max error (M2) | {up_meta['adv_used_identity_max_err_m2']:.3e} | {ok(up_meta['adv_used_identity_max_err_m2'] < 1e-5)} |",
              f"| Clamp fraction (joint preclamp |a|>10) | {up_meta['clamp_fraction']:.4f} | recorded |",
              f"| Value proxy info | {json.dumps(up_meta['value_proxy_info'])[:500]} | recorded |",
              "", f"Overall Reward/Advantage Audit: **{ok(rew_ok and adv_ok)}**",
              "", "LIMITATION: single-Critic V_total cannot uniquely identify true V_S/V_L. M1 is a causal cross-fitted proxy for success value plus exact residual allocation; M2 is an algebraic reference. Conclusions must be checked for sensitivity across M1/M2."]
    gd.write_text_atomic(gd.AUDIT / "REWARD_ADVANTAGE_DECOMPOSITION_AUDIT.md", "\n".join(md_rew) + "\n")
    md_clip = ["# PPO-Clip Gradient Identity Audit", "",
               f"- Time: {gd.now_bjt()}",
               "- Surrogate: J_pol = mean(min(ratio*A_total, clip(ratio)*A_total)); g_policy = ∇_theta J_pol (ascent direction, excluding entropy/value).",
               "- Sub-objectives use the SAME joint branch mask (surr1 <= surr2) and SAME joint clip/clamp schedule: J_S/J_L = mean(where(branch, ratio*A_sub, clip(ratio)*A_sub)); no independent sign-based branch selection.",
               f"- Max ||g_policy - (0.1 g_S + 0.9 g_L)||_2 (M1): {up_meta['grad_identity_max_err_m1']:.3e}; relative: {max_grad_id_1:.3e}",
               f"- Max ||g_policy - (0.1 g_S2 + 0.9 g_L2)||_2 (M2): {up_meta['grad_identity_max_err_m2']:.3e}; relative: {max_grad_id_2:.3e}",
               f"- Max scalar surrogate identity error M1: {up_meta.get('grad_identity_max_err_m1')} (abs), M2: {up_meta.get('grad_identity_max_err_m2')}",
               f"- Max total gradient reconstruction error vs -∇loss_original: {up_meta['grad_total_reconstruction_max_err']:.3e}",
               f"- Projection unit test: dot<0={proj_unit['dot_negative']}, |dot(g_L_projected,g_S)|={proj_unit['orthogonality_abs']:.3e}",
               "", f"Overall Clip Gradient Identity Audit: **{ok(grad_ok)}**",
               "", "All gradients are ascent gradients for their corresponding objective; original model update uses -∇loss exactly as original code."]
    gd.write_text_atomic(gd.AUDIT / "PPO_CLIP_GRADIENT_IDENTITY_AUDIT.md", "\n".join(md_clip) + "\n")
    md_non = ["# Diagnostic Non-Interference Audit", "",
              f"- Time: {gd.now_bjt()}",
              f"- Real historical K11-A PPO stage_500 checkpoint residual buffer (rows={n_rows}) used read-only; original ppo_update_p9 vs instrumented ppo_update_diag under identical RNG seed, identical initial parameters/optimizer/rollout buffer.",
              f"- Original update time: {dt_o:.3f}s; diagnostic update time: {dt_d:.3f}s; overhead ratio: {res['overhead_ratio']:.2f}x (includes all shadow/heldout/diagnostic work)",
              "", "| Check | Max Abs Error | Max Rel Error | Status |", "|---|---:|---:|---|",
              f"| Logits after update | {logit_after_err:.3e} | {logit_after_rel:.3e} | {ok(logit_after_err < 2e-5)} |",
              f"| Action probabilities after update | {p_after_err:.3e} | {p_after_rel:.3e} | {ok(p_after_err < 2e-5)} |",
              f"| Final model parameters | {param_err:.3e} | {param_rel:.3e} | {ok(param_err < 2e-5)} |",
              f"| Adam optimizer state (step/exp_avg/exp_avg_sq) | {opt_err:.3e} | {opt_rel:.3e} | {ok(opt_err < 2e-5)} |",
              f"| Last PPO minibatch metric values | — | — | {ok(all((v.get('abs_err', 0.0) < 1e-4) for v in last_errs.values() if 'abs_err' in v))} |",
              f"| Advantage/reward identity max errors | see decomposition audit | — | {ok(rew_ok and adv_ok)} |",
              f"| Gradient clip identity max rel error M1 | — | {max_grad_id_1:.3e} | {ok(grad_ok)} |",
              f"| Shadow original Adam update max rel error | — | {max_shadow_rel:.3e} | {ok(shadow_ok)} |",
              "", "## Last-metrics detailed errors", "```json", json.dumps(last_errs, indent=2), "```",
              "", "## Test design notes",
              "- Diagnostics use torch.autograd.grad on sub-objectives of the same forward graph; .grad is never written by diagnostics; actual loss.backward() / base.grad_norm / clip_grad_norm_(1.0) / opt.step() run in original order.",
              "- Diagnostics call no torch RNG (no rand/randperm beyond original per-epoch randperm); shadow optimizer uses separate cloned parameters and cloned Adam state; real optimizer state is not mutated by shadow.",
              "- The historical residual buffer test includes a synthetic causal value proxy path to exercise M1 cross-fitting; actual training uses only previously completed 4000-episode run episodes.",
              f"- Overall Non-Interference Audit: **{ok(nonint_ok)}**",
              f"- Overall Shadow Optimizer Identity Audit: **{ok(shadow_ok)}**"]
    gd.write_text_atomic(gd.AUDIT / "DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md", "\n".join(md_non) + "\n")
    print(json.dumps({"ok": bool(grad_ok and adv_ok and rew_ok and nonint_ok and shadow_ok),
                      "grad_ok": grad_ok, "adv_ok": adv_ok, "rew_ok": rew_ok,
                      "nonint_ok": nonint_ok, "shadow_ok": shadow_ok,
                      "param_err": param_err, "opt_err": opt_err,
                      "max_grad_id_rel_m1": max_grad_id_1, "max_shadow_rel": max_shadow_rel,
                      "elapsed_orig": dt_o, "elapsed_diag": dt_d,
                      "n_minibatches": len(mbs), "n_conflict": res["shadow"]["n_conflict_mb"],
                      "n_projection": res["shadow"]["n_projection_triggered"]}, ensure_ascii=False, indent=2))
    if not (grad_ok and adv_ok and rew_ok and nonint_ok and shadow_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
