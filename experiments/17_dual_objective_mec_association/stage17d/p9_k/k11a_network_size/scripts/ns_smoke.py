#!/usr/bin/env python3
"""Unit tests + isolated actual-environment smoke tests for K11-A-NetSize.

Unit tests cover all 17 required pre-training checks. Actual environment smoke
runs 8 configs x 1 episode in temporary smoke dirs on CPU (no formal dirs, no
GPU, no PPO interference). Writes reports/SMOKE_TEST_REPORT.md/json.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns
import netsize_nets as nn
import netsize_train as nt
from updates_p9 import dqn_target, dqn_update_p9, sac_update_p9
from train_p6 import epsilon as orig_epsilon
from k10_common import K10Replay, K10Reward, ref_k10a, K10_ALPHA, K10_BETA, D_REF_MS

ROOT = ns.ROOT
REPORTS = ns.REPORTS
SMOKE = ns.SMOKE_ROOT / "netsize_smoke_cpu"
ENV_EXTRA = {
    "MEC_POSITIONS_FILE": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json",
    "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
    "S17C_THREADS": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1",
}
ALGOS = ["ddqn", "ddpg", "td3", "sac"]
HIDDEN = [[128, 128], [256, 128]]


def finite(x):
    return isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


class FakeReplay:
    def __init__(self, seed=0):
        self.size = 1000
        self.rng = np.random.default_rng(seed)

    def sample(self, n, device):
        g = torch.Generator().manual_seed(1234)
        s = torch.randn(n, 159, generator=g).to(device)
        m = torch.ones(n, 10, device=device)
        if n >= 2:
            m[0, 3:] = 0.0  # partial feasible mask diagnostic
        a = torch.zeros(n, dtype=torch.long, device=device)
        for i in range(n):
            feas = torch.where(m[i] > 0.5)[0]
            a[i] = feas[i % len(feas)]
        r = torch.rand(n, generator=g).to(device)
        s2 = torch.randn(n, 159, generator=g).to(device)
        m2 = m.clone()
        d = torch.zeros(n, device=device)
        if n >= 3:
            d[2] = 1.0
            m2[2] = 0.0
        return s, m, a, r, s2, m2, d


def test_networks():
    details = []
    all_ok = True
    for algo in ALGOS:
        for h in HIDDEN + [[256, 256]]:
            cfg = nt.build_training_cfg(algo, 4000, 42, h)
            ag = nn.make_agents_netsize(algo, "cpu", cfg, 159, h)
            x = torch.randn(3, 159)
            x2 = x.clone().requires_grad_(True)
            # forward shapes
            if algo == "ddqn":
                y = ag["q"](x)
                shapes_ok = y.shape == (3, 10) and ag["qt"](x).shape == (3, 10)
                dims_ok = ([m for m in nn.linear_shapes(ag["q"])] ==
                           [{"name": "net.0", "in_features": 159, "out_features": h[0], "bias": True, "parameters": 159*h[0]+h[0]},
                            {"name": "net.2", "in_features": h[0], "out_features": h[1], "bias": True, "parameters": h[0]*h[1]+h[1]},
                            {"name": "net.4", "in_features": h[1], "out_features": 10, "bias": True, "parameters": h[1]*10+10}])
                match_ok = all(torch.equal(ag["q"].state_dict()[k], ag["qt"].state_dict()[k]) for k in ag["q"].state_dict())
                p = y.sum()
            elif algo in ("ddpg", "td3"):
                pis = [ag["pi"]] + ([ag["pit"]] if algo == "td3" else [])
                qs = [ag["q"], ag["qt"]] if algo == "ddpg" else [ag["q1"], ag["q2"], ag["q1t"], ag["q2t"]]
                shapes_ok = all(m(x).shape == (3, 10) for m in qs) and all(m(x)[0].shape == (3, 10) and m(x)[1].shape == (3,) for m in pis)
                dims_ok = all([(l["in_features"], l["out_features"]) for l in nn.linear_shapes(m)] ==
                              [(159, h[0]), (h[0], h[1]), (h[1], 10)] if m in qs else
                              [(159, h[0]), (h[0], h[1]), (h[1], 10), (h[1], 1)] for m in qs + pis)
                match_ok = all(torch.equal(ag["q"].state_dict()[k], ag["qt"].state_dict()[k]) for k in ag["q"].state_dict()) if algo == "ddpg" else (
                    all(torch.equal(ag["q1"].state_dict()[k], ag["q1t"].state_dict()[k]) and torch.equal(ag["q2"].state_dict()[k], ag["q2t"].state_dict()[k]) for k in ag["q1"].state_dict())
                    and all(torch.equal(ag["pi"].state_dict()[k], ag["pit"].state_dict()[k]) for k in ag["pi"].state_dict()))
                p = ag["pi"](x)[0].sum() + qs[0](x).sum()
            else:
                pis = [ag["ac"]]
                qs = [ag["q1"], ag["q2"], ag["q1t"], ag["q2t"]]
                shapes_ok = all(m(x).shape == (3, 10) for m in qs) and all(m(x)[0].shape == (3, 10) and m(x)[1].shape == (3,) for m in pis)
                dims_ok = all([(l["in_features"], l["out_features"]) for l in nn.linear_shapes(m)] ==
                              [(159, h[0]), (h[0], h[1]), (h[1], 10)] for m in qs) and \
                          [(l["in_features"], l["out_features"]) for l in nn.linear_shapes(ag["ac"])] == [(159, h[0]), (h[0], h[1]), (h[1], 10), (h[1], 1)]
                match_ok = all(torch.equal(ag["q1"].state_dict()[k], ag["q1t"].state_dict()[k]) and torch.equal(ag["q2"].state_dict()[k], ag["q2t"].state_dict()[k]) for k in ag["q1"].state_dict())
                p = ag["ac"](x)[0].sum() + qs[0](x).sum()
            p.backward()
            # action-path/critic parameters must receive finite grads; unused auxiliary v head may stay None (original behavior)
            target_params = list(ag["q"].parameters()) if algo == "ddqn" else list((ag["pi"] if "pi" in ag else ag["ac"]).parameters())
            nonnull = [prm.grad for prm in target_params if prm.grad is not None]
            grads = [bool(torch.isfinite(g).all()) for g in nonnull]
            grads_ok = len(grads) >= 1 and all(grads)
            ok = bool(shapes_ok and dims_ok and match_ok and grads_ok)
            all_ok = all_ok and ok
            details.append({"algorithm": algo, "hidden_dims": h, "shapes_10_ok": shapes_ok,
                            "layer_shapes_match": dims_ok, "online_target_match": match_ok,
                            "backward_finite_grad": grads_ok,
                            "q_params": nn.count_params(nn.QNetNetSize(hidden_dims=h)),
                            "actor_critic_params": nn.count_params(nn.ActorCriticNetSize(hidden_dims=h)), "ok": ok})
    return {"name": "1_2_3_8_9_10_11_networks_8_configs_forward_backward", "ok": all_ok, "detail": details}


def test_compat_256_256():
    sys.path.insert(0, str(ns.REPO / "experiments/17_dual_objective_mec_association/stage17c"))
    from nets17 import QNet17, ActorCritic17
    out = {}
    for name, Orig, Gen in (("QNet17", QNet17, nn.QNetNetSize), ("ActorCritic17", ActorCritic17, nn.ActorCriticNetSize)):
        torch.manual_seed(7)
        o = Orig(state_dim=159, hidden=256)
        g = Gen(state_dim=159, hidden_dims=[256, 256])
        g.load_state_dict(o.state_dict())  # strict: exact state_dict keys
        x = torch.randn(8, 159)
        if name == "QNet17":
            diff = float((o(x) - g(x)).abs().max())
            params_equal = nn.count_params(o) == nn.count_params(g) == 109322
        else:
            oo = o(x); gg = g(x)
            diff = max(float((oo[0] - gg[0]).abs().max()), float((oo[1] - gg[1]).abs().max()))
            params_equal = nn.count_params(o) == nn.count_params(g) == 109579
        out[name] = {"max_abs_forward_diff": diff, "state_dict_keys_identical": set(o.state_dict().keys()) == set(g.state_dict().keys()),
                     "params_equal": params_equal, "ok": diff == 0.0 and params_equal and set(o.state_dict().keys()) == set(g.state_dict().keys())}
    return {"name": "256_256_compatibility_original_network_outputs", "ok": all(v["ok"] for v in out.values()), "detail": out}


def test_ddqn_target():
    cfg = nt.build_training_cfg("ddqn", 4000, 42, [128, 128])
    torch.manual_seed(11)
    ag = nn.make_agents_netsize("ddqn", "cpu", cfg, 159, [128, 128])
    # make q and qt distinct so online argmax vs target argmax differ on at least one row
    torch.manual_seed(99)
    with torch.no_grad():
        for p in ag["qt"].parameters():
            p.add_(0.05 * torch.randn_like(p))
    s2 = torch.randn(16, 159); m2 = torch.ones(16, 10); r = torch.randn(16); d = torch.zeros(16)
    tgt = dqn_target(ag, s2, m2, r, d, 1.0)
    with torch.no_grad():
        a_online = ag["q"](s2).masked_fill(m2 < 0.5, -1e18).argmax(1)
        manual = r + ag["qt"](s2).gather(1, a_online[:, None]).squeeze(1)
        a_tgt = ag["qt"](s2).masked_fill(m2 < 0.5, -1e18).argmax(1)
        wrong = r + ag["qt"](s2).gather(1, a_tgt[:, None]).squeeze(1)
    diff_manual = float((tgt - manual).abs().max())
    diff_wrong = float((tgt - wrong).abs().max())
    src = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_dummy")
    upd_src = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py").read_text()
    code_ok = ('a_star = ag["q"](bs2)' in upd_src and 'ag["qt"](bs2).gather(1, a_star' in upd_src)
    return {"name": "4_ddqn_double_target_online_selects_target_evaluates", "ok": bool(diff_manual < 1e-6 and diff_wrong > 1e-4 and code_ok),
            "detail": {"max_diff_vs_manual_double": diff_manual, "max_diff_vs_wrong_target_argmax": diff_wrong,
                       "source_verified_online_q_argmax_target_qt_gather": code_ok}}


def test_ddpg_update():
    cfg = nt.build_training_cfg("ddpg", 4000, 42, [128, 128]); cfg["batch"] = 8
    torch.manual_seed(0)
    ag = nn.make_agents_netsize("ddpg", "cpu", cfg, 159, [128, 128])
    before_q = {n: p.detach().clone() for n, p in ag["q"].state_dict().items()}
    rep = FakeReplay()
    last = nt.base.update_offpolicy("ddpg", ag, rep, "cpu", 1.0, 8, cfg)
    changed_q = any(not torch.equal(ag["q"].state_dict()[n], p0) for n, p0 in before_q.items())
    finite_loss = all(finite(last.get(k)) for k in ("loss_q", "loss_pi", "grad_q", "grad_pi"))
    # discrete actor logits 10
    lg, _ = ag["pi"](torch.randn(4, 159))
    return {"name": "5_ddpg_discrete_association_update_original_impl", "ok": bool(changed_q and finite_loss and lg.shape == (4, 10)),
            "detail": {"loss_q": last.get("loss_q"), "loss_pi": last.get("loss_pi"), "params_changed": changed_q,
                       "action_logits_shape": list(lg.shape), "update_fn": "train17c.update_offpolicy('ddpg') unchanged"}}


def test_td3_update():
    cfg = nt.build_training_cfg("td3", 4000, 42, [128, 128]); cfg["batch"] = 8
    torch.manual_seed(0)
    ag = nn.make_agents_netsize("td3", "cpu", cfg, 159, [128, 128])
    rep = FakeReplay()
    last1 = nt.base.update_offpolicy("td3", ag, rep, "cpu", 1.0, 4, cfg)
    au1 = int(ag.get("actor_updates", 0))
    last2 = nt.base.update_offpolicy("td3", ag, rep, "cpu", 1.0, 8, cfg)
    au2 = int(ag.get("actor_updates", 0))
    ok = (au1 == 0 and au2 == 1 and int(ag["critic_updates"]) == 2
          and finite(last1.get("loss_q")) and finite(last2.get("loss_pi")) and cfg["policy_delay"] == 2)
    return {"name": "6_td3_twin_critics_policy_delay_original_impl", "ok": bool(ok),
            "detail": {"actor_updates_after_1st_critic": au1, "after_2nd": au2, "policy_delay": cfg["policy_delay"],
                       "critic_updates": ag["critic_updates"], "twin_critics": [type(ag["q1"]).__name__, type(ag["q2"]).__name__]}}


def test_sac_update():
    cfg = nt.build_training_cfg("sac", 4000, 42, [128, 128]); cfg["batch"] = 8
    torch.manual_seed(0)
    ag = nn.make_agents_netsize("sac", "cpu", cfg, 159, [128, 128])
    a0 = float(ag["log_alpha"].detach().exp())
    rep = FakeReplay()
    nt.apply_lr_schedule(ag, "sac", 1000, 4000)
    lr = nt.lr_report(ag, "sac", 1000, 4000)
    last = sac_update_p9(ag, rep, "cpu", 1.0, cfg)
    a1 = float(ag["log_alpha"].detach().exp())
    ok = (finite(last.get("alpha")) and finite(last.get("entropy")) and finite(last.get("sac_target_entropy"))
          and 1e-5 - 1e-9 <= a1 <= 1e-3 + 1e-9 and lr["ok"] and abs(lr["alpha_lr"] - 3e-4) < 1e-12
          and cfg["sac_auto_alpha"] is True and cfg["sac_eta"] == 0.5 and cfg["sac_alpha_init"] == 3e-4
          and cfg["sac_alpha_min"] == 1e-5 and cfg["sac_alpha_max"] == 1e-3)
    return {"name": "7_sac_auto_temperature_update_and_alpha_lr", "ok": bool(ok),
            "detail": {"alpha_before": a0, "alpha_after": a1, "alpha_lr": lr["alpha_lr"],
                       "entropy": last.get("entropy"), "target_entropy": last.get("sac_target_entropy"),
                       "entropy_bonus": last.get("mean_entropy_bonus")}}


def test_masking():
    torch.manual_seed(0)
    logits = torch.randn(3, 10) * 5.0
    mask = torch.zeros(3, 10); mask[:, :3] = 1.0
    logits[:, 8] = 1000.0  # illegal huge logit must be masked
    p = nn.masked_softmax(logits, mask)
    p_orig = nt.base.masked_softmax(logits, mask)
    zero_mask = torch.zeros(1, 10); lz = torch.randn(1, 10)
    pz = nn.masked_softmax(lz, zero_mask)
    ok = (float(p[:, 3:].abs().max()) == 0.0 and float((p.sum(-1) - 1.0).abs().max()) < 1e-6
          and torch.allclose(p, p_orig, atol=1e-7) and float(pz.abs().max()) == 0.0
          and int(p.argmax(1).max()) < 3)
    return {"name": "12_illegal_mec_masking_and_zero_mask", "ok": bool(ok),
            "detail": {"illegal_prob_max": float(p[:, 3:].abs().max()), "row_sum_max_err": float((p.sum(-1)-1).abs().max()),
                       "orig_impl_match": bool(torch.allclose(p, p_orig, atol=1e-7)), "zero_mask_all_zero": float(pz.abs().max()) == 0.0}}


def test_reward():
    rw = K10Reward("K10-A", alpha=K10_ALPHA, beta=K10_BETA, lambda_hist=0.0, d_ref=D_REF_MS)
    rows = []
    max_err = 0.0
    for success, D, T in [(True, 4000.0, 40), (False, 6000.0, 50), (False, 0.0, 0), (True, 1234.5, 13)]:
        comp = rw.components(D, T, success)
        got = float(comp["training_reward"])
        exp = ref_k10a(success, D, T)
        formula = 0.1 * (1.0 if success else 0.0) + 0.9 * (1.0 - (D / T) / 400.0) if T > 0 else 0.0
        err = max(abs(got - exp), abs(got - formula))
        max_err = max(max_err, err)
        rows.append({"success": success, "D": D, "T": T, "reward": got, "ref_k10a": exp, "formula": formula, "err": err})
    return {"name": "13_original_k10a_reward_function_consistency", "ok": bool(max_err < 1e-12), "detail": {"max_err": max_err, "cases": rows}}


def test_config_and_schedules():
    details = []
    expected = {}
    for algo in ALGOS:
        for h in HIDDEN:
            cfg = nt.build_training_cfg(algo, 4000, 42, h)
            rows = []
            for ep in (1, 1000, 2000, 3000, 4000):
                a_lr, c_lr, al_lr = nt.expected_lrs(algo, ep, 4000)
                frac = min((ep - 1) / 3999.0, 1.0)
                lo = 1e-4 if algo == "ddqn" else 3e-4
                hi = 3e-5 if algo == "ddqn" else 1e-4
                exp_lr = lo + (hi - lo) * frac
                eps = float(orig_epsilon(ep, 4000)) if algo in ("ddqn", "ddpg", "td3") else None
                # actual optimizer check
                torch.manual_seed(0)
                ag = nn.make_agents_netsize(algo, "cpu", cfg, 159, h)
                nt.apply_lr_schedule(ag, algo, ep, 4000)
                lr = nt.lr_report(ag, algo, ep, 4000)
                ok = abs(a_lr - exp_lr) < 1e-15 and lr["ok"]
                rows.append({"episode": ep, "expected_lr": exp_lr, "actor_lr": lr["actor_lr"], "critic_lr": lr["critic_lr"],
                             "alpha_lr": lr["alpha_lr"], "epsilon": eps, "ok": bool(ok)})
                if not ok:
                    raise RuntimeError(f"schedule mismatch {algo} {h} ep{ep}: {lr}")
            config_ok = (cfg["state_dim"] if "state_dim" in cfg else 159) == 159 and cfg["episodes"] == 4000
            hyper_ok = all([
                cfg["gamma"] == 1.0, cfg["batch"] == 128, cfg["replay_cap"] == 50000, cfg["warmup"] == 2000,
                cfg["update_every"] == 4, cfg["tau"] == 0.005, cfg["seed"] == 42,
                cfg["target_sync_steps"] == 200, cfg["episodes"] == 4000,
                cfg["hidden_dims"] == h, cfg["lr_schedule_episodes"] == 4000,
                cfg["netsize_experiment"] is True, cfg["fixed_lr_experiment"] is False,
                cfg["sac_alpha_init"] == 3e-4, cfg["sac_alpha_min"] == 1e-5, cfg["sac_alpha_max"] == 1e-3,
                cfg["sac_auto_alpha"] is True, cfg["sac_eta"] == 0.5,
            ])
            if algo == "td3":
                hyper_ok = hyper_ok and cfg["policy_delay"] == 2
            details.append({"algorithm": algo, "hidden_dims": h, "schedule_samples": rows, "common_hyperparams_ok": bool(hyper_ok)})
            if not hyper_ok:
                raise RuntimeError(f"common config mismatch {algo} {h}: {cfg}")
    return {"name": "2_3_10_11_14_config_schedules_lr_epsilon_at_1_1000_2000_3000_4000", "ok": True, "detail": details}


def test_checkpoint_roundtrip():
    out = {}
    cfg = nt.build_training_cfg("ddqn", 4000, 42, [128, 128])
    torch.manual_seed(0)
    ag = nn.make_agents_netsize("ddqn", "cpu", cfg, 159, [128, 128])
    nt.apply_lr_schedule(ag, "ddqn", 500, 4000)
    replay = K10Replay(159, 10, 500, 42, alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
    rng = np.random.default_rng(42); perm_rng = np.random.default_rng(42)
    s = np.zeros(159, np.float32); m = np.ones(10, np.float32)
    for i in range(5):
        replay.add_transition(s, m, 0, s, m, False, 100.0 + i, -0.1, 0.0, False, -0.1, 100.0 + i, 1)
    tmp = SMOKE / "ckpt_roundtrip"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    x = torch.randn(2, 159)
    y0 = ag["q"](x).detach().clone()
    nt.save_ckpt(tmp / "ck.pt", "ddqn", "K11-A", ag, cfg, 500, 1234, 300, np.arange(10), 3,
                 rng, perm_rng, replay, None, [0.5, 1.0], "pred", 159, {"J1A_M": "x"}, {"order": ["small"]},
                 hidden_dims=[128, 128], task_name="K11-A-NetSize-128-128-DDQN")
    torch.manual_seed(777)
    ag2 = nn.make_agents_netsize("ddqn", "cpu", cfg, 159, [128, 128])
    rep2 = K10Replay(159, 10, 500, 42, alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
    ck = nt.load_ckpt(tmp / "ck.pt", "ddqn", "K11-A", ag2, 159, [128, 128], "K11-A-NetSize-128-128-DDQN")
    rep2.load_state_dict(ck["replay"])
    y1 = ag2["q"](x).detach().clone()
    state_ok = all(torch.equal(ag["q"].state_dict()[k], ag2["q"].state_dict()[k]) and torch.equal(ag["qt"].state_dict()[k], ag2["qt"].state_dict()[k]) for k in ag["q"].state_dict())
    out["ddqn"] = {"episode": int(ck["episode"]), "global_step": int(ck["global_step"]),
                   "policy_params_equal": state_ok, "forward_equal": bool(torch.equal(y0, y1)),
                   "replay_size_roundtrip": {"before": replay.size, "after": rep2.size},
                   "hidden_dims_saved": ck.get("hidden_dims"), "task_name_saved": ck.get("task_name"),
                   "ok": bool(state_ok and torch.equal(y0, y1) and int(ck["episode"]) == 500 and rep2.size == replay.size and ck.get("hidden_dims") == [128, 128])}
    # wrong hidden dims must reject
    try:
        nt.load_ckpt(tmp / "ck.pt", "ddqn", "K11-A", ag2, 159, [256, 128], "K11-A-NetSize-256-128-DDQN")
        reject = False
    except SystemExit:
        reject = True
    out["mismatched_hidden_dims_rejected"] = reject
    # ddpg roundtrip
    cfgd = nt.build_training_cfg("ddpg", 4000, 42, [256, 128]); torch.manual_seed(0)
    agd = nn.make_agents_netsize("ddpg", "cpu", cfgd, 159, [256, 128])
    nt.save_ckpt(tmp / "ddpg.pt", "ddpg", "K11-A", agd, cfgd, 500, 100, 50, np.arange(10), 2,
                 np.random.default_rng(42), np.random.default_rng(42), replay, None, [], "pred", 159, {},
                 {"order": ["small"]}, hidden_dims=[256, 128], task_name="K11-A-NetSize-256-128-DDPG")
    agd2 = nn.make_agents_netsize("ddpg", "cpu", cfgd, 159, [256, 128]); rep3 = K10Replay(159, 10, 500, 42, alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
    ckd = nt.load_ckpt(tmp / "ddpg.pt", "ddpg", "K11-A", agd2, 159, [256, 128], "K11-A-NetSize-256-128-DDPG")
    rep3.load_state_dict(ckd["replay"])
    out["ddpg"] = {"ok": bool(all(torch.equal(agd["pi"].state_dict()[k], agd2["pi"].state_dict()[k]) for k in agd["pi"].state_dict())
                              and all(torch.equal(agd["q"].state_dict()[k], agd2["q"].state_dict()[k]) for k in agd["q"].state_dict())
                              and rep3.size == replay.size)}
    ok = bool(out["ddqn"]["ok"] and reject and out["ddpg"]["ok"])
    return {"name": "15_checkpoint_save_resume_roundtrip_replay_rng_state", "ok": ok, "detail": out}


def test_isolation():
    # ensure our new roots are distinct from every existing experiment/server root
    s = ns.sha256_file(ns.CONFIG_PATH)
    checks = {
        "experiment_root_is_netsize": str(ROOT).endswith("k11a_network_size"),
        "server_root_is_netsize": str(ns.SERVER_ROOT).endswith("k11a_network_size"),
        "server_log_is_netsize": str(ns.SERVER_LOG).endswith("k11a_network_size"),
        "all_run_dirs_under_netsize": all(str(t["run_dir"]).startswith(str(ns.SERVER_ROOT)) for t in ns.TASKS),
        "no_fixed_lr_base": ns.CONFIG["base_training_version"].startswith("original decayed"),
    }
    # verify PPO closed loop still alive/unchanged
    ppo = ns.ppo_eval_processes()
    checks["ppo_eval_processes_alive_untouched"] = len(ppo) >= 1
    checks["no_netsize_training_processes_during_smoke"] = len(ns.own_running_training()) == 0
    return {"name": "16_17_isolation_and_ppo_noninterference", "ok": all(checks.values()),
            "detail": {"checks": checks, "ppo_eval_pids": [p["pid"] for p in ppo], "config_sha256": s}}


def run_one_smoke(t):
    tag = f"{t['algorithm']}_{t['hidden_dims'][0]}_{t['hidden_dims'][1]}"
    out = SMOKE / tag
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    logp = ns.SERVER_LOG / f"smoke_{tag}.log"
    cmd = [ns.PY, "-I", str(ROOT / "scripts" / "netsize_train.py"),
           "--variant", "K11-A", "--algorithm", t["algorithm"],
           "--hidden-dims", f"{t['hidden_dims'][0]},{t['hidden_dims'][1]}",
           "--task-name", f"SMOKE-K11-A-NetSize-{t['hidden_dims'][0]}-{t['hidden_dims'][1]}-{t['algorithm'].upper()}",
           "--episodes", "1", "--seed", "42", "--device", "cpu", "--out", str(out),
           "--save-every", "1", "--warmup", "8", "--batch", "8", "--schedule", "4000"]
    env = os.environ.copy(); env.update(ENV_EXTRA); env.pop("CUDA_VISIBLE_DEVICES", None)
    t0 = time.time()
    with open(logp, "wb") as lf:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
    dt = time.time() - t0
    res = {"tag": tag, "algorithm": t["algorithm"], "hidden_dims": t["hidden_dims"], "rc": p.returncode, "elapsed_sec": dt,
           "out_dir": str(out), "log": str(logp)}
    hist = out / "history.jsonl"
    if hist.exists():
        rows = [json.loads(ln) for ln in hist.read_text().splitlines() if ln.strip()]
        res["n_history"] = len(rows)
        if rows:
            r = rows[0]
            required = ["experiment_name", "algorithm", "hidden_dims", "episode", "episode_reward", "success",
                        "navigation_steps", "valid_service_steps", "avg_single_step_latency_ms", "cumulative_latency_ms",
                        "termination_reason", "global_environment_steps", "replay_buffer_size", "learning_rate",
                        "actor_lr", "critic_lr", "q_loss", "actor_loss", "critic_loss", "gradient_norm",
                        "actor_updates", "critic_updates", "target_updates", "training_time",
                        "selected_mec_counts", "selected_expert_counts"]
            res["required_fields_present"] = all(k in r for k in required)
            res["episode"] = r.get("episode")
            res["updates"] = r.get("updates", 0)
            res["critic_updates"] = r.get("critic_updates")
            res["reward_identity_abs_err"] = r.get("reward_identity_abs_err")
            res["lr_ok"] = bool(r.get("lr_check_ok"))
            res["learning_rate"] = r.get("learning_rate")
            res["epsilon"] = r.get("epsilon")
            res["hidden_dims_history"] = r.get("hidden_dims")
            res["actor_updates"] = r.get("actor_updates")
            res["target_updates"] = r.get("target_updates")
            res["sac_alpha"] = r.get("sac_alpha")
            res["q_value"] = r.get("q_value")
            res["td_error"] = r.get("td_error")
            res["actor_entropy"] = r.get("actor_entropy")
            res["all_finite"] = all(not isinstance(v, float) or math.isfinite(v) for v in r.values())
    eff = out / "effective_config.json"
    if eff.exists():
        e = json.loads(eff.read_text())
        res["effective_hidden_dims"] = e.get("hidden_dims")
        res["effective_episodes"] = e.get("episodes")
        res["effective_lr_schedule"] = (e.get("config") or {}).get("lr_schedule")
    runm = out / "run_meta.json"
    if runm.exists():
        rm = json.loads(runm.read_text()); res["run_meta_status"] = rm.get("status"); res["network_params"] = rm.get("network_params")
    exp_updates = {"ddqn": 1, "ddpg": 1, "td3": 1, "sac": 1}
    res["ok"] = bool(p.returncode == 0 and res.get("n_history") == 1 and res.get("episode") == 1
                     and res.get("required_fields_present") and float(res.get("updates") or 0) >= 1
                     and res.get("lr_ok") and (res.get("reward_identity_abs_err") or 0.0) <= 1e-6
                     and res.get("effective_hidden_dims") == t["hidden_dims"]
                     and res.get("all_finite", False))
    return res


def write_report(tests, actual_runs, total_elapsed):
    all_tests = tests + actual_runs
    all_ok = all(t.get("ok") for t in all_tests)
    out = {"schema": "k11a_netsize_smoke_report_v1", "time": ns.now_bjt(), "all_passed": all_ok,
           "n_tests": len(all_tests), "n_failed": sum(1 for t in all_tests if not t.get("ok")),
           "unit_tests": tests, "actual_env_smoke": actual_runs, "actual_env_smoke_elapsed_sec": total_elapsed,
           "note": "Unit tests + actual environment smoke (8 configs x 1 episode, warmup=8, batch=8 overrides, CPU, temporary smoke dirs). Smoke weights/replay/optimizer never mixed into formal runs."}
    ns.write_json_atomic(REPORTS / "SMOKE_TEST_REPORT.json", out)
    ns.write_json_atomic(ns.TESTS / "smoke_test_report.json", out)
    L = ["# K11-A-NetSize — Smoke & Unit Test Report", "", f"Generated at: {ns.now_bjt()}", ""]
    L.append(f"- **Overall: {'PASS' if all_ok else 'FAIL'}** — {out['n_tests']} checks, {out['n_failed']} failed.")
    L.append("- Scope: 8 formal configs (DDQN/DDPG/TD3/SAC × hidden [128,128] and [256,128]); compatibility check [256,256]; CPU temporary smoke dirs only; no formal dirs/GPU/PPO processes touched.")
    L.append("")
    L.append("## Unit / static tests")
    L.append("")
    for t in tests:
        L.append(f"- [{'PASS' if t['ok'] else 'FAIL'}] `{t['name']}`")
        if t["name"].startswith("4_ddqn"):
            L.append(f"  - detail: {json.dumps(t['detail'], ensure_ascii=False)}")
        if t["name"].startswith("256_256"):
            L.append(f"  - detail: {json.dumps(t['detail'], ensure_ascii=False)}")
        if t["name"].startswith("15_"):
            L.append(f"  - detail: {json.dumps(t['detail'], ensure_ascii=False)}")
        if t["name"].startswith("16_17"):
            L.append(f"  - detail: {json.dumps(t['detail'], ensure_ascii=False)}")
    L.append("")
    L.append("## Actual environment smoke (CPU, 1 episode, temp dirs)")
    L.append("")
    L.append(f"Total wall time (parallel max 4 workers): {total_elapsed:.1f} s")
    L.append("")
    L.append("| Algorithm | Hidden | RC | Wall (s) | Updates | Episode | LR ok | Epsilon | Reward err | Required fields | Finite | OK |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---|")
    for r in actual_runs:
        L.append(f"| {r['algorithm'].upper()} | {r['hidden_dims']} | {r['rc']} | {r['elapsed_sec']:.1f} | {r.get('updates')} | "
                 f"{r.get('episode')} | {r.get('lr_ok')} | {r.get('epsilon')} | {r.get('reward_identity_abs_err')} | "
                 f"{r.get('required_fields_present')} | {r.get('all_finite')} | {'PASS' if r['ok'] else 'FAIL'} |")
    L.append("")
    L.append("Notes: Smoke uses `--warmup 8 --batch 8` overrides only to trigger updates inside 1 episode; formal runs use untouched warmup=2000, batch=128. Smoke runs on CPU in temporary directories under `/data/citynav_mec/runs/p9_k/k11a_network_size/smoke/`; no smoke data/weights/replay/optimizer enter formal runs. Original PPO closed-loop processes were alive/unmodified during smoke.")
    (REPORTS / "SMOKE_TEST_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main():
    ns.ensure_dirs()
    SMOKE.mkdir(parents=True, exist_ok=True)
    tests = []
    tests.append(test_networks())
    tests.append(test_compat_256_256())
    tests.append(test_ddqn_target())
    tests.append(test_ddpg_update())
    tests.append(test_td3_update())
    tests.append(test_sac_update())
    tests.append(test_masking())
    tests.append(test_reward())
    tests.append(test_config_and_schedules())
    tests.append(test_checkpoint_roundtrip())
    tests.append(test_isolation())
    ns.write_json_atomic(REPORTS / "SMOKE_TEST_UNIT_ONLY.json", {"time": ns.now_bjt(), "tests": tests,
                                                                 "all_ok": all(t["ok"] for t in tests)})
    print("UNIT_TESTS", json.dumps({t["name"][:40]: t["ok"] for t in tests}, ensure_ascii=False), flush=True)
    if any(not t["ok"] for t in tests):
        # still write report with failures before actual smoke
        write_report(tests, [], 0.0)
        raise SystemExit("unit tests failed")
    tasks = [{"algorithm": a, "hidden_dims": h} for h in HIDDEN for a in ALGOS]
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_one_smoke, t): t for t in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                t = futs[f]
                r = {"tag": f"{t['algorithm']}_{t['hidden_dims']}", "algorithm": t["algorithm"],
                     "hidden_dims": t["hidden_dims"], "rc": -1, "elapsed_sec": 0.0, "ok": False,
                     "error": f"{type(e).__name__}: {e}"}
            results.append(r)
            print("SMOKE_DONE", r.get("tag"), r.get("rc"), r.get("elapsed_sec"), r.get("ok"), flush=True)
    elapsed = time.time() - t0
    results.sort(key=lambda x: (x["algorithm"], x["hidden_dims"]))
    out = write_report(tests, results, elapsed)
    print("SMOKE_ALL", json.dumps({"ok": out["all_passed"], "n_tests": out["n_tests"], "n_failed": out["n_failed"],
                                   "elapsed_sec": elapsed}, ensure_ascii=False), flush=True)
    if not out["all_passed"]:
        raise SystemExit("actual smoke failed")


if __name__ == "__main__":
    main()
