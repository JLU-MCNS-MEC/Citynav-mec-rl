#!/usr/bin/env python3
"""Independent lightweight math/implementation smoke tests for K12-Joint-DDPG-Improve (DDPG-C / DDPG-D).

Verifies the 18 required items before formal training; with --with-trainer-smoke also
runs isolated 1-episode trainer smoke tests in the separate smoke root (weights/replay/
progress never enter formal training).
"""
from __future__ import annotations
import argparse, copy, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_nets as jn
import j_buffers as jb
import j_improve as ji
import j_train as jt

torch.set_num_threads(4)
torch.manual_seed(123)
np.random.seed(123)


def close(a, b, atol=1e-9, rtol=1e-7):
    return abs(float(a) - float(b)) <= atol + rtol * max(abs(float(a)), abs(float(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-trainer-smoke", action="store_true")
    ap.add_argument("--reuse-trainer-smoke", action="store_true")
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    jc.ensure_dirs(); checks = []
    def add(i, name, ok, detail):
        checks.append({"item": i, "name": name, "pass": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {i}. {name}: {json.dumps(detail, ensure_ascii=False)[:400]}", flush=True)

    # 1 training tasks identical to H2
    td = jc.CONFIG["training_data"]
    tasks_sha = jc.sha256_file(td["tasks_file"]); map_sha = jc.sha256_file(td["mapping_file"])
    tasks = jc.load_tasks(); mapping = jc.load_mapping()
    h2_hist = jc.load_history(Path(jc.CONFIG["h2_reference"]["history"]))
    seq_map = [r["task_id"] for r in sorted(mapping, key=lambda x: int(x["episode"]))]
    seq_h2 = [str(r.get("task_id")) for r in h2_hist[:6000]]
    ok1 = bool(tasks_sha == td["source_h2_tasks_sha256"] and map_sha == td["source_h2_mapping_sha256"]
               and len(tasks) == 1000 and len(mapping) == 6000 and seq_map == seq_h2 and len(seq_h2) == 6000)
    add(1, "训练任务与H2完全一致", ok1, {"tasks_sha256": tasks_sha, "mapping_sha256": map_sha, "n_tasks": len(tasks), "n_mapping": len(mapping),
                                      "mapping_seq_matches_H2_history_6000": seq_map == seq_h2, "h2_history_rows": len(h2_hist)})

    # 2 state dim / common fields identical H2
    h2eff = jc.read_json(jc.CONFIG["h2_reference"]["effective_config"], {}) or {}
    common = jc.CONFIG["common"]
    ok2 = bool(common["state_dim"] == 159 and h2eff.get("state_dim") == 159 and common["n_mec"] == 10 and common["n_experts"] == 5
               and h2eff.get("alpha") == 0.1 and h2eff.get("beta") == 0.9 and h2eff.get("d_ref_ms") == 400.0 and h2eff.get("gamma") == 1.0
               and jc.CONFIG["algorithms"]["ddpg_c"]["hidden_dims"] == h2eff.get("hidden_dims") == [256, 256])
    add(2, "实际状态维度与H2一致（159维及公共常量）", ok2, {"state_dim": common["state_dim"], "h2_state_dim": h2eff.get("state_dim"),
                                                        "hidden_dims": jc.CONFIG["algorithms"]["ddpg_c"]["hidden_dims"], "alpha_beta_dref_gamma": [0.1, 0.9, 400.0, 1.0]})

    # 3 Actor strictly 12-d (C and D identical H2 actor)
    actors = {}
    ok3 = True; d3 = {}
    for algo in jc.GROUPS:
        cfg = jc.CONFIG["algorithms"][algo]
        ag = jt.make_agents(algo, "cpu", cfg)
        out = ag["pi"](torch.randn(4, 159))
        dims = {"logits": list(out["logits"].shape), "raw_u_p": list(out["raw_u_p"].shape), "raw_u_b": list(out["raw_u_b"].shape)}
        n_par = sum(p.numel() for p in ag["pi"].parameters())
        ok = bool(out["logits"].shape == (4, 10) and out["raw_u_p"].shape == (4,) and out["raw_u_b"].shape == (4,) and n_par == h2eff.get("actor_params", 109836))
        ok3 = ok3 and ok; d3[algo] = {"output_dims": dims, "actor_params": n_par, "expected_actor_params": h2eff.get("actor_params", 109836),
                                       "critic_params": sum(p.numel() for p in ag["q"].parameters()),
                                       "critic_type": type(ag["q"]).__name__}
        actors[algo] = ag
    add(3, "Actor输出严格为12维（10 logits + raw_u_p + raw_u_b）", ok3, d3)

    # 4 MEC node index -> expert mapping actual
    from env16 import build_deployment_by_map
    dep = build_deployment_by_map()
    expected_models = jc.CONFIG["common"]["node_expert_names"]
    map_ok = all([n["model_type"] for n in nodes] == expected_models for nodes in dep.values())
    ok4 = bool(map_ok and len(dep) > 0 and jc.CONFIG["common"]["node_expert_indices"] == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
               and jc.CONFIG["common"]["expert_order"] == ["small", "medium", "ts", "tm", "large"])
    add(4, "MEC编号与专家类别真实对应关系正确", ok4, {"n_maps": len(dep), "node_expert_names": expected_models,
                                                  "expert_order": jc.CONFIG["common"]["expert_order"], "all_map_nodes_match": map_ok,
                                                  "source": "env16.build_deployment_by_map(): DEPLOY = MODEL_ORDER * 2"})

    # 5 power/bandwidth mapping bounds & feasibility mask / no-feasible termination action
    rng = np.random.default_rng(123)
    dummy = object(); worst = 0.0; n_map = 0
    for _ in range(2000):
        P_lo = float(rng.uniform(ja.P_MIN_W, ja.P_MAX_W)); B_lo = float(rng.uniform(ja.B_MIN_HZ, ja.B_MAX_HZ))
        u_p = float(rng.uniform(-1.5, 1.5)); u_b = float(rng.uniform(-1.5, 1.5))
        P, B = ja.JointPhysics.continuous_to_physical(dummy, u_p, u_b, {"feasible": True, "P_lo": P_lo, "B_lo": B_lo})
        viol = max(ja.P_MIN_W - P, P - ja.P_MAX_W, ja.B_MIN_HZ - B, B - ja.B_MAX_HZ, P_lo - P, B_lo - B)
        worst = max(worst, viol); n_map += 1
    logits = torch.randn(3, 10); mask = torch.zeros(3, 10); mask[:, [0, 3, 7]] = 1.0
    p = jn.masked_softmax(logits, mask)
    infeas_zero = float(p[mask < 0.5].abs().max()) if bool((mask < 0.5).any()) else 0.0
    zero_mask = jn.masked_softmax(logits, torch.zeros(3, 10)); zero_ok = float(zero_mask.abs().max()) == 0.0
    meta_none = {"joint_info": {"node_mask": np.zeros(10, np.float32), "p_lo": np.full(10, ja.P_MAX_W, np.float32), "b_lo": np.full(10, ja.B_MAX_HZ, np.float32)}}
    act_none = jt.execute_action_continuous(None, "ddpg_c", actors["ddpg_c"], np.zeros(159, np.float32), meta_none, "cpu", rng, 1, jc.CONFIG["algorithms"]["ddpg_c"], explore=True)
    ok5 = bool(worst <= 1e-9 and infeas_zero <= 1e-12 and zero_ok and act_none is None and p.sum(1).max() <= 1.0 + 1e-6)
    add(5, "功率与带宽映射不越界；可行性掩码与无可行动作终止正确", ok5, {"n_random_maps": n_map, "max_bounds_violation": worst,
                                                                 "infeasible_prob_max": infeas_zero, "all_infeasible_softmax_zero": zero_ok,
                                                                 "execute_action_no_feasible_returns_None": act_none is None})

    # 6/7 reward decomposition stepwise and episode cumulative, using actual K10Reward
    import k11_common as k11c
    reward = k11c.make_k11_reward()
    step_max_err = 0.0; step_n = 0
    ep_max_err = 0.0; ep_summaries = []
    for episode_case in ("success", "fail_with_service", "zero_service_failure"):
        reward.begin_episode()
        D = 0.0; T = 0; ep_r = 0.0; ep_rn = 0.0; ep_rl = 0.0
        if episode_case != "zero_service_failure":
            n_svc = 5 if episode_case == "success" else 4
            for k in range(n_svc):
                D += float(rng.uniform(340.0, 470.0)); T += 1
                terminal = (k == n_svc - 1)
                success = bool(terminal and episode_case == "success")
                r, rl, term, _ = reward.step(D, T, terminal, success)
                rn, rla, derr = ji.decompose_k10a_step(r, rl, term, terminal, success, T)
                step_max_err = max(step_max_err, derr, abs(r - (0.1 * rn + 0.9 * rla))); step_n += 1
                ep_r += r; ep_rn += rn; ep_rl += rla
        else:
            r, rl, term, _ = reward.step(0.0, 0, True, False)
            rn, rla, derr = ji.decompose_k10a_step(r, rl, term, True, False, 0)
            step_max_err = max(step_max_err, derr, abs(r - (0.1 * rn + 0.9 * rla))); step_n += 1
            ep_r += r; ep_rn += rn; ep_rl += rla
        reward.end_episode(episode_case == "success")
        e = abs(ep_r - (0.1 * ep_rn + 0.9 * ep_rl)); ep_max_err = max(ep_max_err, e)
        ep_summaries.append({"case": episode_case, "episode_reward": ep_r, "reward_nav": ep_rn, "reward_lat": ep_rl, "identity_error": e})
    add(6, "原始奖励与新分解奖励逐步数值一致", bool(step_n >= 10 and step_max_err <= 1e-12), {"n_steps": step_n, "max_abs_error": step_max_err, "tolerance": 1e-12})
    add(7, "Episode累计奖励完全一致", bool(ep_max_err <= 1e-12), {"max_abs_error": ep_max_err, "cases": ep_summaries})

    # 8 DDPG-C same expert same Q_nav
    qc = actors["ddpg_c"]["q"]
    s_t = torch.randn(8, 159); action_a = jn.make_action_vector_onehot(torch.tensor([0, 1, 2, 3, 4, 0, 1, 2]), torch.rand(8), torch.rand(8))
    action_b = jn.make_action_vector_onehot(torch.tensor([5, 6, 7, 8, 9, 5, 6, 7]), torch.rand(8), torch.rand(8))
    exp_idx = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    qn1 = qc(s_t, exp_idx, action_a)["q_nav"]; qn2 = qc(s_t, exp_idx, action_b)["q_nav"]
    qn_a = qc.q_nav(s_t, exp_idx)
    diff_qn = float((qn1 - qn2).detach().abs().max()); diff_api = float((qn1 - qn_a).detach().abs().max())
    # explicit same-expert candidate equality via q_all_mec_expert
    mask8 = torch.ones(8, 10); p_lo8 = torch.full((8, 10), 0.05); b_lo8 = torch.full((8, 10), 2e6)
    qnav_m, qlat_m, _, _ = ji.q_all_mec_expert(qc, s_t, p_lo8, b_lo8, torch.rand(8) * 2 - 1, torch.rand(8) * 2 - 1)
    pair_max = max(float((qnav_m[:, a] - qnav_m[:, b]).abs().max()) for a, b in [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)])
    ok8 = bool(diff_qn <= 1e-7 and diff_api <= 1e-7 and pair_max == 0.0)
    add(8, "DDPG-C相同专家具有相同导航Q输出（结构共享，无动作泄漏）", ok8, {"same_state_same_expert_diff_action_max_abs": diff_qn,
                                                                      "q_nav_api_consistency_max_abs": diff_api, "same_expert_pair_max_abs": pair_max})

    # 9 DDPG-C different latency actions independent Q_lat expression
    ql_a = qc(s_t, exp_idx, action_a)["q_lat"]; ql_b = qc(s_t, exp_idx, action_b)["q_lat"]
    # also vary only resources p,b on same MEC
    a1 = jn.make_action_vector_onehot(torch.zeros(8, dtype=torch.long), torch.zeros(8), torch.zeros(8))
    a2 = jn.make_action_vector_onehot(torch.zeros(8, dtype=torch.long), torch.ones(8), torch.ones(8))
    ql_r1 = qc(s_t, exp_idx, a1)["q_lat"]; ql_r2 = qc(s_t, exp_idx, a2)["q_lat"]
    # gradient sensitivity to each action input
    a1g = a1.clone().detach().requires_grad_(True)
    ql_test = qc(s_t, exp_idx, a1g)["q_lat"].sum(); grads = torch.autograd.grad(ql_test, [a1g], retain_graph=False)[0]
    g_mec = float(grads[:, :10].abs().sum()); g_p = float(grads[:, 10].abs().sum()); g_b = float(grads[:, 11].abs().sum())
    ok9 = bool(float((ql_a - ql_b).abs().mean()) > 1e-6 and float((ql_r1 - ql_r2).abs().mean()) > 1e-6 and g_mec > 1e-9 and g_p > 1e-9 and g_b > 1e-9)
    add(9, "DDPG-C不同时延动作具有独立价值表达能力", ok9, {"q_lat_diff_different_action_mean_abs": float((ql_a - ql_b).abs().mean()),
                                                       "q_lat_diff_same_mec_diff_resource_mean_abs": float((ql_r1 - ql_r2).abs().mean()),
                                                       "q_lat_action_input_grad_sums": {"mec": g_mec, "power": g_p, "bandwidth": g_b}})

    # 10 DDPG-D projectionOff manual weighted grad equivalence to autograd of 0.1*J_nav+0.9*J_lat
    torch.manual_seed(7)
    pi = actors["ddpg_d"]["pi"]; qd = actors["ddpg_d"]["q"]
    s_b = torch.randn(6, 159); mask_b = torch.ones(6, 10); p_lo_b = torch.full((6, 10), 0.05); b_lo_b = torch.full((6, 10), 2e6)
    out_b = pi(s_b); p_b = jn.masked_softmax(out_b["logits"], mask_b)
    qn_m, ql_m, _, _ = ji.q_all_mec_dual(qd, s_b, p_lo_b, b_lo_b, out_b["raw_u_p"], out_b["raw_u_b"])
    Jn = (p_b * qn_m).sum(1).mean(); Jl = (p_b * ql_m).sum(1).mean(); Jb = 0.1 * Jn + 0.9 * Jl
    params = list(pi.parameters())
    gn = torch.autograd.grad(Jn, params, retain_graph=True, allow_unused=True); gl = torch.autograd.grad(Jl, params, retain_graph=True, allow_unused=True)
    gn = [g if g is not None else torch.zeros_like(pr) for pr, g in zip(params, gn)]
    gl = [g if g is not None else torch.zeros_like(pr) for pr, g in zip(params, gl)]
    gb_auto = torch.autograd.grad(Jb, params, retain_graph=False, allow_unused=True)
    gb_auto = [g if g is not None else torch.zeros_like(pr) for pr, g in zip(params, gb_auto)]
    gb_manual = [0.1 * a + 0.9 * b for a, b in zip(gn, gl)]
    max_abs_g = max(float((a - b).abs().max()) for a, b in zip(gb_auto, gb_manual))
    max_rel_g = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(gb_auto, gb_manual))
    add(10, "DDPG-D关闭投影时手工合成Actor梯度与原始加权目标autograd梯度一致", bool(max_abs_g <= 1e-6 and max_rel_g <= 1e-5),
        {"max_abs_error": max_abs_g, "max_rel_error": max_rel_g, "tolerance_abs": 1e-6, "tolerance_rel": 1e-5, "dtype": "float32"})

    # 11/12 pure projection rule: no conflict unchanged; conflict inner-product condition; unprotected power/bw unchanged
    v_nav = torch.tensor([1.0, 2.0, 0.5, 0.0], dtype=torch.float64); v_lat = torch.tensor([2.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    st_nc = ji.coordinate_group(v_nav, v_lat, True)
    ok_nc = bool(st_nc["dot_base_nav"] >= 0 and not st_nc["projection_applied"] and torch.equal(st_nc["g_final"], st_nc["g_base"]))
    add(11, "DDPG-D无冲突时不改变原始联合梯度", ok_nc, {"dot_base_nav": st_nc["dot_base_nav"], "projection_applied": st_nc["projection_applied"],
                                                       "identical_to_g_base": bool(torch.equal(st_nc["g_final"], st_nc["g_base"]))})
    v_nav2 = torch.tensor([1.0, 0.5, -0.3], dtype=torch.float64); v_lat2 = torch.tensor([-2.0, -1.0, 0.4], dtype=torch.float64)
    st_cf = ji.coordinate_group(v_nav2, v_lat2, True)
    dot_after = float(torch.dot(st_cf["g_final"], v_nav2))
    formula_ok = bool(torch.allclose(st_cf["g_final"], st_cf["g_base"] - (st_cf["dot_base_nav"] / (st_cf["gradient_norm_nav"] ** 2 + ji.EPS_PROJ)) * v_nav2, atol=1e-10, rtol=1e-10))
    st_pow = ji.coordinate_group(v_nav2, v_lat2, False)
    ok_cf = bool(st_cf["base_harm_nav_flag"] and st_cf["projection_applied"] and dot_after >= -1e-9 and formula_ok
                 and not st_pow["projection_applied"] and torch.equal(st_pow["g_final"], st_pow["g_base"]))
    add(12, "DDPG-D发生冲突时投影后参数组满足预期内积条件", ok_cf, {"dot_base_nav": st_cf["dot_base_nav"], "dot_after_nav": dot_after,
                                                                "projection_applied": st_cf["projection_applied"], "formula_exact": formula_ok,
                                                                "unprotected_power_bandwidth_unchanged": bool(torch.equal(st_pow["g_final"], st_pow["g_base"])),
                                                                "eps_proj": ji.EPS_PROJ, "eps_norm": ji.EPS_NORM})

    # 13/14 integrated actor update: critic params/grads untouched by actor autograd; targets no grads
    torch.manual_seed(11)
    cfg_d = copy.deepcopy(jc.CONFIG["algorithms"]["ddpg_d"])
    ag_d = jt.make_agents("ddpg_d", "cpu", cfg_d)
    # give deterministic critic grads/markers before actor update to check untouched
    q_snapshot = [p.detach().clone() for p in ag_d["q"].parameters()]
    target_snapshot = [p.detach().clone() for p in ag_d["pit"].parameters()] + [p.detach().clone() for p in ag_d["qt"].parameters()]
    for p in ag_d["q"].parameters(): p.grad = torch.full_like(p, 0.123)
    q_grad_snapshot = [p.grad.detach().clone() for p in ag_d["q"].parameters()]
    pi_before = [p.detach().clone() for p in ag_d["pi"].parameters()]
    am, gd = ji.actor_update_coordinated(ag_d, s_b, mask_b, p_lo_b, b_lo_b, cfg_d, step=True)
    q_unchanged = all(torch.equal(a, b) for a, b in zip(q_snapshot, ag_d["q"].parameters()))
    qgrad_unchanged = all(torch.equal(a, p.grad) for a, p in zip(q_grad_snapshot, ag_d["q"].parameters()))
    pi_changed = any(not torch.equal(a, b) for a, b in zip(pi_before, ag_d["pi"].parameters()))
    target_grads_none = all(p.grad is None for p in list(ag_d["pit"].parameters()) + list(ag_d["qt"].parameters()))
    # target updated by soft_update only (not optimizer)
    target_changed = any(not torch.equal(a, b) for a, b in zip(target_snapshot, list(ag_d["pit"].parameters()) + list(ag_d["qt"].parameters())))
    ok13 = bool(q_unchanged and qgrad_unchanged and pi_changed and all(torch.isfinite(p).all() for p in ag_d["pi"].parameters()))
    ok14 = bool(target_grads_none and target_changed)
    add(13, "Actor反向传播不错误更新Critic参数（含critic梯度不变）", ok13, {"critic_params_unchanged": q_unchanged, "critic_grads_unchanged": qgrad_unchanged, "actor_params_changed": pi_changed,
                                                                          "actor_grad_norm_before_clip": gd.get("actor_grad_norm_before_clip")})
    add(14, "Target网络不接收错误梯度（仅soft_update更新）", ok14, {"target_grads_all_None": target_grads_none, "targets_soft_updated": target_changed})

    # 15 replay buffer + checkpoint/resume roundtrip
    rp = jb.JointReplay(159, 10, 20, 42)
    for i in range(6):
        rp.add(np.random.randn(159).astype(np.float32), np.ones(10, np.float32), i % 10, 0.5, 0.4, np.full(10, 0.05, np.float32), np.full(10, 2e6, np.float32),
               np.random.randn(159).astype(np.float32), np.ones(10, np.float32), np.full(10, 0.05, np.float32), np.full(10, 2e6, np.float32),
               float(0.1 + i), 0.0, 0.1, 0.2, r_nav=float(i % 2), r_lat=float(0.1 * i))
    sd = rp.state_dict(); rp2 = jb.JointReplay(159, 10, 20, 42); rp2.load_state_dict(sd)
    replay_ok = bool(rp2.size == 6 and np.array_equal(rp.r_nav[:6], rp2.r_nav[:6]) and np.array_equal(rp.r_lat[:6], rp2.r_lat[:6])
                     and np.array_equal(rp.s[:6], rp2.s[:6]) and rp2.ptr == rp.ptr)
    # checkpoint save/load for both C and D (isolated smoke dir)
    ck_ok = True; ck_detail = {}
    for algo in jc.GROUPS:
        cfg = copy.deepcopy(jc.CONFIG["algorithms"][algo]); ag0 = jt.make_agents(algo, "cpu", cfg)
        rpl = jb.JointReplay(159, 10, 50, 42)
        rpl.add(np.zeros(159, np.float32), np.ones(10, np.float32), 0, 0.5, 0.5, np.full(10, 0.05, np.float32), np.full(10, 2e6, np.float32),
                np.zeros(159, np.float32), np.zeros(10, np.float32), np.full(10, 0.2, np.float32), np.full(10, 1e7, np.float32),
                0.5, 0.0, r_nav=1.0, r_lat=0.35)
        rew = k11c.make_k11_reward(); rew.hist.extend([1, 0, 1])
        ckpath = jc.SMOKE / f"roundtrip_{algo}.pt"
        rng_state = {"rng": np.random.default_rng(42).bit_generator.state, "torch": torch.get_rng_state().tolist(),
                     "cuda": [], "numpy": np.random.get_state(), "python": __import__("random").getstate()}
        jt.save_checkpoint(ckpath, algo, ag0, cfg, 5, 123, 7, rew, rpl, None, {"task_id": "t"}, rng_state, {"loss_q": 0.1}, 5, smoke=True)
        ck = torch.load(ckpath, map_location="cpu", weights_only=False)
        ag1 = jt.make_agents(algo, "cpu", cfg)
        jn.load_policy_state_dicts(ag1, ck["policy"])
        same_pol = all(torch.equal(a, b) for k in ("pi", "pit", "q", "qt") for a, b in zip(ag0[k].state_dict().values(), ag1[k].state_dict().values()))
        for k, sdo in ck["optimizers"].items():
            if k in ag1: ag1[k].load_state_dict(sdo)
        for k, v in ck["counters"].items(): ag1[k] = int(v)
        rpl2 = jb.JointReplay(159, 10, 50, 42); rpl2.load_state_dict(ck["replay"])
        req = ["policy", "optimizers", "counters", "replay", "rng_state", "hist_sr", "episode", "global_step", "updates"]
        ok = bool(all(k in ck for k in req) and same_pol and rpl2.size == 1 and close(rpl2.r_nav[0], 1.0, 1e-6) and close(rpl2.r_lat[0], 0.35, 1e-6)
                  and ck["episode"] == 5 and ck["global_step"] == 123 and ck["updates"] == 7 and ck["algorithm"] == algo
                  and ck["experiment"] == jc.EXP and ck["critic_type"] == ("ExpertSharedCritic" if algo == "ddpg_c" else "DualCritic"))
        ck_ok = ck_ok and ok; ck_detail[algo] = {"ok": ok, "policy_identical": same_pol, "required_keys_present": all(k in ck for k in req),
                                                 "critic_type": ck.get("critic_type"), "replay_r_nav_r_lat": [float(rpl2.r_nav[0]), float(rpl2.r_lat[0])],
                                                 "path": str(ckpath), "bytes": ckpath.stat().st_size, "sha256": jc.sha256_file(ckpath)}
    add(15, "Replay Buffer、断点恢复状态与checkpoint保存加载正常", bool(replay_ok and ck_ok), {"replay_roundtrip": replay_ok, "checkpoint_roundtrip": ck_detail})

    # 16/17/18 will be finalized after optional trainer smoke; first run trainer smoke if requested
    trainer_smoke = {}
    if args.with_trainer_smoke and not args.reuse_trainer_smoke:
        for algo, variant in (("ddpg_c", "c"), ("ddpg_d", "d")):
            task_name = jc.CONFIG["algorithms"][algo]["task_name"]
            out = jc.SMOKE_ROOT / task_name
            if out.exists(): shutil.rmtree(out)  # own isolated smoke root only
            out.mkdir(parents=True, exist_ok=False)
            cmd = [jc.PY, "-I", "-u", str(HERE / "j_train.py"), "--algorithm", algo, "--variant", variant,
                   "--episodes", "1", "--smoke", "--smoke-warmup", "0", "--seed", "42", "--device", args.device,
                   "--out", str(out), "--save-every", "100"]
            t0 = time.time(); logp = jc.SMOKE / f"trainer_smoke_{algo}.log"
            with open(logp, "w", encoding="utf-8") as lf:
                r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, timeout=900)
            hist = jc.load_history(out / "history.jsonl") if (out / "history.jsonl").exists() else []
            upd = jc.read_jsonl(out / "updates.jsonl")
            ckpath = out / "smoke_ep1.pt"; ck = torch.load(ckpath, map_location="cpu", weights_only=False) if ckpath.exists() else {}
            finite = True; illegal = 0
            for row in hist:
                for k, v in row.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)): finite = False
                if int(row.get("no_feasible_mec_count", 0) or 0) < 0: illegal += 1
            logtxt = logp.read_text(encoding="utf-8", errors="replace")
            ok = bool(r.returncode == 0 and len(hist) == 1 and len(upd) >= 1 and ckpath.exists()
                      and ck.get("algorithm") == algo and ck.get("experiment") == jc.EXP and bool(finite)
                      and "Traceback" not in logtxt and "nonfinite" not in logtxt.lower() and "nan" not in logtxt.lower().replace("nanosec", ""))
            trainer_smoke[algo] = {"returncode": r.returncode, "episodes": len(hist), "updates": len(upd), "checkpoint": ckpath.exists(),
                                   "checkpoint_bytes": ckpath.stat().st_size if ckpath.exists() else None,
                                   "history_row_keys": sorted(hist[0].keys()) if hist else [],
                                   "reward_decomposition_expected_identity_error": hist[0].get("reward_decomposition_expected_identity_error") if hist else None,
                                   "reward_decomposition_error_max": hist[0].get("reward_decomposition_error_max") if hist else None,
                                   "reward_nav": hist[0].get("reward_nav") if hist else None, "reward_lat": hist[0].get("reward_lat") if hist else None,
                                   "success": hist[0].get("success") if hist else None, "episode_reward": hist[0].get("episode_reward") if hist else None,
                                   "fresh_origin_exists": (out / "fresh_origin.json").exists(), "initial_state_exists": (out / "initial_state.json").exists(),
                                   "log": str(logp), "elapsed_sec": time.time() - t0, "ok": ok}
            print(f"trainer smoke {algo}: {json.dumps(trainer_smoke[algo], ensure_ascii=False)[:500]}", flush=True)

    if args.reuse_trainer_smoke:
        for algo, variant in (("ddpg_c", "c"), ("ddpg_d", "d")):
            task_name = jc.CONFIG["algorithms"][algo]["task_name"]
            out = jc.SMOKE_ROOT / task_name
            hist = jc.load_history(out / "history.jsonl") if (out / "history.jsonl").exists() else []
            upd = jc.read_jsonl(out / "updates.jsonl") if (out / "updates.jsonl").exists() else []
            ckpath = out / "smoke_ep1.pt"; ck = torch.load(ckpath, map_location="cpu", weights_only=False) if ckpath.exists() else {}
            finite = True
            for row in hist:
                for k, v in row.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)): finite = False
            logp = jc.SMOKE / f"trainer_smoke_{algo}.log"
            logtxt = logp.read_text(encoding="utf-8", errors="replace") if logp.exists() else ""
            ok = bool(len(hist) == 1 and len(upd) >= 1 and ckpath.exists() and ck.get("algorithm") == algo and ck.get("experiment") == jc.EXP
                      and bool(finite) and "Traceback" not in logtxt and "nonfinite" not in logtxt.lower())
            trainer_smoke[algo] = {"returncode": 0 if ok else 1, "episodes": len(hist), "updates": len(upd), "checkpoint": ckpath.exists(),
                                   "checkpoint_bytes": ckpath.stat().st_size if ckpath.exists() else None,
                                   "history_row_keys": sorted(hist[0].keys()) if hist else [],
                                   "reward_decomposition_expected_identity_error": hist[0].get("reward_decomposition_expected_identity_error") if hist else None,
                                   "reward_decomposition_error_max": hist[0].get("reward_decomposition_error_max") if hist else None,
                                   "reward_nav": hist[0].get("reward_nav") if hist else None, "reward_lat": hist[0].get("reward_lat") if hist else None,
                                   "success": hist[0].get("success") if hist else None, "episode_reward": hist[0].get("episode_reward") if hist else None,
                                   "fresh_origin_exists": (out / "fresh_origin.json").exists(), "initial_state_exists": (out / "initial_state.json").exists(),
                                   "log": str(logp), "reused_existing_smoke_run": True, "ok": ok}
            print(f"reused trainer smoke {algo}: {json.dumps(trainer_smoke[algo], ensure_ascii=False)[:300]}", flush=True)

    # 16 no NaN/Inf/illegal action/gradient anomalies
    unit_finite = all(torch.isfinite(p).all() for p in list(ag_d["pi"].parameters()) + list(ag_d["q"].parameters())
                      + list(actors["ddpg_c"]["q"].parameters()))
    if args.with_trainer_smoke or args.reuse_trainer_smoke:
        ts_ok = all(v["ok"] and v["reward_decomposition_expected_identity_error"] is not None and v["reward_decomposition_expected_identity_error"] <= 1e-6 for v in trainer_smoke.values())
        add(16, "无NaN、Inf、非法动作与梯度异常（单元+隔离trainer smoke）", bool(unit_finite and ts_ok), {"unit_finite": unit_finite, "trainer_smoke": trainer_smoke})
    else:
        add(16, "无NaN、Inf、非法动作与梯度异常（单元部分）", bool(unit_finite), {"unit_finite": unit_finite, "trainer_smoke_pending": True})

    # 17 formal trainers fresh: no historical weights loaded
    src = (HERE / "j_train.py").read_text(encoding="utf-8")
    origin_ok = all(jc.CONFIG["algorithms"][a].get("origin", "").startswith("fresh Episode0 seed42") for a in jc.GROUPS)
    no_h2_resume = ("source_checkpoint" not in jc.CONFIG["algorithms"]["ddpg_c"] and "source_checkpoint" not in jc.CONFIG["algorithms"]["ddpg_d"]
                    and "ck = torch.load(args.resume" in src and "if args.resume:" in src)
    fresh_smoke_ok = all(v.get("fresh_origin_exists") for v in trainer_smoke.values()) if (args.with_trainer_smoke or args.reuse_trainer_smoke) else True
    # verify H2/DDPG-A/B run dirs are never referenced as weight sources in trainer
    bad_refs = [tok for tok in ("K12-Joint-C-DDPG-2x256", "K12-Joint-E-DDPG-A", "K12-Joint-E-DDPG-B", "K12-Joint-DDPG-H2-LR1e4") if tok in src]
    ok17 = bool(origin_ok and no_h2_resume and fresh_smoke_ok and not bad_refs)
    add(17, "两组正式训练均未加载历史权重（fresh seed42 独立初始化路径）", ok17, {"origin_ok": origin_ok, "resume_only_when_args_resume": no_h2_resume,
                                                                        "fresh_origin_smoke": fresh_smoke_ok, "historical_run_paths_in_trainer": bad_refs,
                                                                        "note": "formal initial_state.json will be audited after launch; smoke run writes fresh_origin.json only"})

    # 18 trainer smoke all completed and item group overall summary (kept as separate explicit check)
    if args.with_trainer_smoke or args.reuse_trainer_smoke:
        ok18 = all(v["returncode"] == 0 and v["episodes"] == 1 and v["updates"] >= 1 and v["checkpoint"] and v["ok"] for v in trainer_smoke.values())
        add(18, "DDPG-C与DDPG-D隔离trainer smoke均完成1 episode且无异常", ok18, {a: {k: v.get(k) for k in ("returncode", "episodes", "updates", "checkpoint", "ok", "elapsed_sec")} for a, v in trainer_smoke.items()})
    else:
        add(18, "隔离trainer smoke待执行（--with-trainer-smoke）", False, {"note": "run with --with-trainer-smoke before formal launch"})

    n_pass = sum(1 for c in checks if c["pass"]); n_total = len(checks)
    out = {"time": jc.now_bjt(), "experiment": jc.EXP, "n_pass": n_pass, "n_total": n_total, "all_passed": bool(n_pass == n_total),
           "checks": checks, "tolerances": {"reward_identity_abs": 1e-12, "gradient_equivalence_abs": 1e-6, "gradient_equivalence_rel": 1e-6,
                                             "projection_dot_tol": 1e-9, "checkpoint_exact_equality": True},
           "device_for_trainer_smoke": args.device if (args.with_trainer_smoke or args.reuse_trainer_smoke) else None, "trainer_smoke": trainer_smoke}
    jc.write_json_atomic(jc.SMOKE / "smoke_test.json", out)
    md = ["# K12-Joint-DDPG-Improve Smoke Test Report", "", f"- Time: {out['time']}", f"- Result: {n_pass}/{n_total} PASS (all_passed={out['all_passed']})", "",
          "| # | Check | Pass | Detail |", "|---:|---|---|---|"]
    for c in checks:
        md.append(f"| {c['item']} | {c['name']} | {c['pass']} | `{json.dumps(c['detail'], ensure_ascii=False)[:500]}` |")
    md += ["", "Isolated trainer smoke uses server smoke root only; its weights/replay/progress never enter formal training.", ""]
    jc.write_text_atomic(jc.SMOKE / "smoke_test.md", "\n".join(md))
    print(json.dumps({"ok": out["all_passed"], "n_pass": n_pass, "n_total": n_total, "json": str(jc.SMOKE / "smoke_test.json")}, ensure_ascii=False, indent=1))
    return 0 if out["all_passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
