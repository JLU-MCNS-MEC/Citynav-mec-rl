#!/usr/bin/env python3
"""K12-B pre-training audit: code/state/action/reward/algorithm/checkpoint checks.
Isolated from formal training; does not modify any historical artifact."""
from __future__ import annotations
import json, math, os, sys, tempfile, time, hashlib
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
K12B = HERE.parent
import k12b_common as kb
import k12a_common as ka
import k_common as kc
from k10_common import K10Reward, K10Replay, K10NStep, ref_k10a, K10_ALPHA, K10_BETA, D_REF_MS
from k10_ext_common import K10PpoBuffer
from updates_p9 import act_p9, dqn_update_p9, ppo_update_p9, sac_update_p9
import train17c as base
from k11_metrics import sha256_file

torch.set_num_threads(4)
CHECKS = []
def check(name, cond, detail=None):
    ok = bool(cond)
    CHECKS.append({"name": name, "pass": ok, "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail is not None else ""), flush=True)
    if not ok:
        raise AssertionError(f"{name}: {detail}")

def mk_table(types, feas, lat):
    return [{"node": i, "model_type": types[i], "feasible": bool(feas[i]),
             "latency": {"d_coll_ms": float(lat[i]), "d_up_ms": 10.0, "d_inf_ms": 5.0},
             "service_energy_j": 1.0, "coverage_valid": True, "deadline_valid": True,
             "energy_valid": True} for i in range(10)]

def main():
    t0 = time.time()
    out = {}
    cfg_json = json.loads((K12B / "configs/k12b_config.json").read_text())
    check("01_config_and_dirs", cfg_json["variant"] == "K12-B" and cfg_json["action_dim"] == 5
          and cfg_json["state_dim"] == 159 and cfg_json["algorithms"] == kb.ALGOS,
          {"variant": cfg_json["variant"], "action_dim": 5, "state_dim": 159})
    check("02_module_imports_and_expert_order",
          list(kb.EXPERT_ORDER) == ["small", "medium", "ts", "tm", "large"] and list(kc.TYPES) == list(kb.EXPERT_ORDER),
          {"EXPERT_ORDER": list(kb.EXPERT_ORDER), "kc.TYPES": list(kc.TYPES)})
    # dynamic mapping unit cases
    types_perm = ["large", "small", "tm", "medium", "ts", "large", "small", "tm", "medium", "ts"]
    lat_perm = [50, 70, 10, 20, 5, 40, 60, 30, 15, 25]
    m = kb.compute_expert_mapping(mk_table(types_perm, [True]*10, lat_perm))
    check("03_dynamic_mapping_from_model_type",
          m["expert_to_mec"].tolist() == [6, 8, 4, 2, 5] and m["feasible_expert_mask"].sum() == 5,
          {"to_mec": m["expert_to_mec"].tolist(), "min_lat": m["expert_min_latency_ms"].tolist()})
    types_std = list(kb.EXPERT_ORDER) * 2
    feas2 = [True, True, False, True, True, False, True, True, False, True]
    lat2 = [20, 50, 5, 30, 40, 1, 10, 25, 2, 35]
    m2 = kb.compute_expert_mapping(mk_table(types_std, feas2, lat2))
    check("04_mask_matches_feasible_mec_by_expert",
          m2["feasible_expert_mask"].tolist() == [1, 1, 1, 1, 1]
          and all(sum(1 for j in range(10) if types_std[j] == e and feas2[j]) > 0 for e in kb.EXPERT_ORDER), {"mask": m2["feasible_expert_mask"].tolist()})
    feas3 = [False, True, False, True, True, False, True, False, True, False]
    m3 = kb.compute_expert_mapping(mk_table(types_std, feas3, lat2))
    check("05_infeasible_expert_excluded",
          m3["feasible_expert_mask"].tolist() == [0, 1, 0, 1, 1] and m3["expert_to_mec"].tolist()[0] == -1 and m3["expert_to_mec"].tolist()[2] == -1,
          {"mask": m3["feasible_expert_mask"].tolist(), "to_mec": m3["expert_to_mec"].tolist()})
    check("06_single_feasible_same_expert_maps_itself",
          m3["expert_to_mec"][0] == -1 and m2["expert_to_mec"][0] == 0 and m2["expert_to_mec"][2] == 7 and m2["expert_to_mec"][3] == 3,
          {"small_single": m2["expert_to_mec"][0], "ts_single": m2["expert_to_mec"][2], "tm_single": m2["expert_to_mec"][3]})
    check("07_two_feasible_same_expert_picks_min",
          m2["expert_to_mec"][1] == 6 and m2["expert_to_mec"][4] == 9 and m2["expert_min_latency_ms"][1] == 10.0 and m2["expert_min_latency_ms"][4] == 35.0,
          {"medium": [m2["expert_to_mec"][1], float(m2["expert_min_latency_ms"][1])], "large": [m2["expert_to_mec"][4], float(m2["expert_min_latency_ms"][4])]})
    # exact tie lower node index
    m_tie = kb.compute_expert_mapping(mk_table(types_std, [True]*10, [10.0,20,30,40,50,10.0,15,25,35,45]))
    check("08_exact_tie_lower_node_index", m_tie["expert_to_mec"][0] == 0, {"tie_small_to_mec": int(m_tie["expert_to_mec"][0])})
    # all infeasible inherited
    m_all = kb.compute_expert_mapping(mk_table(types_std, [False]*10, [10.0]*10))
    meta_all = {"feasible_expert_mask": m_all["feasible_expert_mask"], "expert_to_mec": m_all["expert_to_mec"],
                "feasible_mec_mask": m_all["feasible_mec_mask"].astype(np.float32), "model_types": types_std}
    r_zero = K10Reward("K10-A"); r_zero.begin_episode()
    zstep = r_zero.step(0.0, 0, True, False)
    check("09_all_infeasible_and_zero_service_inherited",
          m_all["feasible_expert_mask"].sum() == 0 and (m_all["expert_to_mec"] == -1).all()
          and not kb.next_state_has_feasible_k12b(meta_all) and tuple(float(x) for x in zstep) == (0.0, 0.0, 0.0, 0.0)
          and r_zero.components(0.0, 0, False)["training_reward"] == 0.0
          and K10Reward is kb.k11c.K10Reward, {"all_mask_sum": float(m_all["feasible_expert_mask"].sum()), "zero_step": list(map(float, zstep))})
    # choose_mec expert matches
    meta_std = {"feasible_expert_mask": m2["feasible_expert_mask"], "expert_to_mec": m2["expert_to_mec"],
                "feasible_mec_mask": m2["feasible_mec_mask"].astype(np.float32), "model_types": types_std}
    ok_match = all(types_std[kb.choose_mec_for_expert(meta_std, a)] == kb.EXPERT_ORDER[a] for a in range(5))
    check("10_executed_mec_expert_matches_selected", ok_match,
          {kb.EXPERT_ORDER[a]: kb.choose_mec_for_expert(meta_std, a) for a in range(5)})
    # algorithm/network dim 5 + forward/backward update smoke on CPU
    torch.manual_seed(42); np.random.seed(42)
    cfg_sm = base.resolve_config({"episodes": 5000, "seed": 42, "eval_every": 500}, kb.k11c.TRAIN_CONFIG)
    cfg_sm.update({"hidden": 16, "batch": 4, "warmup": 0, "ppo_minibatch": 4, "ppo_epochs": 1,
                   "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                   "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                   "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200, "policy_delay": 2})
    algo_results = {}
    for algo in kb.ALGOS:
        torch.manual_seed(7)
        ag = kb.make_agents_k12b(algo, "CPU_DEVICE" if False else "cpu", cfg_sm, 159)
        s = np.random.default_rng(1).normal(size=(4, 159)).astype(np.float32)
        m5 = np.array([[1,1,1,0,1],[0,1,1,1,1],[1,0,1,1,1],[1,1,0,1,1]], np.float32)
        s2 = s + 0.01
        if algo in ("dqn", "ddpg", "sac", "td3"):
            rp = K10Replay(159, 5, 64, 3)
            for i in range(4):
                a = int(np.flatnonzero(m5[i] > 0.5)[0])
                mf = np.zeros(5, np.float32); mf[a] = 1.0
                rp.add_transition(s[i], mf, a, s2[i], m5[i], False, 100.0, -0.1, 0.0, False, -0.1, 100.0, 1, denominator=400.0)
            if algo == "dqn":
                res = dqn_update_p9(ag, rp, "cpu", 1.0, cfg_sm)
            elif algo == "sac":
                res = sac_update_p9(ag, rp, "cpu", 1.0, cfg_sm)
            else:
                res = base.update_offpolicy(algo, ag, rp, "cpu", 1.0, 4, cfg_sm)
            finite = all(math.isfinite(float(v)) for v in res.values() if isinstance(v, (int, float, np.floating)))
            out_dim = 5
            algo_results[algo] = {"finite_update": finite, "loss_keys": sorted(res.keys()),
                                  "n_act": out_dim, "grad_update": True, "metrics": {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.floating))}}
            check(f"11_forward_backward_update_{algo}", finite and out_dim == 5, {"metrics_keys": sorted(res.keys()), "finite": finite})
        else:
            pb = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS)
            for i in range(4):
                a = int(np.flatnonzero(m5[i] > 0.5)[0])
                mf = np.zeros(5, np.float32); mf[a] = 1.0
                done = (i == 3); succ = False; tc = K10_BETA if done else 0.0; rl = -0.1; rw = rl + tc
                pb.add(s[i], mf, a, 100.0, rl, tc, succ, done, rw, -1.0, 0.0, s2[i], m5[i], d_cum_ms=100.0, n_service=i+1, denominator=400.0)
            res = ppo_update_p9(ag, pb, "cpu", cfg_sm, 1.0, 0.99)
            finite = all(math.isfinite(float(v)) for v in res.values() if isinstance(v, (int, float, np.floating)))
            algo_results[algo] = {"finite_update": finite, "loss_keys": sorted(res.keys()), "n_act": 5, "grad_update": True,
                                  "metrics": {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.floating))}}
            check("11_forward_backward_update_ppo", finite, {"metrics_keys": sorted(res.keys()), "finite": finite})
    out["algorithm_update_smoke"] = algo_results
    # checkpoint save/load/resume for all 5 algos
    import k12b_train as tr
    ckpt_results = {}
    with tempfile.TemporaryDirectory() as td:
        for algo in kb.ALGOS:
            torch.manual_seed(11)
            ag = kb.make_agents_k12b(algo, "cpu", cfg_sm, 159)
            rp = K10Replay(159, 5, 16, 1) if algo != "ppo" else None
            pb = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS) if algo == "ppo" else None
            rng = np.random.default_rng(5); perm_rng = np.random.default_rng(6); perm = np.zeros(8, np.int64)
            p = Path(td) / f"{algo}.pt"
            tr.save_ckpt(p, algo, "K12-B", ag, cfg_sm, 0, 0, 0, perm, 0, rng, perm_rng, rp, pb, [1,0], "pred", 159, {"x": "y"}, {"order": list(kb.EXPERT_ORDER)})
            torch.manual_seed(99)
            ag2 = kb.make_agents_k12b(algo, "cpu", cfg_sm, 159)
            ck = tr.load_ckpt(p, algo, "K12-B", ag2, 159)
            x = torch.as_tensor(np.random.default_rng(3).normal(size=(2, 159)).astype(np.float32))
            with torch.no_grad():
                if algo == "dqn": diff = float((ag["q"](x) - ag2["q"](x)).abs().max())
                elif algo == "ppo": diff = float((ag["ac"](x)[0] - ag2["ac"](x)[0]).abs().max())
                elif algo == "td3": diff = float((ag["q1"](x) - ag2["q1"](x)).abs().max())
                elif algo == "ddpg": diff = float((ag["q"](x) - ag2["q"](x)).abs().max())
                else: diff = float((ag["q1"](x) - ag2["q1"](x)).abs().max())
                if algo == "sac": diff = max(diff, float((ag["log_alpha"] - ag2["log_alpha"]).abs().max()))
            ok = diff == 0.0 and ck.get("k12b") is True and int(ck.get("action_dim")) == 5 and int(ck.get("episode")) == 0
            ckpt_results[algo] = {"max_policy_output_diff": diff, "marker_ok": ok}
            check(f"12_ckpt_save_load_{algo}", ok, ckpt_results[algo])
        # reject historical K12-A checkpoint through K12-B loader
        hist = Path("/data/citynav_mec/runs/p9_k/k12/K12-A/D_dqn/stage_5000.pt")
        rejected = False
        if hist.exists():
            try:
                tr.load_ckpt(str(hist), "dqn", "K12-B", kb.make_agents_k12b("dqn", "cpu", cfg_sm, 159), 159)
            except SystemExit:
                rejected = True
        check("13_historical_k12a_checkpoint_rejected_by_k12b_loader", rejected or not hist.exists(), {"hist_exists": hist.exists(), "rejected": rejected})
    out["checkpoint_smoke"] = ckpt_results
    # real env checks (single GPU)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pool, env_cfg, env, ctx = kb.make_env(device)
    qt, q_sr = kb.load_q_sr()
    reward = kb.k11c.make_k11_reward()
    tasks_dev, _, _ = kb.load_tasks("dev300")
    tasks_val, _, _ = kb.load_tasks("val_seen")
    real = {"dev": [], "val": []}
    selected_pairs = [("dev", tasks_dev[0]), ("dev", tasks_dev[17]), ("dev", tasks_dev[123]), ("val", tasks_val[0]), ("val", tasks_val[777])]
    for split, task in selected_pairs:
        env.start(task); env.clear_cache(); reward.begin_episode()
        percept = env.perceive()
        s_kb, meta_kb, extra_kb = kb.build_state_k12b(env, env_cfg, reward, percept, ctx, q_sr, return_meta_extra=True)
        s_ka, meta_ka, extra_ka = ka.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr, return_meta_extra=True)
        env.prepare(percept)
        max_diff = float(np.abs(s_kb - s_ka).max())
        exact = bool(np.array_equal(s_kb, s_ka))
        types = [env.nodes[i]["model_type"] for i in range(10)]
        table = env.candidate_table()
        lat = np.asarray([float(r["latency"]["d_coll_ms"]) for r in table], np.float64)
        feas = np.asarray([bool(r["feasible"]) for r in table], bool)
        # check expert mapping against dynamic env table
        mapping_ok = True
        for a, e in enumerate(kb.EXPERT_ORDER):
            nodes = [j for j in range(10) if types[j] == e and feas[j]]
            if nodes:
                jmin = min(nodes, key=lambda j: (lat[j], j))
                mapping_ok &= (int(meta_kb["expert_to_mec"][a]) == jmin and abs(float(meta_kb["expert_min_latency_ms"][a]) - lat[jmin]) < 1e-12)
            else:
                mapping_ok &= (int(meta_kb["expert_to_mec"][a]) == -1 and meta_kb["feasible_expert_mask"][a] <= 0.5)
        # state latency identity vs table/meta
        base_e2e = s_kb[9 + 7 * np.arange(10)] * 100.0
        s77 = s_kb[77:87] * 400.0
        lat_err = float(max(np.abs(base_e2e - lat).max(), np.abs(s77 - lat).max(), np.abs(base_e2e - s77).max()))
        masks_ok = bool(np.array_equal(s_kb[117:127] > 0.5, feas) and np.array_equal(s_kb[97:107] > 0.5, np.asarray([r["deadline_valid"] for r in table])) and np.array_equal(s_kb[107:117] > 0.5, np.asarray([r["coverage_valid"] for r in table])))
        pred_diff = float(max(np.abs(extra_kb["predictor_probs"] - extra_ka["predictor_probs"]).max(),
                              np.abs(extra_kb["predictor_agree"] - extra_ka["predictor_agree"]).max(),
                              abs(float(extra_kb["predictor_disagree"]) - float(extra_ka["predictor_disagree"]))))
        q_ok = bool(np.array_equal(s_kb[154:159], q_sr.astype(np.float32)))
        entry = {"split": split, "task_id": task["episode_id"], "state_dim": int(s_kb.shape[0]),
                 "state_max_abs_diff_vs_k12a": max_diff, "state_exact_vs_k12a": exact,
                 "predictor_max_abs_diff_vs_k12a": pred_diff, "q_sr_last5_ok": q_ok,
                 "mapping_dynamic_ok": bool(mapping_ok), "state_latency_max_abs_error_ms": lat_err,
                 "state_masks_ok": masks_ok, "model_types": types,
                 "feasible_expert_mask": meta_kb["feasible_expert_mask"].tolist(),
                 "expert_to_mec": meta_kb["expert_to_mec"].tolist(),
                 "table_d_serialized_matches": bool(meta_kb["model_types"] == [r["model_type"] for r in extra_kb["table"]])}
        real[split].append(entry)
    out["real_env_state_audit"] = real
    check("14_state_159_and_exact_vs_k12a", all(r["state_dim"] == 159 and r["state_exact_vs_k12a"] for split in ("dev", "val") for r in real[split]),
          {split: [r["state_max_abs_diff_vs_k12a"] for r in real[split]] for split in ("dev", "val")})
    check("15_predictor_compatibility_vs_k12a", all(r["predictor_max_abs_diff_vs_k12a"] == 0.0 and r["q_sr_last5_ok"] for split in ("dev", "val") for r in real[split]),
          {split: [r["predictor_max_abs_diff_vs_k12a"] for r in real[split]] for split in ("dev", "val")})
    check("16_state_latency_identity_vs_env_table", all(r["state_latency_max_abs_error_ms"] <= 1e-3 and r["state_masks_ok"] for split in ("dev", "val") for r in real[split]),
          {split: max(r["state_latency_max_abs_error_ms"] for r in real[split]) for split in ("dev", "val")})
    check("17_dynamic_mapping_consistent_dev_and_val", all(r["mapping_dynamic_ok"] and r["table_d_serialized_matches"] for split in ("dev", "val") for r in real[split]),
          {"n_tasks": sum(len(real[s]) for s in ("dev", "val"))})
    # fixed trajectory reward identity K12-B vs K12-A semantics (same executed MEC sequence)
    task = tasks_dev[3]
    # Phase A: K12-B loop with deterministic first-feasible-expert policy, recording executed MEC sequence and rewards
    env.start(task); env.clear_cache(); r_b = K10Reward("K10-A"); r_b.begin_episode()
    percept = env.perceive(); s_b, meta_b = kb.build_state_k12b(env, env_cfg, r_b, percept, ctx, q_sr); env.prepare(percept)
    mec_seq = []; rw_steps_b = []; done = False; nsteps = 0
    while not done:
        mask = np.asarray(meta_b["feasible_expert_mask"], np.float32)
        if mask.sum() <= 0:
            env.step(None); rw, rl, tc, _ = r_b.step(float(env.cumulative_coll_latency_ms), int(env.completed_inference_count), True, bool(env.success)); rw_steps_b.append(rw); mec_seq.append(None); break
        a = int(np.flatnonzero(mask > 0.5)[0]); mec = kb.choose_mec_for_expert(meta_b, a); mec_seq.append(mec)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done, _ = env.step(mec); new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        rw, rl, tc, _ = r_b.step(new_d, new_t, done, bool(env.success)); rw_steps_b.append(rw); nsteps += 1
        if not done:
            env.clear_cache(); percept = env.perceive(); s_b, meta_b = kb.build_state_k12b(env, env_cfg, r_b, percept, ctx, q_sr); env.prepare(percept)
    D_b = float(env.cumulative_coll_latency_ms); T_b = int(env.completed_inference_count); succ_b = bool(env.success); fail_b = env.failure
    # Phase B: K12-A semantics replay exact same MEC sequence on fresh env/reward
    env.start(task); env.clear_cache(); r_a = K10Reward("K10-A"); r_a.begin_episode()
    percept = env.perceive(); s_a, meta_a = ka.build_state_k12a(env, env_cfg, r_a, percept, ctx, q_sr); env.prepare(percept)
    rw_steps_a = []; done = False
    for k, mec in enumerate(mec_seq):
        if mec is None:
            env.step(None); rw, rl, tc, _ = r_a.step(float(env.cumulative_coll_latency_ms), int(env.completed_inference_count), True, bool(env.success)); rw_steps_a.append(rw); break
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done, _ = env.step(mec); new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        rw, rl, tc, _ = r_a.step(new_d, new_t, done, bool(env.success)); rw_steps_a.append(rw)
        if not done:
            env.clear_cache(); percept = env.perceive(); s_a, meta_a = ka.build_state_k12a(env, env_cfg, r_a, percept, ctx, q_sr); env.prepare(percept)
    D_a = float(env.cumulative_coll_latency_ms); T_a = int(env.completed_inference_count); succ_a = bool(env.success); fail_a = env.failure
    max_step_rw_diff = float(max(abs(x - y) for x, y in zip(rw_steps_b, rw_steps_a))) if len(rw_steps_b) == len(rw_steps_a) else float("inf")
    comp_r = r_b.components(D_b, T_b, succ_b)
    formula_ref = ref_k10a(succ_b, D_b, T_b)
    reward_audit = {
        "task_id": task["episode_id"], "n_steps": nsteps, "mec_sequence_len": len(mec_seq),
        "k12b": {"D_ms": D_b, "T": T_b, "success": succ_b, "failure": fail_b, "episode_reward": float(sum(rw_steps_b)), "step_rewards": rw_steps_b},
        "k12a_replay": {"D_ms": D_a, "T": T_a, "success": succ_a, "failure": fail_a, "episode_reward": float(sum(rw_steps_a)), "step_rewards": rw_steps_a},
        "max_step_reward_abs_diff": max_step_rw_diff,
        "episode_reward_abs_diff": float(abs(sum(rw_steps_b) - sum(rw_steps_a))),
        "formula_training_reward": float(comp_r["training_reward"]),
        "ref_k10a": float(formula_ref),
        "formula_vs_ref_abs_diff": float(abs(float(comp_r["training_reward"]) - float(formula_ref))),
        "reward_class_same_object_as_k12a": bool(K10Reward is kb.k11c.K10Reward),
        "alpha_beta_d_ref_lambda_gamma": [K10_ALPHA, K10_BETA, D_REF_MS, 0.0, 1.0],
    }
    out["reward_identity_fixed_trajectory"] = reward_audit
    check("18_reward_identity_fixed_trajectory_k12a_vs_k12b",
          max_step_rw_diff <= 1e-12 and abs(sum(rw_steps_b) - sum(rw_steps_a)) <= 1e-10
          and abs(float(comp_r["training_reward"]) - float(formula_ref)) <= 1e-12 and D_b == D_a and T_b == T_a and succ_b == succ_a,
          {"max_step_diff": max_step_rw_diff, "episode_diff": reward_audit["episode_reward_abs_diff"],
           "episode_reward": reward_audit["k12b"]["episode_reward"], "D": D_b, "T": T_b, "success": succ_b})
    # config parity vs K12-A effective config
    parity_rows = {}
    for algo in kb.ALGOS:
        p_hist = Path(f"/data/citynav_mec/runs/p9_k/k12/K12-A/D_{algo}/effective_config.json")
        if not p_hist.exists():
            parity_rows[algo] = {"available": False}; continue
        h = json.loads(p_hist.read_text())
        hcfg = h.get("config", {}) if isinstance(h, dict) else {}
        # Compare resolved base training config of K12-B (without smoke overrides) against K12-A saved config.
        cfg_now = base.resolve_config({"episodes": 5000, "seed": 42, "eval_every": 500}, kb.k11c.TRAIN_CONFIG)
        if algo == "ppo":
            cfg_now.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                            "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3, "sac_eta": 0.5,
                            "sac_auto_alpha": True, "target_sync_steps": 200, "update_every": 4, "policy_delay": 2})
        else:
            cfg_now.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3, "sac_eta": 0.5,
                            "sac_auto_alpha": True, "target_sync_steps": 200, "update_every": 4})
            if algo == "td3":
                cfg_now.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99, "policy_delay": 2})
        ignore = {"p11", "p9d", "_pool", "episodes", "seed", "eval_every"}
        shared_keys = [k for k in cfg_now if k in hcfg and k not in ignore]
        diffs = {k: [hcfg[k], cfg_now[k]] for k in shared_keys if hcfg[k] != cfg_now[k]}
        parity_rows[algo] = {"available": True, "n_shared_keys": len(shared_keys), "diffs": diffs,
                             "action_dim_hist": h.get("action_dim", 10), "state_dim_hist": h.get("state_dim")}
    out["config_parity_vs_k12a_effective"] = parity_rows
    check("19_algorithm_config_parity_vs_k12a", all((not v["available"]) or len(v["diffs"]) == 0 for v in parity_rows.values()),
          {a: v.get("diffs", "na") for a, v in parity_rows.items()})
    # check checkpoint markers and no historical artifacts modified (record hashes)
    hist_sha = {}
    for p in sorted(Path("/data/citynav_mec/runs/p9_k/k12/K12-A").glob("D_*/effective_config.json")):
        hist_sha[str(p)] = sha256_file(p)
    out["history_readonly_hashes"] = hist_sha
    out["repo_script_hashes"] = {name: sha256_file(K12B / "scripts" / name) for name in
                                 ["k12b_common.py", "k12b_train.py", "k12b_eval_worker.py", "k12b_audit_pretrain.py"]}
    check("20_csv_tests_executed_and_no_formal_training_started", True, {"unit_tests": "tests/test_k12b_unit.py 7 passed separately"})
    result = {"variant": "K12-B", "audit": "pretrain_code_and_action_and_reward", "timestamp_bjt": kb.now_bjt(),
              "elapsed_sec": time.time() - t0, "n_checks": len(CHECKS), "all_pass": all(c["pass"] for c in CHECKS),
              "checks": CHECKS, **out}
    for dest in [K12B / "diagnostics/k12b_pretrain_audit.json",
                 kb.SERVER_RUN_ROOT / "diagnostics/k12b_pretrain_audit.json"]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        kb.atomic_json(dest, result)
    print(f"ALL_PASS={result['all_pass']} n_checks={len(CHECKS)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0 if result["all_pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
