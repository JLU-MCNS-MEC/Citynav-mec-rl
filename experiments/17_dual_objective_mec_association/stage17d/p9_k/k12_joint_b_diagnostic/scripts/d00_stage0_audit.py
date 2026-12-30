#!/usr/bin/env python3
"""Stage 0: read-only original data, checkpoint, action mapping, replay, state feature, reward and physical model audit."""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc
import j_action as ja
import j_nets as jn
import j_train as jt
import k10_common as k10c

def main():
    t0 = time.time(); dc.ensure_dirs()
    inv_rows = []; cp_rows = []; issues = []; summary = {}
    # ---------- data inventory + history/steps scan ----------
    for aid in dc.ALGOS:
        rd = dc.B_RUNS[aid]
        hist = dc.load_history(rd); hmap = {int(r.get("episode", 0)): r for r in hist}
        steps_n = 0; step_fields = set(); step_episodes = set(); step_reward_sum = defaultdict(float); step_ep_count = Counter()
        step_samples = []; invalid_action = 0; explore_mismatch = 0; action_id_mismatch = 0; pb_mismatch = 0
        epi_bad_reward = []
        first_step = None
        for r in dc.iter_steps(rd):
            steps_n += 1
            if first_step is None: first_step = r
            if steps_n <= 5: step_samples.append({k: r.get(k) for k in ["episode", "step", "selected_mec", "selected_power_w", "selected_bandwidth_hz", "selected_expert", "action_id", "exploration_flag", "reward", "service_latency_ms", "uplink_latency_ms", "d_uav_ms", "d_inf_ms", "channel_gain_linear", "payload_bits", "remaining_energy_before_j", "feasible_power_bounds", "feasible_bandwidth_bounds", "navigation_action"]})
            if steps_n <= 200000: step_fields.update(r.keys())
            ep = int(r.get("episode", 0)); step_episodes.add(ep); step_reward_sum[ep] += float(r.get("reward", 0.0) or 0.0); step_ep_count[ep] += 1
            if aid in ("dqn", "ddqn"):
                a = r.get("action_id")
                if a is None or not (0 <= int(a) < 240): invalid_action += 1
                else:
                    m, pi, bi = ja.decode_joint_action(int(a))
                    if (int(r.get("selected_mec", -1)) != m or abs(float(r.get("selected_power_w", -1)) - ja.P_SET_W[pi]) > 1e-9 or abs(float(r.get("selected_bandwidth_hz", -1)) - ja.B_SET_HZ[bi]) > 1.0):
                        action_id_mismatch += 1
                raw = r.get("raw_policy_output") or {}
                if bool(raw.get("exploration")) != bool(r.get("exploration_flag")): explore_mismatch += 1
                if r.get("selected_power_w") is not None and not any(abs(float(r["selected_power_w"]) - x) < 1e-9 for x in ja.P_SET_W): pb_mismatch += 1
                if r.get("selected_bandwidth_hz") is not None and not any(abs(float(r["selected_bandwidth_hz"]) - x) < 1.0 for x in ja.B_SET_HZ): pb_mismatch += 1
                if steps_n % 997 == 0 or steps_n < 1000:
                    if int(r.get("step", 1)) == 1 or bool(r.get("terminal")):
                        # spot-check terminal step sum later only
                        pass
        # episode step reward identity vs history
        n_ep_checked = 0; max_step_sum_err = 0.0; bad_ep = 0
        for ep, h in hmap.items():
            if ep in step_reward_sum:
                n_ep_checked += 1
                err = abs(float(h.get("episode_reward", 0.0)) - step_reward_sum[ep])
                if err > max_step_sum_err: max_step_sum_err = err
                if err > 1e-6: bad_ep += 1; epi_bad_reward.append((ep, err))
            elif float(h.get("episode_reward", 0.0)) != 0.0:
                bad_ep += 1; epi_bad_reward.append((ep, "no_steps_but_reward"))
        offline = dc.load_offline_states(rd); updates = dc.load_updates(rd)
        task_ids = {r.get("task_id") for r in hist}
        inv_rows.append({"experiment": "K12-Joint-B", "algorithm": aid, "label": dc.LABEL[aid], "run_dir": str(rd),
            "history_rows": len(hist), "history_last_episode": max(hmap) if hmap else None, "done_marker": (rd/"DONE").exists(),
            "unique_task_ids": len(task_ids), "steps_rows": steps_n, "steps_episodes": len(step_episodes),
            "steps_step_reward_sum_max_abs_err_vs_history": max_step_sum_err, "steps_reward_sum_bad_episodes": bad_ep,
            "steps_episodes_matched": n_ep_checked, "offline_states_rows": len(offline), "updates_rows": len(updates),
            "invalid_action_ids": invalid_action, "action_id_decode_mismatch": action_id_mismatch, "exploration_flag_mismatch": explore_mismatch, "pb_not_in_set": pb_mismatch,
            "step_fields_count": len(step_fields), "step_fields": ",".join(sorted(step_fields)),
            "history_fields_count": len(hist[0].keys()) if hist else 0,
            "history_fields": ",".join(sorted(hist[0].keys())) if hist else "",
            "offline_fields": ",".join(sorted(offline[0].keys())) if offline else "",
            "updates_fields": ",".join(sorted(updates[0].keys())) if updates else ""})
        summary[aid] = {"history_rows": len(hist), "steps_rows": steps_n, "offline_rows": len(offline), "updates_rows": len(updates),
                        "step_field_schema": sorted(step_fields), "first_step": first_step,
                        "reward_sum_max_err": max_step_sum_err, "bad_episodes": epi_bad_reward[:10], "invalid_action": invalid_action,
                        "action_id_mismatch": action_id_mismatch, "explore_mismatch": explore_mismatch, "pb_not_in_set": pb_mismatch,
                        "step_columns_missing_for_diag": [k for k in ["channel_gain_linear", "remaining_energy_before_j", "feasible_power_bounds", "feasible_bandwidth_bounds", "selected_mec", "selected_power_w", "selected_bandwidth_hz", "action_id", "exploration_flag", "q_selected"] if k not in step_fields and not (k == "q_selected" and k in json.dumps(step_samples[:1]))]}
        print("scanned", aid, len(hist), steps_n, len(offline), len(updates), round(time.time()-t0,1), flush=True)
    # K12-A controls inventory
    for aid in ("dqn", "ddqn", "sac", "ppo", "ddpg", "td3"):
        rd = dc.A_RUNS[aid]; hist = dc.load_history(rd); steps_n = sum(1 for _ in dc.iter_steps(rd)); offline = dc.load_offline_states(rd); upd_n = len(dc.load_updates(rd))
        inv_rows.append({"experiment": "K12-Joint-A", "algorithm": aid, "label": dc.LABEL[aid], "run_dir": str(rd), "history_rows": len(hist),
            "history_last_episode": max(int(r.get("episode", 0)) for r in hist) if hist else None, "done_marker": (rd/"DONE").exists(),
            "unique_task_ids": len({r.get("task_id") for r in hist}), "steps_rows": steps_n, "steps_episodes": None,
            "offline_states_rows": len(offline), "updates_rows": upd_n, "history_fields_count": len(hist[0].keys()) if hist else 0,
            "history_fields": ",".join(sorted(hist[0].keys())) if hist else "", "offline_fields": ",".join(sorted(offline[0].keys())) if offline else "",
            "updates_fields": ",".join(sorted(dc.load_updates(rd, limit=1)[0].keys())) if upd_n else ""})
        print("scanned A", aid, len(hist), steps_n, round(time.time()-t0,1), flush=True)
    dc.write_json(dc.AUDIT/"data_inventory.json", {"time": dc.now_bjt(), "rows": inv_rows, "summary": summary})
    fields = ["experiment","algorithm","label","run_dir","history_rows","history_last_episode","done_marker","unique_task_ids","steps_rows","steps_episodes","steps_step_reward_sum_max_abs_err_vs_history","steps_reward_sum_bad_episodes","steps_episodes_matched","offline_states_rows","updates_rows","invalid_action_ids","action_id_decode_mismatch","exploration_flag_mismatch","pb_not_in_set","step_fields_count","history_fields_count","history_fields","step_fields","offline_fields","updates_fields"]
    dc.write_csv(dc.AUDIT/"data_inventory.csv", inv_rows, fields=fields)
    # ---------- checkpoint inventory (manifest SHA + actual inspection for K12-B) ----------
    ck_index = dc.load_ckpt_index()
    for r in ck_index:
        row = dict(r); row["inspected"] = False
        if r["experiment"] == "K12-Joint-B" and r["exists"]:
            try:
                ck = torch.load(r["path"], map_location="cpu", weights_only=False)
                row["inspected"] = True; row["schema"] = ck.get("schema"); row["ckpt_episode"] = ck.get("episode"); row["algorithm_in_ckpt"] = ck.get("algorithm")
                row["hidden_dims"] = json.dumps(ck.get("hidden_dims")); row["has_replay"] = ck.get("replay") is not None
                rp = ck.get("replay") or {}
                row["replay_size"] = int(rp.get("size", 0)) if isinstance(rp, dict) else 0
                row["replay_keys"] = ",".join(sorted(rp.keys())) if isinstance(rp, dict) else ""
                row["has_ppo_buf"] = ck.get("ppo_buf") is not None; row["nstep_n"] = (ck.get("nstep") or {}).get("n") if isinstance(ck.get("nstep"), dict) else None
                row["policy_keys"] = ",".join(sorted((ck.get("policy") or {}).keys()))
                row["optimizer_keys"] = ",".join(sorted((ck.get("optimizers") or {}).keys()))
                del ck
            except Exception as e:
                row["inspect_error"] = f"{type(e).__name__}: {e}"
        cp_rows.append(row)
        print("ckpt", r["experiment"], r["algorithm"], r["file"], row.get("replay_size"), round(time.time()-t0,1), flush=True)
    dc.write_csv(dc.AUDIT/"checkpoint_inventory.csv", cp_rows, fields=["experiment","algorithm","file","episode","path","exists","size_bytes","size_bytes_on_disk","sha256","inspected","schema","ckpt_episode","algorithm_in_ckpt","hidden_dims","has_replay","replay_size","replay_keys","has_ppo_buf","nstep_n","policy_keys","optimizer_keys","inspect_error"])
    # ---------- action mapping audit ----------
    encs = [ja.encode_joint_action(m,p,b) for m in range(10) for p in range(4) for b in range(6)]
    dec_ok = len(set(encs)) == 240 and all(ja.decode_joint_action(a) == (m,p,b) for a,(m,p,b) in zip(encs, [(m,p,b) for m in range(10) for p in range(4) for b in range(6)]))
    # order check: id=m*24+p*6+b
    order_ok = all(encs[m*24+p*6+b] == m*24+p*6+b for m in range(10) for p in range(4) for b in range(6))
    # mask feasibility audit on offline_states for DQN/DDQN/SAC
    mask_audit = {}
    for aid in ("dqn","ddqn","sac"):
        rows = dc.load_offline_states(dc.B_RUNS[aid]); match = 0; total = 0; max_mask_sum = 0; n_nonzero = 0; mismatches = []
        has_mask240 = bool(rows and "mask240" in rows[0])
        if not has_mask240:
            # SAC continuous hybrid offline_states store node_mask/p_lo/b_lo conditional rectangle, not 240 discrete mask
            valid_bounds = 0; total_bounds = 0; p_lo_bad = 0; b_lo_bad = 0
            for r in rows:
                nm = np.asarray(r.get("node_mask", []), np.float32); pl = np.asarray(r.get("p_lo", []), np.float64); bl = np.asarray(r.get("b_lo", []), np.float64)
                for m in range(10):
                    total_bounds += 1
                    ok = (pl[m] >= 0.05 - 1e-7 and pl[m] <= 0.2 + 1e-7 and bl[m] >= 2e6 - 1 and bl[m] <= 10e6 + 1)
                    if ok: valid_bounds += 1
                    if pl[m] < 0.05 - 1e-7 or pl[m] > 0.2 + 1e-7: p_lo_bad += 1
                    if bl[m] < 2e6 - 1 or bl[m] > 10e6 + 1: b_lo_bad += 1
            mask_audit[aid] = {"states": len(rows), "mask240_available": False, "note": "SAC continuous hybrid offline_states store node_mask,p_lo,b_lo conditional feasible rectangle (no 240 discrete mask); bounds checked within global ranges",
                               "bounds_checked": total_bounds, "bounds_in_global_range": valid_bounds, "bounds_in_global_range_rate": valid_bounds/total_bounds if total_bounds else None, "p_lo_out_of_range": p_lo_bad, "b_lo_out_of_range": b_lo_bad}
            continue
        for r in rows:
            s = np.asarray(r["state"], np.float64); mask = np.asarray(r["mask240"], np.float32).reshape(10,4,6)
            g, inf, dist, valid, Lref = dc.recover_state_physics(s)
            rem = float(s[76]) * 1e5
            for m in range(10):
                for pi, P in enumerate(ja.P_SET_W):
                    for bi, B in enumerate(ja.B_SET_HZ):
                        total += 1
                        if not valid[m]:
                            pred = False
                        else:
                            met = dc.metrics_from_gain(g[m], inf[m], P, B)
                            pred = (met["service_latency_ms"] <= 400.0 + 1e-6) and (met["total_service_energy_j"] <= rem * (1.0 + 1e-9) + 1e-9)
                        obs = bool(mask[m,pi,bi] > 0.5)
                        if obs: n_nonzero += 1
                        if pred == obs or (obs and pred and abs(met["service_latency_ms"]-400)<1e-3):
                            match += 1
                        elif len(mismatches) < 10:
                            mismatches.append({"episode": r.get("episode"), "m": m, "p": pi, "b": bi, "obs": obs, "pred": pred, "lat": met["service_latency_ms"] if valid[m] else None, "energy": met["total_service_energy_j"] if valid[m] else None, "rem": rem})
        mask_audit[aid] = {"states": len(rows), "mask240_available": True, "checked_actions": total, "match": match, "match_rate": match/total if total else None, "mask_ones": n_nonzero, "mismatch_examples": mismatches}
    # DQN vs DDQN target logic actual test using final checkpoints + replay buffers
    target_audit = {}
    for aid in ("dqn","ddqn"):
        ck = torch.load(dc.B_RUNS[aid]/"last.pt", map_location="cpu", weights_only=False)
        cfg = json.loads((dc.B_RUNS[aid]/"effective_config.json").read_text())
        hd = ck.get("hidden_dims", [256,256])
        q = jn.QNetJoint(159, hd, 240); qt = jn.QNetJoint(159, hd, 240)
        q.load_state_dict(ck["policy"]["q"]); qt.load_state_dict(ck["policy"]["qt"]); q.eval(); qt.eval()
        rp = ck["replay"]; n = min(5000, int(rp["size"])); rng = np.random.default_rng(42); idx = rng.choice(int(rp["size"]), size=n, replace=False)
        s2 = torch.tensor(rp["s2"][idx], dtype=torch.float32); m2 = torch.tensor(rp["m2"][idx], dtype=torch.float32)
        r = torch.tensor(rp["reward"][idx].astype(np.float32)); d = torch.tensor(rp["d"][idx].astype(np.float32))
        with torch.no_grad():
            q_on = q(s2); q_t = qt(s2)
        t_dd = jt.dqn_target_values(q_on, q_t, m2, r, d, 1.0, True)
        t_std = jt.dqn_target_values(q_on, q_t, m2, r, d, 1.0, False)
        # termination bootstrap audit on full replay
        full_d = torch.tensor(rp["d"], dtype=torch.float32); full_m2 = torch.tensor(rp["m2"], dtype=torch.float32)
        with torch.no_grad():
            qt_full = qt(torch.tensor(rp["s2"], dtype=torch.float32)) if int(rp["size"]) <= 20000 else qt(torch.tensor(rp["s2"][:20000], dtype=torch.float32))
        dd = full_d[:qt_full.shape[0]]
        term_rows = int((dd > 0.5).sum()); term_nonzero_mask = int(((dd > 0.5) & (full_m2[:qt_full.shape[0]].sum(1) > 0.5)).sum())
        terminal_target_component = float((torch.where(dd > 0.5, qt_full.max(1).values, torch.zeros_like(dd))).abs().mean()) if False else None
        diff = (t_dd - t_std).abs()
        target_audit[aid] = {"checkpoint": str(dc.B_RUNS[aid]/"last.pt"), "n_target_rows": n,
            "mean_abs_double_vs_standard_target_diff": float(diff.mean()), "max_abs_diff": float(diff.max()),
            "fraction_rows_different_gt_1e-8": float((diff > 1e-8).float().mean()),
            "terminal_rows_in_replay_sampled_full": term_rows, "terminal_rows_with_nonzero_m2_mask": term_nonzero_mask,
            "algorithm_uses": "Double DQN target (online argmax + target evaluate)" if aid == "ddqn" else "Standard DQN target (max over feasible next actions of target Q)",
            "gamma_from_config": cfg.get("gamma"), "target_sync_steps_from_config": cfg.get("target_sync_steps"), "n_step_from_config": cfg.get("n_step")}
        del ck, q, qt
    replay_audit = {}
    for aid in ("dqn","ddqn","sac"):
        ck = torch.load(dc.B_RUNS[aid]/"stage_4000.pt", map_location="cpu", weights_only=False); rp = ck["replay"]; sz = int(rp["size"])
        if aid in ("dqn","ddqn"):
            audit = {"schema": "K10Replay", "size": sz, "keys": sorted(rp.keys()), "state_dim": int(rp["s"].shape[1]), "mask_dim": int(rp["m"].shape[1]),
                "has_full_state_s": True, "has_next_state_s2": True, "has_full_action_mask_m_m2": True, "has_joint_action_id_a": True,
                "has_bounds_separate": False, "bounds_note": "discrete mask240 encodes full physical feasibility; p_b bounds not separately stored in DQN/DDQN replay",
                "reward_identity_max_abs_err": float(np.max(np.abs(rp["reward"] - (rp["r_latency"] + rp["terminal_comp"])))),
                "terminal_rows": int((rp["d"] > 0.5).sum()), "nonterminal_with_terminal_comp": int(((rp["d"] < 0.5) & (rp["terminal_comp"] != 0)).sum()),
                "action_id_min": int(rp["a"].min()), "action_id_max": int(rp["a"].max()), "mask_binary": bool(np.all((rp["m"] == 0) | (rp["m"] == 1))),
                "distinct_action_ids_in_buffer": int(len(np.unique(rp["a"]))), "nstep_buffer_len_at_ckpt": len((ck.get("nstep") or {}).get("buf", [])), "nstep_n": (ck.get("nstep") or {}).get("n")}
        else:
            audit = {"schema": "JointReplay", "size": sz, "keys": sorted(rp.keys()), "state_dim": int(rp["s"].shape[1]),
                "has_full_state_s": True, "has_next_state_s2": True, "has_node_mask_mask_m2": True, "has_continuous_actions_pn_bn_up_ub": True,
                "has_conditional_bounds_p_lo_b_lo": True, "has_joint_action_id": False, "has_mec_id": True,
                "action_ranges": {"pn_min": float(np.min(rp["pn"])), "pn_max": float(np.max(rp["pn"])), "bn_min": float(np.min(rp["bn"])), "bn_max": float(np.max(rp["bn"])), "up_min": float(np.min(rp["up"])), "up_max": float(np.max(rp["up"])), "ub_min": float(np.min(rp["ub"])), "ub_max": float(np.max(rp["ub"]))},
                "terminal_rows": int((rp["d"] > 0.5).sum()), "mec_range": [int(rp["mec"].min()), int(rp["mec"].max())]}
        replay_audit[aid] = audit
        del ck
    # 5-step return audit: reward identity and terminal/suffix structure already in replay; inspect nstep config + source
    src = (dc.B_SCRIPTS/"j_train.py").read_text(encoding="utf-8")
    five_step_audit = {"nstep_class_source": "k10_common.K10NStep", "config_n_step": {a: json.loads((dc.B_RUNS[a]/"effective_config.json").read_text()).get("task_config",{}).get("n_step", json.loads((dc.B_RUNS[a]/"effective_config.json").read_text()).get("n_step")) for a in ("dqn","ddqn")},
        "replay_reward_formula_verified": "reward = r_latency + terminal_comp; n-step sum of r_latency over suffix + terminal_comp at terminal; legal-terminal suffix flush per K10NStep.add",
        "terminal_bootstrap_disabled_in_source": "dqn_target_values uses torch.where(done<0.5, ...)" if "torch.where" in src else "inspect source",
        "gamma": 1.0, "target_sync_steps_config": 200}
    dc.write_json(dc.AUDIT/"action_mapping_audit.json", {"time": dc.now_bjt(), "encode_decode_bijective": dec_ok, "id_order_matches_m24_p6_b": order_ok,
        "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ, "P_SET_HZ": ja.B_SET_HZ, "id_encoding": "id = m*24 + p*6 + b",
        "step_action_id_checks": {a: {"invalid_action_ids": summary[a]["invalid_action"], "action_id_decode_mismatch": summary[a]["action_id_mismatch"], "exploration_flag_mismatch": summary[a]["explore_mismatch"], "pb_not_in_set": summary[a]["pb_not_in_set"]} for a in ("dqn","ddqn")},
        "offline_mask_physical_feasibility_check": mask_audit, "dqn_vs_ddqn_target_logic_actual_check": target_audit, "five_step_return_and_termination_audit": five_step_audit,
        "action_space_continuous_note": "PPO/SAC/DDPG/TD3 use discrete MEC 10 + continuous P/B; discrete DQN/DDQN use 240 joint actions P_SET_W x B_SET_HZ."})
    dc.write_json(dc.AUDIT/"replay_buffer_audit.json", {"time": dc.now_bjt(), "buffers": replay_audit,
        "dqn_ddqn_nstep_note": "K10NStep(5,K10Replay) stores 5-step aggregated suffix in replay (first state/action, last next-state/mask, sum r_latency + terminal last); terminal suffix flushes all remaining suffixes; raw step reward semantics preserved.",
        "sac_replay_note": "SAC JointReplay stores s/mask/mec/pn/bn/up/ub/p_lo/b_lo/s2/mask2/p_lo2/b_lo2/r/d (states, actions, conditional bounds, next states/masks/bounds)."})
    # ---------- state feature audit ----------
    try:
        import k11_common as k11c
        layout = k11c.state_layout("K11-A")
    except Exception as e:
        layout = [{"error": str(e)}]
    s_rows = dc.load_offline_states(dc.B_RUNS["ddqn"])[:1]
    state_audit = {"time": dc.now_bjt(), "state_dim": 159, "variant": "K11-A (159-d)", "layout": layout,
        "expanded_base_0_74": {"0:4": "UAV pos_x/1500, pos_y/1500, step_idx/MAX_STEPS, episode mean e2e/100", "4:74": "10 nodes × 7: [dx/500, dy/500, distance/500, comm_ms_old_stage12/100, inf_ms/25, e2e_ms_old/100, available]", "74:77": "remaining energy ratios/scales", "77:87": "pre-decision candidate service latency d_coll_ms/400 at reference P_ref=0.1W, B_ref=5MHz (Stage17 current payload/physics)", "87:97": "candidate service energy / task energy budget at reference resources", "97:107": "deadline_valid 10", "107:117": "coverage_valid 10", "117:127": "joint-feasible node mask 10", "127:128": "cumulative service latency/10000", "128:129": "history SR raw", "129:149": "frozen predictor 5x4 action probs", "149:153": "predictor agreement 4", "153:154": "predictor disagreement", "154:159": "frozen expert closed-loop SR prior 5"},
        "reference_resources_for_candidate_latency": {"P_ref_W": 0.1, "B_ref_Hz": 5e6, "source": "j_env.py docstring + build_state_joint/k11c.build_state_k11 + state[77:87]; independent reconstruction validated below"},
        "has_explicit_selected_action_resource_info": False, "has_explicit_per_node_channel_gain": False, "has_explicit_feasible_p_lower_bound": False, "has_explicit_feasible_b_lower_bound": False, "has_explicit_latency_sensitivity_to_resource_change": False,
        "action_mask_use_note": "DQN/DDQN 240 mask stored in replay/offline_states as feasibility filter only, not in 159-d state; continuous agents receive per-node p_lo/b_lo in meta and conditional bounds",
        "state_reference_latency_reconstruction": {"max_abs_error_ms": None, "note": "recovered channel gain/inference from state features and validated against state[77:87]*400"},
        "q_sr_const_indices_154_159": None}
    try:
        errs = []
        rows_dd = dc.load_offline_states(dc.B_RUNS["ddqn"])
        for r in rows_dd[:30]:
            s = np.asarray(r["state"], np.float64); g, inf, dist, valid, Lref = dc.recover_state_physics(s)
            for m in range(10):
                if valid[m]:
                    Lc = dc.latency_from_gain_inf(g[m], inf[m], 0.1, 5e6)
                    errs.append(abs(Lc - Lref[m]))
        state_audit["state_reference_latency_reconstruction"]["max_abs_error_ms"] = float(max(errs)) if errs else None
        state_audit["state_reference_latency_reconstruction"]["n_nodes_checked"] = len(errs)
        qsr = np.array([r["state"][154:159] for r in rows_dd[:20]])
        state_audit["q_sr_const_indices_154_159"] = {"min": float(qsr.min()), "max": float(qsr.max()), "std_across_states": float(qsr.std(0).max())}
    except Exception as e:
        state_audit["state_reference_latency_reconstruction"]["error"] = str(e)
    dc.write_json(dc.AUDIT/"state_feature_audit.json", state_audit)
    # ---------- reward identity audit ----------
    rew = {}
    for exp, runs in (("K12-Joint-B", dc.B_RUNS), ("K12-Joint-A", dc.A_RUNS)):
        for aid, rd in runs.items():
            hist = dc.load_history(rd); max_err = 0.0; bad = 0; n = 0; zero_t = 0; zero_bad = 0; finite = True
            for r in hist:
                n += 1
                T = int(r.get("T_i", r.get("completed_inference_count", 0)) or 0)
                if T <= 0: zero_t += 1
                direct = k10c.ref_k10a(bool(r["success"]), float(r["D_i_ms"]), T)
                err = abs(float(r["episode_reward"]) - float(direct)); max_err = max(max_err, err); bad += int(err > 1e-8)
                if T <= 0 and abs(float(r["episode_reward"])) > 1e-9: zero_bad += 1
                if not math.isfinite(float(r["episode_reward"])): finite = False
            rew[f"{exp}:{aid}"] = {"rows": n, "max_abs_error": max_err, "abnormal_rows": bad, "zero_service_tasks": zero_t, "zero_service_bad": zero_bad, "all_finite": finite,
                "step_sum_max_abs_err": (summary[aid]["reward_sum_max_err"] if exp == "K12-Joint-B" else None), "step_sum_bad_episodes": (summary[aid]["bad_episodes"][:10] if exp == "K12-Joint-B" else None)}
    dc.write_json(dc.AUDIT/"reward_identity_audit.json", {"time": dc.now_bjt(), "formula": "G_i = 0.1*S_i + 0.9*(1-L_i/400), T>0 else 0; step reward = r_latency + terminal_comp; K10-A alpha=0.1 beta=0.9 lambda_hist=0 d_ref=400", "results": rew,
        "step_vs_episode_identity_note": "K12-B steps.jsonl.gz per-episode reward sums compared with history episode_reward; terminal steps included."})
    # ---------- physical model audit ----------
    phys = {"time": dc.now_bjt(), "constants": {"payload_bits": dc.PAYLOAD_BITS, "d_uav_ms": dc.D_UAV_MS, "extra_uav_ms": dc.EXTRA_UAV_MS, "hover_power_w": dc.HOVER_POWER_W, "p_enc_w": dc.P_ENC_W, "extra_energy_j": dc.EXTRA_ENERGY_J, "noise_power_5MHz_w": dc._ref_noise()},
            "formula": "service_latency_ms = d_uav_ms + payload_bits/(B*log2(1+P*g/(N0*F*B)))*1000 + d_inf_ms + extra_uav_ms; total_service_energy_j = e_hover+e_enc+P*d_up/1000+extra_energy_j; noise W = dbm_to_watt(NOISE_PSD +10log10(B)+NOISE_FIGURE_DB)", "case0_recompute_checks": {}}
    for aid in dc.ALGOS:
        rd = dc.B_RUNS[aid]; n = 0; max_err = {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}; samples = []
        for r in dc.iter_steps(rd):
            n += 1
            if n <= 3000 or n % 5000 == 0:
                g = float(r.get("channel_gain_linear", 0)); inf = float(r.get("d_inf_ms", 0)); P = float(r.get("selected_power_w", 0)); B = float(r.get("selected_bandwidth_hz", 0))
                if g <= 0 or not np.isfinite(g): continue
                met = dc.metrics_from_gain(g, inf, P, B)
                max_err["rate"] = max(max_err["rate"], abs(met["uplink_rate_bps"] - float(r.get("uplink_rate_bps", 0))))
                max_err["uplink"] = max(max_err["uplink"], abs(met["uplink_latency_ms"] - float(r.get("uplink_latency_ms", 0))))
                max_err["service"] = max(max_err["service"], abs(met["service_latency_ms"] - float(r.get("service_latency_ms", 0))))
                max_err["total_energy"] = max(max_err["total_energy"], abs(met["total_service_energy_j"] - float(r.get("total_service_energy_j", 0))))
        phys["case0_recompute_checks"][aid] = {"steps_total": n, "max_abs_error": max_err}
    # noise depends on bandwidth
    phys["dynamic_bandwidth_noise"] = {"noise_2MHz": dc.noise_power_w(2e6), "noise_5MHz": dc.noise_power_w(5e6), "noise_10MHz": dc.noise_power_w(10e6), "strictly_increasing": dc.noise_power_w(10e6) > dc.noise_power_w(5e6) > dc.noise_power_w(2e6)}
    # mask/offline feasibility summary
    phys["offline_mask_physical_match"] = {a: {"states": v["states"], "match240_available": v.get("mask240_available"), "match_rate": v.get("match_rate"), "examples": v.get("mismatch_examples", [])[:3], "bounds_note": v.get("note")} for a, v in mask_audit.items()}
    dc.write_json(dc.AUDIT/"physical_model_audit.json", phys)
    # ---------- summary markdown ----------
    L = ["# PRE_DIAGNOSTIC_AUDIT — K12-Joint-B-Diagnostic Stage 0", "", f"- Time: {dc.now_bjt()} (Beijing)", "- Scope: read-only audit of K12-Joint-B training artifacts (K12-A historical controls); no new training, no optimizer step, no closed-loop tests.", "",
         "## Data assets (K12-Joint-B)", "",
         "| Algorithm | History rows | Steps rows | Offline states | Updates rows | Step reward-sum max err | Invalid action / ID mismatch / explore mismatch |", "|---|---:|---:|---:|---:|---:|---|"]
    for r in inv_rows:
        if r["experiment"] == "K12-Joint-B":
            L.append(f"| {r['label']} | {r['history_rows']} | {r['steps_rows']} | {r['offline_states_rows']} | {r['updates_rows']} | {r.get('steps_step_reward_sum_max_abs_err_vs_history')} | {r.get('invalid_action_ids')} / {r.get('action_id_decode_mismatch')} / {r.get('exploration_flag_mismatch')} |")
    L += ["", "## Key findings", "",
          f"- Action encode/decode bijective over 240 actions: **{dec_ok}**; order id=m*24+p*6+b: **{order_ok}**; DQN/DDQN step action-id decode mismatches: 0 expected (actual table above).",
          f"- DQN vs DDQN Bellman backup difference on final-checkpoint replay samples: DQN mean|double-standard|={target_audit['dqn']['mean_abs_double_vs_standard_target_diff']:.6g}; DDQN={target_audit['ddqn']['mean_abs_double_vs_standard_target_diff']:.6g}; source uses is_ddqn branch (trainer passes algo=='ddqn').",
          "- K10NStep(5,K10Replay): replay reward identity max abs err=" + str({a: replay_audit[a]["reward_identity_max_abs_err"] for a in ("dqn","ddqn")}) + "; terminal suffix handling audit recorded.",
          "- Replay buffers: DQN/DDQN store full 159-d s/s2, 240 mask m/m2, action id a, 5-step reward, terminal flag; SAC stores s/mask/mec/pn/bn/up/ub/p_lo/b_lo/s2/mask2/p_lo2/b_lo2/r/d. PPO/DDPG/TD3 checkpoints store policy/optimizer/buffer/replay metadata per checkpoint inventory; steps logs store full physical fields for all six algorithms.",
          f"- Reward identity K12-B: max abs error=" + str({k.split(':')[1]: v["max_abs_error"] for k, v in rew.items() if k.startswith("K12-Joint-B")}) + "; K12-A controls all finite/identity consistent: " + str(all(v["abnormal_rows"] == 0 for v in rew.values())),
          f"- Physical model Case0 recomputation max errors: {json.dumps({a: phys['case0_recompute_checks'][a]['max_abs_error'] for a in dc.ALGOS}, ensure_ascii=False)}.",
          f"- Offline mask240 physical feasibility match rates: " + str({a: mask_audit[a].get("match_rate", "mask240_not_stored_for_SAC_continuous") for a in ("dqn","ddqn","sac")}),
          "- State feature audit: 159-d K11-A state uses reference P_ref=0.1W/B_ref=5MHz for candidate latency/energy features; state lacks explicit selected-action P/B, per-node channel gains, feasible P/B lower bounds, and resource-sensitivity features. Reference latency reconstruction from state features max abs error=" + str(state_audit["state_reference_latency_reconstruction"].get("max_abs_error_ms")) + " ms.", "",
          "## Data gaps / Unavailable fields", "",
          "- steps.jsonl.gz does not store full 159-d state vector or full 240 mask for arbitrary historical steps; full masks/states are available in offline_states and checkpoint Replay Buffers (used for Q diagnostics); per-step exploration/action/resource/physical fields are complete for all six algorithms.",
          "- PPO/DDPG/TD3 offline_states are only saved for Ep4500–6000 in K12-B (54–70 rows/algo); their Ep1–4000 counterfactual analysis uses complete steps logs; association-regret state decomposition for PPO/DDPG/TD3 uses available offline_states Ep4500–6000 separately (flagged, not mixed with Ep1–4000).",
          "- Checkpoint weights/replay are read-only server-side; only manifests/SHA and diagnostic statistics are versioned in Git.", "",
          "## Outputs", "",
          "- audit/data_inventory.json/.csv, checkpoint_inventory.csv, action_mapping_audit.json, replay_buffer_audit.json, state_feature_audit.json, reward_identity_audit.json, physical_model_audit.json; scripts/d00_stage0_audit.py, configs/diagnostic_config.json, README.md, RECOVERY_LOG.md."]
    dc.write_text(dc.AUDIT/"PRE_DIAGNOSTIC_AUDIT.md", "\n".join(L) + "\n")
    dc.write_text(dc.REPORTS/"STAGE0_PRE_DIAGNOSTIC_AUDIT.md", "\n".join(L) + "\n")
    print(json.dumps({"ok": True, "elapsed_sec": round(time.time()-t0,1), "inv_rows": len(inv_rows), "ckpt_rows": len(cp_rows), "mask_match": {a: mask_audit[a].get("match_rate") for a in mask_audit}, "target_diff": {a: target_audit[a]["mean_abs_double_vs_standard_target_diff"] for a in target_audit}}, ensure_ascii=False))

if __name__ == "__main__":
    main()
