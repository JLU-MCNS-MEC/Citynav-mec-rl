#!/usr/bin/env python3
"""Deterministic read-only replay of selected historical H2 episodes through original environment:
- collect full multimodal states + five frozen expert true actions (diagnosis 4)
- validate reconstructed 159-state/reward/energy/nav against historical replay/step logs
- perform isolated env clones for original-action self-consistency and same-expert counterfactual next-state construction (diagnosis 5 A-subset)
No training, no policy changes, no new closed-loop trajectories (only historical action replay)."""
from __future__ import annotations
import argparse, copy, gzip, json, math, sys, time
from pathlib import Path
from collections import defaultdict, deque
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp
import j_env as je, j_action as ja, k11_common as k11c
import train17c as base


CLONE_ATTRS = ["pos", "yaw", "step_idx", "done", "success", "failure", "collision", "oob", "stop_dist", "min_dist",
               "n_forward", "hist", "episode_e2e", "belief", "step_records", "model_selection", "service_attempt_count",
               "completed_inference_count", "executed_navigation_action_count", "remaining_energy_j", "cumulative_energy_j",
               "cumulative_coll_latency_ms", "terminated_reason", "constraint_failure", "energy_budget_j",
               "deadline_violation_count", "energy_budget_violation_count", "invalid_mec_action_count", "last_joint_step",
               "joint_info_cache", "steps"]


def clone_env_state(env):
    ec = copy.copy(env)
    for a in CLONE_ATTRS:
        if hasattr(env, a):
            try: setattr(ec, a, copy.deepcopy(getattr(env, a)))
            except Exception: setattr(ec, a, getattr(env, a))
    ec._percept_cache = env._percept_cache  # read-only shared percept cache
    return ec


def snapshot_orig(env):
    return {"pos": env.pos.copy(), "yaw": float(env.yaw), "step_idx": int(env.step_idx), "remaining_energy_j": float(env.remaining_energy_j),
            "cumulative_energy_j": float(env.cumulative_energy_j), "cumulative_coll_latency_ms": float(env.cumulative_coll_latency_ms),
            "hist_len": [len(h) for h in env.hist], "done": bool(env.done), "belief_last": (None if getattr(env.belief, "last_accept", None) is None else np.asarray(env.belief.last_accept).copy())}


def compare_orig(snap, env):
    out = {"pos_max_diff": float(np.max(np.abs(snap["pos"] - env.pos))), "yaw_diff": abs(snap["yaw"] - float(env.yaw)),
           "step_idx_diff": abs(snap["step_idx"] - int(env.step_idx)), "rem_diff": abs(snap["remaining_energy_j"] - float(env.remaining_energy_j)),
           "cum_energy_diff": abs(snap["cumulative_energy_j"] - float(env.cumulative_energy_j)),
           "cum_lat_diff": abs(snap["cumulative_coll_latency_ms"] - float(env.cumulative_coll_latency_ms)),
           "hist_len_diff": sum(abs(a - len(h)) for a, h in zip(snap["hist_len"], env.hist)),
           "done_diff": int(snap["done"] != bool(env.done))}
    out["unchanged"] = all(v == 0 for v in out.values())
    return out


def state_group_diff(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32); d = np.abs(a - b)
    groups = {"base_0_74": (0, 74), "energy_74_77": (74, 77), "cand_77_127": (77, 127), "cum_sr_127_129": (127, 129),
              "predictor_129_154": (129, 154), "quality_154_159": (154, 159)}
    out = {"max_abs_diff_all": float(d.max()), "n_changed_gt_1e-6_all": int((d > 1e-6).sum())}
    for k, (lo, hi) in groups.items():
        out[k + "_max_abs_diff"] = float(d[lo:hi].max()); out[k + "_n_changed_gt_1e-6"] = int((d[lo:hi] > 1e-6).sum())
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", required=True); ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, default=3)
    args = ap.parse_args(); dc.ensure_dirs()
    sel = dc.read_json(dc.CACHE / "selected_episodes.json", {}) or {}
    eps_all = [int(e) for e in sel.get("selected_set", [])]
    assigned = [e for i, e in enumerate(eps_all) if i % args.nshards == args.shard]
    outdir = dc.CACHE / "replay_experts"; outdir.mkdir(parents=True, exist_ok=True)
    stat_path = outdir / f"worker_{args.shard}_status.json"
    dc.write_json_atomic(stat_path, {"time": dc.now_bjt(), "shard": args.shard, "device": args.device, "assigned": assigned, "status": "starting"})
    t0 = time.time()
    mapping, _ = dc.load_mapping(); tasks = dc.load_tasks(); hist = dc.load_history("h2")
    # step rows for assigned eps
    rows_by_ep = defaultdict(list)
    with gzip.open(dc.steps_path("h2"), "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            r = json.loads(ln); ep = int(r["episode"])
            if ep in assigned: rows_by_ep[ep].append(r)
    for ep in rows_by_ep: rows_by_ep[ep].sort(key=lambda r: int(r["step"]))
    # cached replay states/offsets for validation
    cdir = dc.CACHE / "h2_full"; cs = np.load(cdir / "s.npy", mmap_mode="r"); cmeta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    ep_arr = cmeta["episode"].astype(int); step_arr = cmeta["step"].astype(int)
    offsets = {}
    for e in assigned:
        ix = np.flatnonzero(ep_arr == e); offsets[e] = (int(ix[0]), int(ix[-1]) + 1)
    print(f"[shard {args.shard}] assigned {len(assigned)} eps, rows {sum(len(v) for v in rows_by_ep.values())}; loading env...", flush=True)
    env, env_cfg0, pool, ctx, q_sr, q_f1, qt = je.make_joint_env(args.device)
    for k in ("J1A_M", "J1BC_M"):
        assert ctx.sha.get(k) == dc.CONFIG["training_data"]["predictor_sha"][k], f"predictor sha mismatch {k}"
    print(f"[shard {args.shard}] env loaded in {time.time()-t0:.1f}s", flush=True)
    # storage
    states = []; masks = []; plos = []; blos = []; rems = []; act_nodes = []; act_P = []; act_B = []; navs = []; xacts = []
    eps_arr = []; steps_arr = []; tasks_arr = []; maps_arr = []; exp_sel_names = []
    cf_records = []; cf_s2_orig = []; cf_s2_cf = []
    summary = {"shard": args.shard, "device": args.device, "episodes": {}, "state_max_abs_diff": 0.0, "reward_max_abs_diff": 0.0,
               "latency_max_abs_diff": 0.0, "remaining_energy_max_abs_diff": 0.0, "nav_action_mismatches": 0, "expert_action_mismatches": 0,
               "terminal_mismatches": 0, "cf_total_sampled": 0, "cf_feasible": 0, "cf_infeasible": 0, "clone_self_consistency_n": 0,
               "clone_orig_state_max_abs_diff": 0.0, "clone_orig_reward_max_abs_diff": 0.0, "original_pollution_events": 0, "errors": []}
    for ia, ep in enumerate(assigned):
        t_ep = time.time(); mrow = mapping[ep]; task = tasks[int(mrow["task_order"])]
        rows = rows_by_ep[ep]
        reward = k11c.make_k11_reward()
        for rr in hist[:ep - 1][-100:]: reward.end_episode(bool(rr["success"]))
        env.start(task); env.clear_cache(); sr = reward.begin_episode(); percept = env.perceive()
        s, meta = je.build_state_joint(env, env_cfg0, reward, percept, ctx, q_sr, q_f1); env.prepare(percept)
        ep_stat = {"n_steps": 0, "state_max_abs_diff": 0.0, "reward_max_abs_diff": 0.0, "latency_max_abs_diff": 0.0, "remaining_energy_max_abs_diff": 0.0, "nav_mismatch": 0, "expert_mismatch": 0}
        for k, r in enumerate(rows):
            st = int(r["step"])
            # cached state validation
            off0, off1 = offsets[ep]; gi = off0 + (st - 1)
            if gi >= off1 or int(ep_arr[gi]) != ep or int(step_arr[gi]) != st:
                summary["errors"].append(f"offset mismatch ep{ep} st{st}"); break
            sdiff = float(np.max(np.abs(np.asarray(s, np.float32) - np.asarray(cs[gi], np.float32))))
            ep_stat["state_max_abs_diff"] = max(ep_stat["state_max_abs_diff"], sdiff); summary["state_max_abs_diff"] = max(summary["state_max_abs_diff"], sdiff)
            # five expert true actions on current percept
            acts = []
            for node_rep in range(5):
                dec = env.decide(node_rep, percept)
                acts.append(int(dec["nav_action"]))
            sel_name = str(r["selected_expert"]); sel_idx = dp.MODEL_INDEX[sel_name]
            if acts[sel_idx] != int(r["navigation_action"]):
                ep_stat["expert_mismatch"] += 1; summary["expert_action_mismatches"] += 1
            m = int(r["selected_mec"]); P = float(r["selected_power_w"]); B = float(r["selected_bandwidth_hz"])
            info = env.joint_node_info()
            # record current state/metadata
            states.append(np.asarray(s, np.float32).copy()); masks.append(np.asarray(meta["joint_info"]["node_mask"], np.float32).copy())
            plos.append(np.asarray(meta["joint_info"]["p_lo"], np.float32).copy()); blos.append(np.asarray(meta["joint_info"]["b_lo"], np.float32).copy())
            rems.append(float(env.remaining_energy_j)); act_nodes.append(m); act_P.append(P); act_B.append(B)
            navs.append(int(r["navigation_action"])); xacts.append(np.asarray(acts, np.int16).copy())
            eps_arr.append(ep); steps_arr.append(st); tasks_arr.append(str(mrow["task_id"])); maps_arr.append(str(mrow["map"])); exp_sel_names.append(sel_name)
            # counterfactual clone sample
            sample_cf = (k == 0 or k == len(rows) - 1 or k % 8 == 0)
            action_meta = {"u_P": float(r["normalized_power_action"]), "u_B": float(r["normalized_bandwidth_action"]),
                           "raw_policy_output": r.get("raw_policy_output"), "exploration_flag": bool(r["exploration_flag"]), "policy_entropy": r.get("policy_entropy"), "action_id": r.get("action_id")}
            pending_cf = None; next_percept_ready = None; next_s_ready = None; next_meta_ready = None
            if sample_cf:
                summary["cf_total_sampled"] += 1
                mj = (m + 5) % 10; bj = info["bounds"][mj]; dj = float(bj["distance_m"]); mtj = bj["model_type"]
                metj = env.phys.metrics(dj, mtj, P, B) if bj.get("coverage_valid", True) else None
                feas_cf = bool(bj.get("feasible", False) and metj is not None and metj["service_latency_ms"] <= env.phys.d_max_ms + 1e-9 and metj["total_service_energy_j"] <= float(env.remaining_energy_j) + 1e-9
                               and P >= ja.P_MIN_W - 1e-12 and P <= ja.P_MAX_W + 1e-12 and B >= ja.B_MIN_HZ - 1.0 and B <= ja.B_MAX_HZ + 1.0)
                if not feas_cf:
                    summary["cf_infeasible"] += 1
                    cf_records.append({"episode": ep, "step": st, "orig_node": m, "cf_node": mj, "feasible": False, "reason": "fixed_resource_infeasible_cf"})
                else:
                    summary["cf_feasible"] += 1
                    snap = snapshot_orig(env)
                    # clone original-action self consistency
                    try:
                        ec0 = clone_env_state(env); ec0._percept_cache = percept; rc0 = copy.deepcopy(reward)
                        _, done0, _ = ec0.step_joint(m, P, B, action_meta)
                        nd0 = float(ec0.cumulative_coll_latency_ms); nt0 = int(ec0.completed_inference_count)
                        r0, _, _, _ = rc0.step(nd0, nt0, bool(done0), bool(ec0.success))
                        ec0.clear_cache(); pc0 = ec0.perceive(); s2_0, meta2_0 = je.build_state_joint(ec0, env_cfg0, rc0, pc0, ctx, q_sr, q_f1)
                        self_ok = True; self_reward_err = None; self_s2 = s2_0
                        self_nav = int((ec0.last_joint_step or {}).get("navigation_action", -1))
                    except Exception as e:
                        self_ok = False; self_reward_err = f"{type(e).__name__}: {e}"; self_nav = None; self_s2 = None
                    # clone counterfactual action
                    try:
                        ec = clone_env_state(env); ec._percept_cache = percept; rc = copy.deepcopy(reward)
                        meta_cf = dict(action_meta); meta_cf["exploration_flag"] = False; meta_cf["raw_policy_output"] = {"counterfactual": True, "orig_node": m, "cf_node": mj}
                        _, done_cf, _ = ec.step_joint(mj, P, B, meta_cf)
                        nd_cf = float(ec.cumulative_coll_latency_ms); nt_cf = int(ec.completed_inference_count)
                        r_cf, _, _, _ = rc.step(nd_cf, nt_cf, bool(done_cf), bool(ec.success))
                        ec.clear_cache(); pcf = ec.perceive(); s2_cf, meta2_cf = je.build_state_joint(ec, env_cfg0, rc, pcf, ctx, q_sr, q_f1)
                        cf_ok = True; cf_err = None; cf_nav = int((ec.last_joint_step or {}).get("navigation_action", -1))
                        cf_rem_after = float(ec.remaining_energy_j); cf_energy_step = float((ec.last_joint_step or {}).get("total_service_energy_j", 0.0))
                    except Exception as e:
                        cf_ok = False; cf_err = f"{type(e).__name__}: {e}"; cf_nav = None; s2_cf = None; done_cf = None; r_cf = None; nd_cf = None; cf_rem_after = None; cf_energy_step = None
                    poll = compare_orig(snap, env)
                    if not poll["unchanged"]: summary["original_pollution_events"] += 1
                    cf_records.append({"episode": ep, "step": st, "orig_node": m, "cf_node": mj, "expert": dp.NODE_MODEL_NAMES[m], "feasible": True,
                                       "P_w": P, "B_hz": B, "cf_ok": cf_ok, "cf_error": cf_err, "self_ok": self_ok, "self_error": self_reward_err, "self_nav": self_nav,
                                       "orig_nav": int(r["navigation_action"]), "cf_nav": cf_nav, "pollution": poll,
                                       "orig_service_latency_ms": float(r["service_latency_ms"]), "cf_service_latency_ms": (float(metj["service_latency_ms"]) if metj else None),
                                       "cf_uplink_latency_ms": (float(metj["uplink_latency_ms"]) if metj else None), "cf_mec_inf_ms": (float(metj["mec_inference_latency_ms"]) if metj else None),
                                       "cf_service_energy_j": (float(metj["total_service_energy_j"]) if metj else None),
                                       "orig_step_energy_j": float(r["remaining_energy_before_j"]) - float(r["remaining_energy_j"]),
                                       "cf_remaining_after_j": cf_rem_after, "done_cf": done_cf, "delta_latency_ms": (float(metj["service_latency_ms"]) - float(r["service_latency_ms"]) if metj else None),
                                       "has_s2_cf": bool(s2_cf is not None)})
                    pending_cf = {"idx": len(cf_records) - 1, "self_ok": bool(self_ok), "s2_0": (s2_0 if self_ok else None),
                                  "s2_cf": (s2_cf if cf_ok else None), "done_cf": (bool(done_cf) if cf_ok and done_cf is not None else None),
                                  "r_cf": (float(r_cf) if cf_ok and r_cf is not None else None), "cf_rem_after": cf_rem_after,
                                  "meta2_cf": (meta2_cf if cf_ok and s2_cf is not None else None),
                                  "r0": (float(r0) if self_ok else None), "done0": (bool(done0) if self_ok else None)}
                    # execute original step
            env.prepare(percept)
            prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
            _, done, _ = env.step_joint(m, P, B, action_meta)
            new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
            js = env.last_joint_step or {}
            rstep, _, _, _ = reward.step(new_d, new_t, bool(done), bool(env.success))
            lat_diff = abs(float(js.get("service_latency_ms", float("nan"))) - float(r["service_latency_ms"]))
            rew_diff = abs(float(rstep) - float(r["reward"]))
            rem_diff = abs(float(env.remaining_energy_j) - float(r["remaining_energy_j"]))
            ep_stat["latency_max_abs_diff"] = max(ep_stat["latency_max_abs_diff"], lat_diff); summary["latency_max_abs_diff"] = max(summary["latency_max_abs_diff"], lat_diff)
            ep_stat["reward_max_abs_diff"] = max(ep_stat["reward_max_abs_diff"], rew_diff); summary["reward_max_abs_diff"] = max(summary["reward_max_abs_diff"], rew_diff)
            ep_stat["remaining_energy_max_abs_diff"] = max(ep_stat["remaining_energy_max_abs_diff"], rem_diff); summary["remaining_energy_max_abs_diff"] = max(summary["remaining_energy_max_abs_diff"], rem_diff)
            if int(js.get("navigation_action", -1)) != int(r["navigation_action"]):
                ep_stat["nav_mismatch"] += 1; summary["nav_action_mismatches"] += 1
            if bool(done) != bool(r["terminal"]):
                summary["terminal_mismatches"] += 1
            if pending_cf is not None:
                idx_p = pending_cf["idx"]; rec_p = cf_records[idx_p]
                if pending_cf["self_ok"]:
                    summary["clone_self_consistency_n"] += 1
                    if pending_cf["r0"] is not None:
                        rdiff = abs(float(rstep) - pending_cf["r0"]); rec_p["clone_orig_reward_abs_diff"] = rdiff
                        summary["clone_orig_reward_max_abs_diff"] = max(summary["clone_orig_reward_max_abs_diff"], rdiff)
                    rec_p["clone_orig_done_match"] = bool(pending_cf["done0"] == bool(done)) if pending_cf["done0"] is not None else None
                if not done:
                    env.clear_cache(); percept2 = env.perceive(); s2_orig, meta2_orig = je.build_state_joint(env, env_cfg0, reward, percept2, ctx, q_sr, q_f1); env.prepare(percept2)
                    next_percept_ready = percept2; next_s_ready = s2_orig; next_meta_ready = meta2_orig
                    if pending_cf["self_ok"] and pending_cf["s2_0"] is not None:
                        cdiff = float(np.max(np.abs(np.asarray(s2_orig, np.float32) - np.asarray(pending_cf["s2_0"], np.float32))))
                        rec_p["clone_orig_s2_max_abs_diff"] = cdiff; rec_p["orig_next_s2_available"] = True
                        summary["clone_orig_state_max_abs_diff"] = max(summary["clone_orig_state_max_abs_diff"], cdiff)
                    else:
                        rec_p["orig_next_s2_available"] = True
                    if pending_cf["s2_cf"] is not None:
                        s2_cf = pending_cf["s2_cf"]; meta2_cf = pending_cf["meta2_cf"]
                        rec_p["next_state_diff"] = state_group_diff(s2_orig, s2_cf)
                        rec_p["s2_orig_vs_cf_max_abs_diff"] = rec_p["next_state_diff"]["max_abs_diff_all"]
                        rec_p["orig_reward_step"] = float(rstep); rec_p["cf_reward_step"] = pending_cf["r_cf"]
                        rec_p["delta_reward_step"] = (pending_cf["r_cf"] - float(rstep)) if pending_cf["r_cf"] is not None else None
                        rec_p["orig_remaining_after_j"] = float(env.remaining_energy_j)
                        rec_p["delta_remaining_energy_j"] = (pending_cf["cf_rem_after"] - float(env.remaining_energy_j)) if pending_cf["cf_rem_after"] is not None else None
                        rec_p["orig_done"] = bool(done); rec_p["cf_done"] = pending_cf["done_cf"]
                        rec_p["next_mask_orig_sum"] = int(meta2_orig["joint_info"]["node_mask"].sum())
                        rec_p["next_mask_cf_sum"] = int(meta2_cf["joint_info"]["node_mask"].sum()) if meta2_cf is not None else None
                        rec_p["next_mask_changed_nodes"] = int(np.sum(np.abs(np.asarray(meta2_orig["joint_info"]["node_mask"], np.int64) - np.asarray(meta2_cf["joint_info"]["node_mask"], np.int64)) > 0)) if meta2_cf is not None else None
                        cf_s2_orig.append(np.asarray(s2_orig, np.float32).copy()); cf_s2_cf.append(np.asarray(s2_cf, np.float32).copy())
                else:
                    rec_p["orig_next_s2_available"] = False; rec_p["orig_terminal"] = True
            ep_stat["n_steps"] += 1
            if done:
                if k != len(rows) - 1:
                    summary["errors"].append(f"done before last row ep{ep} k{k}/{len(rows)}")
                break
            if next_percept_ready is not None:
                percept = next_percept_ready; s = next_s_ready; meta = next_meta_ready
            else:
                env.clear_cache(); percept = env.perceive(); s, meta = je.build_state_joint(env, env_cfg0, reward, percept, ctx, q_sr, q_f1); env.prepare(percept)
        summary["episodes"][str(ep)] = {**ep_stat, "elapsed_sec": time.time() - t_ep}
        dc.write_json_atomic(stat_path, {"time": dc.now_bjt(), "shard": args.shard, "device": args.device, "status": "running", "n_episodes_done": ia + 1,
                                         "n_episodes_total": len(assigned), "n_states": len(states), "n_cf": len(cf_records), "elapsed_sec": time.time() - t0})
        print(f"[shard {args.shard}] ep{ep} done states={len(states)} cf={len(cf_records)} state_maxdiff={ep_stat['state_max_abs_diff']:.2e} rew_maxdiff={ep_stat['reward_max_abs_diff']:.2e} t={time.time()-t_ep:.1f}s", flush=True)
    # save worker npz
    npz_path = outdir / f"worker_{args.shard}_states.npz"
    np.savez_compressed(npz_path, states=np.asarray(states, np.float32), masks=np.asarray(masks, np.float32), p_lo=np.asarray(plos, np.float32), b_lo=np.asarray(blos, np.float32),
                        remaining=np.asarray(rems, np.float64), selected_mec=np.asarray(act_nodes, np.int16), selected_P=np.asarray(act_P, np.float64),
                        selected_B=np.asarray(act_B, np.float64), nav_action=np.asarray(navs, np.int16), expert_actions=np.asarray(xacts, np.int16),
                        episode=np.asarray(eps_arr, np.int32), step=np.asarray(steps_arr, np.int16))
    strings_path = outdir / f"worker_{args.shard}_strings.jsonl.gz"
    with gzip.open(strings_path, "wt", encoding="utf-8") as f:
        for i in range(len(eps_arr)):
            f.write(json.dumps({"episode": int(eps_arr[i]), "step": int(steps_arr[i]), "task_id": tasks_arr[i], "map": maps_arr[i], "selected_expert": exp_sel_names[i]}) + "\n")
    cf_path = outdir / f"worker_{args.shard}_cf.jsonl.gz"
    with gzip.open(cf_path, "wt", encoding="utf-8") as f:
        for rec in cf_records: f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    if cf_s2_cf:
        np.savez_compressed(outdir / f"worker_{args.shard}_cf_s2.npz", cf_s2=np.asarray(cf_s2_cf, np.float32), orig_s2=np.asarray(cf_s2_orig, np.float32) if cf_s2_orig else np.zeros((0, 159), np.float32))
    summary.update({"elapsed_sec": time.time() - t0, "n_states": int(len(states)), "n_cf_records": len(cf_records),
                    "files": {p.name: {"bytes": p.stat().st_size, "sha256": dc.sha256_file(p)} for p in [npz_path, strings_path, cf_path]}})
    dc.write_json_atomic(outdir / f"worker_{args.shard}_summary.json", summary)
    dc.write_json_atomic(stat_path, {"time": dc.now_bjt(), "shard": args.shard, "device": args.device, "status": "completed", "n_states": len(states), "n_cf": len(cf_records), "elapsed_sec": time.time() - t0})
    print(json.dumps({k: summary[k] for k in ("shard", "device", "n_states", "n_cf_records", "state_max_abs_diff", "reward_max_abs_diff", "latency_max_abs_diff",
                                              "remaining_energy_max_abs_diff", "nav_action_mismatches", "expert_action_mismatches", "terminal_mismatches",
                                              "cf_total_sampled", "cf_feasible", "cf_infeasible", "clone_self_consistency_n", "clone_orig_state_max_abs_diff", "original_pollution_events", "errors")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
