#!/usr/bin/env python3
"""K11-E closed-loop worker: baseline rich step-level diagnostics and SEML
(Same-Expert Minimum-Latency Correction) full Dev-300 closed-loop evaluation."""
from __future__ import annotations
import argparse, fcntl, gzip, hashlib, json, math, os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
import k11_common as kc
import ext_common as ec
import ext_eval_worker as ew
import k_common as kcenv
import train17c as base
from updates_p9 import act_p9
from k10_common import ref_k10a, sr_estimate, D_REF_MS, K10_ALPHA, K10_BETA
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file

TIE_TOL = kd.SAME_EXPERT_TIE_TOL_MS


def _f(x):
    return float(x)


def _tolist(x):
    return np.asarray(x, dtype=np.float64).reshape(-1).tolist() if x is not None else None


def policy_forward_debug(algo, ag, s, mask, device):
    """Exact deterministic policy outputs on state s; returns action + debug dict."""
    st = torch.as_tensor(np.asarray(s, np.float64)[None], dtype=torch.float32, device=device)
    mk = torch.as_tensor(np.asarray(mask, np.float64)[None], dtype=torch.float32, device=device)
    fm = np.asarray(mask) > 0.5
    d = {}
    with torch.no_grad():
        if algo == "dqn":
            q = ag["q"](st)[0].detach().cpu().numpy().astype(np.float64)
            qm = q.copy(); qm[~fm] = -1e18
            a = int(np.argmax(qm))
            order = np.argsort(-qm)
            feas_rank = int(np.where(order == a)[0][0]) if fm[a] else None
            feas_sorted = [int(i) for i in order if fm[i]]
            d = {"raw_q": q.tolist(), "masked_q": qm.tolist(), "top1_q": float(qm[order[0]]),
                 "top2_q": float(qm[order[1]]) if len(order) > 1 else None,
                 "top1_action": int(order[0]), "top2_action": int(order[1]) if len(order) > 1 else None,
                 "top1_top2_gap": float(qm[order[0]] - qm[order[1]]) if len(order) > 1 else None,
                 "action_rank": feas_rank, "action_score": float(q[a]) if fm[a] else None,
                 "feasible_sorted_actions": feas_sorted}
        elif algo == "ppo":
            logits, val = ag["ac"](st)
            lg = logits[0].detach().cpu().numpy().astype(np.float64)
            p = base.masked_softmax(logits, mk)[0].detach().cpu().numpy().astype(np.float64)
            valid = p > 0
            ent = float(-np.sum(p[valid] * np.log(p[valid] + 1e-12)))
            a = int(np.argmax(p))
            order = np.argsort(-p)
            d = {"raw_logits": lg.tolist(), "masked_probs": p.tolist(), "entropy": ent,
                 "value_prediction": float(val[0].detach().cpu()), "top1_prob": float(p[order[0]]),
                 "top2_prob": float(p[order[1]]) if len(order) > 1 else None,
                 "top1_top2_gap": float(p[order[0]] - p[order[1]]) if len(order) > 1 else None,
                 "top1_action": int(order[0]), "top2_action": int(order[1]) if len(order) > 1 else None,
                 "action_rank": int(np.where(order == a)[0][0]), "action_score": float(lg[a])}
        elif algo == "sac":
            logits, _ = ag["ac"](st)
            lg = logits[0].detach().cpu().numpy().astype(np.float64)
            p = base.masked_softmax(logits, mk)[0].detach().cpu().numpy().astype(np.float64)
            q1 = ag["q1"](st)[0].detach().cpu().numpy().astype(np.float64)
            q2 = ag["q2"](st)[0].detach().cpu().numpy().astype(np.float64)
            qmin = np.minimum(q1, q2); qmin_m = qmin.copy(); qmin_m[~fm] = -1e18
            valid = p > 0
            ent = float(-np.sum(p[valid] * np.log(p[valid] + 1e-12)))
            a = int(np.argmax(p)); order = np.argsort(-p)
            qa = int(np.argmax(qmin_m))
            d = {"raw_logits": lg.tolist(), "masked_probs": p.tolist(), "q1": q1.tolist(), "q2": q2.tolist(),
                 "min_q": qmin.tolist(), "entropy": ent, "policy_action": a, "min_q_argmax": qa,
                 "actor_q_agree": bool(a == qa), "top1_prob": float(p[order[0]]),
                 "top2_prob": float(p[order[1]]) if len(order) > 1 else None,
                 "top1_top2_gap": float(p[order[0]] - p[order[1]]) if len(order) > 1 else None,
                 "top1_action": int(order[0]), "top2_action": int(order[1]) if len(order) > 1 else None,
                 "action_rank": int(np.where(order == a)[0][0]), "action_score": float(lg[a])}
        elif algo == "ddpg":
            lg_t, _ = ag["pi"](st)
            lg = lg_t[0].detach().cpu().numpy().astype(np.float64)
            p = base.masked_softmax(lg_t, mk)[0].detach().cpu().numpy().astype(np.float64)
            q = ag["q"](st)[0].detach().cpu().numpy().astype(np.float64)
            qm = q.copy(); qm[~fm] = -1e18
            a = base.masked_argmax(lg, mask)
            qa = int(np.argmax(qm)); order = np.argsort(-qm)
            d = {"actor_logits": lg.tolist(), "masked_probs": p.tolist(), "critic_q": q.tolist(),
                 "masked_critic_q": qm.tolist(), "policy_action": a, "critic_argmax": qa,
                 "actor_critic_agree": bool(a == qa),
                 "actor_q_selected": float(q[a]), "critic_q_max": float(qm[qa]),
                 "actor_q_gap": float(qm[qa] - q[a]),
                 "top1_action": int(order[0]), "top2_action": int(order[1]) if len(order) > 1 else None,
                 "action_rank": int(np.where(order == a)[0][0]), "action_score": float(lg[a])}
        elif algo == "td3":
            lg_t, _ = ag["pi"](st)
            lg = lg_t[0].detach().cpu().numpy().astype(np.float64)
            p = base.masked_softmax(lg_t, mk)[0].detach().cpu().numpy().astype(np.float64)
            q1 = ag["q1"](st)[0].detach().cpu().numpy().astype(np.float64)
            q2 = ag["q2"](st)[0].detach().cpu().numpy().astype(np.float64)
            qmin = np.minimum(q1, q2); qmin_m = qmin.copy(); qmin_m[~fm] = -1e18
            a = base.masked_argmax(lg, mask)
            qa = int(np.argmax(qmin_m)); order = np.argsort(-qmin_m)
            d = {"actor_logits": lg.tolist(), "masked_probs": p.tolist(), "q1": q1.tolist(), "q2": q2.tolist(),
                 "min_q": qmin.tolist(), "masked_min_q": qmin_m.tolist(), "policy_action": a,
                 "min_q_argmax": qa, "actor_critic_agree": bool(a == qa),
                 "actor_q_selected": float(qmin[a]), "critic_q_max": float(qmin_m[qa]),
                 "actor_q_gap": float(qmin_m[qa] - qmin[a]),
                 "top1_action": int(qa), "top2_action": int(order[1]) if len(order) > 1 else None,
                 "action_rank": int(np.where(order == a)[0][0]), "action_score": float(lg[a])}
    return a, d


def seml_choose(rows, raw_action):
    raw_row = rows[int(raw_action)]
    expert = raw_row["model_type"]
    feas_same = [i for i, r in enumerate(rows) if r["feasible"] and r["model_type"] == expert]
    d_raw = float(raw_row["latency"]["d_coll_ms"])
    d_min = min(float(rows[i]["latency"]["d_coll_ms"]) for i in feas_same)
    # tie tolerance: preserve raw action if within tolerance of min
    if d_raw <= d_min + TIE_TOL:
        return int(raw_action), int(raw_action), False, d_min, feas_same
    best = None; best_d = None
    for i in feas_same:
        di = float(rows[i]["latency"]["d_coll_ms"])
        if best_d is None or di < best_d:
            best_d = di; best = i
    return int(best), int(raw_action), True, d_min, feas_same


def candidate_log_block(rows, metrics, prior_values, pos, enc_ms=0.0):
    out = []
    for i, r in enumerate(rows):
        m = metrics[i]
        lat = r["latency"]
        dx = float(m.node.get("x", 0.0) - float(pos[0]))
        dy = float(m.node.get("y", 0.0) - float(pos[1]))
        out.append({
            "node_index": int(i), "gbs_id": r["gbs_id"], "model_type": r["model_type"],
            "expert_quality_sr": float(prior_values[r["model_type"]]),
            "relative_position_m": [dx, dy],
            "distance_m": float(r["distance_m"]),
            "uplink_latency_ms": float(lat["d_up_ms"]),
            "downlink_latency_ms": float(lat.get("d_down_ms", 0.0)),
            "inference_latency_ms": float(lat["d_inf_ms"]),
            "uav_latency_ms": float(lat["d_uav_total_ms"]),
            "actual_service_latency_ms": float(lat["d_coll_ms"]),
            "legacy_communication_latency_ms": float(m.comm_ms),
            "legacy_inference_latency_ms": float(m.inf_ms),
            "legacy_e2e_latency_ms": float(m.e2e_ms),
            "legacy_encoder_ms": float(enc_ms),
            "new_communication_latency_ms": float(lat["d_up_ms"] + lat.get("d_down_ms", 0.0)),
            "candidate_service_energy_j": float(r["service_energy_j"]),
            "coverage_valid": bool(r["coverage_valid"]), "deadline_valid": bool(r["deadline_valid"]),
            "energy_valid": bool(r["energy_valid"]), "feasible": bool(r["feasible"]),
            "d3d_m": float(lat.get("d_3d_m", 0.0)), "elevation_deg": float(lat.get("elevation_deg", 0.0)),
            "uplink_rate_bps": float(lat.get("uplink_rate_bps", 0.0)),
            "uplink_payload_bits": float(lat.get("uplink_payload_bits", 0.0)),
        })
    return out


def expert_counts(env):
    ex = {k: 0 for k in kcenv.TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex


def run_task(env, env_cfg, reward, ctx, ag, algo, mode, device, task, rng, q_sr, q_f1, prior_values, step_fh, task_order_idx):
    env.start(task); env.clear_cache()
    sr_base = reward.begin_episode()
    hist_before = float(reward.history_sr_raw); hist_clipped_before = float(reward.history_sr_clipped)
    hist_len_before = int(reward.history_len)
    percept = env.perceive()
    s, meta, extra = kc.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1, return_meta_extra=True)
    if s.shape[0] != 159: raise RuntimeError(f"state dim {s.shape} != 159")
    env.prepare(percept)
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0
    terminal_events = 0; n_service_events = 0; no_feasible_events = 0
    no_feasible_initial = False; no_feasible_after_action = False
    step_index = 0; correction_count = 0; raw_node_counts = [0]*10; raw_expert_counts = {k: 0 for k in kd.EXPERT_ORDER}
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        rows = env.candidate_table()
        metrics = env.metrics()
        uav_pos = [float(env.pos[0]), float(env.pos[1])]
        uav_yaw = float(env.yaw)
        rem_energy_pre = float(env.remaining_energy_j)
        dist_target = float(np.linalg.norm(env.pos - env.target))
        history_sr = float(reward.sr_base)
        cand_block = None
        if fm.any():
            a_raw, _logp, _val = act_p9(algo, ag, s, meta["feasible_mec_mask"], device, rng, 1, explore=False)
            if a_raw is not None and not bool(fm[int(a_raw)]):
                raise RuntimeError(f"agent selected infeasible action {a_raw}")
            if mode == "baseline":
                a_dbg, dbg = policy_forward_debug(algo, ag, s, meta["feasible_mec_mask"], device)
                if int(a_dbg) != int(a_raw):
                    raise RuntimeError(f"policy debug argmax {a_dbg} != act_p9 action {a_raw} ({algo})")
                cand_block = candidate_log_block(rows, metrics, prior_values, uav_pos, float(env.enc_ms))
                pprobs = _tolist(extra["predictor_probs"])
                pagree = _tolist(extra["predictor_agree"])
                pdis = float(extra["predictor_disagree"])
                a_exec = int(a_raw)
                corr = False; same_min_node = int(a_raw); same_min_lat = None; feas_same = None
            else:
                cand_block = None
                a_exec, same_min_node, corr, same_min_lat, feas_same = seml_choose(rows, int(a_raw))
                a_dbg = None; dbg = None
                corr = bool(a_exec != int(a_raw))
                if corr: correction_count += 1
            raw_node_counts[int(a_raw)] += 1
            raw_expert_counts[rows[int(a_raw)]["model_type"]] += 1
        else:
            no_feasible_events += 1
            a_raw = None; a_exec = None; a_dbg = None; dbg = None; corr = False
            same_min_node = None; same_min_lat = None; feas_same = []
            pprobs = pagree = None; pdis = None
        if a_exec is None:
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_b: raise RuntimeError("service count changed on None step")
            r, rl, term, _c = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if n_service_events == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            rec = {"algorithm": algo, "experiment": mode, "checkpoint_episode": None, "task_id": task["episode_id"],
                   "task_index": int(task["index"]), "map": task["map"], "step_index": step_index,
                   "order_idx": task_order_idx, "policy_called": False, "action": None, "selected_node": None,
                   "selected_expert": None, "selected_latency_ms": None, "minimum_feasible_latency_ms": None,
                   "minimum_same_expert_latency_ms": None, "same_expert_comparable": False,
                   "same_expert_min_node": None, "regret_same_ms": None, "maximum_feasible_expert_quality": None,
                   "number_of_feasible_nodes": int(fm.sum()), "uav_position": uav_pos, "uav_heading": uav_yaw,
                   "remaining_energy": rem_energy_pre, "navigation_progress": dist_target, "history_sr": history_sr,
                   "raw_action": None, "raw_selected_node": None, "seml_corrected": False,
                   "executed_navigation_action": None, "actual_step_reward": float(r), "episode_done": True,
                   "termination_reason": env.terminated_reason or env.failure}
            if mode == "baseline":
                rec.update({"full_state_159": np.asarray(s, np.float32).tolist(), "state_159": np.asarray(s, np.float32).tolist(),
                            "feasible_mec_mask": np.asarray(fm, np.int8).tolist(),
                            "candidates": candidate_log_block(rows, metrics, prior_values, uav_pos, float(env.enc_ms)),
                            "predictor_probs_5x4": _tolist(extra["predictor_probs"]),
                            "predictor_agreement_4": _tolist(extra["predictor_agree"]),
                            "predictor_disagreement_1": float(extra["predictor_disagree"]),
                            "policy_outputs": None})
            step_fh.write(json.dumps(rec) + "\n")
            step_index += 1
            break
        # execute real env step with a_exec
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        env.prepare(percept)
        _rew, done_env, _info = env.step(int(a_exec))
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1: raise RuntimeError("valid MEC action did not increment service count")
        n_service_events += 1
        r, rl, term, _c = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        sr_last = env.step_records[-1] if getattr(env, "step_records", None) else {}
        nav_action = int(sr_last.get("navigation_action", -1)) if sr_last.get("navigation_action", -1) is not None else -1
        sel_row = rows[int(a_exec)]
        expert_type = sel_row["model_type"]
        d_sel = float(sel_row["latency"]["d_coll_ms"])
        feas_idx = [i for i in range(len(rows)) if rows[i]["feasible"]]
        min_feas_lat = min(float(rows[i]["latency"]["d_coll_ms"]) for i in feas_idx) if feas_idx else None
        same_feas = [i for i in feas_idx if rows[i]["model_type"] == expert_type]
        min_same_lat = min(float(rows[i]["latency"]["d_coll_ms"]) for i in same_feas) if same_feas else None
        min_same_node = min(same_feas, key=lambda i: float(rows[i]["latency"]["d_coll_ms"])) if same_feas else None
        max_q = max(float(prior_values[rows[i]["model_type"]]) for i in feas_idx) if feas_idx else None
        comparable = len(same_feas) >= 2
        regret_same = (d_sel - min_same_lat) if (min_same_lat is not None) else None
        raw_sel_row = rows[int(a_raw)] if a_raw is not None else None
        if mode == "baseline":
            rec = {
                "algorithm": algo, "checkpoint_episode": None, "experiment": "baseline", "task_id": task["episode_id"],
                "task_index": int(task["index"]), "map": task["map"], "step_index": step_index, "order_idx": task_order_idx,
                "policy_called": True, "uav_position": uav_pos, "uav_heading": uav_yaw,
                "remaining_energy": rem_energy_pre, "navigation_progress": dist_target, "history_sr": history_sr,
                "full_state_159": np.asarray(s, np.float32).tolist(), "state_159": np.asarray(s, np.float32).tolist(),
                "feasible_mec_mask": np.asarray(fm, np.int8).tolist(),
                "candidates": cand_block,
                "predictor_probs_5x4": pprobs, "predictor_agreement_4": pagree, "predictor_disagreement_1": pdis,
                "policy_outputs": dbg,
                "raw_action": int(a_raw), "raw_selected_node": int(a_raw), "selected_node": int(a_exec),
                "seml_corrected": False, "selected_expert": expert_type, "selected_latency_ms": d_sel,
                "minimum_feasible_latency_ms": min_feas_lat, "minimum_same_expert_latency_ms": min_same_lat,
                "same_expert_comparable": bool(comparable), "same_expert_min_node": int(min_same_node) if min_same_node is not None else None,
                "regret_same_ms": float(regret_same) if regret_same is not None else None,
                "maximum_feasible_expert_quality": float(max_q) if max_q is not None else None,
                "number_of_feasible_nodes": int(fm.sum()),
                "executed_navigation_action": nav_action, "actual_step_reward": float(r),
                "episode_done": bool(done_env), "success_so_far": bool(env.success),
                "cumulative_latency_after_ms": new_d, "valid_service_count_after": new_t,
                "termination_reason": (env.terminated_reason or env.failure) if done_env else None,
            }
            # policy action consistency
            rec["policy_argmax_matches_executed_action"] = bool(int(a_dbg) == int(a_exec))
        else:
            rec = {
                "algorithm": algo, "checkpoint_episode": None, "experiment": "seml", "task_id": task["episode_id"],
                "task_index": int(task["index"]), "map": task["map"], "step_index": step_index, "order_idx": task_order_idx,
                "policy_called": True, "uav_position": uav_pos, "uav_heading": uav_yaw,
                "remaining_energy": rem_energy_pre, "navigation_progress": dist_target, "history_sr": history_sr,
                "feasible_mec_mask": np.asarray(fm, np.int8).tolist(),
                "raw_action": int(a_raw), "raw_selected_node": int(a_raw), "selected_node": int(a_exec),
                "seml_corrected": bool(corr), "raw_selected_expert": raw_sel_row["model_type"],
                "raw_selected_latency_ms": float(raw_sel_row["latency"]["d_coll_ms"]),
                "selected_expert": expert_type, "selected_latency_ms": d_sel,
                "minimum_feasible_latency_ms": min_feas_lat, "minimum_same_expert_latency_ms": min_same_lat,
                "same_expert_comparable": bool(comparable), "same_expert_min_node": int(min_same_node) if min_same_node is not None else None,
                "regret_same_ms": float(regret_same) if regret_same is not None else None,
                "maximum_feasible_expert_quality": float(max_q) if max_q is not None else None,
                "number_of_feasible_nodes": int(fm.sum()),
                "executed_navigation_action": nav_action, "actual_step_reward": float(r),
                "episode_done": bool(done_env), "success_so_far": bool(env.success),
                "cumulative_latency_after_ms": new_d, "valid_service_count_after": new_t,
                "termination_reason": (env.terminated_reason or env.failure) if done_env else None,
            }
        step_fh.write(json.dumps(rec) + "\n")
        step_index += 1
        if done_env:
            terminal_events += 1
            break
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2, extra2 = kc.build_state_k11(env, env_cfg, reward, percept2, ctx, "K11-A", q_sr, q_f1, return_meta_extra=True)
        if not bool(np.any(np.asarray(meta2["feasible_mec_mask"]) > 0.5)):
            no_feasible_events += 1
            if n_service_events == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            t_b = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != t_b: raise RuntimeError("service count changed on after-action None step")
            r2, rl2, term2, _c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            rec2 = {"algorithm": algo, "experiment": mode, "checkpoint_episode": None, "task_id": task["episode_id"],
                    "task_index": int(task["index"]), "map": task["map"], "step_index": step_index, "order_idx": task_order_idx,
                    "policy_called": False, "uav_position": [float(env.pos[0]), float(env.pos[1])], "uav_heading": float(env.yaw),
                    "remaining_energy": float(env.remaining_energy_j), "navigation_progress": float(np.linalg.norm(env.pos - env.target)),
                    "history_sr": float(reward.sr_base), "feasible_mec_mask": np.asarray(meta2["feasible_mec_mask"], np.int8).tolist(),
                    "raw_action": None, "raw_selected_node": None, "selected_node": None, "seml_corrected": False,
                    "selected_expert": None, "selected_latency_ms": None, "minimum_feasible_latency_ms": None,
                    "minimum_same_expert_latency_ms": None, "same_expert_comparable": False, "same_expert_min_node": None,
                    "regret_same_ms": None, "maximum_feasible_expert_quality": None, "number_of_feasible_nodes": 0,
                    "executed_navigation_action": None, "actual_step_reward": float(r2), "episode_done": True,
                    "success_so_far": bool(env.success), "termination_reason": env.terminated_reason or env.failure}
            if mode == "baseline":
                rec2.update({"full_state_159": np.asarray(s2, np.float32).tolist(), "state_159": np.asarray(s2, np.float32).tolist(),
                             "candidates": None, "predictor_probs_5x4": _tolist(extra2["predictor_probs"]),
                             "predictor_agreement_4": _tolist(extra2["predictor_agree"]),
                             "predictor_disagreement_1": float(extra2["predictor_disagree"]),
                             "policy_outputs": None})
            step_fh.write(json.dumps(rec2) + "\n")
            step_index += 1
            break
        s, meta, extra, percept = s2, meta2, extra2, percept2
    if not bool(env.done): raise RuntimeError("episode loop ended without env.done")
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); success = bool(env.success)
    if T != n_service_events: raise RuntimeError(f"service count mismatch {T} vs {n_service_events}")
    comp = reward.components(D, T, success)
    formula = float(ref_k10a(success, D, T))
    if abs(float(comp["training_reward"]) - formula) > 1e-12: raise RuntimeError("K10Reward.components != ref_k10a")
    if abs(ep_r - formula) > 1e-7: raise RuntimeError(f"reward identity mismatch {ep_r} vs {formula}")
    if abs((r_lat_sum + term_sum) - ep_r) > 1e-7: raise RuntimeError("step reward sum mismatch")
    if terminal_events != 1: raise RuntimeError(f"terminal events {terminal_events}")
    if T == 0 and abs(ep_r) > 1e-10: raise RuntimeError(f"zero-service nonzero {ep_r}")
    reward.end_episode(success)
    hist_after = float(sr_estimate(reward.hist)[0]); avg_L = (D / T) if T > 0 else None
    row = {
        "algorithm": algo, "variant": "K11-A", "experiment": mode, "split": "dev300", "order_idx": task_order_idx,
        "task_index": int(task["index"]), "task_id": task["episode_id"], "map": task["map"],
        "checkpoint_episode": None, "checkpoint_sha256": None,
        "success": success, "failure": env.failure,
        "termination_reason": env.terminated_reason or env.failure or ("success" if success else "unknown"),
        "navigation_steps": int(env.step_idx), "service_attempt_count": int(env.service_attempt_count),
        "valid_mec_service_count": int(T), "cumulative_e2e_ms": float(D), "avg_single_step_latency_ms": avg_L,
        "actual_episode_reward": float(ep_r), "formula_episode_reward": float(comp["training_reward"]),
        "sum_step_rewards": float(r_lat_sum + term_sum), "reward_identity_error": float(abs(ep_r - formula)),
        "history_sr_before": float(sr_base), "history_sr_clipped_before": float(hist_clipped_before),
        "history_sr_after": float(hist_after), "history_len_before": int(hist_len_before),
        "history_len_after": int(len(reward.hist)), "no_feasible_mec_count": int(no_feasible_events),
        "no_feasible_initial": bool(no_feasible_initial), "no_feasible_after_action": bool(no_feasible_after_action),
        "expert_selection_counts": expert_counts(env), "zero_service_task": bool(T == 0),
        "decision_steps_logged": int(step_index), "correction_count": int(correction_count),
        "raw_action_node_counts": raw_node_counts, "raw_expert_counts": raw_expert_counts,
        "step_log_file": None, "timestamp": time.time(),
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=kd.ALGOS, required=True)
    ap.add_argument("--mode", choices=["baseline", "seml"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--rerun-incomplete", action="store_true")
    args = ap.parse_args()
    algo = args.algorithm; mode = args.mode
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True); return 3
    jp = out / "journal.jsonl"; dp = out / "DONE"; slp = out / "step_log.jsonl.gz"
    if (jp.exists() and jp.stat().st_size > 0) or slp.exists():
        if not args.rerun_incomplete:
            print(f"INCOMPLETE_OR_EXISTING_OUTPUT {out}; require --rerun-incomplete", flush=True); return 5
        for fn in ["journal.jsonl", "state.json", "complete.json", "DONE", "step_log.jsonl.gz", "run_meta.json"]:
            try: (out / fn).unlink()
            except FileNotFoundError: pass
    if dp.exists():
        print("ALREADY_DONE", flush=True); return 0
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "2")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tasks, mpath, msha = kc.load_tasks("dev300")
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if args.max_tasks: tasks = tasks[:args.max_tasks]
    spec = kd.checkpoint_specs()[algo]
    ck_path = Path(spec["checkpoint_path"])
    if not ck_path.exists(): raise SystemExit(f"checkpoint missing {ck_path}")
    ck_sha = sha256_file(ck_path)
    if ck_sha != spec["checkpoint_sha256"]: raise SystemExit(f"checkpoint SHA mismatch {algo}: {ck_sha} != {spec['checkpoint_sha256']}")
    t0 = time.time()
    pool, env_cfg, env, ctx = ew.make_env(args.device)
    qt, q_sr, q_f1, prior_values = kd.load_prior()
    pred_sha = dict(ctx.sha)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    if not ck.get("k11") or ck.get("k11_variant") != "K11-A" or ck.get("k10") is True:
        raise SystemExit("checkpoint not valid K11-A checkpoint")
    if ck.get("algorithm") != algo: raise SystemExit("checkpoint algorithm mismatch")
    if int(ck.get("episode", -1)) != int(spec["episode"]): raise SystemExit(f"checkpoint episode mismatch {ck.get('episode')} vs {spec['episode']}")
    if int(ck.get("state_dim", -1)) != 159: raise SystemExit("checkpoint state_dim !=159")
    if ck.get("state_mode") != "pred": raise SystemExit("checkpoint state_mode must be pred")
    if ck.get("predictor_sha") and ck["predictor_sha"] != pred_sha: raise SystemExit(f"predictor SHA mismatch {ck.get('predictor_sha')} vs {pred_sha}")
    ag = ew.build_agent(algo, ck, args.device)
    del ck; torch.cuda.empty_cache()
    reward = kc.make_k11_reward()
    job_id = args.job_id or f"K11E_{mode.upper()}_{algo}"
    meta_obj = {"job_id": job_id, "algorithm": algo, "mode": mode, "variant": "K11-A",
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha, "checkpoint_episode": int(spec["episode"]),
                "selection_file": spec["selection_file"], "selection_sha256": spec["selection_sha256"],
                "split": "dev300", "n_tasks_expected": len(tasks), "manifest_sha256": msha,
                "task_ids_sha256": ids_sha, "device": args.device, "seed": args.seed,
                "same_expert_tie_tolerance_ms": TIE_TOL,
                "reward": {"config_name": "K10-A", "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0},
                "started_at": kd.now_bjt(), "max_tasks_smoke": args.max_tasks or None}
    kd.atomic_json(out / "run_meta.json", meta_obj)
    step_fh = gzip.open(slp, "wt", encoding="utf-8", compresslevel=1)
    rows = []
    print(f"WORKER_START job={job_id} algo={algo} mode={mode} ep={spec['episode']} tasks={len(tasks)} device={args.device} load_sec={time.time()-t0:.1f}", flush=True)
    tloop = time.time(); n_new = 0
    for oi, task in enumerate(tasks):
        row = run_task(env, env_cfg, reward, ctx, ag, algo, mode, args.device, task, rng, q_sr, q_f1, prior_values, step_fh, oi)
        row["checkpoint_episode"] = int(spec["episode"]); row["checkpoint_sha256"] = ck_sha
        row["step_log_file"] = str(slp); row["step_log_sha256_pending"] = True
        with open(jp, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())
        rows.append(row); n_new += 1
        step_fh.flush()
        state_obj = {"job_id": job_id, "mode": mode, "algorithm": algo, "completed_tasks": len(rows),
                     "last_completed_task_id": task["episode_id"], "last_update_time": time.time(),
                     "updated_at": kd.now_bjt(), "done": len(rows) == len(tasks)}
        kd.atomic_json(out / "state.json", state_obj)
        if n_new % 5 == 0 or oi + 1 == len(tasks):
            el = time.time() - tloop; rate = n_new / max(el, 1e-9); eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
            print(f"[{job_id}] {oi+1}/{len(tasks)} rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']} corr={row['correction_count'] if mode=='seml' else '-'}", flush=True)
    step_fh.close()
    aud = audit_journal(rows, tasks, "dev300", expect_checkpoint_episode=int(spec["episode"]), expect_checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    step_sha = sha256_file(slp)
    comp = {"job_id": job_id, "algorithm": algo, "mode": mode, "variant": "K11-A", "split": "dev300",
            "checkpoint_episode": int(spec["episode"]), "checkpoint_sha256": ck_sha,
            "n_rows": len(rows), "audit_pass": True, "metrics": aud["metrics"],
            "lcsr": dict(zip([int(t) for t in range(0, 401, 1)], lcsr_curve(rows, 0, 400, 1)[1])),
            "max_reward_error": aud["max_reward_error"], "max_step_reward_error": aud["max_step_reward_error"],
            "max_history_before_error": aud["max_history_before_error"], "max_history_after_error": aud["max_history_after_error"],
            "step_log_file": str(slp), "step_log_sha256": step_sha, "step_log_bytes": slp.stat().st_size,
            "correction_count_total": int(sum(r["correction_count"] for r in rows)),
            "finished_at": kd.now_bjt(), "elapsed_sec": time.time() - tloop}
    kd.atomic_json(out / "complete.json", comp)
    dp.write_text("ok\n")
    print(f"DONE_WORKER job={job_id} n={len(rows)} metrics={json.dumps(aud['metrics'])} step_log_bytes={slp.stat().st_size}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
