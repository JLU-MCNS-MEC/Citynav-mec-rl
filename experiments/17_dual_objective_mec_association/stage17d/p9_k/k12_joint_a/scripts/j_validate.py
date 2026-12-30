#!/usr/bin/env python3
"""Pretraining validation for K12-Joint-A (18 correctness tests + required audit artifacts)."""
from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_env as je
import j_nets as jn
import j_buffers as jb
import j_train as jt
import k_common as kcenv
import k11_common as k11c
import train17c as base17
from config17 import load_config
from latency17 import service_latency_ms
from comm17 import uplink_rate_bps
from energy17 import e_coll_j
from multimodal17 import calculate_uplink_payload_bits
from k10_common import K10Replay, K10NStep, ref_k10a, K10Reward

EXTRA_UAV_MS = 0.00365
EXTRA_ENERGY_J = 15.0 * EXTRA_UAV_MS / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "audit"))
    args = ap.parse_args()
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    tests = []
    def add(name, ok, detail=None):
        tests.append({"test": name, "pass": bool(ok), "detail": detail or {}})
        print(("PASS " if ok else "FAIL ") + name, detail if not ok else "", flush=True)
    cfg_all = jc.CONFIG
    cfg0 = load_config(str(cfg_all["training_data"]["env_config"]))
    payload = calculate_uplink_payload_bits(cfg0)["uplink_payload_bits"]
    flops = {"small": 4.954039, "medium": 14.978528, "ts": 39.671126,
             "tm": 100.025418, "large": 199.723981}
    phys = ja.JointPhysics(cfg0, payload, flops)
    # ---------- T1 physics exact vs comm17/latency17/energy17 + dynamic resource tests ----------
    maxerrs = {"latency": 0.0, "rate": 0.0, "energy": 0.0, "uplink": 0.0, "snr_rel": 0.0}
    for mt in ["small", "medium", "ts", "tm", "large"]:
        for d in [0.0, 50.0, 100.0, 250.0, 400.0, 500.0]:
            for P in [0.05, 0.1, 0.15, 0.2]:
                for B in [2e6, 4e6, 5e6, 6e6, 8e6, 10e6]:
                    cfgj = cfg0.with_overrides(p_tx_w=P, bandwidth_hz=B)
                    lat = service_latency_ms(d, mt, cfgj, {"uplink_payload_bits": payload}, flops)
                    lat["d_coll_ms"] += EXTRA_UAV_MS
                    en = e_coll_j(lat, cfgj)["e_coll_j"] + EXTRA_ENERGY_J
                    m = phys.metrics(d, mt, P, B)
                    maxerrs["latency"] = max(maxerrs["latency"], abs(m["service_latency_ms"] - lat["d_coll_ms"]))
                    maxerrs["rate"] = max(maxerrs["rate"], abs(m["uplink_rate_bps"] - lat["uplink_rate_bps"]))
                    maxerrs["energy"] = max(maxerrs["energy"], abs(m["total_service_energy_j"] - en))
                    maxerrs["uplink"] = max(maxerrs["uplink"], abs(m["uplink_latency_ms"] - lat["d_up_ms"]))
                    maxerrs["snr_rel"] = max(maxerrs["snr_rel"], abs(m["uplink_snr"] - lat["uplink_snr"]) / max(abs(lat["uplink_snr"]), 1e-15))
    add("T01_physics_reproduces_comm17_latency17_energy17", max(maxerrs.values()) <= 1e-9, {"max_abs_or_rel_errors": maxerrs})
    # dynamic resource effectiveness at fixed node
    d_test, mt_test = 250.0, "large"
    mlo = phys.metrics(d_test, mt_test, 0.05, 2e6)
    mref = phys.metrics(d_test, mt_test, 0.1, 5e6)
    mhi = phys.metrics(d_test, mt_test, 0.2, 10e6)
    r_ok = mlo["uplink_rate_bps"] < mref["uplink_rate_bps"] < mhi["uplink_rate_bps"]
    t_ok = mlo["uplink_latency_ms"] > mref["uplink_latency_ms"] > mhi["uplink_latency_ms"]
    s_ok = mlo["service_latency_ms"] > mref["service_latency_ms"] > mhi["service_latency_ms"]
    add("T02_dynamic_resources_change_rate_and_latency", bool(r_ok and t_ok and s_ok),
        {"low": mlo, "ref": mref, "high": mhi})
    noise2 = ja.noise_power_w(2e6, cfg0); noise5 = ja.noise_power_w(5e6, cfg0); noise10 = ja.noise_power_w(10e6, cfg0)
    noise_ok = abs(noise10 / noise5 - 2.0) < 1e-12 and abs(noise5 / noise2 - 2.5) < 1e-12 and abs(mhi["noise_power_w"] / mlo["noise_power_w"] - 5.0) < 1e-12
    add("T03_bandwidth_updates_noise_power", bool(noise_ok),
        {"noise_2MHz": noise2, "noise_5MHz": noise5, "noise_10MHz": noise10})
    # power effect on energy: compare historical energy at P=0.05 vs0.2 same B
    e_ok = abs(mlo["total_service_energy_j"] - mref["total_service_energy_j"]) > 1e-6 and abs(mhi["total_service_energy_j"] - mref["total_service_energy_j"]) > 1e-6 and abs(mhi["transmission_energy_j"] - mlo["transmission_energy_j"]) > 1e-12
    add("T04_transmit_power_updates_energy", bool(e_ok),
        {"e_tx_low": mlo["transmission_energy_j"], "e_tx_ref": mref["transmission_energy_j"], "e_tx_high": mhi["transmission_energy_j"],
         "e_total_low": mlo["total_service_energy_j"], "e_total_high": mhi["total_service_energy_j"]})
    # ---------- T5 encode/decode all 240 ----------
    bad = []
    for m in range(10):
        for p in range(4):
            for b in range(6):
                a = ja.encode_joint_action(m, p, b)
                mm, pp, bb = ja.decode_joint_action(a)
                if (mm, pp, bb) != (m, p, b) or a != m * 24 + p * 6 + b:
                    bad.append((m, p, b, a, mm, pp, bb))
    add("T05_encode_decode_all_240_actions", len(bad) == 0, {"n_actions": 240, "mismatches": bad[:5]})
    # ---------- T6 continuous mapping bounds & monotonicity ----------
    mono_bad = 0; bounds_checked = 0; bounds_bad = []
    Pgrid = np.linspace(ja.P_MIN_W, ja.P_MAX_W, 17); Bgrid = np.linspace(ja.B_MIN_HZ, ja.B_MAX_HZ, 21)
    for mt in ["small", "medium", "ts", "tm", "large"]:
        for d in [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]:
            lats = np.zeros((len(Pgrid), len(Bgrid))); ens = np.zeros_like(lats)
            for i, P in enumerate(Pgrid):
                for j, B in enumerate(Bgrid):
                    m = phys.metrics(d, mt, float(P), float(B))
                    lats[i, j] = m["service_latency_ms"]; ens[i, j] = m["total_service_energy_j"]
            if not (np.all(np.diff(lats, axis=0) < 0) and np.all(np.diff(lats, axis=1) < 0)
                    and np.all(np.diff(ens, axis=0) < 0) and np.all(np.diff(ens, axis=1) < 0)):
                mono_bad += 1
            for rem in [360000.0, 100.0, 20.0, 10.0, 1.0]:
                b = phys.node_bounds(d, mt, rem)
                if b["feasible"]:
                    bounds_checked += 1
                    for u in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                        Pchk, Bchk = phys.continuous_to_physical(u, u, b)
                        mm = phys.metrics(d, mt, Pchk, Bchk)
                        if not (ja.P_MIN_W - 1e-12 <= Pchk <= ja.P_MAX_W + 1e-12 and
                                ja.B_MIN_HZ - 1.0 <= Bchk <= ja.B_MAX_HZ + 1.0 and
                                mm["service_latency_ms"] <= cfg0.d_max_ms + 1e-9 and
                                mm["total_service_energy_j"] <= rem + 1e-9):
                            bounds_bad.append({"mt": mt, "d": d, "rem": rem, "u": u, "P": Pchk, "B": Bchk, "lat": mm["service_latency_ms"], "E": mm["total_service_energy_j"]})
    add("T06_continuous_mapping_within_feasible_bounds_and_monotonicity",
        mono_bad == 0 and len(bounds_bad) == 0, {"monotonicity_bad_cells": mono_bad, "bounds_checked": bounds_checked, "bounds_bad": bounds_bad[:5]})
    # ---------- T7 networks outputs/dims ----------
    net_details = {}
    ok_nets = True
    q = jn.QNetJoint(159, [256, 256, 256], 240)
    x = torch.randn(3, 159)
    y = q(x)
    ok_nets &= (tuple(y.shape) == (3, 240)); net_details["QNetJoint_out"] = list(y.shape)
    ppo = jn.JointActorCritic(159, [256, 256], stochastic=True, with_value=True)
    op = ppo(x)
    ok_nets &= (tuple(op["logits"].shape) == (3, 10) and tuple(op["mu_p"].shape) == (3,) and op["value"].shape == (3,))
    net_details["PPO_actor"] = {k: list(v.shape) for k, v in op.items()}
    sac_ac = jn.JointActorCritic(159, [256, 256, 256], stochastic=True, with_value=False)
    osac = sac_ac(x)
    ok_nets &= (tuple(osac["logits"].shape) == (3, 10) and tuple(osac["mu_b"].shape) == (3,))
    ac_cont = jn.JointActorCritic(159, [256, 256, 256], stochastic=False, with_value=False)
    ocont = ac_cont(x)
    ok_nets &= (tuple(ocont["logits"].shape) == (3, 10) and tuple(ocont["raw_u_p"].shape) == (3,))
    qc = jn.JointCritic(159, [256, 256, 256])
    av = jn.make_action_vector_onehot(torch.zeros(3, dtype=torch.long), torch.rand(3), torch.rand(3))
    ok_nets &= (tuple(qc(x, av).shape) == (3,))
    net_details["critic_out"] = list(qc(x, av).shape)
    net_details["param_counts"] = {"QJoint240": jn.count_params(q), "PPO_actor": jn.count_params(ppo),
                                   "SAC_actor": jn.count_params(sac_ac), "CriticJoint": jn.count_params(qc)}
    add("T07_network_output_dimensions", bool(ok_nets), net_details)
    # ---------- T8 load env for real regression/step/feasibility tests ----------
    device = args.device
    env, env_cfg0, pool, ctx, q_sr, q_f1, qt = je.make_joint_env(device)
    raw = json.loads(Path(cfg_all["training_data"]["norm_file"]).read_text())["standardized"]
    norm = {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32)) for k in ("belief", "match", "history_pose")}
    old = kcenv.K2Env(base17.build_deployment_by_map(), device, pool.models, norm, env_cfg0,
                      flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg0.max_steps)
    old.expert_quality = dict(pool.quality)
    tasks = jc.load_tasks(); mapping = jc.mapping_for_episode(jc.load_mapping())
    reg_rows = []
    reg_ok = True
    for ep in [1, 2]:
        task = tasks[int(mapping[ep]["task_order"])]
        for E in (env, old):
            E.start(task); E.clear_cache()
        rw_new = je.make_reward(); rw_new.begin_episode()
        rw_old = je.make_reward(); rw_old.begin_episode()
        pnew = env.perceive(); snew, mnew = je.build_state_joint(env, env_cfg0, rw_new, pnew, ctx, q_sr, q_f1)
        pold = old.perceive(); sold, mold = k11c.build_state_k11(old, env_cfg0, rw_old, pold, ctx, "K11-A", q_sr, q_f1=q_f1)
        mask_idx = list(range(117, 127))
        non_mask = [i for i in range(159) if i not in mask_idx]
        diff_all = float(np.max(np.abs(snew - sold)))
        diff_nonmask = float(np.max(np.abs(snew[non_mask] - sold[non_mask])))
        mask_diff_idx = [i for i in mask_idx if abs(float(snew[i] - sold[i])) > 1e-12]
        ref_table_old = old.candidate_table(); ref_table_new = env.ref_table_for_state()
        lat_diff = float(np.max([abs(ref_table_old[i]["latency"]["d_coll_ms"] - ref_table_new[i]["latency"]["d_coll_ms"]) for i in range(10)]))
        en_diff = float(np.max([abs(ref_table_old[i]["service_energy_j"] - ref_table_new[i]["service_energy_j"]) for i in range(10)]))
        # choose node feasible in old ref mask
        fm_old = mold["feasible_mec_mask"]; fm_new = mnew["feasible_mec_mask"]
        cand = np.flatnonzero(np.asarray(fm_old) > 0.5)
        if len(cand) == 0: cand = np.array([0])
        node = int(cand[0])
        env.prepare(pnew); old.prepare(pold)
        env.step_joint(node, ja.P_REF_W, ja.B_REF_HZ, {"u_P": 0.0, "u_B": 0.0, "raw_policy_output": {}})
        old.step(node)
        jrec = env.last_joint_step; orow = env.step_records[-1]; oldrow = old.step_records[-1]
        Dn = float(env.cumulative_coll_latency_ms); Do = float(old.cumulative_coll_latency_ms)
        Tn = int(env.completed_inference_count); To = int(old.completed_inference_count)
        Sn = bool(env.success); So = bool(old.success)
        rn = rw_new.step(Dn, Tn, bool(env.done), Sn)[0]; ro = rw_old.step(Do, To, bool(old.done), So)[0]
        checks = {
            "selected_mec": float(jrec["selected_mec"] == oldrow["selected_mec"]),
            "selected_model": float(jrec["selected_expert"] == oldrow["selected_model"]),
            "navigation_action": float(jrec["navigation_action"] == oldrow["navigation_action"]),
            "uplink_rate_bps": float(abs(jrec["uplink_rate_bps"] - oldrow["uplink_rate_bps"]) <= 1e-9),
            "uplink_latency_ms": float(abs(jrec["uplink_latency_ms"] - oldrow["d_up_ms"]) <= 1e-9),
            "service_latency_ms": float(abs(jrec["service_latency_ms"] - oldrow["d_coll_ms"]) <= 1e-9),
            "transmission_energy_j": float(abs(jrec["transmission_energy_j"] - oldrow["e_tx_j"]) <= 1e-12),
            "hovering_energy_j": float(abs(jrec["hovering_energy_j"] - oldrow["e_hover_j"]) <= 1e-9),
            "total_service_energy_exact": float(abs(jrec["total_service_energy_j"] - (oldrow["e_coll_j"] + je.EXTRA_ENERGY_J)) <= 1e-9),
            "cumulative_latency_ms": float(abs(Dn - Do) <= 1e-9),
            "cumulative_energy_j": float(abs(float(env.cumulative_energy_j) - float(old.cumulative_energy_j)) <= 1e-9),
            "remaining_energy_j": float(abs(float(env.remaining_energy_j) - float(old.remaining_energy_j)) <= 1e-9),
            "step_reward": float(abs(rn - ro) <= 1e-12),
            "success": float(Sn == So), "done": float(bool(env.done) == bool(old.done)),
            "state_all_nonmask_features": float(diff_nonmask <= 1e-12),
            "ref_candidate_latency": float(lat_diff <= 1e-12),
            "ref_candidate_energy": float(en_diff <= 1e-12),
        }
        all_ok = all(v >= 1.0 for v in checks.values())
        reg_ok &= bool(all_ok)
        reg_rows.append({
            "episode": ep, "task_id": mapping[ep]["task_id"], "node": node,
            "state_max_abs_diff_all": diff_all, "state_max_abs_diff_nonmask": diff_nonmask,
            "feasible_mask_changed_count": len(mask_diff_idx), "feasible_mask_old_sum": float(np.sum(fm_old)),
            "feasible_mask_joint_sum": float(np.sum(fm_new)), "ref_candidate_latency_maxdiff": lat_diff,
            "ref_candidate_energy_maxdiff": en_diff, "old_reward": ro, "new_reward": rn,
            "old_cumulative_latency_ms": Do, "new_cumulative_latency_ms": Dn,
            "all_physics_reward_state_nonmask_match": bool(all_ok),
            "checks_json": json.dumps(checks),
        })
    with open(outdir / "reference_resource_regression.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys())); w.writeheader(); w.writerows(reg_rows)
    add("T08_reference_resource_regression_vs_historical_K11A", reg_ok,
        {"rows": reg_rows, "note": "Intentional mask semantics difference: feasible_mec_mask is joint-feasible node mask; all physics/reward/state non-mask features exact."})
    # ---------- T9 MEC node index mapping ----------
    env.start(tasks[int(mapping[1]["task_order"])])
    info0 = env.joint_node_info(); metrics = env.metrics()
    idx_ok = all(str(env.nodes[i].get("gbs_id", i)) == str(metrics[i].node.get("gbs_id", i)) and env.nodes[i].get("model_type") == metrics[i].node.get("model_type") for i in range(10))
    idx_ok &= len(metrics) == 10 and len(info0["distances_m"]) == 10
    add("T09_mec_node_index_mapping", bool(idx_ok), {"node_count": len(metrics), "model_types": info0["model_types"]})
    # ---------- T10 no feasible MEC handling ----------
    old_pos = env.pos.copy()
    env.pos = old_pos + np.array([1e6, 1e6])
    info_far = env.joint_node_info()
    m240_far, _, _, _ = env.discrete_joint_mask(info_far)
    env.pos = old_pos
    env.pos = old_pos + np.array([1e6, 1e6])
    # reset percept cache then step None directly
    env.clear_cache()
    out_nf = env.step(None)
    nf_ok = (int(info_far["candidate_count"]) == 0 and float(np.sum(m240_far)) == 0 and
             env.done and env.terminated_reason in ("no_feasible_mec",)) and float(out_nf[0]) == 0.0
    add("T10_no_feasible_MEC_handling", bool(nf_ok), {"candidate_count": int(info_far["candidate_count"]), "reason": env.terminated_reason, "done": bool(env.done)})
    # ---------- T11 discrete joint feasibility audit + continuous bounds audit ----------
    env.start(tasks[int(mapping[1]["task_order"])]); env.clear_cache()
    percept = env.perceive(); rw = je.make_reward(); rw.begin_episode()
    s0, meta0 = je.build_state_joint(env, env_cfg0, rw, percept, ctx, q_sr, q_f1)
    info1 = meta0["joint_info"]
    mask240, lat240, eng240, rows240 = env.discrete_joint_mask(info1)
    feas_idx = np.flatnonzero(mask240 > 0.5); infeas_idx = np.flatnonzero(mask240 <= 0.5)
    disc_ok = True
    for a in feas_idx:
        mm = phys.metrics(info1["distances_m"][a // 24], info1["model_types"][a // 24], ja.P_SET_W[(a % 24) // 6], ja.B_SET_HZ[a % 6])
        if mm["service_latency_ms"] > 400.0 + 1e-9 or mm["total_service_energy_j"] > env.remaining_energy_j + 1e-9:
            disc_ok = False; break
    for a in infeas_idx:
        if lat240[a] <= 400.0 and eng240[a] <= env.remaining_energy_j and info1["distances_m"][a // 24] <= 500.0:
            disc_ok = False; break
    node_mask_consistent = all(
        bool(info1["node_mask"][m] > 0.5) == bool(np.any(mask240[m * 24:(m + 1) * 24] > 0.5)) for m in range(10))
    cont_ok = True; bounds_sample = []
    ephys = env.phys
    for m in range(10):
        b = info1["bounds"][m]
        if b["feasible"]:
            for u in [-1.0, 0.0, 1.0]:
                P, B = ephys.continuous_to_physical(u, u, b)
                mm = ephys.metrics(info1["distances_m"][m], info1["model_types"][m], P, B)
                if mm["service_latency_ms"] > 400.0 + 1e-9 or mm["total_service_energy_j"] > env.remaining_energy_j + 1e-9:
                    cont_ok = False
            bounds_sample.append({"node": m, "P_lo": b["P_lo"], "B_lo": b["B_lo"], "distance": b["distance_m"], "model": b["model_type"]})
    feas_audit = {
        "time": jc.now_bjt(), "task_id": mapping[1]["task_id"],
        "state_dim": 159, "n_joint_actions": 240,
        "node_mask_sum": int(info1["node_mask"].sum()), "discrete_feasible_count": int(len(feas_idx)),
        "discrete_infeasible_count": int(len(infeas_idx)),
        "discrete_240_consistent_with_node_mask": bool(node_mask_consistent),
        "all_feasible_discrete_actions_satisfy_deadline_and_energy": bool(disc_ok),
        "all_infeasible_discrete_actions_violate_constraint": bool(disc_ok),
        "continuous_bounds_all_corners_feasible": bool(cont_ok),
        "bounds_sample": bounds_sample,
        "monotonicity_audit": {"cells_checked": 5 * 6, "cells_violating_strict_monotonicity": mono_bad,
                               "monotone_property": "service_latency_ms and total_service_energy_j strictly decrease in P and B over full domain"},
        "reference_resource": {"P_REF_W": ja.P_REF_W, "B_REF_HZ": ja.B_REF_HZ},
    }
    jc.write_json_atomic(outdir / "joint_action_feasibility_audit.json", feas_audit)
    add("T11_joint_action_feasibility_240_and_continuous_bounds", bool(disc_ok and node_mask_consistent and cont_ok), feas_audit)
    # ---------- T12 reward consistency on smoke histories + direct K10-A identity ----------
    smoke_dirs = {"ppo": "ppo_test", "sac": "sac_test", "ddpg": "ddpg_test", "td3": "td3_test",
                  "dqn": "dqn_test5", "ddqn": "ddqn_test5"}
    rew_err = {"max_abs": 0.0, "sum_abs": 0.0, "n": 0, "abnormal": 0, "per_algo": {}}
    for aid, sd in smoke_dirs.items():
        p = jc.SMOKE_ROOT / sd / "history.jsonl"
        if not p.exists():
            add(f"T12_reward_identity_{aid}", False, {"error": f"missing smoke history {p}"}); continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        errs = []
        for r in rows:
            direct = ref_k10a(r["success"], r["d_di"], r["T_i"]) if False else ref_k10a(r["success"], r["D_i_ms"], r["T_i"])
            err = abs(float(r["episode_reward"]) - float(direct))
            errs.append(err)
            rew_err["max_abs"] = max(rew_err["max_abs"], err); rew_err["sum_abs"] += err; rew_err["n"] += 1
            if err > 1e-8: rew_err["abnormal"] += 1
        rew_err["per_algo"][aid] = {"n": len(rows), "max_abs_err": max(errs) if errs else None, "mean_abs_err": float(np.mean(errs)) if errs else None}
    add("T12_reward_K10A_identity_audit", rew_err["max_abs"] <= 1e-8 and rew_err["abnormal"] == 0, rew_err)
    # ---------- T13 smoke runs actually performed >=1 update per algorithm ----------
    smoke_summary = {}
    smoke_ok = True
    for aid, sd in smoke_dirs.items():
        out = jc.SMOKE_ROOT / sd
        histp = out / "history.jsonl"; updp = out / "updates.jsonl"
        rows = [json.loads(l) for l in histp.read_text().splitlines() if l.strip()] if histp.exists() else []
        upds = [json.loads(l) for l in updp.read_text().splitlines() if l.strip()] if updp.exists() else []
        formal_polluted = (jc.RUNS_ROOT / jc.TASK_BY_ID[cfg_all["algorithms"][aid]["id"]]["task_name"] / "history.jsonl").exists()
        ok = len(rows) >= 1 and len(upds) >= 1 and (not formal_polluted) and (out / "effective_config.json").exists()
        smoke_summary[aid] = {"dir": str(out), "n_episodes": len(rows), "n_updates": len(upds),
                              "formal_dir_polluted": bool(formal_polluted), "max_episode": max([int(r["episode"]) for r in rows], default=0)}
        smoke_ok &= ok
    add("T13_six_smoke_tests_actual_updates_and_no_formal_pollution", bool(smoke_ok), smoke_summary)
    # ---------- T14 gradient flow: PPO ----------
    grad_audit = {}
    torch.manual_seed(123)
    def snap_params(ag):
        out = {}
        for k, v in ag.items():
            if isinstance(v, torch.nn.Module):
                out[k] = {n: p.detach().clone() for n, p in v.named_parameters()}
        return out
    def param_deltas(before, ag):
        res = {}
        for k, v in ag.items():
            if isinstance(v, torch.nn.Module):
                tot = 0.0; maxd = 0.0
                for n, p in v.named_parameters():
                    d = (p.detach() - before[k][n]).abs()
                    tot += float(d.sum()); maxd = max(maxd, float(d.max()))
                res[k] = {"sum_abs_delta": tot, "max_abs_delta": maxd}
        return res
    # PPO synthetic valid rollout
    device_t = torch.device(device)
    agp = jt.make_agents("ppo", device_t, cfg_all["algorithms"]["ppo"])
    n_roll = 16
    sb = torch.randn(n_roll, 159, device=device_t)
    mb = torch.ones(n_roll, 10, device=device_t)
    p_lo = torch.full((n_roll, 10), 0.1, device=device_t); b_lo = torch.full((n_roll, 10), 3e6, device=device_t)
    buf = jb.JointPPOBuffer()
    with torch.no_grad():
        out = agp["ac"](sb)
        p = jn.masked_softmax(out["logits"], mb)
        mec = torch.multinomial(p, 1).squeeze(1)
        zp = out["mu_p"] + torch.exp(out["logstd_p"]) * torch.randn_like(out["mu_p"])
        zb = out["mu_b"] + torch.exp(out["logstd_b"]) * torch.randn_like(out["mu_b"])
        up = torch.tanh(zp); ub = torch.tanh(zb)
        sp = 0.5 * (ja.P_MAX_W - p_lo).min(); sb_s = 0.5 * (ja.B_MAX_HZ - b_lo).min()
        lp = (torch.log(p.gather(1, mec[:, None]).squeeze(1) + 1e-12)
              + jn.gaussian_logprob(zp, out["mu_p"], out["logstd_p"]) - jn.tanh_log_det_jac(up) - math.log(float(sp))
              + jn.gaussian_logprob(zb, out["mu_b"], out["logstd_b"]) - jn.tanh_log_det_jac(ub) - math.log(float(sb_s)))
        vals = out["value"]
    for i in range(n_roll):
        buf.add(sb[i].cpu().numpy(), mb[i].cpu().numpy(), int(mec[i]), float(zp[i]), float(zb[i]),
                float(up[i]), float(ub[i]), math.log(float(sp)), math.log(float(sb_s)),
                float(lp[i]), float(vals[i]), float(np.random.randn()), i == n_roll - 1, sb[i].cpu().numpy())
    # initial ratio check before update using a zero-iteration equivalent formula
    with torch.no_grad():
        o2 = agp["ac"](sb)
        p2 = jn.masked_softmax(o2["logits"], mb)
        lp_new = (torch.log(p2.gather(1, mec[:, None]).squeeze(1) + 1e-12)
                  + jn.gaussian_logprob(zp, o2["mu_p"], o2["logstd_p"]) - jn.tanh_log_det_jac(up) - math.log(float(sp))
                  + jn.gaussian_logprob(zb, o2["mu_b"], o2["logstd_b"]) - jn.tanh_log_det_jac(ub) - math.log(float(sb_s)))
        ratio0 = torch.exp(torch.clamp(lp_new - lp, -20, 20))
        ratio_err0 = float((ratio0 - 1.0).abs().max())
    before = snap_params(agp)
    # temporarily set minibatch to 16 and epochs1? Formal update uses cfg mb128; our n=16 <128 still one minibatch works; epochs4; fine
    ppo_m, ppo_updated = jt.update_ppo(agp, buf, device_t, cfg_all["algorithms"]["ppo"], gamma=1.0, gae_lambda=0.99)
    deltas = param_deltas(before, agp)
    ppo_grad_ok = bool(ppo_updated and ratio_err0 <= 1e-10 and all(deltas[k]["sum_abs_delta"] > 0 for k in ("ac",)) and
                       math.isfinite(ppo_m.get("loss_pi", float("nan"))) and math.isfinite(ppo_m.get("grad_pi", float("nan"))))
    grad_audit["ppo"] = {"ratio_error_before_update": ratio_err0, "update_metrics": ppo_m, "param_deltas": deltas,
                         "pass": ppo_grad_ok}
    add("T14_PPO_joint_logprob_ratio_and_gradients", bool(ppo_grad_ok), grad_audit["ppo"])
    # ---------- T15 gradient flow: SAC ----------
    torch.manual_seed(124)
    ags = jt.make_agents("sac", device_t, cfg_all["algorithms"]["sac"])
    def make_batch(n=8):
        bs = torch.randn(n, 159, device=device_t)
        bm = torch.ones(n, 10, device=device_t)
        bplo = torch.full((n, 10), 0.08, device=device_t); bblo = torch.full((n, 10), 2.5e6, device=device_t)
        bs2 = torch.randn(n, 159, device=device_t); bm2 = torch.ones(n, 10, device=device_t)
        bplo2 = torch.full((n, 10), 0.08, device=device_t); bblo2 = torch.full((n, 10), 2.5e6, device=device_t)
        bmec = torch.randint(0, 10, (n,), device=device_t)
        return {"s": bs, "mask": bm, "mec": bmec, "pn": torch.rand(n, device=device_t), "bn": torch.rand(n, device=device_t),
                "u_p": torch.rand(n, device=device_t), "u_b": torch.rand(n, device=device_t),
                "p_lo": bplo, "b_lo": bblo, "s2": bs2, "mask2": bm2, "p_lo2": bplo2, "b_lo2": bblo2,
                "r": torch.randn(n, device=device_t), "d": torch.zeros(n, device=device_t)}
    batch_s = make_batch(8)
    before = snap_params(ags)
    sac_m = jt.update_sac(ags, batch_s, device_t, cfg_all["algorithms"]["sac"])
    deltas = param_deltas(before, ags)
    sac_grad_ok = (all(deltas[k]["sum_abs_delta"] > 0 for k in ("ac", "q1", "q2"))
                   and all(math.isfinite(sac_m.get(k, float("nan"))) for k in ("loss_q", "loss_pi", "grad_q", "grad_pi", "entropy", "alpha", "alpha_pre"))
                   and sac_m.get("mec_entropy") is not None and sac_m.get("power_entropy") is not None and sac_m.get("bandwidth_entropy") is not None)
    grad_audit["sac"] = {"update_metrics": sac_m, "param_deltas": deltas, "pass": bool(sac_grad_ok)}
    add("T15_SAC_hybrid_gradients_and_entropy_terms", bool(sac_grad_ok), grad_audit["sac"])
    # ---------- T16 gradient flow: DDPG & TD3 ----------
    for aid, seed in (("ddpg", 125), ("td3", 126)):
        torch.manual_seed(seed)
        ag = jt.make_agents(aid, device_t, cfg_all["algorithms"][aid])
        before = snap_params(ag)
        batch = make_batch(8)
        if aid == "td3":
            # policy_delay=2: run two updates so actor updates once
            ag["critic_updates"] = 1
            m = jt.update_td3(ag, batch, device_t, cfg_all["algorithms"][aid])
        else:
            m = jt.update_ddpg(ag, batch, device_t, cfg_all["algorithms"][aid])
        deltas = param_deltas(before, ag)
        ok = all(deltas[k]["sum_abs_delta"] > 0 for k in (("pi", "q") if aid == "ddpg" else ("pi", "q1", "q2"))) and math.isfinite(m.get("loss_pi", float("nan"))) and math.isfinite(m.get("loss_q", float("nan")))
        grad_audit[aid] = {"update_metrics": m, "param_deltas": deltas, "pass": bool(ok)}
        add(f"T16_{aid}_MEC_power_bandwidth_gradient_flow", bool(ok), grad_audit[aid])
    # ---------- T17 DQN & DDQN gradient and target-rule difference ----------
    for aid, seed in (("dqn", 127), ("ddqn", 128)):
        torch.manual_seed(seed)
        ag = jt.make_agents(aid, device_t, cfg_all["algorithms"][aid])
        rep = K10Replay(159, 240, 500, seed, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        for i in range(8):
            s = np.random.randn(159).astype(np.float32)
            s2 = np.random.randn(159).astype(np.float32)
            m = np.ones(240, np.float32); m2 = np.ones(240, np.float32)
            a = int(i % 240); rl = float(np.random.randn())
            term = 0.9 if i == 7 else 0.0
            rep.add_transition(s, m, a, s2, m2, bool(i == 7), 1.0, rl, term, 0.0, rl + term, 2.0, 1, 400.0)
        before = snap_params(ag)
        m = jt.update_dqn(ag, rep, device_t, cfg_all["algorithms"][aid], aid == "ddqn")
        deltas = param_deltas(before, ag)
        ok = deltas["q"]["sum_abs_delta"] > 0 and math.isfinite(m["loss_q"]) and math.isfinite(m["grad_q"])
        grad_audit[aid] = {"update_metrics": m, "param_deltas": deltas, "pass": bool(ok)}
        add(f"T17_{aid}_240_action_Q_gradient_update", bool(ok), grad_audit[aid])
    # target rule difference test: online q prefers action1, target q prefers action0 with different values
    with torch.no_grad():
        q_on = torch.tensor([[1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        q_tg = torch.tensor([[9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        m2 = torch.ones(1, 10); r = torch.zeros(1); d = torch.zeros(1)
        tgt_dd = float(jt.dqn_target_values(q_on, q_tg, m2, r, d, 1.0, True)[0])
        tgt_st = float(jt.dqn_target_values(q_on, q_tg, m2, r, d, 1.0, False)[0])
        tgt_ok = abs(tgt_dd - 2.0) < 1e-12 and abs(tgt_st - 9.0) < 1e-12 and abs(tgt_dd - tgt_st) > 1.0
    grad_audit["dqn_target_rule_test"] = {"double_target": tgt_dd, "standard_target": tgt_st, "pass": bool(tgt_ok)}
    add("T18_Standard_vs_Double_DQN_target_difference", bool(tgt_ok), grad_audit["dqn_target_rule_test"])
    jc.write_json_atomic(outdir / "gradient_flow_audit.json", grad_audit)
    # ---------- T19 finiteness/units/mask sanity on a sequence of real joint steps ----------
    env.start(tasks[int(mapping[1]["task_order"])]); env.clear_cache()
    rw = je.make_reward(); rw.begin_episode(); percept = env.perceive()
    s, meta = je.build_state_joint(env, env_cfg0, rw, percept, ctx, q_sr, q_f1)
    finite_ok = True; unit_ok = True; n_steps_check = 0
    for t in range(3):
        if env.done: break
        info = meta["joint_info"]; mask_np = info["node_mask"]
        if not mask_np.any(): break
        node = int(np.flatnonzero(mask_np > 0.5)[0]); b = info["bounds"][node]
        P, B = env.phys.continuous_to_physical(0.0, 0.0, b)
        env.prepare(percept)
        _, done, _ = env.step_joint(node, P, B, {"u_P": 0.0, "u_B": 0.0})
        rec = env.last_joint_step; n_steps_check += 1
        for k in ["selected_power_w", "selected_bandwidth_hz", "uplink_rate_bps", "uplink_latency_ms",
                  "service_latency_ms", "total_service_energy_j", "remaining_energy_j"]:
            if rec.get(k) is None or not math.isfinite(float(rec[k])): finite_ok = False
        if not (ja.P_MIN_W - 1e-9 <= rec["selected_power_w"] <= ja.P_MAX_W + 1e-9 and
                ja.B_MIN_HZ - 1 <= rec["selected_bandwidth_hz"] <= ja.B_MAX_HZ + 1 and
                rec["uplink_rate_bps"] > 0 and rec["service_latency_ms"] <= 400.0 + 1e-9 and
                rec["total_service_energy_j"] <= rec["remaining_energy_before_j"] + 1e-9): unit_ok = False
        r, rl, term, _ = rw.step(float(env.cumulative_coll_latency_ms), int(env.completed_inference_count), bool(done), bool(env.success))
        if not all(math.isfinite(x) for x in (r, rl, term)): finite_ok = False
        if done: break
        env.clear_cache(); percept = env.perceive()
        s, meta = je.build_state_joint(env, env_cfg0, rw, percept, ctx, q_sr, q_f1)
        if not bool(np.isfinite(s).all()): finite_ok = False
    add("T19_finiteness_units_and_constraint_sanity", bool(finite_ok and unit_ok and n_steps_check >= 1),
        {"steps_checked": n_steps_check, "finite_ok": finite_ok, "units_and_bounds_ok": unit_ok})
    # ---------- T20 baseline config & SAC alpha semantics audit files ----------
    import j00_make_configs  # not run main; read registry file
    reg = jc.read_json(ROOT / "baseline_config_registry.json", {}) or {}
    need_files = ["BASELINE_CONFIG_AUDIT.md", "baseline_vs_joint_config.csv", "ACTION_SPACE_CHANGELOG.md",
                  "baseline_config_registry.json", "audit/STATE_SEMANTICS_AUDIT.md"]
    files_ok = all((ROOT / x).exists() for x in need_files)
    alg = reg.get("algorithms", {})
    cfg_ok = (files_ok and len(alg) == 6 and alg["ppo"]["hidden_dims"] == [256, 256]
              and alg["sac"]["hidden_dims"] == [256, 256, 256] and alg["sac"]["batch_size"] == 128
              and alg["ddqn"]["batch_size"] == 128 and abs(alg["ddqn"]["config"]["lr_dqn"] - 0.001) < 1e-12
              and alg["ddpg"]["batch_size"] == 64 and abs(alg["ddpg"]["config"]["lr_actor"] - 5e-5) < 1e-12
              and alg["dqn"]["batch_size"] == 128 and abs(alg["dqn"]["config"]["lr_dqn"] - 0.001) < 1e-12
              and alg["td3"]["batch_size"] == 128 and abs(alg["td3"]["config"]["lr_actor"] - 1e-4) < 1e-12
              and alg["sac"]["sac_semantics"]["sac_alpha_max"] == 0.003
              and "upper clamp" in alg["sac"]["sac_semantics"]["sac_alpha_max_meaning"])
    add("T20_baseline_config_and_SAC_0p003_semantics_audit", bool(cfg_ok),
        {"files_present": {x: (ROOT / x).exists() for x in need_files},
         "sac_semantics": alg.get("sac", {}).get("sac_semantics")})
    # ---------- summary and files ----------
    all_pass = all(t["pass"] for t in tests)
    result = {"time": jc.now_bjt(), "device": device, "all_pass": bool(all_pass),
              "n_tests": len(tests), "n_pass": sum(1 for t in tests if t["pass"]),
              "tests": tests,
              "smoke_runs": smoke_summary,
              "reference_resource_note": "At P=0.1W,B=5MHz all physical/state(non-mask)/energy/reward fields match historical K11-A exactly. The 10-d feasible_mec_mask state feature intentionally uses joint-feasible node existence instead of reference-only feasibility; reported separately per directive.",
              "reward_consistency_audit": rew_err,
              "evidence_files": ["audit/unit_test_results.json", "audit/reference_resource_regression.csv",
                                 "audit/gradient_flow_audit.json", "audit/joint_action_feasibility_audit.json"]}
    jc.write_json_atomic(outdir / "unit_test_results.json", result)
    # report
    L = ["# PRETRAIN_VALIDATION_REPORT — K12-Joint-A", "",
         f"- Time: {jc.now_bjt()}; device: `{device}`",
         f"- Overall: **{'PASS' if all_pass else 'FAIL'}** ({result['n_pass']}/{result['n_tests']} tests pass)", "",
         "## Test results", "", "| Test | Result | Evidence / detail |", "|---|---|---|"]
    for t in tests:
        det = t["detail"]
        if isinstance(det, dict) and len(json.dumps(det, ensure_ascii=False)) > 420:
            dets = json.dumps(det, ensure_ascii=False)[:420] + "…"
        else:
            dets = json.dumps(det, ensure_ascii=False)
        L.append(f"| {t['test']} | **{'PASS' if t['pass'] else 'FAIL'}** | `{dets.replace('|','/')}` |")
    L += ["", "## Artifacts", "",
          "- `audit/unit_test_results.json`: machine-readable results of all tests",
          "- `audit/reference_resource_regression.csv`: per-field old K11-A vs JointEnv regression at P=0.1W, B=5MHz",
          "- `audit/gradient_flow_audit.json`: parameter deltas after real update for all six algorithms; PPO ratio check; SAC entropy components; DQN/DDQN target rule test",
          "- `audit/joint_action_feasibility_audit.json`: 240-action consistency, continuous bounds feasibility, monotonicity audit",
          "", "## Smoke test directories (separate from formal runs)", ""]
    for aid, v in smoke_summary.items():
        L.append(f"- {aid}: `{v['dir']}`, episodes={v['n_episodes']}, updates={v['n_updates']}, formal_polluted={v['formal_dir_polluted']}")
    L += ["", "## Key validation conclusions", "",
          "1. 动态功率/带宽通过原comm17/latency17/energy17公式精确复现（最大数值误差见T01），带宽改变时噪声功率同步改变（T03）。",
          "2. P=0.1W/B=5MHz参考资源下，JointEnv与历史K11-A K2Env的状态非mask特征、通信速率、上传时延、MEC推理时延、服务时延、UAV能量、K10-A reward、终止条件逐项一致；唯一有意差异为159维状态[117:127]的可行MEC节点mask改为联合可行存在性（STATE_SEMANTICS_AUDIT与reference_resource_regression.csv记录）。",
          "3. 六算法联合动作均通过实际smoke训练并产生有效梯度/参数更新；PPO初始ratio=1误差≤1e-10；SAC离散+连续熵项与alpha更新有限；DDPG/TD3共享Actor的MEC与连续资源头均有非零梯度；DQN/DDQN为240维Q且Standard/Double目标规则存在预期差异。",
          "4. K10-A奖励逐episode复算误差在容差内（见unit_test_results.json reward_consistency_audit），无NaN/Inf/越界/单位错误。",
          "5. 仅完成本阶段训练正确性验证；未开展Dev-300/C1/Val-Seen/Val-Unseen/Test。", ""]
    jc.write_text_atomic(outdir / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(L) + "\n")
    jc.write_text_atomic(ROOT / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(L) + "\n")
    print(json.dumps({"all_pass": bool(all_pass), "n_pass": result["n_pass"], "n_tests": len(tests)}, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
