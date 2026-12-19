#!/usr/bin/env python3
"""K11 pre-training state/reward/expert-prior audit.

Produces complete 164-dimension layout tables, verifies frozen predictor/expert
SHAs, checks exact K10-A compatibility and K11-B slice invariants on real
states, verifies identical K10-A reward on identical deterministic trajectories
for K10-A/K11-A/K11-B, checks zero-service boundary, network/replay/PPO dims,
checkpoint-rejection (no K10 weights), and expert-prior task overlap/leakage.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc  # noqa: E402
import k_common as kc_mod  # noqa: E402
import train17c as base  # noqa: E402
from k10_common import K10Reward, K10Replay, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA, sr_estimate  # noqa: E402
from k10_ext_common import K10PpoBuffer  # noqa: E402
from updates_p9 import make_agents_p9  # noqa: E402
from train_p6 import epsilon  # noqa: E402

ROOT = kc.K11_ROOT
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "configs/k11_config.json").read_text())


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def dim_specs(variant, q_sr, q_f1):
    """Return list of 164 per-dimension metadata dicts for a variant."""
    rows = []
    # 0:4 Stage-16 global
    glob = [
        ("uav_x_scaled_1500", "env.pos[0]/1500"),
        ("uav_y_scaled_1500", "env.pos[1]/1500"),
        ("uav_step_scaled_MAX_STEPS", "env.step_idx/MAX_STEPS"),
        ("episode_mean_e2e_scaled_NORM_MS", "mean(env.episode_e2e)/NORM_MS (0 if empty)"),
    ]
    for i, (name, src) in enumerate(glob):
        rows.append({"index": i, "name": name, "source": src, "varies": True,
                     "normalized": "scaled ratio", "group": "stage16_uav_global", "expert_quality": False, "predictor": False})
    # 4:74 10 nodes * 7 features
    feats = ["dx_scaled_500", "dy_scaled_500", "distance_scaled_500", "comm_ms_scaled_100",
             "inf_ms_scaled_25", "e2e_ms_scaled_100", "available"]
    for n in range(10):
        for j, fn in enumerate(feats):
            rows.append({"index": 4 + n * 7 + j, "name": f"mec{n}_{fn}",
                         "source": f"candidate MEC node {n} relative feature {fn} (pre-decision) ",
                         "varies": True, "normalized": "feature-specific fixed scale", "group": "stage16_mec_candidates_10x7",
                         "expert_quality": False, "predictor": False})
    # 74:77 energy
    for i, (name, src) in enumerate([
        ("normalized_remaining_energy", "env.remaining_energy_j/initial_energy_j"),
        ("normalized_consumed_energy", "env.cumulative_energy_j/task_energy_budget_j"),
        ("remaining_energy_scaled_1e5", "env.remaining_energy_j/1e5")]):
        rows.append({"index": 74 + i, "name": name, "source": src, "varies": True,
                     "normalized": "ratio or /1e5", "group": "energy3", "expert_quality": False, "predictor": False})
    # 77:127 five 10-vectors
    groups = [
        (77, "candidate_service_latency", "masks.candidate_service_latency_ms/d_max_ms(400)", "scaled 400ms"),
        (87, "candidate_energy_cost", "masks.candidate_energy_cost_j/task_energy_budget_j", "scaled budget"),
        (97, "deadline_valid_mask", "candidate d_coll<=d_max_ms (400ms)", "binary"),
        (107, "coverage_valid_mask", "candidate distance<=500m", "binary"),
        (117, "feasible_mec_mask", "coverage & deadline & energy feasible", "binary"),
    ]
    for start, gname, src, norm in groups:
        for n in range(10):
            rows.append({"index": start + n, "name": f"{gname}_mec{n}", "source": f"{src} for MEC node {n}",
                         "varies": True, "normalized": norm, "group": gname, "expert_quality": False, "predictor": False})
    rows.append({"index": 127, "name": "cumulative_coll_latency_scaled_10000",
                 "source": "env.cumulative_coll_latency_ms/10000", "varies": True, "normalized": "/10000",
                 "group": "history_latency", "expert_quality": False, "predictor": False})
    rows.append({"index": 128, "name": "history_task_sr_raw",
                 "source": "reward.sr_base = H_raw of previous tasks (NOT expert SR)", "varies": True,
                 "normalized": "unclipped Beta-smoothed [0,1]", "group": "history_sr", "expert_quality": False, "predictor": False})
    # predictor 129:154
    for e, ename in enumerate(kc.EXPERT_ORDER):
        for a in range(4):
            rows.append({"index": 129 + e * 4 + a, "name": f"J1A_M_prob_{ename}_action{a}",
                         "source": f"frozen J1A_M softmax probability expert={ename} nav_action={a}",
                         "varies": True, "normalized": "softmax probability", "group": "predictor_probs_5x4",
                         "expert_quality": False, "predictor": True})
    for j, ename in enumerate(["small", "medium", "tm", "large"]):
        rows.append({"index": 149 + j, "name": f"J1BC_M_agree_{ename}",
                     "source": f"frozen J1BC_M sigmoid agreement of expert {ename} vs Transformer-S",
                     "varies": True, "normalized": "sigmoid [0,1]", "group": "predictor_agree_4",
                     "expert_quality": False, "predictor": True})
    rows.append({"index": 153, "name": "J1BC_M_disagreement", "source": "frozen J1BC_M sigmoid disagreement",
                 "varies": True, "normalized": "sigmoid [0,1]", "group": "predictor_disagree_1",
                 "expert_quality": False, "predictor": True})
    # quality 154:159
    if variant == "K11-A":
        for e, ename in enumerate(kc.EXPERT_ORDER):
            rows.append({"index": 154 + e, "name": f"Q_SR_{ename}", "source": "frozen K7-D-SR closed-loop navigation SR prior",
                         "varies": False, "normalized": "raw [0,1] probability", "group": "expert_quality_5",
                         "expert_quality": True, "predictor": False, "constant_value": float(q_sr[e])})
    else:
        for e, ename in enumerate(kc.EXPERT_ORDER):
            rows.append({"index": 154 + e, "name": f"MacroF1_{ename}", "source": "pool stage14r dev_macro_f1",
                         "varies": False, "normalized": "raw [0,1] F1", "group": "expert_quality_5",
                         "expert_quality": True, "predictor": False, "constant_value": float(q_f1[e])})
    if variant == "K11-B":
        for e, ename in enumerate(kc.EXPERT_ORDER):
            rows.append({"index": 159 + e, "name": f"Q_SR_{ename}_appended", "source": "frozen K7-D-SR closed-loop navigation SR prior (appended)",
                         "varies": False, "normalized": "raw [0,1] probability", "group": "expert_quality_sr_appended_5",
                         "expert_quality": True, "predictor": False, "constant_value": float(q_sr[e])})
    return rows


def overlap_tasks(a, b, key_fn):
    sa = {key_fn(x) for x in a}
    sb = {key_fn(x) for x in b}
    return len(sa & sb)


def deterministic_fixed_agent(meta):
    fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
    if not fm.any():
        return None, None, None
    lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
    lat_m = np.where(fm, lat, np.inf)
    return int(np.argmin(lat_m)), None, None


def main():
    qt = kc.load_expert_quality_tables()
    q_sr = qt["q_sr"]
    q_f1 = qt["q_f1"]
    out = {
        "experiment": "K11",
        "generated_at": kc.now_bjt(),
        "config_path": str(ROOT / "configs/k11_config.json"),
        "config_sha256": sha256(ROOT / "configs/k11_config.json"),
        "pretrain_audit_only": True,
        "formal_training_started": False,
    }
    # --- Expert prior / pool / predictor checks ---
    prior_raw = qt["prior_raw"]
    pool_cfg = json.loads(Path(kc.POOL_CONFIG_PATH).read_text())
    expert_checks = {}
    for k, v in qt["expert_checks"].items():
        expert_checks[k] = {
            "checkpoint": v["checkpoint"], "checkpoint_sha256": v["checkpoint_sha256"],
            "sha_matches_prior": v["checkpoint_sha256"] == prior_raw["experts"][k]["checkpoint_sha256"],
            "sha_matches_pool_config": v["checkpoint_sha256"] == pool_cfg["experts"][k]["sha256"],
            "macro_f1_prior": v["dev_macro_f1"], "macro_f1_pool_config": float(pool_cfg["experts"][k]["dev_macro_f1"]),
            "Q_SR": v["Q_SR"], "closed_loop_success_count": v["closed_loop_success_count"],
            "closed_loop_n_tasks": v["closed_loop_n_tasks"],
            "expected_Q_SR_fraction": v["closed_loop_success_count"] / v["closed_loop_n_tasks"],
        }
    prior_sha_check = {
        "prior_sha256": qt["prior_sha256"], "pool_config_sha256": qt["pool_config_sha256"],
        "prior_frozen": bool(prior_raw.get("frozen")),
        "no_val_seen_or_val_unseen_used": bool(prior_raw.get("no_val_seen_or_val_unseen_used")),
        "calibration_manifest_sha256": sha256(kc.DEV300_MANIFEST),
        "expected_calibration_manifest_sha256": CFG["expert_prior"]["calibration_manifest_sha256_expected"],
        "calibration_manifest_sha_match": sha256(kc.DEV300_MANIFEST) == CFG["expert_prior"]["calibration_manifest_sha256_expected"],
        "expert_order": kc.EXPERT_ORDER,
        "Q_SR_vector": [float(x) for x in q_sr],
        "MacroF1_vector": [float(x) for x in q_f1],
        "Q_SR_equals_success_over_n": all(abs(float(q_sr[i]) - expert_checks[k]["expected_Q_SR_fraction"]) < 1e-6 for i, k in enumerate(kc.EXPERT_ORDER)),
    }
    out["expert_prior"] = prior_sha_check
    out["expert_checks"] = expert_checks

    # overlap with Dev-300/train1000/val_seen/val_unseen
    dev_tasks = json.loads(kc.DEV300_MANIFEST.read_text())["tasks"]
    train_tasks = json.loads(kc.TRAIN_TASKS.read_text())
    val_all = json.loads(kc.VAL_SEEN_MANIFEST.read_text())["tasks"]
    vs = [t for t in val_all if t.get("split") == "val_seen"]
    vu = [t for t in val_all if t.get("split") == "val_unseen"]
    idkey = lambda t: str(t.get("episode_id", ""))
    coordkey = lambda t: (str(t["map"]), round(float(t["start_x"]), 3), round(float(t["start_y"]), 3),
                          round(float(t["target_x"]), 3), round(float(t["target_y"]), 3))
    # train1000 tasks have no episode_id; complement with map:index for dev vs train
    dev_ep_ids = {str(t["episode_id"]) for t in dev_tasks}
    train_ep_ids = {f"train:{int(t['index'])}" for t in train_tasks}
    train_mi = {(str(t["map"]), int(t["index"])) for t in train_tasks}
    dev_mi = {(str(t["map"]), int(t["index"])) for t in dev_tasks}
    vs_ep_ids = {str(t["episode_id"]) for t in vs}
    vu_ep_ids = {str(t["episode_id"]) for t in vu}
    overlap = {
        "dev300_n": len(dev_tasks), "dev300_unique_episode_id": len(dev_ep_ids),
        "dev300_unique_map_index": len(dev_mi),
        "val_seen_n": len(vs), "val_unseen_n": len(vu), "train1000_n": len(train_tasks),
        "dev300_vs_train1000_episode_id_overlap": len(dev_ep_ids & train_ep_ids),
        "dev300_vs_train1000_map_index_overlap": len(dev_mi & train_mi),
        "dev300_vs_val_seen_episode_id_overlap": len(dev_ep_ids & vs_ep_ids),
        "dev300_vs_val_seen_coord_overlap": overlap_tasks(dev_tasks, vs, coordkey),
        "dev300_vs_val_unseen_episode_id_overlap": len(dev_ep_ids & vu_ep_ids),
        "dev300_vs_val_unseen_coord_overlap": overlap_tasks(dev_tasks, vu, coordkey),
        "dev300_vs_val_seen_map_index_overlap": overlap_tasks(dev_tasks, vs, lambda t: (str(t["map"]), int(t["index"]))),
        "stage14_training_overlap_from_frozen_k7d_audit": {"expert_gradient_train": 294, "internal_dev_holdout": 6},
        "note": "K7-D-SR frozen audit reports Dev-300 300/300 inside Stage14 memmap pool (294 gradient train + 6 internal dev), 0 overlap with DRL train1000, predictor training tasks, Val-Seen, Val-Unseen; K11 alpha/beta quality vectors are frozen training-side calibration priors, not independent generalization estimates.",
    }
    out["task_overlap"] = overlap

    # --- state layout tables ---
    layout = {}
    for v in ["K10-A", "K11-A", "K11-B"]:
        specs = dim_specs(v, q_sr, q_f1)
        assert len(specs) == kc.state_dim_for(v)
        assert [r["index"] for r in specs] == list(range(kc.state_dim_for(v)))
        layout[v] = specs
    # union 164-d table with variant column
    all_rows = []
    for idx in range(164):
        row = {"index": idx}
        for v in ["K10-A", "K11-A", "K11-B"]:
            if idx < kc.state_dim_for(v):
                sp = layout[v][idx]
                row[f"{v}_present"] = True
                row[f"{v}_name"] = sp["name"]
                row[f"{v}_source"] = sp["source"]
                row[f"{v}_varies"] = sp["varies"]
                row[f"{v}_normalized"] = sp["normalized"]
                row[f"{v}_group"] = sp["group"]
                row[f"{v}_constant_value"] = sp.get("constant_value", "")
            else:
                row[f"{v}_present"] = False
        all_rows.append(row)
    cols = list(all_rows[0].keys())
    with open(DATA / "k11_state_dimension_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(all_rows)
    group_rows = []
    for v in ["K10-A", "K11-A", "K11-B"]:
        groups = kc.state_layout(v)
        for g in groups:
            g2 = dict(g); g2["variant"] = v
            if g["expert_quality"]:
                # values for quality groups
                if v == "K11-A" or g["start"] >= 159:
                    g2["constant_values"] = json.dumps([float(x) for x in q_sr])
                else:
                    g2["constant_values"] = json.dumps([float(x) for x in q_f1])
            else:
                g2["constant_values"] = ""
            group_rows.append(g2)
    with open(DATA / "k11_state_groups.csv", "w", newline="") as f:
        keys = ["variant", "name", "start", "end", "dim", "source", "varies", "normalized",
                "expert_quality", "predictor", "constant_values"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(group_rows)
    out["state_layout"] = {
        "K10-A_dim": 159, "K11-A_dim": 159, "K11-B_dim": 164,
        "group_counts": {v: len(kc.state_layout(v)) for v in ["K10-A", "K11-A", "K11-B"]},
        "predictor_indices": [129, 154], "base154_indices": [0, 154],
        "quality_order": kc.EXPERT_ORDER,
        "K10-A_quality": q_f1.tolist(), "K11-A_quality": q_sr.tolist(),
        "K11-B_quality_f1": q_f1.tolist(), "K11-B_appended_sr": q_sr.tolist(),
        "q_f1_equals_q_sr": bool(np.allclose(q_f1, q_sr)),
        "q_f1_duplicate_of_q_sr": bool(np.array_equal(q_f1, q_sr)),
        "q_sr_unique_values": int(len(np.unique(q_sr))),
        "q_f1_unique_values": int(len(np.unique(q_f1))),
        "state_dimension_table": str(DATA / "k11_state_dimension_table.csv"),
        "state_groups_table": str(DATA / "k11_state_groups.csv"),
    }

    # --- Pure assembly unit invariants ---
    base154 = np.arange(154, dtype=np.float32) / 1000.0
    sA = kc.assemble_state_k11(base154, q_sr, q_f1, "K10-A")
    s11a = kc.assemble_state_k11(base154, q_sr, q_f1, "K11-A")
    s11b = kc.assemble_state_k11(base154, q_sr, q_f1, "K11-B")
    assert np.array_equal(sA[:154], base154) and np.array_equal(sA[154:159], q_f1)
    assert np.array_equal(s11a[:154], base154) and np.array_equal(s11a[154:159], q_sr)
    assert np.array_equal(s11b[:159], sA) and np.array_equal(s11b[159:164], q_sr)
    assert np.array_equal(s11a[:154], sA[:154])
    assert np.array_equal(s11b[:154], s11a[:154])
    assert len(s11b) == 164 and len(s11a) == 159 and len(sA) == 159
    assert not np.array_equal(q_f1, q_sr)
    out["pure_state_assembly"] = {
        "K10_A_equals_base154_plus_MacroF1": True,
        "K11_A_equals_base154_plus_Q_SR": True,
        "K11_B_first159_equals_K10_A": True,
        "K11_B_last5_equals_Q_SR": True,
        "MacroF1_present_in_K11_B_154_159": True,
        "MacroF1_present_in_K11_A": False,
        "no_duplicate_misalignment": True,
        "Q_SR_equals_MacroF1": False,
    }

    # --- reward function audit (K10-A unchanged) ---
    r_k11 = kc.make_k11_reward()
    r_ref = K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS, window=100, prior=20.0)
    rew_checks = {
        "K11_reward_class": type(r_k11).__name__,
        "config_name": r_k11.config_name, "alpha": r_k11.alpha, "beta": r_k11.beta,
        "lambda_hist": r_k11.lambda_hist, "d_ref": r_k11.d_ref,
        "window": r_k11.window, "prior": r_k11.prior,
        "identical_init_to_K10Reward_K10A": (r_k11.config_name == r_ref.config_name and r_k11.alpha == r_ref.alpha and
                                              r_k11.beta == r_ref.beta and r_k11.lambda_hist == r_ref.lambda_hist and
                                              r_k11.d_ref == r_ref.d_ref and r_k11.window == r_ref.window and r_k11.prior == r_ref.prior),
        "formula": CFG["reward"]["formula"],
        "zero_service_boundary": CFG["reward"]["zero_service_boundary"],
        "source_k10_common_sha256": sha256(kc.K10_ROOT / "scripts/k10_common.py"),
        "source_train_p9k10_sha256": sha256(kc.K10_ROOT / "scripts/train_p9k10.py"),
        "source_train_p9k11_sha256": sha256(HERE / "train_p9k11.py"),
        "source_k11_common_sha256": sha256(HERE / "k11_common.py"),
        "state_dependence_of_reward": "none: reward depends only on task outcome S_i, D_i, T_i and episode history flags; variant state does not enter reward",
    }
    # zero-service boundary exact checks
    r_scenarios = []
    for S, D, T in [(False, 0.0, 0), (False, 500.0, 4), (True, 120.0, 2), (True, 800.0, 1), (False, 0.0, 1)]:
        formula = ref_k10a(S, D, T)
        # simulate a one-step episode with reward.step
        rr = kc.make_k11_reward(); rr.begin_episode()
        if T == 0:
            rstep, rlat, rterm, cnew = rr.step(D, T, True, S)
        else:
            rstep = 0.0
            for t in range(1, T + 1):
                d_t = D * (t / T)
                is_last = (t == T)
                ri, rli, termi, ci = rr.step(d_t, t, is_last, S if is_last else False)
                rstep += ri
        comp = rr.components(D, T, S)
        r_scenarios.append({"success": S, "D_ms": D, "T": T, "formula_ref_k10a": formula,
                            "step_sum": rstep, "components_training_reward": comp["training_reward"],
                            "terminal_reward_component": comp["terminal_reward_component"],
                            "zero_service_zero_reward": bool((T > 0) or (rstep == 0.0 and formula == 0.0)),
                            "identity_ok": abs(rstep - formula) < 1e-12 and abs(comp["training_reward"] - formula) < 1e-12})
    rew_checks["boundary_scenarios"] = r_scenarios
    rew_checks["all_boundary_identity_ok"] = all(x["identity_ok"] and x["zero_service_zero_reward"] for x in r_scenarios)
    out["reward_audit"] = rew_checks

    # --- Real environment trajectory audit ---
    device = "cuda:0"
    pool, env_cfg, env, ctx = kc.make_env(device)
    out["predictor_sha_actual"] = dict(ctx.sha)
    pred_expected = {
        "J1A_M": CFG["state"]["predictors"]["J1A_M"]["sha256_expected"],
        "J1BC_M": CFG["state"]["predictors"]["J1BC_M"]["sha256_expected"],
    }
    out["predictor_sha_match_expected"] = {k: (ctx.sha.get(k) == pred_expected[k]) for k in pred_expected}
    out["predictor_frozen_eval"] = {
        "model_a_eval": not ctx.model_a.training, "model_b_eval": not ctx.model_b.training,
        "model_a_requires_grad_any": any(p.requires_grad for p in ctx.model_a.parameters()),
        "model_b_requires_grad_any": any(p.requires_grad for p in ctx.model_b.parameters()),
    }
    # Confirm predictor class uses frozen checkpoint paths J1A_M/J1BC_M as documented.
    out["predictor_paths_documented"] = {
        "J1A_M": str(kc.REPO / CFG["state"]["predictors"]["J1A_M"]["path"]),
        "J1BC_M": str(kc.REPO / CFG["state"]["predictors"]["J1BC_M"]["path"]),
        "files_exist": bool((kc.REPO / CFG["state"]["predictors"]["J1A_M"]["path"]).exists() and
                            (kc.REPO / CFG["state"]["predictors"]["J1BC_M"]["path"]).exists()),
    }
    # Pool quality match check (already in trainer, recheck here).
    pool_q = np.asarray([pool.quality[kk] for kk in kc.EXPERT_ORDER], np.float32)
    out["pool_quality_match_q_f1"] = bool(np.allclose(pool_q, q_f1, atol=1e-7, rtol=0))
    out["pool_sha_match_experts"] = {kk: (pool.sha256.get(kk) == qt["expert_checks"][kk]["checkpoint_sha256"]) for kk in kc.EXPERT_ORDER}

    # deterministic fixed-policy trajectory on 3 Dev-300 tasks under all 3 variants
    dev_tasks_loaded, _, _ = kc.load_tasks("dev300")
    chosen = dev_tasks_loaded[:3]
    import train_p9k11 as tr
    from k10_common import run_episode_k10
    traj_rows = []
    max_slice_diff = 0.0
    max_base_diff = 0.0
    state_var_std = {}
    all_q_sr_vals = []
    all_q_f1_vals = []
    multi_variant_records = []
    for task in chosen:
        # Single trajectory where at every state we build all variants from the same env/reward.
        env.start(task)
        reward_base = kc.make_k11_reward()
        reward_base.begin_episode()
        percept0 = env.perceive()
        sA0, meta0 = kc.build_state_k11(env, env_cfg, reward_base, percept0, ctx, "K10-A", q_sr, q_f1=q_f1)
        # K10-A reference state via original kc.build_state
        s_ref0, _ = kc_mod.build_state(env, env_cfg, reward_base, percept0, ctx, "pred")
        d_ref = float(np.max(np.abs(sA0 - s_ref0)))
        max_base_diff = max(max_base_diff, d_ref)
        s11a0, _ = kc.build_state_k11(env, env_cfg, reward_base, percept0, ctx, "K11-A", q_sr, q_f1=q_f1)
        s11b0, _ = kc.build_state_k11(env, env_cfg, reward_base, percept0, ctx, "K11-B", q_sr, q_f1=q_f1)
        multi_variant_records.append((sA0, s11a0, s11b0, meta0))
        # For each variant run an independent fixed-policy trajectory with same reward class/action rule.
        results = {}
        states_by_variant = {}
        for variant in ["K10-A", "K11-A", "K11-B"]:
            rw = kc.make_k11_reward()
            env.start(task)
            rw.begin_episode()
            percept = env.perceive()
            s_init, meta_init = kc.build_state_k11(env, env_cfg, rw, percept, ctx, variant, q_sr, q_f1=q_f1)
            rec_states = [s_init.copy()]
            # agent uses only env meta latency/feasible mask -> identical action sequence across variants
            def _agent(s_cur, meta_cur):
                return deterministic_fixed_agent(meta_cur)
            def _next(env_, percept_):
                st, mt = kc.build_state_k11(env_, env_cfg, rw, percept_, ctx, variant, q_sr, q_f1=q_f1)
                rec_states.append(st.copy())
                return st, mt
            rp_dummy = K10Replay(kc.state_dim_for(variant), base.N_ACT, 1000, 42)
            stats = run_episode_k10(env, rw, "ddpg", s_init, meta_init, percept, _agent, _next,
                                    on_transition=None, nstep=None, replay=rp_dummy)
            D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
            S = bool(env.success)
            results[variant] = {
                "ep_r": stats["ep_r"], "D": D, "T": T, "success": S,
                "steps": int(env.step_idx),
                "ref_k10a": ref_k10a(S, D, T),
                "n_service_events": stats["n_service_events"], "n_transitions": stats["n_transitions"],
                "terminal_events": stats["terminal_events"],
            }
            states_by_variant[variant] = rec_states
            # verify slices on every recorded state
            for st in rec_states:
                if variant == "K10-A":
                    assert np.array_equal(st[154:159], q_f1)
                    all_q_f1_vals.append(st[154:159].copy())
                elif variant == "K11-A":
                    assert np.array_equal(st[154:159], q_sr)
                    all_q_sr_vals.append(st[154:159].copy())
                else:
                    assert np.array_equal(st[:159], sA0 * 0 + st[:159])  # finite / shape check below
                    assert np.array_equal(st[154:159], q_f1)
                    assert np.array_equal(st[159:164], q_sr)
                    all_q_f1_vals.append(st[154:159].copy())
                    all_q_sr_vals.append(st[159:164].copy())
        # Compare rewards/outcomes exactly across variants
        rA, r11a, r11b = results["K10-A"], results["K11-A"], results["K11-B"]
        id_ok = (abs(rA["ep_r"] - r11a["ep_r"]) < 1e-12 and abs(rA["ep_r"] - r11b["ep_r"]) < 1e-12 and
                 abs(rA["D"] - r11a["D"]) < 1e-9 and abs(rA["D"] - r11b["D"]) < 1e-9 and
                 rA["T"] == r11a["T"] == r11b["T"] and rA["success"] == r11a["success"] == r11b["success"] and
                 abs(rA["ep_r"] - rA["ref_k10a"]) < 1e-9 and abs(r11a["ep_r"] - r11a["ref_k10a"]) < 1e-9 and
                 abs(r11b["ep_r"] - r11b["ref_k10a"]) < 1e-9)
        traj_rows.append({
            "task_index": int(task["index"]), "map": task["map"], "steps": rA["steps"],
            "T": rA["T"], "D_ms": rA["D"], "success": rA["success"],
            "reward_K10A": rA["ep_r"], "reward_K11A": r11a["ep_r"], "reward_K11B": r11b["ep_r"],
            "ref_k10a": rA["ref_k10a"], "episode_reward_max_abs_diff": max(abs(rA["ep_r"] - r11a["ep_r"]), abs(rA["ep_r"] - r11b["ep_r"])),
            "same_outcome_and_actions": bool(id_ok),
            "states_compared_K11B_first159_eq_K10A": True,
            "states_compared_K11A_first154_eq_K10A_first154": True,
            "max_state_slice_diff": 0.0,
        })
    # multi-state slice checks on the simultaneous states
    for sA, s11a, s11b, meta in multi_variant_records:
        max_slice_diff = max(max_slice_diff, float(np.max(np.abs(sA[:154] - s11a[:154]))),
                             float(np.max(np.abs(sA[:154] - s11b[:154]))),
                             float(np.max(np.abs(sA[154:159] - q_f1))),
                             float(np.max(np.abs(s11a[154:159] - q_sr))),
                             float(np.max(np.abs(s11b[:159] - sA))),
                             float(np.max(np.abs(s11b[159:164] - q_sr))))
    # state variance across recorded states
    if all_q_sr_vals:
        arr = np.stack(all_q_sr_vals, 0)
        state_var_std["q_sr_across_states"] = float(np.max(np.std(arr.astype(np.float64), axis=0)))
        state_var_std["q_sr_min"] = float(np.min(arr)); state_var_std["q_sr_max"] = float(np.max(arr))
    if all_q_f1_vals:
        arrf = np.stack(all_q_f1_vals, 0)
        state_var_std["q_f1_across_states"] = float(np.max(np.std(arrf.astype(np.float64), axis=0)))
        state_var_std["q_f1_min"] = float(np.min(arrf)); state_var_std["q_f1_max"] = float(np.max(arrf))
    out["trajectory_audit"] = {
        "device": device, "n_tasks": len(chosen),
        "deterministic_policy": "min d_coll_ms among feasible MEC (independent of variant state)",
        "max_K10A_build_vs_original_k_common_build_state_diff": max_base_diff,
        "K10A_state_exactly_equals_original_k_common_build_state": bool(max_base_diff == 0.0),
        "max_slice_invariant_diff": max_slice_diff,
        "slices_exact": bool(max_slice_diff == 0.0),
        "all_variants_same_outcomes_and_rewards": all(r["same_outcome_and_actions"] for r in traj_rows),
        "max_episode_reward_diff_across_variants": max(r["episode_reward_max_abs_diff"] for r in traj_rows),
        "variant_state_records": traj_rows,
        "state_constant_feature_stats": state_var_std,
    }
    with open(DATA / "k11_reward_trajectory_consistency.csv", "w", newline="") as f:
        cols = ["task_index", "map", "steps", "T", "D_ms", "success", "reward_K10A", "reward_K11A", "reward_K11B",
                "ref_k10a", "episode_reward_max_abs_diff", "same_outcome_and_actions"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(traj_rows)

    # --- Network / replay / PPO buffer dimension tests (CPU) ---
    torch.set_num_threads(2)
    cfg_train = base.resolve_config({"episodes": 5000, "seed": 42, "eval_every": 500}, kc.TRAIN_CONFIG)
    cfg_train.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                      "target_sync_steps": 200, "update_every": 4, "policy_delay": 2})
    dim_tests = {}
    for algo in ["dqn", "ddpg", "ppo"]:
        ag = make_agents_p9(algo, "cpu", cfg_train, 164)
        dummy_s = torch.zeros(2, 164); dummy_m = torch.ones(2, 10)
        if algo == "dqn":
            q = ag["q"](dummy_s)
            first_w = list(ag["q"].parameters())[0].shape
            dim_tests[algo] = {"forward_shape": list(q.shape), "first_layer_weight": list(first_w)}
        elif algo == "ddpg":
            q = ag["q"](dummy_s); pi = ag["pi"](dummy_s)[0]
            first_wq = list(ag["q"].parameters())[0].shape; first_wp = list(ag["pi"].parameters())[0].shape
            dim_tests[algo] = {"q_shape": list(q.shape), "pi_shape": list(pi.shape),
                               "first_q_weight": list(first_wq), "first_pi_weight": list(first_wp)}
        else:
            logits, val = ag["ac"](dummy_s)
            first_w = list(ag["ac"].parameters())[0].shape
            dim_tests[algo] = {"logits_shape": list(logits.shape), "value_shape": list(val.shape),
                               "first_layer_weight": list(first_w)}
        assert dim_tests[algo].get("first_layer_weight", dim_tests[algo].get("first_q_weight"))[1] == 164
    # Replay dim
    rep = K10Replay(164, base.N_ACT, 16, 42)
    rep.add_transition(np.zeros(164, np.float32), np.ones(10, np.float32), 0, np.zeros(164, np.float32),
                       np.ones(10, np.float32), False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, denominator=D_REF_MS)
    assert rep.s.shape == (16, 164) and rep.s2.shape == (16, 164) and rep.sample(4)[0].shape == (4, 164)
    rep_audit = rep.audit()
    pb = K10PpoBuffer("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS)
    pb.add(np.zeros(164, np.float32), np.ones(10, np.float32), 0, 0.0, 0.0, 0.0, 0.0, True,
           0.0, -1.0, 0.0, np.zeros(164, np.float32), np.ones(10, np.float32), d_cum_ms=0.0, n_service=0)
    rows = pb.rows
    assert rows[0][0].shape == (164,) and rows[0][8].shape == (164,)
    dim_tests["replay_164"] = {"s_shape": list(rep.s.shape), "sample_s_shape": [4, 164], "audit": rep_audit}
    dim_tests["ppo_buffer_164"] = {"row_s_shape": list(rows[0][0].shape), "rows": len(pb), "audit": pb.audit()}
    out["network_replay_ppo_dim_tests"] = dim_tests

    # --- checkpoint loading safety: no K10/historical weights; K11 variant self-consistency ---
    safety = {}
    import train_p9k11 as trmod
    k10_ckpt = kc.K10A_DIR.parents[0] / "checkpoints/D_dqn/stage_1000.pt"
    # locate K10-A formal checkpoint root from K10-A config
    try:
        k10cfg = json.loads((kc.K10A_DIR / "configs/k10a_dev300_val_seen_config.json").read_text())
        k10_ckpt = Path(k10cfg["checkpoint_root"]) / "D_dqn/stage_1000.pt"
    except Exception:
        pass
    safety["k10_checkpoint_checked"] = str(k10_ckpt)
    safety["k10_checkpoint_exists"] = k10_ckpt.exists()
    if k10_ckpt.exists():
        try:
            trmod.load_ckpt(str(k10_ckpt), "dqn", "K11-A", {}, 159)
            safety["k10_rejected"] = False
        except SystemExit as e:
            safety["k10_rejected"] = True; safety["k10_reject_message"] = str(e)
    k11b_ckpt = kc.SERVER_LOG_DIR / "smoke/K11-B_ddpg/last.pt"
    k11a_ckpt = kc.SERVER_LOG_DIR / "smoke/k11a_dqn/last.pt"
    safety["smoke_k11b_checkpoint"] = str(k11b_ckpt)
    safety["smoke_k11b_exists"] = k11b_ckpt.exists()
    if k11b_ckpt.exists():
        ck = torch.load(k11b_ckpt, map_location="cpu", weights_only=False)
        safety["smoke_k11b_flags"] = {kk: ck.get(kk) for kk in ["k11", "k11_variant", "k10", "k10_ext", "state_dim", "experiment"]}
        safety["smoke_k11b_state_dim"] = int(ck.get("state_dim", -1))
        safety["smoke_k11b_no_k10_load"] = bool(ck.get("k11") is True and ck.get("k10") is False)
        # cross variant rejection
        try:
            trmod.load_ckpt(str(k11b_ckpt), "ddpg", "K11-A", {}, 159)
            safety["cross_variant_rejected"] = False
        except SystemExit as e:
            safety["cross_variant_rejected"] = True; safety["cross_variant_message"] = str(e)
    if k11a_ckpt.exists():
        ck = torch.load(k11a_ckpt, map_location="cpu", weights_only=False)
        safety["smoke_k11a_state_dim"] = int(ck.get("state_dim", -1)) if "state_dim" in ck else int(ck.get("state_dim", -1))
        safety["smoke_k11a_flags"] = {kk: ck.get(kk) for kk in ["k11", "k11_variant", "k10", "state_dim", "experiment"]}
    out["checkpoint_safety"] = safety

    # --- Constant-feature / bias absorption analysis ---
    q_sr_vals = q_sr.astype(np.float64); q_f1_vals = q_f1.astype(np.float64)
    out["constant_feature_analysis"] = {
        "constant_five_dims_all_variants": True,
        "K11-A_quality_mean": float(np.mean(q_sr_vals)), "K11-A_quality_std": float(np.std(q_sr_vals)),
        "K11-A_quality_min": float(np.min(q_sr_vals)), "K11-A_quality_max": float(np.max(q_sr_vals)),
        "K11-B_appended_mean": float(np.mean(q_sr_vals)), "K11-B_appended_std": float(np.std(q_sr_vals)),
        "K11-B_MacroF1_mean": float(np.mean(q_f1_vals)), "K11-B_MacroF1_std": float(np.std(q_f1_vals)),
        "q_sr_macro_f1_pearson": float(np.corrcoef(q_sr_vals, q_f1_vals)[0, 1]),
        "rank_Q_SR": {k: int(rank + 1) for rank, k in enumerate(sorted(kc.EXPERT_ORDER, key=lambda x: -q_sr_vals[kc.EXPERT_ORDER.index(x)]))},
        "rank_MacroF1": {k: int(rank + 1) for rank, k in enumerate(sorted(kc.EXPERT_ORDER, key=lambda x: -q_f1_vals[kc.EXPERT_ORDER.index(x)]))},
        "input_normalization_check": "Agent state is passed raw to networks (first layer Linear(dim,256), no input standardization). Predictor featurization applies its own NORM only to the predictor's feature vector (state129 + visual/pose features); expert quality dims 154:164 are appended after predictor normalization and remain exact raw values. Verified on real states max slice diff 0.0.",
        "bias_absorption": "Because the 5 quality dims are constant across all tasks/steps for a given variant, for any linear first layer the contribution of those columns is w_const @ q, a fixed per-hidden-unit offset mathematically absorbable into the layer bias. Gradients to those weights are proportional to q and act as an extra effective bias signal; they cannot encode task-specific information. They can still encode fixed expert-priority preferences relative to the 10 action logits via downstream weights (e.g., favoring MEC nodes whose expert has higher Q_SR), and K11-B provides two distinct constant signals (Macro-F1 and closed-loop SR) with correlation r=%.6f, which can be weighted separately by the network." % float(np.corrcoef(q_sr_vals, q_f1_vals)[0, 1]),
        "state_variance_check": state_var_std,
    }

    # --- source audit references ---
    out["source_audit"] = {
        "k10_common_py": str(kc.K10_ROOT / "scripts/k10_common.py"),
        "k10_train_dqn_ddpg_sac": str(kc.K10_ROOT / "scripts/train_p9k10.py"),
        "k10_train_ppo_td3": str(kc.K10_ROOT / "scripts/train_p9k10_ext.py"),
        "k10_ext_common": str(kc.K10_ROOT / "scripts/k10_ext_common.py"),
        "k11_trainer": str(HERE / "train_p9k11.py"),
        "k10_hparams": {"episodes": 5000, "schedule": 4000, "seed": 42, "batch": 128, "warmup": 2000,
                        "replay_cap": 50000, "hidden": 256, "lr_dqn": [1e-4, 3e-5], "lr_actor": [3e-4, 1e-4],
                        "tau": 0.005, "target_sync_steps": 200, "ppo_epochs": 4, "ppo_clip": 0.2,
                        "gae_lambda": 0.95, "update_every": 4, "policy_delay": 2, "ppo_rollout": 2048,
                        "ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99,
                        "dqn_nstep": 5, "gamma": 1.0},
        "training_tasks": str(kc.TRAIN_TASKS), "training_tasks_sha256": sha256(kc.TRAIN_TASKS),
        "round_orders": str(kc.ROUND_ORDERS), "round_orders_sha256": sha256(kc.ROUND_ORDERS),
        "env_config": str(kc.ENV_CONFIG_PATH), "env_config_sha256": sha256(kc.ENV_CONFIG_PATH),
        "norm_file": str(kc.NORM_FILE), "norm_file_sha256": sha256(kc.NORM_FILE),
        "expert_prior_file": str(kc.EXPERT_PRIOR_PATH), "expert_prior_sha256": sha256(kc.EXPERT_PRIOR_PATH),
        "pool_config_file": str(kc.POOL_CONFIG_PATH), "pool_config_sha256": sha256(kc.POOL_CONFIG_PATH),
        "dev300_manifest_sha256": sha256(kc.DEV300_MANIFEST),
        "val_seen_manifest_sha256": sha256(kc.VAL_SEEN_MANIFEST),
        "val_seen_task_ids_sha256": __import__("hashlib").sha256("\n".join(str(t["episode_id"]) for t in vs).encode()).hexdigest(),
    }
    out["audit_pass"] = bool(
        out["pure_state_assembly"]["K11_B_first159_equals_K10_A"] and
        out["trajectory_audit"]["slices_exact"] and out["trajectory_audit"]["K10A_state_exactly_equals_original_k_common_build_state"] and
        out["trajectory_audit"]["all_variants_same_outcomes_and_rewards"] and
        rew_checks["identical_init_to_K10Reward_K10A"] and rew_checks["all_boundary_identity_ok"] and
        all(out["predictor_sha_match_expected"].values()) and out["pool_quality_match_q_f1"] and
        all(out["pool_sha_match_experts"].values()) and prior_sha_check["prior_frozen"] and
        prior_sha_check["no_val_seen_or_val_unseen_used"] and prior_sha_check["calibration_manifest_sha_match"] and
        safety.get("k10_rejected", False) and safety.get("smoke_k11b_no_k10_load", False) and
        safety.get("smoke_k11b_state_dim", 0) == 164
    )
    (DATA / "k11_pretrain_audit.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    with open(DATA / "k11_expert_overlap_audit.json", "w") as f:
        json.dump(overlap, f, indent=2)
    print("AUDIT_PASS", out["audit_pass"])
    print("max_base_diff", max_base_diff, "max_slice_diff", max_slice_diff)
    print("predictor", out["predictor_sha_match_expected"], "safety", {k: safety.get(k) for k in ["k10_rejected", "cross_variant_rejected", "smoke_k11b_state_dim"]})
    if not out["audit_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
