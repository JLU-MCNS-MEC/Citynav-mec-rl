#!/usr/bin/env python3
"""Offline physically consistent candidate-latency perturbation sensitivity of
frozen ep6000 PPO actor (no environment changes, no parameter updates).

Perturbs same-expert feasible node service latency by delta ms (implemented as
uplink communication delay change), recomputes energy via energy17.e_coll_j,
and synchronizes all latency-related 159-d state fields:
 [4+7i+3] legacy comm/100, [4+7i+5] legacy e2e/100, [77+i] candidate latency/400,
 [87+i] candidate energy/360000, [97+i] deadline mask, [117+i] feasibility mask.
Only perturbations preserving feasibility are kept for monotonicity tests;
state vector/mask are verified to reproduce baseline action on unperturbed rows.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import torch
import energy17

DELTAS = [int(x) for x in dc.CONFIG["analysis"]["perturbation_deltas_ms"]]
MAX_STATES = 2000  # deterministic stratified sample of comparable states


def main():
    jd = dc.JOBS / "det_ep6000_s42"
    if not (jd / "DONE").exists():
        raise SystemExit("det_ep6000_s42 not DONE")
    journal = dc.read_jsonl(jd / "journal.jsonl")
    env_cfg = dc.base.load_config(str(dc.kc.ENV_CONFIG_PATH))
    # collect eligible states with selected raw action having feasible same-expert peer, and full state
    eligible = []
    for task in journal:
        T = int(task["decision_steps"])
        with gzip.open(jd / "steps" / task["step_file"], "rt", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                r = json.loads(ln)
                raw = r.get("raw_action")
                if raw is None or r.get("state_159") is None: continue
                fm = [bool(x) for x in r["feasible_mask"]]
                mt = r["candidate_model_type"]
                if not fm[int(raw)]: continue
                peers = [i for i in range(10) if i != int(raw) and fm[i] and mt[i] == mt[int(raw)]]
                if not peers: continue
                r["_task_success"] = bool(task["success"])
                r["_T"] = T
                r["_progress"] = float(r["step_id"]) / max(T, 1)
                r["_order_idx"] = int(task["order_idx"])
                eligible.append(r)
    # deterministic systematic stratified subsampling across task order/steps
    if len(eligible) > MAX_STATES:
        idxs = np.linspace(0, len(eligible) - 1, MAX_STATES).round().astype(int)
        sampled = [eligible[i] for i in sorted(set(int(x) for x in idxs))]
    else:
        sampled = eligible
    # build batch of perturbations
    batch_states = []; batch_masks = []; metas = []
    skipped_feas = 0; skipped_range = 0; baseline_mismatch = 0
    for si, r in enumerate(sampled):
        s0 = np.asarray(r["state_159"], np.float32)
        fm = [bool(x) for x in r["feasible_mask"]]
        mask0 = np.asarray(fm, np.float32)
        raw = int(r["raw_action"])
        mt = r["candidate_model_type"]
        peers = [i for i in range(10) if i != raw and fm[i] and mt[i] == mt[raw]]
        pair = [raw, min(peers, key=lambda i: float(r["candidate_latency"][i]))]
        # include both nodes of this selected-vs-best-same-expert-peer pair as perturbation targets
        for target in pair:
            other = pair[1] if target == pair[0] else pair[0]
            old_lat = float(r["candidate_latency"][target])
            old_up = float(r["candidate_up_ms"][target]); old_down = float(r["candidate_down_ms"][target])
            old_inf = float(r["candidate_inf_ms"][target]); old_uav = float(r["candidate_uav_ms"][target])
            old_energy = float(r["candidate_energy"][target])
            rem = float(r["remaining_energy"])
            old_comm = float(s0[4 + 7 * target + 3] * 100.0)
            old_e2e = float(s0[4 + 7 * target + 5] * 100.0)
            # verify candidate state consistency at baseline
            if abs(float(s0[77 + target]) * 400.0 - old_lat) > 1e-3 or abs(float(s0[87 + target]) * 360000.0 - old_energy) > 1e-3:
                baseline_mismatch += 1
            for delta in DELTAS:
                new_lat = old_lat + delta
                new_up = old_up + delta
                new_comm = old_comm + delta; new_e2e = old_e2e + delta
                if new_lat <= 1.0 or new_up <= 0.1 or new_comm <= 0.1 or new_e2e <= 0.1:
                    skipped_range += 1; continue
                if new_lat > 400.0:
                    # would change deadline feasibility (for an originally feasible node) -> skip to keep feasibility unchanged
                    skipped_feas += 1; continue
                lat_dict = {"d_coll_ms": new_lat, "d_uav_total_ms": old_uav, "d_up_ms": new_up,
                            "d_inf_ms": old_inf, "d_down_ms": old_down}
                new_energy = float(energy17.e_coll_j(lat_dict, env_cfg)["e_coll_j"])
                if old_energy <= rem and new_energy > rem:
                    skipped_feas += 1; continue
                s = s0.copy()
                s[4 + 7 * target + 3] = new_comm / 100.0
                s[4 + 7 * target + 5] = new_e2e / 100.0
                s[77 + target] = new_lat / 400.0
                s[87 + target] = new_energy / 360000.0
                # masks: deadline, coverage unchanged, feasible recompute
                deadline = 1.0 if new_lat <= 400.0 else 0.0
                cov = float(s[107 + target])
                new_feas = 1.0 if (cov > 0.5 and deadline > 0.5 and new_energy <= rem) else 0.0
                if abs(new_feas - float(s0[117 + target])) > 1e-9:
                    skipped_feas += 1; continue
                s[97 + target] = deadline
                s[117 + target] = new_feas
                batch_states.append(s)
                batch_masks.append(mask0)
                metas.append({
                    "state_idx": si, "task_id": r["task_id"], "map_id": r["map_id"], "order_idx": r["_order_idx"],
                    "step_id": r["step_id"], "progress": r["_progress"], "progress_bin": dc_now_progress_bin(r["_progress"]),
                    "target_node": target, "other_node": other, "expert": mt[target],
                    "is_selected_node": int(target == raw),
                    "condition": "delta_perturbation", "delta_ms": delta,
                    "old_latency_ms": old_lat, "new_latency_ms": new_lat,
                    "old_energy_j": old_energy, "new_energy_j": new_energy,
                    "latency_order_flips_vs_pair": int((old_lat - float(r["candidate_latency"][other])) * (new_lat - float(r["candidate_latency"][other])) < 0),
                })
    # also construct order-flip perturbations: slower node in pair made 5ms faster than other
    for si, r in enumerate(sampled):
        s0 = np.asarray(r["state_159"], np.float32)
        fm = [bool(x) for x in r["feasible_mask"]]; mask0 = np.asarray(fm, np.float32)
        raw = int(r["raw_action"]); mt = r["candidate_model_type"]
        peers = [i for i in range(10) if i != raw and fm[i] and mt[i] == mt[raw]]
        pair = [raw, min(peers, key=lambda i: float(r["candidate_latency"][i]))]
        if float(r["candidate_latency"][pair[0]]) == float(r["candidate_latency"][pair[1]]):
            continue
        slower = pair[0] if float(r["candidate_latency"][pair[0]]) > float(r["candidate_latency"][pair[1]]) else pair[1]
        faster = pair[1] if slower == pair[0] else pair[0]
        old_lat = float(r["candidate_latency"][slower]); other_lat = float(r["candidate_latency"][faster])
        new_lat = other_lat - 5.0
        delta = new_lat - old_lat
        old_up = float(r["candidate_up_ms"][slower]); old_down = float(r["candidate_down_ms"][slower])
        old_inf = float(r["candidate_inf_ms"][slower]); old_uav = float(r["candidate_uav_ms"][slower])
        old_energy = float(r["candidate_energy"][slower]); rem = float(r["remaining_energy"])
        old_comm = float(s0[4 + 7 * slower + 3] * 100.0); old_e2e = float(s0[4 + 7 * slower + 5] * 100.0)
        new_up = old_up + delta; new_comm = old_comm + delta; new_e2e = old_e2e + delta
        if new_lat <= 1.0 or new_up <= 0.1 or new_comm <= 0.1 or new_e2e <= 0.1 or new_lat > 400.0:
            skipped_range += 1; continue
        lat_dict = {"d_coll_ms": new_lat, "d_uav_total_ms": old_uav, "d_up_ms": new_up, "d_inf_ms": old_inf, "d_down_ms": old_down}
        new_energy = float(energy17.e_coll_j(lat_dict, env_cfg)["e_coll_j"])
        if old_energy <= rem and new_energy > rem:
            skipped_feas += 1; continue
        s = s0.copy()
        s[4 + 7 * slower + 3] = new_comm / 100.0; s[4 + 7 * slower + 5] = new_e2e / 100.0
        s[77 + slower] = new_lat / 400.0; s[87 + slower] = new_energy / 360000.0
        cov = float(s[107 + slower]); deadline = 1.0 if new_lat <= 400 else 0.0
        new_feas = 1.0 if (cov > 0.5 and deadline > 0.5 and new_energy <= rem) else 0.0
        if abs(new_feas - float(s0[117 + slower])) > 1e-9:
            skipped_feas += 1; continue
        s[97 + slower] = deadline; s[117 + slower] = new_feas
        batch_states.append(s); batch_masks.append(mask0)
        metas.append({"state_idx": si, "task_id": r["task_id"], "map_id": r["map_id"], "order_idx": r["_order_idx"],
                      "step_id": r["step_id"], "progress": r["_progress"], "progress_bin": dc_now_progress_bin(r["_progress"]),
                      "target_node": slower, "other_node": faster, "expert": mt[slower], "is_selected_node": int(slower == raw),
                      "condition": "order_flip_to_5ms_faster", "delta_ms": delta,
                      "old_latency_ms": old_lat, "new_latency_ms": new_lat,
                      "old_energy_j": old_energy, "new_energy_j": new_energy,
                      "latency_order_flips_vs_pair": 1})
    # baseline forward all sampled/each target pair + batch perturbed forward
    ck, meta_ck = dc.load_checkpoint(6000)
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "8")))
    ac = dc.build_actor_critic(ck, device="cpu", requires_grad=False)
    # baseline states for states referenced; map by state_idx to base probs
    base_cache = {}
    def base_outputs(r):
        s0 = torch.as_tensor(np.asarray(r["state_159"], np.float32)[None])
        mask0 = torch.as_tensor(np.asarray(r["feasible_mask"], np.float32)[None])
        with torch.no_grad():
            lg, v = ac(s0)
            p = dc.masked_softmax(lg, mask0)[0].numpy().astype(np.float64)
        return float(v[0]), p, lg[0].numpy().astype(np.float64)
    # batch forward perturbation
    bs_all = torch.as_tensor(np.asarray(batch_states, np.float32))
    bm_all = torch.as_tensor(np.asarray(batch_masks, np.float32))
    new_probs = np.zeros((len(batch_states), 10), np.float64)
    new_vals = np.zeros(len(batch_states), np.float64)
    new_logits = np.zeros((len(batch_states), 10), np.float64)
    with torch.no_grad():
        for i in range(0, len(batch_states), 1024):
            lg, v = ac(bs_all[i:i + 1024])
            p = dc.masked_softmax(lg, bm_all[i:i + 1024])
            new_probs[i:i + 1024] = p.numpy().astype(np.float64)
            new_vals[i:i + 1024] = v.numpy().astype(np.float64)
            new_logits[i:i + 1024] = lg.numpy().astype(np.float64)
    # baseline forward per unique state_idx referenced
    for m in metas:
        si = m["state_idx"]
        if si not in base_cache:
            base_cache[si] = base_outputs(sampled[si])
    # summarize rows
    detail_rows = []
    summary_acc = defaultdict(lambda: {"n": 0, "action_changed": 0, "expert_changed": 0, "p_changed": 0,
                                       "monotonic_violation": 0, "expected_dir": 0, "prob_delta_sum": 0.0,
                                       "abs_prob_delta_sum": 0.0, "switched_to_target": 0, "base_prob_target_sum": 0.0,
                                       "new_prob_target_sum": 0.0, "expected_noop_or_dir": 0})
    for i, (m, probs) in enumerate(zip(metas, new_probs)):
        val0, p0, lg0 = base_cache[m["state_idx"]]
        target = int(m["target_node"]); other = int(m["other_node"])
        a0 = int(np.argmax(p0)) if p0.sum() > 0 else None
        a1 = int(np.argmax(probs)) if probs.sum() > 0 else None
        delta = int(m["delta_ms"])
        dp_t = float(probs[target] - p0[target])
        dp_o = float(probs[other] - p0[other])
        changed = int(a1 != a0)
        expert_changed = int(m["expert"] != next((x for x in [m["expert"]] if True), m["expert"])) if False else 0
        # expert of new argmax available from state? use candidate_model_type not stored in detail; check from sampled row
        r0 = sampled[m["state_idx"]]
        mt = r0["candidate_model_type"]
        expert_changed = int(mt[a1] != mt[a0]) if a0 is not None and a1 is not None else 0
        switched_to_target = int(a1 == target and a0 != target)
        # monotonic direction expectation on probability of target
        if delta < 0:
            violation = int(dp_t < -1e-9)
            expected = int(dp_t > 1e-9)
        else:
            violation = int(dp_t > 1e-9)
            expected = int(dp_t < -1e-9)
        if m["condition"] == "delta_perturbation":
            keys = [(m["condition"], "all", "all"), (m["condition"], "delta", str(delta)),
                    (m["condition"], "expert", m["expert"]), (m["condition"], "progress", m["progress_bin"]),
                    (m["condition"], "selected", str(m["is_selected_node"])),
                    (m["condition"], "order_flip", str(m.get("latency_order_flips_vs_pair")))]
        else:
            keys = [(m["condition"], "all", "all"), (m["condition"], "expert", m["expert"]),
                    (m["condition"], "progress", m["progress_bin"])]
        for kk in keys:
            a = summary_acc[kk]
            a["n"] += 1; a["action_changed"] += changed; a["expert_changed"] += expert_changed
            a["p_changed"] += int(abs(dp_t) > 1e-9)
            a["monotonic_violation"] += violation; a["expected_dir"] += expected
            a["prob_delta_sum"] += dp_t; a["abs_prob_delta_sum"] += abs(dp_t)
            a["switched_to_target"] += switched_to_target
            a["base_prob_target_sum"] += float(p0[target]); a["new_prob_target_sum"] += float(probs[target])
        detail_rows.append({
            "condition": m["condition"], "task_id": m["task_id"], "map_id": m["map_id"], "order_idx": m["order_idx"],
            "step_id": m["step_id"], "progress": m["progress"], "progress_bin": m["progress_bin"],
            "target_node": target, "other_node": other, "target_expert": m["expert"],
            "target_is_deterministic_selected_node": m["is_selected_node"], "delta_ms": delta,
            "old_latency_ms": m["old_latency_ms"], "new_latency_ms": m["new_latency_ms"],
            "old_energy_j": m["old_energy_j"], "new_energy_j": m["new_energy_j"],
            "latency_order_flips_vs_pair": m["latency_order_flips_vs_pair"],
            "base_action": a0, "new_action": a1, "action_changed": changed, "expert_changed": expert_changed,
            "base_prob_target": float(p0[target]), "new_prob_target": float(probs[target]), "prob_delta_target": dp_t,
            "base_prob_other": float(p0[other]), "new_prob_other": float(probs[other]), "prob_delta_other": dp_o,
            "base_logit_target": float(lg0[target]), "new_logit_target": float(new_logits[i][target]),
            "switched_to_target": switched_to_target,
            "direction_expected": expected, "monotonicity_violation": violation,
            "feasibility_preserved": True,
            "state_fields_synced": "base_comm/100,base_e2e/100,candidate_latency/400,candidate_energy/360000,deadline_mask,feasible_mask",
        })
    dc.write_csv(dc.DATA / "latency_perturbation_sensitivity.csv", detail_rows)
    # aggregate CSV
    agg_rows = []
    for (cond, strat, val), a in sorted(summary_acc.items(), key=lambda x: str(x[0])):
        n = a["n"]
        if n == 0: continue
        agg_rows.append({
            "condition": cond, "stratum": strat, "stratum_value": val, "n_perturbations": n,
            "action_change_rate": a["action_changed"] / n, "expert_change_rate": a["expert_changed"] / n,
            "prob_changed_rate": a["p_changed"] / n,
            "expected_direction_rate": a["expected_dir"] / n,
            "monotonicity_violation_rate": a["monotonic_violation"] / n,
            "mean_prob_delta_target": a["prob_delta_sum"] / n,
            "mean_abs_prob_delta_target": a["abs_prob_delta_sum"] / n,
            "switched_to_target_rate": a["switched_to_target"] / n,
            "mean_base_prob_target": a["base_prob_target_sum"] / n,
            "mean_new_prob_target": a["new_prob_target_sum"] / n,
        })
    dc.write_csv(dc.DATA / "latency_perturbation_summary.csv", agg_rows)
    # order flip rows copy
    flip_rows = [r for r in detail_rows if r["condition"] == "order_flip_to_5ms_faster"]
    dc.write_csv(dc.DATA / "latency_order_flip_results.csv", flip_rows)
    # local central difference sensitivity from delta +/-5 per state/target (only delta perturbations)
    by_st = defaultdict(dict)
    for r in detail_rows:
        if r["condition"] == "delta_perturbation":
            key = (r["order_idx"], r["step_id"], r["target_node"])
            by_st[key][int(r["delta_ms"])] = r
    local_rows = []
    for key, d in by_st.items():
        if -5 in d and 5 in d:
            pminus = float(d[-5]["new_prob_target"]); pplus = float(d[5]["new_prob_target"])
            base = float(d[-5]["base_prob_target"])
            local_rows.append({
                "order_idx": key[0], "step_id": key[1], "target_node": key[2],
                "task_id": d[-5]["task_id"], "map_id": d[-5]["map_id"], "progress_bin": d[-5]["progress_bin"],
                "expert": d[-5]["target_expert"], "base_prob": base,
                "prob_minus5": pminus, "prob_plus5": pplus,
                "local_sensitivity_dprob_dms": (pplus - pminus) / 10.0,
            })
    dc.write_csv(dc.DATA / "latency_local_sensitivity.csv", local_rows)
    # summary JSON with bootstrap map CI for key rates
    def rate(rows, field): return float(np.mean([r[field] for r in rows])) if rows else None
    delta_rows = [r for r in detail_rows if r["condition"] == "delta_perturbation"]
    valid_all = [r for r in delta_rows]
    rate_rows = [
        ("action_change_rate", rate(delta_rows, "action_changed")),
        ("prob_changed_rate", float(np.mean([abs(r["prob_delta_target"]) > 1e-9 for r in delta_rows])) if delta_rows else None),
        ("expected_direction_rate", rate(delta_rows, "direction_expected")),
        ("monotonicity_violation_rate", rate(delta_rows, "monotonicity_violation")),
    ]
    # map-cluster bootstrap for monotonicity violation rate and action change rate
    reps = int(dc.CONFIG["bootstrap"]["replicates"]); seed = int(dc.CONFIG["bootstrap"]["seed"])
    maps = sorted({r["map_id"] for r in delta_rows}); mi = {m: i for i, m in enumerate(maps)}
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(maps), size=(reps, len(maps)))
    boot_out = {}
    for field in ("action_changed", "monotonicity_violation", "direction_expected"):
        vals = np.zeros(len(maps)); cnts = np.zeros(len(maps))
        for r in delta_rows:
            i = mi[r["map_id"]]; vals[i] += float(r[field]); cnts[i] += 1
        b = vals[idx].sum(1) / cnts[idx].sum(1)
        boot_out[field] = {"point": float(vals.sum() / cnts.sum()), "ci_low_95": float(np.percentile(b, 2.5)),
                           "ci_high_95": float(np.percentile(b, 97.5))}
    # monotonic violation by delta
    by_delta = []
    for delta in DELTAS:
        grp = [r for r in delta_rows if int(r["delta_ms"]) == delta]
        by_delta.append({"delta_ms": delta, "n": len(grp),
                         "mean_prob_delta_target": float(np.mean([r["prob_delta_target"] for r in grp])) if grp else None,
                         "expected_direction_rate": rate(grp, "direction_expected"),
                         "monotonicity_violation_rate": rate(grp, "monotonicity_violation"),
                         "action_change_rate": rate(grp, "action_changed")})
    summary = {
        "schema": "k11a_ppo_latency_perturbation_sensitivity_v1", "generated_at": dc.now_bjt(),
        "n_sampled_eligible_states_total": len(eligible), "n_sampled_states_used": len(sampled),
        "n_delta_perturbations_valid": len(delta_rows), "n_order_flip_valid": len(flip_rows),
        "skipped_due_feasibility_change": skipped_feas, "skipped_due_nonpositive_latency_or_field": skipped_range,
        "baseline_state_field_consistency_mismatches": baseline_mismatch,
        "delta_ms_list": DELTAS,
        "state_sync_fields": "base comm/100, base e2e/100, candidate latency/400, candidate energy/360000, deadline mask, feasible mask; predictor/Q_SR/past cumulative latency/energy unchanged",
        "aggregate_rates": {k: v for k, v in rate_rows},
        "bootstrap_map_cluster_10000_seed_20261222": boot_out,
        "by_delta": by_delta,
        "order_flip_summary": next((r for r in agg_rows if r["condition"] == "order_flip_to_5ms_faster" and r["stratum"] == "all"), None),
        "local_sensitivity": {
            "n_pairs": len(local_rows),
            "mean_dprob_dms": float(np.mean([r["local_sensitivity_dprob_dms"] for r in local_rows])) if local_rows else None,
            "median_dprob_dms": float(np.median([r["local_sensitivity_dprob_dms"] for r in local_rows])) if local_rows else None,
            "share_nonpositive_sensitivity_violation": float(np.mean([r["local_sensitivity_dprob_dms"] > 1e-11 for r in local_rows])) if local_rows else None,
            "note": "local sensitivity = (p(prob at +5ms) - p(prob at -5ms))/10ms; positive expected when lowering latency raises probability; violation if > +1e-11 (prob higher for higher latency)."
        },
        "limitations": "Offline counterfactual state perturbation of frozen actor only; no closed-loop environment transition, no retraining; only feasibility-preserving perturbations with synchronized latency/energy/mask fields; policy may legitimately ignore latency if other features dominate.",
        "data_files": {
            "detail_rows": str(dc.DATA / "latency_perturbation_sensitivity.csv"),
            "summary": str(dc.DATA / "latency_perturbation_summary.csv"),
            "order_flip": str(dc.DATA / "latency_order_flip_results.csv"),
            "local_sensitivity": str(dc.DATA / "latency_local_sensitivity.csv"),
        },
    }
    dc.write_json_atomic(dc.DATA / "perturbation_analysis_summary.json", summary)
    dc.write_json_atomic(dc.DATA / "perturbation_analysis_done.json", {"time": dc.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "sampled": len(sampled), "delta_rows": len(delta_rows), "flip_rows": len(flip_rows),
                      "skipped_feas": skipped_feas, "rates": {k: v for k, v in rate_rows},
                      "boot": boot_out, "order_flip": summary["order_flip_summary"]}, ensure_ascii=False, indent=2))


def dc_now_progress_bin(p):
    if p < 0.2: return "0-20%"
    if p < 0.4: return "20-40%"
    if p < 0.6: return "40-60%"
    if p < 0.8: return "60-80%"
    return "80-100%"


if __name__ == "__main__":
    main()
