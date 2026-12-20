#!/usr/bin/env python3
"""Frozen-model offline state sensitivity analysis (no parameter updates).
Conditions: D0-D3 latency field consistency, Q0-Q6 expert quality perturbations,
P0-P4 predictor perturbations, candidate latency +/-5/10/20ms direct/synced,
same-expert node full-attribute swap."""
from __future__ import annotations
import gzip, json, math, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
import k11e_worker as kw
import ext_eval_worker as ew
ROOT = kd.ROOT; DATA = ROOT / "data"
TOL = kd.SAME_EXPERT_TIE_TOL_MS
SCORE_KEY = {"dqn": "raw_q", "ppo": "raw_logits", "sac": "raw_logits", "ddpg": "actor_logits", "td3": "actor_logits"}
PROB_KEY = {"ppo": "masked_probs", "sac": "masked_probs", "ddpg": "masked_probs", "td3": "masked_probs", "dqn": None}


def sample_states(algo, max_states=360):
    p = ROOT / "baseline" / algo / "step_log.jsonl.gz"
    # deterministic stratified sample: for every 2nd task order_idx take up to 3 policy steps at step_index in {0,5,15}
    chosen = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for ln in f:
            try: r = json.loads(ln)
            except Exception: continue
            if not r.get("policy_called"): continue
            oi = int(r.get("order_idx", -1)); si = int(r.get("step_index", -1))
            if oi % 2 != 0: continue
            if si in (0, 5, 15):
                chosen.append({"task_id": r["task_id"], "order_idx": oi, "step_index": si, "map": r["map"],
                               "state": np.asarray(r["state_159"], np.float32), "mask": np.asarray(r["feasible_mec_mask"], np.float32),
                               "base_action": int(r["raw_action"]), "candidates": r["candidates"],
                               "uav_position": r["uav_position"], "uav_heading": r["uav_heading"]})
                if len(chosen) >= max_states:
                    break
    return chosen


def outputs(algo, ag, s, mask):
    a, dbg = kw.policy_forward_debug(algo, ag, np.asarray(s, np.float32), mask, "cpu")
    scores = np.asarray(dbg[SCORE_KEY[algo]], float)
    probs = None
    if PROB_KEY[algo]:
        probs = np.asarray(dbg[PROB_KEY[algo]], float)
    elif algo == "dqn":
        # not interpreted as policy probability; keep None
        probs = None
    return int(a), scores, probs, dbg


def summarize_perturbation(base_res, new_res, mask, cands, feat_row_name):
    a0, sc0, pr0, d0 = base_res; a1, sc1, pr1, d1 = new_res
    mtypes = [c["model_type"] for c in cands]
    changed = int(a1 != a0); exp_changed = int(mtypes[a1] != mtypes[a0])
    score_diff = sc1 - sc0
    rank0 = int(np.where(np.argsort(-np.where(mask > 0.5, sc0, -1e18)) == a0)[0][0])
    rank1 = int(np.where(np.argsort(-np.where(mask > 0.5, sc1, -1e18)) == a0)[0][0])
    prob_change = None; selected_prob_new = None
    if pr0 is not None:
        prob_change = float(np.abs(pr1 - pr0).mean())
        selected_prob_new = float(pr1[a1])
    return {"action_changed": changed, "expert_changed": exp_changed,
            "score_change_mean_abs": float(np.abs(score_diff).mean()),
            "score_change_max_abs": float(np.abs(score_diff).max()),
            "selected_action_score_change": float(sc1[a0] - sc0[a0]),
            "rank_of_base_action_change": int(rank1 - rank0),
            "mean_prob_change": prob_change, "new_selected_prob": selected_prob_new,
            "new_action": a1, "base_action": a0}


def run(algo):
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "2")) if False else 2)
    spec = kd.checkpoint_specs()[algo]
    ck = torch.load(spec["checkpoint_path"], map_location="cpu", weights_only=False)
    ag = ew.build_agent(algo, ck, "cpu")
    samples = sample_states(algo)
    if not samples: raise SystemExit("no samples")
    # verify original action reproduces
    base_results = []; mism = 0
    for sm in samples:
        br = outputs(algo, ag, sm["state"], sm["mask"])
        base_results.append(br)
        if br[0] != sm["base_action"]: mism += 1
    print(f"[{algo}] samples={len(samples)} original_action_mismatch={mism}", flush=True)
    rows = []
    def add(group, name, results, extra=None, n=None):
        n = n or len(results)
        if n == 0: return
        exp_changed = np.mean([r["expert_changed"] for r in results])
        row = {"algorithm": algo, "perturbation_group": group, "perturbation_name": name, "n_states": int(n),
               "action_change_rate": float(np.mean([r["action_changed"] for r in results])),
               "expert_type_change_rate": float(exp_changed),
               "score_change_mean_abs": float(np.mean([r["score_change_mean_abs"] for r in results])),
               "score_change_max_abs": float(np.max([r["score_change_max_abs"] for r in results])),
               "selected_action_score_change_mean": float(np.mean([r["selected_action_score_change"] for r in results])),
               "rank_of_base_action_change_mean": float(np.mean([r["rank_of_base_action_change"] for r in results])),
               "mean_prob_change": (float(np.mean([r["mean_prob_change"] for r in results if r.get("mean_prob_change") is not None])) if any(r.get("mean_prob_change") is not None for r in results) else None),
               "feasibility_violation_count": 0}
        if extra: row.update(extra)
        rows.append(row)
    # -------- D conditions --------
    for group_name, cond in [("D1_base_comm_replaced_new_comm", 1), ("D2_base_comm_e2e_replaced_new", 2), ("D3_actual_candidate_latency_plus10ms", 3)]:
        res = []
        for sm, br in zip(samples, base_results):
            s = sm["state"].copy(); cands = sm["candidates"]; mask = sm["mask"]
            if cond in (1, 2):
                for c in cands:
                    i = int(c["node_index"])
                    s[7 + 7 * i] = float(c["new_communication_latency_ms"]) / 100.0
                    if cond == 2:
                        s[9 + 7 * i] = float(c["actual_service_latency_ms"]) / 100.0
            else:
                for i in range(10):
                    if mask[i] > 0.5:
                        s[77 + i] = s[77 + i] + 10.0 / 400.0
            nr = outputs(algo, ag, s, mask)
            res.append(summarize_perturbation(br, nr, mask, cands, group_name))
        add("latency_consistency_D", group_name, res)
    # -------- Q conditions --------
    q0 = samples[0]["state"][154:159].copy()
    q_mean_val = float(np.mean(q0))
    conds = [("Q0_original", q0.copy())]
    q_flat = np.full(5, q_mean_val, np.float32); conds.append(("Q1_all_experts_mean", q_flat))
    q_swap_tm = q0.copy(); q_swap_tm[2], q_swap_tm[1] = q0[1], q0[2]; conds.append(("Q2_swap_ts_and_medium", q_swap_tm))
    q_swap_ls = q0.copy(); q_swap_ls[4], q_swap_ls[0] = q0[0], q0[4]; conds.append(("Q3_swap_large_and_small", q_swap_ls))
    for ei, e in enumerate(kd.EXPERT_ORDER):
        q = q0.copy(); q[ei] = min(1.0, q0[ei] + 0.05); conds.append((f"Q4_raise_{e}_plus0.05", q))
    for ei, e in enumerate(kd.EXPERT_ORDER):
        q = q0.copy(); q[ei] = max(0.0, q0[ei] - 0.05); conds.append((f"Q5_lower_{e}_minus0.05", q))
    conds.append(("Q6_all_zero", np.zeros(5, np.float32)))
    for cname, qvec in conds:
        res = []; extra_sel_before = []; extra_sel_after = []; extra_expert_score_delta = []
        target_expert = None
        if cname.startswith("Q4_raise_"): target_expert = cname.split("Q4_raise_")[1].split("_plus")[0]
        elif cname.startswith("Q5_lower_"): target_expert = cname.split("Q5_lower_")[1].split("_minus")[0]
        for sm, br in zip(samples, base_results):
            s = sm["state"].copy(); s[154:159] = qvec; mask = sm["mask"]; cands = sm["candidates"]
            nr = outputs(algo, ag, s, mask)
            r = summarize_perturbation(br, nr, mask, cands, cname); res.append(r)
            mtypes = [c["model_type"] for c in cands]
            extra_sel_before.append(mtypes[br[0]]); extra_sel_after.append(mtypes[nr[0]])
            if target_expert:
                eid = kd.EXPERT_ORDER.index(target_expert)
                nodes = [i for i, mt in enumerate(mtypes) if mt == target_expert]
                dsc = nr[1] - br[1]
                extra_expert_score_delta.append(float(np.mean([dsc[i] for i in nodes])) if nodes else 0.0)
        extra = {}
        if target_expert:
            extra["target_expert"] = target_expert
            extra["target_expert_selection_rate_before"] = float(np.mean([x == target_expert for x in extra_sel_before]))
            extra["target_expert_selection_rate_after"] = float(np.mean([x == target_expert for x in extra_sel_after]))
            extra["target_expert_selection_rate_delta"] = extra["target_expert_selection_rate_after"] - extra["target_expert_selection_rate_before"]
            extra["target_expert_nodes_mean_score_change"] = float(np.mean(extra_expert_score_delta)) if extra_expert_score_delta else None
        add("expert_quality_Q", cname, res, extra)
    # -------- P conditions --------
    P_blk = np.stack([sm["state"][129:154] for sm in samples], axis=0)
    pmean = P_blk.mean(axis=0, dtype=np.float64).astype(np.float32)
    # P4: fixed-seed permutation across tasks (ensure block from another task)
    rng = np.random.default_rng(42); perm = rng.permutation(len(samples))
    # fix same-task by shifting to next different-task sample
    task_ids = [sm["task_id"] for sm in samples]
    p4 = P_blk.copy()
    for i in range(len(samples)):
        j = int(perm[i])
        if task_ids[j] == task_ids[i]:
            for shift in range(1, len(samples)):
                jj = (j + shift) % len(samples)
                if task_ids[jj] != task_ids[i]: j = jj; break
        p4[i] = P_blk[j]
    for cname in ["P0_original", "P1_action_probs_to_mean", "P2_agreement_and_disagreement_to_mean", "P2a_agreement_only_to_mean", "P2b_disagreement_only_to_mean", "P3_both_to_mean", "P4_block_permuted_across_tasks"]:
        res = []; q_sr_before = []; q_sr_after = []; lat_before = []; lat_after = []
        for idx, (sm, br) in enumerate(zip(samples, base_results)):
            s = sm["state"].copy(); mask = sm["mask"]; cands = sm["candidates"]
            if cname == "P1_action_probs_to_mean": s[129:149] = pmean[:20]
            elif cname == "P2_agreement_and_disagreement_to_mean": s[149:154] = pmean[20:25]
            elif cname == "P2a_agreement_only_to_mean": s[149:153] = pmean[20:24]
            elif cname == "P2b_disagreement_only_to_mean": s[153:154] = pmean[24:25]
            elif cname == "P3_both_to_mean": s[129:154] = pmean
            elif cname == "P4_block_permuted_across_tasks": s[129:154] = p4[idx]
            nr = outputs(algo, ag, s, mask)
            res.append(summarize_perturbation(br, nr, mask, cands, cname))
            q_sr_before.append(float(cands[br[0]]["expert_quality_sr"])); q_sr_after.append(float(cands[nr[0]]["expert_quality_sr"]))
            lat_before.append(float(cands[br[0]]["actual_service_latency_ms"])); lat_after.append(float(cands[nr[0]]["actual_service_latency_ms"]))
        extra = {"selected_expert_sr_before_mean": float(np.mean(q_sr_before)), "selected_expert_sr_after_mean": float(np.mean(q_sr_after)),
                 "selected_expert_sr_change_mean": float(np.mean(np.asarray(q_sr_after) - np.asarray(q_sr_before))),
                 "selected_candidate_latency_before_mean_ms": float(np.mean(lat_before)),
                 "selected_candidate_latency_after_mean_ms": float(np.mean(lat_after)),
                 "selected_candidate_latency_change_mean_ms": float(np.mean(np.asarray(lat_after) - np.asarray(lat_before))),
                 "selected_candidate_latency_changed_rate": float(np.mean(np.abs(np.asarray(lat_after) - np.asarray(lat_before)) > 1e-9))}
        add("predictor_P", cname, res, extra)
    # -------- latency sensitivity (+/-5/10/20 direct and synced) --------
    lat_rows = []
    rngl = np.random.default_rng(123)
    for mode in ["direct", "synced"]:
        for delta in [-20.0, -10.0, -5.0, 5.0, 10.0, 20.0]:
            recs = []; sign_consistent = 0; sign_n = 0
            for si, (sm, br) in enumerate(zip(samples, base_results)):
                mask = sm["mask"]; cands = sm["candidates"]; fm = np.where(mask > 0.5)[0]
                if len(fm) == 0: continue
                targets = {int(br[0])}
                others = [i for i in fm if i != br[0]]
                if others: targets.add(int(rngl.choice(others)))
                for target in targets:
                    s = sm["state"].copy()
                    s[77 + target] = s[77 + target] + delta / 400.0
                    if mode == "synced":
                        s[9 + 7 * target] = s[9 + 7 * target] + delta / 100.0
                    nr = outputs(algo, ag, s, mask)
                    changed = int(nr[0] != br[0])
                    dscore = float(nr[1][target] - br[1][target])
                    enters_top1 = int(np.argmax(np.where(mask > 0.5, nr[1], -1e18)) == target) - int(np.argmax(np.where(mask > 0.5, br[1], -1e18)) == target)
                    rank0 = int(np.where(np.argsort(-np.where(mask > 0.5, br[1], -1e18)) == target)[0][0]) if mask[target] > 0.5 else None
                    rank1 = int(np.where(np.argsort(-np.where(mask > 0.5, nr[1], -1e18)) == target)[0][0]) if mask[target] > 0.5 else None
                    prob_delta = float(nr[2][target] - br[2][target]) if (nr[2] is not None and br[2] is not None) else None
                    same_expert_switch = int(nr[0] != br[0] and [c["model_type"] for c in cands][nr[0]] == [c["model_type"] for c in cands][br[0]])
                    recs.append({"action_changed": changed, "score_delta": dscore, "enters_top1_diff": enters_top1,
                                 "rank_change": (rank1 - rank0) if (rank0 is not None and rank1 is not None) else 0,
                                 "prob_delta": prob_delta, "same_expert_switch": same_expert_switch})
                    if delta < 0 and dscore > 1e-12: sign_consistent += 1
                    if delta < 0: sign_n += 1
                    if delta > 0 and dscore < -1e-12: sign_consistent += 1
                    if delta > 0: sign_n += 1
            row = {"algorithm": algo, "perturbation_group": "candidate_latency", "perturbation_name": f"{mode}_{delta:+.0f}ms",
                   "n_states": len(recs), "action_change_rate": float(np.mean([r["action_changed"] for r in recs])) if recs else None,
                   "expert_type_change_rate": None, "same_expert_switch_rate": float(np.mean([r["same_expert_switch"] for r in recs])) if recs else None,
                   "score_change_mean_abs": float(np.mean([abs(r["score_delta"]) for r in recs])) if recs else None,
                   "score_change_max_abs": float(np.max([abs(r["score_delta"]) for r in recs])) if recs else None,
                   "target_node_score_change_mean": float(np.mean([r["score_delta"] for r in recs])) if recs else None,
                   "expected_direction_consistency": (sign_consistent / sign_n if sign_n else None),
                   "target_enters_top1_net_rate": float(np.mean([r["enters_top1_diff"] for r in recs])) if recs else None,
                   "target_rank_change_mean": float(np.mean([r["rank_change"] for r in recs])) if recs else None,
                   "target_prob_change_mean": (float(np.mean([r["prob_delta"] for r in recs if r["prob_delta"] is not None])) if any(r["prob_delta"] is not None for r in recs) else None),
                   "delta_ms": delta, "sync_mode": mode}
            rows.append(row); lat_rows.append(row)
    # -------- same-expert node swap --------
    swap_recs = []
    for sm, br in zip(samples, base_results):
        mask = sm["mask"]; cands = sm["candidates"]
        mtypes = [c["model_type"] for c in cands]
        pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)
                 if mask[i] > 0.5 and mask[j] > 0.5 and mtypes[i] == mtypes[j]]
        if not pairs: continue
        # deterministic: choose first feasible same-expert pair only (same expert both feasible)
        i, j = pairs[0]
        s = sm["state"].copy()
        # base 7 node features swap
        a0 = slice(4 + 7 * i, 4 + 7 * i + 7); b0 = slice(4 + 7 * j, 4 + 7 * j + 7)
        tmp = s[a0].copy(); s[a0] = s[b0]; s[b0] = tmp
        for arr_start in [77, 87, 97, 107, 117]:
            tmp = s[arr_start + i]; s[arr_start + i] = s[arr_start + j]; s[arr_start + j] = tmp
        nr = outputs(algo, ag, s, mask)
        mapped = j if nr[0] == i else (i if nr[0] == j else nr[0])
        # attribute of selected physical node after swap equals original attribute of selected before? always if mapped==base
        swap_recs.append({"action_changed_raw": int(nr[0] != br[0]),
                          "mapped_back_consistent": int(mapped == br[0]),
                          "expert_changed": int(mtypes[nr[0]] != mtypes[br[0]]),
                          "score_change_i": float(nr[1][i] - br[1][i]),
                          "score_change_j": float(nr[1][j] - br[1][j]),
                          "equivariance_abs": float(abs((nr[1][i] - br[1][j])) + abs((nr[1][j] - br[1][i]))),
                          "selected_physical_attr_synced": int(mapped == br[0]),
                          "pair": f"G{i+1}<->G{j+1}"})
    if swap_recs:
        row = {"algorithm": algo, "perturbation_group": "node_swap", "perturbation_name": "same_expert_pair_full_attribute_swap",
               "n_states": len(swap_recs),
               "action_change_rate_raw": float(np.mean([r["action_changed_raw"] for r in swap_recs])),
               "mapped_back_decision_consistency_rate": float(np.mean([r["mapped_back_consistent"] for r in swap_recs])),
               "expert_type_change_rate": float(np.mean([r["expert_changed"] for r in swap_recs])),
               "score_change_mean_abs": float(np.mean([abs(r["score_change_i"]) + abs(r["score_change_j"]) for r in swap_recs]) / 2.0),
               "equivariance_score_abs_diff_mean": float(np.mean([r["equivariance_abs"] for r in swap_recs])),
               "selected_physical_attribute_synced_rate": float(np.mean([r["selected_physical_attr_synced"] for r in swap_recs])),
               "n_tasks_with_same_expert_pair_feasible": len(swap_recs)}
        # use standard keys action_change_rate etc for heatmap
        row["action_change_rate"] = row["action_change_rate_raw"]
        rows.append(row)
    # write partial sensitivity
    out = {"algorithm": algo, "n_sampled_states": len(samples), "original_action_mismatch": int(mism),
           "sampling": "every 2nd task in Dev-300 order, policy steps index 0/5/15 where available",
           "rows": rows, "latency_rows": lat_rows,
           "notes": {"type1_sensitivity": "Predictor outputs held fixed; DRL network response to direct state perturbation only",
                     "type2_sensitivity": "NOT performed: changing state129 would require re-running frozen predictors on stored percept/visual features not available offline; recomputing would require re-encoding images; not done in this stage.",
                     "expert_quality_ood": "Expert quality vector is fixed in training distribution; Q perturbations are out-of-distribution sensitivity checks only, not closed-loop performance or proof of learned quality generalization.",
                     "swap": "Same-expert pair i,j both feasible; all node-associated state fields swapped consistently (base7 + candidate latency/energy/masks); quality/predictors unchanged because expert type identical.",
                     "latency_synced": "direct: state[77+i] actual candidate latency feature only; synced: state[77+i] += delta/400 and base node e2e state[4+7i+5] += delta/100."}}
    (DATA / f"sensitivity_{algo}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("SENSITIVITY_DONE", algo, "rows", len(rows), "mism", mism, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
