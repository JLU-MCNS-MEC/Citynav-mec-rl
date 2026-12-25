#!/usr/bin/env python3
"""Same-state counterfactual branch analysis + dual-objective advantage
conflict + policy gradient conflict + prior counterfactual comparison.

All advantage estimates are explicitly Monte Carlo counterfactual estimates
(not outputs of an existing dual Critic). Gradients are frozen-policy
objective-gradient proxy diagnostics, not full historical PPO-Clip updates.
"""
from __future__ import annotations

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
from scipy import stats

THRESH_S = float(dc.CONFIG["analysis"]["near_zero_AS_threshold"])
THRESH_L = float(dc.CONFIG["analysis"]["near_zero_AL_threshold"])


def classify_adv(A_S, A_L, repeat_sign_S=None, repeat_sign_L=None):
    if abs(A_S) <= THRESH_S or abs(A_L) <= THRESH_L:
        return "near_zero_or_uncertain"
    if repeat_sign_S is False or repeat_sign_L is False:
        return "repeat_uncertain"
    if A_S > 0 and A_L > 0: return "I_both_improve"
    if A_S > 0 and A_L < 0: return "II_success_gain_latency_cost"
    if A_S < 0 and A_L > 0: return "III_latency_gain_success_loss"
    return "IV_both_worse"


def main():
    bdir = dc.BRANCH / "formal"
    manifest = dc.load_json(dc.DATA / "branch_states_manifest.json")
    parts = sorted(bdir.glob("part_*.jsonl"))
    if not parts:
        raise SystemExit("no formal branch part files")
    rows = []
    for p in parts:
        rows.extend(dc.read_jsonl(p))
    formal_ids = {int(x["state_id"]) for x in manifest["formal"]}
    if len(formal_ids) != 100:
        raise SystemExit("formal manifest not 100")
    # audit completeness
    by_key = {}
    for r in rows:
        key = (int(r["state_id"]), int(r["root_action"]), int(r["repeat"]))
        if key in by_key:
            raise RuntimeError(f"duplicate branch row {key}")
        by_key[key] = r
    n_actions_expected = 0
    missing_keys = []
    target_outputs = {}
    for sid in sorted(formal_ids):
        tp = bdir / "target_outputs" / f"state_{sid:03d}.json"
        if not tp.exists():
            raise RuntimeError(f"missing target output {sid}")
        to = dc.load_json(tp)
        target_outputs[sid] = to
        fa = [int(x) for x in to["feasible_actions"]]
        n_actions_expected += len(fa) * int(dc.CONFIG["branch"]["repeats_per_action"])
        for a in fa:
            for r in range(int(dc.CONFIG["branch"]["repeats_per_action"])):
                if (sid, a, r) not in by_key:
                    missing_keys.append((sid, a, r))
    if missing_keys:
        raise SystemExit(f"missing branch rows {len(missing_keys)}: {missing_keys[:5]}")
    if len(rows) != n_actions_expected:
        # allow extra rows only if formal ids exactly match; verify all rows' state in formal
        extra = [k for k in by_key if k[0] not in formal_ids]
        if extra:
            raise RuntimeError(f"unexpected branch rows: {extra[:5]}")
    max_decomp = max(abs(float(r.get("decomp_identity_error", 0.0))) for r in rows)
    max_step_decomp = max(abs(float(r.get("max_step_decomp_error", 0.0))) for r in rows)
    # copy merged branch results into repo CSV (3000 rows; manageable)
    dc.write_csv(dc.DATA / "counterfactual_branch_results.csv", rows)
    # aggregated per state/action
    grouped = defaultdict(list)
    for r in rows:
        grouped[(int(r["state_id"]), int(r["root_action"]))].append(r)
    adv_rows = []
    state_info = {}
    for sid in sorted(formal_ids):
        to = target_outputs[sid]
        fa = [int(x) for x in to["feasible_actions"]]
        probs = np.asarray(to["baseline_probs"], np.float64)
        pi = {a: float(probs[a]) for a in fa}
        # normalize feasible probs just in case
        totp = sum(pi.values())
        pi = {a: (v / totp if totp > 0 else 1.0 / len(fa)) for a, v in pi.items()}
        means_S = {}; means_L = {}; means_T = {}; stds = {}; reps = {}; means_lat = {}; means_steps = {}; means_final_L = {}
        for a in fa:
            grp = grouped[(sid, a)]
            qs = np.asarray([float(x["Q_S"]) for x in grp]); ql = np.asarray([float(x["Q_L"]) for x in grp])
            qt = np.asarray([float(x["Q_total"]) for x in grp])
            means_S[a] = float(qs.mean()); means_L[a] = float(ql.mean()); means_T[a] = float(qt.mean())
            means_lat[a] = float(np.mean([float(x["branch_latency_delta_ms"]) for x in grp]))
            means_steps[a] = float(np.mean([float(x["steps_from_state"]) for x in grp]))
            means_final_L[a] = float(np.mean([float(x["final_cumulative_latency_ms"]) / max(int(x["final_valid_service_count"]), 1) for x in grp]))
            stds[a] = (float(qs.std(ddof=1)) if len(qs) > 1 else 0.0,
                       float(ql.std(ddof=1)) if len(ql) > 1 else 0.0,
                       float(qt.std(ddof=1)) if len(qt) > 1 else 0.0)
            reps[a] = {"Q_S": qs.tolist(), "Q_L": ql.tolist(), "Q_total": qt.tolist()}
        V_S = sum(pi[a] * means_S[a] for a in fa); V_L = sum(pi[a] * means_L[a] for a in fa)
        V_T = sum(pi[a] * means_T[a] for a in fa)
        state_info[sid] = {"to": to, "fa": fa, "pi": pi, "means_S": means_S, "means_L": means_L,
                           "means_T": means_T, "V_S": V_S, "V_L": V_L, "V_T": V_T, "reps": reps, "stds": stds,
                           "means_lat": means_lat, "means_steps": means_steps, "means_final_L": means_final_L}
        for a in fa:
            A_S = means_S[a] - V_S; A_L = means_L[a] - V_L; A_T = 0.1 * A_S + 0.9 * A_L
            # repeat sign consistency relative to V_S/V_L estimated mean
            signs_S = [1 if (x - V_S) > 1e-15 else (-1 if (x - V_S) < -1e-15 else 0) for x in reps[a]["Q_S"]]
            signs_L = [1 if (x - V_L) > 1e-15 else (-1 if (x - V_L) < -1e-15 else 0) for x in reps[a]["Q_L"]]
            target_sign_S = 1 if A_S > 0 else (-1 if A_S < 0 else 0)
            target_sign_L = 1 if A_L > 0 else (-1 if A_L < 0 else 0)
            cons_S = all(s == target_sign_S or s == 0 for s in signs_S) if target_sign_S != 0 else True
            cons_L = all(s == target_sign_L or s == 0 for s in signs_L) if target_sign_L != 0 else True
            cls = classify_adv(A_S, A_L, cons_S, cons_L)
            denom = abs(0.1 * A_S) + abs(0.9 * A_L) + 1e-12
            cancel = abs(0.1 * A_S + 0.9 * A_L) / denom
            adv_rows.append({
                "state_id": sid, "task_id": to["task_id"], "map_id": to["map_id"], "order_idx": to["order_idx"],
                "step_index": to["step_index"], "progress": to["progress"], "progress_bin": to["progress_bin"],
                "feasible_count": len(fa), "action": a, "expert": to["candidate_model_type"][a],
                "is_deterministic_selected": int(a == int(to["deterministic_action"])),
                "policy_probability": pi[a],
                "repeat_count": len(grouped[(sid, a)]),
                "Q_S_hat_mean": means_S[a], "Q_L_hat_mean": means_L[a], "Q_total_hat_mean": means_T[a],
                "Q_S_hat_std_repeat": stds[a][0], "Q_L_hat_std_repeat": stds[a][1], "Q_total_hat_std_repeat": stds[a][2],
                "V_S_hat_state": V_S, "V_L_hat_state": V_L, "V_total_hat_state": V_T,
                "A_S_hat": A_S, "A_L_hat": A_L, "A_total_hat": A_T,
                "abs_cancel_ratio": float(cancel),
                "quadrant_simple": ("I" if (A_S > 0 and A_L > 0) else "II" if (A_S > 0 and A_L < 0) else "III" if (A_S < 0 and A_L > 0) else "IV"),
                "classification": cls,
                "repeat_sign_consistent_S": bool(cons_S), "repeat_sign_consistent_L": bool(cons_L),
                "root_latency_ms": float(to["candidate_latency_ms"][a]),
                "root_energy_j": float(to["candidate_energy_j"][a]),
                "estimate_type": "Monte Carlo counterfactual advantage estimate (not an existing dual-Critic output)",
            })
    dc.write_csv(dc.DATA / "dual_objective_advantage_estimates.csv", adv_rows)

    # ---------------- conflict proportions ----------------
    classes = ["I_both_improve", "II_success_gain_latency_cost", "III_latency_gain_success_loss", "IV_both_worse",
               "near_zero_or_uncertain", "repeat_uncertain"]
    def state_class_shares(sid):
        to = target_outputs[sid]; fa = [int(x) for x in to["feasible_actions"]]
        sel = int(to["deterministic_action"])
        probs = np.asarray(to["baseline_probs"], np.float64)
        psum = probs[fa].sum(); p_is = probs / psum if psum > 0 else np.full(len(probs), 1.0 / len(fa))
        counts = {c: 0 for c in classes}; wmass = {c: 0.0 for c in classes}
        for a in fa:
            r = next(x for x in adv_rows if x["state_id"] == sid and x["action"] == a)
            counts[r["classification"]] += 1
            wmass[r["classification"]] += float(p_is[a])
        sel_cls = next(x["classification"] for x in adv_rows if x["state_id"] == sid and x["action"] == sel)
        return counts, wmass, sel_cls, len(fa)
    # overall/action-level/prob-weighted/selected
    total_actions = 0; total_wmass = 0.0; cnt_all = defaultdict(int); w_all = defaultdict(float); sel_cnt = defaultdict(int); n_states = 0
    # per-state for bootstrap
    state_records = []
    for sid in sorted(formal_ids):
        counts, wmass, sel_cls, nf = state_class_shares(sid)
        total_actions += nf; total_wmass += sum(wmass.values()); n_states += 1
        for c in classes:
            cnt_all[c] += counts[c]; w_all[c] += wmass[c]; sel_cnt[c] += int(sel_cls == c)
        state_records.append({"state_id": sid, "map_id": target_outputs[sid]["map_id"], "counts": counts,
                              "wmass": wmass, "sel_cls": sel_cls, "n_feasible": nf,
                              "progress_bin": target_outputs[sid]["progress_bin"]})
    proportion_rows = []
    for c in classes:
        proportion_rows.append({
            "class": c,
            "all_feasible_action_count": cnt_all[c], "all_feasible_action_share": cnt_all[c] / total_actions,
            "policy_probability_weighted_share": w_all[c] / n_states,
            "deterministic_selected_state_count": sel_cnt[c], "deterministic_selected_state_share": sel_cnt[c] / n_states,
        })
    dc.write_csv(dc.DATA / "dual_objective_advantage_class_proportions.csv", proportion_rows)
    # correlations and cancellation stats
    all_S = np.asarray([r["A_S_hat"] for r in adv_rows]); all_L = np.asarray([r["A_L_hat"] for r in adv_rows])
    corr_p = float(np.corrcoef(all_S, all_L)[0, 1]) if np.std(all_S) > 0 and np.std(all_L) > 0 else None
    corr_s = float(stats.spearmanr(all_S, all_L).correlation) if np.std(all_S) > 0 and np.std(all_L) > 0 else None
    cancel_all = np.asarray([r["abs_cancel_ratio"] for r in adv_rows])
    conflict_actions = [r for r in adv_rows if (r["A_S_hat"] * r["A_L_hat"] < 0) and r["classification"] not in ("near_zero_or_uncertain", "repeat_uncertain")]
    # Type III/II action selection enrichment
    sel_adv = [r for r in adv_rows if r["is_deterministic_selected"]]
    # exists Type I action with higher total Q than selected, not selected
    missed_I = []
    for sid in sorted(formal_ids):
        to = target_outputs[sid]; sel = int(to["deterministic_action"])
        info = state_info[sid]
        selQ = info["means_T"][sel]
        better_I = [a for a in info["fa"] if a != sel and next(x for x in adv_rows if x["state_id"] == sid and x["action"] == a)["classification"] == "I_both_improve" and info["means_T"][a] > selQ + 1e-12]
        if better_I:
            best = max(better_I, key=lambda a: info["means_T"][a])
            missed_I.append({"state_id": sid, "task_id": to["task_id"], "map_id": to["map_id"],
                             "selected_action": sel, "better_type_I_action": best,
                             "selected_Q_total": selQ, "better_Q_total": info["means_T"][best],
                             "delta_Q_total": info["means_T"][best] - selQ,
                             "prob_on_better_action": info["pi"][best],
                             "selected_prob": info["pi"][sel]})
    dc.write_csv(dc.DATA / "missed_both_improve_actions.csv", missed_I)
    neg_cancel_type = np.asarray([r["abs_cancel_ratio"] for r in conflict_actions]) if conflict_actions else np.asarray([])

    # ---------------- prior counterfactual comparison ----------------
    prior_rows = []
    prior_summary = {}
    for kind in ("A", "B"):
        recs = []
        for sid in sorted(formal_ids):
            to = target_outputs[sid]; info = state_info[sid]
            pri_a = int(to[f"prior_{kind}_action"]); sel = int(to["deterministic_action"])
            if pri_a not in info["fa"]:
                continue
            dS = info["means_S"][sel] - info["means_S"][pri_a]
            dL = info["means_L"][sel] - info["means_L"][pri_a]
            dT = info["means_T"][sel] - info["means_T"][pri_a]
            dev = int(sel != pri_a)
            if abs(dS) <= THRESH_S or abs(dL) <= THRESH_L:
                cls = "uncertain_or_near_zero"
            elif dS > 0 and dL > 0: cls = "A_improve_success_and_latency"
            elif dS > 0 and dL < 0: cls = "B_success_gain_latency_cost"
            elif dS < 0 and dL > 0: cls = "C_success_loss_latency_gain"
            else: cls = "D_both_worse"
            recs.append({
                "prior_kind": kind, "state_id": sid, "task_id": to["task_id"], "map_id": to["map_id"],
                "progress": to["progress"], "progress_bin": to["progress_bin"],
                "selected_action": sel, "prior_action": pri_a, "deviated": dev,
                "action_agreement": int(not dev),
                "expert_agreement": int(to["candidate_model_type"][sel] == to["candidate_model_type"][pri_a]),
                "Q_S_ppo_hat": info["means_S"][sel], "Q_S_prior_hat": info["means_S"][pri_a], "delta_Q_S_ppo_minus_prior": dS,
                "Q_L_ppo_hat": info["means_L"][sel], "Q_L_prior_hat": info["means_L"][pri_a], "delta_Q_L_ppo_minus_prior": dL,
                "Q_total_ppo_hat": info["means_T"][sel], "Q_total_prior_hat": info["means_T"][pri_a], "delta_Q_total_ppo_minus_prior": dT,
                "branch_remaining_latency_ms_ppo": info["means_lat"][sel], "branch_remaining_latency_ms_prior": info["means_lat"][pri_a],
                "delta_branch_remaining_latency_ms_ppo_minus_prior": info["means_lat"][sel] - info["means_lat"][pri_a],
                "branch_steps_ppo": info["means_steps"][sel], "branch_steps_prior": info["means_steps"][pri_a],
                "delta_branch_steps_ppo_minus_prior": info["means_steps"][sel] - info["means_steps"][pri_a],
                "branch_final_avg_single_step_latency_ms_ppo": info["means_final_L"][sel],
                "branch_final_avg_single_step_latency_ms_prior": info["means_final_L"][pri_a],
                "delta_branch_final_avg_single_step_latency_ms_ppo_minus_prior": info["means_final_L"][sel] - info["means_final_L"][pri_a],
                "prior_action_policy_probability": info["pi"][pri_a], "selected_action_policy_probability": info["pi"][sel],
                "classification": cls,
                "effective_strict_A": int(cls.startswith("A_")),
                "ineffective_D": int(cls.startswith("D_")),
                "net_total_beneficial": int(dT > 0), "net_total_harmful": int(dT < 0),
                "estimate_type": "Monte Carlo counterfactual comparison of deterministic PPO action vs prior action (3 repeats/action, CRN)",
            })
        prior_rows.extend(recs)
        n = len(recs)
        devs = [r for r in recs if r["deviated"]]
        nd = len(devs)
        class_counts_dev = {c: sum(1 for r in devs if r["classification"] == c) for c in
                            ["A_improve_success_and_latency", "B_success_gain_latency_cost", "C_success_loss_latency_gain",
                             "D_both_worse", "uncertain_or_near_zero"]}
        sign_counts_dev = {"A_sign_both_improve": 0, "B_sign_success_gain_latency_cost": 0,
                           "C_sign_success_loss_latency_gain": 0, "D_sign_both_worse": 0, "zero_component": 0}
        for r in devs:
            dS = float(r["delta_Q_S_ppo_minus_prior"]); dL = float(r["delta_Q_L_ppo_minus_prior"])
            if dS > 0 and dL > 0: sign_counts_dev["A_sign_both_improve"] += 1
            elif dS > 0 and dL < 0: sign_counts_dev["B_sign_success_gain_latency_cost"] += 1
            elif dS < 0 and dL > 0: sign_counts_dev["C_sign_success_loss_latency_gain"] += 1
            elif dS < 0 and dL < 0: sign_counts_dev["D_sign_both_worse"] += 1
            else: sign_counts_dev["zero_component"] += 1
        s = {
            "prior_kind": kind, "n_states": n, "n_deviated": nd, "deviation_rate": nd / n if n else None,
            "agreement_rate": 1.0 - nd / n if n else None,
            "expert_agreement_rate": float(np.mean([r["expert_agreement"] for r in recs])) if recs else None,
            "delta_Q_S_mean": float(np.mean([r["delta_Q_S_ppo_minus_prior"] for r in recs])) if recs else None,
            "delta_Q_L_mean": float(np.mean([r["delta_Q_L_ppo_minus_prior"] for r in recs])) if recs else None,
            "delta_Q_total_mean": float(np.mean([r["delta_Q_total_ppo_minus_prior"] for r in recs])) if recs else None,
            "delta_Q_S_mean_dev_states": float(np.mean([r["delta_Q_S_ppo_minus_prior"] for r in devs])) if devs else None,
            "delta_Q_L_mean_dev_states": float(np.mean([r["delta_Q_L_ppo_minus_prior"] for r in devs])) if devs else None,
            "delta_Q_total_mean_dev_states": float(np.mean([r["delta_Q_total_ppo_minus_prior"] for r in devs])) if devs else None,
            "delta_branch_remaining_latency_ms_mean_dev_states": float(np.mean([r["delta_branch_remaining_latency_ms_ppo_minus_prior"] for r in devs])) if devs else None,
            "delta_branch_final_avg_single_step_latency_ms_mean_dev_states": float(np.mean([r["delta_branch_final_avg_single_step_latency_ms_ppo_minus_prior"] for r in devs])) if devs else None,
            "class_counts_among_all_states": {c: sum(1 for r in recs if r["classification"] == c) for c in
                             ["A_improve_success_and_latency", "B_success_gain_latency_cost", "C_success_loss_latency_gain",
                              "D_both_worse", "uncertain_or_near_zero"]},
            "class_counts": class_counts_dev,
            "sign_case_counts_among_deviated": sign_counts_dev,
        }
        for c in s["class_counts"]:
            s["deviation_share_" + c] = (s["class_counts"][c] / nd) if nd else None
            s["all_state_share_" + c] = (s["class_counts"][c] / n) if n else None
        for c in sign_counts_dev:
            s["sign_share_of_all_deviations_" + c] = (sign_counts_dev[c] / nd) if nd else None
        s["effective_strict_share_of_all_deviations"] = s["deviation_share_A_improve_success_and_latency"]
        s["ineffective_share_of_all_deviations"] = s["deviation_share_D_both_worse"]
        s["net_total_beneficial_share_of_deviations"] = (sum(1 for r in devs if r["net_total_beneficial"]) / nd) if nd else None
        s["net_total_harmful_share_of_deviations"] = (sum(1 for r in devs if r["net_total_harmful"]) / nd) if nd else None
        prior_summary[kind] = s
    dc.write_csv(dc.DATA / "prior_counterfactual_comparison.csv", prior_rows)

    # ---------------- gradient conflict proxy ----------------
    ck, ck_meta = dc.load_checkpoint(6000)
    ac = dc.build_actor_critic(ck, device="cpu", requires_grad=True)
    states_all = np.load(dc.STATES / "branch_target_states.npz")["states"]
    # use state order same as formal state_id 0..99
    params = [p for n, p in ac.named_parameters() if n != "v.weight" and n != "v.bias"]
    names_actor = [n for n, p in ac.named_parameters() if n != "v.weight" and n != "v.bias"]
    # mapping adv by state/action
    adv_map = {(r["state_id"], r["action"]): r for r in adv_rows}
    grad_rows = []; layer_rows = []; grads_store = []
    for sid in sorted(formal_ids):
        to = target_outputs[sid]; fa = [int(x) for x in to["feasible_actions"]]
        mask = np.asarray(to["feasible_mask"], np.float32)
        s = torch.as_tensor(states_all[sid][None], dtype=torch.float32)
        mk = torch.as_tensor(mask[None], dtype=torch.float32)
        probs_ref = np.asarray(to["baseline_probs"], np.float64)
        AS = np.zeros(10); AL = np.zeros(10)
        for a in fa:
            AS[a] = float(adv_map[(sid, a)]["A_S_hat"]); AL[a] = float(adv_map[(sid, a)]["A_L_hat"])
        # policy probabilities from autograd path (should match probabilities)
        logits, val = ac(s)
        p = dc.masked_softmax(logits, mk)
        # check probs close to baseline
        prob_close = float(np.max(np.abs(p[0].detach().numpy() - probs_ref)))
        objS = (p[0] * torch.as_tensor(AS, dtype=torch.float32)).sum()
        objL = (p[0] * torch.as_tensor(AL, dtype=torch.float32)).sum()
        gS = torch.autograd.grad(objS, params, retain_graph=True, allow_unused=True)
        gL = torch.autograd.grad(objL, params, retain_graph=False, allow_unused=True)
        gSv = [torch.zeros_like(pr) if g is None else g.detach().clone() for g, pr in zip(gS, params)]
        gLv = [torch.zeros_like(pr) if g is None else g.detach().clone() for g, pr in zip(gL, params)]
        gWv = [0.1 * a + 0.9 * b for a, b in zip(gSv, gLv)]
        def norm(vs): return float(math.sqrt(sum(float(v.pow(2).sum()) for v in vs)))
        nS = norm(gSv); nL = norm(gLv); nW = norm(gWv)
        def dot(v1, v2): return float(sum(float((a * b).sum()) for a, b in zip(v1, v2)))
        cosSL = dot(gSv, gLv) / (nS * nL + 1e-12) if nS > 1e-12 and nL > 1e-12 else None
        cosSW = dot(gSv, gWv) / (nS * nW + 1e-12) if nS > 1e-12 and nW > 1e-12 else None
        cosLW = dot(gLv, gWv) / (nL * nW + 1e-12) if nL > 1e-12 and nW > 1e-12 else None
        # shared body vs actor head (pi)
        shared_idx = [i for i, n in enumerate(names_actor) if n.startswith("body.")]
        pi_idx = [i for i, n in enumerate(names_actor) if n.startswith("pi.")]
        nS_sh = norm([gSv[i] for i in shared_idx]); nL_sh = norm([gLv[i] for i in shared_idx])
        nW_sh = norm([gWv[i] for i in shared_idx])
        nS_pi = norm([gSv[i] for i in pi_idx]); nL_pi = norm([gLv[i] for i in pi_idx])
        nW_pi = norm([gWv[i] for i in pi_idx])
        cosSL_sh = dot([gSv[i] for i in shared_idx], [gLv[i] for i in shared_idx]) / (nS_sh * nL_sh + 1e-12) if nS_sh > 1e-12 and nL_sh > 1e-12 else None
        cosSL_pi = dot([gSv[i] for i in pi_idx], [gLv[i] for i in pi_idx]) / (nS_pi * nL_pi + 1e-12) if nS_pi > 1e-12 and nL_pi > 1e-12 else None
        row = {
            "state_id": sid, "task_id": to["task_id"], "map_id": to["map_id"], "progress": to["progress"],
            "progress_bin": to["progress_bin"], "n_feasible": len(fa), "n_actions": 10,
            "grad_proxy": "frozen_policy_expected_advantage_policy_gradient",
            "norm_gS": nS, "norm_gL": nL, "norm_gS_weighted_0.1": 0.1 * nS, "norm_gL_weighted_0.9": 0.9 * nL,
            "norm_combined_0.1gS_plus_0.9gL": nW,
            "cos_gS_gL": cosSL, "angle_deg_gS_gL": (math.degrees(math.acos(max(-1.0, min(1.0, cosSL)))) if cosSL is not None else None),
            "cos_gS_gcombined": cosSW, "cos_gL_gcombined": cosLW,
            "conflict_cos_negative": int(cosSL is not None and cosSL < 0),
            "zero_norm_flag": int(nS <= 1e-12 or nL <= 1e-12),
            "shared_body_norm_gS": nS_sh, "shared_body_norm_gL": nL_sh, "shared_body_norm_combined": nW_sh,
            "shared_body_cos_gS_gL": cosSL_sh, "actor_head_norm_gS": nS_pi, "actor_head_norm_gL": nL_pi,
            "actor_head_norm_combined": nW_pi, "actor_head_cos_gS_gL": cosSL_pi,
            "prob_autograd_vs_stored_max_abs_diff": prob_close,
            "A_S_norm_across_actions": float(math.sqrt(sum(float(adv_map[(sid, a)]["A_S_hat"]) ** 2 for a in fa))),
            "A_L_norm_across_actions": float(math.sqrt(sum(float(adv_map[(sid, a)]["A_L_hat"]) ** 2 for a in fa))),
        }
        grad_rows.append(row)
        for pi_idx_i, pname in enumerate(names_actor):
            layer_rows.append({
                "state_id": sid, "progress_bin": to["progress_bin"], "param_name": pname,
                "parameter_group": "shared_body" if pname.startswith("body.") else "actor_head",
                "grad_norm_S": float(gSv[pi_idx_i].norm()), "grad_norm_L": float(gLv[pi_idx_i].norm()),
                "grad_norm_combined": float(gWv[pi_idx_i].norm()),
            })
        grads_store.append({"sid": sid, "gS": [g.cpu().numpy() for g in gSv], "gL": [g.cpu().numpy() for g in gLv]})
    dc.write_csv(dc.DATA / "objective_gradient_conflict.csv", grad_rows)
    dc.write_csv(dc.DATA / "objective_gradient_layer_contributions.csv", layer_rows)
    # minibatch (fixed size 10 states sequential) and all-sample aggregate gradients
    mb_rows = []
    for i in range(0, len(grads_store), 10):
        chunk = grads_store[i:i + 10]
        # average over states in minibatch
        gS = [sum(c["gS"][k] for c in chunk) / len(chunk) for k in range(len(names_actor))]
        gL = [sum(c["gL"][k] for c in chunk) / len(chunk) for k in range(len(names_actor))]
        gW = [0.1 * a + 0.9 * b for a, b in zip(gS, gL)]
        nS = float(math.sqrt(sum(float(np.sum(x * x)) for x in gS)))
        nL = float(math.sqrt(sum(float(np.sum(x * x)) for x in gL)))
        nW = float(math.sqrt(sum(float(np.sum(x * x)) for x in gW)))
        dot = float(sum(float(np.sum(a * b)) for a, b in zip(gS, gL)))
        cos = dot / (nS * nL + 1e-12) if nS > 1e-12 and nL > 1e-12 else None
        mb_rows.append({"batch_id": i // 10, "n_states": len(chunk), "state_ids": ",".join(str(c["sid"]) for c in chunk),
                        "norm_gS": nS, "norm_gL": nL, "norm_combined_0.1gS_plus_0.9gL": nW,
                        "cos_gS_gL": cos, "angle_deg": (math.degrees(math.acos(max(-1.0, min(1.0, cos)))) if cos is not None else None),
                        "conflict_cos_negative": int(cos is not None and cos < 0),
                        "gradient_scope": "fixed_minibatch_10_states"})
    # all states aggregate
    n_all = len(grads_store)
    gS = [sum(c["gS"][k] for c in grads_store) / n_all for k in range(len(names_actor))]
    gL = [sum(c["gL"][k] for c in grads_store) / n_all for k in range(len(names_actor))]
    gW = [0.1 * a + 0.9 * b for a, b in zip(gS, gL)]
    nS = float(math.sqrt(sum(float(np.sum(x * x)) for x in gS)))
    nL = float(math.sqrt(sum(float(np.sum(x * x)) for x in gL)))
    nW = float(math.sqrt(sum(float(np.sum(x * x)) for x in gW)))
    dot = float(sum(float(np.sum(a * b)) for a, b in zip(gS, gL)))
    cos_all = dot / (nS * nL + 1e-12) if nS > 1e-12 and nL > 1e-12 else None
    mb_rows.append({"batch_id": -1, "n_states": n_all, "state_ids": "all", "norm_gS": nS, "norm_gL": nL,
                    "norm_combined_0.1gS_plus_0.9gL": nW, "cos_gS_gL": cos_all,
                    "angle_deg": (math.degrees(math.acos(max(-1.0, min(1.0, cos_all)))) if cos_all is not None else None),
                    "conflict_cos_negative": int(cos_all is not None and cos_all < 0),
                    "gradient_scope": "all_100_states_aggregate"})
    dc.write_csv(dc.DATA / "objective_gradient_minibatch.csv", mb_rows)
    # gradient conflict by progress bin
    g_by_prog = []
    for pb in sorted({r["progress_bin"] for r in grad_rows}):
        grp = [r for r in grad_rows if r["progress_bin"] == pb]
        cosv = [r["cos_gS_gL"] for r in grp if r["cos_gS_gL"] is not None]
        g_by_prog.append({
            "progress_bin": pb, "n_states": len(grp),
            "n_defined": len(cosv), "n_zero_norm": sum(r["zero_norm_flag"] for r in grp),
            "conflict_cos_negative_count": sum(r["conflict_cos_negative"] for r in grp),
            "conflict_cos_negative_rate_among_defined": (sum(r["conflict_cos_negative"] for r in grp) / len(cosv)) if cosv else None,
            "cos_gS_gL_mean": float(np.mean(cosv)) if cosv else None,
            "cos_gS_gL_median": float(np.median(cosv)) if cosv else None,
            "cos_gS_gL_p10": float(np.percentile(cosv, 10)) if cosv else None,
            "cos_gS_gL_p90": float(np.percentile(cosv, 90)) if cosv else None,
            "norm_gS_mean": float(np.mean([r["norm_gS"] for r in grp])),
            "norm_gL_mean": float(np.mean([r["norm_gL"] for r in grp])),
            "norm_combined_mean": float(np.mean([r["norm_combined_0.1gS_plus_0.9gL"] for r in grp])),
            "weighted_norm_ratio_0.9gL_over_0.1gS": float(np.mean([(0.9 * r["norm_gL"]) / max(0.1 * r["norm_gS"], 1e-12) for r in grp])),
        })
    dc.write_csv(dc.DATA / "objective_gradient_conflict_by_progress.csv", g_by_prog)
    # aggregate layer contributions
    layer_agg = []
    for pname in names_actor:
        grp = [r for r in layer_rows if r["param_name"] == pname]
        layer_agg.append({
            "param_name": pname, "parameter_group": grp[0]["parameter_group"], "n_states": len(grp),
            "mean_grad_norm_S": float(np.mean([r["grad_norm_S"] for r in grp])),
            "mean_grad_norm_L": float(np.mean([r["grad_norm_L"] for r in grp])),
            "mean_grad_norm_combined": float(np.mean([r["grad_norm_combined"] for r in grp])),
        })
    dc.write_csv(dc.DATA / "objective_gradient_layer_summary.csv", layer_agg)

    # ---------------- branch conditional critic check ----------------
    cond_rows = []
    for sid in sorted(formal_ids):
        to = target_outputs[sid]; info = state_info[sid]
        within_vars = []
        for a in info["fa"]:
            qt = np.asarray(info["reps"][a]["Q_total"], np.float64)
            within_vars.append(float(np.var(qt, ddof=1)) if len(qt) > 1 else 0.0)
        means = [info["means_T"][a] for a in info["fa"]]
        probs = [info["pi"][a] for a in info["fa"]]
        Vhat = info["V_T"]
        between_var = float(np.average([(m - Vhat) ** 2 for m in means], weights=probs)) if probs else 0.0
        cond_rows.append({
            "state_id": sid, "task_id": to["task_id"], "map_id": to["map_id"], "progress": to["progress"],
            "progress_bin": to["progress_bin"], "n_feasible": len(info["fa"]), "repeats": int(dc.CONFIG["branch"]["repeats_per_action"]),
            "baseline_value_V_s": float(to["baseline_value"]),
            "V_S_hat": info["V_S"], "V_L_hat": info["V_L"], "V_total_hat_mc": Vhat,
            "bias_V_minus_V_total_hat": float(to["baseline_value"]) - Vhat,
            "within_action_repeat_var_mean": float(np.mean(within_vars)),
            "between_action_value_var": between_var,
            "total_mc_var_approx": float(np.mean(within_vars) + between_var),
        })
    dc.write_csv(dc.DATA / "critic_branch_conditional_expectation.csv", cond_rows)
    cond_metrics = {
        "n_states": len(cond_rows),
        "mae_V_vs_Vhat": float(np.mean([abs(r["bias_V_minus_V_total_hat"]) for r in cond_rows])),
        "bias_V_minus_Vhat_mean": float(np.mean([r["bias_V_minus_V_total_hat"] for r in cond_rows])),
        "rmse_V_vs_Vhat": float(np.sqrt(np.mean([r["bias_V_minus_V_total_hat"] ** 2 for r in cond_rows]))),
        "mean_within_action_repeat_var": float(np.mean([r["within_action_repeat_var_mean"] for r in cond_rows])),
        "mean_between_action_var": float(np.mean([r["between_action_value_var"] for r in cond_rows])),
        "note": "Multi-rollout Monte Carlo conditional mean isolates repeat stochasticity (within-action) from action-induced between-action variation; still 3 repeats only.",
    }

    # ---------------- map-cluster bootstrap for key branch proportions/metrics ----------------
    reps = int(dc.CONFIG["bootstrap"]["replicates"]); seed = int(dc.CONFIG["bootstrap"]["seed"])
    maps = sorted({r["map_id"] for r in state_records})
    map_idx = {m: i for i, m in enumerate(maps)}
    M = len(maps)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M, size=(reps, M))
    boot_rows = []
    # precompute per map sums for class counts/prob mass and selected counts; plus state count
    n_maps = np.zeros(M)
    class_cnt = {c: np.zeros(M) for c in classes}
    class_w = {c: np.zeros(M) for c in classes}
    class_sel = {c: np.zeros(M) for c in classes}
    for sr in state_records:
        mi = map_idx[sr["map_id"]]; n_maps[mi] += 1
        for c in classes:
            class_cnt[c][mi] += sr["counts"][c]; class_w[c][mi] += sr["wmass"][c]
            class_sel[c][mi] += int(sr["sel_cls"] == c)
    for c in classes:
        # action share
        num = class_cnt[c][idx].sum(1); den = sum(class_cnt[x] for x in classes)[idx].sum(1)
        sh = num / den
        boot_rows.append({"metric": f"all_action_share::{c}", "point": cnt_all[c] / total_actions,
                          "ci_low_95": float(np.percentile(sh, 2.5)), "ci_high_95": float(np.percentile(sh, 97.5)),
                          "n_units": len(state_records), "n_maps": M, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
        w = class_w[c][idx].sum(1) / n_maps[idx].sum(1)
        boot_rows.append({"metric": f"policy_prob_weighted_share::{c}", "point": w_all[c] / n_states,
                          "ci_low_95": float(np.percentile(w, 2.5)), "ci_high_95": float(np.percentile(w, 97.5)),
                          "n_units": len(state_records), "n_maps": M, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
        sl = class_sel[c][idx].sum(1) / n_maps[idx].sum(1)
        boot_rows.append({"metric": f"deterministic_selected_share::{c}", "point": sel_cnt[c] / n_states,
                          "ci_low_95": float(np.percentile(sl, 2.5)), "ci_high_95": float(np.percentile(sl, 97.5)),
                          "n_units": len(state_records), "n_maps": M, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
    # gradient conflict proportion by map bootstrap
    map_g = {m: [r for r in grad_rows if r["map_id"] == m] for m in maps}
    gm_conf = np.asarray([sum(r["conflict_cos_negative"] for r in map_g[m]) for m in maps], float)
    gm_def = np.asarray([sum(1 for r in map_g[m] if r["cos_gS_gL"] is not None) for m in maps], float)
    num = gm_conf[idx].sum(1); den = gm_def[idx].sum(1)
    sh = np.divide(num, den, out=np.full(reps, np.nan), where=den > 0)
    n_def = sum(1 for r in grad_rows if r["cos_gS_gL"] is not None)
    boot_rows.append({"metric": "gradient_conflict_cos_negative_rate_defined", "point": sum(r["conflict_cos_negative"] for r in grad_rows) / max(n_def, 1),
                      "ci_low_95": float(np.nanpercentile(sh, 2.5)), "ci_high_95": float(np.nanpercentile(sh, 97.5)),
                      "n_units": n_def, "n_maps": M, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
    # prior deviation/success rates bootstrap
    for kind in ("A", "B"):
        pr = [r for r in prior_rows if r["prior_kind"] == kind]
        if not pr: continue
        map_ids = sorted({r["map_id"] for r in pr}); mi = {m: i for i, m in enumerate(map_ids)}; MM = len(map_ids)
        rngp = np.random.default_rng(seed); idxp = rngp.integers(0, MM, size=(reps, MM))
        for field in ("deviated", "effective_strict_A", "ineffective_D", "net_total_beneficial"):
            vals = np.zeros(MM); cnts = np.zeros(MM)
            for r in pr:
                vals[mi[r["map_id"]]] += float(r[field]); cnts[mi[r["map_id"]]] += 1.0
            b = vals[idxp].sum(1) / cnts[idxp].sum(1)
            boot_rows.append({"metric": f"prior_{kind}::{field}_state_rate", "point": float(np.mean([r[field] for r in pr])),
                              "ci_low_95": float(np.percentile(b, 2.5)), "ci_high_95": float(np.percentile(b, 97.5)),
                              "n_units": len(pr), "n_maps": MM, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
        devs = [r for r in pr if r["deviated"]]
        if devs:
            map_ids2 = sorted({r["map_id"] for r in pr}); mi2 = {m: i for i, m in enumerate(map_ids2)}; MM2 = len(map_ids2)
            rngp2 = np.random.default_rng(seed); idxp2 = rngp2.integers(0, MM2, size=(reps, MM2))
            for field in ("delta_Q_total_ppo_minus_prior", "delta_Q_S_ppo_minus_prior", "delta_Q_L_ppo_minus_prior", "delta_branch_final_avg_single_step_latency_ms_ppo_minus_prior"):
                vals = np.zeros(MM2); cnts = np.zeros(MM2)
                for r in devs:
                    vals[mi2[r["map_id"]]] += float(r[field]); cnts[mi2[r["map_id"]]] += 1.0
                bmean = np.divide(vals[idxp2].sum(1), cnts[idxp2].sum(1), out=np.full(reps, np.nan), where=cnts[idxp2].sum(1) > 0)
                boot_rows.append({"metric": f"prior_{kind}::deviated::{field}_mean", "point": float(np.mean([float(r[field]) for r in devs])),
                                  "ci_low_95": float(np.nanpercentile(bmean, 2.5)), "ci_high_95": float(np.nanpercentile(bmean, 97.5)),
                                  "n_units": len(devs), "n_maps": MM2, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
            for field in ("effective_strict_A", "ineffective_D", "net_total_beneficial"):
                vals = np.zeros(MM2); cnts = np.zeros(MM2)
                for r in devs:
                    vals[mi2[r["map_id"]]] += float(r[field]); cnts[mi2[r["map_id"]]] += 1.0
                b = np.divide(vals[idxp2].sum(1), cnts[idxp2].sum(1), out=np.full(reps, np.nan), where=cnts[idxp2].sum(1) > 0)
                boot_rows.append({"metric": f"prior_{kind}::deviated::{field}_share", "point": float(np.mean([r[field] for r in devs])),
                                  "ci_low_95": float(np.nanpercentile(b, 2.5)), "ci_high_95": float(np.nanpercentile(b, 97.5)),
                                  "n_units": len(devs), "n_maps": MM2, "bootstrap_reps": reps, "seed": seed, "cluster_unit": "map_id"})
    dc.write_csv(dc.DATA / "branch_bootstrap_summary.csv", boot_rows)

    # ---------------- summary ----------------
    selected_class_counts = {c: sum(1 for r in adv_rows if r["is_deterministic_selected"] and r["classification"] == c) for c in classes}
    # sensitivity: sign-only quadrants and alternative thresholds
    sign_only = {"I": 0, "II": 0, "III": 0, "IV": 0, "zero_component": 0}
    for r in adv_rows:
        a = float(r["A_S_hat"]); b = float(r["A_L_hat"])
        if a > 1e-12 and b > 1e-12: sign_only["I"] += 1
        elif a > 1e-12 and b < -1e-12: sign_only["II"] += 1
        elif a < -1e-12 and b > 1e-12: sign_only["III"] += 1
        elif a < -1e-12 and b < -1e-12: sign_only["IV"] += 1
        else: sign_only["zero_component"] += 1
    threshold_sensitivity = {}
    for ts, tl in [(0.05, 0.01), (0.01, 0.005), (0.02, 0.005)]:
        cc = {"I": 0, "II": 0, "III": 0, "IV": 0, "near_zero": 0}
        for r in adv_rows:
            a = float(r["A_S_hat"]); b = float(r["A_L_hat"])
            if abs(a) <= ts or abs(b) <= tl: cc["near_zero"] += 1
            elif a > 0 and b > 0: cc["I"] += 1
            elif a > 0 and b < 0: cc["II"] += 1
            elif a < 0 and b > 0: cc["III"] += 1
            else: cc["IV"] += 1
        threshold_sensitivity[f"AS<={ts}_AL<={tl}"] = cc
    summary = {
        "schema": "k11a_ppo_branch_analysis_v1", "generated_at": dc.now_bjt(),
        "n_states": n_states, "n_branches": len(rows), "branches_per_state_action": int(dc.CONFIG["branch"]["repeats_per_action"]),
        "n_feasible_actions_total": total_actions,
        "audit": {"max_decomp_identity_error": max_decomp, "max_step_decomp_error": max_step_decomp,
                  "restore_max_abs_state_max": float(max(t["restore_max_abs_state"] for t in target_outputs.values())),
                  "restore_max_abs_latency_max_ms": float(max(t["restore_max_abs_latency_ms"] for t in target_outputs.values())),
                  "prob_autograd_vs_stored_max_abs_diff": float(max(r["prob_autograd_vs_stored_max_abs_diff"] for r in grad_rows))},
        "advantage_estimates": {
            "estimate_type": "Monte Carlo counterfactual advantage estimate (not an existing dual-Critic output)",
            "definitions": {"V_S_hat": "sum_a pi(a|s) mean_r Q_S_hat", "V_L_hat": "sum_a pi(a|s) mean_r Q_L_hat",
                            "A_S_hat": "Q_S_hat - V_S_hat", "A_L_hat": "Q_L_hat - V_L_hat",
                            "A_total_hat": "0.1*A_S_hat + 0.9*A_L_hat",
                            "near_zero_thresholds": {"A_S": THRESH_S, "A_L": THRESH_L},
                            "classification_order": ["near_zero_or_uncertain", "repeat_uncertain", "I_both_improve",
                                                     "II_success_gain_latency_cost", "III_latency_gain_success_loss", "IV_both_worse"]},
            "class_proportions": proportion_rows,
            "A_S_A_L_pearson": corr_p, "A_S_A_L_spearman": corr_s,
            "weighted_abs_ratio_0.1AS_over_0.9AL_mean": float(np.mean(np.abs(0.1 * all_S)) / max(np.mean(np.abs(0.9 * all_L)), 1e-12)),
            "cancel_metric_mean": float(np.mean(cancel_all)), "cancel_metric_median": float(np.median(cancel_all)),
            "cancel_metric_p90": float(np.percentile(cancel_all, 90)),
            "conflict_action_count": len(conflict_actions),
            "conflict_action_cancel_mean": float(np.mean(neg_cancel_type)) if len(neg_cancel_type) else None,
            "deterministic_selected_class_counts": selected_class_counts,
            "selected_typeIII_enrichment_vs_uniform": ((selected_class_counts["III_latency_gain_success_loss"] / n_states) /
                                                        max(cnt_all["III_latency_gain_success_loss"] / total_actions, 1e-12)),
            "selected_typeIII_prob_mass_share": next((x["policy_probability_weighted_share"] for x in proportion_rows if x["class"] == "III_latency_gain_success_loss"), None),
            "sign_only_quadrant_counts_all_actions": sign_only,
            "sign_only_quadrant_shares_all_actions": {k: (v / total_actions) for k, v in sign_only.items()},
            "threshold_sensitivity_all_actions": threshold_sensitivity,
            "n_states_with_better_unselected_typeI_action": len(missed_I),
            "share_states_with_better_unselected_typeI_action": len(missed_I) / n_states,
            "missed_typeI_mean_delta_Q_total": float(np.mean([r["delta_Q_total"] for r in missed_I])) if missed_I else None,
        },
        "gradient_proxy": {
            "note": "Frozen-policy expected-action objective gradient proxy over all feasible actions weighted by pi(a|s); NOT full historical PPO-Clip update gradient.",
            "n_states": len(grad_rows),
            "cos_gS_gL_mean": float(np.mean([r["cos_gS_gL"] for r in grad_rows if r["cos_gS_gL"] is not None])) if any(r["cos_gS_gL"] is not None for r in grad_rows) else None,
            "cos_gS_gL_median": float(np.median([r["cos_gS_gL"] for r in grad_rows if r["cos_gS_gL"] is not None])) if any(r["cos_gS_gL"] is not None for r in grad_rows) else None,
            "conflict_proportion_defined": (sum(r["conflict_cos_negative"] for r in grad_rows) / max(n_def, 1)),
            "n_defined": n_def, "n_zero_norm": sum(r["zero_norm_flag"] for r in grad_rows),
            "all_sample_aggregate": mb_rows[-1],
            "by_progress": g_by_prog,
            "layer_summary": layer_agg,
        },
        "branch_conditional_critic": cond_metrics,
        "prior_counterfactual": prior_summary,
        "bootstrap": {"replicates": reps, "seed": seed, "cluster_unit": "map_id", "file": "branch_bootstrap_summary.csv"},
    }
    dc.write_json_atomic(dc.DATA / "branch_analysis_summary.json", summary)
    dc.write_json_atomic(dc.DATA / "branch_analysis_done.json", {"time": dc.now_bjt(), "ok": True})
    print(json.dumps({"ok": True, "n_states": n_states, "n_branches": len(rows),
                      "classes": {c: cnt_all[c] for c in classes},
                      "gradient_conflict_prop": summary["gradient_proxy"]["conflict_proportion_defined"],
                      "prior_A": prior_summary.get("A", {}).get("deviation_rate"),
                      "prior_B": prior_summary.get("B", {}).get("deviation_rate")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
