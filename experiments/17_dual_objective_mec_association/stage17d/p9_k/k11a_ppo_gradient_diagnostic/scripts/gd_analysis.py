#!/usr/bin/env python3
"""Full analysis of K11-A-PPO-Gradient-Diagnostic completed 5000-episode run.

Reads real gradient logs (updates/*.json, transitions/*.csv.gz), history and
historical original PPO log. Produces compact aggregate CSV/JSON deliverables.
Raw vectors/checkpoints remain on server.
"""
from __future__ import annotations

import csv, gzip, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gd_common as gd

DATA = ROOT / "data"; DATA.mkdir(parents=True, exist_ok=True)
UPD_DIR = gd.RUN_DIR / "gradient_logs" / "updates"
TR_DIR = gd.RUN_DIR / "gradient_logs" / "transitions"
HIST = gd.RUN_DIR / "history.jsonl"
ORIG_HIST = Path(gd.CONFIG["original_ppo_history"])
THR = 1e-8
EPS = 1e-12
WINDOWS = [("1-500", 1, 500), ("501-1000", 501, 1000), ("1001-1500", 1001, 1500),
           ("1501-2000", 1501, 2000), ("2001-2500", 2001, 2500), ("2501-3000", 2501, 3000),
           ("3001-3500", 3001, 3500), ("3501-4000", 3501, 4000), ("4001-4500", 4001, 4500),
           ("4501-5000", 4501, 5000)]
PHASES = [("Early_1-1666", 1, 1666), ("Mid_1667-3333", 1667, 3333), ("Late_3334-5000", 3334, 5000)]


def f(x, d=None):
    if x is None: return d
    try:
        v = float(x)
        return v if math.isfinite(v) else d
    except Exception:
        return d


def vals(rows, key):
    return [v for v in (f(r.get(key)) for r in rows) if v is not None]


def mean(v): return statistics.mean(v) if v else None
def std(v): return statistics.stdev(v) if len(v) > 1 else (0.0 if v else None)
def median(v): return statistics.median(v) if v else None


def quant(v, q):
    if not v: return None
    s = sorted(v); idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def dist_summary(v):
    v = [x for x in v if x is not None]
    if not v: return {"n": 0}
    return {"n": len(v), "mean": mean(v), "std": std(v), "min": min(v), "max": max(v),
            "median": median(v), "p05": quant(v, .05), "p10": quant(v, .10), "p25": quant(v, .25),
            "p75": quant(v, .75), "p90": quant(v, .90), "p95": quant(v, .95), "p99": quant(v, .99)}


def write_csv(name, rows, fields=None):
    gd.write_csv(DATA / name, rows, fields)


def load_all():
    upd_files = sorted(UPD_DIR.glob("update_*.json"))
    updates, mbs, layers = [], [], []
    for p in upd_files:
        d = gd.read_json(p, None)
        if not d: continue
        u = d.get("update", {}) or {}
        u["_file"] = p.name
        updates.append(u)
        for mb in (d.get("minibatches") or []):
            mb["_early_stopped"] = bool(u.get("early_stopped_target_kl")) or int(u.get("ppo_epochs_done", 4) or 4) < 4
            mb["_ppo_epochs_done"] = int(u.get("ppo_epochs_done", 4) or 4)
            mb["_update_episode_end"] = int(u.get("episode_end", mb.get("episode_end", -1)) or -1)
            mbs.append(mb)
        for la in (d.get("layers") or []):
            layers.append(la)
    return updates, mbs, layers


def phase_of(ep):
    for name, a, b in WINDOWS:
        if a <= ep <= b:
            return name
    return "outside"


def pgroup_of(ep):
    for name, a, b in PHASES:
        if a <= ep <= b:
            return name
    return "outside"


def conflict_stats(rows, thr=THR):
    valid = [r for r in rows if (f(r.get("norm_gS"), 0.0) > thr and f(r.get("norm_gL"), 0.0) > thr)]
    n = len(rows); nv = len(valid)
    zs = sum(1 for r in rows if f(r.get("norm_gS"), 0.0) <= thr)
    zl = sum(1 for r in rows if f(r.get("norm_gL"), 0.0) <= thr)
    zb = sum(1 for r in rows if f(r.get("norm_gS"), 0.0) <= thr and f(r.get("norm_gL"), 0.0) <= thr)
    cos = [f(r.get("cos_SL")) for r in valid if f(r.get("cos_SL")) is not None]
    cos2 = [f(r.get("cos_SL_m2")) for r in valid if f(r.get("cos_SL_m2")) is not None]
    sc = sum(1 for c in cos if c < -0.5); wc = sum(1 for c in cos if -0.5 <= c < 0)
    wa = sum(1 for c in cos if 0 <= c < 0.5); sa = sum(1 for c in cos if c >= 0.5)
    return {"n_updates": len(set(r.get("update_id") for r in rows)), "n": n, "n_valid": nv,
            "n_zero_success": zs, "n_zero_latency": zl, "n_both_zero": zb,
            "frac_zero_success_all": zs / n if n else None, "frac_zero_latency_all": zl / n if n else None,
            "frac_valid_all": nv / n if n else None,
            "n_conflict_valid": sc + wc, "conflict_frac_valid": (sc + wc) / nv if nv else None,
            "conflict_frac_all": (sc + wc) / n if n else None,
            "n_strong_conflict": sc, "strong_conflict_frac_valid": sc / nv if nv else None,
            "n_weak_conflict": wc, "weak_conflict_frac_valid": wc / nv if nv else None,
            "n_weak_aligned": wa, "weak_aligned_frac_valid": wa / nv if nv else None,
            "n_strong_aligned": sa, "strong_aligned_frac_valid": sa / nv if nv else None,
            "cos_mean": mean(cos), "cos_median": median(cos), "cos_p10": quant(cos, .10), "cos_p25": quant(cos, .25),
            "cos_p75": quant(cos, .75), "cos_p90": quant(cos, .90),
            "cos_m2_mean": mean(cos2), "cos_m2_median": median(cos2),
            "conflict_frac_m2_valid": (sum(1 for c in cos2 if c < 0) / len(cos2)) if cos2 else None,
            "weighted_norm_S_median": median(vals(valid, "weighted_norm_gS")),
            "weighted_norm_L_median": median(vals(valid, "weighted_norm_gL")),
            "R_grad_median": median([wl / ws for ws, wl in zip(vals(valid, "weighted_norm_gS"), vals(valid, "weighted_norm_gL")) if ws and ws > 0]) if nv else None,
            "latency_dominant_ratio": (sum(1 for ws, wl in zip(vals(valid, "weighted_norm_gS"), vals(valid, "weighted_norm_gL")) if ws > 0 and wl > ws) / nv) if nv else None,
            "cancellation_median": median(vals(valid, "cancellation_ratio")),
            "type_counts": dict_count(rows, "actual_update_type"),
            "type_III_frac_all": sum(1 for r in rows if r.get("actual_update_type") == "Type_III_latency_up_success_down") / n if n else None,
            "type_III_frac_valid": sum(1 for r in valid if r.get("actual_update_type") == "Type_III_latency_up_success_down") / nv if nv else None,
            "projection_triggered": sum(1 for r in rows if r.get("projection_triggered")),
            "projection_trigger_ratio": sum(1 for r in rows if r.get("projection_triggered")) / n if n else None,
            "clip_frac_mean": mean(vals(rows, "clip_fraction")), "approx_kl_mean": mean(vals(rows, "approx_kl")),
            "active_clipped_branch_mean": mean(vals(rows, "active_clipped_branch_fraction"))}


def dict_count(rows, key):
    d = defaultdict(int)
    for r in rows:
        d[str(r.get(key))] += 1
    return dict(d)


def main():
    gd.ensure_dirs()
    updates, mbs, layers = load_all()
    history = gd.read_jsonl(HIST)
    summary = {"time": gd.now_bjt(), "experiment": "K11-A-PPO-Gradient-Diagnostic",
               "n_updates": len(updates), "n_minibatches": len(mbs), "n_layer_records": len(layers),
               "n_history_rows": len(history), "threshold_default": THR,
               "episode_extension": gd.CONFIG.get("episode_extension"),
               "training_summary": gd.read_json(gd.RUN_DIR / "training_summary.json", {})}

    # ---------------- overall conflict + phases + epochs ----------------
    overall = conflict_stats(mbs)
    summary["overall"] = overall
    phase_rows = []
    for name, a, b in WINDOWS:
        sub = [m for m in mbs if a <= int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1) <= b]
        row = {"phase_window": name, "episode_start_bound": a, "episode_end_bound": b, **conflict_stats(sub)}
        row["type_counts"] = json.dumps(row.get("type_counts", {}))
        phase_rows.append(row)
    for name, a, b in PHASES:
        sub = [m for m in mbs if a <= int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1) <= b]
        row = {"phase_window": name, "episode_start_bound": a, "episode_end_bound": b, **conflict_stats(sub)}
        row["type_counts"] = json.dumps(row.get("type_counts", {}))
        phase_rows.append(row)
    write_csv("gradient_conflict_by_phase.csv", phase_rows)

    epoch_rows = []
    for ep in (1, 2, 3, 4):
        sub = [m for m in mbs if int(m.get("ppo_epoch", -1) or -1) == ep]
        row = {"ppo_epoch": ep, **conflict_stats(sub)}
        row["type_counts"] = json.dumps(row.get("type_counts", {}))
        epoch_rows.append(row)
    write_csv("gradient_conflict_by_epoch.csv", epoch_rows)
    summary["by_epoch"] = epoch_rows

    # ---------------- by layer ----------------
    groups = {"shared_body": {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias"},
              "actor_head": {"pi.weight", "pi.bias"},
              "critic_head": {"v.weight", "v.bias"},
              "shared_plus_actor": {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "pi.weight", "pi.bias"},
              "all_layers": {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "pi.weight", "pi.bias", "v.weight", "v.bias"}}
    layer_rows = []
    for gname, names in groups.items():
        sub = [x for x in layers if x.get("layer") in names]
        layer_rows.append({"layer_group": gname, "layer": "*", **conflict_stats(sub)})
    for lname in sorted(set(x.get("layer") for x in layers if x.get("layer"))):
        sub = [x for x in layers if x.get("layer") == lname]
        layer_rows.append({"layer_group": "single_layer", "layer": lname, **conflict_stats(sub)})
    write_csv("gradient_conflict_by_layer.csv", layer_rows)
    summary["by_layer"] = layer_rows

    # ---------------- threshold sensitivity ----------------
    thr_rows = []
    for thr in (1e-12, 1e-10, 1e-8, 1e-6):
        r = conflict_stats(mbs, thr)
        thr_rows.append({"threshold": thr, **{k: r.get(k) for k in (
            "n", "n_valid", "n_zero_success", "n_zero_latency", "n_both_zero",
            "frac_zero_success_all", "frac_zero_latency_all", "n_conflict_valid",
            "conflict_frac_valid", "conflict_frac_all", "cos_mean", "cos_median")}})
    write_csv("nearzero_threshold_sensitivity.csv", thr_rows)
    summary["threshold_sensitivity"] = thr_rows

    # ---------------- scale/validity ----------------
    valid = [m for m in mbs if f(m.get("norm_gS"), 0) > THR and f(m.get("norm_gL"), 0) > THR]
    conflict = [m for m in valid if f(m.get("cos_SL"), 0) < 0]
    nonconf = [m for m in valid if f(m.get("cos_SL"), 0) >= 0]
    scale_rows = []
    for name, arr in (("norm_gS", vals(mbs, "norm_gS")), ("norm_gL", vals(mbs, "norm_gL")),
                      ("weighted_norm_gS", vals(mbs, "weighted_norm_gS")),
                      ("weighted_norm_gL", vals(mbs, "weighted_norm_gL")),
                      ("norm_joint", vals(mbs, "norm_joint")), ("norm_gS_m2", vals(mbs, "norm_gS_m2")),
                      ("norm_gL_m2", vals(mbs, "norm_gL_m2")), ("norm_joint_m2", vals(mbs, "norm_joint_m2")),
                      ("R_grad_weighted", [wl / ws for ws, wl in zip(vals(mbs, "weighted_norm_gS"), vals(mbs, "weighted_norm_gL")) if ws and ws > 0]),
                      ("R_grad_unweighted", vals(mbs, "R_grad_unweighted")),
                      ("R_grad_m2", vals(mbs, "R_grad_m2")),
                      ("cancellation_all", vals(mbs, "cancellation_ratio")),
                      ("cancellation_conflict", vals(conflict, "cancellation_ratio")),
                      ("cancellation_nonconflict", vals(nonconf, "cancellation_ratio"))):
        scale_rows.append({"metric": name, **dist_summary(arr)})
    write_csv("gradient_scale_stats.csv", scale_rows)
    summary["scale"] = {r["metric"]: r for r in scale_rows}
    rg = [wl / ws for ws, wl in zip(vals(valid, "weighted_norm_gS"), vals(valid, "weighted_norm_gL")) if ws and ws > 0]
    summary["scale_dominance"] = {
        "latency_dominant_ratio_gt1": sum(1 for x in rg if x > 1) / len(rg) if rg else None,
        "latency_gt2_ratio": sum(1 for x in rg if x > 2) / len(rg) if rg else None,
        "latency_gt5_ratio": sum(1 for x in rg if x > 5) / len(rg) if rg else None,
        "success_dominant_ratio_lt1": sum(1 for x in rg if x < 1) / len(rg) if rg else None,
        "similar_scale_0.5_2_ratio": sum(1 for x in rg if 0.5 <= x <= 2) / len(rg) if rg else None,
    }

    # ---------------- actual update behavior ----------------
    type_rows = []
    type_names = sorted(set(str(m.get("actual_update_type")) for m in mbs))
    for typ in type_names:
        sub = [m for m in mbs if str(m.get("actual_update_type")) == typ]
        near = [m for m in sub if str(m.get("actual_update_type", "")).startswith("near_zero")]
        type_rows.append({"actual_update_type": typ, "n": len(sub), "fraction_all": len(sub) / len(mbs) if mbs else None,
                          "n_near_zero_flag": len(near),
                          "I_S": dist_summary(vals(sub, "dot_success_actual_update")),
                          "I_L": dist_summary(vals(sub, "dot_latency_actual_update")),
                          "I_joint": dist_summary(vals(sub, "dot_joint_actual_update")),
                          "norm_delta_theta": dist_summary(vals(sub, "norm_actual_parameter_update")),
                          "cos_S_delta_mean": mean(vals(sub, "cos_S_delta")),
                          "cos_L_delta_mean": mean(vals(sub, "cos_L_delta")),
                          "cos_J_delta_mean": mean(vals(sub, "cos_J_delta"))})
    type_flat = []
    for r in type_rows:
        d = {"actual_update_type": r["actual_update_type"], "n": r["n"], "fraction_all": r["fraction_all"],
             "n_near_zero_flag": r["n_near_zero_flag"],
             "I_S_mean": r["I_S"].get("mean"), "I_S_median": r["I_S"].get("median"),
             "I_L_mean": r["I_L"].get("mean"), "I_L_median": r["I_L"].get("median"),
             "I_joint_mean": r["I_joint"].get("mean"), "I_joint_median": r["I_joint"].get("median"),
             "norm_delta_theta_median": r["norm_delta_theta"].get("median"),
             "cos_S_delta_mean": r["cos_S_delta_mean"], "cos_L_delta_mean": r["cos_L_delta_mean"],
             "cos_J_delta_mean": r["cos_J_delta_mean"]}
        type_flat.append(d)
    write_csv("actual_update_behavior.csv", type_flat)
    summary["actual_update_types"] = type_flat
    # by phase and epoch for update types
    ut_phase = []
    for label, groups_def, keyfn in (("phase_window", WINDOWS, lambda m: phase_of(int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1))),
                                     ("phase_group", PHASES, lambda m: pgroup_of(int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1))),
                                     ("ppo_epoch", [(str(i), i, i) for i in (1, 2, 3, 4)], lambda m: str(int(m.get("ppo_epoch", -1) or -1)))):
        for name, a, b in groups_def:
            sub = [m for m in mbs if keyfn(m) == (str(a) if label == "ppo_epoch" else name)]
            if not sub: continue
            ut_phase.append({"group_type": label, "group": name, "n": len(sub),
                             "type_I": sum(1 for m in sub if m.get("actual_update_type") == "Type_I_good_both"),
                             "type_II": sum(1 for m in sub if m.get("actual_update_type") == "Type_II_success_up_latency_down"),
                             "type_III": sum(1 for m in sub if m.get("actual_update_type") == "Type_III_latency_up_success_down"),
                             "type_IV": sum(1 for m in sub if m.get("actual_update_type") == "Type_IV_bad_both"),
                             "type_III_frac": sum(1 for m in sub if m.get("actual_update_type") == "Type_III_latency_up_success_down") / len(sub),
                             "I_S_median": median(vals(sub, "dot_success_actual_update")),
                             "I_L_median": median(vals(sub, "dot_latency_actual_update")),
                             "I_joint_median": median(vals(sub, "dot_joint_actual_update")),
                             "near_zero_flag": sum(1 for m in sub if str(m.get("actual_update_type", "")).startswith("near_zero"))})
    write_csv("actual_update_types_by_phase_epoch.csv", ut_phase)
    summary["actual_update_by_phase_epoch"] = ut_phase

    # ---------------- shared gradient / actor-critic ----------------
    sh_rows = []
    for label, groups_def, keyfn in (("overall", [("all", 1, 5000)], lambda m: "all"),
                                     ("phase_window", WINDOWS, lambda m: phase_of(int(m.get("_update_episode_end", m.get("episode_end", -1)) or -1))),
                                     ("ppo_epoch", [(str(i), i, i) for i in (1, 2, 3, 4)], lambda m: str(int(m.get("ppo_epoch", -1) or -1)))):
        for name, a, b in groups_def:
            sub = [m for m in mbs if keyfn(m) == (str(a) if label == "ppo_epoch" else name)]
            if not sub: continue
            sh_rows.append({"group_type": label, "group": name, "n": len(sub),
                            "cos_policy_critic_mean": mean(vals(sub, "policy_critic_cos")),
                            "cos_policy_critic_median": median(vals(sub, "policy_critic_cos")),
                            "cos_policy_entropy_mean": mean(vals(sub, "policy_entropy_cos")),
                            "cos_success_critic_mean": mean(vals(sub, "success_critic_cos")),
                            "cos_latency_critic_mean": mean(vals(sub, "latency_critic_cos")),
                            "actor_grad_norm_median": median(vals(sub, "actor_grad_norm")),
                            "value_grad_norm_median": median(vals(sub, "norm_value_grad")),
                            "entropy_grad_norm_median": median(vals(sub, "norm_entropy_grad")),
                            "critic_actor_norm_ratio_median": median(vals(sub, "critic_actor_norm_ratio")),
                            "clip_trigger_frac": mean([1.0 if m.get("gradient_clip_triggered") else 0.0 for m in sub]),
                            "grad_norm_original_task_median": median(vals(sub, "grad_norm_original_task")),
                            "ratio_std_mean": mean(vals(sub, "ratio_std")),
                            "clip_fraction_mean": mean(vals(sub, "clip_fraction")),
                            "approx_kl_mean": mean(vals(sub, "approx_kl"))})
    write_csv("shared_gradient_interference.csv", sh_rows)
    summary["shared_interference"] = sh_rows

    # ---------------- projection simulation ----------------
    proj = [m for m in mbs if m.get("projection_triggered")]
    nonproj = [m for m in mbs if not m.get("projection_triggered")]
    proj_rows = []
    for label, arr in (("all_updates", mbs), ("projection_triggered", proj), ("projection_not_triggered", nonproj)):
        proj_rows.append({"subset": label, "n": len(arr),
                          "trigger_ratio": len(proj) / len(mbs) if mbs else None,
                          "cos_SL_before_mean": mean(vals(arr, "cos_SL")),
                          "cos_SL_before_median": median(vals(arr, "cos_SL")),
                          "cos_SL_after_mean": mean(vals(arr, "cos_SL_after_projection")),
                          "cos_SL_after_median": median(vals(arr, "cos_SL_after_projection")),
                          "angle_SL_before_mean": mean(vals(arr, "angle_SL_before_projection")),
                          "angle_SL_after_mean": mean(vals(arr, "angle_SL_after_projection")),
                          "norm_joint_median": median(vals(arr, "norm_joint")),
                          "projected_gradient_norm_median": median(vals(arr, "projected_gradient_norm")),
                          "projection_grad_change_norm_median": median(vals(arr, "projection_grad_change_norm")),
                          "projection_grad_change_ratio_mean": mean(vals(arr, "projection_grad_change_ratio")),
                          "cos_S_joint_before_mean": mean(vals(arr, "cos_S_joint_before_projection")),
                          "cos_S_joint_after_mean": mean(vals(arr, "cos_S_joint_after_projection")),
                          "cos_L_joint_before_mean": mean(vals(arr, "cos_L_joint_before_projection")),
                          "cos_L_joint_after_mean": mean(vals(arr, "cos_L_joint_after_projection")),
                          "dot_success_shadow_orig_mean": mean(vals(arr, "dot_success_shadow_orig")),
                          "dot_success_shadow_projected_mean": mean(vals(arr, "dot_success_shadow_projected")),
                          "dot_latency_shadow_orig_mean": mean(vals(arr, "dot_latency_shadow_orig")),
                          "dot_latency_shadow_projected_mean": mean(vals(arr, "dot_latency_shadow_projected")),
                          "dot_joint_shadow_orig_mean": mean(vals(arr, "dot_joint_shadow_orig")),
                          "dot_joint_shadow_projected_mean": mean(vals(arr, "dot_joint_shadow_projected")),
                          "projected_success_improvement_mean": mean(vals(arr, "projected_success_improvement")),
                          "projected_success_improvement_median": median(vals(arr, "projected_success_improvement")),
                          "projected_latency_change_mean": mean(vals(arr, "projected_latency_change")),
                          "projected_latency_change_median": median(vals(arr, "projected_latency_change")),
                          "projected_joint_change_mean": mean(vals(arr, "projected_joint_change")),
                          "projected_joint_change_median": median(vals(arr, "projected_joint_change")),
                          "shadow_proj_norm_update_median": median(vals(arr, "shadow_proj_norm_update")),
                          "shadow_original_rel_err_max": max(vals(arr, "shadow_original_rel_err") or [0]),
                          "shadow_original_cos_mean": mean(vals(arr, "shadow_original_cos"))})
    write_csv("projection_simulation_summary.csv", proj_rows)
    summary["projection"] = proj_rows
    summary["projection_triggered_count"] = len(proj)
    summary["projection_trigger_ratio"] = len(proj) / len(mbs) if mbs else None
    # heldout proxy validation (triggered minibatches)
    held_all = [m for m in mbs if "heldout_n" in m]
    held_ok = [m for m in held_all if int(m.get("heldout_n", 0) or 0) > 0 and f(m.get("heldout_success_change")) is not None]
    held_unavail = [m for m in held_all if int(m.get("heldout_n", 0) or 0) <= 0]
    heldout_stats = {"n_triggered_with_heldout_attempt": len(held_all), "n_available": len(held_ok), "n_unavailable": len(held_unavail),
                     "heldout_success_change_mean": mean(vals(held_ok, "heldout_success_change")),
                     "heldout_success_change_median": median(vals(held_ok, "heldout_success_change")),
                     "heldout_latency_change_mean": mean(vals(held_ok, "heldout_latency_change")),
                     "heldout_latency_change_median": median(vals(held_ok, "heldout_latency_change")),
                     "heldout_joint_change_mean": mean(vals(held_ok, "heldout_joint_change")),
                     "heldout_joint_change_median": median(vals(held_ok, "heldout_joint_change")),
                     "heldout_success_positive_frac": (sum(1 for m in held_ok if (f(m.get("heldout_success_change"), 0) or 0) > 0) / len(held_ok)) if held_ok else None,
                     "na_reasons": {}}
    for m in held_unavail[:5000]:
        r = str(m.get("heldout_unavailable_reason", "unknown")); heldout_stats["na_reasons"][r] = heldout_stats["na_reasons"].get(r, 0) + 1
    summary["heldout_proxy"] = heldout_stats
    summary["heldout_proxy_note"] = "Held-out rows selected from different episodes/tasks in the same rollout; surrogate objective J_S/J_L/J_total changes evaluated at theta_proj_shadow vs theta_before; proxy only, not closed-loop performance."
    # non-triggered zero-diff audit
    nz = [abs(f(m.get("projected_success_improvement"), 0) or 0) for m in nonproj]
    summary["non_triggered_projection_zero_check"] = {"n_non_triggered": len(nonproj), "max_abs_projected_success_improvement": max(nz) if nz else None,
                                                      "n_nonzero": sum(1 for x in nz if x > 1e-12)}

    # ---------------- PPO clip / KL / early stop relations ----------------
    rel_rows = []
    for label, arrs in (("early_stopped", [m for m in mbs if m.get("_early_stopped")]),
                        ("not_early_stopped", [m for m in mbs if not m.get("_early_stopped")]),
                        ("clip_frac_zero", [m for m in mbs if (f(m.get("clip_fraction"), 0) or 0) == 0]),
                        ("clip_frac_positive", [m for m in mbs if (f(m.get("clip_fraction"), 0) or 0) > 0]),
                        ("ratio_std_le_0.05", [m for m in mbs if (f(m.get("ratio_std"), 0) or 0) <= 0.05]),
                        ("ratio_std_gt_0.05", [m for m in mbs if (f(m.get("ratio_std"), 0) or 0) > 0.05]),
                        ("approx_kl_le_0.02", [m for m in mbs if (f(m.get("approx_kl"), 0) or 0) <= 0.02]),
                        ("approx_kl_gt_0.02", [m for m in mbs if (f(m.get("approx_kl"), 0) or 0) > 0.02])):
        if not arrs: continue
        cs = conflict_stats(arrs)
        rel_rows.append({"subset": label, "n": len(arrs), "conflict_frac_valid": cs["conflict_frac_valid"],
                         "cos_mean": cs["cos_mean"], "cos_median": cs["cos_median"],
                         "type_III_frac_all": cs["type_III_frac_all"], "projection_trigger_ratio": cs["projection_trigger_ratio"],
                         "clip_fraction_mean": mean(vals(arrs, "clip_fraction")),
                         "approx_kl_mean": mean(vals(arrs, "approx_kl")),
                         "ratio_std_mean": mean(vals(arrs, "ratio_std")),
                         "active_clipped_branch_mean": mean(vals(arrs, "active_clipped_branch_fraction"))})
    write_csv("ppo_clip_kl_relations.csv", rel_rows)
    early_updates = [u for u in updates if bool(u.get("early_stopped_target_kl")) or int(u.get("ppo_epochs_done", 4) or 4) < 4]
    summary["early_stopped_updates"] = {"n_updates": len(early_updates), "n_total": len(updates),
                                        "episodes": [u.get("update_id") for u in early_updates][:20]}
    summary["ppo_clip_kl_relations"] = rel_rows

    # ---------------- decomposition sensitivity M1 vs M2 ----------------
    m1_cos = vals(mbs, "cos_SL"); m2_cos = vals(mbs, "cos_SL_m2")
    ds_rows = [{"metric": "cos_SL", "n": len(m1_cos), "mean": mean(m1_cos), "median": median(m1_cos),
                "negative_frac": sum(1 for x in m1_cos if x < 0) / len(m1_cos) if m1_cos else None},
               {"metric": "cos_SL_m2", "n": len(m2_cos), "mean": mean(m2_cos), "median": median(m2_cos),
                "negative_frac": sum(1 for x in m2_cos if x < 0) / len(m2_cos) if m2_cos else None},
               {"metric": "mean_abs_cos_M1_minus_M2", "n": len(m1_cos), "mean": mean([abs(a - b) for a, b in zip(m1_cos, m2_cos)]), "median": None, "negative_frac": None},
               {"metric": "norm_gS_M1_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "norm_gS")), "negative_frac": None},
               {"metric": "norm_gS_M2_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "norm_gS_m2")), "negative_frac": None},
               {"metric": "norm_gL_M1_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "norm_gL")), "negative_frac": None},
               {"metric": "norm_gL_M2_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "norm_gL_m2")), "negative_frac": None},
               {"metric": "R_grad_M1_median", "n": len(mbs), "mean": None, "median": median([wl / ws for ws, wl in zip(vals(mbs, "weighted_norm_gS"), vals(mbs, "weighted_norm_gL")) if ws and ws > 0]), "negative_frac": None},
               {"metric": "R_grad_M2_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "R_grad_m2")), "negative_frac": None},
               {"metric": "cancellation_M1_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "cancellation_ratio")), "negative_frac": None},
               {"metric": "cancellation_M2_median", "n": len(mbs), "mean": None, "median": median(vals(mbs, "cancellation_m2")), "negative_frac": None}]
    write_csv("decomposition_sensitivity.csv", ds_rows)
    summary["decomposition_sensitivity"] = ds_rows

    # ---------------- gradient/shadow reconstruction summaries ----------------
    gr_rows = []
    for label, key in (("grad_identity_err_m1", "grad_identity_err_m1"), ("grad_identity_rel_err_m1", "grad_identity_rel_err_m1"),
                       ("grad_identity_err_m2", "grad_identity_err_m2"), ("grad_identity_rel_err_m2", "grad_identity_rel_err_m2"),
                       ("grad_recon_total_err", "grad_recon_total_err"),
                       ("scalar_policy_identity_err_m1", "scalar_policy_identity_err_m1"),
                       ("scalar_policy_identity_err_m2", "scalar_policy_identity_err_m2"),
                       ("shadow_original_rel_err", "shadow_original_rel_err"),
                       ("shadow_original_max_abs_err", "shadow_original_max_abs_err"),
                       ("shadow_original_cos", "shadow_original_cos"),
                       ("projection_grad_change_norm", "projection_grad_change_norm")):
        gr_rows.append({"metric": label, **dist_summary(vals(mbs, key))})
    write_csv("gradient_reconstruction_summary.csv", gr_rows)
    update_level = []
    for u in updates:
        update_level.append({"update_id": u.get("update_id"), "episode_start": u.get("episode_start"),
                             "episode_end": u.get("episode_end"), "n_rows": u.get("n_rows"),
                             "n_minibatches": u.get("n_minibatches"), "ppo_epochs_done": u.get("ppo_epochs_done"),
                             "early_stopped_target_kl": bool(u.get("early_stopped_target_kl")),
                             "reward_row_identity_max_err": u.get("reward_row_identity_max_err"),
                             "adv_used_identity_max_err_m1": u.get("adv_used_identity_max_err_m1"),
                             "adv_used_identity_max_err_m2": u.get("adv_used_identity_max_err_m2"),
                             "grad_identity_max_err_m1": u.get("grad_identity_max_err_m1"),
                             "grad_identity_max_err_m2": u.get("grad_identity_max_err_m2"),
                             "grad_total_reconstruction_max_err": u.get("grad_total_reconstruction_max_err"),
                             "val_pointwise_identity_max_err": u.get("val_pointwise_identity_max_err"),
                             "clamp_fraction": u.get("clamp_fraction"),
                             "shadow_original_max_rel_err": u.get("shadow_original_max_rel_err"),
                             "shadow_errors": u.get("shadow_errors"),
                             "n_mb_skipped": u.get("n_mb_skipped")})
    write_csv("update_level_identity_checks.csv", update_level)
    summary["identity_max"] = {
        "reward_row": max([f(u.get("reward_row_identity_max_err"), 0) for u in updates] or [0]),
        "adv_used_m1": max([f(u.get("adv_used_identity_max_err_m1"), 0) for u in updates] or [0]),
        "adv_used_m2": max([f(u.get("adv_used_identity_max_err_m2"), 0) for u in updates] or [0]),
        "grad_m1": max([f(u.get("grad_identity_max_err_m1"), 0) for u in updates] or [0]),
        "grad_m2": max([f(u.get("grad_identity_max_err_m2"), 0) for u in updates] or [0]),
        "grad_total_recon": max([f(u.get("grad_total_reconstruction_max_err"), 0) for u in updates] or [0]),
        "val_pointwise": max([f(u.get("val_pointwise_identity_max_err"), 0) for u in updates] or [0]),
        "shadow_original_rel": max([f(u.get("shadow_original_max_rel_err"), 0) for u in updates] or [0]),
        "shadow_errors_any": any(bool(u.get("shadow_errors")) for u in updates),
        "clamp_fraction_max": max([f(u.get("clamp_fraction"), 0) for u in updates] or [0]),
        "mb_skipped_total": sum(int(u.get("n_mb_skipped", 0) or 0) for u in updates),
    }
    write_csv("shadow_optimizer_identity_summary.csv",
              [{"metric": k, "value": (json.dumps(v) if isinstance(v, bool) else v)} for k, v in summary["identity_max"].items()])

    # ---------------- raw compact per-minibatch stats (gzipped) ----------------
    out_p = DATA / "gradient_minibatch_stats.csv.gz"
    fields = ["update_id", "rollout_id", "global_env_step", "episode_start", "episode_end", "ppo_epoch", "minibatch_id",
              "learning_rate", "reward_mean", "success_fraction", "advantage_mean", "advantage_std", "approx_kl",
              "clip_fraction", "ratio_std", "policy_loss", "value_loss", "entropy", "norm_gS", "norm_gL", "norm_joint",
              "weighted_norm_gS", "weighted_norm_gL", "R_grad", "R_grad_unweighted", "R_grad_m2", "cos_SL", "angle_SL",
              "cos_SL_m2", "cancellation_ratio", "cancellation_m2", "conflict_cat", "strong_conflict_flag",
              "actual_update_type", "dot_success_actual_update", "dot_latency_actual_update", "dot_joint_actual_update",
              "norm_actual_parameter_update", "policy_critic_cos", "policy_entropy_cos", "success_critic_cos",
              "latency_critic_cos", "actor_grad_norm", "norm_value_grad", "norm_entropy_grad", "critic_actor_norm_ratio",
              "gradient_clip_triggered", "projection_triggered", "cos_SL_before_projection", "cos_SL_after_projection",
              "projected_gradient_norm", "projection_grad_change_ratio", "projected_success_improvement",
              "projected_latency_change", "projected_joint_change", "shadow_original_rel_err"]
    with gzip.open(out_p, "wt", encoding="utf-8", newline="") as gf:
        w = csv.DictWriter(gf, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for m in mbs:
            w.writerow({k: m.get(k) for k in fields})

    # ---------------- transitions / credit assignment ----------------
    from collections import defaultdict as dd
    groups = {"progress": dd(lambda: defaultdict(list)), "remaining": dd(lambda: defaultdict(list)),
              "success_failure": dd(lambda: defaultdict(list)), "task_length": dd(lambda: defaultdict(list))}
    n_trans = 0; trans_complete = 0
    rS_nonzero = 0; advS_nonzero = 0; advS_abs = []; rL_vals = []; advL_vals = []
    for p in sorted(TR_DIR.glob("update_*_transitions.csv.gz")):
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                n_trans += 1
                comp = str(row.get("chunk_complete", "")).lower() in ("true", "1", "1.0")
                if not comp:
                    continue
                trans_complete += 1
                rS = f(row.get("r_S"), 0.0); rL = f(row.get("r_L"), 0.0); aS = f(row.get("adv_S_raw_m1"), 0.0); aL = f(row.get("adv_L_raw_m1"), 0.0)
                succ = str(row.get("episode_success", "")).lower() in ("true", "1", "1.0")
                prog_bin = row.get("progress_bin") or "unknown"
                rem_bin = row.get("remaining_bin") or "unknown"
                rem = f(row.get("remaining_steps"), 0.0)
                clen = f(row.get("chunk_len"), 0.0)
                if rS != 0: rS_nonzero += 1
                if abs(aS) > 1e-12: advS_nonzero += 1
                advS_abs.append(abs(aS)); rL_vals.append(rL); advL_vals.append(abs(aL))
                vals_d = {"rS": rS, "rL": rL, "aS": aS, "aL": aL, "aS_abs": abs(aS), "aL_abs": abs(aL),
                          "progress": f(row.get("progress"), 0.0), "rem": rem, "clen": clen,
                          "lambda_rem": 0.99 ** max(0.0, rem or 0.0), "succ": 1.0 if succ else 0.0}
                for gname, gkey in (("progress", prog_bin), ("remaining", rem_bin),
                                    ("success_failure", "success" if succ else "failure")):
                    for k, v in vals_d.items():
                        groups[gname][gkey][k].append(v)
                if clen is not None:
                    if clen <= 50: lb = "<=50"
                    elif clen <= 100: lb = "51-100"
                    elif clen <= 160: lb = "101-160"
                    elif clen <= 250: lb = "161-250"
                    else: lb = ">250"
                    for k, v in vals_d.items():
                        groups["task_length"][lb][k].append(v)
    def agg_group(name, gname):
        rows = []
        for k, d in groups[name].items():
            n = len(d.get("aS_abs", []))
            rows.append({"group": k, "n_transitions": n,
                         "mean_rS": mean(d.get("rS", [])), "frac_rS_nonzero": (sum(1 for x in d.get("rS", []) if x != 0) / n if n else None),
                         "mean_rL": mean(d.get("rL", [])), "mean_abs_rL": mean([abs(x) for x in d.get("rL", [])]),
                         "mean_advS": mean(d.get("aS", [])), "mean_abs_advS": mean(d.get("aS_abs", [])),
                         "std_advS": std(d.get("aS", [])), "frac_advS_nonzero": (sum(1 for x in d.get("aS", []) if abs(x) > 1e-12) / n if n else None),
                         "mean_advL": mean(d.get("aL", [])), "mean_abs_advL": mean(d.get("aL_abs", [])),
                         "std_advL": std(d.get("aL", [])), "frac_advL_nonzero": (sum(1 for x in d.get("aL", []) if abs(x) > 1e-12) / n if n else None),
                         "mean_progress": mean(d.get("progress", [])), "mean_remaining_steps": mean(d.get("rem", [])),
                         "mean_lambda_pow_remaining": mean(d.get("lambda_rem", [])),
                         "success_fraction": mean(d.get("succ", []))})
        return rows
    prog_rows = agg_group("progress", "progress"); rem_rows = agg_group("remaining", "remaining")
    sf_rows = agg_group("success_failure", "success_failure"); tl_rows = agg_group("task_length", "task_length")
    write_csv("credit_assignment_by_progress.csv", prog_rows)
    write_csv("credit_assignment_by_remaining.csv", rem_rows)
    write_csv("credit_assignment_success_failure.csv", sf_rows)
    write_csv("credit_assignment_by_task_length.csv", tl_rows)
    ca_summary = [{"metric": "n_transitions_total", "value": n_trans},
                  {"metric": "n_transitions_complete", "value": trans_complete},
                  {"metric": "frac_rS_nonzero_complete", "value": rS_nonzero / trans_complete if trans_complete else None},
                  {"metric": "frac_advS_nonzero_complete", "value": advS_nonzero / trans_complete if trans_complete else None},
                  {"metric": "mean_abs_advS_complete", "value": mean(advS_abs)},
                  {"metric": "median_abs_advS_complete", "value": median(advS_abs)},
                  {"metric": "frac_abs_advS_le_1e-8", "value": sum(1 for x in advS_abs if x <= 1e-8) / len(advS_abs) if advS_abs else None},
                  {"metric": "mean_abs_advL_complete", "value": mean(advL_vals)},
                  {"metric": "median_abs_advL_complete", "value": median(advL_vals)},
                  {"metric": "mean_abs_advL_over_mean_abs_advS", "value": (mean(advL_vals) / mean(advS_abs)) if mean(advS_abs) else None},
                  {"metric": "mean_rL_complete", "value": mean(rL_vals)},
                  {"metric": "cancellation_median_all_mb", "value": median(vals(mbs, "cancellation_ratio"))}]
    write_csv("credit_assignment_summary.csv", ca_summary)
    summary["credit_assignment"] = {"summary": ca_summary, "by_progress": prog_rows, "by_remaining": rem_rows,
                                    "success_failure": sf_rows, "by_task_length": tl_rows,
                                    "definition": "complete chunks only; progress bins from transition log; theoretical GAE decay lambda^remaining with lambda=0.99"}

    # ---------------- reproduction consistency ----------------
    orig_rows = gd.read_jsonl(ORIG_HIST)
    hist_by_ep = {int(r.get("episode", -1)): r for r in history}
    orig_by_ep = {int(r.get("episode", -1)): r for r in orig_rows}
    rep_rows = []
    for ep in range(1, min(5000, max(len(history), 0)) + 1):
        nr = hist_by_ep.get(ep); orow = orig_by_ep.get(ep)
        if not nr or not orow: continue
        rew_n = f(nr.get("episode_reward")); rew_o = f(orow.get("episode_reward"))
        rep_rows.append({"episode": ep,
                         "new_reward": rew_n, "hist_reward": rew_o,
                         "reward_abs_diff": abs(rew_n - rew_o) if rew_n is not None and rew_o is not None else None,
                         "new_success": bool(nr.get("success")), "hist_success": bool(orow.get("success")),
                         "success_match": bool(nr.get("success")) == bool(orow.get("success")),
                         "task_id_new": nr.get("task_id"), "task_id_hist": orow.get("task_id"),
                         "task_match": nr.get("task_id") == orow.get("task_id"),
                         "new_latency_ms": f(nr.get("avg_single_step_latency_ms")), "hist_latency_ms": f(orow.get("avg_single_step_latency_ms")),
                         "latency_abs_diff": abs((f(nr.get("avg_single_step_latency_ms")) or 0) - (f(orow.get("avg_single_step_latency_ms")) or 0))})
    write_csv("reproduction_consistency.csv", rep_rows,
              ["episode", "new_reward", "hist_reward", "reward_abs_diff", "new_success", "hist_success", "success_match",
               "task_id_new", "task_id_hist", "task_match", "new_latency_ms", "hist_latency_ms", "latency_abs_diff"])
    def m100_curve(rows):
        out = []; q = []
        for r in rows:
            q.append(f(r.get("episode_reward"), 0.0))
            if len(q) > 100: q.pop(0)
            if int(r.get("episode", 0)) >= 100 and len(q) == 100:
                out.append(sum(q) / 100.0)
        return out
    old_order = [orig_by_ep[e] for e in sorted(orig_by_ep) if 1 <= e <= 5000]
    new_order = [hist_by_ep[e] for e in sorted(hist_by_ep) if 1 <= e <= 5000]
    def summaries(rows, upto):
        sub = [r for r in rows if int(r.get("episode", 0)) <= upto]
        if not sub: return {}
        succ = [r for r in sub if r.get("success")]
        return {"n": len(sub), "reward_mean": mean([f(r.get("episode_reward"), 0) for r in sub]),
                "sr_pct": 100.0 * len(succ) / len(sub),
                "success_lat_ms": mean([f(r.get("avg_single_step_latency_ms")) for r in succ if f(r.get("avg_single_step_latency_ms")) is not None])}
    rep_summary = []
    for upto in (1000, 2000, 3000, 4000, 5000):
        sub = [r for r in rep_rows if r["episode"] <= upto]
        rep_summary.append({"upto_episode": upto, "n_compared": len(sub),
                            "n_task_match": sum(1 for r in sub if r["task_match"]),
                            "n_success_match": sum(1 for r in sub if r["success_match"]),
                            "max_reward_abs_diff": max([r["reward_abs_diff"] for r in sub if r["reward_abs_diff"] is not None] or [0]),
                            "mean_reward_abs_diff": mean([r["reward_abs_diff"] for r in sub if r["reward_abs_diff"] is not None]),
                            "max_latency_abs_diff": max([r["latency_abs_diff"] for r in sub if r["latency_abs_diff"] is not None] or [0]),
                            "new_metrics": summaries(new_order, upto), "hist_metrics": summaries(old_order, upto)})
    write_csv("reproduction_summary.csv", rep_summary)
    m100_new = m100_curve(new_order); m100_old = m100_curve(old_order)
    summary["reproduction"] = {"summary": rep_summary,
                               "m100_diff_max_abs": max([abs(a - b) for a, b in zip(m100_new, m100_old)] or [0]) if len(m100_new) == len(m100_old) else None,
                               "n_m100_compared": min(len(m100_new), len(m100_old)),
                               "source_hist": str(ORIG_HIST)}

    # ---------------- gradient logs manifest ----------------
    man = []
    for u in updates:
        uid = u.get("update_id"); trans = TR_DIR / f"update_{int(uid):04d}_transitions.csv.gz"
        upd = UPD_DIR / f"update_{int(uid):04d}.json"
        man.append({"update_id": uid, "update_json": str(upd), "update_json_bytes": upd.stat().st_size if upd.exists() else None,
                    "transitions_csv_gz": str(trans), "transitions_bytes": trans.stat().st_size if trans.exists() else None,
                    "episode_start": u.get("episode_start"), "episode_end": u.get("episode_end"),
                    "n_rows": u.get("n_rows"), "n_minibatches": u.get("n_minibatches"),
                    "ppo_epochs_done": u.get("ppo_epochs_done")})
    write_csv("gradient_logs_manifest.csv", man)

    gd.write_json_atomic(DATA / "analysis_summary.json", summary)
    gd.write_json_atomic(DATA / "analysis_done.json",
                         {"ok": True, "time": gd.now_bjt(), "n_updates": len(updates),
                          "n_minibatches": len(mbs), "n_history_rows": len(history),
                          "n_transitions": n_trans})
    print(json.dumps({"ok": True, "time": gd.now_bjt(), "updates": len(updates), "minibatches": len(mbs),
                      "history": len(history), "transitions": n_trans,
                      "overall_conflict_valid": overall.get("conflict_frac_valid"),
                      "overall_conflict_all": overall.get("conflict_frac_all"),
                      "type_III_frac_all": overall.get("type_III_frac_all"),
                      "projection_trigger_ratio": overall.get("projection_trigger_ratio")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
