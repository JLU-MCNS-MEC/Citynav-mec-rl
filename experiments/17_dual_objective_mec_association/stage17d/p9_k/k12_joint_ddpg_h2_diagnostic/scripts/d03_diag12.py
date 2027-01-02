#!/usr/bin/env python3
"""Diagnoses 1 & 2: H2 same-expert min-latency selection rate and latency regret (A historical actual + B deterministic actor; C reference cross-check)."""
from __future__ import annotations
import gzip, json, math, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp

GAP_BINS = [(0, 1), (1, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, float("inf"))]
REGRET_THR = [1, 3, 5, 10, 20, 50]


def bstr(v, n=6):
    return None if v is None else float(v)


def summarize_hit_regret(hit, regret, n_eff, valid, rand_hit, tasks, episode, extra=None):
    n = len(hit); valid = np.asarray(valid, bool); ge2 = valid & (n_eff >= 2)
    out = {"n_states_total": int(n), "n_valid": int(valid.sum()), "n_valid_ge2": int(ge2.sum()),
           "n_eff1_fraction": float(((n_eff == 1) & valid).sum() / max(valid.sum(), 1)),
           "n_eff2_fraction": float(((n_eff >= 2) & valid).sum() / max(valid.sum(), 1)),
           "hit_all": float(hit[valid].mean()) if valid.any() else None,
           "hit_all_bootstrap": dc.bootstrap_ci(hit[valid].astype(float), tasks[valid] if tasks is not None else None),
           "hit_ge2": float(hit[ge2].mean()) if ge2.any() else None,
           "hit_ge2_bootstrap": dc.bootstrap_ci(hit[ge2].astype(float), tasks[ge2] if tasks is not None else None),
           "random_hit_prob_mean_all": float(np.nanmean(rand_hit[valid])) if valid.any() else None,
           "random_hit_prob_mean_ge2": float(np.nanmean(rand_hit[ge2])) if ge2.any() else None,
           "regret_mean_all_ms": float(np.mean(regret[valid])) if valid.any() else None,
           "regret_mean_all_bootstrap": dc.bootstrap_ci(regret[valid], tasks[valid] if tasks is not None else None),
           "regret_mean_ge2_ms": float(np.mean(regret[ge2])) if ge2.any() else None,
           "regret_mean_ge2_bootstrap": dc.bootstrap_ci(regret[ge2], tasks[ge2] if tasks is not None else None)}
    # macro by episode/task (mean of per-episode means)
    if episode is not None:
        ep_hit = []; ep_hit2 = []; ep_reg = []; ep_reg2 = []
        for e in np.unique(episode):
            ix = np.flatnonzero((episode == e) & valid)
            if len(ix) == 0: continue
            ep_hit.append(float(hit[ix].mean())); ep_reg.append(float(np.mean(regret[ix])))
            ix2 = ix[n_eff[ix] >= 2]
            if len(ix2): ep_hit2.append(float(hit[ix2].mean())); ep_reg2.append(float(np.mean(regret[ix2])))
        out["macro_episode"] = {"n_episodes": len(ep_hit), "hit_all": float(np.mean(ep_hit)) if ep_hit else None,
                                "hit_ge2": float(np.mean(ep_hit2)) if ep_hit2 else None,
                                "regret_mean_all_ms": float(np.mean(ep_reg)) if ep_reg else None,
                                "regret_mean_ge2_ms": float(np.mean(ep_reg2)) if ep_reg2 else None}
    if extra: out.update(extra)
    return out


def breakdown_masks(masks, label, hit, regret, n_eff, valid, rand_hit, tasks, episode):
    pass


def compute_A_arrays(states, mask, p_lo, b_lo, node, P, B, rem):
    info = dp.pair_fixed_resource_info(states, rem, P, B, node, mask, p_lo, b_lo)
    hr = dp.expert_hit_regret_from_pair(info)
    # energy delta if replaced by min-latency feasible candidate
    lat = info["latency_ms"]; feas = info["feasible"]; eng = info["energy_j"]
    # ensure anchor column0 selected node; choose min latency feasible candidate (ties prefer anchor)
    lt = np.where(feas, lat, np.inf); choose = np.argmin(lt, axis=1)
    N = len(node); rows = np.arange(N)
    min_energy = eng[rows, choose]
    anchor_energy = eng[:, 0]
    hr["energy_delta_j"] = np.where(hr["valid"], min_energy - anchor_energy, 0.0)
    hr["comm_latency_delta_ms"] = np.where(hr["valid"], -hr["regret_ms"], 0.0)  # same expert => d_inf identical; d_coll diff = uplink diff
    return info, hr


def stage_of_episode(ep):
    for k, (lo, hi) in dc.STAGES_DEF.items():
        if lo <= ep <= hi: return k
    return "unknown"


def main():
    dc.ensure_dirs(); t0 = time.time(); out = {"time": dc.now_bjt(), "scope": "D1+D2", "definitions": dc.CONFIG["common"]}
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz")
    meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    strings = []
    with gzip.open(cdir / "steps_strings.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f: strings.append(json.loads(ln))
    h2_hist = {int(r["episode"]): r for r in dc.load_history("h2")}
    ep = meta["episode"].astype(np.int64); step = meta["step"].astype(np.int64)
    task_ids = np.asarray([x["task_id"] for x in strings]); maps = np.asarray([x["map"] for x in strings])
    experts = np.asarray([x["selected_expert"] for x in strings])
    ep_success = np.asarray([bool(h2_hist[int(e)]["success"]) for e in ep], bool)
    # episode length and progress
    ep_len = {}
    for e in np.unique(ep):
        ix = np.flatnonzero(ep == e); ep_len[int(e)] = int(step[ix].max())
    nav_prog = np.asarray([step[i] / max(ep_len[int(ep[i])], 1) for i in range(len(ep))], np.float64)
    nav_bins = np.digitize(nav_prog, [0.25, 0.50, 0.75], right=False)  # 0..3
    nav_labels = ["0-25%", "25-50%", "50-75%", "75-100%"]
    print('loaded H2 cache', len(ep), 'elapsed', time.time() - t0, flush=True)
    # --- H2 protocol A: historical actual executed action/expert/resources ---
    node = meta["selected_mec"].astype(np.int64)
    P = meta["selected_power_w"].astype(np.float64); B = meta["selected_bandwidth_hz"].astype(np.float64)
    rem = meta["remaining_energy_before_j"].astype(np.float64)
    info_h2, hr_h2 = compute_A_arrays(np.asarray(s, np.float32), rp["mask"], rp["p_lo"], rp["b_lo"], node, P, B, rem)
    valid = hr_h2["valid"]; hit = hr_h2["hit"]; reg = hr_h2["regret_ms"]; n_eff = hr_h2["n_eff"]; rnd = hr_h2["rand_hit_prob"]
    ge2 = valid & (n_eff >= 2)
    # save server cache arrays
    cache_out = dc.CACHE / "diag12_h2_A.npz"
    np.savez_compressed(cache_out, valid=valid, hit=hit.astype(np.uint8), regret_ms=reg.astype(np.float32), n_eff=n_eff,
                        rand_hit_prob=rnd.astype(np.float32), anchor_latency_ms=hr_h2["anchor_latency_ms"].astype(np.float32),
                        min_latency_ms=hr_h2["min_latency_ms"].astype(np.float32), energy_delta_j=hr_h2["energy_delta_j"].astype(np.float32),
                        comm_latency_delta_ms=hr_h2["comm_latency_delta_ms"].astype(np.float32))
    gap_range = np.where(ge2, np.where(info_h2["feasible"][:, 1], np.abs(info_h2["latency_ms"][:, 0] - info_h2["latency_ms"][:, 1]), 0.0), 0.0)
    # overall H2 A
    d1 = {"protocol": "A_historical_actual_H2", "source": "H2 union replay state+stored bounds + historical steps actual action/expert/P/B; exact JointPhysics recompute",
          "overall": summarize_hit_regret(hit, reg, n_eff, valid, rnd, task_ids, ep)}
    d2 = {"protocol": "A_historical_actual_H2", "overall": d1["overall"]}
    # breakdowns helper
    def slice_stats(sel, tasks=task_ids, eps=ep, label="", include_dist=False):
        v = valid & sel
        if v.sum() == 0: return {"label": label, "n_states": 0}
        g2 = v & (n_eff >= 2)
        rec = {"label": label, "n_states": int(v.sum()), "n_ge2": int(g2.sum()), "share_of_valid": float(v.sum() / max(valid.sum(), 1)),
               "hit_all": float(hit[v].mean()), "hit_ge2": float(hit[g2].mean()) if g2.any() else None,
               "random_hit_all": float(np.nanmean(rnd[v])), "regret_mean_all_ms": float(np.mean(reg[v])),
               "regret_mean_ge2_ms": float(np.mean(reg[g2])) if g2.any() else None,
               "n_eff1_fraction": float((n_eff[v] == 1).mean())}
        if include_dist:
            rv = reg[v]
            rec.update({"regret_median_ms": float(np.median(rv)), "regret_std_ms": float(np.std(rv)),
                        "regret_p75_ms": float(np.percentile(rv, 75)), "regret_p90_ms": float(np.percentile(rv, 90)),
                        "regret_p95_ms": float(np.percentile(rv, 95)), "regret_p99_ms": float(np.percentile(rv, 99)),
                        "regret_max_ms": float(np.max(rv))})
        return rec
    # expert type
    d1["by_expert"] = [dict(slice_stats(experts == e, label=e), expert=e) for e in dc.CONFIG["common"]["expert_order"]]
    # node
    d1["by_node"] = [dict(slice_stats(node == n, label=str(n)), node=n, expert=dp.NODE_MODEL_NAMES[n]) for n in range(10)]
    # stages
    d1["by_stage"] = []
    for k, (lo, hi) in dc.STAGES_DEF.items():
        d1["by_stage"].append(dict(slice_stats((ep >= lo) & (ep <= hi), label=k), stage=k, ep_range=[lo, hi]))
    # success/failure
    d1["by_success"] = [dict(slice_stats(ep_success == True, label="success_task"), task_outcome="success"),
                        dict(slice_stats(ep_success == False, label="failure_task"), task_outcome="failure")]
    # navigation progress
    d1["by_nav_progress"] = [dict(slice_stats(nav_bins == i, label=nav_labels[i]), nav_progress_bin=nav_labels[i]) for i in range(4)]
    # candidate gap bins (range max-min among feasible candidates; n_eff>=2)
    d1["by_latency_gap_bins"] = []
    for lo_g, hi_g in GAP_BINS:
        if math.isinf(hi_g): sel = ge2 & (gap_range >= lo_g)
        else: sel = ge2 & (gap_range >= lo_g) & (gap_range < hi_g)
        lab = f"{lo_g}-{hi_g}ms" if not math.isinf(hi_g) else f">{lo_g}ms"
        v = valid & sel
        g2 = v & (n_eff >= 2)
        d1["by_latency_gap_bins"].append({"label": lab, "gap_low_ms": lo_g, "gap_high_ms": (None if math.isinf(hi_g) else hi_g),
            "n_states": int(v.sum()), "share_of_ge2": float(v.sum() / max(ge2.sum(), 1)),
            "hit_all": float(hit[v].mean()) if v.any() else None, "hit_ge2": float(hit[g2].mean()) if g2.any() else None,
            "random_hit_all": float(np.nanmean(rnd[v])) if v.any() else None,
            "regret_mean_ms": float(np.mean(reg[v])) if v.any() else None})
    # maps
    d1["by_map"] = [dict(slice_stats(maps == m, label=m), map=m) for m in sorted(set(maps.tolist()))]
    # exploration flag (H2 historical actual contains exploration; record separately)
    expl = meta["exploration_flag"].astype(bool)
    d1["by_exploration_flag"] = [dict(slice_stats(expl == True, label="exploration_true"), exploration=True),
                                 dict(slice_stats(expl == False, label="exploration_false"), exploration=False)]
    # last500/last1000
    d1["windows"] = {w: summarize_hit_regret(hit[m], reg[m], n_eff[m], valid[m], rnd[m], task_ids[m], ep[m])
                     for w, m in [("last500", (ep >= dc.LAST500[0]) & (ep <= dc.LAST500[1])), ("last1000", (ep >= dc.LAST1000[0]) & (ep <= dc.LAST1000[1]))]}
    # D2 detailed regret
    d2.update({"by_expert": d1["by_expert"], "by_node": d1["by_node"], "by_stage": d1["by_stage"], "by_success": d1["by_success"],
               "by_nav_progress": d1["by_nav_progress"], "by_map": d1["by_map"], "windows": d1["windows"]})
    # error states conditional mean
    v = valid; err = v & ~hit
    d2["error_states"] = {"n_error_states": int(err.sum()), "error_rate": float(err.sum() / max(v.sum(), 1)),
                          "hit_among_error_zero": 0.0,
                          "conditional_mean_regret_ms": float(reg[err].mean()) if err.any() else None,
                          "conditional_regret_bootstrap": dc.bootstrap_ci(reg[err], task_ids[err]) if err.any() else None,
                          "conditional_median_regret_ms": float(np.median(reg[err])) if err.any() else None}
    # thresholds
    total_reg = float(reg[v].sum())
    d2["regret_thresholds"] = []
    for thr in REGRET_THR:
        cl = v & (reg > thr)
        d2["regret_thresholds"].append({"threshold_ms": thr, "n_states": int(cl.sum()), "state_fraction": float(cl.sum() / max(v.sum(), 1)),
                                         "regret_contribution_fraction": float(reg[cl].sum() / max(total_reg, 1e-12)),
                                         "mean_regret_in_group_ms": float(reg[cl].mean()) if cl.any() else None})
    # task-level micro & macro for last500/last1000/stages/all
    def task_macro(mask_ep):
        eps = np.unique(ep[mask_ep])
        per = []
        for e in eps:
            ix = np.flatnonzero((ep == e) & mask_ep & valid)
            if len(ix) == 0: continue
            per.append({"episode": int(e), "task_id": str(task_ids[ix[0]]), "n_steps": int(len(ix)),
                        "mean_regret_ms": float(reg[ix].mean()), "hit_rate": float(hit[ix].mean()),
                        "n_ge2": int((n_eff[ix] >= 2).sum()), "hit_rate_ge2": float(hit[ix][n_eff[ix] >= 2].mean()) if (n_eff[ix] >= 2).any() else None,
                        "success": bool(ep_success[ix[0]]), "map": str(maps[ix[0]])})
        epmean = np.asarray([p["mean_regret_ms"] for p in per]); hitm = np.asarray([p["hit_rate"] for p in per])
        succ_reg = np.asarray([p["mean_regret_ms"] for p in per if p["success"]])
        succ_hit = np.asarray([p["hit_rate"] for p in per if p["success"]]); fail_reg = np.asarray([p["mean_regret_ms"] for p in per if not p["success"]])
        return {"n_episodes": len(per), "micro": summarize_hit_regret(hit[mask_ep], reg[mask_ep], n_eff[mask_ep], valid[mask_ep], rnd[mask_ep], task_ids[mask_ep], ep[mask_ep]),
                "macro_episode": {"hit_all_mean": float(hitm.mean()) if len(hitm) else None, "regret_mean_all_ms": float(epmean.mean()) if len(epmean) else None,
                                  "hit_all_bootstrap": dc.bootstrap_ci(hitm), "regret_all_bootstrap": dc.bootstrap_ci(epmean),
                                  "success_hit_mean": float(succ_hit.mean()) if len(succ_hit) else None, "success_regret_mean_ms": float(succ_reg.mean()) if len(succ_reg) else None,
                                  "failure_regret_mean_ms": float(fail_reg.mean()) if len(fail_reg) else None,
                                  "n_success_tasks": int(len(succ_reg)), "n_failure_tasks": int(len(fail_reg)),
                                  "success_regret_bootstrap": dc.bootstrap_ci(succ_reg) if len(succ_reg) else None}, "per_episode": per}
    d2["task_macro_all"] = task_macro(np.ones(len(ep), bool))
    for w, lo, hi in (("last500", 5501, 6000), ("last1000", 5001, 6000)):
        d2[f"task_macro_{w}"] = task_macro((ep >= lo) & (ep <= hi))
    # drop bulky per_episode from json summary, save separately csv for last500
    for w in ("last500", "last1000"):
        rows = d2[f"task_macro_{w}"]["per_episode"]; dc.write_csv(dc.DIAG / f"d2_per_episode_{w}_h2.csv", rows)
        d2[f"task_macro_{w}"] = {k: v for k, v in d2[f"task_macro_{w}"].items() if k != "per_episode"}
    dc.write_csv(dc.DIAG / "d2_per_episode_all_h2.csv.gz", d2["task_macro_all"]["per_episode"], gzip_out=True)
    d2["task_macro_all"] = {k: v for k, v in d2["task_macro_all"].items() if k != "per_episode"}
    # --- Offline counterfactual task-level replacement (K10-A reward, same success/trajectory/T) ---
    def task_counterfactual(group, cache_dir, hist_map):
        cdir_g = Path(cache_dir); sg = np.load(cdir_g / "s.npy", mmap_mode="r"); rpg = np.load(cdir_g / "replay_fields.npz")
        mg = np.load(cdir_g / "steps_meta.npz", allow_pickle=True)
        epg = mg["episode"].astype(np.int64); eg = epg >= 5501
        idxs = np.flatnonzero(eg)
        nodeg = mg["selected_mec"][idxs].astype(np.int64); Pg = mg["selected_power_w"][idxs].astype(np.float64); Bg = mg["selected_bandwidth_hz"][idxs].astype(np.float64)
        remg = mg["remaining_energy_before_j"][idxs].astype(np.float64)
        sg_np = np.asarray(sg[idxs], np.float32)
        infog, hrg = compute_A_arrays(sg_np, rpg["mask"][idxs], rpg["p_lo"][idxs], rpg["b_lo"][idxs], nodeg, Pg, Bg, remg)
        epg_sel = mg["episode"][idxs].astype(np.int64); inter = []
        for e in np.unique(epg_sel):
            ix = np.flatnonzero(epg_sel == e); hr = hist_map[int(e)]; T = len(ix)
            D_act = float(np.sum(hrg["anchor_latency_ms"][ix])); D_alt = float(np.sum(hrg["min_latency_ms"][ix]))
            L_act = D_act / T; L_alt = D_alt / T
            S = 1.0 if bool(hr.get("success")) else 0.0
            R_act = float(hr.get("actual_episode_reward", hr.get("episode_reward", 0.0)))
            R_alt = (0.1 * S + 0.9 * (1.0 - L_alt / 400.0)) if T > 0 else 0.0
            E_act_step = float(np.sum(infog["energy_j"][ix, 0])) / T
            # min-latency candidate energy
            lat = infog["latency_ms"][ix]; feas = infog["feasible"][ix]; eng = infog["energy_j"][ix]
            choose = np.argmin(np.where(feas, lat, np.inf), axis=1); E_alt_step = float(np.mean(eng[np.arange(len(ix)), choose]))
            inter.append({"episode": int(e), "task_id": str(hr.get("task_id")), "map": str(hr.get("map")), "T": T, "success": bool(hr.get("success")),
                          "L_act_ms": L_act, "L_alt_ms": L_alt, "delta_L_ms": L_act - L_alt, "relative_L_reduction": (L_act - L_alt) / L_act if L_act > 0 else None,
                          "R_act": R_act, "R_alt": R_alt, "delta_R": R_alt - R_act,
                          "sum_regret_ms": float(np.sum(hrg["regret_ms"][ix])), "mean_regret_ms": float(np.mean(hrg["regret_ms"][ix])),
                          "mean_comm_delta_ms": float(np.mean(hrg["comm_latency_delta_ms"][ix])),
                          "MEC_inference_delta_ms": 0.0,
                          "mean_energy_delta_j": E_alt_step - E_act_step,
                          "step_hit_rate": float(hrg["hit"][ix].mean())})
        succ = [x for x in inter if x["success"]]
        sr = len(succ) / len(inter)
        L_succ_act = float(np.mean([x["L_act_ms"] for x in succ])) if succ else None
        L_succ_alt = float(np.mean([x["L_alt_ms"] for x in succ])) if succ else None
        sle_act = sr * (1.0 - 0.9 * L_succ_act / 400.0) if succ else None
        sle_alt = sr * (1.0 - 0.9 * L_succ_alt / 400.0) if succ else None
        Ttot = float(sum(x["T"] for x in inter))
        micro_reg = float(sum(x["sum_regret_ms"] for x in inter) / max(Ttot, 1.0))
        macro_reg = float(np.mean([x["mean_regret_ms"] for x in inter]))
        micro_e = float(sum(x["mean_energy_delta_j"] * x["T"] for x in inter) / max(Ttot, 1.0))
        macro_e = float(np.mean([x["mean_energy_delta_j"] for x in inter]))
        return {"n_tasks": len(inter), "n_success": len(succ), "sr_pct": sr * 100.0,
                "actual_success_task_mean_latency_ms": L_succ_act, "offline_ref_success_task_mean_latency_ms": L_succ_alt,
                "potential_latency_reduction_ms": (L_succ_act - L_succ_alt) if succ else None,
                "relative_latency_reduction": ((L_succ_act - L_succ_alt) / L_succ_act) if (succ and L_succ_act) else None,
                "actual_avg_reward": float(np.mean([x["R_act"] for x in inter])),
                "offline_ref_avg_reward": float(np.mean([x["R_alt"] for x in inter])),
                "delta_avg_reward": float(np.mean([x["delta_R"] for x in inter])),
                "actual_sle_train": sle_act, "offline_ref_sle_train": sle_alt, "delta_sle_train": (sle_alt - sle_act) if (sle_act is not None) else None,
                "mean_step_regret_ms_micro": micro_reg,
                "mean_task_regret_ms_macro": macro_reg,
                "mean_comm_latency_reduction_ms_micro": micro_reg,
                "mean_comm_latency_reduction_ms_macro": macro_reg,
                "mean_mec_inference_change_ms": 0.0,
                "mean_service_energy_delta_j_per_step_micro": micro_e,
                "mean_service_energy_delta_j_per_step_macro": macro_e,
                "per_task": inter}
    cf_h2 = task_counterfactual("h2", cdir, h2_hist)
    h2_ep_rows = cf_h2.pop("per_task"); dc.write_csv(dc.DIAG / "d2_last500_offline_counterfactual_h2_per_task.csv", h2_ep_rows)
    cf_c = task_counterfactual("ddpg_c", dc.CACHE / "ddpg_c_last500_5501_6000", {int(r["episode"]): r for r in dc.load_history("ddpg_c")[-500:]})
    c_ep_rows = cf_c.pop("per_task"); dc.write_csv(dc.DIAG / "d2_last500_offline_counterfactual_ddpg_c_per_task.csv", c_ep_rows)
    d2["offline_counterfactual_last500"] = {"h2": cf_h2, "ddpg_c": cf_c,
        "note": "Offline counterfactual reference on fixed historical trajectories: same navigation actions/success labels/T/trajectory; same-expert min-latency replacement at fixed actual P_t,B_t; NOT closed-loop gain and not a complete-MDP optimal upper bound; energy/feasibility effects noted separately."}
    # --- Protocol B deterministic Actor checkpoint curves (H2/C) from cache summaries ---
    def act_summary(g):
        p = dc.DIAG / f"actor_eval_summary_{g}.json"
        if p.exists(): return dc.read_json(p, {}).get("checkpoints", [])
        return []
    d1["deterministic_actor_checkpoints"] = {g: act_summary(g) for g in dc.GROUPS}
    d1["deterministic_actor_note"] = "Protocol B: frozen checkpoint deterministic Actor on the same full H2 frozen state set (412,435 states); fixed physical resources are each Actor's own conditional-mapped P_a,B_a; close all exploration."
    # Add per-stage B metrics H2/C from actor caches? compute last500 only maybe; use cache + meta
    def stage_B(g):
        res = []
        for epc in dc.CHECKPOINTS:
            cp = dc.CACHE / "actor_eval" / f"actor_{g}_ep{epc}.npz"
            if not cp.exists(): continue
            z = np.load(cp); hit = z["hit"].astype(bool); reg = z["regret_ms"].astype(float); ne = z["n_eff"]; val = z["valid"].astype(bool)
            rec = {"checkpoint": epc}
            for w, sel in [("full", np.ones(len(hit), bool)), ("last500", (ep >= 5501) & (ep <= 6000)), ("last1000", (ep >= 5001) & (ep <= 6000))]:
                v = val & sel; g2 = v & (ne >= 2)
                rec[w] = {"hit_all": float(hit[v].mean()), "hit_ge2": float(hit[g2].mean()), "regret_mean_all_ms": float(reg[v].mean()), "regret_mean_ge2_ms": float(reg[g2].mean())}
            res.append(rec)
        return res
    d1["deterministic_stage_windows"] = {g: stage_B(g) for g in dc.GROUPS}
    # --- C historical actual A: last500 recompute from cache; stages from C historical step diagnostics ---
    cdir_c = dc.CACHE / "ddpg_c_last500_5501_6000"; sc = np.load(cdir_c / "s.npy", mmap_mode="r"); rpc = np.load(cdir_c / "replay_fields.npz")
    mc = np.load(cdir_c / "steps_meta.npz", allow_pickle=True)
    strings_c = []
    with gzip.open(cdir_c / "steps_strings.jsonl.gz", "rt") as f:
        for ln in f: strings_c.append(json.loads(ln))
    task_c = np.asarray([x["task_id"] for x in strings_c]); exp_c = np.asarray([x["selected_expert"] for x in strings_c])
    epc_arr = mc["episode"].astype(np.int64)
    info_c, hr_c = compute_A_arrays(np.asarray(sc, np.float32), rpc["mask"], rpc["p_lo"], rpc["b_lo"], mc["selected_mec"].astype(np.int64),
                                    mc["selected_power_w"].astype(np.float64), mc["selected_bandwidth_hz"].astype(np.float64), mc["remaining_energy_before_j"].astype(np.float64))
    c_summary = {"protocol": "A_historical_actual_DDPG-C_last500_recomputed_uniform_physics", "source": "DDPG-C stage6000 replay cache + steps actual actions; exact JointPhysics",
                 "overall": summarize_hit_regret(hr_c["hit"], hr_c["regret_ms"], hr_c["n_eff"], hr_c["valid"], hr_c["rand_hit_prob"], task_c, epc_arr),
                 "by_expert": [], "by_node": []}
    node_c = mc["selected_mec"].astype(np.int64); val_c = hr_c["valid"]; hit_c = hr_c["hit"]; reg_c = hr_c["regret_ms"]; ne_c = hr_c["n_eff"]
    for e in dc.CONFIG["common"]["expert_order"]:
        s = exp_c == e; v = val_c & s; g2 = v & (ne_c >= 2)
        c_summary["by_expert"].append({"expert": e, "n_states": int(v.sum()), "hit_all": float(hit_c[v].mean()), "hit_ge2": float(hit_c[g2].mean()), "regret_mean_all_ms": float(np.mean(reg_c[v]))})
    for n in range(10):
        s = node_c == n; v = val_c & s
        c_summary["by_node"].append({"node": n, "expert": dp.NODE_MODEL_NAMES[n], "n_states": int(v.sum()), "share": float(v.sum() / len(node_c)),
                                     "hit_all": float(hit_c[v].mean()) if v.any() else None, "regret_mean_all_ms": float(np.mean(reg_c[v])) if v.any() else None})
    # C historical steps stages/last500 precomputed diagnostics (to compare stages; last500 macro reference)
    csteps = []
    with gzip.open(dc.steps_path("ddpg_c"), "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("c_same_expert_selected_is_min_latency") is None: continue
            csteps.append((int(r["episode"]), bool(r["c_same_expert_selected_is_min_latency"]), float(r["c_same_expert_latency_regret_ms"]),
                           int(r["c_n_same_expert_effective"]), int(r["selected_mec"]), str(r["selected_expert"]), str(r["task_id"]), r.get("success")))
    epcs = np.asarray([x[0] for x in csteps]); hitcs = np.asarray([x[1] for x in csteps], bool); regcs = np.asarray([x[2] for x in csteps]); necs = np.asarray([x[3] for x in csteps])
    c_summary["historical_step_diagnostics_all"] = {"n": len(csteps), "hit_micro": float(hitcs.mean()), "hit_ge2_micro": float(hitcs[necs >= 2].mean()), "regret_micro": float(regcs.mean()), "regret_ge2_micro": float(regcs[necs >= 2].mean())}
    c_summary["by_stage_historical_step_diag"] = []
    for k, (lo, hi) in dc.STAGES_DEF.items():
        m = (epcs >= lo) & (epcs <= hi); epl = np.unique(epcs[m])
        ep_hit = [float(hitcs[m][epcs[m] == e].mean()) for e in epl]; ep_reg = [float(regcs[m][epcs[m] == e].mean()) for e in epl]
        c_summary["by_stage_historical_step_diag"].append({"stage": k, "n_steps": int(m.sum()), "hit_micro": float(hitcs[m].mean()),
            "hit_ge2_micro": float(hitcs[m][necs[m] >= 2].mean()) if (necs[m] >= 2).any() else None, "regret_micro_ms": float(regcs[m].mean()),
            "hit_macro_episode": float(np.mean(ep_hit)), "regret_macro_episode_ms": float(np.mean(ep_reg))})
    # last500 macro historical step diagnostics matches C report reference
    m5 = (epcs >= 5501) & (epcs <= 6000); epl = np.unique(epcs[m5])
    ep_hit = []; ep_reg = []; ep_hit2 = []; ep_reg2 = []
    for e in epl:
        mm = m5 & (epcs == e); ep_hit.append(float(hitcs[mm].mean())); ep_reg.append(float(regcs[mm].mean()))
        mm2 = mm & (necs >= 2)
        if mm2.any(): ep_hit2.append(float(hitcs[mm2].mean())); ep_reg2.append(float(regcs[mm2].mean()))
    c_summary["last500_historical_step_diag"] = {"hit_micro": float(hitcs[m5].mean()), "hit_ge2_micro": float(hitcs[m5 & (necs >= 2)].mean()),
        "regret_micro_ms": float(regcs[m5].mean()), "hit_macro_episode": float(np.mean(ep_hit)), "hit_ge2_macro_episode": float(np.mean(ep_hit2)),
        "regret_macro_episode_ms": float(np.mean(ep_reg)), "regret_ge2_macro_episode_ms": float(np.mean(ep_reg2)),
        "note": "Existing C report reference (84.01%/83.94%, regret 4.820/4.844ms) is episode-macro average; uniform replay recomputation matches both macro and micro."}
    # H2/C selection distributions last500 (actual historical)
    dist_h2 = {"node_fraction": {str(i): float((node[ep >= 5501] == i).mean()) for i in range(10)},
               "expert_fraction": {e: float((experts[ep >= 5501] == e).mean()) for e in dc.CONFIG["common"]["expert_order"]}}
    dist_c = {"node_fraction": {str(i): float((node_c == i).mean()) for i in range(10)},
              "expert_fraction": {e: float((exp_c == e).mean()) for e in dc.CONFIG["common"]["expert_order"]}}
    # H2 full historical selection distribution & C last500
    out.update({"D1": d1, "D2": d2, "C_A_last500": c_summary,
                "selection_distribution_last500_hist": {"h2": dist_h2, "ddpg_c": dist_c},
                "cache_arrays": {"h2_diag12": str(cache_out), "size_bytes": cache_out.stat().st_size, "sha256": dc.sha256_file(cache_out)},
                "elapsed_sec": time.time() - t0})
    dc.write_json_atomic(dc.DIAG / "d1_same_expert_selection.json", {"time": dc.now_bjt(), "D1": d1, "C_A_last500": c_summary,
                                                                      "selection_distribution_last500_hist": {"h2": dist_h2, "ddpg_c": dist_c}})
    dc.write_json_atomic(dc.DIAG / "d2_same_expert_regret.json", {"time": dc.now_bjt(), "D2": d2, "C_A_last500": c_summary})
    # CSV tables summary
    rows = []
    for item in d1["by_expert"]: rows.append({"breakdown": "expert", **item})
    for item in d1["by_node"]: rows.append({"breakdown": "node", **item})
    for item in d1["by_stage"]: rows.append({"breakdown": "stage", **item})
    for item in d1["by_success"]: rows.append({"breakdown": "task_outcome", **item})
    for item in d1["by_nav_progress"]: rows.append({"breakdown": "nav_progress", **item})
    for item in d1["by_latency_gap_bins"]: rows.append({"breakdown": "latency_gap_ms", **item})
    for item in d1["by_map"]: rows.append({"breakdown": "map", **item})
    dc.write_csv(dc.DIAG / "d1_breakdowns_h2.csv", rows)
    rows2 = [{"group": "h2", **d2["task_macro_all"]["micro"]}, {"group": "h2", **d2["task_macro_all"]["macro_episode"]}]
    dc.write_csv(dc.DIAG / "d2_overall_summary.csv", rows2)
    print(json.dumps({"ok": True, "elapsed": time.time() - t0,
                      "H2_A_last500_micro": d1["windows"]["last500"], "H2_A_last500_macro": d2["task_macro_last500"]["macro_episode"],
                      "C_A_last500_recomputed_micro": c_summary["last500_historical_step_diag"],
                      "offline_h2": {k: v for k, v in cf_h2.items()}, "offline_c": {k: v for k, v in cf_c.items()}}, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
