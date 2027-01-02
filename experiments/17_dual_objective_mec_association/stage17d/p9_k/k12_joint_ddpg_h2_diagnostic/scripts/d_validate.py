#!/usr/bin/env python3
"""Physics/state reconstruction and historical cross-check validation (read-only)."""
from __future__ import annotations
import gzip, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp


def main():
    dc.ensure_dirs(); out = {"time": dc.now_bjt(), "checks": {}}
    rng = np.random.default_rng(42)
    # 1 vec vs scalar JointPhysics
    maxd = {k: 0.0 for k in ("service_latency_ms", "uplink_latency_ms", "mec_inference_latency_ms", "channel_gain_linear", "total_service_energy_j", "transmission_energy_j")}
    dists = rng.uniform(0, 500, 1000); mi = rng.integers(0, 5, 1000); P = rng.uniform(0.05, 0.2, 1000); B = rng.uniform(2e6, 1e7, 1000)
    vm = dp.vec_metrics(dists, mi, P, B)
    for i in range(1000):
        sm = dp.PHYS.metrics(float(dists[i]), dc.CONFIG["common"]["expert_order"][int(mi[i])], float(P[i]), float(B[i]))
        for k in maxd: maxd[k] = max(maxd[k], abs(float(vm[k][i]) - float(sm[k])))
    out["checks"]["vec_vs_scalar_physics_max_abs_diff"] = maxd
    out["checks"]["vec_vs_scalar_physics_pass"] = all(v < 1e-9 for v in maxd.values())
    # 2 H2 state-derived selected latency vs historical steps log (last500)
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz")
    meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    sel = np.flatnonzero(meta["episode"] >= 5501)
    ss = np.asarray(s[sel], np.float32); node = meta["selected_mec"][sel].astype(np.int64)
    P = meta["selected_power_w"][sel]; B = meta["selected_bandwidth_hz"][sel]; rem = meta["remaining_energy_before_j"][sel]
    info = dp.pair_fixed_resource_info(ss, rem, P, B, node, rp["mask"][sel], rp["p_lo"][sel], rp["b_lo"][sel])
    err = np.abs(info["latency_ms"][:, 0] - meta["service_latency_ms"][sel])
    out["checks"]["h2_last500_selected_latency_recompute_max_abs_error_ms"] = float(np.nanmax(err))
    out["checks"]["h2_last500_selected_latency_recompute_mean_abs_error_ms"] = float(np.nanmean(err))
    out["checks"]["h2_state_physics_pass"] = bool(np.nanmax(err) <= dc.TOL_MS)
    # 3 C last500 recompute vs historical C step diagnostics (micro) + macro vs existing report reference
    cdir_c = dc.CACHE / "ddpg_c_last500_5501_6000"; s_c = np.load(cdir_c / "s.npy", mmap_mode="r"); rp_c = np.load(cdir_c / "replay_fields.npz")
    meta_c = np.load(cdir_c / "steps_meta.npz", allow_pickle=True)
    node_c = meta_c["selected_mec"].astype(np.int64); Pc = meta_c["selected_power_w"]; Bc = meta_c["selected_bandwidth_hz"]; remc = meta_c["remaining_energy_before_j"]
    info_c = dp.pair_fixed_resource_info(np.asarray(s_c, np.float32), remc, Pc, Bc, node_c, rp_c["mask"], rp_c["p_lo"], rp_c["b_lo"])
    rc = dp.expert_hit_regret_from_pair(info_c)
    # historical step diagnostics
    rows = {}
    with gzip.open(dc.steps_path("ddpg_c"), "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            r = json.loads(ln); ep = int(r["episode"])
            if ep >= 5501: rows[(ep, int(r["step"]))] = r
    c_hit = []; c_reg = []; mism = 0; mism_tie = 0; mism_substantive = 0
    for i in range(len(meta_c["episode"])):
        r = rows[(int(meta_c["episode"][i]), int(meta_c["step"][i]))]
        ch = bool(r["c_same_expert_selected_is_min_latency"]); cr = float(r["c_same_expert_latency_regret_ms"])
        c_hit.append(ch); c_reg.append(cr)
        reg_i = float(rc["regret_ms"][i])
        if ch != bool(rc["hit"][i]) or abs(cr - reg_i) > dc.TOL_MS:
            mism += 1
            if max(cr, reg_i) <= dc.TOL_MS: mism_tie += 1
            else: mism_substantive += 1
    out["checks"]["c_last500_recompute_vs_historical_step_diag"] = {"n": len(c_hit), "hit_mismatch": mism,
        "hit_mismatch_numerical_tie_only": mism_tie, "hit_mismatch_substantive": mism_substantive,
        "hit_micro_recomputed": float(np.mean(rc["hit"])), "hit_micro_historical": float(np.mean(c_hit)),
        "regret_micro_recomputed": float(np.nanmean(rc["regret_ms"])), "regret_micro_historical": float(np.mean(c_reg)),
        "hit_ge2_micro_recomputed": float(rc["hit"][rc["n_eff"] >= 2].mean()),
        "regret_ge2_micro_recomputed": float(np.nanmean(rc["regret_ms"][rc["n_eff"] >= 2]))}
    # macro episode mean (existing C diagnostic window reference)
    ep = meta_c["episode"]; hit = rc["hit"].astype(float); reg = rc["regret_ms"]; ge2 = rc["n_eff"] >= 2
    ep_hit = []; ep_reg = []; ep_hit2 = []; ep_reg2 = []
    for e in np.unique(ep):
        ix = np.flatnonzero(ep == e); ep_hit.append(float(hit[ix].mean())); ep_reg.append(float(np.nanmean(reg[ix])))
        if ge2[ix].any(): ep_hit2.append(float(hit[ix][ge2[ix]].mean())); ep_reg2.append(float(np.nanmean(reg[ix][ge2[ix]])))
    out["checks"]["c_last500_macro_episode_mean"] = {"hit_all": float(np.mean(ep_hit)), "hit_ge2": float(np.mean(ep_hit2)),
        "regret_all_ms": float(np.mean(ep_reg)), "regret_ge2_ms": float(np.mean(ep_reg2)),
        "historical_report_reference": {"hit_all": 0.8401, "hit_ge2": 0.8394, "regret_all_ms": 4.820, "regret_ge2_ms": 4.844},
        "note": "Existing DDPG-C report value is episode-macro average; micro step-weighted value differs because long episodes carry more service steps."}
    # 4 H2 last500 A metrics snapshot
    sel_h = meta["episode"] >= 5501
    node_h = meta["selected_mec"][sel_h].astype(np.int64); Ph = meta["selected_power_w"][sel_h]; Bh = meta["selected_bandwidth_hz"][sel_h]; remh = meta["remaining_energy_before_j"][sel_h]
    infoh = dp.pair_fixed_resource_info(np.asarray(s[sel_h], np.float32), remh, Ph, Bh, node_h, rp["mask"][sel_h], rp["p_lo"][sel_h], rp["b_lo"][sel_h])
    rh = dp.expert_hit_regret_from_pair(infoh)
    out["checks"]["h2_last500_A_micro"] = {"n": int(len(node_h)), "hit_all": float(rh["hit"].mean()), "hit_ge2": float(rh["hit"][rh["n_eff"] >= 2].mean()),
        "regret_all_ms": float(np.nanmean(rh["regret_ms"])), "regret_ge2_ms": float(np.nanmean(rh["regret_ms"][rh["n_eff"] >= 2])),
        "n_eff1_fraction": float((rh["n_eff"] == 1).mean()), "random_hit_prob_mean": float(np.nanmean(rh["rand_hit_prob"]))}
    # 5 duplicate consistency from manifests
    mc = dc.read_json(dc.DATA / "cache_manifest_h2_full.json", {}) or {}
    out["checks"]["cache_duplicate_consistency"] = {"n_duplicates": mc.get("n_duplicate_transitions_from_checkpoints"), "consistency": mc.get("duplicate_consistency")}
    out["checks"]["all_passed"] = bool(out["checks"]["vec_vs_scalar_physics_pass"] and out["checks"]["h2_state_physics_pass"] and mism_substantive == 0)
    dc.write_json_atomic(dc.AUDIT / "validation_physics.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["checks"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
