#!/usr/bin/env python3
"""Supplementary per-expert / latency-gap breakdowns on full frozen H2 states for Figure 1:
historical actual actions (protocol A), H2 checkpoint6000 deterministic Actor (protocol B), H2 checkpoint6000 Critic highest-Q (protocol C_hist)."""
from __future__ import annotations
import gzip, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp, d_models as dm
from d04_diag3 import eval_q_pair

GAP_BINS = [(0, 1), (1, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, float("inf"))]


def main():
    dc.ensure_dirs(); t0 = time.time()
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz"); meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    strings = []
    with gzip.open(cdir / "steps_strings.jsonl.gz", "rt") as f:
        for ln in f: strings.append(json.loads(ln))
    N = s.shape[0]; experts = np.asarray([x["selected_expert"] for x in strings])
    node = meta["selected_mec"].astype(np.int64); P = meta["selected_power_w"].astype(np.float64); B = meta["selected_bandwidth_hz"].astype(np.float64)
    rem = meta["remaining_energy_before_j"].astype(np.float64)
    info = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, P, B, node, rp["mask"], rp["p_lo"], rp["b_lo"])
    hr = dp.expert_hit_regret_from_pair(info)
    valid = hr["valid"]; ge2 = valid & (hr["n_eff"] >= 2)
    lat_h_diff = np.abs(info["latency_ms"][:, 0] - info["latency_ms"][:, 1])
    gap_h = np.where(ge2, lat_h_diff, 0.0)
    # actual hist
    act_hit = hr["hit"]; act_reg = hr["regret_ms"]
    # deterministic actor cp6000
    z = np.load(dc.CACHE / "actor_eval" / "actor_h2_ep6000.npz")
    det_node = z["node"].astype(np.int64); det_hit = z["hit"].astype(bool); det_reg = z["regret_ms"].astype(float); det_ne = z["n_eff"]; det_valid = z["valid"].astype(bool)
    det_exp_idx = dp.MODEL_IDX_PER_NODE[det_node]; det_exp = np.asarray([dc.CONFIG["common"]["expert_order"][i] for i in det_exp_idx])
    info_d = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, z["P_phys"].astype(np.float64), z["B_phys"].astype(np.float64), det_node, rp["mask"], rp["p_lo"], rp["b_lo"])
    det_gap = np.where(det_valid & (det_ne >= 2), np.abs(info_d["latency_ms"][:, 0] - info_d["latency_ms"][:, 1]), 0.0)
    # critic cp6000 online
    ck = dm.load_ckpt("h2", 6000); q = dm.make_h2_critic_from_ckpt(ck, target=False); del ck
    Q = eval_q_pair(q, s, info["nodes"], P, B, device="cuda:1"); del q
    m_lo = np.argmin(np.where(info["feasible"], info["latency_ms"], np.inf), axis=1)
    mQ = np.argmax(Q, axis=1)
    lat_tie = lat_h_diff <= dc.LAT_TIE_MS
    crit_hit = np.where(ge2, np.where(lat_tie, True, mQ == m_lo), False)
    crit_reg = np.where(ge2, info["latency_ms"][np.arange(N), mQ] - np.min(np.where(info["feasible"], info["latency_ms"], np.inf), axis=1), np.nan)
    # Critic highest-Q is evaluated over the same-expert historical candidate pair (column 0/1), so its chosen node belongs to the historical selected node's expert.
    crit_exp = experts
    rows = []
    # by expert type
    for method, hit_arr, reg_arr, exp_arr, val_mask in (
            ("actual_training_action", act_hit, act_reg, experts, valid),
            ("deterministic_actor_ep6000", det_hit, det_reg, det_exp, det_valid),
            ("critic_highest_q_ep6000", crit_hit, crit_reg, crit_exp, ge2)):
        g2 = val_mask & (np.where(method.startswith("deterministic"), det_ne >= 2, hr["n_eff"] >= 2))
        for e in dc.CONFIG["common"]["expert_order"]:
            sel = g2 & (exp_arr == e)
            rows.append({"panel": "by_expert", "method": method, "category": e, "n_states": int(sel.sum()),
                         "hit_rate": float(hit_arr[sel].mean()) if sel.any() else None,
                         "regret_mean_ms": float(np.nanmean(reg_arr[sel])) if sel.any() else None})
    # by latency gap bins (n_eff>=2); actual/critic use hist candidate range; deterministic uses its own candidate range
    for method, hit_arr, reg_arr, gap_arr, val_mask in (
            ("actual_training_action", act_hit, act_reg, gap_h, ge2),
            ("deterministic_actor_ep6000", det_hit, det_reg, det_gap, det_valid & (det_ne >= 2)),
            ("critic_highest_q_ep6000", crit_hit, crit_reg, gap_h, ge2)):
        for lo, hi in GAP_BINS:
            sel = val_mask & ((gap_arr >= lo) & (gap_arr < hi) if not np.isinf(hi) else (gap_arr >= lo))
            lab = f"{lo}-{hi}ms" if not np.isinf(hi) else f">{lo}ms"
            rows.append({"panel": "by_latency_gap", "method": method, "category": lab, "n_states": int(sel.sum()),
                         "share": float(sel.sum() / max(val_mask.sum(), 1)),
                         "hit_rate": float(hit_arr[sel].mean()) if sel.any() else None,
                         "regret_mean_ms": float(np.nanmean(reg_arr[sel])) if sel.any() else None})
    dc.write_csv(dc.DIAG / "d1_fig1_supplement.csv", rows)
    dc.write_json_atomic(dc.DIAG / "d1_fig1_supplement.json", {"time": dc.now_bjt(), "rows": rows, "elapsed_sec": time.time() - t0,
                                                                 "note": "n_eff>=2 denominator for by_expert/by_latency_gap; methods use their own selected expert for by_expert and own candidate range (det) / historical anchor range (actual,critic_hist) for gap; same frozen H2 states."})
    print(json.dumps({"ok": True, "rows": len(rows), "elapsed": time.time() - t0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
