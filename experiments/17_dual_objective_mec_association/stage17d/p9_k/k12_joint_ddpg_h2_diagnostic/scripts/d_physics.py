#!/usr/bin/env python3
"""Exact read-only physical model reconstruction + vectorized helpers for H2 diagnostic.
All formulas reuse the original H2 training config/flops/payload and JointPhysics scalar implementation
for validation. No environment mutation; no model training."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc
import train17c as base
from multimodal17 import calculate_uplink_payload_bits
import j_action as ja

MODEL_TYPES = list(dc.CONFIG["common"]["node_expert_names"])
MODEL_INDEX = {k: i for i, k in enumerate(dc.CONFIG["common"]["expert_order"])}
MODEL_IDX_PER_NODE = np.asarray([MODEL_INDEX[m] for m in MODEL_TYPES], np.int64)
NODE_MODEL_NAMES = [dc.CONFIG["common"]["expert_order"][i] for i in MODEL_IDX_PER_NODE]
SAME_EXPERT_NODE = np.asarray([(i + 5) % 10 for i in range(10)], np.int64)


def build_physics():
    env_cfg = base.load_config(dc.CONFIG["training_data"]["env_config"])
    pool_cfg = json.loads((dc.REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json").read_text())
    flops = {k: float(e["gflops"]) for k, e in pool_cfg["experts"].items()}
    payload = float(calculate_uplink_payload_bits(env_cfg)["uplink_payload_bits"])
    phys = ja.make_joint_physics_from_env(env_cfg, flops, payload_bits=payload)
    return env_cfg, flops, payload, phys


ENV_CFG, FLOPS, PAYLOAD_BITS, PHYS = build_physics()
_HOVER = float(PHYS.hover_power_w); _PENC = float(PHYS.p_enc_w); _DUAV = float(PHYS.d_uav_ms)
_EXTRA_MS = float(PHYS.extra_uav_ms); _EXTRA_E = float(PHYS.extra_energy_j)
_DMAX = float(ENV_CFG.d_max_ms); _COV = float(ENV_CFG.coverage_m)
_UAV_H = float(ENV_CFG.uav_height_m); _MEC_H = float(ENV_CFG.mec_antenna_height_m); _DV = abs(_UAV_H - _MEC_H)
_CARRIER = float(ENV_CFG.carrier_hz); _TFLOP = float(ENV_CFG.mec_tflops)
_FLOPS_ARR = np.asarray([float(FLOPS[t]) for t in dc.CONFIG["common"]["expert_order"]], np.float64)
_C_LIGHT = 299_792_458.0; _LOS_A = 9.61; _LOS_B = 0.16; _EXC_LOS = 1.0; _EXC_NLOS = 20.0
_N0_DBM = -174.0; _NF_DB = 9.0


def vec_metrics(dist, model_idx, P, B):
    """Vectorized exact replica of JointPhysics.metrics; returns dict of arrays."""
    dist = np.asarray(dist, np.float64); P = np.asarray(P, np.float64); B = np.asarray(B, np.float64)
    mi = np.asarray(model_idx, np.int64)
    dh = np.maximum(dist, 0.0)
    d3 = np.maximum(np.sqrt(dh * dh + _DV * _DV), 1.0)
    elev_deg = np.degrees(np.arctan2(_DV, np.maximum(dh, 1e-15)))
    p_los = 1.0 / (1.0 + _LOS_A * np.exp(-_LOS_B * (elev_deg - _LOS_A)))
    fsl_db = 20.0 * np.log10(4.0 * math.pi * _CARRIER * d3 / _C_LIGHT)
    path_db = fsl_db + p_los * _EXC_LOS + (1.0 - p_los) * _EXC_NLOS
    gain = 10.0 ** (-path_db / 10.0)
    noise = 10.0 ** ((_N0_DBM + 10.0 * np.log10(np.maximum(B, 1e-30)) + _NF_DB - 30.0) / 10.0)
    snr = P * gain / np.maximum(noise, 1e-15)
    rate = np.maximum(B * np.log2(1.0 + snr), 1e-15)
    d_up = PAYLOAD_BITS / rate * 1e3
    d_inf = _FLOPS_ARR[mi] / _TFLOP
    d_coll = _DUAV + d_up + d_inf + _EXTRA_MS
    e_hover = _HOVER * (d_coll / 1e3)
    e_enc = _PENC * (_DUAV / 1e3)
    e_tx = P * (d_up / 1e3)
    e_coll = e_hover + e_enc + e_tx
    total_e = e_coll + _EXTRA_E
    return {"channel_gain_linear": gain, "uplink_rate_bps": rate, "uplink_snr": snr, "noise_power_w": noise,
            "uplink_latency_ms": d_up, "mec_inference_latency_ms": d_inf, "service_latency_ms": d_coll,
            "hovering_energy_j": e_hover, "transmission_energy_j": e_tx, "encoding_energy_j": e_enc,
            "e_coll_j": e_coll, "total_service_energy_j": total_e}


def vec_node_info_from_state(states, phys=None):
    """Return distances (N,10), model indices (10,), inf latency (N,10) reconstructed from state 159 features.
    State layout: [0:4]=g; node i block at 4+7i: dx,dy,dist/500,comm/100,inf/25,e2e/100,available."""
    s = np.asarray(states, np.float32)
    dists = np.stack([s[:, 4 + 7 * i + 2].astype(np.float64) * 500.0 for i in range(10)], axis=1)
    inf = np.stack([s[:, 4 + 7 * i + 4].astype(np.float64) * 25.0 for i in range(10)], axis=1)
    return dists, MODEL_IDX_PER_NODE, inf


def vec_bounds_from_state(states, remaining_energy_j, phys=None):
    """Recompute node_bounds approximations for all nodes using physics formulas + bisection; NOT needed when cache has stored bounds."""
    raise NotImplementedError("Use stored p_lo/b_lo/mask from historical replay buffer for exact feasibility; state-derived fallback only in reconstruction audits.")


def fixed_resource_candidates(states, remaining, P, B, mask, p_lo, b_lo, node_expert_idx=None, tol_p=2e-5, tol_b=2.0):
    """Determine for each state which same-expert nodes are feasible at fixed physical P_t,B_t.
    states: (N,159), remaining (N,), P,B (N,), mask/p_lo/b_lo (N,10).
    node_expert_idx: (N,) selected expert index; if None use historical selected mec passed via other? Not used.
    Returns boolean matrix (N,10) feasible at fixed resources AND matching expert mask if provided."""
    s = np.asarray(states, np.float32); rem = np.asarray(remaining, np.float64); P = np.asarray(P, np.float64); B = np.asarray(B, np.float64)
    mask = np.asarray(mask); p_lo = np.asarray(p_lo, np.float64); b_lo = np.asarray(b_lo, np.float64)
    dists, _, _ = vec_node_info_from_state(s)
    N = s.shape[0]
    # vectorized metrics for all N*10 nodes at fixed P,B
    dist_flat = dists.reshape(-1); mi_flat = np.tile(MODEL_IDX_PER_NODE, N)
    P_flat = np.repeat(P, 10); B_flat = np.repeat(B, 10)
    met = vec_metrics(dist_flat, mi_flat, P_flat, B_flat)
    lat = met["service_latency_ms"].reshape(N, 10)
    energy = met["total_service_energy_j"].reshape(N, 10)
    cov = dists <= _COV
    feasible_pred = cov & (lat <= _DMAX + 1e-7) & (energy <= rem[:, None] + 1e-7)
    # bounds check with tolerances (stored bounds are exact env bounds from historical state; P/B exact executed values)
    in_bounds = (mask > 0.5) & (P[:, None] >= p_lo - tol_p) & (B[:, None] >= b_lo - tol_b)
    # choose strict physical feasibility at fixed P,B; bounds and feasible should agree up to float tolerance
    feas = in_bounds & feasible_pred
    return {"feasible": feas, "latency_ms": lat, "energy_j": energy, "gain": met["channel_gain_linear"].reshape(N, 10),
            "dists": dists, "bounds_agree": (in_bounds == (mask > 0.5) & feasible_pred)}


def path_metrics_single(distance, model_name, P, B):
    met = PHYS.metrics(float(distance), str(model_name), float(P), float(B))
    return met


def pair_fixed_resource_info(states, remaining, P, B, node_idx, mask, p_lo, b_lo, tol_p=2e-5, tol_b=2.0):
    """Efficient same-expert pair evaluation at fixed physical P_t,B_t for each state.
    node_idx (N,) = anchor node (historical executed node, or deterministic actor node).
    Candidate set = same expert nodes {node_idx, partner=(node_idx+5)%10} feasible at fixed P,B.
    Returns per-state pair arrays: nodes [N,2], latency_ms [N,2], energy_j [N,2], feasible [N,2], gain [N,2], dists [N,2]."""
    s = np.asarray(states, np.float32); rem = np.asarray(remaining, np.float64)
    P = np.asarray(P, np.float64); B = np.asarray(B, np.float64)
    node = np.asarray(node_idx, np.int64); partner = (node + 5) % 10
    mask = np.asarray(mask); p_lo = np.asarray(p_lo, np.float64); b_lo = np.asarray(b_lo, np.float64)
    N = s.shape[0]; rows = np.arange(N)
    nodes = np.stack([node, partner], axis=1)
    dists = np.stack([s[rows, 4 + 7 * node + 2].astype(np.float64) * 500.0,
                      s[rows, 4 + 7 * partner + 2].astype(np.float64) * 500.0], axis=1)
    mi = MODEL_IDX_PER_NODE[nodes]
    met = vec_metrics(dists.reshape(-1), mi.reshape(-1), np.repeat(P, 2), np.repeat(B, 2))
    lat = met["service_latency_ms"].reshape(N, 2)
    eng = met["total_service_energy_j"].reshape(N, 2)
    gain = met["channel_gain_linear"].reshape(N, 2)
    cov = dists <= _COV
    feasible_pred = cov & (lat <= _DMAX + 1e-7) & (eng <= rem[:, None] + 1e-7)
    m_sel = np.stack([mask[rows, node], mask[rows, partner]], axis=1)
    psel = np.stack([p_lo[rows, node], p_lo[rows, partner]], axis=1)
    bsel = np.stack([b_lo[rows, node], b_lo[rows, partner]], axis=1)
    in_bounds = (m_sel > 0.5) & (P[:, None] >= psel - tol_p) & (B[:, None] >= bsel - tol_b)
    feas = in_bounds & feasible_pred
    return {"nodes": nodes, "latency_ms": lat, "energy_j": eng, "feasible": feas, "gain": gain,
            "dists": dists, "in_bounds": in_bounds, "feasible_pred": feasible_pred}


def expert_hit_regret_from_pair(info, anchor_node=None, lat_tie_ms=None):
    """Compute min-latency hit, regret, candidate counts, random hit probability for anchor node (column0 by default).
    Primary metrics: all valid states with anchor feasible; aux n_eff>=2."""
    lat = np.asarray(info["latency_ms"], np.float64); feas = np.asarray(info["feasible"], bool)
    N = lat.shape[0]; tol = float(dc.LAT_TIE_MS if lat_tie_ms is None else lat_tie_ms)
    # anchor assumed feasible; if not, mark invalid
    valid = feas[:, 0]
    minlat = np.where(feas, lat, np.inf).min(axis=1)
    anchor_lat = lat[:, 0]
    regret = np.where(valid, np.maximum(anchor_lat - minlat, 0.0), np.nan)
    hit = valid & (anchor_lat <= minlat + tol)
    n_eff = feas.sum(axis=1).astype(np.int8)
    # tied min count among feasible candidates
    tied_min = ((feas & (np.abs(lat - minlat[:, None]) <= tol)).sum(axis=1)).astype(np.int8)
    rand_hit = np.where(valid & (n_eff > 0), tied_min / np.maximum(n_eff, 1), np.nan)
    return {"valid": valid, "hit": hit, "regret_ms": regret, "n_eff": n_eff, "tied_min": tied_min,
            "rand_hit_prob": rand_hit, "anchor_latency_ms": anchor_lat, "min_latency_ms": minlat,
            "other_latency_ms": lat[:, 1], "other_feasible": feas[:, 1], "latency_gap_ms": np.where(valid, np.maximum(anchor_lat - minlat, 0.0), np.nan)}
