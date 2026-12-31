#!/usr/bin/env python3
"""Joint action space: encoding, Stage17 physical model, feasibility and conditional bounds.

All physical formulas reproduce comm17.py / latency17.py / energy17.py exactly
(validated in tests). Dynamic bandwidth changes receiver noise power through
N0*F*B and transmit power changes both SNR and transmission energy.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
for _p in [str(ROOT / "scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/src"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts")]:
    if _p not in sys.path: sys.path.insert(0, _p)

from config17 import Stage17Config  # noqa: E402
from comm17 import (NOISE_PSD_DBM_HZ, NOISE_FIGURE_DB, LOS_A, LOS_B,  # noqa: E402
                    EXC_LOS_DB, EXC_NLOS_DB, C_LIGHT, dbm_to_watt, geometry,
                    uplink_rate_bps)
from compute17 import uav_compute_ms  # noqa: E402
from multimodal17 import calculate_uplink_payload_bits  # noqa: E402

N_MEC = 10
P_MIN_W = 0.05
P_MAX_W = 0.2
P_REF_W = 0.1
B_MIN_HZ = 2_000_000.0
B_MAX_HZ = 10_000_000.0
B_REF_HZ = 5_000_000.0
P_SET_W = [0.05, 0.10, 0.15, 0.20]
B_SET_MHZ = [2, 4, 5, 6, 8, 10]
B_SET_HZ = [x * 1_000_000.0 for x in B_SET_MHZ]
N_POWER = len(P_SET_W)
N_BW = len(B_SET_MHZ)
N_JOINT = N_MEC * N_POWER * N_BW  # 240
EXTRA_UAV_MS = 0.00365
EXTRA_ENERGY_J = 15.0 * EXTRA_UAV_MS / 1000.0


def encode_joint_action(mec_index: int, power_index: int, bandwidth_index: int) -> int:
    m = int(mec_index); p = int(power_index); b = int(bandwidth_index)
    if not (0 <= m < N_MEC and 0 <= p < N_POWER and 0 <= b < N_BW):
        raise ValueError(f"joint action index out of range: {(m,p,b)}")
    return m * (N_POWER * N_BW) + p * N_BW + b


def decode_joint_action(action_id: int) -> tuple[int, int, int]:
    a = int(action_id)
    if not (0 <= a < N_JOINT):
        raise ValueError(f"joint action id out of range: {a}")
    m, r = divmod(a, N_POWER * N_BW)
    p, b = divmod(r, N_BW)
    return m, p, b


def joint_action_arrays():
    out = []
    for a in range(N_JOINT):
        m, p, b = decode_joint_action(a)
        out.append((m, P_SET_W[p], B_SET_HZ[b]))
    return out


def global_physical_to_norm(P_w: float, B_hz: float):
    return (2.0 * (float(P_w) - P_MIN_W) / (P_MAX_W - P_MIN_W) - 1.0,
            2.0 * (float(B_hz) - B_MIN_HZ) / (B_MAX_HZ - B_MIN_HZ) - 1.0)


def global_intended_to_physical(u_p: float, u_b: float):
    return (0.5 * (P_MIN_W + P_MAX_W) + 0.5 * (P_MAX_W - P_MIN_W) * float(u_p),
            0.5 * (B_MIN_HZ + B_MAX_HZ) + 0.5 * (B_MAX_HZ - B_MIN_HZ) * float(u_b))


def channel_gain_linear(distance_m: float, cfg: Stage17Config) -> float:
    g = geometry(distance_m, cfg)
    p_los = 1.0 / (1.0 + LOS_A * math.exp(-LOS_B * (g["elevation_deg"] - LOS_A)))
    fsl_db = 20.0 * math.log10(4.0 * math.pi * cfg.carrier_hz * g["d_3d_m"] / C_LIGHT)
    path_loss_db = fsl_db + p_los * EXC_LOS_DB + (1.0 - p_los) * EXC_NLOS_DB
    return 10.0 ** (-path_loss_db / 10.0)


def noise_power_w(bandwidth_hz: float, cfg: Stage17Config) -> float:
    return dbm_to_watt(NOISE_PSD_DBM_HZ + 10.0 * math.log10(max(float(bandwidth_hz), 1e-30)) + NOISE_FIGURE_DB)


class JointPhysics:
    """Fast exact scalar physics for one environment config/pool/payload."""
    def __init__(self, cfg: Stage17Config, payload_bits: float, flops_map: dict,
                 extra_uav_ms: float = EXTRA_UAV_MS, extra_energy_j: float = EXTRA_ENERGY_J):
        self.cfg = cfg
        self.payload_bits = float(payload_bits)
        uc = uav_compute_ms(cfg)
        self.d_uav_ms = float(uc["d_uav_total_ms"])
        self.d_uav_components = uc
        self.flops_map = dict(flops_map)
        self.hover_power_w = float(cfg.p0_w + cfg.pi_w)
        self.p_enc_w = float(cfg.p_enc_w)
        self.extra_uav_ms = float(extra_uav_ms)
        self.extra_energy_j = float(extra_energy_j)
        self.d_max_ms = float(cfg.d_max_ms)
        self.coverage_m = float(cfg.coverage_m)
        self.enforce_coverage = bool(cfg.enforce_coverage)
        self.enforce_deadline = bool(cfg.enforce_deadline)
        self.enforce_energy = bool(cfg.enforce_energy)

    def d_inf_ms(self, model_type: str) -> float:
        return float(self.flops_map[model_type]) / float(self.cfg.mec_tflops)

    def metrics_from_gain(self, g_lin: float, model_type: str, p_tx_w: float, bandwidth_hz: float) -> dict:
        P = float(p_tx_w); B = float(bandwidth_hz)
        noise_w = noise_power_w(B, self.cfg)
        snr = P * float(g_lin) / max(noise_w, 1e-15)
        rate = max(B * math.log2(1.0 + snr), 1e-15)
        d_up_ms = self.payload_bits / rate * 1e3
        d_inf = self.d_inf_ms(model_type)
        d_coll_ms = self.d_uav_ms + d_up_ms + d_inf + self.extra_uav_ms
        e_hover = self.hover_power_w * (d_coll_ms / 1e3)
        e_enc = self.p_enc_w * (self.d_uav_ms / 1e3)
        e_tx = P * (d_up_ms / 1e3)
        e_coll = e_hover + e_enc + e_tx
        total_service_energy_j = e_coll + self.extra_energy_j
        return {
            "uplink_rate_bps": float(rate), "uplink_snr": float(snr),
            "noise_power_w": float(noise_w), "channel_gain_linear": float(g_lin),
            "uplink_latency_ms": float(d_up_ms), "uav_compute_latency_ms": float(self.d_uav_ms),
            "mec_inference_latency_ms": float(d_inf), "service_latency_ms": float(d_coll_ms),
            "hovering_energy_j": float(e_hover), "transmission_energy_j": float(e_tx),
            "encoding_energy_j": float(e_enc), "e_coll_j": float(e_coll),
            "total_service_energy_j": float(total_service_energy_j),
        }

    def metrics(self, distance_m: float, model_type: str, p_tx_w: float, bandwidth_hz: float) -> dict:
        g = channel_gain_linear(distance_m, self.cfg)
        out = self.metrics_from_gain(g, model_type, p_tx_w, bandwidth_hz)
        out["distance_m"] = float(distance_m)
        return out

    def feasible_pred(self, g_lin: float, model_type: str, p_tx_w: float, bandwidth_hz: float,
                      remaining_energy_j: float) -> bool:
        m = self.metrics_from_gain(g_lin, model_type, p_tx_w, bandwidth_hz)
        ok = True
        if self.enforce_deadline:
            ok = ok and (m["service_latency_ms"] <= self.d_max_ms)
        if self.enforce_energy:
            ok = ok and (m["total_service_energy_j"] <= float(remaining_energy_j))
        return bool(ok)

    def node_bounds(self, distance_m: float, model_type: str, remaining_energy_j: float) -> dict:
        """Return conditional feasible rectangle [P_lo,Pmax] x [B_lo,Bmax].

        Verified monotonicity: service latency and total service energy both
        strictly decrease with P and B over the entire allowed domain, so the
        feasible upward-closed set is non-empty iff (Pmax,Bmax) is feasible.
        """
        cov = (float(distance_m) <= self.coverage_m) if self.enforce_coverage else True
        res = {"feasible": False, "coverage_valid": bool(cov), "deadline_valid": False,
               "energy_valid": False, "P_lo": None, "P_hi": P_MAX_W, "B_lo": None, "B_hi": B_MAX_HZ,
               "distance_m": float(distance_m), "model_type": model_type,
               "channel_gain_linear": 0.0}
        if not cov:
            return res
        g = channel_gain_linear(distance_m, self.cfg)
        res["channel_gain_linear"] = float(g)
        rem = float(remaining_energy_j)
        def pred(P, B):
            return self.feasible_pred(g, model_type, P, B, rem)
        # max corner: minimum latency and minimum service energy (monotonicity verified)
        if not pred(P_MAX_W, B_MAX_HZ):
            m = self.metrics_from_gain(g, model_type, P_MAX_W, B_MAX_HZ)
            res["deadline_valid"] = bool(m["service_latency_ms"] <= self.d_max_ms)
            res["energy_valid"] = bool(m["total_service_energy_j"] <= rem)
            return res
        if pred(P_MIN_W, B_MIN_HZ):
            p_lo, b_lo = P_MIN_W, B_MIN_HZ
        else:
            if pred(P_MIN_W, B_MAX_HZ):
                p_lo = P_MIN_W
            else:
                lo, hi = P_MIN_W, P_MAX_W
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    if pred(mid, B_MAX_HZ): hi = mid
                    else: lo = mid
                p_lo = hi
            if pred(p_lo, B_MIN_HZ):
                b_lo = B_MIN_HZ
            else:
                lo, hi = B_MIN_HZ, B_MAX_HZ
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    if pred(p_lo, mid): hi = mid
                    else: lo = mid
                b_lo = hi
        # guard against floating boundary: predicate must hold at corner
        if not pred(p_lo, b_lo):
            p_lo = min(P_MAX_W, p_lo + 1e-9 * (P_MAX_W - P_MIN_W))
            b_lo = min(B_MAX_HZ, b_lo + 1e-9 * (B_MAX_HZ - B_MIN_HZ))
        m = self.metrics_from_gain(g, model_type, p_lo, b_lo)
        res.update({"feasible": bool(pred(p_lo, b_lo)), "deadline_valid": True, "energy_valid": True,
                    "P_lo": float(p_lo), "B_lo": float(b_lo)})
        return res

    def continuous_to_physical(self, u_p: float, u_b: float, bound: dict):
        """Map normalized bounded u in [-1,1]^2 into conditional feasible rectangle."""
        if not bound.get("feasible"):
            raise ValueError("cannot map continuous action for infeasible node")
        u_p = float(np.clip(u_p, -1.0, 1.0)); u_b = float(np.clip(u_b, -1.0, 1.0))
        P = float(bound["P_lo"]) + 0.5 * (u_p + 1.0) * (P_MAX_W - float(bound["P_lo"]))
        B = float(bound["B_lo"]) + 0.5 * (u_b + 1.0) * (B_MAX_HZ - float(bound["B_lo"]))
        return min(max(P, P_MIN_W), P_MAX_W), min(max(B, B_MIN_HZ), B_MAX_HZ)

    def scale_factors(self, bound: dict):
        p_scale = 0.5 * (P_MAX_W - float(bound["P_lo"]))
        b_scale = 0.5 * (B_MAX_HZ - float(bound["B_lo"]))
        return max(p_scale, 1e-12), max(b_scale, 1e-12)


def discrete_mask_and_metrics(phys: JointPhysics, node_distances, node_models, remaining_energy_j):
    """Evaluate all 240 discrete joint actions from current state; returns mask/actions metrics."""
    mask = np.zeros(N_JOINT, dtype=np.float32)
    lat = np.zeros(N_JOINT, dtype=np.float64)
    eng = np.zeros(N_JOINT, dtype=np.float64)
    rows = []
    for m in range(N_MEC):
        d = float(node_distances[m]); mt = node_models[m]
        cov = (d <= phys.coverage_m) if phys.enforce_coverage else True
        g = channel_gain_linear(d, phys.cfg) if cov else 0.0
        for p_i, P in enumerate(P_SET_W):
            for b_i, B in enumerate(B_SET_HZ):
                a = encode_joint_action(m, p_i, b_i)
                met = phys.metrics_from_gain(g, mt, P, B) if cov else None
                if met is None:
                    lat[a] = float("inf"); eng[a] = float("inf"); ok = False
                else:
                    lat[a] = met["service_latency_ms"]; eng[a] = met["total_service_energy_j"]
                    ok = True
                    if phys.enforce_deadline and met["service_latency_ms"] > phys.d_max_ms: ok = False
                    if phys.enforce_energy and met["total_service_energy_j"] > float(remaining_energy_j): ok = False
                mask[a] = 1.0 if ok else 0.0
                rows.append(met)
    return mask, lat, eng, rows


def make_joint_physics_from_env(env_cfg: Stage17Config, flops_map, payload_bits=None):
    payload = float(payload_bits if payload_bits is not None else calculate_uplink_payload_bits(env_cfg)["uplink_payload_bits"])
    return JointPhysics(env_cfg, payload, flops_map)
