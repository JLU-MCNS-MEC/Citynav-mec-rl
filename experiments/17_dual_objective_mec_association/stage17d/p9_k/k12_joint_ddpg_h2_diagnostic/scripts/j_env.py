#!/usr/bin/env python3
"""Joint-action environment wrapper over frozen K11-A K2Env/EpisodeEnv17.

State features use K11-A 159-d semantics: candidate latency/energy/deadline
features at uniform reference resources (0.1W,5MHz); node feasible mask is the
joint-feasible node mask (exists feasible P/B combination). Actual execution
temporarily swaps the environment config to the selected real (P_t,B_t) so
comm17/latency17/energy17/K2Env accounting run unchanged with dynamic physics.
"""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
for _p in [str(HERE),
           str(REPO / "experiments/17_dual_objective_mec_association/src"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
           str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts")]:
    if _p not in sys.path: sys.path.insert(0, _p)

import k_common as kcenv  # noqa: E402
import k11_common as k11c  # noqa: E402
import train17c as base  # noqa: E402
from j_action import (JointPhysics, P_MIN_W, P_MAX_W, B_MIN_HZ, B_MAX_HZ,  # noqa: E402
                      P_REF_W, B_REF_HZ, N_MEC, N_JOINT, EXTRA_UAV_MS, EXTRA_ENERGY_J,
                      encode_joint_action, decode_joint_action, discrete_mask_and_metrics,
                      global_physical_to_norm, global_intended_to_physical, P_SET_W, B_SET_HZ)


class JointEnv(kcenv.K2Env):
    """K2Env with joint (MEC, transmit power, bandwidth) execution."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cfg_reference = self.cfg
        self.phys = JointPhysics(self.cfg, self.payload["uplink_payload_bits"], self.flops_map,
                                 extra_uav_ms=self.extra_uav_ms, extra_energy_j=self.extra_energy_j)
        self.joint_info_cache = None
        self.last_joint_step = None

    def start(self, task):
        super().start(task)
        self.joint_info_cache = None
        self.last_joint_step = None

    # ---- joint feasibility/bounds at current state ----
    def joint_node_info(self) -> dict:
        rem = float(self.remaining_energy_j)
        metrics = self.metrics()
        distances = np.asarray([float(m.distance) for m in metrics], np.float64)
        models = [m.node["model_type"] for m in metrics]
        bounds = []
        p_lo = np.full(N_MEC, P_MAX_W, np.float32)
        b_lo = np.full(N_MEC, B_MAX_HZ, np.float32)
        node_mask = np.zeros(N_MEC, np.float32)
        gains = np.zeros(N_MEC, np.float64)
        for i in range(len(metrics)):
            b = self.phys.node_bounds(distances[i], models[i], rem)
            bounds.append(b)
            gains[i] = b["channel_gain_linear"]
            if b["feasible"]:
                node_mask[i] = 1.0
                p_lo[i] = b["P_lo"]; b_lo[i] = b["B_lo"]
        out = {"distances_m": distances, "model_types": models, "bounds": bounds,
               "node_mask": node_mask, "p_lo": p_lo, "b_lo": b_lo,
               "remaining_energy_j": rem, "P_max": P_MAX_W, "B_max": B_MAX_HZ,
               "candidate_count": int(node_mask.sum()), "channel_gain_linear": gains}
        return out

    def masks(self):
        """159-d state masks: reference candidate latency/energy/deadline kept;
        feasible_mec_mask is joint-feasible node mask."""
        out = super().masks()
        info = self.joint_node_info()
        out["feasible_mec_mask"] = info["node_mask"].astype(np.float32).copy()
        # keep reference deadline/coverage/latency/energy arrays from super()
        out["joint_node_mask"] = info["node_mask"].astype(np.float32).copy()
        out["joint_p_lo"] = info["p_lo"].astype(np.float32).copy()
        out["joint_b_lo"] = info["b_lo"].astype(np.float32).copy()
        return out

    def discrete_joint_mask(self, info=None):
        info = info or self.joint_node_info()
        return discrete_mask_and_metrics(self.phys, info["distances_m"], info["model_types"],
                                         float(self.remaining_energy_j))

    def ref_table_for_state(self):
        """K2Env reference-resource candidate table (self.cfg must be reference config)."""
        return super().candidate_table()

    # ---- execute joint action ----
    def step_joint(self, node, P_w, B_hz, action_meta=None):
        if self.done:
            raise RuntimeError("step_joint() on terminated episode; call start(task)")
        action_meta = dict(action_meta or {})
        if node is None:
            n0 = len(self.step_records)
            out = super().step(None)
            self.last_joint_step = None
            return out
        node = int(node)
        if not (0 <= node < N_MEC):
            raise ValueError(f"MEC node index out of range: {node}")
        P_w = float(P_w); B_hz = float(B_hz)
        if not (P_MIN_W - 1e-12 <= P_w <= P_MAX_W + 1e-12):
            raise ValueError(f"power out of bounds: {P_w}")
        if not (B_MIN_HZ - 1.0 <= B_hz <= B_MAX_HZ + 1.0):
            raise ValueError(f"bandwidth out of bounds: {B_hz}")
        P_w = min(max(P_w, P_MIN_W), P_MAX_W); B_hz = min(max(B_hz, B_MIN_HZ), B_MAX_HZ)
        info = self.joint_node_info()
        distances = info["distances_m"]; models = info["model_types"]
        # reference table gives node metadata/distance/model
        ref = self.ref_table_for_state()
        rec_ref = ref[node]
        dist = float(rec_ref["distance_m"]); mt = rec_ref["model_type"]
        cov = (dist <= self.phys.coverage_m) if self.phys.enforce_coverage else True
        met = self.phys.metrics(dist, mt, P_w, B_hz)
        deadline_ok = (met["service_latency_ms"] <= self.phys.d_max_ms) if self.phys.enforce_deadline else True
        energy_ok = (met["total_service_energy_j"] <= float(self.remaining_energy_j)) if self.phys.enforce_energy else True
        if not (cov and deadline_ok and energy_ok):
            raise RuntimeError(f"infeasible joint action executed: node={node} P={P_w} B={B_hz} "
                               f"cov={cov} deadline_ok={deadline_ok} energy_ok={energy_ok} "
                               f"d_coll={met['service_latency_ms']} E={met['total_service_energy_j']}")
        cfg_ref = self.cfg_reference
        cfg_j = cfg_ref.with_overrides(p_tx_w=P_w, bandwidth_hz=B_hz)
        old_cfg = self.cfg
        prev_t = int(self.completed_inference_count)
        prev_d = float(self.cumulative_coll_latency_ms)
        prev_e = float(self.remaining_energy_j)
        try:
            self.cfg = cfg_j
            recs_before = len(self.step_records)
            out = super().step(node)
        finally:
            self.cfg = old_cfg
        new_t = int(self.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid joint service did not increment completed_inference_count: {prev_t}->{new_t}")
        step_rec = self.step_records[-1] if len(self.step_records) > recs_before else {}
        base_rec = self.step_records[-1] if self.step_records else {}
        bound = info["bounds"][node]
        p_lo = float(bound["P_lo"]); b_lo = float(bound["B_lo"])
        scale_p, scale_b = self.phys.scale_factors(bound)
        bounds_compressed = bool((p_lo > P_MIN_W + 1e-12) or (b_lo > B_MIN_HZ + 1e-9))
        u_p = action_meta.get("u_P"); u_b = action_meta.get("u_B")
        if u_p is None:
            u_p, u_b = global_physical_to_norm(P_w, B_hz)
        intended_P, intended_B = global_intended_to_physical(float(u_p), float(u_b))
        projection_flag = bool(abs(P_w - intended_P) > 1e-9 or abs(B_hz - intended_B) > 1e-9)
        if action_meta.get("projection_reason"):
            reason = action_meta["projection_reason"]
        elif bounds_compressed:
            reason = "conditional_feasible_bounds"
        elif projection_flag:
            reason = "tanh_or_bounds"
        else:
            reason = "none"
        energy_after = float(self.remaining_energy_j)
        joint = {
            "selected_mec": int(node), "selected_expert": str(mt),
            "horizontal_distance_m": float(dist),
            "channel_gain_linear": float(met["channel_gain_linear"]),
            "candidate_count": int(info["candidate_count"]),
            "selected_power_w": float(P_w), "selected_bandwidth_hz": float(B_hz),
            "normalized_power_action": float(u_p), "normalized_bandwidth_action": float(u_b),
            "raw_policy_output": action_meta.get("raw_policy_output"),
            "feasible_power_bounds": [float(p_lo), float(P_MAX_W)],
            "feasible_bandwidth_bounds": [float(b_lo), float(B_MAX_HZ)],
            "feasible_power_scale": float(scale_p), "feasible_bandwidth_scale": float(scale_b),
            "resource_constraint_active": bool(bounds_compressed),
            "projection_flag": bool(projection_flag), "projection_reason": str(reason),
            "intended_physical_power_w": float(intended_P), "intended_physical_bandwidth_hz": float(intended_B),
            "uplink_rate_bps": float(met["uplink_rate_bps"]),
            "uplink_latency_ms": float(met["uplink_latency_ms"]),
            "service_latency_ms": float(met["service_latency_ms"]),
            "UAV_compute_latency_ms": float(met["uav_compute_latency_ms"]),
            "MEC_inference_latency_ms": float(met["mec_inference_latency_ms"]),
            "transmission_energy_j": float(met["transmission_energy_j"]),
            "hovering_energy_j": float(met["hovering_energy_j"]),
            "total_service_energy_j": float(met["total_service_energy_j"]),
            "remaining_energy_before_j": float(prev_e), "remaining_energy_j": float(energy_after),
            "payload_bits": float(self.phys.payload_bits), "d_uav_ms": float(phys_d_uav(self)),
            "d_inf_ms": float(met["mec_inference_latency_ms"]),
            "service_latency_increment_ms": float(max(float(self.cumulative_coll_latency_ms) - prev_d, 0.0)),
            "exploration_flag": bool(action_meta.get("exploration_flag", False)),
            "policy_entropy": action_meta.get("policy_entropy"),
            "navigation_action": int(base_rec.get("navigation_action", -1)),
            "step": int(base_rec.get("step", self.step_idx)),
            "action_id": action_meta.get("action_id"),
        }
        self.last_joint_step = joint
        return out


def phys_d_uav(env):
    return float(env.phys.d_uav_ms)


def make_joint_env(device, env_cfg=None):
    """Load frozen K11-A pool/predictors/env configuration and return env+ctx+quality tables."""
    import json
    cfg = json.loads((ROOT / "configs" / "config.json").read_text())
    td = cfg["training_data"]
    qt = k11c.load_expert_quality_tables()
    q_sr = qt["q_sr"]; q_f1 = qt["q_f1"]
    pool = k11c.load_pool_k11(td["pool_version"], device)
    env_cfg0 = base.load_config(str(td["env_config"]))
    norm_raw = json.loads(Path(td["norm_file"]).read_text(encoding="utf-8"))["standardized"]
    norm = {k: (np.asarray(norm_raw[k]["mean"], np.float32), np.asarray(norm_raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}
    ctx = kcenv.PredictorCtx(device, pool)
    env = JointEnv(base.build_deployment_by_map(), device, pool.models, norm, env_cfg0,
                   flops_map=pool.flops, state_e2e_from_pool=True, step_cap=env_cfg0.max_steps)
    env.expert_quality = dict(pool.quality)
    return env, env_cfg0, pool, ctx, q_sr, q_f1, qt


def build_state_joint(env, env_cfg, reward, percept, ctx, q_sr, q_f1):
    """K11-A 159-d state + meta augmented with joint node bounds."""
    s, meta = k11c.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr, q_f1=q_f1)
    info = env.joint_node_info()
    meta = dict(meta)
    meta.update({
        "joint_info": info,
        "joint_node_mask": info["node_mask"].astype(np.float32),
        "joint_p_lo": info["p_lo"].astype(np.float32),
        "joint_b_lo": info["b_lo"].astype(np.float32),
        "feasible_mec_mask": info["node_mask"].astype(np.float32),
    })
    return s, meta


def make_reward():
    return k11c.make_k11_reward()
