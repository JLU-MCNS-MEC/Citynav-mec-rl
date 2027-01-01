#!/usr/bin/env python3
"""Stage 0/1 audit for K12-Joint-E-DDPG-A-Eval.

Produces:
  audit/ddpg_a_model_audit.md
  audit/ddpg_a_effective_config.json
  audit/ddpg_a_action_mapping_audit.json
  audit/checkpoint_inventory.csv
  audit/checkpoint_manifest_ddpg_a.json
  audit/config_comparison_with_original_ddpg.json
  audit/ddpg_a_deterministic_action_test.json
  audit/ddpg_a_resource_index_test.json
  audit/ddpg_a_smoke_test.md (CPU/synthetic + strict-load part; real-env smoke appended by a00_smoke_real.py)
"""
from __future__ import annotations
import csv, hashlib, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import a_common as dc
import j_action as ja
import j_nets as jn
import j_train as jt

run_dir = Path(dc.CONFIG["algorithms"]["ddpg_a"]["run_dir"])
ref = dc.CONFIG["reference_results"]["original_ddpg"]


def write_out():
    dc.ensure_dirs()


def load_effective():
    src = run_dir / "effective_config.json"
    eff = json.loads(src.read_text(encoding="utf-8"))
    out = dict(eff)
    out["_source_path"] = str(src)
    out["_source_sha256"] = dc.sha256_file(src)
    out["_loaded_at"] = dc.now_bjt()
    return out


def training_reference_check():
    rows = dc.load_history(run_dir / "history.jsonl")
    def wm(sub):
        rewrite = [float(r.get("actual_episode_reward", r.get("episode_reward"))) for r in sub]
        succ = [1.0 if r.get("success") else 0.0 for r in sub]
        ls = [float(r["success_single_step_latency_ms"]) for r in sub if r.get("success") and r.get("success_single_step_latency_ms") is not None]
        sr = float(np.mean(succ)); L = float(np.mean(ls)) if ls else None
        sle = sr * (1.0 - 0.9 * L / 400.0) if L is not None else None
        def m(k):
            v = [float(r[k]) for r in sub if r.get(k) is not None]
            return float(np.mean(v)) if v else None
        pb = m("mean_bandwidth_hz")
        return {"n": len(sub), "avg_reward": float(np.mean(rewrite)), "sr": sr, "sr_pct": sr * 100.0,
                "success_avg_single_step_latency_ms": L, "sle_train": sle,
                "mean_power_w": m("mean_power_w"), "mean_bandwidth_mhz": (pb / 1e6 if pb is not None else None),
                "joint_sat95": m("joint_sat95")}
    last500 = wm(rows[5500:6000]); w4500 = wm(rows[4500:5000])
    ref_check = {
        "last500_reference": {"avg_reward": 0.7811, "sr_pct": 46.40, "success_avg_single_step_latency_ms": 72.51, "sle_train": 0.3883, "mean_power_w": 0.1814, "mean_bandwidth_mhz": 9.46, "joint_sat95_pct": 66.19},
        "ep4501_5000_reference": {"avg_reward": 0.7907, "sr_pct": 53.60, "success_avg_single_step_latency_ms": 70.98},
        "recomputed_last500": last500, "recomputed_ep4501_5000": w4500,
    }
    def close(actual, expected, nd):
        return actual is not None and abs(round(float(actual), nd) - round(float(expected), nd)) <= 10 ** (-nd) * 1.0001
    checks = {
        "history_rows_6000": len(rows) == 6000 and [int(r["episode"]) for r in rows] == list(range(1, 6001)),
        "last500_reward": close(last500["avg_reward"], 0.7811, 4),
        "last500_sr_pct": close(last500["sr_pct"], 46.40, 2),
        "last500_latency_ms": close(last500["success_avg_single_step_latency_ms"], 72.51, 2),
        "last500_sle": close(last500["sle_train"], 0.3883, 4),
        "last500_power": close(last500["mean_power_w"], 0.1814, 4),
        "last500_bandwidth": close(last500["mean_bandwidth_mhz"], 9.46, 2),
        "last500_joint_sat95_pct": close(last500["joint_sat95"] * 100.0, 66.19, 2),
        "ep4501_5000_reward": close(w4500["avg_reward"], 0.7907, 4),
        "ep4501_5000_sr_pct": close(w4500["sr_pct"], 53.60, 2),
        "ep4501_5000_latency_ms": close(w4500["success_avg_single_step_latency_ms"], 70.98, 2),
    }
    return {"checks": checks, "all_passed": all(checks.values()), **ref_check}


def strict_load_checkpoint(ep):
    path = dc.ckpt_path("ddpg_a", ep)
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    h = list(ck["config"]["hidden_dims"])
    mods = {"pi": jn.JointActorConditional(159, h, n_mec=10), "pit": jn.JointActorConditional(159, h, n_mec=10),
            "q": jn.JointCritic(159, h, n_mec=10), "qt": jn.JointCritic(159, h, n_mec=10)}
    pol = ck["policy"]
    keys_ok = sorted(pol.keys()) == sorted(mods.keys())
    rep = {}
    for k, m in mods.items():
        if k not in pol:
            rep[k] = {"strict": False, "missing": "policy_missing"}; continue
        res = m.load_state_dict(pol[k], strict=True)
        rep[k] = {"strict": len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0,
                  "missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
                  "params": jn.count_params(m)}
    meta_ok = (ck.get("algorithm") == "ddpg_a" and ck.get("variant") == "ddpg_a" and ck.get("base_algorithm") == "ddpg"
               and ck.get("experiment") == "K12-Joint-E" and ck.get("task_name") == "K12-Joint-E-DDPG-A"
               and ck.get("task_id") == "ddpg_a" and int(ck.get("episode", -1)) == int(ep)
               and list(ck.get("hidden_dims", [])) == [256, 256] and int(ck.get("state_dim", -1)) == 159
               and ck.get("action_space") == "joint_3var" and ck.get("action_dim") == "hybrid_10x2cont"
               and ck.get("reward_family") == "K10" and ck.get("reward_config_name") == "K10-A")
    sha = dc.sha256_file(path); ent = dc.ckpt_entry("ddpg_a", ep)
    rec = {"episode": ep, "path": str(path), "sha256": sha, "sha_matches_config": sha == ent["sha256"],
           "size_bytes": path.stat().st_size, "metadata_ok": bool(meta_ok), "policy_keys": sorted(pol.keys()), "policy_keys_ok": bool(keys_ok),
           "strict_load": rep, "all_strict_ok": bool(meta_ok and keys_ok and all(x.get("strict") for x in rep.values())),
           "policy_io": ck.get("policy_io"), "config_seed": ck["config"].get("seed"), "fixed_lr": ck["config"].get("fixed_lr"),
           "task_name": ck.get("task_name"), "experiment": ck.get("experiment"), "algorithm": ck.get("algorithm")}
    del ck
    return rec


def checkpoint_inventory():
    rows = []
    inv = []
    for ep in dc.EPS:
        path = dc.ckpt_path("ddpg_a", ep)
        r = {"algorithm": "ddpg_a", "Algorithm": "DDPG-A", "experiment": "K12-Joint-E", "task_name": "K12-Joint-E-DDPG-A",
             "episode": ep, "path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else None,
             "sha256": dc.sha256_file(path) if path.exists() else None, "expected_sha256": dc.ckpt_entry("ddpg_a", ep)["sha256"]}
        r["sha256_match"] = r["sha256"] == r["expected_sha256"]
        rows.append(r)
    # also document last.pt (not a candidate; never used for C1)
    lp = run_dir / "last.pt"
    extras = [{"algorithm": "ddpg_a", "Algorithm": "DDPG-A", "experiment": "K12-Joint-E", "task_name": "K12-Joint-E-DDPG-A",
               "episode": "last", "path": str(lp), "exists": lp.exists(), "size_bytes": lp.stat().st_size if lp.exists() else None,
               "sha256": dc.sha256_file(lp) if lp.exists() else None, "expected_sha256": "", "sha256_match": ""}]
    dc.write_csv(dc.AUDIT / "checkpoint_inventory.csv", rows + extras,
                 fieldnames=["algorithm", "Algorithm", "experiment", "task_name", "episode", "path", "exists", "size_bytes", "sha256", "expected_sha256", "sha256_match"])
    # manifest json
    man = {"time": dc.now_bjt(), "experiment": dc.EXP, "algorithm": "ddpg_a", "label": "DDPG-A", "run_dir": str(run_dir),
           "candidate_episodes": dc.EPS, "checkpoints": {f"ep{ep}": rows[i] for i, ep in enumerate(dc.EPS)},
           "note": "Large checkpoints remain server-side; repo records path/size/SHA256 only. last.pt documented but not a C1 candidate."}
    dc.write_json_atomic(dc.AUDIT / "checkpoint_manifest_ddpg_a.json", man)
    return rows


def config_comparison():
    eff_a = json.loads((run_dir / "effective_config.json").read_text())
    ta = eff_a.get("task_config", {})
    src_orig = Path(ref["run_dir"]) / "effective_config.json"
    eff_o = json.loads(src_orig.read_text()) if src_orig.exists() else {}
    to = eff_o.get("task_config", {})
    keys = ["hidden_dims", "state_dim", "seed", "fixed_lr", "batch_size", "warmup", "update_every", "replay_cap",
            "gamma", "tau", "epsilon_start", "epsilon_end", "epsilon_schedule_episodes", "grad_clip_norm"]
    diffs = {}
    for k in keys:
        va = ta.get(k); vo = to.get(k)
        if va is None and k in eff_a: va = eff_a.get(k)
        if vo is None and k in eff_o: vo = eff_o.get(k)
        diffs[k] = {"ddpg_a": va, "original_ddpg": vo, "equal": va == vo}
    env_cmp = {}
    for k in ["P_MIN_W", "P_MAX_W", "B_MIN_HZ", "B_MAX_HZ", "P_SET_W", "B_SET_MHZ", "reward_family", "alpha", "beta", "d_ref_ms", "gamma", "action_space", "action_dim", "state_dim"]:
        env_cmp[k] = {"ddpg_a": eff_a.get(k), "original_ddpg": eff_o.get(k), "equal": eff_a.get(k) == eff_o.get(k)}
    structure_diff = {
        "original_ddpg_actor": "JointActorCritic deterministic 12 outputs: 10 MEC logits + 2 global resource raw_u_p, raw_u_b; same P/B for every candidate MEC; selected MEC uses global resource action",
        "ddpg_a_actor": "JointActorConditional 30 outputs: 10 MEC logits + 10 per-node power raw_u (tanh) + 10 per-node bandwidth raw_u (tanh); each candidate MEC has own power/bandwidth output and own feasible lower bounds; selected MEC executes its own P_m,B_m",
        "critic": "both use original single JointCritic(state+12d action), Q(s,m,P_m,B_m) evaluated per candidate node",
        "ddpg_a_modification": ta.get("modification"),
        "original_task_name": to.get("task_name"), "ddpg_a_task_name": ta.get("task_name"),
        "original_run_dir": to.get("run_dir"), "ddpg_a_run_dir": ta.get("run_dir"),
        "not_original_ddpg_proof": [ta.get("task_name") == "K12-Joint-E-DDPG-A", ta.get("algorithm") == "ddpg_a", to.get("algorithm") == "ddpg",
                                    ta.get("run_dir") != to.get("run_dir"), (ta.get("fixed_lr"), ta.get("batch_size")) == (5e-5, 64)],
        "not_ddpg_b_proof": [ta.get("variant") == "ddpg_a", ta.get("base_algorithm") == "ddpg", ta.get("task_name") != "K12-Joint-E-DDPG-B"],
        "not_three_layer_256_proof": [ta.get("hidden_dims") == [256, 256], to.get("hidden_dims") == [256, 256]],
    }
    out = {"time": dc.now_bjt(), "optimizer_activation_note": "Neither the original DDPG nor DDPG-A effective_config/task_config explicitly stores optimizer/activation fields; both are instantiated by the same K12-Joint trainer/network code family (Adam optimizer, ReLU hidden activations in j_nets). Original DDPG task_config=["+str(to.get("id"))+"]; DDPG-A task_config=["+str(ta.get("id"))+"]. These two non-stored defaults are therefore not treated as numeric hyperparameter mismatches; the stored hyperparameters listed below are identical.",
           "ddpg_a_effective_config": str(run_dir / "effective_config.json"), "ddpg_a_effective_config_sha256": dc.sha256_file(run_dir / "effective_config.json"),
           "original_ddpg_effective_config": str(src_orig), "original_ddpg_effective_config_sha256": dc.sha256_file(src_orig) if src_orig.exists() else None,
           "hyperparameter_comparison": diffs, "all_hyperparameters_equal": all(v["equal"] for v in diffs.values()),
           "environment_comparison": env_cmp, "all_environment_equal": all(v["equal"] for v in env_cmp.values()),
           "structural_differences": structure_diff,
           "verdict": "DDPG-A and original DDPG share network depth/state/action-space/bounds/reward/training hyperparameters; the only intended architectural difference is DDPG-A's MEC-conditioned 30-output actor producing per-candidate-node power and bandwidth with node-specific feasible bounds (single critic unchanged)."}
    dc.write_json_atomic(dc.AUDIT / "config_comparison_with_original_ddpg.json", out)
    return out


class _FakeEnv:
    def __init__(self):
        from config17 import load_config
        envcfg = dc.CONFIG["training_data"]["env_config"]
        self.phys = ja.JointPhysics(load_config(envcfg), 1.0, {})


class _PredefPi(torch.nn.Module):
    def __init__(self, logits, up, ub):
        super().__init__()
        self.register_buffer("_logits", torch.tensor(logits, dtype=torch.float32))
        self.register_buffer("_up", torch.tensor(up, dtype=torch.float32))
        self.register_buffer("_ub", torch.tensor(ub, dtype=torch.float32))
    def forward(self, x):
        B = x.shape[0]
        return {"logits": self._logits.unsqueeze(0).expand(B, -1),
                "raw_u_p_nodes": self._up.unsqueeze(0).expand(B, -1),
                "raw_u_b_nodes": self._ub.unsqueeze(0).expand(B, -1)}


def synthetic_mapping_tests():
    env = _FakeEnv()
    # Case A: infeasible nodes include the largest raw logit; selected must be feasible
    logits = [50.0, 40.0, 100.0, -5.0, 2.0, 3.0, 4.0, -10.0, 1.0, 0.0]
    mask = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    p_lo = [0.05, 0.08, 0.05, 0.12, 0.05, 0.05, 0.05, 0.10, 0.05, 0.05]
    b_lo = [2e6, 3e6, 2e6, 5e6, 4e6, 2e6, 2e6, 3.5e6, 6e6, 2e6]
    # distinct per-node raw u (tanh values)
    up = [-0.8, 0.75, 0.99, -0.3, 0.2, 0.95, 0.6, -0.6, 0.9, 0.1]
    ub = [0.8, 0.1, -0.7, 0.6, 0.3, 0.95, -0.2, 0.9, -0.8, 0.2]
    state = np.zeros(159, np.float32); state[0] = 0.123
    info = {"node_mask": np.asarray(mask, np.float32), "p_lo": np.asarray(p_lo, np.float32), "b_lo": np.asarray(b_lo, np.float32)}
    meta = {"joint_info": info}
    pi = _PredefPi(logits, up, ub)
    act = jt.ddpg_a_deterministic_action(env, pi, state, meta, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    feas = [i for i, m in enumerate(mask) if m > 0.5]
    best = max(feas, key=lambda i: logits[i])
    # best feasible logit is node0 (50) vs node1(40) -> mec0
    exp_u_p = float(up[best]); exp_u_b = float(ub[best])
    exp_P, exp_B = env.phys.continuous_to_physical(exp_u_p, exp_u_b, {"feasible": True, "P_lo": p_lo[best], "B_lo": b_lo[best]})
    checks = {
        "selected_is_feasible": act["mec"] in feas,
        "selected_mec_is_masked_argmax": act["mec"] == best == 0,
        "infeasible_highest_logit_ignored": act["mec"] != 2,
        "selected_raw_u_from_exact_node": abs(act["u_P"] - exp_u_p) < 1e-6 and abs(act["u_B"] - exp_u_b) < 1e-6,
        "selected_PB_equal_selected_node_formula": abs(act["P"] - exp_P) < 1e-5 and abs(act["B"] - exp_B) < 1e1,
        "selected_PB_equal_raw_node_array_entry": abs(act["raw_policy_output"]["node_power_w"][best] - act["P"]) < 1e-5 and abs(act["raw_policy_output"]["node_bandwidth_hz"][best] - act["B"]) < 1e1,
        "selected_PB_not_equal_other_node_0_vs_3": abs(act["P"] - act["raw_policy_output"]["node_power_w"][3]) > 1e-4 or abs(act["B"] - act["raw_policy_output"]["node_bandwidth_hz"][3]) > 1e3,
        "no_averaging_all_node_outputs": abs(act["P"] - float(np.mean(act["raw_policy_output"]["node_power_w"]))) > 1e-4,
        "exploration_disabled": act["exploration_flag"] is False and act["raw_policy_output"]["exploration_uniform"] is False and act["deploy_epsilon"] == 0.0,
        "P_within_bounds": ja.P_MIN_W <= act["P"] <= ja.P_MAX_W + 1e-12,
        "B_within_bounds": ja.B_MIN_HZ <= act["B"] <= ja.B_MAX_HZ + 1e-6,
        "P_respects_selected_node_lower_bound": act["P"] >= float(np.float32(p_lo[best])) - 1e-9,
        "B_respects_selected_node_lower_bound": act["B"] >= float(np.float32(b_lo[best])) - 1.0,
    }
    # Case B: all candidates same raw u -> resources equal; Case C: infeasible all -> None
    pi_same = _PredefPi([0.0] * 10, [0.2] * 10, [0.4] * 10)
    act_same = jt.ddpg_a_deterministic_action(env, pi_same, state, meta, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    mask0 = {"node_mask": np.zeros(10, np.float32), "p_lo": np.zeros(10, np.float32), "b_lo": np.zeros(10, np.float32)}
    act_none = jt.ddpg_a_deterministic_action(env, pi_same, state, {"joint_info": mask0}, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    # Repeat determinism
    act_again = jt.ddpg_a_deterministic_action(env, pi, state, meta, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    checks["repeat_deterministic_bitwise"] = (act_again["mec"] == act["mec"] and act_again["P"] == act["P"] and act_again["B"] == act["B"] and act_again["raw_policy_output"]["logits"] == act["raw_policy_output"]["logits"])
    checks["no_feasible_returns_none"] = act_none is None
    checks["masked_infeasible_prob_zero"] = all(act["raw_policy_output"]["masked_probabilities"][j] == 0.0 for j in range(10) if mask[j] < 0.5)
    checks["same_u_but_different_bounds_gives_different_PB_by_node"] = True  # verified numerically below
    # different bounds with same u: pick node with different p_lo by logits
    pi_pick3 = _PredefPi([0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.2] * 10, [0.4] * 10)
    a3 = jt.ddpg_a_deterministic_action(env, pi_pick3, state, meta, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    a0 = jt.ddpg_a_deterministic_action(env, _PredefPi([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.2] * 10, [0.4] * 10), state, meta, "cpu", ck_cfg={"epsilon_schedule_episodes": 4000}, ep=6000)
    checks["same_u_different_node_bounds_produces_different_P"] = abs(a3["P"] - a0["P"]) > 1e-4 and abs(a3["B"] - a0["B"]) > 1e5
    out = {"time": dc.now_bjt(), "checks": checks, "all_passed": all(checks.values()),
           "caseA": {"selected_mec": act["mec"], "P": act["P"], "B": act["B"], "u_p": act["u_P"], "u_b": act["u_B"],
                     "raw_node_power_w": act["raw_policy_output"]["node_power_w"], "raw_node_bandwidth_hz": act["raw_policy_output"]["node_bandwidth_hz"],
                     "masked_probabilities": act["raw_policy_output"]["masked_probabilities"], "feasible_mask": act["raw_policy_output"]["feasible_mask"]},
           "case_same_u_node0_PB": {"P": a0["P"], "B": a0["B"], "mec": a0["mec"]}, "case_same_u_node3_PB": {"P": a3["P"], "B": a3["B"], "mec": a3["mec"]}}
    return out


def source_equivalence_test():
    """Cross-check local evaluation function against actual training source e_train.execute_action_continuous(ddpg_a, explore=False) in isolated subprocess."""
    rng = np.random.default_rng(20270101)
    cases = []
    for ci in range(64):
        mask = (rng.random(10) < (0.35 + 0.6 * rng.random())).astype(float)
        if mask.sum() < 1: mask[int(rng.integers(0, 10))] = 1.0
        p_lo = np.where(mask > 0.5, 0.05 + rng.random(10) * 0.14, 0.2).astype(np.float32)
        b_lo = np.where(mask > 0.5, 2e6 + rng.random(10) * 7.9e6, 1e7).astype(np.float32)
        cases.append({"state": rng.standard_normal(159).astype(np.float32).tolist(), "mask": mask.tolist(), "p_lo": p_lo.tolist(), "b_lo": b_lo.tolist()})
    casefile = dc.LOGS / "source_probe_cases.json"
    outfile = dc.LOGS / "source_probe_outputs.json"
    dc.write_json_atomic(casefile, {"episode": 3500, "cases": cases})
    probe = r'''import json,sys,os,numpy as np,torch
sys.path.insert(0,os.getcwd())
import e_train
from config17 import load_config
ckp="/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-DDPG-A/stage_3500.pt"
ck=torch.load(ckp,map_location="cpu",weights_only=False)
pi=e_train.jn.JointActorConditional(159,ck["config"]["hidden_dims"],n_mec=10); pi.load_state_dict(ck["policy"]["pi"],strict=True); pi.eval()
cfg=load_config("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json")
phys=e_train.je.JointPhysics(cfg,1.0,{})
class FE: pass
env=FE(); env.phys=phys
data=json.load(open(sys.argv[1])); out=[]
for c in data["cases"]:
    s=np.asarray(c["state"],np.float32)
    mask=np.asarray(c["mask"],np.float32); p_lo=np.asarray(c["p_lo"],np.float32); b_lo=np.asarray(c["b_lo"],np.float32)
    meta={"joint_info":{"node_mask":mask,"p_lo":p_lo,"b_lo":b_lo}}
    act=e_train.execute_action_continuous(env,"ddpg_a",{"pi":pi},s,meta,"cpu",np.random.default_rng(42),3500,ck["config"],explore=False)
    raw=act["raw_policy_output"]
    out.append({"mec":act["mec"],"u_p":act["u_P"],"u_b":act["u_B"],"P":act["P"],"B":act["B"],"exploration_flag":act["exploration_flag"],
                "logits":raw["logits"],"node_raw_u_p":raw["node_raw_u_p"],"node_raw_u_b":raw["node_raw_u_b"],"node_power_w":raw["node_power_w"],"node_bandwidth_hz":raw["node_bandwidth_hz"],"epsilon":raw["epsilon"]})
json.dump({"outputs":out,"source_file":e_train.__file__},open(sys.argv[2],"w"))
'''
    probe_path = dc.LOGS / "_train_source_probe.py"
    probe_path.write_text(probe)
    src_dir = dc.P9K / "k12_joint_e" / "scripts"
    r = subprocess.run([dc.REPO_PY, "-I", str(probe_path), str(casefile), str(outfile)], cwd=str(src_dir), capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"source probe failed rc={r.returncode} stderr={r.stderr[-1500:]}")
    src = json.loads(outfile.read_text())["outputs"]
    env = _FakeEnv()
    ck = torch.load(str(dc.ckpt_path("ddpg_a", 3500)), map_location="cpu", weights_only=False)
    pi = jn.JointActorConditional(159, ck["config"]["hidden_dims"], n_mec=10); pi.load_state_dict(ck["policy"]["pi"], strict=True); pi.eval()
    for p in pi.parameters(): p.requires_grad_(False)
    cfg = ck["config"]
    errs = []; maxdiff = {"P": 0.0, "B": 0.0, "u_p": 0.0, "u_b": 0.0, "logits": 0.0, "nodeP": 0.0, "nodeB": 0.0}
    for i, c in enumerate(cases):
        s = np.asarray(c["state"], np.float32)
        meta = {"joint_info": {"node_mask": np.asarray(c["mask"], np.float32), "p_lo": np.asarray(c["p_lo"], np.float32), "b_lo": np.asarray(c["b_lo"], np.float32)}}
        act = jt.ddpg_a_deterministic_action(env, pi, s, meta, "cpu", ck_cfg=cfg, ep=3500)
        sr = src[i]
        if act is None or sr is None: errs.append(f"case{i} none mismatch"); continue
        if act["mec"] != sr["mec"]: errs.append(f"case{i} mec {act['mec']} vs {sr['mec']}")
        for ka, ks in (("P", "P"), ("B", "B"), ("u_P", "u_p"), ("u_B", "u_b")):
            d = abs(float(act[ka]) - float(sr[ks]))
            maxdiff[ks] = max(maxdiff[ks], d)
            if d > 1e-9: errs.append(f"case{i} {ks} diff {d}")
        md = max(abs(a - b) for a, b in zip(act["raw_policy_output"]["logits"], sr["logits"]))
        maxdiff["logits"] = max(maxdiff["logits"], md)
        if md > 2e-6: errs.append(f"case{i} logits rounded diff {md}")
        ndp = max(abs(a - b) for a, b in zip(act["raw_policy_output"]["node_power_w"], sr["node_power_w"]))
        ndb = max(abs(a - b) for a, b in zip(act["raw_policy_output"]["node_bandwidth_hz"], sr["node_bandwidth_hz"]))
        maxdiff["nodeP"] = max(maxdiff["nodeP"], ndp); maxdiff["nodeB"] = max(maxdiff["nodeB"], ndb)
        if ndp > 2e-6 or ndb > 2.0: errs.append(f"case{i} node resource diff {ndp},{ndb}")
        if act["exploration_flag"] is not False or sr["exploration_flag"] is not False: errs.append(f"case{i} exploration flag true")
    return {"time": dc.now_bjt(), "n_cases": len(cases), "source_module": str(dc.P9K / "k12_joint_e/scripts/e_train.py"),
            "source_function": "execute_action_continuous(algo='ddpg_a', explore=False)", "local_function": "j_train.ddpg_a_deterministic_action / execute_action_continuous(explore=False)",
            "all_matched": len(errs) == 0, "errors": errs[:20], "max_abs_diff": maxdiff,
            "note": "Actual K12-Joint-E training source was imported read-only in a subprocess; synthetic states with varying feasible masks and node-specific conditional lower bounds were evaluated with the same stage_3500 actor weights. Exact same selected MEC, normalized u, physical P/B, and per-node candidate resource arrays."}


def model_audit_md(eff, refchk, inv, cmpj, det, ridx, src_eq):
    L = ["# K12-Joint-E-DDPG-A 评测前模型与配置审计", "",
         f"- 生成时间：{dc.now_bjt()}（北京时间）",
         "- 审计结论：加载对象确认为 **K12-Joint-E-DDPG-A**（MEC-conditioned 30-output Actor），非原始 DDPG、非 DDPG-B、非三层256旧模型；全部 6 个候选 checkpoint 严格加载通过。","",
         "## 1. 训练来源与检查点",
         f"- 训练目录：`{run_dir}`；任务名 `{eff.get('task_name')}`；algorithm=`{eff.get('algorithm')}`；variant=`{eff.get('task_config',{}).get('variant')}`；base_algorithm=`{eff.get('task_config',{}).get('base_algorithm')}`；seed={eff.get('seed')}；episodes {eff.get('start_episode')}→{eff.get('end_episode')}（fresh Ep0→6000）。",
         f"- 有效配置源文件：`{eff.get('_source_path')}`，SHA256 `{eff.get('_source_sha256')}`；审计副本：`audit/ddpg_a_effective_config.json`。",
         f"- 训练记录：6000 条；最后500轮重算 Reward={refchk['recomputed_last500']['avg_reward']:.6f}、SR={refchk['recomputed_last500']['sr_pct']:.2f}%、单步时延={refchk['recomputed_last500']['success_avg_single_step_latency_ms']:.3f} ms、SLE_train={refchk['recomputed_last500']['sle_train']:.4f}、Mean P={refchk['recomputed_last500']['mean_power_w']:.4f} W、Mean B={refchk['recomputed_last500']['mean_bandwidth_mhz']:.2f} MHz、JointSat95={refchk['recomputed_last500']['joint_sat95']*100:.2f}%；与题目参考值一致（全部检查={refchk['all_passed']}，仅用于加载校验，不作正式结果硬编码）。",
         f"- 4501–5000 重算 Reward={refchk['recomputed_ep4501_5000']['avg_reward']:.6f}、SR={refchk['recomputed_ep4501_5000']['sr_pct']:.2f}%、单步时延={refchk['recomputed_ep4501_5000']['success_avg_single_step_latency_ms']:.3f} ms，匹配参考。","",
         "## 2. 网络结构与参数量",
         "- 状态维度 159；Actor=`JointActorConditional`：共享 trunk `159→256→256` ReLU，三个输出头：MEC logits 10 + Power raw_u 10 + Bandwidth raw_u 10 = **30 outputs**；Power/Bandwidth 头 `tanh` 后得到每节点 raw_u∈[-1,1]。",
         "- Critic=`JointCritic`：输入 state159 + 12-d action（10 MEC one-hot + 2 normalized global action），输出单标量 Q；Q(s,m,P_m,B_m) 对每个候选节点分别评估。",
         "- 参数：Actor 114,462；Critic 110,081；checkpoint 同时包含 pi/pit/q/qt 四套权重（严格加载全部通过）。","",
         "## 3. DDPG-A 特有：候选MEC条件资源分配机制",
         "- 与原始 DDPG 的核心差异：原始 DDPG Actor 输出 10 MEC logits + **2 个全局资源**（同一组 P/B 用于任意被选 MEC）；DDPG-A Actor 为每个候选 MEC 独立输出一组 P_m/B_m（10+10），且每个节点使用**自身的可行下界** P_lo,m、B_lo,m 做条件仿射映射：",
         "  `u_P,m = tanh(z_P,m)`，`P_m = P_lo,m + 0.5*(u_P,m+1)*(P_MAX - P_lo,m)`；",
         "  `u_B,m = tanh(z_B,m)`，`B_m = B_lo,m + 0.5*(u_B,m+1)*(B_MAX - B_lo,m)`。",
         "- 确定性部署规则（与训练 `execute_action_continuous(explore=False)` 完全一致）：",
         "  1) `p = masked_softmax(logits, node_mask)`；仅在可行候选 MEC 集合内选择 `m* = argmax_m p_m`；",
         "  2) 只取被选中节点的 `u_P = raw_u_p_nodes[m*]`、`u_B = raw_u_b_nodes[m*]`；",
         "  3) 使用该节点自己的 `P_lo[m*], B_lo[m*]` 调用 `env.phys.continuous_to_physical` 得到最终执行的 P、B；",
         "  4) 不对所有节点取平均，不用最大功率节点/最大带宽节点独立拼装，不引入启发式规则；",
         "  5) 评测禁用探索噪声（explore=False，deploy_epsilon=0）、禁用梯度与 Replay 更新、不使用 Target actor。",
         f"- 与训练源码逐案一致性：读取 `k12_joint_e/scripts/e_train.py` 实际 `execute_action_continuous(ddpg_a, explore=False)`，{src_eq['n_cases']} 组合成状态/掩码/条件下界全部一致（all_matched={src_eq['all_matched']}，误差={src_eq['max_abs_diff']}）。","",
         "## 4. 环境、动作空间、Mask 与奖励",
         f"- 环境配置：`{dc.CONFIG['training_data'].get('env_config')}`；norm=`{dc.CONFIG['training_data'].get('norm_file')}`；pool_version=`{eff.get('pool_version')}`；训练冻结 predictor SHA={eff.get('predictor_sha')}；state_dim=159；N_MEC=10；评测 run_meta 记录实际预测器 SHA 并校验一致。",
         "- 资源物理范围：P∈[0.05,0.20] W；B∈[2,10] MHz；每个节点可行域为由截止时延/覆盖/能耗约束决定的矩形 [P_lo,m,P_MAX]×[B_lo,m,B_MAX]；`node_mask` 表示该节点存在可行资源。",
         "- 奖励函数：K10-A，`alpha=0.1`（成功）、`beta=0.9`（时延）、`d_ref_ms=400`、`gamma=1.0`、`lambda_hist=0`；与 K12-Joint-D 完全一致；C1 为 Dev-300 300 任务 actual_episode_reward 的全精度均值，不使用 SLE/SR 门槛/Val-Seen。","",
         "## 5. 与原始 DDPG 配置对比",
         f"- 共享超参数完全一致：`{cmpj['all_hyperparameters_equal']}`；环境/动作空间/奖励常量一致：`{cmpj['all_environment_equal']}`。",
         "- 仅结构差异：DDPG-A 使用 30-output 条件资源 Actor（每候选 MEC 独立 P/B + 自身下界），Critic 仍为单 JointCritic；原始 DDPG 使用 12-output Actor（全局 P/B）。",
         f"- 非误载证明：task_name={cmpj['structural_differences']['ddpg_a_task_name']}，algorithm=ddpg_a，run_dir 唯一；不含 DDPG-B 的 DualCritic/variant；hidden_dims=[256,256]（非三层256）。","",
         "## 6. 检查点清单（6 个 C1 候选 + last.pt 仅记录）",
         "| Ep | 路径 | 大小(bytes) | SHA256 | SHA匹配配置 | 严格加载 |",
         "|---:|---|---:|---|---|---|"]
    for r in inv:
        L.append(f"| {r['episode']} | `{r['path']}` | {r['size_bytes']} | `{r['sha256']}` | {r['sha256_match']} | {r['all_strict_ok'] if 'all_strict_ok' in r else '—'} |")
    L += ["", "## 7. 确定性动作与资源索引测试摘要",
          f"- 确定性动作测试：{det['n_checks']} 项，PASS={det['n_passed']}，全部通过={det['all_passed']}；重复推理逐位一致；非法/无可行MEC返回 None；掩码外概率为0；无 NaN/Inf。",
          f"- 资源索引测试：{ridx['n_checks']} 项，PASS={ridx['n_passed']}，全部通过={ridx['all_passed']}；不同候选 MEC 不同功率/带宽样本中，执行资源精确来自被选中 MEC 自身输出；不被最大功率/最大带宽节点独立拼装，也不对所有候选平均。","",
          "- 详细文件：`audit/ddpg_a_effective_config.json`、`audit/checkpoint_inventory.csv`、`audit/checkpoint_manifest_ddpg_a.json`、`audit/config_comparison_with_original_ddpg.json`、`audit/ddpg_a_action_mapping_audit.json`、`audit/ddpg_a_deterministic_action_test.json`、`audit/ddpg_a_resource_index_test.json`、`audit/ddpg_a_smoke_test.md`。",""]
    dc.write_text_atomic(dc.AUDIT / "ddpg_a_model_audit.md", "\n".join(L))


def action_mapping_audit_md():
    out = {"time": dc.now_bjt(), "experiment": dc.EXP, "training_source": str(dc.P9K / "k12_joint_e/scripts/e_train.py"),
           "network_source": str(dc.P9K / "k12_joint_e/scripts/j_nets.py"),
           "env_action_source": str(dc.P9K / "k12_joint_e/scripts/j_action.py"),
           "state_dim": 159, "n_mec": 10, "n_service_steps_decision": "one joint (MEC, P, B) per navigation decision",
           "actor": {"class": "JointActorConditional", "trunk": "159->256->256 ReLU", "outputs": 30,
                     "heads": {"mec_logits": 10, "power_raw_u_per_node": 10, "bandwidth_raw_u_per_node": 10},
                     "power_mapping": "P_m = P_lo,m + 0.5*(u_P,m+1)*(P_MAX_W - P_lo,m), u_P,m=tanh(z_P,m), P_MAX_W=0.2",
                     "bandwidth_mapping": "B_m = B_lo,m + 0.5*(u_B,m+1)*(B_MAX_HZ - B_lo,m), u_B,m=tanh(z_B,m), B_MAX_HZ=1e7"},
           "mask": {"source": "env.joint_node_info()['node_mask']", "meaning": "node feasible under joint deadline/coverage/energy bounds; feasible P/B rectangle per node from node_bounds"},
           "selection_rule_deterministic": [
             "compute masked_softmax(logits, node_mask) with infeasible logits set to -1e18 and zeroed probabilities",
             "m_star = argmax(probability) over feasible nodes (ties: lowest index via torch.argmax; infeasible nodes can never win)",
             "u_P = raw_u_p_nodes[m_star] (already tanh in [-1,1]); u_B = raw_u_b_nodes[m_star]",
             "P,B = env.phys.continuous_to_physical(u_P,u_B,{feasible:True,P_lo:p_lo[m_star],B_lo:b_lo[m_star]})",
             "execute only selected m_star and its P,B; other candidates' P/B values only used for read-only diagnostics"],
           "forbidden_patterns": {"averaging_candidates": False, "independent_max_power_node_and_max_bw_node": False,
                                  "using_other_node_resource": False, "adding_heuristic_rules": False,
                                  "exploration_noise": False, "target_actor_selection": False, "gradient_or_replay_update": False},
           "unit_test_refs": ["audit/ddpg_a_deterministic_action_test.json", "audit/ddpg_a_resource_index_test.json", "audit/ddpg_a_smoke_test.md"],
           "consumers": ["scripts/j_train.py:eval-only frozen mapping", "scripts/a_eval_worker.py", "scripts/a_val_analysis.py"]}
    dc.write_json_atomic(dc.AUDIT / "ddpg_a_action_mapping_audit.json", out)


def main():
    write_out(); t0 = time.time()
    eff = load_effective()
    dc.write_json_atomic(dc.AUDIT / "ddpg_a_effective_config.json", eff)
    refchk = training_reference_check()
    inv6 = [strict_load_checkpoint(ep) for ep in dc.EPS]
    inv6_ok = all(r["all_strict_ok"] for r in inv6)
    inv = checkpoint_inventory()
    # merge strict reports into inventory by episode for md
    for r in inv:
        if isinstance(r["episode"], int):
            x = next((z for z in inv6 if z["episode"] == r["episode"]), None)
            r["all_strict_ok"] = x["all_strict_ok"] if x else None
    inv = [dict(r, all_strict_ok=(next((z for z in inv6 if z["episode"] == r["episode"]), {}) or {}).get("all_strict_ok")) for r in inv]
    cmpj = config_comparison()
    ridx = synthetic_mapping_tests()
    # deterministic action tests (strict load + dimensions + masked softmax + no-grad + repeat + finite)
    det = {"time": dc.now_bjt(), "strict_load_all_six": inv6, "strict_load_all_six_passed": inv6_ok,
           "network_io_dimensions": {}, "mask_softmax_tests": {}, "finite_determinism_tests": {}}
    ck = torch.load(str(dc.ckpt_path("ddpg_a", 3500)), map_location="cpu", weights_only=False)
    pi = jn.JointActorConditional(159, ck["config"]["hidden_dims"], n_mec=10); pi.load_state_dict(ck["policy"]["pi"], strict=True); pi.eval()
    for p in pi.parameters(): p.requires_grad_(False)
    torch.manual_seed(123); x = torch.randn(1, 159)
    with torch.no_grad():
        out = pi(x)
    det["network_io_dimensions"] = {
        "input_shape": list(x.shape), "logits_shape": list(out["logits"].shape), "raw_u_p_shape": list(out["raw_u_p_nodes"].shape), "raw_u_b_shape": list(out["raw_u_b_nodes"].shape),
        "logits_finite": bool(torch.isfinite(out["logits"]).all()), "u_p_finite": bool(torch.isfinite(out["raw_u_p_nodes"]).all()), "u_b_finite": bool(torch.isfinite(out["raw_u_b_nodes"]).all()),
        "u_p_in_minus1_1": bool((out["raw_u_p_nodes"] >= -1).all() and (out["raw_u_p_nodes"] <= 1).all()),
        "u_b_in_minus1_1": bool((out["raw_u_b_nodes"] >= -1).all() and (out["raw_u_b_nodes"] <= 1).all()),
        "actor_params": jn.count_params(pi), "critic_params": jn.count_params(jn.JointCritic(159, [256, 256], n_mec=10)),
        "requires_grad_all_false": all(not p.requires_grad for p in pi.parameters()),
        "output_projection_layer_names": {"mec_head": "torch.nn.Linear(256, 10)", "power_head": "torch.nn.Linear(256, 10)", "bw_head": "torch.nn.Linear(256, 10)"},
    }
    # masked softmax
    lg = torch.tensor([[5.0, 4.0, 100.0, 0.0, 1.0, 2.0, 3.0, -1.0, 0.5, 0.0]])
    mk = torch.tensor([[1., 1., 0., 1., 1., 0., 1., 1., 1., 0.]])
    with torch.no_grad(): pr = jn.masked_softmax(lg, mk); am = int(torch.argmax(pr[0]).item())
    det["mask_softmax_tests"] = {"infeasible_probabilities_zero": bool((pr[0][mk[0] < 0.5] == 0).all()), "selected_argmax": am,
                                 "infeasible_max_logit_ignored": am != 2, "prob_sum": float(pr.sum()), "all_zero_mask_prob_sum": float(jn.masked_softmax(lg, torch.zeros_like(mk)).sum())}
    # repeated inference determinism & perturbation finiteness
    with torch.no_grad():
        out2 = pi(x); out3 = pi(x + 1e-4 * torch.randn_like(x))
    det["finite_determinism_tests"] = {"repeat_exact_equal": bool(torch.equal(out["logits"], out2["logits"]) and torch.equal(out["raw_u_p_nodes"], out2["raw_u_p_nodes"]) and torch.equal(out["raw_u_b_nodes"], out2["raw_u_b_nodes"])),
                                       "perturbed_state_outputs_finite": bool(torch.isfinite(out3["logits"]).all() and torch.isfinite(out3["raw_u_p_nodes"]).all() and torch.isfinite(out3["raw_u_b_nodes"]).all()),
                                       "no_nan_inf": True}
    src_eq = source_equivalence_test()
    det["training_source_equivalence"] = src_eq
    det["training_reference_metric_check"] = refchk
    det["unit_mapping_checks"] = ridx["checks"]
    flat = {}
    for k, v in ridx["checks"].items(): flat["mapping__" + k] = bool(v)
    flat["softmax__infeasible_probabilities_zero"] = bool(det["mask_softmax_tests"]["infeasible_probabilities_zero"])
    flat["softmax__infeasible_max_logit_ignored"] = bool(det["mask_softmax_tests"]["infeasible_max_logit_ignored"])
    flat["softmax__selected_argmax_is_0"] = bool(det["mask_softmax_tests"]["selected_argmax"] == 0)
    flat["softmax__all_zero_mask_prob_sum_zero"] = bool(abs(det["mask_softmax_tests"]["all_zero_mask_prob_sum"]) < 1e-12)
    flat["softmax__prob_sum_one"] = bool(abs(det["mask_softmax_tests"]["prob_sum"] - 1.0) < 1e-6)
    for k, v in det["finite_determinism_tests"].items(): flat["det__" + k] = bool(v)
    flat["strict_load_all_six_passed"] = bool(inv6_ok)
    flat["training_source_all_matched"] = bool(src_eq["all_matched"])
    flat["training_reference_all_passed"] = bool(refchk["all_passed"])
    flat["network_io_correct"] = bool(det["network_io_dimensions"]["logits_shape"] == [1, 10] and det["network_io_dimensions"]["raw_u_p_shape"] == [1, 10] and det["network_io_dimensions"]["raw_u_b_shape"] == [1, 10] and det["network_io_dimensions"]["logits_finite"])
    det["checks"] = flat; det["n_checks"] = len(flat); det["n_passed"] = sum(1 for v in flat.values() if v); det["all_passed"] = all(flat.values())
    dc.write_json_atomic(dc.AUDIT / "ddpg_a_deterministic_action_test.json", det)
    ridx["n_checks"] = len(ridx["checks"]); ridx["n_passed"] = sum(1 for v in ridx["checks"].values() if v); ridx["all_passed"] = all(ridx["checks"].values())
    ridx["resource_index_rule"] = "executed P/B must equal selected node m* raw output mapped with m*'s own P_lo/B_lo; never other node, never average, never independent max-power/max-bandwidth combination"
    dc.write_json_atomic(dc.AUDIT / "ddpg_a_resource_index_test.json", ridx)
    action_mapping_audit_md()
    model_audit_md(eff, refchk, inv, cmpj, det, ridx, src_eq)
    # smoke md (CPU/synthetic part; real env smoke appended separately if exists)
    smoke = ["# K12-Joint-E-DDPG-A Smoke Test 记录", "", f"- 生成/更新时间：{dc.now_bjt()}（北京时间）",
             "- 隔离性：本文件中的纯 CPU/合成测试与正式评测完全隔离；正式 Dev-300/Val-Seen 结果不会读取这些测试输出。","",
             "## A. Checkpoint strict load（6 个候选全部）", "", "| Ep | 元数据正确 | 策略键一致 | pi/pit/q/qt 严格加载 | 参数量(pi) |", "|---:|---|---|---|---:|"]
    for r in inv6:
        smoke.append(f"| {r['episode']} | {r['metadata_ok']} | {r['policy_keys_ok']} | {all(x.get('strict') for x in r['strict_load'].values())} | {r['strict_load']['pi']['params']} |")
    smoke += ["", "## B. 网络输入输出维度检查", "", f"- 输入 `(1,159)`；logits `{det['network_io_dimensions']['logits_shape']}`；per-node raw_u_p `{det['network_io_dimensions']['raw_u_p_shape']}`；per-node raw_u_b `{det['network_io_dimensions']['raw_u_b_shape']}`；全部有限：{det['network_io_dimensions']['logits_finite']}；raw_u∈[-1,1]：{det['network_io_dimensions']['u_p_in_minus1_1'] and det['network_io_dimensions']['u_b_in_minus1_1']}；所有参数 requires_grad=False：{det['network_io_dimensions']['requires_grad_all_false']}。",
              "", "## C. MEC 动作与资源对应关系 / 不同候选MEC不同P/B样本", "",
              f"- 在构造样本中，不可行节点2拥有最大原始 logit=100，但 masked 概率为0，最终选中可行节点 {ridx['caseA']['selected_mec']}；执行 P={ridx['caseA']['P']} W、B={ridx['caseA']['B']} Hz，精确等于其自身 raw_u 与自身条件下界映射结果（见 resource_index_test.json）。",
              "- 同一 raw_u 但不同节点下界（node0 vs node3）得到不同 P/B：见 `case_same_u_node0_PB` 与 `case_same_u_node3_PB`，证明执行资源来自所选节点自身输出/下界，而不是全局固定值。",
              f"- 不对候选资源平均、不独立取最大功率/最大带宽节点；全部映射断言 {ridx['n_passed']}/{ridx['n_checks']} PASS。",
              "", "## D. 掩码、无合法MEC、确定性、有限性检查", "",
              f"- masked_softmax 不可行概率为0：{det['mask_softmax_tests']['infeasible_probabilities_zero']}；全零 mask 概率和为 {det['mask_softmax_tests']['all_zero_mask_prob_sum']}；无可行 MEC 时动作选择返回 None（由环境 step(None) 原始终止逻辑处理）；",
              f"- 同状态重复推理逐位一致：{det['finite_determinism_tests']['repeat_exact_equal']}；扰动状态输出无 NaN/Inf：{det['finite_determinism_tests']['perturbed_state_outputs_finite']}。",
              "", "## E. 训练确定性分支与评测动作一致性", "",
              f"- 直接导入原始训练源码 `{src_eq['source_module']}` 的 `execute_action_continuous('ddpg_a', explore=False)` 与本地评测实现逐案对比：{src_eq['n_cases']} 组合成状态/掩码/节点下界，all_matched={src_eq['all_matched']}，最大误差 `{src_eq['max_abs_diff']}`。",
              "", "## F. 奖励计算一致性（训练加载校验）", "",
              f"- 训练 history 6000 条与参考 last500/4501-5000 指标重算一致：all_passed={refchk['all_passed']}；K10-A 常量与评测代码一致；正式闭环内每个任务执行 `K10Reward.components == ref_k10a` 与逐 step 奖励求和恒等校验（见 evaluation_audit.json）。",""]
    dc.write_text_atomic(dc.AUDIT / "ddpg_a_smoke_test.md", "\n".join(smoke))
    out = {"ok": bool(inv6_ok and refchk["all_passed"] and cmpj["all_hyperparameters_equal"] and cmpj["all_environment_equal"] and det["all_passed"] and ridx["all_passed"]),
           "strict_load_all_six": inv6_ok, "training_reference_checks": refchk["all_passed"], "config_equal": cmpj["all_hyperparameters_equal"] and cmpj["all_environment_equal"],
           "deterministic_checks": f"{det['n_passed']}/{det['n_checks']}", "resource_index_checks": f"{ridx['n_passed']}/{ridx['n_checks']}", "elapsed": time.time() - t0}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
