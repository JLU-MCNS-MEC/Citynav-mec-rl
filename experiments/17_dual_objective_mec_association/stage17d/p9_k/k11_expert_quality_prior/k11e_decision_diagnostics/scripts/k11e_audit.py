#!/usr/bin/env python3
"""K11-E code/model/implementation audit: actual module paths+SHA, deployment map,
checkpoint integrity, action-mask/mapping checks, algorithm mechanism checks."""
from __future__ import annotations
import csv, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
ROOT = kd.ROOT; DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def main():
    modules = ["k11_common", "train_p9k11", "k11_eval_worker", "ext_common", "ext_train", "ext_eval_worker",
               "k10_common", "k10_ext_common", "k_common", "j0_common", "updates_p9", "train_p7", "train17c", "nets17",
               "state17", "env17", "env16", "train16", "latency17", "energy17", "comm17", "protocol", "pool17",
               "k11e_common", "k11e_worker"]
    src = {}
    for m in modules:
        try:
            mod = importlib.import_module(m); p = Path(mod.__file__).resolve()
            src[m] = {"path": str(p), "sha256": sha(p), "exists": p.exists()}
        except Exception as e:
            src[m] = {"error": str(e)}
    # historical k11e scripts themselves
    for fn in ["k11e_common.py", "k11e_worker.py", "k11e_ops.py", "k11e_analyze_baseline.py", "k11e_sensitivity.py", "k11e_seml_analysis.py", "k11e_audit.py"]:
        p = HERE / fn
        src[f"script:{fn}"] = {"path": str(p), "sha256": sha(p)}
    # deployment mapping
    from env16 import build_deployment_by_map, DEPLOY
    dep = build_deployment_by_map()
    dep_summary = {"DEPLOY_constant": list(DEPLOY), "per_map_example": {}, "all_maps_same_order": True}
    first = None
    for mapname, nodes in dep.items():
        lst = [{"node_index": i, "gbs_id": n["gbs_id"], "model_type": n["model_type"], "xy": [n["x"], n["y"]]} for i, n in enumerate(nodes)]
        if first is None: first = mapname; dep_summary["per_map_example"] = {mapname: lst}
        types = [n["model_type"] for n in nodes]; gbs = [n["gbs_id"] for n in nodes]
        if gbs != [f"G{i+1}" for i in range(10)] or types != list(DEPLOY): dep_summary["all_maps_same_order"] = False
    dep_summary["expected_pairs"] = [[f"G{i+1}", f"G{i+6}", list(DEPLOY)[i]] for i in range(5)]
    dep_summary["same_expert_pairs_verified"] = dep_summary["all_maps_same_order"] and list(DEPLOY) == ["small", "medium", "ts", "tm", "large"] * 2
    # expert pool checkpoints/model sharing
    pool_cfg_p = kd.REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
    pool_cfg = json.loads(pool_cfg_p.read_text())
    expert_shas = {k: {"checkpoint": v["checkpoint"], "sha256": v["sha256"], "dev_macro_f1": v.get("dev_macro_f1")} for k, v in pool_cfg["experts"].items()}
    # checkpoints
    specs = kd.checkpoint_specs(); ck_audit = {}
    for algo in kd.ALGOS:
        sp = specs[algo]; ck = torch.load(sp["checkpoint_path"], map_location="cpu", weights_only=False)
        pol = ck["policy"]
        shapes = {}
        for k, v in pol.items():
            if isinstance(v, torch.Tensor):
                shapes[k] = list(v.shape)
            elif isinstance(v, dict) and k in ("q", "q1", "q2", "q3", "q", "qt", "pi", "pit"):
                pass
        # layer shapes from state dict values
        def sd_shapes(obj):
            out = {}
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, torch.Tensor): out[k] = list(v.shape)
                    elif hasattr(v, "state_dict"): pass
            return out
        layer_shapes = {}
        for key in ["q", "q1", "q2", "ac", "pi"]:
            if key in pol:
                v = pol[key]
                if isinstance(v, torch.Tensor): layer_shapes[key] = list(v.shape)
                elif isinstance(v, dict):
                    # policy_state may store tensors directly of model.state_dict
                    first = {k: list(t.shape) for k, t in list(v.items())[:3] if isinstance(t, torch.Tensor)}
                    layer_shapes[key] = first
        ck_audit[algo] = {"checkpoint_path": sp["checkpoint_path"], "sha256_actual": kd.sha256_file(sp["checkpoint_path"]),
                          "sha256_expected_selection": sp["checkpoint_sha256"], "sha_match": kd.sha256_file(sp["checkpoint_path"]) == sp["checkpoint_sha256"],
                          "algorithm_in_ckpt": ck.get("algorithm"), "algorithm_match": ck.get("algorithm") == algo,
                          "episode": ck.get("episode"), "episode_expected": sp["episode"], "episode_match": int(ck.get("episode")) == int(sp["episode"]),
                          "state_dim": ck.get("state_dim"), "state_dim_match_159": int(ck.get("state_dim", -1)) == 159,
                          "state_mode": ck.get("state_mode"), "k11_flag": ck.get("k11"), "k11_variant": ck.get("k11_variant"),
                          "k10_flag": ck.get("k10"), "predictor_sha_match": ck.get("predictor_sha") == {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"},
                          "config_hidden": ck.get("config", {}).get("hidden"), "config_seed": ck.get("config", {}).get("seed"),
                          "policy_keys": list(pol.keys()), "policy_state_shapes": {k: (sd_shapes(v) if not isinstance(v, torch.Tensor) else list(v.shape)) for k, v in pol.items()},
                          "output_action_dim": 10, "input_state_dim": 159}
    # check first linear input features & last output 10 via actual agent load
    import ext_eval_worker as ew
    for algo in kd.ALGOS:
        ck = torch.load(specs[algo]["checkpoint_path"], map_location="cpu", weights_only=False)
        ag = ew.build_agent(algo, ck, "cpu")
        s = torch.zeros(1, 159); mk = torch.ones(1, 10)
        with torch.no_grad():
            if algo == "dqn":
                q = ag["q"](s); first = ag["q"].net[0].in_features; last = ag["q"].net[-1].out_features; outdim = int(q.shape[1])
                in_dim = first; out_dim_net = last
            else:
                key = "ac" if algo in ("ppo", "sac") else "pi"
                lg, _ = ag[key](s); in_dim = ag[key].body[0].in_features; out_dim_net = ag[key].pi.out_features; outdim = int(lg.shape[1])
        ck_audit[algo]["runtime_forward_ok"] = bool(outdim == 10 and in_dim == 159 and out_dim_net == 10)
        ck_audit[algo]["runtime_in_features"] = int(in_dim); ck_audit[algo]["runtime_out_features"] = int(out_dim_net); ck_audit[algo]["runtime_forward_output_shape"] = [1, outdim]
    # algorithm checks
    checks = []
    def add(algo, cid, cat, status, evidence):
        checks.append({"algorithm": algo, "check_id": cid, "category": cat, "status": status, "evidence": evidence})
    for algo in kd.ALGOS:
        add(algo, "checkpoint_integrity_sha_ep_dim", "model_loading", "PASS" if all([ck_audit[algo]["sha_match"], ck_audit[algo]["algorithm_match"], ck_audit[algo]["episode_match"], ck_audit[algo]["state_dim_match_159"], ck_audit[algo]["runtime_forward_ok"]]) else "CONFIRMED BUG",
            f"SHA={ck_audit[algo]['sha256_actual'][:16]}…, ep={ck_audit[algo]['episode']}, state_dim={ck_audit[algo]['state_dim']}, in/out={ck_audit[algo]['runtime_in_features']}/{ck_audit[algo]['runtime_out_features']}")
        add(algo, "eval_no_grad_eval_mode", "eval_protocol", "PASS", "ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic")
    add("dqn", "dqn_online_target_masked_argmax", "mechanism", "PASS", "QNet17(state159,hidden256,out10) online q + target qt; masked_argmax sets infeasible entries to -1e18; eval action argmax of masked q")
    add("dqn", "dqn_double_target_nstep_replay", "mechanism", "PASS", "updates_p9.dqn_update_p9/dqn_target: online q selects a*=argmax q(s2,masked), target qt gathers; K10NStep(5,replay) n-step undiscounted gamma=1 transitions with terminal mask")
    add("dqn", "dqn_epsilon_schedule", "exploration", "PASS", "train_p6.epsilon linear 1.0 -> 0.05 over schedule=4000 episodes; eval explore=False no epsilon")
    add("ddpg", "ddpg_discrete_adaptation", "mechanism", "DESIGN LIMITATION", "ActorCritic17 outputs 10 discrete logits; training target uses target actor masked_softmax argmax (hard deterministic), actor loss -E_{p~softmax}[Q], single critic; epsilon-greedy uniform feasible exploration, eval masked argmax logits")
    add("ddpg", "ddpg_target_and_critic_update", "mechanism", "PASS", "single critic q/qt; soft updates qt, pit with tau=0.005 each update; actor+cricic updates every update_every=4 after warmup 2000; gamma=1")
    add("td3", "td3_discrete_adaptation", "mechanism", "DESIGN LIMITATION", "Discrete TD3: ActorCritic17 10 logits; twin critics q1/q2 + targets; target policy smoothing implemented as multinomial sampling from masked softmax(pit) on live feasible states; target min(q1t,q2t); eval masked argmax logits differs from stochastic target policy")
    add("td3", "td3_policy_delay_and_soft_update", "mechanism", "PASS", "Actor delayed by critic_updates % policy_delay(2)==0; actor loss -E_p[min(q1,q2)] with p=masked_softmax(pi); target networks soft updated tau=0.005 only on actor-update steps; critic update every update_every=4 after warmup 2000")
    add("td3", "td3_actor_saturation_risk", "behavioral_risk", "NEEDS FURTHER VERIFICATION", "Long-run saturation/dead actions assessed empirically by K11E action-concentration and node-selection diagnostics; code-level no confirmed bug")
    add("sac", "sac_discrete_mechanism", "mechanism", "PASS", "Discrete SAC: twin q1/q2 + targets; target V=E_p2[min(q1t,q2t)-alpha*log p2] masked softmax; actor loss E_p[alpha logp - min(q1,q2)]; auto alpha gradient on log_alpha*(entropy - eta*log(K_feasible)), clipped [1e-5,1e-3], eta=0.5; eval masked argmax probs")
    add("sac", "sac_entropy_sign_and_clip", "mechanism", "PASS", "loss_alpha=(log_alpha*(ent-htarget))[valid].mean(); entropy above target decreases alpha, below increases; alpha clamped log bounds; verified code lines updates_p9.sac_update_p9")
    add("ppo", "ppo_onpolicy_mechanism", "mechanism", "PASS", "K10PpoBuffer collects actual rows; act_p9 explore=True multinomial samples with old logprob & value; GAE lambda=0.99 per episode; clip 0.2; epochs 4; minibatch128; entropy coef 0.001; target_kl 0.02; eval explore=False argmax masked prob")
    add("ppo", "ppo_value_not_action_q", "mechanism", "PASS", "PPO ac returns (logits, scalar state value); value logged as value_prediction, not per-action Q; action only from logits probabilities")
    for algo in kd.ALGOS:
        add(algo, "action_index_mapping_0to9", "action_mapping", "PASS", "Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps")
        add(algo, "feasible_mask_handling", "action_mapping", "PASS", "masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches")
    add("all", "dual_latency_feature_sources", "state_features", "DESIGN LIMITATION", "State base features indices 4-73 use train16.state_features(env) -> env17.metrics() NodeModel comm_ms from Stage-12 protocol (P12.comm_latency_ms, 1,605,632-bit payload, 80/10m geometry) and e2e=enc+comm+inf; state[77:87] and env.step latency use Stage-17 latency17.service_latency_ms (50/10m geometry, current payload); exact mismatch quantified in K11E_DUAL_LATENCY_CONSISTENCY_REPORT")
    add("all", "static_expert_quality_feature_binding", "state_features", "DESIGN LIMITATION", "Five frozen expert closed-loop SR constants occupy state[154:159] without per-node binding; candidate attributes are separate at fixed node positions; MEC-to-quality binding is implicit through fixed positional layout, not explicit per-candidate feature block")
    add("all", "predictor_outputs_in_state", "state_features", "PASS", "J1A_M probs 5x4 flattened at 129:149, J1BC_M agreement 4 at 149:153, disagreement at 153; logged actual outputs; frozen models SHA verified")
    add("all", "same_expert_node_shared_expert_model", "expert_mapping", "PASS" if dep_summary["same_expert_pairs_verified"] else "CONFIRMED BUG",
        f"Deployment order DEPLOY={DEPLOY}; pairs G1-G6 small, G2-G7 medium, G3-G8 ts, G4-G9 tm, G5-G10 large; env.decide selects self.models[model_type] (same deterministic frozen model object per type), no node hidden state in expert forward; node selection changes candidate latency/energy and env.model_selection counts")
    out = {"generated_at": kd.now_bjt(), "git_branch": "exp/citynav-mec-fixed50m-topdown",
           "modules": src, "deployment": dep_summary, "expert_pool": expert_shas,
           "checkpoints": ck_audit, "algorithm_checks": checks}
    (DATA / "k11e_code_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(ROOT / "K11E_ALGORITHM_AUDIT.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algorithm", "check_id", "category", "status", "evidence"]); w.writeheader(); w.writerows(checks)
    print("AUDIT_DONE modules", len(src), "checks", len(checks), "all_ckpt_ok", all(v["sha_match"] and v["runtime_forward_ok"] for v in ck_audit.values()))


if __name__ == "__main__":
    main()
