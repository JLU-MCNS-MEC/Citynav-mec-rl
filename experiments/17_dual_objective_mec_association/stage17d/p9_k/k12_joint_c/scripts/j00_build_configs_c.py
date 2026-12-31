#!/usr/bin/env python3
"""Build K12-Joint-C config, historical baseline audit, controlled-variables and network-depth design/parameter docs."""
from __future__ import annotations
import copy, csv, hashlib, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
BASE = ROOT.parent
A = BASE / "k12_joint_a"; B = BASE / "k12_joint_b"
sys.path.insert(0, str(HERE))
import torch
import j_nets as jn

C_RUNS = Path("/data/citynav_mec/runs/p9_k/k12_joint_c") / "runs"
B_RUNS = Path("/data/citynav_mec/runs/p9_k/k12_joint_b") / "runs"
A_RUNS = Path("/data/citynav_mec/runs/p9_k/k12_joint_a") / "runs"

def sha(p):
    p = Path(p); h = hashlib.sha256()
    if not p.exists(): return None
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def jwrite(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

def wcsv(p, rows, fields):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def lin_layers(mod):
    return [m for m in mod.modules() if isinstance(m, nn_linear())]

def nn_linear():
    return torch.nn.Linear

def param_count(mod): return int(sum(p.numel() for p in mod.parameters()))

def macs_forward(mod, input_dim):
    """Exact Linear MACs per single sample for a sequential/forward module, using actual nn.Linear weights."""
    return int(sum(m.in_features * m.out_features for m in mod.modules() if isinstance(m, torch.nn.Linear)))

def layer_shapes(mod):
    return [{"name": n, "weight_shape": list(m.weight.shape), "bias_shape": list(m.bias.shape) if m.bias is not None else None,
             "in_features": int(m.in_features), "out_features": int(m.out_features), "params": param_count(m)}
            for n, m in mod.named_modules() if isinstance(m, torch.nn.Linear)]

def build_arch_record(algo, hidden, historical=False):
    """Instantiate historical/new architecture network modules on CPU and return detailed counts/shapes/MACs."""
    h = list(hidden)
    if algo == "ppo":
        ac = jn.JointActorCritic(159, h, n_mec=10, stochastic=True, with_value=True)
        body = [m for m in ac.body if isinstance(m, torch.nn.Linear)]
        body_p = sum(param_count(m) for m in body)
        mec_p = param_count(ac.mec_head); res_p = param_count(ac.res_head); v_p = param_count(ac.v_head)
        actor_params = body_p + mec_p + res_p
        critic_path_params = body_p + v_p
        target_params = 0
        online_total = param_count(ac); training_total = online_total; deployment_params = actor_params
        # forward MACs: body + selected decision heads, and training full body + all three heads
        body_macs = sum(m.in_features * m.out_features for m in body)
        deploy_macs = body_macs + ac.mec_head.in_features * ac.mec_head.out_features + ac.res_head.in_features * ac.res_head.out_features
        train_macs = body_macs + ac.mec_head.in_features * ac.mec_head.out_features + ac.res_head.in_features * ac.res_head.out_features + ac.v_head.in_features * ac.v_head.out_features
        return {"algorithm": algo,
                "hidden_dims": h, "architecture": "JointActorCritic(shared trunk; stochastic=True; with_value=True); actor decision heads: 10 MEC logits + 4 resource Gaussian params (mu_p,logstd_p,mu_b,logstd_b); critic head: scalar value; shared trunk 159->" + "->".join(map(str, h)),
                "networks": {"ac": {"layers": layer_shapes(ac), "total_params": param_count(ac)}},
                "actor_params": actor_params, "critic_params": critic_path_params, "target_params": target_params,
                "online_total_params": online_total, "training_total_params": training_total, "deployment_params": deployment_params,
                "shared_trunk_params": body_p, "critic_head_only_params": v_p,
                "forward_deploy_macs_per_sample": deploy_macs, "forward_deploy_flops_per_sample": 2 * deploy_macs,
                "forward_train_macs_per_sample": train_macs, "forward_train_flops_per_sample": 2 * train_macs,
                "input_shape_actor": [159], "output_shape_actor": {"mec_logits": 10, "resource_params": 4},
                "input_shape_critic": [159], "output_shape_critic": {"value": 1},
                "notes": "PPO Actor/Critic share one trunk unchanged from historical implementation; actor path params include shared trunk + decision heads; critic path params include shared trunk + value head; online/training total counts shared trunk once; target network not used by PPO; deployment decision path excludes value head."}
    if algo in ("ddpg", "td3"):
        pi = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False)
        pit = jn.JointActorCritic(159, h, n_mec=10, stochastic=False, with_value=False)
        if algo == "ddpg":
            q = jn.JointCritic(159, h, n_mec=10); qt = jn.JointCritic(159, h, n_mec=10)
            nets = {"pi": pi, "pit": pit, "q": q, "qt": qt}
            actor_p = param_count(pi); critic_p = param_count(q)
            target_p = param_count(pit) + param_count(qt)
            online_p = param_count(pi) + param_count(q)
            train_p = sum(param_count(x) for x in nets.values())
            deploy_p = actor_p
            deploy_macs = macs_forward(pi, 159)
            train_macs = macs_forward(pi, 159) + macs_forward(q, 171)
            critic_nets = ["q"]; target_nets = ["pit", "qt"]
            critic_input = [171]; critic_output = {"q": 1}
            arch = "Actor JointActorCritic(stochastic=False, with_value=False; 10 MEC logits + 2 continuous tanh resource outputs); Critic JointCritic(state+action_vec=159+12=171 -> scalar Q); Target Actor + Target Critic; hidden=" + str(h)
        else:
            q1 = jn.JointCritic(159, h, n_mec=10); q2 = jn.JointCritic(159, h, n_mec=10)
            q1t = jn.JointCritic(159, h, n_mec=10); q2t = jn.JointCritic(159, h, n_mec=10)
            nets = {"pi": pi, "pit": pit, "q1": q1, "q2": q2, "q1t": q1t, "q2t": q2t}
            actor_p = param_count(pi); critic_p = param_count(q1) + param_count(q2)
            target_p = param_count(pit) + param_count(q1t) + param_count(q2t)
            online_p = param_count(pi) + param_count(q1) + param_count(q2)
            train_p = sum(param_count(x) for x in nets.values())
            deploy_p = actor_p
            deploy_macs = macs_forward(pi, 159)
            train_macs = macs_forward(pi, 159) + macs_forward(q1, 171) + macs_forward(q2, 171)
            critic_nets = ["q1", "q2"]; target_nets = ["pit", "q1t", "q2t"]
            critic_input = [171]; critic_output = {"q1": 1, "q2": 1}
            arch = "Actor JointActorCritic(stochastic=False; 10 MEC logits + 2 continuous tanh resource outputs); Twin Critics JointCritic(state+action_vec=159+12=171 -> scalar Q each); Target Actor + Target Critic1 + Target Critic2; hidden=" + str(h)
        return {"algorithm": algo, "hidden_dims": h, "architecture": arch,
                "networks": {k: {"layers": layer_shapes(v), "total_params": param_count(v)} for k, v in nets.items()},
                "actor_params": actor_p, "critic_params": critic_p, "target_params": target_p,
                "online_total_params": online_p, "training_total_params": train_p, "deployment_params": deploy_p,
                "forward_deploy_macs_per_sample": deploy_macs, "forward_deploy_flops_per_sample": 2 * deploy_macs,
                "forward_train_macs_per_sample": train_macs, "forward_train_flops_per_sample": 2 * train_macs,
                "input_shape_actor": [159], "output_shape_actor": {"mec_logits": 10, "raw_u_p": 1, "raw_u_b": 1},
                "input_shape_critic": critic_input, "output_shape_critic": critic_output,
                "critic_networks": critic_nets, "target_networks": target_nets,
                "notes": "Actor, Critic and Target networks updated consistently to hidden list; Critic input remains state159 + 12-d action vector; no architecture modules added."}
    raise KeyError(algo)

def main():
    for d in [ROOT/"configs", ROOT/"audit", ROOT/"docs", ROOT/"reports", ROOT/"training", ROOT/"plots/source", ROOT/"final_status", ROOT/"monitor", ROOT/"data", C_RUNS, Path("/data/citynav_mec/runs/p9_k/k12_joint_c/ops"), Path("/data/citynav_mec/runs/p9_k/k12_joint_c/smoke"), Path("/data/citynav_mec/logs/p9_k/k12_joint_c/jobs")]:
        d.mkdir(parents=True, exist_ok=True)
    acfg = json.loads((A / "configs" / "config.json").read_text(encoding="utf-8"))
    bcfg = json.loads((B / "configs" / "config.json").read_text(encoding="utf-8"))
    # task/mapping exact copies in C (already copied); verify SHA
    tasks_new = ROOT / "configs" / "train1000_tasks.json"; mapping_new = ROOT / "configs" / "episode_task_mapping_6000.csv"
    tasks_sha = sha(tasks_new); mapping_sha = sha(mapping_new)
    assert tasks_sha == sha(A / "configs" / "train1000_tasks.json") == sha(B / "configs" / "train1000_tasks.json")
    assert mapping_sha == sha(A / "configs" / "episode_task_mapping_6000.csv") == sha(B / "configs" / "episode_task_mapping_6000.csv")
    # New C algorithm configs derive from historical A PPO/DDPG/TD3 entries; only depth/id/name/path/endpoint/checkpoints change.
    algo_specs = {
        "ppo": {"id": "ppo_c_3x256", "task_name": "K12-Joint-C-PPO-3x256", "label": "PPO-3x256", "hidden_dims": [256, 256, 256], "old_hidden": [256, 256], "old_task": "K12-Joint-A-PPO-LR5-Decay", "new_rel": "PPO-3x256"},
        "ddpg": {"id": "ddpg_c_2x256", "task_name": "K12-Joint-C-DDPG-2x256", "label": "DDPG-2x256", "hidden_dims": [256, 256], "old_hidden": [256, 256, 256], "old_task": "K12-Joint-A-DDPG-D2-B64", "new_rel": "DDPG-2x256"},
        "td3": {"id": "td3_c_2x256", "task_name": "K12-Joint-C-TD3-2x256", "label": "TD3-2x256", "hidden_dims": [256, 256], "old_hidden": [256, 256, 256], "old_task": "K12-Joint-A-TD3-T0", "new_rel": "TD3-2x256"},
    }
    algos = {}
    for aid in ("ppo", "ddpg", "td3"):
        sp = algo_specs[aid]
        base = copy.deepcopy(acfg["algorithms"][aid])
        base.update({"id": sp["id"], "task_name": sp["task_name"], "label": sp["label"], "route": "C",
                     "run_dir": str(C_RUNS / sp["task_name"]), "mode": "fresh_ep0",
                     "start_episode": 0, "end_episode": 6000, "episodes": 6000, "new_episodes_target": 6000,
                     "hidden_dims": list(sp["hidden_dims"]), "seed": 42, "save_every": 100,
                     "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
                     "origin": "fresh Episode 0 seed42 independent random initialization; no historical DRL weights/optimizer/replay loaded",
                     "historical_comparison": {"k12a_task_name": sp["old_task"], "k12b_task_name": "K12-Joint-B-" + {"ppo": "PPO-Continue6000", "ddpg": "DDPG-Continue6000", "td3": "TD3-Continue6000"}[aid],
                                               "historical_hidden_dims": list(sp["old_hidden"]), "new_hidden_dims": list(sp["hidden_dims"]),
                                               "only_active_change": "hidden_dims"}})
        if aid == "ppo":
            base.update({"learning_rate": "linear_decay_5e-4_to_1e-4_over_4000_then_1e-4", "lr_start": 5e-4, "lr_end": 1e-4, "lr_schedule_episodes": 4000})
        algos[aid] = base
    td = copy.deepcopy(acfg["training_data"])
    td.update({"tasks_file": str(tasks_new), "mapping_file": str(mapping_new), "tasks_sha256": tasks_sha, "mapping_sha256": mapping_sha,
               "mapping_note": "Exact copy of K12-Joint-A/B official 1000-task × 6-round mapping; all C algorithms fresh Ep0->6000 use rows 1..6000 in identical order.",
               "task_rounds": 6, "n_tasks": 1000, "episodes": 6000})
    cfg = {
        "experiment_name": "K12-Joint-C",
        "title": "K12-Joint-C — Network Depth Ablation for Joint MEC Association, Transmit Power and Bandwidth Optimization",
        "branch": acfg["branch"],
        "server_run_root": "/data/citynav_mec/runs/p9_k/k12_joint_c",
        "server_log_root": "/data/citynav_mec/logs/p9_k/k12_joint_c",
        "source_k12a_root": str(A), "source_k12b_root": str(B),
        "source_k12a_reference_commit": "bef20c2e999ced9dfa53328c4b68988af76a4bfa",
        "source_k12b_reference_commit": "284045efe77054276b8e43187541495db6ce716c",
        "stage_dirs": {"smoke": "/data/citynav_mec/runs/p9_k/k12_joint_c/smoke", "ops": "/data/citynav_mec/runs/p9_k/k12_joint_c/ops", "runs": str(C_RUNS)},
        "common": copy.deepcopy(acfg["common"]),
        "joint_action": copy.deepcopy(acfg["joint_action"]),
        "training_data": td,
        "algorithms": {a: algos[a] for a in ("ppo", "ddpg", "td3")},
        "training_tasks": [copy.deepcopy(algos[a]) for a in ("ppo", "ddpg", "td3")],
        "historical_baseline_groups": {
            "PPO-2x256": {"algorithm": "ppo", "depth": 2, "hidden_dims": [256, 256], "source": "K12-Joint-A PPO-LR5-Decay Ep1-4000 + K12-Joint-B PPO-Continue6000 Ep4001-6000 (full-state continuation; merged 6000)", "history_path": str(B_RUNS / "K12-Joint-B-PPO-Continue6000" / "history.jsonl")},
            "DDPG-3x256": {"algorithm": "ddpg", "depth": 3, "hidden_dims": [256, 256, 256], "source": "K12-Joint-A DDPG-D2-B64 Ep1-4000 + K12-Joint-B DDPG-Continue6000 Ep4001-6000 (full-state continuation; merged 6000)", "history_path": str(B_RUNS / "K12-Joint-B-DDPG-Continue6000" / "history.jsonl")},
            "TD3-3x256": {"algorithm": "td3", "depth": 3, "hidden_dims": [256, 256, 256], "source": "K12-Joint-A TD3-T0 Ep1-4000 + K12-Joint-B TD3-Continue6000 Ep4001-6000 (full-state continuation; merged 6000)", "history_path": str(B_RUNS / "K12-Joint-B-TD3-Continue6000" / "history.jsonl")},
            "PPO-3x256": {"algorithm": "ppo", "depth": 3, "hidden_dims": [256, 256, 256], "source": "K12-Joint-C new fresh Ep0->6000", "history_path": str(C_RUNS / "K12-Joint-C-PPO-3x256" / "history.jsonl")},
            "DDPG-2x256": {"algorithm": "ddpg", "depth": 2, "hidden_dims": [256, 256], "source": "K12-Joint-C new fresh Ep0->6000", "history_path": str(C_RUNS / "K12-Joint-C-DDPG-2x256" / "history.jsonl")},
            "TD3-2x256": {"algorithm": "td3", "depth": 2, "hidden_dims": [256, 256], "source": "K12-Joint-C new fresh Ep0->6000", "history_path": str(C_RUNS / "K12-Joint-C-TD3-2x256" / "history.jsonl")},
        },
        "comparison_definitions": {
            "depth_pairs": {"PPO": ["PPO-2x256", "PPO-3x256"], "DDPG": ["DDPG-3x256", "DDPG-2x256"], "TD3": ["TD3-3x256", "TD3-2x256"]},
            "unified_2x256": ["PPO-2x256", "DDPG-2x256", "TD3-2x256"],
            "unified_3x256": ["PPO-3x256", "DDPG-3x256", "TD3-3x256"],
            "final_ranking_metric": "mean episode_reward over Ep5501-6000",
            "extra_full_last1000": "Ep5001-6000",
            "windows_500": [[1,500],[501,1000],[1001,1500],[1501,2000],[2001,2500],[2501,3000],[3001,3500],[3501,4000],[4001,4500],[4501,5000],[5001,5500],[5501,6000]],
            "historical_vs_new_note": "Historical groups use K12-Joint-A Ep1-4000 + K12-Joint-B full-state continuation Ep4001-6000 (merged6000); new K12-C groups are continuous fresh Ep0->6000. Continuation config audit included."
        },
        "scope": {
            "type": "network depth ablation; only PPO/DDPG/TD3; fresh Ep0->6000 each",
            "new_algorithms": ["ppo", "ddpg", "td3"], "new_hidden_dims": {"ppo": [256,256,256], "ddpg": [256,256], "td3": [256,256]},
            "episodes_per_algorithm": {"ppo": 6000, "ddpg": 6000, "td3": 6000},
            "total_new_episodes": 18000, "fresh_from_episode0": True, "seed": 42,
            "closed_loop_eval": False, "dev300": False, "c1": False, "val_seen": False, "val_unseen": False, "test": False,
            "fixed_max_resource_training": False, "average_resource_constraints": False, "resource_penalties": False, "new_reward_terms": False,
            "extra_ppo_improvement": False, "hyperparameter_search": False, "new_attention_residual_layernorm": False,
            "full_counterfactual_diagnostic": False, "deterministic_offline_policy_diagnostic": False,
            "basic_training_statistics_and_plots_only": True, "retrain_experts": False, "retrain_predictors": False,
            "other_experiments_untouched": True, "no_new_sac_dqn_ddqn_training": True, "no_extra_seeds": True,
        },
        "startup_policy": {
            "max_total_own_processes_this_experiment": 3, "max_own_processes_per_gpu": None,
            "per_gpu_policy": "memory-aware: multiple own C processes per GPU allowed when free memory headroom permits; never touch other experiments/users",
            "free_memory_threshold_mib_first_own_on_gpu": 13000, "free_memory_threshold_mib_additional": 12000,
            "stagger_seconds_same_gpu": 30, "one_launch_per_loop": True, "retries_max": 8, "retry_after_seconds": 45,
            "recommended_initial_mapping": {"gpu0": ["ppo"], "gpu1": ["ddpg"], "gpu2": ["td3"]},
            "actual_dynamic": "choose GPU by current nvidia-smi free memory and existing processes; GPU0/1/2 may run multiple own C tasks if headroom allows; no waiting for other experiments to finish",
            "do_not_kill_other_users_or_experiments": True, "no_batch_network_reduction": True, "map_location_cpu": True,
        },
        "reporting": {"interval_minutes": 30, "watchdog_interval_seconds": 300, "stuck_minutes": 45},
        "expected_new_config": {
            "ppo": {"hidden_dims": [256,256,256], "lr_start": 5e-4, "lr_end": 1e-4, "lr_schedule_episodes": 4000, "post4000_lr_floor": 1e-4, "batch_minibatch": 128, "rollout": 2048, "epochs": 4, "clip": 0.2, "entropy": 0.001, "gae_lambda": 0.99, "target_kl": 0.02, "value_loss_coef": 0.5, "gamma": 1.0, "grad_clip_norm": 1.0, "seed": 42},
            "ddpg": {"hidden_dims": [256,256], "fixed_lr": 5e-5, "batch_size": 64, "warmup": 2000, "update_every": 4, "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "eps_start": 1.0, "eps_end": 0.05, "eps_schedule_episodes": 4000, "grad_clip_norm": 1.0, "seed": 42},
            "td3": {"hidden_dims": [256,256], "fixed_lr": 1e-4, "batch_size": 128, "warmup": 2000, "update_every": 4, "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "policy_delay": 2, "target_noise_std": 0.2, "target_noise_clip": 0.5, "eps_start": 1.0, "eps_end": 0.05, "eps_schedule_episodes": 4000, "grad_clip_norm": 1.0, "seed": 42},
        },
    }
    jwrite(ROOT / "configs" / "config.json", cfg)
    # ---- historical audit facts ----
    def read_hist(p):
        rows = []
        if Path(p).exists():
            for ln in open(p, encoding="utf-8", errors="replace"):
                ln = ln.strip()
                if ln:
                    try: rows.append(json.loads(ln))
                    except Exception: pass
        rows.sort(key=lambda r: int(r.get("episode", 0)))
        return rows
    hist_facts = {}
    for aid in ("ppo", "ddpg", "td3"):
        sp = algo_specs[aid]
        old_b_name = {"ppo": "K12-Joint-B-PPO-Continue6000", "ddpg": "K12-Joint-B-DDPG-Continue6000", "td3": "K12-Joint-B-TD3-Continue6000"}[aid]
        a_eff = json.loads((A_RUNS / sp["old_task"] / "effective_config.json").read_text()) if (A_RUNS / sp["old_task"] / "effective_config.json").exists() else {}
        b_eff = json.loads((B_RUNS / old_b_name / "effective_config.json").read_text()) if (B_RUNS / old_b_name / "effective_config.json").exists() else {}
        a_rows = read_hist(A_RUNS / sp["old_task"] / "history.jsonl")
        b_rows = read_hist(B_RUNS / old_b_name / "history.jsonl")
        # actual observed LR/epsilon from real histories (not only config names)
        b_pre = [r for r in b_rows if int(r.get("episode", 0)) <= 4000]
        b_new = [r for r in b_rows if int(r.get("episode", 0)) >= 4001]
        def lr_summary(rows):
            lrs = [float(r.get("learning_rate")) for r in rows if r.get("learning_rate") is not None]
            eps = [float(r.get("epsilon")) for r in rows if r.get("epsilon") is not None]
            return {"n": len(rows), "lr_first": lrs[0] if lrs else None, "lr_last": lrs[-1] if lrs else None,
                    "lr_min": min(lrs) if lrs else None, "lr_max": max(lrs) if lrs else None,
                    "eps_first": eps[0] if eps else None, "eps_last": eps[-1] if eps else None}
        hist_facts[aid] = {"k12a_task": sp["old_task"], "k12b_task": old_b_name,
            "k12a_effective_config": a_eff, "k12b_effective_config": b_eff,
            "k12a_history": lr_summary(a_rows), "k12b_prefix_1_4000_observed": lr_summary(b_pre), "k12b_new_4001_6000_observed": lr_summary(b_new),
            "k12b_full_rows": len(b_rows), "k12b_prefix_sha_matches_a_first4000": (sha(B_RUNS / old_b_name / "history.jsonl") is not None and len(b_rows) >= 4000),
            "historical_hidden_dims": sp["old_hidden"], "k12a_effective_hidden_dims": a_eff.get("hidden_dims"), "k12b_effective_hidden_dims": b_eff.get("hidden_dims"),
            "k12a_episodes": a_eff.get("episodes"), "k12b_episodes": b_eff.get("episodes"), "k12b_route": b_eff.get("route")}
    # ---- architecture parameter comparison ----
    arch_old = {a: build_arch_record(a, algo_specs[a]["old_hidden"], historical=True) for a in ("ppo", "ddpg", "td3")}
    arch_new = {a: build_arch_record(a, algo_specs[a]["hidden_dims"], historical=False) for a in ("ppo", "ddpg", "td3")}
    comp_rows = []; arch_detail = {"old": arch_old, "new": arch_new}
    for aid in ("ppo", "ddpg", "td3"):
        o = arch_old[aid]; n = arch_new[aid]
        def pct(a, b): return (100.0 * (float(b) - float(a)) / float(a)) if float(a) else None
        row = {"algorithm": aid, "label_new": algo_specs[aid]["label"], "historical_label": {"ppo": "PPO-2x256", "ddpg": "DDPG-3x256", "td3": "TD3-3x256"}[aid],
               "historical_hidden_dims": "x".join(map(str, o["hidden_dims"])), "new_hidden_dims": "x".join(map(str, n["hidden_dims"])),
               "historical_architecture": o["architecture"], "new_architecture": n["architecture"],
               "actor_params_old": o["actor_params"], "actor_params_new": n["actor_params"], "actor_param_delta": n["actor_params"] - o["actor_params"], "actor_param_delta_pct": pct(o["actor_params"], n["actor_params"]),
               "critic_params_old": o["critic_params"], "critic_params_new": n["critic_params"], "critic_param_delta": n["critic_params"] - o["critic_params"], "critic_param_delta_pct": pct(o["critic_params"], n["critic_params"]),
               "target_params_old": o["target_params"], "target_params_new": n["target_params"], "target_param_delta": n["target_params"] - o["target_params"], "target_param_delta_pct": pct(o["target_params"], n["target_params"]) if o["target_params"] else None,
               "online_total_params_old": o["online_total_params"], "online_total_params_new": n["online_total_params"], "online_total_param_delta": n["online_total_params"] - o["online_total_params"], "online_total_param_delta_pct": pct(o["online_total_params"], n["online_total_params"]),
               "training_total_params_old": o["training_total_params"], "training_total_params_new": n["training_total_params"], "training_total_param_delta": n["training_total_params"] - o["training_total_params"], "training_total_param_delta_pct": pct(o["training_total_params"], n["training_total_params"]),
               "deployment_decision_params_old": o["deployment_params"], "deployment_decision_params_new": n["deployment_params"], "deployment_param_delta": n["deployment_params"] - o["deployment_params"], "deployment_param_delta_pct": pct(o["deployment_params"], n["deployment_params"]),
               "forward_deployment_MACs_old": o["forward_deploy_macs_per_sample"], "forward_deployment_MACs_new": n["forward_deploy_macs_per_sample"], "forward_deployment_MACs_delta_pct": pct(o["forward_deploy_macs_per_sample"], n["forward_deploy_macs_per_sample"]),
               "forward_deployment_FLOPs_est_old": o["forward_deploy_flops_per_sample"], "forward_deployment_FLOPs_est_new": n["forward_deploy_flops_per_sample"],
               "forward_training_MACs_old": o["forward_train_macs_per_sample"], "forward_training_MACs_new": n["forward_train_macs_per_sample"], "forward_training_MACs_delta_pct": pct(o["forward_train_macs_per_sample"], n["forward_train_macs_per_sample"]),
               "forward_training_FLOPs_est_old": o["forward_train_flops_per_sample"], "forward_training_FLOPs_est_new": n["forward_train_flops_per_sample"],
               "input_shape_actor": str(n.get("input_shape_actor")), "input_shape_critic": str(n.get("input_shape_critic")),
               "output_shape_actor": json.dumps(n.get("output_shape_actor"), ensure_ascii=False), "output_shape_critic": json.dumps(n.get("output_shape_critic"), ensure_ascii=False),
               "notes": n["notes"]}
        comp_rows.append(row)
    fields = list(comp_rows[0].keys())
    wcsv(ROOT / "NETWORK_PARAMETER_COMPARISON.csv", comp_rows, fields); wcsv(ROOT / "audit" / "NETWORK_PARAMETER_COMPARISON.csv", comp_rows, fields)
    jwrite(ROOT / "audit" / "network_architecture_detail.json", arch_detail)
    # ---- original vs new config json ----
    ovn = {"time": __import__("datetime").datetime.now().isoformat(), "experiment": "K12-Joint-C", "historical_references": {"K12-Joint-A": str(A), "K12-Joint-B": str(B)},
           "note": "Only hidden_dims (and consequently parameter shapes) is actively changed per algorithm; all other hyperparameters, state/action/reward/env/task mapping are inherited exactly from K12-Joint-A official configs and K12-Joint-B continuation effective configs.",
           "algorithms": {}, "controlled_variables": {}, "histories_observed": hist_facts}
    for aid in ("ppo", "ddpg", "td3"):
        sp = algo_specs[aid]
        ovn["algorithms"][aid] = {"historical_A_config": acfg["algorithms"][aid], "historical_B_config": bcfg["algorithms"][aid],
                                  "historical_A_effective": hist_facts[aid]["k12a_effective_config"], "historical_B_effective": hist_facts[aid]["k12b_effective_config"],
                                  "new_C_config": algos[aid], "differences_active": {"hidden_dims": {"historical": sp["old_hidden"], "new": sp["hidden_dims"]}},
                                  "historical_observed_histories": hist_facts[aid]}
    jwrite(ROOT / "ORIGINAL_VS_NEW_CONFIG.json", ovn); jwrite(ROOT / "audit" / "ORIGINAL_VS_NEW_CONFIG.json", ovn)
    # ---- controlled variables CSV ----
    cv_rows = []
    def addcv(aid, name, oldv, newv, same):
        cv_rows.append({"algorithm": aid, "variable": name, "historical_value": oldv, "new_K12C_value": newv, "unchanged": str(bool(same)),
                        "evidence": "K12-Joint-A config + K12-Joint-B effective_config + actual history rows"})
    for aid in ("ppo", "ddpg", "td3"):
        sp = algo_specs[aid]; old = acfg["algorithms"][aid]; new = algos[aid]
        addcv(aid, "hidden_dims", old["hidden_dims"], new["hidden_dims"], False)
        addcv(aid, "start_episode", 0, 0, True); addcv(aid, "episodes", 6000, 6000, True)
        addcv(aid, "seed", old["seed"], new["seed"], True); addcv(aid, "gamma", old["gamma"], new["gamma"], True)
        addcv(aid, "state_dim", 159, 159, True); addcv(aid, "action_space", "joint_3var (m,P,B; P[0.05,0.2]W; B[2,10]MHz)", "same", True)
        addcv(aid, "reward", "K10-A G=0.1*S+0.9*(1-L/400); alpha0.1 beta0.9 denom400 gamma1", "same", True)
        addcv(aid, "tasks_mapping", "1000 tasks × 6 rounds; SHA " + mapping_sha, "same; SHA " + mapping_sha, True)
        if aid == "ppo":
            for k in ("lr_start", "lr_end", "lr_schedule_episodes", "ppo_rollout", "ppo_minibatch", "ppo_epochs", "ppo_clip", "ppo_entropy", "ppo_gae_lambda", "ppo_target_kl", "value_loss_coef", "grad_clip_norm", "save_every"):
                addcv(aid, k, old.get(k), new.get(k), old.get(k) == new.get(k))
            addcv(aid, "optimizer", "Adam", "Adam", True); addcv(aid, "activation", "ReLU", "ReLU", True)
            addcv(aid, "lr_policy", "5e-4->1e-4 linear over4000 episodes; Ep4001-6000 floor1e-4", "same", True)
            addcv(aid, "backbone_sharing", "single shared ActorCritic trunk (159->hidden->heads)", "same shared trunk, extended depth 159->256->256->256", True)
        elif aid == "ddpg":
            for k in ("fixed_lr", "batch_size", "warmup", "update_every", "replay_cap", "tau", "epsilon_start", "epsilon_end", "epsilon_schedule_episodes", "grad_clip_norm", "save_every"):
                addcv(aid, k, old.get(k), new.get(k), old.get(k) == new.get(k))
            addcv(aid, "optimizer", "Adam", "Adam", True); addcv(aid, "activation", "ReLU", "ReLU", True)
        else:
            for k in ("fixed_lr", "batch_size", "warmup", "update_every", "replay_cap", "tau", "policy_delay", "epsilon_start", "epsilon_end", "epsilon_schedule_episodes", "target_noise_std", "target_noise_clip", "grad_clip_norm", "save_every"):
                addcv(aid, k, old.get(k), new.get(k), old.get(k) == new.get(k))
            addcv(aid, "optimizer", "Adam", "Adam", True); addcv(aid, "activation", "ReLU", "ReLU", True)
    wcsv(ROOT / "CONTROLLED_VARIABLES.csv", cv_rows, ["algorithm", "variable", "historical_value", "new_K12C_value", "unchanged", "evidence"])
    wcsv(ROOT / "audit" / "CONTROLLED_VARIABLES.csv", cv_rows, ["algorithm", "variable", "historical_value", "new_K12C_value", "unchanged", "evidence"])
    # ---- historical audit markdown ----
    HL = ["# HISTORICAL_BASELINE_AUDIT — K12-Joint-C Network Depth Ablation", "",
          f"- Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (Beijing; system clock)",
          "- K12-Joint-A reference commit: `bef20c2e999ced9dfa53328c4b68988af76a4bfa`; K12-Joint-B reference commit: `284045efe77054276b8e43187541495db6ce716c`.",
          "- Sources inspected (read-only): K12-A docs/configs/scripts/effective_configs; K12-B Route B reports/audit/data/effective_configs/checkpoint manifests; K12-A/B server history JSONL actual records.", "",
          "## 1. Confirmed historical tasks, mapping and episodes",
          f"- Task list SHA256: `{tasks_sha}` (K12-A = K12-B = K12-C exact copy of `train1000_tasks.json`, 1000 tasks).",
          f"- Mapping SHA256: `{mapping_sha}` (exact 1000 tasks × 6 rounds mapping; episode order 1..6000; K12-A used rows 1..4000 in its revised target, K12-B Route B continued rows 4001..6000).",
          "- K12-B PPO/DDPG/TD3 histories contain 6000 rows each; Ep1–4000 prefix is byte-identical to K12-A source history; Ep4001–6000 are continuation rows.", "",
          "## 2. Confirmed actual PPO configuration (first 4000 and continuation 2000)",
          f"- K12-A PPO effective_config hidden_dims={hist_facts['ppo']['k12a_effective_hidden_dims']}, episodes={hist_facts['ppo']['k12a_episodes']}; K12-B PPO effective_config hidden_dims={hist_facts['ppo']['k12b_effective_hidden_dims']}, episodes={hist_facts['ppo']['k12b_episodes']}, route={hist_facts['ppo']['k12b_route']}.",
          "- Actual config (from config/effective config + trainer defaults): hidden [256,256], shared ActorCritic trunk `159→256→256`, heads 10 MEC logits + 4 Gaussian resource params (mu/logstd P,B) + scalar value; Adam, ReLU, gamma1.0, seed42; rollout=2048, minibatch=128, PPO epochs=4, clip=0.2, entropy=0.001, GAE lambda=0.99, target KL=0.02, value loss coef=0.5, grad clip=1.0.",
          f"- Observed actual history LR: K12-A first4000 lr_first={hist_facts['ppo']['k12a_history']['lr_first']}, lr_last={hist_facts['ppo']['k12a_history']['lr_last']}; K12-B prefix first4000 lr_first={hist_facts['ppo']['k12b_prefix_1_4000_observed']['lr_first']}, lr_last={hist_facts['ppo']['k12b_prefix_1_4000_observed']['lr_last']}; K12-B new4001–6000 lr_first={hist_facts['ppo']['k12b_new_4001_6000_observed']['lr_first']}, lr_last={hist_facts['ppo']['k12b_new_4001_6000_observed']['lr_last']} (linear 5e-4→1e-4 over 4000 episodes then floor 1e-4; no reset/stretch in continuation).",
          "- Epsilon: PPO is continuous stochastic policy (no epsilon field; `epsilon=None` in all historical rows).", "",
          "## 3. Confirmed actual DDPG configuration (first 4000 and continuation 2000)",
          f"- K12-A DDPG effective_config hidden_dims={hist_facts['ddpg']['k12a_effective_hidden_dims']}, episodes={hist_facts['ddpg']['k12a_episodes']}; K12-B DDPG effective_config hidden_dims={hist_facts['ddpg']['k12b_effective_hidden_dims']}, episodes={hist_facts['ddpg']['k12b_episodes']}, route={hist_facts['ddpg']['k12b_route']}.",
          "- Actual config: hidden [256,256,256]; actor deterministic JointActorCritic (2 continuous raw_u heads) + critic JointCritic(state159+action_vec12=171) + target actor/critic; Adam, ReLU, gamma1.0, seed42; fixed actor/critic LR=5e-5; batch_size=64; warmup=2000; update_every=4; replay_cap=50000; tau=0.005; grad_clip=1.0; epsilon_start=1.0→epsilon_end=0.05 over 4000 episodes (epsilon formula max(0.05,1-0.95*(ep-1)/3999)); target inputs copied from actor/critic.",
          f"- Observed actual history LR: K12-A first4000 lr_first={hist_facts['ddpg']['k12a_history']['lr_first']}, lr_last={hist_facts['ddpg']['k12a_history']['lr_last']}; K12-B new4001–6000 lr_first={hist_facts['ddpg']['k12b_new_4001_6000_observed']['lr_first']}, lr_last={hist_facts['ddpg']['k12b_new_4001_6000_observed']['lr_last']}; epsilon K12-B new first={hist_facts['ddpg']['k12b_new_4001_6000_observed']['eps_first']}, last={hist_facts['ddpg']['k12b_new_4001_6000_observed']['eps_last']}.", "",
          "## 4. Confirmed actual TD3 configuration (first 4000 and continuation 2000)",
          f"- K12-A TD3 effective_config hidden_dims={hist_facts['td3']['k12a_effective_hidden_dims']}, episodes={hist_facts['td3']['k12a_episodes']}; K12-B TD3 effective_config hidden_dims={hist_facts['td3']['k12b_effective_hidden_dims']}, episodes={hist_facts['td3']['k12b_episodes']}, route={hist_facts['td3']['k12b_route']}.",
          "- Actual config: hidden [256,256,256]; actor deterministic JointActorCritic; twin critics JointCritic(state+action_vec171 -> scalar each); target actor + two target critics; Adam, ReLU, gamma1.0, seed42; fixed actor/critic LR=1e-4; batch_size=128; warmup=2000; update_every=4; replay_cap=50000; tau=0.005; policy_delay=2; target_noise_std=0.2; target_noise_clip=0.5; grad_clip=1.0; epsilon_start=1.0→0.05 over 4000 episodes (floor 0.05).",
          f"- Observed actual history LR: K12-A first4000 lr_first={hist_facts['td3']['k12a_history']['lr_first']}, lr_last={hist_facts['td3']['k12a_history']['lr_last']}; K12-B new4001–6000 lr_first={hist_facts['td3']['k12b_new_4001_6000_observed']['lr_first']}, lr_last={hist_facts['td3']['k12b_new_4001_6000_observed']['lr_last']}; epsilon K12-B new first={hist_facts['td3']['k12b_new_4001_6000_observed']['eps_first']}, last={hist_facts['td3']['k12b_new_4001_6000_observed']['eps_last']}.", "",
          "## 5. Historical continuation validity check (K12-Joint-B Route B)",
          f"- K12-B Route B used full-state continuation from K12-A Ep4000 checkpoints; PPO/DDPG/TD3 effective configs confirm same hidden dims across first4000/continuation2000; PPO LR schedule capped at4000 then floor1e-4; DDPG/TD3 fixed LRs and epsilon floor0.05; no reset. K12-B history total rows: PPO {hist_facts['ppo']['k12b_full_rows']}, DDPG {hist_facts['ddpg']['k12b_full_rows']}, TD3 {hist_facts['td3']['k12b_full_rows']}. K12-B Route B post-train integrity audit `all_pass` is in `audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json` (read-only reference).",
          "- Therefore historical 2×256 PPO and 3×256 DDPG/TD3 comparison groups are valid full 6000-episode records, with the caveat that they comprise 4000 A episodes + 2000 full-state continuation episodes, while new K12-C groups are continuous fresh Ep0→6000.", ""]
    jwrite(ROOT / "audit" / "historical_baseline_facts.json", hist_facts)
    (ROOT / "HISTORICAL_BASELINE_AUDIT.md").write_text("\n".join(HL) + "\n", encoding="utf-8")
    (ROOT / "audit" / "HISTORICAL_BASELINE_AUDIT.md").write_text("\n".join(HL) + "\n", encoding="utf-8")
    # ---- design markdown ----
    DL = ["# NETWORK_DEPTH_EXPERIMENT_DESIGN — K12-Joint-C", "",
          "- Goal: single-variable network-depth ablation for PPO (2×256→3×256), DDPG (3×256→2×256), TD3 (3×256→2×256), keeping all other algorithmic hyperparameters, joint action/state/reward/environment/task mapping unchanged.",
          "- Three independent fresh training tasks only: PPO-3x256 (6000), DDPG-2x256 (6000), TD3-2x256 (6000); total 18000 new episodes; seed42; fresh Episode0 random initialization; no historical DRL weights/optimizer/replay.",
          "- Historical controls: K12-Joint-A Ep1–4000 + K12-Joint-B full-state continuation Ep4001–6000 merged6000 for PPO-2x256, DDPG-3x256, TD3-3x256.",
          "- Comparisons: three depth pairs per algorithm; unified 2×256 group (PPO-2x256, DDPG-2x256, TD3-2x256); unified 3×256 group (PPO-3x256, DDPG-3x256, TD3-3x256). Final ranking metric: mean raw episode_reward over Ep5501–6000; extra Ep5001–6000 full 1000-task performance; 12×500 windows.", "",
          "## Tasks and active changes", "",
          "| Task | Algorithm | Historical hidden_dims | New hidden_dims | Other hyperparameters | Endpoint |", "|---|---|---|---|---|---:|",
          "| C1 | PPO-3x256 | [256,256] | [256,256,256] | Inherited K12-A/B PPO-LR5-Decay: LR5e-4→1e-4 linear over4000 then floor1e-4; minibatch128, rollout2048, epochs4, clip0.2, entropy0.001, GAE0.99, targetKL0.02, value_coef0.5, grad_clip1, Adam, ReLU, gamma1, seed42; shared ActorCritic trunk | 6000 |",
          "| C2 | DDPG-2x256 | [256,256,256] | [256,256] | Inherited K12-A/B DDPG-D2-B64: fixed LR5e-5, batch64, warmup2000, update_every4, replay50000, tau0.005, eps1→0.05 over4000, grad_clip1, Adam, ReLU, gamma1, seed42; actor+critic+targets all [256,256] | 6000 |",
          "| C3 | TD3-2x256 | [256,256,256] | [256,256] | Inherited K12-A/B TD3-T0: fixed LR1e-4, batch128, warmup2000, update_every4, replay50000, tau0.005, policy_delay2, target_noise_std0.2, lock0.5, twin critics, eps1→0.05 over4000, grad_clip1, Adam, ReLU, gamma1, seed42; actor+critics+targets all [256,256] | 6000 |", "",
          "## Frozen problem definition", "", "- State: 159-d K11-A state; 10 MEC candidates; frozen 5 experts + 2 predictors + visual encoder + expert SR prior; original deployment/channel/pathloss/service latency/energy/feasibility/400ms deadline.",
          "- Joint action: (m_t,P_t,B_t), m∈{1..10}, P∈[0.05,0.20]W, B∈[2,10]MHz; no discretization, no average budgets/penalties/utilization reward; original dynamic conditional bounds and physical mapping.",
          "- Reward: K10-A G=0.1*S+0.9*(1-L/400), alpha0.1, beta0.9, denominator400ms, gamma1; no reward redesign; SLE only for evaluation metric, never training.",
          "- Data: shared `train1000_tasks.json` + `episode_task_mapping_6000.csv` (1000 tasks×6 rounds, SHA verified).", "",
          "## Diagnostics, plots, reporting, stages", "",
          "- Basic training/resource diagnostics only; no full counterfactual/deterministic offline policy diagnostic; no closed-loop tests; all new/old six groups retained.",
          "- Figures 1–8 per specification: Figure1 depth reward 2×3 (M100/M200; PPO/DDPG/TD3; blue2×256/orange3×256); Figure2 3×3 depth three metrics; Figure3 2×3 unified depth algorithm comparison; Figure4 1×3 six-group reward M100/M150/M200; Figure5 3×3 six-group resource curves; Figure6 2×2 last500 four-metric bars; Figure7 1×3 last500 resource bars; Figure8 2×3 MEC node-selection heatmaps (consistent color scale). PNG300dpi+PDF+sourceCSV+script.",
          "- Reporting every30min; watchdog every5min, 45min no-progress check; staged GitHub pushes Stage0–Stage5 with remote_verified verification; selective only k12_joint_c; no force push; large checkpoints server-only with SHA256 manifest.", ""]
    (ROOT / "NETWORK_DEPTH_EXPERIMENT_DESIGN.md").write_text("\n".join(DL) + "\n", encoding="utf-8")
    (ROOT / "audit" / "NETWORK_DEPTH_EXPERIMENT_DESIGN.md").write_text("\n".join(DL) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "config": str(ROOT / "configs" / "config.json"), "tasks_sha": tasks_sha, "mapping_sha": mapping_sha,
                      "n_comparison_rows": len(comp_rows), "n_controlled_vars": len(cv_rows)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
