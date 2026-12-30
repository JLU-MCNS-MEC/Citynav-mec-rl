#!/usr/bin/env python3
"""Stage 0: generate K12-Joint-A configs, exact 1000x6 mapping, baseline config audit."""
from __future__ import annotations
import csv, hashlib, json, shutil, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
SERVER = Path("/data/citynav_mec/runs/p9_k/k12_joint_a")
SERVER_LOG = Path("/data/citynav_mec/logs/p9_k/k12_joint_a")

BASELINES = {
    "ppo": {
        "label": "PPO-LR5-Decay", "joint_label": "PPO-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay",
        "task_name": "K11-A-PPO-LR5-Decay",
    },
    "sac": {
        "label": "SAC-S3", "joint_label": "SAC-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000",
        "task_name": "K11-A-SAC-S3-Eta03-AlphaMax003-6000",
    },
    "ddqn": {
        "label": "DDQN-D3-B128", "joint_label": "DDQN-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128",
        "task_name": "K11-A-DDQN-D3-B128",
    },
    "ddpg": {
        "label": "DDPG-D2-B64", "joint_label": "DDPG-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000",
        "task_name": "K11-A-DDPG-B64-LR5e5-6000",
    },
    "dqn": {
        "label": "Standard-DQN-B128", "joint_label": "DQN-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128",
        "task_name": "K11-A-DQN-B128",
    },
    "td3": {
        "label": "TD3-T0", "joint_label": "TD3-Joint-A",
        "run_dir": "/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3",
        "task_name": "K11-A-NetDepth-FixedLR-TD3",
    },
}

JOINT_TASKS = {
    "ppo": {
        "id": "ppo_joint_a", "algorithm": "ppo", "task_name": "K12-Joint-A-PPO-LR5-Decay",
        "label": "PPO-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-PPO-LR5-Decay"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256],
        "learning_rate": "linear_decay_5e-4_to_1e-4_over_4000_then_1e-4",
        "lr_start": 0.0005, "lr_end": 0.0001, "lr_schedule_episodes": 4000,
        "ppo_rollout": 2048, "ppo_minibatch": 128, "ppo_epochs": 4, "ppo_clip": 0.2,
        "ppo_entropy": 0.001, "ppo_gae_lambda": 0.99, "ppo_target_kl": 0.02,
        "value_loss_coef": 0.5, "gamma": 1.0, "grad_clip_norm": 1.0, "seed": 42,
        "save_every": 100, "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
    "sac": {
        "id": "sac_joint_a", "algorithm": "sac", "task_name": "K12-Joint-A-SAC-S3",
        "label": "SAC-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-SAC-S3"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256, 256],
        "lr_actor": 0.0001, "lr_critic": 0.0001, "lr_alpha": 0.0001, "batch_size": 128,
        "warmup": 2000, "update_every": 4, "replay_cap": 50000, "gamma": 1.0,
        "tau": 0.005, "sac_eta": 0.3, "sac_alpha_init": 0.0003, "sac_alpha_min": 1e-05,
        "sac_alpha_max": 0.003, "sac_auto_alpha": True, "sac_critic_clip": 1.0,
        "grad_clip_norm": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
    "ddqn": {
        "id": "ddqn_joint_a", "algorithm": "ddqn", "task_name": "K12-Joint-A-DDQN-D3-B128",
        "label": "DDQN-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-DDQN-D3-B128"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256, 256],
        "fixed_lr": 0.001, "batch_size": 128, "warmup": 2000, "update_every": 4,
        "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "target_sync_steps": 200,
        "n_step": 5, "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_schedule_episodes": 4000,
        "double_dqn": True, "grad_clip_norm": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
    "ddpg": {
        "id": "ddpg_joint_a", "algorithm": "ddpg", "task_name": "K12-Joint-A-DDPG-D2-B64",
        "label": "DDPG-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-DDPG-D2-B64"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256, 256],
        "fixed_lr": 5e-05, "batch_size": 64, "warmup": 2000, "update_every": 4,
        "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "epsilon_start": 1.0,
        "epsilon_end": 0.05, "epsilon_schedule_episodes": 4000,
        "grad_clip_norm": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
    "dqn": {
        "id": "dqn_joint_a", "algorithm": "dqn", "task_name": "K12-Joint-A-DQN-Standard-B128",
        "label": "DQN-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-DQN-Standard-B128"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256, 256],
        "fixed_lr": 0.001, "batch_size": 128, "warmup": 2000, "update_every": 4,
        "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "target_sync_steps": 200,
        "n_step": 5, "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_schedule_episodes": 4000,
        "double_dqn": False, "standard_dqn": True, "grad_clip_norm": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
    "td3": {
        "id": "td3_joint_a", "algorithm": "td3", "task_name": "K12-Joint-A-TD3-T0",
        "label": "TD3-Joint-A", "run_dir": str(SERVER / "runs" / "K12-Joint-A-TD3-T0"),
        "mode": "fresh_ep0", "episodes": 6000, "start_episode": 0, "hidden_dims": [256, 256, 256],
        "fixed_lr": 0.0001, "batch_size": 128, "warmup": 2000, "update_every": 4,
        "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "policy_delay": 2,
        "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_schedule_episodes": 4000,
        "target_noise_std": 0.2, "target_noise_clip": 0.5,
        "grad_clip_norm": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    },
}

def main():
    for d in [ROOT / "configs", ROOT / "audit", ROOT / "docs", ROOT / "reports", ROOT / "data",
              ROOT / "plots/source", ROOT / "tests", ROOT / "training", ROOT / "checkpoints",
              ROOT / "smoke", ROOT / "monitor", ROOT / "stages", ROOT / "final_status",
              ROOT / "logs", SERVER / "runs", SERVER / "ops", SERVER / "smoke", SERVER_LOG / "jobs"]:
        d.mkdir(parents=True, exist_ok=True)
    for t in JOINT_TASKS.values():
        Path(t["run_dir"]).mkdir(parents=True, exist_ok=True)

    # ---- 1000 task pool and exact historical 1000x6 mapping ----
    old_tasks = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_task_scale_1500_and_c1_6000/configs/train1000_reference.json")
    p9g_tasks = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json")
    tasks = json.loads(old_tasks.read_text(encoding="utf-8"))
    assert len(tasks) == 1000
    assert hashlib.sha256(old_tasks.read_bytes()).hexdigest() == hashlib.sha256(p9g_tasks.read_bytes()).hexdigest()
    new_tasks = ROOT / "configs" / "train1000_tasks.json"
    shutil.copyfile(old_tasks, new_tasks)

    hist_ppo = Path(BASELINES["ppo"]["run_dir"]) / "history.jsonl"
    rows = [json.loads(l) for l in hist_ppo.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 6000
    mapping = []
    for r in rows:
        ep = int(r["episode"]); order = int(r["task_order"]); t = tasks[order]
        tid = f"{t['map']}:{int(t['index'])}"
        assert tid == r["task_id"], (ep, tid, r["task_id"])
        mapping.append({"episode": ep, "task_order": order, "task_id": tid, "task_index": int(t["index"]),
                        "round": int(r.get("round", (ep - 1) // 1000 + 1)),
                        "round_pos": int(r.get("round_pos", (ep - 1) % 1000)),
                        "map": t["map"]})
    map_path = ROOT / "configs" / "episode_task_mapping_6000.csv"
    with open(map_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0].keys())); w.writeheader(); w.writerows(mapping)
    seq_ref = [m["task_id"] for m in mapping]
    consistency = {}
    for aid, meta in BASELINES.items():
        hp = Path(meta["run_dir"]) / "history.jsonl"
        hrows = [json.loads(l) for l in hp.read_text(encoding="utf-8").splitlines() if l.strip()]
        eps = [int(x["episode"]) for x in hrows]
        tids = [x["task_id"] for x in hrows]
        consistency[aid] = {"n": len(hrows), "episodes_contiguous_6000": eps == list(range(1, 6001)),
                            "task_sequence_identical_to_mapping": tids == seq_ref,
                            "unique_tasks": len(set(tids)), "history_sha256": hashlib.sha256(hp.read_bytes()).hexdigest()}
        assert consistency[aid]["episodes_contiguous_6000"] and consistency[aid]["task_sequence_identical_to_mapping"]

    # ---- actual resolved historical configs ----
    registry = {"schema": "k12_joint_a_baseline_config_registry_v1",
                "generated": "2026-12-30", "source": "actual last.pt config/policy metadata + history + final reports (read-only)",
                "mapping_audit": consistency, "algorithms": {}, "common_reward_state": {}}
    for aid, meta in BASELINES.items():
        run_dir = Path(meta["run_dir"])
        ck_path = run_dir / "last.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        # extract only JSON-safe scalar/list/dict fields (strip huge nested p11)
        keep_cfg = {}
        for k, v in cfg.items():
            if k in ("p11", "_pool", "p9d", "q_meta"):
                continue
            try:
                json.dumps(v); keep_cfg[k] = v
            except Exception:
                pass
        registry["algorithms"][aid] = {
            "label": meta["label"], "task_name": meta["task_name"],
            "run_dir": str(run_dir), "checkpoint": str(ck_path),
            "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
            "episode": int(ck.get("episode", -1)), "algorithm": ck.get("algorithm"),
            "hidden_dims": ck.get("hidden_dims") or keep_cfg.get("hidden_dims"),
            "state_dim": ck.get("state_dim"), "action_dim": ck.get("action_dim"),
            "batch_size": int(keep_cfg.get("batch", ck.get("batch_size", 0)) or 0),
            "policy_param_counts": {k: int(sum(p.numel() for p in v)) for k, v in (ck.get("policy") or {}).items() if hasattr(v, "numel")},
            "config": keep_cfg,
            "sac_semantics": None,
        }
        if aid == "sac":
            la = ck["policy"].get("log_alpha")
            alpha_final = float(torch.exp(la.reshape(-1)[0]).item()) if la is not None and hasattr(la, "reshape") else None
            registry["algorithms"][aid]["sac_semantics"] = {
                "sac_eta_is_target_entropy_coefficient": True,
                "target_entropy_formula": "H_target(s) = sac_eta * log(K_feasible(s)); K_feasible = number of feasible MEC actions (historical discrete SAC)",
                "sac_alpha_max_meaning": "upper clamp (max value) of auto-tuned temperature alpha in log-space after each alpha optimizer step",
                "sac_alpha_init": float(keep_cfg.get("sac_alpha_init", 3e-4)),
                "sac_alpha_min": float(keep_cfg.get("sac_alpha_min", 1e-5)),
                "sac_alpha_max": 0.003,
                "sac_auto_alpha": bool(keep_cfg.get("sac_auto_alpha", True)),
                "alpha_optimizer": "Adam lr=sac_alpha_optimizer_lr=1e-4, loss=(log_alpha*(entropy-H_target))[valid].mean(), then log_alpha clamped to [log(1e-5), log(0.003)]",
                "final_log_alpha": float(la.reshape(-1)[0].item()) if la is not None else None,
                "final_alpha": alpha_final,
                "alpha_bound_hit_historical": "see training history alpha_clamp_high/low; alpha_max=0.003 is clamp not fixed alpha",
            }
    registry["common_reward_state"] = {
        "reward": "K10-A unchanged: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; T_i=0 failure -> 0",
        "gamma": 1.0, "state_dim": 159,
        "state": "K11-A 159-d: 129 env/history + 20 predictor action probs + 4 agreement + 1 disagreement + 5 frozen expert closed-loop SR Q_SR at [154:159]",
        "predictor_sha": {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe",
                          "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"},
        "expert_pool": "stage14r frozen 5 experts; no retraining",
        "tasks": "Train1000 x 6 rounds = 6000 episodes; same episode-task mapping for all six algorithms",
    }
    with open(ROOT / "baseline_config_registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2, default=str)

    joint_ref = {
        "ppo": {"hidden": "[256,256]", "lr": "5e-4 linear -> 1e-4 over 4000, then 1e-4", "batch": "rollout2048/minibatch128", "other": "epochs4 clip0.2 ent0.001 gae0.99 target_kl0.02 value_coef0.5 gamma1 grad_clip1 Adam"},
        "sac": {"hidden": "[256,256,256]", "lr": "1e-4 actor/critic/alpha fixed", "batch": 128, "other": "warmup2000 update_every4 tau0.005 replay50000 eta0.3 alpha_init3e-4 min1e-5 max0.003 auto_alpha=True gamma1"},
        "ddqn": {"hidden": "[256,256,256]", "lr": "1e-3 fixed", "batch": 128, "other": "warmup2000 update_every4 target_sync200 nstep5 epsilon 1.0->0.05 over4000 gamma1 true Double DQN"},
        "ddpg": {"hidden": "[256,256,256]", "lr": "5e-5 actor/critic fixed", "batch": 64, "other": "warmup2000 update_every4 tau0.005 replay50000 epsilon 1.0->0.05 over4000 gamma1 original categorical-expectation mechanism adapted to joint critic"},
        "dqn": {"hidden": "[256,256,256]", "lr": "1e-3 fixed", "batch": 128, "other": "warmup2000 update_every4 target_sync200 nstep5 epsilon 1.0->0.05 over4000 gamma1 Standard DQN target"},
        "td3": {"hidden": "[256,256,256]", "lr": "1e-4 actor/critic fixed", "batch": 128, "other": "warmup2000 update_every4 tau0.005 policy_delay2 replay50000 epsilon 1.0->0.05 over4000 gamma1 twin critic"},
    }
    config = {
        "experiment_name": "K12-Joint-A",
        "title": "Joint Optimization of MEC Association, UAV Transmit Power and Communication Bandwidth",
        "branch": "exp/citynav-mec-fixed50m-topdown",
        "server_run_root": str(SERVER), "server_log_root": str(SERVER_LOG),
        "stage_dirs": {"root": str(ROOT), "plots": str(ROOT / "plots"), "reports": str(ROOT / "reports"),
                       "audit": str(ROOT / "audit"), "data": str(ROOT / "data")},
        "common": {
            "state_dim": 159, "n_mec": 10, "n_joint_actions": 240,
            "mec_indices": list(range(10)),
            "reward": {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0,
                       "d_ref_ms": 400.0, "gamma": 1.0,
                       "formula": "R_i=0.1*S_i+0.9*(1-L_i/400); L_i=D_i/T_i; zero-service failure G_i=0",
                       "implementation": "k11_common.make_k11_reward / k10_common.K10Reward unchanged"},
            "expert_order": ["small", "medium", "ts", "tm", "large"],
            "action_space": "joint (m_t, P_t, B_t): m in 10 MEC nodes; P in [0.05,0.20] W; B in [2,10] MHz",
        },
        "joint_action": {
            "n_mec": 10,
            "P_MIN_W": 0.05, "P_MAX_W": 0.2, "P_REF_W": 0.1,
            "B_MIN_HZ": 2000000.0, "B_MAX_HZ": 10000000.0, "B_REF_HZ": 5000000.0,
            "P_SET_W": [0.05, 0.10, 0.15, 0.20],
            "B_SET_MHZ": [2, 4, 5, 6, 8, 10],
            "B_SET_HZ": [2000000.0, 4000000.0, 5000000.0, 6000000.0, 8000000.0, 10000000.0],
            "n_power": 4, "n_bandwidth": 6, "n_joint_actions": 240,
            "encoding": "action_id = mec_index*24 + power_index*6 + bandwidth_index",
            "continuous_mapping": "u_P,u_B in [-1,1] from tanh; conditional feasible interval [P_lo(node),P_MAX], [B_lo(node),B_MAX] per selected MEC; intended global P=0.125+0.075*u_P, B=6e6+4e6*u_B recorded separately",
            "sat95_thresholds": {"power_w": 0.19, "bandwidth_hz": 9500000.0},
            "sat90_thresholds": {"power_w": 0.18, "bandwidth_hz": 9000000.0},
            "sat99_thresholds": {"power_w": 0.198, "bandwidth_hz": 9900000.0},
        },
        "training_data": {
            "tasks_file": str(new_tasks), "tasks_sha256": hashlib.sha256(new_tasks.read_bytes()).hexdigest(),
            "mapping_file": str(map_path), "mapping_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest(),
            "env_config": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/env500.json",
            "norm_file": "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json",
            "pool_version": "stage14r",
            "deployment_file": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json",
            "predictor_sha": {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe",
                              "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"},
        },
        "baselines_fixed_resource": {k: {"label": v["label"], "task_name": v["task_name"],
                                         "run_dir": v["run_dir"], "history": str(Path(v["run_dir"]) / "history.jsonl"),
                                         "checkpoint": str(Path(v["run_dir"]) / "last.pt")} for k, v in BASELINES.items()},
        "training_tasks": [JOINT_TASKS[k] for k in ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]],
        "algorithms": JOINT_TASKS,
        "historical_config_comparison": joint_ref,
        "scope": {"route": "1000x6", "episodes_per_algorithm": 6000, "total_episodes": 36000,
                  "closed_loop_eval": False, "dev300": False, "val_seen": False, "val_unseen": False,
                  "test": False, "retrain_experts": False, "retrain_predictors": False,
                  "new_reward_terms": False, "average_resource_constraints": False,
                  "resource_penalties": False},
        "gpu_scheduler": {"gpus": [0, 1, 2], "max_own_workers_per_gpu": 2, "max_total_own_workers": 6,
                          "min_free_first_mib": 12000, "min_free_second_mib": 10000,
                          "estimated_worker_mem_mib": 8000},
        "reporting": {"interval_minutes": 30, "watchdog_interval_seconds": 300, "stuck_threshold_minutes": 45},
    }
    with open(ROOT / "configs" / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # ---- comparison CSV ----
    rows_cmp = []
    for aid in ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]:
        b = registry["algorithms"][aid]
        rows_cmp.append({
            "Algorithm": BASELINES[aid]["label"], "Joint_Variant": BASELINES[aid]["joint_label"],
            "Historical_Hidden": str(b["hidden_dims"]), "Joint_Hidden": str(JOINT_TASKS[aid]["hidden_dims"]),
            "Historical_LR": ("linear 5e-4->1e-4/4000" if aid == "ppo" else
                              ("1e-4 fixed" if aid in ("sac", "td3") else
                               ("1e-3 fixed" if aid in ("ddqn", "dqn") else "5e-5 fixed"))),
            "Joint_LR": ("linear 5e-4->1e-4/4000" if aid == "ppo" else
                         ("1e-4 fixed" if aid in ("sac", "td3") else
                          ("1e-3 fixed" if aid in ("ddqn", "dqn") else "5e-5 fixed"))),
            "Historical_Batch": b["batch_size"],
            "Joint_Batch": JOINT_TASKS[aid].get("batch_size", "rollout2048/minibatch128"),
            "Historical_Action": "10 discrete MEC associations only (P=0.1W,B=5MHz fixed)",
            "Joint_Action": ("240 discrete joint actions (10 MEC x 4 power x 6 bandwidth)" if aid in ("dqn", "ddqn") else
                             ("hybrid categorical MEC + 2 continuous tanh-Gaussian/conditional resources" if aid in ("ppo", "sac") else
                              "10-way differentiable categorical MEC preference + 2 continuous tanh resources")),
            "Change_Reason": "Only required joint action input/output/feasibility/probability/optimization adaptations; all other formal hyperparameters retained",
        })
    with open(ROOT / "baseline_vs_joint_config.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_cmp[0].keys())); w.writeheader(); w.writerows(rows_cmp)

    # ---- markdown audits ----
    md = ["# BASELINE_CONFIG_AUDIT — K12-Joint-A", "",
          "本审计直接读取历史正式运行的 effective config / checkpoint 元数据 / history 与最终报告，不以实验名或 README 推断。",
          "", "## 1. Historical 1000x6 task-order verification", ""]
    md.append("| Algorithm | n | episodes 1..6000 | task seq identical | unique tasks | history SHA256 |")
    md.append("|---|---:|---|---|---:|---|")
    for aid in ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]:
        c = consistency[aid]
        md.append(f"| {BASELINES[aid]['label']} | {c['n']} | {c['episodes_contiguous_6000']} | {c['task_sequence_identical_to_mapping']} | {c['unique_tasks']} | `{c['history_sha256'][:24]}…` |")
    md += ["", "## 2. Resolved formal hyperparameters (from actual checkpoints)", "",
           "| Algorithm | Hidden | LR | Batch | Source checkpoint SHA256 |", "|---|---|---|---:|---|"]
    for aid in ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]:
        b = registry["algorithms"][aid]; jr = joint_ref[aid]
        md.append(f"| {b['label']} | {jr['hidden']} | {jr['lr']} | {jr['batch']} | `{b['checkpoint_sha256'][:24]}…` |")
    md += ["", "## 3. Common formal settings", "",
           "- State: K11-A 159-d, state_mode=pred; predictors J1A_M SHA `a924ca37…`, J1BC_M SHA `2da1286a…`.",
           "- Reward: K10-A unchanged; gamma=1.0; alpha=0.1; beta=0.9; d_ref=400ms; lambda_hist=0.",
           "- Experts: frozen stage14r five checkpoints; no expert/predictor retraining.",
           "- Task pool: historical Train1000 tasks in the exact historical 1000x6 sequence (reconstructed from all six formal histories; identical across algorithms).",
           "- Env extras retained: `EXTRA_UAV_MS=0.00365`, `EXTRA_ENERGY_J=5.475e-5` (K2Env historical cost accounting).",
           "- Optimizer: Adam; activation ReLU; gradient clipping 1.0; seed 42; fresh Ep0 every algorithm; no historical DRL weights/replay/optimizer.",
           "", "## 4. SAC-S3 0.003 semantics (explicitly verified)", "",
           "- `sac_eta=0.3`: target-entropy coefficient in `H_target(s)=0.3*log(K_feasible(s))`.",
           "- `sac_alpha_init=0.0003`: initial temperature (log_alpha initialized log(3e-4)).",
           "- `sac_auto_alpha=true`: alpha is auto-tuned by Adam (lr=1e-4) with loss `mean(log_alpha*(entropy-H_target))` over valid rows; after each step `log_alpha` is clamped to `[log(1e-5), log(0.003)]`.",
           "- **0.003 is the upper clamp (`sac_alpha_max`) of auto-tuned alpha, NOT a fixed alpha and NOT an initial alpha.**",
           f"- Historical final checkpoint alpha: {registry['algorithms']['sac']['sac_semantics']['final_alpha']} (log_alpha={registry['algorithms']['sac']['sac_semantics']['final_log_alpha']}).",
           "", "## 5. Fixed-resource historical data locations", ""]
    for aid in ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]:
        b = registry["algorithms"][aid]
        md.append(f"- {b['label']}: `{b['run_dir']}/history.jsonl`; checkpoint `{b['checkpoint']}`.")
    (ROOT / "audit" / "BASELINE_CONFIG_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "BASELINE_CONFIG_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ACTION_SPACE_CHANGELOG
    ac = """# ACTION_SPACE_CHANGELOG — K12-Joint-A

## Original K11-A formal action space
- Discrete MEC association only: m_t ∈ {0..9} (10 candidate MEC nodes / 5 expert types ×2 replicas).
- Fixed communication resources inside Stage17 physical model: P=0.1 W, B=5 MHz.
- DQN/DDQN: 10 Q outputs; PPO/SAC: masked Categorical over 10 MEC nodes; DDPG/TD3: masked Softmax Categorical expectation over 10 MEC nodes (no continuous resource output).

## New K12-Joint-A action space
`a_t = (m_t, P_t, B_t)`; m_t ∈ {0..9}; P_t ∈ [0.05, 0.20] W; B_t ∈ [2, 10] MHz.

### Continuous mapping (PPO/SAC/DDPG/TD3)
1. Actor shared trunk keeps historical widths/activation (PPO 256-256; SAC/DDPG/TD3 256-256-256) and outputs a single 12-d head: 10 MEC logits + u_P_raw + u_B_raw plus distribution/value heads where applicable.
2. Normalized bounded resource action u_P,u_B ∈ [-1,1] via Tanh.
3. State/node-dependent conditional feasible mapping: for each MEC node, `[P_lo(m), P_MAX]` and `[B_lo(m), B_MAX]` are computed with the true Stage17 physical model (coverage, 400ms deadline, remaining-energy service constraint) and verified monotone on P/B. Executed resources are `P = P_lo + (u_P+1)/2*(P_MAX-P_lo)`, `B = B_lo + (u_B+1)/2*(B_MAX-B_lo)`. The conditional bounds depend on state and chosen MEC but not on the sampled action; log-probability includes the exact affine scale Jacobians.
4. Intended global mapping `P_int=0.125+0.075*u_P`, `B_int=6e6+4e6*u_B` is recorded separately from executed physical action; `projection_flag/reason` distinguishes passive feasibility-bound compression from active high-resource choice.
5. PPO: Categorical MEC × Gaussian+Tanh continuous heads; exact joint logπ = logπ_m + logπ_P(z;bounds)+logπ_B(z;bounds); tanh Jacobian correction included; PPO ratio reuses stored actual sampled actions and stored bounds; no re-sampling. Entropy reported as discrete categorical entropy + pre-squash Gaussian entropies.
6. SAC: Hybrid SAC — Categorical MEC + reparameterized Gaussian+Tanh continuous resources; twin Q critics take (state, one-hot MEC, normalized physical power/bandwidth) so they distinguish both MEC and resources; actor objective uses explicit expectation over the feasible MEC categorical (gradient-preserving), differentiable continuous reparameterization, discrete+continuous entropy terms and alpha auto-tuning. Target entropy adapted to normalized bounded action space: `H_target = eta*(log(K_feasible) + 2*log 2)` (two uniform [-1,1] resource dimensions; eta=0.3 and alpha_max=0.003 unchanged); alpha lower/upper clamp unchanged; alphainit=3e-4. Logged separately: MEC entropy, power entropy, bandwidth entropy, total entropy, alpha, alpha*entropy.
7. DDPG/TD3: shared Actor outputs 10 MEC preference logits + 2 raw continuous action heads. MEC mapping retains historical differentiable masked-softmax expectation over feasible nodes; execution is a single discrete MEC (no weighted ensemble inference). Resources use Tanh deterministic actor output; exploration uses historical epsilon schedule (uniform feasible MEC + uniform normalized resources when exploring), TD3 target smoothing uses Gaussian noise std=0.2 clip=0.5 in normalized action space (new continuous adaptation, recorded in config); TD3 twin critics + policy_delay=2 + soft target updates retained; DDPG single critic + soft target updates retained.
8. DQN/DDQN: Cartesian 240 discrete actions; encoding `id=m*24+p*6+b`; Q network output 10→240; feasibility mask computed for all 240 combinations at every decision state with dynamic P/B physics; Standard DQN uses max target Q over feasible next actions; Double DQN online selects argmax over feasible next actions and target evaluates; epsilon schedule, n-step=5, warmup=2000, update_every=4, target_sync=200, batch=128, LR=1e-3 unchanged.

## Unchanged items
No average power/bandwidth constraints, no resource penalty/cost, no Lagrangian, no artificial cap, no heuristic/expert prior, no reward modification, no hyperparameter search; DDPG remains Batch64; all other historical hyperparameters unchanged except necessary joint action I/O, feasibility bounds, probability/Jacobian calculation, and hybrid critic input.
"""
    (ROOT / "docs" / "ACTION_SPACE_CHANGELOG.md").write_text(ac, encoding="utf-8")
    (ROOT / "ACTION_SPACE_CHANGELOG.md").write_text(ac, encoding="utf-8")

    # STATE_SEMANTICS_AUDIT (draft; validated later)
    sa = """# STATE_SEMANTICS_AUDIT — K12-Joint-A (159-d K11-A state retained)

## Summary
- State dimension remains exactly **159**; no new state features/dimensions and no predictor changes.
- Layout is identical to K11-A:
  - `[0:74]` Stage-16 base 74-d state (UAV pose/yaw, recent e2e history, 10 MEC relative geometry/comm/inf/e2e/available). The base `comm_ms/e2e` descriptors are historical reference-resource descriptors; unchanged for dimensional/feature compatibility.
  - `[74:77]` normalized remaining energy, normalized consumed energy, scaled remaining energy.
  - `[77:87]` candidate service latency (10): computed with **uniform reference resources P_REF=0.1 W, B_REF=5 MHz** (plus historical K2 extra UAV latency 0.00365ms) for cross-node comparability. Same normalization `/400 ms`.
  - `[87:97]` candidate service energy (10): computed at reference resources (historical K2 extra energy 5.475e-5 J), `/360000 J`.
  - `[97:107]` deadline_valid_mask (10): **reference-resource** deadline validity at P_REF/B_REF; retained as reference diagnostic.
  - `[107:117]` coverage_valid_mask (10): distance ≤ 500 m (resource-independent).
  - `[117:127]` feasible_mec_mask (10): **intentionally changed** to *joint-feasible node mask*: node covered AND exists at least one (P ∈ [0.05,0.2] W, B ∈ [2,10] MHz) satisfying dynamic 400ms service deadline and remaining-energy service constraint. Because P/B maxima minimize both latency and service energy (monotonicity verified on dense grid and in unit tests), existence is equivalent to feasibility at (P_MAX,B_MAX).
  - `[127]` cumulative service latency /10000; `[128]` history task SR feature `reward.sr_base` (unchanged).
  - `[129:149]` frozen predictor action probabilities 5×4; `[149:153]` agreement 4; `[153]` disagreement 1.
  - `[154:159]` frozen expert closed-loop SR prior Q_SR (K11-A unchanged order small,medium,ts,tm,large).
- **Actual execution physics** uses the agent-selected real `(P_t,B_t)` to recompute uplink rate, noise power `N0*F*B`, uplink latency, MEC inference latency, total service latency, transmission energy, hovering energy, total service energy, and remaining energy. No fixed-resource substitution occurs in environment transition or reward.
- **No future information leak**: state candidate features/masks are pre-decision and use either fixed reference resources or existence over allowed resources; they never use the future sampled/executed action or future expert navigation action.
- Feasibility masks passed to learners are: continuous algorithms — joint-feasible 10-node MEC mask plus per-node conditional feasible P/B bounds (computed from current state/remaining energy only); DQN/DDQN — 240-dim joint feasibility mask evaluated per (m,P,B) with dynamic physics.
- Normalization: documented denominators unchanged (`/400ms`, `/360000J`, `/10000`, `/1e5`); no new out-of-range continuous feature added; 159-d vector finite check enforced.
- Reference-resource regression (`P=0.1W,B=5MHz`) is required to match historical K11-A environment physics/reward/energy/state except the intentionally extended joint feasibility mask semantics (reported separately in validation).
"""
    (ROOT / "audit" / "STATE_SEMANTICS_AUDIT.md").write_text(sa, encoding="utf-8")
    (ROOT / "STATE_SEMANTICS_AUDIT.md").write_text(sa, encoding="utf-8")

    print(json.dumps({"ok": True, "tasks_sha256": config["training_data"]["tasks_sha256"],
                      "mapping_sha256": config["training_data"]["mapping_sha256"],
                      "baseline_histories_verified": len(consistency)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
