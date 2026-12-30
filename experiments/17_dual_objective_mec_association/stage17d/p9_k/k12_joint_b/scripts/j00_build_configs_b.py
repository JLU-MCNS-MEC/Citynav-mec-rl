#!/usr/bin/env python3
"""Build K12-Joint-B configs, route A/B definitions, historical audit docs and config diffs."""
from __future__ import annotations
import copy, csv, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
sys.path.insert(0, str(HERE))
import j_common as jc

A = jc.SOURCE_K12A_ROOT
SERVER = jc.SERVER_ROOT
B_RUNS = SERVER / "runs"

def sha(p):
    return jc.sha256_file(p)

def main():
    jc.ensure_dirs()
    acfg = json.loads((A / "configs" / "config.json").read_text(encoding="utf-8"))
    # base data/env from K12-A (paths remain read-only historical shared env/assets)
    td = copy.deepcopy(acfg["training_data"])
    td["tasks_file"] = str(ROOT / "configs" / "train1000_tasks.json")
    td["mapping_file"] = str(ROOT / "configs" / "episode_task_mapping_6000.csv")
    td["tasks_sha256"] = sha(td["tasks_file"])
    td["mapping_sha256"] = sha(td["mapping_file"])
    td["route_a_prefix_episodes"] = 4000
    td["route_b_resume_range"] = "4001-6000"
    td["mapping_note"] = "Exact copy of K12-Joint-A official mapping (1000 tasks x 6 rounds). Route A uses rows 1..4000 (1000 tasks x4 complete rounds); Route B resumes from Ep4000 and uses rows 4001..6000."
    # source A run directories and labels
    a_anon = {a: acfg["algorithms"][a] for a in acfg["algorithms"]}
    src = {
        "ppo": ("K12-Joint-A-PPO-LR5-Decay", "ppo_joint_a"),
        "ddpg": ("K12-Joint-A-DDPG-D2-B64", "ddpg_joint_a"),
        "td3": ("K12-Joint-A-TD3-T0", "td3_joint_a"),
    }
    labels = {"ppo": "PPO-Continue6000", "ddpg": "DDPG-Continue6000", "td3": "TD3-Continue6000",
              "sac": "SAC-Original", "ddqn": "DDQN-Original", "dqn": "DQN-Original"}
    names = {"ppo": "K12-Joint-B-PPO-Continue6000", "ddpg": "K12-Joint-B-DDPG-Continue6000", "td3": "K12-Joint-B-TD3-Continue6000",
             "sac": "K12-Joint-B-SAC-Original", "ddqn": "K12-Joint-B-DDQN-Original", "dqn": "K12-Joint-B-DQN-Original"}
    ids = {"ppo": "ppo_continue6000", "ddpg": "ddpg_continue6000", "td3": "td3_continue6000",
           "sac": "sac_original", "ddqn": "ddqn_original", "dqn": "dqn_original"}
    algos = {}
    # Route B: keep K12-A PPO/DDPG/TD3 configs unchanged, start4000 end6000
    for aid in ("ppo", "ddpg", "td3"):
        base = copy.deepcopy(a_anon[aid])
        run_name, task_id_a = src[aid]
        base.update({
            "id": ids[aid], "algorithm": aid, "route": "B", "label": labels[aid], "task_name": names[aid],
            "run_dir": str(B_RUNS / names[aid]), "mode": "resume_full_state",
            "start_episode": 4000, "end_episode": 6000, "episodes": 6000, "new_episodes_target": 2000,
            "source_k12a_run_dir": str(A / "runs" / run_name) if False else "",
            "source_tasks_dir": f"/data/citynav_mec/runs/p9_k/k12_joint_a/runs/{run_name}",
            "source_checkpoint": f"/data/citynav_mec/runs/p9_k/k12_joint_a/runs/{run_name}/last.pt",
            "source_history": f"/data/citynav_mec/runs/p9_k/k12_joint_a/runs/{run_name}/history.jsonl",
            "source_task_id": task_id_a,
            "fresh_or_resume": "resume_from_K12_Joint_A_Ep4000_full_state",
            "checkpoints": [4500, 5000, 5500, 6000],
            "save_every": 100, "seed": 42,
            "lr_resume_policy": ("PPO original schedule capped at Ep4000; Ep4001-6000 lr=1e-4 (floor), no reset/no stretch to 6000" if aid == "ppo"
                                 else "fixed LR unchanged; no hyperparameter/network/batch change"),
        })
        # ensure original A hyperparameters retained exactly
        if aid == "ppo":
            base.update({"lr_start": 5e-4, "lr_end": 1e-4, "lr_schedule_episodes": 4000})
        algos[aid] = base
    # Route A fresh original hyperparameters
    sac = {
        "id": ids["sac"], "algorithm": "sac", "route": "A", "label": labels["sac"], "task_name": names["sac"],
        "run_dir": str(B_RUNS / names["sac"]), "mode": "fresh_ep0", "start_episode": 0, "end_episode": 4000, "episodes": 4000,
        "new_episodes_target": 4000, "hidden_dims": [256, 256],
        "lr_start": 3e-4, "lr_end": 1e-4, "lr_schedule_episodes": 4000,
        "lr_actor_start": 3e-4, "lr_actor_end": 1e-4, "lr_critic_start": 3e-4, "lr_critic_end": 1e-4,
        "alpha_lr": 3e-4, "fixed_lr": None, "batch_size": 128, "warmup": 2000, "update_every": 4,
        "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "grad_clip_norm": 1.0, "optimizer": "Adam",
        "sac_eta": 0.5, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3, "sac_auto_alpha": True,
        "sac_critic_clip": 1.0, "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
        "target_entropy_definition": "H_target(s)=sac_eta*(log(K_feasible)+2*log(2)), K_feasible=number of feasible MEC nodes; retained hybrid-space adaptation",
        "lr_schedule_formula": "frac=min((episode-1)/(4000-1),1); lr=3e-4+(1e-4-3e-4)*frac for actor & critics; opt_alpha fixed3e-4",
        "origin_source": "K10-A/sac/effective_config.json + K11-A k11a_extension/sac/training/effective_config.json + p9/scripts/updates_p9.py + p7/train_p7.py + historical controlled_variables.csv",
    }
    ddqn = {
        "id": ids["ddqn"], "algorithm": "ddqn", "route": "A", "label": labels["ddqn"], "task_name": names["ddqn"],
        "run_dir": str(B_RUNS / names["ddqn"]), "mode": "fresh_ep0", "start_episode": 0, "end_episode": 4000, "episodes": 4000,
        "new_episodes_target": 4000, "hidden_dims": [256, 256], "activation": "ReLU",
        "lr_start": 1e-4, "lr_end": 3e-5, "lr_schedule_episodes": 4000, "fixed_lr": None,
        "batch_size": 128, "warmup": 2000, "update_every": 4, "replay_cap": 50000, "gamma": 1.0, "tau": 0.005,
        "grad_clip_norm": 1.0, "target_sync_steps": 200, "n_step": 5, "double_dqn": True, "standard_dqn": False,
        "dueling": False, "prioritized_replay": False, "epsilon_start": 1.0, "epsilon_end": 0.05,
        "epsilon_schedule_episodes": 4000, "optimizer": "Adam", "seed": 42, "save_every": 100,
        "checkpoints": [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
        "lr_schedule_formula": "frac=min((episode-1)/(4000-1),1); lr=1e-4+(3e-5-1e-4)*frac",
        "target_rule": "Double DQN: online Q selects feasible next argmax; target Q evaluates selected action; next feasible mask applied",
        "origin_source": "K10-A/K11-A historical 'dqn' configs + DQN_IMPLEMENTATION_AUDIT.md (historical DQN was actually Double DQN) + controlled_variables.csv (N-step5, target_sync200, lr decay4000, hidden[256,256])",
    }
    dqn = copy.deepcopy(ddqn)
    dqn.update({"id": ids["dqn"], "algorithm": "dqn", "label": labels["dqn"], "task_name": names["dqn"],
                "run_dir": str(B_RUNS / names["dqn"]), "double_dqn": False, "standard_dqn": True,
                "target_rule": "Standard DQN: target Q directly computes max over feasible next actions; no online-network selection",
                "origin_source": "dqn_comparison DQN_CONFIG_IDENTITY_AUDIT.md + K11-A-DQN_standard_effective_config.json + dqn_updates.py dqn_target_standard"})
    algos["sac"] = sac; algos["ddqn"] = ddqn; algos["dqn"] = dqn
    order = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
    algorithms_ordered = {a: algos[a] for a in order}
    training_tasks = []
    for a in order:
        t = copy.deepcopy(algorithms_ordered[a])
        training_tasks.append(t)
    cfg = {
        "experiment_name": "K12-Joint-B",
        "title": "K12-Joint-B — Original Hyperparameter Restoration and Extended Joint Optimization Training",
        "branch": acfg["branch"],
        "server_run_root": str(SERVER), "server_log_root": str(jc.SERVER_LOG),
        "source_k12a_root": str(A),
        "source_k12a_reference_commit": "bef20c2e999ced9dfa53328c4b68988af76a4bfa",
        "stage_dirs": {"smoke": str(jc.SMOKE_ROOT), "ops": str(jc.OPS), "runs": str(B_RUNS)},
        "common": copy.deepcopy(acfg["common"]),
        "joint_action": copy.deepcopy(acfg["joint_action"]),
        "training_data": td,
        "algorithms": algorithms_ordered,
        "training_tasks": training_tasks,
        "scope": {
            "routes": {"A": ["sac", "ddqn", "dqn"], "B": ["ppo", "ddpg", "td3"]},
            "route_a": "original hyperparameters restored, fresh Ep0 ->4000 (SAC, DDQN, DQN)",
            "route_b": "K12-Joint-A Ep4000 full-state resume ->6000 (PPO, DDPG, TD3); +2000 new episodes each",
            "route_a_new_episodes": 12000, "route_b_new_episodes": 6000, "total_new_episodes": 18000,
            "merged_total_records": 30000, "episodes_per_algorithm": {"ppo": 6000, "sac": 4000, "ddqn": 4000, "ddpg": 6000, "dqn": 4000, "td3": 6000},
            "closed_loop_eval": False, "dev300": False, "c1": False, "val_seen": False, "val_unseen": False, "test": False,
            "fixed_max_resource_training": False, "extra_ppo_improvement": False, "hyperparameter_search": False,
            "average_resource_constraints": False, "resource_penalties": False, "new_reward_terms": False,
            "full_counterfactual_diagnostic": False, "deterministic_offline_policy_diagnostic": False,
            "basic_training_statistics_and_plots_only": True,
            "retrain_experts": False, "retrain_predictors": False,
        },
        "startup_policy": {"max_own_processes_per_gpu": 2, "max_total_own_processes": 6, "never_kill_other_users": True,
                           "no_batch_or_network_reduction": True, "stagger_large_loads": True,
                           "initial_recommended_mapping": {"gpu0": ["ppo", "ddqn"], "gpu1": ["ddpg", "sac"], "gpu2": ["td3", "dqn"]},
                           "scheduler_note": "resource-aware dynamic scheduling; launch only when free GPU memory and own slot limits allow; checkpoint loading on CPU/map_location=cpu"},
        "reporting": {"interval_minutes": 30, "watchdog_interval_seconds": 300, "stuck_minutes": 45},
        "route_a_expected_config": {
            "sac": {"hidden_dims": [256, 256], "lr_actor_start": 3e-4, "lr_actor_end": 1e-4, "lr_critic_start": 3e-4, "lr_critic_end": 1e-4, "alpha_lr": 3e-4, "sac_eta": 0.5, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3, "batch_size": 128},
            "ddqn": {"hidden_dims": [256, 256], "lr_start": 1e-4, "lr_end": 3e-5, "batch_size": 128, "n_step": 5, "target_sync_steps": 200, "epsilon_start": 1.0, "epsilon_end": 0.05},
            "dqn": {"hidden_dims": [256, 256], "lr_start": 1e-4, "lr_end": 3e-5, "batch_size": 128, "n_step": 5, "target_sync_steps": 200, "epsilon_start": 1.0, "epsilon_end": 0.05},
        },
        "route_b_expected_config": {
            "ppo": {"hidden_dims": [256, 256], "lr_start": 5e-4, "lr_end": 1e-4, "lr_schedule_episodes": 4000, "resume_lr_floor": 1e-4},
            "ddpg": {"hidden_dims": [256, 256, 256], "fixed_lr": 5e-5, "batch_size": 64},
            "td3": {"hidden_dims": [256, 256, 256], "fixed_lr": 1e-4, "batch_size": 128, "policy_delay": 2},
        },
    }
    jc.write_json_atomic(ROOT / "configs" / "config.json", cfg)
    print("wrote config.json")
    # ---------------- ORIGINAL_HYPERPARAMETER_AUDIT.md ----------------
    def file_meta(p):
        p = Path(p)
        return {"path": str(p), "exists": p.exists(), "sha256": jc.sha256_file(p) if p.exists() else None}
    refs = {
        "sac_k10": file_meta(A.parent / "k10_additive_single_step_latency/K10-A/sac/effective_config.json"),
        "sac_k11ext": file_meta(A.parent / "k11_expert_quality_prior/k11a_extension/sac/training/effective_config.json"),
        "dqn_k11sr": file_meta(A.parent / "k11_expert_quality_prior/k11a_sr_replace/training/dqn/effective_config.json"),
        "train_p9k11": file_meta(A.parent / "k11_expert_quality_prior/scripts/train_p9k11.py"),
        "updates_p9": file_meta(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py"),
        "train_p7": file_meta(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7/train_p7.py"),
        "dqn_impl_audit": file_meta(A.parent / "dqn_comparison/DQN_IMPLEMENTATION_AUDIT.md"),
        "dqn_identity_audit": file_meta(A.parent / "dqn_comparison/DQN_CONFIG_IDENTITY_AUDIT.md"),
        "dqn_standard_cfg": file_meta(A.parent / "dqn_comparison/data/effective_configs/K11-A-DQN_standard_effective_config.json"),
        "network_arch_audit": file_meta(A.parent / "k11a_network_size/audit/NETWORK_ARCHITECTURE_AUDIT.md"),
        "controlled_vars": file_meta(A.parent / "k11a_network_size/audit/controlled_variables.csv"),
        "dqn_compare_train": file_meta(A.parent / "dqn_comparison/scripts/dqn_compare_train.py"),
        "dqn_updates": file_meta(A.parent / "dqn_comparison/scripts/dqn_updates.py"),
    }
    audit = {
        "time": jc.now_bjt(), "k12a_reference_commit": cfg["source_k12a_reference_commit"],
        "references": refs,
        "findings": {
            "sac": {"hidden_dims": [256, 256], "actor_lr": "3e-4 -> 1e-4 linear over 4000 episodes (frac=min((ep-1)/(4000-1),1))",
                     "critic_lr": "3e-4 -> 1e-4 linear over 4000 episodes", "alpha_optimizer_lr": "fixed 3e-4 (excluded from decay)",
                     "batch_size": 128, "replay_cap": 50000, "warmup": 2000, "update_every": 4, "gamma": 1.0, "tau": 0.005,
                     "gradient_clip": 1.0, "optimizer": "Adam", "sac_eta": 0.5, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                     "sac_alpha_max": 1e-3, "sac_auto_alpha": True,
                     "source_evidence": ["k10 K10-A/sac effective_config config.hidden=256,lr_actor=3e-4,sac_eta=0.5,alpha_init3e-4,min1e-5,max1e-3,batch128,warmup2000,replay50000,update_every4,tau0.005",
                                         "k11a_extension/sac/training/effective_config.json identical core settings",
                                         "p7/train_p7.py make_agents SAC: opt_q/opt_pi/opt_alpha all Adam with lr_actor initial3e-4; train_p9k11.py lines311-315 decays opt* except opt_alpha for ep1..schedule4000",
                                         "hybrid K12 Joint-A target entropy adaptation retained: H_target=eta*(log(K_feasible)+2*log2)"],
                     "note": "Restores network/lr/temperature hyperparameters only; joint action space (10 MEC+continuous P/B), hybrid SAC implementation/conditional bounds/curriculum remain K12-Joint-A."},
            "ddqn": {"hidden_dims": [256, 256], "activation": "ReLU", "lr": "1e-4 -> 3e-5 linear over 4000 (frac=(ep-1)/(4000-1))",
                     "batch_size": 128, "replay_cap": 50000, "warmup": 2000, "update_every": 4, "gamma": 1.0,
                     "gradient_clip": 1.0, "target_sync_steps": 200, "n_step": 5, "n_step_impl": "K10NStep(5, K10Replay) original undiscounted n-step with terminal flush",
                     "epsilon": "1.0 -> 0.05 linear over 4000 eps (train_p6.epsilon)", "optimizer": "Adam",
                     "algorithm_identity": "historical DQN is truly Double DQN: online Q selects feasible argmax, target Q evaluates; ordinary QNet17 no Dueling/Prioritized",
                     "source_evidence": ["dqn_comparison/DQN_IMPLEMENTATION_AUDIT.md: historical DQN=DDQN; QNet17; dqn_target online q argmax + target qt gather",
                                         "dqn_comparison/scripts/dqn_compare_train.py: K10Replay + K10NStep(5), lr schedule, epsilon, target_sync",
                                         "k11a_network_size/audit/controlled_variables.csv: hidden [256,256], lr 1e-4->3e-5, N-step5, target_sync200, warmup2000, replay50000"]},
            "dqn": {"hidden_dims": [256, 256], "activation": "ReLU", "lr": "1e-4 -> 3e-5 linear over 4000", "batch_size": 128,
                    "replay_cap": 50000, "warmup": 2000, "update_every": 4, "gamma": 1.0, "gradient_clip": 1.0,
                    "target_sync_steps": 200, "n_step": 5, "epsilon": "1.0 -> 0.05 linear over 4000 eps", "optimizer": "Adam",
                    "algorithm_identity": "Standard DQN: target Q max over feasible next actions; no Double selection; ordinary QNet17 no Dueling/Prioritized",
                    "source_evidence": ["dqn_comparison/data/effective_configs/K11-A-DQN_standard_effective_config.json: target_mode=standard, dueling_double=false, hidden=256, lr_dqn=1e-4, batch128,warmup2000,replay50000,target_sync200,update_every4",
                                        "dqn_comparison/scripts/dqn_updates.py dqn_target_standard: qt masked max over feasible m2",
                                        "dqn_comparison/scripts/dqn_compare_train.py: K10NStep(5), epsilon/lr schedules unchanged"]},
        },
        "joint_action_retained": "K12-Joint-A three-variable joint action (MEC association + continuous power/bandwidth or 240 discrete) unchanged; no restoration to single-variable MEC association.",
    }
    jc.write_json_atomic(ROOT / "audit" / "ORIGINAL_HYPERPARAMETER_AUDIT.json", audit)
    md = f"""# ORIGINAL_HYPERPARAMETER_AUDIT — K12-Joint-B

- Generated: {jc.now_bjt()} (Beijing)
- K12-Joint-A reference commit: `{cfg['source_k12a_reference_commit']}`
- Historical config/code sources cross-checked (paths/SHA256 in `audit/ORIGINAL_HYPERPARAMETER_AUDIT.json`):
  - `k10_additive_single_step_latency/K10-A/sac/effective_config.json`
  - `k11_expert_quality_prior/k11a_extension/sac/training/effective_config.json`
  - `k11_expert_quality_prior/k11a_sr_replace/training/dqn/effective_config.json`
  - `k11_expert_quality_prior/scripts/train_p9k11.py`
  - `stage17d/p9/scripts/updates_p9.py`, `stage17d/p7/train_p7.py`
  - `dqn_comparison/DQN_IMPLEMENTATION_AUDIT.md`, `DQN_CONFIG_IDENTITY_AUDIT.md`, `scripts/dqn_compare_train.py`, `scripts/dqn_updates.py`, `data/effective_configs/K11-A-DQN_standard_effective_config.json`
  - `k11a_network_size/audit/controlled_variables.csv`, `NETWORK_ARCHITECTURE_AUDIT.md`

## Key findings (history vs K12-Joint-B restoration)
| Algorithm | Historical original (cross-checked) | K12-Joint-A used | K12-Joint-B Route A restores |
|---|---|---|---|
| SAC-Original | hidden [256,256]; actor/critic LR 3e-4→1e-4 linear over4000; alpha optimizer LR fixed3e-4; batch128; replay50000; warmup2000; update_every4; gamma1; tau0.005; gradclip1; Adam; sac_eta0.5; alpha_init3e-4; min1e-5; max1e-3; auto_alpha true | hidden [256,256,256]; fixed LR1e-4 actor/critic/alpha; eta0.3; alpha_max0.003 | Restores original network/LR/eta/alpha settings; **retains K12 hybrid SAC joint action, twin Q, reparameterized tanh resource mapping, conditional bounds and adapted target entropy `H_target(s)=eta*[log(K_feasible)+2log2]`** (original discrete-only `eta*log K` formula is NOT copied blindly) |
| DDQN-Original | hidden [256,256] ReLU; LR 1e-4→3e-5 linear over4000; batch128; replay50000; warmup2000; update_every4; gamma1; clip1; target_sync200; N-step5 via K10NStep(5,K10Replay); eps1→0.05 over4000; Adam; true Double DQN (online argmax+target evaluate) | hidden [256,256,256]; fixed LR1e-3; batch128 | Restores hidden2/LR decay/N-step5/eps; keeps 240-action joint space (10×4×6), true Double target with feasible mask, no Dueling/Prioritized |
| DQN-Original (Standard) | hidden [256,256] ReLU; LR 1e-4→3e-5 linear over4000; batch128; replay50000; warmup2000; update_every4; gamma1; clip1; target_sync200; N-step5; eps1→0.05 over4000; standard target = max_target Q(s',a feasible) | hidden [256,256,256]; fixed LR1e-3; batch128 | Same restoration; keeps 240-action joint space; **Standard target uses target network max over feasible next actions, never Double selection**; no Dueling/Prioritized |

## Important historical identity finding
- Historical K10-A/K11-A “DQN” code is **actually Double DQN** (`updates_p9.dqn_target`: online `q` chooses feasible `argmax`, target `qt` gathers), with ordinary `QNet17` (no Dueling, no Prioritized replay).
- K12-Joint-B therefore implements/validates **DDQN-Original** with Double target and **DQN-Original** with Standard target separately, both restoring hidden [256,256], LR decay, epsilon, N-step5, batch128, warmup2000, target sync200, etc.

## Retained K12-Joint-A settings (not restored to single-variable)
- 159-d K11-A state; 10 MEC nodes; frozen 5 experts + 2 predictors + visual encoder + expert SR prior; original MEC deployment/expert mapping; original channel/pathloss/service latency/energy/feasibility; 400ms deadline; K10-A reward `G=0.1*S+0.9*(1-L/400)`, gamma1; joint action `(m,P,B)` with P∈[0.05,0.2]W, B∈[2,10]MHz; DQN/DDQN 240 discrete actions; no average budgets/penalties/extra rules; continuous P/B mapping for PPO/SAC/DDPG/TD3 retained.
"""
    jc.write_text_atomic(ROOT / "ORIGINAL_HYPERPARAMETER_AUDIT.md", md)
    jc.write_text_atomic(ROOT / "audit" / "ORIGINAL_HYPERPARAMETER_AUDIT.md", md)
    # Route A diff CSV
    rows = []
    def add(a, item, k12a, k12b, orig, note):
        rows.append({"algorithm": labels[a], "algorithm_id": a, "item": item, "k12a_used": str(k12a), "k12b_route_a": str(k12b), "historical_original": str(orig), "changed": str(k12a) != str(k12b), "note": note})
    add("sac", "hidden_dims", "[256,256,256]", "[256,256]", "[256,256]", "restored original network width/depth")
    add("sac", "actor_lr", "fixed 1e-4", "3e-4 -> 1e-4 linear over4000 (frac=(ep-1)/3999)", "3e-4 -> 1e-4 linear over4000", "restored schedule")
    add("sac", "critic_lr", "fixed 1e-4", "3e-4 -> 1e-4 linear over4000", "3e-4 -> 1e-4 linear over4000", "restored schedule")
    add("sac", "alpha_optimizer_lr", "fixed 1e-4", "fixed 3e-4 (excluded from decay)", "fixed 3e-4", "restored fixed alpha lr")
    add("sac", "sac_eta", 0.3, 0.5, 0.5, "restored; adapted hybrid H_target=eta*(log K+2log2) retained")
    add("sac", "sac_alpha_max", 0.003, 0.001, 0.001, "restored")
    add("sac", "sac_alpha_init", 0.0003, 0.0003, 0.0003, "unchanged")
    add("sac", "sac_alpha_min", 1e-5, 1e-5, 1e-5, "unchanged")
    add("sac", "batch_size", 128, 128, 128, "unchanged")
    add("sac", "warmup/replay_cap/update_every/tau/gamma", "2000/50000/4/0.005/1.0", "2000/50000/4/0.005/1.0", "same", "unchanged")
    add("ddqn", "hidden_dims", "[256,256,256]", "[256,256]", "[256,256]", "restored")
    add("ddqn", "lr", "fixed 1e-3", "1e-4 -> 3e-5 linear over4000", "1e-4 -> 3e-5 linear over4000", "restored schedule")
    add("ddqn", "batch_size", 128, 128, 128, "unchanged")
    add("ddqn", "n_step", 5, 5, 5, "K10NStep(5) retained")
    add("ddqn", "epsilon", "1.0->0.05 over4000", "1.0->0.05 over4000", "1.0->0.05 over4000", "unchanged")
    add("ddqn", "target_rule", "Double DQN (240 feasible mask)", "Double DQN (online argmax + target evaluate; feasible mask)", "Double DQN", "historical identity preserved")
    add("dqn", "hidden_dims", "[256,256,256]", "[256,256]", "[256,256]", "restored")
    add("dqn", "lr", "fixed 1e-3", "1e-4 -> 3e-5 linear over4000", "1e-4 -> 3e-5 linear over4000", "restored schedule")
    add("dqn", "batch_size", 128, 128, 128, "unchanged")
    add("dqn", "n_step", 5, 5, 5, "K10NStep(5) retained")
    add("dqn", "epsilon", "1.0->0.05 over4000", "1.0->0.05 over4000", "1.0->0.05 over4000", "unchanged")
    add("dqn", "target_rule", "Standard DQN max target over feasible", "Standard DQN max target over feasible", "Standard DQN", "historical standard target preserved; NOT Double")
    for a in ("sac", "ddqn", "dqn"):
        add(a, "joint_action_space", "K12-A joint 3-var (MEC,P,B)", "K12-A joint 3-var (MEC,P,B)", "historical K10/K11 single MEC", "MUST NOT restore to single-variable")
        add(a, "state/reward/env", "159-d K11-A / K10-A / Stage17 dynamic physics", "same", "same core", "unchanged")
    jc.write_csv(ROOT / "ROUTE_A_CONFIG_DIFF.csv", rows, fieldnames=list(rows[0].keys()))
    jc.write_csv(ROOT / "audit" / "ROUTE_A_CONFIG_DIFF.csv", rows, fieldnames=list(rows[0].keys()))
    # Route B resume audit metadata (detailed checkpoint verification in j01_route_b_audit.py)
    rb = []
    for aid in ("ppo", "ddpg", "td3"):
        t = algos[aid]
        rb.append({"algorithm": labels[aid], "algorithm_id": aid, "source_checkpoint": t["source_checkpoint"],
                   "source_checkpoint_exists": Path(t["source_checkpoint"]).exists(),
                   "source_checkpoint_sha256": sha(t["source_checkpoint"]),
                   "source_checkpoint_size": Path(t["source_checkpoint"]).stat().st_size if Path(t["source_checkpoint"]).exists() else None,
                   "source_history": t["source_history"], "source_history_sha256": sha(t["source_history"]),
                   "source_history_rows": jc.count_lines(t["source_history"]),
                   "new_run_dir": t["run_dir"], "start_episode": 4000, "end_episode": 6000,
                   "new_episodes": 2000, "task_range": "4001-6000",
                   "lr_policy": t["lr_resume_policy"]})
    rbm = {"time": jc.now_bjt(), "reference_A_commit": cfg["source_k12a_reference_commit"],
           "integrity_note": "Full-state resume from K12-A Ep4000 last.pt: policy/actor/critics/targets/optimizers/replay buffer/PPO rollout buffer/RNG/global_step/updates/hist_sr; prefix history Ep1-4000 copied byte-identically into new K12-B run dir; new records Ep4001-6000 appended; no reset of optimizer/target/replay/epsilon/lr schedule. Detailed loaded-state verification in ROUTE_B_RESUME_CHECKPOINT_AUDIT.json after j01_route_b_audit.py and post-start prefix/continuation audit.",
           "routes": rb}
    jc.write_json_atomic(ROOT / "audit" / "ROUTE_B_RESUME_AUDIT.json", rbm)
    md = f"""# ROUTE_B_RESUME_AUDIT — K12-Joint-B (PPO/DDPG/TD3 Continue4000→6000)

- Generated: {jc.now_bjt()} (Beijing); K12-Joint-A reference commit `{cfg['source_k12a_reference_commit']}`
- Scope: **Route B is continuation, NOT fresh training of 6000.** Each algorithm resumes from K12-Joint-A Episode-4000 full state (`last.pt`) and trains new Episodes 4001–6000 (2000 new episodes each; total 6000 new episodes across PPO/DDPG/TD3). K12-Joint-A Episodes 1–4000 history is reused read-only and concatenated with new records; target run dir is independent under `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/`.

| Algorithm | Source K12-A checkpoint | episode | checkpoint SHA256 (prefix) | source history rows / SHA | new run dir | Ep range | LR policy |
|---|---|---:|---|---|---|---|---|
""" + "\n".join([f"| {r['algorithm']} | `{r['source_checkpoint']}` | 4000 | `{str(r['source_checkpoint_sha256'])[:16]}…` | {r['source_history_rows']} / `{str(r['source_history_sha256'])[:16]}…` | `{r['new_run_dir']}` | 4001-6000 | {r['lr_policy']} |" for r in rb]) + """

## Required complete-state restoration (verified by `scripts/j01_route_b_audit.py`; see `audit/ROUTE_B_RESUME_CHECKPOINT_AUDIT.json`)
- Checkpoint `episode=4000`, schema `k12_joint_a_checkpoint_v1`, task identity matches source.
- Model weights: PPO actor+value; DDPG actor/target actor/online critic/target critic; TD3 actor/target actor/twin online critics/twin target critics.
- Optimizer states restored (`opt` PPO; `opt_pi`/`opt_q` DDPG/TD3) with original param groups; no optimizer reset.
- Replay buffer restored: DDPG/TD3 `JointReplay` capacity50000 with full contents/ptr/RNG state; PPO `JointPPOBuffer` state restored (length at Ep4000 checkpoint; no reset). No buffer clearing.
- RNG states: numpy generator (`rng`), torch CPU, CUDA states, numpy global, python random restored; initial torch RNG deserialization handles list→uint8 properly (K12-A bug fixed).
- Counters/steps: `global_step`, `updates`, `critic_updates`, `actor_updates`, `target_updates`, `hist_sr` (last100 history SR deque) restored; initial task pointer `start_episode=4000`, next task Episode 4001 from official mapping; no duplicate Ep4000, no skipped Ep4001.
- Target networks are restored from checkpoint (never re-initialized); exploration plan is episode-based and continues at cap (PPO lr floor 1e-4 after Ep4000; DDPG/TD3 fixed LR; epsilon=0.05 floor after 4000); no re-stretch of PPO schedule to6000.
- Prefix history Ep1–4000 is copied byte-identically into `new_run_dir/history.jsonl` before new rows are appended; SHA256 of the copied first4000 lines equals source history SHA; new rows strictly Ep4001–6000; final merged file 6000 rows continuous, no duplicates.
- Raw step/offline logs for new episodes 4001–6000 are written in new run dir; original K12-A step/offline logs remain read-only retained at their original server paths (prefix raw step logs referenced in audit manifest; not regenerated).
- No old K12-A 4000-stop condition/DONE/watchdog/scheduler is used: K12-Joint-B uses independent scheduler/watchdog/run dirs and natural end episode 6000 for Route B.
"""
    jc.write_text_atomic(ROOT / "ROUTE_B_RESUME_AUDIT.md", md)
    jc.write_text_atomic(ROOT / "audit" / "ROUTE_B_RESUME_AUDIT.md", md)
    design = f"""# EXPERIMENT_DESIGN — K12-Joint-B

## Purpose
Restore original K10-A/K11-A hyperparameters for SAC, DDQN (historical true Double DQN), and Standard DQN under the unchanged K12-Joint-A three-variable joint optimization problem; continue PPO/DDPG/TD3 from K12-Joint-A Ep4000 to Ep6000 without changing their settings.

## Two routes / six processes
- **Route A (fresh Ep0→4000, 1000 tasks ×4 rounds, mapping rows1–4000)**: SAC-Original, DDQN-Original, DQN-Original. Total new episodes=12000.
- **Route B (full-state resume K12-Joint-A Ep4000→6000, mapping rows4001–6000)**: PPO-Continue6000, DDPG-Continue6000, TD3-Continue6000. New episodes=2000 each; total=6000. **Not fresh 6000-from-zero training.**
- Total new episodes=18000; merged records with K12-A prefix for Route B = 6 algorithms × endpoints (3×6000+3×4000)=30000 records.

## Unchanged problem
- State: K11-A 159-d; MEC candidates 10; frozen 5 experts +2 predictors + visual encoder + expert SR prior; deployment/channel/pathloss/latency/energy/feasibility/400ms logic unchanged.
- Joint action `(m,P,B)`: `P∈[0.05,0.2]W`, `B∈[2,10]MHz`; continuous P/B for PPO/SAC/DDPG/TD3 with tanh + state/MEC conditional feasible bounds; DQN/DDQN 240 discrete actions `P∈{{0.05,0.10,0.15,0.20}}W`, `B∈{{2,4,5,6,8,10}}MHz`.
- Reward: K10-A `G_i=0.1*S_i+0.9*(1-L_i/400)`, gamma=1 unchanged; no new reward/penalty; no average resource budget.
- No Dev-300/C1/Val-Seen/Val-Unseen/Test closed-loop; no fixed max-resource training; no extra PPO improvements/hyperparameter search; no full counterfactual/deterministic diagnostic in this round; only basic training statistics/resource/convergence and 9 figures + report.

## GPU and operations
- 3 GPUs, at most **2 own processes per GPU** and at most6 total; dynamic resource-aware independent scheduler; stagger large checkpoint/env loads; checkpoint map_location=cpu; no forcing OOM/no batch/width/precision reduction; never touch other users/experiments.
- Independent directories: repo `k12_joint_b`; server `/data/citynav_mec/runs/p9_k/k12_joint_b/`; logs `/data/citynav_mec/logs/p9_k/k12_joint_b/`; smoke under server `/smoke/`.
- Every30min Chinese progress report; independent watchdog every5min and 45min no-progress checks; engineering fixes resume from latest trustworthy checkpoint; research results (degradation/saturation/concentration) not "fixed".
- Stage pushes: Stage0 audit/design; Stage1 code/tests/launch/resume audit; Stage2 route A 1000/2000/3000 and Route B 5000/6000 (independent); Stage3 Route A final4000; Stage4 Route B final6000; Stage5 all six complete comprehensive report/9 figures/acceptance/REPRODUCE. Selective staging only for k12_joint_b; no force push; preserve K12-A.

## Metrics (basic, training-only)
Reward mean, SR, success-task average single-step latency (per-task mean then equal over success), successful cumulative latency, SLE_train=SR*(1-0.9*L_success/400), mean P, mean bandwidth, PowerSat95 (P≥0.19W), BandwidthSat95 (B≥9.5MHz), JointSat95, max node share/action entropy, reward std/M200 trend, actual optimizer LR/epsilon/sac_alpha/global_step/updates.
"""
    jc.write_text_atomic(ROOT / "EXPERIMENT_DESIGN.md", design)
    jc.write_text_atomic(ROOT / "audit" / "EXPERIMENT_DESIGN.md", design)
    print("wrote audit/design/routeA/B docs")
    return 0

if __name__ == "__main__":
    sys.exit(main())
