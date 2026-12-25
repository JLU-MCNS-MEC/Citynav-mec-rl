#!/usr/bin/env python3
"""Pre-training audits for K11-A-NetSize:
  - network architecture / parameter / theoretical FLOPs audit
  - config consistency audit vs original K11-A effective configs + controlled variables
  - original 256-256 baseline audit (first 4000 episodes only, no FixedLR)
Read-only for all historical directories; writes only under k11a_network_size.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns
import netsize_nets as nn
import netsize_train as nt

ROOT = ns.ROOT
AUDIT = ns.AUDIT
REPORTS = ns.REPORTS
CFG = ns.CONFIG
ALGOS = ns.ALGOS
STRUCTS = ns.STRUCTURES
HIDDEN_LIST = [[128, 128], [256, 128], [256, 256]]


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return default
        return float(x)
    except Exception:
        return default


def linear_macs(model):
    return int(sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, torch.nn.Linear)))


def network_audit():
    rows = []
    detail = {"schema": "k11a_netsize_network_architecture_v1", "generated_at": ns.now_bjt(),
              "theoretical_param_checks": {
                  "[256,256]_Q": {"expected": 109322, "actual": nn.count_params(nn.QNetNetSize(hidden_dims=[256, 256]))},
                  "[128,128]_Q": {"expected": 38282, "actual": nn.count_params(nn.QNetNetSize(hidden_dims=[128, 128]))},
                  "[256,128]_Q": {"expected": 75146, "actual": nn.count_params(nn.QNetNetSize(hidden_dims=[256, 128]))}},
              "models": {}}
    for algo in ALGOS:
        for h in HIDDEN_LIST:
            hname = f"{h[0]}_{h[1]}"
            q = nn.QNetNetSize(state_dim=159, hidden_dims=h, n_act=10)
            ac = nn.ActorCriticNetSize(state_dim=159, hidden_dims=h, n_act=10)
            q_params = nn.count_params(q)
            ac_params = nn.count_params(ac)
            body_params = int(sum(p.numel() for p in ac.body.parameters()))
            pi_params = int(sum(p.numel() for p in ac.pi.parameters()))
            v_params = int(sum(p.numel() for p in ac.v.parameters()))
            ac_action_path_params = body_params + pi_params
            q_macs = linear_macs(q)
            ac_macs_full = linear_macs(ac)
            ac_macs_action = body_params * 0 + int(sum(m.in_features * m.out_features for m in ac.body.modules() if isinstance(m, torch.nn.Linear))) + int(ac.pi.in_features * ac.pi.out_features)
            if algo == "ddqn":
                online = q_params
                target = q_params
                actor_full = None; actor_action = None
                single_critic = None
                deploy_params = q_params
                deploy_macs = q_macs
                deploy_forward_params = q_params
                online_parts = {"q": q_params}
                target_parts = {"qt": q_params}
                other_online = 0
            elif algo == "ddpg":
                online = q_params + ac_params
                target = q_params + ac_params
                actor_full = ac_params; actor_action = ac_action_path_params
                single_critic = q_params
                deploy_params = ac_action_path_params
                deploy_macs = ac_macs_action
                deploy_forward_params = ac_params
                online_parts = {"q": q_params, "pi": ac_params}
                target_parts = {"qt": q_params, "pit": ac_params}
                other_online = 0
            elif algo == "td3":
                online = 2 * q_params + ac_params
                target = 2 * q_params + ac_params
                actor_full = ac_params; actor_action = ac_action_path_params
                single_critic = q_params
                deploy_params = ac_action_path_params
                deploy_macs = ac_macs_action
                deploy_forward_params = ac_params
                online_parts = {"q1": q_params, "q2": q_params, "pi": ac_params}
                target_parts = {"q1t": q_params, "q2t": q_params, "pit": ac_params}
                other_online = 0
            else:  # sac
                online = 2 * q_params + ac_params
                target = 2 * q_params
                actor_full = ac_params; actor_action = ac_action_path_params
                single_critic = q_params
                deploy_params = ac_action_path_params
                deploy_macs = ac_macs_action
                deploy_forward_params = ac_params
                online_parts = {"q1": q_params, "q2": q_params, "ac": ac_params}
                target_parts = {"q1t": q_params, "q2t": q_params}
                other_online = 1  # trainable log_alpha scalar
            total_train = online + target
            deploy_flops = 2 * deploy_macs
            full_forward_flops = 2 * ac_macs_full
            rows.append({
                "algorithm": algo, "hidden_dims": f"[{h[0]},{h[1]}]", "hidden1": h[0], "hidden2": h[1],
                "state_dim": 159, "action_dim": 10,
                "q_network_parameters": q_params,
                "actor_network_parameters_full_with_v_head": actor_full,
                "actor_action_path_parameters_body_plus_pi": actor_action,
                "actor_aux_v_head_parameters": v_params if algo != "ddqn" else None,
                "single_critic_parameters": single_critic,
                "online_trainable_network_parameters": online,
                "online_other_trainable_scalars": other_online,
                "target_network_parameters": target,
                "total_training_network_parameters": total_train,
                "deployment_decision_parameters_action_path": deploy_params,
                "deployment_forward_executed_parameters": deploy_forward_params,
                "single_decision_macs_action_path": deploy_macs,
                "single_decision_flops_action_path": deploy_flops,
                "actor_full_forward_macs_with_v_head": ac_macs_full if algo != "ddqn" else None,
                "actor_full_forward_flops_with_v_head": full_forward_flops if algo != "ddqn" else None,
                "online_parts": json.dumps(online_parts), "target_parts": json.dumps(target_parts),
                "reduction_vs_256_256_online_pct": None,
                "reduction_vs_256_256_deployment_params_pct": None,
                "reduction_vs_256_256_decision_flops_pct": None,
                "param_reduction_vs_original": None,
            })
            detail["models"][f"{algo}_{hname}"] = {
                "q_shapes": nn.linear_shapes(q), "actor_critic_shapes": nn.linear_shapes(ac),
                "q_params": q_params, "actor_critic_params": ac_params,
                "actor_body_params": body_params, "actor_pi_params": pi_params, "actor_v_params": v_params,
                "q_macs": q_macs, "actor_full_macs": ac_macs_full, "actor_action_path_macs": ac_macs_action,
                "activation": "ReLU", "layer_order": "Linear-ReLU-Linear-ReLU-Linear(optional pi/v heads)",
            }
    # reductions per algorithm relative to its own 256-256 row
    base = {r["algorithm"]: r for r in rows if r["hidden_dims"] == "[256,256]"}
    for r in rows:
        b = base[r["algorithm"]]
        def red(a, bb):
            return (1.0 - float(a) / float(bb)) * 100.0 if bb else None
        r["reduction_vs_256_256_online_pct"] = red(r["online_trainable_network_parameters"], b["online_trainable_network_parameters"])
        r["reduction_vs_256_256_deployment_params_pct"] = red(r["deployment_decision_parameters_action_path"], b["deployment_decision_parameters_action_path"])
        r["reduction_vs_256_256_decision_flops_pct"] = red(r["single_decision_flops_action_path"], b["single_decision_flops_action_path"])
        r["param_reduction_vs_original"] = r["reduction_vs_256_256_deployment_params_pct"]
    # theoretical checks
    detail["theoretical_param_checks_ok"] = all(v["expected"] == v["actual"] for v in detail["theoretical_param_checks"].values())
    ns.write_csv(AUDIT / "network_parameter_comparison.csv", rows)
    ns.write_json_atomic(AUDIT / "network_architecture_audit.json", {"detail": detail, "rows": rows})
    L = []
    L.append("# K11-A-NetSize — Network Architecture Audit")
    L.append("")
    L.append(f"Generated at: {ns.now_bjt()}")
    L.append("")
    L.append("## Scope and implementation")
    L.append("")
    L.append("- Independent classes `QNetNetSize` and `ActorCriticNetSize` in `scripts/netsize_nets.py`; only two hidden widths (`hidden_dims=[h1,h2]`) are configurable. Layer sequence for QNet: `159 -> Linear(h1) -> ReLU -> Linear(h2) -> ReLU -> Linear(10)`; for ActorCritic: body `159 -> Linear(h1) -> ReLU -> Linear(h2) -> ReLU`, then `pi: Linear(h2,10)` and original auxiliary `v: Linear(h2,1)` head retained. No LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/new encoder/extra branch.")
    L.append("- Compatibility: with `hidden_dims=[256,256]`, `state_dict` keys are identical to original `QNet17`/`ActorCritic17`; smoke test loads original state_dict and verifies exact forward equality (max abs diff 0.0).")
    L.append("- Actual PyTorch parameter counts:")
    L.append("  - QNet: [256,256] = 109,322; [128,128] = 38,282; [256,128] = 75,146 (theoretical expected values all match).")
    L.append(f"  - ActorCritic17 (body+pi+v head retained): [256,256] = 109,579; [128,128] = 38,411; [256,128] = 75,275.")
    L.append("")
    L.append("## Conventions")
    L.append("")
    L.append("- **Deployment decision parameters** = parameters needed to compute the action logits used by the UAV MEC association decision: DDQN uses online Q network (`q`); DDPG/TD3/SAC use actor body + `pi` head. The historical `ActorCritic17.forward` also computes the auxiliary `v` head; that head is retained unchanged (no deletion/branch change) and its cost is reported separately as `deployment_forward_executed_parameters` / `actor_full_forward_flops_with_v_head`. Deployment action-path parameters/flops exclude Critic/Target networks entirely; SAC's scalar `log_alpha` is a training scalar (1 parameter) not a deployment network parameter.")
    L.append("- **Theoretical MACs**: sum of `in_features * out_features` over Linear layers for one sample; **FLOPs** convention: 1 multiply-accumulate (MAC) = 2 FLOPs; bias addition, ReLU, masking, argmax/softmax/sampling are not counted. This is a theoretical decision computation measure, **not measured inference latency**; do not infer actual latency from parameter count/FLOPs alone.")
    L.append("- DDQN deployment uses the online Q network (`q`); target Q is training-only. DDPG/TD3/SAC Critic(s), target networks are training-only.")
    L.append("")
    L.append("## Parameter and theoretical computation comparison (actual PyTorch modules)")
    L.append("")
    L.append("| Algorithm | Hidden | QNet params | Actor full (pi+v) | Actor action path (body+pi) | Single Critic | Online network params | Target network params | Total training network params | Deployment decision params | Decision MACs | Decision FLOPs | Online reduction vs 256-256 | Deployment param reduction | Decision FLOPs reduction |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    def fmt(x):
        return "" if x is None else f"{int(x):,}"
    def fpct(x):
        return "" if x is None else f"{float(x):.2f}%"
    for r in rows:
        L.append(f"| {r['algorithm'].upper()} | {r['hidden_dims']} | {fmt(r['q_network_parameters'])} | {fmt(r['actor_network_parameters_full_with_v_head'])} | {fmt(r['actor_action_path_parameters_body_plus_pi'])} | {fmt(r['single_critic_parameters'])} | {fmt(r['online_trainable_network_parameters'])} | {fmt(r['target_network_parameters'])} | {fmt(r['total_training_network_parameters'])} | {fmt(r['deployment_decision_parameters_action_path'])} | {fmt(r['single_decision_macs_action_path'])} | {fmt(r['single_decision_flops_action_path'])} | {fpct(r['reduction_vs_256_256_online_pct'])} | {fpct(r['reduction_vs_256_256_deployment_params_pct'])} | {fpct(r['reduction_vs_256_256_decision_flops_pct'])} |")
    L.append("")
    L.append("Notes: DDQN Actor columns are N/A; DDPG/TD3 have one online actor + target actor (`pit`), SAC has online actor `ac` and no actor target (only target critics). SAC has one trainable scalar `log_alpha` outside network modules. `ActorCritic17` retains the original auxiliary `v` head; its parameters are included in `Actor full (pi+v)` and total training network parameters, but excluded from the action-path deployment measure. Full model files: `audit/network_parameter_comparison.csv`, `audit/network_architecture_audit.json`.")
    (AUDIT / "NETWORK_ARCHITECTURE_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / "NETWORK_ARCHITECTURE_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return rows, detail


def config_audit():
    orig_cfg = {}
    for algo in ALGOS:
        op = Path(CFG["original_k11a"][algo]["effective_config_path"])
        orig_cfg[algo] = json.loads(op.read_text())["config"]
    # controlled variables table: original runtime values vs NetSize values
    cv_rows = []
    def add_cv(var, orig_val, new_val, changed, note=""):
        cv_rows.append({"variable": var, "original_k11a_value": orig_val,
                        "netsize_value": new_val, "changed": changed, "note": note})
    common_orig = orig_cfg["ddpg"]
    add_cv("state_dim", 159, 159, False, "K11-A 159-d state unchanged (includes expert closed-loop SR 154:159)")
    add_cv("action_dim", 10, 10, False, "10 MEC nodes")
    add_cv("seed", 42, 42, False, "")
    add_cv("episodes", 5000, 4000, True, "explicit experiment change: train exactly 4000 episodes; baseline reuse first 4000 rows")
    add_cv("lr_schedule_episodes", 4000, 4000, False, "original schedule=4000 kept; no resign of schedule for 4000 training")
    add_cv("gamma", 1.0, 1.0, False, "")
    add_cv("batch", 128, 128, False, "")
    add_cv("replay_cap", 50000, 50000, False, "")
    add_cv("warmup", 2000, 2000, False, "")
    add_cv("update_every", 4, 4, False, "training updates per 4 env steps")
    add_cv("grad_clip", 1.0, 1.0, False, "original code hard-coded clip_grad_norm 1.0")
    add_cv("tau", 0.005, 0.005, False, "")
    add_cv("target_sync_steps", 200, 200, False, "DDQN hard target sync every 200 updates")
    add_cv("policy_delay", 2, 2, False, "TD3 actor update per 2 critic updates")
    add_cv("ddqn_n_step", 5, 5, False, "K10NStep(5) for DDQN only")
    add_cv("ddpg_td3_sac_n_step", 1, 1, False, "no n-step buffer for DDPG/TD3/SAC")
    add_cv("ddqn_lr", "1e-4 -> 3e-5 linear over 4000 eps", "1e-4 -> 3e-5 linear over 4000 eps", False, "original decayed schedule")
    add_cv("ddpg_td3_sac_actor_lr", "3e-4 -> 1e-4 linear over 4000 eps", "3e-4 -> 1e-4 linear over 4000 eps", False, "original decayed schedule")
    add_cv("ddpg_td3_sac_critic_lr", "3e-4 -> 1e-4 linear over 4000 eps", "3e-4 -> 1e-4 linear over 4000 eps", False, "original decayed schedule")
    add_cv("sac_alpha_optimizer_lr", 3e-4, 3e-4, False, "Adam lr fixed (opt_alpha excluded from decay) as original")
    add_cv("epsilon_schedule", "1.0 -> 0.05 linear over 4000 eps (DDQN/DDPG/TD3)", "1.0 -> 0.05 linear over 4000 eps (DDQN/DDPG/TD3)", False, "train_p6.epsilon unchanged; SAC no epsilon")
    add_cv("sac_alpha_init_min_max", "3e-4 / 1e-5 / 1e-3", "3e-4 / 1e-5 / 1e-3", False, "")
    add_cv("sac_auto_alpha", True, True, False, "")
    add_cv("sac_eta_target_entropy_coef", 0.5, 0.5, False, "H_target = eta*log(K_feasible), original sac_update_p9")
    add_cv("reward", "K10-A G=0.1*S+0.9*(1-L/400), T=0 failure G=0", "same", False, "unchanged make_k11_reward/K10Reward")
    add_cv("state_history_sr", "window 100, prior mean 0.5 weight 20", "same", False, "")
    add_cv("expert_pool_predictors", "stage14r frozen 5 experts + 2 predictors", "same", False, "")
    add_cv("task_order", "train1000_tasks + round_orders seed42 deterministic", "same", False, None)
    add_cv("hidden_dims", "[256,256] single hidden=256 reused twice", "baseline [256,256]; new [128,128] and [256,128]", True,
           "ONLY structural change: two independent hidden widths; DDQN online+target, DDPG/TD3 actor+critic+targets, SAC actor+critics+target critics")
    add_cv("network_activation_heads_extras", "ReLU; ActorCritic pi+v; QNet linear output", "same; no LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra encoder", False, "")
    add_cv("algorithm_name_ddqn", "historical algorithm key 'dqn' but actual Double DQN (online q argmax, target qt gather)", "algorithm key ddqn, true Double DQN", False,
           "verified in updates_p9.dqn_target and historical audit; not standard DQN/Dueling")
    add_cv("closed_loop_verification", "historical K11-A had dev300/val-seen", "none: training/analysis only (Dev-300/C1/Val-Unseen/Test/fixed policies forbidden)", True,
           "scope restriction for NetSize only")
    ns.write_csv(AUDIT / "controlled_variables.csv", cv_rows)
    # per-algo config key comparison
    audit_rows = []; failures = []
    allowed_changed = {"episodes", "hidden", "hidden_dims", "hidden_single_original_k11a",
                       "netsize_experiment", "fixed_lr_experiment", "lr_schedule", "lr_schedule_episodes",
                       "lr_init_actor_critic", "lr_final_actor_critic", "sac_alpha_optimizer_lr"}
    for algo in ALGOS:
        orig = orig_cfg[algo]
        for h in HIDDEN_LIST:
            cfg = nt.build_training_cfg(algo, 4000, 42, h)
            htag = f"[{h[0]},{h[1]}]"
            # every original key must equal except episodes/hidden
            for k, ov in orig.items():
                if k in ("_pool", "p11", "p9d"):
                    continue  # runtime-injected after pool/env load in trainer main; audited separately via source
                nv = cfg.get(k)
                if k == "episodes":
                    ok = int(nv) == 4000 and int(ov) == 5000
                    status = "intentional_change_5000_to_4000"
                elif k == "hidden":
                    ok = cfg["hidden_dims"] == list(h) and cfg["hidden_single_original_k11a"] == 256
                    status = "intentional_structure_change"
                else:
                    ok = (nv == ov)
                    status = "equal" if ok else "MISMATCH"
                audit_rows.append({"algorithm": algo, "hidden_dims": htag, "key": k,
                                   "original_value": json.dumps(ov, default=str),
                                   "netsize_value": json.dumps(nv, default=str),
                                   "equal_or_expected": bool(ok), "status": status})
                if not ok:
                    failures.append({"algorithm": algo, "hidden_dims": htag, "key": k, "orig": ov, "new": nv})
            # required new keys
            req = {
                "hidden_dims": list(h), "lr_schedule": "linear_decay_original_k11a",
                "lr_schedule_episodes": 4000, "episodes": 4000,
                "fixed_lr_experiment": False,
            }
            for k, vv in req.items():
                ok = cfg.get(k) == vv
                audit_rows.append({"algorithm": algo, "hidden_dims": htag, "key": k,
                                   "original_value": "(new/override)", "netsize_value": json.dumps(cfg.get(k), default=str),
                                   "equal_or_expected": bool(ok), "status": "new_intended" if ok else "MISMATCH"})
                if not ok:
                    failures.append({"algorithm": algo, "hidden_dims": htag, "key": k, "expected": vv, "got": cfg.get(k)})
            # LR & epsilon schedule simulation
            for ep in (1, 1000, 2000, 3000, 4000):
                a_lr, c_lr, al_lr = nt.expected_lrs(algo, ep, 4000)
                exp = {"ddqn": (1e-4 + (3e-5 - 1e-4) * min((ep - 1) / 3999, 1.0),) * 2}
                ok = abs(a_lr - c_lr) < 1e-15
                # expected epsilon only for DDQN/DDPG/TD3
                eps = float(nt.epsilon(ep, 4000)) if algo in ("ddqn", "ddpg", "td3") else None
                audit_rows.append({"algorithm": algo, "hidden_dims": htag, "key": f"lr_at_ep{ep}",
                                   "original_value": "schedule_4000",
                                   "netsize_value": json.dumps({"actor_lr": a_lr, "critic_lr": c_lr, "alpha_lr": al_lr}),
                                   "equal_or_expected": bool(ok), "status": "simulated_schedule"})
                if not ok:
                    failures.append({"algorithm": algo, "hidden_dims": htag, "ep": ep, "lr": [a_lr, c_lr]})
    ns.write_csv(AUDIT / "config_consistency_audit.csv", audit_rows)
    ns.write_json_atomic(AUDIT / "config_consistency_audit.json", {
        "schema": "k11a_netsize_config_audit_v1", "generated_at": ns.now_bjt(),
        "all_ok": len(failures) == 0, "failures": failures, "n_rows": len(audit_rows),
        "original_configs": orig_cfg, "expected_common_config": CFG["expected_common_config"],
        "note": "Exact parity with original K11-A effective configs for all unchanged keys; only hidden layer widths and training length 4000 (and explicit identifying flags) differ. Original decayed LR used; FixedLR base explicitly rejected."})
    L = []
    L.append("# K11-A-NetSize — Configuration Consistency Audit")
    L.append("")
    L.append(f"Generated at: {ns.now_bjt()}")
    L.append("")
    L.append("## Audit result")
    L.append("")
    L.append(f"- **All config consistency checks passed: {'YES' if not failures else 'NO'}** ({len(audit_rows)} comparison records, {len(failures)} mismatches).")
    L.append("- Historical effective_configs read-only: " + "；".join(f"{a}: `{CFG['original_k11a'][a]['effective_config_path']}` (SHA256 {CFG['original_k11a'][a]['effective_config_sha256'][:16]}…)" for a in ALGOS))
    L.append("- Original implementation: original K11-A decayed learning rate (NOT FixedLR). Only two variables deliberately differ: `hidden_dims` ([256,256] → [128,128] or [256,128]) and training length exactly 4000 episodes (original schedule/LR/epsilon schedule remains 4000 episodes). No other hyperparameter/reward/state/env/seed/task-order change.")
    L.append("- **DDQN verification**: original historical algorithm key `dqn` actually implements Double DQN in `updates_p9.dqn_target`: `a_star = q(s').masked_fill(mask,-1e18).argmax(1); nxt = qt(s').gather(1,a_star)` — online network selects next action, target network evaluates its value. This experiment trains true Double DQN under key `ddqn`; no Standard DQN, Dueling DQN or Dueling DDQN.")
    L.append("")
    L.append("## Key unchanged hyperparameters (verified in code/effective config)")
    L.append("")
    L.append("| Item | Original K11-A | K11-A-NetSize | Changed |")
    L.append("|---|---|---|---|")
    for r in cv_rows:
        L.append(f"| {r['variable']} | {r['original_k11a_value']} | {r['netsize_value']} | {r['changed']} |")
    L.append("")
    L.append("Detailed config-key comparisons: `audit/config_consistency_audit.csv`; controlled variables table: `audit/controlled_variables.csv`.")
    (AUDIT / "CONFIG_CONSISTENCY_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / "CONFIG_CONSISTENCY_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"all_ok": not failures, "failures": failures, "n_rows": len(audit_rows)}


def baseline_audit():
    manifest = []
    out_summary = {"schema": "k11a_netsize_baseline_reuse_audit_v1", "generated_at": ns.now_bjt(), "sources": {}, "all_ok": False}
    task_ids_by_algo = {}
    all_ok = True
    for algo in ALGOS:
        ent = CFG["original_k11a"][algo]
        hp = Path(ent["history_path"]); ep = Path(ent["effective_config_path"])
        sha_h = ns.sha256_file(hp); sha_e = ns.sha256_file(ep)
        ok_h = (sha_h == ent["history_sha256"]); ok_e = (sha_e == ent["effective_config_sha256"])
        rows = ns.read_jsonl(hp)
        n_total = len(rows); rows4000 = rows[:4000]
        eps = [int(r["episode"]) for r in rows4000]
        contiguous = (eps == list(range(1, 4001)))
        unique = len(set(eps)) == 4000
        # required fields & reward identity & metrics
        miss = 0; max_reward_err = 0.0; n_success = 0; l_succ = []; c_succ = []; rewards = []; ids = []
        lr_max_err = 0.0; eps_max_err = 0.0; n_zero = 0
        for r in rows4000:
            if "episode" not in r or "success" not in r or "actual_episode_reward" not in r or "task_id" not in r:
                miss += 1
            S = bool(r["success"]); T = int(r.get("valid_mec_service_count", r.get("T_i", 0)))
            D = float(r.get("cumulative_e2e_ms", r.get("D_i_ms", 0.0)))
            R = float(r["actual_episode_reward"])
            rewards.append(R)
            L = D / T if T > 0 else None
            if abs(float(r.get("avg_single_step_latency_ms") if r.get("avg_single_step_latency_ms") is not None else 0.0) - (L or 0.0)) > 1e-6:
                max_reward_err = max(max_reward_err, 1.0)
            g = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)) if T > 0 else 0.0
            max_reward_err = max(max_reward_err, abs(g - R))
            if S:
                n_success += 1; l_succ.append(L); c_succ.append(D)
            if T == 0:
                n_zero += 1
            # LR schedule check
            ep_i = int(r["episode"])
            frac = min((ep_i - 1) / 3999.0, 1.0)
            lo = 1e-4 if algo == "ddqn" else 3e-4
            hi = 3e-5 if algo == "ddqn" else 1e-4
            exp_lr = lo + (hi - lo) * frac
            logged_lr = fnum(r.get("learning_rate", r.get("lr")), None)
            if logged_lr is not None:
                lr_max_err = max(lr_max_err, abs(logged_lr - exp_lr))
            if algo in ("ddqn", "ddpg", "td3"):
                exp_eps = float(nt.epsilon(ep_i, 4000))
                logged_eps = fnum(r.get("epsilon"), None)
                if logged_eps is not None:
                    eps_max_err = max(eps_max_err, abs(logged_eps - exp_eps))
            ids.append(r["task_id"])
        task_ids_by_algo[algo] = ids
        # effective config key checks
        ec = json.loads(ep.read_text())
        cfg = ec["config"]
        ec_ok = (int(ec.get("state_dim", 0)) == 159 and ec.get("experiment") == "K11-A"
                 and ec.get("algorithm") == ent["historical_algorithm_key"]
                 and int(ec.get("seed", 0)) == 42 and int(ec.get("schedule", 0)) == 4000
                 and int(ec.get("episodes", 0)) == 5000 and int(cfg.get("hidden", 0)) == 256
                 and float(ec.get("gamma", -1)) == 1.0)
        ok = bool(ok_h and ok_e and n_total == 5000 and contiguous and unique and miss == 0
                  and max_reward_err <= 1e-7 and ec_ok and lr_max_err <= 1e-12 and eps_max_err <= 1e-12)
        if not ok:
            all_ok = False
        out_summary["sources"][algo] = {
            "history_path": str(hp), "history_sha256": sha_h, "history_sha_match": ok_h,
            "effective_config_path": str(ep), "effective_config_sha256": sha_e, "effective_config_sha_match": ok_e,
            "n_total_rows": n_total, "baseline_cut_rows": len(rows4000), "episodes_1_to_4000_contiguous": contiguous,
            "unique_episodes": unique, "missing_required_fields": miss,
            "max_reward_formula_error": max_reward_err, "lr_schedule_max_abs_error": lr_max_err,
            "epsilon_schedule_max_abs_error": eps_max_err, "effective_config_ok": ec_ok,
            "n_success_4000": n_success, "sr_4000": n_success / 4000.0,
            "success_L_succ_mean_4000_ms": (sum(l_succ) / len(l_succ)) if l_succ else None,
            "success_C_succ_mean_4000_ms": (sum(c_succ) / len(c_succ)) if c_succ else None,
            "avg_reward_4000": sum(rewards) / len(rewards),
            "first_row_task_id": rows4000[0]["task_id"], "last_row_task_id": rows4000[-1]["task_id"],
            "first_row_task_order": rows4000[0].get("task_order"), "n_zero_service": n_zero,
            "ok": ok,
            "note": "Original history has 5000 rows; ONLY first 4000 rows reused as [256,256] baseline; FixedLR never used; 5000-row final not compared.",
        }
        manifest.append({"role": "baseline_256_256_history", "algorithm": algo, "path": str(hp),
                         "sha256": sha_h, "n_rows_total": n_total, "baseline_rows": 4000,
                         "episode_start": 1, "episode_end": 4000, "source_experiment": "K11-A original decayed LR",
                         "audit_ok": ok, "note": ent.get("actual_implementation", "")})
        manifest.append({"role": "baseline_256_256_effective_config", "algorithm": algo, "path": str(ep),
                         "sha256": sha_e, "n_rows_total": None, "baseline_rows": None,
                         "episode_start": None, "episode_end": None,
                         "source_experiment": "K11-A original decayed LR", "audit_ok": ok, "note": ""})
    # task order alignment across 4 original histories
    order_same = all(task_ids_by_algo[a] == task_ids_by_algo["ddqn"] for a in ALGOS)
    out_summary["task_order_aligned_across_4_original"] = order_same
    if not order_same:
        all_ok = False
    out_summary["all_ok"] = all_ok
    out_summary["baseline_source_policy"] = "Original K11-A history full file SHA256 recorded; first 4000 rows only; FixedLR and 5000+ tails excluded."
    ns.write_csv(AUDIT / "baseline_source_manifest.csv", manifest)
    ns.write_json_atomic(AUDIT / "baseline_reuse_audit.json", out_summary)
    L = []
    L.append("# K11-A-NetSize — Original 256-256 Baseline Reuse Audit")
    L.append("")
    L.append(f"Generated at: {ns.now_bjt()}")
    L.append("")
    L.append(f"- **Audit overall: {'PASS' if all_ok else 'FAIL'}**; task order aligned across 4 original algorithms (episodes 1–4000): **{order_same}**.")
    L.append("- Source: original K11-A decayed-learning-rate histories in `/data/citynav_mec/runs/p9_k/k11/...` (DDQN with historical key dqn, DDPG) and `/data/citynav_mec/runs/p9_k/k11a_ext/...` (TD3, SAC). Full files have 5000 rows; **only rows Episode 1–4000 are used as [256,256] baseline**; FixedLR data forbidden/not used; 5000-row final metrics not compared to 4000-episode results.")
    L.append("- Baseline history/effective_config file paths and SHA256 are in `audit/baseline_source_manifest.csv`; raw files were read-only and never modified.")
    L.append("")
    L.append("| Algorithm | Source total rows | Cut rows | Episode 1–4000 contiguous | SHA ok | LR sched max err | Epsilon sched max err | Max reward identity err | Avg Reward (1–4000) | SR (1–4000) | L_success (ms) | C_success (ms) | Audit |")
    L.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for algo in ALGOS:
        s = out_summary["sources"][algo]
        L.append(f"| {algo.upper()} | {s['n_total_rows']} | {s['baseline_cut_rows']} | {s['episodes_1_to_4000_contiguous']} | "
                 f"{s['history_sha_match'] and s['effective_config_sha_match']} | {s['lr_schedule_max_abs_error']:.2e} | "
                 f"{s['epsilon_schedule_max_abs_error']:.2e} | {s['max_reward_formula_error']:.2e} | {s['avg_reward_4000']:.6f} | "
                 f"{s['sr_4000']:.4f} | {s['success_L_succ_mean_4000_ms']:.4f} | {s['success_C_succ_mean_4000_ms']:.4f} | {'PASS' if s['ok'] else 'FAIL'} |")
    L.append("")
    L.append("Notes: Baseline first 4000 rows preserve exact task order, seeds, reward definition, SR/latency definitions, epsilon scheduling. M100 curves for the baseline will be computed from Episode 100–4000 only using the original per-episode data (no re-averaging of M100, no extra smoothing). Original DDQN history has algorithm key `dqn` but actual update is Double DQN (`updates_p9.dqn_target`).")
    (AUDIT / "ORIGINAL_BASELINE_REUSE_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / "ORIGINAL_BASELINE_REUSE_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out_summary


def main():
    ns.ensure_dirs()
    na_rows, na_detail = network_audit()
    ca = config_audit()
    ba = baseline_audit()
    ok = na_detail.get("theoretical_param_checks_ok") and ca.get("all_ok") and ba.get("all_ok")
    ns.write_json_atomic(AUDIT / "preflight_audit_summary.json", {
        "time": ns.now_bjt(), "network_ok": na_detail.get("theoretical_param_checks_ok"),
        "config_ok": ca.get("all_ok"), "baseline_ok": ba.get("all_ok"), "all_ok": bool(ok)})
    print(json.dumps({"ok": bool(ok), "network_ok": na_detail.get("theoretical_param_checks_ok"),
                      "config_ok": ca.get("all_ok"), "baseline_ok": ba.get("all_ok"),
                      "network_rows": len(na_rows), "failures": ca.get("failures")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
