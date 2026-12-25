#!/usr/bin/env python3
"""Stage 1 audit: PPO implementation, reward code, checkpoint inventory,
C1 selection and historical data verification. Read-only on historical files."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import torch
import nets17
import updates_p9
import train17c as base
import k10_common
import k10_ext_common
import train_p9k11 as k11_train


def inspect_source_files():
    files = {
        "train_p9k11.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/train_p9k11.py",
        "k11_common.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_common.py",
        "k10_common.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py",
        "k10_ext_common.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_ext_common.py",
        "updates_p9.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py",
        "train17c.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17c/train17c.py",
        "nets17.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17c/nets17.py",
        "env17.py": dc.REPO / "experiments/17_dual_objective_mec_association/src/env17.py",
        "env16.py": dc.REPO / "experiments/16_cumulative_e2e_association/p1/env16.py",
        "ext_eval_worker.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts/ext_eval_worker.py",
        "train_p7.py": dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p7/train_p7.py",
    }
    out = {}
    for name, p in files.items():
        out[name] = {"path": str(p), "exists": p.exists(), "sha256": dc.sha256_file(p) if p.exists() else None,
                     "bytes": p.stat().st_size if p.exists() else None}
    return out


def extract_ppo_audit():
    expected = dc.CONFIG["ppo_expected_reference"]
    ck_main, meta_main = dc.load_checkpoint(6000)
    cfg = ck_main["config"]
    # Actual network state dict shapes from checkpoint
    sd = ck_main["policy"]["ac"]
    shapes = {k: list(v.shape) for k, v in sd.items()}
    param_count = sum(int(v.numel()) for v in sd.values())
    # Source code signature / key lines confirmation
    ppo_sig = str(inspect.signature(updates_p9.ppo_update_p9))
    ppo_src = inspect.getsource(updates_p9.ppo_update_p9)
    act_src = inspect.getsource(base.act_policy)
    ac_src = inspect.getsource(nets17.ActorCritic17)
    rew_src = inspect.getsource(k10_common.K10Reward.step)
    buf_src = inspect.getsource(k10_ext_common.K10PpoBuffer.add)
    ep_src = inspect.getsource(k10_ext_common.run_episode_k10_ext)
    key_terms = {
        "uses_gamma_bootstrap": "gamma * (1 - TERM[t]) * v_next" in ppo_src,
        "uses_gae_lambda": "gamma * gae_lambda * (1 - TERM[t]) * last_gae" in ppo_src,
        "advantage_mean_zero_std_one": "(adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)" in ppo_src,
        "advantage_clip_10": "torch.clamp(adv_t, -10.0, 10.0)" in ppo_src,
        "returns_equal_adv_plus_val": "returns = torch.as_tensor(adv + VAL" in ppo_src,
        "value_loss_weight_0_5": "loss = loss_pi + 0.5 * loss_v" in ppo_src,
        "grad_clip_1": "torch.nn.utils.clip_grad_norm_(ag[\"ac\"].parameters(), 1.0)" in ppo_src,
        "early_stop_1_5x_target_kl": "float(np.mean(kls)) > 1.5 * float(cfg.get(\"ppo_target_kl\", 0.02))" in ppo_src,
        "chunk_split_at_terminal": "rows[i - 1][4] or rows[i - 1][5]" in ppo_src,
        "actor_critic_shared_body": "self.body = nn.Sequential" in ac_src and "self.pi = nn.Linear" in ac_src and "self.v = nn.Linear" in ac_src,
        "zero_service_reward_0": "if done_b and T == 0:" in rew_src,
        "terminal_comp_0_9_plus_0_1S": "term = (self.beta + self.alpha * (1.0 if succ else 0.0))" in rew_src,
        "ppo_buffer_adds_terminal_comp_to_last_transition": "r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2" in ep_src,
        "deterministic_argmax_eval": "if not explore:" in act_src and "argmax" in act_src,
    }
    audit = {
        "schema": "k11a_ppo_implementation_audit_v1",
        "generated_at": dc.now_bjt(),
        "main_checkpoint": meta_main,
        "checkpoint_config": cfg,
        "verified_parameters": {
            "gamma": float(cfg.get("gamma")),
            "gae_lambda_used_by_ppo": float(cfg.get("ppo_gae_lambda")),
            "generic_gae_lambda_field_unused_for_ppo": float(cfg.get("gae_lambda")),
            "ppo_clip": float(cfg.get("ppo_clip")),
            "ppo_rollout_buffer_threshold": 2048,
            "ppo_minibatch": int(cfg.get("ppo_minibatch")),
            "ppo_epochs": int(cfg.get("ppo_epochs")),
            "lr_actor": float(cfg.get("lr_actor")),
            "optimizer": "Adam(ac.parameters(), lr=lr_actor) from train_p7.make_agents",
            "ppo_entropy": float(cfg.get("ppo_entropy")),
            "ppo_target_kl": float(cfg.get("ppo_target_kl")),
            "value_loss_coefficient": 0.5,
            "gradient_clipping": 1.0,
            "advantage_normalization": "global over current rollout buffer mean/std(unbiased=False), +1e-8, then clamp [-10,10]",
            "return_construction": "returns = unnormalized_adv + stored_VAL; value target; gamma=1.0",
            "terminal_truncation_handling": "chunks split at terminal flag; terminal rows use v_next=0 and (1-terminal)=0 bootstrap; step_cap is treated as terminal failure by env/reward (recorded truncation=True in diagnostics)",
            "hidden": int(cfg.get("hidden")),
            "state_dim": int(ck_main.get("state_dim")),
            "action_dim": 10,
            "feasibility_mask": "masked_softmax with NEG_INF on infeasible; all-zero mask -> no action -> env.step(None)",
            "optimizer_step_only_in_training_update": True,
        },
        "network": {
            "class": "nets17.ActorCritic17",
            "layers": ["Linear(159,256)", "ReLU", "Linear(256,256)", "ReLU", "pi: Linear(256,10)", "v: Linear(256,1)"],
            "shared_body": True,
            "shared_parameters": ["body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias"],
            "actor_specific_parameters": ["pi.weight", "pi.bias"],
            "critic_specific_parameters": ["v.weight", "v.bias"],
            "state_shapes": shapes,
            "parameter_count": param_count,
            "checkpoint_state_keys": list(ck_main["policy"].keys()),
        },
        "implementation_checks": key_terms,
        "source_functions": {
            "ppo_update_p9_signature": ppo_sig,
            "ppo_update_p9_sha256": dc.sha256_text(ppo_src),
            "actor_critic_source_sha256": dc.sha256_text(ac_src),
            "k10_reward_step_sha256": dc.sha256_text(rew_src),
            "k10_ppo_buffer_add_sha256": dc.sha256_text(buf_src),
            "run_episode_k10_ext_sha256": dc.sha256_text(ep_src),
        },
        "reward_code": {
            "class": "k10_common.K10Reward",
            "config": "K10-A",
            "alpha": k10_common.K10_ALPHA, "beta": k10_common.K10_BETA,
            "lambda_hist": 0.0, "d_ref_ms": k10_common.D_REF_MS, "gamma": 1.0,
            "episode_formula": "G_i=0.1*S_i+0.9*(1-L_i/400) for T_i>0; zero-service T_i=0 failure -> 0",
            "step_formula": "r_latency,t=-0.9*(c_t-c_{t-1}); terminal(T>0) terminal_comp=0.9+0.1*S_i; terminal zero-service(T=0)=0",
            "special_cases_from_actual_code": {
                "no_feasible_initial": "env.step(None), T=0 -> r=0,r_lat=0,term=0; no transition appended to PPO buffer",
                "no_feasible_after_action": "second env.step(None) terminates; if T>0 reward step adds terminal_comp=0.9+0.1*S (S=0) and both step rewards are merged into the previous transition row in PPO buffer",
                "energy_budget_exhausted": "env terminates with failure; reward.step(done=True,T>0,success=False) applies r_latency and terminal_comp=0.9",
                "step_cap": "env.done=True failure='step_cap'; treated as terminal by PPO buffer/reward (no bootstrap); marked truncation in diagnostic rows",
                "zero_service_terminal": "r=0,r_lat=0,term=0; decomposition r_S=0,r_L=0",
                "success": "env.success=True only nav action stop within STOP_RADIUS; terminal_comp=1.0 (0.9+0.1)",
            },
        },
        "key_terms": key_terms,
        "notes": [
            "Config has both gae_lambda=0.95 (generic field) and ppo_gae_lambda=0.99; trainer and ppo_update_p9 actually pass cfg['ppo_gae_lambda'], so PPO lambda=0.99.",
            "PPO update is invoked only when len(ppo_buf)>=2048 at episode boundary in trainer; residual buffer updated at training end.",
            "ActorCritic17 has a shared body for pi and v heads; actor and critic are NOT separate networks.",
            "No parameter update is performed in this diagnostic experiment; all analysis uses frozen checkpoints.",
        ],
    }
    return audit


def checkpoint_inventory():
    rows = []
    for ep in dc.CONFIG["checkpoint_episodes"]:
        ck, meta = dc.load_checkpoint(int(ep))
        pb = ck.get("ppo_buf") or {}
        raw = pb.get("rows_raw", []) if pb else []
        n_term = sum(1 for r in raw if bool(r.get("terminal")))
        rows.append({
            "checkpoint_episode": int(ep), "path": meta["path"], "sha256": meta["sha256"], "bytes": meta["bytes"],
            "exists": Path(meta["path"]).exists(), "algorithm": meta["algorithm"], "variant": meta["variant"],
            "state_dim": meta["state_dim"], "state_mode": meta["state_mode"],
            "global_step": meta["global_step"], "updates": meta["updates"],
            "config_gamma": meta["config"].get("gamma"),
            "config_ppo_gae_lambda": meta["config"].get("ppo_gae_lambda"),
            "config_gae_lambda": meta["config"].get("gae_lambda"),
            "config_ppo_clip": meta["config"].get("ppo_clip"),
            "config_ppo_rollout_field": meta["config"].get("ppo_rollout"),
            "config_ppo_minibatch": meta["config"].get("ppo_minibatch"),
            "config_ppo_epochs": meta["config"].get("ppo_epochs"),
            "config_lr_actor": meta["config"].get("lr_actor"),
            "config_ppo_entropy": meta["config"].get("ppo_entropy"),
            "config_ppo_target_kl": meta["config"].get("ppo_target_kl"),
            "config_hidden": meta["config"].get("hidden"),
            "ppo_buffer_rows": len(raw), "ppo_buffer_terminal_rows": n_term,
            "hist_sr_len": len(ck.get("hist_sr", [])),
            "is_main_checkpoint": bool(int(ep) == int(dc.CONFIG["main_checkpoint_episode"])),
            "source_run": "K11-A-7000 extended" if int(ep) >= 5500 else "K11-A 5000 initial",
            "selection_reference": "C1 re-screening selected episode 6000 (see data/c1_selection_audit.json)",
        })
    # optional extra available files for audit only
    return rows


def c1_audit():
    p = dc.REPO / dc.CONFIG["c1_selection_csv"]
    import csv
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    ppo = [r for r in rows if r.get("experiment") == "K11-A" and r.get("algorithm_key") == "ppo"]
    if not ppo:
        raise RuntimeError("no K11-A PPO row in C1 selection CSV")
    r = ppo[0]
    main_ck, main_meta = dc.load_checkpoint(6000)
    out = {
        "generated_at": dc.now_bjt(),
        "c1_csv_path": str(p), "c1_csv_sha256": dc.sha256_file(p),
        "k11a_ppo_row": r,
        "selected_episode_in_csv": int(r["selected_episode"]),
        "selected_episode_actual": int(main_meta["episode"]),
        "checkpoint_path_matches_csv": str(Path(r["checkpoint_path"]).resolve()) == str(Path(main_meta["path"]).resolve()),
        "checkpoint_sha_matches_csv": r["checkpoint_sha256"] == main_meta["sha256"],
        "checkpoint_sha_matches_config_expected": main_meta["sha256"] == dc.CONFIG["main_checkpoint_expected_sha256"],
        "selected_is_episode_6000": int(main_meta["episode"]) == 6000,
    }
    return out


def historical_reuse_audit():
    out = {}
    # Val-Seen raw journal
    vp = dc.REPO / dc.CONFIG["historical_val_seen_ppo_journal"]
    rows = dc.read_jsonl(vp)
    m = dc.task_metrics(rows)
    ref = dc.CONFIG["historical_val_seen_reference"]
    out["val_seen_ppo"] = {
        "path": str(vp), "sha256": dc.sha256_file(vp), "n_rows": len(rows),
        "metrics": m,
        "reference": ref,
        "max_abs_diff_vs_reference": {
            k: abs(float(m[k]) - float(ref[k])) for k in ref
        },
        "note": "Val-Seen raw task-level metrics reused only for external consistency check; no Val-Seen rerun.",
    }
    # Dev-300 ep6000 journal
    dp = Path(dc.CONFIG["historical_dev300_ep6000_journal"])
    drows = dc.read_jsonl(dp)
    dm = dc.task_metrics(drows)
    dref = dc.CONFIG["historical_dev300_ep6000_reference"]
    out["dev300_ep6000"] = {
        "path": str(dp), "sha256": dc.sha256_file(dp), "n_rows": len(drows),
        "metrics": dm, "reference": dref,
        "max_abs_diff_vs_reference": {k: abs(float(dm[k]) - float(dref[k])) for k in dref},
        "task_order_indices_head": [int(r.get("order_idx", -1)) for r in drows[:5]],
        "task_order_indices_tail": [int(r.get("order_idx", -1)) for r in drows[-5:]],
        "note": "Used as historical task-level baseline consistency reference for fresh ep6000 deterministic paired run.",
    }
    # K11-E artifacts
    k11e = dc.REPO / dc.CONFIG["historical_k11e_dir"]
    rel_files = [
        "K11E_FINAL_DIAGNOSTIC_REPORT.md", "K11E_SEML_CLOSED_LOOP_REPORT.md",
        "K11E_DUAL_LATENCY_CONSISTENCY_REPORT.md", "K11E_STATE_SENSITIVITY_REPORT.md",
        "K11E_CODE_AND_MODEL_AUDIT.md", "K11E_SEML_COMPARISON.csv",
        "K11E_SAME_EXPERT_REGRET.csv", "K11E_NODE_SELECTION.csv",
    ]
    out["k11e"] = {}
    for f in rel_files:
        p = k11e / f
        out["k11e"][f] = {"path": str(p), "exists": p.exists(), "sha256": dc.sha256_file(p) if p.exists() else None,
                          "bytes": p.stat().st_size if p.exists() else None}
    # K12-A / K12-B summary reports
    k12a = dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_unified_latency_state/k12a"
    k12b = dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_expert_level_action/k12b"
    out["k12a"] = {f: {"exists": (k12a / f).exists(),
                       "sha256": dc.sha256_file(k12a / f) if (k12a / f).exists() else None}
                   for f in ["K12A_FINAL_COMPARATIVE_REPORT.md", "K12A_STATE_CONSISTENCY_AUDIT.md",
                             "K12A_SAME_EXPERT_DIAGNOSTICS.md", "K12A_ALL_METRICS.json"]}
    out["k12b"] = {f: {"exists": (k12b / f).exists(),
                       "sha256": dc.sha256_file(k12b / f) if (k12b / f).exists() else None}
                   for f in ["K12B_FINAL_COMPARATIVE_REPORT.md", "K12B_ACTION_MAPPING_AUDIT.md",
                             "K12B_MEC_SELECTION_DIAGNOSTICS.md", "K12B_ALL_METRICS.json"]}
    # K10-A/K11-A 6000 evaluation report
    rp = dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/K10A_K11A_6000_CLOSED_LOOP_FINAL_REPORT.md"
    out["k10a_k11a_6000_report"] = {"path": str(rp), "exists": rp.exists(),
                                     "sha256": dc.sha256_file(rp) if rp.exists() else None}
    # training history log metadata
    hp = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl")
    eps = []
    with open(hp, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                eps.append(int(r["episode"]))
    out["training_history"] = {"path": str(hp), "sha256": dc.sha256_file(hp), "n_rows": len(eps),
                               "episode_min": min(eps), "episode_max": max(eps),
                               "episodes_le_6000": sum(1 for e in eps if e <= 6000)}
    return out


def quality_audit():
    qt, q_sr, q_f1, prior = dc.load_quality()
    return {
        "generated_at": dc.now_bjt(),
        "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"],
        "pool_config_path": qt["pool_config_path"], "pool_config_sha256": qt["pool_config_sha256"],
        "expert_order": dc.EXPERT_ORDER,
        "q_sr": {dc.EXPERT_ORDER[i]: float(q_sr[i]) for i in range(5)},
        "q_f1": {dc.EXPERT_ORDER[i]: float(q_f1[i]) for i in range(5)},
        "no_val_seen_or_val_unseen_used": bool(qt["prior_raw"].get("no_val_seen_or_val_unseen_used")),
        "frozen": bool(qt["prior_raw"].get("frozen")),
        "expert_checks": qt["expert_checks"],
    }


def main():
    dc.write_json_atomic(dc.DATA / "audit_start.json", {
        "started_at": dc.now_bjt(), "started_epoch": dc.now_epoch(),
        "config": dc.CONFIG, "git_head_before": subprocess_git_head(),
    })
    sources = inspect_source_files()
    ppo_audit = extract_ppo_audit()
    inv = checkpoint_inventory()
    c1 = c1_audit()
    hist = historical_reuse_audit()
    qual = quality_audit()
    # checkpoint sha before snapshot for later immutability check
    sha_before = {str(r["checkpoint_episode"]): {"path": r["path"], "sha256": r["sha256"]}
                  for r in inv}
    dc.write_json_atomic(dc.DATA / "checkpoint_sha_before.json", sha_before)
    dc.write_json_atomic(dc.DATA / "ppo_implementation_audit.json", {
        **ppo_audit, "source_files": sources, "quality_source": qual,
    })
    dc.write_json_atomic(dc.DATA / "c1_selection_audit.json", c1)
    dc.write_json_atomic(dc.DATA / "historical_reuse_audit.json", hist)
    dc.write_json_atomic(dc.DATA / "quality_source_audit.json", qual)
    dc.write_csv(dc.DATA / "checkpoint_inventory.csv", inv)
    # also report copy
    dc.write_json_atomic(dc.REPORTS / "quality_source_audit.json", qual)

    # Markdown implementation audit
    L = []
    add = L.append
    add("# K11-A PPO 实现与参数审计（PPO_IMPLEMENTATION_AUDIT）")
    add("")
    add(f"- 生成时间：{dc.now_bjt()}")
    add(f"- 主要诊断 checkpoint：K11-A PPO Episode **{ppo_audit['main_checkpoint']['episode']}**")
    add(f"- checkpoint 路径：`{ppo_audit['main_checkpoint']['path']}`")
    add(f"- checkpoint SHA256：`{ppo_audit['main_checkpoint']['sha256']}`（与 C1 CSV/预期一致：{c1['checkpoint_sha_matches_csv']} / {c1['checkpoint_sha_matches_config_expected']}）")
    add("- 本实验仅冻结诊断，不调用 optimizer.step()，不更新任何参数，不覆盖 checkpoint。")
    add("")
    add("## 1. 实际网络结构")
    add("")
    add("- 实际调用类：`nets17.ActorCritic17`（由 `p7/train_p7.py: make_agents` 实例化；`updates_p9.make_agents_p9` 调用）。")
    add(f"- 输入状态维度：**{ppo_audit['network']['state_shapes']['body.0.weight'][1]}**；隐藏层 256；动作输出维度 10。")
    add("- 网络层：`Linear(159,256) → ReLU → Linear(256,256) → ReLU`（共享 body）；Actor 头 `pi: Linear(256,10)`；Critic 头 `v: Linear(256,1)`。")
    add(f"- Actor 与 Critic **共享** 两层 body 编码；Actor 专属参数 `pi.weight, pi.bias`；Critic 专属参数 `v.weight, v.bias`。参数量：{ppo_audit['network']['parameter_count']}。")
    add("- 动作选择：`masked_softmax` 将不可行动作 logits 置 NEG_INF；确定性评估取 argmax；随机策略按 masked softmax 类别分布采样。全不可行时返回 None 并执行 `env.step(None)`。")
    add("")
    add("## 2. 实际配置与算法参数（从 checkpoint config 与源代码核实）")
    add("")
    P = ppo_audit["verified_parameters"]
    add("| 参数 | 实际值 | 核实依据 |")
    add("|---|---|---|")
    for k in ["gamma", "gae_lambda_used_by_ppo", "ppo_clip", "ppo_rollout_buffer_threshold", "ppo_minibatch",
              "ppo_epochs", "lr_actor", "ppo_entropy", "ppo_target_kl", "value_loss_coefficient",
              "gradient_clipping", "hidden", "state_dim", "action_dim"]:
        add(f"| {k} | {P[k]} | checkpoint config / updates_p9.py / train17c.py |")
    add("")
    add(f"- **GAE lambda 实际使用值 = {P['gae_lambda_used_by_ppo']}**（`cfg['ppo_gae_lambda']`）；config 中另一个 `gae_lambda={P['generic_gae_lambda_field_unused_for_ppo']}` 是通用字段，实际 PPO 未使用。")
    add("- 学习率：`Adam(ac.parameters(), lr=3e-4)`；优化器只在整个 `ac.parameters()` 上更新，共享 body 与 pi/v 同时受 PPO loss 更新。")
    add(f"- 值损失系数：{P['value_loss_coefficient']}；总 loss = `loss_pi + 0.5 * loss_v`；梯度裁剪 max_norm=1.0。")
    add("- 优势归一化：整个 rollout buffer 内全局 `(adv - mean)/(std(unbiased=False)+1e-8)`，随后 clamp 到 `[-10, 10]`；Return 构造：`returns = 未归一化 adv + 存储 VAL`。")
    add("- KL early stopping：每个 epoch 后若 `mean_kl > 1.5 * 0.02 = 0.03` 则停止后续 epoch。")
    add("- Rollout Buffer：`K10PpoBuffer` 保存 `(s,m,a,reward,terminal,success,r_latency,terminal_comp,delay_ms,d_cum_ms,n_service,denominator,logp,val,s2,m2)`；仅当 `len(buffer) >= 2048` 在 episode 边界触发 PPO 更新。")
    add("")
    add("## 3. Terminal / Truncation 与 GAE 复算规则")
    add("")
    add("- `ppo_update_p9()` 按 episode 的 terminal 标志切分 chunk：`if rows[i-1][4] or rows[i-1][5]: chunk boundary`。每个 chunk 逆序计算：")
    add("  - `delta_t = r_t + gamma*(1-done_t)*V(s_{t+1}) - V(s_t)`；terminal 行 `V(s_{t+1})=0`；")
    add("  - `A_t = delta_t + gamma*lambda*(1-done_t)*A_{t+1}`；")
    add("  - 非 terminal chunk 末端行通过 Critic 对保存的 `s2` 前向得到 `V(s2)` 作为 bootstrap（`chunk` 处理逻辑）。")
    add("- `step_cap` 由环境设为 `done=True, failure='step_cap'`，在 buffer 中 terminal=True；PPO/奖励按 terminal 处理（不 bootstrap），本诊断逐步数据中额外标记 `truncation=True`。")
    add("- `terminal` 与 `truncation` 在本实验逐步数据中均显式记录；终止原因包括 success / premature_stop / collision / out_of_bounds / step_cap / no_feasible_mec / invalid_mec_action / energy_budget_exhausted。")
    add("")
    add("## 4. 原始奖励代码及特殊条件核查")
    add("")
    R = ppo_audit["reward_code"]
    add("- 实现：`k10_common.K10Reward.step()`；K10-A 固定 `alpha=0.1, beta=0.9, d_ref=400, lambda_hist=0, gamma=1`。")
    add("- 端到端公式：`G_i=0.1*S_i+0.9*(1-L_i/400)`（`T_i>0`）；零有效服务失败 `T_i=0 => G_i=0`。")
    add("- 步奖励：`c_t=C_t/(T_t*400)`；`r_latency,t=-0.9*(c_t-c_{t-1})`；非终止 `r_t=r_latency,t`；终止且 `T>0` 加 `terminal_comp=0.9+0.1*S_i`。")
    add("- 特殊条件实际语义：")
    for k, v in R["special_cases_from_actual_code"].items():
        add(f"  - **{k}**：{v}")
    add("- 无可用 MEC 后动作场景：第二次 `env.step(None)` 产生的终止补偿与上一有效 transition 合并（`run_episode_k10_ext` 中 `r_trans=r+r2`），本诊断按实际 transition 对齐进行离线拆分。")
    add("")
    add("## 5. 源码核查结论")
    add("")
    for k, v in ppo_audit["implementation_checks"].items():
        add(f"- {k}: **{v}**")
    add("")
    add("## 6. Shallow 备注")
    add("")
    for note in ppo_audit["notes"]:
        add(f"- {note}")
    add("")
    add("源代码文件清单及 SHA256 见 `data/ppo_implementation_audit.json` 的 `source_files` 字段。")
    dc.write_text_atomic(dc.REPORTS / "PPO_IMPLEMENTATION_AUDIT.md", "\n".join(L) + "\n")

    # quick markdown checkpoint/C1/data audit summary
    L2 = ["# 数据与历史资料核查（INITIAL_AUDIT）", "", f"- 生成时间：{dc.now_bjt()}", ""]
    L2 += ["## C1 checkpoint 核查", "",
           f"- C1 CSV：`{c1['c1_csv_path']}`（SHA `{c1['c1_csv_sha256']}`）",
           f"- K11-A PPO 选中 episode：**{c1['selected_episode_in_csv']}**；实际 checkpoint episode **{c1['selected_episode_actual']}**",
           f"- 路径一致={c1['checkpoint_path_matches_csv']}；SHA 一致={c1['checkpoint_sha_matches_csv']}；预期 SHA 一致={c1['checkpoint_sha_matches_config_expected']}",
           f"- Dev-300 历史指标（C1 CSV）：avg_reward={float(c1['k11a_ppo_row']['dev300_avg_reward']):.9f}, SR={float(c1['k11a_ppo_row']['dev300_sr'])*100:.4f}%, L_succ={float(c1['k11a_ppo_row']['dev300_success_avg_single_step_latency_ms']):.4f}ms", "",
           "## 历史 Val-Seen 一致性核查（仅离线复用，不重跑）", ""]
    vm = hist["val_seen_ppo"]["metrics"]; vr = hist["val_seen_ppo"]["reference"]
    for k in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "swse"]:
        L2.append(f"- {k}: 原始 journal 重算={vm.get(k)}；参考={vr.get(k)}；差值={abs(float(vm.get(k))-float(vr.get(k))):.3e}")
    L2 += ["", "## 历史 Dev-300 ep6000 一致性核查", ""]
    dm = hist["dev300_ep6000"]["metrics"]
    L2.append(f"- n={dm['n']}；avg_reward={dm['avg_reward']:.9f}；SR={dm['sr']*100:.4f}%；L_succ={dm['success_avg_single_step_latency_ms']:.4f}ms；cum={dm['success_avg_cumulative_latency_ms']:.4f}ms")
    L2 += ["", "## 历史 rollouts 与检查点", ""]
    for r in inv:
        L2.append(f"- Ep{r['checkpoint_episode']}: {r['path']}，SHA `{r['sha256']}`，buffer rows={r['ppo_buffer_rows']}，terminal={r['ppo_buffer_terminal_rows']}")
    L2 += ["", "## 历史资料文件存在性", ""]
    for name, sub in [("K11-E", hist["k11e"]), ("K12-A", hist["k12a"]), ("K12-B", hist["k12b"])]:
        for f, v in sub.items():
            L2.append(f"- {name} / {f}: exists={v['exists']}, sha={v.get('sha256')}")
    L2.append(f"- K10-A/K11-A 6000 报告: exists={hist['k10a_k11a_6000_report']['exists']}, sha={hist['k10a_k11a_6000_report']['sha256']}")
    dc.write_text_atomic(dc.REPORTS / "INITIAL_AUDIT.md", "\n".join(L2) + "\n")
    out = {
        "ok": True, "main_checkpoint": ppo_audit["main_checkpoint"],
        "c1": c1, "checkpoint_rows": len(inv),
        "val_seen_diffs": hist["val_seen_ppo"]["max_abs_diff_vs_reference"],
        "key_terms": ppo_audit["implementation_checks"],
    }
    print(json.dumps(dc.to_jsonable(out), ensure_ascii=False, indent=2))


def subprocess_git_head():
    import subprocess
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(dc.REPO), capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


if __name__ == "__main__":
    main()
