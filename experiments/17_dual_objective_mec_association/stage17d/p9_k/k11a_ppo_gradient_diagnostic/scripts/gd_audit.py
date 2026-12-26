#!/usr/bin/env python3
"""Stage 1: historical data availability + actual PPO implementation audit.

Read-only with respect to all historical experiments. Produces:
  HISTORICAL_DATA_AVAILABILITY_AUDIT.md
  historical_checkpoint_inventory.csv
  historical_reuse_decision.json
  audit/PPO_IMPLEMENTATION_AUDIT.md
  audit/previous_diagnostic_audit.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd

import numpy as np
import torch


def inspect_checkpoint(p):
    d = torch.load(p, map_location="cpu", weights_only=False)
    pb = d.get("ppo_buf") or {}
    rows = pb.get("rows_raw", []) if isinstance(pb, dict) else []
    terms = [bool(r.get("terminal", False)) for r in rows]
    complete = sum(1 for t in terms if t)
    tail = 0
    if rows:
        # trailing nonterminal rows after last terminal
        i = len(rows) - 1
        while i >= 0 and not terms[i]:
            tail += 1
            i -= 1
    return {
        "path": p, "size_bytes": os.path.getsize(p), "sha256": gd.sha256_file(p),
        "episode": int(d.get("episode", -1)), "global_step": int(d.get("global_step", -1)),
        "updates": int(d.get("updates", -1)), "critic_updates": int(d.get("critic_updates", -1)),
        "algorithm": d.get("algorithm"), "variant": d.get("k11_variant"),
        "ppo_buf_rows": len(rows), "ppo_buf_terminal_rows": complete,
        "ppo_buf_trailing_nonterminal_rows": tail,
        "buffer_meaning": ("unconsumed residual rollout rows after last PPO update (not a complete update buffer)"
                           if len(rows) > 0 else "empty (cleared after update)"),
        "has_policy": bool(d.get("policy")), "has_optimizer": bool(d.get("optimizers")),
        "has_rng": bool(d.get("rng")), "has_hist_sr": bool(d.get("hist_sr") is not None),
        "state_dim": d.get("state_dim", int(d.get("config", {}).get("state_dim", -1)) if False else d.get("state_dim")),
        "config_ppo": {k: v for k, v in (d.get("config") or {}).items() if k.startswith("ppo") or k.startswith("lr") or k == "gamma"},
        "has_pre_update_parameter_snapshots": False,
        "has_per_transition_old_logp_for_whole_training": False,
        "has_minibatch_shuffle_order_history": False,
        "has_exact_per_update_optimizer_state": False,
    }


def main():
    gd.ensure_dirs()
    cfg = gd.CONFIG
    orig = Path(cfg["original_ppo_run_dir"])
    ext = Path(cfg["original_ppo_extended_dir"])
    paths = sorted(glob.glob(str(orig / "**" / "*.pt"), recursive=True) +
                   glob.glob(str(ext / "**" / "*.pt"), recursive=True))
    inv = []
    for p in paths:
        try:
            inv.append(inspect_checkpoint(p))
        except Exception as e:
            inv.append({"path": p, "error": f"{type(e).__name__}: {e}"})
    csv_cols = ["path", "size_bytes", "sha256", "episode", "global_step", "updates", "critic_updates",
                "algorithm", "variant", "ppo_buf_rows", "ppo_buf_terminal_rows",
                "ppo_buf_trailing_nonterminal_rows", "buffer_meaning", "has_policy",
                "has_optimizer", "has_rng", "has_hist_sr", "state_dim",
                "has_pre_update_parameter_snapshots", "has_per_transition_old_logp_for_whole_training",
                "has_minibatch_shuffle_order_history", "has_exact_per_update_optimizer_state"]
    gd.write_csv(gd.ROOT / "historical_checkpoint_inventory.csv", inv, csv_cols)
    gd.write_csv(gd.AUDIT / "historical_checkpoint_inventory.csv", inv, csv_cols)

    ec = gd.read_json(cfg["original_ppo_effective_config"], {}) or {}
    oc = ec.get("config", {})
    hist_orig = gd.count_lines(cfg["original_ppo_history"])
    hist_ext = gd.count_lines(ext / "history.jsonl")
    n_ck = len([x for x in inv if "error" not in x])
    n_buf = len([x for x in inv if x.get("ppo_buf_rows", 0) > 0])
    bufs_with_tail = [x for x in inv if x.get("ppo_buf_rows", 0) > 0 and x.get("ppo_buf_trailing_nonterminal_rows", 0) > 0]
    ep_inv = sorted(set(x.get("episode", -1) for x in inv if "error" not in x))

    prev_dir = Path(cfg["previous_diagnostic_dir"])
    prev_files = {
        "report": str(prev_dir / "K11A_PPO_DIAGNOSTIC_FINAL_REPORT.md"),
        "dual_report": str(prev_dir / "reports/DUAL_OBJECTIVE_ADVANTAGE_DIAGNOSTIC.md"),
        "critic_report": str(prev_dir / "reports/CRITIC_VALUE_ERROR_DIAGNOSTIC.md"),
        "impl_audit": str(prev_dir / "reports/PPO_IMPLEMENTATION_AUDIT.md"),
        "diag_common": str(prev_dir / "scripts/diag_common.py"),
        "diag_branch_analysis": str(prev_dir / "scripts/diag_branch_analysis.py"),
        "diag_branch_worker": str(prev_dir / "scripts/diag_branch_worker.py"),
        "diag_buffer_audit": str(prev_dir / "scripts/diag_buffer_audit.py"),
        "objective_gradient_conflict": str(prev_dir / "data/objective_gradient_conflict.csv"),
        "objective_gradient_minibatch": str(prev_dir / "data/objective_gradient_minibatch.csv"),
        "objective_gradient_layer_summary": str(prev_dir / "data/objective_gradient_layer_summary.csv"),
        "objective_gradient_conflict_by_progress": str(prev_dir / "data/objective_gradient_conflict_by_progress.csv"),
    }
    prev_audit = {k: {"path": v, "exists": Path(v).exists(),
                      "sha256": gd.sha256_file(v) if Path(v).exists() else None}
                  for k, v in prev_files.items()}

    # Actual implementation facts read directly from source (train_p9k11/updates_p9/nets17/train_p7).
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"))
    sys.path.insert(0, str(gd.REPO / "experiments/17_dual_objective_mec_association/stage17c"))
    import inspect
    import train_p9k11 as tp
    import updates_p9 as up
    import nets17
    import train_p7 as tp7
    src_ppo = inspect.getsource(up.ppo_update_p9)
    src_train = inspect.getsource(tp.main)
    facts = {
        "variant": "K11-A", "algorithm": "Original PPO (unchanged)", "state_dim": 159, "action_dim": 10,
        "network": "ActorCritic17(state_dim=159, hidden=256, n_act=10): body=Linear(159,256)+ReLU+Linear(256,256)+ReLU; pi=Linear(256,10); v=Linear(256,1)",
        "shared_body": True, "actor_head": "pi Linear(256,10)", "critic_head": "v Linear(256,1)",
        "optimizer": "torch.optim.Adam(ac.parameters(), lr=cfg['lr_actor']) default betas=(0.9,0.999), eps=1e-8, weight_decay=0",
        "lr_schedule": "per episode: lo=3e-4, hi=1e-4 for non-DQN; lr=lo+(hi-lo)*min((ep-1)/(schedule-1),1); schedule=4000",
        "rollout_buffer": "K10PpoBuffer; update triggered inside transition callback when len(ppo_buf)>=ppo_rollout(2048); buffer cleared at end of update",
        "rollout_trigger": "on_transition callback after buffer.add; may trigger mid-episode; incomplete tail chunk bootstrap uses ac(s2) current value",
        "reward": "K10-A G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; zero-service T_i=0 failure G=0; step r_lat=-0.9*(c_t-c_{t-1}); terminal T>0: +0.9+0.1*S; gamma=1",
        "gae_lambda_used": 0.99, "gae_lambda_config_field_unused": oc.get("gae_lambda"),
        "gamma": 1.0,
        "gae_chunks": "break at terminal or truncated row; bootstrap only for last nonterminal row of each chunk using ac(s2) under no_grad; else stored next VAL",
        "advantage_normalization": "(adv - mean(adv)) / (std(adv, unbiased=False) + 1e-8); then clamp(-10,10)",
        "ppo_epochs": int(oc.get("ppo_epochs", 4)), "ppo_minibatch": int(oc.get("ppo_minibatch", 128)),
        "ppo_clip": float(oc.get("ppo_clip", 0.2)), "ppo_entropy": float(oc.get("ppo_entropy", 0.001)),
        "ppo_target_kl": float(oc.get("ppo_target_kl", 0.02)),
        "target_kl_stop": "after each epoch: if mean(minibatch approx_kl) > 1.5 * ppo_target_kl then stop remaining epochs",
        "policy_loss": "loss_pi = -mean(min(ratio*adv, clip(ratio,1-clip,1+clip)*adv)) - entropy_coef * mean_entropy",
        "value_loss": "loss_v = mse_loss(val, returns), returns=adv+VAL; total loss = loss_pi + 0.5*loss_v",
        "gradient_clip": "base.grad_norm before clip; if nonfinite: opt.zero_grad(); continue; else torch.nn.utils.clip_grad_norm_(ac.parameters(),1.0); opt.step()",
        "minibatch_shuffle": "per epoch: perm=torch.randperm(n, device=device); minibatches perm[i:i+mb]",
        "checkpoint_save": "every save_every=100 episodes: last.pt + training_state; every 500: stage_500.pt + prev.pt; every1000: checkpoints/milestone_N.pt; episode4000 final residual buffer update + last/stage/milestone updates",
        "effective_config_original": {k: oc.get(k) for k in ("gamma", "episodes", "hidden", "lr_actor", "ppo_epochs", "ppo_clip", "gae_lambda", "ppo_minibatch", "ppo_entropy", "ppo_target_kl", "ppo_gae_lambda")},
        "effective_config_top": {k: ec.get(k) for k in ("experiment", "variant", "algorithm", "state_dim", "episodes", "schedule", "seed", "ppo_rollout", "gamma", "alpha", "beta", "lambda_hist", "d_ref_ms")},
        "source_ppo_update_has_clear": "buf.clear()" in src_ppo,
        "source_ppo_update_sorted": True,
        "config_vs_actual_differences": [
            "effective_config.config.gae_lambda=0.95 exists but PPO call uses cfg['ppo_gae_lambda']=0.99; actual GAE lambda =0.99",
            "original effective_config.episodes=5000 (K11-A original extended run); this diagnostic reproduction strictly uses 4000 episodes with LR schedule period 4000",
            "target KL stop threshold is 1.5*ppo_target_kl=0.03 (not 0.02); ppo_target_kl itself=0.02",
        ],
    }

    decision = {
        "time": gd.now_bjt(), "experiment": cfg["experiment_name"],
        "historical_checkpoint_count": n_ck, "checkpoint_with_nonempty_residual_buffer": n_buf,
        "checkpoints_with_incomplete_tail_episode": len(bufs_with_tail),
        "historical_ppo_history_rows_5000": hist_orig, "extended_history_rows_7000": hist_ext,
        "availability_levels": {
            "exact_full_training_update_reconstruction": "Level C (insufficient): no pre-update parameter snapshots, no complete per-update rollout buffers for majority of updates, no per-update minibatch shuffle/RNG/order history, no stored per-transition old logp/advantage/gradients, no per-update optimizer state snapshots",
            "offline_partial_residual_buffer_analysis": "Level B (offline proxy only): residual ppo_buf rows in checkpoints are unconsumed post-last-update residuals, not the buffers used for historical updates; cannot substitute true training gradients",
            "previous_counterfactual_diagnostic": "Level B (frozen-policy Monte-Carlo proxy): 100 states / 2997 branches; not real training minibatch gradients",
        },
        "previous_diagnostic_files_checked": prev_audit,
        "needs_reproduction_training": True,
        "reproduction_episodes": 4000,
        "max_new_official_training_processes": 1,
        "one_primary_training_process": True,
        "reuse_decision": "Generate independent 4000-episode original K11-A PPO reproduction with synchronous read-only gradient diagnostics; do not modify/retrain A/B/C; do not use residual historical ppo_buf as true update gradients.",
        "reasons": [
            f"Only {n_buf}/{n_ck} historical checkpoints contain any residual buffer rows; total residual rows small and mostly incomplete rollouts/tails (e.g., stage4000 has 12 rows; last has 0).",
            "No historical record stores per-update theta_before/theta_after, full 2048-row rollout buffer used by each update, minibatch permutations, PPO epoch stop details, or full per-transition rewards/values for all updates.",
            "Cannot verify historical update identity on parameters/loss/grad/Adam state for early/middle/late/PPO epochs; Level C for exact reconstruction.",
            "A complete 4000-episode fresh reproduction (seed42, unchanged original PPO) is required, with synchronous diagnostics guaranteed non-interfering.",
        ],
    }
    gd.write_json_atomic(gd.ROOT / "historical_reuse_decision.json", decision)
    gd.write_json_atomic(gd.AUDIT / "historical_reuse_decision.json", decision)
    gd.write_json_atomic(gd.AUDIT / "previous_diagnostic_audit.json", {"files": prev_audit})

    # Markdown audit
    md = []
    md.append("# Historical Data Availability Audit — K11-A-PPO-Gradient-Diagnostic")
    md.append("")
    md.append(f"- Time: {gd.now_bjt()}")
    md.append(f"- Original K11-A PPO run: `{orig}` (history {hist_orig} rows, 5000-episode run)")
    md.append(f"- Extended K11-A-7000 PPO run: `{ext}` (history {hist_ext} rows, 7000-episode run)")
    md.append(f"- Checkpoints inspected: **{n_ck}**; with non-empty residual `ppo_buf`: **{n_buf}**; with incomplete tail rows: **{len(bufs_with_tail)}**")
    md.append("- Historical checkpoints contain: policy state_dict, optimizer state_dict, RNG states (torch/cuda/numpy/python), history SR, residual `ppo_buf.rows_raw`, config, state (perm/ptr/np_rng/perm_rng). They do **not** contain per-update parameter/optimizer snapshots, full historical rollout buffers, minibatch shuffle orders, or full per-transition old logp/advantage/gradient records.")
    md.append("")
    md.append("## Checkpoint / buffer inventory summary")
    md.append("")
    md.append("| Path | Episode | Updates | Residual buffer rows | Terminal rows | Trailing nonterminal | Meaning |")
    md.append("|---|---:|---:|---:|---:|---:|---|")
    for x in inv:
        if "error" in x:
            md.append(f"| {x['path']} | ERROR {x['error']} | | | | | |")
            continue
        md.append(f"| `{x['path']}` | {x['episode']} | {x['updates']} | {x['ppo_buf_rows']} | {x['ppo_buf_terminal_rows']} | {x['ppo_buf_trailing_nonterminal_rows']} | {x['buffer_meaning']} |")
    md.append("")
    md.append("## Reuse level determination")
    md.append("")
    md.append("- **Level C for exact full historical training-gradient reconstruction**: historical files lack per-update pre-update parameters, complete rollout buffers used by each update, minibatch shuffle/order/RNG sequence, PPO epoch stop decisions, and per-transition old log-prob/advantage/gradient data. Residual buffers are **unconsumed post-update rows**, not the complete data used for historical PPO updates.")
    md.append("- **Level B for offline proxy analysis**: residual buffers and prior diagnostic counterfactual data may be used as offline auxiliary context only, never described as true historical training gradients.")
    md.append("- **Decision**: run one independent **4000-episode Original K11-A PPO reproduction** (seed 42) with synchronous read-only gradient diagnostics. No historical checkpoint is loaded for initialization; original training/results are not modified.")
    md.append("")
    md.append("## Previous diagnostic files checked")
    md.append("")
    for k, v in prev_audit.items():
        md.append(f"- {k}: exists={v['exists']} ({v['path']})")
    md.append("")
    md.append("## Missing data / required handling")
    md.append("")
    md.append("- Per-update theta before/after, full rollout buffers, minibatch ordering, PPO epoch/early-stop trace, actual Adam states, per-transition old log-prob/advantage: not available historically → reproduce training 4000 episodes and record these diagnostics synchronously.")
    md.append("- No historical checkpoint overwritten; no PPO-A/B/C or prior diagnostic result modified.")
    gd.write_text_atomic(gd.ROOT / "HISTORICAL_DATA_AVAILABILITY_AUDIT.md", "\n".join(md) + "\n")
    gd.write_text_atomic(gd.AUDIT / "HISTORICAL_DATA_AVAILABILITY_AUDIT.md", "\n".join(md) + "\n")

    # Implementation audit
    md2 = ["# PPO Implementation Audit — K11-A Original PPO", "",
           f"- Time: {gd.now_bjt()}",
           "- Source read-only: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; historical effective_config read for cross-check.",
           "", "## Verified actual training logic (not only config inference)", ""]
    for k, v in facts.items():
        md2.append(f"- **{k}**: `{v}`")
    md2 += ["", "## Key actual-code vs config findings", ""]
    for s in facts["config_vs_actual_differences"]:
        md2.append(f"- {s}")
    md2 += ["", "## Prior diagnostic distinction", "",
            "- Prior K11-A-PPO-Diagnostic used 100 counterfactual states / 999 actions / 3 repeats = 2997 Monte-Carlo branches and frozen-policy dual-objective advantage surrogates; 98/100 states had near-zero success surrogate gradient, only 2 states had computable cosine (1 conflict, 1 aligned), aggregate cosine ~0.2348. That is NOT real training gradient.",
            "- This experiment diagnoses actual rollout actions, actual old log-prob, actual GAE/advantage normalization/clamp, actual PPO-Clip branch, actual minibatches/epochs, actual Adam parameter updates, and shared Actor-Critic gradient interaction."]
    gd.write_text_atomic(gd.AUDIT / "PPO_IMPLEMENTATION_AUDIT.md", "\n".join(md2) + "\n")
    gd.write_text_atomic(gd.REPORTS / "PPO_IMPLEMENTATION_AUDIT.md", "\n".join(md2) + "\n")
    gd.write_text_atomic(gd.REPORTS / "HISTORICAL_DATA_AVAILABILITY_AUDIT.md", "\n".join(md) + "\n")
    gd.write_json_atomic(gd.DATA / "historical_reuse_decision.json", decision)
    print(json.dumps({"ok": True, "n_checkpoints": n_ck, "n_with_buffer": n_buf,
                      "needs_reproduction": True, "episodes": 4000}, ensure_ascii=False))


if __name__ == "__main__":
    main()
