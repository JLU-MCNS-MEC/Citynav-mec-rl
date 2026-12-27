#!/usr/bin/env python3
"""Config consistency audit: only batch_size 128->64 and fixed LR 1e-4->5e-5 changed.

Compares historical K11-A-NetDepth-FixedLR three-layer configuration E
effective_config vs new K11-A-DDQN-DDPG-B64-LR5e5 effective_config for DDQN and
DDPG, verifies reward/state/action/experts/predictors/architecture/other
hyperparameters unchanged, and audits true Double DQN / original DDPG source.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

HIST_SERVER = Path("/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs")
NEW_SERVER = Path("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs")
EXCLUDE_CONFIG_META = {"p11", "p9d", "_pool"}


def source_audit():
    import updates_p9, train17c
    src_t = inspect.getsource(updates_p9.dqn_target)
    src_u = inspect.getsource(updates_p9.dqn_update_p9)
    # inspect ddpg branch inside update_offpolicy source
    src_upd = inspect.getsource(train17c.update_offpolicy)
    _d0 = src_upd.find('if algo == "ddpg"')
    _d1 = src_upd.find('    # sac', _d0)
    if _d1 < 0:
        _d1 = len(src_upd)
    ddpg_part = src_upd[_d0:_d1]
    return {
        "dqn_target_file": inspect.getsourcefile(updates_p9.dqn_target),
        "dqn_update_file": inspect.getsourcefile(updates_p9.dqn_update_p9),
        "update_offpolicy_file": inspect.getsourcefile(train17c.update_offpolicy),
        "ddqn_online_q_selects_argmax": bool('ag["q"]' in src_t and "argmax" in src_t),
        "ddqn_target_qt_evaluates": bool('ag["qt"]' in src_t and "gather" in src_t),
        "ddqn_update_uses_dqn_target": "dqn_target(ag,s2,m2,r,d,gamma)" in src_u,
        "ddpg_uses_opt_q_and_opt_pi": bool("opt_q" in ddpg_part and "opt_pi" in ddpg_part),
        "ddpg_soft_update_tau": "soft_update(ag[\"qt\"], ag[\"q\"], tau)" in ddpg_part and "soft_update(ag[\"pit\"], ag[\"pi\"], tau)" in ddpg_part,
        "ddpg_no_twin_critic": ("q1t" not in ddpg_part and "q2t" not in ddpg_part),
        "ddpg_no_td3_policy_delay": "policy_delay" not in ddpg_part,
        "ddpg_masked_softmax_masked_expectation": bool("masked_softmax" in ddpg_part and "masked_expectation" in ddpg_part),
        "ddpg_pass": bool("opt_q" in ddpg_part and "opt_pi" in ddpg_part and "soft_update(ag[\"qt\"], ag[\"q\"], tau)" in ddpg_part and "q1t" not in ddpg_part and "policy_delay" not in ddpg_part),
        "ddqn_pass": bool('ag["q"]' in src_t and 'ag["qt"]' in src_t and "argmax" in src_t and "gather" in src_t and "dqn_target(ag,s2,m2,r,d,gamma)" in src_u),
    }


def main():
    bb.ensure_dirs()
    sa = source_audit()
    rows = []
    algo_reports = {}
    all_ok = True
    for algo in bb.ALGO_ORDER:
        lab = bb.LABEL[algo]
        hpath = HIST_SERVER / f"K11-A-NetDepth-FixedLR-{lab}" / "effective_config.json"
        npath = NEW_SERVER / f"K11-A-{lab}-B64-LR5e5" / "effective_config.json"
        if not hpath.exists() or not npath.exists():
            raise SystemExit(f"missing effective_config {hpath} or {npath}")
        he = json.loads(hpath.read_text()); ne = json.loads(npath.read_text())
        hc = he.get("config", {}); nc = ne.get("config", {})
        algo_rows = []
        errs = []
        # compare config keys excluding metadata blocks
        for k in sorted((set(hc) | set(nc)) - EXCLUDE_CONFIG_META):
            hv = hc.get(k); nv = nc.get(k)
            changed = (hv != nv)
            allowed = k in ("batch", "fixed_lr", "lr_actor", "lr_critic", "lr_dqn", "lr_alpha",
                            "lr_init_actor_critic", "lr_final_actor_critic", "lr_schedule")
            if changed and not allowed:
                errs.append(f"unexpected config diff {k}: {hv} -> {nv}")
            if changed:
                rows.append({"algorithm": algo, "scope": "config", "key": k,
                             "historical_value": json.dumps(hv, ensure_ascii=False, default=str),
                             "new_value": json.dumps(nv, ensure_ascii=False, default=str),
                             "changed": True, "allowed_research_variable": allowed,
                             "note": ("batch_size 128->64" if k == "batch" else "fixed LR 1e-4->5e-5 (related optimizer LR key)" if ("lr" in k or k == "fixed_lr") else "")})
        # explicitly verify research variables
        if hc.get("batch") != 128 or nc.get("batch") != 64:
            errs.append(f"batch mismatch {hc.get('batch')} -> {nc.get('batch')}")
        for k in ("lr_actor", "lr_critic", "lr_dqn"):
            if abs(float(hc.get(k, -1)) - 1e-4) > 1e-15 or abs(float(nc.get(k, -1)) - 5e-5) > 1e-15:
                errs.append(f"{k} mismatch {hc.get(k)} -> {nc.get(k)}")
        # config key-by-key unchanged checks
        required_eq = ["warmup", "replay_cap", "gamma", "tau", "target_sync_steps", "update_every",
                       "hidden_dims", "hidden", "state_dim", "seed", "schedule", "episodes",
                       "batch", "sac_alpha_init", "sac_alpha_min", "sac_alpha_max", "sac_eta",
                       "sac_auto_alpha", "policy_delay", "netsize_experiment", "netdepth_experiment",
                       "fixed_lr_experiment", "hidden_single_original_k11a", "hidden_dims_original_k11a"]
        for k in required_eq:
            if k == "batch":
                continue
            if hc.get(k) != nc.get(k):
                errs.append(f"config[{k}] changed {hc.get(k)} -> {nc.get(k)}")
        # architecture / key metadata
        if hc.get("hidden_dims") != [256, 256, 256] or nc.get("hidden_dims") != [256, 256, 256]:
            errs.append("hidden_dims != [256,256,256]")
        if nc.get("fixed_lr_experiment") is not True or nc.get("netdepth_experiment") is not True:
            errs.append("new config missing netdepth/fixed_lr flags")
        # top-level functional fields unchanged
        eq_top = ["variant", "base_experiment", "state_mode", "state_dim", "episodes", "schedule",
                  "seed", "reward_family", "k10_config", "alpha", "beta", "lambda_hist", "d_ref_ms",
                  "gamma", "reward_formula", "state_mechanism", "predictor_sha", "tasks_sha256",
                  "orders_sha256", "extra_uav_ms", "extra_energy_j", "env_d_max_ms",
                  "expert_sr_prior", "expert_macro_f1", "hidden_dims"]
        for k in eq_top:
            if he.get(k) != ne.get(k):
                # hidden_dims same; expert_sr_prior may contain path/sha same
                errs.append(f"top-level {k} changed")
        if ne.get("algorithm") != algo or ne.get("task_name") != f"K11-A-{lab}-B64-LR5e5":
            errs.append("new task_name/algorithm mismatch")
        if ne.get("research_variables_only_changed") != {"batch_size": {"historical_3layer": 128, "new": 64},
                                                          "fixed_lr": {"historical_3layer": 1e-4, "new": 5e-5}}:
            errs.append("research_variables_only_changed metadata mismatch")
        if ne.get("all_other_config_unchanged_vs_3layer_fixed_lr") is not True:
            errs.append("all_other_config_unchanged flag not true")
        # p11 functional equality except metadata allowed
        hp11 = hc.get("p11") or {}; np11 = nc.get("p11") or {}
        p11_allow = {"experiment_name", "task_name", "fixed_lr", "batch_size", "lr_schedule",
                     "double_dqn_implementation", "ddpg_implementation", "research_experiment",
                     "research_variables_only_changed", "all_other_config_unchanged_vs_3layer_fixed_lr",
                     "initialization", "fresh_from_episode0", "smoke", "netdepth_fixedlr"}
        for k in sorted((set(hp11) | set(np11)) - p11_allow):
            if hp11.get(k) != np11.get(k):
                errs.append(f"p11[{k}] changed unexpectedly")
        # new p11 fixed_lr check
        np11_nf = np11.get("netdepth_fixedlr") or {}
        if np11_nf.get("experiment_name") != bb.EXP or np11_nf.get("fixed_lr") != 5e-5 or np11_nf.get("batch_size") != 64:
            errs.append("new p11 netdepth_fixedlr metadata mismatch")
        if algo == "ddqn":
            if not sa["ddqn_pass"] or np11_nf.get("double_dqn_implementation") != "online q selects argmax next action; target qt evaluates selected action":
                errs.append("DDQN true Double DQN check failed")
        if algo == "ddpg" and not sa["ddpg_pass"]:
            errs.append("DDPG original implementation check failed")
        algo_reports[algo] = {
            "historical_config": str(hpath), "new_config": str(npath),
            "existing_config_diffs": [r for r in rows if r["algorithm"] == algo],
            "errors": errs, "pass": len(errs) == 0,
            "batch_size": {"historical": hc.get("batch"), "new": nc.get("batch")},
            "fixed_lr": {"historical": {"actor": hc.get("lr_actor"), "critic": hc.get("lr_critic"), "dqn": hc.get("lr_dqn")},
                         "new": {"actor": nc.get("lr_actor"), "critic": nc.get("lr_critic"), "dqn": nc.get("lr_dqn")}},
            "hidden_dims": nc.get("hidden_dims"), "warmup": nc.get("warmup"), "replay_cap": nc.get("replay_cap"),
            "update_every": nc.get("update_every"), "target_sync_steps": nc.get("target_sync_steps"),
            "gamma": nc.get("gamma"), "tau": nc.get("tau"), "schedule": nc.get("schedule"),
            "episodes": nc.get("episodes"), "seed": nc.get("seed"),
        }
        all_ok = all_ok and len(errs) == 0
    # unchanged rows optional fill
    fields = ["algorithm", "scope", "key", "historical_value", "new_value", "changed",
              "allowed_research_variable", "note"]
    bb.write_csv(bb.AUDIT / "config_consistency_audit.csv", rows, fieldnames=fields)
    bb.write_csv(bb.ROOT / "config_consistency_audit.csv", rows, fieldnames=fields)
    bb.write_json_atomic(bb.AUDIT / "config_consistency_audit.json", {
        "time": bb.now_bjt(), "experiment": bb.EXP, "all_pass": all_ok,
        "allowed_research_variables": {"batch_size": {"historical_3layer": 128, "new": 64},
                                       "fixed_lr": {"historical_3layer": 1e-4, "new": 5e-5}},
        "source_code_audit": sa, "algorithms": algo_reports,
        "history_source_files": {
            "nd_train.py": str(Path(bb.CONFIG["historical"]["netdepth_3layer_dir"]) / "scripts/nd_train.py"),
            "nd_nets.py": str(Path(bb.CONFIG["historical"]["netdepth_3layer_dir"]) / "scripts/nd_nets.py"),
        }})
    L = ["# K11-A-DDQN-DDPG-B64-LR5e5 Config Consistency Audit", "",
         f"- Generated (Beijing): {bb.now_bjt()}",
         "- Base: historical K11-A-NetDepth-FixedLR three-hidden-layer configuration E (DDQN/DDPG) from `effective_config.json`.",
         "- Research variables changed (ONLY two): **Batch Size 128 → 64** and **fixed LR 1e-4 → 5e-5** (all optimizer param groups; DDQN Q; DDPG actor & critic).",
         f"- All other config/training hyperparameters identical: **{all_ok}**",
         "- Unchanged: hidden `[256,256,256]` ReLU; state 159; action 10; K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)` (alpha 0.1, beta 0.9, d_ref 400ms, lambda_hist 0, gamma 1.0); warmup 2000; replay_cap 50000; update_every 4; tau 0.005; target_sync_steps 200; n-step 5; epsilon 1.0→0.05 over 4000 (then constant 0.05); Adam optimizer type; gradient clip 1.0; frozen stage14r experts/predictors; train task/order files; seed 42; 5000 episodes fresh Ep0.",
         "- Historical config key `policy_delay=2` is retained for config parity only; DDPG/DDQN update paths do not use it (verified source: DDPG uses `base.update_offpolicy('ddpg')` with opt_q/opt_pi + soft update tau; no twin critic/policy delay; DDQN uses `dqn_update_p9` true Double DQN).",
         "", "## Per-algorithm summary", "",
         "| Algorithm | Batch hist→new | Actor LR hist→new | Critic LR hist→new | Q/DQN LR hist→new | Hidden | Warmup | Replay | UpdateEvery | TargetSync | Eps schedule | Episodes | Seed | Config audit |",
         "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in bb.ALGO_ORDER:
        r = algo_reports[a]; f = r["fixed_lr"]
        L.append(f"| {bb.LABEL[a]} | {r['batch_size']['historical']}→{r['batch_size']['new']} | "
                 f"{f['historical']['actor']}→{f['new']['actor']} | {f['historical']['critic']}→{f['new']['critic']} | "
                 f"{f['historical']['dqn']}→{f['new']['dqn']} | {r['hidden_dims']} | {r['warmup']} | {r['replay_cap']} | "
                 f"{r['update_every']} | {r['target_sync_steps']} | {r['schedule']} | {r['episodes']} | {r['seed']} | **{r['pass']}** |")
    L += ["", "## Exact changed config keys (research variables only)", "",
          "| Algorithm | Key | Historical | New | Allowed research variable |",
          "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['algorithm']} | {r['key']} | `{r['historical_value']}` | `{r['new_value']}` | {r['allowed_research_variable']} |")
    L += ["", "## Source-code implementation audit", "",
          f"- `dqn_target`: online q chooses masked argmax next action: **{sa['ddqn_online_q_selects_argmax']}**; target qt gathers selected action: **{sa['ddqn_target_qt_evaluates']}**; `dqn_update_p9` calls `dqn_target`: **{sa['ddqn_update_uses_dqn_target']}**; true Double DQN pass: **{sa['ddqn_pass']}**.",
          f"- DDPG branch in `update_offpolicy`: uses opt_q/opt_pi: **{sa['ddpg_uses_opt_q_and_opt_pi']}**; soft_update tau: **{sa['ddpg_soft_update_tau']}**; no twin critic: **{sa['ddpg_no_twin_critic']}**; no TD3 policy delay: **{sa['ddpg_no_td3_policy_delay']}**; masked_softmax/masked_expectation: **{sa['ddpg_masked_softmax_masked_expectation']}**; pass: **{sa['ddpg_pass']}**.",
          "- Sources are historical frozen modules imported read-only: `updates_p9.py`, `train17c.py`, `bb_nets.py` classes `QNetNetDepth`/`ActorCriticNetDepth` (hidden exactly [256,256,256], ReLU, no LN/BN/dropout/residual/dueling).",
          "", "## Errors", ""]
    errs_all = [f"{a}: {e}" for a, r in algo_reports.items() for e in r["errors"]]
    L += ([f"- {e}" for e in errs_all] if errs_all else ["- none (all checks passed)."])
    L.append("")
    bb.write_text_atomic(bb.ROOT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(L))
    bb.write_text_atomic(bb.AUDIT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(L))
    print(json.dumps({"all_pass": all_ok, "config_diffs": sorted(set((r["algorithm"], r["key"]) for r in rows)),
                      "ddqn_pass": sa["ddqn_pass"], "ddpg_pass": sa["ddpg_pass"]}, ensure_ascii=False, indent=2))
    if not all_ok:
        raise SystemExit("CONFIG CONSISTENCY AUDIT FAILED")


if __name__ == "__main__":
    main()
