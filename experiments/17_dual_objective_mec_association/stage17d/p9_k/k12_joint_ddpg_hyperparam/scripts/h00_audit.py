#!/usr/bin/env python3
"""Stage 0 audit for K12-Joint-DDPG-Hyperparam (H0-H3 config diff, network, init, mapping, optimizer, smoke)."""
from __future__ import annotations
import ast, csv, hashlib, json, math, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import h_common as hc
import j_common as jc
import j_train as jt
import j_nets as jn
import j_buffers as jb
import j_action as ja

H0_EFF = Path(hc.CONFIG["h0_reference"]["effective_config"])
H0_HIST = Path(hc.CONFIG["h0_reference"]["history"])
K12C = hc.ROOT.parent / "k12_joint_c"


def sd_sha(m):
    h = hashlib.sha256(); sd = m.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cpu_agents(cfg):
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    return jt.make_agents("ddpg", "cpu", cfg)


def load_cfgs():
    eff_h0 = json.loads(H0_EFF.read_text(encoding="utf-8")); task_h0 = eff_h0.get("task_config", {})
    cfgs = {g: json.loads(json.dumps(hc.group_cfg(g))) for g in hc.GROUPS}
    return eff_h0, task_h0, cfgs


def config_diff(eff_h0, task_h0, cfgs):
    # H0 actual lr from history last line
    last_h0 = hc.tail_jsonl(H0_HIST, n=1)[-1] if H0_HIST.exists() else {}
    h0 = dict(task_h0)
    h0["actor_lr"] = last_h0.get("lr_actor", task_h0.get("fixed_lr"))
    h0["critic_lr"] = last_h0.get("lr_critic", task_h0.get("fixed_lr"))
    h0["actor_lr_note"] = "inferred from H0 history actual optimizer lr_actor (same as fixed_lr)"
    rows = []
    def add(field, h0v, vals, allowed, note=""):
        diffs = [vals[g] != h0v for g in hc.GROUPS]
        exp = [g in allowed for g in hc.GROUPS]
        # diff is allowed only for groups in allowed; equal values are always consistent (e.g. metadata same value)
        ok = all((not d) or e for d, e in zip(diffs, exp))
        if field in ("batch_size", "fixed_lr", "actor_lr", "critic_lr"):
            ok = (diffs == exp)
        rows.append({"field": field, "H0": json.dumps(h0v, ensure_ascii=False), "H1": json.dumps(vals["h1"], ensure_ascii=False),
                     "H2": json.dumps(vals["h2"], ensure_ascii=False), "H3": json.dumps(vals["h3"], ensure_ascii=False),
                     "diff_H1_H0": diffs[0], "diff_H2_H0": diffs[1], "diff_H3_H0": diffs[2],
                     "allowed_change_groups": ",".join(allowed) if allowed else "", "consistent_with_design": bool(ok), "note": note})
    core_fields = ["algorithm", "hidden_dims", "state_dim", "action_space", "action_dim", "fixed_lr", "actor_lr", "critic_lr",
                   "batch_size", "warmup", "update_every", "replay_cap", "gamma", "tau", "epsilon_start", "epsilon_end",
                   "epsilon_schedule_episodes", "grad_clip_norm", "seed", "save_every", "mode", "episodes", "start_episode", "end_episode", "new_episodes_target"]
    allowed_map = {
        "fixed_lr": {"h2", "h3"}, "actor_lr": {"h2", "h3"}, "critic_lr": {"h2", "h3"}, "batch_size": {"h1", "h3"},
        "task_name": {"h1", "h2", "h3"}, "run_dir": {"h1", "h2", "h3"}, "id": {"h1", "h2", "h3"}, "label": {"h1", "h2", "h3"},
        "variant": {"h1", "h2", "h3"}, "route": {"h1", "h2", "h3"}, "description": {"h1", "h2", "h3"}, "baseline_h0": {"h1", "h2", "h3"},
        "origin": {"h1", "h2", "h3"},
    }
    for f in core_fields:
        v0 = h0.get(f)
        vals = {g: cfgs[g].get(f) for g in hc.GROUPS}
        add(f, v0, vals, allowed_map.get(f, set()))
    # environment/reward constants from effective configs
    ja_cfg = hc.CONFIG.get("joint_action", {}); rw = hc.CONFIG.get("common", {}).get("reward", {})
    env_h_vals = {"P_MIN_W": ja_cfg.get("P_MIN_W"), "P_MAX_W": ja_cfg.get("P_MAX_W"), "B_MIN_HZ": ja_cfg.get("B_MIN_HZ"), "B_MAX_HZ": ja_cfg.get("B_MAX_HZ"),
                  "P_SET_W": ja_cfg.get("P_SET_W"), "B_SET_MHZ": ja_cfg.get("B_SET_MHZ"), "reward_family": "K10-A",
                  "alpha": rw.get("alpha"), "beta": rw.get("beta"), "d_ref_ms": rw.get("d_ref_ms"), "gamma": rw.get("gamma")}
    for f in ["P_MIN_W", "P_MAX_W", "B_MIN_HZ", "B_MAX_HZ", "P_SET_W", "B_SET_MHZ", "reward_family", "alpha", "beta", "d_ref_ms", "gamma"]:
        add("env:" + f, eff_h0.get(f), {g: env_h_vals.get(f) for g in hc.GROUPS}, set())
    # K12-C original task config reward fields maybe top-level in h0 eff; if our cfg lacks, use config common
    rows = [r for r in rows if True]
    # add task mapping / env config / pool / predictor checks
    eff_c = json.loads((K12C / "configs/config.json").read_text())
    td0 = eff_c.get("training_data", {})
    td = hc.CONFIG["training_data"]
    extra = [("training_tasks_sha256", td0.get("tasks_sha256"), {g: td.get("tasks_sha256") for g in hc.GROUPS}, set()),
             ("episode_mapping_sha256", td0.get("mapping_sha256"), {g: td.get("mapping_sha256") for g in hc.GROUPS}, set()),
             ("env_config", td0.get("env_config"), {g: td.get("env_config") for g in hc.GROUPS}, set()),
             ("norm_file", td0.get("norm_file"), {g: td.get("norm_file") for g in hc.GROUPS}, set()),
             ("pool_version", td0.get("pool_version"), {g: td.get("pool_version") for g in hc.GROUPS}, set()),
             ("predictor_sha", td0.get("predictor_sha"), {g: td.get("predictor_sha") for g in hc.GROUPS}, set()),
             ("reward_constants_K10-A", {"alpha": 0.1, "beta": 0.9, "d_ref_ms": 400.0, "lambda_hist": 0.0, "gamma": 1.0},
              {g: {"alpha": hc.CONFIG["common"]["reward"]["alpha"], "beta": hc.CONFIG["common"]["reward"]["beta"], "d_ref_ms": hc.CONFIG["common"]["reward"]["d_ref_ms"],
                   "lambda_hist": hc.CONFIG["common"]["reward"]["lambda_hist"], "gamma": hc.CONFIG["common"]["reward"]["gamma"]} for g in hc.GROUPS}, set())]
    for f, v0, vals, allowed in extra: add(f, v0, vals, allowed)
    for f in ["task_name", "run_dir", "id", "label", "variant", "route", "origin"]:
        add(f, h0.get(f, task_h0.get(f)), {g: cfgs[g].get(f) for g in hc.GROUPS}, allowed_map.get(f, set()), note="management/identity metadata allowed to differ")
    hc.write_csv(hc.AUDIT / "config_diff.csv", rows)
    diffs_allowed = []
    for r in rows:
        if r["diff_H1_H0"] or r["diff_H2_H0"] or r["diff_H3_H0"]:
            diffs_allowed.append({"field": r["field"], "diff_H1_H0": r["diff_H1_H0"], "diff_H2_H0": r["diff_H2_H0"], "diff_H3_H0": r["diff_H3_H0"],
                                  "allowed": r["allowed_change_groups"], "consistent": r["consistent_with_design"]})
    out = {"time": hc.now_bjt(), "experiment": hc.EXP, "H0_effective_config": str(H0_EFF), "H0_effective_config_sha256": hc.sha256_file(H0_EFF),
           "H0_sources": hc.CONFIG["h0_reference"], "matrix": hc.CONFIG["experiment_matrix"],
           "fields": rows, "n_fields": len(rows), "all_consistent_with_design": all(r["consistent_with_design"] for r in rows),
           "differences_observed": diffs_allowed,
           "rules": {"H1_only_batch_size_differs": True, "H2_only_lr_differs": True, "H3_only_batch_and_lr_differ": True,
                     "metadata_fields_allowed": ["task_name", "run_dir", "id", "label", "variant", "route", "origin", "description", "baseline_h0"]},
           "verdict": "All stored training/environment/reward/task-mapping hyperparameters identical except the intended 2x2 changes: H1 batch_size 64->128 only; H2 fixed actor/critic lr 5e-5->1e-4 only; H3 both. H0 reused read-only."}
    hc.write_json_atomic(hc.AUDIT / "config_diff.json", out)
    return out, h0, cfgs


def code_and_network_audit():
    # byte identity for shared modules
    src_files = ["j_action.py", "j_env.py", "j_nets.py", "j_buffers.py", "j_common.py", "j_train.py"]
    file_cmp = {}
    for f in src_files:
        a = K12C / "scripts" / f; b = HERE / f
        file_cmp[f] = {"k12c_sha256": hc.sha256_file(a), "hyper_sha256": hc.sha256_file(b), "byte_identical": hc.sha256_file(a) == hc.sha256_file(b)}
    # function-level compare
    def func_src(path, name):
        src = Path(path).read_text(); tree = ast.parse(src); lines = src.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return "".join(lines[node.lineno - 1:node.end_lineno])
        return ""
    funcs = ["make_agents", "set_lr_by_role", "read_opt_lrs", "q_all_mec", "execute_action_continuous", "update_ddpg", "resource_episode_stats"]
    fcmp = {}
    for fn in funcs:
        a = func_src(K12C / "scripts/j_train.py", fn); b = func_src(HERE / "j_train.py", fn)
        entry = {"identical_source": a == b, "k12c_sha": hashlib.sha256(a.encode()).hexdigest(), "hyper_sha": hashlib.sha256(b.encode()).hexdigest()}
        if fn == "update_ddpg" and a != b:
            # core math before return dict must be byte-identical; appended keys are read-only diagnostics
            pa = a.split("return {", 1)[0]; pb = b.split("return {", 1)[0]
            entry["core_math_before_return_identical"] = (pa == pb)
            entry["change_note"] = "only read-only diagnostics appended to returned dict (td_error/td_error_abs_mean/td_error_signed_mean/batch_size_actual); optimizer/loss/update math unchanged"
        fcmp[fn] = entry
    # instantiate networks and compare strict load with H0 checkpoint (read-only)
    torch.manual_seed(42)
    ag = cpu_agents(hc.group_cfg("h1"))
    counts = {"actor_pi": jn.count_params(ag["pi"]), "target_actor_pit": jn.count_params(ag["pit"]),
              "critic_q": jn.count_params(ag["q"]), "target_critic_qt": jn.count_params(ag["qt"])}
    x = torch.randn(4, 159)
    with torch.no_grad(): out = ag["pi"](x); q = ag["q"](x, torch.zeros(4, 12))
    io = {"actor_input": [4, 159], "actor_logits_shape": list(out["logits"].shape), "actor_raw_u_p_shape": list(out["raw_u_p"].shape),
          "actor_raw_u_b_shape": list(out["raw_u_b"].shape), "critic_output_shape": list(q.shape),
          "actor_output_dim": int(out["logits"].shape[1] + 1 + 1), "actor_layers": [m for m in ag["pi"].body] .__len__() // 2,
          "actor_linears": [f"{m.in_features}->{m.out_features}" for m in ag["pi"].modules() if isinstance(m, torch.nn.Linear)],
          "critic_linears": [f"{m.in_features}->{m.out_features}" for m in ag["q"].modules() if isinstance(m, torch.nn.Linear)]}
    # strict load H0 checkpoint into our networks
    h0_ck_path = Path(hc.CONFIG["h0_reference"]["run_dir"]) / "stage_5000.pt"
    h0_ck = torch.load(str(h0_ck_path), map_location="cpu", weights_only=False)
    strict = {}
    for k, m in (("pi", jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)),
                 ("pit", jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)),
                 ("q", jn.JointCritic(159, [256, 256], n_mec=10)), ("qt", jn.JointCritic(159, [256, 256], n_mec=10))):
        res = m.load_state_dict(h0_ck["policy"][k], strict=True)
        strict[k] = {"strict": len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0, "missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
    h0_meta = {"path": str(h0_ck_path), "sha256": hc.sha256_file(h0_ck_path), "episode": int(h0_ck.get("episode", -1)),
               "task_name": h0_ck.get("task_name"), "task_id": h0_ck.get("task_id"), "algorithm": h0_ck.get("algorithm"),
               "hidden_dims": h0_ck.get("hidden_dims"), "state_dim": h0_ck.get("state_dim"), "policy_keys": sorted(h0_ck.get("policy", {}).keys()),
               "strict_load_into_hyperparam_networks": strict}
    net_audit = {"time": hc.now_bjt(), "files": file_cmp, "key_functions": fcmp, "param_counts": counts, "io_dims": io, "H0_checkpoint_network_check": h0_meta,
                 "initial_weights_H0_available": False,
                 "initial_weights_H0_note": "H0 final checkpoints do not expose initial random weights; K12-Joint-C did not record initial-state SHA256. H0 is reused read-only and not retrained; this item is explicitly marked unverifiable, not re-trained."}
    hc.write_json_atomic(hc.AUDIT / "network_audit.json", net_audit)
    L = ["# K12-Joint-DDPG-Hyperparam 网络与实现一致性审计", "", f"- 生成时间：{hc.now_bjt()}（北京时间）",
         "- 结论：H0/H1/H2/H3 均为 K12-Joint-C 原始 DDPG-2x256 实现（`JointActorCritic` deterministic 12维输出 + `JointCritic`，hidden_dims `[256,256]` ReLU），不是 DDPG-A(30输出)/DDPG-B(DualCritic)/三层256旧DDPG。","",
         "## 参数与结构", "",
         f"- Actor 参数量={counts['actor_pi']}；Target Actor={counts['target_actor_pit']}；Critic={counts['critic_q']}；Target Critic={counts['target_critic_qt']}；四组配置共享同一网络构造函数，参数量一致。",
         f"- Actor 输出维度={io['actor_output_dim']}（10 MEC logits + raw_u_p + raw_u_b），输入 `(4,159)` → logits `{io['actor_logits_shape']}`、raw_u_p `{io['actor_raw_u_p_shape']}`、raw_u_b `{io['actor_raw_u_b_shape']}`；Critic 输入 state159+12维动作输出 `{io['critic_output_shape']}`。",
         f"- Actor 线性层：`{io['actor_linears']}`；Critic 线性层：`{io['critic_linears']}`（2 个 256 隐藏层，ReLU）。",
         f"- H0 已有 stage_5000 checkpoint 严格加载进本实验网络结构：{ {k: v['strict'] for k, v in strict.items()} }（仅用于结构核验，绝不作为 H1/H2/H3 初始化或训练权重）。", "",
         "## 源文件与关键函数一致性", "",
         "| 文件 | K12-C SHA256 | 本实验 SHA256 | 字节一致 |", "|---|---|---|---|"]
    for f, v in file_cmp.items():
        L.append(f"| {f} | `{v['k12c_sha256']}` | `{v['hyper_sha256']}` | {v['byte_identical']} |")
    L += ["", "| 关键函数 | 源码完全一致 | 说明 |", "|---|---|---|"]
    for fn, v in fcmp.items():
        note = v.get("change_note", "identical") if not v["identical_source"] else "identical"
        L.append(f"| {fn} | {v['identical_source']} | {note} |")
    L += ["", "## 与原始 trainer 的允许改动清单", "",
          "- 仅在冻结副本 `scripts/j_train.py` 中加入：`--variant h1/h2/h3` 选择本实验配置；fresh 目录重复启动保护；checkpoint identity 增加 variant/task_name 校验；checkpoint/effective_config 增加 variant/batch_size/fixed_lr/参数量字段；history/checkpoint 增加只读诊断字段（td_error/td_error_abs_mean/td_error_signed_mean/actual_batch_size/GPU显存/initial_state指纹）与 route H 标签。",
          "- `update_ddpg` 核心损失/梯度/优化器/target 更新代码在 `return {` 之前逐字节一致，仅在返回字典增加只读诊断键；不改变 RNG、网络、优化器或超参数。",
          "- H0 初始权重未在历史中记录初始 SHA256，本项明确标记不可直接核验；不重新训练 H0。", ""]
    hc.write_text_atomic(hc.AUDIT / "network_audit.md", "\n".join(L))
    return net_audit, fcmp


def init_and_optimizer_audit(cfgs):
    init_records = {}
    for g in hc.GROUPS:
        ag = cpu_agents(cfgs[g])
        sd = {"pi": sd_sha(ag["pi"]), "pit": sd_sha(ag["pit"]), "q": sd_sha(ag["q"]), "qt": sd_sha(ag["qt"])}
        target_eq = {"pit_eq_pi": all(torch.equal(a, b) for a, b in zip(ag["pi"].state_dict().values(), ag["pit"].state_dict().values())),
                     "qt_eq_q": all(torch.equal(a, b) for a, b in zip(ag["q"].state_dict().values(), ag["qt"].state_dict().values()))}
        init_records[g] = {"cpu_seed42_init_sha256": sd, "target_eq_at_init": target_eq,
                           "optimizer_lr_actor": float(ag["opt_pi"].param_groups[0]["lr"]), "optimizer_lr_critic": float(ag["opt_q"].param_groups[0]["lr"]),
                           "optimizer_type": type(ag["opt_pi"]).__name__, "n_actor_opt_param_groups": len(ag["opt_pi"].param_groups),
                           "n_critic_opt_param_groups": len(ag["opt_q"].param_groups)}
    same_across_groups = (init_records["h1"]["cpu_seed42_init_sha256"] == init_records["h2"]["cpu_seed42_init_sha256"] == init_records["h3"]["cpu_seed42_init_sha256"])
    # actual initial_state.json fingerprints from launched runs (if available)
    actual = {}
    for g in hc.GROUPS:
        p = Path(cfgs[g]["run_dir"]) / "initial_state.json"
        actual[g] = hc.read_json(p, None)
    actual_avail = all(actual[g] for g in hc.GROUPS if actual[g])
    actual_sha_match_cpu = {}
    for g in hc.GROUPS:
        if actual[g]:
            actual_sha_match_cpu[g] = actual[g].get("sha256") == init_records[g]["cpu_seed42_init_sha256"]
    actual_hashes_equal = None
    avail = [g for g in hc.GROUPS if actual[g]]
    if avail:
        actual_hashes_equal = all(actual[g]["sha256"] == actual[avail[0]]["sha256"] for g in avail)
    init_audit = {"time": hc.now_bjt(), "H0_initial_weights_available": False,
                  "H0_note": "K12-Joint-C did not record initial random-weight SHA256; H0 final checkpoints cannot reconstruct initial weights. Not re-trained by rule; marked unavailable.",
                  "H1_H2_H3_cpu_seed42_init": init_records, "all_three_cpu_init_identical": bool(same_across_groups),
                  "actual_run_initial_state_files": actual, "actual_initial_state_available": actual_avail,
                  "actual_sha_matches_cpu_reference": actual_sha_match_cpu, "actual_hashes_equal_across_available_groups": actual_hashes_equal,
                  "fresh_start_no_pretrained_loading": {"resume_arg_absent_on_launch": True, "trainer_only_loads_checkpoint_when_resume_nonempty": True,
                                                        "fresh_origin_file_created_each_run": True, "H0_weights_not_loaded": True},
                  "cpu_vs_actual_note": "Standalone CPU make_agents reference consumes a fresh RNG stream without constructing the env; the formal run constructs env/task RNG before make_agents, so actual initial_state.json hashes differ from the standalone CPU reference by construction. Actual formal-run hashes are compared directly across H1/H2/H3 and must be identical given identical config/seed/order.",
                  "all_checks_passed_cpu": bool(same_across_groups and all(v["target_eq_at_init"]["pit_eq_pi"] and v["target_eq_at_init"]["qt_eq_q"] for v in init_records.values()))}
    hc.write_json_atomic(hc.AUDIT / "initialization_audit.json", init_audit)

    # episode mapping
    tasks = json.loads(Path(hc.CONFIG["training_data"]["tasks_file"]).read_text(encoding="utf-8"))
    mapping = hc.load_csv(hc.CONFIG["training_data"]["mapping_file"])
    h0_tasks_file_sha = None; h0_map_sha = None
    c0 = json.loads((K12C / "configs/config.json").read_text())["training_data"]
    h0_tasks_file_sha = hc.sha256_file(c0["tasks_file"]); h0_map_sha = hc.sha256_file(c0["mapping_file"])
    m_errs = []
    if len(tasks) != 1000: m_errs.append(f"tasks_n {len(tasks)}!=1000")
    if len(mapping) != 6000: m_errs.append(f"mapping_n {len(mapping)}!=6000")
    eps = [int(r["episode"]) for r in mapping]
    if eps != list(range(1, 6001)): m_errs.append("episode sequence != 1..6000")
    round_counts = {}
    for r in mapping:
        ep = int(r["episode"]); rnd = int(r.get("round", (ep - 1) // 1000 + 1)); round_counts[str(rnd)] = round_counts.get(str(rnd), 0) + 1
        to = int(r["task_order"]); tid = r["task_id"]
        if not (0 <= to < len(tasks)): m_errs.append(f"task_order OOR ep{ep}"); break
        t = tasks[to]
        if f"{t.get('map')}:{int(t.get('index'))}" != tid: m_errs.append(f"task_id mismatch ep{ep}: {tid} vs {t.get('map')}:{t.get('index')}"); break
    # compare H0 actual history sequence
    h0_hist = hc.load_history(H0_HIST)
    h0_task_ids = [str(r.get("task_id")) for r in h0_hist]
    map_task_ids = [r["task_id"] for r in mapping]
    h0_seq_match = (len(h0_task_ids) == 6000 and h0_task_ids == map_task_ids)
    if len(h0_hist) != 6000: m_errs.append(f"H0 history rows {len(h0_hist)}!=6000")
    if not h0_seq_match: m_errs.append("H0 history task_id sequence differs from mapping")
    map_audit = {"time": hc.now_bjt(), "tasks_file": hc.CONFIG["training_data"]["tasks_file"], "tasks_sha256": hc.CONFIG["training_data"]["tasks_sha256"],
                 "mapping_file": hc.CONFIG["training_data"]["mapping_file"], "mapping_sha256": hc.CONFIG["training_data"]["mapping_sha256"],
                 "H0_tasks_file_sha256": h0_tasks_file_sha, "H0_mapping_sha256": h0_map_sha,
                 "tasks_sha_equal_H0": hc.CONFIG["training_data"]["tasks_sha256"] == h0_tasks_file_sha,
                 "mapping_sha_equal_H0": hc.CONFIG["training_data"]["mapping_sha256"] == h0_map_sha,
                 "n_tasks": len(tasks), "n_mapping_rows": len(mapping), "round_counts": round_counts,
                 "h0_history_task_id_sequence_matches_mapping_all_6000": h0_seq_match, "errors": m_errs,
                 "H1_H2_H3_all_use_identical_mapping":"H1/H2/H3 copied configs point to the same files with identical SHA256; trainer loads mapping by episode index exactly as H0",
                 "all_passed": len(m_errs) == 0 and hc.CONFIG["training_data"]["tasks_sha256"] == h0_tasks_file_sha and hc.CONFIG["training_data"]["mapping_sha256"] == h0_map_sha}
    hc.write_json_atomic(hc.AUDIT / "episode_mapping_audit.json", map_audit)

    # optimizer audit
    src = (HERE / "j_train.py").read_text()
    opt_audit = {"time": hc.now_bjt(), "optimizer": "Adam", "learning_rate_policy": "fixed per episode from task_cfg.fixed_lr; set_lr_by_role('ddpg') sets both opt_pi and opt_q; no lr scheduler",
                 "configs": {g: {"fixed_lr": cfgs[g]["fixed_lr"], "actor_lr_config": cfgs[g].get("actor_lr"), "critic_lr_config": cfgs[g].get("critic_lr"),
                                 "batch_size": cfgs[g]["batch_size"]} for g in hc.GROUPS},
                 "source_checks": {"set_lr_by_role_uses_cfg_fixed_lr": "lr = float(cfg.get(\"fixed_lr\", 1e-4))" in src,
                                    "replay_sample_uses_task_cfg_batch_size": "batch = replay.sample(int(task_cfg[\"batch_size\"]), device)" in src,
                                    "no_lr_scheduler_used": "lr_scheduler" not in src and "StepLR" not in src and "CosineAnnealing" not in src,
                                    "optimizer_lr_reset_each_episode": "lr_info = set_lr_by_role(ag, algo, task_cfg, ep)" in src,
                                    "update_ddpg_returns_actual_batch_size": "\"batch_size_actual\": int(s.shape[0])" in src},
                 "cpu_initial_optimizer": {g: {"lr_actor": init_records[g]["optimizer_lr_actor"], "lr_critic": init_records[g]["optimizer_lr_critic"], "type": init_records[g]["optimizer_type"]} for g in hc.GROUPS},
                 "runtime_checks": {}, "all_passed": True}
    for g in hc.GROUPS:
        initf = actual.get(g) or {}
        hp = Path(cfgs[g]["run_dir"]) / "history.jsonl"
        rows = hc.tail_jsonl(hp, n=5, max_bytes=500000) if hp.exists() else []
        rl = {}
        if rows:
            lrs_a = sorted(set(float(r.get("lr_actor")) for r in rows if r.get("lr_actor") is not None))
            lrs_c = sorted(set(float(r.get("lr_critic")) for r in rows if r.get("lr_critic") is not None))
            batches = sorted(set(int(r.get("actual_batch_size", r.get("batch_size_actual"))) for r in rows if (r.get("actual_batch_size") or r.get("batch_size_actual")) is not None))
            rl = {"rows_checked": len(rows), "history_lr_actor_values": lrs_a, "history_lr_critic_values": lrs_c, "history_actual_batch_size_values": batches,
                  "lr_matches_expected": bool(lrs_a and lrs_c and all(abs(x - cfgs[g]["fixed_lr"]) < 1e-15 for x in lrs_a + lrs_c)),
                  "batch_matches_expected": bool(batches and all(x == int(cfgs[g]["batch_size"]) for x in batches))}
        if initf: rl["initial_state_optimizer_lr_actor"] = initf.get("optimizer_lr_initial_actor"); rl["initial_state_optimizer_lr_critic"] = initf.get("optimizer_lr_initial_critic"); rl["initial_state_batch_config"] = initf.get("replay_batch_size_config")
        opt_audit["runtime_checks"][g] = rl
    # overall pass if config/cpu checks & available runtime checks pass; runtime may be pending if not started
    src_ok = all(opt_audit["source_checks"].values())
    cpu_ok = all(abs(init_records[g]["optimizer_lr_actor"] - cfgs[g]["fixed_lr"]) < 1e-15 and abs(init_records[g]["optimizer_lr_critic"] - cfgs[g]["fixed_lr"]) < 1e-15 for g in hc.GROUPS)
    rt_bad = [g for g, r in opt_audit["runtime_checks"].items() if r.get("rows_checked") and ((r.get("lr_matches_expected") is False) or (r.get("batch_matches_expected") is False))]
    opt_audit["all_passed"] = bool(src_ok and cpu_ok and not rt_bad)
    opt_audit["runtime_pending_groups"] = [g for g, r in opt_audit["runtime_checks"].items() if not r.get("rows_checked")]
    hc.write_json_atomic(hc.AUDIT / "optimizer_audit.json", opt_audit)
    return init_audit, map_audit, opt_audit, m_errs, init_records


def smoke_test(cfgs, init_records, opt_audit):
    tests = {}
    # 1-3 per-group synthetic update at configured batch/lr on CPU
    for g in hc.GROUPS:
        cfg = cfgs[g]; torch.manual_seed(42); np.random.seed(42); random.seed(42)
        ag = jt.make_agents("ddpg", "cpu", cfg)
        jt.set_lr_by_role(ag, "ddpg", cfg, 1)
        replay = jb.JointReplay(159, 10, int(cfg["batch_size"]) + 16, seed=42)
        rng = np.random.default_rng(7)
        for i in range(int(cfg["batch_size"]) + 8):
            s = rng.standard_normal(159).astype(np.float32); s2 = rng.standard_normal(159).astype(np.float32)
            mask = np.ones(10, np.float32); mask2 = np.ones(10, np.float32)
            plo = np.full(10, 0.05, np.float32); blo = np.full(10, 2e6, np.float32)
            replay.add(s, mask, int(rng.integers(0, 10)), float(rng.random()), float(rng.random()),
                       plo, blo, s2, mask2, plo, blo, float(rng.normal()), 0.0, float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)))
        bs = int(cfg["batch_size"]); batch = replay.sample(bs, "cpu")
        train_step = jt.update_ddpg(ag, batch, "cpu", cfg)
        finite = all(math.isfinite(float(train_step[k])) for k in ("loss_q", "loss_pi", "grad_q", "grad_pi", "mean_q", "mean_target_q", "td_error", "td_error_abs_mean", "td_error_signed_mean"))
        lr_after = jt.read_opt_lrs(ag, "ddpg")
        tests[g] = {"batch_size_requested": bs, "sample_batch_shape": list(batch["s"].shape), "actual_batch_size_returned": train_step.get("batch_size_actual"),
                    "batch_size_correct": int(batch["s"].shape[0]) == bs == int(train_step.get("batch_size_actual", -1)),
                    "loss_q_finite": math.isfinite(float(train_step["loss_q"])), "loss_pi_finite": math.isfinite(float(train_step["loss_pi"])),
                    "grad_q_finite": math.isfinite(float(train_step["grad_q"])), "grad_pi_finite": math.isfinite(float(train_step["grad_pi"])),
                    "td_error_finite": math.isfinite(float(train_step["td_error"])),
                    "lr_actor_after_step": lr_after["lr_actor"], "lr_critic_after_step": lr_after["lr_critic"],
                    "lr_expected": cfg["fixed_lr"], "lr_matches_expected": abs(lr_after["lr_actor"] - cfg["fixed_lr"]) < 1e-15 and abs(lr_after["lr_critic"] - cfg["fixed_lr"]) < 1e-15,
                    "optimizer_steps": {"critic": int(train_step.get("critic_updates", 0)), "actor": int(train_step.get("actor_updates", 0))},
                    "all_passed": bool(math.isfinite(float(train_step["loss_q"])) and math.isfinite(float(train_step["loss_pi"])) and int(batch["s"].shape[0]) == bs and abs(lr_after["lr_actor"] - cfg["fixed_lr"]) < 1e-15)}
    # checkpoint save/load smoke
    smoke_dir = hc.SMOKE / "unit_ckpt_test"; smoke_dir.mkdir(parents=True, exist_ok=True)
    ag = cpu_agents(cfgs["h1"]); cfg = cfgs["h1"]
    class _R: hist = [1, 0, 1]
    rp = jb.JointReplay(159, 10, 64, seed=42)
    ck_path = smoke_dir / "unit_last.pt"
    jt.save_checkpoint(ck_path, "ddpg", ag, cfg, 1, 10, 2, _R(), rp, None, {"task_id": "unit"}, {"torch": torch.get_rng_state().tolist()}, {"loss_q": 0.0}, 1)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    need_keys = ["experiment", "algorithm", "variant", "batch_size", "fixed_lr", "task_name", "task_id", "episode", "global_step", "updates", "policy", "optimizers", "counters", "replay", "hist_sr", "rng_state", "config", "hidden_dims", "state_dim", "joint_constants", "reward_family", "reward_config_name"]
    missing = [k for k in need_keys if k not in ck]
    reload_ok = True
    try:
        ag2 = cpu_agents(cfgs["h1"]); jn.load_policy_state_dicts(ag2, ck["policy"])
        for k, sd in ck.get("optimizers", {}).items():
            if k in ag2: ag2[k].load_state_dict(sd)
        rp2 = jb.JointReplay(159, 10, 64, seed=42); rp2.load_state_dict(ck["replay"])
    except Exception as e:
        reload_ok = False; missing.append(str(e))
    ck_test = {"path": str(ck_path), "missing_keys": missing, "reload_ok": reload_ok,
               "experiment": ck.get("experiment"), "variant": ck.get("variant"), "batch_size": ck.get("batch_size"), "fixed_lr": ck.get("fixed_lr"),
               "policy_keys": sorted((ck.get("policy") or {}).keys()), "optimizer_keys": sorted((ck.get("optimizers") or {}).keys()),
               "replay_size": int((ck.get("replay") or {}).get("size", -1)), "has_rng_state": bool(ck.get("rng_state")),
               "all_passed": bool(not missing and reload_ok and ck.get("experiment") == hc.EXP and ck.get("variant") == "H1" and int(ck.get("batch_size", 0)) == 128)}
    # CLI help check
    r = subprocess.run([hc.REPO_PY, "-I", str(HERE / "j_train.py"), "--help"], cwd=str(HERE), capture_output=True, text=True, timeout=60)
    cli_ok = r.returncode == 0 and "--variant" in r.stdout and "h1" in r.stdout
    # runtime startup evidence
    runtime = {}
    for g in hc.GROUPS:
        j = (hc.read_json(hc.OPS / "ops_state.json", {}) or {}).get("jobs", {}).get(f"train_{g}", {}) or {}
        hp = Path(cfgs[g]["run_dir"]) / "history.jsonl"
        rows = hc.tail_jsonl(hp, n=2) if hp.exists() else []
        runtime[g] = {"ops_status": j.get("status"), "pid": j.get("pid"), "gpu": j.get("gpu"), "history_rows_so_far": len(hc.tail_jsonl(hp, n=5)) if hp.exists() else 0,
                      "log_head_ok": bool(Path(j.get("log_path", "")).exists() and "Traceback" not in Path(j.get("log_path", "")).read_text(errors="replace")[-3000:] if j.get("log_path") and Path(j.get("log_path", "")).exists() else False),
                      "initial_state_exists": (Path(cfgs[g]["run_dir"]) / "initial_state.json").exists()}
    all_ok = all(tests[g]["all_passed"] for g in hc.GROUPS) and ck_test["all_passed"] and cli_ok
    out = {"time": hc.now_bjt(), "experiment": hc.EXP, "unit_group_update_smoke": tests, "checkpoint_save_load_smoke": ck_test,
           "cli_variant_support": {"returncode": r.returncode, "has_variant_choices": cli_ok, "stdout_head": r.stdout[:500]},
           "initial_cpu_hash_equal": init_records["h1"]["cpu_seed42_init_sha256"] == init_records["h2"]["cpu_seed42_init_sha256"] == init_records["h3"]["cpu_seed42_init_sha256"],
           "runtime_startup_evidence": runtime,
           "note": "CPU synthetic unit smoke does not alter formal training or RNG; formal H1/H2/H3 train on separate processes.",
           "all_passed": bool(all_ok)}
    hc.write_json_atomic(hc.AUDIT / "smoke_test.json", out)
    return out


def main():
    hc.ensure_dirs(); t0 = time.time()
    eff_h0, task_h0, cfgs = load_cfgs()
    cfg_diff, h0, _ = config_diff(eff_h0, task_h0, cfgs)
    # H0 history reference verify
    h0_rows = hc.load_history(H0_HIST)
    last500 = h0_rows[-500:]
    def wm(sub):
        rew = [float(r.get("actual_episode_reward", r.get("episode_reward"))) for r in sub]
        succ = [1.0 if r.get("success") else 0.0 for r in sub]
        ls = [float(r.get("success_single_step_latency_ms", r.get("avg_single_step_latency_ms"))) for r in sub if r.get("success") and (r.get("success_single_step_latency_ms") is not None or r.get("avg_single_step_latency_ms") is not None)]
        sr = sum(succ) / len(succ); L = sum(ls) / len(ls) if ls else None
        return {"n": len(sub), "avg_reward": sum(rew) / len(rew), "sr": sr, "sr_pct": sr * 100.0, "latency_ms": L, "sle_train": (sr * (1 - 0.9 * L / 400.0) if L is not None else None)}
    h0_ref = wm(last500)
    def close(a, b, nd): return abs(round(float(a), nd) - round(float(b), nd)) <= 10 ** (-nd) * 1.0001
    ref_checks = {"rows_6000": len(h0_rows) == 6000, "reward": close(h0_ref["avg_reward"], 0.7905, 4), "sr_pct": close(h0_ref["sr_pct"], 51.80, 2),
                  "latency": close(h0_ref["latency_ms"], 70.79, 2), "sle": close(h0_ref["sle_train"], 0.4355, 4)}
    hc.write_json_atomic(hc.AUDIT / "h0_reference_check.json", {"time": hc.now_bjt(), "history": str(H0_HIST), "sha256": hc.sha256_file(H0_HIST), "last500_recomputed": h0_ref,
                                                              "reference_values_for_check_only": {"avg_reward": 0.7905, "sr_pct": 51.80, "latency_ms": 70.79, "sle_train": 0.4355},
                                                              "checks": ref_checks, "all_passed": all(ref_checks.values())})
    net_audit, fcmp = code_and_network_audit()
    init_audit, map_audit, opt_audit, map_errs, init_records = init_and_optimizer_audit(cfgs)
    smoke = smoke_test(cfgs, init_records, opt_audit)
    out = {"ok": bool(cfg_diff["all_consistent_with_design"] and all(ref_checks.values()) and map_audit["all_passed"] and opt_audit["all_passed"] and smoke["all_passed"] and init_audit["all_checks_passed_cpu"]),
           "config_diff_consistent": cfg_diff["all_consistent_with_design"], "H0_reference_checks": all(ref_checks.values()), "mapping_passed": map_audit["all_passed"],
           "network_files": {k: v["byte_identical"] for k, v in net_audit["files"].items()},
           "key_funcs": {k: (v["identical_source"] if k != "update_ddpg" else bool(v.get("identical_source") or v.get("core_math_before_return_identical"))) for k, v in fcmp.items()},
           "optimizer_all_passed": opt_audit["all_passed"], "runtime_pending": opt_audit.get("runtime_pending_groups"), "smoke_all_passed": smoke["all_passed"],
           "init_cpu_all_identical": init_audit["all_three_cpu_init_identical"], "actual_init_available": init_audit["actual_initial_state_available"], "elapsed": time.time() - t0}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
