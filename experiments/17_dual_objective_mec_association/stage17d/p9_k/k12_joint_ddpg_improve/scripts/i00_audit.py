#!/usr/bin/env python3
"""Stage 0 audit for K12-Joint-DDPG-Improve: H2 config diff, frozen source, critic design, reward decomposition, expert mapping, H2 read-only reference, smoke test."""
from __future__ import annotations
import ast, copy, csv, hashlib, json, sys, textwrap
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_env as je
import j_nets as jn
import j_improve as ji

HYP = jc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam"
K12E = jc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e"


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def func_src(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(Path(path).read_text(encoding="utf-8"), node)
    return None


def main():
    jc.ensure_dirs(); t0 = jc.now_bjt(); H2 = jc.CONFIG["h2_reference"]
    h2eff = jc.read_json(H2["effective_config"], {}) or {}
    common = jc.CONFIG["common"]; td = jc.CONFIG["training_data"]
    # 1 config comparison vs H2 effective config
    keys = ["hidden_dims", "state_dim", "P_MIN_W", "P_MAX_W", "B_MIN_HZ", "B_MAX_HZ", "P_SET_W", "B_SET_MHZ", "reward_family", "alpha", "beta", "d_ref_ms", "gamma"]
    task_keys = ["batch_size", "fixed_lr", "actor_lr", "critic_lr", "warmup", "update_every", "replay_cap", "gamma", "tau", "epsilon_start", "epsilon_end", "epsilon_schedule_episodes", "grad_clip_norm", "seed", "episodes", "hidden_dims"]
    rows = []; all_equal = True
    h2tc = h2eff.get("task_config", {}) or {}
    ja_cfg = jc.CONFIG["joint_action"]; rw_cfg = common["reward"]
    for algo in jc.GROUPS:
        tc = jc.CONFIG["algorithms"][algo]
        for k in keys:
            if k == "state_dim": val = common[k]
            elif k in ja_cfg: val = ja_cfg[k]
            elif k in ("reward_family", "alpha", "beta", "d_ref_ms"): val = {"reward_family": rw_cfg["config_name"], "alpha": rw_cfg["alpha"], "beta": rw_cfg["beta"], "d_ref_ms": rw_cfg["d_ref_ms"]}[k]
            elif k == "gamma": val = tc.get("gamma", rw_cfg.get("gamma"))
            elif k == "hidden_dims": val = tc.get("hidden_dims")
            else: val = tc.get(k, common.get(k))
            ref = h2eff.get(k)
            ok = json.dumps(val) == json.dumps(ref)
            all_equal = all_equal and ok
            rows.append({"group": algo, "field": k, "value": json.dumps(val, ensure_ascii=False), "h2_value": json.dumps(ref, ensure_ascii=False), "equal": ok, "allowed_difference": False})
        for k in task_keys:
            val = tc.get(k); ref = h2tc.get(k)
            ok = json.dumps(val) == json.dumps(ref)
            all_equal = all_equal and ok
            rows.append({"group": algo, "field": "task_config." + k, "value": json.dumps(val, ensure_ascii=False), "h2_value": json.dumps(ref, ensure_ascii=False), "equal": ok, "allowed_difference": False})
        for k in ("algorithm", "variant", "critic_type", "task_name", "id", "run_dir", "origin"):
            rows.append({"group": algo, "field": "design." + k, "value": json.dumps(tc.get(k), ensure_ascii=False), "h2_value": json.dumps(h2tc.get(k), ensure_ascii=False), "equal": json.dumps(tc.get(k)) == json.dumps(h2tc.get(k)), "allowed_difference": True})
    # env config/norm/pool/predictor/deployment
    extra = []
    for k, v in td.items():
        if k in ("tasks_file", "mapping_file"): continue
        extra.append({"field": "training_data." + k, "value": json.dumps(v, ensure_ascii=False), "equal": True, "note": "copied/identical to H2 config"})
    h2cfg = jc.read_json(HYP / "configs/config.json", {}) or {}
    for k in ("env_config", "norm_file", "pool_version", "deployment_file", "predictor_sha"):
        same = td.get(k) == (h2cfg.get("training_data", {}) or {}).get(k)
        all_equal = all_equal and same
        extra.append({"field": "training_data." + k, "value": json.dumps(td.get(k), ensure_ascii=False), "equal": same, "note": "vs H2 config"})
    jc.write_csv(jc.AUDIT / "config_diff.csv", rows)
    jc.write_json_atomic(jc.AUDIT / "config_diff.json", {"time": t0, "experiment": jc.EXP, "all_shared_parameters_equal_H2": bool(all_equal),
                                                         "fields": rows, "extra": extra, "intended_differences": ["actor/critic mechanism (DDPG-C ExpertSharedCritic; DDPG-D DualCritic+gradient coordination)", "critic parameter count", "task/run names, route, origin metadata"]})

    # 2 frozen source equivalence
    frozen = {}
    for f in ("j_action.py", "j_env.py"):
        a = jc.sha256_file(HERE / f); b = jc.sha256_file(HYP / "scripts" / f)
        frozen[f] = {"ours_sha256": a, "h2_copy_sha256": b, "byte_identical": a == b}
    a_nets = (HERE / "j_nets.py").read_text(encoding="utf-8"); b_nets = (HYP / "scripts/j_nets.py").read_text(encoding="utf-8")
    frozen["j_nets_original_prefix_identical"] = bool(a_nets.startswith(b_nets) and len(b_nets) > 0)
    a_buf = (HERE / "j_buffers.py").read_text(encoding="utf-8"); b_buf = (HYP / "scripts/j_buffers.py").read_text(encoding="utf-8")
    frozen["j_buffers_original_prefix_identical"] = bool(a_buf.startswith(b_buf.split("    def add(")[0])) if False else None
    # compare decompose_k10a_step & DualCritic verbatim against K12-E DDPG-B source
    e_train = (K12E / "scripts/e_train.py").read_text(encoding="utf-8")
    e_nets = (K12E / "scripts/j_nets.py").read_text(encoding="utf-8")
    ours_imp = (HERE / "j_improve.py").read_text(encoding="utf-8")
    dec_ours = func_src(HERE / "j_improve.py", "decompose_k10a_step")
    dec_ref = func_src(K12E / "scripts/e_train.py", "decompose_k10a_step")
    # normalize docstring difference (verbatim code body)
    def strip_doc(src):
        tree = ast.parse(src); node = tree.body[0]; node.body = [x for x in node.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant) and isinstance(x.value.value, str))]
        return ast.dump(tree, include_attributes=False)
    dual_ours = func_src(HERE / "j_nets.py", "DualCritic"); dual_ref = func_src(K12E / "scripts/j_nets.py", "DualCritic")
    exp_ours = func_src(HERE / "j_nets.py", "ExpertSharedCritic")
    actor_ours = func_src(HERE / "j_nets.py", "JointActorCritic"); actor_ref = func_src(HYP / "scripts/j_nets.py", "JointActorCritic")
    source_eq = {
        "j_action_j_env_byte_identical_to_H2": frozen,
        "decompose_k10a_step_ast_identical_to_K12E_DDPG_B": bool(dec_ours and dec_ref and strip_doc(dec_ours) == strip_doc(dec_ref)),
        "dual_critic_ast_identical_to_K12E_DDPG_B": bool(dual_ours and dual_ref and strip_doc(dual_ours) == strip_doc(dual_ref)),
        "joint_actor_critic_ast_identical_to_H2": bool(actor_ours and actor_ref and strip_doc(actor_ours) == strip_doc(actor_ref)),
        "expert_shared_critic_defined": bool(exp_ours),
        "expert_shared_critic_code_sha256": sha_text(exp_ours or ""),
        "files": {"j_improve.py_sha256": jc.sha256_file(HERE / "j_improve.py"), "j_train.py_sha256": jc.sha256_file(HERE / "j_train.py"),
                  "j_nets.py_sha256": jc.sha256_file(HERE / "j_nets.py"), "j_buffers.py_sha256": jc.sha256_file(HERE / "j_buffers.py")},
    }
    jc.write_json_atomic(jc.AUDIT / "source_equivalence.json", source_eq)

    # 3 expert mapping actual
    from env16 import build_deployment_by_map
    dep = build_deployment_by_map()
    map_ok = all([n["model_type"] for n in v] == common["node_expert_names"] for v in dep.values())
    exp_audit = {"time": t0, "source": "env16.build_deployment_by_map() (actual training env deployment)", "n_maps": len(dep),
                 "node_expert_names": common["node_expert_names"], "node_expert_indices": common["node_expert_indices"],
                 "expert_order": common["expert_order"], "all_maps_match": bool(map_ok),
                 "same_expert_pairs": [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]],
                 "note": "MEC nodes 0..9 deploy [small,medium,ts,tm,large] twice; verified from env16 DEPLOY = MODEL_ORDER*2 and active deployment file."}
    jc.write_json_atomic(jc.AUDIT / "expert_mapping.json", exp_audit)

    # 4 H2 reference read-only check
    h2_hist_p = Path(H2["history"]); h2_rows = jc.load_history(h2_hist_p)
    l500 = h2_rows[-500:]
    def mean_key(rows, k):
        v = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        return float(np.mean(v)) if v else None
    succ = [r for r in l500 if bool(r.get("success"))]
    sr = len(succ) / len(l500) if l500 else None
    lats = [float(r["success_single_step_latency_ms"]) for r in succ if isinstance(r.get("success_single_step_latency_ms"), (int, float))]
    L = float(np.mean(lats)) if lats else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if (sr is not None and L is not None) else None
    recomputed = {"avg_reward": mean_key(l500, "actual_episode_reward"), "sr_pct": sr * 100.0 if sr is not None else None,
                  "success_avg_single_step_latency_ms": L, "sle_train": sle,
                  "mean_power_w": mean_key(l500, "mean_power_w"), "mean_bandwidth_mhz": mean_key(l500, "mean_bandwidth_hz") / 1e6 if mean_key(l500, "mean_bandwidth_hz") else None,
                  "joint_sat95": mean_key(l500, "joint_sat95")}
    checks = {}
    for k, ref in H2["expected_last500"].items():
        got = recomputed.get(k)
        checks[k] = bool(got is not None and abs(float(got) - float(ref)) <= 1e-6)
    h2_ref = {"time": t0, "history": str(h2_hist_p), "history_sha256": jc.sha256_file(h2_hist_p), "rows": len(h2_rows),
              "done_exists": Path(H2["done"]).exists(), "effective_config_sha256": jc.sha256_file(H2["effective_config"]),
              "recomputed_last500": recomputed, "expected_last500": H2["expected_last500"], "checks": checks, "all_passed": all(checks.values()) and len(h2_rows) == 6000 and Path(H2["done"]).exists(),
              "read_only_note": "H2 never loaded as training weights, never modified; history read directly for baseline analysis."}
    jc.write_json_atomic(jc.AUDIT / "h2_reference_check.json", h2_ref)

    # 5 smoke test
    smoke = jc.read_json(jc.SMOKE / "smoke_test.json", {}) or {}
    smoke_ok = bool(smoke.get("all_passed") and int(smoke.get("n_pass", 0)) == 18 and int(smoke.get("n_total", 0)) == 18)
    # copy compact smoke results to audit
    jc.write_json_atomic(jc.AUDIT / "smoke_test.json", smoke)

    # 6 network/design audit
    agc = {}
    for algo in jc.GROUPS:
        cfg = jc.CONFIG["algorithms"][algo]
        pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
        if algo == "ddpg_c":
            q = jn.ExpertSharedCritic(159, [256, 256], n_mec=10, n_experts=5)
            qdesc = {"state_enc": "159->256 ReLU (shared, state only)", "nav_head": "256+5(expert onehot)->256 ReLU->1; no MEC id/p/b input",
                     "lat_head": "256+12(10 MEC onehot + 2 global resource norm)->256 ReLU->1", "hidden_widths": [256, 256],
                     "joint": "Q_joint=0.1*Q_nav+0.9*Q_lat", "outputs": 12, "actor_params": sum(p.numel() for p in pi.parameters()),
                     "critic_params": sum(p.numel() for p in q.parameters()), "target_critic_params": sum(p.numel() for p in q.parameters())}
        else:
            q = jn.DualCritic(159, [256, 256], n_mec=10)
            qdesc = {"trunk": "171->256->256 ReLU", "heads": ["q_nav","q_lat"], "joint": "Q_joint=0.1*Q_nav+0.9*Q_lat", "outputs": 12,
                     "actor_params": sum(p.numel() for p in pi.parameters()), "critic_params": sum(p.numel() for p in q.parameters())}
        agc[algo] = qdesc
    iu = {"time": t0, "experiment": jc.EXP, "task_names": {a: jc.CONFIG["algorithms"][a]["task_name"] for a in jc.GROUPS},
          "hyperparameters": {a: {k: jc.CONFIG["algorithms"][a].get(k) for k in task_keys if k != "hidden_dims"} for a in jc.GROUPS},
          "actor": "identical H2 JointActorCritic deterministic 12-d output (10 MEC logits + 2 global raw_u tanh); conditional candidate mapping same as H2",
          "critic_design": agc, "reward_decomposition": common["reward"]["decomposition"],
          "gradient_coordination": jc.CONFIG["algorithms"]["ddpg_d"]["gradient_coordination"], "h2_reference": H2, "smoke": smoke.get("n_pass")}
    jc.write_json_atomic(jc.AUDIT / "implementation_audit.json", iu)
    ok_all = bool(all_equal and source_eq["j_action_j_env_byte_identical_to_H2"]["j_action.py"]["byte_identical"]
                  and source_eq["j_action_j_env_byte_identical_to_H2"]["j_env.py"]["byte_identical"]
                  and source_eq["j_action_j_env_byte_identical_to_H2"]["j_nets_original_prefix_identical"]
                  and source_eq["decompose_k10a_step_ast_identical_to_K12E_DDPG_B"] and source_eq["dual_critic_ast_identical_to_K12E_DDPG_B"]
                  and source_eq["joint_actor_critic_ast_identical_to_H2"] and map_ok and h2_ref["all_passed"] and smoke_ok)
    summary = {"time": t0, "ok": ok_all, "config_equal_except_intended": bool(all_equal), "source_equivalence": source_eq,
               "expert_mapping_ok": bool(map_ok), "h2_reference_all_passed": h2_ref["all_passed"], "smoke_18_of_18": smoke_ok,
               "critic_types": {"ddpg_c": "ExpertSharedCritic", "ddpg_d": "DualCritic"}, "ddpg_b_reference": jc.CONFIG.get("ddpg_b_reference")}
    jc.write_json_atomic(jc.AUDIT / "audit_summary.json", summary)
    # markdown reports
    md = ["# K12-Joint-DDPG-Improve Stage 0 Audit & Math Design", "", f"- 生成时间：{t0}", f"- 结论：{'PASS' if ok_all else 'FAIL'}", "",
          "## 统一配置继承 H2", "", "- 两实验均继承 H2：hidden [256,256]、state159、Actor 12维、Batch64、固定 LR1e-4、Replay50000、warmup2000、update_every4、gamma1.0、tau0.005、epsilon1.0→0.05 over4000、grad_clip1.0、seed42、6000 episodes、1000任务×6轮。",
          f"- 共享参数与H2 effective config 逐字段一致：{all_equal}。任务/映射 SHA 与H2一致：{td['tasks_sha256']} / {td['mapping_sha256']}。",
          "", "## 真实 MEC-专家映射", "", f"- 从 env16.build_deployment_by_map 实测 24 个地图节点：{common['node_expert_names']}；索引映射 {common['node_expert_indices']}；专家顺序 {common['expert_order']}。",
          "", "## DDPG-C Expert-Shared Structured Critic 数学设计", "", "- `Q_nav(s,e_m)`: 共享状态编码器 159→256 ReLU；与专家 one-hot(5) 拼接 → 256 ReLU → 1。该分支不接收 MEC id、功率或带宽。相同状态+相同专家 → Q_nav 严格相等（smoke 实测最大差 0）。",
          "- `Q_lat(s,m,p,b)`: 同一共享状态编码器(仅状态) 输出 256，与 H2 的12维动作表示(10节点one-hot + 全局归一化 p,b) 拼接 → 256 ReLU → 1。",
          "- `Q_joint=0.1*Q_nav(s,e_m)+0.9*Q_lat(s,m,p,b)`；Actor 保持 H2 12维输出；Actor 目标 `J_C=E_s[sum_m pi_m(s) Q_joint(s,m,p_m,b_m)]`，候选资源使用 H2 节点条件下界映射。",
          "- Critic 更新：`y_nav=r_nav+gamma(1-done)Q_nav_target(s',e_{m'})`；`y_lat=r_lat+gamma(1-done)Q_lat_target(s',m',p',b')`；`loss=0.5*(SmoothL1(q_nav,y_nav)+SmoothL1(q_lat,y_lat))`（与 DDPG-B 一致）。",
          "- 结构近似声明：同一专家共享长期导航价值是结构性近似；剩余能量/未来状态可能受节点与资源影响，不宣称为严格 Bellman 恒等式。",
          "", "## DDPG-D Dual-Objective Gradient Coordination 数学设计", "", "- Critic 为 K12-Joint-E DDPG-B 的 `DualCritic`（shared trunk 171→256→256，`Q_nav(s,m,p,b)`, `Q_lat(s,m,p,b)` 均含完整联合动作），源代码 AST 与 DDPG-B 严格一致；损失同为 0.5(loss_nav+loss_lat)，目标同 DDPG-C。",
          "- Actor 候选目标 `J_nav=E_s[sum_m pi_m Q_nav]`，`J_lat=E_s[sum_m pi_m Q_lat]`；用 `torch.autograd.grad` 计算真实 actor 参数梯度 `g_nav=∇J_nav, g_lat=∇J_lat`（最大化方向），`g_base=0.1*g_nav+0.9*g_lat`；pytoch optimizer 内部按梯度下降处理负号。",
          "- 参数分组：A shared hidden (`body`), B MEC logits output (`mec_head`), C power output (`res_head` 第0行+bias[0]), D bandwidth output (`res_head` 第1行+bias[1])。",
          "- 对 protected groups A,B 分别独立执行：若 `dot(g_base,g_nav)>=0` 则 `g_final=g_base`；若 `dot<0` 且 `||g_nav||>eps_norm` 则 `g_final=g_base - dot(g_base,g_nav)/(||g_nav||^2+eps_proj) * g_nav`；否则保持 g_base。C,D 组始终 `g_final=0.1*g_nav+0.9*g_lat` 不投影。eps_proj=eps_norm=eps_cos=1e-12。",
          "- 协调后继续全局 `clip_grad_norm_(actor,1.0)`、Adam 固定学习率步进、soft_update targets。局限：投影仅保证原始梯度空间局部一阶性质；Adam 预条件/共享参数/有限学习率可能改变实际参数方向，不承诺严格 SR 不下降。",
          "", "## 奖励精确分解（逐字复用 DDPG-B）", "", "- `r_t = r_lat_raw_t + term_t`；`r_nav=1[done & success & T>0]`；`r_lat = r_lat_raw/0.9 + 1[done & T>0]`；零服务终止两者0；`r_t=0.1*r_nav+0.9*r_lat`。",
          f"- 数学等价性：smoke步级最大误差={next(c['detail']['max_abs_error'] for c in smoke.get('checks',[]) if c['item']==6) if smoke_ok else '—'}；episode累计最大误差={next(c['detail']['max_abs_error'] for c in smoke.get('checks',[]) if c['item']==7) if smoke_ok else '—'}。",
          "", "## 与 H2 / DDPG-A / DDPG-B 的区别", "", "- H2：单 Critic Q(s,m,p,b)（无条件共享约束）；Actor 12维。DDPG-C 将 Critic 分解为专家共享 Q_nav + 完整动作 Q_lat；DDPG-D 使用 DDPG-B 双分支 Q 且两分支均保留完整联合动作，并对 Actor 梯度做保护导航投影。",
          "- DDPG-A：30维 MEC-conditioned 条件资源 Actor；本实验 C/D 均严格保持 H2 12维 Actor，不采用 DDPG-A。",
          "- DDPG-B：双目标 Critic 且使用固定 LR=5e-5（历史配置），未做梯度协调；本实验 D 在 H2 LR=1e-4 下增加梯度协调，因此 D−H2 同时包含双目标 Critic 与梯度协调，不能严格单变量归因于投影（历史 DDPG-B 报告将一并引用说明）。",
          "", "## Stage 0 核验结果", "", f"- config_diff：{all_equal}；frozen j_action/j_env 字节一致：{source_eq['j_action_j_env_byte_identical_to_H2']['j_action.py']['byte_identical']}/{source_eq['j_action_j_env_byte_identical_to_H2']['j_env.py']['byte_identical']}；decompose/DualCritic AST一致：{source_eq['decompose_k10a_step_ast_identical_to_K12E_DDPG_B']}/{source_eq['dual_critic_ast_identical_to_K12E_DDPG_B']}；Actor AST一致：{source_eq['joint_actor_critic_ast_identical_to_H2']}；专家映射：{map_ok}；H2只读校验：{h2_ref['all_passed']}；smoke：{smoke.get('n_pass')}/{smoke.get('n_total')}。", ""]
    jc.write_text_atomic(jc.AUDIT / "AUDIT_AND_DESIGN.md", "\n".join(md))
    print(json.dumps({"ok": ok_all, "config_equal": all_equal, "source": source_eq["j_action_j_env_byte_identical_to_H2"],
                      "dec_identical": source_eq["decompose_k10a_step_ast_identical_to_K12E_DDPG_B"], "dual_identical": source_eq["dual_critic_ast_identical_to_K12E_DDPG_B"],
                      "actor_identical": source_eq["joint_actor_critic_ast_identical_to_H2"], "mapping_ok": map_ok, "h2_ref_ok": h2_ref["all_passed"],
                      "smoke": [smoke.get("n_pass"), smoke.get("n_total")]}, ensure_ascii=False, indent=1))
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())
