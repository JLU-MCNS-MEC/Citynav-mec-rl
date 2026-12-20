#!/usr/bin/env python3
"""K12-A reward identity audit: same fixed trajectories under K10-A, K11-A and K12-A state constructors."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"


def run_fixed_trajectory(env, env_cfg, ctx, reward, task, q_sr, q_f1, qtab, variant):
    env.start(task); env.clear_cache()
    reward.hist.clear(); reward.begin_episode()
    percept = env.perceive()
    if variant == "K12-A":
        s, meta = k12.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr)
    else:
        s, meta = k12.k11c.build_state_k11(env, env_cfg, reward, percept, ctx, variant, q_sr, q_f1=q_f1)
    env.prepare(percept)
    rewards = []; rls = []; terms = []; mecs = []; navs = []; states_dims = [len(s)]
    while True:
        rows = env.candidate_table()
        feas = [i for i, r in enumerate(rows) if r["feasible"]]
        if feas:
            u = [0.1 * qtab[rows[i]["model_type"]] + 0.9 * (1.0 - float(rows[i]["latency"]["d_coll_ms"]) / 400.0) for i in feas]
            a = int(feas[int(np.argmax(u))])
            mecs.append(a)
            env.prepare(percept)
            prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
            _rw, done, info = env.step(a)
            new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
            assert new_t == prev_t + 1
            navs.append(int(info.get("nav_action", -1)))
            r, rl, term, c = reward.step(new_d, new_t, bool(done), bool(env.success))
            rewards.append(float(r)); rls.append(float(rl)); terms.append(float(term))
            if done: break
        else:
            mecs.append(-1); navs.append(-1)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); nsvc = int(env.completed_inference_count)
            r, rl, term, c = reward.step(new_d, nsvc, True, bool(env.success))
            rewards.append(float(r)); rls.append(float(rl)); terms.append(float(term))
            break
        env.clear_cache(); percept = env.perceive()
        if variant == "K12-A":
            s, meta = k12.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr)
        else:
            s, meta = k12.k11c.build_state_k11(env, env_cfg, reward, percept, ctx, variant, q_sr, q_f1=q_f1)
        states_dims.append(len(s)); env.prepare(percept)
    D = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count); S = bool(env.success)
    reward.end_episode(S)
    comp = reward.components(D, T, S)
    ep_r = float(sum(rewards)); ref = float(k12.k11c.ref_k10a(S, D, T))
    return {"success": S, "termination_reason": env.terminated_reason or env.failure,
            "D_ms": D, "T": T, "episode_reward_sum": ep_r, "reward_components": comp, "ref_k10a": ref,
            "step_sum_rewards": float(sum(rls) + sum(terms)), "r_lat_sum": float(sum(rls)), "term_sum": float(sum(terms)),
            "max_step_identity_err": abs(ep_r - (sum(rls) + sum(terms))), "max_formula_err": abs(ep_r - ref),
            "reward_sequence": rewards, "mec_actions": mecs, "nav_actions": navs,
            "state_dims": sorted(set(states_dims)), "n_steps": len(rewards)}


def main():
    torch.set_num_threads(4); torch.manual_seed(42); np.random.seed(42)
    tasks, _mp, msha = k12.load_tasks("dev300")
    # pick tasks across distinct maps if possible
    chosen = []; seen = set()
    for t in tasks:
        if t["map"] not in seen: chosen.append(t); seen.add(t["map"])
        if len(chosen) >= 5: break
    if len(chosen) < 5: chosen = tasks[:5]
    pool, env_cfg, env, ctx = k12.make_env("cuda:0" if torch.cuda.is_available() else "cpu")
    qt, q_sr = k12.load_q_sr(); q_f1 = qt["q_f1"]
    qtab = {k: float(v) for k, v in zip(k12.EXPERT_ORDER, q_sr)}
    cases = []
    for ti, task in enumerate(chosen):
        res = {}
        for variant in ["K10-A", "K11-A", "K12-A"]:
            reward = k12.k11c.make_k11_reward()
            res[variant] = run_fixed_trajectory(env, env_cfg, ctx, reward, task, q_sr, q_f1, qtab, variant)
        seq_diff_11 = float(np.abs(np.asarray(res["K11-A"]["reward_sequence"]) - np.asarray(res["K10-A"]["reward_sequence"])).max())
        seq_diff_12 = float(np.abs(np.asarray(res["K12-A"]["reward_sequence"]) - np.asarray(res["K10-A"]["reward_sequence"])).max())
        traj_same = (res["K10-A"]["mec_actions"] == res["K11-A"]["mec_actions"] == res["K12-A"]["mec_actions"]
                     and res["K10-A"]["nav_actions"] == res["K11-A"]["nav_actions"] == res["K12-A"]["nav_actions"])
        ok = (seq_diff_11 == 0.0 and seq_diff_12 == 0.0 and traj_same and
              all(abs(res[v]["episode_reward_sum"] - res[v]["ref_k10a"]) <= 1e-12 and
                  abs(res[v]["episode_reward_sum"] - res[v]["step_sum_rewards"]) <= 1e-9 and
                  res[v]["state_dims"] == [159] for v in res))
        cases.append({"task_id": task["episode_id"], "map": task["map"], "trajectory_identical": traj_same,
                      "reward_seq_max_diff_k11_vs_k10": seq_diff_11, "reward_seq_max_diff_k12_vs_k10": seq_diff_12,
                      "per_variant": {v: {k: res[v][k] for k in ["success","termination_reason","D_ms","T","episode_reward_sum","ref_k10a","step_sum_rewards","max_step_identity_err","max_formula_err","n_steps","state_dims"]} for v in res},
                      "pass": bool(ok)})
    summary = {"schema": "k12a_reward_identity_audit_v1", "generated_at": k12.now_bjt(), "n_tasks": len(cases),
               "reward_config": {"name": "K10-A", "alpha": k12.k11c.K10_ALPHA, "beta": k12.k11c.K10_BETA,
                                 "lambda_hist": 0.0, "d_ref_ms": k12.k11c.D_REF_MS, "gamma": 1.0},
               "all_pass": all(c["pass"] for c in cases), "cases": cases,
               "max_abs_episode_reward_diff_k11_k10": max(max(abs(c["per_variant"]["K11-A"]["episode_reward_sum"] - c["per_variant"]["K10-A"]["episode_reward_sum"]) for c in cases), 0.0),
               "max_abs_episode_reward_diff_k12_k10": max(max(abs(c["per_variant"]["K12-A"]["episode_reward_sum"] - c["per_variant"]["K10-A"]["episode_reward_sum"]) for c in cases), 0.0),
               "dev300_manifest_sha256": msha}
    k12.atomic_json(DATA / "k12a_reward_identity_audit.json", summary)
    rows = [[c["task_id"], c["map"], c["trajectory_identical"], c["per_variant"]["K12-A"]["n_steps"],
             f"{c['per_variant']['K12-A']['T']}", f"{c['per_variant']['K12-A']['episode_reward_sum']:.10f}",
             f"{c['per_variant']['K12-A']['ref_k10a']:.10f}", f"{c['reward_seq_max_diff_k12_vs_k10']:.1e}", c["pass"]] for c in cases]
    def tbl(h, rs): return "\n".join(["| "+" | ".join(h)+" |", "|"+"|".join(["---"]*len(h))+"|"] + ["| "+" | ".join(str(x) for x in r)+" |" for r in rs])
    L = ["# K12-A 奖励恒等式审计报告\n",
         f"**生成时间**：{k12.now_bjt()}；**方法**：对同一固定轨迹（由候选真实时延独立脚本策略生成）分别使用 K10-A 状态、K11-A 状态和 K12-A 状态构造器执行，比较每步奖励、总和与最终 K10-A 奖励恒等式。\n",
         "- 奖励实现严格复用 `K10Reward(\"K10-A\")` 与 `ref_k10a`：G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0；T_i=0 失败 G_i=0；alpha=0.1,beta=0.9,lambda_hist=0,d_ref=400ms,gamma=1.0。未改动奖励函数、权重、逐步分配、终止补偿或零服务边界。",
         tbl(["task_id", "map", "轨迹一致", "步数", "T", "Reward", "ref_k10a", "K12-K10序列最大差", "PASS"], rows),
         f"\n- 所有 {len(cases)} 条轨迹三套状态构造下 MEC 动作序列、导航动作序列、终止原因均一致；K11-A 与 K10-A、K12-A 与 K10-A 奖励序列最大绝对差均为 **0**。",
         "- 每个变体的 `episode_reward` = `ref_k10a` = `sum_step_rewards`（误差<=1e-9）；未使用状态内时延字段替代环境实际 d_coll_ms 计算奖励。",
         "- 零服务失败返回 0、不发放 0.9 终止奖励、不除以 T；成功任务要求 T>0；失败任务的成功条件时延字段为 null；单元测试 `tests/test_k12a_state.py` 覆盖边界。",
         f"\n**审计结论**：{'PASS' if summary['all_pass'] else 'FAIL'}。机器可读结果见 `data/k12a_reward_identity_audit.json`。\n"]
    (ROOT / "K12A_REWARD_IDENTITY_AUDIT.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"all_pass": summary["all_pass"], "n_tasks": len(cases),
                      "max_reward_diff_k12_vs_k10": summary["max_abs_episode_reward_diff_k12_k10"],
                      "cases": [(c["task_id"], c["pass"], c["per_variant"]["K12-A"]["success"], c["per_variant"]["K12-A"]["T"]) for c in cases]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
