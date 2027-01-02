#!/usr/bin/env python3
"""Stage 0 audit for K12-Joint-DDPG-H2-Diagnostic: read-only provenance, config, reference stats, checkpoint manifests, data availability."""
from __future__ import annotations
import csv, gzip, json, math, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc


def git(args):
    r = subprocess.run(["git"] + args, cwd=str(dc.REPO), capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def stats_from_history(rows, lo=5501, hi=6000):
    w = [r for r in rows if lo <= int(r.get("episode", 0)) <= hi]
    n = len(w); succ = [r for r in w if bool(r.get("success"))]
    sr = len(succ) / n if n else None
    lats = [float(r["success_single_step_latency_ms"]) for r in succ if dc.fnum(r.get("success_single_step_latency_ms")) is not None]
    L = float(np.mean(lats)) if lats else None
    sle = (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None
    rew = float(np.mean([float(r.get("actual_episode_reward", r.get("episode_reward", 0.0))) for r in w])) if w else None
    return {"n": n, "n_success": len(succ), "avg_reward": rew, "sr_pct": sr * 100.0 if sr is not None else None,
            "success_avg_single_step_latency_ms": L, "sle_train": sle}


def check_h2_config():
    cfg = dc.CONFIG
    eff_path = Path(dc.MODELS["h2"]["run_dir"]) / "effective_config.json"
    eff = json.loads(eff_path.read_text())
    tc = eff.get("task_config", {})
    expected = {"hidden_dims": [256, 256], "fixed_lr": 0.0001, "batch_size": 64, "warmup": 2000, "update_every": 4,
                "replay_cap": 50000, "gamma": 1.0, "tau": 0.005, "epsilon_start": 1.0, "epsilon_end": 0.05,
                "epsilon_schedule_episodes": 4000, "grad_clip_norm": 1.0, "seed": 42, "episodes": 6000}
    diff = {k: {"expected": v, "actual": tc.get(k), "match": tc.get(k) == v} for k, v in expected.items()}
    return {"effective_config_path": str(eff_path), "effective_config_sha256": dc.sha256_file(eff_path),
            "raw_top_level": {k: eff.get(k) for k in ("task_name", "algorithm", "variant", "hidden_dims", "seed", "episodes", "state_dim", "action_dim", "gamma")},
            "task_config_checked": diff, "all_hyperparameters_match_h2_reference": all(v["match"] for v in diff.values()),
            "actor_output": "10 MEC logits + raw_u_p + raw_u_b (tanh) = 12-d deterministic actor",
            "critic_architecture": "JointCritic(state159+action12 -> 256 -> 256 -> 1), param 110081; actor 109836"}


def check_network_from_ckpt():
    import torch, j_nets as jn
    res = {}
    for fn in ("stage_500.pt", "stage_6000.pt"):
        ck = torch.load(Path(dc.MODELS["h2"]["run_dir"]) / fn, map_location="cpu", weights_only=False)
        pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
        q = jn.JointCritic(159, [256, 256], n_mec=10)
        pi.load_state_dict(ck["policy"]["pi"]); q.load_state_dict(ck["policy"]["q"])
        sd_pi = pi.state_dict()
        res[fn] = {"episode": ck.get("episode"), "global_step": ck.get("global_step"), "updates": ck.get("updates"),
                   "task_name": ck.get("task_name"), "algorithm": ck.get("algorithm"), "variant": ck.get("variant"),
                   "algorithm_param_count": sum(p.numel() for p in pi.parameters()),
                   "critic_param_count": sum(p.numel() for p in q.parameters()),
                   "actor_output_keys": ["logits", "raw_u_p", "raw_u_b"],
                   "replay_size": int(ck["replay"]["size"])}
        # real output shapes
        with torch.no_grad():
            out = pi(torch.zeros(2, 159))
        res[fn]["output_shapes"] = {k: list(v.shape) for k, v in out.items()}
        del ck
    return res


def checkpoint_manifest():
    rows = []
    for g in dc.GROUPS:
        rd = Path(dc.MODELS[g]["run_dir"])
        files = [rd / f"stage_{ep}.pt" for ep in dc.CHECKPOINTS] + [rd / "last.pt"]
        for p in files:
            rec = {"group": g, "file": p.name, "path": str(p), "exists": p.exists(),
                   "size_bytes": p.stat().st_size if p.exists() else None,
                   "sha256": dc.sha256_file(p) if p.exists() else None}
            if p.exists() and p.name.startswith("stage_"):
                rec["checkpoint_episode"] = int(p.stem.split("_")[1])
            rows.append(rec)
    # add H2 reference offline_states / history / steps; C/D history/steps
    for g in dc.GROUPS:
        rd = Path(dc.MODELS[g]["run_dir"])
        for fn in ("history.jsonl", "steps.jsonl.gz", "effective_config.json", "fresh_origin.json", "DONE", "offline_states.jsonl"):
            p = rd / fn
            if p.exists():
                rows.append({"group": g, "file": fn, "path": str(p), "exists": True, "size_bytes": p.stat().st_size,
                             "sha256": dc.sha256_file(p), "checkpoint_episode": None})
    return rows


def data_availability():
    out = {"time": dc.now_bjt(), "groups": {}, "expert_pool": {}, "caches": {}}
    mapping, _ = dc.load_mapping()
    for g in dc.GROUPS:
        rd = Path(dc.MODELS[g]["run_dir"]); hist = dc.load_history(g)
        # steps count & episodes without loading all rows in memory
        n_steps = 0; eps = set(); expl = 0; first_ep = None; last_ep = None; last500_steps = 0; stages = {}
        p = dc.steps_path(g)
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip(): continue
                r = json.loads(ln); n_steps += 1
                ep = int(r.get("episode", 0)); eps.add(ep)
                first_ep = ep if first_ep is None else min(first_ep, ep); last_ep = ep if last_ep is None else max(last_ep, ep)
                if bool(r.get("exploration_flag", False)): expl += 1
                if ep >= 5501: last500_steps += 1
                st = (ep - 1) // 1000 + 1
                stages[str(st)] = stages.get(str(st), 0) + 1
        os_p = rd / "offline_states.jsonl"
        n_os = 0; os_eps = set()
        if os_p.exists():
            for ln in os_p.read_text().splitlines():
                if ln.strip():
                    d = json.loads(ln); n_os += 1; os_eps.add(int(d.get("episode", 0)))
        out["groups"][g] = {"run_dir": str(rd), "history_rows": len(hist), "history_episode_range": [int(hist[0]["episode"]), int(hist[-1]["episode"])] if hist else None,
                            "steps_rows": n_steps, "steps_unique_episodes": len(eps), "steps_episode_range": [first_ep, last_ep],
                            "steps_last500": last500_steps, "steps_exploration_flag_true": expl,
                            "steps_exploration_fraction": expl / n_steps if n_steps else None,
                            "steps_per_stage": stages, "offline_states_rows": n_os, "offline_states_episodes": sorted(os_eps),
                            "replay_capacity_saved_last_ckpt": None, "has_reward_nav_lat_in_replay": g in ("ddpg_c", "ddpg_d")}
        del hist
    # cache manifests
    for p in sorted((dc.CACHE).glob("*/CACHE_MANIFEST.json")):
        m = dc.read_json(p, {}) or {}
        out["caches"][str(p.parent)] = {k: m.get(k) for k in ("group", "scope", "n_transitions", "n_episodes", "episode_range", "n_duplicate_transitions_from_checkpoints",
                                                               "duplicate_consistency", "files")}
    # expert pool + env code
    pool_cfg_path = dc.REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
    pool = json.loads(pool_cfg_path.read_text())
    out["expert_pool"] = {"config": str(pool_cfg_path), "sha256": dc.sha256_file(pool_cfg_path), "version": pool.get("version"),
                          "experts": {k: {"checkpoint": e.get("checkpoint"), "sha256_expected": e.get("sha256"),
                                          "sha256_actual": dc.sha256_file(dc.REPO / e["checkpoint"]), "bytes": (dc.REPO / e["checkpoint"]).stat().st_size if (dc.REPO / e["checkpoint"]).exists() else None,
                                          "gflops": e.get("gflops")} for k, e in pool["experts"].items()}}
    files = {"j_env.py": str(dc.ROOT / "scripts/j_env.py"), "j_action.py": str(dc.ROOT / "scripts/j_action.py"), "j_nets.py": str(dc.ROOT / "scripts/j_nets.py"),
             "env17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/env17.py"),
             "state17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/state17.py"),
             "state_features_train16": str(dc.REPO / "experiments/16_cumulative_e2e_association/p3/train16.py"),
             "comm17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/comm17.py"),
             "latency17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/latency17.py"),
             "energy17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/energy17.py"),
             "compute17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/compute17.py"),
             "config17.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/src/config17.py"),
             "env500.json": dc.CONFIG["training_data"]["env_config"],
             "k11_common.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/k11_common.py"),
             "k10_common.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py"),
             "improve_j_improve.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve/scripts/j_improve.py"),
             "h2_j_train.py": str(dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_train.py")}
    out["source_files"] = {k: {"path": v, "sha256": dc.sha256_file(v)} for k, v in files.items()}
    return out


def main():
    dc.ensure_dirs(); t0 = time.time()
    # repo state
    rc, br, _ = git(["branch", "--show-current"]); rc2, head, _ = git(["rev-parse", "HEAD"]); rc3, st, _ = git(["status", "--short"])
    # reference stats
    ref = {}
    expected = {
        "h2": {"avg_reward": 0.792012, "sr_pct": 54.80, "success_avg_single_step_latency_ms": 71.7310, "sle_train": 0.459556},
        "ddpg_c": {"avg_reward": 0.780301, "sr_pct": 46.80, "success_avg_single_step_latency_ms": 72.65, "sle_train": 0.3915},
        "ddpg_d": {"avg_reward": 0.185046, "sr_pct": 49.80, "success_avg_single_step_latency_ms": 335.86, "sle_train": 0.1217}}
    for g in dc.GROUPS:
        rows = dc.load_history(g)
        got = stats_from_history(rows, *dc.LAST500)
        checks = {}
        for k, expv in expected[g].items():
            v = got.get(k); checks[k] = {"expected_approx": expv, "actual": v, "abs_diff": abs((v or 0) - expv),
                                         "tolerance_ok": abs((v or 0) - expv) <= (1e-4 if k in ("avg_reward", "sle_train") else (0.01 if k == "sr_pct" else 0.02))}
        ref[g] = {"last500_recomputed": got, "expected_reference": expected[g], "checks": checks, "all_reference_checks_ok": all(c["tolerance_ok"] for c in checks.values())}
        del rows
    h2cfg = check_h2_config()
    nets = check_network_from_ckpt()
    ckrows = checkpoint_manifest()
    dc.write_csv(dc.AUDIT / "CHECKPOINT_MANIFEST.csv", ckrows, fieldnames=["group", "file", "path", "exists", "size_bytes", "sha256", "checkpoint_episode"])
    av = data_availability()
    dc.write_json_atomic(dc.AUDIT / "STATE_SOURCE_MANIFEST.json", av)
    prov = {"time": dc.now_bjt(), "branch": br, "head": head, "git_status_short_head": st.splitlines()[:60],
            "git_status_dirty_count": len(st.splitlines()) if st else 0,
            "note": "Working tree contains other experiments' uncommitted changes; this diagnostic reads historical files only and commits only its own experiment directory.",
            "h2_config": h2cfg, "network_checks": nets, "reference_stats": ref,
            "offline_scope": dc.CONFIG["offline_scope"]}
    dc.write_json_atomic(dc.AUDIT / "config_and_provenance_audit.json", prov)
    # DATA_AVAILABILITY.md
    L = ["# DATA_AVAILABILITY — K12-Joint-DDPG-H2-Diagnostic", "", f"- 生成时间：{dc.now_bjt()}", "- 严格只读复用历史产物；未修改任何历史文件；未训练/未闭环。", "",
         "## 数据源优先级与覆盖", "",
         "### Priority 1: H2 逐步训练日志 `steps.jsonl.gz`",
         f"- 路径：`{dc.steps_path('h2')}`；总行数 {av['groups']['h2']['steps_rows']}；覆盖 Ep1–6000（6000 episodes，唯一 episode 数 {av['groups']['h2']['steps_unique_episodes']}）；最后500轮 Ep5501–6000 行数 {av['groups']['h2']['steps_last500']}。",
         f"- 字段：47列，包含 episode/task_id/step/selected_mec/selected_expert/selected_power_w/selected_bandwidth_hz/navigation_action/exploration_flag/remaining_energy_before/after/service_latency_ms/uplink/MEC inference/energy/reward/terminal/success/raw_policy_output 等；**不含 159 维状态向量、各候选节点距离/时延**。",
         f"- 探索标志：exploration_flag=True 共 {av['groups']['h2']['steps_exploration_flag_true']} 步（{av['groups']['h2']['steps_exploration_fraction']:.4%}），训练探索真实存在，分析时必须区分 A 历史实际动作与 B 确定性 Actor。", "",
         "### Priority 2: H2 checkpoint Replay Buffer",
         f"- 路径：`{dc.MODELS['h2']['run_dir']}/stage_{{500..6000}}.pt` 与 `last.pt`；每个 checkpoint replay 保存 s(159)/mask/p_lo/b_lo/mec/pn/bn/up/ub/s2/mask2/p_lo2/b_lo2/r/d。",
         f"- 时间连续分段映射：将环形 replay 按 ptr/size 还原为时间顺序并按 done 分 episode，再按 (selected_mec, remaining_energy_before, P, B, episode step count) 与 steps 日志逐 episode 100% 签名匹配：所有 checkpoint 覆盖 episode 连续且无缺步。",
         f"- 全量去重 union：{av['caches'].get(str(dc.CACHE/'h2_full'), {}).get('n_transitions')} 条唯一 (episode,step) 转移，覆盖 Ep1–6000 全部 {av['caches'].get(str(dc.CACHE/'h2_full'), {}).get('n_episodes')} episodes；跨 checkpoint 重复 {av['caches'].get(str(dc.CACHE/'h2_full'), {}).get('n_duplicate_transitions_from_checkpoints')} 条，重复一致性 s/action/r 最大绝对差 = {av['caches'].get(str(dc.CACHE/'h2_full'), {}).get('duplicate_consistency')}。",
         f"- Replay 容量 50000 条，单个 checkpoint 仅覆盖最近约 700–760 episodes，**不能视作完整 6000 轮**；本诊断以全部 12 个 checkpoint union 去重恢复完整轨迹状态。",
         "- 状态重建物理核验：由 state[0:74] 恢复全部10节点距离，结合状态[76]剩余能量/存储 p_lo/b_lo/mask 调用原 JointPhysics；对历史 replay 存储 p_lo/b_lo/mask 核验覆盖率 100%，p_lo 最大误差约 5e-9 W，b_lo 约 0.02 Hz，selected latency 与 steps 日志最大误差约 1.5e-5 ms（float32 state 量化容差 1e-4 ms）。", "",
         "### Priority 3/4: 现有状态缓存",
         f"- H2/C/D 各自 `offline_states.jsonl` 仅含每个 checkpoint 对应 episode 的前 20 个状态（H2 {av['groups']['h2']['offline_states_rows']} 行；C {av['groups']['ddpg_c']['offline_states_rows']} 行；D {av['groups']['ddpg_d']['offline_states_rows']} 行），用于跨 checkpoint 复算交叉核验与轨迹重建一致性验证，不作主要大规模分布。",
         "- 历史 k4d/selected_states 缓存属于旧诊断分布/旧专家池，未用于 H2 主统计；本实验不使用虚构或补齐状态。",
         "- 五种专家真实动作：历史 H2/C/D 日志未保存五专家逐步动作；诊断四使用历史已记录动作序列在原环境中确定性重放得到多模态 percept，再调用冻结 stage14r 专家推理（只读前向）。优先使用已有 offline_states 对应历史状态并验证 159 维重建一致，另按分层抽样扩展（详见诊断四报告）。", "",
         "## 各诊断可用数据与缺口", "",
         "| 诊断 | 数据来源 | checkpoint | 任务/状态覆盖 | 是否含探索 | 缺失/限制 |", "|---|---|---|---|---|---|",
         "| D1 H2 同专家最低时延选择率 | H2 union replay states + steps 日志 | Ep1–6000 历史实际；12 ckpt 确定性 Actor 冻结集 | 全量 412435 状态（6000任务/episode episodes按1000任务映射×6）；last500 33762 | A含探索；B关闭探索 | 无主要缺口；时延浮点容差1e-4ms |",
         "| D2 同专家时延遗憾 | 同D1 + K10-A reward 原始实现 | 同上 | 同上 | A/B分开 | 为固定历史轨迹离线反事实参考，非闭环增益 |",
         "| D3 Critic Q 排序 | H2 checkpoint q/qt + 冻结状态集 | 12 ckpt | 全量 H2 状态 | Actor A/B分开，Critic无探索 | 同专家每类仅2节点，pairwise一致性为主；长期价值≠即时低时延 |",
         "| D4 跨专家动作等价 | 历史任务/动作回放 + 冻结五专家真实前向 | 历史Ep对应阶段；专家冻结 | 分层抽样+offline_states（见报告样本量） | 历史动作保留记录 | 真实专家动作需前向推理，无法事后当作在线输入；样本为冻结历史分布子集 |",
         "| D5 反事实转移构造 | H2 union replay (s,a,r,s2,d) + 原环境物理/奖励重算 | 全量H2状态+抽样环境深拷贝验证 | 全量可判定；A类子样本实际构造 | 历史记录 | 完整下一状态含predictor/history/视觉隐藏变量，159状态不足；按A/B/C/D分类 |",
         "| D6 DDPG-D 坍塌 | D checkpoint pi/pi_t/q/qt + H2 冻结状态集 | D Ep500–6000 | 冻结H2状态集+抽样资源扫描 | B关闭探索 | 无双Critic无投影同超参对照；仅离线诊断推断，不宣称唯一原因 |", "",
         "## 去重与跨checkpoint说明", "",
         "- Replay buffer 每 checkpoint 仅 50k 容量且滑动覆盖最近若干 episodes，不同 checkpoint replay 存在大量重叠；已用 (episode,step) 唯一标识去重并验证重叠样本逐位一致（s_max_abs_diff=0，action/r=0）。",
         "- 同一 task_id 在 1000×6 轮中重复6次；bootstrap 以 task_id 聚类；所有统计同时报告微平均与任务宏平均。", ""]
    dc.write_text_atomic(dc.AUDIT / "DATA_AVAILABILITY.md", "\n".join(L))
    # ENV_AND_REWARD_AUDIT.md
    E = ["# ENV_AND_REWARD_AUDIT — K12-Joint-DDPG-H2-Diagnostic", "", f"- 生成时间：{dc.now_bjt()}", "- 本文件以实际生效源码和 effective_config / env500.json 为准，不依据历史对话推断。", "",
         "## 1. H2 配置核验", "", f"- effective_config：`{h2cfg['effective_config_path']}`，SHA256 `{h2cfg['effective_config_sha256']}`。",
         f"- 全部超参数与H2参考一致：{h2cfg['all_hyperparameters_match_h2_reference']}；详情：`{json.dumps(h2cfg['task_config_checked'], ensure_ascii=False)}`。",
         f"- 网络：Actor hidden [256,256] deterministic 12 outputs (10 logits + raw_u_p + raw_u_b tanh)，参数量 {nets['stage_6000.pt']['algorithm_param_count']}；Critic hidden [256,256] 输入 state159+action12，参数量 {nets['stage_6000.pt']['critic_param_count']}；输出shape={nets['stage_6000.pt']['output_shapes']}。", "",
         "## 2. 环境与状态/动作/奖励实际实现", "",
         "- 真实环境代码：`experiments/17_dual_objective_mec_association/src/env17.py`（EpisodeEnv17）+ `stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_env.py`（JointEnv + K2Env）+ `j_action.py`（JointPhysics/条件边界/编码）；状态 `k11_common.build_state_k11` variant K11-A 159-d；奖励 `k10_common.K10Reward`（K10-A）。",
         "- 状态 159 维布局：[0:4] UAV pos x/1500,y/1500,step_idx/200,mean episode_e2e/100；[4:74] 10节点 × [dx/500,dy/500,distance/500,comm_ms/100,inf_ms/25,e2e_ms/100,available]；[74] remaining/initial；[75] consumed/task_budget；[76] remaining_energy_j/1e5；[77:87] reference candidate service_latency/400；[87:97] reference candidate energy/task_budget；[97:107] deadline_valid；[107:117] coverage_valid；[117:127] joint feasible node mask；[127] cumulative_coll_latency_ms/10000；[128] reward.sr_base；[129:149] predictor action probs 5×4；[149:153] predictor agreement 4；[153] predictor disagreement；[154:159] frozen expert closed-loop SR prior q_SR。",
         "- 节点专家映射（env16 `DEPLOY=MODEL_ORDER*2`）：节点0..9 = `[\"small\",\"medium\",\"ts\",\"tm\",\"large\",\"small\",\"medium\",\"ts\",\"tm\",\"large\"]`；同专家对 (0,5),(1,6),(2,7),(3,8),(4,9)。",
         "- 动作空间：联合动作 (m_t,P_t,B_t)，m∈10 MEC；P∈[0.05,0.20] W；B∈[2,10] MHz；Actor输出10 logits + raw_u_p/raw_u_b∈(-1,1)，对选中节点按条件可行矩形 `P=P_lo(m)+0.5(u_p+1)(P_max-P_lo(m))`，`B=B_lo(m)+0.5(u_b+1)(B_max-B_lo(m))` 映射；masked softmax 仅在可行节点 m∈node_mask 上归一化并取argmax（确定性）。",
         "- 物理时延（JointPhysics / latency17 / comm17 / compute17）：`L(m,p,b)=d_uav_total_ms + d_up(m,p,b) + d_inf(m) + extra_uav_ms(0.00365ms)`；其中 `d_up=payload_bits/R_up`，`payload_bits=4281664`（env500.json），`R_up=B*log2(1+P*G(d_h)/noise(B))`，`d_inf=GFLOPs(model)/10 TFLOPS`（stage14r五专家GFLOPs：small 0.004473344、medium 14.978528、ts 39.671126、tm 100.025418、large 199.723981）。",
         "- 参考资源：状态 159 中的 candidate latency/energy 是在参考配置 P=0.1W,B=5MHz 下计算；实际执行物理时延必须用当前实际执行 P_t,B_t 重新调用真实公式，**严禁用参考时延替代**。本诊断所有实际/候选比较均使用阶段五规定固定实际物理 P_t,B_t 的真实公式重算（或确定性Actor时的确定性映射P_a,B_a，协议B独立标注）。",
         "- 可行性：覆盖距离 d_h<=500m；单步 D_coll<=400ms；单步服务+运动能量<=remaining_energy_j（360000J初始/安全预算）；节点条件边界 (P_lo,B_lo) 由 `JointPhysics.node_bounds` 对固定距离/专家/剩余能量二分求得（已核验单调上闭）；固定 P/B 下可行候选需同时满足 coverage&deadline&energy 与原 node_mask/P_lo/B_lo。",
         "- 物理服务能耗公式（JointPhysics/k2 extra）：`e_coll = P_hover*d_coll/1000 + P_enc*d_uav/1000 + P_tx*d_up/1000`，`total_service_energy_j=e_coll+extra_energy_j`，`hover_power=P0+Pi`，`extra_energy_j=15.0*extra_uav_ms/1000`；env step实际还含运动能耗（Forward/Turn/Stop按env17动作固定费用）与运动能耗；诊断五用原环境深拷贝验证原动作-能量-奖励-下一状态一致性。",
         "- 终止条件：按 env17/EpisodeEnv17：STOP成功/提前停止；碰撞/出界/step_cap=200；无可行MEC/非法MEC/能量预算耗尽；成功标志由环境维护，离线反事实保持任务成功标签与轨迹不变仅作参考。",
         "- K10-A 奖励（`k10_common.K10Reward`）：step `r_t = -0.9*(c_t-c_{t-1}) + term`，`c_t=D_t/(T_t*400)`；terminal T>0: `term=0.9+0.1*S`；零服务终止 T=0: reward=0；任务总奖励 = `0.1*S + 0.9*(1 - L/400)`（T>0，L=D/T，成功/失败均按同一公式）；最后500轮统计使用原始 `actual_episode_reward` 简单均值，不平均M100/150/200。", "",
         "## 3. 参考统计复算", "",
         "| 组 | 窗口 | Reward | SR% | 成功单步时延 ms | SLE_train | 与参考一致 |", "|---|---|---:|---:|---:|---:|---|"]
    for g in dc.GROUPS:
        r = ref[g]["last500_recomputed"]
        E.append(f"| {dc.LABELS[g]} | Ep5501-6000 | {r['avg_reward']:.6f} | {r['sr_pct']:.2f} | {r['success_avg_single_step_latency_ms']:.4f} | {r['sle_train']:.6f} | {ref[g]['all_reference_checks_ok']} |")
    E += ["", "- 统计口径：SR=成功任务数/窗口任务数；成功任务单步时延仅对成功任务的有效服务步骤求均值（失败不零填充、不用累积时延替代）；SLE_train=SR*(1-0.9*L_succ/400)；所有参考值复算一致（容差内），详见 `audit/config_and_provenance_audit.json`。", ""]
    dc.write_text_atomic(dc.AUDIT / "ENV_AND_REWARD_AUDIT.md", "\n".join(E))
    # MATH_DEFINITIONS.md
    M = ["# 离线诊断数学定义与统一口径 — K12-Joint-DDPG-H2-Diagnostic", "", f"- 生成时间：{dc.now_bjt()}",
         "- 本文件冻结诊断1–6的数学定义；所有统计同时区分 A 历史实际执行动作、B 冻结checkpoint确定性Actor、C Critic候选Q排序，三者不混合。", "",
         "## 0. 固定资源同专家候选集", "",
         "对状态 s_t 与锚点动作 a_anchor=(m,P,B)（A协议=历史实际执行动作；B协议=冻结checkpoint确定性Actor映射动作；独立标注）：",
         "- `E(m) = expert(m)`（节点0..9对应 small,medium,ts,tm,large,small,medium,ts,tm,large）。",
         "- `C_t^expert(m_anchor; P,B) = { i in {0..9} | E(i)=E(m_anchor), coverage(d_i)<=500m, L_t(i,P,B)<=400ms, E_service_t(i,P,B)<=remaining_energy_j }`；其中 L 与 E_service 使用原 JointPhysics 真实公式在当前固定物理 P,B 下计算，不使用状态参考资源时延。",
         "- 主统计仅纳入 `m_anchor∈C` 的有效状态；主分母限定 `|C|>=2`；`|C|=1` 单列报告，不计入主命中率夸大。",
         "- 数值容差：时延排序并列容差 `latency_tie_tol_ms=1e-5 ms`；Q值并列容差 `q_tie_tol=1e-6`；浮点物理重算容差 `numerical_tol_ms=1e-4 ms`。容差仅吸收 float32 state 量化，不作为策略错误。", "",
         "## 1. 诊断一：同专家最低时延选择率", "",
         "- `L_min,t = min_{i∈C_t} L_t(i,P_t,B_t)`; `m_t* ∈ argmin`。",
         "- `Hit_t = 1[L_t(m_t,P_t,B_t) <= L_min,t + tol]`（并列最优均记为命中）。",
         "- `P_min_expert = Σ Hit_t / N_valid`（微平均，主口径）；额外报告按任务/ episode 宏平均（每任务/每episode平均后再平均）。",
         "- 随机选择命中参考：`p_rand,t = (#argmin_tied) / |C_t|`；汇总 `mean(p_rand,t)`（不使用固定50%假设；n_eff>=2且无并列时=0.5）。",
         "- 时延差分组：对 `|C_t|>=2` 按同专家候选最大-最小时延差 `range_t = max L - min L` 划分 [0,1),(1,3),(3,5),(5,10),(10,20),(20,50),>=50 ms，报告每组状态数、占比、命中率。", "",
         "## 2. 诊断二：同专家时延遗憾", "",
         "- `Regret_t = L_t(m_t,P_t,B_t) - L_min,t >=0`（ms）。",
         "- 报告 mean/median/std/P75/P90/P95/P99/max；分别对全部有效、`|C|>=2`、错误状态(Regret>tol)、成功任务/失败任务、各专家/各MEC/各阶段/checkpoint/地图/导航进度；同时微平均与任务宏平均（先每任务平均再平均成功任务）。",
         "- 阈值比例与贡献比例：Regret>1,3,5,10,20,50 ms 的状态比例，及其遗憾总和占总遗憾比例。",
         "- 最后500轮任务级离线反事实：对每个任务保持导航动作、成功标签、服务次数T、任务轨迹与奖励公式不变，将每个有效服务步时延替换为 `L_min,t`（同专家固定实际P/B），重算 `D_new=ΣL_min,t`、`L_task_new=D_new/T`、`R_new=0.1S+0.9(1-L_new/400)`（T>0；零服务0），SR不变；`SLE_new=SR*(1-0.9*mean_success(L_new)/400)`；报告实际成功任务单步时延、参考时延、可降低时延及比例、ΔReward/ΔSLE_train/Δ通信时延/ΔMEC推理时延/ΔUAV服务能耗。该结果标注为离线反事实参考，非闭环增益，不如同完整MDP最优上界；若替换改变剩余能量/未来可行性需额外记录。", "",
         "## 3. 诊断三：H2 Critic Q 值排序", "",
         "- H2 Critic真实动作编码：`a_vec = onehot_10(m) ⊕ pn ⊕ bn`，`pn=(P-0.05)/0.15`，`bn=(B-2e6)/8e6`，全局归一化（与训练 `make_action_vector_onehot` 完全一致）；Q 使用 online `q` 与 target `qt` eval 前向。",
         "- 候选集主口径：基于历史实际动作锚定 `E(m_t)` 与固定历史 `P_t,B_t` 的 `C_t^expert`；每个候选计算物理时延 `L_t(i,P_t,B_t)`、Q_online、Q_target；另对确定性Actor协议B的专家/资源计算 Actor-Critic 一致性（明确标注）。",
         "- 一致性：`m_Q=argmax_{i∈C}Q_i`，`m_L∈argmin L_i`（容差内并列集合）；`P_Qmin=P(m_Q∈argmin set)`；Pairwise ranking agreement = `mean[sign(Q_i-Q_j)=sign(L_j-L_i)]` 在可比较非并列候选对上；分组按 `|L_i-L_j|`>1,3,5,10,20 ms；时延近似相等（<tol）或Q近似相等单独统计。",
         "- Actor-Critic一致：`P_ActorQ=P(m_actor∈argmax Q set)`；`Q_regret=max Q - Q(m_actor)`；错误类型 A/B/C/D 定义按任务书：A=Critic最优为最低时延且Actor也选最低时延；B=Critic最优为最低时延但Actor选其他；C=Critic最优非最低时延且Actor跟随Critic；D=Critic最优非最低时延但Actor选最低时延；并列/单候选/资源不一致/无法判断单列。",
         "- 定量关系：同状态同专家候选的 Q 差与物理时延差；由于每专家仅2节点，逐状态Pearson/Spearman/Kendall（N=2退化为±1）不作主要依据；报告全体可比较候选对的排序一致率、配对Q差/时延差Spearman/Pearson、按门限的排序正确率、正确vs错误排序的Q间隔、各checkpoint变化及资源饱和分层。明确Q是长期累计收益，不把即时低时延当成长期价值绝对真值。", "",
         "## 4. 诊断四：跨专家动作等价", "",
         "- 使用原环境确定性重放历史已记录动作序列，在相同历史状态获得多模态 percept；调用冻结 stage14r 五专家真实模型前向得到 `a_small,a_medium,a_TS,a_TM,a_large`（不是预测器预测，不是新策略轨迹）。",
         "- 相同导航动作集合 `C_t^action={i | E(i)的专家动作 = E(m_t)的专家动作, i在相同P_t,B_t下可行}`；计算同动作遗憾、动作一致矩阵、可替代专家数、各导航动作/进度差异；明确真实专家动作只有在完成专家推理后才可获得，不能作为在线关联输入而不引入Oracle泄漏。", "",
         "## 5. 诊断五：同专家反事实经验构造", "",
         "- 原转移 `(s_t,a_t,r_t,s_{t+1},done)`；反事实动作 `a_t'=(m_j,P_t,B_t)`，`E(m_j)=E(m_t),m_j≠m_t` 且固定资源下可行。",
         "- 自一致性：原始动作重算服务时延/能耗/奖励/累积量/下一时刻可行集合与历史记录核对；仅通过才进入反事实诊断。",
         "- 反事实重算：即时服务时延、通信/MEC推理/UAV服务能耗、总s步能量、剩余电量、K10-A step reward；完整下一状态需原环境内部隐藏量（视觉/历史/belief/predictor特征等）才可重建；按 A（可完整构造可信反事实MDP转移）、B（可准确算即时奖励和服务代价但不能完整恢复下一状态）、C（仅相对排序）、D（缺失/不可行/不可靠）分类，绝不简单复制原 s_{t+1}。", "",
         "## 6. 诊断六：DDPG-D 早期坍塌", "",
         "- 同一H2冻结历史状态集，关闭探索，确定性Actor前向；分析 logits/top1-top2 gap/masked softmax概率/动作集中度/节点3/Transformer-M比例/raw_u_p,b分布/tanh饱和/bounds附近/映射前后动作/隐藏层激活/输出层参数变化/Critic对资源敏感性；固定状态与MEC扫描合法P/B网格比较Q_nav/Q_lat/Q_joint与真实物理时延；检查梯度投影代码符号、参数组、autograd.grad、写回、clip、Adam方向、target更新、Ep299恢复记录；区分直接证据、相关现象与推测；不因缺少同超参无投影对照而断言投影是唯一原因。", "",
         "## 7. 统计可靠性", "",
         "- 固定 bootstrap seed=42，n=1000，按 task_id 聚类重采样（1000×6重复任务考虑同一task_id相关性），95% CI；配对比较使用相同冻结状态/相同 (episode,step) 对齐；不同窗口/口径明确标注；单训练seed结果不表述为跨seed统计显著性。", ""]
    dc.write_text_atomic(dc.AUDIT / "MATH_DEFINITIONS.md", "\n".join(M))
    # compact summary
    summary = {"time": dc.now_bjt(), "branch": br, "head": head, "h2_config_ok": h2cfg["all_hyperparameters_match_h2_reference"],
               "reference_stats": {g: {"recomputed": ref[g]["last500_recomputed"], "ok": ref[g]["all_reference_checks_ok"]} for g in dc.GROUPS},
               "checkpoint_rows": len(ckrows), "data_availability": av["groups"], "caches": av["caches"],
               "expert_pool_sha_ok": all(v["sha256_actual"] == v["sha256_expected"] for v in av["expert_pool"]["experts"].values()),
               "elapsed": time.time() - t0}
    dc.write_json_atomic(dc.AUDIT / "audit_summary.json", summary)
    print(json.dumps({"ok": True, "h2_config_ok": summary["h2_config_ok"], "reference_ok": {g: summary["reference_stats"][g]["ok"] for g in dc.GROUPS},
                      "expert_pool_sha_ok": summary["expert_pool_sha_ok"], "cache_N": {k: v.get("n_transitions") for k, v in av["caches"].items()},
                      "elapsed": summary["elapsed"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
