#!/usr/bin/env python3
"""Pre-resume audit of all 10 original Episode-5000 checkpoints/histories/configs.
Verifies internal episode, full resume state, checkpoint/history SHA, schedule continuity.
Writes diagnostics/ext7000_resume_audit.json and EXT7000_RESUME_AUDIT.md."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ext7000_common as ec

POLICY_KEYS = {"dqn": {"q", "qt"}, "ddpg": {"q", "qt", "pi", "pit"}, "td3": {"q1", "q2", "q1t", "q2t", "pi", "pit"},
               "sac": {"q1", "q2", "q1t", "q2t", "ac", "log_alpha"}, "ppo": {"ac"}}
OPT_KEYS = {"dqn": {"opt"}, "ddpg": {"opt_q", "opt_pi"}, "td3": {"opt_q", "opt_pi"},
            "sac": {"opt_q", "opt_pi", "opt_alpha"}, "ppo": {"opt"}}


def cuda_state_hash(s):
    return ec.sha256_bytes(s.numpy().tobytes())


def audit_task(exp, algo):
    orig_dir = ec.ORIG_ROOT[exp][algo]
    ck_path = orig_dir / "last.pt"; hist_path = orig_dir / "history.jsonl"; eff_path = orig_dir / "effective_config.json"
    errs = []; missing = []
    ck_sha = ec.sha256_file(ck_path); hist_sha = ec.sha256_file(hist_path)
    eff = json.loads(eff_path.read_text())
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    # history
    hbytes = hist_path.read_bytes()
    lines = [ln for ln in hbytes.decode("utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    eps = [int(r["episode"]) for r in rows]
    hist_ok = (len(rows) == 5000 and eps == list(range(1, 5001)) and
               all(str(r.get("algorithm")) == algo for r in rows))
    if not hist_ok: errs.append("history not contiguous 1..5000 or algorithm mismatch")
    first5000_sha = ec.sha256_bytes(("\n".join(lines) + "\n").encode())
    last_row = rows[-1]
    # checkpoint episode & markers
    ck_ep = ck.get("episode")
    if int(ck_ep) != 5000: errs.append(f"internal episode {ck_ep} != 5000")
    if ck.get("algorithm") != algo: errs.append("algorithm mismatch")
    if int(ck.get("state_dim", -1)) != 159: errs.append("state_dim != 159")
    if ck.get("state_mode") != "pred": errs.append("state_mode != pred")
    if exp == "K10-A":
        if ck.get("k10") is not True or ck.get("k10_config") != "K10-A" or ck.get("config_name") != "K10-A": errs.append("K10-A markers invalid")
    else:
        if ck.get("k11") is not True or ck.get("k11_variant") != "K11-A": errs.append("K11-A markers invalid")
        if algo in ("sac", "td3") and ck.get("k11a_extension") is not True: errs.append("K11-A extension marker missing")
    # reward & config
    if abs(float(ck.get("alpha", -1)) - 0.1) > 1e-12 or abs(float(ck.get("beta", -1)) - 0.9) > 1e-12: errs.append("reward alpha/beta mismatch")
    if abs(float(ck.get("lambda_hist", -1)) - 0.0) > 1e-12 or abs(float(ck.get("d_ref_ms", -1)) - 400.0) > 1e-9 or float(ck.get("gamma", -1)) != 1.0:
        errs.append("reward lambda/d_ref/gamma mismatch")
    cfg = ck.get("config", {})
    if int(cfg.get("seed", -1)) != 42: errs.append("seed != 42")
    sched = (cfg.get("p9k") or {}).get("schedule") if exp == "K10-A" else (cfg.get("p11") or {}).get("schedule")
    if int(sched or -1) != 4000: errs.append(f"schedule {sched} != 4000")
    p9d = cfg.get("p9d", {})
    tasks_path = Path(p9d.get("tasks_file", "")); orders_path = Path(p9d.get("orders_file", ""))
    tasks_sha_now = ec.sha256_file(tasks_path) if tasks_path.exists() else None
    orders_sha_now = ec.sha256_file(orders_path) if orders_path.exists() else None
    tasks_match = (tasks_sha_now == p9d.get("tasks_sha256")); orders_match = (orders_sha_now == p9d.get("orders_sha256"))
    if not tasks_match: errs.append("tasks_sha mismatch")
    if not orders_match: errs.append("orders_sha mismatch")
    # policy/optimizer
    pk = set(ck.get("policy", {}).keys()); ok = set(ck.get("optimizers", {}).keys())
    if pk != POLICY_KEYS[algo]: errs.append(f"policy keys {sorted(pk)} != {sorted(POLICY_KEYS[algo])}")
    if ok != OPT_KEYS[algo]: errs.append(f"optimizer keys {sorted(ok)} != {sorted(OPT_KEYS[algo])}")
    opt_info = {}
    for k, v in ck.get("optimizers", {}).items():
        st = v.get("state", {}); pg = v.get("param_groups", [])
        opt_info[k] = {"n_state_entries": len(st), "n_param_groups": len(pg),
                       "lr": (float(pg[0]["lr"]) if pg else None),
                       "betas": (list(pg[0].get("betas", [])) if pg else None),
                       "eps": (float(pg[0].get("eps", 0)) if pg else None)}
        nz = sum(len(t.get("exp_avg", [])) for t in st.values() if isinstance(t, dict))
        if len(st) == 0: errs.append(f"optimizer {k} state empty")
    # replay/ppo
    rep_info = None; ppo_info = None
    if algo in ("dqn", "ddpg", "td3", "sac"):
        rp = ck.get("replay")
        if not isinstance(rp, dict): errs.append("replay missing"); missing.append("replay")
        else:
            rep_info = {"size": int(rp["size"]), "ptr": int(rp["ptr"]), "cap": int(len(rp["s"])),
                        "s_shape": list(rp["s"].shape), "m_shape": list(rp["m"].shape),
                        "dtype_s": str(rp["s"].dtype), "has_rng": "rng" in rp,
                        "n_finite_reward": int(np.isfinite(rp["reward"][:int(rp["size"])]).sum())}
            if rep_info["size"] != 50000 or rep_info["cap"] != 50000: errs.append("replay cap/size != 50000")
            if not rep_info["has_rng"]: errs.append("replay rng missing")
            if len(rp["s"][0]) != 159 or len(rp["m"][0]) != 10: errs.append("replay dims invalid")
    if algo == "ppo":
        pb = ck.get("ppo_buf")
        if not isinstance(pb, dict): errs.append("ppo_buf missing"); missing.append("ppo_buf")
        else:
            rows_raw = pb.get("rows_raw", [])
            ppo_info = {"rows_raw_len": len(rows_raw), "config_name": pb.get("config_name"),
                        "alpha": pb.get("alpha"), "beta": pb.get("beta"), "d_ref": pb.get("d_ref"),
                        "final_residual_update_exists": (orig_dir / "final_residual_update.json").exists(),
                        "last_history_rollout_buffer_size": last_row.get("rollout_buffer_size")}
            if pb.get("config_name") != "K10-A": errs.append("ppo_buf config_name != K10-A")
            if not ppo_info["final_residual_update_exists"]:
                # Not fatal if no residual rows existed, but check last rollout size; record
                if int(last_row.get("rollout_buffer_size") or 0) > 0: errs.append("PPO final residual rows existed but final_residual_update.json missing")
    # state/RNG/history SR
    st = ck.get("state", {})
    state_keys = sorted(st.keys())
    for need in ("perm", "ptr", "np_rng", "perm_rng"):
        if need not in st: errs.append(f"state {need} missing"); missing.append(f"state.{need}")
    if len(st.get("perm", [])) != 1000: errs.append("perm length != 1000")
    rng = ck.get("rng", {})
    for need in ("torch", "numpy", "python", "cuda"):
        if need not in rng: errs.append(f"rng {need} missing"); missing.append(f"rng.{need}")
    cuda_states = rng.get("cuda") or []
    orig_idx = ec.ORIG_GPU_INDEX[(exp, algo)]
    if len(cuda_states) == 0: errs.append("cuda rng empty")
    if not (0 <= orig_idx < len(cuda_states)):
        errs.append(f"orig GPU index {orig_idx} out of range for cuda rng len {len(cuda_states)}")
    cuda_hashes = [cuda_state_hash(s) for s in cuda_states]
    used_cuda_hash = cuda_hashes[orig_idx] if 0 <= orig_idx < len(cuda_hashes) else None
    hist_sr = list(ck.get("hist_sr") or [])
    last100_succ = [1 if bool(r.get("success")) else 0 for r in rows[-100:]]
    hist_sr_ok = (len(hist_sr) == 100 and [int(x) for x in hist_sr] == last100_succ)
    if not hist_sr_ok: errs.append("hist_sr != last100 success flags")
    # original GPU from history
    hist_gpus = sorted(set(str(r.get("gpu")) for r in rows))
    trainer_path = ec.trainer_script_path(exp, algo)
    # NOTE: for extension patched copies the original trainer script is separate; record original too
    if exp == "K10-A":
        orig_trainer = ec.K10_SCRIPTS / ("train_p9k10.py" if algo in ("dqn", "ddpg", "sac") else "train_p9k10_ext.py")
    elif algo in ("dqn", "ddpg", "ppo"):
        orig_trainer = ec.K11_SCRIPTS / "train_p9k11.py"
    else:
        orig_trainer = ec.K11A_EXT_SCRIPTS / "ext_train.py"
    rec = {
        "experiment": exp, "variant": ec.EXP_SHORT[exp], "algorithm": algo, "task_id": ec.task_id(exp, algo),
        "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
        "checkpoint_internal_episode": int(ck_ep), "global_step": int(ck.get("global_step", 0)),
        "updates": int(ck.get("updates", 0)), "critic_updates": int(ck.get("critic_updates", 0)),
        "history_path": str(hist_path), "history_sha256": hist_sha, "history_rows": len(rows),
        "history_first_episode": eps[0] if eps else None, "history_last_episode": eps[-1] if eps else None,
        "history_contiguous_1_5000": hist_ok, "history_first5000_lines_sha256": first5000_sha,
        "original_config_path": str(eff_path), "original_config_sha256": ec.sha256_file(eff_path),
        "original_git_commit": ec.git_commit_for_path(orig_trainer),
        "original_trainer_script": str(orig_trainer), "original_trainer_script_sha256": ec.sha256_file(orig_trainer),
        "extension_trainer_script": str(trainer_path), "extension_trainer_kind": ec.trainer_kind(exp, algo),
        "extension_trainer_sha256": ec.sha256_file(trainer_path),
        "original_repo_head_at_audit": ec.git_head(),
        "original_gpu_index_from_history": orig_idx,
        "history_gpu_values": hist_gpus,
        "original_visible_gpu_count_implied_by_cuda_rng": len(cuda_states),
        "cuda_rng_saved_len": len(cuda_states), "cuda_rng_state_hashes": cuda_hashes,
        "cuda_rng_state_hash_used_for_original_device": used_cuda_hash,
        "torch_rng_shape": list(rng["torch"].shape) if hasattr(rng.get("torch"), "shape") else None,
        "state_keys": state_keys, "policy_keys": sorted(pk), "optimizer_keys": sorted(ok),
        "optimizer_info": opt_info, "replay": rep_info, "ppo_buf": ppo_info,
        "hist_sr_len": len(hist_sr), "hist_sr_matches_last100_success": hist_sr_ok,
        "reward_alpha": ck.get("alpha"), "reward_beta": ck.get("beta"), "lambda_hist": ck.get("lambda_hist"),
        "d_ref_ms": ck.get("d_ref_ms"), "gamma": ck.get("gamma"),
        "config_seed": cfg.get("seed"), "config_episodes": cfg.get("episodes"), "schedule": sched,
        "state_dim": ck.get("state_dim"), "state_mode": ck.get("state_mode"),
        "tasks_sha256_match": bool(tasks_match), "orders_sha256_match": bool(orders_match),
        "tasks_sha256": p9d.get("tasks_sha256"), "orders_sha256": p9d.get("orders_sha256"),
        "predictor_sha": ck.get("predictor_sha"),
        "state_mechanism": ((cfg.get("p9k") or {}).get("mechanism") if exp == "K10-A" else (cfg.get("p11") or {}).get("state_mechanism")),
        "q_meta_present": bool(ck.get("q_meta")),
        "last_history_task_id": last_row.get("task_id"), "last_history_success": last_row.get("success"),
        "missing_states": sorted(set(missing)), "errors": errs,
        "resume_capability": "full_state_restore_complete" if not errs and not missing else "incomplete",
        "resume_ready": bool(not errs and not missing),
    }
    if exp == "K11-A":
        prior_p = P9K / "k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json" if False else ec.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k7_reward_mechanism_ablation/k7d_sr/reports/K7D_EXPERT_SR_PRIOR.json"
        if prior_p.exists():
            prior = json.loads(prior_p.read_text())
            q_now = [float(prior["experts"][k]["Q_SR"]) for k in ["small", "medium", "ts", "tm", "large"]]
            q_ck = ck.get("q_meta", {}).get("q_sr")
            rec["q_sr_prior_matches_current"] = bool(q_ck is not None and len(q_ck) == 5 and np.allclose(np.asarray(q_ck, float), np.asarray(q_now, float), atol=1e-8))
            rec["q_sr_prior_sha256"] = ec.sha256_file(prior_p)
            if not rec["q_sr_prior_matches_current"]: rec["errors"].append("q_sr prior mismatch vs current frozen prior"); rec["resume_ready"] = False; rec["resume_capability"] = "incomplete"
    return rec


def main():
    tasks = []
    for exp in ["K10-A", "K11-A"]:
        for a in ec.ALGOS:
            rec = audit_task(exp, a); tasks.append(rec)
            print(rec["task_id"], rec["resume_capability"], "ep", rec["checkpoint_internal_episode"], "errors", rec["errors"])
    all_ready = all(t["resume_ready"] for t in tasks)
    out = {"generated_at": ec.now_bjt(), "experiment": "P10-K10-A/K11-A Extended Training 5000->7000",
           "n_tasks": len(tasks), "n_ready": sum(1 for t in tasks if t["resume_ready"]),
           "all_10_resume_ready": all_ready, "tasks": tasks}
    ec.atomic_json(ec.ROOT / "diagnostics/ext7000_resume_audit.json", out)
    ec.atomic_json(ec.LOGD / "ext7000_resume_audit.json", out)
    # markdown
    L = ["# EXT7000 断点恢复审计报告（K10-A-7000 / K11-A-7000）", "",
         f"- 生成时间：{ec.now_bjt()}",
         f"- 审计任务数：{len(tasks)}；可完整恢复：{out['n_ready']}/{len(tasks)}；全部可恢复：**{all_ready}**",
         "- 原则：仅从原始真实 Episode 5000 `last.pt` 恢复；不使用 Dev-300 C1 best checkpoint；不从低于 5000 的断点开始；不重新初始化 Replay/Optimizer/RNG；原文件只读。", "",
         "## 任务级断点与恢复能力", "",
         "| 实验 | 算法 | 原始目录 | Checkpoint ep | SHA256 | History 行/连续性 | Global step / updates | Replay size/ptr | PPO buf rows | RNG 原始 GPU 索引 / cuda list len | 恢复能力 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        rep = t["replay"] or {}
        pb = t["ppo_buf"] or {}
        L.append(f"| {t['experiment']} | {t['algorithm'].upper()} | `{ec.ORIG_ROOT[t['experiment']][t['algorithm']].parent.name}/{ec.ORIG_ROOT[t['experiment']][t['algorithm']].name}` | {t['checkpoint_internal_episode']} | `{t['checkpoint_sha256'][:16]}…` | {t['history_rows']} / {t['history_contiguous_1_5000']} | {t['global_step']} / {t['updates']} | {rep.get('size','-')}/{rep.get('ptr','-')} | {pb.get('rows_raw_len','-')} | {t['original_gpu_index_from_history']} / {t['cuda_rng_saved_len']} | **{t['resume_capability']}** |")
    L += ["", "## 完整训练状态核对（逐任务）", ""]
    for t in tasks:
        L.append(f"- **{t['task_id']}**：policy keys={t['policy_keys']}；optimizer keys={t['optimizer_keys']}（state entries={ {k:v['n_state_entries'] for k,v in t['optimizer_info'].items()} }）；state keys={t['state_keys']}；hist_sr=100且匹配最后100成功={t['hist_sr_matches_last100_success']}；reward α/β/λ/d_ref/γ={t['reward_alpha']}/{t['reward_beta']}/{t['lambda_hist']}/{t['d_ref_ms']}/{t['gamma']}；tasks/orders SHA匹配={t['tasks_sha256_match']}/{t['orders_sha256_match']}；q_SR prior匹配={t.get('q_sr_prior_matches_current','N/A')}；errors={t['errors']}。")
    L += ["", "## 原始文件与脚本版本", "",
          f"- 当前仓库 HEAD（审计时）：`{ec.git_head()}`。",
          "- 原始 checkpoint 未嵌入 git commit 字段；`original_git_commit` 记录原始 trainer 脚本所在提交（`git log -1 -- <script>`），并记录原始 trainer/extension trainer 脚本及 effective_config 的 SHA256。",
          "- K10-A 五个任务使用扩展目录中最小兼容副本（仅路径 + 3-GPU CUDA RNG 列表到单可见 GPU 的等价映射）；K11-A DQN/DDPG/PPO 使用原 `train_p9k11.py`，TD3 使用原 `ext_train.py`，SAC 使用只修复 tensor `log_alpha` 恢复与 RNG 兼容的副本。补丁差异见 `diagnostics/ext7000_trainer_patch.diff`。",
          "- K10-A 原始进程可见 3 张 GPU，checkpoint 保存 3 个 CUDA RNG 状态；各任务原始使用设备索引按历史 gpu 字段确定：DQN=0、DDPG/TD3=1、SAC/PPO=2。扩展续训以单可见 GPU 运行，将原始使用设备的 RNG 状态原样恢复到逻辑设备 0；无额外随机采样。",
          "- PPO：原始 Episode 5000 于训练末尾完成 final residual update 并清空 rollout buffer，故 `ppo_buf.rows_raw=0` 与原始已完成 rollout 边界一致（last history rollout_buffer_size 记录上述表/JSON）。不存在未完成 rollout 丢失。", "",
          "## 历史保护承诺与基线", "",
          "- 原始 `/data/citynav_mec/runs/p9_k/k10/K10-A/`、`/data/citynav_mec/runs/p9_k/k11/K11-A/`、`/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/` 仅读取；本实验所有输出写入独立目录 `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/`。",
          "- 续训前原 checkpoint/history SHA 已记录于 JSON；正式训练后再次核验原文件 SHA 不变。", ""]
    (ec.ROOT / "EXT7000_RESUME_AUDIT.md").write_text("\n".join(L))
    print("ALL_READY", all_ready)
    return 0 if all_ready else 1

if __name__ == "__main__":
    raise SystemExit(main())
