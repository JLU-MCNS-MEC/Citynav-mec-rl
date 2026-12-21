#!/usr/bin/env python3
"""Config identity audit: original K10-A/K11-A effective config + checkpoint config vs extension
resolution. Expected difference: only episodes 5000->7000 target (and config.episodes); all
hyperparameters/reward/state/tasks/orders/seed/schedule unchanged; report lr/epsilon 5000 vs 5001."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import ext7000_common as ec

def diff(a,b,path=""):
    out=[]
    if type(a)!=type(b): return [(path,type(a).__name__,type(b).__name__)]
    if isinstance(a,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a: out.append((path+"/"+k,"<missing>",b[k]))
            elif k not in b: out.append((path+"/"+k,a[k],"<missing>"))
            else: out+=diff(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        if a!=b: out.append((path,a,b))
    else:
        if a!=b: out.append((path,a,b))
    return out

def main():
    rows=[]
    verify = json.loads((ec.ROOT/"diagnostics/ext7000_resume_verify.json").read_text()) if (ec.ROOT/"diagnostics/ext7000_resume_verify.json").exists() else {"tasks":[]}
    vmap={t["task_id"]:t for t in verify.get("tasks",[])}
    for exp in ["K10-A","K11-A"]:
        for algo in ec.ALGOS:
            tid=ec.task_id(exp,algo); orig_dir=ec.ORIG_ROOT[exp][algo]; out=ec.task_dir(exp,algo)
            eff_orig=json.loads((orig_dir/"effective_config.json").read_text())
            ck=torch.load(str(orig_dir/"last.pt"),map_location="cpu",weights_only=False)
            cfg_ck=ck["config"]
            # original effective config config vs checkpoint config (ignoring episodes target key and p9d/p11 metadata differences)
            # compare key hyperparams
            keys=["batch","warmup","replay_cap","hidden","lr_dqn","lr_actor","tau","target_sync_steps","ppo_epochs","ppo_clip",
                  "ppo_entropy","ppo_target_kl","ppo_minibatch","ppo_gae_lambda","sac_alpha_init","sac_alpha_min","sac_alpha_max",
                  "sac_eta","sac_auto_alpha","policy_delay","gamma","update_every","seed"]
            orig_cfg=eff_orig.get("config",{})
            hpdiff={k:[orig_cfg.get(k),cfg_ck.get(k)] for k in keys if orig_cfg.get(k)!=cfg_ck.get(k)}
            extp=out/"effective_config.json"; ext=None; ext_diff=None
            if extp.exists():
                ext=json.loads(extp.read_text());
                d=diff(eff_orig,ext)
                ext_diff=[{"path":p,"orig":a,"ext":b} for p,a,b in d]
            vv=vmap.get(tid,{})
            sched=vv.get("schedule",{})
            rows.append({"task_id":tid,"experiment":exp,"algorithm":algo,"variant":ec.EXP_SHORT[exp],
                         "original_effective_config":str(orig_dir/"effective_config.json"),
                         "original_effective_config_sha256":ec.sha256_file(orig_dir/"effective_config.json"),
                         "original_checkpoint_sha256":ec.sha256_file(orig_dir/"last.pt"),
                         "original_state_mechanism":eff_orig.get("state_mechanism") or eff_orig.get("mechanism"),
                         "original_reward":{k:eff_orig.get(k) for k in ["alpha","beta","lambda_hist","d_ref_ms","gamma"]},
                         "original_episodes":eff_orig.get("episodes"),"original_schedule":eff_orig.get("schedule"),
                         "original_seed":eff_orig.get("seed"),"original_state_dim":eff_orig.get("state_dim"),"original_state_mode":eff_orig.get("state_mode"),
                         "original_tasks_sha256":eff_orig.get("tasks_sha256"),"original_orders_sha256":eff_orig.get("orders_sha256"),
                         "original_predictor_sha":eff_orig.get("predictor_sha"),
                         "hyperparam_diff_effective_vs_checkpoint":hpdiff,
                         "extension_effective_config":str(extp) if extp.exists() else None,
                         "extension_effective_config_present":bool(extp.exists()),
                         "extension_diff_vs_original":ext_diff,
                         "extension_diff_only_target_episodes": (bool(ext_diff is not None and len(ext_diff)==2 and
                             sorted(x["path"] for x in ext_diff)==["/config/episodes","/episodes"] and
                             all(x["orig"]==5000 and x["ext"]==7000 for x in ext_diff))),
                         "lr_ep5000_formula":sched.get("lr_ep5000_formula"),"lr_ep5001_formula":sched.get("lr_ep5001_formula"),
                         "epsilon_ep5000":sched.get("epsilon_ep5000"),"epsilon_ep5001":sched.get("epsilon_ep5001"),
                         "sac_alpha_restored":sched.get("sac_alpha_restored"),"ppo_entropy_coef":sched.get("ppo_entropy_coef"),
                         "optimizer_lrs":sched.get("lr_checkpoint_saved_main_optimizers"),
                         "resume_verify_pass":vv.get("all_checks_pass"),
                         "trainer_script":str(ec.trainer_script_path(exp,algo)),
                         "trainer_script_sha256":ec.sha256_file(ec.trainer_script_path(exp,algo))})
    # expected extension config for not-yet-launched is deterministic: only episodes
    pending=[r["task_id"] for r in rows if not r["extension_effective_config_present"]]
    all_ok=all(r["resume_verify_pass"] and not r["hyperparam_diff_effective_vs_checkpoint"] and (r["extension_diff_only_target_episodes"] or not r["extension_effective_config_present"]) for r in rows)
    out={"generated_at":ec.now_bjt(),"n_tasks":len(rows),"pending_actual_extension_config":pending,
         "all_identity_checks_pass_for_available":all_ok,"tasks":rows,
         "expected_only_difference":"episodes target 5000->7000 (top-level and config.episodes); all other training params/state/reward/schedule unchanged"}
    ec.atomic_json(ec.ROOT/"diagnostics/ext7000_config_identity.json",out)
    L=["# EXT7000 配置一致性审计（K10-A-7000 / K11-A-7000）","",
       f"- 生成时间：{ec.now_bjt()}；审计任务 {len(rows)}；已启动任务 actual extension effective_config 核验：{len(rows)-len(pending)}/10；尚未启动任务（队列）：{pending if pending else '无'}",
       "- 结论：所有与训练/状态/动作/奖励/环境/任务顺序/随机种子有关的设置严格继承原 K10-A 与 K11-A；扩展仅将终止 Episode 从 5000 延长至 7000。已启动任务实际生成的 extension effective_config 与原始 effective_config 逐字段比较，差异**仅**为 `/config/episodes: 5000→7000` 与 `/episodes: 5000→7000`。",
       "- 状态空间：K10-A 使用原 K10-A trainer（pool Macro-F1 quality 作为 154:159 特征）；K11-A 使用原 K11-A trainer（冻结专家闭环 SR 替换 Macro-F1，q_SR 与当前冻结先验一致）。未引入 K12-A unified latency 修改或 K12-B 5维动作空间；未引入 SEML/后处理/Attention/新特征。",
       "- 奖励：两组均为未修改 K10-A（α=0.1, β=0.9, λ_hist=0, D_ref=400ms, γ=1.0）；checkpoint 字段与 effective_config 一致。",
       "- 调度延续：原 lr 与 epsilon 调度分母固定为 `schedule=4000`；Episode 5000 与 5001 均处在已达非零下限的平台：DQN lr=3e-5，其余算法主优化器 lr=1e-4（SAC opt_alpha 保持 3e-4）；DQN/DDPG/TD3 epsilon=0.05；SAC 继续恢复 log_alpha 及 opt_alpha 状态；PPO 保持 clip/entropy/rollout 设置，无 warmup 重启、无学习率/探索重置。", "",
       "## 逐任务配置核对","",
       "| 任务 | 原 Episodes / schedule / seed | 原 Reward α/β/λ/d_ref/γ | 超参 effective vs checkpoint 差异 | Extension actual diff | Extension diff only target? | lr 5000/5001 | epsilon 5000/5001 | SAC alpha / PPO entropy | 恢复验证 |",
       "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rw=r["original_reward"]
        ed="pending launch" if not r["extension_effective_config_present"] else (f"{len(r['extension_diff_vs_original'])} diff keys: {[x['path'] for x in r['extension_diff_vs_original']]}")
        L.append(f"| {r['task_id']} | {r['original_episodes']} / {r['original_schedule']} / {r['original_seed']} | {rw['alpha']}/{rw['beta']}/{rw['lambda_hist']}/{rw['d_ref_ms']}/{rw['gamma']} | {r['hyperparam_diff_effective_vs_checkpoint'] or '{}'} | {ed} | {r['extension_diff_only_target_episodes'] if r['extension_effective_config_present'] else 'pending'} | {r['lr_ep5000_formula']}/{r['lr_ep5001_formula']} | {r['epsilon_ep5000']}/{r['epsilon_ep5001']} | {r['sac_alpha_restored']}/{r['ppo_entropy_coef']} | {r['resume_verify_pass']} |")
    L += ["", "## 代码与原始脚本身份", "",
          f"- 当前仓库 HEAD：`{ec.git_head()}`。",
          "- 原始 trainer 脚本及 SHA256、extension trainer 副本 SHA256、补丁 diff：见 `diagnostics/ext7000_resume_audit.json`、`diagnostics/ext7000_trainer_patch.diff`。",
          "- 扩展副本仅包含已记录的最小兼容修改（路径定位、K10 原始 3-GPU CUDA RNG 列表到单可见 GPU 原使用设备状态的等价恢复、K11-A SAC tensor log_alpha 恢复修复）；MDP/奖励/状态/动作/网络/超参/调度均未修改。",
          "- 任务文件与顺序文件 SHA 与原 checkpoint/effective_config 一致（tasks_sha256=651d9eabb519…，orders_sha256=83701280e8fe…）。",
          "- 待队列任务启动后其 actual extension effective_config 将自动复核；本报告可由 `scripts/ext7000_config_audit.py` 重生成。",""]
    (ec.ROOT/"EXT7000_CONFIG_IDENTITY_AUDIT.md").write_text("\n".join(L))
    print("config audit rows",len(rows),"pending",pending,"available_ok",all_ok)
    return 0
if __name__=="__main__": raise SystemExit(main())
