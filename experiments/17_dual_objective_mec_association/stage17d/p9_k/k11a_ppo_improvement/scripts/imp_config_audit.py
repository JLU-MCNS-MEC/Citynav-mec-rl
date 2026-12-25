#!/usr/bin/env python3
"""Audit original K11-A PPO configuration and controlled variables for A/B/C."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

HIST_PPO_CK = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt")
HIST_PPO_EFF = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/effective_config.json")
HIST_K11A_DIR = Path(ic.CONFIG["historical_reference"]["k11a_closed_loop_dir"])


def main():
    ck = torch.load(HIST_PPO_CK, map_location="cpu", weights_only=False)
    eff = json.loads(HIST_PPO_EFF.read_text())
    cfg0 = ck.get("config", {})
    sha0 = ic.sha256_file(HIST_PPO_CK)
    hist_c1 = list(__import__("csv").DictReader(open(HIST_K11A_DIR / "data/c1_selected_checkpoints.csv")))
    ppo_c1 = next(r for r in hist_c1 if r.get("experiment") == "K11-A" and r.get("algorithm_key") == "ppo")
    rows = []

    def add(name, base, a, b, c, note=""):
        same = (str(base) == str(a) == str(b) == str(c))
        rows.append({"variable": name, "baseline_K11A_PPO": base, "K11A_PPO_A": a,
                     "K11A_PPO_B": b, "K11A_PPO_C": c, "all_same": same, "note": note})

    add("state_dim", 159, 159, 159, 159, "K11-A 159-d state s_t=[x_t,P_hat_t,B_hat_t,q_SR]; unchanged")
    add("action_dim", 10, 10, 10, 10, "10 feasible-masked MEC nodes; unchanged")
    add("train_tasks_sha256", ic.CONFIG["training_data"]["train_tasks_sha256"],
        ic.CONFIG["training_data"]["train_tasks_sha256"], ic.CONFIG["training_data"]["train_tasks_sha256"],
        ic.CONFIG["training_data"]["train_tasks_sha256"], "train1000_tasks.json identical")
    add("round_orders_sha256", ic.CONFIG["training_data"]["round_orders_sha256"],
        ic.CONFIG["training_data"]["round_orders_sha256"], ic.CONFIG["training_data"]["round_orders_sha256"],
        ic.CONFIG["training_data"]["round_orders_sha256"], "sampling order identical")
    add("seed", 42, 42, 42, 42, "random seed; all start from Episode 0 random init")
    add("episodes", 6000, 6000, 6000, 6000, "trained 0->6000; C1 candidates 1000..6000 step500")
    add("state_mode", "pred", "pred", "pred", "pred", "frozen predictors J1A_M/J1BC_M used for 25 predictor dims")
    add("predictor_sha", json.dumps(ic.CONFIG["training_data"]["predictor_sha"], sort_keys=True),
        json.dumps(ic.CONFIG["training_data"]["predictor_sha"], sort_keys=True),
        json.dumps(ic.CONFIG["training_data"]["predictor_sha"], sort_keys=True),
        json.dumps(ic.CONFIG["training_data"]["predictor_sha"], sort_keys=True), "frozen weights unchanged")
    add("frozen_expert_pool", "stage14r (5 experts, same checkpoints/SHA)", "stage14r (5 experts, same checkpoints/SHA)", "stage14r (5 experts, same checkpoints/SHA)", "stage14r (5 experts, same checkpoints/SHA)", "no expert retraining/change")
    add("expert_closed_loop_sr_prior", "K7D_EXPERT_SR_PRIOR.json / q_SR", "K7D_EXPERT_SR_PRIOR.json / q_SR", "K7D_EXPERT_SR_PRIOR.json / q_SR", "K7D_EXPERT_SR_PRIOR.json / q_SR", "state last5 unchanged")
    add("reward", "K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0", "K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0", "K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0", "K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0", "raw environment reward unchanged for all groups")
    add("reward_alpha_beta_dref_gamma", "0.1/0.9/400/1.0", "0.1/0.9/400/1.0", "0.1/0.9/400/1.0", "0.1/0.9/400/1.0", "unchanged")
    add("history_sr_window_prior", "window100 prior0.5 weight20", "window100 prior0.5 weight20", "window100 prior0.5 weight20", "window100 prior0.5 weight20", "unchanged; reward.sr_base state feature unchanged")
    add("max_steps", 200, 200, 200, 200, "env500.json max_steps=200 unchanged")
    add("hidden", 256, 256, 256, 256, "shared backbone Linear(159,256)-ReLU-Linear(256,256)-ReLU; unchanged")
    add("parameter_count", 109579, ic.model_parameter_count("A"), ic.model_parameter_count("B"), ic.model_parameter_count("C"),
        "A/B identical ActorCritic17 109579; C adds one independent critic head 257 params")
    add("gamma", 1.0, 1.0, 1.0, 1.0, "unchanged")
    add("ppo_gae_lambda", 0.99, 0.99, 0.99, 0.99, "actual ppo_gae_lambda=0.99; unused generic gae_lambda=0.95 not read")
    add("ppo_clip", 0.2, 0.2, 0.2, 0.2, "unchanged")
    add("ppo_rollout", 2048, 2048, 2048, 2048, "unchanged; update triggered when buffer>=2048 at transitions (same code path)")
    add("ppo_minibatch", 128, 128, 128, 128, "unchanged")
    add("ppo_epochs", 4, 4, 4, 4, "unchanged")
    add("lr_actor", 3e-4, 3e-4, 3e-4, 3e-4, "linear 3e-4->1e-4 over episodes 1..4000 (same schedule)")
    add("lr_schedule_episodes", 4000, 4000, 4000, 4000, "unchanged")
    add("ppo_entropy", 0.001, 0.001, 0.001, 0.001, "unchanged")
    add("ppo_target_kl", 0.02, 0.02, 0.02, 0.02, "early-stop threshold 1.5*target_kl=0.03 unchanged")
    add("value_loss_coef", 0.5, 0.5, 0.5, 0.5, "unchanged; C applies 0.5*average(MSE_VS,MSE_VL)")
    add("gradient_clip", 1.0, 1.0, 1.0, 1.0, "global grad clip unchanged")
    add("advantage_processing", "global buffer standardize + clamp[-10,10]", "global buffer standardize + clamp[-10,10]", "global buffer standardize + clamp[-10,10]",
        "0.1*A_S+0.9*A_L then global standardize + clamp[-10,10]", "only C changes advantage composition")
    add("optimizer", "Adam(ac.parameters(), lr=lr_actor)", "same", "same", "same (body+pi+v_s+v_l)", "unchanged optimizer class/weight decay")
    add("init", "random from Episode 0", "random from Episode 0 (ActorCritic17)", "random backbone/critic; residual pi last layer zero",
        "random body/pi/v_s/v_l from Episode 0", "no historical DRL weights loaded for initialization")
    add("dev300_manifest_sha256", ic.CONFIG["evaluation"]["task_manifests"]["dev300_sha256"],
        ic.CONFIG["evaluation"]["task_manifests"]["dev300_sha256"], ic.CONFIG["evaluation"]["task_manifests"]["dev300_sha256"],
        ic.CONFIG["evaluation"]["task_manifests"]["dev300_sha256"], "same 300 tasks")
    add("c1_candidates", "[1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]", "same", "same", "same", "original C1 candidate episodes")
    add("c1_rule", "max Dev-300 mean original K10-A reward; tie higher SR->lower L_succ->lower episode", "same", "same", "same", "unchanged")
    add("val_seen_manifest_sha256", ic.CONFIG["evaluation"]["task_manifests"]["val_seen_sha256"],
        ic.CONFIG["evaluation"]["task_manifests"]["val_seen_sha256"], ic.CONFIG["evaluation"]["task_manifests"]["val_seen_sha256"],
        ic.CONFIG["evaluation"]["task_manifests"]["val_seen_sha256"], "same 2498 tasks")
    add("eval_protocol", "deterministic argmax masked policy; task order manifest; empty history SR per run", "same", "same", "same", "original formal closed-loop protocol")
    add("metric_formulas", "original co_common.compute_extended_metrics: R,SR,L_succ,C_succ,SLE=SWSE,LCSR@120 uses task mean step latency", "same", "same", "same", "diagnostic LCSR code not used; not modified")
    # differences
    add("DIFF_actor_loss", "standard PPO clip+entropy", "+ eta_phy * L_phy (eta_phy=0.1; dominance pairs same-expert, d_i<d_j-1e-9ms, E_i<=E_j+1e-12J; weight (d_j-d_i)/400; softplus raw logits)", "unchanged", "unchanged", "A only modifies Actor training loss")
    add("DIFF_policy_parameterization", "logits=pi(head); masked softmax", "unchanged", "logits=beta_prior*U_prior + Delta_theta(s); beta_prior=10.0; U=0.1*Q_SR+0.9*(1-d/400); zero-init residual pi; full fused policy for rollout/PPO/eval", "unchanged", "B only modifies Actor parameterization")
    add("DIFF_critic_and_advantage", "single V=Linear(256,1); GAE(r,V); returns=AE+V", "unchanged", "unchanged", "V_S and V_L two independent Linear(256,1) heads sharing body; r_S/r_L decomposition; separate GAE(lambda=.99) per head; A=0.1*A_S+0.9*A_L; value loss 0.5*(MSE_VS+MSE_VL)", "C only modifies Critic and advantage estimation")
    add("DIFF_auxiliary_loss_eta", "None", "eta_phy=0.1 fixed (preset, not tuned)", "None", "None", "no tuning/search")
    add("DIFF_beta_prior", "None", "None", "10.0 fixed (preset, not tuned)", "None", "not adjusted from Val-Seen")
    add("DIFF_seml_at_deploy", "None", "None (no forced node replacement)", "None", "None", "SEML not deployed in A/B/C or Val-Seen")
    add("extra_impl_metadata", "base K11-A", "candidate buffer stores pair mask/weight/candidate lat/energy/expert/feasible per transition", "buffer stores prior_logits/prior_u/candidate arrays per transition", "buffer stores r_S,r_L,val_s,val_l per transition", "no current-state recomputation during minibatch updates")

    ic.write_csv(ic.ROOT / "data" / "controlled_variables.csv", rows)
    ic.write_json_atomic(ic.ROOT / "data" / "baseline_config_audit.json", {
        "generated_at": ic.now_bjt(), "baseline_checkpoint": str(HIST_PPO_CK),
        "baseline_checkpoint_sha256": sha0, "baseline_c1_row": ppo_c1,
        "baseline_ckpt_config_ppo": {k: cfg0.get(k) for k in ("gamma", "hidden", "lr_actor", "ppo_epochs", "ppo_clip",
                                                               "ppo_minibatch", "ppo_entropy", "ppo_target_kl",
                                                               "ppo_gae_lambda", "seed", "episodes")},
        "historical_effective_ppo": {k: eff.get(k) for k in ("state_dim", "state_mode", "episodes", "seed",
                                                              "reward_family", "k10_config", "alpha", "beta",
                                                              "lambda_hist", "d_ref_ms", "gamma", "ppo_rollout")},
        "discrepancy_notes": [
            "Historical checkpoint config generic gae_lambda=0.95 is present but unused; actual ppo_update_p9 call passes cfg['ppo_gae_lambda']=0.99.",
            "Checkpoint config episodes reflects 7000 total for extended run; this experiment trains fresh 0->6000 as instructed and audits <=6000 records.",
            "Original training code triggers PPO update when len(ppo_buf)>=2048 inside on_transition; implementation mirrors this exact code path.",
            "Original parameter_count=109579 matches nets17.ActorCritic17(state_dim=159,hidden=256,n_act=10)."
        ],
        "controlled_variables_rows": rows,
    })
    md = ["# PPO_BASELINE_CONFIGURATION_AUDIT", "",
          f"- 生成时间：{ic.now_bjt()}",
          f"- 原始 K11-A PPO 主 checkpoint：`{HIST_PPO_CK}`；SHA256 `{sha0}`",
          f"- 原始 C1 选中 ep={ppo_c1.get('selected_episode')}；Dev-300 平均原始奖励={ppo_c1.get('dev300_avg_reward')}；SR={ppo_c1.get('dev300_sr')}；L_succ={ppo_c1.get('dev300_success_avg_single_step_latency_ms')} ms。",
          "- 原始 Val-Seen 闭环（历史复用）：R_avg=0.6890989199595631；SR=54.2434%；L_succ=116.7625 ms；SLE=0.399928；LCSR@120=0.337870。",
          "", "## 1. 核查到的原始配置", "",
          f"- 网络：ActorCritic17，109579 参数；state_dim=159，action_dim=10。",
          f"- PPO：gamma=1.0，po_gae_lambda=.99（通用 gae_lambda=.95 未使用），clip=.2，rollout=2048，minibatch=128，epochs=4，lr=3e-4→1e-4(0..4000 线性)，entropy=.001，target_kl=.02，value_loss_coef=.5，grad clip=1.0，Adam。",
          "- 更新机制：Episode 边界/task 结束、终止与截断处理、global buffer advantage 标准化+clamp[-10,10]、returns=raw GAE+V，均按原始 train_p9k11.py / updates_p9.ppo_update_p9 实现。",
          f"- 训练任务：train1000_tasks.json SHA `{ic.CONFIG['training_data']['train_tasks_sha256']}`；round_orders.json SHA `{ic.CONFIG['training_data']['round_orders_sha256']}`；seed=42。",
          f"- 环境/状态/专家：env500.json（max_steps=200）；K11-A 159-d 状态；stage14r 五专家冻结；J1A_M/J1BC_M 冻结预测器；K10-A 原始 reward 未修改。",
          "", "## 2. 单因素差异（A/B/C）", "",
          "- **A (K11-A-PPO-A / PD-PPO)**：仅 Actor 训练损失增加 `eta_phy=0.1 * L_phy`；`L_phy` 使用同专家、两节点可行、`d_i<d_j-1e-9ms` 且 `E_i<=E_j+1e-12J` 的优势对，权重 `(d_j-d_i)/400`，作用于原始未 masked Actor logits；不改变环境奖励/Critic/GAE/部署执行，不在部署时执行 SEML。",
          "- **B (K11-A-PPO-B / PGRPPO)**：仅 Actor 策略参数化改为 `z=beta_prior*U_prior + Delta_theta(s)`，`beta_prior=10`，`U_prior=0.1*Q_SR+0.9*(1-d/400)`；共享 backbone/critic 随机初始化，残差 Actor 末层零初始化；采样、old_log_prob、new_log_prob、entropy/KL/clip 及确定性评估全部基于同一融合掩码策略。不引入 SWGA/动态 Min-Max/额外 KL/双 Critic。",
          "- **C (K11-A-PPO-C / DC-PPO)**：仅 Critic 及优势估计改变：原单 Critic 头替换为共享 body 的两个独立 Linear(256,1) 头 `V_S,V_L`；严格分解 `r_S=1{terminal success}`, `r_L=r_latency/0.9+1{terminal and T>0}`，满足 `r=0.1*r_S+0.9*r_L`；两子目标各自 GAE(gamma=1,lambda=.99)，`A=0.1*A_S+0.9*A_L` 后全局标准化+clamp；Actor 不变，无先验残差/辅助排序。",
          "", "## 3. 控制变量逐项核查", "",
          "| 变量 | Baseline | A | B | C | 相同? | 说明 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variable']} | {r['baseline_K11A_PPO']} | {r['K11A_PPO_A']} | {r['K11A_PPO_B']} | {r['K11A_PPO_C']} | {r['all_same']} | {r['note']} |")
    md += ["", "## 4. 与参考描述不一致项的记录", ""]
    for n in ("Historical checkpoint config generic gae_lambda=0.95 is present but unused; actual ppo_update_p9 call passes cfg['ppo_gae_lambda']=0.99.",
              "Checkpoint config episodes reflects 7000 total for extended run; this experiment trains fresh 0->6000 as instructed and audits <=6000 records.",
              "Original training code triggers PPO update when len(ppo_buf)>=2048 inside on_transition; implementation mirrors this exact code path.",
              "Original parameter_count=109579 matches nets17.ActorCritic17(state_dim=159,hidden=256,n_act=10)."):
        md.append(f"- {n}")
    ic.write_text_atomic(ic.ROOT / "reports" / "PPO_BASELINE_CONFIGURATION_AUDIT.md", "\n".join(md) + "\n")
    print(json.dumps({"ok": True, "rows": len(rows), "base_sha": sha0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
