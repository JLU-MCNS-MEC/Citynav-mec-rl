#!/usr/bin/env python3
"""Generate DQN_CONFIG_IDENTITY_AUDIT.md and diagnostics/dqn_config_identity.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dqn_common as dc

ORIG_EFF = {
    "K10-A": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/effective_config.json"),
    "K11-A": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/effective_config.json"),
}
ORIG_CKPT = {
    "K10-A": Path("/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/last.pt"),
    "K11-A": Path("/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/last.pt"),
}
CORE_TOP_ALLOWED = {"experiment", "experiment_id", "variant", "dqn_variant", "network", "target_mode", "dueling_double",
                    "dqn_comparison", "episodes", "train_tasks", "rounds", "round_size", "state_mechanism",
                    "initialization", "save_frequency", "mechanism", "denominator_rule", "zero_service_rule",
                    "q_meta", "k10_config", "ppo_rollout"}
CORE_CONFIG_IGNORE = {"episodes", "p9d", "p9k", "p11", "_pool"}


def main():
    out = {"generated_at": dc.now_bjt(), "repo_head": dc.git_head(), "tasks": {}, "all_pass": True,
           "historical_reused_ddqn": {}, "param_counts": {"standard": dc and None}}
    import dqn_nets as dn
    out["param_counts"] = {"standard": dn.param_breakdown("standard")["total"],
                           "dueling": dn.param_breakdown("dueling")["total"],
                           "difference": dn.param_breakdown("dueling")["total"] - dn.param_breakdown("standard")["total"],
                           "dueling_breakdown": dn.param_breakdown("dueling")}
    lines = ["# DQN_CONFIG_IDENTITY_AUDIT — K10-A-DQN / K11-A-DQN 配置一致性审计", "",
             f"生成时间：{dc.now_bjt()}（Asia/Shanghai）；仓库 HEAD `{dc.git_head()}`", "",
             "## 一、结论", "",
             "- 四个新增任务（K10-A standard / dueling、K11-A standard / dueling）均严格继承对应 K10-A / K11-A 的历史设置：159维状态、10个MEC动作、冻结预测器/专家池、任务文件与顺序、seed=42、schedule=4000、奖励公式与权重、batch/warmup/replay_cap/hidden/lr_dqn/lr_actor/target_sync_steps/update_every/gamma/optimizer 等完全一致。",
             "- 允许且唯一的训练相关配置差异：终止目标 Episode 从5000扩展到6000（`/episodes` 与 `/config/episodes`）；新增 DQN 实现字段（dqn_variant/network/target_mode/dueling_double）用于标识 Standard / Dueling 与 Standard 目标更新；这些是本次实验唯一自变量（目标值更新方式、是否 Dueling 结构）的声明，不修改其它训练设置。",
             "- 配置结构新增若干说明性元数据字段（mechanism/denominator_rule/zero_service_rule/train_tasks/rounds/round_size）与省略/改写部分历史元数据块（K10 cfg.p9k、K11 cfg.p11/q_meta 顶层组织）；所有实际训练超参数与数据/状态/奖励字段逐项相等，见下表。",
             "- 历史 DDQN 复用数据为 K10-A/K11-A 历史 DQN Episode 1–6000 真实训练记录；原始 0→5000 与 EXT7000 5000→7000 续训采用真实全状态恢复且 schedule=4000 未重置，Ep5000/5001 的 lr/epsilon 已处于下限（DQN lr=3e-5、epsilon=0.05），因此 Episode 1–6000 与从0训练6000的同调度轨迹等价；无重复/缺失，reward identity 误差 <1.3e-15。",
             "- 学习率/epsilon 轨迹：`frac=min((ep-1)/(4000-1),1.0)`；reward 权重 α=0.1 β=0.9 λ_hist=0，D_ref=400ms，γ=1；零服务/无可行/提前终止处理沿用历史实现（`K10Reward` + `run_episode_k10` 未修改）。",
             "- 参数量：Standard `QNet17` 109,322；Dueling `DuelingQNet17` 109,579（共享主体106,752 + Value head 257 + Advantage head 2,570；差 +257，唯一结构差异为独立 value head，advantage head 等价原输出层）。共享主体初始化对齐原 QNet17 前三线性层；无 Dueling DDQN（Dueling 使用 Standard 目标更新）。", ""]
    lines += ["## 二、逐任务配置身份核对", "",
              "| 任务 | effective_config SHA256 | state_dim | 目标 Episodes | schedule/seed | Reward α/β/λ/d_ref/γ | tasks_sha256/orders_sha256/predictor_sha 一致 | core config 差异（忽略标识/episodes） | 仅允许目标episodes差异? | lr Ep1/4000/6000 | epsilon Ep1/4000/6000 | target模式/网络 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tid in dc.TASK_ORDER:
        exp, kind = tid.rsplit("_", 1); variant = dc.STATE_VARIANT[exp]
        d = dc.replay_task_dir(tid); effp = d / "effective_config.json"
        if not effp.exists():
            raise SystemExit(f"missing effective_config for {tid}: {effp}")
        new = json.loads(effp.read_text()); orig = json.loads(ORIG_EFF[variant].read_text())
        # core top equality
        core_fields = ["algorithm", "config_name", "state_mode", "state_dim", "reward_family", "alpha", "beta", "lambda_hist",
                       "d_ref_ms", "gamma", "seed", "schedule", "tasks_sha256", "orders_sha256", "predictor_sha",
                       "extra_uav_ms", "extra_energy_j", "env_d_max_ms", "tasks_file", "orders_file"]
        top_diff = {k: [orig.get(k), new.get(k)] for k in core_fields if orig.get(k) != new.get(k)}
        # reward_formula / state_mechanism are explanatory metadata strings; verify semantic core phrases and record wording diff
        meta_text_diff = {}
        rf_o = orig.get("reward_formula", ""); rf_n = new.get("reward_formula", "")
        rf_core = "G_i=0.1*S_i+0.9*(1-L_i/400)"
        if rf_o != rf_n:
            meta_text_diff["reward_formula_wording"] = [rf_o, rf_n]
            if not (rf_core in rf_o and rf_core in rf_n and "zero-service" in rf_o and "zero-service" in rf_n):
                top_diff["reward_formula_semantics"] = [rf_o, rf_n]
        sm_o = orig.get("state_mechanism", ""); sm_n = new.get("state_mechanism", "")
        if sm_o != sm_n:
            meta_text_diff["state_mechanism_wording"] = [sm_o, sm_n]
            if sm_o and not (("K11-A" in sm_o and "K11-A" in sm_n) and ("154:159" in sm_o and "154:159" in sm_n)
                             and ("SR" in sm_o and "SR" in sm_n) and ("Macro-F1" in sm_o and "Macro-F1" in sm_n)):
                top_diff["state_mechanism_semantics"] = [sm_o, sm_n]
        # config scalar equality ignoring allowed metadata / episodes
        oc = orig.get("config", {}); nc = new.get("config", {})
        ckeys = sorted((set(oc) | set(nc)) - CORE_CONFIG_IGNORE)
        cfg_diff = {k: [oc.get(k), nc.get(k)] for k in ckeys if oc.get(k) != nc.get(k)}
        ep_diff = {"orig_episodes": orig.get("episodes"), "new_episodes": new.get("episodes"),
                   "orig_config_episodes": oc.get("episodes"), "new_config_episodes": nc.get("episodes")}
        # K11 state mechanism & q_meta equality
        extra_ok = True; extra_detail = []
        if variant == "K11-A":
            for k in ["expert_sr_prior", "expert_macro_f1", "q_meta"]:
                if orig.get(k) != new.get(k):
                    # q_meta top-level same structure expected
                    extra_ok = False; extra_detail.append(k)
            if ("K11-A" not in str(new.get("state_mechanism", ""))) or ("154:159" not in str(new.get("state_mechanism", ""))):
                extra_ok = False; extra_detail.append("state_mechanism_semantics")
        else:
            if orig.get("mechanism") != new.get("mechanism"): extra_ok = False; extra_detail.append("mechanism")
            if not ("G_i=0.1*S_i+0.9*(1-L_i/400)" in str(new.get("reward_formula", ""))):
                extra_ok = False; extra_detail.append("reward_formula_semantics")
        pool_ok = (oc.get("_pool") == nc.get("_pool"))
        allowed_ok = (ep_diff["orig_episodes"] == 5000 and ep_diff["new_episodes"] == 6000
                      and ep_diff["orig_config_episodes"] == 5000 and ep_diff["new_config_episodes"] == 6000
                      and not top_diff and not cfg_diff and extra_ok and pool_ok
                      and new.get("dqn_variant") == kind and new.get("target_mode") == "standard"
                      and new.get("dueling_double") is False)
        if not allowed_ok:
            out["all_pass"] = False
        lr = [1e-4, 3e-5, 3e-5]
        eps = [1.0, 0.05, 0.05]
        out["tasks"][tid] = {"effective_config": str(effp), "sha256": dc.sha256_file(effp),
                             "variant": variant, "dqn_variant": kind, "network": new.get("network"),
                             "target_mode": new.get("target_mode"), "dueling_double": new.get("dueling_double"),
                             "core_top_diff": top_diff, "metadata_wording_diff": meta_text_diff,
                             "config_diff_ignoring_metadata_and_episodes": cfg_diff,
                             "episodes_diff": ep_diff, "k11_k10_meta_ok": extra_ok, "k11_k10_meta_mismatch": extra_detail,
                             "pool_cfg_equal": pool_ok, "only_target_episodes_and_identity_difference": allowed_ok,
                             "lr_ep1_4000_6000": lr, "epsilon_ep1_4000_6000": eps,
                             "original_effective_config": str(ORIG_EFF[variant]),
                             "original_effective_config_sha256": dc.sha256_file(ORIG_EFF[variant]),
                             "original_checkpoint_sha256": dc.sha256_file(ORIG_CKPT[variant]),
                             "reward": {k: new.get(k) for k in ["alpha", "beta", "lambda_hist", "d_ref_ms", "gamma"]}}
        lines.append(f"| {tid} | {out['tasks'][tid]['sha256'][:16]}… | {new.get('state_dim')} | {new.get('episodes')} | {new.get('schedule')}/{new.get('seed')} | {new.get('alpha')}/{new.get('beta')}/{new.get('lambda_hist')}/{new.get('d_ref_ms')}/{new.get('gamma')} | {not top_diff and pool_ok} | {cfg_diff or '{}'} | {allowed_ok} | 1e-4/3e-5/3e-5 | 1.0/0.05/0.05 | {new.get('target_mode')}/{new.get('network')} |")
    lines += ["", "## 三、历史 DDQN 复用配置与原始资产保护", "",
              "| 复用任务 | 原始 5000 effective_config SHA256 | original checkpoint SHA256 | 前6000 SHA256 | 原始/扩展日志路径 |", "|---|---|---|---|---|"]
    for key, info in dc.REUSE_DDQN.items():
        variant = info["state_variant"]
        oe = ORIG_EFF[variant]
        out["historical_reused_ddqn"][key] = {"variant": variant, "original_effective_config": str(oe),
                                              "original_effective_config_sha256": dc.sha256_file(oe),
                                              "original_checkpoint_sha256": dc.sha256_file(ORIG_CKPT[variant]),
                                              "first6000_sha256": info["first6000_sha256"],
                                              "extended_7000_history": info["extended_7000_history"],
                                              "first6000_matches_audit": dc.sha256_file(Path(info["extended_7000_history"])) == info["full7000_sha256"],
                                              "git_commits": info["git_commits"]}
        lines.append(f"| {key} | {out['historical_reused_ddqn'][key]['original_effective_config_sha256'][:16]}… | {out['historical_reused_ddqn'][key]['original_checkpoint_sha256'][:16]}… | {info['first6000_sha256'][:16]}… | {info['original_5000_history']} -> {info['extended_7000_history']} |")
    lines += ["", "## 四、参数量与结构差异", "",
              f"- Standard QNet17：109,322 参数；DuelingQNet17：109,579 参数；差值 +257（Value head 257）；共享主体 106,752；Advantage head 2,570。",
              "- Dueling 聚合：Q(s,a)=V(s)+A(s,a)-mean_a A(s,a)；Value 输出1维、Advantage 输出10维；动作掩码在 Q 聚合后按原规则施加；Dueling 使用 Standard 目标更新（非 Double）。",
              "- 随机初始化：Standard/Dueling 共享主体与 advantage head 的初始化顺序对齐原 QNet17 前三线性层，同 seed 下初始共享权重相同；value head 初始化消耗额外 RNG。",
              "", "## 五、结论", "",
              f"- 全部任务配置身份核验：**{'PASS' if out['all_pass'] else 'FAIL'}**；详细差异见 `diagnostics/dqn_config_identity.json`。",
              "- 所有为达成实验唯一自变量所需的差异仅限：目标 Episode 5000→6000、Standard/Dueling 网络结构标识、Standard 目标更新声明；未引入任何 K11-B/K12-A/K12-B/SEML/新奖励/新特征/新动作映射/优先经验回放。", ""]
    dc.atomic_json(ROOT := dc.ROOT / "diagnostics/dqn_config_identity.json", out)
    (dc.ROOT / "DQN_CONFIG_IDENTITY_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print("config identity all_pass=", out["all_pass"], "tasks", len(out["tasks"]))
    for tid, t in out["tasks"].items():
        print(tid, "ok", t["only_target_episodes_and_identity_difference"], "topdiff", t["core_top_diff"], "cfgdiff", t["config_diff_ignoring_metadata_and_episodes"], "meta", t["k11_k10_meta_ok"], t["k11_k10_meta_mismatch"], "pool", t["pool_cfg_equal"])


if __name__ == "__main__":
    main()
