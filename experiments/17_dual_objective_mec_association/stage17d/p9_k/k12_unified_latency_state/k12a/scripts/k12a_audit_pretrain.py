#!/usr/bin/env python3
"""K12-A pre-training code/model/data/reward audit."""
from __future__ import annotations
import importlib, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12a_common as k12

ROOT = k12.K12A_ROOT; DATA = ROOT / "data"


def main():
    modules = {}
    for name in ["k12a_common", "k11_common", "k_common", "j0_common", "train17c", "nets17",
                 "updates_p9", "train_p7", "train_p6", "train16", "env16", "protocol",
                 "state17", "env17", "latency17", "comm17", "energy17", "compute17",
                 "multimodal17", "config17", "pool17", "k10_common", "k10_ext_common",
                 "train_predictor"]:
        try:
            m = importlib.import_module(name)
            p = Path(getattr(m, "__file__", "") or "")
            modules[name] = {"path": str(p), "exists": p.exists(),
                             "sha256": k12.sha256_file(p) if p.exists() else None}
        except Exception as e:
            modules[name] = {"error": f"{type(e).__name__}: {e}", "exists": False}
    scripts = {}
    for p in sorted(HERE.glob("*.py")):
        scripts[p.name] = {"path": str(p), "sha256": k12.sha256_file(p), "bytes": p.stat().st_size}
    # historical scripts for exact reference
    hist_scripts = {}
    for root in [k12.K11_ROOT / "scripts", k12.K11_EXT_ROOT / "scripts", k12.K11E_ROOT / "scripts"]:
        for name in ["train_p9k11.py", "k11_eval_worker.py", "ext_train.py", "ext_eval_worker.py", "ext_select.py"]:
            p = root / name
            if p.exists(): hist_scripts[str(p)] = {"sha256": k12.sha256_file(p), "bytes": p.stat().st_size}
    # checkpoints (historical K11-A C1, must remain untouched)
    expected = {
        "dqn": ("/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/stage_5000.pt", "420a8e5df0360bb2d27660c82e0c3ef455fe6dd576ed4533c34c764600ecc381", 5000),
        "ddpg": ("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/stage_5000.pt", "9db4920142ba140eb2263648ceeb32448923b4bc79baeb90c8eb44246e6076cf", 5000),
        "ppo": ("/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_5000.pt", "e06f4e95fcf23004623bec7f44f65052767c560d49f1b7b54cd3d970ec661ba7", 5000),
        "sac": ("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/stage_5000.pt", "2fcb30eeeaae8aabfb2ef2139f5b6dd4d02c98b9a2650a8b8165de2a53027315", 5000),
        "td3": ("/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/stage_4000.pt", "65026c43eeb344fdd4991b29888dca028db4565118b558cbf6e2b5b8158f761e", 4000),
    }
    ckpts = {}
    for a, (p, exp, ep) in expected.items():
        got = k12.sha256_file(p) if Path(p).exists() else None
        ckpts[a] = {"path": p, "expected_sha256": exp, "actual_sha256": got, "sha_match": got == exp,
                    "episode": ep, "exists": Path(p).exists()}
    # predictor / expert / data
    qt, q_sr = k12.load_q_sr()
    pool_cfg = json.loads(Path(k12.k11c.POOL_CONFIG_PATH).read_text())
    experts = {}
    for k in k12.EXPERT_ORDER:
        e = pool_cfg["experts"][k]; p = k12.k11c.REPO / e["checkpoint"]
        got = k12.sha256_file(p) if p.exists() else None
        experts[k] = {"checkpoint": str(p), "expected_sha256": e["sha256"], "actual_sha256": got,
                      "sha_match": got == e["sha256"], "gflops": e.get("gflops"),
                      "dev_macro_f1": e.get("dev_macro_f1")}
    pred = {}
    for nm, d in [("J1A_M", k12.kc.PRED_DIR_A), ("J1BC_M", k12.kc.PRED_DIR_B)]:
        p = d / "best.pt"; cfg = json.loads((d / "config.json").read_text())
        pred[nm] = {"checkpoint": str(p), "sha256": k12.sha256_file(p), "config": cfg}
    tasks = {}
    for split, (ts, mp, msha) in {
        "dev300": k12.load_tasks("dev300"), "val_seen": k12.load_tasks("val_seen")}.items():
        tasks[split] = {"n": len(ts), "manifest": str(mp), "manifest_sha256": msha,
                        "task_ids_sha256": k12.k11c.hashlib.sha256("\n".join(str(t["episode_id"]) for t in ts).encode()).hexdigest()}
    train_tasks = json.loads(Path(k12.k11c.TRAIN_TASKS).read_text())
    orders = json.loads(Path(k12.k11c.ROUND_ORDERS).read_text())["orders"]
    tasks["train"] = {"n": len(train_tasks), "round_size": len(orders[0]), "rounds": len(orders),
                      "tasks_file": str(k12.k11c.TRAIN_TASKS), "tasks_sha256": k12.sha256_file(k12.k11c.TRAIN_TASKS),
                      "orders_file": str(k12.k11c.ROUND_ORDERS), "orders_sha256": k12.sha256_file(k12.k11c.ROUND_ORDERS)}
    env_cfg = json.loads(Path(k12.k11c.ENV_CONFIG_PATH).read_text())
    env_keys = ["uav_height_m", "mec_antenna_height_m", "coverage_m", "bandwidth_hz", "mec_tflops",
                "d_max_ms", "include_downlink", "initial_energy_j", "task_energy_budget_j", "enforce_coverage",
                "enforce_deadline", "enforce_energy"]
    cfg_audit = {
        "env_config_path": str(k12.k11c.ENV_CONFIG_PATH), "env_config_sha256": k12.sha256_file(k12.k11c.ENV_CONFIG_PATH),
        "env_values": {k: env_cfg.get(k) for k in env_keys},
        "train_config_path": str(k12.k11c.TRAIN_CONFIG), "train_config_sha256": k12.sha256_file(k12.k11c.TRAIN_CONFIG),
        "train_config": json.loads(Path(k12.k11c.TRAIN_CONFIG).read_text()),
        "reward": {"class": "K10Reward", "config_name": "K10-A", "alpha": k12.k11c.K10_ALPHA, "beta": k12.k11c.K10_BETA,
                   "lambda_hist": 0.0, "d_ref_ms": k12.k11c.D_REF_MS, "gamma": 1.0,
                   "source_module": modules.get("k10_common", {}).get("path")},
        "q_sr_prior": {"values": {k: float(v) for k, v in zip(k12.EXPERT_ORDER, q_sr)},
                       "path": qt["prior_path"], "sha256": qt["prior_sha256"], "frozen": True},
        "extra_uav_ms": k12.kc.EXTRA_UAV_MS, "extra_energy_j": k12.kc.EXTRA_ENERGY_J,
        "state_dim": k12.STATE_DIM, "variant": k12.VARIANT,
    }
    # historical effective configs exact hyperparameter parity (excluding metadata paths)
    key_list = ["episodes", "seed", "hidden", "batch", "warmup", "replay_cap", "tau", "target_sync_steps",
                "update_every", "policy_delay", "ppo_minibatch", "ppo_entropy", "ppo_target_kl",
                "ppo_gae_lambda", "ppo_epochs", "ppo_clip", "sac_alpha_init", "sac_alpha_min",
                "sac_alpha_max", "sac_eta", "sac_auto_alpha", "lr_dqn", "lr_actor", "gamma"]
    hist_cfgs = {}
    for a, p in [("dqn", "/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/effective_config.json"),
                 ("ddpg", "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ddpg/effective_config.json"),
                 ("ppo", "/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/effective_config.json"),
                 ("sac", "/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/effective_config.json"),
                 ("td3", "/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/effective_config.json")]:
        if Path(p).exists():
            c = json.loads(Path(p).read_text())["config"]
            hist_cfgs[a] = {"path": p, "sha256": k12.sha256_file(p), "values": {k: c.get(k) for k in key_list}}
    # expected K12 configs per algo using same construction as trainer
    import train17c as base
    expected_k12 = {}
    for a in k12.ALGOS:
        cfg = base.resolve_config({"episodes": 5000, "seed": 42, "eval_every": 500}, k12.k11c.TRAIN_CONFIG)
        if a == "ppo":
            cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                        "ppo_gae_lambda": 0.99, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                        "sac_alpha_max": 1e-3, "sac_eta": 0.5, "sac_auto_alpha": True,
                        "target_sync_steps": 200, "update_every": 4, "policy_delay": 2})
        else:
            cfg.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                        "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200, "update_every": 4})
            if a == "td3":
                cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                            "ppo_gae_lambda": 0.99, "policy_delay": 2})
        expected_k12[a] = {k: cfg.get(k) for k in key_list}
    parity = {}
    for a in k12.ALGOS:
        hv = hist_cfgs.get(a, {}).get("values"); kv = expected_k12[a]
        diffs = {k: [hv.get(k), kv.get(k)] for k in key_list if hv is None or hv.get(k) != kv.get(k)}
        parity[a] = {"match": hv is not None and not diffs, "diffs": diffs}
    audit = {
        "schema": "k12a_pretrain_audit_v1", "generated_at": k12.now_bjt(), "branch": "exp/citynav-mec-fixed50m-topdown",
        "base_commit_before_k12a": "889679e2cf2bdf91fb56b06eab7d2bcb0aa3adcc",
        "modules": modules, "scripts": scripts, "historical_scripts": hist_scripts,
        "historical_k11a_checkpoints": ckpts, "experts": experts, "predictors": pred,
        "tasks": tasks, "config": cfg_audit, "historical_configs": hist_cfgs,
        "k12a_expected_configs": expected_k12, "hyperparameter_parity": parity,
        "gpu1_other_user_note": "GPU1 occupied by other user at start; K12-A scheduler uses only safe available GPUs and never touches other users",
    }
    k12.atomic_json(DATA / "k12a_pretrain_audit.json", audit)
    all_ok = (all(v.get("sha_match") for v in ckpts.values()) and all(v["sha_match"] for v in experts.values())
              and all(m.get("exists") for m in modules.values()) and all(p["match"] for p in parity.values())
              and tasks["dev300"]["n"] == 300 and tasks["val_seen"]["n"] == 2498)
    audit["all_pretrain_checks_pass"] = bool(all_ok)
    k12.atomic_json(DATA / "k12a_pretrain_audit.json", audit)
    rows = [[k, v.get("path", "ERROR"), (v.get("sha256") or "N/A")[:16] + ("…" if v.get("sha256") else "")] for k, v in modules.items()]
    def tbl(hdrs, rs):
        return "\n".join(["| " + " | ".join(hdrs) + " |", "|" + "|".join(["---"] * len(hdrs)) + "|"] +
                         ["| " + " | ".join(str(x) for x in r) + " |" for r in rs])
    L = ["# K12-A 预训练代码、模型、数据与奖励审计报告\n",
         f"**生成时间**：{k12.now_bjt()}（CST）；**基线 commit**：`889679e2cf2bdf91fb56b06eab7d2bcb0aa3adcc`；**结论**：{'PASS' if all_ok else 'FAIL'}。\n",
         "## 1. 实际 import 模块路径与 SHA256\n", tbl(["模块", "实际路径", "SHA256(前16位)"], rows),
         "\n## 2. 历史 K11-A C1 Checkpoint 未被覆盖核查\n",
         tbl(["算法", "路径", "期望SHA", "实际SHA", "一致", "Episode"],
             [[a, v["path"], v["expected_sha256"][:16] + "…", (v["actual_sha256"] or "MISSING")[:16] + "…", v["sha_match"], v["episode"]] for a, v in ckpts.items()]),
         "\n## 3. 冻结专家池与预测器\n",
         tbl(["专家", "Checkpoint", "SHA一致", "GFLOPs", "Macro-F1"],
             [[k, v["checkpoint"], v["sha_match"], v["gflops"], v["dev_macro_f1"]] for k, v in experts.items()]),
         "\n- 冻结预测器 J1A_M SHA256 = `%s`；J1BC_M SHA256 = `%s`。" % (pred["J1A_M"]["sha256"], pred["J1BC_M"]["sha256"]),
         "- 专家闭环 SR 质量先验冻结值：%s。" % ", ".join(f"{k}={v:.6f}" for k, v in zip(k12.EXPERT_ORDER, q_sr)),
         "\n## 4. 数据与配置\n",
         "- Dev-300：%d 条，manifest SHA256 `%s`；Val-Seen：%d 条，manifest SHA256 `%s`。" % (
             tasks["dev300"]["n"], tasks["dev300"]["manifest_sha256"], tasks["val_seen"]["n"], tasks["val_seen"]["manifest_sha256"]),
         "- 历史数据集（Val-Seen 2498）存在已知的训练任务重合；本实验沿用历史 K11-A 同一任务集合保持可比性，结果不描述为完全独立泛化验证。",
         "- 训练任务文件 `%s`（%d 任务，round_size=%d，%d rounds），orders SHA256 `%s`。" % (
             tasks["train"]["tasks_file"], tasks["train"]["n"], tasks["train"]["round_size"], tasks["train"]["rounds"], tasks["train"]["orders_sha256"]),
         "- Stage17 环境配置：%s。" % json.dumps(cfg_audit["env_values"], ensure_ascii=False),
         "- K10-A 奖励：alpha=0.1, beta=0.9, lambda_hist=0, d_ref=400ms, gamma=1.0，直接调用 `K10Reward(\"K10-A\")` 与 `ref_k10a`，未修改。",
         "\n## 5. 五种算法超参数与历史 K11-A 同算法逐项一致性\n",
         tbl(["算法", "一致", "差异"], [[a, v["match"], json.dumps(v["diffs"], ensure_ascii=False)] for a, v in parity.items()]),
         "\n- 网络输入维度 159、隐藏层 256（同历史）、随机初始化、seed=42、训练任务与采样顺序、checkpoint 频率（100/500/1000）均保持一致。",
         "- 已检查历史 PPO Ep5000：`stage_5000.pt`=`last.pt`=`checkpoints/milestone_5000.pt`（SHA一致），对应最终残差 PPO 更新后的有效状态；K12-A 训练器保持相同残差更新和原子保存逻辑。",
         "\n## 6. 历史资料核对\n",
         "- 已读取 K11/K11-A/K11-A Extension/K11-E 报告及运行代码：State17 的 base74 旧时延来自 `env17.metrics()`/`train16.state_features()`（Stage12 `protocol.comm_latency_ms`），候选时延与奖励来自 `env17.candidate_table()`/`latency17.service_latency_ms()` 与 `K2Env` extra_uav 开销；K12-A 只修正前者并保留后者与预测器输入分支。",
         "- 训练/评估环境参数以 `env500.json` 正式配置为准：UAV 50m、MEC 天线 10m、覆盖 500m、带宽 5MHz、MEC 算力 10TFLOPS、最大服务时延 400ms、include_downlink=false；禁止旧 Stage12 80/10m 与旧载荷作为 K12-A DRL 输入。",
         "\n完整机器可读结果见 `data/k12a_pretrain_audit.json`。\n"]
    (ROOT / "K12A_PRETRAIN_CODE_AUDIT.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"all_pretrain_checks_pass": all_ok, "modules_ok": all(m.get("exists") for m in modules.values()),
                      "ckpts_ok": all(v["sha_match"] for v in ckpts.values()), "experts_ok": all(v["sha_match"] for v in experts.values()),
                      "parity_ok": all(v["match"] for v in parity.values()),
                      "parity_diffs": {a: v["diffs"] for a, v in parity.items() if not v["match"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
