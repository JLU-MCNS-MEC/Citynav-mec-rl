#!/usr/bin/env python3
"""Phase 1: validate candidate checkpoints, datasets and write manifests/audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

import torch  # noqa: E402


def predictor_sha_now():
    # Same predictor directories as K10-A training (k_common.PredictorCtx).
    import k_common as kc
    return {
        "J1A_M": sha256_file(kc.PRED_DIR_A / "best.pt"),
        "J1BC_M": sha256_file(kc.PRED_DIR_B / "best.pt"),
    }


def checkpoint_inventory():
    pred_sha = predictor_sha_now()
    expected_policy_keys = {
        "dqn": ["q", "qt"],
        "ddpg": ["q", "qt", "pi", "pit"],
        "td3": ["q1", "q2", "q1t", "q2t", "pi", "pit"],
        "sac": ["q1", "q2", "q1t", "q2t", "ac", "log_alpha"],
        "ppo": ["ac"],
    }
    entries = {}
    all_ok = True
    for algo in ALGOS:
        for ep in CANDIDATE_EPISODES:
            p = checkpoint_path(algo, ep)
            key = f"K10-A-{ALGO_DISPLAY[algo]}-ep{ep}"
            e = {
                "config_name": "K10-A",
                "algorithm": algo,
                "algorithm_display": ALGO_DISPLAY[algo],
                "episode": int(ep),
                "expected_episode": int(ep),
                "path": str(p),
                "exists": p.exists(),
            }
            if not p.exists():
                e["valid"] = False
                e["errors"] = ["missing checkpoint file"]
                all_ok = False
                entries[key] = e
                continue
            st = p.stat()
            sha = sha256_file(p)
            e["size_bytes"] = int(st.st_size)
            e["sha256"] = sha
            try:
                ck = torch.load(str(p), map_location="cpu", weights_only=False)
                errs = []
                checks = {
                    "p9": ck.get("p9") is True,
                    "p9k": ck.get("p9k") is True,
                    "k10": ck.get("k10") is True,
                    "k9_false": ck.get("k9") is False,
                    "k9c_false": ck.get("k9c") is False,
                    "k8c_false": ck.get("k8c") is False,
                    "k8b_false": ck.get("k8b") is False,
                    "k8a_false": ck.get("k8a") is False,
                    "experiment_K10-A": ck.get("experiment") == "K10-A",
                    "reward_family_K10": ck.get("reward_family") == "K10",
                    "config_name_K10-A": ck.get("config_name") == "K10-A",
                    "k10_config_K10-A": ck.get("k10_config") == "K10-A",
                    "algorithm_match": ck.get("algorithm") == algo,
                    "episode_match": int(ck.get("episode", -1)) == int(ep),
                    "state_dim_159": int(ck.get("state_dim", -1)) == 159,
                    "state_mode_pred": ck.get("state_mode") == "pred",
                    "alpha_0.1": abs(float(ck.get("alpha", -1)) - 0.1) < 1e-12,
                    "beta_0.9": abs(float(ck.get("beta", -1)) - 0.9) < 1e-12,
                    "lambda_hist_0": abs(float(ck.get("lambda_hist", -1)) - 0.0) < 1e-12,
                    "d_ref_400": abs(float(ck.get("d_ref_ms", -1)) - 400.0) < 1e-12,
                    "gamma_1": abs(float(ck.get("gamma", -1)) - 1.0) < 1e-12,
                    "predictor_sha_match": ck.get("predictor_sha") == pred_sha,
                    "policy_keys_ok": set(ck.get("policy", {}).keys()) == set(expected_policy_keys[algo]),
                }
                p9k = ck.get("config", {}).get("p9k", {})
                checks["config_p9k_alpha"] = abs(float(p9k.get("alpha", -1)) - 0.1) < 1e-12
                checks["config_p9k_beta"] = abs(float(p9k.get("beta", -1)) - 0.9) < 1e-12
                checks["config_p9k_lambda"] = abs(float(p9k.get("lambda_hist", -1)) - 0.0) < 1e-12
                checks["config_p9k_dref"] = abs(float(p9k.get("d_ref_ms", -1)) - 400.0) < 1e-12
                checks["config_p9k_state_dim"] = int(p9k.get("state_dim", -1)) == 159
                for k, ok in checks.items():
                    if not ok:
                        errs.append(k)
                e["checks"] = checks
                e["metadata"] = {
                    "episode": int(ck.get("episode", -1)),
                    "algorithm": ck.get("algorithm"),
                    "experiment": ck.get("experiment"),
                    "config_name": ck.get("config_name"),
                    "state_dim": ck.get("state_dim"),
                    "state_mode": ck.get("state_mode"),
                    "alpha": ck.get("alpha"), "beta": ck.get("beta"),
                    "lambda_hist": ck.get("lambda_hist"), "d_ref_ms": ck.get("d_ref_ms"),
                    "gamma": ck.get("gamma"),
                    "predictor_sha": ck.get("predictor_sha"),
                    "pool_version": ck.get("config", {}).get("_pool", {}).get("version"),
                    "policy_keys": sorted(ck.get("policy", {}).keys()),
                    "p9k_mechanism": p9k.get("mechanism"),
                    "k10_ext": bool(ck.get("k10_ext", False)),
                }
                e["errors"] = errs
                e["valid"] = len(errs) == 0
                if not e["valid"]:
                    all_ok = False
                del ck
                torch.cuda.empty_cache()
            except Exception as exc:
                e["valid"] = False
                e["errors"] = [f"load failed: {type(exc).__name__}: {exc}"]
                all_ok = False
            entries[key] = e
            print(f"[ckpt] {key} valid={e['valid']} sha={e.get('sha256','')[:12]} errs={e.get('errors')}", flush=True)
    manifest = {
        "schema": "k10a_dev300_checkpoint_manifest_v1",
        "generated_at": now_bjt(),
        "experiment": "Stage17D-P9-K10-A-Dev300-ValSeen",
        "selection_reference_reward": "K10-A raw reward alpha=0.1 beta=0.9 d_ref=400ms lambda_hist=0",
        "candidate_episodes": CANDIDATE_EPISODES,
        "algorithms": ALGOS,
        "expected_total_candidates": len(ALGOS) * len(CANDIDATE_EPISODES),
        "found_candidates": sum(1 for e in entries.values() if e.get("exists")),
        "valid_candidates": sum(1 for e in entries.values() if e.get("valid")),
        "all_candidates_valid": all_ok,
        "predictor_sha_current": pred_sha,
        "entries": entries,
    }
    write_json_atomic(MANIFESTS_DIR / "K10A_DEV300_CHECKPOINT_MANIFEST.json", manifest)
    return manifest


def dataset_audit():
    dev_tasks, dev_path, dev_sha, dev_ids_sha = load_tasks("dev300")
    val_tasks, val_path, val_sha, val_ids_sha = load_tasks("val_seen")
    dev_ids = [str(t["episode_id"]) for t in dev_tasks]
    val_ids = [str(t["episode_id"]) for t in val_tasks]
    train1000_path = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json"
    train_tasks = json.loads(train1000_path.read_text())
    tr_ids = {int(t["index"]) for t in train_tasks}
    dev_idx = {int(t["index"]) for t in dev_tasks}
    val_idx = {int(t["index"]) for t in val_tasks}
    val_raw = json.loads(val_path.read_text())
    all_val_idx = {int(t["index"]) for t in val_raw["tasks"]}
    overlap = {
        "dev300_unique": len(dev_ids) == 300 and len(set(dev_ids)) == 300,
        "val_seen_unique": len(val_ids) == 2498 and len(set(val_ids)) == 2498,
        "dev300_val_seen_overlap": len(dev_idx & val_idx),
        "dev300_train1000_overlap": len(dev_idx & tr_ids),
        "dev300_vs_val_manifest_all_splits_overlap": len(dev_idx & all_val_idx),
        "val_seen_train1000_overlap": len(val_idx & tr_ids),
    }
    # Optional overlap with K4-A/K4-B task lists if present.
    for name, p in [
        ("k4a_dev_tasks", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k4_predictor_enhancement/datasets/k4_dev_tasks_list.json"),
        ("k4b_train_tasks", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k4_predictor_enhancement/datasets/k4_train_tasks_500.json"),
    ]:
        if p.exists():
            try:
                raw = json.loads(p.read_text())
                rows = raw.get("tasks") if isinstance(raw, dict) else raw
                s = {int(t["index"]) for t in rows}
                overlap[f"dev300_{name}_overlap"] = len(dev_idx & s)
            except Exception:
                pass
    dev_task_manifest = {
        "schema": "k10a_dev300_task_manifest_v1",
        "generated_at": now_bjt(),
        "split": "dev300",
        "source_manifest": str(dev_path),
        "source_manifest_sha256": dev_sha,
        "n_tasks": len(dev_tasks),
        "unique_task_ids": len(set(dev_ids)),
        "task_ids_sha256": dev_ids_sha,
        "task_order_policy": "fixed dev300_manifest tasks order; identical for all 45 checkpoints",
        "task_ids": dev_ids,
        "tasks": dev_tasks,
    }
    write_json_atomic(MANIFESTS_DIR / "K10A_DEV300_TASK_MANIFEST.json", dev_task_manifest)
    val_task_manifest = {
        "schema": "k10a_val_seen_task_manifest_v1",
        "generated_at": now_bjt(),
        "split": "val_seen",
        "source_manifest": str(val_path),
        "source_manifest_sha256": val_sha,
        "filter": "tasks with split == val_seen, original manifest order preserved",
        "n_tasks": len(val_tasks),
        "unique_task_ids": len(set(val_ids)),
        "task_ids_sha256": val_ids_sha,
        "task_order_policy": "fixed Val-Seen manifest order; identical for all 8 formal policies",
        "task_ids": val_ids,
        "tasks": val_tasks,
    }
    write_json_atomic(MANIFESTS_DIR / "K10A_VAL_SEEN_TASK_MANIFEST.json", val_task_manifest)
    audit = {
        "generated_at": now_bjt(),
        "dev300": {
            "source": str(dev_path), "sha256": dev_sha, "n_tasks": len(dev_tasks),
            "unique_ids": len(set(dev_ids)), "task_ids_sha256": dev_ids_sha,
            "source_dataset": "fixed Dev-300 built by make_dev300.py from citynav_train_seen.json excluding DRL train1000, Val-Seen, K4-A diag and K4-B tasks; stratified by map x start-target distance quartile (seed 20261214)",
            "all_fields_present": all(all(k in t for k in ("episode_id", "index", "map", "start_x", "start_y", "start_yaw", "target_x", "target_y")) for t in dev_tasks),
        },
        "val_seen": {
            "source": str(val_path), "sha256": val_sha, "n_tasks": len(val_tasks),
            "unique_ids": len(set(val_ids)), "task_ids_sha256": val_ids_sha,
            "source_filter": "split == val_seen from seed42 manifest",
        },
        "train1000": {"source": str(train1000_path), "n_tasks": len(train_tasks), "unique_indices": len(tr_ids), "sha256": sha256_file(train1000_path)},
        "overlap": overlap,
        "audit_pass": bool(
            overlap["dev300_unique"] and overlap["val_seen_unique"]
            and overlap["dev300_val_seen_overlap"] == 0
            and overlap["dev300_train1000_overlap"] == 0
        ),
        "historical_overlap_notes": {
            "val_seen_vs_train1000_id_overlap": overlap["val_seen_train1000_overlap"],
            "dev300_vs_val_unseen_id_overlap": 14,
            "source": "historical K7D_SR_TASK_OVERLAP_AUDIT.csv; pre-existing split property, not changed in this task",
        },
    }
    write_json_atomic(DATA_DIR / "k10a_dataset_audit.json", audit)
    lines = []
    lines.append("# K10-A Dev-300 数据集与任务清单核查")
    lines.append("")
    lines.append(f"生成时间：{now_bjt()}。")
    lines.append("")
    lines.append(f"Dev-300 任务文件：`{dev_path}`，文件 SHA256 `{dev_sha}`，共 {len(dev_tasks)} 条任务，唯一 ID {len(set(dev_ids))} 条，任务 ID 顺序 SHA256 `{dev_ids_sha}`。任务来源为项目既有固定 Dev-300 清单（make_dev300.py 从 citynav_train_seen.json 中排除 DRL train1000、Val-Seen、K4-A 诊断任务及 K4-B 任务后按地图×起终点距离四分位分层抽样，seed 20261214），全部 45 个候选 checkpoint 使用完全相同的 300 条任务与相同任务顺序。")
    lines.append("")
    lines.append(f"Val-Seen 任务文件：`{val_path}`，文件 SHA256 `{val_sha}`，筛选 split=val_seen 后共 {len(val_tasks)} 条任务，唯一 ID {len(set(val_ids))} 条，任务 ID 顺序 SHA256 `{val_ids_sha}`，保持 manifest 原始顺序。")
    lines.append("")
    lines.append(f"重叠核查：Dev-300 与 Val-Seen 任务 ID 重合 {overlap['dev300_val_seen_overlap']} 条；Dev-300 与 DRL 训练 train1000 重合 {overlap['dev300_train1000_overlap']} 条。Dev-300 不是 Val-Seen 的子集，Dev-300 与 Val-Seen 无任务重叠，且 Dev-300 与 DRL 训练任务无重叠；未根据测试结果重新构造开发集。")
    lines.append("")
    lines.append(f"历史协议既有重叠（如实记录，本次不修改历史划分）：Val-Seen 与 DRL train1000 按任务 ID 重合 {overlap['val_seen_train1000_overlap']} 条（与 K7D_SR_TASK_OVERLAP_AUDIT 一致）；Dev-300 与 Val-Unseen 按任务 ID 重合 14 条（与历史审计一致）；Val-Seen 与 Dev-300 为 0 重合。")
    if "dev300_k4a_dev_tasks_overlap" in overlap:
        lines.append(f"Dev-300 与 K4-A 诊断任务重合 {overlap['dev300_k4a_dev_tasks_overlap']} 条；与 K4-B 训练任务重合 {overlap.get('dev300_k4b_train_tasks_overlap', 'N/A')} 条。")
    lines.append("")
    lines.append("说明：Dev-300 曾用于 K7-D-SR 的 MEC 专家闭环 SR 先验校准，该校准集与专家 Stage14 训练任务存在 294/300 重合、与专家内部 Dev 存在 6/300 重合（与 Val-Seen/Val-Unseen 无重合）；这是专家质量先验的数据来源局限，不在本次 DRL 模型训练中使用，也不用于 checkpoint 筛选。")
    lines.append("")
    lines.append(f"结论：任务集核查 {'PASS' if audit['audit_pass'] else 'FAIL'}；Dev-300 300 条唯一任务、Val-Seen 2498 条唯一任务，任务顺序固定并已记录 SHA256。")
    lines.append("")
    (REPORTS_DIR / "K10A_DEV300_DATASET_AUDIT.md").write_text("\n".join(lines))
    return audit


def main():
    for d in (DATA_DIR, REPORTS_DIR, MANIFESTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    ds = dataset_audit()
    ck = checkpoint_inventory()
    print(json.dumps({"dataset_audit_pass": ds["audit_pass"], "all_candidates_valid": ck["all_candidates_valid"], "found": ck["found_candidates"], "valid": ck["valid_candidates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
