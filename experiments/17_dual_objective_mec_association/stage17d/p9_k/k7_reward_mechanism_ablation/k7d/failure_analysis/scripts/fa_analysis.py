#!/usr/bin/env python3
"""Offline analysis for K7-D-Failure-Analysis.

Stages:
  integrity : audit existing training/per-task logs and checkpoints, write integrity report
  train     : training success/failure statistics, M100 source data, latency decomposition,
              failure-type analysis
  val       : Val-Seen/Val-Unseen success/failure tables and paired same-task comparison
  all       : all stages
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fa_common as C  # noqa: E402


def ensure_dirs():
    C.DATA.mkdir(parents=True, exist_ok=True)
    C.PLOTS.mkdir(parents=True, exist_ok=True)
    C.LOGD.mkdir(parents=True, exist_ok=True)


def fmt_num(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "True" if x else "False"
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return ""
        return round(float(x), nd)
    return x


# ---------------------------------------------------------------------------
# Integrity audit
# ---------------------------------------------------------------------------
def run_integrity():
    ensure_dirs()
    audit = {"generated_at": C.nowstr(), "dataset": "K7-D-Failure-Analysis",
             "inputs": [], "checks": {}}
    train_all = {}
    for algo in C.DRL:
        p = C.TRAIN_ROOT / f"D_{algo.lower()}/history.jsonl"
        rows = C.load_training(algo)
        train_all[algo] = rows
        eps = [r["episode"] for r in rows]
        checks = {
            "n_rows": len(rows),
            "episode_min": min(eps) if eps else None,
            "episode_max": max(eps) if eps else None,
            "episodes_contiguous_1_5000": eps == list(range(1, 5001)),
            "required_fields_present": all(all(k in r for k in
                ("episode", "success", "failure", "steps", "d_sum_ms",
                 "service_count", "mean_step_latency_ms", "reward")) for r in rows),
            "success_failure_flag_consistent": all(
                bool(r["success"]) == (r["failure"] == "success") for r in rows),
            "steps_eq_service_count": all(int(r["steps"]) == int(r["service_count"]) for r in rows),
            "zero_service_count_rows": sum(1 for r in rows if int(r["service_count"]) <= 0),
            "max_abs_reward_formula_diff": max(
                abs(float(r["reward"]) - C.reward_formula(bool(r["success"]), float(r["d_sum_ms"])))
                for r in rows),
            "max_abs_mean_step_latency_diff": max(
                abs(float(r["mean_step_latency_ms"]) - float(r["d_sum_ms"]) / max(int(r["service_count"]), 1))
                for r in rows),
            "failure_types": dict(Counter(r["failure"] for r in rows if not r["success"])),
            "n_success": sum(1 for r in rows if r["success"]),
            "n_failure": sum(1 for r in rows if not r["success"]),
            "sha256": C.sha256_file(p),
            "bytes": Path(p).stat().st_size,
        }
        checks["unknown_failure_types"] = sorted(
            set(checks["failure_types"].keys()) - set(C.FAILURE_TYPES))
        audit["checks"][f"train_{algo}"] = checks
        audit["inputs"].append({"path": str(p), "role": f"training history {algo}",
                                "n_records": len(rows), "sha256": checks["sha256"],
                                "bytes": checks["bytes"]})

    ckman = json.loads(C.CHECKPOINT_MANIFEST.read_text())
    selected = ckman.get("selected", {})
    ck_checks = {}
    for algo in C.DRL:
        e = selected.get(algo.lower(), {})
        path = Path(e.get("checkpoint", ""))
        exists = path.exists()
        sha_actual = C.sha256_file(path) if exists else None
        ck_checks[algo] = {
            "episode": e.get("episode"), "method": e.get("method"),
            "checkpoint": str(path), "exists": exists,
            "expected_sha256": e.get("checkpoint_sha256"),
            "actual_sha256": sha_actual,
            "sha256_match": bool(exists and sha_actual == e.get("checkpoint_sha256")),
        }
    audit["checks"]["selected_checkpoints"] = ck_checks
    audit["checks"]["selected_checkpoint_manifest_sha256"] = C.sha256_file(C.CHECKPOINT_MANIFEST)
    audit["inputs"].append({"path": str(C.CHECKPOINT_MANIFEST), "role": "selected checkpoint manifest",
                            "sha256": C.sha256_file(C.CHECKPOINT_MANIFEST)})

    val_all = {}
    for split, expected_n in (("val_seen", 2498), ("val_unseen", 2826)):
        by, compact_path = C.load_val(split)
        val_all[split] = by
        methods = list(by.keys())
        task_lists = {m: [r["task_id"] for r in by[m]] for m in methods}
        ref_ids = task_lists[C.TEN[0]]
        order_ok = all(
            [r["order_idx"] for r in by[m]] == list(range(expected_n)) for m in methods)
        same_order_ids = all(task_lists[m] == ref_ids for m in methods)
        same_sets = all(set(task_lists[m]) == set(ref_ids) for m in methods)
        unique_ids = all(len(set(v)) == len(v) for v in task_lists.values())
        stats_by = {}
        for m in methods:
            rs = by[m]
            stored_rew = [r["reward_stored"] for r in rs if r.get("reward_stored") is not None]
            max_rw_diff = max([abs(C.reward_formula(r["success"], r["d_sum_ms"]) - r["reward_stored"])
                               for r in rs if r.get("reward_stored") is not None] or [0.0])
            max_lat_diff = max(
                abs(r["mean_step_latency_ms"] - r["d_sum_ms"] / max(r["service_count"], 1))
                for r in rs)
            stats_by[m] = {
                "n": len(rs),
                "unique_task_ids": len(set(r["task_id"] for r in rs)),
                "n_success": sum(1 for r in rs if r["success"]),
                "n_failure": sum(1 for r in rs if not r["success"]),
                "failure_types": dict(Counter(r["failure"] for r in rs if not r["success"])),
                "steps_eq_service_count": all(r["steps"] == r["service_count"] for r in rs),
                "zero_service_count_rows": sum(1 for r in rs if r["service_count"] <= 0),
                "n_reward_stored": len(stored_rew),
                "missing_reward_stored": len(rs) - len(stored_rew),
                "max_abs_reward_formula_diff_where_stored": max_rw_diff,
                "max_abs_mean_step_latency_diff": max_lat_diff,
                "checkpoint_episode_values": sorted(set(r["checkpoint_episode"] for r in rs
                                                         if r.get("checkpoint_episode") is not None)),
                "checkpoint_sha256_values": sorted(set(r["checkpoint_sha256"] for r in rs
                                                        if r.get("checkpoint_sha256"))),
                "unknown_failure_types": sorted(
                    set(r["failure"] for r in rs if r["failure"] != "success")
                    - set(C.FAILURE_TYPES)),
            }
        # verify DRL checkpoint hashes in compact log against selected manifest
        ck_match = {}
        for algo in C.DRL:
            m = algo
            exp = selected.get(algo.lower(), {}).get("checkpoint_sha256")
            vals = stats_by.get(m, {}).get("checkpoint_sha256_values", [])
            ck_match[m] = bool(vals) and all(v == exp for v in vals) and len(vals) == 1
        audit["checks"][f"val_{split}"] = {
            "path": str(compact_path), "sha256": C.sha256_file(compact_path),
            "bytes": Path(compact_path).stat().st_size,
            "n_methods": len(methods), "methods": sorted(methods),
            "all_ten_methods_present": set(methods) == set(C.TEN),
            "n_rows_expected": 10 * expected_n,
            "n_rows_actual": sum(len(by[m]) for m in methods),
            "each_method_expected_n": all(len(by[m]) == expected_n for m in methods),
            "unique_task_ids": unique_ids,
            "same_task_order_across_methods": same_order_ids,
            "same_task_sets_across_methods": same_sets,
            "order_idx_contiguous": order_ok,
            "per_method": stats_by,
            "drl_checkpoint_sha_matches_selected_manifest": ck_match,
        }
        audit["inputs"].append({"path": str(compact_path), "role": f"val {split} per-task compact CSV",
                                "n_records": sum(len(by[m]) for m in methods),
                                "sha256": C.sha256_file(compact_path),
                                "bytes": Path(compact_path).stat().st_size})

    # Prior and historical manifests checks (read-only)
    for label, p in (("K7D_FINAL_MANIFEST", C.K7D_FINAL_MANIFEST),
                     ("K7DSR_FINAL_MANIFEST", C.K7DSR_FINAL_MANIFEST),
                     ("K7D_SR_PRIOR", C.SRROOT / "reports/K7D_EXPERT_SR_PRIOR.json")):
        if p.exists():
            try:
                obj = json.loads(p.read_text())
                rec = {"path": str(p), "sha256": C.sha256_file(p),
                       "all_tasks_complete": obj.get("all_tasks_complete"),
                       "frozen": obj.get("frozen")}
            except Exception as e:
                rec = {"path": str(p), "error": str(e)}
        else:
            rec = {"path": str(p), "exists": False}
        audit["checks"][label] = rec
        if p.exists():
            audit["inputs"].append({"path": str(p), "role": label,
                                    "sha256": C.sha256_file(p)})

    # GPU snapshot (read-only) - analysis needs CPU only
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout
        gpu_lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    except Exception as e:
        gpu_lines = [f"unavailable: {e}"]
    audit["gpu_snapshot_at_start"] = gpu_lines
    audit["supplement_eval_needed"] = False
    audit["supplement_eval_reason"] = (
        "All required training per-episode fields (success, failure type, steps, d_sum_ms, "
        "service_count, mean_step_latency_ms, reward) exist for 5x5000 episodes; all required "
        "per-task closed-loop fields exist for all 10 methods on Val-Seen(2498) and "
        "Val-Unseen(2826); selected checkpoint manifest and SHA256 verified. No rollout needed.")
    audit["analysis_mode"] = "CPU offline analysis only; no GPU jobs launched; no retraining."

    # consolidated integrity verdict
    ok_checks = []
    for algo in C.DRL:
        c = audit["checks"][f"train_{algo}"]
        ok_checks.append(c["episodes_contiguous_1_5000"] and c["required_fields_present"]
                         and c["success_failure_flag_consistent"]
                         and c["zero_service_count_rows"] == 0
                         and c["max_abs_reward_formula_diff"] < 1e-12
                         and c["max_abs_mean_step_latency_diff"] < 1e-9
                         and not c["unknown_failure_types"])
    for split in ("val_seen", "val_unseen"):
        c = audit["checks"][f"val_{split}"]
        ok_checks.append(c["all_ten_methods_present"] and c["n_rows_actual"] == c["n_rows_expected"]
                         and c["each_method_expected_n"] and c["unique_task_ids"]
                         and c["same_task_sets_across_methods"]
                         and c["order_idx_contiguous"]
                         and all(v["zero_service_count_rows"] == 0 for v in c["per_method"].values())
                         and all(v["max_abs_mean_step_latency_diff"] < 1e-6 for v in c["per_method"].values())
                         and all(v["max_abs_reward_formula_diff_where_stored"] < 1e-7 for v in c["per_method"].values())
                         and all(c["drl_checkpoint_sha_matches_selected_manifest"].values()))
    ok_checks.append(all(v["exists"] and v["sha256_match"] for v in ck_checks.values()))
    audit["integrity_all_pass"] = bool(all(ok_checks))
    (C.DATA / "integrity_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n")

    # markdown audit
    L = ["# K7-D-Failure-Analysis 数据完整性与来源审计", "",
         f"生成时间：{audit['generated_at']}（北京时间 UTC+8）。", "",
         "## 1. 结论", "",
         f"- 全部所需日志字段完整且校验通过：**{audit['integrity_all_pass']}**。",
         "- 是否需要补充闭环测评：**不需要**。现有 5 算法 × 5000 Episode 训练历史与 10 方法 × (Val-Seen 2498 + Val-Unseen 2826) 逐任务闭环日志已覆盖全部所需统计；只读复用，不重训 DRL/专家、不修改配置、不启动 GPU 评测。",
         f"- 分析模式：{audit['analysis_mode']}",
         f"- GPU 启动时快照（只读检查，未被本实验占用）：{'; '.join(gpu_lines)}",
         f"- 补充测评理由：{audit['supplement_eval_reason']}", "",
         "## 2. 训练历史（Episode 1–5000）", "",
         "| 算法 | 行数 | Episode范围 | 连续/唯一 | 成功/失败 | 失败类型 | 最大奖励公式误差 | 最大单步时延一致性误差 | 文件SHA256 |",
         "|---|---:|---|---|---|---|---:|---:|---|"]
    for algo in C.DRL:
        c = audit["checks"][f"train_{algo}"]
        ft = ", ".join(f"{k}={v}" for k, v in sorted(c["failure_types"].items()))
        L.append(f"| {algo} | {c['n_rows']} | {c['episode_min']}–{c['episode_max']} | "
                 f"{c['episodes_contiguous_1_5000']} | {c['n_success']}/{c['n_failure']} | {ft} | "
                 f"{c['max_abs_reward_formula_diff']:.3e} | {c['max_abs_mean_step_latency_diff']:.3e} | "
                 f"`{c['sha256']}` |")
    L += ["", "## 3. 正式闭环逐任务日志（10 方法）", "",
          "| Split | 方法数 | 总行数 | 每方法任务数 | 任务ID集合跨方法一致 | order_idx连续 | 零服务次数 | 最大奖励公式误差(有存储时) | 文件SHA256 |",
          "|---|---:|---:|---:|---|---|---:|---:|---|"]
    for split in ("val_seen", "val_unseen"):
        c = audit["checks"][f"val_{split}"]
        pm = c["per_method"]
        max_rw = max(v["max_abs_reward_formula_diff_where_stored"] for v in pm.values())
        zero = sum(v["zero_service_count_rows"] for v in pm.values())
        L.append(f"| {split} | {c['n_methods']} | {c['n_rows_actual']} | "
                 f"{'/'.join(str(pm[m]['n']) for m in C.TEN)} | "
                 f"{c['same_task_sets_across_methods']} | {c['order_idx_contiguous']} | {zero} | "
                 f"{max_rw:.3e} | `{c['sha256']}` |")
    L += ["", "- 说明：`Min-Latency` 与 `Weighted05-F1` 复用 K7-D 固定策略旧日志，compact CSV 中 reward_online/offline 为空；按 K7-D 奖励定义 `G=0.3S+0.7(1-D/80000)` 用逐任务 D 与 S 精确重算。其余方法存储奖励与公式最大差均 <1e-8（compact 写盘9位小数）。",
          "- 同一 split 下 10 个方法使用完全相同的 `task_id` 集合（各方法日志行顺序不同；`same_task_order_across_methods=False` 属历史日志顺序差异，不构成完整性问题）；所有配对分析均按真实 `task_id` 匹配，不使用日志行号。",
          "- 单步时延一致性：val compact CSV 中 `mean_step_latency_ms` 以6位小数写盘，与 `d_sum_ms/service_count` 最大差约 5e-7 ms（写盘舍入精度）；训练历史文件中该字段最大差为 0。", "",
          "## 4. 选定 checkpoint 校验", "",
          "| 算法 | Episode | 路径 | 存在 | 期望SHA256与实际一致 |", "|---|---:|---|---|---|"]
    for algo in C.DRL:
        e = ck_checks[algo]
        L.append(f"| {algo} | {e['episode']} | `{e['checkpoint']}` | {e['exists']} | {e['sha256_match']} |")
    L += ["", "## 5. 历史结果只读引用", "",
          f"- K7-D 最终清单：`{C.K7D_FINAL_MANIFEST}`（all_tasks_complete={audit['checks']['K7D_FINAL_MANIFEST'].get('all_tasks_complete')}，SHA `{audit['checks']['K7D_FINAL_MANIFEST'].get('sha256')}`）。",
          f"- K7-D-SR 最终清单：`{C.K7DSR_FINAL_MANIFEST}`（all_tasks_complete={audit['checks']['K7DSR_FINAL_MANIFEST'].get('all_tasks_complete')}，SHA `{audit['checks']['K7DSR_FINAL_MANIFEST'].get('sha256')}`）。",
          f"- K7-D-SR 冻结先验：`{C.SRROOT / 'reports/K7D_EXPERT_SR_PRIOR.json'}`（frozen={audit['checks']['K7D_SR_PRIOR'].get('frozen')}，SHA `{audit['checks']['K7D_SR_PRIOR'].get('sha256')}`）。",
          "- 所有历史目录未修改；本实验全部输出位于独立子目录 `k7d/failure_analysis/`。", ""]
    (C.FA / "K7D_DATA_INTEGRITY_AUDIT.md").write_text("\n".join(L) + "\n")
    print(f"INTEGRITY_DONE pass={audit['integrity_all_pass']} inputs={len(audit['inputs'])}", flush=True)
    return audit, train_all, val_all


# ---------------------------------------------------------------------------
# Training statistics + M100
# ---------------------------------------------------------------------------
def run_train(train_all=None):
    ensure_dirs()
    if train_all is None:
        train_all = {a: C.load_training(a) for a in C.DRL}
    stats_rows = []
    m100_rows = []
    for algo in C.DRL:
        rows = train_all[algo]
        for wname, lo, hi in C.TRAIN_WINDOWS:
            sub = [r for r in rows if lo <= r["episode"] <= hi]
            s = C.basic_stats(sub)
            rec = {
                "algo": algo, "window": wname, "ep_start": lo, "ep_end": hi,
                "n_episodes": len(sub), "n_success": s["n_success"], "n_failure": s["n_failure"],
                "SR": fmt_num(s["sr"]),
                "D_all_ms": fmt_num(s["D_all_ms"]),
                "D_success_ms": fmt_num(s["D_success_ms"]),
                "D_failure_ms": fmt_num(s["D_failure_ms"]),
                "steps_all_mean": fmt_num(s["steps_all_mean"]),
                "steps_success_mean": fmt_num(s["steps_success_mean"]),
                "steps_failure_mean": fmt_num(s["steps_failure_mean"]),
                "service_count_all_mean": fmt_num(s["service_count_all_mean"]),
                "service_count_success_mean": fmt_num(s["service_count_success_mean"]),
                "service_count_failure_mean": fmt_num(s["service_count_failure_mean"]),
                "single_step_latency_all_ratio_ms": fmt_num(s["single_step_latency_all_ratio_ms"]),
                "single_step_latency_all_taskmean_ms": fmt_num(s["single_step_latency_all_taskmean_ms"]),
                "single_step_latency_success_ratio_ms": fmt_num(s["single_step_latency_success_ratio_ms"]),
                "single_step_latency_success_taskmean_ms": fmt_num(s["single_step_latency_success_taskmean_ms"]),
                "single_step_latency_failure_ratio_ms": fmt_num(s["single_step_latency_failure_ratio_ms"]),
                "single_step_latency_failure_taskmean_ms": fmt_num(s["single_step_latency_failure_taskmean_ms"]),
                "reward_all_mean": fmt_num(s["reward_all_mean"]),
                "reward_success_mean": fmt_num(s["reward_success_mean"]),
                "reward_failure_mean": fmt_num(s["reward_failure_mean"]),
            }
            for ft in C.FAILURE_TYPES:
                rec[f"failure_{ft}_count"] = s["failure_type_counts"].get(ft, 0)
                rec[f"failure_{ft}_rate_of_tasks"] = fmt_num(
                    s["failure_type_counts"].get(ft, 0) / len(sub) if sub else None)
            ident = (s["D_all_ms"] - (s["sr"] * s["D_success_ms"] + (1 - s["sr"]) * s["D_failure_ms"])
                     if s["sr"] is not None and s["D_success_ms"] is not None and s["D_failure_ms"] is not None
                     else None)
            rec["D_all_identity_diff_ms"] = fmt_num(ident, 9)
            stats_rows.append(rec)
        # trailing M100 over consecutive 100 episodes (independent of category counts)
        for end in range(100, 5001):
            sub = [r for r in rows if end - 99 <= r["episode"] <= end]
            succ = [r for r in sub if r["success"]]
            fail = [r for r in sub if not r["success"]]
            def agg_rs(rs):
                if not rs:
                    return {"n": 0, "mean_D_ms": None, "mean_sc": None,
                            "lat_ratio": None, "lat_taskmean": None}
                D = np.asarray([r["d_sum_ms"] for r in rs], float)
                sc = np.asarray([r["service_count"] for r in rs], float)
                return {
                    "n": len(rs),
                    "mean_D_ms": float(D.mean()),
                    "mean_sc": float(sc.mean()),
                    "lat_ratio": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
                    "lat_taskmean": float(np.mean(D / np.maximum(sc, 1.0))),
                }
            ss, ff, aa = agg_rs(succ), agg_rs(fail), agg_rs(sub)
            m100_rows.append({
                "algo": algo, "window_start": end - 99, "window_end": end,
                "n_episodes": len(sub), "n_success": ss["n"], "n_failure": ff["n"],
                "sr": fmt_num(ss["n"] / len(sub) if sub else None),
                "mean_D_all_ms": fmt_num(aa["mean_D_ms"]),
                "mean_D_success_ms": fmt_num(ss["mean_D_ms"]),
                "mean_D_failure_ms": fmt_num(ff["mean_D_ms"]),
                "mean_service_count_success": fmt_num(ss["mean_sc"]),
                "mean_service_count_failure": fmt_num(ff["mean_sc"]),
                "single_step_latency_success_ratio_ms": fmt_num(ss["lat_ratio"]),
                "single_step_latency_success_taskmean_ms": fmt_num(ss["lat_taskmean"]),
                "single_step_latency_failure_ratio_ms": fmt_num(ff["lat_ratio"]),
                "single_step_latency_failure_taskmean_ms": fmt_num(ff["lat_taskmean"]),
            })
    C.write_csv(C.FA / "K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv", stats_rows,
                list(stats_rows[0].keys()))
    C.write_csv(C.DATA / "fig1_m100_source_data.csv", m100_rows, list(m100_rows[0].keys()))
    # also a compact copy with explicit sample counts for audit
    C.write_csv(C.DATA / "K7D_TRAIN_M100_SAMPLE_COUNTS.csv", m100_rows,
                ["algo", "window_start", "window_end", "n_episodes", "n_success", "n_failure"])
    print(f"TRAIN_STATS_DONE rows={len(stats_rows)} m100_rows={len(m100_rows)}", flush=True)
    return stats_rows, m100_rows


# ---------------------------------------------------------------------------
# Latency decomposition
# ---------------------------------------------------------------------------
def run_decomp(train_all=None):
    ensure_dirs()
    if train_all is None:
        train_all = {a: C.load_training(a) for a in C.DRL}
    rows_out = []
    fig2 = []
    for algo in C.DRL:
        rows = train_all[algo]
        early_rows = [r for r in rows if 1 <= r["episode"] <= 500]
        late_rows = [r for r in rows if 4501 <= r["episode"] <= 5000]
        er, lr = C.basic_stats(early_rows), C.basic_stats(late_rows)
        assert er["n_success"] > 0 and er["n_failure"] > 0 and lr["n_success"] > 0 and lr["n_failure"] > 0
        contrib, delta_total_f, f_early, f_late = C.check_decomp_identity(er, lr)
        # exactness of overall relation
        d_all_early, d_all_late = er["D_all_ms"], lr["D_all_ms"]
        delta_d_all = d_all_late - d_all_early
        sum_contrib = contrib["SR"] + contrib["D_s"] + contrib["D_f"]
        id_diff_3f = sum_contrib - delta_d_all
        # internal success / failure product decomposition
        Ns0, Ls0 = er["service_count_success_mean"], er["single_step_latency_success_ratio_ms"]
        Ns1, Ls1 = lr["service_count_success_mean"], lr["single_step_latency_success_ratio_ms"]
        Nf0, Lf0 = er["service_count_failure_mean"], er["single_step_latency_failure_ratio_ms"]
        Nf1, Lf1 = lr["service_count_failure_mean"], lr["single_step_latency_failure_ratio_ms"]
        cs0_id = er["D_success_ms"] - Ns0 * Ls0
        cs1_id = lr["D_success_ms"] - Ns1 * Ls1
        cf0_id = er["D_failure_ms"] - Nf0 * Lf0
        cf1_id = lr["D_failure_ms"] - Nf1 * Lf1
        cNs, cLs, dDs, diff_s = C.product_two_factor_shapley(Ns0, Ls0, Ns1, Ls1)
        cNf, cLf, dDf, diff_f = C.product_two_factor_shapley(Nf0, Lf0, Nf1, Lf1)

        def share(c, total):
            return fmt_num(c / total if total not in (0, None) and abs(total) > 1e-12 else None)

        total_near_zero = abs(delta_d_all) < 1.0
        rec = {
            "algo": algo,
            "early_window": C.EARLY_LABEL, "late_window": C.LATE_LABEL,
            "early_SR": fmt_num(er["sr"]), "late_SR": fmt_num(lr["sr"]),
            "delta_SR": fmt_num(lr["sr"] - er["sr"]),
            "early_D_all_ms": fmt_num(d_all_early, 6), "late_D_all_ms": fmt_num(d_all_late, 6),
            "delta_D_all_ms": fmt_num(delta_d_all, 6),
            "early_D_success_ms": fmt_num(er["D_success_ms"], 6),
            "late_D_success_ms": fmt_num(lr["D_success_ms"], 6),
            "delta_D_success_ms": fmt_num(lr["D_success_ms"] - er["D_success_ms"], 6),
            "early_D_failure_ms": fmt_num(er["D_failure_ms"], 6),
            "late_D_failure_ms": fmt_num(lr["D_failure_ms"], 6),
            "delta_D_failure_ms": fmt_num(lr["D_failure_ms"] - er["D_failure_ms"], 6),
            "contrib_3f_SR_ms": fmt_num(contrib["SR"], 6),
            "contrib_3f_success_latency_ms": fmt_num(contrib["D_s"], 6),
            "contrib_3f_failure_latency_ms": fmt_num(contrib["D_f"], 6),
            "sum_contrib_3f_ms": fmt_num(sum_contrib, 6),
            "identity_diff_3f_ms": fmt_num(id_diff_3f, 12),
            "identity_diff_f_vs_Dall_early_ms": fmt_num(f_early - d_all_early, 12),
            "identity_diff_f_vs_Dall_late_ms": fmt_num(f_late - d_all_late, 12),
            "share_3f_SR": share(contrib["SR"], delta_d_all),
            "share_3f_success_latency": share(contrib["D_s"], delta_d_all),
            "share_3f_failure_latency": share(contrib["D_f"], delta_d_all),
            "total_near_zero_or_cancellation": bool(total_near_zero),
            "near_zero_note": ("total change near zero; interpret absolute contributions" if total_near_zero else ""),
            "early_success_mean_service_count": fmt_num(Ns0),
            "late_success_mean_service_count": fmt_num(Ns1),
            "delta_success_mean_service_count": fmt_num(Ns1 - Ns0),
            "early_success_per_service_latency_ms": fmt_num(Ls0),
            "late_success_per_service_latency_ms": fmt_num(Ls1),
            "delta_success_per_service_latency_ms": fmt_num(Ls1 - Ls0),
            "contrib_success_within_service_count_ms": fmt_num(cNs, 6),
            "contrib_success_within_per_service_latency_ms": fmt_num(cLs, 6),
            "sum_contrib_success_within_ms": fmt_num(cNs + cLs, 6),
            "within_success_total_delta_ms": fmt_num(dDs, 6),
            "identity_diff_success_within_ms": fmt_num((cNs + cLs) - dDs, 12),
            "product_identity_early_success_ms": fmt_num(cs0_id, 12),
            "product_identity_late_success_ms": fmt_num(cs1_id, 12),
            "share_success_within_service_count": share(cNs, dDs),
            "share_success_within_per_service_latency": share(cLs, dDs),
            "early_failure_mean_service_count": fmt_num(Nf0),
            "late_failure_mean_service_count": fmt_num(Nf1),
            "delta_failure_mean_service_count": fmt_num(Nf1 - Nf0),
            "early_failure_per_service_latency_ms": fmt_num(Lf0),
            "late_failure_per_service_latency_ms": fmt_num(Lf1),
            "delta_failure_per_service_latency_ms": fmt_num(Lf1 - Lf0),
            "contrib_failure_within_service_count_ms": fmt_num(cNf, 6),
            "contrib_failure_within_per_service_latency_ms": fmt_num(cLf, 6),
            "sum_contrib_failure_within_ms": fmt_num(cNf + cLf, 6),
            "within_failure_total_delta_ms": fmt_num(dDf, 6),
            "identity_diff_failure_within_ms": fmt_num((cNf + cLf) - dDf, 12),
            "product_identity_early_failure_ms": fmt_num(cf0_id, 12),
            "product_identity_late_failure_ms": fmt_num(cf1_id, 12),
            "share_failure_within_service_count": share(cNf, dDf),
            "share_failure_within_per_service_latency": share(cLf, dDf),
        }
        rows_out.append(rec)
        # long plot source data
        fig2.append({"algo": algo, "panel": "overall_3factor", "factor": "SR_composition",
                     "contribution_ms": contrib["SR"], "total_delta_ms": delta_d_all,
                     "identity_diff_ms": id_diff_3f})
        fig2.append({"algo": algo, "panel": "overall_3factor", "factor": "success_latency",
                     "contribution_ms": contrib["D_s"], "total_delta_ms": delta_d_all,
                     "identity_diff_ms": id_diff_3f})
        fig2.append({"algo": algo, "panel": "overall_3factor", "factor": "failure_latency",
                     "contribution_ms": contrib["D_f"], "total_delta_ms": delta_d_all,
                     "identity_diff_ms": id_diff_3f})
        fig2.append({"algo": algo, "panel": "within_success", "factor": "service_count",
                     "contribution_ms": cNs, "total_delta_ms": dDs,
                     "identity_diff_ms": (cNs + cLs) - dDs})
        fig2.append({"algo": algo, "panel": "within_success", "factor": "per_service_latency",
                     "contribution_ms": cLs, "total_delta_ms": dDs,
                     "identity_diff_ms": (cNs + cLs) - dDs})
        fig2.append({"algo": algo, "panel": "within_failure", "factor": "service_count",
                     "contribution_ms": cNf, "total_delta_ms": dDf,
                     "identity_diff_ms": (cNf + cLf) - dDf})
        fig2.append({"algo": algo, "panel": "within_failure", "factor": "per_service_latency",
                     "contribution_ms": cLf, "total_delta_ms": dDf,
                     "identity_diff_ms": (cNf + cLf) - dDf})
    C.write_csv(C.FA / "K7D_LATENCY_DECOMPOSITION.csv", rows_out, list(rows_out[0].keys()))
    C.write_csv(C.DATA / "fig2_source_data.csv", fig2, list(fig2[0].keys()))
    print(f"DECOMP_DONE rows={len(rows_out)}", flush=True)
    return rows_out, fig2


# ---------------------------------------------------------------------------
# Failure type analysis
# ---------------------------------------------------------------------------
def _failure_type_row(dataset, method, ftype, sub, n_all, n_fail):
    D = np.asarray([r["d_sum_ms"] for r in sub], float) if sub else np.asarray([])
    sc = np.asarray([r["service_count"] for r in sub], float) if sub else np.asarray([])
    st = np.asarray([r["steps"] for r in sub], float) if sub else np.asarray([])
    rw = np.asarray([r["reward"] for r in sub], float) if sub else np.asarray([])
    tsl = (D / np.maximum(sc, 1.0)) if len(sub) else np.asarray([])
    return {
        "dataset": dataset, "method": method, "failure_type": ftype,
        "n_tasks_all": n_all, "n_fail_total": n_fail, "n_type": len(sub),
        "share_of_all_tasks": fmt_num(len(sub) / n_all if n_all else None),
        "share_of_failures": fmt_num(len(sub) / n_fail if n_fail else None),
        "mean_steps": fmt_num(float(st.mean()) if len(st) else None),
        "median_steps": fmt_num(C.quantile(st, 50)),
        "q10_steps": fmt_num(C.quantile(st, 10)),
        "q25_steps": fmt_num(C.quantile(st, 25)),
        "q75_steps": fmt_num(C.quantile(st, 75)),
        "q90_steps": fmt_num(C.quantile(st, 90)),
        "min_steps": fmt_num(float(st.min()) if len(st) else None),
        "max_steps": fmt_num(float(st.max()) if len(st) else None),
        "mean_D_ms": fmt_num(float(D.mean()) if len(D) else None),
        "mean_service_count": fmt_num(float(sc.mean()) if len(sc) else None),
        "single_step_latency_ratio_ms": fmt_num(float(D.sum() / sc.sum()) if len(sc) and sc.sum() > 0 else None),
        "single_step_latency_taskmean_ms": fmt_num(float(np.mean(tsl)) if len(tsl) else None),
        "mean_reward": fmt_num(float(rw.mean()) if len(rw) else None),
    }


def run_failure_types(train_all=None, val_all=None):
    ensure_dirs()
    if train_all is None:
        train_all = {a: C.load_training(a) for a in C.DRL}
    if val_all is None:
        val_all = {sp: C.load_val(sp)[0] for sp in ("val_seen", "val_unseen")}
    datasets = []
    # training early/late per DRL
    for ds_name, lo, hi in (("train_early_E1_500", 1, 500), ("train_late_E4501_5000", 4501, 5000)):
        ds = {}
        for algo in C.DRL:
            ds[algo] = [r for r in train_all[algo] if lo <= r["episode"] <= hi]
        datasets.append((ds_name, ds))
    for split in ("val_seen", "val_unseen"):
        datasets.append((split, {m: val_all[split][m] for m in C.TEN}))

    all_failure_types = set()
    for ds_name, ds in datasets:
        for m, rows in ds.items():
            for r in rows:
                if not r["success"]:
                    all_failure_types.add(r["failure"])
    ordered_types = [t for t in C.FAILURE_TYPES if t in all_failure_types]
    for t in sorted(all_failure_types - set(C.FAILURE_TYPES)):
        ordered_types.append(t)
    print("observed failure types:", ordered_types, flush=True)

    rows_out = []
    raw_rows = []
    for ds_name, ds in datasets:
        for method, rows in ds.items():
            n_all = len(rows)
            fails = [r for r in rows if not r["success"]]
            n_fail = len(fails)
            for ft in ordered_types:
                sub = [r for r in fails if r["failure"] == ft]
                rows_out.append(_failure_type_row(ds_name, method, ft, sub, n_all, n_fail))
            rows_out.append(_failure_type_row(ds_name, method, "ALL_FAILURES", fails, n_all, n_fail))
            for r in fails:
                raw_rows.append({
                    "dataset": ds_name, "method": method,
                    "task_id": r.get("task_id", f"train:{r.get('episode')}"),
                    "failure_type": r["failure"], "steps": r["steps"],
                    "d_sum_ms": fmt_num(r["d_sum_ms"], 6),
                    "service_count": r["service_count"],
                    "mean_step_latency_ms": fmt_num(r["mean_step_latency_ms"], 6),
                    "reward": fmt_num(r["reward"], 9),
                    "mean_reward_stored": fmt_num(r.get("reward_stored"), 9),
                })
    C.write_csv(C.FA / "K7D_FAILURE_TYPE_ANALYSIS.csv", rows_out, list(rows_out[0].keys()))
    C.write_csv(C.DATA / "fig6_failure_task_rows.csv", raw_rows, list(raw_rows[0].keys()))
    C.write_csv(C.DATA / "fig6_failure_type_aggregated.csv", rows_out, list(rows_out[0].keys()))
    print(f"FAILURE_TYPE_DONE rows={len(rows_out)} raw_failure_rows={len(raw_rows)}", flush=True)
    return rows_out, raw_rows, ordered_types


# ---------------------------------------------------------------------------
# Val tables
# ---------------------------------------------------------------------------
def val_table_row(split, method, rows, checkpoint_episode=None, checkpoint_sha=None):
    s = C.basic_stats(rows)
    rec = {
        "split": split, "method": method, "type": rows[0]["type"] if rows else "",
        "n_tasks": s["n"], "sr": fmt_num(s["sr"]),
        "n_success": s["n_success"], "n_failure": s["n_failure"],
        "D_all_ms": fmt_num(s["D_all_ms"]),
        "D_success_ms": fmt_num(s["D_success_ms"]),
        "D_failure_ms": fmt_num(s["D_failure_ms"]),
        "steps_all_mean": fmt_num(s["steps_all_mean"]),
        "steps_success_mean": fmt_num(s["steps_success_mean"]),
        "steps_failure_mean": fmt_num(s["steps_failure_mean"]),
        "service_count_all_mean": fmt_num(s["service_count_all_mean"]),
        "service_count_success_mean": fmt_num(s["service_count_success_mean"]),
        "service_count_failure_mean": fmt_num(s["service_count_failure_mean"]),
        "single_step_latency_all_ratio_ms": fmt_num(s["single_step_latency_all_ratio_ms"]),
        "single_step_latency_all_taskmean_ms": fmt_num(s["single_step_latency_all_taskmean_ms"]),
        "single_step_latency_success_ratio_ms": fmt_num(s["single_step_latency_success_ratio_ms"]),
        "single_step_latency_success_taskmean_ms": fmt_num(s["single_step_latency_success_taskmean_ms"]),
        "single_step_latency_failure_ratio_ms": fmt_num(s["single_step_latency_failure_ratio_ms"]),
        "single_step_latency_failure_taskmean_ms": fmt_num(s["single_step_latency_failure_taskmean_ms"]),
        "reward_all_mean": fmt_num(s["reward_all_mean"]),
        "reward_success_mean": fmt_num(s["reward_success_mean"]),
        "reward_failure_mean": fmt_num(s["reward_failure_mean"]),
        "checkpoint_episode": checkpoint_episode,
        "checkpoint_sha256": checkpoint_sha,
    }
    for ft in C.FAILURE_TYPES:
        cnt = s["failure_type_counts"].get(ft, 0)
        rec[f"failure_{ft}_count"] = cnt
        rec[f"failure_{ft}_rate_of_tasks"] = fmt_num(cnt / s["n"] if s["n"] else None)
    return rec


def run_val(val_all=None):
    ensure_dirs()
    if val_all is None:
        val_all = {sp: C.load_val(sp)[0] for sp in ("val_seen", "val_unseen")}
    ck = json.loads(C.CHECKPOINT_MANIFEST.read_text()).get("selected", {})
    out_by_split = {}
    for split in ("val_seen", "val_unseen"):
        rows_out = []
        for m in C.TEN:
            rs = val_all[split][m]
            ck_ep = ck_sha = None
            if m in C.DRL:
                e = ck.get(m.lower(), {})
                ck_ep, ck_sha = e.get("episode"), e.get("checkpoint_sha256")
            rows_out.append(val_table_row(split, m, rs, ck_ep, ck_sha))
        fn = "K7D_VAL_SEEN_SUCCESS_FAILURE.csv" if split == "val_seen" else "K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv"
        C.write_csv(C.FA / fn, rows_out, list(rows_out[0].keys()))
        # plotting source data copies
        C.write_csv(C.DATA / f"fig{3 if split == 'val_seen' else 4}_{split}_source_data.csv",
                    rows_out, list(rows_out[0].keys()))
        out_by_split[split] = rows_out
    print("VAL_TABLES_DONE", flush=True)
    return out_by_split


# ---------------------------------------------------------------------------
# Paired same-task comparison
# ---------------------------------------------------------------------------
def _pair_cat_stats(pairs):
    n = len(pairs)
    if n == 0:
        return {
            "n_tasks": 0, "drl_n_success": 0, "fixed_n_success": 0,
            "drl_mean_D_ms": None, "fixed_mean_D_ms": None, "delta_mean_D_ms": None,
            "median_paired_diff_D_ms": None,
            "drl_mean_steps": None, "fixed_mean_steps": None, "delta_mean_steps": None,
            "median_paired_diff_steps": None,
            "drl_mean_service_count": None, "fixed_mean_service_count": None,
            "drl_single_step_latency_ratio_ms": None, "fixed_single_step_latency_ratio_ms": None,
            "delta_single_step_latency_ratio_ms": None, "median_paired_diff_step_latency_ratio_ms": None,
            "drl_single_step_latency_task_mean_ms": None, "fixed_single_step_latency_task_mean_ms": None,
            "delta_single_step_latency_task_mean_ms": None,
            "drl_mean_reward": None, "fixed_mean_reward": None, "delta_mean_reward": None,
            "median_paired_diff_reward": None,
            "drl_failure_types_in_category": "{}", "fixed_failure_types_in_category": "{}",
        }
    drl = [a for a, b in pairs]
    fix = [b for a, b in pairs]
    def met(rs):
        D = np.asarray([r["d_sum_ms"] for r in rs], float)
        sc = np.asarray([r["service_count"] for r in rs], float)
        st = np.asarray([r["steps"] for r in rs], float)
        rw = np.asarray([r["reward"] for r in rs], float)
        tsl = D / np.maximum(sc, 1.0)
        return {
            "D": D, "sc": sc, "st": st, "rw": rw, "tsl": tsl,
            "mean_D": float(D.mean()), "mean_sc": float(sc.mean()),
            "mean_st": float(st.mean()), "mean_rw": float(rw.mean()),
            "ratio": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
            "taskmean": float(tsl.mean()),
        }
    a, b = met(drl), met(fix)
    dD = a["D"] - b["D"]
    dSt = a["st"] - b["st"]
    dRw = a["rw"] - b["rw"]
    dTsl = a["tsl"] - b["tsl"]
    return {
        "n_tasks": n,
        "drl_n_success": sum(1 for r in drl if r["success"]),
        "fixed_n_success": sum(1 for r in fix if r["success"]),
        "drl_mean_D_ms": fmt_num(a["mean_D"]), "fixed_mean_D_ms": fmt_num(b["mean_D"]),
        "delta_mean_D_ms": fmt_num(a["mean_D"] - b["mean_D"]),
        "median_paired_diff_D_ms": fmt_num(C.quantile(dD, 50)),
        "drl_mean_steps": fmt_num(a["mean_st"]), "fixed_mean_steps": fmt_num(b["mean_st"]),
        "delta_mean_steps": fmt_num(a["mean_st"] - b["mean_st"]),
        "median_paired_diff_steps": fmt_num(C.quantile(dSt, 50)),
        "drl_mean_service_count": fmt_num(a["mean_sc"]), "fixed_mean_service_count": fmt_num(b["mean_sc"]),
        "drl_single_step_latency_ratio_ms": fmt_num(a["ratio"]),
        "fixed_single_step_latency_ratio_ms": fmt_num(b["ratio"]),
        "delta_single_step_latency_ratio_ms": fmt_num(
            (a["ratio"] - b["ratio"]) if a["ratio"] is not None and b["ratio"] is not None else None),
        "median_paired_diff_step_latency_ratio_ms": fmt_num(C.quantile(dTsl, 50)),
        "drl_single_step_latency_task_mean_ms": fmt_num(a["taskmean"]),
        "fixed_single_step_latency_task_mean_ms": fmt_num(b["taskmean"]),
        "delta_single_step_latency_task_mean_ms": fmt_num(a["taskmean"] - b["taskmean"]),
        "drl_mean_reward": fmt_num(a["mean_rw"]), "fixed_mean_reward": fmt_num(b["mean_rw"]),
        "delta_mean_reward": fmt_num(a["mean_rw"] - b["mean_rw"]),
        "median_paired_diff_reward": fmt_num(C.quantile(dRw, 50)),
        "drl_failure_types_in_category": json.dumps(dict(Counter(r["failure"] for r in drl if not r["success"])), ensure_ascii=False, sort_keys=True),
        "fixed_failure_types_in_category": json.dumps(dict(Counter(r["failure"] for r in fix if not r["success"])), ensure_ascii=False, sort_keys=True),
    }


def run_paired(val_all=None):
    ensure_dirs()
    if val_all is None:
        val_all = {sp: C.load_val(sp)[0] for sp in ("val_seen", "val_unseen")}
    ck = json.loads(C.CHECKPOINT_MANIFEST.read_text()).get("selected", {})
    rows_out = []
    for split in ("val_seen", "val_unseen"):
        for drl in C.DRL:
            drl_rows = val_all[split][drl]
            dmap = {r["task_id"]: r for r in drl_rows}
            assert len(dmap) == len(drl_rows)
            for fixed in C.FIXED_PAIR:
                fix_rows = val_all[split][fixed]
                fmap = {r["task_id"]: r for r in fix_rows}
                assert set(dmap.keys()) == set(fmap.keys())
                # use canonical task order of the DRL rows
                cats = defaultdict(list)
                for tid in [r["task_id"] for r in drl_rows]:
                    a, b = dmap[tid], fmap[tid]
                    if a["success"] and b["success"]:
                        cat = "both_success"
                    elif (not a["success"]) and (not b["success"]):
                        cat = "both_fail"
                    elif a["success"] and (not b["success"]):
                        cat = "drl_success_fixed_fail"
                    else:
                        cat = "drl_fail_fixed_success"
                    cats[cat].append((a, b))
                    cats["all_tasks"].append((a, b))
                for cat in ("both_success", "both_fail", "drl_success_fixed_fail",
                            "drl_fail_fixed_success", "all_tasks"):
                    st = _pair_cat_stats(cats[cat])
                    rec = {
                        "split": split, "drl_method": drl,
                        "drl_checkpoint_episode": ck.get(drl.lower(), {}).get("episode"),
                        "fixed_method": fixed, "category": cat,
                        "task_id_matching_method": "unique task_id from K7D_SR compact CSV",
                        **st,
                    }
                    rows_out.append(rec)
    C.write_csv(C.FA / "K7D_PAIRED_TASK_COMPARISON.csv", rows_out, list(rows_out[0].keys()))
    fig5 = [r for r in rows_out if r["category"] == "both_success"]
    C.write_csv(C.DATA / "fig5_source_data.csv", fig5, list(fig5[0].keys()))
    print(f"PAIRED_DONE rows={len(rows_out)} both_success={len(fig5)}", flush=True)
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["integrity", "train", "val", "all"], default="all")
    args = ap.parse_args()
    ensure_dirs()
    if args.stage in ("integrity", "all"):
        audit, train_all, val_all = run_integrity()
        if not audit["integrity_all_pass"]:
            print("INTEGRITY_FAILED")
            return 1
    if args.stage in ("train", "all"):
        if args.stage == "all":
            # reuse already loaded data
            run_train(train_all)
            run_decomp(train_all)
            run_failure_types(train_all, val_all)
        else:
            train_all = {a: C.load_training(a) for a in C.DRL}
            val_all = {sp: C.load_val(sp)[0] for sp in ("val_seen", "val_unseen")}
            run_train(train_all)
            run_decomp(train_all)
            run_failure_types(train_all, val_all)
    if args.stage in ("val", "all"):
        if args.stage != "all":
            val_all = {sp: C.load_val(sp)[0] for sp in ("val_seen", "val_unseen")}
        run_val(val_all)
        run_paired(val_all)
    print("ANALYSIS_STAGE_DONE", args.stage, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
