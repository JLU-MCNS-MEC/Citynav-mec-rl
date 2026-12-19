#!/usr/bin/env python3
"""Independent aggregation and audit of all Dev-300 and Val-Seen raw journals.

Recomputes four metrics from per-task raw data (never trusts running prints),
verifies K10-A reward formula, denominators, selected checkpoint SHA usage,
all-eight task sets, history-SR sequences, continuous non-sharded order, and
failure reward inclusion. Writes required CSV/JSON and metric audit report.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

CSV_COLS = [
    "split", "strategy_name", "algorithm", "checkpoint_episode", "checkpoint_sha256",
    "task_id", "task_index", "order_idx", "map", "success", "failure", "termination_reason",
    "navigation_steps", "service_attempt_count", "valid_mec_service_count",
    "cumulative_e2e_ms", "avg_single_step_latency_ms", "actual_episode_reward",
    "formula_episode_reward", "sum_step_rewards", "reward_identity_error",
    "history_sr_before", "history_sr_clipped_before", "history_sr_after",
    "history_len_before", "history_len_after", "no_feasible_mec_count",
    "zero_service_task", "expert_selection_counts", "result_source", "reused_from",
]


def row_to_csv(r):
    out = {}
    for k in CSV_COLS:
        v = r.get(k)
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False, sort_keys=True)
        out[k] = v
    return out


def write_csv(path, rows):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(row_to_csv(r))
    tmp.replace(p)


def norm_rows_for_metrics(rows):
    return rows


def main():
    dev_tasks, dev_mp, dev_msha, dev_ids_sha = load_tasks("dev300")
    val_tasks, val_mp, val_msha, val_ids_sha = load_tasks("val_seen")
    ck_manifest = json.loads((MANIFESTS_DIR / "K10A_DEV300_CHECKPOINT_MANIFEST.json").read_text())
    sel_obj = json.loads((MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json").read_text())
    selected = sel_obj.get("selected", {})
    errors = []
    checks = {}
    dev_all_rows = []
    ck_metrics = []
    per_algo_entries = {}
    for algo in ALGOS:
        entries = []
        for ep in CANDIDATE_EPISODES:
            key = f"K10-A-{ALGO_DISPLAY[algo]}-ep{ep}"
            ce = ck_manifest["entries"].get(key, {})
            ck_path = checkpoint_path(algo, ep)
            if not ce.get("valid") or not ck_path.exists():
                errors.append(f"checkpoint invalid {algo} ep{ep}")
                continue
            sha_now = sha256_file(ck_path)
            if sha_now != ce["sha256"]:
                errors.append(f"checkpoint sha changed on disk {algo} ep{ep}")
            jp = DEV300_DIR / algo / f"ep{ep:04d}" / "journal.jsonl"
            rows = read_journal(jp, drop_partial=False) if jp.exists() else []
            if len(rows) != 300:
                errors.append(f"dev300 {algo} ep{ep} rows={len(rows)} != 300")
                entries.append({"episode": ep, "complete": False, "rows": len(rows), "audit_pass": False})
                continue
            aud = audit_rows(rows, dev_tasks, "dev300", checkpoint_episode=ep,
                             checkpoint_sha256=sha_now, require_history=True, strict_manifest_order=True)
            if not aud["audit_pass"]:
                errors.append(f"dev300 audit fail {algo} ep{ep}: {aud['errors'][:3]}")
            m = aud["metrics"]
            e = {
                "config_name": "K10-A", "algorithm": algo, "algorithm_display": ALGO_DISPLAY[algo],
                "episode": ep, "checkpoint_path": str(ck_path), "checkpoint_sha256": sha_now,
                "complete": True, "n": m["n"], "n_success": m["n_success"], "n_failure": m["n_failure"],
                "sr": m["sr"], "dev300_avg_reward": m["avg_reward"],
                "success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                "success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                "success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                "n_zero_service": sum(1 for r in rows if int(r["valid_mec_service_count"]) <= 0),
                "max_reward_identity_error": max((float(r["reward_identity_error"]) for r in rows), default=0.0),
                "max_history_error": max(aud["max_history_before_error"], aud["max_history_after_error"]),
                "max_sum_step_error": aud["max_sum_step_reward_error"],
                "audit_pass": bool(aud["audit_pass"]),
                "journal_sha256": sha256_file(jp),
            }
            if not e["audit_pass"]:
                errors.append(f"dev300 metric audit fail {algo} ep{ep}")
            entries.append(e)
            ck_metrics.append({
                "config": "K10-A", "algorithm": ALGO_DISPLAY[algo], "episode": ep,
                "checkpoint_path": str(ck_path), "checkpoint_sha256": sha_now,
                "dev300_n": e["n"], "dev300_n_success": e["n_success"], "dev300_n_failure": e["n_failure"],
                "dev300_sr": e["sr"], "dev300_avg_reward": e["dev300_avg_reward"],
                "success_avg_single_step_latency_ms": e["success_avg_single_step_latency_ms"],
                "success_avg_cumulative_latency_ms": e["success_avg_cumulative_latency_ms"],
                "success_avg_cumulative_latency_s": e["success_avg_cumulative_latency_s"],
                "n_zero_service": e["n_zero_service"],
                "max_reward_identity_error": e["max_reward_identity_error"],
                "max_history_error": e["max_history_error"], "audit_pass": e["audit_pass"],
            })
            # Prefix split for all-episode CSV.
            for rr in rows:
                r2 = dict(rr)
                r2["split"] = "dev300"
                dev_all_rows.append(r2)
        per_algo_entries[algo] = entries
        complete = [e for e in entries if e.get("audit_pass") and e.get("complete")]
        if len(complete) == len(CANDIDATE_EPISODES):
            best = select_best_checkpoint(complete)
            if algo not in selected:
                errors.append(f"selection missing {algo}")
            else:
                s = selected[algo]
                if int(s["episode"]) != int(best["episode"]) or s["checkpoint_sha256"] != best["checkpoint_sha256"]:
                    errors.append(f"selection mismatch {algo}: manifest ep{s['episode']} vs recomputed ep{best['episode']}")
                if abs(float(s["dev300_metrics"]["dev300_avg_reward"]) - float(best["dev300_avg_reward"])) > 1e-12:
                    errors.append(f"selected reward mismatch {algo}")
                if sha256_file(best["checkpoint_path"]) != s["checkpoint_sha256"]:
                    errors.append(f"selected checkpoint disk sha mismatch {algo}")
        else:
            errors.append(f"incomplete dev300 {algo}: {len(complete)}/9")
    checks["dev300_45_complete"] = len(dev_all_rows) == 13500
    if len(dev_all_rows) != 13500:
        errors.append(f"dev300 episode rows {len(dev_all_rows)} != 13500")
    # Write dev300 CSVs.
    write_csv(DATA_DIR / "K10A_DEV300_ALL_EPISODE_METRICS.csv", dev_all_rows)
    ck_csv = DATA_DIR / "K10A_DEV300_ALL_CHECKPOINT_METRICS.csv"
    ck_cols = ["config", "algorithm", "episode", "checkpoint_path", "checkpoint_sha256",
               "dev300_n", "dev300_n_success", "dev300_n_failure", "dev300_sr", "dev300_avg_reward",
               "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
               "success_avg_cumulative_latency_s", "n_zero_service", "max_reward_identity_error",
               "max_history_error", "audit_pass"]
    tmp = ck_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ck_cols)
        w.writeheader()
        for r in ck_metrics:
            w.writerow({k: r.get(k) for k in ck_cols})
    tmp.replace(ck_csv)
    # Val-Seen DRL.
    val_all_rows = []
    val_strategy_metrics = {}
    task_set_signatures = {}
    for algo in ALGOS:
        if algo not in selected:
            errors.append(f"no selected checkpoint for val_seen {algo}")
            continue
        s = selected[algo]
        ep = int(s["episode"])
        expected_sha = s["checkpoint_sha256"]
        if sha256_file(s["checkpoint_path"]) != expected_sha:
            errors.append(f"selected checkpoint disk sha mismatch val_seen {algo}")
        jp = VAL_SEEN_DIR / algo / "journal.jsonl"
        rows = read_journal(jp, drop_partial=False) if jp.exists() else []
        if len(rows) != 2498:
            errors.append(f"val_seen {algo} rows={len(rows)} != 2498")
            continue
        # Verify rows use the selected checkpoint (episode + sha).
        bad_sel = [i for i, r in enumerate(rows) if r.get("checkpoint_episode") != ep or r.get("checkpoint_sha256") != expected_sha]
        if bad_sel:
            errors.append(f"val_seen {algo} rows not using selected checkpoint: {bad_sel[:3]}")
        aud = audit_rows(rows, val_tasks, "val_seen", checkpoint_episode=ep,
                         checkpoint_sha256=expected_sha, require_history=True, strict_manifest_order=True)
        if not aud["audit_pass"]:
            errors.append(f"val_seen audit fail {algo}: {aud['errors'][:5]}")
        m = aud["metrics"]
        consec = all(int(r.get("order_idx", -1)) == i for i, r in enumerate(rows))
        if not consec:
            errors.append(f"val_seen {algo} order_idx not contiguous")
        sig = tuple(r["task_id"] for r in rows)
        task_set_signatures[algo] = sig
        val_strategy_metrics[algo] = {
            "display_name": ALGO_DISPLAY[algo], "type": "DRL", "checkpoint_episode": ep,
            "checkpoint_path": s["checkpoint_path"], "checkpoint_sha256": expected_sha,
            "result_source": "new_k10a_continuous_closed_loop", "reused": False,
            **m, "n_failure": m["n"] - m["n_success"],
            "max_reward_identity_error": max((float(r["reward_identity_error"]) for r in rows), default=0.0),
            "max_history_error": max(aud["max_history_before_error"], aud["max_history_after_error"]),
            "max_sum_step_error": aud["max_sum_step_reward_error"],
            "failure_reward_mean": (sum(float(r["actual_episode_reward"]) for r in rows if not bool(r["success"])) / max(sum(1 for r in rows if not bool(r["success"])), 1)),
            "audit_pass": bool(aud["audit_pass"] and not bad_sel and consec),
        }
        val_all_rows.extend(rows)
    # Fixed policies.
    reuse_audit = json.loads((DATA_DIR / "k10a_fixed_policy_reuse_audit.json").read_text())
    for key in FIXED_ORDER:
        disp = FIXED_DISPLAY[key]
        jp = VAL_SEEN_DIR / key / "journal.jsonl"
        rows = read_journal(jp, drop_partial=False) if jp.exists() else []
        if len(rows) != 2498:
            errors.append(f"val_seen fixed {key} rows={len(rows)} != 2498")
            continue
        # Fixed rows use historical task order mapped to manifest order in standardized journal.
        aud = audit_rows(rows, val_tasks, "val_seen", checkpoint_episode=None, checkpoint_sha256=None,
                         require_history=True, strict_manifest_order=True)
        if not aud["audit_pass"]:
            errors.append(f"val_seen fixed audit fail {key}: {aud['errors'][:5]}")
        reused = bool(reuse_audit.get("policies", {}).get(key, {}).get("reused"))
        if not reused:
            errors.append(f"fixed policy {key} was not reused but final audit expects completed journal")
        m = aud["metrics"]
        sig = tuple(r["task_id"] for r in rows)
        task_set_signatures[key] = sig
        val_strategy_metrics[key] = {
            "display_name": disp, "type": "Fixed", "checkpoint_episode": None,
            "checkpoint_path": None, "checkpoint_sha256": None,
            "result_source": rows[0].get("result_source") if rows else None,
            "reused": reused, "reused_from": rows[0].get("reused_from") if rows else None,
            **m, "n_failure": m["n"] - m["n_success"],
            "max_reward_identity_error": max((float(r["reward_identity_error"]) for r in rows), default=0.0),
            "max_history_error": max(aud["max_history_before_error"], aud["max_history_after_error"]),
            "max_sum_step_error": aud["max_sum_step_reward_error"],
            "failure_reward_mean": (sum(float(r["actual_episode_reward"]) for r in rows if not bool(r["success"])) / max(sum(1 for r in rows if not bool(r["success"])), 1)),
            "audit_pass": bool(aud["audit_pass"] and reused),
            "reuse_audit_source": str(DATA_DIR / "k10a_fixed_policy_reuse_audit.json"),
        }
        val_all_rows.extend(rows)
    write_csv(DATA_DIR / "K10A_VAL_SEEN_ALL_EIGHT_POLICIES.csv", val_all_rows)
    checks["val_seen_total_19984"] = len(val_all_rows) == 19984
    if len(val_all_rows) != 19984:
        errors.append(f"val_seen total rows {len(val_all_rows)} != 19984")
    # All eight strategies identical task set & order.
    canonical = tuple(t["episode_id"] for t in val_tasks)
    sets_ok = True
    for k, sig in task_set_signatures.items():
        if sig != canonical:
            sets_ok = False
            errors.append(f"task order/set mismatch for {k}")
    checks["eight_strategies_same_2498_task_order"] = sets_ok and len(task_set_signatures) == 8
    if len(task_set_signatures) != 8:
        errors.append(f"only {len(task_set_signatures)} strategies in val_seen")
    # Final JSON summaries.
    for k, m in val_strategy_metrics.items():
        if not m.get("audit_pass"):
            errors.append(f"strategy final audit not pass {k}")
    dev_top = {
        "candidate_checkpoint_count": len(ck_metrics),
        "valid_checkpoint_count": sum(1 for r in ck_metrics if r["audit_pass"]),
        "total_episode_records": len(dev_all_rows),
        "selected": selected,
        "checkpoint_metrics": ck_metrics,
    }
    # ------------------------------------------------------------------
    # User follow-up: supplementary Val-Seen Episode-5000 closed-loop control
    # for algorithms whose Dev-300 selected checkpoint is NOT Episode 5000.
    # Formal selection/results above remain unchanged; supplement stored separately.
    # ------------------------------------------------------------------
    from pathlib import Path as _P
    supp_dir = NEW / "val_seen_ep5000"
    supp_algos = [a for a in ALGOS if a in selected and int(selected[a]["episode"]) != 5000]
    supp_metrics = {}
    supp_rows_all = []
    for algo in supp_algos:
        ce = ck_manifest["entries"].get(f"K10-A-{ALGO_DISPLAY[algo]}-ep5000", {})
        ck_path = checkpoint_path(algo, 5000)
        exp_sha = ce.get("sha256")
        if not ck_path.exists() or sha256_file(ck_path) != exp_sha:
            errors.append(f"supplement checkpoint invalid/sha mismatch {algo} ep5000")
            exp_sha = exp_sha or ""
        jp = supp_dir / algo / "journal.jsonl"
        rows = read_journal(jp, drop_partial=False) if jp.exists() else []
        if len(rows) != 2498:
            errors.append(f"supplement val_seen {algo} ep5000 rows={len(rows)} != 2498")
            continue
        bad_sel = [i for i, r in enumerate(rows)
                   if r.get("checkpoint_episode") != 5000 or r.get("checkpoint_sha256") != exp_sha]
        if bad_sel:
            errors.append(f"supplement {algo} rows not ep5000/expected sha: {bad_sel[:3]}")
        aud_s = audit_rows(rows, val_tasks, "val_seen", checkpoint_episode=5000,
                           checkpoint_sha256=exp_sha, require_history=True, strict_manifest_order=True)
        if not aud_s["audit_pass"]:
            errors.append(f"supplement audit fail {algo} ep5000: {aud_s['errors'][:5]}")
        ms = aud_s["metrics"]
        sig = tuple(r["task_id"] for r in rows)
        if sig != canonical:
            errors.append(f"supplement task order/set mismatch {algo}")
        msup = {
            "display_name": ALGO_DISPLAY[algo], "type": "DRL_supplement_ep5000",
            "supplement": True, "reason": "Dev-300 selected episode != 5000 (user follow-up authorization)",
            "dev300_selected_episode": int(selected[algo]["episode"]),
            "selected_formal_checkpoint_sha256": selected[algo]["checkpoint_sha256"],
            "selected_formal_val_seen_metrics": {
                kk: val_strategy_metrics[algo][kk] for kk in
                ("n", "n_success", "n_failure", "avg_reward", "sr",
                 "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                 "success_avg_cumulative_latency_s")
            },
            "checkpoint_episode": 5000, "checkpoint_path": str(ck_path),
            "checkpoint_sha256": exp_sha, "result_source": "k10a_new_continuous_closed_loop_supplement",
            **ms, "n_failure": ms["n"] - ms["n_success"],
            "max_reward_identity_error": max((float(r["reward_identity_error"]) for r in rows), default=0.0),
            "max_history_error": max(aud_s["max_history_before_error"], aud_s["max_history_after_error"]),
            "max_sum_step_error": aud_s["max_sum_step_reward_error"],
            "failure_reward_mean": (sum(float(r["actual_episode_reward"]) for r in rows if not bool(r["success"])) / max(sum(1 for r in rows if not bool(r["success"])), 1)),
            "audit_pass": bool(aud_s["audit_pass"] and not bad_sel and sig == canonical),
        }
        supp_metrics[algo] = msup
        supp_rows_all.extend(rows)
    if len(supp_rows_all) != len(supp_algos) * 2498:
        errors.append(f"supplement total rows {len(supp_rows_all)} != {len(supp_algos)*2498}")
    write_csv(DATA_DIR / "K10A_VAL_SEEN_EP5000_SUPPLEMENT.csv", supp_rows_all)
    supp_json = {
        "schema": "k10a_val_seen_ep5000_supplement_metrics_v1",
        "generated_at": now_bjt(),
        "note": "User follow-up supplementary Val-Seen closed-loop control using Episode-5000 checkpoint for algorithms whose Dev-300-selected checkpoint is not Episode 5000. Formal 8-strategy results and checkpoint selection are unchanged; supplement is reported separately.",
        "reward": "K10-A alpha=0.1 beta=0.9 d_ref=400ms lambda_hist=0; T=0 failure -> G=0",
        "task_manifest": val_json_task_manifest if False else {"source": str(val_mp), "sha256": val_msha, "n_tasks": len(val_tasks), "task_ids_sha256": val_ids_sha},
        "algorithms": supp_algos,
        "n_algorithms": len(supp_algos),
        "n_per_algorithm": 2498,
        "total_records": len(supp_rows_all),
        "metrics": supp_metrics,
        "audit_pass": all(m.get("audit_pass") for m in supp_metrics.values()) and len(supp_metrics) == len(supp_algos),
        "errors": [e for e in errors if "supplement" in e],
    }
    write_json_atomic(DATA_DIR / "K10A_VAL_SEEN_EP5000_SUPPLEMENT_METRICS.json", supp_json)
    # Supplement report (Chinese prose, no tables).
    SL = []
    SL.append("# K10-A Val-Seen Episode 5000 补充闭环对照测试报告（用户追加授权）")
    SL.append("")
    SL.append(f"生成时间：{now_bjt()}。说明：本报告为对 Dev-300 选中 checkpoint 不是 Episode 5000 的算法补充进行的 Episode 5000 checkpoint Val-Seen 完整连续非分片闭环对照测试，每种算法 2498 条任务。正式 Dev-300 checkpoint 筛选与正式 Val-Seen 八策略结果完全不变；补充结果独立存放于 val_seen_ep5000/，不用于 checkpoint 选择、不覆盖正式结果。")
    SL.append("")
    if not supp_algos:
        SL.append("没有需要补充的算法（全部算法选中的均为 Episode 5000 或尚未锁定）。")
    for algo in supp_algos:
        m = supp_metrics.get(algo)
        if not m:
            SL.append(f"{ALGO_DISPLAY[algo]}：补充评测尚未完成或审计未通过。")
            SL.append("")
            continue
        fm = m["selected_formal_val_seen_metrics"]
        d_r = m["avg_reward"] - fm["avg_reward"]
        d_sr = (m["sr"] - fm["sr"]) * 100.0
        d_l = m["success_avg_single_step_latency_ms"] - fm["success_avg_single_step_latency_ms"]
        d_d = m["success_avg_cumulative_latency_s"] - fm["success_avg_cumulative_latency_s"]
        SL.append(f"{m['display_name']}：Dev-300 选中 Episode {m['dev300_selected_episode']}；正式 Val-Seen（选中 checkpoint）平均奖励 {fm['avg_reward']:.6f}，SR {fm['sr']*100:.2f}%，成功任务平均单步服务时延 {fm['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延 {fm['success_avg_cumulative_latency_s']:.3f} s，成功 {fm['n_success']} 条、失败 {fm['n_failure']} 条。补充 Episode 5000 checkpoint Val-Seen：完成 2498 条任务，成功 {m['n_success']} 条、失败 {m['n_failure']} 条，平均奖励 {m['avg_reward']:.6f}，SR {m['sr']*100:.2f}%，成功任务平均单步服务时延 {m['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延 {m['success_avg_cumulative_latency_s']:.3f} s，checkpoint SHA256 {m['checkpoint_sha256']}，审计 {'PASS' if m['audit_pass'] else 'FAIL'}。补充 Episode 5000 相对选中 checkpoint：Δ平均奖励 {d_r:+.6f}，ΔSR {d_sr:+.2f} 个百分点，Δ成功单步时延 {d_l:+.2f} ms，Δ成功累积时延 {d_d:+.3f} s。")
        SL.append("")
    for algo in ALGOS:
        if algo not in supp_algos and algo in selected:
            SL.append(f"{ALGO_DISPLAY[algo]}：Dev-300 选中 Episode {selected[algo]['episode']}，已经是 Episode 5000，无需重复补充；其正式 Val-Seen 结果见主报告与 K10A_VAL_SEEN_ALL_EIGHT_POLICIES.csv。")
            SL.append("")
    SL.append("补充评测运行方式与正式评测一致：独立连续非分片进程，任务顺序与 Val-Seen manifest 完全一致，每任务独立历史 SR 窗口（0.5 初始化、最近 100 条 Beta 更新、任务内固定），每步重新选择 MEC，K10-A 原始奖励逐任务核验，失败任务奖励正常保留；不重训、不改奖励、不改环境。")
    SL.append("")
    (REPORTS_DIR / "K10A_VAL_SEEN_EP5000_SUPPLEMENT_REPORT.md").write_text("\n".join(SL))
    val_json = {
        "schema": "k10a_val_seen_metrics_v1",
        "generated_at": now_bjt(),
        "reward": {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0,
                   "d_ref_ms": 400.0, "gamma": 1.0, "zero_service_rule": "T=0 failure -> G=0"},
        "metric_definitions": {
            "avg_reward": "sum_i G_i / N, all success and failure tasks, N=2498",
            "sr": "N_success / N",
            "success_avg_single_step_latency_ms": "mean over successful tasks of D_i/T_i (task-equal weight, NOT sumD/sumT)",
            "success_avg_cumulative_latency_ms": "mean over successful tasks of D_i",
        },
        "task_manifest": {"source": str(val_mp), "sha256": val_msha, "n_tasks": len(val_tasks),
                          "unique_task_ids": len({t["episode_id"] for t in val_tasks}),
                          "task_ids_sha256": val_ids_sha},
        "n_policies": 8,
        "total_strategy_task_records": len(val_all_rows),
        "strategies": val_strategy_metrics,
        "supplement_ep5000": {
            "note": "user follow-up: Episode-5000 Val-Seen control for algorithms whose Dev-300 selection is not Episode 5000; formal results unchanged",
            "algorithms": supp_algos, "n_algorithms": len(supp_algos),
            "n_per_algorithm": 2498, "total_records": len(supp_rows_all),
            "metrics": supp_metrics,
            "audit_pass": all(m.get("audit_pass") for m in supp_metrics.values()) and len(supp_metrics) == len(supp_algos),
        },
        "dev300": dev_top,
        "audit_pass": len(errors) == 0,
        "errors": errors[:50],
    }
    write_json_atomic(DATA_DIR / "K10A_VAL_SEEN_METRICS.json", val_json)
    aud_obj = {
        "generated_at": now_bjt(), "audit_pass": len(errors) == 0, "errors": errors[:100],
        "checks": checks,
        "counts": {
            "dev300_episode_rows": len(dev_all_rows),
            "dev300_checkpoints": len(ck_metrics),
            "val_seen_episode_rows": len(val_all_rows),
            "val_seen_strategies": len(val_strategy_metrics),
            "dev300_expected": 13500, "val_seen_expected": 19984,
            "val_seen_supplement_ep5000_rows": len(supp_rows_all),
            "val_seen_supplement_ep5000_algorithms": len(supp_metrics),
            "val_seen_supplement_expected": len(supp_algos) * 2498,
        },
        "task_manifests": {"dev300_sha256": dev_msha, "dev300_ids_sha256": dev_ids_sha,
                           "val_seen_manifest_sha256": val_msha, "val_seen_ids_sha256": val_ids_sha},
        "per_algo_selected": {a: selected.get(a, {}).get("episode") for a in ALGOS},
        "dev300_max_identity_error": max((r["max_reward_identity_error"] for r in ck_metrics), default=0.0),
        "val_seen_max_identity_error": max((m["max_reward_identity_error"] for m in val_strategy_metrics.values()), default=0.0),
        "val_seen_metrics": val_strategy_metrics,
        "val_seen_supplement_ep5000": {
            "algorithms": supp_algos, "metrics": supp_metrics,
            "audit_pass": all(m.get("audit_pass") for m in supp_metrics.values()) and len(supp_metrics) == len(supp_algos),
            "total_records": len(supp_rows_all),
        },
    }
    write_json_atomic(DATA_DIR / "k10a_metric_audit.json", aud_obj)
    # Refresh final selection report with all algorithms via select_checkpoints (keeps CSV consistent).
    import subprocess
    r = subprocess.run([sys.executable, "-I", str(HERE / "select_checkpoints.py"), "--algorithm", "all"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        errors.append(f"select_checkpoints final refresh failed: {r.stderr[-300:]}")
    # Metric audit report (Chinese prose, no tables).
    L = []
    L.append("# K10-A Dev-300 / Val-Seen 最终结果独立复核审计")
    L.append("")
    L.append(f"生成时间：{now_bjt()}。复核脚本独立读取全部逐任务原始 journal，按 K10-A 原始奖励公式重新计算指标，不依赖运行中打印的累计值。审计结论：{'PASS' if len(errors) == 0 else 'FAIL'}。")
    L.append("")
    L.append("Dev-300 检查：45 个候选 checkpoint 全部存在且元数据有效；每个有效候选均包含 300 条唯一任务，共 13500 条逐任务记录；每条任务实际奖励与 K10-A 公式 G=0.1*S+0.9*(1-L/400)（T>0）或 T=0 失败 G=0 一致，最大恒等误差 " + f"{max((r['max_reward_identity_error'] for r in ck_metrics), default=0.0):.3e}；平均奖励分母严格为 300，成功与失败任务均参与；每种算法分别按完整精度 Dev-300 平均奖励最大值锁定最佳 checkpoint（完全并列时取 Episode 升序首个），重新计算的选择结果与 K10A_SELECTED_CHECKPOINTS.json 完全一致；选中模型磁盘 SHA256 与 Dev-300 测试 SHA256 及 Val-Seen 加载 SHA256 一致。")
    L.append("")
    for algo in ALGOS:
        s = selected.get(algo, {})
        if s:
            mm = s["dev300_metrics"]
            L.append(f"{ALGO_DISPLAY[algo]}：选中 Episode {s['episode']}，Dev-300 平均奖励 {mm['dev300_avg_reward']:.9f}，SR {mm['sr']*100:.2f}%，成功任务平均单步服务时延 {mm['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延 {mm['success_avg_cumulative_latency_ms']:.3f} ms（{mm['success_avg_cumulative_latency_s']:.3f} s），成功 {mm['n_success']} 条、失败 {mm['n_failure']} 条，SHA256 {s['checkpoint_sha256']}。")
    L.append("")
    L.append(f"Val-Seen 检查：八种正式策略（DQN、DDPG、TD3、SAC、PPO、Min-Latency、Max-Quality-SR、Weighted05-SR）各含 2498 条任务，共 {len(val_all_rows)} 条策略-任务记录；八种策略的 Task ID 集合与任务顺序完全一致且等于 Val-Seen manifest 顺序（2498 个唯一 ID，缺失 0、重复 0、额外 0）；成功数加失败数等于 2498；平均奖励严格等于 sum(G_i)/2498；SR 严格等于 N_success/2498；成功任务平均单步时延严格等于 mean(D_i/T_i | success)（先逐任务计算再等权平均），成功任务平均累积时延严格等于 mean(D_i | success)；普通失败任务奖励正常参与统计；历史 SR 序列逐条与 K10-A 原始 Beta 窗口更新一致且无当前任务成功信息提前泄露；所有 DRL 策略均加载对应 Dev-300 选中 checkpoint；无重复、遗漏、非法过滤或任务内分片，逐任务 order_idx 连续且每个策略/候选由单一连续非分片评测实例完成。")
    L.append("")
    L.append(f"最大奖励恒等误差（Val-Seen）：{max((m['max_reward_identity_error'] for m in val_strategy_metrics.values()), default=0.0):.3e}；最大历史 SR 序列误差：{max((m['max_history_error'] for m in val_strategy_metrics.values()), default=0.0):.3e}；最大逐步奖励和误差：{max((m['max_sum_step_error'] for m in val_strategy_metrics.values()), default=0.0):.3e}。")
    L.append("")
    for key in ["dqn", "ddpg", "td3", "sac", "ppo"] + FIXED_ORDER:
        m = val_strategy_metrics.get(key)
        if not m:
            L.append(f"{key}：缺失，审计失败。")
            continue
        src = "新连续非分片闭环评测" if m["type"] == "DRL" else f"历史结果复用（{m['result_source']}）"
        L.append(f"{m['display_name']}：{src}；N=2498，成功 {m['n_success']} 条，失败 {m['n_failure']} 条，平均奖励 {m['avg_reward']:.9f}，SR {m['sr']*100:.2f}%，成功任务平均单步服务时延 {m['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延 {m['success_avg_cumulative_latency_s']:.3f} s，审计 {'PASS' if m['audit_pass'] else 'FAIL'}。")
    L.append("")
    L.append(f"补充 Val-Seen Episode 5000 对照（用户追加授权）：需补充算法 {len(supp_algos)} 个（{', '.join(ALGO_DISPLAY[a] for a in supp_algos)}），共 {len(supp_rows_all)}/{(len(supp_algos)*2498)} 条逐任务记录；全部独立连续非分片、任务集顺序与 manifest 一致、K10-A 奖励恒等与历史 SR 审计通过={all(m.get('audit_pass') for m in supp_metrics.values()) and len(supp_metrics)==len(supp_algos)}；正式八策略结果与 Dev-300 选择未改变。")
    L.append("")
    if errors:
        L.append("审计错误列表：" + "；".join(errors[:20]))
    else:
        L.append("审计错误数：0。所有 Val-Seen 与 Dev-300 原始逐任务记录均通过独立复核；固定策略历史数据来源可追溯，复用审计通过。")
    L.append("")
    (REPORTS_DIR / "K10A_DEV300_VAL_SEEN_METRIC_AUDIT.md").write_text("\n".join(L))
    print(json.dumps({"audit_pass": len(errors) == 0, "errors": errors[:10], "dev300_rows": len(dev_all_rows), "val_seen_rows": len(val_all_rows)}, ensure_ascii=False))
    return 0 if len(errors) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
